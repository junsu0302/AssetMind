"""`aws_lightweight_batch` 핵심 흐름 4건 실배선 통합 테스트.

내부 프로덕션 모듈(``etl_lambda.handler``, ``cli.__main__.main``, ``cli.etl``,
``common.s3_lock``, ``main.run_workflow``, ``pipeline_factory``, ``BronzePipeline``,
``SilverPipeline``, ``ExtractorService``, ``ExtractorFactory``, ``UPBITAuthStrategy``,
``UPBITExtractor``, ``KISAuthStrategy``, ``KISExtractor``, ``LoaderService``,
``S3ZstdLoader``, ``S3ParquetLoader``, ``S3ZstdStreamingReader``, ``S3ManifestStore``,
``controls.catalog``)을 실제 연결(Real Wiring)한다.

외부 경계(``boto3.client``, ``AsyncHttpAdapter``, 임시 설정·메타데이터·KIS 토큰 캐시 경로,
환경변수)만 경량 인메모리 페이크와 ``tmp_path``·``monkeypatch``로 격리한다.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import boto3
import pyarrow.parquet as pq
import pytest
import yaml
import zstandard as zstd
from botocore.exceptions import ClientError

from infra.prod.entrypoints import etl_lambda
from src.cli.__main__ import main as cli_main
from src.cli.etl import execute_etl_request
from src.common.s3_lock import acquire_s3_lock, build_lock_key
from src.common.sanitize import MASK_PLACEHOLDER
from src.exceptions import LoaderError
from src.pipeline.abstract_pipeline import STATUS_SUCCESS
from src.pipeline.controls.manifest import (
    MANIFEST_JOB_SUCCESS,
    MANIFEST_SILVER_SUCCESS,
    build_bronze_manifest_key,
    build_silver_manifest_key,
)

# ==============================================================================
# Constants & Repository Root
# ==============================================================================
_REPO_ROOT: Path = Path(__file__).resolve().parents[4]
_PROD_BRONZE_BUCKET: str = "data-pipeline-bronze"
_PROD_SILVER_BUCKET: str = "data-pipeline-silver"
_PROD_GOLD_BUCKET: str = "data-pipeline-gold"
_FIXED_ETAG: str = '"fake-etag"'
_VENDOR_HEADERS: tuple[str, ...] = (
    "job_id", "asset_class", "canonical_key", "provider", "source_id",
    "vendor_symbol", "schedule_group", "is_active", "release_lag_days", "tier",
)
_CRYPTO_VENDOR_ROW: dict[str, str] = {
    "job_id": "upbit_krw_btc_daily", "asset_class": "crypto", "canonical_key": "BTC-KRW",
    "provider": "UPBIT", "source_id": "upbit_daily", "vendor_symbol": "KRW-BTC",
    "schedule_group": "crypto", "is_active": "true", "release_lag_days": "", "tier": "core",
}
_CRYPTO_MASTER_ROW: dict[str, str] = {"symbol": "BTC-KRW", "name": "비트코인 원화"}


# ==============================================================================
# External Boundary Fakes (In-Memory S3, SSM, Async HTTP)
# ==============================================================================
class _FakeListObjectsPaginator:
    """``list_objects_v2`` 페이지네이터 계약만 구현한 최소 인메모리 S3 페이지네이터."""

    def __init__(self, client: _InMemoryFakeS3Client) -> None:
        self._client = client

    def paginate(self, *, Bucket: str, Prefix: str = "", **_: Any) -> list[dict[str, Any]]:
        keys = self._client.keys_in_bucket(Bucket, prefix=Prefix)
        return [{"Contents": [{"Key": key} for key in keys]}] if keys else [{}]


class _InMemoryFakeS3Client:
    """S3 조건부 쓰기(``IfNoneMatch="*"``)와 객체 저장·조회를 재현하는 인메모리 페이크."""

    def __init__(
        self,
        *,
        on_get_object: Callable[[str, str], None] | None = None,
        on_put_object: Callable[[str, str], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._objects: dict[tuple[str, str], bytes] = {}
        self.on_get_object = on_get_object
        self.on_put_object = on_put_object
        self.conflict_count = 0
        self.delete_calls: list[tuple[str, str]] = []

    def upload_fileobj(self, Fileobj: Any, Bucket: str, Key: str, Config: Any = None) -> None:
        self.put_object(Bucket=Bucket, Key=Key, Body=Fileobj.read())

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str | None = None,
        IfNoneMatch: str | None = None,
    ) -> dict[str, Any]:
        if self.on_put_object is not None:
            self.on_put_object(Bucket, Key)
        payload = Body if isinstance(Body, bytes) else bytes(Body)
        with self._lock:
            if IfNoneMatch == "*" and (Bucket, Key) in self._objects:
                self.conflict_count += 1
                raise ClientError(
                    {"Error": {"Code": "PreconditionFailed", "Message": f"Exists: {Bucket}/{Key}"}},
                    "PutObject",
                )
            self._objects[(Bucket, Key)] = payload
            return {"ETag": _FIXED_ETAG}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if self.on_get_object is not None:
            self.on_get_object(Bucket, Key)
        with self._lock:
            raw = self._objects.get((Bucket, Key))
        if raw is None:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": f"Key not found: {Bucket}/{Key}"}},
                "GetObject",
            )
        return {"Body": io.BytesIO(raw), "ETag": _FIXED_ETAG}

    def delete_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        with self._lock:
            self.delete_calls.append((Bucket, Key))
            self._objects.pop((Bucket, Key), None)
        return {}

    def get_paginator(self, operation_name: str) -> _FakeListObjectsPaginator:
        if operation_name != "list_objects_v2":
            raise NotImplementedError(f"Unsupported paginator: {operation_name}")
        return _FakeListObjectsPaginator(self)

    def exists(self, bucket: str, key: str) -> bool:
        with self._lock:
            return (bucket, key) in self._objects

    def keys_in_bucket(self, bucket: str, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(k for b, k in self._objects if b == bucket and k.startswith(prefix))

    def get_bytes(self, bucket: str, key: str) -> bytes:
        with self._lock:
            return self._objects[(bucket, key)]

    def read_json(self, bucket: str, key: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(bucket, key).decode("utf-8"))

    def read_zstd_jsonl(self, bucket: str, key: str) -> list[dict[str, Any]]:
        raw = zstd.ZstdDecompressor().decompress(self.get_bytes(bucket, key)).decode("utf-8")
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    def read_parquet_rows(self, bucket: str, key: str) -> list[dict[str, Any]]:
        return pq.read_table(io.BytesIO(self.get_bytes(bucket, key))).to_pylist()


class _InMemoryFakeSSMClient:
    """SSM ``get_parameters_by_path``·``get_parameter``·``put_parameter`` 경량 페이크."""

    def __init__(self, initial_params: Mapping[str, str] | None = None) -> None:
        self._lock = threading.Lock()
        self._params: dict[str, dict[str, str]] = {
            name: {"Value": value, "Type": "SecureString"}
            for name, value in (initial_params or {}).items()
        }
        self.put_parameter_calls: list[tuple[str, str]] = []

    def get_parameters_by_path(
        self,
        *,
        Path: str,
        Recursive: bool = False,
        WithDecryption: bool = False,
    ) -> dict[str, Any]:
        prefix = Path.rstrip("/")
        with self._lock:
            matched = [
                {"Name": name, "Value": entry["Value"], "Type": entry["Type"]}
                for name, entry in sorted(self._params.items())
                if name == prefix or name.startswith(f"{prefix}/")
            ]
        return {"Parameters": matched}

    def get_parameter(self, *, Name: str, WithDecryption: bool = False) -> dict[str, Any]:
        with self._lock:
            entry = self._params.get(Name)
        if entry is None:
            raise ClientError(
                {"Error": {"Code": "ParameterNotFound", "Message": f"Not found: {Name}"}},
                "GetParameter",
            )
        return {"Parameter": {"Name": Name, "Value": entry["Value"], "Type": entry["Type"]}}

    def put_parameter(
        self,
        *,
        Name: str,
        Value: str,
        Type: str = "SecureString",
        Overwrite: bool = False,
    ) -> dict[str, Any]:
        self.put_parameter_calls.append((Name, Type))
        with self._lock:
            self._params[Name] = {"Value": Value, "Type": Type}
        return {"Version": 1}


class _FakeAsyncHttpClient:
    """``IHttpClient`` 계약으로 외부 HTTP GET/POST 전송만 격리·기록하는 페이크 클라이언트."""

    def __init__(
        self,
        get_handler: Callable[[str, dict[str, Any] | None, dict[str, Any] | None], Any],
        post_handler: Callable[[str, dict[str, Any] | None, dict[str, Any] | None], Any] | None = None,
    ) -> None:
        self._get_handler = get_handler
        self._post_handler = post_handler
        self.get_requests: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = []
        self.post_requests: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = []

    async def get(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        req_headers = dict(headers) if headers is not None else None
        req_params = dict(params) if params is not None else None
        self.get_requests.append((url, req_headers, req_params))
        return self._get_handler(url, req_headers, req_params)

    async def post(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        req_headers = dict(headers) if headers is not None else None
        req_data = dict(data) if data is not None else None
        self.post_requests.append((url, req_headers, req_data))
        if self._post_handler is None:
            raise AssertionError(f"예상치 못한 POST 요청: {url}")
        return self._post_handler(url, req_headers, req_data)

    async def close(self) -> None:
        return None


# ==============================================================================
# Isolated Config & Boundary Wiring Helpers
# ==============================================================================
def _bind_aws_and_http_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fake_s3: _InMemoryFakeS3Client,
    fake_ssm: _InMemoryFakeSSMClient | None = None,
    fake_http: _FakeAsyncHttpClient | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """외부 AWS SDK(``boto3.client``)와 HTTP 전송 어댑터 경계만 격리한다."""
    client_calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_boto3_client(service_name: str, **kwargs: Any) -> Any:
        client_calls.append((service_name, dict(kwargs)))
        if service_name == "s3":
            return fake_s3
        if service_name == "ssm":
            if fake_ssm is None:
                raise AssertionError("SSM 클라이언트가 주입되지 않은 테스트에서 ssm 호출이 발생했습니다.")
            return fake_ssm
        raise AssertionError(f"예상치 못한 boto3 서비스 호출: {service_name}")

    monkeypatch.setattr(boto3, "client", _fake_boto3_client)
    if fake_http is not None:
        monkeypatch.setattr(
            "src.extractor.adapters.http_client.AsyncHttpAdapter",
            lambda *args, **kwargs: fake_http,
        )
    return client_calls


def _write_minimal_etl_workspace(
    root: Path,
    *,
    source_file: str,
    source_id: str,
    vendor_row: Mapping[str, str],
    master_filename: str,
    master_row: Mapping[str, str],
) -> Path:
    """실제 운영 YAML을 재사용하고 지정 소스 1건·메타 CSV 1행만 ``tmp_path``에 격리 생성한다."""
    config_dir = root / "configs"
    data_dir = root / "data"
    meta_dir = data_dir / "metadata"
    (config_dir / "env").mkdir(parents=True, exist_ok=True)
    (config_dir / "pipeline" / "sources").mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 실제 환경·전처리·스키마·워크플로우 YAML을 복사해 설정 드리프트 차단
    for rel in (
        "env/dev.yaml",
        "env/prod.yaml",
        "pipeline/preprocessing.yaml",
        "pipeline/schemas.yaml",
        "pipeline/workflows.yaml",
    ):
        shutil.copy2(_REPO_ROOT / "configs" / rel, config_dir / rel)

    global_raw = yaml.safe_load((_REPO_ROOT / "configs" / "global.yaml").read_text(encoding="utf-8"))
    global_raw["global"]["paths"]["data_root"] = str(data_dir)
    global_raw["global"]["paths"]["log_dir"] = str(root / "logs")
    global_raw["global"]["logging"]["enable_file_handler"] = False
    (config_dir / "global.yaml").write_text(
        yaml.safe_dump(global_raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    source_raw = yaml.safe_load(
        (_REPO_ROOT / "configs" / "pipeline" / "sources" / source_file).read_text(encoding="utf-8")
    )
    selected_source = {source_id: source_raw["pipeline"]["sources"][source_id]}
    (config_dir / "pipeline" / "sources" / "selected.yaml").write_text(
        yaml.safe_dump({"pipeline": {"sources": selected_source}}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (config_dir / "pipeline" / "indicators.yaml").write_text(
        yaml.safe_dump({"pipeline": {"indicators": {}}}, sort_keys=False), encoding="utf-8"
    )

    for filename, headers, row in (
        ("vendor_symbols.csv", _VENDOR_HEADERS, vendor_row),
        (master_filename, tuple(master_row.keys()), master_row),
    ):
        with (meta_dir / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(headers))
            writer.writeheader()
            writer.writerow(row)

    return config_dir


def _sample_upbit_candle() -> list[dict[str, Any]]:
    """Bronze·Silver 표준 스키마(``upbit_candle``)를 충족하는 결정론적 UPBIT 일봉 1건."""
    return [
        {
            "market": "KRW-BTC",
            "candle_date_time_utc": "2026-12-18T00:00:00",
            "candle_date_time_kst": "2026-12-18T09:00:00",
            "opening_price": 135000000.0,
            "high_price": 136500000.0,
            "low_price": 134000000.0,
            "trade_price": 136000000.0,
            "prev_closing_price": 134500000.0,
            "change_price": 1500000.0,
            "change_rate": 0.0111524,
            "candle_acc_trade_volume": 1234.5,
            "candle_acc_trade_price": 167892000000.0,
        }
    ]


# ==============================================================================
# 흐름 1: Lambda SSM 일괄 적재 → S3 락 → 키리스 UPBIT Bronze 실배선 종단 검증
# ==============================================================================
def test_flow_1_lambda_ssm_s3_lock_and_keyless_upbit_bronze_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lambda 진입점이 SSM 환경변수를 적재하고 S3 락 하에 키리스 UPBIT Bronze를 완주한다."""
    # 준비 (Arrange) — 실제 crypto.yaml·workflows.yaml 기반 최소 UPBIT 설정 및 SSM·S3·HTTP 격리
    config_dir = _write_minimal_etl_workspace(
        tmp_path,
        source_file="crypto.yaml",
        source_id="upbit_daily",
        vendor_row=_CRYPTO_VENDOR_ROW,
        master_filename="crypto.csv",
        master_row=_CRYPTO_MASTER_ROW,
    )
    lock_key = build_lock_key("etl", "pipeline")
    fake_s3 = _InMemoryFakeS3Client()
    fake_ssm = _InMemoryFakeSSMClient(
        {
            "/assetmind/prod/etl/APP_ENV": "prod",
            "/assetmind/prod/etl/UPBIT_BASE_URL": "https://api.upbit.fake.local",
        }
    )
    lock_held_during_fetch = False

    def _upbit_get(url: str, headers: dict[str, Any] | None, params: dict[str, Any] | None) -> Any:
        nonlocal lock_held_during_fetch
        lock_held_during_fetch = fake_s3.exists(_PROD_GOLD_BUCKET, lock_key)
        return _sample_upbit_candle()

    fake_http = _FakeAsyncHttpClient(_upbit_get)
    _bind_aws_and_http_boundaries(monkeypatch, fake_s3=fake_s3, fake_ssm=fake_ssm, fake_http=fake_http)
    monkeypatch.setenv("APP_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("SSM_PARAMETER_PREFIX", "/assetmind/prod/etl/")
    monkeypatch.setattr(etl_lambda, "_LOADED_SSM_PREFIXES", set())

    event = {"action": "run", "layers": ["bronze"], "group": "crypto", "date": "20261218"}

    # 실행 (Act) — Lambda handler 실배선 실행 (SSM 주입 환경변수는 종료 시 원복)
    before_env_keys = set(os.environ)
    try:
        response = etl_lambda.handler(event)
    finally:
        for injected_key in set(os.environ) - before_env_keys:
            os.environ.pop(injected_key, None)

    # 검증 (Assert) — SSM 전파(운영 버킷·UPBIT URL)·키리스 헤더·S3 원천/매니페스트 적재·락 해제 검증
    assert response["status"] == STATUS_SUCCESS
    assert response["env"] == "prod"
    assert response["warnings"] == []
    assert response["lock"]["domain"] == "etl"
    assert response["lock"]["scope"] == "pipeline"

    assert len(fake_http.get_requests) == 1
    req_url, req_headers, req_params = fake_http.get_requests[0]
    assert req_url == "https://api.upbit.fake.local/v1/candles/days"
    assert req_headers is not None
    assert "authorization" not in {key.lower() for key in req_headers}
    assert req_params == {"market": "KRW-BTC", "to": "2026-12-19T00:00:00Z", "count": 1}

    manifest_key = build_bronze_manifest_key("bronze/api_raw", "bronze_daily_crypto", "20261218")
    assert response["results"][0]["result"]["manifest_key"] == manifest_key
    assert fake_s3.exists(_PROD_BRONZE_BUCKET, manifest_key)
    manifest_json = fake_s3.read_json(_PROD_BRONZE_BUCKET, manifest_key)
    assert manifest_json["workflow_id"] == "bronze_daily_crypto"
    assert manifest_json["jobs"]["upbit_krw_btc_daily"]["status"] == MANIFEST_JOB_SUCCESS

    bundle_key = manifest_json["sources"]["upbit_daily"]["s3_key"]
    assert fake_s3.exists(_PROD_BRONZE_BUCKET, bundle_key)
    bundle_rows = fake_s3.read_zstd_jsonl(_PROD_BRONZE_BUCKET, bundle_key)
    assert len(bundle_rows) == 1
    assert bundle_rows[0]["job_id"] == "upbit_krw_btc_daily"
    assert bundle_rows[0]["payload"][0]["trade_price"] == pytest.approx(136000000.0)

    assert lock_held_during_fetch is True
    assert fake_s3.exists(_PROD_GOLD_BUCKET, lock_key) is False


# ==============================================================================
# 흐름 2: 실제 schedules.yaml·configs/ 계획 검증 + CLI KIS SSM 공유 토큰 재사용
# ==============================================================================
def test_flow_2_cli_schedules_yaml_real_config_and_kis_ssm_token_sharing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """실제 schedules.yaml 3종 계획과 2개 노드 간 KIS SSM 공유 토큰 재사용·순수 JSON stdout을 검증한다."""
    # 준비 (Arrange) — 실제 schedules.yaml 로드 및 실제 market.yaml 기반 최소 KIS 설정·외부 경계 준비
    schedules_doc = yaml.safe_load(
        (_REPO_ROOT / "infra" / "prod" / "schedules.yaml").read_text(encoding="utf-8")
    )
    schedules_by_name = {entry["name"]: entry["payload"] for entry in schedules_doc["schedules"]}
    fixed_now_utc = datetime.datetime(2026, 12, 19, 15, 0, tzinfo=datetime.UTC)

    kis_config_dir = _write_minimal_etl_workspace(
        tmp_path,
        source_file="market.yaml",
        source_id="kis_domestic_index",
        vendor_row={
            "job_id": "kis_kospi_daily", "asset_class": "market", "canonical_key": "KOSPI",
            "provider": "KIS", "source_id": "kis_domestic_index", "vendor_symbol": "00001",
            "schedule_group": "asia", "is_active": "true", "release_lag_days": "", "tier": "core",
        },
        master_filename="indices.csv",
        master_row={"symbol": "KOSPI", "name": "코스피 종합 지수"},
    )
    fake_s3 = _InMemoryFakeS3Client()
    fake_ssm = _InMemoryFakeSSMClient()
    fake_http = _FakeAsyncHttpClient(
        get_handler=lambda url, headers, params: {
            "rt_cd": "0",
            "output2": [
                {
                    "stck_bsop_date": "20261218",
                    "bstp_nmix_oprc": "2500.0",
                    "bstp_nmix_hgpr": "2520.0",
                    "bstp_nmix_lwpr": "2490.0",
                    "bstp_nmix_prpr": "2515.0",
                    "acml_vol": "300000.0",
                    "acml_tr_pbmn": "8500000.0",
                }
            ],
        },
        post_handler=lambda url, headers, data: {
            "access_token": "shared-kis-oauth-token-v1",
            "access_token_token_expired": "2099-12-31 23:59:59",
        },
    )
    boto_calls = _bind_aws_and_http_boundaries(
        monkeypatch, fake_s3=fake_s3, fake_ssm=fake_ssm, fake_http=fake_http
    )
    monkeypatch.setenv("KIS_APP_KEY", "fake-kis-app-key")
    monkeypatch.setenv("KIS_APP_SECRET", "fake-kis-app-secret")
    monkeypatch.setenv("KIS_BASE_URL", "https://kis.fake.local")
    monkeypatch.setenv("KIS_TOKEN_CACHE_SSM_PARAM", "/assetmind/prod/kis/access_token")
    monkeypatch.setenv("AWS_REGION", "ap-northeast-2")

    node_1_cache = tmp_path / "node_1_cache"
    node_2_cache = tmp_path / "node_2_cache"
    node_1_cache.mkdir()
    node_2_cache.mkdir()
    cli_argv = ["etl", "run", "--layers", "bronze", "--group", "asia", "--date", "20261218"]

    # 실행 (Act) — ① 실제 configs/ 기반 schedules.yaml 3종 dry_run 계획 검증, ② 2개 노드 CLI 실실행
    dry_run_plans = {
        name: execute_etl_request({**payload, "dry_run": True}, now_utc=fixed_now_utc)
        for name, payload in schedules_by_name.items()
    }
    dry_run_boto_call_count = len(boto_calls)

    monkeypatch.setenv("APP_CONFIG_DIR", str(kis_config_dir))
    monkeypatch.setenv("APP_ENV", "prod")

    monkeypatch.setattr(tempfile, "tempdir", str(node_1_cache))
    exit_code_node_1 = cli_main(cli_argv)
    io_node_1 = capsys.readouterr()

    monkeypatch.setattr(tempfile, "tempdir", str(node_2_cache))
    exit_code_node_2 = cli_main(cli_argv)
    io_node_2 = capsys.readouterr()

    # 검증 (Assert) — schedules.yaml 3종 계획·stdout 단일 라인 JSON·SSM 공유 토큰(발급 1회) 검증
    assert set(schedules_by_name) == {
        "bronze-silver-asia",
        "bronze-silver-crypto",
        "bronze-silver-global-gold-feature-store",
    }
    assert all(plan["status"] == "DRY_RUN" for plan in dry_run_plans.values())
    assert dry_run_boto_call_count == 0
    assert [
        (s["kind"], s["target"], s["extract_mode"], s["execution_date"])
        for s in dry_run_plans["bronze-silver-asia"]["steps"]
    ] == [
        ("workflow", "bronze_daily_asia", "TODAY", "20261219"),
        ("workflow", "silver_daily_asia", "TODAY", "20261219"),
    ]
    assert [
        (s["kind"], s["target"], s["extract_mode"], s["execution_date"])
        for s in dry_run_plans["bronze-silver-crypto"]["steps"]
    ] == [
        ("workflow", "bronze_daily_crypto", "TODAY", "20261219"),
        ("workflow", "silver_daily_crypto", "TODAY", "20261219"),
    ]
    assert [
        (s["kind"], s["target"], s["extract_mode"], s["execution_date"])
        for s in dry_run_plans["bronze-silver-global-gold-feature-store"]["steps"]
    ] == [
        ("workflow", "bronze_daily_global", "TODAY", "20261218"),
        ("workflow", "silver_daily_global", "TODAY", "20261218"),
        ("workflow", "gold_daily_feature_store", "TODAY", "20261218"),
        ("workflow", "gold_data_mart_kospi_swing_20d", "TODAY", "20261218"),
        ("catalog", "all", None, None),
    ]

    assert exit_code_node_1 == 0
    assert exit_code_node_2 == 0
    out_lines_1 = io_node_1.out.splitlines()
    out_lines_2 = io_node_2.out.splitlines()
    assert len(out_lines_1) == 1
    assert len(out_lines_2) == 1
    assert json.loads(out_lines_1[0])["status"] == STATUS_SUCCESS
    assert json.loads(out_lines_2[0])["status"] == STATUS_SUCCESS
    assert io_node_1.err.strip() != ""
    assert io_node_2.err.strip() != ""

    assert len(fake_http.post_requests) == 1
    assert fake_http.post_requests[0][0] == "https://kis.fake.local/oauth2/tokenP"
    assert len(fake_http.get_requests) == 2
    assert all(
        url == "https://kis.fake.local/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice"
        and (headers or {}).get("authorization") == "Bearer shared-kis-oauth-token-v1"
        for url, headers, _ in fake_http.get_requests
    )
    assert fake_ssm.put_parameter_calls == [("/assetmind/prod/kis/access_token", "SecureString")]
    ssm_client_kwargs = [kwargs for svc, kwargs in boto_calls if svc == "ssm"]
    assert ssm_client_kwargs and all(kwargs.get("region_name") == "ap-northeast-2" for kwargs in ssm_client_kwargs)
    asia_manifest_key = build_bronze_manifest_key("bronze/api_raw", "bronze_daily_asia", "20261218")
    assert fake_s3.exists(_PROD_BRONZE_BUCKET, asia_manifest_key)
    assert fake_s3.exists(_PROD_GOLD_BUCKET, build_lock_key("etl", "pipeline")) is False


# ==============================================================================
# 흐름 3: 활성 S3 락 412 충돌 보존 + 하위 워크플로우 실패 시 마스킹·자동 락 해제
# ==============================================================================
def test_flow_3_s3_lock_conflict_and_workflow_failure_release_with_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """활성 락 412 충돌 시 선행 락을 보존하고, 하위 워크플로우 실패 시 마스킹·락 자동 해제를 검증한다."""
    # 준비 (Arrange) — 실제 workflows.yaml 기반 격리 설정 및 S3 조건부 쓰기·장애 주입 경계 구성
    config_dir = _write_minimal_etl_workspace(
        tmp_path,
        source_file="crypto.yaml",
        source_id="upbit_daily",
        vendor_row=_CRYPTO_VENDOR_ROW,
        master_filename="crypto.csv",
        master_row=_CRYPTO_MASTER_ROW,
    )
    lock_key = build_lock_key("etl", "pipeline")
    upstream_manifest_key = build_bronze_manifest_key("bronze/api_raw", "bronze_daily_crypto", "20261218")
    sensitive_bearer = "super-secret-token-9999"
    sensitive_api_key = "my-secret-key-42"
    inject_manifest_fault = False
    lock_owner_during_failure: str | None = None

    def _on_get_object(bucket: str, key: str) -> None:
        nonlocal lock_owner_during_failure
        if inject_manifest_fault and bucket == _PROD_BRONZE_BUCKET and key == upstream_manifest_key:
            if fake_s3.exists(_PROD_GOLD_BUCKET, lock_key):
                lock_owner_during_failure = fake_s3.read_json(_PROD_GOLD_BUCKET, lock_key)["owner_id"]
            raise OSError(
                f"S3 upstream read failed: Bearer {sensitive_bearer} api_key={sensitive_api_key}"
            )

    fake_s3 = _InMemoryFakeS3Client(on_get_object=_on_get_object)
    _bind_aws_and_http_boundaries(monkeypatch, fake_s3=fake_s3)
    monkeypatch.setenv("APP_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("APP_ENV", "prod")
    cli_argv = ["etl", "run", "--layers", "silver", "--group", "crypto", "--date", "20261218"]

    # 실행 (Act) — ① 선행 워커 락 점유 중 후속 CLI 충돌 요청, ② 락 해제 후 하위 파이프라인 실패 요청
    with acquire_s3_lock(fake_s3, _PROD_GOLD_BUCKET, "etl", "pipeline", ttl_seconds=600) as held_lock:
        conflict_exit_code = cli_main(cli_argv)
        conflict_io = capsys.readouterr()
        lock_preserved_during_conflict = (
            fake_s3.exists(_PROD_GOLD_BUCKET, lock_key)
            and fake_s3.read_json(_PROD_GOLD_BUCKET, lock_key)["owner_id"] == held_lock["owner_id"]
        )
        deletes_during_conflict = list(fake_s3.delete_calls)

    inject_manifest_fault = True
    failure_exit_code = cli_main(cli_argv)
    failure_io = capsys.readouterr()

    # 검증 (Assert) — ① 412 충돌 exit 1·선행 락 보존, ② RuntimeError exit 1·민감정보 마스킹·락 자동 해제
    assert conflict_exit_code == 1
    assert conflict_io.out == ""
    assert "[ERROR] S3LockAcquisitionError:" in conflict_io.err
    assert lock_key in conflict_io.err
    assert fake_s3.conflict_count == 1
    assert lock_preserved_during_conflict is True
    assert deletes_during_conflict == []

    assert failure_exit_code == 1
    assert failure_io.out == ""
    assert lock_owner_during_failure is not None
    assert lock_owner_during_failure != held_lock["owner_id"]
    assert fake_s3.exists(_PROD_GOLD_BUCKET, lock_key) is False
    assert fake_s3.delete_calls == [(_PROD_GOLD_BUCKET, lock_key), (_PROD_GOLD_BUCKET, lock_key)]
    assert "[ERROR] RuntimeError:" in failure_io.err
    assert "FAIL_PROCESS" in failure_io.err
    assert MASK_PLACEHOLDER in failure_io.err
    assert sensitive_bearer not in failure_io.err
    assert sensitive_api_key not in failure_io.err


# ==============================================================================
# 흐름 4: 위상 정렬(Bronze→Silver) 후 카탈로그 실패 격리 vs 엄격·단독 액션 예외 전파
# ==============================================================================
def test_flow_4_catalog_failure_isolation_vs_strict_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """역순 다중 레이어 위상 정렬 실행 후 카탈로그 S3 실패 시 비엄격 격리·산출물 보존과 엄격 예외 전파를 검증한다."""
    # 준비 (Arrange) — 실제 crypto.yaml·workflows.yaml 기반 격리 설정 및 카탈로그 S3 PUT 실패 경계 주입
    config_dir = _write_minimal_etl_workspace(
        tmp_path,
        source_file="crypto.yaml",
        source_id="upbit_daily",
        vendor_row=_CRYPTO_VENDOR_ROW,
        master_filename="crypto.csv",
        master_row=_CRYPTO_MASTER_ROW,
    )
    pipeline_lock_key = build_lock_key("etl", "pipeline")
    catalog_lock_key = build_lock_key("etl", "catalog")
    sensitive_catalog_token = "catalog-secret-token-777"
    catalog_fault_events: list[tuple[str, str, bool]] = []

    def _on_put_object(bucket: str, key: str) -> None:
        if "/_catalog/" in key:
            active_lock_key = catalog_lock_key if key.startswith("gold/") else pipeline_lock_key
            catalog_fault_events.append((bucket, key, fake_s3.exists(_PROD_GOLD_BUCKET, active_lock_key)))
            raise ClientError(
                {
                    "Error": {
                        "Code": "AccessDenied",
                        "Message": f"Catalog upload denied: Bearer {sensitive_catalog_token}",
                    }
                },
                "PutObject",
            )

    fake_s3 = _InMemoryFakeS3Client(on_put_object=_on_put_object)
    fake_http = _FakeAsyncHttpClient(lambda url, headers, params: _sample_upbit_candle())
    _bind_aws_and_http_boundaries(monkeypatch, fake_s3=fake_s3, fake_http=fake_http)
    monkeypatch.setenv("APP_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("UPBIT_BASE_URL", "https://api.upbit.fake.local")

    # 실행 (Act) — ① 역순 ["silver", "bronze"] 비엄격 모드, ②-a catalog_strict=True, ②-b 단독 action=catalog(gold)
    non_strict_result = execute_etl_request(
        {
            "action": "run",
            "layers": ["silver", "bronze"],
            "group": "crypto",
            "date": "20261218",
            "publish_catalog": True,
            "catalog_strict": False,
        }
    )
    lock_after_non_strict = fake_s3.exists(_PROD_GOLD_BUCKET, pipeline_lock_key)

    with pytest.raises(LoaderError) as strict_exc_info:
        execute_etl_request(
            {
                "action": "run",
                "layers": ["bronze"],
                "group": "crypto",
                "date": "20261219",
                "publish_catalog": True,
                "catalog_strict": True,
            }
        )
    lock_after_strict = fake_s3.exists(_PROD_GOLD_BUCKET, pipeline_lock_key)

    with pytest.raises(LoaderError) as catalog_action_exc_info:
        execute_etl_request(
            {
                "action": "catalog",
                "catalog_layer": "gold",
                "catalog_strict": False,
            }
        )
    lock_after_catalog_action = fake_s3.exists(_PROD_GOLD_BUCKET, catalog_lock_key)

    # 검증 (Assert) — 위상 정렬·Bronze/Silver 산출물 보존·마스킹 경고 및 엄격·단독 액션 예외 전파·락 해제 검증
    assert non_strict_result["status"] == "SUCCESS_WITH_WARNINGS"
    assert [(s["kind"], s["target"]) for s in non_strict_result["steps"]] == [
        ("workflow", "bronze_daily_crypto"),
        ("workflow", "silver_daily_crypto"),
        ("catalog", "all"),
    ]
    assert [(r["step"]["target"], r["status"]) for r in non_strict_result["results"]] == [
        ("bronze_daily_crypto", STATUS_SUCCESS),
        ("silver_daily_crypto", STATUS_SUCCESS),
        ("all", "WARNING"),
    ]
    assert len(non_strict_result["warnings"]) == 1
    assert MASK_PLACEHOLDER in non_strict_result["warnings"][0]
    assert sensitive_catalog_token not in non_strict_result["warnings"][0]
    assert MASK_PLACEHOLDER in non_strict_result["results"][2]["error"]
    assert sensitive_catalog_token not in non_strict_result["results"][2]["error"]

    # 비엄격 카탈로그 실패 후에도 Bronze(번들·매니페스트)와 Silver(Parquet·매니페스트) 산출물 모두 보존
    bronze_manifest_key = build_bronze_manifest_key("bronze/api_raw", "bronze_daily_crypto", "20261218")
    assert fake_s3.exists(_PROD_BRONZE_BUCKET, bronze_manifest_key)
    bronze_bundle_key = fake_s3.read_json(_PROD_BRONZE_BUCKET, bronze_manifest_key)["sources"]["upbit_daily"]["s3_key"]
    assert fake_s3.exists(_PROD_BRONZE_BUCKET, bronze_bundle_key)
    assert len(fake_s3.read_zstd_jsonl(_PROD_BRONZE_BUCKET, bronze_bundle_key)) == 1

    silver_manifest_key = build_silver_manifest_key("silver", "silver_daily_crypto", "20261218")
    assert fake_s3.exists(_PROD_SILVER_BUCKET, silver_manifest_key)
    assert fake_s3.read_json(_PROD_SILVER_BUCKET, silver_manifest_key)["status"] == MANIFEST_SILVER_SUCCESS
    silver_parquet_keys = [
        k for k in fake_s3.keys_in_bucket(_PROD_SILVER_BUCKET, prefix="silver/crypto/") if k.endswith(".parquet")
    ]
    assert len(silver_parquet_keys) == 1
    silver_rows = fake_s3.read_parquet_rows(_PROD_SILVER_BUCKET, silver_parquet_keys[0])
    assert len(silver_rows) == 1
    assert silver_rows[0]["job_id"] == "upbit_krw_btc_daily"
    assert float(silver_rows[0]["close"]) == pytest.approx(136000000.0)

    assert "silver/_catalog/tables.json" in str(strict_exc_info.value)
    assert "gold/feature_store/_catalog/catalog.json" in str(catalog_action_exc_info.value)
    assert catalog_fault_events == [
        (_PROD_SILVER_BUCKET, "silver/_catalog/tables.json", True),
        (_PROD_SILVER_BUCKET, "silver/_catalog/tables.json", True),
        (_PROD_GOLD_BUCKET, "gold/feature_store/_catalog/catalog.json", True),
    ]
    assert lock_after_non_strict is False
    assert lock_after_strict is False
    assert lock_after_catalog_action is False
