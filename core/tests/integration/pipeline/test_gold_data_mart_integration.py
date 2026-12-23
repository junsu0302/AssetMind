"""Gold Data Mart 5대 핵심 흐름 실배선 통합 테스트.

내부 프로덕션 모듈(``create_pipeline``, ``resolve_workflow_jobs``, ``GoldPipeline``,
``GoldDataMartPipeline``, ``ReaderService``, ``S3ParquetStreamingReader``, ``LoaderService``,
``S3ParquetLoader``, ``S3ManifestStore``, ``build_silver_domain_tables``,
``build_feature_store_tables``, ``build_data_mart_tables``, ``resolve_static_mart_schema``,
``PreprocessorService``, ``publish_gold_catalog``, ``plan_etl_steps``,
``execute_etl_request``, ``acquire_s3_lock``)을 모킹 없이 실제 연결(Real Wiring)한다.

외부 경계(``boto3.client`` S3 I/O, ``tmp_path`` 축소 설정·메타데이터, 환경변수)만
경량 인메모리 페이크와 ``tmp_path``·``monkeypatch``로 최소 격리한다.
"""

from __future__ import annotations

import asyncio
import csv
import datetime
import io
import json
import math
import shutil
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from botocore.exceptions import ClientError

from src.builder import (
    SILVER_DOMAINS,
    build_silver_domain_tables,
)
from src.builder.data_mart_builder import (
    DATA_MART_MASK_COLS,
    DATA_MART_PK_COLS,
    resolve_static_mart_schema,
)
from src.cli.etl import execute_etl_request, plan_etl_steps
from src.common.dtos import ResolvedJobSpec, TransformedDTO
from src.common.s3_lock import build_lock_key
from src.config import ConfigManager, S3Settings, load_config
from src.config.schemas.pipeline import GoldDataMartWorkflowConfig
from src.feature.mart import build_target_output_cols
from src.feature.store.cross_domain_features import CROSS_DOMAIN_OUTPUT_COLS
from src.feature.store.panel_features import (
    MACRO_COLUMN_ROLES,
    MACRO_PANEL_OUTPUT_COLS,
    OHLCV_COLUMN_ROLES,
    OHLCV_DISPLAY_LEVEL_COLS,
    OHLCV_PANEL_OUTPUT_COLS,
)
from src.loader.loader_service import LoaderService
from src.loader.providers.s3_parquet_loader import WRITE_MODE_UPSERT_MONTHLY
from src.pipeline.abstract_pipeline import (
    MONTHLY_DATE_PARTITION_COLS,
    STATUS_FAIL_PROCESS,
    STATUS_SUCCESS,
    attach_date_partitions,
)
from src.pipeline.controls.catalog import (
    collect_static_catalog_entries,
    publish_gold_catalog,
)
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_FAILED,
    MANIFEST_GOLD_SUCCESS,
    MANIFEST_SILVER_SUCCESS,
    GoldRunManifest,
    S3ManifestStore,
    SilverRunManifest,
    build_gold_manifest_key,
)
from src.pipeline.gold_data_mart_pipeline import GoldDataMartPipeline
from src.pipeline.gold_pipeline import GoldPipeline
from src.pipeline.pipeline_factory import create_pipeline, resolve_workflow_jobs
from src.preprocessor.preprocessor_service import PreprocessorService

# ==============================================================================
# Constants & Representative Real Universe
# ==============================================================================
_REPO_ROOT: Path = Path(__file__).resolve().parents[4]
_FIXED_ETAG: str = '"fake-etag"'
_TOY_HORIZON: int = 3
_TOY_REGIME_WINDOW: int = 5
_TOY_LOOKBACK: int = 5
_TOY_TRADING_DATES: pd.DatetimeIndex = pd.bdate_range("2026-02-02", "2026-03-20")
_TOY_MONTHLY_DATES: pd.DatetimeIndex = pd.date_range("2025-01-31", "2026-02-28", freq="ME")

# 실제 data/metadata/vendor_symbols.csv에서 선별한 전 도메인·유계 허용·수급·비일간 거시 대표 15종
_TOY_ACTIVE_JOB_IDS: frozenset[str] = frozenset(
    {
        "kis_kospi_daily",
        "kis_vkospi_daily",
        "kis_us_vix_daily",
        "kis_nasdaq_composite_daily",
        "kis_fx_krw_usd_daily",
        "kis_etf_gold_gld_daily",
        "upbit_krw_btc_daily",
        "fred_us_treasury_10y_daily",
        "fred_us_treasury_2y_daily",
        "ecos_ktb_10y_daily",
        "ecos_ktb_3y_daily",
        "ecos_bok_base_rate_daily",
        "fred_us_base_rate_daily",
        "ecos_kr_cpi_all_monthly",
        "kis_flow_kospi_foreign_daily",
    }
)


# ==============================================================================
# External Boundary Fake (In-Memory S3 Client)
# ==============================================================================
class _FakeListObjectsPaginator:
    """``list_objects_v2`` 페이지네이터 계약만 구현한 최소 인메모리 S3 페이지네이터."""

    def __init__(self, client: _InMemoryFakeS3Client) -> None:
        self._client = client

    def paginate(self, *, Bucket: str, Prefix: str = "", **_: Any) -> list[dict[str, Any]]:
        keys = self._client.keys_in_bucket(Bucket, prefix=Prefix)
        return [{"Contents": [{"Key": key} for key in keys]}] if keys else [{}]


class _InMemoryFakeS3Client:
    """Parquet·Manifest·Catalog·S3 락 바이트를 스레드 안전하게 보관하는 인메모리 S3 페이크."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._objects: dict[tuple[str, str], bytes] = {}

    def upload_fileobj(self, Fileobj: Any, Bucket: str, Key: str, Config: Any = None) -> None:
        self.put_object(Bucket=Bucket, Key=Key, Body=Fileobj.read())

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str | None = None,
        IfNoneMatch: str | None = None,
        IfMatch: str | None = None,
    ) -> dict[str, Any]:
        payload = Body if isinstance(Body, bytes) else bytes(Body)
        with self._lock:
            exists = (Bucket, Key) in self._objects
            if IfNoneMatch == "*" and exists:
                raise ClientError(
                    {"Error": {"Code": "PreconditionFailed", "Message": f"Exists: {Bucket}/{Key}"}},
                    "PutObject",
                )
            if IfMatch is not None and (not exists or IfMatch != _FIXED_ETAG):
                raise ClientError(
                    {"Error": {"Code": "PreconditionFailed", "Message": f"ETag mismatch: {Bucket}/{Key}"}},
                    "PutObject",
                )
            self._objects[(Bucket, Key)] = payload
        return {"ETag": _FIXED_ETAG}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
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
            return sorted(
                key for stored_bucket, key in self._objects if stored_bucket == bucket and key.startswith(prefix)
            )

    def snapshot_prefix(self, bucket: str, prefix: str = "") -> dict[str, bytes]:
        with self._lock:
            return {
                key: raw
                for (stored_bucket, key), raw in self._objects.items()
                if stored_bucket == bucket and key.startswith(prefix)
            }

    def copy_prefix(self, src_bucket: str, dst_bucket: str, prefix: str = "") -> None:
        with self._lock:
            items = [
                (key, raw)
                for (stored_bucket, key), raw in self._objects.items()
                if stored_bucket == src_bucket and key.startswith(prefix)
            ]
            for key, raw in items:
                self._objects[(dst_bucket, key)] = raw

    def remove_prefix(self, bucket: str, prefix: str) -> list[str]:
        with self._lock:
            targets = [
                key for stored_bucket, key in self._objects if stored_bucket == bucket and key.startswith(prefix)
            ]
            for key in targets:
                self._objects.pop((bucket, key), None)
            return sorted(targets)

    def read_json(self, bucket: str, key: str) -> dict[str, Any]:
        with self._lock:
            raw = self._objects[(bucket, key)]
        return json.loads(raw.decode("utf-8"))

    def read_parquet(self, bucket: str, key: str) -> pd.DataFrame:
        with self._lock:
            raw = self._objects[(bucket, key)]
        return pq.read_table(io.BytesIO(raw)).to_pandas()


# ==============================================================================
# Shared Wiring, Isolated Toy Workspace & Deterministic Silver Seed Helpers
# ==============================================================================
def _bind_fake_s3(monkeypatch: pytest.MonkeyPatch, fake_s3: _InMemoryFakeS3Client) -> None:
    """외부 AWS SDK 경계(``boto3.client``)만 인메모리 Fake S3로 격리한다."""

    def _fake_boto3_client(service_name: str, **kwargs: Any) -> Any:
        if service_name != "s3":
            raise AssertionError(f"예상치 못한 boto3 서비스 호출: {service_name}")
        return fake_s3

    monkeypatch.setattr(boto3, "client", _fake_boto3_client)


def _dummy_s3_settings() -> S3Settings:
    return S3Settings(
        AWS_ACCESS_KEY_ID="fake-ak",
        AWS_SECRET_ACCESS_KEY="fake-sk",
        S3_ENDPOINT_URL="http://fake-s3.local",
    )


def _write_toy_mart_workspace(root: Path) -> Path:
    """실제 운영 YAML·마스터 CSV를 복사하고 대표 15종·축소 윈도우(H=3, regime=5, lookback=5)로 격리한다."""
    config_dir = root / "configs"
    data_dir = root / "data"
    meta_dir = data_dir / "metadata"
    shutil.copytree(_REPO_ROOT / "configs", config_dir)
    shutil.copytree(_REPO_ROOT / "data" / "metadata", meta_dir)

    # 1. global.yaml · env/dev.yaml: 격리된 data_root·log_dir·비파일 경량 로깅 설정
    global_path = config_dir / "global.yaml"
    global_raw = yaml.safe_load(global_path.read_text(encoding="utf-8"))
    global_raw["global"]["paths"]["data_root"] = str(data_dir)
    global_raw["global"]["paths"]["log_dir"] = str(root / "logs")
    global_raw["global"]["logging"]["enable_file_handler"] = False
    global_raw["global"]["logging"]["level"] = "WARNING"
    global_path.write_text(yaml.safe_dump(global_raw, sort_keys=False, allow_unicode=True), encoding="utf-8")

    dev_env_path = config_dir / "env" / "dev.yaml"
    dev_raw = yaml.safe_load(dev_env_path.read_text(encoding="utf-8"))
    dev_raw["global"]["logging"]["level"] = "WARNING"
    dev_env_path.write_text(yaml.safe_dump(dev_raw, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # 2. workflows.yaml: 운영 도메인·화이트리스트·티어는 그대로 두고 룩백·호라이즌만 초소형 축소
    workflows_path = config_dir / "pipeline" / "workflows.yaml"
    wf_raw = yaml.safe_load(workflows_path.read_text(encoding="utf-8"))
    fs_wf = wf_raw["pipeline"]["workflows"]["gold_daily_feature_store"]
    fs_wf["lookback_trading_days"] = _TOY_LOOKBACK
    fs_wf["max_search_days"] = 90
    fs_wf["domain_search_days"] = {"macro": 450}

    dm_wf = wf_raw["pipeline"]["workflows"]["gold_data_mart_kospi_swing_20d"]
    dm_wf["forecast_horizon_days"] = _TOY_HORIZON
    dm_wf["regime_window_days"] = _TOY_REGIME_WINDOW
    dm_wf["lookback_trading_days"] = _TOY_LOOKBACK
    dm_wf["max_search_days"] = 90
    dm_wf["target_retroactive_buffer_days"] = 30
    dm_wf["domain_search_days"] = {"macro": 450}
    workflows_path.write_text(yaml.safe_dump(wf_raw, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # 3. preprocessing.yaml: 결측 진단·슬라이딩 전처리 룩백 윈도우를 5거래일로 축소
    prep_path = config_dir / "pipeline" / "preprocessing.yaml"
    prep_raw = yaml.safe_load(prep_path.read_text(encoding="utf-8"))
    prep_raw["pipeline"]["preprocessing"]["missing_value_diagnosis"]["lookback_window_size"] = _TOY_LOOKBACK
    prep_path.write_text(yaml.safe_dump(prep_raw, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # 4. vendor_symbols.csv: 실제 운영 행 중 대표 15종만 선별 유지
    vendor_path = meta_dir / "vendor_symbols.csv"
    with vendor_path.open("r", encoding="utf-8-sig", newline="") as src_handle:
        reader = csv.DictReader(src_handle)
        fieldnames = list(reader.fieldnames or ())
        selected_rows = [row for row in reader if row["job_id"] in _TOY_ACTIVE_JOB_IDS]
    assert len(selected_rows) == len(_TOY_ACTIVE_JOB_IDS)
    with vendor_path.open("w", encoding="utf-8", newline="") as dst_handle:
        writer = csv.DictWriter(dst_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected_rows)

    return config_dir


def _load_toy_config(
    config_dir: Path,
    *,
    silver_bucket: str = "data-pipeline-dev-silver",
    gold_bucket: str = "data-pipeline-dev-gold",
) -> ConfigManager:
    """격리된 ``tmp_path`` 설정 디렉토리에서 버킷 오버라이드가 적용된 통합 설정을 로드한다."""
    return load_config(
        env="dev",
        domains=["pipeline"],
        config_dir=config_dir,
        overrides={
            "global.storage.datasets.silver.bucket_name": silver_bucket,
            "global.storage.datasets.gold.bucket_name": gold_bucket,
        },
    )


def _build_manifest_store(cfg: ConfigManager, dataset_key: str, s3_settings: S3Settings) -> S3ManifestStore:
    dataset_cfg, backend_cfg = cfg.global_config.storage.resolve_s3_dataset(dataset_key)
    return S3ManifestStore(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        prefix=dataset_cfg.prefix,
        s3_settings=s3_settings,
        io_policy=backend_cfg.io_policy,
    )


def _make_ohlcv_raw_frame(
    dates: pd.DatetimeIndex,
    base_price: float,
    *,
    drift: float,
    amp: float,
    freq_a: float,
    phase: float = 0.0,
    include_volume: bool = True,
    include_trading_value: bool = True,
) -> pd.DataFrame:
    """결정론적 양수 OHLCV(고>=저, 비제로 분산) 원천 DataFrame을 생성한다."""
    rows: list[dict[str, Any]] = []
    for idx, dt in enumerate(dates):
        wave = amp * math.sin(idx * freq_a + phase) + (amp * 0.45) * math.cos(idx * (freq_a * 0.5))
        close = base_price * (1.0 + drift * idx + wave)
        op = close * (1.0 - 0.002 * math.sin(idx + 0.5))
        hi = max(op, close) * 1.008
        lo = min(op, close) * 0.992
        row: dict[str, Any] = {
            "trade_date": dt,
            "open": op,
            "high": hi,
            "low": lo,
            "close": close,
            "prev_close": close * 0.999,
        }
        if include_volume:
            vol = 300_000.0 + 18_000.0 * ((idx % 7) + 1)
            row["volume"] = vol
            if include_trading_value:
                row["trading_value"] = close * vol
        rows.append(row)
    return pd.DataFrame(rows)


def _make_macro_raw_frame(
    dates: pd.DatetimeIndex,
    base_value: float,
    *,
    drift: float,
    amp: float,
    freq_a: float,
    phase: float = 0.0,
) -> pd.DataFrame:
    """결정론적 거시·수급 시계열 원천 DataFrame을 생성한다."""
    return pd.DataFrame(
        {
            "trade_date": dates,
            "value": [
                base_value + drift * idx + amp * math.sin(idx * freq_a + phase)
                for idx in range(len(dates))
            ],
        }
    )


def _build_toy_silver_job_frames(
    trading_dates: pd.DatetimeIndex,
    monthly_dates: pd.DatetimeIndex,
) -> dict[str, dict[str, pd.DataFrame]]:
    """5대 도메인(시세·미국시세·원자재·크립토·국내수급·일간/월간 거시·주식) 원천 프레임을 생성한다."""
    asia_frames: dict[str, pd.DataFrame] = {
        "kis_kospi_daily": _make_ohlcv_raw_frame(
            trading_dates, 2500.0, drift=0.0022, amp=0.014, freq_a=0.72, phase=0.1
        ),
        "kis_vkospi_daily": _make_ohlcv_raw_frame(
            trading_dates, 17.5, drift=0.001, amp=0.06, freq_a=0.63, phase=0.5
        ),
        "kis_fx_krw_usd_daily": _make_ohlcv_raw_frame(
            trading_dates,
            1350.0,
            drift=0.0004,
            amp=0.005,
            freq_a=0.51,
            phase=0.3,
            include_volume=False,
            include_trading_value=False,
        ),
        "ecos_ktb_10y_daily": _make_macro_raw_frame(
            trading_dates, 3.40, drift=0.004, amp=0.05, freq_a=0.45, phase=0.2
        ),
        "ecos_ktb_3y_daily": _make_macro_raw_frame(
            trading_dates, 2.95, drift=0.003, amp=0.04, freq_a=0.52, phase=0.7
        ),
        "ecos_bok_base_rate_daily": _make_macro_raw_frame(
            trading_dates, 3.00, drift=0.001, amp=0.02, freq_a=0.30, phase=0.0
        ),
        "ecos_kr_cpi_all_monthly": _make_macro_raw_frame(
            monthly_dates, 112.0, drift=0.22, amp=0.15, freq_a=0.55, phase=0.2
        ),
        "kis_flow_kospi_foreign_daily": _make_macro_raw_frame(
            trading_dates, 120.0, drift=0.8, amp=45.0, freq_a=0.88, phase=0.4
        ),
        "kis_equity_samsung_daily": _make_ohlcv_raw_frame(
            trading_dates, 72000.0, drift=0.0018, amp=0.012, freq_a=0.68, phase=0.2
        ),
    }
    global_frames: dict[str, pd.DataFrame] = {
        "kis_nasdaq_composite_daily": _make_ohlcv_raw_frame(
            trading_dates,
            16000.0,
            drift=0.0026,
            amp=0.016,
            freq_a=0.79,
            phase=0.6,
            include_trading_value=False,
        ),
        "kis_us_vix_daily": _make_ohlcv_raw_frame(
            trading_dates,
            18.0,
            drift=0.0012,
            amp=0.07,
            freq_a=1.65,
            phase=1.1,
            include_trading_value=False,
        ),
        "kis_etf_gold_gld_daily": _make_ohlcv_raw_frame(
            trading_dates,
            240.0,
            drift=0.0015,
            amp=0.009,
            freq_a=0.61,
            phase=0.9,
            include_trading_value=False,
        ),
        "fred_us_treasury_10y_daily": _make_macro_raw_frame(
            trading_dates, 4.25, drift=0.005, amp=0.06, freq_a=0.47, phase=0.5
        ),
        "fred_us_treasury_2y_daily": _make_macro_raw_frame(
            trading_dates, 3.80, drift=0.004, amp=0.05, freq_a=0.54, phase=1.0
        ),
        "fred_us_base_rate_daily": _make_macro_raw_frame(
            trading_dates, 4.50, drift=0.001, amp=0.02, freq_a=0.28, phase=0.3
        ),
    }
    crypto_frames: dict[str, pd.DataFrame] = {
        "upbit_krw_btc_daily": _make_ohlcv_raw_frame(
            trading_dates, 120_000_000.0, drift=0.0030, amp=0.021, freq_a=0.67, phase=1.2
        ),
    }
    return {"asia": asia_frames, "global": global_frames, "crypto": crypto_frames}


def _seed_five_domain_silver_to_s3(
    *,
    cfg: ConfigManager,
    s3_settings: S3Settings,
    trading_dates: pd.DatetimeIndex,
    monthly_dates: pd.DatetimeIndex,
    manifest_execution_date: str,
    manifest_start_date: str | None = None,
    manifest_end_date: str | None = None,
    silver_table_mutator: Any = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """실제 ``build_silver_domain_tables``·``LoaderService``·``S3ManifestStore``로 5대 도메인 Silver를 S3에 적재한다."""
    assert cfg.pipeline is not None
    data_root = cfg.global_config.paths.data_root
    loader_service = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset="silver",
        s3_settings=s3_settings,
    )
    silver_manifest_store = _build_manifest_store(cfg, "silver", s3_settings)
    job_frames_by_market = _build_toy_silver_job_frames(trading_dates, monthly_dates)

    samsung_spec = ResolvedJobSpec(
        job_id="kis_equity_samsung_daily",
        source_id="kis_kospi200_daily",
        provider="KIS",
        schema_id="kis_domestic_equity",
        path="/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
        tr_id="FHKST03010100",
        domain="domestic-stock",
        chunk_size=100,
        base_date="20100101",
        frequency="D",
        params={"FID_INPUT_ISCD": "005930"},
        canonical_key="005930",
        asset_class="equity",
        schedule_group="asia",
        lookback_fetch_days=5,
        instrument_type=None,
        release_lag_days=0,
    )
    as_of_date = trading_dates[-1].date()
    loaded_by_market: dict[str, dict[str, pd.DataFrame]] = {}

    for market in ("asia", "global", "crypto"):
        specs = resolve_workflow_jobs(
            cfg.pipeline,
            f"silver_daily_{market}",
            data_root=data_root,
        )
        if market == "asia":
            specs = {**specs, "kis_equity_samsung_daily": samsung_spec}

        domain_tables = build_silver_domain_tables(
            job_frames_by_market[market],
            specs,
            schedule_group=market,
            as_of_date=as_of_date,
        )
        if silver_table_mutator is not None:
            domain_tables = silver_table_mutator(market, domain_tables)
        loaded_by_market[market] = domain_tables

        loaded_counts: dict[str, int] = {}
        for domain, domain_df in domain_tables.items():
            export_df = attach_date_partitions(
                domain_df,
                fallback_date=manifest_execution_date,
                partition_cols=MONTHLY_DATE_PARTITION_COLS,
            )
            dto = TransformedDTO(
                data=export_df,
                meta={
                    "layer": "silver",
                    "table_path": domain,
                    "filename": f"{market}.parquet",
                    "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                    "upsert_keys": ("job_id", "trade_date"),
                    "sort_by": ("trade_date", "job_id"),
                },
            )
            assert loader_service.execute_load(dto) is True
            loaded_counts[domain] = len(domain_df)

        silver_manifest_store.save_silver_manifest(
            SilverRunManifest(
                workflow_id=f"silver_daily_{market}",
                market=market,
                execution_date=manifest_execution_date,
                status=MANIFEST_SILVER_SUCCESS,
                created_at="2026-03-20T18:00:00+09:00",
                loaded_tables=loaded_counts,
                max_trade_date=trading_dates[-1].strftime("%Y-%m-%d"),
                start_date=manifest_start_date,
                end_date=manifest_end_date,
            )
        )
    return loaded_by_market


def _read_concat_parquet_by_prefix(
    fake_s3: _InMemoryFakeS3Client,
    bucket: str,
    prefix: str,
    sort_cols: Sequence[str],
) -> pd.DataFrame:
    """지정 S3 프리픽스 하위 모든 월별 Parquet을 역직렬화·결합·정렬 반환한다."""
    keys = [key for key in fake_s3.keys_in_bucket(bucket, prefix=prefix) if key.endswith(".parquet")]
    assert keys, f"S3 프리픽스 '{bucket}/{prefix}'에 Parquet 오브젝트가 없습니다."
    frames = [fake_s3.read_parquet(bucket, key) for key in keys]
    return pd.concat(frames, ignore_index=True).sort_values(list(sort_cols), kind="mergesort").reset_index(drop=True)


def _find_unauthorized_display_level_cols(
    feature_columns: Sequence[str],
    catalog_entries: Sequence[Mapping[str, Any]],
    *,
    allowed_market_keys: frozenset[str],
    allowed_macro_units: frozenset[str],
    allowed_macro_prefixes: tuple[str, ...],
) -> list[str]:
    """화이트리스트에 없는 시세 ``display_level`` 또는 거시 원시 ``value`` 혼입 컬럼 목록을 반환한다."""
    entry_by_job = {str(entry["job_id"]): entry for entry in catalog_entries}
    ohlcv_display_set = set(OHLCV_DISPLAY_LEVEL_COLS)
    unauthorized: list[str] = []

    for col in feature_columns:
        if col.startswith(("cross__", "rel_")) or "__" not in col:
            continue
        job_id, suffix = col.split("__", 1)
        entry = entry_by_job.get(job_id)
        if entry is None:
            continue
        domain = str(entry.get("domain") or "").strip().lower()
        if domain in {"market", "commodity", "crypto", "equity"}:
            if suffix in ohlcv_display_set:
                canonical_key = str(entry.get("canonical_key") or "").strip()
                if not (domain == "market" and suffix == "close" and canonical_key in allowed_market_keys):
                    unauthorized.append(col)
        elif domain == "macro" and suffix == "value":
            units = str(entry.get("units") or "").strip()
            if units not in allowed_macro_units and not any(
                job_id.startswith(prefix) for prefix in allowed_macro_prefixes
            ):
                unauthorized.append(col)
    return unauthorized


# ==============================================================================
# 흐름 1: 정상 E2E — Silver → Feature Store → Data Mart → Catalog
# ==============================================================================
def test_flow_1_silver_to_feature_store_to_data_mart_to_catalog_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5대 도메인 Silver S3 원장에서 Feature Store·Data Mart·양대 카탈로그까지 전 구간 실배선 검증한다."""
    # 준비 (Arrange) — 격리 설정, 인메모리 S3 바인딩 및 5대 도메인 Silver Parquet + 매니페스트 적재
    config_dir = _write_toy_mart_workspace(tmp_path)
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    s3_settings = _dummy_s3_settings()
    cfg = _load_toy_config(config_dir)
    silver_bucket = "data-pipeline-dev-silver"
    gold_bucket = "data-pipeline-dev-gold"
    eval_dates = _TOY_TRADING_DATES[_TOY_TRADING_DATES >= "2026-02-16"]
    start_str = eval_dates[0].strftime("%Y%m%d")
    end_str = eval_dates[-1].strftime("%Y%m%d")

    _seed_five_domain_silver_to_s3(
        cfg=cfg,
        s3_settings=s3_settings,
        trading_dates=_TOY_TRADING_DATES,
        monthly_dates=_TOY_MONTHLY_DATES,
        manifest_execution_date=end_str,
        manifest_start_date=start_str,
        manifest_end_date=end_str,
    )

    # 실행 (Act) — 실제 create_pipeline으로 GoldPipeline → GoldDataMartPipeline → publish_gold_catalog 순차 구동
    async def _run_chain() -> tuple[dict[str, Any], dict[str, Any]]:
        gold_fs = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        assert isinstance(gold_fs, GoldPipeline)
        async with gold_fs:
            fs_res = await gold_fs.run_batch(start_date=start_str, end_date=end_str)

        gold_dm = create_pipeline("gold_data_mart_kospi_swing_20d", cfg, s3_settings)
        assert isinstance(gold_dm, GoldDataMartPipeline)
        async with gold_dm:
            dm_res = await gold_dm.run_batch(start_date=start_str, end_date=end_str)
        return fs_res, dm_res

    fs_report, dm_report = asyncio.run(_run_chain())
    catalog_result = publish_gold_catalog(cfg, s3_settings)

    # 검증 (Assert) — Silver 5도메인 존재, Feature Store 5테이블, Data Mart 3테이블, Manifest, 양대 카탈로그 검증
    for domain in SILVER_DOMAINS:
        assert any(
            key.endswith(".parquet") for key in fake_s3.keys_in_bucket(silver_bucket, prefix=f"silver/{domain}/")
        )

    assert fs_report["status"] == STATUS_SUCCESS
    assert dm_report["status"] == STATUS_SUCCESS
    assert set(fs_report["loaded_tables"]) == {"macro", "market", "commodity", "crypto", "cross_domain"}
    assert set(dm_report["loaded_tables"]) == {"features", "targets", "masks"}

    # 1. Feature Store 5테이블 S3 바이트 역직렬화 검증(시세 66·거시 13·교차 5컬럼 + 수급 누적 포함)
    for ohlcv_domain in ("market", "commodity", "crypto"):
        fs_ohlcv = _read_concat_parquet_by_prefix(
            fake_s3, gold_bucket, f"gold/feature_store/{ohlcv_domain}/", ("trade_date", "job_id")
        )
        assert tuple(fs_ohlcv.columns) == OHLCV_PANEL_OUTPUT_COLS
        assert len(fs_ohlcv.columns) == 66
        assert not fs_ohlcv.duplicated(subset=["job_id", "trade_date"]).any()

    fs_macro = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/feature_store/macro/", ("trade_date", "job_id")
    )
    assert tuple(fs_macro.columns) == MACRO_PANEL_OUTPUT_COLS
    assert len(fs_macro.columns) == 13
    assert "ecos_kr_cpi_all_monthly" in set(fs_macro["job_id"])
    assert "kis_flow_kospi_foreign_daily" in set(fs_macro["job_id"])

    fs_cross = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/feature_store/cross_domain/", ("trade_date", "feature_id")
    )
    assert tuple(fs_cross.columns) == CROSS_DOMAIN_OUTPUT_COLS
    cross_ids = set(fs_cross["feature_id"])
    assert {
        "flow_kospi_foreign_cum_5d",
        "flow_kospi_foreign_cum_20d",
        "us_yield_spread_10y_2y",
        "kr_yield_spread_10y_3y",
        "nasdaq_kospi_lag_return_1d",
        "btc_nasdaq_correlation_20d",
        "month_sin",
    }.issubset(cross_ids)

    # 2. Data Mart 3테이블(features/targets/masks) S3 바이트 역직렬화 및 화이트리스트·PK 무중복 검증
    features_df = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/data_mart/kospi_swing_20d/features/", DATA_MART_PK_COLS
    )
    targets_df = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/data_mart/kospi_swing_20d/targets/", DATA_MART_PK_COLS
    )
    masks_df = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/data_mart/kospi_swing_20d/masks/", DATA_MART_PK_COLS
    )

    assert len(features_df) == len(eval_dates)
    assert len(masks_df) == len(eval_dates)
    assert not features_df.duplicated(subset=list(DATA_MART_PK_COLS)).any()
    assert not targets_df.duplicated(subset=list(DATA_MART_PK_COLS)).any()
    assert not masks_df.duplicated(subset=list(DATA_MART_PK_COLS)).any()
    assert set(features_df["entity_id"]) == {"KOSPI"}

    assert cfg.pipeline is not None
    dm_wf_cfg = cfg.pipeline.workflows["gold_data_mart_kospi_swing_20d"]
    assert isinstance(dm_wf_cfg, GoldDataMartWorkflowConfig)
    allowlist = dm_wf_cfg.bounded_level_allowlist
    static_entries = collect_static_catalog_entries(
        cfg.pipeline, data_root=cfg.global_config.paths.data_root
    )
    feature_only_cols = [col for col in features_df.columns if col not in DATA_MART_PK_COLS]
    unauthorized = _find_unauthorized_display_level_cols(
        feature_only_cols,
        static_entries,
        allowed_market_keys=frozenset(allowlist.market.canonical_keys),
        allowed_macro_units=frozenset(allowlist.macro.allowed_units),
        allowed_macro_prefixes=tuple(allowlist.macro.allowed_job_prefixes),
    )
    assert unauthorized == []
    assert "kis_us_vix_daily__close" in feature_only_cols
    assert "kis_vkospi_daily__close" in feature_only_cols
    assert "kis_flow_kospi_foreign_daily__value" in feature_only_cols
    assert "kis_kospi_daily__close" not in feature_only_cols
    assert "ecos_kr_cpi_all_monthly__value" not in feature_only_cols
    assert "rel_kospi__kis_nasdaq_composite_daily__excess_return_20d" in feature_only_cols

    # 전 피처 ±Inf 미잔존 및 도메인·교차·상대강도 대표 컬럼 실값(notna & isfinite) 채움 검증
    feature_matrix = features_df[feature_only_cols].to_numpy(dtype=float)
    assert not np.isinf(feature_matrix).any()
    for rep_col in (
        "kis_kospi_daily__log_return_1d",
        "kis_us_vix_daily__close",
        "kis_etf_gold_gld_daily__log_return_1d",
        "upbit_krw_btc_daily__log_return_1d",
        "ecos_ktb_10y_daily__value",
        "kis_flow_kospi_foreign_daily__value",
        "ecos_kr_cpi_all_monthly__value_yoy_pct",
        "cross__flow_kospi_foreign_cum_5d",
        "cross__us_yield_spread_10y_2y",
        "rel_kospi__kis_nasdaq_composite_daily__excess_return_5d",
    ):
        rep_series = features_df[rep_col]
        valid_vals = rep_series.dropna().to_numpy(dtype=float)
        assert valid_vals.size > 0, f"대표 컬럼 전량 결측 발생: {rep_col}"
        assert bool(np.isfinite(valid_vals).all()), f"대표 컬럼 비유한값 발생: {rep_col}"
        assert pd.notna(rep_series.iloc[-1]) and np.isfinite(float(rep_series.iloc[-1])), (
            f"최종 거래일 대표 컬럼 실값 누락: {rep_col}"
        )

    expected_target_cols = build_target_output_cols(_TOY_HORIZON)
    assert tuple(targets_df.columns) == expected_target_cols
    assert len(targets_df.columns) == 7
    assert bool(targets_df["is_confirmed"].all())
    assert (targets_df["target_end_date"] > targets_df["trade_date"]).all()
    raw_returns = targets_df[f"raw_return_{_TOY_HORIZON}d"].to_numpy(dtype=float)
    std_returns = targets_df[f"target_return_{_TOY_HORIZON}d"].to_numpy(dtype=float)
    assert bool(np.isfinite(raw_returns).all())
    assert bool(np.isfinite(std_returns).all())
    assert bool((np.abs(std_returns) <= float(dm_wf_cfg.clamp_sigma)).all())
    unconfirmed_tail = set(_TOY_TRADING_DATES[-_TOY_HORIZON:])
    assert set(targets_df["trade_date"]).isdisjoint(unconfirmed_tail)

    assert tuple(masks_df.columns) == DATA_MART_MASK_COLS
    assert len(masks_df.columns) == 9
    assert (masks_df["total_feature_count"] == len(feature_only_cols)).all()
    assert ((masks_df["missing_feature_ratio"] >= 0.0) & (masks_df["missing_feature_ratio"] < 1.0)).all()

    # 3. GoldRunManifest(SUCCESS) 계보 및 두 카탈로그 JSON 역직렬화 검증
    fs_manifest = fake_s3.read_json(gold_bucket, fs_report["manifest_key"])
    dm_manifest = fake_s3.read_json(gold_bucket, dm_report["manifest_key"])
    assert fs_manifest["status"] == MANIFEST_GOLD_SUCCESS
    assert dm_manifest["status"] == MANIFEST_GOLD_SUCCESS
    assert dm_manifest["upstream_manifests"] == {"gold_daily_feature_store": fs_report["manifest_key"]}

    fs_catalog_key = catalog_result["catalog_key"]
    dm_catalog_key = catalog_result["data_mart_catalog_keys"]["kospi_swing_20d"]
    assert fs_catalog_key == "gold/feature_store/_catalog/catalog.json"
    assert dm_catalog_key == "gold/data_mart/kospi_swing_20d/_catalog/catalog.json"

    fs_catalog = fake_s3.read_json(gold_bucket, fs_catalog_key)
    assert fs_catalog["layer"] == "gold"
    assert len(fs_catalog["cross_domain_features"]) == 38
    assert fs_catalog["tables"]["market"]["column_roles"] == dict(OHLCV_COLUMN_ROLES)
    assert fs_catalog["tables"]["macro"]["column_roles"] == dict(MACRO_COLUMN_ROLES)
    assert fs_catalog["tables"]["cross_domain"]["column_roles"]["value"] == "model_feature"

    dm_catalog = fake_s3.read_json(gold_bucket, dm_catalog_key)
    assert dm_catalog["layer"] == "gold_data_mart"
    assert dm_catalog["task_id"] == "kospi_swing_20d"
    assert dm_catalog["entity_id"] == "KOSPI"
    assert dm_catalog["tables"]["features"]["column_count"] == len(features_df.columns)
    assert dm_catalog["tables"]["features"]["row_count"] == len(features_df)
    assert dm_catalog["tables"]["targets"]["latest_confirmed_target_date"] == (
        targets_df["trade_date"].max().strftime("%Y-%m-%d")
    )
    assert dm_catalog["tables"]["targets"]["max_target_end_date"] == (
        targets_df["target_end_date"].max().strftime("%Y-%m-%d")
    )
    assert dm_catalog["tables"]["masks"]["avg_missing_feature_ratio"] == pytest.approx(
        round(float(masks_df["missing_feature_ratio"].mean()), 6)
    )
    assert dm_catalog["tables"]["masks"]["max_long_missing_feature_count"] == int(
        masks_df["long_missing_feature_count"].max()
    )


# ==============================================================================
# 흐름 2: 동치·소급 흐름 — RANGE 일괄 vs TODAY 일별 누적
# ==============================================================================
def test_flow_2_range_batch_vs_daily_today_equivalence_and_retroactive_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """월 경계를 걸친 RANGE 1회 실행과 일별 TODAY 누적 실행의 3테이블 비트 동치 및 T-H 소급 확정을 검증한다."""
    # 준비 (Arrange) — 고정 Feature Store를 생성한 뒤 두 독립 인메모리 S3 버킷(range vs today)에 복제
    config_dir = _write_toy_mart_workspace(tmp_path)
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    s3_settings = _dummy_s3_settings()

    silver_bucket = "data-pipeline-dev-silver-equiv"
    gold_range_bucket = "data-pipeline-dev-gold-range"
    gold_today_bucket = "data-pipeline-dev-gold-today"
    cfg_range = _load_toy_config(config_dir, silver_bucket=silver_bucket, gold_bucket=gold_range_bucket)
    cfg_today = _load_toy_config(config_dir, silver_bucket=silver_bucket, gold_bucket=gold_today_bucket)

    full_start = _TOY_TRADING_DATES[0].strftime("%Y%m%d")
    full_end = _TOY_TRADING_DATES[-1].strftime("%Y%m%d")
    _seed_five_domain_silver_to_s3(
        cfg=cfg_range,
        s3_settings=s3_settings,
        trading_dates=_TOY_TRADING_DATES,
        monthly_dates=_TOY_MONTHLY_DATES,
        manifest_execution_date=full_end,
        manifest_start_date=full_start,
        manifest_end_date=full_end,
    )

    # 1) 고정 Feature Store 1회 산출 후 두 독립 버킷에 동일 원장 복제
    async def _build_fixed_feature_store() -> dict[str, Any]:
        gold_fs = create_pipeline("gold_daily_feature_store", cfg_range, s3_settings)
        async with gold_fs:
            return await gold_fs.run_batch(start_date=full_start, end_date=full_end)

    fs_res = asyncio.run(_build_fixed_feature_store())
    assert fs_res["status"] == STATUS_SUCCESS
    fake_s3.copy_prefix(gold_range_bucket, gold_today_bucket, prefix="gold/feature_store/")

    # 2) 월 경계(2월 말 → 3월 초)를 가로지르는 평가 구간 [S, E] 선정 및 상류 매니페스트 등록
    # 2026-02-25(수) ~ 2026-03-10(화): 2월 3거래일 + 3월 7거래일 = 총 10거래일
    eval_dates = _TOY_TRADING_DATES[(_TOY_TRADING_DATES >= "2026-02-25") & (_TOY_TRADING_DATES <= "2026-03-10")]
    assert len(eval_dates) == 10
    eval_start_str = eval_dates[0].strftime("%Y%m%d")
    eval_end_str = eval_dates[-1].strftime("%Y%m%d")
    fs_loaded_tables = dict(fs_res["loaded_tables"])

    range_manifest_store = _build_manifest_store(cfg_range, "gold", s3_settings)
    range_manifest_store.save_gold_manifest(
        GoldRunManifest(
            workflow_id="gold_daily_feature_store",
            execution_date=eval_end_str,
            status=MANIFEST_GOLD_SUCCESS,
            created_at="2026-03-10T18:00:00+09:00",
            loaded_tables=fs_loaded_tables,
            evaluated_days=len(eval_dates),
            start_date=eval_start_str,
            end_date=eval_end_str,
        )
    )
    today_manifest_store = _build_manifest_store(cfg_today, "gold", s3_settings)
    for dt in eval_dates:
        today_manifest_store.save_gold_manifest(
            GoldRunManifest(
                workflow_id="gold_daily_feature_store",
                execution_date=dt.strftime("%Y%m%d"),
                status=MANIFEST_GOLD_SUCCESS,
                created_at=f"{dt:%Y-%m-%d}T18:00:00+09:00",
                loaded_tables=fs_loaded_tables,
                evaluated_days=1,
            )
        )

    # 실행 (Act) — 버킷 A: RANGE 1회 일괄 실행 vs 버킷 B: 매 거래일 TODAY 순차 누적 실행
    retroactive_boundary_check: dict[str, bool] = {}

    async def _run_range_and_today() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        dm_range = create_pipeline("gold_data_mart_kospi_swing_20d", cfg_range, s3_settings)
        async with dm_range:
            range_report = await dm_range.run_batch(start_date=eval_start_str, end_date=eval_end_str)

        dm_today = create_pipeline("gold_data_mart_kospi_swing_20d", cfg_today, s3_settings)
        today_reports: list[dict[str, Any]] = []
        async with dm_today:
            for dt in eval_dates:
                day_str = dt.strftime("%Y%m%d")
                rep = await dm_today.run_batch(execution_date=day_str)
                today_reports.append(rep)
                # 2026-02-27 실행 직후에는 2026-02-25(T) 타겟이 미확정이고, 3거래일 뒤 2026-03-02 실행 시 소급 확정됨을 확인
                if day_str == "20260227":
                    feb_targets = _read_concat_parquet_by_prefix(
                        fake_s3, gold_today_bucket, "gold/data_mart/kospi_swing_20d/targets/", DATA_MART_PK_COLS
                    )
                    retroactive_boundary_check["before_t_plus_h"] = (
                        pd.Timestamp("2026-02-25") not in set(feb_targets["trade_date"])
                    )
                elif day_str == "20260302":
                    mar_targets = _read_concat_parquet_by_prefix(
                        fake_s3, gold_today_bucket, "gold/data_mart/kospi_swing_20d/targets/", DATA_MART_PK_COLS
                    )
                    matched = mar_targets.loc[mar_targets["trade_date"] == pd.Timestamp("2026-02-25")]
                    retroactive_boundary_check["on_t_plus_h"] = (
                        len(matched) == 1 and matched["target_end_date"].iloc[0] == pd.Timestamp("2026-03-02")
                    )
        return range_report, today_reports

    range_report, today_reports = asyncio.run(_run_range_and_today())

    # 검증 (Assert) — S3 재판독 features·targets·masks 3테이블 비트 동치 및 최근 H거래일 미확정 차단
    assert range_report["status"] == STATUS_SUCCESS
    assert all(rep["status"] == STATUS_SUCCESS for rep in today_reports)
    assert retroactive_boundary_check == {"before_t_plus_h": True, "on_t_plus_h": True}

    # 월 경계(02월·03월) 양쪽 파티션 Parquet이 모두 생성되어 월별 Atomic PUT Upsert가 실배선되었는지 확인
    for table_name in ("features", "targets", "masks"):
        prefix = f"gold/data_mart/kospi_swing_20d/{table_name}/"
        range_keys = fake_s3.keys_in_bucket(gold_range_bucket, prefix=prefix)
        today_keys = fake_s3.keys_in_bucket(gold_today_bucket, prefix=prefix)
        assert range_keys == today_keys
        assert any("month=02/" in key for key in today_keys)
        assert any("month=03/" in key for key in today_keys)

        range_df = _read_concat_parquet_by_prefix(fake_s3, gold_range_bucket, prefix, DATA_MART_PK_COLS)
        today_df = _read_concat_parquet_by_prefix(fake_s3, gold_today_bucket, prefix, DATA_MART_PK_COLS)
        pd.testing.assert_frame_equal(today_df, range_df, check_exact=True)

    final_features = _read_concat_parquet_by_prefix(
        fake_s3, gold_today_bucket, "gold/data_mart/kospi_swing_20d/features/", DATA_MART_PK_COLS
    )
    final_targets = _read_concat_parquet_by_prefix(
        fake_s3, gold_today_bucket, "gold/data_mart/kospi_swing_20d/targets/", DATA_MART_PK_COLS
    )
    assert list(final_features["trade_date"]) == list(eval_dates)
    recent_unconfirmed = set(eval_dates[-_TOY_HORIZON:])
    assert set(final_targets["trade_date"]).isdisjoint(recent_unconfirmed)
    assert final_targets["target_end_date"].max() == eval_dates[-1]
    assert bool(final_targets["is_confirmed"].all())


# ==============================================================================
# 흐름 3: 선행 편향·격리 흐름 — 시차 시장 충격 + 조기 공시 차단
# ==============================================================================
def test_flow_3_lookahead_isolation_us_shock_and_early_release_clamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """당일 미국 시세 충격(T+1 06:00)과 T+1 조기 공시(available_at < trade_date)의 당일 무변화·익일 반영을 검증한다."""
    # 준비 (Arrange) — 동일 이력의 기준 버킷과 (a) T 미국 극단 충격 + (b) T+1 조기 공시 주입 버킷 구성
    config_dir = _write_toy_mart_workspace(tmp_path)
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    s3_settings = _dummy_s3_settings()

    # T = 2026-03-12(목), T+1 = 2026-03-13(금)까지 포함(워밍업 이후 구간 평가로 휴장 폴백 없이 인과 검증)
    dates_until_t1 = _TOY_TRADING_DATES[_TOY_TRADING_DATES <= "2026-03-13"]
    eval_dates_t1 = dates_until_t1[dates_until_t1 >= "2026-02-25"]
    day_t = pd.Timestamp("2026-03-12")
    day_t1 = pd.Timestamp("2026-03-13")
    start_str = eval_dates_t1[0].strftime("%Y%m%d")
    end_str = day_t1.strftime("%Y%m%d")

    cfg_base = _load_toy_config(
        config_dir,
        silver_bucket="data-pipeline-dev-silver-pit-base",
        gold_bucket="data-pipeline-dev-gold-pit-base",
    )
    cfg_shock = _load_toy_config(
        config_dir,
        silver_bucket="data-pipeline-dev-silver-pit-shock",
        gold_bucket="data-pipeline-dev-gold-pit-shock",
    )

    def _inject_shocks(market: str, domain_tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        mutated = {dom: df.copy() for dom, df in domain_tables.items()}
        # (a) 당일 T 미국 시세(available_at = T+1 06:00 KST)에 극단 상승 충격 주입
        if market == "global" and "market" in mutated:
            mkt = mutated["market"]
            nasdaq_t = (mkt["job_id"] == "kis_nasdaq_composite_daily") & (mkt["trade_date"] == day_t)
            for col in ("open", "high", "low", "close"):
                mkt.loc[nasdaq_t, col] = mkt.loc[nasdaq_t, col] * 2.5
            vix_t = (mkt["job_id"] == "kis_us_vix_daily") & (mkt["trade_date"] == day_t)
            for col in ("open", "high", "low", "close"):
                mkt.loc[vix_t, col] = mkt.loc[vix_t, col] * 4.0
        # (b) T+1 행에 조기 공시(available_at = T 09:00 KST < trade_date = T+1) 및 극단값 주입
        if market == "asia" and "macro" in mutated:
            mac = mutated["macro"]
            flow_t1 = (mac["job_id"] == "kis_flow_kospi_foreign_daily") & (mac["trade_date"] == day_t1)
            mac.loc[flow_t1, "value"] = 95_000.0
            mac.loc[flow_t1, "available_at"] = pd.Timestamp("2026-03-12 09:00:00")
            mac.loc[flow_t1, "as_of_date"] = day_t
        return mutated

    _seed_five_domain_silver_to_s3(
        cfg=cfg_base,
        s3_settings=s3_settings,
        trading_dates=dates_until_t1,
        monthly_dates=_TOY_MONTHLY_DATES,
        manifest_execution_date=end_str,
        manifest_start_date=start_str,
        manifest_end_date=end_str,
    )
    _seed_five_domain_silver_to_s3(
        cfg=cfg_shock,
        s3_settings=s3_settings,
        trading_dates=dates_until_t1,
        monthly_dates=_TOY_MONTHLY_DATES,
        manifest_execution_date=end_str,
        manifest_start_date=start_str,
        manifest_end_date=end_str,
        silver_table_mutator=_inject_shocks,
    )

    # 실행 (Act) — 기준·충격 양쪽 모두 실제 GoldPipeline → GoldDataMartPipeline 전체 연결 실행
    async def _run_full_gold(cfg_target: ConfigManager) -> tuple[dict[str, Any], dict[str, Any]]:
        gold_fs = create_pipeline("gold_daily_feature_store", cfg_target, s3_settings)
        async with gold_fs:
            fs_rep = await gold_fs.run_batch(start_date=start_str, end_date=end_str)
        gold_dm = create_pipeline("gold_data_mart_kospi_swing_20d", cfg_target, s3_settings)
        async with gold_dm:
            dm_rep = await gold_dm.run_batch(start_date=start_str, end_date=end_str)
        return fs_rep, dm_rep

    (base_fs, base_dm) = asyncio.run(_run_full_gold(cfg_base))
    (shock_fs, shock_dm) = asyncio.run(_run_full_gold(cfg_shock))

    # 검증 (Assert) — ① 충격·조기공시가 Feature Store에 실제 도달했음, ② 당일 T 비트 무변화, ③ display_level 0건, ④ T+1 반영
    assert base_fs["status"] == STATUS_SUCCESS and base_dm["status"] == STATUS_SUCCESS
    assert shock_fs["status"] == STATUS_SUCCESS and shock_dm["status"] == STATUS_SUCCESS

    shock_fs_market = _read_concat_parquet_by_prefix(
        fake_s3, "data-pipeline-dev-gold-pit-shock", "gold/feature_store/market/", ("trade_date", "job_id")
    )
    shock_nasdaq_fs = shock_fs_market.loc[
        (shock_fs_market["job_id"] == "kis_nasdaq_composite_daily") & (shock_fs_market["trade_date"] == day_t)
    ]
    assert len(shock_nasdaq_fs) == 1
    assert shock_nasdaq_fs["available_at"].iloc[0] == pd.Timestamp("2026-03-13 06:00:00")

    shock_fs_macro = _read_concat_parquet_by_prefix(
        fake_s3, "data-pipeline-dev-gold-pit-shock", "gold/feature_store/macro/", ("trade_date", "job_id")
    )
    early_flow_fs = shock_fs_macro.loc[
        (shock_fs_macro["job_id"] == "kis_flow_kospi_foreign_daily") & (shock_fs_macro["trade_date"] == day_t1)
    ]
    assert len(early_flow_fs) == 1
    assert early_flow_fs["available_at"].iloc[0] == pd.Timestamp("2026-03-12 09:00:00")

    base_features = _read_concat_parquet_by_prefix(
        fake_s3, "data-pipeline-dev-gold-pit-base", "gold/data_mart/kospi_swing_20d/features/", DATA_MART_PK_COLS
    )
    shock_features = _read_concat_parquet_by_prefix(
        fake_s3, "data-pipeline-dev-gold-pit-shock", "gold/data_mart/kospi_swing_20d/features/", DATA_MART_PK_COLS
    )
    base_masks = _read_concat_parquet_by_prefix(
        fake_s3, "data-pipeline-dev-gold-pit-base", "gold/data_mart/kospi_swing_20d/masks/", DATA_MART_PK_COLS
    )
    shock_masks = _read_concat_parquet_by_prefix(
        fake_s3, "data-pipeline-dev-gold-pit-shock", "gold/data_mart/kospi_swing_20d/masks/", DATA_MART_PK_COLS
    )

    # 당일 T 포함 과거 전 구간의 KRX features·masks 비트 완전 일치 (선행 편향 0건)
    pd.testing.assert_frame_equal(
        shock_features.loc[shock_features["trade_date"] <= day_t].reset_index(drop=True),
        base_features.loc[base_features["trade_date"] <= day_t].reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        shock_masks.loc[shock_masks["trade_date"] <= day_t].reset_index(drop=True),
        base_masks.loc[base_masks["trade_date"] <= day_t].reset_index(drop=True),
        check_exact=True,
    )

    # display_level 무단 혼입 0건 검증
    assert cfg_shock.pipeline is not None
    shock_dm_wf = cfg_shock.pipeline.workflows["gold_data_mart_kospi_swing_20d"]
    assert isinstance(shock_dm_wf, GoldDataMartWorkflowConfig)
    allowlist = shock_dm_wf.bounded_level_allowlist
    static_entries = collect_static_catalog_entries(
        cfg_shock.pipeline, data_root=cfg_shock.global_config.paths.data_root
    )
    feature_only_cols = [col for col in shock_features.columns if col not in DATA_MART_PK_COLS]
    assert (
        _find_unauthorized_display_level_cols(
            feature_only_cols,
            static_entries,
            allowed_market_keys=frozenset(allowlist.market.canonical_keys),
            allowed_macro_units=frozenset(allowlist.macro.allowed_units),
            allowed_macro_prefixes=tuple(allowlist.macro.allowed_job_prefixes),
        )
        == []
    )

    # 익일 T+1에는 (a) 미국 충격(시세·VIX·교차·상대강도)과 (b) 조기 공시 클램프 수급 충격이 모두 정상 반영
    base_t1 = base_features.loc[base_features["trade_date"] == day_t1].iloc[0]
    shock_t1 = shock_features.loc[shock_features["trade_date"] == day_t1].iloc[0]
    for col in (
        "kis_nasdaq_composite_daily__log_return_1d",
        "kis_us_vix_daily__close",
        "cross__nasdaq_kospi_lag_return_1d",
        "rel_kospi__kis_nasdaq_composite_daily__excess_return_5d",
        "kis_flow_kospi_foreign_daily__value",
        "cross__flow_kospi_foreign_cum_5d",
    ):
        assert float(shock_t1[col]) > float(base_t1[col]), f"익일 T+1 반영 누락: {col}"


# ==============================================================================
# 흐름 4: 실패·게이트 차단 흐름 — 상류 Gold 매니페스트·테이블 누락 Fail-Fast
# ==============================================================================
def test_flow_4_upstream_gold_manifest_and_missing_table_fail_fast_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """상류 매니페스트 미존재·FAILED(게이트 1) 및 기대 테이블 S3 결손(게이트 2) 차단과 S3 무오염을 검증한다."""
    # 준비 (Arrange) — 정상 Feature Store Parquets를 S3에 적재하되 매니페스트·테이블 결손 시나리오별 조건 구성
    config_dir = _write_toy_mart_workspace(tmp_path)
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    s3_settings = _dummy_s3_settings()
    silver_bucket = "data-pipeline-dev-silver-gate"
    gold_bucket = "data-pipeline-dev-gold-gate"
    cfg = _load_toy_config(config_dir, silver_bucket=silver_bucket, gold_bucket=gold_bucket)

    start_str = _TOY_TRADING_DATES[0].strftime("%Y%m%d")
    end_str = _TOY_TRADING_DATES[-1].strftime("%Y%m%d")
    _seed_five_domain_silver_to_s3(
        cfg=cfg,
        s3_settings=s3_settings,
        trading_dates=_TOY_TRADING_DATES,
        monthly_dates=_TOY_MONTHLY_DATES,
        manifest_execution_date=end_str,
        manifest_start_date=start_str,
        manifest_end_date=end_str,
    )

    async def _seed_feature_store() -> dict[str, Any]:
        gold_fs = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold_fs:
            return await gold_fs.run_batch(start_date=start_str, end_date=end_str)

    fs_res = asyncio.run(_seed_feature_store())
    assert fs_res["status"] == STATUS_SUCCESS
    gold_manifest_store = _build_manifest_store(cfg, "gold", s3_settings)

    # 게이트 1-b용 FAILED 상류 매니페스트(20260311) 준비 (20260310은 의도적으로 매니페스트 미존재 유지)
    failed_upstream_key = gold_manifest_store.save_gold_manifest(
        GoldRunManifest(
            workflow_id="gold_daily_feature_store",
            execution_date="20260311",
            status=MANIFEST_GOLD_FAILED,
            created_at="2026-03-11T18:00:00+09:00",
            loaded_tables={},
            error="upstream feature store failure",
        )
    )

    # 실행 (Act) — (a-1) 매니페스트 미존재 → (a-2) FAILED 매니페스트 → 기준일 1회 정상 적재 후 (b) macro 결손
    async def _run_gates() -> tuple[
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        list[str],
        dict[str, bytes],
        dict[str, bytes],
    ]:
        gold_dm = create_pipeline("gold_data_mart_kospi_swing_20d", cfg, s3_settings)
        assert isinstance(gold_dm, GoldDataMartPipeline)
        async with gold_dm:
            # 게이트 1-a: 상류 매니페스트 미존재 (Feature Store Parquet가 존재해도 Silent Fallback 금지)
            missing_manifest_res = await gold_dm.run_batch(execution_date="20260310")
            # 게이트 1-b: 상류 매니페스트 FAILED
            failed_manifest_res = await gold_dm.run_batch(execution_date="20260311")
            dm_keys_after_gate1 = fake_s3.keys_in_bucket(gold_bucket, prefix="gold/data_mart/")

            # 게이트 2 준비: 별도 정상 기준일(20260309) Data Mart가 이미 적재된 상태에서 20260312에 macro 결손 유도
            gold_manifest_store.save_gold_manifest(
                GoldRunManifest(
                    workflow_id="gold_daily_feature_store",
                    execution_date="20260309",
                    status=MANIFEST_GOLD_SUCCESS,
                    created_at="2026-03-09T18:00:00+09:00",
                    loaded_tables=dict(fs_res["loaded_tables"]),
                    evaluated_days=1,
                )
            )
            valid_seed_res = await gold_dm.run_batch(execution_date="20260309")
            assert valid_seed_res["status"] == STATUS_SUCCESS
            dm_snapshot_before_gate2 = fake_s3.snapshot_prefix(gold_bucket, prefix="gold/data_mart/")
            assert dm_snapshot_before_gate2

            removed_macro_keys = fake_s3.remove_prefix(gold_bucket, prefix="gold/feature_store/macro/")
            assert removed_macro_keys
            gold_manifest_store.save_gold_manifest(
                GoldRunManifest(
                    workflow_id="gold_daily_feature_store",
                    execution_date="20260312",
                    status=MANIFEST_GOLD_SUCCESS,
                    created_at="2026-03-12T18:00:00+09:00",
                    loaded_tables=dict(fs_res["loaded_tables"]),
                    evaluated_days=1,
                )
            )
            missing_table_res = await gold_dm.run_batch(execution_date="20260312")
            dm_snapshot_after_gate2 = fake_s3.snapshot_prefix(gold_bucket, prefix="gold/data_mart/")

        return (
            missing_manifest_res,
            failed_manifest_res,
            missing_table_res,
            dm_keys_after_gate1,
            dm_snapshot_before_gate2,
            dm_snapshot_after_gate2,
        )

    (
        missing_manifest_res,
        failed_manifest_res,
        missing_table_res,
        dm_keys_after_gate1,
        dm_snapshot_before_gate2,
        dm_snapshot_after_gate2,
    ) = asyncio.run(_run_gates())

    # 검증 (Assert) — 3개 실패 경로 모두 STATUS_FAIL_PROCESS · 하류 FAILED 매니페스트 · Data Mart 버킷 무오염
    assert missing_manifest_res["status"] == STATUS_FAIL_PROCESS
    assert missing_manifest_res["error_info"]["missing_manifest"] is True
    missing_dm_manifest = fake_s3.read_json(gold_bucket, missing_manifest_res["manifest_key"])
    assert missing_dm_manifest["status"] == MANIFEST_GOLD_FAILED
    assert missing_dm_manifest["error"]

    assert failed_manifest_res["status"] == STATUS_FAIL_PROCESS
    assert failed_manifest_res["error_info"]["status"] == MANIFEST_GOLD_FAILED
    failed_dm_manifest = fake_s3.read_json(gold_bucket, failed_manifest_res["manifest_key"])
    assert failed_dm_manifest["status"] == MANIFEST_GOLD_FAILED
    assert failed_dm_manifest["upstream_manifests"] == {"gold_daily_feature_store": failed_upstream_key}
    assert dm_keys_after_gate1 == []

    assert missing_table_res["status"] == STATUS_FAIL_PROCESS
    assert "macro" in missing_table_res["error_info"]["missing_tables"]
    gate2_dm_manifest = fake_s3.read_json(gold_bucket, missing_table_res["manifest_key"])
    assert gate2_dm_manifest["status"] == MANIFEST_GOLD_FAILED
    assert gate2_dm_manifest["upstream_manifests"] == {
        "gold_daily_feature_store": build_gold_manifest_key("gold", "gold_daily_feature_store", "20260312")
    }
    assert dm_snapshot_after_gate2 == dm_snapshot_before_gate2


# ==============================================================================
# 흐름 5: CLI·설정·스케줄 연동 흐름 — 실제 configs/ + schedules.yaml 배선
# ==============================================================================
def test_flow_5_real_config_schedules_static_schema_and_cli_etl_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """실제 configs/·schedules.yaml·354종 정적 스키마·다중 마트 전개 및 execute_etl_request 관통 실행을 검증한다."""
    # 준비 (Arrange) — ① 실제 운영 configs/·schedules.yaml 로드, ② CLI 실배선용 tmp_path 초소형 환경 준비
    monkeypatch.delenv("APP_CONFIG_DIR", raising=False)
    real_cfg = load_config(env="dev", domains=["pipeline"])
    assert real_cfg.pipeline is not None
    schedules_doc = yaml.safe_load((_REPO_ROOT / "infra" / "prod" / "schedules.yaml").read_text(encoding="utf-8"))
    schedules_by_name = {entry["name"]: entry["payload"] for entry in schedules_doc["schedules"]}
    global_gold_payload = schedules_by_name["bronze-silver-global-gold-feature-store"]
    s3_settings = _dummy_s3_settings()

    # 다중 마트 전개 검증용 보조 GoldDataMartWorkflowConfig 구성
    base_dm_wf = real_cfg.pipeline.workflows["gold_data_mart_kospi_swing_20d"]
    assert isinstance(base_dm_wf, GoldDataMartWorkflowConfig)
    second_dm_wf = base_dm_wf.model_copy(
        update={
            "task_id": "kosdaq_swing_20d",
            "entity_id": "KOSDAQ",
            "description": "KOSDAQ 20거래일 스윙 예측용 보조 Data Mart",
        }
    )
    multi_mart_workflows = {
        **real_cfg.pipeline.workflows,
        "gold_data_mart_kosdaq_swing_20d": second_dm_wf,
    }

    # ③ execute_etl_request 실배선용 tmp_path 초소형 설정 + 인메모리 S3 + Silver 시드 준비
    toy_config_dir = _write_toy_mart_workspace(tmp_path)
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    toy_cfg = _load_toy_config(toy_config_dir)
    cli_eval_dates = _TOY_TRADING_DATES[_TOY_TRADING_DATES >= "2026-02-16"]
    start_str = cli_eval_dates[0].strftime("%Y%m%d")
    end_str = cli_eval_dates[-1].strftime("%Y%m%d")
    _seed_five_domain_silver_to_s3(
        cfg=toy_cfg,
        s3_settings=s3_settings,
        trading_dates=_TOY_TRADING_DATES,
        monthly_dates=_TOY_MONTHLY_DATES,
        manifest_execution_date=end_str,
        manifest_start_date=start_str,
        manifest_end_date=end_str,
    )

    # 실행 (Act) — ① 4계층 스케줄·다중 마트 계획, ② 실제 354종 Data Mart 조립·정적 스키마, ③ CLI 엔트리포인트 관통 실행
    fixed_now_utc = datetime.datetime(2026, 3, 21, 5, 0, tzinfo=datetime.UTC)
    schedule_steps = plan_etl_steps(
        global_gold_payload["action"],
        layers=global_gold_payload["layers"],
        group=global_gold_payload["group"],
        timezone_name=global_gold_payload["timezone"],
        publish_catalog=global_gold_payload["publish_catalog"],
        available_workflows=real_cfg.pipeline.workflows,
        now_utc=fixed_now_utc,
    )
    multi_mart_steps = plan_etl_steps(
        "run",
        layers=["gold_data_mart", "gold_feature_store"],
        date="20260320",
        publish_catalog=True,
        catalog_layer="gold",
        available_workflows=multi_mart_workflows,
    )

    real_dm_pipeline = create_pipeline("gold_data_mart_kospi_swing_20d", real_cfg, s3_settings)
    assert isinstance(real_dm_pipeline, GoldDataMartPipeline)
    real_schema = resolve_static_mart_schema(
        real_dm_pipeline._catalog_entries,
        real_dm_pipeline._source_raw_cols,
        indicators=real_dm_pipeline._indicators,
        domains=real_dm_pipeline._workflow_config.domains,
        entity_id=real_dm_pipeline._workflow_config.entity_id,
        anchor_job_id=real_dm_pipeline._workflow_config.anchor_job_id,
        bounded_level_allowlist=real_dm_pipeline._workflow_config.bounded_level_allowlist,
        benchmark_relative_tier=real_dm_pipeline._workflow_config.benchmark_relative_tier,
    )

    monkeypatch.setenv("APP_CONFIG_DIR", str(toy_config_dir))
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-sk")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://fake-s3.local")
    cli_response = execute_etl_request(
        {
            "action": "backfill",
            "layers": ["gold_data_mart", "gold_feature_store"],
            "start_date": start_str,
            "end_date": end_str,
            "publish_catalog": True,
            "catalog_layer": "gold",
            "catalog_strict": True,
            "no_lock": False,
        }
    )

    # 검증 (Assert) — ① 4계층 위상 정렬·다중 마트 전개, ② 354종 8,900+ 정적 스키마, ③ CLI 관통 산출물·락 해제
    assert global_gold_payload["layers"] == ["bronze", "silver", "gold_feature_store", "gold_data_mart"]
    assert global_gold_payload["publish_catalog"] is True
    assert [(s.kind, s.target, s.extract_mode, s.execution_date) for s in schedule_steps] == [
        ("workflow", "bronze_daily_global", "TODAY", "20260320"),
        ("workflow", "silver_daily_global", "TODAY", "20260320"),
        ("workflow", "gold_daily_feature_store", "TODAY", "20260320"),
        ("workflow", "gold_data_mart_kospi_swing_20d", "TODAY", "20260320"),
        ("catalog", "all", None, None),
    ]
    assert [(s.kind, s.target) for s in multi_mart_steps] == [
        ("workflow", "gold_daily_feature_store"),
        ("workflow", "gold_data_mart_kospi_swing_20d"),
        ("workflow", "gold_data_mart_kosdaq_swing_20d"),
        ("catalog", "gold"),
    ]

    assert isinstance(real_dm_pipeline._preprocessor_service, PreprocessorService)
    assert isinstance(real_dm_pipeline._gold_manifest_store, S3ManifestStore)
    assert sum(1 for entry in real_dm_pipeline._catalog_entries if entry.get("is_active")) == 354
    assert len(real_schema.feature_columns) >= 8900
    assert len(real_schema.cross_domain_ids) == 38
    assert "kis_us_vix_daily__close" in real_schema.feature_columns
    assert "kis_vkospi_daily__close" in real_schema.feature_columns
    flow_value_cols = [
        col for col in real_schema.feature_columns if col.startswith("kis_flow_") and col.endswith("__value")
    ]
    assert len(flow_value_cols) == 6
    assert "kis_kospi_daily__close" not in real_schema.feature_columns
    real_allow = real_dm_pipeline._workflow_config.bounded_level_allowlist
    assert (
        _find_unauthorized_display_level_cols(
            real_schema.feature_columns,
            real_dm_pipeline._catalog_entries,
            allowed_market_keys=frozenset(real_allow.market.canonical_keys),
            allowed_macro_units=frozenset(real_allow.macro.allowed_units),
            allowed_macro_prefixes=tuple(real_allow.macro.allowed_job_prefixes),
        )
        == []
    )
    assert real_dm_pipeline._workflow_config.forecast_horizon_days == 20
    assert build_target_output_cols(real_dm_pipeline._workflow_config.forecast_horizon_days) == (
        "trade_date",
        "entity_id",
        "raw_return_20d",
        "target_return_20d",
        "target_end_date",
        "target_available_at",
        "is_confirmed",
    )

    # ③ execute_etl_request 관통 실행 응답·위상 순서·S3 락 획득/해제 및 실제 S3 산출물 검증
    gold_bucket = "data-pipeline-dev-gold"
    assert cli_response["status"] == STATUS_SUCCESS
    assert cli_response["warnings"] == []
    assert cli_response["lock"]["domain"] == "etl"
    assert cli_response["lock"]["scope"] == "pipeline"
    assert [(s["kind"], s["target"]) for s in cli_response["steps"]] == [
        ("workflow", "gold_daily_feature_store"),
        ("workflow", "gold_data_mart_kospi_swing_20d"),
        ("catalog", "gold"),
    ]
    assert [(r["step"]["target"], r["status"]) for r in cli_response["results"]] == [
        ("gold_daily_feature_store", STATUS_SUCCESS),
        ("gold_data_mart_kospi_swing_20d", STATUS_SUCCESS),
        ("gold", STATUS_SUCCESS),
    ]
    assert fake_s3.exists(gold_bucket, build_lock_key("etl", "pipeline")) is False

    cli_features = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/data_mart/kospi_swing_20d/features/", DATA_MART_PK_COLS
    )
    cli_targets = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/data_mart/kospi_swing_20d/targets/", DATA_MART_PK_COLS
    )
    cli_masks = _read_concat_parquet_by_prefix(
        fake_s3, gold_bucket, "gold/data_mart/kospi_swing_20d/masks/", DATA_MART_PK_COLS
    )
    assert tuple(cli_targets.columns) == build_target_output_cols(_TOY_HORIZON)
    assert tuple(cli_masks.columns) == DATA_MART_MASK_COLS
    assert list(cli_features["trade_date"]) == list(cli_eval_dates)
    assert list(cli_masks["trade_date"]) == list(cli_eval_dates)
    assert cli_targets["trade_date"].max() == cli_eval_dates[-1 - _TOY_HORIZON]
    assert cli_targets["target_end_date"].max() == cli_eval_dates[-1]
    assert bool(cli_targets["is_confirmed"].all())

    fs_catalog = fake_s3.read_json(gold_bucket, "gold/feature_store/_catalog/catalog.json")
    dm_catalog = fake_s3.read_json(gold_bucket, "gold/data_mart/kospi_swing_20d/_catalog/catalog.json")
    assert len(fs_catalog["cross_domain_features"]) == 38
    assert dm_catalog["tables"]["targets"]["latest_confirmed_target_date"] == (
        _TOY_TRADING_DATES[-1 - _TOY_HORIZON].strftime("%Y-%m-%d")
    )
