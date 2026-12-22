"""4API 데이터 보강(four_api_data_enrichment) 실배선 통합 테스트.

내부 프로덕션 모듈(config 로더, pipeline_factory, ExtractorService·KIS/ECOS/FRED 수집기,
Bronze/Silver/GoldPipeline, controls/manifest, controls/validators, controls/catalog,
Loader/Reader/TransformerService, silver_table_builder, feature_store_builder,
panel_features, cross_domain_features)을 모킹 없이 실제 연결(Real Wiring)한다.

외부 경계(Boto3 S3 클라이언트 생성부, AsyncHttpAdapter, KIS 토큰 캐시 디렉토리,
asyncio.sleep 대기)만 ``tmp_path``·``monkeypatch``·최소 인메모리 페이크로 격리한다.
"""

from __future__ import annotations

import asyncio
import csv
import functools
import io
import json
import math
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from botocore.exceptions import ClientError

from src.common.dtos import EXTRACT_MODE_RANGE, EXTRACT_MODE_TODAY
from src.config import ECOSSettings, FREDSettings, KISSettings, S3Settings, load_config
from src.config.schemas.config import ConfigManager
from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError
from src.extractor.adapters.auth import KISAuthStrategy
from src.pipeline.abstract_pipeline import STATUS_FAIL_PROCESS, STATUS_SUCCESS
from src.pipeline.controls.catalog import (
    GOLD_CATALOG_SUBKEY,
    SERIES_CATALOG_COLUMNS,
    SILVER_CATALOG_SERIES_SUBKEY,
    SILVER_CATALOG_TABLES_SUBKEY,
    build_gold_catalog_snapshot,
    collect_static_catalog_entries,
    publish_gold_catalog,
    publish_silver_catalog,
)
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_SUCCESS,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    MANIFEST_SILVER_FAILED,
    S3ManifestStore,
    build_gold_manifest_key,
    build_silver_manifest_key,
)
from src.pipeline.pipeline_factory import create_pipeline, resolve_workflow_jobs

# ==============================================================================
# Constants & Repository Root
# ==============================================================================
_REPO_ROOT: Path = Path(__file__).resolve().parents[4]
_CREATE_S3_CLIENT_TARGETS: tuple[str, ...] = (
    "src.common.s3.create_boto3_s3_client",
    "src.loader.providers.s3_zstd_loader.create_boto3_s3_client",
    "src.loader.providers.s3_parquet_loader.create_boto3_s3_client",
    "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
    "src.pipeline.controls.manifest.create_boto3_s3_client",
    "src.pipeline.controls.catalog.create_boto3_s3_client",
)
_VENDOR_HEADERS: tuple[str, ...] = (
    "job_id", "asset_class", "canonical_key", "provider", "source_id",
    "vendor_symbol", "schedule_group", "is_active", "release_lag_days", "tier",
)
_MACRO_HEADERS: tuple[str, ...] = (
    "series_id", "agency", "name", "country", "frequency",
    "units", "seasonal_adjustment", "status",
)
_SYMBOL_MASTER_HEADERS: tuple[str, ...] = ("symbol", "name")


# ==============================================================================
# External Boundary Isolators (Fake S3 & Fake Async HTTP)
# ==============================================================================
class _FakeListObjectsPaginator:
    """``list_objects_v2`` 페이지네이터 계약만 구현한 최소 인메모리 S3 페이지네이터."""

    def __init__(self, client: _InMemoryFakeS3Client) -> None:
        self._client = client

    def paginate(self, *, Bucket: str, Prefix: str = "", **_: Any) -> list[dict[str, Any]]:
        keys = self._client.keys_in_bucket(Bucket, prefix=Prefix)
        return [{"Contents": [{"Key": key} for key in keys]}] if keys else [{}]


class _InMemoryFakeS3Client:
    """실제 Zstd JSONL·Manifest JSON·Parquet·Catalog 바이트를 스레드 안전하게 보관하는 페이크 S3."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._objects: dict[tuple[str, str], bytes] = {}

    def upload_fileobj(self, Fileobj: Any, Bucket: str, Key: str, Config: Any = None) -> None:
        self.put_object(Bucket=Bucket, Key=Key, Body=Fileobj.read())

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str | None = None) -> dict[str, Any]:
        payload = Body if isinstance(Body, bytes) else bytes(Body)
        with self._lock:
            self._objects[(Bucket, Key)] = payload
        return {"ETag": f'"{len(payload)}"'}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        with self._lock:
            raw = self._objects.get((Bucket, Key))
        if raw is None:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": f"Key not found: {Bucket}/{Key}"}},
                "GetObject",
            )
        return {"Body": io.BytesIO(raw)}

    def get_paginator(self, operation_name: str) -> _FakeListObjectsPaginator:
        if operation_name != "list_objects_v2":
            raise NotImplementedError(f"Unsupported paginator: {operation_name}")
        return _FakeListObjectsPaginator(self)

    def keys_in_bucket(self, bucket: str, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(k for b, k in self._objects if b == bucket and k.startswith(prefix))

    def get_bytes(self, bucket: str, key: str) -> bytes:
        with self._lock:
            return self._objects[(bucket, key)]

    def read_json(self, bucket: str, key: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(bucket, key).decode("utf-8"))

    def read_parquet(self, bucket: str, key: str) -> pd.DataFrame:
        return pq.read_table(io.BytesIO(self.get_bytes(bucket, key))).to_pandas()

    def read_concat_parquet(self, bucket: str, prefix: str) -> pd.DataFrame:
        keys = [k for k in self.keys_in_bucket(bucket, prefix=prefix) if k.endswith(".parquet")]
        assert keys, f"No parquet files found under s3://{bucket}/{prefix}"
        return pd.concat([self.read_parquet(bucket, key) for key in keys], ignore_index=True)


class _FakeAsyncHttpClient:
    """``IHttpClient`` 계약으로 외부 HTTP GET/POST 호출만 격리·기록하는 최소 비동기 클라이언트."""

    def __init__(self, get_handler: Callable[[str, dict[str, Any] | None, dict[str, Any] | None], Any]) -> None:
        self._get_handler = get_handler
        self.get_requests: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = []

    async def get(self, url: str, headers: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> Any:
        req_headers = dict(headers) if headers is not None else None
        req_params = dict(params) if params is not None else None
        self.get_requests.append((url, req_headers, req_params))
        return self._get_handler(url, req_headers, req_params)

    async def post(self, url: str, headers: dict[str, Any] | None = None, data: dict[str, Any] | None = None) -> Any:
        if url.endswith("/oauth2/tokenP"):
            return {"access_token": "fake-kis-access-token", "access_token_token_expired": "2099-12-31 23:59:59"}
        raise AssertionError(f"Unexpected POST request: {url}")

    async def close(self) -> None:
        return None


def _bind_external_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_s3: _InMemoryFakeS3Client,
    fake_http: _FakeAsyncHttpClient,
) -> list[float]:
    """S3 생성부 6곳·HTTP 어댑터·KIS 토큰 캐시 경로·asyncio.sleep만 격리한다."""
    for target in _CREATE_S3_CLIENT_TARGETS:
        monkeypatch.setattr(target, lambda region, s3_settings, io_policy=None: fake_s3)
    monkeypatch.setattr("src.extractor.adapters.http_client.AsyncHttpAdapter", lambda *a, **kw: fake_http)
    monkeypatch.setattr(
        "src.extractor.adapters.auth.KISAuthStrategy",
        functools.partial(KISAuthStrategy, cache_dir=tmp_path / "kis_token_cache"),
    )
    sleep_delays: list[float] = []

    async def _noop_sleep(delay: float, result: Any = None) -> Any:
        sleep_delays.append(float(delay))
        return result

    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    return sleep_delays


def _dummy_credentials() -> tuple[S3Settings, dict[str, Any]]:
    s3_settings = S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk", S3_ENDPOINT_URL="http://fake-s3.local")
    providers = {
        "KIS": KISSettings(KIS_APP_KEY="kk", KIS_APP_SECRET="ks", KIS_BASE_URL="https://kis.fake.local"),
        "FRED": FREDSettings(FRED_API_KEY="fk", FRED_BASE_URL="https://fred.fake.local"),
        "ECOS": ECOSSettings(ECOS_API_KEY="ek", ECOS_BASE_URL="https://ecos.fake.local"),
    }
    return s3_settings, providers


# ==============================================================================
# Isolated Workspace & Compact Fixture Builders
# ==============================================================================
def _vendor_row(
    job_id: str,
    asset_class: str,
    canonical_key: str,
    provider: str,
    source_id: str,
    vendor_symbol: str,
    schedule_group: str,
    *,
    is_active: str = "true",
    release_lag_days: str = "",
    tier: str = "core",
) -> dict[str, str]:
    return {
        "job_id": job_id, "asset_class": asset_class, "canonical_key": canonical_key,
        "provider": provider, "source_id": source_id, "vendor_symbol": vendor_symbol,
        "schedule_group": schedule_group, "is_active": is_active,
        "release_lag_days": release_lag_days, "tier": tier,
    }


def _macro_row(series_id: str, agency: str, name: str, frequency: str, country: str = "KR") -> dict[str, str]:
    return {
        "series_id": series_id, "agency": agency, "name": name, "country": country,
        "frequency": frequency, "units": "Unit", "seasonal_adjustment": "NSA", "status": "ACTIVE",
    }


def _catalog_spec(
    source_id: str,
    master_file: str,
    master_key_column: str,
    param_columns: Mapping[str, str],
    *,
    master_frequency_column: str | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "file": "data/metadata/vendor.csv",
        "filter": {"source_id": source_id},
        "master_file": master_file,
        "master_key_column": master_key_column,
        "canonical_key_column": "canonical_key",
        "job_id_column": "job_id",
        "schedule_group_column": "schedule_group",
        "enabled_column": "is_active",
        "release_lag_days_column": "release_lag_days",
        "param_columns": dict(param_columns),
    }
    if master_frequency_column is not None:
        spec["master_frequency_column"] = master_frequency_column
    return spec


def _standard_sources(
    *names: str,
    ecos_lag_days: int = 52,
    overseas_chunk_size: int = 80,
    overseas_overlap_days: int = 14,
) -> dict[str, dict[str, Any]]:
    """흐름 1~3 공용 최소 소스 명세 맵에서 요청된 소스만 선택 반환한다."""
    all_sources: dict[str, dict[str, Any]] = {
        "kis_flow_kospi_foreign": {
            "enabled": True, "asset_class": "macro", "provider": "KIS", "domain": "domestic-stock",
            "schema_id": "kis_flow_foreign", "description": "KIS 외국인 순매수",
            "path": "/uapi/domestic-stock/v1/quotations/inquire-investor-daily-by-market",
            "tr_id": "FHPTJ04040000", "chunk_size": 300, "base_date": "20100101",
            "lookback_fetch_days": 5, "release_lag_days": 0,
            "catalog": _catalog_spec(
                "kis_flow_kospi_foreign", "data/metadata/macro.csv", "series_id",
                {"FID_INPUT_ISCD_1": "vendor_symbol"}, master_frequency_column="frequency",
            ),
            "params": {
                "FID_COND_MRKT_DIV_CODE": "U", "FID_INPUT_ISCD": "0001",
                "FID_INPUT_DATE_1": "$END_DATE", "FID_INPUT_DATE_2": "$START_DATE", "FID_INPUT_ISCD_2": "0001",
            },
        },
        "ecos_monthly": {
            "enabled": True, "asset_class": "macro", "provider": "ECOS", "schema_id": "ecos_series",
            "frequency": "M", "description": "ECOS 월별", "path": "/StatisticSearch",
            "chunk_size": 10000, "base_date": "20000101", "lookback_fetch_days": 90,
            "release_lag_days": ecos_lag_days,
            "catalog": _catalog_spec(
                "ecos_monthly", "data/metadata/macro.csv", "series_id",
                {"series_id": "vendor_symbol"}, master_frequency_column="frequency",
            ),
            "params": {"cycle": "M", "start_date": "$START_DATE", "end_date": "$END_DATE"},
        },
        "fred_daily": {
            "enabled": True, "asset_class": "macro", "provider": "FRED", "schema_id": "fred_series",
            "description": "FRED 일별", "path": "/series/observations",
            "chunk_size": 3650, "base_date": "20000101", "lookback_fetch_days": 5,
            "catalog": _catalog_spec(
                "fred_daily", "data/metadata/macro.csv", "series_id",
                {"series_id": "vendor_symbol"}, master_frequency_column="frequency",
            ),
            "params": {"frequency": "d", "observation_start": "$START_DATE_DASH", "observation_end": "$END_DATE_DASH"},
        },
        "fred_commodity_daily": {
            "enabled": True, "asset_class": "commodity", "provider": "FRED", "schema_id": "fred_commodity_series",
            "description": "FRED 일간 원자재 현물", "path": "/series/observations",
            "chunk_size": 3650, "base_date": "20000101", "lookback_fetch_days": 100, "release_lag_days": 1,
            "catalog": _catalog_spec(
                "fred_commodity_daily", "data/metadata/commodities.csv", "symbol",
                {"series_id": "vendor_symbol"},
            ),
            "params": {"frequency": "d", "observation_start": "$START_DATE_DASH", "observation_end": "$END_DATE_DASH"},
        },
        "kis_commodity_etf_ams": {
            "enabled": True, "asset_class": "commodity", "provider": "KIS", "domain": "overseas-price",
            "schema_id": "kis_overseas_equity", "description": "KIS 해외 원자재 ETF",
            "path": "/uapi/overseas-price/v1/quotations/dailyprice", "tr_id": "HHDFS76240000",
            "chunk_size": 100, "base_date": "20050101", "lookback_fetch_days": 5,
            "catalog": _catalog_spec(
                "kis_commodity_etf_ams", "data/metadata/commodities.csv", "symbol",
                {"SYMB": "vendor_symbol"},
            ),
            "params": {"AUTH": "", "EXCD": "AMS", "GUBN": "0", "BYMD": "$END_DATE", "MODP": "1"},
        },
        "kis_domestic_index": {
            "enabled": True, "asset_class": "market", "instrument_type": "index", "provider": "KIS",
            "domain": "domestic-stock", "schema_id": "kis_domestic_index", "description": "KIS 국내 지수",
            "path": "/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice",
            "tr_id": "FHKUP03500100", "chunk_size": 60, "base_date": "20000101", "lookback_fetch_days": 5,
            "catalog": _catalog_spec(
                "kis_domestic_index", "data/metadata/indices.csv", "symbol",
                {"FID_INPUT_ISCD": "vendor_symbol"},
            ),
            "params": {
                "FID_COND_MRKT_DIV_CODE": "U", "FID_INPUT_DATE_1": "$START_DATE",
                "FID_INPUT_DATE_2": "$END_DATE", "FID_PERIOD_DIV_CODE": "D",
            },
        },
        "kis_overseas_index": {
            "enabled": True, "asset_class": "market", "instrument_type": "index", "provider": "KIS",
            "domain": "overseas-price", "schema_id": "kis_overseas_index", "description": "KIS 해외 지수",
            "path": "/uapi/overseas-price/v1/quotations/inquire-daily-chartprice",
            "tr_id": "FHKST03030100", "chunk_size": overseas_chunk_size,
            "chunk_overlap_days": overseas_overlap_days, "base_date": "20000101", "lookback_fetch_days": 5,
            "catalog": _catalog_spec(
                "kis_overseas_index", "data/metadata/indices.csv", "symbol",
                {"FID_INPUT_ISCD": "vendor_symbol"},
            ),
            "params": {
                "FID_COND_MRKT_DIV_CODE": "N", "FID_INPUT_DATE_1": "$START_DATE",
                "FID_INPUT_DATE_2": "$END_DATE", "FID_PERIOD_DIV_CODE": "D",
            },
        },
    }
    return {name: all_sources[name] for name in names}


def _two_market_workflows(domains: list[str] | None, *, include_global: bool = True) -> dict[str, Any]:
    markets = ("asia", "global") if include_global else ("asia",)
    workflows: dict[str, Any] = {}
    for market in markets:
        workflows[f"bronze_daily_{market}"] = {
            "description": f"{market} bronze", "layer": "bronze", "target_dataset": "bronze",
            "selector": {"schedule_group": market, "enabled_only": True},
            "concurrency": 4, "min_success_rate": 1.0,
        }
        workflows[f"silver_daily_{market}"] = {
            "description": f"{market} silver", "layer": "silver",
            "upstream": f"bronze_daily_{market}", "source_dataset": "bronze", "target_dataset": "silver",
        }
    if domains is not None:
        workflows["gold_daily_feature_store"] = {
            "description": "gold feature store", "layer": "gold",
            "upstream": [f"silver_daily_{m}" for m in markets],
            "source_dataset": "silver", "target_dataset": "gold", "target_subpath": "feature_store",
            "lookback_trading_days": 70, "max_search_days": 150,
            "domain_search_days": {"macro": 540}, "domains": domains,
        }
    return workflows


def _build_isolated_config(
    root: Path,
    *,
    sources: Mapping[str, Any],
    workflows: Mapping[str, Any],
    vendor_rows: Sequence[Mapping[str, Any]],
    indicators: Mapping[str, Any] | None = None,
    macro_rows: Sequence[Mapping[str, Any]] = (),
    commodity_rows: Sequence[Mapping[str, Any]] = (),
    index_rows: Sequence[Mapping[str, Any]] = (),
) -> tuple[ConfigManager, Path]:
    """실제 전역·전처리·스키마 YAML을 복사하고 최소 소스·워크플로우·CSV를 격리 작성해 로드한다."""
    config_dir, data_dir = root / "configs", root / "data"
    meta_dir = data_dir / "metadata"
    (config_dir / "env").mkdir(parents=True, exist_ok=True)
    (config_dir / "pipeline" / "sources").mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    for rel in ("global.yaml", "env/dev.yaml", "pipeline/preprocessing.yaml", "pipeline/schemas.yaml"):
        shutil.copy2(_REPO_ROOT / "configs" / rel, config_dir / rel)

    def _dump(path: Path, payload: Mapping[str, Any]) -> None:
        path.write_text(yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True), encoding="utf-8")

    _dump(config_dir / "pipeline" / "sources" / "test_sources.yaml", {"pipeline": {"sources": dict(sources)}})
    _dump(config_dir / "pipeline" / "workflows.yaml", {"pipeline": {"workflows": dict(workflows)}})
    _dump(config_dir / "pipeline" / "indicators.yaml", {"pipeline": {"indicators": dict(indicators or {})}})

    for filename, headers, rows in (
        ("vendor.csv", _VENDOR_HEADERS, vendor_rows),
        ("macro.csv", _MACRO_HEADERS, macro_rows),
        ("commodities.csv", _SYMBOL_MASTER_HEADERS, commodity_rows),
        ("indices.csv", _SYMBOL_MASTER_HEADERS, index_rows),
    ):
        with (meta_dir / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(headers))
            writer.writeheader()
            writer.writerows(rows)

    cfg = load_config(
        env="dev", domains=["pipeline"], config_dir=config_dir,
        overrides={"global.paths.data_root": str(data_dir)},
    )
    return cfg, meta_dir / "vendor.csv"


def _manifest_store(cfg: ConfigManager, dataset_key: str, s3_settings: S3Settings) -> tuple[S3ManifestStore, str]:
    dataset_cfg, backend_cfg = cfg.global_config.storage.resolve_s3_dataset(dataset_key)
    store = S3ManifestStore(
        bucket_name=dataset_cfg.bucket_name, region=backend_cfg.region,
        prefix=dataset_cfg.prefix, s3_settings=s3_settings, io_policy=backend_cfg.io_policy,
    )
    return store, dataset_cfg.bucket_name


def _kis_overseas_index_row(date_str: str) -> dict[str, str]:
    return {
        "stck_bsop_date": date_str, "ovrs_nmix_oprc": "500.0", "ovrs_nmix_hgpr": "510.0",
        "ovrs_nmix_lwpr": "495.0", "ovrs_nmix_prpr": "505.0", "acml_vol": "1000.0",
    }


async def _run_batch_once(pipeline: Any, **kwargs: Any) -> dict[str, Any]:
    async with pipeline:
        return await pipeline.run_batch(**kwargs)


async def _run_medallion_markets(
    *,
    cfg: ConfigManager,
    project_root: Path,
    s3_settings: S3Settings,
    provider_settings: Mapping[str, Any],
    markets: Sequence[str],
    execution_date: str | None = None,
    extract_mode: str = EXTRACT_MODE_TODAY,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    bronze_res: dict[str, dict[str, Any]] = {}
    silver_res: dict[str, dict[str, Any]] = {}
    for market in markets:
        bronze = create_pipeline(
            f"bronze_daily_{market}", cfg, s3_settings, provider_settings,
            project_root=project_root, extract_mode=extract_mode,
        )
        bronze_res[market] = await _run_batch_once(
            bronze, execution_date=execution_date, extract_mode=extract_mode, start_date=start_date, end_date=end_date
        )
        silver = create_pipeline(f"silver_daily_{market}", cfg, s3_settings, project_root=project_root)
        silver_res[market] = await _run_batch_once(
            silver, execution_date=execution_date, start_date=start_date, end_date=end_date
        )
    gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings, project_root=project_root)
    gold_res = await _run_batch_once(gold, execution_date=execution_date, start_date=start_date, end_date=end_date)
    return bronze_res, silver_res, gold_res


# ==============================================================================
# 흐름 1: 정상 흐름 — 확장 4API 수집 → Silver → Gold → 카탈로그 종단
# ==============================================================================
def test_flow_1_enrichment_bronze_silver_gold_and_catalog_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 확장 4API 소스·행별 release_lag_days(기본 52 vs 오버라이드 53)·격리 경계 구성
    # 기준일 2026-05-22(금): 평가 가용 창 (2026-05-21 16:00, 2026-05-22 16:00]
    # 202603 → 말일 2026-03-31: lag=52 → 2026-05-22 09:00(포함), lag=53 → 2026-05-23 09:00(PIT 제외)
    execution_date = "20260522"
    cfg, _ = _build_isolated_config(
        tmp_path,
        sources=_standard_sources(
            "kis_flow_kospi_foreign", "ecos_monthly", "kis_overseas_index",
            "fred_commodity_daily", "kis_commodity_etf_ams", ecos_lag_days=52,
        ),
        workflows=_two_market_workflows(["macro", "market", "commodity"]),
        indicators={
            "copper_gold_ratio": {
                "description": "구리/금 비율", "category": "cross_asset_ratio", "operation": "ratio_minus_one",
                "left_job": "kis_etf_copper_daily", "left_col": "close",
                "right_job": "kis_etf_gold_daily", "right_col": "close",
            },
            "flow_minus_macro_spread": {
                "description": "수급-거시 스프레드", "category": "flow_spread", "operation": "spread",
                "left_job": "kis_flow_kospi_foreign_daily", "left_col": "value",
                "right_job": "ecos_multi_fast_monthly", "right_col": "value",
            },
        },
        vendor_rows=[
            _vendor_row("kis_flow_kospi_foreign_daily", "macro", "FLOW_FRGN", "KIS", "kis_flow_kospi_foreign", "KSP", "asia"),
            _vendor_row("ecos_multi_fast_monthly", "macro", "ECOS_FAST", "ECOS", "ecos_monthly", "401Y015/AA/BB/CC", "asia"),
            _vendor_row("ecos_multi_lagged_monthly", "macro", "ECOS_LAGGED", "ECOS", "ecos_monthly", "401Y015/DD/EE/FF", "asia", release_lag_days="53", tier="aux"),
            _vendor_row("kis_spx_daily", "market", "SPX", "KIS", "kis_overseas_index", "SPX", "global"),
            _vendor_row("fred_wti_spot_daily", "commodity", "WTI", "FRED", "fred_commodity_daily", "DCOILWTICO", "global"),
            _vendor_row("kis_etf_copper_daily", "commodity", "CPER", "KIS", "kis_commodity_etf_ams", "CPER", "global"),
            _vendor_row("kis_etf_gold_daily", "commodity", "GLD", "KIS", "kis_commodity_etf_ams", "GLD", "global"),
        ],
        macro_rows=[
            _macro_row("FLOW_FRGN", "KRX", "외국인 순매수", "D"),
            _macro_row("ECOS_FAST", "BOK", "월별 다중세그먼트 기본지연", "M"),
            _macro_row("ECOS_LAGGED", "BOK", "월별 다중세그먼트 장기지연", "M"),
        ],
        commodity_rows=[{"symbol": "WTI", "name": "WTI 현물"}, {"symbol": "CPER", "name": "구리 ETF"}, {"symbol": "GLD", "name": "금 ETF"}],
        index_rows=[{"symbol": "SPX", "name": "S&P 500"}],
    )

    # FRED 일간 원자재 64영업일(유효 62 + 중간 "." 결측 2): 2026-05-20(avail=05-22 06:00)에서 60일 롤링 산출
    fred_observations: list[dict[str, str]] = []
    valid_closes: list[float] = []
    for idx, dt in enumerate(pd.bdate_range(end="2026-05-20", periods=64)):
        if idx in {20, 40}:
            fred_observations.append({"date": dt.strftime("%Y-%m-%d"), "value": "."})
        else:
            price = 64.0 + (idx % 4) * 1.5 + idx * 0.25
            valid_closes.append(price)
            fred_observations.append({"date": dt.strftime("%Y-%m-%d"), "value": str(price)})
    expected_lr60 = math.log(valid_closes[-1] / valid_closes[-61])

    kis_flow_attempts = 0
    spx_windows: list[tuple[str, str]] = []

    def _http_handler(url: str, headers: dict[str, Any] | None, params: dict[str, Any] | None) -> Any:
        nonlocal kis_flow_attempts
        tr_id = (headers or {}).get("tr_id")
        if tr_id == "FHPTJ04040000":
            kis_flow_attempts += 1
            if kis_flow_attempts == 1:
                return {"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수 초과"}
            return {
                "rt_cd": "0",
                "output": [
                    {"stck_bsop_date": "20260521", "frgn_ntby_tr_pbmn": "75.0"},
                    {"stck_bsop_date": "20260522", "frgn_ntby_tr_pbmn": "-125.0"},
                ],
            }
        if tr_id == "FHKST03030100" and params is not None:
            spx_windows.append((str(params["FID_INPUT_DATE_1"]), str(params["FID_INPUT_DATE_2"])))
            return {"rt_cd": "0", "output2": [_kis_overseas_index_row("20260521"), _kis_overseas_index_row("20260521")]}
        if tr_id == "HHDFS76240000" and params is not None:
            close_val = "30.0" if params["SYMB"] == "CPER" else "24.0"
            return {"rt_cd": "0", "output2": [{"xymd": "20260521", "open": close_val, "high": close_val, "low": close_val, "clos": close_val, "tvol": "500.0", "tamt": "12000.0"}]}
        if "401Y015/M/" in url and url.endswith("/AA/BB/CC"):
            return {"StatisticSearch": {"list_total_count": 1, "row": [{"TIME": "202603", "DATA_VALUE": "100.0"}]}}
        if "401Y015/M/" in url and url.endswith("/DD/EE/FF"):
            return {"StatisticSearch": {"list_total_count": 1, "row": [{"TIME": "202603", "DATA_VALUE": "9999.0"}]}}
        if "fred.fake.local" in url:
            return {"count": len(fred_observations), "offset": 0, "limit": 100000, "observations": fred_observations}
        raise AssertionError(f"Unexpected GET: url={url}, tr_id={tr_id}, params={params}")

    fake_s3 = _InMemoryFakeS3Client()
    fake_http = _FakeAsyncHttpClient(_http_handler)
    sleep_delays = _bind_external_boundaries(monkeypatch, tmp_path, fake_s3, fake_http)
    s3_settings, provider_settings = _dummy_credentials()
    bronze_store, _ = _manifest_store(cfg, "bronze", s3_settings)
    _, silver_bucket = _manifest_store(cfg, "silver", s3_settings)
    gold_store, gold_bucket = _manifest_store(cfg, "gold", s3_settings)

    # 실행 (Act) — Bronze → Silver → Gold 실행 후 후속 pa.null() 보조 파티션 적재 및 카탈로그 발행
    bronze_res, silver_res, gold_res = asyncio.run(
        _run_medallion_markets(
            cfg=cfg, project_root=tmp_path, s3_settings=s3_settings,
            provider_settings=provider_settings, markets=("asia", "global"), execution_date=execution_date,
        )
    )
    null_buf = io.BytesIO()
    pq.write_table(pa.table({col: pa.array([], type=pa.null()) for col in ("trade_date", "job_id", "value", "is_quality_valid")}), null_buf)
    fake_s3.put_object(Bucket=silver_bucket, Key="silver/macro/year=2026/month=12/zzz_null_schema.parquet", Body=null_buf.getvalue())
    silver_pub = publish_silver_catalog(cfg, s3_settings, project_root=tmp_path)
    gold_pub = publish_gold_catalog(cfg, s3_settings)

    # 검증 (Assert) — 4API 수집 계약·Silver 정합·Gold 롤링/지표/PIT·매니페스트·카탈로그 정합
    assert all(r["status"] == STATUS_SUCCESS for r in (*bronze_res.values(), *silver_res.values(), gold_res))
    assert kis_flow_attempts == 2 and any(delay >= 1.0 for delay in sleep_delays)
    assert spx_windows == [("20260504", "20260522")]
    ecos_urls = [url for url, _, _ in fake_http.get_requests if "StatisticSearch" in url]
    assert any("/401Y015/M/" in url and url.endswith("/AA/BB/CC") for url in ecos_urls)
    assert any("/401Y015/M/" in url and url.endswith("/DD/EE/FF") for url in ecos_urls)

    asia_bronze_manifest = bronze_store.load_manifest("bronze_daily_asia", execution_date)
    assert asia_bronze_manifest is not None
    assert asia_bronze_manifest.jobs["kis_flow_kospi_foreign_daily"].record_count == 2

    silver_macro = pd.concat(
        [
            fake_s3.read_parquet(silver_bucket, key)
            for key in fake_s3.keys_in_bucket(silver_bucket, prefix="silver/macro/")
            if key.endswith(".parquet") and not key.endswith("zzz_null_schema.parquet")
        ],
        ignore_index=True,
    )
    flow_0522 = silver_macro[(silver_macro["job_id"] == "kis_flow_kospi_foreign_daily") & (silver_macro["trade_date"] == pd.Timestamp("2026-05-22"))]
    assert len(flow_0522) == 1 and float(flow_0522["value"].iloc[0]) == pytest.approx(-125.0)
    fast_row = silver_macro[silver_macro["job_id"] == "ecos_multi_fast_monthly"].iloc[0]
    lagged_row = silver_macro[silver_macro["job_id"] == "ecos_multi_lagged_monthly"].iloc[0]
    assert (fast_row["trade_date"], lagged_row["trade_date"]) == (pd.Timestamp("2026-03-31"), pd.Timestamp("2026-03-31"))
    assert fast_row["available_at"] == pd.Timestamp("2026-05-22 09:00:00")
    assert lagged_row["available_at"] == pd.Timestamp("2026-05-23 09:00:00")

    silver_market = fake_s3.read_concat_parquet(silver_bucket, "silver/market/")
    assert len(silver_market) == 1 and int(silver_market.duplicated(subset=["job_id", "trade_date"]).sum()) == 0
    silver_commodity = fake_s3.read_concat_parquet(silver_bucket, "silver/commodity/")
    wti_silver = silver_commodity.query("job_id == 'fred_wti_spot_daily'")
    assert len(wti_silver) == 64 and int(wti_silver["close"].isna().sum()) == 2

    gold_commodity = fake_s3.read_concat_parquet(gold_bucket, "gold/feature_store/commodity/")
    wti_gold = gold_commodity[(gold_commodity["job_id"] == "fred_wti_spot_daily") & (gold_commodity["trade_date"] == pd.Timestamp("2026-05-20"))]
    assert len(wti_gold) == 1
    lr60, vol60 = float(wti_gold["log_return_60d"].iloc[0]), float(wti_gold["volatility_60d"].iloc[0])
    assert np.isfinite(lr60) and np.isfinite(vol60) and vol60 > 0.0
    assert lr60 == pytest.approx(expected_lr60, rel=1e-5)

    gold_cross = fake_s3.read_concat_parquet(gold_bucket, "gold/feature_store/cross_domain/")
    ratio_val = gold_cross[gold_cross["feature_id"] == "copper_gold_ratio"]["value"]
    spread_val = gold_cross[gold_cross["feature_id"] == "flow_minus_macro_spread"]["value"]
    assert len(ratio_val) == 1 and float(ratio_val.iloc[0]) == pytest.approx(0.25)
    assert len(spread_val) == 1 and float(spread_val.iloc[0]) == pytest.approx(-225.0)

    gold_macro_ids = set(fake_s3.read_concat_parquet(gold_bucket, "gold/feature_store/macro/")["job_id"])
    assert "ecos_multi_fast_monthly" in gold_macro_ids and "ecos_multi_lagged_monthly" not in gold_macro_ids

    gold_manifest = gold_store.load_gold_manifest("gold_daily_feature_store", execution_date)
    assert gold_manifest is not None and gold_manifest.status == MANIFEST_GOLD_SUCCESS
    assert gold_manifest.loaded_tables == {"macro": 2, "market": 1, "commodity": 3, "cross_domain": 6}
    assert gold_manifest.evaluated_days == 4
    assert gold_manifest.upstream_manifests == {
        "silver_daily_asia": build_silver_manifest_key("silver", "silver_daily_asia", execution_date),
        "silver_daily_global": build_silver_manifest_key("silver", "silver_daily_global", execution_date),
    }

    expected_tables_key = f"silver/{SILVER_CATALOG_TABLES_SUBKEY}"
    expected_series_key = f"silver/{SILVER_CATALOG_SERIES_SUBKEY}"
    expected_gold_catalog_key = f"gold/{GOLD_CATALOG_SUBKEY}"
    assert silver_pub == {"tables_key": expected_tables_key, "series_key": expected_series_key}
    assert gold_pub == {"catalog_key": expected_gold_catalog_key}

    tables_json = fake_s3.read_json(silver_bucket, expected_tables_key)
    macro_meta = tables_json["tables"]["macro"]
    assert macro_meta["file_count"] == 3 and macro_meta["series_count"] == 3
    assert macro_meta["row_count"] == len(silver_macro) == 4
    assert tables_json["tables"]["commodity"]["row_count"] == len(silver_commodity) == 66
    assert tables_json["tables"]["market"]["row_count"] == len(silver_market) == 1
    assert macro_meta["columns"]["value"] != "null" and macro_meta["columns"]["trade_date"] != "null"

    series_df = pd.read_csv(io.BytesIO(fake_s3.get_bytes(silver_bucket, expected_series_key)))
    assert tuple(series_df.columns) == SERIES_CATALOG_COLUMNS and len(series_df) == 7
    lag_by_job = dict(zip(series_df["job_id"], series_df["release_lag_days"], strict=True))
    assert (lag_by_job["ecos_multi_fast_monthly"], lag_by_job["ecos_multi_lagged_monthly"]) == (52, 53)
    wti_series = series_df[series_df["job_id"] == "fred_wti_spot_daily"].iloc[0]
    assert int(wti_series["row_count"]) == 64
    assert float(wti_series["null_rate"]) == pytest.approx(2 / 64)
    assert (wti_series["min_trade_date"], wti_series["max_trade_date"]) == ("2026-02-20", "2026-05-20")

    gold_catalog = fake_s3.read_json(gold_bucket, expected_gold_catalog_key)
    feature_ids = {item["feature_id"] for item in gold_catalog["cross_domain_features"]}
    assert len(gold_catalog["cross_domain_features"]) == 22  # 선언 2 + 내장 20(교차 4 · 수급 12 · 달력 4)
    assert {"copper_gold_ratio", "flow_minus_macro_spread"}.issubset(feature_ids)
    expected_gold_tables = {
        "macro": (2, 2, ["job_id", "trade_date"]),
        "market": (1, 1, ["job_id", "trade_date"]),
        "commodity": (len(gold_commodity), 3, ["job_id", "trade_date"]),
        "cross_domain": (len(gold_cross), 6, ["feature_id", "trade_date"]),
    }
    assert {name: spec[0] for name, spec in expected_gold_tables.items()} == gold_manifest.loaded_tables
    for table_name, expected_meta in expected_gold_tables.items():
        table_meta = gold_catalog["tables"][table_name]
        assert (table_meta["row_count"], table_meta["entity_count"], table_meta["primary_key"]) == expected_meta


# ==============================================================================
# 흐름 2: 실패·경계 흐름 — 설정·추출 Fail-Fast 및 Silver 무오염
# ==============================================================================
def test_flow_2_enrichment_fail_fast_config_and_extraction_blocks_silver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 설정 오류 2종(마스터 주기 불일치·음수 release_lag_days) 및 추출 오류 3종 구성
    sources = _standard_sources("ecos_monthly", "fred_daily", "kis_flow_kospi_foreign")
    workflows = _two_market_workflows(None, include_global=False)
    valid_vendor = [
        _vendor_row("ecos_healthy_monthly", "macro", "ECOS_OK", "ECOS", "ecos_monthly", "722Y001/01", "asia"),
        _vendor_row("ecos_target_monthly", "macro", "ECOS_M", "ECOS", "ecos_monthly", "401Y015/AA", "asia"),
        _vendor_row("fred_target_daily", "macro", "FRED_D", "FRED", "fred_daily", "DGS10", "asia"),
        _vendor_row("kis_target_flow", "macro", "KIS_D", "KIS", "kis_flow_kospi_foreign", "KSP", "asia"),
    ]
    valid_macro = [
        _macro_row("ECOS_OK", "BOK", "정상 지표", "M"),
        _macro_row("ECOS_M", "BOK", "ECOS 대상", "M"),
        _macro_row("FRED_D", "FRED", "FRED 대상", "D", country="US"),
        _macro_row("KIS_D", "KRX", "KIS 대상", "D"),
    ]
    freq_root, lag_root, run_root = tmp_path / "freq_mismatch", tmp_path / "bad_lag", tmp_path / "extract_fail"
    freq_cfg, freq_vendor_csv = _build_isolated_config(
        freq_root, sources=sources, workflows=workflows, vendor_rows=valid_vendor[:2],
        macro_rows=[{**r, "frequency": "D"} if r["series_id"] == "ECOS_M" else r for r in valid_macro],
    )
    lag_cfg, lag_vendor_csv = _build_isolated_config(
        lag_root, sources=sources, workflows=workflows,
        vendor_rows=[{**valid_vendor[0], "release_lag_days": "-3"}], macro_rows=valid_macro,
    )
    run_cfg, _ = _build_isolated_config(
        run_root, sources=sources, workflows=workflows, vendor_rows=valid_vendor, macro_rows=valid_macro,
    )
    assert freq_cfg.pipeline is not None and lag_cfg.pipeline is not None

    failure_cases: tuple[tuple[str, str, str, str], ...] = (
        ("20260520", "ecos_dup_time", "ecos_target_monthly", "중복 TIME"),
        ("20260521", "fred_truncated", "fred_target_daily", "절단"),
        ("20260522", "kis_mixed_keys", "kis_target_flow", "혼재"),
    )
    active_fault = {"mode": ""}

    def _fault_http_handler(url: str, headers: dict[str, Any] | None, params: dict[str, Any] | None) -> Any:
        mode = active_fault["mode"]
        if "722Y001/M/" in url:
            return {"StatisticSearch": {"list_total_count": 1, "row": [{"TIME": "202604", "DATA_VALUE": "3.0"}]}}
        if "401Y015/M/" in url:
            rows = (
                [{"TIME": "202604", "DATA_VALUE": "1.0"}, {"TIME": "202604", "DATA_VALUE": "2.0"}]
                if mode == "ecos_dup_time"
                else [{"TIME": "202604", "DATA_VALUE": "1.0"}]
            )
            return {"StatisticSearch": {"list_total_count": len(rows), "row": rows}}
        if "fred.fake.local" in url:
            count = 5 if mode == "fred_truncated" else 1
            return {"count": count, "offset": 0, "limit": 100000, "observations": [{"date": "2026-05-21", "value": "4.0"}]}
        if (headers or {}).get("tr_id") == "FHPTJ04040000":
            if mode == "kis_mixed_keys":
                return {"rt_cd": "0", "output2": [{"stck_bsop_date": "20260522"}], "output": []}
            return {"rt_cd": "0", "output": [{"stck_bsop_date": "20260522", "frgn_ntby_tr_pbmn": "10.0"}]}
        raise AssertionError(f"Unexpected GET: {url}")

    fake_s3 = _InMemoryFakeS3Client()
    _bind_external_boundaries(monkeypatch, tmp_path, fake_s3, _FakeAsyncHttpClient(_fault_http_handler))
    s3_settings, provider_settings = _dummy_credentials()
    bronze_store, _ = _manifest_store(run_cfg, "bronze", s3_settings)
    silver_store, silver_bucket = _manifest_store(run_cfg, "silver", s3_settings)

    # 실행 (Act) — 설정 Fail-Fast 2종 호출 및 추출 결함 3종 Bronze→Silver 독립 실행
    with pytest.raises(ConfigurationError) as freq_exc_info:
        resolve_workflow_jobs(freq_cfg.pipeline, "bronze_daily_asia", project_root=freq_root, data_root=freq_cfg.global_config.paths.data_root)
    with pytest.raises(ConfigurationError) as lag_exc_info:
        resolve_workflow_jobs(lag_cfg.pipeline, "bronze_daily_asia", project_root=lag_root, data_root=lag_cfg.global_config.paths.data_root)

    case_outcomes: list[tuple[str, str, str, dict[str, Any]]] = []
    for exec_date, fault_mode, expected_failed_job, expected_error_token in failure_cases:
        active_fault["mode"] = fault_mode
        bronze = create_pipeline("bronze_daily_asia", run_cfg, s3_settings, provider_settings, project_root=run_root)
        silver = create_pipeline("silver_daily_asia", run_cfg, s3_settings, project_root=run_root)
        with pytest.raises(AriaError):
            asyncio.run(_run_batch_once(bronze, execution_date=exec_date))
        case_outcomes.append((exec_date, expected_failed_job, expected_error_token, asyncio.run(_run_batch_once(silver, execution_date=exec_date))))

    # 검증 (Assert) — 설정 예외 코드·경로, Bronze FAILED 매니페스트, Silver 게이트 차단 및 Parquet 0건
    assert freq_exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert freq_exc_info.value.details["key_name"] == "frequency"
    assert Path(freq_exc_info.value.details["file_path"]) == freq_vendor_csv.resolve()
    assert lag_exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert lag_exc_info.value.details["key_name"] == "release_lag_days"
    assert Path(lag_exc_info.value.details["file_path"]) == lag_vendor_csv.resolve()

    for exec_date, expected_failed_job, expected_error_token, silver_result in case_outcomes:
        bronze_manifest = bronze_store.load_manifest("bronze_daily_asia", exec_date)
        assert bronze_manifest is not None
        failed_record = bronze_manifest.jobs[expected_failed_job]
        assert failed_record.status == MANIFEST_JOB_FAILED
        assert expected_error_token in (failed_record.error or "")
        assert bronze_manifest.jobs["ecos_healthy_monthly"].status == MANIFEST_JOB_SUCCESS
        assert bronze_manifest.failed_job_ids == [expected_failed_job]
        assert silver_result["status"] == STATUS_FAIL_PROCESS
        assert silver_result["error_info"]["failed_job_ids"] == [expected_failed_job]
        assert silver_result["success_jobs"] == 0
        silver_manifest = silver_store.load_silver_manifest("silver_daily_asia", exec_date)
        assert silver_manifest is not None and silver_manifest.status == MANIFEST_SILVER_FAILED

    assert [k for k in fake_s3.keys_in_bucket(silver_bucket) if k.endswith(".parquet")] == []


# ==============================================================================
# 흐름 3: 모듈 연동 흐름 — RANGE 백필 → TODAY 증분 및 오버랩 중복 제거 · 카탈로그 멱등성
# ==============================================================================
def test_flow_3_range_backfill_overlap_then_today_and_catalog_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — chunk_size=10, chunk_overlap_days=14 글로벌 지수 + TODAY(월요일) 평가용 아시아 지수
    cfg, _ = _build_isolated_config(
        tmp_path,
        sources=_standard_sources("kis_domestic_index", "kis_overseas_index", overseas_chunk_size=10, overseas_overlap_days=14),
        workflows=_two_market_workflows(["market"]),
        vendor_rows=[
            _vendor_row("kis_kospi_daily", "market", "KOSPI", "KIS", "kis_domestic_index", "00001", "asia"),
            _vendor_row("kis_spx_daily", "market", "SPX", "KIS", "kis_overseas_index", "SPX", "global"),
        ],
        index_rows=[{"symbol": "KOSPI", "name": "KOSPI"}, {"symbol": "SPX", "name": "S&P 500"}],
    )
    all_bdates = [dt.strftime("%Y%m%d") for dt in pd.bdate_range("2026-04-17", "2026-05-25")]
    expected_range_bdates = [d for d in all_bdates if "20260501" <= d <= "20260525"]
    spx_windows: list[tuple[str, str]] = []

    def _http_handler(url: str, headers: dict[str, Any] | None, params: dict[str, Any] | None) -> Any:
        assert params is not None
        req_start, req_end = str(params["FID_INPUT_DATE_1"]), str(params["FID_INPUT_DATE_2"])
        matched = [d for d in all_bdates if req_start <= d <= req_end]
        tr_id = (headers or {}).get("tr_id")
        if tr_id == "FHKST03030100":
            spx_windows.append((req_start, req_end))
            return {"rt_cd": "0", "output2": [_kis_overseas_index_row(d) for d in matched]}
        if tr_id == "FHKUP03500100":
            return {
                "rt_cd": "0",
                "output2": [
                    {"stck_bsop_date": d, "bstp_nmix_oprc": "2500.0", "bstp_nmix_hgpr": "2520.0", "bstp_nmix_lwpr": "2490.0", "bstp_nmix_prpr": "2510.0", "acml_vol": "2000.0", "acml_tr_pbmn": "5000000.0"}
                    for d in matched
                ],
            }
        raise AssertionError(f"Unexpected GET: {url}")

    fake_s3 = _InMemoryFakeS3Client()
    _bind_external_boundaries(monkeypatch, tmp_path, fake_s3, _FakeAsyncHttpClient(_http_handler))
    s3_settings, provider_settings = _dummy_credentials()
    _, silver_bucket = _manifest_store(cfg, "silver", s3_settings)
    gold_store, gold_bucket = _manifest_store(cfg, "gold", s3_settings)

    # 실행 (Act) — RANGE(20260501~20260525) → TODAY(20260525) → 카탈로그 2회 연속 발행
    _, _, range_gold_res = asyncio.run(
        _run_medallion_markets(
            cfg=cfg, project_root=tmp_path, s3_settings=s3_settings, provider_settings=provider_settings,
            markets=("asia", "global"), extract_mode=EXTRACT_MODE_RANGE, start_date="20260501", end_date="20260525",
        )
    )
    range_spx_windows = sorted(spx_windows)
    range_gold_key = build_gold_manifest_key("gold", "gold_daily_feature_store", "20260525", start_date="20260501", end_date="20260525")
    range_gold_bytes_before = fake_s3.get_bytes(gold_bucket, range_gold_key)

    _, _, today_gold_res = asyncio.run(
        _run_medallion_markets(
            cfg=cfg, project_root=tmp_path, s3_settings=s3_settings, provider_settings=provider_settings,
            markets=("asia", "global"), execution_date="20260525", extract_mode=EXTRACT_MODE_TODAY,
        )
    )

    snapshots = []
    for _ in range(2):
        s_pub = publish_silver_catalog(cfg, s3_settings, project_root=tmp_path)
        g_pub = publish_gold_catalog(cfg, s3_settings)
        snapshots.append((
            fake_s3.read_json(silver_bucket, s_pub["tables_key"]),
            pd.read_csv(io.BytesIO(fake_s3.get_bytes(silver_bucket, s_pub["series_key"]))),
            fake_s3.read_json(gold_bucket, g_pub["catalog_key"]),
        ))
    (tables_1, series_1, catalog_1), (tables_2, series_2, catalog_2) = snapshots

    # 검증 (Assert) — 오버랩 요청 구간·PK 중복 0건·RANGE/TODAY 매니페스트 분리·카탈로그 멱등성
    assert range_gold_res["status"] == STATUS_SUCCESS and today_gold_res["status"] == STATUS_SUCCESS
    assert range_spx_windows == [("20260417", "20260510"), ("20260427", "20260520"), ("20260507", "20260525")]

    silver_market = fake_s3.read_concat_parquet(silver_bucket, "silver/market/")
    assert int(silver_market.duplicated(subset=["job_id", "trade_date"]).sum()) == 0
    spx_dates = sorted(pd.to_datetime(silver_market[silver_market["job_id"] == "kis_spx_daily"]["trade_date"]).dt.strftime("%Y%m%d"))
    assert spx_dates == expected_range_bdates

    assert range_gold_key.endswith("manifest_20260501_20260525.json")
    range_manifest = gold_store.load_gold_manifest("gold_daily_feature_store", "20260525", start_date="20260501", end_date="20260525")
    assert range_manifest is not None and range_manifest.status == MANIFEST_GOLD_SUCCESS
    assert (range_manifest.start_date, range_manifest.end_date) == ("20260501", "20260525")
    assert range_manifest.loaded_tables == {"market": 33, "cross_domain": 68}
    assert range_manifest.evaluated_days == 17
    assert range_manifest.upstream_manifests == {
        f"silver_daily_{m}": build_silver_manifest_key("silver", f"silver_daily_{m}", "20260525", start_date="20260501", end_date="20260525")
        for m in ("asia", "global")
    }

    today_gold_key = build_gold_manifest_key("gold", "gold_daily_feature_store", "20260525")
    assert today_gold_key.endswith("manifest.json") and today_gold_key != range_gold_key
    today_manifest = gold_store.load_gold_manifest("gold_daily_feature_store", "20260525")
    assert today_manifest is not None and today_manifest.status == MANIFEST_GOLD_SUCCESS
    assert (today_manifest.start_date, today_manifest.end_date) == (None, None)
    assert today_manifest.loaded_tables == {"market": 1, "cross_domain": 4}
    assert today_manifest.evaluated_days == 1
    assert today_manifest.upstream_manifests == {
        f"silver_daily_{m}": build_silver_manifest_key("silver", f"silver_daily_{m}", "20260525")
        for m in ("asia", "global")
    }
    assert fake_s3.get_bytes(gold_bucket, range_gold_key) == range_gold_bytes_before

    gold_market = fake_s3.read_concat_parquet(gold_bucket, "gold/feature_store/market/")
    assert int(gold_market.duplicated(subset=["job_id", "trade_date"]).sum()) == 0
    assert "market" in tables_1["tables"] and tables_1["tables"] == tables_2["tables"]
    assert tables_1["tables"]["market"]["row_count"] == len(silver_market) == 34
    assert len(series_1) == len(series_2) == 2
    pd.testing.assert_frame_equal(series_1.drop(columns=["updated_at"]), series_2.drop(columns=["updated_at"]))
    assert "market" in catalog_1["tables"] and catalog_1["tables"] == catalog_2["tables"]
    assert catalog_1["tables"]["market"]["row_count"] == len(gold_market) == 33


# ==============================================================================
# 흐름 4: 실제 저장소 SSOT 정합 흐름 — 실 configs/ · data/metadata/ 교차 계약
# ==============================================================================
def test_flow_4_real_repo_ssot_catalog_jobs_and_indicators_contract() -> None:
    # 준비 (Arrange) — 실제 저장소 dev pipeline·feature 도메인 설정 로드
    cfg = load_config(env="dev", domains=["pipeline", "feature"], config_dir=_REPO_ROOT / "configs")
    assert cfg.pipeline is not None and cfg.feature is not None

    # 실행 (Act) — 정적 카탈로그 전개, 3시장 워크플로우 작업 합집합, Gold 카탈로그 스냅샷 조립
    data_root = cfg.global_config.paths.data_root
    entries = collect_static_catalog_entries(cfg.pipeline, project_root=_REPO_ROOT, data_root=data_root)
    active_jobs = {
        **resolve_workflow_jobs(cfg.pipeline, "bronze_daily_asia", project_root=_REPO_ROOT, data_root=data_root),
        **resolve_workflow_jobs(cfg.pipeline, "bronze_daily_global", project_root=_REPO_ROOT, data_root=data_root),
        **resolve_workflow_jobs(cfg.pipeline, "bronze_daily_crypto", project_root=_REPO_ROOT, data_root=data_root),
    }
    gold_snapshot = build_gold_catalog_snapshot({}, cfg.pipeline.indicators, generated_at="2026-05-25T00:00:00+09:00")

    # 검증 (Assert) — 정적 카탈로그↔작업 집합·지연일·FX 교정·오버랩·FRED params·지표 18/26·feature 계약
    entries_by_id = {entry["job_id"]: entry for entry in entries}
    assert len(entries) == 380
    assert sum(1 for entry in entries if not entry["is_active"]) == 26
    assert sum(1 for entry in entries if not str(entry["name"]).strip()) == 0
    assert {jid for jid, entry in entries_by_id.items() if entry["is_active"]} == set(active_jobs)
    assert len(active_jobs) == 354
    for job_id, spec in active_jobs.items():
        assert entries_by_id[job_id]["release_lag_days"] == spec.release_lag_days
    assert (cfg.pipeline.sources["fred_daily"].release_lag_days, active_jobs["fred_us_broad_dollar_index_daily"].release_lag_days) == (1, 5)
    assert (cfg.pipeline.sources["ecos_monthly"].release_lag_days, active_jobs["ecos_kr_fiscal_balance_monthly"].release_lag_days) == (45, 65)
    assert any(spec.release_lag_days != cfg.pipeline.sources[spec.source_id].release_lag_days for spec in active_jobs.values())

    assert active_jobs["kis_fx_inr_usd_daily"].params["FID_INPUT_ISCD"] == "FX@IDR"
    assert active_jobs["kis_fx_idr_usd_daily"].params["FID_INPUT_ISCD"] == "FX@INR"
    assert entries_by_id["kis_nasdaq_daily"]["is_active"] is False
    assert cfg.pipeline.sources["kis_overseas_index"].chunk_overlap_days == 14
    assert cfg.pipeline.sources["kis_fx"].chunk_overlap_days == 14
    for source_id in ("fred_weekly", "fred_monthly", "fred_quarterly"):
        assert "frequency" not in cfg.pipeline.sources[source_id].params

    assert len(cfg.pipeline.indicators) == 18
    for ind_cfg in cfg.pipeline.indicators.values():
        assert ind_cfg.left_job in active_jobs and ind_cfg.right_job in active_jobs
        left_cols = {col.name for col in cfg.pipeline.schemas[active_jobs[ind_cfg.left_job].schema_id].columns.values()}
        right_cols = {col.name for col in cfg.pipeline.schemas[active_jobs[ind_cfg.right_job].schema_id].columns.values()}
        assert ind_cfg.left_col in left_cols and ind_cfg.right_col in right_cols

    cross_features = gold_snapshot["cross_domain_features"]
    assert len(cross_features) == 38
    assert {item["feature_id"] for item in cross_features if item["source"] == "indicators.yaml"} == set(cfg.pipeline.indicators)
    assert sum(1 for item in cross_features if item["source"] == "builtin_cross_domain") == 4
    assert sum(1 for item in cross_features if item["source"] == "builtin_investor_flow") == 12
    assert sum(1 for item in cross_features if item["source"] == "builtin_calendar") == 4

    macro_task = next(task for task in cfg.feature.features if task.task_name == "MacroCrossAsset")
    assert macro_task.enabled is True
    assert macro_task.params.us_kr_rate_difference is not None
    assert macro_task.params.us_kr_rate_difference.us_base_rate == "fred_us_base_rate_daily_value"
    assert macro_task.params.us_kr_market_lag is not None
    assert macro_task.params.us_kr_market_lag.us_equity == "kis_nasdaq_composite_daily_close"
    assert macro_task.params.coin_equity_correlation is not None
    assert macro_task.params.coin_equity_correlation.equity_price == "kis_nasdaq_composite_daily_close"
