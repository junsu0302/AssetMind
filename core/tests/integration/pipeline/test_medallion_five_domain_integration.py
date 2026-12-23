"""메달리온 5대 도메인(Bronze → Silver 순수 원장 → Gold Feature Store 6테이블) 실배선 통합 테스트.

내부 프로덕션 모듈(Bronze/Silver/GoldPipeline, controls/manifest, controls/validators,
Loader/ReaderService, S3Zstd/Parquet Loader·Reader, TransformerService,
silver_table_builder, feature_store_builder, panel_features, cross_domain_features)을
모킹 없이 실제 연결(Real Wiring)하고, 외부 경계 2곳(Boto3 S3 클라이언트 생성부·외부 HTTP 수집기)만
최소 격리한다.
"""

from __future__ import annotations

import asyncio
import datetime
import io
import math
import threading
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Any, Self

import pandas as pd
import pyarrow.parquet as pq
import pytest
from botocore.exceptions import ClientError

from src.builder import SILVER_DOMAINS, build_feature_store_tables
from src.common.dtos import ExtractedDTO, ResolvedJobSpec, TransformedDTO
from src.config import S3Settings, load_config
from src.config.schemas.config import ConfigManager
from src.config.schemas.pipeline import BronzeWorkflowConfig
from src.feature.store.cross_domain_features import CROSS_DOMAIN_OUTPUT_COLS
from src.feature.store.panel_features import (
    MACRO_MODEL_FEATURE_COLS,
    MACRO_PANEL_OUTPUT_COLS,
    OHLCV_MODEL_FEATURE_COLS,
    OHLCV_PANEL_OUTPUT_COLS,
)
from src.loader.loader_service import LoaderService
from src.loader.providers.s3_parquet_loader import WRITE_MODE_UPSERT_MONTHLY
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY,
    STATUS_FAIL_LOAD,
    STATUS_FAIL_PROCESS,
    STATUS_SUCCESS,
)
from src.pipeline.bronze_pipeline import BronzePipeline
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_EMPTY,
    MANIFEST_GOLD_FAILED,
    MANIFEST_GOLD_SUCCESS,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    MANIFEST_SILVER_EMPTY,
    MANIFEST_SILVER_FAILED,
    MANIFEST_SILVER_SUCCESS,
    BronzeRunManifest,
    JobRunRecord,
    S3ManifestStore,
    SilverRunManifest,
    SourceBundleRecord,
    build_gold_manifest_key,
)
from src.pipeline.pipeline_factory import create_pipeline, resolve_workflow_jobs
from src.pipeline.silver_pipeline import STATUS_FAIL_READ

# ==============================================================================
# External Boundary Isolators (In-Memory Fake S3 & Deterministic Toy Extractor)
# ==============================================================================
_CREATE_S3_CLIENT_TARGETS: tuple[str, ...] = (
    "src.common.s3.create_boto3_s3_client",
    "src.loader.providers.s3_zstd_loader.create_boto3_s3_client",
    "src.loader.providers.s3_parquet_loader.create_boto3_s3_client",
    "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
    "src.pipeline.controls.manifest.create_boto3_s3_client",
)


class _InMemoryFakeS3Client:
    """실제 Zstd JSONL·Manifest JSON·Parquet 바이트를 스레드 안전하게 보관하는 공용 인메모리 S3 클라이언트."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._objects: dict[tuple[str, str], bytes] = {}
        self.put_error_hook: Callable[[str, str], Exception | None] | None = None

    def upload_fileobj(
        self,
        Fileobj: Any,
        Bucket: str,
        Key: str,
        Config: Any = None,
    ) -> None:
        raw = Fileobj.read()
        self.put_object(Bucket=Bucket, Key=Key, Body=raw)

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str | None = None,
    ) -> dict[str, Any]:
        if self.put_error_hook is not None:
            injected_err = self.put_error_hook(Bucket, Key)
            if injected_err is not None:
                raise injected_err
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

    def delete_object(self, bucket: str, key: str) -> bytes:
        with self._lock:
            return self._objects.pop((bucket, key))

    def keys_in_bucket(self, bucket: str, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(
                key
                for stored_bucket, key in self._objects
                if stored_bucket == bucket and key.startswith(prefix)
            )

    def snapshot_bucket(self, bucket: str) -> dict[str, bytes]:
        with self._lock:
            return {
                key: raw
                for (stored_bucket, key), raw in self._objects.items()
                if stored_bucket == bucket
            }

    def read_parquet(self, bucket: str, key: str) -> pd.DataFrame:
        with self._lock:
            raw = self._objects[(bucket, key)]
        return pq.read_table(io.BytesIO(raw)).to_pandas()


class _ToyExtractorService:
    """외부 HTTP API 호출만 격리해 결정론적 원천 JSON 페이로드를 반환하는 최소 Extractor 스텁."""

    def __init__(self, payloads_by_job: Mapping[str, Any]) -> None:
        self._payloads = dict(payloads_by_job)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return None

    async def extract_job(
        self,
        job_id: str,
        override_params: dict[str, Any] | None = None,
    ) -> ExtractedDTO:
        return ExtractedDTO(
            data=self._payloads[job_id],
            meta={
                "job_id": job_id,
                "extracted_at": "2026-03-31T18:00:00+09:00",
            },
        )

    def log_batch_summary(self) -> None:
        return None


# ==============================================================================
# Shared Wiring & Deterministic Five-Domain Toy Payload Builders
# ==============================================================================
def _bind_fake_s3(monkeypatch: pytest.MonkeyPatch, fake_s3: _InMemoryFakeS3Client) -> None:
    """모든 Boto3 S3 클라이언트 생성 지점을 공용 인메모리 Fake S3 인스턴스로 바인딩한다."""

    def _factory(region: str, s3_settings: Any, io_policy: Any = None) -> _InMemoryFakeS3Client:
        return fake_s3

    for target in _CREATE_S3_CLIENT_TARGETS:
        monkeypatch.setattr(target, _factory)


def _dummy_s3_settings() -> S3Settings:
    return S3Settings(
        AWS_ACCESS_KEY_ID="fake-ak",
        AWS_SECRET_ACCESS_KEY="fake-sk",
        S3_ENDPOINT_URL="http://fake-s3.local",
    )


def _load_five_domain_config() -> ConfigManager:
    """실제 configs/*.yaml에 5대 Silver 도메인 전체를 활성화한 통합 ConfigManager를 로드한다."""
    return load_config(
        env="dev",
        domains=["pipeline"],
        overrides={"pipeline.workflows.gold_daily_feature_store.domains": list(SILVER_DOMAINS)},
    )


def _select_five_domain_job_specs(
    cfg: ConfigManager,
) -> dict[str, dict[str, ResolvedJobSpec]]:
    """실제 카탈로그 전개 결과에서 5대 도메인 대표 작업과 비일간 월간·equity 작업을 조립한다."""
    assert cfg.pipeline is not None
    asia_all = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_asia")
    global_all = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_global")
    crypto_all = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_crypto")

    # 실제 configs/pipeline/sources/macro.yaml의 ecos_monthly(기본 release_lag_days=45) 스키마를 기반으로,
    # 2026-02-28 + 31d = 2026-03-31 09:00 KST 시점 정렬·증분 슬라이싱 검증을 위해 release_lag_days=31로 조정한 월간 작업 1건
    ecos_cpi_monthly = ResolvedJobSpec(
        job_id="ecos_cpi_monthly",
        source_id="ecos_monthly",
        provider="ECOS",
        schema_id="ecos_series",
        path="/StatisticSearch",
        tr_id=None,
        domain=None,
        chunk_size=10000,
        base_date="20000101",
        frequency="M",
        params={"series_id": "901Y009/0", "cycle": "M"},
        canonical_key="KR_CPI",
        asset_class="macro",
        schedule_group="asia",
        lookback_fetch_days=90,
        instrument_type=None,
        release_lag_days=31,
    )

    # 실제 configs/pipeline/schemas.yaml의 kis_domestic_equity 계약을 사용하는 equity 작업 1건
    samsung_equity = ResolvedJobSpec(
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

    # 실제 configs/pipeline/sources/commodity.yaml(kis_commodity, 비활성) 계약을 따르는 commodity 작업 1건
    wti_commodity = ResolvedJobSpec(
        job_id="kis_commodity_wti_daily",
        source_id="kis_commodity",
        provider="KIS",
        schema_id="kis_overseas_commodity",
        path="/uapi/overseas-price/v1/quotations/inquire-daily-chartprice",
        tr_id="FHKST03030100",
        domain="overseas-price",
        chunk_size=80,
        base_date="20000101",
        frequency="D",
        params={"FID_COND_MRKT_DIV_CODE": "S", "FID_INPUT_ISCD": "M0402", "FID_PERIOD_DIV_CODE": "D"},
        canonical_key="WTI",
        asset_class="commodity",
        schedule_group="global",
        lookback_fetch_days=5,
        instrument_type=None,
        release_lag_days=0,
    )

    return {
        "asia": {
            "kis_kospi_daily": asia_all["kis_kospi_daily"],
            "kis_asia_japan_nikkei_daily": asia_all["kis_asia_japan_nikkei_daily"],
            "kis_fx_krw_usd_daily": asia_all["kis_fx_krw_usd_daily"],
            "ecos_ktb_10y_daily": asia_all["ecos_ktb_10y_daily"],
            "ecos_ktb_3y_daily": asia_all["ecos_ktb_3y_daily"],
            "ecos_cpi_monthly": ecos_cpi_monthly,
            "kis_equity_samsung_daily": samsung_equity,
        },
        "global": {
            "kis_nasdaq_composite_daily": global_all["kis_nasdaq_composite_daily"],
            "fred_us_treasury_10y_daily": global_all["fred_us_treasury_10y_daily"],
            "fred_us_treasury_2y_daily": global_all["fred_us_treasury_2y_daily"],
            "kis_commodity_wti_daily": wti_commodity,
        },
        "crypto": {
            "upbit_krw_btc_daily": crypto_all["upbit_krw_btc_daily"],
        },
    }


def _build_manifest_store(
    cfg: ConfigManager,
    dataset_key: str,
    s3_settings: S3Settings,
) -> S3ManifestStore:
    """지정된 논리 데이터셋(bronze/silver/gold)용 실제 S3ManifestStore를 생성한다."""
    dataset_cfg, backend_cfg = cfg.global_config.storage.resolve_s3_dataset(dataset_key)
    return S3ManifestStore(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        prefix=dataset_cfg.prefix,
        s3_settings=s3_settings,
        io_policy=backend_cfg.io_policy,
    )


def _build_bronze_pipeline_with_stub_extractor(
    *,
    workflow_id: str,
    cfg: ConfigManager,
    s3_settings: S3Settings,
    job_specs: Mapping[str, ResolvedJobSpec],
    payloads: Mapping[str, Any],
) -> BronzePipeline:
    """실제 LoaderService(S3ZstdLoader)·S3ManifestStore와 Toy Extractor만 결합한 BronzePipeline을 생성한다."""
    assert cfg.pipeline is not None
    wf = cfg.pipeline.workflows[workflow_id]
    assert isinstance(wf, BronzeWorkflowConfig)
    loader_service = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset=wf.target_dataset,
        s3_settings=s3_settings,
    )
    manifest_store = _build_manifest_store(cfg, wf.target_dataset, s3_settings)
    return BronzePipeline(
        task_name=workflow_id,
        workflow_config=wf,
        extractor_service=_ToyExtractorService(payloads),  # type: ignore[arg-type]
        loader_service=loader_service,
        job_specs=job_specs,
        manifest_store=manifest_store,
    )


def _make_kis_domestic_index_payload(
    rows: list[tuple[str, float, float, float, float, float, float]],
) -> dict[str, Any]:
    """KIS 국내지수 원천 포맷을 조립하며 output1 오염 트랩(999999.0)을 상시 삽입한다."""
    return {
        "output1": {
            "futs_prdy_oprc": "999999.0",
            "futs_prdy_hgpr": "999999.0",
            "futs_prdy_lwpr": "999999.0",
            "bstp_nmix_prpr": "999999.0",
        },
        "output2": [
            {
                "stck_bsop_date": dt,
                "prdy_vrss_sign": "2",
                "bstp_nmix_oprc": str(op),
                "bstp_nmix_hgpr": str(hi),
                "bstp_nmix_lwpr": str(lo),
                "bstp_nmix_prpr": str(cl),
                "prdy_nmix": str(op),
                "bstp_nmix_prdy_ctrt": "1.0",
                "acml_vol": str(vol),
                "prdy_vol": str(vol),
                "acml_tr_pbmn": str(tv),
            }
            for dt, op, hi, lo, cl, vol, tv in rows
        ],
    }


def _make_kis_overseas_index_payload(
    rows: list[tuple[str, float, float, float, float, float]],
) -> dict[str, Any]:
    """(YYYYMMDD, open, high, low, close, volume) 목록을 KIS 해외지수·환율 원천 포맷으로 조립한다."""
    return {
        "output1": {"ovrs_nmix_prpr": "999999.0"},
        "output2": [
            {
                "stck_bsop_date": dt,
                "prdy_vrss_sign": "2",
                "ovrs_nmix_oprc": str(op),
                "ovrs_nmix_hgpr": str(hi),
                "ovrs_nmix_lwpr": str(lo),
                "ovrs_nmix_prpr": str(cl),
                "ovrs_nmix_prdy_clpr": str(op),
                "ovrs_nmix_prdy_vrss": str(cl - op),
                "prdy_ctrt": "1.0",
                "acml_vol": str(vol),
                "prdy_vol": str(vol),
            }
            for dt, op, hi, lo, cl, vol in rows
        ],
    }


def _make_kis_commodity_payload(
    rows: list[tuple[str, float, float, float, float, float]],
    *,
    include_empty_placeholders: bool = True,
) -> dict[str, Any]:
    """KIS 원자재 실측 output2(ovrs_nmix_*) 및 빈 {} 플레이스홀더를 포함한 원천 포맷을 조립한다."""
    items: list[dict[str, Any]] = [
        {
            "stck_bsop_date": dt,
            "prdy_vrss_sign": "2",
            "ovrs_nmix_oprc": str(op),
            "ovrs_nmix_hgpr": str(hi),
            "ovrs_nmix_lwpr": str(lo),
            "ovrs_nmix_prpr": str(cl),
            "ovrs_nmix_prdy_clpr": str(op),
            "ovrs_nmix_prdy_vrss": str(cl - op),
            "prdy_ctrt": "1.0",
            "acml_vol": str(vol),
            "prdy_vol": str(vol),
        }
        for dt, op, hi, lo, cl, vol in rows
    ]
    output2: list[dict[str, Any]] = [{}, *items, {}] if include_empty_placeholders else items
    return {
        "output1": {"ovrs_nmix_prpr": "999999.0"},
        "output2": output2,
    }


def _make_kis_equity_payload(
    rows: list[tuple[str, float, float, float, float, float, float]],
) -> dict[str, Any]:
    """(YYYYMMDD, open, high, low, close, volume, trading_value) 목록을 KIS 국내주식 원천 포맷으로 조립한다."""
    return {
        "output2": [
            {
                "stck_bsop_date": dt,
                "stck_oprc": str(op),
                "stck_hgpr": str(hi),
                "stck_lwpr": str(lo),
                "stck_clpr": str(cl),
                "acml_vol": str(vol),
                "acml_tr_pbmn": str(tv),
            }
            for dt, op, hi, lo, cl, vol, tv in rows
        ],
    }


def _make_ecos_payload(rows: list[tuple[str, float]]) -> dict[str, Any]:
    return {"StatisticSearch": {"row": [{"TIME": dt, "DATA_VALUE": str(val)} for dt, val in rows]}}


def _make_fred_payload(rows: list[tuple[str, float | str]]) -> dict[str, Any]:
    return {"observations": [{"date": dt, "value": str(val)} for dt, val in rows]}


def _make_upbit_payload(
    rows: list[tuple[str, float, float, float, float, float, float]],
) -> list[dict[str, Any]]:
    """(ISO-KST, open, high, low, close, volume, trading_value) 목록을 UPBIT 일봉 포맷으로 조립한다."""
    return [
        {
            "candle_date_time_kst": dt,
            "opening_price": op,
            "high_price": hi,
            "low_price": lo,
            "trade_price": cl,
            "prev_closing_price": op,
            "change_price": cl - op,
            "change_rate": (cl - op) / op,
            "candle_acc_trade_price": tv,
            "candle_acc_trade_volume": vol,
        }
        for dt, op, hi, lo, cl, vol, tv in rows
    ]


def _make_empty_holiday_payloads(
    market_specs: Mapping[str, Mapping[str, ResolvedJobSpec]],
) -> dict[str, dict[str, Any]]:
    """전 시장 휴장(EMPTY_MARKET) 시나리오용 공급자별 공백 응답 맵을 생성한다."""
    payloads: dict[str, dict[str, Any]] = {}
    for market, specs in market_specs.items():
        market_map: dict[str, Any] = {}
        for job_id, spec in specs.items():
            if spec.provider == "KIS":
                market_map[job_id] = {"output1": {}, "output2": [{}]}
            elif spec.provider == "ECOS":
                market_map[job_id] = {"StatisticSearch": {"row": []}}
            elif spec.provider == "FRED":
                market_map[job_id] = {"observations": []}
            else:
                market_map[job_id] = []
        payloads[market] = market_map
    return payloads


def _build_incremental_stage_payloads(stage: str) -> dict[str, dict[str, Any]]:
    """흐름 2·4용 3단계(day1=03-30, day2_inc=03-31 증분, day3_inc=04-01 증분, full_0331) 페이로드를 생성한다.

    모든 가격·금리 수치는 IEEE 754 float32 정확 표현값으로 구성해 손계산 오라클 오차를 배제한다.
    """
    kospi = [
        ("20260326", 1980.0, 2020.0, 1970.0, 2000.0, 400000.0, 8000000.0),
        ("20260327", 2050.0, 2120.0, 2040.0, 2100.0, 420000.0, 8400000.0),
        ("20260330", 2180.0, 2240.0, 2160.0, 2200.0, 450000.0, 9000000.0),
        ("20260331", 2400.0, 2460.0, 2360.0, 2420.0, 500000.0, 12000000.0),
        ("20260401", 2450.0, 2500.0, 2420.0, 2480.0, 520000.0, 12896000.0),
    ]
    nikkei = [
        ("20260326", 38000.0, 38400.0, 37900.0, 38200.0, 500000.0),
        ("20260327", 38300.0, 38700.0, 38200.0, 38600.0, 510000.0),
        ("20260330", 38700.0, 39100.0, 38600.0, 39000.0, 520000.0),
        ("20260331", 39100.0, 39600.0, 39000.0, 39400.0, 530000.0),
        ("20260401", 39500.0, 40000.0, 39400.0, 39800.0, 540000.0),
    ]
    fx = [
        ("20260326", 1310.0, 1325.0, 1305.0, 1320.0, 10000.0),
        ("20260327", 1325.0, 1340.0, 1320.0, 1335.0, 11000.0),
        ("20260330", 1340.0, 1355.0, 1335.0, 1350.0, 12000.0),
        ("20260331", 1355.0, 1370.0, 1350.0, 1365.0, 13000.0),
        ("20260401", 1360.0, 1375.0, 1355.0, 1370.0, 14000.0),
    ]
    ktb10 = [
        ("20260326", 3.25),
        ("20260327", 3.50),
        ("20260330", 3.50),
        ("20260331", 3.75),
        ("20260401", 3.875),
    ]
    ktb3 = [
        ("20260326", 2.75),
        ("20260327", 3.00),
        ("20260330", 3.00),
        ("20260331", 3.25),
        ("20260401", 3.375),
    ]
    cpi_monthly = [
        ("202509", 100.0),  # 2025-09-30 (03-31 기준 182일 전 → macro 540d 창에서만 판독)
        ("202602", 102.5),  # 2026-02-28 + lag 31d → 2026-03-31 09:00 KST 가용
    ]
    equity = [
        ("20260326", 49500.0, 50500.0, 49000.0, 50000.0, 1000000.0, 50000000000.0),
        ("20260327", 50500.0, 51500.0, 50000.0, 51000.0, 1100000.0, 56000000000.0),
        ("20260330", 51500.0, 52500.0, 51000.0, 52000.0, 1200000.0, 62000000000.0),
        ("20260331", 53000.0, 54500.0, 52500.0, 54000.0, 1400000.0, 75600000000.0),
        ("20260401", 54000.0, 55500.0, 53500.0, 55000.0, 1500000.0, 82500000000.0),
    ]
    nasdaq = [
        ("20260326", 9950.0, 10100.0, 9900.0, 10000.0, 900000.0),
        ("20260327", 10400.0, 10600.0, 10350.0, 10500.0, 950000.0),
        ("20260330", 10900.0, 11100.0, 10850.0, 11025.0, 980000.0),
        ("20260331", 11200.0, 11600.0, 11100.0, 11500.0, 1050000.0),
        ("20260401", 11500.0, 11800.0, 11400.0, 11700.0, 1080000.0),
    ]
    us10: list[tuple[str, float | str]] = [
        ("2026-03-26", 4.00),
        ("2026-03-27", "."),  # FRED 미국 공휴일 "." 결측 (is_quality_valid=True 통과 검증)
        ("2026-03-30", 4.50),
        ("2026-03-31", 4.75),
        ("2026-04-01", 5.00),
    ]
    us2: list[tuple[str, float | str]] = [
        ("2026-03-26", 3.50),
        ("2026-03-27", 3.75),
        ("2026-03-30", 3.75),
        ("2026-03-31", 4.00),
        ("2026-04-01", 4.125),
    ]
    wti = [
        ("20260326", 63.0, 65.0, 62.5, 64.0, 200000.0),
        ("20260327", 67.0, 69.0, 66.5, 68.0, 210000.0),
        ("20260330", 71.0, 73.0, 70.5, 72.0, 220000.0),
        ("20260331", 74.0, 77.0, 73.5, 76.0, 250000.0),
        ("20260401", 76.0, 79.0, 75.5, 78.0, 260000.0),
    ]
    btc = [
        ("2026-03-26T09:00:00", 99000.0, 101000.0, 98500.0, 100000.0, 3000.0, 300000000.0),
        ("2026-03-27T09:00:00", 103000.0, 105000.0, 102500.0, 104000.0, 3100.0, 322400000.0),
        ("2026-03-29T09:00:00", 105000.0, 107000.0, 104500.0, 106000.0, 3150.0, 333900000.0),
        ("2026-03-30T09:00:00", 107000.0, 109000.0, 106500.0, 108000.0, 3200.0, 345600000.0),
        ("2026-03-31T09:00:00", 110000.0, 113000.0, 109500.0, 112000.0, 3500.0, 392000000.0),
        ("2026-04-01T09:00:00", 112000.0, 115000.0, 111500.0, 114000.0, 3600.0, 410400000.0),
    ]

    if stage == "day1_0330":
        sl, sl_btc, cpi_slice = slice(0, 3), slice(0, 4), cpi_monthly
    elif stage == "day2_inc_0331":
        # 03-30 중복 + 03-31 증분 (월별 Upsert 중복 제거 검증)
        sl, sl_btc, cpi_slice = slice(2, 4), slice(3, 5), [cpi_monthly[1]]
    elif stage == "day3_inc_0401":
        # 03-31 중복 + 04-01 증분 (월 경계 Upsert 검증)
        sl, sl_btc, cpi_slice = slice(3, 5), slice(4, 6), [cpi_monthly[1]]
    else:
        assert stage == "full_0331"
        sl, sl_btc, cpi_slice = slice(0, 4), slice(0, 5), cpi_monthly

    return {
        "asia": {
            "kis_kospi_daily": _make_kis_domestic_index_payload(kospi[sl]),
            "kis_asia_japan_nikkei_daily": _make_kis_overseas_index_payload(nikkei[sl]),
            "kis_fx_krw_usd_daily": _make_kis_overseas_index_payload(fx[sl]),
            "ecos_ktb_10y_daily": _make_ecos_payload(ktb10[sl]),
            "ecos_ktb_3y_daily": _make_ecos_payload(ktb3[sl]),
            "ecos_cpi_monthly": _make_ecos_payload(cpi_slice),
            "kis_equity_samsung_daily": _make_kis_equity_payload(equity[sl]),
        },
        "global": {
            "kis_nasdaq_composite_daily": _make_kis_overseas_index_payload(nasdaq[sl]),
            "fred_us_treasury_10y_daily": _make_fred_payload(us10[sl]),
            "fred_us_treasury_2y_daily": _make_fred_payload(us2[sl]),
            "kis_commodity_wti_daily": _make_kis_commodity_payload(wti[sl]),
        },
        "crypto": {
            "upbit_krw_btc_daily": _make_upbit_payload(btc[sl_btc]),
        },
    }


def _build_pit_counterfactual_payloads(
    *,
    poison_future_and_post_cutoff: bool,
    corrupt_nikkei_day_0327: bool = False,
) -> dict[str, dict[str, Any]]:
    """흐름 3용 기준일 2026-03-27(금) 정상·반사실 극단값(999999.0)·구조 손상 페이로드를 생성한다."""
    extreme = 999999.0
    kospi = [
        ("20260324", 1940.0, 1960.0, 1930.0, 1950.0, 380000.0, 7400000.0),
        ("20260325", 1960.0, 1990.0, 1950.0, 1975.0, 390000.0, 7700000.0),
        ("20260326", 1980.0, 2020.0, 1970.0, 2000.0, 400000.0, 8000000.0),
        ("20260327", 2050.0, 2120.0, 2040.0, 2100.0, 420000.0, 8400000.0),
    ]
    nikkei_0327 = (
        ("20260327", 38300.0, 10.0, 40000.0, 38600.0, 510000.0)  # high < low 구조 손상 주입
        if corrupt_nikkei_day_0327
        else ("20260327", 38300.0, 38700.0, 38200.0, 38600.0, 510000.0)
    )
    nikkei = [
        ("20260324", 37400.0, 37700.0, 37300.0, 37600.0, 480000.0),
        ("20260325", 37700.0, 38000.0, 37600.0, 37900.0, 490000.0),
        ("20260326", 38000.0, 38400.0, 37900.0, 38200.0, 500000.0),
        nikkei_0327,
    ]
    fx = [
        ("20260324", 1295.0, 1305.0, 1290.0, 1300.0, 9000.0),
        ("20260325", 1300.0, 1315.0, 1295.0, 1310.0, 9500.0),
        ("20260326", 1310.0, 1325.0, 1305.0, 1320.0, 10000.0),
        ("20260327", 1325.0, 1340.0, 1320.0, 1335.0, 11000.0),
    ]
    ktb10 = [("20260324", 3.00), ("20260325", 3.125), ("20260326", 3.25), ("20260327", 3.50)]
    ktb3 = [("20260324", 2.50), ("20260325", 2.625), ("20260326", 2.75), ("20260327", 3.00)]
    # 202602 → trade_date=2026-02-28, available_at=2026-03-31 09:00 KST (> 03-27 16:00 KST 차단 대상)
    cpi_monthly = [
        ("202509", 100.0),
        ("202602", extreme if poison_future_and_post_cutoff else 102.5),
    ]
    equity = [
        ("20260324", 48500.0, 49200.0, 48200.0, 49000.0, 950000.0, 46550000000.0),
        ("20260325", 49000.0, 49800.0, 48800.0, 49500.0, 980000.0, 48510000000.0),
        ("20260326", 49500.0, 50500.0, 49000.0, 50000.0, 1000000.0, 50000000000.0),
        ("20260327", 50500.0, 51500.0, 50000.0, 51000.0, 1100000.0, 56000000000.0),
    ]
    # global OHLCV·crypto 03-27 행은 available_at=03-28 06:00/09:00 KST (> 03-27 16:00 KST 차단 대상)
    nasdaq = [
        ("20260324", 9600.0, 9750.0, 9550.0, 9700.0, 860000.0),
        ("20260325", 9750.0, 9900.0, 9700.0, 9850.0, 880000.0),
        ("20260326", 9950.0, 10100.0, 9900.0, 10000.0, 900000.0),
        (
            ("20260327", extreme, extreme, extreme, extreme, extreme)
            if poison_future_and_post_cutoff
            else ("20260327", 10400.0, 10600.0, 10350.0, 10500.0, 950000.0)
        ),
    ]
    wti = [
        ("20260324", 60.0, 61.5, 59.5, 61.0, 180000.0),
        ("20260325", 61.5, 63.0, 61.0, 62.5, 190000.0),
        ("20260326", 63.0, 65.0, 62.5, 64.0, 200000.0),
        (
            ("20260327", extreme, extreme, extreme, extreme, extreme)
            if poison_future_and_post_cutoff
            else ("20260327", 67.0, 69.0, 66.5, 68.0, 210000.0)
        ),
    ]
    btc = [
        ("2026-03-24T09:00:00", 95000.0, 97000.0, 94500.0, 96000.0, 2800.0, 268800000.0),
        ("2026-03-25T09:00:00", 97000.0, 99000.0, 96500.0, 98000.0, 2900.0, 284200000.0),
        ("2026-03-26T09:00:00", 99000.0, 101000.0, 98500.0, 100000.0, 3000.0, 300000000.0),
        (
            ("2026-03-27T09:00:00", extreme, extreme, extreme, extreme, extreme, extreme)
            if poison_future_and_post_cutoff
            else ("2026-03-27T09:00:00", 103000.0, 105000.0, 102500.0, 104000.0, 3100.0, 322400000.0)
        ),
    ]
    # FRED daily(release_lag_days=1): 03-26(avail=03-28 06:00), 03-27(avail=03-29 06:00) 모두 03-27 16:00 이후
    us10: list[tuple[str, float | str]] = [
        ("2026-03-24", 3.75),
        ("2026-03-25", 4.00),
        ("2026-03-26", extreme if poison_future_and_post_cutoff else 4.25),
        ("2026-03-27", extreme if poison_future_and_post_cutoff else 4.50),
    ]
    us2: list[tuple[str, float | str]] = [
        ("2026-03-24", 3.25),
        ("2026-03-25", 3.50),
        ("2026-03-26", extreme if poison_future_and_post_cutoff else 3.75),
        ("2026-03-27", extreme if poison_future_and_post_cutoff else 3.875),
    ]

    if poison_future_and_post_cutoff:
        # 동일 월(month=03) 미래 거래일 2026-03-30 극단값(999999.0) 일괄 주입
        kospi.append(("20260330", extreme, extreme, extreme, extreme, extreme, extreme))
        nikkei.append(("20260330", extreme, extreme, extreme, extreme, extreme))
        fx.append(("20260330", extreme, extreme, extreme, extreme, extreme))
        ktb10.append(("20260330", extreme))
        ktb3.append(("20260330", extreme))
        equity.append(("20260330", extreme, extreme, extreme, extreme, extreme, extreme))
        nasdaq.append(("20260330", extreme, extreme, extreme, extreme, extreme))
        wti.append(("20260330", extreme, extreme, extreme, extreme, extreme))
        btc.append(("2026-03-30T09:00:00", extreme, extreme, extreme, extreme, extreme, extreme))
        us10.append(("2026-03-30", extreme))
        us2.append(("2026-03-30", extreme))

    return {
        "asia": {
            "kis_kospi_daily": _make_kis_domestic_index_payload(kospi),
            "kis_asia_japan_nikkei_daily": _make_kis_overseas_index_payload(nikkei),
            "kis_fx_krw_usd_daily": _make_kis_overseas_index_payload(fx),
            "ecos_ktb_10y_daily": _make_ecos_payload(ktb10),
            "ecos_ktb_3y_daily": _make_ecos_payload(ktb3),
            "ecos_cpi_monthly": _make_ecos_payload(cpi_monthly),
            "kis_equity_samsung_daily": _make_kis_equity_payload(equity),
        },
        "global": {
            "kis_nasdaq_composite_daily": _make_kis_overseas_index_payload(nasdaq),
            "fred_us_treasury_10y_daily": _make_fred_payload(us10),
            "fred_us_treasury_2y_daily": _make_fred_payload(us2),
            "kis_commodity_wti_daily": _make_kis_commodity_payload(wti),
        },
        "crypto": {
            "upbit_krw_btc_daily": _make_upbit_payload(btc),
        },
    }


async def _run_bronze_and_silver_for_all_markets(
    *,
    cfg: ConfigManager,
    s3_settings: S3Settings,
    market_specs: Mapping[str, dict[str, ResolvedJobSpec]],
    market_payloads: Mapping[str, Mapping[str, Any]],
    execution_date: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """asia·global·crypto 3개 시장의 Bronze → Silver 실배선 배치를 순차 실행한다."""
    bronze_results: dict[str, dict[str, Any]] = {}
    silver_results: dict[str, dict[str, Any]] = {}
    for market in ("asia", "global", "crypto"):
        bronze = _build_bronze_pipeline_with_stub_extractor(
            workflow_id=f"bronze_daily_{market}",
            cfg=cfg,
            s3_settings=s3_settings,
            job_specs=market_specs[market],
            payloads=market_payloads[market],
        )
        async with bronze:
            bronze_results[market] = await bronze.run_batch(execution_date=execution_date)

        silver = create_pipeline(
            f"silver_daily_{market}",
            cfg,
            s3_settings,
            resolved_jobs=market_specs[market],
        )
        async with silver:
            silver_results[market] = await silver.run_batch(execution_date=execution_date)

    return bronze_results, silver_results


def _read_concat_parquet_by_prefix(
    fake_s3: _InMemoryFakeS3Client,
    bucket: str,
    prefix: str,
    sort_cols: list[str],
) -> pd.DataFrame:
    """지정 S3 프리픽스 하위 모든 월별 Parquet을 읽어 정렬 결합한 DataFrame을 반환한다."""
    keys = [k for k in fake_s3.keys_in_bucket(bucket, prefix=prefix) if k.endswith(".parquet")]
    frames = [fake_s3.read_parquet(bucket, key) for key in keys]
    return pd.concat(frames, ignore_index=True).sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


# ==============================================================================
# 흐름 2: 정상 메달리온 3계층 실배선 흐름 — 시점 정렬·물리 격리·증분 연속성
# ==============================================================================
def test_medallion_bronze_to_silver_to_gold_feature_store_real_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 5대 도메인 설정·카탈로그 작업 명세 및 공용 인메모리 Fake S3 연결
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    cfg = _load_five_domain_config()
    assert cfg.pipeline is not None
    s3_settings = _dummy_s3_settings()
    market_specs = _select_five_domain_job_specs(cfg)

    bronze_bucket = cfg.global_config.storage.datasets["bronze"].bucket_name
    silver_bucket = cfg.global_config.storage.datasets["silver"].bucket_name
    gold_bucket = cfg.global_config.storage.datasets["gold"].bucket_name
    bronze_manifest_store = _build_manifest_store(cfg, "bronze", s3_settings)
    silver_manifest_store = _build_manifest_store(cfg, "silver", s3_settings)

    # 실행 (Act) — 3거래일 연속 일간 증분(03-30 → 03-31 월말/분기말 → 04-01 월 경계) Bronze→Silver→Gold 실배선
    async def _execute_three_day_incremental() -> tuple[
        dict[str, dict[str, dict[str, Any]]],
        dict[str, dict[str, dict[str, Any]]],
        dict[str, dict[str, Any]],
    ]:
        bronze_by_day: dict[str, dict[str, dict[str, Any]]] = {}
        silver_by_day: dict[str, dict[str, dict[str, Any]]] = {}
        gold_by_day: dict[str, dict[str, Any]] = {}

        schedule = (
            ("20260330", "day1_0330"),
            ("20260331", "day2_inc_0331"),
            ("20260401", "day3_inc_0401"),
        )
        for exec_date, stage in schedule:
            b_res, s_res = await _run_bronze_and_silver_for_all_markets(
                cfg=cfg,
                s3_settings=s3_settings,
                market_specs=market_specs,
                market_payloads=_build_incremental_stage_payloads(stage),
                execution_date=exec_date,
            )
            gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
            async with gold:
                g_res = await gold.run_batch(execution_date=exec_date)
            bronze_by_day[exec_date] = b_res
            silver_by_day[exec_date] = s_res
            gold_by_day[exec_date] = g_res

        return bronze_by_day, silver_by_day, gold_by_day

    bronze_by_day, silver_by_day, gold_by_day = asyncio.run(_execute_three_day_incremental())

    # 검증 (Assert) — 1) Bronze 3시장 정상 적재·schedule_group 키 물리 격리·빈 {} 제외 건수 집계
    bronze_keys = fake_s3.keys_in_bucket(bronze_bucket)
    for exec_date in ("20260330", "20260331", "20260401"):
        for market in ("asia", "global", "crypto"):
            assert bronze_by_day[exec_date][market]["status"] == STATUS_SUCCESS
            assert bronze_by_day[exec_date][market]["manifest_key"] in bronze_keys
            assert silver_by_day[exec_date][market]["status"] == STATUS_SUCCESS
            assert silver_by_day[exec_date][market]["invalid_quality_rows"] == 0

    asia_overseas_key = (
        "bronze/api_raw/provider=kis/source=kis_overseas_index/"
        "year=2026/month=03/day=31/kis_overseas_index_asia_20260331.jsonl.zst"
    )
    global_overseas_key = (
        "bronze/api_raw/provider=kis/source=kis_overseas_index/"
        "year=2026/month=03/day=31/kis_overseas_index_global_20260331.jsonl.zst"
    )
    assert asia_overseas_key in bronze_keys
    assert global_overseas_key in bronze_keys

    global_bronze_manifest_0331 = bronze_manifest_store.load_manifest("bronze_daily_global", "20260331")
    assert global_bronze_manifest_0331 is not None
    # kis_commodity_wti_daily는 2건의 유효 행 양쪽에 빈 {}가 섞여도 유효 2건만 집계
    assert global_bronze_manifest_0331.jobs["kis_commodity_wti_daily"].record_count == 2

    # 2) Silver 5대 도메인 available_at 원장·SilverRunManifest·output1 차단·FRED "." 통과·월간 말일 정규화 검증
    silver_all_keys = fake_s3.keys_in_bucket(silver_bucket)
    silver_parquet_keys = [k for k in silver_all_keys if k.endswith(".parquet")]
    expected_silver_parquets = sorted(
        [
            "silver/macro/year=2025/month=09/asia.parquet",
            "silver/macro/year=2026/month=02/asia.parquet",
            "silver/macro/year=2026/month=03/asia.parquet",
            "silver/macro/year=2026/month=03/global.parquet",
            "silver/macro/year=2026/month=04/asia.parquet",
            "silver/macro/year=2026/month=04/global.parquet",
            "silver/market/year=2026/month=03/asia.parquet",
            "silver/market/year=2026/month=03/global.parquet",
            "silver/market/year=2026/month=04/asia.parquet",
            "silver/market/year=2026/month=04/global.parquet",
            "silver/commodity/year=2026/month=03/global.parquet",
            "silver/commodity/year=2026/month=04/global.parquet",
            "silver/crypto/year=2026/month=03/crypto.parquet",
            "silver/crypto/year=2026/month=04/crypto.parquet",
            "silver/equity/year=2026/month=03/asia.parquet",
            "silver/equity/year=2026/month=04/asia.parquet",
        ]
    )
    assert silver_parquet_keys == expected_silver_parquets

    for exec_date in ("20260330", "20260331", "20260401"):
        for market in ("asia", "global", "crypto"):
            silver_manifest = silver_manifest_store.load_silver_manifest(
                f"silver_daily_{market}", exec_date
            )
            assert silver_manifest is not None
            assert silver_manifest.status == MANIFEST_SILVER_SUCCESS
            assert silver_manifest.invalid_quality_rows == 0

    derived_feature_names = set(OHLCV_MODEL_FEATURE_COLS) | set(MACRO_MODEL_FEATURE_COLS)
    for key in expected_silver_parquets:
        silver_df = fake_s3.read_parquet(silver_bucket, key)
        assert "available_at" in silver_df.columns
        assert derived_feature_names.isdisjoint(silver_df.columns)
        assert not silver_df.duplicated(subset=["job_id", "trade_date"]).any()
        assert bool(silver_df["is_quality_valid"].all())

    market_asia_03 = fake_s3.read_parquet(silver_bucket, "silver/market/year=2026/month=03/asia.parquet")
    market_global_03 = fake_s3.read_parquet(silver_bucket, "silver/market/year=2026/month=03/global.parquet")
    assert len(market_asia_03) == 12  # 3종목(kospi, nikkei, fx) × 4거래일 (중복 Upsert 폭증 0)
    assert len(market_global_03) == 4  # nasdaq_composite × 4거래일
    assert set(market_asia_03["job_id"]) == {
        "kis_kospi_daily",
        "kis_asia_japan_nikkei_daily",
        "kis_fx_krw_usd_daily",
    }
    assert set(market_global_03["job_id"]) == {"kis_nasdaq_composite_daily"}

    # output1 오염 트랩(999999.0) 미전파: futures_prev_* 전부 NaN, close는 output2 원값 유지
    kospi_silver = market_asia_03.loc[market_asia_03["job_id"] == "kis_kospi_daily"]
    assert kospi_silver["futures_prev_open"].isna().all()
    assert kospi_silver["futures_prev_high"].isna().all()
    assert kospi_silver["futures_prev_low"].isna().all()
    assert not (kospi_silver["close"] == 999999.0).any()
    assert (
        kospi_silver.loc[kospi_silver["trade_date"] == pd.Timestamp("2026-03-31"), "available_at"].iloc[0]
        == pd.Timestamp("2026-03-31 16:00:00")
    )

    # global OHLCV(T+1 06:00 KST)·crypto(T+1 09:00 KST) 물리 가용 시각 검증
    assert (
        market_global_03.loc[
            market_global_03["trade_date"] == pd.Timestamp("2026-03-30"), "available_at"
        ].iloc[0]
        == pd.Timestamp("2026-03-31 06:00:00")
    )
    crypto_03 = fake_s3.read_parquet(silver_bucket, "silver/crypto/year=2026/month=03/crypto.parquet")
    assert (
        crypto_03.loc[crypto_03["trade_date"] == pd.Timestamp("2026-03-30"), "available_at"].iloc[0]
        == pd.Timestamp("2026-03-31 09:00:00")
    )

    # FRED "." 공휴일 결측(03-27)은 value=NaN · is_quality_valid=True · release_lag_days=1(T+2 06:00) 통과
    macro_global_03 = fake_s3.read_parquet(silver_bucket, "silver/macro/year=2026/month=03/global.parquet")
    fred_holiday_row = macro_global_03.loc[
        (macro_global_03["job_id"] == "fred_us_treasury_10y_daily")
        & (macro_global_03["trade_date"] == pd.Timestamp("2026-03-27"))
    ]
    assert len(fred_holiday_row) == 1
    assert pd.isna(fred_holiday_row["value"].iloc[0])
    assert bool(fred_holiday_row["is_quality_valid"].iloc[0]) is True
    assert fred_holiday_row["available_at"].iloc[0] == pd.Timestamp("2026-03-29 06:00:00")

    # 비일간 월간 거시(ecos_cpi_monthly): "202602" → 말일(02-28) · release_lag_days=31 → 03-31 09:00 KST
    macro_asia_02 = fake_s3.read_parquet(silver_bucket, "silver/macro/year=2026/month=02/asia.parquet")
    assert len(macro_asia_02) == 1
    assert macro_asia_02["trade_date"].iloc[0] == pd.Timestamp("2026-02-28")
    assert macro_asia_02["as_of_date"].iloc[0] == pd.Timestamp("2026-03-31")
    assert macro_asia_02["available_at"].iloc[0] == pd.Timestamp("2026-03-31 09:00:00")

    # 3) Gold 3일 증분 실행 상태 및 6대 Feature Store(23/9/5컬럼, available_at 포함) 스키마 계약 검증
    assert gold_by_day["20260330"]["status"] == STATUS_SUCCESS
    assert gold_by_day["20260330"]["total_tables"] == 5  # 월요일 03-30: commodity 신규 가용 행 0건
    assert gold_by_day["20260331"]["status"] == STATUS_SUCCESS
    assert gold_by_day["20260331"]["total_tables"] == 6
    assert gold_by_day["20260331"]["evaluated_days"] == 3  # 02-28(월간) · 03-30(해외/크립토) · 03-31(아시아)
    assert gold_by_day["20260401"]["status"] == STATUS_SUCCESS
    assert gold_by_day["20260401"]["total_tables"] == 6
    assert gold_by_day["20260401"]["evaluated_days"] == 3  # 03-30(FRED) · 03-31(해외/크립토) · 04-01(아시아)

    gold_accumulated: dict[str, pd.DataFrame] = {}
    for table in (*SILVER_DOMAINS, "cross_domain"):
        pk_cols = ["trade_date", "feature_id"] if table == "cross_domain" else ["trade_date", "job_id"]
        df = _read_concat_parquet_by_prefix(
            fake_s3,
            gold_bucket,
            f"gold/feature_store/{table}/",
            pk_cols,
        )
        assert not df.duplicated(subset=pk_cols).any()
        gold_accumulated[table] = df

    for ohlcv_domain in ("market", "commodity", "crypto", "equity"):
        assert list(gold_accumulated[ohlcv_domain].columns) == list(OHLCV_PANEL_OUTPUT_COLS)
        assert len(gold_accumulated[ohlcv_domain].columns) == 66
    assert list(gold_accumulated["macro"].columns) == list(MACRO_PANEL_OUTPUT_COLS)
    assert len(gold_accumulated["macro"].columns) == 13
    assert list(gold_accumulated["cross_domain"].columns) == list(CROSS_DOMAIN_OUTPUT_COLS)
    assert len(gold_accumulated["cross_domain"].columns) == 5

    # 4) 독립 손계산 오라클 정합성 검증 (output2 전용, FRED "." 건너뛰기, 540d 월간, 이종 시차 asof, KRX 달력 축)
    market_idx = gold_accumulated["market"].set_index(["job_id", "trade_date"])
    assert market_idx.loc[("kis_kospi_daily", pd.Timestamp("2026-03-31")), "log_return_1d"] == pytest.approx(
        math.log(2420.0 / 2200.0)
    )
    assert market_idx.loc[
        ("kis_kospi_daily", pd.Timestamp("2026-03-31")), "intraday_range_ratio"
    ] == pytest.approx((2460.0 - 2360.0) / 2400.0)
    assert pd.isna(market_idx.loc[("kis_kospi_daily", pd.Timestamp("2026-03-31")), "futures_basis_ratio"])
    assert pd.isna(
        market_idx.loc[("kis_kospi_daily", pd.Timestamp("2026-03-31")), "futures_intraday_range_ratio"]
    )
    assert market_idx.loc[
        ("kis_asia_japan_nikkei_daily", pd.Timestamp("2026-03-31")), "log_return_1d"
    ] == pytest.approx(math.log(39400.0 / 39000.0))
    assert market_idx.loc[
        ("kis_nasdaq_composite_daily", pd.Timestamp("2026-03-30")), "log_return_1d"
    ] == pytest.approx(math.log(11025.0 / 10500.0))
    assert market_idx.loc[
        ("kis_nasdaq_composite_daily", pd.Timestamp("2026-03-31")), "log_return_1d"
    ] == pytest.approx(math.log(11500.0 / 11025.0))

    commodity_idx = gold_accumulated["commodity"].set_index(["job_id", "trade_date"])
    assert commodity_idx.loc[
        ("kis_commodity_wti_daily", pd.Timestamp("2026-03-30")), "log_return_1d"
    ] == pytest.approx(math.log(72.0 / 68.0))
    assert commodity_idx.loc[
        ("kis_commodity_wti_daily", pd.Timestamp("2026-03-31")), "log_return_1d"
    ] == pytest.approx(math.log(76.0 / 72.0))

    crypto_idx = gold_accumulated["crypto"].set_index(["job_id", "trade_date"])
    assert crypto_idx.loc[
        ("upbit_krw_btc_daily", pd.Timestamp("2026-03-29")), "log_return_1d"
    ] == pytest.approx(math.log(106000.0 / 104000.0))
    assert crypto_idx.loc[
        ("upbit_krw_btc_daily", pd.Timestamp("2026-03-31")), "log_return_1d"
    ] == pytest.approx(math.log(112000.0 / 108000.0))

    equity_idx = gold_accumulated["equity"].set_index(["job_id", "trade_date"])
    assert equity_idx.loc[
        ("kis_equity_samsung_daily", pd.Timestamp("2026-04-01")), "log_return_1d"
    ] == pytest.approx(math.log(55000.0 / 54000.0))

    macro_idx = gold_accumulated["macro"].set_index(["job_id", "trade_date"])
    # FRED 03-30(avail=04-01 06:00): 03-27 "." 결측을 건너뛰고 직전 유효 관측 03-26(4.00)과 차분
    assert macro_idx.loc[
        ("fred_us_treasury_10y_daily", pd.Timestamp("2026-03-30")), "value_change_1d"
    ] == pytest.approx(4.50 - 4.00)
    # 월간 거시 2026-02-28(avail=03-31 09:00): 540d 창으로 182일 전 2025-09-30(100.0) 판독 + 비일간 4컬럼 마스킹
    cpi_row = macro_idx.loc[("ecos_cpi_monthly", pd.Timestamp("2026-02-28"))]
    assert cpi_row["value_change_1d"] == pytest.approx(102.5 - 100.0)
    assert pd.isna(cpi_row["value_change_5d"])
    assert pd.isna(cpi_row["value_change_20d"])
    assert pd.isna(cpi_row["value_change_60d"])
    assert pd.isna(cpi_row["value_zscore_60d"])

    cross_idx = gold_accumulated["cross_domain"].set_index(["feature_id", "trade_date"])
    # 일요일(03-29) 크립토 거래일은 KRX 달력 축(kis_kospi_daily)에서 제외됨
    assert pd.Timestamp("2026-03-29") not in set(gold_accumulated["cross_domain"]["trade_date"])
    assert cross_idx.loc[("us_yield_spread_10y_2y", pd.Timestamp("2026-03-30")), "value"] == pytest.approx(
        4.50 - 3.75
    )
    assert cross_idx.loc[("kr_yield_spread_10y_3y", pd.Timestamp("2026-03-31")), "value"] == pytest.approx(
        3.75 - 3.25
    )
    # 03-31 한-미 10Y 금리차: 이종 시차 asof(FRED 03-27 "." 스킵·03-30 04-01 가용 차단 → 03-26 4.00 사용)
    assert cross_idx.loc[("kr_us_10y_spread", pd.Timestamp("2026-03-31")), "value"] == pytest.approx(
        3.75 - 4.00
    )
    # 04-01 한-미 10Y 금리차: 이제 03-30(4.50, avail=04-01 06:00)이 가용해져 즉시 반영
    assert cross_idx.loc[("kr_us_10y_spread", pd.Timestamp("2026-04-01")), "value"] == pytest.approx(
        3.875 - 4.50
    )
    assert cross_idx.loc[
        ("nasdaq_kospi_lag_return_1d", pd.Timestamp("2026-03-31")), "value"
    ] == pytest.approx(math.log(11025.0 / 10500.0) - math.log(2420.0 / 2200.0))
    assert cross_idx.loc[
        ("nasdaq_kospi_lag_return_1d", pd.Timestamp("2026-04-01")), "value"
    ] == pytest.approx(math.log(11500.0 / 11025.0) - math.log(2480.0 / 2420.0))
    assert cross_idx.loc[("month_sin", pd.Timestamp("2026-03-31")), "value"] == pytest.approx(
        math.sin(2.0 * math.pi * 3 / 12.0)
    )
    assert cross_idx.loc[("month_cos", pd.Timestamp("2026-03-31")), "value"] == pytest.approx(
        math.cos(2.0 * math.pi * 3 / 12.0), abs=1e-12
    )
    assert cross_idx.loc[("is_month_end", pd.Timestamp("2026-03-31")), "value"] == pytest.approx(1.0)
    assert cross_idx.loc[("is_quarter_end", pd.Timestamp("2026-03-31")), "value"] == pytest.approx(1.0)
    assert cross_idx.loc[("is_month_end", pd.Timestamp("2026-04-01")), "value"] == pytest.approx(0.0)
    assert cross_idx.loc[("is_quarter_end", pd.Timestamp("2026-04-01")), "value"] == pytest.approx(0.0)

    # 5) 3일 연속 일간 증분 누적(03-30→03-31→04-01) == 단일 구간 일괄 산출([03-30, 04-01]) 비트 동치(유실·중복 0)
    all_silver_domains = {
        domain: _read_concat_parquet_by_prefix(
            fake_s3,
            silver_bucket,
            f"silver/{domain}/",
            ["trade_date", "job_id"],
        )
        for domain in SILVER_DOMAINS
    }
    batch_range_tables = build_feature_store_tables(
        domain_frames=all_silver_domains,
        eval_start=datetime.date(2026, 3, 30),
        eval_end=datetime.date(2026, 4, 1),
        indicators=cfg.pipeline.indicators,
    )
    assert set(batch_range_tables) == set(gold_accumulated)
    for table_name, batch_df in batch_range_tables.items():
        pd.testing.assert_frame_equal(gold_accumulated[table_name], batch_df, check_exact=True)


# ==============================================================================
# 흐름 3: 선행 편향 차단(KRX 16:00)·구조 품질 격리·전원 휴장 EMPTY_MARKET 조기 종료
# ==============================================================================
def test_medallion_blocks_lookahead_bias_and_handles_holiday_empty_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 기준일 2026-03-27(금), 동일 월 미래일 03-30 및 16:00 이후 극단값(999999.0), 토요일 03-28 휴장
    cfg = _load_five_domain_config()
    assert cfg.pipeline is not None
    s3_settings = _dummy_s3_settings()
    market_specs = _select_five_domain_job_specs(cfg)
    silver_bucket = cfg.global_config.storage.datasets["silver"].bucket_name
    gold_bucket = cfg.global_config.storage.datasets["gold"].bucket_name

    clean_payloads = _build_pit_counterfactual_payloads(poison_future_and_post_cutoff=False)
    poisoned_payloads = _build_pit_counterfactual_payloads(poison_future_and_post_cutoff=True)
    corrupt_quality_payloads = _build_pit_counterfactual_payloads(
        poison_future_and_post_cutoff=False,
        corrupt_nikkei_day_0327=True,
    )
    holiday_payloads = _make_empty_holiday_payloads(market_specs)

    # 실행 (Act) — 시나리오 A: 정상 기준선(03-27) Bronze → Silver → Gold 실행
    baseline_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, baseline_s3)

    async def _run_baseline() -> dict[str, Any]:
        await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=clean_payloads,
            execution_date="20260327",
        )
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            return await gold.run_batch(execution_date="20260327")

    baseline_gold_manifest_store = _build_manifest_store(cfg, "gold", s3_settings)
    baseline_gold_res = asyncio.run(_run_baseline())
    baseline_gold_all_keys = baseline_s3.keys_in_bucket(gold_bucket)
    baseline_gold_keys = [k for k in baseline_gold_all_keys if k.endswith(".parquet")]
    baseline_gold_manifest = baseline_gold_manifest_store.load_gold_manifest(
        "gold_daily_feature_store", "20260327"
    )
    baseline_gold_frames = {
        key: baseline_s3.read_parquet(gold_bucket, key) for key in baseline_gold_keys
    }

    # 시나리오 B: 미래(03-30) + KRX 16:00 이후(global/crypto/일간 FRED/비일간 macro/당일 16:01 macro)에 999999.0 주입
    future_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, future_s3)
    future_silver_manifest_store = _build_manifest_store(cfg, "silver", s3_settings)
    future_gold_manifest_store = _build_manifest_store(cfg, "gold", s3_settings)
    future_silver_loader = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset="silver",
        s3_settings=s3_settings,
    )
    post_close_macro_row = pd.DataFrame(
        {
            "trade_date": [pd.Timestamp("2026-03-27")],
            "job_id": ["ecos_post_close_release_daily"],
            "canonical_key": ["POST_CLOSE_MACRO"],
            "schedule_group": ["asia"],
            "frequency": ["D"],
            "value": pd.Series([999999.0], dtype="float32"),
            "as_of_date": [pd.Timestamp("2026-03-27")],
            "available_at": [pd.Timestamp("2026-03-27 16:01:00")],  # KRX 16:00 컷오프 1분 초과
            "is_quality_valid": [True],
            "year": ["2026"],
            "month": ["03"],
        }
    )

    async def _run_counterfactual_and_holiday() -> tuple[
        dict[str, Any],
        dict[str, bytes],
        dict[str, dict[str, Any]],
        dict[str, dict[str, Any]],
        dict[str, Any],
        dict[str, list[pd.Timestamp]],
        bool,
    ]:
        # 1) 03-27 기준 Bronze→Silver 실행 (Silver가 미래 03-30 행 차단, 03-27 Silver 매니페스트 저장)
        await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=poisoned_payloads,
            execution_date="20260327",
        )
        silver_max_dates_0327 = {
            key: [future_s3.read_parquet(silver_bucket, key)["trade_date"].max()]
            for key in future_s3.keys_in_bucket(silver_bucket)
            if key.endswith(".parquet")
        }

        # 2) 03-30 Bronze→Silver 추가 적재해 동일 month=03 Silver Parquet에 미래(03-30=999999.0) 물리 혼입
        await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=poisoned_payloads,
            execution_date="20260330",
        )

        # 2-b) 실제 Silver LoaderService 월별 Upsert로 당일 16:01 KST 장 마감 후 macro 행을 S3 Parquet에 물리 적재
        post_close_upserted = future_silver_loader.execute_load(
            TransformedDTO(
                data=post_close_macro_row,
                meta={
                    "job_id": "silver_daily_asia",
                    "table_path": "macro",
                    "filename": "asia.parquet",
                    "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                    "upsert_keys": ("job_id", "trade_date"),
                    "sort_by": ("trade_date", "job_id"),
                },
            )
        )

        # 3) 03-27 Gold 실배선 실행 (S3 Parquet 왕복 후 미래 03-30 및 16:00 이후·당일 16:01 행 전량 인과 차단)
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            cf_res = await gold.run_batch(execution_date="20260327")
            gold_before_holiday = future_s3.snapshot_bucket(gold_bucket)

            # 4) 토요일(2026-03-28) 전 시장 EMPTY_MARKET Bronze→Silver 실행 후 Gold Gate 1 조기 종료 검증
            hol_bronze, hol_silver = await _run_bronze_and_silver_for_all_markets(
                cfg=cfg,
                s3_settings=s3_settings,
                market_specs=market_specs,
                market_payloads=holiday_payloads,
                execution_date="20260328",
            )
            hol_gold = await gold.run_batch(execution_date="20260328")

        return (
            cf_res,
            gold_before_holiday,
            hol_bronze,
            hol_silver,
            hol_gold,
            silver_max_dates_0327,
            post_close_upserted,
        )

    (
        counterfactual_res,
        gold_before_holiday,
        holiday_bronze_res,
        holiday_silver_res,
        holiday_gold_res,
        silver_max_dates_0327,
        post_close_upserted,
    ) = asyncio.run(_run_counterfactual_and_holiday())
    gold_after_holiday = future_s3.snapshot_bucket(gold_bucket)
    future_gold_keys = [k for k in future_s3.keys_in_bucket(gold_bucket) if k.endswith(".parquet")]
    future_gold_manifest_0327 = future_gold_manifest_store.load_gold_manifest(
        "gold_daily_feature_store", "20260327"
    )
    holiday_gold_manifest_0328 = future_gold_manifest_store.load_gold_manifest(
        "gold_daily_feature_store", "20260328"
    )
    future_gold_frames = {
        key: future_s3.read_parquet(gold_bucket, key) for key in future_gold_keys
    }
    future_silver_frames = {
        domain: _read_concat_parquet_by_prefix(
            future_s3,
            silver_bucket,
            f"silver/{domain}/",
            ["trade_date", "job_id"],
        )
        for domain in SILVER_DOMAINS
    }
    holiday_silver_manifests: dict[str, SilverRunManifest | None] = {
        market: future_silver_manifest_store.load_silver_manifest(
            f"silver_daily_{market}", "20260328"
        )
        for market in ("asia", "global", "crypto")
    }

    # 시나리오 C: 구조 손상 행(high < low) 주입 → Silver is_quality_valid=False 플래깅 + Gold 진입 격리
    quality_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, quality_s3)
    quality_silver_manifest_store = _build_manifest_store(cfg, "silver", s3_settings)

    async def _run_quality_isolation() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        _, s_res = await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=corrupt_quality_payloads,
            execution_date="20260327",
        )
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            g_res = await gold.run_batch(execution_date="20260327")
        return s_res, g_res

    quality_silver_res, quality_gold_res = asyncio.run(_run_quality_isolation())
    asia_quality_manifest = quality_silver_manifest_store.load_silver_manifest(
        "silver_daily_asia", "20260327"
    )
    silver_market_asia = quality_s3.read_parquet(
        silver_bucket, "silver/market/year=2026/month=03/asia.parquet"
    )
    gold_market_quality = quality_s3.read_parquet(
        gold_bucket, "gold/feature_store/market/year=2026/month=03/data.parquet"
    )

    # 검증 (Assert) — 1) Silver는 03-27 실행 시 미래(03-30) 행을 0건으로 차단
    expected_gold_keys = sorted(
        f"gold/feature_store/{table}/year=2026/month=03/data.parquet"
        for table in (*SILVER_DOMAINS, "cross_domain")
    )
    expected_gold_manifest_0327 = build_gold_manifest_key(
        "gold", "gold_daily_feature_store", "20260327"
    )
    expected_gold_manifest_0328 = build_gold_manifest_key(
        "gold", "gold_daily_feature_store", "20260328"
    )
    assert baseline_gold_res["status"] == STATUS_SUCCESS
    assert baseline_gold_keys == expected_gold_keys
    assert baseline_gold_all_keys == sorted([*expected_gold_keys, expected_gold_manifest_0327])
    assert baseline_gold_manifest is not None
    assert baseline_gold_manifest.status == MANIFEST_GOLD_SUCCESS
    for key, max_dates in silver_max_dates_0327.items():
        assert max_dates[0] <= pd.Timestamp("2026-03-27"), f"미래 거래일 누수: {key}"

    # 2) 반사실 S3 5대 도메인에 미래(03-30)·16:00 이후·당일 16:01 극단값(999999.0) 물리 실존 및 Gold 6테이블 비트 동치
    assert post_close_upserted is True
    assert counterfactual_res["status"] == STATUS_SUCCESS
    for domain in SILVER_DOMAINS:
        raw_df = future_silver_frames[domain]
        future_rows = raw_df.loc[raw_df["trade_date"] == pd.Timestamp("2026-03-30")]
        assert not future_rows.empty
        price_or_val_col = "value" if domain == "macro" else "close"
        assert (future_rows[price_or_val_col] == 999999.0).all()

    # S3 Parquet 왕복 후에도 당일 T=03-27(16:01 KST 포함)·03-26·02-28의 post-cutoff 999999.0 행이 물리 실존함을 비공허 검증
    post_cutoff_checks = (
        ("market", "kis_nasdaq_composite_daily", "2026-03-27", "close"),
        ("commodity", "kis_commodity_wti_daily", "2026-03-27", "close"),
        ("crypto", "upbit_krw_btc_daily", "2026-03-27", "close"),
        ("macro", "fred_us_treasury_10y_daily", "2026-03-26", "value"),
        ("macro", "ecos_cpi_monthly", "2026-02-28", "value"),
        ("macro", "ecos_post_close_release_daily", "2026-03-27", "value"),
    )
    for domain, job_id, dt_str, col_name in post_cutoff_checks:
        df = future_silver_frames[domain]
        matched = df.loc[(df["job_id"] == job_id) & (df["trade_date"] == pd.Timestamp(dt_str))]
        assert len(matched) == 1
        assert matched[col_name].iloc[0] == 999999.0
        assert matched["available_at"].iloc[0] > pd.Timestamp("2026-03-27 16:00:00")

    # S3 Parquet 왕복 중 당일 16:01:00 시·분 타임스탬프가 자정으로 절사되지 않고 보존됨을 명시 검증
    post_close_stored = future_silver_frames["macro"].loc[
        (future_silver_frames["macro"]["job_id"] == "ecos_post_close_release_daily")
        & (future_silver_frames["macro"]["trade_date"] == pd.Timestamp("2026-03-27"))
    ]
    assert post_close_stored["available_at"].iloc[0] == pd.Timestamp("2026-03-27 16:01:00")
    assert post_close_stored["value"].iloc[0] == 999999.0

    assert future_gold_keys == expected_gold_keys
    assert future_gold_manifest_0327 is not None
    assert future_gold_manifest_0327.status == MANIFEST_GOLD_SUCCESS
    for key in expected_gold_keys:
        pd.testing.assert_frame_equal(future_gold_frames[key], baseline_gold_frames[key], check_exact=True)

    # 3) 구조 손상 행(high < low): Silver에서 is_quality_valid=False 플래깅 + 매니페스트 기록, Gold 진입 격리
    assert quality_silver_res["asia"]["status"] == STATUS_SUCCESS
    assert quality_silver_res["asia"]["invalid_quality_rows"] == 1
    assert asia_quality_manifest is not None
    assert asia_quality_manifest.status == MANIFEST_SILVER_SUCCESS
    assert asia_quality_manifest.invalid_quality_rows == 1

    corrupt_silver_row = silver_market_asia.loc[
        (silver_market_asia["job_id"] == "kis_asia_japan_nikkei_daily")
        & (silver_market_asia["trade_date"] == pd.Timestamp("2026-03-27"))
    ]
    assert len(corrupt_silver_row) == 1
    assert bool(corrupt_silver_row["is_quality_valid"].iloc[0]) is False

    assert quality_gold_res["status"] == STATUS_SUCCESS
    assert "kis_asia_japan_nikkei_daily" not in set(gold_market_quality["job_id"])
    assert set(gold_market_quality["job_id"]) == {
        "kis_kospi_daily",
        "kis_fx_krw_usd_daily",
        "kis_nasdaq_composite_daily",
    }

    # 4) 전 시장 EMPTY_MARKET Silver 매니페스트 시 Gold Gate 1 STATUS_EMPTY 조기 종료 및 Gold S3 무변경
    for market in ("asia", "global", "crypto"):
        assert holiday_bronze_res[market]["status"] == STATUS_SUCCESS
        assert holiday_bronze_res[market]["empty_jobs"] == len(market_specs[market])
        assert holiday_silver_res[market]["status"] == STATUS_SUCCESS
        hol_manifest = holiday_silver_manifests[market]
        assert hol_manifest is not None
        assert hol_manifest.status == MANIFEST_SILVER_EMPTY
        assert hol_manifest.loaded_tables == {}

    assert holiday_gold_res["status"] == STATUS_EMPTY
    assert holiday_gold_res["evaluated_days"] == 0
    assert set(gold_after_holiday) == set(gold_before_holiday) | {expected_gold_manifest_0328}
    assert {
        k: v for k, v in gold_after_holiday.items() if k != expected_gold_manifest_0328
    } == gold_before_holiday
    assert holiday_gold_manifest_0328 is not None
    assert holiday_gold_manifest_0328.status == MANIFEST_GOLD_EMPTY


# ==============================================================================
# 흐름 4: 완결성 게이트 Fail-Fast(Bronze/Silver 매니페스트·Silent Partial Mart) 및 Gold 부분 적재 실패 전파
# ==============================================================================
def test_medallion_blocks_corrupt_manifest_and_propagates_gold_partial_load_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 5대 도메인 설정·Bronze/Silver S3ManifestStore·정상 ecos_daily 시드 준비
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    cfg = _load_five_domain_config()
    s3_settings = _dummy_s3_settings()
    market_specs = _select_five_domain_job_specs(cfg)
    full_payloads = _build_incremental_stage_payloads("full_0331")

    bronze_bucket = cfg.global_config.storage.datasets["bronze"].bucket_name
    silver_bucket = cfg.global_config.storage.datasets["silver"].bucket_name
    gold_bucket = cfg.global_config.storage.datasets["gold"].bucket_name
    bronze_manifest_store = _build_manifest_store(cfg, "bronze", s3_settings)
    silver_manifest_store = _build_manifest_store(cfg, "silver", s3_settings)
    gold_manifest_store = _build_manifest_store(cfg, "gold", s3_settings)

    ecos_only_specs = {
        "ecos_ktb_10y_daily": market_specs["asia"]["ecos_ktb_10y_daily"],
        "ecos_ktb_3y_daily": market_specs["asia"]["ecos_ktb_3y_daily"],
    }
    missing_bundle_key = (
        "bronze/api_raw/provider=kis/source=kis_domestic_index/"
        "year=2026/month=03/day=31/kis_domestic_index_asia_20260331.jsonl.zst"
    )

    async def _seed_valid_ecos_bronze_bundle() -> SourceBundleRecord:
        bronze_ecos = _build_bronze_pipeline_with_stub_extractor(
            workflow_id="bronze_daily_asia",
            cfg=cfg,
            s3_settings=s3_settings,
            job_specs=ecos_only_specs,
            payloads=full_payloads["asia"],
        )
        async with bronze_ecos:
            await bronze_ecos.run_batch(execution_date="20260331")
        seeded_manifest = bronze_manifest_store.load_manifest("bronze_daily_asia", "20260331")
        assert seeded_manifest is not None
        return seeded_manifest.sources["ecos_daily"]

    async def _run_silver_asia(execution_date: str) -> dict[str, Any]:
        silver = create_pipeline(
            "silver_daily_asia",
            cfg,
            s3_settings,
            resolved_jobs=market_specs["asia"],
        )
        async with silver:
            return await silver.run_batch(execution_date=execution_date)

    async def _run_gold(execution_date: str) -> dict[str, Any]:
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            return await gold.run_batch(execution_date=execution_date)

    # 실행 (Act) — 케이스 1: 상류 Bronze 매니페스트 미존재 시 Silver(require_manifest=True) Silent Fallback 차단
    res_missing_bronze_manifest = asyncio.run(_run_silver_asia("20260330"))
    silver_parquets_after_missing_manifest = [
        k for k in fake_s3.keys_in_bucket(silver_bucket) if k.endswith(".parquet")
    ]
    silver_failed_manifest_0330 = silver_manifest_store.load_silver_manifest("silver_daily_asia", "20260330")

    # 케이스 2: 실존 ecos_daily 정상 번들(2건) + kis_kospi_daily FAILED 공존 매니페스트
    ecos_bundle = asyncio.run(_seed_valid_ecos_bronze_bundle())
    bronze_keys_after_seed = fake_s3.keys_in_bucket(bronze_bucket)
    failed_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260331",
        extract_mode="TODAY",
        created_at="2026-03-31T18:00:00+09:00",
        sources={"ecos_daily": ecos_bundle},
        jobs={
            "ecos_ktb_10y_daily": JobRunRecord(
                job_id="ecos_ktb_10y_daily",
                source_id="ecos_daily",
                provider="ECOS",
                status=MANIFEST_JOB_SUCCESS,
                record_count=4,
            ),
            "ecos_ktb_3y_daily": JobRunRecord(
                job_id="ecos_ktb_3y_daily",
                source_id="ecos_daily",
                provider="ECOS",
                status=MANIFEST_JOB_SUCCESS,
                record_count=4,
            ),
            "kis_kospi_daily": JobRunRecord(
                job_id="kis_kospi_daily",
                source_id="kis_domestic_index",
                provider="KIS",
                status=MANIFEST_JOB_FAILED,
                record_count=0,
                error="KIS API 503 Service Unavailable",
            ),
        },
    )
    bronze_manifest_store.save_manifest(failed_manifest)
    res_failed_manifest = asyncio.run(_run_silver_asia("20260331"))
    silver_parquets_after_failed = [
        k for k in fake_s3.keys_in_bucket(silver_bucket) if k.endswith(".parquet")
    ]
    silver_failed_manifest_0331 = silver_manifest_store.load_silver_manifest("silver_daily_asia", "20260331")

    # 케이스 3: 실존 ecos_daily 정상 번들(2건) + S3에서 누락된 kis_domestic_index 번들 공존 매니페스트
    missing_bundle_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260331",
        extract_mode="TODAY",
        created_at="2026-03-31T18:05:00+09:00",
        sources={
            "ecos_daily": ecos_bundle,
            "kis_domestic_index": SourceBundleRecord(
                source_id="kis_domestic_index",
                provider="KIS",
                s3_key=missing_bundle_key,
                job_ids=("kis_kospi_daily",),
            ),
        },
        jobs={
            "ecos_ktb_10y_daily": JobRunRecord(
                job_id="ecos_ktb_10y_daily",
                source_id="ecos_daily",
                provider="ECOS",
                status=MANIFEST_JOB_SUCCESS,
                record_count=4,
            ),
            "ecos_ktb_3y_daily": JobRunRecord(
                job_id="ecos_ktb_3y_daily",
                source_id="ecos_daily",
                provider="ECOS",
                status=MANIFEST_JOB_SUCCESS,
                record_count=4,
            ),
            "kis_kospi_daily": JobRunRecord(
                job_id="kis_kospi_daily",
                source_id="kis_domestic_index",
                provider="KIS",
                status=MANIFEST_JOB_SUCCESS,
                record_count=4,
            ),
        },
    )
    bronze_manifest_store.save_manifest(missing_bundle_manifest)
    res_missing_bundle = asyncio.run(_run_silver_asia("20260331"))
    silver_parquets_after_missing_bundle = [
        k for k in fake_s3.keys_in_bucket(silver_bucket) if k.endswith(".parquet")
    ]
    silver_failed_manifest_missing_bundle = silver_manifest_store.load_silver_manifest(
        "silver_daily_asia", "20260331"
    )

    # 케이스 4: Gold Gate 1 — silver_daily_asia FAILED + silver_daily_global·crypto 매니페스트 미존재 시 차단
    res_gold_gate1 = asyncio.run(_run_gold("20260331"))
    gold_all_keys_after_gate1 = fake_s3.keys_in_bucket(gold_bucket)
    gold_keys_after_gate1 = [k for k in gold_all_keys_after_gate1 if k.endswith(".parquet")]
    gold_failed_manifest_gate1 = gold_manifest_store.load_gold_manifest(
        "gold_daily_feature_store", "20260331"
    )

    # 케이스 5: Gold Gate 2 — 정상 3시장 Silver 적재 후 commodity S3 Parquet 삭제(Silent Partial Mart) 시 차단
    asyncio.run(
        _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=full_payloads,
            execution_date="20260331",
        )
    )
    commodity_silver_key = "silver/commodity/year=2026/month=03/global.parquet"
    removed_commodity_bytes = fake_s3.delete_object(silver_bucket, commodity_silver_key)
    res_gold_gate2 = asyncio.run(_run_gold("20260331"))
    gold_all_keys_after_gate2 = fake_s3.keys_in_bucket(gold_bucket)
    gold_keys_after_gate2 = [k for k in gold_all_keys_after_gate2 if k.endswith(".parquet")]
    gold_failed_manifest_gate2 = gold_manifest_store.load_gold_manifest(
        "gold_daily_feature_store", "20260331"
    )

    # 케이스 6: 삭제된 commodity 복원 후 Gold crypto 테이블 put_object에만 AccessDenied 주입
    fake_s3.put_object(Bucket=silver_bucket, Key=commodity_silver_key, Body=removed_commodity_bytes)

    def _deny_gold_crypto(bucket: str, key: str) -> Exception | None:
        if bucket == gold_bucket and key.startswith("gold/feature_store/crypto/"):
            return ClientError(
                {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}},
                "PutObject",
            )
        return None

    fake_s3.put_error_hook = _deny_gold_crypto
    res_gold_partial = asyncio.run(_run_gold("20260331"))
    gold_failed_manifest_partial = gold_manifest_store.load_gold_manifest(
        "gold_daily_feature_store", "20260331"
    )

    # 검증 (Assert) — 1) Bronze 매니페스트 미존재·FAILED·누락 번들 시 Silver 무오염 차단 + FAILED 매니페스트 기록
    assert res_missing_bronze_manifest["status"] == STATUS_FAIL_PROCESS
    assert res_missing_bronze_manifest["error_info"]["missing_manifest"] is True
    assert silver_parquets_after_missing_manifest == []
    assert silver_failed_manifest_0330 is not None
    assert silver_failed_manifest_0330.status == MANIFEST_SILVER_FAILED
    assert silver_failed_manifest_0330.loaded_tables == {}

    assert ecos_bundle.s3_key in bronze_keys_after_seed
    assert res_failed_manifest["status"] == STATUS_FAIL_PROCESS
    assert res_failed_manifest["fail_jobs"] == 1
    assert res_failed_manifest["error_info"]["failed_job_ids"] == ["kis_kospi_daily"]
    assert silver_parquets_after_failed == []
    assert silver_failed_manifest_0331 is not None
    assert silver_failed_manifest_0331.status == MANIFEST_SILVER_FAILED

    assert res_missing_bundle["status"] == STATUS_FAIL_PROCESS
    assert res_missing_bundle["success_jobs"] == 2
    assert res_missing_bundle["fail_jobs"] == 1
    assert any(
        detail["job_id"] == "kis_kospi_daily" and detail["status"] == STATUS_FAIL_READ
        for detail in res_missing_bundle["details"]
    )
    assert silver_parquets_after_missing_bundle == []
    assert silver_failed_manifest_missing_bundle is not None
    assert silver_failed_manifest_missing_bundle.status == MANIFEST_SILVER_FAILED

    # 2) Gold Gate 1(상류 Silver 매니페스트 미존재·FAILED) 및 Gate 2(Silent Partial Mart) 차단·Gold S3 무오염
    assert res_gold_gate1["status"] == STATUS_FAIL_PROCESS
    assert res_gold_gate1["error_info"]["missing_workflows"] == [
        "silver_daily_global",
        "silver_daily_crypto",
    ]
    assert res_gold_gate1["error_info"]["failed_workflows"]["silver_daily_asia"]["status"] == (
        MANIFEST_SILVER_FAILED
    )
    expected_gold_manifest_0331 = build_gold_manifest_key(
        "gold", "gold_daily_feature_store", "20260331"
    )
    assert gold_keys_after_gate1 == []
    assert gold_all_keys_after_gate1 == [expected_gold_manifest_0331]
    assert gold_failed_manifest_gate1 is not None
    assert gold_failed_manifest_gate1.status == MANIFEST_GOLD_FAILED

    assert res_gold_gate2["status"] == STATUS_FAIL_PROCESS
    assert res_gold_gate2["error_info"]["missing_domains"] == ["commodity"]
    assert "commodity" in res_gold_gate2["error_info"]["expected_domains"]
    assert gold_keys_after_gate2 == []
    assert gold_all_keys_after_gate2 == [expected_gold_manifest_0331]
    assert gold_failed_manifest_gate2 is not None
    assert gold_failed_manifest_gate2.status == MANIFEST_GOLD_FAILED

    # 3) Gold 부분 적재 실패(crypto AccessDenied) 시 STATUS_FAIL_PROCESS 및 details 내 STATUS_FAIL_LOAD 전파
    assert res_gold_partial["status"] == STATUS_FAIL_PROCESS
    assert res_gold_partial["fail"] == 1
    assert res_gold_partial["success"] == 5

    details_by_table = {detail["table_name"]: detail for detail in res_gold_partial["details"]}
    assert details_by_table["crypto"]["status"] == STATUS_FAIL_LOAD
    assert details_by_table["crypto"]["rows"] == 0
    assert "AccessDenied" in str(details_by_table["crypto"]["error"])
    assert [t["table_name"] for t in res_gold_partial["error_info"]["failed_tables"]] == ["crypto"]

    expected_remaining_gold = sorted(
        [
            "gold/feature_store/commodity/year=2026/month=03/data.parquet",
            "gold/feature_store/cross_domain/year=2026/month=03/data.parquet",
            "gold/feature_store/equity/year=2026/month=03/data.parquet",
            "gold/feature_store/macro/year=2026/month=02/data.parquet",
            "gold/feature_store/macro/year=2026/month=03/data.parquet",
            "gold/feature_store/market/year=2026/month=03/data.parquet",
        ]
    )
    assert [
        k for k in fake_s3.keys_in_bucket(gold_bucket) if k.endswith(".parquet")
    ] == expected_remaining_gold
    assert fake_s3.keys_in_bucket(gold_bucket) == sorted(
        [*expected_remaining_gold, expected_gold_manifest_0331]
    )
    assert gold_failed_manifest_partial is not None
    assert gold_failed_manifest_partial.status == MANIFEST_GOLD_FAILED
