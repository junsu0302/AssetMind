"""메달리온 5대 도메인(Bronze → Silver 순수 원장 → Gold Feature Store 6테이블) 실배선 통합 테스트.

내부 프로덕션 모듈(Bronze/Silver/GoldPipeline, S3ManifestStore, Loader/ReaderService,
S3Zstd/Parquet Loader·Reader, TransformerService, silver_table_builder, feature_store_builder,
panel_features, cross_domain_features)을 모킹 없이 실제 연결(Real Wiring)하고,
외부 경계 2곳(Boto3 S3 클라이언트 생성부·외부 HTTP 수집기)만 최소 격리한다.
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
from src.common.dtos import ExtractedDTO, ResolvedJobSpec
from src.config import S3Settings, load_config
from src.config.schemas.config import ConfigManager
from src.config.schemas.pipeline import BronzeWorkflowConfig
from src.feature.store.cross_domain_features import CROSS_DOMAIN_OUTPUT_COLS
from src.feature.store.panel_features import (
    MACRO_PANEL_FEATURE_COLS,
    MACRO_PANEL_OUTPUT_COLS,
    OHLCV_PANEL_FEATURE_COLS,
    OHLCV_PANEL_OUTPUT_COLS,
)
from src.loader.loader_service import LoaderService
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY,
    STATUS_FAIL_LOAD,
    STATUS_FAIL_PROCESS,
    STATUS_SUCCESS,
)
from src.pipeline.bronze_pipeline import BronzePipeline
from src.pipeline.manifest import (
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    BronzeRunManifest,
    JobRunRecord,
    S3ManifestStore,
    SourceBundleRecord,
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
    "src.pipeline.manifest.create_boto3_s3_client",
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
    """실제 카탈로그 전개 결과에서 5대 도메인 대표 작업과 equity 스키마 기반 1건을 조립한다."""
    assert cfg.pipeline is not None
    asia_all = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_asia")
    global_all = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_global")
    crypto_all = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_crypto")

    # 실제 configs/pipeline/schemas.yaml의 kis_domestic_equity 계약을 사용하는 equity 작업 1건 추가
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
    )

    return {
        "asia": {
            "kis_kospi_daily": asia_all["kis_kospi_daily"],
            "kis_fx_krw_usd_daily": asia_all["kis_fx_krw_usd_daily"],
            "ecos_ktb_10y_daily": asia_all["ecos_ktb_10y_daily"],
            "ecos_ktb_3y_daily": asia_all["ecos_ktb_3y_daily"],
            "kis_equity_samsung_daily": samsung_equity,
        },
        "global": {
            "kis_nasdaq_daily": global_all["kis_nasdaq_daily"],
            "fred_us_treasury_10y_daily": global_all["fred_us_treasury_10y_daily"],
            "fred_us_treasury_2y_daily": global_all["fred_us_treasury_2y_daily"],
            "kis_commodity_wti_daily": global_all["kis_commodity_wti_daily"],
        },
        "crypto": {
            "upbit_krw_btc_daily": crypto_all["upbit_krw_btc_daily"],
        },
    }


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
    dataset_cfg, backend_cfg = cfg.global_config.storage.resolve_s3_dataset(wf.target_dataset)
    loader_service = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset=wf.target_dataset,
        s3_settings=s3_settings,
    )
    manifest_store = S3ManifestStore(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        prefix=dataset_cfg.prefix,
        s3_settings=s3_settings,
        io_policy=backend_cfg.io_policy,
    )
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
    *,
    futures_open: float,
    futures_high: float,
    futures_low: float,
) -> dict[str, Any]:
    """(YYYYMMDD, open, high, low, close, volume, trading_value) 목록을 KIS 국내지수 원천 포맷으로 조립한다."""
    return {
        "output1": {
            "futs_prdy_oprc": str(futures_open),
            "futs_prdy_hgpr": str(futures_high),
            "futs_prdy_lwpr": str(futures_low),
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
        "output1": {"ovrs_nmix_prpr": str(rows[-1][4])},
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
) -> dict[str, Any]:
    """(YYYYMMDD, open, high, low, close, volume) 목록을 KIS 원자재 원천 포맷으로 조립한다."""
    return {
        "output1": {"ovrs_prod_prpr": str(rows[-1][4])},
        "output2": [
            {
                "stck_bsop_date": dt,
                "prdy_vrss_sign": "2",
                "ovrs_prod_oprc": str(op),
                "ovrs_prod_hgpr": str(hi),
                "ovrs_prod_lwpr": str(lo),
                "ovrs_prod_prpr": str(cl),
                "ovrs_prod_prdy_clpr": str(op),
                "ovrs_prod_prdy_vrss": str(cl - op),
                "prdy_ctrt": "1.0",
                "acml_vol": str(vol),
                "prdy_vol": str(vol),
            }
            for dt, op, hi, lo, cl, vol in rows
        ],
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


def _make_fred_payload(rows: list[tuple[str, float]]) -> dict[str, Any]:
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


def _build_batch_payloads(
    *,
    include_day4: bool,
    day4_extreme: bool = False,
    incremental_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """5대 도메인·3시장(asia/global/crypto)용 결정론적 원시 API 페이로드 맵을 생성한다.

    모든 가격·금리 수치는 IEEE 754 float32 정확 표현값으로 구성해 손계산 오라클 오차를 배제한다.
    """
    # 거래일: 2026-03-26(목), 2026-03-27(금), [2026-03-28(토)·29(일) 휴장], 2026-03-30(월), 2026-03-31(화, 월말·분기말)
    kospi_rows = [
        ("20260326", 1980.0, 2020.0, 1970.0, 2000.0, 400000.0, 8000000.0),
        ("20260327", 2050.0, 2120.0, 2040.0, 2100.0, 420000.0, 8400000.0),
        ("20260330", 2180.0, 2240.0, 2160.0, 2200.0, 450000.0, 9000000.0),
    ]
    fx_rows = [
        ("20260326", 1310.0, 1325.0, 1305.0, 1320.0, 10000.0),
        ("20260327", 1325.0, 1340.0, 1320.0, 1335.0, 11000.0),
        ("20260330", 1340.0, 1355.0, 1335.0, 1350.0, 12000.0),
    ]
    ktb10_rows = [("20260326", 3.25), ("20260327", 3.50), ("20260330", 3.50)]
    ktb3_rows = [("20260326", 2.75), ("20260327", 3.00), ("20260330", 3.00)]
    equity_rows = [
        ("20260326", 49500.0, 50500.0, 49000.0, 50000.0, 1000000.0, 50000000000.0),
        ("20260327", 50500.0, 51500.0, 50000.0, 51000.0, 1100000.0, 56000000000.0),
        ("20260330", 51500.0, 52500.0, 51000.0, 52000.0, 1200000.0, 62000000000.0),
    ]
    nasdaq_rows = [
        ("20260326", 9950.0, 10100.0, 9900.0, 10000.0, 900000.0),
        ("20260327", 10400.0, 10600.0, 10350.0, 10500.0, 950000.0),
        ("20260330", 10900.0, 11100.0, 10850.0, 11025.0, 980000.0),
    ]
    us10_rows = [("2026-03-26", 4.00), ("2026-03-27", 4.25), ("2026-03-30", 4.50)]
    us2_rows = [("2026-03-26", 3.50), ("2026-03-27", 3.75), ("2026-03-30", 3.75)]
    wti_rows = [
        ("20260326", 63.0, 65.0, 62.5, 64.0, 200000.0),
        ("20260327", 67.0, 69.0, 66.5, 68.0, 210000.0),
        ("20260330", 71.0, 73.0, 70.5, 72.0, 220000.0),
    ]
    btc_rows = [
        ("2026-03-26T09:00:00", 99000.0, 101000.0, 98500.0, 100000.0, 3000.0, 300000000.0),
        ("2026-03-27T09:00:00", 103000.0, 105000.0, 102500.0, 104000.0, 3100.0, 322400000.0),
        ("2026-03-30T09:00:00", 107000.0, 109000.0, 106500.0, 108000.0, 3200.0, 345600000.0),
    ]

    futures_open, futures_high, futures_low = 2250.0, 2260.0, 2240.0
    if include_day4:
        if day4_extreme:
            extreme = 999999.0
            kospi_rows.append(("20260331", extreme, extreme, extreme, extreme, 999999.0, 999999.0))
            fx_rows.append(("20260331", extreme, extreme, extreme, extreme, 999999.0))
            ktb10_rows.append(("20260331", extreme))
            ktb3_rows.append(("20260331", extreme))
            equity_rows.append(("20260331", extreme, extreme, extreme, extreme, 999999.0, 999999.0))
            nasdaq_rows.append(("20260331", extreme, extreme, extreme, extreme, 999999.0))
            us10_rows.append(("2026-03-31", extreme))
            us2_rows.append(("2026-03-31", extreme))
            wti_rows.append(("20260331", extreme, extreme, extreme, extreme, 999999.0))
            btc_rows.append(("2026-03-31T09:00:00", extreme, extreme, extreme, extreme, 999999.0, 999999.0))
        else:
            kospi_day4 = ("20260331", 2400.0, 2460.0, 2360.0, 2420.0, 500000.0, 12000000.0)
            fx_day4 = ("20260331", 1355.0, 1370.0, 1350.0, 1365.0, 13000.0)
            ktb10_day4 = ("20260331", 3.75)
            ktb3_day4 = ("20260331", 3.25)
            equity_day4 = ("20260331", 53000.0, 54500.0, 52500.0, 54000.0, 1400000.0, 75600000000.0)
            nasdaq_day4 = ("20260331", 11200.0, 11600.0, 11100.0, 11500.0, 1050000.0)
            us10_day4 = ("2026-03-31", 4.75)
            us2_day4 = ("2026-03-31", 4.00)
            wti_day4 = ("20260331", 74.0, 77.0, 73.5, 76.0, 250000.0)
            btc_day4 = ("2026-03-31T09:00:00", 110000.0, 113000.0, 109500.0, 112000.0, 3500.0, 392000000.0)
            futures_open, futures_high, futures_low = 2480.5, 2495.5, 2470.5
            if incremental_only:
                # 월별 Upsert 중복 제거 검증용: 직전일(03-30) 중복 + 당일(03-31) 증분만 전송
                kospi_rows = [kospi_rows[-1], kospi_day4]
                fx_rows = [fx_rows[-1], fx_day4]
                ktb10_rows = [ktb10_rows[-1], ktb10_day4]
                ktb3_rows = [ktb3_rows[-1], ktb3_day4]
                equity_rows = [equity_rows[-1], equity_day4]
                nasdaq_rows = [nasdaq_rows[-1], nasdaq_day4]
                us10_rows = [us10_rows[-1], us10_day4]
                us2_rows = [us2_rows[-1], us2_day4]
                wti_rows = [wti_rows[-1], wti_day4]
                btc_rows = [btc_rows[-1], btc_day4]
            else:
                kospi_rows.append(kospi_day4)
                fx_rows.append(fx_day4)
                ktb10_rows.append(ktb10_day4)
                ktb3_rows.append(ktb3_day4)
                equity_rows.append(equity_day4)
                nasdaq_rows.append(nasdaq_day4)
                us10_rows.append(us10_day4)
                us2_rows.append(us2_day4)
                wti_rows.append(wti_day4)
                btc_rows.append(btc_day4)

    return {
        "asia": {
            "kis_kospi_daily": _make_kis_domestic_index_payload(
                kospi_rows,
                futures_open=futures_open,
                futures_high=futures_high,
                futures_low=futures_low,
            ),
            "kis_fx_krw_usd_daily": _make_kis_overseas_index_payload(fx_rows),
            "ecos_ktb_10y_daily": _make_ecos_payload(ktb10_rows),
            "ecos_ktb_3y_daily": _make_ecos_payload(ktb3_rows),
            "kis_equity_samsung_daily": _make_kis_equity_payload(equity_rows),
        },
        "global": {
            "kis_nasdaq_daily": _make_kis_overseas_index_payload(nasdaq_rows),
            "fred_us_treasury_10y_daily": _make_fred_payload(us10_rows),
            "fred_us_treasury_2y_daily": _make_fred_payload(us2_rows),
            "kis_commodity_wti_daily": _make_kis_commodity_payload(wti_rows),
        },
        "crypto": {
            "upbit_krw_btc_daily": _make_upbit_payload(btc_rows),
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


# ==============================================================================
# 흐름 2: 다중 시장 Bronze → 5대 도메인 Silver 순수 원장 → Gold Feature Store 6테이블 Real Wiring
# ==============================================================================
def test_medallion_bronze_to_silver_to_gold_feature_store_real_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 5대 도메인 설정·카탈로그 작업 명세 및 공용 인메모리 Fake S3 연결
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    cfg = _load_five_domain_config()
    s3_settings = _dummy_s3_settings()
    market_specs = _select_five_domain_job_specs(cfg)

    bronze_bucket = cfg.global_config.storage.datasets["bronze"].bucket_name
    silver_bucket = cfg.global_config.storage.datasets["silver"].bucket_name
    gold_bucket = cfg.global_config.storage.datasets["gold"].bucket_name

    # 실행 (Act) — 1) 1차(20260330) 3일 적재  2) 2차(20260331) 중복+신규 월별 Upsert  3) Gold Feature Store 실행
    async def _execute_end_to_end() -> tuple[
        dict[str, dict[str, Any]],
        dict[str, dict[str, Any]],
        dict[str, Any],
    ]:
        await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=_build_batch_payloads(include_day4=False),
            execution_date="20260330",
        )
        b_res, s_res = await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=_build_batch_payloads(include_day4=True, incremental_only=True),
            execution_date="20260331",
        )
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            g_res = await gold.run_batch(execution_date="20260331")
        return b_res, s_res, g_res

    bronze_res, silver_res, gold_res = asyncio.run(_execute_end_to_end())

    # 검증 (Assert) — 1) Bronze·Silver·Gold 전 계층 정상 상태 및 Bronze JSONL.zst + Manifest 생성 확인
    for market in ("asia", "global", "crypto"):
        assert bronze_res[market]["status"] == STATUS_SUCCESS
        assert bronze_res[market]["manifest_key"] in fake_s3.keys_in_bucket(bronze_bucket)
        assert silver_res[market]["status"] == STATUS_SUCCESS
    assert gold_res["status"] == STATUS_SUCCESS
    assert gold_res["evaluated_days"] == 1
    assert gold_res["total_tables"] == 6
    assert gold_res["loaded_tables"] == {
        "macro": 4,
        "market": 3,
        "commodity": 1,
        "crypto": 1,
        "equity": 1,
        "cross_domain": 8,
    }

    bronze_keys = fake_s3.keys_in_bucket(bronze_bucket)
    assert any(k.endswith(".jsonl.zst") for k in bronze_keys)

    # 2) Silver S3 5대 도메인 분리·다중 시장 공존(asia.parquet + global.parquet 무덮어쓰기)·순수 원장 검증
    expected_silver_keys = sorted(
        [
            "silver/macro/year=2026/month=03/asia.parquet",
            "silver/macro/year=2026/month=03/global.parquet",
            "silver/market/year=2026/month=03/asia.parquet",
            "silver/market/year=2026/month=03/global.parquet",
            "silver/commodity/year=2026/month=03/global.parquet",
            "silver/crypto/year=2026/month=03/crypto.parquet",
            "silver/equity/year=2026/month=03/asia.parquet",
        ]
    )
    assert fake_s3.keys_in_bucket(silver_bucket) == expected_silver_keys

    derived_feature_names = set(OHLCV_PANEL_FEATURE_COLS) | set(MACRO_PANEL_FEATURE_COLS)
    for key in expected_silver_keys:
        silver_df = fake_s3.read_parquet(silver_bucket, key)
        assert derived_feature_names.isdisjoint(silver_df.columns)
        assert not silver_df.duplicated(subset=["job_id", "trade_date"]).any()
        assert len(silver_df["trade_date"].unique()) == 4

    market_asia_df = fake_s3.read_parquet(silver_bucket, "silver/market/year=2026/month=03/asia.parquet")
    market_global_df = fake_s3.read_parquet(silver_bucket, "silver/market/year=2026/month=03/global.parquet")
    assert len(market_asia_df) == 8  # 2종목 × 4거래일 (03-30 중복 Upsert 행 폭증 없음)
    assert len(market_global_df) == 4  # 1종목 × 4거래일
    assert set(market_asia_df["job_id"]) == {"kis_kospi_daily", "kis_fx_krw_usd_daily"}
    assert set(market_global_df["job_id"]) == {"kis_nasdaq_daily"}
    assert set(
        market_asia_df.loc[market_asia_df["job_id"] == "kis_kospi_daily", "instrument_type"]
    ) == {"index"}
    assert set(
        market_asia_df.loc[market_asia_df["job_id"] == "kis_fx_krw_usd_daily", "instrument_type"]
    ) == {"fx"}
    assert set(market_global_df["instrument_type"]) == {"index"}
    for non_market_key in (
        "silver/macro/year=2026/month=03/asia.parquet",
        "silver/commodity/year=2026/month=03/global.parquet",
        "silver/crypto/year=2026/month=03/crypto.parquet",
        "silver/equity/year=2026/month=03/asia.parquet",
    ):
        assert "instrument_type" not in fake_s3.read_parquet(silver_bucket, non_market_key).columns

    # 3) Gold Feature Store 6테이블 물리 Parquet 직접 역직렬화 및 22/8/4 컬럼 스키마 계약 검증
    expected_gold_keys = sorted(
        f"gold/feature_store/{table}/year=2026/month=03/data.parquet"
        for table in (*SILVER_DOMAINS, "cross_domain")
    )
    assert fake_s3.keys_in_bucket(gold_bucket) == expected_gold_keys

    gold_tables = {
        table: fake_s3.read_parquet(
            gold_bucket,
            f"gold/feature_store/{table}/year=2026/month=03/data.parquet",
        )
        for table in (*SILVER_DOMAINS, "cross_domain")
    }
    eval_ts = pd.Timestamp("2026-03-31")
    for ohlcv_domain in ("market", "commodity", "crypto", "equity"):
        df = gold_tables[ohlcv_domain]
        assert list(df.columns) == list(OHLCV_PANEL_OUTPUT_COLS)
        assert len(df.columns) == 22
        assert list(df["trade_date"].unique()) == [eval_ts]

    macro_gold = gold_tables["macro"]
    assert list(macro_gold.columns) == list(MACRO_PANEL_OUTPUT_COLS)
    assert len(macro_gold.columns) == 8
    assert list(macro_gold["trade_date"].unique()) == [eval_ts]

    cross_gold = gold_tables["cross_domain"]
    assert list(cross_gold.columns) == list(CROSS_DOMAIN_OUTPUT_COLS)
    assert len(cross_gold.columns) == 4
    assert list(cross_gold["trade_date"].unique()) == [eval_ts]

    # 4) 독립 손계산 오라클 정합성 검증 (log_return_1d, value_change_1d, 스프레드, 시차 수익률, 달력)
    market_by_job = gold_tables["market"].set_index("job_id")
    assert market_by_job.loc["kis_kospi_daily", "log_return_1d"] == pytest.approx(
        math.log(2420.0 / 2200.0)
    )
    assert market_by_job.loc["kis_kospi_daily", "intraday_range_ratio"] == pytest.approx(
        (2460.0 - 2360.0) / 2400.0
    )
    assert market_by_job.loc["kis_kospi_daily", "futures_basis_ratio"] == pytest.approx(
        2480.5 / 2420.0 - 1.0
    )
    assert market_by_job.loc["kis_kospi_daily", "futures_intraday_range_ratio"] == pytest.approx(
        (2495.5 - 2470.5) / 2480.5
    )
    assert market_by_job.loc["kis_fx_krw_usd_daily", "log_return_1d"] == pytest.approx(
        math.log(1365.0 / 1350.0)
    )
    assert market_by_job.loc["kis_nasdaq_daily", "log_return_1d"] == pytest.approx(
        math.log(11500.0 / 11025.0)
    )

    assert gold_tables["commodity"].set_index("job_id").loc[
        "kis_commodity_wti_daily", "log_return_1d"
    ] == pytest.approx(math.log(76.0 / 72.0))
    assert gold_tables["crypto"].set_index("job_id").loc[
        "upbit_krw_btc_daily", "log_return_1d"
    ] == pytest.approx(math.log(112000.0 / 108000.0))
    assert gold_tables["equity"].set_index("job_id").loc[
        "kis_equity_samsung_daily", "log_return_1d"
    ] == pytest.approx(math.log(54000.0 / 52000.0))

    macro_by_job = macro_gold.set_index("job_id")
    assert macro_by_job.loc["ecos_ktb_10y_daily", "value_change_1d"] == pytest.approx(3.75 - 3.50)
    assert macro_by_job.loc["fred_us_treasury_10y_daily", "value_change_1d"] == pytest.approx(
        4.75 - 4.50
    )

    cross_by_id = cross_gold.set_index("feature_id")["value"]
    assert cross_by_id["us_yield_spread_10y_2y"] == pytest.approx(4.75 - 4.00)
    assert cross_by_id["kr_yield_spread_10y_3y"] == pytest.approx(3.75 - 3.25)
    assert cross_by_id["kr_us_10y_spread"] == pytest.approx(3.75 - 4.75)
    # 엄격 과거(t_US = 2026-03-30 < 2026-03-31) NASDAQ 수익률 - 당일(2026-03-31) KOSPI 수익률
    assert cross_by_id["nasdaq_kospi_lag_return_1d"] == pytest.approx(
        math.log(11025.0 / 10500.0) - math.log(2420.0 / 2200.0)
    )
    assert cross_by_id["month_sin"] == pytest.approx(math.sin(2.0 * math.pi * 3 / 12.0))
    assert cross_by_id["month_cos"] == pytest.approx(
        math.cos(2.0 * math.pi * 3 / 12.0), abs=1e-12
    )
    assert cross_by_id["is_month_end"] == pytest.approx(1.0)
    assert cross_by_id["is_quarter_end"] == pytest.approx(1.0)


# ==============================================================================
# 흐름 3: 미래 거래일 누수 차단(Silver + Gold 반사실 동치) 및 휴장일 STATUS_EMPTY·무적재
# ==============================================================================
def test_medallion_blocks_lookahead_bias_and_handles_holiday_empty_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 기준일 2026-03-30, 미래 극단일 2026-03-31(999999.0), 주말 휴장일 2026-03-28 구성
    cfg = _load_five_domain_config()
    s3_settings = _dummy_s3_settings()
    market_specs = _select_five_domain_job_specs(cfg)
    silver_bucket = cfg.global_config.storage.datasets["silver"].bucket_name
    gold_bucket = cfg.global_config.storage.datasets["gold"].bucket_name
    poisoned_payloads = _build_batch_payloads(include_day4=True, day4_extreme=True)

    # 실행 (Act) — 시나리오 A: Bronze에 미래(03-31=999999.0) 혼입 상태에서 03-30 기준 Silver + Gold 실행
    baseline_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, baseline_s3)

    async def _run_baseline() -> dict[str, Any]:
        await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=poisoned_payloads,
            execution_date="20260330",
        )
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            return await gold.run_batch(execution_date="20260330")

    baseline_gold_res = asyncio.run(_run_baseline())
    baseline_silver_keys = baseline_s3.keys_in_bucket(silver_bucket)
    baseline_gold_keys = baseline_s3.keys_in_bucket(gold_bucket)
    baseline_gold_frames = {
        key: baseline_s3.read_parquet(gold_bucket, key) for key in baseline_gold_keys
    }

    # 시나리오 B: 동일 월별 Silver Parquet에 미래(03-31=999999.0) 행이 이미 물리 적재된 상태에서 03-30 Gold 실행
    future_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, future_s3)

    async def _run_counterfactual_and_holiday() -> tuple[dict[str, Any], dict[str, bytes], dict[str, Any]]:
        await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=poisoned_payloads,
            execution_date="20260331",
        )
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            cf_res = await gold.run_batch(execution_date="20260330")
            gold_before_holiday = future_s3.snapshot_bucket(gold_bucket)
            # 휴장일(2026-03-28 토요일): 룩백(03-26, 03-27)은 존재하나 평가일 행 0건
            hol_res = await gold.run_batch(execution_date="20260328")
        return cf_res, gold_before_holiday, hol_res

    counterfactual_res, gold_before_holiday, holiday_res = asyncio.run(
        _run_counterfactual_and_holiday()
    )
    counterfactual_gold_keys = future_s3.keys_in_bucket(gold_bucket)
    gold_after_holiday = future_s3.snapshot_bucket(gold_bucket)

    # 시나리오 C: S3 범위 판독 필터를 거치지 않은 미래 포함 원시 Silver Parquet으로 feature_store_builder 직접 실행
    assert cfg.pipeline is not None
    raw_future_silver_by_domain = {
        domain: pd.concat(
            [
                future_s3.read_parquet(silver_bucket, k)
                for k in future_s3.keys_in_bucket(silver_bucket, prefix=f"silver/{domain}/")
            ],
            ignore_index=True,
        )
        for domain in SILVER_DOMAINS
    }
    direct_builder_tables = build_feature_store_tables(
        domain_frames=raw_future_silver_by_domain,
        eval_start=datetime.date(2026, 3, 30),
        eval_end=datetime.date(2026, 3, 30),
        indicators=cfg.pipeline.indicators,
    )

    # 검증 (Assert) — 1) Silver는 7개 물리 키 생성 및 03-30 실행 시 미래(03-31·999999.0) 행 0건 차단
    expected_silver_keys = sorted(
        [
            "silver/macro/year=2026/month=03/asia.parquet",
            "silver/macro/year=2026/month=03/global.parquet",
            "silver/market/year=2026/month=03/asia.parquet",
            "silver/market/year=2026/month=03/global.parquet",
            "silver/commodity/year=2026/month=03/global.parquet",
            "silver/crypto/year=2026/month=03/crypto.parquet",
            "silver/equity/year=2026/month=03/asia.parquet",
        ]
    )
    expected_gold_keys = sorted(
        f"gold/feature_store/{table}/year=2026/month=03/data.parquet"
        for table in (*SILVER_DOMAINS, "cross_domain")
    )
    assert baseline_gold_res["status"] == STATUS_SUCCESS
    assert baseline_silver_keys == expected_silver_keys
    assert baseline_gold_keys == expected_gold_keys
    assert len(baseline_gold_keys) == 6
    for silver_key in baseline_silver_keys:
        silver_df = baseline_s3.read_parquet(silver_bucket, silver_key)
        assert not silver_df.empty
        assert silver_df["trade_date"].max() <= pd.Timestamp("2026-03-30")
        numeric_cols = silver_df.select_dtypes(include="number").columns
        assert not (silver_df[numeric_cols] == 999999.0).any().any()

    # 2) 반사실 S3 5대 도메인 Silver 전체에 03-31(999999.0) 미래 행 실존 및 Gold 6테이블 비트 동치(누수 0)
    assert counterfactual_res["status"] == STATUS_SUCCESS
    assert set(raw_future_silver_by_domain) == set(SILVER_DOMAINS)
    for domain in SILVER_DOMAINS:
        raw_df = raw_future_silver_by_domain[domain]
        future_rows = raw_df.loc[raw_df["trade_date"] == pd.Timestamp("2026-03-31")]
        assert not future_rows.empty
        price_or_val_col = "value" if domain == "macro" else "close"
        assert (future_rows[price_or_val_col] == 999999.0).all()

    assert counterfactual_gold_keys == expected_gold_keys
    for key in baseline_gold_keys:
        cf_df = future_s3.read_parquet(gold_bucket, key)
        pd.testing.assert_frame_equal(cf_df, baseline_gold_frames[key], check_exact=True)

    # 2-b) feature_store_builder 직접 호출도 6개 테이블 전체 반환 및 기준 Gold 출력과 비트 동치
    assert set(direct_builder_tables) == {*SILVER_DOMAINS, "cross_domain"}
    for table_name, built_df in direct_builder_tables.items():
        baseline_key = f"gold/feature_store/{table_name}/year=2026/month=03/data.parquet"
        pd.testing.assert_frame_equal(built_df, baseline_gold_frames[baseline_key], check_exact=True)

    # 3) 휴장일 실행 시 STATUS_EMPTY 반환 및 기존 Gold S3 바이트 100% 무변경(중복·오염 적재 0)
    assert holiday_res["status"] == STATUS_EMPTY
    assert holiday_res["evaluated_days"] == 0
    assert gold_after_holiday == gold_before_holiday


# ==============================================================================
# 흐름 4: 손상 매니페스트·누락 번들 Silver Fail-Fast 차단 및 Gold 부분 적재 실패 전파
# ==============================================================================
def test_medallion_blocks_corrupt_manifest_and_propagates_gold_partial_load_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 5대 도메인 설정·S3ManifestStore·정상 ecos_daily Bronze 번들 시드 준비
    fake_s3 = _InMemoryFakeS3Client()
    _bind_fake_s3(monkeypatch, fake_s3)
    cfg = _load_five_domain_config()
    s3_settings = _dummy_s3_settings()
    market_specs = _select_five_domain_job_specs(cfg)
    full_payloads = _build_batch_payloads(include_day4=True)

    bronze_ds, bronze_backend = cfg.global_config.storage.resolve_s3_dataset("bronze")
    silver_bucket = cfg.global_config.storage.datasets["silver"].bucket_name
    gold_bucket = cfg.global_config.storage.datasets["gold"].bucket_name

    manifest_store = S3ManifestStore(
        bucket_name=bronze_ds.bucket_name,
        region=bronze_backend.region,
        prefix=bronze_ds.prefix,
        s3_settings=s3_settings,
        io_policy=bronze_backend.io_policy,
    )
    ecos_only_specs = {
        "ecos_ktb_10y_daily": market_specs["asia"]["ecos_ktb_10y_daily"],
        "ecos_ktb_3y_daily": market_specs["asia"]["ecos_ktb_3y_daily"],
    }
    missing_bundle_key = (
        "bronze/api_raw/provider=kis/source=kis_domestic_index/"
        "year=2026/month=03/day=31/kis_domestic_index_20260331.jsonl.zst"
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
        seeded_manifest = manifest_store.load_manifest("bronze_daily_asia", "20260331")
        assert seeded_manifest is not None
        return seeded_manifest.sources["ecos_daily"]

    async def _run_silver_asia() -> dict[str, Any]:
        silver = create_pipeline(
            "silver_daily_asia",
            cfg,
            s3_settings,
            resolved_jobs=market_specs["asia"],
        )
        async with silver:
            return await silver.run_batch(execution_date="20260331")

    # 실행 (Act) — 0) 정상 ecos_daily Bronze 번들(2건) 실제 적재 후 케이스 1·2·3 순차 실행
    ecos_bundle = asyncio.run(_seed_valid_ecos_bronze_bundle())
    bronze_keys_after_seed = fake_s3.keys_in_bucket(bronze_ds.bucket_name)

    # 케이스 1: 실존 ecos_daily 정상 번들(2건) + kis_kospi_daily FAILED가 공존하는 매니페스트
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
    manifest_store.save_manifest(failed_manifest)
    res_failed_manifest = asyncio.run(_run_silver_asia())
    silver_keys_after_failed = fake_s3.keys_in_bucket(silver_bucket)

    # 케이스 2: 실존 ecos_daily 정상 번들(2건) + S3에서 누락된 kis_domestic_index 번들이 공존하는 매니페스트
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
    manifest_store.save_manifest(missing_bundle_manifest)
    res_missing_bundle = asyncio.run(_run_silver_asia())
    silver_keys_after_missing = fake_s3.keys_in_bucket(silver_bucket)

    # 케이스 3: 정상 5대 도메인 Silver 적재 후 Gold crypto 테이블 put_object에만 AccessDenied 주입
    async def _run_gold_with_crypto_access_denied() -> dict[str, Any]:
        await _run_bronze_and_silver_for_all_markets(
            cfg=cfg,
            s3_settings=s3_settings,
            market_specs=market_specs,
            market_payloads=full_payloads,
            execution_date="20260331",
        )

        def _deny_gold_crypto(bucket: str, key: str) -> Exception | None:
            if bucket == gold_bucket and key.startswith("gold/feature_store/crypto/"):
                return ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}},
                    "PutObject",
                )
            return None

        fake_s3.put_error_hook = _deny_gold_crypto
        gold = create_pipeline("gold_daily_feature_store", cfg, s3_settings)
        async with gold:
            return await gold.run_batch(execution_date="20260331")

    res_gold_partial = asyncio.run(_run_gold_with_crypto_access_denied())

    # 검증 (Assert) — 1) 실존 정상 ecos_daily 번들이 있음에도 failed_job_ids·누락 번들 시 Silver 전체 무오염 차단
    assert ecos_bundle.s3_key in bronze_keys_after_seed

    assert res_failed_manifest["status"] == STATUS_FAIL_PROCESS
    assert res_failed_manifest["fail_jobs"] == 1
    assert res_failed_manifest["error_info"]["failed_job_ids"] == ["kis_kospi_daily"]
    assert silver_keys_after_failed == []

    assert res_missing_bundle["status"] == STATUS_FAIL_PROCESS
    assert res_missing_bundle["success_jobs"] == 2
    assert res_missing_bundle["fail_jobs"] == 1
    assert any(
        detail["job_id"] == "kis_kospi_daily" and detail["status"] == STATUS_FAIL_READ
        for detail in res_missing_bundle["details"]
    )
    assert silver_keys_after_missing == []

    # 2) Gold 부분 적재 실패(crypto AccessDenied) 시 STATUS_FAIL_PROCESS 및 details 내 STATUS_FAIL_LOAD 전파
    assert res_gold_partial["status"] == STATUS_FAIL_PROCESS
    assert res_gold_partial["fail"] == 1
    assert res_gold_partial["success"] == 5

    details_by_table = {detail["table_name"]: detail for detail in res_gold_partial["details"]}
    assert details_by_table["crypto"]["status"] == STATUS_FAIL_LOAD
    assert details_by_table["crypto"]["rows"] == 0
    assert "AccessDenied" in str(details_by_table["crypto"]["error"])
    assert [t["table_name"] for t in res_gold_partial["error_info"]["failed_tables"]] == ["crypto"]

    expected_remaining_gold = sorted(
        f"gold/feature_store/{table}/year=2026/month=03/data.parquet"
        for table in ("macro", "market", "commodity", "equity", "cross_domain")
    )
    assert fake_s3.keys_in_bucket(gold_bucket) == expected_remaining_gold
