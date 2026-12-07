"""src.loader(S3ParquetLoader 월별 Atomic PUT Upsert · S3ZstdLoader JSONL 번들 · LoaderService) 단위 테스트."""

import datetime
import io
import json
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard as zstd
from botocore.exceptions import ClientError

from src.common.dtos import ExtractedDTO, TransformedDTO
from src.config.schemas.global_config import (
    DatasetStorageConfig,
    S3BackendConfig,
    StorageConfig,
)
from src.config.secrets import S3Settings
from src.exceptions import (
    ConfigErrorCode,
    ConfigurationError,
    LoaderError,
    LoaderValidationError,
)
from src.loader.loader_service import LoaderService
from src.loader.providers.s3_parquet_loader import (
    WRITE_MODE_UPSERT_MONTHLY,
    S3ParquetLoader,
)
from src.loader.providers.s3_zstd_loader import S3ZstdLoader
from src.pipeline.abstract_pipeline import attach_date_partitions


def _dummy_s3_settings() -> S3Settings:
    return S3Settings(
        AWS_ACCESS_KEY_ID="ak",
        AWS_SECRET_ACCESS_KEY="sk",
        S3_ENDPOINT_URL="http://localhost:4566",
    )


class _InMemoryS3Store:
    """월별 Atomic PUT Upsert 및 Zstd JSONL 업로드를 네트워크 없이 검증하는 인메모리 S3 더블."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> None:
        self.objects[Key] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def upload_fileobj(self, Fileobj: io.BytesIO, Bucket: str, Key: str, **kwargs: Any) -> None:
        self.objects[Key] = Fileobj.read()


# ==============================================================================
# 1. S3ParquetLoader 월별 Atomic PUT Upsert · 스키마·파티션·날짜 정합성
# ==============================================================================
def test_s3_parquet_loader_monthly_upsert_merges_deduplicates_and_aligns_date_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 기존 월별 data.parquet(datetime.date 키) + 신규 2개월치(pd.Timestamp 키) 병합
    s3_store = _InMemoryS3Store()
    existing_df = pd.DataFrame(
        {
            "trade_date": [datetime.date(2026, 11, 30)],
            "job_id": ["kospi"],
            "close": [2500.0],
        }
    )
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(existing_df, preserve_index=False), buf)
    s3_store.objects["silver/market_ohlcv/market=asia/year=2026/month=11/data.parquet"] = buf.getvalue()

    loader = S3ParquetLoader(
        bucket_name="aria-dev-silver",
        region="ap-northeast-2",
        prefix="silver",
        compression="snappy",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["year", "month"],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_parquet_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: s3_store,
    )

    incoming = attach_date_partitions(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-11-30", "2026-12-01"]),
                "job_id": ["kospi", "kospi"],
                "close": [2510.0, 2530.0],
            }
        ),
        partition_cols=["year", "month"],
    )
    dto = TransformedDTO(
        data=incoming,
        meta={
            "table_path": "market_ohlcv/market=asia",
            "write_mode": WRITE_MODE_UPSERT_MONTHLY,
            "upsert_keys": ("job_id", "trade_date"),
            "sort_by": ("trade_date", "job_id"),
        },
    )

    # 실행 (Act) — 공개 load() + resolve_target_uri() 호출
    loaded = loader.load(dto)
    resolved_uri = loader.resolve_target_uri(dto)

    # 검증 (Assert) — 11월 중복 제거 keep='last'(2510.0), 12월 신규 적재, year/month 본문 제외
    assert loaded is True
    assert resolved_uri == "s3://aria-dev-silver/silver/market_ohlcv/market=asia"
    nov_df = pq.read_table(
        io.BytesIO(s3_store.objects["silver/market_ohlcv/market=asia/year=2026/month=11/data.parquet"])
    ).to_pandas()
    dec_df = pq.read_table(
        io.BytesIO(s3_store.objects["silver/market_ohlcv/market=asia/year=2026/month=12/data.parquet"])
    ).to_pandas()

    assert list(nov_df.columns) == ["trade_date", "job_id", "close"]
    assert len(nov_df) == 1 and nov_df.loc[0, "close"] == pytest.approx(2510.0)
    assert len(dec_df) == 1 and dec_df.loc[0, "close"] == pytest.approx(2530.0)


def test_s3_parquet_loader_preserves_intraday_timestamp_and_rejects_invalid_keys_or_partitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 일반 일중 datetime64 키(trade_date 외) 및 무효 파티션/키 입력
    s3_store = _InMemoryS3Store()
    loader = S3ParquetLoader(
        bucket_name="aria-dev-silver",
        region="ap-northeast-2",
        prefix="silver",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["year", "month"],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_parquet_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: s3_store,
    )

    intraday_df = pd.DataFrame(
        {
            "event_ts": pd.to_datetime(["2026-05-14 09:30:00", "2026-05-14 10:15:00"]),
            "val": [1.0, 2.0],
            "year": [2026, 2026],
            "month": [5, 5],
        }
    )

    # 실행 (Act) — 일중 시각 보존 Upsert 및 결함 입력 차단
    assert loader.load(
        TransformedDTO(
            data=intraday_df,
            meta={
                "table_path": "events",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": "event_ts",  # 단일 str 문자 분해 금지 검증
                "sort_by": ("event_ts",),
            },
        )
    )

    # 검증 (Assert) — 09:30 / 10:15 두 행이 자정 절삭으로 합쳐지지 않고 모두 보존됨
    out_df = pq.read_table(
        io.BytesIO(s3_store.objects["silver/events/year=2026/month=05/data.parquet"])
    ).to_pandas()
    assert len(out_df) == 2
    assert list(out_df["event_ts"]) == list(pd.to_datetime(["2026-05-14 09:30:00", "2026-05-14 10:15:00"]))

    # Fail-Fast 검증: 잘못된 prefix, 비-DF, 빈 DF, 누락 upsert_keys, 비-ASCII/inf month
    with pytest.raises(ConfigurationError) as exc_prefix:
        S3ParquetLoader(bucket_name="b", region="ap-northeast-2", prefix="///", s3_settings=_dummy_s3_settings())
    assert exc_prefix.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION

    for bad_dto in (
        TransformedDTO(data={"not": "df"}, meta={}),
        TransformedDTO(data=pd.DataFrame(), meta={}),
        TransformedDTO(
            data=intraday_df,
            meta={"table_path": "events", "write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": ("missing_pk",)},
        ),
        TransformedDTO(
            data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": ["2026"], "month": ["²"]}),
            meta={"table_path": "events", "write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": ("trade_date",)},
        ),
        TransformedDTO(
            data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [np.float32(np.inf)]}),
            meta={"table_path": "events", "write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": ("trade_date",)},
        ),
    ):
        with pytest.raises(LoaderValidationError):
            loader.load(bad_dto)


# ==============================================================================
# 2. S3ZstdLoader JSONL 번들 · 구간 백필 접미사 · 슬래시/날짜 검증
# ==============================================================================
def test_s3_zstd_loader_bundles_jsonl_handles_range_suffix_and_rejects_invalid_meta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 현행 Bronze source 파티션 + JSONL 번들 로더
    s3_store = _InMemoryS3Store()
    loader = S3ZstdLoader(
        bucket_name="aria-dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["provider", "source", "year", "month", "day"],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_zstd_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: s3_store,
    )

    bundle_records = [
        {"job_id": "upbit_krw_btc_daily", "payload": [{"trade_price": 100}]},
        {"job_id": "upbit_krw_eth_daily", "payload": [{"trade_price": 50}]},
    ]
    range_dto = ExtractedDTO(
        data=bundle_records,
        meta={
            "source": "UPBIT",
            "source_id": "upbit_daily",
            "job_id": "upbit_daily",
            "partition_date": "20261204",
            "start_date": "20261101",
            "end_date": "20261204",
            "bundle_format": "jsonl",
        },
    )

    # 실행 (Act) — 공개 load() 실행 및 Zstd 해제 역직렬화
    loaded = loader.load(range_dto)
    target_uri = loader.resolve_target_uri(range_dto)
    expected_key = (
        "bronze/api_raw/provider=upbit/source=upbit_daily/"
        "year=2026/month=12/day=04/upbit_daily_20261101_20261204.jsonl.zst"
    )
    decompressed = zstd.ZstdDecompressor().decompress(s3_store.objects[expected_key]).decode("utf-8")
    parsed_lines = [json.loads(line) for line in decompressed.splitlines() if line.strip()]

    # 검증 (Assert)
    assert loaded is True
    assert target_uri == f"s3://aria-dev-bronze/{expected_key}"
    assert parsed_lines == bundle_records

    # Fail-Fast 검증: 잘못된 날짜, 반쪽 구간, 역전 구간, 슬래시 오염
    for bad_meta in (
        {"source": "KIS", "source_id": "kis_fx", "partition_date": "2026-05-14"},
        {"source": "KIS", "source_id": "kis_fx", "partition_date": "20260514", "start_date": "20260501"},
        {
            "source": "KIS",
            "source_id": "kis_fx",
            "partition_date": "20260514",
            "start_date": "20260520",
            "end_date": "20260514",
        },
        {"source": "KIS", "source_id": "bad/source", "partition_date": "20260514"},
    ):
        with pytest.raises(LoaderValidationError):
            loader.resolve_target_uri(ExtractedDTO(data=[{"ok": True}], meta=bad_meta))


# ==============================================================================
# 3. LoaderService 포맷 검증 · resolve_target_key · table_path 우선순위
# ==============================================================================
def test_loader_service_validates_format_resolves_target_key_and_rejects_bad_dto() -> None:
    # 준비 (Arrange) — 미지원 format Fail-Fast 및 정상 Bronze/Gold 스토리지 설정
    bad_storage = StorageConfig(
        backends={"s3": S3BackendConfig(region="ap-northeast-2")},
        datasets={
            "raw_csv": DatasetStorageConfig(
                backend="s3",
                bucket_name="test-bucket",
                prefix="raw",
                format="csv",
                compression="none",
            )
        },
    )
    bronze_storage = StorageConfig(
        backends={"s3": S3BackendConfig(region="ap-northeast-2")},
        datasets={
            "bronze": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-bronze",
                prefix="bronze/api_raw",
                format="json",
                compression="zstd",
                partition_cols=["provider", "source", "year", "month", "day"],
            )
        },
    )
    bronze_svc = LoaderService(
        storage_config=bronze_storage,
        target_dataset="bronze",
        s3_settings=_dummy_s3_settings(),
    )
    sample_dto = ExtractedDTO(
        data=[{"job_id": "k1", "payload": {}}],
        meta={
            "source": "KIS",
            "source_id": "kis_fx",
            "partition_date": "20260514",
            "bundle_format": "jsonl",
        },
    )

    # 실행 (Act)
    resolved_key = bronze_svc.resolve_target_key(sample_dto)

    # 검증 (Assert)
    assert resolved_key == (
        "bronze/api_raw/provider=kis/source=kis_fx/year=2026/month=05/day=14/kis_fx_20260514.jsonl.zst"
    )
    with pytest.raises(ConfigurationError) as exc_fmt:
        LoaderService(storage_config=bad_storage, target_dataset="raw_csv", s3_settings=_dummy_s3_settings())
    assert exc_fmt.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    with pytest.raises(LoaderError):
        bronze_svc.execute_load("not-a-dto")  # type: ignore[arg-type]
