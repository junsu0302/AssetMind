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
    S3UploadError,
    ZstdCompressionError,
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

    def __init__(
        self,
        *,
        error_keys: dict[str, str] | None = None,
        upload_error: Exception | None = None,
    ) -> None:
        self.objects: dict[str, bytes] = {}
        self.put_keys: list[str] = []
        self._error_keys: dict[str, str] = error_keys or {}
        self._upload_error = upload_error

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> None:
        self.put_keys.append(Key)
        self.objects[Key] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key in self._error_keys:
            raise ClientError(
                {"Error": {"Code": self._error_keys[Key], "Message": "err"}}, "GetObject"
            )
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def upload_fileobj(self, Fileobj: io.BytesIO, Bucket: str, Key: str, **kwargs: Any) -> None:
        if self._upload_error is not None:
            raise self._upload_error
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
                "trade_date": pd.to_datetime(["2026-11-30", "2026-11-28", "2026-12-01"]),
                "job_id": ["kospi", "kospi", "kospi"],
                "close": [2510.0, 2490.0, 2530.0],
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

    # 검증 (Assert) — 11월 역순 행(11-28) 오름차순 정렬 + 중복 제거 keep='last'(2510.0), 12월 신규 적재
    assert loaded is True
    assert resolved_uri == "s3://aria-dev-silver/silver/market_ohlcv/market=asia"
    nov_df = pq.read_table(
        io.BytesIO(s3_store.objects["silver/market_ohlcv/market=asia/year=2026/month=11/data.parquet"])
    ).to_pandas()
    dec_df = pq.read_table(
        io.BytesIO(s3_store.objects["silver/market_ohlcv/market=asia/year=2026/month=12/data.parquet"])
    ).to_pandas()

    assert list(nov_df.columns) == ["trade_date", "job_id", "close"]
    assert list(nov_df["trade_date"]) == list(pd.to_datetime(["2026-11-28", "2026-11-30"]))
    assert list(nov_df["close"]) == pytest.approx([2490.0, 2510.0])
    assert len(dec_df) == 1 and dec_df.loc[0, "close"] == pytest.approx(2530.0)


def test_s3_parquet_loader_preserves_intraday_timestamp_and_normalizes_pure_date_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 1) 일중 datetime64 키 보존  2) trade_date 외 순수 datetime.date 혼재 키 자정 정규화
    s3_store = _InMemoryS3Store()
    existing_pure_date_df = pd.DataFrame(
        {
            "event_dt": pd.Series([datetime.date(2026, 5, 14)], dtype=object),
            "val": [10.0],
        }
    )
    existing_buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(existing_pure_date_df, preserve_index=False), existing_buf)
    s3_store.objects["silver/pure_date_events/year=2026/month=05/data.parquet"] = existing_buf.getvalue()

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
    incoming_pure_date_df = pd.DataFrame(
        {
            "event_dt": pd.Series([datetime.date(2026, 5, 14), datetime.date(2026, 5, 15)], dtype=object),
            "val": [20.0, 30.0],
            "year": [2026, 2026],
            "month": [5, 5],
        }
    )

    # 실행 (Act) — 일중 시각 보존 Upsert 및 비-trade_date 순수 datetime.date Upsert 실행
    intraday_loaded = loader.load(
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
    pure_date_loaded = loader.load(
        TransformedDTO(
            data=incoming_pure_date_df,
            meta={
                "table_path": "pure_date_events",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": ("event_dt",),
                "sort_by": ("event_dt",),
            },
        )
    )

    # 검증 (Assert) — 09:30/10:15 정밀도 보존 및 순수 date 키 자정 정규화·중복 갱신(20.0) 확인
    assert intraday_loaded is True
    assert pure_date_loaded is True
    out_df = pq.read_table(
        io.BytesIO(s3_store.objects["silver/events/year=2026/month=05/data.parquet"])
    ).to_pandas()
    assert len(out_df) == 2
    assert list(out_df["event_ts"]) == list(pd.to_datetime(["2026-05-14 09:30:00", "2026-05-14 10:15:00"]))

    pure_out_df = pq.read_table(
        io.BytesIO(s3_store.objects["silver/pure_date_events/year=2026/month=05/data.parquet"])
    ).to_pandas()
    assert list(pure_out_df["event_dt"]) == list(pd.to_datetime(["2026-05-14", "2026-05-15"]))
    assert list(pure_out_df["val"]) == pytest.approx([20.0, 30.0])


def test_s3_parquet_loader_monthly_upsert_isolates_multiple_filenames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 동일 월별 파티션(silver/market/year=2026/month=05/) 내 복수 파일명 공존 시나리오
    s3_store = _InMemoryS3Store()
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

    asia_initial = attach_date_partitions(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-14"]),
                "job_id": ["kis_kospi_daily"],
                "close": [2600.0],
            }
        ),
        partition_cols=["year", "month"],
    )
    global_initial = attach_date_partitions(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-14"]),
                "job_id": ["kis_nasdaq_daily"],
                "close": [18000.0],
            }
        ),
        partition_cols=["year", "month"],
    )
    asia_update = attach_date_partitions(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-14", "2026-05-15"]),
                "job_id": ["kis_kospi_daily", "kis_kospi_daily"],
                "close": [2615.0, 2630.0],
            }
        ),
        partition_cols=["year", "month"],
    )

    # 실행 (Act) — asia.parquet(앞뒤 공백 포함) · global.parquet 순차 적재 후 asia.parquet 독립 재Upsert
    loaded_asia_1 = loader.load(
        TransformedDTO(
            data=asia_initial,
            meta={
                "table_path": "market",
                "filename": "  asia.parquet  ",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": ("job_id", "trade_date"),
                "sort_by": ("trade_date", "job_id"),
            },
        )
    )
    loaded_global = loader.load(
        TransformedDTO(
            data=global_initial,
            meta={
                "table_path": "market",
                "filename": "global.parquet",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": ("job_id", "trade_date"),
                "sort_by": ("trade_date", "job_id"),
            },
        )
    )
    loaded_asia_2 = loader.load(
        TransformedDTO(
            data=asia_update,
            meta={
                "table_path": "market",
                "filename": "asia.parquet",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": ("job_id", "trade_date"),
                "sort_by": ("trade_date", "job_id"),
            },
        )
    )

    # 검증 (Assert) — 두 파일 공존·상호 무덮어쓰기 및 asia.parquet 독립 중복 제거 갱신 확인
    asia_key = "silver/market/year=2026/month=05/asia.parquet"
    global_key = "silver/market/year=2026/month=05/global.parquet"
    assert (loaded_asia_1, loaded_global, loaded_asia_2) == (True, True, True)
    assert set(s3_store.objects) == {asia_key, global_key}

    asia_df = pq.read_table(io.BytesIO(s3_store.objects[asia_key])).to_pandas()
    global_df = pq.read_table(io.BytesIO(s3_store.objects[global_key])).to_pandas()
    assert list(asia_df["trade_date"]) == list(pd.to_datetime(["2026-05-14", "2026-05-15"]))
    assert list(asia_df["close"]) == pytest.approx([2615.0, 2630.0])
    assert len(global_df) == 1
    assert global_df.loc[0, "job_id"] == "kis_nasdaq_daily"
    assert global_df.loc[0, "close"] == pytest.approx(18000.0)


def test_s3_parquet_loader_rejects_malformed_filenames_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 경로 구분자·상위 탐색·NUL·bare 확장자·비.parquet·공백·비문자열 대표값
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
    sample_df = attach_date_partitions(
        pd.DataFrame({"trade_date": pd.to_datetime(["2026-05-14"]), "job_id": ["k"], "close": [100.0]}),
        partition_cols=["year", "month"],
    )
    bad_filenames: tuple[Any, ...] = (
        "sub/asia.parquet",
        "sub\\asia.parquet",
        "..asia.parquet",
        "asia\x00.parquet",
        ".parquet",
        "asia.csv",
        "   ",
        123,
    )

    # 실행 (Act) — 각 비정상 파일명에 대해 LoaderValidationError 포획
    captured_fields: list[Any] = []
    for bad_name in bad_filenames:
        with pytest.raises(LoaderValidationError) as exc_bad:
            loader.load(
                TransformedDTO(
                    data=sample_df,
                    meta={
                        "table_path": "market",
                        "filename": bad_name,
                        "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                        "upsert_keys": ("job_id", "trade_date"),
                    },
                )
            )
        captured_fields.append(exc_bad.value.details.get("invalid_fields"))

    # 검증 (Assert)
    assert captured_fields == [["meta.filename"]] * len(bad_filenames)
    assert s3_store.objects == {}


def test_s3_parquet_loader_resolves_target_uri_and_normalizes_tz_and_float_partitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — tz-aware 거래일 + 동일 월 혼합 타입 파티션(2026.0/"2026", 5.0/"05") 및 prefix 중복
    s3_store = _InMemoryS3Store()
    loader = S3ParquetLoader(
        bucket_name="aria-dev-silver",
        region="ap-northeast-2",
        prefix="silver",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["year", "month"],
    )
    dedup_loader = S3ParquetLoader(
        bucket_name="aria-dev-silver",
        region="ap-northeast-2",
        prefix="silver/market",
        s3_settings=_dummy_s3_settings(),
        partition_cols=[],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_parquet_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: s3_store,
    )
    tz_and_float_partition_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-14T09:00:00Z", "2026-05-15T09:00:00Z"]),
            "job_id": ["kospi", "kospi"],
            "close": [2600.0, 2620.0],
            "year": pd.Series([2026.0, "2026"], dtype=object),
            "month": pd.Series([5.0, "05"], dtype=object),
        }
    )

    # 실행 (Act)
    uri_non_dict = loader.resolve_target_uri(TransformedDTO(data=tz_and_float_partition_df, meta=None))  # type: ignore[arg-type]
    uri_empty_meta = loader.resolve_target_uri(TransformedDTO(data=tz_and_float_partition_df, meta={}))
    uri_dedup_suffix = dedup_loader.resolve_target_uri(
        TransformedDTO(data=tz_and_float_partition_df, meta={"table_path": "market"})
    )
    loaded_tz = loader.load(
        TransformedDTO(
            data=tz_and_float_partition_df,
            meta={
                "table_path": "tz_ok",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": ("job_id", "trade_date"),
                "sort_by": ("trade_date", "job_id"),
            },
        )
    )

    # 검증 (Assert) — 혼합 타입(float/str) 동일 월 2행이 단일 PUT(1회)으로 병합 보존됨
    expected_key = "silver/tz_ok/year=2026/month=05/data.parquet"
    assert uri_non_dict == "s3://aria-dev-silver/silver"
    assert uri_empty_meta == "s3://aria-dev-silver/silver"
    assert uri_dedup_suffix == "s3://aria-dev-silver/silver/market"
    assert loaded_tz is True
    assert s3_store.put_keys == [expected_key]
    tz_out = pq.read_table(io.BytesIO(s3_store.objects[expected_key])).to_pandas()
    assert list(tz_out["trade_date"]) == list(pd.to_datetime(["2026-05-14", "2026-05-15"]))
    assert list(tz_out["close"]) == pytest.approx([2600.0, 2620.0])


def test_s3_parquet_loader_delegates_kst_mixed_tz_intraday_and_blocks_corrupt_date_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 기존 naive KST 일중 키 + 혼합 TZ 신규 행(KST 자정 전환·중복 갱신) 및 손상 일중 날짜
    s3_store = _InMemoryS3Store()
    existing_events = pd.DataFrame(
        {
            "event_ts": pd.to_datetime(["2026-05-14 10:00:00"]),
            "val": [1.0],
        }
    )
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(existing_events, preserve_index=False), buf)
    s3_store.objects["silver/mixed_events/year=2026/month=05/data.parquet"] = buf.getvalue()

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

    mixed_intraday_df = pd.DataFrame(
        {
            "event_ts": pd.Series(
                ["2026-05-14T10:00:00+09:00", "2026-05-14T15:30:00Z"],
                dtype=object,
            ),
            "val": [2.0, 3.0],
            "year": [2026, 2026],
            "month": [5, 5],
        }
    )
    utc_rollover_trade_df = pd.DataFrame(
        {
            "trade_date": pd.Series(
                ["2026-05-14 09:00:00", "2026-05-14T15:30:00Z"],
                dtype=object,
            ),
            "job_id": ["kospi", "kospi"],
            "close": [2600.0, 2610.0],
            "year": [2026, 2026],
            "month": [5, 5],
        }
    )
    corrupt_intraday_df = pd.DataFrame(
        {
            "event_ts": pd.Series([pd.Timestamp("2026-05-14 09:30:00"), "corrupt-ts"], dtype=object),
            "val": [1.0, 2.0],
            "year": [2026, 2026],
            "month": [5, 5],
        }
    )

    # 실행 (Act)
    loaded_events = loader.load(
        TransformedDTO(
            data=mixed_intraday_df,
            meta={
                "table_path": "mixed_events",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": ("event_ts",),
                "sort_by": ("event_ts",),
            },
        )
    )
    loaded_trade = loader.load(
        TransformedDTO(
            data=utc_rollover_trade_df,
            meta={
                "table_path": "kst_rollover",
                "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                "upsert_keys": ("job_id", "trade_date"),
                "sort_by": ("trade_date", "job_id"),
            },
        )
    )
    with pytest.raises(LoaderValidationError) as exc_corrupt_ts:
        loader.load(
            TransformedDTO(
                data=corrupt_intraday_df,
                meta={
                    "table_path": "corrupt_events",
                    "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                    "upsert_keys": ("event_ts",),
                    "sort_by": ("event_ts",),
                },
            )
        )

    # 검증 (Assert) — +09:00과 naive KST 중복 병합(2.0) · UTC 15:30Z → KST 익일 00:30 보존 · 손상 셀 차단
    assert loaded_events is True and loaded_trade is True
    events_out = pq.read_table(
        io.BytesIO(s3_store.objects["silver/mixed_events/year=2026/month=05/data.parquet"])
    ).to_pandas()
    trade_out = pq.read_table(
        io.BytesIO(s3_store.objects["silver/kst_rollover/year=2026/month=05/data.parquet"])
    ).to_pandas()

    assert list(events_out["event_ts"]) == list(
        pd.to_datetime(["2026-05-14 10:00:00", "2026-05-15 00:30:00"])
    )
    assert list(events_out["val"]) == pytest.approx([2.0, 3.0])
    assert list(trade_out["trade_date"]) == list(pd.to_datetime(["2026-05-14", "2026-05-15"]))
    assert exc_corrupt_ts.value.details.get("invalid_fields") == ["event_ts"]


def test_s3_parquet_loader_validates_partitions_upsert_metadata_dates_and_wraps_s3_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 스키마 드리프트 파일 · AccessDenied 키 · 검증 위반 케이스(기대 invalid_fields 포함)
    bad_existing_buf = io.BytesIO()
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"other_col": [1.0]}), preserve_index=False),
        bad_existing_buf,
    )
    s3_store = _InMemoryS3Store(
        error_keys={"silver/denied/year=2026/month=05/data.parquet": "AccessDenied"}
    )
    s3_store.objects["silver/schema_drift/year=2026/month=05/data.parquet"] = bad_existing_buf.getvalue()

    loader = S3ParquetLoader(
        bucket_name="aria-dev-silver",
        region="ap-northeast-2",
        prefix="silver",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["year", "month"],
    )
    unpartitioned_loader = S3ParquetLoader(
        bucket_name="aria-dev-silver",
        region="ap-northeast-2",
        prefix="silver/market",
        s3_settings=_dummy_s3_settings(),
        partition_cols=[],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_parquet_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: s3_store,
    )

    valid_ym_df = pd.DataFrame(
        {"trade_date": [pd.Timestamp("2026-05-14")], "job_id": ["k"], "year": [2026], "month": [5]}
    )
    validation_cases: tuple[tuple[S3ParquetLoader, TransformedDTO, list[str]], ...] = (
        (loader, TransformedDTO(data={"not": "df"}, meta={}), ["data"]),
        (loader, TransformedDTO(data=pd.DataFrame(), meta={}), ["data"]),
        (loader, TransformedDTO(data=pd.DataFrame({"close": [1.0]}), meta={}), ["year", "month"]),
        (loader, TransformedDTO(data=pd.DataFrame({"year": [2026], "month": [None]}), meta={}), ["month"]),
        (
            unpartitioned_loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["year", "month"],
        ),
        (
            unpartitioned_loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [None]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        (
            loader,
            TransformedDTO(data=valid_ym_df, meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": ("missing_pk",)}),
            ["missing_pk"],
        ),
        (
            loader,
            TransformedDTO(data=valid_ym_df, meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": "  "}),
            ["meta.upsert_keys"],
        ),
        (
            loader,
            TransformedDTO(data=valid_ym_df, meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": 123}),
            ["meta.upsert_keys"],
        ),
        (
            loader,
            TransformedDTO(data=valid_ym_df, meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": []}),
            ["meta.upsert_keys"],
        ),
        (
            loader,
            TransformedDTO(data=valid_ym_df, meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": [" "]}),
            ["meta.upsert_keys"],
        ),
        (
            loader,
            TransformedDTO(
                data=valid_ym_df,
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": ("trade_date",), "sort_by": ("missing_col",)},
            ),
            ["missing_col"],
        ),
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": ["2026"], "month": ["²"]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [np.float32(np.inf)]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [True]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [5.5]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [object()]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        # 정수 범위 경계 초과·미만(month=0, month=13)
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [0]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": [2026], "month": [13]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["month"],
        ),
        (
            loader,
            TransformedDTO(
                data=pd.DataFrame({"trade_date": ["not-a-date"], "year": [2026], "month": [5]}),
                meta={"write_mode": WRITE_MODE_UPSERT_MONTHLY},
            ),
            ["trade_date"],
        ),
        (
            loader,
            TransformedDTO(
                data=valid_ym_df,
                meta={"table_path": "schema_drift", "write_mode": WRITE_MODE_UPSERT_MONTHLY, "upsert_keys": ("job_id", "trade_date")},
            ),
            ["job_id", "trade_date"],
        ),
    )

    # 실행 (Act) — 초기화 prefix 오류, 21개 DTO 검증 오류, S3 AccessDenied 오류 포획
    with pytest.raises(ConfigurationError) as exc_prefix:
        S3ParquetLoader(bucket_name="b", region="ap-northeast-2", prefix="///", s3_settings=_dummy_s3_settings())

    observed_fields: list[Any] = []
    for bad_loader, bad_dto, _ in validation_cases:
        with pytest.raises(LoaderValidationError) as exc_val:
            bad_loader.load(bad_dto)
        observed_fields.append(exc_val.value.details.get("invalid_fields"))

    with pytest.raises(LoaderError) as exc_s3:
        loader.load(
            TransformedDTO(
                data=valid_ym_df,
                meta={"table_path": "denied", "write_mode": WRITE_MODE_UPSERT_MONTHLY},
            )
        )

    # 검증 (Assert)
    assert exc_prefix.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert observed_fields == [expected for _, _, expected in validation_cases]
    assert exc_s3.value.should_retry is True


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

    bad_metas = (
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
    )

    # 실행 (Act) — 공개 load() 실행, Zstd 해제 역직렬화 및 비정상 메타 Fail-Fast 포획
    loaded = loader.load(range_dto)
    target_uri = loader.resolve_target_uri(range_dto)
    expected_key = (
        "bronze/api_raw/provider=upbit/source=upbit_daily/"
        "year=2026/month=12/day=04/upbit_daily_20261101_20261204.jsonl.zst"
    )
    decompressed = zstd.ZstdDecompressor().decompress(s3_store.objects[expected_key]).decode("utf-8")
    parsed_lines = [json.loads(line) for line in decompressed.splitlines() if line.strip()]
    rejected_metas = 0
    for bad_meta in bad_metas:
        with pytest.raises(LoaderValidationError):
            loader.resolve_target_uri(ExtractedDTO(data=[{"ok": True}], meta=bad_meta))
        rejected_metas += 1

    # 검증 (Assert)
    assert loaded is True
    assert target_uri == f"s3://aria-dev-bronze/{expected_key}"
    assert parsed_lines == bundle_records
    assert rejected_metas == len(bad_metas)


def test_s3_zstd_loader_isolates_schedule_group_keys_preserves_compat_and_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 동일 source_id·일자 내 asia vs global 격리, 미지정 하위 호환, 비정상 schedule_group·DTO·업로드 오류
    s3_store = _InMemoryS3Store()
    loader = S3ZstdLoader(
        bucket_name="aria-dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["provider", "source", "year", "month", "day"],
    )
    legacy_loader = S3ZstdLoader(
        bucket_name="aria-dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["provider", "job", "year", "month", "day"],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_zstd_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: s3_store,
    )

    asia_dto = ExtractedDTO(
        data=[{"job_id": "kis_hsi_daily", "payload": {"market": "asia"}}],
        meta={
            "source": "KIS",
            "source_id": "kis_overseas_index",
            "schedule_group": "  ASIA  ",
            "partition_date": "20260514",
            "bundle_format": "jsonl",
        },
    )
    global_dto = ExtractedDTO(
        data=[{"job_id": "kis_sp500_daily", "payload": {"market": "global"}}],
        meta={
            "source": "KIS",
            "source_id": "kis_overseas_index",
            "schedule_group": "global",
            "partition_date": "20260514",
            "bundle_format": "jsonl",
        },
    )
    compat_dto = ExtractedDTO(
        data=[{"job_id": "kis_legacy_daily", "payload": {"market": "compat"}}],
        meta={
            "source": "KIS",
            "source_id": "kis_overseas_index",
            "partition_date": "20260514",
            "bundle_format": "jsonl",
        },
    )
    bad_schedule_groups: tuple[Any, ...] = (
        "   ",
        123,
        "asia/global",
        "asia\\global",
        "..asia",
        "asia\x00",
    )

    # 실행 (Act) — asia/global/하위호환/레거시(.json.zst, bytes/str/dict) 적재 + 검증·압축·업로드 오류 포획
    loaded_results = (
        loader.load(asia_dto),
        loader.load(global_dto),
        loader.load(compat_dto),
        legacy_loader.load(
            ExtractedDTO(
                data={"rt_cd": "0"},
                meta={"source": "KIS", "job_id": "kis_kospi_daily", "partition_date": "20260514"},
            )
        ),
        legacy_loader.load(
            ExtractedDTO(
                data=b'{"raw":true}',
                meta={"source": "KIS", "job_id": "kis_bytes_daily", "partition_date": "20260514"},
            )
        ),
        legacy_loader.load(
            ExtractedDTO(
                data='{"text":true}',
                meta={"source": "KIS", "job_id": "kis_str_daily", "partition_date": "20260514"},
            )
        ),
    )

    bad_group_fields: list[Any] = []
    for bad_group in bad_schedule_groups:
        with pytest.raises(LoaderValidationError) as exc_group:
            loader.resolve_target_uri(
                ExtractedDTO(
                    data=[{"ok": True}],
                    meta={
                        "source": "KIS",
                        "source_id": "kis_overseas_index",
                        "schedule_group": bad_group,
                        "partition_date": "20260514",
                    },
                )
            )
        bad_group_fields.append(exc_group.value.details.get("invalid_fields"))

    with pytest.raises(ConfigurationError):
        S3ZstdLoader(bucket_name="b", region="ap-northeast-2", prefix="///", s3_settings=_dummy_s3_settings())

    bad_dtos: tuple[Any, ...] = (
        TransformedDTO(data=pd.DataFrame({"a": [1]}), meta={}),
        ExtractedDTO(data=None, meta={"source": "KIS", "source_id": "s", "partition_date": "20260514"}),
        ExtractedDTO(data=[{}], meta="not-dict"),  # type: ignore[arg-type]
        ExtractedDTO(data=[{}], meta={"source": "   ", "source_id": "s", "partition_date": "20260514"}),
        ExtractedDTO(data=[{}], meta={"source": "KIS", "source_id": "   ", "partition_date": "20260514"}),
        ExtractedDTO(data=[{}], meta={"source": "bad/src", "source_id": "s", "partition_date": "20260514"}),
        ExtractedDTO(data=[{}], meta={"source": "KIS", "source_id": 123, "job_id": 456, "partition_date": "20260514"}),
        ExtractedDTO(data=[{}], meta={"source": "KIS", "partition_date": "20260514"}),
        ExtractedDTO(data=[{}], meta={"source": "KIS", "job_id": "bad/job", "partition_date": "20260514"}),
    )
    exec_date_fallback_uri = loader.resolve_target_uri(
        ExtractedDTO(
            data=[{"job_id": "kis_exec_fallback", "payload": {}}],
            meta={
                "source": "KIS",
                "source_id": "kis_overseas_index",
                "execution_date": "20260514",
                "bundle_format": "jsonl",
            },
        )
    )
    dto_error_count = 0
    for bad_dto in bad_dtos:
        with pytest.raises(LoaderValidationError):
            loader.resolve_target_uri(bad_dto)
        dto_error_count += 1

    with pytest.raises(ZstdCompressionError):
        legacy_loader.load(
            ExtractedDTO(
                data={object()},
                meta={"source": "KIS", "job_id": "kis_bad_json", "partition_date": "20260514"},
            )
        )

    client_err_loader = S3ZstdLoader(
        bucket_name="aria-dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["provider", "source", "year", "month", "day"],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_zstd_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: _InMemoryS3Store(
            upload_error=ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "PutObject")
        ),
    )
    with pytest.raises(S3UploadError, match="AccessDenied"):
        client_err_loader.load(asia_dto)

    native_err_loader = S3ZstdLoader(
        bucket_name="aria-dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=_dummy_s3_settings(),
        partition_cols=["provider", "source", "year", "month", "day"],
    )
    monkeypatch.setattr(
        "src.loader.providers.s3_zstd_loader.create_boto3_s3_client",
        lambda *_args, **_kwargs: _InMemoryS3Store(upload_error=RuntimeError("socket reset")),
    )
    with pytest.raises(S3UploadError, match="네이티브 오류"):
        native_err_loader.load(asia_dto)

    # 검증 (Assert) — asia/global 물리 격리 · 하위 호환 · 레거시/bytes/str 원문 보존 · 전체 오류 차단 확인
    base_dir = "bronze/api_raw/provider=kis/source=kis_overseas_index/year=2026/month=05/day=14"
    asia_key = f"{base_dir}/kis_overseas_index_asia_20260514.jsonl.zst"
    global_key = f"{base_dir}/kis_overseas_index_global_20260514.jsonl.zst"
    compat_key = f"{base_dir}/kis_overseas_index_20260514.jsonl.zst"
    legacy_key = (
        "bronze/api_raw/provider=kis/job=kis_kospi_daily/year=2026/month=05/day=14/"
        "kis_kospi_daily_20260514.json.zst"
    )
    bytes_key = (
        "bronze/api_raw/provider=kis/job=kis_bytes_daily/year=2026/month=05/day=14/"
        "kis_bytes_daily_20260514.json.zst"
    )
    str_key = (
        "bronze/api_raw/provider=kis/job=kis_str_daily/year=2026/month=05/day=14/"
        "kis_str_daily_20260514.json.zst"
    )
    decompressor = zstd.ZstdDecompressor()
    assert loaded_results == (True,) * 6
    assert asia_key in s3_store.objects
    assert global_key in s3_store.objects
    assert compat_key in s3_store.objects
    assert legacy_key in s3_store.objects
    assert json.loads(decompressor.decompress(s3_store.objects[asia_key]))["payload"] == {
        "market": "asia"
    }
    assert json.loads(decompressor.decompress(s3_store.objects[global_key]))["payload"] == {
        "market": "global"
    }
    assert decompressor.decompress(s3_store.objects[bytes_key]) == b'{"raw":true}'
    assert decompressor.decompress(s3_store.objects[str_key]) == b'{"text":true}'
    assert exec_date_fallback_uri == f"s3://aria-dev-bronze/{compat_key}"
    assert bad_group_fields == [["meta.schedule_group"]] * len(bad_schedule_groups)
    assert dto_error_count == len(bad_dtos)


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
    with pytest.raises(ConfigurationError) as exc_fmt:
        LoaderService(storage_config=bad_storage, target_dataset="raw_csv", s3_settings=_dummy_s3_settings())
    with pytest.raises(LoaderError) as exc_bad_dto:
        bronze_svc.execute_load("not-a-dto")  # type: ignore[arg-type]

    # 검증 (Assert)
    assert resolved_key == (
        "bronze/api_raw/provider=kis/source=kis_fx/year=2026/month=05/day=14/kis_fx_20260514.jsonl.zst"
    )
    assert exc_fmt.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert "잘못된 DTO 타입" in str(exc_bad_dto.value)
    assert exc_bad_dto.value.should_retry is False
