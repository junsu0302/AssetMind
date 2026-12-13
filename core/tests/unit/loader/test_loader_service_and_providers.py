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

    def __init__(self, *, error_keys: dict[str, str] | None = None) -> None:
        self.objects: dict[str, bytes] = {}
        self._error_keys: dict[str, str] = error_keys or {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> None:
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
    # 준비 (Arrange) — tz-aware 거래일 + 정수형 float 파티션 및 prefix 중복 세그먼트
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
            "trade_date": pd.to_datetime(["2026-05-14T09:00:00Z"]),
            "job_id": ["kospi"],
            "close": [2600.0],
            "year": [2026.0],
            "month": [5.0],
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

    # 검증 (Assert)
    assert uri_non_dict == "s3://aria-dev-silver/silver"
    assert uri_empty_meta == "s3://aria-dev-silver/silver"
    assert uri_dedup_suffix == "s3://aria-dev-silver/silver/market"
    assert loaded_tz is True
    tz_out = pq.read_table(
        io.BytesIO(s3_store.objects["silver/tz_ok/year=2026/month=05/data.parquet"])
    ).to_pandas()
    assert tz_out.loc[0, "trade_date"] == pd.Timestamp("2026-05-14")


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
    assert exc_bad_dto.value is not None
