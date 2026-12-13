"""src.reader(AbstractReader · AbstractS3Reader · S3ZstdStreamingReader · S3ParquetStreamingReader · ReaderService) 단위 테스트."""

import datetime
import io
import json
from collections.abc import Iterator
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard as zstd
from botocore.exceptions import ClientError

from src.common.dtos import ExtractedDTO
from src.config.schemas.global_config import (
    DatasetStorageConfig,
    S3BackendConfig,
    StorageConfig,
)
from src.config.secrets import S3Settings
from src.exceptions import (
    ConfigurationError,
    DataReadStreamError,
    ReaderInitializationError,
    ReaderServiceError,
)
from src.loader.providers.s3_zstd_loader import S3ZstdLoader
from src.reader.providers.abstract_reader import AbstractReader
from src.reader.providers.s3_parquet_reader import S3ParquetStreamingReader
from src.reader.providers.s3_zstd_reader import S3ZstdStreamingReader
from src.reader.reader_service import ReaderService


def _dummy_s3_settings() -> S3Settings:
    return S3Settings(
        AWS_ACCESS_KEY_ID="ak",
        AWS_SECRET_ACCESS_KEY="sk",
        S3_ENDPOINT_URL="http://localhost:4566",
    )


class _InMemoryS3ReadClient:
    """S3 리더의 단일 키·목록 조회·NoSuchKey를 네트워크 없이 검증하는 경량 인메모리 S3 더블."""

    def __init__(self, objects: dict[str, bytes], *, error_keys: dict[str, str] | None = None) -> None:
        self._objects = objects
        self._error_keys = error_keys or {}
        self.requested_prefixes: list[str] = []

    def get_paginator(self, op_name: str) -> Any:
        store = self._objects
        recorded = self.requested_prefixes

        class _Paginator:
            def paginate(self, *, Bucket: str, Prefix: str) -> list[dict[str, Any]]:
                recorded.append(Prefix)
                keys = sorted(k for k in store if k.startswith(Prefix))
                return [{"Contents": [{"Key": k} for k in keys]}] if keys else [{}]

        return _Paginator()

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key in self._error_keys:
            raise ClientError({"Error": {"Code": self._error_keys[Key], "Message": "err"}}, "GetObject")
        if Key not in self._objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
        return {"Body": io.BytesIO(self._objects[Key])}


def _to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


# ==============================================================================
# 1. AbstractReader Fail-Fast(batch_size bool/float · 경로 선행 검증 · NotImplementedError)
# ==============================================================================
def test_abstract_reader_enforces_batch_size_types_validates_source_before_client_and_propagates_not_impl() -> None:
    # 준비 (Arrange) — 클라이언트 초기화 호출 횟수를 추적하는 최소 구체 리더
    init_calls = 0

    class _StreamOnlyReader(AbstractReader):
        def _initialize_client(self) -> Any:
            nonlocal init_calls
            init_calls += 1
            return object()

        def _validate_source(self, source_path: str) -> None:
            if not source_path.strip():
                raise ReaderInitializationError("empty path", provider_name=self.provider_name)

        def _generate_chunks(self, source_path: str, batch_size: int) -> Iterator[list[Any]]:
            yield [{"v": 1}]

    reader = _StreamOnlyReader(provider_name="STREAM_ONLY")

    # 실행 (Act) — 무효 경로가 클라이언트 초기화 전에 차단되는지 확인
    with pytest.raises(ReaderInitializationError):
        list(reader.read_stream("   ", batch_size=10))
    init_after_invalid_path = init_calls

    for bad_batch in (0, True, False, 1.5):
        with pytest.raises(ReaderInitializationError):
            list(reader.read_stream("silver/ok/", batch_size=bad_batch))  # type: ignore[arg-type]

    with pytest.raises(NotImplementedError):
        reader.read_dataframe("silver/ok/")
    chunks = list(reader.read_stream("silver/ok/", batch_size=10))

    # 검증 (Assert)
    assert init_after_invalid_path == 0
    assert chunks == [[{"v": 1}]]


# ==============================================================================
# 2. S3ZstdStreamingReader & AbstractS3Reader (Prefix Collision 차단 · 손상 JSONL Fail-Fast)
# ==============================================================================
def test_s3_zstd_reader_blocks_prefix_collision_and_fails_fast_on_corrupt_jsonl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 정상 JSONL + 손상 JSONL + 인접 프리픽스 충돌 파일(market_v2)
    valid_zst = zstd.ZstdCompressor(level=1).compress(
        "\n".join([json.dumps({"id": 1}), json.dumps({"id": 2}), json.dumps({"id": 3})]).encode("utf-8")
    )
    corrupt_zst = zstd.ZstdCompressor(level=1).compress(
        "\n".join([json.dumps({"id": 1}), "{broken-json", json.dumps({"id": 2})]).encode("utf-8")
    )
    other_zst = zstd.ZstdCompressor(level=1).compress(json.dumps({"id": 999}).encode("utf-8"))

    fake_s3 = _InMemoryS3ReadClient(
        {
            "bronze/market/a.jsonl.zst": valid_zst,
            "bronze/market_v2/b.jsonl.zst": other_zst,
            "bronze/corrupt/bad.jsonl.zst": corrupt_zst,
        }
    )
    reader = S3ZstdStreamingReader(
        bucket_name="test-bucket",
        region="ap-northeast-2",
        s3_settings=_dummy_s3_settings(),
        provider_name="TEST_ZSTD",
    )
    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        lambda *_args, **_kwargs: fake_s3,
    )

    # 실행 (Act) — 1) 후행 '/' 없는 디렉터리 조회 시 인접 market_v2 배제  2) 단일 키 직접 조회  3) 손상 JSONL 차단
    batched = list(reader.read_stream("bronze/market", batch_size=2))
    direct_single = list(reader.read_stream("bronze/market/a.jsonl.zst", batch_size=10))

    with pytest.raises(DataReadStreamError) as exc_corrupt:
        list(reader.read_stream("bronze/corrupt/bad.jsonl.zst", batch_size=10))
    with pytest.raises(ReaderInitializationError):
        list(reader.read_stream("/", batch_size=10))

    # 검증 (Assert)
    assert batched == [[{"id": 1}, {"id": 2}], [{"id": 3}]]
    assert direct_single == [[{"id": 1}, {"id": 2}, {"id": 3}]]
    assert fake_s3.requested_prefixes == ["bronze/market/"]  # 단일 키는 list_objects_v2 미호출
    assert exc_corrupt.value.details.get("chunk_index") == 2


# ==============================================================================
# 3. S3ParquetStreamingReader.read_date_range (월별 프루닝 · 스키마 진화 · 미래 누수 차단)
# ==============================================================================
def test_s3_parquet_reader_read_date_range_prunes_months_promotes_schema_and_blocks_lookahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 연도 경계 2개월(2025-12 float32, 2026-01 float64) + 미래 행(2026-01-20) 포함
    dec_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2025-12-20", "2025-12-31"]),
                "close": pd.Series([100.0, 102.0], dtype="float32"),
            }
        )
    )
    jan_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-01-02", "2026-01-20"]),
                "close": pd.Series([105.0, 999.0], dtype="float64"),
                "extra_col": [1.0, 2.0],
            }
        )
    )
    corrupt_date_bytes = _to_parquet_bytes(
        pd.DataFrame({"trade_date": ["not-a-date"], "close": [1.0]})
    )
    missing_col_bytes = _to_parquet_bytes(pd.DataFrame({"close": [1.0]}))

    fake_s3 = _InMemoryS3ReadClient(
        {
            "silver/market_ohlcv/market=asia/year=2025/month=12/data.parquet": dec_bytes,
            "silver/market_ohlcv/market=asia/year=2026/month=01/data.parquet": jan_bytes,
            "silver/corrupt/year=2026/month=01/data.parquet": corrupt_date_bytes,
            "silver/missing_col/year=2026/month=01/data.parquet": missing_col_bytes,
        },
        error_keys={"silver/forbidden/year=2026/month=01/data.parquet": "AccessDenied"},
    )
    reader = S3ParquetStreamingReader(
        bucket_name="test-silver",
        region="ap-northeast-2",
        s3_settings=_dummy_s3_settings(),
        provider_name="TEST_PARQUET",
    )
    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        lambda *_args, **_kwargs: fake_s3,
    )

    # 실행 (Act) — 1) 연도 경계 범위 조회(미래일 제외)  2) 공백 테이블 조회  3) 경계·손상·누락·권한 오류 포획
    df = reader.read_date_range(
        "silver/market_ohlcv/market=asia",
        datetime.date(2025, 12, 25),
        datetime.date(2026, 1, 5),
    )
    empty_df = reader.read_date_range(
        "silver/nonexistent_table",
        datetime.date(2026, 1, 1),
        datetime.date(2026, 1, 5),
    )
    with pytest.raises(ReaderInitializationError) as exc_reversed:
        reader.read_date_range("silver/ok", datetime.date(2026, 1, 10), datetime.date(2026, 1, 5))
    with pytest.raises(ReaderInitializationError) as exc_nat:
        reader.read_date_range("silver/ok", pd.NaT, datetime.date(2026, 1, 5))  # type: ignore[arg-type]
    with pytest.raises(DataReadStreamError, match="파싱 불가 손상 값") as exc_corrupt_date:
        reader.read_date_range("silver/corrupt", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))
    with pytest.raises(DataReadStreamError, match="존재하지 않습니다") as exc_missing_col:
        reader.read_date_range("silver/missing_col", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))
    with pytest.raises(DataReadStreamError) as exc_forbidden:
        reader.read_date_range("silver/forbidden", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))

    # 검증 (Assert)
    assert list(df["trade_date"]) == list(pd.to_datetime(["2025-12-31", "2026-01-02"]))
    assert list(df["close"]) == pytest.approx([102.0, 105.0])
    assert empty_df.empty
    assert exc_reversed.value is not None
    assert exc_nat.value is not None
    assert exc_corrupt_date.value is not None
    assert exc_missing_col.value is not None
    assert exc_forbidden.value is not None


def test_s3_parquet_reader_read_date_range_merges_multiple_filenames_and_skips_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 동일 월별 파티션 내 asia/global 공존 + crypto 누락(NoSuchKey) + tz-aware 단독 파일
    asia_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-14", "2026-05-15"]),
                "job_id": ["kis_kospi_daily", "kis_kospi_daily"],
                "close": [2600.0, 2620.0],
            }
        )
    )
    global_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-15"]),
                "job_id": ["kis_nasdaq_daily"],
                "close": [18200.0],
            }
        )
    )
    tz_aware_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-15T00:00:00Z"]),
                "job_id": ["utc_asset"],
                "close": [10.0],
            }
        )
    )
    fake_s3 = _InMemoryS3ReadClient(
        {
            "silver/market/year=2026/month=05/asia.parquet": asia_bytes,
            "silver/market/year=2026/month=05/global.parquet": global_bytes,
            "silver/tz_only/year=2026/month=05/data.parquet": tz_aware_bytes,
        }
    )
    reader = S3ParquetStreamingReader(
        bucket_name="test-silver",
        region="ap-northeast-2",
        s3_settings=_dummy_s3_settings(),
        provider_name="TEST_PARQUET",
    )
    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        lambda *_args, **_kwargs: fake_s3,
    )

    # 실행 (Act) — 1) 3파일명 병렬 판독(crypto 누락 스킵)  2) tz-aware 단독 파일 정규화  3) 단일 Parquet 스트리밍
    merged_df = reader.read_date_range(
        "silver/market",
        pd.Timestamp("2026-05-15", tz="UTC"),
        datetime.date(2026, 5, 15),
        filenames=("  asia.parquet ", "global.parquet", "crypto.parquet"),
    )
    tz_df = reader.read_date_range(
        "silver/tz_only",
        datetime.date(2026, 5, 15),
        datetime.date(2026, 5, 15),
    )
    streamed_chunks = list(
        reader.read_stream("silver/market/year=2026/month=05/asia.parquet", batch_size=1)
    )

    # 검증 (Assert) — asia+global 병합, 05-14 제외, tz-naive 정규화, 스트리밍 배치 분해
    assert set(merged_df["job_id"]) == {"kis_kospi_daily", "kis_nasdaq_daily"}
    assert list(merged_df["trade_date"]) == [pd.Timestamp("2026-05-15"), pd.Timestamp("2026-05-15")]
    assert tz_df["trade_date"].dt.tz is None and list(tz_df["job_id"]) == ["utc_asset"]
    assert len(streamed_chunks) == 2
    assert streamed_chunks[0][0]["close"] == pytest.approx(2600.0)


def test_s3_parquet_reader_rejects_corrupt_bytes_and_invalid_filenames_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 손상된 Parquet 바이트 및 잘못된 filenames 12종 대표 입력
    fake_s3 = _InMemoryS3ReadClient(
        {"silver/corrupt_bytes/year=2026/month=05/data.parquet": b"not-a-parquet-file"}
    )
    reader = S3ParquetStreamingReader(
        bucket_name="test-silver",
        region="ap-northeast-2",
        s3_settings=_dummy_s3_settings(),
        provider_name="TEST_PARQUET",
    )
    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        lambda *_args, **_kwargs: fake_s3,
    )
    bad_filenames_cases: tuple[Any, ...] = (
        "asia.parquet",
        b"asia.parquet",
        {"asia.parquet"},
        (),
        ("asia.parquet", " asia.parquet "),
        ("   ",),
        (123,),
        ("..asia.parquet",),
        ("sub/asia.parquet",),
        ("sub\\asia.parquet",),
        ("asia\x00.parquet",),
        ("asia.csv",),
        (".parquet",),
    )

    # 실행 (Act) — 손상 바이트 및 모든 비정상 filenames 예외 포획
    with pytest.raises(DataReadStreamError) as exc_corrupt:
        reader.read_date_range(
            "silver/corrupt_bytes",
            datetime.date(2026, 5, 1),
            datetime.date(2026, 5, 15),
        )

    rejected_count = 0
    for bad_filenames in bad_filenames_cases:
        with pytest.raises(ReaderInitializationError):
            reader.read_date_range(
                "silver/market",
                datetime.date(2026, 5, 1),
                datetime.date(2026, 5, 15),
                filenames=bad_filenames,
            )
        rejected_count += 1

    # 검증 (Assert)
    assert exc_corrupt.value.__cause__ is not None
    assert rejected_count == len(bad_filenames_cases)


# ==============================================================================
# 4. ReaderService (source 파티션 로더-리더 경로 일치 · read_object_stream · read_date_range)
# ==============================================================================
def test_reader_service_aligns_source_partition_closes_generator_and_validates_object_and_range() -> None:
    # 준비 (Arrange) — 현행 Bronze source 파티션 설정으로 로더-리더 경로 일치 및 에러 가드 검증
    storage_cfg = StorageConfig(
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
    s3_settings = _dummy_s3_settings()
    loader = S3ZstdLoader(
        bucket_name="aria-dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=s3_settings,
        partition_cols=["provider", "source", "year", "month", "day"],
    )
    reader_svc = ReaderService(storage_config=storage_cfg, s3_settings=s3_settings)
    captured_paths: list[str] = []
    stream_closed = {"flag": False}

    class _CapturingReader(AbstractReader):
        def _initialize_client(self) -> Any:
            return object()

        def _validate_source(self, source_path: str) -> None:
            return None

        def _generate_chunks(self, source_path: str, batch_size: int) -> Iterator[list[Any]]:
            captured_paths.append(source_path)
            try:
                yield [{"row": 1}]
                yield [{"row": 2}]
            finally:
                stream_closed["flag"] = True

    reader_svc._reader_cache["bronze"] = _CapturingReader(provider_name="CAPTURE_BRONZE")

    # 실행 (Act) — 경로 조립·조기 종료 close() 및 디렉터리 키·미지원 범위 판독 Fail-Fast 포획
    written_uri = loader.resolve_target_uri(
        ExtractedDTO(
            data=[{"job_id": "KIS_KOSPI_DAILY", "payload": {}}],
            meta={
                "source": "KIS",
                "source_id": "KIS_DOMESTIC_INDEX",
                "job_id": "KIS_KOSPI_DAILY",
                "partition_date": "20260514",
                "bundle_format": "jsonl",
            },
        )
    )
    gen = reader_svc.read_stream(
        job_id="KIS_KOSPI_DAILY",
        execution_date="20260514",
        source_layer="bronze",
        provider="KIS",
        source="KIS_DOMESTIC_INDEX",
    )
    first_chunk = next(gen)
    gen.close()

    with pytest.raises(ReaderServiceError) as exc_dir_key:
        list(reader_svc.read_object_stream("bronze/dir/", source_layer="bronze"))
    with pytest.raises(ReaderServiceError) as exc_slash_key:
        list(reader_svc.read_object_stream("///", source_layer="bronze"))
    with pytest.raises(ReaderServiceError) as exc_unsupported_range:
        reader_svc.read_date_range(
            subpath="market_ohlcv/market=asia",
            start_date=datetime.date(2026, 5, 1),
            end_date=datetime.date(2026, 5, 14),
            source_layer="bronze",
        )
    with pytest.raises(ReaderServiceError) as exc_blank_subpath:
        reader_svc.read_date_range(
            subpath="   ",
            start_date=datetime.date(2026, 5, 1),
            end_date=datetime.date(2026, 5, 14),
            source_layer="bronze",
        )

    # 검증 (Assert)
    assert first_chunk == [{"row": 1}]
    assert stream_closed["flag"] is True
    assert captured_paths == ["bronze/api_raw/provider=kis/source=kis_domestic_index/year=2026/month=05/day=14/"]
    assert written_uri.startswith(f"s3://aria-dev-bronze/{captured_paths[0]}")
    assert all(
        exc.value is not None
        for exc in (exc_dir_key, exc_slash_key, exc_unsupported_range, exc_blank_subpath)
    )


def test_reader_service_read_date_range_forwards_filenames_preserves_none_compat_and_caches_readers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 S3ParquetStreamingReader 지연 생성·캐싱 및 레거시 리더 하위 호환 준비
    asia_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-15"]),
                "job_id": ["kis_kospi_daily"],
                "close": [2620.0],
            }
        )
    )
    global_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-15"]),
                "job_id": ["kis_nasdaq_daily"],
                "close": [18200.0],
            }
        )
    )
    default_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-15"]),
                "job_id": ["default_job"],
                "close": [100.0],
            }
        )
    )
    fake_s3 = _InMemoryS3ReadClient(
        {
            "silver/market/year=2026/month=05/asia.parquet": asia_bytes,
            "silver/market/year=2026/month=05/global.parquet": global_bytes,
            "silver/market/year=2026/month=05/data.parquet": default_bytes,
        }
    )
    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        lambda *_args, **_kwargs: fake_s3,
    )

    storage_cfg = StorageConfig(
        backends={"s3": S3BackendConfig(region="ap-northeast-2")},
        datasets={
            "bronze": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-bronze",
                prefix="bronze/api_raw",
                format="json",
                compression="zstd",
                partition_cols=["provider", "source", "year", "month", "day"],
            ),
            "silver": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-silver",
                prefix="silver",
                format="parquet",
                compression="snappy",
                partition_cols=["year", "month"],
            ),
            "raw_csv": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-raw",
                prefix="raw",
                format="csv",
                compression="none",
            ),
            "rootless": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-silver",
                prefix="/",
                format="parquet",
                compression="snappy",
            ),
            "legacy": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-silver",
                prefix="silver",
                format="parquet",
                compression="snappy",
            ),
        },
    )
    service = ReaderService(storage_config=storage_cfg, s3_settings=_dummy_s3_settings())

    legacy_calls: list[tuple[str, str]] = []

    class _LegacyRangeReader(AbstractReader):
        def _initialize_client(self) -> Any:
            return object()

        def _validate_source(self, source_path: str) -> None:
            return None

        def _generate_chunks(self, source_path: str, batch_size: int) -> Iterator[list[Any]]:
            return iter([])

        def read_date_range(
            self,
            source_path: str,
            start_date: datetime.date,
            end_date: datetime.date,
            *,
            date_col: str = "trade_date",
        ) -> pd.DataFrame:
            legacy_calls.append((source_path, date_col))
            return pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-15")]})

    service._reader_cache["legacy"] = _LegacyRangeReader(provider_name="LEGACY")

    # 실행 (Act) — 다중 파일명·하위 호환·공백·프리픽스 정규화·오류 Fail-Fast·요약 리셋 일괄 실행
    multi_df = service.read_date_range(
        subpath="market",
        start_date=datetime.date(2026, 5, 1),
        end_date=datetime.date(2026, 5, 15),
        source_layer="silver",
        filenames=("asia.parquet", "global.parquet", "crypto.parquet"),
    )
    default_df = service.read_date_range(
        subpath="silver/market",
        start_date=datetime.date(2026, 5, 1),
        end_date=datetime.date(2026, 5, 15),
        source_layer="silver",
    )
    empty_df = service.read_date_range(
        subpath="commodity",
        start_date=datetime.date(2026, 5, 1),
        end_date=datetime.date(2026, 5, 15),
        source_layer="silver",
    )
    rootless_df = service.read_date_range(
        subpath="silver/market",
        start_date=datetime.date(2026, 5, 1),
        end_date=datetime.date(2026, 5, 15),
        source_layer="rootless",
    )
    legacy_df = service.read_date_range(
        subpath="market",
        start_date=datetime.date(2026, 5, 1),
        end_date=datetime.date(2026, 5, 15),
        source_layer="legacy",
        filenames=None,
    )
    with pytest.raises(ReaderInitializationError) as exc_str_filename:
        service.read_date_range(
            subpath="market",
            start_date=datetime.date(2026, 5, 1),
            end_date=datetime.date(2026, 5, 15),
            source_layer="silver",
            filenames="asia.parquet",  # 단일 str 문자 분해 차단
        )
    with pytest.raises(ConfigurationError) as exc_bad_fmt:
        service.read_date_range(
            subpath="market",
            start_date=datetime.date(2026, 5, 1),
            end_date=datetime.date(2026, 5, 15),
            source_layer="raw_csv",
        )
    counts_before_summary = (service._success_count, service._empty_count, service._fail_count)
    service.log_batch_summary()
    counts_after_summary = (service._success_count, service._empty_count, service._fail_count)

    # 검증 (Assert)
    assert isinstance(service._reader_cache["silver"], S3ParquetStreamingReader)
    assert set(multi_df["job_id"]) == {"kis_kospi_daily", "kis_nasdaq_daily"}
    assert list(default_df["job_id"]) == ["default_job"]
    assert empty_df.empty
    assert list(rootless_df["job_id"]) == ["default_job"]
    assert legacy_calls == [("silver/market", "trade_date")] and len(legacy_df) == 1
    assert exc_str_filename.value is not None
    assert exc_bad_fmt.value is not None
    assert counts_before_summary == (4, 1, 2)
    assert counts_after_summary == (0, 0, 0)


def test_reader_service_handles_object_stream_dataframe_and_error_wrapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — Bronze Zstd 지연 생성, 유연 리더(0청크·빈배치·중단오류·DF) 및 동기 구동 크래시 리더
    zst_payload = zstd.ZstdCompressor(level=1).compress(json.dumps({"k": 1}).encode("utf-8"))
    fake_s3 = _InMemoryS3ReadClient({"bronze/api_raw/sample.jsonl.zst": zst_payload})
    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        lambda *_args, **_kwargs: fake_s3,
    )
    storage_cfg = StorageConfig(
        backends={"s3": S3BackendConfig(region="ap-northeast-2")},
        datasets={
            "bronze": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-bronze",
                prefix="bronze/api_raw",
                format="json",
                compression="zstd",
                partition_cols=["provider", "source", "year", "month", "day"],
            ),
            "gold": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-gold",
                prefix="gold",
                format="parquet",
                compression="snappy",
            ),
            "crash_layer": DatasetStorageConfig(
                backend="s3",
                bucket_name="aria-dev-gold",
                prefix="crash",
                format="parquet",
                compression="snappy",
                partition_cols=["year", "month"],
            ),
        },
    )
    service = ReaderService(storage_config=storage_cfg, s3_settings=_dummy_s3_settings())

    class _FlexibleReader(AbstractReader):
        def _initialize_client(self) -> Any:
            return object()

        def _validate_source(self, source_path: str) -> None:
            return None

        def _generate_chunks(self, source_path: str, batch_size: int) -> Iterator[list[Any]]:
            if source_path == "zero_chunks":
                return
            if source_path == "empty_batch":
                yield []
                return
            raise RuntimeError("mid stream boom")

        def read_dataframe(self, source_path: str) -> pd.DataFrame:
            if source_path == "ok":
                return pd.DataFrame({"v": [1.0]})
            if source_path == "empty":
                return pd.DataFrame()
            raise DataReadStreamError("df read boom", source_path=source_path)

    class _StartupCrashReader(AbstractReader):
        def _initialize_client(self) -> Any:
            return object()

        def _validate_source(self, source_path: str) -> None:
            return None

        def _generate_chunks(self, source_path: str, batch_size: int) -> Iterator[list[Any]]:
            return iter([])

        def read_stream(self, source_path: str, batch_size: int = 10000) -> Iterator[Any]:
            raise RuntimeError("sync startup crash")

    service._reader_cache["gold"] = _FlexibleReader(provider_name="FLEX_GOLD")
    service._reader_cache["crash_layer"] = _StartupCrashReader(provider_name="CRASH")

    # 실행 (Act) — Zstd 지연 생성, 스트림/DF 집계, 파티션 조립 실패·동기 구동 예외 래핑, 입력 검증 Fail-Fast
    zst_chunks = list(
        service.read_object_stream(
            "bronze/api_raw/sample.jsonl.zst",
            source_layer="bronze",
            label="sample_src",
        )
    )
    zero_chunks = list(service.read_object_stream("zero_chunks", source_layer="gold"))
    empty_batch = list(service.read_object_stream("empty_batch", source_layer="gold"))
    with pytest.raises(DataReadStreamError) as exc_mid:
        list(service.read_object_stream("boom_mid", source_layer="gold"))

    ok_df = service.read_dataframe("ok", job_id="g1", source_layer="gold")
    empty_df = service.read_dataframe("empty", job_id="g2", source_layer="gold")
    with pytest.raises(DataReadStreamError) as exc_df_fail:
        service.read_dataframe("fail", job_id="g3", source_layer="gold")
    with pytest.raises(ConfigurationError) as exc_unreg_stream:
        list(service.read_stream("j1", "20260515", "unregistered_layer"))
    with pytest.raises(ConfigurationError) as exc_unreg_obj:
        list(service.read_object_stream("bronze/a.jsonl.zst", source_layer="unregistered_layer"))
    with pytest.raises(ReaderServiceError) as exc_bad_partition:
        service.read_stream("j1", "20260515", "bronze", provider="bad/prov", source="src")
    with pytest.raises(ReaderServiceError) as exc_stream_startup:
        service.read_stream("j1", "20260515", "crash_layer")
    with pytest.raises(ReaderServiceError) as exc_obj_startup:
        service.read_object_stream("crash/obj.parquet", source_layer="crash_layer")

    bad_input_count = 0
    for bad_call in (
        lambda: service.read_stream("j1", "20260515", ""),
        lambda: service.read_stream("  ", "20260515", "bronze"),
        lambda: service.read_stream("j1", "20260230", "bronze"),
        lambda: service.read_object_stream("   ", source_layer="bronze"),
    ):
        with pytest.raises(ReaderServiceError):
            bad_call()
        bad_input_count += 1

    counts_before_summary = (service._success_count, service._empty_count, service._fail_count)
    service.log_batch_summary()
    counts_after_summary = (service._success_count, service._empty_count, service._fail_count)

    # 검증 (Assert)
    assert isinstance(service._reader_cache["bronze"], S3ZstdStreamingReader)
    assert zst_chunks == [[{"k": 1}]]
    assert zero_chunks == [] and empty_batch == [[]]
    assert isinstance(exc_mid.value.__cause__, RuntimeError)
    assert len(ok_df) == 1 and empty_df.empty
    assert exc_df_fail.value is not None
    assert exc_unreg_stream.value is not None and exc_unreg_obj.value is not None
    assert isinstance(exc_bad_partition.value.__cause__, ValueError)
    assert isinstance(exc_stream_startup.value.__cause__, RuntimeError)
    assert isinstance(exc_obj_startup.value.__cause__, RuntimeError)
    assert bad_input_count == 4
    assert counts_before_summary == (2, 3, 7)
    assert counts_after_summary == (0, 0, 0)
