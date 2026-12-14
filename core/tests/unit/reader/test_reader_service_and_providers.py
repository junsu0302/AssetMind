"""src.reader(AbstractReader · AbstractS3Reader · S3ZstdStreamingReader · S3ParquetStreamingReader · ReaderService) 단위 테스트."""

import datetime
import io
import json
import logging
from collections.abc import Iterator
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard as zstd
from botocore.exceptions import ClientError

from src.common.dtos import ExtractedDTO
from src.common.log import LogManager
from src.config.schemas.global_config import (
    DatasetStorageConfig,
    S3BackendConfig,
    StorageConfig,
)
from src.config.secrets import S3Settings
from src.exceptions import (
    ConfigErrorCode,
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


class _ListLogHandler(logging.Handler):
    """ReaderService 공개 로그 요약 출력을 임시 포획하는 경량 핸들러."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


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
        self.requested_keys: list[str] = []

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
        self.requested_keys.append(Key)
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
    # 준비 (Arrange) — 범위 밖 월(2025-11, 2026-02) + 연도 경계 2개월(NaT 정상 행·미래 행 포함)
    dec_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2025-12-20", "2025-12-31", pd.NaT]),
                "close": pd.Series([100.0, 102.0, 500.0], dtype="float32"),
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
            "silver/market_ohlcv/market=asia/year=2025/month=11/data.parquet": dec_bytes,
            "silver/market_ohlcv/market=asia/year=2025/month=12/data.parquet": dec_bytes,
            "silver/market_ohlcv/market=asia/year=2026/month=01/data.parquet": jan_bytes,
            "silver/market_ohlcv/market=asia/year=2026/month=02/data.parquet": jan_bytes,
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

    # 실행 (Act) — 1) 연도 경계 범위 조회(월별 프루닝·NaT 안전 제외·미래일 제외)  2) 공백 테이블  3) 오류 포획
    df = reader.read_date_range(
        "silver/market_ohlcv/market=asia",
        datetime.date(2025, 12, 25),
        datetime.date(2026, 1, 5),
    )
    pruned_requested_keys = list(fake_s3.requested_keys)
    empty_df = reader.read_date_range(
        "silver/nonexistent_table",
        datetime.date(2026, 1, 1),
        datetime.date(2026, 1, 5),
    )
    with pytest.raises(ReaderInitializationError) as exc_reversed:
        reader.read_date_range("silver/ok", datetime.date(2026, 1, 10), datetime.date(2026, 1, 5))
    with pytest.raises(ReaderInitializationError) as exc_nat:
        reader.read_date_range("silver/ok", pd.NaT, datetime.date(2026, 1, 5))  # type: ignore[arg-type]
    with pytest.raises(DataReadStreamError) as exc_corrupt_date:
        reader.read_date_range("silver/corrupt", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))
    with pytest.raises(DataReadStreamError) as exc_missing_col:
        reader.read_date_range("silver/missing_col", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))
    with pytest.raises(DataReadStreamError) as exc_forbidden:
        reader.read_date_range("silver/forbidden", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))

    # 검증 (Assert) — 범위 내 2개월만 조회(월별 프루닝), NaT 안전 제외, 예외 메시지·원인 확인
    assert set(pruned_requested_keys) == {
        "silver/market_ohlcv/market=asia/year=2025/month=12/data.parquet",
        "silver/market_ohlcv/market=asia/year=2026/month=01/data.parquet",
    }
    assert list(df["trade_date"]) == list(pd.to_datetime(["2025-12-31", "2026-01-02"]))
    assert list(df["close"]) == pytest.approx([102.0, 105.0])
    assert empty_df.empty
    assert "늦습니다" in str(exc_reversed.value)
    assert "start_date" in str(exc_nat.value) and isinstance(exc_nat.value.__cause__, ValueError)
    assert "파싱 불가 손상 값" in str(exc_corrupt_date.value)
    assert "trade_date" in str(exc_missing_col.value)
    assert "AccessDenied" in str(exc_forbidden.value) and isinstance(
        exc_forbidden.value.__cause__, ClientError
    )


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
    # 준비 (Arrange) — 손상된 Parquet 바이트 및 잘못된 filenames 13종 대표 입력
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


def test_s3_parquet_reader_normalizes_kst_boundaries_and_rejects_invalid_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — KST 자정 경계 전환(UTC 15:30Z → 익일) + tz-aware KST 종료 경계 + 무효 경계 대표 2종
    kst_zone = ZoneInfo("Asia/Seoul")
    mixed_rows_bytes = _to_parquet_bytes(
        pd.DataFrame(
            {
                "trade_date": pd.Series(
                    [
                        "2026-05-14 00:00:00",
                        "2026-05-14T15:30:00Z",
                        "2026-05-16 00:00:00",
                    ],
                    dtype=object,
                ),
                "job_id": ["before_kst", "utc_midnight_rollover", "after_kst"],
                "close": [100.0, 200.0, 300.0],
            }
        )
    )
    fake_s3 = _InMemoryS3ReadClient(
        {"silver/kst_boundary/year=2026/month=05/data.parquet": mixed_rows_bytes}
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
    invalid_boundary_cases: tuple[tuple[Any, Any, str], ...] = (
        (True, datetime.date(2026, 5, 15), "start_date"),
        (datetime.date(2026, 5, 15), pd.NaT, "end_date"),
    )

    # 실행 (Act)
    result_df = reader.read_date_range(
        "silver/kst_boundary",
        pd.Timestamp("2026-05-14T15:30:00Z"),
        datetime.datetime(2026, 5, 15, 23, 59, tzinfo=kst_zone),
    )
    captured_errors: list[tuple[str, type[BaseException] | None]] = []
    for bad_start, bad_end, _ in invalid_boundary_cases:
        with pytest.raises(ReaderInitializationError) as exc_bad:
            reader.read_date_range("silver/kst_boundary", bad_start, bad_end)
        captured_errors.append(
            (str(exc_bad.value), type(exc_bad.value.__cause__) if exc_bad.value.__cause__ else None)
        )

    # 검증 (Assert) — KST 2026-05-15 단독 일치 및 start_date/end_date 필드명·ValueError 체이닝 확인
    assert list(result_df["job_id"]) == ["utc_midnight_rollover"]
    pd.testing.assert_series_equal(
        result_df["trade_date"],
        pd.Series([pd.Timestamp("2026-05-15")], dtype="datetime64[ns]", name="trade_date"),
    )
    assert result_df["trade_date"].dt.tz is None
    assert len(captured_errors) == len(invalid_boundary_cases)
    for (msg, cause_type), (_, _, expected_field) in zip(
        captured_errors, invalid_boundary_cases, strict=True
    ):
        assert expected_field in msg
        assert cause_type is ValueError


# ==============================================================================
# 4. ReaderService (source 파티션 로더-리더 경로 일치 · read_object_stream · read_date_range)
# ==============================================================================
def test_reader_service_aligns_source_partition_closes_generator_and_validates_object_and_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 Bronze S3ZstdStreamingReader 경유 로더-리더 경로 일치·조기 종료·오류 가드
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
    two_line_zst = zstd.ZstdCompressor(level=1).compress(
        "\n".join([json.dumps({"row": 1}), json.dumps({"row": 2})]).encode("utf-8")
    )
    expected_prefix = "bronze/api_raw/provider=kis/source=kis_domestic_index/year=2026/month=05/day=14/"
    fake_s3 = _InMemoryS3ReadClient(
        {f"{expected_prefix}kis_domestic_index_20260514.jsonl.zst": two_line_zst}
    )
    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        lambda *_args, **_kwargs: fake_s3,
    )
    reader_svc = ReaderService(storage_config=storage_cfg, s3_settings=s3_settings)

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
        batch_size=1,
        provider="KIS",
        source="KIS_DOMESTIC_INDEX",
    )
    first_chunk = next(gen)
    gen.close()
    after_close = next(gen, None)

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
    assert after_close is None
    assert fake_s3.requested_prefixes == [expected_prefix]
    assert written_uri.startswith(f"s3://aria-dev-bronze/{expected_prefix}")
    assert "디렉터리('/')" in str(exc_dir_key.value)
    assert "디렉터리('/')" in str(exc_slash_key.value)
    assert "날짜 범위 판독을 지원하지 않습니다" in str(exc_unsupported_range.value)
    assert "유효하지 않은 범위 판독 subpath" in str(exc_blank_subpath.value)


def test_reader_service_read_date_range_forwards_filenames_preserves_none_compat_and_caches_readers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 S3ParquetStreamingReader 지연 생성·캐싱(클라이언트 생성 1회) 및 요약 로그 검증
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
    client_create_count = {"n": 0}

    def _counting_client(*_args: Any, **_kwargs: Any) -> _InMemoryS3ReadClient:
        client_create_count["n"] += 1
        return fake_s3

    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        _counting_client,
    )

    storage_cfg = StorageConfig(
        backends={"s3": S3BackendConfig(region="ap-northeast-2")},
        datasets={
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
        },
    )
    service = ReaderService(storage_config=storage_cfg, s3_settings=_dummy_s3_settings())

    # 실행 (Act) — 다중 파일명·하위 호환·공백·프리픽스 정규화·오류 Fail-Fast·공개 요약 로그 2회 호출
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
    silver_client_creates = client_create_count["n"]

    rootless_df = service.read_date_range(
        subpath="silver/market",
        start_date=datetime.date(2026, 5, 1),
        end_date=datetime.date(2026, 5, 15),
        source_layer="rootless",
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

    logger = LogManager.get_logger("ReaderService")
    handler = _ListLogHandler()
    logger.addHandler(handler)
    try:
        service.log_batch_summary()
        service.log_batch_summary()
    finally:
        logger.removeHandler(handler)
    summary_lines = [msg for msg in handler.messages if msg.startswith("[Reader 요약 리포트]")]

    # 검증 (Assert) — silver 리더 캐싱(1회 생성), 공개 요약 집계·리셋 및 구체 예외 확인
    assert silver_client_creates == 1
    assert set(multi_df["job_id"]) == {"kis_kospi_daily", "kis_nasdaq_daily"}
    assert list(default_df["job_id"]) == ["default_job"]
    assert empty_df.empty
    assert list(rootless_df["job_id"]) == ["default_job"]
    assert "시퀀스여야 합니다" in str(exc_str_filename.value)
    assert exc_bad_fmt.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert summary_lines == [
        "[Reader 요약 리포트] 총 6건 중 성공 3건, 빈값 1건, 실패 2건",
        "[Reader 요약 리포트] 총 0건 중 성공 0건, 빈값 0건, 실패 0건",
    ]


def test_reader_service_handles_object_stream_dataframe_and_error_wrapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 S3ZstdStreamingReader 경유 오브젝트·공백·손상·미등록·파티션 오류 검증
    zst_payload = zstd.ZstdCompressor(level=1).compress(json.dumps({"k": 1}).encode("utf-8"))
    empty_zst_payload = zstd.ZstdCompressor(level=1).compress(b"")
    corrupt_zst_payload = zstd.ZstdCompressor(level=1).compress(b"{broken-json")
    fake_s3 = _InMemoryS3ReadClient(
        {
            "bronze/api_raw/sample.jsonl.zst": zst_payload,
            "bronze/api_raw/empty.jsonl.zst": empty_zst_payload,
            "bronze/api_raw/corrupt.jsonl.zst": corrupt_zst_payload,
        }
    )
    client_create_count = {"n": 0}

    def _counting_client(*_args: Any, **_kwargs: Any) -> _InMemoryS3ReadClient:
        client_create_count["n"] += 1
        return fake_s3

    monkeypatch.setattr(
        "src.reader.providers.abstract_s3_reader.create_boto3_s3_client",
        _counting_client,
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
        },
    )
    service = ReaderService(storage_config=storage_cfg, s3_settings=_dummy_s3_settings())

    # 실행 (Act) — Zstd 지연 생성·캐싱, 0청크·빈배치·중단오류·read_dataframe 미지원·입력 검증 Fail-Fast
    zst_chunks_first = list(
        service.read_object_stream(
            "bronze/api_raw/sample.jsonl.zst",
            source_layer="bronze",
            label="sample_src",
        )
    )
    zst_chunks_second = list(
        service.read_object_stream(
            "bronze/api_raw/sample.jsonl.zst",
            source_layer="bronze",
        )
    )
    empty_batch = list(
        service.read_object_stream("bronze/api_raw/empty.jsonl.zst", source_layer="bronze")
    )
    zero_chunks = list(
        service.read_stream(
            "missing_job",
            "20260515",
            "bronze",
            provider="kis",
            source="missing_src",
        )
    )
    with pytest.raises(DataReadStreamError) as exc_corrupt:
        list(service.read_object_stream("bronze/api_raw/corrupt.jsonl.zst", source_layer="bronze"))
    with pytest.raises(NotImplementedError) as exc_df_unsupported:
        service.read_dataframe("bronze/api_raw/sample.jsonl.zst", job_id="b1", source_layer="bronze")
    with pytest.raises(ConfigurationError) as exc_unreg_stream:
        list(service.read_stream("j1", "20260515", "unregistered_layer"))
    with pytest.raises(ConfigurationError) as exc_unreg_obj:
        list(service.read_object_stream("bronze/a.jsonl.zst", source_layer="unregistered_layer"))
    with pytest.raises(ReaderServiceError) as exc_bad_partition:
        service.read_stream("j1", "20260515", "bronze", provider="bad/prov", source="src")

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

    logger = LogManager.get_logger("ReaderService")
    handler = _ListLogHandler()
    logger.addHandler(handler)
    try:
        service.log_batch_summary()
        service.log_batch_summary()
    finally:
        logger.removeHandler(handler)
    summary_lines = [msg for msg in handler.messages if msg.startswith("[Reader 요약 리포트]")]

    # 검증 (Assert) — bronze 리더 캐싱(1회 생성), 공개 요약 집계·리셋 및 구체 예외 확인
    assert client_create_count["n"] == 1
    assert zst_chunks_first == [[{"k": 1}]]
    assert zst_chunks_second == [[{"k": 1}]]
    assert empty_batch == []
    assert zero_chunks == []
    assert "손상된 JSON 라인" in str(exc_corrupt.value)
    assert "read_dataframe" in str(exc_df_unsupported.value)
    assert exc_unreg_stream.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_unreg_obj.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert isinstance(exc_bad_partition.value.__cause__, ValueError)
    assert bad_input_count == 4
    assert summary_lines == [
        "[Reader 요약 리포트] 총 9건 중 성공 2건, 빈값 2건, 실패 5건",
        "[Reader 요약 리포트] 총 0건 중 성공 0건, 빈값 0건, 실패 0건",
    ]
