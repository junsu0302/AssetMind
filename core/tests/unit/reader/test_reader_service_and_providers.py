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

    # 실행 (Act) — 연도 경계 [2025-12-25, 2026-01-05] 범위 조회 (2025-12-20 및 미래 2026-01-20 제외)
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

    # 검증 (Assert)
    assert list(df["trade_date"]) == list(pd.to_datetime(["2025-12-31", "2026-01-02"]))
    assert list(df["close"]) == pytest.approx([102.0, 105.0])
    assert empty_df.empty

    # 경계값·역전·손상 날짜·date_col 누락·AccessDenied 차단 검증
    with pytest.raises(ReaderInitializationError):
        reader.read_date_range("silver/ok", datetime.date(2026, 1, 10), datetime.date(2026, 1, 5))
    with pytest.raises(ReaderInitializationError):
        reader.read_date_range("silver/ok", pd.NaT, datetime.date(2026, 1, 5))  # type: ignore[arg-type]
    with pytest.raises(DataReadStreamError, match="파싱 불가 손상 값"):
        reader.read_date_range("silver/corrupt", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))
    with pytest.raises(DataReadStreamError, match="존재하지 않습니다"):
        reader.read_date_range("silver/missing_col", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))
    with pytest.raises(DataReadStreamError):
        reader.read_date_range("silver/forbidden", datetime.date(2026, 1, 1), datetime.date(2026, 1, 5))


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

    # 실행 (Act)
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

    # 검증 (Assert) — source 파티션 경로 일치 + 조기 종료 close() + 디렉터리 키·미지원 범위 판독 차단
    assert first_chunk == [{"row": 1}]
    assert stream_closed["flag"] is True
    assert captured_paths == ["bronze/api_raw/provider=kis/source=kis_domestic_index/year=2026/month=05/day=14/"]
    assert written_uri.startswith(f"s3://aria-dev-bronze/{captured_paths[0]}")

    with pytest.raises(ReaderServiceError):
        list(reader_svc.read_object_stream("bronze/dir/", source_layer="bronze"))
    with pytest.raises(ReaderServiceError):
        list(reader_svc.read_object_stream("///", source_layer="bronze"))
    with pytest.raises(ReaderServiceError):
        reader_svc.read_date_range(
            subpath="market_ohlcv/market=asia",
            start_date=datetime.date(2026, 5, 1),
            end_date=datetime.date(2026, 5, 14),
            source_layer="bronze",
        )
    with pytest.raises(ReaderServiceError):
        reader_svc.read_date_range(
            subpath="   ",
            start_date=datetime.date(2026, 5, 1),
            end_date=datetime.date(2026, 5, 14),
            source_layer="bronze",
        )
