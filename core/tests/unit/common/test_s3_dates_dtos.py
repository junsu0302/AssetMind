"""src.common(dates · dtos · s3) 순수 코어 유틸리티 단위 테스트."""

import datetime

import pytest

from src.common.dates import parse_compact_date
from src.common.dtos import (
    EXTRACT_MODE_LEGACY,
    EXTRACT_MODE_RANGE,
    EXTRACT_MODE_TODAY,
    normalize_extract_mode,
)
from src.common.s3 import (
    build_hive_partition_prefix,
    build_s3fs_storage_options,
    normalize_s3_prefix,
)
from src.config.schemas.global_config import IOPolicyConfig
from src.config.secrets import S3Settings


def test_parse_compact_date_validates_leap_year_ascii_and_invalid_formats() -> None:
    # 준비 (Arrange) — 윤년 정상 날짜 및 비윤년·비-ASCII·구분자 포함·None 입력
    valid_raw = " 20240229 "
    invalid_inputs = ("20250229", "２０２６０５１５", "2026-05-15", None)

    # 실행 (Act)
    valid_leap = parse_compact_date(valid_raw)

    # 검증 (Assert)
    assert valid_leap == datetime.date(2024, 2, 29)
    for bad in invalid_inputs:
        with pytest.raises(ValueError):
            parse_compact_date(bad)  # type: ignore[arg-type]


def test_normalize_extract_mode_supports_today_range_legacy_and_rejects_invalid() -> None:
    # 준비 (Arrange) — 허용 모드 3종(공백·소문자 포함) 및 허용 외·공백·비문자열 입력
    raw_modes = ("  today ", "range", "LEGACY")

    # 실행 (Act)
    normalized = tuple(normalize_extract_mode(m) for m in raw_modes)

    # 검증 (Assert)
    assert normalized == (EXTRACT_MODE_TODAY, EXTRACT_MODE_RANGE, EXTRACT_MODE_LEGACY)
    for bad in ("INCREMENTAL", "   ", 123):
        with pytest.raises(ValueError):
            normalize_extract_mode(bad)  # type: ignore[arg-type]


def test_normalize_s3_prefix_trims_slashes_and_enforces_allow_empty() -> None:
    # 준비 (Arrange) — 양끝 공백/슬래시 경로 및 슬래시 전용 입력
    dirty_prefix = "  /bronze/api_raw/  "
    slash_only = " /// "

    # 실행 (Act)
    cleaned = normalize_s3_prefix(dirty_prefix)
    allowed_empty = normalize_s3_prefix(slash_only, allow_empty=True)

    # 검증 (Assert)
    assert cleaned == "bronze/api_raw"
    assert allowed_empty == ""
    with pytest.raises(ValueError):
        normalize_s3_prefix(slash_only)
    with pytest.raises(TypeError):
        normalize_s3_prefix(123)  # type: ignore[arg-type]


def test_build_hive_partition_prefix_handles_source_fallback_monthly_unpartitioned_and_slash_guard() -> None:
    # 준비 (Arrange) — 기준 파티션 날짜
    dt = datetime.date(2026, 5, 14)

    # 실행 (Act) — source 명시 / source 폴백(대문자→소문자) / 월별 / 비파티션 조립
    bronze_source = build_hive_partition_prefix(
        "bronze/api_raw",
        "kis_kospi_daily",
        dt,
        partition_cols=("provider", "source", "year", "month", "day"),
        provider="KIS",
        source="KIS_Domestic_Index",
    )
    bronze_source_fallback = build_hive_partition_prefix(
        "bronze/api_raw",
        "KIS_KOSPI_DAILY",
        dt,
        partition_cols=("provider", "source", "year", "month", "day"),
        provider="KIS",
    )
    silver_monthly = build_hive_partition_prefix(
        "silver",
        "market_ohlcv",
        dt,
        partition_cols=("year", "month"),
    )
    unpartitioned = build_hive_partition_prefix(
        "bronze/api_raw",
        "kis_kospi_daily",
        dt,
        partition_cols=(),
        provider="KIS",
    )

    # 검증 (Assert) — 정상 경로 조립 및 슬래시 오염·누락·미지원 파티션 차단
    assert bronze_source == (
        "bronze/api_raw/provider=kis/source=kis_domestic_index/year=2026/month=05/day=14/"
    )
    assert bronze_source_fallback == (
        "bronze/api_raw/provider=kis/source=kis_kospi_daily/year=2026/month=05/day=14/"
    )
    assert silver_monthly == "silver/market_ohlcv/year=2026/month=05/"
    assert unpartitioned == "bronze/api_raw/kis_kospi_daily/"

    with pytest.raises(ValueError, match="provider"):
        build_hive_partition_prefix("bronze", "j1", dt, partition_cols=("provider", "job"))
    with pytest.raises(ValueError, match="지원하지 않는 파티션"):
        build_hive_partition_prefix("silver", "j1", dt, partition_cols=("hour",))
    with pytest.raises(ValueError, match="슬래시"):
        build_hive_partition_prefix(
            "bronze",
            "j1",
            dt,
            partition_cols=("provider", "source"),
            provider="KIS",
            source="bad/source",
        )
    with pytest.raises(ValueError, match="슬래시"):
        build_hive_partition_prefix("bronze", "bad/job", dt, partition_cols=("job",))
    with pytest.raises(ValueError, match="job_id"):
        build_hive_partition_prefix("silver", "   ", dt)
    with pytest.raises(TypeError):
        build_hive_partition_prefix("silver", 123, dt)  # type: ignore[arg-type]


def test_build_s3fs_storage_options_separates_iam_role_vs_static_keys_and_io_policy() -> None:
    # 준비 (Arrange)
    iam_settings = S3Settings()
    static_settings = S3Settings(
        AWS_ACCESS_KEY_ID="ak-1",
        AWS_SECRET_ACCESS_KEY="sk-1",
        S3_ENDPOINT_URL="http://localhost:9000",
    )
    io_policy = IOPolicyConfig(timeout_sec=15, max_retries=4)

    # 실행 (Act)
    iam_opts = build_s3fs_storage_options("ap-northeast-2", iam_settings)
    static_opts = build_s3fs_storage_options("ap-northeast-2", static_settings, io_policy=io_policy)

    # 검증 (Assert)
    assert "key" not in iam_opts and "secret" not in iam_opts
    assert iam_opts["client_kwargs"] == {"region_name": "ap-northeast-2"}
    assert "config_kwargs" not in iam_opts

    assert static_opts["key"] == "ak-1"
    assert static_opts["secret"] == "sk-1"
    assert static_opts["client_kwargs"] == {
        "region_name": "ap-northeast-2",
        "endpoint_url": "http://localhost:9000",
    }
    assert static_opts["config_kwargs"]["connect_timeout"] == 15
    assert static_opts["config_kwargs"]["retries"]["max_attempts"] == 5
