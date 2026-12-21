"""src.common(dates · dtos · s3) 순수 코어 유틸리티 단위 테스트."""

import datetime
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pandas as pd
import pytest

from src.common.dates import (
    KST_ZONE,
    compute_available_at_kst,
    krx_market_cutoff_kst,
    normalize_boundary_timestamp,
    normalize_datetime_series,
    normalize_trade_date_series,
    parse_compact_date,
    resolve_period_end_dates,
)
from src.common.dtos import (
    EXTRACT_MODE_LEGACY,
    EXTRACT_MODE_RANGE,
    EXTRACT_MODE_TODAY,
    ResolvedJobSpec,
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


def test_parse_compact_date_import_does_not_load_pandas() -> None:
    # 준비 (Arrange) — pandas가 아직 로드되지 않은 격리 파이썬 프로세스 환경 구성
    core_dir = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{core_dir}{os.pathsep}{existing_pp}" if existing_pp else str(core_dir)
    probe_script = (
        "import sys; "
        "from src.common.dates import parse_compact_date; "
        "assert parse_compact_date('20260515').isoformat() == '2026-05-15'; "
        "assert 'pandas' not in sys.modules; "
        "print('OK')"
    )

    # 실행 (Act)
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    # 검증 (Assert) — 지연 임포트 불변식 유지
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_normalize_datetime_and_trade_date_series_preserve_kst_intraday_prevent_drift_and_guard_corrupt() -> None:
    # 준비 (Arrange) — 빈 tz-aware, datetime64(us/UTC), 혼합 포맷·혼합 TZ 문자열, 혼합 객체, 손상 입력
    empty_tz = pd.Series([], dtype="datetime64[ns, UTC]", index=pd.Index([], name="rid"), name="ts")
    us_naive = pd.Series(
        pd.to_datetime(["2026-05-14 09:30:15"]).astype("datetime64[us]"),
        name="intraday",
    )
    utc_rollover = pd.Series(
        pd.to_datetime(["2026-05-14T14:59:59Z", "2026-05-14T15:30:00Z"]),
        name="trade_date",
    )
    mixed_tz_strings = pd.Series(
        [
            "2026-05-14 10:00:00",
            "2026-05-14T15:30:00Z",
            "2026-05-14T18:45:00+09:00",
            "20260515",
            pd.NaT,
        ],
        name="mixed_str",
    )
    mixed_py_objects = pd.Series(
        [
            datetime.datetime(2026, 5, 14, 10, 0, 0),
            datetime.datetime(2026, 5, 14, 15, 30, 0, tzinfo=datetime.timezone.utc),
            datetime.date(2026, 5, 16),
            pd.NaT,
        ],
        dtype=object,
        name="mixed_obj",
    )
    date_and_utc_ts = pd.Series(
        [
            datetime.date(2026, 5, 16),
            pd.Timestamp("2026-05-14 15:30:00", tz="UTC"),
        ],
        dtype=object,
        name="date_utc_obj",
    )
    corrupt_objects = pd.Series(
        [
            "2026-05-14 08:00:00",
            True,
            ["bad"],
            None,
            float("nan"),
            float("inf"),
            "not-a-date",
            datetime.datetime(9999, 12, 31),
        ],
        dtype=object,
        name="corrupt",
    )

    # 실행 (Act)
    out_empty = normalize_datetime_series(empty_tz)
    out_us = normalize_datetime_series(us_naive)
    out_utc_dt = normalize_datetime_series(utc_rollover)
    out_utc_trade = normalize_trade_date_series(utc_rollover)
    out_mixed_str = normalize_datetime_series(mixed_tz_strings)
    out_mixed_obj = normalize_datetime_series(mixed_py_objects)
    out_date_utc = normalize_datetime_series(date_and_utc_ts)
    out_corrupt = normalize_datetime_series(corrupt_objects)

    # 검증 (Assert) — 일중 시각 보존, KST 자정 날짜 전환, naive +9h 드리프트 차단, 손상 셀 NaT 격리
    assert out_empty.empty
    assert out_empty.dtype == "datetime64[ns]"
    assert out_empty.index.name == "rid" and out_empty.name == "ts"

    pd.testing.assert_series_equal(
        out_us,
        pd.Series([pd.Timestamp("2026-05-14 09:30:15")], dtype="datetime64[ns]", name="intraday"),
    )
    pd.testing.assert_series_equal(
        out_utc_dt,
        pd.Series(
            [pd.Timestamp("2026-05-14 23:59:59"), pd.Timestamp("2026-05-15 00:30:00")],
            dtype="datetime64[ns]",
            name="trade_date",
        ),
    )
    pd.testing.assert_series_equal(
        out_utc_trade,
        pd.Series(
            [pd.Timestamp("2026-05-14"), pd.Timestamp("2026-05-15")],
            dtype="datetime64[ns]",
            name="trade_date",
        ),
    )
    pd.testing.assert_series_equal(
        out_mixed_str,
        pd.Series(
            [
                pd.Timestamp("2026-05-14 10:00:00"),
                pd.Timestamp("2026-05-15 00:30:00"),
                pd.Timestamp("2026-05-14 18:45:00"),
                pd.Timestamp("2026-05-15 00:00:00"),
                pd.NaT,
            ],
            dtype="datetime64[ns]",
            name="mixed_str",
        ),
    )
    pd.testing.assert_series_equal(
        out_mixed_obj,
        pd.Series(
            [
                pd.Timestamp("2026-05-14 10:00:00"),
                pd.Timestamp("2026-05-15 00:30:00"),
                pd.Timestamp("2026-05-16 00:00:00"),
                pd.NaT,
            ],
            dtype="datetime64[ns]",
            name="mixed_obj",
        ),
    )
    pd.testing.assert_series_equal(
        out_date_utc,
        pd.Series(
            [
                pd.Timestamp("2026-05-16 00:00:00"),
                pd.Timestamp("2026-05-15 00:30:00"),
            ],
            dtype="datetime64[ns]",
            name="date_utc_obj",
        ),
    )
    assert out_corrupt.iloc[0] == pd.Timestamp("2026-05-14 08:00:00")
    assert out_corrupt.iloc[1:].isna().all()


def test_normalize_boundary_timestamp_and_krx_market_cutoff_kst() -> None:
    # 준비 (Arrange) — date·naive datetime·UTC/KST tz-aware 경계 및 bool/NaT/비날짜 오류 입력
    utc_crossing_midnight = pd.Timestamp("2026-05-14T15:30:00Z")
    kst_late_evening = datetime.datetime(2026, 5, 14, 23, 45, tzinfo=KST_ZONE)
    invalid_boundaries = (True, False, pd.NaT, None, "2026-05-14", 20260514)

    # 실행 (Act)
    from_date = normalize_boundary_timestamp(datetime.date(2026, 5, 14))
    from_naive_dt = normalize_boundary_timestamp(datetime.datetime(2026, 5, 14, 11, 20, 30))
    from_utc = normalize_boundary_timestamp(utc_crossing_midnight)
    from_kst = normalize_boundary_timestamp(kst_late_evening)
    cutoff_date = krx_market_cutoff_kst(datetime.date(2026, 5, 14))
    cutoff_utc = krx_market_cutoff_kst(utc_crossing_midnight)

    # 검증 (Assert)
    assert from_date == pd.Timestamp("2026-05-14") and from_date.tzinfo is None
    assert from_naive_dt == pd.Timestamp("2026-05-14")
    assert from_utc == pd.Timestamp("2026-05-15")
    assert from_kst == pd.Timestamp("2026-05-14")
    assert cutoff_date == pd.Timestamp("2026-05-14 16:00:00")
    assert cutoff_utc == pd.Timestamp("2026-05-15 16:00:00")

    for bad in invalid_boundaries:
        with pytest.raises(ValueError, match="start_date"):
            normalize_boundary_timestamp(bad, field_name="start_date")
    with pytest.raises(ValueError, match="target_date"):
        krx_market_cutoff_kst(pd.NaT)  # type: ignore[arg-type]


def test_resolve_period_end_dates_handles_all_frequencies_leap_year_and_nat_preservation() -> None:
    # 준비 (Arrange) — D/W/M(윤년 포함)/Q/S/A 말일 보정 및 빈·전량 NaT 시리즈
    daily_dates = pd.Series([pd.Timestamp("2026-05-14"), pd.NaT], name="d")
    monthly_dates = pd.Series(
        [
            pd.Timestamp("2024-02-01"),
            pd.Timestamp("2025-02-10"),
            pd.Timestamp("2026-04-05"),
            pd.Timestamp("2026-05-01"),
            pd.NaT,
        ],
        index=[10, 20, 30, 40, 50],
        name="m",
    )
    quarterly_dates = pd.Series(
        [
            pd.Timestamp("2026-01-15"),
            pd.Timestamp("2026-03-01"),
            pd.Timestamp("2026-05-01"),
            pd.Timestamp("2026-08-20"),
            pd.Timestamp("2026-10-01"),
            pd.NaT,
        ],
        name="q",
    )
    semiannual_dates = pd.Series(
        [
            pd.Timestamp("2026-03-01"),
            pd.Timestamp("2026-06-15"),
            pd.Timestamp("2026-07-01"),
            pd.NaT,
        ],
        name="s",
    )
    annual_dates = pd.Series([pd.Timestamp("2026-02-15"), pd.NaT], name="a")
    all_nat = pd.Series([pd.NaT, pd.NaT], dtype="datetime64[ns]", index=[1, 2], name="empty_nat")

    # 실행 (Act)
    res_daily = resolve_period_end_dates(daily_dates, "D")
    res_weekly = resolve_period_end_dates(daily_dates, "w")
    res_empty = resolve_period_end_dates(pd.Series([], dtype="datetime64[ns]"), "M")
    res_monthly = resolve_period_end_dates(monthly_dates, "M")
    res_quarterly = resolve_period_end_dates(quarterly_dates, "Q")
    res_semiannual = resolve_period_end_dates(semiannual_dates, "S")
    res_annual = resolve_period_end_dates(annual_dates, "A")
    res_all_nat = resolve_period_end_dates(all_nat, "Q")

    # 검증 (Assert)
    pd.testing.assert_series_equal(res_daily, daily_dates)
    pd.testing.assert_series_equal(res_weekly, daily_dates)
    assert res_empty.empty and res_empty.dtype == "datetime64[ns]"
    pd.testing.assert_series_equal(
        res_monthly,
        pd.Series(
            [
                pd.Timestamp("2024-02-29"),
                pd.Timestamp("2025-02-28"),
                pd.Timestamp("2026-04-30"),
                pd.Timestamp("2026-05-31"),
                pd.NaT,
            ],
            index=[10, 20, 30, 40, 50],
            dtype="datetime64[ns]",
            name="m",
        ),
    )
    pd.testing.assert_series_equal(
        res_quarterly,
        pd.Series(
            [
                pd.Timestamp("2026-03-31"),
                pd.Timestamp("2026-03-31"),
                pd.Timestamp("2026-06-30"),
                pd.Timestamp("2026-09-30"),
                pd.Timestamp("2026-12-31"),
                pd.NaT,
            ],
            dtype="datetime64[ns]",
            name="q",
        ),
    )
    pd.testing.assert_series_equal(
        res_semiannual,
        pd.Series(
            [
                pd.Timestamp("2026-06-30"),
                pd.Timestamp("2026-06-30"),
                pd.Timestamp("2026-12-31"),
                pd.NaT,
            ],
            dtype="datetime64[ns]",
            name="s",
        ),
    )
    pd.testing.assert_series_equal(
        res_annual,
        pd.Series([pd.Timestamp("2026-12-31"), pd.NaT], dtype="datetime64[ns]", name="a"),
    )
    pd.testing.assert_series_equal(res_all_nat, all_nat)


def test_compute_available_at_kst_applies_market_cutoffs_macro_release_lag_and_negative_clamp() -> None:
    # 준비 (Arrange) — 일간 시세(asia/global/crypto)·일간/비일간 macro·음수 lag·미지정 그룹
    daily_ref = pd.Series([pd.Timestamp("2026-05-14"), pd.NaT], name="trade_date")
    period_ref = pd.Series([pd.Timestamp("2026-02-01"), pd.NaT], name="trade_date")

    # 실행 (Act)
    asia_daily = compute_available_at_kst(daily_ref, schedule_group="asia", domain="market")
    global_daily = compute_available_at_kst(daily_ref, schedule_group="global", domain="market")
    crypto_daily = compute_available_at_kst(daily_ref, schedule_group="crypto", domain="crypto")
    daily_macro_lag = compute_available_at_kst(
        daily_ref, schedule_group="global", domain="macro", frequency="D", release_lag_days=1
    )
    monthly_macro = compute_available_at_kst(
        period_ref, schedule_group="asia", domain="macro", frequency="M", release_lag_days=15
    )
    quarterly_macro = compute_available_at_kst(
        period_ref, schedule_group="global", domain="macro", frequency="Q", release_lag_days=30
    )
    non_macro_monthly = compute_available_at_kst(
        period_ref, schedule_group="asia", domain="market", frequency="M"
    )
    clamped_negative = compute_available_at_kst(
        daily_ref, schedule_group="asia", domain="market", release_lag_days=-5
    )
    fallback_group = compute_available_at_kst(
        daily_ref, schedule_group="other", domain="equity"
    )

    # 검증 (Assert)
    pd.testing.assert_series_equal(
        asia_daily,
        pd.Series([pd.Timestamp("2026-05-14 16:00:00"), pd.NaT], dtype="datetime64[ns]", name="trade_date"),
    )
    pd.testing.assert_series_equal(
        global_daily,
        pd.Series([pd.Timestamp("2026-05-15 06:00:00"), pd.NaT], dtype="datetime64[ns]", name="trade_date"),
    )
    pd.testing.assert_series_equal(
        crypto_daily,
        pd.Series([pd.Timestamp("2026-05-15 09:00:00"), pd.NaT], dtype="datetime64[ns]", name="trade_date"),
    )
    pd.testing.assert_series_equal(
        daily_macro_lag,
        pd.Series([pd.Timestamp("2026-05-16 06:00:00"), pd.NaT], dtype="datetime64[ns]", name="trade_date"),
    )
    pd.testing.assert_series_equal(
        monthly_macro,
        pd.Series([pd.Timestamp("2026-03-15 09:00:00"), pd.NaT], dtype="datetime64[ns]", name="trade_date"),
    )
    pd.testing.assert_series_equal(
        quarterly_macro,
        pd.Series([pd.Timestamp("2026-04-30 09:00:00"), pd.NaT], dtype="datetime64[ns]", name="trade_date"),
    )
    pd.testing.assert_series_equal(
        non_macro_monthly,
        pd.Series([pd.Timestamp("2026-02-01 16:00:00"), pd.NaT], dtype="datetime64[ns]", name="trade_date"),
    )
    pd.testing.assert_series_equal(clamped_negative, asia_daily)
    pd.testing.assert_series_equal(fallback_group, asia_daily)


def test_resolved_job_spec_release_lag_days_default_explicit_and_immutability() -> None:
    # 준비 (Arrange) — 기본값(0) 및 명시적 발표 지연 일수(30) ResolvedJobSpec 구성
    base_kwargs = {
        "job_id": "fred_cpi_monthly",
        "source_id": "fred_monthly",
        "provider": "FRED",
        "schema_id": "fred_series",
        "path": "/fred/series/observations",
        "tr_id": None,
        "domain": None,
        "chunk_size": 1000,
        "base_date": "20200101",
    }

    # 실행 (Act)
    default_spec = ResolvedJobSpec(**base_kwargs)
    lagged_spec = ResolvedJobSpec(**base_kwargs, frequency="M", release_lag_days=30)

    # 검증 (Assert)
    assert default_spec.release_lag_days == 0
    assert lagged_spec.release_lag_days == 30
    with pytest.raises(FrozenInstanceError):
        lagged_spec.release_lag_days = 10  # type: ignore[misc]
