"""src.builder.feature_store_builder(선행 편향 차단 · 평가 구간 슬라이싱 · 6테이블 조립) 단위 테스트."""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.builder import FEATURE_STORE_TABLE_CROSS_DOMAIN, build_feature_store_tables
from src.builder import feature_store_builder as fsb_mod
from src.common.log import LogManager
from src.config.schemas.pipeline.indicators import DomainIndicatorConfig
from src.exceptions import BuilderError, RequiredColumnNotFoundError
from src.feature.store import (
    CROSS_DOMAIN_OUTPUT_COLS,
    MACRO_PANEL_OUTPUT_COLS,
    OHLCV_PANEL_OUTPUT_COLS,
)


def _make_ohlcv_series_df(
    job_id: str,
    dates: pd.DatetimeIndex,
    closes: np.ndarray,
    *,
    canonical_key: str | None = None,
    available_at: Sequence[Any] | pd.DatetimeIndex | None = None,
    is_quality_valid: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """결정론적 OHLCV Silver 원장 Toy DataFrame을 생성한다."""
    data: dict[str, Any] = {
        "trade_date": dates,
        "job_id": [job_id] * len(dates),
        "canonical_key": [canonical_key or job_id] * len(dates),
        "open": closes * 0.99,
        "high": closes * 1.02,
        "low": closes * 0.98,
        "close": closes,
        "volume": np.full(len(dates), 1000.0, dtype=np.float64),
    }
    if available_at is not None:
        data["available_at"] = list(available_at)
    if is_quality_valid is not None:
        data["is_quality_valid"] = list(is_quality_valid)
    return pd.DataFrame(data)


def _make_macro_series_df(
    job_id: str,
    dates: pd.DatetimeIndex,
    values: np.ndarray,
    *,
    canonical_key: str | None = None,
    frequency: str | None = None,
    as_of_date: Sequence[Any] | pd.DatetimeIndex | None = None,
    available_at: Sequence[Any] | pd.DatetimeIndex | None = None,
    is_quality_valid: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """결정론적 Macro Silver 원장 Toy DataFrame을 생성한다."""
    data: dict[str, Any] = {
        "trade_date": dates,
        "job_id": [job_id] * len(dates),
        "canonical_key": [canonical_key or job_id] * len(dates),
        "value": values,
    }
    if frequency is not None:
        data["frequency"] = [frequency] * len(dates)
    if as_of_date is not None:
        data["as_of_date"] = list(as_of_date)
    if available_at is not None:
        data["available_at"] = list(available_at)
    if is_quality_valid is not None:
        data["is_quality_valid"] = list(is_quality_valid)
    return pd.DataFrame(data)


def test_build_feature_store_tables_assembles_five_domains_and_cross_domain_with_indicators() -> (
    None
):
    # 준비 (Arrange) — 6거래일 5대 도메인 Silver Toy 원장 + 선언적 금리 스프레드 지표
    dates = pd.bdate_range("2026-05-04", periods=6)  # 05-04 ~ 05-11 (평일 6일)
    dgs10_vals = np.array([4.10, 4.15, 4.20, 4.25, 4.30, 4.40], dtype=np.float64)
    dgs2_vals = np.array([3.80, 3.82, 3.85, 3.88, 3.90, 3.95], dtype=np.float64)
    equity_closes = np.array([100.0, 102.0, 104.0, 106.0, 108.0, 110.0], dtype=np.float64)

    domain_frames = {
        "macro": pd.concat(
            [
                _make_macro_series_df("fred_us_treasury_10y_daily", dates, dgs10_vals),
                _make_macro_series_df("fred_us_treasury_2y_daily", dates, dgs2_vals),
            ],
            ignore_index=True,
        ),
        "market": pd.concat(
            [
                _make_ohlcv_series_df(
                    "kis_kospi_daily", dates, np.array([2500, 2510, 2520, 2530, 2540, 2560], float)
                ),
                _make_ohlcv_series_df(
                    "kis_nasdaq_composite_daily",
                    dates,
                    np.array([16000, 16100, 16200, 16300, 16400, 16600], float),
                ),
            ],
            ignore_index=True,
        ),
        "commodity": _make_ohlcv_series_df(
            "kis_wti_daily", dates, np.array([70.0, 71.0, 72.0, 73.0, 74.0, 75.0])
        ),
        "crypto": _make_ohlcv_series_df(
            "upbit_krw_btc_daily", dates, np.array([90000, 91000, 92000, 93000, 94000, 95000], float)
        ),
        "equity": _make_ohlcv_series_df("kis_005930_daily", dates, equity_closes),
    }
    backups = {domain: df.copy(deep=True) for domain, df in domain_frames.items()}
    indicators = {
        "us_10y_2y_spread": DomainIndicatorConfig(
            description="미국채 10Y-2Y 장단기 금리차",
            category="yield_spread",
            operation="spread",
            left_job="fred_us_treasury_10y_daily",
            left_col="value",
            right_job="fred_us_treasury_2y_daily",
            right_col="value",
        )
    }
    eval_start = datetime.date(2026, 5, 8)
    eval_end = datetime.date(2026, 5, 11)

    # 실행 (Act)
    tables = build_feature_store_tables(
        domain_frames,
        eval_start=eval_start,
        eval_end=eval_end,
        indicators=indicators,
    )

    # 검증 (Assert) — 6테이블 조립, 고정 스키마, 손계산 정합성, 평가 구간 슬라이싱, 원본 불변성
    assert set(tables.keys()) == {
        "macro",
        "market",
        "commodity",
        "crypto",
        "equity",
        FEATURE_STORE_TABLE_CROSS_DOMAIN,
    }
    for domain in ("market", "commodity", "crypto", "equity"):
        assert tuple(tables[domain].columns) == OHLCV_PANEL_OUTPUT_COLS
    assert tuple(tables["macro"].columns) == MACRO_PANEL_OUTPUT_COLS
    assert tuple(tables[FEATURE_STORE_TABLE_CROSS_DOMAIN].columns) == CROSS_DOMAIN_OUTPUT_COLS
    assert len(tables[FEATURE_STORE_TABLE_CROSS_DOMAIN].columns) == 5
    assert tables[FEATURE_STORE_TABLE_CROSS_DOMAIN]["available_at"].dtype == np.dtype("datetime64[ns]")

    # 모든 출력 테이블의 거래일은 [2026-05-08, 2026-05-11] 구간에만 존재
    expected_dates = [pd.Timestamp("2026-05-08"), pd.Timestamp("2026-05-11")]
    for table_df in tables.values():
        assert sorted(table_df["trade_date"].unique().tolist()) == expected_dates

    # 손계산 오라클 검증: equity 05-11 1일·5일 로그수익률 및 macro 05-11 5일 차분
    eq_last = tables["equity"].loc[tables["equity"]["trade_date"] == pd.Timestamp("2026-05-11")]
    assert eq_last["log_return_1d"].iloc[0] == pytest.approx(np.log(110.0 / 108.0))
    assert eq_last["log_return_5d"].iloc[0] == pytest.approx(np.log(110.0 / 100.0))

    macro_10y_last = tables["macro"].loc[
        (tables["macro"]["job_id"] == "fred_us_treasury_10y_daily")
        & (tables["macro"]["trade_date"] == pd.Timestamp("2026-05-11"))
    ]
    assert macro_10y_last["value_change_1d"].iloc[0] == pytest.approx(0.10)
    assert macro_10y_last["value_change_5d"].iloc[0] == pytest.approx(0.30)

    # cross_domain: 선언적 스프레드(4.40 - 3.95 = 0.45) + 교차 시차 수익률 + 달력 피처 포함
    cross_df = tables[FEATURE_STORE_TABLE_CROSS_DOMAIN]
    spread_last = cross_df.loc[
        (cross_df["feature_id"] == "us_10y_2y_spread")
        & (cross_df["trade_date"] == pd.Timestamp("2026-05-11"))
    ]
    assert spread_last["value"].iloc[0] == pytest.approx(0.45)
    assert "nasdaq_kospi_lag_return_1d" in set(cross_df["feature_id"])
    assert {"month_sin", "month_cos", "is_month_end", "is_quarter_end"}.issubset(
        set(cross_df["feature_id"])
    )

    for domain, backup_df in backups.items():
        pd.testing.assert_frame_equal(domain_frames[domain], backup_df)


def test_build_feature_store_tables_blocks_lookahead_bias_against_extreme_future_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 20일 롤링 피처·교차 상관이 실제로 계산되는 25거래일 기준 이력 + 미래 극단값 주입본
    base_dates = pd.bdate_range("2026-03-02", periods=25)
    future_dates = pd.bdate_range(base_dates[-1] + pd.Timedelta(days=1), periods=2)
    idx = np.arange(len(base_dates), dtype=np.float64)

    # 비선형 변동 패턴(20일 변동성·상관계수·스프레드 변화가 모두 유효 비-NaN 되도록 구성)
    kospi_base = 2500.0 + 10.0 * idx + 15.0 * np.sin(idx * 0.7)
    nasdaq_base = 16000.0 + 40.0 * idx + 80.0 * np.cos(idx * 0.6)
    btc_base = 90000.0 + 300.0 * idx + 500.0 * np.cos(idx * 0.6 + 0.2)
    dgs10_base = 4.0 + 0.01 * idx + 0.05 * np.sin(idx * 0.5)
    dgs2_base = 3.6 + 0.005 * idx

    baseline_frames = {
        "macro": pd.concat(
            [
                _make_macro_series_df("fred_us_treasury_10y_daily", base_dates, dgs10_base),
                _make_macro_series_df("fred_us_treasury_2y_daily", base_dates, dgs2_base),
            ],
            ignore_index=True,
        ),
        "market": pd.concat(
            [
                _make_ohlcv_series_df("kis_kospi_daily", base_dates, kospi_base),
                _make_ohlcv_series_df("kis_nasdaq_composite_daily", base_dates, nasdaq_base),
            ],
            ignore_index=True,
        ),
        "crypto": _make_ohlcv_series_df("upbit_krw_btc_daily", base_dates, btc_base),
    }

    # eval_end + 1일 이후 극단값(999999.0)을 덧붙이고 행 순서를 역전시켜 위치 의존성도 차단
    extreme_vals = np.full(len(future_dates), 999999.0, dtype=np.float64)
    contaminated_frames = {
        "macro": pd.concat(
            [
                baseline_frames["macro"],
                _make_macro_series_df("fred_us_treasury_10y_daily", future_dates, extreme_vals),
                _make_macro_series_df("fred_us_treasury_2y_daily", future_dates, extreme_vals),
            ],
            ignore_index=True,
        )
        .iloc[::-1]
        .reset_index(drop=True),
        "market": pd.concat(
            [
                baseline_frames["market"],
                _make_ohlcv_series_df("kis_kospi_daily", future_dates, extreme_vals),
                _make_ohlcv_series_df("kis_nasdaq_composite_daily", future_dates, extreme_vals),
            ],
            ignore_index=True,
        )
        .iloc[::-1]
        .reset_index(drop=True),
        "crypto": pd.concat(
            [
                baseline_frames["crypto"],
                _make_ohlcv_series_df("upbit_krw_btc_daily", future_dates, extreme_vals),
            ],
            ignore_index=True,
        )
        .iloc[::-1]
        .reset_index(drop=True),
    }
    indicators = {
        "us_10y_2y_spread": DomainIndicatorConfig(
            description="미국채 장단기 금리차",
            category="yield_spread",
            operation="spread",
            left_job="fred_us_treasury_10y_daily",
            left_col="value",
            right_job="fred_us_treasury_2y_daily",
            right_col="value",
        )
    }
    eval_start = base_dates[-3].date()
    eval_end = base_dates[-1].date()

    # 피처 엔진 진입 전 미래 거래일(trade_date > eval_end) 원천 차단 장벽을 직접 관측할 통과형 스파이
    observed_max_dates: dict[str, list[pd.Timestamp]] = {
        "ohlcv": [],
        "macro": [],
        "cross_domain": [],
    }
    real_ohlcv = fsb_mod.compute_ohlcv_panel_features
    real_macro = fsb_mod.compute_macro_panel_features
    real_cross = fsb_mod.compute_cross_domain_features

    def _spy_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        observed_max_dates["ohlcv"].append(pd.Timestamp(df["trade_date"].max()))
        return real_ohlcv(df)

    def _spy_macro(df: pd.DataFrame) -> pd.DataFrame:
        observed_max_dates["macro"].append(pd.Timestamp(df["trade_date"].max()))
        return real_macro(df)

    def _spy_cross(
        domains: Mapping[str, pd.DataFrame],
        *,
        indicators: Mapping[str, DomainIndicatorConfig] | None = None,
    ) -> pd.DataFrame:
        for domain_df in domains.values():
            observed_max_dates["cross_domain"].append(pd.Timestamp(domain_df["trade_date"].max()))
        return real_cross(domains, indicators=indicators)

    # 실행 (Act)
    baseline_out = build_feature_store_tables(
        baseline_frames, eval_start=eval_start, eval_end=eval_end, indicators=indicators
    )
    monkeypatch.setattr(fsb_mod, "compute_ohlcv_panel_features", _spy_ohlcv)
    monkeypatch.setattr(fsb_mod, "compute_macro_panel_features", _spy_macro)
    monkeypatch.setattr(fsb_mod, "compute_cross_domain_features", _spy_cross)
    contaminated_out = build_feature_store_tables(
        contaminated_frames, eval_start=eval_start, eval_end=eval_end, indicators=indicators
    )

    # 검증 (Assert) — 3종 피처 엔진 진입 전 미래 행 차단 불변식, 전 테이블 동치, 20일 피처 실산출 확인
    eval_end_ts = pd.Timestamp(eval_end)
    assert len(observed_max_dates["ohlcv"]) == 2
    assert len(observed_max_dates["macro"]) == 1
    assert len(observed_max_dates["cross_domain"]) == 3
    for engine_name, max_dates in observed_max_dates.items():
        assert all(dt <= eval_end_ts for dt in max_dates), (
            f"{engine_name} 엔진 진입 프레임에 eval_end 이후 미래 거래일 유입: {max_dates}"
        )

    assert set(contaminated_out.keys()) == set(baseline_out.keys())
    for table_key, expected_df in baseline_out.items():
        pd.testing.assert_frame_equal(contaminated_out[table_key], expected_df)

    # 비자명성 확인: 롤링 20일 피처들이 NaN이 아닌 실제 값으로 산출된 상태에서 동치 검증됨
    assert baseline_out["market"]["volatility_20d"].notna().all()
    assert baseline_out["crypto"]["ma_disparity_5d_20d"].notna().all()
    cross_ids = set(baseline_out[FEATURE_STORE_TABLE_CROSS_DOMAIN]["feature_id"])
    assert {"us_yield_spread_change_20d", "btc_nasdaq_correlation_20d"}.issubset(cross_ids)


def test_build_feature_store_tables_reflects_warmup_history_within_single_day_eval_window() -> None:
    # 준비 (Arrange) — 21거래일 일정 복리(일 1%) 단일 equity 도메인 + 단일 평가일(tz-aware 경계 정규화 포함)
    dates = pd.bdate_range("2026-04-01", periods=21)
    closes = 100.0 * (1.01 ** np.arange(len(dates), dtype=np.float64))
    equity_df = _make_ohlcv_series_df("kis_005930_daily", dates, closes)
    target_ts = pd.Timestamp(dates[-1]).tz_localize("Asia/Seoul") + pd.Timedelta(hours=15)

    # 실행 (Act) — indicators=None 전달 시에도 단일 도메인 패널 + 달력 cross_domain 정상 조립
    tables = build_feature_store_tables(
        {"equity": equity_df},
        eval_start=target_ts,
        eval_end=target_ts,
        indicators=None,
    )

    # 검증 (Assert) — 최종 결과는 평가일 1행만 잔존하되 워밍업 20일 이력이 log_return_20d에 정확 반영
    assert set(tables.keys()) == {"equity", FEATURE_STORE_TABLE_CROSS_DOMAIN}
    eq_out = tables["equity"]
    assert len(eq_out) == 1
    assert eq_out.loc[0, "trade_date"] == dates[-1]
    assert eq_out.loc[0, "log_return_1d"] == pytest.approx(np.log(1.01))
    assert eq_out.loc[0, "log_return_20d"] == pytest.approx(20.0 * np.log(1.01))
    assert pd.notna(eq_out.loc[0, "ma_disparity_5d_20d"])

    cross_out = tables[FEATURE_STORE_TABLE_CROSS_DOMAIN]
    assert (cross_out["trade_date"] == dates[-1]).all()
    assert set(cross_out["feature_id"]) == {
        "month_sin",
        "month_cos",
        "is_month_end",
        "is_quarter_end",
    }


def test_build_feature_store_tables_handles_holiday_partial_domain_empty_and_null_job_id() -> None:
    # 준비 (Arrange) — 휴장일(전 도메인 평가일 무행), 부분 개장(주말 crypto만 개장), 빈/미래전용 입력, null job_id
    weekday_dates = pd.bdate_range("2026-05-04", periods=5)  # 05-04(월) ~ 05-08(금)
    saturday = pd.DatetimeIndex(["2026-05-09"])
    future_only_df = _make_ohlcv_series_df(
        "upbit_krw_btc_daily", pd.DatetimeIndex(["2026-05-20"]), np.array([95000.0])
    )
    equity_weekday_df = _make_ohlcv_series_df(
        "kis_005930_daily", weekday_dates, np.array([100.0, 101.0, 102.0, 103.0, 104.0])
    )
    crypto_weekend_df = _make_ohlcv_series_df(
        "upbit_krw_btc_daily",
        weekday_dates.append(saturday),
        np.array([90000.0, 91000.0, 92000.0, 93000.0, 94000.0, 95000.0]),
    )
    null_job_df = pd.DataFrame(
        {
            "trade_date": [pd.Timestamp("2026-05-08")],
            "job_id": pd.Series([None], dtype="object"),
            "close": [100.0],
        }
    )

    # 실행 (Act)
    holiday_out = build_feature_store_tables(
        {"equity": equity_weekday_df},
        eval_start=datetime.date(2026, 5, 9),
        eval_end=datetime.date(2026, 5, 9),
    )
    partial_weekend_out = build_feature_store_tables(
        {"equity": equity_weekday_df, "crypto": crypto_weekend_df},
        eval_start=datetime.date(2026, 5, 9),
        eval_end=datetime.date(2026, 5, 9),
    )
    crypto_only_weekend_out = build_feature_store_tables(
        {"crypto": crypto_weekend_df},
        eval_start=datetime.date(2026, 5, 9),
        eval_end=datetime.date(2026, 5, 9),
    )
    empty_dict_out = build_feature_store_tables(
        {},
        eval_start=datetime.date(2026, 5, 8),
        eval_end=datetime.date(2026, 5, 8),
    )
    empty_and_future_out = build_feature_store_tables(
        {
            "macro": None,  # type: ignore[dict-item]
            "equity": pd.DataFrame(),
            "crypto": future_only_df,
        },
        eval_start=datetime.date(2026, 5, 8),
        eval_end=datetime.date(2026, 5, 8),
    )
    null_job_out = build_feature_store_tables(
        {"equity": null_job_df},
        eval_start=datetime.date(2026, 5, 8),
        eval_end=datetime.date(2026, 5, 8),
    )

    # 검증 (Assert) — 휴장일·빈 입력 빈 dict, 평일 비-crypto 공존 시 주말 cross_domain 비오염, crypto 단독 폴백 확인
    assert holiday_out == {}
    assert set(partial_weekend_out.keys()) == {"crypto"}
    assert list(partial_weekend_out["crypto"]["trade_date"]) == [pd.Timestamp("2026-05-09")]
    assert set(crypto_only_weekend_out.keys()) == {"crypto", FEATURE_STORE_TABLE_CROSS_DOMAIN}
    assert list(crypto_only_weekend_out[FEATURE_STORE_TABLE_CROSS_DOMAIN]["trade_date"].unique()) == [
        pd.Timestamp("2026-05-09")
    ]
    assert empty_dict_out == {}
    assert empty_and_future_out == {}
    # null job_id 패널은 빈 프레임으로 생략되되 유효 거래일 달력 피처만 유지
    assert set(null_job_out.keys()) == {FEATURE_STORE_TABLE_CROSS_DOMAIN}


def test_build_feature_store_tables_blocks_quality_invalid_rows_and_logs_warnings(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 준비 (Arrange) — 부분 불량(False/NaN/pd.NA 혼재) equity, 전량 불량 commodity, 대조용 정상 equity
    dates = pd.bdate_range("2026-05-04", periods=5)
    equity_mixed_quality = _make_ohlcv_series_df(
        "kis_005930_daily",
        dates,
        np.array([100.0, 999999.0, 999999.0, 999999.0, 121.0]),
        is_quality_valid=[True, False, np.nan, pd.NA, True],
    )
    equity_clean_only = _make_ohlcv_series_df(
        "kis_005930_daily",
        pd.DatetimeIndex([dates[0], dates[4]]),
        np.array([100.0, 121.0]),
        is_quality_valid=[True, True],
    )
    commodity_all_bad = _make_ohlcv_series_df(
        "kis_wti_daily",
        dates[:2],
        np.array([70.0, 71.0]),
        is_quality_valid=[False, pd.NA],
    )
    monkeypatch.setattr(LogManager.get_logger(), "propagate", True)

    # 실행 (Act) — 부분 차단+전량 차단 혼합 실행, 대조 정상 실행, 전 도메인 전량 차단 실행
    with caplog.at_level(logging.WARNING):
        mixed_out = build_feature_store_tables(
            {"equity": equity_mixed_quality, "commodity": commodity_all_bad},
            eval_start=dates[0].date(),
            eval_end=dates[-1].date(),
        )
    clean_out = build_feature_store_tables(
        {"equity": equity_clean_only},
        eval_start=dates[0].date(),
        eval_end=dates[-1].date(),
    )
    all_blocked_out = build_feature_store_tables(
        {"commodity": commodity_all_bad},
        eval_start=dates[0].date(),
        eval_end=dates[-1].date(),
    )

    # 검증 (Assert) — 부분 차단 후 정상 행과 100% 동치, 전량 차단 도메인 격리, WARNING 로그 2종 기록
    assert set(mixed_out.keys()) == {"equity", FEATURE_STORE_TABLE_CROSS_DOMAIN}
    assert "commodity" not in mixed_out
    pd.testing.assert_frame_equal(mixed_out["equity"], clean_out["equity"])
    assert mixed_out["equity"].loc[1, "log_return_1d"] == pytest.approx(np.log(121.0 / 100.0))
    assert all_blocked_out == {}

    warning_messages = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("equity" in msg and "3/5건" in msg and "차단했습니다" in msg for msg in warning_messages)
    assert any("commodity" in msg and "2/2건" in msg and "전량 차단" in msg for msg in warning_messages)


def test_build_feature_store_tables_enforces_krx_1600_cutoff_and_macro_fallbacks() -> None:
    # 준비 (Arrange) — 평가일 2026-05-12(KRX 컷오프 05-12 16:00 KST) 기준 통과·차단 경계 전 도메인 구성
    eval_day = datetime.date(2026, 5, 12)
    d_prev2 = pd.Timestamp("2026-05-08")
    d_prev1 = pd.Timestamp("2026-05-11")
    d_curr = pd.Timestamp("2026-05-12")
    dates_3 = pd.DatetimeIndex([d_prev2, d_prev1, d_curr])

    # asia(T 16:00) 통과 vs NaT 차단
    equity_valid = _make_ohlcv_series_df(
        "kis_005930_daily",
        dates_3,
        np.array([100.0, 102.0, 105.0]),
        available_at=[d + pd.Timedelta(hours=16) for d in dates_3],
    )
    equity_nat = _make_ohlcv_series_df(
        "kis_nat_equity",
        pd.DatetimeIndex([d_curr]),
        np.array([999999.0]),
        available_at=[pd.NaT],
    )
    # market: asia KOSPI(05-12 16:00 통과) + global NASDAQ(05-11 avail 05-12 06:00 통과, 05-12 avail 05-13 06:00 차단)
    kospi_df = _make_ohlcv_series_df(
        "kis_kospi_daily",
        dates_3,
        np.array([2500.0, 2525.0, 2550.0]),
        available_at=[d + pd.Timedelta(hours=16) for d in dates_3],
    )
    nasdaq_clean = _make_ohlcv_series_df(
        "kis_nasdaq_composite_daily",
        pd.DatetimeIndex([d_prev2, d_prev1]),
        np.array([16000.0, 16160.0]),
        available_at=[d_prev2 + pd.Timedelta(days=1, hours=6), d_prev1 + pd.Timedelta(days=1, hours=6)],
    )
    nasdaq_future_avail = _make_ohlcv_series_df(
        "kis_nasdaq_composite_daily",
        pd.DatetimeIndex([d_curr]),
        np.array([999999.0]),
        available_at=[d_curr + pd.Timedelta(days=1, hours=6)],  # 05-13 06:00 -> 차단 필수
    )
    # commodity(global T+1 06:00) 및 crypto(T+1 09:00)
    wti_clean = _make_ohlcv_series_df(
        "kis_wti_daily",
        pd.DatetimeIndex([d_prev2, d_prev1]),
        np.array([70.0, 72.0]),
        available_at=[d_prev2 + pd.Timedelta(days=1, hours=6), d_prev1 + pd.Timedelta(days=1, hours=6)],
    )
    wti_future_avail = _make_ohlcv_series_df(
        "kis_wti_daily",
        pd.DatetimeIndex([d_curr]),
        np.array([999999.0]),
        available_at=[d_curr + pd.Timedelta(days=1, hours=6)],
    )
    btc_clean = _make_ohlcv_series_df(
        "upbit_krw_btc_daily",
        pd.DatetimeIndex([d_prev2, d_prev1]),
        np.array([90000.0, 91800.0]),
        available_at=[d_prev2 + pd.Timedelta(days=1, hours=9), d_prev1 + pd.Timedelta(days=1, hours=9)],
    )
    btc_future_avail = _make_ohlcv_series_df(
        "upbit_krw_btc_daily",
        pd.DatetimeIndex([d_curr]),
        np.array([999999.0]),
        available_at=[d_curr + pd.Timedelta(days=1, hours=9)],
    )
    # macro: 일간 FRED(T+1 06:00), 장 마감 후 macro(T 18:00), 부분 NaT -> as_of_date 폴백, 둘 다 NaT 차단
    fred_clean = _make_macro_series_df(
        "fred_us_treasury_10y_daily",
        pd.DatetimeIndex([d_prev2, d_prev1]),
        np.array([4.10, 4.20]),
        as_of_date=[d_prev2 + pd.Timedelta(days=1), d_prev1 + pd.Timedelta(days=1)],
        available_at=[d_prev2 + pd.Timedelta(days=1, hours=6), d_prev1 + pd.Timedelta(days=1, hours=6)],
    )
    fred_future_avail = _make_macro_series_df(
        "fred_us_treasury_10y_daily",
        pd.DatetimeIndex([d_curr]),
        np.array([999.0]),
        as_of_date=[d_curr + pd.Timedelta(days=1)],
        available_at=[d_curr + pd.Timedelta(days=1, hours=6)],
    )
    after_hours_clean = _make_macro_series_df(
        "ecos_after_hours_daily",
        pd.DatetimeIndex([d_prev2, d_prev1]),
        np.array([3.00, 3.10]),
        as_of_date=[d_prev2, d_prev1],
        available_at=[d_prev2 + pd.Timedelta(hours=18), d_prev1 + pd.Timedelta(hours=18)],
    )
    after_hours_blocked = _make_macro_series_df(
        "ecos_after_hours_daily",
        pd.DatetimeIndex([d_curr]),
        np.array([999.0]),
        as_of_date=[d_curr],
        available_at=[d_curr + pd.Timedelta(hours=18)],  # 05-12 18:00 > 16:00 -> 차단 필수
    )
    partial_nat_clean = _make_macro_series_df(
        "ecos_partial_nat",
        pd.DatetimeIndex([d_prev1]),
        np.array([2.50]),
        as_of_date=[d_curr],  # available_at=NaT -> as_of_date(05-12 00:00 <= 16:00) 보완 통과
        available_at=[pd.NaT],
    )
    partial_nat_blocked = _make_macro_series_df(
        "ecos_partial_nat",
        pd.DatetimeIndex([d_curr]),
        np.array([999.0]),
        as_of_date=[d_curr + pd.Timedelta(days=1)],  # as_of_date 05-13 > 05-12 16:00 -> 차단
        available_at=[pd.NaT],
    )
    both_nat_blocked = _make_macro_series_df(
        "ecos_both_nat",
        pd.DatetimeIndex([d_curr]),
        np.array([999.0]),
        as_of_date=[pd.NaT],
        available_at=[pd.NaT],
    )

    clean_domains = {
        "equity": equity_valid,
        "market": pd.concat([kospi_df, nasdaq_clean], ignore_index=True),
        "commodity": wti_clean,
        "crypto": btc_clean,
        "macro": pd.concat([fred_clean, after_hours_clean, partial_nat_clean], ignore_index=True),
    }
    contaminated_domains = {
        "equity": pd.concat([equity_valid, equity_nat], ignore_index=True),
        "market": pd.concat([kospi_df, nasdaq_clean, nasdaq_future_avail], ignore_index=True),
        "commodity": pd.concat([wti_clean, wti_future_avail], ignore_index=True),
        "crypto": pd.concat([btc_clean, btc_future_avail], ignore_index=True),
        "macro": pd.concat(
            [
                fred_clean,
                fred_future_avail,
                after_hours_clean,
                after_hours_blocked,
                partial_nat_clean,
                partial_nat_blocked,
                both_nat_blocked,
            ],
            ignore_index=True,
        ),
    }
    # available_at 컬럼 자체가 부재한 구 macro 원장의 as_of_date 단독 폴백 검증 입력
    macro_as_of_only = _make_macro_series_df(
        "ecos_legacy_as_of",
        pd.DatetimeIndex([d_prev1, d_curr]),
        np.array([3.20, 999.0]),
        as_of_date=[d_curr, d_curr + pd.Timedelta(days=1)],
    )

    # 실행 (Act)
    clean_out = build_feature_store_tables(clean_domains, eval_start=eval_day, eval_end=eval_day)
    contaminated_out = build_feature_store_tables(
        contaminated_domains, eval_start=eval_day, eval_end=eval_day
    )
    as_of_only_out = build_feature_store_tables(
        {"macro": macro_as_of_only}, eval_start=eval_day, eval_end=eval_day
    )

    # 검증 (Assert) — 미래 가용 행 전량 차단으로 깨끗한 입력과 전 6대 테이블 100% 일치
    assert set(contaminated_out.keys()) == set(clean_out.keys()) == {
        "macro",
        "market",
        "commodity",
        "crypto",
        "equity",
        FEATURE_STORE_TABLE_CROSS_DOMAIN,
    }
    for key, expected_df in clean_out.items():
        pd.testing.assert_frame_equal(contaminated_out[key], expected_df)

    # 각 도메인별 통과 행(trade_date, job_id) 확인
    assert list(contaminated_out["equity"]["job_id"]) == ["kis_005930_daily"]
    assert list(contaminated_out["equity"]["trade_date"]) == [d_curr]
    market_pairs = set(
        zip(contaminated_out["market"]["job_id"], contaminated_out["market"]["trade_date"], strict=True)
    )
    assert market_pairs == {("kis_kospi_daily", d_curr), ("kis_nasdaq_composite_daily", d_prev1)}
    assert list(contaminated_out["commodity"]["trade_date"]) == [d_prev1]
    assert list(contaminated_out["crypto"]["trade_date"]) == [d_prev1]
    macro_pairs = set(
        zip(contaminated_out["macro"]["job_id"], contaminated_out["macro"]["trade_date"], strict=True)
    )
    assert macro_pairs == {
        ("fred_us_treasury_10y_daily", d_prev1),
        ("ecos_after_hours_daily", d_prev1),
        ("ecos_partial_nat", d_prev1),
    }
    # as_of_date 단독 폴백: 05-11(as_of=05-12) 통과, 05-12(as_of=05-13) 차단
    assert list(as_of_only_out["macro"]["trade_date"]) == [d_prev1]
    assert list(as_of_only_out["macro"]["available_at"]) == [d_curr]


def test_build_feature_store_tables_incremental_daily_union_matches_batch_across_all_six_tables() -> (
    None
):
    # 준비 (Arrange) — 26평일 워밍업 + 6연속 달력일(05-06 수 ~ 05-11 월, 주말 포함) 전 6대 테이블 원장
    bdates = pd.bdate_range("2026-04-06", "2026-05-11")  # 26평일 (20일 상관·변동성 활성화)
    all_days = pd.date_range("2026-04-06", "2026-05-11", freq="D")  # 36달력일 (주말 포함 crypto)
    eval_days = pd.date_range("2026-05-06", "2026-05-11", freq="D")  # 수·목·금·토·일·월 6일

    b_idx = np.arange(len(bdates), dtype=np.float64)
    c_idx = np.arange(len(all_days), dtype=np.float64)

    kospi_closes = 2500.0 + 8.0 * b_idx + 12.0 * np.sin(b_idx * 0.6)
    nasdaq_closes = 16000.0 + 35.0 * b_idx + 60.0 * np.cos(b_idx * 0.5)
    wti_closes = 70.0 + 0.3 * b_idx + 0.8 * np.sin(b_idx * 0.4)
    equity_closes = 70000.0 + 250.0 * b_idx + 400.0 * np.cos(b_idx * 0.7)
    btc_closes = 90000.0 + 200.0 * c_idx + 500.0 * np.sin(c_idx * 0.45)
    dgs10_vals = 4.10 + 0.01 * b_idx + 0.04 * np.sin(b_idx * 0.5)
    dgs2_vals = 3.75 + 0.006 * b_idx
    after_hours_vals = 3.20 + 0.005 * b_idx

    # 비일간(M) macro: 04-30 월말 행이 평가 구간 내 05-08 09:00 KST에 공식 가용됨
    monthly_cpi_df = _make_macro_series_df(
        "ecos_cpi_monthly",
        pd.DatetimeIndex(["2026-02-28", "2026-03-31", "2026-04-30"]),
        np.array([113.0, 113.4, 113.9]),
        frequency="M",
        as_of_date=pd.DatetimeIndex(["2026-03-10", "2026-04-10", "2026-05-08"]),
        available_at=pd.DatetimeIndex(
            ["2026-03-10 09:00:00", "2026-04-10 09:00:00", "2026-05-08 09:00:00"]
        ),
    )
    # 지연 asia 거시: trade_date < eval_start(05-06)이면서 available_at == end_cutoff(05-06 16:00, 05-11 16:00) 경계 검증
    delayed_asia_macro_df = _make_macro_series_df(
        "ecos_lagged_asia_daily",
        pd.DatetimeIndex(["2026-05-01", "2026-05-04", "2026-05-05"]),
        np.array([2.80, 2.85, 2.92]),
        frequency="D",
        as_of_date=pd.DatetimeIndex(["2026-05-04", "2026-05-06", "2026-05-11"]),
        available_at=pd.DatetimeIndex(
            [
                "2026-05-04 16:00:00",  # 평가 구간 이전 가용 -> 출력 제외
                "2026-05-06 16:00:00",  # trade_date(05-04) < eval_start, 05-06 일간 증분 end_cutoff 정각 포함
                "2026-05-11 16:00:00",  # trade_date(05-05) < eval_start, 일괄·05-11 증분 end_cutoff 정각 포함
            ]
        ),
    )

    domain_frames = {
        "market": pd.concat(
            [
                _make_ohlcv_series_df(
                    "kis_kospi_daily",
                    bdates,
                    kospi_closes,
                    available_at=[d + pd.Timedelta(hours=16) for d in bdates],
                ),
                _make_ohlcv_series_df(
                    "kis_nasdaq_composite_daily",
                    bdates,
                    nasdaq_closes,
                    available_at=[d + pd.Timedelta(days=1, hours=6) for d in bdates],
                ),
            ],
            ignore_index=True,
        ),
        "commodity": _make_ohlcv_series_df(
            "kis_wti_daily",
            bdates,
            wti_closes,
            available_at=[d + pd.Timedelta(days=1, hours=6) for d in bdates],
        ),
        "crypto": _make_ohlcv_series_df(
            "upbit_krw_btc_daily",
            all_days,
            btc_closes,
            available_at=[d + pd.Timedelta(days=1, hours=9) for d in all_days],
        ),
        "equity": _make_ohlcv_series_df(
            "kis_005930_daily",
            bdates,
            equity_closes,
            available_at=[d + pd.Timedelta(hours=16) for d in bdates],
        ),
        "macro": pd.concat(
            [
                _make_macro_series_df(
                    "fred_us_treasury_10y_daily",
                    bdates,
                    dgs10_vals,
                    frequency="D",
                    available_at=[d + pd.Timedelta(days=1, hours=6) for d in bdates],
                ),
                _make_macro_series_df(
                    "fred_us_treasury_2y_daily",
                    bdates,
                    dgs2_vals,
                    frequency="D",
                    available_at=[d + pd.Timedelta(days=1, hours=6) for d in bdates],
                ),
                _make_macro_series_df(
                    "ecos_after_hours_daily",
                    bdates,
                    after_hours_vals,
                    frequency="D",
                    available_at=[d + pd.Timedelta(hours=18) for d in bdates],
                ),
                monthly_cpi_df,
                delayed_asia_macro_df,
            ],
            ignore_index=True,
        ),
    }
    indicators = {
        "us_yield_spread_10y_2y": DomainIndicatorConfig(
            description="미국채 10Y-2Y 장단기 금리차",
            category="yield_spread",
            operation="spread",
            left_job="fred_us_treasury_10y_daily",
            left_col="value",
            right_job="fred_us_treasury_2y_daily",
            right_col="value",
        )
    }

    # 실행 (Act) — 전체 구간 일괄 산출 vs 연속 일간(6일) 증분 누적
    batch_tables = build_feature_store_tables(
        domain_frames,
        eval_start=eval_days[0].date(),
        eval_end=eval_days[-1].date(),
        indicators=indicators,
    )
    inc_buckets: dict[str, list[pd.DataFrame]] = {}
    for day_ts in eval_days:
        day_tables = build_feature_store_tables(
            domain_frames,
            eval_start=day_ts.date(),
            eval_end=day_ts.date(),
            indicators=indicators,
        )
        for table_name, df in day_tables.items():
            inc_buckets.setdefault(table_name, []).append(df)

    # 검증 (Assert) — 전 6대 테이블 중복 0건 · 유실 0건 · 값 100% 일치 + 특수 지연 도메인 실존 확인
    expected_keys = {
        "macro",
        "market",
        "commodity",
        "crypto",
        "equity",
        FEATURE_STORE_TABLE_CROSS_DOMAIN,
    }
    assert set(batch_tables.keys()) == expected_keys
    assert set(inc_buckets.keys()) == expected_keys

    for table_name in expected_keys:
        pk_cols = (
            ["trade_date", "feature_id"]
            if table_name == FEATURE_STORE_TABLE_CROSS_DOMAIN
            else ["trade_date", "job_id"]
        )
        inc_combined = pd.concat(inc_buckets[table_name], ignore_index=True)
        # 일간 증분 간 동일 PK 중복 산출 0건
        assert not inc_combined.duplicated(subset=pk_cols).any(), f"{table_name} PK 중복 발생"

        inc_sorted = inc_combined.sort_values(pk_cols, kind="mergesort").reset_index(drop=True)
        batch_sorted = batch_tables[table_name].sort_values(pk_cols, kind="mergesort").reset_index(
            drop=True
        )
        pd.testing.assert_frame_equal(inc_sorted, batch_sorted)

    # 비자명성 확인: global/crypto/일간 FRED/비일간 macro/장후 macro/정각 end_cutoff 지연 asia/순수 미국·크립토 cross_domain 모두 포함
    macro_out = batch_tables["macro"]
    assert pd.Timestamp("2026-04-30") in set(
        macro_out.loc[macro_out["job_id"] == "ecos_cpi_monthly", "trade_date"]
    )
    lagged_asia_dates = list(
        macro_out.loc[macro_out["job_id"] == "ecos_lagged_asia_daily", "trade_date"]
    )
    assert lagged_asia_dates == [pd.Timestamp("2026-05-04"), pd.Timestamp("2026-05-05")]
    assert pd.Timestamp("2026-05-05") in set(
        macro_out.loc[macro_out["job_id"] == "ecos_after_hours_daily", "trade_date"]
    )
    assert pd.Timestamp("2026-05-05") in set(
        macro_out.loc[macro_out["job_id"] == "fred_us_treasury_10y_daily", "trade_date"]
    )
    assert pd.Timestamp("2026-05-05") in set(
        batch_tables["market"].loc[
            batch_tables["market"]["job_id"] == "kis_nasdaq_composite_daily", "trade_date"
        ]
    )
    assert pd.Timestamp("2026-05-10") in set(batch_tables["crypto"]["trade_date"])
    assert pd.Timestamp("2026-05-11") not in set(batch_tables["crypto"]["trade_date"])

    cross_ids = set(batch_tables[FEATURE_STORE_TABLE_CROSS_DOMAIN]["feature_id"])
    assert {
        "us_yield_spread_10y_2y",
        "us_yield_spread_change_20d",
        "btc_nasdaq_correlation_20d",
        "nasdaq_kospi_lag_return_1d",
        "month_sin",
    }.issubset(cross_ids)


def test_build_feature_store_tables_fails_fast_on_invalid_window_domain_schema_or_indicator() -> (
    None
):
    # 준비 (Arrange) — 유효 최소 Silver 프레임 + 스키마 누락 프레임 + 미지원 연산 지표
    valid_equity = _make_ohlcv_series_df(
        "kis_005930_daily", pd.DatetimeIndex(["2026-05-08"]), np.array([100.0])
    )
    no_trade_date_df = pd.DataFrame({"job_id": ["kis_005930_daily"], "close": [100.0]})
    no_close_df = pd.DataFrame(
        {"trade_date": [pd.Timestamp("2026-05-08")], "job_id": ["kis_005930_daily"]}
    )
    bad_indicator = DomainIndicatorConfig.model_construct(
        description="미지원 연산 검증",
        category="invalid",
        operation="unsupported_op",  # type: ignore[arg-type]
        left_job="a",
        left_col="value",
        right_job="b",
        right_col="value",
        denom_col=None,
    )

    # 실행 (Act) — 경계 역전·비정상 날짜·미지원 도메인·컬럼 누락·미지원 지표 연산 예외 수집
    with pytest.raises(BuilderError) as exc_reversed:
        build_feature_store_tables(
            {"equity": valid_equity},
            eval_start=datetime.date(2026, 5, 10),
            eval_end=datetime.date(2026, 5, 8),
        )
    with pytest.raises(BuilderError) as exc_bad_start:
        build_feature_store_tables(
            {"equity": valid_equity},
            eval_start="2026-05-08",  # type: ignore[arg-type]
            eval_end=datetime.date(2026, 5, 8),
        )
    with pytest.raises(BuilderError) as exc_bad_domain:
        build_feature_store_tables(
            {"cross_domain": valid_equity},
            eval_start=datetime.date(2026, 5, 8),
            eval_end=datetime.date(2026, 5, 8),
        )
    with pytest.raises(BuilderError) as exc_missing_date:
        build_feature_store_tables(
            {"equity": no_trade_date_df},
            eval_start=datetime.date(2026, 5, 8),
            eval_end=datetime.date(2026, 5, 8),
        )
    with pytest.raises(RequiredColumnNotFoundError) as exc_missing_close:
        build_feature_store_tables(
            {"equity": no_close_df},
            eval_start=datetime.date(2026, 5, 8),
            eval_end=datetime.date(2026, 5, 8),
        )
    with pytest.raises(BuilderError) as exc_bad_op:
        build_feature_store_tables(
            {"equity": valid_equity},
            eval_start=datetime.date(2026, 5, 8),
            eval_end=datetime.date(2026, 5, 8),
            indicators={"broken_indicator": bad_indicator},
        )

    # 검증 (Assert) — BuilderError 재시도 불가 플래그, 누락 컬럼 전파 및 ValueError 원인 체이닝 확인
    for exc_info in (exc_reversed, exc_bad_start, exc_bad_domain, exc_missing_date, exc_bad_op):
        assert exc_info.value.should_retry is False
    assert exc_missing_close.value.details["missing_columns"] == ["close"]
    assert isinstance(exc_bad_op.value.__cause__, ValueError)
