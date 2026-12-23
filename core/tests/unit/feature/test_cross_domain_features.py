"""src.feature.store.cross_domain_features(선언적 지표 · 교차 시계열 · 공통 달력 엔진) 단위 테스트."""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.config.schemas.pipeline.indicators import DomainIndicatorConfig
from src.feature.store.cross_domain_features import (
    CROSS_DOMAIN_OUTPUT_COLS,
    INVESTOR_FLOW_CUM_SPECS,
    compute_cross_domain_features,
)


# ==============================================================================
# Helper Builders
# ==============================================================================
def _extract_feature_series(out: pd.DataFrame, feature_id: str) -> pd.Series:
    """5컬럼 Long 출력에서 특정 feature_id의 trade_date 인덱스 value 시리즈를 추출한다."""
    sub = out.loc[out["feature_id"] == feature_id]
    return sub.set_index("trade_date")["value"]


def _extract_feature_avail(out: pd.DataFrame, feature_id: str) -> pd.Series:
    """5컬럼 Long 출력에서 특정 feature_id의 trade_date 인덱스 available_at 시리즈를 추출한다."""
    sub = out.loc[out["feature_id"] == feature_id]
    return sub.set_index("trade_date")["available_at"]


def _make_indicator(
    *,
    category: str,
    operation: str,
    left_job: str,
    left_col: str,
    right_job: str,
    right_col: str,
    denom_col: str | None = None,
) -> DomainIndicatorConfig:
    """실제 운영 스키마(DomainIndicatorConfig) 기반 선언적 지표 설정을 생성한다."""
    return DomainIndicatorConfig(
        description=f"test indicator ({operation})",
        category=category,
        operation=operation,  # type: ignore[arg-type]
        left_job=left_job,
        left_col=left_col,
        right_job=right_job,
        right_col=right_col,
        denom_col=denom_col,
    )


# ==============================================================================
# 1. 선언적 지표 3종(spread · ratio_minus_one · intraday_range) · 방어 · Fail-Fast
# ==============================================================================
def test_declarative_indicators_three_ops_hand_calc_safety_and_fail_fast() -> None:
    # 준비 (Arrange) — 5거래일 거시(음수·0·NaN·Inf) 및 7거래일 시세(좌항/우항 <=0·극소분모·역전시세 포함) 합성 원장
    market_dates = pd.date_range("2025-01-02", periods=7, freq="B")
    dates = market_dates[:5]
    macro_df = pd.DataFrame(
        {
            "trade_date": list(dates) * 2 + list(pd.date_range("2025-03-03", periods=2, freq="B")),
            "job_id": ["rate_left"] * 5 + ["rate_right"] * 5 + ["rate_disjoint"] * 2,
            "value": [-0.5, 1.0, 2.5, np.nan, np.inf, 0.5, 1.0, 1.0, 1.0, 1.0, 3.0, 3.1],
        }
    )
    market_df = pd.DataFrame(
        {
            "trade_date": market_dates,
            "job_id": ["fut_asset"] * 7,
            "available_at": [d + pd.Timedelta(hours=16) for d in market_dates],  # intraday_range·ratio_minus_one 비자정 가용시각 전파 검증
            "open": [100.0, 100.0, 1e-12, 100.0, 100.0, 100.0, 100.0],  # 2행: 극소 분모(<=1e-8) 격리
            "high": [110.0, 100.0, 105.0, 95.0, 120.0, 110.0, 110.0],  # 1행: high==low, 3행: high<low(역전)
            "low": [90.0, 100.0, 95.0, 105.0, 100.0, 90.0, 90.0],
            "close": [100.0, 0.0, -50.0, 1e-12, 200.0, 100.0, 100.0],  # 1~3행: 우항 0·음수·극소 분모 격리
            "futures_prev_open": [105.0, 100.0, 100.0, 100.0, 250.0, 0.0, -10.0],  # 5~6행: 좌항 0·음수 격리
        }
    )
    macro_backup = macro_df.copy(deep=True)
    market_backup = market_df.copy(deep=True)

    indicators = {
        "rate_spread": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="rate_left",
            left_col="value",
            right_job="rate_right",
            right_col="value",
        ),
        "rate_spread_cached": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="rate_right",
            left_col="value",
            right_job="rate_left",
            right_col="value",
        ),
        "fut_basis": _make_indicator(
            category="futures_basis",
            operation="ratio_minus_one",
            left_job="fut_asset",
            left_col="futures_prev_open",
            right_job="fut_asset",
            right_col="close",
        ),
        "fut_range": _make_indicator(
            category="intraday",
            operation="intraday_range",
            left_job="fut_asset",
            left_col="high",
            right_job="fut_asset",
            right_col="low",
            denom_col="open",
        ),
        "missing_operand": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="rate_left",
            left_col="value",
            right_job="non_existent_job",
            right_col="value",
        ),
        "missing_denom": _make_indicator(
            category="intraday",
            operation="intraday_range",
            left_job="fut_asset",
            left_col="high",
            right_job="fut_asset",
            right_col="low",
            denom_col="absent_open_col",
        ),
        "disjoint_dates_spread": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="rate_left",
            left_col="value",
            right_job="rate_disjoint",
            right_col="value",
        ),
    }

    # 실행 (Act)
    out = compute_cross_domain_features(
        {"macro": macro_df, "market": market_df},
        indicators=indicators,
    )

    # 검증 (Assert) — 입력 원본 불변, 5컬럼(available_at 포함) 스키마·정렬·비유한 제거, 3종 연산 손계산 및 미지원 연산 Fail-Fast
    pd.testing.assert_frame_equal(macro_df, macro_backup)
    pd.testing.assert_frame_equal(market_df, market_backup)
    assert len(out.columns) == 5
    assert tuple(out.columns) == CROSS_DOMAIN_OUTPUT_COLS
    assert out["trade_date"].dtype == np.dtype("datetime64[ns]")
    assert out["available_at"].dtype == np.dtype("datetime64[ns]")
    assert out["available_at"].dt.tz is None
    assert out["value"].dtype == np.dtype("float64")
    assert out["value"].notna().all() and np.isfinite(out["value"]).all()
    expected_sorted = out.sort_values(["trade_date", "feature_id"], kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(out, expected_sorted)

    # spread: 음수(-1.0)·0.0 보존, NaN·Inf 날짜 제거 및 available_at 미보유 시 trade_date 자정 폴백
    spread_s = _extract_feature_series(out, "rate_spread")
    assert list(spread_s.index) == list(dates[:3])
    np.testing.assert_allclose(spread_s.to_numpy(), [-1.0, 0.0, 1.5])
    assert list(_extract_feature_avail(out, "rate_spread")) == list(dates[:3])
    # 캐시 재사용 역방향 spread 일치 검증
    rev_spread_s = _extract_feature_series(out, "rate_spread_cached")
    np.testing.assert_allclose(rev_spread_s.to_numpy(), [1.0, 0.0, -1.5])

    # ratio_minus_one: 우항(close <= 0, 1e-12) 및 좌항(futures_prev_open <= 0, 5~6행) 격리 후 정상 2건 + 16:00 전파
    basis_s = _extract_feature_series(out, "fut_basis")
    assert list(basis_s.index) == [market_dates[0], market_dates[4]]
    np.testing.assert_allclose(basis_s.to_numpy(), [0.05, 0.25])
    assert list(_extract_feature_avail(out, "fut_basis")) == [
        d + pd.Timedelta(hours=16) for d in basis_s.index
    ]

    # intraday_range: high==low(0.0) 보존, open<=1e-8 및 high<low 역전 시세 제거, 원본 left_avail(16:00) 전파
    range_s = _extract_feature_series(out, "fut_range")
    assert list(range_s.index) == [
        market_dates[0],
        market_dates[1],
        market_dates[4],
        market_dates[5],
        market_dates[6],
    ]
    np.testing.assert_allclose(range_s.to_numpy(), [0.2, 0.0, 0.2, 0.2, 0.2])
    assert list(_extract_feature_avail(out, "fut_range")) == [
        d + pd.Timedelta(hours=16) for d in range_s.index
    ]

    # 원천·분모 누락 및 비겹침 날짜 지표 안전 생략, category 메타데이터 일치
    assert "missing_operand" not in set(out["feature_id"])
    assert "missing_denom" not in set(out["feature_id"])
    assert "disjoint_dates_spread" not in set(out["feature_id"])
    assert set(out.loc[out["feature_id"] == "rate_spread", "category"]) == {"yield_spread"}
    assert set(out.loc[out["feature_id"] == "fut_basis", "category"]) == {"futures_basis"}
    assert set(out.loc[out["feature_id"] == "fut_range", "category"]) == {"intraday"}

    # 미지원 연산은 빈 도메인 입력에서도 즉시 Fail-Fast(ValueError)
    bad_indicator = {
        "unsupported": SimpleNamespace(
            category="bad",
            operation="log_ratio",
            left_job="a",
            left_col="close",
            right_job="b",
            right_col="close",
            denom_col=None,
        )
    }
    with pytest.raises(ValueError, match="log_ratio"):
        compute_cross_domain_features({}, indicators=bad_indicator)


# ==============================================================================
# 2. 복수 도메인 동일 job_id 이종 컬럼 비오염 및 다중 프레임 결합(keep="last")
# ==============================================================================
def test_cross_domain_same_job_id_heterogeneous_columns_and_multi_frame_dedup() -> None:
    # 준비 (Arrange) — 동일 job_id("shared_id")가 market(close), macro(value), commodity(value 갱신+추가일)에 분산 존재
    dates = pd.date_range("2025-02-03", periods=3, freq="B")
    market_df = pd.DataFrame(
        {"trade_date": dates, "job_id": ["shared_id"] * 3, "close": [100.0, 110.0, 120.0]}
    )
    macro_df = pd.DataFrame(
        {"trade_date": dates[:2], "job_id": ["shared_id"] * 2, "value": [10.0, 20.0]}
    )
    # commodity는 dates[1]의 최신 value(25.0)와 dates[2]의 신규 value(30.0)를 제공
    commodity_df = pd.DataFrame(
        {"trade_date": dates[1:], "job_id": ["shared_id"] * 2, "value": [25.0, 30.0]}
    )
    indicators = {
        "close_minus_value": _make_indicator(
            category="custom",
            operation="spread",
            left_job="shared_id",
            left_col="close",
            right_job="shared_id",
            right_col="value",
        )
    }

    # 실행 (Act)
    out = compute_cross_domain_features(
        {"market": market_df, "macro": macro_df, "commodity": commodity_df},
        indicators=indicators,
    )

    # 검증 (Assert) — 이종 컬럼 NaN 패딩 오염 없이 close=[100,110,120], value=[10,25(keep=last),30] 결합
    s = _extract_feature_series(out, "close_minus_value")
    assert list(s.index) == list(dates)
    np.testing.assert_allclose(s.to_numpy(), [90.0, 85.0, 90.0])


# ==============================================================================
# 3. 금리 스프레드 · 한미 기준금리 격차 20일 모멘텀(주 후보 · 폴백 · 부족 스킵)
# ==============================================================================
def test_rate_spread_change_and_korea_us_momentum_primary_fallback_and_skip() -> None:
    # 준비 (Arrange) — 23거래일 미국 장단기 국채 및 한미 기준금리(주 후보 + 폴백 후보)
    dates = pd.date_range("2025-01-02", periods=23, freq="B")
    idx = np.arange(23, dtype=np.float64)
    us_10y = 4.0 + 0.03 * idx + 0.002 * (idx**2)
    us_2y = 4.2 + 0.01 * idx
    bok = 3.0 - 0.02 * idx
    fed_primary = 5.0 - 0.05 * idx
    fed_fallback = 4.5 + 0.01 * idx

    # 한국·미국 단독 개장일(비겹침 날짜) 1일씩 + 미국 국채 중간 공휴일 결측(NaN) 1일 삽입(유효 관측치 기준 20일 차분 연속성 검증)
    kr_only_date = pd.Timestamp("2025-01-11")
    us_only_date = pd.Timestamp("2025-01-18")
    us_holiday_nan_date = pd.Timestamp("2025-01-19")
    macro_primary = pd.DataFrame(
        {
            "trade_date": (
                list(dates)
                + [us_holiday_nan_date]
                + list(dates)
                + [us_holiday_nan_date]
                + list(dates)
                + [kr_only_date]
                + list(dates)
                + [us_only_date]
                + list(dates)
            ),
            "job_id": (
                ["fred_us_treasury_10y_daily"] * 24
                + ["fred_us_treasury_2y_daily"] * 24
                + ["ecos_bok_base_rate_daily"] * 24
                + ["fred_us_base_rate_daily"] * 24
                + ["fred_us_base_rate"] * 23
            ),
            "value": np.concatenate(
                [us_10y, [np.nan], us_2y, [4.25], bok, [99.0], fed_primary, [99.0], fed_fallback]
            ),
        }
    )
    # 주 후보(fred_us_base_rate_daily)가 전량 NaN이면 폴백(fred_us_base_rate)으로 자동 전환되어야 함
    macro_fallback = pd.DataFrame(
        {
            "trade_date": list(dates) * 3,
            "job_id": (
                ["ecos_bok_base_rate_daily"] * 23
                + ["fred_us_base_rate_daily"] * 23
                + ["fred_us_base_rate"] * 23
            ),
            "value": np.concatenate([bok, np.full(23, np.nan), fed_fallback]),
        }
    )
    # 공통 거래일이 20일 이하(10일)이면 shift(20) 전량 NaN으로 안전 생략
    macro_short = macro_primary.loc[macro_primary["trade_date"].isin(dates[:10])].copy()

    # 실행 (Act)
    out_primary = compute_cross_domain_features({"macro": macro_primary})
    out_fallback = compute_cross_domain_features({"macro": macro_fallback})
    out_short = compute_cross_domain_features({"macro": macro_short})

    # 검증 (Assert) — 1) 주 후보 우선 선택 및 t=20..22 손계산 20일 차분 정합성
    us_spread = us_10y - us_2y
    kr_us_primary = bok - fed_primary
    kr_us_fallback = bok - fed_fallback

    us_chg = _extract_feature_series(out_primary, "us_yield_spread_change_20d")
    assert set(out_primary.loc[out_primary["feature_id"] == "us_yield_spread_change_20d", "category"]) == {
        "yield_spread"
    }
    assert us_holiday_nan_date not in us_chg.index  # 중간 공휴일 NaN 제거 후 유효 관측치 기준 20일 차분 연속성 보존
    assert list(us_chg.index) == list(dates[20:])
    np.testing.assert_allclose(us_chg.to_numpy(), us_spread[20:] - us_spread[:3])

    kr_chg_primary = _extract_feature_series(out_primary, "korea_us_rate_diff_momentum_20d")
    assert set(
        out_primary.loc[out_primary["feature_id"] == "korea_us_rate_diff_momentum_20d", "category"]
    ) == {"rate_diff"}
    assert kr_only_date not in kr_chg_primary.index
    assert us_only_date not in kr_chg_primary.index
    assert list(kr_chg_primary.index) == list(dates[20:])
    np.testing.assert_allclose(kr_chg_primary.to_numpy(), kr_us_primary[20:] - kr_us_primary[:3])

    # 2) 주 후보 전량 결측 시 폴백 후보 자동 매칭 검증
    kr_chg_fallback = _extract_feature_series(out_fallback, "korea_us_rate_diff_momentum_20d")
    assert list(kr_chg_fallback.index) == list(dates[20:])
    np.testing.assert_allclose(kr_chg_fallback.to_numpy(), kr_us_fallback[20:] - kr_us_fallback[:3])
    assert "us_yield_spread_change_20d" not in set(out_fallback["feature_id"])

    # 3) 공통 거래일 부족(10일 < 21일) 시 예외 없이 안전 스킵
    assert "us_yield_spread_change_20d" not in set(out_short["feature_id"])
    assert "korea_us_rate_diff_momentum_20d" not in set(out_short["feature_id"])


# ==============================================================================
# 4. NASDAQ-KOSPI 시차 수익률: 비동기 휴장일 매핑 · 선행 편향(Look-Ahead) 0
# ==============================================================================
def test_nasdaq_kospi_lag_return_asynchronous_holidays_and_zero_lookahead() -> None:
    # 준비 (Arrange) — 2025-01-20 미국 휴장(MLK Day) · 한국 개장 비동기 캘린더
    nasdaq_dates = pd.to_datetime(["2025-01-16", "2025-01-17", "2025-01-21"])
    nasdaq_closes = [100.0, 110.0, 121.0]
    kospi_dates = pd.to_datetime(["2025-01-16", "2025-01-17", "2025-01-20", "2025-01-21", "2025-01-22"])
    kospi_closes = [200.0, 204.0, 210.0, 214.2, 220.0]

    base_market = pd.DataFrame(
        {
            "trade_date": list(nasdaq_dates) + list(kospi_dates),
            "job_id": ["kis_nasdaq_composite_daily"] * len(nasdaq_dates)
            + ["kis_kospi_daily"] * len(kospi_dates),
            "close": nasdaq_closes + kospi_closes,
        }
    )
    # 동일일/미래 NASDAQ(2025-01-21) 종가를 10배 급등시킨 반사실(Counterfactual) 입력
    shocked_market = base_market.copy()
    shocked_market.loc[
        (shocked_market["job_id"] == "kis_nasdaq_composite_daily")
        & (shocked_market["trade_date"] == pd.Timestamp("2025-01-21")),
        "close",
    ] = 1_210.0

    # 비양수 종가(0.0, -5.0) 주입 시 RuntimeWarning 없이 NaN 격리·제외 검증
    non_pos_market = pd.concat(
        [
            base_market,
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2025-01-23", "2025-01-23"]),
                    "job_id": ["kis_nasdaq_composite_daily", "kis_kospi_daily"],
                    "close": [0.0, -5.0],
                }
            ),
        ],
        ignore_index=True,
    )

    # 경계 케이스: 모든 KOSPI 날짜가 최초 NASDAQ 날짜 이하(valid_pos 전량 False) / KOSPI 부재
    kospi_before_us = pd.DataFrame(
        {
            "trade_date": list(nasdaq_dates) + list(pd.to_datetime(["2025-01-15", "2025-01-16"])),
            "job_id": ["kis_nasdaq_composite_daily"] * 3 + ["kis_kospi_daily"] * 2,
            "close": [100.0, 110.0, 121.0, 200.0, 205.0],
        }
    )
    nasdaq_only = base_market.loc[base_market["job_id"] == "kis_nasdaq_composite_daily"].copy()

    # 독립 손계산 오라클: 엄격 과거(t_US < t_KR) 직전 미국 거래일 로그수익률 - 당일 한국 로그수익률
    us_ret_jan17 = math.log(110.0 / 100.0)
    us_ret_jan21 = math.log(121.0 / 110.0)
    exp_jan20 = us_ret_jan17 - math.log(210.0 / 204.0)  # 미국 휴장일 -> 직전 미국 거래일(1/17) 매핑
    exp_jan21 = us_ret_jan17 - math.log(214.2 / 210.0)  # 동일일(1/21) 미국 종가 미사용 -> 직전(1/17) 매핑
    exp_jan22 = us_ret_jan21 - math.log(220.0 / 214.2)  # 다음날(1/22)에 비로소 1/21 미국 수익률 반영

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        base_out = compute_cross_domain_features({"market": base_market})
        reversed_out = compute_cross_domain_features(
            {"market": base_market.iloc[::-1].reset_index(drop=True)}
        )
        shocked_out = compute_cross_domain_features({"market": shocked_market})
        non_pos_out = compute_cross_domain_features({"market": non_pos_market})
        early_out = compute_cross_domain_features({"market": kospi_before_us})
        no_kospi_out = compute_cross_domain_features({"market": nasdaq_only})

    # 검증 (Assert) — 비동기 휴장일 손계산 일치, 역순 비정렬 입력 불변성, 선행 편향 0, 비양수 종가 경고 0건 격리
    pd.testing.assert_frame_equal(reversed_out, base_out)
    base_lag = _extract_feature_series(base_out, "nasdaq_kospi_lag_return_1d")
    assert set(base_out.loc[base_out["feature_id"] == "nasdaq_kospi_lag_return_1d", "category"]) == {
        "market_lag"
    }
    assert list(base_lag.index) == list(pd.to_datetime(["2025-01-20", "2025-01-21", "2025-01-22"]))
    np.testing.assert_allclose(base_lag.to_numpy(), [exp_jan20, exp_jan21, exp_jan22])

    non_pos_lag = _extract_feature_series(non_pos_out, "nasdaq_kospi_lag_return_1d")
    assert pd.Timestamp("2025-01-23") not in non_pos_lag.index
    pd.testing.assert_series_equal(non_pos_lag, base_lag)

    shocked_lag = _extract_feature_series(shocked_out, "nasdaq_kospi_lag_return_1d")
    assert shocked_lag.loc[pd.Timestamp("2025-01-20")] == pytest.approx(base_lag.loc[pd.Timestamp("2025-01-20")], abs=0.0)
    assert shocked_lag.loc[pd.Timestamp("2025-01-21")] == pytest.approx(base_lag.loc[pd.Timestamp("2025-01-21")], abs=0.0)
    assert shocked_lag.loc[pd.Timestamp("2025-01-22")] > base_lag.loc[pd.Timestamp("2025-01-22")]

    assert "nasdaq_kospi_lag_return_1d" not in set(early_out["feature_id"])
    assert "nasdaq_kospi_lag_return_1d" not in set(no_kospi_out["feature_id"])


# ==============================================================================
# 5. BTC-NASDAQ 20일 상관: 365일·휴장일 공통 거래일 선행 정렬 및 부족/비겹침 스킵
# ==============================================================================
def test_btc_nasdaq_correlation_20d_aligns_365d_calendar_and_handles_edge_cases() -> None:
    # 준비 (Arrange) — 35일 달력(주말 포함) BTC + 평일(휴장일 1일 제외) NASDAQ
    all_days = pd.date_range("2025-01-01", periods=35, freq="D")
    # 평일 중 2025-01-20(MLK 휴장일) 제외해 24개 미국 거래일 구성
    us_days = pd.DatetimeIndex([d for d in all_days if d.weekday() < 5 and d != pd.Timestamp("2025-01-20")])
    us_idx = np.arange(len(us_days), dtype=np.float64)
    nasdaq_close = 15_000.0 * (1.0 + 0.005 * us_idx + 0.04 * np.sin(0.55 * us_idx))
    nasdaq_map = dict(zip(us_days, nasdaq_close, strict=True))

    # 1) 완벽 동기 평일 BTC + 주말 급등락 노이즈 주입 -> 공통 거래일 선행 정렬 시 참 상관 1.0 복원 필수
    btc_sync_close = [
        nasdaq_map[d] * 500.0 if d in nasdaq_map else 9_000_000.0 * (1.5 if d.weekday() == 5 else 0.5)
        for d in all_days
    ]
    # 2) 비자명 상관계수 손계산 검증용 BTC 시계열
    btc_custom_on_us = 80_000_000.0 * (1.0 + 0.003 * us_idx + 0.03 * np.sin(0.55 * us_idx + 0.6))
    btc_custom_map = dict(zip(us_days, btc_custom_on_us, strict=True))
    btc_custom_close = [btc_custom_map.get(d, 70_000_000.0) for d in all_days]

    market_df = pd.DataFrame(
        {
            "trade_date": us_days,
            "job_id": ["kis_nasdaq_composite_daily"] * len(us_days),
            "close": nasdaq_close,
            "available_at": [d + pd.Timedelta(days=1, hours=6) for d in us_days],
        }
    )
    crypto_sync_df = pd.DataFrame(
        {
            "trade_date": all_days,
            "job_id": ["upbit_krw_btc_daily"] * len(all_days),
            "close": btc_sync_close,
            "available_at": [d + pd.Timedelta(days=1, hours=9) for d in all_days],
        }
    )
    # 마지막 공통 거래일에 NASDAQ 가용 시각이 지연된 경우 max(avail) 전파 검증
    nasdaq_delayed_avail = [d + pd.Timedelta(days=1, hours=6) for d in us_days]
    nasdaq_delayed_avail[-1] = us_days[-1] + pd.Timedelta(days=1, hours=12)
    market_delayed_df = market_df.assign(available_at=nasdaq_delayed_avail)
    crypto_custom_df = pd.DataFrame(
        {
            "trade_date": all_days,
            "job_id": ["upbit_krw_btc_daily"] * len(all_days),
            "close": btc_custom_close,
            "available_at": [d + pd.Timedelta(days=1, hours=9) for d in all_days],
        }
    )

    # 경계 케이스: 공통 거래일 부족(10일 < 21일), 완전 비겹침(주말 BTC vs 평일 NASDAQ)
    crypto_short_df = crypto_sync_df.iloc[:12].copy()
    weekend_only_days = pd.DatetimeIndex([d for d in all_days if d.weekday() >= 5])
    crypto_disjoint_df = pd.DataFrame(
        {"trade_date": weekend_only_days, "job_id": ["upbit_krw_btc_daily"] * len(weekend_only_days), "close": [80_000_000.0] * len(weekend_only_days)}
    )

    # 비자명 페어 마지막 시점 독립 상관계수 오라클
    nasdaq_lr = np.diff(np.log(nasdaq_close))
    btc_lr = np.diff(np.log(btc_custom_on_us))
    expected_last_corr = float(np.corrcoef(btc_lr[-20:], nasdaq_lr[-20:])[0, 1])

    # 실행 (Act)
    sync_out = compute_cross_domain_features({"market": market_df, "crypto": crypto_sync_df})
    custom_out = compute_cross_domain_features({"market": market_delayed_df, "crypto": crypto_custom_df})
    reversed_custom_out = compute_cross_domain_features(
        {
            "market": market_delayed_df.iloc[::-1].reset_index(drop=True),
            "crypto": crypto_custom_df.iloc[::-1].reset_index(drop=True),
        }
    )
    short_out = compute_cross_domain_features({"market": market_df, "crypto": crypto_short_df})
    disjoint_out = compute_cross_domain_features({"market": market_df, "crypto": crypto_disjoint_df})

    # 검증 (Assert) — 주말 노이즈 격리(참 상관 1.0 복원), max(avail) 전파, 비자명 상관 손계산, 부족/비겹침 안전 생략
    sync_corr = _extract_feature_series(sync_out, "btc_nasdaq_correlation_20d")
    sync_avail = _extract_feature_avail(sync_out, "btc_nasdaq_correlation_20d")
    assert set(sync_out.loc[sync_out["feature_id"] == "btc_nasdaq_correlation_20d", "category"]) == {
        "cross_correlation"
    }
    assert list(sync_corr.index) == list(us_days[20:])
    np.testing.assert_allclose(sync_corr.to_numpy(), np.ones(len(us_days) - 20), atol=1e-12)
    assert list(sync_avail) == [d + pd.Timedelta(days=1, hours=9) for d in us_days[20:]]

    pd.testing.assert_frame_equal(reversed_custom_out, custom_out)
    custom_corr = _extract_feature_series(custom_out, "btc_nasdaq_correlation_20d")
    custom_avail = _extract_feature_avail(custom_out, "btc_nasdaq_correlation_20d")
    assert custom_corr.iloc[-1] == pytest.approx(expected_last_corr, rel=1e-11, abs=1e-12)
    assert custom_avail.iloc[-2] == us_days[-2] + pd.Timedelta(days=1, hours=9)  # btc(09:00) > nasdaq(06:00)
    assert custom_avail.iloc[-1] == us_days[-1] + pd.Timedelta(days=1, hours=12)  # nasdaq 지연(12:00) > btc(09:00)

    assert "btc_nasdaq_correlation_20d" not in set(short_out["feature_id"])
    assert "btc_nasdaq_correlation_20d" not in set(disjoint_out["feature_id"])


# ==============================================================================
# 6. 공통 달력 피처 4종(월말 · 분기말 · 윤년 2월말 경계) · 혼합 날짜 · 빈 입력
# ==============================================================================
def test_calendar_features_boundaries_mixed_inputs_and_empty_domains() -> None:
    # 준비 (Arrange) — 평년/윤년 2월말·분기말·비분기말 경계일 및 비참조·무-job_id·None·무효 프레임 혼합
    boundary_dates = [
        "2024-02-26",  # 윤년: 29-26=3 -> 월말 아님(0.0)
        "2024-02-27",  # 윤년: 29-27=2 < 3 -> 월말(1.0), 분기말 아님(0.0)
        "2024/02/29 18:00:00",  # 윤년 2월 말일 혼합 포맷
        "2025-02-25",  # 평년: 28-25=3 -> 월말 아님(0.0)
        "2025-02-26",  # 평년: 28-26=2 < 3 -> 월말(1.0)
        "2025-03-28",  # 3월: 31-28=3 -> 월말·분기말 아님(0.0)
        "2025-03-29",  # 3월: 31-29=2 < 3 -> 월말·분기말(1.0)
        "2025-06-30",  # 2분기말(sin=0, cos=-1)
        "2025-09-30",  # 3분기말(sin=-1, cos=0)
        "2025-12-31",  # 4분기말(sin=0, cos=1)
    ]
    unreferenced_equity = pd.DataFrame(
        {
            "trade_date": boundary_dates[:7],
            "job_id": pd.Categorical(["equity_005930"] * 7),
            "close": [70_000.0] * 7,
        }
    )
    equity_backup = unreferenced_equity.copy(deep=True)
    no_job_id_frame = pd.DataFrame({"trade_date": boundary_dates[7:]})
    invalid_dates_frame = pd.DataFrame({"trade_date": ["invalid-date", None], "job_id": ["x", "y"]})
    no_date_col_frame = pd.DataFrame({"job_id": ["x"], "close": [100.0]})

    # 실행 (Act)
    out = compute_cross_domain_features(
        {
            "equity": unreferenced_equity,
            "calendar_only": no_job_id_frame,
            "invalid": invalid_dates_frame,
            "no_date": no_date_col_frame,
            "empty": pd.DataFrame(),
            "none_domain": None,  # type: ignore[dict-item]
        }
    )
    empty_out = compute_cross_domain_features(
        {"empty": pd.DataFrame(), "invalid": invalid_dates_frame, "none_domain": None}  # type: ignore[dict-item]
    )

    # 검증 (Assert) — 1) 10개 경계일 × 달력 4피처 = 40행 정확 산출, 비참조 프레임 원본 불변 및 경계값 오라클 일치
    pd.testing.assert_frame_equal(unreferenced_equity, equity_backup)
    assert len(out) == 40
    assert set(out["category"]) == {"calendar"}

    month_sin = _extract_feature_series(out, "month_sin")
    month_cos = _extract_feature_series(out, "month_cos")
    is_me = _extract_feature_series(out, "is_month_end")
    is_qe = _extract_feature_series(out, "is_quarter_end")

    # 윤년(2024) vs 평년(2025) 2월 말일 3일 창 경계
    assert is_me.loc[pd.Timestamp("2024-02-26")] == pytest.approx(0.0)
    assert is_me.loc[pd.Timestamp("2024-02-27")] == pytest.approx(1.0)
    assert is_me.loc[pd.Timestamp("2024-02-29")] == pytest.approx(1.0)
    assert is_qe.loc[pd.Timestamp("2024-02-29")] == pytest.approx(0.0)
    assert is_me.loc[pd.Timestamp("2025-02-25")] == pytest.approx(0.0)
    assert is_me.loc[pd.Timestamp("2025-02-26")] == pytest.approx(1.0)

    # 분기말 경계 및 삼각함수 주기성(3/6/9/12월)
    assert is_me.loc[pd.Timestamp("2025-03-28")] == pytest.approx(0.0)
    assert is_qe.loc[pd.Timestamp("2025-03-28")] == pytest.approx(0.0)
    assert is_me.loc[pd.Timestamp("2025-03-29")] == pytest.approx(1.0)
    assert is_qe.loc[pd.Timestamp("2025-03-29")] == pytest.approx(1.0)

    assert month_sin.loc[pd.Timestamp("2025-06-30")] == pytest.approx(math.sin(math.pi), abs=1e-12)
    assert month_cos.loc[pd.Timestamp("2025-06-30")] == pytest.approx(-1.0, abs=1e-12)
    assert is_qe.loc[pd.Timestamp("2025-06-30")] == pytest.approx(1.0)
    assert month_sin.loc[pd.Timestamp("2025-09-30")] == pytest.approx(-1.0, abs=1e-12)
    assert month_cos.loc[pd.Timestamp("2025-09-30")] == pytest.approx(0.0, abs=1e-12)
    assert is_qe.loc[pd.Timestamp("2025-09-30")] == pytest.approx(1.0)
    assert month_sin.loc[pd.Timestamp("2025-12-31")] == pytest.approx(0.0, abs=1e-12)
    assert month_cos.loc[pd.Timestamp("2025-12-31")] == pytest.approx(1.0, abs=1e-12)
    assert is_qe.loc[pd.Timestamp("2025-12-31")] == pytest.approx(1.0)

    # 2) 전 도메인 빈/무효 입력은 표준 5컬럼 빈 DataFrame 반환
    assert empty_out.empty
    assert tuple(empty_out.columns) == CROSS_DOMAIN_OUTPUT_COLS
    assert empty_out["trade_date"].dtype == np.dtype("datetime64[ns]")
    assert empty_out["available_at"].dtype == np.dtype("datetime64[ns]")
    assert empty_out["value"].dtype == np.dtype("float64")
    pd.testing.assert_series_equal(out["available_at"], out["trade_date"], check_names=False)


# ==============================================================================
# 7. 이종 시차 시장 엄격 인과 asof 매칭(kr_us_10y_spread · 한미 금리차 · NASDAQ-KOSPI)
# ==============================================================================
def test_cross_domain_causal_asof_alignment_for_cross_timezone_markets_and_zero_lookahead() -> None:
    # 준비 (Arrange) — 1) 선언적 kr_us_10y_spread(미국 휴장 NaN 포함)  2) 한미 금리차 20d  3) NASDAQ-KOSPI available_at 경로
    kr_dates = pd.to_datetime(["2025-01-16", "2025-01-17", "2025-01-20", "2025-01-21", "2025-01-22"])
    kr_avail = [d + pd.Timedelta(hours=16) for d in kr_dates]
    us_dates = pd.to_datetime(["2025-01-16", "2025-01-17", "2025-01-20", "2025-01-21"])
    us_avail = [d + pd.Timedelta(days=1, hours=6) for d in us_dates]

    # 2025-01-20 미국 국채는 공휴일 NaN -> drop_na_right=True로 직전 유효(01-17) 유지 검증
    kr_10y_vals = [3.10, 3.20, 3.25, 3.30, 3.35]
    us_10y_vals = [4.10, 4.30, np.nan, 4.50]

    # 동시 가용 경계(available_at_right == available_at_left) 검증용 지연 asia 우항(T-1 -> T 16:00 KST)
    same_ts_right_dates = pd.to_datetime(["2025-01-16", "2025-01-17", "2025-01-20", "2025-01-21"])
    same_ts_right_avail = [d + pd.Timedelta(hours=16) for d in kr_dates[1:]]  # 정확히 좌항 01-17~01-22 16:00과 동시 가용
    same_ts_right_vals = [1.00, 2.00, 3.00, 4.00]

    # 한미 기준금리 20일 모멘텀용 24거래일(asia T 16:00 vs global T+1 06:00)
    rate_dates = pd.bdate_range("2025-02-03", periods=24)
    rate_idx = np.arange(24, dtype=np.float64)
    bok_vals = 3.00 + 0.01 * rate_idx + 0.002 * (rate_idx**2)
    fed_vals = 4.50 - 0.02 * rate_idx

    macro_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "trade_date": kr_dates,
                    "job_id": ["ecos_kr_10y"] * len(kr_dates),
                    "value": kr_10y_vals,
                    "available_at": kr_avail,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": us_dates,
                    "job_id": ["fred_us_10y"] * len(us_dates),
                    "value": us_10y_vals,
                    "available_at": us_avail,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": same_ts_right_dates,
                    "job_id": ["ecos_lag1_asia_right"] * len(same_ts_right_dates),
                    "value": same_ts_right_vals,
                    "available_at": same_ts_right_avail,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": us_dates,
                    "job_id": ["fred_all_nan"] * len(us_dates),
                    "value": [np.nan] * len(us_dates),
                    "available_at": us_avail,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2025-01-22"]),
                    "job_id": ["fred_late_only"],
                    "value": [4.90],
                    "available_at": [pd.Timestamp("2025-01-23 06:00:00")],
                }
            ),
            # trade_date 순서(01-16 < 01-17 < 01-20)와 available_at 순서(01-18 < 01-21 < 01-22)가 역전된 지연/수정 공표 우항
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2025-01-16", "2025-01-17", "2025-01-20"]),
                    "job_id": ["fred_out_of_order_avail"] * 3,
                    "value": [10.0, 20.0, 30.0],
                    "available_at": pd.to_datetime(
                        ["2025-01-21 06:00:00", "2025-01-18 06:00:00", "2025-01-22 06:00:00"]
                    ),
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": rate_dates,
                    "job_id": ["ecos_bok_base_rate_daily"] * len(rate_dates),
                    "value": bok_vals,
                    "available_at": [d + pd.Timedelta(hours=16) for d in rate_dates],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": rate_dates,
                    "job_id": ["fred_us_base_rate_daily"] * len(rate_dates),
                    "value": fed_vals,
                    "available_at": [d + pd.Timedelta(days=1, hours=6) for d in rate_dates],
                }
            ),
        ],
        ignore_index=True,
    )

    # NASDAQ-KOSPI available_at 보유 인과 매핑용 시세:
    # 미국 01-20 휴장 + 유효 수익률 이후 중반 날짜(01-22)에 결측 종가(available_at 유효) 배치해 drop_na_right=False 검증
    nasdaq_dates = pd.to_datetime(["2025-01-16", "2025-01-17", "2025-01-21", "2025-01-22"])
    nasdaq_closes = [100.0, 110.0, 121.0, np.nan]
    kospi_dates = pd.to_datetime(
        ["2025-01-16", "2025-01-17", "2025-01-20", "2025-01-21", "2025-01-22", "2025-01-23"]
    )
    kospi_closes = [200.0, 204.0, 210.0, 214.2, 220.0, 224.4]
    market_df = pd.DataFrame(
        {
            "trade_date": list(nasdaq_dates) + list(kospi_dates),
            "job_id": ["kis_nasdaq_composite_daily"] * len(nasdaq_dates)
            + ["kis_kospi_daily"] * len(kospi_dates),
            "close": nasdaq_closes + kospi_closes,
            "available_at": [d + pd.Timedelta(days=1, hours=6) for d in nasdaq_dates]
            + [d + pd.Timedelta(hours=16) for d in kospi_dates],
        }
    )

    # 반사실 변조 입력: 당일 01-21 미국 10Y·NASDAQ 및 마지막 날 fed 금리를 극단값으로 충격
    shocked_macro = macro_df.copy()
    shocked_macro.loc[
        (shocked_macro["job_id"] == "fred_us_10y")
        & (shocked_macro["trade_date"] == pd.Timestamp("2025-01-21")),
        "value",
    ] = 500.0
    shocked_macro.loc[
        (shocked_macro["job_id"] == "fred_us_base_rate_daily")
        & (shocked_macro["trade_date"] == rate_dates[-1]),
        "value",
    ] = 999.0
    shocked_market = market_df.copy()
    shocked_market.loc[
        (shocked_market["job_id"] == "kis_nasdaq_composite_daily")
        & (shocked_market["trade_date"] == pd.Timestamp("2025-01-21")),
        "close",
    ] = 1_210.0

    indicators = {
        "kr_us_10y_spread": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="ecos_kr_10y",
            left_col="value",
            right_job="fred_us_10y",
            right_col="value",
        ),
        "kr_same_timestamp_lag_spread": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="ecos_kr_10y",
            left_col="value",
            right_job="ecos_lag1_asia_right",
            right_col="value",
        ),
        "kr_vs_all_nan_us": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="ecos_kr_10y",
            left_col="value",
            right_job="fred_all_nan",
            right_col="value",
        ),
        "kr_vs_late_us": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="ecos_kr_10y",
            left_col="value",
            right_job="fred_late_only",
            right_col="value",
        ),
        "kr_vs_out_of_order_avail_us": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="ecos_kr_10y",
            left_col="value",
            right_job="fred_out_of_order_avail",
            right_col="value",
        ),
    }

    # 독립 손계산 오라클
    exp_kr_us_dates = pd.to_datetime(["2025-01-17", "2025-01-20", "2025-01-21", "2025-01-22"])
    exp_kr_us_vals = [
        3.20 - 4.10,  # 01-17 KR(16:00) - 01-16 US(01-17 06:00)
        3.25 - 4.30,  # 01-20 KR(16:00) - 01-17 US(01-18 06:00)
        3.30 - 4.30,  # 01-21 KR(16:00) - 01-20 US가 NaN이므로 직전 유효 01-17 US 유지
        3.35 - 4.50,  # 01-22 KR(16:00) - 01-21 US(01-22 06:00)
    ]
    exp_same_ts_vals = [
        3.20 - 1.00,  # 01-17 16:00 == right 01-16(avail 01-17 16:00) 동시 가용 경계 매칭
        3.25 - 2.00,  # 01-20 16:00 == right 01-17(avail 01-20 16:00)
        3.30 - 3.00,  # 01-21 16:00 == right 01-20(avail 01-21 16:00)
        3.35 - 4.00,  # 01-22 16:00 == right 01-21(avail 01-22 16:00)
    ]
    # available_at 정렬 후 [(01-18 06:00, 20.0), (01-21 06:00, 10.0), (01-22 06:00, 30.0)] 기준 엄격 인과 매핑
    exp_ooo_dates = pd.to_datetime(["2025-01-20", "2025-01-21", "2025-01-22"])
    exp_ooo_vals = [
        3.25 - 20.0,  # 01-20 16:00 -> avail 01-18 06:00 (20.0)
        3.30 - 10.0,  # 01-21 16:00 -> avail 01-21 06:00 (10.0, trade_date=01-16 지연 공표)
        3.35 - 30.0,  # 01-22 16:00 -> avail 01-22 06:00 (30.0)
    ]
    causal_rate_spread = np.array([bok_vals[i] - fed_vals[i - 1] for i in range(1, 24)])
    exp_rate_mom = causal_rate_spread[20:] - causal_rate_spread[:3]

    us_ret_17 = math.log(110.0 / 100.0)
    us_ret_21 = math.log(121.0 / 110.0)
    exp_lag_vals = [
        us_ret_17 - math.log(210.0 / 204.0),  # 01-20 KR - 01-17 US
        us_ret_17 - math.log(214.2 / 210.0),  # 01-21 KR - 01-17 US(당일 US 미사용)
        us_ret_21 - math.log(220.0 / 214.2),  # 01-22 KR - 01-21 US
    ]

    # 실행 (Act)
    out = compute_cross_domain_features({"macro": macro_df, "market": market_df}, indicators=indicators)
    shocked_out = compute_cross_domain_features(
        {"macro": shocked_macro, "market": shocked_market}, indicators=indicators
    )

    # 검증 (Assert) — 1) kr_us_10y_spread 및 동시 가용 경계(avail_right == avail_left) 손계산·반사실 불변
    kr_us = _extract_feature_series(out, "kr_us_10y_spread")
    kr_us_avail = _extract_feature_avail(out, "kr_us_10y_spread")
    assert list(kr_us.index) == list(exp_kr_us_dates)
    np.testing.assert_allclose(kr_us.to_numpy(), exp_kr_us_vals)
    assert list(kr_us_avail) == [d + pd.Timedelta(hours=16) for d in exp_kr_us_dates]

    same_ts = _extract_feature_series(out, "kr_same_timestamp_lag_spread")
    same_ts_avail = _extract_feature_avail(out, "kr_same_timestamp_lag_spread")
    assert list(same_ts.index) == list(exp_kr_us_dates)
    np.testing.assert_allclose(same_ts.to_numpy(), exp_same_ts_vals)
    assert list(same_ts_avail) == [d + pd.Timedelta(hours=16) for d in exp_kr_us_dates]

    shocked_kr_us = _extract_feature_series(shocked_out, "kr_us_10y_spread")
    assert shocked_kr_us.loc[pd.Timestamp("2025-01-21")] == pytest.approx(
        kr_us.loc[pd.Timestamp("2025-01-21")], abs=0.0
    )
    assert shocked_kr_us.loc[pd.Timestamp("2025-01-22")] == pytest.approx(3.35 - 500.0)
    assert "kr_vs_all_nan_us" not in set(out["feature_id"])
    assert "kr_vs_late_us" not in set(out["feature_id"])

    # trade_date vs available_at 역전 우항: np.argsort 기반 값 동반 재배열 인과 매핑 오라클 검증
    ooo_spread = _extract_feature_series(out, "kr_vs_out_of_order_avail_us")
    ooo_avail = _extract_feature_avail(out, "kr_vs_out_of_order_avail_us")
    assert list(ooo_spread.index) == list(exp_ooo_dates)
    np.testing.assert_allclose(ooo_spread.to_numpy(), exp_ooo_vals)
    assert list(ooo_avail) == [d + pd.Timedelta(hours=16) for d in exp_ooo_dates]

    # 2) korea_us_rate_diff_momentum_20d 엄격 인과 asof 손계산·반사실 불변·available_at 전파
    rate_mom = _extract_feature_series(out, "korea_us_rate_diff_momentum_20d")
    rate_mom_avail = _extract_feature_avail(out, "korea_us_rate_diff_momentum_20d")
    assert list(rate_mom.index) == list(rate_dates[21:])
    np.testing.assert_allclose(rate_mom.to_numpy(), exp_rate_mom)
    assert list(rate_mom_avail) == [d + pd.Timedelta(hours=16) for d in rate_dates[21:]]
    shocked_rate_mom = _extract_feature_series(shocked_out, "korea_us_rate_diff_momentum_20d")
    pd.testing.assert_series_equal(shocked_rate_mom, rate_mom)

    # 3) nasdaq_kospi_lag_return_1d available_at 인과 경로 손계산·반사실 불변·중반 결측 시 과거 수익률 오염 차단(drop_na_right=False)
    lag_s = _extract_feature_series(out, "nasdaq_kospi_lag_return_1d")
    lag_avail = _extract_feature_avail(out, "nasdaq_kospi_lag_return_1d")
    exp_lag_dates = pd.to_datetime(["2025-01-20", "2025-01-21", "2025-01-22"])
    assert list(lag_s.index) == list(exp_lag_dates)
    assert pd.Timestamp("2025-01-23") not in lag_s.index  # 01-22 결측 종가(avail 유효) -> 01-23 제외(01-21 수익률 재사용 금지)
    np.testing.assert_allclose(lag_s.to_numpy(), exp_lag_vals)
    assert list(lag_avail) == [d + pd.Timedelta(hours=16) for d in exp_lag_dates]

    shocked_lag = _extract_feature_series(shocked_out, "nasdaq_kospi_lag_return_1d")
    assert shocked_lag.loc[pd.Timestamp("2025-01-21")] == pytest.approx(
        lag_s.loc[pd.Timestamp("2025-01-21")], abs=0.0
    )
    assert shocked_lag.loc[pd.Timestamp("2025-01-22")] > lag_s.loc[pd.Timestamp("2025-01-22")]


# ==============================================================================
# 8. 공통 trade_date 미존재 이종 시차 asof vs 동일 시차 차단 · 1:1 max(avail) 전파
# ==============================================================================
def test_cross_domain_disjoint_dates_asof_vs_same_lag_blocking_and_max_avail_propagation() -> None:
    # 준비 (Arrange) — 공통 날짜 부재 3조합(단기 KR/US, 토요일 월간 vs 평일 일간, 동일 시차 불일치) + 동일 시차 1:1 max(avail)
    macro_df = pd.concat(
        [
            # A) 단기 KR/US: KR 04-02(avail 04-02 16:00, lag 16h) vs US 04-01(avail 04-02 06:00, lag 30h)
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2026-04-02")],
                    "job_id": ["short_kr"],
                    "value": [3.50],
                    "available_at": [pd.Timestamp("2026-04-02 16:00:00")],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2026-04-01")],
                    "job_id": ["short_us"],
                    "value": [4.20],
                    "available_at": [pd.Timestamp("2026-04-02 06:00:00")],
                }
            ),
            # B) 동일 시차 불일치 날짜: KR_B 04-01(avail 04-01 16:00, lag 16h) -> short_kr(lag 16h)와 시차 동일 -> 차단 필수
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2026-04-01")],
                    "job_id": ["same_lag_kr_prev"],
                    "value": [3.10],
                    "available_at": [pd.Timestamp("2026-04-01 16:00:00")],
                }
            ),
            # C) 토요일 말일 월간(2026-02-28 토, avail 03-15 09:00) vs 평일 일간(2026-05-15 금, avail 05-15 16:00)
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2026-05-15")],
                    "job_id": ["daily_kr_rate"],
                    "value": [3.40],
                    "available_at": [pd.Timestamp("2026-05-15 16:00:00")],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": [pd.Timestamp("2026-02-28")],
                    "job_id": ["monthly_sat_cpi"],
                    "value": [2.10],
                    "available_at": [pd.Timestamp("2026-03-15 09:00:00")],
                }
            ),
            # D) 동일 시차 1:1 매칭(us_yield_spread_10y_2y) + 한쪽 NaT/미보유 available_at 폴백 경로
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2026-04-06", "2026-04-07", "2026-04-08"]),
                    "job_id": ["us_10y_same_lag"] * 3,
                    "value": [4.50, 4.60, 4.70],
                    "available_at": [
                        pd.Timestamp("2026-04-07 07:00:00"),  # left > right -> left(07:00) 선택
                        pd.Timestamp("2026-04-08 06:00:00"),  # left == right -> 06:00
                        pd.NaT,  # left NaT -> right(06:00) 보존
                    ],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2026-04-06", "2026-04-07", "2026-04-08"]),
                    "job_id": ["us_2y_same_lag"] * 3,
                    "value": [4.00, 4.05, 4.10],
                    "available_at": [
                        pd.Timestamp("2026-04-07 06:00:00"),
                        pd.Timestamp("2026-04-08 06:00:00"),
                        pd.Timestamp("2026-04-09 06:00:00"),
                    ],
                }
            ),
            # 전량 NaT available_at(3거래일) -> _lookup_domain_series에서 avail_series=None 정규화 및 부분 NaT trade_date 폴백 검증
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2026-04-06", "2026-04-07", "2026-04-08"]),
                    "job_id": ["all_nat_avail_job"] * 3,
                    "value": [1.00, 1.00, 1.00],
                    "available_at": [pd.NaT, pd.NaT, pd.NaT],
                }
            ),
            # 엇갈린 NaN으로 aligned_left - aligned_right가 전량 NaN -> spread.empty 분기 검증
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2026-04-06", "2026-04-07"]),
                    "job_id": ["fred_us_treasury_10y_daily"] * 2,
                    "value": [4.50, np.nan],
                    "available_at": [
                        pd.Timestamp("2026-04-07 06:00:00"),
                        pd.Timestamp("2026-04-08 06:00:00"),
                    ],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.to_datetime(["2026-04-06", "2026-04-07"]),
                    "job_id": ["fred_us_treasury_2y_daily"] * 2,
                    "value": [np.nan, 4.00],
                    "available_at": [
                        pd.Timestamp("2026-04-07 06:00:00"),
                        pd.Timestamp("2026-04-08 06:00:00"),
                    ],
                }
            ),
        ],
        ignore_index=True,
    )

    indicators = {
        "disjoint_kr_us_spread": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="short_kr",
            left_col="value",
            right_job="short_us",
            right_col="value",
        ),
        "disjoint_same_lag_blocked": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="short_kr",
            left_col="value",
            right_job="same_lag_kr_prev",
            right_col="value",
        ),
        "disjoint_daily_vs_sat_monthly": _make_indicator(
            category="real_rate",
            operation="spread",
            left_job="daily_kr_rate",
            left_col="value",
            right_job="monthly_sat_cpi",
            right_col="value",
        ),
        "us_yield_spread_10y_2y": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="us_10y_same_lag",
            left_col="value",
            right_job="us_2y_same_lag",
            right_col="value",
        ),
        "left_avail_none_spread": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="all_nat_avail_job",
            left_col="value",
            right_job="us_10y_same_lag",
            right_col="value",
        ),
        "right_avail_none_spread": _make_indicator(
            category="yield_spread",
            operation="spread",
            left_job="us_10y_same_lag",
            left_col="value",
            right_job="all_nat_avail_job",
            right_col="value",
        ),
    }

    # 실행 (Act)
    out = compute_cross_domain_features({"macro": macro_df}, indicators=indicators)

    # 검증 (Assert) — 이종 시차 공통 날짜 부재 시 asof 발동, 동일 시차 불일치 날짜 차단, 1:1 max(avail) 전파
    disjoint_kr_us = _extract_feature_series(out, "disjoint_kr_us_spread")
    assert list(disjoint_kr_us.index) == [pd.Timestamp("2026-04-02")]
    assert disjoint_kr_us.iloc[0] == pytest.approx(3.50 - 4.20)
    assert _extract_feature_avail(out, "disjoint_kr_us_spread").iloc[0] == pd.Timestamp(
        "2026-04-02 16:00:00"
    )

    disjoint_monthly = _extract_feature_series(out, "disjoint_daily_vs_sat_monthly")
    assert list(disjoint_monthly.index) == [pd.Timestamp("2026-05-15")]
    assert disjoint_monthly.iloc[0] == pytest.approx(3.40 - 2.10)
    assert _extract_feature_avail(out, "disjoint_daily_vs_sat_monthly").iloc[0] == pd.Timestamp(
        "2026-05-15 16:00:00"
    )

    assert "disjoint_same_lag_blocked" not in set(out["feature_id"])
    assert "us_yield_spread_change_20d" not in set(out["feature_id"])

    us_spread = _extract_feature_series(out, "us_yield_spread_10y_2y")
    us_spread_avail = _extract_feature_avail(out, "us_yield_spread_10y_2y")
    np.testing.assert_allclose(us_spread.to_numpy(), [0.50, 0.55, 0.60])
    assert list(us_spread_avail) == list(
        pd.to_datetime(["2026-04-07 07:00:00", "2026-04-08 06:00:00", "2026-04-09 06:00:00"])
    )

    # 한쪽 avail None + 타측 부분 NaT 셀(04-08) -> _build_long_feature_frame에서 trade_date 자정(04-08 00:00) 폴백 검증
    expected_partial_fallback_avail = list(
        pd.to_datetime(["2026-04-07 07:00:00", "2026-04-08 06:00:00", "2026-04-08 00:00:00"])
    )
    assert list(_extract_feature_avail(out, "left_avail_none_spread")) == expected_partial_fallback_avail
    assert list(_extract_feature_avail(out, "right_avail_none_spread")) == expected_partial_fallback_avail


# ==============================================================================
# 9. 달력 축 3단계 우선순위 (kis_kospi_daily -> 비-crypto -> 전체 합집합 폴백)
# ==============================================================================
def test_cross_domain_calendar_axis_three_tier_priority() -> None:
    # 준비 (Arrange) — 서로 다른 거래일 축을 가진 KOSPI, NASDAQ, equity, crypto 프레임
    kospi_dates = pd.to_datetime(["2026-05-04", "2026-05-05"])
    nasdaq_dates = pd.to_datetime(["2026-05-04", "2026-05-05", "2026-05-06"])
    equity_dates = pd.to_datetime(["2026-05-07"])
    crypto_dates = pd.to_datetime(["2026-05-09", "2026-05-10"])  # 주말(토·일)

    market_with_kospi = pd.DataFrame(
        {
            "trade_date": list(kospi_dates) + list(nasdaq_dates),
            "job_id": ["kis_kospi_daily"] * 2 + ["kis_nasdaq_composite_daily"] * 3,
            "close": [2500.0, 2510.0, 16000.0, 16100.0, 16200.0],
        }
    )
    equity_df = pd.DataFrame(
        {"trade_date": equity_dates, "job_id": ["kis_005930_daily"], "close": [70000.0]}
    )
    crypto_df = pd.DataFrame(
        {
            "trade_date": crypto_dates,
            "job_id": ["upbit_krw_btc_daily"] * 2,
            "close": [90000.0, 91000.0],
        }
    )

    # 실행 (Act) — 1순위(KOSPI 존재), 2순위(KOSPI 부재 + 비-crypto 존재), 3순위(crypto 단독)
    tier1_out = compute_cross_domain_features(
        {"market": market_with_kospi, "equity": equity_df, "crypto": crypto_df}
    )
    tier2_out = compute_cross_domain_features({"equity": equity_df, "crypto": crypto_df})
    tier3_out = compute_cross_domain_features({"crypto": crypto_df})

    # 검증 (Assert) — 각 우선순위 단계별 달력 거래일 축 및 available_at == trade_date(자정) 일치
    tier1_cal = tier1_out.loc[tier1_out["feature_id"] == "month_sin"]
    tier2_cal = tier2_out.loc[tier2_out["feature_id"] == "month_sin"]
    tier3_cal = tier3_out.loc[tier3_out["feature_id"] == "month_sin"]

    assert list(tier1_cal["trade_date"]) == list(kospi_dates)
    assert list(tier2_cal["trade_date"]) == list(equity_dates)
    assert list(tier3_cal["trade_date"]) == list(crypto_dates)
    for cal_df in (tier1_cal, tier2_cal, tier3_cal):
        pd.testing.assert_series_equal(
            cal_df["available_at"].reset_index(drop=True),
            cal_df["trade_date"].reset_index(drop=True),
            check_names=False,
        )


# ==============================================================================
# 10. 국내 투자자별 수급 누적 12종(5일·20일) 손계산 · 음수 보존 · 결측 비리셋 · 경계
# ==============================================================================
def test_investor_flow_cumulative_12_features_hand_calc_missing_gap_avail_and_edge_cases() -> None:
    # 준비 (Arrange) — 수급 원천 6종(중간 결측 NaN/Inf 및 음수 순매도 포함) + 길이 미달 경계 2종 + 반사실 충격
    dates_23 = pd.bdate_range("2025-03-03", periods=23)
    # 대표 원천(kis_flow_kospi_foreign_daily): 23일 중 idx 3(NaN), idx 11(inf) 결측 -> 유효 관측 21개, 음수 순매도 다수 포함
    foreign_raw: list[float] = [
        -120.0,
        -80.0,
        50.0,
        np.nan,
        -200.0,
        -50.0,
        30.0,
        -40.0,
        -60.0,
        10.0,
        -90.0,
        np.inf,
        20.0,
        -15.0,
        -25.0,
        40.0,
        -35.0,
        -10.0,
        -45.0,
        25.0,
        -55.0,
        -30.0,
        60.0,
    ]
    valid_mask = [math.isfinite(x) for x in foreign_raw]
    valid_dates = [d for d, ok in zip(dates_23, valid_mask, strict=True) if ok]
    valid_vals = np.array([x for x, ok in zip(foreign_raw, valid_mask, strict=True) if ok], dtype=np.float64)

    # 독립 손계산 오라클: 유효 관측치(21개) 기준 5일·20일 누적합
    exp_cum5_dates = valid_dates[4:]
    exp_cum5_vals = np.array([float(np.sum(valid_vals[i - 4 : i + 1])) for i in range(4, len(valid_vals))])
    exp_cum20_dates = valid_dates[19:]
    exp_cum20_vals = np.array([float(np.sum(valid_vals[i - 19 : i + 1])) for i in range(19, len(valid_vals))])

    # 나머지 5개 수급 원천(각 21거래일) 구성 — 일부는 available_at 생략해 trade_date 자정 폴백도 동시 검증
    other_source_specs = (
        ("kis_flow_kospi_institution_daily", "flow_kospi_institution_cum_5d", "flow_kospi_institution_cum_20d"),
        ("kis_flow_kospi_individual_daily", "flow_kospi_individual_cum_5d", "flow_kospi_individual_cum_20d"),
        ("kis_flow_kosdaq_foreign_daily", "flow_kosdaq_foreign_cum_5d", "flow_kosdaq_foreign_cum_20d"),
        ("kis_flow_kosdaq_institution_daily", "flow_kosdaq_institution_cum_5d", "flow_kosdaq_institution_cum_20d"),
        ("kis_flow_kosdaq_individual_daily", "flow_kosdaq_individual_cum_5d", "flow_kosdaq_individual_cum_20d"),
    )
    flow_parts = [
        pd.DataFrame(
            {
                "trade_date": dates_23,
                "job_id": ["kis_flow_kospi_foreign_daily"] * len(dates_23),
                "value": foreign_raw,
                "available_at": [d + pd.Timedelta(hours=16) for d in dates_23],
            }
        )
    ]
    other_expected_finals: dict[str, tuple[int, float]] = {}
    for idx_src, (job_id, feat_5d, feat_20d) in enumerate(other_source_specs, start=1):
        sign = -1.0 if idx_src % 2 == 1 else 1.0
        vals = sign * (10.0 * idx_src + np.arange(21, dtype=np.float64))
        other_expected_finals[feat_5d] = (17, float(np.sum(vals[-5:])))
        other_expected_finals[feat_20d] = (2, float(np.sum(vals[-20:])))
        frame_data: dict[str, object] = {
            "trade_date": dates_23[:21],
            "job_id": [job_id] * 21,
            "value": vals,
        }
        if idx_src <= 3:
            frame_data["available_at"] = [d + pd.Timedelta(hours=16) for d in dates_23[:21]]
        flow_parts.append(pd.DataFrame(frame_data))

    full_market_df = pd.concat(flow_parts, ignore_index=True)
    backup = full_market_df.copy(deep=True)

    # 경계 4종(len < window 등호 경계 4/5 및 19/20 완전 검증)
    exact_5_vals = np.array([-10.0, 5.0, -20.0, 15.0, -30.0], dtype=np.float64)
    exact_5_df = pd.DataFrame(
        {
            "trade_date": dates_23[:5],
            "job_id": ["kis_flow_kospi_foreign_daily"] * 5,
            "value": exact_5_vals,
        }
    )
    exact_20_vals = -np.arange(1, 21, dtype=np.float64)
    exact_20_df = pd.DataFrame(
        {
            "trade_date": dates_23[:20],
            "job_id": ["kis_flow_kospi_foreign_daily"] * 20,
            "value": exact_20_vals,
        }
    )
    short_19_df = pd.DataFrame(
        {
            "trade_date": dates_23[:19],
            "job_id": ["kis_flow_kospi_foreign_daily"] * 19,
            "value": np.full(19, -10.0),
        }
    )
    too_short_df = pd.DataFrame(
        {
            "trade_date": dates_23[:7],
            "job_id": ["kis_flow_kospi_foreign_daily"] * 7,
            "value": [10.0, np.nan, -5.0, np.nan, 20.0, np.nan, -15.0],
        }
    )

    # 반사실 충격: 마지막 날(dates_23[-1]) 외국인 수급을 극단값으로 변조
    shocked_df = full_market_df.copy(deep=True)
    shocked_df.loc[
        (shocked_df["job_id"] == "kis_flow_kospi_foreign_daily")
        & (shocked_df["trade_date"] == dates_23[-1]),
        "value",
    ] = 1_000_000.0

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = compute_cross_domain_features({"market": full_market_df})
        exact_5_out = compute_cross_domain_features({"market": exact_5_df})
        exact_20_out = compute_cross_domain_features({"market": exact_20_df})
        short_19_out = compute_cross_domain_features({"market": short_19_df})
        too_short_out = compute_cross_domain_features({"market": too_short_df})
        shocked_out = compute_cross_domain_features({"market": shocked_df})

    # 검증 (Assert) — 입력 불변, 12종 전체 스키마/카테고리, 손계산·음수 보존·결측 비리셋·available_at·경계·인과성
    pd.testing.assert_frame_equal(full_market_df, backup)
    expected_flow_ids = {spec[0] for spec in INVESTOR_FLOW_CUM_SPECS}
    flow_rows = out.loc[out["category"] == "investor_flow"]
    assert set(flow_rows["feature_id"]) == expected_flow_ids
    assert len(expected_flow_ids) == 12

    cum5 = _extract_feature_series(out, "flow_kospi_foreign_cum_5d")
    cum20 = _extract_feature_series(out, "flow_kospi_foreign_cum_20d")
    # 중간 결측일(idx 3, 11)은 출력에 미포함되며, 롤링 리셋 없이 유한 관측 기준 누적합 일치
    assert dates_23[3] not in cum5.index and dates_23[11] not in cum5.index
    assert list(cum5.index) == list(exp_cum5_dates)
    np.testing.assert_allclose(cum5.to_numpy(), exp_cum5_vals, rtol=1e-12)
    assert list(cum20.index) == list(exp_cum20_dates)
    np.testing.assert_allclose(cum20.to_numpy(), exp_cum20_vals, rtol=1e-12)
    # 음수 순매도 누적합 보존 검증
    assert cum5.iloc[0] == pytest.approx(-400.0)
    assert cum20.iloc[0] < 0.0

    # available_at KST 16:00 전파 및 미보유 원천 trade_date 자정 폴백 검증
    assert list(_extract_feature_avail(out, "flow_kospi_foreign_cum_5d")) == [
        d + pd.Timedelta(hours=16) for d in exp_cum5_dates
    ]
    assert list(_extract_feature_avail(out, "flow_kospi_foreign_cum_20d")) == [
        d + pd.Timedelta(hours=16) for d in exp_cum20_dates
    ]
    fallback_avail = _extract_feature_avail(out, "flow_kosdaq_individual_cum_5d")
    assert list(fallback_avail) == list(fallback_avail.index)

    # 나머지 5개 수급 원천(10개 파생 피처) 최종 시점 손계산 누적합·행 수·부호 직접 단언
    for feat_id, (exp_len, exp_last_val) in other_expected_finals.items():
        feat_series = _extract_feature_series(out, feat_id)
        assert len(feat_series) == exp_len, feat_id
        assert feat_series.iloc[-1] == pytest.approx(exp_last_val, rel=1e-12), feat_id
        assert (feat_series.iloc[-1] < 0.0) == (exp_last_val < 0.0), feat_id

    # 등호 경계(유효 5행 vs 4행, 유효 20행 vs 19행) 검증
    exact_5_cum5 = _extract_feature_series(exact_5_out, "flow_kospi_foreign_cum_5d")
    assert len(exact_5_cum5) == 1
    assert exact_5_cum5.iloc[0] == pytest.approx(float(np.sum(exact_5_vals)), rel=1e-12)
    assert "flow_kospi_foreign_cum_20d" not in set(exact_5_out["feature_id"])

    exact_20_cum5 = _extract_feature_series(exact_20_out, "flow_kospi_foreign_cum_5d")
    exact_20_cum20 = _extract_feature_series(exact_20_out, "flow_kospi_foreign_cum_20d")
    assert len(exact_20_cum5) == 16
    assert exact_20_cum5.iloc[-1] == pytest.approx(float(np.sum(exact_20_vals[-5:])), rel=1e-12)
    assert len(exact_20_cum20) == 1
    assert exact_20_cum20.iloc[0] == pytest.approx(float(np.sum(exact_20_vals)), rel=1e-12)

    short_19_ids = set(short_19_out["feature_id"])
    assert "flow_kospi_foreign_cum_5d" in short_19_ids
    assert "flow_kospi_foreign_cum_20d" not in short_19_ids
    assert len(_extract_feature_series(short_19_out, "flow_kospi_foreign_cum_5d")) == 15
    assert set(too_short_out.loc[too_short_out["category"] == "investor_flow", "feature_id"]) == set()

    # 반사실 인과성: 마지막 거래일 충격이 이전 시점 누적합에 전혀 누수되지 않음
    shocked_cum5 = _extract_feature_series(shocked_out, "flow_kospi_foreign_cum_5d")
    shocked_cum20 = _extract_feature_series(shocked_out, "flow_kospi_foreign_cum_20d")
    pd.testing.assert_series_equal(shocked_cum5.iloc[:-1], cum5.iloc[:-1])
    pd.testing.assert_series_equal(shocked_cum20.iloc[:-1], cum20.iloc[:-1])
    assert shocked_cum5.iloc[-1] > cum5.iloc[-1]
    assert shocked_cum20.iloc[-1] > cum20.iloc[-1]
