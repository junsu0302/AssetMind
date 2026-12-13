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
    compute_cross_domain_features,
)


# ==============================================================================
# Helper Builders
# ==============================================================================
def _extract_feature_series(out: pd.DataFrame, feature_id: str) -> pd.Series:
    """4컬럼 Long 출력에서 특정 feature_id의 trade_date 인덱스 시리즈를 추출한다."""
    sub = out.loc[out["feature_id"] == feature_id]
    return sub.set_index("trade_date")["value"]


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

    # 검증 (Assert) — 입력 원본 불변, 4컬럼 스키마·정렬·비유한 제거, 3종 연산 손계산 및 미지원 연산 Fail-Fast
    pd.testing.assert_frame_equal(macro_df, macro_backup)
    pd.testing.assert_frame_equal(market_df, market_backup)
    assert tuple(out.columns) == CROSS_DOMAIN_OUTPUT_COLS
    assert out["trade_date"].dtype == np.dtype("datetime64[ns]")
    assert out["value"].dtype == np.dtype("float64")
    assert out["value"].notna().all() and np.isfinite(out["value"]).all()
    expected_sorted = out.sort_values(["trade_date", "feature_id"], kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(out, expected_sorted)

    # spread: 음수(-1.0)·0.0 보존, NaN·Inf 날짜 제거
    spread_s = _extract_feature_series(out, "rate_spread")
    assert list(spread_s.index) == list(dates[:3])
    np.testing.assert_allclose(spread_s.to_numpy(), [-1.0, 0.0, 1.5])
    # 캐시 재사용 역방향 spread 일치 검증
    rev_spread_s = _extract_feature_series(out, "rate_spread_cached")
    np.testing.assert_allclose(rev_spread_s.to_numpy(), [1.0, 0.0, -1.5])

    # ratio_minus_one: 우항(close <= 0, 1e-12) 및 좌항(futures_prev_open <= 0, 5~6행) 격리 후 정상 2건만 산출
    basis_s = _extract_feature_series(out, "fut_basis")
    assert list(basis_s.index) == [market_dates[0], market_dates[4]]
    np.testing.assert_allclose(basis_s.to_numpy(), [0.05, 0.25])

    # intraday_range: high==low(0.0) 보존, open<=1e-8 및 high<low 역전 시세 제거
    range_s = _extract_feature_series(out, "fut_range")
    assert list(range_s.index) == [
        market_dates[0],
        market_dates[1],
        market_dates[4],
        market_dates[5],
        market_dates[6],
    ]
    np.testing.assert_allclose(range_s.to_numpy(), [0.2, 0.0, 0.2, 0.2, 0.2])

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

    # 한국·미국 단독 개장일(비겹침 날짜)을 1일씩 삽입해 공통 거래일 선행 정렬(common_idx) vs outer 차감을 구분
    kr_only_date = pd.Timestamp("2025-01-11")
    us_only_date = pd.Timestamp("2025-01-18")
    macro_primary = pd.DataFrame(
        {
            "trade_date": (
                list(dates) * 2
                + list(dates)
                + [kr_only_date]
                + list(dates)
                + [us_only_date]
                + list(dates)
            ),
            "job_id": (
                ["fred_us_treasury_10y_daily"] * 23
                + ["fred_us_treasury_2y_daily"] * 23
                + ["ecos_bok_base_rate_daily"] * 24
                + ["fred_us_base_rate_daily"] * 24
                + ["fred_us_base_rate"] * 23
            ),
            "value": np.concatenate(
                [us_10y, us_2y, bok, [99.0], fed_primary, [99.0], fed_fallback]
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
            "job_id": ["kis_nasdaq_daily"] * len(nasdaq_dates) + ["kis_kospi_daily"] * len(kospi_dates),
            "close": nasdaq_closes + kospi_closes,
        }
    )
    # 동일일/미래 NASDAQ(2025-01-21) 종가를 10배 급등시킨 반사실(Counterfactual) 입력
    shocked_market = base_market.copy()
    shocked_market.loc[
        (shocked_market["job_id"] == "kis_nasdaq_daily")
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
                    "job_id": ["kis_nasdaq_daily", "kis_kospi_daily"],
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
            "job_id": ["kis_nasdaq_daily"] * 3 + ["kis_kospi_daily"] * 2,
            "close": [100.0, 110.0, 121.0, 200.0, 205.0],
        }
    )
    nasdaq_only = base_market.loc[base_market["job_id"] == "kis_nasdaq_daily"].copy()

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

    market_df = pd.DataFrame({"trade_date": us_days, "job_id": ["kis_nasdaq_daily"] * len(us_days), "close": nasdaq_close})
    crypto_sync_df = pd.DataFrame({"trade_date": all_days, "job_id": ["upbit_krw_btc_daily"] * len(all_days), "close": btc_sync_close})
    crypto_custom_df = pd.DataFrame({"trade_date": all_days, "job_id": ["upbit_krw_btc_daily"] * len(all_days), "close": btc_custom_close})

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
    custom_out = compute_cross_domain_features({"market": market_df, "crypto": crypto_custom_df})
    reversed_custom_out = compute_cross_domain_features(
        {
            "market": market_df.iloc[::-1].reset_index(drop=True),
            "crypto": crypto_custom_df.iloc[::-1].reset_index(drop=True),
        }
    )
    short_out = compute_cross_domain_features({"market": market_df, "crypto": crypto_short_df})
    disjoint_out = compute_cross_domain_features({"market": market_df, "crypto": crypto_disjoint_df})

    # 검증 (Assert) — 주말 노이즈 격리(참 상관 1.0 복원), 비자명 상관 손계산·역순 입력 불변성, 부족/비겹침 안전 생략
    sync_corr = _extract_feature_series(sync_out, "btc_nasdaq_correlation_20d")
    assert set(sync_out.loc[sync_out["feature_id"] == "btc_nasdaq_correlation_20d", "category"]) == {
        "cross_correlation"
    }
    assert list(sync_corr.index) == list(us_days[20:])
    np.testing.assert_allclose(sync_corr.to_numpy(), np.ones(len(us_days) - 20), atol=1e-12)

    pd.testing.assert_frame_equal(reversed_custom_out, custom_out)
    custom_corr = _extract_feature_series(custom_out, "btc_nasdaq_correlation_20d")
    assert custom_corr.iloc[-1] == pytest.approx(expected_last_corr, rel=1e-11, abs=1e-12)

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

    # 2) 전 도메인 빈/무효 입력은 표준 4컬럼 빈 DataFrame 반환
    assert empty_out.empty
    assert tuple(empty_out.columns) == CROSS_DOMAIN_OUTPUT_COLS
    assert empty_out["trade_date"].dtype == np.dtype("datetime64[ns]")
    assert empty_out["value"].dtype == np.dtype("float64")
