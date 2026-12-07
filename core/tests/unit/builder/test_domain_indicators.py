"""src.builder.processors.domain_indicators(단일·교차 시장 도메인 파생 지표 수식·경계) 단위 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.builder.processors.domain_indicators import (
    compute_cross_domain_indicators,
    compute_silver_domain_indicators,
)
from src.config.schemas.pipeline.indicators import DomainIndicatorConfig


def test_compute_silver_domain_indicators_matches_hand_calculations_and_isolates_invalid_quotes() -> None:
    # 준비 (Arrange) — 3거래일 손계산 OHLCV(정상 · high<low 역전 · open=0) + 금리 Macro
    dates = pd.to_datetime(["2026-05-11", "2026-05-12", "2026-05-13"])
    ohlcv_df = pd.DataFrame(
        {
            "trade_date": dates,
            "job_id": ["kospi", "kospi", "kospi"],
            "open": [100.0, 100.0, 0.0],
            "high": [110.0, 95.0, 105.0],  # 05-12는 high(95) < low(100) 역전
            "low": [90.0, 100.0, 95.0],
            "close": [100.0, 0.0, 200.0],  # 05-12는 close=0 분모 차단
            "futures_prev_open": [105.0, 102.0, 190.0],
        }
    )
    macro_df = pd.DataFrame(
        {
            "trade_date": list(dates[:2]) * 2,
            "job_id": ["ktb_10y", "ktb_10y", "ktb_3y", "ktb_3y"],
            "value": [3.50, 3.60, 3.20, 3.40],
        }
    )
    indicators = {
        "kr_spread": DomainIndicatorConfig(
            description="국고채 장단기 금리차",
            scope="asia",
            category="yield_spread",
            operation="spread",
            left_job="ktb_10y",
            left_col="value",
            right_job="ktb_3y",
            right_col="value",
        ),
        "kospi_range": DomainIndicatorConfig(
            description="일중 고저 변동폭",
            scope="asia",
            category="range",
            operation="intraday_range",
            left_job="kospi",
            left_col="high",
            right_job="kospi",
            right_col="low",
            denom_col="open",
        ),
        "kospi_basis": DomainIndicatorConfig(
            description="선물-현물 원시 괴리율",
            scope="asia",
            category="basis",
            operation="ratio_minus_one",
            left_job="kospi",
            left_col="futures_prev_open",
            right_job="kospi",
            right_col="close",
        ),
        "global_ignored": DomainIndicatorConfig(
            description="타 시장 지표는 scope 필터링",
            scope="global",
            category="yield_spread",
            operation="spread",
            left_job="ktb_10y",
            left_col="value",
            right_job="ktb_3y",
            right_col="value",
        ),
    }

    # 실행 (Act)
    result = compute_silver_domain_indicators(ohlcv_df, macro_df, indicators, scope="asia")

    # 검증 (Assert) — 손계산 일치, 역전 시세(05-12)·0 분모(05-13/05-12) 0.0 위조 없이 제외, scope 격리
    assert set(result["indicator_id"]) == {"kr_spread", "kospi_range", "kospi_basis"}

    spread_vals = result.loc[result["indicator_id"] == "kr_spread", "value"].to_numpy()
    np.testing.assert_allclose(spread_vals, [0.30, 0.20], atol=1e-7)

    # kospi_range: 05-11만 유효 (110-90)/100 = 0.20; 05-12(high<low)와 05-13(open=0)은 NaN→제외
    range_rows = result.loc[result["indicator_id"] == "kospi_range"]
    assert list(range_rows["trade_date"]) == [pd.Timestamp("2026-05-11")]
    assert range_rows["value"].iloc[0] == pytest.approx(0.20)

    # kospi_basis: 05-11 (105/100 - 1 = 0.05), 05-12(close=0 제외), 05-13 (190/200 - 1 = -0.05)
    basis_rows = result.loc[result["indicator_id"] == "kospi_basis"]
    assert list(basis_rows["trade_date"]) == [pd.Timestamp("2026-05-11"), pd.Timestamp("2026-05-13")]
    np.testing.assert_allclose(basis_rows["value"].to_numpy(), [0.05, -0.05], atol=1e-7)
    assert compute_silver_domain_indicators(ohlcv_df, macro_df, indicators, scope="crypto").empty


def test_compute_cross_domain_indicators_preserves_input_and_keeps_all_nan_schema_column() -> None:
    # 준비 (Arrange) — 한-미 금리차 정상 지표 + 전량 NaN 지표 + 컬럼 누락 스킵 지표
    wide = pd.DataFrame(
        {
            "kr_10y_value": [3.50, 3.40],
            "us_10y_value": [4.60, 4.50],
            "nan_left_value": [np.nan, np.nan],
            "nan_right_value": [1.0, 2.0],
        },
        index=pd.to_datetime(["2026-05-11", "2026-05-12"]),
    )
    wide_backup = wide.copy(deep=True)
    indicators = {
        "kr_us_10y_spread": DomainIndicatorConfig(
            description="한-미 10년 금리차",
            scope="cross",
            category="cross_rate_spread",
            operation="spread",
            left_job="kr_10y",
            left_col="value",
            right_job="us_10y",
            right_col="value",
        ),
        "all_nan_cross": DomainIndicatorConfig(
            description="전량 NaN이어도 스키마 컬럼 유지",
            scope="cross",
            category="cross_rate_spread",
            operation="spread",
            left_job="nan_left",
            left_col="value",
            right_job="nan_right",
            right_col="value",
        ),
        "missing_operand": DomainIndicatorConfig(
            description="피연산자 컬럼 부재 시 스킵",
            scope="cross",
            category="cross_rate_spread",
            operation="spread",
            left_job="nonexistent",
            left_col="value",
            right_job="us_10y",
            right_col="value",
        ),
    }

    # 실행 (Act)
    enriched = compute_cross_domain_indicators(wide, indicators)

    # 검증 (Assert) — 원본 비변경, 손계산 [-1.10, -1.10], all-NaN 컬럼 유지, 누락 지표 미생성
    pd.testing.assert_frame_equal(wide, wide_backup)
    np.testing.assert_allclose(
        enriched["indicator_kr_us_10y_spread"].to_numpy(),
        [-1.10, -1.10],
        atol=1e-7,
    )
    assert "indicator_all_nan_cross" in enriched.columns
    assert enriched["indicator_all_nan_cross"].isna().all()
    assert "indicator_missing_operand" not in enriched.columns
