"""src.builder.processors.canonical_normalizer(표준 Long 정규화 · 품질 플래깅 · 인과 Wide 피벗) 단위 테스트."""

import datetime

import numpy as np
import pandas as pd
import pytest

from src.builder.processors.canonical_normalizer import (
    build_canonical_silver_tables,
    pivot_silver_tables_to_wide,
)
from src.common.dtos import ResolvedJobSpec


def _make_spec(
    job_id: str,
    *,
    asset_class: str = "market",
    frequency: str = "D",
    canonical_key: str = "",
) -> ResolvedJobSpec:
    """테스트용 최소 ResolvedJobSpec을 생성한다."""
    return ResolvedJobSpec(
        job_id=job_id,
        source_id=f"{asset_class}_src",
        provider="KIS" if asset_class != "macro" else "ECOS",
        schema_id="s",
        path="/",
        tr_id=None,
        domain=None,
        chunk_size=100,
        base_date="20200101",
        frequency=frequency,
        canonical_key=canonical_key,
        asset_class=asset_class,
        schedule_group="asia",
    )


def test_build_canonical_silver_tables_normalizes_ohlcv_quality_flags_and_deduplicates_pk() -> None:
    # 준비 (Arrange) — 정상·숨은 0·고가<저가·음수 가격·Inf·PK 중복 및 tz-aware 날짜 포함 Toy OHLCV
    raw_ohlcv = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                [
                    "2026-05-12T09:00:00+09:00",
                    "2026-05-12T15:30:00+09:00",  # 같은 날짜 후행 행(keep='last')
                    "2026-05-13T15:30:00+09:00",  # 숨은 0 가격 → NaN & is_zero_price_fixed=True
                    "2026-05-14T15:30:00+09:00",  # high < low 역전 → is_quality_valid=False
                    "2026-05-15T15:30:00+09:00",  # 음수 open + Inf close → is_quality_valid=False
                ]
            ),
            "open": [100.0, 101.0, 0.0, 105.0, -10.0],
            "high": [105.0, 106.0, 102.0, 100.0, 110.0],
            "low": [99.0, 100.0, 98.0, 104.0, 95.0],
            "close": [104.0, 105.0, 101.0, 102.0, float("inf")],
            "volume": [1000.0, 1200.0, 800.0, 900.0, -5.0],
        }
    )
    raw_backup = raw_ohlcv.copy(deep=True)
    specs = {"kis_kospi_daily": _make_spec("kis_kospi_daily", canonical_key="KOSPI")}

    # 실행 (Act)
    ohlcv_df, macro_df = build_canonical_silver_tables(
        {"kis_kospi_daily": raw_ohlcv, "unknown_job": raw_ohlcv},
        specs,
        market="asia",
        as_of_date=datetime.date(2026, 5, 15),
    )

    # 검증 (Assert) — 입력 비변경, PK 4행 정렬·keep='last', 숨은 0→NaN, 비유한/역전/음수 품질 플래그
    pd.testing.assert_frame_equal(raw_ohlcv, raw_backup)
    assert macro_df.empty
    assert len(ohlcv_df) == 4
    assert ohlcv_df["trade_date"].dt.tz is None
    assert ohlcv_df.loc[0, "close"] == pytest.approx(105.0)
    assert ohlcv_df.loc[0, "is_quality_valid"] == np.bool_(True)

    # 2026-05-13: 숨은 0 open → NaN 정규화, is_zero_price_fixed=True, 품질은 유효
    assert pd.isna(ohlcv_df.loc[1, "open"])
    assert bool(ohlcv_df.loc[1, "is_zero_price_fixed"]) is True
    assert bool(ohlcv_df.loc[1, "is_quality_valid"]) is True

    # 2026-05-14(high < low), 2026-05-15(음수 open · Inf close · 음수 volume) 모두 불량 플래그
    assert bool(ohlcv_df.loc[2, "is_quality_valid"]) is False
    assert bool(ohlcv_df.loc[3, "is_quality_valid"]) is False
    assert pd.isna(ohlcv_df.loc[3, "close"])


def test_build_canonical_silver_tables_normalizes_macro_and_flags_non_finite() -> None:
    # 준비 (Arrange) — 정상·결측·float32 오버플로우 포함 거시지표 Toy 프레임
    raw_macro = pd.DataFrame(
        {
            "trade_date": ["2026-05-01", "2026-05-02", "2026-05-03"],
            "value": ["3.50", ".", "1e40"],
        }
    )
    specs = {
        "ecos_ktb_10y_daily": _make_spec(
            "ecos_ktb_10y_daily",
            asset_class="macro",
            frequency="d",
            canonical_key="KTB_10Y",
        )
    }

    # 실행 (Act)
    ohlcv_df, macro_df = build_canonical_silver_tables(
        {"ecos_ktb_10y_daily": raw_macro},
        specs,
        market="asia",
        as_of_date=datetime.date(2026, 5, 15),
    )

    # 검증 (Assert)
    assert ohlcv_df.empty
    assert list(macro_df["frequency"]) == ["D", "D", "D"]
    assert macro_df.loc[0, "value"] == pytest.approx(3.50)
    assert bool(macro_df.loc[0, "is_quality_valid"]) is True
    assert pd.isna(macro_df.loc[1, "value"]) and bool(macro_df.loc[1, "is_quality_valid"]) is False
    assert pd.isna(macro_df.loc[2, "value"]) and bool(macro_df.loc[2, "is_quality_valid"]) is False
    assert (macro_df["as_of_date"] == pd.Timestamp("2026-05-15")).all()


def test_pivot_silver_tables_to_wide_applies_causal_ffill_only_to_non_daily_macro() -> None:
    # 준비 (Arrange) — 3거래일 OHLCV + 월간(M)·일간(D) 거시지표 + 단일 시장 도메인 지표
    ohlcv_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-01", "2026-05-02", "2026-05-03"]),
            "job_id": ["kospi", "kospi", "kospi"],
            "close": [2500.0, 2520.0, 2510.0],
            "price_change_sign": ["2", "2", "5"],  # 비수치 문자열 컬럼은 Wide 피벗 제외
            "futures_prev_open": [np.nan, np.nan, np.nan],  # 전량 NaN 컬럼은 제외
        }
    )
    macro_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-02", "2026-05-01"]),
            "job_id": ["monthly_cpi", "daily_rate"],
            "frequency": ["M", "D"],
            "value": [112.5, 3.25],
        }
    )
    indicators_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-01", "2026-05-03"]),
            "indicator_id": ["kr_yield_spread_10y_3y", "kr_yield_spread_10y_3y"],
            "value": [0.18, 0.21],
        }
    )

    # 실행 (Act)
    wide = pivot_silver_tables_to_wide(ohlcv_df, macro_df, indicators_df)

    # 검증 (Assert) — 비일간(M)만 발표일(05-02) 이후(05-03) 전방 정렬(05-01 미래 누수 없음), 일간(D) 미채움
    assert wide.index.name == "trade_date"
    assert list(wide.index) == list(pd.to_datetime(["2026-05-01", "2026-05-02", "2026-05-03"]))
    assert "kospi_price_change_sign" not in wide.columns
    assert "kospi_futures_prev_open" not in wide.columns
    assert "indicator_kr_yield_spread_10y_3y" in wide.columns

    # 월간 거시지표: 발표 전(05-01)은 NaN(미래 누수 차단), 발표 후(05-03)는 112.5 인과 ffill
    assert pd.isna(wide.loc[pd.Timestamp("2026-05-01"), "monthly_cpi_value"])
    assert wide.loc[pd.Timestamp("2026-05-02"), "monthly_cpi_value"] == pytest.approx(112.5)
    assert wide.loc[pd.Timestamp("2026-05-03"), "monthly_cpi_value"] == pytest.approx(112.5)

    # 일간 거시지표: 미발표일(05-02, 05-03)은 ffill하지 않고 NaN 보존
    assert wide.loc[pd.Timestamp("2026-05-01"), "daily_rate_value"] == pytest.approx(3.25)
    assert pd.isna(wide.loc[pd.Timestamp("2026-05-02"), "daily_rate_value"])
    assert pd.isna(wide.loc[pd.Timestamp("2026-05-03"), "daily_rate_value"])
    assert pivot_silver_tables_to_wide(pd.DataFrame(), pd.DataFrame()).empty
