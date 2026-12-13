"""src.builder.silver_table_builder(거래일 정규화 · 5대 도메인 Silver Long 원장 조립 · 품질 플래깅) 단위 테스트."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

from src.builder import build_silver_domain_tables, normalize_trade_date_series
from src.common.dtos import ResolvedJobSpec
from src.exceptions import BuilderError


def _make_spec(
    job_id: str,
    *,
    asset_class: str = "market",
    frequency: str = "D",
    canonical_key: str = "",
    instrument_type: str | None = None,
) -> ResolvedJobSpec:
    """테스트용 최소 불변 ResolvedJobSpec을 생성한다."""
    return ResolvedJobSpec(
        job_id=job_id,
        source_id=f"{asset_class}_src",
        provider="ECOS" if asset_class == "macro" else "KIS",
        schema_id="test_schema",
        path="/test",
        tr_id=None,
        domain=None,
        chunk_size=100,
        base_date="20200101",
        frequency=frequency,
        canonical_key=canonical_key,
        asset_class=asset_class,
        schedule_group="asia",
        instrument_type=instrument_type,
    )


def test_normalize_trade_date_series_handles_mixed_formats_tz_fastpath_and_empty() -> None:
    # 준비 (Arrange) — 혼합 포맷·혼합 TZ 오프셋·datetime64 빠른 경로(tz-aware/저해상도)·빈 시리즈
    mixed_series = pd.Series(
        [
            "2026-05-12",
            "20260513",
            datetime.date(2026, 5, 14),
            pd.Timestamp("2026-05-15 15:30:00"),
            "not-a-date",
            pd.NaT,
        ],
        dtype="object",
    )
    mixed_tz_series = pd.Series(
        [
            "2026-05-12T00:30:00+09:00",  # UTC 2026-05-11 15:30
            "2026-05-12T10:00:00-05:00",  # UTC 2026-05-12 15:00
            "corrupted",
        ],
        dtype="object",
    )
    aware_dt64 = pd.Series(
        pd.to_datetime(
            [
                "2026-05-12T23:59:59+09:00",
                "2026-05-13T00:30:00+09:00",  # UTC 2026-05-12 15:30이지만 tz_localize(None)로 로컬 날짜(05-13) 유지
            ]
        )
    )
    naive_sec_dt64 = pd.Series(
        pd.to_datetime(["2026-05-14 14:25:10", "2026-05-15 00:00:01"]).astype("datetime64[s]")
    )
    empty_obj = pd.Series([], dtype="object")
    empty_dt64 = pd.Series([], dtype="datetime64[ns]")

    # 실행 (Act)
    norm_mixed = normalize_trade_date_series(mixed_series)
    norm_mixed_tz = normalize_trade_date_series(mixed_tz_series)
    norm_aware = normalize_trade_date_series(aware_dt64)
    norm_naive_sec = normalize_trade_date_series(naive_sec_dt64)
    norm_empty_obj = normalize_trade_date_series(empty_obj)
    norm_empty_dt64 = normalize_trade_date_series(empty_dt64)

    # 검증 (Assert) — tz-naive 자정 기준 datetime64[ns] 통일 및 손상 값 NaT 정합성
    pd.testing.assert_series_equal(
        norm_mixed,
        pd.Series(
            pd.to_datetime(
                ["2026-05-12", "2026-05-13", "2026-05-14", "2026-05-15", pd.NaT, pd.NaT]
            )
        ).dt.as_unit("ns"),
    )
    pd.testing.assert_series_equal(
        norm_mixed_tz,
        pd.Series(pd.to_datetime(["2026-05-11", "2026-05-12", pd.NaT])).dt.as_unit("ns"),
    )
    pd.testing.assert_series_equal(
        norm_aware,
        pd.Series(pd.to_datetime(["2026-05-12", "2026-05-13"])).dt.as_unit("ns"),
    )
    pd.testing.assert_series_equal(
        norm_naive_sec,
        pd.Series(pd.to_datetime(["2026-05-14", "2026-05-15"])).dt.as_unit("ns"),
    )
    assert norm_empty_obj.empty and norm_empty_obj.dtype == np.dtype("datetime64[ns]")
    assert norm_empty_dt64.empty and norm_empty_dt64.dtype == np.dtype("datetime64[ns]")


def test_build_silver_domain_tables_routes_five_domains_with_fixed_schemas_and_preserves_inputs() -> (
    None
):
    # 준비 (Arrange) — 5대 도메인(macro · market[index/fx] · commodity · crypto · equity) 초소형 Toy 프레임
    macro_raw = pd.DataFrame(
        {
            "trade_date": ["2026-05-12", "2026-05-13"],
            "value": [-0.25, 0.0],  # 거시 지표의 음수·0은 정상 관측치
        }
    )
    market_idx_raw = pd.DataFrame(
        {
            "trade_date": ["2026-05-12"],
            "open": [2500.0],
            "high": [2520.0],
            "low": [2490.0],
            "close": [2510.0],
            "prev_close": [2495.0],
            "change_price": [15.0],
            "change_rate": [0.60],
            "volume": [100000.0],
            "trading_value": [5000000.0],
            "futures_prev_open": [2505.0],
            "futures_prev_high": [2525.0],
            "futures_prev_low": [2495.0],
            "price_change_sign": ["2"],
        }
    )
    market_fx_raw = pd.DataFrame(
        {
            "trade_date": ["2026-05-12"],
            "open": [1380.0],
            "high": [1385.0],
            "low": [1375.0],
            "close": [1382.0],
            "volume": [0.0],
            "price_change_sign": ["3"],
        }
    )
    commodity_raw = pd.DataFrame(
        {
            "trade_date": ["2026-05-12"],
            "open": [75.0],
            "high": [76.5],
            "low": [74.5],
            "close": [76.0],
            "volume": [5000.0],
            "price_change_sign": ["2"],
        }
    )
    crypto_raw = pd.DataFrame(
        {
            "trade_date": ["2026-05-12"],
            "open": [95000.0],
            "high": [96000.0],
            "low": [94000.0],
            "close": [95500.0],
            "volume": [12.5],
            "trading_value": [1193750.0],
        }
    )
    equity_raw = pd.DataFrame(
        {
            "trade_date": ["2026-05-12"],
            "open": [70000.0],
            "high": [71000.0],
            "low": [69500.0],
            "close": [70500.0],
            "volume": [20000.0],
            "trading_value": [1410000000.0],
        }
    )
    job_frames = {
        "ecos_cpi_monthly": macro_raw,
        "kis_usdkrw_daily": market_fx_raw,  # 역알파벳 순서로 배치해 (trade_date, job_id) 오름차순 정렬 검증
        "kis_kospi_daily": market_idx_raw,
        "kis_wti_daily": commodity_raw,
        "upbit_krw_btc_daily": crypto_raw,
        "kis_005930_daily": equity_raw,
    }
    backups = {job_id: df.copy(deep=True) for job_id, df in job_frames.items()}
    job_specs = {
        "ecos_cpi_monthly": _make_spec(
            "ecos_cpi_monthly", asset_class="macro", frequency="m", canonical_key="KR_CPI"
        ),
        "kis_kospi_daily": _make_spec(
            "kis_kospi_daily", asset_class="market", canonical_key="KOSPI", instrument_type=" index "
        ),
        "kis_usdkrw_daily": _make_spec(
            "kis_usdkrw_daily", asset_class="market", canonical_key="USDKRW", instrument_type="fx"
        ),
        "kis_wti_daily": _make_spec(
            "kis_wti_daily", asset_class="commodity", canonical_key="WTI"
        ),
        "upbit_krw_btc_daily": _make_spec(
            "upbit_krw_btc_daily", asset_class="crypto", canonical_key="KRW-BTC"
        ),
        "kis_005930_daily": _make_spec(
            "kis_005930_daily", asset_class="equity", canonical_key=""  # job_id 폴백 검증
        ),
    }

    # 실행 (Act) — 공백·대문자 schedule_group과 tz-aware as_of_date 정규화 동시 검증
    tables = build_silver_domain_tables(
        job_frames,
        job_specs,
        schedule_group="  Asia  ",
        as_of_date=pd.Timestamp("2026-05-15T18:30:00+09:00"),
    )

    # 검증 (Assert) — 5대 도메인 라우팅, 고정 스키마 컬럼 계약, 메타 정규화, 원본 DataFrame 무변경
    assert set(tables.keys()) == {"macro", "market", "commodity", "crypto", "equity"}

    # 1. macro 8컬럼 계약 및 음수·0 유효성 보존
    macro_df = tables["macro"]
    assert list(macro_df.columns) == [
        "trade_date",
        "job_id",
        "canonical_key",
        "schedule_group",
        "frequency",
        "value",
        "as_of_date",
        "is_quality_valid",
    ]
    assert macro_df["value"].dtype == np.dtype("float32")
    assert list(macro_df["canonical_key"]) == ["KR_CPI", "KR_CPI"]
    assert list(macro_df["frequency"]) == ["M", "M"]
    assert list(macro_df["schedule_group"]) == ["asia", "asia"]
    assert (macro_df["as_of_date"] == pd.Timestamp("2026-05-15")).all()
    assert macro_df["as_of_date"].dt.tz is None
    np.testing.assert_allclose(macro_df["value"].to_numpy(), [-0.25, 0.0], atol=1e-6)
    assert macro_df["is_quality_valid"].all()

    # 2. market 20컬럼 계약(instrument_type index/fx, futures_prev_*, trading_value, price_change_sign)
    market_df = tables["market"]
    assert list(market_df.columns) == [
        "trade_date",
        "job_id",
        "canonical_key",
        "instrument_type",
        "schedule_group",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "change_price",
        "change_rate",
        "volume",
        "trading_value",
        "futures_prev_open",
        "futures_prev_high",
        "futures_prev_low",
        "price_change_sign",
        "is_zero_price_fixed",
        "is_quality_valid",
    ]
    assert list(market_df["job_id"]) == ["kis_kospi_daily", "kis_usdkrw_daily"]
    assert list(market_df["canonical_key"]) == ["KOSPI", "USDKRW"]
    assert list(market_df["instrument_type"]) == ["index", "fx"]
    assert list(market_df["schedule_group"]) == ["asia", "asia"]
    assert market_df["close"].dtype == np.dtype("float32")
    assert market_df["volume"].dtype == np.dtype("float64")
    assert market_df["trading_value"].dtype == np.dtype("float64")
    np.testing.assert_allclose(market_df["open"].to_numpy(), [2500.0, 1380.0], atol=1e-5)
    assert market_df.loc[0, "prev_close"] == pytest.approx(2495.0)
    assert pd.isna(market_df.loc[1, "prev_close"])
    assert market_df.loc[0, "trading_value"] == pytest.approx(5000000.0)
    assert pd.isna(market_df.loc[1, "trading_value"])
    assert market_df.loc[0, "futures_prev_open"] == pytest.approx(2505.0)
    assert market_df.loc[0, "futures_prev_high"] == pytest.approx(2525.0)
    assert market_df.loc[0, "futures_prev_low"] == pytest.approx(2495.0)
    assert pd.isna(market_df.loc[1, "futures_prev_open"])
    assert list(market_df["price_change_sign"]) == ["2", "3"]
    assert market_df["is_quality_valid"].all()

    # 3. commodity / crypto / equity 도메인별 고유 확장 컬럼 분기 계약 및 값 보존
    base_ohlcv_cols = [
        "trade_date",
        "job_id",
        "canonical_key",
        "schedule_group",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "change_price",
        "change_rate",
        "volume",
    ]
    commodity_df = tables["commodity"]
    assert list(commodity_df.columns) == [
        *base_ohlcv_cols,
        "price_change_sign",
        "is_zero_price_fixed",
        "is_quality_valid",
    ]
    assert commodity_df.loc[0, "open"] == pytest.approx(75.0)
    assert commodity_df.loc[0, "close"] == pytest.approx(76.0)
    assert commodity_df.loc[0, "price_change_sign"] == "2"
    assert list(tables["crypto"].columns) == [
        *base_ohlcv_cols,
        "trading_value",
        "is_zero_price_fixed",
        "is_quality_valid",
    ]
    assert list(tables["equity"].columns) == [
        *base_ohlcv_cols,
        "trading_value",
        "is_zero_price_fixed",
        "is_quality_valid",
    ]
    assert tables["equity"].loc[0, "canonical_key"] == "kis_005930_daily"

    # 4. 입력 원본 DataFrame 불변성 검증(0-copy 경로 포함)
    for job_id, backup_df in backups.items():
        pd.testing.assert_frame_equal(job_frames[job_id], backup_df)


def test_build_silver_domain_tables_ohlcv_quality_flags_hidden_zero_overflow_and_domain_zeros() -> (
    None
):
    # 준비 (Arrange) — 행별 단일 품질 규칙 격리 검증용 market OHLCV Toy 프레임
    # Row 0: 정상 단일가 봉(high == low 경계) + volume=0/trading_value=0/음수 change_price·change_rate
    # Row 1: 현물 양수 필수 가격 숨은 0(|x| < 1e-8) → NaN & is_zero_price_fixed=True, 경계값 1e-8 보존
    # Row 2: 역전 시세(high < low) 단독 → is_quality_valid=False
    # Row 3: 음수 가격(low < 0) 단독 → is_quality_valid=False
    # Row 4: 가격 비유한값(close=inf) 단독 → NaN & is_quality_valid=False
    # Row 5: 가격 float32 오버플로우(open=1e40) 단독 → NaN & is_quality_valid=False
    # Row 6: 비-가격 volume=-inf 단독(전 가격 정상) → NaN & is_quality_valid=False
    # Row 7: 비-가격 change_price=1e40(float32 오버플로우) 단독(전 가격 정상) → NaN & is_quality_valid=False
    # Row 8: 비-가격 trading_value=inf 단독(전 가격 정상) → NaN & is_quality_valid=False
    # Row 9: 음수 거래량(volume < 0) 단독 → is_quality_valid=False
    # Row 10: 음수 거래대금(trading_value < 0) 단독 → is_quality_valid=False
    # Row 11: 선물 futures_prev_open=0.0 단독 숨은 0(현물 정상) → NaN & is_zero_price_fixed=True & is_quality_valid=True
    # Row 12: 선물 futures_prev_high=-5.0 단독 음수(현물 정상) → is_quality_valid=False
    # Row 13: 선물 futures_prev_low=inf 단독 비유한(현물 정상) → NaN & is_quality_valid=False
    raw_market = pd.DataFrame(
        {
            "trade_date": [
                "2026-05-01",
                "2026-05-02",
                "2026-05-03",
                "2026-05-04",
                "2026-05-05",
                "2026-05-06",
                "2026-05-07",
                "2026-05-08",
                "2026-05-09",
                "2026-05-10",
                "2026-05-11",
                "2026-05-12",
                "2026-05-13",
                "2026-05-14",
            ],
            "open": [
                100.0,
                0.0,
                100.0,
                100.0,
                100.0,
                1e40,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
            ],
            "high": [
                100.0,
                1e-9,
                95.0,
                105.0,
                105.0,
                105.0,
                105.0,
                105.0,
                105.0,
                105.0,
                105.0,
                105.0,
                105.0,
                105.0,
            ],
            "low": [
                100.0,
                -1e-9,
                100.0,
                -2.0,
                95.0,
                95.0,
                95.0,
                95.0,
                95.0,
                95.0,
                95.0,
                95.0,
                95.0,
                95.0,
            ],
            "close": [
                100.0,
                1e-8,
                98.0,
                100.0,
                np.inf,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
                100.0,
            ],
            "prev_close": [102.5] + [100.0] * 13,
            "change_price": [-2.5, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 1e40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "change_rate": [-0.025, 0.0, -0.02] + [0.0] * 11,
            "volume": [0.0, 100.0, 100.0, 100.0, 100.0, 100.0, -np.inf, 100.0, 100.0, -1.0, 100.0, 100.0, 100.0, 100.0],
            "trading_value": [
                0.0,
                1000.0,
                1000.0,
                1000.0,
                1000.0,
                1000.0,
                1000.0,
                1000.0,
                np.inf,
                1000.0,
                -10.0,
                1000.0,
                1000.0,
                1000.0,
            ],
            "futures_prev_open": [100.0] * 11 + [0.0, 100.0, 100.0],
            "futures_prev_high": [105.0] * 11 + [105.0, -5.0, 105.0],
            "futures_prev_low": [95.0] * 11 + [95.0, 95.0, np.inf],
        }
    )
    raw_backup = raw_market.copy(deep=True)
    specs = {
        "kis_kospi_daily": _make_spec(
            "kis_kospi_daily",
            asset_class="market",
            canonical_key="KOSPI",
            instrument_type="   ",  # 공백 instrument_type → pd.NA
        )
    }

    # 실행 (Act)
    tables = build_silver_domain_tables(
        {"kis_kospi_daily": raw_market},
        specs,
        schedule_group="asia",
        as_of_date=datetime.date(2026, 5, 15),
    )

    # 검증 (Assert) — 입력 무변경, 현물·비-가격·선물 단독 품질 결함 전파 및 경계값 정합성
    pd.testing.assert_frame_equal(raw_market, raw_backup)
    market_df = tables["market"]

    assert market_df["instrument_type"].isna().all()
    assert market_df["price_change_sign"].isna().all()

    # Row 0: high == low 단일가 봉 + volume=0/trading_value=0/음수 변동폭 정상 보존
    assert market_df.loc[0, "high"] == pytest.approx(100.0)
    assert market_df.loc[0, "low"] == pytest.approx(100.0)
    assert market_df.loc[0, "volume"] == pytest.approx(0.0)
    assert market_df.loc[0, "trading_value"] == pytest.approx(0.0)
    assert market_df.loc[0, "change_price"] == pytest.approx(-2.5)
    assert market_df.loc[0, "change_rate"] == pytest.approx(-0.025)

    # Row 1: 현물 숨은 0(|x| < 1e-8)만 NaN 치환(음수 플래그 오발동 없음), 경계값 1e-8은 보존
    assert pd.isna(market_df.loc[1, "open"])
    assert pd.isna(market_df.loc[1, "high"])
    assert pd.isna(market_df.loc[1, "low"])
    assert market_df.loc[1, "close"] == pytest.approx(1e-8, rel=1e-5)

    # Row 4~8: 가격·비-가격 각 단독 비유한값 및 float32 오버플로우 NaN 정제
    assert pd.isna(market_df.loc[4, "close"])
    assert pd.isna(market_df.loc[5, "open"])
    assert pd.isna(market_df.loc[6, "volume"])
    assert pd.isna(market_df.loc[7, "change_price"])
    assert pd.isna(market_df.loc[8, "trading_value"])

    # Row 11~13: 선물 futures_prev_* 단독 숨은 0·음수·비유한 정제 확인
    assert pd.isna(market_df.loc[11, "futures_prev_open"])
    assert market_df.loc[12, "futures_prev_high"] == pytest.approx(-5.0)
    assert pd.isna(market_df.loc[13, "futures_prev_low"])

    assert list(market_df["is_zero_price_fixed"]) == [
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
    ]
    assert list(market_df["is_quality_valid"]) == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
    ]


def test_build_silver_domain_tables_macro_flags_non_finite_overflow_and_missing_value_col() -> None:
    # 준비 (Arrange) — 정상·0·음수·결측 문자열·±Inf·float32 오버플로우 거시 + value 컬럼 누락 거시
    macro_with_val = pd.DataFrame(
        {
            "trade_date": [
                "2026-05-01",
                "2026-05-02",
                "2026-05-03",
                "2026-05-04",
                "2026-05-05",
                "2026-05-06",
                "2026-05-07",
                "2026-05-08",
            ],
            "value": ["3.50", 0.0, -0.75, ".", np.inf, -np.inf, 1e40, np.nan],
        }
    )
    macro_no_val = pd.DataFrame({"trade_date": ["2026-05-01"]})
    specs = {
        "fred_dgs10": _make_spec(
            "fred_dgs10", asset_class="macro", frequency="d", canonical_key="DGS10"
        ),
        "fred_missing_col": _make_spec(
            "fred_missing_col", asset_class="macro", frequency="   ", canonical_key=""
        ),
    }

    # 실행 (Act)
    tables = build_silver_domain_tables(
        {"fred_dgs10": macro_with_val, "fred_missing_col": macro_no_val},
        specs,
        schedule_group="global",
        as_of_date=datetime.date(2026, 5, 15),
    )

    # 검증 (Assert) — 유한값만 유효, 비유한·오버플로우·컬럼 누락은 NaN + is_quality_valid=False
    macro_df = tables["macro"]
    dgs10 = macro_df.loc[macro_df["job_id"] == "fred_dgs10"].reset_index(drop=True)
    missing = macro_df.loc[macro_df["job_id"] == "fred_missing_col"].reset_index(drop=True)

    np.testing.assert_allclose(dgs10.loc[:2, "value"].to_numpy(), [3.5, 0.0, -0.75], atol=1e-6)
    assert dgs10.loc[3:, "value"].isna().all()
    assert list(dgs10["is_quality_valid"]) == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert pd.isna(missing.loc[0, "value"])
    assert bool(missing.loc[0, "is_quality_valid"]) is False
    assert missing.loc[0, "frequency"] == "D"
    assert missing.loc[0, "canonical_key"] == "fred_missing_col"


def test_build_silver_domain_tables_deduplicates_pk_sorts_and_drops_corrupted_dates() -> None:
    # 준비 (Arrange) — 역순·PK 중복(keep='last')·부분 손상 날짜 OHLCV + 전체 손상 날짜 macro/ohlcv
    raw_kospi = pd.DataFrame(
        {
            "trade_date": [
                "2026-05-14T15:30:00+09:00",
                "2026-05-12T09:00:00+09:00",
                "bad-date",  # 제거 시 비연속 인덱스 [0, 1, 3] 생성
                "2026-05-12T15:30:00+09:00",  # 2026-05-12 최신 레코드(keep='last')
            ],
            "close": [2540.0, 2500.0, 9999.0, 2515.0],
            "price_change_sign": ["2", "5", "1", "3"],
        }
    )
    raw_all_bad_ohlcv = pd.DataFrame({"trade_date": ["invalid", None], "close": [100.0, 101.0]})
    raw_all_bad_macro = pd.DataFrame({"trade_date": ["invalid"], "value": [3.5]})
    specs = {
        "kis_kospi_daily": _make_spec("kis_kospi_daily", asset_class="market"),
        "kis_bad_ohlcv": _make_spec("kis_bad_ohlcv", asset_class="market"),
        "ecos_bad_macro": _make_spec("ecos_bad_macro", asset_class="macro"),
    }

    # 실행 (Act)
    tables = build_silver_domain_tables(
        {
            "kis_kospi_daily": raw_kospi,
            "kis_bad_ohlcv": raw_all_bad_ohlcv,
            "ecos_bad_macro": raw_all_bad_macro,
        },
        specs,
        schedule_group="asia",
        as_of_date=datetime.date(2026, 5, 15),
    )

    # 검증 (Assert) — 전체 손상 도메인(macro) 미포함, PK keep='last', 비연속 인덱스 정렬 후 price_change_sign 보존
    assert set(tables.keys()) == {"market"}
    market_df = tables["market"]
    assert list(market_df["trade_date"]) == list(pd.to_datetime(["2026-05-12", "2026-05-14"]))
    np.testing.assert_allclose(market_df["close"].to_numpy(), [2515.0, 2540.0], atol=1e-5)
    assert list(market_df["price_change_sign"]) == ["3", "2"]


def test_build_silver_domain_tables_skips_empty_frames_and_fills_missing_optional_columns() -> None:
    # 준비 (Arrange) — 완전 빈 입력 및 None·빈 프레임·최소 컬럼(trade_date, close) 혼합 입력
    minimal_crypto = pd.DataFrame({"trade_date": ["2026-05-12"], "close": [95000.0]})
    specs = {
        "upbit_krw_btc_daily": _make_spec("upbit_krw_btc_daily", asset_class="crypto"),
        "empty_equity": _make_spec("empty_equity", asset_class="equity"),
        "none_macro": _make_spec("none_macro", asset_class="macro"),
    }

    # 실행 (Act)
    empty_result = build_silver_domain_tables(
        {}, specs, schedule_group="crypto", as_of_date=datetime.date(2026, 5, 15)
    )
    partial_result = build_silver_domain_tables(
        {
            "upbit_krw_btc_daily": minimal_crypto,
            "empty_equity": pd.DataFrame(),
            "none_macro": None,  # type: ignore[dict-item]
        },
        specs,
        schedule_group="crypto",
        as_of_date=datetime.date(2026, 5, 15),
    )

    # 검증 (Assert) — 비어 있지 않은 도메인만 반환하고 누락 선택 수치 컬럼은 NaN 기본값으로 채움
    assert empty_result == {}
    assert set(partial_result.keys()) == {"crypto"}
    crypto_df = partial_result["crypto"]
    assert len(crypto_df) == 1
    assert crypto_df.loc[0, "close"] == pytest.approx(95000.0)
    assert pd.isna(crypto_df.loc[0, "open"]) and crypto_df["open"].dtype == np.dtype("float32")
    assert pd.isna(crypto_df.loc[0, "volume"]) and crypto_df["volume"].dtype == np.dtype("float64")
    assert pd.isna(crypto_df.loc[0, "trading_value"])
    assert bool(crypto_df.loc[0, "is_zero_price_fixed"]) is False
    assert bool(crypto_df.loc[0, "is_quality_valid"]) is True


def test_build_silver_domain_tables_fails_fast_on_invalid_meta_routing_or_missing_trade_date() -> (
    None
):
    # 준비 (Arrange) — 유효 최소 프레임 및 각 Fail-Fast 계약 위반 입력
    valid_df = pd.DataFrame({"trade_date": ["2026-05-12"], "close": [100.0]})
    no_date_df = pd.DataFrame({"close": [100.0]})
    valid_specs = {"kis_kospi_daily": _make_spec("kis_kospi_daily", asset_class="market")}
    bad_domain_specs = {
        "kis_future_daily": _make_spec("kis_future_daily", asset_class="derivatives")
    }

    # 실행 (Act) — 각 계약 위반 경로에서 BuilderError 수집
    with pytest.raises(BuilderError) as exc_group_blank:
        build_silver_domain_tables(
            {"kis_kospi_daily": valid_df},
            valid_specs,
            schedule_group="   ",
            as_of_date=datetime.date(2026, 5, 15),
        )
    with pytest.raises(BuilderError) as exc_group_none:
        build_silver_domain_tables(
            {"kis_kospi_daily": valid_df},
            valid_specs,
            schedule_group=None,  # type: ignore[arg-type]
            as_of_date=datetime.date(2026, 5, 15),
        )
    with pytest.raises(BuilderError) as exc_date:
        build_silver_domain_tables(
            {"kis_kospi_daily": valid_df},
            valid_specs,
            schedule_group="asia",
            as_of_date="2026-05-15",  # type: ignore[arg-type]
        )
    with pytest.raises(BuilderError) as exc_nat:
        build_silver_domain_tables(
            {"kis_kospi_daily": valid_df},
            valid_specs,
            schedule_group="asia",
            as_of_date=pd.NaT,  # type: ignore[arg-type]
        )
    with pytest.raises(BuilderError) as exc_unregistered:
        build_silver_domain_tables(
            {"unregistered_job": valid_df},
            valid_specs,
            schedule_group="asia",
            as_of_date=datetime.date(2026, 5, 15),
        )
    with pytest.raises(BuilderError) as exc_asset_class:
        build_silver_domain_tables(
            {"kis_future_daily": valid_df},
            bad_domain_specs,
            schedule_group="asia",
            as_of_date=datetime.date(2026, 5, 15),
        )
    with pytest.raises(BuilderError) as exc_missing_col:
        build_silver_domain_tables(
            {"kis_kospi_daily": no_date_df},
            valid_specs,
            schedule_group="asia",
            as_of_date=datetime.date(2026, 5, 15),
        )

    # 검증 (Assert) — 모든 계약 위반 예외는 재시도 불가(should_retry=False) Fail-Fast 계약 준수
    for exc_info in (
        exc_group_blank,
        exc_group_none,
        exc_date,
        exc_nat,
        exc_unregistered,
        exc_asset_class,
        exc_missing_col,
    ):
        assert exc_info.value.should_retry is False
