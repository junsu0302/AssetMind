"""src.feature.store.panel_features(OHLCV 66컬럼 · Macro 13컬럼 패널 수리 엔진) 단위 테스트."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from src.exceptions import RequiredColumnNotFoundError
from src.feature.store.panel_features import (
    MACRO_COLUMN_ROLES,
    MACRO_DAILY_ONLY_COLS,
    MACRO_LEVEL_COLS,
    MACRO_MODEL_FEATURE_COLS,
    MACRO_NON_DAILY_ONLY_COLS,
    MACRO_PANEL_FEATURE_COLS,
    MACRO_PANEL_OUTPUT_COLS,
    OHLCV_COLUMN_ROLES,
    OHLCV_DISPLAY_LEVEL_COLS,
    OHLCV_MODEL_FEATURE_COLS,
    OHLCV_PANEL_FEATURE_COLS,
    OHLCV_PANEL_OUTPUT_COLS,
    PANEL_KEY_COLS,
    compute_macro_panel_features,
    compute_ohlcv_panel_features,
)


# ==============================================================================
# Helper Builders & Independent Mathematical Oracles
# ==============================================================================
_NON_CLOSE_FEATURE_COLS: frozenset[str] = frozenset(  # 전체 prepared 기준 유지 원시 6 + 비-종가 연계 파생 16 = 22피처
    {
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trading_value",
        "stoch_k_14d",
        "stoch_d_14d",
        "atr_ratio_14d",
        "adx_14d",
        "overnight_gap_return",
        "intraday_return",
        "intraday_range_ratio",
        "volume_ratio_5d",
        "volume_ratio_20d",
        "volume_ratio_60d",
        "trading_value_ratio_5d",
        "trading_value_ratio_20d",
        "trading_value_ratio_60d",
        "mfi_14d",
        "futures_basis_ratio",
        "futures_intraday_range_ratio",
    }
)
_LONG_HORIZON_CLOSE_COLS: frozenset[str] = frozenset(  # 62행 워밍업 미달(120d/200d) 종가 의존 10피처
    {
        "ma_120d",
        "ma_200d",
        "log_return_120d",
        "log_return_200d",
        "ma_disparity_60d_120d",
        "ma_disparity_60d_200d",
        "close_ma_disparity_200d",
        "volatility_120d",
        "drawdown_120d",
        "drawdown_200d",
    }
)


def _build_deterministic_ohlcv_frame(
    *,
    job_id: str = "asset_alpha",
    canonical_key: str = "ALPHA",
    periods: int = 62,
    base_price: float = 100.0,
    phase: float = 0.0,
) -> pd.DataFrame:
    """비선형 추세·변동성·거래량·선물 컬럼을 포함한 결정론적 합성 OHLCV 패널을 생성한다."""
    dates = pd.date_range("2025-01-02", periods=periods, freq="B")
    idx = np.arange(periods, dtype=np.float64)

    # 비대칭 진동 + 완만한 상승으로 왜도·첨도·변동성·이평 이격이 모두 비자명하도록 구성
    close = base_price * (
        1.0
        + 0.004 * idx
        + 0.05 * np.sin(0.35 * idx + phase)
        + 0.02 * np.cos(0.9 * idx + phase)
        + 0.015 * ((idx % 7 == 0).astype(np.float64))
    )
    open_price = close * (0.992 + 0.004 * np.cos(0.5 * idx + phase))
    high = np.maximum(open_price, close) * (1.012 + 0.005 * (idx % 3 == 0))
    low = np.minimum(open_price, close) * (0.988 - 0.004 * (idx % 4 == 0))
    volume = 1_000.0 + 40.0 * idx + 150.0 * np.sin(0.4 * idx + phase)
    trading_value = volume * close
    futures_prev_open = close * (1.003 + 0.002 * np.sin(0.25 * idx + phase))
    futures_prev_high = futures_prev_open * 1.015
    futures_prev_low = futures_prev_open * 0.985

    return pd.DataFrame(
        {
            "trade_date": dates,
            "job_id": job_id,
            "canonical_key": canonical_key,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "trading_value": trading_value,
            "futures_prev_open": futures_prev_open,
            "futures_prev_high": futures_prev_high,
            "futures_prev_low": futures_prev_low,
            "unused_meta": [f"meta_{i}" for i in range(periods)],
        }
    )


def _manual_sample_skew(values: np.ndarray) -> float:
    """표본 비편향 Fisher-Pearson 왜도(G1)를 독립 수식으로 계산한다."""
    n = len(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    z = (values - mean) / std
    return float((n / ((n - 1) * (n - 2))) * np.sum(z**3))


def _manual_sample_excess_kurtosis(values: np.ndarray) -> float:
    """표본 비편향 Fisher 초과 첨도(G2)를 독립 수식으로 계산한다."""
    n = len(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    z = (values - mean) / std
    term1 = (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3)) * float(np.sum(z**4))
    term2 = (3.0 * ((n - 1) ** 2)) / ((n - 2) * (n - 3))
    return float(term1 - term2)


# ==============================================================================
# 1. OHLCV 패널 66컬럼 독립 손계산 오라클 · 스키마 · 불변성
# ==============================================================================
def test_ohlcv_panel_features_hand_calculated_oracle_and_schema_contract() -> None:
    # 준비 (Arrange) — 62거래일 결정론적 합성 OHLCV+선물 데이터 및 원본 백업
    df = _build_deterministic_ohlcv_frame(periods=62)
    backup = df.copy(deep=True)
    t = 61  # 1/5/20/60일 및 20일 범위의 20일 이동평균(normalized_atr_20d)이 모두 활성화되는 시점

    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    tv = df["trading_value"].to_numpy(dtype=np.float64)
    fo = df["futures_prev_open"].to_numpy(dtype=np.float64)
    fh = df["futures_prev_high"].to_numpy(dtype=np.float64)
    fl = df["futures_prev_low"].to_numpy(dtype=np.float64)

    # 독립 수리 오라클 계산 (t=61)
    lr1_all = np.array([math.log(c[i] / c[i - 1]) for i in range(1, len(c))], dtype=np.float64)
    lr1_win20 = lr1_all[t - 20 : t]  # 인덱스 42..61의 1일 로그수익률 20개
    lr1_win60 = lr1_all[t - 60 : t]  # 인덱스 2..61의 1일 로그수익률 60개

    exp_lr1 = math.log(c[t] / c[t - 1])
    exp_lr5 = math.log(c[t] / c[t - 5])
    exp_lr20 = math.log(c[t] / c[t - 20])
    exp_lr60 = math.log(c[t] / c[t - 60])
    exp_vol20 = float(np.std(lr1_win20, ddof=1))
    exp_vol60 = float(np.std(lr1_win60, ddof=1))
    exp_ma5 = float(np.mean(c[t - 4 : t + 1]))
    exp_ma20 = float(np.mean(c[t - 19 : t + 1]))
    exp_ma60 = float(np.mean(c[t - 59 : t + 1]))
    exp_max20 = float(np.max(c[t - 19 : t + 1]))
    exp_min20 = float(np.min(c[t - 19 : t + 1]))
    exp_range20_seq = [
        float(np.max(c[k - 19 : k + 1]) - np.min(c[k - 19 : k + 1]))
        for k in range(t - 19, t + 1)
    ]
    exp_oracle = {
        "open": o[t],
        "high": h[t],
        "low": low[t],
        "close": c[t],
        "volume": v[t],
        "trading_value": tv[t],
        "ma_5d": exp_ma5,
        "ma_20d": exp_ma20,
        "ma_60d": exp_ma60,
        "log_return_1d": exp_lr1,
        "log_return_5d": exp_lr5,
        "log_return_20d": exp_lr20,
        "log_return_60d": exp_lr60,
        "risk_adjusted_return_20d": exp_lr20 / exp_vol20,
        "ma_disparity_5d_20d": (exp_ma5 / exp_ma20) - 1.0,
        "ma_disparity_20d_60d": (exp_ma20 / exp_ma60) - 1.0,
        "volatility_20d": exp_vol20,
        "volatility_60d": exp_vol60,
        "volatility_ratio_20d_60d": exp_vol20 / exp_vol60,
        "return_skewness_20d": _manual_sample_skew(lr1_win20),
        "return_kurtosis_20d": _manual_sample_excess_kurtosis(lr1_win20),
        "price_position_20d": (c[t] - exp_min20) / (exp_max20 - exp_min20),
        "normalized_atr_20d": float(np.mean(exp_range20_seq)) / c[t],
        "intraday_range_ratio": (h[t] - low[t]) / o[t],
        "volume_ratio_20d": v[t] / float(np.mean(v[t - 19 : t + 1])),
        "trading_value_ratio_20d": tv[t] / float(np.mean(tv[t - 19 : t + 1])),
        "futures_basis_ratio": (fo[t] / c[t]) - 1.0,
        "futures_intraday_range_ratio": (fh[t] - fl[t]) / fo[t],
    }

    # 수학적 불변식 입력 준비: 1) 양의 가격 스케일링 입력  2) 미래 종가 변조(반사실 인과성) 입력
    scale_factor = 17.5
    scaled_df = df.copy(deep=True)
    for price_col in (
        "open",
        "high",
        "low",
        "close",
        "trading_value",
        "futures_prev_open",
        "futures_prev_high",
        "futures_prev_low",
    ):
        scaled_df[price_col] = scaled_df[price_col] * scale_factor
    future_shocked_df = df.copy(deep=True)
    future_shocked_df.loc[t, "close"] = future_shocked_df.loc[t, "close"] * 5.0

    # 실행 (Act) — 경고 전면 차단 상태에서 원본·스케일링·미래 변조 OHLCV 패널 피처 산출
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = compute_ohlcv_panel_features(df)
        scaled_out = compute_ohlcv_panel_features(scaled_df)
        future_shocked_out = compute_ohlcv_panel_features(future_shocked_df)

    # 검증 (Assert) — 입력 원본 비변경, 66컬럼(available_at 포함) 스키마·dtype 계약, 워밍업 경계 및 손계산 일치
    pd.testing.assert_frame_equal(df, backup)
    assert len(out.columns) == 66
    assert tuple(out.columns) == OHLCV_PANEL_OUTPUT_COLS
    assert out["trade_date"].dtype == np.dtype("datetime64[ns]")
    assert out["available_at"].dtype == np.dtype("datetime64[ns]")
    assert out["available_at"].dt.tz is None
    pd.testing.assert_series_equal(out["available_at"], out["trade_date"], check_names=False)
    assert all(out[col].dtype == np.dtype("float64") for col in OHLCV_PANEL_FEATURE_COLS)
    assert isinstance(out.index, pd.RangeIndex)

    # 워밍업 경계 검증 (각 시차·윈도우 직전 행은 NaN, 최초 활성화 행은 유한값)
    assert pd.isna(out.loc[0, "log_return_1d"]) and np.isfinite(out.loc[1, "log_return_1d"])
    assert pd.isna(out.loc[4, "log_return_5d"]) and np.isfinite(out.loc[5, "log_return_5d"])
    assert pd.isna(out.loc[19, "volatility_20d"]) and np.isfinite(out.loc[20, "volatility_20d"])
    assert pd.isna(out.loc[37, "normalized_atr_20d"]) and np.isfinite(out.loc[38, "normalized_atr_20d"])
    assert pd.isna(out.loc[59, "log_return_60d"]) and np.isfinite(out.loc[60, "log_return_60d"])
    assert pd.isna(out.loc[59, "volatility_60d"]) and np.isfinite(out.loc[60, "volatility_60d"])

    # 28개 피처(원시·이평 표시 레벨 9종 + 핵심 파생 19종) 독립 수리 오라클 정합성 검증
    row_t = out.iloc[t]
    for feat_col, expected_val in exp_oracle.items():
        assert row_t[feat_col] == pytest.approx(expected_val, rel=1e-11, abs=1e-12), feat_col

    # 수학적 불변식: 1) 양의 가격 스케일링 불변성(무차원 모델 피처 49종) 및 표시 레벨 배수 일치  2) 인과성(미래 종가 변조 시 과거 피처 무변화)
    invariant_cols = [*PANEL_KEY_COLS, "volume", *OHLCV_MODEL_FEATURE_COLS]
    price_scaled_cols = [col for col in OHLCV_DISPLAY_LEVEL_COLS if col != "volume"]
    pd.testing.assert_frame_equal(out[invariant_cols], scaled_out[invariant_cols], rtol=1e-11, atol=1e-12)
    pd.testing.assert_frame_equal(
        out[price_scaled_cols] * scale_factor, scaled_out[price_scaled_cols], rtol=1e-11, atol=1e-12
    )
    pd.testing.assert_frame_equal(out.iloc[:t], future_shocked_out.iloc[:t])


# ==============================================================================
# 2. 다중 자산 격리 · 행 순서 불변성 · PK 중복 제거(keep="last")
# ==============================================================================
def test_ohlcv_panel_multi_asset_isolation_order_invariance_and_pk_dedup() -> None:
    # 준비 (Arrange) — 서로 다른 스케일의 2개 자산(25행씩) + 앞쪽 중복 PK(오염값) 주입 후 행 순서 무작위 셔플
    df_a = _build_deterministic_ohlcv_frame(
        job_id="asset_a", canonical_key="A", periods=25, base_price=100.0, phase=0.0
    )
    df_b = _build_deterministic_ohlcv_frame(
        job_id="asset_b", canonical_key="B", periods=25, base_price=50_000.0, phase=1.7
    )
    stale_dup = df_a.iloc[[10]].copy()
    stale_dup["close"] = 999_999.0  # 선행 중복 행은 keep="last"에 의해 최신 정상 행으로 대체되어야 함

    rng = np.random.default_rng(42)
    shuffled_body = pd.concat([df_b, df_a], ignore_index=True)
    perm = rng.permutation(len(shuffled_body))
    # 선행 중복 행을 최상단에 배치해 실제 정상 행보다 항상 앞에 위치하도록 고정
    combined_input = pd.concat([stale_dup, shuffled_body.iloc[perm]], ignore_index=True)
    combined_input.index = pd.Index([f"row_{i}" for i in range(len(combined_input))])

    # 실행 (Act) — 통합 패널 연산 vs 자산별 단독 연산
    combined_out = compute_ohlcv_panel_features(combined_input)
    solo_a = compute_ohlcv_panel_features(df_a)
    solo_b = compute_ohlcv_panel_features(df_b)

    # 검증 (Assert) — 출력 정렬(trade_date, job_id) 준수 및 그룹 간 경계 시프트 누수 0건(단독 연산과 완전 일치)
    expected_sort = combined_out.sort_values(["trade_date", "job_id"], kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(combined_out, expected_sort)

    part_a = combined_out.loc[combined_out["job_id"] == "asset_a"].reset_index(drop=True)
    part_b = combined_out.loc[combined_out["job_id"] == "asset_b"].reset_index(drop=True)
    pd.testing.assert_frame_equal(part_a, solo_a)
    pd.testing.assert_frame_equal(part_b, solo_b)


# ==============================================================================
# 3. Categorical 키 · 혼합 날짜/TZ 정규화 · 선택 컬럼 미보유 격리
# ==============================================================================
def test_ohlcv_panel_categorical_keys_mixed_dates_and_missing_optional_columns() -> None:
    # 준비 (Arrange) — 1) 필수 3컬럼만 보유(canonical_key·OHLV·선물 미보유)  2) 역순 Categorical + 혼합 날짜/TZ
    minimal_df = pd.DataFrame(
        {
            "trade_date": pd.date_range("2025-01-02", periods=3, freq="B", tz="Asia/Seoul"),
            "job_id": ["idx_fx"] * 3,
            "close": [1300.0, 1313.0, 1326.13],
        }
    )
    mixed_cat_df = pd.DataFrame(
        {
            "trade_date": [
                "2025-01-02",
                "2025/01/03 15:30:00",
                "2025-01-06T09:00:00+09:00",
                "2025-01-07T00:00:00+00:00",
            ],
            "job_id": pd.Categorical(
                ["asset_z", "asset_a", "asset_z", "asset_a"],
                categories=["asset_z", "asset_a", "unused_cat"],
                ordered=True,
            ),
            "canonical_key": pd.Categorical(
                ["CANON_Z", np.nan, "CANON_Z", "CANON_A"],
                categories=["CANON_Z", "CANON_A"],
            ),
            "close": [100.0, 200.0, 110.0, 220.0],
        }
    )
    cat_backup = mixed_cat_df.copy(deep=True)

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        min_out = compute_ohlcv_panel_features(minimal_df)
        cat_out = compute_ohlcv_panel_features(mixed_cat_df)

    # 검증 (Assert) — 1) 선택 컬럼 미보유 시 NaN 채움 + canonical_key 폴백 + tz-naive 자정 정규화
    assert tuple(min_out.columns) == OHLCV_PANEL_OUTPUT_COLS
    assert min_out["trade_date"].dt.tz is None
    assert min_out["trade_date"].tolist() == list(pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]))
    assert min_out["canonical_key"].tolist() == ["idx_fx"] * 3
    for absent_feat in (
        "intraday_range_ratio",
        "volume_ratio_20d",
        "trading_value_ratio_20d",
        "futures_basis_ratio",
        "futures_intraday_range_ratio",
    ):
        assert min_out[absent_feat].isna().all()
    assert min_out.loc[1, "log_return_1d"] == pytest.approx(math.log(1313.0 / 1300.0))

    # 2) Categorical 원본 불변·object 정규화·결측 canonical_key 폴백·혼합 TZ 침묵 NaT 탈락 0건
    pd.testing.assert_frame_equal(mixed_cat_df, cat_backup)
    assert len(cat_out) == 4
    assert cat_out["job_id"].dtype == np.dtype("object")
    assert cat_out["canonical_key"].dtype == np.dtype("object")
    assert cat_out["trade_date"].tolist() == list(
        pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    )
    # 2025-01-03 행의 결측 canonical_key가 job_id("asset_a")로 안전 폴백되었는지 확인
    jan03_row = cat_out.loc[cat_out["trade_date"] == pd.Timestamp("2025-01-03")].iloc[0]
    assert jan03_row["job_id"] == "asset_a"
    assert jan03_row["canonical_key"] == "asset_a"
    jan06_row = cat_out.loc[cat_out["trade_date"] == pd.Timestamp("2025-01-06")].iloc[0]
    assert jan06_row["log_return_1d"] == pytest.approx(math.log(110.0 / 100.0))


# ==============================================================================
# 4. 수치 안전성(0/음수/Inf/역전 시세/상수/All-NaN/1행) 및 경고 0건
# ==============================================================================
def test_ohlcv_panel_numerical_safety_degenerate_series_and_zero_warnings() -> None:
    # 준비 (Arrange) — A) 양수 필수 컬럼 <=0·역전시세·극소분모·전량결측 volume 분리 배치  B) 상수40행(volume/tv <=0 포함)·경계20/21행·꼬리NaN·1행·All-NaN
    dates_8 = pd.date_range("2025-01-02", periods=8, freq="B")
    corrupt_df = pd.DataFrame(
        {
            "trade_date": dates_8,
            "job_id": ["corrupt"] * 8,
            "open": [100.0, 100.0, 1e-12, 100.0, -10.0, 100.0, 100.0, 100.0],
            "high": [95.0, 100.0, 105.0, 110.0, 110.0, -5.0, 110.0, 105.0],
            "low": [105.0, 100.0, 95.0, 90.0, 90.0, -10.0, -5.0, 95.0],
            "close": [0.0, -50.0, np.inf, 100.0, 100.0, 100.0, 100.0, np.nan],
            "volume": [np.nan] * 8,
            "trading_value": [0.0, -10.0, np.nan, 500.0, np.inf, 500.0, 500.0, 500.0],
            "futures_prev_open": [100.0, 100.0, 100.0, 102.0, 0.0, -1.0, 100.0, 100.0],
            "futures_prev_high": [101.0, 101.0, 101.0, 99.0, 105.0, 105.0, -5.0, 105.0],
            "futures_prev_low": [99.0, 99.0, 99.0, 103.0, 95.0, 95.0, -10.0, 95.0],
        }
    )

    dates_45 = pd.date_range("2025-01-02", periods=45, freq="B")
    # 유효 25행 후 20행 전량 NaN 꼬리를 배치해 eligible_moments 그룹 내 All-NaN 롤링 창 경고 차단까지 검증
    trailing_nan_closes = [100.0 + i * 1.5 + (i % 3) for i in range(25)] + [np.nan] * 20
    # 40행 상수 시세에 정상 거래량(0..37행) 후 0.0(38행)·음수(39행)를 배치해 volume/trading_value <= 0 격리 검증
    const_volumes = [1_000.0] * 38 + [0.0, -5.0]
    const_trading_values = [250_000.0] * 38 + [0.0, -10.0]
    const_and_short_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "trade_date": dates_45[:40],
                    "job_id": ["const_40"] * 40,
                    "close": [250.0] * 40,
                    "volume": const_volumes,
                    "trading_value": const_trading_values,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates_45,
                    "job_id": ["eligible_trailing_nan"] * 45,
                    "close": trailing_nan_closes,
                }
            ),
            # eligible_moments(count >= 20) 임계치 ±1 경계 대표 2건: 20행(count=19) vs 21행(count=20)
            pd.DataFrame(
                {
                    "trade_date": dates_45[:20],
                    "job_id": ["boundary_20_rows"] * 20,
                    "close": [100.0 + i * 1.5 + (i % 3) for i in range(20)],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates_45[:21],
                    "job_id": ["boundary_21_rows"] * 21,
                    "close": [100.0 + i * 1.5 + (i % 3) for i in range(21)],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": [dates_45[0]],
                    "job_id": ["single_row"],
                    "close": [100.0],
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates_45[:5],
                    "job_id": ["all_nan_5"] * 5,
                    "close": [np.nan] * 5,
                }
            ),
        ],
        ignore_index=True,
    )

    # 실행 (Act) — RuntimeWarning·FutureWarning 전면 차단 상태에서 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", FutureWarning)
        corrupt_out = compute_ohlcv_panel_features(corrupt_df)
        mixed_out = compute_ohlcv_panel_features(const_and_short_df)

    # 검증 (Assert) — 1) 어떤 피처 컬럼에도 ±inf 미생성, 양수 필수 컬럼 <=0·역전시세·극소분모·전량결측 거래량 격리
    for frame in (corrupt_out, mixed_out):
        feat_vals = frame.loc[:, list(OHLCV_PANEL_FEATURE_COLS)].to_numpy(dtype=np.float64)
        assert not np.isinf(feat_vals).any()

    assert pd.isna(corrupt_out.loc[0, "intraday_range_ratio"])  # high < low 역전 시세 격리
    assert corrupt_out.loc[1, "intraday_range_ratio"] == pytest.approx(0.0)  # high == low -> 0.0
    assert pd.isna(corrupt_out.loc[2, "intraday_range_ratio"])  # open=1e-12 <= 1e-8 격리
    assert corrupt_out.loc[3, "intraday_range_ratio"] == pytest.approx(0.2)  # (110 - 90) / 100
    assert corrupt_out.loc[3, "futures_basis_ratio"] == pytest.approx(0.02)
    assert pd.isna(corrupt_out.loc[3, "futures_intraday_range_ratio"])  # 선물 역전 시세 격리
    # 정상 양수 close(100.0) 행에 분리 배치한 <= 0 가격·선물 컬럼 격리 단언
    assert pd.isna(corrupt_out.loc[4, "intraday_range_ratio"])  # open=-10.0 격리
    assert pd.isna(corrupt_out.loc[4, "futures_basis_ratio"])  # futures_prev_open=0.0 격리
    assert pd.isna(corrupt_out.loc[4, "futures_intraday_range_ratio"])  # futures_prev_open=0.0 격리
    assert pd.isna(corrupt_out.loc[5, "intraday_range_ratio"])  # high=-5.0, low=-10.0(차이>0이나 비양수) 격리
    assert pd.isna(corrupt_out.loc[5, "futures_basis_ratio"])  # futures_prev_open=-1.0 격리
    assert pd.isna(corrupt_out.loc[5, "futures_intraday_range_ratio"])  # futures_prev_open=-1.0 격리
    assert pd.isna(corrupt_out.loc[6, "intraday_range_ratio"])  # low=-5.0 격리
    assert pd.isna(corrupt_out.loc[6, "futures_intraday_range_ratio"])  # futures_prev_high/low 음수 격리
    assert pd.isna(corrupt_out.loc[7, "futures_basis_ratio"])  # close=NaN 격리
    assert corrupt_out.loc[7, "futures_intraday_range_ratio"] == pytest.approx(0.1)
    assert corrupt_out["volume_ratio_20d"].isna().all()
    # 원시 OHLCV 표시 레벨 6종 자체의 <= 0·비유한 입력 NaN 격리 및 정상 양수 행 보존 직접 단언
    assert pd.isna(corrupt_out.loc[4, "open"]) and corrupt_out.loc[3, "open"] == pytest.approx(100.0)
    assert pd.isna(corrupt_out.loc[5, "high"]) and corrupt_out.loc[3, "high"] == pytest.approx(110.0)
    assert corrupt_out.loc[[5, 6], "low"].isna().all() and corrupt_out.loc[3, "low"] == pytest.approx(90.0)
    assert corrupt_out.loc[[0, 1, 2, 7], "close"].isna().all() and corrupt_out.loc[3, "close"] == pytest.approx(100.0)
    assert corrupt_out["volume"].isna().all()
    assert corrupt_out.loc[[0, 1, 2, 4], "trading_value"].isna().all()
    assert corrupt_out.loc[3, "trading_value"] == pytest.approx(500.0)

    # 2) 상수 시계열(40행): 변동성 0 격리 및 volume/trading_value 0·음수 행 NaN 격리 검증
    const_grp = mixed_out.loc[mixed_out["job_id"] == "const_40"].reset_index(drop=True)
    const_last = const_grp.iloc[-1]
    assert const_last["log_return_1d"] == pytest.approx(0.0)
    assert const_last["ma_disparity_5d_20d"] == pytest.approx(0.0)
    assert const_last["volatility_20d"] == pytest.approx(0.0)
    assert const_last["normalized_atr_20d"] == pytest.approx(0.0)
    assert const_last["rsi_7d"] == pytest.approx(50.0)
    assert const_last["rsi_14d"] == pytest.approx(50.0)
    assert pd.isna(const_last["risk_adjusted_return_20d"])
    assert pd.isna(const_last["price_position_20d"])
    assert const_grp.loc[37, "volume"] == pytest.approx(1_000.0)
    assert const_grp.loc[37, "trading_value"] == pytest.approx(250_000.0)
    assert const_grp.loc[[38, 39], "volume"].isna().all()
    assert const_grp.loc[[38, 39], "trading_value"].isna().all()
    assert const_grp.loc[37, "volume_ratio_20d"] == pytest.approx(1.0)
    assert const_grp.loc[37, "trading_value_ratio_20d"] == pytest.approx(1.0)
    assert pd.isna(const_grp.loc[38, "volume_ratio_20d"])  # volume=0.0 격리
    assert pd.isna(const_grp.loc[38, "trading_value_ratio_20d"])  # trading_value=0.0 격리
    assert pd.isna(const_grp.loc[39, "volume_ratio_20d"])  # volume=-5.0 격리
    assert pd.isna(const_grp.loc[39, "trading_value_ratio_20d"])  # trading_value=-10.0 격리

    # 3) eligible_moments(count >= 20) 임계치 ±1 경계(20행 vs 21행) 및 꼬리 All-NaN 롤링 창 검증
    trailing_grp = mixed_out.loc[mixed_out["job_id"] == "eligible_trailing_nan"].reset_index(drop=True)
    assert np.isfinite(trailing_grp.loc[20, "return_skewness_20d"])
    assert np.isfinite(trailing_grp.loc[20, "return_kurtosis_20d"])
    assert pd.isna(trailing_grp.iloc[-1]["return_skewness_20d"])
    assert pd.isna(trailing_grp.iloc[-1]["return_kurtosis_20d"])

    b20_grp = mixed_out.loc[mixed_out["job_id"] == "boundary_20_rows"].reset_index(drop=True)
    assert b20_grp["return_skewness_20d"].isna().all()
    assert b20_grp["return_kurtosis_20d"].isna().all()

    b21_grp = mixed_out.loc[mixed_out["job_id"] == "boundary_21_rows"].reset_index(drop=True)
    assert b21_grp.iloc[:20]["return_skewness_20d"].isna().all()
    assert b21_grp.iloc[:20]["return_kurtosis_20d"].isna().all()
    assert np.isfinite(b21_grp.loc[20, "return_skewness_20d"])
    assert np.isfinite(b21_grp.loc[20, "return_kurtosis_20d"])

    single_row = mixed_out.loc[mixed_out["job_id"] == "single_row"].iloc[0]
    assert single_row["close"] == pytest.approx(100.0)
    single_row_nan_cols = [col for col in OHLCV_PANEL_FEATURE_COLS if col != "close"]
    assert single_row[single_row_nan_cols].isna().all()
    all_nan_rows = mixed_out.loc[mixed_out["job_id"] == "all_nan_5"]
    assert all_nan_rows[list(OHLCV_PANEL_FEATURE_COLS)].isna().all().all()


def test_ohlcv_panel_invalid_close_slicing_preserves_rows_rolling_and_causality() -> None:
    # 준비 (Arrange) — 67행 중 중간 5행에 무효 종가(NaN/0/음수/±inf) 주입(유효 종가 62행) + 격리 검증용 2번째 자산
    close_series_cols = [col for col in OHLCV_PANEL_FEATURE_COLS if col not in _NON_CLOSE_FEATURE_COLS]

    alpha_df = _build_deterministic_ohlcv_frame(
        job_id="asset_alpha", canonical_key="ALPHA", periods=67, base_price=100.0, phase=0.2
    )
    invalid_close_by_pos: dict[int, float] = {
        2: np.nan,
        7: 0.0,
        15: -5.0,
        33: np.inf,
        50: -np.inf,
    }
    for pos, bad_close in invalid_close_by_pos.items():
        alpha_df.loc[pos, "close"] = bad_close
    # 무효 종가 행의 거래량·거래대금이 전체 prepared 기준 20일 롤링에 실제로 반영되는지 확인하기 위해 고유값 부여
    alpha_df.loc[2, "volume"] = 5_000.0
    alpha_df.loc[2, "trading_value"] = 250_000.0

    peer_df = pd.DataFrame(
        {
            "trade_date": alpha_df["trade_date"].iloc[:4].tolist(),
            "job_id": ["asset_peer"] * 4,
            "canonical_key": ["PEER"] * 4,
            "close": [50.0, np.nan, 100.0, 200.0],
        }
    )
    combined_df = pd.concat([peer_df, alpha_df], ignore_index=True)
    backup = combined_df.copy(deep=True)

    # 독립 수리 오라클 — 유효 종가 슬라이스(62행)와 전체 prepared(67행)를 분리해 직접 손계산
    invalid_positions = sorted(invalid_close_by_pos)
    valid_positions = [pos for pos in range(len(alpha_df)) if pos not in invalid_close_by_pos]
    valid_closes = alpha_df.loc[valid_positions, "close"].to_numpy(dtype=np.float64)
    lr1_valid_oracle = np.array(
        [math.log(valid_closes[k] / valid_closes[k - 1]) for k in range(1, len(valid_closes))],
        dtype=np.float64,
    )
    exp_gap_lr1 = math.log(valid_closes[2] / valid_closes[1])  # pos=2(NaN) 건너뛴 pos=3 수익률
    exp_gap_lr5 = math.log(valid_closes[6] / valid_closes[1])  # pos=2(NaN)·pos=7(0.0) 건너뛴 pos=8 5일 수익률
    exp_lr60 = math.log(valid_closes[61] / valid_closes[1])
    exp_vol60 = float(np.std(lr1_valid_oracle[1:61], ddof=1))
    exp_ma_disp_20_60 = (float(np.mean(valid_closes[42:62])) / float(np.mean(valid_closes[2:62]))) - 1.0
    exp_last_basis = (float(alpha_df.loc[66, "futures_prev_open"]) / float(valid_closes[61])) - 1.0

    vol = alpha_df["volume"].to_numpy(dtype=np.float64)
    tv = alpha_df["trading_value"].to_numpy(dtype=np.float64)
    exp_vol_ratio_19 = float(vol[19] / np.mean(vol[:20]))
    exp_tv_ratio_19 = float(tv[19] / np.mean(tv[:20]))
    exp_intraday_33 = float(
        (alpha_df.loc[33, "high"] - alpha_df.loc[33, "low"]) / alpha_df.loc[33, "open"]
    )
    exp_fut_intraday_33 = float(
        (alpha_df.loc[33, "futures_prev_high"] - alpha_df.loc[33, "futures_prev_low"])
        / alpha_df.loc[33, "futures_prev_open"]
    )
    exp_vol_ratio_33 = float(vol[33] / np.mean(vol[14:34]))
    exp_tv_ratio_33 = float(tv[33] / np.mean(tv[14:34]))

    shocked_df = combined_df.copy(deep=True)
    last_alpha_mask = (shocked_df["job_id"] == "asset_alpha") & (
        shocked_df["trade_date"] == alpha_df.loc[66, "trade_date"]
    )
    shocked_df.loc[last_alpha_mask, "close"] = shocked_df.loc[last_alpha_mask, "close"] * 3.5

    # 실행 (Act) — 경고 수집 상태에서 원본·유효 종가 단독(fast-path)·마지막 유효 종가 변조 패널 연산
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        out = compute_ohlcv_panel_features(combined_df)
        alpha_valid_only = compute_ohlcv_panel_features(alpha_df.loc[valid_positions])
        shocked_out = compute_ohlcv_panel_features(shocked_df)

    # 검증 (Assert) — 경고 0건, 입력 불변, 행 보존, 유효 슬라이스 오라클, 비-종가 전체 기준, 자산 격리 및 누수 차단
    assert len(close_series_cols) == 40
    runtime_or_future = [
        warn for warn in caught_warnings if issubclass(warn.category, (RuntimeWarning, FutureWarning))
    ]
    assert runtime_or_future == []
    pd.testing.assert_frame_equal(combined_df, backup)

    alpha_out = out.loc[out["job_id"] == "asset_alpha"].reset_index(drop=True)
    assert len(alpha_out) == 67
    assert list(alpha_out["trade_date"]) == list(alpha_df["trade_date"])
    assert alpha_out.loc[invalid_positions, close_series_cols].isna().all().all()
    assert alpha_out.loc[invalid_positions, "futures_basis_ratio"].isna().all()

    assert pd.isna(alpha_out.loc[valid_positions[0], "log_return_1d"])
    np.testing.assert_allclose(
        alpha_out.loc[valid_positions[1:], "log_return_1d"].to_numpy(dtype=np.float64),
        lr1_valid_oracle,
        rtol=1e-12,
        atol=1e-13,
    )
    assert alpha_out.loc[3, "log_return_1d"] == pytest.approx(exp_gap_lr1, rel=1e-12, abs=1e-13)
    assert alpha_out.loc[8, "log_return_5d"] == pytest.approx(exp_gap_lr5, rel=1e-12, abs=1e-13)

    # 60일 롤링 창 붕괴 방지(마지막 유효 행에서 62행 이내 30개 종가 의존 피처 전원 유한 + 120/200일 10개 NaN + 오라클 일치)
    last_row = alpha_out.loc[66]
    warmed_close_cols = [col for col in close_series_cols if col not in _LONG_HORIZON_CLOSE_COLS]
    assert np.isfinite(last_row[warmed_close_cols].to_numpy(dtype=np.float64)).all()
    assert last_row[sorted(_LONG_HORIZON_CLOSE_COLS)].isna().all()
    assert last_row["log_return_60d"] == pytest.approx(exp_lr60, rel=1e-11, abs=1e-12)
    assert last_row["volatility_60d"] == pytest.approx(exp_vol60, rel=1e-11, abs=1e-12)
    assert last_row["ma_disparity_20d_60d"] == pytest.approx(exp_ma_disp_20_60, rel=1e-11, abs=1e-12)
    assert last_row["futures_basis_ratio"] == pytest.approx(exp_last_basis, rel=1e-11, abs=1e-12)

    # 40개 종가 시계열 피처 전체: slice-path(무효 행 포함)와 fast-path(유효 종가 단독) 차등 동치성 검증
    pd.testing.assert_frame_equal(
        alpha_out.loc[valid_positions, close_series_cols].reset_index(drop=True),
        alpha_valid_only.loc[:, close_series_cols].reset_index(drop=True),
        rtol=1e-12,
        atol=1e-13,
    )

    # 비-종가 피처는 무효 종가 행을 포함한 전체 prepared 기준 유지(pos=19는 유효 종가 17행이나 전체 20행이므로 거래량 비율 활성)
    assert pd.isna(alpha_out.loc[19, "volatility_20d"])
    assert alpha_out.loc[19, "volume_ratio_20d"] == pytest.approx(exp_vol_ratio_19, rel=1e-12)
    assert alpha_out.loc[19, "trading_value_ratio_20d"] == pytest.approx(exp_tv_ratio_19, rel=1e-12)
    assert alpha_out.loc[33, "intraday_range_ratio"] == pytest.approx(exp_intraday_33, rel=1e-12)
    assert alpha_out.loc[33, "futures_intraday_range_ratio"] == pytest.approx(exp_fut_intraday_33, rel=1e-12)
    assert alpha_out.loc[33, "volume_ratio_20d"] == pytest.approx(exp_vol_ratio_33, rel=1e-12)
    assert alpha_out.loc[33, "trading_value_ratio_20d"] == pytest.approx(exp_tv_ratio_33, rel=1e-12)

    # 비연속 인덱스 재매핑 시 타 자산 간 경계 누수 없음 및 짧은 자산(유효 3행, eligible_moments=False) 고차/장기 피처 NaN 유지
    peer_out = out.loc[out["job_id"] == "asset_peer"].reset_index(drop=True)
    peer_other_close_cols = [col for col in close_series_cols if col != "log_return_1d"]
    assert len(peer_out) == 4
    assert len(peer_other_close_cols) == 39
    assert pd.isna(peer_out.loc[0, "log_return_1d"])
    assert peer_out.loc[1, close_series_cols].isna().all()
    assert peer_out.loc[2, "log_return_1d"] == pytest.approx(math.log(100.0 / 50.0), rel=1e-12)
    assert peer_out.loc[3, "log_return_1d"] == pytest.approx(math.log(200.0 / 100.0), rel=1e-12)
    assert peer_out[peer_other_close_cols].isna().all().all()

    # 반사실 인과성: 마지막 유효 종가 변조가 이전 66행 피처에 전혀 영향을 주지 않음
    shocked_alpha_out = shocked_out.loc[shocked_out["job_id"] == "asset_alpha"].reset_index(drop=True)
    pd.testing.assert_frame_equal(alpha_out.iloc[:66], shocked_alpha_out.iloc[:66])
    assert shocked_alpha_out.loc[66, "log_return_1d"] != alpha_out.loc[66, "log_return_1d"]


def test_ohlcv_panel_all_invalid_close_preserves_rows_and_non_close_features() -> None:
    # 준비 (Arrange) — 패널 전체 종가가 무효(NaN/음수/0/±inf)인 5행 입력 + 유효 OHL/선물 컬럼
    close_series_cols = [col for col in OHLCV_PANEL_FEATURE_COLS if col not in _NON_CLOSE_FEATURE_COLS]
    dates = pd.date_range("2025-02-03", periods=5, freq="B")
    open_arr = np.array([100.0, 200.0, 50.0, 400.0, 80.0], dtype=np.float64)
    high_arr = np.array([110.0, 210.0, 55.0, 420.0, 88.0], dtype=np.float64)
    low_arr = np.array([95.0, 190.0, 50.0, 380.0, 76.0], dtype=np.float64)
    fut_open = np.array([100.0, 200.0, 100.0, 500.0, 250.0], dtype=np.float64)
    fut_high = np.array([104.0, 220.0, 102.0, 515.0, 260.0], dtype=np.float64)
    fut_low = np.array([99.0, 200.0, 97.0, 490.0, 245.0], dtype=np.float64)
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "job_id": ["all_invalid"] * 5,
            "open": open_arr,
            "high": high_arr,
            "low": low_arr,
            "close": [np.nan, -1.0, 0.0, np.inf, -np.inf],
            "futures_prev_open": fut_open,
            "futures_prev_high": fut_high,
            "futures_prev_low": fut_low,
        }
    )
    backup = df.copy(deep=True)
    expected_intraday = (high_arr - low_arr) / open_arr
    expected_fut_intraday = (fut_high - fut_low) / fut_open

    # 실행 (Act) — 전량 무효 종가 조기 반환 분기 실행
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        out = compute_ohlcv_panel_features(df)

    # 검증 (Assert) — 경고 0건, 입력 불변, 행 수 유지, 종가 의존 40피처 전량 NaN, 비-종가 유효 피처 보존
    runtime_or_future = [
        warn for warn in caught_warnings if issubclass(warn.category, (RuntimeWarning, FutureWarning))
    ]
    assert runtime_or_future == []
    pd.testing.assert_frame_equal(df, backup)
    assert len(out) == 5
    assert tuple(out.columns) == OHLCV_PANEL_OUTPUT_COLS
    assert list(out["trade_date"]) == list(dates)
    assert len(close_series_cols) == 40
    assert out[close_series_cols].isna().all().all()
    assert all(out[col].dtype == np.dtype("float64") for col in close_series_cols)
    assert out["futures_basis_ratio"].isna().all()
    np.testing.assert_allclose(out["intraday_range_ratio"], expected_intraday, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        out["futures_intraday_range_ratio"], expected_fut_intraday, rtol=1e-12, atol=1e-13
    )


# ==============================================================================
# 5. Macro 패널 13컬럼(일간 핵심 5피처) 손계산 · 음수/0 보존 · 상수 Z-Score 격리 · 그룹 격리
# ==============================================================================
def test_macro_panel_features_hand_calculated_oracle_negatives_and_isolation() -> None:
    # 준비 (Arrange) — 62일 음수·0·양수 교차 거시 시계열 + 62일 상수(1e5) 시계열 + 비유한값(±inf) 시계열 혼합
    dates = pd.date_range("2025-01-02", periods=62, freq="B")
    idx = np.arange(62, dtype=np.float64)
    neg_to_pos = -0.5 + 0.05 * idx + 0.25 * np.sin(0.3 * idx)
    neg_to_pos[0] = -0.5
    neg_to_pos[1] = 0.0
    neg_to_pos[2] = 0.5

    macro_neg = pd.DataFrame(
        {"trade_date": dates, "job_id": "macro_neg", "canonical_key": "MACRO_NEG", "value": neg_to_pos}
    )
    macro_const = pd.DataFrame(
        {"trade_date": dates, "job_id": "macro_const", "canonical_key": "MACRO_CONST", "value": [10_000.0] * 62}
    )
    macro_inf = pd.DataFrame(
        {"trade_date": dates[:3], "job_id": "macro_inf", "canonical_key": "MACRO_INF", "value": [1.0, np.inf, -np.inf]}
    )
    combined = pd.concat([macro_const, macro_inf, macro_neg], ignore_index=True).iloc[::-1].reset_index(drop=True)
    backup = combined.copy(deep=True)

    # 독립 수리 오라클 계산 (t=61)
    t = 61
    win60 = neg_to_pos[t - 59 : t + 1]
    exp_z60 = (neg_to_pos[t] - float(np.mean(win60))) / float(np.std(win60, ddof=1))

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = compute_macro_panel_features(combined)
        solo_neg = compute_macro_panel_features(macro_neg)

    # 검증 (Assert) — 입력 원본 비변경, 13컬럼(available_at 포함) 스키마, 음수·0 보존, 일간 5피처 손계산, 상수 Z-Score NaN, 그룹 격리
    pd.testing.assert_frame_equal(combined, backup)
    assert len(out.columns) == 13
    assert tuple(out.columns) == MACRO_PANEL_OUTPUT_COLS
    assert out["available_at"].dtype == np.dtype("datetime64[ns]")
    assert out["available_at"].dt.tz is None
    assert all(out[col].dtype == np.dtype("float64") for col in MACRO_PANEL_FEATURE_COLS)
    assert not np.isinf(out.loc[:, list(MACRO_PANEL_FEATURE_COLS)].to_numpy(dtype=np.float64)).any()

    neg_out = out.loc[out["job_id"] == "macro_neg"].reset_index(drop=True)
    pd.testing.assert_frame_equal(neg_out, solo_neg)
    # 음수(-0.5) -> 0.0 -> 양수(+0.5) 전환이 <=0 마스킹 없이 그대로 차분되는지 검증
    assert neg_out.loc[1, "value_change_1d"] == pytest.approx(0.5)
    assert neg_out.loc[2, "value_change_1d"] == pytest.approx(0.5)
    assert neg_out.loc[t, "value_change_1d"] == pytest.approx(neg_to_pos[t] - neg_to_pos[t - 1])
    assert neg_out.loc[t, "value_change_5d"] == pytest.approx(neg_to_pos[t] - neg_to_pos[t - 5])
    assert neg_out.loc[t, "value_change_20d"] == pytest.approx(neg_to_pos[t] - neg_to_pos[t - 20])
    assert neg_out.loc[t, "value_change_60d"] == pytest.approx(neg_to_pos[t] - neg_to_pos[t - 60])
    assert neg_out.loc[t, "value_zscore_60d"] == pytest.approx(exp_z60, rel=1e-11, abs=1e-12)

    const_last = out.loc[out["job_id"] == "macro_const"].iloc[-1]
    assert const_last["value_change_1d"] == pytest.approx(0.0)
    assert const_last["value_change_60d"] == pytest.approx(0.0)
    assert pd.isna(const_last["value_zscore_60d"])  # 표준편차 0(또는 부동소수 오차 <=1e-8) 격리

    # ±inf 행은 value.notna() 선별로 제외되어 유한 1행만 잔존하고 원시 value 보존 + 모델 피처 8컬럼은 NaN
    inf_rows = out.loc[out["job_id"] == "macro_inf"].reset_index(drop=True)
    assert len(inf_rows) == 1
    assert inf_rows.loc[0, "trade_date"] == dates[0]
    assert inf_rows.loc[0, "value"] == pytest.approx(1.0)
    assert inf_rows[list(MACRO_MODEL_FEATURE_COLS)].isna().all().all()


# ==============================================================================
# 6. FRED 공휴일 NaN 롤링 리셋 차단 · 비일간 마스킹 · 혼합 TZ available_at 정밀도 보존
# ==============================================================================
def test_macro_panel_features_prevents_rolling_reset_on_fred_holiday_nans() -> None:
    # 준비 (Arrange) — 65개 유효 거시 관측치 사이에 FRED 공휴일 NaN/"." 10건 혼입
    all_dates = pd.date_range("2025-01-02", periods=75, freq="B")
    holiday_positions = {6, 14, 21, 28, 35, 42, 49, 55, 62, 68}
    valid_dates = [d for i, d in enumerate(all_dates) if i not in holiday_positions]
    idx = np.arange(len(valid_dates), dtype=np.float64)
    valid_vals = 4.0 + 0.02 * idx + 0.15 * np.sin(0.25 * idx)

    mixed_values: list[object] = []
    v_ptr = 0
    for i in range(len(all_dates)):
        if i in holiday_positions:
            mixed_values.append("." if i % 2 == 0 else np.nan)
        else:
            mixed_values.append(float(valid_vals[v_ptr]))
            v_ptr += 1

    df_with_holidays = pd.DataFrame(
        {
            "trade_date": all_dates,
            "job_id": ["fred_dgs10"] * len(all_dates),
            "canonical_key": ["DGS10"] * len(all_dates),
            "frequency": ["D"] * len(all_dates),
            "value": mixed_values,
        }
    )
    df_valid_only = pd.DataFrame(
        {
            "trade_date": valid_dates,
            "job_id": ["fred_dgs10"] * len(valid_dates),
            "canonical_key": ["DGS10"] * len(valid_dates),
            "frequency": ["D"] * len(valid_dates),
            "value": valid_vals,
        }
    )

    # 독립 수리 오라클(유효 관측 65개 중 마지막 행 t=64 기준)
    t = len(valid_vals) - 1
    win60 = valid_vals[t - 59 : t + 1]
    exp_z60 = (valid_vals[t] - float(np.mean(win60))) / float(np.std(win60, ddof=1))

    # 실행 (Act)
    out_holidays = compute_macro_panel_features(df_with_holidays)
    out_valid_only = compute_macro_panel_features(df_valid_only)

    # 검증 (Assert) — 공휴일 결측 행 혼입 여부와 무관하게 60일 롤링 리셋 0건 · 손계산 오라클 일치
    pd.testing.assert_frame_equal(out_holidays, out_valid_only)
    assert len(out_holidays) == 65
    assert out_holidays.iloc[59:]["value_zscore_60d"].notna().all()

    last_row = out_holidays.iloc[t]
    assert last_row["value_change_1d"] == pytest.approx(valid_vals[t] - valid_vals[t - 1])
    assert last_row["value_change_5d"] == pytest.approx(valid_vals[t] - valid_vals[t - 5])
    assert last_row["value_change_20d"] == pytest.approx(valid_vals[t] - valid_vals[t - 20])
    assert last_row["value_change_60d"] == pytest.approx(valid_vals[t] - valid_vals[t - 60])
    assert last_row["value_zscore_60d"] == pytest.approx(exp_z60, rel=1e-11, abs=1e-12)


def test_macro_panel_features_masks_daily_only_columns_for_non_daily_frequencies() -> None:
    # 준비 (Arrange) — 동일 65기 시계열에 일간(" d " 소문자·공백 정규화)·공백("   "/""/None) 폴백·월간(" m ")·분기(Q) 혼합 구성
    dates = pd.date_range("2020-01-31", periods=65, freq="ME")
    idx = np.arange(65, dtype=np.float64)
    vals = 100.0 + 0.5 * idx + 1.2 * np.sin(0.3 * idx)
    daily_only_df = pd.DataFrame(
        {
            "trade_date": dates,
            "job_id": ["daily_d"] * 65,
            "frequency": [" d " if i % 2 == 0 else "D" for i in range(65)],  # 마지막 행(i=64)은 " d "
            "value": vals,
        }
    )
    blank_pattern = ("   ", "", None)
    mixed_freq_df = pd.concat(
        [
            daily_only_df,
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "job_id": ["daily_blank_fallback"] * 65,
                    "frequency": [blank_pattern[i % 3] for i in range(65)],  # 끝 3행에 None/"   "/"" 모두 배치
                    "value": vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "job_id": ["monthly_cpi"] * 65,
                    "frequency": [" m "] * 65,  # 소문자·공백 정규화 동시 검증
                    "value": vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "job_id": ["quarterly_gdp"] * 65,
                    "frequency": ["Q"] * 65,
                    "value": vals,
                }
            ),
        ],
        ignore_index=True,
    )

    # 실행 (Act)
    daily_out = compute_macro_panel_features(daily_only_df)
    mixed_out = compute_macro_panel_features(mixed_freq_df)

    # 검증 (Assert) — 일간(" d "/"D")·공백("   "/""/None) 폴백은 일간 6컬럼 산출·비일간 3컬럼 NaN, 비일간(M/Q)은 일간 4컬럼 NaN·비일간 3컬럼 산출
    daily_only_cols = list(MACRO_DAILY_ONLY_COLS)
    non_daily_only_cols = list(MACRO_NON_DAILY_ONLY_COLS)
    daily_active_cols = [*MACRO_LEVEL_COLS, "value_change_1d", *MACRO_DAILY_ONLY_COLS]
    assert daily_out.iloc[-3:][daily_active_cols].notna().all().all()
    assert daily_out[non_daily_only_cols].isna().all().all()

    for daily_id in ("daily_d", "daily_blank_fallback"):
        grp = mixed_out.loc[mixed_out["job_id"] == daily_id].reset_index(drop=True)
        assert grp.iloc[-3:][daily_active_cols].notna().all().all()
        assert grp[non_daily_only_cols].isna().all().all()
        assert grp.iloc[-1]["value_change_60d"] == pytest.approx(vals[-1] - vals[-61])

    for non_daily_id in ("monthly_cpi", "quarterly_gdp"):
        grp = mixed_out.loc[mixed_out["job_id"] == non_daily_id].reset_index(drop=True)
        assert pd.isna(grp.loc[0, "value_change_1d"])
        assert grp.loc[1, "value_change_1d"] == pytest.approx(vals[1] - vals[0])
        assert grp.iloc[-1]["value_change_1d"] == pytest.approx(vals[-1] - vals[-2])
        assert grp.iloc[-1][non_daily_only_cols].notna().all()
        assert grp[daily_only_cols].isna().all().all()


def test_panel_features_preserves_mixed_tz_available_at_precision() -> None:
    # 준비 (Arrange) — 혼합 TZ(KST/UTC)·naive 초 단위·NaT 폴백이 혼재한 available_at 입력(OHLCV/Macro 공용)
    trade_dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    mixed_avail = [
        "2025-01-02T16:00:00+09:00",  # KST 2025-01-02 16:00:00
        "2025-01-02T21:00:00+00:00",  # UTC 21:00 -> KST 2025-01-03 06:00:00
        "2025-01-06 09:30:45",  # naive KST 초 단위 정밀도 보존
        pd.NaT,  # 결측 셀 -> 해당 행 trade_date 자정(2025-01-07 00:00:00) 폴백
    ]
    expected_avail = list(
        pd.to_datetime(
            [
                "2025-01-02 16:00:00",
                "2025-01-03 06:00:00",
                "2025-01-06 09:30:45",
                "2025-01-07 00:00:00",
            ]
        )
    )
    ohlcv_df = pd.DataFrame(
        {
            "trade_date": trade_dates,
            "job_id": ["asset_tz"] * 4,
            "available_at": pd.Series(mixed_avail, dtype="object"),
            "close": [100.0, 102.0, 104.0, 106.0],
        }
    )
    macro_df = pd.DataFrame(
        {
            "trade_date": trade_dates,
            "job_id": ["macro_tz"] * 4,
            "available_at": pd.Series(mixed_avail, dtype="object"),
            "value": [3.1, 3.2, 3.3, 3.4],
        }
    )

    # 실행 (Act) — OHLCV·Macro 혼합 TZ available_at 변환
    ohlcv_out = compute_ohlcv_panel_features(ohlcv_df)
    macro_out = compute_macro_panel_features(macro_df)

    # 검증 (Assert) — 혼합 TZ 일중 시각 정밀도 보존 및 NaT 셀의 trade_date 자정 폴백
    for out_df in (ohlcv_out, macro_out):
        assert out_df["available_at"].dtype == np.dtype("datetime64[ns]")
        assert out_df["available_at"].dt.tz is None
        assert list(out_df["available_at"]) == expected_avail


# ==============================================================================
# 7. 빈 입력 · 전량 무효 행 · 필수 컬럼 누락 Fail-Fast
# ==============================================================================
def test_panel_features_empty_all_invalid_and_missing_required_columns() -> None:
    # 준비 (Arrange) — 완전 빈 프레임, 필수 컬럼 보유 빈 프레임, 전량 무효 행, 필수 컬럼 누락 프레임
    empty_zero_col = pd.DataFrame()
    empty_ohlcv_schema = pd.DataFrame(columns=["trade_date", "job_id", "close"])
    empty_macro_schema = pd.DataFrame(columns=["trade_date", "job_id", "value"])
    all_invalid_ohlcv = pd.DataFrame(
        {"trade_date": ["not-a-date", "2025-01-02"], "job_id": ["a", None], "close": [100.0, 200.0]}
    )
    all_invalid_macro = pd.DataFrame(
        {"trade_date": ["bad-date", "2025-01-02"], "job_id": ["m", None], "value": [3.5, 4.0]}
    )
    all_nan_value_macro = pd.DataFrame(
        {
            "trade_date": ["2025-01-02", "2025-01-03", "2025-01-06"],
            "job_id": ["m", "m", "m"],
            "value": [np.nan, np.inf, "."],
        }
    )
    missing_close_df = pd.DataFrame(columns=["trade_date", "job_id"])  # 빈 프레임이어도 컬럼 보유 시 필수 스키마 검증
    missing_value_df = pd.DataFrame(columns=["trade_date", "job_id"])  # 빈 프레임이어도 컬럼 보유 시 필수 스키마 검증

    # 실행 (Act) — 빈/전량무효 입력 산출 및 필수 컬럼 누락 예외 수집
    ohlcv_empty_outs = [
        compute_ohlcv_panel_features(frame)
        for frame in (empty_zero_col, empty_ohlcv_schema, all_invalid_ohlcv)
    ]
    macro_empty_outs = [
        compute_macro_panel_features(frame)
        for frame in (empty_zero_col, empty_macro_schema, all_invalid_macro, all_nan_value_macro)
    ]
    with pytest.raises(RequiredColumnNotFoundError) as ohlcv_exc:
        compute_ohlcv_panel_features(missing_close_df)
    with pytest.raises(RequiredColumnNotFoundError) as macro_exc:
        compute_macro_panel_features(missing_value_df)

    # 검증 (Assert) — 빈/전량무효 입력은 표준 스키마 빈 프레임 반환, 누락 컬럼은 Fail-Fast
    for res in ohlcv_empty_outs:
        assert res.empty
        assert tuple(res.columns) == OHLCV_PANEL_OUTPUT_COLS
        assert res["trade_date"].dtype == np.dtype("datetime64[ns]")
        assert res["available_at"].dtype == np.dtype("datetime64[ns]")
        assert all(res[col].dtype == np.dtype("float64") for col in OHLCV_PANEL_FEATURE_COLS)

    for res in macro_empty_outs:
        assert res.empty
        assert tuple(res.columns) == MACRO_PANEL_OUTPUT_COLS
        assert res["trade_date"].dtype == np.dtype("datetime64[ns]")
        assert res["available_at"].dtype == np.dtype("datetime64[ns]")
        assert all(res[col].dtype == np.dtype("float64") for col in MACRO_PANEL_FEATURE_COLS)

    assert ohlcv_exc.value.details["missing_columns"] == ["close"]
    assert ohlcv_exc.value.details["task_name"] == "compute_ohlcv_panel_features"
    assert macro_exc.value.details["missing_columns"] == ["value"]
    assert macro_exc.value.details["task_name"] == "compute_macro_panel_features"


# ==============================================================================
# 8. 신규 OHLCV 피처 핵심 대표군 손계산 오라클 · 역할 파티션 · open 부재 분기
# ==============================================================================
def _manual_ewm_ignore_na(values: np.ndarray, *, alpha: float, min_periods: int) -> np.ndarray:
    """결측치 가중치 보존(ignore_na=True) 및 결측 행 마스킹 재귀 EMA 독립 오라클."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    state = np.nan
    valid_count = 0
    for i, val in enumerate(values):
        if math.isnan(val):
            continue
        valid_count += 1
        state = float(val) if valid_count == 1 else (1.0 - alpha) * state + alpha * float(val)
        if valid_count >= min_periods:
            out[i] = state
    return out


def _manual_atr_and_adx_oracle(
    safe_high: np.ndarray,
    safe_low: np.ndarray,
    close: np.ndarray,
    window: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """순수 파이썬 Wilder 점화식(ignore_na=True)으로 atr_ratio_14d 및 adx_14d 오라클을 산출한다."""
    n = len(close)
    alpha = 1.0 / float(window)
    tr = np.full(n, np.nan, dtype=np.float64)
    plus_dm = np.full(n, np.nan, dtype=np.float64)
    minus_dm = np.full(n, np.nan, dtype=np.float64)

    for i in range(1, n):
        hi, lo, prev_c = safe_high[i], safe_low[i], close[i - 1]
        if not (math.isnan(hi) or math.isnan(lo) or math.isnan(prev_c)):
            tr[i] = max(hi - lo, abs(hi - prev_c), abs(lo - prev_c))
        prev_hi, prev_lo = safe_high[i - 1], safe_low[i - 1]
        if not (math.isnan(hi) or math.isnan(lo) or math.isnan(prev_hi) or math.isnan(prev_lo) or math.isnan(tr[i])):
            up_move = hi - prev_hi
            down_move = prev_lo - lo
            plus_dm[i] = up_move if (up_move > down_move and up_move > 0.0) else 0.0
            minus_dm[i] = down_move if (down_move > up_move and down_move > 0.0) else 0.0

    atr = _manual_ewm_ignore_na(tr, alpha=alpha, min_periods=window)
    atr_ratio = np.where(np.isfinite(atr) & np.isfinite(close) & (close > 1e-8), atr / close, np.nan)
    pdm_ema = _manual_ewm_ignore_na(plus_dm, alpha=alpha, min_periods=window)
    mdm_ema = _manual_ewm_ignore_na(minus_dm, alpha=alpha, min_periods=window)

    dx = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if math.isnan(atr[i]) or atr[i] <= 1e-8 or math.isnan(pdm_ema[i]) or math.isnan(mdm_ema[i]):
            continue
        pdi = 100.0 * pdm_ema[i] / atr[i]
        mdi = 100.0 * mdm_ema[i] / atr[i]
        denom = pdi + mdi
        if denom > 1e-8:
            dx[i] = 100.0 * abs(pdi - mdi) / denom

    adx = _manual_ewm_ignore_na(dx, alpha=alpha, min_periods=window)
    return atr_ratio, adx


def test_ohlcv_new_indicators_hand_calculated_oracles_and_role_partition() -> None:
    # 준비 (Arrange) — 1) 62행 비선형 OHLCV + 2) RSI/MFI 경계(단조 상승·하락·무변화) + 3) 음수 하단 BB + 4) 201행 장기 Drawdown + 5) open 부재(high/low만 보유)
    df = _build_deterministic_ohlcv_frame(periods=62, base_price=100.0, phase=0.4)
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    tv = df["trading_value"].to_numpy(dtype=np.float64)
    t = 61

    # RSI(7/14) 독립 오라클
    deltas = np.diff(c)
    gains = np.concatenate([[np.nan], np.maximum(deltas, 0.0)])
    losses = np.concatenate([[np.nan], np.maximum(-deltas, 0.0)])
    avg_g7 = _manual_ewm_ignore_na(gains, alpha=1.0 / 7.0, min_periods=7)
    avg_l7 = _manual_ewm_ignore_na(losses, alpha=1.0 / 7.0, min_periods=7)
    avg_g14 = _manual_ewm_ignore_na(gains, alpha=1.0 / 14.0, min_periods=14)
    avg_l14 = _manual_ewm_ignore_na(losses, alpha=1.0 / 14.0, min_periods=14)
    exp_rsi7_t = 100.0 * avg_g7[t] / (avg_g7[t] + avg_l7[t])
    exp_rsi14_t = 100.0 * avg_g14[t] / (avg_g14[t] + avg_l14[t])

    # MACD(12, 26, 9) 독립 오라클 및 최초 유효 시점(idx=33)
    ema12 = _manual_ewm_ignore_na(c, alpha=2.0 / 13.0, min_periods=12)
    ema26 = _manual_ewm_ignore_na(c, alpha=2.0 / 27.0, min_periods=26)
    macd_line = ema12 - ema26
    macd_signal = _manual_ewm_ignore_na(macd_line, alpha=2.0 / 10.0, min_periods=9)
    exp_macd_hist_norm = (macd_line - macd_signal) / c

    # Bollinger Bands 6종 오라클 (t=61)
    ma20_t = float(np.mean(c[t - 19 : t + 1]))
    std20_t = float(np.std(c[t - 19 : t + 1], ddof=1))
    bb_up_t = ma20_t + 2.0 * std20_t
    bb_lo_t = ma20_t - 2.0 * std20_t
    bb_w_t = bb_up_t - bb_lo_t

    # Stochastic K/D(14), ATR/ADX, MFI 14, 60일 왜도/첨도, 갭/일중, 거래량/거래대금 5/60 비율 오라클
    stoch_k_arr = np.full(len(c), np.nan, dtype=np.float64)
    for k in range(13, len(c)):
        lo14 = float(np.min(low[k - 13 : k + 1]))
        hi14 = float(np.max(h[k - 13 : k + 1]))
        stoch_k_arr[k] = 100.0 * (c[k] - lo14) / (hi14 - lo14)
    exp_stoch_k_t = stoch_k_arr[t]
    exp_stoch_d_t = float(np.mean(stoch_k_arr[t - 2 : t + 1]))
    exp_atr_ratio, exp_adx = _manual_atr_and_adx_oracle(h, low, c, window=14)

    tp = (h + low + c) / 3.0
    rmf = tp * v
    tp_diff = np.concatenate([[np.nan], np.diff(tp)])
    pos_mf = np.where(tp_diff > 0.0, rmf, 0.0)
    neg_mf = np.where(tp_diff < 0.0, rmf, 0.0)
    pos_sum_t = float(np.sum(pos_mf[t - 13 : t + 1]))
    neg_sum_t = float(np.sum(neg_mf[t - 13 : t + 1]))
    exp_mfi_t = 100.0 * pos_sum_t / (pos_sum_t + neg_sum_t)

    lr1_all = np.diff(np.log(c))
    lr1_win60 = lr1_all[t - 60 : t]
    exp_skew60 = _manual_sample_skew(lr1_win60)
    exp_kurt60 = _manual_sample_excess_kurtosis(lr1_win60)

    # 경계 전용 멀티패널: RSI/MFI 단조 상승(100)·단조 하락(0)·무변화(50) 및 음수 하단 볼린저밴드 보호
    dates_20 = pd.date_range("2025-03-03", periods=20, freq="B")
    mono_up_c = np.linspace(100.0, 138.0, 20)
    mono_dn_c = np.linspace(138.0, 100.0, 20)
    flat_c = np.full(20, 100.0)
    neg_bb_c = np.array([10.0] * 19 + [100.0], dtype=np.float64)  # ma20=14.5, std20≈20.12 -> bb_lower < 0
    boundary_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "trade_date": dates_20,
                    "job_id": ["mono_up"] * 20,
                    "high": mono_up_c + 1.0,
                    "low": mono_up_c - 1.0,
                    "close": mono_up_c,
                    "volume": [1_000.0] * 20,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates_20,
                    "job_id": ["mono_dn"] * 20,
                    "high": mono_dn_c + 1.0,
                    "low": mono_dn_c - 1.0,
                    "close": mono_dn_c,
                    "volume": [1_000.0] * 20,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates_20,
                    "job_id": ["flat_mfi"] * 20,
                    "high": flat_c + 1.0,
                    "low": flat_c - 1.0,
                    "close": flat_c,
                    "volume": [1_000.0] * 20,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates_20,
                    "job_id": ["neg_bb"] * 20,
                    "high": neg_bb_c + 1.0,
                    "low": neg_bb_c - 1.0,
                    "close": neg_bb_c,
                    "volume": [1_000.0] * 20,
                }
            ),
        ],
        ignore_index=True,
    )

    # 201행 장기 Drawdown(20/60/120/200) 및 60일 왜도/첨도 임계치(60행 vs 61행) 경계 프레임
    # 각 창(200/120/60/20일) 전용 구간에 내림차순 피크를 배치해 idx=200에서 4개 낙폭이 상호 구별되도록 구성
    long_dates = pd.date_range("2024-01-02", periods=201, freq="B")
    long_idx = np.arange(201, dtype=np.float64)
    long_close = 100.0 + 0.1 * long_idx + 5.0 * np.sin(0.07 * long_idx) + 2.0 * np.cos(0.31 * long_idx)
    long_close[30] = 260.0  # 200일 창 전용 피크 (idx 1..80)
    long_close[100] = 220.0  # 120일 창 전용 피크 (idx 81..140)
    long_close[160] = 180.0  # 60일 창 전용 피크 (idx 141..180)
    long_close[190] = 150.0  # 20일 창 피크 (idx 181..199)
    long_close[200] = 120.0  # 마지막 행: 200d < 120d < 60d < 20d < 0.0 보장
    long_df = pd.concat(
        [
            pd.DataFrame({"trade_date": long_dates, "job_id": ["long_201"] * 201, "close": long_close}),
            pd.DataFrame({"trade_date": long_dates[:60], "job_id": ["short_60"] * 60, "close": long_close[:60]}),
        ],
        ignore_index=True,
    )

    # open 컬럼 부재 + high/low/volume 보유 입력 (panel_features has_hl=True, has_open=False 분기)
    no_open_df = df.drop(columns=["open"])

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = compute_ohlcv_panel_features(df)
        boundary_out = compute_ohlcv_panel_features(boundary_df)
        long_out = compute_ohlcv_panel_features(long_df)
        no_open_out = compute_ohlcv_panel_features(no_open_df)

    # 검증 (Assert) — 1) OHLCV/MACRO 컬럼 역할 파티션 불변식 및 핵심 대표 역할
    for role_map, output_cols, expected_keys, expected_display, expected_model in (
        (
            OHLCV_COLUMN_ROLES,
            OHLCV_PANEL_OUTPUT_COLS,
            PANEL_KEY_COLS,
            OHLCV_DISPLAY_LEVEL_COLS,
            OHLCV_MODEL_FEATURE_COLS,
        ),
        (
            MACRO_COLUMN_ROLES,
            MACRO_PANEL_OUTPUT_COLS,
            PANEL_KEY_COLS,
            MACRO_LEVEL_COLS,
            MACRO_MODEL_FEATURE_COLS,
        ),
    ):
        assert set(role_map.keys()) == set(output_cols)
        assert set(role_map.values()) == {"key", "display_level", "model_feature"}
        key_set = {k for k, v_role in role_map.items() if v_role == "key"}
        disp_set = {k for k, v_role in role_map.items() if v_role == "display_level"}
        model_set = {k for k, v_role in role_map.items() if v_role == "model_feature"}
        assert key_set.isdisjoint(disp_set) and key_set.isdisjoint(model_set) and disp_set.isdisjoint(model_set)
        assert len(key_set) + len(disp_set) + len(model_set) == len(output_cols)
        assert key_set == set(expected_keys)
        assert disp_set == set(expected_display)
        assert model_set == set(expected_model)

    assert OHLCV_COLUMN_ROLES["trade_date"] == "key"
    assert OHLCV_COLUMN_ROLES["bb_upper_20d"] == "display_level"
    assert OHLCV_COLUMN_ROLES["macd_hist_norm_12_26_9"] == "model_feature"
    assert OHLCV_COLUMN_ROLES["adx_14d"] == "model_feature"
    assert MACRO_COLUMN_ROLES["value"] == "display_level"
    assert MACRO_COLUMN_ROLES["value_yoy_pct"] == "model_feature"

    # 2) 신규 OHLCV 피처 손계산 오라클 일치 검증
    row_t = out.iloc[t]
    assert row_t["rsi_7d"] == pytest.approx(exp_rsi7_t, rel=1e-11, abs=1e-12)
    assert row_t["rsi_14d"] == pytest.approx(exp_rsi14_t, rel=1e-11, abs=1e-12)

    assert out.iloc[:33]["macd_hist_norm_12_26_9"].isna().all()
    assert np.isfinite(out.loc[33, "macd_hist_norm_12_26_9"])
    np.testing.assert_allclose(
        out.iloc[33:]["macd_hist_norm_12_26_9"].to_numpy(dtype=np.float64),
        exp_macd_hist_norm[33:],
        rtol=1e-11,
        atol=1e-12,
    )

    assert row_t["bb_upper_20d"] == pytest.approx(bb_up_t, rel=1e-11)
    assert row_t["bb_lower_20d"] == pytest.approx(bb_lo_t, rel=1e-11)
    assert row_t["bb_percent_b_20d"] == pytest.approx((c[t] - bb_lo_t) / bb_w_t, rel=1e-11)
    assert row_t["bb_bandwidth_20d"] == pytest.approx(bb_w_t / ma20_t, rel=1e-11)
    assert row_t["bb_upper_gap_20d"] == pytest.approx(c[t] / bb_up_t - 1.0, rel=1e-11)
    assert row_t["bb_lower_gap_20d"] == pytest.approx(c[t] / bb_lo_t - 1.0, rel=1e-11)

    assert row_t["stoch_k_14d"] == pytest.approx(exp_stoch_k_t, rel=1e-11)
    assert row_t["stoch_d_14d"] == pytest.approx(exp_stoch_d_t, rel=1e-11)
    assert row_t["atr_ratio_14d"] == pytest.approx(exp_atr_ratio[t], rel=1e-11)
    assert row_t["adx_14d"] == pytest.approx(exp_adx[t], rel=1e-11)
    assert 0.0 <= row_t["stoch_k_14d"] <= 100.0
    assert 0.0 <= row_t["stoch_d_14d"] <= 100.0
    assert 0.0 <= row_t["adx_14d"] <= 100.0
    assert row_t["atr_ratio_14d"] >= 0.0

    # 갭/일중 수익률 손계산 및 로그수익률 덧셈 항등식(overnight_gap + intraday == log_return_1d)
    assert row_t["overnight_gap_return"] == pytest.approx(math.log(o[t] / c[t - 1]), rel=1e-12)
    assert row_t["intraday_return"] == pytest.approx(math.log(c[t] / o[t]), rel=1e-12)
    np.testing.assert_allclose(
        (out.iloc[1:]["overnight_gap_return"] + out.iloc[1:]["intraday_return"]).to_numpy(),
        out.iloc[1:]["log_return_1d"].to_numpy(),
        rtol=1e-12,
        atol=1e-13,
    )

    assert row_t["volume_ratio_5d"] == pytest.approx(v[t] / float(np.mean(v[t - 4 : t + 1])), rel=1e-12)
    assert row_t["volume_ratio_60d"] == pytest.approx(v[t] / float(np.mean(v[t - 59 : t + 1])), rel=1e-12)
    assert row_t["trading_value_ratio_5d"] == pytest.approx(tv[t] / float(np.mean(tv[t - 4 : t + 1])), rel=1e-12)
    assert row_t["trading_value_ratio_60d"] == pytest.approx(tv[t] / float(np.mean(tv[t - 59 : t + 1])), rel=1e-12)
    assert row_t["mfi_14d"] == pytest.approx(exp_mfi_t, rel=1e-11)
    assert 0.0 <= row_t["mfi_14d"] <= 100.0
    assert row_t["return_skewness_60d"] == pytest.approx(exp_skew60, rel=1e-11, abs=1e-12)
    assert row_t["return_kurtosis_60d"] == pytest.approx(exp_kurt60, rel=1e-11, abs=1e-12)

    # 3) RSI/MFI 3대 경계(100/0/50) 및 음수 하단 볼린저밴드 보호 분기 검증
    up_last = boundary_out.loc[boundary_out["job_id"] == "mono_up"].iloc[-1]
    dn_last = boundary_out.loc[boundary_out["job_id"] == "mono_dn"].iloc[-1]
    flat_last = boundary_out.loc[boundary_out["job_id"] == "flat_mfi"].iloc[-1]
    neg_bb_last = boundary_out.loc[boundary_out["job_id"] == "neg_bb"].iloc[-1]

    assert up_last["rsi_7d"] == pytest.approx(100.0) and up_last["rsi_14d"] == pytest.approx(100.0)
    assert dn_last["rsi_7d"] == pytest.approx(0.0) and dn_last["rsi_14d"] == pytest.approx(0.0)
    assert flat_last["rsi_7d"] == pytest.approx(50.0) and flat_last["rsi_14d"] == pytest.approx(50.0)
    assert up_last["mfi_14d"] == pytest.approx(100.0)
    assert dn_last["mfi_14d"] == pytest.approx(0.0)
    assert flat_last["mfi_14d"] == pytest.approx(50.0)

    assert neg_bb_last["bb_lower_20d"] < 0.0
    assert pd.isna(neg_bb_last["bb_lower_gap_20d"])
    assert np.isfinite(neg_bb_last["bb_upper_gap_20d"])
    assert np.isfinite(neg_bb_last["bb_percent_b_20d"])
    assert np.isfinite(neg_bb_last["bb_bandwidth_20d"])

    # 4) Drawdown(20/60/120/200) 최초 활성화 경계·<= 0 불변식·상호 구별 손계산, 장기 8종 워밍업·손계산 및 60일 모멘트 임계치
    long_grp = long_out.loc[long_out["job_id"] == "long_201"].reset_index(drop=True)
    short_60_grp = long_out.loc[long_out["job_id"] == "short_60"].reset_index(drop=True)
    dd_at_200: dict[int, float] = {}
    for dd_win in (20, 60, 120, 200):
        col = f"drawdown_{dd_win}d"
        assert pd.isna(long_grp.loc[dd_win - 2, col]), col
        assert np.isfinite(long_grp.loc[dd_win - 1, col]), col
        valid_dd = long_grp[col].dropna()
        assert not valid_dd.empty and (valid_dd <= 0.0).all()
        exp_dd_last = long_close[200] / float(np.max(long_close[201 - dd_win : 201])) - 1.0
        assert long_grp.loc[200, col] == pytest.approx(exp_dd_last, rel=1e-12)
        dd_at_200[dd_win] = float(long_grp.loc[200, col])
    assert dd_at_200[200] < dd_at_200[120] < dd_at_200[60] < dd_at_200[20] < 0.0
    assert long_grp.loc[190, "drawdown_20d"] == pytest.approx(0.0)

    # 장기 8종 워밍업 경계(rolling 120/200: 118->119, 198->199 / shift·1d-return 120/200: 119->120, 199->200)
    for col_name, first_valid_idx in (
        ("ma_120d", 119),
        ("ma_disparity_60d_120d", 119),
        ("log_return_120d", 120),
        ("volatility_120d", 120),
        ("ma_200d", 199),
        ("ma_disparity_60d_200d", 199),
        ("close_ma_disparity_200d", 199),
        ("log_return_200d", 200),
    ):
        assert pd.isna(long_grp.loc[first_valid_idx - 1, col_name]), col_name
        assert np.isfinite(long_grp.loc[first_valid_idx, col_name]), col_name

    # 장기 8종 idx=200 독립 손계산 오라클 일치 검증
    exp_long_ma60 = float(np.mean(long_close[141:201]))
    exp_long_ma120 = float(np.mean(long_close[81:201]))
    exp_long_ma200 = float(np.mean(long_close[1:201]))
    long_lr1 = np.diff(np.log(long_close))
    long_oracle_200 = {
        "ma_120d": exp_long_ma120,
        "ma_200d": exp_long_ma200,
        "log_return_120d": math.log(long_close[200] / long_close[80]),
        "log_return_200d": math.log(long_close[200] / long_close[0]),
        "ma_disparity_60d_120d": exp_long_ma60 / exp_long_ma120 - 1.0,
        "ma_disparity_60d_200d": exp_long_ma60 / exp_long_ma200 - 1.0,
        "close_ma_disparity_200d": long_close[200] / exp_long_ma200 - 1.0,
        "volatility_120d": float(np.std(long_lr1[80:200], ddof=1)),
    }
    for feat_col, expected_val in long_oracle_200.items():
        assert long_grp.loc[200, feat_col] == pytest.approx(expected_val, rel=1e-11, abs=1e-12), feat_col

    assert short_60_grp["return_skewness_60d"].isna().all()
    assert short_60_grp["return_kurtosis_60d"].isna().all()
    assert np.isfinite(long_grp.loc[60, "return_skewness_60d"])
    assert np.isfinite(long_grp.loc[60, "return_kurtosis_60d"])

    # 5) open 부재 + high/low/volume 보유 입력: Stochastic/ATR/ADX/MFI 산출 & open 의존 피처 NaN 격리
    assert no_open_out["intraday_range_ratio"].isna().all()
    assert no_open_out["overnight_gap_return"].isna().all()
    assert no_open_out["intraday_return"].isna().all()
    pd.testing.assert_series_equal(no_open_out["atr_ratio_14d"], out["atr_ratio_14d"])
    pd.testing.assert_series_equal(no_open_out["adx_14d"], out["adx_14d"])
    pd.testing.assert_series_equal(no_open_out["mfi_14d"], out["mfi_14d"])


# ==============================================================================
# 9. Wilder EMA ignore_na=True + 유효 마스크 회귀 방지(역전 시세 · 연속 공휴일)
# ==============================================================================
def test_ohlcv_wilder_atr_adx_ignore_na_and_no_ghost_values_on_corrupt_hl_and_holidays() -> None:
    # 준비 (Arrange) — 45행 합성 OHLCV에 연속 역전 시세(18~19행) 및 연속 공휴일 결측(32~33행) 주입
    df = _build_deterministic_ohlcv_frame(periods=45, base_price=100.0, phase=0.25)
    # 18~19행: high < low 역전 시세 주입(close는 정상 유지)
    df.loc[[18, 19], "high"] = 90.0
    df.loc[[18, 19], "low"] = 110.0
    # 32~33행: 연속 공휴일(OHLC 전량 NaN) 주입
    df.loc[[32, 33], ["open", "high", "low", "close"]] = np.nan

    # 순수 파이썬 ignore_na=True Wilder 오라클 산출
    raw_h = df["high"].to_numpy(dtype=np.float64)
    raw_l = df["low"].to_numpy(dtype=np.float64)
    raw_c = df["close"].to_numpy(dtype=np.float64)
    valid_hl = np.isfinite(raw_h) & np.isfinite(raw_l) & (raw_h >= raw_l)
    safe_h = np.where(valid_hl, raw_h, np.nan)
    safe_l = np.where(valid_hl, raw_l, np.nan)
    exp_atr_ratio, exp_adx = _manual_atr_and_adx_oracle(safe_h, safe_l, raw_c, window=14)

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = compute_ohlcv_panel_features(df)

    # 검증 (Assert) — 역전 시세·공휴일 행 및 직후 전일 참조 결측 행 유령 값 0건 + 복귀 후 전 구간 오라클 일치
    # 1) mfi_14d 워밍업 ±1 경계, 역전 시세 직전(17행) 유한성 및 역전 시세(18~19)·공휴일(32~33) 격리 검증
    assert pd.isna(out.loc[13, "mfi_14d"]) and np.isfinite(out.loc[14, "mfi_14d"])
    assert np.isfinite(
        out.loc[17, ["stoch_k_14d", "stoch_d_14d", "mfi_14d"]].to_numpy(dtype=np.float64)
    ).all()
    assert out.loc[[18, 19, 32, 33], ["stoch_k_14d", "stoch_d_14d", "mfi_14d"]].isna().all().all()

    # 2) 역전 시세(18~19) 및 공휴일(32~33)과 공휴일 직후(34: prev_close/high/low NaN)에서 atr/adx 유령 값 미생성
    assert out.loc[[18, 19, 32, 33, 34], "atr_ratio_14d"].isna().all()
    assert out.loc[[18, 19, 20, 32, 33, 34], "adx_14d"].isna().all()
    # 20행은 close/prev_close 정상이나 prev_high/low NaN이므로 atr_ratio는 복귀, adx는 NaN 유지
    assert np.isfinite(out.loc[20, "atr_ratio_14d"])
    # 30~31행 및 공휴일 복귀 후 35~44행에서 adx_14d 정상 유한 산출 확인
    assert np.isfinite(out.loc[[30, 31, 35, 44], "adx_14d"]).all()

    # 3) 전 45행에 걸쳐 순수 파이썬 ignore_na=True 점화식과 NaN 위치·수치 완전 일치
    np.testing.assert_allclose(
        out["atr_ratio_14d"].to_numpy(dtype=np.float64),
        exp_atr_ratio,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out["adx_14d"].to_numpy(dtype=np.float64),
        exp_adx,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


# ==============================================================================
# 10. 신규 Macro 13컬럼: 원시 value · 부호 보존 1기 변화율 · 주기별 YoY(W/M/Q/S/A · D · 미등록)
# ==============================================================================
def test_macro_panel_non_daily_pct_change_sign_preservation_and_yoy_by_frequency() -> None:
    # 준비 (Arrange) — 주기별 YoY 시차(W:52, M:12, Q:4, S:2, A:1) + D + 미등록 주기("CUSTOM") 혼합 패널
    w_vals = 100.0 + np.arange(54, dtype=np.float64) * 0.5
    # 월간(M, 16행): 음수->음수 상승, 음수->양수 전환, 0 기준점(prev==0 및 prev_yoy==0) 모두 배치
    m_vals = np.array(
        [-2.0, -1.0, 1.0, 0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, -1.0, 1.0, 3.0, 4.0],
        dtype=np.float64,
    )
    q_vals = np.array([10.0, 12.0, 14.0, 16.0, 15.0, 18.0], dtype=np.float64)
    s_vals = np.array([-4.0, 2.0, -2.0, 5.0], dtype=np.float64)
    a_vals = np.array([50.0, 60.0, 54.0], dtype=np.float64)
    d_vals = np.array([3.0, 3.1, 3.2, 3.3], dtype=np.float64)
    custom_vals = np.array([10.0, 12.0, 15.0, 18.0], dtype=np.float64)

    macro_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "trade_date": pd.date_range("2024-01-05", periods=len(w_vals), freq="W-FRI"),
                    "job_id": ["macro_w"] * len(w_vals),
                    "frequency": ["W"] * len(w_vals),
                    "value": w_vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.date_range("2024-01-31", periods=len(m_vals), freq="ME"),
                    "job_id": ["macro_m"] * len(m_vals),
                    "frequency": [" m "] * len(m_vals),
                    "value": m_vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.date_range("2023-03-31", periods=len(q_vals), freq="QE"),
                    "job_id": ["macro_q"] * len(q_vals),
                    "frequency": ["Q"] * len(q_vals),
                    "value": q_vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.date_range("2023-06-30", periods=len(s_vals), freq="6ME"),
                    "job_id": ["macro_s"] * len(s_vals),
                    "frequency": ["S"] * len(s_vals),
                    "value": s_vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.date_range("2022-12-31", periods=len(a_vals), freq="YE"),
                    "job_id": ["macro_a"] * len(a_vals),
                    "frequency": ["A"] * len(a_vals),
                    "value": a_vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.date_range("2025-01-02", periods=len(d_vals), freq="B"),
                    "job_id": ["macro_d"] * len(d_vals),
                    "frequency": ["D"] * len(d_vals),
                    "value": d_vals,
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": pd.date_range("2025-01-02", periods=len(custom_vals), freq="B"),
                    "job_id": ["macro_custom"] * len(custom_vals),
                    "frequency": ["CUSTOM"] * len(custom_vals),
                    "value": custom_vals,
                }
            ),
        ],
        ignore_index=True,
    )

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = compute_macro_panel_features(macro_df)

    # 검증 (Assert) — 원시 value 보존, abs(prev) 부호 보존·0 분모 격리, 주기별 YoY 시차 오라클 및 D/미등록 마스킹
    m_out = out.loc[out["job_id"] == "macro_m"].reset_index(drop=True)
    np.testing.assert_allclose(m_out["value"].to_numpy(), m_vals)
    # 1기 변화율: abs(prev) 분모 부호 보존(-2->-1: +0.5, -1->+1: +2.0) 및 prev==0(idx=4) -> NaN
    assert pd.isna(m_out.loc[0, "value_pct_change_1p"])
    assert m_out.loc[1, "value_pct_change_1p"] == pytest.approx((-1.0 - (-2.0)) / abs(-2.0))
    assert m_out.loc[2, "value_pct_change_1p"] == pytest.approx((1.0 - (-1.0)) / abs(-1.0))
    assert m_out.loc[4, "value_change_1d"] == pytest.approx(2.0)
    assert pd.isna(m_out.loc[4, "value_pct_change_1p"])
    # 월간 YoY(lag=12): idx 11까지 NaN, idx 12(-2 -> -1: +1.0 / +0.5), idx 13(-1 -> +1: +2.0 / +2.0), idx 15(0 -> 4: +4.0 / NaN)
    assert m_out.iloc[:12]["value_yoy_change"].isna().all()
    assert m_out.loc[12, "value_yoy_change"] == pytest.approx(1.0)
    assert m_out.loc[12, "value_yoy_pct"] == pytest.approx(0.5)
    assert m_out.loc[13, "value_yoy_change"] == pytest.approx(2.0)
    assert m_out.loc[13, "value_yoy_pct"] == pytest.approx(2.0)
    assert m_out.loc[15, "value_yoy_change"] == pytest.approx(4.0)
    assert pd.isna(m_out.loc[15, "value_yoy_pct"])

    # W(52), Q(4), S(2), A(1) 시차 경계 및 손계산 오라클 일치
    for jid, vals, lag in (
        ("macro_w", w_vals, 52),
        ("macro_q", q_vals, 4),
        ("macro_s", s_vals, 2),
        ("macro_a", a_vals, 1),
    ):
        grp = out.loc[out["job_id"] == jid].reset_index(drop=True)
        assert grp.iloc[:lag]["value_yoy_change"].isna().all()
        assert grp.iloc[:lag]["value_yoy_pct"].isna().all()
        expected_chg = vals[lag:] - vals[:-lag]
        expected_pct = expected_chg / np.abs(vals[:-lag])
        np.testing.assert_allclose(grp.iloc[lag:]["value_yoy_change"].to_numpy(), expected_chg, rtol=1e-12)
        np.testing.assert_allclose(grp.iloc[lag:]["value_yoy_pct"].to_numpy(), expected_pct, rtol=1e-12)
        assert grp[list(MACRO_DAILY_ONLY_COLS)].isna().all().all()

    # 일간(D): 비일간 전용 3컬럼 전량 NaN
    d_out = out.loc[out["job_id"] == "macro_d"].reset_index(drop=True)
    assert d_out[list(MACRO_NON_DAILY_ONLY_COLS)].isna().all().all()
    assert d_out.loc[1, "value_change_1d"] == pytest.approx(0.1)

    # 미등록 비일간 주기("CUSTOM"): 일간 4컬럼 NaN, 1기 변화율 산출, YoY 2컬럼 전량 NaN
    custom_out = out.loc[out["job_id"] == "macro_custom"].reset_index(drop=True)
    assert custom_out[list(MACRO_DAILY_ONLY_COLS)].isna().all().all()
    assert custom_out.loc[1, "value_pct_change_1p"] == pytest.approx((12.0 - 10.0) / 10.0)
    assert custom_out["value_yoy_change"].isna().all()
    assert custom_out["value_yoy_pct"].isna().all()
