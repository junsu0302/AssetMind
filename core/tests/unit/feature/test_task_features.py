"""src.feature.mart.task_features(벤치마크 상대 강도 · 호라이즌 국면 적응형 타겟 엔진) 단위 테스트."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from src.common.dates import KRX_CLOSE_HOUR_KST
from src.exceptions import RequiredColumnNotFoundError, TargetGenerationError
from src.feature.mart.task_features import (
    BENCHMARK_RELATIVE_METRICS,
    DEFAULT_FORECAST_HORIZON_DAYS,
    build_target_output_cols,
    compute_benchmark_relative_features,
    compute_horizon_targets,
)


# ==============================================================================
# 1. 타겟 출력 스키마 계약 및 호라이즌 Fail-Fast
# ==============================================================================
def test_build_target_output_cols_contract_and_fail_fast() -> None:
    # 준비 (Arrange) — 기본 시평(20), 경계 최솟값(1), numpy 정수형(10) 및 비유효 입력 대표값
    invalid_horizons: tuple[object, ...] = (0, -3, True, np.bool_(False), 5.0, "20")

    # 실행 (Act)
    default_cols = build_target_output_cols()
    horizon_1_cols = build_target_output_cols(1)
    numpy_int_cols = build_target_output_cols(np.int64(10))

    # 검증 (Assert) — 7컬럼 고정 순서 계약 일치 및 bool·비정수·1 미만 즉시 ValueError
    assert DEFAULT_FORECAST_HORIZON_DAYS == 20
    assert default_cols == (
        "trade_date",
        "entity_id",
        "raw_return_20d",
        "target_return_20d",
        "target_end_date",
        "target_available_at",
        "is_confirmed",
    )
    assert horizon_1_cols[2:4] == ("raw_return_1d", "target_return_1d")
    assert numpy_int_cols[2:4] == ("raw_return_10d", "target_return_10d")

    for bad_horizon in invalid_horizons:
        with pytest.raises(ValueError, match="forecast_horizon_days"):
            build_target_output_cols(bad_horizon)  # type: ignore[arg-type]


# ==============================================================================
# 2. 벤치마크 상대 강도 5종: 결정론적 스키마 · 독립 손계산 오라클 · 입력 비변경
# ==============================================================================
def test_compute_benchmark_relative_features_hand_calc_schema_and_immutability() -> None:
    # 준비 (Arrange) — 4행 Wide 패널(자산 A 완비, 자산 B 일부 컬럼 보유, 자산 C 미존재) + 중복·자기 자신·공백 대상 목록
    dates = pd.bdate_range("2025-04-01", periods=4)
    wide_df = pd.DataFrame(
        {
            "kis_kospi_daily__log_return_5d": [0.01, -0.02, 0.03, 0.00],
            "kis_kospi_daily__log_return_20d": [0.04, 0.02, -0.01, 0.05],
            "kis_kospi_daily__log_return_60d": [0.10, 0.08, 0.06, 0.12],
            "kis_kospi_daily__volatility_20d": [0.02, 0.04, 0.025, 0.05],
            "kis_kospi_daily__ma_disparity_5d_20d": [0.01, -0.01, 0.02, 0.00],
            "asset_a__log_return_5d": [0.03, 0.00, -0.01, 0.02],
            "asset_a__log_return_20d": [0.08, 0.00, 0.015, 0.15],
            "asset_a__log_return_60d": [0.15, 0.05, 0.06, 0.22],
            "asset_a__ma_disparity_5d_20d": [0.03, 0.01, 0.00, -0.02],
            "asset_b__log_return_20d": [0.06, 0.04, 0.01, 0.10],
        },
        index=dates,
    )
    backup = wide_df.copy(deep=True)
    target_ids = [
        "asset_a",
        "kis_kospi_daily",  # 벤치마크 자기 자신 -> 제외 필수
        "  ",  # 공백 -> 제외 필수
        " asset_b ",  # 앞뒤 공백 정규화
        "asset_a",  # 중복 -> 첫 선언 위치 유지
        "asset_missing",  # 입력에 미존재 -> NaN 고정 5컬럼 생성
    ]

    # 독립 손계산 오라클 (asset_a)
    exp_a_ex5 = np.array([0.02, 0.02, -0.04, 0.02], dtype=np.float64)
    exp_a_ex20 = np.array([0.04, -0.02, 0.025, 0.10], dtype=np.float64)
    exp_a_ex60 = np.array([0.05, -0.03, 0.00, 0.10], dtype=np.float64)
    exp_a_vol_scaled = exp_a_ex20 / np.array([0.02, 0.04, 0.025, 0.05], dtype=np.float64)
    exp_a_disp = np.array([0.02, 0.02, -0.02, -0.02], dtype=np.float64)

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = compute_benchmark_relative_features(
            wide_df,
            target_job_ids=target_ids,
            benchmark_job_id=" kis_kospi_daily ",
            prefix=" rel_kr ",
        )

    # 검증 (Assert) — 입력 원본 비변경, 인덱스·결정론적 15컬럼 순서·float64 계약 및 손계산 오라클 일치
    pd.testing.assert_frame_equal(wide_df, backup)
    assert out.index.equals(dates)
    expected_cols = tuple(
        f"rel_kr__{jid}__{metric}"
        for jid in ("asset_a", "asset_b", "asset_missing")
        for metric in BENCHMARK_RELATIVE_METRICS
    )
    assert tuple(out.columns) == expected_cols
    assert all(out[col].dtype == np.dtype("float64") for col in out.columns)

    np.testing.assert_allclose(out["rel_kr__asset_a__excess_return_5d"], exp_a_ex5, rtol=1e-12)
    np.testing.assert_allclose(out["rel_kr__asset_a__excess_return_20d"], exp_a_ex20, rtol=1e-12)
    np.testing.assert_allclose(out["rel_kr__asset_a__excess_return_60d"], exp_a_ex60, rtol=1e-12)
    np.testing.assert_allclose(
        out["rel_kr__asset_a__vol_scaled_excess_return_20d"], exp_a_vol_scaled, rtol=1e-12
    )
    np.testing.assert_allclose(
        out["rel_kr__asset_a__excess_ma_disparity_5d_20d"], exp_a_disp, rtol=1e-12
    )

    # 부분 보유 자산(asset_b): 20d 초과수익·변동성 정규화만 유한, 나머지 3종은 NaN
    np.testing.assert_allclose(
        out["rel_kr__asset_b__excess_return_20d"], [0.02, 0.02, 0.02, 0.05], rtol=1e-12
    )
    np.testing.assert_allclose(
        out["rel_kr__asset_b__vol_scaled_excess_return_20d"], [1.0, 0.5, 0.8, 1.0], rtol=1e-12
    )
    assert out["rel_kr__asset_b__excess_return_5d"].isna().all()
    assert out["rel_kr__asset_b__excess_return_60d"].isna().all()
    assert out["rel_kr__asset_b__excess_ma_disparity_5d_20d"].isna().all()

    # 입력에 완전히 누락된 자산(asset_missing): 정적 5컬럼 전량 NaN
    missing_cols = [f"rel_kr__asset_missing__{m}" for m in BENCHMARK_RELATIVE_METRICS]
    assert out[missing_cols].isna().all().all()


# ==============================================================================
# 3. 벤치마크 상대 강도: 0·음수·극소·비유한 분모 격리 · 빈 대상 · 입력 Fail-Fast
# ==============================================================================
def test_compute_benchmark_relative_features_safety_empty_targets_and_validation() -> None:
    # 준비 (Arrange) — 벤치마크 변동성 0/음수/극소(<=1e-8)/Inf/NaN 및 수익률 Inf 혼입 패널
    idx = pd.Index(["r0", "r1", "r2", "r3", "r4", "r5"])
    corrupt_panel = pd.DataFrame(
        {
            "bench__log_return_20d": [0.02, 0.02, 0.02, 0.02, 0.02, np.inf],
            "bench__volatility_20d": [0.0, -0.05, 1e-12, np.inf, np.nan, 0.02],
            "asset_x__log_return_20d": [0.06, 0.06, 0.06, 0.06, 0.06, 0.06],
        },
        index=idx,
    )
    no_bench_panel = pd.DataFrame({"asset_x__log_return_20d": [0.05, 0.06]}, index=[10, 20])

    # 실행 (Act) — RuntimeWarning 전면 차단 상태에서 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out_corrupt = compute_benchmark_relative_features(
            corrupt_panel,
            target_job_ids=["asset_x"],
            benchmark_job_id="bench",
            prefix="rel",
        )
        out_no_bench = compute_benchmark_relative_features(
            no_bench_panel,
            target_job_ids=["asset_x"],
            benchmark_job_id="bench",
            prefix="rel",
        )
        out_empty_targets = compute_benchmark_relative_features(
            corrupt_panel,
            target_job_ids=["bench", "   "],
            benchmark_job_id="bench",
            prefix="rel",
        )

    # 검증 (Assert) — 비유한값 미잔존, 무효 분모만 격리, 벤치마크 부재 시 전량 NaN, 빈 대상 0컬럼 반환, 검증 Fail-Fast
    assert not np.isinf(out_corrupt.to_numpy(dtype=np.float64)).any()
    assert out_corrupt["rel__asset_x__vol_scaled_excess_return_20d"].isna().all()
    np.testing.assert_allclose(
        out_corrupt.iloc[:5]["rel__asset_x__excess_return_20d"], [0.04] * 5, rtol=1e-12
    )
    assert pd.isna(out_corrupt.loc["r5", "rel__asset_x__excess_return_20d"])

    assert out_no_bench.shape == (2, 5)
    assert out_no_bench.isna().all().all()

    assert out_empty_targets.empty
    assert len(out_empty_targets.columns) == 0
    assert out_empty_targets.index.equals(idx)

    # Fail-Fast 검증: 공백·비문자열 benchmark_job_id/prefix 및 단일 문자열 target_job_ids
    with pytest.raises(ValueError, match="benchmark_job_id"):
        compute_benchmark_relative_features(corrupt_panel, target_job_ids=["asset_x"], benchmark_job_id="  ")
    with pytest.raises(ValueError, match="prefix"):
        compute_benchmark_relative_features(corrupt_panel, target_job_ids=["asset_x"], prefix="")
    with pytest.raises(ValueError, match="target_job_ids"):
        compute_benchmark_relative_features(
            corrupt_panel, target_job_ids="asset_x", benchmark_job_id="bench"
        )


# ==============================================================================
# 4. 미래 호라이즌 타겟: 초소형 손계산 오라클 · 양방향 클램프 · KST 16:00 · 인과성
# ==============================================================================
def test_compute_horizon_targets_hand_calc_oracle_clamp_kst_and_causality() -> None:
    # 준비 (Arrange) — 10행 초소형 앵커(H=2, regime_window=4, clamp=1.5) + 앞쪽 중복 PK 오염 행 + 역순 셔플
    dates = pd.bdate_range("2025-05-01", periods=10)
    # idx 4..7 확정 구간 중 idx 4(비클램프), idx 5(상한 +1.5 클램프), idx 6(하한 -1.5 클램프), idx 7(일반) 포함 설계
    prices = np.array(
        [100.0, 102.0, 100.5, 103.0, 101.0, 102.5, 104.0, 130.0, 75.0, 78.0],
        dtype=np.float64,
    )
    horizon = 2
    regime_window = 4
    clamp_sigma = 1.5

    base_anchor = pd.DataFrame({"trade_date": dates, "adj_close": prices})
    stale_dup = pd.DataFrame({"trade_date": [dates[3]], "adj_close": [999_999.0]})
    # 선행 오염 중복 행이 앞쪽에 있고 본문이 역순이어도 keep="last" 후 날짜 오름차순 정규화 검증
    shuffled_anchor = pd.concat(
        [stale_dup, base_anchor.iloc[::-1].reset_index(drop=True)],
        ignore_index=True,
    )
    backup = shuffled_anchor.copy(deep=True)

    # 독립 순수 파이썬 손계산 오라클 (idx 4, 5, 6, 7)
    log_p = np.log(prices)
    daily_ret = np.diff(log_p)  # daily_ret[k-1] == log_p[k] - log_p[k-1]
    exp_indices = [4, 5, 6, 7]
    exp_raw: list[float] = []
    exp_target: list[float] = []
    exp_unclamped: list[float] = []
    exp_drift_at: dict[int, float] = {}
    exp_vol_at: dict[int, float] = {}
    for t in exp_indices:
        win_rets = daily_ret[t - regime_window : t]  # t-3..t 일별 수익률 4개
        drift = float(np.mean(win_rets)) * horizon
        vol = float(np.std(win_rets, ddof=1)) * math.sqrt(horizon)
        raw = float(log_p[t + horizon] - log_p[t])
        z_raw = (raw - drift) / vol
        exp_drift_at[t] = drift
        exp_vol_at[t] = vol
        exp_raw.append(raw)
        exp_unclamped.append(z_raw)
        exp_target.append(float(np.clip(z_raw, -clamp_sigma, clamp_sigma)))

    # 상한 클램프(+1.5)·하한 클램프(-1.5)·비클램프 행이 모두 존재하는지 사전 불변식 확인
    assert any(z > clamp_sigma for z in exp_unclamped)
    assert any(z < -clamp_sigma for z in exp_unclamped)
    assert any(-clamp_sigma < z < clamp_sigma for z in exp_unclamped)

    # 반사실 변조 앵커: idx 7(t=5의 T+H 종료일) 가격을 1.05배로 변경 -> 과거 idx 4 무변화 + idx 5의 과거 국면 통계(drift/vol) 무오염
    shocked_prices = prices.copy()
    shocked_prices[7] = 105.0
    shocked_anchor = pd.DataFrame({"trade_date": dates, "adj_close": shocked_prices})

    # 최소 유효 하한 경계(forecast_horizon_days=1, regime_window_days=2) 독립 손계산 오라클 (idx 2..8, 7행)
    exp_min_indices = list(range(2, 9))
    exp_min_raw: list[float] = []
    exp_min_target: list[float] = []
    for t in exp_min_indices:
        win_rets_min = daily_ret[t - 2 : t]
        drift_min = float(np.mean(win_rets_min))
        vol_min = float(np.std(win_rets_min, ddof=1))
        raw_min = float(log_p[t + 1] - log_p[t])
        exp_min_raw.append(raw_min)
        exp_min_target.append(float(np.clip((raw_min - drift_min) / vol_min, -clamp_sigma, clamp_sigma)))

    # effective_min_periods = min(20, 25) = 20 검증용 25행 앵커 (H=2, regime_window=25)
    dates_25 = pd.bdate_range("2025-01-02", periods=25)
    prices_25 = 100.0 * (1.0 + 0.005 * np.arange(25) + 0.02 * np.sin(0.6 * np.arange(25)))
    anchor_25 = pd.DataFrame({"trade_date": dates_25, "close": prices_25})

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = compute_horizon_targets(
            shuffled_anchor,
            entity_id=" KRX_TEST ",
            forecast_horizon_days=horizon,
            regime_window_days=regime_window,
            clamp_sigma=clamp_sigma,
            price_col=" adj_close ",
        )
        shocked_out = compute_horizon_targets(
            shocked_anchor,
            entity_id="KRX_TEST",
            forecast_horizon_days=horizon,
            regime_window_days=regime_window,
            clamp_sigma=clamp_sigma,
            price_col="adj_close",
        )
        out_min_bounds = compute_horizon_targets(
            base_anchor,
            entity_id="KRX_MIN",
            forecast_horizon_days=1,
            regime_window_days=2,
            clamp_sigma=clamp_sigma,
            price_col="adj_close",
        )
        out_25 = compute_horizon_targets(
            anchor_25,
            forecast_horizon_days=2,
            regime_window_days=25,
        )

    # 검증 (Assert) — 입력 불변, 7컬럼 스키마·dtype·확정 차단·KST 16:00·손계산 오라클·반사실 인과성
    pd.testing.assert_frame_equal(shuffled_anchor, backup)
    assert tuple(out.columns) == build_target_output_cols(horizon)
    assert isinstance(out.index, pd.RangeIndex)
    assert out["trade_date"].dtype == np.dtype("datetime64[ns]")
    assert out["target_end_date"].dtype == np.dtype("datetime64[ns]")
    assert out["target_available_at"].dtype == np.dtype("datetime64[ns]")
    assert out["is_confirmed"].dtype == np.dtype("bool")
    assert len(out) == 4  # idx 0..3 워밍업 미달 제외, idx 8..9 최근 H=2일 미확정 제외
    assert list(out["trade_date"]) == [dates[i] for i in exp_indices]
    assert list(out["entity_id"]) == ["KRX_TEST"] * 4
    assert out["is_confirmed"].all()

    exp_end_dates = [dates[i + horizon] for i in exp_indices]
    assert list(out["target_end_date"]) == exp_end_dates
    assert list(out["target_available_at"]) == [
        d + pd.Timedelta(hours=KRX_CLOSE_HOUR_KST) for d in exp_end_dates
    ]

    np.testing.assert_allclose(out["raw_return_2d"], exp_raw, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out["target_return_2d"], exp_target, rtol=1e-12, atol=1e-13)
    assert (out["target_return_2d"].abs() <= clamp_sigma + 1e-15).all()
    assert out.loc[1, "target_return_2d"] == pytest.approx(clamp_sigma)
    assert out.loc[2, "target_return_2d"] == pytest.approx(-clamp_sigma)

    # 반사실 인과성: idx 7 가격 변조가 idx 4 행에 영향 0 + idx 5의 과거 regime_vol·drift 무오염 증명
    pd.testing.assert_series_equal(shocked_out.iloc[0], out.iloc[0])
    shocked_raw_5 = math.log(105.0 / prices[5])
    expected_shocked_z_5 = float(
        np.clip((shocked_raw_5 - exp_drift_at[5]) / exp_vol_at[5], -clamp_sigma, clamp_sigma)
    )
    assert shocked_out.loc[1, "raw_return_2d"] == pytest.approx(shocked_raw_5, rel=1e-12)
    assert shocked_out.loc[1, "target_return_2d"] == pytest.approx(expected_shocked_z_5, rel=1e-12)

    # 최소 유효 하한 경계(forecast_horizon_days=1, regime_window_days=2): 7행(idx 2..8) 확정 및 손계산 오라클 일치
    assert tuple(out_min_bounds.columns) == build_target_output_cols(1)
    assert len(out_min_bounds) == 7
    assert list(out_min_bounds["trade_date"]) == [dates[i] for i in exp_min_indices]
    assert list(out_min_bounds["target_end_date"]) == [dates[i + 1] for i in exp_min_indices]
    assert out_min_bounds["is_confirmed"].all()
    np.testing.assert_allclose(out_min_bounds["raw_return_1d"], exp_min_raw, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_min_bounds["target_return_1d"], exp_min_target, rtol=1e-12, atol=1e-13)

    # regime_window=25 -> effective_min_periods=20 -> idx 20, 21, 22 (3행) 확정
    assert list(out_25["trade_date"]) == list(dates_25[20:23])


# ==============================================================================
# 5. 호라이즌 타겟 수치 안전성: 상수 변동성 0 격리/전방채움 · 비양수 격리 · 극단 스케일(1e-300/1e300)
# ==============================================================================
def test_compute_horizon_targets_zero_vol_ffill_nonpositive_and_extreme_price_scales() -> None:
    # 준비 (Arrange) — A) 전 구간 상수  B) 변동 후 후반 상수(vol ffill)  C) 중간 비양수 격리  D) 극단 스케일(1e-300/1e300)
    dates = pd.bdate_range("2025-06-02", periods=10)
    const_df = pd.DataFrame({"trade_date": dates, "close": [2500.0] * 10})

    # B) idx 0..3 변동 -> idx 4..7 상수(100.0) -> idx 8..9 상승(110.0)
    # window=3, min_periods=3, H=2: idx 3,4,5는 변동성 > 0, idx 6에서 daily_ret[4..6]=[0,0,0] -> std=0 -> idx 5의 expected_vol을 ffill!
    flat_mid_prices = np.array([100.0, 105.0, 101.0, 100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 112.0])
    flat_mid_df = pd.DataFrame({"trade_date": dates, "close": flat_mid_prices})
    lr_mid = np.diff(np.log(flat_mid_prices))
    # idx 5에서 유효한 직전 3개 수익률(lr_mid[2..4]: idx 3,4,5) -> std > 0 -> idx 6에 전방 채움됨
    exp_vol_5 = float(np.std(lr_mid[2:5], ddof=1)) * math.sqrt(2.0)
    exp_drift_6 = 0.0  # idx 4,5,6 수익률 모두 0.0
    exp_raw_6 = math.log(110.0 / 100.0)
    exp_target_6 = float(np.clip((exp_raw_6 - exp_drift_6) / exp_vol_5, -3.0, 3.0))

    # C) 중간 비양수/결측 가격(idx 5 = 0.0, idx 7 = -10.0) ffill=False 격리
    corrupt_prices = np.array([100.0, 103.0, 101.0, 105.0, 104.0, 0.0, 108.0, -10.0, 110.0, 112.0])
    corrupt_df = pd.DataFrame({"trade_date": dates, "close": corrupt_prices})

    # D) 극단 가격 스케일(1e-300 및 1e300) — 나눗셈 언더플로·오버플로 없이 로그 차분 스케일 불변성 확인
    base_prices = np.array([0.85, 0.89, 0.86, 0.91, 0.88, 0.94, 0.91, 0.97, 0.95, 1.00])
    base_df = pd.DataFrame({"trade_date": dates, "close": base_prices})
    tiny_df = pd.DataFrame({"trade_date": dates, "close": base_prices * 1e-300})
    huge_df = pd.DataFrame({"trade_date": dates, "close": base_prices * 1e300})

    # 실행 (Act) — RuntimeWarning 전면 차단 상태에서 5종 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out_const = compute_horizon_targets(const_df, forecast_horizon_days=2, regime_window_days=3)
        out_flat_mid = compute_horizon_targets(
            flat_mid_df, forecast_horizon_days=2, regime_window_days=3, clamp_sigma=3.0
        )
        out_corrupt = compute_horizon_targets(
            corrupt_df, forecast_horizon_days=2, regime_window_days=3
        )
        out_base = compute_horizon_targets(base_df, forecast_horizon_days=2, regime_window_days=3)
        out_tiny = compute_horizon_targets(tiny_df, forecast_horizon_days=2, regime_window_days=3)
        out_huge = compute_horizon_targets(huge_df, forecast_horizon_days=2, regime_window_days=3)

    # 검증 (Assert) — 1) 전 구간 상수 -> 빈 표준 프레임  2) 중간 상수 구간 vol ffill 오라클 일치
    assert out_const.empty
    assert tuple(out_const.columns) == build_target_output_cols(2)
    assert out_const["target_return_2d"].dtype == np.dtype("float64")
    assert out_const["is_confirmed"].dtype == np.dtype("bool")

    row_idx6 = out_flat_mid.loc[out_flat_mid["trade_date"] == dates[6]].iloc[0]
    assert row_idx6["raw_return_2d"] == pytest.approx(exp_raw_6, rel=1e-12)
    assert row_idx6["target_return_2d"] == pytest.approx(exp_target_6, rel=1e-12)

    # 3) 비양수 가격(idx 5, 7) 및 T+2가 비양수 가격에 걸린 행(idx 3, 5)은 전방 채움 없이 확정에서 제외
    corrupt_dates = set(out_corrupt["trade_date"])
    assert dates[3] not in corrupt_dates  # T+2 = idx 5 (0.0)
    assert dates[5] not in corrupt_dates  # T = idx 5 (0.0)
    assert dates[7] not in corrupt_dates  # T = idx 7 (-10.0)
    assert dates[4] in corrupt_dates  # idx 4(104.0) -> idx 6(108.0) 정상 확정

    # 4) 극단 가격(1e-300 / 1e300): RuntimeWarning 0건 + 기준 시계열과 로그수익률·표준화 타겟 완전 일치
    assert not out_base.empty
    pd.testing.assert_frame_equal(out_tiny, out_base, rtol=1e-10, atol=1e-12)
    pd.testing.assert_frame_equal(out_huge, out_base, rtol=1e-10, atol=1e-12)


# ==============================================================================
# 6. 호라이즌 타겟 빈 입력 · 필수 컬럼 누락 · 하이퍼파라미터/연산 Fail-Fast
# ==============================================================================
def test_compute_horizon_targets_empty_inputs_and_fail_fast_errors() -> None:
    # 준비 (Arrange) — 빈/무효 앵커 4종, 필수 컬럼 누락, 유효 양수 가격 전무, 중복 컬럼 장애 앵커
    valid_anchor = pd.DataFrame(
        {"trade_date": pd.bdate_range("2025-01-02", periods=5), "close": [100.0, 101.0, 102.0, 103.0, 104.0]}
    )
    empty_cases = (
        pd.DataFrame(),
        pd.DataFrame(columns=["trade_date", "close"]),
        pd.DataFrame({"trade_date": ["not-a-date", None], "close": [100.0, 101.0]}),
        pd.DataFrame({"trade_date": pd.bdate_range("2025-01-02", periods=3), "close": [100.0, 101.0, 102.0]}),
    )
    missing_col_df = pd.DataFrame(columns=["trade_date", "open"])
    all_nonpositive_df = pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2025-01-02", periods=4),
            "close": [0.0, -10.0, np.nan, np.inf],
        }
    )
    duplicate_price_col_df = pd.DataFrame(
        [[pd.Timestamp("2025-01-02"), 100.0, 100.0]],
        columns=["trade_date", "close", "close"],
    )
    invalid_param_cases: tuple[dict[str, object], ...] = (
        {"regime_window_days": 1},
        {"regime_window_days": False},
        {"entity_id": "   "},
        {"price_col": ""},
        {"clamp_sigma": 0.0},
        {"clamp_sigma": -2.0},
        {"clamp_sigma": np.nan},
        {"clamp_sigma": np.inf},
        {"clamp_sigma": True},
    )

    # 실행 (Act) — 빈 입력 실행 결과 수집 및 도메인 예외 캡처
    empty_results = [
        compute_horizon_targets(frame, forecast_horizon_days=5, regime_window_days=3)
        for frame in empty_cases
    ]
    with pytest.raises(RequiredColumnNotFoundError) as req_exc:
        compute_horizon_targets(missing_col_df, price_col="close")
    with pytest.raises(TargetGenerationError) as h_zero_exc:
        compute_horizon_targets(valid_anchor, forecast_horizon_days=0)
    with pytest.raises(TargetGenerationError) as h_bool_exc:
        compute_horizon_targets(valid_anchor, forecast_horizon_days=True)

    invalid_param_excs: list[TargetGenerationError] = []
    for invalid_kwargs in invalid_param_cases:
        with pytest.raises(TargetGenerationError) as param_exc:
            compute_horizon_targets(valid_anchor, **invalid_kwargs)  # type: ignore[arg-type]
        invalid_param_excs.append(param_exc.value)

    with pytest.raises(TargetGenerationError) as no_pos_exc:
        compute_horizon_targets(all_nonpositive_df, forecast_horizon_days=5)
    with pytest.raises(TargetGenerationError) as wrap_exc:
        compute_horizon_targets(duplicate_price_col_df, forecast_horizon_days=5)

    # 검증 (Assert) — 1) 빈/짧은/무효 날짜 입력은 표준 7컬럼 빈 DataFrame 반환
    for res in empty_results:
        assert res.empty
        assert tuple(res.columns) == build_target_output_cols(5)
        assert res["trade_date"].dtype == np.dtype("datetime64[ns]")
        assert res["target_available_at"].dtype == np.dtype("datetime64[ns]")
        assert res["raw_return_5d"].dtype == np.dtype("float64")
        assert res["is_confirmed"].dtype == np.dtype("bool")

    # 2) 필수 컬럼 누락 -> RequiredColumnNotFoundError 문맥 검증
    assert req_exc.value.details["missing_columns"] == ["close"]
    assert req_exc.value.details["task_name"] == "compute_horizon_targets"

    # 3) 하이퍼파라미터 불변식 위반 -> TargetGenerationError(문맥 horizon 및 cause 검증)
    assert h_zero_exc.value.details["target_horizon"] == 0
    assert isinstance(h_zero_exc.value.__cause__, ValueError)
    assert h_bool_exc.value.details["target_horizon"] == DEFAULT_FORECAST_HORIZON_DAYS
    assert len(invalid_param_excs) == len(invalid_param_cases)
    assert all(exc.details["target_horizon"] == DEFAULT_FORECAST_HORIZON_DAYS for exc in invalid_param_excs)

    # 4) 유효 양수 가격 전무 및 중복 가격 컬럼 내부 오류 -> TargetGenerationError 래핑 + __cause__ 보존
    assert no_pos_exc.value.details["target_horizon"] == 5
    assert wrap_exc.value.details["target_horizon"] == 5
    assert wrap_exc.value.__cause__ is not None
