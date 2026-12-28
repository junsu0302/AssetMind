"""OOF Deflated Sharpe Ratio(DSR) 금융 과적합 검증 코어 단위 테스트."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, norm, skew

from src.model.evaluation import metrics
from src.model.optimization.overfit.overfit_oof_dsr import (
    evaluate_oof_dsr_overfit,
)


# ==============================================================================
# A. 독립 손계산 오라클 (K=1 · 선택 편향 감쇠 · pred_std 정합성)
# ==============================================================================
def test_dsr_single_trial_matches_hand_calculated_lo_mertens_oracle() -> None:
    # 준비 (Arrange) — h=2, N=10 (T_eff=5, df=4): 두 위상 모두 대칭 등간격 [0.01, 0.02, 0.03, 0.04, 0.05]
    # y_pred=1.0 -> 가중치 +1.0 -> 위상별 수익률 r = [0.01, 0.02, 0.03, 0.04, 0.05]:
    #   mean = 0.03, sample_var(ddof=1) = 0.00025 -> SR = 0.03 / sqrt(0.00025) = sqrt(3.6)
    #   대칭 분포 -> unbiased skew = 0.0, unbiased Pearson kurtosis = 1.8
    #   Mertens V = 1 - 0 + ((1.8 - 1.0) / 4) * 3.6 = 1.72 -> SE = sqrt(1.72 / 4) = sqrt(0.43)
    #   K=1 -> SR_0 = 0.0 -> DSR = Phi(sqrt(3.6 / 0.43)) = Phi(sqrt(360 / 43)) ~= 0.998095 > 0.80
    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    y_series = pd.Series(
        [0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.05, 0.05],
        index=dates,
        dtype=np.float64,
    )
    p_series = pd.Series(np.ones(10, dtype=np.float64), index=dates)

    # 실행 (Act)
    result = evaluate_oof_dsr_overfit(
        y_true=y_series,
        y_pred=p_series,
        trial_sharpes=[1.5],
        forecast_horizon=2,
        min_dsr_probability=0.80,
    )

    # 검증 (Assert)
    expected_sr = math.sqrt(3.6)
    expected_dsr = float(norm.cdf(math.sqrt(360.0 / 43.0)))
    assert result["expected_max_sharpe"] == pytest.approx(0.0, abs=1e-12)
    assert result["candidate_sharpe"] == pytest.approx(expected_sr, abs=1e-12)
    assert result["dsr_probability"] == pytest.approx(expected_dsr, abs=1e-12)
    assert result["num_trials"] == 1
    assert result["effective_sample_size"] == 5
    assert result["is_overfit"] is False


def test_dsr_selection_bias_deflation_flips_overfit_and_zero_variance_trials_yield_zero_sr0() -> None:
    # 준비 (Arrange) — 동일 손계산 대칭 시계열(SR=sqrt(3.6), SE=sqrt(0.43), h=2, scale=sqrt(252/2)=sqrt(126))
    y_true = np.array(
        [0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.05, 0.05],
        dtype=np.float64,
    )
    y_pred = np.ones(10, dtype=np.float64)
    trials_k1 = [6.0]
    trials_k5 = [0.0, 1.5, 3.0, 4.5, 6.0]  # 등간격 step=1.5 -> sample_std(ddof=1) = 1.5 * sqrt(2.5)
    trials_k50 = np.linspace(-20.0, 40.0, 50)
    trials_constant = [6.0, 6.0, 6.0, 6.0]

    # 실행 (Act)
    res_k1 = evaluate_oof_dsr_overfit(y_true, y_pred, trials_k1, forecast_horizon=2, min_dsr_probability=0.80)
    res_k5 = evaluate_oof_dsr_overfit(y_true, y_pred, trials_k5, forecast_horizon=2, min_dsr_probability=0.80)
    res_k50 = evaluate_oof_dsr_overfit(y_true, y_pred, trials_k50, forecast_horizon=2, min_dsr_probability=0.80)
    res_const = evaluate_oof_dsr_overfit(y_true, y_pred, trials_constant, forecast_horizon=2, min_dsr_probability=0.80)

    # 검증 (Assert) — K=5 닫힌형 검벨 기대 최대 샤프(SR_0) 및 단조 감쇠·과적합 반전 확인
    period_std_k5 = (1.5 * math.sqrt(2.5)) / math.sqrt(252.0 / 2.0)
    gamma = float(np.euler_gamma)
    z_max_5 = (1.0 - gamma) * float(norm.ppf(0.8)) + gamma * float(norm.ppf(1.0 - 1.0 / (5.0 * math.e)))
    expected_sr0_k5 = period_std_k5 * z_max_5
    expected_dsr_k5 = float(norm.cdf((math.sqrt(3.6) - expected_sr0_k5) / math.sqrt(0.43)))

    assert res_k5["expected_max_sharpe"] == pytest.approx(expected_sr0_k5, abs=1e-12)
    assert res_k5["dsr_probability"] == pytest.approx(expected_dsr_k5, abs=1e-12)

    assert res_k1["expected_max_sharpe"] == pytest.approx(0.0, abs=1e-12)
    assert res_k1["expected_max_sharpe"] < res_k5["expected_max_sharpe"] < res_k50["expected_max_sharpe"]
    assert res_k1["dsr_probability"] > res_k5["dsr_probability"] > res_k50["dsr_probability"]
    assert res_k1["is_overfit"] is False
    assert res_k50["is_overfit"] is True

    # 시행 간 분산이 0인 경우(동일 샤프 반복) SR_0 == 0.0으로 K=1과 동일 확률 유지
    assert res_const["num_trials"] == 4
    assert res_const["expected_max_sharpe"] == pytest.approx(0.0, abs=1e-12)
    assert res_const["dsr_probability"] == pytest.approx(res_k1["dsr_probability"], abs=1e-12)


def test_dsr_pred_std_aligns_position_weights_and_signal_sharpe() -> None:
    # 준비 (Arrange) — h=1, N=5 (T_eff=5, df=4): 표본 std와 크게 다른 외부 동결 pred_std=0.02 주입
    y_true = np.array([0.04, 0.02, 0.03, -0.01, 0.05], dtype=np.float64)
    y_pred = np.array([0.02, 0.01, 0.04, -0.02, 0.06], dtype=np.float64)
    frozen_std = 0.02

    # 실행 (Act)
    with_frozen = evaluate_oof_dsr_overfit(
        y_true=y_true,
        y_pred=y_pred,
        trial_sharpes=[1.0],
        forecast_horizon=1,
        min_dsr_probability=0.80,
        pred_std=frozen_std,
    )
    without_frozen = evaluate_oof_dsr_overfit(
        y_true=y_true,
        y_pred=y_pred,
        trial_sharpes=[1.0],
        forecast_horizon=1,
        min_dsr_probability=0.80,
        pred_std=None,
    )

    # 검증 (Assert) — tanh(y_pred / frozen_std) * y_true 기반 직접 닫힌형 검산 및 signal_sharpe 정합성
    frozen_returns = np.tanh(y_pred / frozen_std) * y_true
    expected_sr = float(np.mean(frozen_returns) / np.std(frozen_returns, ddof=1))
    g3 = float(skew(frozen_returns, bias=False))
    g4 = float(kurtosis(frozen_returns, fisher=False, bias=False))
    expected_se = math.sqrt((1.0 - g3 * expected_sr + ((g4 - 1.0) / 4.0) * (expected_sr ** 2)) / 4.0)
    expected_dsr = float(norm.cdf(expected_sr / expected_se))

    expected_from_metric = (
        metrics.signal_sharpe(y_true, y_pred, holding_period=1, annual_days=252.0, pred_std=frozen_std)
        / math.sqrt(252.0)
    )
    assert with_frozen["candidate_sharpe"] == pytest.approx(expected_sr, abs=1e-12)
    assert with_frozen["candidate_sharpe"] == pytest.approx(expected_from_metric, abs=1e-12)
    assert with_frozen["dsr_probability"] == pytest.approx(expected_dsr, abs=1e-12)
    assert with_frozen["is_overfit"] is False
    assert with_frozen["dsr_probability"] != pytest.approx(without_frozen["dsr_probability"], abs=1e-4)


# ==============================================================================
# B. 경계 및 수치 안전성 (Mertens 음수 분산 -> Lo 2002 폴백 · 퇴화 상수 위상 · 컨테이너 다형성)
# ==============================================================================
def test_dsr_negative_mertens_variance_falls_back_to_lo_2002_without_exploding() -> None:
    # 준비 (Arrange) — 이봉 소표본(N=5, h=1): 불편 피어슨 첨도 gamma_4 = -0.333 < 1 및 양의 왜도로
    # Mertens 분산 분자 1 - g3*SR + ((g4-1)/4)*SR^2 < 0을 공개 API 경로에서 정확히 유도
    y_true = np.array([0.9, 0.9, 0.9, 1.5, 1.5], dtype=np.float64)
    y_pred = np.ones(5, dtype=np.float64)  # std=0 -> _to_position_weights == +1.0 -> phase_returns == y_true

    # 사전 검증: 실제 Mertens 분산 분자가 엄격 음수(<= 0)임을 확인
    sr_period = float(np.mean(y_true) / np.std(y_true, ddof=1))
    g3 = float(skew(y_true, bias=False))
    g4 = float(kurtosis(y_true, fisher=False, bias=False))
    mertens_var_num = 1.0 - g3 * sr_period + ((g4 - 1.0) / 4.0) * (sr_period ** 2)
    assert mertens_var_num < 0.0

    # 실행 (Act)
    result = evaluate_oof_dsr_overfit(
        y_true=y_true,
        y_pred=y_pred,
        trial_sharpes=[sr_period * math.sqrt(252.0)],
        forecast_horizon=1,
        min_dsr_probability=0.80,
    )

    # 검증 (Assert) — Lo(2002) 보수적 분산 1 + 0.5*SR^2 폴백 적용 및 1.0 폭발 차단 확인
    lo_se = math.sqrt((1.0 + 0.5 * (sr_period ** 2)) / 4.0)
    expected_lo_dsr = float(norm.cdf(sr_period / lo_se))
    assert result["dsr_probability"] < 1.0
    assert result["dsr_probability"] == pytest.approx(expected_lo_dsr, abs=1e-12)
    assert result["candidate_sharpe"] == pytest.approx(sr_period, abs=1e-12)


def test_dsr_heterogeneous_multiphase_averaging_and_partial_degeneracy_non_multiple_length() -> None:
    # 준비 (Arrange) — h=2, N=11 (비배수 길이 -> T_eff = floor(11/2) = 5, ceil=6 변이 차단)
    # Phase 0 (6개): 대칭 등간격 vs 상수(퇴화), Phase 1 (5개): 좌편향 비정규 분포
    phase0_sym = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06], dtype=np.float64)
    phase0_const = np.full(6, 0.02, dtype=np.float64)
    phase1_skewed = np.array([-0.04, 0.03, 0.03, 0.04, 0.04], dtype=np.float64)
    y_pred = np.ones(11, dtype=np.float64)  # std=0 -> 가중치 +1.0 -> 위상 수익률 == phase_true

    y_hetero = np.empty(11, dtype=np.float64)
    y_hetero[0::2] = phase0_sym
    y_hetero[1::2] = phase1_skewed

    y_partial = np.empty(11, dtype=np.float64)
    y_partial[0::2] = phase0_const
    y_partial[1::2] = phase1_skewed

    # 실행 (Act)
    res_hetero = evaluate_oof_dsr_overfit(
        y_true=y_hetero,
        y_pred=y_pred,
        trial_sharpes=[1.0],
        forecast_horizon=2,
        min_dsr_probability=0.80,
    )
    res_partial = evaluate_oof_dsr_overfit(
        y_true=y_partial,
        y_pred=y_pred,
        trial_sharpes=[1.0],
        forecast_horizon=2,
        min_dsr_probability=0.80,
    )

    # 검증 (Assert) — (a) 이질 2위상 평균 왜도·첨도 및 floor(11/2)=5 정합성 (range(1)·ceil 변이 차단)
    sr_p0 = float(np.mean(phase0_sym) / np.std(phase0_sym, ddof=1))
    sr_p1 = float(np.mean(phase1_skewed) / np.std(phase1_skewed, ddof=1))
    sr_hetero = 0.5 * (sr_p0 + sr_p1)
    g3_p0, g4_p0 = float(skew(phase0_sym, bias=False)), float(kurtosis(phase0_sym, fisher=False, bias=False))
    g3_p1, g4_p1 = float(skew(phase1_skewed, bias=False)), float(kurtosis(phase1_skewed, fisher=False, bias=False))
    g3_avg, g4_avg = 0.5 * (g3_p0 + g3_p1), 0.5 * (g4_p0 + g4_p1)
    se_hetero = math.sqrt((1.0 - g3_avg * sr_hetero + ((g4_avg - 1.0) / 4.0) * (sr_hetero ** 2)) / 4.0)
    expected_hetero_dsr = float(norm.cdf(sr_hetero / se_hetero))
    phase0_only_se = math.sqrt((1.0 - g3_p0 * sr_hetero + ((g4_p0 - 1.0) / 4.0) * (sr_hetero ** 2)) / 4.0)
    phase0_only_dsr = float(norm.cdf(sr_hetero / phase0_only_se))

    assert res_hetero["effective_sample_size"] == 5
    assert res_hetero["candidate_sharpe"] == pytest.approx(sr_hetero, abs=1e-12)
    assert res_hetero["dsr_probability"] == pytest.approx(expected_hetero_dsr, abs=1e-12)
    assert res_hetero["dsr_probability"] != pytest.approx(phase0_only_dsr, abs=1e-3)

    # 검증 (Assert) — (b) Phase 0 상수 퇴화 건너뜀(continue) 후 Phase 1 비정규 모멘트 단독 반영
    se_partial = math.sqrt((1.0 - g3_p1 * sr_p1 + ((g4_p1 - 1.0) / 4.0) * (sr_p1 ** 2)) / 4.0)
    expected_partial_dsr = float(norm.cdf(sr_p1 / se_partial))
    gaussian_fallback_dsr = float(norm.cdf(sr_p1 / math.sqrt((1.0 + 0.5 * (sr_p1 ** 2)) / 4.0)))

    assert res_partial["effective_sample_size"] == 5
    assert res_partial["candidate_sharpe"] == pytest.approx(sr_p1, abs=1e-12)
    assert res_partial["dsr_probability"] == pytest.approx(expected_partial_dsr, abs=1e-12)
    assert res_partial["dsr_probability"] != pytest.approx(gaussian_fallback_dsr, abs=1e-2)
    assert res_partial["is_overfit"] is True


def test_dsr_degenerate_zero_and_constant_phases_fallback_to_gaussian_moments() -> None:
    # 준비 (Arrange) — 전 위상 0 예측 및 상수 수익률 퇴화 케이스 (T_eff=5)
    y_true = np.linspace(-0.02, 0.03, 10)
    zero_pred = np.zeros(10, dtype=np.float64)
    const_y = np.full(10, 0.02, dtype=np.float64)
    const_pred = np.ones(10, dtype=np.float64)

    # 실행 (Act)
    zero_res = evaluate_oof_dsr_overfit(y_true, zero_pred, trial_sharpes=[0.0], forecast_horizon=2)
    const_res = evaluate_oof_dsr_overfit(const_y, const_pred, trial_sharpes=[0.0], forecast_horizon=2)
    exact_boundary_res = evaluate_oof_dsr_overfit(
        y_true,
        zero_pred,
        trial_sharpes=[0.0],
        forecast_horizon=2,
        min_dsr_probability=0.5,
    )

    # 검증 (Assert) — NaN 없이 정규 귀무 모멘트(0.0, 3.0) 폴백 -> SR=0, SR_0=0 -> Phi(0)=0.5
    for res in (zero_res, const_res):
        assert math.isfinite(res["dsr_probability"])
        assert res["candidate_sharpe"] == pytest.approx(0.0, abs=1e-12)
        assert res["dsr_probability"] == pytest.approx(0.5, abs=1e-12)
        assert res["is_overfit"] is True
    # 엄격 부등호(dsr < min_dsr_probability) 정확 경계: 0.5 == 0.5이면 is_overfit is False
    assert exact_boundary_res["dsr_probability"] == pytest.approx(0.5, abs=1e-12)
    assert exact_boundary_res["is_overfit"] is False


def test_dsr_accepts_list_ndarray_and_series_for_trial_sharpes() -> None:
    # 준비 (Arrange)
    rng = np.random.default_rng(77)
    y_true = rng.normal(0.01, 0.03, size=15)
    y_pred = y_true + rng.normal(0.0, 0.01, size=15)
    sharpes_list = [0.3, 0.9, 1.5]
    sharpes_arr = np.array(sharpes_list, dtype=np.float64)
    sharpes_ser = pd.Series(sharpes_list, index=["t0", "t1", "t2"])

    # 실행 (Act)
    res_list = evaluate_oof_dsr_overfit(y_true, y_pred, sharpes_list, forecast_horizon=3)
    res_arr = evaluate_oof_dsr_overfit(y_true, y_pred, sharpes_arr, forecast_horizon=3)
    res_ser = evaluate_oof_dsr_overfit(y_true, y_pred, sharpes_ser, forecast_horizon=3)

    # 검증 (Assert)
    for other in (res_arr, res_ser):
        assert other["dsr_probability"] == pytest.approx(res_list["dsr_probability"], abs=1e-12)
        assert other["expected_max_sharpe"] == pytest.approx(res_list["expected_max_sharpe"], abs=1e-12)
        assert other["candidate_sharpe"] == pytest.approx(res_list["candidate_sharpe"], abs=1e-12)
        assert other["num_trials"] == 3


# ==============================================================================
# C. Fail-Fast 입력 검증 (동등 분할 대표 케이스)
# ==============================================================================
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"forecast_horizon": True}, "forecast_horizon"),
        ({"min_dsr_probability": 0.0}, "min_dsr_probability"),
        ({"min_dsr_probability": 1.0}, "min_dsr_probability"),
        ({"pred_std": 0.0}, "pred_std"),
        ({"y_true": None}, "must not be None"),
        ({"y_true": np.array(["bad"] * 10)}, "convertible to float64"),
        ({"y_true": np.ones((10, 1))}, "1D sequences"),
        ({"y_pred": np.ones(8)}, "same length"),
        ({"y_true": np.array([np.nan] + [0.01] * 9)}, "finite values"),
        ({"y_true": np.ones(9), "y_pred": np.ones(9), "forecast_horizon": 2}, "Effective non-overlapping sample size"),
        (
            {
                "y_true": pd.Series(np.ones(10), index=pd.RangeIndex(0, 10)),
                "y_pred": pd.Series(np.ones(10), index=pd.RangeIndex(1, 11)),
            },
            "indices must match",
        ),
        ({"trial_sharpes": []}, "non-empty 1D"),
        ({"trial_sharpes": "1.5"}, "non-empty 1D numeric"),
        ({"trial_sharpes": ["abc"]}, "valid numeric values"),
        ({"trial_sharpes": [1.0, float("nan")]}, "finite numeric values"),
    ],
)
def test_dsr_rejects_invalid_inputs_fail_fast(overrides: dict, match: str) -> None:
    # 준비 (Arrange)
    params = {
        "y_true": np.linspace(0.01, 0.10, 10),
        "y_pred": np.linspace(0.01, 0.10, 10),
        "trial_sharpes": [1.0],
        "forecast_horizon": 2,
        "min_dsr_probability": 0.80,
        "pred_std": None,
    }
    params.update(overrides)

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError, match=match):
        evaluate_oof_dsr_overfit(**params)  # type: ignore[arg-type]
