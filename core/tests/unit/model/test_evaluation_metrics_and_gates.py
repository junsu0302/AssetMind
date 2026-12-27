"""src.model.evaluation 핵심 모듈(metrics, schema, model_evaluator, criteria, champion_selector, ensemble_evaluator) 단위 테스트."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.config.schemas.model import ModelConfig
from src.config.schemas.model.evaluation import (
    ChampionFallbackConfig,
    EvaluationConfig,
    EvaluationWeightsConfig,
    FactorQualityGateConfig,
    FinanceGateConfig,
    MLValidityGateConfig,
    OverfitGateConfig,
    StatisticalGateConfig,
)
from src.model.core.base.abstract_ml_regressor import AbstractMLRegressor
from src.model.evaluation import metrics
from src.model.evaluation.champion_selector import ChampionModelSelector
from src.model.evaluation.composite_score import (
    compute_layer_scores,
    get_score,
    get_trial_score,
)
from src.model.evaluation.criteria import (
    FactorQualityGate,
    FinanceGate,
    MLValidityGate,
    OverfitGate,
    StatisticalGate,
    Weights,
    build_evaluation_gates,
    check_factor_quality_gate,
    check_finance_gate,
    check_ml_validity_gate,
    check_overfit_gate,
    check_statistical_gate,
    get_score_report,
)
from src.model.evaluation.ensemble_evaluator import (
    OPTIMIZED_ENSEMBLE_NAME,
    PRE_PRUNING_ENSEMBLE_NAME,
    UNIFORM_ENSEMBLE_NAME,
    evaluate_ensemble,
)
from src.model.evaluation.model_evaluator import (
    DEFAULT_ANONYMOUS_MODEL_NAME,
    DEFAULT_HOLDING_PERIOD,
    ModelEvaluator,
)
from src.model.evaluation.schema import (
    METRIC_REGISTRY,
    EvaluationMetric,
    EvaluationResult,
    OverfittingAuditResult,
)
from src.model.optimization.overfit.overfit_oof_dsr import evaluate_oof_dsr_overfit


# ==============================================================================
# 테스트 전용 초경량 결정론적 회귀 스텁 (AbstractMLRegressor 구현체)
# ==============================================================================
class _FixedSignalRegressor(AbstractMLRegressor):
    """사전 지정된 결정론적 예측 시계열을 반환하는 경량 회귀 모델 테스트 구현체."""

    def __init__(
        self,
        model_name: str,
        predictions: pd.Series,
        pred_std: Optional[float] = None,
    ) -> None:
        super().__init__(model_name=model_name)
        self._predictions: pd.Series = predictions.copy()
        self.feature_names = ["signal_feature"]
        self.is_fitted = True
        if pred_std is not None:
            self.pred_std_: float = float(pred_std)

    def _build_estimator(self) -> Any:
        return None

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        return self._predictions.reindex(X_test.index).rename(f"{self.model_name}_prediction")


# ==============================================================================
# 공용 결정론적 합성 데이터 픽스처
# ==============================================================================
@pytest.fixture
def champion_test_bundle() -> Dict[str, Any]:
    """ChampionModelSelector 검증용 결정론적 120행(20일 호라이즌 6개 비중첩 위상) 합성 데이터 번들."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=120)
    t = np.linspace(0.0, 8.0 * np.pi, 120)
    y_values = 0.03 * np.sin(t) + rng.normal(0.0, 0.012, size=120)
    y_test = pd.Series(y_values, index=dates, name="target_return_20d")
    X_test = pd.DataFrame({"signal_feature": y_values}, index=dates)

    # 창별로 미세하게 다른 결정론적 잡음을 부여해 롤링 ICIR 표본편차 0 붕괴를 방지
    # strong_mid는 5대 게이트를 통과하되 composite_score 상한(1.395)에 포화되지 않도록 중간 수준 잡음 배정
    noise_scale = np.linspace(0.5, 1.5, 120)
    pred_high = pd.Series(
        0.92 * y_values + noise_scale * rng.normal(0.0, 0.003, size=120),
        index=dates,
    )
    pred_mid = pd.Series(
        0.65 * y_values + noise_scale * rng.normal(0.0, 0.005, size=120) + 0.018,
        index=dates,
    )
    pred_weak = pd.Series(
        -0.50 * y_values + rng.normal(0.0, 0.030, size=120),
        index=dates,
    )

    return {
        "X_test": X_test,
        "y_test": y_test,
        "models": {
            "strong_high": _FixedSignalRegressor(
                "strong_high", pred_high, pred_std=float(pred_high.std(ddof=1))
            ),
            "strong_mid": _FixedSignalRegressor(
                "strong_mid", pred_mid, pred_std=float(pred_mid.std(ddof=1))
            ),
            "weak_model": _FixedSignalRegressor(
                "weak_model", pred_weak, pred_std=float(pred_weak.std(ddof=1))
            ),
        },
    }


@pytest.fixture
def ensemble_eval_bundle() -> Dict[str, Any]:
    """evaluate_ensemble 검증용 결정론적 OOF(100행) + Holdout Test(100행), 3모델(h=2) 합성 번들."""
    rng = np.random.default_rng(101)
    n_oof = 100
    n_test = 100
    oof_dates = pd.bdate_range("2024-01-02", periods=n_oof)
    test_dates = pd.bdate_range("2024-07-01", periods=n_test)

    t_oof = np.linspace(0.0, 10.0 * np.pi, n_oof)
    t_test = np.linspace(0.0, 10.0 * np.pi, n_test)
    y_oof_arr = 0.035 * np.sin(t_oof) + rng.normal(0.0, 0.012, size=n_oof)
    y_test_arr = 0.035 * np.sin(t_test) + rng.normal(0.0, 0.012, size=n_test)

    # m_a와 m_b에 상보적(반대 부호 성분 포함) 잡음을 섞어 가중 결합 시 RMSE·분산 절감을 유도하고,
    # Fold 3에 미세 편향을 주어 oof_fold_ids 기반 fold별 점수 분산(cv_score_std > 0)이 정상 산출되게 설계
    oof_fold_bias = np.repeat([0.0, 0.0, 0.0, 0.025], n_oof // 4)
    oof_scale = np.linspace(0.6, 1.4, n_oof)
    test_scale = np.linspace(0.6, 1.4, n_test)
    shared_err_oof = oof_scale * rng.normal(0.0, 0.010, size=n_oof)
    shared_err_test = test_scale * rng.normal(0.0, 0.010, size=n_test)

    oof_predictions = pd.DataFrame(
        {
            "m_a": 0.90 * y_oof_arr + shared_err_oof + rng.normal(0.0, 0.004, size=n_oof) + oof_fold_bias,
            "m_b": 0.88 * y_oof_arr - shared_err_oof + rng.normal(0.0, 0.005, size=n_oof) + oof_fold_bias,
            "m_c": -0.25 * y_oof_arr + rng.normal(0.0, 0.025, size=n_oof),
        },
        index=oof_dates,
    )
    test_predictions = pd.DataFrame(
        {
            "m_a": 0.90 * y_test_arr + shared_err_test + rng.normal(0.0, 0.004, size=n_test),
            "m_b": 0.88 * y_test_arr - shared_err_test + rng.normal(0.0, 0.005, size=n_test),
            "m_c": -0.25 * y_test_arr + rng.normal(0.0, 0.025, size=n_test),
        },
        index=test_dates,
    )

    y_oof = pd.Series(y_oof_arr, index=oof_dates, name="y_oof")
    y_test = pd.Series(y_test_arr, index=test_dates, name="y_test")
    oof_fold_ids = pd.Series(np.repeat([0, 1, 2, 3], n_oof // 4), index=oof_dates, name="fold_id")

    optimization_package: Dict[str, Any] = {
        "initial_weights": {"m_a": 1.0 / 3.0, "m_b": 1.0 / 3.0, "m_c": 1.0 / 3.0},
        "pre_pruning_weights": {"m_a": 0.50, "m_b": 0.40, "m_c": 0.10},
        "optimal_weights": {"m_a": 0.60, "m_b": 0.40, "m_c": 0.0},
        "trial_history": [
            {"signal_sharpe": 1.2},
            {"signal_sharpe": 2.4},
            {"signal_sharpe": 3.1},
        ],
        "pruning_summary": {
            "updated_trial_sharpes": [1.0, 1.8, 2.5, 3.2],
        },
        "pbo_report": {"pbo": 0.20, "is_overfit": False},
        "metadata": {"forecast_horizon": 2},
    }

    return {
        "optimization_package": optimization_package,
        "oof_predictions": oof_predictions,
        "y_oof": y_oof,
        "test_predictions": test_predictions,
        "y_test": y_test,
        "oof_fold_ids": oof_fold_ids,
    }


# ==============================================================================
# 1. metrics.py: Layer 1~5 손계산 독립 오라클 및 수학적 불변식
# ==============================================================================
def test_metrics_layer1_mda_rmse_mae_hand_calc_and_cleaning() -> None:
    # 준비 (Arrange) — NaN/Inf 포함 6원소 쌍 -> 정제 후 유효 4쌍 손계산 오라클
    y_true = pd.Series([0.02, -0.01, 0.03, -0.04, np.nan, 0.01])
    y_pred = [0.01, 0.02, 0.05, -0.01, 0.02, np.inf]
    expected_mda = 3.0 / 4.0
    expected_rmse = float(np.sqrt((0.01**2 + (-0.03) ** 2 + (-0.02) ** 2 + (-0.03) ** 2) / 4.0))
    expected_mae = (0.01 + 0.03 + 0.02 + 0.03) / 4.0

    # 실행 (Act)
    actual_mda = metrics.mda(y_true, y_pred)
    actual_rmse = metrics.rmse(y_true, y_pred)
    actual_mae = metrics.mae(y_true, y_pred)
    df_mda = metrics.mda(pd.DataFrame({"y": [0.1, -0.2]}), pd.DataFrame({"p": [0.2, -0.1]}))

    # 검증 (Assert) — 손계산 오라클 일치, 빈/불일치 입력 0.0 안전 반환 및 미지원 타입 TypeError
    assert actual_mda == pytest.approx(expected_mda, abs=1e-12)
    assert actual_rmse == pytest.approx(expected_rmse, abs=1e-12)
    assert actual_mae == pytest.approx(expected_mae, abs=1e-12)
    assert df_mda == pytest.approx(1.0, abs=1e-12)

    assert metrics.mda([], []) == 0.0
    assert metrics.rmse([1.0, 2.0], [1.0]) == 0.0
    assert metrics.mae([np.nan, np.inf], [1.0, 2.0]) == 0.0
    with pytest.raises(TypeError, match="지원하지 않는 데이터 타입"):
        metrics.mda({"bad": 1.0}, [1.0])  # type: ignore[arg-type]


def test_metrics_rank_ic_and_icir_hand_calc_and_boundaries() -> None:
    # 준비 (Arrange) — holding_period=1(5원소) 및 holding_period=2(2위상 평균, 5원소 부분 스킵) 손계산 오라클
    # [1,2,3,4,5] vs [1,3,2,4,5] -> sum(d^2)=2 -> rho = 1 - 6*2/(5*24) = 0.9
    y_h1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    p_h1 = np.array([1.0, 3.0, 2.0, 4.0, 5.0])

    # 6원소, holding_period=2: phase0([0,2,4]) 완벽 양상관(+1.0), phase1([1,3,5]) 완벽 역상관(-1.0) -> 평균 0.0
    y_h2 = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    p_h2 = np.array([10.0, 30.0, 20.0, 20.0, 30.0, 10.0])

    # 5원소, holding_period=2: phase0 길이 3(+1.0), phase1 길이 2(< MIN_RANK_IC_SAMPLES=3 스킵) -> +1.0
    y_h2_partial = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
    p_h2_partial = np.array([10.0, 30.0, 20.0, 10.0, 30.0])

    # 롤링 ICIR: 12원소, window=6, step=3, holding_period=1 -> 3개 윈도우 [0:6], [3:9], [6:12]
    y_roll = np.arange(1.0, 13.0)
    p_roll = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 5.0, 7.0, 9.0, 8.0, 10.0, 12.0, 11.0])
    expected_window_ics = [
        float(stats.spearmanr(y_roll[s : s + 6], p_roll[s : s + 6]).statistic)
        for s in (0, 3, 6)
    ]
    expected_roll_icir = float(np.mean(expected_window_ics) / np.std(expected_window_ics, ddof=1))

    # 실행 (Act)
    ic_h1 = metrics.rank_ic(y_h1, p_h1, holding_period=1)
    ic_h2 = metrics.rank_ic(y_h2, p_h2, holding_period=2)
    ic_h2_partial = metrics.rank_ic(y_h2_partial, p_h2_partial, holding_period=2)
    ic_const = metrics.rank_ic(y_h1, np.ones_like(y_h1), holding_period=1)
    ic_short = metrics.rank_ic([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], holding_period=2)

    icir_direct = metrics.icir([0.10, 0.20, 0.30, np.nan])
    icir_rolling = metrics.icir(y_roll, p_roll, window_size=6, step_size=3, holding_period=1)

    # 검증 (Assert) — 손계산 오라클 일치 및 경계값(상수·소표본) 0.0 방어
    assert ic_h1 == pytest.approx(0.9, abs=1e-12)
    assert ic_h2 == pytest.approx(0.0, abs=1e-12)
    assert ic_h2_partial == pytest.approx(1.0, abs=1e-12)
    assert ic_const == 0.0
    assert ic_short == 0.0

    assert icir_direct == pytest.approx(0.20 / 0.10, abs=1e-12)
    assert icir_rolling == pytest.approx(expected_roll_icir, abs=1e-12)
    assert metrics.icir([0.2]) == 0.0
    assert metrics.icir([0.5, 0.5, 0.5]) == 0.0
    assert metrics.icir([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], window_size=6) == 0.0
    assert metrics.icir(y_roll[:6], y_roll[:6], window_size=6, step_size=3, holding_period=1) == 0.0


def test_metrics_constant_non_dyadic_zero_variance_guard() -> None:
    # 준비 (Arrange) — IEEE-754 비이진분수(0.2) 상수 시계열: 수학적 분산은 정확히 0이므로 0.0 반환 필수
    const_ic = [0.2, 0.2, 0.2]
    # 3개 롤링 윈도우 모두 rank_ic == 0.2로 동일한 합성 시계열
    y_const_roll = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], 3)
    p_const_roll = np.tile([2.0, 3.0, 5.0, 1.0, 4.0], 3)

    # 실행 (Act)
    direct_icir = metrics.icir(const_ic)
    rolling_icir = metrics.icir(y_const_roll, p_const_roll, window_size=5, step_size=5, holding_period=1)
    const_sharpe = metrics.signal_sharpe([0.2, 0.2, 0.2], [1.0, 1.0, 1.0], holding_period=1)

    # 검증 (Assert) — 분산 0 상수 입력에서 부동소수점 반올림 오차(3.4e-17)로 1e15~1e16 폭발 방지
    assert direct_icir == 0.0
    assert rolling_icir == 0.0
    assert const_sharpe == 0.0


def test_metrics_rank_ic_tstat_effective_dof_independent_oracle() -> None:
    # 준비 (Arrange) — 30원소 순열 구성:
    # 5개 위상(k=0..4) 각각에서 2·3번째 원소만 치환 -> 각 위상(길이 6) Spearman = 1 - 12/210 = 33/35
    # 전체(h=1, 길이 30)에서는 거리 5인 5쌍 치환 -> sum(d^2)=250 -> Spearman = 1 - 1500/26970 = 849/899
    y_true = np.arange(1.0, 31.0, dtype=np.float64)
    y_pred = y_true.copy()
    for phase in range(5):
        y_pred[5 + phase], y_pred[10 + phase] = y_pred[10 + phase], y_pred[5 + phase]

    # 독립 닫힌형(Closed-Form) 손계산 오라클
    rho_h1 = 849.0 / 899.0
    df_h1 = 30 - 2
    expected_t_h1 = float(rho_h1 * np.sqrt(df_h1 / (1.0 - rho_h1**2)))
    expected_p_h1 = float(2.0 * stats.t.sf(abs(expected_t_h1), df=df_h1))

    rho_h5 = 33.0 / 35.0
    df_h5 = (30 // 5) - 2  # T_eff = 6 -> df = 4
    expected_t_h5 = float(rho_h5 * np.sqrt(df_h5 / (1.0 - rho_h5**2)))
    expected_p_h5 = float(2.0 * stats.t.sf(abs(expected_t_h5), df=df_h5))

    # 실행 (Act)
    t_h1, p_h1 = metrics.rank_ic_tstat(y_true, y_pred, holding_period=1)
    t_h5, p_h5 = metrics.rank_ic_tstat(y_true, y_pred, holding_period=5)
    t_perfect, p_perfect = metrics.rank_ic_tstat(y_true, y_true, holding_period=5)
    t_short_20d, p_short_20d = metrics.rank_ic_tstat(np.arange(59.0), np.arange(59.0), holding_period=20)
    t_short_1d, p_short_1d = metrics.rank_ic_tstat([1.0, 2.0], [1.0, 2.0], holding_period=1)

    # 검증 (Assert) — 유효 자유도(T_eff - 2) 정확 일치, 중첩 보정 축소 효과 및 T_eff < 3 안전 반환
    assert t_h1 == pytest.approx(expected_t_h1, rel=1e-12)
    assert p_h1 == pytest.approx(expected_p_h1, rel=1e-12)
    assert t_h5 == pytest.approx(expected_t_h5, rel=1e-12)
    assert p_h5 == pytest.approx(expected_p_h5, rel=1e-12)
    assert abs(t_h5) < abs(t_h1)
    assert p_h5 > p_h1

    # 완전 상관(+1.0) 클리핑으로 분모 0 폭발 없이 유한 큰 t-stat 반환
    assert np.isfinite(t_perfect) and t_perfect > 100.0
    assert 0.0 <= p_perfect < 1e-6

    # T_eff < 3 안전 기본값 (0.0, 1.0)
    assert (t_short_20d, p_short_20d) == (0.0, 1.0)
    assert (t_short_1d, p_short_1d) == (0.0, 1.0)


def test_metrics_signal_sharpe_and_sortino_hand_calc_and_pred_std_consistency() -> None:
    # 준비 (Arrange) — 6원소 수익률·예측 벡터로 tanh 가중치 및 상수 예측(sign 폴백) 오라클 구성
    y_true = np.array([0.04, -0.02, 0.05, -0.01, 0.03, 0.02], dtype=np.float64)
    y_pred = np.array([0.02, -0.01, 0.04, 0.01, 0.03, 0.02], dtype=np.float64)
    fixed_pred_std = 0.05
    rf = 0.0252
    annual_days = 252.0

    # signal_sharpe 손계산 (holding_period=1, explicit pred_std=0.05)
    weights_fixed = np.tanh(y_pred / fixed_pred_std)
    strat_ret = weights_fixed * y_true
    expected_sharpe_fixed = float(
        np.sqrt(annual_days) * (np.mean(strat_ret) - rf / annual_days) / np.std(strat_ret, ddof=1)
    )

    # sortino_ratio 비포화 손계산 (holding_period=1, annual_days=12.0, target_return=0.024, explicit pred_std=0.05):
    # raw_dd < 0.25 * sub_std 하방 바닥선이 실제 작동하면서 클립 구간(-5.0, 5.0) 내부에 위치하도록 구성
    y_sortino = np.array([0.001, 0.001, 0.050, -0.002, 0.000, 0.001], dtype=np.float64)
    p_sortino = np.array([0.02, 0.03, 0.05, 0.02, 0.03, 0.04], dtype=np.float64)
    sortino_annual_days = 12.0
    sortino_target_return = 0.024
    sortino_ret = np.tanh(p_sortino / fixed_pred_std) * y_sortino
    sortino_excess = sortino_ret - (sortino_target_return / sortino_annual_days)
    raw_dd = float(np.sqrt(np.mean(np.minimum(0.0, sortino_excess) ** 2)))
    sortino_sub_std = float(np.std(sortino_ret, ddof=1))
    eff_dd = max(raw_dd, 0.25 * sortino_sub_std, 1e-4)
    expected_sortino_fixed = float(
        np.sqrt(sortino_annual_days) * (float(np.mean(sortino_excess)) / eff_dd)
    )

    # 상수 양의 예측 -> pred_std=None이면 std=0 -> np.sign(+1.0) 폴백 -> Buy-and-Hold 샤프와 동일
    const_pred = np.full_like(y_true, 0.05)
    expected_bh_sharpe = float(np.sqrt(annual_days) * np.mean(y_true) / np.std(y_true, ddof=1))

    # 전 구간 양수 수익률 -> 하방 바닥선(0.25 * std) + 상한 5.0 클리핑 검증
    all_pos_true = np.array([0.05, 0.06, 0.04, 0.07], dtype=np.float64)
    all_pos_pred = np.full(4, 1.0, dtype=np.float64)

    # 실행 (Act)
    sharpe_fixed = metrics.signal_sharpe(
        y_true, y_pred, holding_period=1, annual_days=annual_days, risk_free_rate=rf, pred_std=fixed_pred_std
    )
    sharpe_none = metrics.signal_sharpe(y_true, y_pred, holding_period=1, annual_days=annual_days)
    sharpe_same_std = metrics.signal_sharpe(
        y_true, y_pred, holding_period=1, annual_days=annual_days, pred_std=float(np.std(y_pred, ddof=1))
    )
    sharpe_const = metrics.signal_sharpe(y_true, const_pred, holding_period=1, annual_days=annual_days)
    sharpe_zero_pred = metrics.signal_sharpe(y_true, np.zeros_like(y_true), holding_period=1)

    sortino_fixed = metrics.sortino_ratio(
        y_sortino,
        p_sortino,
        holding_period=1,
        annual_days=sortino_annual_days,
        target_return=sortino_target_return,
        pred_std=fixed_pred_std,
    )
    sortino_clipped = metrics.sortino_ratio(all_pos_true, all_pos_pred, holding_period=1)

    # 검증 (Assert) — 손계산 오라클, pred_std 일관성, 상수 폴백, 비포화 하방 바닥선·상한 클리핑 및 소표본 0.0
    assert sharpe_fixed == pytest.approx(expected_sharpe_fixed, rel=1e-12)
    assert sharpe_none == pytest.approx(sharpe_same_std, rel=1e-12)
    assert sharpe_const == pytest.approx(expected_bh_sharpe, rel=1e-12)
    assert sharpe_zero_pred == 0.0
    assert metrics.signal_sharpe([0.01], [0.01], holding_period=1) == 0.0
    assert metrics.signal_sharpe(y_true[:3], y_pred[:3], holding_period=2) == 0.0

    assert raw_dd < 0.25 * sortino_sub_std
    assert -5.0 < sortino_fixed < 5.0
    assert sortino_fixed == pytest.approx(expected_sortino_fixed, rel=1e-12)
    assert sortino_clipped == pytest.approx(5.0, abs=1e-12)
    assert metrics.sortino_ratio([0.01], [0.01], holding_period=1) == 0.0
    assert metrics.sortino_ratio(y_true[:3], y_pred[:3], holding_period=2) == 0.0


def test_metrics_mdd_decimal_zscore_rescaling_and_rolling_horizon() -> None:
    # 준비 (Arrange) — 십진 수익률(std <= 0.20) 및 25배 Z-score 척도(std > 0.20) 닫힌형 오라클
    # wealth = [1, exp(0.05), exp(-0.05), exp(-0.10), exp(-0.02)] -> Peak exp(0.05), Trough exp(-0.10)
    # -> MDD = 1 - exp(-0.15)
    y_dec = np.array([0.05, -0.10, -0.05, 0.08], dtype=np.float64)
    y_z = y_dec / 0.04  # std > 0.20 -> 기본 역스케일링(0.04) 적용 시 y_dec와 정확 일치
    const_long = np.ones(4, dtype=np.float64)

    expected_mdd_dec = float(1.0 - np.exp(-0.15))
    expected_mdd_z_custom = float(1.0 - np.exp(-0.30))

    # eval_horizon=2 (sub_window=2) 롤링 3창: [0.05,-0.10], [-0.10,-0.05], [-0.05,0.08]
    # 창0: peak=exp(0.05), trough=exp(-0.05) -> 1 - exp(-0.10)
    # 창1: peak=1.0, trough=exp(-0.15) -> 1 - exp(-0.15)
    # 창2: peak=1.0, trough=exp(-0.05) -> 1 - exp(-0.05)
    expected_mdd_rolling = float(
        np.mean([1.0 - np.exp(-0.10), 1.0 - np.exp(-0.15), 1.0 - np.exp(-0.05)])
    )

    # 실행 (Act)
    actual_dec = metrics.mdd(y_dec, const_long, holding_period=1, eval_horizon=None)
    actual_z_default = metrics.mdd(y_z, const_long, holding_period=1, eval_horizon=None)
    actual_z_custom = metrics.mdd(
        y_z, const_long, holding_period=1, target_actual_std=0.08, eval_horizon=None
    )
    actual_rolling = metrics.mdd(y_dec, const_long, holding_period=1, eval_horizon=2)
    actual_short = metrics.mdd([0.01, -0.02, 0.03], [1.0, 1.0, 1.0], holding_period=2)

    # 검증 (Assert) — 십진·Z-score 역스케일링·롤링 창 오라클 정확 일치 및 소표본 0.0
    assert actual_dec == pytest.approx(expected_mdd_dec, rel=1e-12)
    assert actual_z_default == pytest.approx(expected_mdd_dec, rel=1e-12)
    assert actual_z_custom == pytest.approx(expected_mdd_z_custom, rel=1e-12)
    assert actual_rolling == pytest.approx(expected_mdd_rolling, rel=1e-12)
    assert actual_short == 0.0
    assert metrics.mdd([0.05], [1.0], holding_period=1) == 0.0


def test_metrics_newey_west_and_diebold_mariano_hand_calc_oracles() -> None:
    # 준비 (Arrange) — 8원소 Bartlett HAC 손계산 오라클 (Newey-West & Diebold-Mariano)
    y_true = np.array([0.04, 0.03, 0.05, 0.02, 0.06, 0.01, 0.04, 0.05], dtype=np.float64)
    y_pred = np.array([0.5, 0.6, 0.7, 0.4, 0.8, 0.3, 0.5, 0.6], dtype=np.float64)
    n = len(y_true)
    lags = 2

    # Newey-West 독립 손계산 (holding_period=1, max_lags=2, pred_std=1.0)
    strat_r = np.tanh(y_pred / 1.0) * y_true
    mean_r = float(np.mean(strat_r))
    res = strat_r - mean_r
    gamma_0 = float(np.sum(res**2) / n)
    hac_var = gamma_0
    for k in range(1, lags + 1):
        w_k = 1.0 - (k / (lags + 1.0))
        gamma_k = float(np.sum(res[k:] * res[:-k]) / n)
        hac_var += 2.0 * w_k * gamma_k
    se_nw = float(np.sqrt(hac_var / n))
    expected_nw_t = float(mean_r / se_nw)
    expected_nw_p = float(2.0 * stats.t.sf(abs(expected_nw_t), df=n - 1))

    # Diebold-Mariano 독립 손계산: Challenger 오차가 Champion보다 일관되게 작음
    y_champ = y_true + np.array([0.05, -0.06, 0.07, -0.04, 0.06, -0.05, 0.08, -0.05])
    y_chall = y_true + np.array([0.01, -0.02, 0.01, -0.01, 0.02, -0.01, 0.02, -0.01])

    def _hand_dm(loss_diff: np.ndarray, max_lag: int) -> tuple[float, float]:
        mu = float(np.mean(loss_diff))
        e = loss_diff - mu
        v = float(np.sum(e**2) / len(e))
        for lag in range(1, max_lag + 1):
            v += 2.0 * (1.0 - lag / (max_lag + 1.0)) * float(np.sum(e[lag:] * e[:-lag]) / len(e))
        dm = mu / float(np.sqrt(v / len(e)))
        return dm, float(1.0 - stats.norm.cdf(dm))

    exp_dm_sq, exp_p_sq = _hand_dm((y_true - y_champ) ** 2 - (y_true - y_chall) ** 2, 1)
    exp_dm_abs, exp_p_abs = _hand_dm(np.abs(y_true - y_champ) - np.abs(y_true - y_chall), 1)

    # 실행 (Act)
    nw_t, nw_p = metrics.newey_west_tstat(y_true, y_pred, max_lags=lags, holding_period=1, pred_std=1.0)
    # N=8 -> heuristic_lags=2 < ceil(1.5 * holding_period=3)=5 -> 자동 대역폭은 max(5, 2)=5로 결정되어야 함
    nw_auto_t, nw_auto_p = metrics.newey_west_tstat(
        y_true, y_pred, max_lags=None, holding_period=3, pred_std=1.0
    )
    nw_lag5_t, nw_lag5_p = metrics.newey_west_tstat(
        y_true, y_pred, max_lags=5, holding_period=3, pred_std=1.0
    )
    nw_lag3_t, nw_lag3_p = metrics.newey_west_tstat(
        y_true, y_pred, max_lags=3, holding_period=3, pred_std=1.0
    )
    nw_lag2_t, nw_lag2_p = metrics.newey_west_tstat(
        y_true, y_pred, max_lags=2, holding_period=3, pred_std=1.0
    )
    nw_lag0_t, nw_lag0_p = metrics.newey_west_tstat(
        y_true, y_pred, max_lags=0, holding_period=3, pred_std=1.0
    )
    nw_short = metrics.newey_west_tstat(y_true[:4], y_pred[:4], holding_period=1)
    nw_zero = metrics.newey_west_tstat(y_true, np.zeros_like(y_true), holding_period=1)

    dm_sq, p_sq = metrics.diebold_mariano_test(y_true, y_champ, y_chall, loss_metric="squared", max_lags=1)
    dm_abs, p_abs = metrics.diebold_mariano_test(y_true, y_champ, y_chall, loss_metric="absolute", max_lags=1)
    dm_equal = metrics.diebold_mariano_test(y_true, y_chall, y_chall, loss_metric="squared")
    dm_short = metrics.diebold_mariano_test(y_true[:4], y_champ[:4], y_chall[:4])

    # 검증 (Assert) — HAC 손계산 오라클, 자동 대역폭 max(ceil(1.5*h), heuristic) 일치, 안전 반환 및 미지원 loss_metric ValueError
    assert nw_t == pytest.approx(expected_nw_t, rel=1e-12)
    assert nw_p == pytest.approx(expected_nw_p, rel=1e-12)
    assert nw_auto_t == pytest.approx(nw_lag5_t, rel=1e-12)
    assert nw_auto_p == pytest.approx(nw_lag5_p, rel=1e-12)
    assert nw_auto_t != pytest.approx(nw_lag3_t, rel=1e-3)
    assert nw_auto_p != pytest.approx(nw_lag3_p, rel=1e-3)
    assert nw_auto_t != pytest.approx(nw_lag2_t, rel=1e-3)
    assert nw_auto_p != pytest.approx(nw_lag2_p, rel=1e-3)
    assert nw_auto_t != pytest.approx(nw_lag0_t, rel=1e-3)
    assert nw_auto_p != pytest.approx(nw_lag0_p, rel=1e-3)
    assert nw_short == (0.0, 1.0)
    assert nw_zero == (0.0, 1.0)

    assert dm_sq == pytest.approx(exp_dm_sq, rel=1e-12)
    assert p_sq == pytest.approx(exp_p_sq, rel=1e-12)
    assert dm_sq > 0.0 and p_sq < 0.05
    assert dm_abs == pytest.approx(exp_dm_abs, rel=1e-12)
    assert p_abs == pytest.approx(exp_p_abs, rel=1e-12)
    assert dm_equal == (0.0, 1.0)
    assert dm_short == (0.0, 1.0)

    with pytest.raises(ValueError, match="지원하지 않는 loss_metric"):
        metrics.diebold_mariano_test(y_true, y_champ, y_chall, loss_metric="huber")


def test_metrics_multiday_holding_period_independent_oracle() -> None:
    # 준비 (Arrange) — 8원소 합성 시계열로 holding_period=2 비중첩 위상([0::2], [1::2])·annual_factor=126·
    # eval_horizon=4(sub_window=2) 및 Newey-West 유효 자유도(df_eff=max(2, 8//2 - 1)=3) 독립 손계산 오라클 구성
    y_true = np.array([0.04, 0.03, -0.06, -0.02, -0.03, 0.05, 0.05, -0.04], dtype=np.float64)
    y_pred = np.array([0.05, 0.04, 0.05, 0.03, 0.04, 0.05, 0.06, 0.04], dtype=np.float64)
    h = 2
    annual_days = 252.0
    annual_factor = annual_days / h  # 126.0
    fixed_pred_std = 0.05
    rf = 0.0126

    phase_sharpes: list[float] = []
    phase_sortinos: list[float] = []
    phase_mdds: list[float] = []
    for phase in range(h):
        sub_y = y_true[phase::h]
        sub_p = y_pred[phase::h]
        sub_w = np.tanh(sub_p / fixed_pred_std)
        sub_r = sub_w * sub_y

        # Phase Sharpe
        p_mean = float(np.mean(sub_r)) - (rf / annual_factor)
        p_std = float(np.std(sub_r, ddof=1))
        phase_sharpes.append(float(np.sqrt(annual_factor) * (p_mean / p_std)))

        # Phase Sortino
        raw_dd = float(np.sqrt(np.mean(np.minimum(0.0, sub_r) ** 2)))
        eff_dd = max(raw_dd, 0.25 * p_std, 1e-4)
        phase_sortinos.append(float(np.clip(np.sqrt(annual_factor) * (float(np.mean(sub_r)) / eff_dd), -5.0, 5.0)))

        # Phase MDD with eval_horizon=4 -> sub_window = 4 // 2 = 2 -> 3 rolling windows
        win_mdds: list[float] = []
        for s in range(len(sub_r) - 2 + 1):
            w_idx = np.r_[1.0, np.exp(np.cumsum(sub_r[s : s + 2]))]
            r_max = np.maximum.accumulate(w_idx)
            win_mdds.append(float(np.max((r_max - w_idx) / np.maximum(r_max, 1e-8))))
        phase_mdds.append(float(np.mean(win_mdds)))

    expected_sharpe_h2 = float(np.mean(phase_sharpes))
    expected_sortino_h2 = float(np.mean(phase_sortinos))
    expected_mdd_h2 = float(np.mean(phase_mdds))

    # Newey-West (holding_period=2, max_lags=2, pred_std=0.05 -> df_eff = max(2, 8 // 2 - 1) = 3)
    full_r = np.tanh(y_pred / fixed_pred_std) * y_true
    full_mean = float(np.mean(full_r))
    full_res = full_r - full_mean
    n = len(full_r)
    hac_v = float(np.sum(full_res**2) / n)
    for lag in (1, 2):
        hac_v += 2.0 * (1.0 - lag / 3.0) * float(np.sum(full_res[lag:] * full_res[:-lag]) / n)
    expected_nw_t_h2 = float(full_mean / np.sqrt(hac_v / n))
    expected_nw_p_h2 = float(2.0 * stats.t.sf(abs(expected_nw_t_h2), df=3))
    unadjusted_p_df7 = float(2.0 * stats.t.sf(abs(expected_nw_t_h2), df=7))

    # 실행 (Act)
    actual_sharpe_h2 = metrics.signal_sharpe(
        y_true, y_pred, holding_period=h, annual_days=annual_days, risk_free_rate=rf, pred_std=fixed_pred_std
    )
    actual_sharpe_h1 = metrics.signal_sharpe(
        y_true, y_pred, holding_period=1, annual_days=annual_days, risk_free_rate=rf, pred_std=fixed_pred_std
    )
    actual_sortino_h2 = metrics.sortino_ratio(
        y_true, y_pred, holding_period=h, annual_days=annual_days, pred_std=fixed_pred_std
    )
    actual_mdd_h2 = metrics.mdd(
        y_true, y_pred, holding_period=h, pred_std=fixed_pred_std, eval_horizon=4
    )
    actual_mdd_no_roll = metrics.mdd(
        y_true, y_pred, holding_period=h, pred_std=fixed_pred_std, eval_horizon=None
    )
    actual_nw_t_h2, actual_nw_p_h2 = metrics.newey_west_tstat(
        y_true, y_pred, max_lags=2, holding_period=h, pred_std=fixed_pred_std
    )

    # 검증 (Assert) — 다일 보유(h=2) 위상 분할·연율화·롤링 창(sub_window=2)·유효 자유도(df=3) 오라클 일치
    assert actual_sharpe_h2 == pytest.approx(expected_sharpe_h2, rel=1e-12)
    assert actual_sharpe_h2 != pytest.approx(actual_sharpe_h1, rel=1e-3)
    assert actual_sortino_h2 == pytest.approx(expected_sortino_h2, rel=1e-12)
    assert actual_mdd_h2 == pytest.approx(expected_mdd_h2, rel=1e-12)
    assert actual_mdd_h2 != pytest.approx(actual_mdd_no_roll, rel=1e-3)
    assert actual_nw_t_h2 == pytest.approx(expected_nw_t_h2, rel=1e-12)
    assert actual_nw_p_h2 == pytest.approx(expected_nw_p_h2, rel=1e-12)
    assert actual_nw_p_h2 != pytest.approx(unadjusted_p_df7, rel=1e-3)


def test_metrics_newey_west_beta_neutral_and_model_evaluator_opt_out() -> None:
    # 준비 (Arrange) — (a) 상승장(y > 0) 상수 양(+) 예측 베타 착시 차단,
    # (b) 변동 예측 중심화 가중치 (w - mean(w)) * y HAC 손계산 오라클,
    # (c) ModelEvaluator 기본(beta_neutral_tstat=True) vs opt-out(False) 경로 비교
    y_bull = np.array([0.03, 0.02, 0.04, 0.01, 0.05, 0.02, 0.03, 0.04, 0.02, 0.03], dtype=np.float64)
    p_const = np.full(len(y_bull), 0.05, dtype=np.float64)
    lags = 2
    n = len(y_bull)

    def _hand_nw_hac(strat_returns: np.ndarray, max_lag: int) -> tuple[float, float]:
        mu = float(np.mean(strat_returns))
        res = strat_returns - mu
        v = float(np.sum(res**2) / len(res))
        for k in range(1, max_lag + 1):
            v += 2.0 * (1.0 - k / (max_lag + 1.0)) * float(np.sum(res[k:] * res[:-k]) / len(res))
        t_val = float(mu / np.sqrt(v / len(res)))
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=len(res) - 1))
        return t_val, p_val

    # (a) beta_neutral=False일 때 상수 양(+) 예측은 sign(+1.0) * y_bull -> 강한 양의 베타 t-stat 산출
    exp_bull_raw_t, exp_bull_raw_p = _hand_nw_hac(y_bull, lags)

    # (b) 비영 평균을 갖는 변동 예측 시계열의 베타 중립 중심화 가중치 오라클
    y_var = np.array([0.04, -0.01, 0.05, 0.02, -0.02, 0.06, 0.01, 0.03, -0.01, 0.04], dtype=np.float64)
    p_var = np.array([0.08, 0.02, 0.09, 0.05, 0.01, 0.10, 0.04, 0.07, 0.02, 0.08], dtype=np.float64)
    fixed_pred_std = 0.05
    raw_weights = np.tanh(p_var / fixed_pred_std)
    centered_weights = raw_weights - float(np.mean(raw_weights))
    exp_var_bn_t, exp_var_bn_p = _hand_nw_hac(centered_weights * y_var, lags)
    exp_var_raw_t, _ = _hand_nw_hac(raw_weights * y_var, lags)

    # (c) ModelEvaluator 기본 vs opt-out 검증용 스텁
    dates = pd.bdate_range("2025-01-02", periods=n)
    X_dummy = pd.DataFrame({"signal_feature": y_bull}, index=dates)
    y_bull_ser = pd.Series(y_bull, index=dates, name="y_bull")
    p_const_ser = pd.Series(p_const, index=dates, name="p_const")
    y_var_ser = pd.Series(y_var, index=dates, name="y_var")
    p_var_ser = pd.Series(p_var, index=dates, name="p_var")
    const_model = _FixedSignalRegressor("ConstBull", p_const_ser, pred_std=fixed_pred_std)
    var_model = _FixedSignalRegressor("VarAlpha", p_var_ser, pred_std=fixed_pred_std)

    eval_default = ModelEvaluator(holding_period=1)
    eval_opt_out = ModelEvaluator(holding_period=1, beta_neutral_tstat=False)

    # 실행 (Act)
    bull_raw_t, bull_raw_p = metrics.newey_west_tstat(
        y_bull, p_const, max_lags=lags, holding_period=1, beta_neutral=False
    )
    bull_bn_sign = metrics.newey_west_tstat(
        y_bull, p_const, max_lags=lags, holding_period=1, beta_neutral=True
    )
    bull_bn_tanh = metrics.newey_west_tstat(
        y_bull, p_const, max_lags=lags, holding_period=1, pred_std=fixed_pred_std, beta_neutral=True
    )

    var_bn_t, var_bn_p = metrics.newey_west_tstat(
        y_var, p_var, max_lags=lags, holding_period=1, pred_std=fixed_pred_std, beta_neutral=True
    )
    var_raw_t, _ = metrics.newey_west_tstat(
        y_var, p_var, max_lags=lags, holding_period=1, pred_std=fixed_pred_std, beta_neutral=False
    )

    ev_const_default = eval_default.evaluate(const_model, X_dummy, y_bull_ser)
    ev_const_opt_out = eval_opt_out.evaluate(const_model, X_dummy, y_bull_ser)
    ev_const_pred_opt_out = eval_opt_out.evaluate_predictions(y_bull, p_const, model_name="ConstPred")
    ev_var_default = eval_default.evaluate(var_model, X_dummy, y_var_ser)
    ev_var_opt_out = eval_opt_out.evaluate(var_model, X_dummy, y_var_ser)

    exp_eval_const_raw_t, exp_eval_const_raw_p = metrics.newey_west_tstat(
        y_bull, p_const, holding_period=1, pred_std=fixed_pred_std, beta_neutral=False
    )
    exp_eval_var_raw_t, exp_eval_var_raw_p = metrics.newey_west_tstat(
        y_var, p_var, holding_period=1, pred_std=fixed_pred_std, beta_neutral=False
    )

    # 검증 (Assert) — (a) 상승장 상수 베타 착시 완전 차단, (b) 중심화 HAC 손계산 일치, (c) opt-out 경로 확인
    assert bull_raw_t == pytest.approx(exp_bull_raw_t, rel=1e-12)
    assert bull_raw_p == pytest.approx(exp_bull_raw_p, rel=1e-12)
    assert bull_raw_t > 2.0 and bull_raw_p < 0.05
    assert bull_bn_sign == (0.0, 1.0)
    assert bull_bn_tanh == (0.0, 1.0)

    assert var_bn_t == pytest.approx(exp_var_bn_t, rel=1e-12)
    assert var_bn_p == pytest.approx(exp_var_bn_p, rel=1e-12)
    assert var_raw_t == pytest.approx(exp_var_raw_t, rel=1e-12)
    assert var_bn_t != pytest.approx(var_raw_t, rel=1e-2)

    assert eval_default.beta_neutral_tstat is True
    assert eval_opt_out.beta_neutral_tstat is False
    assert ev_const_default.metrics[EvaluationMetric.FACTOR_T_STAT] == 0.0
    assert ev_const_default.metrics[EvaluationMetric.FACTOR_P_VAL] == 1.0
    assert ev_const_opt_out.metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(exp_eval_const_raw_t, rel=1e-12)
    assert ev_const_opt_out.metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(exp_eval_const_raw_p, rel=1e-12)
    assert ev_const_opt_out.metrics[EvaluationMetric.FACTOR_T_STAT] > 2.0
    assert ev_const_pred_opt_out.metrics[EvaluationMetric.FACTOR_T_STAT] > 2.0

    assert ev_var_opt_out.metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(exp_eval_var_raw_t, rel=1e-12)
    assert ev_var_opt_out.metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(exp_eval_var_raw_p, rel=1e-12)
    assert ev_var_default.metrics[EvaluationMetric.FACTOR_T_STAT] != pytest.approx(
        ev_var_opt_out.metrics[EvaluationMetric.FACTOR_T_STAT], rel=1e-2
    )


def test_metrics_diebold_mariano_holding_period_bandwidth_oracle() -> None:
    # 준비 (Arrange) — N=16 자기상관 손실 차분 시계열:
    # heuristic_lags = floor(4 * (16/100)^(2/9)) = 2
    # holding_period=1 -> auto max_lags = max(1, 2) = 2
    # holding_period=4 -> auto max_lags = max(ceil(1.5 * 4)=6, 2) = 6
    y_true = np.array(
        [0.02, 0.03, 0.04, 0.03, 0.01, -0.01, -0.02, -0.01, 0.02, 0.04, 0.05, 0.03, 0.01, -0.02, -0.03, 0.01],
        dtype=np.float64,
    )
    # Champion 오차에 점진적 자기상관 파형을 주입해 lag=2 vs lag=6 Bartlett 장기 분산 차이를 명확화
    champ_err = np.array(
        [0.09, 0.08, 0.07, 0.06, 0.03, 0.02, 0.02, 0.03, 0.08, 0.09, 0.08, 0.06, 0.03, 0.02, 0.03, 0.07],
        dtype=np.float64,
    )
    chall_err = np.full(len(y_true), 0.015, dtype=np.float64)
    y_champ = y_true + champ_err
    y_chall = y_true + chall_err
    loss_diff = (y_true - y_champ) ** 2 - (y_true - y_chall) ** 2

    def _hand_dm_oracle(d: np.ndarray, max_lag: int) -> tuple[float, float]:
        mu = float(np.mean(d))
        e = d - mu
        v = float(np.sum(e**2) / len(e))
        for lag in range(1, max_lag + 1):
            v += 2.0 * (1.0 - lag / (max_lag + 1.0)) * float(np.sum(e[lag:] * e[:-lag]) / len(e))
        dm_val = float(mu / np.sqrt(v / len(e)))
        return dm_val, float(stats.norm.sf(dm_val))

    exp_dm_lag2, exp_p_lag2 = _hand_dm_oracle(loss_diff, max_lag=2)
    exp_dm_lag6, exp_p_lag6 = _hand_dm_oracle(loss_diff, max_lag=6)

    # 실행 (Act)
    dm_h1, p_h1 = metrics.diebold_mariano_test(y_true, y_champ, y_chall, holding_period=1)
    dm_h4, p_h4 = metrics.diebold_mariano_test(y_true, y_champ, y_chall, holding_period=4)
    dm_manual_lag6, p_manual_lag6 = metrics.diebold_mariano_test(
        y_true, y_champ, y_chall, max_lags=6, holding_period=1
    )
    dm_len_mismatch = metrics.diebold_mariano_test(y_true, y_champ[:-1], y_chall, holding_period=4)

    # 검증 (Assert) — holding_period 연동 자동 대역폭(2 vs 6) 손계산 오라클·수동 지정 일치 및 길이 불일치 방어
    assert dm_h1 == pytest.approx(exp_dm_lag2, rel=1e-12)
    assert p_h1 == pytest.approx(exp_p_lag2, rel=1e-12)
    assert dm_h4 == pytest.approx(exp_dm_lag6, rel=1e-12)
    assert p_h4 == pytest.approx(exp_p_lag6, rel=1e-12)
    assert dm_h4 == pytest.approx(dm_manual_lag6, rel=1e-12)
    assert p_h4 == pytest.approx(p_manual_lag6, rel=1e-12)
    assert dm_h4 != pytest.approx(dm_h1, rel=1e-3)
    assert p_h4 != pytest.approx(p_h1, rel=1e-3)
    assert dm_len_mismatch == (0.0, 1.0)


def test_metrics_mdd_default_no_rolling_and_050_zscore_threshold() -> None:
    # 준비 (Arrange) — (a) 0.50 Z-Score 임계치 정확 경계 (0.30 고변동 원시, 0.50 정확 경계, 0.55 초과)
    # 5원소 [a, -a, -a, a, 0.0] -> mean=0, std(ddof=1) == a (exact IEEE-754 at a=0.50)
    const_5 = np.ones(5, dtype=np.float64)
    y_mid_vol = np.array([0.30, -0.30, -0.30, 0.30, 0.0], dtype=np.float64)
    y_at_050 = np.array([0.50, -0.50, -0.50, 0.50, 0.0], dtype=np.float64)
    y_above_050 = np.array([0.55, -0.55, -0.55, 0.55, 0.0], dtype=np.float64)

    expected_mid_vol = float(1.0 - np.exp(-0.60))
    expected_at_050 = float(1.0 - np.exp(-1.00))
    expected_above_050 = float(1.0 - np.exp(-1.10 * 0.04))
    expected_explicit_override = float(1.0 - np.exp(-1.00 * 0.04))

    # (b) 260일 장기 단일 하락 시계열(과거 252일 기본 롤링 초과): 기본 eval_horizon=None은 전체 구간 MDD 반환
    y_long = np.r_[np.full(50, 0.001), np.full(210, -0.001)]
    const_long = np.ones(len(y_long), dtype=np.float64)
    expected_full_mdd = float(1.0 - np.exp(-0.210))

    # 실행 (Act)
    mdd_mid_vol = metrics.mdd(y_mid_vol, const_5, holding_period=1)
    mdd_at_050 = metrics.mdd(y_at_050, const_5, holding_period=1)
    mdd_above_050 = metrics.mdd(y_above_050, const_5, holding_period=1)
    mdd_explicit_override = metrics.mdd(y_at_050, const_5, holding_period=1, target_actual_std=0.04)

    mdd_long_default = metrics.mdd(y_long, const_long, holding_period=1)
    mdd_long_none = metrics.mdd(y_long, const_long, holding_period=1, eval_horizon=None)
    mdd_long_zero = metrics.mdd(y_long, const_long, holding_period=1, eval_horizon=0)
    mdd_long_rolling = metrics.mdd(y_long, const_long, holding_period=1, eval_horizon=100)

    # 검증 (Assert) — 0.50 경계 원시/Z-Score 스케일 일관성 및 eval_horizon=None 기본 전체 구간 MDD 일치
    assert float(np.std(y_at_050, ddof=1)) == pytest.approx(0.50, abs=1e-15)
    assert mdd_mid_vol == pytest.approx(expected_mid_vol, rel=1e-12)
    assert mdd_at_050 == pytest.approx(expected_at_050, rel=1e-12)
    assert mdd_above_050 == pytest.approx(expected_above_050, rel=1e-12)
    assert mdd_explicit_override == pytest.approx(expected_explicit_override, rel=1e-12)

    assert mdd_long_default == pytest.approx(expected_full_mdd, rel=1e-12)
    assert mdd_long_default == pytest.approx(mdd_long_none, rel=1e-12)
    assert mdd_long_zero == pytest.approx(expected_full_mdd, rel=1e-12)
    assert mdd_long_rolling < mdd_long_default


# ==============================================================================
# 2. model_evaluator.py: holding_period 검증, Newey-West HAC 산출 및 전 지표 전파
# ==============================================================================
def test_model_evaluator_holding_period_validation_and_oracle_propagation() -> None:
    # 준비 (Arrange) — 결정론적 100행 합성 시계열과 동결 pred_std(0.05)로 h=2 vs h=5 독립 오라클 구성
    rng = np.random.default_rng(77)
    n_samples = 100
    dates = pd.bdate_range("2024-01-02", periods=n_samples)
    t = np.linspace(0.0, 10.0 * np.pi, n_samples)
    y_arr = 0.03 * np.sin(t) + rng.normal(0.0, 0.012, size=n_samples)
    noise_scale = np.linspace(0.5, 1.5, n_samples)
    p_arr = 0.85 * y_arr + noise_scale * rng.normal(0.0, 0.006, size=n_samples)

    y_series = pd.Series(y_arr, index=dates, name="y_target")
    p_series = pd.Series(p_arr, index=dates, name="pred_signal")
    p_series_backup = p_series.copy()
    X_df = pd.DataFrame({"signal_feature": y_arr}, index=dates)

    frozen_pred_std = 0.05
    model = _FixedSignalRegressor("M_hac", p_series, pred_std=frozen_pred_std)
    custom_weights = Weights(layer_1_ml=0.40, layer_2_factor=0.60)
    explicit_target_std = 0.04

    # 독립 오라클(h=2, frozen_pred_std=0.05, 기본 beta_neutral_tstat=True) 및 구 rank_ic_tstat 비교군
    exp_nw_t_h2, exp_nw_p_h2 = metrics.newey_west_tstat(
        y_true=y_arr, y_pred=p_arr, holding_period=2, pred_std=frozen_pred_std, beta_neutral=True
    )
    legacy_rank_ic_t_h2, _ = metrics.rank_ic_tstat(y_true=y_arr, y_pred=p_arr, holding_period=2)
    exp_metrics_h2 = {
        EvaluationMetric.MDA: metrics.mda(y_true=y_arr, y_pred=p_arr),
        EvaluationMetric.RMSE: metrics.rmse(y_true=y_arr, y_pred=p_arr),
        EvaluationMetric.MAE: metrics.mae(y_true=y_arr, y_pred=p_arr),
        EvaluationMetric.RANK_IC: metrics.rank_ic(y_true=y_arr, y_pred=p_arr, holding_period=2),
        EvaluationMetric.ICIR: metrics.icir(y_true=y_arr, y_pred=p_arr, holding_period=2),
        EvaluationMetric.SIGNAL_SHARPE: metrics.signal_sharpe(
            y_true=y_arr, y_pred=p_arr, holding_period=2, pred_std=frozen_pred_std
        ),
        EvaluationMetric.SORTINO_RATIO: metrics.sortino_ratio(
            y_true=y_arr, y_pred=p_arr, holding_period=2, pred_std=frozen_pred_std
        ),
        EvaluationMetric.MDD: metrics.mdd(
            y_true=y_arr, y_pred=p_arr, holding_period=2, pred_std=frozen_pred_std
        ),
        EvaluationMetric.FACTOR_T_STAT: exp_nw_t_h2,
        EvaluationMetric.FACTOR_P_VAL: exp_nw_p_h2,
    }
    exp_score_h2 = get_trial_score(
        metrics=exp_metrics_h2, weights=custom_weights, target_std=explicit_target_std
    )

    exp_nw_t_h5, exp_nw_p_h5 = metrics.newey_west_tstat(
        y_true=y_arr, y_pred=p_arr, holding_period=5, pred_std=frozen_pred_std, beta_neutral=True
    )
    exp_pred_only_t, exp_pred_only_p = metrics.newey_west_tstat(
        y_true=y_arr, y_pred=p_arr, holding_period=2, pred_std=None, beta_neutral=True
    )

    # 실행 (Act)
    default_evaluator = ModelEvaluator()
    evaluator_h2 = ModelEvaluator(weights=custom_weights, holding_period=2)
    evaluator_h5 = ModelEvaluator(weights=custom_weights, holding_period=5)

    res_h2 = evaluator_h2.evaluate(model, X_df, y_series, target_std=explicit_target_std)
    res_h5 = evaluator_h5.evaluate(model, X_df, y_series, target_std=explicit_target_std)
    res_pred_arr = evaluator_h2.evaluate_predictions(y_arr, p_arr, model_name="ArrayPred")
    res_pred_ser = evaluator_h2.evaluate_predictions(y_series, p_series)
    res_pred_ser.predictions.iloc[0] = -999.0
    res_single = evaluator_h2.evaluate_predictions(np.array([0.05]), np.array([0.05]))

    # 검증 (Assert) — 기본값(20), 유효성 차단(0/-1/True/float), Newey-West HAC 오라클 및 holding_period 전파
    assert default_evaluator.holding_period == DEFAULT_HOLDING_PERIOD == 20
    for invalid_hp in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="holding_period"):
            ModelEvaluator(holding_period=invalid_hp)  # type: ignore[arg-type]

    assert res_h2.model_name == "M_hac"
    for metric_key, expected_val in exp_metrics_h2.items():
        assert res_h2.metrics[metric_key] == pytest.approx(expected_val, rel=1e-12)
    assert res_h2.composite_score == pytest.approx(exp_score_h2, rel=1e-12)
    assert res_h2.metrics[EvaluationMetric.FACTOR_T_STAT] != pytest.approx(legacy_rank_ic_t_h2, rel=1e-3)

    # holding_period=5 전파 일치 및 h=2와의 수치 차이 검증
    assert res_h5.metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(exp_nw_t_h5, rel=1e-12)
    assert res_h5.metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(exp_nw_p_h5, rel=1e-12)
    assert res_h5.metrics[EvaluationMetric.RANK_IC] == pytest.approx(
        metrics.rank_ic(y_arr, p_arr, holding_period=5), rel=1e-12
    )
    assert res_h5.metrics[EvaluationMetric.ICIR] == pytest.approx(
        metrics.icir(y_arr, p_arr, holding_period=5), rel=1e-12
    )
    assert res_h5.metrics[EvaluationMetric.SIGNAL_SHARPE] == pytest.approx(
        metrics.signal_sharpe(y_arr, p_arr, holding_period=5, pred_std=frozen_pred_std), rel=1e-12
    )
    assert res_h5.metrics[EvaluationMetric.MDD] == pytest.approx(
        metrics.mdd(y_arr, p_arr, holding_period=5, pred_std=frozen_pred_std), rel=1e-12
    )
    assert res_h2.metrics[EvaluationMetric.RANK_IC] != pytest.approx(
        res_h5.metrics[EvaluationMetric.RANK_IC], rel=1e-3
    )
    assert res_h2.metrics[EvaluationMetric.FACTOR_T_STAT] != pytest.approx(
        res_h5.metrics[EvaluationMetric.FACTOR_T_STAT], rel=1e-3
    )

    # evaluate_predictions: 배열 래핑, pred_std=None Newey-West 오라클, Series 원본 비변경, 단건 표본 std 폴백
    assert res_pred_arr.model_name == "ArrayPred"
    assert res_pred_arr.predictions.name == "ArrayPred_prediction"
    assert res_pred_arr.metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(exp_pred_only_t, rel=1e-12)
    assert res_pred_arr.metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(exp_pred_only_p, rel=1e-12)
    assert res_pred_arr.metrics[EvaluationMetric.FACTOR_T_STAT] != pytest.approx(
        res_h2.metrics[EvaluationMetric.FACTOR_T_STAT], rel=1e-3
    )

    assert res_pred_ser.model_name == DEFAULT_ANONYMOUS_MODEL_NAME
    pd.testing.assert_series_equal(p_series, p_series_backup)
    assert np.isfinite(res_single.composite_score)


# ==============================================================================
# 3. schema.py & criteria.py: DTO, SSOT 팩토리 및 5대 게이트 검증
# ==============================================================================
def test_schema_overfit_audit_and_evaluation_result_contracts() -> None:
    # 준비 (Arrange) — OverfittingAuditResult(기본 pbo=None / 명시 pbo), EvaluationResult DTO
    preds = pd.Series([0.01, -0.02], index=pd.bdate_range("2025-01-02", periods=2))
    eval_res = EvaluationResult(
        model_name="TestModel",
        predictions=preds,
        metrics={EvaluationMetric.MDA: 0.62, EvaluationMetric.RANK_IC: 0.14},
        composite_score=0.77,
    )

    # 실행 (Act)
    audit_default = OverfittingAuditResult(
        model_name="M1",
        gdr_score=5.0,
        gdr_mdd=2.0,
        rir=1.05,
        dsr=0.91,
        is_passed=True,
        violations=[],
    )
    audit_with_pbo = OverfittingAuditResult(
        model_name="M2",
        gdr_score=5.0,
        gdr_mdd=2.0,
        rir=1.05,
        dsr=0.91,
        is_passed=False,
        violations=["PBO 과적합 초과"],
        pbo=0.65,
    )

    # 검증 (Assert) — pbo 필드, 불변성, get_metric/to_dict, METRIC_REGISTRY 완전성 불변식
    assert audit_default.pbo is None
    assert audit_with_pbo.pbo == pytest.approx(0.65)
    with pytest.raises(FrozenInstanceError):
        audit_with_pbo.pbo = 0.1  # type: ignore[misc]

    assert eval_res.get_metric(EvaluationMetric.MDA) == pytest.approx(0.62)
    assert eval_res.get_metric(EvaluationMetric.MDD) == 0.0
    assert eval_res.to_dict() == {"mda": 0.62, "rank_ic": 0.14}
    assert set(METRIC_REGISTRY.keys()) == set(EvaluationMetric)
    assert all(meta.metric is key for key, meta in METRIC_REGISTRY.items())


def test_overfit_gate_lazy_defaults_and_build_evaluation_gates_factory() -> None:
    # 준비 (Arrange) — ModelConfig 통합 스키마, 단독 EvaluationConfig(None SSOT), 5대 게이트 전면 커스텀 설정
    model_cfg = ModelConfig()
    standalone_eval_cfg = EvaluationConfig()
    custom_eval_cfg = EvaluationConfig(
        ml_validity_gate=MLValidityGateConfig(min_mda=0.58, max_rmse_ratio=0.92),
        factor_quality_gate=FactorQualityGateConfig(min_rank_ic=0.05, min_icir=0.55),
        finance_gate=FinanceGateConfig(min_sharpe=0.85, min_sortino=1.10, max_mdd=0.22),
        statistical_gate=StatisticalGateConfig(
            min_factor_tstat=2.33, min_holdout_factor_tstat=1.65
        ),
        overfit_gate=OverfitGateConfig(
            min_dsr=0.88, max_pbo=0.40, max_rir=1.15, max_score_lower_bound=0.82
        ),
        weights=EvaluationWeightsConfig(layer_1_ml=0.40, layer_2_factor=0.60),
        champion_fallback=ChampionFallbackConfig(allow_fallback=True),
    )

    # 실행 (Act)
    default_overfit_gate = OverfitGate()
    gates_from_model = build_evaluation_gates(model_cfg.evaluation)
    gates_from_standalone = build_evaluation_gates(standalone_eval_cfg)
    gates_custom = build_evaluation_gates(custom_eval_cfg)

    # 검증 (Assert) — 순환 참조 없이 지연 기본값 해석, D-16 기본 계약(Fail-Closed·동적 캡·이원 HAC), 7키 매핑 및 TypeError
    assert default_overfit_gate.min_dsr == pytest.approx(0.80)
    assert default_overfit_gate.max_pbo == pytest.approx(0.50)
    assert default_overfit_gate.max_rir == pytest.approx(1.25)
    assert default_overfit_gate.max_score_lower_bound is None

    assert set(gates_from_model.keys()) == {
        "ml_validity_gate",
        "factor_quality_gate",
        "finance_gate",
        "statistical_gate",
        "overfit_gate",
        "weights",
        "allow_fallback",
    }
    assert isinstance(gates_from_model["ml_validity_gate"], MLValidityGate)
    assert isinstance(gates_from_model["factor_quality_gate"], FactorQualityGate)
    assert isinstance(gates_from_model["finance_gate"], FinanceGate)
    assert gates_from_model["statistical_gate"] == StatisticalGate(
        min_factor_tstat=1.96, min_holdout_factor_tstat=1.32
    )
    assert isinstance(gates_from_model["overfit_gate"], OverfitGate)
    assert isinstance(gates_from_model["weights"], Weights)
    assert gates_from_model["overfit_gate"].min_dsr == pytest.approx(0.80)
    assert gates_from_model["overfit_gate"].max_pbo == pytest.approx(0.50)
    assert gates_from_model["overfit_gate"].max_score_lower_bound is None
    assert gates_from_model["allow_fallback"] is False

    # 단독 EvaluationConfig의 min_dsr=None, max_pbo=None 안전 SSOT 폴백 확인
    assert gates_from_standalone["overfit_gate"].min_dsr == pytest.approx(0.80)
    assert gates_from_standalone["overfit_gate"].max_pbo == pytest.approx(0.50)
    assert gates_from_standalone["overfit_gate"].max_score_lower_bound is None
    assert gates_from_standalone["allow_fallback"] is False

    # Tier 1~5 전 게이트·가중치·폴백 정책 커스텀 값 정확 매핑 확인
    assert gates_custom["ml_validity_gate"] == MLValidityGate(min_mda=0.58, max_rmse_ratio=0.92)
    assert gates_custom["factor_quality_gate"] == FactorQualityGate(min_rank_ic=0.05, min_icir=0.55)
    assert gates_custom["finance_gate"] == FinanceGate(min_sharpe=0.85, min_sortino=1.10, max_mdd=0.22)
    assert gates_custom["statistical_gate"] == StatisticalGate(
        min_factor_tstat=2.33, min_holdout_factor_tstat=1.65
    )
    assert gates_custom["overfit_gate"].min_dsr == pytest.approx(0.88)
    assert gates_custom["overfit_gate"].max_pbo == pytest.approx(0.40)
    assert gates_custom["overfit_gate"].max_rir == pytest.approx(1.15)
    assert gates_custom["overfit_gate"].max_score_lower_bound == pytest.approx(0.82)
    assert gates_custom["weights"] == Weights(layer_1_ml=0.40, layer_2_factor=0.60)
    assert gates_custom["allow_fallback"] is True

    with pytest.raises(TypeError, match="EvaluationConfig"):
        build_evaluation_gates({"ml_validity_gate": {}})  # type: ignore[arg-type]


def test_criteria_tier1_to_tier4_gates_boundaries_and_string_keys() -> None:
    # 준비 (Arrange) — 각 Tier 경계 통과값 및 위반값 (대소문자 문자열 키 및 미등록 키 혼합 포함)
    ml_gate = MLValidityGate(min_mda=0.50, max_rmse_ratio=0.80)
    factor_gate = FactorQualityGate(min_rank_ic=0.00, min_icir=0.30)
    finance_gate = FinanceGate(min_sharpe=0.50, min_sortino=0.70, max_mdd=0.30)
    stat_gate = StatisticalGate()

    # 실행 (Act) & 검증 (Assert)
    # Tier 1: 비-1.0 배수(0.80)로 (a) target_std=0.05(상한 0.04) 통과/위반 쌍 및
    # (b) 비유효 target_std=0.0 -> safe_std=1.0 폴백(상한 0.80) 통과/위반 쌍 검증
    ok_ml, v_ml = check_ml_validity_gate({"MDA": 0.50, "rmse": 0.04, "unknown_key": 99.0}, ml_gate, target_std=0.05)
    assert ok_ml is True and v_ml == []
    fail_ml_std, v_ml_std = check_ml_validity_gate(
        {EvaluationMetric.MDA: 0.50, EvaluationMetric.RMSE: 0.041}, ml_gate, target_std=0.05
    )
    assert fail_ml_std is False and len(v_ml_std) == 1 and "RMSE 초과" in v_ml_std[0]

    ok_ml_fb, v_ml_fb = check_ml_validity_gate(
        {EvaluationMetric.MDA: 0.50, EvaluationMetric.RMSE: 0.80}, ml_gate, target_std=0.0
    )
    assert ok_ml_fb is True and v_ml_fb == []
    fail_ml_fb, v_ml_fb = check_ml_validity_gate(
        {EvaluationMetric.MDA: 0.49, EvaluationMetric.RMSE: 0.81}, ml_gate, target_std=0.0
    )
    assert fail_ml_fb is False and len(v_ml_fb) == 2

    # Tier 2: min_rank_ic 엄격 부등호(<= 0.00 위반) 및 min_icir 경계(>= 0.30 통과)
    fail_ric_eq, v_ric_eq = check_factor_quality_gate({EvaluationMetric.RANK_IC: 0.00, EvaluationMetric.ICIR: 0.30}, factor_gate)
    assert fail_ric_eq is False and len(v_ric_eq) == 1 and "Rank IC" in v_ric_eq[0]
    ok_fac, v_fac = check_factor_quality_gate({EvaluationMetric.RANK_IC: 0.001, EvaluationMetric.ICIR: 0.30}, factor_gate)
    assert ok_fac is True and v_fac == []
    fail_icir, v_icir = check_factor_quality_gate({EvaluationMetric.RANK_IC: 0.05, EvaluationMetric.ICIR: 0.29}, factor_gate)
    assert fail_icir is False and "ICIR" in v_icir[0]

    # Tier 3: 금융 성과 경계 통과 및 3지표 동시 위반
    ok_fin, v_fin = check_finance_gate(
        {EvaluationMetric.SIGNAL_SHARPE: 0.50, EvaluationMetric.SORTINO_RATIO: 0.70, EvaluationMetric.MDD: 0.30},
        finance_gate,
    )
    assert ok_fin is True and v_fin == []
    fail_fin, v_fin_fail = check_finance_gate(
        {EvaluationMetric.SIGNAL_SHARPE: 0.49, EvaluationMetric.SORTINO_RATIO: 0.69, EvaluationMetric.MDD: 0.31},
        finance_gate,
    )
    assert fail_fin is False and len(v_fin_fail) == 3

    # Tier 4: OOF 양측(1.96, is_holdout=False) vs Holdout 단측(1.32, is_holdout=True) 경계 및 비유한 Fail-Closed
    assert stat_gate.min_factor_tstat == pytest.approx(1.96)
    assert stat_gate.min_holdout_factor_tstat == pytest.approx(1.32)

    ok_oof, v_oof = check_statistical_gate({EvaluationMetric.FACTOR_T_STAT: 1.96}, stat_gate, is_holdout=False)
    assert ok_oof is True and v_oof == []
    fail_oof, v_oof_fail = check_statistical_gate({EvaluationMetric.FACTOR_T_STAT: 1.959}, stat_gate, is_holdout=False)
    assert fail_oof is False and "양측" in v_oof_fail[0] and "1.9600" in v_oof_fail[0]

    ok_holdout, v_holdout = check_statistical_gate({EvaluationMetric.FACTOR_T_STAT: 1.32}, stat_gate, is_holdout=True)
    assert ok_holdout is True and v_holdout == []
    fail_holdout, v_holdout_fail = check_statistical_gate(
        {EvaluationMetric.FACTOR_T_STAT: 1.319}, stat_gate, is_holdout=True
    )
    assert fail_holdout is False and "Holdout 단측" in v_holdout_fail[0] and "1.3200" in v_holdout_fail[0]

    # 구간 (1.32, 1.96): OOF 양측 차단, Holdout 단측 통과
    fail_mid_oof, _ = check_statistical_gate({EvaluationMetric.FACTOR_T_STAT: 1.50}, stat_gate, is_holdout=False)
    ok_mid_holdout, _ = check_statistical_gate({EvaluationMetric.FACTOR_T_STAT: 1.50}, stat_gate, is_holdout=True)
    assert fail_mid_oof is False and ok_mid_holdout is True

    # 비유한(+inf, -inf, nan) 값은 양측·단측 모두 Fail-Closed 차단 (+inf 거짓 통과 차단)
    for is_holdout_flag in (False, True):
        for non_finite_tstat in (float("inf"), float("-inf"), float("nan")):
            passed_nf, v_nf = check_statistical_gate(
                {EvaluationMetric.FACTOR_T_STAT: non_finite_tstat},
                stat_gate,
                is_holdout=is_holdout_flag,
            )
            assert passed_nf is False and "비유한 값" in v_nf[0]


def test_check_overfit_gate_score_mdd_rir_dsr_mechanics() -> None:
    # 준비 (Arrange) — 기본 동적 캡(max_score_lower_bound=None) vs 명시 정적 캡(0.85), 레짐 MDD, 정규화 RIR, DSR
    gate = OverfitGate()
    explicit_cap_gate = OverfitGate(max_score_lower_bound=0.85)
    base_cv = {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02}
    base_test = {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02}

    # 1) Score 신뢰 하한:
    # (a) 동적 캡(max_score_lower_bound=None): cv=1.28, gdr=38% -> dynamic cap = 1.28 * 0.62 = 0.7936
    #     test=0.847은 동적 캡에서는 통과, 정적 캡(0.85)에서는 차단되어야 함
    expected_dynamic_cap = 1.28 * (1.0 - gate.max_gdr_score / 100.0)
    # (b) raw_lb < cap 구간: 정적 캡(0.85) + cv_score=0.80, cv_score_std=0.05 -> raw_lb ≈ 0.6832 < 0.85
    expected_lb = 0.80 - explicit_cap_gate.k_score_sigma * (0.05 * np.sqrt(1.2))

    # 실행 (Act)
    pass_dyn_cap, gdr_s_dyn_cap, _, _, v_dyn_cap_ok = check_overfit_gate(
        base_cv, base_test, cv_score=1.28, test_score=0.847, gate=gate, dsr=0.90, cv_score_std=0.001
    )
    fail_explicit_cap, _, _, _, v_explicit_cap_fail = check_overfit_gate(
        base_cv,
        base_test,
        cv_score=1.28,
        test_score=0.847,
        gate=explicit_cap_gate,
        dsr=0.90,
        cv_score_std=0.001,
    )
    fail_dyn_cap_below, _, _, _, v_dyn_cap_below = check_overfit_gate(
        base_cv,
        base_test,
        cv_score=1.28,
        test_score=expected_dynamic_cap - 0.001,
        gate=gate,
        dsr=0.90,
        cv_score_std=0.001,
    )
    pass_raw_lb, gdr_s_ok, _, _, v_raw_lb_ok = check_overfit_gate(
        base_cv,
        base_test,
        cv_score=0.80,
        test_score=expected_lb + 0.01,
        gate=explicit_cap_gate,
        dsr=0.85,
        cv_score_std=0.05,
    )
    fail_raw_lb, _, _, _, v_raw_lb_fail = check_overfit_gate(
        base_cv,
        base_test,
        cv_score=0.80,
        test_score=expected_lb - 0.01,
        gate=explicit_cap_gate,
        dsr=0.85,
        cv_score_std=0.05,
    )
    # 고정 GDR(Score) 초과 (cv_score_std=None 및 cv_score_std 큰 경우 모두 38% 초과 시 차단)
    fail_gdr_no_std, gdr_s_high, _, _, v_gdr_no_std = check_overfit_gate(
        base_cv, base_test, cv_score=1.00, test_score=0.60, gate=gate, dsr=0.90, cv_score_std=None
    )
    fail_gdr_with_std, _, _, _, v_gdr_with_std = check_overfit_gate(
        base_cv, base_test, cv_score=1.00, test_score=0.60, gate=gate, dsr=0.90, cv_score_std=0.40
    )

    # 2) MDD 안전권(test_mdd <= 0.15 면제) vs 레짐 변동성 보정 통과/위반
    pass_safe_mdd, _, gdr_mdd_safe, _, v_safe_mdd = check_overfit_gate(
        {EvaluationMetric.MDD: 0.05, EvaluationMetric.RMSE: 0.02},
        {EvaluationMetric.MDD: 0.15, EvaluationMetric.RMSE: 0.02},
        cv_score=0.80,
        test_score=0.75,
        gate=gate,
    )
    # cv_mdd=0.10, test_mdd=0.155 -> gdr_mdd=+55%: 동일 변동성(ratio=1 -> 한도 30%)은 위반, 2배 변동성(1차 선형 ratio=2 -> 한도 60%)은 통과
    # cv_mdd=0.10, test_mdd=0.18 -> gdr_mdd=+80%: 동일 변동성(30%)과 2배 변동성(1차 선형 한도 60%) 모두 위반
    fail_mdd_same_regime, _, gdr_mdd_80, _, v_mdd_fail = check_overfit_gate(
        {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02},
        {EvaluationMetric.MDD: 0.18, EvaluationMetric.RMSE: 0.02},
        cv_score=0.80,
        test_score=0.75,
        gate=gate,
        cv_target_std=0.02,
        test_target_std=0.02,
    )
    pass_mdd_vol_regime, _, _, rir_norm, v_mdd_regime = check_overfit_gate(
        {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02},
        {EvaluationMetric.MDD: 0.155, EvaluationMetric.RMSE: 0.04},
        cv_score=0.80,
        test_score=0.75,
        gate=gate,
        cv_target_std=0.02,
        test_target_std=0.04,
    )
    fail_mdd_vol_regime_linear, _, _, _, v_mdd_regime_fail = check_overfit_gate(
        {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02},
        {EvaluationMetric.MDD: 0.18, EvaluationMetric.RMSE: 0.04},
        cv_score=0.80,
        test_score=0.75,
        gate=gate,
        cv_target_std=0.02,
        test_target_std=0.04,
    )

    # 3) 미보정 RIR 초과 및 DSR 미달
    fail_rir_dsr, _, _, rir_raw, v_rir_dsr = check_overfit_gate(
        {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02},
        {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.03},
        cv_score=0.80,
        test_score=0.75,
        gate=gate,
        dsr=0.79,
    )

    # 검증 (Assert)
    assert expected_dynamic_cap == pytest.approx(0.7936, abs=1e-12)
    assert pass_dyn_cap is True and v_dyn_cap_ok == []
    assert gdr_s_dyn_cap == pytest.approx((1.28 - 0.847) / 1.28 * 100.0)
    assert fail_explicit_cap is False
    assert any("동적 신뢰 하한 미달" in m and "cap(explicit): 0.8500" in m for m in v_explicit_cap_fail)
    # max_score_lower_bound=None 시 중복 동적 캡 없이 단일 GDR(Score)만 보고
    assert fail_dyn_cap_below is False
    assert not any("cap(dynamic)" in m for m in v_dyn_cap_below)
    assert any("GDR(Score)" in m for m in v_dyn_cap_below)

    assert pass_raw_lb is True and v_raw_lb_ok == [] and gdr_s_ok == pytest.approx(
        (0.80 - (expected_lb + 0.01)) / 0.80 * 100.0
    )
    assert fail_raw_lb is False and len(v_raw_lb_fail) == 1 and "동적 신뢰 하한 미달" in v_raw_lb_fail[0]
    assert fail_gdr_no_std is False and gdr_s_high == pytest.approx(40.0) and any("GDR(Score)" in m for m in v_gdr_no_std)
    assert fail_gdr_with_std is False and any("GDR(Score)" in m for m in v_gdr_with_std)

    assert pass_safe_mdd is True and gdr_mdd_safe == pytest.approx(100.0) and v_safe_mdd == []
    assert fail_mdd_same_regime is False and gdr_mdd_80 == pytest.approx(80.0) and any("GDR(MDD)" in m for m in v_mdd_fail)
    # 타겟 표준편차가 2배 확대된 경우 RMSE도 2배여도 정규화 NRMSE 비율 RIR == 1.0, 1차 선형 MDD 한도 60%로 +55%는 통과하고 +80%는 차단
    assert pass_mdd_vol_regime is True and rir_norm == pytest.approx(1.0) and v_mdd_regime == []
    assert fail_mdd_vol_regime_linear is False and any("GDR(MDD)" in m for m in v_mdd_regime_fail)

    assert fail_rir_dsr is False and rir_raw == pytest.approx(1.5)
    assert any("RIR" in m for m in v_rir_dsr) and any("DSR" in m for m in v_rir_dsr)


def test_check_overfit_gate_pbo_fail_closed_contract() -> None:
    # 준비 (Arrange) — PBO 정상(None, float 경계, np.float32) vs 과적합(>0.50) vs 오염(음수, >1, NaN, Inf, bool, str)
    gate = OverfitGate()
    clean_metrics = {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02}

    def _run_pbo(pbo_val: Any) -> tuple[bool, list[str]]:
        passed, _, _, _, violations = check_overfit_gate(
            clean_metrics, clean_metrics, cv_score=0.80, test_score=0.80, gate=gate, dsr=0.90, pbo=pbo_val
        )
        return passed, violations

    # 실행 (Act) & 검증 (Assert) — 정상 경계 수용
    for valid_pbo in (None, 0.0, 0.50, np.float32(0.35)):
        passed, violations = _run_pbo(valid_pbo)
        assert passed is True, f"valid_pbo={valid_pbo!r} should pass, got violations={violations}"

    # 과적합 임계 초과 차단
    passed_high, v_high = _run_pbo(0.51)
    assert passed_high is False and any("PBO 과적합 초과" in msg for msg in v_high)

    # 확률 범위 이탈 (음수, > 1.0) Fail-Closed 차단
    for out_of_range in (-0.1, 1.2):
        passed_oor, v_oor = _run_pbo(out_of_range)
        assert passed_oor is False and any("PBO 확률 범위 이탈" in msg for msg in v_oor)

    # 비유한값 (NaN, Inf) Fail-Closed 차단
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        passed_nf, v_nf = _run_pbo(non_finite)
        assert passed_nf is False and any("PBO 비유한 값" in msg for msg in v_nf)

    # 불리언(int 서브클래스 우회 차단) 및 비수치 문자열 Fail-Closed 차단
    for corrupt_type in (True, False, np.bool_(False), "0.10"):
        passed_bad, v_bad = _run_pbo(corrupt_type)
        assert passed_bad is False and any("PBO 비수치/오염 값" in msg for msg in v_bad)


def test_get_score_report_dataframe_and_cv_context_integration() -> None:
    # 준비 (Arrange) — DataFrame 입력(3개 모델: 정상, 과적합 PBO, OOF/Holdout 이원 경계 t=1.50) + cv_context
    candidates_df = pd.DataFrame(
        {
            "mda": [0.62, 0.62, 0.62],
            "rmse": [0.02, 0.02, 0.02],
            "rank_ic": [0.15, 0.15, 0.15],
            "icir": [0.80, 0.80, 0.80],
            "signal_sharpe": [1.20, 1.20, 1.20],
            "sortino_ratio": [1.50, 1.50, 1.50],
            "mdd": [0.12, 0.12, 0.12],
            "factor_t_stat": [2.50, 2.50, 1.50],
        },
        index=["model_ok", "model_overfit", "model_holdout_only"],
    )
    cv_metrics = {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02}
    cv_context = {
        "model_ok": {"cv_metrics": cv_metrics, "cv_score": 0.90, "test_score": 0.85, "dsr": 0.90, "pbo": 0.25},
        "model_overfit": {"cv_metrics": cv_metrics, "cv_score": 0.90, "test_score": 0.85, "dsr": 0.90, "pbo": 0.80},
    }

    # 실행 (Act)
    report_oof = get_score_report(candidates_df, cv_context=cv_context, target_std=0.05, is_holdout=False)
    report_holdout = get_score_report(candidates_df, cv_context=cv_context, target_std=0.05, is_holdout=True)

    # 검증 (Assert)
    assert report_oof.loc["model_ok", "final_verdict"] == "QUALIFIED"
    assert bool(report_oof.loc["model_ok", "overfit_gate_pass"]) is True
    assert report_oof.loc["model_ok", "key_violations"] == "None"

    assert report_oof.loc["model_overfit", "final_verdict"] == "DISQUALIFIED"
    assert bool(report_oof.loc["model_overfit", "overfit_gate_pass"]) is False
    assert "PBO 과적합 초과" in str(report_oof.loc["model_overfit", "key_violations"])

    assert report_oof.loc["model_holdout_only", "final_verdict"] == "DISQUALIFIED"
    assert bool(report_oof.loc["model_holdout_only", "stat_gate_pass"]) is False
    assert report_holdout.loc["model_holdout_only", "final_verdict"] == "QUALIFIED"
    assert bool(report_holdout.loc["model_holdout_only", "stat_gate_pass"]) is True

    with pytest.raises(TypeError, match="지원하지 않는 입력 형식"):
        get_score_report(["invalid_type"])  # type: ignore[arg-type]


def test_composite_score_ssot_hand_calc_and_optional_gate_filtering() -> None:
    # 준비 (Arrange) — 2계층 상한 클리핑(m_top), 하한 클리핑(trial_low), 비클리핑 선형 구간(m_bad_fin) 손계산 오라클
    weights = Weights(layer_1_ml=0.30, layer_2_factor=0.70)
    # 1) 상한 클리핑: MDA=0.80 -> (0.30/0.15)=2.0 -> clip 1.5, RankIC=0.30 -> clip 1.5, ICIR=1.80 -> clip 1.0
    expected_top_l1 = 1.5
    expected_top_l2 = 0.70 * 1.5 + 0.30 * 1.0
    expected_top_score = 0.30 * expected_top_l1 + 0.70 * expected_top_l2

    # 2) 하한 클리핑: MDA=0.20 -> (-0.30/0.15)=-2.0 -> clip -1.0, RankIC=-0.30 -> clip -1.0, ICIR=-0.50 -> clip 0.0
    expected_low_l1 = -1.0
    expected_low_l2 = 0.70 * (-1.0) + 0.30 * 0.0
    expected_low_score = 0.30 * expected_low_l1 + 0.70 * expected_low_l2

    # 3) 비클리핑 선형 구간(m_bad_fin): MDA=0.56 -> 0.40, RankIC=0.09 -> 0.60, ICIR=0.60 -> 0.40
    expected_linear_l1 = (0.56 - 0.50) / 0.15
    expected_linear_l2 = 0.70 * (0.09 / 0.15) + 0.30 * (0.60 / 1.50)
    expected_linear_score = 0.30 * expected_linear_l1 + 0.70 * expected_linear_l2

    candidates_df = pd.DataFrame(
        {
            "MDA": [0.80, 0.56, 0.58, 0.42],
            "rmse": [0.02, 0.02, 0.02, 0.02],
            "rank_ic": [0.30, 0.09, 0.00, 0.12],
            "icir": [1.80, 0.60, 0.60, 0.60],
            "signal_sharpe": [1.20, 1.00, 1.00, 1.00],
            "sortino_ratio": [1.50, 1.20, 1.20, 1.20],
            "mdd": [0.10, 0.45, 0.10, 0.10],
            "unknown_extra_col": [1.0, 2.0, 3.0, 4.0],
        },
        index=["m_top", "m_bad_fin", "m_bad_factor", "m_bad_ml"],
    )

    # 실행 (Act)
    layer_top = compute_layer_scores({"MDA": 0.80, "RANK_IC": 0.30, "icir": 1.80, "ignored_key": 99.0})
    trial_top = get_trial_score({"mda": 0.80, "rank_ic": 0.30, "icir": 1.80}, weights=weights)
    low_metrics = {
        EvaluationMetric.MDA: 0.20,
        EvaluationMetric.RANK_IC: -0.30,
        EvaluationMetric.ICIR: -0.50,
    }
    layer_low = compute_layer_scores(low_metrics)
    trial_low = get_trial_score(low_metrics, weights=weights)
    trial_linear = get_trial_score({"mda": 0.56, "rank_ic": 0.09, "icir": 0.60}, weights=weights)

    lb_base = get_score(candidates_df, weights=weights, target_std=0.05)
    lb_with_fin = get_score(candidates_df, finance_gate=FinanceGate(), weights=weights, target_std=0.05)

    # 검증 (Assert) — 상·하한 클리핑 및 비클리핑 선형 손계산, get_trial_score↔get_score SSOT 일치, 선택적 게이트 및 TypeError
    assert layer_top["score_l1_ml"] == pytest.approx(expected_top_l1, abs=1e-12)
    assert layer_top["score_l2_factor"] == pytest.approx(expected_top_l2, abs=1e-12)
    assert trial_top == pytest.approx(expected_top_score, abs=1e-12)

    assert layer_low["score_l1_ml"] == pytest.approx(expected_low_l1, abs=1e-12)
    assert layer_low["score_l2_factor"] == pytest.approx(expected_low_l2, abs=1e-12)
    assert trial_low == pytest.approx(expected_low_score, abs=1e-12)

    assert list(lb_base.index) == ["m_top", "m_bad_fin"]
    assert list(lb_base["rank"]) == [1, 2]
    assert lb_base.loc["m_top", "composite_score"] == pytest.approx(trial_top, abs=1e-12)
    assert lb_base.loc["m_bad_fin", "score_l1_ml"] == pytest.approx(expected_linear_l1, abs=1e-12)
    assert lb_base.loc["m_bad_fin", "score_l2_factor"] == pytest.approx(expected_linear_l2, abs=1e-12)
    assert lb_base.loc["m_bad_fin", "composite_score"] == pytest.approx(expected_linear_score, abs=1e-12)
    assert lb_base.loc["m_bad_fin", "composite_score"] == pytest.approx(trial_linear, abs=1e-12)
    assert list(lb_with_fin.index) == ["m_top"]
    assert int(lb_with_fin.loc["m_top", "rank"]) == 1

    with pytest.raises(TypeError, match="지원하지 않는 입력 형식"):
        get_score(["invalid_candidates"])  # type: ignore[arg-type]


def test_criteria_tier1_to_tier5_non_finite_fail_closed() -> None:
    # 준비 (Arrange) — IEEE-754 NaN 부등식 우회 및 유리 부호 ±Inf(+inf 수익성, -inf 손실/낙폭) 거짓 통과 차단
    ml_gate = MLValidityGate()
    factor_gate = FactorQualityGate()
    finance_gate = FinanceGate()
    overfit_gate = OverfitGate()

    # 실행 (Act) — Tier 1~3 각 NaN / 유리 부호 ±Inf 대표 쌍
    t1_nan_ok, t1_nan_v = check_ml_validity_gate(
        {EvaluationMetric.MDA: float("nan"), EvaluationMetric.RMSE: float("nan")}, ml_gate, target_std=0.05
    )
    t1_inf_ok, t1_inf_v = check_ml_validity_gate(
        {EvaluationMetric.MDA: float("inf"), EvaluationMetric.RMSE: float("-inf")}, ml_gate, target_std=0.05
    )

    t2_nan_ok, t2_nan_v = check_factor_quality_gate(
        {EvaluationMetric.RANK_IC: float("nan"), EvaluationMetric.ICIR: float("nan")}, factor_gate
    )
    t2_inf_ok, t2_inf_v = check_factor_quality_gate(
        {EvaluationMetric.RANK_IC: float("inf"), EvaluationMetric.ICIR: float("inf")}, factor_gate
    )

    t3_nan_ok, t3_nan_v = check_finance_gate(
        {
            EvaluationMetric.SIGNAL_SHARPE: float("nan"),
            EvaluationMetric.SORTINO_RATIO: float("nan"),
            EvaluationMetric.MDD: float("nan"),
        },
        finance_gate,
    )
    t3_inf_ok, t3_inf_v = check_finance_gate(
        {
            EvaluationMetric.SIGNAL_SHARPE: float("inf"),
            EvaluationMetric.SORTINO_RATIO: float("inf"),
            EvaluationMetric.MDD: float("-inf"),
        },
        finance_gate,
    )

    # Tier 5: (1) CV측 NaN + DSR NaN, (2) Test측 유리 부호 ±Inf/NaN + DSR +Inf (양쪽 or 피연산자 전부 커버)
    t5_cv_ok, gdr_s_cv, gdr_m_cv, rir_cv, t5_cv_v = check_overfit_gate(
        cv_metrics={EvaluationMetric.MDD: float("nan"), EvaluationMetric.RMSE: float("nan")},
        test_metrics={EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02},
        cv_score=float("nan"),
        test_score=0.80,
        gate=overfit_gate,
        dsr=float("nan"),
    )
    t5_test_ok, gdr_s_test, gdr_m_test, rir_test, t5_test_v = check_overfit_gate(
        cv_metrics={EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02},
        test_metrics={EvaluationMetric.MDD: float("-inf"), EvaluationMetric.RMSE: float("nan")},
        cv_score=0.80,
        test_score=float("inf"),
        gate=overfit_gate,
        dsr=float("inf"),
    )

    # 검증 (Assert) — 전 계층 비유한 입력 Fail-Closed(passed is False) 및 항목별 위반 사유 기록 확인
    for passed, violations, expected_tags in (
        (t1_nan_ok, t1_nan_v, ("MDA 비유한 값", "RMSE 비유한 값")),
        (t1_inf_ok, t1_inf_v, ("MDA 비유한 값", "RMSE 비유한 값")),
        (t2_nan_ok, t2_nan_v, ("Rank IC 비유한 값", "ICIR 비유한 값")),
        (t2_inf_ok, t2_inf_v, ("Rank IC 비유한 값", "ICIR 비유한 값")),
        (t3_nan_ok, t3_nan_v, ("Signal Sharpe 비유한 값", "Sortino Ratio 비유한 값", "MDD 비유한 값")),
        (t3_inf_ok, t3_inf_v, ("Signal Sharpe 비유한 값", "Sortino Ratio 비유한 값", "MDD 비유한 값")),
    ):
        assert passed is False
        assert len(violations) == len(expected_tags)
        for tag in expected_tags:
            assert any(tag in msg for msg in violations)

    for passed, gdr_s, gdr_m, rir_val, violations in (
        (t5_cv_ok, gdr_s_cv, gdr_m_cv, rir_cv, t5_cv_v),
        (t5_test_ok, gdr_s_test, gdr_m_test, rir_test, t5_test_v),
    ):
        assert passed is False
        assert np.isnan(gdr_s) and np.isnan(gdr_m) and np.isnan(rir_val)
        assert len(violations) == 4
        for tag in ("Score 비유한 값", "MDD 비유한 값", "RIR 비유한 값", "DSR 비유한 값"):
            assert any(tag in msg for msg in violations)


def test_check_overfit_gate_n_cv_folds_parameterized_confidence_lower_bound() -> None:
    # 준비 (Arrange) — 명시 max_score_lower_bound=0.85 하에서 Fold 수(F=3 vs F=10 vs F<=0 방어 F=1)별
    # 예측 오차 배수 sqrt(1 + 1/F) 손계산 신뢰 하한 오라클 구성
    gate = OverfitGate(max_score_lower_bound=0.85)
    clean_metrics = {EvaluationMetric.MDD: 0.10, EvaluationMetric.RMSE: 0.02}
    cv_score = 0.80
    cv_score_std = 0.08

    lb_f3 = cv_score - gate.k_score_sigma * (cv_score_std * float(np.sqrt(1.0 + 1.0 / 3.0)))
    lb_f10 = cv_score - gate.k_score_sigma * (cv_score_std * float(np.sqrt(1.0 + 1.0 / 10.0)))
    lb_f1_clamped = cv_score - gate.k_score_sigma * (cv_score_std * float(np.sqrt(1.0 + 1.0 / 1.0)))
    test_between_3_and_10 = 0.5 * (lb_f3 + lb_f10)

    # 실행 (Act)
    pass_f3_mid, _, _, _, v_f3_mid = check_overfit_gate(
        clean_metrics, clean_metrics, cv_score=cv_score, test_score=test_between_3_and_10,
        gate=gate, dsr=0.90, cv_score_std=cv_score_std, n_cv_folds=3,
    )
    fail_f10_mid, _, _, _, v_f10_mid = check_overfit_gate(
        clean_metrics, clean_metrics, cv_score=cv_score, test_score=test_between_3_and_10,
        gate=gate, dsr=0.90, cv_score_std=cv_score_std, n_cv_folds=10,
    )
    fail_f3_below, _, _, _, v_f3_below = check_overfit_gate(
        clean_metrics, clean_metrics, cv_score=cv_score, test_score=lb_f3 - 1e-4,
        gate=gate, dsr=0.90, cv_score_std=cv_score_std, n_cv_folds=3,
    )
    pass_f10_above, _, _, _, v_f10_above = check_overfit_gate(
        clean_metrics, clean_metrics, cv_score=cv_score, test_score=lb_f10 + 1e-4,
        gate=gate, dsr=0.90, cv_score_std=cv_score_std, n_cv_folds=10,
    )
    fail_f0_below, _, _, _, v_f0_below = check_overfit_gate(
        clean_metrics, clean_metrics, cv_score=cv_score, test_score=lb_f1_clamped - 1e-4,
        gate=gate, dsr=0.90, cv_score_std=cv_score_std, n_cv_folds=0,
    )
    pass_fneg_above, _, _, _, v_fneg_above = check_overfit_gate(
        clean_metrics, clean_metrics, cv_score=cv_score, test_score=lb_f1_clamped + 1e-4,
        gate=gate, dsr=0.90, cv_score_std=cv_score_std, n_cv_folds=-3,
    )

    # 검증 (Assert) — F=3 vs F=10 경계 분리, 손계산 하한 정확 일치 및 n_cv_folds <= 0의 F=1 클램프 방어
    assert lb_f1_clamped < lb_f3 < lb_f10 < 0.85
    assert pass_f3_mid is True and v_f3_mid == []
    assert fail_f10_mid is False and len(v_f10_mid) == 1 and f"{lb_f10:.4f}" in v_f10_mid[0]
    assert fail_f3_below is False and len(v_f3_below) == 1 and f"{lb_f3:.4f}" in v_f3_below[0]
    assert pass_f10_above is True and v_f10_above == []
    assert fail_f0_below is False and len(v_f0_below) == 1 and f"{lb_f1_clamped:.4f}" in v_f0_below[0]
    assert pass_fneg_above is True and v_fneg_above == []


# ==============================================================================
# 4. champion_selector.py: 설정 연동, 적격 선별, PBO/DSR 전파, 기본 Fail-Closed & 명시 폴백
# ==============================================================================
def test_champion_selector_from_config_wiring_and_empty_models_guard() -> None:
    # 준비 (Arrange) — 기본 ModelConfig 및 커스텀 ModelConfig(forecast_horizon=5, allow_fallback=True)
    default_cfg = ModelConfig()
    custom_cfg = ModelConfig.model_validate(
        {
            "optimization": {"cv": {"forecast_horizon": 5}},
            "validation": {"dsr": {"min_probability": 0.85}, "pbo": {"max_pbo": 0.45, "warning_pbo": 0.25}},
            "evaluation": {"champion_fallback": {"allow_fallback": True}},
        }
    )
    explicit_evaluator = ModelEvaluator(holding_period=10)

    # 실행 (Act)
    default_direct = ChampionModelSelector()
    default_from_cfg = ChampionModelSelector.from_config(default_cfg)
    selector_auto_eval = ChampionModelSelector.from_config(custom_cfg)
    selector_explicit_eval = ChampionModelSelector.from_config(custom_cfg, evaluator=explicit_evaluator)

    # 검증 (Assert) — 기본 Fail-Closed, forecast_horizon 바인딩, 명시 evaluator 우선 보존, 예외 방어
    assert default_direct.allow_fallback is False
    assert default_from_cfg.allow_fallback is False
    assert default_from_cfg.evaluator.holding_period == default_cfg.optimization.cv.forecast_horizon

    assert selector_auto_eval.overfit_gate.min_dsr == pytest.approx(0.85)
    assert selector_auto_eval.overfit_gate.max_pbo == pytest.approx(0.45)
    assert selector_auto_eval.allow_fallback is True
    assert selector_auto_eval.evaluator.holding_period == 5

    assert selector_explicit_eval.evaluator is explicit_evaluator
    assert selector_explicit_eval.evaluator.holding_period == 10

    with pytest.raises(TypeError, match="ModelConfig"):
        ChampionModelSelector.from_config(custom_cfg.evaluation)  # type: ignore[arg-type]

    empty_X = pd.DataFrame({"signal_feature": [0.1, 0.2]})
    empty_y = pd.Series([0.1, 0.2])
    with pytest.raises(ValueError, match="비어 있습니다"):
        selector_auto_eval.select_champion({}, empty_X, empty_y)


def test_champion_selector_qualified_path_and_reports(champion_test_bundle: Dict[str, Any]) -> None:
    # 준비 (Arrange) — 3모델(strong_high, strong_mid 적격, weak_model 탈락)
    selector = ChampionModelSelector.from_config(ModelConfig())
    models = champion_test_bundle["models"]
    X_test = champion_test_bundle["X_test"]
    y_test = champion_test_bundle["y_test"]

    # 실행 (Act)
    result = selector.select_champion(models=models, X_test=X_test, y_test=y_test)
    result_explicit_cap = selector.select_champion(
        models=models,
        X_test=X_test,
        y_test=y_test,
        overfit_gate=OverfitGate(max_score_lower_bound=0.85),
    )

    # 검증 (Assert) — 적격 튜플, 리더보드 1위 strong_high 정상 선정 및 Tier 4/5 gate_spec_report 명세 검증
    assert result.is_fallback is False
    assert result.fallback_reason is None
    assert result.qualified_model_names == ("strong_high", "strong_mid")
    assert result.champion_model_name == "strong_high"
    assert result.champion_model is models["strong_high"]
    assert list(result.leaderboard.index) == ["strong_high", "strong_mid"]
    assert list(result.leaderboard["rank"]) == [1, 2]
    assert result.leaderboard.loc["strong_high", "composite_score"] > result.leaderboard.loc["strong_mid", "composite_score"]

    assert result.audit_report.loc["strong_high", "final_verdict"] == "QUALIFIED"
    assert result.audit_report.loc["strong_mid", "final_verdict"] == "QUALIFIED"
    assert result.audit_report.loc["weak_model", "final_verdict"] == "DISQUALIFIED"

    gate_spec = result.gate_spec_report
    tier4_threshold = str(gate_spec.loc["Tier 4: Statistical Gate", "임계 기준 (Threshold)"])
    tier4_purpose = str(gate_spec.loc["Tier 4: Statistical Gate", "통제 및 감사 목적"])
    tier5_threshold = str(gate_spec.loc["Tier 5: Overfit Gate", "임계 기준 (Threshold)"])
    tier5_explicit_threshold = str(
        result_explicit_cap.gate_spec_report.loc["Tier 5: Overfit Gate", "임계 기준 (Threshold)"]
    )

    assert "Holdout 단측 HAC t ≥ 1.32" in tier4_threshold
    assert "OOF 양측 ≥ 1.96" in tier4_threshold
    assert "Newey-West HAC" in tier4_purpose
    assert "GDR(Score) ≤ 38.0%" in tier5_threshold
    assert "1차 변동성 레짐 보정" in tier5_threshold
    assert "PBO ≤ 0.50" in tier5_threshold
    assert "Score Cap ≤ 0.85" in tier5_explicit_threshold

    summary = result.champion_summary_report
    assert "5대 게이트 전수 통과" in str(summary.loc["선정 모델 식별 명칭", "세부 설명 및 산출 공식"])
    assert "Newey-West HAC" in str(summary.loc["Factor t-stat (유의성)", "세부 설명 및 산출 공식"])


def test_champion_selector_pbo_and_dsr_propagation_disqualifies_top_scorer(
    champion_test_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — 최고 점수 strong_high에 고위험 PBO(0.75) 주입, strong_mid는 건전(PBO=0.20, DSR=0.92)
    selector = ChampionModelSelector.from_config(ModelConfig())
    models = champion_test_bundle["models"]
    X_test = champion_test_bundle["X_test"]
    y_test = champion_test_bundle["y_test"]

    baseline = selector.select_champion(models=models, X_test=X_test, y_test=y_test)
    high_eval = baseline.evaluation_results["strong_high"]
    mid_eval = baseline.evaluation_results["strong_mid"]
    fold_stab = pd.DataFrame({"Std (σ)": [0.05]}, index=["Composite Score"])

    opt_results_pbo = {
        "strong_high": SimpleNamespace(
            tuned_metrics=high_eval.metrics,
            best_score=high_eval.composite_score,
            dsr=0.95,
            pbo=0.75,
            target_std=float(y_test.std(ddof=1)),
            fold_stability_df=fold_stab,
        ),
        "strong_mid": SimpleNamespace(
            tuned_metrics=mid_eval.metrics,
            best_score=mid_eval.composite_score,
            dsr=0.92,
            pbo=0.20,
            cv_target_std=float(y_test.std(ddof=1)),
            fold_stability_df=fold_stab,
        ),
        "non_existent_model": SimpleNamespace(tuned_metrics={}, best_score=0.0),
    }

    opt_results_dsr = {
        "strong_high": SimpleNamespace(
            tuned_metrics=high_eval.metrics,
            best_score=high_eval.composite_score,
            dsr=0.55,
            pbo=0.10,
            target_std=float(y_test.std(ddof=1)),
        ),
        "strong_mid": SimpleNamespace(
            tuned_metrics=mid_eval.metrics,
            best_score=mid_eval.composite_score,
            dsr=0.90,
            pbo=0.10,
            target_std=float(y_test.std(ddof=1)),
        ),
    }

    # 실행 (Act)
    res_pbo = selector.select_champion(
        models=models, X_test=X_test, y_test=y_test, optimization_results=opt_results_pbo
    )
    res_dsr = selector.select_champion(
        models=models, X_test=X_test, y_test=y_test, optimization_results=opt_results_dsr
    )

    # 검증 (Assert) — PBO·DSR 위반이 strong_high를 OverfitGate에서 탈락시켜 strong_mid가 정상 승격
    assert res_pbo.is_fallback is False
    assert res_pbo.qualified_model_names == ("strong_mid",)
    assert res_pbo.champion_model_name == "strong_mid"
    assert bool(res_pbo.audit_report.loc["strong_high", "overfit_gate_pass"]) is False
    assert "PBO 과적합 초과" in str(res_pbo.audit_report.loc["strong_high", "key_violations"])
    assert list(res_pbo.leaderboard.index) == ["strong_mid"]

    assert res_dsr.is_fallback is False
    assert res_dsr.qualified_model_names == ("strong_mid",)
    assert res_dsr.champion_model_name == "strong_mid"
    assert bool(res_dsr.audit_report.loc["strong_high", "overfit_gate_pass"]) is False
    assert "DSR 신뢰도 미달" in str(res_dsr.audit_report.loc["strong_high", "key_violations"])


def test_champion_selector_fallback_tiebreak_and_strict_rejection(
    champion_test_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — Holdout 단측 임계치(min_holdout_factor_tstat=99.0)로 전 후보 탈락 강제:
    # 1) 기본 Fail-Closed(allow_fallback=False): 전 후보 탈락 시 ValueError 발생
    # 2) Holdout 이원 임계치 확인: min_factor_tstat=99.0이어도 min_holdout_factor_tstat=1.32이면 정상 통과
    # 3) 명시 폴백(allow_fallback=True): 동률 타이브레이크 및 통과 게이트 수 최우선
    X_test = champion_test_bundle["X_test"]
    y_test = champion_test_bundle["y_test"]
    models = champion_test_bundle["models"]

    normal_selector = ChampionModelSelector.from_config(ModelConfig())
    normal_res = normal_selector.select_champion(models, X_test, y_test)
    normal_columns = set(normal_res.leaderboard.columns)

    reordered_models = {
        "weak_model": models["weak_model"],
        "strong_mid": models["strong_mid"],
        "strong_high": models["strong_high"],
    }
    high_eval = normal_res.evaluation_results["strong_high"]
    mid_eval = normal_res.evaluation_results["strong_mid"]
    opt_results_gate_precedence = {
        "strong_high": SimpleNamespace(
            tuned_metrics=high_eval.metrics,
            best_score=high_eval.composite_score,
            dsr=0.95,
            pbo=0.80,
            target_std=float(y_test.std(ddof=1)),
        ),
        "strong_mid": SimpleNamespace(
            tuned_metrics=mid_eval.metrics,
            best_score=mid_eval.composite_score,
            dsr=0.92,
            pbo=0.20,
            target_std=float(y_test.std(ddof=1)),
        ),
    }

    impossible_stat_gate = StatisticalGate(min_factor_tstat=99.0, min_holdout_factor_tstat=99.0)
    default_fail_closed_selector = ChampionModelSelector(statistical_gate=impossible_stat_gate)
    holdout_only_relaxed_selector = ChampionModelSelector(
        statistical_gate=StatisticalGate(min_factor_tstat=99.0, min_holdout_factor_tstat=1.32),
    )
    fallback_selector = ChampionModelSelector(
        statistical_gate=impossible_stat_gate,
        allow_fallback=True,
    )

    # 실행 (Act)
    holdout_pass_res = holdout_only_relaxed_selector.select_champion(
        models=models, X_test=X_test, y_test=y_test
    )
    fb_tiebreak = fallback_selector.select_champion(models=reordered_models, X_test=X_test, y_test=y_test)
    fb_gate_precedence = fallback_selector.select_champion(
        models=models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=opt_results_gate_precedence,
    )

    # 검증 (Assert) — 1) 기본 Fail-Closed(allow_fallback=False) 전 후보 탈락 시 감사 리포트 포함 ValueError
    assert default_fail_closed_selector.allow_fallback is False
    with pytest.raises(ValueError, match="감사 리포트"):
        default_fail_closed_selector.select_champion(models=models, X_test=X_test, y_test=y_test)

    # 2) Holdout 평가는 min_holdout_factor_tstat 적용 확인
    assert holdout_pass_res.is_fallback is False
    assert holdout_pass_res.qualified_model_names == ("strong_high", "strong_mid")

    # 3) 명시 폴백 동률 시 composite_score 타이브레이크 + 정상 스키마 1행 리더보드 및 빈 적격 튜플
    assert fb_tiebreak.is_fallback is True
    assert fb_tiebreak.qualified_model_names == ()
    assert fb_tiebreak.fallback_reason is not None and "4/5" in fb_tiebreak.fallback_reason
    assert fb_tiebreak.champion_model_name == "strong_high"
    assert fb_tiebreak.champion_model is models["strong_high"]
    assert len(fb_tiebreak.leaderboard) == 1
    assert list(fb_tiebreak.leaderboard.index) == ["strong_high"]
    assert int(fb_tiebreak.leaderboard.iloc[0]["rank"]) == 1
    assert set(fb_tiebreak.leaderboard.columns) == normal_columns

    summary = fb_tiebreak.champion_summary_report
    assert "[FALLBACK 선정]" in str(summary.loc["선정 모델 식별 명칭", "세부 설명 및 산출 공식"])

    # 4) 통과 게이트 개수 최우선(4/5 strong_mid > 3/5 strong_high, 점수 역전 시에도 게이트 수 우선)
    assert fb_gate_precedence.is_fallback is True
    assert fb_gate_precedence.qualified_model_names == ()
    assert fb_gate_precedence.champion_model_name == "strong_mid"
    assert fb_gate_precedence.champion_model is models["strong_mid"]
    assert fb_gate_precedence.fallback_reason is not None and "4/5" in fb_gate_precedence.fallback_reason
    assert high_eval.composite_score > mid_eval.composite_score

    # 5) 호출 시점 오버라이드(allow_fallback=False) -> 감사 리포트 포함 ValueError
    with pytest.raises(ValueError, match="감사 리포트"):
        fallback_selector.select_champion(
            models=models, X_test=X_test, y_test=y_test, allow_fallback=False
        )


def test_champion_selector_cv_context_priority_and_fold_count(
    champion_test_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — select_champion 공개 API 반환값만으로 _build_cv_context 4대 계약을 검증:
    # (a) 유한 raw_cv_score 우선 vs 페널티 차감 best_score, (b) 비유한/bool raw_cv_score 안전 폴백,
    # (c) cv_target_std 우선순위(명시 > opt.cv_target_std > opt.target_std) 및 미제공/퇴화 폴백,
    # (d) 3-Fold fold_stability_df의 n_cv_folds=3 추출 및 명시 cv_score_std 우선순위
    selector = ChampionModelSelector.from_config(ModelConfig())
    models = champion_test_bundle["models"]
    X_test = champion_test_bundle["X_test"]
    y_test = champion_test_bundle["y_test"]
    test_std = float(y_test.std(ddof=1))

    baseline = selector.select_champion(models=models, X_test=X_test, y_test=y_test)
    high_eval = baseline.evaluation_results["strong_high"]
    mid_eval = baseline.evaluation_results["strong_mid"]
    high_score = high_eval.composite_score
    mid_score = mid_eval.composite_score

    # (a) raw_cv_score가 유한이면 best_score 대신 비교됨:
    # strong_high는 best_score=test(0% GDR 통과)이나 raw_cv_score=2*test(50% GDR 탈락),
    # strong_mid는 best_score=2*test(50% GDR 탈락)이나 raw_cv_score=1.05*test(4.8% GDR 통과)
    opt_raw_priority = {
        "strong_high": SimpleNamespace(
            tuned_metrics=high_eval.metrics,
            best_score=high_score,
            raw_cv_score=high_score * 2.0,
            dsr=0.95,
            pbo=0.10,
            cv_target_std=test_std,
        ),
        "strong_mid": SimpleNamespace(
            tuned_metrics=mid_eval.metrics,
            best_score=mid_score * 2.0,
            raw_cv_score=mid_score * 1.05,
            dsr=0.95,
            pbo=0.10,
            cv_target_std=test_std,
        ),
    }

    # (b) raw_cv_score가 NaN 또는 bool(True)일 때 best_score로 안전 폴백
    opt_raw_fallback = {
        "strong_high": SimpleNamespace(
            tuned_metrics=high_eval.metrics,
            best_score=high_score,
            raw_cv_score=float("nan"),
            dsr=0.95,
            pbo=0.10,
            cv_target_std=test_std,
        ),
        "strong_mid": SimpleNamespace(
            tuned_metrics=mid_eval.metrics,
            best_score=mid_score * 2.0,
            raw_cv_score=True,
            dsr=0.95,
            pbo=0.10,
            cv_target_std=test_std,
        ),
    }

    # (c) cv_target_std 우선순위 및 미제공/퇴화 폴백:
    # cv_rmse = test_rmse / 2.0 -> cv_target_std == 0.5*test_std이면 정규화 RIR=1.0(통과),
    # 미제공/퇴화(None/0.0/NaN) 또는 test_std와 동일하면 RIR=2.0 > 1.25(탈락)
    half_rmse_metrics = {
        **high_eval.metrics,
        EvaluationMetric.RMSE: high_eval.metrics[EvaluationMetric.RMSE] * 0.5,
    }
    opt_std_explicit_override = {
        "strong_high": SimpleNamespace(
            tuned_metrics=half_rmse_metrics,
            best_score=high_score,
            dsr=0.95,
            cv_target_std=test_std,
            target_std=test_std,
        ),
    }
    opt_std_opt_cv_vs_target = {
        "strong_high": SimpleNamespace(
            tuned_metrics=half_rmse_metrics,
            best_score=high_score,
            dsr=0.95,
            cv_target_std=test_std * 0.5,
            target_std=test_std,
        ),
        "strong_mid": SimpleNamespace(
            tuned_metrics={
                **mid_eval.metrics,
                EvaluationMetric.RMSE: mid_eval.metrics[EvaluationMetric.RMSE] * 0.5,
            },
            best_score=mid_score,
            dsr=0.95,
            target_std=test_std * 0.5,
        ),
    }
    opt_std_degenerate = {
        "strong_high": SimpleNamespace(
            tuned_metrics=half_rmse_metrics,
            best_score=high_score,
            dsr=0.95,
            cv_target_std=0.0,
        ),
        "strong_mid": SimpleNamespace(
            tuned_metrics={
                **mid_eval.metrics,
                EvaluationMetric.RMSE: mid_eval.metrics[EvaluationMetric.RMSE] * 0.5,
            },
            best_score=mid_score,
            dsr=0.95,
            cv_target_std=float("nan"),
        ),
    }

    # (d) 3-Fold 추출 및 명시 cv_score_std 우선순위:
    # explicit cap=2.0, cv_score_std=0.08에서 mid_score가 lb_3 < mid_score < lb_5 사이에 놓이고,
    # fold_df_3의 Std (σ)=0.001로 덮어씌워지면 lb_3가 급상승해 즉시 탈락하도록 설계
    k_sigma = selector.overfit_gate.k_score_sigma
    cv_std_val = 0.08
    margin_3 = k_sigma * cv_std_val * float(np.sqrt(1.0 + 1.0 / 3.0))
    margin_5 = k_sigma * cv_std_val * float(np.sqrt(1.0 + 1.0 / 5.0))
    cv_score_between_3_and_5 = mid_score + 0.5 * (margin_3 + margin_5)
    expected_lb_5 = cv_score_between_3_and_5 - margin_5

    fold_df_3 = pd.DataFrame(
        {
            "Fold 1": [0.80],
            "Fold 2": [0.85],
            "Fold 3": [0.90],
            "Mean": [0.85],
            "Std (σ)": [0.001],
            "Fold Notes": [0.0],
        },
        index=["Composite Score"],
    )
    fold_df_no_folds = pd.DataFrame({"Mean": [0.85], "Std (σ)": [cv_std_val]}, index=["Composite Score"])

    opt_3fold = {
        "strong_mid": SimpleNamespace(
            tuned_metrics=mid_eval.metrics,
            best_score=mid_score,
            raw_cv_score=cv_score_between_3_and_5,
            dsr=0.95,
            pbo=0.10,
            cv_target_std=test_std,
            cv_score_std=cv_std_val,
            fold_stability_df=fold_df_3,
        ),
    }
    opt_default_5fold = {
        "strong_mid": SimpleNamespace(
            tuned_metrics=mid_eval.metrics,
            best_score=mid_score,
            raw_cv_score=cv_score_between_3_and_5,
            dsr=0.95,
            pbo=0.10,
            cv_target_std=test_std,
            fold_stability_df=fold_df_no_folds,
        ),
    }

    # 실행 (Act)
    res_raw_priority = selector.select_champion(
        models=models, X_test=X_test, y_test=y_test, optimization_results=opt_raw_priority
    )
    res_raw_fallback = selector.select_champion(
        models=models, X_test=X_test, y_test=y_test, optimization_results=opt_raw_fallback
    )
    res_std_explicit = selector.select_champion(
        models=models,
        X_test=X_test,
        y_test=y_test,
        target_std=test_std,
        cv_target_std=test_std * 0.5,
        optimization_results=opt_std_explicit_override,
    )
    res_std_from_opt = selector.select_champion(
        models=models,
        X_test=X_test,
        y_test=y_test,
        target_std=test_std,
        optimization_results=opt_std_opt_cv_vs_target,
    )
    res_std_degen = ChampionModelSelector(allow_fallback=True).select_champion(
        models=models,
        X_test=X_test,
        y_test=y_test,
        target_std=test_std,
        optimization_results=opt_std_degenerate,
    )

    explicit_cap_gate = OverfitGate(max_score_lower_bound=2.0)
    res_3fold = selector.select_champion(
        models=models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=opt_3fold,
        overfit_gate=explicit_cap_gate,
    )
    res_5fold = selector.select_champion(
        models=models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=opt_default_5fold,
        overfit_gate=explicit_cap_gate,
    )

    # 검증 (Assert) — (a) raw_cv_score 양방향 우선 적용
    assert bool(res_raw_priority.audit_report.loc["strong_high", "overfit_gate_pass"]) is False
    assert "GDR(Score) 열화 초과 (50.00% > 38.0%)" in str(
        res_raw_priority.audit_report.loc["strong_high", "key_violations"]
    )
    assert bool(res_raw_priority.audit_report.loc["strong_mid", "overfit_gate_pass"]) is True
    assert res_raw_priority.champion_model_name == "strong_mid"

    # (b) NaN/bool raw_cv_score -> best_score 안전 폴백
    assert bool(res_raw_fallback.audit_report.loc["strong_high", "overfit_gate_pass"]) is True
    assert res_raw_fallback.champion_model_name == "strong_high"
    assert bool(res_raw_fallback.audit_report.loc["strong_mid", "overfit_gate_pass"]) is False
    assert "GDR(Score) 열화 초과 (50.00% > 38.0%)" in str(
        res_raw_fallback.audit_report.loc["strong_mid", "key_violations"]
    )

    # (c) cv_target_std 우선순위(명시 > opt.cv_target_std > opt.target_std) 및 퇴화(0.0/NaN) RIR 미보정 폴백
    assert bool(res_std_explicit.audit_report.loc["strong_high", "overfit_gate_pass"]) is True
    assert bool(res_std_from_opt.audit_report.loc["strong_high", "overfit_gate_pass"]) is True
    assert bool(res_std_from_opt.audit_report.loc["strong_mid", "overfit_gate_pass"]) is True
    assert bool(res_std_degen.audit_report.loc["strong_high", "overfit_gate_pass"]) is False
    assert "RIR(잔차팽창) 초과 (2.000 > 1.25)" in str(
        res_std_degen.audit_report.loc["strong_high", "key_violations"]
    )
    assert bool(res_std_degen.audit_report.loc["strong_mid", "overfit_gate_pass"]) is False
    assert "RIR(잔차팽창) 초과 (2.000 > 1.25)" in str(
        res_std_degen.audit_report.loc["strong_mid", "key_violations"]
    )

    # (d) 3-Fold 통과(명시 cv_score_std=0.08 우선, 표의 0.001로 덮어씌워지면 탈락) vs 5-Fold 차단
    assert bool(res_3fold.audit_report.loc["strong_mid", "overfit_gate_pass"]) is True
    assert bool(res_5fold.audit_report.loc["strong_mid", "overfit_gate_pass"]) is False
    assert f"{expected_lb_5:.4f}" in str(res_5fold.audit_report.loc["strong_mid", "key_violations"])


def test_champion_selector_dm_vs_zero_oracle_and_summary_report(
    champion_test_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — 기본 holding_period=20 vs 커스텀 holding_period=5 평가기 구성
    models = champion_test_bundle["models"]
    X_test = champion_test_bundle["X_test"]
    y_test = champion_test_bundle["y_test"]
    zero_baseline = np.zeros_like(y_test, dtype=np.float64)

    selector_h20 = ChampionModelSelector(evaluator=ModelEvaluator(holding_period=20))
    selector_h5 = ChampionModelSelector(evaluator=ModelEvaluator(holding_period=5))

    # 실행 (Act)
    res_h20 = selector_h20.select_champion(models=models, X_test=X_test, y_test=y_test)
    res_h5 = selector_h5.select_champion(models=models, X_test=X_test, y_test=y_test)

    champ_preds_h20 = res_h20.evaluation_results[res_h20.champion_model_name].predictions
    champ_preds_h5 = res_h5.evaluation_results[res_h5.champion_model_name].predictions
    exp_dm_h20 = metrics.diebold_mariano_test(
        y_true=y_test,
        y_pred_champion=zero_baseline,
        y_pred_challenger=champ_preds_h20,
        loss_metric="squared",
        holding_period=20,
    )
    exp_dm_h5 = metrics.diebold_mariano_test(
        y_true=y_test,
        y_pred_champion=zero_baseline,
        y_pred_challenger=champ_preds_h5,
        loss_metric="squared",
        holding_period=5,
    )

    # 검증 (Assert) — dm_vs_zero 튜플 오라클 일치, holding_period 전파 차이 및 summary report 노출 확인
    assert res_h20.dm_vs_zero is not None and res_h5.dm_vs_zero is not None
    assert res_h20.dm_vs_zero[0] == pytest.approx(exp_dm_h20[0], rel=1e-12)
    assert res_h20.dm_vs_zero[1] == pytest.approx(exp_dm_h20[1], rel=1e-12)
    assert res_h20.dm_vs_zero[0] > 0.0 and res_h20.dm_vs_zero[1] < 0.05

    assert res_h5.dm_vs_zero[0] == pytest.approx(exp_dm_h5[0], rel=1e-12)
    assert res_h5.dm_vs_zero[1] == pytest.approx(exp_dm_h5[1], rel=1e-12)
    assert res_h5.dm_vs_zero[0] != pytest.approx(res_h20.dm_vs_zero[0], rel=1e-3)

    summary_h20 = res_h20.champion_summary_report
    expected_dm_str = f"DM={res_h20.dm_vs_zero[0]:.2f} (p={res_h20.dm_vs_zero[1]:.4f})"
    assert summary_h20.loc["DM Test vs Zero (진단)", "값 / 수치"] == expected_dm_str
    assert "Zero-Skill" in str(summary_h20.loc["DM Test vs Zero (진단)", "세부 설명 및 산출 공식"])


# ==============================================================================
# 5. ensemble_evaluator.py: 정상 실행, Look-ahead 격리, 이원 HAC, PBO Fail-Closed & 누수 차단
# ==============================================================================
def test_evaluate_ensemble_normal_path_frozen_scales_and_diagnostics(
    ensemble_eval_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — 입력 원본 백업(비변경 불변식) 및 기대 N_eff = 1 / (0.6^2 + 0.4^2)
    pkg = ensemble_eval_bundle["optimization_package"]
    oof_df = ensemble_eval_bundle["oof_predictions"]
    y_oof = ensemble_eval_bundle["y_oof"]
    test_df = ensemble_eval_bundle["test_predictions"]
    y_test = ensemble_eval_bundle["y_test"]
    oof_folds = ensemble_eval_bundle["oof_fold_ids"]

    oof_backup = oof_df.copy(deep=True)
    test_backup = test_df.copy(deep=True)
    expected_n_eff = 1.0 / (0.60**2 + 0.40**2)
    expected_weighted_oof = 0.60 * oof_df["m_a"] + 0.40 * oof_df["m_b"]
    expected_weighted_test = 0.60 * test_df["m_a"] + 0.40 * test_df["m_b"]
    expected_frozen_std = float(expected_weighted_oof.std(ddof=1))

    # 실행 (Act)
    report = evaluate_ensemble(
        optimization_package=pkg,
        oof_predictions=oof_df,
        y_oof=y_oof,
        test_predictions=test_df,
        y_test=y_test,
        oof_fold_ids=oof_folds,
        forecast_horizon=2,
    )

    # 검증 (Assert) — 원본 비변경, 정상 적격 판정, 동결 스케일(Look-ahead 차단), 4종 감사표 정합성
    pd.testing.assert_frame_equal(oof_df, oof_backup)
    pd.testing.assert_frame_equal(test_df, test_backup)

    assert report["ensemble_verdict"] == "QUALIFIED"
    assert report["metadata"]["evaluation_partition"] == "test"
    assert report["metadata"]["has_test_partition"] is True
    assert report["metadata"]["active_models"] == ("m_a", "m_b")
    assert report["metadata"]["dropped_models"] == ("m_c",)

    # 동결 스케일 검증 및 Test Sharpe가 OOF 동결 pred_std로 계산되었음을 독립 재검산
    frozen = report["frozen_scales"]
    assert frozen["pred_stds"][OPTIMIZED_ENSEMBLE_NAME] == pytest.approx(expected_frozen_std, rel=1e-12)
    assert frozen["cv_target_std"] == pytest.approx(float(y_oof.std(ddof=1)), rel=1e-12)
    assert frozen["test_target_std"] == pytest.approx(float(y_test.std(ddof=1)), rel=1e-12)

    expected_test_sharpe = metrics.signal_sharpe(
        y_test, expected_weighted_test, holding_period=2, pred_std=expected_frozen_std
    )
    expected_oof_nw_t, expected_oof_nw_p = metrics.newey_west_tstat(
        y_oof, expected_weighted_oof, holding_period=2, pred_std=expected_frozen_std
    )
    expected_test_nw_t, expected_test_nw_p = metrics.newey_west_tstat(
        y_test, expected_weighted_test, holding_period=2, pred_std=expected_frozen_std
    )
    assert report["test_results"][OPTIMIZED_ENSEMBLE_NAME].metrics[EvaluationMetric.SIGNAL_SHARPE] == pytest.approx(
        expected_test_sharpe, rel=1e-12
    )
    assert report["oof_results"][OPTIMIZED_ENSEMBLE_NAME].metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(
        expected_oof_nw_t, rel=1e-12
    )
    assert report["oof_results"][OPTIMIZED_ENSEMBLE_NAME].metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(
        expected_oof_nw_p, rel=1e-12
    )
    assert report["test_results"][OPTIMIZED_ENSEMBLE_NAME].metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(
        expected_test_nw_t, rel=1e-12
    )
    assert report["test_results"][OPTIMIZED_ENSEMBLE_NAME].metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(
        expected_test_nw_p, rel=1e-12
    )

    # 기본 통계 게이트 이원 적용(OOF 양측 1.96 vs Holdout 단측 1.32) 및 감사표↔리더보드 100% 일치 확인
    oof_audit = report["oof_audit_report"]
    test_audit = report["test_audit_report"]
    assert "양측" in str(oof_audit.loc["m_c", "key_violations"]) and "1.9600" in str(
        oof_audit.loc["m_c", "key_violations"]
    )
    assert "Holdout 단측" in str(test_audit.loc["m_c", "key_violations"]) and "1.3200" in str(
        test_audit.loc["m_c", "key_violations"]
    )
    assert set(oof_audit.index[oof_audit["final_verdict"] == "QUALIFIED"]) == set(report["oof_leaderboard"].index)
    assert set(test_audit.index[test_audit["final_verdict"] == "QUALIFIED"]) == set(report["test_leaderboard"].index)

    # Overfit 진단표: Weighted/PrePruning만 PBO=0.20 수신 및 자동 DSR 연동, Uniform/단일 모델은 PBO=NaN
    diag = report["overfit_diagnostics_table"]
    assert diag is not None
    assert diag.loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"] == pytest.approx(0.20)
    assert diag.loc[PRE_PRUNING_ENSEMBLE_NAME, "pbo"] == pytest.approx(0.20)
    assert bool(diag.loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is True
    assert np.isnan(diag.loc[UNIFORM_ENSEMBLE_NAME, "pbo"])
    assert np.isnan(diag.loc["m_a", "pbo"])
    assert np.isfinite(diag.loc[OPTIMIZED_ENSEMBLE_NAME, "cv_score_std"])
    assert OPTIMIZED_ENSEMBLE_NAME in report["test_leaderboard"].index

    # dsr_overrides 미주입 시 evaluate_oof_dsr_overfit 자동 계산 연동 정합성 검증
    expected_weighted_dsr = float(
        evaluate_oof_dsr_overfit(
            y_true=y_oof.to_numpy(dtype=np.float64),
            y_pred=expected_weighted_oof.to_numpy(dtype=np.float64),
            trial_sharpes=pkg["pruning_summary"]["updated_trial_sharpes"],
            forecast_horizon=2,
        )["dsr_probability"]
    )
    assert diag.loc[OPTIMIZED_ENSEMBLE_NAME, "dsr"] == pytest.approx(expected_weighted_dsr, rel=1e-12)

    # OOF 단일 1위 벤치마크 선정 정합성 및 Ablation 1단계 일치 검증
    expected_best_single = max(
        ("m_a", "m_b", "m_c"),
        key=lambda name: (
            report["oof_results"][name].composite_score,
            report["oof_results"][name].metrics[EvaluationMetric.RANK_IC],
        ),
    )
    assert expected_best_single != "m_c"
    assert report["metadata"]["best_single_model_name"] == expected_best_single

    # Superiority 검정표 (2 기준선 x 2 손실함수 = 4행) — 방향성 우월성·유의성 불변식 검증
    sup = report["superiority_table"]
    assert len(sup) == 4
    assert set(sup["loss_metric"]) == {"squared", "absolute"}
    assert set(sup["champion_benchmark"]) == {expected_best_single, UNIFORM_ENSEMBLE_NAME}
    assert (sup["dm_statistic"] > 0.0).all()
    assert (sup["dm_p_value"] <= 0.05).all()
    assert sup["is_statistically_superior"].all()
    assert (sup["challenger_nw_tstat"] > 0.0).all()
    assert sup["challenger_alpha_significant"].all()
    assert sup["challenger_nw_tstat"].iloc[0] == pytest.approx(expected_test_nw_t, rel=1e-12)

    # Ablation 워터폴 (4단계 활성 모델 수, 1단계 단일 1위 일치 및 score_delta 정확 일치)
    wf = report["ablation_waterfall_table"]
    assert list(wf.index) == [
        "1_best_single_model",
        "2_uniform_baseline",
        "3_pre_pruning_ensemble",
        "4_post_pruning_ensemble",
    ]
    assert wf.loc["1_best_single_model", "model_name"] == expected_best_single
    assert list(wf["active_model_count"]) == [1, 3, 3, 2]
    np.testing.assert_allclose(
        wf["test_score_delta"].to_numpy(),
        np.r_[0.0, np.diff(wf["test_composite_score"].to_numpy())],
        atol=1e-12,
    )

    # 다각화 요약: N_eff, 잔차 상관행렬 및 가중 평균 대비 RMSE 절감률 독립 검산
    div = report["diversification_summary"]
    assert div["active_models"] == ("m_a", "m_b")
    assert div["effective_model_count"] == pytest.approx(expected_n_eff, rel=1e-12)
    corr_mat = div["residual_correlation_matrix"]
    assert list(corr_mat.index) == ["m_a", "m_b"]
    np.testing.assert_allclose(np.diag(corr_mat.to_numpy()), np.ones(len(corr_mat)))
    expected_corr = float(
        np.corrcoef(y_test.to_numpy() - test_df["m_a"].to_numpy(), y_test.to_numpy() - test_df["m_b"].to_numpy())[0, 1]
    )
    assert div["mean_pairwise_residual_correlation"] == pytest.approx(expected_corr, rel=1e-12)
    assert div["rmse_reduction_pct"] > 0.0


def test_evaluate_ensemble_dual_hac_gate_and_audit_leaderboard_consistency(
    ensemble_eval_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — WeightedEnsemble의 OOF·Test Newey-West t-stat을 독립 계산해
    # OOF 양측 임계치(is_holdout=False)와 Holdout 단측 임계치(is_holdout=True) 사이를 정확히 관통하는 이원 게이트 구성
    pkg = ensemble_eval_bundle["optimization_package"]
    oof_df = ensemble_eval_bundle["oof_predictions"]
    y_oof = ensemble_eval_bundle["y_oof"]
    test_df = ensemble_eval_bundle["test_predictions"]
    y_test = ensemble_eval_bundle["y_test"]

    weighted_oof = 0.60 * oof_df["m_a"] + 0.40 * oof_df["m_b"]
    weighted_test = 0.60 * test_df["m_a"] + 0.40 * test_df["m_b"]
    frozen_std = float(weighted_oof.std(ddof=1))

    nw_t_oof, _ = metrics.newey_west_tstat(y_oof, weighted_oof, holding_period=2, pred_std=frozen_std)
    nw_t_test, _ = metrics.newey_west_tstat(y_test, weighted_test, holding_period=2, pred_std=frozen_std)
    assert nw_t_oof > 1.96 and nw_t_test > 1.96

    dual_stat_gate = StatisticalGate(
        min_factor_tstat=max(nw_t_oof, nw_t_test) + 0.5,
        min_holdout_factor_tstat=min(nw_t_oof, nw_t_test) - 0.5,
    )
    strict_holdout_stat_gate = StatisticalGate(
        min_factor_tstat=max(nw_t_oof, nw_t_test) + 1.0,
        min_holdout_factor_tstat=nw_t_test + 0.5,
    )

    # 실행 (Act)
    report_dual = evaluate_ensemble(
        optimization_package=pkg,
        oof_predictions=oof_df,
        y_oof=y_oof,
        test_predictions=test_df,
        y_test=y_test,
        forecast_horizon=2,
        stat_gate=dual_stat_gate,
    )
    report_strict = evaluate_ensemble(
        optimization_package=pkg,
        oof_predictions=oof_df,
        y_oof=y_oof,
        test_predictions=test_df,
        y_test=y_test,
        forecast_horizon=2,
        stat_gate=strict_holdout_stat_gate,
    )

    # 검증 (Assert) — 1) 이원 게이트: OOF 양측 탈락, Holdout 단측 통과 및 양 파티션 감사표↔리더보드 100% 일치
    dual_oof_audit = report_dual["oof_audit_report"]
    dual_test_audit = report_dual["test_audit_report"]
    assert bool(dual_oof_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "stat_gate_pass"]) is False
    assert dual_oof_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "final_verdict"] == "DISQUALIFIED"
    assert "양측" in str(dual_oof_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "key_violations"])
    assert OPTIMIZED_ENSEMBLE_NAME not in report_dual["oof_leaderboard"].index

    assert bool(dual_test_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "stat_gate_pass"]) is True
    assert dual_test_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "final_verdict"] == "QUALIFIED"
    assert report_dual["ensemble_verdict"] == "QUALIFIED"
    assert OPTIMIZED_ENSEMBLE_NAME in report_dual["test_leaderboard"].index

    assert set(dual_oof_audit.index[dual_oof_audit["final_verdict"] == "QUALIFIED"]) == set(
        report_dual["oof_leaderboard"].index
    )
    assert set(dual_test_audit.index[dual_test_audit["final_verdict"] == "QUALIFIED"]) == set(
        report_dual["test_leaderboard"].index
    )

    # 2) Holdout 단측 임계치 상향 시 Holdout에서도 탈락하며 test_audit_report↔test_leaderboard 100% 일치 유지
    strict_test_audit = report_strict["test_audit_report"]
    assert bool(strict_test_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "stat_gate_pass"]) is False
    assert "Holdout 단측" in str(strict_test_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "key_violations"])
    assert report_strict["ensemble_verdict"] == "DISQUALIFIED"
    assert OPTIMIZED_ENSEMBLE_NAME not in report_strict["test_leaderboard"].index
    assert set(strict_test_audit.index[strict_test_audit["final_verdict"] == "QUALIFIED"]) == set(
        report_strict["test_leaderboard"].index
    )


def test_evaluate_ensemble_oof_only_and_single_active_model_diversification(
    ensemble_eval_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — Test 미제공 + metadata.forecast_horizon 상속 + 단일 활성 모델(m_a=1.0) 다각화 경계
    pkg = {
        **ensemble_eval_bundle["optimization_package"],
        "optimal_weights": {"m_a": 1.0, "m_b": 0.0, "m_c": 0.0},
    }

    # 실행 (Act)
    report = evaluate_ensemble(
        optimization_package=pkg,
        oof_predictions=ensemble_eval_bundle["oof_predictions"],
        y_oof=ensemble_eval_bundle["y_oof"],
    )

    # 검증 (Assert) — Test 관련 출력 None, OOF 파티션 기준 평가 및 단일 활성 모델 N_eff=1.0, corr=1.0
    assert report["test_results"] is None
    assert report["test_audit_report"] is None
    assert report["test_leaderboard"] is None
    assert report["overfit_diagnostics_table"] is None
    assert report["metadata"]["evaluation_partition"] == "oof"
    assert report["metadata"]["forecast_horizon"] == 2
    assert "test_composite_score" not in report["ablation_waterfall_table"].columns
    assert report["diversification_summary"]["effective_model_count"] == pytest.approx(1.0)
    assert report["diversification_summary"]["mean_pairwise_residual_correlation"] == pytest.approx(1.0)


def test_evaluate_ensemble_high_pbo_and_dsr_override_scoping(
    ensemble_eval_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — 1) 고위험 PBO=0.85(앙상블만 탈락), 2) dsr_overrides 저하,
    # 3) dsr_overrides 없이 과다 탐색 샤프 이력(updated_trial_sharpes)만으로 자동 DSR 탈락
    pkg_high_pbo = {
        **ensemble_eval_bundle["optimization_package"],
        "pbo_report": {"pbo": 0.85, "is_overfit": True},
    }
    pkg_inflated_trials = {
        **ensemble_eval_bundle["optimization_package"],
        "pruning_summary": {
            "updated_trial_sharpes": [0.0, 25.0] * 100,
        },
    }

    # 실행 (Act)
    report_pbo = evaluate_ensemble(
        optimization_package=pkg_high_pbo,
        oof_predictions=ensemble_eval_bundle["oof_predictions"],
        y_oof=ensemble_eval_bundle["y_oof"],
        test_predictions=ensemble_eval_bundle["test_predictions"],
        y_test=ensemble_eval_bundle["y_test"],
        forecast_horizon=2,
    )
    report_dsr = evaluate_ensemble(
        optimization_package=ensemble_eval_bundle["optimization_package"],
        oof_predictions=ensemble_eval_bundle["oof_predictions"],
        y_oof=ensemble_eval_bundle["y_oof"],
        test_predictions=ensemble_eval_bundle["test_predictions"],
        y_test=ensemble_eval_bundle["y_test"],
        forecast_horizon=2,
        dsr_overrides={OPTIMIZED_ENSEMBLE_NAME: 0.40},
    )
    report_auto_dsr = evaluate_ensemble(
        optimization_package=pkg_inflated_trials,
        oof_predictions=ensemble_eval_bundle["oof_predictions"],
        y_oof=ensemble_eval_bundle["y_oof"],
        test_predictions=ensemble_eval_bundle["test_predictions"],
        y_test=ensemble_eval_bundle["y_test"],
        forecast_horizon=2,
    )

    # 검증 (Assert)
    assert report_pbo["ensemble_verdict"] == "DISQUALIFIED"
    test_audit = report_pbo["test_audit_report"]
    diag = report_pbo["overfit_diagnostics_table"]
    assert bool(test_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is False
    assert bool(test_audit.loc[PRE_PRUNING_ENSEMBLE_NAME, "overfit_gate_pass"]) is False
    assert bool(test_audit.loc[UNIFORM_ENSEMBLE_NAME, "overfit_gate_pass"]) is True
    assert bool(test_audit.loc["m_a", "overfit_gate_pass"]) is True
    assert np.isnan(diag.loc[UNIFORM_ENSEMBLE_NAME, "pbo"])
    assert OPTIMIZED_ENSEMBLE_NAME not in report_pbo["test_leaderboard"].index

    assert report_dsr["ensemble_verdict"] == "DISQUALIFIED"
    assert bool(report_dsr["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is False

    # dsr_overrides 없이도 다중검정 보정 DSR < 0.80 산출 시 자동 탈락 검증
    assert report_auto_dsr["ensemble_verdict"] == "DISQUALIFIED"
    assert bool(report_auto_dsr["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is False
    assert report_auto_dsr["overfit_diagnostics_table"].loc[OPTIMIZED_ENSEMBLE_NAME, "dsr"] < 0.80


def test_evaluate_ensemble_pbo_fail_closed_corruption_and_metadata_fallback(
    ensemble_eval_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — 오염 pbo_report(비매핑, 키 누락, True/False/np.bool_ -> NaN 변환 및 음수 범위 이탈),
    # 유효 NumPy 스칼라(np.float32) 수용 및 metadata["pbo"] 폴백 4종
    base_pkg = ensemble_eval_bundle["optimization_package"]
    nan_corrupt_pbo_reports: tuple[Any, ...] = (
        "bad",
        {"is_overfit": False},
        {"pbo": True},
        {"pbo": False},
        {"pbo": np.bool_(False)},
    )

    def _eval_with_pkg(pkg_override: Dict[str, Any]) -> Dict[str, Any]:
        return evaluate_ensemble(
            optimization_package=pkg_override,
            oof_predictions=ensemble_eval_bundle["oof_predictions"],
            y_oof=ensemble_eval_bundle["y_oof"],
            test_predictions=ensemble_eval_bundle["test_predictions"],
            y_test=ensemble_eval_bundle["y_test"],
            forecast_horizon=2,
        )

    # 실행 (Act) & 검증 (Assert) — 1) 컨테이너·bool 오염은 NaN으로 Fail-Closed 변환 후 DISQUALIFIED 차단
    for corrupt_report in nan_corrupt_pbo_reports:
        pkg = {**base_pkg, "pbo_report": corrupt_report, "metadata": {"forecast_horizon": 2}}
        res = _eval_with_pkg(pkg)
        assert res["ensemble_verdict"] == "DISQUALIFIED", f"corrupt={corrupt_report!r} must fail closed"
        assert np.isnan(res["overfit_diagnostics_table"].loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"])
        assert bool(res["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is False
        assert bool(res["test_audit_report"].loc[PRE_PRUNING_ENSEMBLE_NAME, "overfit_gate_pass"]) is False
        assert OPTIMIZED_ENSEMBLE_NAME not in res["test_leaderboard"].index

    # 음수 확률 범위 이탈 Fail-Closed 차단 및 NumPy float32 정상 수용 확인
    res_negative = _eval_with_pkg(
        {**base_pkg, "pbo_report": {"pbo": -0.05}, "metadata": {"forecast_horizon": 2}}
    )
    assert res_negative["ensemble_verdict"] == "DISQUALIFIED"
    assert bool(res_negative["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is False

    res_np_f32 = _eval_with_pkg(
        {**base_pkg, "pbo_report": {"pbo": np.float32(0.25)}, "metadata": {"forecast_horizon": 2}}
    )
    assert res_np_f32["ensemble_verdict"] == "QUALIFIED"
    assert bool(res_np_f32["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is True
    assert res_np_f32["overfit_diagnostics_table"].loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"] == pytest.approx(0.25)

    # 2) pbo_report가 None / {} / {"pbo": None}일 때 metadata["pbo"] 폴백 동작 및 미제공 하위 호환
    res_meta_ok = _eval_with_pkg(
        {**base_pkg, "pbo_report": None, "metadata": {"forecast_horizon": 2, "pbo": 0.25}}
    )
    assert res_meta_ok["ensemble_verdict"] == "QUALIFIED"
    assert res_meta_ok["overfit_diagnostics_table"].loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"] == pytest.approx(0.25)

    res_meta_high = _eval_with_pkg(
        {**base_pkg, "pbo_report": {}, "metadata": {"forecast_horizon": 2, "pbo": 0.85}}
    )
    assert res_meta_high["ensemble_verdict"] == "DISQUALIFIED"
    assert bool(res_meta_high["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is False

    res_meta_corrupt = _eval_with_pkg(
        {**base_pkg, "pbo_report": {"pbo": None}, "metadata": {"forecast_horizon": 2, "pbo": "corrupt"}}
    )
    assert res_meta_corrupt["ensemble_verdict"] == "DISQUALIFIED"
    assert bool(res_meta_corrupt["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is False

    res_absent = _eval_with_pkg(
        {
            "initial_weights": base_pkg["initial_weights"],
            "pre_pruning_weights": base_pkg["pre_pruning_weights"],
            "optimal_weights": base_pkg["optimal_weights"],
            "pbo_report": None,
            "metadata": {"forecast_horizon": 2},
        }
    )
    assert res_absent["ensemble_verdict"] == "QUALIFIED"
    assert np.isnan(res_absent["overfit_diagnostics_table"].loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"])
    assert res_absent["overfit_diagnostics_table"].loc[OPTIMIZED_ENSEMBLE_NAME, "dsr"] == pytest.approx(1.0)


def test_evaluate_ensemble_temporal_leakage_and_input_fail_fast(
    ensemble_eval_bundle: Dict[str, Any],
) -> None:
    # 준비 (Arrange) — 시계열 경계 중첩(max == min), 역전(max > min), 비교 불가 인덱스 및 스키마 오류
    pkg = ensemble_eval_bundle["optimization_package"]
    oof_df = ensemble_eval_bundle["oof_predictions"]
    y_oof = ensemble_eval_bundle["y_oof"]
    test_df = ensemble_eval_bundle["test_predictions"]
    y_test = ensemble_eval_bundle["y_test"]

    overlap_index = pd.bdate_range(oof_df.index.max(), periods=len(test_df))
    overlap_test_df = test_df.set_axis(overlap_index)
    overlap_y_test = y_test.set_axis(overlap_index)

    reversed_index = pd.bdate_range("2023-01-02", periods=len(test_df))
    reversed_test_df = test_df.set_axis(reversed_index)
    reversed_y_test = y_test.set_axis(reversed_index)

    str_index = pd.Index([f"row_{i}" for i in range(len(test_df))])
    incomparable_test_df = test_df.set_axis(str_index)
    incomparable_y_test = y_test.set_axis(str_index)

    # 실행 (Act) & 검증 (Assert) — 1) 시계열 누수 3종 즉시 ValueError
    with pytest.raises(ValueError, match="Temporal leakage"):
        evaluate_ensemble(pkg, oof_df, y_oof, overlap_test_df, overlap_y_test, forecast_horizon=2)

    with pytest.raises(ValueError, match="Temporal leakage"):
        evaluate_ensemble(pkg, oof_df, y_oof, reversed_test_df, reversed_y_test, forecast_horizon=2)

    with pytest.raises(ValueError, match="mutually comparable"):
        evaluate_ensemble(pkg, oof_df, y_oof, incomparable_test_df, incomparable_y_test, forecast_horizon=2)

    # 2) Test 쌍 부분 누락, 가중치 규격 위반, 데이터 오염(NaN/컬럼·인덱스 불일치/소표본) 및 타입 오류
    with pytest.raises(ValueError, match="provided together"):
        evaluate_ensemble(pkg, oof_df, y_oof, test_predictions=test_df, y_test=None, forecast_horizon=2)

    bad_sum_pkg = {**pkg, "optimal_weights": {"m_a": 0.5, "m_b": 0.2, "m_c": 0.0}}
    with pytest.raises(ValueError, match="sum to 1.0"):
        evaluate_ensemble(bad_sum_pkg, oof_df, y_oof, forecast_horizon=2)

    missing_key_pkg = {"optimal_weights": pkg["optimal_weights"], "initial_weights": pkg["initial_weights"]}
    with pytest.raises(ValueError, match="missing required key"):
        evaluate_ensemble(missing_key_pkg, oof_df, y_oof, forecast_horizon=2)

    reserved_name_pkg = {
        "optimal_weights": {OPTIMIZED_ENSEMBLE_NAME: 0.5, "m_b": 0.5},
        "initial_weights": {OPTIMIZED_ENSEMBLE_NAME: 0.5, "m_b": 0.5},
        "pre_pruning_weights": {OPTIMIZED_ENSEMBLE_NAME: 0.5, "m_b": 0.5},
    }
    with pytest.raises(ValueError, match="reserved ensemble identifier"):
        evaluate_ensemble(reserved_name_pkg, oof_df, y_oof, forecast_horizon=2)

    nan_oof = oof_df.copy()
    nan_oof.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        evaluate_ensemble(pkg, nan_oof, y_oof, forecast_horizon=2)

    with pytest.raises(ValueError, match="must match exactly"):
        evaluate_ensemble(pkg, oof_df, y_oof.reset_index(drop=True), forecast_horizon=2)

    with pytest.raises(ValueError, match="OOF sample size"):
        evaluate_ensemble(pkg, oof_df.iloc[:4], y_oof.iloc[:4], forecast_horizon=2)

    with pytest.raises(ValueError, match="forecast_horizon"):
        evaluate_ensemble(pkg, oof_df, y_oof, forecast_horizon=0)

    with pytest.raises(ValueError, match="significance_level"):
        evaluate_ensemble(pkg, oof_df, y_oof, forecast_horizon=2, significance_level=1.5)

    with pytest.raises(ValueError, match="DSR override"):
        evaluate_ensemble(pkg, oof_df, y_oof, forecast_horizon=2, dsr_overrides={"m_a": True})  # type: ignore[dict-item]

    with pytest.raises(TypeError, match="optimization_package"):
        evaluate_ensemble(["bad"], oof_df, y_oof)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="ml_gate"):
        evaluate_ensemble(pkg, oof_df, y_oof, forecast_horizon=2, ml_gate="bad")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="oof_fold_ids"):
        evaluate_ensemble(pkg, oof_df, y_oof, forecast_horizon=2, oof_fold_ids=[0] * len(y_oof))  # type: ignore[arg-type]

    # 3) Test 데이터 오염·불일치, Fold 결측, 가중치 키·음수·단일모델 오류 및 타입 방어
    nan_test = test_df.copy()
    nan_test.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite values"):
        evaluate_ensemble(pkg, oof_df, y_oof, nan_test, y_test, forecast_horizon=2)

    with pytest.raises(ValueError, match="Test sample size"):
        evaluate_ensemble(pkg, oof_df, y_oof, test_df.iloc[:3], y_test.iloc[:3], forecast_horizon=2)

    with pytest.raises(ValueError, match="test_predictions columns"):
        evaluate_ensemble(pkg, oof_df, y_oof, test_df.rename(columns={"m_c": "m_x"}), y_test, forecast_horizon=2)

    with pytest.raises(ValueError, match="test_predictions and y_test indices"):
        evaluate_ensemble(pkg, oof_df, y_oof, test_df, y_test.reset_index(drop=True), forecast_horizon=2)

    bad_folds = ensemble_eval_bundle["oof_fold_ids"].copy()
    bad_folds.iloc[0] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        evaluate_ensemble(pkg, oof_df, y_oof, oof_fold_ids=bad_folds, forecast_horizon=2)

    neg_weight_pkg = {**pkg, "optimal_weights": {"m_a": 1.2, "m_b": -0.2, "m_c": 0.0}}
    with pytest.raises(ValueError, match="non-negative finite float"):
        evaluate_ensemble(neg_weight_pkg, oof_df, y_oof, forecast_horizon=2)

    mismatch_key_pkg = {**pkg, "initial_weights": {"m_a": 0.5, "m_b": 0.5}}
    with pytest.raises(ValueError, match="do not match 'optimal_weights'"):
        evaluate_ensemble(mismatch_key_pkg, oof_df, y_oof, forecast_horizon=2)

    one_model_pkg = {
        "optimal_weights": {"m_a": 1.0},
        "initial_weights": {"m_a": 1.0},
        "pre_pruning_weights": {"m_a": 1.0},
    }
    with pytest.raises(ValueError, match="at least"):
        evaluate_ensemble(one_model_pkg, oof_df, y_oof, forecast_horizon=2)

    with pytest.raises(TypeError, match="oof_predictions must be a pandas DataFrame"):
        evaluate_ensemble(pkg, oof_df.to_numpy(), y_oof, forecast_horizon=2)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="test_predictions must be a pandas DataFrame"):
        evaluate_ensemble(pkg, oof_df, y_oof, test_df.to_numpy(), y_test, forecast_horizon=2)  # type: ignore[arg-type]
