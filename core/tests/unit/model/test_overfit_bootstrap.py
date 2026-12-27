"""Purged Block Bootstrap 순수 OOB 3중 강건성 검증 코어 단위 테스트."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.model.evaluation import metrics
from src.model.evaluation.composite_score import get_trial_score
from src.model.evaluation.criteria import Weights
from src.model.optimization.overfit.overfit_bootstrap import (
    evaluate_bootstrap_overfit,
)


# ==============================================================================
# Deterministic Toy Helpers
# ==============================================================================
def _mean_product_scorer(y_true_oob: np.ndarray, y_pred_oob: np.ndarray) -> float:
    """Purged OOB 구간에서 y_true와 y_pred의 평균 곱을 반환하는 결정론적 커스텀 스코어러."""
    return float(np.mean(y_true_oob * y_pred_oob))


def _neg_rmse_scorer(y_true_oob: np.ndarray, y_pred_oob: np.ndarray) -> float:
    """음수 척도(-RMSE, 높을수록 우수) 커스텀 스코어러."""
    return -float(np.sqrt(np.mean((y_true_oob - y_pred_oob) ** 2)))


def _make_disjoint_oob_splits(
    n_splits: int = 5,
    chunk_size: int = 2,
    mask_key: str = "purged_oob_masks",
) -> dict:
    """각 분할이 정확히 비중첩 2행 청크를 가리키는 결정론적 Purged OOB 분할 딕셔너리를 생성한다."""
    total_len = n_splits * chunk_size
    masks = np.zeros((n_splits, total_len), dtype=bool)
    for split_idx in range(n_splits):
        start = split_idx * chunk_size
        masks[split_idx, start : start + chunk_size] = True
    return {
        mask_key: masks,
        "n_samples": total_len,
        "n_splits": n_splits,
        "metadata": {
            "n_observations": total_len,
            "n_bootstraps": n_splits,
        },
    }


def _expand_split_values(split_values: list[float], chunk_size: int = 2) -> np.ndarray:
    """분할별 목표 스칼라 값을 비중첩 청크 크기로 반복 확장한 1차원 시계열을 생성한다."""
    return np.repeat(np.asarray(split_values, dtype=np.float64), repeats=chunk_size)


# ==============================================================================
# A. 독립 손계산 오라클 · 캐싱 재사용 · 레거시 'oob_masks' 호환
# ==============================================================================
def test_bootstrap_strong_candidate_oracle_caching_and_legacy_alias() -> None:
    # 준비 (Arrange) — 5개 비중첩 Purged OOB 분할, 후보=[0.5,0.6,0.7,0.8,0.9], 기준선=[0.3,0.4,0.8,0.5,0.6]
    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    y_true = pd.Series(np.ones(10, dtype=np.float64), index=dates)
    cand_pred = pd.Series(_expand_split_values([0.50, 0.60, 0.70, 0.80, 0.90]), index=dates)
    base_pred = pd.Series(_expand_split_values([0.30, 0.40, 0.80, 0.50, 0.60]), index=dates)
    splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2, mask_key="purged_oob_masks")
    legacy_splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2, mask_key="oob_masks")

    # 실행 (Act) — 1차 호출(기준선 산출) -> 2차 호출(캐싱 재사용, baseline_predictions=None) -> 레거시 키 호출
    first = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.25,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )
    cached_baseline = first["baseline_oob_scores"].copy()
    second = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=None,
        bootstrap_splits=first["bootstrap_splits"],
        baseline_oob_scores=cached_baseline,
        forecast_horizon=2,
        ci_alpha=0.25,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
        skip_split_validation=True,
    )
    legacy = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=legacy_splits,
        forecast_horizon=2,
        ci_alpha=0.25,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert) — 손계산 오라클: mean=0.70, Q_0.25=0.60, loss_ratio=1/5=0.20, is_overfit=False
    expected_oob = np.array([0.50, 0.60, 0.70, 0.80, 0.90], dtype=np.float64)
    expected_base = np.array([0.30, 0.40, 0.80, 0.50, 0.60], dtype=np.float64)
    assert first["is_overfit"] is False
    assert first["mean_oob_score"] == pytest.approx(0.70, abs=1e-12)
    assert first["oob_ci_lower"] == pytest.approx(float(np.quantile(expected_oob, 0.25)), abs=1e-12)
    assert first["oob_loss_ratio"] == pytest.approx(0.20, abs=1e-12)
    assert first["ci_alpha"] == pytest.approx(0.25)
    assert first["n_splits"] == 5
    np.testing.assert_allclose(first["oob_scores"], expected_oob, atol=1e-12)
    np.testing.assert_allclose(first["baseline_oob_scores"], expected_base, atol=1e-12)

    # 2차 캐시 재사용 및 레거시 'oob_masks' 결과 완전 일치 + 반환 사본 격리 확인
    for res in (second, legacy):
        assert res["is_overfit"] is False
        assert res["mean_oob_score"] == pytest.approx(first["mean_oob_score"], abs=1e-12)
        assert res["oob_ci_lower"] == pytest.approx(first["oob_ci_lower"], abs=1e-12)
        assert res["oob_loss_ratio"] == pytest.approx(first["oob_loss_ratio"], abs=1e-12)
        np.testing.assert_allclose(res["oob_scores"], first["oob_scores"], atol=1e-12)
    second["baseline_oob_scores"][0] = -999.0
    np.testing.assert_allclose(cached_baseline, expected_base, atol=1e-12)


# ==============================================================================
# B. 3중 기각 게이트 독립 실패 검증 (Gate 1 / Gate 2 / Gate 3 개별 격리)
# ==============================================================================
def test_bootstrap_three_gates_each_fail_independently() -> None:
    # 준비 (Arrange)
    y_true = np.ones(10, dtype=np.float64)
    splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2)

    # Gate 1 단독 실패: 극단적 좌편향([-10, 0.2, 0.2, 0.2, 0.2]) -> mean=-1.84 <= 0.0,
    # 반면 Q_0.30=0.2 > 0.0 (Gate 2 통과) 및 loss_ratio=0.0 <= 0.45 (Gate 3 통과)
    gate1_cand = _expand_split_values([-10.0, 0.2, 0.2, 0.2, 0.2])
    gate1_base = _expand_split_values([-20.0, 0.1, 0.1, 0.1, 0.1])

    # Gate 2 단독 실패: [-0.5, -0.1, 0.8, 0.9, 1.0] -> mean=0.42 > 0.0 (Gate 1 통과),
    # Q_0.10=-0.34 <= 0.0 (Gate 2 실패), loss_ratio=0.0 (Gate 3 통과)
    gate2_cand = _expand_split_values([-0.5, -0.1, 0.8, 0.9, 1.0])
    gate2_base = _expand_split_values([-0.6, -0.2, 0.1, 0.1, 0.1])

    # Gate 3 단독 실패: 후보=0.5 균일 -> mean=0.5 > 0.0 (Gate 1 통과), Q_0.10=0.5 > 0.0 (Gate 2 통과),
    # 기준선=[0.6, 0.6, 0.6, 0.4, 0.4] -> loss_ratio=3/5=0.60 > 0.45 (Gate 3 실패)
    gate3_cand = _expand_split_values([0.5, 0.5, 0.5, 0.5, 0.5])
    gate3_base = _expand_split_values([0.6, 0.6, 0.6, 0.4, 0.4])

    # 실행 (Act)
    res_g1 = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=gate1_cand,
        baseline_predictions=gate1_base,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.30,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )
    res_g2 = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=gate2_cand,
        baseline_predictions=gate2_base,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )
    res_g3 = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=gate3_cand,
        baseline_predictions=gate3_base,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert)
    assert res_g1["mean_oob_score"] == pytest.approx(-1.84, abs=1e-12)
    assert res_g1["oob_ci_lower"] == pytest.approx(0.2, abs=1e-12)
    assert res_g1["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_g1["is_overfit"] is True

    assert res_g2["mean_oob_score"] == pytest.approx(0.42, abs=1e-12)
    assert res_g2["oob_ci_lower"] == pytest.approx(-0.34, abs=1e-12)
    assert res_g2["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_g2["is_overfit"] is True

    assert res_g3["mean_oob_score"] == pytest.approx(0.50, abs=1e-12)
    assert res_g3["oob_ci_lower"] == pytest.approx(0.50, abs=1e-12)
    assert res_g3["oob_loss_ratio"] == pytest.approx(0.60, abs=1e-12)
    assert res_g3["is_overfit"] is True


def test_bootstrap_exact_equality_and_tie_boundaries_for_all_four_gate_operators() -> None:
    # 준비 (Arrange) — _judge_overfit_risk 4개 비교 연산자(<, <=, <=, >)의 정확 경계·동점 검증
    y_true = np.ones(10, dtype=np.float64)
    splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2)

    # 1) 동점 후보 == 기준선 -> strict '<'이므로 oob_loss_ratio == 0.0, is_overfit is False
    tie_scores = _expand_split_values([0.5, 0.5, 0.5, 0.5, 0.5])

    # 2a) Gate 1 정확 경계(기본 하한 0.0): mean == 0.0 == min(0.0, 0.0), Q_0.30 = 1.0 > 0.0, loss = 0.0 -> True
    mean_zero_cand = _expand_split_values([-4.0, 1.0, 1.0, 1.0, 1.0])
    mean_zero_base = _expand_split_values([-5.0, 0.5, 0.5, 0.5, 0.5])

    # 2b) Gate 1 정확 경계(음수 하한 -0.5): mean == -0.5 == min(0.0, -0.5), Q_0.30 = 0.0 > -0.5, loss = 0.0 -> True
    mean_neg_cand = _expand_split_values([-2.5, 0.0, 0.0, 0.0, 0.0])
    mean_neg_base = _expand_split_values([-3.0, -0.1, -0.1, -0.1, -0.1])

    # 3) Gate 2 정확 경계: mean = 0.36 > 0.0, Q_0.10 == 0.0 == min_oob_ci_lower, loss = 0.0 -> True
    ci_eq_cand = _expand_split_values([0.0, 0.0, 0.5, 0.6, 0.7])
    ci_eq_base = _expand_split_values([-0.1, -0.1, 0.1, 0.1, 0.1])

    # 4) Gate 3 정확 경계: mean = 0.5 > 0.0, Q_0.10 = 0.5 > 0.0, loss_ratio = 2/5 = 0.40 == max_oob_loss_ratio -> False
    loss_eq_cand = _expand_split_values([0.5, 0.5, 0.5, 0.5, 0.5])
    loss_eq_base = _expand_split_values([0.6, 0.6, 0.4, 0.4, 0.4])

    # 실행 (Act)
    res_tie = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=tie_scores,
        baseline_predictions=tie_scores,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )
    res_mean_zero = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=mean_zero_cand,
        baseline_predictions=mean_zero_base,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.30,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )
    res_mean_neg = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=mean_neg_cand,
        baseline_predictions=mean_neg_base,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.30,
        min_oob_ci_lower=-0.50,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )
    res_ci_eq = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=ci_eq_cand,
        baseline_predictions=ci_eq_base,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        scorer=_mean_product_scorer,
    )
    res_loss_eq = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=loss_eq_cand,
        baseline_predictions=loss_eq_base,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.40,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert)
    assert res_tie["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_tie["is_overfit"] is False

    assert res_mean_zero["mean_oob_score"] == pytest.approx(0.0, abs=1e-12)
    assert res_mean_zero["oob_ci_lower"] == pytest.approx(1.0, abs=1e-12)
    assert res_mean_zero["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_mean_zero["is_overfit"] is True

    assert res_mean_neg["mean_oob_score"] == pytest.approx(-0.50, abs=1e-12)
    assert res_mean_neg["oob_ci_lower"] == pytest.approx(0.0, abs=1e-12)
    assert res_mean_neg["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_mean_neg["is_overfit"] is True

    assert res_ci_eq["mean_oob_score"] == pytest.approx(0.36, abs=1e-12)
    assert res_ci_eq["oob_ci_lower"] == pytest.approx(0.0, abs=1e-12)
    assert res_ci_eq["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_ci_eq["is_overfit"] is True

    assert res_loss_eq["mean_oob_score"] == pytest.approx(0.50, abs=1e-12)
    assert res_loss_eq["oob_ci_lower"] == pytest.approx(0.50, abs=1e-12)
    assert res_loss_eq["oob_loss_ratio"] == pytest.approx(0.40, abs=1e-12)
    assert res_loss_eq["is_overfit"] is False


# ==============================================================================
# C. 음수 척도 커스텀 스코어러 호환 & IEEE-754 비유한 점수 Fail-Closed 가드
# ==============================================================================
def test_bootstrap_negative_scale_scorer_honors_min_oob_ci_lower_floor() -> None:
    # 준비 (Arrange) — -RMSE 스코어러: 후보=[-0.25, -0.20, -0.15, -0.10, -0.10] > -0.50, 기준선=[-0.60..-0.40]
    y_true = np.zeros(10, dtype=np.float64)
    cand_pred = _expand_split_values([0.25, 0.20, 0.15, 0.10, 0.10])
    base_pred = _expand_split_values([0.60, 0.55, 0.50, 0.45, 0.40])
    splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2)

    # 실행 (Act) — 0.0 고정 하한이 아닌 min(0.0, min_oob_ci_lower)=-0.50 적용 여부 검증
    passing = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=-0.50,
        max_oob_loss_ratio=0.45,
        scorer=_neg_rmse_scorer,
    )
    failing = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=_expand_split_values([0.70, 0.65, 0.60, 0.55, 0.55]),
        baseline_predictions=_expand_split_values([0.90, 0.85, 0.80, 0.75, 0.75]),
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=-0.50,
        max_oob_loss_ratio=0.45,
        scorer=_neg_rmse_scorer,
    )

    # 검증 (Assert)
    assert passing["mean_oob_score"] == pytest.approx(-0.16, abs=1e-12)
    assert passing["oob_ci_lower"] > -0.50
    assert passing["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert passing["is_overfit"] is False
    assert failing["is_overfit"] is True


def test_bootstrap_non_finite_candidate_or_baseline_scores_force_overfit_and_nan_loss_ratio() -> None:
    # 준비 (Arrange) — IEEE-754 (x < NaN == False) 침묵 우회 차단 검증
    y_true = np.ones(10, dtype=np.float64)
    splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2)
    good_pred = _expand_split_values([1.0, 1.0, 1.0, 1.0, 1.0])
    trigger_pred = _expand_split_values([-99.0, 1.0, 1.0, 1.0, 1.0])

    def _nan_on_sentinel_scorer(yt: np.ndarray, yp: np.ndarray) -> float:
        return float("nan") if float(np.min(yp)) < -10.0 else float(np.mean(yt * yp))

    # 실행 (Act) — (1) 기준선 1개 분할 NaN, (2) 후보 1개 분할 NaN
    base_nan_res = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=good_pred,
        baseline_predictions=trigger_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        scorer=_nan_on_sentinel_scorer,
    )
    cand_nan_res = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=trigger_pred,
        baseline_predictions=good_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        scorer=_nan_on_sentinel_scorer,
    )

    # 검증 (Assert) — oob_loss_ratio는 0.0으로 침묵 우회되지 않고 반드시 NaN이며 is_overfit=True
    assert np.isnan(base_nan_res["baseline_oob_scores"][0])
    assert np.isnan(base_nan_res["oob_loss_ratio"])
    assert base_nan_res["is_overfit"] is True

    assert np.isnan(cand_nan_res["oob_scores"][0])
    assert np.isnan(cand_nan_res["oob_loss_ratio"])
    assert cand_nan_res["is_overfit"] is True


# ==============================================================================
# D. 기본 금융 스코어러 · 내부 분할 생성 · skip_split_validation
# ==============================================================================
def test_bootstrap_default_financial_scorer_and_internal_split_generation() -> None:
    # 준비 (Arrange) — 내부 generate_block_bootstrap_splits 경로(N=180, block_size=12, h=2, B=10)
    rng = np.random.default_rng(123)
    y_true = rng.normal(0.0, 0.04, size=180)
    candidate_pred = y_true + rng.normal(0.0, 0.008, size=180)
    baseline_pred = -0.3 * y_true + rng.normal(0.0, 0.05, size=180)

    # 실행 (Act)
    result = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=candidate_pred,
        baseline_predictions=baseline_pred,
        bootstrap_splits=None,
        forecast_horizon=2,
        block_size=12,
        n_bootstraps=10,
        bootstrap_method="mbb",
        random_state=42,
        metric_weights=Weights(layer_1_ml=0.30, layer_2_factor=0.70),
        target_std=0.04,
    )

    # 검증 (Assert)
    assert result["n_splits"] == 10
    assert result["bootstrap_splits"]["purged_oob_masks"].shape == (10, 180)
    assert result["oob_scores"].shape == (10,)
    assert np.all(np.isfinite(result["oob_scores"]))
    assert np.all(np.isfinite(result["baseline_oob_scores"]))
    assert result["oob_loss_ratio"] <= 0.45
    assert result["is_overfit"] is False

    # 내부 분할 생성(B=10)과 외부 캐시 기준선 길이(5) 불일치 시 ValueError
    with pytest.raises(ValueError, match="baseline_oob_scores length"):
        evaluate_bootstrap_overfit(
            y_true=y_true,
            candidate_predictions=candidate_pred,
            baseline_oob_scores=np.zeros(5),
            bootstrap_splits=None,
            forecast_horizon=2,
            block_size=12,
            n_bootstraps=10,
            random_state=42,
        )


def test_bootstrap_default_financial_scorer_matches_closed_form_weights_oracle() -> None:
    # 준비 (Arrange) — N=44, h=2, 각 분할이 40행(>= max(40, 2*2)=40, < icir window 60)을 선택하는 결정론적 분할
    # 양수 단조 증가 후보 -> mda=1.0(L1=1.5), rank_ic(h=2)=1.0(L2=0.70*1.5=1.05), icir=0.0
    # 양수 상수 기준선 -> mda=1.0(L1=1.5), rank_ic(h=2)=0.0(L2=0.0), icir=0.0
    y_true = np.linspace(0.01, 0.44, 44, dtype=np.float64)
    cand_pred = y_true.copy()
    base_pred = np.full(44, 0.10, dtype=np.float64)
    masks = np.zeros((2, 44), dtype=bool)
    masks[0, :40] = True
    masks[1, 4:] = True
    splits = {
        "purged_oob_masks": masks,
        "n_samples": 44,
        "n_splits": 2,
        "metadata": {"n_observations": 44, "n_bootstraps": 2},
    }

    # 실행 (Act) — 두 가지 상이한 metric_weights로 기본 금융 스코어러(scorer=None) 직접 검증
    res_ml_heavy = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        scorer=None,
        metric_weights=Weights(layer_1_ml=0.80, layer_2_factor=0.20),
    )
    res_factor_heavy = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        scorer=None,
        metric_weights=Weights(layer_1_ml=0.30, layer_2_factor=0.70),
    )

    # 검증 (Assert) — 손계산 닫힌형 복합 점수 일치 확인:
    # Weights(0.80, 0.20): 후보 = 0.80*1.5 + 0.20*(0.70*1.5) = 1.41, 기준선 = 0.80*1.5 = 1.20
    # Weights(0.30, 0.70): 후보 = 0.30*1.5 + 0.70*(0.70*1.5) = 1.185, 기준선 = 0.30*1.5 = 0.45
    np.testing.assert_allclose(res_ml_heavy["oob_scores"], np.full(2, 1.41), atol=1e-12)
    np.testing.assert_allclose(res_ml_heavy["baseline_oob_scores"], np.full(2, 1.20), atol=1e-12)
    assert res_ml_heavy["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_ml_heavy["is_overfit"] is False

    np.testing.assert_allclose(res_factor_heavy["oob_scores"], np.full(2, 1.185), atol=1e-12)
    np.testing.assert_allclose(res_factor_heavy["baseline_oob_scores"], np.full(2, 0.45), atol=1e-12)
    assert res_factor_heavy["oob_loss_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert res_factor_heavy["is_overfit"] is False


def test_bootstrap_default_financial_scorer_rejects_samples_below_min_oob_floor() -> None:
    # 준비 (Arrange) — scorer=None일 때 최소 OOB 요구량 = max(40, 2 * h)
    # h=2 -> N=39 (< 40) 차단, h=25 -> N=49 (< 2*25=50) 차단
    y_short_floor = np.ones(39, dtype=np.float64)
    y_short_horizon = np.ones(49, dtype=np.float64)

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError, match="Total sample size"):
        evaluate_bootstrap_overfit(
            y_true=y_short_floor,
            candidate_predictions=y_short_floor,
            baseline_predictions=y_short_floor,
            bootstrap_splits=None,
            forecast_horizon=2,
            scorer=None,
        )
    with pytest.raises(ValueError, match="Total sample size"):
        evaluate_bootstrap_overfit(
            y_true=y_short_horizon,
            candidate_predictions=y_short_horizon,
            baseline_predictions=y_short_horizon,
            bootstrap_splits=None,
            forecast_horizon=25,
            scorer=None,
        )


def test_bootstrap_skip_split_validation_bypasses_per_split_mask_check() -> None:
    # 준비 (Arrange) — OOB 표본 수가 1개(< required_min_oob_samples=2)인 마스크
    y_true = np.ones(4, dtype=np.float64)
    cand = np.full(4, 1.0)
    base = np.full(4, 0.5)
    tiny_splits = {
        "purged_oob_masks": np.array(
            [
                [True, False, False, False],
                [False, True, False, False],
            ],
            dtype=bool,
        )
    }

    # 실행 & 검증 (Act & Assert) — skip_split_validation=False는 차단, True는 순회 검증 생략 후 평가 수행
    with pytest.raises(ValueError, match="Purged OOB sample count"):
        evaluate_bootstrap_overfit(
            y_true=y_true,
            candidate_predictions=cand,
            baseline_predictions=base,
            bootstrap_splits=tiny_splits,
            forecast_horizon=2,
            scorer=_mean_product_scorer,
            skip_split_validation=False,
        )

    skipped = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand,
        baseline_predictions=base,
        bootstrap_splits=tiny_splits,
        forecast_horizon=2,
        scorer=_mean_product_scorer,
        skip_split_validation=True,
    )
    assert skipped["is_overfit"] is False
    assert skipped["mean_oob_score"] == pytest.approx(1.0, abs=1e-12)


# ==============================================================================
# E. 시계열 이어붙이기 차단 (원시 인덱스 위상 보존 Rank IC · 연속 세그먼트 ICIR)
# ==============================================================================
def test_bootstrap_timestamp_aware_rank_ic_preserves_original_phase_across_gap() -> None:
    # 준비 (Arrange) — N=50, h=2, 1행(홀수) 결손 갭(index 20)을 사이에 둔 20+20=40행 Purged OOB
    # 이어붙이기(stitching) 시 후반 청크(21..40)의 짝·홀 위상이 뒤바뀌어 Rank IC가 음수로 붕괴되나,
    # 원시 인덱스 위상 보존(orig_indices % 2)에서는 양 위상 모두 완벽한 단조 증가(+1.0)로 복원됨
    y_true = np.empty(50, dtype=np.float64)
    cand_pred = np.empty(50, dtype=np.float64)
    even_steps = np.arange(1, 26, dtype=np.float64) * 0.01
    odd_steps = np.arange(1, 26, dtype=np.float64) * 0.01
    # 원시 짝수 위상: y_true 저구간(0.01..0.25), cand_pred 고구간(1.01..1.25) 동조 상승 -> phase0 IC = +1.0
    y_true[0::2] = even_steps
    cand_pred[0::2] = 1.0 + even_steps
    # 원시 홀수 위상: y_true 고구간(1.01..1.25), cand_pred 저구간(0.01..0.25) 동조 상승 -> phase1 IC = +1.0
    y_true[1::2] = 1.0 + odd_steps
    cand_pred[1::2] = odd_steps
    base_pred = np.full(50, 0.50, dtype=np.float64)

    mask = np.zeros(50, dtype=bool)
    mask[0:20] = True
    mask[21:41] = True  # index 20(1행 홀수 갭) 제외 -> 총 OOB 40행(< 60이므로 icir=0.0 격리)
    splits = {
        "purged_oob_masks": mask[np.newaxis, :],
        "n_samples": 50,
        "n_splits": 1,
        "metadata": {"n_observations": 50, "n_bootstraps": 1},
    }
    weights = Weights(layer_1_ml=0.30, layer_2_factor=0.70)

    # 사전 검증: 단순 이어붙이기 Rank IC는 위상 혼선으로 음수(-0.5038)로 붕괴함을 확인
    stitched_rank_ic = metrics.rank_ic(y_true[mask], cand_pred[mask], holding_period=2)
    assert stitched_rank_ic < -0.50
    stitched_score = get_trial_score(
        {"mda": 1.0, "rank_ic": stitched_rank_ic, "icir": 0.0},
        weights=weights,
    )

    # 실행 (Act)
    result = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        scorer=None,
        metric_weights=weights,
    )

    # 검증 (Assert) — 원시 위상 보존 Rank IC(+1.0) 기준 손계산 get_trial_score 오라클과 정확 일치
    expected_cand_score = get_trial_score(
        {"mda": 1.0, "rank_ic": 1.0, "icir": 0.0},
        weights=weights,
    )
    expected_base_score = get_trial_score(
        {"mda": 1.0, "rank_ic": 0.0, "icir": 0.0},
        weights=weights,
    )
    assert result["oob_scores"][0] == pytest.approx(expected_cand_score, abs=1e-12)
    assert result["oob_scores"][0] > stitched_score + 1.0
    assert result["baseline_oob_scores"][0] == pytest.approx(expected_base_score, abs=1e-12)
    assert result["is_overfit"] is False


def test_bootstrap_segmented_short_oob_blocks_cross_gap_fake_icir() -> None:
    # 준비 (Arrange) — N=101, 길이 50짜리 2개 연속 세그먼트([0:50], [51:101])가 최소 1행 갭(index 50, diff==2)으로 분리된 100행 OOB
    # 단순 이어붙이기(100행) 및 diff > 2 변이 시 갭을 가로지르는 롤링 창 2개가 양수 ICIR을 허위 생성하나,
    # 세그먼트 보존 방식(diff > 1)에서는 두 세그먼트 모두 len=50 < 60이므로 icir=0.0으로 정확히 방어됨
    y_true = np.linspace(0.01, 1.01, 101, dtype=np.float64)
    cand_pred = y_true.copy()
    cand_pred[:24] = y_true[23::-1]  # 전반 일부 역전으로 이어붙이기 창 간 IC 분산(>0) 유도
    base_pred = np.full(101, 0.50, dtype=np.float64)

    mask = np.zeros(101, dtype=bool)
    mask[0:50] = True
    mask[51:101] = True  # index 50(최소 1행 갭, np.diff == 2) 제외
    splits = {
        "purged_oob_masks": mask[np.newaxis, :],
        "n_samples": 101,
        "n_splits": 1,
        "metadata": {"n_observations": 101, "n_bootstraps": 1},
    }
    weights = Weights(layer_1_ml=0.30, layer_2_factor=0.70)

    # 사전 검증: 최소 1행 갭(diff==2) 및 이어붙이기 방식의 가짜 양수 ICIR 발생을 확인
    oob_indices = np.flatnonzero(mask)
    assert int(np.max(np.diff(oob_indices))) == 2
    phase_ics = [
        float(
            stats.spearmanr(
                y_true[oob_indices[oob_indices % 2 == phase]],
                cand_pred[oob_indices[oob_indices % 2 == phase]],
            ).statistic
        )
        for phase in range(2)
    ]
    expected_rank_ic = float(np.mean(phase_ics))
    stitched_icir = metrics.icir(
        y_true[mask], cand_pred[mask], window_size=60, holding_period=2
    )
    assert stitched_icir > 0.50
    stitched_score = get_trial_score(
        {"mda": 1.0, "rank_ic": expected_rank_ic, "icir": stitched_icir},
        weights=weights,
    )
    expected_zero_icir_score = get_trial_score(
        {"mda": 1.0, "rank_ic": expected_rank_ic, "icir": 0.0},
        weights=weights,
    )
    assert stitched_score > expected_zero_icir_score + 0.05

    # 실행 (Act)
    result = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        scorer=None,
        metric_weights=weights,
    )

    # 검증 (Assert) — 모든 연속 세그먼트가 60 미만이면 icir=0.0 기준 손계산 오라클과 정확 일치
    assert result["oob_scores"][0] == pytest.approx(expected_zero_icir_score, abs=1e-12)
    assert result["oob_scores"][0] < stitched_score


def test_bootstrap_contiguous_segments_icir_oracle_and_zero_std_guard() -> None:
    # 준비 (Arrange) — N=160, h=2에서 연속 세그먼트(len >= 60) 롤링 ICIR의 4개 분기를 독립 오라클로 검증:
    # Split 0: 90행 연속([0:90], 창 2개 [0:60]·[30:90], 비클리핑 0 < ICIR < 1.5) + 20행 단기 세그먼트([140:160], 스킵)
    # Split 1: 60행 연속 2개([30:90], [100:160])가 모두 IC=+1.0 동률 -> ic_std==0 영분산 가드 -> icir=0.0
    # Split 2: 60행 연속 1개([30:90]) + 40행 단기 세그먼트([100:140]) -> 유효 창 1개(<2) -> icir=0.0
    # Split 3: 정확히 len==60 비원점 연속 세그먼트 2개([10:70], [80:140])의 상이한 IC로 비클리핑 비영 ICIR 산출
    #          (segment_len < 60 경계, segment_start 비원점 슬라이싱, gap_positions + 1 분할 정확성 동시 검증)
    y_true = np.linspace(0.01, 1.60, 160, dtype=np.float64)
    cand_pred = y_true.copy()
    cand_pred[:30] = 2.0 - y_true[:30]  # 전 구간 양수 유지(mda=1.0), 첫 30행 고값 역전으로 창 0·1 IC 분리
    base_pred = np.full(160, 0.50, dtype=np.float64)

    masks = np.zeros((4, 160), dtype=bool)
    masks[0, 0:90] = True
    masks[0, 140:160] = True
    masks[1, 30:90] = True
    masks[1, 100:160] = True
    masks[2, 30:90] = True
    masks[2, 100:140] = True
    masks[3, 10:70] = True
    masks[3, 80:140] = True

    splits = {
        "purged_oob_masks": masks,
        "n_samples": 160,
        "n_splits": 4,
        "metadata": {"n_observations": 160, "n_bootstraps": 4},
    }
    weights = Weights(layer_1_ml=0.30, layer_2_factor=0.70)

    def _phase_mean_spearman(indices: np.ndarray) -> float:
        return float(
            np.mean(
                [
                    stats.spearmanr(
                        y_true[indices[indices % 2 == phase]],
                        cand_pred[indices[indices % 2 == phase]],
                    ).statistic
                    for phase in range(2)
                ]
            )
        )

    # 독립 손계산 오라클: Split 0 롤링 창 2개([0:60], [30:90]) 기반 ICIR
    w1_ic = _phase_mean_spearman(np.arange(0, 60))
    w2_ic = _phase_mean_spearman(np.arange(30, 90))
    expected_icir_0 = float(
        np.mean([w1_ic, w2_ic]) / np.std([w1_ic, w2_ic], ddof=1)
    )
    assert 0.0 < expected_icir_0 < 1.50  # norm_icir 클리핑 상한(1.50) 미만 비클리핑 구간 확인

    rank_ic_0 = _phase_mean_spearman(np.flatnonzero(masks[0]))
    expected_score_0 = get_trial_score(
        {"mda": 1.0, "rank_ic": rank_ic_0, "icir": expected_icir_0},
        weights=weights,
    )
    expected_score_0_no_icir = get_trial_score(
        {"mda": 1.0, "rank_ic": rank_ic_0, "icir": 0.0},
        weights=weights,
    )
    expected_score_1_and_2 = get_trial_score(
        {"mda": 1.0, "rank_ic": 1.0, "icir": 0.0},
        weights=weights,
    )

    # 독립 손계산 오라클: Split 3 비원점 정확 len==60 세그먼트 2개([10:70], [80:140]) 기반 비클리핑 ICIR
    seg_a_ic = _phase_mean_spearman(np.arange(10, 70))
    seg_b_ic = _phase_mean_spearman(np.arange(80, 140))
    expected_icir_3 = float(
        np.mean([seg_a_ic, seg_b_ic]) / np.std([seg_a_ic, seg_b_ic], ddof=1)
    )
    assert 0.0 < expected_icir_3 < 1.50
    rank_ic_3 = _phase_mean_spearman(np.flatnonzero(masks[3]))
    expected_score_3 = get_trial_score(
        {"mda": 1.0, "rank_ic": rank_ic_3, "icir": expected_icir_3},
        weights=weights,
    )
    expected_score_3_no_icir = get_trial_score(
        {"mda": 1.0, "rank_ic": rank_ic_3, "icir": 0.0},
        weights=weights,
    )

    # 실행 (Act)
    result = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=cand_pred,
        baseline_predictions=base_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        scorer=None,
        metric_weights=weights,
    )

    # 검증 (Assert)
    assert result["oob_scores"][0] == pytest.approx(expected_score_0, abs=1e-12)
    assert result["oob_scores"][0] > expected_score_0_no_icir
    assert result["oob_scores"][1] == pytest.approx(expected_score_1_and_2, abs=1e-12)
    assert result["oob_scores"][2] == pytest.approx(expected_score_1_and_2, abs=1e-12)
    assert result["oob_scores"][3] == pytest.approx(expected_score_3, abs=1e-12)
    assert result["oob_scores"][3] > expected_score_3_no_icir
    assert result["is_overfit"] is False


def test_bootstrap_rank_ic_handles_sparse_phase_and_sub_minimum_oob_boundaries() -> None:
    # 준비 (Arrange) — (1) 특정 위상(phase 4)의 관측치만 2개(< MIN_RANK_IC_SAMPLES=3)인 경우 해당 위상 안전 제외,
    # (2) 전체 OOB 관측치 자체가 2개(< 3, skip_split_validation=True)인 경우 rank_ic=0.0 안전 반환 검증
    weights = Weights(layer_1_ml=0.30, layer_2_factor=0.70)
    y_sparse = np.zeros(50, dtype=np.float64)
    cand_sparse = np.zeros(50, dtype=np.float64)
    base_rank_seq = np.arange(1, 11, dtype=np.float64) * 0.01

    # h=5, 4개 유효 위상(각 10개): phase0=+1, phase1=-1, phase2=+25/33, phase3=-17/33 -> 평균 +2/33(비클리핑)
    y_sparse[0::5] = base_rank_seq
    cand_sparse[0::5] = base_rank_seq
    y_sparse[1::5] = base_rank_seq
    cand_sparse[1::5] = base_rank_seq[::-1]
    y_sparse[2::5] = base_rank_seq
    cand_sparse[2::5] = np.array([1, 2, 3, 4, 5, 10, 9, 8, 7, 6], dtype=np.float64) * 0.01
    y_sparse[3::5] = base_rank_seq
    cand_sparse[3::5] = np.array([6, 7, 8, 9, 10, 1, 2, 3, 4, 5], dtype=np.float64) * 0.01
    # phase 4는 단 2개(index 4, 9)만 OOB에 포함시키고 강한 역상관(-1.0)을 배치 -> 제외되지 않으면 평균 부호가 음수로 뒤집힘
    y_sparse[4::5] = base_rank_seq
    cand_sparse[4::5] = base_rank_seq[::-1]

    sparse_mask = np.zeros(50, dtype=bool)
    sparse_mask[0::5] = True
    sparse_mask[1::5] = True
    sparse_mask[2::5] = True
    sparse_mask[3::5] = True
    sparse_mask[[4, 9]] = True  # 총 OOB = 42행(>= 40), phase 4만 len=2 < 3
    sparse_splits = {
        "purged_oob_masks": sparse_mask[np.newaxis, :],
        "n_samples": 50,
        "n_splits": 1,
        "metadata": {"n_observations": 50, "n_bootstraps": 1},
    }

    # 전체 OOB 표본 자체가 2개(< 3)인 극소 경계 분할
    y_tiny = np.linspace(0.01, 0.40, 40, dtype=np.float64)
    tiny_mask = np.zeros((1, 40), dtype=bool)
    tiny_mask[0, [0, 2]] = True
    tiny_splits = {"purged_oob_masks": tiny_mask}

    # 실행 (Act)
    res_sparse = evaluate_bootstrap_overfit(
        y_true=y_sparse,
        candidate_predictions=cand_sparse,
        baseline_predictions=np.full(50, 0.50, dtype=np.float64),
        bootstrap_splits=sparse_splits,
        forecast_horizon=5,
        scorer=None,
        metric_weights=weights,
    )
    res_tiny = evaluate_bootstrap_overfit(
        y_true=y_tiny,
        candidate_predictions=y_tiny.copy(),
        baseline_predictions=np.full(40, 0.10, dtype=np.float64),
        bootstrap_splits=tiny_splits,
        forecast_horizon=2,
        scorer=None,
        metric_weights=weights,
        skip_split_validation=True,
    )

    # 검증 (Assert) — phase 4 제외 시 평균 Rank IC == +2/33, 전체 OOB < 3 시 Rank IC == 0.0 안전 산출
    expected_sparse_score = get_trial_score(
        {"mda": 1.0, "rank_ic": 2.0 / 33.0, "icir": 0.0},
        weights=weights,
    )
    expected_tiny_score = get_trial_score(
        {"mda": 1.0, "rank_ic": 0.0, "icir": 0.0},
        weights=weights,
    )
    assert res_sparse["oob_scores"][0] == pytest.approx(expected_sparse_score, abs=1e-12)
    assert res_sparse["is_overfit"] is False
    assert np.isfinite(res_tiny["oob_scores"][0])
    assert res_tiny["oob_scores"][0] == pytest.approx(expected_tiny_score, abs=1e-12)


# ==============================================================================
# F. Fail-Fast 입력 검증 (동등 분할 대표 케이스)
# ==============================================================================
@pytest.mark.parametrize(
    "kwargs",
    [
        {"forecast_horizon": 0},
        {"random_state": True},
        {"skip_split_validation": "yes"},
        {"ci_alpha": 0.0},
        {"min_oob_ci_lower": float("inf")},
        {"max_oob_loss_ratio": 1.05},
        {"target_std": 0.0},
        {"scorer": "invalid"},
    ],
)
def test_bootstrap_rejects_invalid_hyperparameters(kwargs: dict) -> None:
    # 준비 (Arrange)
    y_true = np.ones(10, dtype=np.float64)
    splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2)
    base_kwargs = {
        "baseline_predictions": np.ones(10, dtype=np.float64),
        "bootstrap_splits": splits,
        "forecast_horizon": 2,
        "scorer": _mean_product_scorer,
    }
    base_kwargs.update(kwargs)

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError):
        evaluate_bootstrap_overfit(
            y_true=y_true,
            candidate_predictions=np.ones(10, dtype=np.float64),
            **base_kwargs,
        )


def test_bootstrap_rejects_missing_baseline_and_series_index_mismatches() -> None:
    # 준비 (Arrange)
    idx_a = pd.RangeIndex(0, 10)
    idx_b = pd.RangeIndex(1, 11)
    y_s = pd.Series(np.ones(10), index=idx_a)
    c_s = pd.Series(np.ones(10), index=idx_a)
    b_s_bad = pd.Series(np.ones(10), index=idx_b)
    splits = _make_disjoint_oob_splits(n_splits=5, chunk_size=2)

    # 실행 & 검증 (Act & Assert) — 기준선 정보 전면 누락 및 3종 Series 인덱스 불일치 차단
    with pytest.raises(ValueError, match="baseline_predictions or cached baseline_oob_scores"):
        evaluate_bootstrap_overfit(
            y_true=y_s,
            candidate_predictions=c_s,
            baseline_predictions=None,
            baseline_oob_scores=None,
            bootstrap_splits=splits,
            forecast_horizon=2,
            scorer=_mean_product_scorer,
        )
    with pytest.raises(ValueError, match="y_true and candidate_predictions Series indices"):
        evaluate_bootstrap_overfit(
            y_true=y_s,
            candidate_predictions=b_s_bad,
            baseline_predictions=c_s,
            bootstrap_splits=splits,
            forecast_horizon=2,
            scorer=_mean_product_scorer,
        )
    with pytest.raises(ValueError, match="y_true and baseline_predictions Series indices"):
        evaluate_bootstrap_overfit(
            y_true=y_s,
            candidate_predictions=c_s,
            baseline_predictions=b_s_bad,
            bootstrap_splits=splits,
            forecast_horizon=2,
            scorer=_mean_product_scorer,
        )
    with pytest.raises(ValueError, match="candidate_predictions and baseline_predictions Series indices"):
        evaluate_bootstrap_overfit(
            y_true=np.ones(10),
            candidate_predictions=c_s,
            baseline_predictions=b_s_bad,
            bootstrap_splits=splits,
            forecast_horizon=2,
            scorer=_mean_product_scorer,
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"y_true": None}, "must not be None"),
        ({"y_true": np.array(["x"] * 10)}, "must be numeric"),
        ({"candidate_predictions": np.ones((10, 1))}, "1D sequences"),
        ({"candidate_predictions": np.ones(8)}, "must match y_true length"),
        ({"y_true": np.array([np.nan] + [1.0] * 9)}, "finite values"),
        ({"y_true": np.ones(1), "candidate_predictions": np.ones(1), "baseline_predictions": np.ones(1)}, "Total sample size"),
        ({"baseline_predictions": np.array(["x"] * 10)}, "baseline_predictions must be numeric"),
        ({"baseline_predictions": np.ones(8)}, "finite 1D sequence matching y_true length"),
        ({"baseline_predictions": None, "baseline_oob_scores": "12345"}, "not str or bytes"),
        ({"baseline_predictions": None, "baseline_oob_scores": ["bad"]}, "convertible to float64"),
        ({"baseline_predictions": None, "baseline_oob_scores": np.array([1.0, np.nan])}, "non-empty 1D sequence"),
        ({"baseline_predictions": None, "baseline_oob_scores": np.ones(3)}, "must match bootstrap split count"),
    ],
)
def test_bootstrap_rejects_invalid_series_and_cached_scores(overrides: dict, match: str) -> None:
    # 준비 (Arrange)
    params = {
        "y_true": np.ones(10, dtype=np.float64),
        "candidate_predictions": np.ones(10, dtype=np.float64),
        "baseline_predictions": np.ones(10, dtype=np.float64),
        "bootstrap_splits": _make_disjoint_oob_splits(n_splits=5, chunk_size=2),
        "forecast_horizon": 2,
        "scorer": _mean_product_scorer,
    }
    params.update(overrides)

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError, match=match):
        evaluate_bootstrap_overfit(**params)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("bad_splits", "match"),
    [
        (["not_a_mapping"], "must be a Mapping"),
        ({"in_bag_indices": np.zeros((2, 10))}, "purged_oob_masks"),
        ({"purged_oob_masks": "bad"}, "valid split mask collection"),
        ({"purged_oob_masks": 123}, "support len"),
        ({"purged_oob_masks": []}, "at least one split"),
        ({"purged_oob_masks": np.ones((2, 10), dtype=bool), "n_samples": 9}, "n_samples"),
        ({"purged_oob_masks": np.ones((2, 10), dtype=bool), "n_splits": 3}, "n_splits"),
        (
            {"purged_oob_masks": np.ones((2, 10), dtype=bool), "metadata": {"n_observations": 9}},
            "n_observations",
        ),
        (
            {"purged_oob_masks": np.ones((2, 10), dtype=bool), "metadata": {"n_bootstraps": 3}},
            "n_bootstraps",
        ),
        ({"purged_oob_masks": np.ones((2, 10), dtype=int)}, "1D boolean mask"),
    ],
)
def test_bootstrap_rejects_malformed_bootstrap_splits(bad_splits: object, match: str) -> None:
    # 준비 (Arrange)
    y_true = np.ones(10, dtype=np.float64)

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError, match=match):
        evaluate_bootstrap_overfit(
            y_true=y_true,
            candidate_predictions=y_true,
            baseline_predictions=y_true,
            bootstrap_splits=bad_splits,  # type: ignore[arg-type]
            forecast_horizon=2,
            scorer=_mean_product_scorer,
        )
