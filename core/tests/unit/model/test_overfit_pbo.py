"""CSCV 기반 Probability of Backtest Overfitting(PBO) 순수 코어 단위 테스트."""

import math

import numpy as np
import pandas as pd
import pytest

from src.model.evaluation import metrics
from src.model.evaluation.criteria import Weights
from src.model.optimization.overfit.overfit_pbo import (
    DEFAULT_N_SUBBLOCKS,
    evaluate_cscv_pbo_overfit,
)


# ==============================================================================
# Deterministic Toy Helpers
# ==============================================================================
def _mean_product_scorer(y_true_block: np.ndarray, y_pred_block: np.ndarray) -> float:
    """각 블록에서 y_true와 y_pred의 평균 곱을 반환하는 결정론적 커스텀 스코어러."""
    return float(np.mean(y_true_block * y_pred_block))


def _expand_block_scores(block_scores: list[list[float]], block_size: int = 2) -> np.ndarray:
    """(S, K) 블록 점수 행렬을 블록당 block_size행씩 반복 확장해 (S * block_size, K) 예측 행렬을 생성한다."""
    return np.repeat(np.asarray(block_scores, dtype=np.float64), repeats=block_size, axis=0)


# ==============================================================================
# A. 독립 손계산 오라클 (Dominance / Adversarial / Warning-Only)
# ==============================================================================
def test_pbo_dominant_trial_oracle_and_series_dataframe_immutability() -> None:
    # 준비 (Arrange) — S=4, K=3, Trial 0이 모든 4개 블록에서 엄격 1위 (C(4,2)=6 조합 전승)
    dates = pd.date_range("2025-01-01", periods=8, freq="B")
    y_true = pd.Series(np.ones(8, dtype=np.float64), index=dates, name="target")
    block_scores = [
        [3.0, 2.0, 1.0],
        [3.0, 2.0, 1.0],
        [3.0, 2.0, 1.0],
        [3.0, 2.0, 1.0],
    ]
    trial_df = pd.DataFrame(
        _expand_block_scores(block_scores, block_size=2),
        index=dates,
        columns=["t0", "t1", "t2"],
    )
    y_snapshot = y_true.copy(deep=True)
    df_snapshot = trial_df.copy(deep=True)

    # 실행 (Act)
    result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_df,
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert) — w_c = 3 / (3 + 1) = 0.75, logit_c = ln(3), PBO = 0.0
    expected_w = 3.0 / 4.0
    expected_logit = math.log(3.0)
    assert result["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert result["is_overfit"] is False
    assert result["is_warning"] is False
    assert result["n_subblocks"] == 4
    assert result["n_combinations"] == 6
    assert result["n_trials"] == 3
    assert result["median_logit"] == pytest.approx(expected_logit, abs=1e-12)
    assert result["logits"].dtype == np.float64
    assert result["oos_relative_ranks"].dtype == np.float64
    np.testing.assert_allclose(result["oos_relative_ranks"], np.full(6, expected_w), atol=1e-12)
    np.testing.assert_allclose(result["logits"], np.full(6, expected_logit), atol=1e-12)
    pd.testing.assert_series_equal(y_true, y_snapshot)
    pd.testing.assert_frame_equal(trial_df, df_snapshot)


def test_pbo_adversarial_flipped_regime_oracle_yields_exact_one() -> None:
    # 준비 (Arrange) — S=4, K=2, 블록별 차이 d=[+3, +1, -1.5, -2.5] (합=0, 모든 2-블록 합 != 0)
    # 모든 C(4,2)=6 분할에서 IS 승자와 OOS 승자가 정반대 -> w_c = 1/3, logit_c = -ln(2), PBO = 1.0
    y_true = np.ones(8, dtype=np.float64)
    block_scores = [
        [3.0, 0.0],
        [1.0, 0.0],
        [-1.5, 0.0],
        [-2.5, 0.0],
    ]
    trial_preds = _expand_block_scores(block_scores, block_size=2)

    # 실행 (Act)
    result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert)
    expected_w = 1.0 / 3.0
    expected_logit = -math.log(2.0)
    assert result["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert result["is_overfit"] is True
    assert result["is_warning"] is True
    assert result["n_combinations"] == 6
    assert result["median_logit"] == pytest.approx(expected_logit, abs=1e-12)
    np.testing.assert_allclose(result["oos_relative_ranks"], np.full(6, expected_w), atol=1e-12)
    np.testing.assert_allclose(result["logits"], np.full(6, expected_logit), atol=1e-12)


def test_pbo_warning_only_band_sets_warning_without_overfit() -> None:
    # 준비 (Arrange) — S=4, K=2, 블록 차이 d=[+10, +5, +1, -3] (합=+13)
    # {0,1}(+15 vs -2) 및 {2,3}(-2 vs +15)만 부호 역전 -> 정확히 2/6 = 1/3만 logit <= 0
    y_true = np.ones(8, dtype=np.float64)
    block_scores = [
        [10.0, 0.0],
        [5.0, 0.0],
        [1.0, 0.0],
        [-3.0, 0.0],
    ]
    trial_preds = _expand_block_scores(block_scores, block_size=2)

    # 실행 (Act) — warning_pbo=0.30 < pbo(1/3) <= max_pbo=0.50 구간 및 정확 경계(max_pbo=1/3, warning_pbo=1/3)
    warning_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        warning_pbo=0.30,
        max_pbo=0.50,
        scorer=_mean_product_scorer,
    )
    max_boundary_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        warning_pbo=0.20,
        max_pbo=1.0 / 3.0,
        scorer=_mean_product_scorer,
    )
    warning_boundary_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        warning_pbo=1.0 / 3.0,
        max_pbo=0.50,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert)
    assert warning_result["pbo"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert warning_result["is_warning"] is True
    assert warning_result["is_overfit"] is False
    assert warning_result["warning_pbo"] == pytest.approx(0.30)
    assert warning_result["max_pbo"] == pytest.approx(0.50)
    # 엄격 부등호(pbo > max_pbo, pbo > warning_pbo) 정확 경계 계약 확인
    assert max_boundary_result["is_overfit"] is False
    assert max_boundary_result["is_warning"] is True
    assert warning_boundary_result["is_warning"] is False
    assert warning_boundary_result["is_overfit"] is False


def test_pbo_non_uniform_logits_median_oracle_distinguishes_mean_extrema_and_endpoints() -> None:
    # 준비 (Arrange) — S=4, K=3, 6개 조합 로짓이 [+ln(3), -ln(3), 0.0, 0.0, 0.0, +ln(3)]이 되는 블록 점수
    # min=-ln(3) < median=0.0 < max=+ln(3), mean=+ln(3)/6 != 0.0, logits[0]=logits[-1]=+ln(3) != 0.0
    y_true = np.ones(8, dtype=np.float64)
    block_scores = [
        [10.0, 4.0, 6.5],
        [1.0, 2.0, 6.0],
        [4.5, 3.0, 6.0],
        [5.0, 8.0, 6.0],
    ]
    trial_preds = _expand_block_scores(block_scores, block_size=2)

    # 실행 (Act)
    result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert)
    ln3 = math.log(3.0)
    expected_logits = np.array([ln3, -ln3, 0.0, 0.0, 0.0, ln3], dtype=np.float64)
    np.testing.assert_allclose(result["logits"], expected_logits, atol=1e-12)
    assert result["median_logit"] == pytest.approx(0.0, abs=1e-12)
    assert result["pbo"] == pytest.approx(4.0 / 6.0, abs=1e-12)
    assert result["is_overfit"] is True
    assert result["logits"][0] == pytest.approx(ln3, abs=1e-12)
    assert float(np.mean(result["logits"])) == pytest.approx(ln3 / 6.0, abs=1e-12)


# ==============================================================================
# B. 수학적 불변식 (동점 열 순열 불변성 · 적응형 서브블록 축소 · 비유한 방어)
# ==============================================================================
def test_pbo_column_permutation_invariance_with_is_and_oos_ties() -> None:
    # 준비 (Arrange) — 블록 0·1에서 Trial 0·1이 np.isclose(1e-12) 범위 내 IS 동점이고,
    # 블록 2·3(OOS)에서는 [5.0, 0.0, 0.0]으로 Trial 1·2가 정확 OOS 동점을 이루는 케이스
    # -> rankdata(method="average") 기준 OOS 순위 [3.0, 1.5, 1.5] -> {0,1} 평균 순위 2.25 -> w_0 = 2.25/4 = 0.5625
    # -> "ordinal"/"min"/"max" 변이 및 np.argmax 열 순서 편향을 동시에 차단함
    y_true = np.ones(8, dtype=np.float64)
    block_scores = [
        [1.0, 1.0, 0.0],
        [1.0, 1.0 + 1e-13, 0.0],
        [5.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
    ]
    base_preds = _expand_block_scores(block_scores, block_size=2)

    # 실행 (Act)
    base_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=base_preds,
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )
    swapped_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=base_preds[:, [1, 0, 2]],
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )
    reversed_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=base_preds[:, [2, 1, 0]],
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert) — 1번 조합({0,1})에서 average-rank 오라클 w_0 = 9/16 = 0.5625, logit_0 = ln(9/7)
    assert base_result["oos_relative_ranks"][0] == pytest.approx(0.5625, abs=1e-12)
    assert base_result["logits"][0] == pytest.approx(math.log(9.0 / 7.0), abs=1e-12)
    for permuted in (swapped_result, reversed_result):
        assert permuted["pbo"] == pytest.approx(base_result["pbo"], abs=1e-12)
        np.testing.assert_allclose(permuted["logits"], base_result["logits"], atol=1e-12)
        np.testing.assert_allclose(
            permuted["oos_relative_ranks"],
            base_result["oos_relative_ranks"],
            atol=1e-12,
        )


def test_pbo_adaptive_even_subblock_downscaling_and_minimum_sample_guard() -> None:
    # 준비 (Arrange) — 커스텀 스코어러(min_block_size=2): N=10, 요청 S=8 -> floor(10/2)=5 -> 짝수 4로 축소
    y_custom = np.ones(10, dtype=np.float64)
    preds_custom = np.column_stack([np.full(10, 2.0), np.full(10, 1.0)])

    # 기본 스코어러(min_block_size=3*h=6 for h=2): N=28, 요청 S=8 -> floor(28/6)=4로 축소
    rng = np.random.default_rng(7)
    y_fin = rng.normal(0.0, 0.05, size=28)
    preds_fin = np.column_stack([y_fin + 1e-4, -y_fin])

    # 실행 (Act)
    custom_result = evaluate_cscv_pbo_overfit(
        y_true=y_custom,
        trial_predictions=preds_custom,
        n_subblocks=8,
        scorer=_mean_product_scorer,
    )
    fin_result = evaluate_cscv_pbo_overfit(
        y_true=y_fin,
        trial_predictions=preds_fin,
        n_subblocks=8,
        forecast_horizon=2,
    )

    # 검증 (Assert)
    assert custom_result["n_subblocks"] == 4
    assert custom_result["n_combinations"] == 6
    assert fin_result["n_subblocks"] == 4
    assert fin_result["n_combinations"] == 6

    # 최소 표본 수 미달(커스텀: N=7 < 4*2=8, 기본 h=2: N=23 < 4*6=24) 시 ValueError
    with pytest.raises(ValueError, match="Sample size"):
        evaluate_cscv_pbo_overfit(
            y_true=y_custom[:7],
            trial_predictions=preds_custom[:7],
            n_subblocks=4,
            scorer=_mean_product_scorer,
        )
    with pytest.raises(ValueError, match="Sample size"):
        evaluate_cscv_pbo_overfit(
            y_true=y_fin[:23],
            trial_predictions=preds_fin[:23],
            n_subblocks=4,
            forecast_horizon=2,
        )


def test_pbo_degenerate_non_finite_scorer_falls_back_to_neutral() -> None:
    # 준비 (Arrange) — 전 시행 NaN, 부분 NaN, 부분 +inf(IS 승자 찬탈 차단) 스코어러
    y_true = np.ones(8, dtype=np.float64)
    trial_preds = np.column_stack([np.full(8, 2.0), np.full(8, -1.0)])
    # +inf가 -inf로 강제되지 않으면 블록 0·1(IS)에서 Trial 1이 +inf로 승리 후 블록 2·3(OOS)에서 -10으로 패배함
    pos_inf_preds = _expand_block_scores(
        [[2.0, 999.0], [2.0, 999.0], [2.0, -10.0], [2.0, -10.0]],
        block_size=2,
    )

    def _always_nan_scorer(yt: np.ndarray, yp: np.ndarray) -> float:
        return float("nan")

    def _negative_nan_scorer(yt: np.ndarray, yp: np.ndarray) -> float:
        return float("nan") if float(np.mean(yp)) < 0.0 else float(np.mean(yt * yp))

    def _huge_pos_inf_scorer(yt: np.ndarray, yp: np.ndarray) -> float:
        return float("inf") if float(np.mean(yp)) > 100.0 else float(np.mean(yt * yp))

    # 실행 (Act)
    all_nan_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        scorer=_always_nan_scorer,
    )
    partial_nan_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        scorer=_negative_nan_scorer,
    )
    partial_pos_inf_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=pos_inf_preds,
        n_subblocks=4,
        scorer=_huge_pos_inf_scorer,
    )

    # 검증 (Assert) — 전 시행 퇴화 시 보수적 중립(w=0.5, logit=0.0 -> PBO=1.0)
    np.testing.assert_allclose(all_nan_result["oos_relative_ranks"], np.full(6, 0.5), atol=1e-12)
    np.testing.assert_allclose(all_nan_result["logits"], np.zeros(6), atol=1e-12)
    assert all_nan_result["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert all_nan_result["is_overfit"] is True

    # 부분 NaN 및 +inf는 모두 -inf로 강제되어 정상 유한 시행이 전 조합 우세(w=2/3, logit=ln(2))
    expected_w = np.full(6, 2.0 / 3.0)
    expected_logits = np.full(6, math.log(2.0))
    for partial_res in (partial_nan_result, partial_pos_inf_result):
        np.testing.assert_allclose(partial_res["oos_relative_ranks"], expected_w, atol=1e-12)
        np.testing.assert_allclose(partial_res["logits"], expected_logits, atol=1e-12)
        assert partial_res["median_logit"] == pytest.approx(math.log(2.0), abs=1e-12)
        assert partial_res["pbo"] == pytest.approx(0.0, abs=1e-12)
        assert partial_res["is_overfit"] is False


# ==============================================================================
# C. 기본 금융 경량 스코어러 경로 (scorer=None, DEFAULT_N_SUBBLOCKS=6 및 MDA·Rank IC·NRMSE 격리 검증)
# ==============================================================================
def test_pbo_default_financial_scorer_activates_rank_ic_and_identifies_signal() -> None:
    # 준비 (Arrange) — DEFAULT_N_SUBBLOCKS==6 기본 분할(N=72, 블록당 12행, h=2)
    # 3개 시행 예측을 mean(block_y) 주변 극소 진폭(1e-3) 양수로 구성해 전 시행 mda==1.0 및
    # NRMSE < 1.0(nrmse_penalty==0.0)으로 동결하고 오직 rank_ic(..., holding_period=forecast_horizon)만 격리함
    assert DEFAULT_N_SUBBLOCKS == 6
    block_y = np.linspace(0.01, 0.12, 12, dtype=np.float64)
    block_mean = float(np.mean(block_y))
    block_std = float(np.std(block_y, ddof=1))
    centered = block_y - block_mean

    pos_block = block_mean + 1e-3 * centered
    const_block = np.full(12, block_mean, dtype=np.float64)
    neg_block = block_mean - 1e-3 * centered

    y_true = np.tile(block_y, 6)
    trial_preds = np.column_stack(
        [np.tile(pos_block, 6), np.tile(const_block, 6), np.tile(neg_block, 6)]
    )

    # 사전 검증: 전 시행 mda==1.0 및 NRMSE < 1.0(페널티 0) 동일, holding_period=2에서만 rank_ic가 +1/0/-1로 분화됨 확인
    for pred_col, expected_ic in ((pos_block, 1.0), (const_block, 0.0), (neg_block, -1.0)):
        assert metrics.mda(block_y, pred_col) == pytest.approx(1.0, abs=1e-12)
        assert float(metrics.rmse(block_y, pred_col)) / block_std < 1.0
        assert metrics.rank_ic(block_y, pred_col, holding_period=2) == pytest.approx(expected_ic, abs=1e-12)
    assert metrics.rank_ic(block_y, pos_block, holding_period=20) == pytest.approx(0.0, abs=1e-12)

    # 실행 (Act) — n_subblocks 생략하여 DEFAULT_N_SUBBLOCKS(6), C(6,3)=20 조합 자동 적용 확인
    result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        forecast_horizon=2,
        metric_weights=Weights(layer_1_ml=0.30, layer_2_factor=0.70),
        target_std=0.04,
    )

    # 검증 (Assert) — holding_period=2 전달 시 양의 단조 시행이 전 블록 1위(w=3/4, logit=ln(3), PBO=0.0)
    assert result["n_subblocks"] == 6
    assert result["n_combinations"] == 20
    assert result["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert result["is_overfit"] is False
    assert result["is_warning"] is False
    np.testing.assert_allclose(result["oos_relative_ranks"], np.full(20, 0.75), atol=1e-12)
    np.testing.assert_allclose(result["logits"], np.full(20, math.log(3.0)), atol=1e-12)


def test_pbo_default_scorer_nrmse_penalty_threshold_and_slope_bracket() -> None:
    # 준비 (Arrange) — 양수 블록에서 상수 이동(block_y + c)으로 mda=1.0, rank_ic=1.0을 유지하면서
    # rmse == c 를 정확히 제어해 NRMSE 초과 페널티 공식 max(0, rmse/std - 1.0) * 0.5 경계값을 좁은 폭으로 검산
    block_y = np.linspace(0.01, 0.12, 12, dtype=np.float64)
    block_std = float(np.std(block_y, ddof=1))
    y_true = np.tile(block_y, 4)

    # Weights(0.5, 0.5):
    # - Trial 0(상수 0.065): mda=1.0(s_l1=1.5), rank_ic=0.0(s_l2=0.0), NRMSE=sqrt(11/12)<1.0 -> score = +0.75
    # - Trial 1(block_y + c): mda=1.0(s_l1=1.5), rank_ic=1.0(s_l2=1.5) -> 기본 점수 +1.50 (우위 폭 Δ = 0.75)
    #   블록 0·1: c = 2.45 * block_std -> pen = 0.725 (< 0.75) -> Trial 1 우세 (+0.025)
    #   블록 2·3: c = 2.55 * block_std -> pen = 0.775 (> 0.75) -> Trial 0 우세 (-0.025)
    trial_0 = np.full(48, float(np.mean(block_y)), dtype=np.float64)
    c_below = 2.45 * block_std
    c_above = 2.55 * block_std
    trial_1 = np.concatenate(
        [block_y + c_below, block_y + c_below, block_y + c_above, block_y + c_above]
    )
    trial_preds = np.column_stack([trial_0, trial_1])

    # 실행 (Act)
    result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        forecast_horizon=2,
        metric_weights=Weights(layer_1_ml=0.50, layer_2_factor=0.50),
    )

    # 검증 (Assert) — 0.5 기울기·1.0 임계치가 정확할 때만 블록 0·1과 2·3이 대칭 반전되어 PBO == 1.0 성립
    assert result["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert result["is_overfit"] is True
    assert result["logits"][0] == pytest.approx(-math.log(2.0), abs=1e-12)
    assert result["logits"][-1] == pytest.approx(-math.log(2.0), abs=1e-12)


def test_pbo_default_financial_scorer_propagates_mda_and_metric_weights() -> None:
    # 준비 (Arrange) — 평균이 0인 블록(std > rms)에 극소 진폭(1e-4) 예측을 배치해 전 시행 NRMSE < 1.0
    # (nrmse_penalty == 0.0)으로 동결한 뒤, MDA(Trial 0 전 블록 우세)와 Rank IC(전·후반 대칭 역전)를 완전 분리함
    y_phase = np.array([-15.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64) * 0.004
    block_y = np.repeat(y_phase, 2)  # h=2 두 위상 모두 동일한 6점 수열
    y_true = np.tile(block_y, 4)

    # 블록 0·1: Trial 0 (mda=1.0, rank_ic=-1/7) vs Trial 1 (mda=0.0, rank_ic=+1/7)
    p0_front = np.repeat(np.array([-1.0, 5.0, 4.0, 3.0, 2.0, 1.0]) * 1e-4, 2)
    p1_front = -p0_front
    # 블록 2·3: Trial 0 (mda=1.0, rank_ic=+1/7) vs Trial 1 (mda=0.0, rank_ic=-1/7)
    p0_back = np.repeat(np.array([-1.0, 6.0, 3.0, 5.0, 2.0, 4.0]) * 1e-4, 2)
    p1_back = -p0_back

    trial_0 = np.concatenate([p0_front, p0_front, p0_back, p0_back])
    trial_1 = np.concatenate([p1_front, p1_front, p1_back, p1_back])
    trial_preds = np.column_stack([trial_0, trial_1])

    # 사전 검증: 전 블록에서 NRMSE < 1.0(페널티 0), MDA 및 대칭 Rank IC ±1/7 확인
    b_std = float(np.std(block_y, ddof=1))
    assert metrics.rmse(block_y, p0_front) / b_std < 1.0
    assert metrics.rmse(block_y, p1_front) / b_std < 1.0
    assert metrics.rank_ic(block_y, p0_front, holding_period=2) == pytest.approx(-1.0 / 7.0, abs=1e-12)
    assert metrics.rank_ic(block_y, p1_front, holding_period=2) == pytest.approx(1.0 / 7.0, abs=1e-12)
    assert metrics.rank_ic(block_y, p0_back, holding_period=2) == pytest.approx(1.0 / 7.0, abs=1e-12)
    assert metrics.rank_ic(block_y, p1_back, holding_period=2) == pytest.approx(-1.0 / 7.0, abs=1e-12)

    # 실행 (Act) — Weights(1.0, 0.0)은 MDA 단독(Trial 0 전승), Weights(0.0, 1.0)은 Rank IC 단독(대칭 역전)
    mda_only_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        forecast_horizon=2,
        metric_weights=Weights(layer_1_ml=1.0, layer_2_factor=0.0),
    )
    rank_ic_only_result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        forecast_horizon=2,
        metric_weights=Weights(layer_1_ml=0.0, layer_2_factor=1.0),
    )

    # 검증 (Assert) — 완전 동점 퇴화(w=0.5, logit=0.0)와 구분되도록 대칭 역전 로짓(-ln(2))·전승 로짓(+ln(2)) 직접 검증
    assert mda_only_result["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert mda_only_result["is_overfit"] is False
    np.testing.assert_allclose(
        mda_only_result["oos_relative_ranks"], np.full(6, 2.0 / 3.0), atol=1e-12
    )
    np.testing.assert_allclose(
        mda_only_result["logits"], np.full(6, math.log(2.0)), atol=1e-12
    )
    assert rank_ic_only_result["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert rank_ic_only_result["is_overfit"] is True
    assert rank_ic_only_result["oos_relative_ranks"][0] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rank_ic_only_result["oos_relative_ranks"][-1] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rank_ic_only_result["logits"][0] == pytest.approx(-math.log(2.0), abs=1e-12)
    assert rank_ic_only_result["logits"][-1] == pytest.approx(-math.log(2.0), abs=1e-12)


def test_pbo_constant_ieee754_block_falls_back_safely_without_nrmse_explosion() -> None:
    # 준비 (Arrange) — IEEE-754 상수 블록(np.full(60, 0.1))의 반올림 std(~4.2e-17 < ZERO_VARIANCE_EPSILON) 검증
    y_true = np.full(360, 0.1, dtype=np.float64)
    raw_block_std = float(np.std(y_true[:60], ddof=1))
    assert 0.0 < raw_block_std < metrics.ZERO_VARIANCE_EPSILON

    # Trial 0(rmse=0.05) vs Trial 1(rmse=0.08): 양쪽 모두 mda=1.0, rank_ic=0.0으로 동일
    # - fallback_target_std=0.10: NRMSE 각각 0.5, 0.8 (<=1.0) -> 페널티 0 동점(PBO=1.0)
    #   (가드가 깨져 4.2e-17로 나누면 NRMSE ~1e15 폭발로 Trial 0이 전승해 PBO=0.0으로 변질됨)
    # - fallback_target_std=0.06: NRMSE 각각 0.833(<=1.0), 1.333(>1.0) -> Trial 0 전승(PBO=0.0)
    # - fallback_target_std=1e-15(<=ZERO_VARIANCE_EPSILON): 최종 1.0 폴백 -> 페널티 0 동점(PBO=1.0)
    trial_preds = np.column_stack(
        [np.full(360, 0.15, dtype=np.float64), np.full(360, 0.18, dtype=np.float64)]
    )

    # 실행 (Act)
    res_tie = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        forecast_horizon=20,
        target_std=0.10,
    )
    res_split = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        forecast_horizon=20,
        target_std=0.06,
    )
    res_tiny_fallback = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        forecast_horizon=20,
        target_std=1e-15,
    )
    # 유한 입력 제곱 오버플로로 rmse_raw=+inf 발생 시 -inf -> 보수적 중립(w=0.5, logit=0.0) 방어 확인
    with np.errstate(over="ignore"):
        res_overflow = evaluate_cscv_pbo_overfit(
            y_true=np.full(24, 1e200, dtype=np.float64),
            trial_predictions=np.column_stack(
                [np.full(24, -1e200, dtype=np.float64), np.full(24, -2e200, dtype=np.float64)]
            ),
            n_subblocks=4,
            forecast_horizon=2,
            target_std=1.0,
        )

    # 검증 (Assert)
    assert res_tie["n_subblocks"] == 6
    assert res_tie["n_combinations"] == 20
    assert res_tie["pbo"] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(res_tie["oos_relative_ranks"], np.full(20, 0.5), atol=1e-12)
    np.testing.assert_allclose(res_tie["logits"], np.zeros(20), atol=1e-12)

    assert res_split["pbo"] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(res_split["oos_relative_ranks"], np.full(20, 2.0 / 3.0), atol=1e-12)
    np.testing.assert_allclose(res_split["logits"], np.full(20, math.log(2.0)), atol=1e-12)

    assert res_tiny_fallback["pbo"] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(res_tiny_fallback["logits"], np.zeros(20), atol=1e-12)

    assert res_overflow["pbo"] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(res_overflow["logits"], np.zeros(6), atol=1e-12)


# ==============================================================================
# D. 경계 퍼지(purge_gap) · 중복 시행 정제(deduplicate_tol) · 파라미터화 NRMSE 페널티
# ==============================================================================
def test_pbo_purge_gap_trims_leading_blocks_only_and_excludes_purged_rows_from_scorer() -> None:
    # 준비 (Arrange) — S=4, 블록당 4행(N=16), 앞선 블록 0..2의 우측 끝 2행에만 y_true 표식(10.0)·예측 극단값을 심고
    # 마지막 블록(S-1=3)은 우측 2행에 고유 정상값(y_true=2.0, pred=3.0)을 배치해 좌우 절삭 시프트 및 비절삭을 동시 검증함
    y_true = np.ones(16, dtype=np.float64)
    y_true[2:4] = 10.0
    y_true[6:8] = 10.0
    y_true[10:12] = 10.0
    y_true[14:16] = 2.0

    trial_preds = np.column_stack(
        [
            np.full(16, 2.0, dtype=np.float64),
            np.full(16, 1.0, dtype=np.float64),
        ]
    )
    # 블록 0..2 우측 purge_gap=2 구간에만 극단 신호/오차 주입 -> 미퍼지 시 블록 차이 [+2500.5, -999.5, -999.5, +2.5]
    trial_preds[2:4] = [500.0, 0.0]
    trial_preds[6:8] = [-200.0, 0.0]
    trial_preds[10:12] = [-200.0, 0.0]
    # 마지막 블록(블록 3) 우측 2행은 정상 우위값(3.0)으로 유지해 절삭 미적용 여부를 직접 확인함
    trial_preds[14:16] = [3.0, 1.0]

    observed_calls: list[tuple[np.ndarray, np.ndarray]] = []

    def _recording_mean_product_scorer(
        yt: np.ndarray, yp: np.ndarray
    ) -> float:
        observed_calls.append((yt.copy(), yp.copy()))
        return float(np.mean(yt * yp))

    # 실행 (Act) — purge_gap=0(오염 포함) vs purge_gap=2(앞선 0..2 블록 우측 2행 절삭)
    unpurged = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        purge_gap=0,
        scorer=_mean_product_scorer,
    )
    purged = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        purge_gap=2,
        scorer=_recording_mean_product_scorer,
    )

    # 검증 (Assert) — 미퍼지 시 6개 조합 전부 역전(PBO=1.0), 퍼지 시 정상 신호 복원(PBO=0.0)
    assert unpurged["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert unpurged["is_overfit"] is True
    np.testing.assert_allclose(
        unpurged["logits"], np.full(6, -math.log(2.0)), atol=1e-12
    )

    assert purged["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert purged["is_overfit"] is False
    np.testing.assert_allclose(
        purged["oos_relative_ranks"], np.full(6, 2.0 / 3.0), atol=1e-12
    )
    np.testing.assert_allclose(
        purged["logits"], np.full(6, math.log(2.0)), atol=1e-12
    )

    # 앞선 3개 블록(0..2)은 우측 2행이 절삭되어 y_true 표식(10.0)·예측 극단값이 완전 배제되고, 마지막 블록(3)은 원형 보존됨
    assert len(observed_calls) == 8
    assert [int(yt_slice.shape[0]) for yt_slice, _ in observed_calls] == [
        2, 2, 2, 2, 2, 2, 4, 4,
    ]
    for yt_slice, yp_slice in observed_calls[:6]:
        np.testing.assert_allclose(yt_slice, np.array([1.0, 1.0]), atol=1e-12)
        assert np.all(np.abs(yp_slice) < 10.0)
    for yt_slice, yp_slice in observed_calls[6:]:
        np.testing.assert_allclose(
            yt_slice, np.array([1.0, 1.0, 2.0, 2.0]), atol=1e-12
        )
        assert np.all(np.abs(yp_slice) < 10.0)
    np.testing.assert_allclose(
        observed_calls[6][1], np.array([2.0, 2.0, 3.0, 3.0]), atol=1e-12
    )


def test_pbo_purge_gap_downscales_effective_subblocks_and_guards_sample_shortage() -> None:
    # 준비 (Arrange) — min_required_block_size = min_block_size + purge_gap 제약 검증
    # 커스텀 스코어러(min_block_size=2): purge_gap=3 -> min_required=5 -> N=24는 S=6에서 S=4로 하향, N=19는 차단
    y_custom = np.ones(24, dtype=np.float64)
    preds_custom = np.column_stack([np.full(24, 2.0), np.full(24, 1.0)])

    # 기본 금융 스코어러(h=2, min_block_size=6): purge_gap=2 -> min_required=8 -> N=40은 S=6에서 S=4로 하향, N=31은 차단
    rng = np.random.default_rng(19)
    y_fin = rng.normal(0.0, 0.05, size=40)
    preds_fin = np.column_stack([y_fin + 1e-4, -y_fin])

    # 실행 (Act)
    custom_no_purge = evaluate_cscv_pbo_overfit(
        y_true=y_custom,
        trial_predictions=preds_custom,
        n_subblocks=6,
        purge_gap=0,
        scorer=_mean_product_scorer,
    )
    custom_purged = evaluate_cscv_pbo_overfit(
        y_true=y_custom,
        trial_predictions=preds_custom,
        n_subblocks=6,
        purge_gap=3,
        scorer=_mean_product_scorer,
    )
    fin_no_purge = evaluate_cscv_pbo_overfit(
        y_true=y_fin,
        trial_predictions=preds_fin,
        n_subblocks=6,
        forecast_horizon=2,
        purge_gap=0,
    )
    fin_purged = evaluate_cscv_pbo_overfit(
        y_true=y_fin,
        trial_predictions=preds_fin,
        n_subblocks=6,
        forecast_horizon=2,
        purge_gap=2,
    )

    # 검증 (Assert)
    assert custom_no_purge["n_subblocks"] == 6
    assert custom_purged["n_subblocks"] == 4
    assert custom_purged["n_combinations"] == 6
    assert fin_no_purge["n_subblocks"] == 6
    assert fin_purged["n_subblocks"] == 4
    assert fin_purged["n_combinations"] == 6

    with pytest.raises(ValueError, match="Sample size"):
        evaluate_cscv_pbo_overfit(
            y_true=y_custom[:19],
            trial_predictions=preds_custom[:19],
            n_subblocks=4,
            purge_gap=3,
            scorer=_mean_product_scorer,
        )
    with pytest.raises(ValueError, match="Sample size"):
        evaluate_cscv_pbo_overfit(
            y_true=y_fin[:31],
            trial_predictions=preds_fin[:31],
            n_subblocks=4,
            forecast_horizon=2,
            purge_gap=2,
        )


def test_pbo_deduplicate_tol_refines_unique_trials_and_prevents_rank_distortion() -> None:
    # 준비 (Arrange) — 고유 3개 열 [A, B, C]에서 C의 단일 행만 +5e-7 편차를 둔 근사 중복 열을 추가한 4열 행렬
    # L_inf = 5e-7 (> 1e-7, <= 1e-6)이나 평균 L_1 = 6.25e-8 (< 1e-7)로 L_inf 노름 기준 판정을 정밀 분리함
    # 중복 미제거 시 OOS 상대 순위가 2/4(0.50, logit=0.0)에서 3/5(0.60, logit>0)로 부풀려져 PBO가 1/3 -> 0.0으로 왜곡됨
    y_true = np.ones(8, dtype=np.float64)
    unique_3_preds = _expand_block_scores(
        [
            [3.0, 2.0, 1.0],
            [3.0, 2.0, 1.0],
            [2.0, 3.0, 1.0],
            [2.0, 3.0, 1.0],
        ],
        block_size=2,
    )
    single_row_perturbed_c = unique_3_preds[:, 2].copy()
    single_row_perturbed_c[0] += 5e-7
    assert float(np.max(np.abs(single_row_perturbed_c - unique_3_preds[:, 2]))) == pytest.approx(5e-7)
    assert float(np.mean(np.abs(single_row_perturbed_c - unique_3_preds[:, 2]))) < 1e-7
    dup_4_to_3_preds = np.column_stack([unique_3_preds, single_row_perturbed_c])

    # 4개 열을 비인접 중복 순서([A, B, A+5e-7, B-5e-7])로 배치해 kept_indices 전체 순회 정제를 검증함
    unique_2_preds = unique_3_preds[:, :2]
    dup_4_to_2_preds = np.column_stack(
        [
            unique_2_preds[:, 0],
            unique_2_preds[:, 1],
            unique_2_preds[:, 0] + 5e-7,
            unique_2_preds[:, 1] - 5e-7,
        ]
    )

    # 실행 (Act)
    ref_3 = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=unique_3_preds,
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )
    raw_distorted = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=dup_4_to_3_preds,
        n_subblocks=4,
        deduplicate_tol=None,
        scorer=_mean_product_scorer,
    )
    dedup_3 = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=dup_4_to_3_preds,
        n_subblocks=4,
        deduplicate_tol=1e-6,
        scorer=_mean_product_scorer,
    )
    tight_tol_no_drop = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=dup_4_to_3_preds,
        n_subblocks=4,
        deduplicate_tol=1e-7,
        scorer=_mean_product_scorer,
    )
    ref_2 = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=unique_2_preds,
        n_subblocks=4,
        scorer=_mean_product_scorer,
    )
    dedup_2 = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=dup_4_to_2_preds,
        n_subblocks=4,
        deduplicate_tol=1e-6,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert) — 중복 미제거 시 왜곡(0.0) 확인, 허용 오차 이내 정제 시 원본 고유 행렬과 PBO·로짓 완전 일치
    assert ref_3["pbo"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert raw_distorted["n_trials"] == 4
    assert raw_distorted["pbo"] == pytest.approx(0.0, abs=1e-12)

    assert dedup_3["n_trials"] == 3
    assert dedup_3["pbo"] == pytest.approx(ref_3["pbo"], abs=1e-12)
    np.testing.assert_allclose(dedup_3["logits"], ref_3["logits"], atol=1e-12)
    np.testing.assert_allclose(
        dedup_3["oos_relative_ranks"], ref_3["oos_relative_ranks"], atol=1e-12
    )

    # 허용 오차보다 큰 편차(5e-7 > 1e-7)는 중복 제거 없이 원본 4열을 그대로 보존함
    assert tight_tol_no_drop["n_trials"] == 4
    assert tight_tol_no_drop["pbo"] == pytest.approx(0.0, abs=1e-12)

    assert dedup_2["n_trials"] == 2
    assert dedup_2["pbo"] == pytest.approx(ref_2["pbo"], abs=1e-12)
    np.testing.assert_allclose(dedup_2["logits"], ref_2["logits"], atol=1e-12)


def test_pbo_deduplicate_tol_retains_original_matrix_when_all_trials_identical() -> None:
    # 준비 (Arrange) — 3개 열이 모두 동일해 고유 열이 1개(< MIN_PBO_TRIALS=2)로 퇴화하는 경우
    y_true = np.ones(8, dtype=np.float64)
    identical_col = np.array([1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5], dtype=np.float64)
    identical_preds = np.column_stack([identical_col, identical_col, identical_col])

    # 실행 (Act)
    result = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=identical_preds,
        n_subblocks=4,
        deduplicate_tol=1e-6,
        scorer=_mean_product_scorer,
    )

    # 검증 (Assert) — 원본 3열 보존 및 보수적 동점 판정(w=0.5, logit=0.0, PBO=1.0)
    assert result["n_trials"] == 3
    assert result["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert result["is_overfit"] is True
    np.testing.assert_allclose(result["oos_relative_ranks"], np.full(6, 0.5), atol=1e-12)
    np.testing.assert_allclose(result["logits"], np.zeros(6), atol=1e-12)


def test_pbo_default_scorer_nrmse_weight_and_threshold_control_scale_amplified_trial() -> None:
    # 준비 (Arrange) — Trial 0은 블록 0·1에서 보정 예측(NRMSE=0.0), 블록 2·3에서 4배 스케일 증폭(NRMSE≈6.13)
    # Trial 1은 전 블록 평균 상수 예측(mda=1.0, rank_ic=0.0, NRMSE≈0.957<1.0 -> score=0.75)
    block_y = np.linspace(0.01, 0.12, 12, dtype=np.float64)
    y_true = np.tile(block_y, 4)
    amplified_nrmse = float(
        metrics.rmse(block_y, 4.0 * block_y) / np.std(block_y, ddof=1)
    )
    assert 6.0 < amplified_nrmse < 7.0

    trial_0 = np.concatenate([block_y, block_y, 4.0 * block_y, 4.0 * block_y])
    trial_1 = np.full(48, float(np.mean(block_y)), dtype=np.float64)
    trial_preds = np.column_stack([trial_0, trial_1])
    weights = Weights(layer_1_ml=0.50, layer_2_factor=0.50)

    # 실행 (Act) — nrmse_weight=0.0(페널티 비활성) vs 1.0(임계치 1.0) vs 1.0(임계치 7.0 상향)
    no_penalty = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        forecast_horizon=2,
        metric_weights=weights,
        nrmse_weight=0.0,
        nrmse_threshold=1.0,
    )
    heavy_penalty = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        forecast_horizon=2,
        metric_weights=weights,
        nrmse_weight=1.0,
        nrmse_threshold=1.0,
    )
    high_threshold = evaluate_cscv_pbo_overfit(
        y_true=y_true,
        trial_predictions=trial_preds,
        n_subblocks=4,
        forecast_horizon=2,
        metric_weights=weights,
        nrmse_weight=1.0,
        nrmse_threshold=7.0,
    )

    # 검증 (Assert) — 페널티 비활성·고임계치에서는 Trial 0 전승(PBO=0.0),
    # nrmse_weight=1.0·threshold=1.0에서는 블록 2·3 역전으로 2/6 조합이 뒤집혀 PBO=1/3 상승
    assert no_penalty["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert no_penalty["is_warning"] is False
    np.testing.assert_allclose(
        no_penalty["oos_relative_ranks"], np.full(6, 2.0 / 3.0), atol=1e-12
    )

    assert heavy_penalty["pbo"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert heavy_penalty["is_warning"] is True
    assert heavy_penalty["oos_relative_ranks"][0] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert heavy_penalty["oos_relative_ranks"][-1] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert heavy_penalty["logits"][0] == pytest.approx(-math.log(2.0), abs=1e-12)
    assert heavy_penalty["logits"][-1] == pytest.approx(-math.log(2.0), abs=1e-12)

    assert high_threshold["pbo"] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        high_threshold["oos_relative_ranks"], np.full(6, 2.0 / 3.0), atol=1e-12
    )


# ==============================================================================
# E. Fail-Fast 입력 검증 (동등 분할 대표 케이스)
# ==============================================================================
@pytest.mark.parametrize(
    ("kwargs", "expected_match"),
    [
        ({"n_subblocks": 5}, "n_subblocks"),                      # 홀수 서브블록
        ({"n_subblocks": 2}, "n_subblocks"),                      # [MIN_SUBBLOCKS, MAX_SUBBLOCKS] 범위 이탈
        ({"forecast_horizon": 0}, "forecast_horizon"),            # 1 미만 호라이즌
        ({"warning_pbo": 0.50, "max_pbo": 0.50}, "warning_pbo"),  # warning_pbo >= max_pbo 역전/동일
        ({"target_std": 0.0}, "target_std"),                      # 0 이하 target_std
        ({"scorer": "not_callable"}, "scorer"),                   # 비호출 scorer
        ({"purge_gap": -1}, "purge_gap"),                         # 음수 purge_gap
        ({"nrmse_weight": -0.1}, "nrmse_weight"),                 # 음수 nrmse_weight
        ({"nrmse_threshold": 0.0}, "nrmse_threshold"),            # 0 이하 nrmse_threshold
        ({"deduplicate_tol": 0.0}, "deduplicate_tol"),            # 0 이하 deduplicate_tol
    ],
)
def test_pbo_rejects_invalid_hyperparameters(
    kwargs: dict, expected_match: str
) -> None:
    # 준비 (Arrange)
    y_true = np.ones(8, dtype=np.float64)
    trial_preds = np.column_stack([np.ones(8), np.zeros(8)])
    base_kwargs = {"n_subblocks": 4, "scorer": _mean_product_scorer}
    base_kwargs.update(kwargs)

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError, match=expected_match):
        evaluate_cscv_pbo_overfit(y_true=y_true, trial_predictions=trial_preds, **base_kwargs)


@pytest.mark.parametrize(
    ("y_true", "trial_predictions", "expected_match"),
    [
        (None, np.ones((8, 2)), "numeric array-like"),
        (np.array(["a"] * 8), np.ones((8, 2)), "float64"),
        (np.ones((8, 1)), np.ones((8, 2)), "1D sequence"),       # y_true 2D
        (np.ones(8), np.ones(8), "2D array-like"),               # trial_predictions 1D
        (np.ones(8), np.ones((6, 2)), "row count"),              # 행 수 불일치
        (np.ones(8), np.ones((8, 1)), "at least 2 trials"),      # K < 2
        (
            np.array([1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            np.ones((8, 2)),
            "finite",
        ),  # y_true NaN 포함
        (
            np.ones(8),
            np.array([[1.0, np.inf]] + [[1.0, 1.0]] * 7),
            "finite",
        ),  # trial_predictions Inf 포함
        (
            pd.Series(np.ones(8), index=pd.RangeIndex(0, 8)),
            pd.DataFrame(np.ones((8, 2)), index=pd.RangeIndex(1, 9)),
            "index must match",
        ),  # Series-DataFrame 인덱스 불일치
    ],
)
def test_pbo_rejects_invalid_array_and_alignment_inputs(
    y_true: object,
    trial_predictions: object,
    expected_match: str,
) -> None:
    # 준비 (Arrange) — 각 대표 동등 분할 오류 입력
    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError, match=expected_match):
        evaluate_cscv_pbo_overfit(
            y_true=y_true,  # type: ignore[arg-type]
            trial_predictions=trial_predictions,  # type: ignore[arg-type]
            n_subblocks=4,
            scorer=_mean_product_scorer,
        )
