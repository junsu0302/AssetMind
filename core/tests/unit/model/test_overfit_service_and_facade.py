"""OverfitValidator 무상태 파사드, 과적합 패키지 공개 API, SSOT 및 공용 수식 API 단위 테스트."""

from dataclasses import FrozenInstanceError
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.config.schemas.model.evaluation import (
    EvaluationConfig,
    EvaluationWeightsConfig,
    MLValidityGateConfig,
)
from src.config.schemas.model.model import ModelConfig
from src.config.schemas.model.optimization import (
    CrossValidationConfig,
    EnsembleSearchConfig,
    OptimizationConfig,
    SingleHpoConfig,
    SoftPenaltyConfig,
)
from src.config.schemas.model.validation import (
    BootstrapOverfitConfig,
    DEFAULT_BOOTSTRAP_BLOCK_SIZE,
    DEFAULT_BOOTSTRAP_COUNT,
    DEFAULT_BOOTSTRAP_METHOD,
    DEFAULT_CI_ALPHA,
    DEFAULT_MAX_OOB_LOSS_RATIO,
    DEFAULT_MAX_PBO,
    DEFAULT_MIN_DSR_PROBABILITY,
    DEFAULT_MIN_OOB_CI_LOWER,
    DEFAULT_N_SUBBLOCKS,
    DEFAULT_WARNING_PBO,
    DsrConfig,
    PboConfig,
    ValidationConfig,
)
from src.dataset.block_bootstrap import DEFAULT_RANDOM_STATE
from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.exceptions import DatasetSplitExecutionError
from src.model.evaluation import metrics
from src.model.evaluation.criteria import (
    OverfitGate,
    Weights,
    build_evaluation_gates,
)
from src.model.optimization.overfit import (
    DEFAULT_PBO_DEDUPLICATE_TOL,
    DEFAULT_SUBBLOCK_NRMSE_THRESHOLD,
    DEFAULT_SUBBLOCK_NRMSE_WEIGHT,
    MIN_OOB_METRICS_SAMPLES,
    OverfitValidator,
    evaluate_bootstrap_overfit,
    evaluate_cscv_pbo_overfit,
    evaluate_oof_dsr_overfit,
)
from src.model.optimization.walk_forward_optimizer import (
    _compute_decay_sample_weights,
    compute_decay_sample_weights,
)


# ==============================================================================
# Deterministic Toy Helpers
# ==============================================================================
def _mean_product_scorer(y_true_block: np.ndarray, y_pred_block: np.ndarray) -> float:
    """각 블록에서 y_true와 y_pred의 평균 곱을 반환하는 결정론적 커스텀 스코어러."""
    return float(np.mean(y_true_block * y_pred_block))


def _make_directional_toy_series(
    n_samples: int = 120,
    seed: int = 7,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """강한 양의 신호 후보와 약한 잡음 기준선을 갖는 결정론적 OOF 시계열을 생성한다."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_samples, freq="B")
    # 양의 추세와 변동성이 공존하는 실현 타깃 수익률 시계열
    signal = np.sin(np.linspace(0.0, 12.0 * np.pi, n_samples)) * 0.03 + 0.005
    noise = rng.normal(0.0, 0.005, size=n_samples)
    y_true = pd.Series(signal + noise, index=dates, dtype=np.float64, name="y_true")
    candidate = pd.Series(
        signal + rng.normal(0.0, 0.002, size=n_samples),
        index=dates,
        dtype=np.float64,
        name="candidate",
    )
    baseline = pd.Series(
        rng.normal(0.0, 0.02, size=n_samples),
        index=dates,
        dtype=np.float64,
        name="baseline",
    )
    return y_true, candidate, baseline


def _make_boundary_perturbed_pbo_matrix(
    n_samples: int,
    perturbed_offset_from_block_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """앞선 3개 서브블록 끝에서 지정 오프셋 행에만 대칭 역전 교란을 주입한 4블록 PBO 행렬을 생성한다.

    ``perturbed_offset_from_block_end``(1=마지막 행, 2=뒤에서 두 번째 행) 이상의 ``purge_gap``이
    적용되면 교란 행이 절삭되어 Trial 0이 전 4블록을 지배(PBO=0.0)하고, 그 미만의 ``purge_gap``에서는
    교란 행이 생존해 6개 전 조합에서 순위가 역전(PBO=1.0)된다.
    """
    y_true = np.ones(n_samples, dtype=np.float64)
    t0 = np.full(n_samples, 2.0, dtype=np.float64)
    t1 = np.full(n_samples, 1.0, dtype=np.float64)

    # np.array_split 기준 블록 경계에 맞춰 블록 0·1·2의 단일 경계 행에 비퍼지 차이 [-3.8, -1.8, +4.6] 역산 주입
    block_indices = np.array_split(np.arange(n_samples), 4)
    for block_idx, target_diff in enumerate((-3.8, -1.8, 4.6)):
        block = block_indices[block_idx]
        block_len = int(block.size)
        target_pos = int(block[-perturbed_offset_from_block_end])
        # ((block_len - 1) * 2.0 + x) / block_len - 1.0 == target_diff
        t0[target_pos] = (target_diff + 1.0) * block_len - 2.0 * (block_len - 1)

    t2_duplicate = t0 + 1e-12
    pred_matrix = np.column_stack([t0, t1, t2_duplicate])
    return y_true, pred_matrix


# ==============================================================================
# A. OverfitValidator 불변성 · __post_init__ 정규화 및 경계값 Fail-Fast
# ==============================================================================
def test_overfit_validator_defaults_normalization_and_frozen_immutability() -> None:
    # 준비 (Arrange) — SSOT 기본 생성과 공백·대문자·NumPy 스칼라·포함 경계값 입력
    default_service = OverfitValidator()

    # 실행 (Act)
    normalized_service = OverfitValidator(
        min_dsr_probability=np.float64(0.85),
        max_pbo=np.float64(0.60),
        warning_pbo=np.float64(0.25),
        pbo_n_subblocks=np.int64(8),
        block_size=np.int64(10),
        n_bootstraps=np.int64(5),
        post_hpo_n_bootstraps=np.int64(12),
        bootstrap_method=" CBB ",
        ci_alpha=0.15,
        min_oob_ci_lower=-0.2,
        max_oob_loss_ratio=0.0,
        forecast_horizon=np.int64(5),
        metric_weights=Weights(layer_1_ml=0.40, layer_2_factor=0.60),
        nrmse_weight=0.0,
        nrmse_threshold=1.25,
        deduplicate_tol=None,
        random_state=np.int64(0),
    )

    # 검증 (Assert) — SSOT 기본값 일치, 표준 파이썬 스칼라·소문자 정규화 및 frozen 변조 차단
    assert default_service.min_dsr_probability == pytest.approx(DEFAULT_MIN_DSR_PROBABILITY)
    assert default_service.max_pbo == pytest.approx(DEFAULT_MAX_PBO)
    assert default_service.warning_pbo == pytest.approx(DEFAULT_WARNING_PBO)
    assert default_service.pbo_n_subblocks == DEFAULT_N_SUBBLOCKS
    assert default_service.block_size == DEFAULT_BOOTSTRAP_BLOCK_SIZE
    assert default_service.n_bootstraps == DEFAULT_BOOTSTRAP_COUNT
    assert default_service.post_hpo_n_bootstraps == DEFAULT_BOOTSTRAP_COUNT
    assert default_service.bootstrap_method == DEFAULT_BOOTSTRAP_METHOD
    assert default_service.ci_alpha == pytest.approx(DEFAULT_CI_ALPHA)
    assert default_service.min_oob_ci_lower == pytest.approx(DEFAULT_MIN_OOB_CI_LOWER)
    assert default_service.max_oob_loss_ratio == pytest.approx(DEFAULT_MAX_OOB_LOSS_RATIO)
    assert default_service.forecast_horizon == DEFAULT_FORECAST_HORIZON
    assert default_service.metric_weights == Weights()
    assert default_service.nrmse_weight == pytest.approx(DEFAULT_SUBBLOCK_NRMSE_WEIGHT)
    assert default_service.nrmse_threshold == pytest.approx(DEFAULT_SUBBLOCK_NRMSE_THRESHOLD)
    assert default_service.deduplicate_tol == pytest.approx(DEFAULT_PBO_DEDUPLICATE_TOL)
    assert default_service.random_state == DEFAULT_RANDOM_STATE

    assert type(normalized_service.min_dsr_probability) is float
    assert type(normalized_service.pbo_n_subblocks) is int
    assert type(normalized_service.random_state) is int
    assert normalized_service.bootstrap_method == "cbb"
    assert normalized_service.metric_weights == Weights(layer_1_ml=0.40, layer_2_factor=0.60)
    assert normalized_service.nrmse_weight == pytest.approx(0.0)
    assert normalized_service.max_oob_loss_ratio == pytest.approx(0.0)
    assert normalized_service.deduplicate_tol is None
    assert normalized_service.random_state == 0

    with pytest.raises((FrozenInstanceError, AttributeError)):
        default_service.max_pbo = 0.70  # type: ignore[misc]
    assert default_service.max_pbo == pytest.approx(DEFAULT_MAX_PBO)


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        pytest.param({"min_dsr_probability": 1.0}, id="dsr_upper_open_boundary"),
        pytest.param({"min_oob_ci_lower": True}, id="float_bool_guard_on_valid_one_field"),
        pytest.param({"warning_pbo": 0.50, "max_pbo": 0.50}, id="warning_ge_max_pbo"),
        pytest.param({"warning_pbo": None}, id="warning_pbo_non_numeric_rejected"),
        pytest.param({"pbo_n_subblocks": 5}, id="odd_subblocks"),
        pytest.param({"pbo_n_subblocks": 2}, id="even_subblocks_below_min"),
        pytest.param({"pbo_n_subblocks": 18}, id="even_subblocks_above_max"),
        pytest.param({"block_size": 1}, id="block_size_below_min"),
        pytest.param({"n_bootstraps": 0}, id="n_bootstraps_zero"),
        pytest.param({"post_hpo_n_bootstraps": 0}, id="post_hpo_bootstraps_zero"),
        pytest.param({"forecast_horizon": 0}, id="forecast_horizon_zero"),
        pytest.param({"random_state": -1}, id="negative_random_state"),
        pytest.param({"random_state": True}, id="bool_random_state"),
        pytest.param({"bootstrap_method": "sbb"}, id="unsupported_bootstrap_method"),
        pytest.param({"bootstrap_method": 123}, id="non_str_bootstrap_method"),
        pytest.param({"ci_alpha": 0.0}, id="ci_alpha_zero_open_boundary"),
        pytest.param({"min_oob_ci_lower": float("inf")}, id="min_oob_ci_lower_non_finite"),
        pytest.param({"max_oob_loss_ratio": 1.1}, id="max_oob_loss_ratio_above_one"),
        pytest.param({"nrmse_weight": -0.1}, id="negative_nrmse_weight"),
        pytest.param({"nrmse_threshold": 0.0}, id="non_positive_nrmse_threshold"),
        pytest.param({"deduplicate_tol": 0.0}, id="non_positive_deduplicate_tol"),
    ],
)
def test_overfit_validator_post_init_rejects_invalid_boundaries_and_types(
    invalid_kwargs: dict,
) -> None:
    # 준비 (Arrange) — 동등 분할·경계값 분석 기반 각 필드별 대표 무효 파라미터

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError):
        OverfitValidator(**invalid_kwargs)


def test_overfit_validator_rejects_invalid_metric_weights_type() -> None:
    # 준비 (Arrange) — Weights 인스턴스가 아닌 딕셔너리 가중치
    invalid_weights = {"layer_1_ml": 0.30, "layer_2_factor": 0.70}

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(TypeError, match="metric_weights"):
        OverfitValidator(metric_weights=invalid_weights)  # type: ignore[arg-type]


# ==============================================================================
# B. OverfitValidator.from_config 상속 · 우선순위 · Falsy 보존 · 타입 검증
# ==============================================================================
def test_from_config_none_defaults_and_explicit_falsy_overrides() -> None:
    # 준비 (Arrange) — model_config=None 기본 조립과 falsy(0, 0.0, None) 오버라이드 비교
    custom_weights = Weights(layer_1_ml=0.25, layer_2_factor=0.75)

    # 실행 (Act)
    default_svc = OverfitValidator.from_config(None)
    overridden_svc = OverfitValidator.from_config(
        None,
        forecast_horizon=7,
        metric_weights=custom_weights,
        nrmse_weight=0.0,
        nrmse_threshold=0.85,
        deduplicate_tol=None,
        random_state=0,
    )

    # 검증 (Assert)
    assert default_svc == OverfitValidator()
    assert overridden_svc.forecast_horizon == 7
    assert overridden_svc.metric_weights == custom_weights
    assert overridden_svc.nrmse_weight == pytest.approx(0.0)
    assert overridden_svc.nrmse_threshold == pytest.approx(0.85)
    assert overridden_svc.deduplicate_tol is None
    assert overridden_svc.random_state == 0


def test_from_config_model_config_inheritance_nrmse_fallback_and_overrides() -> None:
    # 준비 (Arrange) — validation·evaluation·optimization 전 필드 커스텀 ModelConfig 구성
    cfg_explicit_soft = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.88),
            pbo=PboConfig(max_pbo=0.45, warning_pbo=0.25, n_subblocks=8),
            bootstrap=BootstrapOverfitConfig(
                block_size=30,
                n_bootstraps=25,
                post_hpo_n_bootstraps=40,
                method="cbb",
                ci_alpha=0.15,
                min_oob_ci_lower=0.05,
                max_oob_loss_ratio=0.35,
            ),
        ),
        evaluation=EvaluationConfig(
            ml_validity_gate=MLValidityGateConfig(max_rmse_ratio=1.15),
            weights=EvaluationWeightsConfig(layer_1_ml=0.40, layer_2_factor=0.60),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(forecast_horizon=15),
            hpo=SingleHpoConfig(random_state=17),
            soft_penalty=SoftPenaltyConfig(nrmse_weight=0.75, nrmse_threshold=0.90),
            ensemble=EnsembleSearchConfig(random_state=99),
        ),
    )
    # soft_penalty.nrmse_threshold=None 미해석 사본으로 ml_validity_gate.max_rmse_ratio 방어 폴백 검증
    unvalidated_soft = cfg_explicit_soft.optimization.soft_penalty.model_copy(
        update={"nrmse_threshold": None}
    )
    cfg_unvalidated_fallback = cfg_explicit_soft.model_copy(
        update={
            "optimization": cfg_explicit_soft.optimization.model_copy(
                update={"soft_penalty": unvalidated_soft}
            )
        }
    )

    # 실행 (Act)
    svc_from_soft = OverfitValidator.from_config(cfg_explicit_soft)
    svc_from_gate_fallback = OverfitValidator.from_config(cfg_unvalidated_fallback)
    svc_overridden = OverfitValidator.from_config(
        cfg_explicit_soft,
        forecast_horizon=5,
        metric_weights=Weights(layer_1_ml=0.20, layer_2_factor=0.80),
        nrmse_weight=0.0,
        nrmse_threshold=0.70,
        deduplicate_tol=None,
    )

    # 검증 (Assert) — soft_penalty > ml_validity_gate 상속 및 falsy·명시 오버라이드 우선 적용
    assert svc_from_soft.min_dsr_probability == pytest.approx(0.88)
    assert svc_from_soft.max_pbo == pytest.approx(0.45)
    assert svc_from_soft.warning_pbo == pytest.approx(0.25)
    assert svc_from_soft.pbo_n_subblocks == 8
    assert svc_from_soft.block_size == 30
    assert svc_from_soft.n_bootstraps == 25
    assert svc_from_soft.post_hpo_n_bootstraps == 40
    assert svc_from_soft.bootstrap_method == "cbb"
    assert svc_from_soft.ci_alpha == pytest.approx(0.15)
    assert svc_from_soft.min_oob_ci_lower == pytest.approx(0.05)
    assert svc_from_soft.max_oob_loss_ratio == pytest.approx(0.35)
    assert svc_from_soft.forecast_horizon == 15
    assert svc_from_soft.metric_weights == Weights(layer_1_ml=0.40, layer_2_factor=0.60)
    assert svc_from_soft.nrmse_weight == pytest.approx(0.75)
    assert svc_from_soft.nrmse_threshold == pytest.approx(0.90)
    assert svc_from_soft.deduplicate_tol == pytest.approx(DEFAULT_PBO_DEDUPLICATE_TOL)
    assert svc_from_soft.random_state == 17

    assert svc_from_gate_fallback.nrmse_threshold == pytest.approx(1.15)

    assert svc_overridden.forecast_horizon == 5
    assert svc_overridden.metric_weights == Weights(layer_1_ml=0.20, layer_2_factor=0.80)
    assert svc_overridden.nrmse_weight == pytest.approx(0.0)
    assert svc_overridden.nrmse_threshold == pytest.approx(0.70)
    assert svc_overridden.deduplicate_tol is None


def test_from_config_random_state_priority_preserves_zero_across_all_tiers() -> None:
    # 준비 (Arrange) — explicit 0 > hpo 0 > ensemble 0 > DEFAULT_RANDOM_STATE 4단계 우선순위 구성
    cfg_hpo_and_ens = ModelConfig(
        optimization=OptimizationConfig(
            hpo=SingleHpoConfig(random_state=11),
            ensemble=EnsembleSearchConfig(random_state=22),
        )
    )
    cfg_hpo_zero = ModelConfig(
        optimization=OptimizationConfig(
            hpo=SingleHpoConfig(random_state=0),
            ensemble=EnsembleSearchConfig(random_state=22),
        )
    )
    cfg_ens_zero = ModelConfig(
        optimization=OptimizationConfig(
            hpo=SingleHpoConfig(random_state=None),
            ensemble=EnsembleSearchConfig(random_state=0),
        )
    )
    cfg_both_none = ModelConfig(
        optimization=OptimizationConfig(
            hpo=SingleHpoConfig(random_state=None),
            ensemble=EnsembleSearchConfig(random_state=None),
        )
    )

    # 실행 (Act)
    svc_explicit_zero = OverfitValidator.from_config(cfg_hpo_and_ens, random_state=0)
    svc_hpo_zero = OverfitValidator.from_config(cfg_hpo_zero)
    svc_ens_zero = OverfitValidator.from_config(cfg_ens_zero)
    svc_default = OverfitValidator.from_config(cfg_both_none)

    # 검증 (Assert)
    assert svc_explicit_zero.random_state == 0
    assert svc_hpo_zero.random_state == 0
    assert svc_ens_zero.random_state == 0
    assert svc_default.random_state == DEFAULT_RANDOM_STATE


def test_from_config_rejects_invalid_model_config_and_metric_weights_types() -> None:
    # 준비 (Arrange) — 유효 ModelConfig와 타입이 잘못된 인자
    valid_cfg = ModelConfig()

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(TypeError, match="model_config"):
        OverfitValidator.from_config({"validation": {}})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="metric_weights"):
        OverfitValidator.from_config(valid_cfg, metric_weights={"layer_1_ml": 0.5})  # type: ignore[arg-type]


# ==============================================================================
# C. resolve_min_oob_samples & prepare_bootstrap_splits
# ==============================================================================
def test_resolve_min_oob_samples_horizon_boundary() -> None:
    # 준비 (Arrange) — h=1(하한 40 적용), h=20(동일 경계 40), h=25(2h=50 적용)
    svc_h1 = OverfitValidator(forecast_horizon=1)
    svc_h20 = OverfitValidator(forecast_horizon=20)
    svc_h25 = OverfitValidator(forecast_horizon=25)

    # 실행 (Act)
    min_h1 = svc_h1.resolve_min_oob_samples()
    min_h20 = svc_h20.resolve_min_oob_samples()
    min_h25 = svc_h25.resolve_min_oob_samples()

    # 검증 (Assert)
    assert min_h1 == MIN_OOB_METRICS_SAMPLES == 40
    assert min_h20 == 40
    assert min_h25 == 50


def test_prepare_bootstrap_splits_mode_count_and_determinism() -> None:
    # 준비 (Arrange) — 비기본 cbb·block_size·forecast_horizon·random_state 및 탐색(3회)/Post-HPO(5회) 파사드
    svc = OverfitValidator(
        block_size=4,
        forecast_horizon=2,
        n_bootstraps=3,
        post_hpo_n_bootstraps=5,
        bootstrap_method="cbb",
        random_state=19,
    )

    # 실행 (Act)
    search_splits = svc.prepare_bootstrap_splits(120, for_post_hpo=False)
    safe_skip_valid_splits = svc.prepare_bootstrap_splits(
        120, for_post_hpo=False, safe_skip=True
    )
    post_hpo_splits = svc.prepare_bootstrap_splits(120, for_post_hpo=True)
    repeat_splits = svc.prepare_bootstrap_splits(120, for_post_hpo=False)

    # 검증 (Assert) — 분할 수, safe_skip=True 정상 반환, 비기본 메타데이터 바인딩 및 결정성 확인
    assert search_splits is not None
    assert safe_skip_valid_splits is not None
    assert post_hpo_splits is not None
    assert repeat_splits is not None
    assert search_splits["purged_oob_masks"].shape == (3, 120)
    assert safe_skip_valid_splits["purged_oob_masks"].shape == (3, 120)
    assert post_hpo_splits["purged_oob_masks"].shape == (5, 120)
    assert search_splits["metadata"]["block_size"] == 4
    assert search_splits["metadata"]["forecast_horizon"] == 2
    assert search_splits["metadata"]["bootstrap_method"] == "cbb"
    assert search_splits["metadata"]["random_state"] == 19
    assert search_splits["metadata"]["n_bootstraps"] == 3
    assert post_hpo_splits["metadata"]["n_bootstraps"] == 5
    assert search_splits["metadata"]["min_oob_observations"] == 40
    np.testing.assert_array_equal(
        search_splits["purged_oob_masks"], repeat_splits["purged_oob_masks"]
    )
    np.testing.assert_array_equal(
        search_splits["purged_oob_masks"], safe_skip_valid_splits["purged_oob_masks"]
    )
    np.testing.assert_array_equal(
        search_splits["in_bag_indices"], repeat_splits["in_bag_indices"]
    )


def test_prepare_bootstrap_splits_safe_skip_branches_for_small_sample_and_purge_failure() -> None:
    # 준비 (Arrange) — 하한 경계 소표본(N=0 < 40), 퍼지 후 OOB 불가(N=50, block=20, h=10),
    # 및 동적 최소 OOB(h=25 -> 2*h=50 > 40) 바인딩(N=300 성공 vs 경계 미달 N=49 스킵/예외)
    svc_small = OverfitValidator(block_size=4, forecast_horizon=1, n_bootstraps=2)
    svc_purge_infeasible = OverfitValidator(
        block_size=20,
        forecast_horizon=10,
        n_bootstraps=2,
    )
    svc_dynamic_oob = OverfitValidator(
        block_size=60,
        forecast_horizon=25,
        n_bootstraps=2,
        random_state=7,
    )

    # 실행 (Act) — safe_skip=True에서는 경고 후 None 반환, N=300은 동적 하한 50으로 정상 생성
    skipped_zero = svc_small.prepare_bootstrap_splits(0, safe_skip=True)
    skipped_purge = svc_purge_infeasible.prepare_bootstrap_splits(50, safe_skip=True)
    dynamic_valid_splits = svc_dynamic_oob.prepare_bootstrap_splits(300)
    skipped_dynamic_49 = svc_dynamic_oob.prepare_bootstrap_splits(49, safe_skip=True)

    # 검증 (Assert) — safe_skip=False에서는 N=0·N=49 포함 DatasetSplitExecutionError 즉시 전파
    assert skipped_zero is None
    assert skipped_purge is None
    assert dynamic_valid_splits is not None
    assert dynamic_valid_splits["metadata"]["min_oob_observations"] == 50
    assert int(np.min(dynamic_valid_splits["oob_counts"])) >= 50
    assert skipped_dynamic_49 is None

    with pytest.raises(DatasetSplitExecutionError):
        svc_small.prepare_bootstrap_splits(0, safe_skip=False)

    with pytest.raises(DatasetSplitExecutionError):
        svc_purge_infeasible.prepare_bootstrap_splits(50, safe_skip=False)

    with pytest.raises(DatasetSplitExecutionError):
        svc_dynamic_oob.prepare_bootstrap_splits(49, safe_skip=False)


@pytest.mark.parametrize(
    ("n_observations", "kwargs"),
    [
        pytest.param(True, {"safe_skip": True}, id="bool_n_observations"),
        pytest.param(100.5, {"safe_skip": True}, id="float_n_observations"),
        pytest.param(-1, {"safe_skip": True}, id="negative_boundary_n_observations"),
        pytest.param(100, {"for_post_hpo": 1, "safe_skip": True}, id="non_bool_for_post_hpo"),
        pytest.param(100, {"safe_skip": "yes"}, id="non_bool_safe_skip"),
    ],
)
def test_prepare_bootstrap_splits_invalid_inputs_always_fail_fast_even_with_safe_skip(
    n_observations: object,
    kwargs: dict,
) -> None:
    # 준비 (Arrange)
    svc = OverfitValidator(block_size=4, forecast_horizon=1, n_bootstraps=2)

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError):
        svc.prepare_bootstrap_splits(n_observations, **kwargs)  # type: ignore[arg-type]


# ==============================================================================
# D. OverfitValidator.evaluate_pbo (자동 Purge 갭 · 중복 제거 · 소표본 완화 · Fail-Fast)
# ==============================================================================
def test_evaluate_pbo_exact_purge_threshold_n16_vs_n15_and_deduplicate_tol() -> None:
    # 준비 (Arrange) — h=3(후보 purge_gap=2), S=4, 커스텀 스코어러(min_subblock=2):
    # 정확한 퍼지 수용 임계 N=4*(2+2)=16에서는 purge_gap=2가 유지(뒤에서 2번째 행 교란 제거 -> PBO=0.0,
    # 반례 purge_gap=0·1 -> PBO=1.0), 임계-1인 N=15에서는 purge_gap=0으로 하향(마지막 행 교란 포함 -> PBO=1.0)
    y_16, pred_16 = _make_boundary_perturbed_pbo_matrix(
        n_samples=16, perturbed_offset_from_block_end=2
    )
    y_15, pred_15 = _make_boundary_perturbed_pbo_matrix(
        n_samples=15, perturbed_offset_from_block_end=1
    )
    svc_dedup = OverfitValidator(
        pbo_n_subblocks=4,
        forecast_horizon=3,
        deduplicate_tol=1e-10,
    )
    svc_no_dedup = OverfitValidator(
        pbo_n_subblocks=4,
        forecast_horizon=3,
        deduplicate_tol=None,
    )

    # 실행 (Act)
    n16_dedup_report = svc_dedup.evaluate_pbo(
        y_16, pred_16, scorer=_mean_product_scorer
    )
    n16_no_dedup_report = svc_no_dedup.evaluate_pbo(
        y_16, pred_16, scorer=_mean_product_scorer
    )
    n16_unpurged_counterexample = evaluate_cscv_pbo_overfit(
        y_true=y_16,
        trial_predictions=pred_16,
        n_subblocks=4,
        scorer=_mean_product_scorer,
        forecast_horizon=3,
        purge_gap=0,
        deduplicate_tol=1e-10,
    )
    n16_gap1_counterexample = evaluate_cscv_pbo_overfit(
        y_true=y_16,
        trial_predictions=pred_16,
        n_subblocks=4,
        scorer=_mean_product_scorer,
        forecast_horizon=3,
        purge_gap=1,
        deduplicate_tol=1e-10,
    )
    n15_downgraded_report = svc_dedup.evaluate_pbo(
        y_15, pred_15, scorer=_mean_product_scorer
    )

    # 검증 (Assert)
    assert n16_dedup_report is not None
    assert n16_no_dedup_report is not None
    assert n16_dedup_report["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert n16_dedup_report["is_overfit"] is False
    assert n16_dedup_report["n_trials"] == 2
    assert n16_no_dedup_report["n_trials"] == 3
    assert n16_unpurged_counterexample["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert n16_gap1_counterexample["pbo"] == pytest.approx(1.0, abs=1e-12)

    assert n15_downgraded_report is not None
    assert n15_downgraded_report["n_subblocks"] == 4
    assert n15_downgraded_report["pbo"] == pytest.approx(1.0, abs=1e-12)


def test_evaluate_pbo_binds_custom_thresholds_and_nrmse_policy_into_report() -> None:
    # 준비 (Arrange) — (1) PBO=1/3 고정 시계열로 비기본 warning_pbo·max_pbo 판정 반전 검증
    y_band = np.ones(8, dtype=np.float64)
    pred_band = np.column_stack(
        [
            np.repeat([10.0, 5.0, 1.0, -3.0], repeats=2),
            np.zeros(8, dtype=np.float64),
        ]
    )
    svc_strict_pbo = OverfitValidator(
        pbo_n_subblocks=4, forecast_horizon=1, warning_pbo=0.10, max_pbo=0.30
    )
    svc_loose_pbo = OverfitValidator(
        pbo_n_subblocks=4, forecast_horizon=1, warning_pbo=0.40, max_pbo=0.70
    )

    # (2) 기본 스코어러(scorer=None, N=12, h=1, S=4):
    # Trial 0은 전 4블록 방향·순위 완벽(base=1.5)이나 블록 0·1만 10배 과대 스케일(NRMSE~=7.94),
    # Trial 1은 상수 예측(base=0.333, NRMSE~=0.82 < 1.0).
    # -> nrmse_weight=0.0 또는 nrmse_threshold=10.0이면 PBO=0.0,
    #    nrmse_weight=2.0 & nrmse_threshold=1.0이면 블록 0·1 역전으로 PBO=1/3 산출.
    base_block = np.array([-1.0, 0.5, 2.0], dtype=np.float64)
    y_nrmse = np.tile(base_block, 4)
    t0_nrmse = np.concatenate(
        [base_block * 10.0, base_block * 10.0, base_block, base_block]
    )
    t1_nrmse = np.full(12, 0.5, dtype=np.float64)
    pred_nrmse = np.column_stack([t0_nrmse, t1_nrmse])

    svc_nrmse_zero_w = OverfitValidator(
        pbo_n_subblocks=4, forecast_horizon=1, nrmse_weight=0.0, nrmse_threshold=1.0
    )
    svc_nrmse_active = OverfitValidator(
        pbo_n_subblocks=4, forecast_horizon=1, nrmse_weight=2.0, nrmse_threshold=1.0
    )
    svc_nrmse_high_th = OverfitValidator(
        pbo_n_subblocks=4, forecast_horizon=1, nrmse_weight=2.0, nrmse_threshold=10.0
    )

    # (3) 비기본 metric_weights 전달 검증: 블록 0·1은 A(MDA=+1.5, RankIC=-1.0) vs B(MDA=-1.0, RankIC=+1.5),
    # 블록 2·3은 A(+1.5, +1.5) vs B(-1.0, -1.0)
    # -> L1 전용(1.0, 0.0)이면 PBO=0.0, 기본(0.3, 0.7)이면 PBO=1/3, L2 전용(0.0, 1.0)이면 PBO=1.0(음수 로짓 포함)
    pos_block = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    y_weights = np.tile(pos_block, 4)
    trial_a = np.concatenate([pos_block[::-1], pos_block[::-1], pos_block, pos_block])
    trial_b = np.concatenate([-pos_block[::-1], -pos_block[::-1], -pos_block, -pos_block])
    pred_weights = np.column_stack([trial_a, trial_b])
    svc_l1_only = OverfitValidator(
        pbo_n_subblocks=4,
        forecast_horizon=1,
        metric_weights=Weights(layer_1_ml=1.0, layer_2_factor=0.0),
        nrmse_weight=0.0,
    )
    svc_default_weights = OverfitValidator(
        pbo_n_subblocks=4,
        forecast_horizon=1,
        metric_weights=Weights(layer_1_ml=0.30, layer_2_factor=0.70),
        nrmse_weight=0.0,
    )
    svc_l2_only = OverfitValidator(
        pbo_n_subblocks=4,
        forecast_horizon=1,
        metric_weights=Weights(layer_1_ml=0.0, layer_2_factor=1.0),
        nrmse_weight=0.0,
    )

    # (4) 상수 타깃 블록에서의 target_std 폴백 전달 검증: target_std=1.0이면 NRMSE 페널티로 PBO=1/3,
    # target_std=10.0이면 페널티 미발동으로 PBO=0.0
    y_const_target = np.ones(12, dtype=np.float64)
    t0_const = np.concatenate([np.full(6, 6.0), np.full(6, 1.0)])
    t1_const = np.tile(np.array([-0.1, 0.5, 0.5], dtype=np.float64), 4)
    pred_const = np.column_stack([t0_const, t1_const])

    # 실행 (Act)
    rep_strict = svc_strict_pbo.evaluate_pbo(y_band, pred_band, scorer=_mean_product_scorer)
    rep_loose = svc_loose_pbo.evaluate_pbo(y_band, pred_band, scorer=_mean_product_scorer)
    rep_zero_w = svc_nrmse_zero_w.evaluate_pbo(y_nrmse, pred_nrmse)
    rep_active = svc_nrmse_active.evaluate_pbo(y_nrmse, pred_nrmse)
    rep_high_th = svc_nrmse_high_th.evaluate_pbo(y_nrmse, pred_nrmse)
    rep_l1_only = svc_l1_only.evaluate_pbo(y_weights, pred_weights)
    rep_default_weights = svc_default_weights.evaluate_pbo(y_weights, pred_weights)
    rep_l2_only = svc_l2_only.evaluate_pbo(y_weights, pred_weights)
    rep_tstd_small = svc_nrmse_active.evaluate_pbo(y_const_target, pred_const, target_std=1.0)
    rep_tstd_large = svc_nrmse_active.evaluate_pbo(y_const_target, pred_const, target_std=10.0)

    # 검증 (Assert)
    assert rep_strict is not None and rep_loose is not None
    assert rep_strict["pbo"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rep_strict["warning_pbo"] == pytest.approx(0.10)
    assert rep_strict["max_pbo"] == pytest.approx(0.30)
    assert rep_strict["is_warning"] is True
    assert rep_strict["is_overfit"] is True
    assert rep_loose["warning_pbo"] == pytest.approx(0.40)
    assert rep_loose["max_pbo"] == pytest.approx(0.70)
    assert rep_loose["is_warning"] is False
    assert rep_loose["is_overfit"] is False

    assert rep_zero_w is not None and rep_active is not None and rep_high_th is not None
    assert rep_zero_w["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert rep_active["pbo"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rep_high_th["pbo"] == pytest.approx(0.0, abs=1e-12)

    assert rep_l1_only is not None and rep_default_weights is not None and rep_l2_only is not None
    assert rep_l1_only["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert rep_default_weights["pbo"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rep_l2_only["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert bool(np.any(rep_l2_only["logits"] < 0.0))

    assert rep_tstd_small is not None and rep_tstd_large is not None
    assert rep_tstd_small["pbo"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rep_tstd_large["pbo"] == pytest.approx(0.0, abs=1e-12)


def test_evaluate_pbo_safe_skip_valid_insufficient_trials_or_samples() -> None:
    # 준비 (Arrange) — 미달(K=1, 커스텀 N=6, 기본 h=2 N=20)과 정확 최소 경계(K=2, 커스텀 N=8, 기본 h=2 N=24) 대조
    svc_h1 = OverfitValidator(pbo_n_subblocks=4, forecast_horizon=1)
    svc_h2 = OverfitValidator(pbo_n_subblocks=4, forecast_horizon=2)
    y_valid = np.ones(16, dtype=np.float64)
    single_trial = np.ones((16, 1), dtype=np.float64)
    y_short = np.ones(6, dtype=np.float64)
    short_trials = np.ones((6, 2), dtype=np.float64)
    y_default_short = np.linspace(-0.02, 0.02, 20, dtype=np.float64)
    pred_default_short = np.column_stack([y_default_short, -y_default_short])

    y_exact_custom = np.ones(8, dtype=np.float64)
    pred_exact_custom = np.column_stack([np.full(8, 2.0), np.full(8, 1.0)])
    y_exact_default = np.linspace(-0.02, 0.02, 24, dtype=np.float64)
    pred_exact_default = np.column_stack([y_exact_default, -y_exact_default])

    # 실행 (Act)
    skipped_k1 = svc_h1.evaluate_pbo(
        y_valid, single_trial, scorer=_mean_product_scorer, safe_skip=True
    )
    skipped_custom_short = svc_h1.evaluate_pbo(
        y_short, short_trials, scorer=_mean_product_scorer, safe_skip=True
    )
    skipped_default_h2 = svc_h2.evaluate_pbo(
        y_default_short, pred_default_short, scorer=None, safe_skip=True
    )
    exact_custom_report = svc_h1.evaluate_pbo(
        y_exact_custom, pred_exact_custom, scorer=_mean_product_scorer, safe_skip=True
    )
    exact_default_report = svc_h2.evaluate_pbo(
        y_exact_default, pred_exact_default, scorer=None, safe_skip=True
    )

    # 검증 (Assert)
    assert skipped_k1 is None
    assert skipped_custom_short is None
    assert skipped_default_h2 is None
    assert exact_custom_report is not None
    assert exact_custom_report["n_trials"] == 2
    assert exact_custom_report["n_subblocks"] == 4
    assert exact_custom_report["pbo"] == pytest.approx(0.0, abs=1e-12)
    assert exact_default_report is not None
    assert exact_default_report["n_trials"] == 2
    assert exact_default_report["n_subblocks"] == 4

    with pytest.raises(ValueError, match="at least 2 trials"):
        svc_h1.evaluate_pbo(
            y_valid, single_trial, scorer=_mean_product_scorer, safe_skip=False
        )

    with pytest.raises(ValueError, match="insufficient"):
        svc_h1.evaluate_pbo(
            y_short, short_trials, scorer=_mean_product_scorer, safe_skip=False
        )

    with pytest.raises(ValueError, match="insufficient"):
        svc_h2.evaluate_pbo(
            y_default_short, pred_default_short, scorer=None, safe_skip=False
        )


def test_evaluate_pbo_corrupted_inputs_and_scorer_error_fail_fast_even_with_safe_skip() -> None:
    # 준비 (Arrange) — safe_skip=True에서도 절대 침묵하면 안 되는 정합성 위반·커스텀 스코어러 오류 케이스
    svc = OverfitValidator(pbo_n_subblocks=4, forecast_horizon=1)
    dates_a = pd.date_range("2025-01-01", periods=16, freq="B")
    dates_b = pd.date_range("2025-02-01", periods=16, freq="B")
    y_series = pd.Series(np.ones(16, dtype=np.float64), index=dates_a)
    misaligned_df = pd.DataFrame(np.ones((16, 2)), index=dates_b)
    y_valid = np.ones(16, dtype=np.float64)
    pred_valid = np.column_stack([np.ones(16), np.zeros(16)])
    pred_with_nan = pred_valid.copy()
    pred_with_nan[3, 0] = np.nan
    pred_with_inf = pred_valid.copy()
    pred_with_inf[2, 1] = np.inf

    def _broken_scorer(_yt: np.ndarray, _yp: np.ndarray) -> float:
        raise ValueError("custom scorer exploded")

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError, match="index"):
        svc.evaluate_pbo(y_series, misaligned_df, scorer=_mean_product_scorer, safe_skip=True)

    with pytest.raises(ValueError, match="finite"):
        svc.evaluate_pbo(y_valid, pred_with_nan, scorer=_mean_product_scorer, safe_skip=True)

    with pytest.raises(ValueError, match="finite"):
        svc.evaluate_pbo(y_valid, pred_with_inf, scorer=_mean_product_scorer, safe_skip=True)

    with pytest.raises(ValueError, match="2D"):
        svc.evaluate_pbo(y_valid, np.ones(16), scorer=_mean_product_scorer, safe_skip=True)

    with pytest.raises(ValueError, match="row count"):
        svc.evaluate_pbo(y_valid, np.ones((14, 2)), scorer=_mean_product_scorer, safe_skip=True)

    with pytest.raises(ValueError, match="target_std"):
        svc.evaluate_pbo(y_valid, pred_valid, target_std=0.0, safe_skip=True)

    with pytest.raises(ValueError, match="scorer"):
        svc.evaluate_pbo(y_valid, pred_valid, scorer="not_callable", safe_skip=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="safe_skip"):
        svc.evaluate_pbo(y_valid, pred_valid, safe_skip=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="custom scorer exploded"):
        svc.evaluate_pbo(y_valid, pred_valid, scorer=_broken_scorer, safe_skip=True)


# ==============================================================================
# E. OverfitValidator.evaluate_dsr 설정 바인딩 및 pred_std 주입 정합성
# ==============================================================================
def test_evaluate_dsr_binds_config_thresholds_and_pred_std_consistently() -> None:
    # 준비 (Arrange) — h=1, N=5 결정론적 시계열과 서로 다른 min_dsr_probability·외부 동결 pred_std
    y_true = np.array([0.04, 0.02, 0.03, -0.01, 0.05], dtype=np.float64)
    y_pred = np.array([0.02, 0.01, 0.04, -0.02, 0.06], dtype=np.float64)
    trial_sharpes = [1.0, 2.5, 4.0]
    frozen_std = 0.02

    svc_lenient = OverfitValidator(forecast_horizon=1, min_dsr_probability=0.50)
    svc_strict = OverfitValidator(forecast_horizon=1, min_dsr_probability=0.999)

    # 실행 (Act)
    rep_lenient = svc_lenient.evaluate_dsr(y_true, y_pred, trial_sharpes, pred_std=frozen_std)
    rep_strict = svc_strict.evaluate_dsr(y_true, y_pred, trial_sharpes, pred_std=frozen_std)
    rep_direct = evaluate_oof_dsr_overfit(
        y_true=y_true,
        y_pred=y_pred,
        trial_sharpes=trial_sharpes,
        forecast_horizon=1,
        min_dsr_probability=0.50,
        pred_std=frozen_std,
    )
    rep_no_frozen = svc_lenient.evaluate_dsr(y_true, y_pred, trial_sharpes, pred_std=None)

    # 검증 (Assert)
    assert rep_lenient == rep_direct
    assert rep_lenient["is_overfit"] is False
    assert rep_strict["is_overfit"] is True
    assert rep_lenient["dsr_probability"] == pytest.approx(rep_strict["dsr_probability"], abs=1e-12)
    assert rep_lenient["candidate_sharpe"] != pytest.approx(rep_no_frozen["candidate_sharpe"])


# ==============================================================================
# F. OverfitValidator.evaluate_candidate_dual_guard 단락 · Fail-Closed · 캐시 정규화
# ==============================================================================
def test_dual_guard_default_fail_closed_blocks_corrupted_masks_and_invalid_flags() -> None:
    # 준비 (Arrange) — 손상된 정수형 마스크와 소표본(OOB < 40) 마스크 구성
    y_true, candidate, baseline = _make_directional_toy_series(n_samples=120, seed=13)
    svc = OverfitValidator(block_size=4, forecast_horizon=1, n_bootstraps=3, random_state=3)

    int_dtype_splits = {
        "purged_oob_masks": np.ones((2, 120), dtype=np.int64),
        "n_samples": 120,
        "n_splits": 2,
    }
    small_oob_mask = np.zeros((2, 120), dtype=bool)
    small_oob_mask[:, :10] = True
    small_oob_splits = {
        "purged_oob_masks": small_oob_mask,
        "n_samples": 120,
        "n_splits": 2,
    }

    # 실행 & 검증 (Act & Assert) — 기본 skip_split_validation=False(Fail-Closed)에서 즉시 차단,
    # skip_split_validation=True 명시 시 소표본 마스크 검증 생략 통과 및 제어 플래그 3종 비불리언 차단
    with pytest.raises(ValueError, match="boolean mask"):
        svc.evaluate_candidate_dual_guard(
            y_true=y_true,
            candidate_predictions=candidate,
            run_dsr=False,
            bootstrap_splits=int_dtype_splits,
            baseline_predictions=baseline,
        )

    with pytest.raises(ValueError, match="below minimum required"):
        svc.evaluate_candidate_dual_guard(
            y_true=y_true,
            candidate_predictions=candidate,
            run_dsr=False,
            bootstrap_splits=small_oob_splits,
            baseline_predictions=baseline,
        )

    bypassed_result = svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=candidate,
        run_dsr=False,
        bootstrap_splits=small_oob_splits,
        baseline_predictions=baseline,
        skip_split_validation=True,
    )
    assert bypassed_result["bootstrap_report"] is not None
    assert bypassed_result["bootstrap_report"]["n_splits"] == 2

    with pytest.raises(ValueError, match="run_dsr"):
        svc.evaluate_candidate_dual_guard(
            y_true=y_true,
            candidate_predictions=candidate,
            trial_sharpes=[1.0],
            run_dsr=1,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="run_bootstrap"):
        svc.evaluate_candidate_dual_guard(
            y_true=y_true,
            candidate_predictions=candidate,
            trial_sharpes=[1.0],
            run_bootstrap=1,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="skip_split_validation"):
        svc.evaluate_candidate_dual_guard(
            y_true=y_true,
            candidate_predictions=candidate,
            trial_sharpes=[1.0],
            skip_split_validation="yes",  # type: ignore[arg-type]
        )


def test_dual_guard_short_circuits_bootstrap_when_dsr_detects_overfit() -> None:
    # 준비 (Arrange) — 높은 min_dsr_probability와 극단적 시행 샤프 분산으로 DSR 과적합 유도;
    # baseline_predictions·baseline_oob_scores를 모두 None으로 두어 부트스트랩 실행 시 ValueError가 나도록 배치
    y_true, candidate, _ = _make_directional_toy_series(n_samples=120, seed=17)
    svc = OverfitValidator(
        min_dsr_probability=0.9999,
        block_size=4,
        forecast_horizon=1,
        n_bootstraps=3,
        random_state=5,
    )
    splits = svc.prepare_bootstrap_splits(len(y_true))
    assert splits is not None

    # 실행 (Act)
    result = svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=-candidate,
        trial_sharpes=np.linspace(-10.0, 20.0, 30),
        bootstrap_splits=splits,
        baseline_predictions=None,
        baseline_oob_scores=None,
        run_dsr=True,
        run_bootstrap=True,
    )

    # 검증 (Assert) — DSR 과적합으로 부트스트랩을 단락 생략(예외 미발생, bootstrap_report is None)
    assert result["is_overfit"] is True
    assert result["dsr_is_overfit"] is True
    assert result["bootstrap_is_overfit"] is False
    assert result["dsr_report"] is not None
    assert result["bootstrap_report"] is None
    assert result["baseline_oob_scores"] is None


def test_dual_guard_runs_bootstrap_lazy_caches_baseline_and_normalizes_list_cache() -> None:
    # 준비 (Arrange) — 비기본 forecast_horizon=2 DSR 통과 후보 + 유효 Purged 분할 + 직접 코어 오라클 대조
    y_true, candidate, baseline = _make_directional_toy_series(n_samples=120, seed=23)
    svc = OverfitValidator(
        min_dsr_probability=0.50,
        block_size=4,
        forecast_horizon=2,
        n_bootstraps=4,
        min_oob_ci_lower=0.0,
        max_oob_loss_ratio=0.45,
        random_state=11,
    )
    splits = svc.prepare_bootstrap_splits(len(y_true))
    assert splits is not None

    # 실행 (Act) — 1차: 기준선 OOB 지연 산출 + 직접 코어 오라클 대조, 2차: list 캐시 주입, 3차/4차: 미실행 경로
    first_result = svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=candidate,
        trial_sharpes=[1.0],
        bootstrap_splits=splits,
        baseline_predictions=baseline,
        baseline_oob_scores=None,
        run_dsr=True,
        run_bootstrap=True,
    )
    direct_boot_oracle = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=candidate,
        baseline_predictions=baseline,
        bootstrap_splits=splits,
        forecast_horizon=svc.forecast_horizon,
        ci_alpha=svc.ci_alpha,
        min_oob_ci_lower=svc.min_oob_ci_lower,
        max_oob_loss_ratio=svc.max_oob_loss_ratio,
        metric_weights=svc.metric_weights,
        target_std=1.0,
        block_size=svc.block_size,
        n_bootstraps=svc.n_bootstraps,
        bootstrap_method=svc.bootstrap_method,
        random_state=svc.random_state,
    )
    other_horizon_oracle = evaluate_bootstrap_overfit(
        y_true=y_true,
        candidate_predictions=candidate,
        baseline_predictions=baseline,
        bootstrap_splits=splits,
        forecast_horizon=1,
        ci_alpha=svc.ci_alpha,
        min_oob_ci_lower=svc.min_oob_ci_lower,
        max_oob_loss_ratio=svc.max_oob_loss_ratio,
        metric_weights=svc.metric_weights,
        target_std=1.0,
        block_size=svc.block_size,
        n_bootstraps=svc.n_bootstraps,
        bootstrap_method=svc.bootstrap_method,
        random_state=svc.random_state,
    )
    cached_as_list = first_result["baseline_oob_scores"].tolist()  # type: ignore[union-attr]
    # 캐시 적중 시 baseline_predictions 전달 억제(None 치환) 증명을 위해 NaN 오염 기준선 동시 주입
    corrupted_baseline = pd.Series(
        np.full(len(y_true), np.nan, dtype=np.float64), index=y_true.index
    )
    second_result = svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=candidate,
        trial_sharpes=[1.0],
        bootstrap_splits=splits,
        baseline_predictions=corrupted_baseline,
        baseline_oob_scores=cached_as_list,  # type: ignore[arg-type]
        run_dsr=True,
        run_bootstrap=True,
        skip_split_validation=True,
    )
    no_boot_result = svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=candidate,
        trial_sharpes=[1.0],
        bootstrap_splits=splits,
        baseline_oob_scores=first_result["baseline_oob_scores"],
        run_dsr=True,
        run_bootstrap=False,
    )
    no_splits_result = svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=candidate,
        trial_sharpes=[1.0],
        bootstrap_splits=None,
        run_dsr=True,
        run_bootstrap=True,
    )

    # 검증 (Assert)
    assert first_result["dsr_is_overfit"] is False
    assert first_result["bootstrap_is_overfit"] is False
    assert first_result["is_overfit"] is False
    assert first_result["bootstrap_report"] is not None
    assert isinstance(first_result["baseline_oob_scores"], np.ndarray)
    assert first_result["baseline_oob_scores"].shape == (4,)
    np.testing.assert_allclose(
        first_result["bootstrap_report"]["oob_scores"],
        direct_boot_oracle["oob_scores"],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        first_result["baseline_oob_scores"],
        direct_boot_oracle["baseline_oob_scores"],
        atol=1e-12,
    )
    assert not np.allclose(
        first_result["baseline_oob_scores"],
        other_horizon_oracle["baseline_oob_scores"],
    )

    assert second_result["bootstrap_report"] is not None
    assert isinstance(second_result["baseline_oob_scores"], np.ndarray)
    np.testing.assert_allclose(
        second_result["baseline_oob_scores"],
        first_result["baseline_oob_scores"],
        atol=1e-12,
    )
    assert second_result["bootstrap_report"]["mean_oob_score"] == pytest.approx(
        first_result["bootstrap_report"]["mean_oob_score"], abs=1e-12
    )
    assert second_result["bootstrap_report"]["oob_loss_ratio"] == pytest.approx(
        first_result["bootstrap_report"]["oob_loss_ratio"], abs=1e-12
    )

    assert no_boot_result["is_overfit"] is False
    assert no_boot_result["bootstrap_report"] is None
    assert no_boot_result["baseline_oob_scores"] is first_result["baseline_oob_scores"]

    assert no_splits_result["is_overfit"] is False
    assert no_splits_result["dsr_is_overfit"] is False
    assert no_splits_result["bootstrap_report"] is None
    assert no_splits_result["baseline_oob_scores"] is None

    with pytest.raises(ValueError, match="target_std"):
        svc.evaluate_candidate_dual_guard(
            y_true=y_true,
            candidate_predictions=candidate,
            trial_sharpes=[1.0],
            bootstrap_splits=splits,
            baseline_predictions=baseline,
            target_std=0.0,
            run_dsr=True,
            run_bootstrap=True,
        )


def test_dual_guard_trial_sharpes_contract_and_bootstrap_only_overfit_verdict() -> None:
    # 준비 (Arrange) — DSR 통과 후 Bootstrap만 과적합(높은 min_oob_ci_lower) +
    # pred_std·ci_alpha·max_oob_loss_ratio·metric_weights 비기본 바인딩 전달 대조
    y_true, candidate, baseline = _make_directional_toy_series(n_samples=120, seed=29)
    strict_boot_svc = OverfitValidator(
        min_dsr_probability=0.50,
        block_size=4,
        forecast_horizon=1,
        n_bootstraps=4,
        ci_alpha=0.25,
        min_oob_ci_lower=10.0,
        random_state=9,
    )
    svc_l1_boot = OverfitValidator(
        block_size=4,
        forecast_horizon=1,
        n_bootstraps=4,
        ci_alpha=0.25,
        min_oob_ci_lower=-10.0,
        max_oob_loss_ratio=0.50,
        metric_weights=Weights(layer_1_ml=1.0, layer_2_factor=0.0),
        random_state=9,
    )
    svc_l2_boot = OverfitValidator(
        block_size=4,
        forecast_horizon=1,
        n_bootstraps=4,
        ci_alpha=0.25,
        min_oob_ci_lower=-10.0,
        max_oob_loss_ratio=0.50,
        metric_weights=Weights(layer_1_ml=0.0, layer_2_factor=1.0),
        random_state=9,
    )
    svc_loss_strict = OverfitValidator(
        block_size=4,
        forecast_horizon=1,
        n_bootstraps=4,
        ci_alpha=0.25,
        min_oob_ci_lower=-10.0,
        max_oob_loss_ratio=0.10,
        random_state=9,
    )
    svc_loss_loose = OverfitValidator(
        block_size=4,
        forecast_horizon=1,
        n_bootstraps=4,
        ci_alpha=0.25,
        min_oob_ci_lower=-10.0,
        max_oob_loss_ratio=0.50,
        random_state=9,
    )
    splits = strict_boot_svc.prepare_bootstrap_splits(len(y_true))
    assert splits is not None

    # 실행 (Act) — (1) run_dsr=False + 분산이 살아있는 비포화 예측(baseline)으로 ci_alpha=0.25 실분위수 검증,
    # (2) pred_std 유무 DSR 차이, (3) max_oob_loss_ratio 임계 반전(열위율 0.25 vs 0.10/0.50), (4) metric_weights 차이
    boot_only_result = strict_boot_svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=baseline,
        trial_sharpes=None,
        bootstrap_splits=splits,
        baseline_predictions=candidate,
        run_dsr=False,
        run_bootstrap=True,
    )
    dsr_default_std = strict_boot_svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=candidate,
        trial_sharpes=[1.0],
        pred_std=None,
        run_dsr=True,
        run_bootstrap=False,
    )
    dsr_frozen_std = strict_boot_svc.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=candidate,
        trial_sharpes=[1.0],
        pred_std=0.005,
        run_dsr=True,
        run_bootstrap=False,
    )

    noisy_oob = boot_only_result["bootstrap_report"]["oob_scores"]  # type: ignore[index]
    # 4개 분할 중 정확히 1개(25%)만 기준선이 우위이도록 기준선 캐시 구성
    crafted_baseline_scores = noisy_oob.copy()
    crafted_baseline_scores[0] = noisy_oob[0] + 0.5
    crafted_baseline_scores[1:] = noisy_oob[1:] - 0.5

    l1_boot_res = svc_l1_boot.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=baseline,
        bootstrap_splits=splits,
        baseline_oob_scores=crafted_baseline_scores,
        run_dsr=False,
        run_bootstrap=True,
    )
    l2_boot_res = svc_l2_boot.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=baseline,
        bootstrap_splits=splits,
        baseline_oob_scores=crafted_baseline_scores,
        run_dsr=False,
        run_bootstrap=True,
    )
    loss_strict_res = svc_loss_strict.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=baseline,
        bootstrap_splits=splits,
        baseline_oob_scores=crafted_baseline_scores,
        run_dsr=False,
        run_bootstrap=True,
    )
    loss_loose_res = svc_loss_loose.evaluate_candidate_dual_guard(
        y_true=y_true,
        candidate_predictions=baseline,
        bootstrap_splits=splits,
        baseline_oob_scores=crafted_baseline_scores,
        run_dsr=False,
        run_bootstrap=True,
    )

    # 검증 (Assert)
    q_25 = float(np.quantile(noisy_oob, 0.25))
    q_10 = float(np.quantile(noisy_oob, 0.10))
    assert q_25 != pytest.approx(q_10, abs=1e-9)
    assert boot_only_result["dsr_report"] is None
    assert boot_only_result["dsr_is_overfit"] is False
    assert boot_only_result["bootstrap_report"] is not None
    assert boot_only_result["bootstrap_report"]["ci_alpha"] == pytest.approx(0.25)
    assert boot_only_result["bootstrap_report"]["oob_ci_lower"] == pytest.approx(
        q_25, abs=1e-12
    )
    assert boot_only_result["bootstrap_report"]["oob_ci_lower"] != pytest.approx(
        q_10, abs=1e-9
    )
    assert boot_only_result["bootstrap_is_overfit"] is True
    assert boot_only_result["is_overfit"] is True

    assert dsr_default_std["dsr_report"] is not None
    assert dsr_frozen_std["dsr_report"] is not None
    assert dsr_frozen_std["dsr_report"]["candidate_sharpe"] != pytest.approx(
        dsr_default_std["dsr_report"]["candidate_sharpe"]
    )
    assert dsr_frozen_std["dsr_report"] == strict_boot_svc.evaluate_dsr(
        y_true, candidate, [1.0], pred_std=0.005
    )

    assert l1_boot_res["bootstrap_report"] is not None
    assert l2_boot_res["bootstrap_report"] is not None
    assert l1_boot_res["bootstrap_report"]["mean_oob_score"] != pytest.approx(
        l2_boot_res["bootstrap_report"]["mean_oob_score"]
    )

    assert loss_strict_res["bootstrap_report"] is not None
    assert loss_strict_res["bootstrap_report"]["oob_loss_ratio"] == pytest.approx(
        0.25, abs=1e-12
    )
    assert loss_strict_res["bootstrap_is_overfit"] is True
    assert loss_loose_res["bootstrap_is_overfit"] is False

    with pytest.raises(ValueError, match="trial_sharpes must be provided"):
        strict_boot_svc.evaluate_candidate_dual_guard(
            y_true=y_true,
            candidate_predictions=candidate,
            trial_sharpes=None,
            run_dsr=True,
        )


# ==============================================================================
# G. _validation OverflowError -> ValueError 전환 & overfit 패키지 파사드 공개 API
# ==============================================================================
def test_public_overfit_apis_convert_huge_integer_overflow_to_value_error() -> None:
    # 준비 (Arrange) — float 변환 시 OverflowError를 유발하는 초대형 정수 10**400
    huge_int = 10**400
    y_small = np.array([0.01, 0.02, 0.03, 0.04, 0.05], dtype=np.float64)
    p_small = np.ones(5, dtype=np.float64)
    pbo_y = np.ones(8, dtype=np.float64)
    pbo_pred = np.column_stack([np.ones(8), np.zeros(8)])

    # 실행 & 검증 (Act & Assert) — validate_finite_float 및 validate_pbo_thresholds 경로 모두 OverflowError 원인 보존
    with pytest.raises(ValueError) as svc_float_exc:
        OverfitValidator(min_dsr_probability=huge_int)  # type: ignore[arg-type]
    assert isinstance(svc_float_exc.value.__cause__, OverflowError)

    with pytest.raises(ValueError) as svc_pbo_exc:
        OverfitValidator(max_pbo=huge_int)  # type: ignore[arg-type]
    assert isinstance(svc_pbo_exc.value.__cause__, OverflowError)

    with pytest.raises(ValueError) as pbo_exc:
        evaluate_cscv_pbo_overfit(
            y_true=pbo_y,
            trial_predictions=pbo_pred,
            n_subblocks=4,
            max_pbo=huge_int,  # type: ignore[arg-type]
            scorer=_mean_product_scorer,
        )
    assert isinstance(pbo_exc.value.__cause__, OverflowError)

    with pytest.raises(ValueError) as dsr_exc:
        evaluate_oof_dsr_overfit(
            y_true=y_small,
            y_pred=p_small,
            trial_sharpes=[1.0],
            forecast_horizon=1,
            min_dsr_probability=huge_int,  # type: ignore[arg-type]
        )
    assert isinstance(dsr_exc.value.__cause__, OverflowError)

    with pytest.raises(ValueError) as boot_exc:
        evaluate_bootstrap_overfit(
            y_true=y_small,
            candidate_predictions=p_small,
            baseline_predictions=p_small,
            forecast_horizon=1,
            min_oob_ci_lower=huge_int,  # type: ignore[arg-type]
            scorer=_mean_product_scorer,
        )
    assert isinstance(boot_exc.value.__cause__, OverflowError)


# ==============================================================================
# H. metrics.to_position_weights 공개 API 손계산 · 폴백 · 별칭
# ==============================================================================
def test_to_position_weights_hand_calculated_oracle_fallbacks_and_alias() -> None:
    # 준비 (Arrange) — 4개 숫자 손계산 입력: mean=0, sum_sq=10 -> ddof=1 표본 std = sqrt(10 / 3)
    y_pred = np.array([-2.0, -1.0, 1.0, 2.0], dtype=np.float64)
    expected_sample_std = math.sqrt(10.0 / 3.0)
    frozen_std = 2.0

    # 실행 (Act)
    w_sample = metrics.to_position_weights(y_pred)
    w_frozen = metrics.to_position_weights(y_pred, pred_std=frozen_std)
    w_invalid_std_fallback = metrics.to_position_weights(y_pred, pred_std=0.0)
    w_inf_std_fallback = metrics.to_position_weights(y_pred, pred_std=float("inf"))
    w_const_pos = metrics.to_position_weights(np.array([0.5, 0.5, 0.5], dtype=np.float64))
    w_tiny_var = metrics.to_position_weights(
        np.array([1e-12, 2e-12, 3e-12], dtype=np.float64)
    )
    w_const_zero = metrics.to_position_weights(np.array([0.0, 0.0], dtype=np.float64))
    w_single_no_std = metrics.to_position_weights(np.array([-0.3], dtype=np.float64))
    w_single_frozen = metrics.to_position_weights(
        np.array([-0.3], dtype=np.float64), pred_std=0.3
    )
    w_empty = metrics.to_position_weights(np.empty(0, dtype=np.float64))

    # 검증 (Assert)
    np.testing.assert_allclose(w_sample, np.tanh(y_pred / expected_sample_std), atol=1e-12)
    np.testing.assert_allclose(
        w_frozen, np.tanh(np.array([-1.0, -0.5, 0.5, 1.0])), atol=1e-12
    )
    np.testing.assert_allclose(w_invalid_std_fallback, w_sample, atol=1e-12)
    np.testing.assert_allclose(w_inf_std_fallback, w_sample, atol=1e-12)
    assert not np.allclose(w_sample, w_frozen)

    np.testing.assert_allclose(w_const_pos, np.array([1.0, 1.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(w_tiny_var, np.array([1.0, 1.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(w_const_zero, np.array([0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(w_single_no_std, np.array([-1.0]), atol=1e-12)
    np.testing.assert_allclose(w_single_frozen, np.array([math.tanh(-1.0)]), atol=1e-12)

    assert w_empty.shape == (0,)
    assert w_empty.dtype == np.float64
    assert metrics._to_position_weights is metrics.to_position_weights


# ==============================================================================
# I. criteria.OverfitGate SSOT 정합성 & D-12 경량 임포트 · 순환 참조 부재 불변식
# ==============================================================================
def test_overfit_gate_and_build_evaluation_gates_match_validation_ssot() -> None:
    # 준비 (Arrange) — 단독 EvaluationConfig(overfit_gate.min_dsr=None, max_pbo=None)
    standalone_eval_cfg = EvaluationConfig()

    # 실행 (Act)
    default_gate = OverfitGate()
    built_gates = build_evaluation_gates(standalone_eval_cfg)

    # 검증 (Assert)
    assert standalone_eval_cfg.overfit_gate.min_dsr is None
    assert standalone_eval_cfg.overfit_gate.max_pbo is None
    assert default_gate.min_dsr == pytest.approx(DEFAULT_MIN_DSR_PROBABILITY)
    assert default_gate.max_pbo == pytest.approx(DEFAULT_MAX_PBO)
    assert built_gates["overfit_gate"].min_dsr == pytest.approx(DEFAULT_MIN_DSR_PROBABILITY)
    assert built_gates["overfit_gate"].max_pbo == pytest.approx(DEFAULT_MAX_PBO)


def test_validation_schema_lightweight_import_and_criteria_overfit_acyclic_in_subprocess() -> None:
    # 준비 (Arrange) — 클린 파이썬 서브프로세스 1회 실행으로 D-12 경량 임포트 및 criteria→overfit 비순환 검증
    core_dir = Path(__file__).resolve().parents[3]
    check_script = (
        "import sys\n"
        "import src.config.schemas.model.validation as validation\n"
        "heavy_modules = ('numpy', 'pandas', 'scipy', 'torch')\n"
        "loaded_heavy = [m for m in heavy_modules if m in sys.modules]\n"
        "assert not loaded_heavy, f'Unexpected heavy modules loaded: {loaded_heavy}'\n"
        "import src.model.evaluation.criteria as criteria\n"
        "gate = criteria.OverfitGate()\n"
        "assert 'src.model.optimization.overfit' not in sys.modules\n"
        "assert gate.min_dsr == validation.DEFAULT_MIN_DSR_PROBABILITY\n"
        "import src.model.optimization.overfit as overfit\n"
        "assert overfit.OverfitValidator().max_pbo == validation.DEFAULT_MAX_PBO\n"
    )
    subprocess_env = {**os.environ, "PYTHONPATH": str(core_dir)}

    # 실행 (Act)
    completed = subprocess.run(
        [sys.executable, "-c", check_script],
        env=subprocess_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    # 검증 (Assert)
    assert completed.returncode == 0, (
        f"Lightweight/acyclic import check failed:\n"
        f"stdout={completed.stdout}\nstderr={completed.stderr}"
    )


# ==============================================================================
# J. walk_forward_optimizer.compute_decay_sample_weights 공개 API
# ==============================================================================
def test_compute_decay_sample_weights_oracle_edge_cases_and_alias() -> None:
    # 준비 (Arrange) — 5행, 반감기 2일 손계산 오라클: raw = [2^-2, 2^-1.5, 2^-1, 2^-0.5, 1.0]
    expected_raw = np.array(
        [0.25, 2.0 ** (-1.5), 0.5, 2.0 ** (-0.5), 1.0],
        dtype=np.float64,
    )
    expected_normalized = expected_raw / float(np.mean(expected_raw))

    # 실행 (Act)
    weights_5 = compute_decay_sample_weights(n_samples=5, half_life_days=2.0)
    weights_single = compute_decay_sample_weights(n_samples=1, half_life_days=10.0)
    weights_tiny_hl = compute_decay_sample_weights(n_samples=5, half_life_days=1e-310)

    # 검증 (Assert) — 손계산 일치, 반감기 비율 2.0, 평균 1.0 정규화, 단일 행·극소 반감기 유한성 및 별칭
    assert weights_5.dtype == np.float64
    assert weights_5.shape == (5,)
    np.testing.assert_allclose(weights_5, expected_normalized, atol=1e-12)
    assert float(weights_5[-1] / weights_5[-3]) == pytest.approx(2.0, rel=1e-12)
    assert float(np.mean(weights_5)) == pytest.approx(1.0, abs=1e-12)
    assert bool(np.all(np.diff(weights_5) > 0.0))

    np.testing.assert_allclose(weights_single, np.array([1.0]), atol=1e-12)

    assert bool(np.all(np.isfinite(weights_tiny_hl)))
    assert float(np.mean(weights_tiny_hl)) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        weights_tiny_hl, np.array([0.0, 0.0, 0.0, 0.0, 5.0]), atol=1e-12
    )
    assert _compute_decay_sample_weights is compute_decay_sample_weights


@pytest.mark.parametrize(
    ("n_samples", "half_life_days", "expect_overflow_cause"),
    [
        pytest.param(0, 10.0, False, id="zero_samples"),
        pytest.param(True, 10.0, False, id="bool_samples"),
        pytest.param(5.5, 10.0, False, id="float_samples"),
        pytest.param(5, 0.0, False, id="zero_half_life"),
        pytest.param(5, True, False, id="bool_half_life"),
        pytest.param(5, "10.0", False, id="str_half_life"),
        pytest.param(5, float("nan"), False, id="nan_half_life"),
        pytest.param(5, 10**400, True, id="overflow_int_half_life"),
    ],
)
def test_compute_decay_sample_weights_rejects_invalid_inputs(
    n_samples: object,
    half_life_days: object,
    expect_overflow_cause: bool,
) -> None:
    # 준비 (Arrange) — n_samples 및 half_life_days 동등 분할 대표 무효 입력

    # 실행 & 검증 (Act & Assert)
    with pytest.raises(ValueError) as exc_info:
        compute_decay_sample_weights(n_samples, half_life_days)  # type: ignore[arg-type]
    if expect_overflow_cause:
        assert isinstance(exc_info.value.__cause__, OverflowError)
