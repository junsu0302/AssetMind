"""src.config.schemas.model 및 ConfigManager.model 도메인 불변식 단위 테스트."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import load_config
from src.config.schemas.config import ConfigManager
from src.config.schemas.global_config import GlobalConfig
from src.config.schemas.model import (
    ChampionFallbackConfig,
    DsrConfig,
    EnsembleSearchConfig,
    EvaluationConfig,
    EvaluationWeightsConfig,
    FinanceGateConfig,
    MLValidityGateConfig,
    ModelConfig,
    OptimizationConfig,
    OverfitGateConfig,
    PboConfig,
    PostHpoSelectionConfig,
    SingleHpoConfig,
    SoftPenaltyConfig,
    StatisticalGateConfig,
    ValidationConfig,
)

# ==============================================================================
# Constants
# ==============================================================================
FORBIDDEN_HEAVY_ML_MODULES: frozenset[str] = frozenset(
    {"numpy", "pandas", "scipy", "optuna", "torch", "sklearn"}
)


# ==============================================================================
# 1. Validation · Evaluation · Optimization 도메인 불변식
# ==============================================================================
def test_pbo_config_enforces_even_subblocks_and_strict_warning_order() -> None:
    # 준비 (Arrange) — 기본값(6), 짝수 경계(4·16), 범위 외 짝수(2·18), 홀수(5), 경고>=상한 경계/역전 입력
    valid_even_counts = (4, 6, 16)

    # 실행 (Act)
    default_cfg = PboConfig()
    valid_configs = [PboConfig(n_subblocks=count) for count in valid_even_counts]
    ordered_cfg = PboConfig(warning_pbo=0.20, max_pbo=0.45)

    with pytest.raises(ValidationError) as exc_odd:
        PboConfig(n_subblocks=5)
    with pytest.raises(ValidationError) as exc_below_min:
        PboConfig(n_subblocks=2)
    with pytest.raises(ValidationError) as exc_above_max:
        PboConfig(n_subblocks=18)
    with pytest.raises(ValidationError) as exc_equal:
        PboConfig(warning_pbo=0.50, max_pbo=0.50)
    with pytest.raises(ValidationError) as exc_inverted:
        PboConfig(warning_pbo=0.60, max_pbo=0.50)

    # 검증 (Assert)
    assert default_cfg.n_subblocks == 6
    assert default_cfg.warning_pbo == pytest.approx(0.30)
    assert default_cfg.max_pbo == pytest.approx(0.50)
    assert [cfg.n_subblocks for cfg in valid_configs] == [4, 6, 16]
    assert ordered_cfg.warning_pbo == pytest.approx(0.20)
    assert ordered_cfg.max_pbo == pytest.approx(0.45)
    assert "짝수" in str(exc_odd.value)
    assert exc_below_min.value.errors()[0]["loc"] == ("n_subblocks",)
    assert exc_below_min.value.errors()[0]["type"] == "greater_than_equal"
    assert exc_above_max.value.errors()[0]["loc"] == ("n_subblocks",)
    assert exc_above_max.value.errors()[0]["type"] == "less_than_equal"
    assert "max_pbo" in str(exc_equal.value)
    assert "max_pbo" in str(exc_inverted.value)


def test_post_hpo_selection_config_enforces_auto_retry_defaults_and_ratio_bounds() -> None:
    # 준비 (Arrange) — 기본 Auto-Retry 설정, [0.1, 1.0] 양끝 경계, 범위 외 대표값(0.09, 1.01)
    # 실행 (Act)
    default_cfg = PostHpoSelectionConfig()
    lower_bound_cfg = PostHpoSelectionConfig(
        enable_pbo_auto_retry=False,
        retry_n_trials_ratio=0.1,
    )
    upper_bound_cfg = PostHpoSelectionConfig(retry_n_trials_ratio=1.0)

    with pytest.raises(ValidationError) as exc_below_min:
        PostHpoSelectionConfig(retry_n_trials_ratio=0.09)
    with pytest.raises(ValidationError) as exc_above_max:
        PostHpoSelectionConfig(retry_n_trials_ratio=1.01)

    # 검증 (Assert)
    assert default_cfg.enable_pbo_auto_retry is True
    assert default_cfg.retry_n_trials_ratio == pytest.approx(0.5)
    assert lower_bound_cfg.enable_pbo_auto_retry is False
    assert lower_bound_cfg.retry_n_trials_ratio == pytest.approx(0.1)
    assert upper_bound_cfg.retry_n_trials_ratio == pytest.approx(1.0)
    assert exc_below_min.value.errors()[0]["loc"] == ("retry_n_trials_ratio",)
    assert exc_below_min.value.errors()[0]["type"] == "greater_than_equal"
    assert exc_above_max.value.errors()[0]["loc"] == ("retry_n_trials_ratio",)
    assert exc_above_max.value.errors()[0]["type"] == "less_than_equal"


def test_statistical_gate_config_enforces_holdout_default_equality_and_order() -> None:
    # 준비 (Arrange) — 기본 이원 기준(1.96/1.32), 동치 경계(1.32==1.32, 0.0==0.0), 역전 2종(명시·기본값 충돌)
    # 실행 (Act)
    default_gate = StatisticalGateConfig()
    equal_gate = StatisticalGateConfig(
        min_factor_tstat=1.32,
        min_holdout_factor_tstat=1.32,
    )
    zero_gate = StatisticalGateConfig(
        min_factor_tstat=0.0,
        min_holdout_factor_tstat=0.0,
    )

    with pytest.raises(ValidationError) as exc_explicit_inv:
        StatisticalGateConfig(
            min_factor_tstat=1.32,
            min_holdout_factor_tstat=1.33,
        )
    with pytest.raises(ValidationError) as exc_default_holdout_inv:
        StatisticalGateConfig(min_factor_tstat=1.00)

    # 검증 (Assert)
    assert default_gate.min_factor_tstat == pytest.approx(1.96)
    assert default_gate.min_holdout_factor_tstat == pytest.approx(1.32)
    assert equal_gate.min_factor_tstat == pytest.approx(1.32)
    assert equal_gate.min_holdout_factor_tstat == pytest.approx(1.32)
    assert zero_gate.min_factor_tstat == pytest.approx(0.0)
    assert zero_gate.min_holdout_factor_tstat == pytest.approx(0.0)
    assert "min_factor_tstat" in str(exc_explicit_inv.value)
    assert "min_factor_tstat" in str(exc_default_holdout_inv.value)


def test_overfit_gate_and_champion_fallback_defaults_and_static_cap_compat() -> None:
    # 준비 (Arrange) — 동적 캡 기본값(None), 명시 정적 캡 하위 호환(0.85·1.0), 비양수(0.0) 차단, Fail-Closed 폴백 기본값
    # 실행 (Act)
    default_overfit = OverfitGateConfig()
    legacy_cap_overfit = OverfitGateConfig(max_score_lower_bound=0.85)
    upper_cap_overfit = OverfitGateConfig(max_score_lower_bound=1.0)
    default_fallback = ChampionFallbackConfig()
    opt_in_fallback = ChampionFallbackConfig(allow_fallback=True)

    with pytest.raises(ValidationError) as exc_zero_cap:
        OverfitGateConfig(max_score_lower_bound=0.0)
    with pytest.raises(ValidationError) as exc_above_cap:
        OverfitGateConfig(max_score_lower_bound=1.01)

    # 검증 (Assert)
    assert default_overfit.max_score_lower_bound is None
    assert legacy_cap_overfit.max_score_lower_bound == pytest.approx(0.85)
    assert upper_cap_overfit.max_score_lower_bound == pytest.approx(1.0)
    assert exc_zero_cap.value.errors()[0]["loc"] == ("max_score_lower_bound",)
    assert exc_zero_cap.value.errors()[0]["type"] == "greater_than"
    assert exc_above_cap.value.errors()[0]["loc"] == ("max_score_lower_bound",)
    assert exc_above_cap.value.errors()[0]["type"] == "less_than_equal"
    assert default_fallback.allow_fallback is False
    assert opt_in_fallback.allow_fallback is True


def test_evaluation_weights_config_requires_positive_weight_sum() -> None:
    # 준비 (Arrange) — 기본 양수 조합, 각 단일 계층 0 경계 허용 조합(대칭), 양 계층 0 퇴화 조합
    # 실행 (Act)
    default_weights = EvaluationWeightsConfig()
    factor_only_weights = EvaluationWeightsConfig(layer_1_ml=0.0, layer_2_factor=1.0)
    ml_only_weights = EvaluationWeightsConfig(layer_1_ml=1.0, layer_2_factor=0.0)

    with pytest.raises(ValidationError) as exc_zero_sum:
        EvaluationWeightsConfig(layer_1_ml=0.0, layer_2_factor=0.0)

    # 검증 (Assert)
    assert default_weights.layer_1_ml + default_weights.layer_2_factor == pytest.approx(1.0)
    assert factor_only_weights.layer_1_ml == pytest.approx(0.0)
    assert factor_only_weights.layer_2_factor == pytest.approx(1.0)
    assert ml_only_weights.layer_1_ml == pytest.approx(1.0)
    assert ml_only_weights.layer_2_factor == pytest.approx(0.0)
    assert "0보다 커야" in str(exc_zero_sum.value)


def test_single_hpo_config_enforces_n_jobs_and_patience_contract() -> None:
    # 준비 (Arrange) — 유효 워커(-1, 2) 및 조기종료 경계(None, 0), 무효 워커(0, -2)
    # 실행 (Act)
    all_cores = SingleHpoConfig(n_jobs=-1, patience=None)
    two_workers = SingleHpoConfig(n_jobs=2, patience=0)

    with pytest.raises(ValidationError) as exc_zero_jobs:
        SingleHpoConfig(n_jobs=0)
    with pytest.raises(ValidationError) as exc_below_min_jobs:
        SingleHpoConfig(n_jobs=-2)

    # 검증 (Assert)
    assert all_cores.n_jobs == -1
    assert all_cores.patience is None
    assert two_workers.n_jobs == 2
    assert two_workers.patience == 0
    assert "0일 수 없습니다" in str(exc_zero_jobs.value)
    assert exc_below_min_jobs.value.errors()[0]["loc"] == ("n_jobs",)
    assert exc_below_min_jobs.value.errors()[0]["type"] == "greater_than_equal"


# ==============================================================================
# 2. ModelConfig 교차 도메인 SSOT 자동 상속 · 드리프트 차단 · 게이트 역전 차단
# ==============================================================================
def test_model_config_inherits_omitted_ssot_thresholds_without_mutating_inputs() -> None:
    # 준비 (Arrange) — 커스텀 원천 SSOT 값(OOF 2.20 vs Holdout 1.50 분리 포함)과 임계치 생략(None) 하위 설정
    validation_cfg = ValidationConfig(
        dsr=DsrConfig(min_probability=0.85),
        pbo=PboConfig(warning_pbo=0.25, max_pbo=0.40),
    )
    eval_input = EvaluationConfig(
        ml_validity_gate=MLValidityGateConfig(max_rmse_ratio=0.90),
        finance_gate=FinanceGateConfig(max_mdd=0.25),
        statistical_gate=StatisticalGateConfig(
            min_factor_tstat=2.20,
            min_holdout_factor_tstat=1.50,
        ),
        overfit_gate=OverfitGateConfig(max_rir=1.15),
    )
    opt_input = OptimizationConfig(soft_penalty=SoftPenaltyConfig())

    # 실행 (Act)
    default_model = ModelConfig()
    custom_model = ModelConfig(
        validation=validation_cfg,
        evaluation=eval_input,
        optimization=opt_input,
    )

    # 검증 (Assert) — 기본값·커스텀 원천 모두 SSOT 자동 상속(tstat <- Holdout 기준) 및 호출자 원본 불변성 유지
    assert default_model.evaluation.overfit_gate.min_dsr == pytest.approx(0.80)
    assert default_model.evaluation.overfit_gate.max_pbo == pytest.approx(0.50)
    assert default_model.evaluation.overfit_gate.max_score_lower_bound is None
    assert default_model.evaluation.champion_fallback.allow_fallback is False
    assert default_model.optimization.soft_penalty.nrmse_weight == pytest.approx(0.50)
    assert default_model.optimization.soft_penalty.rir_threshold == pytest.approx(1.25)
    assert default_model.optimization.soft_penalty.mdd_threshold == pytest.approx(0.30)
    assert default_model.optimization.soft_penalty.nrmse_threshold == pytest.approx(1.00)
    assert default_model.optimization.soft_penalty.tstat_threshold == pytest.approx(1.32)

    assert custom_model.evaluation.overfit_gate.min_dsr == pytest.approx(0.85)
    assert custom_model.evaluation.overfit_gate.max_pbo == pytest.approx(0.40)
    assert custom_model.optimization.soft_penalty.rir_threshold == pytest.approx(1.15)
    assert custom_model.optimization.soft_penalty.mdd_threshold == pytest.approx(0.25)
    assert custom_model.optimization.soft_penalty.nrmse_threshold == pytest.approx(0.90)
    assert custom_model.optimization.soft_penalty.tstat_threshold == pytest.approx(1.50)

    assert custom_model.evaluation is not eval_input
    assert custom_model.optimization is not opt_input
    assert eval_input.overfit_gate.min_dsr is None
    assert eval_input.overfit_gate.max_pbo is None
    assert opt_input.soft_penalty.rir_threshold is None
    assert opt_input.soft_penalty.mdd_threshold is None
    assert opt_input.soft_penalty.nrmse_threshold is None
    assert opt_input.soft_penalty.tstat_threshold is None


def test_model_config_overfit_gate_accepts_matching_ssot_and_blocks_drift() -> None:
    # 준비 (Arrange) — SSOT 완전 일치(1e-12 허용오차 내 포함), 부분 생략, 허용오차 초과 드리프트 입력
    validation_cfg = ValidationConfig(
        dsr=DsrConfig(min_probability=0.85),
        pbo=PboConfig(warning_pbo=0.25, max_pbo=0.40),
    )
    matching_eval = EvaluationConfig(
        overfit_gate=OverfitGateConfig(min_dsr=0.85 + 5e-13, max_pbo=0.40)
    )
    partial_eval = EvaluationConfig(
        overfit_gate=OverfitGateConfig(min_dsr=0.85, max_pbo=None)
    )

    # 실행 (Act)
    matched_model = ModelConfig(validation=validation_cfg, evaluation=matching_eval)
    partial_model = ModelConfig(validation=validation_cfg, evaluation=partial_eval)

    with pytest.raises(ValidationError) as exc_dsr_drift:
        ModelConfig(
            validation=validation_cfg,
            evaluation=EvaluationConfig(
                overfit_gate=OverfitGateConfig(min_dsr=0.85 + 2e-12, max_pbo=0.40)
            ),
        )
    with pytest.raises(ValidationError) as exc_pbo_drift:
        ModelConfig(
            validation=validation_cfg,
            evaluation=EvaluationConfig(
                overfit_gate=OverfitGateConfig(min_dsr=0.85, max_pbo=0.35)
            ),
        )

    # 검증 (Assert) — 전부 명시·일치 시 객체 재사용(불필요 복사 없음), 드리프트 즉시 차단
    assert matched_model.evaluation is matching_eval
    assert matched_model.evaluation.overfit_gate is matching_eval.overfit_gate
    assert partial_model.evaluation is not partial_eval
    assert partial_model.evaluation.overfit_gate.min_dsr == pytest.approx(0.85)
    assert partial_model.evaluation.overfit_gate.max_pbo == pytest.approx(0.40)
    assert "validation.dsr.min_probability" in str(exc_dsr_drift.value)
    assert "validation.pbo.max_pbo" in str(exc_pbo_drift.value)


def test_model_config_soft_penalty_allows_stricter_or_equal_thresholds_and_blocks_inversions() -> None:
    # 준비 (Arrange) — 4종 게이트 동치(객체 재사용), 엄격 페널티(tstat=1.80: Holdout 1.32 초과·OOF 1.96 미만),
    # 부분 상속, falsy 0.0 경계, 4종 게이트 역전 입력
    equal_opt = OptimizationConfig(
        soft_penalty=SoftPenaltyConfig(
            rir_threshold=1.25,
            mdd_threshold=0.30,
            nrmse_threshold=1.00,
            tstat_threshold=1.32,
        )
    )
    stricter_opt = OptimizationConfig(
        soft_penalty=SoftPenaltyConfig(
            rir_threshold=1.10,
            mdd_threshold=0.20,
            nrmse_threshold=0.85,
            tstat_threshold=1.80,
        )
    )
    partial_opt = OptimizationConfig(soft_penalty=SoftPenaltyConfig(rir_threshold=1.10))
    zero_tstat_eval = EvaluationConfig(
        statistical_gate=StatisticalGateConfig(
            min_factor_tstat=0.0,
            min_holdout_factor_tstat=0.0,
        )
    )
    zero_tstat_opt = OptimizationConfig(
        soft_penalty=SoftPenaltyConfig(
            rir_threshold=1.25,
            mdd_threshold=0.30,
            nrmse_threshold=1.00,
            tstat_threshold=0.0,
        )
    )

    # 실행 (Act)
    equal_model = ModelConfig(optimization=equal_opt)
    stricter_model = ModelConfig(optimization=stricter_opt)
    partial_model = ModelConfig(optimization=partial_opt)
    zero_tstat_model = ModelConfig(evaluation=zero_tstat_eval, optimization=zero_tstat_opt)

    with pytest.raises(ValidationError) as exc_rir_inv:
        ModelConfig(
            optimization=OptimizationConfig(
                soft_penalty=SoftPenaltyConfig(rir_threshold=1.26)
            )
        )
    with pytest.raises(ValidationError) as exc_mdd_inv:
        ModelConfig(
            optimization=OptimizationConfig(
                soft_penalty=SoftPenaltyConfig(mdd_threshold=0.31)
            )
        )
    with pytest.raises(ValidationError) as exc_nrmse_inv:
        ModelConfig(
            optimization=OptimizationConfig(
                soft_penalty=SoftPenaltyConfig(nrmse_threshold=1.01)
            )
        )
    with pytest.raises(ValidationError) as exc_tstat_inv:
        ModelConfig(
            optimization=OptimizationConfig(
                soft_penalty=SoftPenaltyConfig(tstat_threshold=1.31)
            )
        )
    with pytest.raises(ValidationError) as exc_tstat_zero_inv:
        ModelConfig(
            optimization=OptimizationConfig(
                soft_penalty=SoftPenaltyConfig(tstat_threshold=0.0)
            )
        )

    # 검증 (Assert) — 동치/엄격 페널티 허용, 부분 상속 보존, falsy 0.0 비덮어쓰기 및 4종 역전 차단
    assert equal_model.optimization is equal_opt
    assert equal_model.optimization.soft_penalty is equal_opt.soft_penalty
    assert stricter_model.optimization is stricter_opt
    assert stricter_model.optimization.soft_penalty.rir_threshold == pytest.approx(1.10)
    assert stricter_model.optimization.soft_penalty.mdd_threshold == pytest.approx(0.20)
    assert stricter_model.optimization.soft_penalty.nrmse_threshold == pytest.approx(0.85)
    assert stricter_model.optimization.soft_penalty.tstat_threshold == pytest.approx(1.80)

    assert partial_model.optimization is not partial_opt
    assert partial_model.optimization.soft_penalty.rir_threshold == pytest.approx(1.10)
    assert partial_model.optimization.soft_penalty.mdd_threshold == pytest.approx(0.30)
    assert partial_model.optimization.soft_penalty.nrmse_threshold == pytest.approx(1.00)
    assert partial_model.optimization.soft_penalty.tstat_threshold == pytest.approx(1.32)

    assert zero_tstat_model.optimization is zero_tstat_opt
    assert zero_tstat_model.optimization.soft_penalty is zero_tstat_opt.soft_penalty
    assert zero_tstat_model.optimization.soft_penalty.tstat_threshold == pytest.approx(0.0)

    assert "evaluation.overfit_gate.max_rir" in str(exc_rir_inv.value)
    assert "evaluation.finance_gate.max_mdd" in str(exc_mdd_inv.value)
    assert "evaluation.ml_validity_gate.max_rmse_ratio" in str(exc_nrmse_inv.value)
    assert "evaluation.statistical_gate.min_holdout_factor_tstat" in str(exc_tstat_inv.value)
    assert "evaluation.statistical_gate.min_holdout_factor_tstat" in str(exc_tstat_zero_inv.value)


# ==============================================================================
# 3. with_default_seed 불변 복사 · falsy 0 보존 · ConfigManager 독립 상속
# ==============================================================================
def test_with_default_seed_inherits_none_preserves_explicit_zero_and_returns_self_when_unchanged() -> None:
    # 준비 (Arrange) — 양쪽 미지정, 부분 falsy 0 명시(hpo/ensemble 각 1건), 양쪽 명시 구성
    opt_unseeded = OptimizationConfig()
    opt_hpo_zero = OptimizationConfig(
        hpo=SingleHpoConfig(random_state=0),
        ensemble=EnsembleSearchConfig(random_state=None),
    )
    opt_ensemble_zero = OptimizationConfig(
        hpo=SingleHpoConfig(random_state=None),
        ensemble=EnsembleSearchConfig(random_state=0),
    )
    opt_explicit = OptimizationConfig(
        hpo=SingleHpoConfig(random_state=0),
        ensemble=EnsembleSearchConfig(random_state=13),
    )
    model_unseeded = ModelConfig()
    model_explicit = ModelConfig(optimization=opt_explicit)

    # 실행 (Act)
    opt_inherited = opt_unseeded.with_default_seed(77)
    opt_hpo_preserved = opt_hpo_zero.with_default_seed(77)
    opt_ensemble_preserved = opt_ensemble_zero.with_default_seed(77)
    opt_same = opt_explicit.with_default_seed(77)

    model_inherited = model_unseeded.with_default_seed(77)
    model_same = model_explicit.with_default_seed(77)

    # 검증 (Assert) — None만 상속(원본 불변), 명시 0 보존, 변경 없을 시 self 반환
    assert opt_inherited is not opt_unseeded
    assert opt_unseeded.hpo.random_state is None
    assert opt_unseeded.ensemble.random_state is None
    assert (opt_inherited.hpo.random_state, opt_inherited.ensemble.random_state) == (77, 77)

    assert (opt_hpo_preserved.hpo.random_state, opt_hpo_preserved.ensemble.random_state) == (0, 77)
    assert (
        opt_ensemble_preserved.hpo.random_state,
        opt_ensemble_preserved.ensemble.random_state,
    ) == (77, 0)
    assert opt_same is opt_explicit

    assert model_inherited is not model_unseeded
    assert model_unseeded.optimization.hpo.random_state is None
    assert model_inherited.optimization.hpo.random_state == 77
    assert model_inherited.optimization.ensemble.random_state == 77
    assert model_same is model_explicit


def test_config_manager_propagates_global_seed_to_model_independently_of_pipeline() -> None:
    # 준비 (Arrange) — pipeline=None 조건에서 미지정 시드, global.seed=0, 명시 시드, model=None 케이스
    explicit_model = ModelConfig(
        optimization=OptimizationConfig(
            hpo=SingleHpoConfig(random_state=0),
            ensemble=EnsembleSearchConfig(random_state=7),
        )
    )

    # 실행 (Act)
    via_validate = ConfigManager.model_validate(
        {
            "env": "dev",
            "global": {"seed": 123},
            "model": {},
        }
    )
    via_init_zero_seed = ConfigManager(
        env="dev",
        global_config=GlobalConfig(seed=0),
        pipeline=None,
        model=ModelConfig(),
    )
    via_init_explicit = ConfigManager(
        env="dev",
        global_config=GlobalConfig(seed=99),
        pipeline=None,
        model=explicit_model,
    )
    without_model = ConfigManager(
        env="dev",
        global_config=GlobalConfig(seed=42),
        pipeline=None,
        model=None,
    )

    # 검증 (Assert) — pipeline=None이어도 model에 global.seed 독립 전파, 명시 시드 시 객체 재사용
    assert via_validate.pipeline is None
    assert via_validate.model is not None
    assert via_validate.model.optimization.hpo.random_state == 123
    assert via_validate.model.optimization.ensemble.random_state == 123
    assert via_validate.model.evaluation.overfit_gate.min_dsr == pytest.approx(0.80)

    assert via_init_zero_seed.pipeline is None
    assert via_init_zero_seed.model is not None
    assert via_init_zero_seed.model.optimization.hpo.random_state == 0
    assert via_init_zero_seed.model.optimization.ensemble.random_state == 0

    assert via_init_explicit.model is explicit_model
    assert via_init_explicit.model.optimization.hpo.random_state == 0
    assert via_init_explicit.model.optimization.ensemble.random_state == 7

    assert without_model.model is None


# ==============================================================================
# 4. 실제 YAML SSOT 정합성 및 D-12 경량 ETL 이미지 격리
# ==============================================================================
def test_real_model_yaml_configs_align_with_ssot_schema_contract() -> None:
    # 준비 (Arrange) — 워크스페이스 실제 configs/ 디렉토리 명시 지정(OS 환경변수 비의존)
    configs_dir = Path(__file__).resolve().parents[4] / "configs"

    # 실행 (Act)
    loaded_cfg = load_config(env="dev", domains=["model"], config_dir=configs_dir)

    # 검증 (Assert) — 실제 YAML 로드 결과가 D-16 계약·교차 SSOT 상속 및 Python 기본 스키마와 완전 일치
    assert loaded_cfg.model is not None
    model_cfg = loaded_cfg.model
    expected_seed = loaded_cfg.global_config.seed

    assert model_cfg.validation.pbo.n_subblocks == 6
    assert model_cfg.validation.post_hpo.enable_pbo_auto_retry is True
    assert model_cfg.validation.post_hpo.retry_n_trials_ratio == pytest.approx(0.5)
    assert model_cfg.evaluation.statistical_gate.min_factor_tstat == pytest.approx(1.96)
    assert model_cfg.evaluation.statistical_gate.min_holdout_factor_tstat == pytest.approx(1.32)
    assert model_cfg.evaluation.overfit_gate.max_score_lower_bound is None
    assert model_cfg.evaluation.overfit_gate.min_dsr == pytest.approx(0.80)
    assert model_cfg.evaluation.overfit_gate.max_pbo == pytest.approx(0.50)
    assert model_cfg.evaluation.champion_fallback.allow_fallback is False
    assert model_cfg.optimization.soft_penalty.nrmse_weight == pytest.approx(0.50)
    assert model_cfg.optimization.soft_penalty.nrmse_threshold == pytest.approx(1.00)
    assert model_cfg.optimization.soft_penalty.tstat_threshold == pytest.approx(1.32)
    assert model_cfg.optimization.hpo.random_state == expected_seed
    assert model_cfg.optimization.ensemble.random_state == expected_seed
    assert model_cfg == ModelConfig().with_default_seed(expected_seed)


def test_model_config_import_does_not_load_heavy_ml_libraries() -> None:
    # 준비 (Arrange) — clean 서브프로세스에서 model·config 스키마 및 실제 YAML 로드 수행
    core_dir = Path(__file__).resolve().parents[3]
    configs_dir = Path(__file__).resolve().parents[4] / "configs"
    forbidden_json = json.dumps(sorted(FORBIDDEN_HEAVY_ML_MODULES))
    probe_script = (
        "import json, sys; "
        "from src.config import load_config; "
        "import src.config.schemas.model as model_mod; "
        "import src.config.schemas.config as cfg_mod; "
        f"load_config(env='dev', domains=['model'], config_dir={str(configs_dir)!r}); "
        "cfg_mod.ConfigManager.model_validate({'env': 'dev', 'global': {'seed': 42}, 'model': {}}); "
        "model_mod.ModelConfig(); "
        f"forbidden = set(json.loads({forbidden_json!r})); "
        "leaked = sorted({m.split('.')[0] for m in sys.modules if m.split('.')[0] in forbidden}); "
        "print(json.dumps(leaked))"
    )
    env = {**os.environ, "PYTHONPATH": str(core_dir)}

    # 실행 (Act)
    result = subprocess.run(
        [sys.executable, "-P", "-c", probe_script],
        capture_output=True,
        text=True,
        cwd=core_dir,
        env=env,
        check=False,
        timeout=30,
    )

    # 검증 (Assert) — 정상 종료 및 무거운 ML/DL 패키지 유입 0건 확인
    assert result.returncode == 0, f"subprocess failed: {result.stderr}"
    leaked_modules = json.loads(result.stdout.strip())
    assert leaked_modules == []
