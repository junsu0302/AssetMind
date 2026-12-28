"""configs/model/ 도메인 전체 설정을 통합하고 교차 SSOT 불변식을 검증하는 최상위 스키마를 정의한다."""

import math
from typing import Self

from pydantic import Field, model_validator

from src.config.schemas.base import BaseConfig
from src.config.schemas.model.evaluation import EvaluationConfig, OverfitGateConfig
from src.config.schemas.model.optimization import OptimizationConfig, SoftPenaltyConfig
from src.config.schemas.model.validation import ValidationConfig


# ==============================================================================
# Public API Classes
# ==============================================================================
class ModelConfig(BaseConfig):
    """configs/model/ 도메인 전체 설정을 통합 검증하는 최상위 모델 스키마.

    Attributes:
        validation (ValidationConfig): 과적합 검증(DSR·PBO·Purged 부트스트랩·Post-HPO) 정책.
        evaluation (EvaluationConfig): 5대 평가 게이트, 복합 스코어 가중치 및 챔피언 폴백 정책.
        optimization (OptimizationConfig): 교차검증, HPO, 소프트 페널티 및 앙상블 최적화 정책.
    """

    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)

    @model_validator(mode="after")
    def _resolve_and_validate_ssot(self) -> Self:
        """도메인 내부 교차 SSOT 임계치를 자동 해석하고 드리프트 및 게이트 역전을 차단한다."""
        # 1. evaluation.overfit_gate.{min_dsr, max_pbo}와 validation SSOT 동기화 및 드리프트 검증
        updated_overfit_gate = _resolve_overfit_gate_ssot(
            self.evaluation.overfit_gate,
            self.validation,
        )
        if updated_overfit_gate is not self.evaluation.overfit_gate:
            updated_eval = self.evaluation.model_copy(
                update={"overfit_gate": updated_overfit_gate}
            )
            object.__setattr__(self, "evaluation", updated_eval)

        # 2. optimization.soft_penalty 임계치의 evaluation 게이트 SSOT 상속 및 역전 차단
        updated_soft_penalty = _resolve_soft_penalty_ssot(
            self.optimization.soft_penalty,
            self.evaluation,
        )
        if updated_soft_penalty is not self.optimization.soft_penalty:
            updated_opt = self.optimization.model_copy(
                update={"soft_penalty": updated_soft_penalty}
            )
            object.__setattr__(self, "optimization", updated_opt)

        return self

    def with_default_seed(self, seed: int) -> Self:
        """최적화 하위 정책의 미지정 난수 시드에 전역 시드를 상속한 복사본을 반환한다.

        Args:
            seed (int): 상위 전역 설정(global.seed)에서 전달된 기본 난수 시드.

        Returns:
            Self: 변경 사항이 없으면 자기 자신, 시드 상속 시 갱신된 불변 복사본.
        """
        # 1. OptimizationConfig에 기본 시드 상속 위임
        updated_opt = self.optimization.with_default_seed(seed)
        if updated_opt is self.optimization:
            return self
        return self.model_copy(update={"optimization": updated_opt})


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_overfit_gate_ssot(
    overfit_gate: OverfitGateConfig,
    validation: ValidationConfig,
) -> OverfitGateConfig:
    """OverfitGateConfig의 min_dsr·max_pbo를 ValidationConfig SSOT와 동기화하고 불일치를 차단한다."""
    # 1. min_dsr 및 max_pbo에 대해 생략 시 자동 상속, 명시 시 SSOT 일치 검증 수행
    resolved_min_dsr = _sync_exact_ssot_threshold(
        explicit_value=overfit_gate.min_dsr,
        ssot_value=validation.dsr.min_probability,
        target_field="evaluation.overfit_gate.min_dsr",
        source_field="validation.dsr.min_probability",
    )
    resolved_max_pbo = _sync_exact_ssot_threshold(
        explicit_value=overfit_gate.max_pbo,
        ssot_value=validation.pbo.max_pbo,
        target_field="evaluation.overfit_gate.max_pbo",
        source_field="validation.pbo.max_pbo",
    )

    # 2. 상속으로 채워진 항목이 있을 때만 불변 복사본 반환
    updates: dict[str, float] = {}
    if overfit_gate.min_dsr is None:
        updates["min_dsr"] = resolved_min_dsr
    if overfit_gate.max_pbo is None:
        updates["max_pbo"] = resolved_max_pbo
    if not updates:
        return overfit_gate
    return overfit_gate.model_copy(update=updates)


def _sync_exact_ssot_threshold(
    explicit_value: float | None,
    ssot_value: float,
    target_field: str,
    source_field: str,
) -> float:
    """미지정 시 SSOT 기준값을 반환하고 명시 시 SSOT와의 드리프트를 차단한다."""
    # 1. 생략(None)된 경우 SSOT 원천값 반환
    if explicit_value is None:
        return ssot_value

    # 2. 명시값이 SSOT 원천값과 부동소수점 절대 허용 오차(1e-12)를 초과해 다르면 즉시 드리프트 차단
    if not math.isclose(explicit_value, ssot_value, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"{target_field}({explicit_value})가 SSOT 기준인 "
            f"{source_field}({ssot_value})와 일치하지 않습니다."
        )
    return explicit_value


def _resolve_soft_penalty_ssot(
    soft_penalty: SoftPenaltyConfig,
    evaluation: EvaluationConfig,
) -> SoftPenaltyConfig:
    """SoftPenaltyConfig의 미지정 임계치를 EvaluationConfig 게이트에서 상속하고 게이트 역전을 차단한다."""
    # 1. 상한 게이트(RIR·MDD·NRMSE) 및 하한 게이트(Holdout t-통계량) 연동 임계치 상속 및 역전 차단
    resolved_rir = _resolve_bounded_penalty_threshold(
        explicit_value=soft_penalty.rir_threshold,
        gate_limit=evaluation.overfit_gate.max_rir,
        target_field="optimization.soft_penalty.rir_threshold",
        gate_field="evaluation.overfit_gate.max_rir",
        is_upper_bound=True,
    )
    resolved_mdd = _resolve_bounded_penalty_threshold(
        explicit_value=soft_penalty.mdd_threshold,
        gate_limit=evaluation.finance_gate.max_mdd,
        target_field="optimization.soft_penalty.mdd_threshold",
        gate_field="evaluation.finance_gate.max_mdd",
        is_upper_bound=True,
    )
    resolved_nrmse = _resolve_bounded_penalty_threshold(
        explicit_value=soft_penalty.nrmse_threshold,
        gate_limit=evaluation.ml_validity_gate.max_rmse_ratio,
        target_field="optimization.soft_penalty.nrmse_threshold",
        gate_field="evaluation.ml_validity_gate.max_rmse_ratio",
        is_upper_bound=True,
    )
    resolved_tstat = _resolve_bounded_penalty_threshold(
        explicit_value=soft_penalty.tstat_threshold,
        gate_limit=evaluation.statistical_gate.min_holdout_factor_tstat,
        target_field="optimization.soft_penalty.tstat_threshold",
        gate_field="evaluation.statistical_gate.min_holdout_factor_tstat",
        is_upper_bound=False,
    )

    # 2. 상속으로 채워진 항목이 있을 때만 불변 복사본 반환
    updates: dict[str, float] = {}
    if soft_penalty.rir_threshold is None:
        updates["rir_threshold"] = resolved_rir
    if soft_penalty.mdd_threshold is None:
        updates["mdd_threshold"] = resolved_mdd
    if soft_penalty.nrmse_threshold is None:
        updates["nrmse_threshold"] = resolved_nrmse
    if soft_penalty.tstat_threshold is None:
        updates["tstat_threshold"] = resolved_tstat
    if not updates:
        return soft_penalty
    return soft_penalty.model_copy(update=updates)


def _resolve_bounded_penalty_threshold(
    explicit_value: float | None,
    gate_limit: float,
    target_field: str,
    gate_field: str,
    *,
    is_upper_bound: bool,
) -> float:
    """평가 게이트 연동 소프트 페널티 임계치를 상속하거나 방향별 게이트 역전을 차단한다."""
    # 1. 생략(None)된 경우 평가 게이트 기준값을 그대로 상속
    if explicit_value is None:
        return gate_limit

    # 2. 상한 게이트(초과 금지) 또는 하한 게이트(미달 금지) 방향에 따라 게이트 역전 차단
    if is_upper_bound and explicit_value > gate_limit:
        raise ValueError(
            f"{target_field}({explicit_value})는 최종 평가 게이트 상한인 "
            f"{gate_field}({gate_limit})를 초과할 수 없습니다."
        )
    if not is_upper_bound and explicit_value < gate_limit:
        raise ValueError(
            f"{target_field}({explicit_value})는 최종 평가 게이트 하한인 "
            f"{gate_field}({gate_limit}) 미만일 수 없습니다."
        )
    return explicit_value
