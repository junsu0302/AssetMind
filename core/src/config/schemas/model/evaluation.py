"""모델 5대 평가 게이트 및 챔피언 선별 정책(configs/model/evaluation.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Self

from pydantic import Field, model_validator

from src.config.schemas.base import BaseConfig


# ==============================================================================
# Public API Classes
# ==============================================================================
class MLValidityGateConfig(BaseConfig):
    """기계학습 기초 방향성 및 오차 발산 차단 게이트 스키마 (Tier 1).

    Attributes:
        min_mda (float): 최소 허용 방향성 적중률 [0.0, 1.0].
        max_rmse_ratio (float): 타겟 표준편차 대비 허용 최대 RMSE 배수 (> 0.0).
    """

    min_mda: float = Field(default=0.50, ge=0.0, le=1.0)
    max_rmse_ratio: float = Field(default=1.00, gt=0.0)


class FactorQualityGateConfig(BaseConfig):
    """예측 신호의 상대적 순위 단조성 및 시계열 안정성 게이트 스키마 (Tier 2).

    Attributes:
        min_rank_ic (float): 최소 허용 순위 정보 계수 [-1.0, 1.0].
        min_icir (float): 최소 허용 팩터 정보 비율.
    """

    min_rank_ic: float = Field(default=0.00, ge=-1.0, le=1.0)
    min_icir: float = Field(default=0.30)


class FinanceGateConfig(BaseConfig):
    """위험조정수익성 및 하방 자본 파산 차단용 금융 성과 게이트 스키마 (Tier 3).

    Attributes:
        min_sharpe (float): 최소 허용 연율화 샤프 지수.
        min_sortino (float): 최소 허용 연율화 소르티노 지수.
        max_mdd (float): 최대 허용 낙폭 비율 (0.0 < max_mdd <= 1.0).
    """

    min_sharpe: float = Field(default=0.50)
    min_sortino: float = Field(default=0.70)
    max_mdd: float = Field(default=0.30, gt=0.0, le=1.0)


class StatisticalGateConfig(BaseConfig):
    """Newey-West HAC 보정 단일 알파 신호의 통계적 유의성 검증 게이트 스키마 (Tier 4).

    Attributes:
        min_factor_tstat (float): 4년 OOF·전구간 양측 Newey-West HAC 보정 단일 알파 t-통계량 기준
            (alpha=0.05, >= 0.0).
        min_holdout_factor_tstat (float): 2년 Holdout 단측 확인 검정 Newey-West HAC 보정 단일 알파 t-통계량 기준
            (alpha=0.10, 0.0 <= min_holdout_factor_tstat <= min_factor_tstat).
    """

    min_factor_tstat: float = Field(default=1.96, ge=0.0)
    min_holdout_factor_tstat: float = Field(default=1.32, ge=0.0)

    @model_validator(mode="after")
    def _validate_tstat_order(self) -> Self:
        """Holdout 단측 기준이 전구간 양측 기준을 초과하지 않음을 검증한다."""
        # 1. min_holdout_factor_tstat <= min_factor_tstat 불변식 확인
        if self.min_holdout_factor_tstat > self.min_factor_tstat:
            raise ValueError(
                f"statistical_gate.min_holdout_factor_tstat({self.min_holdout_factor_tstat})는 "
                f"min_factor_tstat({self.min_factor_tstat})를 초과할 수 없습니다."
            )
        return self


class OverfitGateConfig(BaseConfig):
    """CV 대비 Holdout Test 일반화 열화 및 과적합 통제 게이트 스키마 (Tier 5).

    Attributes:
        k_score_sigma (float): CV 표본오차 연동 동적 신뢰 하한 배수 (> 0.0).
        base_gdr_mdd (float): 기준 MDD 최대 허용 악화율 (%, >= 0.0).
        max_rir (float): CV 대비 Test 정규화 RMSE 최대 허용 팽창 배수 (> 0.0).
        max_gdr_score (float): OOS 복합 스코어 최대 허용 열화율 (%, [0.0, 100.0]).
        max_gdr_mdd (float): 하위 호환용 MDD 기본 최대 악화율 (%, >= 0.0).
        max_score_lower_bound (float | None): 명시적 정적 점수 하한 상한선 캡 (0.0 < cap <= 1.0).
            None이면 단일 GDR(Score) 열화율(max_gdr_score) 기준만 판정하며,
            명시 float 지정 시 하위 호환 정적 캡 및 동적 신뢰 하한을 병행 적용.
        min_dsr (float | None): 최소 허용 DSR 확률 (0 < min_dsr < 1).
            None이면 ModelConfig 검증 시 validation.dsr.min_probability에서 SSOT 자동 상속.
        max_pbo (float | None): 최대 허용 PBO 확률 (0 < max_pbo < 1).
            None이면 ModelConfig 검증 시 validation.pbo.max_pbo에서 SSOT 자동 상속.
    """

    k_score_sigma: float = Field(default=2.132, gt=0.0)
    base_gdr_mdd: float = Field(default=30.0, ge=0.0)
    max_rir: float = Field(default=1.25, gt=0.0)
    max_gdr_score: float = Field(default=38.0, ge=0.0, le=100.0)
    max_gdr_mdd: float = Field(default=30.0, ge=0.0)
    max_score_lower_bound: float | None = Field(default=None, gt=0.0, le=1.0)
    min_dsr: float | None = Field(default=None, gt=0.0, lt=1.0)
    max_pbo: float | None = Field(default=None, gt=0.0, lt=1.0)


class EvaluationWeightsConfig(BaseConfig):
    """순수 신호 품질 중심 2계층 복합 스코어 가중치 스키마.

    Attributes:
        layer_1_ml (float): 기계학습 기본 방향성(MDA) 계층 가중치 (>= 0.0).
        layer_2_factor (float): 퀀트 팩터 신호 품질(Rank IC & ICIR) 계층 가중치 (>= 0.0).
    """

    layer_1_ml: float = Field(default=0.30, ge=0.0)
    layer_2_factor: float = Field(default=0.70, ge=0.0)

    @model_validator(mode="after")
    def _validate_positive_weight_sum(self) -> Self:
        """2계층 가중치 합계가 0보다 커야 함을 검증한다."""
        # 1. 모든 계층 가중치가 0인 퇴화 구성 차단
        if self.layer_1_ml + self.layer_2_factor <= 0.0:
            raise ValueError(
                "evaluation.weights의 layer_1_ml과 layer_2_factor 합계는 0보다 커야 합니다 "
                f"(현재: {self.layer_1_ml} + {self.layer_2_factor})."
            )
        return self


class ChampionFallbackConfig(BaseConfig):
    """전 후보 게이트 탈락 시 폴백 챔피언 선정 정책 스키마.

    Attributes:
        allow_fallback (bool): 적격 후보 부재 시 폴백 모델 허용 여부 (프로덕션 기본 Fail-Closed: False).
    """

    allow_fallback: bool = False


class EvaluationConfig(BaseConfig):
    """모델 5대 평가 게이트, 복합 스코어 가중치 및 챔피언 폴백 통합 스키마.

    Attributes:
        ml_validity_gate (MLValidityGateConfig): Tier 1 기계학습 기초 유효성 게이트.
        factor_quality_gate (FactorQualityGateConfig): Tier 2 팩터 신호 품질 게이트.
        finance_gate (FinanceGateConfig): Tier 3 금융 성과 및 리스크 게이트.
        statistical_gate (StatisticalGateConfig): Tier 4 알파 통계적 유의성 게이트.
        overfit_gate (OverfitGateConfig): Tier 5 일반화 과적합 게이트.
        weights (EvaluationWeightsConfig): 2계층 복합 스코어 가중치.
        champion_fallback (ChampionFallbackConfig): 챔피언 선별 폴백 정책.
    """

    ml_validity_gate: MLValidityGateConfig = Field(default_factory=MLValidityGateConfig)
    factor_quality_gate: FactorQualityGateConfig = Field(
        default_factory=FactorQualityGateConfig
    )
    finance_gate: FinanceGateConfig = Field(default_factory=FinanceGateConfig)
    statistical_gate: StatisticalGateConfig = Field(
        default_factory=StatisticalGateConfig
    )
    overfit_gate: OverfitGateConfig = Field(default_factory=OverfitGateConfig)
    weights: EvaluationWeightsConfig = Field(default_factory=EvaluationWeightsConfig)
    champion_fallback: ChampionFallbackConfig = Field(
        default_factory=ChampionFallbackConfig
    )
