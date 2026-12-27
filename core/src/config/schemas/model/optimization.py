"""모델 교차검증·HPO·앙상블 최적화 정책(configs/model/optimization.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Any, Self

from pydantic import Field, field_validator

from src.config.schemas.base import BaseConfig

# ==============================================================================
# Constants & Configuration
# ==============================================================================
MAX_RANDOM_SEED: int = 2**32 - 1  # numpy·Optuna 호환 32비트 부호 없는 정수 난수 시드 상한


# ==============================================================================
# Public API Classes
# ==============================================================================
class CrossValidationConfig(BaseConfig):
    """Expanding Walk-Forward 시계열 교차검증 분할 정책 스키마.

    Attributes:
        n_splits (int): 교차검증 Fold 분할 수 (2 이상).
        forecast_horizon (int): 미래 누수 차단용 예측 호라이즌 영업일 수 (1 이상).
        min_train_ratio (float): 초기 학습 윈도우 최소 보장 비율 [0.1, 1.0).
    """

    n_splits: int = Field(default=5, ge=2)
    forecast_horizon: int = Field(default=20, ge=1)
    min_train_ratio: float = Field(default=0.50, ge=0.1, lt=1.0)


class SingleHpoConfig(BaseConfig):
    """단일 모델 Optuna HPO 탐색 제어 정책 스키마.

    Attributes:
        n_trials (int): 모델별 Optuna 최대 탐색 Trial 수 (1 이상).
        patience (int | None): 조기 종료 허용 연속 미개선 Trial 수 (None 또는 0 이상).
        n_jobs (int): Optuna 병렬 실행 워커 수 (-1 또는 1 이상, 0 금지).
        pruning (bool): Optuna 중간 가지치기(Pruning) 활성화 여부.
        random_state (int | None): 난수 시드 (None이면 ConfigManager 검증 시 global.seed 자동 상속).
        half_life_days (float): 시계열 Fold 가중 감쇠 반감기(영업일, > 0.0).
    """

    n_trials: int = Field(default=50, ge=1)
    patience: int | None = Field(default=20, ge=0)
    n_jobs: int = Field(default=1, ge=-1)
    pruning: bool = False
    random_state: int | None = Field(default=None, ge=0, le=MAX_RANDOM_SEED)
    half_life_days: float = Field(default=1008.0, gt=0.0)

    @field_validator("n_jobs")
    @classmethod
    def _reject_zero_n_jobs(cls, value: int) -> int:
        """Optuna 병렬 워커 수로 허용되지 않는 0 입력을 차단한다."""
        # 1. n_jobs == 0 무효값 차단 (-1 또는 1 이상만 허용)
        if value == 0:
            raise ValueError("hpo.n_jobs는 0일 수 없습니다 (-1 또는 1 이상).")
        return value


class SoftPenaltyConfig(BaseConfig):
    """HPO 목적함수 내 일반화·리스크 소프트 페널티 정책 스키마.

    Attributes:
        robustness_penalty_lambda (float): Fold 간 변동성(로버스트성) 페널티 계수 (>= 0.0).
        rir_weight (float): 잔차 팽창비(RIR) 초과 페널티 가중치 (>= 0.0).
        mdd_weight (float): 최대 낙폭(MDD) 초과 페널티 가중치 (>= 0.0).
        tstat_weight (float): 팩터 t-통계량 미달 페널티 가중치 (>= 0.0).
        nrmse_weight (float): 정규화 RMSE(NRMSE) 초과 페널티 가중치 (>= 0.0).
        max_total_penalty (float): 누적 소프트 페널티 최대 차감 상한 (>= 0.0).
        rir_threshold (float | None): RIR 페널티 개시 임계치 (> 0.0).
            None이면 ModelConfig 검증 시 evaluation.overfit_gate.max_rir에서 SSOT 자동 상속.
        mdd_threshold (float | None): MDD 페널티 개시 임계치 (0.0 < mdd_threshold <= 1.0).
            None이면 ModelConfig 검증 시 evaluation.finance_gate.max_mdd에서 SSOT 자동 상속.
        tstat_threshold (float | None): t-통계량 페널티 개시 임계치 (>= 0.0).
            None이면 ModelConfig 검증 시 evaluation.statistical_gate.min_holdout_factor_tstat에서 SSOT 자동 상속.
        nrmse_threshold (float | None): NRMSE 페널티 개시 임계치 (> 0.0).
            None이면 ModelConfig 검증 시 evaluation.ml_validity_gate.max_rmse_ratio에서 SSOT 자동 상속.
    """

    robustness_penalty_lambda: float = Field(default=0.5, ge=0.0)
    rir_weight: float = Field(default=0.5, ge=0.0)
    mdd_weight: float = Field(default=1.0, ge=0.0)
    tstat_weight: float = Field(default=0.30, ge=0.0)
    nrmse_weight: float = Field(default=0.50, ge=0.0)
    max_total_penalty: float = Field(default=0.50, ge=0.0)
    rir_threshold: float | None = Field(default=None, gt=0.0)
    mdd_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    tstat_threshold: float | None = Field(default=None, ge=0.0)
    nrmse_threshold: float | None = Field(default=None, gt=0.0)


class EnsembleSearchConfig(BaseConfig):
    """확률 단체(Probability Simplex) 디리클레 앙상블 가중치 탐색 정책 스키마.

    Attributes:
        max_iterations (int): 가중치 최적화 최대 허용 반복 횟수 (1 이상).
        early_stopping_patience (int): 유효 최고점 이후 허용할 연속 미갱신 횟수 (1 이상).
        local_search_ratio (float): 집중 디리클레 국소 탐색 수행 확률 [0.0, 1.0].
        dirichlet_concentration (float): 국소 탐색 디리클레 집중도 계수 (> 0.0).
        random_state (int | None): 난수 시드 (None이면 ConfigManager 검증 시 global.seed 자동 상속).
    """

    max_iterations: int = Field(default=100, ge=1)
    early_stopping_patience: int = Field(default=20, ge=1)
    local_search_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    dirichlet_concentration: float = Field(default=15.0, gt=0.0)
    random_state: int | None = Field(default=None, ge=0, le=MAX_RANDOM_SEED)


class EnsemblePruningConfig(BaseConfig):
    """앙상블 사후 가지치기(미세 가중치 절삭·후진 소거) 정책 스키마.

    Attributes:
        min_surviving_models (int): 가지치기 후 유지할 최소 생존 모델 수 (2 이상).
        min_weight_threshold (float): 미세 노이즈 가중치 일괄 절삭 기준 [0.0, 1.0).
        score_drop_tolerance (float): 가지치기 채택 시 허용할 최대 복합 점수 하락 폭 (>= 0.0).
    """

    min_surviving_models: int = Field(default=2, ge=2)
    min_weight_threshold: float = Field(default=0.02, ge=0.0, lt=1.0)
    score_drop_tolerance: float = Field(default=0.0, ge=0.0)


class OptimizationConfig(BaseConfig):
    """교차검증, HPO, 소프트 페널티 및 앙상블 최적화 정책 통합 스키마.

    Attributes:
        cv (CrossValidationConfig): Walk-Forward 시계열 교차검증 분할 정책.
        hpo (SingleHpoConfig): 단일 모델 Optuna HPO 제어 정책.
        soft_penalty (SoftPenaltyConfig): HPO 소프트 페널티 정책.
        ensemble (EnsembleSearchConfig): 앙상블 가중치 탐색 정책.
        pruning (EnsemblePruningConfig): 앙상블 사후 가지치기 정책.
    """

    cv: CrossValidationConfig = Field(default_factory=CrossValidationConfig)
    hpo: SingleHpoConfig = Field(default_factory=SingleHpoConfig)
    soft_penalty: SoftPenaltyConfig = Field(default_factory=SoftPenaltyConfig)
    ensemble: EnsembleSearchConfig = Field(default_factory=EnsembleSearchConfig)
    pruning: EnsemblePruningConfig = Field(default_factory=EnsemblePruningConfig)

    def with_default_seed(self, seed: int) -> Self:
        """미지정(None) 난수 시드 슬롯에 전역 시드를 상속한 불변 복사본을 반환한다.

        Args:
            seed (int): 상위 전역 설정(global.seed)에서 전달된 기본 난수 시드.

        Returns:
            Self: 변경 사항이 없으면 자기 자신, 미지정 시드 상속 시 갱신된 불변 복사본.
        """
        # 1. hpo·ensemble 하위 스키마 중 random_state가 None인 슬롯만 시드 주입 대상 수집 (명시 0 보존)
        updates: dict[str, Any] = {}
        if self.hpo.random_state is None:
            updates["hpo"] = self.hpo.model_copy(update={"random_state": seed})
        if self.ensemble.random_state is None:
            updates["ensemble"] = self.ensemble.model_copy(
                update={"random_state": seed}
            )

        # 2. 변경이 없으면 원본 인스턴스 그대로 반환, 변경 시 불변 복사본 반환
        if not updates:
            return self
        return self.model_copy(update=updates)
