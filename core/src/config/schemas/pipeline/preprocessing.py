"""Gold 전처리 정책(configs/pipeline/preprocessing.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Self

from pydantic import Field, field_validator, model_validator

from src.config.schemas.base import BaseConfig


# ==============================================================================
# Public API Classes
# ==============================================================================
class StrategyToggleConfig(BaseConfig):
    """개별 전처리 전략의 활성화 여부를 제어하는 공통 토글 베이스 스키마.

    Attributes:
        enabled (bool): 전략 활성화 여부 (기본값 True).
    """

    enabled: bool = True


class GapThresholdsConfig(BaseConfig):
    """결측 진단 및 보간 라우팅 공용 구간 임계 비율 스키마.

    Attributes:
        short_ratio (float): 단기 결측 구간 상한 비율.
        medium_ratio (float): 중기 결측 구간 상한 비율.
    """

    short_ratio: float = Field(gt=0.0, lt=1.0)
    medium_ratio: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_threshold_order(self) -> Self:
        """단기 임계 비율이 중기 임계 비율보다 작음을 검증한다."""
        # 1. short_ratio < medium_ratio 불변식 확인
        if self.short_ratio >= self.medium_ratio:
            raise ValueError(
                f"gap_thresholds.short_ratio({self.short_ratio})는 "
                f"medium_ratio({self.medium_ratio})보다 작아야 합니다."
            )
        return self


class MissingValueDiagnosisConfig(BaseConfig):
    """결측치 진단 파라미터 스키마.

    Attributes:
        lookback_window_size (int): 진단 기준 슬라이딩 윈도우 크기(거래일).
        co_missing_threshold_ratio (float): 동시 결측(휴장일 등) 판정 임계 비율.
    """

    lookback_window_size: int = Field(ge=1)
    co_missing_threshold_ratio: float = Field(gt=0.0, le=1.0)


class MovingAverageImputationConfig(StrategyToggleConfig):
    """이동평균 평균 회귀 기반 결측 보간 파라미터 스키마.

    Attributes:
        enabled (bool): 이동평균 보간 전략 활성화 여부.
        rolling_window (int): 이동평균 계산 룩백 윈도우 크기(거래일).
        reversion_speed (float): 평균 회귀 강도 파라미터 (0 < reversion_speed <= 1).
    """

    rolling_window: int = Field(ge=1)
    reversion_speed: float = Field(gt=0.0, le=1.0)


class KalmanImputationConfig(BaseConfig):
    """칼만 필터 기반 결측 보간 파라미터 스키마.

    Attributes:
        transition_covariance (float): 상태 전이 공분산(Q).
        observation_covariance (float): 관측 잡음 공분산(R).
    """

    transition_covariance: float = Field(gt=0.0)
    observation_covariance: float = Field(gt=0.0)


class MissingValueImputationConfig(BaseConfig):
    """결측치 보간 전략별 파라미터 묶음 스키마.

    Attributes:
        locf (StrategyToggleConfig): LOCF(직전값 이월) 보간 활성화 토글.
        log_return (StrategyToggleConfig): 로그 수익률 선형 보간 활성화 토글.
        moving_average (MovingAverageImputationConfig): 이동평균 보간 설정.
        kalman (KalmanImputationConfig): 칼만 필터 보간 설정.
    """

    locf: StrategyToggleConfig = Field(default_factory=StrategyToggleConfig)
    log_return: StrategyToggleConfig = Field(default_factory=StrategyToggleConfig)
    moving_average: MovingAverageImputationConfig
    kalman: KalmanImputationConfig

    @model_validator(mode="after")
    def _validate_at_least_one_short_imputer(self) -> Self:
        """단기 결측 보간 전략(locf, log_return, moving_average) 중 최소 1개 활성화를 검증한다."""
        # 1. 모든 단기 결측 보간기가 비활성화된 구성 차단
        if not (self.locf.enabled or self.log_return.enabled or self.moving_average.enabled):
            raise ValueError(
                "missing_value_imputation은 locf, log_return, moving_average 중 "
                "최소 1개 이상 활성화되어야 합니다."
            )
        return self


class IQRParamsConfig(StrategyToggleConfig):
    """IQR 이상치 진단 파라미터 스키마.

    Attributes:
        enabled (bool): IQR 탐지기 활성화 여부.
        multiplier (float): IQR 승수.
    """

    multiplier: float = Field(gt=0.0)


class ZScoreParamsConfig(StrategyToggleConfig):
    """Z-Score 이상치 진단 파라미터 스키마.

    Attributes:
        enabled (bool): Z-Score 탐지기 활성화 여부.
        threshold (float): 표준편차 배수 임계값.
    """

    threshold: float = Field(gt=0.0)


class IsolationForestParamsConfig(StrategyToggleConfig):
    """Isolation Forest 이상치 진단 파라미터 스키마.

    Attributes:
        enabled (bool): Isolation Forest 탐지기 활성화 여부.
        contamination (float): 예상 이상치 비율 (0 < contamination <= 0.5).
        random_state (int | None): 난수 시드 (None이면 ConfigManager 검증 시 global.seed 자동 상속).
        n_jobs (int): 병렬 워커 스레드 수 (기본값 1, -1은 전체 코어, 0 금지).
    """

    contamination: float = Field(gt=0.0, le=0.5)
    random_state: int | None = Field(default=None, ge=0, le=2**32 - 1)
    n_jobs: int = Field(default=1, ge=-1)

    @field_validator("n_jobs")
    @classmethod
    def _reject_zero_n_jobs(cls, value: int) -> int:
        """scikit-learn 병렬 워커 수로 허용되지 않는 0 입력을 차단한다."""
        # 1. n_jobs == 0 무효값 차단 (-1 또는 1 이상만 허용)
        if value == 0:
            raise ValueError("isolation_forest.n_jobs는 0일 수 없습니다 (-1 또는 1 이상).")
        return value


class OutlierDiagnosisConfig(BaseConfig):
    """이상치 진단 알고리즘별 파라미터 묶음 스키마.

    Attributes:
        iqr (IQRParamsConfig): IQR 설정.
        zscore (ZScoreParamsConfig): Z-Score 설정.
        isolation_forest (IsolationForestParamsConfig): Isolation Forest 설정.
    """

    iqr: IQRParamsConfig
    zscore: ZScoreParamsConfig
    isolation_forest: IsolationForestParamsConfig

    @model_validator(mode="after")
    def _validate_at_least_one_detector(self) -> Self:
        """이상치 진단 알고리즘(iqr, zscore, isolation_forest) 중 최소 1개 활성화를 검증한다."""
        # 1. 모든 이상치 탐지기가 비활성화된 구성 차단
        if not (self.iqr.enabled or self.zscore.enabled or self.isolation_forest.enabled):
            raise ValueError(
                "outlier_diagnosis는 iqr, zscore, isolation_forest 중 "
                "최소 1개 이상 활성화되어야 합니다."
            )
        return self


class ClippingParamsConfig(StrategyToggleConfig):
    """이상치 클리핑 정제 파라미터 스키마.

    Attributes:
        enabled (bool): 클리핑 정제기 활성화 여부.
        multiplier (float): 클리핑 경계 승수.
    """

    multiplier: float = Field(gt=0.0)


class OutlierRefinementConfig(BaseConfig):
    """이상치 정제 전략별 파라미터 묶음 스키마.

    Attributes:
        clipping (ClippingParamsConfig): 상하한 클리핑 설정.
        masking (StrategyToggleConfig): NaN 마스킹 정제 활성화 토글.
    """

    clipping: ClippingParamsConfig
    masking: StrategyToggleConfig = Field(default_factory=StrategyToggleConfig)

    @model_validator(mode="after")
    def _validate_at_least_one_refiner(self) -> Self:
        """이상치 정제 전략(clipping, masking) 중 최소 1개 활성화를 검증한다."""
        # 1. 모든 이상치 정제기가 비활성화된 구성 차단
        if not (self.clipping.enabled or self.masking.enabled):
            raise ValueError(
                "outlier_refinement는 clipping, masking 중 최소 1개 이상 활성화되어야 합니다."
            )
        return self


class PreprocessingConfig(BaseConfig):
    """Gold 레이어 데이터 진단·기본 전처리 통합 정책 스키마.

    Attributes:
        gap_thresholds (GapThresholdsConfig): 진단·보간 공용 결측 임계 비율.
        missing_value_diagnosis (MissingValueDiagnosisConfig): 결측 진단 설정.
        missing_value_imputation (MissingValueImputationConfig): 결측 보간 설정.
        outlier_diagnosis (OutlierDiagnosisConfig): 이상치 진단 설정.
        outlier_refinement (OutlierRefinementConfig): 이상치 정제 설정.
    """

    gap_thresholds: GapThresholdsConfig
    missing_value_diagnosis: MissingValueDiagnosisConfig
    missing_value_imputation: MissingValueImputationConfig
    outlier_diagnosis: OutlierDiagnosisConfig
    outlier_refinement: OutlierRefinementConfig

    def required_min_lookback(self) -> int:
        """활성화된 전처리 전략이 요구하는 최소 과거 룩백 거래일 수를 반환한다.

        Returns:
            int: 결측 진단 윈도우와 활성화된 이동평균 보간 윈도우 중 최댓값.
        """
        # 1. 결측 진단 기준 윈도우 확보
        diag_window = self.missing_value_diagnosis.lookback_window_size

        # 2. 이동평균 보간이 활성화된 경우에만 rolling_window를 최댓값 산출에 포함
        if self.missing_value_imputation.moving_average.enabled:
            return max(diag_window, self.missing_value_imputation.moving_average.rolling_window)
        return diag_window

    def with_default_seed(self, seed: int) -> Self:
        """Isolation Forest random_state가 미지정(None)이면 전역 시드를 상속한 복사본을 반환한다.

        Args:
            seed (int): 상위 전역 설정(global.seed)에서 전달된 기본 난수 시드.

        Returns:
            Self: 시드가 이미 명시되어 있으면 자기 자신, 미지정이면 시드가 주입된 불변 복사본.
        """
        # 1. 명시적 random_state가 이미 설정되어 있으면 원본 그대로 반환
        iso_forest = self.outlier_diagnosis.isolation_forest
        if iso_forest.random_state is not None:
            return self

        # 2. 하위 불변 모델 계층을 model_copy로 재조립해 기본 시드 주입
        updated_iso = iso_forest.model_copy(update={"random_state": seed})
        updated_outlier_diag = self.outlier_diagnosis.model_copy(
            update={"isolation_forest": updated_iso}
        )
        return self.model_copy(update={"outlier_diagnosis": updated_outlier_diag})
