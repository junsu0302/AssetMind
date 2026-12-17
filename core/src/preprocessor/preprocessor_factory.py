"""전처리 도메인 설정(PreprocessingConfig)으로 4단계 정제 태스크와 하위 전략을 조립하는 함수형 팩토리."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.config.schemas.base import BaseConfig
from src.config.schemas.pipeline import PreprocessingConfig
from src.exceptions import PreprocessorError, PreprocessorFactoryError
from src.preprocessor.tasks.missing_value.abstract_imputer import AbstractImputer
from src.preprocessor.tasks.missing_value.kalman_imputer import KalmanImputer
from src.preprocessor.tasks.missing_value.locf_imputer import LocfImputer
from src.preprocessor.tasks.missing_value.log_return_imputer import LogReturnImputer
from src.preprocessor.tasks.missing_value.moving_average_imputer import (
    MovingAverageImputer,
)
from src.preprocessor.tasks.missing_value_diagnosis import MissingValueDiagnosis
from src.preprocessor.tasks.missing_value_imputation import MissingValueImputation
from src.preprocessor.tasks.outlier.abstract_diagnosis import AbstractOutlierDiagnosis
from src.preprocessor.tasks.outlier.abstract_refinement import AbstractOutlierRefinement
from src.preprocessor.tasks.outlier.clipping_refinement import ClippingRefinement
from src.preprocessor.tasks.outlier.iqr_diagnosis import IqrDiagnosis
from src.preprocessor.tasks.outlier.isolation_forest_diagnosis import (
    IsolationForestDiagnosis,
)
from src.preprocessor.tasks.outlier.masking_refinement import MaskingRefinement
from src.preprocessor.tasks.outlier.zscore_diagnosis import ZScoreDiagnosis
from src.preprocessor.tasks.outlier_diagnosis import OutlierDiagnosis
from src.preprocessor.tasks.outlier_refinement import OutlierRefinement

# ==============================================================================
# Constants & Configuration
# ==============================================================================
SHORT_TERM_IMPUTER_REGISTRY: Mapping[str, type[AbstractImputer]] = {  # 단기 결측 보간 전략 레지스트리
    "locf": LocfImputer,
    "log_return": LogReturnImputer,
    "moving_average": MovingAverageImputer,
}
OUTLIER_DETECTOR_REGISTRY: Mapping[str, type[AbstractOutlierDiagnosis]] = {  # 이상치 진단 전략 레지스트리
    "iqr": IqrDiagnosis,
    "zscore": ZScoreDiagnosis,
    "isolation_forest": IsolationForestDiagnosis,
}
OUTLIER_REFINER_REGISTRY: Mapping[str, type[AbstractOutlierRefinement]] = {  # 이상치 정제 전략 레지스트리
    "clipping": ClippingRefinement,
    "masking": MaskingRefinement,
}


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
@dataclass(frozen=True)
class PreprocessorTasks:
    """타입이 보존된 4단계 Gold 전처리 태스크 번들.

    Attributes:
        missing_diagnosis (MissingValueDiagnosis): 1단계 결측치 진단 태스크.
        missing_imputation (MissingValueImputation): 2단계 결측치 보간 태스크.
        outlier_diagnosis (OutlierDiagnosis): 3단계 이상치 진단 태스크.
        outlier_refinement (OutlierRefinement): 4단계 이상치 정제 태스크.
    """

    missing_diagnosis: MissingValueDiagnosis
    missing_imputation: MissingValueImputation
    outlier_diagnosis: OutlierDiagnosis
    outlier_refinement: OutlierRefinement


def create_preprocessor_tasks(preprocessing_config: PreprocessingConfig) -> PreprocessorTasks:
    """PreprocessingConfig의 활성 전략만 동적 조립해 4단계 전처리 태스크에 주입한다.

    Args:
        preprocessing_config (PreprocessingConfig): 스키마 검증이 완료된 전처리 도메인 설정.

    Returns:
        PreprocessorTasks: 정적 타입이 보존된 4단계 전처리 태스크 번들.

    Raises:
        PreprocessorError: 하위 태스크 초기화 단계에서 도메인 불변식 위반이 발생한 경우.
        PreprocessorFactoryError: 태스크 또는 전략 조립 과정에서 예기치 않은 오류가 발생한 경우.
    """
    # 1. 설정 섹션별 활성 전략만 레지스트리로 인스턴스화해 4단계 오케스트레이터에 의존성 주입
    try:
        thresholds = preprocessing_config.gap_thresholds
        diag_cfg = preprocessing_config.missing_value_diagnosis
        impute_cfg = preprocessing_config.missing_value_imputation
        outlier_diag_cfg = preprocessing_config.outlier_diagnosis
        outlier_refine_cfg = preprocessing_config.outlier_refinement

        short_term_imputers = _build_enabled_strategies(impute_cfg, SHORT_TERM_IMPUTER_REGISTRY)
        medium_term_imputer = KalmanImputer(**impute_cfg.kalman.model_dump())
        iqr_window_params = {"window_size": diag_cfg.lookback_window_size}
        detectors = _build_enabled_strategies(
            outlier_diag_cfg,
            OUTLIER_DETECTOR_REGISTRY,
            extra_params_by_strategy={"iqr": iqr_window_params},
        )
        refiners = _build_enabled_strategies(
            outlier_refine_cfg,
            OUTLIER_REFINER_REGISTRY,
            extra_params_by_strategy={"clipping": iqr_window_params},
        )

        return PreprocessorTasks(
            missing_diagnosis=MissingValueDiagnosis(
                lookback_window_size=diag_cfg.lookback_window_size,
                medium_gap_threshold_ratio=thresholds.medium_ratio,
                co_missing_threshold_ratio=diag_cfg.co_missing_threshold_ratio,
            ),
            missing_imputation=MissingValueImputation(
                short_term_threshold=thresholds.short_ratio,
                medium_term_threshold=thresholds.medium_ratio,
                short_term_imputers=short_term_imputers,
                medium_term_imputer=medium_term_imputer,
            ),
            outlier_diagnosis=OutlierDiagnosis(detectors=detectors),
            outlier_refinement=OutlierRefinement(refiners=refiners),
        )
    except PreprocessorError:
        raise
    except Exception as exc:
        raise PreprocessorFactoryError(
            message=f"전처리 태스크 체인 조립 중 오류 발생: {exc}",
            original_exception=exc,
        ) from exc


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _build_enabled_strategies[T](
    section_cfg: BaseConfig,
    registry: Mapping[str, type[T]],
    *,
    extra_params_by_strategy: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, T]:
    """설정 섹션에서 enabled=True인 전략만 선별해 enabled 키를 제외한 파라미터로 인스턴스화한다."""
    # 1. 레지스트리 순회 후 활성 전략만 설정 파라미터와 전략별 추가 파라미터를 결합해 생성
    enabled_strategies: dict[str, T] = {}
    for strategy_name, strategy_cls in registry.items():
        strategy_cfg = getattr(section_cfg, strategy_name)
        if not strategy_cfg.enabled:
            continue
        params = strategy_cfg.model_dump(exclude={"enabled"})
        if extra_params_by_strategy and strategy_name in extra_params_by_strategy:
            params.update(extra_params_by_strategy[strategy_name])
        enabled_strategies[strategy_name] = strategy_cls(**params)
    return enabled_strategies
