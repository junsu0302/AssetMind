from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
import pandas as pd

from src.exceptions import ModelTrainingExecutionError
from src.model.core.base.abstract_regressor import (
    DEFAULT_RANDOM_STATE,
    AbstractRegressor,
)
from src.model.core.base.abstract_ensemble_regressor import (
    MIN_PREDICTION_STD_TOLERANCE,
    AbstractEnsembleRegressor,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [가중 선형 결합 앙상블 기본 식별 및 Simplex 수치 허용 오차 설정]
DEFAULT_WEIGHTED_ENSEMBLE_NAME: str = "WeightedEnsembleRegressor"  # 가중 앙상블 회귀기 기본 식별 명칭
DEFAULT_SIMPLEX_SUM_TOLERANCE: float = 1e-6  # 가중치 총합 1.0(∑w_i = 1) 판정 수치 허용 오차
DEFAULT_NEGATIVE_WEIGHT_TOLERANCE: float = 1e-9  # 비음수 제약(w_i >= 0) 판정 및 미세 음수 오차 클리핑 임계값

# [가중 앙상블 Simplex 제약 제어 기본 하이퍼파라미터 템플릿]
DEFAULT_WEIGHTED_ENSEMBLE_PARAMS: Dict[str, Any] = {
    "simplex_sum_tolerance": DEFAULT_SIMPLEX_SUM_TOLERANCE,  # 가중치 합계 1.0 검증 허용 오차
    "negative_weight_tolerance": DEFAULT_NEGATIVE_WEIGHT_TOLERANCE,  # 미세 음수 부동소수점 보정 임계값
    "normalize_weights": False,  # 합계가 1이 아닌 양수 가중치의 자동 L1 정규화 허용 여부
}


# ==============================================================================
# Public API Functions
# ==============================================================================
class WeightedEnsembleRegressor(AbstractEnsembleRegressor):
    """Simplex 제약(∑w_i = 1, w_i >= 0) 기반 선형 결합 가중 앙상블 회귀 구현 클래스.

    AbstractEnsembleRegressor를 상속받아 후보 모델 식별자 스키마 고정, Simplex 가중치
    무결성 검증, 과적합 감사 메타데이터(Purged OOB Gap, 유효 시행 횟수 DSR 등) 불변 보존,
    활성 생존 모델(w_i > threshold) 부분집합 내적 추론 및 안전 직렬화를 수행합니다.

    Attributes:
        model_names (List[str]): 앙상블에 등록된 전체 후보 베이스 모델 식별명 목록.
        base_models (Dict[str, AbstractRegressor]): 결합 대상 베이스 모델 딕셔너리.
        weights (Dict[str, float]): Simplex 제약을 만족하는 모델별 결합 가중치 딕셔너리.
        pruned_models (List[str]): 가지치기(Pruning)로 비활성화 격리된 모델 식별명 목록.
        audit_metadata (Dict[str, Any]): 최적화 및 과적합 검증 감사 메타데이터 불변 사본.
    """

    def __init__(
        self,
        base_models: Optional[Dict[str, AbstractRegressor]] = None,
        weights: Optional[Mapping[str, float]] = None,
        model_names: Optional[Sequence[str]] = None,
        pruned_models: Optional[Sequence[str]] = None,
        model_name: str = DEFAULT_WEIGHTED_ENSEMBLE_NAME,
        random_state: int = DEFAULT_RANDOM_STATE,
        audit_metadata: Optional[Mapping[str, Any]] = None,
        **hyperparameters: Any,
    ) -> None:
        """WeightedEnsembleRegressor 인스턴스와 후보 스키마 및 Simplex 가중치를 초기화합니다.

        Args:
            base_models (Optional[Dict[str, AbstractRegressor]]): 모델 식별명을 키로 하고
                AbstractRegressor 인스턴스를 값으로 갖는 베이스 모델 딕셔너리. 기본값은 None.
            weights (Optional[Mapping[str, float]]): 모델 식별명을 키로 하는 초기 결합 가중치 매핑.
                제공될 경우 즉시 Simplex 제약 검증 및 적합을 수행합니다. 기본값은 None.
            model_names (Optional[Sequence[str]]): OOF 행렬 전용 모드 등에서 고정할 후보 모델
                식별명 시퀀스. None이면 base_models 또는 weights 키 순서를 따릅니다. 기본값은 None.
            pruned_models (Optional[Sequence[str]]): 사전 가지치기된 비활성 모델명 시퀀스.
                기본값은 None.
            model_name (str): 앙상블 모델 고유 식별 명칭. 기본값은 DEFAULT_WEIGHTED_ENSEMBLE_NAME.
            random_state (int): 재현성 제어를 위한 난수 시드. 기본값은 DEFAULT_RANDOM_STATE.
            audit_metadata (Optional[Mapping[str, Any]]): 최적화·과적합 검증 감사 메타데이터 매핑.
                기본값은 None.
            **hyperparameters (Any): Simplex 허용 오차 및 가중치 정규화 제어용 하이퍼파라미터.

        Raises:
            ModelTrainingExecutionError: 후보 모델명 중복·불일치 또는 초기 가중치 Simplex 위배 시.
        """
        # 1. 후보 베이스 모델 식별명 목록을 선제 검증하여 불변 순서로 확정
        self.model_names: List[str] = _resolve_initial_model_names(
            model_names=model_names,
            base_models=base_models,
            weights=weights,
            ensemble_name=model_name,
        )

        # 2. 가중 앙상블 기본 하이퍼파라미터와 외부 주입 하이퍼파라미터 병합 후 상위 클래스 초기화
        merged_hyperparameters: Dict[str, Any] = self._merge_hyperparameters(
            default_params=DEFAULT_WEIGHTED_ENSEMBLE_PARAMS,
            custom_params=hyperparameters,
        )
        super().__init__(
            base_models=base_models,
            weights=None,
            pruned_models=pruned_models,
            model_name=model_name,
            random_state=random_state,
            audit_metadata=audit_metadata,
            **merged_hyperparameters,
        )

        # 3. 초기 가중치가 주입된 경우 즉시 Simplex 무결성 검증 및 추론 가능 상태로 전환
        if weights is not None:
            self.fit_weights(weights=weights, audit_metadata=audit_metadata)

    def fit_weights(
        self,
        weights: Mapping[str, float],
        audit_metadata: Optional[Mapping[str, Any]] = None,
        normalize: Optional[bool] = None,
        **kwargs: Any,
    ) -> "WeightedEnsembleRegressor":
        """Simplex 제약(w_i >= 0, ∑w_i = 1) 하에서 가중치와 감사 메타데이터를 적합합니다.

        Args:
            weights (Mapping[str, float]): 베이스 모델 식별명을 키로 하는 결합 가중치 매핑.
            audit_metadata (Optional[Mapping[str, Any]]): 최적화 및 과적합 검증 감사 메타데이터.
                None일 경우 기존 메타데이터를 유지합니다. 기본값은 None.
            normalize (Optional[bool]): 합계가 1이 아닌 양수 가중치 벡터를 L1 정규화할지 여부.
                None일 경우 하이퍼파라미터(normalize_weights) 설정을 따릅니다. 기본값은 None.
            **kwargs (Any): 상위 인터페이스 호환을 위한 추가 런타임 인자.

        Returns:
            WeightedEnsembleRegressor: Simplex 가중치 적합이 완료된 인스턴스 자신(self).

        Raises:
            ModelTrainingExecutionError: 미등록·누락 모델 발생, 음수 가중치 유입 또는 합계 1 위배 시.
        """
        # 1. 상위 공통 생명주기 메서드를 호출하여 Simplex 검증, 메타데이터 깊은 복사 및 상태 활성화 수행
        super().fit_weights(
            weights=weights,
            audit_metadata=audit_metadata,
            normalize=normalize,
            **kwargs,
        )
        return self

    def get_model_names(self) -> List[str]:
        """등록된 전체 후보 베이스 모델 식별명 목록의 안전한 사본을 반환합니다.

        Returns:
            List[str]: 후보 베이스 모델 식별명 리스트 사본.
        """
        # 1. 내부 스키마 목록 변조를 방지하기 위해 새로운 리스트 사본 반환
        return list(self._get_candidate_model_names())

    # --------------------------------------------------------------------------
    # Internal Helper Functions (Class Methods)
    # --------------------------------------------------------------------------
    def _fit_combiner(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> None:
        """학습 호출 시 지정된 가중치를 검증하거나 생존 후보 모델 간 균등 Simplex 가중치를 할당합니다."""
        # 1. 런타임 인자 또는 기존 상태에 가중치가 존재하면 Simplex 제약 검증 후 반영
        runtime_weights: Optional[Mapping[str, float]] = kwargs.get("weights")
        target_weights: Optional[Mapping[str, float]] = (
            runtime_weights if runtime_weights is not None else (self.weights or None)
        )
        if target_weights is not None:
            self.weights = self._fit_weights(
                weights=target_weights,
                normalize=kwargs.get("normalize"),
            )
            return

        # 2. 사전 지정된 가중치가 없으면 미가지치기 생존 모델들에 1/K 균등 가중치 생성 및 적합
        uniform_weights: Dict[str, float] = _build_uniform_simplex_weights(
            candidate_names=self._get_candidate_model_names(),
            pruned_models=self.pruned_models,
            ensemble_name=self.model_name,
        )
        self.weights = self._fit_weights(weights=uniform_weights, normalize=False)

    def _fit_weights(
        self,
        weights: Mapping[str, float],
        normalize: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """후보 스키마 정합성과 Simplex 수리 제약(비음수성 및 총합 1)을 검증하여 가중치를 확정합니다."""
        # 1. 미등록 상태인 경우 입력 가중치 키로부터 후보 모델 식별명 스키마를 최초 확정
        candidate_names: List[str] = self._get_candidate_model_names()
        if not candidate_names:
            candidate_names = _resolve_initial_model_names(
                model_names=None,
                base_models=None,
                weights=weights,
                ensemble_name=self.model_name,
            )
            self.model_names = list(candidate_names)

        # 2. 하이퍼파라미터에서 정규화 옵션 및 수치 허용 오차 설정 조회
        should_normalize: bool = (
            bool(normalize)
            if normalize is not None
            else bool(
                self.hyperparameters.get(
                    "normalize_weights",
                    DEFAULT_WEIGHTED_ENSEMBLE_PARAMS["normalize_weights"],
                )
            )
        )
        sum_tolerance: float = float(
            self.hyperparameters.get(
                "simplex_sum_tolerance",
                DEFAULT_SIMPLEX_SUM_TOLERANCE,
            )
        )
        negative_tolerance: float = float(
            self.hyperparameters.get(
                "negative_weight_tolerance",
                DEFAULT_NEGATIVE_WEIGHT_TOLERANCE,
            )
        )

        # 3. 후보 모델 스키마 및 가지치기 상태에 맞춰 가중치 매핑 정렬
        aligned_weights: Dict[str, float] = _align_candidate_weights(
            weights=weights,
            candidate_names=candidate_names,
            pruned_models=self.pruned_models,
            normalize=should_normalize,
            negative_tolerance=negative_tolerance,
            ensemble_name=self.model_name,
        )

        # 4. 비음수 제약(w_i >= 0) 및 총합 1(∑w_i = 1) Simplex 검증·투영 수행 후 반환
        return _validate_and_project_simplex_weights(
            aligned_weights=aligned_weights,
            normalize=should_normalize,
            sum_tolerance=sum_tolerance,
            negative_tolerance=negative_tolerance,
            ensemble_name=self.model_name,
        )

    def _combine_predictions(
        self,
        prediction_matrix: pd.DataFrame,
    ) -> np.ndarray:
        """예측 행렬에서 활성 생존 모델 컬럼만 추출하여 가중 선형 결합 예측 배열을 산출합니다."""
        # 1. 추론에 참여하는 활성 생존 모델명과 대응 예측 행렬 및 가중치 벡터 추출
        active_model_names: List[str] = self.get_active_model_names()
        active_predictions: np.ndarray = prediction_matrix[active_model_names].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        active_weights: np.ndarray = np.asarray(
            [self.weights[name] for name in active_model_names],
            dtype=np.float64,
        )

        # 2. 순수 선형 결합 내장 함수를 호출하여 1D 예측 배열 반환
        return _compute_linear_combination(
            active_predictions=active_predictions,
            active_weights=active_weights,
            ensemble_name=self.model_name,
        )

    def _get_candidate_model_names(self) -> List[str]:
        """고정된 후보 모델 스키마 목록을 우선 반환하고 없을 경우 상위 탐색 로직으로 위임합니다."""
        # 1. 명시적으로 보존된 model_names가 존재하면 사본 반환, 없으면 상위 메서드 호출
        if getattr(self, "model_names", None):
            return list(self.model_names)
        return super()._get_candidate_model_names()

    @classmethod
    def _deserialize_artifact(
        cls,
        model_artifact_path: str,
    ) -> "WeightedEnsembleRegressor":
        """직렬화된 아티팩트를 복원하고 클래스 타입 정합성 및 후보 스키마 속성을 보정합니다."""
        # 1. 상위 역직렬화 로직으로 인스턴스 로드 및 DL 베이스 모델 디바이스 재매핑 수행
        restored_ensemble = super()._deserialize_artifact(
            model_artifact_path=model_artifact_path
        )
        if not isinstance(restored_ensemble, cls):
            raise ModelTrainingExecutionError(
                message=(
                    f"로드된 아티팩트 타입이 '{cls.__name__}'과 일치하지 않습니다: "
                    f"{type(restored_ensemble).__name__}"
                ),
                model_name=DEFAULT_WEIGHTED_ENSEMBLE_NAME,
            )

        # 2. 구버전 아티팩트 호환을 위해 기본 모델명 및 후보 모델 목록 속성 복원
        if not getattr(restored_ensemble, "model_name", None):
            restored_ensemble.model_name = DEFAULT_WEIGHTED_ENSEMBLE_NAME
        if not getattr(restored_ensemble, "model_names", None):
            restored_ensemble.model_names = super(
                WeightedEnsembleRegressor, restored_ensemble
            )._get_candidate_model_names()

        return restored_ensemble


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_initial_model_names(
    model_names: Optional[Sequence[str]],
    base_models: Optional[Mapping[str, AbstractRegressor]],
    weights: Optional[Mapping[str, float]],
    ensemble_name: str,
) -> List[str]:
    """초기화 인자로부터 중복 없는 후보 모델 식별명 목록을 검증하고 추출합니다."""
    # 1. 명시적 model_names가 제공된 경우 공백 및 중복 여부를 검증하여 확정
    resolved_names: List[str] = []
    if model_names is not None:
        raw_names: List[str] = [str(name).strip() for name in model_names]
        if not raw_names or any(not name for name in raw_names):
            raise ModelTrainingExecutionError(
                message="후보 모델 식별명 목록(model_names)이 비어 있거나 빈 문자열을 포함하고 있습니다.",
                model_name=ensemble_name,
            )
        if len(set(raw_names)) != len(raw_names):
            raise ModelTrainingExecutionError(
                message=f"후보 모델 식별명 목록(model_names)에 중복된 이름이 존재합니다: {raw_names}",
                model_name=ensemble_name,
            )
        resolved_names = raw_names

    # 2. base_models가 함께 제공된 경우 키 집합 일치 여부를 검증하거나 후보 목록으로 채택
    if base_models:
        base_model_keys: List[str] = [str(name).strip() for name in base_models.keys()]
        if any(not name for name in base_model_keys):
            raise ModelTrainingExecutionError(
                message="베이스 모델 딕셔너리(base_models)에 빈 모델 식별명이 포함되어 있습니다.",
                model_name=ensemble_name,
            )
        if resolved_names and set(resolved_names) != set(base_model_keys):
            raise ModelTrainingExecutionError(
                message=(
                    "지정된 model_names와 base_models의 모델 식별명 집합이 일치하지 않습니다: "
                    f"model_names={resolved_names}, base_models={base_model_keys}"
                ),
                model_name=ensemble_name,
            )
        if not resolved_names:
            resolved_names = base_model_keys

    # 3. 둘 다 없고 weights만 제공된 경우 가중치 매핑 키로부터 후보 목록 추출
    if not resolved_names and weights:
        weight_keys: List[str] = [str(name).strip() for name in weights.keys()]
        if any(not name for name in weight_keys):
            raise ModelTrainingExecutionError(
                message="가중치 매핑(weights)에 빈 모델 식별명이 포함되어 있습니다.",
                model_name=ensemble_name,
            )
        resolved_names = weight_keys

    return resolved_names


def _align_candidate_weights(
    weights: Mapping[str, float],
    candidate_names: Sequence[str],
    pruned_models: Sequence[str],
    normalize: bool,
    negative_tolerance: float,
    ensemble_name: str,
) -> Dict[str, float]:
    """입력 가중치 매핑의 키 정합성·유한수를 검증하고 후보 스키마 순서로 정렬합니다."""
    # 1. 입력 가중치 키 변환 및 미등록 모델 유입 여부 Strict Fail-Fast 검증
    candidate_set: Set[str] = set(candidate_names)
    pruned_set: Set[str] = set(pruned_models)
    parsed_weights: Dict[str, float] = {}

    for raw_name, raw_weight in weights.items():
        model_key: str = str(raw_name)
        if model_key not in candidate_set:
            raise ModelTrainingExecutionError(
                message=f"후보 스키마에 등록되지 않은 베이스 모델 가중치가 유입되었습니다: '{model_key}'",
                model_name=ensemble_name,
            )
        try:
            numeric_weight: float = float(raw_weight)
        except (TypeError, ValueError) as error:
            raise ModelTrainingExecutionError(
                message=f"모델 '{model_key}'의 가중치를 실수형으로 변환할 수 없습니다: {raw_weight}",
                model_name=ensemble_name,
                original_exception=error,
            ) from error

        if not np.isfinite(numeric_weight):
            raise ModelTrainingExecutionError(
                message=f"모델 '{model_key}'의 가중치에 결측치(NaN) 또는 무한대(Inf)가 포함되어 있습니다.",
                model_name=ensemble_name,
            )
        parsed_weights[model_key] = numeric_weight

    # 2. 가지치기되지 않은 생존 후보 모델이 가중치 매핑에서 누락되었는지 확인
    missing_unpruned: List[str] = [
        name
        for name in candidate_names
        if name not in pruned_set and name not in parsed_weights
    ]
    if missing_unpruned:
        raise ModelTrainingExecutionError(
            message=f"가중치 매핑에 미가지치기 후보 모델이 누락되었습니다: {missing_unpruned}",
            model_name=ensemble_name,
        )

    # 3. 가지치기 모델에 대한 양수 가중치 충돌을 검증하고 후보 순서대로 가중치 정렬
    aligned_weights: Dict[str, float] = {}
    for name in candidate_names:
        if name in pruned_set:
            assigned_weight: float = parsed_weights.get(name, 0.0)
            if not normalize and assigned_weight > negative_tolerance:
                raise ModelTrainingExecutionError(
                    message=(
                        f"가지치기(Pruning)로 격리된 모델 '{name}'에 양수 가중치"
                        f"({assigned_weight})를 할당할 수 없습니다."
                    ),
                    model_name=ensemble_name,
                )
            aligned_weights[name] = 0.0
        else:
            aligned_weights[name] = parsed_weights[name]

    return aligned_weights


def _validate_and_project_simplex_weights(
    aligned_weights: Mapping[str, float],
    normalize: bool,
    sum_tolerance: float,
    negative_tolerance: float,
    ensemble_name: str,
) -> Dict[str, float]:
    """가중치 벡터의 비음수성(w_i >= 0)과 총합 1(∑w_i = 1) Simplex 제약을 검증하고 확정합니다."""
    # 1. 허용 오차를 초과하는 음수 가중치를 차단하고 미세 부동소수점 음수 노이즈만 0.0으로 보정
    non_negative_weights: Dict[str, float] = {}
    for name, weight_value in aligned_weights.items():
        if weight_value < -negative_tolerance:
            raise ModelTrainingExecutionError(
                message=(
                    f"Simplex 비음수 제약(w_i >= 0) 위배: 모델 '{name}'의 가중치가 "
                    f"음수({weight_value:.8f})입니다."
                ),
                model_name=ensemble_name,
            )
        non_negative_weights[name] = 0.0 if weight_value < 0.0 else float(weight_value)

    # 2. 가중치 총합 산출 및 양수 합계 유효성 검증
    weight_sum: float = float(sum(non_negative_weights.values()))
    if weight_sum <= MIN_PREDICTION_STD_TOLERANCE:
        raise ModelTrainingExecutionError(
            message="모든 후보 모델의 가중치 합계가 0 이하이므로 Simplex 결합을 수행할 수 없습니다.",
            model_name=ensemble_name,
        )

    # 3. 엄격 검증 모드(normalize=False)일 경우 총합이 1.0 허용 오차 이내인지 검증
    if not normalize and abs(weight_sum - 1.0) > sum_tolerance:
        raise ModelTrainingExecutionError(
            message=(
                f"Simplex 총합 제약(∑w_i = 1) 위배: 현재 가중치 합계={weight_sum:.8f} "
                f"(허용 오차=±{sum_tolerance:.1e})"
            ),
            model_name=ensemble_name,
        )

    # 4. 부동소수점 누적 오차를 제거하여 정확히 ∑w_i = 1.0을 만족하는 가중치 딕셔너리 반환
    return {
        name: (weight_value / weight_sum if weight_value > 0.0 else 0.0)
        for name, weight_value in non_negative_weights.items()
    }


def _build_uniform_simplex_weights(
    candidate_names: Sequence[str],
    pruned_models: Sequence[str],
    ensemble_name: str,
) -> Dict[str, float]:
    """가지치기되지 않은 생존 후보 모델들에 동일한 1/K 균등 가중치를 생성합니다."""
    # 1. 가지치기 목록을 제외한 생존 후보 모델 목록 확보
    pruned_set: Set[str] = set(pruned_models)
    survived_names: List[str] = [
        name for name in candidate_names if name not in pruned_set
    ]
    if not survived_names:
        raise ModelTrainingExecutionError(
            message="균등 가중치를 할당할 생존 후보 베이스 모델이 존재하지 않습니다.",
            model_name=ensemble_name,
        )

    # 2. 생존 모델에는 1/K을, 가지치기된 모델에는 0.0을 부여한 딕셔너리 반환
    uniform_weight: float = 1.0 / float(len(survived_names))
    return {
        name: (uniform_weight if name not in pruned_set else 0.0)
        for name in candidate_names
    }


def _compute_linear_combination(
    active_predictions: np.ndarray,
    active_weights: np.ndarray,
    ensemble_name: str,
) -> np.ndarray:
    """활성 베이스 모델들의 2D 예측 배열과 활성 가중치 벡터의 선형 내적을 산출합니다."""
    # 1. 활성 가중치 벡터 합계 검증 및 미세 절삭 오차 보정을 위한 재정규화
    active_weight_sum: float = float(np.sum(active_weights))
    if active_weight_sum <= MIN_PREDICTION_STD_TOLERANCE:
        raise ModelTrainingExecutionError(
            message="선형 결합을 수행할 활성 가중치 벡터의 합계가 0 이하입니다.",
            model_name=ensemble_name,
        )
    normalized_weights: np.ndarray = active_weights / active_weight_sum

    # 2. 행렬-벡터 내적(@) 연산으로 1D 결합 예측 배열 반환
    return np.asarray(active_predictions @ normalized_weights, dtype=np.float64)