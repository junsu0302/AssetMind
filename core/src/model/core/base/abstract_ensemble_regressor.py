import copy
from abc import abstractmethod
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import joblib
import numpy as np
import pandas as pd

from src.exceptions import ModelTrainingExecutionError
from src.model.core.base.abstract_regressor import (
    DEFAULT_RANDOM_STATE,
    FEATURE_IMPORTANCE_SERIES_NAME,
    AbstractRegressor,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [앙상블 추상 모델 기본 식별 및 추론 활성화 제어 설정]
DEFAULT_ENSEMBLE_MODEL_NAME: str = "AbstractEnsembleRegressor"  # 앙상블 회귀 추정기 기본 식별 명칭
DEFAULT_ACTIVE_WEIGHT_THRESHOLD: float = 1e-6  # 활성 베이스 모델 판정을 위한 최소 가중치 임계값
MIN_PREDICTION_STD_TOLERANCE: float = 1e-12  # 예측 행렬 전 모델 상수 붕괴 및 수치 합계 0 판정 허용 오차

# [앙상블 공통 생명주기 제어 기본 하이퍼파라미터 템플릿]
DEFAULT_ENSEMBLE_PARAMS: Dict[str, Any] = {
    "fit_base_models": False,  # fit() 호출 시 사전 학습된 베이스 모델 재학습 여부 기본값
    "active_weight_threshold": DEFAULT_ACTIVE_WEIGHT_THRESHOLD,  # 추론 참여 최소 가중치 임계값
}


# ==============================================================================
# Public API Functions
# ==============================================================================
class AbstractEnsembleRegressor(AbstractRegressor):
    """이종(ML/DL) 회귀 모델 결합 및 구조적 가지치기(Pruning)를 지원하는 앙상블 추상 기본 클래스.

    AbstractRegressor의 공통 인터페이스(fit, predict, save_artifact, load_artifact,
    get_feature_importance)를 상속받아 준수하며, 사전 산출된 가중치 적합(fit_weights),
    가중치 및 과적합 감사 메타데이터 조회(get_weights, get_audit_metadata),
    열등·중복 모델 가지치기(prune_models), 활성 모델 추론 수집(collect_base_predictions),
    2D 예측 행렬 직접 결합(predict_from_matrix) 및 ML/DL 복합 직렬화를 전담합니다.

    Attributes:
        base_models (Dict[str, AbstractRegressor]): 결합 대상 베이스 모델 딕셔너리.
        weights (Dict[str, float]): 베이스 모델별 결합 가중치 딕셔너리.
        pruned_models (List[str]): 가지치기(Pruning)를 통해 비활성화 격리된 모델 식별명 목록.
        audit_metadata (Dict[str, Any]): 최적화 및 과적합 검증 감사 메타데이터 불변 사본.
    """

    def __init__(
        self,
        base_models: Optional[Dict[str, AbstractRegressor]] = None,
        weights: Optional[Dict[str, float]] = None,
        pruned_models: Optional[Sequence[str]] = None,
        model_name: str = DEFAULT_ENSEMBLE_MODEL_NAME,
        random_state: int = DEFAULT_RANDOM_STATE,
        audit_metadata: Optional[Mapping[str, Any]] = None,
        **hyperparameters: Any,
    ) -> None:
        """AbstractEnsembleRegressor 인스턴스와 베이스 모델, 가중치 및 메타데이터 상태를 초기화합니다.

        Args:
            base_models (Optional[Dict[str, AbstractRegressor]]): 모델 식별명을 키로 하고
                AbstractRegressor 인스턴스를 값으로 갖는 베이스 모델 딕셔너리. 기본값은 None.
            weights (Optional[Dict[str, float]]): 모델 식별명을 키로 하는 결합 가중치 딕셔너리.
                기본값은 None.
            pruned_models (Optional[Sequence[str]]): 사전 가지치기된 비활성 모델명 시퀀스.
                기본값은 None.
            model_name (str): 앙상블 모델 고유 식별 명칭. 기본값은 DEFAULT_ENSEMBLE_MODEL_NAME.
            random_state (int): 재현성 제어를 위한 난수 시드. 기본값은 DEFAULT_RANDOM_STATE.
            audit_metadata (Optional[Mapping[str, Any]]): 최적화·과적합 검증 감사 메타데이터 매핑.
                기본값은 None.
            **hyperparameters (Any): 앙상블 학습 및 결합 제어용 하이퍼파라미터.
        """
        # 1. 기본 하이퍼파라미터 사본에 외부 주입 커스텀 하이퍼파라미터 병합
        merged_hyperparameters: Dict[str, Any] = self._merge_hyperparameters(
            default_params=DEFAULT_ENSEMBLE_PARAMS,
            custom_params=hyperparameters,
        )

        # 2. 상위 추상 클래스(AbstractRegressor) 공통 메타데이터 초기화
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            **merged_hyperparameters,
        )

        # 3. 베이스 모델 컨테이너, 가중치, 가지치기 목록 및 감사 메타데이터(깊은 복사본) 초기화
        self.base_models: Dict[str, AbstractRegressor] = (
            dict(base_models) if base_models is not None else {}
        )
        self.weights: Dict[str, float] = (
            {str(name): float(weight_value) for name, weight_value in weights.items()}
            if weights is not None
            else {}
        )
        self.pruned_models: List[str] = _sanitize_pruned_model_list(
            pruned_models=pruned_models,
            candidate_names=self._get_candidate_model_names(),
        )
        self.audit_metadata: Dict[str, Any] = (
            copy.deepcopy(dict(audit_metadata)) if audit_metadata is not None else {}
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> "AbstractEnsembleRegressor":
        """결합기를 적합하고 설정에 따라 활성 베이스 모델을 학습하거나 상태를 동기화합니다.

        Args:
            X_train (pd.DataFrame): 훈련용 2D 피처 행렬.
            y_train (pd.Series): 훈련용 1D 타겟 시계열.
            X_val (Optional[pd.DataFrame]): 검증용 2D 피처 행렬. 기본값은 None.
            y_val (Optional[pd.Series]): 검증용 1D 타겟 시리즈. 기본값은 None.
            sample_weight (Optional[pd.Series]): 관측치별 중요도 가중치. 기본값은 None.
            **kwargs (Any): 하위 결합기 또는 베이스 모델에 전달할 런타임 제어 인자.

        Returns:
            AbstractEnsembleRegressor: 학습 및 동기화가 완료된 앙상블 인스턴스 자신(self).

        Raises:
            ModelTrainingExecutionError: 입력 데이터 결손, 베이스 모델 미비 또는 학습 실패 시.
        """
        # 1. 학습·검증 데이터셋 및 베이스 모델 컨테이너의 정합성 선제 검증
        self._validate_train_data(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            sample_weight=sample_weight,
        )
        self._validate_base_models()

        try:
            # 2. 학습 피처 컬럼 순서 기록 및 하위 결합기(가중치 또는 메타 모델) 적합
            self.feature_names = X_train.columns.tolist()
            self._fit_combiner(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                **kwargs,
            )

            # 3. 활성 베이스 모델의 신규 학습 집행 또는 사전 학습 상태 검증 및 동기화
            self._fit_or_sync_base_models(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                sample_weight=sample_weight,
                **kwargs,
            )

            # 4. 학습 완료 상태 플래그 활성화 및 인스턴스 반환
            self.is_fitted = True
            return self
        except ModelTrainingExecutionError:
            raise
        except Exception as error:
            raise ModelTrainingExecutionError(
                message=f"'{self.model_name}' 앙상블 모델 학습 중 오류 발생: {str(error)}",
                model_name=self.model_name,
                hyperparameters=self.hyperparameters,
                original_exception=error,
            ) from error

    def fit_weights(
        self,
        weights: Mapping[str, float],
        audit_metadata: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> "AbstractEnsembleRegressor":
        """사전 산출된 결합 가중치와 과적합 감사 메타데이터를 검증·적합하고 추론 가능 상태로 전환합니다.

        사전 최적화된 베이스 모델들의 재학습 없이 OOF 예측 행렬 기반으로 도출된 가중치를
        앙상블 결합기에 주입할 때 사용하는 공식 생명주기 메서드입니다.

        Args:
            weights (Mapping[str, float]): 베이스 모델 식별명을 키로 하는 결합 가중치 매핑.
            audit_metadata (Optional[Mapping[str, Any]]): 최적화 및 과적합 검증 감사 메타데이터.
                None일 경우 기존 메타데이터를 유지합니다. 기본값은 None.
            **kwargs (Any): 하위 구체 결합기의 가중치 검증·정규화 제어용 추가 인자.

        Returns:
            AbstractEnsembleRegressor: 가중치 적합 및 상태 전환이 완료된 인스턴스 자신(self).

        Raises:
            ModelTrainingExecutionError: 가중치 매핑이 비어 있거나 제약 조건 위배 또는 활성 모델 부재 시.
        """
        # 1. 입력 가중치 매핑의 기본 유효성 및 등록된 베이스 모델 컨테이너 정합성 검증
        if weights is None or not isinstance(weights, Mapping) or len(weights) == 0:
            raise ModelTrainingExecutionError(
                message="적합할 결합 가중치(weights) 매핑이 비어 있거나 유효하지 않습니다.",
                model_name=self.model_name,
            )
        if self.base_models:
            self._validate_base_models()

        try:
            # 2. 하위 구체 클래스의 가중치 제약 조건 검증 및 가중치 상태 반영
            self.weights = self._fit_weights(weights=weights, **kwargs)

            # 3. 최소 1개 이상의 활성 모델 생존 확인 및 사전 학습 베이스 모델 피처 스키마 동기화
            if not self.get_active_model_names():
                raise ModelTrainingExecutionError(
                    message="가중치 적합 결과 추론에 참여할 활성 베이스 모델이 존재하지 않습니다.",
                    model_name=self.model_name,
                )
            self._sync_prefitted_base_models()

            # 4. 감사 메타데이터 불변 사본(deepcopy) 기록 및 적합 완료 플래그 활성화
            if audit_metadata is not None:
                self.audit_metadata = copy.deepcopy(dict(audit_metadata))
            self.is_fitted = True
            return self
        except ModelTrainingExecutionError:
            raise
        except Exception as error:
            raise ModelTrainingExecutionError(
                message=f"'{self.model_name}' 앙상블 가중치 적합 중 오류 발생: {str(error)}",
                model_name=self.model_name,
                hyperparameters=self.hyperparameters,
                original_exception=error,
            ) from error

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """활성 베이스 모델들의 추론을 수행하고 결합된 최종 예측값 시리즈를 반환합니다.

        Args:
            X_test (pd.DataFrame): 추론을 수행할 2D 피처 행렬.

        Returns:
            pd.Series: X_test 인덱스가 보존된 1D 앙상블 예측값 시리즈.

        Raises:
            ModelNotFittedError: 앙상블 또는 활성 베이스 모델이 학습되지 않은 경우.
            ModelTrainingExecutionError: 입력 피처 불일치 또는 추론 결합 중 오류 발생 시.
        """
        # 1. 모델 학습 완료 여부 검증 및 활성 베이스 모델 예측 행렬 수집
        self._validate_fitted_state(operation_name="predict")
        base_prediction_matrix: pd.DataFrame = self.collect_base_predictions(
            X_test=X_test,
            only_active=True,
        )

        # 2. 예측 행렬 결합 인터페이스를 재사용하여 원본 인덱스가 보존된 Series 반환
        return self.predict_from_matrix(prediction_matrix=base_prediction_matrix)

    def collect_base_predictions(
        self,
        X_test: pd.DataFrame,
        only_active: bool = True,
    ) -> pd.DataFrame:
        """베이스 모델들의 개별 추론을 수행하여 모델명을 컬럼으로 갖는 2D 예측 행렬을 반환합니다.

        외부 옵티마이저나 평가 엔진이 캡슐화를 침해하지 않고 개별 베이스 모델들의
        추론 행렬을 안전하게 수집할 수 있도록 제공하는 공개 인터페이스입니다.

        Args:
            X_test (pd.DataFrame): 추론을 수행할 2D 피처 행렬.
            only_active (bool): 가지치기되지 않고 가중치가 활성 임계값을 초과하는 모델만
                추론할지 여부. False일 경우 등록된 전체 베이스 모델을 추론합니다. 기본값은 True.

        Returns:
            pd.DataFrame: X_test 인덱스와 모델명 컬럼을 갖는 2D 예측 행렬.

        Raises:
            ModelNotFittedError: 앙상블 또는 대상 베이스 모델이 학습되지 않은 경우.
            ModelTrainingExecutionError: 입력 피처 불일치 또는 개별 모델 추론 실패 시.
        """
        # 1. 모델 학습 완료 상태 검증 및 학습 피처 스키마에 맞춘 입력 데이터 정렬
        self._validate_fitted_state(operation_name="collect_base_predictions")
        aligned_features: pd.DataFrame = self._align_predict_features(X_test=X_test)

        try:
            # 2. 대상 베이스 모델 집합을 선별하고 순차 추론하여 2D 예측 행렬 반환
            target_models: Dict[str, AbstractRegressor] = (
                self._get_active_base_models()
                if only_active
                else dict(self.base_models)
            )
            return self._collect_base_predictions(
                X_test=aligned_features,
                target_models=target_models,
            )
        except ModelTrainingExecutionError:
            raise
        except Exception as error:
            raise ModelTrainingExecutionError(
                message=f"'{self.model_name}' 베이스 모델 예측 행렬 수집 중 오류 발생: {str(error)}",
                model_name=self.model_name,
                original_exception=error,
            ) from error

    def predict_from_matrix(self, prediction_matrix: pd.DataFrame) -> pd.Series:
        """사전 산출된 베이스 모델 예측 행렬(OOF/Test 등)을 입력받아 결합 예측값 시리즈를 반환합니다.

        가중치 최적화 및 평가 감사 시 개별 베이스 모델의 반복 추론 없이
        즉시 앙상블 예측치를 산출하기 위해 재사용되는 고속 추론 인터페이스입니다.

        Args:
            prediction_matrix (pd.DataFrame): 베이스 모델명을 컬럼으로 갖는 2D 예측값 데이터프레임.

        Returns:
            pd.Series: prediction_matrix 인덱스가 보존된 1D 앙상블 예측값 시리즈.

        Raises:
            ModelNotFittedError: 앙상블 결합기가 적합되지 않은 상태에서 호출된 경우.
            ModelTrainingExecutionError: 예측 행렬 차원·결측치·상수 붕괴 위배 또는 결합 실패 시.
        """
        # 1. 결합기 적합 완료 상태 및 입력 2D 예측 행렬의 무결성 검증
        self._validate_fitted_state(operation_name="predict_from_matrix")
        self._validate_prediction_matrix(prediction_matrix=prediction_matrix)

        try:
            # 2. 하위 구체 클래스의 결합 알고리즘을 호출하여 1D 예측 배열 산출 및 출력 규격 검증
            raw_predictions: np.ndarray = self._combine_predictions(
                prediction_matrix=prediction_matrix
            )
            if (
                raw_predictions.ndim != 1
                or len(raw_predictions) != len(prediction_matrix)
                or not np.all(np.isfinite(raw_predictions))
            ):
                raise ModelTrainingExecutionError(
                    message=(
                        "결합된 1D 예측 배열의 행 길이 또는 유한수 무결성이 위배되었습니다: "
                        f"expected=({len(prediction_matrix)},), actual={raw_predictions.shape}"
                    ),
                    model_name=self.model_name,
                )

            # 3. 원본 시계열 인덱스가 보존된 표준 Series 포맷으로 변환하여 반환
            return self._format_prediction_series(
                predictions=raw_predictions,
                index=prediction_matrix.index,
            )
        except ModelTrainingExecutionError:
            raise
        except Exception as error:
            raise ModelTrainingExecutionError(
                message=f"'{self.model_name}' 예측 행렬 결합 중 오류 발생: {str(error)}",
                model_name=self.model_name,
                original_exception=error,
            ) from error

    def prune_models(
        self,
        model_names_to_prune: Sequence[str],
        replace: bool = False,
    ) -> "AbstractEnsembleRegressor":
        """지정된 열등·중복 베이스 모델들을 구조적으로 가지치기(Pruning)하고 가중치를 재정렬합니다.

        Args:
            model_names_to_prune (Sequence[str]): 가지치기하여 비활성화할 모델 식별명 시퀀스.
            replace (bool): 기존 가지치기 목록을 덮어쓸지 여부(False면 누적 병합). 기본값은 False.

        Returns:
            AbstractEnsembleRegressor: 가지치기 및 가중치 재정규화가 반영된 인스턴스 자신(self).

        Raises:
            ModelTrainingExecutionError: 미등록 모델명이 입력되었거나 전체 모델이 모두 탈락하는 경우.
        """
        # 1. 후보 모델 목록을 기준으로 가지치기 요청 모델명의 유효성 및 전량 탈락 방지 검증
        candidate_names: List[str] = self._get_candidate_model_names()
        self.pruned_models = _resolve_updated_pruned_models(
            current_pruned=self.pruned_models,
            requested_pruned=model_names_to_prune,
            candidate_names=candidate_names,
            replace=replace,
            model_name=self.model_name,
        )

        # 2. 가중치가 존재하는 경우 탈락 모델을 0.0으로 마스킹하고 하위 결합기 규격으로 재정규화 반영
        if self.weights:
            masked_weights: Dict[str, float] = _apply_pruning_mask_to_weights(
                weights=self.weights,
                pruned_models=self.pruned_models,
                candidate_names=candidate_names,
            )
            self.weights = self._fit_weights(weights=masked_weights)

        return self

    def restore_pruned_models(self) -> "AbstractEnsembleRegressor":
        """적용된 가지치기(Pruning) 상태를 초기화하여 전체 베이스 모델을 후보군으로 복원합니다.

        Returns:
            AbstractEnsembleRegressor: 가지치기 목록이 초기화된 인스턴스 자신(self).
        """
        # 1. 가지치기 격리 목록을 비우고 인스턴스 반환
        self.pruned_models = []
        return self

    def get_weights(self, only_active: bool = False) -> Dict[str, float]:
        """내부 결합 가중치 딕셔너리의 안전한 사본을 반환합니다.

        Args:
            only_active (bool): 가지치기되지 않고 활성 임계값을 초과하는 생존 모델의 가중치만
                반환할지 여부. False일 경우 전체 후보 모델 가중치를 반환합니다. 기본값은 False.

        Returns:
            Dict[str, float]: 모델 식별명을 키로 하고 가중치를 값으로 갖는 딕셔너리 사본.
        """
        # 1. 가중치가 미설정된 상태이면 빈 딕셔너리 반환
        if not self.weights:
            return {}

        # 2. 활성 모델 필터링 여부에 따라 외부 오염이 차단된 새 딕셔너리 사본 생성 및 반환
        if only_active:
            active_name_set: Set[str] = set(self.get_active_model_names())
            return {
                name: float(weight_value)
                for name, weight_value in self.weights.items()
                if name in active_name_set
            }
        return {
            name: float(weight_value)
            for name, weight_value in self.weights.items()
        }

    def get_active_model_names(self) -> List[str]:
        """가지치기되지 않고 활성 가중치 임계값을 초과하는 생존 모델명 목록을 반환합니다.

        Returns:
            List[str]: 현재 앙상블 추론에 참여하는 활성 베이스 모델 식별명 리스트.
        """
        # 1. 활성 가중치 임계값 조회 후 후보 모델 중 미가지치기·활성 가중치 충족 모델명 추출
        threshold: float = float(
            self.hyperparameters.get(
                "active_weight_threshold",
                DEFAULT_ACTIVE_WEIGHT_THRESHOLD,
            )
        )
        return _resolve_active_model_names(
            candidate_names=self._get_candidate_model_names(),
            weights=self.weights,
            pruned_models=self.pruned_models,
            active_weight_threshold=threshold,
        )

    def get_audit_metadata(self) -> Dict[str, Any]:
        """보관된 최적화 및 과적합 검증 감사 메타데이터의 불변 깊은 복사본을 반환합니다.

        Returns:
            Dict[str, Any]: Purged OOB Gap, 유효 시행 횟수(N_eff) DSR 등 감사 메타데이터 사본.
        """
        # 1. 외부 참조에 의한 내부 메타데이터 변조를 막기 위해 깊은 복사본 반환
        return copy.deepcopy(self.audit_metadata)

    def get_feature_importance(self) -> pd.Series:
        """활성 베이스 모델들의 피처 중요도를 스케일 정규화 후 가중 합산하여 반환합니다.

        Returns:
            pd.Series: 피처명을 인덱스로 가지며 내림차순 정렬된 가중 통합 피처 중요도 시리즈.

        Raises:
            ModelNotFittedError: 모델이 학습되지 않은 상태에서 호출된 경우.
        """
        # 1. 모델 학습 완료 상태 검증
        self._validate_fitted_state(operation_name="get_feature_importance")

        # 2. 활성 베이스 모델별 중요도를 L1 정규화한 뒤 가중 평균하여 반환
        active_models: Dict[str, AbstractRegressor] = self._get_active_base_models()
        return _aggregate_weighted_importance(
            active_models=active_models,
            weights=self.weights,
            feature_names=self.feature_names,
        )

    # --------------------------------------------------------------------------
    # Internal Helper Functions (Class Methods)
    # --------------------------------------------------------------------------
    @abstractmethod
    def _fit_combiner(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> None:
        """하위 앙상블 전략에 따라 학습 데이터로부터 결합 가중치 또는 메타 추정기를 적합합니다."""
        pass

    @abstractmethod
    def _fit_weights(
        self,
        weights: Mapping[str, float],
        **kwargs: Any,
    ) -> Dict[str, float]:
        """하위 앙상블의 수리적 제약 조건에 따라 외부 가중치 매핑을 검증하고 확정합니다."""
        pass

    @abstractmethod
    def _combine_predictions(
        self,
        prediction_matrix: pd.DataFrame,
    ) -> np.ndarray:
        """베이스 모델들의 2D 예측 행렬을 결합하여 1차원 실수형 예측 배열을 산출합니다."""
        pass

    def _get_candidate_model_names(self) -> List[str]:
        """현재 앙상블에 등록된 전체 후보 베이스 모델 식별명 리스트를 추출합니다."""
        # 1. base_models 키를 우선 참조하고 없을 경우 weights 키 목록을 반환
        if self.base_models:
            return list(self.base_models.keys())
        if self.weights:
            return list(self.weights.keys())
        return []

    def _validate_base_models(self) -> None:
        """베이스 모델 컨테이너의 비어 있음 여부와 AbstractRegressor 상속 정합성을 검증합니다."""
        # 1. 베이스 모델 딕셔너리가 비어 있는지 확인
        if not self.base_models:
            raise ModelTrainingExecutionError(
                message="앙상블을 구성할 베이스 모델(base_models)이 비어 있습니다.",
                model_name=self.model_name,
            )

        # 2. 모든 베이스 모델이 AbstractRegressor 인터페이스를 상속하는지 확인
        invalid_models: List[str] = [
            name
            for name, model in self.base_models.items()
            if not isinstance(model, AbstractRegressor)
        ]
        if invalid_models:
            raise ModelTrainingExecutionError(
                message=(
                    "AbstractRegressor를 상속하지 않은 유효하지 않은 "
                    f"베이스 모델이 포함되어 있습니다: {invalid_models}"
                ),
                model_name=self.model_name,
            )

    def _get_active_base_models(self) -> Dict[str, AbstractRegressor]:
        """가지치기에서 생존하고 가중치가 활성 임계값을 초과하는 베이스 모델 부분집합을 반환합니다."""
        # 1. 베이스 모델이 없는 OOF 전용 모드인 경우 빈 딕셔너리 반환
        if not self.base_models:
            return {}

        # 2. 활성 모델 식별명 목록에 해당하는 베이스 모델만 순서대로 필터링하여 반환
        active_names: List[str] = self.get_active_model_names()
        return {
            name: self.base_models[name]
            for name in active_names
            if name in self.base_models
        }

    def _sync_prefitted_base_models(self) -> None:
        """사전 학습된 활성 베이스 모델로부터 앙상블의 입력 피처 스키마를 동기화합니다."""
        # 1. 베이스 모델 컨테이너가 없는 OOF 행렬 전용 모드이면 동기화 생략
        if not self.base_models:
            return

        # 2. 피처명이 미설정된 경우 사전 학습된 활성 베이스 모델에서 피처 컬럼 목록 복원
        if not self.feature_names:
            active_models: Dict[str, AbstractRegressor] = self._get_active_base_models()
            for base_model in active_models.values():
                if base_model.is_fitted and base_model.feature_names:
                    self.feature_names = list(base_model.feature_names)
                    break

    def _fit_or_sync_base_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> None:
        """설정에 따라 활성 베이스 모델을 새로 학습하거나 사전 학습된 모델의 상태를 검증합니다."""
        # 1. 활성 베이스 모델 추출 및 존재 여부 확인
        active_models: Dict[str, AbstractRegressor] = self._get_active_base_models()
        if not active_models:
            raise ModelTrainingExecutionError(
                message="활성 가중치를 가진 베이스 모델이 존재하지 않습니다.",
                model_name=self.model_name,
            )

        # 2. fit_base_models 옵션 또는 미학습 여부에 따라 학습 집행 및 피처 메타데이터 동기화
        should_fit_base: bool = bool(
            self.hyperparameters.get(
                "fit_base_models",
                DEFAULT_ENSEMBLE_PARAMS["fit_base_models"],
            )
        )
        for _, base_model in active_models.items():
            if should_fit_base or not base_model.is_fitted:
                base_model.fit(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    sample_weight=sample_weight,
                )
            elif not base_model.feature_names and self.feature_names:
                base_model.feature_names = list(self.feature_names)

    def _collect_base_predictions(
        self,
        X_test: pd.DataFrame,
        target_models: Optional[Dict[str, AbstractRegressor]] = None,
    ) -> pd.DataFrame:
        """대상 베이스 모델들의 추론을 순차 실행하여 모델명을 컬럼으로 갖는 2D 예측 행렬을 생성합니다."""
        # 1. 추론 대상 모델 목록 확보 및 유효성 검증
        models_to_predict: Dict[str, AbstractRegressor] = (
            target_models
            if target_models is not None
            else self._get_active_base_models()
        )
        if not models_to_predict:
            raise ModelTrainingExecutionError(
                message="추론을 수행할 대상 베이스 모델이 존재하지 않습니다.",
                model_name=self.model_name,
            )

        # 2. 각 베이스 모델의 추론 시리즈를 수집하여 단일 DataFrame으로 병합 반환
        predictions_by_model: Dict[str, pd.Series] = {
            model_name: base_model.predict(X_test=X_test)
            for model_name, base_model in models_to_predict.items()
        }
        return pd.DataFrame(
            data=predictions_by_model,
            index=X_test.index,
            dtype=np.float64,
        )

    def _validate_prediction_matrix(
        self,
        prediction_matrix: pd.DataFrame,
    ) -> None:
        """예측 행렬의 2D 차원, 고유 컬럼, 활성 모델 포함, 유한수 및 분산 정합성을 검증합니다."""
        # 1. 입력 예측 행렬의 2D DataFrame 타입, 비어 있음 여부 및 중복 컬럼 검증
        if not isinstance(prediction_matrix, pd.DataFrame) or prediction_matrix.ndim != 2:
            raise ModelTrainingExecutionError(
                message="앙상블 결합을 위한 입력 예측 행렬(prediction_matrix)은 2D DataFrame이어야 합니다.",
                model_name=self.model_name,
            )
        if prediction_matrix.empty:
            raise ModelTrainingExecutionError(
                message="앙상블 결합을 위한 입력 예측 행렬(prediction_matrix)이 비어 있습니다.",
                model_name=self.model_name,
            )
        if prediction_matrix.columns.duplicated().any():
            duplicated_columns: List[str] = (
                prediction_matrix.columns[prediction_matrix.columns.duplicated()]
                .unique()
                .tolist()
            )
            raise ModelTrainingExecutionError(
                message=f"예측 행렬에 중복된 베이스 모델 컬럼명이 포함되어 있습니다: {duplicated_columns}",
                model_name=self.model_name,
            )

        # 2. 활성 베이스 모델에 해당하는 컬럼이 예측 행렬에 모두 존재하는지 확인
        active_model_names: List[str] = self.get_active_model_names()
        if not active_model_names:
            raise ModelTrainingExecutionError(
                message="예측 행렬을 결합할 활성 베이스 모델이 존재하지 않습니다.",
                model_name=self.model_name,
            )

        missing_columns: List[str] = [
            name
            for name in active_model_names
            if name not in prediction_matrix.columns
        ]
        if missing_columns:
            raise ModelTrainingExecutionError(
                message=f"예측 행렬에 활성 베이스 모델 컬럼이 누락되었습니다: {missing_columns}",
                model_name=self.model_name,
            )

        # 3. 활성 모델 예측치의 실수형 변환, 결측치(NaN), 무한대(Inf) 및 전 모델 상수 붕괴 검증
        try:
            active_values: np.ndarray = prediction_matrix[active_model_names].to_numpy(
                dtype=np.float64
            )
        except (TypeError, ValueError) as error:
            raise ModelTrainingExecutionError(
                message=f"예측 행렬 내 활성 모델 예측값을 실수형으로 변환할 수 없습니다: {str(error)}",
                model_name=self.model_name,
                original_exception=error,
            ) from error

        if not np.all(np.isfinite(active_values)):
            raise ModelTrainingExecutionError(
                message="예측 행렬 내 활성 모델 예측값에 결측치(NaN) 또는 무한대(Inf)가 포함되어 있습니다.",
                model_name=self.model_name,
            )
        if active_values.shape[0] > 1:
            column_standard_deviations: np.ndarray = np.std(active_values, axis=0)
            if np.all(column_standard_deviations <= MIN_PREDICTION_STD_TOLERANCE):
                raise ModelTrainingExecutionError(
                    message="모든 활성 베이스 모델의 예측값이 분산 0(상수)으로 붕괴되었습니다.",
                    model_name=self.model_name,
                )

    def _serialize_artifact(self, model_artifact_path: str) -> None:
        """DL 베이스 모델의 신경망을 CPU로 안전 변환한 뒤 앙상블 객체를 직렬화하여 저장합니다."""
        # 1. 이종 환경 역직렬화 호환성을 위해 적재된 PyTorch 신경망을 CPU로 임시 이동
        original_devices: Dict[str, str] = {}
        try:
            for model_name, base_model in self.base_models.items():
                network = getattr(base_model, "network", None)
                if network is not None and hasattr(network, "to"):
                    original_devices[model_name] = getattr(
                        base_model, "device", "cpu"
                    )
                    network.to("cpu")
                    base_model.device = "cpu"

            # 2. 전체 앙상블 인스턴스를 joblib으로 직렬화 저장
            joblib.dump(self, model_artifact_path)
        finally:
            # 3. 메모리 상의 기존 DL 베이스 모델 디바이스 상태를 원상 복구
            for model_name, original_device in original_devices.items():
                base_model = self.base_models[model_name]
                network = getattr(base_model, "network", None)
                if network is not None and hasattr(network, "to"):
                    network.to(original_device)
                    base_model.device = original_device

    @classmethod
    def _deserialize_artifact(
        cls,
        model_artifact_path: str,
    ) -> "AbstractEnsembleRegressor":
        """파일로부터 앙상블 인스턴스를 복원하고 내부 DL 베이스 모델의 런타임 디바이스를 재매핑합니다."""
        # 1. joblib을 통해 직렬화된 앙상블 인스턴스 로드 및 하위 호환 속성 보정
        restored_ensemble: "AbstractEnsembleRegressor" = joblib.load(
            model_artifact_path
        )
        if not getattr(restored_ensemble, "model_name", None):
            restored_ensemble.model_name = DEFAULT_ENSEMBLE_MODEL_NAME
        if not hasattr(restored_ensemble, "pruned_models"):
            restored_ensemble.pruned_models = []
        if (
            not hasattr(restored_ensemble, "audit_metadata")
            or restored_ensemble.audit_metadata is None
        ):
            restored_ensemble.audit_metadata = {}

        # 2. 내부 DL 베이스 모델의 신경망을 현재 런타임 가용 디바이스로 재배치 및 평가 모드 전환
        for base_model in restored_ensemble.base_models.values():
            network = getattr(base_model, "network", None)
            if network is not None and hasattr(network, "to"):
                detected_device: str = base_model._detect_device()
                base_model.device = detected_device
                network.to(detected_device)
                if hasattr(network, "eval"):
                    network.eval()

        return restored_ensemble


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _sanitize_pruned_model_list(
    pruned_models: Optional[Sequence[str]],
    candidate_names: List[str],
) -> List[str]:
    """초기화 시 전달된 가지치기 모델 시퀀스에서 중복을 제거하고 후보군 순서를 유지합니다."""
    # 1. 입력이 비어 있으면 빈 리스트 반환
    if not pruned_models:
        return []

    # 2. 후보군에 존재하는 모델만 순서대로 필터링하거나 후보군이 없을 경우 입력 순서 유지
    requested_set: Set[str] = {str(name) for name in pruned_models}
    if candidate_names:
        return [name for name in candidate_names if name in requested_set]
    return list(dict.fromkeys(str(name) for name in pruned_models))


def _resolve_active_model_names(
    candidate_names: Sequence[str],
    weights: Mapping[str, float],
    pruned_models: Sequence[str],
    active_weight_threshold: float,
) -> List[str]:
    """후보 모델 목록에서 가지치기 모델을 배제하고 활성 가중치 임계값을 초과하는 모델명을 추출합니다."""
    # 1. 후보 모델이 없으면 빈 리스트 반환
    if not candidate_names:
        return []

    # 2. 가지치기 격리 목록을 배제하고 가중치 설정 여부에 따라 활성 임계값 초과 모델만 선별
    pruned_set: Set[str] = set(pruned_models)
    if not weights:
        return [name for name in candidate_names if name not in pruned_set]

    return [
        name
        for name in candidate_names
        if name not in pruned_set
        and float(weights.get(name, 0.0)) > active_weight_threshold
    ]


def _resolve_updated_pruned_models(
    current_pruned: List[str],
    requested_pruned: Sequence[str],
    candidate_names: List[str],
    replace: bool,
    model_name: str,
) -> List[str]:
    """가지치기 대상 모델명의 유효성을 검증하고 최소 1개 이상의 활성 모델 생존을 보장합니다."""
    # 1. 등록되지 않은 모델 식별명 포함 여부 검증
    requested_list: List[str] = [str(name) for name in requested_pruned]
    if candidate_names:
        unknown_models: List[str] = [
            name for name in requested_list if name not in candidate_names
        ]
        if unknown_models:
            raise ModelTrainingExecutionError(
                message=f"가지치기 대상에 등록되지 않은 베이스 모델이 포함되어 있습니다: {unknown_models}",
                model_name=model_name,
            )

    # 2. 기존 가지치기 목록과의 병합 또는 교체 수행 후 전량 탈락 여부 검증
    merged_set: Set[str] = (
        set(requested_list)
        if replace
        else (set(current_pruned) | set(requested_list))
    )
    if candidate_names and len(merged_set) >= len(candidate_names):
        raise ModelTrainingExecutionError(
            message="전체 베이스 모델을 모두 가지치기(Pruning)할 수 없습니다. 최소 1개 모델은 생존해야 합니다.",
            model_name=model_name,
        )

    if candidate_names:
        return [name for name in candidate_names if name in merged_set]
    return list(dict.fromkeys(merged_set))


def _apply_pruning_mask_to_weights(
    weights: Dict[str, float],
    pruned_models: List[str],
    candidate_names: List[str],
) -> Dict[str, float]:
    """가지치기된 모델의 가중치를 0으로 마스킹하고 잔여 생존 모델들의 가중치 합을 1로 재정규화합니다."""
    # 1. 가지치기 대상 모델 가중치를 0.0으로 설정하고 생존 모델 가중치 합계 계산
    pruned_set: Set[str] = set(pruned_models)
    target_names: List[str] = (
        candidate_names if candidate_names else list(weights.keys())
    )
    masked_weights: Dict[str, float] = {
        name: (
            0.0 if name in pruned_set else max(0.0, float(weights.get(name, 0.0)))
        )
        for name in target_names
    }
    survived_sum: float = float(sum(masked_weights.values()))

    # 2. 생존 가중치 합이 양수이면 비율대로 재정규화하고, 0이면 생존 모델 간 균등 가중치 부여
    if survived_sum > DEFAULT_ACTIVE_WEIGHT_THRESHOLD:
        return {
            name: (weight_value / survived_sum if weight_value > 0.0 else 0.0)
            for name, weight_value in masked_weights.items()
        }

    survived_names: List[str] = [
        name for name in target_names if name not in pruned_set
    ]
    uniform_weight: float = (
        1.0 / float(len(survived_names)) if survived_names else 0.0
    )
    return {
        name: (uniform_weight if name not in pruned_set else 0.0)
        for name in target_names
    }


def _aggregate_weighted_importance(
    active_models: Dict[str, AbstractRegressor],
    weights: Dict[str, float],
    feature_names: Optional[List[str]],
) -> pd.Series:
    """활성 베이스 모델별 피처 중요도를 L1 상대 비율로 정규화한 뒤 앙상블 가중치로 합산합니다."""
    # 1. 모델별 상이한 중요도 스케일을 L1 정규화(합계=1)로 통일한 후 앙상블 가중치로 누적 합산
    accumulated_importance: Optional[pd.Series] = None
    total_effective_weight: float = 0.0

    for model_name, base_model in active_models.items():
        if not base_model.is_fitted:
            continue

        raw_importance: pd.Series = base_model.get_feature_importance()
        if raw_importance is None or raw_importance.empty:
            continue

        absolute_importance: pd.Series = raw_importance.abs().astype(np.float64)
        importance_sum: float = float(absolute_importance.sum())
        if importance_sum <= MIN_PREDICTION_STD_TOLERANCE:
            continue

        normalized_importance: pd.Series = absolute_importance / importance_sum
        model_weight: float = float(weights.get(model_name, 1.0))
        if model_weight <= MIN_PREDICTION_STD_TOLERANCE:
            continue

        weighted_series: pd.Series = normalized_importance * model_weight
        accumulated_importance = (
            weighted_series
            if accumulated_importance is None
            else accumulated_importance.add(weighted_series, fill_value=0.0)
        )
        total_effective_weight += model_weight

    # 2. 유효 중요도를 제공한 베이스 모델이 없는 경우 빈 표준 시리즈 반환
    if (
        accumulated_importance is None
        or total_effective_weight <= MIN_PREDICTION_STD_TOLERANCE
    ):
        return pd.Series(dtype=np.float64, name=FEATURE_IMPORTANCE_SERIES_NAME)

    # 3. 유효 가중치 총합으로 재정규화하고 학습 피처 목록이 있으면 정렬 후 내림차순 반환
    final_importance: pd.Series = accumulated_importance / total_effective_weight
    if feature_names:
        aligned_index: List[str] = [
            feature
            for feature in feature_names
            if feature in final_importance.index
        ]
        if aligned_index:
            final_importance = final_importance.reindex(
                aligned_index,
                fill_value=0.0,
            )

    final_importance.name = FEATURE_IMPORTANCE_SERIES_NAME
    return final_importance.sort_values(ascending=False)