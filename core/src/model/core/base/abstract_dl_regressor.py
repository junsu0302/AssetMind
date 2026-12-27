from abc import abstractmethod
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.exceptions import ModelTrainingExecutionError
from src.model.core.base.abstract_regressor import (
    DEFAULT_MODEL_NAME,
    DEFAULT_RANDOM_STATE,
    DEFAULT_REQUESTED_DEVICE,
    AbstractRegressor,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [학습 루프 및 최적화 기본 하이퍼파라미터 설정]
DEFAULT_BATCH_SIZE: int = 64  # 미니배치 학습 및 추론 시 기본 배치 크기
DEFAULT_MAX_EPOCHS: int = 100  # 최대 학습 에포크 횟수
DEFAULT_LEARNING_RATE: float = 1e-3  # 옵티마이저 기본 학습률
DEFAULT_WEIGHT_DECAY: float = 1e-4  # 가중치 감쇠(L2 정규화) 기본 계수
DEFAULT_GRAD_CLIP_NORM: float = 1.0  # 기울기 폭발 방지를 위한 그래디언트 클리핑 최대 노름
SINGLE_SAMPLE_BATCH_SIZE: int = 1  # BatchNorm1d 분산 산출 불능 방지를 위한 단일 샘플 잔여 배치 기준값

# [회귀 손실 함수 및 Fat-tail 강건성 설정]
LOSS_FUNCTION_HUBER: str = "huber"  # 이상치(Fat-tail) 강건 Huber 손실 함수 식별자
LOSS_FUNCTION_MSE: str = "mse"  # 표준 평균 제곱 오차(MSE) 손실 함수 식별자
SUPPORTED_LOSS_FUNCTIONS: Tuple[str, ...] = (
    LOSS_FUNCTION_HUBER,
    LOSS_FUNCTION_MSE,
)  # DL 회귀 학습에서 지원하는 손실 함수 식별자 목록
DEFAULT_LOSS_FUNCTION: str = LOSS_FUNCTION_HUBER  # 금융 수익률 Fat-tail 대응 기본 손실 함수
DEFAULT_HUBER_DELTA: float = 1.0  # 학습 타겟 표준편차 대비 Huber 전환 임계 배수
ZERO_VARIANCE_EPSILON: float = 1e-12  # 영분산 타겟 판정 및 수치 불안정 방지 표준편차 하한 임계치

# [AdamW 가중치 감쇠(Weight Decay) 제외 파라미터 식별 설정]
NO_WEIGHT_DECAY_PARAM_KEYWORDS: Tuple[str, ...] = (
    "bias",
    "norm",
    "bn",
    "ln",
)  # 정규화(Norm) 및 편향(Bias) 파라미터의 Weight Decay 제외 판별 키워드

# [회귀 신경망 출력 규격 설정]
REGRESSION_OUTPUT_DIM: int = 1  # 단일 연속형 타겟 회귀 출력 차원

# [조기 종료(Early Stopping) 기본 제어 설정]
DEFAULT_EARLY_STOPPING_PATIENCE: int = 20  # 검증 손실 미개선 허용 에포크 횟수
DEFAULT_MIN_DELTA: float = 1e-5  # 검증 손실 유의미 개선 판정을 위한 최소 변화량

# [DL 모델 공통 학습 루프 기본 하이퍼파라미터 템플릿]
DEFAULT_DL_TRAINING_PARAMS: Dict[str, Any] = {
    "batch_size": DEFAULT_BATCH_SIZE,
    "max_epochs": DEFAULT_MAX_EPOCHS,
    "learning_rate": DEFAULT_LEARNING_RATE,
    "weight_decay": DEFAULT_WEIGHT_DECAY,
    "grad_clip_norm": DEFAULT_GRAD_CLIP_NORM,
    "early_stopping_patience": DEFAULT_EARLY_STOPPING_PATIENCE,
    "min_delta": DEFAULT_MIN_DELTA,
    "loss_function": DEFAULT_LOSS_FUNCTION,
    "huber_delta": DEFAULT_HUBER_DELTA,
}


# ==============================================================================
# Main DL Regressor Class
# ==============================================================================
class AbstractDLRegressor(AbstractRegressor):
    """PyTorch 기반 딥러닝 회귀 모델(2D Tabular 및 3D Sequence 계열)의 추상 기본 클래스.

    Attributes:
        device (str): 모델 연산이 수행될 런타임 하드웨어 가속기 식별자('cpu', 'cuda', 'mps').
        network (Optional[nn.Module]): 하위 클래스에서 구축된 PyTorch 신경망 모듈.
        input_dim (Optional[int]): 입력 피처의 차원(컬럼 개수).
        best_iteration_ (Optional[int]): 검증 손실 최저점을 기록한 0-indexed 최적 에포크 번호.
    """

    # --------------------------------------------------------------------------
    # Public API Functions
    # --------------------------------------------------------------------------
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        random_state: int = DEFAULT_RANDOM_STATE,
        device: str = DEFAULT_REQUESTED_DEVICE,
        **hyperparameters: Any,
    ) -> None:
        """AbstractDLRegressor 인스턴스와 런타임 디바이스 상태를 초기화합니다.

        Args:
            model_name (str): 모델 고유 식별 명칭. 기본값은 DEFAULT_MODEL_NAME.
            random_state (int): 난수 제어 시드. 기본값은 DEFAULT_RANDOM_STATE.
            device (str): 요청 연산 디바이스('auto', 'cpu', 'cuda', 'mps'). 기본값은 'auto'.
            **hyperparameters (Any): 신경망 구조 및 학습 루프 제어용 하이퍼파라미터.
        """
        # 1. DL 공통 학습 기본 하이퍼파라미터에 사용자 주입 파라미터 병합
        merged_hyperparameters: Dict[str, Any] = self._merge_hyperparameters(
            default_params=DEFAULT_DL_TRAINING_PARAMS,
            custom_params=hyperparameters,
        )

        # 2. 상위 추상 회귀기 공통 메타데이터 및 런타임 디바이스·학습 상태 속성 초기화
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            **merged_hyperparameters,
        )
        self.device: str = self._detect_device(requested_device=device)
        self.network: Optional[nn.Module] = None
        self.input_dim: Optional[int] = None
        self.best_iteration_: Optional[int] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs: Any,
    ) -> "AbstractDLRegressor":
        """입력 데이터를 텐서로 변환하고 PyTorch 신경망 학습 및 조기 종료를 집행합니다.

        Args:
            X_train (pd.DataFrame): 훈련용 2D 피처 행렬.
            y_train (pd.Series): 훈련용 1D 타겟 시계열.
            X_val (Optional[pd.DataFrame]): 조기 종료용 검증 피처 행렬. 기본값은 None.
            y_val (Optional[pd.Series]): 조기 종료용 검증 타겟 시리즈. 기본값은 None.
            sample_weight (Optional[Union[pd.Series, np.ndarray]]): 관측치별 중요도 가중치. 기본값은 None.
            **kwargs (Any): 동적 런타임 학습 제어 인자.

        Returns:
            AbstractDLRegressor: 학습 및 최적 가중치 복원이 완료된 모델 인스턴스 자신(self).

        Raises:
            ModelTrainingExecutionError: 데이터·손실 함수 검증 실패 또는 신경망 학습 중 예외가 발생한 경우.
        """
        # 1. 학습·검증 데이터 정합성 및 손실 함수 설정 Fail-Fast 검증
        self._validate_train_data(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            sample_weight=sample_weight,
        )
        loss_function, huber_delta = self._resolve_loss_configuration()

        try:
            # 2. 학습 피처 메타데이터 기록 및 y_train 전용 스케일 적응형 Huber 임계치 산출
            self.feature_names = X_train.columns.tolist()
            self.input_dim = len(self.feature_names)
            self.best_iteration_ = None
            effective_delta: float = (
                _compute_effective_huber_delta(
                    y_train=y_train,
                    huber_delta=huber_delta,
                )
                if loss_function == LOSS_FUNCTION_HUBER
                else huber_delta
            )

            # 3. 학습·검증 텐서 변환 및 전역 RNG 비오염 격리 컨텍스트 내 신경망·옵티마이저 초기화
            train_tensors, val_tensors = self._prepare_train_tensors(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                sample_weight=sample_weight,
            )
            with _isolated_torch_rng(device="cpu", seed=self.random_state):
                self.network = self._build_network(input_dim=self.input_dim)
            self.network = self.network.to(self.device)
            optimizer: torch.optim.Optimizer = self._create_optimizer(
                network=self.network
            )

            # 4. 에포크 학습 루프 및 검증 손실 기반 조기 종료 집행 후 학습 완료 상태 기록
            self._execute_training_loop(
                train_tensors=train_tensors,
                val_tensors=val_tensors,
                optimizer=optimizer,
                loss_function=loss_function,
                effective_delta=effective_delta,
            )
            self.is_fitted = True
            return self
        except ModelTrainingExecutionError:
            raise
        except Exception as error:
            raise ModelTrainingExecutionError(
                message=f"'{self.model_name}' DL 모델 학습 중 오류 발생: {str(error)}",
                model_name=self.model_name,
                original_exception=error,
            ) from error

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """학습된 PyTorch 신경망을 사용하여 배치 단위 추론을 수행합니다.

        Args:
            X_test (pd.DataFrame): 추론을 수행할 2D 피처 행렬.

        Returns:
            pd.Series: X_test 인덱스가 보존된 1D 예측값 시리즈.

        Raises:
            ModelNotFittedError: 모델이 학습되지 않은 상태에서 호출된 경우.
            ModelTrainingExecutionError: 추론 데이터 결손, 피처 불일치 또는 추론 실패 시.
        """
        # 1. 학습 완료 상태 검증 및 학습 피처 순서 기준 입력 컬럼 정렬
        self._validate_fitted_state(operation_name="predict")
        aligned_features: pd.DataFrame = self._align_predict_features(X_test=X_test)
        try:
            # 2. 추론 텐서 변환 및 배치 단위 추론 실행 후 원본 인덱스 보존 Series 반환
            predict_tensor: torch.Tensor = self._prepare_predict_tensors(
                X_test=aligned_features
            )
            raw_predictions: np.ndarray = self._execute_inference_loop(
                predict_tensor=predict_tensor
            )
            return self._format_prediction_series(
                predictions=raw_predictions,
                index=aligned_features.index,
            )
        except ModelTrainingExecutionError:
            raise
        except Exception as error:
            raise ModelTrainingExecutionError(
                message=f"'{self.model_name}' DL 모델 추론 중 오류 발생: {str(error)}",
                model_name=self.model_name,
                original_exception=error,
            ) from error

    # --------------------------------------------------------------------------
    # Internal Helper Functions
    # --------------------------------------------------------------------------
    @abstractmethod
    def _build_network(self, input_dim: int) -> nn.Module:
        """하위 딥러닝 아키텍처의 PyTorch 신경망 모듈(nn.Module)을 생성하여 반환합니다."""
        pass

    def _resolve_loss_configuration(self) -> Tuple[str, float]:
        """하이퍼파라미터의 손실 함수 식별자와 Huber 임계 배수 유효성을 검증해 반환합니다."""
        # 1. 지원 손실 함수 목록("huber", "mse") 외 무효값에 대한 Fail-Fast 차단
        raw_loss_function: Any = self.hyperparameters.get(
            "loss_function", DEFAULT_LOSS_FUNCTION
        )
        if (
            not isinstance(raw_loss_function, str)
            or raw_loss_function not in SUPPORTED_LOSS_FUNCTIONS
        ):
            raise ModelTrainingExecutionError(
                message=(
                    f"지원하지 않는 DL 손실 함수입니다: {raw_loss_function!r}. "
                    f"허용 목록: {SUPPORTED_LOSS_FUNCTIONS}"
                ),
                model_name=self.model_name,
            )

        # 2. Huber 손실 선택 시 양의 유한 실수 huber_delta 여부 검증 후 반환
        if raw_loss_function != LOSS_FUNCTION_HUBER:
            return raw_loss_function, DEFAULT_HUBER_DELTA

        raw_huber_delta: Any = self.hyperparameters.get(
            "huber_delta", DEFAULT_HUBER_DELTA
        )
        if isinstance(raw_huber_delta, (bool, np.bool_)):
            raise ModelTrainingExecutionError(
                message=(
                    f"유효하지 않은 huber_delta 값입니다: {raw_huber_delta!r}. "
                    "양의 유한 실수여야 합니다."
                ),
                model_name=self.model_name,
            )
        try:
            huber_delta: float = float(raw_huber_delta)
        except (TypeError, ValueError) as error:
            raise ModelTrainingExecutionError(
                message=(
                    f"유효하지 않은 huber_delta 값입니다: {raw_huber_delta!r}. "
                    "양의 유한 실수여야 합니다."
                ),
                model_name=self.model_name,
                original_exception=error,
            ) from error

        if not np.isfinite(huber_delta) or huber_delta <= 0.0:
            raise ModelTrainingExecutionError(
                message=(
                    f"유효하지 않은 huber_delta 값입니다: {huber_delta}. "
                    "양의 유한 실수여야 합니다."
                ),
                model_name=self.model_name,
            )

        return raw_loss_function, huber_delta

    def _prepare_train_tensors(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> Tuple[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        """학습 및 검증 데이터를 텐서로 변환하며, 피처 변환은 _prepare_predict_tensors에 위임합니다."""
        # 1. [설계 의도] 피처 텐서 변환을 _prepare_predict_tensors로 일원화하여 2D 모델과
        # 3D 모델(TCN) 모두 본 메서드의 중복 오버라이딩 없이 동일한 학습 데이터 준비 파이프라인을 공유함
        x_train_tensor: torch.Tensor = self._prepare_predict_tensors(X_test=X_train)
        y_train_tensor: torch.Tensor = torch.tensor(
            y_train.values, dtype=torch.float32
        ).view(-1, 1)

        # 2. 관측치별 가중치 텐서 구성(미제공 시 균등 가중치 1.0 할당)
        if sample_weight is not None:
            weight_array: np.ndarray = np.asarray(sample_weight, dtype=np.float32)
            weight_tensor: torch.Tensor = torch.tensor(
                weight_array, dtype=torch.float32
            ).view(-1, 1)
        else:
            weight_tensor = torch.ones_like(y_train_tensor)

        # 3. 검증 데이터셋 제공 시 학습 피처 순서 정렬 후 검증 텐서 쌍 생성
        val_tensors: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if X_val is not None and y_val is not None:
            aligned_val_features: pd.DataFrame = self._align_predict_features(
                X_test=X_val
            )
            x_val_tensor: torch.Tensor = self._prepare_predict_tensors(
                X_test=aligned_val_features
            )
            y_val_tensor: torch.Tensor = torch.tensor(
                y_val.values, dtype=torch.float32
            ).view(-1, 1)
            val_tensors = (x_val_tensor, y_val_tensor)

        return (x_train_tensor, y_train_tensor, weight_tensor), val_tensors

    def _prepare_predict_tensors(self, X_test: pd.DataFrame) -> torch.Tensor:
        """추론용 데이터프레임을 2D 피처 텐서로 변환하며, 3D 모델(TCN)에서 오버라이딩을 허용합니다."""
        # 2D 정형 피처 DataFrame을 float32 텐서로 직접 변환
        return torch.tensor(X_test.values, dtype=torch.float32)

    def _create_optimizer(self, network: nn.Module) -> torch.optim.Optimizer:
        """정규화·편향 파라미터의 가중치 감쇠를 분리 적용한 AdamW 옵티마이저를 생성합니다."""
        # 1. 학습률 및 가중치 감쇠 하이퍼파라미터 추출
        learning_rate: float = float(
            self.hyperparameters.get("learning_rate", DEFAULT_LEARNING_RATE)
        )
        weight_decay: float = float(
            self.hyperparameters.get("weight_decay", DEFAULT_WEIGHT_DECAY)
        )

        # 2. 정규화·편향 파라미터를 weight_decay=0.0 그룹으로 분리한 뒤 AdamW 생성
        param_groups: List[Dict[str, Any]] = _build_optimizer_param_groups(
            network=network,
            weight_decay=weight_decay,
        )
        return torch.optim.AdamW(
            param_groups,
            lr=learning_rate,
        )

    def _execute_training_loop(
        self,
        train_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        val_tensors: Optional[Tuple[torch.Tensor, torch.Tensor]],
        optimizer: torch.optim.Optimizer,
        loss_function: str = DEFAULT_LOSS_FUNCTION,
        effective_delta: float = DEFAULT_HUBER_DELTA,
    ) -> None:
        """에포크 학습 루프, 검증 손실 기반 조기 종료, 최적 에포크 기록 및 가중치 복원을 수행합니다."""
        # 1. 학습 루프 및 조기 종료 제어 하이퍼파라미터 추출
        batch_size: int = int(self.hyperparameters.get("batch_size", DEFAULT_BATCH_SIZE))
        max_epochs: int = int(self.hyperparameters.get("max_epochs", DEFAULT_MAX_EPOCHS))
        patience: int = int(
            self.hyperparameters.get(
                "early_stopping_patience", DEFAULT_EARLY_STOPPING_PATIENCE
            )
        )
        min_delta: float = float(self.hyperparameters.get("min_delta", DEFAULT_MIN_DELTA))
        grad_clip_norm: float = float(
            self.hyperparameters.get("grad_clip_norm", DEFAULT_GRAD_CLIP_NORM)
        )

        # 2. [설계 의도] 매 에포크/배치마다 발생하는 CPU-GPU 메모리 전송 및 DataLoader collate 병목을
        # 원천 제거하기 위해 학습 및 검증 텐서를 루프 진입 전 타겟 디바이스에 일괄 사전 적재함
        device_train_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
            train_tensors[0].to(self.device),
            train_tensors[1].to(self.device),
            train_tensors[2].to(self.device),
        )
        device_val_tensors: Optional[Tuple[torch.Tensor, torch.Tensor]] = (
            (val_tensors[0].to(self.device), val_tensors[1].to(self.device))
            if val_tensors is not None
            else None
        )

        # 3. [설계 의도] 마지막 미니배치 샘플 수가 1개일 때 BatchNorm1d의 채널 분산 계산 불가(ValueError)를
        # 방지하기 위해 잔여 샘플이 1개인 경우에만 마지막 단일 표본 배치를 절삭함
        num_train_samples: int = int(device_train_tensors[0].size(0))
        should_drop_last: bool = (
            num_train_samples > SINGLE_SAMPLE_BATCH_SIZE
            and (num_train_samples % batch_size) == SINGLE_SAMPLE_BATCH_SIZE
        )

        # 4. 스레드 안전 로컬 CPU 셔플 생성기 및 조기 종료 추적 상태 초기화
        cpu_generator: torch.Generator = torch.Generator()
        cpu_generator.manual_seed(self.random_state)

        best_val_loss: float = float("inf")
        best_epoch: Optional[int] = None
        best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        patience_counter: int = 0

        # 5. 대상 디바이스 RNG 격리 컨텍스트 내 에포크별 학습 및 검증 손실 최저점(best_epoch) 추적
        with _isolated_torch_rng(device=self.device, seed=self.random_state):
            for epoch_idx in range(max_epochs):
                _train_one_epoch(
                    network=self.network,
                    train_tensors=device_train_tensors,
                    optimizer=optimizer,
                    batch_size=batch_size,
                    should_drop_last=should_drop_last,
                    grad_clip_norm=grad_clip_norm,
                    loss_function=loss_function,
                    effective_delta=effective_delta,
                    generator=cpu_generator,
                )

                if device_val_tensors is not None:
                    current_val_loss: float = _validate_one_epoch(
                        network=self.network,
                        val_tensors=device_val_tensors,
                        batch_size=batch_size,
                        loss_function=loss_function,
                        effective_delta=effective_delta,
                    )
                    if current_val_loss < (best_val_loss - min_delta):
                        best_val_loss = current_val_loss
                        best_epoch = epoch_idx
                        # [설계 의도] copy.deepcopy의 파이썬 객체 그래프 탐색 오버헤드를 피하고
                        # 텐서 버퍼만 고속 복제하여 최적 가중치 스냅샷을 보존함
                        best_state_dict = {
                            key: value.detach().clone()
                            for key, value in self.network.state_dict().items()
                        }
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            break

        # 6. 최적 에포크 기록 및 조기 종료 시 검증 손실 최저점 가중치 복원
        self.best_iteration_ = best_epoch
        if best_state_dict is not None:
            self.network.load_state_dict(best_state_dict)

    def _execute_inference_loop(self, predict_tensor: torch.Tensor) -> np.ndarray:
        """신경망을 평가 모드로 전환하고 미니배치 단위로 추론 결과를 산출합니다."""
        # 1. 추론 배치 크기 설정 및 입력 텐서를 타겟 디바이스로 적재
        batch_size: int = int(self.hyperparameters.get("batch_size", DEFAULT_BATCH_SIZE))
        num_samples: int = int(predict_tensor.size(0))
        device_predict_tensor: torch.Tensor = predict_tensor.to(self.device)

        # 2. 평가 모드에서 그래디언트 비활성화 상태로 미니배치 순전파 누적
        self.network.eval()
        batch_predictions: List[torch.Tensor] = []
        with torch.no_grad():
            for start_idx in range(0, num_samples, batch_size):
                batch_features: torch.Tensor = device_predict_tensor[
                    start_idx : start_idx + batch_size
                ]
                outputs: torch.Tensor = self.network(batch_features)
                batch_predictions.append(outputs)

        # 3. 배치 출력을 단일 1차원 CPU NumPy 배열로 병합해 반환
        concatenated_outputs: torch.Tensor = torch.cat(batch_predictions, dim=0)
        return concatenated_outputs.cpu().numpy().ravel()

    def _serialize_artifact(self, model_artifact_path: str) -> None:
        """PyTorch 직렬화 엔진(torch.save)을 사용하여 모델 메타데이터와 신경망 가중치를 저장합니다."""
        # 1. 메타데이터, 최적 에포크(best_iteration_), 동결 예측 표준편차(pred_std_) 및 가중치 조립
        checkpoint_payload: Dict[str, Any] = {
            "model_name": self.model_name,
            "random_state": self.random_state,
            "hyperparameters": self.hyperparameters,
            "feature_names": self.feature_names,
            "input_dim": self.input_dim,
            "is_fitted": self.is_fitted,
            "best_iteration_": self.best_iteration_,
            "pred_std_": getattr(self, "pred_std_", None),
            "network_state_dict": (
                self.network.state_dict() if self.network is not None else None
            ),
        }

        # 2. 조립된 체크포인트 페이로드를 파일 시스템에 직렬화 저장
        torch.save(checkpoint_payload, model_artifact_path)

    @classmethod
    def _deserialize_artifact(cls, model_artifact_path: str) -> "AbstractDLRegressor":
        """저장된 PyTorch 체크포인트로부터 모델 인스턴스와 신경망 가중치를 복원합니다."""
        # 1. [설계 의도] GPU에서 저장된 모델을 CPU/MPS 환경에서 로드할 때도 호환되도록 cpu로 선매핑함
        checkpoint_payload: Dict[str, Any] = torch.load(
            model_artifact_path,
            map_location="cpu",
            weights_only=False,
        )

        # 2. 하이퍼파라미터 및 학습 메타데이터(최적 에포크·동결 예측 표준편차 포함) 복원
        restored_instance: "AbstractDLRegressor" = cls(
            model_name=checkpoint_payload["model_name"],
            random_state=checkpoint_payload["random_state"],
            **checkpoint_payload.get("hyperparameters", {}),
        )
        restored_instance.feature_names = checkpoint_payload["feature_names"]
        restored_instance.input_dim = checkpoint_payload["input_dim"]
        restored_instance.is_fitted = checkpoint_payload["is_fitted"]
        restored_instance.best_iteration_ = checkpoint_payload.get(
            "best_iteration_", None
        )
        restored_pred_std: Optional[float] = checkpoint_payload.get("pred_std_", None)
        if restored_pred_std is not None:
            restored_instance.pred_std_ = float(restored_pred_std)

        # 3. 신경망 아키텍처 재구축 및 저장된 가중치 로드 후 평가 모드 전환
        if (
            restored_instance.input_dim is not None
            and checkpoint_payload.get("network_state_dict") is not None
        ):
            restored_instance.network = restored_instance._build_network(
                input_dim=restored_instance.input_dim
            ).to(restored_instance.device)
            restored_instance.network.load_state_dict(
                checkpoint_payload["network_state_dict"]
            )
            restored_instance.network.eval()

        return restored_instance


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
@contextmanager
def _isolated_torch_rng(device: str, seed: int) -> Iterator[None]:
    """지정된 연산 디바이스의 PyTorch 난수 생성기만 선택적으로 격리·시드하고 종료 시 복원합니다."""
    # 1. [설계 의도] torch.manual_seed()의 전 가속기 전역 오염을 차단하기 위해
    # 대상 디바이스별 fork_rng 범위와 개별 시드 API만 선택적으로 적용함
    if device == "cuda" and torch.cuda.is_available():
        current_cuda_device: int = torch.cuda.current_device()
        with torch.random.fork_rng(
            devices=[current_cuda_device],
            device_type="cuda",
        ):
            torch.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
        return

    if (
        device == "mps"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        with torch.random.fork_rng(devices=[0], device_type="mps"):
            torch.default_generator.manual_seed(seed)
            torch.mps.manual_seed(seed)
            yield
        return

    # 2. CPU(또는 가속기 미가용 폴백) 환경에서는 CPU 기본 생성기만 격리·시드해 가속기 RNG를 보존함
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        yield


def _compute_effective_huber_delta(
    y_train: pd.Series,
    huber_delta: float,
) -> float:
    """학습 타겟(y_train) 표본 표준편차에 기반한 스케일 적응형 Huber 임계치(effective_delta)를 산출합니다."""
    # 1. [설계 의도] 검증 타겟(y_val)을 일절 참조하지 않고 y_train 표본 표준편차(ddof=1)만 사용해
    # 원시 수익률과 표준화 타겟 모두에서 누수 없이 동일한 상대 이상치 전환점을 유지함
    y_values: np.ndarray = np.asarray(y_train, dtype=np.float64).ravel()
    raw_target_std: float = (
        float(np.std(y_values, ddof=1)) if len(y_values) > 1 else 1.0
    )

    # 2. 영분산(IEEE-754 반올림 잡음 포함) 또는 비유한 표준편차인 경우 안전 스케일(1.0)로 폴백
    target_scale: float = (
        raw_target_std
        if (raw_target_std > ZERO_VARIANCE_EPSILON and np.isfinite(raw_target_std))
        else 1.0
    )
    return float(target_scale * huber_delta)


def _compute_pointwise_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    loss_function: str,
    effective_delta: float,
) -> torch.Tensor:
    """설정된 손실 함수("huber" 또는 "mse")에 따라 관측치별 미축소(pointwise) 손실 텐서를 계산합니다."""
    # 1. Fat-tail 강건 Huber 손실 선택 시 스케일 적응형 effective_delta 적용
    if loss_function == LOSS_FUNCTION_HUBER:
        return F.huber_loss(
            predictions,
            targets,
            reduction="none",
            delta=effective_delta,
        )

    # 2. 표준 평균 제곱 오차(MSE) 손실 선택 시 관측치별 제곱 오차 반환
    if loss_function == LOSS_FUNCTION_MSE:
        return (predictions - targets) ** 2

    raise ValueError(
        f"지원하지 않는 DL 손실 함수입니다: {loss_function!r}. "
        f"허용 목록: {SUPPORTED_LOSS_FUNCTIONS}"
    )


def _build_optimizer_param_groups(
    network: nn.Module,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """정규화·편향 파라미터(weight_decay=0.0)와 일반 가중치 파라미터를 분리한 옵티마이저 그룹을 구성합니다."""
    # 1. [설계 의도] Tabular DL 표준(Gorishniy et al., 2021)에 따라 1D 이하 파라미터 및
    # bias/norm/bn/ln 명칭 포함 정규화·편향 파라미터의 과도한 가중치 감쇠를 차단함
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []

    for param_name, param in network.named_parameters():
        if not param.requires_grad:
            continue
        lowered_name: str = param_name.lower()
        is_no_decay: bool = param.ndim < 2 or any(
            keyword in lowered_name for keyword in NO_WEIGHT_DECAY_PARAM_KEYWORDS
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    # 2. 비어 있지 않은 그룹만 조립해 AdamW 파라미터 그룹 리스트 반환
    param_groups: List[Dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return param_groups


def _train_one_epoch(
    network: nn.Module,
    train_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    should_drop_last: bool,
    grad_clip_norm: float,
    loss_function: str,
    effective_delta: float,
    generator: torch.Generator,
) -> None:
    """단일 에포크에 대한 미니배치 순전파, 역전파, 그래디언트 클리핑 및 가중치 갱신을 수행합니다."""
    # 1. 학습 모드 전환 및 로컬 CPU 생성기 기반 스레드 안전·크로스플랫폼 미니배치 셔플 인덱스 생성
    network.train()
    x_train, y_train, weight_train = train_tensors
    num_samples: int = int(x_train.size(0))

    # [설계 의도] DataLoader의 파이썬 루프 오버헤드와 매 배치 loss.item() 동기화를 제거하고,
    # 로컬 CPU Generator로 생성한 셔플 인덱스를 타겟 디바이스로 전송해 CPU/CUDA/MPS 결정론을 보장함
    shuffled_indices: torch.Tensor = torch.randperm(
        num_samples,
        generator=generator,
    ).to(x_train.device)
    effective_samples: int = (
        num_samples - SINGLE_SAMPLE_BATCH_SIZE
        if should_drop_last
        else num_samples
    )

    # 2. 미니배치 단위 순전파, 가중치 반영 손실 계산, 역전파, 그래디언트 클리핑 및 가중치 갱신
    for start_idx in range(0, effective_samples, batch_size):
        batch_indices: torch.Tensor = shuffled_indices[
            start_idx : start_idx + batch_size
        ]
        batch_x: torch.Tensor = x_train[batch_indices]
        batch_y: torch.Tensor = y_train[batch_indices]
        batch_weight: torch.Tensor = weight_train[batch_indices]

        optimizer.zero_grad(set_to_none=True)
        predictions: torch.Tensor = network(batch_x)
        pointwise_losses: torch.Tensor = _compute_pointwise_loss(
            predictions=predictions,
            targets=batch_y,
            loss_function=loss_function,
            effective_delta=effective_delta,
        )
        loss: torch.Tensor = torch.mean(pointwise_losses * batch_weight)
        loss.backward()

        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                network.parameters(), max_norm=grad_clip_norm
            )
        optimizer.step()


def _validate_one_epoch(
    network: nn.Module,
    val_tensors: Tuple[torch.Tensor, torch.Tensor],
    batch_size: int,
    loss_function: str,
    effective_delta: float,
) -> float:
    """검증 데이터셋에 대해 학습과 동일한 손실 함수로 그래디언트 계산 없이 평균 손실을 평가합니다."""
    # 1. 평가 모드 전환 및 타겟 디바이스 상 손실 누적 스칼라 텐서 초기화
    network.eval()
    x_val, y_val = val_tensors
    num_samples: int = int(x_val.size(0))

    # [설계 의도] 매 배치마다 .item()을 호출하지 않고 디바이스 텐서 상에서 손실 합계를 누적한 뒤,
    # 에포크 종료 시점에 단 1회만 스칼라 동기화(.item())를 수행하여 검증 오버헤드를 최소화함
    loss_sum: torch.Tensor = torch.zeros(
        (), dtype=torch.float32, device=x_val.device
    )

    # 2. 학습과 동일한 pointwise 손실 함수로 검증셋 전체 평균 손실 산출
    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            batch_x: torch.Tensor = x_val[start_idx : start_idx + batch_size]
            batch_y: torch.Tensor = y_val[start_idx : start_idx + batch_size]
            predictions: torch.Tensor = network(batch_x)
            batch_losses: torch.Tensor = _compute_pointwise_loss(
                predictions=predictions,
                targets=batch_y,
                loss_function=loss_function,
                effective_delta=effective_delta,
            )
            loss_sum += torch.sum(batch_losses)

    return float((loss_sum / num_samples).item())
