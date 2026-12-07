"""
[모듈 목적 및 상세 설명]
사전 최적화된 이기종 단일 모델(2D 정형 테이블 기반 ML/DL 및 3D 시퀀스 기반 TCN 등) 매핑을 입력받아
초기 1/M 균등 가중치(Uniform Probability Simplex)가 배분된 앙상블 조합 패키지를 생성하는 모듈입니다.
서로 다른 입력 텐서 규격을 갖는 단일 모델들을 억지로 단일 추론 인터페이스로 묶지 않고(추론 분리 원칙),
오직 원본 변조가 차단된 초기 균등 배분 조합 생성이라는 단일 책임(SRP)만 수행합니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: 사전 최적화된 단일 모델 매핑 객체(`base_models: Mapping[str, Any]`).
2. Validation (`_validate_base_models`): 매핑 자료형, 최소 모델 수(`MIN_ENSEMBLE_MODELS`), 모델 식별자 및 객체 무결성 검증.
3. Isolation & Alignment: 원본 딕셔너리 오염 방지를 위한 얕은 복사 격리 및 열 정렬 기준 모델명 튜플 확정.
4. Uniform Allocation (`_allocate_uniform_weights`): 합계가 `1.0`으로 정규화된 균등 확률 단체 가중치 맵 및 벡터 산출.
5. Output: 초기 균등 가중치 조합 패키지 딕셔너리(`Dict[str, Any]`) 반환.

주요 기능:
- [Input Schema & Integrity Guardrail] 이기종 모델 매핑의 구조적 결함 및 결측 모델 객체 조기 차단.
- [Shallow-Copy Isolation] 외부 호출부의 단일 모델 컬렉션에 대한 부수 효과(Side Effect) 원천 격리.
- [Deterministic Simplex Allocation] 정렬된 모델 식별자 기준 1/M 균등 가중치 배분 및 합계 정규화 검증.

Usage:
    from src.model.optimization.ensemble_builder import build_uniform_ensemble

    uniform_ensemble = build_uniform_ensemble(base_models=optimized_single_models)
"""

import logging
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

# ==============================================================================
# [Constants & Configuration]
# ==============================================================================
# Module Logger Configuration
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스

# Ensemble Simplex Constants
MIN_ENSEMBLE_MODELS: int = 2  # 앙상블 조합 성립 및 후진 소거 하한선을 위한 최소 모델 개수
SIMPLEX_SUM_TOLERANCE: float = 1e-6  # 확률 단체 가중치 합계(1.0) 정규화 검증 수치 허용 오차


# ==============================================================================
# [Public API Functions]
# ==============================================================================
def build_uniform_ensemble(base_models: Mapping[str, Any]) -> Dict[str, Any]:
    """사전 최적화된 단일 모델 매핑으로부터 1/M 균등 가중치가 배분된 초기 앙상블 조합을 생성합니다.

    2D 정형 테이블 모델과 3D 시퀀스 모델 등 이기종 아키텍처 간 텐서 규격 충돌을 방지하기 위해
    별도의 추론(`predict`) 래퍼를 두지 않으며, 최적화 기준선 산출 및 열 정렬의 단일 기준점이 되는
    정규화 균등 가중치 패키지만을 순수 함수 형태로 조립하여 반환합니다.

    Args:
        base_models (Mapping[str, Any]): 사전 최적화가 완료된 단일 모델 식별자(Key)와
            모델 객체(Value)의 매핑 컬렉션. 최소 `MIN_ENSEMBLE_MODELS`(2개) 이상이어야 합니다.

    Returns:
        Dict[str, Any]: 초기 균등 앙상블 조합 패키지 딕셔너리.
            - "base_models" (Dict[str, Any]): 얕은 복사로 원본 변조가 격리된 단일 모델 딕셔너리.
            - "model_names" (Tuple[str, ...]): OOF 예측 행렬 열 정렬 기준이 되는 정렬된 모델명 튜플.
            - "weights" (Dict[str, float]): 모델별 1/M 균등 가중치 매핑 (8종 기준 각 0.125).
            - "weight_vector" (np.ndarray): 확률 단체 균등 가중치 1차원 배열, shape `(M,)`.
            - "n_models" (int): 초기 앙상블을 구성하는 총 단일 모델 개수(`M`).

    Raises:
        TypeError: `base_models`가 유효한 `Mapping` 자료형이 아닌 경우.
        ValueError: 모델 수가 `MIN_ENSEMBLE_MODELS` 미만일 때, 또는 모델 식별자(빈 문자열·비문자열)나
            모델 객체(`None`) 무결성 및 가중치 합계 검증에 실패한 경우.
    """
    # [설계 의도] 파이프라인 진입 시점에 이기종 단일 모델 매핑의 스키마 및 최소 결합 요건을 선제 검증함
    _validate_base_models(base_models=base_models)

    # [설계 의도] 입력 순서에 무관한 난수 탐색 재현성 및 OOF 예측 행렬 열 정렬 결정론성을 위해 모델명을 정렬하고,
    # 외부 원본 매핑에 대한 부수 효과(In-place Mutation)를 차단하도록 새 딕셔너리로 얕은 복사 격리함
    sorted_model_names: Tuple[str, ...] = tuple(sorted(base_models.keys()))
    isolated_base_models: Dict[str, Any] = {
        model_name: base_models[model_name] for model_name in sorted_model_names
    }
    model_count: int = len(sorted_model_names)

    # [설계 의도] 정렬된 모델 식별자 순서에 1:1 대응하는 1/M 균등 확률 단체 가중치 맵과 벡터를 산출함
    uniform_weights, uniform_weight_vector = _allocate_uniform_weights(
        model_names=sorted_model_names
    )

    # [설계 의도] 추론 책임을 배제한 순수 데이터 패키지 형태로 초기 균등 앙상블 기준선 구성을 봉인함
    uniform_ensemble_package: Dict[str, Any] = {
        "base_models": isolated_base_models,
        "model_names": sorted_model_names,
        "weights": uniform_weights,
        "weight_vector": uniform_weight_vector,
        "n_models": model_count,
    }

    logger.info(
        "Uniform ensemble initialized successfully with %d base models.",
        model_count,
    )
    return uniform_ensemble_package


# ==============================================================================
# [Internal Helper Functions]
# ==============================================================================
def _validate_base_models(base_models: Mapping[str, Any]) -> None:
    """입력 단일 모델 매핑의 자료형, 최소 모델 수 충족 여부 및 모델 식별자·객체의 무결성을 검증합니다."""
    # [설계 의도] 인덱싱 및 키 순회 전 Mapping 프로토콜 준수 여부를 확인하여 비정상 타입 유입을 조기 차단함
    if not isinstance(base_models, Mapping):
        error_message: str = (
            f"base_models must be a Mapping, got {type(base_models).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    # [설계 의도] 단일 모델만으로는 가중 결합의 분산 감소 효과가 성립하지 않으므로 최소 모델 수 하한선을 강제함
    model_count: int = len(base_models)
    if model_count < MIN_ENSEMBLE_MODELS:
        error_message = (
            f"At least {MIN_ENSEMBLE_MODELS} base models are required to build an ensemble, "
            f"got {model_count}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 2D/3D 이기종 프레임워크(sklearn, PyTorch 등) 모델 객체의 인터페이스 다양성을 존중하되,
    # 열 매칭을 파괴하는 비정상 문자열 식별자와 미할당(None) 모델 객체만 엄격히 검출함
    for model_name, model_instance in base_models.items():
        if not isinstance(model_name, str) or not model_name.strip():
            error_message = (
                f"All model identifiers must be non-empty strings, got {model_name!r}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        if model_instance is None:
            error_message = (
                f"Model instance for '{model_name}' must not be None."
            )
            logger.error(error_message)
            raise ValueError(error_message)


def _allocate_uniform_weights(
    model_names: Sequence[str],
) -> Tuple[Dict[str, float], np.ndarray]:
    """정렬된 모델명 시퀀스에 대해 합계가 1.0으로 정규화된 균등 확률 단체 가중치 맵과 배열을 산출합니다."""
    # [설계 의도] 내장 함수의 독립 재사용 시에도 영나눗셈(ZeroDivisionError) 및 단수 모델 배분을 방어함
    model_count: int = len(model_names)
    if model_count < MIN_ENSEMBLE_MODELS:
        error_message: str = (
            f"model_names must contain at least {MIN_ENSEMBLE_MODELS} models, "
            f"got {model_count}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 부동소수점 누적 오차를 억제하기 위해 벡터 연산으로 1/M 배열 생성 후 총합으로 명시적 정규화함
    uniform_weight_vector: np.ndarray = np.full(
        shape=(model_count,),
        fill_value=1.0 / float(model_count),
        dtype=np.float64,
    )
    uniform_weight_vector = uniform_weight_vector / float(
        np.sum(uniform_weight_vector)
    )

    # [설계 의도] 정규화된 가중치 벡터가 확률 단체(Simplex) 합계 1.0 제약 조건을 수치 허용 오차 내에서 만족하는지 검증함
    weight_sum: float = float(np.sum(uniform_weight_vector))
    if abs(weight_sum - 1.0) > SIMPLEX_SUM_TOLERANCE:
        error_message = (
            f"Normalized uniform weights sum ({weight_sum:.12f}) deviates from 1.0 "
            f"beyond tolerance ({SIMPLEX_SUM_TOLERANCE})."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 직렬화 및 상위 결과 딕셔너리 호환성을 위해 NumPy 스칼라 대신 Python 기본 float로 매핑을 구성함
    uniform_weights: Dict[str, float] = dict(
        zip(model_names, uniform_weight_vector.tolist())
    )
    return uniform_weights, uniform_weight_vector