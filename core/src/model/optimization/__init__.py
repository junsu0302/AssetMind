"""모델 최적화 패키지(src.model.optimization)의 공개 API를 PEP 562 지연 임포트로 제공합니다."""

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from src.model.optimization import overfit as overfit
    from src.model.optimization.ensemble_optimizer import (
        optimize_ensemble as optimize_ensemble,
    )
    from src.model.optimization.ensemble_pruner import (
        prune_ensemble_weights as prune_ensemble_weights,
    )
    from src.model.optimization.model_optimizer import (
        BatchOptimizationResult as BatchOptimizationResult,
        ModelOptimizer as ModelOptimizer,
    )
    from src.model.optimization.overfit import OverfitValidator as OverfitValidator
    from src.model.optimization.search_space import (
        audit_search_space_boundaries as audit_search_space_boundaries,
        build_conservative_search_space as build_conservative_search_space,
        get_regularized_baseline_params as get_regularized_baseline_params,
        get_search_spaces as get_search_spaces,
    )
    from src.model.optimization.walk_forward_optimizer import (
        SingleOptimizationResult as SingleOptimizationResult,
        WalkForwardOptimizer as WalkForwardOptimizer,
        compute_decay_sample_weights as compute_decay_sample_weights,
    )

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [PEP 562 지연 임포트 공개 심볼·서브모듈 매핑 레지스트리]
_LAZY_EXPORTS: Dict[str, Tuple[str, Optional[str]]] = {
    "BatchOptimizationResult": (
        "src.model.optimization.model_optimizer",
        "BatchOptimizationResult",
    ),  # 다중 모델 일괄 HPO 결과 불변 DTO
    "ModelOptimizer": (
        "src.model.optimization.model_optimizer",
        "ModelOptimizer",
    ),  # 다중 ML/DL 회귀 모델 일괄 HPO 오케스트레이터
    "OverfitValidator": (
        "src.model.optimization.overfit",
        "OverfitValidator",
    ),  # CSCV PBO·OOF DSR·Purged Bootstrap 무상태 과적합 검증 파사드
    "SingleOptimizationResult": (
        "src.model.optimization.walk_forward_optimizer",
        "SingleOptimizationResult",
    ),  # 단일 모델 Walk-Forward HPO·사후 선별 결과 불변 DTO
    "WalkForwardOptimizer": (
        "src.model.optimization.walk_forward_optimizer",
        "WalkForwardOptimizer",
    ),  # 단일 회귀 모델 Expanding Walk-Forward HPO 최적화기
    "audit_search_space_boundaries": (
        "src.model.optimization.search_space",
        "audit_search_space_boundaries",
    ),  # HPO 최적 파라미터의 탐색 공간 경계 도달 여부 통합 감사 함수
    "build_conservative_search_space": (
        "src.model.optimization.search_space",
        "build_conservative_search_space",
    ),  # PBO 과적합 감지 시 Auto-Retry용 보수적 탐색 공간 축소 생성 함수
    "compute_decay_sample_weights": (
        "src.model.optimization.walk_forward_optimizer",
        "compute_decay_sample_weights",
    ),  # 지수 반감기 기반 최신 관측치 가중치 정규화 생성 함수
    "get_regularized_baseline_params": (
        "src.model.optimization.search_space",
        "get_regularized_baseline_params",
    ),  # Post-HPO 폴백용 탐색 공간 내 강정규화 안전 기준 파라미터 도출 함수
    "get_search_spaces": (
        "src.model.optimization.search_space",
        "get_search_spaces",
    ),  # ML/DL 전체 회귀 모델 기본 HPO 탐색 공간 딥카피 반환 함수
    "optimize_ensemble": (
        "src.model.optimization.ensemble_optimizer",
        "optimize_ensemble",
    ),  # OOF 기반 이기종 앙상블 가중치 최적화·PBO·가지치기 총괄 함수
    "overfit": (
        "src.model.optimization.overfit",
        None,
    ),  # 과적합 검증 코어·파사드 경량 서브패키지 지연 노출
    "prune_ensemble_weights": (
        "src.model.optimization.ensemble_pruner",
        "prune_ensemble_weights",
    ),  # 미세 가중치 절삭 및 이중 가드레일 기반 후진 소거 가지치기 함수
}

__all__: List[str] = [  # 외부 공개 최적화 API 심볼 목록(정렬 유지)
    "BatchOptimizationResult",
    "ModelOptimizer",
    "OverfitValidator",
    "SingleOptimizationResult",
    "WalkForwardOptimizer",
    "audit_search_space_boundaries",
    "build_conservative_search_space",
    "compute_decay_sample_weights",
    "get_regularized_baseline_params",
    "get_search_spaces",
    "optimize_ensemble",
    "prune_ensemble_weights",
]


# ==============================================================================
# Public API Functions
# ==============================================================================
def __getattr__(name: str) -> Any:
    """요청된 최적화 공개 심볼 또는 경량 서브모듈을 최초 접근 시 지연 임포트해 반환합니다.

    ``import src.model.optimization.overfit`` 실행 시 ``optuna``·``torch``·``xgboost``·``catboost``
    등 무거운 의존성이 선행 로드되지 않도록 PEP 562 모듈 레벨 지연 해석을 적용합니다.

    Args:
        name (str): 조회할 패키지 속성(공개 클래스·함수 또는 등록된 서브모듈) 이름.

    Returns:
        Any: 지연 임포트 및 모듈 네임스페이스 캐싱이 완료된 심볼 또는 서브모듈 객체.

    Raises:
        AttributeError: ``name``이 공개 지연 임포트 레지스트리에 등록되지 않은 경우 발생.
    """
    # 1. 등록된 지연 공개 심볼·서브모듈인지 검증하고 미등록 속성은 표준 AttributeError 송출
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # 2. 대상 하위 모듈 지연 임포트, 심볼 추출 및 모듈 네임스페이스 캐싱 위임
    return _resolve_lazy_attribute(name)


def __dir__() -> List[str]:
    """지연 공개 심볼과 현재 모듈 네임스페이스 속성을 합친 정렬 목록을 반환합니다.

    Returns:
        List[str]: ``dir(src.model.optimization)`` 조회 시 반환되는 정렬된 속성 이름 목록.
    """
    # 1. 기존 모듈 네임스페이스 키와 지연 공개 레지스트리 키를 중복 제거·정렬 반환
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_lazy_attribute(name: str) -> Any:
    """레지스트리 매핑으로 대상 모듈을 지연 임포트하고 속성을 모듈 네임스페이스에 캐싱합니다."""
    # 1. 레지스트리에서 대상 모듈 경로와 속성명 조회 후 모듈 지연 임포트 실행
    module_path, attr_name = _LAZY_EXPORTS[name]
    loaded_module = importlib.import_module(module_path)

    # 2. 서브모듈 자체(attr_name=None) 또는 대상 심볼 추출 후 globals() 캐싱 반환
    resolved_value: Any = (
        loaded_module if attr_name is None else getattr(loaded_module, attr_name)
    )
    globals()[name] = resolved_value
    return resolved_value
