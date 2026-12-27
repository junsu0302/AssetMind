"""단일 모델 배포·복원 및 아티팩트 레이아웃 공개 API를 PEP 562 지연 임포트로 제공합니다."""

from importlib import import_module
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Tuple

if TYPE_CHECKING:
    from src.model.deployment._layout import (
        DEFAULT_ARTIFACT_ROOT,
        MODEL_SELECT_ALL,
        MODEL_SELECT_DEFAULT,
        MODEL_SELECT_QUALIFIED,
        normalize_model_identifier,
    )
    from src.model.deployment.single_model_deployer import deploy_single_model
    from src.model.deployment.single_model_loader import (
        LoadedSingleModelArtifacts,
        load_single_model,
    )

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_LAZY_EXPORT_MAP: Mapping[str, Tuple[str, str]] = MappingProxyType(
    {
        "deploy_single_model": (
            "src.model.deployment.single_model_deployer",
            "deploy_single_model",
        ),
        "load_single_model": (
            "src.model.deployment.single_model_loader",
            "load_single_model",
        ),
        "LoadedSingleModelArtifacts": (
            "src.model.deployment.single_model_loader",
            "LoadedSingleModelArtifacts",
        ),
        "normalize_model_identifier": (
            "src.model.deployment._layout",
            "normalize_model_identifier",
        ),
        "DEFAULT_ARTIFACT_ROOT": (
            "src.model.deployment._layout",
            "DEFAULT_ARTIFACT_ROOT",
        ),
        "MODEL_SELECT_DEFAULT": (
            "src.model.deployment._layout",
            "MODEL_SELECT_DEFAULT",
        ),
        "MODEL_SELECT_ALL": (
            "src.model.deployment._layout",
            "MODEL_SELECT_ALL",
        ),
        "MODEL_SELECT_QUALIFIED": (
            "src.model.deployment._layout",
            "MODEL_SELECT_QUALIFIED",
        ),
    }
)  # 공개 심볼명과 (하위 모듈 경로, 속성명) 지연 로딩 매핑 테이블

__all__: List[str] = [
    "DEFAULT_ARTIFACT_ROOT",
    "LoadedSingleModelArtifacts",
    "MODEL_SELECT_ALL",
    "MODEL_SELECT_DEFAULT",
    "MODEL_SELECT_QUALIFIED",
    "deploy_single_model",
    "load_single_model",
    "normalize_model_identifier",
]  # 외부 공개 심볼 목록


# ==============================================================================
# Public API Functions
# ==============================================================================


def __getattr__(name: str) -> Any:
    """PEP 562 지연 임포트로 공개 심볼을 최초 접근 시점에만 로드하고 모듈 전역에 캐싱합니다.

    ``load_single_model`` 또는 ``normalize_model_identifier``만 임포트할 때
    ``single_model_deployer``의 ``matplotlib`` 의존성이 로드되지 않도록 격리합니다.

    Args:
        name (str): 조회할 공개 심볼 이름.

    Returns:
        Any: 요청된 공개 함수, 클래스 또는 상수 객체.

    Raises:
        AttributeError: ``name``이 공개 심볼 목록에 등록되지 않은 경우 발생.
    """
    # 1. 지연 노출 매핑 테이블에서 대상 모듈 경로 및 속성명 조회
    target: Optional[Tuple[str, str]] = _LAZY_EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # 2. 대상 하위 모듈만 지연 임포트해 속성을 추출하고 모듈 전역에 캐싱
    module_path, attr_name = target
    resolved_value: Any = getattr(import_module(module_path), attr_name)
    globals()[name] = resolved_value
    return resolved_value


def __dir__() -> List[str]:
    """모듈 전역 심볼과 공개 지연 노출 심볼 목록을 정렬하여 반환합니다.

    Returns:
        List[str]: 정렬된 모듈 속성 및 공개 심볼 이름 목록.
    """
    # 1. 현재 모듈 전역 속성과 공개 심볼 목록을 합집합으로 병합해 정렬 반환
    return sorted(set(globals().keys()) | set(__all__))
