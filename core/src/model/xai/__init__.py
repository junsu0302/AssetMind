"""설명 가능성 분석(src.model.xai) 패키지의 PEP 562 지연 임포트 배럴 파사드.

경량 스키마 모듈(`src.model.xai.shap_schema`)만 참조하는 호출자(예: 시각화 모듈)가
무거운 SHAP 연산 엔진 및 PyTorch 의존성(`shap`, `torch`)을 불필요하게 로드하지 않도록 격리합니다.
"""

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

if TYPE_CHECKING:
    from src.model.xai.shap_explainer import (
        ShapExplainer,
        explain_champion_model,
    )
    from src.model.xai.shap_schema import (
        AdditivityAuditResult,
        InflectionPointResult,
        InflectionPolicyResult,
        RegimeCohortResult,
        ShapResult,
        StressScenarioConfig,
    )


# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 공개 심볼별 (상대 서브모듈 경로, 속성명) 지연 임포트 매핑 테이블
_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ShapExplainer": (".shap_explainer", "ShapExplainer"),                  # 다형성 SHAP 연산·감사 오케스트레이터
    "explain_champion_model": (".shap_explainer", "explain_champion_model"),  # 챔피언 모델 SHAP 설명 공개 진입점 함수
    "ShapResult": (".shap_schema", "ShapResult"),                            # SHAP 분석 산출물 통합 불변 DTO
    "AdditivityAuditResult": (".shap_schema", "AdditivityAuditResult"),      # Shapley 가산성 공리 검정 결과 DTO
    "InflectionPointResult": (".shap_schema", "InflectionPointResult"),      # 개별 리스크 팩터 변곡점 분석 결과 DTO
    "InflectionPolicyResult": (".shap_schema", "InflectionPolicyResult"),    # 다중 팩터 변곡점 정책 집계 DTO
    "RegimeCohortResult": (".shap_schema", "RegimeCohortResult"),            # 5대 시장 국면 코호트 감사 결과 DTO
    "StressScenarioConfig": (".shap_schema", "StressScenarioConfig"),        # 시장 스트레스 이벤트 정의 DTO
}

__all__: List[str] = [  # xai 패키지 최상위 공개 심볼 목록
    "ShapExplainer",
    "explain_champion_model",
    "ShapResult",
    "AdditivityAuditResult",
    "InflectionPointResult",
    "InflectionPolicyResult",
    "RegimeCohortResult",
    "StressScenarioConfig",
]


# ==============================================================================
# Public API Functions
# ==============================================================================
def __getattr__(name: str) -> Any:
    """PEP 562 규약에 따라 xai 패키지의 공개 심볼을 지연 로드합니다.

    Args:
        name (str): 조회할 공개 심볼 명칭.

    Returns:
        Any: 지연 임포트된 공개 클래스 또는 함수 객체.

    Raises:
        AttributeError: 공개 매핑(`_LAZY_EXPORTS`)에 등록되지 않은 속성 접근 시 발생.
    """
    # 1. 공개 지연 임포트 매핑에 미등록된 속성 접근 차단
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # 2. 대상 서브모듈을 지연 임포트하고 요청 심볼 추출
    module_path, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_path, __name__)
    value: Any = getattr(module, attr_name)

    # 3. 모듈 네임스페이스에 캐싱하여 후속 접근 시 즉시 반환 보장
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    """자동완성 및 dir() 탐색을 위해 지연 공개 심볼을 포함한 전체 속성 목록을 반환합니다.

    Returns:
        List[str]: 사전순으로 정렬된 모듈 속성 및 공개 심볼 명칭 리스트.
    """
    # 현재 바인딩된 모듈 속성과 공개 심볼 목록을 병합 후 정렬 반환
    return sorted(set(globals()) | set(__all__))
