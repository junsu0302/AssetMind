"""모델 평가·최적화·XAI 시각화(src.model.visualization) 패키지의 PEP 562 지연 임포트 배럴 파사드.

평가 시각화(`EvaluationVisualizer`)나 테마 스키마만 참조할 때
HPO 시각화(`optuna`) 및 SHAP 시각화(`shap`) 의존성이 강제 로드되지 않도록 격리합니다.
"""

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

if TYPE_CHECKING:
    from src.model.visualization.evaluation_visualizer import (
        EvaluationVisualizer,
        plot_cv_vs_test_dumbbell,
        plot_underwater_drawdown,
    )
    from src.model.visualization.optimizer_visualizer import (
        OptimizerVisualizer,
        get_trial_history_table,
        plot_model_hpo_dashboard,
    )
    from src.model.visualization.schema import (
        DEFAULT_THEME,
        VisualizationTheme,
        create_custom_theme,
        get_default_theme,
    )
    from src.model.visualization.shap_visualizer import (
        ShapVisualizer,
        plot_dependence_interaction,
        plot_dynamic_rolling_shap,
        plot_global_summary,
        plot_inflection_sizing,
        plot_regime_waterfall,
    )


# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 공개 심볼별 (상대 서브모듈 경로, 속성명) 지연 임포트 매핑 테이블
_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "OptimizerVisualizer": (".optimizer_visualizer", "OptimizerVisualizer"),            # HPO 감사 시각화 파사드 클래스
    "EvaluationVisualizer": (".evaluation_visualizer", "EvaluationVisualizer"),         # Holdout 평가·리스크 시각화 파사드 클래스
    "ShapVisualizer": (".shap_visualizer", "ShapVisualizer"),                           # SHAP 설명 가능성 시각화 파사드 클래스
    "VisualizationTheme": (".schema", "VisualizationTheme"),                            # 시각화 디자인 테마 통합 불변 DTO
    "DEFAULT_THEME": (".schema", "DEFAULT_THEME"),                                      # 시스템 전역 기본 테마 불변 인스턴스
    "get_default_theme": (".schema", "get_default_theme"),                              # 기본 시각화 테마 조회 함수
    "create_custom_theme": (".schema", "create_custom_theme"),                          # 사용자 정의 시각화 테마 생성 함수
    "plot_model_hpo_dashboard": (".optimizer_visualizer", "plot_model_hpo_dashboard"),  # fANOVA 및 Top-2 슬라이스 대시보드
    "get_trial_history_table": (".optimizer_visualizer", "get_trial_history_table"),    # Optuna 완료 Trial 랭킹표 추출기
    "plot_cv_vs_test_dumbbell": (".evaluation_visualizer", "plot_cv_vs_test_dumbbell"),  # CV 대비 Test 유지율 덤벨 차트
    "plot_underwater_drawdown": (".evaluation_visualizer", "plot_underwater_drawdown"),  # 실현 PnL 및 언더워터 낙폭 플롯
    "plot_global_summary": (".shap_visualizer", "plot_global_summary"),                 # 글로벌 SHAP 중요도·Beeswarm 패널
    "plot_dependence_interaction": (".shap_visualizer", "plot_dependence_interaction"),  # 2차 교호작용 히트맵·반응곡선 패널
    "plot_regime_waterfall": (".shap_visualizer", "plot_regime_waterfall"),              # 시장 국면 코호트/이벤트 Waterfall 차트
    "plot_dynamic_rolling_shap": (".shap_visualizer", "plot_dynamic_rolling_shap"),      # 시계열 롤링 SHAP 기여도 전이 차트
    "plot_inflection_sizing": (".shap_visualizer", "plot_inflection_sizing"),            # 리스크 변곡점·사이징 정책 대시보드
}

__all__: List[str] = [  # visualization 패키지 최상위 공개 심볼 목록
    "OptimizerVisualizer",
    "EvaluationVisualizer",
    "ShapVisualizer",
    "VisualizationTheme",
    "DEFAULT_THEME",
    "get_default_theme",
    "create_custom_theme",
    "plot_model_hpo_dashboard",
    "get_trial_history_table",
    "plot_cv_vs_test_dumbbell",
    "plot_underwater_drawdown",
    "plot_global_summary",
    "plot_dependence_interaction",
    "plot_regime_waterfall",
    "plot_dynamic_rolling_shap",
    "plot_inflection_sizing",
]


# ==============================================================================
# Public API Functions
# ==============================================================================
def __getattr__(name: str) -> Any:
    """PEP 562 규약에 따라 visualization 패키지의 공개 심볼을 지연 로드합니다.

    Args:
        name (str): 조회할 공개 심볼 명칭.

    Returns:
        Any: 지연 임포트된 공개 클래스, 함수 또는 테마 상수 객체.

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
