"""모델 평가(src.model.evaluation) 패키지의 PEP 562 지연 임포트 배럴 파사드.

경량 ETL·스크리너(`src.model.evaluation.metrics`) 및 게이트(`criteria`) 임포트 시
무거운 최적화·딥러닝·시각화 의존성(`optimization.overfit`, `torch`, `optuna`, `shap`, `matplotlib`)
유입과 `evaluation <-> optimization` 순환 참조를 원천 차단합니다.
"""

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from src.model.evaluation import metrics
    from src.model.evaluation.champion_selector import (
        ChampionModelSelector,
        ChampionSelectionResult,
    )
    from src.model.evaluation.composite_score import (
        compute_layer_scores,
        get_score,
        get_trial_score,
    )
    from src.model.evaluation.criteria import (
        FactorQualityGate,
        FinanceGate,
        MLValidityGate,
        OverfitGate,
        StatisticalGate,
        Weights,
        build_evaluation_gates,
        get_score_report,
    )
    from src.model.evaluation.ensemble_evaluator import evaluate_ensemble
    from src.model.evaluation.model_evaluator import ModelEvaluator
    from src.model.evaluation.schema import (
        EvaluationLayer,
        EvaluationMetric,
        EvaluationResult,
        MetricMetadata,
        OverfittingAuditResult,
    )


# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 공개 심볼별 (상대 서브모듈 경로, 속성명; None이면 서브모듈 자체 반환) 지연 임포트 매핑 테이블
_LAZY_EXPORTS: Dict[str, Tuple[str, Optional[str]]] = {
    "ModelEvaluator": (".model_evaluator", "ModelEvaluator"),              # 단일 회귀 모델 평가 엔진
    "ChampionModelSelector": (".champion_selector", "ChampionModelSelector"),  # 5대 게이트 기반 챔피언 선별기
    "ChampionSelectionResult": (".champion_selector", "ChampionSelectionResult"),  # 챔피언 선별 결과 불변 DTO
    "evaluate_ensemble": (".ensemble_evaluator", "evaluate_ensemble"),      # 앙상블 사후 평가 오케스트레이터
    "metrics": (".metrics", None),                                          # 10대 원자적 금융/통계 지표 서브모듈
    "EvaluationLayer": (".schema", "EvaluationLayer"),                      # 4대 평가 계층 Enum
    "EvaluationMetric": (".schema", "EvaluationMetric"),                    # 10대 평가 지표 표준 키 Enum
    "EvaluationResult": (".schema", "EvaluationResult"),                    # 단일 모델 평가 결과 불변 DTO
    "MetricMetadata": (".schema", "MetricMetadata"),                        # 지표 메타데이터 불변 DTO
    "OverfittingAuditResult": (".schema", "OverfittingAuditResult"),        # 과적합 감사 결과 불변 DTO
    "MLValidityGate": (".criteria", "MLValidityGate"),                      # Tier 1 ML 기초 유효성 게이트 DTO
    "FactorQualityGate": (".criteria", "FactorQualityGate"),                # Tier 2 팩터 신호 품질 게이트 DTO
    "FinanceGate": (".criteria", "FinanceGate"),                            # Tier 3 금융 리스크 성과 게이트 DTO
    "StatisticalGate": (".criteria", "StatisticalGate"),                    # Tier 4 통계적 유의성 게이트 DTO
    "OverfitGate": (".criteria", "OverfitGate"),                            # Tier 5 일반화 과적합 게이트 DTO
    "Weights": (".criteria", "Weights"),                                    # 2계층 복합 스코어 가중치 DTO
    "build_evaluation_gates": (".criteria", "build_evaluation_gates"),      # EvaluationConfig -> 게이트 변환 팩토리
    "get_score_report": (".criteria", "get_score_report"),                  # 5대 도메인 게이트 감사 리포트 생성기
    "get_score": (".composite_score", "get_score"),                         # 적격 모델 복합 스코어 리더보드 산출기
    "get_trial_score": (".composite_score", "get_trial_score"),             # 단일 Trial 연속 복합 스코어 산출기
    "compute_layer_scores": (".composite_score", "compute_layer_scores"),   # L1/L2 계층별 원천 부분 점수 SSOT 함수
}

__all__: List[str] = [  # evaluation 패키지 최상위 공개 심볼 목록
    "ModelEvaluator",
    "ChampionModelSelector",
    "ChampionSelectionResult",
    "evaluate_ensemble",
    "metrics",
    "EvaluationLayer",
    "EvaluationMetric",
    "EvaluationResult",
    "MetricMetadata",
    "OverfittingAuditResult",
    "MLValidityGate",
    "FactorQualityGate",
    "FinanceGate",
    "StatisticalGate",
    "OverfitGate",
    "Weights",
    "build_evaluation_gates",
    "get_score_report",
    "get_score",
    "get_trial_score",
    "compute_layer_scores",
]


# ==============================================================================
# Public API Functions
# ==============================================================================
def __getattr__(name: str) -> Any:
    """PEP 562 규약에 따라 evaluation 패키지의 공개 심볼 또는 서브모듈을 지연 로드합니다.

    Args:
        name (str): 조회할 공개 심볼 또는 서브모듈 명칭.

    Returns:
        Any: 지연 임포트된 공개 클래스, 함수 또는 서브모듈 객체.

    Raises:
        AttributeError: 공개 매핑(`_LAZY_EXPORTS`)에 등록되지 않은 속성 접근 시 발생.
    """
    # 1. 공개 지연 임포트 매핑에 미등록된 속성 접근 차단
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # 2. 대상 서브모듈을 지연 임포트하고 서브모듈 자체 또는 하위 심볼 추출
    module_path, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_path, __name__)
    value: Any = module if attr_name is None else getattr(module, attr_name)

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
