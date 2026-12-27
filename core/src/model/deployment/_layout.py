"""단일 모델 배포·복원 계층의 공통 디렉터리/파일명 레이아웃 계약과 식별자 정규화 SSOT 모듈입니다."""

from types import MappingProxyType
from typing import Mapping

# ==============================================================================
# Constants & Configuration
# ==============================================================================

# [디렉터리 계층 구조 설정]
DEFAULT_ARTIFACT_ROOT: str = "artifacts"  # 아티팩트 기본 루트 저장 경로
MODELS_DIR_NAME: str = "models"  # 챔피언 및 후보 단일 모델 바이너리 적재 경로
MODEL_METADATA_DIR_NAME: str = "metadata"  # 모델 메타데이터 및 리더보드 적재 하위 경로
EVALUATION_DIR_NAME: str = "evaluation"  # 모델 검증 시각화 아티팩트 적재 경로
XAI_DIR_NAME: str = "xai"  # XAI 감사 계층 최상위 디렉터리
XAI_FIGURES_DIR_NAME: str = "figures"  # XAI 고해상도 시각화 플롯 적재 경로
XAI_DATA_DIR_NAME: str = "data"  # XAI 수리통계 데이터 아티팩트 적재 경로
STRATEGY_HANDOFF_DIR_NAME: str = "strategy_handoff"  # 백테스팅 전략 인계 계약 디렉터리

# [영속화 파일명 및 확장자 계약]
MODEL_BINARY_EXTENSION: str = ".pkl"  # 모델 직렬화 표준 확장자
DEFAULT_SINGLE_MODEL_STEM: str = "champion_single_model"  # 기본 대표 단일 모델 파일 식별자
DEFAULT_SINGLE_MODEL_FILENAME: str = (
    f"{DEFAULT_SINGLE_MODEL_STEM}{MODEL_BINARY_EXTENSION}"
)  # 대표 단일 모델 바이너리 파일명
SINGLE_MODEL_METADATA_FILENAME: str = "champion_metadata.json"  # 대표 단일 모델 메타데이터 파일명
TRAINED_MODELS_METADATA_FILENAME: str = (
    "trained_models_metadata.json"
)  # 전체 학습 모델 종합 메타데이터 파일명
BATCH_LEADERBOARD_FILENAME: str = "batch_leaderboard.parquet"  # 전체 모델 HPO 마스터 리더보드 파일명
SHAP_VALUES_FILENAME: str = "shap_values_test.parquet"  # Holdout 원시 SHAP 행렬 파일명
FEATURE_IMPORTANCE_FILENAME: str = (
    "feature_importance_report.parquet"
)  # 피처별 통계 기여도 감사표 파일명
INFLECTION_POLICY_FILENAME: str = (
    "inflection_policy_summary.parquet"
)  # 리스크 변곡점 컷오프 정책표 파일명
REGIME_COHORT_AUDIT_FILENAME: str = (
    "regime_cohort_audit.parquet"
)  # 시장 국면 정량 코호트 감사표 파일명
XAI_SUMMARY_FILENAME: str = "xai_summary.json"  # XAI 공리 및 기댓값 요약 메타데이터 파일명
TEST_FEATURES_TARGET_FILENAME: str = (
    "test_features_and_target.parquet"
)  # Holdout 피처 및 타깃 행렬 파일명
TEST_PREDICTIONS_FILENAME: str = "test_predictions.parquet"  # 챔피언 모델 추론값 및 잔차 계약 파일명
EVALUATION_FIGURE_FILENAMES: Mapping[str, str] = MappingProxyType(
    {
        "dumbbell": "cv_vs_test_dumbbell.png",
        "underwater": "test_underwater_drawdown.png",
    }
)  # 모델 평가 플롯 키와 표준 저장 파일명 매핑
XAI_FIGURE_FILENAMES: Mapping[str, str] = MappingProxyType(
    {
        "global_summary": "shap_global_summary.png",
        "interaction": "shap_dependence_interaction.png",
        "waterfall": "shap_regime_waterfall.png",
        "rolling": "shap_dynamic_rolling_kospi.png",
        "inflection": "shap_risk_policy_boundary.png",
    }
)  # XAI 시각화 플롯 키와 표준 저장 파일명 매핑

# [모델 선택 모드 및 적격 판정 계약]
MODEL_SELECT_DEFAULT: str = "champion"  # 대표 단일 모델 단독 로드 모드
MODEL_SELECT_ALL: str = "all"  # 학습된 후보 단일 모델 전수 로드 모드
MODEL_SELECT_QUALIFIED: str = "qualified"  # 5대 도메인 게이트 통과 적격 모델 전용 로드 모드
FINAL_VERDICT_COL: str = "final_verdict"  # 게이트 감사 리포트 최종 적격 판정 컬럼명
VERDICT_QUALIFIED: str = "QUALIFIED"  # 5대 도메인 게이트 전수 통과 적격 판정 식별자
VERDICT_DISQUALIFIED: str = "DISQUALIFIED"  # 5대 도메인 게이트 미통과 탈락 판정 식별자
QUALIFIED_MODELS_KEY: str = "qualified_models"  # 메타데이터 적격 모델 목록 계약 키

# [XAI 중요도 감사표 공통 컬럼 계약]
FEATURE_NAME_COL: str = "Feature Name"  # 중요도 감사표 피처명 표준 컬럼명
MEAN_ABS_SHAP_COL: str = "Mean |SHAP|"  # 중요도 감사표 평균 절대 SHAP 표준 컬럼명
SIGNAL_CORR_COL: str = "Signal Corr"  # 중요도 감사표 신호 상관계수 표준 컬럼명


# ==============================================================================
# Public API Functions
# ==============================================================================


def normalize_model_identifier(identifier: str) -> str:
    """대소문자, 양끝 공백 및 언더스코어/하이픈 차이를 무시하도록 모델 식별자를 정규화합니다.

    Args:
        identifier (str): 정규화할 원본 모델 식별자 문자열.

    Returns:
        str: 공백 제거, 소문자 변환 및 ``_``/``-`` 구분자 제거가 완료된 정규화 식별자.

    Raises:
        TypeError: ``identifier``가 문자열(``str``)이 아닌 경우 발생.
    """
    # 1. 비문자열 입력에 대한 타입 선제 검증
    if not isinstance(identifier, str):
        raise TypeError(
            f"모델 식별자는 문자열(str)이어야 합니다: {type(identifier).__name__}"
        )

    # 2. 공백 제거, 소문자 변환 및 언더스코어·하이픈 구분자 통일
    return identifier.strip().lower().replace("_", "").replace("-", "")
