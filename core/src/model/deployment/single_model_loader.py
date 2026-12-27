import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

# ==============================================================================
# Constants & Configuration
# ==============================================================================

# [디렉터리 계층 구조 설정]
DEFAULT_ARTIFACT_ROOT: str = "artifacts"  # 아티팩트 기본 루트 저장 경로
MODELS_DIR_NAME: str = "models"  # 챔피언 및 8종 단일 모델 바이너리 전용 적재 경로
MODEL_METADATA_DIR_NAME: str = "metadata"  # 모델 메타데이터 및 리더보드 적재 하위 디렉터리
EVALUATION_DIR_NAME: str = "evaluation"  # 모델 검증 시각화 아티팩트 적재 경로
XAI_DIR_NAME: str = "xai"  # XAI 감사 계층 최상위 디렉터리
XAI_FIGURES_DIR_NAME: str = "figures"  # XAI 고해상도 시각화 플롯 디렉터리
XAI_DATA_DIR_NAME: str = "data"  # XAI 수리통계 데이터 아티팩트 디렉터리
STRATEGY_HANDOFF_DIR_NAME: str = "strategy_handoff"  # 백테스팅 전략 인계 계약 디렉터리

# [영속화 파일 식별자 설정]
MODEL_BINARY_EXTENSION: str = ".pkl"  # 모델 직렬화 표준 확장자
DEFAULT_SINGLE_MODEL_STEM: str = "champion_single_model"  # 기본 대표 단일 모델 파일 식별자
DEFAULT_SINGLE_MODEL_FILENAME: str = f"{DEFAULT_SINGLE_MODEL_STEM}{MODEL_BINARY_EXTENSION}"  # 대표 단일 모델 파일명
SINGLE_MODEL_METADATA_FILENAME: str = "champion_metadata.json"  # 대표 단일 모델 메타데이터 파일명
TRAINED_MODELS_METADATA_FILENAME: str = "trained_models_metadata.json"  # 전체 학습 모델 종합 메타데이터 파일명
BATCH_LEADERBOARD_FILENAME: str = "batch_leaderboard.parquet"  # 전체 모델 HPO 마스터 리더보드 파일명
SHAP_VALUES_FILENAME: str = "shap_values_test.parquet"  # Holdout 원시 SHAP 행렬 파일명
FEATURE_IMPORTANCE_FILENAME: str = "feature_importance_report.parquet"  # 피처별 통계 기여도 감사표 파일명
INFLECTION_POLICY_FILENAME: str = "inflection_policy_summary.parquet"  # 리스크 변곡점 컷오프 정책표 파일명
REGIME_COHORT_AUDIT_FILENAME: str = "regime_cohort_audit.parquet"  # 5대 시장 국면 정량 감사표 파일명
XAI_SUMMARY_FILENAME: str = "xai_summary.json"  # XAI 공리 메타데이터 파일명
TEST_FEATURES_TARGET_FILENAME: str = "test_features_and_target.parquet"  # Holdout 피처 및 타깃 파일명
TEST_PREDICTIONS_FILENAME: str = "test_predictions.parquet"  # 챔피언 모델 추론값 및 잔차 파일명

# [모델 선택 모드 상수 설정]
MODEL_SELECT_DEFAULT: str = "champion"  # 대표 단일 모델 단독 로드 모드
MODEL_SELECT_ALL: str = "all"  # 학습된 8종 단일 모델 전수 로드 모드
MODEL_SELECT_QUALIFIED: str = "qualified"  # 5대 도메인 게이트 통과 적격 모델 전용 로드 모드

# ==============================================================================
# Public API Functions
# ==============================================================================


@dataclass(frozen=True)
class LoadedSingleModelArtifacts:
    """선택적으로 로드된 단일 모델(또는 모델군) 및 다차원 아티팩트를 보존하는 불변 컨테이너 DTO.

    Attributes:
        model (Any): 주 선택 단일 모델 인스턴스.
        metadata (Dict[str, Any]): 주 선택 모델의 하이퍼파라미터 및 검증 메타데이터.
        xai_summary (Dict[str, Any]): XAI 기댓값 및 가산성 공리 오차 요약 정보.
        feature_importance_report (pd.DataFrame): 피처별 SHAP 기여도 및 방향성 통계 감사표.
        shap_values (pd.DataFrame): Holdout 테스트 구간의 원시 SHAP 행렬.
        test_features_and_target (pd.DataFrame): Holdout 테스트 구간의 피처 및 타깃 행렬.
        test_predictions (pd.DataFrame): 챔피언 단일 모델의 Holdout 예측값 및 잔차 행렬.
        artifact_paths (Dict[str, Path]): 영속화 계층 내 주요 산출물 파일 경로 매핑 딕셔너리.
        models (Dict[str, Any]): 요청 조건에 따라 로드된 모델명-모델 인스턴스 매핑 딕셔너리.
        trained_models_metadata (Dict[str, Any]): 전체 학습 단일 모델군의 종합 메타데이터.
        batch_leaderboard (Optional[pd.DataFrame]): 전 모델 Walk-Forward HPO 마스터 리더보드.
        inflection_policy_summary (Optional[pd.DataFrame]): 리스크 변곡점 컷오프 정책 요약표.
        regime_cohort_audit (Optional[pd.DataFrame]): 5대 시장 국면 코호트 정량 감사표.
        qualified_model_names (Tuple[str, ...]): 5대 도메인 게이트를 통과한 적격 단일 모델 식별자 튜플.
    """

    model: Any
    metadata: Dict[str, Any]
    xai_summary: Dict[str, Any]
    feature_importance_report: pd.DataFrame
    shap_values: pd.DataFrame
    test_features_and_target: pd.DataFrame
    test_predictions: pd.DataFrame
    artifact_paths: Dict[str, Path]
    models: Dict[str, Any] = field(default_factory=dict)
    trained_models_metadata: Dict[str, Any] = field(default_factory=dict)
    batch_leaderboard: Optional[pd.DataFrame] = None
    inflection_policy_summary: Optional[pd.DataFrame] = None
    regime_cohort_audit: Optional[pd.DataFrame] = None
    qualified_model_names: Tuple[str, ...] = ()


def load_single_model(
    model: Union[str, List[str]] = MODEL_SELECT_DEFAULT,
    artifact_root: Union[str, Path] = DEFAULT_ARTIFACT_ROOT,
) -> LoadedSingleModelArtifacts:
    """지정된 조건(단일 모델명, 대표 모델, 적격 풀, 복수 리스트, 전체)에 맞는 단일 모델과 아티팩트를 복원합니다.

    Args:
        model (Union[str, List[str]]): 로드할 모델 식별자.
            - "champion": 최종 선정된 대표 단일 모델 1개 로드.
            - "qualified": 5대 도메인 게이트를 통과한 적격 단일 모델만 Fail-Closed 모드로 로드.
            - "xgboost", "tcn" 등: 해당 단일 모델 1개만 로드 (대소문자 무관).
            - ["xgboost", "tcn"] 등: 지정된 복수 모델만 선택 로드.
            - "all": 저장된 8종 최적 단일 모델 전체 로드.
            Defaults to MODEL_SELECT_DEFAULT.
        artifact_root (Union[str, Path]): 최상위 아티팩트 디렉터리 경로.
            Defaults to DEFAULT_ARTIFACT_ROOT.

    Returns:
        LoadedSingleModelArtifacts: 선택된 모델 인스턴스(model/models), 적격 모델 목록, 메타데이터, SHAP 및 데이터셋 컨테이너.

    Raises:
        FileNotFoundError: 필수 디렉터리 또는 요청한 모델·데이터 파일이 디스크에 존재하지 않을 경우 발생.
        ValueError: 요청한 모델 식별자가 유효하지 않거나, "qualified" 모드에서 적격 모델 목록이 비어 있거나
            적격 모델 바이너리가 디스크에 누락된 경우 발생.
    """
    # 1. 아티팩트 루트 및 하위 필수 디렉터리 계층 무결성 검증
    base_path: Path = Path(artifact_root)
    _validate_artifact_hierarchy(base_path=base_path)

    # 2. 계층별 세부 디렉터리 경로 설정
    models_dir: Path = base_path / MODELS_DIR_NAME
    metadata_dir: Path = models_dir / MODEL_METADATA_DIR_NAME
    xai_data_dir: Path = base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME
    strategy_dir: Path = base_path / STRATEGY_HANDOFF_DIR_NAME

    # 3. 요청 조건에 부합하는 단일 모델(또는 모델군) 및 메타데이터 역직렬화
    (
        primary_model,
        active_metadata,
        loaded_models,
        trained_models_metadata,
        batch_leaderboard,
        qualified_model_names,
    ) = _load_single_model_layer(
        models_dir=models_dir,
        metadata_dir=metadata_dir,
        requested_model=model,
    )

    # 4. 백테스팅 및 앙상블 인계용 피처-타깃 및 예측 데이터셋 역직렬화
    features_and_target, predictions = _load_strategy_layer(strategy_dir=strategy_dir)

    # 5. XAI 요약 메타데이터, SHAP 행렬 및 정책·국면 감사 테이블 역직렬화
    xai_summary, shap_values, importance_report, inflection_policy, regime_cohort = _load_xai_layer(
        xai_data_dir=xai_data_dir,
        features_and_target=features_and_target,
    )

    # 6. 전체 산출물 파일 경로 매핑 수집 및 불변 컨테이너 DTO 반환
    artifact_paths: Dict[str, Path] = _collect_artifact_paths(base_path=base_path)

    return LoadedSingleModelArtifacts(
        model=primary_model,
        metadata=active_metadata,
        xai_summary=xai_summary,
        feature_importance_report=importance_report,
        shap_values=shap_values,
        test_features_and_target=features_and_target,
        test_predictions=predictions,
        artifact_paths=artifact_paths,
        models=loaded_models,
        trained_models_metadata=trained_models_metadata,
        batch_leaderboard=batch_leaderboard,
        inflection_policy_summary=inflection_policy,
        regime_cohort_audit=regime_cohort,
        qualified_model_names=qualified_model_names,
    )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================


def _validate_artifact_hierarchy(base_path: Path) -> None:
    """아티팩트 최상위 디렉터리 및 필수 계층 폴더의 물리적 실재성을 검증합니다."""
    # 1. 최상위 루트 디렉터리 존재 여부 확인
    if not base_path.exists():
        raise FileNotFoundError(f"아티팩트 루트 디렉터리가 존재하지 않습니다: {base_path.resolve()}")

    # 2. 모델, 메타데이터, XAI, 전략 인계 필수 하위 디렉터리 순회 검증
    required_directories: List[Path] = [
        base_path / MODELS_DIR_NAME,
        base_path / MODELS_DIR_NAME / MODEL_METADATA_DIR_NAME,
        base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME,
        base_path / STRATEGY_HANDOFF_DIR_NAME,
    ]
    for directory_path in required_directories:
        if not directory_path.is_dir():
            raise FileNotFoundError(f"필수 아티팩트 하위 디렉터리가 결손되었습니다: {directory_path.resolve()}")


def _normalize_model_identifier(identifier: str) -> str:
    """대소문자 및 언더스코어/하이픈 차이를 무시하고 모델명을 비교하기 위해 정규화합니다."""
    # 공백 제거, 소문자 변환 및 구분자 통일
    return identifier.strip().lower().replace("_", "").replace("-", "")


def _resolve_available_model_files(models_dir: Path) -> Dict[str, Path]:
    """models 디렉터리 내 저장된 후보 단일 모델 파일(대표 모델 파일 제외) 매핑을 반환합니다."""
    # 대표 모델 바이너리를 제외한 개별 학습 모델 파일 스캔 및 매핑
    available_files: Dict[str, Path] = {}
    for file_path in sorted(models_dir.glob(f"*{MODEL_BINARY_EXTENSION}")):
        if file_path.name == DEFAULT_SINGLE_MODEL_FILENAME:
            continue
        available_files[file_path.stem] = file_path
    return available_files


def _match_model_path(
    target_name: str,
    available_files: Dict[str, Path],
    models_dir: Path,
) -> Tuple[str, Path]:
    """사용자 입력 모델명을 실제 저장된 정규 모델명과 파일 경로로 변환합니다."""
    # 1. 입력 식별자 정규화
    normalized_target: str = _normalize_model_identifier(target_name)

    # 2. 대표 단일 모델(champion) 요청 여부 판별 및 경로 반환
    if normalized_target in {
        _normalize_model_identifier(MODEL_SELECT_DEFAULT),
        _normalize_model_identifier(DEFAULT_SINGLE_MODEL_STEM),
    }:
        default_path: Path = models_dir / DEFAULT_SINGLE_MODEL_FILENAME
        if not default_path.exists():
            raise FileNotFoundError(f"기본 단일 모델 파일이 존재하지 않습니다: {default_path}")
        return DEFAULT_SINGLE_MODEL_STEM, default_path

    # 3. 개별 후보 모델 파일 목록과 대조하여 일치하는 경로 반환
    for canonical_name, file_path in available_files.items():
        if _normalize_model_identifier(canonical_name) == normalized_target:
            return canonical_name, file_path

    raise ValueError(
        f"요청한 모델('{target_name}')을 찾을 수 없습니다. "
        f"선택 가능한 모델: {list(available_files.keys())} 또는 "
        f"'{MODEL_SELECT_DEFAULT}', '{MODEL_SELECT_QUALIFIED}', '{MODEL_SELECT_ALL}'"
    )


def _extract_qualified_model_names(
    trained_models_metadata: Dict[str, Any],
    champion_metadata: Dict[str, Any],
) -> Optional[Tuple[str, ...]]:
    """메타데이터에서 적격 모델명 튜플을 추출합니다 (trained_models_metadata 우선, champion_metadata 폴백)."""
    # 1. 전체 학습 모델 메타데이터 우선 조회 후 키 부재 시 챔피언 메타데이터로 폴백
    for metadata_source in (trained_models_metadata, champion_metadata):
        if "qualified_models" not in metadata_source:
            continue
        raw_qualified: Any = metadata_source["qualified_models"]
        if raw_qualified is None:
            continue
        if not isinstance(raw_qualified, (list, tuple)):
            raise ValueError(
                f"메타데이터의 'qualified_models' 형식이 올바르지 않습니다: {type(raw_qualified).__name__}"
            )
        deduplicated_names: List[str] = list(
            dict.fromkeys(
                str(name).strip() for name in raw_qualified if str(name).strip()
            )
        )
        return tuple(deduplicated_names)

    # 2. 두 메타데이터 모두에 적격 목록 계약이 부재한 레거시 상태 반환
    return None


def _load_qualified_models(
    qualified_model_names: Optional[Tuple[str, ...]],
    available_files: Dict[str, Path],
) -> Dict[str, Any]:
    """적격 모델 목록과 디스크 바이너리를 Fail-Closed 원칙으로 검증하고 선택 역직렬화합니다."""
    # 1. 적격 목록 부재 또는 공집합 시 탈락 모델 대체 없이 즉시 Fail-Closed 차단
    if not qualified_model_names:
        raise ValueError(
            "적격 모델 목록(qualified_models)이 비어 있거나 메타데이터에 존재하지 않습니다. "
            "Fail-Closed 정책에 따라 탈락 모델로 대체하지 않고 로드를 중단합니다."
        )

    # 2. 적격 목록에 명시된 모든 모델 바이너리가 디스크에 실재하는지 사전 검증
    normalized_available: Dict[str, Tuple[str, Path]] = {
        _normalize_model_identifier(canonical_name): (canonical_name, file_path)
        for canonical_name, file_path in available_files.items()
    }
    resolved_targets: List[Tuple[str, Path]] = []
    missing_models: List[str] = []

    for qualified_name in qualified_model_names:
        if qualified_name in available_files and available_files[qualified_name].is_file():
            resolved_targets.append((qualified_name, available_files[qualified_name]))
            continue

        normalized_match: Optional[Tuple[str, Path]] = normalized_available.get(
            _normalize_model_identifier(qualified_name)
        )
        if normalized_match is not None and normalized_match[1].is_file():
            resolved_targets.append(normalized_match)
        else:
            missing_models.append(qualified_name)

    if missing_models:
        raise ValueError(
            f"적격 모델 바이너리({MODEL_BINARY_EXTENSION})가 디스크에 누락되었습니다: {missing_models} "
            f"(디스크 보유 모델: {list(available_files.keys())}). "
            "Fail-Closed 정책에 따라 탈락 모델로 대체하지 않고 로드를 중단합니다."
        )

    # 3. 검증을 통과한 적격 모델 바이너리만 선택적으로 역직렬화
    return {
        canonical_name: joblib.load(file_path)
        for canonical_name, file_path in resolved_targets
    }


def _load_single_model_layer(
    models_dir: Path,
    metadata_dir: Path,
    requested_model: Union[str, List[str]],
) -> Tuple[
    Any,
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Optional[pd.DataFrame],
    Tuple[str, ...],
]:
    """요청된 조건(champion, qualified, 단일 모델명, 리스트, all)에 해당하는 모델과 메타데이터를 역직렬화합니다."""
    # 1. 메타데이터 및 마스터 리더보드 파일 경로 정의
    single_metadata_path: Path = metadata_dir / SINGLE_MODEL_METADATA_FILENAME
    trained_metadata_path: Path = metadata_dir / TRAINED_MODELS_METADATA_FILENAME
    leaderboard_path: Path = metadata_dir / BATCH_LEADERBOARD_FILENAME

    # 2. 대표 모델 메타데이터, 전체 학습 모델 메타데이터/리더보드 및 적격 모델 목록 추출
    if not single_metadata_path.exists():
        raise FileNotFoundError(f"단일 모델 메타데이터 파일이 누락되었습니다: {single_metadata_path}")

    with open(single_metadata_path, "r", encoding="utf-8") as file_buffer:
        base_metadata: Dict[str, Any] = json.load(file_buffer)

    trained_models_metadata: Dict[str, Any] = {}
    if trained_metadata_path.exists():
        with open(trained_metadata_path, "r", encoding="utf-8") as file_buffer:
            trained_models_metadata = json.load(file_buffer)

    batch_leaderboard: Optional[pd.DataFrame] = None
    if leaderboard_path.exists():
        batch_leaderboard = pd.read_parquet(leaderboard_path)

    raw_qualified_names: Optional[Tuple[str, ...]] = _extract_qualified_model_names(
        trained_models_metadata=trained_models_metadata,
        champion_metadata=base_metadata,
    )
    qualified_model_names: Tuple[str, ...] = (
        raw_qualified_names if raw_qualified_names is not None else ()
    )

    # 3. 요청 모드(문자열 또는 리스트)에 따른 모델 바이너리 선택적 역직렬화
    available_files: Dict[str, Path] = _resolve_available_model_files(models_dir=models_dir)
    loaded_models: Dict[str, Any] = {}

    if isinstance(requested_model, str):
        normalized_req: str = _normalize_model_identifier(requested_model)
        if normalized_req == _normalize_model_identifier(MODEL_SELECT_ALL):
            for canonical_name, file_path in available_files.items():
                loaded_models[canonical_name] = joblib.load(file_path)
        elif normalized_req == _normalize_model_identifier(MODEL_SELECT_QUALIFIED):
            loaded_models = _load_qualified_models(
                qualified_model_names=raw_qualified_names,
                available_files=available_files,
            )
        elif normalized_req == _normalize_model_identifier(MODEL_SELECT_DEFAULT):
            default_path: Path = models_dir / DEFAULT_SINGLE_MODEL_FILENAME
            if not default_path.exists():
                raise FileNotFoundError(f"대표 단일 모델 바이너리가 누락되었습니다: {default_path}")
            default_model_name: str = str(base_metadata.get("model_name", DEFAULT_SINGLE_MODEL_STEM))
            loaded_models[default_model_name] = joblib.load(default_path)
        else:
            canonical_name, file_path = _match_model_path(
                target_name=requested_model,
                available_files=available_files,
                models_dir=models_dir,
            )
            loaded_models[canonical_name] = joblib.load(file_path)
    elif isinstance(requested_model, list):
        if not requested_model:
            raise ValueError("로드할 모델 리스트가 비어 있습니다.")
        for target_item in requested_model:
            canonical_name, file_path = _match_model_path(
                target_name=target_item,
                available_files=available_files,
                models_dir=models_dir,
            )
            loaded_models[canonical_name] = joblib.load(file_path)
    else:
        raise ValueError(f"지원하지 않는 model 인자 타입입니다: {type(requested_model)}")

    # 4. 주 모델(Primary Model) 지정 및 해당 모델의 하이퍼파라미터 메타데이터 동기화
    primary_model_name: str = next(iter(loaded_models.keys()))
    primary_model: Any = loaded_models[primary_model_name]

    active_metadata: Dict[str, Any] = dict(base_metadata)
    registered_models_info: Dict[str, Any] = trained_models_metadata.get("models", {})
    if primary_model_name in registered_models_info:
        active_metadata["model_name"] = primary_model_name
        active_metadata["hyperparameters"] = registered_models_info[primary_model_name].get(
            "hyperparameters", active_metadata.get("hyperparameters", {})
        )

    return (
        primary_model,
        active_metadata,
        loaded_models,
        trained_models_metadata,
        batch_leaderboard,
        qualified_model_names,
    )


def _load_strategy_layer(strategy_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """백테스팅 연동용 피처-타깃 행렬 및 모델 예측 계약 Parquet을 역직렬화합니다."""
    # 1. 전략 인계 파일 경로 정의 및 실재성 검증
    features_target_path: Path = strategy_dir / TEST_FEATURES_TARGET_FILENAME
    predictions_path: Path = strategy_dir / TEST_PREDICTIONS_FILENAME

    if not features_target_path.exists():
        raise FileNotFoundError(f"전략 인계 피처-타깃 파일 누락: {features_target_path}")
    if not predictions_path.exists():
        raise FileNotFoundError(f"전략 인계 예측 계약 파일 누락: {predictions_path}")

    # 2. Parquet 데이터프레임 로드 및 반환
    features_and_target: pd.DataFrame = pd.read_parquet(features_target_path)
    predictions: pd.DataFrame = pd.read_parquet(predictions_path)

    return features_and_target, predictions


def _load_xai_layer(
    xai_data_dir: Path,
    features_and_target: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """XAI 요약 JSON, 원시 SHAP 행렬, 피처 중요도표 및 정책·국면 감사표를 역직렬화합니다."""
    # 1. XAI 데이터 산출물 경로 설정
    summary_path: Path = xai_data_dir / XAI_SUMMARY_FILENAME
    shap_path: Path = xai_data_dir / SHAP_VALUES_FILENAME
    importance_path: Path = xai_data_dir / FEATURE_IMPORTANCE_FILENAME
    policy_path: Path = xai_data_dir / INFLECTION_POLICY_FILENAME
    regime_path: Path = xai_data_dir / REGIME_COHORT_AUDIT_FILENAME

    # 2. XAI 요약 JSON 및 필수 원시 SHAP 행렬 로드
    xai_summary: Dict[str, Any] = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as file_buffer:
            xai_summary = json.load(file_buffer)

    if not shap_path.exists():
        raise FileNotFoundError(f"원시 SHAP Parquet 파일이 누락되었습니다: {shap_path}")
    shap_values: pd.DataFrame = pd.read_parquet(shap_path)

    # 3. 피처 중요도 리포트 로드 및 결손 시 원시 SHAP 행렬 기반 자가 복원
    importance_report: pd.DataFrame = pd.DataFrame()
    if importance_path.exists():
        try:
            importance_report = pd.read_parquet(importance_path)
        except Exception:
            importance_report = pd.DataFrame()

    if importance_report.empty and not shap_values.empty:
        importance_report = _compute_importance_from_shap(
            shap_values=shap_values,
            features_dataframe=features_and_target,
        )

    # 4. 선택적 리스크 변곡점 정책표 및 시장 국면 감사표 로드
    inflection_policy: Optional[pd.DataFrame] = None
    if policy_path.exists():
        try:
            inflection_policy = pd.read_parquet(policy_path)
        except Exception:
            inflection_policy = None

    regime_cohort: Optional[pd.DataFrame] = None
    if regime_path.exists():
        try:
            regime_cohort = pd.read_parquet(regime_path)
        except Exception:
            regime_cohort = None

    return xai_summary, shap_values, importance_report, inflection_policy, regime_cohort


def _compute_importance_from_shap(
    shap_values: pd.DataFrame,
    features_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """원시 SHAP 행렬과 피처 행렬로부터 Mean |SHAP|, Std, 상관계수 감사표를 동적 연산합니다."""
    # 1. 피처별 절대 평균 SHAP 기여도 및 표준편차 벡터 산출
    records: List[Dict[str, Any]] = []
    mean_abs_values: np.ndarray = np.abs(shap_values.values).mean(axis=0)
    std_values: np.ndarray = np.std(shap_values.values, axis=0)
    total_importance: float = float(np.sum(mean_abs_values)) if np.sum(mean_abs_values) > 0 else 1.0

    # 2. 피처별 기여율 및 원시 피처값-SHAP 간 신호 방향성 상관계수 산출
    for idx, feature_name in enumerate(shap_values.columns):
        col_shap: np.ndarray = shap_values[feature_name].values
        corr_val: float = 0.0

        if feature_name in features_dataframe.columns:
            col_feat: np.ndarray = features_dataframe[feature_name].values
            valid_mask: np.ndarray = np.isfinite(col_feat) & np.isfinite(col_shap)
            if (
                np.sum(valid_mask) > 1
                and np.std(col_feat[valid_mask]) > 0
                and np.std(col_shap[valid_mask]) > 0
            ):
                corr_val = float(np.corrcoef(col_feat[valid_mask], col_shap[valid_mask])[0, 1])

        records.append({
            "Feature Name": feature_name,
            "Mean |SHAP|": float(mean_abs_values[idx]),
            "Contribution Ratio": float(mean_abs_values[idx] / total_importance * 100.0),
            "SHAP Std": float(std_values[idx]),
            "Signal Corr": corr_val,
        })

    # 3. 기여도 내림차순 정렬 및 순위(Rank) 부여
    report_dataframe: pd.DataFrame = (
        pd.DataFrame(records).sort_values(by="Mean |SHAP|", ascending=False).reset_index(drop=True)
    )
    report_dataframe["Rank"] = report_dataframe.index + 1
    return report_dataframe


def _collect_artifact_paths(base_path: Path = Path(DEFAULT_ARTIFACT_ROOT)) -> Dict[str, Path]:
    """영속화 계층의 모든 산출물 파일 경로 매핑을 생성합니다."""
    # 모델, 평가, XAI, 전략 인계 계층의 주요 산출물 경로 딕셔너리 구성
    models_dir: Path = base_path / MODELS_DIR_NAME
    metadata_dir: Path = models_dir / MODEL_METADATA_DIR_NAME

    return {
        "model_binary": models_dir / DEFAULT_SINGLE_MODEL_FILENAME,
        "model_metadata": metadata_dir / SINGLE_MODEL_METADATA_FILENAME,
        "trained_models_metadata": metadata_dir / TRAINED_MODELS_METADATA_FILENAME,
        "batch_leaderboard": metadata_dir / BATCH_LEADERBOARD_FILENAME,
        "eval_dumbbell": base_path / EVALUATION_DIR_NAME / "cv_vs_test_dumbbell.png",
        "eval_underwater": base_path / EVALUATION_DIR_NAME / "test_underwater_drawdown.png",
        "xai_global_summary": base_path / XAI_DIR_NAME / XAI_FIGURES_DIR_NAME / "shap_global_summary.png",
        "xai_interaction": base_path / XAI_DIR_NAME / XAI_FIGURES_DIR_NAME / "shap_dependence_interaction.png",
        "xai_waterfall": base_path / XAI_DIR_NAME / XAI_FIGURES_DIR_NAME / "shap_regime_waterfall.png",
        "xai_rolling": base_path / XAI_DIR_NAME / XAI_FIGURES_DIR_NAME / "shap_dynamic_rolling_kospi.png",
        "xai_risk_policy": base_path / XAI_DIR_NAME / XAI_FIGURES_DIR_NAME / "shap_risk_policy_boundary.png",
        "xai_shap_values": base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME / SHAP_VALUES_FILENAME,
        "xai_importance": base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME / FEATURE_IMPORTANCE_FILENAME,
        "xai_inflection_policy": base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME / INFLECTION_POLICY_FILENAME,
        "xai_regime_cohort": base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME / REGIME_COHORT_AUDIT_FILENAME,
        "xai_summary": base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME / XAI_SUMMARY_FILENAME,
        "strategy_features": base_path / STRATEGY_HANDOFF_DIR_NAME / TEST_FEATURES_TARGET_FILENAME,
        "strategy_predictions": base_path / STRATEGY_HANDOFF_DIR_NAME / TEST_PREDICTIONS_FILENAME,
    }