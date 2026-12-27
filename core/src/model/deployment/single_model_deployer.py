import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [디렉터리 계층 구조 설정]
MODELS_DIR_NAME: str = "models"  # 챔피언 및 후보 단일 모델 바이너리 적재 경로
MODEL_METADATA_DIR_NAME: str = "metadata"  # 모델 메타데이터 및 리더보드 적재 하위 경로
EVALUATION_DIR_NAME: str = "evaluation"  # 모델 검증 시각화 아티팩트 적재 경로
XAI_DIR_NAME: str = "xai"  # XAI 감사 계층 최상위 디렉터리
XAI_FIGURES_DIR_NAME: str = "figures"  # XAI 시각화 플롯 적재 경로
XAI_DATA_DIR_NAME: str = "data"  # XAI 수리통계 데이터 아티팩트 적재 경로
STRATEGY_HANDOFF_DIR_NAME: str = "strategy_handoff"  # 백테스팅 전략 인계 계약 디렉터리

# [모델 및 리포트 공통 식별자 설정]
MODEL_BINARY_EXTENSION: str = ".pkl"  # 모델 직렬화 표준 확장자
DEFAULT_CHAMPION_MODEL_NAME: str = "champion_regressor"  # 챔피언 모델명 결손 시 기본 식별자
FEATURE_NAME_COL: str = "Feature Name"  # 중요도 감사표 피처명 표준 컬럼명
MEAN_ABS_SHAP_COL: str = "Mean |SHAP|"  # 중요도 감사표 평균 절대 SHAP 표준 컬럼명
SIGNAL_CORR_COL: str = "Signal Corr"  # 중요도 감사표 신호 상관계수 표준 컬럼명
FINAL_VERDICT_COL: str = "final_verdict"  # 게이트 감사 리포트 최종 적격 판정 컬럼명
VERDICT_QUALIFIED: str = "QUALIFIED"  # 5대 도메인 게이트 전수 통과 적격 판정 식별자
VERDICT_DISQUALIFIED: str = "DISQUALIFIED"  # 5대 도메인 게이트 미통과 탈락 판정 식별자

# ==============================================================================
# Public API Functions
# ==============================================================================


def deploy_single_model(
    champion_result: Any,
    shap_result: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    batch_optimization_result: Optional[Any] = None,
    evaluation_figures: Optional[Dict[str, plt.Figure]] = None,
    xai_figures: Optional[Dict[str, plt.Figure]] = None,
    artifact_root: Union[str, Path] = "artifacts",
) -> Dict[str, Path]:
    """챔피언 모델, 전체 최적 후보 모델군, 평가 지표, XAI 산출물 및 전략 인계 데이터를 일괄 영속화합니다.

    Args:
        champion_result (Any): 챔피언 모델 선별 결과 DTO.
        shap_result (Any): SHAP 설명 가능성 결과 DTO.
        X_test (pd.DataFrame): DatetimeIndex가 보존된 Holdout Test 피처 행렬.
        y_test (pd.Series): Holdout Test 정답 레이블 시계열.
        batch_optimization_result (Optional[Any]): 전체 단일 모델 HPO 일괄 최적화 결과 DTO. Defaults to None.
        evaluation_figures (Optional[Dict[str, plt.Figure]]): 평가 플롯 딕셔너리. Defaults to None.
        xai_figures (Optional[Dict[str, plt.Figure]]): XAI 플롯 딕셔너리. Defaults to None.
        artifact_root (Union[str, Path]): 최상위 저장 경로. Defaults to "artifacts".

    Returns:
        Dict[str, Path]: 생성된 아티팩트 계층별 물리 경로 매핑.

    Raises:
        ValueError: 입력 피처와 타깃의 행 크기가 불일치하거나 DatetimeIndex가 결손된 경우 발생.
    """
    # 1. 배포 입력 데이터의 정합성 및 시계열 인덱스 검증
    _validate_deployment_inputs(X_test=X_test, y_test=y_test)

    # 2. 아티팩트 저장용 하위 디렉터리 트리 일괄 생성
    target_directories: Dict[str, Path] = _prepare_artifact_directories(
        base_path=Path(artifact_root)
    )
    feature_names: List[str] = X_test.columns.tolist()

    # 3. 챔피언 모델 바이너리 및 메타데이터 영속화
    _persist_model_layer(
        champion_result=champion_result,
        feature_names=feature_names,
        models_directory=target_directories[MODELS_DIR_NAME],
        metadata_directory=target_directories[MODEL_METADATA_DIR_NAME],
    )

    # 4. 후보 단일 모델군 일괄 최적화 결과 및 리더보드 영속화
    if batch_optimization_result is not None:
        _persist_batch_models_layer(
            batch_optimization_result=batch_optimization_result,
            feature_names=feature_names,
            models_directory=target_directories[MODELS_DIR_NAME],
            metadata_directory=target_directories[MODEL_METADATA_DIR_NAME],
            champion_result=champion_result,
        )

    # 5. 모델 평가 시각화 플롯 영속화
    if evaluation_figures:
        _persist_figures(
            figures=evaluation_figures,
            destination_directory=target_directories[EVALUATION_DIR_NAME],
            filename_mapping={
                "dumbbell": "cv_vs_test_dumbbell.png",
                "underwater": "test_underwater_drawdown.png",
            },
        )

    # 6. XAI 시각화 플롯 및 수치 감사 데이터 영속화
    _persist_xai_layer(
        shap_result=shap_result,
        evaluation_features=X_test,
        xai_figures=xai_figures,
        figures_directory=target_directories[XAI_FIGURES_DIR_NAME],
        data_directory=target_directories[XAI_DATA_DIR_NAME],
    )

    # 7. 백테스팅 전략 인계용 피처-타깃 및 예측 계약 데이터 영속화
    _persist_strategy_handoff_layer(
        model=champion_result.champion_model,
        X_test=X_test,
        y_test=y_test,
        destination_directory=target_directories[STRATEGY_HANDOFF_DIR_NAME],
    )

    return target_directories


# ==============================================================================
# Internal Helper Functions
# ==============================================================================


def _convert_to_serializable(value: Any) -> Any:
    """JSON 직렬화가 불가능한 객체를 표준 파이썬 기본형 타입으로 변환합니다."""
    # 넘파이 수치형, 배열, 시계열 타임스탬프 및 경로 객체를 기본형으로 치환
    if isinstance(value, (np.integer, np.int64, np.int32)):
        return int(value)
    if isinstance(value, (np.floating, np.float64, np.float32)):
        return float(value)
    if isinstance(value, (np.ndarray, pd.Series)):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, pd.DatetimeIndex, Path)):
        return str(value)
    return str(value)


def _save_joblib(object_to_serialize: Any, destination_path: Path) -> None:
    """joblib 모듈을 사용하여 모델 객체를 바이너리 파일로 디스크에 영속화합니다."""
    # 직렬화 엔진을 통한 바이너리 덤프 수행
    joblib.dump(object_to_serialize, destination_path)


def _save_json(payload: Dict[str, Any], destination_path: Path) -> None:
    """딕셔너리 구조체를 JSON 파일로 직렬화하여 저장합니다."""
    # UTF-8 인코딩 및 커스텀 타입 변환기를 적용하여 JSON 기록
    with open(destination_path, "w", encoding="utf-8") as file_buffer:
        json.dump(
            payload,
            file_buffer,
            ensure_ascii=False,
            indent=4,
            default=_convert_to_serializable,
        )


def _save_parquet(dataframe: pd.DataFrame, destination_path: Path) -> None:
    """데이터프레임을 인덱스를 보존한 상태로 Parquet 포맷으로 영속화합니다."""
    # pyarrow 엔진 기반으로 시계열 인덱스를 포함하여 저장
    dataframe.to_parquet(destination_path, engine="pyarrow", index=True)


def _persist_figures(
    figures: Dict[str, plt.Figure],
    destination_directory: Path,
    filename_mapping: Dict[str, str],
) -> None:
    """플롯 딕셔너리를 순회하며 매핑된 표준 파일명의 고해상도 이미지로 저장합니다."""
    # 유효한 Figure 객체만 선별하여 지정된 경로에 렌더링
    for key, figure_obj in figures.items():
        if figure_obj is not None:
            filename: str = filename_mapping.get(key, f"{key}.png")
            figure_obj.savefig(
                destination_directory / filename,
                dpi=300,
                bbox_inches="tight",
            )


def _validate_deployment_inputs(X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """입력 피처와 타깃 데이터의 길이 정합성 및 DatetimeIndex 유효성을 검증합니다."""
    # 1. 피처 행렬과 타깃 시계열의 표본 크기 일치 여부 확인
    if len(X_test) != len(y_test):
        raise ValueError(
            f"X_test 행 수({len(X_test)})와 y_test 행 수({len(y_test)})가 일치하지 않습니다."
        )

    # 2. 빈 데이터셋 유입 여부 확인
    if X_test.empty or y_test.empty:
        raise ValueError("배포 대상인 X_test 또는 y_test가 비어 있습니다.")

    # 3. 시계열 추적을 위한 DatetimeIndex 강제 검증
    if not isinstance(X_test.index, pd.DatetimeIndex):
        raise ValueError("X_test의 인덱스가 DatetimeIndex 형식이 아닙니다.")


def _prepare_artifact_directories(base_path: Path) -> Dict[str, Path]:
    """아티팩트 계층별 물리적 디렉터리 경로를 생성하고 매핑을 반환합니다."""
    # 1. 아티팩트 역할별 하위 디렉터리 경로 매핑 구성
    directory_mapping: Dict[str, Path] = {
        MODELS_DIR_NAME: base_path / MODELS_DIR_NAME,
        MODEL_METADATA_DIR_NAME: base_path / MODELS_DIR_NAME / MODEL_METADATA_DIR_NAME,
        EVALUATION_DIR_NAME: base_path / EVALUATION_DIR_NAME,
        XAI_FIGURES_DIR_NAME: base_path / XAI_DIR_NAME / XAI_FIGURES_DIR_NAME,
        XAI_DATA_DIR_NAME: base_path / XAI_DIR_NAME / XAI_DATA_DIR_NAME,
        STRATEGY_HANDOFF_DIR_NAME: base_path / STRATEGY_HANDOFF_DIR_NAME,
    }

    # 2. 물리적 디렉터리 일괄 생성
    for target_path in directory_mapping.values():
        target_path.mkdir(parents=True, exist_ok=True)

    return directory_mapping


def _extract_model_hyperparameters(model_instance: Any) -> Dict[str, Any]:
    """모델 인스턴스로부터 하이퍼파라미터 딕셔너리를 추출합니다."""
    # get_params 인터페이스 지원 여부를 확인하여 파라미터 반환
    if hasattr(model_instance, "get_params"):
        return model_instance.get_params()
    return {}


def _prepare_shap_dataframe(
    raw_shap_values: Any,
    index: pd.Index,
    columns: List[str],
) -> pd.DataFrame:
    """원시 SHAP 다차원 배열을 DatetimeIndex 기반 2차원 데이터프레임으로 변환합니다."""
    # 1. 이미 데이터프레임인 경우 인덱스만 동기화하여 반환
    if isinstance(raw_shap_values, pd.DataFrame):
        shap_dataframe: pd.DataFrame = raw_shap_values.copy()
        shap_dataframe.index = index
        return shap_dataframe

    # 2. 3차원 배열인 경우 첫 번째 타깃 축을 기준으로 2차원 축소 후 데이터프레임 생성
    extracted_array: np.ndarray = np.asarray(raw_shap_values)
    if extracted_array.ndim == 3:
        extracted_array = extracted_array[:, :, 0]

    return pd.DataFrame(data=extracted_array, index=index, columns=columns)


def _resolve_or_compute_importance_report(
    shap_result: Any,
    shap_dataframe: pd.DataFrame,
    evaluation_features: pd.DataFrame,
) -> pd.DataFrame:
    """shap_result 객체에서 중요도 감사표를 추출하거나 원시 SHAP 행렬로부터 표준 감사표를 도출합니다."""
    # 1. 기 산출된 중요도 보고서가 필수 표준 컬럼을 모두 갖춘 경우 즉시 반환
    for attr_candidate in [
        "feature_importance_report",
        "importance_report",
        "global_importance_report",
    ]:
        if hasattr(shap_result, attr_candidate):
            candidate_obj = getattr(shap_result, attr_candidate)
            if (
                isinstance(candidate_obj, pd.DataFrame)
                and not candidate_obj.empty
                and FEATURE_NAME_COL in candidate_obj.columns
                and SIGNAL_CORR_COL in candidate_obj.columns
            ):
                return candidate_obj

    # 2. 원시 SHAP 행렬 기반 피처별 중심/산포 통계량 계산
    mean_abs_shap: np.ndarray = np.abs(shap_dataframe.values).mean(axis=0)
    std_shap: np.ndarray = np.std(shap_dataframe.values, axis=0)
    total_importance: float = (
        float(np.sum(mean_abs_shap)) if np.sum(mean_abs_shap) > 0 else 1.0
    )

    # 3. 피처 값과 SHAP 값 간의 신호 상관계수를 산출하여 감사 레코드 조립
    records: List[Dict[str, Any]] = []
    for idx, feature_col in enumerate(shap_dataframe.columns):
        col_shap: np.ndarray = shap_dataframe[feature_col].values
        col_feature: np.ndarray = evaluation_features[feature_col].values

        valid_mask: np.ndarray = np.isfinite(col_feature) & np.isfinite(col_shap)
        corr_val: float = 0.0
        if (
            np.sum(valid_mask) > 1
            and np.std(col_feature[valid_mask]) > 0
            and np.std(col_shap[valid_mask]) > 0
        ):
            corr_val = float(
                np.corrcoef(col_feature[valid_mask], col_shap[valid_mask])[0, 1]
            )

        records.append(
            {
                FEATURE_NAME_COL: feature_col,
                MEAN_ABS_SHAP_COL: float(mean_abs_shap[idx]),
                "Contribution Ratio": float(
                    mean_abs_shap[idx] / total_importance * 100.0
                ),
                "SHAP Std": float(std_shap[idx]),
                SIGNAL_CORR_COL: corr_val,
            }
        )

    # 4. 중요도 내림차순 정렬 및 순위(Rank) 부여
    report_dataframe: pd.DataFrame = (
        pd.DataFrame(records)
        .sort_values(by=MEAN_ABS_SHAP_COL, ascending=False)
        .reset_index(drop=True)
    )
    report_dataframe["Rank"] = report_dataframe.index + 1
    return report_dataframe


def _extract_qualification_status(
    champion_result: Any,
    candidate_names: Sequence[str],
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """챔피언 선별 결과의 감사 리포트 또는 적격 모델 목록에서 적격·탈락 모델군과 판정 맵을 추출합니다."""
    # 1. 후보 모델 목록의 순서를 보존하며 중복 제거
    ordered_candidates: List[str] = list(
        dict.fromkeys(str(name) for name in candidate_names)
    )

    # 2. audit_report의 final_verdict 컬럼이 유효한 경우 최우선으로 판정 추출
    audit_report: Any = getattr(champion_result, "audit_report", None)
    if (
        isinstance(audit_report, pd.DataFrame)
        and not audit_report.empty
        and FINAL_VERDICT_COL in audit_report.columns
    ):
        if "model_name" in audit_report.columns:
            raw_pairs = zip(
                audit_report["model_name"],
                audit_report[FINAL_VERDICT_COL],
            )
        else:
            raw_pairs = audit_report[FINAL_VERDICT_COL].items()

        audit_verdicts: Dict[str, str] = {
            str(name): (
                VERDICT_DISQUALIFIED
                if pd.isna(verdict)
                else str(verdict).strip().upper()
            )
            for name, verdict in raw_pairs
        }
        target_names: List[str] = (
            ordered_candidates if ordered_candidates else list(audit_verdicts.keys())
        )
        verdict_map: Dict[str, str] = {
            name: audit_verdicts.get(name, VERDICT_DISQUALIFIED)
            for name in target_names
        }
        qualified_models: List[str] = [
            name for name in target_names if verdict_map[name] == VERDICT_QUALIFIED
        ]
        disqualified_models: List[str] = [
            name for name in target_names if verdict_map[name] != VERDICT_QUALIFIED
        ]
        return qualified_models, disqualified_models, verdict_map

    # 3. audit_report 부재 시 champion_result.qualified_model_names 속성으로 폴백 추출
    raw_qualified: Any = getattr(champion_result, "qualified_model_names", None)
    if isinstance(raw_qualified, (tuple, list, set, frozenset)):
        qualified_from_attr: List[str] = list(
            dict.fromkeys(str(name) for name in raw_qualified)
        )
        qualified_set = set(qualified_from_attr)
        target_names = (
            ordered_candidates if ordered_candidates else qualified_from_attr
        )
        verdict_map = {
            name: (
                VERDICT_QUALIFIED if name in qualified_set else VERDICT_DISQUALIFIED
            )
            for name in target_names
        }
        qualified_models = [name for name in target_names if name in qualified_set]
        disqualified_models = [
            name for name in target_names if name not in qualified_set
        ]
        return qualified_models, disqualified_models, verdict_map

    # 4. 두 정보 모두 부재한 레거시·모의 객체에 대해서는 전체 후보를 적격으로 안전 폴백
    fallback_verdict_map: Dict[str, str] = {
        name: VERDICT_QUALIFIED for name in ordered_candidates
    }
    return list(ordered_candidates), [], fallback_verdict_map


def _extract_champion_metadata(
    champion_result: Any, feature_names: List[str]
) -> Dict[str, Any]:
    """챔피언 선별 결과로부터 피처 목록, 하이퍼파라미터 및 게이트 리포트를 추출합니다."""
    # 1. 챔피언 모델 식별명 및 적격성 감사 대상 후보 목록 도출
    champion_model_name: str = str(
        getattr(champion_result, "champion_model_name", DEFAULT_CHAMPION_MODEL_NAME)
    )
    evaluation_results: Any = getattr(champion_result, "evaluation_results", None)
    if isinstance(evaluation_results, dict) and evaluation_results:
        candidate_names: List[str] = list(evaluation_results.keys())
    else:
        audit_report_obj: Any = getattr(champion_result, "audit_report", None)
        raw_qualified_attr: Any = getattr(
            champion_result, "qualified_model_names", None
        )
        if (
            isinstance(audit_report_obj, pd.DataFrame)
            and not audit_report_obj.empty
            and FINAL_VERDICT_COL in audit_report_obj.columns
        ):
            candidate_names = []
        elif isinstance(raw_qualified_attr, (tuple, list, set, frozenset)):
            candidate_names = list(
                dict.fromkeys(
                    [*(str(name) for name in raw_qualified_attr), champion_model_name]
                )
            )
        else:
            candidate_names = [champion_model_name]

    qualified_models, disqualified_models, _ = _extract_qualification_status(
        champion_result=champion_result,
        candidate_names=candidate_names,
    )

    # 2. 기본 모델 식별 정보, 폴백 여부, 적격 풀 요약 및 하이퍼파라미터 구성
    metadata: Dict[str, Any] = {
        "model_name": champion_model_name,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "is_fallback": bool(getattr(champion_result, "is_fallback", False)),
        "qualified_models": qualified_models,
        "disqualified_models": disqualified_models,
        "qualified_count": len(qualified_models),
        "hyperparameters": _extract_model_hyperparameters(
            champion_result.champion_model
        ),
    }

    # 3. 요약 리포트 및 감사 리포트 데이터프레임이 존재할 경우 레코드 리스트로 병합
    for report_attr in ["champion_summary_report", "audit_report"]:
        report_obj: Any = getattr(champion_result, report_attr, None)
        if isinstance(report_obj, pd.DataFrame):
            metadata[report_attr] = report_obj.to_dict(orient="records")

    return metadata


def _extract_xai_summary(shap_result: Any, sample_count: int) -> Dict[str, Any]:
    """shap_result 객체로부터 기댓값, 표본 크기 및 가산성 공리 오차를 추출합니다."""
    # 1. 모델 기댓값(Base Value) 스칼라 변환
    base_value_raw: Any = getattr(shap_result, "base_value", 0.0)
    base_value: float = float(np.mean(base_value_raw))

    # 2. 가산성 공리 감사 객체 또는 후보 리포트로부터 최대 절대 오차 추출
    max_additivity_error: Optional[float] = None
    if getattr(shap_result, "additivity_audit", None) is not None:
        max_additivity_error = float(
            shap_result.additivity_audit.maximum_absolute_error
        )
    else:
        for audit_candidate in [
            "audit_summary_report",
            "axiom_report",
            "additivity_report",
        ]:
            audit_obj: Any = getattr(shap_result, audit_candidate, None)
            if isinstance(audit_obj, pd.DataFrame) and not audit_obj.empty:
                for col in [
                    "max_residual",
                    "max_error",
                    "absolute_error_max",
                    "max_additivity_error",
                ]:
                    if col in audit_obj.columns:
                        max_additivity_error = float(audit_obj[col].iloc[0])
                        break
                if max_additivity_error is not None:
                    break

    # 3. 배경 표본 크기 확인 및 최종 요약 페이로드 조립
    bg_samples: int = int(
        getattr(
            shap_result,
            "background_samples_count",
            getattr(shap_result, "background_sample_size", 0),
        )
    )

    return {
        "model_name": str(
            getattr(shap_result, "model_name", DEFAULT_CHAMPION_MODEL_NAME)
        ),
        "base_value_expected_f_x": base_value,
        "evaluation_sample_size": sample_count,
        "background_sample_size": bg_samples,
        "max_additivity_axiom_error": max_additivity_error,
    }


def _build_predictions_contract(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """챔피언 모델 추론값, 정답 타깃 및 잔차를 결합하여 백테스팅 인계 데이터프레임을 생성합니다."""
    # Holdout 피처 추론 수행 및 실제 타깃과의 잔차 계산
    predictions: np.ndarray = model.predict(X_test)
    y_true_values: np.ndarray = y_test.values

    return pd.DataFrame(
        data={
            "target_true": y_true_values,
            "prediction": predictions,
            "residual": y_true_values - predictions,
        },
        index=X_test.index,
    )


def _persist_model_layer(
    champion_result: Any,
    feature_names: List[str],
    models_directory: Path,
    metadata_directory: Path,
) -> None:
    """챔피언 모델 바이너리는 models 폴더에, 메타데이터 JSON은 metadata 폴더에 영속화합니다."""
    # 1. 챔피언 단일 모델 바이너리 저장
    model_path: Path = models_directory / f"champion_single_model{MODEL_BINARY_EXTENSION}"
    _save_joblib(
        object_to_serialize=champion_result.champion_model,
        destination_path=model_path,
    )

    # 2. 챔피언 메타데이터 추출 및 JSON 저장
    metadata_payload: Dict[str, Any] = _extract_champion_metadata(
        champion_result=champion_result,
        feature_names=feature_names,
    )
    _save_json(
        payload=metadata_payload,
        destination_path=metadata_directory / "champion_metadata.json",
    )


def _extract_batch_models_metadata(
    best_models: Dict[str, Any],
    feature_names: List[str],
    total_elapsed_seconds: Optional[float] = None,
    champion_result: Optional[Any] = None,
) -> Dict[str, Any]:
    """일괄 학습된 전체 최적 모델의 파일명, 클래스 타입, 적격 판정 및 하이퍼파라미터 명세를 추출합니다."""
    # 1. 챔피언 선별 결과로부터 후보별 적격·탈락 목록 및 최종 판정 맵 추출
    model_names: List[str] = list(best_models.keys())
    qualified_models, disqualified_models, verdict_map = _extract_qualification_status(
        champion_result=champion_result,
        candidate_names=model_names,
    )

    # 2. 개별 후보 모델별 클래스명, 파일명, 최종 판정, 하이퍼파라미터 레지스트리 구성
    models_registry_metadata: Dict[str, Dict[str, Any]] = {}
    for model_name, model_instance in best_models.items():
        models_registry_metadata[model_name] = {
            "model_name": model_name,
            "model_class": type(model_instance).__name__,
            "artifact_filename": f"{model_name}{MODEL_BINARY_EXTENSION}",
            FINAL_VERDICT_COL: verdict_map.get(model_name, VERDICT_DISQUALIFIED),
            "hyperparameters": _extract_model_hyperparameters(model_instance),
        }

    # 3. 전체 학습 모델 종합 메타데이터 반환
    return {
        "model_count": len(best_models),
        "model_names": model_names,
        "qualified_models": qualified_models,
        "disqualified_models": disqualified_models,
        "qualified_count": len(qualified_models),
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "total_elapsed_seconds": total_elapsed_seconds,
        "models": models_registry_metadata,
    }


def _persist_batch_models_layer(
    batch_optimization_result: Any,
    feature_names: List[str],
    models_directory: Path,
    metadata_directory: Path,
    champion_result: Optional[Any] = None,
) -> None:
    """후보 최적 모델 바이너리는 models 폴더에, 메타데이터와 리더보드는 metadata 폴더에 영속화합니다."""
    # 1. 후보 최적 모델 인스턴스별 바이너리 일괄 저장
    best_models: Dict[str, Any] = getattr(batch_optimization_result, "best_models", {})
    for model_name, model_instance in best_models.items():
        model_destination_path: Path = (
            models_directory / f"{model_name}{MODEL_BINARY_EXTENSION}"
        )
        _save_joblib(
            object_to_serialize=model_instance,
            destination_path=model_destination_path,
        )

    # 2. 전체 후보 모델 종합 메타데이터 JSON 저장
    if best_models:
        total_elapsed_seconds: Optional[float] = getattr(
            batch_optimization_result, "total_elapsed_seconds", None
        )
        batch_metadata_payload: Dict[str, Any] = _extract_batch_models_metadata(
            best_models=best_models,
            feature_names=feature_names,
            total_elapsed_seconds=total_elapsed_seconds,
            champion_result=champion_result,
        )
        _save_json(
            payload=batch_metadata_payload,
            destination_path=metadata_directory / "trained_models_metadata.json",
        )

    # 3. HPO 마스터 비교 리더보드 Parquet 저장
    leaderboard_dataframe: Optional[pd.DataFrame] = getattr(
        batch_optimization_result, "leaderboard", None
    )
    if isinstance(leaderboard_dataframe, pd.DataFrame) and not leaderboard_dataframe.empty:
        _save_parquet(
            dataframe=leaderboard_dataframe,
            destination_path=metadata_directory / "batch_leaderboard.parquet",
        )


def _persist_xai_layer(
    shap_result: Any,
    evaluation_features: pd.DataFrame,
    xai_figures: Optional[Dict[str, plt.Figure]],
    figures_directory: Path,
    data_directory: Path,
) -> None:
    """XAI 시각화 이미지 및 원시 SHAP 행렬, 감사 보고서 아티팩트를 일괄 영속화합니다."""
    # 1. 5대 핵심 XAI 시각화 플롯 이미지 저장
    if xai_figures:
        _persist_figures(
            figures=xai_figures,
            destination_directory=figures_directory,
            filename_mapping={
                "global_summary": "shap_global_summary.png",
                "interaction": "shap_dependence_interaction.png",
                "waterfall": "shap_regime_waterfall.png",
                "rolling": "shap_dynamic_rolling_kospi.png",
                "inflection": "shap_risk_policy_boundary.png",
            },
        )

    # 2. 원시 SHAP 행렬 데이터프레임 변환 및 Parquet 저장
    shap_dataframe: pd.DataFrame = _prepare_shap_dataframe(
        raw_shap_values=shap_result.shap_values,
        index=evaluation_features.index,
        columns=evaluation_features.columns.tolist(),
    )
    _save_parquet(
        dataframe=shap_dataframe,
        destination_path=data_directory / "shap_values_test.parquet",
    )

    # 3. 피처 중요도 및 신호 감사표 도출 후 Parquet 저장
    importance_dataframe: pd.DataFrame = _resolve_or_compute_importance_report(
        shap_result=shap_result,
        shap_dataframe=shap_dataframe,
        evaluation_features=evaluation_features,
    )
    _save_parquet(
        dataframe=importance_dataframe,
        destination_path=data_directory / "feature_importance_report.parquet",
    )

    # 4. 리스크 변곡점 컷오프 정책 감사표 Parquet 저장
    if getattr(shap_result, "inflection_policy_result", None) is not None:
        policy_df: Any = shap_result.inflection_policy_result.policy_summary_dataframe
        if isinstance(policy_df, pd.DataFrame) and not policy_df.empty:
            _save_parquet(
                dataframe=policy_df,
                destination_path=data_directory / "inflection_policy_summary.parquet",
            )

    # 5. 시장 국면 정량 코호트 감사표 Parquet 저장
    if getattr(shap_result, "regime_cohort_result", None) is not None:
        regime_df: Any = shap_result.regime_cohort_result.regime_audit_dataframe
        if isinstance(regime_df, pd.DataFrame) and not regime_df.empty:
            _save_parquet(
                dataframe=regime_df,
                destination_path=data_directory / "regime_cohort_audit.parquet",
            )

    # 6. XAI 공리 및 기댓값 요약 메타데이터 JSON 저장
    xai_summary_payload: Dict[str, Any] = _extract_xai_summary(
        shap_result=shap_result,
        sample_count=len(evaluation_features),
    )
    _save_json(
        payload=xai_summary_payload,
        destination_path=data_directory / "xai_summary.json",
    )


def _persist_strategy_handoff_layer(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    destination_directory: Path,
) -> None:
    """백테스팅 연동용 피처-타깃 정답 행렬과 모델 예측 계약 Parquet을 영속화합니다."""
    # 1. Holdout 피처 행렬과 타깃 시계열을 단일 데이터프레임으로 병합 및 저장
    features_and_target: pd.DataFrame = X_test.copy()
    target_name: str = (
        str(y_test.name) if y_test.name is not None else "target_return_20d"
    )
    features_and_target[target_name] = y_test.values
    _save_parquet(
        dataframe=features_and_target,
        destination_path=destination_directory / "test_features_and_target.parquet",
    )

    # 2. 챔피언 모델 추론값 및 잔차 계약 데이터프레임 생성 후 저장
    prediction_contract: pd.DataFrame = _build_predictions_contract(
        model=model,
        X_test=X_test,
        y_test=y_test,
    )
    _save_parquet(
        dataframe=prediction_contract,
        destination_path=destination_directory / "test_predictions.parquet",
    )