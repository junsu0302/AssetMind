"""AssetMind 모델링 실험(HPO·평가·XAI·배포)의 MLflow 추적 및 레지스트리 등록 모듈입니다."""

from __future__ import annotations

from collections.abc import Mapping
import datetime
from enum import Enum
import logging
import math
import numbers
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

# ==============================================================================
# Constants & Configuration
# ==============================================================================

# [모듈 로거 및 MLflow 국소 로깅 제어 대상]
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스
MLFLOW_SUPPRESSED_LOGGER_PREFIXES: Tuple[str, ...] = (
    "mlflow",
    "alembic",
)  # 전역 로깅 비활성화 대신 ERROR 수준으로 국소 제어할 로거 네임스페이스 접두사

# [MLflow 공통 태그·아티팩트 경로 및 메트릭 접두사]
TAG_ALGORITHM: str = "algorithm"  # MLflow Run 모델 알고리즘 식별 태그 키
ARTIFACT_REPORTS_DIR: str = "reports"  # 벤치마크 및 배포 명세 CSV 아티팩트 하위 경로
ARTIFACT_XAI_DIR: str = "xai"  # XAI 시각화 및 팩터 기여도 CSV 아티팩트 하위 경로
CV_METRIC_PREFIX: str = "cv_"  # 교차검증(CV) 지표 MLflow 메트릭명 표준 접두사


# ==============================================================================
# Public API Classes
# ==============================================================================


class MLflowTracker:
    """AssetMind 모델링 실험 및 아티팩트를 관리하는 MLflow 전용 추적기 클래스.

    Attributes:
        experiment_name (str): 바인딩된 MLflow Experiment 명칭.
        tracking_uri (str): MLflow Tracking 서버 URI.
        client (MlflowClient): 저수준 MLflow Registry 및 Experiment 제어 클라이언트.
        run_id_map (Dict[str, str]): 모델명별 최신 MLflow Run ID 매핑 레지스트리.
    """

    def __init__(self, experiment_name: str = "02_Single_Model_FineTuning") -> None:
        """추적기를 초기화하고 MLflow 로거 국소 제어 및 실험 네임스페이스 바인딩을 수행합니다.

        Args:
            experiment_name (str): 대상 MLflow Experiment 명칭.
                Defaults to "02_Single_Model_FineTuning".
        """
        # 1. 전역 로깅 레벨을 건드리지 않고 MLflow·Alembic 로거만 국소적으로 ERROR 수준 제어
        _configure_mlflow_logging()

        # 2. Tracking URI 설정 및 MLflow 클라이언트·실험 네임스페이스 바인딩
        self.experiment_name: str = experiment_name
        self.tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(self.tracking_uri)

        self.client: MlflowClient = MlflowClient()
        self._ensure_active_experiment()

        # 3. 모델명 -> 최신 run_id 매핑 레지스트리 초기화
        self.run_id_map: Dict[str, str] = {}

    def _ensure_active_experiment(self) -> None:
        """실험이 소프트 삭제 상태인 경우 자동 복구한 뒤 활성 실험으로 바인딩합니다."""
        # 1. 기존 실험이 소프트 삭제(deleted) 상태라면 복구 수행
        existing_experiment: Any = self.client.get_experiment_by_name(self.experiment_name)
        if (
            existing_experiment is not None
            and existing_experiment.lifecycle_stage == "deleted"
        ):
            self.client.restore_experiment(existing_experiment.experiment_id)

        # 2. 대상 실험 활성화 및 구조화 로거로 바인딩 완료 기록
        mlflow.set_experiment(self.experiment_name)
        active_exp: Any = mlflow.get_experiment_by_name(self.experiment_name)
        experiment_id: str = (
            str(active_exp.experiment_id) if active_exp is not None else "unknown"
        )
        logger.info(
            "[MLflow Tracker Active] Experiment: '%s' (ID: %s)",
            self.experiment_name,
            experiment_id,
        )

    def start_hpo_run(self, model_name: str) -> str:
        """단일 모델 HPO용 독립 Run을 생성하고 Run ID를 반환합니다.

        Args:
            model_name (str): 모델 알고리즘 명칭 (예: ``"ElasticNet"``, ``"XGBoost"``).

        Returns:
            str: 생성된 MLflow Run ID.
        """
        # 1. 모델명 기반 HPO Run 개시 및 내부 run_id 레지스트리 등록
        with mlflow.start_run(run_name=f"HPO_{model_name}") as run:
            run_id: str = run.info.run_id
            self.run_id_map[model_name] = run_id
            mlflow.set_tag(TAG_ALGORITHM, model_name)
            return run_id

    def log_hpo_result(
        self,
        model_name: str,
        result_dto: Any,
        fig: Optional[Any] = None,
    ) -> str:
        """단일 회귀 모델의 HPO 결과(최적 파라미터, CV 지표, 과적합 감사 지표, 수렴 시각화)를 영속화합니다.

        현행 ``SingleOptimizationResult`` 속성을 1순위로 추출하고 레거시 DTO 속성으로 안전 폴백하며,
        후속 파이프라인(평가, XAI, 배포) 연동을 위해 ``run_id_map``을 최신 Run ID로 갱신합니다.

        Args:
            model_name (str): 모델 알고리즘 명칭 (예: ``"ElasticNet"``, ``"XGBoost"``).
            result_dto (Any): 현행 ``SingleOptimizationResult`` 또는 레거시 HPO 결과 DTO.
            fig (Optional[Any]): HPO 수렴 궤적 시각화 Figure 객체. Defaults to None.

        Returns:
            str: 신규 생성된 MLflow Run ID.
        """
        # 1. 매 HPO 시도마다 고유 Run 생성으로 파라미터 덮어쓰기 충돌 차단 및 레지스트리 갱신
        current_time_str: str = datetime.datetime.now().strftime("%m%d_%H%M%S")
        run_name: str = f"HPO_{model_name}_{current_time_str}"

        with mlflow.start_run(run_name=run_name) as active_run:
            active_run_id: str = active_run.info.run_id
            self.run_id_map[model_name] = active_run_id

            # 2. 모델 계열, 파이프라인 단계 및 사후 선별 출처(selection_source) 태그 기록
            tags_to_log: Dict[str, Any] = {
                TAG_ALGORITHM: model_name,
                "model_family": model_name,
                "pipeline_stage": "Stage 2 - Single Model HPO",
            }
            selection_source: Any = getattr(result_dto, "selection_source", None)
            if isinstance(selection_source, str) and selection_source.strip():
                tags_to_log["selection_source"] = selection_source.strip()
            mlflow.set_tags(tags_to_log)

            # 3. 최적 하이퍼파라미터, 유효 Trial 수 및 탐색 소요 시간 일괄 로깅
            params_to_log: Dict[str, Any] = _extract_hpo_params(result_dto)
            raw_trials: Any = getattr(result_dto, "trials_executed", None)
            if isinstance(raw_trials, numbers.Integral) and not isinstance(
                raw_trials, bool
            ):
                params_to_log["trials_executed"] = int(raw_trials)

            search_duration: Optional[float] = _extract_search_duration(result_dto)
            if search_duration is not None:
                params_to_log["search_time_seconds"] = round(search_duration, 2)

            if params_to_log:
                mlflow.log_params(params_to_log)

            # 4. 교차검증(CV) 지표, 최적 복합 점수 및 과적합 감사 지표(DSR·PBO) 일괄 로깅
            metrics_to_log: Dict[str, float] = _extract_cv_metrics(result_dto)

            best_score: Optional[float] = _extract_best_score(result_dto)
            if best_score is not None:
                metrics_to_log["hpo_best_score"] = best_score

            dsr_value: Optional[float] = _to_finite_float(
                getattr(result_dto, "dsr", None)
            )
            if dsr_value is not None:
                metrics_to_log["hpo_dsr"] = dsr_value

            pbo_value: Optional[float] = _to_finite_float(
                getattr(result_dto, "pbo", None)
            )
            if pbo_value is not None:
                metrics_to_log["hpo_pbo"] = pbo_value

            if metrics_to_log:
                mlflow.log_metrics(metrics_to_log)

            # 5. 수렴 궤적 시각화 아티팩트 영속화
            if fig is not None:
                mlflow.log_figure(
                    fig,
                    artifact_file=f"figures/{model_name}_hpo_convergence.png",
                )

            return active_run_id

    def log_test_evaluation(
        self,
        model_name: str,
        test_metrics: Dict[str, float],
        latency_ms: float,
        cv_mda_delta: float,
        cv_rmse_delta: float,
    ) -> None:
        """Holdout Test 세트 평가 지표와 튜닝 개선폭(Delta)을 해당 모델 Run에 로깅합니다.

        Args:
            model_name (str): 대상 모델 식별 명칭.
            test_metrics (Dict[str, float]): Holdout 평가 지표 딕셔너리(``MDA``, ``RMSE``, ``MAE``).
            latency_ms (float): 추론 지연 시간(ms).
            cv_mda_delta (float): 튜닝 전후 CV MDA 변화량.
            cv_rmse_delta (float): 튜닝 전후 CV RMSE 변화량.
        """
        # 1. 등록된 모델 Run ID 조회 및 존재 시 Holdout 성능 지표 일괄 기록
        run_id: Optional[str] = self.run_id_map.get(model_name)
        if run_id:
            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics(
                    {
                        "test_mda": test_metrics["MDA"],
                        "test_rmse": test_metrics["RMSE"],
                        "test_mae": test_metrics["MAE"],
                        "test_latency_ms": latency_ms,
                        "cv_mda_delta": cv_mda_delta,
                        "cv_rmse_delta": cv_rmse_delta,
                    }
                )

    def log_benchmark_and_champion(
        self,
        ranked_dataframe: pd.DataFrame,
        champion_model_name: str,
        summary_dataframe: pd.DataFrame,
    ) -> None:
        """전체 모델의 랭킹 및 Champion/Challenger 태그를 지정하고 비교표 CSV를 업로드합니다.

        Args:
            ranked_dataframe (pd.DataFrame): 순위 정렬된 벤치마크 결과 데이터프레임.
            champion_model_name (str): 최종 선정된 챔피언 모델 식별 명칭.
            summary_dataframe (pd.DataFrame): 챔피언 Run에 첨부할 모델 비교 정산표.
        """
        # 1. 순위표 순회하며 개별 모델 Run에 순위 및 Champion/Challenger 티어 태그 갱신
        for rank_order, (_, row) in enumerate(ranked_dataframe.iterrows(), start=1):
            model_name: Any = row["알고리즘 (Algorithm)"]
            run_id: Optional[str] = self.run_id_map.get(model_name)
            if run_id:
                with mlflow.start_run(run_id=run_id):
                    is_champion: bool = model_name == champion_model_name
                    mlflow.set_tags(
                        {
                            "model_rank": rank_order,
                            "is_champion": str(is_champion),
                            "model_tier": "champion" if is_champion else "challenger",
                        }
                    )

        # 2. 챔피언 Run에 격리 임시 디렉터리 기반 비교 정산표 CSV 아티팩트 업로드
        champ_run_id: Optional[str] = self.run_id_map.get(champion_model_name)
        if champ_run_id:
            with mlflow.start_run(run_id=champ_run_id):
                _log_dataframe_csv_artifact(
                    dataframe=summary_dataframe,
                    filename="model_benchmark_comparison.csv",
                    artifact_path=ARTIFACT_REPORTS_DIR,
                    include_index=False,
                )

    def log_xai_reports(
        self,
        champion_model_name: str,
        shap_ranking_dataframe: pd.DataFrame,
        fig_importance: plt.Figure,
        fig_distribution: plt.Figure,
        top_driver_feature: str,
    ) -> None:
        """SHAP XAI 플롯 이미지와 팩터 기여도 CSV를 Champion Run의 xai/ 경로에 적재합니다.

        Args:
            champion_model_name (str): 챔피언 모델 식별 명칭.
            shap_ranking_dataframe (pd.DataFrame): SHAP 피처 중요도 순위 감사표.
            fig_importance (plt.Figure): 피처 중요도 및 의존성 플롯 Figure.
            fig_distribution (plt.Figure): 팩터 분포 시각화 플롯 Figure.
            top_driver_feature (str): 기여도 최상위 핵심 드라이버 피처명.
        """
        # 1. 챔피언 Run ID 확인 후 XAI 플롯, 정산 CSV, 최상위 피처 태그 순차 기록
        champ_run_id: Optional[str] = self.run_id_map.get(champion_model_name)
        if champ_run_id:
            with mlflow.start_run(run_id=champ_run_id):
                # 차트 이미지 아티팩트 로깅
                mlflow.log_figure(
                    fig_importance,
                    artifact_file=f"{ARTIFACT_XAI_DIR}/shap_importance_dependence.png",
                )
                mlflow.log_figure(
                    fig_distribution,
                    artifact_file=f"{ARTIFACT_XAI_DIR}/shap_factor_distribution.png",
                )

                # 격리 임시 디렉터리 기반 정산 CSV 업로드
                _log_dataframe_csv_artifact(
                    dataframe=shap_ranking_dataframe,
                    filename="shap_feature_importance_ranking.csv",
                    artifact_path=ARTIFACT_XAI_DIR,
                    include_index=True,
                )

                # 최상위 핵심 팩터 태그 기록
                mlflow.set_tag("top_shap_feature", top_driver_feature)

    def register_champion_model(
        self,
        champion_model_name: str,
        artifact_path: str,
        deployment_summary_dataframe: pd.DataFrame,
        single_sample_latency_ms: float,
        registry_model_name: str = "Champion_AssetMind_Regressor",
    ) -> None:
        """모델 바이너리와 배포 명세서를 적재하고 MLflow Model Registry에 공식 버전을 등록합니다.

        Args:
            champion_model_name (str): 챔피언 모델 식별 명칭.
            artifact_path (str): 업로드할 모델 바이너리 로컬 파일 경로.
            deployment_summary_dataframe (pd.DataFrame): 배포 명세 요약표 데이터프레임.
            single_sample_latency_ms (float): 단건 추론 지연 시간(ms).
            registry_model_name (str): MLflow Model Registry 등록 모델명.
                Defaults to "Champion_AssetMind_Regressor".
        """
        # 1. 챔피언 Run 조회 및 미등록 모델일 경우 안전 종료
        champ_run_id: Optional[str] = self.run_id_map.get(champion_model_name)
        if not champ_run_id:
            return

        with mlflow.start_run(run_id=champ_run_id):
            # 2. 모델 바이너리 및 배포 명세 CSV 아티팩트 업로드, 서빙 태그·지연시간 기록
            mlflow.log_artifact(artifact_path, artifact_path="model")
            _log_dataframe_csv_artifact(
                dataframe=deployment_summary_dataframe,
                filename="champion_model_deployment_spec.csv",
                artifact_path=ARTIFACT_REPORTS_DIR,
                include_index=True,
            )
            mlflow.set_tag("serving_status", "READY_TO_SERVE")
            mlflow.log_metric("single_sample_latency_ms", single_sample_latency_ms)

            # 3. Model Registry 공식 버전 등록 (404 Search 엔드포인트 우회 및 Client 직접 등록)
            try:
                # 컨테이너 기존 존재 시 생성 예외를 디버그 로그로 안전 무시
                try:
                    self.client.create_registered_model(name=registry_model_name)
                except Exception as exc:
                    logger.debug(
                        "Registered model 기존 존재로 생성 생략(%s): %s",
                        registry_model_name,
                        exc,
                    )

                # 표준 아티팩트 소스 URI 기반 신규 버전 발급
                source_uri: str = f"runs:/{champ_run_id}/model"
                model_version: Any = self.client.create_model_version(
                    name=registry_model_name,
                    source=source_uri,
                    run_id=champ_run_id,
                )
                logger.info(
                    "[MLflow Model Registry] '%s' (Version: %s) 정식 승격 완료",
                    registry_model_name,
                    model_version.version,
                )
            except Exception as exc:
                # Registry 서비스 장애 시에도 전체 파이프라인 중단을 방어하는 Fail-Safe 경고 로깅
                logger.warning(
                    "[MLflow Model Registry] 등록 우회 처리(%s): %s",
                    registry_model_name,
                    exc,
                )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================


def _configure_mlflow_logging() -> None:
    """전역 로깅을 비활성화하지 않고 MLflow·Alembic 관련 로거만 ERROR 수준으로 국소 제어합니다."""
    # 1. 최상위 대상 로거(mlflow, alembic)에 ERROR 레벨 설정
    for logger_prefix in MLFLOW_SUPPRESSED_LOGGER_PREFIXES:
        logging.getLogger(logger_prefix).setLevel(logging.ERROR)

    # 2. 이미 생성된 하위 MLflow·Alembic 로거 인스턴스에도 ERROR 레벨 국소 전파
    for logger_name, logger_obj in list(logging.root.manager.loggerDict.items()):
        if isinstance(logger_obj, logging.Logger) and any(
            logger_name == prefix or logger_name.startswith(f"{prefix}.")
            for prefix in MLFLOW_SUPPRESSED_LOGGER_PREFIXES
        ):
            logger_obj.setLevel(logging.ERROR)


def _to_finite_float(value: Any) -> Optional[float]:
    """유한한 실수 변환이 가능한 수치 값을 float로 정규화하며 비수치·불리언·비유한 값은 None을 반환합니다."""
    # 불리언 타입을 제외한 실수 계열만 float 변환 후 유한성 검증
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        numeric_value: float = float(value)
    except OverflowError:
        return None
    return numeric_value if math.isfinite(numeric_value) else None


def _extract_hpo_params(result_dto: Any) -> Dict[str, Any]:
    """현행 best_params를 1순위로, 레거시 best_hyperparameters를 폴백으로 최적 하이퍼파라미터 맵을 추출합니다."""
    # 1. 현행 DTO 속성 우선 조회 후 부재 시 레거시 속성으로 폴백
    raw_params: Any = getattr(result_dto, "best_params", None)
    if not isinstance(raw_params, Mapping):
        raw_params = getattr(result_dto, "best_hyperparameters", None)
    if not isinstance(raw_params, Mapping):
        return {}

    # 2. 외부 원본 딕셔너리 오염 방지를 위해 문자열 키 사본 반환
    return {
        str(param_key): param_value for param_key, param_value in raw_params.items()
    }


def _extract_cv_metrics(result_dto: Any) -> Dict[str, float]:
    """현행 tuned_metrics를 1순위로, 레거시 tuned_cross_validation_metrics를 폴백으로 CV 지표를 추출합니다."""
    # 1. 현행 DTO의 tuned_metrics 우선 조회 후 부재 시 레거시 속성으로 폴백
    raw_metrics: Any = getattr(result_dto, "tuned_metrics", None)
    if not isinstance(raw_metrics, Mapping):
        raw_metrics = getattr(result_dto, "tuned_cross_validation_metrics", None)
    if not isinstance(raw_metrics, Mapping):
        return {}

    # 2. EvaluationMetric Enum 또는 문자열 키를 표준 cv_* 메트릭명으로 정규화하고 유한 수치만 선별
    normalized_metrics: Dict[str, float] = {}
    for raw_key, raw_value in raw_metrics.items():
        numeric_value: Optional[float] = _to_finite_float(raw_value)
        if numeric_value is None:
            continue

        raw_name: str = (
            str(raw_key.value) if isinstance(raw_key, Enum) else str(raw_key)
        )
        cleaned_name: str = raw_name.strip().lower()
        if not cleaned_name:
            continue

        metric_name: str = (
            cleaned_name
            if cleaned_name.startswith(CV_METRIC_PREFIX)
            else f"{CV_METRIC_PREFIX}{cleaned_name}"
        )
        normalized_metrics[metric_name] = numeric_value

    return normalized_metrics


def _extract_best_score(result_dto: Any) -> Optional[float]:
    """현행 best_score를 우선 추출하고, 미보유·None 레거시 DTO에 한해 study.best_value를 안전 폴백합니다."""
    # 1. 현행 DTO에 best_score가 명시(None 제외)된 경우 비유한 값이어도 study로 오폴백하지 않고 검증 결과만 반환
    raw_best_score: Any = getattr(result_dto, "best_score", None)
    if raw_best_score is not None:
        return _to_finite_float(raw_best_score)

    # 2. best_score가 없거나 None인 레거시 DTO에 한해 빈 Study(ValueError)·다목적 Study(RuntimeError)를 방어하며 study.best_value 조회
    study_obj: Any = getattr(result_dto, "study", None)
    if study_obj is None:
        return None
    try:
        raw_study_best: Any = getattr(study_obj, "best_value", None)
    except (ValueError, RuntimeError):
        return None
    return _to_finite_float(raw_study_best)


def _extract_search_duration(result_dto: Any) -> Optional[float]:
    """현행 elapsed_seconds를 1순위로, 레거시 total_search_time_seconds를 폴백으로 탐색 시간(초)을 추출합니다."""
    # 1. 현행 elapsed_seconds 우선 추출 및 유한 실수 검증
    duration: Optional[float] = _to_finite_float(
        getattr(result_dto, "elapsed_seconds", None)
    )
    if duration is not None:
        return duration

    # 2. 현행 속성 부재 시 레거시 total_search_time_seconds로 안전 폴백
    return _to_finite_float(getattr(result_dto, "total_search_time_seconds", None))


def _log_dataframe_csv_artifact(
    dataframe: pd.DataFrame,
    filename: str,
    artifact_path: str,
    *,
    include_index: bool,
) -> None:
    """데이터프레임을 격리된 임시 디렉터리의 CSV로 기록한 뒤 MLflow 아티팩트로 업로드합니다."""
    # 1. 예외 발생 시에도 작업 디렉터리 잔여 파일 누출을 방지하는 임시 디렉터리 컨텍스트 수행
    with tempfile.TemporaryDirectory() as temp_dir:
        csv_path: Path = Path(temp_dir) / filename
        dataframe.to_csv(csv_path, index=include_index, encoding="utf-8-sig")
        mlflow.log_artifact(str(csv_path), artifact_path=artifact_path)
