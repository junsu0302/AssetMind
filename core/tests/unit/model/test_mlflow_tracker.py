"""MLflow 실험 추적기(MLflowTracker) 공개 API 및 격리 영속화 단위 테스트."""

from __future__ import annotations

from collections.abc import Iterator
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import matplotlib
import mlflow
import numpy as np
import optuna
import pandas as pd
import pytest

from src.model.evaluation.schema import EvaluationMetric
from src.model.tracker.mlflow_tracker import (
    MLFLOW_SUPPRESSED_LOGGER_PREFIXES,
    TAG_ALGORITHM,
    MLflowTracker,
)


# ==============================================================================
# Deterministic Toy Builders & Isolation Fixtures
# ==============================================================================


def _build_completed_single_study(best_value: float = 0.75) -> optuna.Study:
    """단일 완료 Trial을 보유한 결정론적 인메모리 단일목적 Optuna Study를 생성합니다."""
    study = optuna.create_study(direction="maximize")
    trial = optuna.trial.create_trial(
        params={"alpha": 0.1},
        distributions={"alpha": optuna.distributions.FloatDistribution(0.01, 1.0)},
        value=best_value,
    )
    study.add_trial(trial)
    return study


def _build_tiny_pyplot_figure() -> tuple[Any, Any]:
    """헤드리스 Agg 백엔드 기반 초소형 matplotlib Figure와 pyplot 모듈을 생성합니다."""
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.0, 1.0))
    ax.plot([0.0, 1.0], [0.2, 0.8])
    return fig, plt


def _snapshot_logger_levels(logger_names: List[str]) -> Dict[str, int]:
    """지정된 로거 및 기존 하위 MLflow·Alembic 로거의 현재 레벨을 스냅샷합니다."""
    tracked_names = set(logger_names)
    for existing_name, existing_obj in list(logging.root.manager.loggerDict.items()):
        if isinstance(existing_obj, logging.Logger) and any(
            existing_name == prefix or existing_name.startswith(f"{prefix}.")
            for prefix in MLFLOW_SUPPRESSED_LOGGER_PREFIXES
        ):
            tracked_names.add(existing_name)
    return {name: logging.getLogger(name).level for name in tracked_names}


@pytest.fixture
def isolated_mlflow_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """MLflow SQLite 백엔드, 작업 디렉터리, 전역 Tracking URI 및 로거 레벨을 테스트별로 완전 격리합니다."""
    original_tracking_uri = mlflow.get_tracking_uri()
    original_logger_levels = _snapshot_logger_levels(
        list(MLFLOW_SUPPRESSED_LOGGER_PREFIXES)
    )

    sqlite_db_path = tmp_path / "mlflow.db"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{sqlite_db_path}")

    try:
        yield tmp_path
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()
        mlflow.set_tracking_uri(original_tracking_uri)
        for logger_name, original_level in original_logger_levels.items():
            logging.getLogger(logger_name).setLevel(original_level)


# ==============================================================================
# 1. 임포트 시점 전역 무오염 및 초기화·복구 계약
# ==============================================================================


def test_import_mlflow_tracker_preserves_global_logging_and_avoids_matplotlib_import() -> None:
    """클린 서브프로세스 임포트 직후 전역 로깅 미차단 및 matplotlib 미로딩 불변식을 검증합니다."""
    # 준비 (Arrange)
    core_dir = Path(__file__).resolve().parents[3]
    clean_env = os.environ.copy()
    existing_pythonpath = clean_env.get("PYTHONPATH", "")
    clean_env["PYTHONPATH"] = (
        f"{core_dir}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(core_dir)
    )
    check_script = (
        "import logging, sys; "
        "import src.model.tracker.mlflow_tracker; "
        "assert logging.root.manager.disable == logging.NOTSET, "
        "f'unexpected disable={logging.root.manager.disable}'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib was eagerly imported'; "
        "print('IMPORT_INVARIANTS_OK')"
    )

    # 실행 (Act)
    completed = subprocess.run(
        [sys.executable, "-c", check_script],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )

    # 검증 (Assert)
    assert completed.returncode == 0, completed.stderr
    assert "IMPORT_INVARIANTS_OK" in completed.stdout


@pytest.mark.usefixtures("isolated_mlflow_env")
def test_tracker_init_restricts_only_target_logging_namespaces() -> None:
    """MLflowTracker 초기화 시 MLflow·Alembic 하위 로거만 ERROR로 제어되고 타 로거는 유지됨을 검증합니다."""
    # 준비 (Arrange)
    target_logger_names = [
        "mlflow",
        "mlflow.tracking.probe",
        "alembic",
        "alembic.runtime.probe",
    ]
    preserved_logger_names = [
        "src.model.tracker.mlflow_tracker",
        "mlflow_custom",
    ]
    original_levels = _snapshot_logger_levels(
        target_logger_names + preserved_logger_names
    )
    for target_name in target_logger_names:
        logging.getLogger(target_name).setLevel(logging.INFO)
    logging.getLogger("src.model.tracker.mlflow_tracker").setLevel(logging.INFO)
    logging.getLogger("mlflow_custom").setLevel(logging.DEBUG)

    try:
        # 실행 (Act)
        MLflowTracker(experiment_name="AssetMind_Logging_Isolation")

        # 검증 (Assert)
        for target_name in target_logger_names:
            assert logging.getLogger(target_name).level == logging.ERROR
        assert logging.getLogger("src.model.tracker.mlflow_tracker").level == logging.INFO
        assert logging.getLogger("mlflow_custom").level == logging.DEBUG
        assert logging.root.manager.disable == logging.NOTSET
    finally:
        for logger_name, original_level in original_levels.items():
            logging.getLogger(logger_name).setLevel(original_level)


def test_tracker_init_recovers_soft_deleted_experiment_and_rebinds_active(
    isolated_mlflow_env: Path,
) -> None:
    """소프트 삭제된 실험을 동일 이름으로 재초기화할 때 자동 복구 및 활성화됨을 검증합니다."""
    # 준비 (Arrange)
    experiment_name = "AssetMind_SoftDelete_Recovery"
    initial_tracker = MLflowTracker(experiment_name=experiment_name)
    original_exp = initial_tracker.client.get_experiment_by_name(experiment_name)
    assert original_exp is not None
    original_exp_id = original_exp.experiment_id

    initial_tracker.client.delete_experiment(original_exp_id)
    deleted_exp = initial_tracker.client.get_experiment(original_exp_id)
    assert deleted_exp.lifecycle_stage == "deleted"

    # 실행 (Act)
    restored_tracker = MLflowTracker(experiment_name=experiment_name)
    rebound_tracker = MLflowTracker(experiment_name=experiment_name)

    # 검증 (Assert)
    restored_exp = restored_tracker.client.get_experiment_by_name(experiment_name)
    assert restored_exp is not None
    assert restored_exp.experiment_id == original_exp_id
    assert restored_exp.lifecycle_stage == "active"
    assert (
        rebound_tracker.tracking_uri
        == f"sqlite:///{isolated_mlflow_env / 'mlflow.db'}"
    )


# ==============================================================================
# 2. HPO Run 영속화 및 DTO 추출·정규화·폴백 경계 계약
# ==============================================================================


@pytest.mark.usefixtures("isolated_mlflow_env")
def test_start_hpo_run_and_log_hpo_result_persist_current_legacy_and_zero_dtos() -> None:
    """start_hpo_run과 현행·레거시·빈·영점 경계 DTO의 log_hpo_result가 실제 SQLite Run에 영속화됨을 검증합니다."""
    # 준비 (Arrange)
    tracker = MLflowTracker(experiment_name="AssetMind_HPO_Persistence")
    current_dto = SimpleNamespace(
        best_params={"max_depth": 4, "learning_rate": 0.05},
        tuned_metrics={
            EvaluationMetric.MDA: 0.61,
            EvaluationMetric.RMSE: 0.14,
        },
        best_score=0.42,
        dsr=0.91,
        pbo=0.20,
        selection_source="  best_trial  ",
        trials_executed=15,
        elapsed_seconds=1.25,
    )
    legacy_dto = SimpleNamespace(
        best_hyperparameters={"alpha": 0.1},
        tuned_cross_validation_metrics={"MDA": 0.55},
        study=_build_completed_single_study(best_value=0.31),
        total_search_time_seconds=4.567,
    )
    empty_legacy_dto = SimpleNamespace(
        study=optuna.create_study(direction="maximize"),
        selection_source="   ",
        trials_executed=True,
        dsr=float("nan"),
        pbo=float("inf"),
    )
    zero_boundary_dto = SimpleNamespace(
        best_params={"l1_ratio": 0.0},
        tuned_metrics={EvaluationMetric.RANK_IC: 0.0},
        best_score=0.0,
        dsr=0.0,
        pbo=0.0,
        elapsed_seconds=0.0,
        trials_executed=0,
    )
    fig, plt = _build_tiny_pyplot_figure()

    try:
        # 실행 (Act)
        initial_enet_run_id = tracker.start_hpo_run("ElasticNet")
        xgb_run_id = tracker.log_hpo_result("XGBoost", current_dto, fig=fig)
        updated_enet_run_id = tracker.log_hpo_result("ElasticNet", legacy_dto)
        minimal_run_id = tracker.log_hpo_result("MinimalModel", empty_legacy_dto)
        zero_run_id = tracker.log_hpo_result("ZeroBoundaryModel", zero_boundary_dto)
    finally:
        plt.close(fig)

    # 검증 (Assert)
    initial_enet_run = tracker.client.get_run(initial_enet_run_id)
    assert initial_enet_run.info.run_name == "HPO_ElasticNet"
    assert initial_enet_run.data.tags[TAG_ALGORITHM] == "ElasticNet"
    assert updated_enet_run_id != initial_enet_run_id
    assert tracker.run_id_map["ElasticNet"] == updated_enet_run_id

    xgb_run = tracker.client.get_run(xgb_run_id)
    assert xgb_run.data.params["max_depth"] == "4"
    assert xgb_run.data.params["learning_rate"] == "0.05"
    assert xgb_run.data.params["trials_executed"] == "15"
    assert xgb_run.data.params["search_time_seconds"] == "1.25"
    assert xgb_run.data.metrics["cv_mda"] == pytest.approx(0.61)
    assert xgb_run.data.metrics["cv_rmse"] == pytest.approx(0.14)
    assert xgb_run.data.metrics["hpo_best_score"] == pytest.approx(0.42)
    assert xgb_run.data.metrics["hpo_dsr"] == pytest.approx(0.91)
    assert xgb_run.data.metrics["hpo_pbo"] == pytest.approx(0.20)
    assert xgb_run.data.tags[TAG_ALGORITHM] == "XGBoost"
    assert xgb_run.data.tags["model_family"] == "XGBoost"
    assert xgb_run.data.tags["pipeline_stage"] == "Stage 2 - Single Model HPO"
    assert xgb_run.data.tags["selection_source"] == "best_trial"
    figure_artifacts = {
        artifact.path
        for artifact in tracker.client.list_artifacts(xgb_run_id, path="figures")
    }
    assert "figures/XGBoost_hpo_convergence.png" in figure_artifacts

    legacy_run = tracker.client.get_run(updated_enet_run_id)
    assert legacy_run.data.params["alpha"] == "0.1"
    assert legacy_run.data.params["search_time_seconds"] == "4.57"
    assert legacy_run.data.metrics["cv_mda"] == pytest.approx(0.55)
    assert legacy_run.data.metrics["hpo_best_score"] == pytest.approx(0.31)
    assert "selection_source" not in legacy_run.data.tags

    minimal_run = tracker.client.get_run(minimal_run_id)
    assert minimal_run.data.params == {}
    assert minimal_run.data.metrics == {}
    assert "hpo_dsr" not in minimal_run.data.metrics
    assert "hpo_pbo" not in minimal_run.data.metrics
    assert "selection_source" not in minimal_run.data.tags

    zero_run = tracker.client.get_run(zero_run_id)
    assert zero_run.data.params["l1_ratio"] == "0.0"
    assert zero_run.data.params["trials_executed"] == "0"
    assert zero_run.data.params["search_time_seconds"] == "0.0"
    assert zero_run.data.metrics["cv_rank_ic"] == pytest.approx(0.0)
    assert zero_run.data.metrics["hpo_best_score"] == pytest.approx(0.0)
    assert zero_run.data.metrics["hpo_dsr"] == pytest.approx(0.0)
    assert zero_run.data.metrics["hpo_pbo"] == pytest.approx(0.0)


@pytest.mark.usefixtures("isolated_mlflow_env")
def test_log_hpo_result_prioritizes_mappings_normalizes_numerics_and_copies_params_defensively() -> None:
    """파라미터·지표 우선순위, 방어 복사, 키 정규화, 비-Mapping 무시 및 유한 수치 필터링 경계를 공개 API로 검증합니다."""
    # 준비 (Arrange)
    tracker = MLflowTracker(experiment_name="AssetMind_HPO_Normalization")
    source_best_params: Dict[Any, Any] = {1: "int_key", "lr": 0.05}
    priority_dto = SimpleNamespace(
        best_params=source_best_params,
        best_hyperparameters={"lr": 0.99, "legacy_only": 1},
        tuned_metrics={
            EvaluationMetric.MDA: 0.62,
            EvaluationMetric.RANK_IC: 0.0,
            "RMSE": np.float64(0.15),
            "  CV_MAE  ": -3,
            "   ": 0.99,
            "": 0.88,
            "bool_true": True,
            "bool_false": False,
            "np_bool": np.bool_(True),
            "nan_metric": float("nan"),
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "overflow_int": 10**400,
            "str_metric": "1.25",
            "none_metric": None,
        },
        tuned_cross_validation_metrics={"legacy_metric": 99.0},
        trials_executed=8,
        elapsed_seconds=2.5,
    )
    non_mapping_dto = SimpleNamespace(
        best_params=["not", "mapping"],
        best_hyperparameters="invalid",
        tuned_metrics=123,
        tuned_cross_validation_metrics="invalid",
    )

    # 실행 (Act)
    priority_run_id = tracker.log_hpo_result("PriorityModel", priority_dto)
    non_mapping_run_id = tracker.log_hpo_result("NonMappingModel", non_mapping_dto)

    # 검증 (Assert)
    assert source_best_params == {1: "int_key", "lr": 0.05}

    priority_run = tracker.client.get_run(priority_run_id)
    assert priority_run.data.params == {
        "1": "int_key",
        "lr": "0.05",
        "trials_executed": "8",
        "search_time_seconds": "2.5",
    }
    assert set(priority_run.data.metrics.keys()) == {
        "cv_mda",
        "cv_rank_ic",
        "cv_rmse",
        "cv_mae",
    }
    assert priority_run.data.metrics["cv_mda"] == pytest.approx(0.62)
    assert priority_run.data.metrics["cv_rank_ic"] == pytest.approx(0.0)
    assert priority_run.data.metrics["cv_rmse"] == pytest.approx(0.15)
    assert priority_run.data.metrics["cv_mae"] == pytest.approx(-3.0)

    non_mapping_run = tracker.client.get_run(non_mapping_run_id)
    assert non_mapping_run.data.params == {}
    assert non_mapping_run.data.metrics == {}


@pytest.mark.usefixtures("isolated_mlflow_env")
def test_log_hpo_result_controls_best_score_study_and_duration_fallbacks() -> None:
    """best_score 오폴백 차단, Optuna Study 상태별 폴백 및 elapsed_seconds 우선·폴백 경계를 공개 API로 검증합니다."""
    # 준비 (Arrange)
    tracker = MLflowTracker(experiment_name="AssetMind_HPO_Fallbacks")
    completed_study = _build_completed_single_study(best_value=0.88)
    empty_study = optuna.create_study(direction="maximize")
    multi_objective_study = optuna.create_study(directions=["maximize", "minimize"])

    zero_priority_dto = SimpleNamespace(
        best_score=0.0,
        study=completed_study,
        elapsed_seconds=0.0,
        total_search_time_seconds=45.0,
    )
    nan_score_dto = SimpleNamespace(
        best_score=float("nan"),
        study=completed_study,
        elapsed_seconds=float("nan"),
        total_search_time_seconds=18.456,
    )
    inf_score_dto = SimpleNamespace(
        best_score=float("inf"),
        study=completed_study,
        elapsed_seconds=True,
        total_search_time_seconds="invalid",
    )
    bool_score_dto = SimpleNamespace(
        best_score=True,
        study=completed_study,
    )
    none_score_completed_study_dto = SimpleNamespace(
        best_score=None,
        study=completed_study,
    )
    empty_study_dto = SimpleNamespace(study=empty_study)
    multi_obj_study_dto = SimpleNamespace(study=multi_objective_study)
    no_study_dto = SimpleNamespace(study=None)

    # 실행 (Act)
    zero_priority_run_id = tracker.log_hpo_result("ZeroPriority", zero_priority_dto)
    nan_score_run_id = tracker.log_hpo_result("NanScoreBlocked", nan_score_dto)
    inf_score_run_id = tracker.log_hpo_result("InfScoreBlocked", inf_score_dto)
    bool_score_run_id = tracker.log_hpo_result("BoolScoreBlocked", bool_score_dto)
    study_fallback_run_id = tracker.log_hpo_result(
        "StudyFallback", none_score_completed_study_dto
    )
    empty_study_run_id = tracker.log_hpo_result("EmptyStudy", empty_study_dto)
    multi_obj_run_id = tracker.log_hpo_result("MultiObjStudy", multi_obj_study_dto)
    no_study_run_id = tracker.log_hpo_result("NoStudy", no_study_dto)

    # 검증 (Assert)
    zero_priority_run = tracker.client.get_run(zero_priority_run_id)
    assert zero_priority_run.data.metrics["hpo_best_score"] == pytest.approx(0.0)
    assert zero_priority_run.data.params["search_time_seconds"] == "0.0"

    nan_score_run = tracker.client.get_run(nan_score_run_id)
    assert "hpo_best_score" not in nan_score_run.data.metrics
    assert nan_score_run.data.params["search_time_seconds"] == "18.46"

    inf_score_run = tracker.client.get_run(inf_score_run_id)
    assert "hpo_best_score" not in inf_score_run.data.metrics
    assert "search_time_seconds" not in inf_score_run.data.params

    bool_score_run = tracker.client.get_run(bool_score_run_id)
    assert "hpo_best_score" not in bool_score_run.data.metrics

    study_fallback_run = tracker.client.get_run(study_fallback_run_id)
    assert study_fallback_run.data.metrics["hpo_best_score"] == pytest.approx(0.88)

    for fallback_none_run_id in (empty_study_run_id, multi_obj_run_id, no_study_run_id):
        run = tracker.client.get_run(fallback_none_run_id)
        assert "hpo_best_score" not in run.data.metrics


# ==============================================================================
# 3. 평가 · 벤치마크 · XAI · Model Registry 공개 API 격리 검증
# ==============================================================================


@pytest.mark.usefixtures("isolated_mlflow_env")
def test_log_test_evaluation_logs_six_holdout_metrics_and_noops_for_unregistered_model() -> None:
    """등록 모델의 Holdout 테스트 지표 6종 기록 및 미등록 모델 호출 시 안전 no-op 동작을 검증합니다."""
    # 준비 (Arrange)
    tracker = MLflowTracker(experiment_name="AssetMind_Test_Evaluation")
    xgb_run_id = tracker.start_hpo_run("XGBoost")
    exp = tracker.client.get_experiment_by_name("AssetMind_Test_Evaluation")
    assert exp is not None
    holdout_metrics = {"MDA": 0.64, "RMSE": 0.12, "MAE": 0.08}

    # 실행 (Act)
    tracker.log_test_evaluation(
        model_name="XGBoost",
        test_metrics=holdout_metrics,
        latency_ms=3.45,
        cv_mda_delta=0.04,
        cv_rmse_delta=-0.02,
    )
    tracker.log_test_evaluation(
        model_name="UnregisteredModel",
        test_metrics=holdout_metrics,
        latency_ms=9.99,
        cv_mda_delta=0.0,
        cv_rmse_delta=0.0,
    )

    # 검증 (Assert)
    xgb_run = tracker.client.get_run(xgb_run_id)
    assert xgb_run.data.metrics["test_mda"] == pytest.approx(0.64)
    assert xgb_run.data.metrics["test_rmse"] == pytest.approx(0.12)
    assert xgb_run.data.metrics["test_mae"] == pytest.approx(0.08)
    assert xgb_run.data.metrics["test_latency_ms"] == pytest.approx(3.45)
    assert xgb_run.data.metrics["cv_mda_delta"] == pytest.approx(0.04)
    assert xgb_run.data.metrics["cv_rmse_delta"] == pytest.approx(-0.02)

    all_runs = tracker.client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(all_runs) == 1


def test_log_benchmark_and_champion_tags_dense_ranks_uploads_csv_without_cwd_leftovers(
    isolated_mlflow_env: Path,
) -> None:
    """비순차 인덱스 DataFrame에 순차 model_rank·티어 태그와 비교표 CSV가 적재되고 CWD 잔여 CSV가 0건임을 검증합니다."""
    # 준비 (Arrange)
    tracker = MLflowTracker(experiment_name="AssetMind_Benchmark")
    exp = tracker.client.get_experiment_by_name("AssetMind_Benchmark")
    assert exp is not None
    xgb_run_id = tracker.start_hpo_run("XGBoost")
    enet_run_id = tracker.start_hpo_run("ElasticNet")

    ranked_df = pd.DataFrame(
        {
            "알고리즘 (Algorithm)": ["XGBoost", "ElasticNet", "GhostModel"],
            "score": [0.81, 0.72, 0.50],
        },
        index=[10, 3, 99],
    )
    summary_df = pd.DataFrame(
        {
            "model": ["XGBoost", "ElasticNet"],
            "test_mda": [0.64, 0.59],
        }
    )

    # 실행 (Act)
    tracker.log_benchmark_and_champion(
        ranked_dataframe=ranked_df,
        champion_model_name="XGBoost",
        summary_dataframe=summary_df,
    )
    tracker.log_benchmark_and_champion(
        ranked_dataframe=ranked_df.iloc[0:0],
        champion_model_name="UnregisteredChampion",
        summary_dataframe=summary_df,
    )

    # 검증 (Assert)
    xgb_run = tracker.client.get_run(xgb_run_id)
    assert xgb_run.data.tags["model_rank"] == "1"
    assert xgb_run.data.tags["is_champion"] == "True"
    assert xgb_run.data.tags["model_tier"] == "champion"

    enet_run = tracker.client.get_run(enet_run_id)
    assert enet_run.data.tags["model_rank"] == "2"
    assert enet_run.data.tags["is_champion"] == "False"
    assert enet_run.data.tags["model_tier"] == "challenger"

    report_artifacts = {
        artifact.path
        for artifact in tracker.client.list_artifacts(xgb_run_id, path="reports")
    }
    assert "reports/model_benchmark_comparison.csv" in report_artifacts

    downloaded_csv = Path(
        tracker.client.download_artifacts(
            xgb_run_id,
            "reports/model_benchmark_comparison.csv",
            dst_path=str(isolated_mlflow_env / "downloaded_benchmark"),
        )
    )
    loaded_summary = pd.read_csv(downloaded_csv)
    pd.testing.assert_frame_equal(loaded_summary, summary_df)
    all_runs = tracker.client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(all_runs) == 2
    assert list(isolated_mlflow_env.glob("*.csv")) == []


def test_log_xai_reports_uploads_figures_csv_and_top_feature_tag_without_cwd_leftovers(
    isolated_mlflow_env: Path,
) -> None:
    """log_xai_reports가 xai/ 아티팩트 3종과 top_shap_feature 태그를 기록하고 미등록 모델은 안전 무시함을 검증합니다."""
    # 준비 (Arrange)
    tracker = MLflowTracker(experiment_name="AssetMind_XAI_Reports")
    exp = tracker.client.get_experiment_by_name("AssetMind_XAI_Reports")
    assert exp is not None
    champ_run_id = tracker.start_hpo_run("XGBoost")
    shap_ranking_df = pd.DataFrame(
        {"mean_abs_shap": [0.18, 0.09]},
        index=pd.Index(["momentum_20d", "vol_10d"], name="feature"),
    )
    fig_importance, plt = _build_tiny_pyplot_figure()
    fig_distribution, _ = _build_tiny_pyplot_figure()

    try:
        # 실행 (Act)
        tracker.log_xai_reports(
            champion_model_name="XGBoost",
            shap_ranking_dataframe=shap_ranking_df,
            fig_importance=fig_importance,
            fig_distribution=fig_distribution,
            top_driver_feature="momentum_20d",
        )
        tracker.log_xai_reports(
            champion_model_name="UnregisteredChampion",
            shap_ranking_dataframe=shap_ranking_df,
            fig_importance=fig_importance,
            fig_distribution=fig_distribution,
            top_driver_feature="ignored_feature",
        )
    finally:
        plt.close(fig_importance)
        plt.close(fig_distribution)

    # 검증 (Assert)
    champ_run = tracker.client.get_run(champ_run_id)
    assert champ_run.data.tags["top_shap_feature"] == "momentum_20d"

    xai_artifacts = {
        artifact.path
        for artifact in tracker.client.list_artifacts(champ_run_id, path="xai")
    }
    assert xai_artifacts == {
        "xai/shap_importance_dependence.png",
        "xai/shap_factor_distribution.png",
        "xai/shap_feature_importance_ranking.csv",
    }
    downloaded_shap_csv = Path(
        tracker.client.download_artifacts(
            champ_run_id,
            "xai/shap_feature_importance_ranking.csv",
            dst_path=str(isolated_mlflow_env / "downloaded_xai"),
        )
    )
    loaded_shap_df = pd.read_csv(downloaded_shap_csv, index_col=0)
    pd.testing.assert_frame_equal(loaded_shap_df, shap_ranking_df)
    all_runs = tracker.client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(all_runs) == 1
    assert list(isolated_mlflow_env.glob("*.csv")) == []


def test_register_champion_model_creates_and_promotes_registry_versions_without_cwd_leftovers(
    isolated_mlflow_env: Path,
) -> None:
    """register_champion_model이 아티팩트·태그·지표 적재 후 버전 1 생성 및 재호출 시 버전 2 승격을 수행함을 검증합니다."""
    # 준비 (Arrange)
    tracker = MLflowTracker(experiment_name="AssetMind_Model_Registry")
    exp = tracker.client.get_experiment_by_name("AssetMind_Model_Registry")
    assert exp is not None
    champ_run_id = tracker.start_hpo_run("XGBoost")
    artifact_src_dir = isolated_mlflow_env / "artifact_src"
    artifact_src_dir.mkdir()
    dummy_model_path = artifact_src_dir / "champion_model.bin"
    dummy_model_path.write_bytes(b"deterministic-toy-model-artifact")
    deployment_spec_df = pd.DataFrame(
        {"value": ["XGBoost", "READY_TO_SERVE"]},
        index=pd.Index(["model_name", "status"], name="field"),
    )

    # 실행 (Act)
    tracker.register_champion_model(
        champion_model_name="UnregisteredChampion",
        artifact_path=str(dummy_model_path),
        deployment_summary_dataframe=deployment_spec_df,
        single_sample_latency_ms=9.99,
    )
    tracker.register_champion_model(
        champion_model_name="XGBoost",
        artifact_path=str(dummy_model_path),
        deployment_summary_dataframe=deployment_spec_df,
        single_sample_latency_ms=1.85,
    )
    tracker.register_champion_model(
        champion_model_name="XGBoost",
        artifact_path=str(dummy_model_path),
        deployment_summary_dataframe=deployment_spec_df,
        single_sample_latency_ms=1.85,
    )

    # 검증 (Assert)
    champ_run = tracker.client.get_run(champ_run_id)
    assert champ_run.data.tags["serving_status"] == "READY_TO_SERVE"
    assert champ_run.data.metrics["single_sample_latency_ms"] == pytest.approx(1.85)

    model_artifacts = {
        artifact.path
        for artifact in tracker.client.list_artifacts(champ_run_id, path="model")
    }
    report_artifacts = {
        artifact.path
        for artifact in tracker.client.list_artifacts(champ_run_id, path="reports")
    }
    assert "model/champion_model.bin" in model_artifacts
    assert "reports/champion_model_deployment_spec.csv" in report_artifacts

    downloaded_spec_csv = Path(
        tracker.client.download_artifacts(
            champ_run_id,
            "reports/champion_model_deployment_spec.csv",
            dst_path=str(isolated_mlflow_env / "downloaded_deployment"),
        )
    )
    loaded_spec_df = pd.read_csv(downloaded_spec_csv, index_col=0)
    pd.testing.assert_frame_equal(loaded_spec_df, deployment_spec_df)

    versions = tracker.client.search_model_versions(
        "name='Champion_AssetMind_Regressor'"
    )
    version_numbers = sorted(int(version.version) for version in versions)
    assert version_numbers == [1, 2]
    for model_version in versions:
        assert model_version.run_id == champ_run_id
        assert model_version.source == f"runs:/{champ_run_id}/model"

    all_runs = tracker.client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(all_runs) == 1
    assert list(isolated_mlflow_env.glob("*.csv")) == []
