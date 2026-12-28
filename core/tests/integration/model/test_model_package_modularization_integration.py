"""model_package_modularization 3대 핵심 통합 흐름 실제 연결(Real Wiring) 통합 테스트."""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_config

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# macOS ARM64 환경에서 torch가 xgboost보다 먼저 로드될 때 발생하는 dual-libomp SIGSEGV를
# 원천 차단하기 위해 torch 로드 가능성이 있는 통합 모듈 최상단에서 xgboost를 선행 초기화한다.
importlib.import_module("xgboost")

# ==============================================================================
# Constants & Shared Deterministic Helpers
# ==============================================================================
ETL_FORBIDDEN_HEAVY_MODULES: tuple[str, ...] = (
    "torch",
    "optuna",
    "shap",
    "matplotlib",
    "mlflow",
    "src.model.optimization",
)


@pytest.fixture
def _isolate_mlflow_and_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """MLflow SQLite 백엔드, CWD, 로거 레벨, Optuna 로깅, PyTorch 스레드 및 Matplotlib 상태를 격리·원복한다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    import optuna
    import torch

    original_tracking_uri = mlflow.get_tracking_uri()
    original_optuna_verbosity = optuna.logging.get_verbosity()
    original_num_threads = torch.get_num_threads()
    original_root_disable = logging.root.manager.disable
    tracked_logger_levels: dict[str, int] = {
        name: logging.getLogger(name).level for name in ("mlflow", "alembic")
    }
    for name, logger_obj in list(logging.root.manager.loggerDict.items()):
        if isinstance(logger_obj, logging.Logger) and (
            name.startswith("mlflow.") or name.startswith("alembic.")
        ):
            tracked_logger_levels[name] = logger_obj.level

    db_path = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db_path}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(1)

    try:
        yield tmp_path
    finally:
        if mlflow.active_run() is not None:
            mlflow.end_run()
        plt.close("all")
        mlflow.set_tracking_uri(original_tracking_uri)
        torch.set_num_threads(original_num_threads)
        optuna.logging.set_verbosity(original_optuna_verbosity)
        logging.disable(original_root_disable)
        for logger_name, original_level in tracked_logger_levels.items():
            logging.getLogger(logger_name).setLevel(original_level)


def _build_synthetic_signal_panel(
    *,
    seed: int = 42,
    n_train: int = 150,
    purged_gap: int = 2,
    n_test: int = 60,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """ML·DL 이기종 파이프라인 및 5대 게이트 검증용 결정론적 소형 합성 시계열 패널을 생성한다."""
    rng = np.random.default_rng(seed)
    total_rows = n_train + purged_gap + n_test
    dates = pd.bdate_range("2023-01-02", periods=total_rows)

    features = pd.DataFrame(
        {
            "macro_momentum": rng.normal(0.0, 1.0, size=total_rows),
            "yield_spread": rng.normal(0.0, 1.0, size=total_rows),
            "credit_impulse": rng.normal(0.0, 1.0, size=total_rows),
            "fx_carry": rng.normal(0.0, 1.0, size=total_rows),
        },
        index=dates,
        dtype=np.float64,
    )
    signal = (
        0.042 * features["macro_momentum"].to_numpy()
        - 0.034 * features["yield_spread"].to_numpy()
        + 0.026 * features["credit_impulse"].to_numpy()
        + 0.018 * np.tanh(features["fx_carry"].to_numpy())
    )
    target = pd.Series(
        signal + rng.normal(0.0, 0.022, size=total_rows),
        index=dates,
        name="target_return_2d",
        dtype=np.float64,
    )

    X_train = features.iloc[:n_train].copy()
    y_train = target.iloc[:n_train].copy()
    test_start = n_train + purged_gap
    X_test = features.iloc[test_start:].copy()
    y_test = target.iloc[test_start:].copy()
    return X_train, y_train, X_test, y_test


def _build_pure_noise_panel(
    *,
    seed: int = 777,
    n_train: int = 72,
    purged_gap: int = 2,
    n_test: int = 36,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Post-HPO 과적합 폴백 및 Holdout 전 후보 탈락 유도용 순수 잡음·소표본 시계열 패널을 생성한다."""
    rng = np.random.default_rng(seed)
    total_rows = n_train + purged_gap + n_test
    dates = pd.bdate_range("2024-01-02", periods=total_rows)

    features = pd.DataFrame(
        {
            "noise_f1": rng.normal(0.0, 1.0, size=total_rows),
            "noise_f2": rng.normal(0.0, 1.0, size=total_rows),
            "noise_f3": rng.normal(0.0, 1.0, size=total_rows),
        },
        index=dates,
        dtype=np.float64,
    )
    target = pd.Series(
        rng.normal(0.0, 0.04, size=total_rows),
        index=dates,
        name="target_noise_2d",
        dtype=np.float64,
    )

    X_train = features.iloc[:n_train].copy()
    y_train = target.iloc[:n_train].copy()
    test_start = n_train + purged_gap
    X_test = features.iloc[test_start:].copy()
    y_test = target.iloc[test_start:].copy()
    return X_train, y_train, X_test, y_test


# ==============================================================================
# Flow 1. [5개 지연 배럴 · ML+DL 이기종 HPO -> 평가 -> XAI -> 시각화 -> 배포 -> MLflow E2E]
# ==============================================================================
@pytest.mark.slow
def test_flow1_barrel_facades_polymorphic_ml_dl_pipeline_deploy_and_mlflow_tracking(
    _isolate_mlflow_and_runtime: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5개 지연 배럴 진입 경로로 ML+DL 이기종 파이프라인·배포 왕복·MLflow 전 생애주기를 실연동 검증한다."""
    # 준비 (Arrange) — 5개 신규 지연 배럴 및 MLflowTracker 임포트, SSOT 실설정과 초소형 ML+DL 구성
    from matplotlib.figure import Figure as MplFigure

    from src.model.core.base.abstract_regressor import AbstractRegressor
    from src.model.core.dl.tabular_resnet_regressor import TabularResNetRegressor
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.deployment import (
        deploy_single_model,
        load_single_model,
        normalize_model_identifier,
    )
    from src.model.evaluation import ChampionModelSelector, EvaluationMetric
    from src.model.optimization import (
        ModelOptimizer,
        OverfitValidator,
        SingleOptimizationResult,
        get_search_spaces,
    )
    from src.model.optimization.overfit import OverfitValidator as DirectOverfitValidator
    from src.model.tracker.mlflow_tracker import MLflowTracker
    from src.model.visualization import (
        EvaluationVisualizer,
        OptimizerVisualizer,
        ShapVisualizer,
    )
    from src.model.xai import ShapExplainer, ShapResult

    tmp_path = _isolate_mlflow_and_runtime

    # CWD 격리 전 configs/model/ 실설정을 로드하고 초소형 실행 경계만 오버라이드한다.
    cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            "model.optimization.cv.n_splits": 3,
            "model.optimization.cv.forecast_horizon": 2,
            "model.optimization.cv.min_train_ratio": 0.45,
            "model.optimization.hpo.n_trials": 3,
            "model.optimization.hpo.patience": 3,
            "model.optimization.hpo.random_state": 42,
            "model.validation.bootstrap.block_size": 10,
            "model.validation.bootstrap.n_bootstraps": 12,
            "model.validation.bootstrap.post_hpo_n_bootstraps": 12,
            "model.validation.post_hpo.enable_pbo_auto_retry": False,
        },
    )
    assert cfg.model is not None

    monkeypatch.chdir(tmp_path)

    X_train, y_train, X_test, y_test = _build_synthetic_signal_panel(
        seed=42,
        n_train=150,
        purged_gap=2,
        n_test=96,
    )
    base_spaces = get_search_spaces()
    assert "ElasticNet" in base_spaces
    assert "TabularResNet" in base_spaces

    compact_spaces: dict[str, dict[str, dict[str, Any]]] = {
        "ElasticNet": {
            "alpha": {"type": "float", "low": 1e-3, "high": 0.05, "log": True},
            "l1_ratio": {"type": "float", "low": 0.1, "high": 0.9, "step": 0.2},
        },
        "TabularResNet": {
            "device": {"type": "categorical", "choices": ["cpu"]},
            "hidden_dim": {"type": "categorical", "choices": [8]},
            "num_blocks": {"type": "categorical", "choices": [1]},
            "batch_size": {"type": "categorical", "choices": [32]},
            "max_epochs": {"type": "categorical", "choices": [2]},
            "early_stopping_patience": {"type": "categorical", "choices": [2]},
            "dropout_rate": {"type": "float", "low": 0.05, "high": 0.20, "step": 0.05},
            "learning_rate": {"type": "float", "low": 5e-3, "high": 2e-2, "log": True},
            "weight_decay": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True},
        },
    }
    heterogeneous_registry: dict[str, type[AbstractRegressor]] = {
        "ElasticNet": ElasticNetRegressor,
        "TabularResNet": TabularResNetRegressor,
    }

    # 실행 (Act) — 1) ML+DL 이기종 HPO -> 2) 다형성 평가·선별 -> 3) XAI & 3종 시각화 -> 4) 배포 왕복 -> 5) MLflow 전 생애주기 기록
    overfit_validator = OverfitValidator.from_config(cfg.model)
    optimizer = ModelOptimizer.from_config(
        model_config=cfg.model,
        search_spaces=compact_spaces,
    )
    batch_result = optimizer.optimize_all(
        X_train=X_train,
        y_train=y_train,
        model_registry=heterogeneous_registry,
    )

    selector = ChampionModelSelector.from_config(cfg.model)
    champion_result = selector.select_champion(
        models=batch_result.best_models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=batch_result.results,
    )
    champion_name = champion_result.champion_model_name

    shap_explainer = ShapExplainer(
        maximum_background_samples=20,
        random_state=42,
        rolling_window_size=10,
    )
    shap_result = shap_explainer.explain(
        model=champion_result.champion_model,
        training_features=X_train,
        evaluation_features=X_test,
        evaluation_targets=y_test,
        compute_interaction=True,
        model_name=champion_name,
        auto_detect_events=False,
        auto_detect_policy=True,
        auto_detect_regime=True,
    )

    fig_hpo = OptimizerVisualizer.plot_model_hpo_dashboard(
        batch_result.results[champion_name]
    )
    fig_dumbbell = EvaluationVisualizer.plot_cv_vs_test_dumbbell(
        optimization_results=batch_result.results,
        evaluation_results=champion_result.evaluation_results,
    )
    fig_underwater = EvaluationVisualizer.plot_underwater_drawdown(
        y_test=y_test,
        evaluation_results=champion_result.evaluation_results,
    )
    fig_shap_global = ShapVisualizer.plot_global_summary(shap_result)
    fig_shap_interaction = ShapVisualizer.plot_dependence_interaction(shap_result)
    fig_shap_waterfall = ShapVisualizer.plot_regime_waterfall(shap_result)
    fig_shap_rolling = ShapVisualizer.plot_dynamic_rolling_shap(shap_result)
    fig_shap_inflection = ShapVisualizer.plot_inflection_sizing(
        shap_result,
        evaluation_features=X_test,
    )

    artifact_root = tmp_path / "artifacts"
    deployed_dirs = deploy_single_model(
        champion_result=champion_result,
        shap_result=shap_result,
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=batch_result,
        evaluation_figures={
            "dumbbell": fig_dumbbell,
            "underwater": fig_underwater,
        },
        xai_figures={
            "global_summary": fig_shap_global,
            "interaction": fig_shap_interaction,
            "waterfall": fig_shap_waterfall,
            "rolling": fig_shap_rolling,
            "inflection": fig_shap_inflection,
        },
        artifact_root=artifact_root,
    )
    loaded_champion = load_single_model(model="champion", artifact_root=artifact_root)
    loaded_all = load_single_model(model="all", artifact_root=artifact_root)

    registry_model_name = "Test_Champion_Modularization_E2E"
    tracker = MLflowTracker(experiment_name="Test_Model_Package_Modularization_E2E")
    for model_name, single_res in batch_result.results.items():
        tracker.log_hpo_result(
            model_name=model_name,
            result_dto=single_res,
            fig=fig_hpo if model_name == champion_name else None,
        )
        eval_metrics = champion_result.evaluation_results[model_name].metrics
        test_metrics_payload = {
            "MDA": float(eval_metrics[EvaluationMetric.MDA]),
            "RMSE": float(eval_metrics[EvaluationMetric.RMSE]),
            "MAE": float(eval_metrics[EvaluationMetric.MAE]),
        }
        cv_mda_delta = float(
            single_res.tuned_metrics.get(EvaluationMetric.MDA, 0.0)
            - single_res.default_metrics.get(EvaluationMetric.MDA, 0.0)
        )
        cv_rmse_delta = float(
            single_res.tuned_metrics.get(EvaluationMetric.RMSE, 0.0)
            - single_res.default_metrics.get(EvaluationMetric.RMSE, 0.0)
        )
        tracker.log_test_evaluation(
            model_name=model_name,
            test_metrics=test_metrics_payload,
            latency_ms=1.25,
            cv_mda_delta=cv_mda_delta,
            cv_rmse_delta=cv_rmse_delta,
        )

    ordered_model_names = [
        champion_name,
        *(name for name in batch_result.results if name != champion_name),
    ]
    ranked_df = pd.DataFrame({"알고리즘 (Algorithm)": ordered_model_names})
    tracker.log_benchmark_and_champion(
        ranked_dataframe=ranked_df,
        champion_model_name=champion_name,
        summary_dataframe=champion_result.champion_summary_report,
    )
    tracker.log_xai_reports(
        champion_model_name=champion_name,
        shap_ranking_dataframe=shap_result.global_importance_dataframe,
        fig_importance=fig_shap_global,
        fig_distribution=fig_shap_interaction,
        top_driver_feature=shap_result.top_features[0],
    )
    tracker.register_champion_model(
        champion_model_name=champion_name,
        artifact_path=str(loaded_champion.artifact_paths["model_binary"]),
        deployment_summary_dataframe=champion_result.champion_summary_report,
        single_sample_latency_ms=0.75,
        registry_model_name=registry_model_name,
    )

    # 검증 (Assert) — 배럴 정합성, ML+DL 다형성 선별, XAI/시각화, 배포 라운드트립, MLflow 생애주기 및 무오염 확인
    # 1. optimization 배럴 및 OverfitValidator 바인딩 정합성
    assert OverfitValidator is DirectOverfitValidator
    assert overfit_validator.max_pbo == pytest.approx(cfg.model.validation.pbo.max_pbo)
    assert overfit_validator.min_dsr_probability == pytest.approx(
        cfg.model.validation.dsr.min_probability
    )
    assert set(batch_result.results.keys()) == {"ElasticNet", "TabularResNet"}
    for single_res in batch_result.results.values():
        assert isinstance(single_res, SingleOptimizationResult)
        assert isinstance(single_res.best_model, AbstractRegressor)
        assert single_res.oof_predictions is not None
        assert single_res.oof_predictions.index.max() < X_test.index.min()
        if single_res.pbo_report is not None:
            assert float(single_res.pbo_report["max_pbo"]) == pytest.approx(
                overfit_validator.max_pbo
            )
        assert single_res.dsr_report is not None
        dsr_prob = float(single_res.dsr_report["dsr_probability"])
        assert dsr_prob == pytest.approx(single_res.dsr)
        assert bool(single_res.dsr_report["is_overfit"]) is (
            dsr_prob < overfit_validator.min_dsr_probability
        )

    # 2. evaluation 배럴 ML+DL 다형성 평가·선별 정합성
    assert set(champion_result.evaluation_results.keys()) == {
        "ElasticNet",
        "TabularResNet",
    }
    assert set(champion_result.audit_report.index) == {"ElasticNet", "TabularResNet"}
    assert champion_name in {"ElasticNet", "TabularResNet"}
    assert isinstance(champion_result.champion_model, AbstractRegressor)
    assert "ElasticNet" in champion_result.qualified_model_names
    assert champion_result.is_fallback is False

    # 3. xai·visualization 배럴 실렌더링 및 산출물 정합성
    assert isinstance(shap_result, ShapResult)
    assert shap_result.shap_values.shape == X_test.shape
    assert shap_result.interaction_values is not None
    assert shap_result.interaction_values.shape == (
        len(X_test),
        X_test.shape[1],
        X_test.shape[1],
    )
    assert shap_result.inflection_policy_result is not None
    assert shap_result.regime_cohort_result is not None
    assert shap_result.additivity_audit.is_axiom_satisfied is True

    rendered_figures: list[Figure] = [
        fig_hpo,
        fig_dumbbell,
        fig_underwater,
        fig_shap_global,
        fig_shap_interaction,
        fig_shap_waterfall,
        fig_shap_rolling,
        fig_shap_inflection,
    ]
    for rendered_fig in rendered_figures:
        assert isinstance(rendered_fig, MplFigure)
        assert len(rendered_fig.axes) > 0

    # 4. deployment 배럴 tmp_path 라운드트립 및 normalize_model_identifier 일치
    assert all(path.is_dir() for path in deployed_dirs.values())
    assert normalize_model_identifier(
        loaded_champion.metadata["model_name"]
    ) == normalize_model_identifier(champion_name)
    assert normalize_model_identifier(
        f"  {champion_name.upper().replace('E', 'e')}_  "
    ) == normalize_model_identifier(champion_name)
    assert set(loaded_all.models.keys()) == {"ElasticNet", "TabularResNet"}
    for model_name, restored_candidate in loaded_all.models.items():
        np.testing.assert_allclose(
            restored_candidate.predict(X_test).to_numpy(dtype=np.float64),
            batch_result.best_models[model_name].predict(X_test).to_numpy(
                dtype=np.float64
            ),
            rtol=1e-12,
            atol=1e-12,
        )

    expected_preds = champion_result.champion_model.predict(X_test).to_numpy(
        dtype=np.float64
    )
    restored_preds = loaded_champion.model.predict(X_test).to_numpy(dtype=np.float64)
    np.testing.assert_allclose(restored_preds, expected_preds, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        loaded_champion.test_predictions["prediction"].to_numpy(dtype=np.float64),
        expected_preds,
        rtol=1e-12,
        atol=1e-12,
    )
    pd.testing.assert_index_equal(loaded_champion.shap_values.index, X_test.index)
    np.testing.assert_allclose(
        loaded_champion.shap_values.to_numpy(dtype=np.float64),
        shap_result.shap_values,
        rtol=1e-12,
        atol=1e-12,
    )
    for fig_artifact_key in (
        "eval_dumbbell",
        "eval_underwater",
        "xai_global_summary",
        "xai_interaction",
        "xai_waterfall",
        "xai_rolling",
        "xai_risk_policy",
    ):
        assert loaded_champion.artifact_paths[fig_artifact_key].is_file()

    # 5. MLflowTracker 전 생애주기(Run·메트릭·태그·아티팩트·Model Registry v1) 및 로깅·CWD 무오염
    assert set(tracker.run_id_map.keys()) == {"ElasticNet", "TabularResNet"}
    champ_run_id = tracker.run_id_map[champion_name]
    champ_run = tracker.client.get_run(champ_run_id)
    assert champ_run.data.tags["is_champion"] == "True"
    assert champ_run.data.tags["model_tier"] == "champion"
    assert champ_run.data.tags["serving_status"] == "READY_TO_SERVE"
    assert champ_run.data.tags["top_shap_feature"] == shap_result.top_features[0]
    assert (
        champ_run.data.tags["selection_source"]
        == batch_result.results[champion_name].selection_source
    )
    assert champ_run.data.metrics["hpo_best_score"] == pytest.approx(
        batch_result.results[champion_name].best_score
    )
    assert champ_run.data.metrics["hpo_dsr"] == pytest.approx(
        batch_result.results[champion_name].dsr
    )
    assert champ_run.data.metrics["test_mda"] == pytest.approx(
        float(champion_result.evaluation_results[champion_name].metrics[EvaluationMetric.MDA])
    )
    assert champ_run.data.metrics["test_rmse"] == pytest.approx(
        float(champion_result.evaluation_results[champion_name].metrics[EvaluationMetric.RMSE])
    )
    assert champ_run.data.metrics["test_mae"] == pytest.approx(
        float(champion_result.evaluation_results[champion_name].metrics[EvaluationMetric.MAE])
    )
    assert champ_run.data.metrics["single_sample_latency_ms"] == pytest.approx(0.75)
    assert any(key.startswith("cv_") for key in champ_run.data.metrics)

    challenger_name = next(name for name in ordered_model_names if name != champion_name)
    challenger_run = tracker.client.get_run(tracker.run_id_map[challenger_name])
    assert challenger_run.data.tags["is_champion"] == "False"
    assert challenger_run.data.tags["model_tier"] == "challenger"

    root_artifact_paths = {
        item.path for item in tracker.client.list_artifacts(champ_run_id)
    }
    assert {"figures", "reports", "xai", "model"}.issubset(root_artifact_paths)
    report_files = {
        item.path for item in tracker.client.list_artifacts(champ_run_id, "reports")
    }
    assert {
        "reports/model_benchmark_comparison.csv",
        "reports/champion_model_deployment_spec.csv",
    }.issubset(report_files)
    xai_files = {
        item.path for item in tracker.client.list_artifacts(champ_run_id, "xai")
    }
    assert {
        "xai/shap_feature_importance_ranking.csv",
        "xai/shap_importance_dependence.png",
        "xai/shap_factor_distribution.png",
    }.issubset(xai_files)
    model_files = {
        item.path for item in tracker.client.list_artifacts(champ_run_id, "model")
    }
    assert any(path.endswith(".pkl") for path in model_files)

    registered_versions = tracker.client.search_model_versions(
        f"name='{registry_model_name}'"
    )
    assert len(registered_versions) == 1
    assert str(registered_versions[0].version) == "1"
    assert registered_versions[0].run_id == champ_run_id

    assert logging.root.manager.disable == logging.NOTSET
    assert list(tmp_path.glob("*.csv")) == []


# ==============================================================================
# Flow 2. [경량 ETL(D-12) 격리 -> SSOT·Gate·OverfitValidator·evaluate_ensemble 양방향 무순환 · OverfitService 차단]
# ==============================================================================
def test_flow2_cross_package_etl_isolation_and_bidirectional_acyclic_wiring() -> None:
    """클린 서브프로세스 2회(정순·역순)로 ETL 경량 격리, 양방향 교차 연동 및 OverfitService 폐기를 검증한다."""
    # 준비 (Arrange) — 워크스페이스 루트/core 경로 및 정순·역순 클린 서브프로세스 프로브 스크립트 구성
    core_dir = Path(__file__).resolve().parents[3]
    workspace_root = core_dir.parent
    subprocess_env = {
        **os.environ,
        "PYTHONPATH": f"{workspace_root}{os.pathsep}{core_dir}",
    }

    shared_runtime_helpers = """
def _run_etl_stability(stability_mod):
    import numpy as np
    import pandas as pd
    from src.dataset.walk_forward_splitter import WalkForwardSplitter

    rng = np.random.default_rng(101)
    n_obs = 90
    dates = pd.bdate_range("2024-01-02", periods=n_obs)
    f_strong = rng.normal(0.0, 1.0, size=n_obs)
    f_noise = rng.normal(0.0, 1.0, size=n_obs)
    y = pd.Series(
        0.04 * f_strong + rng.normal(0.0, 0.01, size=n_obs),
        index=dates,
        name="target_2d",
        dtype=np.float64,
    )
    X = pd.DataFrame(
        {"strong_signal": f_strong, "pure_noise": f_noise},
        index=dates,
        dtype=np.float64,
    )
    splitter = WalkForwardSplitter(n_splits=3, forecast_horizon=2, min_train_ratio=0.45)
    filtered_df, dropped = stability_mod.filter_walk_forward_stability(
        feature_matrix=X,
        target_series=y,
        splitter=splitter,
        minimum_features=1,
        metric="rank_ic",
    )
    return list(filtered_df.columns), list(dropped)

def _run_evaluate_ensemble(eval_fn, overfit_gate):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(202)
    n_oof, n_test = 60, 30
    dates = pd.bdate_range("2024-01-02", periods=n_oof + 2 + n_test)
    signal = rng.normal(0.0, 0.04, size=len(dates))
    y_all = pd.Series(signal + rng.normal(0.0, 0.015, size=len(dates)), index=dates)
    m1 = signal + rng.normal(0.0, 0.012, size=len(dates))
    m2 = 0.85 * signal + rng.normal(0.0, 0.016, size=len(dates))
    preds_all = pd.DataFrame({"ModelA": m1, "ModelB": m2}, index=dates)

    oof_preds = preds_all.iloc[:n_oof].copy()
    y_oof = y_all.iloc[:n_oof].copy()
    test_preds = preds_all.iloc[n_oof + 2:].copy()
    y_test = y_all.iloc[n_oof + 2:].copy()

    opt_pkg = {
        "optimal_weights": {"ModelA": 0.65, "ModelB": 0.35},
        "initial_weights": {"ModelA": 0.50, "ModelB": 0.50},
        "pre_pruning_weights": {"ModelA": 0.65, "ModelB": 0.35},
        "metadata": {"forecast_horizon": 2},
    }
    report = eval_fn(
        optimization_package=opt_pkg,
        oof_predictions=oof_preds,
        y_oof=y_oof,
        test_predictions=test_preds,
        y_test=y_test,
        forecast_horizon=2,
        overfit_gate=overfit_gate,
    )
    return {
        "verdict": str(report["ensemble_verdict"]),
        "has_test_audit": report["test_audit_report"] is not None,
        "has_overfit_diag": report["overfit_diagnostics_table"] is not None,
    }

def _check_removed_overfit_service(overfit_pkg):
    import importlib
    import src.model.optimization as opt_pkg

    overfit_attr_blocked = False
    try:
        getattr(overfit_pkg, "OverfitService")
    except AttributeError:
        overfit_attr_blocked = True

    opt_attr_blocked = False
    try:
        getattr(opt_pkg, "OverfitService")
    except AttributeError:
        opt_attr_blocked = True

    legacy_module_blocked = False
    try:
        importlib.import_module("src.model.optimization.overfit.overfit_service")
    except ModuleNotFoundError:
        legacy_module_blocked = True

    return {
        "overfit_attr_blocked": overfit_attr_blocked,
        "opt_attr_blocked": opt_attr_blocked,
        "legacy_module_blocked": legacy_module_blocked,
    }
"""

    forward_probe_script = (
        "import json, sys\n"
        f"{shared_runtime_helpers}\n"
        "import src.feature.postprocessor.stability as stability\n"
        f"forbidden = {ETL_FORBIDDEN_HEAVY_MODULES!r}\n"
        "loaded_after_import = sorted(\n"
        "    pkg for pkg in forbidden\n"
        "    if pkg in sys.modules or any(m.startswith(pkg + '.') for m in sys.modules)\n"
        ")\n"
        "kept_cols, dropped_cols = _run_etl_stability(stability)\n"
        "loaded_after_etl_run = sorted(\n"
        "    pkg for pkg in forbidden\n"
        "    if pkg in sys.modules or any(m.startswith(pkg + '.') for m in sys.modules)\n"
        ")\n"
        "from src.config import load_config\n"
        "cfg = load_config(env='dev', domains=['model'])\n"
        "from src.model.evaluation.criteria import OverfitGate\n"
        "import src.model.optimization.overfit as overfit_pkg\n"
        "validator = overfit_pkg.OverfitValidator.from_config(cfg.model)\n"
        "gate = OverfitGate()\n"
        "from src.model.evaluation import evaluate_ensemble\n"
        "ensemble_out = _run_evaluate_ensemble(evaluate_ensemble, gate)\n"
        "legacy_checks = _check_removed_overfit_service(overfit_pkg)\n"
        "print(json.dumps({\n"
        "    'loaded_after_import': loaded_after_import,\n"
        "    'loaded_after_etl_run': loaded_after_etl_run,\n"
        "    'kept_cols': kept_cols,\n"
        "    'dropped_cols': dropped_cols,\n"
        "    'max_pbo_match': gate.max_pbo == validator.max_pbo,\n"
        "    'min_dsr_match': gate.min_dsr == validator.min_dsr_probability,\n"
        "    'ensemble_out': ensemble_out,\n"
        "    'legacy_checks': legacy_checks,\n"
        "}))\n"
    )

    reverse_probe_script = (
        "import json\n"
        f"{shared_runtime_helpers}\n"
        "import src.model.optimization.overfit as overfit_pkg\n"
        "from src.model.evaluation import evaluate_ensemble\n"
        "from src.model.evaluation.criteria import OverfitGate\n"
        "import src.feature.postprocessor.stability as stability\n"
        "from src.config import load_config\n"
        "cfg = load_config(env='dev', domains=['model'])\n"
        "validator = overfit_pkg.OverfitValidator.from_config(cfg.model)\n"
        "gate = OverfitGate()\n"
        "ensemble_out = _run_evaluate_ensemble(evaluate_ensemble, gate)\n"
        "kept_cols, dropped_cols = _run_etl_stability(stability)\n"
        "legacy_checks = _check_removed_overfit_service(overfit_pkg)\n"
        "print(json.dumps({\n"
        "    'kept_cols': kept_cols,\n"
        "    'dropped_cols': dropped_cols,\n"
        "    'max_pbo_match': gate.max_pbo == validator.max_pbo,\n"
        "    'min_dsr_match': gate.min_dsr == validator.min_dsr_probability,\n"
        "    'ensemble_out': ensemble_out,\n"
        "    'legacy_checks': legacy_checks,\n"
        "}))\n"
    )

    # 실행 (Act) — 정순·역순 클린 서브프로세스 실행
    forward_proc = subprocess.run(
        [sys.executable, "-P", "-c", forward_probe_script],
        env=subprocess_env,
        cwd=str(workspace_root),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    reverse_proc = subprocess.run(
        [sys.executable, "-P", "-c", reverse_probe_script],
        env=subprocess_env,
        cwd=str(workspace_root),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    # 검증 (Assert) — D-12 무거운 의존성 0건 격리, 양방향 비순환 교차 실행 정합성 및 OverfitService 차단 확인
    assert forward_proc.returncode == 0, (
        f"정순 서브프로세스 실패:\nSTDOUT:\n{forward_proc.stdout}\nSTDERR:\n{forward_proc.stderr}"
    )
    assert reverse_proc.returncode == 0, (
        f"역순 서브프로세스 실패:\nSTDOUT:\n{reverse_proc.stdout}\nSTDERR:\n{reverse_proc.stderr}"
    )

    forward_payload = json.loads(forward_proc.stdout.strip().splitlines()[-1])
    reverse_payload = json.loads(reverse_proc.stdout.strip().splitlines()[-1])

    assert forward_payload["loaded_after_import"] == []
    assert forward_payload["loaded_after_etl_run"] == []

    for payload in (forward_payload, reverse_payload):
        assert "strong_signal" in payload["kept_cols"]
        assert payload["max_pbo_match"] is True
        assert payload["min_dsr_match"] is True
        assert payload["ensemble_out"]["verdict"] in {"QUALIFIED", "DISQUALIFIED"}
        assert payload["ensemble_out"]["has_test_audit"] is True
        assert payload["ensemble_out"]["has_overfit_diag"] is True
        assert payload["legacy_checks"] == {
            "overfit_attr_blocked": True,
            "opt_attr_blocked": True,
            "legacy_module_blocked": True,
        }


# ==============================================================================
# Flow 3. [잡음/소표본 Post-HPO 폴백 -> MLflow(pbo=None·로깅 유지) -> qualified Fail-Closed & champion 복원]
# ==============================================================================
def test_flow3_overfit_fallback_to_mlflow_and_deployment_qualified_fail_closed(
    _isolate_mlflow_and_runtime: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """과적합 폴백 결과의 MLflow 기록(hpo_pbo 미기록·INFO 로깅 유지)과 qualified Fail-Closed 전파를 검증한다."""
    # 준비 (Arrange) — 잡음/소표본 시계열, 엄격 DSR WalkForwardOptimizer, 엄격 게이트 ChampionModelSelector 준비
    from src.dataset.walk_forward_splitter import WalkForwardSplitter
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.deployment import deploy_single_model, load_single_model
    from src.model.evaluation import (
        ChampionModelSelector,
        FinanceGate,
        MLValidityGate,
        ModelEvaluator,
        StatisticalGate,
    )
    from src.model.optimization import (
        OverfitValidator,
        SingleOptimizationResult,
        WalkForwardOptimizer,
    )
    from src.model.tracker.mlflow_tracker import MLflowTracker
    from src.model.xai import ShapExplainer

    tmp_path = _isolate_mlflow_and_runtime
    monkeypatch.chdir(tmp_path)

    X_train, y_train, X_test, y_test = _build_pure_noise_panel(
        seed=777,
        n_train=72,
        purged_gap=2,
        n_test=36,
    )
    splitter = WalkForwardSplitter(
        n_splits=3,
        forecast_horizon=2,
        min_train_ratio=0.45,
    )
    noise_search_space: dict[str, dict[str, Any]] = {
        "alpha": {"type": "float", "low": 1e-3, "high": 0.05, "log": True},
        "l1_ratio": {"type": "float", "low": 0.1, "high": 0.9, "step": 0.2},
    }
    wfo = WalkForwardOptimizer(
        model_class=ElasticNetRegressor,
        search_space=noise_search_space,
        splitter=splitter,
        model_name="ElasticNet",
        n_trials=3,
        patience=3,
        pruning=False,
        random_state=42,
        min_dsr_probability=0.95,
        bootstrap_block_size=8,
        post_hpo_n_bootstraps=12,
        fallback_to_default=True,
        enable_pbo_auto_retry=False,
    )

    strict_selector = ChampionModelSelector(
        ml_validity_gate=MLValidityGate(min_mda=0.95, max_rmse_ratio=0.50),
        finance_gate=FinanceGate(min_sharpe=5.0, min_sortino=5.0, max_mdd=0.05),
        statistical_gate=StatisticalGate(
            min_factor_tstat=5.0,
            min_holdout_factor_tstat=5.0,
        ),
        evaluator=ModelEvaluator(holding_period=2),
        allow_fallback=True,
    )

    # 실행 (Act) — 1) Post-HPO 폴백 유도 -> 2) MLflow 기록 & INFO 로깅 확인 -> 3) 폴백 배포 -> 4) qualified 차단 vs champion 복원
    hpo_result = wfo.optimize(X_train=X_train, y_train=y_train)

    tracker = MLflowTracker(experiment_name="Test_Overfit_Fallback_FailClosed")
    probe_logger = logging.getLogger("assetmind.test.flow3_info_probe")
    with caplog.at_level(logging.INFO, logger="assetmind.test.flow3_info_probe"):
        run_id = tracker.log_hpo_result(
            model_name="ElasticNet",
            result_dto=hpo_result,
        )
        probe_logger.info("mlflow_global_logging_preserved_sentinel")

    champion_result = strict_selector.select_champion(
        models={"ElasticNet": hpo_result.best_model},
        X_test=X_test,
        y_test=y_test,
        optimization_results={"ElasticNet": hpo_result},
    )
    shap_result = ShapExplainer(
        maximum_background_samples=16,
        random_state=42,
        rolling_window_size=5,
    ).explain(
        model=champion_result.champion_model,
        training_features=X_train,
        evaluation_features=X_test,
        evaluation_targets=y_test,
        compute_interaction=False,
        model_name="ElasticNet",
        auto_detect_events=False,
        auto_detect_policy=False,
        auto_detect_regime=False,
    )

    artifact_root = tmp_path / "artifacts"
    deploy_single_model(
        champion_result=champion_result,
        shap_result=shap_result,
        X_test=X_test,
        y_test=y_test,
        artifact_root=artifact_root,
    )
    with pytest.raises(ValueError, match="qualified_models") as qualified_exc_info:
        load_single_model(model="qualified", artifact_root=artifact_root)

    restored_champion = load_single_model(
        model="champion",
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — OverfitValidator 바인딩, Post-HPO 폴백(pbo=None), MLflow 무오류·로깅 보존, qualified Fail-Closed & champion 복원
    assert isinstance(wfo.overfit_validator, OverfitValidator)
    assert wfo.min_dsr_probability == pytest.approx(
        wfo.overfit_validator.min_dsr_probability
    )
    assert wfo.max_pbo == pytest.approx(wfo.overfit_validator.max_pbo)

    assert isinstance(hpo_result, SingleOptimizationResult)
    assert hpo_result.selection_source == "regularized_baseline"
    assert hpo_result.pbo is None
    assert hpo_result.selected_trial_number is None

    logged_run = tracker.client.get_run(run_id)
    assert "hpo_pbo" not in logged_run.data.metrics
    assert logged_run.data.tags["selection_source"] == hpo_result.selection_source
    assert "hpo_best_score" in logged_run.data.metrics
    assert math.isfinite(logged_run.data.metrics["hpo_best_score"])
    assert "hpo_dsr" in logged_run.data.metrics
    assert math.isfinite(logged_run.data.metrics["hpo_dsr"])
    assert logging.root.manager.disable == logging.NOTSET
    assert "mlflow_global_logging_preserved_sentinel" in caplog.text

    assert champion_result.is_fallback is True
    assert champion_result.qualified_model_names == ()
    assert str(champion_result.audit_report.loc["ElasticNet", "final_verdict"]) == (
        "DISQUALIFIED"
    )

    assert "qualified_models" in str(qualified_exc_info.value)
    assert restored_champion.qualified_model_names == ()
    assert restored_champion.metadata["is_fallback"] is True
    assert restored_champion.metadata["qualified_models"] == []
    np.testing.assert_allclose(
        restored_champion.model.predict(X_test).to_numpy(dtype=np.float64),
        champion_result.champion_model.predict(X_test).to_numpy(dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    assert list(tmp_path.glob("*.csv")) == []
