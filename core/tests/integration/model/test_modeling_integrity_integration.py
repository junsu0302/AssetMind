"""모델링 무결성 강화(modeling_integrity_hardening) 3대 핵심 End-to-End 실제 연결(Real Wiring) 통합 테스트."""

from __future__ import annotations

import ast
import importlib
import json
import math
import random
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd
import pytest

from src.config import find_project_root, load_config
from src.model.core.base.abstract_regressor import AbstractRegressor
from src.model.evaluation.schema import EvaluationMetric

if TYPE_CHECKING:
    from src.model.core.base.abstract_dl_regressor import AbstractDLRegressor

# macOS ARM64 환경에서 torch가 xgboost보다 먼저 로드될 때 발생하는 dual-libomp SIGSEGV(139)를
# 원천 차단하기 위해 torch 지연 임포트 이전에 xgboost를 선행 초기화한다.
importlib.import_module("xgboost")


# ==============================================================================
# Constants & Shared Deterministic Test Helpers
# ==============================================================================
FIVE_GATE_PASS_COLUMNS: tuple[str, ...] = (
    "ml_gate_pass",
    "factor_gate_pass",
    "finance_gate_pass",
    "stat_gate_pass",
    "overfit_gate_pass",
)
DM_SUMMARY_REPORT_ROW: str = "DM Test vs Zero (진단)"


@pytest.fixture
def _isolate_slow_model_runtime() -> Iterator[None]:
    """무거운(@pytest.mark.slow) 모델 통합 테스트의 Optuna 로깅 및 PyTorch 스레드 수를 격리·원복한다."""
    import optuna
    import torch

    original_verbosity = optuna.logging.get_verbosity()
    original_num_threads = torch.get_num_threads()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # macOS ARM64 dual-libomp 환경에서 XGBoost(libomp)와 PyTorch 다중 스레드 OpenMP 충돌(SIGSEGV)을 차단
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original_num_threads)
        optuna.logging.set_verbosity(original_verbosity)


def _build_return_panel(
    *,
    seed: int,
    n_train: int,
    purged_gap: int,
    n_test: int,
    signal_scale: float = 1.0,
    noise_base: float = 0.042,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """현실적 수익률 스케일과 Purged Gap이 보장된 결정론적 합성 시계열 패널을 생성한다."""
    rng = np.random.default_rng(seed)
    total_rows = n_train + purged_gap + n_test
    dates = pd.bdate_range("2021-01-04", periods=total_rows)

    features = pd.DataFrame(
        {
            "macro_momentum": rng.normal(0.0, 1.0, size=total_rows),
            "yield_spread": rng.normal(0.0, 1.0, size=total_rows),
            "credit_impulse": rng.normal(0.0, 1.0, size=total_rows),
            "fx_carry": rng.normal(0.0, 1.0, size=total_rows),
        },
        index=dates,
    )

    noise_scale = noise_base + (0.12 * noise_base) * np.sin(
        np.linspace(0.0, 6.0 * np.pi, total_rows)
    )
    signal = signal_scale * (
        0.032 * features["macro_momentum"].to_numpy()
        - 0.026 * features["yield_spread"].to_numpy()
        + 0.020 * features["credit_impulse"].to_numpy()
        + 0.014 * np.tanh(features["fx_carry"].to_numpy())
    )
    target = pd.Series(
        signal + rng.normal(0.0, noise_scale, size=total_rows),
        index=dates,
        name="target_return_5d",
    )

    X_train = features.iloc[:n_train].copy()
    y_train = target.iloc[:n_train].copy()
    test_start = n_train + purged_gap
    X_test = features.iloc[test_start:].copy()
    y_test = target.iloc[test_start:].copy()
    return X_train, y_train, X_test, y_test


class _ConstantPositiveRegressor(AbstractRegressor):
    """상승장 베타 착시 대조를 위해 항상 동일한 양(+)의 상수 수익률을 예측하는 최소 회귀기."""

    def __init__(
        self,
        constant_value: float = 0.05,
        model_name: str = "ConstantPositiveBull",
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=42,
            constant_value=constant_value,
        )
        self.constant_value: float = float(constant_value)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> "_ConstantPositiveRegressor":
        self._validate_train_data(X_train=X_train, y_train=y_train)
        self.feature_names = X_train.columns.tolist()
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        aligned = self._align_predict_features(X_test=X_test)
        preds = np.full(len(aligned), self.constant_value, dtype=np.float64)
        return self._format_prediction_series(predictions=preds, index=aligned.index)


class _NonFiniteContaminatedRegressor(AbstractRegressor):
    """비유한(NaN) 오염 예측에 대한 Fail-Closed 차단을 검증하는 최소 회귀기."""

    def __init__(self, model_name: str = "NonFiniteContaminated") -> None:
        super().__init__(model_name=model_name, random_state=42)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> "_NonFiniteContaminatedRegressor":
        self._validate_train_data(X_train=X_train, y_train=y_train)
        self.feature_names = X_train.columns.tolist()
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        aligned = self._align_predict_features(X_test=X_test)
        preds = np.full(len(aligned), np.nan, dtype=np.float64)
        return self._format_prediction_series(predictions=preds, index=aligned.index)


def _strip_ipython_magics(cell_source: str) -> str:
    """IPython 셀 소스에서 셸 이스케이프(!)와 라인 매직(%)만 제거해 순수 Python 소스를 반환한다."""
    return "\n".join(
        line
        for line in cell_source.splitlines()
        if not line.lstrip().startswith(("!", "%"))
    )


def _collect_notebook_ssot_calls(trees: list[ast.Module]) -> dict[str, bool]:
    """파싱된 노트북 코드 셀 AST 전체에서 핵심 SSOT 진입 호출 존재 여부를 구조적으로 판별한다."""
    found: dict[str, bool] = {
        "load_config": False,
        "ModelOptimizer.from_config": False,
        "ChampionModelSelector.from_config": False,
        'load_single_model(model="qualified")': False,
    }
    for tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "load_config":
                found["load_config"] = True
            elif (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "ModelOptimizer"
                and func.attr == "from_config"
            ):
                found["ModelOptimizer.from_config"] = True
            elif (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "ChampionModelSelector"
                and func.attr == "from_config"
            ):
                found["ChampionModelSelector.from_config"] = True
            elif isinstance(func, ast.Name) and func.id == "load_single_model":
                for kw in node.keywords:
                    if (
                        kw.arg == "model"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value == "qualified"
                    ):
                        found['load_single_model(model="qualified")'] = True
    return found


# ==============================================================================
# Flow 1. [ML/GBDT SSOT HPO · Purged Inner Val Refit · 베타 중립 DM · 배포 왕복]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_slow_model_runtime")
def test_flow1_ml_gbdt_hpo_purged_inner_val_beta_neutral_dm_and_deploy_roundtrip(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — SSOT 기본값 및 경량 override 로드, 3종 ML 탐색 공간(early_stopping_rounds 포함) 구성
    from src.model.core.ml.catboost_regressor import CatBoostRegressor
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.core.ml.xgboost_regressor import XGBoostRegressor
    from src.model.deployment.single_model_deployer import deploy_single_model
    from src.model.deployment.single_model_loader import load_single_model
    from src.model.evaluation import metrics
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.optimization.model_optimizer import ModelOptimizer
    from src.model.optimization.search_space import get_regularized_baseline_params
    from src.model.xai.shap_explainer import ShapExplainer

    default_ssot_cfg = load_config(env="dev", domains=["model"])
    assert default_ssot_cfg.model is not None

    cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            "model.optimization.cv.n_splits": 3,
            "model.optimization.cv.forecast_horizon": 5,
            "model.optimization.cv.min_train_ratio": 0.45,
            "model.optimization.hpo.n_trials": 3,
            "model.optimization.hpo.patience": 3,
            "model.validation.pbo.n_subblocks": 6,
            "model.validation.bootstrap.block_size": 10,
            "model.validation.bootstrap.post_hpo_n_bootstraps": 15,
            "model.validation.post_hpo.top_k_candidates": 3,
        },
    )
    assert cfg.model is not None

    X_train, y_train, X_test, y_test = _build_return_panel(
        seed=2026,
        n_train=480,
        purged_gap=20,
        n_test=180,
        signal_scale=1.0,
        noise_base=0.042,
    )

    ml_search_spaces: dict[str, dict[str, dict[str, Any]]] = {
        "CatBoost": {
            "iterations": {"type": "int", "low": 20, "high": 40, "step": 10},
            "depth": {"type": "int", "low": 2, "high": 4, "step": 1},
            "learning_rate": {"type": "float", "low": 0.05, "high": 0.15, "log": True},
            "l2_leaf_reg": {"type": "float", "low": 1.0, "high": 6.0, "log": True},
            "early_stopping_rounds": {"type": "categorical", "choices": [5]},
            "thread_count": {"type": "categorical", "choices": [1]},
        },
        "XGBoost": {
            "n_estimators": {"type": "int", "low": 20, "high": 40, "step": 10},
            "max_depth": {"type": "int", "low": 2, "high": 4, "step": 1},
            "learning_rate": {"type": "float", "low": 0.05, "high": 0.15, "log": True},
            "subsample": {"type": "float", "low": 0.7, "high": 1.0, "step": 0.15},
            "colsample_bytree": {"type": "float", "low": 0.7, "high": 1.0, "step": 0.15},
            "early_stopping_rounds": {"type": "categorical", "choices": [5]},
            "n_jobs": {"type": "categorical", "choices": [1]},
        },
        "ElasticNet": {
            "alpha": {"type": "float", "low": 1e-4, "high": 1e-1, "log": True},
            "l1_ratio": {"type": "float", "low": 0.1, "high": 0.9, "step": 0.2},
        },
    }
    model_registry = {
        "CatBoost": CatBoostRegressor,
        "XGBoost": XGBoostRegressor,
        "ElasticNet": ElasticNetRegressor,
    }
    artifact_root = tmp_path / "ml_artifacts"

    # 실행 (Act) — ModelOptimizer.from_config -> ChampionModelSelector.from_config -> ShapExplainer -> deploy/load 왕복
    optimizer = ModelOptimizer.from_config(
        model_config=cfg.model,
        search_spaces=ml_search_spaces,
    )
    batch_result = optimizer.optimize_all(
        X_train=X_train,
        y_train=y_train,
        model_registry=model_registry,
    )

    selector = ChampionModelSelector.from_config(cfg.model)
    champion_result = selector.select_champion(
        models=batch_result.best_models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=batch_result.results,
    )

    shap_result = ShapExplainer(
        maximum_background_samples=15,
        random_state=42,
        rolling_window_size=5,
    ).explain(
        model=champion_result.champion_model,
        training_features=X_train,
        evaluation_features=X_test,
        evaluation_targets=y_test,
        compute_interaction=False,
        model_name=champion_result.champion_model_name,
        auto_detect_events=False,
    )

    deploy_single_model(
        champion_result=champion_result,
        shap_result=shap_result,
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=batch_result,
        artifact_root=artifact_root,
    )
    loaded_qualified = load_single_model(
        model="qualified",
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — SSOT·Purged Inner Val Refit·OOF pred_std_ 동결·DM 진단 일치·qualified 배포 왕복 추론 일치
    assert default_ssot_cfg.model.validation.bootstrap.post_hpo_n_bootstraps == 200
    assert default_ssot_cfg.model.evaluation.champion_fallback.allow_fallback is False
    assert default_ssot_cfg.model.evaluation.overfit_gate.max_score_lower_bound is None
    assert cfg.model.validation.bootstrap.post_hpo_n_bootstraps == 15
    assert optimizer.evaluator.holding_period == 5
    assert optimizer.evaluator.beta_neutral_tstat is True
    assert selector.evaluator.holding_period == 5
    assert selector.evaluator.beta_neutral_tstat is True

    assert set(batch_result.results.keys()) == {"CatBoost", "XGBoost", "ElasticNet"}
    for model_name, single_res in batch_result.results.items():
        assert single_res.oof_predictions is not None
        assert single_res.y_oof is not None
        assert single_res.oof_predictions.index.max() < X_test.index.min()

        assert np.isfinite(single_res.raw_cv_score) and single_res.raw_cv_score > 0.0
        expected_raw_cv_mean = float(
            single_res.fold_stability_df.loc["Composite Score", "Mean (μ)"]
        )
        assert single_res.raw_cv_score == pytest.approx(expected_raw_cv_mean)
        assert single_res.raw_cv_score >= single_res.best_score - 1e-12
        expected_cv_target_std = float(single_res.y_oof.std(ddof=1))
        assert np.isfinite(single_res.cv_target_std) and single_res.cv_target_std > 0.0
        assert single_res.cv_target_std == pytest.approx(expected_cv_target_std)

        # Full Refit 시 early_stopping_rounds가 best_params 및 최종 모델에서 완전 제거됨
        assert "early_stopping_rounds" not in single_res.best_params
        assert "early_stopping_rounds" not in single_res.best_model.get_params()

        # OOF 예측 표준편차 우선 동결(Look-Ahead Bias 차단) 검증
        expected_oof_std = float(
            np.std(single_res.oof_predictions.to_numpy(dtype=np.float64), ddof=1)
        )
        frozen_pred_std = getattr(single_res.best_model, "pred_std_", None)
        assert frozen_pred_std is not None
        assert np.isfinite(frozen_pred_std) and frozen_pred_std > 0.0
        assert frozen_pred_std == pytest.approx(expected_oof_std)

        if model_name == "CatBoost":
            # 선택 Trial(또는 강정규화 기준선) 초기 iterations 대비 Purged Inner Validation 조기종료 단축 실증
            selected_trial = next(
                (
                    trial
                    for trial in single_res.study.trials
                    if trial.number == single_res.selected_trial_number
                ),
                None,
            )
            initial_iters = (
                int(selected_trial.params["iterations"])
                if selected_trial is not None and "iterations" in selected_trial.params
                else int(
                    get_regularized_baseline_params(
                        search_space=ml_search_spaces["CatBoost"],
                        model_name="CatBoost",
                    )["iterations"]
                )
            )
            refit_iters = int(single_res.best_params["iterations"])
            assert 1 <= refit_iters < initial_iters
            assert int(single_res.best_model.get_params()["iterations"]) == refit_iters
        elif model_name == "XGBoost":
            refit_estimators = int(single_res.best_params["n_estimators"])
            assert 1 <= refit_estimators <= 40
            assert (
                int(single_res.best_model.get_params()["n_estimators"])
                == refit_estimators
            )

    # 소프트 페널티·하방 변동성이 반영된 best_score와 무페널티 원시 raw_cv_score의 실제 분리 검증
    assert any(
        res.raw_cv_score > res.best_score for res in batch_result.results.values()
    )

    # Holdout 5대 게이트 적격 챔피언 선별 및 베타 중립 HAC(ceil(1.5h))·Zero-Skill DM 진단 정합성 검증
    assert champion_result.is_fallback is False
    assert len(champion_result.qualified_model_names) >= 1
    assert champion_result.champion_model_name in champion_result.qualified_model_names
    for q_name in champion_result.qualified_model_names:
        audit_row = champion_result.audit_report.loc[q_name]
        assert audit_row["final_verdict"] == "QUALIFIED"
        for gate_col in FIVE_GATE_PASS_COLUMNS:
            assert bool(audit_row[gate_col]) is True

    champ_eval = champion_result.evaluation_results[
        champion_result.champion_model_name
    ]
    champ_preds = champ_eval.predictions
    champ_pred_std = float(getattr(champion_result.champion_model, "pred_std_"))
    expected_hac_t, expected_hac_p = metrics.newey_west_tstat(
        y_true=y_test,
        y_pred=champ_preds,
        max_lags=math.ceil(1.5 * 5),
        holding_period=5,
        pred_std=champ_pred_std,
        beta_neutral=True,
    )
    assert champ_eval.metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(
        expected_hac_t, rel=1e-12, abs=1e-12
    )
    assert champ_eval.metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(
        expected_hac_p, rel=1e-12, abs=1e-12
    )

    assert champion_result.dm_vs_zero is not None
    dm_stat, dm_p = champion_result.dm_vs_zero
    assert np.isfinite(dm_stat) and np.isfinite(dm_p)
    assert 0.0 <= dm_p <= 1.0

    expected_dm_stat, expected_dm_p = metrics.diebold_mariano_test(
        y_true=y_test,
        y_pred_champion=np.zeros(len(y_test), dtype=np.float64),
        y_pred_challenger=champ_preds,
        loss_metric="squared",
        holding_period=5,
    )
    assert dm_stat == pytest.approx(expected_dm_stat, rel=1e-12, abs=1e-12)
    assert dm_p == pytest.approx(expected_dm_p, rel=1e-12, abs=1e-12)

    summary_report = champion_result.champion_summary_report
    assert DM_SUMMARY_REPORT_ROW in summary_report.index
    dm_report_cell = str(summary_report.loc[DM_SUMMARY_REPORT_ROW, "값 / 수치"])
    assert f"DM={dm_stat:.2f}" in dm_report_cell
    assert f"p={dm_p:.4f}" in dm_report_cell

    # deploy_single_model -> load_single_model(model="qualified", artifact_root=tmp_path) 추론·스케일 왕복 일치
    assert set(loaded_qualified.models.keys()) == set(
        champion_result.qualified_model_names
    )
    assert set(loaded_qualified.qualified_model_names) == set(
        champion_result.qualified_model_names
    )
    for q_name in champion_result.qualified_model_names:
        original_model = batch_result.best_models[q_name]
        restored_model = loaded_qualified.models[q_name]
        np.testing.assert_allclose(
            restored_model.predict(X_test).to_numpy(dtype=np.float64),
            original_model.predict(X_test).to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        assert getattr(restored_model, "pred_std_", None) == pytest.approx(
            getattr(original_model, "pred_std_", None)
        )


# ==============================================================================
# Flow 2. [DL 2종 HPO · RNG 격리 · best_iteration_->max_epochs Refit · 아티팩트 왕복]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_slow_model_runtime")
def test_flow2_dl_regressors_hpo_refit_rng_isolation_holdout_and_artifact_roundtrip(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — SSOT 로드, CPU 초경량 DL 2종 탐색 공간 및 전역 RNG 스냅샷 준비
    import torch

    from src.model.core.dl.dcn_v2_regressor import DCNv2Regressor
    from src.model.core.dl.tabular_resnet_regressor import TabularResNetRegressor
    from src.model.evaluation import metrics
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.optimization.model_optimizer import ModelOptimizer

    cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            "model.optimization.cv.n_splits": 3,
            "model.optimization.cv.forecast_horizon": 5,
            "model.optimization.cv.min_train_ratio": 0.45,
            "model.optimization.hpo.n_trials": 2,
            "model.optimization.hpo.patience": 2,
            "model.validation.pbo.n_subblocks": 6,
            "model.validation.bootstrap.block_size": 10,
            "model.validation.bootstrap.post_hpo_n_bootstraps": 15,
            "model.validation.post_hpo.top_k_candidates": 2,
        },
    )
    assert cfg.model is not None

    X_train, y_train, X_test, y_test = _build_return_panel(
        seed=2026,
        n_train=360,
        purged_gap=20,
        n_test=160,
        signal_scale=1.18,
        noise_base=0.036,
    )

    dl_search_spaces: dict[str, dict[str, dict[str, Any]]] = {
        "TabularResNet": {
            "device": {"type": "categorical", "choices": ["cpu"]},
            "hidden_dim": {"type": "categorical", "choices": [16]},
            "num_blocks": {"type": "categorical", "choices": [1]},
            "batch_size": {"type": "categorical", "choices": [32]},
            "max_epochs": {"type": "categorical", "choices": [6]},
            "early_stopping_patience": {"type": "categorical", "choices": [2]},
            "dropout_rate": {"type": "float", "low": 0.0, "high": 0.1, "step": 0.05},
            "learning_rate": {"type": "float", "low": 0.015, "high": 0.04, "log": True},
            "weight_decay": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True},
        },
        "DCNv2": {
            "device": {"type": "categorical", "choices": ["cpu"]},
            "num_cross_layers": {"type": "categorical", "choices": [1]},
            "deep_hidden_dims": {"type": "categorical", "choices": [(16,)]},
            "batch_size": {"type": "categorical", "choices": [32]},
            "max_epochs": {"type": "categorical", "choices": [6]},
            "early_stopping_patience": {"type": "categorical", "choices": [2]},
            "dropout_rate": {"type": "float", "low": 0.0, "high": 0.1, "step": 0.05},
            "learning_rate": {"type": "float", "low": 0.015, "high": 0.04, "log": True},
            "weight_decay": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True},
        },
    }
    dl_registry: dict[str, type[AbstractDLRegressor]] = {
        "TabularResNet": TabularResNetRegressor,
        "DCNv2": DCNv2Regressor,
    }

    py_rng_before = random.getstate()
    np_rng_before = np.random.get_state()
    torch_rng_before = torch.get_rng_state().clone()

    # 실행 (Act) — 1) DL 2종 HPO·Full Refit  2) Holdout 평가(DM 진단)  3) save_artifact -> load_artifact 왕복
    try:
        optimizer = ModelOptimizer.from_config(
            model_config=cfg.model,
            search_spaces=dl_search_spaces,
        )
        batch_result = optimizer.optimize_all(
            X_train=X_train,
            y_train=y_train,
            model_registry=dl_registry,
        )
        py_rng_after = random.getstate()
        np_rng_after = np.random.get_state()
        torch_rng_after = torch.get_rng_state().clone()
    finally:
        random.setstate(py_rng_before)
        np.random.set_state(np_rng_before)
        torch.set_rng_state(torch_rng_before)

    selector = ChampionModelSelector.from_config(cfg.model)
    champion_result = selector.select_champion(
        models=batch_result.best_models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=batch_result.results,
    )

    # Refit된 각 DL 모델의 체크포인트 직렬화·역직렬화 왕복
    restored_refit_models: dict[str, AbstractDLRegressor] = {}
    for model_name, model_cls in dl_registry.items():
        ckpt_path = tmp_path / f"{model_name.lower()}_refit.pt"
        batch_result.best_models[model_name].save_artifact(str(ckpt_path))
        restored_refit_models[model_name] = model_cls.load_artifact(str(ckpt_path))

    # Purged Inner Validation 조기종료 체크포인트(정수 best_iteration_ + pred_std_) 직렬화 왕복 실증
    val_split_model = TabularResNetRegressor(
        device="cpu",
        random_state=42,
        hidden_dim=16,
        num_blocks=1,
        batch_size=32,
        max_epochs=6,
        early_stopping_patience=2,
        learning_rate=0.025,
        weight_decay=5e-4,
    )
    val_split_model.fit(
        X_train=X_train.iloc[:290],
        y_train=y_train.iloc[:290],
        X_val=X_train.iloc[295:],
        y_val=y_train.iloc[295:],
    )
    val_split_model.pred_std_ = float(
        batch_result.best_models["TabularResNet"].pred_std_
    )
    val_ckpt_path = tmp_path / "tabular_resnet_early_stopped.pt"
    val_split_model.save_artifact(str(val_ckpt_path))
    restored_val_model = TabularResNetRegressor.load_artifact(str(val_ckpt_path))

    # 검증 (Assert) — 전역 RNG 무오염, Huber/Refit/OOF 동결, Holdout QUALIFIED·DM 진단, 체크포인트 왕복 일치
    assert torch.equal(torch_rng_before, torch_rng_after) is True
    assert py_rng_before == py_rng_after
    assert np.array_equal(np_rng_before[1], np_rng_after[1])
    assert np_rng_before[2] == np_rng_after[2]

    assert set(batch_result.results.keys()) == {"TabularResNet", "DCNv2"}
    refit_max_epochs_by_model: dict[str, int] = {}
    for model_name, single_res in batch_result.results.items():
        best_model = single_res.best_model
        assert single_res.oof_predictions is not None
        assert single_res.y_oof is not None
        assert single_res.oof_predictions.index.max() < X_test.index.min()

        # 스케일 적응형 Huber 기본 활성 및 best_iteration_ -> max_epochs Full Refit 검증
        assert best_model.get_params()["loss_function"] == "huber"
        assert best_model.get_params()["huber_delta"] == pytest.approx(1.0)
        refit_max_epochs = int(single_res.best_params["max_epochs"])
        assert 1 <= refit_max_epochs <= 6
        assert int(best_model.get_params()["max_epochs"]) == refit_max_epochs
        refit_max_epochs_by_model[model_name] = refit_max_epochs

        # 실제 학습된 DL 신경망에 대한 AdamW 정규화·편향·1D 가중치 감쇠 분리 검증
        assert best_model.network is not None
        dl_optimizer = best_model._create_optimizer(best_model.network)
        assert isinstance(dl_optimizer, torch.optim.AdamW)
        assert len(dl_optimizer.param_groups) == 2
        expected_weight_decay = float(best_model.get_params()["weight_decay"])
        assert expected_weight_decay > 0.0
        decay_groups = [
            group
            for group in dl_optimizer.param_groups
            if float(group["weight_decay"]) > 0.0
        ]
        no_decay_groups = [
            group
            for group in dl_optimizer.param_groups
            if float(group["weight_decay"]) == 0.0
        ]
        assert len(decay_groups) == 1 and len(no_decay_groups) == 1
        assert len(decay_groups[0]["params"]) > 0
        assert len(no_decay_groups[0]["params"]) > 0
        assert float(decay_groups[0]["weight_decay"]) == pytest.approx(
            expected_weight_decay
        )
        assert float(no_decay_groups[0]["weight_decay"]) == 0.0

        # 파라미터 집합 수준 감쇠 분리 검증: 상호 배타·전체 합집합 일치·Norm/Bias/1D 제외·Linear 2D weight 감쇠
        decay_param_ids = {id(param) for param in decay_groups[0]["params"]}
        no_decay_param_ids = {id(param) for param in no_decay_groups[0]["params"]}
        all_trainable_param_ids = {
            id(param)
            for param in best_model.network.parameters()
            if param.requires_grad
        }
        assert decay_param_ids.isdisjoint(no_decay_param_ids)
        assert (decay_param_ids | no_decay_param_ids) == all_trainable_param_ids

        norm_param_count = 0
        linear_weight_count = 0
        for module in best_model.network.modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.LayerNorm)):
                for norm_param in module.parameters(recurse=False):
                    if norm_param.requires_grad:
                        assert id(norm_param) in no_decay_param_ids
                        norm_param_count += 1
            elif isinstance(module, torch.nn.Linear):
                if module.weight.requires_grad and module.weight.ndim == 2:
                    assert id(module.weight) in decay_param_ids
                    linear_weight_count += 1
        assert norm_param_count > 0
        assert linear_weight_count > 0

        for param_name, param in best_model.network.named_parameters():
            if param.requires_grad and (
                "bias" in param_name.lower() or param.ndim < 2
            ):
                assert id(param) in no_decay_param_ids

        assert np.isfinite(single_res.raw_cv_score) and single_res.raw_cv_score > 0.0
        expected_raw_cv_mean = float(
            single_res.fold_stability_df.loc["Composite Score", "Mean (μ)"]
        )
        assert single_res.raw_cv_score == pytest.approx(expected_raw_cv_mean)
        assert single_res.raw_cv_score >= single_res.best_score - 1e-12
        expected_cv_std = float(single_res.y_oof.std(ddof=1))
        assert np.isfinite(single_res.cv_target_std) and 0.01 < single_res.cv_target_std < 0.25
        assert single_res.cv_target_std == pytest.approx(expected_cv_std)

        expected_oof_std = float(
            np.std(single_res.oof_predictions.to_numpy(dtype=np.float64), ddof=1)
        )
        frozen_pred_std = getattr(best_model, "pred_std_", None)
        assert frozen_pred_std is not None and frozen_pred_std > 0.0
        assert frozen_pred_std == pytest.approx(expected_oof_std)

        # Full Refit 체크포인트 왕복 후 메타데이터(pred_std_, best_iteration_, max_epochs) 및 추론 일치
        restored = restored_refit_models[model_name]
        assert getattr(restored, "pred_std_", None) == pytest.approx(frozen_pred_std)
        assert restored.best_iteration_ == best_model.best_iteration_
        assert int(restored.get_params()["max_epochs"]) == refit_max_epochs
        np.testing.assert_allclose(
            restored.predict(X_test).to_numpy(dtype=np.float64),
            best_model.predict(X_test).to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-6,
        )

    # DL 조기종료 best_iteration_ -> max_epochs 단축 Refit이 실제로 상한(6) 미만으로 작동함을 검증
    assert 1 <= refit_max_epochs_by_model["TabularResNet"] < 6
    assert any(epochs < 6 for epochs in refit_max_epochs_by_model.values())

    # 정수 best_iteration_ + pred_std_ 체크포인트 왕복 일치 검증
    assert isinstance(val_split_model.best_iteration_, int)
    assert 0 <= val_split_model.best_iteration_ < 6
    assert restored_val_model.best_iteration_ == val_split_model.best_iteration_
    assert getattr(restored_val_model, "pred_std_", None) == pytest.approx(
        val_split_model.pred_std_
    )
    np.testing.assert_allclose(
        restored_val_model.predict(X_test).to_numpy(dtype=np.float64),
        val_split_model.predict(X_test).to_numpy(dtype=np.float64),
        rtol=1e-6,
        atol=1e-6,
    )

    # Holdout 5대 게이트 적격 판정 및 Zero-Skill DM 진단 검증
    assert champion_result.is_fallback is False
    assert len(champion_result.qualified_model_names) >= 1
    assert champion_result.champion_model_name in champion_result.qualified_model_names
    assert champion_result.dm_vs_zero is not None
    dm_stat, dm_p = champion_result.dm_vs_zero
    assert np.isfinite(dm_stat) and np.isfinite(dm_p)
    assert 0.0 <= dm_p <= 1.0

    champ_preds = champion_result.evaluation_results[
        champion_result.champion_model_name
    ].predictions
    expected_dm_stat, expected_dm_p = metrics.diebold_mariano_test(
        y_true=y_test,
        y_pred_champion=np.zeros(len(y_test), dtype=np.float64),
        y_pred_challenger=champ_preds,
        loss_metric="squared",
        holding_period=5,
    )
    assert dm_stat == pytest.approx(expected_dm_stat, rel=1e-12, abs=1e-12)
    assert dm_p == pytest.approx(expected_dm_p, rel=1e-12, abs=1e-12)


# ==============================================================================
# Flow 3. [상승장 베타 착시 차단 · 비유한 Fail-Closed · 노트북 AST·SSOT 배선 검증]
# ==============================================================================
def test_flow3_bull_market_beta_illusion_and_non_finite_fail_closed_with_notebook_ssot() -> None:
    # 준비 (Arrange) — 상승장(+0.02 드리프트) 합성 타깃, 상수 양(+) 예측·NaN 오염 후보 및 SSOT 설정·노트북 경로 준비
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.evaluation.model_evaluator import ModelEvaluator

    cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={"model.optimization.cv.forecast_horizon": 5},
    )
    assert cfg.model is not None

    rng = np.random.default_rng(2026)
    n_test = 180
    dates = pd.bdate_range("2023-01-02", periods=n_test)
    X_test = pd.DataFrame(
        {
            "macro_momentum": rng.normal(0.0, 1.0, size=n_test),
            "yield_spread": rng.normal(0.0, 1.0, size=n_test),
        },
        index=dates,
    )
    y_test = pd.Series(
        0.02 + rng.normal(0.0, 0.012, size=n_test),
        index=dates,
        name="target_return_5d",
    )

    const_model = _ConstantPositiveRegressor(constant_value=0.05)
    const_model.fit(X_train=X_test.iloc[:20], y_train=y_test.iloc[:20])

    nan_model = _NonFiniteContaminatedRegressor()
    nan_model.fit(X_train=X_test.iloc[:20], y_train=y_test.iloc[:20])

    candidate_models = {
        "ConstantPositiveBull": const_model,
        "NonFiniteContaminated": nan_model,
    }
    # Tier 5까지 포함한 5대 게이트 전체에서 비유한 오염 후보가 Fail-Closed 차단됨을 동시 검증
    contaminated_opt_results = {
        "ConstantPositiveBull": SimpleNamespace(
            tuned_metrics={
                EvaluationMetric.RMSE: 0.03,
                EvaluationMetric.MDD: 0.05,
            },
            best_score=0.50,
            raw_cv_score=0.50,
            cv_target_std=0.012,
            dsr=0.95,
            pbo=0.10,
            fold_stability_df=None,
        ),
        "NonFiniteContaminated": SimpleNamespace(
            tuned_metrics={
                EvaluationMetric.RMSE: float("nan"),
                EvaluationMetric.MDD: float("nan"),
            },
            best_score=float("nan"),
            raw_cv_score=float("nan"),
            cv_target_std=0.012,
            dsr=float("nan"),
            pbo=float("nan"),
            fold_stability_df=None,
        ),
    }

    project_root = find_project_root()
    assert project_root is not None
    notebook_path = project_root / "core" / "notebooks" / "get_best_single_model.ipynb"
    assert notebook_path.is_file()

    # 실행 (Act) — 1) 비베타중립 대조 평가  2) SSOT 베타중립 평가 및 Fail-Closed ValueError 전파  3) 노트북 AST·SSOT 검증
    non_neutral_evaluator = ModelEvaluator(
        holding_period=5,
        beta_neutral_tstat=False,
    )
    non_neutral_const_eval = non_neutral_evaluator.evaluate(
        model=const_model,
        X_test=X_test,
        y_test=y_test,
    )

    selector = ChampionModelSelector.from_config(cfg.model)
    neutral_const_eval = selector.evaluator.evaluate(
        model=const_model,
        X_test=X_test,
        y_test=y_test,
    )

    with pytest.raises(ValueError) as exc_fail_closed:
        selector.select_champion(
            models=candidate_models,
            X_test=X_test,
            y_test=y_test,
            optimization_results=contaminated_opt_results,
        )

    notebook_payload = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [
        cell
        for cell in notebook_payload.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    parsed_trees: list[ast.Module] = [
        ast.parse(_strip_ipython_magics("".join(cell.get("source", []))))
        for cell in code_cells
    ]
    ssot_calls = _collect_notebook_ssot_calls(parsed_trees)

    # 검증 (Assert) — 베타 착시 대조, 베타 중립(t=0, p=1) 및 비유한 Fail-Closed ValueError, 노트북 AST·SSOT 배선 정합성
    # (1) 비베타중립 대조군에서는 상승장 드리프트만으로 유의한 양(+)의 HAC t-stat 착시 발생
    assert non_neutral_const_eval.metrics[EvaluationMetric.FACTOR_T_STAT] >= 1.96
    assert non_neutral_const_eval.metrics[EvaluationMetric.FACTOR_P_VAL] < 0.05

    # (2) SSOT 기본 ChampionModelSelector(beta_neutral_tstat=True, allow_fallback=False)에서는 착시 완전 차단
    assert selector.allow_fallback is False
    assert selector.evaluator.holding_period == 5
    assert selector.evaluator.beta_neutral_tstat is True
    assert neutral_const_eval.metrics[EvaluationMetric.FACTOR_T_STAT] == pytest.approx(0.0)
    assert neutral_const_eval.metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(1.0)

    # (3) 상수 양(+) 예측 후보와 비유한 오염 후보 개별 행 기준 전수 탈락 및 Fail-Closed ValueError 전파
    error_lines = str(exc_fail_closed.value).splitlines()
    const_rows = [line for line in error_lines if "ConstantPositiveBull" in line]
    nan_rows = [line for line in error_lines if "NonFiniteContaminated" in line]
    assert len(const_rows) == 1
    assert "DISQUALIFIED" in const_rows[0]
    assert "Factor t-stat 유의성 미달" in const_rows[0]
    assert len(nan_rows) == 1
    assert "DISQUALIFIED" in nan_rows[0]
    assert "비유한 값" in nan_rows[0]

    # (4) get_best_single_model.ipynb 전 코드 셀 AST 구문 무결성 및 4대 SSOT 팩토리 호출 배선 검증
    assert len(parsed_trees) > 0
    for symbol_label, is_present in ssot_calls.items():
        assert is_present is True, f"노트북에 SSOT 진입 호출 누락: {symbol_label}"
