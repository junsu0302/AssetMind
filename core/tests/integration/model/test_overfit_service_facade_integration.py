"""OverfitValidator 무상태 파사드 및 전 계층 호출부 실제 연결(Real Wiring) 핵심 흐름 통합 테스트."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from pydantic import ValidationError

from src.config import find_project_root, load_config

if TYPE_CHECKING:
    import pandas as pd
    from src.model.xai.shap_schema import ShapResult

# ==============================================================================
# Constants & Compact Deterministic Fixtures
# ==============================================================================
HEAVY_ML_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "optuna",
    "torch",
    "sklearn",
    "xgboost",
    "catboost",
)
FIVE_GATE_PASS_COLUMNS: tuple[str, ...] = (
    "ml_gate_pass",
    "factor_gate_pass",
    "finance_gate_pass",
    "stat_gate_pass",
    "overfit_gate_pass",
)


@pytest.fixture
def _isolate_optuna_logging_verbosity() -> Iterator[None]:
    """무거운(@pytest.mark.slow) 통합 테스트 실행 중 Optuna 로깅 레벨을 격리하고 종료 시 원복한다."""
    # macOS ARM64 환경에서 ModelOptimizer의 torch 로드 시 dual-libomp 충돌을 방지하기 위해 xgboost를 선행 초기화한다.
    importlib.import_module("xgboost")
    import optuna

    original_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        yield
    finally:
        optuna.logging.set_verbosity(original_verbosity)


def _compact_search_spaces() -> dict[str, dict[str, dict[str, Any]]]:
    """경량 ML 2종(ElasticNet·RandomForest)용 결정론적 소형 탐색 공간을 반환한다."""
    return {
        "ElasticNet": {
            "alpha": {"type": "float", "low": 0.01, "high": 1.20, "log": True},
            "l1_ratio": {"type": "float", "low": 0.05, "high": 0.95, "step": 0.15},
        },
        "RandomForest": {
            "n_estimators": {"type": "int", "low": 12, "high": 24, "step": 4},
            "max_depth": {"type": "int", "low": 2, "high": 5, "step": 1},
            "min_samples_split": {"type": "int", "low": 6, "high": 14, "step": 4},
            "min_samples_leaf": {"type": "int", "low": 3, "high": 9, "step": 3},
            "max_features": {"type": "float", "low": 0.6, "high": 1.0, "step": 0.2},
        },
    }


def _build_compact_signal_panel(
    *,
    seed: int = 101,
    n_train: int = 216,
    purged_gap: int = 5,
    n_test: int = 96,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """L1/L2 상한 포화 동률을 방지하면서도 5대 게이트를 충족하는 결정론적 소형 합성 시계열 패널을 생성한다."""
    import numpy as np
    import pandas as pd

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

    noise_scale = 1.25 + 0.35 * np.sin(np.linspace(0.0, 5.0 * np.pi, total_rows))
    signal = (
        0.52 * features["macro_momentum"].to_numpy()
        - 0.42 * features["yield_spread"].to_numpy()
        + 0.32 * features["credit_impulse"].to_numpy()
        + 0.22 * np.tanh(features["fx_carry"].to_numpy())
    )
    target = pd.Series(
        signal + rng.normal(0.0, noise_scale, size=total_rows),
        index=dates,
        name="target_return_3d",
        dtype=np.float64,
    )

    X_train = features.iloc[:n_train].copy()
    y_train = target.iloc[:n_train].copy()
    test_start = n_train + purged_gap
    X_test = features.iloc[test_start:].copy()
    y_test = target.iloc[test_start:].copy()
    return X_train, y_train, X_test, y_test


def _build_lightweight_shap_result(
    *,
    model_name: str,
    model: Any,
    X_test: pd.DataFrame,
    background_samples_count: int,
) -> ShapResult:
    """무거운 SHAP 백엔드 호출 없이 가산성 공리를 정확히 충족하는 실 ShapResult DTO를 생성한다."""
    import numpy as np
    from src.model.xai.shap_schema import create_shap_result

    raw_preds = np.asarray(model.predict(X_test), dtype=np.float64)
    base_value = float(np.mean(raw_preds))
    centered = raw_preds - base_value
    feature_count = X_test.shape[1]
    shap_matrix = np.repeat(
        (centered / float(feature_count))[:, np.newaxis],
        repeats=feature_count,
        axis=1,
    )
    return create_shap_result(
        model_name=model_name,
        feature_names=X_test.columns.tolist(),
        evaluation_index=X_test.index,
        shap_values=shap_matrix,
        base_value=base_value,
        raw_predictions=raw_preds,
        background_samples_count=background_samples_count,
    )


def _generate_decay_weighted_oof(
    *,
    models: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    splitter: Any,
    half_life_days: float,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """compute_decay_sample_weights를 적용해 Walk-Forward OOF 예측·타깃·Fold ID를 생성한다."""
    import numpy as np
    import pandas as pd
    from src.model.optimization.walk_forward_optimizer import (
        compute_decay_sample_weights,
    )

    fold_pred_frames: list[pd.DataFrame] = []
    fold_target_parts: list[pd.Series] = []
    fold_id_parts: list[pd.Series] = []

    for fold_idx, (X_tr_fold, y_tr_fold, X_val_fold, y_val_fold) in enumerate(
        splitter.split_walk_forward(X=X_train, y=y_train), start=1
    ):
        fold_weights = compute_decay_sample_weights(
            n_samples=len(X_tr_fold),
            half_life_days=half_life_days,
        )
        assert float(np.mean(fold_weights)) == pytest.approx(1.0, rel=1e-12, abs=1e-12)
        assert float(fold_weights[0]) < float(fold_weights[-1])

        fold_preds: dict[str, np.ndarray] = {}
        for model_name, base_model in models.items():
            fold_clone = type(base_model)(**base_model.get_params())
            fold_clone.fit(
                X_train=X_tr_fold,
                y_train=y_tr_fold,
                sample_weight=fold_weights,
            )
            fold_preds[model_name] = np.asarray(
                fold_clone.predict(X_test=X_val_fold),
                dtype=np.float64,
            )

        fold_pred_frames.append(
            pd.DataFrame(fold_preds, index=X_val_fold.index, dtype=np.float64)
        )
        fold_target_parts.append(y_val_fold.astype(np.float64))
        fold_id_parts.append(
            pd.Series(
                fold_idx,
                index=X_val_fold.index,
                dtype=np.int64,
                name="fold_id",
            )
        )

    oof_predictions = pd.concat(fold_pred_frames, axis=0)
    y_oof = pd.concat(fold_target_parts, axis=0)
    oof_fold_ids = pd.concat(fold_id_parts, axis=0)
    return oof_predictions, y_oof, oof_fold_ids


# ==============================================================================
# Flow 1. [YAML SSOT -> 단일 HPO/배포/복원 -> 감쇠 가중 OOF -> 앙상블 -> 5대 게이트 E2E]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_optuna_logging_verbosity")
def test_flow1_yaml_ssot_single_deploy_decay_oof_ensemble_and_5gate_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 configs/를 tmp_path에 격리 복제해 비기본 YAML SSOT 및 합성 시계열 구성
    import numpy as np
    import pandas as pd

    from src.dataset.walk_forward_splitter import WalkForwardSplitter
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.core.ml.random_forest_regressor import RandomForestRegressor
    from src.model.deployment.single_model_deployer import deploy_single_model
    from src.model.deployment.single_model_loader import load_single_model
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.evaluation.criteria import build_evaluation_gates
    from src.model.evaluation.ensemble_evaluator import (
        OPTIMIZED_ENSEMBLE_NAME,
        evaluate_ensemble,
    )
    from src.model.optimization.ensemble_optimizer import optimize_ensemble
    from src.model.optimization.model_optimizer import ModelOptimizer
    from src.model.optimization.overfit import OverfitValidator
    from src.model.optimization.walk_forward_optimizer import WalkForwardOptimizer

    expected_min_dsr = 0.76
    expected_max_pbo = 0.56
    expected_warning_pbo = 0.34

    project_root = find_project_root()
    assert project_root is not None
    isolated_configs = tmp_path / "configs"
    shutil.copytree(project_root / "configs", isolated_configs)

    opt_yaml_path = isolated_configs / "model" / "optimization.yaml"
    opt_payload = yaml.safe_load(opt_yaml_path.read_text(encoding="utf-8"))
    opt_payload["model"]["optimization"]["cv"] = {
        "n_splits": 3,
        "forecast_horizon": 3,
        "min_train_ratio": 0.35,
    }
    opt_payload["model"]["optimization"]["hpo"].update(
        {
            "n_trials": 4,
            "patience": 4,
            "n_jobs": 1,
            "pruning": False,
            "random_state": 42,
            "half_life_days": 120.0,
        }
    )
    opt_payload["model"]["optimization"]["ensemble"].update(
        {
            "max_iterations": 10,
            "early_stopping_patience": 6,
            "random_state": 42,
        }
    )
    opt_payload["model"]["optimization"]["pruning"].update(
        {
            "min_surviving_models": 2,
            "min_weight_threshold": 0.02,
            "score_drop_tolerance": 0.0,
        }
    )
    opt_yaml_path.write_text(
        yaml.safe_dump(opt_payload, sort_keys=False),
        encoding="utf-8",
    )

    val_yaml_path = isolated_configs / "model" / "validation.yaml"
    val_payload = yaml.safe_load(val_yaml_path.read_text(encoding="utf-8"))
    val_payload["model"]["validation"]["dsr"]["min_probability"] = expected_min_dsr
    val_payload["model"]["validation"]["pbo"].update(
        {
            "max_pbo": expected_max_pbo,
            "warning_pbo": expected_warning_pbo,
            "n_subblocks": 6,
        }
    )
    val_payload["model"]["validation"]["bootstrap"].update(
        {
            "block_size": 10,
            "n_bootstraps": 12,
            "post_hpo_n_bootstraps": 12,
            "method": "mbb",
        }
    )
    val_payload["model"]["validation"]["post_hpo"].update(
        {
            "top_k_candidates": 3,
            "fallback_to_default": True,
            "enable_pbo_auto_retry": True,
        }
    )
    val_yaml_path.write_text(
        yaml.safe_dump(val_payload, sort_keys=False),
        encoding="utf-8",
    )

    monkeypatch.setenv("APP_CONFIG_DIR", str(isolated_configs))
    X_train, y_train, X_test, y_test = _build_compact_signal_panel(
        seed=101,
        n_train=216,
        purged_gap=5,
        n_test=96,
    )
    search_spaces = _compact_search_spaces()
    model_registry = {
        "ElasticNet": ElasticNetRegressor,
        "RandomForest": RandomForestRegressor,
    }
    artifact_root = tmp_path / "artifacts"

    # 실행 (Act) — 비기본 YAML SSOT 로드 -> 단일 HPO/파사드 검증 -> 챔피언 선별/배포/적격 복원 -> 감쇠 OOF -> 앙상블 최적화·5대 게이트 평가
    app_cfg = load_config(env="dev", domains=["model"])
    assert app_cfg.model is not None
    model_config = app_cfg.model

    wfo_probe = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space=search_spaces["ElasticNet"],
        model_config=model_config,
        model_name="ElasticNet",
    )
    batch_result = ModelOptimizer.from_config(
        model_config=model_config,
        search_spaces=search_spaces,
    ).optimize_all(
        X_train=X_train,
        y_train=y_train,
        model_registry=model_registry,
    )
    champion_result = ChampionModelSelector.from_config(model_config).select_champion(
        models=batch_result.best_models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=batch_result.results,
    )

    shap_result = _build_lightweight_shap_result(
        model_name=champion_result.champion_model_name,
        model=champion_result.champion_model,
        X_test=X_test,
        background_samples_count=len(X_train),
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

    cv_cfg = model_config.optimization.cv
    splitter = WalkForwardSplitter(
        n_splits=cv_cfg.n_splits,
        forecast_horizon=cv_cfg.forecast_horizon,
        min_train_ratio=cv_cfg.min_train_ratio,
    )
    oof_predictions, y_oof, oof_fold_ids = _generate_decay_weighted_oof(
        models=loaded_qualified.models,
        X_train=X_train,
        y_train=y_train,
        splitter=splitter,
        half_life_days=model_config.optimization.hpo.half_life_days,
    )
    test_predictions = pd.DataFrame(
        {
            name: np.asarray(model.predict(X_test), dtype=np.float64)
            for name, model in loaded_qualified.models.items()
        },
        index=X_test.index,
        dtype=np.float64,
    )

    opt_pkg = optimize_ensemble(
        base_models=loaded_qualified.models,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        model_config=model_config,
    )
    gates = build_evaluation_gates(model_config.evaluation)
    eval_report = evaluate_ensemble(
        optimization_package=opt_pkg,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        test_predictions=test_predictions,
        y_test=y_test,
        oof_fold_ids=oof_fold_ids,
        forecast_horizon=cv_cfg.forecast_horizon,
        metric_weights=gates["weights"],
        ml_gate=gates["ml_validity_gate"],
        factor_gate=gates["factor_quality_gate"],
        finance_gate=gates["finance_gate"],
        stat_gate=gates["statistical_gate"],
        overfit_gate=gates["overfit_gate"],
    )

    # 검증 (Assert) — 비기본 YAML SSOT 전파, OverfitValidator 바인딩, 적격 풀 복원, 앙상블 PBO·가지치기 및 5대 게이트 정합성
    assert model_config.evaluation.overfit_gate.min_dsr == pytest.approx(expected_min_dsr)
    assert model_config.evaluation.overfit_gate.max_pbo == pytest.approx(expected_max_pbo)
    assert gates["overfit_gate"].min_dsr == pytest.approx(expected_min_dsr)
    assert gates["overfit_gate"].max_pbo == pytest.approx(expected_max_pbo)
    assert wfo_probe.overfit_validator == OverfitValidator.from_config(model_config)

    for model_name, single_res in batch_result.results.items():
        assert single_res.oof_predictions is not None
        assert single_res.y_oof is not None
        assert single_res.oof_predictions.index.equals(single_res.y_oof.index)
        assert single_res.oof_predictions.index.max() < X_test.index.min()
        assert single_res.pbo_report is not None
        assert int(single_res.pbo_report["n_subblocks"]) == 6
        assert float(single_res.pbo_report["max_pbo"]) == pytest.approx(expected_max_pbo)
        assert float(single_res.pbo_report["warning_pbo"]) == pytest.approx(
            expected_warning_pbo
        )
        assert single_res.pbo is not None
        assert 0.0 <= single_res.pbo <= expected_max_pbo
        assert single_res.dsr_report is not None
        assert 0.0 <= single_res.dsr <= 1.0
        assert single_res.bootstrap_report is not None
        assert single_res.bootstrap_report["is_overfit"] is False
        assert len(single_res.bootstrap_report["oob_scores"]) == 12
        assert model_name in batch_result.best_models

    assert champion_result.is_fallback is False
    assert set(champion_result.qualified_model_names) == {
        "ElasticNet",
        "RandomForest",
    }
    assert set(loaded_qualified.models.keys()) == set(
        champion_result.qualified_model_names
    )
    for model_name, restored_model in loaded_qualified.models.items():
        np.testing.assert_allclose(
            np.asarray(restored_model.predict(X_test), dtype=np.float64),
            np.asarray(
                batch_result.best_models[model_name].predict(X_test),
                dtype=np.float64,
            ),
            rtol=1e-12,
            atol=1e-12,
        )

    assert oof_predictions.index.max() < X_test.index.min()
    assert opt_pkg["pbo_report"] is not None
    assert int(opt_pkg["pbo_report"]["n_subblocks"]) == 6
    assert float(opt_pkg["pbo_report"]["max_pbo"]) == pytest.approx(expected_max_pbo)
    assert float(opt_pkg["pbo_report"]["warning_pbo"]) == pytest.approx(
        expected_warning_pbo
    )
    assert float(opt_pkg["metadata"]["pbo"]) == pytest.approx(
        float(opt_pkg["pbo_report"]["pbo"])
    )
    assert sum(opt_pkg["optimal_weights"].values()) == pytest.approx(1.0)
    assert (
        len(opt_pkg["active_models"])
        >= model_config.optimization.pruning.min_surviving_models
    )
    assert set(opt_pkg["active_models"]) | set(opt_pkg["dropped_models"]) == set(
        loaded_qualified.models.keys()
    )
    assert {
        "pruned_weights",
        "threshold_pruning",
        "backward_elimination_history",
        "updated_trial_sharpes",
    }.issubset(opt_pkg["pruning_summary"].keys())

    test_audit = eval_report["test_audit_report"]
    overfit_table = eval_report["overfit_diagnostics_table"]
    test_leaderboard = eval_report["test_leaderboard"]
    assert test_audit is not None
    assert overfit_table is not None
    assert test_leaderboard is not None

    ensemble_cv_std = float(
        overfit_table.loc[OPTIMIZED_ENSEMBLE_NAME, "cv_score_std"]
    )
    assert np.isfinite(ensemble_cv_std) and ensemble_cv_std > 0.0
    assert float(
        overfit_table.loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"]
    ) == pytest.approx(float(opt_pkg["pbo_report"]["pbo"]))

    weighted_audit_row = test_audit.loc[OPTIMIZED_ENSEMBLE_NAME]
    all_five_passed = all(
        bool(weighted_audit_row[col]) for col in FIVE_GATE_PASS_COLUMNS
    )
    expected_verdict = "QUALIFIED" if all_five_passed else "DISQUALIFIED"
    assert eval_report["ensemble_verdict"] == expected_verdict
    assert str(weighted_audit_row["final_verdict"]) == expected_verdict
    assert eval_report["ensemble_verdict"] == "QUALIFIED"
    assert OPTIMIZED_ENSEMBLE_NAME in test_leaderboard.index


# ==============================================================================
# Flow 2. [D-12 경량·비순환 격리 -> 파사드 경계 Fail-Fast -> 오염 차단 vs 안전 스킵 -> 기본 Fail-Closed]
# ==============================================================================
def test_flow2_ssot_isolation_and_fail_fast_fail_closed_boundary_propagation() -> None:
    # 준비 (Arrange) — D-12 경량·비순환 클린 서브프로세스 프로브, 무효 경계 스키마, 오염·정합 OOF 입력 및 손상 분할 준비
    import numpy as np
    import pandas as pd

    from src.config.schemas.model import ModelConfig
    from src.config.schemas.model.optimization import (
        CrossValidationConfig,
        EnsembleSearchConfig,
        OptimizationConfig,
        SingleHpoConfig,
    )
    from src.config.schemas.model.validation import (
        BootstrapOverfitConfig,
        PboConfig,
        ValidationConfig,
    )
    from src.model.evaluation import metrics
    from src.model.optimization.overfit import OverfitValidator

    core_dir = Path(__file__).resolve().parents[3]
    subprocess_env = {**os.environ, "PYTHONPATH": str(core_dir)}

    forward_probe_script = (
        "import json, sys\n"
        "import src.config.schemas.model.validation as validation\n"
        f"heavy = {HEAVY_ML_PACKAGES!r}\n"
        "loaded_heavy = sorted(\n"
        "    pkg for pkg in heavy\n"
        "    if pkg in sys.modules or any(m.startswith(pkg + '.') for m in sys.modules)\n"
        ")\n"
        "import src.model.evaluation.criteria as criteria\n"
        "overfit_pulled_by_criteria = 'src.model.optimization.overfit' in sys.modules\n"
        "gate = criteria.OverfitGate()\n"
        "import src.model.optimization.overfit as overfit\n"
        "service = overfit.OverfitValidator()\n"
        "print(json.dumps({\n"
        "    'loaded_heavy': loaded_heavy,\n"
        "    'overfit_pulled_by_criteria': overfit_pulled_by_criteria,\n"
        "    'gate_dsr_match': gate.min_dsr == validation.DEFAULT_MIN_DSR_PROBABILITY,\n"
        "    'gate_pbo_match': gate.max_pbo == validation.DEFAULT_MAX_PBO,\n"
        "    'service_pbo_match': service.max_pbo == validation.DEFAULT_MAX_PBO,\n"
        "}))\n"
    )
    reverse_probe_script = (
        "import json\n"
        "import src.model.optimization.overfit as overfit\n"
        "import src.model.evaluation.criteria as criteria\n"
        "print(json.dumps({\n"
        "    'dsr_match': overfit.OverfitValidator().min_dsr_probability == criteria.OverfitGate().min_dsr,\n"
        "    'pbo_match': overfit.OverfitValidator().max_pbo == criteria.OverfitGate().max_pbo,\n"
        "}))\n"
    )

    valid_cfg = ModelConfig(
        validation=ValidationConfig(
            bootstrap=BootstrapOverfitConfig(
                block_size=10,
                n_bootstraps=12,
                post_hpo_n_bootstraps=12,
                method="mbb",
            )
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(
                n_splits=3,
                forecast_horizon=3,
                min_train_ratio=0.40,
            ),
            hpo=SingleHpoConfig(random_state=42),
            ensemble=EnsembleSearchConfig(random_state=42),
        ),
    )
    service = OverfitValidator.from_config(valid_cfg)

    rng = np.random.default_rng(202)
    n_obs = 120
    dates = pd.bdate_range("2024-01-02", periods=n_obs)
    y_clean = pd.Series(
        rng.normal(0.0, 1.0, size=n_obs),
        index=dates,
        dtype=np.float64,
    )
    cand_strong = pd.Series(
        y_clean.to_numpy() + rng.normal(0.0, 0.25, size=n_obs),
        index=dates,
        dtype=np.float64,
    )
    base_moderate = pd.Series(
        0.5 * y_clean.to_numpy() + rng.normal(0.0, 0.70, size=n_obs),
        index=dates,
        dtype=np.float64,
    )
    pred_df_clean = pd.DataFrame(
        {"t0": cand_strong.to_numpy(), "t1": base_moderate.to_numpy()},
        index=dates,
        dtype=np.float64,
    )

    y_nan = y_clean.copy()
    y_nan.iloc[5] = np.nan
    pred_df_misaligned = pred_df_clean.copy()
    pred_df_misaligned.index = pd.bdate_range("2024-02-01", periods=n_obs)

    cand_sharpe = float(
        metrics.signal_sharpe(
            y_true=y_clean.to_numpy(),
            y_pred=cand_strong.to_numpy(),
            holding_period=service.forecast_horizon,
        )
    )

    # 실행 (Act) — 1) D-12·무순환 서브프로세스  2) 경계 Fail-Fast  3) safe_skip 오염 차단 vs 정합 스킵  4) 기본 Fail-Closed 손상 분할 차단
    forward_proc = subprocess.run(
        [sys.executable, "-P", "-c", forward_probe_script],
        env=subprocess_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    reverse_proc = subprocess.run(
        [sys.executable, "-P", "-c", reverse_probe_script],
        env=subprocess_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    with pytest.raises(ValueError):
        OverfitValidator.from_config(valid_cfg, random_state=-1)

    with pytest.raises(ValidationError):
        PboConfig(warning_pbo=0.50, max_pbo=0.50)

    bypassed_pbo_cfg = PboConfig.model_construct(
        max_pbo=0.50,
        warning_pbo=0.50,
        n_subblocks=6,
    )
    bypassed_model_cfg = valid_cfg.model_copy(
        update={
            "validation": valid_cfg.validation.model_copy(
                update={"pbo": bypassed_pbo_cfg}
            )
        }
    )
    with pytest.raises(ValueError):
        OverfitValidator.from_config(bypassed_model_cfg)

    with pytest.raises(ValueError):
        service.evaluate_pbo(
            y_true=y_nan,
            trial_predictions=pred_df_clean,
            safe_skip=True,
        )
    with pytest.raises(ValueError):
        service.evaluate_pbo(
            y_true=y_clean,
            trial_predictions=pred_df_misaligned,
            safe_skip=True,
        )
    pbo_small_sample_skip = service.evaluate_pbo(
        y_true=y_clean.iloc[:12],
        trial_predictions=pred_df_clean.iloc[:12],
        safe_skip=True,
    )
    pbo_single_trial_skip = service.evaluate_pbo(
        y_true=y_clean.iloc[:48],
        trial_predictions=pred_df_clean.iloc[:48, :1],
        safe_skip=True,
    )

    with pytest.raises(ValueError):
        service.prepare_bootstrap_splits(100.5, safe_skip=True)  # type: ignore[arg-type]
    bootstrap_small_sample_skip = service.prepare_bootstrap_splits(
        n_observations=service.resolve_min_oob_samples() - 1,
        safe_skip=True,
    )

    valid_splits = service.prepare_bootstrap_splits(
        n_observations=n_obs,
        safe_skip=False,
    )
    assert valid_splits is not None
    healthy_dual_guard = service.evaluate_candidate_dual_guard(
        y_true=y_clean,
        candidate_predictions=cand_strong,
        trial_sharpes=[cand_sharpe],
        bootstrap_splits=valid_splits,
        baseline_predictions=base_moderate,
    )

    corrupted_masks = [mask.copy() for mask in valid_splits["purged_oob_masks"]]
    corrupted_masks[0] = np.zeros(n_obs, dtype=bool)
    corrupted_splits = {**valid_splits, "purged_oob_masks": corrupted_masks}
    with pytest.raises(ValueError):
        service.evaluate_candidate_dual_guard(
            y_true=y_clean,
            candidate_predictions=cand_strong,
            trial_sharpes=[cand_sharpe],
            bootstrap_splits=corrupted_splits,
            baseline_predictions=base_moderate,
        )

    # 검증 (Assert) — 계층 격리·비순환·안전 스킵·기본 Fail-Closed 계약 전파 검증
    assert forward_proc.returncode == 0, forward_proc.stderr
    assert reverse_proc.returncode == 0, reverse_proc.stderr
    forward_payload = json.loads(forward_proc.stdout)
    reverse_payload = json.loads(reverse_proc.stdout)
    assert forward_payload["loaded_heavy"] == []
    assert forward_payload["overfit_pulled_by_criteria"] is False
    assert forward_payload["gate_dsr_match"] is True
    assert forward_payload["gate_pbo_match"] is True
    assert forward_payload["service_pbo_match"] is True
    assert reverse_payload["dsr_match"] is True
    assert reverse_payload["pbo_match"] is True

    assert pbo_small_sample_skip is None
    assert pbo_single_trial_skip is None
    assert bootstrap_small_sample_skip is None

    assert healthy_dual_guard["dsr_is_overfit"] is False
    assert healthy_dual_guard["bootstrap_report"] is not None
    assert healthy_dual_guard["baseline_oob_scores"] is not None
    assert len(healthy_dual_guard["baseline_oob_scores"]) == 12


# ==============================================================================
# Flow 3. [단일·앙상블 PBO 정책 동등성 -> 외부 부트스트랩 핸드오프 -> Evaluator DSR 오라클 일치]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_optuna_logging_verbosity")
def test_flow3_single_and_ensemble_overfit_policy_parity_and_evaluator_dsr_oracle() -> None:
    # 준비 (Arrange) — 비기본 커스텀 정책 ModelConfig, 오라클 OverfitValidator, 합성 시계열 및 3종 경량 베이스 모델 구성
    import numpy as np
    import pandas as pd

    from src.config.schemas.model import ModelConfig
    from src.config.schemas.model.evaluation import EvaluationConfig
    from src.config.schemas.model.optimization import (
        CrossValidationConfig,
        EnsemblePruningConfig,
        EnsembleSearchConfig,
        OptimizationConfig,
        SingleHpoConfig,
        SoftPenaltyConfig,
    )
    from src.config.schemas.model.validation import (
        BootstrapOverfitConfig,
        DsrConfig,
        PboConfig,
        PostHpoSelectionConfig,
        ValidationConfig,
    )
    from src.dataset.walk_forward_splitter import WalkForwardSplitter
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.core.ml.random_forest_regressor import RandomForestRegressor
    from src.model.evaluation import metrics
    from src.model.evaluation.criteria import build_evaluation_gates
    from src.model.evaluation.ensemble_evaluator import (
        OPTIMIZED_ENSEMBLE_NAME,
        PRE_PRUNING_ENSEMBLE_NAME,
        UNIFORM_ENSEMBLE_NAME,
        evaluate_ensemble,
    )
    from src.model.evaluation.schema import EvaluationMetric
    from src.model.optimization.ensemble_optimizer import optimize_ensemble
    from src.model.optimization.ensemble_pruner import prune_ensemble_weights
    from src.model.optimization.overfit import (
        DEFAULT_PBO_DEDUPLICATE_TOL,
        OverfitValidator,
        evaluate_cscv_pbo_overfit,
        evaluate_oof_dsr_overfit,
    )
    from src.model.optimization.walk_forward_optimizer import (
        WalkForwardOptimizer,
        compute_decay_sample_weights,
    )

    custom_model_config = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.75),
            pbo=PboConfig(max_pbo=0.62, warning_pbo=0.28, n_subblocks=6),
            bootstrap=BootstrapOverfitConfig(
                block_size=10,
                n_bootstraps=12,
                post_hpo_n_bootstraps=12,
                method="cbb",
                ci_alpha=0.15,
                min_oob_ci_lower=-0.05,
                max_oob_loss_ratio=0.55,
            ),
            post_hpo=PostHpoSelectionConfig(
                top_k_candidates=3,
                fallback_to_default=True,
                enable_pbo_auto_retry=False,
            ),
        ),
        evaluation=EvaluationConfig(),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(
                n_splits=3,
                forecast_horizon=3,
                min_train_ratio=0.35,
            ),
            hpo=SingleHpoConfig(
                n_trials=5,
                patience=5,
                n_jobs=1,
                pruning=False,
                random_state=17,
                half_life_days=120.0,
            ),
            soft_penalty=SoftPenaltyConfig(
                nrmse_weight=0.85,
                nrmse_threshold=0.75,
            ),
            ensemble=EnsembleSearchConfig(
                max_iterations=8,
                early_stopping_patience=6,
                random_state=17,
            ),
            pruning=EnsemblePruningConfig(
                min_surviving_models=2,
                min_weight_threshold=0.01,
                score_drop_tolerance=0.05,
            ),
        ),
    )
    oracle_service = OverfitValidator.from_config(custom_model_config)
    X_train, y_train, X_test, y_test = _build_compact_signal_panel(
        seed=303,
        n_train=216,
        purged_gap=5,
        n_test=96,
    )
    train_target_std = float(y_train.std(ddof=1))

    # 중복 Trial 발생이 보장되는 3개 이산 후보(n_trials=5)로 deduplicate_tol=1e-10 실작동 검증
    discrete_enet_space: dict[str, dict[str, Any]] = {
        "alpha": {"type": "categorical", "choices": [0.02, 0.25, 1.20]},
    }
    wfo = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space=discrete_enet_space,
        model_config=custom_model_config,
        model_name="ElasticNet",
    )

    cv_cfg = custom_model_config.optimization.cv
    splitter = WalkForwardSplitter(
        n_splits=cv_cfg.n_splits,
        forecast_horizon=cv_cfg.forecast_horizon,
        min_train_ratio=cv_cfg.min_train_ratio,
    )
    # 2종 정예 모델과 1종 얕은 약한 모델로 Stage 2 후진 소거(비퇴화 가지치기)를 자연 유도
    base_models: dict[str, Any] = {
        "ElasticNet_L1": ElasticNetRegressor(alpha=0.05, l1_ratio=0.80, random_state=17),
        "RandomForest": RandomForestRegressor(
            n_estimators=16,
            max_depth=3,
            min_samples_leaf=4,
            random_state=17,
        ),
        "WeakStumpRF": RandomForestRegressor(
            n_estimators=3,
            max_depth=1,
            min_samples_leaf=20,
            random_state=17,
        ),
    }

    # 실행 (Act) — 1) 단일 WFO Study PBO  2) 앙상블 PBO  3) 외부 분할·기준선 OOB 핸드오프 가지치기  4) evaluate_ensemble DSR 오라클 대조
    wfo_result = wfo.optimize(X_train=X_train, y_train=y_train)
    assert wfo_result.y_oof is not None
    assert wfo_result.pbo_report is not None

    completed_trials = sorted(
        [t for t in wfo_result.study.trials if t.value is not None],
        key=lambda t: t.number,
    )
    study_oof_columns: list[np.ndarray] = []
    for trial in completed_trials:
        trial_oof_df, _, _ = _generate_decay_weighted_oof(
            models={
                "trial": ElasticNetRegressor(
                    **trial.params,
                    random_state=custom_model_config.optimization.hpo.random_state,
                )
            },
            X_train=X_train,
            y_train=y_train,
            splitter=splitter,
            half_life_days=custom_model_config.optimization.hpo.half_life_days,
        )
        study_oof_columns.append(trial_oof_df["trial"].to_numpy(dtype=np.float64))
    study_trial_matrix = np.column_stack(study_oof_columns)

    wfo_service_pbo_oracle = oracle_service.evaluate_pbo(
        y_true=wfo_result.y_oof,
        trial_predictions=study_trial_matrix,
        target_std=train_target_std,
        safe_skip=False,
    )
    wfo_core_pbo_oracle = evaluate_cscv_pbo_overfit(
        y_true=wfo_result.y_oof,
        trial_predictions=study_trial_matrix,
        n_subblocks=6,
        max_pbo=0.62,
        warning_pbo=0.28,
        forecast_horizon=3,
        metric_weights=oracle_service.metric_weights,
        target_std=train_target_std,
        purge_gap=2,
        nrmse_weight=0.85,
        nrmse_threshold=0.75,
        deduplicate_tol=DEFAULT_PBO_DEDUPLICATE_TOL,
    )

    oof_predictions, y_oof, oof_fold_ids = _generate_decay_weighted_oof(
        models=base_models,
        X_train=X_train,
        y_train=y_train,
        splitter=splitter,
        half_life_days=custom_model_config.optimization.hpo.half_life_days,
    )
    full_weights = compute_decay_sample_weights(
        n_samples=len(X_train),
        half_life_days=custom_model_config.optimization.hpo.half_life_days,
    )
    fitted_base_models: dict[str, Any] = {}
    for model_name, prototype in base_models.items():
        fitted_model = type(prototype)(**prototype.get_params())
        fitted_model.fit(X_train=X_train, y_train=y_train, sample_weight=full_weights)
        fitted_base_models[model_name] = fitted_model

    test_predictions = pd.DataFrame(
        {
            name: np.asarray(model.predict(X_test), dtype=np.float64)
            for name, model in fitted_base_models.items()
        },
        index=X_test.index,
        dtype=np.float64,
    )
    oof_target_std = float(y_oof.std(ddof=1))

    opt_pkg = optimize_ensemble(
        base_models=fitted_base_models,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        target_std=oof_target_std,
        model_config=custom_model_config,
    )
    assert opt_pkg["pbo_report"] is not None

    model_order = list(opt_pkg["initial_weights"].keys())
    oof_matrix = oof_predictions.loc[:, model_order].to_numpy(dtype=np.float64)
    initial_w = np.asarray(
        [opt_pkg["initial_weights"][name] for name in model_order],
        dtype=np.float64,
    )
    uniform_oof_pred = oof_matrix @ initial_w
    ens_trial_columns: list[np.ndarray] = [uniform_oof_pred]
    for entry in opt_pkg["trial_history"]:
        entry_w = np.asarray(
            [entry["weights"][name] for name in model_order],
            dtype=np.float64,
        )
        ens_trial_columns.append(oof_matrix @ entry_w)
    ens_trial_matrix = np.column_stack(ens_trial_columns)

    ens_service_pbo_oracle = oracle_service.evaluate_pbo(
        y_true=y_oof,
        trial_predictions=ens_trial_matrix,
        target_std=oof_target_std,
        safe_skip=False,
    )
    ens_core_pbo_oracle = evaluate_cscv_pbo_overfit(
        y_true=y_oof,
        trial_predictions=ens_trial_matrix,
        n_subblocks=6,
        max_pbo=0.62,
        warning_pbo=0.28,
        forecast_horizon=3,
        metric_weights=oracle_service.metric_weights,
        target_std=oof_target_std,
        purge_gap=2,
        nrmse_weight=0.85,
        nrmse_threshold=0.75,
        deduplicate_tol=DEFAULT_PBO_DEDUPLICATE_TOL,
    )

    # 외부 bootstrap_splits 및 baseline_oob_scores 핸드오프 vs 자동 분할 가지치기 대조
    ext_bootstrap_splits = oracle_service.prepare_bootstrap_splits(
        n_observations=len(y_oof),
        for_post_hpo=False,
        safe_skip=False,
    )
    assert ext_bootstrap_splits is not None
    ext_baseline_dual = oracle_service.evaluate_candidate_dual_guard(
        y_true=y_oof,
        candidate_predictions=uniform_oof_pred,
        bootstrap_splits=ext_bootstrap_splits,
        baseline_predictions=uniform_oof_pred,
        target_std=oof_target_std,
        run_dsr=False,
        run_bootstrap=True,
    )
    ext_baseline_oob_scores = ext_baseline_dual["baseline_oob_scores"]
    assert ext_baseline_oob_scores is not None

    baseline_opt_sharpe = float(
        metrics.signal_sharpe(
            y_true=y_oof.to_numpy(dtype=np.float64),
            y_pred=uniform_oof_pred,
            holding_period=cv_cfg.forecast_horizon,
        )
    )
    search_trial_sharpes = [
        baseline_opt_sharpe,
        *(float(entry["signal_sharpe"]) for entry in opt_pkg["trial_history"]),
    ]

    pruned_handoff = prune_ensemble_weights(
        optimal_weights=opt_pkg["pre_pruning_weights"],
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        trial_sharpes=search_trial_sharpes,
        bootstrap_splits=ext_bootstrap_splits,
        baseline_oob_scores=ext_baseline_oob_scores,
        target_std=oof_target_std,
        model_config=custom_model_config,
    )
    pruned_auto = prune_ensemble_weights(
        optimal_weights=opt_pkg["pre_pruning_weights"],
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        trial_sharpes=search_trial_sharpes,
        target_std=oof_target_std,
        model_config=custom_model_config,
    )

    # evaluate_ensemble(dsr_overrides=None) 배럴 연동 DSR vs OverfitValidator.evaluate_dsr 오라클 대조
    gates = build_evaluation_gates(custom_model_config.evaluation)
    eval_report = evaluate_ensemble(
        optimization_package=opt_pkg,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        test_predictions=test_predictions,
        y_test=y_test,
        oof_fold_ids=oof_fold_ids,
        forecast_horizon=cv_cfg.forecast_horizon,
        metric_weights=gates["weights"],
        ml_gate=gates["ml_validity_gate"],
        factor_gate=gates["factor_quality_gate"],
        finance_gate=gates["finance_gate"],
        stat_gate=gates["statistical_gate"],
        overfit_gate=gates["overfit_gate"],
        dsr_overrides=None,
    )

    weighted_oof_pred = eval_report["oof_results"][OPTIMIZED_ENSEMBLE_NAME].predictions
    pre_oof_pred = eval_report["oof_results"][PRE_PRUNING_ENSEMBLE_NAME].predictions
    full_sharpes = opt_pkg["pruning_summary"]["updated_trial_sharpes"]
    evaluator_pre_sharpes = [
        float(
            eval_report["oof_results"][UNIFORM_ENSEMBLE_NAME].metrics[
                EvaluationMetric.SIGNAL_SHARPE
            ]
        ),
        *(float(entry["signal_sharpe"]) for entry in opt_pkg["trial_history"]),
    ]

    oracle_weighted_dsr = oracle_service.evaluate_dsr(
        y_true=y_oof,
        y_pred=weighted_oof_pred,
        trial_sharpes=full_sharpes,
    )
    barrel_weighted_dsr = evaluate_oof_dsr_overfit(
        y_true=y_oof,
        y_pred=weighted_oof_pred,
        trial_sharpes=full_sharpes,
        forecast_horizon=cv_cfg.forecast_horizon,
        min_dsr_probability=oracle_service.min_dsr_probability,
    )
    oracle_pre_dsr = oracle_service.evaluate_dsr(
        y_true=y_oof,
        y_pred=pre_oof_pred,
        trial_sharpes=evaluator_pre_sharpes,
    )

    # 검증 (Assert) — 단일·앙상블 PBO 동일 정책(purge=h-1, dedup=1e-10, nrmse) 오라클 일치, 비퇴화 가지치기·라운드 OOB 일치, Evaluator DSR 일치
    assert wfo.overfit_validator == oracle_service
    assert oracle_service.deduplicate_tol == pytest.approx(1e-10)
    assert oracle_service.nrmse_weight == pytest.approx(0.85)
    assert oracle_service.nrmse_threshold == pytest.approx(0.75)
    assert wfo_service_pbo_oracle is not None
    assert ens_service_pbo_oracle is not None
    assert study_trial_matrix.shape[1] == 5
    assert int(wfo_result.pbo_report["n_trials"]) <= 3

    for actual_report, service_oracle, core_oracle in (
        (wfo_result.pbo_report, wfo_service_pbo_oracle, wfo_core_pbo_oracle),
        (opt_pkg["pbo_report"], ens_service_pbo_oracle, ens_core_pbo_oracle),
    ):
        assert float(actual_report["max_pbo"]) == pytest.approx(0.62)
        assert float(actual_report["warning_pbo"]) == pytest.approx(0.28)
        assert int(actual_report["n_subblocks"]) == int(core_oracle["n_subblocks"])
        assert int(actual_report["n_trials"]) == int(service_oracle["n_trials"])
        assert int(actual_report["n_trials"]) == int(core_oracle["n_trials"])
        assert bool(actual_report["is_overfit"]) is bool(core_oracle["is_overfit"])
        assert bool(actual_report["is_warning"]) is bool(core_oracle["is_warning"])
        assert float(actual_report["pbo"]) == pytest.approx(
            float(service_oracle["pbo"]), rel=1e-12, abs=1e-12
        )
        assert float(actual_report["pbo"]) == pytest.approx(
            float(core_oracle["pbo"]), rel=1e-12, abs=1e-12
        )
        np.testing.assert_allclose(
            actual_report["logits"],
            core_oracle["logits"],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            actual_report["oos_relative_ranks"],
            core_oracle["oos_relative_ranks"],
            rtol=1e-12,
            atol=1e-12,
        )

    assert len(ext_bootstrap_splits["purged_oob_masks"]) == 12
    assert ext_baseline_oob_scores.shape == (12,)
    assert pruned_handoff["pruning_applied"] is True
    assert pruned_auto["pruning_applied"] is True
    assert len(pruned_handoff["backward_elimination_history"]) >= 1
    assert len(pruned_handoff["backward_elimination_history"]) == len(
        pruned_auto["backward_elimination_history"]
    )
    for handoff_round, auto_round in zip(
        pruned_handoff["backward_elimination_history"],
        pruned_auto["backward_elimination_history"],
    ):
        assert handoff_round["removed_model"] == auto_round["removed_model"]
        assert np.isfinite(float(handoff_round["mean_oob_score"]))
        assert np.isfinite(float(handoff_round["oob_ci_lower"]))
        assert float(handoff_round["mean_oob_score"]) == pytest.approx(
            float(auto_round["mean_oob_score"]), rel=1e-12, abs=1e-12
        )
        assert float(handoff_round["oob_ci_lower"]) == pytest.approx(
            float(auto_round["oob_ci_lower"]), rel=1e-12, abs=1e-12
        )

    assert pruned_handoff["active_models"] == pruned_auto["active_models"]
    assert pruned_handoff["active_models"] == opt_pkg["active_models"]
    assert pruned_handoff["dropped_models"] == pruned_auto["dropped_models"]
    assert pruned_handoff["dropped_models"] == opt_pkg["dropped_models"]
    assert pruned_handoff["final_composite_score"] == pytest.approx(
        pruned_auto["final_composite_score"], rel=1e-12, abs=1e-12
    )
    assert pruned_handoff["final_composite_score"] == pytest.approx(
        opt_pkg["best_composite_score"], rel=1e-12, abs=1e-12
    )
    for model_name in model_order:
        assert pruned_handoff["pruned_weights"][model_name] == pytest.approx(
            pruned_auto["pruned_weights"][model_name], rel=1e-12, abs=1e-12
        )

    overfit_table = eval_report["overfit_diagnostics_table"]
    assert overfit_table is not None
    assert float(
        overfit_table.loc[OPTIMIZED_ENSEMBLE_NAME, "dsr"]
    ) == pytest.approx(
        float(oracle_weighted_dsr["dsr_probability"]), rel=1e-12, abs=1e-12
    )
    assert float(oracle_weighted_dsr["dsr_probability"]) == pytest.approx(
        float(barrel_weighted_dsr["dsr_probability"]), rel=1e-12, abs=1e-12
    )
    assert float(
        overfit_table.loc[PRE_PRUNING_ENSEMBLE_NAME, "dsr"]
    ) == pytest.approx(
        float(oracle_pre_dsr["dsr_probability"]), rel=1e-12, abs=1e-12
    )
    assert (
        importlib.import_module("src.model.evaluation.ensemble_evaluator").evaluate_oof_dsr_overfit
        is evaluate_oof_dsr_overfit
    )
