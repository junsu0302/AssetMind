"""단일 모델 거버넌스·과적합 검증·적격 풀 배포·이기종 앙상블 실제 연결(Real Wiring) 통합 테스트."""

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
from pydantic import ValidationError

from src.config import find_project_root, load_config
from src.exceptions import ConfigErrorCode, ConfigurationError

if TYPE_CHECKING:
    import pandas as pd

# ==============================================================================
# Constants & Compact Test Fixtures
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
EXPECTED_ENSEMBLE_PACKAGE_KEYS: frozenset[str] = frozenset(
    {
        "base_models",
        "optimal_weights",
        "initial_weights",
        "active_models",
        "dropped_models",
        "best_composite_score",
        "baseline_composite_score",
        "pre_pruning_weights",
        "trial_history",
        "pruning_summary",
        "pbo_report",
        "metadata",
    }
)


@pytest.fixture
def _isolate_optuna_logging_verbosity() -> Iterator[None]:
    """무거운(@pytest.mark.slow) 모델 통합 테스트 실행 중 Optuna 로깅 레벨을 격리하고 종료 시 원복한다."""
    # macOS ARM64 환경에서 ModelOptimizer가 torch를 선행 로드할 때 발생하는
    # dual-libomp(torch vs xgboost) SIGSEGV를 방지하기 위해 slow 픽스처에서 xgboost를 선행 초기화한다.
    importlib.import_module("xgboost")
    import optuna

    original_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        yield
    finally:
        optuna.logging.set_verbosity(original_verbosity)


def _compact_search_spaces() -> dict[str, dict[str, dict[str, Any]]]:
    """실제 ML 3종(ElasticNet·RandomForest·XGBoost)용 경량·결정론적 탐색 공간을 반환한다."""
    return {
        "ElasticNet": {
            "alpha": {"type": "float", "low": 1e-3, "high": 1.5, "log": True},
            "l1_ratio": {"type": "float", "low": 0.05, "high": 0.95, "step": 0.15},
        },
        "RandomForest": {
            "n_estimators": {"type": "int", "low": 15, "high": 30, "step": 5},
            "max_depth": {"type": "int", "low": 2, "high": 5, "step": 1},
            "min_samples_split": {"type": "int", "low": 6, "high": 16, "step": 5},
            "min_samples_leaf": {"type": "int", "low": 3, "high": 11, "step": 4},
            "max_features": {"type": "float", "low": 0.6, "high": 1.0, "step": 0.2},
        },
        "XGBoost": {
            "n_estimators": {"type": "int", "low": 15, "high": 35, "step": 10},
            "max_depth": {"type": "int", "low": 2, "high": 4, "step": 1},
            "learning_rate": {"type": "float", "low": 0.05, "high": 0.20, "log": True},
            "subsample": {"type": "float", "low": 0.7, "high": 1.0, "step": 0.15},
            "colsample_bytree": {"type": "float", "low": 0.7, "high": 1.0, "step": 0.15},
        },
    }


def _build_synthetic_panel(
    *,
    seed: int,
    n_train: int = 540,
    purged_gap: int = 20,
    n_test: int = 240,
    regime: str = "signal",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """DatetimeIndex와 Purged Gap이 보장된 결정론적 합성 학습·Holdout 패널을 생성한다."""
    import numpy as np
    import pandas as pd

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

    if regime == "pure_noise":
        target_values = rng.normal(0.0, 1.0, size=total_rows)
    elif regime == "nonlinear_interaction":
        # 비선형 교호작용 신호: 트리 계열(RandomForest·XGBoost)은 적격 통과, 선형 ElasticNet은 탈락 유도
        signal = (
            0.85 * features["macro_momentum"].to_numpy() * features["yield_spread"].to_numpy()
            + 0.75 * (np.abs(features["credit_impulse"].to_numpy()) - 0.8)
            + 0.50
            * np.where(features["fx_carry"].to_numpy() > 0.0, 1.0, -1.0)
            * features["macro_momentum"].to_numpy()
        )
        target_values = signal + rng.normal(0.0, 0.85, size=total_rows)
    else:
        # L1/L2 복합 점수 상한 포화 동률을 방지하면서도 5대 게이트를 충족하는 현실적 SNR 구성
        noise_scale = 0.90 + 0.15 * np.sin(np.linspace(0.0, 6.0 * np.pi, total_rows))
        signal = (
            0.55 * features["macro_momentum"].to_numpy()
            - 0.45 * features["yield_spread"].to_numpy()
            + 0.35 * features["credit_impulse"].to_numpy()
            + 0.25 * np.tanh(features["fx_carry"].to_numpy())
        )
        target_values = signal + rng.normal(0.0, noise_scale, size=total_rows)

    target = pd.Series(target_values, index=dates, name="target_return_20d")

    X_train = features.iloc[:n_train].copy()
    y_train = target.iloc[:n_train].copy()
    test_start = n_train + purged_gap
    X_test = features.iloc[test_start:].copy()
    y_test = target.iloc[test_start:].copy()
    return X_train, y_train, X_test, y_test


def _build_retry_recovery_panel(*, seed: int = 13, n_train: int = 540) -> tuple[pd.DataFrame, pd.Series]:
    """1차 넓은 공간에서는 PBO 과적합이 감지되고 보수적 Auto-Retry에서 회복되는 합성 시계열을 생성한다."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_train)
    features = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_train, 6)),
        index=dates,
        columns=[f"factor_{idx}" for idx in range(6)],
    )
    signal = (
        0.40 * features["factor_0"].to_numpy()
        - 0.35 * features["factor_1"].to_numpy()
        + 0.25 * features["factor_2"].to_numpy()
    )
    target = pd.Series(
        signal + rng.normal(0.0, 1.0, size=n_train),
        index=dates,
        name="target_return_20d",
    )
    return features, target


# ==============================================================================
# Flow 1. [설정 SSOT 로딩 · 교차 상속 · 배선 일치 · ETL 경량 격리 흐름]
# ==============================================================================
def test_config_ssot_cross_inheritance_wiring_and_etl_lightweight_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 실제 configs/를 tmp_path에 격리 복제하고 D-12 경량 임포트 프로브 스크립트 구성
    project_root = find_project_root()
    assert project_root is not None
    core_dir = project_root / "core"

    isolated_configs = tmp_path / "configs"
    shutil.copytree(project_root / "configs", isolated_configs)
    eval_yaml = isolated_configs / "model" / "evaluation.yaml"
    opt_yaml = isolated_configs / "model" / "optimization.yaml"
    original_eval_text = eval_yaml.read_text(encoding="utf-8")
    original_opt_text = opt_yaml.read_text(encoding="utf-8")
    assert "max_score_lower_bound: null" in original_eval_text
    assert "max_total_penalty: 0.50" in original_opt_text

    probe_script = (
        "import json, sys\n"
        "from src.config import load_config\n"
        "cfg = load_config(env='dev', domains=['model'])\n"
        f"heavy = {HEAVY_ML_PACKAGES!r}\n"
        "loaded = sorted(\n"
        "    pkg for pkg in heavy\n"
        "    if pkg in sys.modules or any(m.startswith(pkg + '.') for m in sys.modules)\n"
        ")\n"
        "print(json.dumps({\n"
        "    'n_subblocks': cfg.model.validation.pbo.n_subblocks,\n"
        "    'min_dsr': cfg.model.evaluation.overfit_gate.min_dsr,\n"
        "    'max_pbo': cfg.model.evaluation.overfit_gate.max_pbo,\n"
        "    'nrmse_threshold': cfg.model.optimization.soft_penalty.nrmse_threshold,\n"
        "    'tstat_threshold': cfg.model.optimization.soft_penalty.tstat_threshold,\n"
        "    'allow_fallback': cfg.model.evaluation.champion_fallback.allow_fallback,\n"
        "    'loaded': loaded,\n"
        "}))\n"
    )

    # 실행 (Act) — 1) 실제 YAML 로드  2) 드리프트·역전 Fail-Fast  3) 배선 팩토리 실연결  4) -P 경량 서브프로세스 검증
    model_only_cfg = load_config(env="dev", domains=["model"])
    combined_cfg = load_config(env="dev", domains=["pipeline", "model"])

    monkeypatch.setenv("APP_CONFIG_DIR", str(isolated_configs))
    eval_yaml.write_text(
        original_eval_text.replace(
            "max_score_lower_bound: null",
            "max_score_lower_bound: null\n      min_dsr: 0.95",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError) as exc_ssot_drift:
        load_config(env="dev", domains=["model"])

    eval_yaml.write_text(original_eval_text, encoding="utf-8")
    opt_yaml.write_text(
        original_opt_text.replace(
            "max_total_penalty: 0.50",
            "max_total_penalty: 0.50\n      tstat_threshold: 1.0",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError) as exc_tstat_inversion:
        load_config(env="dev", domains=["model"])

    opt_yaml.write_text(
        original_opt_text.replace(
            "max_total_penalty: 0.50",
            "max_total_penalty: 0.50\n      nrmse_threshold: 1.25",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError) as exc_nrmse_inversion:
        load_config(env="dev", domains=["model"])

    monkeypatch.delenv("APP_CONFIG_DIR")
    clean_real_cfg = load_config(env="dev", domains=["model"])

    # 무거운 모델 임포트는 테스트 본문 내부로 지연 유지(ModelOptimizer가 xgboost->torch 순서를 안전 보장)
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.evaluation.criteria import build_evaluation_gates
    from src.model.optimization.model_optimizer import ModelOptimizer
    from src.model.optimization.walk_forward_optimizer import WalkForwardOptimizer

    assert model_only_cfg.model is not None
    model_cfg = model_only_cfg.model
    wired_gates = build_evaluation_gates(model_cfg.evaluation)
    wired_model_optimizer = ModelOptimizer.from_config(model_config=model_cfg)
    wired_wf_optimizer = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space=_compact_search_spaces()["ElasticNet"],
        model_config=model_cfg,
        model_name="ElasticNet",
    )
    wired_selector = ChampionModelSelector.from_config(model_cfg)

    sub_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"APP_CONFIG_DIR", "APP_ENV"}
    }
    sub_env["PYTHONPATH"] = str(core_dir)
    proc = subprocess.run(
        [sys.executable, "-P", "-c", probe_script],
        cwd=core_dir,
        env=sub_env,
        check=True,
        capture_output=True,
        text=True,
    )
    probe_payload = json.loads(proc.stdout.strip())

    # 검증 (Assert) — 교차 SSOT 상속, Fail-Fast, 3대 팩토리 배선 일치 및 ETL 경량 서브프로세스 ML/DL 0건 적재
    assert model_only_cfg.pipeline is None
    assert combined_cfg.model is not None and combined_cfg.pipeline is not None

    expected_seed = model_only_cfg.global_config.seed
    assert expected_seed == 42
    assert model_cfg.validation.pbo.n_subblocks == 6
    assert model_cfg.validation.post_hpo.enable_pbo_auto_retry is True
    assert model_cfg.validation.post_hpo.retry_n_trials_ratio == pytest.approx(0.5)
    assert model_cfg.evaluation.overfit_gate.min_dsr == pytest.approx(0.80)
    assert model_cfg.evaluation.overfit_gate.min_dsr == pytest.approx(
        model_cfg.validation.dsr.min_probability
    )
    assert model_cfg.evaluation.overfit_gate.max_pbo == pytest.approx(0.50)
    assert model_cfg.evaluation.overfit_gate.max_pbo == pytest.approx(
        model_cfg.validation.pbo.max_pbo
    )
    assert model_cfg.evaluation.overfit_gate.max_score_lower_bound is None
    assert model_cfg.evaluation.statistical_gate.min_factor_tstat == pytest.approx(1.96)
    assert model_cfg.evaluation.statistical_gate.min_holdout_factor_tstat == pytest.approx(
        1.32
    )
    assert model_cfg.evaluation.champion_fallback.allow_fallback is False
    assert model_cfg.optimization.soft_penalty.rir_threshold == pytest.approx(
        model_cfg.evaluation.overfit_gate.max_rir
    )
    assert model_cfg.optimization.soft_penalty.mdd_threshold == pytest.approx(
        model_cfg.evaluation.finance_gate.max_mdd
    )
    assert model_cfg.optimization.soft_penalty.nrmse_threshold == pytest.approx(1.0)
    assert model_cfg.optimization.soft_penalty.nrmse_threshold == pytest.approx(
        model_cfg.evaluation.ml_validity_gate.max_rmse_ratio
    )
    assert model_cfg.optimization.soft_penalty.nrmse_weight == pytest.approx(0.50)
    assert model_cfg.optimization.soft_penalty.tstat_threshold == pytest.approx(1.32)
    assert model_cfg.optimization.soft_penalty.tstat_threshold == pytest.approx(
        model_cfg.evaluation.statistical_gate.min_holdout_factor_tstat
    )
    assert model_cfg.optimization.hpo.random_state == expected_seed
    assert model_cfg.optimization.ensemble.random_state == expected_seed
    assert (
        combined_cfg.pipeline.preprocessing.outlier_diagnosis.isolation_forest.random_state
        == combined_cfg.model.optimization.hpo.random_state
        == combined_cfg.global_config.seed
    )

    # SSOT 드리프트·게이트 역전 Fail-Fast 검증
    assert exc_ssot_drift.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert isinstance(exc_ssot_drift.value.__cause__, ValidationError)
    assert "min_dsr" in str(exc_ssot_drift.value.__cause__)

    assert exc_tstat_inversion.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert isinstance(exc_tstat_inversion.value.__cause__, ValidationError)
    assert "tstat_threshold" in str(exc_tstat_inversion.value.__cause__)

    assert exc_nrmse_inversion.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert isinstance(exc_nrmse_inversion.value.__cause__, ValidationError)
    assert "nrmse_threshold" in str(exc_nrmse_inversion.value.__cause__)

    assert clean_real_cfg.model is not None
    assert clean_real_cfg.model.evaluation.champion_fallback.allow_fallback is False
    assert clean_real_cfg.model.optimization.soft_penalty.nrmse_threshold == pytest.approx(
        1.0
    )
    assert clean_real_cfg.model.optimization.soft_penalty.tstat_threshold == pytest.approx(
        1.32
    )

    # build_evaluation_gates & ModelOptimizer.from_config & ChampionModelSelector.from_config 배선 일치 검증
    assert wired_gates["ml_validity_gate"].max_rmse_ratio == pytest.approx(1.0)
    assert wired_gates["statistical_gate"].min_factor_tstat == pytest.approx(1.96)
    assert wired_gates["statistical_gate"].min_holdout_factor_tstat == pytest.approx(1.32)
    assert wired_gates["overfit_gate"].max_score_lower_bound is None
    assert wired_gates["overfit_gate"].max_pbo == pytest.approx(0.50)
    assert wired_gates["overfit_gate"].min_dsr == pytest.approx(0.80)
    assert wired_gates["allow_fallback"] is False

    assert wired_model_optimizer.model_config is model_cfg
    assert wired_model_optimizer.splitter.n_splits == model_cfg.optimization.cv.n_splits
    assert (
        wired_model_optimizer.splitter.forecast_horizon
        == model_cfg.optimization.cv.forecast_horizon
    )
    assert wired_model_optimizer.n_trials == model_cfg.optimization.hpo.n_trials
    assert wired_model_optimizer.random_state == expected_seed
    assert wired_model_optimizer.weights == wired_gates["weights"]

    assert wired_wf_optimizer.pbo_n_subblocks == 6
    assert wired_wf_optimizer.nrmse_threshold == pytest.approx(1.0)
    assert wired_wf_optimizer.nrmse_weight == pytest.approx(0.50)
    assert wired_wf_optimizer.tstat_threshold == pytest.approx(1.32)
    assert wired_wf_optimizer.enable_pbo_auto_retry is True
    assert wired_wf_optimizer.retry_n_trials_ratio == pytest.approx(0.5)

    assert wired_selector.allow_fallback is False
    assert wired_selector.ml_validity_gate == wired_gates["ml_validity_gate"]
    assert wired_selector.factor_quality_gate == wired_gates["factor_quality_gate"]
    assert wired_selector.finance_gate == wired_gates["finance_gate"]
    assert wired_selector.statistical_gate == wired_gates["statistical_gate"]
    assert wired_selector.overfit_gate == wired_gates["overfit_gate"]
    assert wired_selector.weights == wired_gates["weights"]
    assert (
        wired_selector.evaluator.holding_period
        == model_cfg.optimization.cv.forecast_horizon
    )

    # ETL 경량 서브프로세스 무거운 ML/DL 미유입 검증
    assert probe_payload["n_subblocks"] == 6
    assert probe_payload["min_dsr"] == pytest.approx(0.80)
    assert probe_payload["max_pbo"] == pytest.approx(0.50)
    assert probe_payload["nrmse_threshold"] == pytest.approx(1.0)
    assert probe_payload["tstat_threshold"] == pytest.approx(1.32)
    assert probe_payload["allow_fallback"] is False
    assert probe_payload["loaded"] == []


# ==============================================================================
# Flow 2. [정상 단일 모델 Walk-Forward HPO · Holdout 5대 게이트 · QUALIFIED 챔피언 흐름]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_optuna_logging_verbosity")
def test_single_model_walk_forward_hpo_holdout_five_gates_and_qualified_champion() -> None:
    # 준비 (Arrange) — 실제 거버넌스 임계치(allow_fallback=False, HAC 1.32, 동적 캡, NRMSE 0.50) 유지 + 경량 HPO 구성
    import numpy as np

    from src.dataset.walk_forward_splitter import WalkForwardSplitter
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.core.ml.random_forest_regressor import RandomForestRegressor
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.evaluation.schema import EvaluationMetric
    from src.model.optimization.model_optimizer import ModelOptimizer
    from src.model.optimization.walk_forward_optimizer import (
        SELECTION_SOURCE_DEFAULT_BASELINE,
        SELECTION_SOURCE_REGULARIZED_BASELINE,
    )

    cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            "model.optimization.cv.n_splits": 3,
            "model.optimization.cv.forecast_horizon": 5,
            "model.optimization.cv.min_train_ratio": 0.45,
            "model.optimization.hpo.n_trials": 4,
            "model.optimization.hpo.patience": 4,
            "model.validation.pbo.n_subblocks": 6,
            "model.validation.bootstrap.block_size": 10,
            "model.validation.bootstrap.post_hpo_n_bootstraps": 20,
            "model.validation.post_hpo.top_k_candidates": 3,
        },
    )
    assert cfg.model is not None

    X_train, y_train, X_test, y_test = _build_synthetic_panel(seed=2026)
    cv_cfg = cfg.model.optimization.cv
    splitter = WalkForwardSplitter(
        n_splits=cv_cfg.n_splits,
        forecast_horizon=cv_cfg.forecast_horizon,
        min_train_ratio=cv_cfg.min_train_ratio,
    )
    walk_forward_folds = list(splitter.split_walk_forward(X=X_train, y=y_train))

    model_registry = {
        "ElasticNet": ElasticNetRegressor,
        "RandomForest": RandomForestRegressor,
    }

    # 실행 (Act) — WalkForwardSplitter -> ModelOptimizer.from_config(HPO + NRMSE 페널티 + PBO/DSR/Bootstrap) -> ChampionModelSelector.from_config
    optimizer = ModelOptimizer.from_config(
        model_config=cfg.model,
        search_spaces=_compact_search_spaces(),
        splitter=splitter,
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

    # NRMSE 소프트 페널티 실작동 대조(관측 NRMSE 미만 임계치 0.50에서 nrmse_weight=0.50 vs 0.0 비교)
    nrmse_probe_base_overrides = {
        "model.optimization.cv.n_splits": 3,
        "model.optimization.cv.forecast_horizon": 5,
        "model.optimization.cv.min_train_ratio": 0.45,
        "model.optimization.hpo.n_trials": 2,
        "model.optimization.hpo.patience": 2,
        "model.optimization.soft_penalty.nrmse_threshold": 0.50,
        "model.validation.pbo.n_subblocks": 6,
        "model.validation.bootstrap.block_size": 10,
        "model.validation.bootstrap.post_hpo_n_bootstraps": 20,
        "model.validation.post_hpo.top_k_candidates": 2,
    }
    penalized_cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            **nrmse_probe_base_overrides,
            "model.optimization.soft_penalty.nrmse_weight": 0.50,
        },
    )
    unpenalized_cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            **nrmse_probe_base_overrides,
            "model.optimization.soft_penalty.nrmse_weight": 0.0,
        },
    )
    assert penalized_cfg.model is not None and unpenalized_cfg.model is not None
    single_elastic_registry = {"ElasticNet": ElasticNetRegressor}
    penalized_batch = ModelOptimizer.from_config(
        model_config=penalized_cfg.model,
        search_spaces=_compact_search_spaces(),
        splitter=splitter,
    ).optimize_all(
        X_train=X_train,
        y_train=y_train,
        model_registry=single_elastic_registry,
    )
    unpenalized_batch = ModelOptimizer.from_config(
        model_config=unpenalized_cfg.model,
        search_spaces=_compact_search_spaces(),
        splitter=splitter,
    ).optimize_all(
        X_train=X_train,
        y_train=y_train,
        model_registry=single_elastic_registry,
    )

    # 검증 (Assert) — 분할 누수 차단, HPO+NRMSE 소프트 페널티+Post-HPO 감사, Holdout 단측 HAC>=1.32·동적 캡·Fail-Closed 및 qualified_model_names 정합성
    assert len(walk_forward_folds) == cv_cfg.n_splits
    for X_tr_fold, y_tr_fold, X_val_fold, y_val_fold in walk_forward_folds:
        assert X_tr_fold.index.max() < X_val_fold.index.min()
        assert y_tr_fold.index.max() < y_val_fold.index.min()
        assert X_val_fold.index.max() < X_test.index.min()

    # NRMSE 소프트 페널티 배선 및 ModelOptimizer.from_config -> WalkForwardOptimizer 경로 실작동 검증
    assert cfg.model.optimization.soft_penalty.nrmse_weight == pytest.approx(0.50)
    assert cfg.model.optimization.soft_penalty.nrmse_threshold == pytest.approx(1.0)
    penalized_elastic = penalized_batch.results["ElasticNet"]
    unpenalized_elastic = unpenalized_batch.results["ElasticNet"]
    assert penalized_elastic.best_score < unpenalized_elastic.best_score
    assert penalized_elastic.default_score < unpenalized_elastic.default_score

    assert set(batch_result.results.keys()) == {"ElasticNet", "RandomForest"}
    assert set(batch_result.best_models.keys()) == {"ElasticNet", "RandomForest"}
    assert len(batch_result.leaderboard) == 2

    non_fallback_hpo_count = 0
    for single_res in batch_result.results.values():
        assert single_res.oof_predictions is not None
        assert single_res.y_oof is not None
        assert single_res.oof_predictions.index.equals(single_res.y_oof.index)
        assert single_res.oof_predictions.index.max() < X_test.index.min()
        assert single_res.pbo_report is not None
        assert int(single_res.pbo_report["n_subblocks"]) == 6
        assert single_res.dsr_report is not None
        assert 0.0 <= single_res.dsr <= 1.0

        frozen_std = getattr(single_res.best_model, "pred_std_", None)
        assert frozen_std is not None and np.isfinite(frozen_std) and frozen_std > 0.0

        if single_res.selection_source not in {
            SELECTION_SOURCE_DEFAULT_BASELINE,
            SELECTION_SOURCE_REGULARIZED_BASELINE,
        }:
            non_fallback_hpo_count += 1
            assert single_res.selected_trial_number is not None
            assert single_res.pbo is not None and 0.0 <= single_res.pbo <= 0.50
            assert single_res.bootstrap_report is not None
            assert single_res.bootstrap_report["is_overfit"] is False

    assert non_fallback_hpo_count >= 1

    # Fail-Closed 정책, Holdout 단측 HAC >= 1.32 및 동적 Score 캡 바인딩 검증
    assert selector.allow_fallback is False
    assert selector.statistical_gate.min_holdout_factor_tstat == pytest.approx(1.32)
    assert selector.overfit_gate.max_score_lower_bound is None
    assert selector.evaluator.holding_period == cv_cfg.forecast_horizon
    assert "1차 변동성 레짐 보정" in str(
        champion_result.gate_spec_report.loc["Tier 5: Overfit Gate", "임계 기준 (Threshold)"]
    )
    assert "1.32" in str(
        champion_result.gate_spec_report.loc["Tier 4: Statistical Gate", "임계 기준 (Threshold)"]
    )

    # QUALIFIED 챔피언 및 qualified_model_names 1:1 정합성 검증
    assert champion_result.is_fallback is False
    assert champion_result.fallback_reason is None
    assert len(champion_result.qualified_model_names) >= 1
    assert champion_result.champion_model_name in champion_result.qualified_model_names
    assert (
        champion_result.champion_model
        is batch_result.best_models[champion_result.champion_model_name]
    )

    audit_qualified = tuple(
        str(name)
        for name, row in champion_result.audit_report.iterrows()
        if row["final_verdict"] == "QUALIFIED"
    )
    assert champion_result.qualified_model_names == audit_qualified
    assert set(champion_result.leaderboard.index) == set(
        champion_result.qualified_model_names
    )

    train_target_std = float(y_train.std(ddof=1))
    test_target_std = float(y_test.std(ddof=1))
    for qualified_name in champion_result.qualified_model_names:
        audit_row = champion_result.audit_report.loc[qualified_name]
        assert audit_row["final_verdict"] == "QUALIFIED"
        for gate_col in FIVE_GATE_PASS_COLUMNS:
            assert bool(audit_row[gate_col]) is True
        holdout_metrics = champion_result.evaluation_results[qualified_name].metrics
        assert holdout_metrics[EvaluationMetric.FACTOR_T_STAT] >= 1.32
        cv_nrmse = (
            batch_result.results[qualified_name].tuned_metrics[EvaluationMetric.RMSE]
            / train_target_std
        )
        holdout_nrmse = holdout_metrics[EvaluationMetric.RMSE] / test_target_std
        assert np.isfinite(cv_nrmse) and 0.0 < cv_nrmse <= 1.0
        assert np.isfinite(holdout_nrmse) and 0.0 < holdout_nrmse <= 1.0
        # OverfitGate 동적 Score 캡 분기 진입 조건(cv_score_std > 0) 실충족 검증
        cv_score_std = float(
            batch_result.results[qualified_name].fold_stability_df.loc[
                "Composite Score", "Std (σ)"
            ]
        )
        assert np.isfinite(cv_score_std) and cv_score_std > 0.0

    assert str(champion_result.leaderboard.index[0]) == champion_result.champion_model_name
    assert int(champion_result.leaderboard.iloc[0]["rank"]) == 1
    assert float(champion_result.leaderboard.iloc[0]["composite_score"]) == pytest.approx(
        champion_result.champion_composite_score
    )


# ==============================================================================
# Flow 3. [PBO 과적합 감지 · 1회 Auto-Retry 성공/미해소 폴백 · Fail-Closed vs 폴백 흐름]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_optuna_logging_verbosity")
def test_pbo_auto_retry_regularized_fallback_and_champion_fail_closed_vs_fallback() -> None:
    # 준비 (Arrange) — Auto-Retry 성공 시나리오(seed=13), 미해소 폴백·전원 탈락 시나리오(seed=7 순수 잡음), strict/allow 설정 구성
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.core.ml.xgboost_regressor import XGBoostRegressor
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.optimization.search_space import (
        build_conservative_search_space,
        get_regularized_baseline_params,
    )
    from src.model.optimization.walk_forward_optimizer import (
        SELECTION_SOURCE_AUTO_RETRY_TRIAL,
        SELECTION_SOURCE_REGULARIZED_BASELINE,
        WalkForwardOptimizer,
    )

    base_overrides = {
        "model.optimization.cv.n_splits": 3,
        "model.optimization.cv.forecast_horizon": 5,
        "model.optimization.cv.min_train_ratio": 0.45,
        "model.optimization.hpo.n_trials": 6,
        "model.optimization.hpo.patience": 6,
        "model.validation.pbo.n_subblocks": 6,
        "model.validation.bootstrap.block_size": 10,
        "model.validation.bootstrap.post_hpo_n_bootstraps": 20,
        "model.validation.post_hpo.top_k_candidates": 3,
        "model.validation.post_hpo.fallback_to_default": True,
        "model.validation.post_hpo.enable_pbo_auto_retry": True,
        "model.validation.post_hpo.retry_n_trials_ratio": 0.5,
    }
    strict_cfg = load_config(env="dev", domains=["model"], overrides=base_overrides)
    allow_cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            **base_overrides,
            "model.evaluation.champion_fallback.allow_fallback": True,
        },
    )
    assert strict_cfg.model is not None and allow_cfg.model is not None
    assert strict_cfg.model.evaluation.champion_fallback.allow_fallback is False
    assert allow_cfg.model.evaluation.champion_fallback.allow_fallback is True

    wide_enet_space: dict[str, dict[str, Any]] = {
        "alpha": {"type": "float", "low": 1e-4, "high": 2.0, "log": True},
        "l1_ratio": {"type": "float", "low": 0.05, "high": 0.95, "step": 0.15},
    }
    conservative_enet_space = build_conservative_search_space(
        search_space=wide_enet_space,
        model_name="ElasticNet",
    )
    expected_reg_baseline = get_regularized_baseline_params(
        search_space=wide_enet_space,
        model_name="ElasticNet",
        random_state=strict_cfg.model.optimization.hpo.random_state or 42,
    )

    X_retry_train, y_retry_train = _build_retry_recovery_panel(seed=13, n_train=540)
    X_noise_train, y_noise_train, X_noise_test, y_noise_test = _build_synthetic_panel(
        seed=7,
        n_train=420,
        purged_gap=20,
        n_test=160,
        regime="pure_noise",
    )

    # 실행 (Act) — 1) Auto-Retry 구제(auto_retry_trial)  2) 미해소 시 regularized_baseline(pbo=None)  3) Fail-Closed vs allow_fallback 대조
    retry_success_opt = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space=wide_enet_space,
        model_config=strict_cfg.model,
        model_name="ElasticNet",
    ).optimize(X_train=X_retry_train, y_train=y_retry_train)

    noise_enet_opt = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space=wide_enet_space,
        model_config=strict_cfg.model,
        model_name="ElasticNet",
    ).optimize(X_train=X_noise_train, y_train=y_noise_train)

    noise_xgb_opt = WalkForwardOptimizer.from_config(
        model_class=XGBoostRegressor,
        search_space=_compact_search_spaces()["XGBoost"],
        model_config=strict_cfg.model,
        model_name="XGBoost",
    ).optimize(X_train=X_noise_train, y_train=y_noise_train)

    noise_opt_results = {"ElasticNet": noise_enet_opt, "XGBoost": noise_xgb_opt}
    noise_models = {
        name: res.best_model for name, res in noise_opt_results.items()
    }

    strict_selector = ChampionModelSelector.from_config(strict_cfg.model)
    with pytest.raises(ValueError) as exc_strict_block:
        strict_selector.select_champion(
            models=noise_models,
            X_test=X_noise_test,
            y_test=y_noise_test,
            optimization_results=noise_opt_results,
        )

    allow_selector = ChampionModelSelector.from_config(allow_cfg.model)
    fallback_champion = allow_selector.select_champion(
        models=noise_models,
        X_test=X_noise_test,
        y_test=y_noise_test,
        optimization_results=noise_opt_results,
    )

    # 검증 (Assert) — Auto-Retry 성공·실패 폴백(pbo=None 이중 불이익 차단) 및 Fail-Closed vs allow_fallback 분기 검증
    # (1) 1차 PBO > 0.50 감지 -> 보수 공간 1회 Auto-Retry 성공(auto_retry_trial)
    assert conservative_enet_space["alpha"]["low"] > wide_enet_space["alpha"]["low"]
    assert retry_success_opt.selection_source == SELECTION_SOURCE_AUTO_RETRY_TRIAL
    assert retry_success_opt.study.study_name == "ElasticNet_HPO_Retry"
    assert retry_success_opt.selected_trial_number is not None
    assert retry_success_opt.pbo_report is not None
    assert retry_success_opt.pbo_report["is_overfit"] is False
    assert retry_success_opt.pbo is not None and 0.0 <= retry_success_opt.pbo <= 0.50
    assert retry_success_opt.dsr >= 0.80
    assert retry_success_opt.bootstrap_report is not None
    assert retry_success_opt.bootstrap_report["is_overfit"] is False
    assert (
        conservative_enet_space["alpha"]["low"] - 1e-12
        <= float(retry_success_opt.best_params["alpha"])
        <= conservative_enet_space["alpha"]["high"] + 1e-12
    )

    # (2) 1차 PBO > 0.50 감지 -> Auto-Retry 미해소 -> regularized_baseline 폴백 및 pbo=None 이중 불이익 차단
    assert noise_enet_opt.pbo_report is not None
    assert noise_enet_opt.pbo_report["is_overfit"] is True
    assert float(noise_enet_opt.pbo_report["pbo"]) > 0.50
    assert noise_enet_opt.study.study_name == "ElasticNet_HPO"
    assert noise_enet_opt.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
    assert noise_enet_opt.pbo is None
    assert noise_enet_opt.selected_trial_number is None
    assert noise_enet_opt.best_params == expected_reg_baseline
    assert noise_enet_opt.dsr_report is not None
    assert int(noise_enet_opt.dsr_report["num_trials"]) == 1
    assert noise_enet_opt.bootstrap_report is None
    assert getattr(noise_enet_opt.best_model, "pred_std_", 0.0) > 0.0

    assert noise_xgb_opt.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
    assert noise_xgb_opt.pbo is None
    assert noise_xgb_opt.selected_trial_number is None
    assert noise_xgb_opt.dsr_report is not None
    assert int(noise_xgb_opt.dsr_report["num_trials"]) == 1

    # (3) 전 후보 게이트 미달 시 Fail-Closed(allow_fallback=False) ValueError 차단 vs allow_fallback=True 폴백 분기
    assert "게이트" in str(exc_strict_block.value)
    assert "DISQUALIFIED" in str(exc_strict_block.value)

    assert (fallback_champion.audit_report["final_verdict"] == "DISQUALIFIED").all()
    # regularized_baseline의 pbo=None으로 인해 Holdout Tier 5에서 PBO 이중 불이익이 발생하지 않음을 실증
    assert "PBO" not in str(
        fallback_champion.audit_report.loc["ElasticNet", "key_violations"]
    )
    assert "PBO" not in str(
        fallback_champion.audit_report.loc["XGBoost", "key_violations"]
    )
    assert fallback_champion.is_fallback is True
    assert fallback_champion.qualified_model_names == ()
    assert fallback_champion.fallback_reason is not None
    assert len(fallback_champion.fallback_reason.strip()) > 0
    assert len(fallback_champion.leaderboard) == 1
    assert int(fallback_champion.leaderboard.iloc[0]["rank"]) == 1
    assert (
        str(fallback_champion.leaderboard.index[0])
        == fallback_champion.champion_model_name
    )
    assert fallback_champion.champion_model_name in {"ElasticNet", "XGBoost"}


# ==============================================================================
# Flow 4. [적격/탈락 혼재 · SHAP 공리 감사 · 배포 · qualified 로더 Fail-Closed 인계 흐름]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_optuna_logging_verbosity")
def test_mixed_qualification_shap_audit_deploy_and_qualified_loader_fail_closed(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 비선형 교호작용 패널로 실제 적격(RandomForest·XGBoost)/탈락(ElasticNet) 혼재 결과 생성
    import numpy as np
    import pandas as pd

    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.core.ml.random_forest_regressor import RandomForestRegressor
    from src.model.core.ml.xgboost_regressor import XGBoostRegressor
    from src.model.deployment.single_model_deployer import deploy_single_model
    from src.model.deployment.single_model_loader import load_single_model
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.optimization.model_optimizer import ModelOptimizer
    from src.model.xai.shap_explainer import ShapExplainer

    cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            "model.optimization.cv.n_splits": 3,
            "model.optimization.cv.forecast_horizon": 5,
            "model.optimization.cv.min_train_ratio": 0.45,
            "model.optimization.hpo.n_trials": 4,
            "model.optimization.hpo.patience": 4,
            "model.validation.pbo.n_subblocks": 6,
            "model.validation.bootstrap.block_size": 10,
            "model.validation.bootstrap.post_hpo_n_bootstraps": 20,
            "model.validation.post_hpo.top_k_candidates": 3,
        },
    )
    assert cfg.model is not None

    X_train, y_train, X_test, y_test = _build_synthetic_panel(
        seed=404,
        regime="nonlinear_interaction",
    )
    model_registry = {
        "ElasticNet": ElasticNetRegressor,
        "RandomForest": RandomForestRegressor,
        "XGBoost": XGBoostRegressor,
    }
    batch_result = ModelOptimizer.from_config(
        model_config=cfg.model,
        search_spaces=_compact_search_spaces(),
    ).optimize_all(
        X_train=X_train,
        y_train=y_train,
        model_registry=model_registry,
    )
    champion_result = ChampionModelSelector.from_config(cfg.model).select_champion(
        models=batch_result.best_models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=batch_result.results,
    )
    assert champion_result.is_fallback is False
    qualified_set = set(champion_result.qualified_model_names)
    disqualified_set = set(model_registry.keys()) - qualified_set
    assert len(qualified_set) >= 2
    assert len(disqualified_set) >= 1

    original_preds = {
        name: model.predict(X_test)
        for name, model in batch_result.best_models.items()
    }
    artifact_root = tmp_path / "artifacts"

    # 실행 (Act) — 1) ShapExplainer 감사  2) deploy_single_model 영속화  3) qualified/all 복원  4) 누락·공집합 Fail-Closed 검증
    shap_result = ShapExplainer(
        maximum_background_samples=20,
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

    deployed_dirs = deploy_single_model(
        champion_result=champion_result,
        shap_result=shap_result,
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=batch_result,
        artifact_root=artifact_root,
    )

    loaded_qualified = load_single_model(model="qualified", artifact_root=artifact_root)
    loaded_all = load_single_model(model="all", artifact_root=artifact_root)

    # 격리 사본 1: 적격 모델 바이너리 1종 누락 시 Fail-Closed 차단 검증
    missing_binary_root = tmp_path / "artifacts_missing_binary"
    shutil.copytree(artifact_root, missing_binary_root)
    missing_model_name = champion_result.qualified_model_names[0]
    (missing_binary_root / "models" / f"{missing_model_name}.pkl").unlink()
    with pytest.raises(ValueError) as exc_missing_binary:
        load_single_model(model="qualified", artifact_root=missing_binary_root)

    # 격리 사본 2: qualified_models 공집합 메타데이터 시 Fail-Closed 차단 검증
    empty_qualified_root = tmp_path / "artifacts_empty_qualified"
    shutil.copytree(artifact_root, empty_qualified_root)
    for meta_filename in ("trained_models_metadata.json", "champion_metadata.json"):
        meta_path = empty_qualified_root / "models" / "metadata" / meta_filename
        meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_payload["qualified_models"] = []
        meta_payload["qualified_count"] = 0
        meta_path.write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    with pytest.raises(ValueError) as exc_empty_qualified:
        load_single_model(model="qualified", artifact_root=empty_qualified_root)

    # 검증 (Assert) — SHAP 공리, qualified_models 영속 기록, 적격 전용 복원(탈락 배제) 및 공집합/누락 Fail-Closed 검증
    assert shap_result.additivity_audit.is_axiom_satisfied is True
    assert shap_result.additivity_audit.maximum_absolute_error <= 1e-4
    assert shap_result.shap_values.shape == X_test.shape

    for folder_name in ("models", "evaluation", "xai", "strategy_handoff"):
        assert (artifact_root / folder_name).is_dir()
    trained_meta = json.loads(
        (deployed_dirs["metadata"] / "trained_models_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    champion_meta = json.loads(
        (deployed_dirs["metadata"] / "champion_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(trained_meta["qualified_models"]) == qualified_set
    assert set(trained_meta["disqualified_models"]) == disqualified_set
    assert trained_meta["qualified_count"] == len(qualified_set)
    assert set(champion_meta["qualified_models"]) == qualified_set
    assert set(champion_meta["disqualified_models"]) == disqualified_set
    for name in qualified_set:
        assert trained_meta["models"][name]["final_verdict"] == "QUALIFIED"
    for name in disqualified_set:
        assert trained_meta["models"][name]["final_verdict"] == "DISQUALIFIED"

    # load_single_model("all")에는 전 모델이 존재하나 "qualified"는 탈락 모델을 엄격 배제함
    assert set(loaded_all.models.keys()) == set(model_registry.keys())
    assert set(loaded_qualified.models.keys()) == qualified_set
    assert set(loaded_qualified.qualified_model_names) == qualified_set
    assert disqualified_set.isdisjoint(loaded_qualified.models.keys())
    assert loaded_qualified.xai_summary["max_additivity_axiom_error"] <= 1e-4
    assert not loaded_qualified.feature_importance_report.empty
    assert set(loaded_qualified.feature_importance_report["Feature Name"]) == set(
        X_test.columns
    )

    for q_name in qualified_set:
        restored_pred = loaded_qualified.models[q_name].predict(X_test)
        np.testing.assert_allclose(
            restored_pred.to_numpy(dtype=np.float64),
            original_preds[q_name].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    assert missing_model_name in str(exc_missing_binary.value)
    assert "Fail-Closed" in str(exc_missing_binary.value)
    assert "qualified_models" in str(exc_empty_qualified.value)
    assert "Fail-Closed" in str(exc_empty_qualified.value)
    assert isinstance(loaded_qualified.test_predictions, pd.DataFrame)


# ==============================================================================
# Flow 5. [적격 풀 복원 → Walk-Forward OOF 구축 → 앙상블 최적화 → 이원 HAC 사후 평가 흐름]
# ==============================================================================
@pytest.mark.slow
@pytest.mark.usefixtures("_isolate_optuna_logging_verbosity")
def test_qualified_pool_ensemble_optimization_and_dual_hac_post_evaluation(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 3종 이기종 단일 모델 최적화·배포 후 load_single_model("qualified")로 적격 풀 복원
    import numpy as np
    import pandas as pd

    from src.dataset.walk_forward_splitter import WalkForwardSplitter
    from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
    from src.model.core.ml.random_forest_regressor import RandomForestRegressor
    from src.model.core.ml.xgboost_regressor import XGBoostRegressor
    from src.model.deployment.single_model_deployer import deploy_single_model
    from src.model.deployment.single_model_loader import load_single_model
    from src.model.evaluation.champion_selector import ChampionModelSelector
    from src.model.evaluation.criteria import StatisticalGate, build_evaluation_gates
    from src.model.evaluation.ensemble_evaluator import (
        OPTIMIZED_ENSEMBLE_NAME,
        UNIFORM_ENSEMBLE_NAME,
        evaluate_ensemble,
    )
    from src.model.evaluation.schema import EvaluationMetric
    from src.model.optimization.ensemble_optimizer import optimize_ensemble
    from src.model.optimization.model_optimizer import ModelOptimizer
    from src.model.xai.shap_explainer import ShapExplainer

    cfg = load_config(
        env="dev",
        domains=["model"],
        overrides={
            "model.optimization.cv.n_splits": 3,
            "model.optimization.cv.forecast_horizon": 5,
            "model.optimization.cv.min_train_ratio": 0.45,
            "model.optimization.hpo.n_trials": 3,
            "model.optimization.hpo.patience": 3,
            "model.optimization.ensemble.max_iterations": 12,
            "model.optimization.ensemble.early_stopping_patience": 6,
            "model.validation.pbo.n_subblocks": 6,
            "model.validation.bootstrap.block_size": 10,
            "model.validation.bootstrap.n_bootstraps": 20,
            "model.validation.bootstrap.post_hpo_n_bootstraps": 20,
        },
    )
    assert cfg.model is not None

    X_train, y_train, X_test, y_test = _build_synthetic_panel(seed=508)
    heterogeneous_registry = {
        "ElasticNet": ElasticNetRegressor,
        "RandomForest": RandomForestRegressor,
        "XGBoost": XGBoostRegressor,
    }
    batch_result = ModelOptimizer.from_config(
        model_config=cfg.model,
        search_spaces=_compact_search_spaces(),
    ).optimize_all(
        X_train=X_train,
        y_train=y_train,
        model_registry=heterogeneous_registry,
    )
    champion_result = ChampionModelSelector.from_config(cfg.model).select_champion(
        models=batch_result.best_models,
        X_test=X_test,
        y_test=y_test,
        optimization_results=batch_result.results,
    )
    assert champion_result.is_fallback is False
    assert len(champion_result.qualified_model_names) >= 2

    shap_result = ShapExplainer(
        maximum_background_samples=20,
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
    artifact_root = tmp_path / "artifacts"
    deploy_single_model(
        champion_result=champion_result,
        shap_result=shap_result,
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=batch_result,
        artifact_root=artifact_root,
    )

    # 실행 (Act) — 1) load_single_model("qualified") 복원  2) Walk-Forward OOF 구축  3) optimize_ensemble  4) evaluate_ensemble(실게이트 + 이원 HAC 경계 대조)
    loaded_qualified = load_single_model(model="qualified", artifact_root=artifact_root)
    base_models = loaded_qualified.models
    assert len(base_models) >= 2

    cv_cfg = cfg.model.optimization.cv
    splitter = WalkForwardSplitter(
        n_splits=cv_cfg.n_splits,
        forecast_horizon=cv_cfg.forecast_horizon,
        min_train_ratio=cv_cfg.min_train_ratio,
    )
    fold_pred_frames: list[pd.DataFrame] = []
    fold_target_parts: list[pd.Series] = []
    fold_id_parts: list[pd.Series] = []
    for fold_idx, (X_tr_fold, y_tr_fold, X_val_fold, y_val_fold) in enumerate(
        splitter.split_walk_forward(X=X_train, y=y_train), start=1
    ):
        fold_preds: dict[str, np.ndarray] = {}
        for model_name, restored_model in base_models.items():
            # 복원 모델 원본 오염 방지를 위해 동일 하이퍼파라미터의 새 인스턴스를 Fold별 적합
            fold_clone = type(restored_model)(**restored_model.get_params())
            fold_clone.fit(X_train=X_tr_fold, y_train=y_tr_fold)
            fold_preds[model_name] = fold_clone.predict(X_test=X_val_fold).to_numpy(
                dtype=np.float64
            )
        fold_pred_frames.append(
            pd.DataFrame(fold_preds, index=X_val_fold.index, dtype=np.float64)
        )
        fold_target_parts.append(y_val_fold.astype(np.float64))
        fold_id_parts.append(
            pd.Series(fold_idx, index=X_val_fold.index, dtype=np.int64, name="fold_id")
        )

    oof_predictions = pd.concat(fold_pred_frames, axis=0)
    y_oof = pd.concat(fold_target_parts, axis=0)
    oof_fold_ids = pd.concat(fold_id_parts, axis=0)
    test_predictions = pd.DataFrame(
        {
            name: model.predict(X_test).to_numpy(dtype=np.float64)
            for name, model in base_models.items()
        },
        index=X_test.index,
        dtype=np.float64,
    )
    assert oof_predictions.index.max() < test_predictions.index.min()

    gates = build_evaluation_gates(cfg.model.evaluation)
    opt_pkg = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        model_config=cfg.model,
    )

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

    # OOF 양측 vs Holdout 단측 HAC 임계치 분리를 동일 예측 행렬 위에서 직접 대조 검증
    observed_oof_t = float(
        eval_report["oof_results"][OPTIMIZED_ENSEMBLE_NAME].metrics[
            EvaluationMetric.FACTOR_T_STAT
        ]
    )
    observed_test_t = float(
        eval_report["test_results"][OPTIMIZED_ENSEMBLE_NAME].metrics[
            EvaluationMetric.FACTOR_T_STAT
        ]
    )
    bracketing_stat_gate = StatisticalGate(
        min_factor_tstat=max(observed_oof_t, observed_test_t) + 0.50,
        min_holdout_factor_tstat=max(
            0.0, min(observed_oof_t, observed_test_t) - 0.50
        ),
    )
    dual_hac_probe_report = evaluate_ensemble(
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
        stat_gate=bracketing_stat_gate,
        overfit_gate=gates["overfit_gate"],
    )

    # 검증 (Assert) — 적격 풀 복원, 앙상블 패키지 12키·PBO·가지치기, OOF 동결 스케일, 이원 HAC, Ablation·다각화·우월성 검정 정합성
    assert set(base_models.keys()) == set(loaded_qualified.qualified_model_names)
    assert set(opt_pkg.keys()) == EXPECTED_ENSEMBLE_PACKAGE_KEYS

    n_qualified = len(base_models)
    for model_name in base_models:
        assert opt_pkg["initial_weights"][model_name] == pytest.approx(1.0 / n_qualified)
        assert opt_pkg["optimal_weights"][model_name] >= 0.0
    assert sum(opt_pkg["optimal_weights"].values()) == pytest.approx(1.0)
    assert (
        len(opt_pkg["active_models"])
        >= cfg.model.optimization.pruning.min_surviving_models
    )
    active_set = set(opt_pkg["active_models"])
    dropped_set = set(opt_pkg["dropped_models"])
    assert active_set | dropped_set == set(base_models.keys())
    assert active_set.isdisjoint(dropped_set)
    for active_name in opt_pkg["active_models"]:
        assert opt_pkg["optimal_weights"][active_name] > 0.0
    for dropped_name in opt_pkg["dropped_models"]:
        assert opt_pkg["optimal_weights"][dropped_name] == pytest.approx(0.0)
    assert len(opt_pkg["trial_history"]) >= 1
    assert {
        "search_mode",
        "dsr_probability",
        "dsr_is_overfit",
        "bootstrap_evaluated",
        "bootstrap_is_overfit",
        "oob_ci_lower",
        "oob_loss_ratio",
    }.issubset(opt_pkg["trial_history"][0].keys())
    assert opt_pkg["pbo_report"] is not None
    assert int(opt_pkg["pbo_report"]["n_subblocks"]) == 6
    assert 0.0 <= float(opt_pkg["pbo_report"]["pbo"]) <= 1.0
    assert float(opt_pkg["metadata"]["pbo"]) == pytest.approx(
        float(opt_pkg["pbo_report"]["pbo"])
    )
    assert opt_pkg["best_composite_score"] >= opt_pkg["baseline_composite_score"]
    assert {
        "pruned_weights",
        "threshold_pruning",
        "backward_elimination_history",
        "updated_trial_sharpes",
    }.issubset(opt_pkg["pruning_summary"].keys())

    # OOF 동결 스케일(Look-Ahead Bias 차단) 정합성 검증
    oof_ens_pred = eval_report["oof_results"][OPTIMIZED_ENSEMBLE_NAME].predictions
    expected_frozen_std = float(np.std(oof_ens_pred.to_numpy(dtype=np.float64), ddof=1))
    assert eval_report["frozen_scales"]["pred_stds"][
        OPTIMIZED_ENSEMBLE_NAME
    ] == pytest.approx(expected_frozen_std, rel=1e-12, abs=1e-12)
    assert eval_report["frozen_scales"]["cv_target_std"] == pytest.approx(
        float(y_oof.std(ddof=1))
    )
    assert eval_report["frozen_scales"]["test_target_std"] == pytest.approx(
        float(y_test.std(ddof=1))
    )

    # OOF 양측 1.96 vs Holdout 단측 1.32 이원 HAC 및 감사·리더보드 정합성 검증
    oof_audit = eval_report["oof_audit_report"]
    test_audit = eval_report["test_audit_report"]
    overfit_table = eval_report["overfit_diagnostics_table"]
    assert test_audit is not None and overfit_table is not None
    assert eval_report["ensemble_verdict"] == "QUALIFIED"
    assert eval_report["ensemble_verdict"] == str(
        test_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "final_verdict"]
    )
    assert bool(test_audit.loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"]) is True
    assert OPTIMIZED_ENSEMBLE_NAME in eval_report["test_leaderboard"].index
    assert float(overfit_table.loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"]) == pytest.approx(
        float(opt_pkg["pbo_report"]["pbo"])
    )

    for candidate_name in eval_report["oof_results"]:
        oof_tstat = eval_report["oof_results"][candidate_name].metrics[
            EvaluationMetric.FACTOR_T_STAT
        ]
        test_tstat = eval_report["test_results"][candidate_name].metrics[
            EvaluationMetric.FACTOR_T_STAT
        ]
        assert bool(oof_audit.loc[candidate_name, "stat_gate_pass"]) is (
            oof_tstat >= gates["statistical_gate"].min_factor_tstat
        )
        assert bool(test_audit.loc[candidate_name, "stat_gate_pass"]) is (
            test_tstat >= gates["statistical_gate"].min_holdout_factor_tstat
        )

    assert (
        bool(
            dual_hac_probe_report["oof_audit_report"].loc[
                OPTIMIZED_ENSEMBLE_NAME, "stat_gate_pass"
            ]
        )
        is False
    )
    assert "양측" in str(
        dual_hac_probe_report["oof_audit_report"].loc[
            OPTIMIZED_ENSEMBLE_NAME, "key_violations"
        ]
    )
    assert OPTIMIZED_ENSEMBLE_NAME not in dual_hac_probe_report["oof_leaderboard"].index
    assert (
        bool(
            dual_hac_probe_report["test_audit_report"].loc[
                OPTIMIZED_ENSEMBLE_NAME, "stat_gate_pass"
            ]
        )
        is True
    )
    assert dual_hac_probe_report["ensemble_verdict"] == "QUALIFIED"
    assert dual_hac_probe_report["test_leaderboard"] is not None
    assert (
        OPTIMIZED_ENSEMBLE_NAME
        in dual_hac_probe_report["test_leaderboard"].index
    )

    # Ablation 워터폴 · 다각화(N_eff·잔차 상관행렬) · 우월성 검정(DM·Newey-West HAC) 정합성 검증
    ablation_table = eval_report["ablation_waterfall_table"]
    assert list(ablation_table.index) == [
        "1_best_single_model",
        "2_uniform_baseline",
        "3_pre_pruning_ensemble",
        "4_post_pruning_ensemble",
    ]
    assert {"oof_composite_score", "test_composite_score"}.issubset(
        ablation_table.columns
    )
    assert float(
        ablation_table.loc["4_post_pruning_ensemble", "test_composite_score"]
    ) == pytest.approx(
        eval_report["test_results"][OPTIMIZED_ENSEMBLE_NAME].composite_score
    )

    diversification = eval_report["diversification_summary"]
    active_weights = np.array(
        [opt_pkg["optimal_weights"][m] for m in opt_pkg["active_models"]],
        dtype=np.float64,
    )
    expected_n_eff = float(1.0 / np.sum(active_weights**2))
    assert diversification["effective_model_count"] == pytest.approx(expected_n_eff)
    assert (
        1.0
        <= diversification["effective_model_count"]
        <= len(opt_pkg["active_models"]) + 1e-9
    )
    corr_matrix = diversification["residual_correlation_matrix"]
    np.testing.assert_allclose(np.diag(corr_matrix.to_numpy()), 1.0, atol=1e-12)
    assert np.isfinite(float(diversification["rmse_reduction_pct"]))
    assert np.isfinite(float(diversification["mdd_reduction_pct"]))

    superiority_table = eval_report["superiority_table"]
    assert len(superiority_table) == 4
    assert set(superiority_table["partition"]) == {"test"}
    assert set(superiority_table["loss_metric"]) == {"squared", "absolute"}
    assert set(superiority_table["champion_benchmark"]) == {
        eval_report["metadata"]["best_single_model_name"],
        UNIFORM_ENSEMBLE_NAME,
    }
    assert np.all(np.isfinite(superiority_table["dm_statistic"].to_numpy(dtype=np.float64)))
    assert np.all(
        (superiority_table["dm_p_value"].to_numpy(dtype=np.float64) >= 0.0)
        & (superiority_table["dm_p_value"].to_numpy(dtype=np.float64) <= 1.0)
    )
    np.testing.assert_allclose(
        superiority_table["challenger_nw_tstat"].to_numpy(dtype=np.float64),
        observed_test_t,
        rtol=1e-12,
        atol=1e-12,
    )
