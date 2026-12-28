"""과적합 검증 파사드(OverfitValidator) 호출부 4종 연동 계약 및 회귀 방지 단위 테스트.

대상 호출부:
- WalkForwardOptimizer (walk_forward_optimizer.py)
- optimize_ensemble (ensemble_optimizer.py)
- prune_ensemble_weights (ensemble_pruner.py)
- evaluate_ensemble (ensemble_evaluator.py)
"""

from __future__ import annotations

from collections.abc import Iterator
import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import pytest

from src.config.schemas.model import (
    BootstrapOverfitConfig,
    CrossValidationConfig,
    DsrConfig,
    EnsemblePruningConfig,
    EnsembleSearchConfig,
    EvaluationConfig,
    EvaluationWeightsConfig,
    FactorQualityGateConfig,
    FinanceGateConfig,
    MLValidityGateConfig,
    ModelConfig,
    OptimizationConfig,
    OverfitGateConfig,
    PboConfig,
    PostHpoSelectionConfig,
    SingleHpoConfig,
    SoftPenaltyConfig,
    StatisticalGateConfig,
    ValidationConfig,
)
from src.dataset.walk_forward_splitter import WalkForwardSplitter
from src.exceptions import DatasetSplitExecutionError
from src.model.core.base.abstract_regressor import AbstractRegressor
from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
from src.model.evaluation import metrics
from src.model.evaluation.composite_score import get_trial_score
from src.model.evaluation.criteria import Weights, build_evaluation_gates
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
    evaluate_bootstrap_overfit,
    evaluate_cscv_pbo_overfit,
)
from src.model.optimization.walk_forward_optimizer import (
    SELECTION_SOURCE_BEST_TRIAL,
    SELECTION_SOURCE_DEFAULT_BASELINE,
    SELECTION_SOURCE_FALLBACK_TRIAL,
    SELECTION_SOURCE_REGULARIZED_BASELINE,
    WalkForwardOptimizer,
)


@pytest.fixture(autouse=True)
def _silence_optuna_logs() -> Iterator[None]:
    """테스트 실행 중 Optuna 콘솔 출력을 억제하고 종료 시 원래 레벨로 복원한다."""
    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        yield
    finally:
        optuna.logging.set_verbosity(previous_verbosity)


# ==============================================================================
# Deterministic Lightweight Stubs & Synthetic Data Builders
# ==============================================================================
class _PboAuditStubRegressor(AbstractRegressor):
    """비유한 OOF, 중복 열, 경계 퍼지 민감 변형을 결정론적으로 생성하는 경량 스텁 회귀기."""

    def __init__(
        self,
        model_name: str = "PboAuditStub",
        random_state: int = 42,
        variant: str = "default",
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            variant=variant,
            **hyperparameters,
        )
        self._train_max_index: Any = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[Any] = None,
        **kwargs: Any,
    ) -> "_PboAuditStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        self._train_max_index = X_train.index.max()
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        variant = str(self.hyperparameters.get("variant", "default"))

        sig = aligned["signal"].to_numpy(dtype=np.float64)
        noise = aligned["noise"].to_numpy(dtype=np.float64)
        boundary_flip = aligned["boundary_flip"].to_numpy(dtype=np.float64)

        if variant == "default":
            preds = 0.25 * sig + 0.75 * noise
        elif variant in ("good_a", "good_a_dup"):
            # 비포화 선형 구간에서 모든 서브블록이 일관 우위를 보이도록 설계해 PBO=0.0 유도
            preds = 0.85 * sig + 0.15 * noise
        elif variant == "boundary_sensitive":
            preds = 0.45 * sig + 0.55 * boundary_flip
        elif variant == "nan_oof":
            preds = 0.90 * sig + 0.10 * noise
            is_validation_slice = (
                self._train_max_index is not None
                and aligned.index.min() > self._train_max_index
            )
            if is_validation_slice and len(preds) > 0:
                preds = preds.copy()
                preds[-1] = np.nan
        else:
            preds = 0.40 * sig + 0.60 * noise

        return self._format_prediction_series(preds, aligned.index)


class _TopKFallbackStubRegressor(AbstractRegressor):
    """1위 후보가 OOB 강건성에서 탈락하고 2위 후보가 통과하도록 유도하는 경량 스텁 회귀기."""

    def __init__(
        self,
        model_name: str = "TopKFallbackStub",
        random_state: int = 42,
        tier: str = "default",
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            tier=tier,
            **hyperparameters,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[Any] = None,
        **kwargs: Any,
    ) -> "_TopKFallbackStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        tier = str(self.hyperparameters.get("tier", "default"))
        sig = aligned["signal"].to_numpy(dtype=np.float64)
        noise = aligned["noise"].to_numpy(dtype=np.float64)
        fragile = aligned["fragile"].to_numpy(dtype=np.float64)

        if tier == "default":
            preds = 0.08 * sig + 0.92 * noise
        elif tier == "rank1_fragile":
            preds = fragile
        elif tier == "rank2_steady":
            preds = 0.22 * sig + 0.78 * noise
        elif tier == "weak_a":
            preds = 0.12 * sig + 0.88 * noise
        else:
            preds = 0.05 * sig + 0.95 * noise

        return self._format_prediction_series(preds, aligned.index)


class _DummyBaseModel:
    """앙상블 최적화기 base_models 계약을 충족하는 최소 경량 더미 객체."""

    def __init__(self, name: str) -> None:
        self.model_name = name


def _make_signal_dataset(
    n_samples: int,
    *,
    seed: int = 42,
    horizon: int = 2,
    min_train_ratio: float = 0.50,
) -> Tuple[pd.DataFrame, pd.Series]:
    """비포화 선형 신호와 OOF 경계 퍼지 피처를 포함한 결정론적 시계열 데이터셋을 생성한다."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_samples)
    t = np.arange(n_samples, dtype=np.float64)
    signal = 0.022 * np.sin(2.0 * np.pi * t / 13.0) + rng.normal(
        0.0, 0.014, size=n_samples
    )
    noise = rng.normal(0.0, 0.026, size=n_samples)
    # 비포화 MDA(0.60~0.80)·Rank IC 구간이 형성되도록 현실적 잡음 비율 부여
    y_values = signal + rng.normal(0.0, 0.018, size=n_samples)

    # Walk-Forward OOF 구간(후반 1-min_train_ratio)의 4개 서브블록 경계(우측 끝 horizon-1 행)에
    # 집중 반전 신호를 주입해 purge_gap=h-1 적용 시와 미적용(0) 시의 PBO 점수 행렬이 갈리도록 구성
    boundary_flip = noise.copy()
    oof_start = int(n_samples * min_train_ratio)
    oof_len = n_samples - oof_start
    purge_gap = max(0, horizon - 1)
    if purge_gap > 0 and oof_len >= 16:
        block_size = oof_len // 4
        for block_idx in range(3):
            block_end = oof_start + (block_idx + 1) * block_size
            start = max(oof_start, block_end - purge_gap)
            boundary_flip[start:block_end] = 6.0 * y_values[start:block_end]

    X = pd.DataFrame(
        {
            "signal": signal,
            "noise": noise,
            "boundary_flip": boundary_flip,
        },
        index=dates,
    )
    y = pd.Series(y_values, index=dates, name="target_return")
    return X, y


def _make_ensemble_oof_bundle(
    n_samples: int,
    *,
    seed: int = 101,
    include_inflated_scale: bool = False,
    strong_drag_third: bool = False,
) -> Tuple[Dict[str, _DummyBaseModel], pd.DataFrame, pd.Series]:
    """앙상블 최적화·가지치기·평가용 결정론적 초소형 OOF 번들을 생성한다."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_samples)
    t = np.arange(n_samples, dtype=np.float64)
    true_signal = 0.024 * np.sin(2.0 * np.pi * t / 17.0) + 0.016 * np.cos(
        2.0 * np.pi * t / 29.0
    )
    y_oof = pd.Series(
        true_signal + rng.normal(0.0, 0.016, size=n_samples),
        index=dates,
        name="y_oof",
    )

    m_alpha1 = 0.90 * true_signal + rng.normal(0.0, 0.014, size=n_samples)
    m_alpha2 = 0.80 * true_signal + rng.normal(0.0, 0.018, size=n_samples)
    if include_inflated_scale:
        # 방향성은 유사하되 진폭이 2.8배 팽창해 NRMSE 페널티 임계치(0.65/1.00)를 크게 초과하는 모델
        m_third = 2.80 * true_signal + rng.normal(0.0, 0.040, size=n_samples)
    elif strong_drag_third:
        # 균등 기준선(1/3, 1/3, 1/3)의 점수를 강하게 끌어내려 1회차 탐색 즉시 유효 개선(has_valid_improvement=True) 유도
        m_third = -1.60 * true_signal + rng.normal(0.0, 0.022, size=n_samples)
    else:
        m_third = -0.35 * true_signal + rng.normal(0.0, 0.035, size=n_samples)

    oof_df = pd.DataFrame(
        {
            "m_alpha1": m_alpha1,
            "m_alpha2": m_alpha2,
            "m_third": m_third,
        },
        index=dates,
    )
    base_models = {name: _DummyBaseModel(name) for name in oof_df.columns}
    return base_models, oof_df, y_oof


def _reconstruct_ensemble_trial_matrix(
    oof_predictions: pd.DataFrame,
    optimization_package: Dict[str, Any],
) -> np.ndarray:
    """optimize_ensemble 공개 반환 패키지로부터 초기 기준선 포함 후보 예측 행렬을 정확 복원한다."""
    model_names = list(optimization_package["initial_weights"].keys())
    pred_matrix = oof_predictions.loc[:, model_names].to_numpy(dtype=np.float64)

    columns: List[np.ndarray] = []
    init_w = np.asarray(
        [float(optimization_package["initial_weights"][m]) for m in model_names],
        dtype=np.float64,
    )
    columns.append(pred_matrix @ init_w)

    for entry in optimization_package["trial_history"]:
        w = np.asarray(
            [float(entry["weights"][m]) for m in model_names],
            dtype=np.float64,
        )
        columns.append(pred_matrix @ w)

    return np.column_stack(columns)


# ==============================================================================
# 1. WalkForwardOptimizer <-> OverfitValidator Wiring Tests
# ==============================================================================
def test_wfo_overfit_validator_binding_from_config_overrides_and_readonly_properties() -> None:
    """WalkForwardOptimizer의 OverfitValidator 1:1 바인딩과 10개 위임 @property 읽기 전용 불변식을 검증한다."""
    # 1. 준비(Arrange): 비기본 ModelConfig(MLValidityGate max_rmse_ratio 상속 포함) 및 명시 오버라이드 구성
    custom_config = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.73),
            pbo=PboConfig(max_pbo=0.44, warning_pbo=0.22, n_subblocks=8),
            bootstrap=BootstrapOverfitConfig(
                block_size=18,
                n_bootstraps=14,
                post_hpo_n_bootstraps=26,
                method="cbb",
                ci_alpha=0.15,
                min_oob_ci_lower=-0.05,
                max_oob_loss_ratio=0.38,
            ),
            post_hpo=PostHpoSelectionConfig(
                top_k_candidates=4,
                fallback_to_default=True,
                enable_pbo_auto_retry=False,
                retry_n_trials_ratio=0.4,
            ),
        ),
        evaluation=EvaluationConfig(
            weights=EvaluationWeightsConfig(layer_1_ml=0.40, layer_2_factor=0.60),
            ml_validity_gate=MLValidityGateConfig(min_mda=0.51, max_rmse_ratio=0.88),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(n_splits=3, forecast_horizon=7, min_train_ratio=0.55),
            hpo=SingleHpoConfig(n_trials=6, patience=3, random_state=19),
            soft_penalty=SoftPenaltyConfig(
                nrmse_weight=0.75,
                nrmse_threshold=None,
            ),
        ),
    )

    # 2. 실행(Act): 순수 from_config 생성과 명시 오버라이드(max_pbo 자동 warning_pbo 보정·random_state=0 포함) 생성
    opt_from_cfg = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space={"alpha": {"type": "float", "low": 0.01, "high": 1.0, "log": True}},
        model_config=custom_config,
    )
    override_splitter = WalkForwardSplitter(
        n_splits=2, forecast_horizon=5, min_train_ratio=0.50
    )
    override_weights = Weights(layer_1_ml=0.25, layer_2_factor=0.75)
    opt_overridden = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space={"alpha": {"type": "float", "low": 0.01, "high": 1.0, "log": True}},
        model_config=custom_config,
        splitter=override_splitter,
        weights=override_weights,
        min_dsr_probability=0.61,
        max_pbo=0.20,  # warning_pbo 미지정 -> 0.20 * (0.30 / 0.50) = 0.12로 자동 정합
        pbo_n_subblocks=4,
        bootstrap_block_size=12,
        post_hpo_n_bootstraps=15,
        bootstrap_method=" MBB ",
        ci_alpha=0.12,
        min_oob_ci_lower=-0.20,
        max_oob_loss_ratio=0.55,
        nrmse_weight=1.25,
        nrmse_threshold=0.72,
        random_state=0,
    )

    # 3. 검증(Assert): from_config -> OverfitValidator 1:1 일치 및 10개 위임 @property 읽기·변조 차단 확인
    svc = opt_from_cfg.overfit_validator
    assert svc.min_dsr_probability == pytest.approx(0.73)
    assert svc.max_pbo == pytest.approx(0.44)
    assert svc.warning_pbo == pytest.approx(0.22)
    assert svc.pbo_n_subblocks == 8
    assert svc.block_size == 18
    assert svc.n_bootstraps == 14
    assert svc.post_hpo_n_bootstraps == 26
    assert svc.bootstrap_method == "cbb"
    assert svc.ci_alpha == pytest.approx(0.15)
    assert svc.min_oob_ci_lower == pytest.approx(-0.05)
    assert svc.max_oob_loss_ratio == pytest.approx(0.38)
    assert svc.forecast_horizon == 7
    assert svc.metric_weights == Weights(layer_1_ml=0.40, layer_2_factor=0.60)
    assert svc.nrmse_weight == pytest.approx(0.75)
    assert svc.nrmse_threshold == pytest.approx(0.88)
    assert svc.deduplicate_tol == pytest.approx(DEFAULT_PBO_DEDUPLICATE_TOL)
    assert svc.random_state == 19

    # 10개 위임 @property 읽기 일치 및 외부 setattr 변조 시 AttributeError 차단 검증
    delegated_property_specs: Tuple[Tuple[str, Any, Any], ...] = (
        ("min_dsr_probability", svc.min_dsr_probability, 0.99),
        ("max_pbo", svc.max_pbo, 0.99),
        ("warning_pbo", svc.warning_pbo, 0.01),
        ("pbo_n_subblocks", svc.pbo_n_subblocks, 16),
        ("bootstrap_block_size", svc.block_size, 99),
        ("post_hpo_n_bootstraps", svc.post_hpo_n_bootstraps, 999),
        ("bootstrap_method", svc.bootstrap_method, "mbb"),
        ("ci_alpha", svc.ci_alpha, 0.49),
        ("min_oob_ci_lower", svc.min_oob_ci_lower, 9.0),
        ("max_oob_loss_ratio", svc.max_oob_loss_ratio, 0.99),
    )
    assert len(delegated_property_specs) == 10
    for prop_name, expected_val, mutated_val in delegated_property_specs:
        assert getattr(opt_from_cfg, prop_name) == expected_val
        with pytest.raises(AttributeError):
            setattr(opt_from_cfg, prop_name, mutated_val)
        assert getattr(opt_from_cfg, prop_name) == expected_val

    # 명시 오버라이드가 OverfitValidator와 위임 프로퍼티에 정확히 반영되고 random_state=0이 보존됨을 확인
    svc_ov = opt_overridden.overfit_validator
    assert svc_ov.min_dsr_probability == pytest.approx(0.61)
    assert svc_ov.max_pbo == pytest.approx(0.20)
    assert svc_ov.warning_pbo == pytest.approx(0.12)
    assert svc_ov.pbo_n_subblocks == 4
    assert svc_ov.block_size == 12
    assert svc_ov.n_bootstraps == 14
    assert svc_ov.post_hpo_n_bootstraps == 15
    assert svc_ov.bootstrap_method == "mbb"
    assert svc_ov.ci_alpha == pytest.approx(0.12)
    assert svc_ov.min_oob_ci_lower == pytest.approx(-0.20)
    assert svc_ov.max_oob_loss_ratio == pytest.approx(0.55)
    assert svc_ov.forecast_horizon == 5
    assert svc_ov.metric_weights == override_weights
    assert svc_ov.nrmse_weight == pytest.approx(1.25)
    assert svc_ov.nrmse_threshold == pytest.approx(0.72)
    assert svc_ov.random_state == 0
    assert opt_overridden.warning_pbo == pytest.approx(0.12)
    assert opt_overridden.bootstrap_method == "mbb"


def test_wfo_overfit_validator_pbo_filters_nonfinite_applies_purge_dedup_and_post_hpo_splits() -> None:
    """WalkForwardOptimizer가 OverfitValidator를 통해 비유한 OOF 필터링·중복제거·경계 퍼지·Post-HPO 분할을 일관 호출함을 검증한다."""
    # 1. 준비(Arrange): OOF=160행, h=8(purge_gap=7, min_block=24, with_purge=31), S=6 요청으로
    # purge_gap=7이면 4블록(160//31=5->4), purge_gap=0이면 6블록(160//24=6)으로 분기되도록 구성
    horizon = 8
    X_train, y_train = _make_signal_dataset(
        n_samples=320, seed=77, horizon=horizon, min_train_ratio=0.50
    )
    cfg = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.05),
            pbo=PboConfig(max_pbo=0.95, warning_pbo=0.80, n_subblocks=6),
            bootstrap=BootstrapOverfitConfig(
                block_size=32,
                n_bootstraps=10,
                post_hpo_n_bootstraps=15,
                method="cbb",
                ci_alpha=0.10,
                min_oob_ci_lower=-3.0,
                max_oob_loss_ratio=1.0,
            ),
            post_hpo=PostHpoSelectionConfig(
                top_k_candidates=4,
                fallback_to_default=True,
                enable_pbo_auto_retry=False,
            ),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(
                n_splits=2,
                forecast_horizon=horizon,
                min_train_ratio=0.50,
            ),
            hpo=SingleHpoConfig(n_trials=12, patience=0, random_state=42),
        ),
    )
    search_space = {
        "variant": {
            "type": "categorical",
            "choices": ["good_a", "good_a_dup", "boundary_sensitive", "nan_oof"],
        }
    }
    optimizer = WalkForwardOptimizer.from_config(
        model_class=_PboAuditStubRegressor,
        search_space=search_space,
        model_config=cfg,
    )

    # 2. 실행(Act): 전체 Walk-Forward HPO 및 Post-HPO 선별 실행
    result = optimizer.optimize(X_train=X_train, y_train=y_train)

    # 3. 검증(Assert): 비유한 OOF Trial 제외 + 중복 열 축소 + purge_gap=h-1 경계(6->4블록) 오라클 일치 + post_hpo_n_bootstraps(15) 확인
    completed_trials = [
        t
        for t in result.study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and t.value is not None
        and np.isfinite(float(t.value))
    ]
    seen_variants = [str(t.params["variant"]) for t in completed_trials]
    assert "nan_oof" in seen_variants
    assert "good_a" in seen_variants
    assert "good_a_dup" in seen_variants
    assert "boundary_sensitive" in seen_variants

    assert result.pbo_report is not None
    assert result.y_oof is not None
    # 비유한 nan_oof 제외 및 good_a == good_a_dup 중복 제거 후 고유 유효 Trial은 정확히 2개(good_a, boundary_sensitive)
    assert result.pbo_report["n_trials"] == 2
    assert result.pbo_report["n_trials"] < len(
        [v for v in seen_variants if v != "nan_oof"]
    )
    # purge_gap=7 미적용(0) 회귀 시 n_subblocks==6이 되므로 4블록 축소 단언으로 경계 퍼지 활성 직접 입증
    assert result.pbo_report["n_subblocks"] == 4
    assert result.pbo_report["n_combinations"] == 6
    assert result.selection_source == SELECTION_SOURCE_BEST_TRIAL
    assert result.best_params["variant"] in ("good_a", "good_a_dup")

    # 독립 OverfitValidator.evaluate_pbo 오라클과 비트 수준 정합성 확인 (purge_gap=0 대조군과 분기 확인)
    y_oof_values = result.y_oof.to_numpy(dtype=np.float64)
    oof_X = X_train.loc[result.y_oof.index]
    sig_oof = oof_X["signal"].to_numpy(dtype=np.float64)
    noise_oof = oof_X["noise"].to_numpy(dtype=np.float64)
    flip_oof = oof_X["boundary_flip"].to_numpy(dtype=np.float64)
    variant_to_oof = {
        "good_a": 0.85 * sig_oof + 0.15 * noise_oof,
        "good_a_dup": 0.85 * sig_oof + 0.15 * noise_oof,
        "boundary_sensitive": 0.45 * sig_oof + 0.55 * flip_oof,
    }
    finite_oof_columns = [
        variant_to_oof[str(t.params["variant"])]
        for t in sorted(completed_trials, key=lambda t: t.number)
        if str(t.params["variant"]) != "nan_oof"
    ]
    finite_matrix = np.column_stack(finite_oof_columns)
    target_std = float(np.std(y_train.to_numpy(dtype=np.float64), ddof=1))

    oracle_pbo = optimizer.overfit_validator.evaluate_pbo(
        y_true=y_oof_values,
        trial_predictions=finite_matrix,
        target_std=target_std,
        safe_skip=True,
    )
    unpurged_pbo = evaluate_cscv_pbo_overfit(
        y_true=y_oof_values,
        trial_predictions=finite_matrix,
        n_subblocks=6,
        max_pbo=0.95,
        warning_pbo=0.80,
        forecast_horizon=horizon,
        target_std=target_std,
        purge_gap=0,
        deduplicate_tol=DEFAULT_PBO_DEDUPLICATE_TOL,
    )
    assert oracle_pbo is not None
    assert unpurged_pbo["n_subblocks"] == 6
    assert result.pbo == pytest.approx(oracle_pbo["pbo"])
    assert result.pbo_report["n_subblocks"] == oracle_pbo["n_subblocks"]
    np.testing.assert_allclose(result.pbo_report["logits"], oracle_pbo["logits"])
    np.testing.assert_allclose(
        result.pbo_report["oos_relative_ranks"],
        oracle_pbo["oos_relative_ranks"],
    )

    # Post-HPO 부트스트랩 분할이 n_bootstraps(10)가 아닌 post_hpo_n_bootstraps(15)로 실행되었는지 확인
    assert result.bootstrap_report is not None
    assert result.bootstrap_report["n_splits"] == 15
    assert result.bootstrap_report["oob_scores"].shape == (15,)
    assert result.dsr_report is not None
    assert result.dsr_report["num_trials"] == len(completed_trials)


def test_wfo_elasticnet_dual_guard_and_fallback_k1_dsr_consistency() -> None:
    """경량 ElasticNetRegressor로 Top-K 통과, 강정규화 폴백 K=1 DSR 및 Default 폴백 K=1 DSR 계약을 검증한다."""
    # 1. 준비(Arrange): OOF=140행(Purged OOB >= 40 충족) 비포화 선형 데이터셋과 ElasticNetRegressor 구성
    X_train, y_train = _make_signal_dataset(
        n_samples=280, seed=13, horizon=2, min_train_ratio=0.50
    )
    X_linear = X_train[["signal", "noise"]].copy()
    search_space = {
        "alpha": {"type": "float", "low": 1e-4, "high": 0.05, "log": True},
        "l1_ratio": {"type": "float", "low": 0.05, "high": 0.95},
    }

    def _build_cfg(*, min_oob_ci_lower: float) -> ModelConfig:
        return ModelConfig(
            validation=ValidationConfig(
                dsr=DsrConfig(min_probability=0.05),
                pbo=PboConfig(max_pbo=0.95, warning_pbo=0.80, n_subblocks=4),
                bootstrap=BootstrapOverfitConfig(
                    block_size=16,
                    n_bootstraps=10,
                    post_hpo_n_bootstraps=13,
                    method="cbb",
                    ci_alpha=0.10,
                    min_oob_ci_lower=min_oob_ci_lower,
                    max_oob_loss_ratio=1.0,
                ),
                post_hpo=PostHpoSelectionConfig(
                    top_k_candidates=2,
                    fallback_to_default=True,
                    enable_pbo_auto_retry=False,
                ),
            ),
            optimization=OptimizationConfig(
                cv=CrossValidationConfig(
                    n_splits=2, forecast_horizon=2, min_train_ratio=0.50
                ),
                hpo=SingleHpoConfig(n_trials=4, patience=0, random_state=7),
            ),
        )

    opt_pass = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space=search_space,
        model_config=_build_cfg(min_oob_ci_lower=-5.0),
    )
    opt_reg_fallback = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space=search_space,
        model_config=_build_cfg(min_oob_ci_lower=99.0),
    )
    opt_default_fallback = WalkForwardOptimizer.from_config(
        model_class=ElasticNetRegressor,
        search_space={},
        model_config=_build_cfg(min_oob_ci_lower=99.0),
    )

    # 2. 실행(Act): 통과 경로, 강정규화 기준선 폴백, 빈 탐색 공간 Default 폴백 실행
    res_pass = opt_pass.optimize(X_train=X_linear, y_train=y_train)
    res_reg = opt_reg_fallback.optimize(X_train=X_linear, y_train=y_train)
    res_def = opt_default_fallback.optimize(X_train=X_linear, y_train=y_train)

    # 3. 검증(Assert): 통과 시 Post-HPO 리포트 일관성, 폴백 시 Double Jeopardy 차단(pbo=None) 및 K=1 DSR 오라클 일치 확인
    assert res_pass.selection_source == SELECTION_SOURCE_BEST_TRIAL
    assert res_pass.bootstrap_report is not None
    assert res_pass.bootstrap_report["n_splits"] == 13
    assert res_pass.dsr_report is not None
    assert res_pass.dsr_report["num_trials"] == res_pass.trials_executed
    assert res_pass.pbo_report is not None
    assert res_pass.pbo == pytest.approx(res_pass.pbo_report["pbo"])

    assert res_reg.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
    assert res_reg.selected_trial_number is None
    assert res_reg.pbo is None
    assert res_reg.pbo_report is not None
    assert res_reg.bootstrap_report is None
    assert res_reg.dsr_report is not None
    assert res_reg.dsr_report["num_trials"] == 1
    assert res_reg.y_oof is not None and res_reg.oof_predictions is not None
    reg_sharpe = float(
        metrics.signal_sharpe(
            y_true=res_reg.y_oof.to_numpy(dtype=np.float64),
            y_pred=res_reg.oof_predictions.to_numpy(dtype=np.float64),
            holding_period=2,
            annual_days=252.0,
        )
    )
    oracle_reg_dsr = opt_reg_fallback.overfit_validator.evaluate_dsr(
        y_true=res_reg.y_oof,
        y_pred=res_reg.oof_predictions,
        trial_sharpes=[reg_sharpe],
    )
    assert res_reg.dsr == pytest.approx(oracle_reg_dsr["dsr_probability"])

    assert res_def.selection_source == SELECTION_SOURCE_DEFAULT_BASELINE
    assert res_def.best_params == {}
    assert res_def.pbo is None
    assert res_def.bootstrap_report is None
    assert res_def.dsr_report is not None
    assert res_def.dsr_report["num_trials"] == 1
    assert res_def.y_oof is not None and res_def.oof_predictions is not None
    def_sharpe = float(
        metrics.signal_sharpe(
            y_true=res_def.y_oof.to_numpy(dtype=np.float64),
            y_pred=res_def.oof_predictions.to_numpy(dtype=np.float64),
            holding_period=2,
            annual_days=252.0,
        )
    )
    oracle_def_dsr = opt_default_fallback.overfit_validator.evaluate_dsr(
        y_true=res_def.y_oof,
        y_pred=res_def.oof_predictions,
        trial_sharpes=[def_sharpe],
    )
    assert res_def.dsr == pytest.approx(oracle_def_dsr["dsr_probability"])


def test_wfo_topk_dual_guard_reuses_single_post_hpo_split_and_selects_rank2_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Top-K 순회 중 1위 후보가 OOB 가드레일에서 기각되고 2위가 fallback_trial로 채택되며 분할·기준선 캐시가 재사용됨을 검증한다."""
    # 1. 준비(Arrange): OOF=180행에서 rank1_fragile이 CV 1위(앞 75% 극강, 말단 25% 반전)이지만
    # Purged OOB 하위 신뢰하한에서 기각되고, 2위 rank2_steady가 캐시를 재사용하며 fallback_trial로 채택되도록 구성
    X_train, y_train = _make_signal_dataset(
        n_samples=360, seed=55, horizon=2, min_train_ratio=0.50
    )
    X_train = X_train.copy()
    oof_start = 180
    y_all = y_train.to_numpy(dtype=np.float64)
    fragile = y_all.copy()
    fragile[oof_start + 130 :] = -y_all[oof_start + 130 :]
    X_train["fragile"] = fragile

    cfg = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.05),
            pbo=PboConfig(max_pbo=0.80, warning_pbo=0.60, n_subblocks=4),
            bootstrap=BootstrapOverfitConfig(
                block_size=30,
                n_bootstraps=10,
                post_hpo_n_bootstraps=14,
                method="cbb",
                ci_alpha=0.10,
                min_oob_ci_lower=0.0,
                max_oob_loss_ratio=0.45,
            ),
            post_hpo=PostHpoSelectionConfig(
                top_k_candidates=6,
                fallback_to_default=True,
                enable_pbo_auto_retry=False,
            ),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(
                n_splits=3, forecast_horizon=2, min_train_ratio=0.50
            ),
            hpo=SingleHpoConfig(n_trials=8, patience=0, random_state=11),
            soft_penalty=SoftPenaltyConfig(
                robustness_penalty_lambda=0.0,
                rir_weight=0.0,
                mdd_weight=0.0,
                tstat_weight=0.0,
                nrmse_weight=0.0,
            ),
        ),
    )
    optimizer = WalkForwardOptimizer.from_config(
        model_class=_TopKFallbackStubRegressor,
        search_space={
            "tier": {
                "type": "categorical",
                "choices": ["rank1_fragile", "rank2_steady", "weak_a", "weak_b"],
            }
        },
        model_config=cfg,
    )

    # 실제 실행 로직을 변경하지 않는 투명 호출 기록 스파이로 분할 1회 생성 및 기준선 캐시 재사용 관찰
    split_calls: List[bool] = []
    dual_guard_baseline_flags: List[Tuple[bool, bool]] = []
    orig_prepare = OverfitValidator.prepare_bootstrap_splits
    orig_dual_guard = OverfitValidator.evaluate_candidate_dual_guard

    def _record_prepare(self: OverfitValidator, *args: Any, **kwargs: Any) -> Any:
        split_calls.append(bool(kwargs.get("for_post_hpo", False)))
        return orig_prepare(self, *args, **kwargs)

    def _record_dual_guard(self: OverfitValidator, *args: Any, **kwargs: Any) -> Any:
        dual_guard_baseline_flags.append(
            (
                kwargs.get("baseline_predictions") is not None,
                kwargs.get("baseline_oob_scores") is not None,
            )
        )
        return orig_dual_guard(self, *args, **kwargs)

    monkeypatch.setattr(OverfitValidator, "prepare_bootstrap_splits", _record_prepare)
    monkeypatch.setattr(
        OverfitValidator, "evaluate_candidate_dual_guard", _record_dual_guard
    )

    # 2. 실행(Act): Walk-Forward HPO 및 Top-K 이중 가드레일 실행
    result = optimizer.optimize(X_train=X_train, y_train=y_train)

    # 3. 검증(Assert): 1위 기각 -> 2위 fallback_trial 채택, Post-HPO 분할 1회 생성 및 기준선 캐시 재사용 확인
    assert split_calls == [True]
    assert result.selection_source == SELECTION_SOURCE_FALLBACK_TRIAL
    assert result.best_params["tier"] == "rank2_steady"
    assert result.bootstrap_report is not None
    assert result.bootstrap_report["n_splits"] == 14
    assert result.bootstrap_report["is_overfit"] is False
    # 1위(캐시 미존재 -> baseline_predictions 전달) 이후 후속 Top-K 후보들은 캐싱된 baseline_oob_scores 재사용
    assert len(dual_guard_baseline_flags) >= 2
    assert dual_guard_baseline_flags[0] == (True, False)
    assert all(flag == (False, True) for flag in dual_guard_baseline_flags[1:])


def test_wfo_short_oof_safely_skips_dsr_pbo_and_bootstrap_via_overfit_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """단기 OOF(N_oof=20 < h*5=25)에서 WalkForwardOptimizer가 run_dsr=False·trial_sharpes=None으로 안전 스킵함을 검증한다."""
    # 1. 준비(Arrange): n_samples=40, h=5, min_train_ratio=0.50 -> N_oof=20(< 25) 초소형 Toy 데이터 및 투명 스파이 구성
    horizon = 5
    X_train, y_train = _make_signal_dataset(
        n_samples=40, seed=91, horizon=horizon, min_train_ratio=0.50
    )
    cfg = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.80),
            pbo=PboConfig(max_pbo=0.50, warning_pbo=0.30, n_subblocks=4),
            bootstrap=BootstrapOverfitConfig(
                block_size=6,
                n_bootstraps=10,
                post_hpo_n_bootstraps=12,
                method="cbb",
                ci_alpha=0.10,
                min_oob_ci_lower=0.0,
                max_oob_loss_ratio=0.45,
            ),
            post_hpo=PostHpoSelectionConfig(
                top_k_candidates=3,
                fallback_to_default=True,
                enable_pbo_auto_retry=False,
            ),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(
                n_splits=2, forecast_horizon=horizon, min_train_ratio=0.50
            ),
            hpo=SingleHpoConfig(n_trials=3, patience=0, random_state=42),
        ),
    )
    optimizer = WalkForwardOptimizer.from_config(
        model_class=_PboAuditStubRegressor,
        search_space={
            "variant": {
                "type": "categorical",
                "choices": ["good_a", "boundary_sensitive"],
            }
        },
        model_config=cfg,
    )

    recorded_dual_guards: List[Tuple[Any, Any, Any]] = []
    orig_dual_guard = OverfitValidator.evaluate_candidate_dual_guard

    def _record_dual_guard(self: OverfitValidator, *args: Any, **kwargs: Any) -> Any:
        recorded_dual_guards.append(
            (
                kwargs.get("run_dsr"),
                kwargs.get("trial_sharpes"),
                kwargs.get("run_bootstrap"),
            )
        )
        return orig_dual_guard(self, *args, **kwargs)

    monkeypatch.setattr(
        OverfitValidator, "evaluate_candidate_dual_guard", _record_dual_guard
    )

    # 2. 실행(Act): 단기 OOF 조건에서 전체 Walk-Forward HPO 실행
    result = optimizer.optimize(X_train=X_train, y_train=y_train)

    # 3. 검증(Assert): 예외 없이 완료되며 DSR·PBO·Bootstrap 안전 스킵 및 run_dsr=False·trial_sharpes=None 전달 확인
    assert result.y_oof is not None and len(result.y_oof) == 20
    assert result.selection_source == SELECTION_SOURCE_BEST_TRIAL
    assert result.dsr_report is None
    assert result.dsr == pytest.approx(1.0)
    assert result.pbo_report is None
    assert result.pbo is None
    assert result.bootstrap_report is None
    assert recorded_dual_guards == [(False, None, False)]


# ==============================================================================
# 2. ensemble_optimizer <-> OverfitValidator Wiring & Regression Tests
# ==============================================================================
def test_ensemble_optimizer_propagates_soft_penalty_nrmse_and_ml_gate_fallback_to_pbo() -> None:
    """optimize_ensemble이 soft_penalty.nrmse_weight/nrmse_threshold 및 max_rmse_ratio 상속값을 PBO에 일관 전파함을 검증한다."""
    # 1. 준비(Arrange): 진폭 과팽창 모델이 포함된 OOF와 NRMSE 설정만 다른 3종 ModelConfig 준비
    base_models, oof_df, y_oof = _make_ensemble_oof_bundle(
        n_samples=120,
        seed=202,
        include_inflated_scale=True,
    )

    def _build_cfg(
        *,
        nrmse_weight: float,
        nrmse_threshold: Optional[float],
        max_rmse_ratio: float,
    ) -> ModelConfig:
        return ModelConfig(
            validation=ValidationConfig(
                dsr=DsrConfig(min_probability=0.05),
                pbo=PboConfig(max_pbo=0.60, warning_pbo=0.35, n_subblocks=4),
                bootstrap=BootstrapOverfitConfig(
                    block_size=14,
                    n_bootstraps=10,
                    method="cbb",
                    ci_alpha=0.10,
                    min_oob_ci_lower=-3.0,
                    max_oob_loss_ratio=1.0,
                ),
            ),
            evaluation=EvaluationConfig(
                ml_validity_gate=MLValidityGateConfig(
                    min_mda=0.50,
                    max_rmse_ratio=max_rmse_ratio,
                ),
            ),
            optimization=OptimizationConfig(
                cv=CrossValidationConfig(forecast_horizon=3),
                soft_penalty=SoftPenaltyConfig(
                    nrmse_weight=nrmse_weight,
                    nrmse_threshold=nrmse_threshold,
                ),
                ensemble=EnsembleSearchConfig(
                    max_iterations=8,
                    early_stopping_patience=8,
                    random_state=42,
                ),
                pruning=EnsemblePruningConfig(
                    min_surviving_models=2,
                    min_weight_threshold=0.0,
                    score_drop_tolerance=0.0,
                ),
            ),
        )

    cfg_zero_penalty = _build_cfg(
        nrmse_weight=0.0, nrmse_threshold=0.65, max_rmse_ratio=1.00
    )
    cfg_explicit = _build_cfg(
        nrmse_weight=6.0, nrmse_threshold=0.65, max_rmse_ratio=1.00
    )
    cfg_inherited = _build_cfg(
        nrmse_weight=6.0, nrmse_threshold=None, max_rmse_ratio=0.65
    )

    # 2. 실행(Act): 동일 시드·데이터에서 3종 설정으로 optimize_ensemble 수행
    pkg_zero = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_df,
        y_oof=y_oof,
        model_config=cfg_zero_penalty,
    )
    pkg_explicit = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_df,
        y_oof=y_oof,
        model_config=cfg_explicit,
    )
    pkg_inherited = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_df,
        y_oof=y_oof,
        model_config=cfg_inherited,
    )

    # 3. 검증(Assert): 탐색 궤적 동일, 명시/상속 PBO 완전 일치, 무페널티 대비 로짓 분기 및 독립 오라클 일치 확인
    assert pkg_zero["pbo_report"] is not None
    assert pkg_explicit["pbo_report"] is not None
    assert pkg_inherited["pbo_report"] is not None

    trial_matrix = _reconstruct_ensemble_trial_matrix(oof_df, pkg_explicit)
    np.testing.assert_allclose(
        trial_matrix,
        _reconstruct_ensemble_trial_matrix(oof_df, pkg_zero),
    )
    np.testing.assert_allclose(
        trial_matrix,
        _reconstruct_ensemble_trial_matrix(oof_df, pkg_inherited),
    )

    # 명시적 nrmse_threshold=0.65 와 ml_validity_gate.max_rmse_ratio=0.65 상속이 동일한 PBO 결과를 산출
    assert pkg_explicit["pbo_report"]["pbo"] == pytest.approx(
        pkg_inherited["pbo_report"]["pbo"]
    )
    np.testing.assert_allclose(
        pkg_explicit["pbo_report"]["logits"],
        pkg_inherited["pbo_report"]["logits"],
    )

    # 독립 OverfitValidator.from_config 오라클과 일치하며 nrmse_weight=0.0과 실질적으로 다른 로짓을 산출(뮤테이션 민감)
    oracle_inherited = OverfitValidator.from_config(cfg_inherited).evaluate_pbo(
        y_true=y_oof,
        trial_predictions=trial_matrix,
        target_std=1.0,
        safe_skip=True,
    )
    oracle_zero = OverfitValidator.from_config(cfg_zero_penalty).evaluate_pbo(
        y_true=y_oof,
        trial_predictions=trial_matrix,
        target_std=1.0,
        safe_skip=True,
    )
    assert oracle_inherited is not None and oracle_zero is not None
    np.testing.assert_allclose(
        pkg_inherited["pbo_report"]["logits"], oracle_inherited["logits"]
    )
    np.testing.assert_allclose(
        pkg_zero["pbo_report"]["logits"], oracle_zero["logits"]
    )
    assert not np.allclose(
        pkg_explicit["pbo_report"]["logits"],
        pkg_zero["pbo_report"]["logits"],
    )


def test_ensemble_optimizer_pbo_applies_purge_gap_and_matches_single_model_boundaries() -> None:
    """앙상블 PBO 감사가 h>1 경계 퍼지(purge_gap=h-1)와 표본 경계를 단일 모델 OverfitValidator와 정확히 일치시킴을 검증한다."""
    # 1. 준비(Arrange): h=14(purge_gap=13, min_block=42, with_purge=55), S=6 기준 3개 경계 표본 수(160, 260, 330) 구성
    horizon = 14

    def _build_cfg(block_size: int) -> ModelConfig:
        return ModelConfig(
            validation=ValidationConfig(
                dsr=DsrConfig(min_probability=0.05),
                pbo=PboConfig(max_pbo=0.60, warning_pbo=0.35, n_subblocks=6),
                bootstrap=BootstrapOverfitConfig(
                    block_size=block_size,
                    n_bootstraps=10,
                    method="cbb",
                    ci_alpha=0.10,
                    min_oob_ci_lower=-3.0,
                    max_oob_loss_ratio=1.0,
                ),
            ),
            optimization=OptimizationConfig(
                cv=CrossValidationConfig(forecast_horizon=horizon),
                ensemble=EnsembleSearchConfig(
                    max_iterations=6,
                    early_stopping_patience=6,
                    random_state=21,
                ),
                pruning=EnsemblePruningConfig(
                    min_surviving_models=2,
                    min_weight_threshold=0.0,
                    score_drop_tolerance=0.0,
                ),
            ),
        )

    # 경계 A (N=160 < 4*42=168): Purged Bootstrap은 충분(block_size=40)하되 PBO는 단일 모델·앙상블 모두 안전 스킵(None)
    models_160, oof_160, y_160 = _make_ensemble_oof_bundle(n_samples=160, seed=31)
    cfg_160 = _build_cfg(block_size=40)

    # 경계 B (N=260): purge_gap=0이면 260//42=6블록(20조합), purge_gap=13이면 260//55=4블록(6조합)으로 갈림!
    models_260, oof_260, y_260 = _make_ensemble_oof_bundle(n_samples=260, seed=32)
    cfg_260 = _build_cfg(block_size=45)

    # 경계 C (N=330 == 6*55): purge_gap=13에서도 6블록(20조합) 충족 + 우측 13행 경계 오염으로 purge_gap=0과 로짓 분기 유도
    models_330, oof_330, y_330 = _make_ensemble_oof_bundle(n_samples=330, seed=33)
    oof_330 = oof_330.copy()
    for block_idx in range(5):
        block_end = (block_idx + 1) * 55
        oof_330.iloc[block_end - (horizon - 1) : block_end, 0] *= -5.0
        oof_330.iloc[block_end - (horizon - 1) : block_end, 2] = (
            4.5 * y_330.iloc[block_end - (horizon - 1) : block_end].to_numpy()
        )
    cfg_330 = _build_cfg(block_size=45)

    # 2. 실행(Act): 3개 경계 표본 크기에서 optimize_ensemble 실행
    pkg_160 = optimize_ensemble(
        base_models=models_160,
        oof_predictions=oof_160,
        y_oof=y_160,
        model_config=cfg_160,
    )
    pkg_260 = optimize_ensemble(
        base_models=models_260,
        oof_predictions=oof_260,
        y_oof=y_260,
        model_config=cfg_260,
    )
    pkg_330 = optimize_ensemble(
        base_models=models_330,
        oof_predictions=oof_330,
        y_oof=y_330,
        model_config=cfg_330,
    )

    # 3. 검증(Assert): 표본 부족 스킵, 퍼지 경계 서브블록 축소(6->4), 6블록 퍼지 로짓이 단일 모델 오라클과 정확히 일치
    trial_mat_160 = _reconstruct_ensemble_trial_matrix(oof_160, pkg_160)
    oracle_160 = OverfitValidator.from_config(cfg_160).evaluate_pbo(
        y_true=y_160, trial_predictions=trial_mat_160, target_std=1.0, safe_skip=True
    )
    assert oracle_160 is None
    assert pkg_160["pbo_report"] is None
    assert pkg_160["metadata"]["pbo"] is None

    trial_mat_260 = _reconstruct_ensemble_trial_matrix(oof_260, pkg_260)
    oracle_260 = OverfitValidator.from_config(cfg_260).evaluate_pbo(
        y_true=y_260, trial_predictions=trial_mat_260, target_std=1.0, safe_skip=True
    )
    assert pkg_260["pbo_report"] is not None and oracle_260 is not None
    # purge_gap=13이 실제 적용되지 않고 0으로 회귀하면 n_subblocks==6, n_combinations==20이 되므로 즉시 탐지
    assert pkg_260["pbo_report"]["n_subblocks"] == 4
    assert pkg_260["pbo_report"]["n_combinations"] == 6
    assert pkg_260["pbo_report"]["n_subblocks"] == oracle_260["n_subblocks"]
    np.testing.assert_allclose(
        pkg_260["pbo_report"]["logits"], oracle_260["logits"]
    )

    trial_mat_330 = _reconstruct_ensemble_trial_matrix(oof_330, pkg_330)
    oracle_330 = OverfitValidator.from_config(cfg_330).evaluate_pbo(
        y_true=y_330, trial_predictions=trial_mat_330, target_std=1.0, safe_skip=True
    )
    unpurged_330 = evaluate_cscv_pbo_overfit(
        y_true=y_330,
        trial_predictions=trial_mat_330,
        n_subblocks=6,
        max_pbo=0.60,
        warning_pbo=0.35,
        forecast_horizon=horizon,
        purge_gap=0,
        deduplicate_tol=DEFAULT_PBO_DEDUPLICATE_TOL,
    )
    assert pkg_330["pbo_report"] is not None and oracle_330 is not None
    assert pkg_330["pbo_report"]["n_subblocks"] == 6
    assert pkg_330["pbo_report"]["n_combinations"] == 20
    np.testing.assert_allclose(
        pkg_330["pbo_report"]["logits"], oracle_330["logits"]
    )
    assert not np.allclose(
        pkg_330["pbo_report"]["logits"], unpurged_330["logits"]
    )


def test_ensemble_optimizer_pbo_deduplicates_identical_candidate_columns_like_single_model() -> None:
    """공개 optimize_ensemble의 PBO 감사가 deduplicate_tol=1e-10으로 중복 후보 열의 n_trials를 축소함을 검증한다."""
    # 1. 준비(Arrange): 1회차에 즉시 균등 기준선을 돌파해 후속 국소 탐색이 초집중 수렴하도록 strong_drag_third=True 구성
    base_models, oof_df, y_oof = _make_ensemble_oof_bundle(
        n_samples=120, seed=404, strong_drag_third=True
    )
    y_oof_values = y_oof.to_numpy(dtype=np.float64)
    cfg = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.05),
            pbo=PboConfig(max_pbo=0.60, warning_pbo=0.35, n_subblocks=4),
            bootstrap=BootstrapOverfitConfig(
                block_size=16,
                n_bootstraps=10,
                method="cbb",
                ci_alpha=0.10,
                min_oob_ci_lower=-3.0,
                max_oob_loss_ratio=1.0,
            ),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(forecast_horizon=3),
            ensemble=EnsembleSearchConfig(
                max_iterations=7,
                early_stopping_patience=7,
                local_search_ratio=1.0,
                dirichlet_concentration=1e24,
                random_state=42,
            ),
            pruning=EnsemblePruningConfig(
                min_surviving_models=2,
                min_weight_threshold=0.0,
                score_drop_tolerance=0.0,
            ),
        ),
    )

    # 2. 실행(Act): 공개 optimize_ensemble 실행
    pkg = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_df,
        y_oof=y_oof,
        model_config=cfg,
    )

    # 3. 검증(Assert): deduplicate_tol=1e-10 중복 축소 및 단일 모델 OverfitValidator 오라클 일치 확인
    assert pkg["metadata"]["has_valid_improvement"] is True
    assert pkg["pbo_report"] is not None
    raw_trial_matrix = _reconstruct_ensemble_trial_matrix(oof_df, pkg)
    assert raw_trial_matrix.shape[1] == 8  # 초기 기준선 1 + 탐색 반복 7
    assert pkg["pbo_report"]["n_trials"] < raw_trial_matrix.shape[1]

    overfit_svc = OverfitValidator.from_config(cfg)
    oracle_pub_dedup = overfit_svc.evaluate_pbo(
        y_true=y_oof_values,
        trial_predictions=raw_trial_matrix,
        target_std=1.0,
        safe_skip=True,
    )
    oracle_pub_no_dedup = OverfitValidator.from_config(
        cfg, deduplicate_tol=None
    ).evaluate_pbo(
        y_true=y_oof_values,
        trial_predictions=raw_trial_matrix,
        target_std=1.0,
        safe_skip=True,
    )
    assert oracle_pub_dedup is not None and oracle_pub_no_dedup is not None
    assert pkg["pbo_report"]["n_trials"] == oracle_pub_dedup["n_trials"]
    assert oracle_pub_no_dedup["n_trials"] == raw_trial_matrix.shape[1]
    np.testing.assert_allclose(
        pkg["pbo_report"]["logits"], oracle_pub_dedup["logits"]
    )


def test_ensemble_optimizer_forwards_model_config_pruning_and_bootstrap_to_pruner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """optimize_ensemble이 model_config의 가지치기·부트스트랩 설정과 분할·기준선 캐시를 prune_ensemble_weights에 일관 전파함을 검증한다."""
    # 1. 준비(Arrange): 4개 모델(강신호 2 + 약신호 1 + 드래그 1) OOF와 가지치기·부트스트랩 대조 ModelConfig 구성
    base_models_3, oof_3, y_oof = _make_ensemble_oof_bundle(n_samples=120, seed=505)
    rng = np.random.default_rng(506)
    oof_df = oof_3.copy()
    oof_df["m_weak"] = 0.20 * y_oof.to_numpy(dtype=np.float64) + rng.normal(
        0.0, 0.030, size=len(y_oof)
    )
    base_models = {**base_models_3, "m_weak": _DummyBaseModel("m_weak")}

    def _build_cfg(
        *,
        min_surviving: int,
        min_weight_threshold: float,
        score_drop_tolerance: float,
        block_size: int = 14,
        n_bootstraps: int = 11,
        bootstrap_method: str = "cbb",
    ) -> ModelConfig:
        return ModelConfig(
            validation=ValidationConfig(
                dsr=DsrConfig(min_probability=0.05),
                pbo=PboConfig(max_pbo=0.60, warning_pbo=0.35, n_subblocks=4),
                bootstrap=BootstrapOverfitConfig(
                    block_size=block_size,
                    n_bootstraps=n_bootstraps,
                    post_hpo_n_bootstraps=25,
                    method=bootstrap_method,  # type: ignore[arg-type]
                    ci_alpha=0.10,
                    min_oob_ci_lower=-3.0,
                    max_oob_loss_ratio=1.0,
                ),
            ),
            optimization=OptimizationConfig(
                cv=CrossValidationConfig(forecast_horizon=2),
                ensemble=EnsembleSearchConfig(
                    max_iterations=8,
                    early_stopping_patience=8,
                    random_state=17,
                ),
                pruning=EnsemblePruningConfig(
                    min_surviving_models=min_surviving,
                    min_weight_threshold=min_weight_threshold,
                    score_drop_tolerance=score_drop_tolerance,
                ),
            ),
        )

    cfg_keep_3 = _build_cfg(
        min_surviving=3, min_weight_threshold=0.0, score_drop_tolerance=0.0
    )
    # min_weight_threshold=0.05로 Stage 1 절삭(1개)과 Stage 2 후진 소거(1개)가 모두 실행되도록 구성
    cfg_prune_to_2 = _build_cfg(
        min_surviving=2, min_weight_threshold=0.05, score_drop_tolerance=0.50
    )
    cfg_diff_bootstrap = _build_cfg(
        min_surviving=2,
        min_weight_threshold=0.05,
        score_drop_tolerance=0.50,
        block_size=26,
        n_bootstraps=19,
        bootstrap_method="mbb",
    )

    # 2. 실행(Act): pkg_prune_2 구간에 투명 패스스루 스파이를 적용해 분할 1회 생성·기준선 캐시 핸드오프를 함께 관찰
    pkg_keep_3 = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_df,
        y_oof=y_oof,
        model_config=cfg_keep_3,
    )

    handoff_split_calls: List[Tuple[bool, bool]] = []
    handoff_bootstrap_calls: List[Tuple[bool, Optional[np.ndarray], np.ndarray]] = []
    orig_prepare = OverfitValidator.prepare_bootstrap_splits
    orig_dual_guard = OverfitValidator.evaluate_candidate_dual_guard

    def _record_handoff_prepare(
        self: OverfitValidator, *args: Any, **kwargs: Any
    ) -> Any:
        handoff_split_calls.append(
            (
                bool(kwargs.get("for_post_hpo", False)),
                bool(kwargs.get("safe_skip", False)),
            )
        )
        return orig_prepare(self, *args, **kwargs)

    def _record_handoff_dual_guard(
        self: OverfitValidator, *args: Any, **kwargs: Any
    ) -> Any:
        result = orig_dual_guard(self, *args, **kwargs)
        if result["bootstrap_report"] is not None:
            cached_in = kwargs.get("baseline_oob_scores")
            handoff_bootstrap_calls.append(
                (
                    kwargs.get("baseline_predictions") is not None,
                    None if cached_in is None else np.asarray(cached_in).copy(),
                    np.asarray(result["baseline_oob_scores"]).copy(),
                )
            )
        return result

    with monkeypatch.context() as spy_ctx:
        spy_ctx.setattr(
            OverfitValidator, "prepare_bootstrap_splits", _record_handoff_prepare
        )
        spy_ctx.setattr(
            OverfitValidator,
            "evaluate_candidate_dual_guard",
            _record_handoff_dual_guard,
        )
        pkg_prune_2 = optimize_ensemble(
            base_models=base_models,
            oof_predictions=oof_df,
            y_oof=y_oof,
            model_config=cfg_prune_to_2,
        )

    pkg_override_4 = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_df,
        y_oof=y_oof,
        min_surviving_models=4,
        model_config=cfg_prune_to_2,
    )

    search_sharpes = [
        float(
            metrics.signal_sharpe(
                y_oof.to_numpy(dtype=np.float64),
                oof_df.to_numpy(dtype=np.float64)
                @ np.full(oof_df.shape[1], 1.0 / oof_df.shape[1]),
                holding_period=2,
                annual_days=252.0,
            )
        )
    ] + [float(t["signal_sharpe"]) for t in pkg_prune_2["trial_history"]]
    standalone_pruning = prune_ensemble_weights(
        optimal_weights=pkg_prune_2["pre_pruning_weights"],
        oof_predictions=oof_df,
        y_oof=y_oof,
        trial_sharpes=search_sharpes,
        bootstrap_splits=None,
        model_config=cfg_prune_to_2,
    )
    standalone_diff_bootstrap = prune_ensemble_weights(
        optimal_weights=pkg_prune_2["pre_pruning_weights"],
        oof_predictions=oof_df,
        y_oof=y_oof,
        trial_sharpes=search_sharpes,
        bootstrap_splits=None,
        model_config=cfg_diff_bootstrap,
    )

    # 3. 검증(Assert): 분할 1회 생성·캐시 핸드오프, 가지치기 정책 차등 반영 및 Stage 1/2 OOB 통계량 정합성 확인
    assert handoff_split_calls == [(False, False)]
    assert len(handoff_bootstrap_calls) >= 3
    assert sum(1 for had_pred, _, _ in handoff_bootstrap_calls if had_pred) == 1
    first_had_pred, first_cache_in, first_cache_out = handoff_bootstrap_calls[0]
    assert first_had_pred is True and first_cache_in is None
    for had_pred, passed_cache, _ in handoff_bootstrap_calls[1:]:
        assert had_pred is False
        assert passed_cache is not None
        np.testing.assert_allclose(passed_cache, first_cache_out)

    assert pkg_keep_3["pre_pruning_weights"] == pytest.approx(
        pkg_prune_2["pre_pruning_weights"]
    )
    assert len(pkg_keep_3["active_models"]) >= 3
    assert len(pkg_prune_2["active_models"]) == 2
    assert pkg_prune_2["pruning_summary"]["pruning_applied"] is True
    assert len(pkg_override_4["active_models"]) == 4

    assert pkg_prune_2["optimal_weights"] == pytest.approx(
        standalone_pruning["pruned_weights"]
    )
    assert pkg_prune_2["active_models"] == standalone_pruning["active_models"]
    assert pkg_prune_2["best_composite_score"] == pytest.approx(
        standalone_pruning["final_composite_score"]
    )

    # Stage 1 threshold_pruning oob_ci_lower 및 Stage 2 라운드별 mean_oob_score·oob_ci_lower 정확 일치 확인
    pkg_stage1 = pkg_prune_2["pruning_summary"]["threshold_pruning"]
    std_stage1 = standalone_pruning["threshold_pruning"]
    assert pkg_stage1["bootstrap_evaluated"] is True
    assert pkg_stage1["oob_ci_lower"] == pytest.approx(std_stage1["oob_ci_lower"])

    pkg_stage2 = pkg_prune_2["pruning_summary"]["backward_elimination_history"]
    std_stage2 = standalone_pruning["backward_elimination_history"]
    assert len(pkg_stage2) == len(std_stage2) >= 1
    for pkg_round, std_round in zip(pkg_stage2, std_stage2):
        assert pkg_round["mean_oob_score"] == pytest.approx(
            std_round["mean_oob_score"]
        )
        assert pkg_round["oob_ci_lower"] == pytest.approx(std_round["oob_ci_lower"])

    # 상이 bootstrap 설정 대조군과는 OOB 통계량이 실질적으로 분기함을 확인(bootstrap 설정 전파 증명)
    diff_stage1 = standalone_diff_bootstrap["threshold_pruning"]
    diff_stage2 = standalone_diff_bootstrap["backward_elimination_history"]
    stage1_diverged = not np.isclose(
        float(pkg_stage1["oob_ci_lower"]),
        float(diff_stage1["oob_ci_lower"]),
    )
    stage2_diverged = len(diff_stage2) != len(pkg_stage2) or any(
        not np.isclose(
            float(pkg_round["mean_oob_score"]),
            float(diff_round["mean_oob_score"]),
        )
        for pkg_round, diff_round in zip(pkg_stage2, diff_stage2)
    )
    assert stage1_diverged or stage2_diverged


# ==============================================================================
# 3. ensemble_pruner <-> OverfitValidator Wiring & Cache Lifecycle Tests
# ==============================================================================
def test_ensemble_pruner_auto_splits_matches_overfit_validator_non_post_hpo_splits() -> None:
    """prune_ensemble_weights가 bootstrap_splits=None 시 for_post_hpo=False 분할을 자동 생성함을 OOB 통계량으로 검증한다."""
    # 1. 준비(Arrange): n_bootstraps(11) != post_hpo_n_bootstraps(23)인 ModelConfig 및 두 모드 분할 준비
    _, oof_3, y_oof = _make_ensemble_oof_bundle(n_samples=120, seed=601)
    oof_df = oof_3.copy()
    oof_df["m_tiny"] = -0.35 * y_oof.to_numpy(dtype=np.float64)
    optimal_weights = {
        "m_alpha1": 0.48,
        "m_alpha2": 0.42,
        "m_third": 0.08,
        "m_tiny": 0.02,
    }
    cfg = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.05),
            bootstrap=BootstrapOverfitConfig(
                block_size=14,
                n_bootstraps=11,
                post_hpo_n_bootstraps=23,
                method="cbb",
                ci_alpha=0.10,
                min_oob_ci_lower=-3.0,
                max_oob_loss_ratio=1.0,
            ),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(forecast_horizon=2),
            ensemble=EnsembleSearchConfig(random_state=9),
            pruning=EnsemblePruningConfig(
                min_surviving_models=2,
                min_weight_threshold=0.03,
                score_drop_tolerance=0.25,
            ),
        ),
    )
    service = OverfitValidator.from_config(cfg)
    ref_splits = service.prepare_bootstrap_splits(
        n_observations=len(y_oof),
        for_post_hpo=False,
        safe_skip=False,
    )
    post_hpo_splits = service.prepare_bootstrap_splits(
        n_observations=len(y_oof),
        for_post_hpo=True,
        safe_skip=False,
    )
    assert ref_splits is not None and post_hpo_splits is not None

    # 2. 실행(Act): bootstrap_splits=None 자동 생성 vs 명시 for_post_hpo=False vs 대조군 for_post_hpo=True 실행
    res_auto = prune_ensemble_weights(
        optimal_weights=optimal_weights,
        oof_predictions=oof_df,
        y_oof=y_oof,
        bootstrap_splits=None,
        model_config=cfg,
    )
    res_explicit = prune_ensemble_weights(
        optimal_weights=optimal_weights,
        oof_predictions=oof_df,
        y_oof=y_oof,
        bootstrap_splits=ref_splits,
        model_config=cfg,
    )
    res_post_hpo = prune_ensemble_weights(
        optimal_weights=optimal_weights,
        oof_predictions=oof_df,
        y_oof=y_oof,
        bootstrap_splits=post_hpo_splits,
        model_config=cfg,
    )

    # 3. 검증(Assert): for_post_hpo=False 분할과 가중치·점수·Stage 1/2 OOB 통계량 완전 일치 및 post_hpo 대조군과 분기 확인
    assert res_auto["pruned_weights"] == pytest.approx(
        res_explicit["pruned_weights"]
    )
    assert res_auto["active_models"] == res_explicit["active_models"]
    assert res_auto["final_composite_score"] == pytest.approx(
        res_explicit["final_composite_score"]
    )
    np.testing.assert_allclose(
        res_auto["updated_trial_sharpes"],
        res_explicit["updated_trial_sharpes"],
    )

    assert res_auto["threshold_pruning"]["bootstrap_evaluated"] is True
    assert res_auto["threshold_pruning"]["oob_ci_lower"] == pytest.approx(
        res_explicit["threshold_pruning"]["oob_ci_lower"]
    )
    assert (
        len(res_auto["backward_elimination_history"])
        == len(res_explicit["backward_elimination_history"])
        >= 1
    )
    for round_auto, round_explicit in zip(
        res_auto["backward_elimination_history"],
        res_explicit["backward_elimination_history"],
    ):
        assert round_auto["mean_oob_score"] == pytest.approx(
            round_explicit["mean_oob_score"]
        )
        assert round_auto["oob_ci_lower"] == pytest.approx(
            round_explicit["oob_ci_lower"]
        )

    # for_post_hpo=False -> True 뮤테이션 차단: post_hpo_n_bootstraps(23) 대조군과는 OOB 통계량이 분기해야 함
    assert (
        not np.isclose(
            float(res_auto["threshold_pruning"]["oob_ci_lower"]),
            float(res_post_hpo["threshold_pruning"]["oob_ci_lower"]),
        )
        or any(
            not np.isclose(
                float(r_auto["mean_oob_score"]),
                float(r_post["mean_oob_score"]),
            )
            for r_auto, r_post in zip(
                res_auto["backward_elimination_history"],
                res_post_hpo["backward_elimination_history"],
            )
        )
    )


def test_ensemble_pruner_fail_fast_rejects_corrupted_external_splits_and_infeasible_auto_splits() -> None:
    """손상된 외부 bootstrap_splits는 진입부 즉시 ValueError로, 분할 불가 설정은 DatasetSplitExecutionError로 차단함을 검증한다."""
    # 1. 준비(Arrange): 4모델 OOF, 정상 기준 분할 기반 6종 손상 분할 케이스 및 분할 불가 과대 block_size 설정 구성
    _, oof_3, y_oof = _make_ensemble_oof_bundle(n_samples=120, seed=601)
    oof_df = oof_3.copy()
    oof_df["m_tiny"] = -0.35 * y_oof.to_numpy(dtype=np.float64)
    optimal_weights = {
        "m_alpha1": 0.48,
        "m_alpha2": 0.42,
        "m_third": 0.08,
        "m_tiny": 0.02,
    }
    valid_cfg = ModelConfig(
        validation=ValidationConfig(
            bootstrap=BootstrapOverfitConfig(
                block_size=14, n_bootstraps=11, method="cbb"
            )
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(forecast_horizon=2),
            ensemble=EnsembleSearchConfig(random_state=9),
        ),
    )
    ref_splits = OverfitValidator.from_config(valid_cfg).prepare_bootstrap_splits(
        n_observations=len(y_oof),
        for_post_hpo=False,
        safe_skip=False,
    )
    assert ref_splits is not None

    corrupted_cases: List[Tuple[Dict[str, Any], Optional[np.ndarray]]] = [
        ({"metadata": {"n_observations": len(y_oof)}}, None),  # 마스크 키 누락
        ({**copy.deepcopy(ref_splits), "n_samples": len(y_oof) - 1}, None),  # 표본 수 불일치
        ({**copy.deepcopy(ref_splits), "n_splits": 99}, None),  # 분할 수 불일치
        (
            copy.deepcopy(ref_splits),
            np.zeros(len(ref_splits["purged_oob_masks"]) - 1, dtype=np.float64),
        ),  # baseline_oob_scores 길이 불일치
        (
            {
                "purged_oob_masks": [
                    mask.astype(np.int64) for mask in ref_splits["purged_oob_masks"]
                ]
            },
            None,
        ),  # 비불리언 마스크 dtype
        (
            {
                "purged_oob_masks": [
                    np.concatenate(
                        [
                            np.ones(10, dtype=bool),
                            np.zeros(len(y_oof) - 10, dtype=bool),
                        ]
                    )
                ]
            },
            None,
        ),  # Purged OOB 최소 표본(40) 미달
    ]
    infeasible_cfg = ModelConfig(
        validation=ValidationConfig(
            bootstrap=BootstrapOverfitConfig(
                block_size=110, n_bootstraps=10, method="mbb"
            )
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(forecast_horizon=2)
        ),
    )

    # 2. 실행 및 검증(Act & Assert): Stage 1·2 스킵 조건에서도 진입부 즉시 ValueError 및 safe_skip=False 예외 전파 확인
    for bad_splits, bad_baseline in corrupted_cases:
        with pytest.raises(ValueError):
            prune_ensemble_weights(
                optimal_weights=optimal_weights,
                oof_predictions=oof_df,
                y_oof=y_oof,
                bootstrap_splits=bad_splits,
                baseline_oob_scores=bad_baseline,
                min_surviving_models=4,
                min_weight_threshold=0.0,
                forecast_horizon=2,
            )

    with pytest.raises(DatasetSplitExecutionError):
        prune_ensemble_weights(
            optimal_weights=optimal_weights,
            oof_predictions=oof_df,
            y_oof=y_oof,
            bootstrap_splits=None,
            model_config=infeasible_cfg,
        )


def test_ensemble_pruner_computes_baseline_oob_cache_once_across_stage1_and_stage2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prune_ensemble_weights가 Stage 1에서 baseline_oob_scores 캐시를 1회만 산출하고 Stage 2 전역으로 전파함을 검증한다."""
    # 1. 준비(Arrange): Stage 1 절삭(m_tiny)과 Stage 2 후진 소거(m_third)가 연속 실행되는 4모델 OOF 구성
    _, oof_3, y_oof = _make_ensemble_oof_bundle(n_samples=120, seed=701)
    oof_df = oof_3.copy()
    oof_df["m_tiny"] = -0.40 * y_oof.to_numpy(dtype=np.float64)
    optimal_weights = {
        "m_alpha1": 0.44,
        "m_alpha2": 0.44,
        "m_third": 0.11,
        "m_tiny": 0.01,
    }
    cfg = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.05),
            bootstrap=BootstrapOverfitConfig(
                block_size=14,
                n_bootstraps=12,
                method="cbb",
                ci_alpha=0.10,
                min_oob_ci_lower=-3.0,
                max_oob_loss_ratio=0.90,
            ),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(forecast_horizon=2),
            ensemble=EnsembleSearchConfig(random_state=15),
            pruning=EnsemblePruningConfig(
                min_surviving_models=2,
                min_weight_threshold=0.03,
                score_drop_tolerance=0.20,
            ),
        ),
    )
    service = OverfitValidator.from_config(cfg)
    splits = service.prepare_bootstrap_splits(
        n_observations=len(y_oof), for_post_hpo=False, safe_skip=False
    )
    assert splits is not None

    uniform_pred = oof_df.to_numpy(dtype=np.float64) @ np.full(
        oof_df.shape[1], 1.0 / oof_df.shape[1]
    )
    oracle_baseline_oob = evaluate_bootstrap_overfit(
        y_true=y_oof,
        candidate_predictions=uniform_pred,
        baseline_predictions=uniform_pred,
        bootstrap_splits=splits,
        forecast_horizon=2,
        ci_alpha=0.10,
        min_oob_ci_lower=-3.0,
        max_oob_loss_ratio=0.90,
        metric_weights=service.metric_weights,
        target_std=1.0,
        block_size=14,
        n_bootstraps=12,
        bootstrap_method="cbb",
        random_state=15,
    )["baseline_oob_scores"]

    # 투명 패스스루 기록기로 Stage 1 -> Stage 2 전 호출의 baseline_predictions / baseline_oob_scores 전파 관찰
    observed_calls: List[Tuple[bool, Optional[np.ndarray]]] = []
    orig_dual_guard = OverfitValidator.evaluate_candidate_dual_guard

    def _recording_dual_guard(self: OverfitValidator, *args: Any, **kwargs: Any) -> Any:
        result = orig_dual_guard(self, *args, **kwargs)
        if kwargs.get("run_bootstrap", True):
            cached_in = kwargs.get("baseline_oob_scores")
            observed_calls.append(
                (
                    kwargs.get("baseline_predictions") is not None,
                    None if cached_in is None else np.asarray(cached_in).copy(),
                )
            )
        return result

    monkeypatch.setattr(
        OverfitValidator, "evaluate_candidate_dual_guard", _recording_dual_guard
    )

    # 2. 실행(Act): 콜드 캐시(None), 사전 계산 캐시 주입, 고의 오염 캐시(전 분할 열위 유도) 순차 실행
    res_cold = prune_ensemble_weights(
        optimal_weights=optimal_weights,
        oof_predictions=oof_df,
        y_oof=y_oof,
        bootstrap_splits=splits,
        baseline_oob_scores=None,
        model_config=cfg,
    )
    cold_calls = list(observed_calls)
    observed_calls.clear()

    res_warm = prune_ensemble_weights(
        optimal_weights=optimal_weights,
        oof_predictions=oof_df,
        y_oof=y_oof,
        bootstrap_splits=splits,
        baseline_oob_scores=oracle_baseline_oob,
        model_config=cfg,
    )
    warm_calls = list(observed_calls)
    observed_calls.clear()

    res_poisoned = prune_ensemble_weights(
        optimal_weights=optimal_weights,
        oof_predictions=oof_df,
        y_oof=y_oof,
        bootstrap_splits=splits,
        baseline_oob_scores=np.full(12, 999.0, dtype=np.float64),
        model_config=cfg,
    )

    # 3. 검증(Assert): Stage 1->2 연속 실행, 1회 산출 후 캐시 불변 전파, 외부 캐시 주입 시 baseline_predictions 0회 전달 및 오염 캐시 기각 확인
    assert res_cold["threshold_pruning"]["accepted"] is True
    assert "m_tiny" in res_cold["threshold_pruning"]["truncated_models"]
    assert len(res_cold["backward_elimination_history"]) >= 1
    assert res_cold["active_models"] == ("m_alpha1", "m_alpha2")

    assert len(cold_calls) >= 2
    # 최초 부트스트랩 호출 1회만 baseline_predictions를 전달하고 캐시 미주입 상태
    assert sum(1 for had_pred, _ in cold_calls if had_pred) == 1
    assert cold_calls[0][0] is True and cold_calls[0][1] is None
    # 후속 Stage 2 호출들은 모두 baseline_predictions=None이며 오라클과 동일한 캐시 배열을 재사용
    for had_pred, passed_cache in cold_calls[1:]:
        assert had_pred is False
        assert passed_cache is not None
        np.testing.assert_allclose(passed_cache, oracle_baseline_oob)

    # 외부 캐시 주입 시에는 전 라운드에서 baseline_predictions가 0회 전달되고 주입된 캐시가 그대로 전파됨
    assert len(warm_calls) == len(cold_calls)
    assert all(not had_pred for had_pred, _ in warm_calls)
    for _, passed_cache in warm_calls:
        assert passed_cache is not None
        np.testing.assert_allclose(passed_cache, oracle_baseline_oob)

    assert res_cold["pruned_weights"] == pytest.approx(res_warm["pruned_weights"])
    assert res_cold["final_composite_score"] == pytest.approx(
        res_warm["final_composite_score"]
    )
    assert res_poisoned["pruning_applied"] is False
    assert res_poisoned["threshold_pruning"]["bootstrap_is_overfit"] is True


# ==============================================================================
# 4. ensemble_evaluator <-> oof_fold_ids, build_evaluation_gates & pbo_report Tests
# ==============================================================================
def _make_oof_and_test_eval_bundle(
    *,
    n_oof: int = 120,
    n_test: int = 40,
    seed: int = 808,
) -> Tuple[
    Dict[str, _DummyBaseModel],
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """OOF(비포화 3개 Fold 품질 차등 포함) + 시간순 후속 Holdout Test 초소형 합성 데이터셋을 생성한다."""
    rng = np.random.default_rng(seed)
    total = n_oof + n_test
    dates = pd.bdate_range("2021-01-04", periods=total)
    t = np.arange(total, dtype=np.float64)
    signal = 0.032 * np.sin(2.0 * np.pi * t / 15.0) + 0.018 * np.cos(
        2.0 * np.pi * t / 27.0
    )
    y_all = signal + rng.normal(0.0, 0.009, size=total)

    # Fold별로 상이한 신호·잡음 비율을 부여해 Fold 복합 점수가 상한(1.5)에 포화되지 않고 cv_score_std > 0 보장
    fold_len = n_oof // 3
    sig_gain = np.ones(total, dtype=np.float64)
    noise_amp = np.ones(total, dtype=np.float64)
    # Fold 0: 강신호 / Fold 1: 약신호(저점수) / Fold 2: 중신호 / Test: 안정적 강신호(5대 게이트 통과)
    sig_gain[:fold_len] = 1.00
    noise_amp[:fold_len] = 0.008
    sig_gain[fold_len : 2 * fold_len] = 0.28
    noise_amp[fold_len : 2 * fold_len] = 0.036
    sig_gain[2 * fold_len : n_oof] = 0.65
    noise_amp[2 * fold_len : n_oof] = 0.018
    sig_gain[n_oof:] = 0.95
    noise_amp[n_oof:] = 0.008

    m1 = sig_gain * signal + noise_amp * rng.normal(0.0, 1.0, size=total)
    m2 = 0.92 * sig_gain * signal + noise_amp * rng.normal(0.0, 1.1, size=total)
    m3 = 0.70 * sig_gain * signal + noise_amp * rng.normal(0.0, 1.4, size=total)

    full_preds = pd.DataFrame({"m1": m1, "m2": m2, "m3": m3}, index=dates)
    full_y = pd.Series(y_all, index=dates, name="target")

    oof_df = full_preds.iloc[:n_oof].copy()
    y_oof = full_y.iloc[:n_oof].copy()
    test_df = full_preds.iloc[n_oof:].copy()
    y_test = full_y.iloc[n_oof:].copy()

    fold_ids = np.repeat(np.arange(3, dtype=np.int64), fold_len)
    if len(fold_ids) < n_oof:
        fold_ids = np.concatenate(
            [fold_ids, np.full(n_oof - len(fold_ids), 2, dtype=np.int64)]
        )
    oof_fold_ids = pd.Series(fold_ids, index=y_oof.index, name="fold_id")
    base_models = {name: _DummyBaseModel(name) for name in oof_df.columns}
    return base_models, oof_df, y_oof, test_df, y_test, oof_fold_ids


def test_ensemble_evaluator_oof_fold_ids_produces_finite_positive_cv_score_std_oracle() -> None:
    """evaluate_ensemble에 oof_fold_ids 전달 시 cv_score_std가 NaN이 아닌 유한 양수로 정확 산출됨을 검증한다."""
    # 1. 준비(Arrange): 3개 Fold 품질 차등 OOF+Test 데이터와 정형 optimization_package·게이트 구성
    _, oof_df, y_oof, test_df, y_test, oof_fold_ids = _make_oof_and_test_eval_bundle(
        n_oof=90, n_test=30, seed=811
    )
    horizon = 2
    model_config = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.50),
            pbo=PboConfig(max_pbo=0.45, warning_pbo=0.25, n_subblocks=4),
        ),
        evaluation=EvaluationConfig(
            weights=EvaluationWeightsConfig(layer_1_ml=0.35, layer_2_factor=0.65),
        ),
    )
    gates = build_evaluation_gates(model_config.evaluation)
    opt_pkg: Dict[str, Any] = {
        "optimal_weights": {"m1": 0.60, "m2": 0.40, "m3": 0.0},
        "initial_weights": {"m1": 1.0 / 3.0, "m2": 1.0 / 3.0, "m3": 1.0 / 3.0},
        "pre_pruning_weights": {"m1": 0.55, "m2": 0.35, "m3": 0.10},
        "pbo_report": {"pbo": 0.15, "is_overfit": False, "is_warning": False},
        "metadata": {"forecast_horizon": horizon, "pbo": 0.15},
    }

    # 2. 실행(Act): oof_fold_ids 미전달 vs 전달 2회 평가 실행
    report_no_folds = evaluate_ensemble(
        optimization_package=opt_pkg,
        oof_predictions=oof_df,
        y_oof=y_oof,
        test_predictions=test_df,
        y_test=y_test,
        oof_fold_ids=None,
        forecast_horizon=horizon,
        metric_weights=gates["weights"],
        ml_gate=gates["ml_validity_gate"],
        factor_gate=gates["factor_quality_gate"],
        finance_gate=gates["finance_gate"],
        stat_gate=gates["statistical_gate"],
        overfit_gate=gates["overfit_gate"],
    )
    report_with_folds = evaluate_ensemble(
        optimization_package=opt_pkg,
        oof_predictions=oof_df,
        y_oof=y_oof,
        test_predictions=test_df,
        y_test=y_test,
        oof_fold_ids=oof_fold_ids,
        forecast_horizon=horizon,
        metric_weights=gates["weights"],
        ml_gate=gates["ml_validity_gate"],
        factor_gate=gates["factor_quality_gate"],
        finance_gate=gates["finance_gate"],
        stat_gate=gates["statistical_gate"],
        overfit_gate=gates["overfit_gate"],
    )

    # 3. 검증(Assert): 미전달 시 NaN, 전달 시 유한 양수 산출 및 Fold별 수작업 오라클 표준편차 일치 확인
    diag_no_folds = report_no_folds["overfit_diagnostics_table"]
    diag_with_folds = report_with_folds["overfit_diagnostics_table"]
    assert diag_no_folds is not None and diag_with_folds is not None
    assert bool(diag_no_folds["cv_score_std"].isna().all())

    weighted_cv_std = float(
        diag_with_folds.loc[OPTIMIZED_ENSEMBLE_NAME, "cv_score_std"]
    )
    assert np.isfinite(weighted_cv_std)
    assert weighted_cv_std > 0.0

    # WeightedEnsemble Fold별 복합 점수 표본 표준편차(ddof=1) 수작업 오라클 대조
    y_oof_arr = y_oof.to_numpy(dtype=np.float64)
    cv_target_std = float(np.std(y_oof_arr, ddof=1))
    weighted_oof_pred = (
        0.60 * oof_df["m1"].to_numpy(dtype=np.float64)
        + 0.40 * oof_df["m2"].to_numpy(dtype=np.float64)
    )
    expected_fold_scores: List[float] = []
    for fid in pd.unique(oof_fold_ids):
        mask = (oof_fold_ids == fid).to_numpy(dtype=bool)
        fy = y_oof_arr[mask]
        fp = weighted_oof_pred[mask]
        expected_fold_scores.append(
            float(
                get_trial_score(
                    metrics={
                        "mda": float(metrics.mda(fy, fp)),
                        "rank_ic": float(
                            metrics.rank_ic(fy, fp, holding_period=horizon)
                        ),
                        "icir": float(
                            metrics.icir(fy, fp, holding_period=horizon)
                        ),
                    },
                    weights=gates["weights"],
                    target_std=cv_target_std,
                )
            )
        )
    expected_cv_std = float(np.std(expected_fold_scores, ddof=1))
    assert weighted_cv_std == pytest.approx(expected_cv_std)


def test_ensemble_evaluator_verdict_matches_build_evaluation_gates_and_pbo_report() -> None:
    """evaluate_ensemble이 build_evaluation_gates(model_config.evaluation) 및 optimization_package['pbo_report']와 정합하게 ensemble_verdict를 판정함을 검증한다."""
    # 1. 준비(Arrange): max_pbo=0.35(기본값 0.50보다 엄격) SSOT ModelConfig로 실제 optimize_ensemble 패키지 및 게이트 조립
    base_models, oof_df, y_oof, test_df, y_test, oof_fold_ids = (
        _make_oof_and_test_eval_bundle(n_oof=120, n_test=160, seed=909)
    )
    horizon = 2
    model_config = ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.55),
            pbo=PboConfig(max_pbo=0.35, warning_pbo=0.20, n_subblocks=4),
            bootstrap=BootstrapOverfitConfig(
                block_size=14,
                n_bootstraps=12,
                method="cbb",
                ci_alpha=0.10,
                min_oob_ci_lower=-2.0,
                max_oob_loss_ratio=1.0,
            ),
        ),
        evaluation=EvaluationConfig(
            weights=EvaluationWeightsConfig(layer_1_ml=0.30, layer_2_factor=0.70),
            ml_validity_gate=MLValidityGateConfig(min_mda=0.50, max_rmse_ratio=1.00),
            factor_quality_gate=FactorQualityGateConfig(min_rank_ic=0.0, min_icir=0.10),
            finance_gate=FinanceGateConfig(
                min_sharpe=0.20, min_sortino=0.20, max_mdd=0.50
            ),
            statistical_gate=StatisticalGateConfig(
                min_factor_tstat=1.50, min_holdout_factor_tstat=1.00
            ),
            overfit_gate=OverfitGateConfig(
                max_gdr_score=60.0, max_rir=1.80, base_gdr_mdd=60.0
            ),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(forecast_horizon=horizon),
            ensemble=EnsembleSearchConfig(
                max_iterations=8,
                early_stopping_patience=8,
                random_state=42,
            ),
            pruning=EnsemblePruningConfig(
                min_surviving_models=2,
                min_weight_threshold=0.02,
                score_drop_tolerance=0.05,
            ),
        ),
    )
    gates = build_evaluation_gates(model_config.evaluation)
    assert gates["overfit_gate"].max_pbo == pytest.approx(0.35)
    assert gates["overfit_gate"].min_dsr == pytest.approx(0.55)

    real_pkg = optimize_ensemble(
        base_models=base_models,
        oof_predictions=oof_df,
        y_oof=y_oof,
        model_config=model_config,
    )
    assert real_pkg["pbo_report"] is not None

    # 기본값 max_pbo(0.50) 미만이지만 커스텀 게이트(0.35)를 초과하는 0.40으로 커스텀 게이트 반영 여부를 날카롭게 검증
    pkg_pbo_pass = copy.deepcopy(real_pkg)
    pkg_pbo_pass["pbo_report"] = {
        **real_pkg["pbo_report"],
        "pbo": 0.25,
        "is_overfit": False,
    }
    pkg_pbo_fail = copy.deepcopy(real_pkg)
    pkg_pbo_fail["pbo_report"] = {
        **real_pkg["pbo_report"],
        "pbo": 0.40,
        "is_overfit": True,
    }

    eval_common_kwargs: Dict[str, Any] = {
        "oof_predictions": oof_df,
        "y_oof": y_oof,
        "test_predictions": test_df,
        "y_test": y_test,
        "oof_fold_ids": oof_fold_ids,
        "forecast_horizon": horizon,
        "metric_weights": gates["weights"],
        "ml_gate": gates["ml_validity_gate"],
        "factor_gate": gates["factor_quality_gate"],
        "finance_gate": gates["finance_gate"],
        "stat_gate": gates["statistical_gate"],
        "overfit_gate": gates["overfit_gate"],
    }
    pbo_boundary_dsr_overrides: Dict[str, float] = {
        OPTIMIZED_ENSEMBLE_NAME: 0.90,
        PRE_PRUNING_ENSEMBLE_NAME: 0.90,
    }

    # 2. 실행(Act): 실측 패키지(dsr_overrides=None으로 evaluate_oof_dsr_overfit 실경로 실행), 통과(0.25)·초과(0.40) 경계 3건 평가
    report_real = evaluate_ensemble(
        optimization_package=real_pkg,
        dsr_overrides=None,
        **eval_common_kwargs,
    )
    report_pass = evaluate_ensemble(
        optimization_package=pkg_pbo_pass,
        dsr_overrides=pbo_boundary_dsr_overrides,
        **eval_common_kwargs,
    )
    report_fail = evaluate_ensemble(
        optimization_package=pkg_pbo_fail,
        dsr_overrides=pbo_boundary_dsr_overrides,
        **eval_common_kwargs,
    )

    # 3. 검증(Assert): 실측 OOF DSR 오라클 일치 및 게이트·pbo_report·cv_score_std·리더보드·ensemble_verdict 정합성 확인
    diag_real = report_real["overfit_diagnostics_table"]
    assert diag_real is not None
    assert float(diag_real.loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"]) == pytest.approx(
        float(real_pkg["pbo_report"]["pbo"])
    )
    assert np.isfinite(float(diag_real.loc[OPTIMIZED_ENSEMBLE_NAME, "cv_score_std"]))
    assert float(diag_real.loc[OPTIMIZED_ENSEMBLE_NAME, "cv_score_std"]) > 0.0
    assert report_real["test_audit_report"] is not None
    assert report_real["ensemble_verdict"] == str(
        report_real["test_audit_report"].loc[OPTIMIZED_ENSEMBLE_NAME, "final_verdict"]
    )

    # dsr_overrides=None 실경로(evaluate_oof_dsr_overfit)의 WeightedEnsemble·PrePruningEnsemble DSR 오라클 일치 검증
    overfit_svc = OverfitValidator.from_config(model_config)
    oracle_opt_dsr = overfit_svc.evaluate_dsr(
        y_true=y_oof,
        y_pred=report_real["oof_results"][OPTIMIZED_ENSEMBLE_NAME].predictions,
        trial_sharpes=real_pkg["pruning_summary"]["updated_trial_sharpes"],
    )
    pre_pruning_sharpes = [
        float(
            report_real["oof_results"][UNIFORM_ENSEMBLE_NAME].metrics[
                EvaluationMetric.SIGNAL_SHARPE
            ]
        )
    ] + [float(entry["signal_sharpe"]) for entry in real_pkg["trial_history"]]
    oracle_pre_dsr = overfit_svc.evaluate_dsr(
        y_true=y_oof,
        y_pred=report_real["oof_results"][PRE_PRUNING_ENSEMBLE_NAME].predictions,
        trial_sharpes=pre_pruning_sharpes,
    )
    assert float(diag_real.loc[OPTIMIZED_ENSEMBLE_NAME, "dsr"]) == pytest.approx(
        oracle_opt_dsr["dsr_probability"]
    )
    assert float(diag_real.loc[PRE_PRUNING_ENSEMBLE_NAME, "dsr"]) == pytest.approx(
        oracle_pre_dsr["dsr_probability"]
    )

    # pbo=0.25 <= 0.35 -> QUALIFIED & 리더보드 등재
    assert report_pass["ensemble_verdict"] == "QUALIFIED"
    assert report_pass["test_audit_report"] is not None
    assert (
        str(
            report_pass["test_audit_report"].loc[
                OPTIMIZED_ENSEMBLE_NAME, "final_verdict"
            ]
        )
        == "QUALIFIED"
    )
    assert report_pass["overfit_diagnostics_table"] is not None
    assert bool(
        report_pass["overfit_diagnostics_table"].loc[
            OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"
        ]
    )
    assert float(
        report_pass["overfit_diagnostics_table"].loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"]
    ) == pytest.approx(0.25)
    assert report_pass["test_leaderboard"] is not None
    assert OPTIMIZED_ENSEMBLE_NAME in report_pass["test_leaderboard"].index

    # pbo=0.40 > 0.35 (기본 0.50 미만이나 build_evaluation_gates 커스텀 상한 초과) -> DISQUALIFIED & 리더보드 제외
    assert report_fail["ensemble_verdict"] == "DISQUALIFIED"
    assert report_fail["test_audit_report"] is not None
    assert (
        str(
            report_fail["test_audit_report"].loc[
                OPTIMIZED_ENSEMBLE_NAME, "final_verdict"
            ]
        )
        == "DISQUALIFIED"
    )
    diag_fail = report_fail["overfit_diagnostics_table"]
    assert diag_fail is not None
    assert not bool(diag_fail.loc[OPTIMIZED_ENSEMBLE_NAME, "overfit_gate_pass"])
    assert "PBO" in str(diag_fail.loc[OPTIMIZED_ENSEMBLE_NAME, "key_violations"])
    assert float(diag_fail.loc[OPTIMIZED_ENSEMBLE_NAME, "pbo"]) == pytest.approx(0.40)
    assert float(diag_fail.loc[PRE_PRUNING_ENSEMBLE_NAME, "pbo"]) == pytest.approx(0.40)
    assert pd.isna(diag_fail.loc[UNIFORM_ENSEMBLE_NAME, "pbo"])
    assert pd.isna(diag_fail.loc["m1", "pbo"])
    assert report_fail["test_leaderboard"] is not None
    assert OPTIMIZED_ENSEMBLE_NAME not in report_fail["test_leaderboard"].index
