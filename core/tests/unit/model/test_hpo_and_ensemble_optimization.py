"""WalkForwardOptimizer, ModelOptimizer, optimize_ensemble 및 prune_ensemble_weights 핵심 로직·분기 단위 테스트."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from decimal import Decimal
import logging
import math
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
import pytest
from scipy import stats

from src.config.schemas.model import (
    BootstrapOverfitConfig,
    CrossValidationConfig,
    DsrConfig,
    EnsemblePruningConfig,
    EnsembleSearchConfig,
    EvaluationConfig,
    EvaluationWeightsConfig,
    MLValidityGateConfig,
    ModelConfig,
    OptimizationConfig,
    PboConfig,
    PostHpoSelectionConfig,
    SingleHpoConfig,
    SoftPenaltyConfig,
    StatisticalGateConfig,
    ValidationConfig,
)
from src.dataset.block_bootstrap import generate_block_bootstrap_splits
from src.dataset.walk_forward_splitter import WalkForwardSplitter
from src.model.core.base.abstract_regressor import AbstractRegressor
from src.model.core.ml.elasticnet_regressor import ElasticNetRegressor
from src.model.evaluation import metrics
from src.model.evaluation.criteria import Weights
from src.model.evaluation.schema import EvaluationMetric
from src.model.optimization.ensemble_optimizer import optimize_ensemble
from src.model.optimization.ensemble_pruner import prune_ensemble_weights
from src.model.optimization.model_optimizer import (
    BatchOptimizationResult,
    ModelOptimizer,
)
# ModelOptimizer가 XGBoost->DL 순으로 선행 로드한 뒤 AbstractDLRegressor를 안전 참조(macOS ARM64 OpenMP 정합)
from src.model.core.base.abstract_dl_regressor import AbstractDLRegressor
from src.model.optimization.search_space import (
    ALGORITHM_COLUMN_NAME,
    BOUNDARY_DF_ATTR_NAME,
    BOUNDARY_HIT_ATTR_NAME,
    PARAMETER_COLUMN_NAME,
    SUBSAMPLE_CONSERVATIVE_MAX,
    audit_search_space_boundaries,
    build_conservative_search_space,
    get_regularized_baseline_params,
    get_search_spaces,
)
from src.model.optimization.walk_forward_optimizer import (
    SELECTION_SOURCE_AUTO_RETRY_TRIAL,
    SELECTION_SOURCE_BEST_TRIAL,
    SELECTION_SOURCE_DEFAULT_BASELINE,
    SELECTION_SOURCE_FALLBACK_TRIAL,
    SELECTION_SOURCE_REGULARIZED_BASELINE,
    SingleOptimizationResult,
    WalkForwardOptimizer,
)

@pytest.fixture(autouse=True)
def _silence_optuna_logs() -> Iterator[None]:
    """테스트 실행 중 Optuna 로그 레벨을 격리하고 종료 시 원래 레벨로 복원한다."""
    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        yield
    finally:
        optuna.logging.set_verbosity(previous_verbosity)


# ==============================================================================
# Lightweight Deterministic Regressor Stubs (Real AbstractRegressor Subclasses)
# ==============================================================================
class _SignalBlendStubRegressor(AbstractRegressor):
    """노이즈 혼합 비율(noise_mix)로 예측 품질을 단조 제어하는 초경량 결정론적 스텁 모델.

    noise_mix가 낮을수록 모든 시계열 서브블록에서 신호 품질(MDA·Rank IC)이 일관되게 상승하므로
    CSCV PBO=0.0, 높은 OOF DSR 및 Default(noise_mix=0.65) 대비 Purged OOB 우위를 재현한다.
    """

    def __init__(
        self,
        model_name: str = "SignalBlendStub",
        random_state: int = 42,
        noise_mix: float = 0.65,
        mode: str = "linear",
        extra_step: int = 2,
        extra_int: int = 1,
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            noise_mix=noise_mix,
            mode=mode,
            extra_step=extra_step,
            extra_int=extra_int,
            **hyperparameters,
        )
        self.recorded_sample_weights: List[np.ndarray] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[Any] = None,
        **kwargs: Any,
    ) -> "_SignalBlendStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        if sample_weight is not None:
            self.recorded_sample_weights.append(
                np.asarray(sample_weight, dtype=np.float64)
            )
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        mix = float(self.hyperparameters.get("noise_mix", 0.65))
        sig = aligned["signal"].to_numpy(dtype=np.float64)
        noise = aligned["noise_feature"].to_numpy(dtype=np.float64)
        preds = (1.0 - mix) * sig + mix * noise
        return self._format_prediction_series(preds, aligned.index)


class _GpuDeviceStubRegressor(_SignalBlendStubRegressor):
    """GPU 디바이스 탐지 분기를 검증하기 위한 경량 스텁 모델."""

    def __init__(
        self,
        model_name: str = "GpuStub",
        random_state: int = 42,
        noise_mix: float = 0.65,
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            noise_mix=noise_mix,
            **hyperparameters,
        )
        self.device = "mps"


class _BlockOverfitStubRegressor(AbstractRegressor):
    """특정 서브블록에만 양의 신호를, 나머지 블록에는 반전 신호를 출력해 CSCV PBO=1.0을 유도하는 스텁."""

    def __init__(
        self,
        model_name: str = "BlockOverfitStub",
        random_state: int = 42,
        target_block: int = -1,
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            target_block=target_block,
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
    ) -> "_BlockOverfitStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        target_block = int(self.hyperparameters.get("target_block", -1))
        sig = aligned["signal"].to_numpy(dtype=np.float64)
        if target_block < 0:
            preds = sig
        else:
            block_ids = aligned["block_id"].to_numpy(dtype=np.int64)
            preds = np.where(block_ids == target_block, sig, -sig)
        return self._format_prediction_series(preds, aligned.index)


class _TieredQualityStubRegressor(AbstractRegressor):
    """연속 quality 파라미터로 Top-1(높은 CV·DSR 실패) vs Top-2(DSR·Bootstrap 통과)를 구분하는 스텁.

    - quality >= 0.70 (상위 영역): 정상일 거의 완벽한 순위(최고 CV 점수, PBO=0.0)이나 쇼크일 역방향 예측으로 OOF DSR 기각.
    - 0.20 <= quality < 0.70 (중위 영역): 정상일 소폭 잡음(차순위 CV 점수)이나 쇼크일 정방향 포착으로 DSR·Bootstrap 통과.
    - Default (quality = 0.05): 약한 기준선.
    """

    def __init__(
        self,
        model_name: str = "TieredQualityStub",
        random_state: int = 42,
        quality: float = 0.05,
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            quality=quality,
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
    ) -> "_TieredQualityStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        quality = float(self.hyperparameters.get("quality", 0.05))
        base_sig = aligned["base_signal"].to_numpy(dtype=np.float64)
        noise = aligned["unit_noise"].to_numpy(dtype=np.float64)
        is_shock = aligned["is_shock"].to_numpy(dtype=np.float64) > 0.5

        if quality >= 0.70:
            # 정상일 잡음이 극소화되어 모든 서브블록에서 최고 CV 점수(1.185)를 기록하되
            # 쇼크일 역방향 오예측으로 OOF 샤프가 급락하여 다중검정 기준선(SR_0) 미달로 DSR에서 기각됨
            normal_noise_scale = (1.0 - quality) * 0.001
            preds = base_sig + normal_noise_scale * noise
            preds = np.where(is_shock, 0.04, preds)
        elif quality >= 0.20:
            # 정상일 잡음을 섞어 CV 점수를 포화 상한 아래로 유지하되(모든 서브블록에서 Top-1 미만 -> PBO=0.0)
            # 쇼크일 정방향 포착으로 고샤프(DSR 통과) 및 Default 대비 Purged OOB 강건성 확보
            normal_noise_scale = (0.90 - quality) * 0.022
            preds = base_sig + normal_noise_scale * noise
            preds = np.where(is_shock, -0.035, preds)
        else:
            preds = -0.10 * base_sig + 0.030 * noise
        return self._format_prediction_series(preds, aligned.index)


class _BootstrapRejectionStubRegressor(AbstractRegressor):
    """Top-1은 DSR 통과 후 Purged Bootstrap에서 Default에 패배해 기각되고, Top-2는 캐시 재사용으로 통과하는 스텁.

    - quality >= 0.70 (Top-1): 정상 스케일(RIR=1.0 -> 페널티 0)로 CV 순위 1위, 양의 샤프로 DSR 통과,
      그러나 OOB 신호 품질이 Default보다 낮아 Purged Bootstrap에서 기각됨.
    - 0.20 <= quality < 0.70 (Top-2): 검증 구간 예측 진폭을 10배 키워 RIR 소프트 페널티(0.50)로 CV 순위는 2위이나,
      스케일 불변인 get_trial_score(OOB)와 signal_sharpe(DSR)가 모두 Default를 압도해 fallback_trial로 채택됨.
    - Default (quality = 0.05): Top-1보다 높고 Top-2보다 낮은 중상위 기준선.
    """

    def __init__(
        self,
        model_name: str = "BootstrapRejectionStub",
        random_state: int = 42,
        quality: float = 0.05,
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            quality=quality,
            **hyperparameters,
        )
        self._train_index: Optional[pd.Index] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[Any] = None,
        **kwargs: Any,
    ) -> "_BootstrapRejectionStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        self._train_index = X_train.index
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        quality = float(self.hyperparameters.get("quality", 0.05))
        sig = aligned["signal"].to_numpy(dtype=np.float64)
        noise = aligned["noise_feature"].to_numpy(dtype=np.float64)
        is_train_call = self._train_index is not None and X_test.index.equals(
            self._train_index
        )

        if quality >= 0.70:
            # Top-1: RIR=1.0(페널티 0)로 CV 1위, DSR 통과(~1.0), 그러나 OOB가 Default보다 낮아 Bootstrap 기각
            mix = 0.54 - (quality - 0.70) * 0.04
            preds = (1.0 - mix) * sig + mix * noise
        elif quality >= 0.20:
            # Top-2: 검증 구간 진폭 10배로 RIR 페널티(0.50) -> CV 2위, 그러나 샤프·OOB가 Default보다 높아 DSR·Bootstrap 통과
            mix = 0.34 + (0.70 - quality) * 0.04
            raw = (1.0 - mix) * sig + mix * noise
            preds = raw if is_train_call else 10.0 * raw
        else:
            # Default 기준선: Top-1(mix~0.53)보다 우수하고 Top-2(mix~0.35)보다 열위한 중간 기준선
            preds = 0.62 * sig + 0.38 * noise
        return self._format_prediction_series(preds, aligned.index)


class _AlwaysFailTunedStubRegressor(AbstractRegressor):
    """튜닝 시 반전 신호와 가변 잡음을 출력해 모든 Top-K 후보가 DSR에서 기각되도록 유도하는 스텁."""

    def __init__(
        self,
        model_name: str = "AlwaysFailStub",
        random_state: int = 42,
        strength: Optional[float] = None,
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            strength=strength,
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
    ) -> "_AlwaysFailTunedStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        strength = self.hyperparameters.get("strength")
        sig = aligned["signal"].to_numpy(dtype=np.float64)
        noise = aligned["noise_feature"].to_numpy(dtype=np.float64)
        if strength is None:
            preds = sig
        else:
            # 음수 방향(음의 샤프 -> DSR 기각)이면서 strength에 따라 서로 다른 예측을 생성(PBO 동점 방지)
            mix = float(strength)
            preds = -sig + (mix * 0.4) * noise
        return self._format_prediction_series(preds, aligned.index)


class _AutoRetryRescuedStubRegressor(AbstractRegressor):
    """1차 과용량·저정규화 구간(dropout_rate < 0.20 또는 max_depth > 2)에서는 블록 과적합(PBO > 0.50),
    보수적 재탐색 구간(dropout_rate >= 0.20 및 max_depth <= 2)에서는 일관 신호로 Auto-Retry 구제를 재현하는 스텁."""

    def __init__(
        self,
        model_name: str = "AutoRetryRescuedStub",
        random_state: int = 42,
        dropout_rate: Optional[float] = None,
        max_depth: int = 2,
        learning_rate: float = 5e-4,
        **hyperparameters: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            dropout_rate=dropout_rate,
            max_depth=max_depth,
            learning_rate=learning_rate,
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
    ) -> "_AutoRetryRescuedStubRegressor":
        self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
        self.feature_names = list(X_train.columns)
        self.is_fitted = True
        return self

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        dropout = self.hyperparameters.get("dropout_rate")
        max_depth = int(self.hyperparameters.get("max_depth", 2))
        sig = aligned["signal"].to_numpy(dtype=np.float64)
        noise = aligned["noise_feature"].to_numpy(dtype=np.float64)
        block_ids = aligned["block_id"].to_numpy(dtype=np.int64)

        if dropout is None:
            # Default 기준선: 약한 신호로 설정해 보수적 Auto-Retry 후보가 Purged Bootstrap에서 우세하도록 유도
            preds = 0.20 * sig + 0.80 * noise
        elif float(dropout) < 0.20 or max_depth > 2:
            # 1차 탐색 과용량·저정규화 영역(공간 75%): C(4,2)=6개 블록 쌍 중 하나에만 과적합(+sig / 비과적합 블록 잡음) -> PBO > 0.50
            all_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
            pair_a, pair_b = all_pairs[int(round(float(dropout) * 1000.0) + max_depth) % 6]
            hot_mask = (block_ids == pair_a) | (block_ids == pair_b)
            preds = np.where(hot_mask, 1.2 * sig, 0.05 * noise)
        else:
            # 보수적 재탐색 영역(dropout >= 0.20, max_depth == 2): 스케일 계수(>=4.0)로 NRMSE 초과 페널티 단조 분화
            # -> Retry PBO=0.0, 스케일 불변 signal_sharpe·MDA·Rank IC로 DSR·Purged Bootstrap 통과 보장
            scale = 4.0 + 3.0 * (float(dropout) - 0.20)
            preds = scale * sig
        return self._format_prediction_series(preds, aligned.index)


class _AutoRetryTopkRejectedStubRegressor(_AutoRetryRescuedStubRegressor):
    """1차 Study PBO 과적합 후 Auto-Retry Study는 PBO를 통과(0.0)하지만
    전 후보가 음의 샤프로 DSR에서 기각되어 regularized_baseline 폴백을 유도하는 스텁."""

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self._validate_fitted_state("predict")
        aligned = self._align_predict_features(X_test)
        dropout = self.hyperparameters.get("dropout_rate")
        max_depth = int(self.hyperparameters.get("max_depth", 2))
        sig = aligned["signal"].to_numpy(dtype=np.float64)
        noise = aligned["noise_feature"].to_numpy(dtype=np.float64)
        block_ids = aligned["block_id"].to_numpy(dtype=np.int64)

        if dropout is None:
            preds = 0.20 * sig + 0.80 * noise
        elif float(dropout) < 0.20 or max_depth > 2:
            all_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
            pair_a, pair_b = all_pairs[int(round(float(dropout) * 1000.0) + max_depth) % 6]
            hot_mask = (block_ids == pair_a) | (block_ids == pair_b)
            preds = np.where(hot_mask, 1.2 * sig, -5.0 * sig)
        else:
            # 보수적 영역: 역방향(-sig)으로 전 후보 DSR 기각 + 1차 콜드블록(-2.80)보다는 높은 점수로 1차 PBO>0.50 유지,
            # 동시에 스케일 단조 증가로 NRMSE 페널티 순위가 전 블록 일치(Retry PBO=0.0)
            scale = 0.5 + 2.5 * (float(dropout) - 0.20)
            preds = -scale * sig
        return self._format_prediction_series(preds, aligned.index)


class _AllPrunedTunedStubRegressor(_SignalBlendStubRegressor):
    """Default 외 모든 튜닝 Trial을 Pruned 처리해 완료 Trial 0건 -> default_baseline 폴백을 유도하는 스텁."""

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        sample_weight: Optional[Any] = None,
        **kwargs: Any,
    ) -> "_AllPrunedTunedStubRegressor":
        if self.hyperparameters.get("noise_mix", 0.65) != 0.65:
            raise optuna.TrialPruned()
        return super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)


# ==============================================================================
# Shared Deterministic Toy Data Fixtures
# ==============================================================================
@pytest.fixture
def trending_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Walk-Forward CV·DSR·PBO·Purged Bootstrap 최소 요건을 모두 충족하는 결정론적 합성 시계열."""
    rng = np.random.default_rng(42)
    n_rows = 240
    dates = pd.bdate_range("2022-01-03", periods=n_rows)
    t = np.arange(n_rows, dtype=np.float64)

    signal = 0.025 * np.sin(2.0 * np.pi * t / 11.0) + 0.015 * np.cos(
        2.0 * np.pi * t / 7.0
    )
    aux_feature = 0.6 * signal + rng.normal(0.0, 0.008, size=n_rows)
    noise_feature = rng.normal(0.0, 0.045, size=n_rows)
    y_values = 1.2 * signal + 0.3 * aux_feature + rng.normal(0.0, 0.004, size=n_rows)

    # OOF 구간(96~240, 144행)을 4개 균등 서브블록(0,1,2,3)으로 라벨링
    oof_start = 96
    block_ids = np.zeros(n_rows, dtype=np.int64)
    oof_len = n_rows - oof_start
    for idx in range(oof_len):
        block_ids[oof_start + idx] = min(3, (idx * 4) // oof_len)

    X = pd.DataFrame(
        {
            "signal": signal,
            "aux_feature": aux_feature,
            "noise_feature": noise_feature,
            "block_id": block_ids.astype(np.float64),
        },
        index=dates,
    )
    y = pd.Series(y_values, index=dates, name="target_return")
    return X, y


@pytest.fixture
def tiered_selection_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Top-1(높은 CV·음의 샤프) vs Top-2(안정 양의 샤프·OOB 우위) vs Default를 분리하는 합성 시계열."""
    rng = np.random.default_rng(123)
    n_rows = 240
    dates = pd.bdate_range("2022-01-03", periods=n_rows)
    t = np.arange(n_rows, dtype=np.float64)

    base_y = 0.006 * np.sin(2.0 * np.pi * t / 9.0) + 0.004 * np.cos(
        2.0 * np.pi * t / 5.0
    )
    y_values = base_y + rng.normal(0.0, 0.0006, size=n_rows)

    # OOF 4개 서브블록([96:132], [132:168], [168:204], [204:240])의 짝수·홀수 위상(h=2)에 각 1건씩 균등 배치
    shock_indices = [106, 107, 142, 143, 178, 179, 214, 215]
    y_values[shock_indices] = -0.035
    is_shock = np.zeros(n_rows, dtype=np.float64)
    is_shock[shock_indices] = 1.0

    X = pd.DataFrame(
        {
            "base_signal": base_y,
            "unit_noise": rng.normal(0.0, 1.0, size=n_rows),
            "is_shock": is_shock,
        },
        index=dates,
    )
    y = pd.Series(y_values, index=dates, name="target_return")
    return X, y


@pytest.fixture
def fast_splitter() -> WalkForwardSplitter:
    """3-Fold, h=2, min_train_ratio=0.4 고속 시계열 분할기."""
    return WalkForwardSplitter(n_splits=3, forecast_horizon=2, min_train_ratio=0.4)


@pytest.fixture
def fast_model_config() -> ModelConfig:
    """단위 테스트용 초고속 SSOT ModelConfig 픽스처."""
    return ModelConfig(
        validation=ValidationConfig(
            dsr=DsrConfig(min_probability=0.80),
            pbo=PboConfig(max_pbo=0.50, warning_pbo=0.30, n_subblocks=4),
            bootstrap=BootstrapOverfitConfig(
                block_size=12,
                n_bootstraps=10,
                post_hpo_n_bootstraps=10,
                method="mbb",
                ci_alpha=0.10,
                min_oob_ci_lower=0.0,
                max_oob_loss_ratio=0.45,
            ),
            post_hpo=PostHpoSelectionConfig(
                top_k_candidates=4,
                fallback_to_default=True,
            ),
        ),
        evaluation=EvaluationConfig(
            weights=EvaluationWeightsConfig(layer_1_ml=0.30, layer_2_factor=0.70),
        ),
        optimization=OptimizationConfig(
            cv=CrossValidationConfig(
                n_splits=3,
                forecast_horizon=2,
                min_train_ratio=0.40,
            ),
            hpo=SingleHpoConfig(
                n_trials=3,
                patience=0,
                n_jobs=1,
                pruning=False,
                random_state=42,
                half_life_days=252.0,
            ),
            soft_penalty=SoftPenaltyConfig(
                robustness_penalty_lambda=0.5,
                rir_weight=0.5,
                mdd_weight=1.0,
                tstat_weight=0.3,
                max_total_penalty=0.5,
            ),
            ensemble=EnsembleSearchConfig(
                max_iterations=8,
                early_stopping_patience=4,
                local_search_ratio=0.70,
                dirichlet_concentration=15.0,
                random_state=42,
            ),
            pruning=EnsemblePruningConfig(
                min_surviving_models=2,
                min_weight_threshold=0.05,
                score_drop_tolerance=0.02,
            ),
        ),
    )


@pytest.fixture
def ensemble_oof_dataset() -> tuple[Dict[str, Any], pd.DataFrame, pd.Series]:
    """앙상블 최적화·가지치기에서 유의미한 개선과 열위 모델 소거가 발생하는 3-모델 결정론적 OOF 행렬."""
    rng = np.random.default_rng(77)
    n_rows = 200
    dates = pd.bdate_range("2023-01-02", periods=n_rows)
    t = np.arange(n_rows, dtype=np.float64)

    latent = 0.025 * np.sin(2.0 * np.pi * t / 10.0) + 0.015 * np.cos(
        2.0 * np.pi * t / 6.0
    )
    y_oof = pd.Series(
        latent + rng.normal(0.0, 0.004, size=n_rows),
        index=dates,
        name="y_oof",
    )

    # ModelC를 강한 역방향 열위 모델로 배치해 1/3 균등 기준선 대비 탐색 개선·부트스트랩 통과·가지치기를 모두 검증
    oof_df = pd.DataFrame(
        {
            "ModelA": latent + rng.normal(0.0, 0.005, size=n_rows),
            "ModelB": 0.95 * latent + rng.normal(0.0, 0.006, size=n_rows),
            "ModelC": -1.5 * latent + rng.normal(0.0, 0.030, size=n_rows),
        },
        index=dates,
    )
    base_models: Dict[str, Any] = {
        "ModelA": object(),
        "ModelB": object(),
        "ModelC": object(),
    }
    return base_models, oof_df, y_oof


# ==============================================================================
# 0. Search Space Governance & Regularized Baseline Tests
# ==============================================================================
class TestSearchSpace:
    """build_conservative_search_space, get_regularized_baseline_params 및 경계 감사 검증."""

    def test_build_conservative_search_space_immutability_role_rules_and_grid_alignment(
        self,
    ) -> None:
        # 준비 (Arrange): 용량(수치·2~3개 다중 범주형·단일·불리언), 정규화, 서브샘플링, 중립·퇴화 명세 구성
        original_space: Dict[str, Dict[str, Any]] = {
            "max_depth": {"type": "int", "low": 2, "high": 6, "step": 1},
            "num_blocks": {"type": "categorical", "choices": [2, 4]},
            "num_layers": {"type": "categorical", "choices": [3, 1, 2]},
            "num_cross_layers": {"type": "categorical", "choices": [2]},
            "depth": {"type": "categorical", "choices": [False, True]},
            "batch_size": {"type": "categorical", "choices": [64, 128]},
            "learning_rate": {"type": "float", "low": 0.005, "high": 0.20, "log": True},
            "n_estimators": {"type": "int", "low": 50, "high": 500, "step": 25},
            "reg_lambda": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
            "dropout_rate": {"type": "float", "low": 0.10, "high": 0.35, "step": 0.05},
            "min_child_weight": {"type": "int", "low": 10, "high": 30, "step": 1},
            "subsample": {"type": "float", "low": 0.50, "high": 1.00, "step": 0.05},
            "colsample_bytree": {"type": "float", "low": 0.40, "high": 0.80, "step": 0.05},
            "max_features": {"type": "float", "low": 0.90, "high": 1.00, "step": 0.05},
            "l1_ratio": {"type": "float", "low": 0.01, "high": 0.99, "step": 0.01},
            "max_epochs": {"type": "int", "low": 20, "high": 20, "step": 5},
            "malformed_no_bounds": {"type": "float"},
            "unknown_type_param": {"type": "custom", "low": 0, "high": 1},
        }
        snapshot = copy.deepcopy(original_space)
        default_spaces = get_search_spaces()
        default_snapshots = {
            model_name: copy.deepcopy(space)
            for model_name, space in default_spaces.items()
        }

        # 실행 (Act)
        empty_res = build_conservative_search_space({}, model_name="Empty")
        conservative = build_conservative_search_space(original_space, model_name="Custom")
        tightened_defaults = {
            model_name: build_conservative_search_space(space, model_name=model_name)
            for model_name, space in default_spaces.items()
        }

        # 검증 (Assert): 빈 공간 반환 및 원본 비변경(딥카피) 보장
        assert empty_res == {}
        assert original_space == snapshot

        # 용량 상한 축소: 수치형(선형·로그·step floor) 및 2~3개 다중 수치 범주형 실제 축소 + 단일/불리언/비대상 보존
        assert conservative["max_depth"]["high"] == 4  # floor(2 + 0.65 * 4)
        assert conservative["num_blocks"]["choices"] == [2]
        assert conservative["num_layers"]["choices"] == [1, 2]
        assert conservative["num_cross_layers"]["choices"] == [2]
        assert conservative["depth"]["choices"] == [False, True]
        assert conservative["batch_size"]["choices"] == [64, 128]
        expected_lr_high = math.exp(
            math.log(0.005) + 0.65 * (math.log(0.20) - math.log(0.005))
        )
        assert conservative["learning_rate"]["high"] == pytest.approx(expected_lr_high)
        assert conservative["n_estimators"]["high"] == 325  # floor((50+0.65*450 - 50)/25)*25 + 50
        assert (conservative["n_estimators"]["high"] - 50) % 25 == 0

        # 정규화 하한 상향: 로그 기하 중앙값(0.1) 및 Decimal step 격자(0.25) 정합성
        assert conservative["reg_lambda"]["low"] == pytest.approx(0.1)
        assert conservative["dropout_rate"]["low"] == pytest.approx(0.25)
        assert (
            Decimal(str(conservative["dropout_rate"]["low"])) - Decimal("0.10")
        ) % Decimal("0.05") == Decimal("0")
        assert conservative["min_child_weight"]["low"] == 20

        # 서브샘플링 상한 <= 0.85 보수화 및 low > 0.85 시 low <= high 불변식 유지
        assert conservative["subsample"]["high"] == pytest.approx(SUBSAMPLE_CONSERVATIVE_MAX)
        assert conservative["colsample_bytree"]["high"] == pytest.approx(0.80)
        assert conservative["max_features"]["high"] == pytest.approx(0.90)

        # 중립·단일값·비표준 명세 무변경 보존
        assert conservative["l1_ratio"] == original_space["l1_ratio"]
        assert conservative["max_epochs"] == original_space["max_epochs"]
        assert conservative["malformed_no_bounds"] == original_space["malformed_no_bounds"]
        assert conservative["unknown_type_param"] == original_space["unknown_type_param"]

        # 기본 8종 탐색 공간 전수 보수화 및 Decimal step·log·경계 정합성 검증
        assert len(default_spaces) == 8
        for model_name, space in default_spaces.items():
            before = default_snapshots[model_name]
            tightened = tightened_defaults[model_name]
            assert space == before
            for param_name, spec in tightened.items():
                p_type = spec.get("type")
                if p_type in ("int", "float"):
                    assert spec["low"] <= spec["high"]
                    if p_type == "int":
                        assert isinstance(spec["low"], int) and isinstance(spec["high"], int)
                    if spec.get("log", False):
                        assert spec["low"] > 0.0
                    if spec.get("step") is not None:
                        d_orig_low = Decimal(str(before[param_name]["low"]))
                        d_step = Decimal(str(spec["step"]))
                        assert (Decimal(str(spec["low"])) - d_orig_low) % d_step == Decimal("0")
                        assert (Decimal(str(spec["high"])) - d_orig_low) % d_step == Decimal("0")
                    if param_name in {"subsample", "colsample_bytree", "max_features"}:
                        assert spec["high"] <= max(
                            float(before[param_name]["low"]),
                            SUBSAMPLE_CONSERVATIVE_MAX,
                        )

    def test_get_regularized_baseline_params_rules_depends_on_and_all_default_spaces(
        self,
    ) -> None:
        # 준비 (Arrange): 강건 손실, 수치형 범주(용량/정규화), depends_on(미선정 vs 명시 None 부모) 검증 공간
        custom_space: Dict[str, Dict[str, Any]] = {
            "objective": {
                "type": "categorical",
                "choices": ["reg:squarederror", "reg:pseudohubererror", "reg:absoluteerror"],
            },
            "loss_function": {
                "type": "categorical",
                "choices": ["RMSE", "MAE", "Huber:delta=1.0"],
            },
            "num_layers": {"type": "categorical", "choices": [3, 1, 2]},
            "l2_leaf_reg": {"type": "categorical", "choices": [1.0, 10.0, 5.0]},
            "empty_cat_parent": {"type": "categorical", "choices": []},
            "child_of_unselected_parent": {
                "type": "int",
                "low": 1,
                "high": 5,
                "depends_on": {"param": "empty_cat_parent", "value": None},
            },
            "explicit_none_parent": {"type": "categorical", "choices": [None, "alt"]},
            "child_of_explicit_none": {
                "type": "int",
                "low": 2,
                "high": 6,
                "step": 2,
                "depends_on": {"param": "explicit_none_parent", "value": None},
            },
            "child_of_mismatched_parent": {
                "type": "int",
                "low": 1,
                "high": 3,
                "depends_on": {"param": "explicit_none_parent", "value": "alt"},
            },
            "n_estimators": {"type": "int", "low": 100, "high": 500, "step": 50},
            "reg_lambda": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
            "subsample": {"type": "float", "low": 0.50, "high": 1.00, "step": 0.05},
            "max_features": {"type": "float", "low": 0.90, "high": 1.00, "step": 0.05},
            "l1_ratio": {"type": "float", "low": 0.01, "high": 0.99, "step": 0.01},
            "fixed_int": {"type": "int", "low": 4, "high": 4},
            "fixed_float": {"type": "float", "low": 0.25, "high": 0.25},
            "missing_bounds": {"type": "float"},
            "non_finite_bounds": {"type": "float", "low": 0.0, "high": float("inf")},
            "unknown_type": {"type": "custom", "low": 0, "high": 1},
        }

        default_spaces = get_search_spaces()

        # 실행 (Act)
        empty_baseline = get_regularized_baseline_params({}, model_name="Empty", random_state=77)
        custom_baseline = get_regularized_baseline_params(
            custom_space, model_name="Custom", random_state=19
        )
        default_baselines = {
            model_name: get_regularized_baseline_params(
                space, model_name=model_name, random_state=99
            )
            for model_name, space in default_spaces.items()
        }

        # 검증 (Assert): 빈 공간 시드 반환 및 강건 손실·수치 범주·depends_on·분위수 정합성
        assert empty_baseline == {"random_state": 77}
        assert custom_baseline["random_state"] == 19
        assert custom_baseline["objective"] == "reg:pseudohubererror"
        assert custom_baseline["loss_function"] == "Huber:delta=1.0"
        assert custom_baseline["num_layers"] == 1
        assert custom_baseline["l2_leaf_reg"] == pytest.approx(10.0)
        assert "empty_cat_parent" not in custom_baseline
        assert "child_of_unselected_parent" not in custom_baseline
        assert custom_baseline["explicit_none_parent"] is None
        assert custom_baseline["child_of_explicit_none"] == 4
        assert "child_of_mismatched_parent" not in custom_baseline
        assert custom_baseline["n_estimators"] == 200
        assert custom_baseline["reg_lambda"] == pytest.approx(1.0)
        # SUBSAMPLE_UPPER_BOUND_PARAMS: effective_high=0.85 기준 50% 스냅(0.70) 및 low>0.85 경계(0.90) 정밀 검증
        assert custom_baseline["subsample"] == pytest.approx(0.70)
        assert custom_baseline["max_features"] == pytest.approx(0.90)
        assert custom_baseline["l1_ratio"] == pytest.approx(0.50)
        assert custom_baseline["fixed_int"] == 4 and isinstance(custom_baseline["fixed_int"], int)
        assert custom_baseline["fixed_float"] == pytest.approx(0.25)
        assert "missing_bounds" not in custom_baseline
        assert "non_finite_bounds" not in custom_baseline
        assert "unknown_type" not in custom_baseline

        # 기본 8종 탐색 공간 전수 유효 파라미터 생성 검증
        for model_name, space in default_spaces.items():
            params = default_baselines[model_name]
            assert params["random_state"] == 99
            assert set(space.keys()).issubset(set(params.keys()))
            for param_name, spec in space.items():
                val = params[param_name]
                p_type = spec["type"]
                if p_type == "categorical":
                    assert val in spec["choices"]
                elif p_type == "int":
                    assert isinstance(val, int) and not isinstance(val, bool)
                    assert spec["low"] <= val <= spec["high"]
                    step = int(spec.get("step", 1))
                    assert (val - int(spec["low"])) % step == 0
                elif p_type == "float":
                    assert isinstance(val, float) and math.isfinite(val)
                    assert float(spec["low"]) <= val <= float(spec["high"])
                    if spec.get("log", False):
                        assert val > 0.0
                    if spec.get("step") is not None:
                        d_diff = Decimal(str(val)) - Decimal(str(spec["low"]))
                        assert d_diff % Decimal(str(spec["step"])) == Decimal("0")

        xgb_params = default_baselines["XGBoost"]
        cb_params = default_baselines["CatBoost"]
        assert xgb_params["objective"] == "reg:pseudohubererror"
        assert cb_params["loss_function"] == "Huber:delta=1.0"
        assert xgb_params["subsample"] == pytest.approx(0.70)
        assert xgb_params["colsample_bytree"] == pytest.approx(0.60)

    def test_audit_search_space_boundaries_handles_empty_and_multi_model_hits(
        self,
    ) -> None:
        # 준비 (Arrange)
        hit_df = pd.DataFrame(
            [
                {
                    ALGORITHM_COLUMN_NAME: "ElasticNet",
                    PARAMETER_COLUMN_NAME: "alpha",
                    "최적 파라미터 값 (Optimal Value)": 1e-3,
                }
            ]
        )

        class _BoundaryStubResult:
            def __init__(self, has_hits: bool, df: pd.DataFrame) -> None:
                setattr(self, BOUNDARY_HIT_ATTR_NAME, has_hits)
                setattr(self, BOUNDARY_DF_ATTR_NAME, df)

        # 실행 (Act)
        empty_audit = audit_search_space_boundaries(
            {"CleanModel": _BoundaryStubResult(False, pd.DataFrame())}
        )
        hit_audit = audit_search_space_boundaries(
            {
                "CleanModel": _BoundaryStubResult(False, pd.DataFrame()),
                "ElasticNet": _BoundaryStubResult(True, hit_df),
            }
        )

        # 검증 (Assert)
        assert empty_audit.empty
        assert list(hit_audit.index.names) == [
            ALGORITHM_COLUMN_NAME,
            PARAMETER_COLUMN_NAME,
        ]
        assert ("ElasticNet", "alpha") in hit_audit.index


# ==============================================================================
# 1. WalkForwardOptimizer Tests
# ==============================================================================
class TestWalkForwardOptimizer:
    """WalkForwardOptimizer 초기화 검증, SSOT 상속, Post-HPO 3단계 자동 선별 및 병렬 실행 검증."""

    def test_init_fail_fast_missing_splitter_and_invalid_model_config_type(
        self,
        fast_splitter: WalkForwardSplitter,
    ) -> None:
        # 준비 (Arrange)
        space = {"noise_mix": {"type": "float", "low": 0.0, "high": 0.5}}

        # 실행 (Act) & 검증 (Assert)
        with pytest.raises(ValueError, match="splitter or model_config"):
            WalkForwardOptimizer(
                model_class=_SignalBlendStubRegressor,
                search_space=space,
            )

        with pytest.raises(TypeError, match="ModelConfig"):
            WalkForwardOptimizer(
                model_class=_SignalBlendStubRegressor,
                search_space=space,
                splitter=fast_splitter,
                model_config={"invalid": True},  # type: ignore[arg-type]
            )

        with pytest.raises(TypeError, match="ModelConfig"):
            WalkForwardOptimizer.from_config(
                model_class=_SignalBlendStubRegressor,
                search_space=space,
                model_config="not-a-config",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("invalid_kwargs", "expected_pattern"),
        [
            ({"timeout": 0.0}, "timeout"),
            ({"warning_pbo": 0.55, "max_pbo": 0.50}, "warning_pbo and max_pbo"),
            ({"pbo_n_subblocks": 5}, "pbo_n_subblocks"),
            ({"bootstrap_method": "stationary"}, "bootstrap_method"),
            ({"bootstrap_method": 123}, "bootstrap_method"),
            ({"n_jobs": 0}, "n_jobs"),
            ({"n_trials": 0}, "n_trials"),
            ({"patience": -1}, "patience"),
            ({"random_state": True}, "random_state"),
            ({"half_life_days": -10.0}, "half_life_days"),
            ({"top_k_candidates": 0}, "top_k_candidates"),
            ({"tstat_threshold": -0.5}, "tstat_threshold"),
            ({"rir_threshold": 0.0}, "rir_threshold"),
            ({"mdd_threshold": 1.5}, "mdd_threshold"),
            ({"min_dsr_probability": 1.0}, "min_dsr_probability"),
            ({"bootstrap_block_size": 1}, "bootstrap_block_size"),
            ({"post_hpo_n_bootstraps": 0}, "post_hpo_n_bootstraps"),
            ({"ci_alpha": 0.0}, "ci_alpha"),
            ({"min_oob_ci_lower": float("inf")}, "min_oob_ci_lower"),
            ({"max_oob_loss_ratio": 1.2}, "max_oob_loss_ratio"),
            ({"nrmse_weight": -0.1}, "nrmse_weight"),
            ({"nrmse_threshold": 0.0}, "nrmse_threshold"),
            ({"enable_pbo_auto_retry": 1}, "enable_pbo_auto_retry"),
            ({"retry_n_trials_ratio": 0.0}, "retry_n_trials_ratio"),
            ({"retry_n_trials_ratio": 1.5}, "retry_n_trials_ratio"),
        ],
    )
    def test_init_fail_fast_invalid_numeric_and_policy_parameters(
        self,
        fast_splitter: WalkForwardSplitter,
        invalid_kwargs: Dict[str, Any],
        expected_pattern: str,
    ) -> None:
        # 준비 (Arrange)
        space = {"noise_mix": {"type": "float", "low": 0.0, "high": 0.5}}

        # 실행 (Act) & 검증 (Assert)
        with pytest.raises(ValueError, match=expected_pattern):
            WalkForwardOptimizer(
                model_class=_SignalBlendStubRegressor,
                search_space=space,
                splitter=fast_splitter,
                **invalid_kwargs,
            )

    def test_from_config_inherits_ssot_and_honors_explicit_overrides(
        self,
        fast_splitter: WalkForwardSplitter,
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 신규 SSOT 5개 필드 모두 기본 상수와 다른 비기본값(교차 SSOT 상속 포함)으로 구성
        space = {"noise_mix": {"type": "float", "low": 0.0, "high": 0.5}}
        non_default_ssot_config = ModelConfig(
            validation=fast_model_config.validation.model_copy(
                update={
                    "post_hpo": PostHpoSelectionConfig(
                        top_k_candidates=4,
                        fallback_to_default=True,
                        enable_pbo_auto_retry=False,
                        retry_n_trials_ratio=0.70,
                    )
                }
            ),
            evaluation=EvaluationConfig(
                ml_validity_gate=MLValidityGateConfig(max_rmse_ratio=1.15),
                statistical_gate=StatisticalGateConfig(
                    min_factor_tstat=2.10,
                    min_holdout_factor_tstat=1.45,
                ),
                weights=EvaluationWeightsConfig(layer_1_ml=0.30, layer_2_factor=0.70),
            ),
            optimization=fast_model_config.optimization.model_copy(
                update={
                    "soft_penalty": SoftPenaltyConfig(
                        robustness_penalty_lambda=0.5,
                        rir_weight=0.5,
                        mdd_weight=1.0,
                        tstat_weight=0.3,
                        nrmse_weight=0.65,
                        max_total_penalty=0.5,
                        tstat_threshold=None,
                        nrmse_threshold=None,
                    )
                }
            ),
        )

        # 실행 (Act)
        standalone_defaults = WalkForwardOptimizer(
            model_class=_SignalBlendStubRegressor,
            search_space=space,
            splitter=fast_splitter,
        )
        inherited = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=space,
            model_config=non_default_ssot_config,
        )
        overridden = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=space,
            model_config=non_default_ssot_config,
            n_trials=7,
            max_pbo=0.25,
            timeout=15.0,
            bootstrap_method="CBB",
            tstat_threshold=1.60,
            nrmse_weight=0.75,
            nrmse_threshold=0.90,
            enable_pbo_auto_retry=True,
            retry_n_trials_ratio=0.35,
        )

        # 검증 (Assert): model_config 미지정 직접 생성 시 SSOT 신규 기본 상수 적용 확인
        assert standalone_defaults.pbo_n_subblocks == 6
        assert standalone_defaults.tstat_threshold == pytest.approx(1.32)
        assert standalone_defaults.nrmse_threshold == pytest.approx(1.00)
        assert standalone_defaults.nrmse_weight == pytest.approx(0.50)
        assert standalone_defaults.enable_pbo_auto_retry is True
        assert standalone_defaults.retry_n_trials_ratio == pytest.approx(0.50)

        # 비기본값 ModelConfig 및 교차 SSOT(max_rmse_ratio->nrmse_threshold, min_holdout_factor_tstat->tstat_threshold) 상속 확인
        assert inherited.splitter.n_splits == 3
        assert inherited.splitter.forecast_horizon == 2
        assert inherited.weights.layer_1_ml == pytest.approx(0.30)
        assert inherited.weights.layer_2_factor == pytest.approx(0.70)
        assert inherited.n_trials == 3
        assert inherited.half_life_days == pytest.approx(252.0)
        assert inherited.pbo_n_subblocks == 4
        assert inherited.bootstrap_block_size == 12
        assert inherited.post_hpo_n_bootstraps == 10
        assert inherited.top_k_candidates == 4
        assert inherited.fallback_to_default is True
        assert inherited.tstat_threshold == pytest.approx(1.45)
        assert inherited.nrmse_threshold == pytest.approx(1.15)
        assert inherited.nrmse_weight == pytest.approx(0.65)
        assert inherited.enable_pbo_auto_retry is False
        assert inherited.retry_n_trials_ratio == pytest.approx(0.70)

        # 명시 오버라이드 우선 적용 및 warning_pbo 자동 비례 하향(0.25 * 0.30 / 0.50 = 0.15) 검증
        assert overridden.n_trials == 7
        assert overridden.max_pbo == pytest.approx(0.25)
        assert overridden.warning_pbo == pytest.approx(0.15)
        assert overridden.timeout == pytest.approx(15.0)
        assert overridden.bootstrap_method == "cbb"
        assert overridden.tstat_threshold == pytest.approx(1.60)
        assert overridden.nrmse_weight == pytest.approx(0.75)
        assert overridden.nrmse_threshold == pytest.approx(0.90)
        assert overridden.enable_pbo_auto_retry is True
        assert overridden.retry_n_trials_ratio == pytest.approx(0.35)

    def test_optimize_empty_dataset_raises_value_error(
        self,
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange)
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space={"noise_mix": {"type": "float", "low": 0.0, "high": 0.5}},
            model_config=fast_model_config,
        )
        empty_X = pd.DataFrame(columns=["signal"])
        empty_y = pd.Series(dtype=np.float64)

        # 실행 (Act) & 검증 (Assert)
        with pytest.raises(ValueError, match="비어 있습니다"):
            optimizer.optimize(X_train=empty_X, y_train=empty_y)

    def test_optimize_real_elasticnet_returns_complete_result_and_is_reproducible(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange)
        X_train, y_train = trending_dataset
        X_features = X_train[["signal", "aux_feature", "noise_feature"]]
        search_space = {
            "alpha": {"type": "float", "low": 1e-4, "high": 0.05, "log": True},
            "l1_ratio": {"type": "float", "low": 0.1, "high": 0.9, "step": 0.2},
        }
        optimizer_1 = WalkForwardOptimizer.from_config(
            model_class=ElasticNetRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            model_name="ElasticNet",
            n_trials=3,
        )
        optimizer_2 = WalkForwardOptimizer.from_config(
            model_class=ElasticNetRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            model_name="ElasticNet",
            n_trials=3,
        )

        # 실행 (Act)
        res_1: SingleOptimizationResult = optimizer_1.optimize(X_features, y_train)
        res_2: SingleOptimizationResult = optimizer_2.optimize(X_features, y_train)

        # 검증 (Assert)
        assert isinstance(res_1.best_model, ElasticNetRegressor)
        assert res_1.best_model.is_fitted is True
        assert np.isfinite(res_1.best_model.pred_std_) and res_1.best_model.pred_std_ > 0.0
        assert res_1.oof_predictions is not None and res_1.y_oof is not None
        assert res_1.oof_predictions.index.equals(res_1.y_oof.index)
        assert np.all(np.isfinite(res_1.oof_predictions.to_numpy()))
        assert 0.0 <= res_1.dsr <= 1.0
        assert res_1.dsr_report is not None
        assert res_1.pbo_report is not None
        assert res_1.selection_source in {
            SELECTION_SOURCE_BEST_TRIAL,
            SELECTION_SOURCE_FALLBACK_TRIAL,
            SELECTION_SOURCE_AUTO_RETRY_TRIAL,
            SELECTION_SOURCE_REGULARIZED_BASELINE,
            SELECTION_SOURCE_DEFAULT_BASELINE,
        }
        is_baseline = res_1.selection_source in {
            SELECTION_SOURCE_REGULARIZED_BASELINE,
            SELECTION_SOURCE_DEFAULT_BASELINE,
        }
        if is_baseline:
            # 베이스라인 폴백 시 Double Jeopardy 차단을 위해 pbo는 None이며 진단용 pbo_report만 보존
            assert res_1.pbo is None
            assert res_1.bootstrap_report is None
        else:
            assert res_1.pbo is not None and 0.0 <= res_1.pbo <= 1.0
            assert res_1.bootstrap_report is not None
        assert not res_1.fold_stability_df.empty
        assert {"Composite Score", "L1_ML", "L2_FACTOR"}.issubset(
            set(res_1.fold_stability_df.index)
        )
        assert res_1.trials_executed == 3
        assert res_1.total_search_time_seconds == pytest.approx(res_1.elapsed_seconds)
        assert len(res_1.trial_history_df) == 3

        # 동일 시드 재실행 시 완전 재현성 확인
        assert res_1.best_score == pytest.approx(res_2.best_score)
        assert res_1.dsr == pytest.approx(res_2.dsr)
        if res_1.pbo is None:
            assert res_2.pbo is None
        else:
            assert res_1.pbo == pytest.approx(res_2.pbo)
        assert res_1.selection_source == res_2.selection_source
        assert res_1.best_params == res_2.best_params
        pd.testing.assert_series_equal(res_1.oof_predictions, res_2.oof_predictions)

    def test_post_hpo_pbo_overfit_auto_retry_succeeds_with_conservative_space(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 1차 과적합 -> 보수적 공간 1회 Auto-Retry 구제 및 retry_n_trials_ratio 하한(10)·상한(1.0 -> 12) 예산 검증
        X_train, y_train = trending_dataset
        search_space = {
            "dropout_rate": {"type": "float", "low": 0.0, "high": 0.40},
            "max_depth": {"type": "categorical", "choices": [2, 4]},
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_AutoRetryRescuedStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            model_name="AutoRetryRescued",
            n_trials=12,
            enable_pbo_auto_retry=True,
            retry_n_trials_ratio=0.5,
            fallback_to_default=True,
        )
        full_ratio_optimizer = WalkForwardOptimizer.from_config(
            model_class=_AutoRetryRescuedStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            model_name="AutoRetryRescuedFull",
            n_trials=12,
            enable_pbo_auto_retry=True,
            retry_n_trials_ratio=1.0,
            fallback_to_default=True,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)
        full_ratio_result = full_ratio_optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): Retry Study·pbo·pbo_report 반환, 보수적 공간 준수 및 비율별 Trial 예산(10 vs 12) 검증
        assert result.selection_source == SELECTION_SOURCE_AUTO_RETRY_TRIAL
        assert result.selected_trial_number is not None
        assert result.study.study_name == "AutoRetryRescued_HPO_Retry"
        assert result.trials_executed == 10  # max(MIN_RETRY_TRIALS=10, round(12 * 0.5))
        assert result.pbo_report is not None
        assert result.pbo_report["is_overfit"] is False
        assert result.pbo is not None
        assert result.pbo == pytest.approx(float(result.pbo_report["pbo"]))
        assert result.pbo <= optimizer.max_pbo
        assert result.best_params["dropout_rate"] >= 0.20
        assert result.best_params["max_depth"] == 2
        # Retry Study Trial 0이 보수 공간 기준 강정규화 웜스타트 앵커(dropout=0.20+0.75*0.20=0.35, max_depth=2)로 큐잉됨을 검증
        assert result.study.trials[0].params["dropout_rate"] == pytest.approx(0.35)
        assert result.study.trials[0].params["max_depth"] == 2
        assert result.dsr_report is not None and result.dsr_report["is_overfit"] is False
        assert result.dsr_report["num_trials"] == 12 + 10  # 1차 + Auto-Retry 누적 시행 수(N1 + N2) DSR 반영
        assert result.bootstrap_report is not None
        assert result.bootstrap_report["is_overfit"] is False

        # retry_n_trials_ratio=1.0 상한 경계 및 MIN_RETRY_TRIALS 초과 비율(12 * 1.0 = 12) 산출 검증
        assert full_ratio_result.selection_source == SELECTION_SOURCE_AUTO_RETRY_TRIAL
        assert full_ratio_result.study.study_name == "AutoRetryRescuedFull_HPO_Retry"
        assert full_ratio_result.trials_executed == 12
        assert full_ratio_result.dsr_report is not None and full_ratio_result.dsr_report["num_trials"] == 12 + 12
        assert full_ratio_result.study.trials[0].params["dropout_rate"] == pytest.approx(0.35)
        assert full_ratio_result.study.trials[0].params["max_depth"] == 2
        assert full_ratio_result.pbo is not None and full_ratio_result.pbo <= full_ratio_optimizer.max_pbo

    def test_post_hpo_pbo_auto_retry_reoverfit_falls_back_to_regularized_baseline(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # 준비 (Arrange): 1차·Retry Study 모두 PBO > 0.50 재과적합 + 부스팅 use_early_stopping=True 추적
        init_kwargs_log: List[Dict[str, Any]] = []

        class _TrackedBoostingBlockOverfitStub(_BlockOverfitStubRegressor):
            def __init__(
                self,
                model_name: str = "XGBoostRetryPboFail",
                random_state: int = 42,
                n_estimators: int = 100,
                **hyperparameters: Any,
            ) -> None:
                init_kwargs_log.append({"n_estimators": n_estimators, **hyperparameters})
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    n_estimators=n_estimators,
                    **hyperparameters,
                )
                self.best_iteration_: Optional[int] = None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_TrackedBoostingBlockOverfitStub":
                super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)
                if "early_stopping_rounds" in self.hyperparameters:
                    self.best_iteration_ = 7
                return self

        X_train, y_train = trending_dataset
        search_space = {
            "target_block": {"type": "categorical", "choices": [0, 1, 2, 3]},
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_TrackedBoostingBlockOverfitStub,
            search_space=search_space,
            model_config=fast_model_config,
            model_name="XGBoostRetryPboFail",
            n_trials=5,
            enable_pbo_auto_retry=True,
            fallback_to_default=True,
        )

        # 실행 (Act)
        with caplog.at_level(logging.WARNING):
            result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): regularized_baseline 폴백, pbo=None(Double Jeopardy 차단), 1차 Study↔pbo_report 1:1 정합
        assert result.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
        assert result.selected_trial_number is None
        assert result.pbo is None
        assert result.pbo_report is not None and result.pbo_report["is_overfit"] is True
        assert result.study.study_name == "XGBoostRetryPboFail_HPO"
        assert result.trials_executed == 5
        assert 2 <= result.pbo_report["n_trials"] <= result.trials_executed
        assert result.bootstrap_report is None
        assert result.dsr_report is not None and result.dsr_report["num_trials"] == 1
        assert result.best_params["target_block"] == 0
        # 부스팅 강정규화 기준선 폴백 시 Detailed CV use_early_stopping=True 주입 및 Refit 반복수 반영
        assert any(kw.get("early_stopping_rounds") == 20 for kw in init_kwargs_log)
        assert "early_stopping_rounds" not in result.best_params
        assert result.best_params["n_estimators"] == 8
        assert "1회 Auto-Retry(n_trials=5)" in caplog.text
        assert "모두 CSCV PBO 과적합 확정" in caplog.text
        for pbo_str, max_str in re.findall(r"pbo=([0-9.]+)\s*>\s*max_pbo=([0-9.]+)", caplog.text):
            assert float(pbo_str) > float(max_str)

    def test_post_hpo_pbo_auto_retry_all_pruned_falls_back_to_regularized_baseline(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # 준비 (Arrange): 1차 PBO 과적합 후 Auto-Retry 보수 공간의 모든 Trial이 Pruned(완료 0건)되는 시나리오
        class _RetryAllPrunedStubRegressor(_AutoRetryRescuedStubRegressor):
            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_RetryAllPrunedStubRegressor":
                dropout = self.hyperparameters.get("dropout_rate")
                max_depth = int(self.hyperparameters.get("max_depth", 2))
                # 보수 공간(dropout >= 0.20, max_depth == 2) Trial은 모두 Pruned하고,
                # 원 공간 강정규화 기준선(dropout == 0.30, max_depth == 2)만 정상 적합 허용
                if (
                    dropout is not None
                    and float(dropout) >= 0.20
                    and max_depth == 2
                    and not math.isclose(float(dropout), 0.30, abs_tol=1e-12)
                ):
                    raise optuna.TrialPruned()
                return super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)

        X_train, y_train = trending_dataset
        search_space = {
            "dropout_rate": {"type": "float", "low": 0.0, "high": 0.40},
            "max_depth": {"type": "categorical", "choices": [2, 4]},
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_RetryAllPrunedStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            model_name="RetryAllPruned",
            n_trials=12,
            enable_pbo_auto_retry=True,
            retry_n_trials_ratio=0.5,
            fallback_to_default=True,
        )

        # 실행 (Act)
        with caplog.at_level(logging.WARNING):
            result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): 예외 없이 1차 Study↔pbo_report 1:1 정합 유지, regularized_baseline(pbo=None) 폴백 및 경고 로그 확인
        assert result.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
        assert result.selected_trial_number is None
        assert result.pbo is None
        assert result.study.study_name == "RetryAllPruned_HPO"
        assert result.pbo_report is not None and result.pbo_report["is_overfit"] is True
        assert 2 <= result.pbo_report["n_trials"] <= result.trials_executed
        assert result.bootstrap_report is None
        assert result.dsr_report is not None and result.dsr_report["num_trials"] == 1
        assert result.best_params["dropout_rate"] == pytest.approx(0.30)
        assert result.best_params["max_depth"] == 2
        assert "Auto-Retry 유효 완료 Trial 0건" in caplog.text

    def test_post_hpo_pbo_auto_retry_passes_pbo_but_topk_rejected_keeps_1st_study_and_truthful_log(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # 준비 (Arrange): 1차 PBO 과적합 -> Retry Study PBO 통과(0.0) -> Retry Top-K DSR 전원 기각
        init_kwargs_log: List[Dict[str, Any]] = []

        class _TrackedCatBoostRetryTopkRejectStub(_AutoRetryTopkRejectedStubRegressor):
            def __init__(
                self,
                model_name: str = "CatBoostRetryTopkReject",
                random_state: int = 42,
                iterations: int = 100,
                **hyperparameters: Any,
            ) -> None:
                init_kwargs_log.append({"iterations": iterations, **hyperparameters})
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    iterations=iterations,
                    **hyperparameters,
                )
                self.best_iteration_: Optional[int] = None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_TrackedCatBoostRetryTopkRejectStub":
                super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)
                if "early_stopping_rounds" in self.hyperparameters:
                    self.best_iteration_ = 9
                return self

        X_train, y_train = trending_dataset
        search_space = {
            "dropout_rate": {"type": "float", "low": 0.0, "high": 0.40},
            "max_depth": {"type": "categorical", "choices": [2, 4]},
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_TrackedCatBoostRetryTopkRejectStub,
            search_space=search_space,
            model_config=fast_model_config,
            model_name="CatBoostRetryTopkReject",
            n_trials=12,
            enable_pbo_auto_retry=True,
            retry_n_trials_ratio=0.5,
            fallback_to_default=True,
        )

        # 실행 (Act)
        with caplog.at_level(logging.WARNING):
            result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): 1차 Study↔pbo_report 1:1 정합, pbo=None, 거짓 부등식 로그 미출력, 부스팅 조기종료 활성
        assert result.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
        assert result.selected_trial_number is None
        assert result.pbo is None
        assert result.study.study_name == "CatBoostRetryTopkReject_HPO"
        assert result.pbo_report is not None and result.pbo_report["is_overfit"] is True
        assert result.trials_executed == 12
        assert 2 <= result.pbo_report["n_trials"] <= result.trials_executed
        assert result.bootstrap_report is None
        assert result.best_params["dropout_rate"] == pytest.approx(0.30)
        assert any(kw.get("early_stopping_rounds") == 20 for kw in init_kwargs_log)
        assert result.best_params["iterations"] == 10
        assert "early_stopping_rounds" not in result.best_params

        assert "Auto-Retry Study는 PBO 통과" in caplog.text
        assert "Top-K 후보가 DSR/Bootstrap에서 전원 기각" in caplog.text
        for pbo_str, max_str in re.findall(r"pbo=([0-9.]+)\s*>\s*max_pbo=([0-9.]+)", caplog.text):
            assert float(pbo_str) > float(max_str)

    def test_post_hpo_auto_retry_disabled_and_empty_search_space_default_fallback(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # 준비 (Arrange): (1) enable_pbo_auto_retry=False 직접 폴백, (2) 빈 search_space -> default_baseline(조기종료 비활성)
        X_train, y_train = trending_dataset
        no_retry_opt = WalkForwardOptimizer.from_config(
            model_class=_BlockOverfitStubRegressor,
            search_space={"target_block": {"type": "categorical", "choices": [0, 1, 2, 3]}},
            model_config=fast_model_config,
            model_name="NoRetryStub",
            n_trials=5,
            enable_pbo_auto_retry=False,
            fallback_to_default=True,
        )

        init_kwargs_log: List[Dict[str, Any]] = []

        class _TrackedEmptySpaceXGBoostStub(_SignalBlendStubRegressor):
            def __init__(
                self,
                model_name: str = "XGBoostEmptySpace",
                random_state: int = 42,
                n_estimators: int = 100,
                **hyperparameters: Any,
            ) -> None:
                init_kwargs_log.append({"n_estimators": n_estimators, **hyperparameters})
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    n_estimators=n_estimators,
                    **hyperparameters,
                )
                self.best_iteration_: Optional[int] = None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_TrackedEmptySpaceXGBoostStub":
                super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)
                self.best_iteration_ = 7
                return self

        empty_space_opt = WalkForwardOptimizer.from_config(
            model_class=_TrackedEmptySpaceXGBoostStub,
            search_space={},
            model_config=fast_model_config,
            model_name="XGBoostEmptySpace",
            n_trials=2,
            fallback_to_default=True,
        )

        # 실행 (Act)
        with caplog.at_level(logging.WARNING):
            no_retry_res = no_retry_opt.optimize(X_train=X_train, y_train=y_train)
            empty_space_res = empty_space_opt.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): (1) Auto-Retry 미실행 직접 regularized_baseline 폴백
        assert no_retry_res.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
        assert no_retry_res.selected_trial_number is None
        assert no_retry_res.pbo is None
        assert no_retry_res.pbo_report is not None and no_retry_res.pbo_report["is_overfit"] is True
        assert no_retry_res.study.study_name == "NoRetryStub_HPO"
        assert "Auto-Retry 미활성" in caplog.text
        assert "1회 Auto-Retry(" not in caplog.text

        # (2) 빈 search_space -> default_baseline(use_early_stopping=False, pbo is None, n_estimators 보존)
        assert empty_space_res.selection_source == SELECTION_SOURCE_DEFAULT_BASELINE
        assert empty_space_res.selected_trial_number is None
        assert empty_space_res.best_params == {}
        assert empty_space_res.pbo is None
        assert empty_space_res.best_score == pytest.approx(empty_space_res.default_score)
        assert all("early_stopping_rounds" not in kw for kw in init_kwargs_log)
        assert empty_space_res.best_model.hyperparameters["n_estimators"] == 100

    def test_post_hpo_branch1_study_pbo_overfit_with_fallback_disabled_continues_topk(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): PBO 과적합 상태이지만 fallback_to_default=False로 Top-K 검증 지속 경로 확인
        X_train, y_train = trending_dataset
        search_space = {
            "target_block": {"type": "categorical", "choices": [0, 1, 2, 3]},
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_BlockOverfitStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            n_trials=5,
            fallback_to_default=False,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): PBO 과적합이 감지되어도 Default로 즉시 폴백하지 않고 Top-K 감사 후 Trial 기록 유지
        assert result.pbo_report is not None
        assert result.pbo_report["is_overfit"] is True
        assert result.pbo is not None and result.pbo > optimizer.max_pbo
        assert result.selection_source != SELECTION_SOURCE_DEFAULT_BASELINE
        assert result.selected_trial_number is not None
        assert "target_block" in result.best_params
        assert result.dsr_report is not None
        assert result.dsr_report["num_trials"] == 5

    def test_post_hpo_branch2_top1_fails_dsr_and_top2_selected_as_fallback_trial(
        self,
        tiered_selection_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 연속 quality 탐색에서 Top-1(>=0.70)은 높은 CV·DSR 기각, 차순위(0.20~0.70)는 DSR·Bootstrap 통과
        X_train, y_train = tiered_selection_dataset
        search_space = {
            "quality": {"type": "float", "low": 0.25, "high": 0.95},
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_TieredQualityStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            n_trials=4,
            top_k_candidates=4,
            mdd_weight=0.0,
            rir_weight=0.0,
            tstat_weight=0.0,
            nrmse_weight=0.0,
            robustness_penalty_lambda=0.0,
            fallback_to_default=True,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): Study PBO 통과 후 Top-1 기각 -> 차순위 후보가 fallback_trial로 채택됨
        assert result.pbo_report is not None
        assert result.pbo_report["is_overfit"] is False
        assert result.selection_source == "fallback_trial"
        assert result.selected_trial_number is not None
        assert 0.20 <= result.best_params["quality"] < 0.70
        assert result.dsr_report is not None and result.dsr_report["is_overfit"] is False
        assert result.bootstrap_report is not None
        assert result.bootstrap_report["is_overfit"] is False

    def test_post_hpo_branch2b_top1_passes_dsr_fails_bootstrap_and_top2_reuses_baseline_cache(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): Top-1은 DSR 통과 후 Purged Bootstrap에서 기각, Top-2는 캐싱된 기준선 OOB 재사용으로 통과
        X_train, y_train = trending_dataset
        search_space = {
            "quality": {"type": "float", "low": 0.25, "high": 0.95},
        }
        common_kwargs: Dict[str, Any] = {
            "model_class": _BootstrapRejectionStubRegressor,
            "search_space": search_space,
            "model_config": fast_model_config,
            "n_trials": 4,
            "rir_threshold": 1.25,
            "rir_weight": 0.5,
            "mdd_weight": 0.0,
            "tstat_weight": 0.0,
            "robustness_penalty_lambda": 0.0,
            "max_total_penalty": 0.65,
        }
        top1_only_opt = WalkForwardOptimizer.from_config(
            **common_kwargs,
            top_k_candidates=1,
            fallback_to_default=False,
        )
        fallback_opt = WalkForwardOptimizer.from_config(
            **common_kwargs,
            top_k_candidates=4,
            fallback_to_default=True,
        )

        # 실행 (Act)
        top1_audit = top1_only_opt.optimize(X_train=X_train, y_train=y_train)
        result = fallback_opt.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): (1) Top-1이 DSR은 통과(False)하고 Bootstrap만 단독 기각(True)됨을 직접 확정
        assert top1_audit.dsr_report is not None and top1_audit.dsr_report["is_overfit"] is False
        assert top1_audit.bootstrap_report is not None
        assert top1_audit.bootstrap_report["is_overfit"] is True
        assert top1_audit.best_params["quality"] >= 0.70

        # (2) Top-1 Bootstrap 기각 후 Top-2가 cached_baseline_oob_scores를 재사용해 fallback_trial로 채택됨
        assert result.pbo_report is not None
        assert result.pbo_report["is_overfit"] is False
        assert result.selection_source == "fallback_trial"
        assert result.selected_trial_number is not None
        assert 0.20 <= result.best_params["quality"] < 0.70
        assert result.dsr_report is not None and result.dsr_report["is_overfit"] is False
        assert result.bootstrap_report is not None
        assert result.bootstrap_report["is_overfit"] is False
        assert result.bootstrap_report["oob_loss_ratio"] <= fallback_opt.max_oob_loss_ratio

    def test_post_hpo_branch3_all_topk_fail_regularized_fallback_enables_boosting_early_stopping(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 부스팅 명칭 모델에서 init 인자와 n_estimators 덮어쓰기 여부를 추적
        init_kwargs_log: List[Dict[str, Any]] = []

        class _TrackedXGBoostFailingStub(_AlwaysFailTunedStubRegressor):
            def __init__(
                self,
                model_name: str = "XGBoostStub",
                random_state: int = 42,
                n_estimators: int = 100,
                **hyperparameters: Any,
            ) -> None:
                init_kwargs_log.append(
                    {"n_estimators": n_estimators, **hyperparameters}
                )
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    n_estimators=n_estimators,
                    **hyperparameters,
                )
                self.best_iteration_: Optional[int] = None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_TrackedXGBoostFailingStub":
                super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)
                self.best_iteration_ = 7
                return self

        X_train, y_train = trending_dataset
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_TrackedXGBoostFailingStub,
            search_space={"strength": {"type": "float", "low": 0.1, "high": 2.0}},
            model_config=fast_model_config,
            model_name="XGBoostStub",
            n_trials=3,
            fallback_to_default=True,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): 비어 있지 않은 탐색 공간에서 Top-K 전원 기각 시 regularized_baseline 폴백(pbo=None, 조기종료 활성)
        assert result.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE
        assert result.selected_trial_number is None
        assert result.pbo is None
        assert result.best_params["strength"] == pytest.approx(1.05)
        assert any(kw.get("early_stopping_rounds") == 20 for kw in init_kwargs_log)
        assert "early_stopping_rounds" not in result.best_params
        assert result.best_params["n_estimators"] == 8
        assert result.best_model.hyperparameters["n_estimators"] == 8

    def test_boosting_accepted_trial_injects_early_stopping_and_propagates_optimal_iterations(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 통과하는 부스팅 모델의 Detailed CV 조기종료 주입 및 Refit 반복수 반영 확인
        init_kwargs_log: List[Dict[str, Any]] = []

        class _TrackedXGBoostPassingStub(_SignalBlendStubRegressor):
            def __init__(
                self,
                model_name: str = "XGBoostPassStub",
                random_state: int = 42,
                n_estimators: int = 100,
                **hyperparameters: Any,
            ) -> None:
                init_kwargs_log.append(
                    {"n_estimators": n_estimators, **hyperparameters}
                )
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    n_estimators=n_estimators,
                    **hyperparameters,
                )
                self.best_iteration_: Optional[int] = None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_TrackedXGBoostPassingStub":
                super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)
                if "early_stopping_rounds" in self.hyperparameters:
                    self.best_iteration_ = 7
                return self

        X_train, y_train = trending_dataset
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_TrackedXGBoostPassingStub,
            search_space={"noise_mix": {"type": "float", "low": 0.0, "high": 0.45}},
            model_config=fast_model_config,
            model_name="XGBoostPassStub",
            n_trials=3,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): Detailed CV에서 early_stopping_rounds=20 주입, best_iteration+1=8 반영, Refit 전 제거
        assert result.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert any(kw.get("early_stopping_rounds") == 20 for kw in init_kwargs_log)
        assert "early_stopping_rounds" not in result.best_params
        assert "early_stopping_rounds" not in init_kwargs_log[-1]
        assert result.best_params["n_estimators"] == 8
        assert result.best_model.hyperparameters["n_estimators"] == 8

    def test_post_hpo_branch4_fallback_to_default_false_retains_best_trial_record(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange)
        X_train, y_train = trending_dataset
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_AlwaysFailTunedStubRegressor,
            search_space={"strength": {"type": "float", "low": 0.1, "high": 2.0}},
            model_config=fast_model_config,
            n_trials=3,
            fallback_to_default=False,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): Top-K 전원 기각이어도 Default 폴백 없이 최고 Trial 기록을 유지
        assert result.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert result.selected_trial_number is not None
        assert "strength" in result.best_params
        assert result.dsr_report is not None and result.dsr_report["is_overfit"] is True

    def test_post_hpo_zero_completed_trials_and_short_oof_safe_skip(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): (1) 모든 Trial이 Pruned되어 완료 Trial 0건인 경우 (2) 극소 OOF 표본으로 PBO·Bootstrap 안전 스킵
        X_train, y_train = trending_dataset
        pruned_optimizer = WalkForwardOptimizer.from_config(
            model_class=_AllPrunedTunedStubRegressor,
            search_space={"noise_mix": {"type": "float", "low": 0.05, "high": 0.30}},
            model_config=fast_model_config,
            n_trials=2,
        )

        short_X = X_train.iloc[:40]
        short_y = y_train.iloc[:40]
        short_splitter = WalkForwardSplitter(
            n_splits=2, forecast_horizon=2, min_train_ratio=0.5
        )
        short_optimizer = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space={"noise_mix": {"type": "float", "low": 0.0, "high": 0.4}},
            model_config=fast_model_config,
            splitter=short_splitter,
            n_trials=2,
        )

        # 실행 (Act)
        pruned_res = pruned_optimizer.optimize(X_train=X_train, y_train=y_train)
        short_res = short_optimizer.optimize(X_train=short_X, y_train=short_y)

        # 검증 (Assert)
        assert pruned_res.trials_executed == 0
        assert pruned_res.selection_source == SELECTION_SOURCE_DEFAULT_BASELINE
        assert pruned_res.selected_trial_number is None
        assert pruned_res.best_params == {}

        # OOF 길이 20 < PBO 최소(24) & Bootstrap 최소(40)이므로 안전 스킵 후 DSR만으로 정상 완료
        assert short_res.pbo is None and short_res.pbo_report is None
        assert short_res.bootstrap_report is None
        assert short_res.dsr_report is not None
        assert np.isfinite(short_res.best_score)

    def test_parallel_n_jobs_2_thread_safe_lossless_collection(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 병렬 n_jobs=2 환경에서 trial_oof_map·trial_sharpe_map의 스레드 안전 무손실 수집 검증
        X_train, y_train = trending_dataset
        search_space = {
            "noise_mix": {"type": "float", "low": 0.15, "high": 0.45},
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            n_trials=4,
            n_jobs=2,
        )

        # 실행 (Act)
        res = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): 4개 Trial 전부 유실 없이 수집되어 DSR(num_trials=4)·PBO(n_trials=4)·OOF 정합성 보장
        assert res.trials_executed == 4
        assert len(res.trial_history_df) == 4
        assert res.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert res.dsr_report is not None
        assert res.dsr_report["num_trials"] == 4
        assert np.isfinite(res.dsr) and 0.0 <= res.dsr <= 1.0
        assert res.pbo_report is not None
        assert res.pbo_report["n_trials"] == 4
        assert res.pbo is not None and np.isfinite(res.pbo) and 0.0 <= res.pbo <= 1.0
        assert res.oof_predictions is not None and res.y_oof is not None
        assert res.oof_predictions.index.equals(res.y_oof.index)
        assert np.all(np.isfinite(res.oof_predictions.to_numpy()))

    def test_zero_tstat_threshold_decay_weights_boundary_hit_and_search_space_types(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): tstat_threshold=0.0 영나눗셈 방어, 지수 감쇠 가중치 수식, 경계 도달 감사 및 조건부 탐색 공간 검증
        X_train, y_train = trending_dataset
        half_life = 120.0
        search_space = {
            "mode": {"type": "categorical", "choices": ["linear"]},
            "noise_mix": {"type": "float", "low": 0.0, "high": 0.4, "step": 0.2},
            "extra_step": {
                "type": "int",
                "low": 2,
                "high": 6,
                "step": 2,
                "depends_on": {"param": "mode", "value": "linear"},
            },
            "extra_int": {"type": "int", "low": 1, "high": 3},
            "skipped_param": {
                "type": "int",
                "low": 1,
                "high": 3,
                "depends_on": {"param": "mode", "value": "never_matched"},
            },
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            n_trials=4,
            patience=2,
            pruning=True,
            half_life_days=half_life,
            tstat_threshold=0.0,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert)
        assert np.isfinite(result.best_score)
        assert result.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert result.has_boundary_hits is True
        assert not result.boundary_audit_dataframe.empty
        assert set(result.boundary_audit_dataframe["파라미터 명칭"]).issubset(
            {"noise_mix", "extra_step", "extra_int"}
        )
        assert "skipped_param" not in result.best_params

        # Full Refit 시 주입된 지수 시간 감쇠 샘플 가중치의 단조 증가·평균 1.0·반감기 비율 불변식 검증
        assert isinstance(result.best_model, _SignalBlendStubRegressor)
        refit_weights = result.best_model.recorded_sample_weights[-1]
        assert len(refit_weights) == len(X_train)
        assert np.mean(refit_weights) == pytest.approx(1.0)
        assert np.all(np.diff(refit_weights) > 0.0)
        expected_ratio = 2.0 ** (-(len(X_train) - 1) / half_life)
        assert refit_weights[0] / refit_weights[-1] == pytest.approx(expected_ratio)

    def test_early_stopping_callback_halts_stagnant_study_before_n_trials(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 모든 Trial이 동일 점수를 반환하는 정체 스텁으로 patience=2 조기 종료를 유도
        class _ConstantScoreStubRegressor(_SignalBlendStubRegressor):
            def predict(self, X_test: pd.DataFrame) -> pd.Series:
                self._validate_fitted_state("predict")
                aligned = self._align_predict_features(X_test)
                sig = aligned["signal"].to_numpy(dtype=np.float64)
                return self._format_prediction_series(sig, aligned.index)

        X_train, y_train = trending_dataset
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_ConstantScoreStubRegressor,
            search_space={"noise_mix": {"type": "float", "low": 0.0, "high": 0.5}},
            model_config=fast_model_config,
            n_trials=8,
            patience=2,
        )

        # 실행 (Act)
        result = optimizer.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): Trial 0 기준 수립 후 연속 2회(Trial 1, 2) 미개선으로 3회 만에 조기 종료됨
        assert result.trials_executed == 3
        assert result.trials_executed < optimizer.n_trials
        assert len(result.trial_history_df) == 3

    def test_soft_penalty_and_downside_robustness_numerical_oracle(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): Fold별 상이한 점수와 양의 MDD·낮은 t-stat·초과 NRMSE가 나오도록 Default 예측을 구성
        class _OraclePenaltyStubRegressor(_AlwaysFailTunedStubRegressor):
            def predict(self, X_test: pd.DataFrame) -> pd.Series:
                self._validate_fitted_state("predict")
                aligned = self._align_predict_features(X_test)
                sig = aligned["signal"].to_numpy(dtype=np.float64)
                noise = aligned["noise_feature"].to_numpy(dtype=np.float64)
                preds = 0.42 * sig + 0.58 * noise
                return self._format_prediction_series(preds, aligned.index)

        X_train, y_train = trending_dataset
        common_kwargs: Dict[str, Any] = {
            "model_class": _OraclePenaltyStubRegressor,
            "search_space": {},
            "model_config": fast_model_config,
            "n_trials": 2,
            "fallback_to_default": True,
        }

        # 실행 (Act): (1) 무페널티 기준선, (2) 비클램핑(MDD+tstat), (3) max_total_penalty 클램핑,
        # (4) RIR 페널티, (5) NRMSE 페널티 활성/비활성 독립 수식 오라클
        res_zero = WalkForwardOptimizer.from_config(
            **common_kwargs,
            robustness_penalty_lambda=0.0,
            rir_weight=0.0,
            mdd_weight=0.0,
            tstat_weight=0.0,
            nrmse_weight=0.0,
            max_total_penalty=5.0,
        ).optimize(X_train=X_train, y_train=y_train)

        res_uncapped = WalkForwardOptimizer.from_config(
            **common_kwargs,
            robustness_penalty_lambda=0.5,
            rir_weight=0.0,
            mdd_threshold=0.001,
            mdd_weight=1.0,
            tstat_threshold=10.0,
            tstat_weight=0.50,
            nrmse_weight=0.0,
            max_total_penalty=5.0,
        ).optimize(X_train=X_train, y_train=y_train)

        res_capped = WalkForwardOptimizer.from_config(
            **common_kwargs,
            robustness_penalty_lambda=0.5,
            rir_weight=0.0,
            mdd_threshold=0.001,
            mdd_weight=1.0,
            tstat_threshold=10.0,
            tstat_weight=0.50,
            nrmse_weight=0.0,
            max_total_penalty=0.10,
        ).optimize(X_train=X_train, y_train=y_train)

        res_rir = WalkForwardOptimizer.from_config(
            **common_kwargs,
            robustness_penalty_lambda=0.0,
            rir_threshold=0.5,
            rir_weight=0.5,
            mdd_weight=0.0,
            tstat_weight=0.0,
            nrmse_weight=0.0,
            max_total_penalty=5.0,
        ).optimize(X_train=X_train, y_train=y_train)

        res_nrmse_active = WalkForwardOptimizer.from_config(
            **common_kwargs,
            robustness_penalty_lambda=0.0,
            rir_weight=0.0,
            mdd_weight=0.0,
            tstat_weight=0.0,
            nrmse_threshold=0.50,
            nrmse_weight=0.60,
            max_total_penalty=5.0,
        ).optimize(X_train=X_train, y_train=y_train)

        res_nrmse_capped = WalkForwardOptimizer.from_config(
            **common_kwargs,
            robustness_penalty_lambda=0.0,
            rir_weight=0.0,
            mdd_weight=0.0,
            tstat_weight=0.0,
            nrmse_threshold=0.50,
            nrmse_weight=0.60,
            max_total_penalty=0.05,
        ).optimize(X_train=X_train, y_train=y_train)

        res_nrmse_inactive = WalkForwardOptimizer.from_config(
            **common_kwargs,
            robustness_penalty_lambda=0.0,
            rir_weight=0.0,
            mdd_weight=0.0,
            tstat_weight=0.0,
            nrmse_threshold=5.0,
            nrmse_weight=0.60,
            max_total_penalty=5.0,
        ).optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): fold_stability_df, default_metrics 및 Fold별 독립 NRMSE 수식과 default_score 일치 검증
        assert res_zero.selection_source == SELECTION_SOURCE_DEFAULT_BASELINE
        fold_scores = np.array(
            [
                float(res_zero.fold_stability_df.loc["Composite Score", f"Fold {i}"])
                for i in (1, 2, 3)
            ],
            dtype=np.float64,
        )
        base_score = float(np.mean(fold_scores))
        downside_std = float(np.sqrt(np.mean(np.minimum(0.0, fold_scores - base_score) ** 2)))
        avg_mdd = float(res_zero.default_metrics[EvaluationMetric.MDD])
        avg_tstat = float(res_zero.default_metrics[EvaluationMetric.FACTOR_T_STAT])

        expected_mdd_pen = max(0.0, avg_mdd - 0.001) * 1.0
        expected_tstat_pen = max(0.0, (10.0 - avg_tstat) / 10.0) * 0.50
        raw_total_pen = expected_mdd_pen + expected_tstat_pen

        # 독립 Fold NRMSE 평균 검산: 각 검증 Fold별 rmse / std(y_val_fold, ddof=1)
        oracle_splitter = WalkForwardSplitter(
            n_splits=3, forecast_horizon=2, min_train_ratio=0.40
        )
        expected_fold_nrmses: List[float] = []
        for _, _, X_val_fold, y_val_fold in oracle_splitter.split_walk_forward(
            X=X_train, y=y_train
        ):
            val_pred = (
                0.42 * X_val_fold["signal"].to_numpy(dtype=np.float64)
                + 0.58 * X_val_fold["noise_feature"].to_numpy(dtype=np.float64)
            )
            fold_rmse = float(metrics.rmse(y_val_fold.to_numpy(dtype=np.float64), val_pred))
            fold_std = float(y_val_fold.std(ddof=1))
            expected_fold_nrmses.append(fold_rmse / fold_std)
        expected_mean_nrmse = float(np.mean(expected_fold_nrmses))
        expected_nrmse_pen = max(0.0, (expected_mean_nrmse - 0.50) * 0.60)

        assert downside_std > 0.0
        assert expected_mdd_pen > 0.0
        assert expected_tstat_pen > 0.0
        assert expected_nrmse_pen > 0.05  # max_total_penalty=0.05 클램핑이 NRMSE 단독에도 발동됨을 확인
        assert raw_total_pen > 0.10  # max_total_penalty=0.10 클램핑이 실제 발동됨을 확인

        assert res_zero.default_score == pytest.approx(base_score)
        assert res_uncapped.default_score == pytest.approx(
            base_score - 0.5 * downside_std - raw_total_pen
        )
        assert res_capped.default_score == pytest.approx(
            base_score - 0.5 * downside_std - 0.10
        )
        assert res_nrmse_inactive.default_score == pytest.approx(base_score)
        assert res_nrmse_active.default_score == pytest.approx(
            base_score - expected_nrmse_pen
        )
        assert res_nrmse_capped.default_score == pytest.approx(base_score - 0.05)
        assert res_nrmse_active.default_score < res_nrmse_capped.default_score < res_zero.default_score
        assert res_uncapped.default_score < res_capped.default_score < res_zero.default_score
        assert res_rir.default_score < res_zero.default_score

    def test_fold_nrmse_constant_ieee754_validation_fold_falls_back_safely(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 검증 Fold 전 구간이 상수 0.1(std ~ 4.2e-17 < ZERO_VARIANCE_EPSILON)인 시계열 구성
        class _ConstantOffsetStubRegressor(_SignalBlendStubRegressor):
            def __init__(
                self,
                model_name: str = "ConstOffsetStub",
                random_state: int = 42,
                offset: float = 0.02,
                **hyperparameters: Any,
            ) -> None:
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    offset=offset,
                    **hyperparameters,
                )

            def predict(self, X_test: pd.DataFrame) -> pd.Series:
                self._validate_fitted_state("predict")
                offset = float(self.hyperparameters.get("offset", 0.02))
                return self._format_prediction_series(
                    np.full(len(X_test), 0.1 + offset, dtype=np.float64),
                    X_test.index,
                )

        X_train, y_orig = trending_dataset
        # (A) 학습 구간(0..95)은 비영분산, 검증 구간(96..239)은 IEEE-754 상수 0.1 -> overall target_std로 안전 폴백
        y_const_val = y_orig.copy()
        y_const_val.iloc[96:] = 0.1
        fold_raw_std = float(y_const_val.iloc[96:144].std(ddof=1))
        assert 0.0 < fold_raw_std < metrics.ZERO_VARIANCE_EPSILON
        overall_target_std = float(np.std(y_const_val.to_numpy(dtype=np.float64), ddof=1))
        assert overall_target_std > metrics.ZERO_VARIANCE_EPSILON

        # (B) 전체 타깃이 상수 0.1 -> overall target_std도 <= ZERO_VARIANCE_EPSILON -> 최종 1.0 폴백
        y_all_const = pd.Series(
            np.full(len(X_train), 0.1, dtype=np.float64),
            index=X_train.index,
            name="const_target",
        )

        # 실행 (Act)
        common_zero_other = {
            "search_space": {},
            "model_config": fast_model_config,
            "n_trials": 2,
            "robustness_penalty_lambda": 0.0,
            "rir_weight": 0.0,
            "mdd_weight": 0.0,
            "tstat_weight": 0.0,
            "max_total_penalty": 5.0,
        }
        res_a_zero = WalkForwardOptimizer.from_config(
            model_class=_ConstantOffsetStubRegressor,
            nrmse_weight=0.0,
            **common_zero_other,
        ).optimize(X_train=X_train, y_train=y_const_val)
        res_a_pen = WalkForwardOptimizer.from_config(
            model_class=_ConstantOffsetStubRegressor,
            nrmse_threshold=0.10,
            nrmse_weight=0.50,
            **common_zero_other,
        ).optimize(X_train=X_train, y_train=y_const_val)

        class _LargeOffsetStubRegressor(_ConstantOffsetStubRegressor):
            def __init__(
                self,
                model_name: str = "LargeOffsetStub",
                random_state: int = 42,
                **hyperparameters: Any,
            ) -> None:
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    offset=1.4,
                    **hyperparameters,
                )

        res_b_zero = WalkForwardOptimizer.from_config(
            model_class=_LargeOffsetStubRegressor,
            nrmse_weight=0.0,
            **common_zero_other,
        ).optimize(X_train=X_train, y_train=y_all_const)
        res_b_pen = WalkForwardOptimizer.from_config(
            model_class=_LargeOffsetStubRegressor,
            nrmse_threshold=1.00,
            nrmse_weight=0.50,
            **common_zero_other,
        ).optimize(X_train=X_train, y_train=y_all_const)

        # 검증 (Assert): IEEE-754 4.2e-17 나눗셈 폭발(5.0 상한 포화) 없이 정확한 폴백 척도 기반 페널티 산출
        expected_pen_a = max(0.0, (0.02 / overall_target_std - 0.10) * 0.50)
        assert expected_pen_a < 1.0
        assert (res_a_zero.default_score - res_a_pen.default_score) == pytest.approx(
            expected_pen_a, abs=1e-12
        )

        # 전체 상수 타깃 시 1.0 폴백: val_rmse=1.4 -> NRMSE=1.4 -> penalty=(1.4 - 1.0)*0.5 = 0.20
        assert (res_b_zero.default_score - res_b_pen.default_score) == pytest.approx(
            0.20, abs=1e-12
        )

        # 상수 예측(0.12)의 IEEE-754 반올림 std(< ZERO_VARIANCE_EPSILON)에서도 Refit pred_std_가 1.0으로 안전 폴백됨을 검증
        const_pred_raw_std = float(
            np.std(np.full(len(X_train), 0.12, dtype=np.float64), ddof=1)
        )
        assert 0.0 < const_pred_raw_std < metrics.ZERO_VARIANCE_EPSILON
        assert res_a_zero.best_model.pred_std_ == pytest.approx(1.0)

    def test_unsupported_search_space_type_raises_value_error(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange)
        X_train, y_train = trending_dataset
        invalid_space = {
            "noise_mix": {"type": "unsupported_type", "low": 0.1, "high": 0.4}
        }
        optimizer = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=invalid_space,
            model_config=fast_model_config,
            n_trials=1,
        )

        # 실행 (Act) & 검증 (Assert)
        with pytest.raises(ValueError, match="지원하지 않는 Search Space 타입"):
            optimizer.optimize(X_train=X_train, y_train=y_train)

    def test_purged_inner_validation_zero_leakage_gap_and_fallback_invariants(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 모든 fit() 호출 시점의 X_train·X_val 인덱스, 가중치, 조기종료 파라미터를 기록하는 경량 스텁
        X_train, y_train = trending_dataset
        horizon = 5
        splitter_h5 = WalkForwardSplitter(
            n_splits=3,
            forecast_horizon=horizon,
            min_train_ratio=0.40,
        )
        expected_folds = list(splitter_h5.split_walk_forward(X=X_train, y=y_train))

        boosting_fit_log: List[Dict[str, Any]] = []

        class _LeakAuditXGBoostStub(_SignalBlendStubRegressor):
            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_LeakAuditXGBoostStub":
                boosting_fit_log.append(
                    {
                        "x_train_index": X_train.index.copy(),
                        "x_val_index": X_val.index.copy() if X_val is not None else None,
                        "y_val_index": y_val.index.copy() if y_val is not None else None,
                        "weights": (
                            np.asarray(sample_weight, dtype=np.float64).copy()
                            if sample_weight is not None
                            else None
                        ),
                        "params": dict(self.hyperparameters),
                    }
                )
                return super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)

        small_fit_log: List[Dict[str, Any]] = []

        class _SmallFoldXGBoostStub(_SignalBlendStubRegressor):
            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_SmallFoldXGBoostStub":
                small_fit_log.append(
                    {
                        "x_train_index": X_train.index.copy(),
                        "x_val_index": X_val.index.copy() if X_val is not None else None,
                        "y_val_index": y_val.index.copy() if y_val is not None else None,
                        "params": dict(self.hyperparameters),
                    }
                )
                return super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)

        non_es_fit_log: List[Dict[str, Any]] = []

        class _NonEarlyStopStub(_SignalBlendStubRegressor):
            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_NonEarlyStopStub":
                non_es_fit_log.append(
                    {
                        "x_train_index": X_train.index.copy(),
                        "x_val_index": X_val.index.copy() if X_val is not None else None,
                        "params": dict(self.hyperparameters),
                    }
                )
                return super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)

        search_space = {"noise_mix": {"type": "float", "low": 0.0, "high": 0.45}}

        # (A) 표준 부스팅 조기종료 경로 (3-Fold, h=5, n_trials=2)
        boosting_opt = WalkForwardOptimizer.from_config(
            model_class=_LeakAuditXGBoostStub,
            search_space=search_space,
            model_config=fast_model_config,
            splitter=splitter_h5,
            model_name="XGBoostLeakAudit",
            n_trials=2,
        )

        # (B) 소표본 폴드 폴백 경로: n=55, 2-Fold, h=3 -> Fold1(26행)·Fold2(39행) 모두 20+3+20=43 미만
        short_X = X_train.iloc[:55]
        short_y = y_train.iloc[:55]
        short_splitter = WalkForwardSplitter(
            n_splits=2,
            forecast_horizon=3,
            min_train_ratio=0.50,
        )
        short_expected_folds = list(short_splitter.split_walk_forward(X=short_X, y=short_y))
        small_opt = WalkForwardOptimizer.from_config(
            model_class=_SmallFoldXGBoostStub,
            search_space=search_space,
            model_config=fast_model_config,
            splitter=short_splitter,
            model_name="XGBoostSmallFold",
            n_trials=2,
        )

        # (C) 비조기종료 모델 경로 (일반 스텁, early_stopping_rounds 미지정)
        non_es_opt = WalkForwardOptimizer.from_config(
            model_class=_NonEarlyStopStub,
            search_space=search_space,
            model_config=fast_model_config,
            splitter=splitter_h5,
            model_name="NonBoostingStub",
            n_trials=2,
        )

        # 실행 (Act)
        boosting_res = boosting_opt.optimize(X_train=X_train, y_train=y_train)
        small_res = small_opt.optimize(X_train=short_X, y_train=short_y)
        non_es_res = non_es_opt.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): (A) Default CV 3회 + HPO 2*3회 + Detailed CV 3회 + Full Refit 1회 = 13회
        assert boosting_res.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert len(boosting_fit_log) == 3 + (2 * 3) + 3 + 1

        # A-1. Default Baseline CV 경로: X_val is None, X_tr_fold 100%, early_stopping_rounds 미주입
        for fold_idx, entry in enumerate(boosting_fit_log[:3]):
            X_tr_fold, _, _, _ = expected_folds[fold_idx]
            assert entry["x_val_index"] is None
            assert entry["y_val_index"] is None
            assert entry["x_train_index"].equals(X_tr_fold.index)
            assert "early_stopping_rounds" not in entry["params"]

        # A-2. HPO Trials + Detailed CV 모든 조기종료 Fold 호출에 대해 4대 무누수 불변식 검증
        inner_val_calls = boosting_fit_log[3:-1]
        assert len(inner_val_calls) == 9
        for call_idx, entry in enumerate(inner_val_calls):
            X_tr_fold, _, X_val_fold, _ = expected_folds[call_idx % 3]
            fit_tr_idx: pd.Index = entry["x_train_index"]
            fit_val_idx: Optional[pd.Index] = entry["x_val_index"]
            fit_y_val_idx: Optional[pd.Index] = entry["y_val_index"]

            assert fit_val_idx is not None and fit_y_val_idx is not None
            assert fit_val_idx.equals(fit_y_val_idx)
            assert entry["params"].get("early_stopping_rounds") == 20

            # 불변식 1: 외부 평가 폴드(X_val_fold)와 교집합 완전 공집합(누수 0건) 및 시간 선행 보장
            assert fit_val_idx.intersection(X_val_fold.index).empty
            assert fit_val_idx.max() < X_val_fold.index.min()

            # 불변식 2: X_train·X_val 모두 원래 X_tr_fold 부분집합이며 max(X_train) < min(X_val)
            assert bool(fit_tr_idx.isin(X_tr_fold.index).all())
            assert bool(fit_val_idx.isin(X_tr_fold.index).all())
            assert fit_tr_idx.max() < fit_val_idx.min()

            # 불변식 3: X_train 말단과 X_val 선두 사이에 정확히 forecast_horizon(5)개 퍼지 갭 격리 및 15%(최소 20행) 크기 검증
            last_tr_pos = int(X_train.index.get_loc(fit_tr_idx[-1]))
            first_val_pos = int(X_train.index.get_loc(fit_val_idx[0]))
            assert (first_val_pos - last_tr_pos - 1) == horizon
            assert len(fit_val_idx) == max(20, int(len(X_tr_fold) * 0.15))
            assert len(fit_tr_idx) + horizon + len(fit_val_idx) == len(X_tr_fold)
            assert fit_val_idx.equals(X_tr_fold.index[-len(fit_val_idx) :])

            # 잔여 학습 가중치 평균 1.0 재정규화 확인
            assert entry["weights"] is not None
            assert len(entry["weights"]) == len(fit_tr_idx)
            assert float(np.mean(entry["weights"])) == pytest.approx(1.0)

        # A-3. Full Refit 호출: 전체 X_train, X_val=None, early_stopping_rounds 제거
        refit_entry = boosting_fit_log[-1]
        assert refit_entry["x_val_index"] is None
        assert refit_entry["x_train_index"].equals(X_train.index)
        assert "early_stopping_rounds" not in refit_entry["params"]

        # (B) 불변식 4-1: 소표본 폴드에서는 부스팅 조기종료 모델도 X_val=None, X_tr_fold 100%, early_stopping_rounds 제거
        assert np.isfinite(small_res.best_score)
        assert len(small_fit_log) == 2 + (2 * 2) + 2 + 1
        for call_idx, entry in enumerate(small_fit_log[:-1]):
            X_tr_fold, _, _, _ = short_expected_folds[call_idx % 2]
            assert entry["x_val_index"] is None
            assert entry["y_val_index"] is None
            assert entry["x_train_index"].equals(X_tr_fold.index)
            assert "early_stopping_rounds" not in entry["params"]

        # (C) 불변식 4-2: 비조기종료 모델은 대표본 폴드에서도 X_val=None, X_tr_fold 100%, early_stopping_rounds 미주입
        assert non_es_res.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert len(non_es_fit_log) == 3 + (2 * 3) + 3 + 1
        for call_idx, entry in enumerate(non_es_fit_log[:-1]):
            X_tr_fold, _, _, _ = expected_folds[call_idx % 3]
            assert entry["x_val_index"] is None
            assert entry["x_train_index"].equals(X_tr_fold.index)
            assert "early_stopping_rounds" not in entry["params"]

    def test_best_iteration_refit_propagation_custom_catboost_iterations_and_dl_max_epochs(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): (1) 커스텀 명칭 CatBoost 클래스, (2) 탐색공간 iterations 키 스텁, (3) 경량 AbstractDLRegressor 스텁
        X_train, y_train = trending_dataset

        cb_init_log: List[Dict[str, Any]] = []

        class _CatBoostCustomAliasStub(_SignalBlendStubRegressor):
            """model_name='CustomCB'와 무관하게 클래스명 CatBoost* 판별 및 내부 추정기 best_iteration_(0 포함) 검증 스텁."""

            def __init__(
                self,
                model_name: str = "CustomCB",
                random_state: int = 42,
                iterations: int = 100,
                **hyperparameters: Any,
            ) -> None:
                cb_init_log.append({"iterations": iterations, **hyperparameters})
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    iterations=iterations,
                    **hyperparameters,
                )
                self.model: Optional[SimpleNamespace] = None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_CatBoostCustomAliasStub":
                super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)
                if X_val is not None:
                    # 3-Fold 확장 길이(72, 119, 160)별 비대칭 반복수 [0, 6, 14] -> +1 = [1, 7, 15] -> round(mean) = 8
                    if len(X_train) < 100:
                        best_iter = 0
                    elif len(X_train) < 140:
                        best_iter = 6
                    else:
                        best_iter = 14
                    self.model = SimpleNamespace(best_iteration_=best_iter)
                return self

        iter_init_log: List[Dict[str, Any]] = []

        class _IterationsSearchKeyStub(_SignalBlendStubRegressor):
            """클래스명·모델명에 CatBoost가 없어도 search_space iterations 키와 내부 추정기 best_iteration(밑줄 없음)을 검증하는 스텁."""

            def __init__(
                self,
                model_name: str = "CustomIterAlias",
                random_state: int = 42,
                iterations: int = 80,
                **hyperparameters: Any,
            ) -> None:
                iter_init_log.append({"iterations": iterations, **hyperparameters})
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    iterations=iterations,
                    **hyperparameters,
                )
                self.model: Optional[SimpleNamespace] = None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_IterationsSearchKeyStub":
                super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)
                if X_val is not None:
                    # 3-Fold [3, 9, 15] -> +1 = [4, 10, 16] -> round(mean) = 10
                    if len(X_train) < 100:
                        best_iter = 3
                    elif len(X_train) < 140:
                        best_iter = 9
                    else:
                        best_iter = 15
                    self.model = SimpleNamespace(best_iteration=best_iter)
                return self

        dl_val_fit_count = 0
        dl_init_log: List[Dict[str, Any]] = []

        class _LightweightDLRefitStub(AbstractDLRegressor):
            """PyTorch 텐서 연산 없이 AbstractDLRegressor 계약을 따르는 초고속 CPU 스텁."""

            def __init__(
                self,
                model_name: str = "CustomDLStub",
                random_state: int = 42,
                noise_mix: float = 0.65,
                **hyperparameters: Any,
            ) -> None:
                dl_init_log.append(dict(hyperparameters))
                super().__init__(
                    model_name=model_name,
                    random_state=random_state,
                    device="cpu",
                    noise_mix=noise_mix,
                    **hyperparameters,
                )

            def _build_network(self, input_dim: int) -> Any:
                return None

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_LightweightDLRefitStub":
                nonlocal dl_val_fit_count
                self._validate_train_data(X_train, y_train, X_val, y_val, sample_weight)
                self.feature_names = list(X_train.columns)
                if X_val is not None:
                    dl_val_fit_count += 1
                    # 3-Fold [4, 10, 16] -> +1 = [5, 11, 17] -> round(mean) = 11
                    if len(X_train) < 100:
                        self.best_iteration_ = 4
                    elif len(X_train) < 140:
                        self.best_iteration_ = 10
                    else:
                        self.best_iteration_ = 16
                self.is_fitted = True
                return self

            def predict(self, X_test: pd.DataFrame) -> pd.Series:
                self._validate_fitted_state("predict")
                aligned = self._align_predict_features(X_test)
                mix = float(self.hyperparameters.get("noise_mix", 0.65))
                preds = (
                    (1.0 - mix) * aligned["signal"].to_numpy(dtype=np.float64)
                    + mix * aligned["noise_feature"].to_numpy(dtype=np.float64)
                )
                return self._format_prediction_series(preds, aligned.index)

        cb_opt = WalkForwardOptimizer.from_config(
            model_class=_CatBoostCustomAliasStub,
            search_space={"noise_mix": {"type": "float", "low": 0.0, "high": 0.45}},
            model_config=fast_model_config,
            model_name="CustomCB",
            n_trials=2,
        )
        iter_opt = WalkForwardOptimizer.from_config(
            model_class=_IterationsSearchKeyStub,
            search_space={
                "noise_mix": {"type": "float", "low": 0.0, "high": 0.45},
                "iterations": {"type": "int", "low": 60, "high": 100, "step": 20},
                "early_stopping_rounds": {"type": "categorical", "choices": [10]},
            },
            model_config=fast_model_config,
            model_name="CustomIterAlias",
            n_trials=2,
        )
        dl_opt = WalkForwardOptimizer.from_config(
            model_class=_LightweightDLRefitStub,
            search_space={
                "noise_mix": {"type": "float", "low": 0.0, "high": 0.45},
                "learning_rate": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
            },
            model_config=fast_model_config,
            model_name="CustomDLStub",
            n_trials=2,
        )

        # 실행 (Act)
        cb_res = cb_opt.optimize(X_train=X_train, y_train=y_train)
        iter_res = iter_opt.optimize(X_train=X_train, y_train=y_train)
        dl_res = dl_opt.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): (1) CustomCB가 클래스명·내부 추정기 best_iteration_(0 포함) 기반으로 iterations=8 주입·조기종료 제거
        expected_cb_iters = int(np.round(np.mean([0 + 1, 6 + 1, 14 + 1])))
        assert cb_res.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert not hasattr(cb_res.best_model, "best_iteration_")
        assert any(kw.get("early_stopping_rounds") == 20 for kw in cb_init_log)
        assert cb_res.best_params["iterations"] == expected_cb_iters
        assert cb_res.best_model.hyperparameters["iterations"] == expected_cb_iters
        assert "n_estimators" not in cb_res.best_params
        assert "early_stopping_rounds" not in cb_res.best_params
        assert "early_stopping_rounds" not in cb_init_log[-1]

        # (2) 탐색공간 iterations 키 + 내부 추정기 best_iteration(밑줄 없음) 기반 Refit 전파 및 early_stopping_rounds 제거
        expected_iter_key_iters = int(np.round(np.mean([3 + 1, 9 + 1, 15 + 1])))
        assert iter_res.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert not hasattr(iter_res.best_model, "best_iteration_")
        assert iter_res.best_params["iterations"] == expected_iter_key_iters
        assert iter_res.best_model.hyperparameters["iterations"] == expected_iter_key_iters
        assert "n_estimators" not in iter_res.best_params
        assert "early_stopping_rounds" not in iter_res.best_params
        assert "early_stopping_rounds" not in iter_init_log[-1]

        # (3) AbstractDLRegressor 경량 스텁: search_space에 max_epochs·early_stopping_rounds 없이도
        # _is_dl_regressor_class 판별만으로 Inner Val 자동 활성 + 래퍼 best_iteration_ 기반 max_epochs=11 전파
        expected_dl_epochs = int(np.round(np.mean([4 + 1, 10 + 1, 16 + 1])))
        assert dl_res.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert "max_epochs" not in dl_opt.search_space
        assert dl_val_fit_count == (2 * 3) + 3  # HPO 2 trials * 3 folds + Detailed CV 3 folds
        assert all("max_epochs" not in kw for kw in dl_init_log[:-1])
        assert dl_res.best_params["max_epochs"] == expected_dl_epochs
        assert dl_res.best_model.hyperparameters["max_epochs"] == expected_dl_epochs
        assert dl_init_log[-1]["max_epochs"] == expected_dl_epochs
        assert "n_estimators" not in dl_res.best_params
        assert "iterations" not in dl_res.best_params

    def test_oof_first_pred_std_freeze_and_degenerate_oof_safe_fallback(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): (A) 비퇴화 OOF 우선 동결(추가 predict 0회), (B) 퇴화 OOF -> In-Sample 폴백(1회), (C) 전구간 상수 -> 1.0 가드
        X_train, y_train = trending_dataset
        full_len = len(X_train)

        class _PredictCountTrackingStub(_SignalBlendStubRegressor):
            """Full Refit 시 예측 스케일을 5배로 증폭해 OOF 우선 동결과 In-Sample 호출 횟수를 분리 검증하는 스텁."""

            def __init__(self, **kwargs: Any) -> None:
                super().__init__(**kwargs)
                self._fitted_len: int = 0
                self.predict_call_count: int = 0

            def fit(
                self,
                X_train: pd.DataFrame,
                y_train: pd.Series,
                X_val: Optional[pd.DataFrame] = None,
                y_val: Optional[pd.Series] = None,
                sample_weight: Optional[Any] = None,
                **kwargs: Any,
            ) -> "_PredictCountTrackingStub":
                self._fitted_len = len(X_train)
                return super().fit(X_train, y_train, X_val, y_val, sample_weight, **kwargs)

            def predict(self, X_test: pd.DataFrame) -> pd.Series:
                self.predict_call_count += 1
                if self._fitted_len == full_len:
                    self._validate_fitted_state("predict")
                    aligned = self._align_predict_features(X_test)
                    preds = 5.0 * aligned["signal"].to_numpy(dtype=np.float64)
                    return self._format_prediction_series(preds, aligned.index)
                return super().predict(X_test)

        class _DegenerateOofRecoverInSampleStub(_PredictCountTrackingStub):
            """CV Fold(OOF)에서는 상수 0.0으로 퇴화하고 Full Refit(X_train)에서는 비퇴화 신호를 출력하는 스텁."""

            def predict(self, X_test: pd.DataFrame) -> pd.Series:
                self.predict_call_count += 1
                self._validate_fitted_state("predict")
                aligned = self._align_predict_features(X_test)
                if self._fitted_len == full_len:
                    preds = aligned["signal"].to_numpy(dtype=np.float64)
                else:
                    preds = np.zeros(len(aligned), dtype=np.float64)
                return self._format_prediction_series(preds, aligned.index)

        class _AlwaysZeroConstantStub(_PredictCountTrackingStub):
            """CV Fold와 Full Refit 모두 상수 0.0으로 퇴화해 1.0 양수 가드 폴백을 유도하는 스텁."""

            def predict(self, X_test: pd.DataFrame) -> pd.Series:
                self.predict_call_count += 1
                self._validate_fitted_state("predict")
                return self._format_prediction_series(
                    np.zeros(len(X_test), dtype=np.float64),
                    X_test.index,
                )

        # 실행 (Act)
        normal_res = WalkForwardOptimizer.from_config(
            model_class=_PredictCountTrackingStub,
            search_space={"noise_mix": {"type": "float", "low": 0.0, "high": 0.45}},
            model_config=fast_model_config,
            n_trials=2,
        ).optimize(X_train=X_train, y_train=y_train)

        fallback_res = WalkForwardOptimizer.from_config(
            model_class=_DegenerateOofRecoverInSampleStub,
            search_space={},
            model_config=fast_model_config,
            n_trials=1,
        ).optimize(X_train=X_train, y_train=y_train)

        guard_res = WalkForwardOptimizer.from_config(
            model_class=_AlwaysZeroConstantStub,
            search_space={},
            model_config=fast_model_config,
            n_trials=1,
        ).optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): (A) 정상 OOF 표준편차(ddof=1) 동결 및 Full Refit 직후 불필요 predict(X_train) 0회
        assert isinstance(normal_res.best_model, _PredictCountTrackingStub)
        assert normal_res.oof_predictions is not None
        expected_oof_std = float(
            np.std(normal_res.oof_predictions.to_numpy(dtype=np.float64), ddof=1)
        )
        in_sample_5x_std = float(
            np.std(5.0 * X_train["signal"].to_numpy(dtype=np.float64), ddof=1)
        )
        assert normal_res.best_model.predict_call_count == 0
        assert normal_res.best_model.pred_std_ == pytest.approx(expected_oof_std, rel=1e-12)
        assert not math.isclose(normal_res.best_model.pred_std_, in_sample_5x_std, rel_tol=0.1)

        # (B) 상수 OOF(std=0) 퇴화 시 Full Refit predict(X_train) 1회 폴백으로 유한 양수 pred_std_ 복원
        assert isinstance(fallback_res.best_model, _DegenerateOofRecoverInSampleStub)
        assert fallback_res.oof_predictions is not None
        assert float(
            np.std(fallback_res.oof_predictions.to_numpy(dtype=np.float64), ddof=1)
        ) == pytest.approx(0.0)
        expected_in_sample_std = float(
            np.std(X_train["signal"].to_numpy(dtype=np.float64), ddof=1)
        )
        assert fallback_res.best_model.predict_call_count == 1
        assert np.isfinite(fallback_res.best_model.pred_std_)
        assert fallback_res.best_model.pred_std_ > 0.0
        assert fallback_res.best_model.pred_std_ == pytest.approx(
            expected_in_sample_std, rel=1e-12
        )

        # (C) OOF·In-Sample 모두 상수(std=0)일 때 1.0 양수 가드 폴백
        assert isinstance(guard_res.best_model, _AlwaysZeroConstantStub)
        assert guard_res.best_model.predict_call_count == 1
        assert guard_res.best_model.pred_std_ == pytest.approx(1.0)

    def test_raw_cv_score_cv_target_std_separation_and_holding_period_floor_sync(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 강한 NRMSE+RIR 페널티 조건과 forecast_horizon=0/7 경계 분할기 구성
        X_train, y_train = trending_dataset
        search_space = {"noise_mix": {"type": "float", "low": 0.10, "high": 0.45}}

        penalized_opt = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            n_trials=3,
            robustness_penalty_lambda=0.0,
            rir_threshold=0.50,
            rir_weight=0.50,
            mdd_weight=0.0,
            tstat_weight=0.0,
            nrmse_threshold=0.20,
            nrmse_weight=0.80,
            max_total_penalty=2.0,
        )

        # OOF 구간만 상수로 퇴화한 타깃 -> cv_target_std가 전체 target_std로 안전 폴백함을 확인
        y_const_oof = y_train.copy()
        y_const_oof.iloc[96:] = 0.05
        const_oof_opt = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space={},
            model_config=fast_model_config,
            n_trials=1,
        )

        splitter_h0 = WalkForwardSplitter(
            n_splits=3,
            forecast_horizon=0,
            min_train_ratio=0.40,
        )
        splitter_h7 = WalkForwardSplitter(
            n_splits=3,
            forecast_horizon=7,
            min_train_ratio=0.40,
        )
        wfo_h0 = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            splitter=splitter_h0,
            n_trials=2,
        )
        wfo_h7 = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            splitter=splitter_h7,
            n_trials=2,
        )
        mo_h0 = ModelOptimizer.from_config(
            model_config=fast_model_config,
            splitter=splitter_h0,
            search_spaces={"Stub": search_space},
            n_trials=2,
        )
        mo_h7 = ModelOptimizer.from_config(
            model_config=fast_model_config,
            splitter=splitter_h7,
            search_spaces={"Stub": search_space},
            n_trials=2,
        )

        # 실행 (Act)
        penalized_res = penalized_opt.optimize(X_train=X_train, y_train=y_train)
        const_oof_res = const_oof_opt.optimize(X_train=X_train, y_train=y_const_oof)
        wfo_h0_res = wfo_h0.optimize(X_train=X_train, y_train=y_train)
        mo_h0_res = mo_h0.optimize_all(
            X_train=X_train,
            y_train=y_train,
            model_registry={"Stub": _SignalBlendStubRegressor},
        )

        # 검증 (Assert): (1) 무페널티 raw_cv_score > penalized best_score 분리 및 cv_target_std 정합성
        assert penalized_res.selection_source == SELECTION_SOURCE_BEST_TRIAL
        assert penalized_res.raw_cv_score is not None
        assert penalized_res.raw_cv_score > penalized_res.best_score
        expected_raw_cv = float(
            np.mean(
                [
                    float(penalized_res.fold_stability_df.loc["Composite Score", f"Fold {i}"])
                    for i in (1, 2, 3)
                ]
            )
        )
        assert penalized_res.raw_cv_score == pytest.approx(expected_raw_cv, rel=1e-12)
        assert penalized_res.y_oof is not None
        expected_cv_target_std = float(
            np.std(penalized_res.y_oof.to_numpy(dtype=np.float64), ddof=1)
        )
        assert penalized_res.cv_target_std == pytest.approx(expected_cv_target_std, rel=1e-12)

        # 상수 y_oof 퇴화 시 전체 target_std로 안전 폴백
        expected_fallback_std = float(np.std(y_const_oof.to_numpy(dtype=np.float64), ddof=1))
        assert const_oof_res.cv_target_std == pytest.approx(expected_fallback_std, rel=1e-12)

        # (2) WalkForwardOptimizer & ModelOptimizer evaluator.holding_period == max(1, forecast_horizon) 동기화 및 h=0 무예외 실행
        assert wfo_h0.evaluator.holding_period == 1
        assert mo_h0.evaluator.holding_period == 1
        assert wfo_h7.evaluator.holding_period == 7
        assert mo_h7.evaluator.holding_period == 7
        assert np.isfinite(wfo_h0_res.best_score)
        assert wfo_h0_res.raw_cv_score is not None and np.isfinite(wfo_h0_res.raw_cv_score)
        assert "Stub" in mo_h0_res.results
        assert np.isfinite(mo_h0_res.results["Stub"].best_score)

    def test_fold_aggregated_factor_p_val_matches_student_t_effective_df_oracle(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): (A) h=8 -> val_len=48, df=max(2, 48//8 - 1)=5, (B) h=20 -> df=max(2, 48//20 - 1)=2 하한 클램핑
        X_train, y_train = trending_dataset
        search_space = {"noise_mix": {"type": "float", "low": 0.0, "high": 0.35}}

        splitter_h8 = WalkForwardSplitter(
            n_splits=3,
            forecast_horizon=8,
            min_train_ratio=0.40,
        )
        splitter_h20 = WalkForwardSplitter(
            n_splits=3,
            forecast_horizon=20,
            min_train_ratio=0.40,
        )
        opt_h8 = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            splitter=splitter_h8,
            n_trials=2,
        )
        opt_h20 = WalkForwardOptimizer.from_config(
            model_class=_SignalBlendStubRegressor,
            search_space=search_space,
            model_config=fast_model_config,
            splitter=splitter_h20,
            n_trials=2,
        )

        # 실행 (Act)
        res_h8 = opt_h8.optimize(X_train=X_train, y_train=y_train)
        res_h20 = opt_h20.optimize(X_train=X_train, y_train=y_train)

        # 검증 (Assert): (A) df=5 구간 손계산 Student-t 오라클 정합 및 정규분포 대비 보수적 상향
        avg_val_len_h8 = int(
            round(
                float(
                    np.mean(
                        [len(yv) for _, _, _, yv in splitter_h8.split_walk_forward(X_train, y_train)]
                    )
                )
            )
        )
        df_h8 = max(2, (avg_val_len_h8 // 8) - 1)
        assert avg_val_len_h8 == 48 and df_h8 == 5

        tuned_t_h8 = float(res_h8.tuned_metrics[EvaluationMetric.FACTOR_T_STAT])
        default_t_h8 = float(res_h8.default_metrics[EvaluationMetric.FACTOR_T_STAT])
        assert abs(tuned_t_h8) > 0.5
        expected_tuned_p_h8 = float(2.0 * stats.t.sf(abs(tuned_t_h8), df=df_h8))
        expected_default_p_h8 = float(2.0 * stats.t.sf(abs(default_t_h8), df=df_h8))
        normal_tuned_p_h8 = float(2.0 * stats.norm.sf(abs(tuned_t_h8)))

        assert res_h8.tuned_metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(
            expected_tuned_p_h8, rel=1e-12
        )
        assert res_h8.default_metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(
            expected_default_p_h8, rel=1e-12
        )
        assert res_h8.tuned_metrics[EvaluationMetric.FACTOR_P_VAL] > normal_tuned_p_h8

        # (B) df=2 하한 클램핑 구간 손계산 Student-t 오라클 정합 및 정규분포 대비 보수적 상향
        avg_val_len_h20 = int(
            round(
                float(
                    np.mean(
                        [len(yv) for _, _, _, yv in splitter_h20.split_walk_forward(X_train, y_train)]
                    )
                )
            )
        )
        df_h20 = max(2, (avg_val_len_h20 // 20) - 1)
        assert avg_val_len_h20 == 48 and df_h20 == 2

        tuned_t_h20 = float(res_h20.tuned_metrics[EvaluationMetric.FACTOR_T_STAT])
        assert abs(tuned_t_h20) > 0.1
        expected_tuned_p_h20 = float(2.0 * stats.t.sf(abs(tuned_t_h20), df=df_h20))
        normal_tuned_p_h20 = float(2.0 * stats.norm.sf(abs(tuned_t_h20)))

        assert res_h20.tuned_metrics[EvaluationMetric.FACTOR_P_VAL] == pytest.approx(
            expected_tuned_p_h20, rel=1e-12
        )
        assert res_h20.tuned_metrics[EvaluationMetric.FACTOR_P_VAL] > normal_tuned_p_h20


# ==============================================================================
# 2. ModelOptimizer Tests
# ==============================================================================
class TestModelOptimizer:
    """ModelOptimizer SSOT 전파, 기본 생성, 다중 모델 배치 실행 및 Fail-Fast 입력 검증."""

    def test_from_config_propagates_ssot_and_optimize_all_returns_batch_result(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # 준비 (Arrange): CPU(ElasticNet) + GPU 라벨 스텁(GpuStub) 2종 서브셋 레지스트리 구성
        X_train, y_train = trending_dataset
        X_features = X_train[["signal", "aux_feature", "noise_feature"]]
        custom_spaces = {
            "ElasticNet": {
                "alpha": {"type": "float", "low": 1e-4, "high": 0.05, "log": True},
                "l1_ratio": {"type": "float", "low": 0.1, "high": 0.9, "step": 0.2},
            },
            "GpuStub": {
                "noise_mix": {"type": "float", "low": 0.0, "high": 0.4},
            },
        }
        registry = {
            "ElasticNet": ElasticNetRegressor,
            "GpuStub": _GpuDeviceStubRegressor,
        }
        batch_optimizer = ModelOptimizer.from_config(
            model_config=fast_model_config,
            search_spaces=custom_spaces,
            n_trials=2,
            patience=1,
        )

        # 실행 (Act)
        batch_result: BatchOptimizationResult = batch_optimizer.optimize_all(
            X_train=X_features,
            y_train=y_train,
            model_registry=registry,
        )
        captured_stdout = capsys.readouterr().out

        # 검증 (Assert): ModelConfig 상속 속성, [CPU]/[GPU] 디바이스 로깅 및 BatchOptimizationResult 계약 확인
        assert batch_optimizer.splitter.n_splits == 3
        assert batch_optimizer.splitter.forecast_horizon == 2
        assert batch_optimizer.weights.layer_1_ml == pytest.approx(0.30)
        assert batch_optimizer.random_state == 42
        assert batch_optimizer.n_trials == 2
        assert batch_optimizer.patience == 1

        assert "[CPU]" in captured_stdout
        assert "[GPU]" in captured_stdout

        assert set(batch_result.best_models.keys()) == {"ElasticNet", "GpuStub"}
        assert set(batch_result.results.keys()) == {"ElasticNet", "GpuStub"}
        assert batch_result.total_elapsed_seconds >= 0.0
        assert isinstance(batch_result.boundary_audit_summary, pd.DataFrame)
        leaderboard = batch_result.leaderboard
        assert len(leaderboard) == 2
        assert leaderboard.index.name == "Rank"
        assert list(leaderboard.index) == [1, 2]
        assert "_raw_score" not in leaderboard.columns
        assert {
            "Algorithm",
            "Trials",
            "Selection",
            "Composite Score",
            "Best Parameters",
        }.issubset(set(leaderboard.columns))

        # 리더보드 셀 포맷 및 random_state 노출 차단 검증
        assert all("random_state" not in str(v) for v in leaderboard["Best Parameters"])
        assert all(str(v).endswith("/2") for v in leaderboard["Trials"])
        assert all("(" in str(v) and ")" in str(v) for v in leaderboard["Composite Score"])
        assert all("%p)" in str(v) for v in leaderboard["MDA"])
        assert all("%p)" in str(v) for v in leaderboard["MDD"])
        assert all("(from " in str(v) for v in leaderboard["Factor p-val"])

        # 하위 WalkForwardOptimizer로의 ModelConfig(pbo.n_subblocks=4) SSOT 전파 및 리더보드 내림차순 정렬 검증
        for single_res in batch_result.results.values():
            assert single_res.pbo_report is not None
            assert single_res.pbo_report["n_subblocks"] == 4
            assert single_res.pbo_report["max_pbo"] == pytest.approx(0.50)

        rank_1_algo = str(leaderboard.loc[1, "Algorithm"])
        rank_2_algo = str(leaderboard.loc[2, "Algorithm"])
        assert (
            batch_result.results[rank_1_algo].best_score
            >= batch_result.results[rank_2_algo].best_score
        )

    def test_from_config_inherits_non_default_ssot_attributes_and_honors_overrides(
        self,
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 기본 상수와 다른 비기본값 ModelConfig(weights, n_trials, patience, random_state, n_jobs) 구성
        non_default_cfg = fast_model_config.model_copy(
            update={
                "evaluation": fast_model_config.evaluation.model_copy(
                    update={
                        "weights": EvaluationWeightsConfig(
                            layer_1_ml=0.45,
                            layer_2_factor=0.55,
                        )
                    }
                ),
                "optimization": fast_model_config.optimization.model_copy(
                    update={
                        "cv": CrossValidationConfig(
                            n_splits=4,
                            forecast_horizon=5,
                            min_train_ratio=0.55,
                        ),
                        "hpo": SingleHpoConfig(
                            n_trials=7,
                            patience=5,
                            random_state=99,
                            n_jobs=2,
                        ),
                    }
                ),
            }
        )

        # 실행 (Act): 명시 인자 없는 순수 상속 인스턴스와 명시 오버라이드 인스턴스를 동시 생성
        inherited_opt = ModelOptimizer.from_config(model_config=non_default_cfg)
        overridden_opt = ModelOptimizer.from_config(
            model_config=non_default_cfg,
            weights=Weights(layer_1_ml=0.20, layer_2_factor=0.80),
            n_trials=11,
            patience=None,
            random_state=7,
            n_jobs=3,
        )

        # 검증 (Assert): 비기본값 5개 속성·evaluator.weights 상속 및 명시 오버라이드 우선순위 확인
        assert inherited_opt.splitter.n_splits == 4
        assert inherited_opt.splitter.forecast_horizon == 5
        assert inherited_opt.weights.layer_1_ml == pytest.approx(0.45)
        assert inherited_opt.weights.layer_2_factor == pytest.approx(0.55)
        assert inherited_opt.evaluator.weights.layer_1_ml == pytest.approx(0.45)
        assert inherited_opt.evaluator.weights.layer_2_factor == pytest.approx(0.55)
        assert inherited_opt.n_trials == 7
        assert inherited_opt.patience == 5
        assert inherited_opt.random_state == 99
        assert inherited_opt.n_jobs == 2

        assert overridden_opt.weights.layer_1_ml == pytest.approx(0.20)
        assert overridden_opt.weights.layer_2_factor == pytest.approx(0.80)
        assert overridden_opt.evaluator.weights.layer_1_ml == pytest.approx(0.20)
        assert overridden_opt.evaluator.weights.layer_2_factor == pytest.approx(0.80)
        assert overridden_opt.n_trials == 11
        assert overridden_opt.patience is None
        assert overridden_opt.random_state == 7
        assert overridden_opt.n_jobs == 3

    def test_default_and_explicit_init_without_model_config(
        self,
        fast_splitter: WalkForwardSplitter,
    ) -> None:
        # 준비 (Arrange)
        custom_weights = Weights(layer_1_ml=0.4, layer_2_factor=0.6)

        # 실행 (Act)
        default_opt = ModelOptimizer()
        explicit_opt = ModelOptimizer(
            splitter=fast_splitter,
            weights=custom_weights,
            n_trials=5,
            patience=None,
            random_state=99,
        )

        # 검증 (Assert)
        assert default_opt.model_config is None
        assert default_opt.splitter.n_splits == 5
        assert default_opt.n_trials == 50
        assert explicit_opt.splitter is fast_splitter
        assert explicit_opt.weights.layer_1_ml == pytest.approx(0.4)
        assert explicit_opt.patience is None
        assert explicit_opt.random_state == 99

    def test_fail_fast_invalid_model_config_empty_inputs_and_missing_search_space(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange)
        X_train, y_train = trending_dataset
        optimizer = ModelOptimizer.from_config(
            model_config=fast_model_config,
            search_spaces={
                "FastStub": {"noise_mix": {"type": "float", "low": 0.0, "high": 0.4}}
            },
        )

        # 실행 (Act) & 검증 (Assert)
        with pytest.raises(TypeError, match="ModelConfig"):
            ModelOptimizer(model_config={"not": "config"})  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="ModelConfig"):
            ModelOptimizer.from_config(model_config=123)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="비어 있습니다"):
            optimizer.optimize_all(
                X_train=pd.DataFrame(),
                y_train=y_train,
                model_registry={"FastStub": _SignalBlendStubRegressor},
            )

        with pytest.raises(KeyError, match="Search Space"):
            optimizer.optimize_all(
                X_train=X_train,
                y_train=y_train,
                model_registry={"UnregisteredModel": _SignalBlendStubRegressor},
            )

    def test_optimize_all_five_selection_sources_auto_retry_log_and_best_params_formatting(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # 준비 (Arrange): 5종 Selection 출처·(Auto-Retry)/(Early Stopped)/(Full Run) 콘솔 로그·Best Parameters 포맷 검증
        X_train, y_train = trending_dataset
        five_source_config = fast_model_config.model_copy(
            update={
                "validation": fast_model_config.validation.model_copy(
                    update={
                        "post_hpo": PostHpoSelectionConfig(
                            top_k_candidates=12,
                            fallback_to_default=True,
                            enable_pbo_auto_retry=True,
                            retry_n_trials_ratio=0.5,
                        ),
                    }
                ),
                "optimization": fast_model_config.optimization.model_copy(
                    update={
                        "soft_penalty": SoftPenaltyConfig(
                            robustness_penalty_lambda=0.0,
                            rir_weight=0.5,
                            mdd_weight=0.0,
                            tstat_weight=0.0,
                            nrmse_weight=0.50,
                            max_total_penalty=0.65,
                        ),
                    }
                ),
            }
        )
        custom_spaces: Dict[str, Dict[str, Dict[str, Any]]] = {
            "BestModel": {
                "noise_mix": {"type": "float", "low": 0.20, "high": 0.55},
                "extra_int": {"type": "int", "low": 2, "high": 2},
                "lr_tiny": {"type": "float", "low": 5e-4, "high": 5e-4},
            },
            "FallbackTrialModel": {
                "quality": {"type": "float", "low": 0.25, "high": 0.95},
            },
            "AutoRetryModel": {
                "dropout_rate": {"type": "float", "low": 0.0, "high": 0.40},
                "max_depth": {"type": "categorical", "choices": [2, 4]},
            },
            "RegBaselineModel": {
                "target_block": {"type": "categorical", "choices": [0, 1, 2, 3]},
            },
            "DefaultBaselineModel": {
                "noise_mix": {"type": "float", "low": 0.05, "high": 0.30},
            },
        }
        registry: Dict[str, Any] = {
            "BestModel": _SignalBlendStubRegressor,
            "FallbackTrialModel": _BootstrapRejectionStubRegressor,
            "AutoRetryModel": _AutoRetryRescuedStubRegressor,
            "RegBaselineModel": _BlockOverfitStubRegressor,
            "DefaultBaselineModel": _AllPrunedTunedStubRegressor,
        }

        # 실행 (Act)
        batch_result = ModelOptimizer.from_config(
            model_config=five_source_config,
            search_spaces=custom_spaces,
            n_trials=12,
            patience=0,
        ).optimize_all(
            X_train=X_train,
            y_train=y_train,
            model_registry=registry,
        )
        captured_stdout = capsys.readouterr().out

        # 검증 (Assert): 5종 Selection 전수 출현, 콘솔 상태 태그 및 Best Parameters 극소 실수/정수 포맷 확인
        leaderboard = batch_result.leaderboard
        assert set(leaderboard["Selection"]) == {
            SELECTION_SOURCE_BEST_TRIAL,
            SELECTION_SOURCE_FALLBACK_TRIAL,
            SELECTION_SOURCE_AUTO_RETRY_TRIAL,
            SELECTION_SOURCE_REGULARIZED_BASELINE,
            SELECTION_SOURCE_DEFAULT_BASELINE,
        }
        assert "(Auto-Retry)" in captured_stdout
        assert "(Early Stopped)" in captured_stdout
        assert "(Full Run)" in captured_stdout

        best_row = leaderboard.loc[leaderboard["Algorithm"] == "BestModel"].iloc[0]
        best_params_str = str(best_row["Best Parameters"])
        assert "lr_tiny=5.00e-04" in best_params_str
        assert "extra_int=2" in best_params_str
        assert "noise_mix=0." in best_params_str
        assert "random_state" not in best_params_str

    def test_optimize_all_propagates_new_model_config_pbo_nrmse_and_auto_retry_fields(
        self,
        trending_dataset: tuple[pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 신규 model_config 필드(pbo.n_subblocks=6, nrmse_weight/threshold, enable_pbo_auto_retry=False) 구성
        X_train, y_train = trending_dataset
        nrmse_and_pbo_cfg = fast_model_config.model_copy(
            update={
                "validation": fast_model_config.validation.model_copy(
                    update={
                        "pbo": PboConfig(max_pbo=0.50, warning_pbo=0.30, n_subblocks=6),
                    }
                ),
                "optimization": fast_model_config.optimization.model_copy(
                    update={
                        "soft_penalty": SoftPenaltyConfig(
                            robustness_penalty_lambda=0.0,
                            rir_weight=0.0,
                            mdd_weight=0.0,
                            tstat_weight=0.0,
                            nrmse_threshold=0.20,
                            nrmse_weight=0.80,
                            max_total_penalty=5.0,
                        )
                    }
                ),
            }
        )
        zero_nrmse_cfg = nrmse_and_pbo_cfg.model_copy(
            update={
                "optimization": nrmse_and_pbo_cfg.optimization.model_copy(
                    update={
                        "soft_penalty": nrmse_and_pbo_cfg.optimization.soft_penalty.model_copy(
                            update={"nrmse_weight": 0.0}
                        )
                    }
                )
            }
        )
        no_retry_cfg = fast_model_config.model_copy(
            update={
                "validation": fast_model_config.validation.model_copy(
                    update={
                        "post_hpo": PostHpoSelectionConfig(
                            top_k_candidates=12,
                            fallback_to_default=True,
                            enable_pbo_auto_retry=False,
                            retry_n_trials_ratio=0.5,
                        ),
                    }
                ),
                "optimization": fast_model_config.optimization.model_copy(
                    update={
                        "soft_penalty": SoftPenaltyConfig(
                            robustness_penalty_lambda=0.0,
                            rir_weight=0.5,
                            mdd_weight=0.0,
                            tstat_weight=0.0,
                            nrmse_weight=0.50,
                            max_total_penalty=0.65,
                        ),
                    }
                ),
            }
        )
        signal_space = {
            "SignalCheck": {"noise_mix": {"type": "float", "low": 0.20, "high": 0.55}},
        }
        auto_retry_space = {
            "AutoRetryModel": {
                "dropout_rate": {"type": "float", "low": 0.0, "high": 0.40},
                "max_depth": {"type": "categorical", "choices": [2, 4]},
            },
        }

        # 실행 (Act)
        prop_res = ModelOptimizer.from_config(
            model_config=nrmse_and_pbo_cfg,
            search_spaces=signal_space,
            n_trials=3,
            patience=0,
        ).optimize_all(
            X_train=X_train,
            y_train=y_train,
            model_registry={"SignalCheck": _SignalBlendStubRegressor},
        )
        baseline_nrmse_res = ModelOptimizer.from_config(
            model_config=zero_nrmse_cfg,
            search_spaces=signal_space,
            n_trials=2,
            patience=0,
        ).optimize_all(
            X_train=X_train,
            y_train=y_train,
            model_registry={"SignalCheck": _SignalBlendStubRegressor},
        )
        no_retry_res = ModelOptimizer.from_config(
            model_config=no_retry_cfg,
            search_spaces=auto_retry_space,
            n_trials=12,
            patience=0,
        ).optimize_all(
            X_train=X_train,
            y_train=y_train,
            model_registry={"AutoRetryModel": _AutoRetryRescuedStubRegressor},
        )

        # 검증 (Assert): pbo.n_subblocks=6, NRMSE 페널티 반영 및 enable_pbo_auto_retry=False 직행 폴백 확인
        assert prop_res.results["SignalCheck"].pbo_report is not None
        assert prop_res.results["SignalCheck"].pbo_report["n_subblocks"] == 6
        assert (
            prop_res.results["SignalCheck"].default_score
            < baseline_nrmse_res.results["SignalCheck"].default_score
        )
        no_retry_single = no_retry_res.results["AutoRetryModel"]
        assert (
            no_retry_single.pbo_report is not None
            and no_retry_single.pbo_report["is_overfit"] is True
        )
        assert no_retry_single.pbo is None
        assert no_retry_single.study.study_name == "AutoRetryModel_HPO"
        assert no_retry_single.selection_source == SELECTION_SOURCE_REGULARIZED_BASELINE


# ==============================================================================
# 3. optimize_ensemble Tests
# ==============================================================================
class TestOptimizeEnsemble:
    """optimize_ensemble 설정 상속·오버라이드, 12-키 패키지 계약, 조기종료 및 Fail-Fast 검증."""

    def test_model_config_inheritance_and_explicit_override_precedence(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange)
        base_models, oof_df, y_oof = ensemble_oof_dataset
        custom_config = fast_model_config.model_copy(
            update={
                "optimization": fast_model_config.optimization.model_copy(
                    update={
                        "ensemble": EnsembleSearchConfig(
                            max_iterations=5,
                            early_stopping_patience=3,
                            local_search_ratio=0.65,
                            dirichlet_concentration=10.0,
                            random_state=7,
                        )
                    }
                )
            }
        )

        # 실행 (Act)
        inherited_pkg = optimize_ensemble(
            base_models=base_models,
            oof_predictions=oof_df,
            y_oof=y_oof,
            model_config=custom_config,
        )
        overridden_pkg = optimize_ensemble(
            base_models=base_models,
            oof_predictions=oof_df,
            y_oof=y_oof,
            max_iterations=3,
            early_stopping_patience=2,
            random_state=99,
            model_config=custom_config,
        )

        # 검증 (Assert)
        assert inherited_pkg["metadata"]["max_iterations"] == 5
        assert inherited_pkg["metadata"]["early_stopping_patience"] == 3
        assert inherited_pkg["metadata"]["forecast_horizon"] == 2
        assert inherited_pkg["metadata"]["random_state"] == 7

        assert overridden_pkg["metadata"]["max_iterations"] == 3
        assert overridden_pkg["metadata"]["early_stopping_patience"] == 2
        assert overridden_pkg["metadata"]["random_state"] == 99

    def test_optimize_ensemble_returns_12_key_package_improves_and_is_reproducible(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): block_size=4, n_bootstraps=12 설정으로 고속 실행 및 개선·국소탐색·PBO 검증
        base_models, oof_df, y_oof = ensemble_oof_dataset
        compact_cfg = fast_model_config.model_copy(
            update={
                "validation": fast_model_config.validation.model_copy(
                    update={
                        "bootstrap": BootstrapOverfitConfig(
                            block_size=4,
                            n_bootstraps=12,
                            post_hpo_n_bootstraps=12,
                            method="mbb",
                            ci_alpha=0.10,
                            min_oob_ci_lower=0.0,
                            max_oob_loss_ratio=0.45,
                        )
                    }
                )
            }
        )

        # 실행 (Act): early_stopping_patience=2로 유효 개선 후 조기 종료 경로까지 검증
        pkg_1 = optimize_ensemble(
            base_models=base_models,
            oof_predictions=oof_df,
            y_oof=y_oof,
            forecast_horizon=2,
            max_iterations=12,
            early_stopping_patience=2,
            model_config=compact_cfg,
        )
        pkg_2 = optimize_ensemble(
            base_models=base_models,
            oof_predictions=oof_df,
            y_oof=y_oof,
            forecast_horizon=2,
            max_iterations=12,
            early_stopping_patience=2,
            model_config=compact_cfg,
        )

        # 검증 (Assert): 12-키 계약, 확률 단체 불변식, 유효 개선·조기 종료, PBO 리포트, 결정성
        expected_keys = {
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
        assert set(pkg_1.keys()) == expected_keys
        assert sum(pkg_1["optimal_weights"].values()) == pytest.approx(1.0)
        assert all(w >= 0.0 for w in pkg_1["optimal_weights"].values())
        assert sum(pkg_1["initial_weights"].values()) == pytest.approx(1.0)
        for weight in pkg_1["initial_weights"].values():
            assert weight == pytest.approx(1.0 / 3.0)
        assert sum(pkg_1["pre_pruning_weights"].values()) == pytest.approx(1.0)
        assert set(pkg_1["active_models"]) | set(pkg_1["dropped_models"]) == set(
            base_models.keys()
        )
        assert set(pkg_1["active_models"]).isdisjoint(set(pkg_1["dropped_models"]))
        assert len(pkg_1["trial_history"]) == pkg_1["metadata"]["executed_iterations"]
        assert pkg_1["metadata"]["has_valid_improvement"] is True
        assert pkg_1["best_composite_score"] > pkg_1["baseline_composite_score"]
        assert pkg_1["metadata"]["termination_reason"] == "early_stopping_patience_reached"
        assert pkg_1["metadata"]["executed_iterations"] < 12
        assert any(
            entry["bootstrap_evaluated"] for entry in pkg_1["trial_history"]
        )
        assert pkg_1["pbo_report"] is not None
        assert 0.0 <= pkg_1["pbo_report"]["pbo"] <= 1.0
        assert pkg_1["metadata"]["pbo"] == pytest.approx(pkg_1["pbo_report"]["pbo"])
        assert pkg_1["base_models"] is not base_models

        # 동일 시드 재실행 결정성 확인
        assert pkg_1["optimal_weights"] == pkg_2["optimal_weights"]
        assert pkg_1["best_composite_score"] == pytest.approx(
            pkg_2["best_composite_score"]
        )
        assert pkg_1["metadata"]["pbo"] == pytest.approx(pkg_2["metadata"]["pbo"])

    def test_optimize_ensemble_dual_overfit_rejection_retains_uniform_baseline(
        self,
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 기준선보다 높은 점수의 후보가 발생하되 OOF DSR에서 기각되어 Bootstrap 진입 자체가 차단되도록 구성
        rng = np.random.default_rng(303)
        n_rows = 200
        dates = pd.bdate_range("2023-01-02", periods=n_rows)
        t = np.arange(n_rows, dtype=np.float64)
        latent = 0.020 * np.sin(2.0 * np.pi * t / 10.0)
        y_oof = pd.Series(latent + rng.normal(0.0, 0.005, size=n_rows), index=dates)
        noisy_oof = pd.DataFrame(
            {
                "NoiseA": -0.3 * latent + rng.normal(0.0, 0.04, size=n_rows),
                "NoiseB": 0.05 * latent + rng.normal(0.0, 0.04, size=n_rows),
                "NoiseC": -0.5 * latent + rng.normal(0.0, 0.04, size=n_rows),
            },
            index=dates,
        )
        base_models = {"NoiseA": object(), "NoiseB": object(), "NoiseC": object()}

        # 실행 (Act)
        pkg = optimize_ensemble(
            base_models=base_models,
            oof_predictions=noisy_oof,
            y_oof=y_oof,
            forecast_horizon=2,
            max_iterations=6,
            min_weight_threshold=0.0,
            score_drop_tolerance=0.0,
            model_config=fast_model_config,
        )

        # 검증 (Assert): 기준선 초과 후보가 DSR 단독 기각되어 Bootstrap 미호출 및 1/M 균등 기준선 보존
        assert pkg["metadata"]["has_valid_improvement"] is False
        assert pkg["metadata"]["best_iteration"] == 0
        assert pkg["metadata"]["termination_reason"] == "max_iterations_reached"
        assert all(not entry["accepted"] for entry in pkg["trial_history"])
        assert all(not entry["bootstrap_evaluated"] for entry in pkg["trial_history"])
        assert any(
            entry["composite_score"] > pkg["baseline_composite_score"]
            and entry["dsr_is_overfit"]
            for entry in pkg["trial_history"]
        )
        for model_name in base_models:
            assert pkg["optimal_weights"][model_name] == pytest.approx(
                pkg["initial_weights"][model_name]
            )
        assert pkg["best_composite_score"] == pytest.approx(
            pkg["baseline_composite_score"]
        )

    def test_optimize_ensemble_bootstrap_only_rejection_reuses_baseline_cache_and_retains_uniform(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 2개 우수 모델(ModelB·ModelC)과 1개 약한 양의 모델(ModelA)을 배치해
        # 다수 반복이 기준선 초과 + 기본 DSR(0.80) 통과 후 Purged Bootstrap(캐시 재사용)에서 기각되도록 구성
        base_models, _, y_oof = ensemble_oof_dataset
        rng = np.random.default_rng(77)
        n_rows = len(y_oof)
        t = np.arange(n_rows, dtype=np.float64)
        latent = 0.025 * np.sin(2.0 * np.pi * t / 10.0) + 0.015 * np.cos(
            2.0 * np.pi * t / 6.0
        )
        positive_oof = pd.DataFrame(
            {
                "ModelA": 0.10 * latent + rng.normal(0.0, 0.045, size=n_rows),
                "ModelB": 0.60 * latent + rng.normal(0.0, 0.020, size=n_rows),
                "ModelC": 0.60 * latent + rng.normal(0.0, 0.020, size=n_rows),
            },
            index=y_oof.index,
        )

        # 실행 (Act)
        pkg = optimize_ensemble(
            base_models=base_models,
            oof_predictions=positive_oof,
            y_oof=y_oof,
            forecast_horizon=2,
            max_iterations=8,
            min_oob_ci_lower=5.0,
            min_weight_threshold=0.0,
            score_drop_tolerance=0.0,
            model_config=fast_model_config,
        )

        # 검증 (Assert): >= 2회 DSR 통과 후 Bootstrap에서 기각(기준선 OOB 캐시 재사용), 최종 1/M 균등 가중치 유지
        bootstrap_rejections = [
            entry
            for entry in pkg["trial_history"]
            if entry["bootstrap_evaluated"] and entry["bootstrap_is_overfit"]
        ]
        assert len(bootstrap_rejections) >= 2
        assert all(not entry["dsr_is_overfit"] for entry in bootstrap_rejections)
        assert pkg["metadata"]["has_valid_improvement"] is False
        assert pkg["metadata"]["best_iteration"] == 0
        for model_name in base_models:
            assert pkg["optimal_weights"][model_name] == pytest.approx(
                pkg["initial_weights"][model_name]
            )
        assert pkg["best_composite_score"] == pytest.approx(
            pkg["baseline_composite_score"]
        )

    def test_optimize_ensemble_pbo_safe_skip_when_samples_below_pbo_minimum(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): h=17, N=200 -> DSR(>=85)·Bootstrap(>=40, block_size=60) 통과, PBO 최소(4*17*3=204 > 200) 안전 스킵
        base_models, oof_df, y_oof = ensemble_oof_dataset
        skip_cfg = fast_model_config.model_copy(
            update={
                "validation": fast_model_config.validation.model_copy(
                    update={
                        "bootstrap": BootstrapOverfitConfig(
                            block_size=60,
                            n_bootstraps=10,
                            post_hpo_n_bootstraps=10,
                            method="mbb",
                            ci_alpha=0.10,
                            min_oob_ci_lower=0.0,
                            max_oob_loss_ratio=0.45,
                        )
                    }
                )
            }
        )

        # 실행 (Act)
        pkg = optimize_ensemble(
            base_models=base_models,
            oof_predictions=oof_df,
            y_oof=y_oof,
            forecast_horizon=17,
            max_iterations=3,
            model_config=skip_cfg,
        )

        # 검증 (Assert): PBO 최소 표본(204) 미달 시 예외 없이 pbo_report=None 안전 스킵
        assert pkg["pbo_report"] is None
        assert pkg["metadata"]["pbo"] is None
        assert sum(pkg["optimal_weights"].values()) == pytest.approx(1.0)

    def test_optimize_ensemble_fail_fast_validation(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
    ) -> None:
        # 준비 (Arrange)
        base_models, oof_df, y_oof = ensemble_oof_dataset

        # 실행 (Act) & 검증 (Assert)
        # 1) 구조·타입 오류 (model_config, base_models, oof_predictions, y_oof, random_state)
        with pytest.raises(TypeError, match="ModelConfig"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=oof_df,
                y_oof=y_oof,
                model_config="bad",  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="Mapping"):
            optimize_ensemble(
                base_models=["ModelA", "ModelB"],  # type: ignore[arg-type]
                oof_predictions=oof_df,
                y_oof=y_oof,
                forecast_horizon=2,
            )
        with pytest.raises(TypeError, match="DataFrame"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=oof_df.to_numpy(),  # type: ignore[arg-type]
                y_oof=y_oof,
                forecast_horizon=2,
            )
        with pytest.raises(TypeError, match="Series"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=oof_df,
                y_oof=y_oof.to_numpy(),  # type: ignore[arg-type]
                forecast_horizon=2,
            )
        with pytest.raises(TypeError, match="random_state"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=oof_df,
                y_oof=y_oof,
                forecast_horizon=2,
                random_state=True,  # type: ignore[arg-type]
            )

        # 2) 스키마·데이터 무결성 오류 (모델 수 부족, 컬럼 불일치, 중복 컬럼, 인덱스 불일치, 비유한, 표본 부족)
        with pytest.raises(ValueError, match="at least 2"):
            optimize_ensemble(
                base_models={"ModelA": object()},
                oof_predictions=oof_df[["ModelA"]],
                y_oof=y_oof,
                forecast_horizon=2,
            )
        with pytest.raises(ValueError, match="must match exactly"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=oof_df.rename(columns={"ModelC": "WrongCol"}),
                y_oof=y_oof,
                forecast_horizon=2,
            )
        dup_df = pd.concat([oof_df[["ModelA", "ModelB"]], oof_df[["ModelA"]]], axis=1)
        with pytest.raises(ValueError, match="duplicate"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=dup_df,
                y_oof=y_oof,
                forecast_horizon=2,
            )
        shifted_y = pd.Series(
            y_oof.to_numpy(),
            index=pd.RangeIndex(len(y_oof)),
            name="y_oof",
        )
        with pytest.raises(ValueError, match="indices must match"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=oof_df,
                y_oof=shifted_y,
                forecast_horizon=2,
            )
        nan_oof = oof_df.copy()
        nan_oof.iloc[5, 0] = np.nan
        with pytest.raises(ValueError, match="finite values"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=nan_oof,
                y_oof=y_oof,
                forecast_horizon=2,
            )
        with pytest.raises(ValueError, match="sample size"):
            optimize_ensemble(
                base_models=base_models,
                oof_predictions=oof_df.iloc[:20],
                y_oof=y_oof.iloc[:20],
                forecast_horizon=2,
            )

        # 3) 탐색·검증·가지치기 제어 파라미터 경계 위반 대표값
        for bad_kwargs in (
            {"max_iterations": 0},
            {"early_stopping_patience": 0},
            {"local_search_ratio": 1.5},
            {"dirichlet_concentration": 0.0},
            {"forecast_horizon": 0},
            {"target_std": 0.0},
            {"min_dsr_probability": 1.0},
            {"ci_alpha": 0.0},
            {"min_oob_ci_lower": float("nan")},
            {"max_oob_loss_ratio": 1.2},
            {"min_surviving_models": 4},
            {"min_weight_threshold": 1.0},
            {"score_drop_tolerance": -0.1},
        ):
            with pytest.raises(ValueError):
                optimize_ensemble(
                    base_models=base_models,
                    oof_predictions=oof_df,
                    y_oof=y_oof,
                    **({"forecast_horizon": 2} | bad_kwargs),
                )


# ==============================================================================
# 4. prune_ensemble_weights Tests
# ==============================================================================
class TestPruneEnsembleWeights:
    """prune_ensemble_weights Stage 1 절삭, Stage 2 후진 소거, 외부 분할 Fail-Fast 및 SSOT 검증."""

    def test_stage1_threshold_truncation_drops_tiny_noise_and_respects_min_survivors(
        self,
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 2개 우수 신호 모델 + 2개 미세 가중치 노이즈 모델(각 0.025, 0.015 < 0.05)
        rng = np.random.default_rng(101)
        n_rows = 200
        dates = pd.bdate_range("2023-01-02", periods=n_rows)
        t = np.arange(n_rows, dtype=np.float64)
        latent = 0.025 * np.sin(2.0 * np.pi * t / 10.0) + 0.015 * np.cos(
            2.0 * np.pi * t / 6.0
        )
        y_oof = pd.Series(latent + rng.normal(0.0, 0.003, size=n_rows), index=dates)
        oof_df = pd.DataFrame(
            {
                "StrongA": latent + rng.normal(0.0, 0.004, size=n_rows),
                "StrongB": 0.95 * latent + rng.normal(0.0, 0.005, size=n_rows),
                "NoiseSmall": -0.8 * latent + rng.normal(0.0, 0.03, size=n_rows),
                "NoiseTiny": -0.9 * latent + rng.normal(0.0, 0.03, size=n_rows),
            },
            index=dates,
        )
        initial_weights = {
            "StrongA": 0.50,
            "StrongB": 0.46,
            "NoiseSmall": 0.025,
            "NoiseTiny": 0.015,
        }

        # 실행 (Act): min_surviving_models=2(둘 다 절삭) vs min_surviving_models=3(최소 1개만 절삭)
        res_keep_2 = prune_ensemble_weights(
            optimal_weights=initial_weights,
            oof_predictions=oof_df,
            y_oof=y_oof,
            min_surviving_models=2,
            min_weight_threshold=0.05,
            score_drop_tolerance=0.05,
            forecast_horizon=2,
            model_config=fast_model_config,
        )
        res_keep_3 = prune_ensemble_weights(
            optimal_weights=initial_weights,
            oof_predictions=oof_df,
            y_oof=y_oof,
            min_surviving_models=3,
            min_weight_threshold=0.05,
            score_drop_tolerance=0.05,
            forecast_horizon=2,
            model_config=fast_model_config,
        )

        # 검증 (Assert)
        assert res_keep_2["threshold_pruning"]["attempted"] is True
        assert res_keep_2["threshold_pruning"]["accepted"] is True
        assert res_keep_2["pruning_applied"] is True
        assert set(res_keep_2["dropped_models"]) == {"NoiseSmall", "NoiseTiny"}
        assert set(res_keep_2["active_models"]) == {"StrongA", "StrongB"}
        assert res_keep_2["pruned_weights"]["NoiseSmall"] == 0.0
        assert res_keep_2["pruned_weights"]["NoiseTiny"] == 0.0
        assert sum(res_keep_2["pruned_weights"].values()) == pytest.approx(1.0)

        # min_surviving_models=3 하한 보호 확인(가장 작은 NoiseTiny만 절삭되고 3개 생존)
        assert len(res_keep_3["active_models"]) == 3
        assert res_keep_3["dropped_models"] == ("NoiseTiny",)
        assert sum(res_keep_3["pruned_weights"].values()) == pytest.approx(1.0)

    def test_stage2_backward_elimination_removes_drag_model_within_tolerance(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 모든 가중치 >= 0.05로 Stage 1을 건너뛰고 Stage 2 후진 소거로 열위 ModelC 제거 유도
        _, oof_df, y_oof = ensemble_oof_dataset
        initial_weights = {"ModelA": 0.45, "ModelB": 0.40, "ModelC": 0.15}

        # 실행 (Act)
        summary = prune_ensemble_weights(
            optimal_weights=initial_weights,
            oof_predictions=oof_df,
            y_oof=y_oof,
            min_surviving_models=2,
            min_weight_threshold=0.05,
            score_drop_tolerance=0.05,
            forecast_horizon=2,
            model_config=fast_model_config,
        )

        # 검증 (Assert)
        assert summary["threshold_pruning"]["attempted"] is False
        assert summary["pruning_applied"] is True
        assert len(summary["backward_elimination_history"]) == 1
        step = summary["backward_elimination_history"][0]
        assert step["removed_model"] == "ModelC"
        assert step["remaining_active_models"] == 2
        assert summary["pruned_weights"]["ModelC"] == 0.0
        assert summary["active_models"] == ("ModelA", "ModelB")
        assert summary["dropped_models"] == ("ModelC",)
        assert sum(summary["pruned_weights"].values()) == pytest.approx(1.0)
        assert summary["final_composite_score"] >= (
            summary["pre_pruning_composite_score"] - 0.05 - 1e-9
        )

    def test_stage1_and_stage2_reject_pruning_when_all_models_are_essential(
        self,
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 3개 모델이 서로 비중첩 구간을 분담하여 어떤 모델을 제거해도 점수가 하락하도록 구성
        rng = np.random.default_rng(202)
        n_rows = 210
        dates = pd.bdate_range("2023-01-02", periods=n_rows)
        t = np.arange(n_rows, dtype=np.float64)
        latent = 0.025 * np.sin(2.0 * np.pi * t / 10.0) + 0.015 * np.cos(
            2.0 * np.pi * t / 6.0
        )
        y_oof = pd.Series(latent + rng.normal(0.0, 0.002, size=n_rows), index=dates)

        # 각 모델이 고유 시계열 1/3 구간에서만 보정된 양의 예측(포화 상한 미만)을 제공하고 나머지는 미약한 잡음 출력
        seg = n_rows // 3
        m0 = rng.normal(0.0, 0.015, size=n_rows)
        m1 = rng.normal(0.0, 0.015, size=n_rows)
        m2 = rng.normal(0.0, 0.015, size=n_rows)
        m0[:seg] = 0.65 * latent[:seg] + rng.normal(0.0, 0.025, size=seg)
        m1[seg : 2 * seg] = 0.65 * latent[seg : 2 * seg] + rng.normal(
            0.0, 0.025, size=seg
        )
        m2[2 * seg :] = 10.0 * (
            0.65 * latent[2 * seg :] + rng.normal(0.0, 0.025, size=n_rows - 2 * seg)
        )  # 작은 가중치(0.03)로도 3번째 구간을 단독 기여하도록 스케일 보정

        oof_df = pd.DataFrame({"Seg0": m0, "Seg1": m1, "Seg2": m2}, index=dates)
        stage1_weights = {"Seg0": 0.48, "Seg1": 0.49, "Seg2": 0.03}
        stage2_weights = {"Seg0": 0.45, "Seg1": 0.45, "Seg2": 0.10}

        # 실행 (Act): (a) Stage 1 절삭 시도 후 점수 하락으로 기각, (b) Stage 2 모든 소거 후보 기각
        res_stage1_rejected = prune_ensemble_weights(
            optimal_weights=stage1_weights,
            oof_predictions=oof_df,
            y_oof=y_oof,
            min_surviving_models=2,
            min_weight_threshold=0.05,
            score_drop_tolerance=0.0,
            forecast_horizon=2,
            model_config=fast_model_config,
        )
        res_stage2_rejected = prune_ensemble_weights(
            optimal_weights=stage2_weights,
            oof_predictions=oof_df,
            y_oof=y_oof,
            min_surviving_models=2,
            min_weight_threshold=0.02,
            score_drop_tolerance=0.0,
            forecast_horizon=2,
            model_config=fast_model_config,
        )

        # 검증 (Assert): (a) Stage 1 시도됐으나 기각되어 절삭 모델 0건 및 원본 가중치·모델 보존,
        # (b) Stage 2 전원 기각으로 원본 가중치·모델 수 보존
        assert res_stage1_rejected["threshold_pruning"]["attempted"] is True
        assert res_stage1_rejected["threshold_pruning"]["accepted"] is False
        assert res_stage1_rejected["threshold_pruning"]["truncated_models"] == ()
        assert res_stage1_rejected["pruning_applied"] is False
        assert res_stage1_rejected["active_models"] == ("Seg0", "Seg1", "Seg2")
        assert res_stage1_rejected["dropped_models"] == ()
        for model_name, orig_weight in stage1_weights.items():
            assert res_stage1_rejected["pruned_weights"][model_name] == pytest.approx(
                orig_weight
            )

        assert res_stage2_rejected["threshold_pruning"]["attempted"] is False
        assert res_stage2_rejected["pruning_applied"] is False
        assert res_stage2_rejected["backward_elimination_history"] == ()
        assert len(res_stage2_rejected["active_models"]) == 3
        assert res_stage2_rejected["dropped_models"] == ()
        for model_name, orig_weight in stage2_weights.items():
            assert res_stage2_rejected["pruned_weights"][model_name] == pytest.approx(
                orig_weight
            )

    def test_prune_ensemble_bootstrap_overfit_rejection_preserves_weights_and_tracks_sharpes(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): 열위 ModelC 제거가 점수 보존 및 OOF DSR은 통과하지만 Purged Bootstrap에서 기각되도록 구성
        _, oof_df, y_oof = ensemble_oof_dataset
        initial_weights = {"ModelA": 0.48, "ModelB": 0.49, "ModelC": 0.03}
        initial_sharpes = [1.0, 1.2]

        # 실행 (Act)
        summary = prune_ensemble_weights(
            optimal_weights=initial_weights,
            oof_predictions=oof_df,
            y_oof=y_oof,
            trial_sharpes=initial_sharpes,
            min_surviving_models=2,
            min_weight_threshold=0.05,
            score_drop_tolerance=0.05,
            forecast_horizon=2,
            min_oob_ci_lower=5.0,
            model_config=fast_model_config,
        )

        # 검증 (Assert): Stage 1·2 모두 Bootstrap 과적합 기각으로 원본 가중치 보존 및 누적 샤프 이력 증가
        assert summary["threshold_pruning"]["attempted"] is True
        assert summary["threshold_pruning"]["dsr_is_overfit"] is False
        assert summary["threshold_pruning"]["bootstrap_evaluated"] is True
        assert summary["threshold_pruning"]["bootstrap_is_overfit"] is True
        assert summary["threshold_pruning"]["accepted"] is False
        assert summary["backward_elimination_history"] == ()
        assert summary["pruning_applied"] is False
        assert summary["active_models"] == ("ModelA", "ModelB", "ModelC")
        assert summary["dropped_models"] == ()
        for model_name, orig_weight in initial_weights.items():
            assert summary["pruned_weights"][model_name] == pytest.approx(orig_weight)
        assert len(summary["updated_trial_sharpes"]) > len(initial_sharpes)

    def test_external_bootstrap_splits_fail_fast_validation(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
    ) -> None:
        # 준비 (Arrange)
        _, oof_df, y_oof = ensemble_oof_dataset
        weights = {"ModelA": 0.4, "ModelB": 0.4, "ModelC": 0.2}
        n_rows = len(y_oof)

        valid_splits = generate_block_bootstrap_splits(
            n_observations=n_rows,
            block_size=12,
            forecast_horizon=2,
            n_bootstraps=4,
            min_oob_observations=40,
            random_state=42,
        )
        short_mask = np.ones((2, n_rows - 10), dtype=bool)
        sparse_mask = np.zeros((2, n_rows), dtype=bool)
        sparse_mask[:, :5] = True  # OOB 5개 < MIN_OOB_METRICS_SAMPLES(40)
        int_mask = np.ones((2, n_rows), dtype=np.int64)

        # 실행 (Act) & 검증 (Assert)
        with pytest.raises(TypeError, match="bootstrap_splits"):
            prune_ensemble_weights(
                optimal_weights=weights,
                oof_predictions=oof_df,
                y_oof=y_oof,
                bootstrap_splits=["not-a-mapping"],  # type: ignore[arg-type]
                forecast_horizon=2,
            )

        invalid_split_payloads: List[Dict[str, Any]] = [
            {"wrong_key": []},
            {"purged_oob_masks": "bad"},
            {"purged_oob_masks": 123},
            {"purged_oob_masks": []},
            {"purged_oob_masks": short_mask},
            {"purged_oob_masks": sparse_mask},
            {"purged_oob_masks": int_mask},
            {"purged_oob_masks": valid_splits["purged_oob_masks"], "n_samples": n_rows + 1},
            {"purged_oob_masks": valid_splits["purged_oob_masks"], "n_splits": 99},
            {
                "purged_oob_masks": valid_splits["purged_oob_masks"],
                "metadata": {"n_observations": n_rows - 1},
            },
            {
                "purged_oob_masks": valid_splits["purged_oob_masks"],
                "metadata": {"n_bootstraps": 99},
            },
        ]
        for bad_splits in invalid_split_payloads:
            with pytest.raises(ValueError):
                prune_ensemble_weights(
                    optimal_weights=weights,
                    oof_predictions=oof_df,
                    y_oof=y_oof,
                    bootstrap_splits=bad_splits,
                    forecast_horizon=2,
                )

        # baseline_oob_scores 길이 불일치 검증
        with pytest.raises(ValueError, match="baseline_oob_scores length"):
            prune_ensemble_weights(
                optimal_weights=weights,
                oof_predictions=oof_df,
                y_oof=y_oof,
                bootstrap_splits=valid_splits,
                baseline_oob_scores=np.array([0.5, 0.6]),
                forecast_horizon=2,
            )

    def test_model_config_inheritance_applies_pruning_threshold(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
        fast_model_config: ModelConfig,
    ) -> None:
        # 준비 (Arrange): ModelConfig의 min_weight_threshold=0.10 상속 시 0.06 가중치 절삭 유도
        _, oof_df, y_oof = ensemble_oof_dataset
        custom_cfg = fast_model_config.model_copy(
            update={
                "optimization": fast_model_config.optimization.model_copy(
                    update={
                        "pruning": EnsemblePruningConfig(
                            min_surviving_models=2,
                            min_weight_threshold=0.10,
                            score_drop_tolerance=0.05,
                        )
                    }
                )
            }
        )
        weights_with_tail = {"ModelA": 0.48, "ModelB": 0.46, "ModelC": 0.06}

        # 실행 (Act)
        summary = prune_ensemble_weights(
            optimal_weights=weights_with_tail,
            oof_predictions=oof_df,
            y_oof=y_oof,
            model_config=custom_cfg,
        )

        # 검증 (Assert): ModelConfig 임계치(0.10) 상속으로 Stage 1에서 ModelC(0.06)가 절삭됨
        assert summary["threshold_pruning"]["attempted"] is True
        assert summary["threshold_pruning"]["accepted"] is True
        assert summary["dropped_models"] == ("ModelC",)
        assert sum(summary["pruned_weights"].values()) == pytest.approx(1.0)

    def test_fail_fast_rejects_non_simplex_and_invalid_inputs(
        self,
        ensemble_oof_dataset: tuple[Dict[str, Any], pd.DataFrame, pd.Series],
    ) -> None:
        # 준비 (Arrange)
        _, oof_df, y_oof = ensemble_oof_dataset
        weights_with_tail = {"ModelA": 0.48, "ModelB": 0.46, "ModelC": 0.06}

        # 실행 (Act) & 검증 (Assert): 타입 오류, 비단위 가중치, 제어 상수 및 OOF 스키마 오류 선제 차단
        with pytest.raises(TypeError, match="ModelConfig"):
            prune_ensemble_weights(
                optimal_weights=weights_with_tail,
                oof_predictions=oof_df,
                y_oof=y_oof,
                model_config=object(),  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="Mapping"):
            prune_ensemble_weights(
                optimal_weights=[0.5, 0.5],  # type: ignore[arg-type]
                oof_predictions=oof_df,
                y_oof=y_oof,
                forecast_horizon=2,
            )
        with pytest.raises(TypeError, match="trial_sharpes"):
            prune_ensemble_weights(
                optimal_weights=weights_with_tail,
                oof_predictions=oof_df,
                y_oof=y_oof,
                trial_sharpes="invalid",  # type: ignore[arg-type]
                forecast_horizon=2,
            )
        with pytest.raises(TypeError, match="random_state"):
            prune_ensemble_weights(
                optimal_weights=weights_with_tail,
                oof_predictions=oof_df,
                y_oof=y_oof,
                random_state=False,  # type: ignore[arg-type]
                forecast_horizon=2,
            )

        for bad_weights in (
            {"ModelA": 0.5, "ModelB": 0.3, "ModelC": 0.1},  # 합계 != 1.0
            {"ModelA": 1.1, "ModelB": 0.1, "ModelC": -0.2},  # 음수 가중치
            {"ModelA": float("nan"), "ModelB": 0.5, "ModelC": 0.5},  # 비유한 가중치
            {"ModelA": 1.0, "ModelB": 0.0, "ModelC": 0.0},  # 양수 가중치 < min_surviving_models
            {"ModelA": 1.0},  # 모델 수 < MIN_ENSEMBLE_MODELS
        ):
            with pytest.raises(ValueError):
                prune_ensemble_weights(
                    optimal_weights=bad_weights,
                    oof_predictions=oof_df,
                    y_oof=y_oof,
                    forecast_horizon=2,
                )

        for bad_kwargs in (
            {"min_surviving_models": 4},
            {"min_weight_threshold": 1.0},
            {"score_drop_tolerance": -0.1},
            {"forecast_horizon": 0},
            {"target_std": 0.0},
            {"min_dsr_probability": 0.0},
            {"ci_alpha": 1.0},
            {"min_oob_ci_lower": float("inf")},
            {"max_oob_loss_ratio": 1.5},
            {"trial_sharpes": [1.0, float("nan")]},
            {"baseline_oob_scores": np.array([0.5, float("nan")])},
        ):
            with pytest.raises(ValueError):
                prune_ensemble_weights(
                    optimal_weights=weights_with_tail,
                    oof_predictions=oof_df,
                    y_oof=y_oof,
                    **({"forecast_horizon": 2} | bad_kwargs),
                )

        with pytest.raises(ValueError, match="must match exactly"):
            prune_ensemble_weights(
                optimal_weights=weights_with_tail,
                oof_predictions=oof_df.rename(columns={"ModelC": "Other"}),
                y_oof=y_oof,
                forecast_horizon=2,
            )
        with pytest.raises(ValueError, match="indices must match"):
            prune_ensemble_weights(
                optimal_weights=weights_with_tail,
                oof_predictions=oof_df,
                y_oof=pd.Series(y_oof.to_numpy(), index=pd.RangeIndex(len(y_oof))),
                forecast_horizon=2,
            )
        nan_oof = oof_df.copy()
        nan_oof.iloc[0, 0] = np.inf
        with pytest.raises(ValueError, match="finite values"):
            prune_ensemble_weights(
                optimal_weights=weights_with_tail,
                oof_predictions=nan_oof,
                y_oof=y_oof,
                forecast_horizon=2,
            )
