"""ML/DL 코어 회귀기(`AbstractDLRegressor`, DL 4종, `CatBoostRegressor`) 단위 테스트."""

from __future__ import annotations

import importlib
import random
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# macOS ARM64 환경에서 동일 pytest 프로세스 내 xgboost·torch dual-libomp 충돌(SIGSEGV)을 방지한다.
if sys.platform == "darwin":
    importlib.import_module("xgboost")

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.exceptions import ModelNotFittedError, ModelTrainingExecutionError
from src.model.core.base.abstract_dl_regressor import AbstractDLRegressor
from src.model.core.dl.dcn_v2_regressor import DCNv2Regressor
from src.model.core.dl.ft_transformer_regressor import FTTransformerRegressor
from src.model.core.dl.tabular_resnet_regressor import TabularResNetRegressor
from src.model.core.dl.tcn_regressor import TCNRegressor
from src.model.core.ml.catboost_regressor import CatBoostRegressor

# ==============================================================================
# Constants & Deterministic Toy Subclass
# ==============================================================================
TOY_FEATURE_COLUMNS: tuple[str, ...] = ("f0", "f1", "f2", "f3")


@pytest.fixture(autouse=True)
def _isolate_torch_num_threads() -> Iterator[None]:
    """macOS ARM64 dual-libomp 다중 스레드 충돌 방지를 위해 테스트 구간 동안 PyTorch CPU 스레드를 1로 격리한다."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


class _ToyNormMLPNetwork(nn.Module):
    """Linear, LayerNorm, BatchNorm1d 및 선택적 동결 투영층을 포함한 초경량 회귀 신경망."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        use_batch_norm: bool,
        freeze_extra: bool,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.batch_norm: nn.Module = (
            nn.BatchNorm1d(hidden_dim) if use_batch_norm else nn.Identity()
        )
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.frozen_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        if freeze_extra:
            self.frozen_proj.weight.requires_grad_(False)
        self.head = nn.Linear(hidden_dim, 1)
        self.train_forward_calls: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.train_forward_calls += 1
        hidden = self.fc1(x)
        hidden = self.layer_norm(hidden)
        hidden = self.batch_norm(hidden)
        hidden = self.dropout(self.activation(hidden))
        hidden = hidden + 0.1 * self.frozen_proj(hidden)
        return self.head(hidden)


class _ToyDLRegressor(AbstractDLRegressor):
    """`AbstractDLRegressor` 순수 코어 계약 검증용 초경량 결정론적 구체 회귀기."""

    def __init__(
        self,
        model_name: str = "ToyDLRegressor",
        random_state: int = 42,
        device: str = "cpu",
        **hyperparameters: Any,
    ) -> None:
        merged = self._merge_hyperparameters(
            default_params={
                "hidden_dim": 8,
                "use_batch_norm": False,
                "freeze_extra": False,
                "dropout_rate": 0.0,
            },
            custom_params=hyperparameters,
        )
        super().__init__(
            model_name=model_name,
            random_state=random_state,
            device=device,
            **merged,
        )

    def _build_network(self, input_dim: int) -> nn.Module:
        return _ToyNormMLPNetwork(
            input_dim=input_dim,
            hidden_dim=int(self.hyperparameters["hidden_dim"]),
            use_batch_norm=bool(self.hyperparameters["use_batch_norm"]),
            freeze_extra=bool(self.hyperparameters["freeze_extra"]),
            dropout_rate=float(self.hyperparameters["dropout_rate"]),
        )


class _ZeroInitLinearDLRegressor(AbstractDLRegressor):
    """이상치 보간을 배제하고 초기 잔차를 타깃 크기로 고정한 영초기화 저용량 선형 DL 회귀기."""

    def _build_network(self, input_dim: int) -> nn.Module:
        layer = nn.Linear(input_dim, 1)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer


class _AdamWGroupProbeNetwork(nn.Module):
    """`ndim < 2` 조건과 `NO_WEIGHT_DECAY_PARAM_KEYWORDS` 조건을 각각 독립 검증하기 위한 소형 신경망."""

    def __init__(self, input_dim: int, hidden_dim: int = 8) -> None:
        super().__init__()
        # nn.Sequential 내부 BatchNorm1d의 weight("seq_block.1.weight")는 1D이면서
        # 이름에 bias/norm/bn/ln 키워드가 없어 `param.ndim < 2` 조건을 단독 검증함
        self.seq_block = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        # 2D이면서 이름에 "bias" 키워드를 포함해 키워드 기반 제외 조건을 단독 검증함
        self.feature_biases = nn.Parameter(torch.zeros(1, input_dim))
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.frozen_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.frozen_proj.weight.requires_grad_(False)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.seq_block(x + self.feature_biases)
        hidden = self.layer_norm(hidden)
        hidden = hidden + 0.1 * self.frozen_proj(hidden)
        return self.head(hidden)


class _AdamWProbeDLRegressor(AbstractDLRegressor):
    """`_AdamWGroupProbeNetwork`를 생성하는 옵티마이저 그룹 검증용 최소 서브클래스."""

    def _build_network(self, input_dim: int) -> nn.Module:
        return _AdamWGroupProbeNetwork(input_dim=input_dim)


# ==============================================================================
# Fixtures
# ==============================================================================
@pytest.fixture
def toy_dl_dataset() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """고정 시드 기반 24행(Train 16행, Val 8행) 결정론적 시계열 회귀 Toy 데이터셋."""
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2025-01-01", periods=24, freq="B")
    features = pd.DataFrame(
        rng.normal(loc=0.0, scale=1.0, size=(24, len(TOY_FEATURE_COLUMNS))),
        index=dates,
        columns=list(TOY_FEATURE_COLUMNS),
    )
    noise = rng.normal(loc=0.0, scale=0.05, size=24)
    target = pd.Series(
        0.8 * features["f0"] - 0.5 * features["f1"] + 0.3 * features["f2"] + noise,
        index=dates,
        name="target",
    )
    return (
        features.iloc[:16].copy(),
        target.iloc[:16].copy(),
        features.iloc[16:].copy(),
        target.iloc[16:].copy(),
    )


@pytest.fixture
def toy_catboost_dataset() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """고정 시드 기반 20행(Train 14행, Val 6행) CatBoost 회귀 Toy 데이터셋."""
    rng = np.random.default_rng(2027)
    dates = pd.date_range("2025-02-03", periods=20, freq="B")
    features = pd.DataFrame(
        rng.normal(loc=0.0, scale=1.0, size=(20, len(TOY_FEATURE_COLUMNS))),
        index=dates,
        columns=list(TOY_FEATURE_COLUMNS),
    )
    target = pd.Series(
        1.2 * features["f0"] - 0.7 * features["f1"] + 0.2 * features["f2"],
        index=dates,
        name="target",
    )
    return (
        features.iloc[:14].copy(),
        target.iloc[:14].copy(),
        features.iloc[14:].copy(),
        target.iloc[14:].copy(),
    )


# ==============================================================================
# A. AbstractDLRegressor — Pre-train Contract, Gradient Flow & Determinism
# ==============================================================================
def test_dl_pretrain_contract_variables_change_and_determinism(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 미학습 모델, 0-epoch 초기 기준선 모델, 2-epoch 학습 모델 2개 구성
    X_train, y_train, X_val, _ = toy_dl_dataset
    unfitted_model = _ToyDLRegressor(device="cpu", random_state=42)
    initial_model = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=0,
        batch_size=8,
        learning_rate=0.05,
        use_batch_norm=True,
        freeze_extra=True,
        dropout_rate=0.3,
    )
    trained_model = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=2,
        batch_size=8,
        learning_rate=0.05,
        use_batch_norm=True,
        freeze_extra=True,
        dropout_rate=0.3,
    )
    retrained_model = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=2,
        batch_size=8,
        learning_rate=0.05,
        use_batch_norm=True,
        freeze_extra=True,
        dropout_rate=0.3,
    )

    # 실행 (Act) — 0-epoch 기준선 확보 후 전역 PyTorch RNG를 교란한 상태에서 동일 시드 재학습
    initial_model.fit(X_train, y_train)
    trained_model.fit(X_train, y_train)

    saved_torch_rng_state = torch.random.get_rng_state().clone()
    try:
        torch.manual_seed(777777)
        _ = torch.randn(1024)
        retrained_model.fit(X_train, y_train)
    finally:
        torch.random.set_rng_state(saved_torch_rng_state)

    pred_first = trained_model.predict(X_val)
    pred_second = trained_model.predict(X_val)
    pred_single = trained_model.predict(X_val.iloc[:1])
    pred_reordered = trained_model.predict(X_val[list(reversed(TOY_FEATURE_COLUMNS))])
    pred_retrained = retrained_model.predict(X_val)

    # 검증 (Assert) — 미학습 차단, eval() 전환, 출력 계약, Variables Change/Don't Change 및 재현성
    with pytest.raises(ModelNotFittedError):
        unfitted_model.predict(X_val)

    assert trained_model.network.training is False
    assert isinstance(pred_first, pd.Series)
    assert pred_first.shape == (len(X_val),)
    assert pred_first.index.equals(X_val.index)
    assert pred_first.dtype == np.float64
    assert pred_first.name == trained_model.model_name
    assert np.isfinite(pred_first.to_numpy()).all()
    assert np.isfinite(pred_single.to_numpy()).all()
    pd.testing.assert_series_equal(
        pred_single,
        pred_first.iloc[:1],
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )

    # 학습 가능 가중치(Variables Change)는 실제로 갱신되고 동결 가중치(Variables Don't Change)는 불변
    assert not torch.allclose(
        trained_model.network.fc1.weight.detach(),
        initial_model.network.fc1.weight.detach(),
    )
    assert not torch.allclose(
        trained_model.network.head.weight.detach(),
        initial_model.network.head.weight.detach(),
    )
    torch.testing.assert_close(
        trained_model.network.frozen_proj.weight.detach(),
        initial_model.network.frozen_proj.weight.detach(),
        atol=0.0,
        rtol=0.0,
    )

    # eval() 2회 추론, 피처 컬럼 역순 입력 정렬, 동일 시드 재학습 결과의 비트 단위 일치
    pd.testing.assert_series_equal(pred_first, pred_second, rtol=0.0, atol=0.0)
    pd.testing.assert_series_equal(pred_first, pred_reordered, rtol=0.0, atol=0.0)
    pd.testing.assert_series_equal(pred_first, pred_retrained, rtol=0.0, atol=0.0)


def test_dl_single_remainder_batch_drops_last_safely_for_batch_norm(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 17행 학습셋 + batch_size=8(잔여 1샘플 배치)에서 BatchNorm1d 크래시 방어 검증
    X_train, y_train, X_val, y_val = toy_dl_dataset
    X_train_17 = pd.concat([X_train, X_val.iloc[:1]], axis=0)
    y_train_17 = pd.concat([y_train, y_val.iloc[:1]], axis=0)
    model = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=2,
        batch_size=8,
        use_batch_norm=True,
    )

    # 실행 (Act)
    model.fit(X_train_17, y_train_17)
    preds = model.predict(X_val)

    # 검증 (Assert) — 단일 샘플 잔여 배치 자동 절삭으로 정상 학습 및 유한 예측 산출
    assert model.is_fitted is True
    assert preds.shape == (len(X_val),)
    assert np.isfinite(preds.to_numpy()).all()


# ==============================================================================
# B. AbstractDLRegressor — Scale-Adaptive Huber vs MSE, y_val Leakage & Fail-Fast
# ==============================================================================
def test_dl_huber_loss_resists_outlier_more_than_mse_and_ignores_y_val_scale(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 금융 수익률 수준 소규모 타깃(std ≈ 0.007) + 고정 delta=1.0 미만 이상치(+0.5) 구성
    # 스케일 적응(std(y_train) * huber_delta)이 누락되어 고정 delta=1.0이면 모든 잔차(|r| <= 0.5 < 1.0)가
    # 이차(MSE) 영역에 머물러 이상치 억제 효과가 사라지므로 스케일 적응형 Huber 동작을 직접 탐지함
    X_train, y_train, X_val, y_val = toy_dl_dataset
    y_train_small = y_train * 0.01
    y_val_small = y_val * 0.01
    y_train_outlier = y_train_small.copy()
    y_train_outlier.iloc[0] = 0.5

    common_params: dict[str, Any] = {
        "device": "cpu",
        "random_state": 42,
        "max_epochs": 40,
        "batch_size": 16,
        "learning_rate": 0.01,
        "grad_clip_norm": 0.0,
    }
    # 기본 손실(loss_function 미지정 -> "huber") vs 명시적 "mse" 및 비단위 배수(0.2 vs 20.0) 대조
    huber_clean = _ZeroInitLinearDLRegressor(**common_params)
    huber_outlier = _ZeroInitLinearDLRegressor(**common_params)
    huber_tight_clean = _ZeroInitLinearDLRegressor(
        loss_function="huber", huber_delta=0.2, **common_params
    )
    huber_tight_outlier = _ZeroInitLinearDLRegressor(
        loss_function="huber", huber_delta=0.2, **common_params
    )
    huber_wide_clean = _ZeroInitLinearDLRegressor(
        loss_function="huber", huber_delta=20.0, **common_params
    )
    huber_wide_outlier = _ZeroInitLinearDLRegressor(
        loss_function="huber", huber_delta=20.0, **common_params
    )
    mse_clean = _ZeroInitLinearDLRegressor(
        loss_function="mse", huber_delta=None, **common_params
    )
    mse_outlier = _ZeroInitLinearDLRegressor(
        loss_function="mse", huber_delta=None, **common_params
    )

    # y_val 무누수 검증용 1-epoch 모델 쌍(소규모 타깃에서 검증 타깃 스케일을 10,000배 변경)
    huber_normal_val = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=1,
        batch_size=16,
        learning_rate=0.05,
        loss_function="huber",
        huber_delta=1.0,
    )
    huber_extreme_val = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=1,
        batch_size=16,
        learning_rate=0.05,
        loss_function="huber",
        huber_delta=1.0,
    )
    y_val_extreme = y_val_small * 1e4

    # 실행 (Act)
    huber_clean.fit(X_train, y_train_small)
    huber_outlier.fit(X_train, y_train_outlier)
    huber_tight_clean.fit(X_train, y_train_small)
    huber_tight_outlier.fit(X_train, y_train_outlier)
    huber_wide_clean.fit(X_train, y_train_small)
    huber_wide_outlier.fit(X_train, y_train_outlier)
    mse_clean.fit(X_train, y_train_small)
    mse_outlier.fit(X_train, y_train_outlier)

    huber_pred_shift = float(
        np.linalg.norm(
            huber_outlier.predict(X_val).to_numpy()
            - huber_clean.predict(X_val).to_numpy()
        )
    )
    huber_tight_pred_shift = float(
        np.linalg.norm(
            huber_tight_outlier.predict(X_val).to_numpy()
            - huber_tight_clean.predict(X_val).to_numpy()
        )
    )
    huber_wide_pred_shift = float(
        np.linalg.norm(
            huber_wide_outlier.predict(X_val).to_numpy()
            - huber_wide_clean.predict(X_val).to_numpy()
        )
    )
    mse_pred_shift = float(
        np.linalg.norm(
            mse_outlier.predict(X_val).to_numpy() - mse_clean.predict(X_val).to_numpy()
        )
    )
    huber_weight_shift = float(
        torch.norm(
            huber_outlier.network.weight.detach() - huber_clean.network.weight.detach()
        ).item()
    )
    huber_tight_weight_shift = float(
        torch.norm(
            huber_tight_outlier.network.weight.detach()
            - huber_tight_clean.network.weight.detach()
        ).item()
    )
    huber_wide_weight_shift = float(
        torch.norm(
            huber_wide_outlier.network.weight.detach()
            - huber_wide_clean.network.weight.detach()
        ).item()
    )
    mse_weight_shift = float(
        torch.norm(
            mse_outlier.network.weight.detach() - mse_clean.network.weight.detach()
        ).item()
    )

    huber_normal_val.fit(X_train, y_train_small, X_val=X_val, y_val=y_val_small)
    huber_extreme_val.fit(X_train, y_train_small, X_val=X_val, y_val=y_val_extreme)

    # 검증 (Assert) — (1) 스케일 적응형 Huber 이상치 억제, (2) huber_delta 배수 단조 반영, (3) y_val 무누수
    assert huber_clean.hyperparameters["loss_function"] == "huber"
    assert float(y_train_outlier.abs().max()) < 1.0
    assert np.isfinite(huber_pred_shift) and np.isfinite(mse_pred_shift)
    assert huber_pred_shift < mse_pred_shift * 0.5
    assert huber_weight_shift < mse_weight_shift * 0.5
    assert huber_tight_pred_shift < huber_wide_pred_shift * 0.5
    assert huber_tight_weight_shift < huber_wide_weight_shift * 0.5

    for param_name, normal_tensor in huber_normal_val.network.state_dict().items():
        torch.testing.assert_close(
            huber_extreme_val.network.state_dict()[param_name],
            normal_tensor,
            atol=0.0,
            rtol=0.0,
        )
    pd.testing.assert_series_equal(
        huber_normal_val.predict(X_val),
        huber_extreme_val.predict(X_val),
        rtol=0.0,
        atol=0.0,
    )


def test_dl_huber_zero_variance_target_falls_back_to_safe_scale(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — (a) 정확 영분산(len=16, std == 0.0)과
    # (b) IEEE-754 반올림 잡음 영분산(len=15, 0 < std < 1e-12) 상수 타깃(0.05) 구성
    X_train, _, X_val, _ = toy_dl_dataset
    X_exact = X_train
    y_exact = pd.Series(np.full(16, 0.05, dtype=np.float64), index=X_exact.index, name="target")
    X_ieee = X_train.iloc[:15]
    y_ieee = pd.Series(np.full(15, 0.05, dtype=np.float64), index=X_ieee.index, name="target")

    exact_std = float(np.std(y_exact.to_numpy(), ddof=1))
    ieee_std = float(np.std(y_ieee.to_numpy(), ddof=1))

    base_params: dict[str, Any] = {
        "device": "cpu",
        "random_state": 42,
        "max_epochs": 5,
        "learning_rate": 0.01,
        "grad_clip_norm": 0.0,
    }
    huber_exact = _ZeroInitLinearDLRegressor(
        loss_function="huber", huber_delta=1.0, batch_size=16, **base_params
    )
    mse_exact = _ZeroInitLinearDLRegressor(
        loss_function="mse", huber_delta=None, batch_size=16, **base_params
    )
    huber_ieee = _ZeroInitLinearDLRegressor(
        loss_function="huber", huber_delta=1.0, batch_size=15, **base_params
    )
    mse_ieee = _ZeroInitLinearDLRegressor(
        loss_function="mse", huber_delta=None, batch_size=15, **base_params
    )

    # 실행 (Act) — 두 영분산 상수 타깃에 대해 Huber와 MSE 대조 모델을 각각 적합·추론
    huber_exact.fit(X_exact, y_exact)
    mse_exact.fit(X_exact, y_exact)
    huber_ieee.fit(X_ieee, y_ieee)
    mse_ieee.fit(X_ieee, y_ieee)

    pred_huber_exact = huber_exact.predict(X_val)
    pred_mse_exact = mse_exact.predict(X_val)
    pred_huber_ieee = huber_ieee.predict(X_val)
    pred_mse_ieee = mse_ieee.predict(X_val)

    # 검증 (Assert) — 안전 스케일 1.0 폴백 시 잔차(|r| <= 0.05 << 1.0)가 이차 영역에 머물러
    # 동일 조건 MSE 모델과 예측이 일치하고 학습 편향이 정체되지 않음(> 0.01)을 검증
    assert exact_std == 0.0
    assert 0.0 < ieee_std < 1e-12
    assert np.isfinite(pred_huber_exact.to_numpy()).all()
    assert np.isfinite(pred_huber_ieee.to_numpy()).all()
    assert float(huber_exact.network.bias.detach().item()) > 0.01
    assert float(huber_ieee.network.bias.detach().item()) > 0.01
    pd.testing.assert_series_equal(
        pred_huber_exact, pred_mse_exact, atol=1e-4, rtol=1e-3
    )
    pd.testing.assert_series_equal(
        pred_huber_ieee, pred_mse_ieee, atol=1e-4, rtol=1e-3
    )


@pytest.mark.parametrize(
    ("invalid_params", "expected_cause_type"),
    [
        ({"loss_function": "mae"}, None),
        ({"loss_function": "huber", "huber_delta": 0.0}, None),
        ({"loss_function": "huber", "huber_delta": float("nan")}, None),
        ({"loss_function": "huber", "huber_delta": True}, None),
        ({"loss_function": "huber", "huber_delta": np.bool_(True)}, None),
        ({"loss_function": "huber", "huber_delta": "invalid"}, ValueError),
    ],
)
def test_dl_invalid_loss_configuration_fails_fast(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
    invalid_params: dict[str, Any],
    expected_cause_type: type[Exception] | None,
) -> None:
    # 준비 (Arrange) — 무효 손실 함수 또는 무효 huber_delta 주입
    X_train, y_train, _, _ = toy_dl_dataset
    model = _ToyDLRegressor(device="cpu", random_state=42, max_epochs=1, **invalid_params)

    # 실행 (Act) — 학습 진입 시 즉시 ModelTrainingExecutionError 발생 포착
    with pytest.raises(ModelTrainingExecutionError) as exc_info:
        model.fit(X_train, y_train)

    # 검증 (Assert) — 모델 미학습 상태 유지 및 형변환 실패 시 원인 예외 체이닝 확인
    assert model.is_fitted is False
    if expected_cause_type is not None:
        assert isinstance(exc_info.value.__cause__, expected_cause_type)


# ==============================================================================
# C. AbstractDLRegressor — AdamW Weight Decay Parameter Group Separation
# ==============================================================================
def test_dl_adamw_optimizer_separates_norm_and_bias_from_weight_decay() -> None:
    # 준비 (Arrange) — `ndim < 2` 단독(비키워드 1D BatchNorm weight)과
    # 키워드 단독(2D feature_biases) 및 동결 파라미터를 모두 포함한 네트워크 구성
    configured_weight_decay = 0.05
    model = _AdamWProbeDLRegressor(
        device="cpu",
        random_state=42,
        learning_rate=1e-3,
        weight_decay=configured_weight_decay,
    )
    network = model._build_network(input_dim=len(TOY_FEATURE_COLUMNS))

    # 실행 (Act) — 공개 API로 관측 불가한 옵티마이저 그룹 분리 불변식을 최소 내부 경계로 검증
    optimizer = model._create_optimizer(network=network)

    # 검증 (Assert) — 2D 비키워드 Linear weight만 decay 그룹, 1D 비키워드·2D 키워드·Norm/Bias는 no_decay 그룹
    assert isinstance(optimizer, torch.optim.AdamW)
    assert len(optimizer.param_groups) == 2

    named_params = dict(network.named_parameters())
    assert "seq_block.1.weight" in named_params
    assert named_params["seq_block.1.weight"].ndim == 1
    assert "feature_biases" in named_params
    assert named_params["feature_biases"].ndim == 2

    groups_by_decay = {
        group["weight_decay"]: {id(param) for param in group["params"]}
        for group in optimizer.param_groups
    }
    assert configured_weight_decay in groups_by_decay
    assert 0.0 in groups_by_decay

    expected_decay_ids = {
        id(network.seq_block[0].weight),
        id(network.head.weight),
    }
    expected_no_decay_ids = {
        id(network.seq_block[0].bias),
        id(network.seq_block[1].weight),  # ndim < 2 단독 조건 (키워드 미포함)
        id(network.seq_block[1].bias),
        id(network.feature_biases),       # NO_WEIGHT_DECAY_PARAM_KEYWORDS 단독 조건 (2D)
        id(network.layer_norm.weight),
        id(network.layer_norm.bias),
        id(network.head.bias),
    }
    frozen_id = id(network.frozen_proj.weight)

    assert groups_by_decay[configured_weight_decay] == expected_decay_ids
    assert groups_by_decay[0.0] == expected_no_decay_ids
    assert frozen_id not in groups_by_decay[configured_weight_decay]
    assert frozen_id not in groups_by_decay[0.0]


# ==============================================================================
# D. AbstractDLRegressor — Device-Isolated RNG (No Global RNG Pollution)
# ==============================================================================
def test_dl_fit_isolates_global_random_numpy_and_torch_rng_states(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 테스트 진입 시 원래 3종 전역 RNG 상태를 백업해 종료 시 완전 복원 보장
    X_train, y_train, X_val, y_val = toy_dl_dataset
    orig_py_state = random.getstate()
    orig_np_state = np.random.get_state()
    orig_torch_state = torch.random.get_rng_state().clone()

    model = _ToyDLRegressor(
        device="cpu",
        random_state=999,
        max_epochs=2,
        batch_size=8,
        dropout_rate=0.3,
    )

    # 실행 (Act) — 3종 전역 시드 고정 후 다른 시드(999)로 DL 학습 집행 및 직전·직후 스냅샷 채취
    try:
        random.seed(12345)
        np.random.seed(12345)
        torch.manual_seed(12345)

        py_state_before = random.getstate()
        np_state_before = np.random.get_state()
        torch_state_before = torch.random.get_rng_state().clone()

        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)

        py_state_after = random.getstate()
        np_state_after = np.random.get_state()
        torch_state_after = torch.random.get_rng_state().clone()
    finally:
        random.setstate(orig_py_state)
        np.random.set_state(orig_np_state)
        torch.random.set_rng_state(orig_torch_state)

    # 검증 (Assert) — Python random, NumPy, PyTorch 전역 RNG 상태가 비트 단위로 완전 불변
    assert py_state_after == py_state_before
    assert np_state_after[0] == np_state_before[0]
    np.testing.assert_array_equal(np_state_after[1], np_state_before[1])
    assert np_state_after[2:] == np_state_before[2:]
    torch.testing.assert_close(torch_state_after, torch_state_before, atol=0, rtol=0)


# ==============================================================================
# E. AbstractDLRegressor — Early Stopping, sample_weight & Checkpoint Round-Trip
# ==============================================================================
def test_dl_early_stopping_tracks_best_iteration_and_restores_best_weights(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 학습과 정반대 부호의 검증 타깃으로 에포크 진행 시 검증 손실 악화 유도
    X_train, _, X_val, _ = toy_dl_dataset
    y_train_pos = pd.Series(2.0 * X_train["f0"], index=X_train.index, name="target")
    y_val_neg = pd.Series(-2.0 * X_val["f0"], index=X_val.index, name="target")

    early_stop_model = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=12,
        batch_size=16,
        learning_rate=0.2,
        early_stopping_patience=2,
        min_delta=1e-5,
    )
    no_val_1_epoch = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=1,
        batch_size=16,
        learning_rate=0.2,
    )
    no_val_4_epochs = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=4,
        batch_size=16,
        learning_rate=0.2,
    )

    # 실행 (Act) — 조기종료 학습 후 동일 best_iteration_ + 1 에포크 기준 모델과 가중치 복원 대조
    early_stop_model.fit(X_train, y_train_pos, X_val=X_val, y_val=y_val_neg)
    best_iter = early_stop_model.best_iteration_

    reference_at_best_epoch = _ToyDLRegressor(
        device="cpu",
        random_state=42,
        max_epochs=(best_iter + 1) if best_iter is not None else 1,
        batch_size=16,
        learning_rate=0.2,
    )
    reference_at_best_epoch.fit(X_train, y_train_pos)

    no_val_1_epoch.fit(X_train, y_train_pos)
    no_val_4_epochs.fit(X_train, y_train_pos)

    # 검증 (Assert) — 0-indexed best_iteration_ 기록, patience=2 조기 중단(실제 실행 에포크 수),
    # 최적 가중치 복원 일치, X_val=None 전 에포크(4회) 수행
    assert isinstance(best_iter, int)
    assert 0 <= best_iter < 12
    assert best_iter < 11
    assert early_stop_model.network.train_forward_calls == best_iter + 1 + 2
    assert early_stop_model.network.train_forward_calls < 12
    pd.testing.assert_series_equal(
        early_stop_model.predict(X_val),
        reference_at_best_epoch.predict(X_val),
        rtol=0.0,
        atol=0.0,
    )

    assert no_val_4_epochs.best_iteration_ is None
    assert no_val_4_epochs.network.train_forward_calls == 4
    assert not np.allclose(
        no_val_1_epoch.predict(X_val).to_numpy(),
        no_val_4_epochs.predict(X_val).to_numpy(),
    )


def test_dl_sample_weight_alters_weights_and_unit_weights_match_unweighted(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 미니배치 셔플(batch_size=8 < 16) 환경에서 (1) 균등 가중치 항등성 및
    # (2) 부호 분리 타깃(+1/-1)에 대한 양수/음수 집중 가중치 정렬·방향성 검증
    X_train, y_train, X_val, _ = toy_dl_dataset
    half = len(X_train) // 2
    unit_weights = np.ones(len(X_train), dtype=np.float64)
    y_signed = pd.Series(
        [1.0] * half + [-1.0] * (len(X_train) - half),
        index=X_train.index,
        name="target",
    )
    pos_heavy_weights = pd.Series(
        [10.0] * half + [0.1] * (len(X_train) - half),
        index=X_train.index,
    )
    neg_heavy_weights = pd.Series(
        [0.1] * half + [10.0] * (len(X_train) - half),
        index=X_train.index,
    )

    identity_params: dict[str, Any] = {
        "device": "cpu",
        "random_state": 42,
        "max_epochs": 3,
        "batch_size": 8,
        "learning_rate": 0.05,
    }
    unweighted_model = _ToyDLRegressor(**identity_params)
    unit_weight_model = _ToyDLRegressor(**identity_params)

    direction_params: dict[str, Any] = {
        "device": "cpu",
        "random_state": 42,
        "max_epochs": 20,
        "batch_size": 8,
        "learning_rate": 0.05,
        "loss_function": "mse",
    }
    pos_heavy_model = _ZeroInitLinearDLRegressor(**direction_params)
    neg_heavy_model = _ZeroInitLinearDLRegressor(**direction_params)

    # 실행 (Act)
    unweighted_model.fit(X_train, y_train)
    unit_weight_model.fit(X_train, y_train, sample_weight=unit_weights)
    pos_heavy_model.fit(X_train, y_signed, sample_weight=pos_heavy_weights)
    neg_heavy_model.fit(X_train, y_signed, sample_weight=neg_heavy_weights)

    pred_unweighted = unweighted_model.predict(X_val)
    pred_unit = unit_weight_model.predict(X_val)
    pred_pos_heavy = pos_heavy_model.predict(X_val)
    pred_neg_heavy = neg_heavy_model.predict(X_val)

    # 검증 (Assert) — 균등 가중치 비트 일치 및 셔플 배치 가중치 정렬·부호 방향성(+ > 0.5, - < -0.5)
    pd.testing.assert_series_equal(pred_unweighted, pred_unit, rtol=0.0, atol=0.0)
    assert float(pred_pos_heavy.mean()) > 0.5
    assert float(pred_neg_heavy.mean()) < -0.5
    assert not torch.allclose(
        pos_heavy_model.network.bias.detach(),
        neg_heavy_model.network.bias.detach(),
    )


def test_dl_checkpoint_round_trip_preserves_metadata_pred_std_and_predictions(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 비기본 아키텍처 파라미터(hidden_dim=12, use_batch_norm=True) +
    # best_iteration_/pred_std_ 기록 모델과 둘 다 미설정된 모델 준비
    X_train, y_train, X_val, y_val = toy_dl_dataset
    model_with_meta = _ToyDLRegressor(
        model_name="FrozenMetaDL",
        device="cpu",
        random_state=42,
        max_epochs=3,
        batch_size=8,
        hidden_dim=12,
        use_batch_norm=True,
    )
    model_with_meta.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    model_with_meta.pred_std_ = 0.0425

    model_without_meta = _ToyDLRegressor(
        model_name="PlainMetaDL",
        device="cpu",
        random_state=42,
        max_epochs=2,
        batch_size=8,
    )
    model_without_meta.fit(X_train, y_train)

    with_meta_path = str(tmp_path / "with_meta.pt")
    without_meta_path = str(tmp_path / "without_meta.pt")

    # 실행 (Act) — save_artifact -> load_artifact 직렬화 왕복
    model_with_meta.save_artifact(with_meta_path)
    restored_with_meta = _ToyDLRegressor.load_artifact(with_meta_path)

    model_without_meta.save_artifact(without_meta_path)
    restored_without_meta = _ToyDLRegressor.load_artifact(without_meta_path)

    # 검증 (Assert) — 하이퍼파라미터·메타데이터(best_iteration_, pred_std_, feature_names) 및 추론 완전 일치
    assert restored_with_meta.is_fitted is True
    assert restored_with_meta.model_name == "FrozenMetaDL"
    assert restored_with_meta.random_state == 42
    assert restored_with_meta.hyperparameters == model_with_meta.hyperparameters
    assert restored_with_meta.feature_names == list(TOY_FEATURE_COLUMNS)
    assert restored_with_meta.input_dim == len(TOY_FEATURE_COLUMNS)
    assert restored_with_meta.best_iteration_ == model_with_meta.best_iteration_
    assert restored_with_meta.pred_std_ == pytest.approx(0.0425)
    pd.testing.assert_series_equal(
        restored_with_meta.predict(X_val),
        model_with_meta.predict(X_val),
        rtol=0.0,
        atol=0.0,
    )

    assert restored_without_meta.best_iteration_ is None
    assert not hasattr(restored_without_meta, "pred_std_")
    pd.testing.assert_series_equal(
        restored_without_meta.predict(X_val),
        model_without_meta.predict(X_val),
        rtol=0.0,
        atol=0.0,
    )


# ==============================================================================
# F. Concrete DL Regressors (4종) — Lightweight Contract Smoke
# ==============================================================================
@pytest.mark.parametrize(
    ("regressor_cls", "tiny_params"),
    [
        (
            TabularResNetRegressor,
            {
                "hidden_dim": 8,
                "num_blocks": 1,
                "dropout_rate": 0.0,
                "use_batch_norm": True,
            },
        ),
        (
            DCNv2Regressor,
            {
                "num_cross_layers": 1,
                "deep_hidden_dims": (8,),
                "dropout_rate": 0.0,
                "use_batch_norm": True,
            },
        ),
        (
            FTTransformerRegressor,
            {
                "d_token": 8,
                "num_heads": 2,
                "num_layers": 1,
                "ffn_factor": 1.5,
                "dropout_rate": 0.0,
            },
        ),
        (
            TCNRegressor,
            {
                "sequence_length": 4,
                "hidden_channels": (8,),
                "kernel_size": 2,
                "dropout_rate": 0.0,
                "use_batch_norm": True,
            },
        ),
    ],
)
def test_concrete_dl_regressors_lightweight_fit_predict_contract(
    toy_dl_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
    regressor_cls: type[AbstractDLRegressor],
    tiny_params: dict[str, Any],
) -> None:
    # 준비 (Arrange) — 4종 DL 모델 초소형 히든 차원 + 1-epoch CPU 스모크 구성
    X_train, y_train, X_val, y_val = toy_dl_dataset
    model = regressor_cls(
        device="cpu",
        random_state=42,
        max_epochs=1,
        batch_size=8,
        **tiny_params,
    )

    # 실행 (Act)
    model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    preds = model.predict(X_val)

    # 검증 (Assert) — 입출력 shape, 인덱스 보존, dtype, 유한성 및 0-indexed best_iteration_ 계약
    assert model.is_fitted is True
    assert model.best_iteration_ == 0
    assert isinstance(preds, pd.Series)
    assert preds.shape == (len(X_val),)
    assert preds.index.equals(X_val.index)
    assert preds.dtype == np.float64
    assert np.isfinite(preds.to_numpy()).all()


# ==============================================================================
# G. CatBoostRegressor — Silent Truncation Guard & Early Stopping Contract
# ==============================================================================
def test_catboost_blocks_silent_tree_truncation_without_early_stopping(
    toy_catboost_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 반복 진행 시 검증 RMSE가 악화되는 정반대 부호 검증셋 구성
    X_train, _, X_val, _ = toy_catboost_dataset
    y_train_pos = pd.Series(3.0 * X_train["f0"], index=X_train.index, name="target")
    y_val_neg = pd.Series(-3.0 * X_val["f0"], index=X_val.index, name="target")

    # 미지원 디바이스("mps") 요청 시 CPU 폴백 및 task_type="CPU" 매핑 동시 확인
    guarded_model = CatBoostRegressor(
        random_state=42,
        device="mps",
        iterations=6,
        depth=2,
        learning_rate=0.5,
    )
    # 대조군: 명시적 use_best_model=True 시 동일 데이터에서 실제로 트리 절삭이 발생함을 증명
    explicit_best_model = CatBoostRegressor(
        random_state=42,
        device="cpu",
        iterations=6,
        depth=2,
        learning_rate=0.5,
        use_best_model=True,
    )

    # 실행 (Act)
    guarded_model.fit(X_train, y_train_pos, X_val=X_val, y_val=y_val_neg)
    explicit_best_model.fit(X_train, y_train_pos, X_val=X_val, y_val=y_val_neg)
    preds = guarded_model.predict(X_val)

    # 검증 (Assert) — 조기종료 미지정 시 침묵 절삭 차단(전체 6트리 보존) vs 명시 옵션 존중
    assert guarded_model.device == "cpu"
    assert guarded_model.hyperparameters["task_type"] == "CPU"
    assert guarded_model.model.tree_count_ == 6
    assert explicit_best_model.model.tree_count_ < 6

    assert isinstance(preds, pd.Series)
    assert preds.shape == (len(X_val),)
    assert preds.index.equals(X_val.index)
    assert preds.dtype == np.float64
    assert np.isfinite(preds.to_numpy()).all()


def test_catboost_explicit_early_stopping_and_sample_weight_contract(
    toy_catboost_dataset: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 검증 손실이 악화되는 대조 데이터로 실제 조기종료 발동 및 sample_weight 반영 검증
    X_train, _, X_val, _ = toy_catboost_dataset
    y_train_pos = pd.Series(3.0 * X_train["f0"], index=X_train.index, name="target")
    y_val_neg = pd.Series(-3.0 * X_val["f0"], index=X_val.index, name="target")
    skewed_weights = pd.Series(
        [10.0] * (len(X_train) // 2) + [0.1] * (len(X_train) - len(X_train) // 2),
        index=X_train.index,
    )

    es_unweighted = CatBoostRegressor(
        random_state=42,
        device="cpu",
        iterations=6,
        depth=2,
        learning_rate=0.5,
        early_stopping_rounds=2,
    )
    es_weighted = CatBoostRegressor(
        random_state=42,
        device="cpu",
        iterations=6,
        depth=2,
        learning_rate=0.5,
        early_stopping_rounds=2,
    )
    no_val_model = CatBoostRegressor(
        random_state=42,
        device="cpu",
        iterations=6,
        depth=2,
        learning_rate=0.5,
    )

    # 실행 (Act)
    es_unweighted.fit(X_train, y_train_pos, X_val=X_val, y_val=y_val_neg)
    es_weighted.fit(
        X_train,
        y_train_pos,
        X_val=X_val,
        y_val=y_val_neg,
        sample_weight=skewed_weights,
    )
    no_val_model.fit(X_train, y_train_pos)

    pred_unweighted = es_unweighted.predict(X_val)
    pred_weighted = es_weighted.predict(X_val)

    # 검증 (Assert) — 실제 조기종료 발동(tree_count_ == best_iteration_ + 1 < 6), 가중치 반영 및 인덱스 계약
    best_iter = es_unweighted.model.best_iteration_
    assert isinstance(best_iter, int)
    assert 0 <= best_iter < 6
    assert es_unweighted.model.tree_count_ == best_iter + 1
    assert es_unweighted.model.tree_count_ < 6
    assert no_val_model.model.tree_count_ == 6

    assert pred_unweighted.index.equals(X_val.index)
    assert pred_weighted.index.equals(X_val.index)
    assert pred_unweighted.dtype == np.float64
    assert np.isfinite(pred_unweighted.to_numpy()).all()
    assert np.isfinite(pred_weighted.to_numpy()).all()
    assert not np.allclose(pred_unweighted.to_numpy(), pred_weighted.to_numpy())
