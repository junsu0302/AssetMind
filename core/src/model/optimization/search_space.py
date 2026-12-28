import copy
from decimal import Decimal
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import pandas as pd


# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [탐색 공간 경계 감사 리포트 스키마 및 속성 설정]
ALGORITHM_COLUMN_NAME: str = "알고리즘 (Algorithm)"          # 경계 감사표 내 모델 식별 컬럼명
PARAMETER_COLUMN_NAME: str = "파라미터 명칭"                  # 경계 감사표 내 하이퍼파라미터 식별 컬럼명
BOUNDARY_HIT_ATTR_NAME: str = "has_boundary_hits"          # 결과 DTO 내 경계 도달 여부 플래그 속성명
BOUNDARY_DF_ATTR_NAME: str = "boundary_audit_dataframe"    # 결과 DTO 내 경계 감사 데이터프레임 속성명

# [보수적 재탐색 및 강정규화 안전 기준선 도출용 모델 독립 파라미터 역할 집합]
CAPACITY_UPPER_BOUND_PARAMS: FrozenSet[str] = frozenset(
    {
        "max_depth",
        "depth",
        "num_layers",
        "num_blocks",
        "num_cross_layers",
        "max_epochs",
        "n_estimators",
        "iterations",
        "learning_rate",
    }
)  # 상한 축소 및 저용량 안전 기준선 적용 대상 모델 용량 파라미터 집합
REGULARIZATION_LOWER_BOUND_PARAMS: FrozenSet[str] = frozenset(
    {
        "alpha",
        "reg_alpha",
        "reg_lambda",
        "l2_leaf_reg",
        "weight_decay",
        "dropout_rate",
        "gamma",
        "min_child_weight",
        "min_samples_split",
        "min_samples_leaf",
        "random_strength",
    }
)  # 하한 상향 및 강정규화 안전 기준선 적용 대상 정규화 파라미터 집합
SUBSAMPLE_UPPER_BOUND_PARAMS: FrozenSet[str] = frozenset(
    {
        "subsample",
        "colsample_bytree",
        "max_features",
    }
)  # 표본·피처 분산 저감을 위해 상한 보수화가 적용되는 서브샘플링 파라미터 집합
SUBSAMPLE_CONSERVATIVE_MAX: float = 0.85  # 보수적 재탐색 및 안전 기준선에서 허용하는 서브샘플링 최대 상한

# [전통 머신러닝(ML) 4종 기본 HPO 탐색 공간 설정]
ML_SEARCH_SPACES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "ElasticNet": {
        "alpha": {"type": "float", "low": 1e-3, "high": 2.0, "log": True},
        "l1_ratio": {"type": "float", "low": 0.01, "high": 0.99, "step": 0.01},
    },
    "XGBoost": {
        "objective": {
            "type": "categorical",
            "choices": ["reg:squarederror", "reg:pseudohubererror", "reg:absoluteerror"],
        },
        "n_estimators": {"type": "int", "low": 50, "high": 500, "step": 25},
        "max_depth": {"type": "int", "low": 2, "high": 4, "step": 1},
        "learning_rate": {"type": "float", "low": 0.005, "high": 0.20, "log": True},
        "min_child_weight": {"type": "int", "low": 10, "high": 30, "step": 1},
        "gamma": {"type": "float", "low": 1e-4, "high": 5.0, "log": True},
        "subsample": {"type": "float", "low": 0.50, "high": 1.00, "step": 0.05},
        "colsample_bytree": {"type": "float", "low": 0.40, "high": 1.00, "step": 0.05},
        "reg_alpha": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
        "reg_lambda": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
    },
    "RandomForest": {
        "n_estimators": {"type": "int", "low": 100, "high": 500, "step": 50},
        "max_depth": {"type": "int", "low": 2, "high": 5, "step": 1},
        "min_samples_split": {"type": "int", "low": 20, "high": 60, "step": 2},
        "min_samples_leaf": {"type": "int", "low": 10, "high": 30, "step": 1},
        "max_features": {"type": "float", "low": 0.30, "high": 1.00, "step": 0.05},
    },
    "CatBoost": {
        "loss_function": {
            "type": "categorical",
            "choices": ["RMSE", "MAE", "Huber:delta=1.0"],
        },
        "iterations": {"type": "int", "low": 50, "high": 350, "step": 25},
        "depth": {"type": "int", "low": 2, "high": 4, "step": 1},
        "learning_rate": {"type": "float", "low": 0.005, "high": 0.08, "log": True},
        "l2_leaf_reg": {"type": "float", "low": 1.0, "high": 30.0, "log": True},
        "random_strength": {"type": "float", "low": 0.5, "high": 15.0, "log": True},
    },
}

# [딥러닝(DL) 4종 기본 HPO 탐색 공간 설정]
DL_SEARCH_SPACES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "TabularResNet": {
        "hidden_dim": {"type": "categorical", "choices": [64]},
        "num_blocks": {"type": "categorical", "choices": [2]},
        "dropout_rate": {"type": "float", "low": 0.20, "high": 0.40, "step": 0.05},
        "learning_rate": {"type": "float", "low": 1e-4, "high": 5e-4, "log": True},
        "weight_decay": {"type": "float", "low": 1.5e-3, "high": 1.5e-2, "log": True},
        "batch_size": {"type": "categorical", "choices": [64, 128]},
        "max_epochs": {"type": "int", "low": 25, "high": 40, "step": 5},
        "grad_clip_norm": {"type": "categorical", "choices": [1.00]},
    },
    "DCNv2": {
        "num_cross_layers": {"type": "categorical", "choices": [2]},
        "deep_hidden_dims": {
            "type": "categorical",
            "choices": [(64, 64)],
        },
        "dropout_rate": {"type": "float", "low": 0.10, "high": 0.35, "step": 0.05},
        "learning_rate": {"type": "float", "low": 2e-4, "high": 1.5e-3, "log": True},
        "weight_decay": {"type": "float", "low": 2e-3, "high": 5e-2, "log": True},
        "batch_size": {"type": "categorical", "choices": [128]},
        "max_epochs": {"type": "int", "low": 35, "high": 60, "step": 5},
        "grad_clip_norm": {"type": "float", "low": 0.75, "high": 1.25, "step": 0.25},
    },
    "FTTransformer": {
        "d_token": {"type": "categorical", "choices": [24]},
        "num_heads": {"type": "categorical", "choices": [2]},
        "num_layers": {"type": "categorical", "choices": [1]},
        "ffn_factor": {"type": "categorical", "choices": [1.25]},
        "dropout_rate": {"type": "float", "low": 0.08, "high": 0.12, "step": 0.02},
        "learning_rate": {"type": "float", "low": 4.2e-4, "high": 5.2e-4, "log": True},
        "weight_decay": {"type": "float", "low": 6.0e-2, "high": 1.4e-1, "log": True},
        "batch_size": {"type": "categorical", "choices": [64]},
        "max_epochs": {"type": "int", "low": 12, "high": 13, "step": 1},
        "grad_clip_norm": {"type": "categorical", "choices": [0.15, 0.18]},
    },
    "TCN": {
        "sequence_length": {"type": "categorical", "choices": [10]},
        "hidden_channels": {
            "type": "categorical",
            "choices": [(16, 8)],
        },
        "kernel_size": {"type": "categorical", "choices": [3]},
        "use_batch_norm": {"type": "categorical", "choices": [False]},
        "dropout_rate": {"type": "float", "low": 0.40, "high": 0.60, "step": 0.05},
        "learning_rate": {"type": "float", "low": 3e-4, "high": 5.5e-4, "log": True},
        "weight_decay": {"type": "float", "low": 8e-2, "high": 2e-1, "log": True},
        "batch_size": {"type": "categorical", "choices": [64, 128]},
        "max_epochs": {"type": "int", "low": 20, "high": 30, "step": 5},
        "grad_clip_norm": {"type": "categorical", "choices": [0.25, 0.40]},
    },
}

# [전체 8종 단일 회귀 모델 통합 HPO 탐색 공간 기본 템플릿]
DEFAULT_SEARCH_SPACES: Dict[str, Dict[str, Dict[str, Any]]] = {
    **ML_SEARCH_SPACES,
    **DL_SEARCH_SPACES,
}


# ==============================================================================
# Public API Functions
# ==============================================================================
def get_search_spaces() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """전체 단일 회귀 모델(ML 4종 및 DL 4종)의 기본 HPO 탐색 공간 깊은 복사본을 반환합니다.

    Returns:
        Dict[str, Dict[str, Dict[str, Any]]]: 모델 식별명을 키로 하는 파라미터 탐색 범위 딕셔너리.
    """
    # 1. 외부 수정에 의한 원본 탐색 공간 오염 방지를 위해 깊은 복사본 반환
    return copy.deepcopy(DEFAULT_SEARCH_SPACES)


def audit_search_space_boundaries(hpo_results: Dict[str, Any]) -> pd.DataFrame:
    """각 모델별 HPO 결과에서 탐색 공간 경계값에 도달한 파라미터를 단일 감사표로 통합합니다.

    Args:
        hpo_results (Dict[str, Any]): 모델명을 키로 하고 최적화 결과 DTO를 값으로 갖는 딕셔너리.

    Returns:
        pd.DataFrame: 경계 도달 파라미터 통합 감사 데이터프레임 (해당 항목이 없을 경우 빈 DataFrame).
    """
    # 1. 모델별 최적화 결과에서 경계 도달이 발생한 감사 데이터프레임 목록 추출
    boundary_audit_frames: List[pd.DataFrame] = _extract_boundary_audit_frames(
        hpo_results=hpo_results
    )

    # 2. 추출된 감사 데이터프레임을 단일 테이블로 병합 및 인덱스 정렬 후 반환
    return _consolidate_audit_dataframes(audit_frames=boundary_audit_frames)


def build_conservative_search_space(
    search_space: Dict[str, Dict[str, Any]],
    model_name: str = "",
) -> Dict[str, Dict[str, Any]]:
    """과적합(PBO 초과) 감지 시 1회 Auto-Retry에 사용할 보수적 탐색 공간 깊은 복사본을 생성합니다.

    모델에 종속되지 않는 파라미터 역할 기반 규칙으로 용량 상한을 축소하고, 정규화 하한을
    상향하며, 서브샘플링 상한을 보수화합니다. 단일 선택지 categorical이나 이미 단일값으로
    고정된 수치 범위(`low == high`)는 원형을 보존합니다.

    Args:
        search_space (Dict[str, Dict[str, Any]]): 원본 모델 하이퍼파라미터 탐색 공간 명세.
        model_name (str): 로깅·확장 식별용 선택적 모델 명칭. 기본값은 `""`.

    Returns:
        Dict[str, Dict[str, Any]]: `low <= high`, `step` 및 `log` 정합성이 보장된 보수적 탐색 공간.
    """
    # 1. 원본 탐색 공간 오염 방지를 위해 깊은 복사본을 생성하고 빈 공간이면 즉시 반환
    conservative_space: Dict[str, Dict[str, Any]] = copy.deepcopy(search_space)
    if not conservative_space:
        return conservative_space

    # 2. 파라미터 역할별 보수화 변환 헬퍼를 순차 적용해 정합성이 보장된 탐색 공간 반환
    _ = model_name
    return {
        param_name: _tighten_param_spec(param_name=param_name, spec=spec)
        for param_name, spec in conservative_space.items()
    }


def get_regularized_baseline_params(
    search_space: Dict[str, Dict[str, Any]],
    model_name: str = "",
    random_state: int = 42,
) -> Dict[str, Any]:
    """HPO 폴백 시 라이브러리 비정규화 기본값을 대체할 탐색 공간 내부 강정규화·저용량 안전 파라미터를 도출합니다.

    용량 파라미터는 탐색 범위 하한~하위 25% 구간, 정규화 파라미터는 상위 75% 구간,
    서브샘플링 파라미터는 보수적 상한 이내 중반 구간에서 `step`·`int`·`float`·`log` 규격을
    엄격히 준수해 값을 선정합니다. `categorical`은 강건 손실(`reg:pseudohubererror`,
    `Huber:delta=1.0`)을 우선 채택하며 `depends_on` 조건을 존중합니다.

    Args:
        search_space (Dict[str, Dict[str, Any]]): 모델 하이퍼파라미터 탐색 공간 명세.
        model_name (str): 로깅·확장 식별용 선택적 모델 명칭. 기본값은 `""`.
        random_state (int): 재현성 확보를 위해 결과에 포함할 난수 시드값. 기본값은 `42`.

    Returns:
        Dict[str, Any]: 탐색 공간 규격에 정합하고 `random_state`가 포함된 안전 기준 파라미터 딕셔너리.
            `search_space`가 비어 있으면 `{"random_state": random_state}`를 반환합니다.
    """
    # 1. 빈 탐색 공간인 경우 시드만 포함된 최소 안전 딕셔너리를 즉시 반환
    _ = model_name
    baseline_params: Dict[str, Any] = {}
    if not search_space:
        baseline_params["random_state"] = int(random_state)
        return baseline_params

    # 2. 선언 순서대로 depends_on 조건을 평가하며 파라미터 타입별 강정규화·저용량 안전값을 선정
    for param_name, spec in search_space.items():
        if "depends_on" in spec:
            dep_param: str = spec["depends_on"]["param"]
            dep_value: Any = spec["depends_on"]["value"]
            if (
                dep_param not in baseline_params
                or baseline_params[dep_param] != dep_value
            ):
                continue

        param_type: str = spec.get("type", "float")
        if param_type == "categorical":
            has_value, selected_value = _select_safe_categorical_value(
                param_name=param_name,
                spec=spec,
            )
        elif param_type in ("int", "float"):
            has_value, selected_value = _select_safe_numeric_value(
                param_name=param_name,
                spec=spec,
            )
        else:
            continue

        if has_value:
            baseline_params[param_name] = selected_value

    # 3. 재현성 보장을 위해 난수 시드를 최종 바인딩해 반환
    baseline_params["random_state"] = int(random_state)
    return baseline_params


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _tighten_param_spec(
    param_name: str,
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """단일 파라미터 명세에 대해 용량 축소·정규화 강화·서브샘플링 상한 보수화를 적용합니다."""
    # 1. 범주형 파라미터는 단일 선택지를 무변경 보존하고 다중 수치 용량 후보만 보수적 축소함
    param_type: str = spec.get("type", "float")
    if param_type == "categorical":
        choices: List[Any] = list(spec.get("choices", []))
        if (
            len(choices) <= 1
            or param_name not in CAPACITY_UPPER_BOUND_PARAMS
            or not _are_all_numeric_choices(choices=choices)
        ):
            return spec
        sorted_choices: List[Any] = sorted(choices)
        keep_count: int = max(
            1,
            min(
                len(sorted_choices) - 1,
                int(math.ceil(len(sorted_choices) * 0.70)),
            ),
        )
        allowed_upper: float = float(sorted_choices[keep_count - 1])
        spec["choices"] = [c for c in choices if float(c) <= allowed_upper]
        return spec

    # 2. 수치형 파라미터가 단일값(low == high)이거나 범위가 비정상이면 원형 그대로 보존함
    if param_type not in ("int", "float"):
        return spec
    if "low" not in spec or "high" not in spec:
        return spec

    low_val: float = float(spec["low"])
    high_val: float = float(spec["high"])
    if (
        not math.isfinite(low_val)
        or not math.isfinite(high_val)
        or low_val >= high_val
    ):
        return spec

    step_val: Optional[float] = spec.get("step")
    is_log: bool = bool(spec.get("log", False))

    # 3. 파라미터 역할 집합에 따라 상한 축소 또는 하한 상향을 step·log 정합성을 유지해 적용함
    if param_name in CAPACITY_UPPER_BOUND_PARAMS:
        target_high: float = _interpolate_numeric(
            low=low_val,
            high=high_val,
            quantile=0.65,
            is_log=is_log,
        )
        spec["high"] = _snap_numeric_value(
            target=target_high,
            low=low_val,
            high=high_val,
            param_type=param_type,
            step=step_val,
            mode="floor",
        )
    elif param_name in REGULARIZATION_LOWER_BOUND_PARAMS:
        target_low: float = _interpolate_numeric(
            low=low_val,
            high=high_val,
            quantile=0.50,
            is_log=is_log,
        )
        spec["low"] = _snap_numeric_value(
            target=target_low,
            low=low_val,
            high=high_val,
            param_type=param_type,
            step=step_val,
            mode="ceil",
        )
    elif param_name in SUBSAMPLE_UPPER_BOUND_PARAMS:
        capped_high: float = max(low_val, min(high_val, SUBSAMPLE_CONSERVATIVE_MAX))
        spec["high"] = _snap_numeric_value(
            target=capped_high,
            low=low_val,
            high=high_val,
            param_type=param_type,
            step=step_val,
            mode="floor",
        )

    return spec


def _select_safe_categorical_value(
    param_name: str,
    spec: Dict[str, Any],
) -> Tuple[bool, Any]:
    """범주형 파라미터에서 강건 손실 우선 또는 보수적 안전 선택지를 결정합니다."""
    # 1. 빈 선택지 목록 방어 후 강건 손실 함수(Pseudo-Huber, Huber)가 있으면 우선 채택함
    choices: List[Any] = list(spec.get("choices", []))
    if not choices:
        return False, None

    for preferred_choice in ("reg:pseudohubererror", "Huber:delta=1.0"):
        if preferred_choice in choices:
            return True, preferred_choice

    # 2. 수치형 범주 목록인 경우 용량은 최소값, 정규화는 최대값을 선택하고 그 외에는 첫 선택지를 반환함
    if _are_all_numeric_choices(choices=choices):
        if param_name in CAPACITY_UPPER_BOUND_PARAMS:
            return True, min(choices)
        if param_name in REGULARIZATION_LOWER_BOUND_PARAMS:
            return True, max(choices)

    return True, choices[0]


def _select_safe_numeric_value(
    param_name: str,
    spec: Dict[str, Any],
) -> Tuple[bool, Any]:
    """수치형 파라미터에서 역할별 보수적 분위수(용량 25%, 정규화 75%, 기타 50%)에 맞는 격자 정합 값을 선정합니다."""
    # 1. 하한·상한 유효성 확인 후 단일값 범위는 타입을 보존해 즉시 반환함
    if "low" not in spec or "high" not in spec:
        return False, None

    param_type: str = spec.get("type", "float")
    low_val: float = float(spec["low"])
    high_val: float = float(spec["high"])
    if not math.isfinite(low_val) or not math.isfinite(high_val):
        return False, None
    if low_val >= high_val:
        return True, (int(spec["low"]) if param_type == "int" else low_val)

    # 2. 파라미터 역할에 따른 유효 상한, 분위수 및 스냅 방향을 결정함
    step_val: Optional[float] = spec.get("step")
    is_log: bool = bool(spec.get("log", False))
    effective_high: float = high_val

    if param_name in CAPACITY_UPPER_BOUND_PARAMS:
        quantile: float = 0.25
        snap_mode: str = "floor"
    elif param_name in REGULARIZATION_LOWER_BOUND_PARAMS:
        quantile = 0.75
        snap_mode = "ceil"
    elif param_name in SUBSAMPLE_UPPER_BOUND_PARAMS:
        effective_high = max(low_val, min(high_val, SUBSAMPLE_CONSERVATIVE_MAX))
        quantile = 0.50
        snap_mode = "nearest"
    else:
        quantile = 0.50
        snap_mode = "nearest"

    # 3. 스케일 인식 보간 후 step·타입 규격에 맞춰 스냅한 안전값을 반환함
    raw_target: float = _interpolate_numeric(
        low=low_val,
        high=effective_high,
        quantile=quantile,
        is_log=is_log,
    )
    snapped_value: Any = _snap_numeric_value(
        target=raw_target,
        low=low_val,
        high=high_val,
        param_type=param_type,
        step=step_val,
        mode=snap_mode,
    )
    return True, snapped_value


def _are_all_numeric_choices(choices: List[Any]) -> bool:
    """선택지 목록이 비어 있지 않고 불리언을 제외한 순수 유한 수치형으로만 구성되었는지 판정합니다."""
    # 1. bool은 int의 하위 클래스이므로 명시 배제하고 모든 요소의 유한 수치 여부를 확인함
    return bool(choices) and all(
        not isinstance(choice, bool)
        and isinstance(choice, (int, float))
        and math.isfinite(float(choice))
        for choice in choices
    )


def _interpolate_numeric(
    low: float,
    high: float,
    quantile: float,
    is_log: bool,
) -> float:
    """선형 또는 로그 스케일에 맞춰 구간 [low, high] 내 지정 분위수 지점을 보간합니다."""
    # 1. 로그 스케일이고 양수 구간이면 기하 보간, 그 외에는 선형 보간으로 목표치를 산출함
    if is_log and low > 0.0 and high > 0.0:
        log_low: float = math.log(low)
        log_high: float = math.log(high)
        return math.exp(log_low + quantile * (log_high - log_low))
    return low + quantile * (high - low)


def _snap_numeric_value(
    target: float,
    low: float,
    high: float,
    param_type: str,
    step: Optional[float],
    mode: str,
) -> Any:
    """보간된 목표치를 타입(int/float)과 step 격자에 IEEE-754 오차 없이 정확히 정렬합니다."""
    # 1. 목표치를 허용 경계 [low, high] 내부로 먼저 클램핑함
    clamped_target: float = min(high, max(low, target))

    # 2. 정수형 파라미터는 정수 step 격자(low + k * step)로 스냅함
    if param_type == "int":
        int_low: int = int(low)
        int_high: int = int(high)
        int_step: int = int(step) if (step is not None and int(step) > 0) else 1
        max_steps: int = max(0, (int_high - int_low) // int_step)
        raw_steps: float = (clamped_target - int_low) / int_step
        step_index: int = _quantize_step_index(
            raw_steps=raw_steps,
            max_steps=max_steps,
            mode=mode,
        )
        return int(int_low + step_index * int_step)

    # 3. 실수형 파라미터에 step이 있으면 Decimal 연산으로 부동소수점 드리프트 없이 격자 스냅함
    if step is not None and float(step) > 0.0 and math.isfinite(float(step)):
        d_low: Decimal = Decimal(str(low))
        d_high: Decimal = Decimal(str(high))
        d_step: Decimal = Decimal(str(step))
        d_target: Decimal = Decimal(str(clamped_target))
        max_steps = max(0, int((d_high - d_low) // d_step))
        d_raw_steps: Decimal = (d_target - d_low) / d_step
        step_index = _quantize_step_index(
            raw_steps=float(d_raw_steps),
            max_steps=max_steps,
            mode=mode,
        )
        snapped_float: float = float(d_low + Decimal(step_index) * d_step)
        return min(high, max(low, snapped_float))

    return float(clamped_target)


def _quantize_step_index(
    raw_steps: float,
    max_steps: int,
    mode: str,
) -> int:
    """연속 격자 인덱스를 지정 모드(floor/ceil/nearest)에 따라 [0, max_steps] 정수로 반올림합니다."""
    # 1. 방향별 올림·내림·반올림 후 유효 격자 범위 [0, max_steps]로 안전 클램핑함
    if mode == "floor":
        idx: int = int(math.floor(raw_steps + 1e-12))
    elif mode == "ceil":
        idx = int(math.ceil(raw_steps - 1e-12))
    else:
        idx = int(round(raw_steps))
    return max(0, min(max_steps, idx))


def _extract_boundary_audit_frames(hpo_results: Dict[str, Any]) -> List[pd.DataFrame]:
    """최적화 결과 딕셔너리에서 경계값 도달 플래그가 활성화된 감사 데이터프레임만 추출합니다."""
    # 1. 결과 DTO를 순회하며 경계 도달(has_boundary_hits)이 참인 데이터프레임만 필터링하여 반환
    return [
        getattr(result, BOUNDARY_DF_ATTR_NAME)
        for result in hpo_results.values()
        if getattr(result, BOUNDARY_HIT_ATTR_NAME, False)
    ]


def _consolidate_audit_dataframes(audit_frames: List[pd.DataFrame]) -> pd.DataFrame:
    """개별 모델의 경계 감사 데이터프레임 리스트를 단일 멀티인덱스 데이터프레임으로 병합합니다."""
    # 1. 경계에 도달한 모델이 하나도 없는 경우 즉시 빈 데이터프레임 반환
    if not audit_frames:
        return pd.DataFrame()

    # 2. 추출된 데이터프레임 리스트를 행 방향으로 통합
    consolidated_audit_df: pd.DataFrame = pd.concat(audit_frames, ignore_index=True)

    # 3. 필수 식별 컬럼이 존재하는 경우 알고리즘 및 파라미터 명칭을 멀티 인덱스로 설정하여 반환
    index_columns: List[str] = [ALGORITHM_COLUMN_NAME, PARAMETER_COLUMN_NAME]
    if all(col in consolidated_audit_df.columns for col in index_columns):
        consolidated_audit_df.set_index(index_columns, inplace=True)

    return consolidated_audit_df