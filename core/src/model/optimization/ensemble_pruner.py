"""
[모듈 목적 및 상세 설명]
반복 탐색(`_search_optimal_weights`)을 통해 도출된 사전 최적 가중치 조합을 입력받아
미세 노이즈 가중치 일괄 절삭(Stage 1)과 후진 소거(Stage 2, Backward Elimination)를 순차 수행하며,
매 가지치기 후보마다 이중 과적합 가드레일(OOF DSR 다중검정 보정 및 Purged 블록 부트스트랩 일반화 검증)과
허용 점수 하락 폭(`score_drop_tolerance`)을 검증하여 최종 정예 가중치 패키지를 확정하는
앙상블 사후 가지치기(Post-Hoc Pruning) 모듈입니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: 탐색 직후 가중치 맵(`optimal_weights`), 단일 모델 OOF 예측 행렬(`oof_predictions`),
   OOF 타깃 시계열(`y_oof`), 누적 시행 샤프 이력(`trial_sharpes`), 부트스트랩 분할 및 제어 파라미터.
2. Validation & Reference Evaluation (`_validate_pruning_inputs` -> `_compute_candidate_performance`):
   가중치 확률 단체 정합성·데이터 무결성 검증 후 가지치기 진입 전 기준 `composite_score` 산출.
3. Stage 1 Threshold Truncation (`_prune_below_weight_threshold`):
   최소 생존 모델 수(`min_surviving_models`)를 보장하는 범위 내에서 `min_weight_threshold` 미만
   미세 가중치를 일괄 `0.0` 절삭·재정규화하고 이중 과적합 및 점수 보존 조건 충족 시 채택.
4. Stage 2 Backward Elimination (`_run_backward_elimination`):
   생존 모델을 1개씩 제외·재정규화하며 비과적합 조건과 허용 점수 하한을 동시에 만족하는
   최우수 소거 후보를 `min_surviving_models` 하한까지 단계적으로 제거.
5. Output: 재정규화된 최종 가중치(`pruned_weights`), 생존·탈락 모델 튜플, 갱신된 시행 샤프 이력 및
   단계별 감사 요약을 포함한 결과 딕셔너리(`Dict[str, Any]`) 반환.

주요 기능:
- [Simplex Threshold Truncation] 디리클레 연속 샘플링 특성상 잔류하는 미세 꼬리 가중치를 안전하게 제거.
- [Guardrail-Constrained Backward Elimination] OOF DSR 및 Purged OOB 검증을 통과하고 점수 열화가 허용치 이내인 경우에만 모델 소거 채택.
- [Minimum Survivor Guarantee] 일괄 절삭 및 후진 소거 전 과정에서 최소 결합 모델 수(`min_surviving_models`) 하한 강제.

Usage:
    from src.model.optimization.ensemble_pruner import prune_ensemble_weights

    pruning_summary = prune_ensemble_weights(
        optimal_weights=pre_pruning_weights,
        oof_predictions=oof_prediction_frame,
        y_oof=y_oof_series,
        trial_sharpes=accumulated_trial_sharpes,
        bootstrap_splits=bootstrap_splits,
        baseline_oob_scores=baseline_oob_scores,
    )
"""

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.dataset.block_bootstrap import (
    DEFAULT_RANDOM_STATE,
    generate_block_bootstrap_splits,
)
from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.model.core.ensemble.ensemble_builder import (
    MIN_ENSEMBLE_MODELS,
    SIMPLEX_SUM_TOLERANCE,
)
from src.model.evaluation import metrics
from src.model.evaluation.composite_score import get_trial_score
from src.model.evaluation.criteria import Weights
from src.model.optimization.overfit.overfit_bootstrap import (
    DEFAULT_MAX_GENERALIZATION_GAP,
    DEFAULT_MAX_OOB_LOSS_RATIO,
    MIN_OOB_METRICS_SAMPLES,
    evaluate_bootstrap_overfit,
)
from src.model.optimization.overfit.overfit_oof_dsr import (
    ANNUAL_TRADING_DAYS,
    DEFAULT_MIN_DSR_PROBABILITY,
    MIN_PHASE_OBSERVATIONS,
    evaluate_oof_dsr_overfit,
)

# ==============================================================================
# [Constants & Configuration]
# ==============================================================================
# Module Logger Configuration
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스

# Post-Hoc Ensemble Weight Pruning Control Constants
DEFAULT_MIN_WEIGHT_THRESHOLD: float = 0.02  # 미세 노이즈 가중치 일괄 절삭 기본 임계치
DEFAULT_SCORE_DROP_TOLERANCE: float = 0.0  # 가지치기 채택 시 허용할 최대 복합 점수 하락 폭


# ==============================================================================
# [Public API Functions]
# ==============================================================================
def prune_ensemble_weights(
    optimal_weights: Mapping[str, float],
    oof_predictions: pd.DataFrame,
    y_oof: pd.Series,
    trial_sharpes: Optional[Sequence[float]] = None,
    bootstrap_splits: Optional[Dict[str, Any]] = None,
    baseline_oob_scores: Optional[np.ndarray] = None,
    min_surviving_models: int = MIN_ENSEMBLE_MODELS,
    min_weight_threshold: float = DEFAULT_MIN_WEIGHT_THRESHOLD,
    score_drop_tolerance: float = DEFAULT_SCORE_DROP_TOLERANCE,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """미세 가중치 일괄 절삭과 후진 소거를 순차 적용하여 비과적합 정예 앙상블 가중치를 확정합니다.

    탐색 단계에서 도출된 가중치 벡터에 대해 최소 생존 모델 수(`min_surviving_models`)를 보존하면서
    임계치(`min_weight_threshold`) 미만의 노이즈 가중치를 1차 절삭하고, 이후 단계적 후진 소거를 통해
    OOF DSR 다중검정 보정 및 Purged 블록 부트스트랩 검증을 통과하며 점수 하락이 `score_drop_tolerance`
    이내인 불필요 모델을 제거한 뒤 확률 단체(`sum = 1.0`)로 재정규화된 가중치 패키지를 반환합니다.

    Args:
        optimal_weights (Mapping[str, float]): 가지치기 진입 전 모델별 가중치 매핑(합계 `1.0`, 음수 불가).
        oof_predictions (pd.DataFrame): 단일 모델별 OOF 예측 행렬, shape `(N, M)`. 열 집합이 `optimal_weights` 키와 일치해야 합니다.
        y_oof (pd.Series): 실현 OOF 타깃 수익률 시계열, shape `(N,)`. 인덱스가 `oof_predictions`와 일치해야 합니다.
        trial_sharpes (Optional[Sequence[float]]): 선행 가중치 탐색 단계에서 누적된 시행별 `signal_sharpe` 시퀀스.
            `None` 또는 빈 시퀀스이면 진입 가중치의 샤프 지수로 초기화합니다.
        bootstrap_splits (Optional[Dict[str, Any]]): 재사용할 Purged 블록 부트스트랩 분할 객체.
            `None`이면 내부에서 1회 생성합니다.
        baseline_oob_scores (Optional[np.ndarray]): 초기 균등 기준선의 부트스트랩 분할별 OOB 점수 배열.
            `None`이면 1/M 균등 예측 기준으로 최초 검증 시 산출·캐싱합니다.
        min_surviving_models (int): 가지치기 후 유지할 최소 생존 모델 수. 기본값은 `MIN_ENSEMBLE_MODELS`(2).
        min_weight_threshold (float): 미세 노이즈 가중치 일괄 절삭 기준 `[0.0, 1.0)`.
            기본값은 `DEFAULT_MIN_WEIGHT_THRESHOLD`(0.02).
        score_drop_tolerance (float): 가지치기 채택 시 허용할 최대 `composite_score` 하락 폭(`>= 0.0`).
            기본값은 `DEFAULT_SCORE_DROP_TOLERANCE`(0.0).
        forecast_horizon (int): 타깃 수익률 예측 호라이즌 영업일 수(`h >= 1`).
            기본값은 `DEFAULT_FORECAST_HORIZON`(20).
        metric_weights (Optional[Weights]): `get_trial_score` 산출에 사용할 계층별 지표 가중치 설정 객체.
        target_std (float): `get_trial_score`에 전달할 타깃 표준편차 척도(`> 0.0`). 기본값은 `1.0`.
        min_dsr_probability (float): OOF DSR 비과적합 판정 최소 확률 임계치 `(0.0, 1.0)`.
            기본값은 `DEFAULT_MIN_DSR_PROBABILITY`(0.80).
        max_generalization_gap (float): 부트스트랩 허용 최대 평균 일반화 열화폭(`>= 0.0`).
            기본값은 `DEFAULT_MAX_GENERALIZATION_GAP`(0.15).
        max_oob_loss_ratio (float): 기준선 대비 Purged OOB 열위 허용 최대 분할 비율 `[0.0, 1.0]`.
            기본값은 `DEFAULT_MAX_OOB_LOSS_RATIO`(0.45).
        random_state (int): 블록 부트스트랩 재현성을 위한 난수 시드. 기본값은 `DEFAULT_RANDOM_STATE`(42).

    Returns:
        Dict[str, Any]: 사후 가지치기 완료 가중치 및 단계별 감사 메타데이터 패키지 딕셔너리.
            - "pruned_weights" (Dict[str, float]): 재정규화가 완료된 최종 모델별 가중치 맵(탈락 모델은 `0.0`).
            - "active_models" (Tuple[str, ...]): 최종 양수 가중치로 생존한 정예 모델명 튜플.
            - "dropped_models" (Tuple[str, ...]): 가지치기로 배제(`0.0`)된 탈락 모델명 튜플.
            - "pre_pruning_composite_score" (float): 가지치기 진입 전 가중치 조합의 OOF `composite_score`.
            - "final_composite_score" (float): 최종 확정된 가중치 조합의 OOF `composite_score`.
            - "pruning_applied" (bool): 절삭 또는 후진 소거 채택으로 실제 모델 제거가 발생했는지 여부.
            - "threshold_pruning" (Dict[str, Any]): Stage 1 미세 가중치 일괄 절삭 수행 결과 요약.
            - "backward_elimination_history" (Tuple[Dict[str, Any], ...]): Stage 2 라운드별 후진 소거 감사 이력 튜플.
            - "updated_trial_sharpes" (Tuple[float, ...]): 가지치기 평가 시행까지 누적된 전체 샤프 이력 튜플.

    Raises:
        TypeError: `optimal_weights`, `oof_predictions`, `y_oof`, `trial_sharpes`, `bootstrap_splits`,
            또는 `random_state`의 입력 타입이 유효하지 않은 경우.
        ValueError: 가중치 음수·합계 불일치, 생존 가능 모델 수 부족, 열·인덱스 불일치, 결측·무한대 포함,
            최소 유효 표본 수 미달 또는 제어 파라미터가 유효 범위를 벗어난 경우.
    """
    # [설계 의도] 1. 사후 가지치기 진입 시점에 가중치 확률 단체 정합성, OOF 행렬 스키마 및 제어 상수 범위를 검증함
    _validate_pruning_inputs(
        optimal_weights=optimal_weights,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        trial_sharpes=trial_sharpes,
        bootstrap_splits=bootstrap_splits,
        baseline_oob_scores=baseline_oob_scores,
        min_surviving_models=min_surviving_models,
        min_weight_threshold=min_weight_threshold,
        score_drop_tolerance=score_drop_tolerance,
        forecast_horizon=forecast_horizon,
        target_std=target_std,
        min_dsr_probability=min_dsr_probability,
        max_generalization_gap=max_generalization_gap,
        max_oob_loss_ratio=max_oob_loss_ratio,
        random_state=random_state,
    )

    # [설계 의도] 2. 원본 매핑 변조를 차단한 정규화 초기 가중치 벡터와 정렬된 OOF 행렬로 진입 기준 점수를 산출함
    model_names: Tuple[str, ...] = tuple(optimal_weights.keys())
    raw_weight_vector: np.ndarray = np.array(
        [float(optimal_weights[name]) for name in model_names],
        dtype=np.float64,
    )
    current_weight_vector: np.ndarray = _normalize_weight_vector(
        weight_vector=raw_weight_vector
    )

    prediction_matrix: np.ndarray = oof_predictions.loc[
        :, list(model_names)
    ].to_numpy(dtype=np.float64, copy=True)
    y_oof_values: np.ndarray = y_oof.to_numpy(dtype=np.float64, copy=True)

    pre_pruning_evaluation: Dict[str, Any] = _compute_candidate_performance(
        weight_vector=current_weight_vector,
        prediction_matrix=prediction_matrix,
        y_oof_values=y_oof_values,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
    )
    pre_pruning_score: float = float(pre_pruning_evaluation["composite_score"])
    pre_pruning_sharpe: float = float(pre_pruning_evaluation["signal_sharpe"])

    # [설계 의도] 3. 단독 호출 시에도 DSR 및 부트스트랩 검증이 동일 규격으로 동작하도록 분할·샤프·기준선 캐시를 준비함
    required_min_oob_samples: int = max(
        MIN_OOB_METRICS_SAMPLES, forecast_horizon * 2
    )
    resolved_bootstrap_splits: Dict[str, Any] = (
        bootstrap_splits
        if bootstrap_splits is not None
        else generate_block_bootstrap_splits(
            n_observations=int(y_oof_values.shape[0]),
            forecast_horizon=forecast_horizon,
            min_oob_observations=required_min_oob_samples,
            random_state=random_state,
        )
    )

    accumulated_trial_sharpes: List[float] = (
        [float(sharpe) for sharpe in trial_sharpes]
        if trial_sharpes is not None and len(trial_sharpes) > 0
        else [pre_pruning_sharpe]
    )
    cached_baseline_oob_scores: Optional[np.ndarray] = (
        np.asarray(baseline_oob_scores, dtype=np.float64).copy()
        if baseline_oob_scores is not None
        else None
    )
    uniform_baseline_predictions: Optional[np.ndarray] = None
    if cached_baseline_oob_scores is None:
        uniform_weight_vector: np.ndarray = np.full(
            shape=(len(model_names),),
            fill_value=1.0 / float(len(model_names)),
            dtype=np.float64,
        )
        uniform_baseline_predictions = prediction_matrix @ uniform_weight_vector

    # [설계 의도] 4. Stage 1: 최소 생존 모델 수를 침범하지 않는 범위에서 임계치 미만 미세 가중치를 일괄 절삭 검증함
    (
        stage1_weight_vector,
        stage1_score,
        cached_baseline_oob_scores,
        threshold_pruning_summary,
    ) = _prune_below_weight_threshold(
        model_names=model_names,
        current_weight_vector=current_weight_vector,
        current_score=pre_pruning_score,
        pre_pruning_score=pre_pruning_score,
        prediction_matrix=prediction_matrix,
        y_oof_values=y_oof_values,
        accumulated_trial_sharpes=accumulated_trial_sharpes,
        bootstrap_splits=resolved_bootstrap_splits,
        cached_baseline_oob_scores=cached_baseline_oob_scores,
        uniform_baseline_predictions=uniform_baseline_predictions,
        min_surviving_models=min_surviving_models,
        min_weight_threshold=min_weight_threshold,
        score_drop_tolerance=score_drop_tolerance,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
        min_dsr_probability=min_dsr_probability,
        max_generalization_gap=max_generalization_gap,
        max_oob_loss_ratio=max_oob_loss_ratio,
        random_state=random_state,
    )

    # [설계 의도] 5. Stage 2: 이중 과적합 가드레일과 누적 허용 점수 하한 내에서 단계적 후진 소거를 수행함
    (
        final_weight_vector,
        final_score,
        backward_elimination_history,
    ) = _run_backward_elimination(
        model_names=model_names,
        current_weight_vector=stage1_weight_vector,
        current_score=stage1_score,
        pre_pruning_score=pre_pruning_score,
        prediction_matrix=prediction_matrix,
        y_oof_values=y_oof_values,
        accumulated_trial_sharpes=accumulated_trial_sharpes,
        bootstrap_splits=resolved_bootstrap_splits,
        cached_baseline_oob_scores=cached_baseline_oob_scores,
        uniform_baseline_predictions=uniform_baseline_predictions,
        min_surviving_models=min_surviving_models,
        score_drop_tolerance=score_drop_tolerance,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
        min_dsr_probability=min_dsr_probability,
        max_generalization_gap=max_generalization_gap,
        max_oob_loss_ratio=max_oob_loss_ratio,
        random_state=random_state,
    )

    # [설계 의도] 6. 원본 모델 순서를 유지하여 최종 가중치 맵, 생존·탈락 모델 튜플 및 감사 패키지를 조립함
    pruned_weights: Dict[str, float] = {
        name: (0.0 if float(weight) <= 0.0 else float(weight))
        for name, weight in zip(model_names, final_weight_vector.tolist())
    }
    active_models: Tuple[str, ...] = tuple(
        name for name in model_names if pruned_weights[name] > 0.0
    )
    dropped_models: Tuple[str, ...] = tuple(
        name for name in model_names if pruned_weights[name] <= 0.0
    )
    pruning_applied: bool = bool(
        threshold_pruning_summary["accepted"]
        or len(backward_elimination_history) > 0
    )

    logger.info(
        "Post-hoc ensemble pruning finished: pre_score=%.6f, final_score=%.6f, active=%d/%d, dropped=%d.",
        pre_pruning_score,
        final_score,
        len(active_models),
        len(model_names),
        len(dropped_models),
    )

    return {
        "pruned_weights": pruned_weights,
        "active_models": active_models,
        "dropped_models": dropped_models,
        "pre_pruning_composite_score": pre_pruning_score,
        "final_composite_score": final_score,
        "pruning_applied": pruning_applied,
        "threshold_pruning": threshold_pruning_summary,
        "backward_elimination_history": backward_elimination_history,
        "updated_trial_sharpes": tuple(accumulated_trial_sharpes),
    }


# ==============================================================================
# [Internal Helper Functions]
# ==============================================================================
def _validate_pruning_inputs(
    optimal_weights: Mapping[str, float],
    oof_predictions: pd.DataFrame,
    y_oof: pd.Series,
    trial_sharpes: Optional[Sequence[float]] = None,
    bootstrap_splits: Optional[Dict[str, Any]] = None,
    baseline_oob_scores: Optional[np.ndarray] = None,
    min_surviving_models: int = MIN_ENSEMBLE_MODELS,
    min_weight_threshold: float = DEFAULT_MIN_WEIGHT_THRESHOLD,
    score_drop_tolerance: float = DEFAULT_SCORE_DROP_TOLERANCE,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    target_std: float = 1.0,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> None:
    """가중치 매핑의 확률 단체 정합성, OOF 예측·타깃 스키마 무결성 및 가지치기 제어 상수를 검증합니다."""
    # [설계 의도] 가중치 컬렉션 타입, 최소 모델 개수, 비음수 유한 실수 조건 및 합계 1.0 단체 제약을 검증함
    if not isinstance(optimal_weights, Mapping):
        error_message: str = (
            f"optimal_weights must be a Mapping, got {type(optimal_weights).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    model_count: int = len(optimal_weights)
    if model_count < MIN_ENSEMBLE_MODELS:
        error_message = (
            f"optimal_weights must contain at least {MIN_ENSEMBLE_MODELS} models, "
            f"got {model_count}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    weight_sum: float = 0.0
    positive_model_count: int = 0
    for model_name, weight_value in optimal_weights.items():
        if not isinstance(model_name, str) or not model_name.strip():
            error_message = (
                f"All model keys in optimal_weights must be non-empty strings, got {model_name!r}."
            )
            logger.error(error_message)
            raise ValueError(error_message)
        if (
            isinstance(weight_value, bool)
            or not isinstance(weight_value, (int, float))
            or not np.isfinite(float(weight_value))
            or float(weight_value) < 0.0
        ):
            error_message = (
                f"Weight for model '{model_name}' must be a non-negative finite float, "
                f"got {weight_value!r}."
            )
            logger.error(error_message)
            raise ValueError(error_message)
        numeric_weight: float = float(weight_value)
        weight_sum += numeric_weight
        if numeric_weight > 0.0:
            positive_model_count += 1

    if abs(weight_sum - 1.0) > SIMPLEX_SUM_TOLERANCE:
        error_message = (
            f"optimal_weights must sum to 1.0 within tolerance ({SIMPLEX_SUM_TOLERANCE}), "
            f"got {weight_sum:.8f}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 최소 생존 모델 수, 절삭 임계치, 점수 하락 허용치 및 과적합 검증 파라미터 범위를 검증함
    if (
        isinstance(min_surviving_models, bool)
        or not isinstance(min_surviving_models, int)
        or min_surviving_models < MIN_ENSEMBLE_MODELS
        or min_surviving_models > model_count
    ):
        error_message = (
            f"min_surviving_models must be an integer in "
            f"[{MIN_ENSEMBLE_MODELS}, {model_count}], got {min_surviving_models!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if positive_model_count < min_surviving_models:
        error_message = (
            f"optimal_weights must have at least min_surviving_models ({min_surviving_models}) "
            f"positive weights, got {positive_model_count}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(min_weight_threshold, bool)
        or not isinstance(min_weight_threshold, (int, float))
        or not np.isfinite(float(min_weight_threshold))
        or not (0.0 <= float(min_weight_threshold) < 1.0)
    ):
        error_message = (
            "min_weight_threshold must be in [0.0, 1.0) "
            f"(default={DEFAULT_MIN_WEIGHT_THRESHOLD}), got {min_weight_threshold!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(score_drop_tolerance, bool)
        or not isinstance(score_drop_tolerance, (int, float))
        or not np.isfinite(float(score_drop_tolerance))
        or float(score_drop_tolerance) < 0.0
    ):
        error_message = (
            "score_drop_tolerance must be >= 0.0 "
            f"(default={DEFAULT_SCORE_DROP_TOLERANCE}), got {score_drop_tolerance!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(forecast_horizon, bool)
        or not isinstance(forecast_horizon, int)
        or forecast_horizon < 1
    ):
        error_message = (
            f"forecast_horizon must be an integer >= 1, got {forecast_horizon!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(target_std, bool)
        or not isinstance(target_std, (int, float))
        or not np.isfinite(float(target_std))
        or float(target_std) <= 0.0
    ):
        error_message = (
            f"target_std must be a positive finite float, got {target_std!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(min_dsr_probability, bool)
        or not isinstance(min_dsr_probability, (int, float))
        or not np.isfinite(float(min_dsr_probability))
        or not (0.0 < float(min_dsr_probability) < 1.0)
    ):
        error_message = (
            f"min_dsr_probability must be in (0.0, 1.0), got {min_dsr_probability!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(max_generalization_gap, bool)
        or not isinstance(max_generalization_gap, (int, float))
        or not np.isfinite(float(max_generalization_gap))
        or float(max_generalization_gap) < 0.0
    ):
        error_message = (
            f"max_generalization_gap must be >= 0.0, got {max_generalization_gap!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(max_oob_loss_ratio, bool)
        or not isinstance(max_oob_loss_ratio, (int, float))
        or not np.isfinite(float(max_oob_loss_ratio))
        or not (0.0 <= float(max_oob_loss_ratio) <= 1.0)
    ):
        error_message = (
            f"max_oob_loss_ratio must be in [0.0, 1.0], got {max_oob_loss_ratio!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        error_message = f"random_state must be an integer, got {random_state!r}."
        logger.error(error_message)
        raise TypeError(error_message)

    # [설계 의도] 선택적 캐시 인자(trial_sharpes, bootstrap_splits, baseline_oob_scores)의 타입·유한성을 검증함
    if trial_sharpes is not None:
        if isinstance(trial_sharpes, (str, bytes)) or not isinstance(
            trial_sharpes, Sequence
        ):
            error_message = (
                f"trial_sharpes must be a Sequence of floats or None, got {type(trial_sharpes).__name__}."
            )
            logger.error(error_message)
            raise TypeError(error_message)
        for sharpe_value in trial_sharpes:
            if (
                isinstance(sharpe_value, bool)
                or not isinstance(sharpe_value, (int, float))
                or not np.isfinite(float(sharpe_value))
            ):
                error_message = (
                    f"All elements in trial_sharpes must be finite numbers, got {sharpe_value!r}."
                )
                logger.error(error_message)
                raise ValueError(error_message)

    if bootstrap_splits is not None and not isinstance(bootstrap_splits, Mapping):
        error_message = (
            f"bootstrap_splits must be a Mapping or None, got {type(bootstrap_splits).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    if baseline_oob_scores is not None:
        oob_array: np.ndarray = np.asarray(baseline_oob_scores, dtype=np.float64)
        if (
            oob_array.ndim != 1
            or oob_array.size == 0
            or not np.all(np.isfinite(oob_array))
        ):
            error_message = (
                "baseline_oob_scores must be a non-empty 1D array of finite floats."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    # [설계 의도] OOF 예측 행렬 및 타깃 시계열의 타입, 열·인덱스 정합성, 유효 표본 수 및 비결측성을 검증함
    if not isinstance(oof_predictions, pd.DataFrame):
        error_message = (
            f"oof_predictions must be a pandas DataFrame, got {type(oof_predictions).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    if not isinstance(y_oof, pd.Series):
        error_message = (
            f"y_oof must be a pandas Series, got {type(y_oof).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    if oof_predictions.columns.duplicated().any():
        error_message = "oof_predictions must not contain duplicate model columns."
        logger.error(error_message)
        raise ValueError(error_message)

    expected_model_keys: Set[str] = set(optimal_weights.keys())
    actual_prediction_columns: Set[str] = set(oof_predictions.columns)
    if expected_model_keys != actual_prediction_columns:
        error_message = (
            "optimal_weights keys and oof_predictions columns must match exactly: "
            f"missing={sorted(expected_model_keys - actual_prediction_columns)}, "
            f"unexpected={sorted(actual_prediction_columns - expected_model_keys)}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if not oof_predictions.index.equals(y_oof.index):
        error_message = "oof_predictions and y_oof indices must match exactly."
        logger.error(error_message)
        raise ValueError(error_message)

    required_min_samples: int = max(
        forecast_horizon * MIN_PHASE_OBSERVATIONS,
        MIN_OOB_METRICS_SAMPLES,
        forecast_horizon * 2,
    )
    if len(y_oof) < required_min_samples:
        error_message = (
            f"OOF sample size ({len(y_oof)}) must be at least {required_min_samples} "
            "to support OOF DSR and Purged Bootstrap evaluations."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    try:
        prediction_values: np.ndarray = oof_predictions.to_numpy(dtype=np.float64)
        target_values: np.ndarray = y_oof.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as conversion_error:
        error_message = (
            f"oof_predictions and y_oof must contain numeric values: {conversion_error}"
        )
        logger.error(error_message)
        raise ValueError(error_message) from conversion_error

    if not np.all(np.isfinite(prediction_values)) or not np.all(
        np.isfinite(target_values)
    ):
        error_message = (
            "oof_predictions and y_oof must contain only finite values without NaN or Inf."
        )
        logger.error(error_message)
        raise ValueError(error_message)


def _normalize_weight_vector(weight_vector: np.ndarray) -> np.ndarray:
    """탈락 모델의 0.0 가중치를 보존하면서 양수 생존 가중치의 합이 정확히 1.0이 되도록 정규화합니다."""
    # [설계 의도] 절삭된 항목에 부동소수점 잔여값이 남지 않도록 양수 마스크에만 정규화를 수행함
    positive_mask: np.ndarray = weight_vector > 0.0
    positive_sum: float = float(np.sum(weight_vector[positive_mask]))
    if positive_sum <= 0.0:
        error_message: str = "Cannot normalize weight vector with non-positive sum."
        logger.error(error_message)
        raise ValueError(error_message)

    normalized_vector: np.ndarray = np.zeros_like(weight_vector, dtype=np.float64)
    normalized_vector[positive_mask] = (
        weight_vector[positive_mask] / positive_sum
    )
    return normalized_vector


def _compute_candidate_performance(
    weight_vector: np.ndarray,
    prediction_matrix: np.ndarray,
    y_oof_values: np.ndarray,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
) -> Dict[str, Any]:
    """가중 결합된 OOF 예측 벡터로부터 경량 L1·L2 목적 지표 기반 composite_score와 signal_sharpe를 산출합니다."""
    # [설계 의도] 최적화 루프와 동일한 경량 원자 지표만을 직결하여 평가 계층 결합 없이 채점 일관성을 유지함
    combined_predictions: np.ndarray = prediction_matrix @ weight_vector

    mda_value: float = float(metrics.mda(y_oof_values, combined_predictions))
    rank_ic_value: float = float(
        metrics.rank_ic(
            y_oof_values,
            combined_predictions,
            holding_period=forecast_horizon,
        )
    )
    icir_value: float = float(
        metrics.icir(
            y_oof_values,
            combined_predictions,
            holding_period=forecast_horizon,
        )
    )
    signal_sharpe_value: float = float(
        metrics.signal_sharpe(
            y_oof_values,
            combined_predictions,
            forecast_horizon,
            ANNUAL_TRADING_DAYS,
        )
    )
    if not np.isfinite(signal_sharpe_value):
        signal_sharpe_value = 0.0

    trial_metrics: Dict[str, float] = {
        "mda": 0.0 if not np.isfinite(mda_value) else mda_value,
        "rank_ic": 0.0 if not np.isfinite(rank_ic_value) else rank_ic_value,
        "icir": 0.0 if not np.isfinite(icir_value) else icir_value,
    }
    composite_score_value: float = float(
        get_trial_score(
            trial_metrics,
            weights=metric_weights,
            target_std=target_std,
        )
    )
    if not np.isfinite(composite_score_value):
        composite_score_value = float("-inf")

    return {
        "predictions": combined_predictions,
        "composite_score": composite_score_value,
        "signal_sharpe": signal_sharpe_value,
        "metrics": trial_metrics,
    }


def _evaluate_pruning_candidate(
    candidate_weight_vector: np.ndarray,
    prediction_matrix: np.ndarray,
    y_oof_values: np.ndarray,
    accumulated_trial_sharpes: List[float],
    bootstrap_splits: Dict[str, Any],
    cached_baseline_oob_scores: Optional[np.ndarray],
    uniform_baseline_predictions: Optional[np.ndarray],
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
    is_score_eligible: bool = True,
    precomputed_performance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """가지치기 후보 가중치의 점수를 산출하고 누적 샤프 갱신 후 점수·DSR 통과 후보만 부트스트랩 검증을 수행합니다."""
    # [설계 의도] 사전 산출된 성능 결과가 있으면 중복 지표 연산을 방지하고, 채택 여부와 무관하게 누적 샤프에 먼저 적재함
    performance: Dict[str, Any] = (
        precomputed_performance
        if precomputed_performance is not None
        else _compute_candidate_performance(
            weight_vector=candidate_weight_vector,
            prediction_matrix=prediction_matrix,
            y_oof_values=y_oof_values,
            forecast_horizon=forecast_horizon,
            metric_weights=metric_weights,
            target_std=target_std,
        )
    )
    candidate_predictions: np.ndarray = performance["predictions"]
    candidate_score: float = float(performance["composite_score"])
    candidate_sharpe: float = float(performance["signal_sharpe"])

    accumulated_trial_sharpes.append(candidate_sharpe)

    dsr_report: Dict[str, Any] = evaluate_oof_dsr_overfit(
        y_true=y_oof_values,
        y_pred=candidate_predictions,
        trial_sharpes=accumulated_trial_sharpes,
        forecast_horizon=forecast_horizon,
        min_dsr_probability=min_dsr_probability,
    )
    dsr_is_overfit: bool = bool(dsr_report["is_overfit"])

    # [설계 의도] 점수 보존 자격과 경량 OOF DSR을 모두 충족한 후보에만 블록 부트스트랩을 호출하고,
    # 탐색 단계에서 미산출(None)된 기준선 OOB 점수는 최초 부트스트랩 도달 시점에 지연 산출·캐싱함
    should_evaluate_bootstrap: bool = bool(
        is_score_eligible and (not dsr_is_overfit)
    )
    resolved_baseline_oob: Optional[np.ndarray] = cached_baseline_oob_scores
    bootstrap_is_overfit: bool = False
    mean_oob_score: float = float("nan")
    mean_generalization_gap: float = float("nan")
    oob_loss_ratio: float = float("nan")

    if should_evaluate_bootstrap:
        bootstrap_report: Dict[str, Any] = evaluate_bootstrap_overfit(
            y_true=y_oof_values,
            candidate_predictions=candidate_predictions,
            baseline_predictions=(
                uniform_baseline_predictions
                if cached_baseline_oob_scores is None
                else None
            ),
            bootstrap_splits=bootstrap_splits,
            baseline_oob_scores=cached_baseline_oob_scores,
            forecast_horizon=forecast_horizon,
            max_generalization_gap=max_generalization_gap,
            max_oob_loss_ratio=max_oob_loss_ratio,
            metric_weights=metric_weights,
            target_std=target_std,
            random_state=random_state,
            allow_short_circuit=True,
            skip_split_validation=True,
        )
        if cached_baseline_oob_scores is None:
            resolved_baseline_oob = bootstrap_report["baseline_oob_scores"]
        bootstrap_is_overfit = bool(bootstrap_report["is_overfit"])
        mean_oob_score = float(bootstrap_report["mean_oob_score"])
        mean_generalization_gap = float(
            bootstrap_report["mean_generalization_gap"]
        )
        oob_loss_ratio = float(bootstrap_report["oob_loss_ratio"])

    is_overfit: bool = bool(dsr_is_overfit or bootstrap_is_overfit)

    return {
        "composite_score": candidate_score,
        "signal_sharpe": candidate_sharpe,
        "dsr_is_overfit": dsr_is_overfit,
        "dsr_probability": float(dsr_report["dsr_probability"]),
        "bootstrap_evaluated": should_evaluate_bootstrap,
        "bootstrap_is_overfit": bootstrap_is_overfit,
        "mean_oob_score": mean_oob_score,
        "mean_generalization_gap": mean_generalization_gap,
        "oob_loss_ratio": oob_loss_ratio,
        "is_overfit": is_overfit,
        "baseline_oob_scores": resolved_baseline_oob,
    }


def _is_within_score_drop_tolerance(
    candidate_score: float,
    reference_score: float,
    score_drop_tolerance: float = DEFAULT_SCORE_DROP_TOLERANCE,
) -> bool:
    """후보 점수가 기준 점수 대비 허용 하락 폭 이내인지 부동소수점 오차를 보정하여 판정합니다."""
    # [설계 의도] tolerance가 0.0일 때는 엄밀한 비열화를 요구하고 양수일 때만 이진 부동소수점 표현 오차를 보정함
    effective_tolerance: float = float(score_drop_tolerance) * (
        1.0 + SIMPLEX_SUM_TOLERANCE
    )
    return bool((reference_score - candidate_score) <= effective_tolerance)


def _prune_below_weight_threshold(
    model_names: Sequence[str],
    current_weight_vector: np.ndarray,
    current_score: float,
    pre_pruning_score: float,
    prediction_matrix: np.ndarray,
    y_oof_values: np.ndarray,
    accumulated_trial_sharpes: List[float],
    bootstrap_splits: Dict[str, Any],
    cached_baseline_oob_scores: Optional[np.ndarray],
    uniform_baseline_predictions: Optional[np.ndarray],
    min_surviving_models: int = MIN_ENSEMBLE_MODELS,
    min_weight_threshold: float = DEFAULT_MIN_WEIGHT_THRESHOLD,
    score_drop_tolerance: float = DEFAULT_SCORE_DROP_TOLERANCE,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[np.ndarray, float, Optional[np.ndarray], Dict[str, Any]]:
    """최소 생존 모델 수를 보장하며 임계치 미만의 미세 노이즈 가중치를 일괄 절삭하고 채택 여부를 판정합니다."""
    active_indices: List[int] = [
        model_index
        for model_index, weight in enumerate(current_weight_vector)
        if float(weight) > 0.0
    ]
    max_removable_count: int = len(active_indices) - min_surviving_models

    # [설계 의도] 절삭 임계치가 0이거나 최소 생존 수 제약으로 제거 여력이 없는 경우 불필요한 검증 시행을 생략함
    sub_threshold_indices: List[int] = [
        model_index
        for model_index in active_indices
        if float(current_weight_vector[model_index]) < float(min_weight_threshold)
    ]
    if max_removable_count <= 0 or len(sub_threshold_indices) == 0:
        skipped_summary: Dict[str, Any] = {
            "attempted": False,
            "accepted": False,
            "truncated_models": (),
            "candidate_composite_score": current_score,
            "bootstrap_evaluated": False,
            "is_overfit": False,
        }
        return (
            current_weight_vector.copy(),
            current_score,
            cached_baseline_oob_scores,
            skipped_summary,
        )

    # [설계 의도] 임계치 미만 모델이 과다할 경우 가장 작은 가중치부터 최대 허용 개수만 절삭해 최소 생존 하한을 보호함
    ordered_sub_threshold: List[int] = sorted(
        sub_threshold_indices,
        key=lambda model_index: (
            float(current_weight_vector[model_index]),
            -model_index,
        ),
    )
    selected_truncation_indices: List[int] = ordered_sub_threshold[
        :max_removable_count
    ]

    candidate_raw_vector: np.ndarray = current_weight_vector.copy()
    candidate_raw_vector[selected_truncation_indices] = 0.0
    candidate_weight_vector: np.ndarray = _normalize_weight_vector(
        weight_vector=candidate_raw_vector
    )

    # [설계 의도] 부트스트랩 호출 전 경량 복합 점수를 선행 산출하여 허용 하락폭 이탈 후보의 고비용 검증을 단락함
    candidate_performance: Dict[str, Any] = _compute_candidate_performance(
        weight_vector=candidate_weight_vector,
        prediction_matrix=prediction_matrix,
        y_oof_values=y_oof_values,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
    )
    candidate_score: float = float(candidate_performance["composite_score"])
    is_score_eligible: bool = bool(
        _is_within_score_drop_tolerance(
            candidate_score=candidate_score,
            reference_score=current_score,
            score_drop_tolerance=score_drop_tolerance,
        )
        and _is_within_score_drop_tolerance(
            candidate_score=candidate_score,
            reference_score=pre_pruning_score,
            score_drop_tolerance=score_drop_tolerance,
        )
    )

    candidate_report: Dict[str, Any] = _evaluate_pruning_candidate(
        candidate_weight_vector=candidate_weight_vector,
        prediction_matrix=prediction_matrix,
        y_oof_values=y_oof_values,
        accumulated_trial_sharpes=accumulated_trial_sharpes,
        bootstrap_splits=bootstrap_splits,
        cached_baseline_oob_scores=cached_baseline_oob_scores,
        uniform_baseline_predictions=uniform_baseline_predictions,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
        min_dsr_probability=min_dsr_probability,
        max_generalization_gap=max_generalization_gap,
        max_oob_loss_ratio=max_oob_loss_ratio,
        random_state=random_state,
        is_score_eligible=is_score_eligible,
        precomputed_performance=candidate_performance,
    )
    updated_baseline_oob: Optional[np.ndarray] = candidate_report[
        "baseline_oob_scores"
    ]
    is_overfit: bool = bool(candidate_report["is_overfit"])
    is_accepted: bool = bool(is_score_eligible and (not is_overfit))

    truncated_names: Tuple[str, ...] = tuple(
        model_names[model_index]
        for model_index in sorted(selected_truncation_indices)
    )
    stage_summary: Dict[str, Any] = {
        "attempted": True,
        "accepted": is_accepted,
        "truncated_models": truncated_names if is_accepted else (),
        "attempted_models": truncated_names,
        "candidate_composite_score": candidate_score,
        "dsr_is_overfit": bool(candidate_report["dsr_is_overfit"]),
        "dsr_probability": float(candidate_report["dsr_probability"]),
        "bootstrap_evaluated": bool(candidate_report["bootstrap_evaluated"]),
        "bootstrap_is_overfit": bool(candidate_report["bootstrap_is_overfit"]),
        "is_overfit": is_overfit,
    }

    if is_accepted:
        return (
            candidate_weight_vector,
            candidate_score,
            updated_baseline_oob,
            stage_summary,
        )
    return (
        current_weight_vector.copy(),
        current_score,
        updated_baseline_oob,
        stage_summary,
    )


def _run_backward_elimination(
    model_names: Sequence[str],
    current_weight_vector: np.ndarray,
    current_score: float,
    pre_pruning_score: float,
    prediction_matrix: np.ndarray,
    y_oof_values: np.ndarray,
    accumulated_trial_sharpes: List[float],
    bootstrap_splits: Dict[str, Any],
    cached_baseline_oob_scores: Optional[np.ndarray],
    uniform_baseline_predictions: Optional[np.ndarray],
    min_surviving_models: int = MIN_ENSEMBLE_MODELS,
    score_drop_tolerance: float = DEFAULT_SCORE_DROP_TOLERANCE,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[np.ndarray, float, Tuple[Dict[str, Any], ...]]:
    """최소 생존 모델 수 하한까지 비과적합 조건과 점수 보존 기준을 충족하는 후진 소거를 반복 수행합니다."""
    working_weight_vector: np.ndarray = current_weight_vector.copy()
    working_score: float = float(current_score)
    working_baseline_oob: Optional[np.ndarray] = cached_baseline_oob_scores
    elimination_history: List[Dict[str, Any]] = []
    round_number: int = 0

    while True:
        active_indices: List[int] = [
            model_index
            for model_index, weight in enumerate(working_weight_vector)
            if float(weight) > 0.0
        ]
        if len(active_indices) <= min_surviving_models:
            break

        round_number += 1
        # [설계 의도] 가중치가 작은 모델부터 결정론적 순서로 평가하여 누적 샤프 이력의 재현성을 보장함
        ordered_removal_indices: List[int] = sorted(
            active_indices,
            key=lambda model_index: (
                float(working_weight_vector[model_index]),
                model_index,
            ),
        )

        best_removal_index: Optional[int] = None
        best_candidate_vector: Optional[np.ndarray] = None
        best_candidate_report: Optional[Dict[str, Any]] = None

        for removal_index in ordered_removal_indices:
            candidate_raw_vector: np.ndarray = working_weight_vector.copy()
            candidate_raw_vector[removal_index] = 0.0
            candidate_weight_vector: np.ndarray = _normalize_weight_vector(
                weight_vector=candidate_raw_vector
            )

            # [설계 의도] 허용 하락폭과 현재 라운드 최고 통과 점수(best_score_so_far) 경신 가능성을 선행 판정하여 불필요한 부트스트랩을 단락함
            candidate_performance: Dict[str, Any] = (
                _compute_candidate_performance(
                    weight_vector=candidate_weight_vector,
                    prediction_matrix=prediction_matrix,
                    y_oof_values=y_oof_values,
                    forecast_horizon=forecast_horizon,
                    metric_weights=metric_weights,
                    target_std=target_std,
                )
            )
            candidate_score: float = float(
                candidate_performance["composite_score"]
            )
            is_within_tolerance: bool = bool(
                _is_within_score_drop_tolerance(
                    candidate_score=candidate_score,
                    reference_score=working_score,
                    score_drop_tolerance=score_drop_tolerance,
                )
                and _is_within_score_drop_tolerance(
                    candidate_score=candidate_score,
                    reference_score=pre_pruning_score,
                    score_drop_tolerance=score_drop_tolerance,
                )
            )

            is_superior_to_round_best: bool = True
            if best_candidate_report is not None and best_removal_index is not None:
                best_score_so_far: float = float(
                    best_candidate_report["composite_score"]
                )
                is_superior_to_round_best = bool(
                    candidate_score > best_score_so_far + SIMPLEX_SUM_TOLERANCE
                    or (
                        abs(candidate_score - best_score_so_far)
                        <= SIMPLEX_SUM_TOLERANCE
                        and float(working_weight_vector[removal_index])
                        < float(working_weight_vector[best_removal_index])
                    )
                )

            is_score_eligible: bool = bool(
                is_within_tolerance and is_superior_to_round_best
            )

            candidate_report: Dict[str, Any] = _evaluate_pruning_candidate(
                candidate_weight_vector=candidate_weight_vector,
                prediction_matrix=prediction_matrix,
                y_oof_values=y_oof_values,
                accumulated_trial_sharpes=accumulated_trial_sharpes,
                bootstrap_splits=bootstrap_splits,
                cached_baseline_oob_scores=working_baseline_oob,
                uniform_baseline_predictions=uniform_baseline_predictions,
                forecast_horizon=forecast_horizon,
                metric_weights=metric_weights,
                target_std=target_std,
                min_dsr_probability=min_dsr_probability,
                max_generalization_gap=max_generalization_gap,
                max_oob_loss_ratio=max_oob_loss_ratio,
                random_state=random_state,
                is_score_eligible=is_score_eligible,
                precomputed_performance=candidate_performance,
            )
            working_baseline_oob = candidate_report["baseline_oob_scores"]

            # [설계 의도] 사전 점수 자격(허용 하락폭·라운드 최고점 경신)과 이중 비과적합을 모두 통과한 경우에만 최우수 소거 후보를 갱신함
            if not is_score_eligible or bool(candidate_report["is_overfit"]):
                continue

            best_removal_index = removal_index
            best_candidate_vector = candidate_weight_vector
            best_candidate_report = candidate_report

        if (
            best_removal_index is None
            or best_candidate_vector is None
            or best_candidate_report is None
        ):
            break

        previous_score: float = working_score
        removed_weight: float = float(working_weight_vector[best_removal_index])
        working_weight_vector = best_candidate_vector
        working_score = float(best_candidate_report["composite_score"])

        elimination_history.append(
            {
                "round": round_number,
                "removed_model": str(model_names[best_removal_index]),
                "removed_weight": removed_weight,
                "previous_composite_score": previous_score,
                "composite_score": working_score,
                "signal_sharpe": float(best_candidate_report["signal_sharpe"]),
                "dsr_probability": float(
                    best_candidate_report["dsr_probability"]
                ),
                "mean_oob_score": float(best_candidate_report["mean_oob_score"]),
                "remaining_active_models": len(active_indices) - 1,
            }
        )

    return working_weight_vector, working_score, tuple(elimination_history)