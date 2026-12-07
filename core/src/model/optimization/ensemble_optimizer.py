"""
[모듈 목적 및 상세 설명]
사전 최적화된 8종(또는 임의의 M >= 2종) 이기종 단일 모델들의 Out-of-Fold(OOF) 예측 행렬을 입력받아
초기 균등 가중치 기준선 수립, 비미분 목적함수(`get_trial_score`) 대응 확률 단체 반복 탐색,
이중 과적합 가드레일(OOF DSR 다중검정 보정 및 Purged 블록 부트스트랩 일반화 검증),
그리고 사후 가지치기(`prune_ensemble_weights`)를 순차 총괄하여 최종 정예 가중치 패키지를 도출하는
앙상블 최적화 오케스트레이션 모듈입니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: 사전 최적화된 단일 모델 매핑(`base_models`), OOF 예측 행렬(`oof_predictions`),
   OOF 타깃 시계열(`y_oof`) 및 탐색·과적합·가지치기 제어 파라미터.
2. Validation & Uniform Initialization (`_validate_optimization_inputs` -> `build_uniform_ensemble`):
   데이터·스키마 무결성 검증 후 원본 변조가 격리된 1/M 초기 균등 조합 패키지 생성.
3. Bootstrap Split & Baseline Scoring (`generate_block_bootstrap_splits` -> `_evaluate_candidate_performance`):
   누수 차단 블록 부트스트랩 분할을 1회 고정하고 초기 균등 기준선 점수 및 샤프 지수 산출.
4. Iterative Simplex Search (`_search_optimal_weights`):
   집중/균등 디리클레 샘플링(`_propose_candidate_weights`), 경량 지표 평가(`_evaluate_candidate_performance`),
   OOF DSR(`evaluate_oof_dsr_overfit`) 및 부트스트랩(`evaluate_bootstrap_overfit`) 검증을 반복 수행.
5. Post-Hoc Pruning (`prune_ensemble_weights`): 미세 가중치 절삭 및 후진 소거로 최종 정예 가중치 확정 후
   결과 및 감사 메타데이터 패키지(`Dict[str, Any]`) 반환.

주요 기능:
- [Derivative-Free Simplex Optimization] 기울기가 소실되는 부호(`mda`)·순위(`rank_ic`, `icir`) 목적함수를 위한
  전역 균등 디리클레 탐색과 유효 최고점 중심 집중 디리클레 국소 탐색의 적응형 결합.
- [Strict Dual Overfit Rejection] 다중 시행 선택 편향(DSR) 또는 미학습 구간 열화(Purged OOB) 감지 시 고점 갱신 즉시 기각.
- [Leakage-Free Isolation] 평가 전용 모듈(`evaluator.py`) 및 Holdout 테스트 데이터를 완전 배제한 순수 OOF 최적화 수행.

Usage:
    from src.model.optimization.ensemble_optimizer import optimize_ensemble

    optimization_package = optimize_ensemble(
        base_models=optimized_single_models,
        oof_predictions=oof_prediction_frame,
        y_oof=y_oof_series,
    )
"""

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.model.evaluation import metrics
from src.model.evaluation.composite_score import get_trial_score
from src.model.evaluation.criteria import Weights
from src.dataset.block_bootstrap import (
    DEFAULT_RANDOM_STATE,
    generate_block_bootstrap_splits,
)
from src.model.core.ensemble.ensemble_builder import (
    MIN_ENSEMBLE_MODELS,
    SIMPLEX_SUM_TOLERANCE,
    build_uniform_ensemble,
)
from src.model.optimization.ensemble_pruner import (
    DEFAULT_MIN_WEIGHT_THRESHOLD,
    DEFAULT_SCORE_DROP_TOLERANCE,
    prune_ensemble_weights,
)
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

# Ensemble Weight Search Control Constants
DEFAULT_MAX_ITERATIONS: int = 100  # 가중치 최적화 최대 허용 반복 횟수
DEFAULT_EARLY_STOPPING_PATIENCE: int = 20  # 유효 최고점 달성 이후 허용할 연속 미갱신 시행 횟수
DEFAULT_LOCAL_SEARCH_RATIO: float = 0.70  # 유효 최고 가중치 확보 이후 국소 집중 탐색을 수행할 확률
DEFAULT_DIRICHLET_CONCENTRATION: float = 15.0  # 국소 탐색 시 최고 가중치 벡터에 곱해지는 디리클레 집중도 계수


# ==============================================================================
# [Public API Functions]
# ==============================================================================
def optimize_ensemble(
    base_models: Mapping[str, Any],
    oof_predictions: pd.DataFrame,
    y_oof: pd.Series,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    early_stopping_patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
    local_search_ratio: float = DEFAULT_LOCAL_SEARCH_RATIO,
    dirichlet_concentration: float = DEFAULT_DIRICHLET_CONCENTRATION,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    min_surviving_models: int = MIN_ENSEMBLE_MODELS,
    min_weight_threshold: float = DEFAULT_MIN_WEIGHT_THRESHOLD,
    score_drop_tolerance: float = DEFAULT_SCORE_DROP_TOLERANCE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """초기 균등 조합 생성, 이중 과적합 검증 기반 가중치 탐색, 사후 가지치기를 순차 총괄하여 최종 가중치 패키지를 반환합니다.

    비미분 목적함수(`get_trial_score`)의 기울기 소실 문제를 해결하기 위해 확률 단체(Probability Simplex) 상에서
    전역·국소 디리클레 탐색을 수행하며, 매 시행의 후보 가중치에 대해 OOF DSR 다중검정 보정과 Purged 블록 부트스트랩
    일반화 검증을 동시 적용한 뒤 미세 가중치 절삭 및 후진 소거를 거쳐 비과적합 정예 앙상블 가중치를 확정합니다.

    Args:
        base_models (Mapping[str, Any]): 사전 최적화된 단일 모델 식별자와 모델 객체 매핑(최소 `MIN_ENSEMBLE_MODELS`개).
        oof_predictions (pd.DataFrame): 단일 모델별 OOF 예측 행렬, shape `(N, M)`. 열 집합이 `base_models` 키와 일치해야 합니다.
        y_oof (pd.Series): 실현 OOF 타깃 수익률 시계열, shape `(N,)`. 인덱스가 `oof_predictions`와 일치해야 합니다.
        forecast_horizon (int): 타깃 수익률 예측 호라이즌 영업일 수(`h`). 기본값은 `DEFAULT_FORECAST_HORIZON`(20).
        metric_weights (Optional[Weights]): `get_trial_score` 산출에 사용할 계층별 지표 가중치 설정 객체.
        target_std (float): `get_trial_score`에 전달할 타깃 표준편차 척도(`> 0.0`). 기본값은 `1.0`.
        max_iterations (int): 가중치 탐색 최대 허용 반복 횟수(`>= 1`). 기본값은 `DEFAULT_MAX_ITERATIONS`(100).
        early_stopping_patience (int): 유효 최고점 달성 후 조기 종료까지 허용할 연속 미갱신 횟수(`>= 1`).
            기본값은 `DEFAULT_EARLY_STOPPING_PATIENCE`(20).
        local_search_ratio (float): 유효 최고점 확보 이후 집중 디리클레 국소 탐색을 수행할 확률 `[0.0, 1.0]`.
            기본값은 `DEFAULT_LOCAL_SEARCH_RATIO`(0.70).
        dirichlet_concentration (float): 국소 탐색 시 최고 가중치 벡터에 곱해지는 집중도 계수(`> 0.0`).
            기본값은 `DEFAULT_DIRICHLET_CONCENTRATION`(15.0).
        min_dsr_probability (float): OOF DSR 비과적합 판정 최소 확률 임계치 `(0.0, 1.0)`.
            기본값은 `DEFAULT_MIN_DSR_PROBABILITY`(0.80).
        max_generalization_gap (float): 부트스트랩 허용 최대 평균 일반화 열화폭(`>= 0.0`).
            기본값은 `DEFAULT_MAX_GENERALIZATION_GAP`(0.15).
        max_oob_loss_ratio (float): 초기 균등 기준선 대비 Purged OOB 열위 허용 최대 분할 비율 `[0.0, 1.0]`.
            기본값은 `DEFAULT_MAX_OOB_LOSS_RATIO`(0.45).
        min_surviving_models (int): 사후 가지치기 후 유지할 최소 생존 모델 수. 기본값은 `MIN_ENSEMBLE_MODELS`(2).
        min_weight_threshold (float): 미세 노이즈 가중치 일괄 절삭 기준 `[0.0, 1.0)`.
            기본값은 `DEFAULT_MIN_WEIGHT_THRESHOLD`(0.02).
        score_drop_tolerance (float): 가지치기 채택 시 허용할 최대 `composite_score` 하락 폭(`>= 0.0`).
            기본값은 `DEFAULT_SCORE_DROP_TOLERANCE`(0.0).
        random_state (int): 디리클레 샘플링 및 부트스트랩 분할 재현성을 위한 난수 시드.
            기본값은 `DEFAULT_RANDOM_STATE`(42).

    Returns:
        Dict[str, Any]: 최종 확정된 가중 앙상블 조합 및 전 과정 감사 패키지 딕셔너리.
            - "base_models" (Dict[str, Any]): 얕은 복사로 원본 변조가 차단된 단일 모델 매핑.
            - "optimal_weights" (Dict[str, float]): 사후 가지치기 및 재정규화가 완료된 최종 가중치 맵.
            - "initial_weights" (Dict[str, float]): 초기 1/M 균등 배분 가중치 맵.
            - "active_models" (Tuple[str, ...]): 최종 양수 가중치로 생존한 정예 모델명 튜플.
            - "dropped_models" (Tuple[str, ...]): 가지치기로 배제(`0.0`)된 탈락 모델명 튜플.
            - "best_composite_score" (float): 최종 확정된 가중치 조합의 OOF `composite_score`.
            - "baseline_composite_score" (float): 초기 균등 가중치 기준선의 OOF `composite_score`.
            - "pre_pruning_weights" (Dict[str, float]): 반복 탐색 직후 가지치기 진입 전 최적 가중치 맵.
            - "trial_history" (Tuple[Dict[str, Any], ...]): 매 탐색 반복의 가중치·점수·과적합 판정 이력 튜플.
            - "pruning_summary" (Dict[str, Any]): 미세 절삭 및 후진 소거 단계별 상세 감사 요약.
            - "metadata" (Dict[str, Any]): 실행 반복 수, 종료 사유, 최고점 달성 시행 등 실행 메타데이터.

    Raises:
        TypeError: `base_models`, `oof_predictions`, `y_oof` 또는 `random_state`의 입력 타입이
            유효하지 않은 경우.
        ValueError: 모델 키와 `oof_predictions` 열 불일치, 인덱스 불일치, 결측·무한대 포함,
            최소 유효 표본 수 미달 또는 반복·인내·임계치 파라미터가 유효 범위를 벗어난 경우.
    """
    # [설계 의도] 1. 최적화 파이프라인 진입 시점에 모델·예측 행렬·타깃 정합성 및 제어 파라미터 범위를 선제 검증함
    _validate_optimization_inputs(
        base_models=base_models,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        forecast_horizon=forecast_horizon,
        target_std=target_std,
        max_iterations=max_iterations,
        early_stopping_patience=early_stopping_patience,
        local_search_ratio=local_search_ratio,
        dirichlet_concentration=dirichlet_concentration,
        min_dsr_probability=min_dsr_probability,
        max_generalization_gap=max_generalization_gap,
        max_oob_loss_ratio=max_oob_loss_ratio,
        min_surviving_models=min_surviving_models,
        min_weight_threshold=min_weight_threshold,
        score_drop_tolerance=score_drop_tolerance,
        random_state=random_state,
    )

    # [설계 의도] 2. 추론 래퍼 없이 원본 변조가 격리된 1/M 초기 균등 가중치 조합 패키지를 생성함
    uniform_ensemble: Dict[str, Any] = build_uniform_ensemble(
        base_models=base_models
    )
    model_names: Tuple[str, ...] = uniform_ensemble["model_names"]
    uniform_weight_vector: np.ndarray = uniform_ensemble["weight_vector"]

    aligned_prediction_matrix: np.ndarray = oof_predictions.loc[
        :, list(model_names)
    ].to_numpy(dtype=np.float64, copy=True)
    y_oof_values: np.ndarray = y_oof.to_numpy(dtype=np.float64, copy=True)

    # [설계 의도] 3. 전체 탐색 및 사후 가지치기 전 과정에서 동일하게 재사용할 블록 부트스트랩 분할을 1회 생성함
    required_min_oob_samples: int = max(
        MIN_OOB_METRICS_SAMPLES, forecast_horizon * 2
    )
    bootstrap_splits: Dict[str, Any] = generate_block_bootstrap_splits(
        n_observations=int(y_oof_values.shape[0]),
        forecast_horizon=forecast_horizon,
        min_oob_observations=required_min_oob_samples,
        random_state=random_state,
    )

    # [설계 의도] 4. 초기 균등 가중 조합의 기준선 composite_score와 signal_sharpe를 산출함
    baseline_evaluation: Dict[str, Any] = _evaluate_candidate_performance(
        weight_vector=uniform_weight_vector,
        prediction_matrix=aligned_prediction_matrix,
        y_oof_values=y_oof_values,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
    )
    baseline_composite_score: float = float(
        baseline_evaluation["composite_score"]
    )
    baseline_signal_sharpe: float = float(baseline_evaluation["signal_sharpe"])
    baseline_predictions: np.ndarray = baseline_evaluation["predictions"]

    # [설계 의도] 5. 이중 과적합 검증(DSR + Purged Bootstrap) 및 조기 종료 조건 하에 최적 가중치를 반복 탐색함
    search_summary: Dict[str, Any] = _search_optimal_weights(
        model_names=model_names,
        initial_weight_vector=uniform_weight_vector,
        prediction_matrix=aligned_prediction_matrix,
        y_oof_values=y_oof_values,
        baseline_predictions=baseline_predictions,
        baseline_score=baseline_composite_score,
        baseline_sharpe=baseline_signal_sharpe,
        bootstrap_splits=bootstrap_splits,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
        max_iterations=max_iterations,
        early_stopping_patience=early_stopping_patience,
        local_search_ratio=local_search_ratio,
        dirichlet_concentration=dirichlet_concentration,
        min_dsr_probability=min_dsr_probability,
        max_generalization_gap=max_generalization_gap,
        max_oob_loss_ratio=max_oob_loss_ratio,
        random_state=random_state,
    )
    pre_pruning_weights: Dict[str, float] = dict(search_summary["best_weights"])

    # [설계 의도] 6. 탐색 완료 가중치와 캐싱된 샤프 이력·기준선 OOB 점수를 전달해 사후 가지치기를 수행함
    pruning_summary: Dict[str, Any] = prune_ensemble_weights(
        optimal_weights=pre_pruning_weights,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        trial_sharpes=search_summary["accumulated_trial_sharpes"],
        bootstrap_splits=bootstrap_splits,
        baseline_oob_scores=search_summary["baseline_oob_scores"],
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

    optimization_metadata: Dict[str, Any] = {
        "executed_iterations": int(search_summary["executed_iterations"]),
        "max_iterations": int(max_iterations),
        "early_stopping_patience": int(early_stopping_patience),
        "termination_reason": str(search_summary["termination_reason"]),
        "has_valid_improvement": bool(search_summary["has_valid_improvement"]),
        "best_iteration": int(search_summary["best_iteration"]),
        "pre_pruning_composite_score": float(
            search_summary["best_composite_score"]
        ),
        "total_evaluated_trials": len(pruning_summary["updated_trial_sharpes"]),
        "forecast_horizon": int(forecast_horizon),
        "random_state": int(random_state),
    }

    logger.info(
        "Ensemble optimization finished (%s): iterations=%d, baseline=%.6f, final=%.6f, active=%d/%d.",
        optimization_metadata["termination_reason"],
        optimization_metadata["executed_iterations"],
        baseline_composite_score,
        float(pruning_summary["final_composite_score"]),
        len(pruning_summary["active_models"]),
        uniform_ensemble["n_models"],
    )

    return {
        "base_models": dict(uniform_ensemble["base_models"]),
        "optimal_weights": dict(pruning_summary["pruned_weights"]),
        "initial_weights": dict(uniform_ensemble["weights"]),
        "active_models": pruning_summary["active_models"],
        "dropped_models": pruning_summary["dropped_models"],
        "best_composite_score": float(pruning_summary["final_composite_score"]),
        "baseline_composite_score": baseline_composite_score,
        "pre_pruning_weights": pre_pruning_weights,
        "trial_history": search_summary["trial_history"],
        "pruning_summary": pruning_summary,
        "metadata": optimization_metadata,
    }


# ==============================================================================
# [Internal Helper Functions]
# ==============================================================================
def _validate_optimization_inputs(
    base_models: Mapping[str, Any],
    oof_predictions: pd.DataFrame,
    y_oof: pd.Series,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    target_std: float = 1.0,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    early_stopping_patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
    local_search_ratio: float = DEFAULT_LOCAL_SEARCH_RATIO,
    dirichlet_concentration: float = DEFAULT_DIRICHLET_CONCENTRATION,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    min_surviving_models: int = MIN_ENSEMBLE_MODELS,
    min_weight_threshold: float = DEFAULT_MIN_WEIGHT_THRESHOLD,
    score_drop_tolerance: float = DEFAULT_SCORE_DROP_TOLERANCE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> None:
    """단일 모델 매핑, OOF 예측 행렬, 타깃 시계열의 인덱스·결측 정합성 및 반복 제어 파라미터 범위를 검증합니다."""
    # [설계 의도] 단일 모델 컬렉션의 매핑 프로토콜 준수 여부, 최소 결합 개수 및 식별자·인스턴스 무결성을 검증함
    if not isinstance(base_models, Mapping):
        error_message: str = (
            f"base_models must be a Mapping, got {type(base_models).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    model_count: int = len(base_models)
    if model_count < MIN_ENSEMBLE_MODELS:
        error_message = (
            f"base_models must contain at least {MIN_ENSEMBLE_MODELS} models, "
            f"got {model_count}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    for model_name, model_instance in base_models.items():
        if not isinstance(model_name, str) or not model_name.strip():
            error_message = (
                f"All model keys in base_models must be non-empty strings, got {model_name!r}."
            )
            logger.error(error_message)
            raise ValueError(error_message)
        if model_instance is None:
            error_message = (
                f"Model instance for '{model_name}' must not be None."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    # [설계 의도] 반복·인내 파라미터가 1 미만인 비정상 설정과 디리클레·과적합·가지치기 제어 상수의 범위 이탈을 차단함
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        error_message = (
            "max_iterations must be an integer >= 1 "
            f"(default={DEFAULT_MAX_ITERATIONS}), got {max_iterations!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(early_stopping_patience, bool)
        or not isinstance(early_stopping_patience, int)
        or early_stopping_patience < 1
    ):
        error_message = (
            "early_stopping_patience must be an integer >= 1 "
            f"(default={DEFAULT_EARLY_STOPPING_PATIENCE}), got {early_stopping_patience!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(local_search_ratio, bool)
        or not isinstance(local_search_ratio, (int, float))
        or not np.isfinite(float(local_search_ratio))
        or not (0.0 <= float(local_search_ratio) <= 1.0)
    ):
        error_message = (
            "local_search_ratio must be a finite float in [0.0, 1.0] "
            f"(default={DEFAULT_LOCAL_SEARCH_RATIO}), got {local_search_ratio!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(dirichlet_concentration, bool)
        or not isinstance(dirichlet_concentration, (int, float))
        or not np.isfinite(float(dirichlet_concentration))
        or float(dirichlet_concentration) <= 0.0
    ):
        error_message = (
            "dirichlet_concentration must be a positive finite float "
            f"(default={DEFAULT_DIRICHLET_CONCENTRATION}), got {dirichlet_concentration!r}."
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

    if (
        isinstance(min_weight_threshold, bool)
        or not isinstance(min_weight_threshold, (int, float))
        or not np.isfinite(float(min_weight_threshold))
        or not (0.0 <= float(min_weight_threshold) < 1.0)
    ):
        error_message = (
            f"min_weight_threshold must be in [0.0, 1.0), got {min_weight_threshold!r}."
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
            f"score_drop_tolerance must be >= 0.0, got {score_drop_tolerance!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        error_message = f"random_state must be an integer, got {random_state!r}."
        logger.error(error_message)
        raise TypeError(error_message)

    # [설계 의도] OOF 예측 행렬과 타깃 시계열의 타입, 열·인덱스 일치성, 결측/무한대 부재 및 최소 표본 길이를 검증함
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

    expected_model_keys: Set[str] = set(base_models.keys())
    actual_prediction_columns: Set[str] = set(oof_predictions.columns)
    if expected_model_keys != actual_prediction_columns:
        error_message = (
            "base_models keys and oof_predictions columns must match exactly: "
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


def _propose_candidate_weights(
    random_generator: np.random.Generator,
    best_weight_vector: np.ndarray,
    has_valid_improvement: bool,
    local_search_ratio: float = DEFAULT_LOCAL_SEARCH_RATIO,
    dirichlet_concentration: float = DEFAULT_DIRICHLET_CONCENTRATION,
) -> Tuple[np.ndarray, str]:
    """현재 유효 최고 가중치 중심의 집중 디리클레 국소 탐색과 균등 전역 탐색을 분기하여 확률 단체 가중치를 추출합니다."""
    model_count: int = int(best_weight_vector.shape[0])

    # [설계 의도] 비미분 목적함수(mda, rank_ic, icir) 환경에서 유효 최고점이 최소 1회 확보된 이후에는
    # local_search_ratio 확률로 최고 가중치 주변을 집중 탐색(Exploitation)하고, 그 외에는 전역 탐색(Exploration)을 수행함
    if has_valid_improvement and float(random_generator.random()) < float(
        local_search_ratio
    ):
        alpha_parameters: np.ndarray = np.maximum(
            float(dirichlet_concentration) * best_weight_vector,
            SIMPLEX_SUM_TOLERANCE,
        )
        search_mode: str = "local_dirichlet"
    else:
        alpha_parameters = np.ones(shape=(model_count,), dtype=np.float64)
        search_mode = "global_dirichlet"

    candidate_weight_vector: np.ndarray = random_generator.dirichlet(
        alpha_parameters
    ).astype(np.float64)
    candidate_weight_vector = candidate_weight_vector / float(
        np.sum(candidate_weight_vector)
    )
    return candidate_weight_vector, search_mode


def _evaluate_candidate_performance(
    weight_vector: np.ndarray,
    prediction_matrix: np.ndarray,
    y_oof_values: np.ndarray,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
) -> Dict[str, Any]:
    """가중 결합된 OOF 예측 시계열로부터 L1·L2 경량 지표 기반 composite_score와 signal_sharpe를 산출합니다."""
    # [설계 의도] evaluator.py 전수 평가 호출을 배제하고 행렬 곱과 필수 경량 원자 지표만을 직결하여 탐색 속도를 확보함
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


def _search_optimal_weights(
    model_names: Sequence[str],
    initial_weight_vector: np.ndarray,
    prediction_matrix: np.ndarray,
    y_oof_values: np.ndarray,
    baseline_predictions: np.ndarray,
    baseline_score: float,
    baseline_sharpe: float,
    bootstrap_splits: Dict[str, Any],
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    early_stopping_patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
    local_search_ratio: float = DEFAULT_LOCAL_SEARCH_RATIO,
    dirichlet_concentration: float = DEFAULT_DIRICHLET_CONCENTRATION,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """최대 100회 및 최고점 달성 후 20회 미갱신 종료 조건 하에 가중치 탐색과 이중 과적합 검증을 반복 수행합니다."""
    random_generator: np.random.Generator = np.random.default_rng(random_state)

    best_weight_vector: np.ndarray = initial_weight_vector.copy()
    best_composite_score: float = float(baseline_score)
    has_valid_improvement: bool = False
    best_iteration: int = 0
    stagnation_count: int = 0
    executed_iterations: int = 0
    termination_reason: str = "max_iterations_reached"

    # [설계 의도] 초기 균등 기준선 샤프를 첫 시행 원소로 적재하고, 1회차 부트스트랩에서 산출될 기준선 OOB 점수를 캐싱 준비함
    accumulated_trial_sharpes: List[float] = [float(baseline_sharpe)]
    cached_baseline_oob_scores: Optional[np.ndarray] = None
    trial_history: List[Dict[str, Any]] = []

    logger.info(
        "Starting ensemble weight search: max_iterations=%d, patience=%d, baseline_score=%.6f.",
        max_iterations,
        early_stopping_patience,
        best_composite_score,
    )

    for iteration in range(1, max_iterations + 1):
        executed_iterations = iteration

        # [설계 의도] 1. 유효 최고점 확보 여부에 따라 집중 디리클레 국소 탐색 또는 균등 디리클레 전역 탐색 가중치를 제안함
        candidate_weight_vector, search_mode = _propose_candidate_weights(
            random_generator=random_generator,
            best_weight_vector=best_weight_vector,
            has_valid_improvement=has_valid_improvement,
            local_search_ratio=local_search_ratio,
            dirichlet_concentration=dirichlet_concentration,
        )

        # [설계 의도] 2. 제안된 가중치 후보의 OOF composite_score와 연율화 signal_sharpe를 경량 지표로 평가함
        candidate_evaluation: Dict[str, Any] = _evaluate_candidate_performance(
            weight_vector=candidate_weight_vector,
            prediction_matrix=prediction_matrix,
            y_oof_values=y_oof_values,
            forecast_horizon=forecast_horizon,
            metric_weights=metric_weights,
            target_std=target_std,
        )
        candidate_predictions: np.ndarray = candidate_evaluation["predictions"]
        candidate_score: float = float(candidate_evaluation["composite_score"])
        candidate_sharpe: float = float(candidate_evaluation["signal_sharpe"])

        # [설계 의도] 3. 다중검정 선택 편향(K) 보존을 위해 채택 여부와 무관하게 누적 샤프 이력에 먼저 적재하고 경량 OOF DSR을 산출함
        accumulated_trial_sharpes.append(candidate_sharpe)

        dsr_report: Dict[str, Any] = evaluate_oof_dsr_overfit(
            y_true=y_oof_values,
            y_pred=candidate_predictions,
            trial_sharpes=accumulated_trial_sharpes,
            forecast_horizon=forecast_horizon,
            min_dsr_probability=min_dsr_probability,
        )
        dsr_is_overfit: bool = bool(dsr_report["is_overfit"])

        # [설계 의도] 4. 현재 최고점 경신과 OOF DSR 비과적합 조건을 동시에 통과한 후보에만 고비용 부트스트랩 검증을 실행함
        should_evaluate_bootstrap: bool = bool(
            (candidate_score > best_composite_score) and (not dsr_is_overfit)
        )
        bootstrap_is_overfit: bool = False
        mean_oob_score: float = float("nan")
        mean_generalization_gap: float = float("nan")
        oob_loss_ratio: float = float("nan")

        if should_evaluate_bootstrap:
            bootstrap_report: Dict[str, Any] = evaluate_bootstrap_overfit(
                y_true=y_oof_values,
                candidate_predictions=candidate_predictions,
                baseline_predictions=(
                    baseline_predictions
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
                cached_baseline_oob_scores = bootstrap_report[
                    "baseline_oob_scores"
                ]
            bootstrap_is_overfit = bool(bootstrap_report["is_overfit"])
            mean_oob_score = float(bootstrap_report["mean_oob_score"])
            mean_generalization_gap = float(
                bootstrap_report["mean_generalization_gap"]
            )
            oob_loss_ratio = float(bootstrap_report["oob_loss_ratio"])

        # [설계 의도] 5~6. DSR 또는 부트스트랩 중 하나라도 과적합이면 점수가 높아도 즉시 무시하며,
        # 비과적합이면서 최고점을 경신한 경우에만 최적 가중치를 갱신하고 미갱신 카운터를 0으로 초기화함
        is_overfit: bool = bool(dsr_is_overfit or bootstrap_is_overfit)
        is_accepted: bool = bool(
            should_evaluate_bootstrap and (not bootstrap_is_overfit)
        )

        if is_accepted:
            best_composite_score = candidate_score
            best_weight_vector = candidate_weight_vector.copy()
            has_valid_improvement = True
            best_iteration = iteration
            stagnation_count = 0
            logger.info(
                "Valid ensemble improvement at iteration %d/%d: score=%.6f, dsr_prob=%.4f, mean_oob=%.6f.",
                iteration,
                max_iterations,
                best_composite_score,
                float(dsr_report["dsr_probability"]),
                mean_oob_score,
            )
        else:
            if has_valid_improvement:
                stagnation_count += 1

        trial_history.append(
            {
                "iteration": iteration,
                "search_mode": search_mode,
                "weights": dict(
                    zip(model_names, candidate_weight_vector.tolist())
                ),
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
                "accepted": is_accepted,
                "best_composite_score": best_composite_score,
                "stagnation_count": stagnation_count,
            }
        )

        # [설계 의도] 7. 기준선을 넘어 유효 최고점이 최소 1회 수립된 이후 연속 patience 회 미갱신 시 조기 종료함
        if (
            has_valid_improvement
            and stagnation_count >= early_stopping_patience
            and iteration < max_iterations
        ):
            termination_reason = "early_stopping_patience_reached"
            break

    logger.info(
        "Weight search loop completed (%s): executed_iterations=%d, best_iteration=%d, best_score=%.6f.",
        termination_reason,
        executed_iterations,
        best_iteration,
        best_composite_score,
    )

    best_weights: Dict[str, float] = dict(
        zip(model_names, best_weight_vector.tolist())
    )
    return {
        "best_weights": best_weights,
        "best_weight_vector": best_weight_vector,
        "best_composite_score": best_composite_score,
        "has_valid_improvement": has_valid_improvement,
        "best_iteration": best_iteration,
        "executed_iterations": executed_iterations,
        "termination_reason": termination_reason,
        "accumulated_trial_sharpes": tuple(accumulated_trial_sharpes),
        "baseline_oob_scores": cached_baseline_oob_scores,
        "trial_history": tuple(trial_history),
    }