"""
[모듈 목적 및 상세 설명]
시계열 자기상관과 T+h 중첩 라벨 누수를 차단한 블록 부트스트랩(Block Bootstrap) 분할 상에서
후보 앙상블의 In-Bag 대비 Purged Out-of-Bag(OOB) 복합 점수 열화폭(Generalization Gap)과
초기 균등 기준선(Baseline) 대비 Purged OOB 열위 비율을 정량 검증하여 과적합 위험을 판정하는 모듈입니다.
전체 지표 평가기(`evaluator.py`) 호출 없이 L1·L2 경량 원자 지표(`mda`, `rank_ic`, `icir`)와
`get_trial_score`만을 벡터 연산으로 직결하며, 사전 분할 및 기준선 OOB 점수를 캐싱하여 반복 탐색 오버헤드를 최소화합니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: OOF 타깃(`y_true`), 후보 예측(`candidate_predictions`), 기준선 예측(`baseline_predictions`) 또는
   캐싱된 기준선 OOB 점수(`baseline_oob_scores`), 사전 생성 분할(`bootstrap_splits`) 및 허용 임계치.
2. Validation (`_validate_bootstrap_inputs`): 예측 시계열 정합성, 분할 스키마·최소 Purged OOB 표본 수(`MIN_OOB_METRICS_SAMPLES`),
   임계치 파라미터 유효 범위를 검증.
3. Split Resolution: `bootstrap_splits` 미주입(`None`) 시에만 `generate_block_bootstrap_splits`를 호출하여 분할 확보.
4. Lightweight Split Scoring (`_compute_split_scores`): 후보 In-Bag, 후보 Purged OOB, 그리고 최초 1회(미주입 시)
   기준선 Purged OOB 구간에 대해 `mda`·`rank_ic`·`icir` 및 `get_trial_score` 기반 점수 시퀀스 산출.
5. Triple Overfit Judgment (`_judge_overfit_risk`): ① Purged OOB 평균 부호(`<= 0.0`), ② 평균 일반화 격차 초과,
   ③ 기준선 대비 OOB 패배율 초과 여부를 판정하여 캐싱 데이터가 포함된 결과 딕셔너리(`Dict[str, Any]`) 반환.

주요 기능:
- [Pre-Split & Baseline OOB Caching] 블록 부트스트랩 분할 및 기준선 Purged OOB 점수 재사용으로 중복 연산 제거.
- [Leakage-Free Purged OOB Evaluation] 좌우 `h-1` 영업일이 퍼지된 미학습 구간에서의 실질 일반화 성능 측정.
- [Triple Overfit Guardrail] 절대 OOB 유효성, In-Bag 대비 열화폭, 균등 기준선 대비 패배율을 결합한 3중 기각 게이트.

Usage:
    from src.model.optimization.overfit_bootstrap import evaluate_bootstrap_overfit

    bootstrap_report = evaluate_bootstrap_overfit(
        y_true=y_oof,
        candidate_predictions=candidate_oof_predictions,
        baseline_predictions=uniform_oof_predictions,
        bootstrap_splits=precomputed_splits,
    )
"""

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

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

# ==============================================================================
# [Constants & Configuration]
# ==============================================================================
# Module Logger Configuration
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스

# Bootstrap Overfit Guardrail Constants
DEFAULT_MAX_GENERALIZATION_GAP: float = 0.15  # 허용 가능한 최대 평균 일반화 열화폭(Mean(Score_IB - Score_OOB))
DEFAULT_MAX_OOB_LOSS_RATIO: float = 0.45  # 초기 균등 기준선 대비 Purged OOB 점수 열위 허용 최대 분할 비율
MIN_OOB_METRICS_SAMPLES: int = 40  # rank_ic 최소 표본 조건(holding_period * 2) 충족용 최소 Purged OOB 관측치 수


# ==============================================================================
# [Public API Functions]
# ==============================================================================
def evaluate_bootstrap_overfit(
    y_true: Union[pd.Series, np.ndarray],
    candidate_predictions: Union[pd.Series, np.ndarray],
    baseline_predictions: Optional[Union[pd.Series, np.ndarray]] = None,
    bootstrap_splits: Optional[Dict[str, Any]] = None,
    baseline_oob_scores: Optional[np.ndarray] = None,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    random_state: int = DEFAULT_RANDOM_STATE,
    allow_short_circuit: bool = False,
    skip_split_validation: bool = False,
) -> Dict[str, Any]:
    """블록 부트스트랩의 In-Bag 대비 Purged OOB 점수 열화폭 및 기준선 대비 OOB 열위율을 검증해 과적합을 판정합니다.

    사전 생성된 `bootstrap_splits`와 캐싱된 `baseline_oob_scores`가 주입되면 재연산 없이 즉시 재사용하며,
    미주입(`None`)된 최초 호출 시에만 분할 생성 및 기준선 Purged OOB 점수 산출을 수행하여 반환 딕셔너리에
    포함함으로써 후속 가중치 탐색 루프와 `ensemble_pruner`가 그대로 이어받아 재사용하도록 지원합니다.

    Args:
        y_true (Union[pd.Series, np.ndarray]): 실현 OOF 타깃 수익률 1차원 시계열, shape `(N,)`.
        candidate_predictions (Union[pd.Series, np.ndarray]): 후보 앙상블 OOF 예측 시계열, shape `(N,)`.
        baseline_predictions (Optional[Union[pd.Series, np.ndarray]]): 초기 균등 기준선 OOF 예측 시계열,
            shape `(N,)`. `baseline_oob_scores`가 `None`인 최초 호출 시 필수입니다.
        bootstrap_splits (Optional[Dict[str, Any]]): `generate_block_bootstrap_splits`로 사전 생성된
            분할 딕셔너리(`"in_bag_indices"` 및 `"purged_oob_masks"` 포함). `None`이면 내부에서 생성합니다.
        baseline_oob_scores (Optional[np.ndarray]): 사전 산출·캐싱된 기준선 Purged OOB `composite_score`
            1차원 배열, shape `(B,)`. `None`이면 `baseline_predictions`로부터 산출합니다.
        forecast_horizon (int): 타깃 수익률 예측 호라이즌 영업일 수(`h`). 기본값은 `DEFAULT_FORECAST_HORIZON`(20).
        max_generalization_gap (float): 허용 가능한 최대 평균 일반화 열화폭(`>= 0.0`).
            기본값은 `DEFAULT_MAX_GENERALIZATION_GAP`(0.15).
        max_oob_loss_ratio (float): 초기 균등 기준선 대비 Purged OOB 점수 열위 허용 최대 분할 비율 `[0.0, 1.0]`.
            기본값은 `DEFAULT_MAX_OOB_LOSS_RATIO`(0.45).
        metric_weights (Optional[Weights]): `get_trial_score` 산출에 적용할 계층 가중치 설정 객체.
        target_std (float): `get_trial_score`에 전달할 타깃 표준편차 척도(`> 0.0`). 기본값은 `1.0`.
        random_state (int): `bootstrap_splits` 미주입 시 분할 생성에 사용할 난수 시드.
            기본값은 `DEFAULT_RANDOM_STATE`(42).
        allow_short_circuit (bool): Purged OOB 단독 기각 조건 충족 시 In-Bag 분할 채점을
            생략하고 즉시 과적합으로 반환할지 여부. 기본값은 `False`.
        skip_split_validation (bool): 상위 계층에서 사전 검증된 불변 `bootstrap_splits`
            주입 시 분할별 배열 순회 검증을 생략할지 여부. 기본값은 `False`.

    Returns:
        Dict[str, Any]: 블록 부트스트랩 과적합 판정 및 재사용 캐시 패키지 딕셔너리.
            - "is_overfit" (bool): 3중 과적합 기각 조건 중 하나 이상 해당 여부.
            - "mean_in_bag_score" (float): 후보 조합의 분할 평균 In-Bag `composite_score`.
            - "mean_oob_score" (float): 후보 조합의 분할 평균 Purged OOB `composite_score`.
            - "mean_generalization_gap" (float): 평균 일반화 열화폭 (`Mean(Score_IB - Score_OOB)`).
            - "oob_loss_ratio" (float): 기준선 대비 Purged OOB 열위 분할 비율 `[0.0, 1.0]`.
            - "in_bag_scores" (np.ndarray): 분할별 후보 In-Bag 점수 배열, shape `(B,)`.
            - "oob_scores" (np.ndarray): 분할별 후보 Purged OOB 점수 배열, shape `(B,)`.
            - "baseline_oob_scores" (np.ndarray): 후속 반복 및 가지치기 재사용을 위한 기준선 Purged OOB 점수 배열, shape `(B,)`.
            - "bootstrap_splits" (Dict[str, Any]): 검증에 사용된 블록 부트스트랩 분할 딕셔너리 사본.
            - "n_splits" (int): 검증에 사용된 블록 부트스트랩 총 분할 횟수(`B`).

    Raises:
        ValueError: 예측 시계열 차원·길이·인덱스·유한성 정합성이 위배되거나, 기준선 정보가 모두 누락된 경우,
            또는 부트스트랩 분할 스키마·최소 Purged OOB 관측치 수 및 임계치 범위가 유효하지 않을 때.
    """
    # [설계 의도] 부트스트랩 반복 채점 진입 전 시계열 정합성, 분할 스키마 및 임계치 유효 범위를 일괄 검증함
    _validate_bootstrap_inputs(
        y_true=y_true,
        candidate_predictions=candidate_predictions,
        baseline_predictions=baseline_predictions,
        bootstrap_splits=bootstrap_splits,
        baseline_oob_scores=baseline_oob_scores,
        forecast_horizon=forecast_horizon,
        max_generalization_gap=max_generalization_gap,
        max_oob_loss_ratio=max_oob_loss_ratio,
        target_std=target_std,
        random_state=random_state,
        allow_short_circuit=allow_short_circuit,
        skip_split_validation=skip_split_validation,
    )

    y_true_values: np.ndarray = np.asarray(y_true, dtype=np.float64)
    candidate_values: np.ndarray = np.asarray(
        candidate_predictions, dtype=np.float64
    )

    # [설계 의도] 사전 생성된 분할이 주입되면 그대로 재사용하고, None일 때만 블록 부트스트랩 분할을 1회 생성함
    active_bootstrap_splits: Dict[str, Any]
    if bootstrap_splits is None:
        required_min_oob_samples: int = max(
            MIN_OOB_METRICS_SAMPLES, forecast_horizon * 2
        )
        active_bootstrap_splits = dict(
            generate_block_bootstrap_splits(
                n_observations=int(y_true_values.shape[0]),
                forecast_horizon=forecast_horizon,
                min_oob_observations=required_min_oob_samples,
                random_state=random_state,
            )
        )
    else:
        active_bootstrap_splits = dict(bootstrap_splits)

    in_bag_splits: Any = active_bootstrap_splits["in_bag_indices"]
    oob_splits: Any = (
        active_bootstrap_splits["purged_oob_masks"]
        if "purged_oob_masks" in active_bootstrap_splits
        else active_bootstrap_splits["oob_masks"]
    )

    # [설계 의도] 분할이 내부 생성된 경우에도 외부 주입된 baseline_oob_scores와의 분할 수(B) 정합성을 보장함
    if baseline_oob_scores is not None and len(baseline_oob_scores) != len(oob_splits):
        error_message: str = (
            f"baseline_oob_scores length ({len(baseline_oob_scores)}) must match "
            f"number of bootstrap splits ({len(oob_splits)})."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] Purged OOB 및 최초 1회 기준선 OOB 점수를 In-Bag보다 먼저 산출하여
    # OOB 단독 기각 시 불필요한 In-Bag B회 분할 연산을 조기 단락할 수 있도록 구성함
    candidate_oob_scores: np.ndarray = _compute_split_scores(
        y_true_values=y_true_values,
        y_pred_values=candidate_values,
        split_selectors=oob_splits,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
    )

    resolved_baseline_oob_scores: np.ndarray
    if baseline_oob_scores is None:
        baseline_values: np.ndarray = np.asarray(
            baseline_predictions, dtype=np.float64
        )
        resolved_baseline_oob_scores = _compute_split_scores(
            y_true_values=y_true_values,
            y_pred_values=baseline_values,
            split_selectors=oob_splits,
            forecast_horizon=forecast_horizon,
            metric_weights=metric_weights,
            target_std=target_std,
        )
    else:
        resolved_baseline_oob_scores = np.asarray(
            baseline_oob_scores, dtype=np.float64
        ).copy()

    # [설계 의도] 단락 평가 활성화 상태에서 Purged OOB 평균 부호 또는 기준선 대비 패배율이 이미 임계치를 위반하면
    # In-Bag 채점 결과와 무관하게 과적합이 확정되므로 고비용 In-Bag 분할 루프를 즉시 생략함
    mean_oob_score: float = float(np.mean(candidate_oob_scores))
    oob_loss_ratio: float = float(
        np.mean(candidate_oob_scores < resolved_baseline_oob_scores)
    )
    is_oob_rejected: bool = bool(
        (not np.isfinite(mean_oob_score))
        or (not np.isfinite(oob_loss_ratio))
        or (mean_oob_score <= 0.0)
        or (oob_loss_ratio > float(max_oob_loss_ratio))
    )

    candidate_in_bag_scores: np.ndarray
    overfit_judgment: Dict[str, Any]
    if allow_short_circuit and is_oob_rejected:
        candidate_in_bag_scores = np.full(
            shape=candidate_oob_scores.shape,
            fill_value=np.nan,
            dtype=np.float64,
        )
        overfit_judgment = {
            "is_overfit": True,
            "mean_in_bag_score": float("nan"),
            "mean_oob_score": mean_oob_score,
            "mean_generalization_gap": float("nan"),
            "oob_loss_ratio": oob_loss_ratio,
        }
    else:
        candidate_in_bag_scores = _compute_split_scores(
            y_true_values=y_true_values,
            y_pred_values=candidate_values,
            split_selectors=in_bag_splits,
            forecast_horizon=forecast_horizon,
            metric_weights=metric_weights,
            target_std=target_std,
        )
        # [설계 의도] 산출된 In-Bag·OOB·기준선 OOB 점수에 3중 기각 기준을 적용하고 캐시 데이터를 함께 봉인해 반환함
        overfit_judgment = _judge_overfit_risk(
            in_bag_scores=candidate_in_bag_scores,
            oob_scores=candidate_oob_scores,
            baseline_oob_scores=resolved_baseline_oob_scores,
            max_generalization_gap=max_generalization_gap,
            max_oob_loss_ratio=max_oob_loss_ratio,
        )

    bootstrap_evaluation_report: Dict[str, Any] = {
        **overfit_judgment,
        "in_bag_scores": candidate_in_bag_scores,
        "oob_scores": candidate_oob_scores,
        "baseline_oob_scores": resolved_baseline_oob_scores,
        "bootstrap_splits": active_bootstrap_splits,
        "n_splits": int(candidate_oob_scores.shape[0]),
    }
    return bootstrap_evaluation_report


# ==============================================================================
# [Internal Helper Functions]
# ==============================================================================
def _validate_bootstrap_inputs(
    y_true: Union[pd.Series, np.ndarray],
    candidate_predictions: Union[pd.Series, np.ndarray],
    baseline_predictions: Optional[Union[pd.Series, np.ndarray]],
    bootstrap_splits: Optional[Dict[str, Any]],
    baseline_oob_scores: Optional[np.ndarray],
    forecast_horizon: int,
    max_generalization_gap: float,
    max_oob_loss_ratio: float,
    target_std: float,
    random_state: int,
    allow_short_circuit: bool = False,
    skip_split_validation: bool = False,
) -> None:
    """타깃·후보·기준선 예측 배열의 정합성과 블록 부트스트랩 분할 딕셔너리 스키마 및 허용 임계치를 검증합니다."""
    # [설계 의도] 예측 호라이즌, 난수 시드, 타깃 표준편차 및 과적합 허용 임계치의 타입과 수리적 범위를 선제 검증함
    if (
        isinstance(forecast_horizon, bool)
        or not isinstance(forecast_horizon, int)
        or forecast_horizon < 1
    ):
        error_message: str = (
            f"forecast_horizon must be an integer >= 1, got {forecast_horizon!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        error_message = (
            f"random_state must be an integer, got {random_state!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if not isinstance(allow_short_circuit, bool):
        error_message = (
            f"allow_short_circuit must be a bool, got {allow_short_circuit!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if not isinstance(skip_split_validation, bool):
        error_message = (
            f"skip_split_validation must be a bool, got {skip_split_validation!r}."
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
            "max_generalization_gap must be a finite float >= 0.0 "
            f"(default={DEFAULT_MAX_GENERALIZATION_GAP}), got {max_generalization_gap!r}."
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
            "max_oob_loss_ratio must be a finite float in [0.0, 1.0] "
            f"(default={DEFAULT_MAX_OOB_LOSS_RATIO}), got {max_oob_loss_ratio!r}."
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

    # [설계 의도] 기준선 대비 OOB 패배율 산출을 위해 기준선 예측 시계열 또는 캐싱된 기준선 OOB 점수 중 최소 하나를 강제함
    if y_true is None or candidate_predictions is None:
        error_message = "y_true and candidate_predictions must not be None."
        logger.error(error_message)
        raise ValueError(error_message)

    if baseline_predictions is None and baseline_oob_scores is None:
        error_message = (
            "Either baseline_predictions or cached baseline_oob_scores must be provided."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] pandas Series 입력 시 시점 인덱스 불일치로 인한 오정렬 평가를 차단함
    if isinstance(y_true, pd.Series) and isinstance(
        candidate_predictions, pd.Series
    ):
        if not y_true.index.equals(candidate_predictions.index):
            error_message = (
                "y_true and candidate_predictions Series indices must match exactly."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    if baseline_predictions is not None:
        if isinstance(y_true, pd.Series) and isinstance(
            baseline_predictions, pd.Series
        ):
            if not y_true.index.equals(baseline_predictions.index):
                error_message = (
                    "y_true and baseline_predictions Series indices must match exactly."
                )
                logger.error(error_message)
                raise ValueError(error_message)
        if isinstance(candidate_predictions, pd.Series) and isinstance(
            baseline_predictions, pd.Series
        ):
            if not candidate_predictions.index.equals(baseline_predictions.index):
                error_message = (
                    "candidate_predictions and baseline_predictions Series indices must match exactly."
                )
                logger.error(error_message)
                raise ValueError(error_message)

    try:
        y_true_values: np.ndarray = np.asarray(y_true, dtype=np.float64)
        candidate_values: np.ndarray = np.asarray(
            candidate_predictions, dtype=np.float64
        )
    except (TypeError, ValueError) as conversion_error:
        error_message = (
            f"y_true and candidate_predictions must be numeric: {conversion_error}"
        )
        logger.error(error_message)
        raise ValueError(error_message) from conversion_error

    if y_true_values.ndim != 1 or candidate_values.ndim != 1:
        error_message = (
            "y_true and candidate_predictions must be 1D sequences, "
            f"got shapes {y_true_values.shape} and {candidate_values.shape}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    sample_count: int = int(y_true_values.shape[0])
    if candidate_values.shape[0] != sample_count:
        error_message = (
            f"candidate_predictions length ({candidate_values.shape[0]}) must match "
            f"y_true length ({sample_count})."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if not np.all(np.isfinite(y_true_values)) or not np.all(
        np.isfinite(candidate_values)
    ):
        error_message = (
            "y_true and candidate_predictions must contain only finite values."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    required_min_oob_samples: int = max(
        MIN_OOB_METRICS_SAMPLES, forecast_horizon * 2
    )
    if sample_count < required_min_oob_samples:
        error_message = (
            f"Total sample size ({sample_count}) must be at least "
            f"{required_min_oob_samples} to satisfy rank_ic minimum sample constraints."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if baseline_predictions is not None:
        try:
            baseline_values: np.ndarray = np.asarray(
                baseline_predictions, dtype=np.float64
            )
        except (TypeError, ValueError) as conversion_error:
            error_message = (
                f"baseline_predictions must be numeric: {conversion_error}"
            )
            logger.error(error_message)
            raise ValueError(error_message) from conversion_error

        if (
            baseline_values.ndim != 1
            or baseline_values.shape[0] != sample_count
            or not np.all(np.isfinite(baseline_values))
        ):
            error_message = (
                "baseline_predictions must be a finite 1D sequence matching y_true length."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    # [설계 의도] 캐싱된 기준선 OOB 점수 시퀀스 주입 시 1차원 유한 실수 여부를 검증함
    cached_baseline_scores: Optional[np.ndarray] = None
    if baseline_oob_scores is not None:
        if isinstance(baseline_oob_scores, (str, bytes)):
            error_message = (
                "baseline_oob_scores must be a numeric sequence, not str or bytes."
            )
            logger.error(error_message)
            raise ValueError(error_message)
        try:
            cached_baseline_scores = np.asarray(
                baseline_oob_scores, dtype=np.float64
            )
        except (TypeError, ValueError) as conversion_error:
            error_message = (
                f"baseline_oob_scores must be convertible to float64: {conversion_error}"
            )
            logger.error(error_message)
            raise ValueError(error_message) from conversion_error

        if (
            cached_baseline_scores.ndim != 1
            or cached_baseline_scores.shape[0] < 1
            or not np.all(np.isfinite(cached_baseline_scores))
        ):
            error_message = (
                "baseline_oob_scores must be a non-empty 1D sequence of finite values."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    # [설계 의도] 외부 주입된 블록 부트스트랩 분할 딕셔너리의 필수 키, 인덱스 범위 및 최소 Purged OOB 표본 수를 검증함
    if bootstrap_splits is not None:
        if not isinstance(bootstrap_splits, Mapping):
            error_message = (
                f"bootstrap_splits must be a Mapping, got {type(bootstrap_splits).__name__}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        oob_key: Optional[str] = (
            "purged_oob_masks"
            if "purged_oob_masks" in bootstrap_splits
            else ("oob_masks" if "oob_masks" in bootstrap_splits else None)
        )
        if "in_bag_indices" not in bootstrap_splits or oob_key is None:
            error_message = (
                "bootstrap_splits must contain 'in_bag_indices' and 'purged_oob_masks' (or 'oob_masks')."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        in_bag_splits: Any = bootstrap_splits["in_bag_indices"]
        oob_splits: Any = bootstrap_splits[oob_key]
        if (
            in_bag_splits is None
            or oob_splits is None
            or isinstance(in_bag_splits, (str, bytes))
            or isinstance(oob_splits, (str, bytes))
        ):
            error_message = (
                "in_bag_indices and purged_oob_masks must be valid split collections."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        try:
            split_count: int = len(in_bag_splits)
            oob_split_count: int = len(oob_splits)
        except TypeError as type_error:
            error_message = "Bootstrap split collections must support len()."
            logger.error(error_message)
            raise ValueError(error_message) from type_error

        if split_count < 1 or split_count != oob_split_count:
            error_message = (
                f"in_bag_indices ({split_count}) and {oob_key} ({oob_split_count}) "
                "must have the same positive number of splits."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        if (
            "n_samples" in bootstrap_splits
            and int(bootstrap_splits["n_samples"]) != sample_count
        ):
            error_message = (
                f"bootstrap_splits['n_samples'] ({bootstrap_splits['n_samples']}) "
                f"does not match y_true length ({sample_count})."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        if (
            "n_splits" in bootstrap_splits
            and int(bootstrap_splits["n_splits"]) != split_count
        ):
            error_message = (
                f"bootstrap_splits['n_splits'] ({bootstrap_splits['n_splits']}) "
                f"does not match actual split count ({split_count})."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        if (
            cached_baseline_scores is not None
            and cached_baseline_scores.shape[0] != split_count
        ):
            error_message = (
                f"baseline_oob_scores length ({cached_baseline_scores.shape[0]}) "
                f"must match bootstrap split count ({split_count})."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        # [설계 의도] 상위 오케스트레이터에서 사전 검증된 불변 분할 객체 재사용 시 B회 배열 순회 검증을 생략함
        if skip_split_validation:
            return

        for split_position, (in_bag_selector, oob_mask) in enumerate(
            zip(in_bag_splits, oob_splits)
        ):
            in_bag_split_indices: np.ndarray = np.asarray(in_bag_selector)
            if (
                in_bag_split_indices.ndim != 1
                or in_bag_split_indices.dtype == np.bool_
                or not np.issubdtype(in_bag_split_indices.dtype, np.integer)
                or in_bag_split_indices.shape[0] < required_min_oob_samples
            ):
                error_message = (
                    f"in_bag_indices at split {split_position} must be a 1D integer index sequence "
                    f"with at least {required_min_oob_samples} observations."
                )
                logger.error(error_message)
                raise ValueError(error_message)

            if int(np.min(in_bag_split_indices)) < 0 or int(
                np.max(in_bag_split_indices)
            ) >= sample_count:
                error_message = (
                    f"in_bag_indices at split {split_position} contains out-of-bounds index "
                    f"for sample_count={sample_count}."
                )
                logger.error(error_message)
                raise ValueError(error_message)

            oob_split_mask: np.ndarray = np.asarray(oob_mask)
            if (
                oob_split_mask.ndim != 1
                or oob_split_mask.dtype != np.bool_
                or oob_split_mask.shape[0] != sample_count
            ):
                error_message = (
                    f"{oob_key} at split {split_position} must be a 1D boolean mask "
                    f"of length {sample_count}."
                )
                logger.error(error_message)
                raise ValueError(error_message)

            oob_sample_count: int = int(np.count_nonzero(oob_split_mask))
            if oob_sample_count < required_min_oob_samples:
                error_message = (
                    f"Purged OOB sample count ({oob_sample_count}) at split {split_position} "
                    f"is below minimum required {required_min_oob_samples}."
                )
                logger.error(error_message)
                raise ValueError(error_message)


def _compute_split_scores(
    y_true_values: np.ndarray,
    y_pred_values: np.ndarray,
    split_selectors: Union[np.ndarray, Sequence[np.ndarray]],
    forecast_horizon: int,
    metric_weights: Optional[Weights],
    target_std: float,
) -> np.ndarray:
    """부트스트랩 각 분할(B회)의 지정 구간에 대해 L1·L2 경량 지표 기반 composite_score 배열을 산출합니다."""
    # [설계 의도] evaluator.py 전수 평가 및 pd.Series 생성 오버헤드를 배제하고,
    # L1(mda)·L2(rank_ic, icir) 3개 원자 지표와 get_trial_score만으로 분할별 복합 점수를 산출함
    evaluated_split_scores: List[float] = []

    for split_selector in split_selectors:
        selector_mask_or_indices: np.ndarray = np.asarray(split_selector)
        split_y_true: np.ndarray = y_true_values[selector_mask_or_indices]
        split_y_pred: np.ndarray = y_pred_values[selector_mask_or_indices]

        mda_value: float = float(metrics.mda(split_y_true, split_y_pred))
        rank_ic_value: float = float(
            metrics.rank_ic(
                split_y_true,
                split_y_pred,
                holding_period=forecast_horizon,
            )
        )
        icir_value: float = float(
            metrics.icir(
                split_y_true,
                split_y_pred,
                holding_period=forecast_horizon,
            )
        )

        # [설계 의도] 부분 구간 상수 예측 등 퇴화 케이스에서 발생한 비유한 수치(NaN/Inf)가 판정식을 우회하지 않도록 0.0으로 방어함
        if not np.isfinite(mda_value):
            mda_value = 0.0
        if not np.isfinite(rank_ic_value):
            rank_ic_value = 0.0
        if not np.isfinite(icir_value):
            icir_value = 0.0

        trial_metrics: Dict[str, float] = {
            "mda": mda_value,
            "rank_ic": rank_ic_value,
            "icir": icir_value,
        }
        composite_score_value: float = float(
            get_trial_score(
                trial_metrics,
                weights=metric_weights,
                target_std=target_std,
            )
        )
        if not np.isfinite(composite_score_value):
            composite_score_value = 0.0

        evaluated_split_scores.append(composite_score_value)

    return np.asarray(evaluated_split_scores, dtype=np.float64)


def _judge_overfit_risk(
    in_bag_scores: np.ndarray,
    oob_scores: np.ndarray,
    baseline_oob_scores: np.ndarray,
    max_generalization_gap: float = DEFAULT_MAX_GENERALIZATION_GAP,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
) -> Dict[str, Any]:
    """평균 일반화 열화폭, Purged OOB 평균 부호, 기준선 대비 OOB 패배 비율을 임계치와 비교해 과적합 판정을 생성합니다."""
    # [설계 의도] 분할 전체에 대한 In-Bag 평균, Purged OOB 평균, 일반화 격차 및 기준선 대비 열위 비율을 벡터 연산으로 집계함
    mean_in_bag_score: float = float(np.mean(in_bag_scores))
    mean_oob_score: float = float(np.mean(oob_scores))
    mean_generalization_gap: float = float(np.mean(in_bag_scores - oob_scores))
    oob_loss_ratio: float = float(np.mean(oob_scores < baseline_oob_scores))

    # [설계 의도] ① Purged OOB 평균 <= 0.0, ② 평균 일반화 격차 초과, ③ 기준선 대비 OOB 열위율 초과 중
    # 단 하나라도 해당하거나 비유한 수치가 감지되면 즉시 과적합 위험(is_overfit=True)으로 판정함
    has_non_finite_summary: bool = not (
        np.isfinite(mean_in_bag_score)
        and np.isfinite(mean_oob_score)
        and np.isfinite(mean_generalization_gap)
        and np.isfinite(oob_loss_ratio)
    )
    is_non_positive_oob: bool = bool(mean_oob_score <= 0.0)
    is_excessive_gap: bool = bool(
        mean_generalization_gap > float(max_generalization_gap)
    )
    is_excessive_loss_ratio: bool = bool(
        oob_loss_ratio > float(max_oob_loss_ratio)
    )

    is_overfit: bool = bool(
        has_non_finite_summary
        or is_non_positive_oob
        or is_excessive_gap
        or is_excessive_loss_ratio
    )

    return {
        "is_overfit": is_overfit,
        "mean_in_bag_score": mean_in_bag_score,
        "mean_oob_score": mean_oob_score,
        "mean_generalization_gap": mean_generalization_gap,
        "oob_loss_ratio": oob_loss_ratio,
    }