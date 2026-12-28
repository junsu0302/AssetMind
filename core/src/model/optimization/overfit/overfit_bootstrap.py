"""
[모듈 목적 및 상세 설명]
시계열 자기상관과 T+h 중첩 라벨 누수를 차단한 블록 부트스트랩(Block Bootstrap) 분할의
순수 미학습 Purged Out-of-Bag(OOB) 분포만을 대상으로, 후보 예측 시계열의 ① 절대 OOB 평균 유효성,
② 비모수 하위 신뢰구간 하한(`oob_ci_lower`), ③ 기준선 대비 Purged OOB 열위 분할 비율(`oob_loss_ratio`)을
정량 검증하여 과적합 및 성능 불안정 위험을 판정하는 범용 시계열 코어 모듈입니다.
커스텀 `scorer` 주입 시 비금융 회귀·시계열 지표도 동일하게 평가하며, 미주입 시 경량 L1·L2 원자 지표
(`mda`, `rank_ic`, `icir`)와 `get_trial_score`를 직결하고 분할·기준선 OOB 점수를 캐싱 재사용합니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: OOF 타깃(`y_true`), 후보 예측(`candidate_predictions`), 기준선 예측(`baseline_predictions`) 또는
   캐싱된 기준선 OOB 점수(`baseline_oob_scores`), 사전 생성 분할(`bootstrap_splits`), 신뢰구간·열위율 임계치 및
   선택적 커스텀 스코어러(`scorer`).
2. Validation (`_validate_bootstrap_inputs`): 예측 시계열 정합성, 분할 스키마·최소 Purged OOB 표본 수,
   임계치 및 스코어러 유효 범위를 검증.
3. Split Resolution: `bootstrap_splits` 미주입(`None`) 시에만 `generate_block_bootstrap_splits`를 호출해 분할 확보.
4. Purged OOB Scoring (`_compute_oob_scores` -> `_score_purged_oob_split`): 후보 Purged OOB 및
   최초 1회(미주입 시) 기준선 Purged OOB 구간에 대해 커스텀 `scorer` 또는 원본 시간 인덱스를 보존한
   경량 지표(`mda`, `_compute_timestamp_aware_rank_ic`, `_compute_segment_aware_icir`)와
   `get_trial_score` 기반 점수 시퀀스 산출.
5. Triple Overfit Judgment (`_judge_overfit_risk`): ① 비유한 점수·요약치 또는
   `mean_oob_score <= min(0.0, min_oob_ci_lower)`, ② `oob_ci_lower <= min_oob_ci_lower`,
   ③ `oob_loss_ratio > max_oob_loss_ratio` 3중 기각 게이트를 적용해
   캐싱 데이터가 포함된 결과 딕셔너리(`Dict[str, Any]`)를 반환.

주요 기능:
- [Pure Purged OOB Robustness] 고정 OOF 벡터의 무의미한 In-Bag 채점을 제거하고 Purged OOB 분포 강건성에 집중.
- [Gap-Safe Timeline Scoring] 불연속 Purged OOB 구간 이어붙이기 왜곡 없이 원본 시점 위상 Rank IC와 연속 세그먼트 한정 ICIR을 산출.
- [Metric-Agnostic Core] 커스텀 `scorer` 콜백 주입으로 금융·비금융 시계열 지표 공통 지원.
- [Pre-Split & Baseline OOB Caching] 블록 부트스트랩 분할 및 기준선 OOB 점수 재사용으로 반복 탐색 연산 절감.

Usage:
    from src.model.optimization.overfit.overfit_bootstrap import evaluate_bootstrap_overfit

    bootstrap_report = evaluate_bootstrap_overfit(
        y_true=y_oof,
        candidate_predictions=candidate_oof_predictions,
        baseline_predictions=uniform_oof_predictions,
        bootstrap_splits=precomputed_splits,
    )
"""

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.config.schemas.model.validation import (
    DEFAULT_BOOTSTRAP_BLOCK_SIZE,
    DEFAULT_BOOTSTRAP_COUNT,
    DEFAULT_BOOTSTRAP_METHOD,
    DEFAULT_CI_ALPHA,
    DEFAULT_MAX_OOB_LOSS_RATIO,
    DEFAULT_MIN_OOB_CI_LOWER,
)
from src.dataset.block_bootstrap import (
    DEFAULT_RANDOM_STATE,
    generate_block_bootstrap_splits,
)
from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.model.evaluation import metrics
from src.model.evaluation.composite_score import get_trial_score
from src.model.evaluation.criteria import Weights
from src.model.optimization.overfit._validation import (
    validate_aligned_1d_series,
    validate_bool,
    validate_finite_float,
    validate_int,
    validate_non_empty_1d_numeric,
    validate_optional_callable,
)
from src.model.optimization.overfit.types import BootstrapReport

# ==============================================================================
# [Constants & Configuration]
# ==============================================================================
# Module Logger Configuration
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스

# Purged Block Bootstrap OOB Robustness Guardrail Constants
DEFAULT_BLOCK_SIZE: int = DEFAULT_BOOTSTRAP_BLOCK_SIZE  # 하위 호환용 기본 블록 크기 별칭(validation SSOT 연동)
MIN_OOB_METRICS_SAMPLES: int = 40  # 기본 경량 지표(rank_ic) 최소 표본 조건 충족용 최소 Purged OOB 관측치 수
OOB_ICIR_WINDOW_SIZE: int = 60  # Purged OOB 연속 세그먼트 한정 롤링 ICIR 윈도우 크기(영업일)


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
    ci_alpha: float = DEFAULT_CI_ALPHA,
    min_oob_ci_lower: float = DEFAULT_MIN_OOB_CI_LOWER,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
    scorer: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    block_size: int = DEFAULT_BLOCK_SIZE,
    n_bootstraps: int = DEFAULT_BOOTSTRAP_COUNT,
    bootstrap_method: str = DEFAULT_BOOTSTRAP_METHOD,
    random_state: int = DEFAULT_RANDOM_STATE,
    skip_split_validation: bool = False,
) -> BootstrapReport:
    """Purged Block Bootstrap OOB 분포의 평균·하위 신뢰하한·기준선 열위율을 검증해 과적합을 판정합니다.

    고정 OOF 예측 시계열에 대해 누수가 차단된 Purged OOB 구간만을 B회 평가하여
    ① 절대 OOB 평균 유효성(`mean_oob_score > min(0.0, min_oob_ci_lower)`), ② 비모수 하위
    `ci_alpha` 분위수 하한(`oob_ci_lower > min_oob_ci_lower`), ③ 기준선 대비 열위 비율
    (`oob_loss_ratio <= max_oob_loss_ratio`) 3중 게이트로 강건성을 판정합니다. 사전 생성된
    `bootstrap_splits`와 `baseline_oob_scores`가 주입되면 재연산 없이 재사용하고, 미주입 시
    1회 생성해 반환 딕셔너리에 캐싱합니다.

    Args:
        y_true (Union[pd.Series, np.ndarray]): 실현 OOF 타깃 1차원 시계열, shape `(N,)`.
        candidate_predictions (Union[pd.Series, np.ndarray]): 후보 모델·앙상블의 OOF 예측
            1차원 시계열, shape `(N,)`.
        baseline_predictions (Optional[Union[pd.Series, np.ndarray]]): 기준선(Default/Uniform)
            OOF 예측 시계열, shape `(N,)`. `baseline_oob_scores`가 `None`인 최초 호출 시 필수입니다.
        bootstrap_splits (Optional[Dict[str, Any]]): `generate_block_bootstrap_splits`로 사전 생성된
            분할 딕셔너리(`"purged_oob_masks"` 또는 `"oob_masks"` 포함). `None`이면 내부에서 생성합니다.
        baseline_oob_scores (Optional[np.ndarray]): 사전 산출·캐싱된 기준선 Purged OOB 점수
            1차원 배열, shape `(B,)`. `None`이면 `baseline_predictions`로부터 산출합니다.
        forecast_horizon (int): 타깃 예측 호라이즌 영업일 수(`h`). 경계 좌우 `h-1` 영업일 퍼지 및
            기본 스코어러 `holding_period`에 적용됩니다. 기본값은 `DEFAULT_FORECAST_HORIZON`(20).
        ci_alpha (float): Purged OOB 하위 신뢰구간 분위수 `(0.0, 1.0)`.
            기본값은 `DEFAULT_CI_ALPHA`(0.10).
        min_oob_ci_lower (float): Purged OOB 하위 신뢰구간 최소 허용 하한선(유한 실수).
            기본값은 `DEFAULT_MIN_OOB_CI_LOWER`(0.0).
        max_oob_loss_ratio (float): 기준선 대비 Purged OOB 점수 열위 허용 최대 분할 비율 `[0.0, 1.0]`.
            기본값은 `DEFAULT_MAX_OOB_LOSS_RATIO`(0.45).
        scorer (Optional[Callable[[np.ndarray, np.ndarray], float]]): `(y_true_oob, y_pred_oob)`를
            받아 높을수록 우수한 단일 실수 점수를 반환하는 커스텀 평가 함수. `None`이면 기본 경량
            L1·L2 복합 점수(`get_trial_score(mda, rank_ic, icir)`)를 사용합니다.
        metric_weights (Optional[Weights]): 기본 스코어러(`get_trial_score`)에 적용할 계층 가중치 설정.
        target_std (float): 기본 스코어러(`get_trial_score`)에 전달할 타깃 표준편차 척도(`> 0.0`).
            기본값은 `1.0`.
        block_size (int): `bootstrap_splits` 미주입 시 블록 리샘플링에 사용할 단일 블록 크기.
            기본값은 `DEFAULT_BLOCK_SIZE`(60).
        n_bootstraps (int): `bootstrap_splits` 미주입 시 생성할 부트스트랩 반복 분할 횟수(`B`).
            기본값은 `DEFAULT_BOOTSTRAP_COUNT`(200).
        bootstrap_method (str): `bootstrap_splits` 미주입 시 사용할 블록 추출 방식(`'mbb'` 또는 `'cbb'`).
            기본값은 `DEFAULT_BOOTSTRAP_METHOD`('mbb').
        random_state (int): `bootstrap_splits` 미주입 시 분할 생성에 사용할 비음수 정수 난수 시드(`>= 0`).
            기본값은 `DEFAULT_RANDOM_STATE`(42).
        skip_split_validation (bool): 상위 계층에서 사전 검증된 불변 `bootstrap_splits` 주입 시
            분할별 마스크 순회 검증을 생략할지 여부. 기본값은 `False`.

    Returns:
        BootstrapReport: Purged 블록 부트스트랩 OOB 강건성 판정 및 재사용 캐시 패키지 딕셔너리.
            - "is_overfit" (bool): 3중 과적합 기각 조건 중 하나 이상 해당 여부.
            - "mean_oob_score" (float): 후보 조합의 분할 평균 Purged OOB 점수.
            - "oob_ci_lower" (float): 후보 Purged OOB 점수 분포의 하위 `ci_alpha` 분위수.
            - "ci_alpha" (float): 하위 신뢰구간 산출에 적용된 분위수 파라미터.
            - "oob_loss_ratio" (float): 기준선 대비 Purged OOB 열위 분할 비율 `[0.0, 1.0]`.
            - "oob_scores" (np.ndarray): 분할별 후보 Purged OOB 점수 배열, shape `(B,)`.
            - "baseline_oob_scores" (np.ndarray): 후속 반복 재사용용 기준선 Purged OOB 점수 배열, shape `(B,)`.
            - "bootstrap_splits" (Dict[str, Any]): 검증에 사용된 블록 부트스트랩 분할 딕셔너리 사본.
            - "n_splits" (int): 검증에 사용된 블록 부트스트랩 총 분할 횟수(`B`).

    Raises:
        ValueError: 예측 시계열 차원·길이·인덱스·유한성 정합성이 위배되거나, 기준선 정보가 모두 누락된 경우,
            또는 부트스트랩 분할 스키마·최소 Purged OOB 관측치 수 및 임계치·스코어러가 유효하지 않을 때.
        DatasetSplitExecutionError: `bootstrap_splits`가 `None`일 때 `generate_block_bootstrap_splits`
            내부에서 유효하지 않은 `block_size`·`n_bootstraps`·`bootstrap_method`, 시계열 길이 대비
            과도한 퍼지 구간, 또는 최대 재추출 횟수 초과로 Purged OOB 분할을 생성할 수 없을 때.
    """
    # 1. [설계 의도] Purged OOB 반복 채점 진입 전 시계열 정합성, 분할 스키마 및 임계치 유효 범위를 일괄 검증함
    y_true_values, candidate_values, required_min_oob_samples = (
        _validate_bootstrap_inputs(
            y_true=y_true,
            candidate_predictions=candidate_predictions,
            baseline_predictions=baseline_predictions,
            bootstrap_splits=bootstrap_splits,
            baseline_oob_scores=baseline_oob_scores,
            forecast_horizon=forecast_horizon,
            ci_alpha=ci_alpha,
            min_oob_ci_lower=min_oob_ci_lower,
            max_oob_loss_ratio=max_oob_loss_ratio,
            scorer=scorer,
            target_std=target_std,
            random_state=random_state,
            skip_split_validation=skip_split_validation,
        )
    )

    # 2. [설계 의도] 사전 생성된 분할이 주입되면 재사용하고, None일 때만 블록 부트스트랩 분할을 1회 생성함
    active_bootstrap_splits: Dict[str, Any]
    if bootstrap_splits is None:
        active_bootstrap_splits = dict(
            generate_block_bootstrap_splits(
                n_observations=int(y_true_values.shape[0]),
                block_size=block_size,
                forecast_horizon=forecast_horizon,
                n_bootstraps=n_bootstraps,
                bootstrap_method=bootstrap_method,
                min_oob_observations=required_min_oob_samples,
                random_state=random_state,
            )
        )
    else:
        active_bootstrap_splits = dict(bootstrap_splits)

    oob_splits: Any = (
        active_bootstrap_splits["purged_oob_masks"]
        if "purged_oob_masks" in active_bootstrap_splits
        else active_bootstrap_splits["oob_masks"]
    )

    # 3. [설계 의도] 분할이 내부 생성된 경우에도 외부 주입된 baseline_oob_scores와의 분할 수(B) 정합성을 보장함
    if baseline_oob_scores is not None and len(baseline_oob_scores) != len(
        oob_splits
    ):
        error_message: str = (
            f"baseline_oob_scores length ({len(baseline_oob_scores)}) must match "
            f"number of bootstrap splits ({len(oob_splits)})."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # 4. [설계 의도] 고정 OOF 벡터의 무의미한 In-Bag 재평가를 배제하고 후보·기준선 Purged OOB 점수만 산출함
    candidate_oob_scores: np.ndarray = _compute_oob_scores(
        y_true_values=y_true_values,
        y_pred_values=candidate_values,
        oob_masks=oob_splits,
        scorer=scorer,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
    )

    resolved_baseline_oob_scores: np.ndarray
    if baseline_oob_scores is None:
        baseline_values: np.ndarray = np.asarray(
            baseline_predictions, dtype=np.float64
        )
        resolved_baseline_oob_scores = _compute_oob_scores(
            y_true_values=y_true_values,
            y_pred_values=baseline_values,
            oob_masks=oob_splits,
            scorer=scorer,
            forecast_horizon=forecast_horizon,
            metric_weights=metric_weights,
            target_std=target_std,
        )
    else:
        resolved_baseline_oob_scores = np.asarray(
            baseline_oob_scores, dtype=np.float64
        ).copy()

    # 5. [설계 의도] 순수 Purged OOB 분포 3중 강건성 기각 게이트를 적용하고 캐시 데이터를 함께 봉인해 반환함
    overfit_judgment: Dict[str, Any] = _judge_overfit_risk(
        oob_scores=candidate_oob_scores,
        baseline_oob_scores=resolved_baseline_oob_scores,
        ci_alpha=ci_alpha,
        min_oob_ci_lower=min_oob_ci_lower,
        max_oob_loss_ratio=max_oob_loss_ratio,
    )

    return {
        "is_overfit": bool(overfit_judgment["is_overfit"]),
        "mean_oob_score": float(overfit_judgment["mean_oob_score"]),
        "oob_ci_lower": float(overfit_judgment["oob_ci_lower"]),
        "oob_loss_ratio": float(overfit_judgment["oob_loss_ratio"]),
        "ci_alpha": float(ci_alpha),
        "oob_scores": candidate_oob_scores,
        "baseline_oob_scores": resolved_baseline_oob_scores,
        "bootstrap_splits": active_bootstrap_splits,
        "n_splits": int(candidate_oob_scores.shape[0]),
    }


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
    ci_alpha: float,
    min_oob_ci_lower: float,
    max_oob_loss_ratio: float,
    scorer: Optional[Callable[[np.ndarray, np.ndarray], float]],
    target_std: float,
    random_state: int,
    skip_split_validation: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """타깃·후보·기준선 예측 배열의 정합성과 Purged OOB 분할 스키마 및 임계치·스코어러를 검증합니다."""
    # 1. [설계 의도] 호라이즌, 난수 시드, 신뢰구간 분위수·하한, 열위율 임계치 및 커스텀 스코어러 유효성을 선제 검증함
    validate_int(
        forecast_horizon,
        "forecast_horizon",
        min_value=1,
        active_logger=logger,
    )
    validate_int(
        random_state,
        "random_state",
        min_value=0,
        active_logger=logger,
    )
    validate_bool(
        skip_split_validation,
        "skip_split_validation",
        active_logger=logger,
    )

    error_message: str

    validate_finite_float(
        ci_alpha,
        "ci_alpha",
        min_value=0.0,
        max_value=1.0,
        min_inclusive=False,
        max_inclusive=False,
        active_logger=logger,
    )
    validate_finite_float(
        min_oob_ci_lower,
        "min_oob_ci_lower",
        active_logger=logger,
    )
    validate_finite_float(
        max_oob_loss_ratio,
        "max_oob_loss_ratio",
        min_value=0.0,
        max_value=1.0,
        min_inclusive=True,
        max_inclusive=True,
        active_logger=logger,
    )
    validate_finite_float(
        target_std,
        "target_std",
        min_value=0.0,
        min_inclusive=False,
        active_logger=logger,
    )
    validate_optional_callable(scorer, "scorer", active_logger=logger)

    # 2. [설계 의도] 기준선 대비 OOB 패배율 산출을 위해 기준선 예측 또는 캐싱된 기준선 OOB 점수 중 최소 하나를 강제함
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

    # 3. [설계 의도] 타깃·후보 1차원 정렬·인덱스·유한성과 기준선 Series 인덱스 일치 여부를 일괄 검증함
    y_true_values, candidate_values = validate_aligned_1d_series(
        y_true,
        candidate_predictions,
        first_name="y_true",
        second_name="candidate_predictions",
        active_logger=logger,
    )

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
            if not candidate_predictions.index.equals(
                baseline_predictions.index
            ):
                error_message = (
                    "candidate_predictions and baseline_predictions Series indices must match exactly."
                )
                logger.error(error_message)
                raise ValueError(error_message)

    sample_count: int = int(y_true_values.shape[0])

    # 4. [설계 의도] 커스텀 스코어러는 max(2, h)로 유연하게 허용하고, 기본 스코어러는 rank_ic 최소 표본 조건을 유지함
    required_min_oob_samples: int = (
        max(2, forecast_horizon)
        if scorer is not None
        else max(MIN_OOB_METRICS_SAMPLES, forecast_horizon * 2)
    )
    if sample_count < required_min_oob_samples:
        error_message = (
            f"Total sample size ({sample_count}) must be at least "
            f"{required_min_oob_samples} to satisfy minimum OOB sample constraints."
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

    # 5. [설계 의도] 캐싱된 기준선 OOB 점수 시퀀스 주입 시 공용 1차원 유한 수치 검증기로 정합성을 보장함
    cached_baseline_scores: Optional[np.ndarray] = (
        validate_non_empty_1d_numeric(
            baseline_oob_scores,
            "baseline_oob_scores",
            active_logger=logger,
        )
        if baseline_oob_scores is not None
        else None
    )

    # 6. [설계 의도] 외부 주입 분할 딕셔너리에서 실제 평가에 사용하는 purged_oob_masks/oob_masks 위주로 정합성을 검증함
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
        if oob_key is None:
            error_message = (
                "bootstrap_splits must contain 'purged_oob_masks' or 'oob_masks'."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        oob_splits: Any = bootstrap_splits[oob_key]
        if oob_splits is None or isinstance(oob_splits, (str, bytes)):
            error_message = f"{oob_key} must be a valid split mask collection."
            logger.error(error_message)
            raise ValueError(error_message)

        try:
            split_count: int = len(oob_splits)
        except TypeError as type_error:
            error_message = f"{oob_key} must support len()."
            logger.error(error_message)
            raise ValueError(error_message) from type_error

        if split_count < 1:
            error_message = f"{oob_key} must contain at least one split."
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

        split_metadata: Any = bootstrap_splits.get("metadata")
        if isinstance(split_metadata, Mapping):
            if (
                "n_observations" in split_metadata
                and int(split_metadata["n_observations"]) != sample_count
            ):
                error_message = (
                    f"bootstrap_splits['metadata']['n_observations'] "
                    f"({split_metadata['n_observations']}) does not match y_true length ({sample_count})."
                )
                logger.error(error_message)
                raise ValueError(error_message)
            if (
                "n_bootstraps" in split_metadata
                and int(split_metadata["n_bootstraps"]) != split_count
            ):
                error_message = (
                    f"bootstrap_splits['metadata']['n_bootstraps'] "
                    f"({split_metadata['n_bootstraps']}) does not match actual split count ({split_count})."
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

        # [설계 의도] 상위 오케스트레이터에서 사전 검증된 불변 분할 객체 재사용 시 B회 마스크 순회 검증을 생략함
        if not skip_split_validation:
            for split_position, oob_mask in enumerate(oob_splits):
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

    return y_true_values, candidate_values, required_min_oob_samples


def _compute_oob_scores(
    y_true_values: np.ndarray,
    y_pred_values: np.ndarray,
    oob_masks: Union[np.ndarray, Sequence[np.ndarray]],
    scorer: Optional[Callable[[np.ndarray, np.ndarray], float]],
    forecast_horizon: int,
    metric_weights: Optional[Weights],
    target_std: float,
) -> np.ndarray:
    """부트스트랩 각 분할(B회)의 Purged OOB 구간에 대해 커스텀 스코어러 또는 경량 복합 점수 배열을 산출합니다."""
    # [설계 의도] 커스텀 스코어러는 기존 압축 슬라이싱 계약을 유지하고, 기본 금융 스코어러는 원본 시간 인덱스를 보존해 이어붙이기 왜곡을 차단함
    evaluated_oob_scores: List[float] = []

    for oob_mask in oob_masks:
        mask_array: np.ndarray = np.asarray(oob_mask, dtype=bool)

        if scorer is not None:
            raw_score: float = float(
                scorer(y_true_values[mask_array], y_pred_values[mask_array])
            )
            score_value: float = (
                raw_score if np.isfinite(raw_score) else float("nan")
            )
        else:
            oob_indices: np.ndarray = np.flatnonzero(mask_array)
            score_value = _score_purged_oob_split(
                y_true_values=y_true_values,
                y_pred_values=y_pred_values,
                oob_indices=oob_indices,
                forecast_horizon=forecast_horizon,
                metric_weights=metric_weights,
                target_std=target_std,
            )

        evaluated_oob_scores.append(score_value)

    return np.asarray(evaluated_oob_scores, dtype=np.float64)


def _score_purged_oob_split(
    y_true_values: np.ndarray,
    y_pred_values: np.ndarray,
    oob_indices: np.ndarray,
    forecast_horizon: int,
    metric_weights: Optional[Weights],
    target_std: float,
) -> float:
    """원본 시간 인덱스를 보존한 단일 Purged OOB 분할의 경량 L1·L2 복합 점수를 산출합니다."""
    # 1. [설계 의도] 부호 일치율(MDA), 원본 시점 비중첩 Rank IC, 연속 세그먼트 한정 ICIR을 각각 왜곡 없이 산출함
    mda_value: float = float(
        metrics.mda(y_true_values[oob_indices], y_pred_values[oob_indices])
    )
    rank_ic_value: float = _compute_timestamp_aware_rank_ic(
        y_true_values=y_true_values,
        y_pred_values=y_pred_values,
        oob_indices=oob_indices,
        forecast_horizon=forecast_horizon,
    )
    icir_value: float = _compute_segment_aware_icir(
        y_true_values=y_true_values,
        y_pred_values=y_pred_values,
        oob_indices=oob_indices,
        forecast_horizon=forecast_horizon,
    )

    # 2. [설계 의도] 부분 구간 상수 예측 등 퇴화 케이스의 개별 원자 비유한 수치는 0.0으로 방어해 점수를 결합함
    trial_metrics: Dict[str, float] = {
        "mda": mda_value if np.isfinite(mda_value) else 0.0,
        "rank_ic": rank_ic_value if np.isfinite(rank_ic_value) else 0.0,
        "icir": icir_value if np.isfinite(icir_value) else 0.0,
    }
    raw_composite: float = float(
        get_trial_score(
            trial_metrics,
            weights=metric_weights,
            target_std=target_std,
        )
    )
    return raw_composite if np.isfinite(raw_composite) else float("nan")


def _compute_timestamp_aware_rank_ic(
    y_true_values: np.ndarray,
    y_pred_values: np.ndarray,
    oob_indices: np.ndarray,
    forecast_horizon: int,
) -> float:
    """원본 시간 인덱스의 modulo 위상별로 비중첩 표본을 추출해 불연속 OOB 왜곡 없는 Rank IC를 산출합니다."""
    # 1. [설계 의도] 최소 순위 상관계수 표본 수 미달 시 0.0을 반환하고 원본 달력 위상 보폭을 확정함
    if oob_indices.size < metrics.MIN_RANK_IC_SAMPLES:
        return 0.0

    effective_stride: int = max(1, forecast_horizon)
    phase_remainders: np.ndarray = oob_indices % effective_stride
    phase_correlations: List[float] = []

    # 2. [설계 의도] 동일 원본 위상(t % h == phase_offset) 표본만 추출해 불연속 청크 경계에서도 h일 이상 이격과 비중첩성을 보장함
    for phase_offset in range(effective_stride):
        phase_indices: np.ndarray = oob_indices[
            phase_remainders == phase_offset
        ]
        if phase_indices.size < metrics.MIN_RANK_IC_SAMPLES:
            continue

        rank_true: np.ndarray = stats.rankdata(y_true_values[phase_indices])
        rank_pred: np.ndarray = stats.rankdata(y_pred_values[phase_indices])

        std_true: float = float(np.std(rank_true))
        std_pred: float = float(np.std(rank_pred))

        if std_true > 0.0 and std_pred > 0.0:
            correlation, _ = stats.pearsonr(rank_true, rank_pred)
            if np.isfinite(correlation):
                phase_correlations.append(float(correlation))

    if not phase_correlations:
        return 0.0

    return float(np.mean(phase_correlations))


def _compute_segment_aware_icir(
    y_true_values: np.ndarray,
    y_pred_values: np.ndarray,
    oob_indices: np.ndarray,
    forecast_horizon: int,
) -> float:
    """삭제된 In-Bag·Purge 갭을 가로지르지 않도록 깨지지 않은 연속 OOB 세그먼트 내부에서만 롤링 ICIR을 산출합니다."""
    # 1. [설계 의도] 전체 Purged OOB 길이가 단일 롤링 윈도우 크기 미만이면 즉시 0.0을 반환함
    if oob_indices.size < OOB_ICIR_WINDOW_SIZE:
        return 0.0

    # 2. [설계 의도] 인접 인덱스 차분이 1을 초과하는 갭 경계에서 분할해 순수 연속 시계열 세그먼트들만 복원함
    gap_positions: np.ndarray = np.where(np.diff(oob_indices) > 1)[0]
    contiguous_segments: List[np.ndarray] = np.split(
        oob_indices, gap_positions + 1
    )
    step_size: int = max(1, OOB_ICIR_WINDOW_SIZE // 2)
    rolling_rank_ics: List[float] = []

    # 3. [설계 의도] 윈도우 크기 이상인 연속 세그먼트 내부에서만 비중첩 롤링 Rank IC 창을 수집함
    for segment in contiguous_segments:
        segment_len: int = int(segment.size)
        if segment_len < OOB_ICIR_WINDOW_SIZE:
            continue

        segment_start: int = int(segment[0])
        segment_y_true: np.ndarray = y_true_values[
            segment_start : segment_start + segment_len
        ]
        segment_y_pred: np.ndarray = y_pred_values[
            segment_start : segment_start + segment_len
        ]

        for start_offset in range(
            0, segment_len - OOB_ICIR_WINDOW_SIZE + 1, step_size
        ):
            end_offset: int = start_offset + OOB_ICIR_WINDOW_SIZE
            sub_ic: float = float(
                metrics.rank_ic(
                    y_true=segment_y_true[start_offset:end_offset],
                    y_pred=segment_y_pred[start_offset:end_offset],
                    holding_period=forecast_horizon,
                )
            )
            if np.isfinite(sub_ic):
                rolling_rank_ics.append(sub_ic)

    # 4. [설계 의도] 유효 롤링 창이 2개 미만이면 0.0으로 안전 반환하고, 영분산 가드 하에 표본 표준편차(ddof=1) 기반 ICIR을 산출함
    if len(rolling_rank_ics) < 2:
        return 0.0

    ic_array: np.ndarray = np.asarray(rolling_rank_ics, dtype=np.float64)
    ic_std: float = float(np.std(ic_array, ddof=1))
    return (
        float(np.mean(ic_array) / ic_std)
        if ic_std > metrics.ZERO_VARIANCE_EPSILON and np.isfinite(ic_std)
        else 0.0
    )


def _judge_overfit_risk(
    oob_scores: np.ndarray,
    baseline_oob_scores: np.ndarray,
    ci_alpha: float = DEFAULT_CI_ALPHA,
    min_oob_ci_lower: float = DEFAULT_MIN_OOB_CI_LOWER,
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO,
) -> Dict[str, Any]:
    """Purged OOB 평균, 하위 신뢰구간 하한 및 기준선 대비 OOB 열위 비율에 3중 기각 게이트를 적용합니다."""
    # 1. [설계 의도] 후보·기준선 OOB 점수 배열에 NaN/Inf가 포함되면 IEEE-754 (x < NaN == False)로 인한
    # oob_loss_ratio 침묵 우회를 차단하기 위해 선제적으로 전수 유한성을 판정함
    has_non_finite_scores: bool = not (
        np.all(np.isfinite(oob_scores))
        and np.all(np.isfinite(baseline_oob_scores))
    )

    # 2. [설계 의도] Purged OOB 분할 점수 분포의 평균, 비모수 하위 분위수 하한 및 기준선 대비 열위 비율을 집계함
    mean_oob_score: float = float(np.mean(oob_scores))
    oob_ci_lower: float = float(np.quantile(oob_scores, float(ci_alpha)))
    oob_loss_ratio: float = (
        float("nan")
        if has_non_finite_scores
        else float(np.mean(oob_scores < baseline_oob_scores))
    )

    # 3. [설계 의도] ① 비유한 점수·요약치 또는 평균 하한(기본 0.0, 음수 척도 scorer는 min_oob_ci_lower 연동) 미달,
    # ② 하위 신뢰구간 하한 <= 임계치, ③ 기준선 대비 OOB 열위율 초과 중 하나라도 해당하면 보수적으로 과적합 판정함
    has_non_finite_summary: bool = not (
        np.isfinite(mean_oob_score)
        and np.isfinite(oob_ci_lower)
        and np.isfinite(oob_loss_ratio)
    )
    min_mean_threshold: float = min(0.0, float(min_oob_ci_lower))
    is_below_mean_floor: bool = bool(mean_oob_score <= min_mean_threshold)
    is_below_ci_floor: bool = bool(oob_ci_lower <= float(min_oob_ci_lower))
    is_excessive_loss_ratio: bool = bool(
        oob_loss_ratio > float(max_oob_loss_ratio)
    )

    is_overfit: bool = bool(
        has_non_finite_scores
        or has_non_finite_summary
        or is_below_mean_floor
        or is_below_ci_floor
        or is_excessive_loss_ratio
    )

    return {
        "is_overfit": is_overfit,
        "mean_oob_score": mean_oob_score,
        "oob_ci_lower": oob_ci_lower,
        "oob_loss_ratio": oob_loss_ratio,
    }
