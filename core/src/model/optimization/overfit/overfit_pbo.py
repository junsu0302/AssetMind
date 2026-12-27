"""
[모듈 목적 및 상세 설명]
범용 시계열 예측 파이프라인에서 다수의 하이퍼파라미터·모델·앙상블 시행(Trial) 중
표본 내(In-Sample) 최고 성능 후보를 선택할 때 발생하는 선택 편향과 과적합 확률을
조합적 대칭 교차검증(CSCV, Combinatorially Symmetric Cross-Validation) 기반
Probability of Backtest Overfitting(PBO, Bailey et al., 2016)으로 정량 검증하는 모듈입니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: 실현 타깃(`y_true`), 후보 시행별 예측 행렬(`trial_predictions`), 서브블록 개수(`n_subblocks`),
   과적합·경고 PBO 임계치(`max_pbo`, `warning_pbo`), 선택적 커스텀 스코어러(`scorer`),
   블록 경계 퍼지 갭(`purge_gap`), NRMSE 페널티 가중치·임계치(`nrmse_weight`, `nrmse_threshold`) 및
   중복 시행 허용 오차(`deduplicate_tol`).
2. Validation (`_validate_pbo_inputs`): 타깃·예측 행렬의 차원·인덱스·유한성, 최소 시행 수(`MIN_PBO_TRIALS`),
   짝수 서브블록 범위, 임계치 및 퍼지·NRMSE·중복 제거 파라미터 유효성을 검증.
3. Subblock Resolution (`_resolve_effective_subblocks`): 스코어러 유형과 `purge_gap`에 따른 블록당 최소 요구
   행 수(`min_block_size + purge_gap`)를 만족하는 최대 짝수 서브블록 수(`S`)를 확정하고,
   `MIN_SUBBLOCKS` 미달 시 `ValueError`를 발생.
4. Trial Deduplication (`_deduplicate_trial_columns`): `deduplicate_tol` 지정 시 앞선 유효 열과 최대 절대
   편차가 허용 오차 이내인 중복 시행 열을 순차 제거(유효 열 2개 미만 퇴화 시 원본 유지).
5. Subblock Scoring (`_build_subblock_score_matrix` -> `_score_single_subblock`): 시간순 비중첩
   `S`개 균등 서브블록(앞선 `0..S-2` 블록은 우측 `purge_gap`행 절삭)과 유효 `K`개 시행에 대해 커스텀
   `scorer` 또는 단일 패스 블록 안정 지표(`MDA`, `Rank IC`, 파라미터화 `NRMSE` 페널티)로 성능 행렬
   `M (S, K)`를 사전 계산.
6. CSCV Logit & PBO Evaluation (`_compute_cscv_logits`): 모든 `C(S, S/2)` 조합에서 IS 1등 시행의
   OOS 상대 순위(`w_c`)와 로짓(`lambda_c`)을 산출하여 PBO 비율과 판정 결과(`Dict[str, Any]`)를 반환.

주요 기능:
- [Metric-Agnostic Core] 커스텀 `scorer` 주입 시 RMSE·R²·F1 등 임의의 시계열 지표로 범용 PBO 평가 지원.
- [Boundary Purge & Deduplication] 인접 서브블록 우측 경계 퍼지로 T+h 라벨 누수를 차단하고 중복 Trial 열을 자동 정제.
- [Adaptive Subblock Scaling] 소표본 시계열에서 퍼지 후 블록 최소 관측치 제약을 지키도록 짝수 서브블록 수 자동 하향 조정.
- [Non-Finite Safety] 퇴화 블록·비유한 점수 발생 시 `-inf` 처리 및 전 시행 비유한 조합의 보수적 중립(`logit=0.0`) 방어.

Usage:
    from src.model.optimization.overfit.overfit_pbo import evaluate_cscv_pbo_overfit

    pbo_report = evaluate_cscv_pbo_overfit(
        y_true=y_oof,
        trial_predictions=trial_prediction_df,
        n_subblocks=6,
    )
"""

import itertools
import logging
import math
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.config.schemas.model.validation import (
    DEFAULT_MAX_PBO,
    DEFAULT_N_SUBBLOCKS,
    DEFAULT_WARNING_PBO,
    MAX_SUBBLOCKS,
    MIN_SUBBLOCKS,
)
from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.model.evaluation import metrics
from src.model.evaluation.criteria import Weights
from src.model.optimization.overfit._validation import (
    validate_aligned_1d_and_2d,
    validate_finite_float,
    validate_int,
    validate_optional_callable,
    validate_pbo_thresholds,
)
from src.model.optimization.overfit.types import PboReport

# ==============================================================================
# [Constants & Configuration]
# ==============================================================================
# Module Logger Configuration
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스

# CSCV Probability of Backtest Overfitting (PBO) Core Constants
MIN_PBO_TRIALS: int = 2  # 상대 순위 비교를 위한 최소 후보 시행(Trial) 개수

# Default Subblock Scoring Normalization Constants
SUBBLOCK_SCORE_SCALE: float = 0.15  # 서브블록 MDA·Rank IC 정규화 스케일 분모
SUBBLOCK_SCORE_MIN: float = -1.0  # 서브블록 계층별 정규화 점수 하한 클리핑 경계
SUBBLOCK_SCORE_MAX: float = 1.5  # 서브블록 계층별 정규화 점수 상한 클리핑 경계
DEFAULT_SUBBLOCK_NRMSE_WEIGHT: float = 0.50  # 서브블록 NRMSE 임계치 초과분 선형 페널티 가중치 기본값
DEFAULT_SUBBLOCK_NRMSE_THRESHOLD: float = 1.0  # 서브블록 NRMSE 페널티 발동 임계치 기본값


# ==============================================================================
# [Public API Functions]
# ==============================================================================
def evaluate_cscv_pbo_overfit(
    y_true: Union[pd.Series, np.ndarray],
    trial_predictions: Union[pd.DataFrame, np.ndarray],
    n_subblocks: int = DEFAULT_N_SUBBLOCKS,
    max_pbo: float = DEFAULT_MAX_PBO,
    warning_pbo: float = DEFAULT_WARNING_PBO,
    scorer: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    target_std: float = 1.0,
    purge_gap: int = 0,
    nrmse_weight: float = DEFAULT_SUBBLOCK_NRMSE_WEIGHT,
    nrmse_threshold: float = DEFAULT_SUBBLOCK_NRMSE_THRESHOLD,
    deduplicate_tol: Optional[float] = None,
) -> PboReport:
    """CSCV 기반 Probability of Backtest Overfitting(PBO)을 산출해 다중 시행 선택 과적합을 판정합니다.

    시계열을 시간순 비중첩 `S`개 서브블록으로 분할하여 `(S, K)` 성능 행렬을 1회 사전 계산한 뒤,
    `C(S, S/2)`개 모든 대칭 분할 조합에서 표본 내(IS) 1등 시행이 표본 외(OOS) 중앙값 이하로
    추락하는 비율(PBO)과 로짓 분포를 산출합니다. 커스텀 `scorer`가 주어지면 금융 지표 외의
    임의 회귀·시계열 지표로도 동일하게 과적합을 검증할 수 있습니다.

    Args:
        y_true (Union[pd.Series, np.ndarray]): 실현 타깃 1차원 시계열, shape `(N,)`.
        trial_predictions (Union[pd.DataFrame, np.ndarray]): 후보 시행별 예측 2차원 행렬,
            shape `(N, K)` (`K >= MIN_PBO_TRIALS`). 높을수록 우수한 스코어 기준의 시행 열 집합입니다.
        n_subblocks (int): 요청할 짝수 시계열 서브블록 개수(`MIN_SUBBLOCKS <= S <= MAX_SUBBLOCKS`).
            표본 수가 부족하면 퍼지 후 블록 최소 크기 조건을 충족하는 최대 짝수로 자동 하향 조정됩니다.
            기본값은 `DEFAULT_N_SUBBLOCKS`(6).
        max_pbo (float): 과적합 확정 판정(`is_overfit=True`)을 위한 최대 허용 PBO 임계치.
            `0.0 < warning_pbo < max_pbo < 1.0`을 만족해야 합니다. 기본값은 `DEFAULT_MAX_PBO`(0.50).
        warning_pbo (float): 과적합 경고 판정(`is_warning=True`)을 위한 PBO 임계치.
            기본값은 `DEFAULT_WARNING_PBO`(0.30).
        scorer (Optional[Callable[[np.ndarray, np.ndarray], float]]): `(y_true_block, y_pred_block)`을
            받아 높을수록 우수한 단일 실수 점수를 반환하는 커스텀 평가 함수. `None`이면 소블록 내
            롤링 분산 잡음을 배제한 단일 패스 블록 안정 지표(`MDA`, `Rank IC`, `NRMSE` 페널티)
            복합 점수를 사용합니다.
        forecast_horizon (int): 기본 스코어러의 `rank_ic` 산출 및 최소 블록 크기 결정에
            사용할 예측 호라이즌 영업일 수(`>= 1`). 기본값은 `DEFAULT_FORECAST_HORIZON`(20).
        metric_weights (Optional[Weights]): 기본 스코어러의 L1(`MDA`)·L2(`Rank IC`) 결합에
            적용할 계층 가중치 설정.
        target_std (float): 블록 표준편차 퇴화 시 기본 스코어러의 `NRMSE` 페널티 분모 폴백에
            사용할 타깃 표준편차 척도(`> 0.0`). 기본값은 `1.0`.
        purge_gap (int): 인접 서브블록 경계의 `T+h` 라벨 중첩 누수를 차단하기 위해 앞선 블록
            (`0 .. S-2`)의 우측 끝에서 절삭할 관측치 수(`>= 0`). `0`이면 절삭 없이 기존과 동일합니다.
        nrmse_weight (float): 기본 스코어러에서 `nrmse_threshold` 초과분에 곱할 선형 페널티
            가중치(`>= 0.0`). 기본값은 `DEFAULT_SUBBLOCK_NRMSE_WEIGHT`(0.50).
        nrmse_threshold (float): 기본 스코어러에서 NRMSE 페널티가 발동하는 임계치(`> 0.0`).
            기본값은 `DEFAULT_SUBBLOCK_NRMSE_THRESHOLD`(1.0).
        deduplicate_tol (Optional[float]): 앞선 시행 열과 최대 절대 편차(`L_inf`)가 이 값 이하인
            중복 시행 열을 순차 제거할 허용 오차(`None` 또는 `> 0.0`). 제거 후 남은 열이
            `MIN_PBO_TRIALS`(2)개 미만이면 보수적 동점 판정을 위해 원본 행렬을 유지합니다.

    Returns:
        PboReport: CSCV PBO 과적합 판정 및 로짓 분포 요약 딕셔너리.
            - "is_overfit" (bool): 과적합 확정 여부 (`pbo > max_pbo`).
            - "is_warning" (bool): 과적합 주의 경고 여부 (`pbo > warning_pbo`).
            - "pbo" (float): IS 1등 시행이 OOS 중앙값 이하(`logit <= 0`)로 하락한 조합 비율 `[0.0, 1.0]`.
            - "max_pbo" (float): 판정에 적용된 과적합 확정 PBO 임계치.
            - "warning_pbo" (float): 판정에 적용된 과적합 경고 PBO 임계치.
            - "n_subblocks" (int): 실제 적용된 짝수 서브블록 개수(`S`).
            - "n_combinations" (int): 평가된 CSCV 대칭 분할 조합 총 개수 `C(S, S/2)`.
            - "n_trials" (int): 중복 정제 후 실제 평가에 투입된 유효 후보 시행 개수(`K`).
            - "median_logit" (float): 전체 조합 로짓 분포의 중앙값.
            - "logits" (np.ndarray): 조합별 OOS 상대 순위 로짓 1차원 배열, shape `(C,)`, `float64`.
            - "oos_relative_ranks" (np.ndarray): 조합별 IS 1등 시행의 OOS 상대 순위 `w_c`,
              shape `(C,)`, `float64`.

    Raises:
        ValueError: 입력 배열 차원·인덱스·유한성·시행 수(`K < 2`)가 위배되거나, 임계치·서브블록·
            퍼지·NRMSE·중복 허용 오차 파라미터가 유효 범위를 벗어난 경우, 또는 시계열 길이가
            `MIN_SUBBLOCKS`개 블록의 퍼지 후 최소 관측치 조건을 충족하지 못할 때.
    """
    # 1. [설계 의도] CSCV 블록 분할 및 다중 조합 계산 진입 전 입력 배열·파라미터 정합성을 일괄 검증함
    y_true_values, trial_pred_matrix = _validate_pbo_inputs(
        y_true=y_true,
        trial_predictions=trial_predictions,
        n_subblocks=n_subblocks,
        max_pbo=max_pbo,
        warning_pbo=warning_pbo,
        scorer=scorer,
        forecast_horizon=forecast_horizon,
        target_std=target_std,
        purge_gap=purge_gap,
        nrmse_weight=nrmse_weight,
        nrmse_threshold=nrmse_threshold,
        deduplicate_tol=deduplicate_tol,
    )

    # 2. [설계 의도] 스코어러별 블록 최소 관측치와 경계 퍼지 갭 조건을 동시에 충족하는 유효 짝수 서브블록 수(S)를 확정함
    effective_subblocks: int = _resolve_effective_subblocks(
        n_samples=int(y_true_values.shape[0]),
        requested_subblocks=n_subblocks,
        forecast_horizon=forecast_horizon,
        has_custom_scorer=scorer is not None,
        purge_gap=purge_gap,
    )

    # 3. [설계 의도] 중복 허용 오차가 지정되면 수렴된 중복 Trial 열을 순서 보존 방식으로 제거해 순위 왜곡을 차단함
    effective_pred_matrix: np.ndarray = (
        _deduplicate_trial_columns(
            trial_pred_matrix=trial_pred_matrix,
            deduplicate_tol=float(deduplicate_tol),
        )
        if deduplicate_tol is not None
        else trial_pred_matrix
    )

    # 4. [설계 의도] 시간순 비중첩 S개 서브블록 × 유효 K개 시행 성능 행렬 M을 1회 사전 계산해 조합 루프 비용을 최소화함
    score_matrix: np.ndarray = _build_subblock_score_matrix(
        y_true_values=y_true_values,
        trial_pred_matrix=effective_pred_matrix,
        n_subblocks=effective_subblocks,
        scorer=scorer,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        target_std=target_std,
        purge_gap=purge_gap,
        nrmse_weight=float(nrmse_weight),
        nrmse_threshold=float(nrmse_threshold),
    )

    # 5. [설계 의도] 모든 대칭 분할 조합 C(S, S/2)에서 IS 1등의 OOS 상대 순위, 로짓 및 PBO를 산출함
    pbo_value, logits, oos_relative_ranks = _compute_cscv_logits(
        score_matrix=score_matrix,
    )

    # 6. [설계 의도] PBO 임계치 기준 과적합·경고 판정과 로짓 분포 진단 메타데이터를 봉인해 반환함
    return {
        "is_overfit": bool(pbo_value > float(max_pbo)),
        "is_warning": bool(pbo_value > float(warning_pbo)),
        "pbo": float(pbo_value),
        "max_pbo": float(max_pbo),
        "warning_pbo": float(warning_pbo),
        "n_subblocks": int(effective_subblocks),
        "n_combinations": int(logits.shape[0]),
        "n_trials": int(effective_pred_matrix.shape[1]),
        "median_logit": float(np.median(logits)),
        "logits": logits,
        "oos_relative_ranks": oos_relative_ranks,
    }


# ==============================================================================
# [Internal Helper Functions]
# ==============================================================================
def _validate_pbo_inputs(
    y_true: Union[pd.Series, np.ndarray],
    trial_predictions: Union[pd.DataFrame, np.ndarray],
    n_subblocks: int,
    max_pbo: float,
    warning_pbo: float,
    scorer: Optional[Callable[[np.ndarray, np.ndarray], float]],
    forecast_horizon: int,
    target_std: float,
    purge_gap: int,
    nrmse_weight: float,
    nrmse_threshold: float,
    deduplicate_tol: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """타깃·시행 예측 행렬의 정합성과 서브블록·PBO 임계치·퍼지·NRMSE·중복 제거 파라미터를 검증하고 float64 배열 쌍을 반환합니다."""
    # 1. [설계 의도] 서브블록 개수(짝수, [MIN_SUBBLOCKS, MAX_SUBBLOCKS])와 정수 호라이즌·퍼지 갭 타입을 선제 검증함
    validate_int(
        n_subblocks,
        "n_subblocks",
        min_value=MIN_SUBBLOCKS,
        max_value=MAX_SUBBLOCKS,
        even=True,
        active_logger=logger,
    )
    validate_int(
        forecast_horizon,
        "forecast_horizon",
        min_value=1,
        active_logger=logger,
    )
    validate_int(
        purge_gap,
        "purge_gap",
        min_value=0,
        active_logger=logger,
    )

    # 2. [설계 의도] 경고·확정 PBO 임계치, target_std, NRMSE 페널티·임계치, 중복 허용 오차 및 scorer 유효성을 검증함
    validate_pbo_thresholds(
        warning_pbo=warning_pbo,
        max_pbo=max_pbo,
        active_logger=logger,
    )
    validate_finite_float(
        target_std,
        "target_std",
        min_value=0.0,
        min_inclusive=False,
        active_logger=logger,
    )
    validate_finite_float(
        nrmse_weight,
        "nrmse_weight",
        min_value=0.0,
        min_inclusive=True,
        active_logger=logger,
    )
    validate_finite_float(
        nrmse_threshold,
        "nrmse_threshold",
        min_value=0.0,
        min_inclusive=False,
        active_logger=logger,
    )
    if deduplicate_tol is not None:
        validate_finite_float(
            deduplicate_tol,
            "deduplicate_tol",
            min_value=0.0,
            min_inclusive=False,
            active_logger=logger,
        )
    validate_optional_callable(scorer, "scorer", active_logger=logger)

    # 3. [설계 의도] 1D 타깃과 2D (N, K) 시행 예측 행렬의 인덱스·차원·행 길이·유한성 및 최소 시행 수(K >= 2)를 점검함
    y_true_values, trial_pred_matrix = validate_aligned_1d_and_2d(
        y_true,
        trial_predictions,
        y_name="y_true",
        matrix_name="trial_predictions",
        active_logger=logger,
    )

    if trial_pred_matrix.shape[1] < MIN_PBO_TRIALS:
        error_message: str = (
            f"trial_predictions must contain at least {MIN_PBO_TRIALS} trials "
            f"(K >= {MIN_PBO_TRIALS}), got {trial_pred_matrix.shape[1]}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    return y_true_values, trial_pred_matrix


def _resolve_effective_subblocks(
    n_samples: int,
    requested_subblocks: int,
    forecast_horizon: int,
    has_custom_scorer: bool,
    purge_gap: int = 0,
) -> int:
    """퍼지 후 블록당 최소 관측치 조건을 충족하는 최대 짝수 서브블록 수(S)를 결정하고 MIN_SUBBLOCKS 미달 시 예외를 발생시킵니다."""
    # 1. [설계 의도] 기본 금융 경량 스코어러는 rank_ic 위상당 최소 3개 관측치 조건(MIN_RANK_IC_SAMPLES * h)을,
    # 범용 커스텀 스코어러는 최소 2행을 요구하며 우측 경계 퍼지(purge_gap) 후에도 이 크기를 보장함
    min_block_size: int = (
        2 if has_custom_scorer else forecast_horizon * metrics.MIN_RANK_IC_SAMPLES
    )
    min_required_block_size: int = min_block_size + purge_gap

    # 2. [설계 의도] np.array_split 기준 최소 블록 크기 floor(N / S) >= min_block_size + purge_gap을 만족하는 최대 짝수 S를 계산함
    max_feasible_subblocks: int = n_samples // min_required_block_size
    capped_subblocks: int = min(requested_subblocks, max_feasible_subblocks)
    effective_subblocks: int = capped_subblocks - (capped_subblocks % 2)

    if effective_subblocks < MIN_SUBBLOCKS:
        error_message: str = (
            f"Sample size ({n_samples}) is insufficient for at least {MIN_SUBBLOCKS} "
            f"subblocks of minimum required size {min_required_block_size} "
            f"(min_block_size={min_block_size}, purge_gap={purge_gap}, "
            f"requires N >= {MIN_SUBBLOCKS * min_required_block_size})."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if effective_subblocks < requested_subblocks:
        logger.warning(
            "Requested n_subblocks=%d reduced to %d to satisfy "
            "min_required_block_size=%d (min_block_size=%d, purge_gap=%d) "
            "for n_samples=%d.",
            requested_subblocks,
            effective_subblocks,
            min_required_block_size,
            min_block_size,
            purge_gap,
            n_samples,
        )

    return effective_subblocks


def _deduplicate_trial_columns(
    trial_pred_matrix: np.ndarray,
    deduplicate_tol: float,
) -> np.ndarray:
    """예측 시계열이 허용 오차 이내로 중복된 후속 Trial 열을 순서 보존 방식으로 제거합니다."""
    # 1. [설계 의도] 열 단위 연속 메모리 접근을 확보한 뒤 앞선 유효 대표 열들과 L_inf 거리를 비교해 중복 열을 순차 제거함
    n_trials: int = int(trial_pred_matrix.shape[1])
    trial_rows: np.ndarray = np.ascontiguousarray(trial_pred_matrix.T)
    kept_indices: List[int] = [0]

    for col_idx in range(1, n_trials):
        candidate_row: np.ndarray = trial_rows[col_idx]
        is_duplicate: bool = any(
            float(np.max(np.abs(candidate_row - trial_rows[kept_idx])))
            <= deduplicate_tol
            for kept_idx in kept_indices
        )
        if not is_duplicate:
            kept_indices.append(col_idx)

    # 2. [설계 의도] 전 Trial 동일 예측 등으로 유효 열이 MIN_PBO_TRIALS 미만이면 원본을 유지해 보수적 동점(PBO=1.0)으로 방어함
    if len(kept_indices) < MIN_PBO_TRIALS:
        logger.warning(
            "Trial deduplication reduced %d columns to %d (< %d); "
            "retaining original matrix for conservative tie evaluation.",
            n_trials,
            len(kept_indices),
            MIN_PBO_TRIALS,
        )
        return trial_pred_matrix

    if len(kept_indices) < n_trials:
        logger.info(
            "Deduplicated trial columns from %d to %d (tol=%.2e).",
            n_trials,
            len(kept_indices),
            deduplicate_tol,
        )
        return trial_pred_matrix[:, kept_indices]

    return trial_pred_matrix


def _build_subblock_score_matrix(
    y_true_values: np.ndarray,
    trial_pred_matrix: np.ndarray,
    n_subblocks: int,
    scorer: Optional[Callable[[np.ndarray, np.ndarray], float]],
    forecast_horizon: int,
    metric_weights: Optional[Weights],
    target_std: float,
    purge_gap: int = 0,
    nrmse_weight: float = DEFAULT_SUBBLOCK_NRMSE_WEIGHT,
    nrmse_threshold: float = DEFAULT_SUBBLOCK_NRMSE_THRESHOLD,
) -> np.ndarray:
    """시간순 비중첩 S개 균등 서브블록(경계 퍼지 반영)과 K개 시행에 대한 (S, K) 성능 행렬을 산출합니다."""
    # 1. [설계 의도] 시계열 순서를 보존한 채 비중첩 S개 균등 블록으로 분할하고 출력 행렬 및 가중치를 사전 준비함
    y_true_blocks = np.array_split(y_true_values, n_subblocks)
    pred_blocks = np.array_split(trial_pred_matrix, n_subblocks, axis=0)
    n_trials: int = int(trial_pred_matrix.shape[1])
    score_matrix: np.ndarray = np.empty(
        shape=(n_subblocks, n_trials),
        dtype=np.float64,
    )

    effective_weights: Weights = metric_weights or Weights()
    layer_1_weight: float = float(effective_weights.layer_1_ml)
    layer_2_weight: float = float(effective_weights.layer_2_factor)
    total_weight: float = layer_1_weight + layer_2_weight
    weight_divisor: float = total_weight if total_weight > 0.0 else 1.0

    # 2. [설계 의도] 앞선 블록(0..S-2)의 우측 purge_gap행을 절삭해 인접 IS/OOS 라벨 중첩을 차단한 뒤 블록×시행 격자를 채점함
    for block_idx, (block_y_true, block_pred_matrix) in enumerate(
        zip(y_true_blocks, pred_blocks)
    ):
        if purge_gap > 0 and block_idx < n_subblocks - 1:
            effective_y_true: np.ndarray = block_y_true[:-purge_gap]
            effective_pred_matrix: np.ndarray = block_pred_matrix[:-purge_gap]
        else:
            effective_y_true = block_y_true
            effective_pred_matrix = block_pred_matrix

        effective_block_std: float = (
            _resolve_block_target_std(
                block_y_true=effective_y_true,
                fallback_target_std=target_std,
            )
            if scorer is None
            else target_std
        )
        for trial_idx in range(n_trials):
            block_y_pred: np.ndarray = effective_pred_matrix[:, trial_idx]
            if scorer is not None:
                raw_score: float = float(scorer(effective_y_true, block_y_pred))
            else:
                raw_score = _score_single_subblock(
                    block_y_true=effective_y_true,
                    block_y_pred=block_y_pred,
                    forecast_horizon=forecast_horizon,
                    layer_1_weight=layer_1_weight,
                    layer_2_weight=layer_2_weight,
                    weight_divisor=weight_divisor,
                    effective_block_std=effective_block_std,
                    nrmse_weight=nrmse_weight,
                    nrmse_threshold=nrmse_threshold,
                )

            score_matrix[block_idx, trial_idx] = (
                raw_score if np.isfinite(raw_score) else -np.inf
            )

    return score_matrix


def _resolve_block_target_std(
    block_y_true: np.ndarray,
    fallback_target_std: float,
) -> float:
    """서브블록 타깃 표준편차를 산출하고 영분산·비유한 퇴화 시 양수 폴백 척도를 반환합니다."""
    # 1. 블록 표본 표준편차(ddof=1)를 우선 사용하고 IEEE-754 영분산 잡음 이하 또는 비유한 시 전체 target_std 또는 1.0으로 방어함
    raw_block_std: float = (
        float(np.std(block_y_true, ddof=1)) if block_y_true.size > 1 else 0.0
    )
    if raw_block_std > metrics.ZERO_VARIANCE_EPSILON and np.isfinite(raw_block_std):
        return raw_block_std
    if (
        fallback_target_std > metrics.ZERO_VARIANCE_EPSILON
        and np.isfinite(fallback_target_std)
    ):
        return float(fallback_target_std)
    return 1.0


def _score_single_subblock(
    block_y_true: np.ndarray,
    block_y_pred: np.ndarray,
    forecast_horizon: int,
    layer_1_weight: float,
    layer_2_weight: float,
    weight_divisor: float,
    effective_block_std: float,
    nrmse_weight: float = DEFAULT_SUBBLOCK_NRMSE_WEIGHT,
    nrmse_threshold: float = DEFAULT_SUBBLOCK_NRMSE_THRESHOLD,
) -> float:
    """단일 서브블록의 MDA, 비중첩 Rank IC 및 NRMSE 초과 페널티로 잡음이 제거된 복합 점수를 산출합니다."""
    # 1. 소블록 내 롤링 분산 폭발 원인(60일 icir)을 배제하고 단일 패스 안정 지표 3종을 계산함
    mda_raw: float = float(metrics.mda(block_y_true, block_y_pred))
    rank_ic_raw: float = float(
        metrics.rank_ic(
            block_y_true,
            block_y_pred,
            holding_period=forecast_horizon,
        )
    )
    rmse_raw: float = float(metrics.rmse(block_y_true, block_y_pred))
    if not np.isfinite(rmse_raw):
        return -np.inf

    mda_value: float = mda_raw if np.isfinite(mda_raw) else 0.0
    rank_ic_value: float = rank_ic_raw if np.isfinite(rank_ic_raw) else 0.0

    # 2. L1(MDA)·L2(Rank IC) 정규화 점수와 설정 임계치 초과 NRMSE 선형 페널티를 결합해 반환함
    score_l1: float = float(
        np.clip(
            (mda_value - 0.50) / SUBBLOCK_SCORE_SCALE,
            SUBBLOCK_SCORE_MIN,
            SUBBLOCK_SCORE_MAX,
        )
    )
    score_l2: float = float(
        np.clip(
            rank_ic_value / SUBBLOCK_SCORE_SCALE,
            SUBBLOCK_SCORE_MIN,
            SUBBLOCK_SCORE_MAX,
        )
    )
    nrmse_penalty: float = (
        max(0.0, (rmse_raw / effective_block_std) - nrmse_threshold)
        * nrmse_weight
    )

    return float(
        ((layer_1_weight * score_l1 + layer_2_weight * score_l2) / weight_divisor)
        - nrmse_penalty
    )


def _compute_cscv_logits(
    score_matrix: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """모든 대칭 분할 조합 C(S, S/2)에서 IS 1등의 OOS 상대 순위, 로짓 분포 및 PBO 비율을 산출합니다."""
    # 1. [설계 의도] math.comb로 조합 수만 먼저 계산하고 combinations 이터레이터를 스트리밍하여 중간 리스트 메모리 할당을 절감함
    n_subblocks: int = int(score_matrix.shape[0])
    n_trials: int = int(score_matrix.shape[1])
    half_subblocks: int = n_subblocks // 2
    n_combinations: int = math.comb(n_subblocks, half_subblocks)

    logits: np.ndarray = np.empty(shape=n_combinations, dtype=np.float64)
    oos_relative_ranks: np.ndarray = np.empty(
        shape=n_combinations, dtype=np.float64
    )
    is_mask: np.ndarray = np.zeros(shape=n_subblocks, dtype=bool)

    # 2. [설계 의도] 각 조합에서 IS 최고 동점 시행 집합의 평균 OOS 순위(열 순열 불변)를 (K+1)로 정규화해 로짓을 계산함
    for combo_idx, is_block_indices in enumerate(
        itertools.combinations(range(n_subblocks), half_subblocks)
    ):
        is_mask[:] = False
        is_mask[list(is_block_indices)] = True

        is_mean_scores: np.ndarray = np.mean(score_matrix[is_mask], axis=0)
        oos_mean_scores: np.ndarray = np.mean(score_matrix[~is_mask], axis=0)

        # [설계 의도] IS 또는 OOS 전체 시행이 비유한(-inf)으로 퇴화한 조합은 보수적 중립(w=0.5, logit=0.0)으로 방어함
        if (not np.any(np.isfinite(is_mean_scores))) or (
            not np.any(np.isfinite(oos_mean_scores))
        ):
            relative_rank: float = 0.5
            logit_value: float = 0.0
        else:
            max_is_score: float = float(np.max(is_mean_scores))
            best_is_indices: np.ndarray = np.flatnonzero(
                np.isclose(
                    is_mean_scores,
                    max_is_score,
                    rtol=1e-12,
                    atol=1e-12,
                )
            )
            oos_ranks: np.ndarray = rankdata(oos_mean_scores, method="average")
            relative_rank = float(np.mean(oos_ranks[best_is_indices])) / float(
                n_trials + 1
            )
            logit_value = float(
                np.log(relative_rank / (1.0 - relative_rank))
            )

        oos_relative_ranks[combo_idx] = relative_rank
        logits[combo_idx] = logit_value

    # 3. [설계 의도] IS 1등이 OOS 중앙값 이하(w_c <= 0.5, 즉 logit <= 0)로 하락한 조합 비율을 PBO로 집계함
    pbo_value: float = float(np.mean(logits <= 0.0))
    return pbo_value, logits, oos_relative_ranks
