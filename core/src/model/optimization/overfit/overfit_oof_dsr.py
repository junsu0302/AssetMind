"""
[모듈 목적 및 상세 설명]
앙상블 가중치 반복 탐색 및 사후 가지치기 과정에서 누적 시행 횟수(K) 증가에 따른
다중검정 선택 편향(Multiple-Testing Selection Bias)과 전략 수익률 분포의 비정규성(왜도·첨도)을
동시에 보정하는 OOF Deflated Sharpe Ratio(DSR, Bailey & López de Prado, 2014) 기반
과적합 위험 판정 모듈입니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: OOF 타깃(`y_true`), 후보 예측 시계열(`y_pred`), 누적 시행 샤프 시퀀스(`trial_sharpes`),
   예측 호라이즌(`forecast_horizon`), 최소 요구 DSR 확률 임계치(`min_dsr_probability`).
2. Validation (`_validate_dsr_inputs`): 시계열 정렬·결측 무결성, 최소 비중첩 표본 수(`MIN_PHASE_OBSERVATIONS`),
   누적 샤프 시퀀스 및 임계치 유효 범위를 검증.
3. Non-Overlapping Moment Extraction (`_extract_non_overlapping_returns`): h-영업일 간격 비중첩 위상 전략 수익률에서
   유효 표본 크기(`T_eff = floor(N / h)`)와 고차 모멘트(왜도, 피어슨 첨도)를 추출.
4. Null Expected Max Sharpe (`_compute_expected_maximum_sharpe`): 보유 주기 척도로 환산된 시행 간 샤프 분산과
   누적 시행 수(K)에 극단치 이론(False Strategy Theorem)을 적용해 귀무 기대 최대 샤프(`SR_0`) 산출.
5. DSR Probability & Judgment (`_compute_deflated_sharpe_probability`): `metrics.signal_sharpe` 연율화 샤프를
   보유 주기 척도로 역변환하고 비정규성 보정 표준오차를 적용해 DSR 확률 및 과적합 여부(`Dict[str, Any]`) 반환.

주요 기능:
- [Effective Sample Size Control] T+h 중첩 수익률의 자기상관 부풀림을 배제한 `floor(N / h)` 유효 표본 수 강제.
- [Scale Alignment] 연율화 샤프(`sqrt(252 / h)`)를 보유 주기 단위로 역변환하여 Lo-Mertens 표준오차 척도 정합성 확보.
- [Selection Bias Deflation] 탐색 횟수(K)가 누적될수록 귀무 기대 최대 샤프(`SR_0`) 기준선을 상향해 우연한 고점 채택 차단.

Usage:
    from src.model.optimization.overfit_oof_dsr import evaluate_oof_dsr_overfit

    dsr_report = evaluate_oof_dsr_overfit(
        y_true=y_oof,
        y_pred=candidate_oof_predictions,
        trial_sharpes=accumulated_trial_sharpes,
    )
"""

import logging
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.model.evaluation import metrics

# ==============================================================================
# [Constants & Configuration]
# ==============================================================================
# Module Logger Configuration
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스

# OOF Deflated Sharpe Ratio (DSR) Guardrail Constants
DEFAULT_MIN_DSR_PROBABILITY: float = 0.80  # 비과적합 판정을 위한 최소 요구 DSR 확률 임계치
ANNUAL_TRADING_DAYS: float = 252.0  # signal_sharpe 호출 및 보유 주기 척도 역변환용 연간 영업일 수
MIN_PHASE_OBSERVATIONS: int = 5  # 최소 시계열 길이 검증 및 고차 모멘트 추정 안정성 방어용 최소 비중첩 표본 수


# ==============================================================================
# [Public API Functions]
# ==============================================================================
def evaluate_oof_dsr_overfit(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    trial_sharpes: Sequence[float],
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY,
) -> Dict[str, Any]:
    """누적 탐색 시행의 다중검정 선택 편향과 수익률 왜도·첨도를 보정한 OOF DSR을 산출해 과적합 위험을 판정합니다.

    중첩 예측 호라이즌(`forecast_horizon`)으로 인한 표본 크기 부풀림을 방지하기 위해
    유효 표본 수 `T_eff = floor(N / forecast_horizon)`와 보유 주기(`h`영업일) 척도로 정합화된 샤프 지수를
    적용하며, 산출된 DSR 확률이 `min_dsr_probability` 미만이면 과적합 위험(`is_overfit=True`)으로 판정합니다.

    Args:
        y_true (Union[pd.Series, np.ndarray]): 실현 OOF 타깃 수익률 1차원 시계열, shape `(N,)`.
        y_pred (Union[pd.Series, np.ndarray]): 후보 앙상블의 OOF 예측 1차원 시계열, shape `(N,)`.
        trial_sharpes (Sequence[float]): 현재 시행까지 누적된 연율화 `signal_sharpe` 이력 시퀀스(길이 `K >= 1`).
        forecast_horizon (int): 타깃 수익률 예측 호라이즌 영업일 수(`h`). 기본값은 `DEFAULT_FORECAST_HORIZON`(20).
        min_dsr_probability (float): 비과적합 승인을 위한 최소 DSR 확률 임계치 `(0.0, 1.0)`.
            기본값은 `DEFAULT_MIN_DSR_PROBABILITY`(0.80).

    Returns:
        Dict[str, Any]: OOF DSR 과적합 검증 판정 패키지 딕셔너리.
            - "is_overfit" (bool): 과적합 위험 판정 여부 (`dsr_probability < min_dsr_probability`).
            - "dsr_probability" (float): 다중검정 및 비정규성 보정 후 귀무 기준선을 초과할 확률 `[0.0, 1.0]`.
            - "candidate_sharpe" (float): 보유 주기(`h`영업일) 척도로 환산된 후보 전략 샤프 지수.
            - "expected_max_sharpe" (float): 극단치 이론 기반 보유 주기 척도 귀무 기대 최대 샤프(`SR_0`).
            - "num_trials" (int): 선택 편향 보정에 반영된 총 누적 탐색 시행 횟수(`K`).

    Raises:
        ValueError: 시계열 차원·인덱스·결측치 정합성이 위배되거나, 유효 비중첩 표본 수가
            `MIN_PHASE_OBSERVATIONS` 미만일 때, 또는 `trial_sharpes`·파라미터 범위가 유효하지 않은 경우.
    """
    # [설계 의도] 다중검정 통계량 연산 전 시계열 정합성, 유효 표본 하한 및 하이퍼파라미터 범위를 선제 검증함
    _validate_dsr_inputs(
        y_true=y_true,
        y_pred=y_pred,
        trial_sharpes=trial_sharpes,
        forecast_horizon=forecast_horizon,
        min_dsr_probability=min_dsr_probability,
    )

    # [설계 의도] T+h 중첩 자기상관으로 인한 표준오차 과소추정을 막기 위해 비중첩 위상 표본에서 ESS와 왜도·첨도를 추출함
    effective_sample_size, return_skewness, return_kurtosis = (
        _extract_non_overlapping_returns(
            y_true=y_true,
            y_pred=y_pred,
            forecast_horizon=forecast_horizon,
        )
    )

    # [설계 의도] 누적 탐색 횟수(K)와 시행 간 샤프 산포를 반영하여 우연에 의해 기대되는 최대 샤프 기준선(SR_0)을 산출함
    expected_max_sharpe: float = _compute_expected_maximum_sharpe(
        trial_sharpes=trial_sharpes,
        forecast_horizon=forecast_horizon,
    )

    # [설계 의도] 보유 주기 척도 후보 샤프와 비정규성 보정 표준오차를 결합하여 귀무 기준선 초과 확률(DSR)을 계산함
    dsr_probability, candidate_sharpe = _compute_deflated_sharpe_probability(
        y_true=y_true,
        y_pred=y_pred,
        expected_max_sharpe=expected_max_sharpe,
        effective_sample_size=effective_sample_size,
        return_skewness=return_skewness,
        return_kurtosis=return_kurtosis,
        forecast_horizon=forecast_horizon,
    )

    # [설계 의도] 사전 정의된 확률 임계치 미달 시 즉각 과적합으로 표기하여 상위 탐색 루프의 잘못된 고점 갱신을 차단함
    num_trials: int = len(trial_sharpes)
    is_overfit: bool = bool(dsr_probability < float(min_dsr_probability))

    dsr_evaluation_report: Dict[str, Any] = {
        "is_overfit": is_overfit,
        "dsr_probability": float(dsr_probability),
        "candidate_sharpe": float(candidate_sharpe),
        "expected_max_sharpe": float(expected_max_sharpe),
        "num_trials": num_trials,
    }
    return dsr_evaluation_report


# ==============================================================================
# [Internal Helper Functions]
# ==============================================================================
def _validate_dsr_inputs(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    trial_sharpes: Sequence[float],
    forecast_horizon: int,
    min_dsr_probability: float,
) -> None:
    """타깃·예측 시계열, 누적 시행 샤프 시퀀스, 최소 DSR 확률 임계치 및 예측 호라이즌 규격을 검증합니다."""
    # [설계 의도] bool은 Python에서 int의 서브클래스이므로 명시적으로 배제하고 양의 정수 호라이즌만 허용함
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

    # [설계 의도] 정규분포 누적확률(CDF) 기각역으로 작동하는 최소 DSR 확률이 개구간 (0.0, 1.0) 내에 있는지 검증함
    if (
        isinstance(min_dsr_probability, bool)
        or not isinstance(min_dsr_probability, (int, float))
        or not np.isfinite(float(min_dsr_probability))
        or not (0.0 < float(min_dsr_probability) < 1.0)
    ):
        error_message = (
            "min_dsr_probability must be a finite float in (0.0, 1.0) "
            f"(default={DEFAULT_MIN_DSR_PROBABILITY}), got {min_dsr_probability!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 두 입력이 모두 pandas Series인 경우 시점 인덱스 불일치로 인한 교차 시점 오매칭을 차단함
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        if not y_true.index.equals(y_pred.index):
            error_message = "y_true and y_pred Series indices must match exactly."
            logger.error(error_message)
            raise ValueError(error_message)

    if y_true is None or y_pred is None:
        error_message = "y_true and y_pred must not be None."
        logger.error(error_message)
        raise ValueError(error_message)

    try:
        y_true_array: np.ndarray = np.asarray(y_true, dtype=np.float64)
        y_pred_array: np.ndarray = np.asarray(y_pred, dtype=np.float64)
    except (TypeError, ValueError) as conversion_error:
        error_message = (
            f"y_true and y_pred must be convertible to float64 arrays: {conversion_error}"
        )
        logger.error(error_message)
        raise ValueError(error_message) from conversion_error

    # [설계 의도] 1차원 시계열 형태, 동일 관측치 개수 및 결측·무한대 부재 여부를 전수 점검함
    if y_true_array.ndim != 1 or y_pred_array.ndim != 1:
        error_message = (
            "y_true and y_pred must be 1D sequences, "
            f"got shapes {y_true_array.shape} and {y_pred_array.shape}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if y_true_array.shape[0] != y_pred_array.shape[0]:
        error_message = (
            "y_true and y_pred must have the same length, "
            f"got {y_true_array.shape[0]} and {y_pred_array.shape[0]}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if not np.all(np.isfinite(y_true_array)) or not np.all(np.isfinite(y_pred_array)):
        error_message = "y_true and y_pred must contain only finite values without NaN or Inf."
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 비중첩 유효 표본 크기(floor(N / h))가 왜도·첨도 추정에 필요한 최소 관측치 수 이상인지 검증함
    effective_sample_size: int = int(y_true_array.shape[0] // forecast_horizon)
    if effective_sample_size < MIN_PHASE_OBSERVATIONS:
        error_message = (
            f"Effective non-overlapping sample size floor(N / h)={effective_sample_size} "
            f"must be at least {MIN_PHASE_OBSERVATIONS} "
            f"(requires N >= {forecast_horizon * MIN_PHASE_OBSERVATIONS}, got N={y_true_array.shape[0]})."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 문자열 등 비수치 시퀀스 유입을 막고 최소 1회 이상의 유한한 누적 시행 샤프 기록을 강제함
    if (
        not isinstance(trial_sharpes, Sequence)
        or isinstance(trial_sharpes, (str, bytes))
        or len(trial_sharpes) < 1
    ):
        error_message = "trial_sharpes must be a non-empty numeric sequence."
        logger.error(error_message)
        raise ValueError(error_message)

    try:
        trial_sharpe_array: np.ndarray = np.asarray(trial_sharpes, dtype=np.float64)
    except (TypeError, ValueError) as conversion_error:
        error_message = (
            f"trial_sharpes must contain valid numeric values: {conversion_error}"
        )
        logger.error(error_message)
        raise ValueError(error_message) from conversion_error

    if trial_sharpe_array.ndim != 1 or not np.all(np.isfinite(trial_sharpe_array)):
        error_message = "trial_sharpes must be a 1D sequence of finite numeric values."
        logger.error(error_message)
        raise ValueError(error_message)


def _extract_non_overlapping_returns(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    forecast_horizon: int,
) -> Tuple[int, float, float]:
    """중첩 호라이즌 자기상관을 제거한 비중첩 위상 전략 수익률 표본으로부터 유효 표본 수와 왜도·첨도를 산출합니다."""
    y_true_array: np.ndarray = np.asarray(y_true, dtype=np.float64)
    y_pred_array: np.ndarray = np.asarray(y_pred, dtype=np.float64)

    # [설계 의도] 중첩 표본 부풀림을 배제한 보수적 유효 표본 크기 T_eff = floor(N / h)를 산출함
    effective_sample_size: int = int(y_true_array.shape[0] // forecast_horizon)
    if effective_sample_size < MIN_PHASE_OBSERVATIONS:
        error_message: str = (
            f"Effective sample size ({effective_sample_size}) must be at least "
            f"{MIN_PHASE_OBSERVATIONS}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # [설계 의도] 방향성 예측 부호와 실현 수익률의 곱으로 시점별 전략 수익률을 구성한 뒤,
    # 시작 위상 편향(Phase-Anchoring Bias)을 억제하기 위해 h개의 비중첩 위상별 고차 모멘트를 평균함
    strategy_returns: np.ndarray = np.sign(y_pred_array) * y_true_array
    phase_skewness_values: List[float] = []
    phase_kurtosis_values: List[float] = []

    for phase_offset in range(forecast_horizon):
        phase_returns: np.ndarray = strategy_returns[phase_offset::forecast_horizon]
        if phase_returns.shape[0] < MIN_PHASE_OBSERVATIONS:
            continue

        # [설계 의도] 상수 시계열 위상에서 발생하는 정밀도 손실(Catastrophic Cancellation) 및 NaN 전파를 방어함
        if float(np.ptp(phase_returns)) <= 0.0 or np.allclose(
            phase_returns, phase_returns[0]
        ):
            continue

        phase_skew: float = float(skew(phase_returns, bias=False))
        # [설계 의도] Bailey & López de Prado(2014) 표준오차 수식((gamma_4 - 1) / 4)과의 정합성을 위해
        # 정규분포 기준값이 3.0인 피어슨 첨도(fisher=False)를 산출함
        phase_kurt: float = float(kurtosis(phase_returns, fisher=False, bias=False))
        if np.isfinite(phase_skew) and np.isfinite(phase_kurt):
            phase_skewness_values.append(phase_skew)
            phase_kurtosis_values.append(phase_kurt)

    # [설계 의도] 모든 예측이 0이거나 상수여서 유효 위상 모멘트가 없는 퇴화 케이스에는 정규분포 귀무 모멘트(0.0, 3.0)로 대체함
    if not phase_skewness_values:
        return effective_sample_size, 0.0, 3.0

    mean_skewness: float = float(np.mean(phase_skewness_values))
    mean_kurtosis: float = float(np.mean(phase_kurtosis_values))
    return effective_sample_size, mean_skewness, mean_kurtosis


def _compute_expected_maximum_sharpe(
    trial_sharpes: Sequence[float],
    forecast_horizon: int,
) -> float:
    """누적 시행 횟수(K)와 시행 간 샤프 분산에 극단치 이론을 적용하여 귀무 기대 최대 샤프(SR_0)를 계산합니다."""
    trial_sharpe_array: np.ndarray = np.asarray(trial_sharpes, dtype=np.float64)
    num_trials: int = int(trial_sharpe_array.shape[0])

    # [설계 의도] 단일 시행(K=1)에서는 다중검정 선택 편향이 존재하지 않으므로 귀무 기대 최대 샤프를 0.0으로 반환함
    if num_trials <= 1:
        return 0.0

    # [설계 의도] 연율화 기준 누적 샤프 시퀀스를 sqrt(252 / h)로 나누어 보유 주기(h영업일) 척도로 정합화함
    annualization_scale: float = float(
        np.sqrt(ANNUAL_TRADING_DAYS / float(forecast_horizon))
    )
    period_trial_sharpes: np.ndarray = trial_sharpe_array / annualization_scale

    cross_trial_sharpe_std: float = float(np.std(period_trial_sharpes, ddof=1))
    if cross_trial_sharpe_std <= 0.0 or not np.isfinite(cross_trial_sharpe_std):
        return 0.0

    # [설계 의도] False Strategy Theorem(극단치 이론 검벨 점근 근사)에 따라 K회 독립 시행의 기대 최대 Z-점수를 산출함
    euler_mascheroni: float = float(np.euler_gamma)
    quantile_standard: float = float(norm.ppf(1.0 - (1.0 / float(num_trials))))
    quantile_shifted: float = float(
        norm.ppf(1.0 - (1.0 / (float(num_trials) * float(np.e))))
    )
    expected_max_z_score: float = (
        (1.0 - euler_mascheroni) * quantile_standard
        + euler_mascheroni * quantile_shifted
    )

    expected_max_sharpe: float = cross_trial_sharpe_std * expected_max_z_score
    return float(expected_max_sharpe)


def _compute_deflated_sharpe_probability(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    expected_max_sharpe: float,
    effective_sample_size: int,
    return_skewness: float,
    return_kurtosis: float,
    forecast_horizon: int,
) -> Tuple[float, float]:
    """보유 주기 척도로 환산된 후보 샤프와 비정규성 보정 표준오차로 SR_0 초과 확률(DSR)을 산출합니다."""
    y_true_array: np.ndarray = np.asarray(y_true, dtype=np.float64)
    y_pred_array: np.ndarray = np.asarray(y_pred, dtype=np.float64)

    # [설계 의도] 평가 계층의 표준 signal_sharpe로 연율화 샤프를 산출한 뒤 sqrt(252 / h)로 나누어 보유 주기 척도로 환산함
    annualized_sharpe: float = float(
        metrics.signal_sharpe(
            y_true_array,
            y_pred_array,
            forecast_horizon,
            ANNUAL_TRADING_DAYS,
        )
    )
    if not np.isfinite(annualized_sharpe):
        annualized_sharpe = 0.0

    annualization_scale: float = float(
        np.sqrt(ANNUAL_TRADING_DAYS / float(forecast_horizon))
    )
    candidate_sharpe: float = annualized_sharpe / annualization_scale

    # [설계 의도] 왜도(gamma_3)와 피어슨 첨도(gamma_4)를 반영한 Mertens(2002) 비정규 샤프 추정량 분산을 산출하되,
    # 소표본 불편 추정 오차로 인한 음수 분산을 방어하기 위해 최소 양수 분자 하한을 보장함
    variance_numerator: float = (
        1.0
        - (return_skewness * candidate_sharpe)
        + (((return_kurtosis - 1.0) / 4.0) * (candidate_sharpe ** 2))
    )
    degrees_of_freedom: float = float(effective_sample_size - 1)
    if variance_numerator <= 0.0 or degrees_of_freedom <= 0.0:
        dsr_probability: float = 1.0 if candidate_sharpe > expected_max_sharpe else 0.0
        return dsr_probability, float(candidate_sharpe)

    sharpe_standard_error: float = float(
        np.sqrt(variance_numerator / degrees_of_freedom)
    )
    deflated_z_score: float = (
        candidate_sharpe - expected_max_sharpe
    ) / sharpe_standard_error
    dsr_probability = float(norm.cdf(deflated_z_score))

    return dsr_probability, float(candidate_sharpe)