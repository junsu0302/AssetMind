"""과적합 검증 코어 모듈(PBO, OOF DSR, Purged Bootstrap, OverfitValidator) 공용 입력 검증 헬퍼를 제공합니다."""

import logging
from typing import Any, NoReturn, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ==============================================================================
# Constants & Configuration
# ==============================================================================
logger: logging.Logger = logging.getLogger(__name__)  # 공용 입력 검증 기본 구조화 로거


# ==============================================================================
# Public API Functions
# ==============================================================================
def validate_bool(
    value: Any,
    name: str,
    *,
    active_logger: Optional[logging.Logger] = None,
) -> bool:
    """값이 엄격한 파이썬 ``bool`` 타입인지 검증하고 반환합니다.

    Args:
        value (Any): 검증할 불리언 후보 값.
        name (str): 오류 메시지에 표기할 파라미터 이름.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Returns:
        bool: 검증을 통과한 ``bool`` 값.

    Raises:
        ValueError: 값이 ``bool`` 인스턴스가 아닌 경우 발생.
    """
    # 1. 비불리언(정수·문자열 등) 암묵적 진리값 변환 차단
    if not isinstance(value, bool):
        _log_and_raise(
            f"{name} must be a bool, got {value!r}.",
            active_logger=active_logger,
        )
    return value


def validate_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
    even: bool = False,
    active_logger: Optional[logging.Logger] = None,
) -> int:
    """불리언을 배제한 정수 타입과 선택적 경계·짝수 조건을 검증하고 ``int``로 반환합니다.

    Args:
        value (Any): 검증할 정수 후보 값.
        name (str): 오류 메시지에 표기할 파라미터 이름.
        min_value (Optional[int]): 허용 최소 정수(포함). ``None``이면 하한 검사를 생략합니다.
        max_value (Optional[int]): 허용 최대 정수(포함). ``None``이면 상한 검사를 생략합니다.
        even (bool): ``True``이면 짝수 여부를 추가 검증합니다.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Returns:
        int: 검증을 통과한 표준 파이썬 ``int`` 값.

    Raises:
        ValueError: 값이 불리언이거나 정수가 아니며, 경계 또는 짝수 조건을 위배할 때 발생.
    """
    # 1. 불리언(bool / np.bool_) 배제 및 정수형 여부 검증
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        _log_and_raise(
            f"{name} must be an integer, got {value!r}.",
            active_logger=active_logger,
        )

    int_value: int = int(value)

    # 2. 선택적 하한·상한·짝수 불변식 검증
    below_min: bool = min_value is not None and int_value < min_value
    above_max: bool = max_value is not None and int_value > max_value
    fails_even: bool = even and (int_value % 2 != 0)

    if below_min or above_max or fails_even:
        parity_label: str = "even integer" if even else "integer"
        if min_value is not None and max_value is not None:
            constraint = f"in [{min_value}, {max_value}]"
        elif min_value is not None:
            constraint = f">= {min_value}"
        elif max_value is not None:
            constraint = f"<= {max_value}"
        else:
            constraint = ""
        suffix = f" {constraint}" if constraint else ""
        _log_and_raise(
            f"{name} must be an {parity_label}{suffix}, got {value!r}.",
            active_logger=active_logger,
        )

    return int_value


def validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
    active_logger: Optional[logging.Logger] = None,
) -> float:
    """불리언을 배제한 유한 실수 여부와 선택적 구간 경계를 검증하고 ``float``로 반환합니다.

    Args:
        value (Any): 검증할 수치 후보 값.
        name (str): 오류 메시지에 표기할 파라미터 이름.
        min_value (Optional[float]): 허용 하한. ``None``이면 하한 검사를 생략합니다.
        max_value (Optional[float]): 허용 상한. ``None``이면 상한 검사를 생략합니다.
        min_inclusive (bool): ``True``이면 ``>= min_value``, ``False``이면 ``> min_value``를 강제합니다.
        max_inclusive (bool): ``True``이면 ``<= max_value``, ``False``이면 ``< max_value``를 강제합니다.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Returns:
        float: 검증을 통과한 유한 ``float`` 값.

    Raises:
        ValueError: 값이 불리언·비수치·비유한(NaN/Inf)이거나 허용 구간을 벗어날 때 발생.
    """
    # 1. 불리언 배제, 수치형 및 유한성 선제 검증 (초대형 int의 float 변환 OverflowError도 ValueError로 통일)
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        _log_and_raise(
            f"{name} must be a finite float, got {value!r}.",
            active_logger=active_logger,
        )

    try:
        float_value: float = float(value)
    except OverflowError as overflow_error:
        _log_and_raise(
            f"{name} must be a finite float, got {value!r}.",
            active_logger=active_logger,
            cause=overflow_error,
        )

    if not np.isfinite(float_value):
        _log_and_raise(
            f"{name} must be a finite float, got {value!r}.",
            active_logger=active_logger,
        )

    # 2. 하한·상한 개폐구간 경계 검증
    fails_min: bool = min_value is not None and (
        float_value < min_value if min_inclusive else float_value <= min_value
    )
    fails_max: bool = max_value is not None and (
        float_value > max_value if max_inclusive else float_value >= max_value
    )

    if fails_min or fails_max:
        if min_value is not None and max_value is not None:
            left_bracket = "[" if min_inclusive else "("
            right_bracket = "]" if max_inclusive else ")"
            range_desc = f"in {left_bracket}{min_value}, {max_value}{right_bracket}"
        elif min_value is not None:
            op = ">=" if min_inclusive else ">"
            range_desc = f"{op} {min_value}"
        else:
            op = "<=" if max_inclusive else "<"
            range_desc = f"{op} {max_value}"
        _log_and_raise(
            f"{name} must be a finite float {range_desc}, got {value!r}.",
            active_logger=active_logger,
        )

    return float_value


def validate_pbo_thresholds(
    warning_pbo: Any,
    max_pbo: Any,
    *,
    active_logger: Optional[logging.Logger] = None,
) -> Tuple[float, float]:
    """CSCV PBO 경고·확정 임계치의 유한성과 ``0 < warning_pbo < max_pbo < 1`` 순서를 검증합니다.

    Args:
        warning_pbo (Any): 과적합 주의 경고 PBO 임계치 후보 값.
        max_pbo (Any): 과적합 확정 판정 PBO 임계치 후보 값.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Returns:
        Tuple[float, float]: 검증된 ``(warning_pbo, max_pbo)`` 실수 쌍.

    Raises:
        ValueError: 두 임계치 중 하나라도 유한 실수가 아니거나 ``0 < warning_pbo < max_pbo < 1`` 위배 시 발생.
    """
    # 1. 두 임계치의 유한 실수 여부(OverflowError 포함) 및 엄격 순서 불변식(0 < warning_pbo < max_pbo < 1) 일괄 확인
    if (
        isinstance(warning_pbo, (bool, np.bool_))
        or isinstance(max_pbo, (bool, np.bool_))
        or not isinstance(warning_pbo, (int, float, np.integer, np.floating))
        or not isinstance(max_pbo, (int, float, np.integer, np.floating))
    ):
        _log_and_raise(
            "warning_pbo and max_pbo must be finite floats satisfying "
            f"0 < warning_pbo < max_pbo < 1, got warning_pbo={warning_pbo!r}, "
            f"max_pbo={max_pbo!r}.",
            active_logger=active_logger,
        )

    try:
        warning_value: float = float(warning_pbo)
        max_value: float = float(max_pbo)
    except OverflowError as overflow_error:
        _log_and_raise(
            "warning_pbo and max_pbo must be finite floats satisfying "
            f"0 < warning_pbo < max_pbo < 1, got warning_pbo={warning_pbo!r}, "
            f"max_pbo={max_pbo!r}.",
            active_logger=active_logger,
            cause=overflow_error,
        )

    if (
        not np.isfinite(warning_value)
        or not np.isfinite(max_value)
        or not (0.0 < warning_value < max_value < 1.0)
    ):
        _log_and_raise(
            "warning_pbo and max_pbo must be finite floats satisfying "
            f"0 < warning_pbo < max_pbo < 1, got warning_pbo={warning_pbo!r}, "
            f"max_pbo={max_pbo!r}.",
            active_logger=active_logger,
        )

    return warning_value, max_value


def validate_optional_callable(
    func: Any,
    name: str,
    *,
    active_logger: Optional[logging.Logger] = None,
) -> None:
    """선택적 콜백 인자가 ``None``이거나 호출 가능한 객체인지 검증합니다.

    Args:
        func (Any): 검증할 선택적 콜백 객체.
        name (str): 오류 메시지에 표기할 파라미터 이름.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Raises:
        ValueError: ``func``가 ``None``이 아니면서 호출 불가능(non-callable)한 경우 발생.
    """
    # 1. None이 아닌 인자의 callable 프로토콜 충족 여부 확인
    if func is not None and not callable(func):
        _log_and_raise(
            f"{name} must be callable or None, got {type(func).__name__}.",
            active_logger=active_logger,
        )


def validate_aligned_1d_series(
    first: Any,
    second: Any,
    *,
    first_name: str,
    second_name: str,
    active_logger: Optional[logging.Logger] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """두 1차원 시계열의 비결측, Series 인덱스 일치, 길이 일치 및 유한성을 검증하고 float64 배열 쌍을 반환합니다.

    Args:
        first (Any): 기준 1차원 시계열 (예: ``y_true``).
        second (Any): 비교 1차원 시계열 (예: ``y_pred`` 또는 ``candidate_predictions``).
        first_name (str): 기준 시계열 파라미터 이름.
        second_name (str): 비교 시계열 파라미터 이름.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Returns:
        Tuple[np.ndarray, np.ndarray]: 검증된 1차원 ``float64`` 배열 쌍 ``(first_array, second_array)``.

    Raises:
        ValueError: ``None`` 입력, Series 인덱스 불일치, 비수치 변환 실패, 1차원 외 차원,
            길이 불일치, 또는 NaN/Inf 포함 시 발생.
    """
    # 1. None 입력 차단 및 pandas Series 쌍의 시점 인덱스 일치 검증
    if first is None or second is None:
        _log_and_raise(
            f"{first_name} and {second_name} must not be None.",
            active_logger=active_logger,
        )

    if isinstance(first, pd.Series) and isinstance(second, pd.Series):
        if not first.index.equals(second.index):
            _log_and_raise(
                f"{first_name} and {second_name} Series indices must match exactly.",
                active_logger=active_logger,
            )

    # 2. float64 배열 변환 및 1차원 형태·길이 일치·전수 유한성 점검
    try:
        first_array: np.ndarray = np.asarray(first, dtype=np.float64)
        second_array: np.ndarray = np.asarray(second, dtype=np.float64)
    except (TypeError, ValueError) as conversion_error:
        _log_and_raise(
            f"{first_name} and {second_name} must be numeric and convertible to "
            f"float64 arrays: {conversion_error}",
            active_logger=active_logger,
            cause=conversion_error,
        )

    if first_array.ndim != 1 or second_array.ndim != 1:
        _log_and_raise(
            f"{first_name} and {second_name} must be 1D sequences, "
            f"got shapes {first_array.shape} and {second_array.shape}.",
            active_logger=active_logger,
        )

    if first_array.shape[0] != second_array.shape[0]:
        _log_and_raise(
            f"{first_name} and {second_name} must have the same length "
            f"({second_name} length {second_array.shape[0]} must match "
            f"{first_name} length {first_array.shape[0]}).",
            active_logger=active_logger,
        )

    if not np.all(np.isfinite(first_array)) or not np.all(
        np.isfinite(second_array)
    ):
        _log_and_raise(
            f"{first_name} and {second_name} must contain only finite values "
            "without NaN or Inf.",
            active_logger=active_logger,
        )

    return first_array, second_array


def validate_aligned_1d_and_2d(
    y_true: Any,
    matrix: Any,
    *,
    y_name: str = "y_true",
    matrix_name: str = "trial_predictions",
    active_logger: Optional[logging.Logger] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """1차원 타깃 시계열과 2차원 예측 행렬의 인덱스·차원·행 길이·유한성을 검증하고 float64 쌍을 반환합니다.

    Args:
        y_true (Any): 실현 타깃 1차원 시계열, shape ``(N,)``.
        matrix (Any): 후보 시행별 예측 2차원 행렬, shape ``(N, K)``.
        y_name (str): 타깃 파라미터 이름. 기본값 ``"y_true"``.
        matrix_name (str): 예측 행렬 파라미터 이름. 기본값 ``"trial_predictions"``.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Returns:
        Tuple[np.ndarray, np.ndarray]: 검증된 1차원 타깃과 2차원 예측 행렬의 ``float64`` 쌍.

    Raises:
        ValueError: ``None``·문자열 입력, Series/DataFrame 인덱스 불일치, float64 변환 실패,
            1D/2D 차원 위배, 행 길이 불일치, 또는 NaN/Inf 포함 시 발생.
    """
    # 1. None·문자열·바이트 유입 차단 및 pandas Series-DataFrame 인덱스 일치 검증
    if (
        y_true is None
        or matrix is None
        or isinstance(y_true, (str, bytes))
        or isinstance(matrix, (str, bytes))
    ):
        _log_and_raise(
            f"{y_name} and {matrix_name} must be valid numeric array-like objects.",
            active_logger=active_logger,
        )

    if isinstance(y_true, pd.Series) and isinstance(matrix, pd.DataFrame):
        if not y_true.index.equals(matrix.index):
            _log_and_raise(
                f"{y_name} Series index and {matrix_name} DataFrame index must match exactly.",
                active_logger=active_logger,
            )

    # 2. float64 변환 및 1D 타깃·2D 행렬 차원·행 길이 일치·전수 유한성 점검
    try:
        y_true_values: np.ndarray = np.asarray(y_true, dtype=np.float64)
        pred_matrix: np.ndarray = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as conversion_error:
        _log_and_raise(
            f"{y_name} and {matrix_name} must be convertible to float64: {conversion_error}",
            active_logger=active_logger,
            cause=conversion_error,
        )

    if y_true_values.ndim != 1:
        _log_and_raise(
            f"{y_name} must be a 1D sequence, got shape {y_true_values.shape}.",
            active_logger=active_logger,
        )

    if pred_matrix.ndim != 2:
        _log_and_raise(
            f"{matrix_name} must be a 2D array-like of shape (N, K), "
            f"got shape {pred_matrix.shape}.",
            active_logger=active_logger,
        )

    if pred_matrix.shape[0] != y_true_values.shape[0]:
        _log_and_raise(
            f"{matrix_name} row count ({pred_matrix.shape[0]}) "
            f"must match {y_name} length ({y_true_values.shape[0]}).",
            active_logger=active_logger,
        )

    if not np.all(np.isfinite(y_true_values)) or not np.all(
        np.isfinite(pred_matrix)
    ):
        _log_and_raise(
            f"{y_name} and {matrix_name} must contain only finite values without NaN or Inf.",
            active_logger=active_logger,
        )

    return y_true_values, pred_matrix


def validate_non_empty_1d_numeric(
    values: Any,
    name: str,
    *,
    active_logger: Optional[logging.Logger] = None,
) -> np.ndarray:
    """문자열·바이트를 배제한 비공백 1차원 유한 수치 시퀀스를 검증하고 ``float64`` 배열로 반환합니다.

    Args:
        values (Any): 검증할 1차원 수치 시퀀스 (``Sequence``, ``np.ndarray``, ``pd.Series``).
        name (str): 오류 메시지에 표기할 파라미터 이름.
        active_logger (Optional[logging.Logger]): 오류 기록용 로거 (미지정 시 모듈 기본 로거).

    Returns:
        np.ndarray: 검증된 비공백 1차원 ``float64`` 유한 배열.

    Raises:
        ValueError: 컨테이너 타입 부적합, 문자열/바이트 유입, float64 변환 실패,
            1차원 외 차원, 빈 배열, 또는 NaN/Inf 포함 시 발생.
    """
    # 1. 문자열·바이트 및 비시퀀스 컨테이너 유입 선제 차단
    if (
        not isinstance(values, (Sequence, np.ndarray, pd.Series))
        or isinstance(values, (str, bytes))
    ):
        _log_and_raise(
            f"{name} must be a non-empty 1D numeric sequence (not str or bytes).",
            active_logger=active_logger,
        )

    # 2. float64 변환 및 비공백 1차원 전수 유한성 검증
    try:
        numeric_array: np.ndarray = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as conversion_error:
        _log_and_raise(
            f"{name} must contain valid numeric values convertible to float64: "
            f"{conversion_error}",
            active_logger=active_logger,
            cause=conversion_error,
        )

    if (
        numeric_array.ndim != 1
        or numeric_array.shape[0] < 1
        or not np.all(np.isfinite(numeric_array))
    ):
        _log_and_raise(
            f"{name} must be a non-empty 1D sequence of finite numeric values.",
            active_logger=active_logger,
        )

    return numeric_array


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _log_and_raise(
    message: str,
    *,
    active_logger: Optional[logging.Logger] = None,
    cause: Optional[BaseException] = None,
) -> NoReturn:
    """오류 메시지를 활성 로거에 기록한 뒤 일관된 ValueError를 발생시킵니다."""
    # 1. 호출 모듈 로거(미지정 시 기본 로거)에 오류 기록 후 원인 예외 체이닝 여부에 따라 ValueError 송출
    target_logger: logging.Logger = active_logger or logger
    target_logger.error(message)
    if cause is not None:
        raise ValueError(message) from cause
    raise ValueError(message)
