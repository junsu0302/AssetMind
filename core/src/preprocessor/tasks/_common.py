"""전처리 태스크 전반에서 공용으로 사용하는 수치 임계치·결측 경계·인과 IQR·축 정합성 헬퍼 모듈."""

import math
import sys
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 숨은 0 결측 및 양수 필수 가격 컬럼 판별 상수
HIDDEN_ZERO_EPSILON: float = 1e-8  # 숨은 0 결측 및 극소 분산 판정 절대값 임계치
POSITIVE_PRICE_SUFFIXES: tuple[str, ...] = ("_open", "_high", "_low", "_close")  # 양수 필수 가격 컬럼 접미사
POSITIVE_PRICE_BARE_NAMES: frozenset[str] = frozenset({"open", "high", "low", "close"})  # 접두사 없는 단일 가격 컬럼명

# 인과 롤링 IQR 기본 설정 및 사분위 확률 상수
DEFAULT_IQR_MULTIPLIER: float = 1.5  # 인과 IQR 상하한 기본 확장 배수
DEFAULT_IQR_WINDOW_SIZE: int = 20  # 인과 롤링 IQR 기본 과거 윈도우 크기(거래일)
DEFAULT_IQR_MIN_PERIODS: int = 4  # 인과 IQR 경계 산출 최소 과거 유효 관측치 수
QUARTILE_LOWER: float = 0.25  # 1사분위수(Q1) 분위 확률
QUARTILE_UPPER: float = 0.75  # 3사분위수(Q3) 분위 확률


# ==============================================================================
# Public API Functions
# ==============================================================================
def is_positive_price_column(
    column_name: object,
    price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
) -> bool:
    """컬럼명이 양수 필수 가격 컬럼명 또는 지정 가격 접미사와 일치하는지 판정한다.

    숨은 0 결측 판별과 인과 IQR 공간 분리(가격 로그 수익률 공간 vs 비가격 레벨 공간)의
    단일 진실 공급원(SSOT)으로 사용한다.

    Args:
        column_name (object): 판별할 데이터프레임 컬럼명.
        price_suffixes (Sequence[str], optional): 양수 필수 가격 컬럼으로 판정할 접미사 목록.
            기본값은 ``POSITIVE_PRICE_SUFFIXES``.

    Returns:
        bool: 양수 필수 가격 컬럼이면 ``True``, 아니면 ``False``.
    """
    # 1. 소문자 정규화 후 단일 가격명 집합 또는 가격 접미사 일치 여부 반환
    col_lower = str(column_name).lower()
    if col_lower in POSITIVE_PRICE_BARE_NAMES:
        return True
    normalized_suffixes = tuple(str(suffix).lower() for suffix in price_suffixes)
    return bool(normalized_suffixes) and col_lower.endswith(normalized_suffixes)


def identify_hidden_zero_mask(
    df: pd.DataFrame,
    *,
    price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
) -> pd.DataFrame:
    """양수 필수 가격 컬럼에 한해 숨은 0 결측(|x| < 1e-8) 불리언 마스크를 생성한다.

    ``change_rate``, ``change_price``, ``volume``, ``trading_value``, ``value`` 등
    정상적으로 0.0을 가질 수 있는 파생·거래량·거시 지표 컬럼은 항상 ``False``로 보존한다.

    Args:
        df (pd.DataFrame): 숨은 0 결측을 점검할 시계열 데이터프레임.
        price_suffixes (Sequence[str], optional): 양수 필수 가격 컬럼으로 판정할 접미사 목록.
            기본값은 ``POSITIVE_PRICE_SUFFIXES``.

    Returns:
        pd.DataFrame: 원본과 동일한 인덱스·컬럼을 가지며 숨은 0 좌표만 ``True``인 bool 데이터프레임.
    """
    # 1. 원본과 동일한 축의 기본 False 불리언 마스크 초기화
    hidden_zero_mask = pd.DataFrame(False, index=df.index, columns=df.columns, dtype=bool)

    # 2. 양수 필수 가격 컬럼이면서 수치형(bool 제외)인 컬럼만 숨은 0 좌표 마킹
    for col in df.columns:
        if not is_positive_price_column(col, price_suffixes):
            continue
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        col_mask = series.notna() & (series.abs() < HIDDEN_ZERO_EPSILON)
        hidden_zero_mask[col] = col_mask.fillna(False).astype(bool)

    return hidden_zero_mask


def compute_gap_threshold_days(window_size: int, ratio: float) -> int:
    """유효 윈도우 크기와 비율 임계치로 연속 결측 허용 거래일 경계를 산출한다.

    Args:
        window_size (int): 실제 유효 슬라이딩 윈도우 길이(거래일).
        ratio (float): 결측 구간 상한 비율 임계치 (0 < ratio < 1).

    Returns:
        int: 내림 변환된 연속 결측 허용 거래일 수.
    """
    # 1. 윈도우 크기와 비율의 곱을 정수 거래일 수로 변환
    return int(window_size * ratio)


def compute_iqr_bounds(
    numeric_df: pd.DataFrame,
    multiplier: float,
) -> tuple[pd.Series, pd.Series]:
    """수치형 데이터프레임의 컬럼별 IQR 기반 상하한 임계 경계선을 계산한다.

    Args:
        numeric_df (pd.DataFrame): 수치형 컬럼으로 구성된 시계열 데이터프레임.
        multiplier (float): 사분위간 범위(IQR)에 곱할 확장 배수.

    Returns:
        tuple[pd.Series, pd.Series]: 컬럼별 ``(lower_bound, upper_bound)`` 경계 시리즈 튜플.
    """
    # 1. 컬럼별 사분위수(Q1, Q3) 및 사분위간 범위(IQR) 산출
    q1: pd.Series = numeric_df.quantile(QUARTILE_LOWER, axis=0)
    q3: pd.Series = numeric_df.quantile(QUARTILE_UPPER, axis=0)
    iqr: pd.Series = q3 - q1

    # 2. 배수 기반 하한·상한 임계 경계선 반환
    lower_bound: pd.Series = q1 - (multiplier * iqr)
    upper_bound: pd.Series = q3 + (multiplier * iqr)
    return lower_bound, upper_bound


def validate_causal_iqr_params(
    multiplier: float,
    window_size: int,
    min_periods: int,
) -> None:
    """인과 롤링 IQR 파라미터의 수치·정수·범위 불변식을 사전 검증한다.

    Args:
        multiplier (float): 사분위간 범위(IQR) 상하한 확장 배수 (0보다 큰 유한 실수).
        window_size (int): 과거 롤링 윈도우 크기 (1 이상의 정수).
        min_periods (int): 경계 산출 최소 과거 유효 관측치 수 (1 이상의 정수).

    Raises:
        ValueError: 파라미터 타입·부호·유한성 불변식 위반 시.
    """
    # 1. 확장 배수 양수 유한 실수 여부 검증
    if (
        isinstance(multiplier, (bool, np.bool_))
        or not isinstance(multiplier, (int, float, np.integer, np.floating))
        or not math.isfinite(float(multiplier))
        or float(multiplier) <= 0.0
    ):
        raise ValueError(f"multiplier는 0보다 큰 유한 실수여야 합니다 (입력값: {multiplier!r}).")

    # 2. 윈도우 크기·최소 관측치 수 양의 정수 불변식 검증
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or int(window_size) < 1
    ):
        raise ValueError(f"window_size는 1 이상의 정수여야 합니다 (입력값: {window_size!r}).")
    if (
        isinstance(min_periods, (bool, np.bool_))
        or not isinstance(min_periods, (int, np.integer))
        or int(min_periods) < 1
    ):
        raise ValueError(f"min_periods는 1 이상의 정수여야 합니다 (입력값: {min_periods!r}).")


def detect_causal_iqr_outliers(
    df: pd.DataFrame,
    *,
    multiplier: float = DEFAULT_IQR_MULTIPLIER,
    window_size: int = DEFAULT_IQR_WINDOW_SIZE,
    min_periods: int = DEFAULT_IQR_MIN_PERIODS,
    positive_price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
) -> pd.DataFrame:
    """시계열 인과성을 보장하는 공용 롤링 IQR 엔진으로 이상치 불리언 마스크를 생성한다.

    양수 가격 컬럼은 축차 기준가 기반 1일 로그 수익률 공간에서 과거 정제 수익률 버퍼로 경계를
    산출하고, 비가격 수치 컬럼은 레벨 공간에서 ``shift(1)`` 과거 롤링 윈도우로 경계를 산출한다.

    Args:
        df (pd.DataFrame): 이상치를 진단할 시계열 데이터프레임.
        multiplier (float, optional): IQR 상하한 확장 배수. 기본값 1.5.
        window_size (int, optional): 과거 인과 윈도우 길이(거래일). 기본값 20.
        min_periods (int, optional): 경계 확정에 필요한 최소 과거 유효 관측치 수. 기본값 4.
        positive_price_suffixes (Sequence[str], optional): 가격 수익률 공간을 적용할 접미사 목록.
            기본값은 ``POSITIVE_PRICE_SUFFIXES``.

    Returns:
        pd.DataFrame: 원본과 인덱스·컬럼이 1:1 일치하는 bool 이상치 마스크 데이터프레임.

    Raises:
        ValueError: ``multiplier``, ``window_size``, ``min_periods`` 불변식 위반 시.
    """
    # 1. 파라미터 불변식 검증 및 기본 False 마스크 초기화
    validate_causal_iqr_params(multiplier, window_size, min_periods)
    outlier_mask = pd.DataFrame(False, index=df.index, columns=df.columns, dtype=bool)
    if df.empty:
        return outlier_mask

    # 2. 수치형(bool 제외) 컬럼을 가격(수익률 공간)과 비가격(레벨 공간)으로 분리
    price_columns, level_columns = _partition_numeric_columns(df, positive_price_suffixes)

    # 3. 가격 컬럼: 축차 기준가 + 정제 수익률 버퍼 기반 인과 IQR 진단
    for col in price_columns:
        raw_values = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
        col_outliers, _, _ = _run_causal_price_return_iqr(
            raw_values,
            None,
            multiplier=float(multiplier),
            window_size=int(window_size),
            min_periods=int(min_periods),
        )
        outlier_mask[col] = col_outliers

    # 4. 비가격 수치 컬럼: 레벨 공간 과거 롤링(shift(1)) 인과 IQR 진단 (상수 윈도우 ±inf 포함)
    if level_columns:
        level_df = df[level_columns].astype(np.float64)
        lower_bounds, upper_bounds, finite_valid, inf_valid = _compute_causal_level_iqr_bounds(
            level_df,
            multiplier=float(multiplier),
            window_size=int(window_size),
            min_periods=int(min_periods),
        )
        finite_outliers = (
            finite_valid
            & np.isfinite(level_df)
            & ((level_df < lower_bounds) | (level_df > upper_bounds))
        )
        inf_outliers = inf_valid & np.isinf(level_df)
        outlier_mask[level_columns] = (finite_outliers | inf_outliers).astype(bool)

    return outlier_mask


def clip_causal_iqr_outliers(
    df: pd.DataFrame,
    mask: pd.DataFrame,
    *,
    multiplier: float = DEFAULT_IQR_MULTIPLIER,
    window_size: int = DEFAULT_IQR_WINDOW_SIZE,
    min_periods: int = DEFAULT_IQR_MIN_PERIODS,
    positive_price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
) -> pd.DataFrame:
    """진단 마스크가 True인 좌표만 공용 인과 롤링 IQR 상하한 경계로 선택 클리핑한다.

    ``IqrDiagnosis``와 동일한 축차·롤링 인과 경계 연산을 공유하므로, ``IqrDiagnosis`` 마스크
    전달 시 탐지·정제 상태가 100% 일치하며 타 탐지기 마스크 전달 시에도 ``mask == True``
    좌표만 선택 정제하는 계약을 보존한다.

    Args:
        df (pd.DataFrame): 정제 대상 시계열 데이터프레임.
        mask (pd.DataFrame): ``df``와 동일한 축을 가지는 이상치 불리언 마스크 데이터프레임.
        multiplier (float, optional): IQR 상하한 확장 배수. 기본값 1.5.
        window_size (int, optional): 과거 인과 윈도우 길이(거래일). 기본값 20.
        min_periods (int, optional): 경계 확정에 필요한 최소 과거 유효 관측치 수. 기본값 4.
        positive_price_suffixes (Sequence[str], optional): 가격 수익률 공간을 적용할 접미사 목록.
            기본값은 ``POSITIVE_PRICE_SUFFIXES``.

    Returns:
        pd.DataFrame: 정상 좌표는 보존하고 마스크된 이상치만 인과 상하한으로 수렴한 복사본.

    Raises:
        ValueError: ``multiplier``, ``window_size``, ``min_periods`` 불변식 위반 시.
    """
    # 1. 파라미터 불변식 검증 및 원본 보호 복사본 생성
    validate_causal_iqr_params(multiplier, window_size, min_periods)
    refined_df = df.copy()
    if df.empty:
        return refined_df

    # 2. 수치형(bool 제외) 컬럼을 가격(수익률 공간)과 비가격(레벨 공간)으로 분리
    price_columns, level_columns = _partition_numeric_columns(df, positive_price_suffixes)

    # 3. 가격 컬럼: 외부 마스크를 존중하는 축차 기준가 로그 수익률 클리핑 복원
    for col in price_columns:
        raw_values = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
        external_mask = _extract_boolean_mask_array(mask, col, df.index)
        _, refined_values, modified = _run_causal_price_return_iqr(
            raw_values,
            external_mask,
            multiplier=float(multiplier),
            window_size=int(window_size),
            min_periods=int(min_periods),
        )
        if modified:
            refined_df[col] = refined_values

    # 4. 비가격 수치 컬럼: 유효 과거 롤링 경계가 존재하고 마스크가 True인 좌표만 선택 클리핑
    if level_columns:
        level_df = df[level_columns].astype(np.float64)
        lower_bounds, upper_bounds, finite_valid, inf_valid = _compute_causal_level_iqr_bounds(
            level_df,
            multiplier=float(multiplier),
            window_size=int(window_size),
            min_periods=int(min_periods),
        )
        for col in level_columns:
            col_mask_arr = _extract_boolean_mask_array(mask, col, df.index)
            col_mask = pd.Series(col_mask_arr, index=df.index, dtype=bool)
            raw_series = level_df[col]
            effective_valid = (finite_valid[col] & np.isfinite(raw_series)) | (
                inf_valid[col] & np.isinf(raw_series)
            )
            apply_mask = col_mask & effective_valid
            if not apply_mask.any():
                continue
            clipped_series = raw_series.clip(lower=lower_bounds[col], upper=upper_bounds[col])
            refined_df[col] = raw_series.where(~apply_mask, clipped_series)

    return refined_df


def find_axes_mismatch_reason(
    reference_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
) -> str | None:
    """기준 프레임 대비 후보 프레임의 shape·인덱스·컬럼 축 불일치 사유를 점검한다.

    Args:
        reference_df (pd.DataFrame): 기준이 되는 원본 데이터프레임.
        candidate_df (pd.DataFrame): 차원 및 축 정합성을 검증할 후보 데이터프레임.

    Returns:
        str | None: 불일치가 발견되면 상세 사유 문자열, 모두 일치하면 ``None``.
    """
    # 1. 행렬 차원(shape) 일치 여부 점검
    if reference_df.shape != candidate_df.shape:
        return f"셰이프 불일치(출력={candidate_df.shape}, 원본={reference_df.shape})"

    # 2. 인덱스 및 컬럼 축 순서·라벨 일치 여부 점검
    if not reference_df.index.equals(candidate_df.index):
        return "시계열 타임스탬프 인덱스 축 불일치"
    if not reference_df.columns.equals(candidate_df.columns):
        return "자산 컬럼 축 순서 또는 라벨 불일치"

    return None


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _partition_numeric_columns(
    df: pd.DataFrame,
    positive_price_suffixes: Sequence[str],
) -> tuple[list[Any], list[Any]]:
    """수치형(bool 제외) 컬럼을 양수 가격 컬럼과 비가격 수치 컬럼으로 분리한다."""
    # 1. bool 제외 수치형 컬럼 선별 후 공용 SSOT 판별 함수로 가격/비가격 공간 분기
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    price_columns: list[Any] = []
    level_columns: list[Any] = []
    for col in numeric_columns:
        if is_positive_price_column(col, positive_price_suffixes):
            price_columns.append(col)
        else:
            level_columns.append(col)
    return price_columns, level_columns


def _compute_causal_level_iqr_bounds(
    level_df: pd.DataFrame,
    *,
    multiplier: float,
    window_size: int,
    min_periods: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """비가격 수치 프레임의 과거 윈도우(shift(1)) 롤링 IQR 상하한과 유한/비유한 유효 경계 마스크를 산출한다."""
    # 1. 윈도우 크기가 최소 표본 수 미만이면 경계 미확정(전부 NaN/False)으로 조기 반환
    if window_size < min_periods:
        empty_bounds = pd.DataFrame(
            np.nan, index=level_df.index, columns=level_df.columns, dtype=np.float64
        )
        empty_valid = pd.DataFrame(
            False, index=level_df.index, columns=level_df.columns, dtype=bool
        )
        return empty_bounds, empty_bounds.copy(), empty_valid, empty_valid.copy()

    # 2. 비유한값(±inf)을 NaN으로 격리한 뒤 엄격히 과거 시점(shift(1)) 롤링 사분위수 산출
    finite_df = level_df.where(np.isfinite(level_df), np.nan)
    past_rolling = finite_df.shift(1).rolling(window=window_size, min_periods=min_periods)
    q1 = past_rolling.quantile(QUARTILE_LOWER)
    q3 = past_rolling.quantile(QUARTILE_UPPER)
    iqr = q3 - q1

    # 3. 유한 정상 분산 경계와 상수·오버플로 윈도우 비유한(±inf) 폴백 경계(lower=q1, upper=q3) 분리 구성
    has_window_bounds = (
        q1.notna() & q3.notna() & np.isfinite(q1) & np.isfinite(q3) & np.isfinite(iqr)
    ).astype(bool)
    raw_lower = q1 - (multiplier * iqr)
    raw_upper = q3 + (multiplier * iqr)
    finite_valid = (
        has_window_bounds
        & (iqr > HIDDEN_ZERO_EPSILON)
        & np.isfinite(raw_lower)
        & np.isfinite(raw_upper)
    ).astype(bool)
    lower_bounds = raw_lower.where(finite_valid, q1).where(has_window_bounds, np.nan)
    upper_bounds = raw_upper.where(finite_valid, q3).where(has_window_bounds, np.nan)
    return lower_bounds, upper_bounds, finite_valid, has_window_bounds


def _run_causal_price_return_iqr(
    values: np.ndarray,
    external_mask: np.ndarray | None,
    *,
    multiplier: float,
    window_size: int,
    min_periods: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """양수 가격 시계열에 대해 축차 기준가와 정제 로그 수익률 버퍼 기반 인과 IQR 진단·정제를 수행한다."""
    # 1. 출력 배열과 축차 상태(직전 정제 기준가·과거 정제 수익률 FIFO 버퍼) 초기화
    length = len(values)
    outlier_mask = np.zeros(length, dtype=bool)
    refined_values = values.copy()
    modified = False
    ref_price: float | None = None
    past_returns: deque[float] = deque(maxlen=window_size)

    # 2. 시점별 순차 순회로 인과성·자기 오염 차단·비유한(±inf) 일관 처리를 동시 보장
    for idx in range(length):
        val = float(values[idx])
        is_inf = math.isinf(val)
        if math.isnan(val) or (not is_inf and val <= 0.0):
            continue

        if ref_price is None:
            if not is_inf:
                ref_price = val
            continue

        # 3. 과거 버퍼 인과 IQR 경계 산출 및 유한/비유한(±inf) 수익률 분기
        bounds = (
            _compute_iqr_bounds_from_window(past_returns, multiplier)
            if len(past_returns) >= min_periods
            else None
        )
        if is_inf:
            if bounds is None or (external_mask is not None and not bool(external_mask[idx])):
                continue
            ret = math.inf if val > 0.0 else -math.inf
            is_exceeded = True
        else:
            ratio = val / ref_price
            ret = (
                math.log(ratio)
                if (ratio > 0.0 and math.isfinite(ratio))
                else (math.log(val) - math.log(ref_price))
            )
            is_exceeded = (
                bounds is not None and bounds[2] and (ret < bounds[0] or ret > bounds[1])
            )

        # 4. 진단 모드(mask=None)와 정제 모드(mask!=None)의 단일 클리핑 상태 전이 적용
        should_clip = is_exceeded if external_mask is None else (bool(external_mask[idx]) and is_exceeded)
        if should_clip and bounds is not None:
            if external_mask is None:
                outlier_mask[idx] = True
            clipped_ret = min(max(ret, bounds[0]), bounds[1])
            next_ref = _compute_safe_next_price(ref_price, clipped_ret)
            if external_mask is not None:
                refined_values[idx] = next_ref
                modified = True
            ref_price = next_ref
            past_returns.append(clipped_ret)
            continue

        ref_price = val
        past_returns.append(ret)

    return outlier_mask, refined_values, modified


def _compute_iqr_bounds_from_window(
    window_values: Sequence[float] | deque[float],
    multiplier: float,
) -> tuple[float, float, bool] | None:
    """과거 윈도우 시퀀스에서 선형 보간 Q1/Q3와 분산 여부 플래그가 포함된 IQR 경계를 산출한다."""
    # 1. 정렬 기반 표준 선형 보간으로 Q1·Q3 계산 (NumPy/Pandas linear 방식과 동치)
    sorted_vals = sorted(window_values)
    last_idx = len(sorted_vals) - 1
    quartiles: list[float] = []
    for prob in (QUARTILE_LOWER, QUARTILE_UPPER):
        pos = prob * last_idx
        lo = int(pos)
        frac = pos - lo
        q_val = (
            sorted_vals[lo] + frac * (sorted_vals[lo + 1] - sorted_vals[lo])
            if frac > 0.0
            else sorted_vals[lo]
        )
        quartiles.append(q_val)
    q1, q3 = quartiles

    # 2. 비유한 시 None, 극소 분산·경계 오버플로 시 비유한 전용 폴백(lower=q1, upper=q3, False) 반환
    iqr = q3 - q1
    if not (math.isfinite(q1) and math.isfinite(q3) and math.isfinite(iqr)):
        return None
    if iqr <= HIDDEN_ZERO_EPSILON:
        return q1, q3, False

    lower = q1 - (multiplier * iqr)
    upper = q3 + (multiplier * iqr)
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return q1, q3, False
    return lower, upper, True


def _compute_safe_next_price(ref_price: float, clipped_ret: float) -> float:
    """직전 기준가와 클리핑 로그 수익률로 지수 오버플로·언더플로 없는 다음 가격을 복원한다."""
    # 1. 수익률 변화가 0이면 부동소수점 왕복 오차 없이 직전 기준가 그대로 반환
    if clipped_ret == 0.0:
        return ref_price

    # 2. 로그 도메인 합산 후 유한 양수 지수 경계로 클램프해 RuntimeWarning 없는 복원 보장
    log_next = math.log(ref_price) + clipped_ret
    max_log = math.nextafter(math.log(sys.float_info.max), 0.0)
    if log_next >= max_log:
        return sys.float_info.max
    min_log = math.nextafter(math.log(sys.float_info.min), 0.0)
    if log_next <= min_log:
        return sys.float_info.min
    return math.exp(log_next)


def _extract_boolean_mask_array(
    mask_df: pd.DataFrame,
    column_name: Any,
    target_index: pd.Index,
) -> np.ndarray:
    """외부 마스크 프레임의 지정 컬럼을 FutureWarning 없이 대상 인덱스 정렬 bool 배열로 추출한다."""
    # 1. 필요 시 대상 인덱스로 정렬 후 True 좌표만 불리언 배열로 변환
    mask_series = mask_df[column_name]
    if not mask_series.index.equals(target_index):
        mask_series = mask_series.reindex(target_index)
    return mask_series.eq(True).to_numpy(dtype=bool, na_value=False)
