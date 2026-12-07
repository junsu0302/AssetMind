"""전처리 태스크 전반에서 공용으로 사용하는 수치 임계치·결측 경계·축 정합성 헬퍼 모듈."""

from collections.abc import Sequence

import pandas as pd

# ==============================================================================
# Constants & Configuration
# ==============================================================================
HIDDEN_ZERO_EPSILON: float = 1e-8  # 숨은 0 결측 및 극소 분산 판정 절대값 임계치
POSITIVE_PRICE_SUFFIXES: tuple[str, ...] = ("_open", "_high", "_low", "_close")  # 양수 필수 가격 컬럼 접미사
POSITIVE_PRICE_BARE_NAMES: frozenset[str] = frozenset({"open", "high", "low", "close"})  # 접두사 없는 단일 가격 컬럼명


# ==============================================================================
# Public API Functions
# ==============================================================================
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
    normalized_suffixes = tuple(str(suffix).lower() for suffix in price_suffixes)

    # 2. 양수 필수 가격 컬럼이면서 수치형(bool 제외)인 컬럼만 숨은 0 좌표 마킹
    for col in df.columns:
        if not _is_positive_price_column(col, normalized_suffixes):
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
    q1: pd.Series = numeric_df.quantile(0.25, axis=0)
    q3: pd.Series = numeric_df.quantile(0.75, axis=0)
    iqr: pd.Series = q3 - q1

    # 2. 배수 기반 하한·상한 임계 경계선 반환
    lower_bound: pd.Series = q1 - (multiplier * iqr)
    upper_bound: pd.Series = q3 + (multiplier * iqr)
    return lower_bound, upper_bound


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
def _is_positive_price_column(column_name: object, normalized_suffixes: tuple[str, ...]) -> bool:
    """컬럼명이 양수 필수 가격 컬럼명 또는 지정 가격 접미사와 일치하는지 판정한다."""
    # 1. 소문자 정규화 후 단일 가격명 집합 또는 가격 접미사 일치 여부 반환
    col_lower = str(column_name).lower()
    if col_lower in POSITIVE_PRICE_BARE_NAMES:
        return True
    return bool(normalized_suffixes) and col_lower.endswith(normalized_suffixes)
