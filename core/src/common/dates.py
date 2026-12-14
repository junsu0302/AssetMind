"""파이프라인 전역에서 공용으로 사용하는 날짜·타임존(KST)·가용시각 단일 SSOT 유틸리티."""

from __future__ import annotations

import datetime
import math
import warnings
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    import pandas as pd

# ==============================================================================
# Constants & Configuration
# ==============================================================================
KST_ZONE: ZoneInfo = ZoneInfo("Asia/Seoul")  # 한국 표준시(Asia/Seoul) 단일 기준 타임존
KRX_CLOSE_HOUR_KST: int = 16  # 한국거래소(KRX) 정규장 마감 기준 시각(KST 시)
_DAILY_AVAILABILITY_OFFSETS: dict[str, tuple[int, int]] = {  # 일간 스케줄 그룹별 가용 시각 오프셋 (기본 일수, KST 시)
    "asia": (0, KRX_CLOSE_HOUR_KST),  # KRX 마감 기준: T 16:00 KST
    "global": (1, 6),  # NY 마감(EST) 기준: T+1 06:00 KST
    "crypto": (1, 9),  # UPBIT 실측 일봉 마감 기준: T+1 09:00 KST
}


# ==============================================================================
# Public API Functions
# ==============================================================================
def parse_compact_date(raw_date: Any, *, field_name: str = "date") -> datetime.date:
    """8자리 압축 날짜 문자열(YYYYMMDD)을 검증하여 datetime.date 객체로 파싱한다.

    Args:
        raw_date (Any): 파싱 대상 원본 날짜 값(YYYYMMDD 8자리 문자열).
        field_name (str, optional): 검증 실패 시 오류 메시지에 표기할 필드명. 기본값은 "date".

    Returns:
        datetime.date: 달력 유효성 검증을 통과한 날짜 객체.

    Raises:
        ValueError: 문자열이 아니거나 8자리 숫자가 아니거나 달력상 존재하지 않는 날짜인 경우.
    """
    # 1. 문자열 정규화 및 8자리 순수 ASCII 숫자 형식 검증
    cleaned = raw_date.strip() if isinstance(raw_date, str) else ""
    if len(cleaned) != 8 or not (cleaned.isascii() and cleaned.isdigit()):
        raise ValueError(
            f"{field_name}는 YYYYMMDD 8자리 숫자 형식이어야 합니다: {raw_date!r}"
        )

    # 2. 달력 유효성(윤년·월말) 파싱 후 date 객체 반환
    return datetime.datetime.strptime(cleaned, "%Y%m%d").date()


def normalize_datetime_series(series: pd.Series) -> pd.Series:
    """날짜·일시 시리즈를 일중 시각을 보존한 KST 기준 tz-naive ``datetime64[ns]``로 정규화한다.

    빈 시리즈(tz-aware 빈 시리즈 포함)는 즉시 ``datetime64[ns]`` 빈 시리즈로 반환한다.
    이미 ``datetime64`` 계열인 시리즈는 재파싱을 생략하고, 문자열·혼합 포맷·혼합 타임존
    객체는 ``format="mixed"`` 고속 경로를 우선 적용한 뒤 혼합 타임존 크래시나 침묵 ``NaT``
    셀만 원소별 KST 변환으로 안전 복원해 순수 naive KST 원소의 +9시간 드리프트를 차단한다.

    Args:
        series (pd.Series): 정규화할 날짜·일시 시리즈(datetime64, 날짜 문자열, 혼합 객체 등).

    Returns:
        pd.Series: 일중 시각을 보존한 KST 기준 tz-naive ``datetime64[ns]`` 시리즈(파싱 불가 원소는 ``NaT``).
    """
    import pandas as pd

    # 1. 빈 시리즈(tz-aware 포함)는 원본 인덱스·이름을 유지한 naive datetime64[ns]로 조기 반환
    if series.empty:
        return pd.Series(dtype="datetime64[ns]", index=series.index, name=series.name)

    # 2. datetime64 고속 경로 및 문자열·혼합 포맷·혼합 타임존 KST 변환 위임
    return _parse_datetime_series_to_kst_naive(series)


def normalize_trade_date_series(series: pd.Series) -> pd.Series:
    """거래일 시리즈를 KST 기준 tz-naive 일 단위(자정) ``datetime64[ns]``로 정규화한다.

    공용 일시 정규화기(``normalize_datetime_series``)에 타임존 변환과 혼합 포맷·혼합 타임존
    복원을 위임한 뒤 KST 달력 날짜 자정·나노초 해상도로 통일한다.

    Args:
        series (pd.Series): 정규화할 거래일 시리즈(datetime64, 날짜 문자열, 혼합 객체 등).

    Returns:
        pd.Series: KST 기준 tz-naive 자정 ``datetime64[ns]`` 시리즈(파싱 불가 원소는 ``NaT``).
    """
    # 1. 공용 KST 일시 정규화 위임 후 일 단위 자정·나노초 해상도로 통일
    return normalize_datetime_series(series).dt.normalize().dt.as_unit("ns")


def normalize_boundary_timestamp(boundary: Any, *, field_name: str = "date") -> pd.Timestamp:
    """날짜·일시 경계값을 엄격 검증해 KST 기준 tz-naive 자정 ``pd.Timestamp``(ns)로 정규화한다.

    Args:
        boundary (Any): 검증·정규화할 날짜 경계값(``datetime.date``, ``datetime.datetime``, ``pd.Timestamp``).
        field_name (str, optional): 검증 실패 시 오류 메시지에 표기할 필드명. 기본값은 "date".

    Returns:
        pd.Timestamp: KST 기준 tz-naive 자정 ``pd.Timestamp``(나노초 단위).

    Raises:
        ValueError: ``bool``이거나 날짜/타임스탬프 타입이 아니거나 ``NaT``/결측값인 경우.
    """
    import pandas as pd

    # 1. bool·비날짜 타입·NaT/결측값 즉시 차단
    if (
        isinstance(boundary, bool)
        or not isinstance(boundary, (datetime.date, pd.Timestamp))
        or pd.isna(boundary)
    ):
        raise ValueError(
            f"{field_name}는 유효한 datetime.date/datetime/Timestamp 객체여야 합니다: {boundary!r}"
        )

    # 2. tz-aware 입력을 KST로 변환 후 naive 자정·나노초 해상도로 통일
    ts = pd.Timestamp(boundary)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(KST_ZONE).tz_localize(None)
    return ts.normalize().as_unit("ns")


def resolve_period_end_dates(trade_dates: pd.Series, frequency: str) -> pd.Series:
    """시계열 주기(``M``/``Q``/``S``/``A``)에 맞춰 기준일을 기간 종료일(Period End) 자정으로 정규화한다.

    일간(``D``)·주간(``W``) 등 기타 주기는 정규화된 입력 날짜를 그대로 반환하며,
    모든 분기에서 ``NaT`` 행과 원본 인덱스·시리즈명을 안전하게 보존한다.

    Args:
        trade_dates (pd.Series): 기준 날짜 시리즈.
        frequency (str): 시계열 수집 주기 표준 코드(``D``/``W``/``M``/``Q``/``S``/``A``).

    Returns:
        pd.Series: 기간 종료일로 정규화된 tz-naive 자정 ``datetime64[ns]`` 시리즈.
    """
    import pandas as pd

    # 1. 거래일 시리즈 정규화 및 주기 코드 표준화
    normalized = normalize_trade_date_series(trade_dates)
    freq = (frequency or "D").strip().upper() or "D"
    if normalized.empty or freq not in ("M", "Q", "S", "A"):
        return normalized

    # 2. 월별(M)은 C-레벨 일수 차이 벡터 보정, 분기(Q)·반기(S)·연간(A)은 달력 종료일 산출
    if freq == "M":
        month_end = normalized + pd.to_timedelta(
            normalized.dt.days_in_month - normalized.dt.day,
            unit="D",
        )
        return month_end.dt.as_unit("ns")
    return _resolve_fixed_calendar_end(normalized, freq)


def compute_available_at_kst(
    trade_dates: pd.Series,
    *,
    schedule_group: str,
    domain: str,
    frequency: str = "D",
    release_lag_days: int = 0,
) -> pd.Series:
    """거래일·도메인·주기·발표 지연을 반영한 KST 기준 실제 데이터 가용 시각(tz-naive ns)을 산출한다.

    비일간 거시(``domain == "macro"`` 및 ``frequency != "D"``)는 기간 종료일에 ``release_lag_days``를
    더한 해당일 ``09:00 KST``를 가용 시각으로 계산한다. 일간 및 시세 도메인은 스케줄 그룹별
    실측 마감 시각(``asia``: ``T 16:00``, ``global``: ``T+1 06:00``, ``crypto``: ``T+1 09:00``)에
    발표 지연 일수를 더해 선행 편향(Look-ahead Bias)을 원천 차단한다.

    Args:
        trade_dates (pd.Series): 기준 거래일(또는 기간 기준일) 시리즈.
        schedule_group (str): 소속 배치 스케줄 그룹(``"asia"``, ``"global"``, ``"crypto"``).
        domain (str): 소속 표준 도메인명(``"macro"``, ``"market"``, ``"commodity"``, ``"crypto"``, ``"equity"``).
        frequency (str, optional): 시계열 수집 주기 표준 코드. 기본값은 ``"D"``.
        release_lag_days (int, optional): 공식 발표·공표 지연 보정 일수(음수는 0으로 클램프). 기본값은 ``0``.

    Returns:
        pd.Series: KST 기준 tz-naive ``datetime64[ns]`` 가용 시각 시리즈(``NaT`` 보존).
    """
    import pandas as pd

    # 1. 입력 날짜 및 도메인·주기·스케줄 그룹·지연 일수 표준화
    normalized = normalize_trade_date_series(trade_dates)
    freq = (frequency or "D").strip().upper() or "D"
    group = (schedule_group or "asia").strip().lower()
    dom = (domain or "").strip().lower()
    lag = max(0, int(release_lag_days))

    # 2. 비일간 거시(기간 종료일 + lag 09:00 KST)와 일간/시세(시장 마감 + lag) 분기 산출
    if dom == "macro" and freq != "D":
        available = resolve_period_end_dates(normalized, freq) + pd.Timedelta(days=lag, hours=9)
    else:
        base_days, close_hour = _DAILY_AVAILABILITY_OFFSETS.get(group, (0, KRX_CLOSE_HOUR_KST))
        available = normalized + pd.Timedelta(days=base_days + lag, hours=close_hour)
    return available.dt.as_unit("ns")


def krx_market_cutoff_kst(target_date: datetime.date | pd.Timestamp) -> pd.Timestamp:
    """대상 기준일의 한국거래소(KRX) 정규장 마감 컷오프 시각(``16:00 KST``)을 반환한다.

    Args:
        target_date (datetime.date | pd.Timestamp): 컷오프를 산출할 기준 거래일.

    Returns:
        pd.Timestamp: 기준일 ``16:00:00`` KST(tz-naive, 나노초 단위) 타임스탬프.

    Raises:
        ValueError: ``target_date``가 유효한 날짜/타임스탬프 객체가 아니거나 ``NaT``인 경우.
    """
    import pandas as pd

    # 1. 기준일 경계 정규화 후 KRX 마감 시각(16:00 KST) 오프셋 결합
    return normalize_boundary_timestamp(target_date, field_name="target_date") + pd.Timedelta(
        hours=KRX_CLOSE_HOUR_KST
    )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _parse_datetime_series_to_kst_naive(series: pd.Series) -> pd.Series:
    """비공백 시리즈를 datetime64 고속 경로와 혼합 타임존 안전 복원으로 KST naive ns로 변환한다."""
    import pandas as pd

    # 1. 이미 datetime64 계열인 시리즈는 재파싱 없이 KST naive ns 변환으로 즉시 통과
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return _to_kst_naive_ns(series)

    # 2. 문자열·혼합 객체는 format='mixed' 벡터 파싱 시도 후 크래시·object 잔존 시 원소별 KST 복원
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            parsed = pd.to_datetime(series, format="mixed", errors="coerce")
    except (TypeError, ValueError):
        return _normalize_mixed_datetime_values(series)

    if not pd.api.types.is_datetime64_any_dtype(parsed.dtype):
        return _normalize_mixed_datetime_values(parsed)

    # 3. 벡터 파싱 성공 셀을 KST naive ns로 통일하고 침묵 NaT 실패 셀만 부분 안전 복원
    result = _to_kst_naive_ns(parsed)
    failed_mask = series.notna() & result.isna()
    if failed_mask.any():
        recovered = _normalize_mixed_datetime_values(series.loc[failed_mask])
        if recovered.notna().any():
            result = result.copy()
            result.loc[failed_mask] = recovered.to_numpy()
    return result


def _to_kst_naive_ns(series: pd.Series) -> pd.Series:
    """datetime64 시리즈의 tz-aware 시각을 KST로 변환해 naive datetime64[ns]로 통일한다."""
    # 1. tz-aware만 KST 변환 후 타임존을 제거하고 나노초 해상도로 정규화
    if getattr(series.dt, "tz", None) is not None:
        series = series.dt.tz_convert(KST_ZONE).dt.tz_localize(None)
    return series.dt.as_unit("ns")


def _normalize_mixed_datetime_values(series: pd.Series) -> pd.Series:
    """혼합 타임존·혼합 객체 시리즈를 원소별 KST 기준 tz-naive datetime64[ns]로 안전 복원한다."""
    import pandas as pd

    # 1. 원소별 비날짜·결측을 차단하고 tz-aware만 KST 변환해 naive 원소 +9시간 드리프트를 방지
    converted: list[Any] = []
    for value in series.tolist():
        if (
            value is None
            or pd.api.types.is_bool(value)
            or pd.api.types.is_list_like(value)
            or (pd.api.types.is_float(value) and not math.isfinite(float(value)))
        ):
            converted.append(pd.NaT)
            continue
        try:
            if pd.isna(value):
                converted.append(pd.NaT)
                continue
            if isinstance(value, datetime.datetime):
                ts = pd.Timestamp(value)
            elif isinstance(value, datetime.date):
                ts = pd.Timestamp(value.year, value.month, value.day)
            else:
                ts = pd.to_datetime(value, errors="coerce")
            if pd.isna(ts) or not isinstance(ts, pd.Timestamp):
                converted.append(pd.NaT)
                continue
            if ts.tzinfo is not None:
                ts = ts.tz_convert(KST_ZONE).tz_localize(None)
            converted.append(ts.as_unit("ns"))
        except (TypeError, ValueError, OverflowError):
            converted.append(pd.NaT)

    # 2. 원본 인덱스·시리즈명을 유지한 naive datetime64[ns] 시리즈 반환
    return pd.Series(converted, index=series.index, dtype="datetime64[ns]", name=series.name)


def _resolve_fixed_calendar_end(normalized: pd.Series, freq: str) -> pd.Series:
    """분기(Q)·반기(S)·연간(A) 정규화 날짜 시리즈를 NaT와 인덱스를 보존해 기간 종료일로 변환한다."""
    import pandas as pd

    # 1. 유효(non-NaT) 행이 없으면 원본 NaT 시리즈를 그대로 반환
    valid_mask = normalized.notna()
    if not valid_mask.any():
        return normalized

    # 2. 주기별 고정 종료 월·일을 벡터 산출해 달력 날짜로 조립
    valid_dates = normalized.loc[valid_mask]
    years = valid_dates.dt.year
    months = valid_dates.dt.month

    if freq == "Q":
        end_months = ((months - 1) // 3 + 1) * 3
        end_days = end_months.map({3: 31, 6: 30, 9: 30, 12: 31})
    elif freq == "S":
        is_first_half = months <= 6
        end_months = is_first_half.map({True: 6, False: 12})
        end_days = is_first_half.map({True: 30, False: 31})
    else:
        end_months = pd.Series(12, index=valid_dates.index)
        end_days = pd.Series(31, index=valid_dates.index)

    result = pd.Series(
        pd.NaT,
        index=normalized.index,
        dtype="datetime64[ns]",
        name=normalized.name,
    )
    result.loc[valid_mask] = pd.to_datetime(
        {"year": years, "month": end_months, "day": end_days}
    ).dt.as_unit("ns")
    return result
