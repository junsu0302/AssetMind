"""타겟·호라이즌·벤치마크 독립적 Gold Feature Store 패널 파생 피처 수리 연산 엔진.

Silver 시세(market·commodity·crypto·equity) 및 거시(macro) Long 원장을 입력받아
자산(``job_id``)별 완전 격리 패널 벡터화 연산으로 보편 파생 피처를 산출한다.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.common.dates import normalize_datetime_series, normalize_trade_date_series
from src.exceptions import RequiredColumnNotFoundError
from src.preprocessor.tasks._common import HIDDEN_ZERO_EPSILON

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 출력 스키마 계약 상수 (외부 Gold 빌더 재사용)
PANEL_KEY_COLS: tuple[str, ...] = (  # 패널 피처 공통 식별 키·인과 가용 시각 4컬럼
    "trade_date",
    "job_id",
    "canonical_key",
    "available_at",
)
_CLOSE_SERIES_FEATURE_COLS: tuple[str, ...] = (  # 유효 종가 시계열 슬라이스 전용 파생 피처 14컬럼
    "log_return_1d",
    "log_return_5d",
    "log_return_20d",
    "log_return_60d",
    "risk_adjusted_return_20d",
    "ma_disparity_5d_20d",
    "ma_disparity_20d_60d",
    "volatility_20d",
    "volatility_60d",
    "volatility_ratio_20d_60d",
    "return_skewness_20d",
    "return_kurtosis_20d",
    "price_position_20d",
    "normalized_atr_20d",
)
OHLCV_PANEL_FEATURE_COLS: tuple[str, ...] = _CLOSE_SERIES_FEATURE_COLS + (  # 시세 패널 보편 파생 피처 19컬럼 고정 순서
    "intraday_range_ratio",
    "volume_ratio_20d",
    "trading_value_ratio_20d",
    "futures_basis_ratio",
    "futures_intraday_range_ratio",
)
OHLCV_PANEL_OUTPUT_COLS: tuple[str, ...] = PANEL_KEY_COLS + OHLCV_PANEL_FEATURE_COLS  # 시세 패널 고정 23컬럼 출력 스키마
MACRO_PANEL_FEATURE_COLS: tuple[str, ...] = (  # 거시 패널 보편 파생 피처 5컬럼 고정 순서
    "value_change_1d",
    "value_change_5d",
    "value_change_20d",
    "value_change_60d",
    "value_zscore_60d",
)
MACRO_PANEL_OUTPUT_COLS: tuple[str, ...] = PANEL_KEY_COLS + MACRO_PANEL_FEATURE_COLS  # 거시 패널 고정 9컬럼 출력 스키마

# 공용 시차·롤링 윈도우 설정
_FAST_WINDOW: int = 5  # 주간 수익률·거시 차분·단기 이동평균 공용 5거래일 윈도우
_SHORT_ROLLING_WINDOW: int = 20  # 단기 변동성·모멘텀·가격위치·거래량 비율 공용 20거래일 윈도우
_LONG_ROLLING_WINDOW: int = 60  # 장기 변동성·이동평균·거시 Z-Score 공용 60거래일 윈도우
_LOOKBACK_WINDOWS: tuple[int, ...] = (  # 다기간 로그수익률·거시 차분 공통 시차(거래일)
    1,
    _FAST_WINDOW,
    _SHORT_ROLLING_WINDOW,
    _LONG_ROLLING_WINDOW,
)


# ==============================================================================
# Public API Functions
# ==============================================================================
def compute_ohlcv_panel_features(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """Silver 시세 Long 원장에서 자산별 독립 보편 파생 피처(23컬럼)를 산출한다.

    ``market``, ``commodity``, ``crypto``, ``equity`` 도메인의 시세 원장에 공통 적용되며,
    특정 타겟·호라이즌·벤치마크에 종속되지 않는 추세·변동성·레인지·거래량·선물 피처를
    ``job_id``별 완전 격리 패널 벡터화 연산으로 계산한다. 벤치마크 차감과 극단값 임의 클리핑은
    수행하지 않으며, 양수 필수 컬럼의 ``<= 0``·비유한값 및 역전 시세(``high < low``)는
    ``NaN``으로 안전하게 격리한다. FRED 공휴일(``"."``) 등 무효 종가(``NaN``/``<= 0``/``±inf``)
    행은 출력에서 제거하지 않고 그대로 유지하며, 종가 시계열 의존 14개 피처만 유효 종가 슬라이스에서
    ``shift``/``rolling``을 계산해 원래 인덱스로 재매핑(무효 행 ``NaN``)하여 롤링 창 리셋을
    차단한다. 비-종가 단일시점·거래량 피처 5개는 전체 정렬 패널 기준으로 계산한다.

    Args:
        ohlcv_df (pd.DataFrame): Silver 시세 Long DataFrame.
            필수 컬럼은 ``trade_date``, ``job_id``, ``close``이며, 선택 컬럼으로
            ``canonical_key``, ``available_at``, ``open``, ``high``, ``low``, ``volume``,
            ``trading_value``, ``futures_prev_open``, ``futures_prev_high``,
            ``futures_prev_low``를 지원한다.

    Returns:
        pd.DataFrame: ``OHLCV_PANEL_OUTPUT_COLS``(키 4개 + ``float64`` 피처 19개) 스키마를
            따르며 ``["trade_date", "job_id"]`` 오름차순으로 정렬된 DataFrame.
            입력이 비어 있으면 표준 23컬럼의 빈 DataFrame을 반환한다.

    Raises:
        RequiredColumnNotFoundError: 필수 컬럼(``trade_date``, ``job_id``, ``close``) 중
            하나 이상이 누락된 경우.
    """
    # 1. 완전 빈 입력 조기 반환 및 필수 스키마 검증
    if ohlcv_df.empty and len(ohlcv_df.columns) == 0:
        return _empty_panel_frame(OHLCV_PANEL_OUTPUT_COLS, OHLCV_PANEL_FEATURE_COLS)
    _validate_required_columns(
        ohlcv_df,
        ("trade_date", "job_id", "close"),
        task_name="compute_ohlcv_panel_features",
    )
    if ohlcv_df.empty:
        return _empty_panel_frame(OHLCV_PANEL_OUTPUT_COLS, OHLCV_PANEL_FEATURE_COLS)

    # 2. 필요 컬럼 선별 복사·날짜/시각 정규화·PK 중복 제거·(job_id, trade_date) 오름차순 정렬
    prepared = _prepare_panel_frame(
        ohlcv_df,
        keep_cols=(
            "trade_date",
            "job_id",
            "canonical_key",
            "available_at",
            "close",
            "open",
            "high",
            "low",
            "volume",
            "trading_value",
            "futures_prev_open",
            "futures_prev_high",
            "futures_prev_low",
        ),
    )
    if prepared.empty:
        return _empty_panel_frame(OHLCV_PANEL_OUTPUT_COLS, OHLCV_PANEL_FEATURE_COLS)

    # 3. 파이썬 루프 없는 패널 일괄 벡터화 연산 후 표준 스키마 정제·정렬 반환
    raw_features = _compute_ohlcv_panel_vectorized(prepared)
    return _finalize_panel_output(
        raw_features, OHLCV_PANEL_OUTPUT_COLS, OHLCV_PANEL_FEATURE_COLS
    )


def compute_macro_panel_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    """Silver 거시(macro) Long 원장에서 지표별 보편 파생 피처(9컬럼)를 산출한다.

    금리·물가·스프레드 등 음수와 0이 정상 관측치인 거시 시계열 특성을 보존하기 위해
    ``<= 0`` 마스킹은 적용하지 않고 비유한값(``±inf``)만 ``NaN``으로 치환한다.
    FRED 공휴일(``"."``) 등 순수 결측 행이 60일 롤링 윈도우를 리셋하지 않도록 유효 관측
    행(``value.notna()``)만 선별해 ``job_id``별 완전 격리 패널 벡터화 연산을 수행한다.
    비일간 주기(``frequency != "D"``) 지표는 직전 발표 대비 1기 차분(``value_change_1d``)만
    보존하고 일간 전용 파생 컬럼 4종을 ``NaN``으로 마스킹한다.

    Args:
        macro_df (pd.DataFrame): Silver 거시 Long DataFrame.
            필수 컬럼은 ``trade_date``, ``job_id``, ``value``이며, 선택 컬럼으로
            ``canonical_key``, ``available_at``, ``frequency``를 지원한다.

    Returns:
        pd.DataFrame: ``MACRO_PANEL_OUTPUT_COLS``(키 4개 + ``float64`` 피처 5개) 스키마를
            따르며 ``["trade_date", "job_id"]`` 오름차순으로 정렬된 DataFrame.
            입력이 비어 있거나 유효 관측 행이 없으면 표준 9컬럼의 빈 DataFrame을 반환한다.

    Raises:
        RequiredColumnNotFoundError: 필수 컬럼(``trade_date``, ``job_id``, ``value``) 중
            하나 이상이 누락된 경우.
    """
    # 1. 완전 빈 입력 조기 반환 및 필수 스키마 검증
    if macro_df.empty and len(macro_df.columns) == 0:
        return _empty_panel_frame(MACRO_PANEL_OUTPUT_COLS, MACRO_PANEL_FEATURE_COLS)
    _validate_required_columns(
        macro_df,
        ("trade_date", "job_id", "value"),
        task_name="compute_macro_panel_features",
    )
    if macro_df.empty:
        return _empty_panel_frame(MACRO_PANEL_OUTPUT_COLS, MACRO_PANEL_FEATURE_COLS)

    # 2. 필요 컬럼 선별 복사·날짜/시각 정규화·PK 중복 제거·(job_id, trade_date) 오름차순 정렬
    prepared = _prepare_panel_frame(
        macro_df,
        keep_cols=("trade_date", "job_id", "canonical_key", "available_at", "value", "frequency"),
    )
    if prepared.empty:
        return _empty_panel_frame(MACRO_PANEL_OUTPUT_COLS, MACRO_PANEL_FEATURE_COLS)

    # 3. 유한 수치 정제 후 유효 관측(value.notna()) 행만 선별해 휴장일 롤링 리셋 차단
    clean_value = _sanitize_finite_numeric(prepared["value"])
    valid_mask = clean_value.notna()
    if not valid_mask.any():
        return _empty_panel_frame(MACRO_PANEL_OUTPUT_COLS, MACRO_PANEL_FEATURE_COLS)
    if not valid_mask.all():
        prepared = prepared.loc[valid_mask].reset_index(drop=True)
        clean_value = clean_value.loc[valid_mask].reset_index(drop=True)

    # 4. 파이썬 루프 없는 패널 일괄 벡터화 연산 후 표준 스키마 정제·정렬 반환
    raw_features = _compute_macro_panel_vectorized(prepared, clean_value)
    return _finalize_panel_output(
        raw_features, MACRO_PANEL_OUTPUT_COLS, MACRO_PANEL_FEATURE_COLS
    )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_required_columns(
    df: pd.DataFrame,
    required_cols: Sequence[str],
    *,
    task_name: str,
) -> None:
    """필수 입력 컬럼의 존재 여부를 검증하고 누락 시 RequiredColumnNotFoundError를 발생시킨다."""
    # 1. 누락 컬럼 목록 수집 및 즉시 예외 발생
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise RequiredColumnNotFoundError(
            message=f"[{task_name}] 피처 산출에 필요한 필수 입력 컬럼이 누락되었습니다: {missing_cols}",
            missing_columns=missing_cols,
            task_name=task_name,
        )


def _empty_panel_frame(
    output_cols: tuple[str, ...],
    feature_cols: tuple[str, ...],
) -> pd.DataFrame:
    """표준 패널 스키마와 dtype을 갖춘 빈 DataFrame을 생성한다."""
    # 1. 키 컬럼(날짜·시각 datetime64[ns] 포함)과 float64 피처 컬럼으로 빈 프레임 조립
    feature_set = set(feature_cols)
    empty_data: dict[str, pd.Series] = {}
    for col in output_cols:
        if col in ("trade_date", "available_at"):
            empty_data[col] = pd.Series(dtype="datetime64[ns]")
        elif col in feature_set:
            empty_data[col] = pd.Series(dtype="float64")
        else:
            empty_data[col] = pd.Series(dtype="object")
    return pd.DataFrame(empty_data)


def _prepare_panel_frame(
    df: pd.DataFrame,
    *,
    keep_cols: Sequence[str],
) -> pd.DataFrame:
    """필요 컬럼만 선별 복사해 날짜·시각 정규화, 키 정규화, PK 중복 제거 및 그룹 정렬을 수행한다."""
    # 1. 연산에 필요한 컬럼만 선별 복사해 불필요 메타 컬럼 메모리 복제 차단
    selected_cols = [col for col in keep_cols if col in df.columns]
    work = df.loc[:, selected_cols].copy()
    work["trade_date"] = normalize_trade_date_series(work["trade_date"])
    work = work.dropna(subset=["trade_date", "job_id"])
    if work.empty:
        return work

    # 2. available_at 시각 정밀도 보존 정규화(미보유·결측 시 trade_date 폴백) 및 키 object 정규화
    if "available_at" in work.columns:
        avail_ts = normalize_datetime_series(work["available_at"])
        work["available_at"] = avail_ts.where(avail_ts.notna(), work["trade_date"])
    else:
        work["available_at"] = work["trade_date"]

    job_ids_obj = work["job_id"].astype("object")
    work["job_id"] = job_ids_obj
    if "canonical_key" in work.columns:
        canonical_obj = work["canonical_key"].astype("object")
        work["canonical_key"] = canonical_obj.where(canonical_obj.notna(), job_ids_obj)
    else:
        work["canonical_key"] = job_ids_obj

    # 3. (job_id, trade_date) PK 중복 제거 및 ["job_id", "trade_date"] 오름차순 + RangeIndex 보장
    work = work.drop_duplicates(subset=["job_id", "trade_date"], keep="last")
    return work.sort_values(["job_id", "trade_date"], kind="mergesort").reset_index(drop=True)


def _sanitize_finite_numeric(series: pd.Series) -> pd.Series:
    """시리즈를 float64 수치형으로 변환하고 비유한값(±inf)을 NaN으로 치환한다."""
    # 1. 수치 강제 변환 후 유한값만 보존
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    return numeric.where(np.isfinite(numeric), np.nan)


def _sanitize_positive_numeric(series: pd.Series) -> pd.Series:
    """양수 필수 가격·거래량 시리즈의 0 이하 및 비유한값을 NaN으로 마스킹한다."""
    # 1. 비유한값 정제 후 엄격한 양수(> 0.0)만 보존
    finite = _sanitize_finite_numeric(series)
    return finite.where(finite > 0.0, np.nan)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """분모 절댓값이 임계치(1e-8) 이하이거나 비유한인 경우 NaN으로 격리해 안전 나눗셈한다."""
    # 1. 0·극소 분모 마스킹 후 나눗셈 및 비유한 결과 정제
    safe_denom = denominator.where(
        np.isfinite(denominator) & (denominator.abs() > HIDDEN_ZERO_EPSILON),
        np.nan,
    )
    return (numerator / safe_denom).replace([np.inf, -np.inf], np.nan)


def _compute_intraday_range(
    high: pd.Series,
    low: pd.Series,
    open_price: pd.Series,
) -> pd.Series:
    """장중 고저 변동폭 비율((high - low) / open)을 계산하며 역전 시세(high < low)를 NaN 격리한다."""
    # 1. 양수 정제 후 역전 시세(high < low) 배제 및 시가 기준 정규화
    clean_high = _sanitize_positive_numeric(high)
    clean_low = _sanitize_positive_numeric(low)
    clean_open = _sanitize_positive_numeric(open_price)
    diff = clean_high - clean_low
    valid_diff = diff.where(diff >= 0.0, np.nan)
    return _safe_divide(valid_diff, clean_open)


def _compute_close_series_features(
    close: pd.Series,
    job_ids: pd.Series,
) -> dict[str, pd.Series]:
    """유효 종가(NaN 제외) 정렬 슬라이스에서 종가 시계열 의존 14개 피처를 벡터화 산출한다."""
    # 불변식: close·job_ids는 ["job_id", "trade_date"] 오름차순·고유 인덱스를 유지하며 결측치가 없음.
    # 1. 로그 가격 및 다기간 로그수익률·변동성·이동평균 계산
    log_close = np.log(close)
    log_close_grp = log_close.groupby(job_ids, sort=False)
    log_returns = {
        window: log_close - log_close_grp.shift(window)
        for window in _LOOKBACK_WINDOWS
    }
    log_return_1d = log_returns[1]
    lr1_grp = log_return_1d.groupby(job_ids, sort=False)
    volatility_20d = lr1_grp.rolling(window=_SHORT_ROLLING_WINDOW).std().droplevel(0)
    volatility_60d = lr1_grp.rolling(window=_LONG_ROLLING_WINDOW).std().droplevel(0)

    close_grp = close.groupby(job_ids, sort=False)
    ma_5 = close_grp.rolling(window=_FAST_WINDOW).mean().droplevel(0)
    ma_20 = close_grp.rolling(window=_SHORT_ROLLING_WINDOW).mean().droplevel(0)
    ma_60 = close_grp.rolling(window=_LONG_ROLLING_WINDOW).mean().droplevel(0)

    # 2. 유효 관측 >= 20 그룹 선별 고차 모멘트로 All-NaN 경고 차단 및 20일 레인지·ATR 계산
    eligible_moments = lr1_grp.transform("count") >= _SHORT_ROLLING_WINDOW
    valid_nan = pd.Series(np.nan, index=close.index, dtype="float64")
    return_skewness_20d = valid_nan.copy()
    return_kurtosis_20d = valid_nan.copy()
    if eligible_moments.any():
        eligible_lr1_grp = log_return_1d.loc[eligible_moments].groupby(
            job_ids.loc[eligible_moments], sort=False
        )
        return_skewness_20d.loc[eligible_moments] = (
            eligible_lr1_grp.rolling(window=_SHORT_ROLLING_WINDOW).skew().droplevel(0)
        )
        return_kurtosis_20d.loc[eligible_moments] = (
            eligible_lr1_grp.rolling(window=_SHORT_ROLLING_WINDOW).kurt().droplevel(0)
        )

    rolling_max_20 = close_grp.rolling(window=_SHORT_ROLLING_WINDOW).max().droplevel(0)
    rolling_min_20 = close_grp.rolling(window=_SHORT_ROLLING_WINDOW).min().droplevel(0)
    price_range_20 = rolling_max_20 - rolling_min_20
    rolling_range_mean_20 = (
        price_range_20.groupby(job_ids, sort=False)
        .rolling(window=_SHORT_ROLLING_WINDOW)
        .mean()
        .droplevel(0)
    )

    # 3. _CLOSE_SERIES_FEATURE_COLS 고정 순서로 14개 피처 매핑 반환
    return {
        "log_return_1d": log_return_1d,
        "log_return_5d": log_returns[_FAST_WINDOW],
        "log_return_20d": log_returns[_SHORT_ROLLING_WINDOW],
        "log_return_60d": log_returns[_LONG_ROLLING_WINDOW],
        "risk_adjusted_return_20d": _safe_divide(
            log_returns[_SHORT_ROLLING_WINDOW], volatility_20d
        ),
        "ma_disparity_5d_20d": _safe_divide(ma_5, ma_20) - 1.0,
        "ma_disparity_20d_60d": _safe_divide(ma_20, ma_60) - 1.0,
        "volatility_20d": volatility_20d,
        "volatility_60d": volatility_60d,
        "volatility_ratio_20d_60d": _safe_divide(volatility_20d, volatility_60d),
        "return_skewness_20d": return_skewness_20d,
        "return_kurtosis_20d": return_kurtosis_20d,
        "price_position_20d": _safe_divide(close - rolling_min_20, price_range_20),
        "normalized_atr_20d": _safe_divide(rolling_range_mean_20, close),
    }


def _compute_ohlcv_panel_vectorized(prepared: pd.DataFrame) -> pd.DataFrame:
    """정렬된 OHLCV 패널 전체에서 19개 보편 파생 피처를 그룹별 일괄 벡터화 산출한다."""
    # 불변식: prepared는 ["job_id", "trade_date"] 오름차순 + RangeIndex로 정렬 완료되어
    # groupby(job_ids, sort=False) 기반 shift/rolling().droplevel(0) 인덱스가 prepared.index와 1:1 일치함.
    # 1. 기준 종가 양수 정제 및 유효 종가 마스크·공용 NaN 시리즈 준비
    job_ids = prepared["job_id"]
    close = _sanitize_positive_numeric(prepared["close"])
    valid_close_mask = close.notna()
    nan_series = pd.Series(np.nan, index=prepared.index, dtype="float64")

    # 2. 종가 시계열 의존 피처(14개): 유효 종가 슬라이스에서만 shift/rolling 계산 후 원래 인덱스 재매핑
    if not valid_close_mask.any():
        close_features = {col: nan_series for col in _CLOSE_SERIES_FEATURE_COLS}
    elif valid_close_mask.all():
        close_features = _compute_close_series_features(close, job_ids)
    else:
        valid_features = _compute_close_series_features(
            close.loc[valid_close_mask],
            job_ids.loc[valid_close_mask],
        )
        close_features = {
            col: series.reindex(prepared.index)
            for col, series in valid_features.items()
        }

    # 3. 비-종가 단일시점·거래량 피처(5개): 무효 종가 행을 보존한 전체 패널 기준으로 계산
    intraday_range_ratio = (
        _compute_intraday_range(prepared["high"], prepared["low"], prepared["open"])
        if {"open", "high", "low"}.issubset(prepared.columns)
        else nan_series
    )

    if "volume" in prepared.columns:
        volume = _sanitize_positive_numeric(prepared["volume"])
        volume_mean_20 = (
            volume.groupby(job_ids, sort=False)
            .rolling(window=_SHORT_ROLLING_WINDOW)
            .mean()
            .droplevel(0)
        )
        volume_ratio_20d = _safe_divide(volume, volume_mean_20)
    else:
        volume_ratio_20d = nan_series

    if "trading_value" in prepared.columns:
        trading_value = _sanitize_positive_numeric(prepared["trading_value"])
        trading_value_mean_20 = (
            trading_value.groupby(job_ids, sort=False)
            .rolling(window=_SHORT_ROLLING_WINDOW)
            .mean()
            .droplevel(0)
        )
        trading_value_ratio_20d = _safe_divide(trading_value, trading_value_mean_20)
    else:
        trading_value_ratio_20d = nan_series

    if "futures_prev_open" in prepared.columns:
        futures_open = _sanitize_positive_numeric(prepared["futures_prev_open"])
        futures_basis_ratio = _safe_divide(futures_open, close) - 1.0
    else:
        futures_basis_ratio = nan_series

    futures_intraday_range_ratio = (
        _compute_intraday_range(
            prepared["futures_prev_high"],
            prepared["futures_prev_low"],
            prepared["futures_prev_open"],
        )
        if {"futures_prev_high", "futures_prev_low", "futures_prev_open"}.issubset(
            prepared.columns
        )
        else nan_series
    )

    # 4. 고정 23컬럼(키 4개 + 피처 19개) 단일 프레임 조립 반환
    return pd.DataFrame(
        {
            "trade_date": prepared["trade_date"],
            "job_id": job_ids,
            "canonical_key": prepared["canonical_key"],
            "available_at": prepared["available_at"],
            **close_features,
            "intraday_range_ratio": intraday_range_ratio,
            "volume_ratio_20d": volume_ratio_20d,
            "trading_value_ratio_20d": trading_value_ratio_20d,
            "futures_basis_ratio": futures_basis_ratio,
            "futures_intraday_range_ratio": futures_intraday_range_ratio,
        },
        index=prepared.index,
    )


def _compute_macro_panel_vectorized(prepared: pd.DataFrame, value: pd.Series) -> pd.DataFrame:
    """정렬된 유효 거시 패널 전체에서 5개 보편 파생 피처를 그룹별 일괄 벡터화 산출한다."""
    # 불변식: prepared는 ["job_id", "trade_date"] 오름차순 + RangeIndex + 유효 관측치(value.notna())만
    # 포함하므로 groupby(job_ids, sort=False) 기반 shift/rolling().droplevel(0) 인덱스가 prepared.index와 1:1 일치함.
    # 1. 다기간 차분(1/5/20/60기) 및 60기 롤링 Z-Score 계산(표준편차 0 또는 극소 시 NaN 격리)
    job_ids = prepared["job_id"]
    value_grp = value.groupby(job_ids, sort=False)
    changes = {window: value - value_grp.shift(window) for window in _LOOKBACK_WINDOWS}

    rolling_mean_60 = value_grp.rolling(window=_LONG_ROLLING_WINDOW).mean().droplevel(0)
    rolling_std_60 = value_grp.rolling(window=_LONG_ROLLING_WINDOW).std().droplevel(0)
    value_zscore_60d = _safe_divide(value - rolling_mean_60, rolling_std_60)

    # 2. 비일간(W/M/Q/S/A 등) 행은 1기 차분(value_change_1d)만 유지하고 일간 전용 4컬럼 NaN 마스킹
    if "frequency" in prepared.columns:
        freq_norm = prepared["frequency"].astype("string").fillna("D").str.strip().str.upper()
        non_daily_mask = ((freq_norm != "D") & (freq_norm != "")).to_numpy(dtype=bool)
        if non_daily_mask.any():
            daily_mask = ~non_daily_mask
            for window in (_FAST_WINDOW, _SHORT_ROLLING_WINDOW, _LONG_ROLLING_WINDOW):
                changes[window] = changes[window].where(daily_mask, np.nan)
            value_zscore_60d = value_zscore_60d.where(daily_mask, np.nan)

    # 3. 고정 9컬럼(키 4개 + 피처 5개) 단일 프레임 조립 반환
    return pd.DataFrame(
        {
            "trade_date": prepared["trade_date"],
            "job_id": job_ids,
            "canonical_key": prepared["canonical_key"],
            "available_at": prepared["available_at"],
            "value_change_1d": changes[1],
            "value_change_5d": changes[_FAST_WINDOW],
            "value_change_20d": changes[_SHORT_ROLLING_WINDOW],
            "value_change_60d": changes[_LONG_ROLLING_WINDOW],
            "value_zscore_60d": value_zscore_60d,
        },
        index=prepared.index,
    )


def _finalize_panel_output(
    result_df: pd.DataFrame,
    output_cols: tuple[str, ...],
    feature_cols: tuple[str, ...],
) -> pd.DataFrame:
    """패널 산출 프레임의 비유한값 정제, float64 캐스팅 및 표준 정렬을 수행한다."""
    # 1. 모든 피처 컬럼의 비유한값 NaN 정제 및 float64 고정
    for col in feature_cols:
        result_df[col] = _sanitize_finite_numeric(result_df[col])

    # 2. (trade_date, job_id) 오름차순 안정 정렬 및 출력 스키마 순서 고정
    return (
        result_df.loc[:, list(output_cols)]
        .sort_values(["trade_date", "job_id"], kind="mergesort")
        .reset_index(drop=True)
    )
