"""Silver 원천 변환 결과를 자산군별 표준 Long Format 원장과 구조적 품질 플래그로 정규화한다."""

from __future__ import annotations

import datetime
from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.builder.processors.domain_indicators import INDICATOR_COL_PREFIX
from src.common.dtos import ResolvedJobSpec
from src.preprocessor.tasks._common import HIDDEN_ZERO_EPSILON

# ==============================================================================
# Constants & Configuration
# ==============================================================================
SILVER_TABLE_MARKET_OHLCV: str = "market_ohlcv"  # 시세·환율·원자재·가상자산 표준 Long 원장명
SILVER_TABLE_MACRO_SERIES: str = "macro_series"  # 거시경제·금리 시계열 표준 Long 원장명
SILVER_TABLE_DOMAIN_INDICATORS: str = "domain_indicators"  # 단일 시장 도메인 파생 지표 원장명
MARKET_OHLCV_VALUE_COLS: tuple[str, ...] = (  # market_ohlcv 고정 데이터 컬럼 순서
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "change_price",
    "change_rate",
    "volume",
    "trading_value",
    "futures_prev_open",
    "futures_prev_high",
    "futures_prev_low",
    "price_change_sign",
)
_POSITIVE_PRICE_COLS: tuple[str, ...] = (  # 숨은 0 결측(|x| < 1e-8) 및 음수 검사 대상 양수 필수 가격 컬럼
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "futures_prev_open",
    "futures_prev_high",
    "futures_prev_low",
)


# ==============================================================================
# Public API Functions
# ==============================================================================
def build_canonical_silver_tables(
    job_frames: Mapping[str, pd.DataFrame],
    job_specs: Mapping[str, ResolvedJobSpec],
    *,
    market: str,
    as_of_date: datetime.date,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """작업별 변환 DataFrame을 자산군별 표준 Long Format(market_ohlcv, macro_series)으로 정규화한다.

    구조적 정제(양수 필수 가격의 숨은 0 → NaN 정규화, 고가<저가·음수 거래량 품질 플래깅)와
    ``(job_id, trade_date)`` 기본키 중복 제거를 함께 수행한다.

    Args:
        job_frames (Mapping[str, pd.DataFrame]): ``job_id``별 스키마 변환 완료 DataFrame 매핑.
        job_specs (Mapping[str, ResolvedJobSpec]): ``job_id``별 메타데이터(asset_class, canonical_key 등) 매핑.
        market (str): 소속 시장 스케줄 그룹(``"asia"``, ``"global"``, ``"crypto"``).
        as_of_date (datetime.date): 이번 수집·정제 기준일(거시지표 ``as_of_date`` 기록용).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(market_ohlcv_df, macro_series_df)`` 쌍.
            해당 자산군 행이 없으면 빈 DataFrame을 반환한다.
    """
    # 1. 자산군(macro vs 비-macro)별로 정규화된 Long 행 프레임 분리 누적
    ohlcv_parts: list[pd.DataFrame] = []
    macro_parts: list[pd.DataFrame] = []
    as_of_ts = pd.Timestamp(as_of_date)

    for job_id, raw_df in job_frames.items():
        if raw_df.empty or "trade_date" not in raw_df.columns:
            continue
        spec = job_specs.get(job_id)
        if spec is None:
            continue

        if spec.asset_class == "macro":
            macro_parts.append(_normalize_macro_frame(raw_df, spec, market=market, as_of_ts=as_of_ts))
        else:
            ohlcv_parts.append(_normalize_ohlcv_frame(raw_df, spec, market=market))

    # 2. 자산군별 결합 및 (job_id, trade_date) PK 중복 제거·정렬
    market_ohlcv_df = _finalize_long_table(
        ohlcv_parts,
        key_cols=["job_id", "trade_date"],
        sort_cols=["trade_date", "job_id"],
    )
    macro_series_df = _finalize_long_table(
        macro_parts,
        key_cols=["job_id", "trade_date"],
        sort_cols=["trade_date", "job_id"],
    )
    return market_ohlcv_df, macro_series_df


def pivot_silver_tables_to_wide(
    market_ohlcv_df: pd.DataFrame,
    macro_series_df: pd.DataFrame,
    domain_indicators_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Long Format Silver 원장들을 ``trade_date`` 인덱스의 분석용 Wide DataFrame으로 피벗 결합한다.

    Args:
        market_ohlcv_df (pd.DataFrame): 통합된 ``market_ohlcv`` Long 원장.
        macro_series_df (pd.DataFrame): 통합된 ``macro_series`` Long 원장.
        domain_indicators_df (pd.DataFrame | None, optional): 통합된 ``domain_indicators`` Long 원장.

    Returns:
        pd.DataFrame: ``trade_date`` 오름차순 DatetimeIndex를 가진 Wide DataFrame.
    """
    # 1. 각 Long 원장을 {job_id}_{col} 또는 indicator_{id} 컬럼 체계로 피벗
    wide_parts: list[pd.DataFrame] = []
    non_daily_macro_cols: list[str] = []
    if not market_ohlcv_df.empty:
        wide_parts.append(_pivot_ohlcv_long(market_ohlcv_df))
    if not macro_series_df.empty:
        macro_wide, non_daily_macro_cols = _pivot_macro_long(macro_series_df)
        wide_parts.append(macro_wide)
    if domain_indicators_df is not None and not domain_indicators_df.empty:
        wide_parts.append(_pivot_indicators_long(domain_indicators_df))

    if not wide_parts:
        return pd.DataFrame()

    # 2. 외부 조인 결합·trade_date 오름차순 정렬 후 통합 거래일 축에서 비일간 거시지표 인과 ffill 적용
    wide = pd.concat(wide_parts, axis=1)
    dt_index = pd.DatetimeIndex(pd.to_datetime(wide.index))
    if dt_index.tz is not None:
        dt_index = dt_index.tz_localize(None)
    wide.index = dt_index.normalize()
    wide.index.name = "trade_date"
    wide = wide.sort_index(kind="mergesort")
    if non_daily_macro_cols:
        target_macro_cols = [col for col in non_daily_macro_cols if col in wide.columns]
        if target_macro_cols:
            wide[target_macro_cols] = wide[target_macro_cols].ffill()
    return wide


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _normalize_trade_date_series(series: pd.Series) -> pd.Series:
    """거래일 시리즈를 tz-naive 자정 기준 datetime64[ns]로 통일한다."""
    # 1. datetime 파싱 및 타임존 포함 시 제거 후 일 단위 정규화
    parsed = pd.to_datetime(series, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.dt.normalize()


def _normalize_ohlcv_frame(
    raw_df: pd.DataFrame,
    spec: ResolvedJobSpec,
    *,
    market: str,
) -> pd.DataFrame:
    """단일 시세·환율·원자재·가상자산 DataFrame을 표준 market_ohlcv Long 스키마로 정규화한다."""
    # 1. 표준 메타 컬럼 및 고정 스키마 컬럼 정렬·결측 보강
    work = raw_df.copy()
    work["trade_date"] = _normalize_trade_date_series(work["trade_date"])
    work = work.dropna(subset=["trade_date"]).reset_index(drop=True)

    result = pd.DataFrame(index=work.index)
    result["trade_date"] = work["trade_date"]
    result["job_id"] = spec.job_id
    result["canonical_key"] = spec.canonical_key or spec.job_id
    result["asset_class"] = spec.asset_class or "market"
    result["market"] = market

    for col in MARKET_OHLCV_VALUE_COLS:
        if col in work.columns:
            result[col] = work[col]
        elif col == "price_change_sign":
            result[col] = pd.Series(pd.NA, index=work.index, dtype="string")
        else:
            result[col] = np.nan

    # 2. 양수 필수 가격의 비유한값·숨은 0(|x| < 1e-8) → NaN 정규화 및 음수 가격·품질 플래그 판정
    zero_fixed = pd.Series(False, index=result.index, dtype=bool)
    invalid_negative_price = pd.Series(False, index=result.index, dtype=bool)
    invalid_non_finite = pd.Series(False, index=result.index, dtype=bool)
    for col in _POSITIVE_PRICE_COLS:
        numeric_col = pd.to_numeric(result[col], errors="coerce")
        is_inf = numeric_col.notna() & ~np.isfinite(numeric_col.to_numpy(dtype=float, na_value=np.nan))
        if is_inf.any():
            numeric_col = numeric_col.mask(is_inf, np.nan)
            invalid_non_finite = invalid_non_finite | is_inf

        is_hidden_zero = numeric_col.notna() & (numeric_col.abs() < HIDDEN_ZERO_EPSILON)
        if is_hidden_zero.any():
            numeric_col = numeric_col.mask(is_hidden_zero, np.nan)
            zero_fixed = zero_fixed | is_hidden_zero

        is_negative = numeric_col.notna() & (numeric_col <= 0.0)
        if is_negative.any():
            invalid_negative_price = invalid_negative_price | is_negative

        cast_col = numeric_col.astype("float32")
        cast_inf = cast_col.notna() & ~np.isfinite(cast_col.to_numpy(dtype=float, na_value=np.nan))
        if cast_inf.any():
            cast_col = cast_col.mask(cast_inf, np.nan)
            invalid_non_finite = invalid_non_finite | cast_inf
        result[col] = cast_col

    for col, dtype_name in (
        ("change_price", "float32"),
        ("change_rate", "float32"),
        ("volume", "float64"),
        ("trading_value", "float64"),
    ):
        numeric_col = pd.to_numeric(result[col], errors="coerce").astype(dtype_name)
        is_inf = numeric_col.notna() & ~np.isfinite(numeric_col.to_numpy(dtype=float, na_value=np.nan))
        if is_inf.any():
            numeric_col = numeric_col.mask(is_inf, np.nan)
            invalid_non_finite = invalid_non_finite | is_inf
        result[col] = numeric_col
    result["price_change_sign"] = result["price_change_sign"].astype("string")

    invalid_hl = result["high"].notna() & result["low"].notna() & (result["high"] < result["low"])
    invalid_vol = result["volume"].notna() & (result["volume"] < 0.0)
    invalid_val = result["trading_value"].notna() & (result["trading_value"] < 0.0)

    result["is_zero_price_fixed"] = zero_fixed
    result["is_quality_valid"] = ~(
        invalid_hl | invalid_negative_price | invalid_vol | invalid_val | invalid_non_finite
    )
    return result


def _normalize_macro_frame(
    raw_df: pd.DataFrame,
    spec: ResolvedJobSpec,
    *,
    market: str,
    as_of_ts: pd.Timestamp,
) -> pd.DataFrame:
    """단일 거시·금리 DataFrame을 표준 macro_series Long 스키마로 정규화한다."""
    # 1. 거래일·수치값 정규화 및 비유한값(float32 오버플로우 포함) 품질 플래그 산출
    work = raw_df.copy()
    work["trade_date"] = _normalize_trade_date_series(work["trade_date"])
    work = work.dropna(subset=["trade_date"]).reset_index(drop=True)

    values = (
        pd.to_numeric(work["value"], errors="coerce")
        if "value" in work.columns
        else pd.Series(np.nan, index=work.index, dtype="float64")
    )
    cast_values = values.astype("float32")
    finite_mask = np.isfinite(cast_values.to_numpy(dtype=float, na_value=np.nan))

    result = pd.DataFrame(
        {
            "trade_date": work["trade_date"],
            "job_id": spec.job_id,
            "canonical_key": spec.canonical_key or spec.job_id,
            "frequency": spec.frequency.strip().upper() or "D",
            "market": market,
            "value": cast_values.where(finite_mask, np.nan),
            "as_of_date": as_of_ts,
            "is_quality_valid": pd.Series(finite_mask, index=work.index, dtype=bool),
        }
    )
    return result


def _finalize_long_table(
    parts: list[pd.DataFrame],
    *,
    key_cols: list[str],
    sort_cols: list[str] | None = None,
) -> pd.DataFrame:
    """분리 생성된 Long 프레임들을 결합해 PK 중복 제거 및 지정 정렬 키 기준 안정 정렬한다."""
    # 1. 빈 목록 조기 반환 후 결합·중복 제거·정렬
    non_empty = [df for df in parts if not df.empty]
    if not non_empty:
        return pd.DataFrame()
    combined = pd.concat(non_empty, ignore_index=True)
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    resolved_sort = sort_cols or key_cols
    return combined.sort_values(resolved_sort, kind="mergesort").reset_index(drop=True)


def _pivot_ohlcv_long(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """market_ohlcv Long 원장을 수치 컬럼 중심의 {job_id}_{col} 와이드 매트릭스로 피벗한다."""
    # 1. 분석·전처리 대상 수치 컬럼만 선별해 중복 제거 후 단일 패스 피벗
    work = ohlcv_df.copy()
    work["trade_date"] = _normalize_trade_date_series(work["trade_date"])
    work = work.dropna(subset=["trade_date"]).drop_duplicates(subset=["job_id", "trade_date"], keep="last")

    numeric_value_cols = [
        col
        for col in MARKET_OHLCV_VALUE_COLS
        if col != "price_change_sign" and col in work.columns and work[col].notna().any()
    ]
    if not numeric_value_cols:
        return pd.DataFrame()

    pivoted = work.pivot(index="trade_date", columns="job_id", values=numeric_value_cols)
    pivoted.columns = [f"{job_id}_{col}" for col, job_id in pivoted.columns]
    # 전부 NaN인 미보유 컬럼(예: 해외지수의 futures_prev_open) 제거로 와이드 희소성 방지
    return pivoted.dropna(axis=1, how="all")


def _pivot_macro_long(macro_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """macro_series Long 원장을 {job_id}_value 와이드 매트릭스로 피벗하고 비일간 컬럼 목록을 함께 반환한다."""
    # 1. PK 중복 제거 후 피벗 및 통합 축 ffill 대상 비일간(W/M/Q/S/A) 컬럼 목록 추출
    work = macro_df.copy()
    work["trade_date"] = _normalize_trade_date_series(work["trade_date"])
    work = work.dropna(subset=["trade_date"]).drop_duplicates(subset=["job_id", "trade_date"], keep="last")

    pivoted = work.pivot(index="trade_date", columns="job_id", values="value").sort_index(kind="mergesort")
    non_daily_cols: list[str] = []
    if "frequency" in work.columns:
        normalized_freq = work["frequency"].astype("string").str.strip().str.upper()
        non_daily_jobs = set(work.loc[normalized_freq.isin({"W", "M", "Q", "S", "A"}), "job_id"].unique())
        non_daily_cols = [f"{job_id}_value" for job_id in pivoted.columns if job_id in non_daily_jobs]

    pivoted.columns = [f"{job_id}_value" for job_id in pivoted.columns]
    return pivoted, non_daily_cols


def _pivot_indicators_long(indicators_df: pd.DataFrame) -> pd.DataFrame:
    """domain_indicators Long 원장을 indicator_{indicator_id} 와이드 매트릭스로 피벗한다."""
    # 1. (indicator_id, trade_date) 중복 제거 후 단일 피벗 및 공용 접두사 부착
    work = indicators_df.copy()
    work["trade_date"] = _normalize_trade_date_series(work["trade_date"])
    work = work.dropna(subset=["trade_date"]).drop_duplicates(
        subset=["indicator_id", "trade_date"], keep="last"
    )
    pivoted = work.pivot(index="trade_date", columns="indicator_id", values="value")
    pivoted.columns = [f"{INDICATOR_COL_PREFIX}{ind_id}" for ind_id in pivoted.columns]
    return pivoted
