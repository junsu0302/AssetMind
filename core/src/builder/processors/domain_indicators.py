"""선언적 설정(configs/pipeline/indicators.yaml) 기반 타겟 독립적 도메인 파생 지표를 산출한다."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.config.schemas.pipeline.indicators import DomainIndicatorConfig

# ==============================================================================
# Constants & Configuration
# ==============================================================================
INDICATOR_COL_PREFIX: str = "indicator_"  # 와이드 마트 결합 시 도메인 지표 컬럼 접두사


# ==============================================================================
# Public API Functions
# ==============================================================================
def compute_silver_domain_indicators(
    market_ohlcv_df: pd.DataFrame,
    macro_series_df: pd.DataFrame,
    indicators: Mapping[str, DomainIndicatorConfig],
    *,
    scope: str,
) -> pd.DataFrame:
    """Silver Long 원장에서 지정 시장(scope)의 타겟 독립적 도메인 파생 지표를 산출한다.

    Args:
        market_ohlcv_df (pd.DataFrame): 시장 OHLCV 표준 Long 원장.
        macro_series_df (pd.DataFrame): 거시·금리 시계열 표준 Long 원장.
        indicators (Mapping[str, DomainIndicatorConfig]): 선언적 도메인 지표 정책 매핑.
        scope (str): 실행 대상 시장 범위(``"asia"``, ``"global"``, ``"crypto"``).

    Returns:
        pd.DataFrame: ``(trade_date, indicator_id, market, category, value)`` 스키마의 Long DataFrame.
            산출 가능한 지표가 없으면 빈 DataFrame을 반환한다.
    """
    # 1. 현재 시장 scope에 해당하는 지표 정책만 선별
    scoped = {ind_id: cfg for ind_id, cfg in indicators.items() if cfg.scope == scope}
    if not scoped:
        return pd.DataFrame()

    # 2. 지표별 좌항·우항·분모 시계열을 Long 원장에서 조회해 단일 시점 연산 수행
    series_cache: dict[tuple[str, str], pd.Series] = {}
    parts: list[pd.DataFrame] = []
    for indicator_id, cfg in scoped.items():
        left = _lookup_long_series(
            cfg.left_job, cfg.left_col, market_ohlcv_df, macro_series_df, series_cache
        )
        right = _lookup_long_series(
            cfg.right_job, cfg.right_col, market_ohlcv_df, macro_series_df, series_cache
        )
        denom = (
            _lookup_long_series(
                cfg.left_job, cfg.denom_col, market_ohlcv_df, macro_series_df, series_cache
            )
            if cfg.denom_col is not None
            else None
        )
        computed = _compute_indicator_series(cfg.operation, left, right, denom)
        valid = computed.dropna()
        if valid.empty:
            continue

        parts.append(
            pd.DataFrame(
                {
                    "trade_date": valid.index,
                    "indicator_id": indicator_id,
                    "market": scope,
                    "category": cfg.category,
                    "value": valid.to_numpy(dtype=np.float64),
                }
            )
        )

    # 3. 산출 결과 통합 및 PK 정렬 반환
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.drop_duplicates(subset=["indicator_id", "trade_date"], keep="last")
    return combined.sort_values(["trade_date", "indicator_id"], kind="mergesort").reset_index(
        drop=True
    )


def compute_cross_domain_indicators(
    wide_df: pd.DataFrame,
    indicators: Mapping[str, DomainIndicatorConfig],
) -> pd.DataFrame:
    """통합 Wide DataFrame에서 교차 시장(scope='cross') 타겟 독립적 도메인 지표를 결합한다.

    Args:
        wide_df (pd.DataFrame): 전 시장 Silver가 결합된 ``trade_date`` 인덱스 Wide DataFrame.
        indicators (Mapping[str, DomainIndicatorConfig]): 선언적 도메인 지표 정책 매핑.

    Returns:
        pd.DataFrame: ``indicator_{indicator_id}`` 컬럼이 추가된 복사본 DataFrame.
    """
    # 1. 교차 시장(scope="cross") 지표 선별 및 빈 입력 조기 반환
    if wide_df.empty:
        return wide_df.copy()
    cross_indicators = {ind_id: cfg for ind_id, cfg in indicators.items() if cfg.scope == "cross"}
    if not cross_indicators:
        return wide_df.copy()

    # 2. 와이드 컬럼({job_id}_{col}) 조회 후 동일 단일 시점 연산 헬퍼로 파생 컬럼 부착
    result = wide_df.copy()
    for indicator_id, cfg in cross_indicators.items():
        left_name = f"{cfg.left_job}_{cfg.left_col}"
        right_name = f"{cfg.right_job}_{cfg.right_col}"
        if left_name not in result.columns or right_name not in result.columns:
            continue

        left = pd.to_numeric(result[left_name], errors="coerce")
        right = pd.to_numeric(result[right_name], errors="coerce")
        denom: pd.Series | None = None
        if cfg.denom_col is not None:
            denom_name = f"{cfg.left_job}_{cfg.denom_col}"
            if denom_name not in result.columns:
                continue
            denom = pd.to_numeric(result[denom_name], errors="coerce")

        computed = _compute_indicator_series(cfg.operation, left, right, denom)
        result[f"{INDICATOR_COL_PREFIX}{indicator_id}"] = computed.astype("float64")
    return result


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _lookup_long_series(
    job_id: str,
    col_name: str,
    market_ohlcv_df: pd.DataFrame,
    macro_series_df: pd.DataFrame,
    cache: dict[tuple[str, str], pd.Series],
) -> pd.Series:
    """Long 원장(macro_series 우선, market_ohlcv 폴백)에서 (job_id, col_name) 시계열을 조회·캐싱한다."""
    # 1. 캐시 히트 시 즉시 반환
    cache_key = (job_id, col_name)
    if cache_key in cache:
        return cache[cache_key]

    # 2. macro_series 및 market_ohlcv에서 대상 job_id·컬럼 추출
    series = pd.Series(dtype="float64")
    for source_df in (macro_series_df, market_ohlcv_df):
        if source_df.empty or col_name not in source_df.columns:
            continue
        subset = source_df.loc[source_df["job_id"] == job_id, ["trade_date", col_name]]
        if subset.empty:
            continue
        deduped = subset.drop_duplicates(subset=["trade_date"], keep="last").set_index("trade_date")
        series = pd.to_numeric(deduped[col_name], errors="coerce").sort_index(kind="mergesort")
        break

    cache[cache_key] = series
    return series


def _compute_indicator_series(
    operation: str,
    left: pd.Series,
    right: pd.Series,
    denom: pd.Series | None = None,
) -> pd.Series:
    """연산 유형(spread, ratio_minus_one, intraday_range)에 따라 단일 시점 파생 시계열을 계산한다."""
    # 1. 빈 피연산자 조기 반환 및 비유한값 차단
    if left.empty or right.empty:
        return pd.Series(dtype="float64")

    if operation == "spread":
        raw = left - right
    elif operation == "ratio_minus_one":
        safe_right = right.where(right > 0.0)
        raw = (left / safe_right) - 1.0
    elif operation == "intraday_range":
        if denom is None or denom.empty:
            return pd.Series(dtype="float64")
        safe_denom = denom.where(denom > 0.0)
        # 역전 시세(high < low)는 0.0 위조 대신 NaN 격리(diff 기반 비교로 인덱스 불일치 안전)
        diff = left - right
        raw = diff.where(diff >= 0.0) / safe_denom
    else:
        raise ValueError(f"지원하지 않는 도메인 지표 연산 유형입니다: {operation!r}")

    return raw.replace([np.inf, -np.inf], np.nan)
