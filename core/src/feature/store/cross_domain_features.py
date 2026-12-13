"""전 도메인 Silver Long 원장 기반 교차 도메인·선언적 지표·공통 달력 파생 피처 엔진.

``macro``, ``market``, ``commodity``, ``crypto``, ``equity`` 등 복수 도메인의 Long 원장에서
참조 대상 ``job_id``만 사전 선별·캐싱하여 선언적 다중 시계열 지표, 교차 도메인 시계열
변화·시차·상관 피처, 그리고 공통 달력 피처를 고정 4컬럼 Long 스키마로 산출한다.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.feature.store.panel_features import (
    _compute_intraday_range,
    _normalize_trade_date_series,
    _safe_divide,
    _sanitize_finite_numeric,
    _sanitize_positive_numeric,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 출력 스키마 계약 상수 (외부 Gold 빌더 재사용)
CROSS_DOMAIN_OUTPUT_COLS: tuple[str, ...] = (  # 교차 도메인 피처 고정 4컬럼 출력 스키마
    "trade_date",
    "feature_id",
    "category",
    "value",
)

# 교차 도메인 시계열 피처 공용 파라미터 및 참조 job_id 선언 (사전 필터링·연산 공용 SSOT)
_CROSS_SERIES_WINDOW: int = 20  # 금리차 변화·모멘텀·BTC-NASDAQ 상관 공용 20거래일 윈도우
_CROSS_PRICE_JOB_IDS: tuple[str, str, str] = (  # 시차 수익률·BTC 상관 참조 시세 job_id(NASDAQ, KOSPI, BTC)
    "kis_nasdaq_daily",
    "kis_kospi_daily",
    "upbit_krw_btc_daily",
)
_SPREAD_CHANGE_SPECS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (  # 금리차 20일 변화량 피처 정의(feature_id, category, left_jobs, right_jobs)
    (
        "us_yield_spread_change_20d",
        "yield_spread",
        ("fred_us_treasury_10y_daily",),
        ("fred_us_treasury_2y_daily",),
    ),
    (
        "korea_us_rate_diff_momentum_20d",
        "rate_diff",
        ("ecos_bok_base_rate_daily",),
        ("fred_us_base_rate_daily", "fred_us_base_rate"),
    ),
)


# ==============================================================================
# Public API Functions
# ==============================================================================
def compute_cross_domain_features(
    domain_frames: Mapping[str, pd.DataFrame],
    indicators: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """전 도메인 Silver 원장에서 선언적 지표·교차 시계열·공통 달력 피처(4컬럼)를 산출한다.

    입력 ``domain_frames`` 중 일부 도메인이 비어 있거나 생략되어도 예외 없이 동작하며,
    양쪽 원천 시계열이 모두 존재하는 피처만 graceful하게 산출한다. 선언적 ``indicators``는
    ``scope`` 필드에 의존하지 않고 전달된 모든 지표의 연산 유형을 선행 검증한 뒤 전 도메인
    원장에서 참조 대상 ``job_id``만 선별·캐싱해 계산한다.

    Args:
        domain_frames (Mapping[str, pd.DataFrame]): 도메인별 Silver Long DataFrame 매핑
            (예: ``{"macro": ..., "market": ..., "commodity": ..., "crypto": ...}``).
        indicators (Mapping[str, Any] | None, optional): 선언적 다중 시계열 지표 설정 매핑.
            각 값은 ``category``, ``operation``, ``left_job``, ``left_col``, ``right_job``,
            ``right_col``, ``denom_col`` 속성을 제공해야 한다.

    Returns:
        pd.DataFrame: ``CROSS_DOMAIN_OUTPUT_COLS``(``trade_date``, ``feature_id``,
            ``category``, ``value(float64)``) 스키마의 Long DataFrame.
            유효(``notna``) 행만 포함하며 ``(feature_id, trade_date)`` PK 중복 제거 후
            ``["trade_date", "feature_id"]`` 오름차순으로 정렬한다.

    Raises:
        ValueError: ``indicators``에 지원하지 않는 ``operation``이 지정된 경우.
    """
    # 1. 선언적 지표 연산 화이트리스트 선행 검증 및 참조 대상 job_id 집합 수집
    target_job_ids = _collect_target_job_ids(indicators)

    # 2. 달력용 단일 날짜 컬럼 추출 및 참조 대상 job_id 소수 행만 O(1) 조회용 매핑 구축
    job_frames, all_trade_dates = _prepare_domain_frames(domain_frames, target_job_ids)
    if all_trade_dates.empty:
        return _empty_cross_domain_frame()

    # 3. (job_id, col) 공유 Lazy 캐시 기반 3개 피처 그룹 순차 산출
    series_cache: dict[tuple[str, str], pd.Series] = {}
    parts: list[pd.DataFrame] = []

    if indicators:
        parts.extend(_compute_declarative_indicators(job_frames, indicators, series_cache))
    parts.extend(_compute_cross_series_features(job_frames, series_cache))
    parts.extend(_compute_calendar_features(all_trade_dates))

    # 4. 비유한값·결측 제거, PK 중복 제거 및 (trade_date, feature_id) 오름차순 정렬 반환
    return _finalize_cross_domain_output(parts)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _empty_cross_domain_frame() -> pd.DataFrame:
    """표준 4컬럼 스키마와 dtype을 갖춘 빈 교차 도메인 피처 DataFrame을 생성한다."""
    # 1. 출력 스키마 계약(CROSS_DOMAIN_OUTPUT_COLS) 순서대로 빈 시리즈 조립
    dtypes = {
        "trade_date": "datetime64[ns]",
        "feature_id": "object",
        "category": "object",
        "value": "float64",
    }
    return pd.DataFrame({col: pd.Series(dtype=dtypes[col]) for col in CROSS_DOMAIN_OUTPUT_COLS})


def _collect_target_job_ids(indicators: Mapping[str, Any] | None) -> set[str]:
    """교차 피처와 선언적 지표가 참조하는 job_id를 사전 수집하고 연산 화이트리스트를 검증한다."""
    # 1. 고정 교차 시계열 4종 참조 job_id 등록
    target_job_ids: set[str] = set(_CROSS_PRICE_JOB_IDS)
    for _, _, left_jobs, right_jobs in _SPREAD_CHANGE_SPECS:
        target_job_ids.update(left_jobs)
        target_job_ids.update(right_jobs)

    # 2. 선언적 지표 연산 유형 선행 검증(원천 부재 시에도 Fail-Fast) 및 job_id 추가
    if indicators:
        supported_ops = frozenset({"spread", "ratio_minus_one", "intraday_range"})
        for cfg in indicators.values():
            if cfg.operation not in supported_ops:
                raise ValueError(f"지원하지 않는 도메인 지표 연산 유형입니다: {cfg.operation!r}")
            target_job_ids.add(cfg.left_job)
            target_job_ids.add(cfg.right_job)

    return target_job_ids


def _prepare_domain_frames(
    domain_frames: Mapping[str, pd.DataFrame],
    target_job_ids: set[str],
) -> tuple[dict[str, list[pd.DataFrame]], pd.DatetimeIndex]:
    """달력용 고유 거래일 축을 단일 컬럼으로 수집하고 타겟 job_id 행만 프레임 목록으로 보관한다."""
    # 1. 도메인별 trade_date 단일 시리즈만 정규화해 고유 거래일 수집 및 타겟 job_id 행 선별
    job_frames: dict[str, list[pd.DataFrame]] = {}
    unique_date_arrays: list[pd.DatetimeIndex] = []

    for frame in domain_frames.values():
        if frame is None or frame.empty or "trade_date" not in frame.columns:
            continue
        normalized_dates = _normalize_trade_date_series(frame["trade_date"])
        valid_date_mask = normalized_dates.notna()
        if not valid_date_mask.any():
            continue

        unique_date_arrays.append(pd.DatetimeIndex(normalized_dates.loc[valid_date_mask].unique()))
        if "job_id" not in frame.columns:
            continue

        # 비참조 대규모 도메인(예: equity 850종)은 행 복사 0건으로 즉시 스킵
        matched_mask = valid_date_mask & frame["job_id"].isin(target_job_ids)
        if not matched_mask.any():
            continue

        matched = frame.loc[matched_mask].copy()
        matched["trade_date"] = normalized_dates.loc[matched_mask]
        # 이종 컬럼 NaN 패딩 덮어쓰기와 루프 내 반복 concat을 피하기 위해 원본 프레임별 목록 보관
        for raw_job_id, group in matched.groupby("job_id", sort=False, observed=True):
            job_frames.setdefault(str(raw_job_id), []).append(group)

    # 2. 전 도메인 합집합 고유 거래일 오름차순 DatetimeIndex 구성
    if not unique_date_arrays:
        return job_frames, pd.DatetimeIndex([], dtype="datetime64[ns]")
    all_trade_dates = pd.DatetimeIndex(
        np.unique(np.concatenate([arr.to_numpy() for arr in unique_date_arrays]))
    ).as_unit("ns")
    return job_frames, all_trade_dates


def _lookup_domain_series(
    job_id: str,
    col_name: str,
    job_frames: Mapping[str, list[pd.DataFrame]],
    cache: dict[tuple[str, str], pd.Series],
) -> pd.Series:
    """사전 인덱싱된 job_id 프레임 목록에서 대상 컬럼 보유 프레임만 선별해 O(1) 조회·캐싱한다."""
    # 1. 캐시 히트 시 즉시 반환
    cache_key = (job_id, col_name)
    if cache_key in cache:
        return cache[cache_key]

    # 2. col_name 보유 프레임만 선별해 불필요한 concat·NaN 패딩 오염 없이 정렬 시계열 추출
    col_frames = [
        frame.loc[:, ["trade_date", col_name]]
        for frame in job_frames.get(job_id, ())
        if col_name in frame.columns
    ]
    if not col_frames:
        series = pd.Series(dtype="float64")
    else:
        source = col_frames[0] if len(col_frames) == 1 else pd.concat(col_frames, ignore_index=True)
        deduped = source.drop_duplicates(subset=["trade_date"], keep="last").set_index("trade_date")
        series = _sanitize_finite_numeric(deduped[col_name]).sort_index(kind="mergesort")

    cache[cache_key] = series
    return series


def _compute_declarative_indicators(
    job_frames: Mapping[str, list[pd.DataFrame]],
    indicators: Mapping[str, Any],
    cache: dict[tuple[str, str], pd.Series],
) -> list[pd.DataFrame]:
    """선언적 다중 시계열 지표 설정(indicators)을 전 도메인 원장에서 일괄 산출한다."""
    # 1. 지표별 좌항·우항·선택 분모 시계열 조회 및 단일 시점 연산 적용
    parts: list[pd.DataFrame] = []
    for indicator_id, cfg in indicators.items():
        left = _lookup_domain_series(cfg.left_job, cfg.left_col, job_frames, cache)
        right = _lookup_domain_series(cfg.right_job, cfg.right_col, job_frames, cache)
        denom_col = getattr(cfg, "denom_col", None)
        denom = (
            _lookup_domain_series(cfg.left_job, denom_col, job_frames, cache)
            if denom_col is not None
            else None
        )

        computed = _compute_indicator_operation(cfg.operation, left, right, denom)
        frame = _build_long_feature_frame(
            computed,
            feature_id=indicator_id,
            category=cfg.category,
        )
        if frame is not None:
            parts.append(frame)
    return parts


def _compute_indicator_operation(
    operation: str,
    left: pd.Series,
    right: pd.Series,
    denom: pd.Series | None = None,
) -> pd.Series:
    """연산 유형(spread, ratio_minus_one, intraday_range)에 따라 단일 시점 파생 시계열을 계산한다."""
    # 1. 빈 피연산자 조기 반환 후 연산 유형별 양수·극소 분모(1e-8)·역전 시세 격리 적용
    if left.empty or right.empty:
        return pd.Series(dtype="float64")

    if operation == "spread":
        raw = left - right
    elif operation == "ratio_minus_one":
        clean_left = _sanitize_positive_numeric(left)
        clean_right = _sanitize_positive_numeric(right)
        raw = _safe_divide(clean_left, clean_right) - 1.0
    else:
        # 선행 _collect_target_job_ids에서 화이트리스트 검증이 완료된 intraday_range 연산
        if denom is None or denom.empty:
            return pd.Series(dtype="float64")
        raw = _compute_intraday_range(left, right, denom)

    return raw.replace([np.inf, -np.inf], np.nan)


def _compute_cross_series_features(
    job_frames: Mapping[str, list[pd.DataFrame]],
    cache: dict[tuple[str, str], pd.Series],
) -> list[pd.DataFrame]:
    """교차 도메인 시계열 변화·시차·상관 피처 4종을 원천 존재 시 graceful하게 산출한다."""
    # 1. 금리 스프레드·한미 기준금리 격차 20일 변화량 2종 산출(유효 관측 보유 후보 폴백 + 공통 거래일 정렬)
    parts: list[pd.DataFrame] = []
    for feature_id, category, left_jobs, right_jobs in _SPREAD_CHANGE_SPECS:
        left = next(
            (
                series
                for jid in left_jobs
                if (series := _lookup_domain_series(jid, "value", job_frames, cache)).notna().any()
            ),
            pd.Series(dtype="float64"),
        )
        right = next(
            (
                series
                for jid in right_jobs
                if (series := _lookup_domain_series(jid, "value", job_frames, cache)).notna().any()
            ),
            pd.Series(dtype="float64"),
        )
        common_idx = left.index.intersection(right.index)
        if common_idx.empty:
            continue
        spread = left.reindex(common_idx) - right.reindex(common_idx)
        spread_change = (spread - spread.shift(_CROSS_SERIES_WINDOW)).replace(
            [np.inf, -np.inf], np.nan
        )
        frame = _build_long_feature_frame(
            spread_change,
            feature_id=feature_id,
            category=category,
        )
        if frame is not None:
            parts.append(frame)

    # 2. NASDAQ·KOSPI 시차 수익률 1종: 엄격 과거(t_US < t_KR) 직전 미국 거래일 수익률 매핑
    nasdaq_job, kospi_job, btc_job = _CROSS_PRICE_JOB_IDS
    nasdaq_close = _lookup_domain_series(nasdaq_job, "close", job_frames, cache)
    if nasdaq_close.empty:
        return parts

    kospi_close = _lookup_domain_series(kospi_job, "close", job_frames, cache)
    if not kospi_close.empty:
        nasdaq_ret = _compute_daily_log_return(nasdaq_close)
        kospi_ret = _compute_daily_log_return(kospi_close)
        prev_us_pos = nasdaq_ret.index.searchsorted(kospi_ret.index, side="left") - 1
        valid_pos = prev_us_pos >= 0
        mapped_nasdaq = pd.Series(np.nan, index=kospi_ret.index, dtype="float64")
        if valid_pos.any():
            mapped_nasdaq.iloc[valid_pos] = nasdaq_ret.to_numpy(dtype=np.float64)[
                prev_us_pos[valid_pos]
            ]
        lag_return = (mapped_nasdaq - kospi_ret).replace([np.inf, -np.inf], np.nan)
        lag_frame = _build_long_feature_frame(
            lag_return,
            feature_id="nasdaq_kospi_lag_return_1d",
            category="market_lag",
        )
        if lag_frame is not None:
            parts.append(lag_frame)

    # 3. BTC-NASDAQ 20일 롤링 상관 1종: 공통 거래일 선행 정렬 후 동일 구간 [t_{i-1}, t_i] 로그수익률 산출
    btc_close = _lookup_domain_series(btc_job, "close", job_frames, cache)
    if not btc_close.empty:
        common_idx = btc_close.index.intersection(nasdaq_close.index)
        if not common_idx.empty:
            btc_aligned_ret = _compute_daily_log_return(btc_close.reindex(common_idx))
            nasdaq_aligned_ret = _compute_daily_log_return(nasdaq_close.reindex(common_idx))
            btc_corr = btc_aligned_ret.rolling(window=_CROSS_SERIES_WINDOW).corr(
                nasdaq_aligned_ret
            )
            corr_frame = _build_long_feature_frame(
                btc_corr,
                feature_id="btc_nasdaq_correlation_20d",
                category="cross_correlation",
            )
            if corr_frame is not None:
                parts.append(corr_frame)

    return parts


def _compute_daily_log_return(price_series: pd.Series) -> pd.Series:
    """양수 정제된 종가 시계열에서 1일 로그수익률을 산출한다."""
    # 1. 0 이하·비유한 가격 NaN 격리 후 1일 로그 차분 계산
    positive = _sanitize_positive_numeric(price_series)
    log_price = np.log(positive)
    return (log_price - log_price.shift(1)).replace([np.inf, -np.inf], np.nan)


def _compute_calendar_features(trade_dates: pd.DatetimeIndex) -> list[pd.DataFrame]:
    """전 도메인 통합 고유 거래일 축에 대해 4종의 공통 달력 피처를 산출한다."""
    # 1. 월 주기 삼각함수·월말(말일 3일 이내)·분기말 플래그 벡터화 산출
    months = trade_dates.month
    is_month_end_mask = (trade_dates.days_in_month - trade_dates.day) < 3
    calendar_values = (
        ("month_sin", np.sin(2.0 * np.pi * months / 12.0)),
        ("month_cos", np.cos(2.0 * np.pi * months / 12.0)),
        ("is_month_end", is_month_end_mask.astype(np.float64)),
        (
            "is_quarter_end",
            (months.isin([3, 6, 9, 12]) & is_month_end_mask).astype(np.float64),
        ),
    )

    # 2. 각 달력 피처를 고정 4컬럼 Long 프레임으로 변환
    return [
        pd.DataFrame(
            {
                "trade_date": trade_dates,
                "feature_id": feature_id,
                "category": "calendar",
                "value": np.asarray(values, dtype=np.float64),
            }
        )
        for feature_id, values in calendar_values
    ]


def _build_long_feature_frame(
    series: pd.Series,
    *,
    feature_id: str,
    category: str,
) -> pd.DataFrame | None:
    """단일 파생 시계열에서 비유한값·결측치를 제거해 4컬럼 Long DataFrame으로 변환한다."""
    # 1. 비유한값 NaN 치환 및 유효 관측치만 필터링
    if series.empty:
        return None
    valid = _sanitize_finite_numeric(series).dropna()
    if valid.empty:
        return None

    # 2. 표준 4컬럼 스키마로 조립 반환
    return pd.DataFrame(
        {
            "trade_date": valid.index,
            "feature_id": feature_id,
            "category": category,
            "value": valid.to_numpy(dtype=np.float64),
        }
    )


def _finalize_cross_domain_output(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """산출된 교차 도메인 피처 프레임들을 결합해 정제·PK 중복 제거·정렬한다."""
    # 1. 단일 결합 후 비유한값·결측치 정제 및 float64 보장
    combined = pd.concat(parts, ignore_index=True)
    combined["value"] = _sanitize_finite_numeric(combined["value"])
    combined = combined.dropna(subset=["value"])

    # 2. (feature_id, trade_date) PK 중복 제거(최신 유지) 및 표준 정렬 반환
    combined = combined.drop_duplicates(subset=["feature_id", "trade_date"], keep="last")
    return (
        combined.loc[:, list(CROSS_DOMAIN_OUTPUT_COLS)]
        .sort_values(["trade_date", "feature_id"], kind="mergesort")
        .reset_index(drop=True)
    )
