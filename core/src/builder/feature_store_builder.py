"""전 도메인 Silver 원장에서 선행 편향 없이 Gold Feature Store 물리 테이블들을 조립한다."""

from __future__ import annotations

import datetime
from collections.abc import Mapping

import pandas as pd

from src.builder.silver_table_builder import (
    OHLCV_SILVER_DOMAINS,
    SILVER_DOMAINS,
    _normalize_boundary_timestamp,
)
from src.common.dates import (
    krx_market_cutoff_kst,
    normalize_datetime_series,
    normalize_trade_date_series,
)
from src.common.log import LogManager
from src.config.schemas.pipeline.indicators import DomainIndicatorConfig
from src.exceptions import BuilderError
from src.feature.store import (
    compute_cross_domain_features,
    compute_macro_panel_features,
    compute_ohlcv_panel_features,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
FEATURE_STORE_TABLE_CROSS_DOMAIN: str = "cross_domain"  # 교차 도메인·선언적 지표·공통 달력 피처 테이블명


# ==============================================================================
# Public API Functions
# ==============================================================================
def build_feature_store_tables(
    domain_frames: Mapping[str, pd.DataFrame],
    *,
    eval_start: datetime.date,
    eval_end: datetime.date,
    indicators: Mapping[str, DomainIndicatorConfig] | None = None,
) -> dict[str, pd.DataFrame]:
    """전 도메인 Silver 원장으로부터 평가 구간 ``[eval_start, eval_end]``의 Gold Feature Store 테이블을 조립한다.

    5대 도메인(``macro``, ``market``, ``commodity``, ``crypto``, ``equity``) 전체와 모든 주기에 대해
    ``trade_date <= eval_end`` 및 KRX 정규장 마감 컷오프(``available_at <= krx_market_cutoff_kst(eval_end)``)로
    선행 편향(Look-ahead Bias)을 원천 차단하고, Silver 구조 품질 불량 행(``is_quality_valid == False``)을
    경고 로깅 후 전량 배제한다(``macro``는 ``available_at`` 미보유·결측 시 ``as_of_date``로 보완하며,
    가용 시각 컬럼이 모두 없는 레거시 입력은 ``trade_date <= eval_end``로 폴백). 과거 룩백 이력 전체를
    보존한 상태로 5대 도메인 패널 피처와 교차 도메인 피처(``cross_domain``)를 산출한 뒤, 전 6대 Gold
    테이블에 평가 거래일 ``[eval_start, eval_end]``와 신규 가용 구간
    ``(krx_market_cutoff_kst(eval_start - 1d), krx_market_cutoff_kst(eval_end)]`` 합집합 슬라이싱을
    단일 적용해 비어 있지 않은 테이블만 반환한다.

    Args:
        domain_frames (Mapping[str, pd.DataFrame]): 도메인명(``macro``, ``market``, ``commodity``,
            ``crypto``, ``equity``)별 Silver Long DataFrame 매핑.
        eval_start (datetime.date): 최종 출력에 포함할 평가 대상 시작일(포함).
        eval_end (datetime.date): 최종 출력에 포함할 평가 대상 종료일(포함) 겸 미래 차단 상한일.
        indicators (Mapping[str, DomainIndicatorConfig] | None, optional): 선언적 교차 도메인
            파생 지표 설정 매핑.

    Returns:
        dict[str, pd.DataFrame]: 비어 있지 않은 Gold Feature Store 물리 테이블 매핑
            (도메인 패널 테이블 키 및 ``"cross_domain"``).

    Raises:
        BuilderError: ``eval_start``·``eval_end``가 유효하지 않거나 ``eval_start > eval_end``인 경우,
            미지원 도메인 키가 유입된 경우, 비어 있지 않은 프레임에 ``trade_date``가 누락된 경우,
            또는 선언적 지표 연산 유형이 유효하지 않은 경우.
        FeatureError: 하위 패널 피처 엔진에서 필수 입력 컬럼 누락 등 피처 연산 오류가 발생한 경우.
    """
    # 1. 평가 구간 경계 검증(eval_start <= eval_end) 및 자정 기준 타임스탬프 정규화
    eval_start_ts = _normalize_boundary_timestamp(eval_start, field_name="eval_start")
    eval_end_ts = _normalize_boundary_timestamp(eval_end, field_name="eval_end")
    if eval_start_ts > eval_end_ts:
        raise BuilderError(
            message=(
                f"Feature Store 평가 시작일({eval_start_ts:%Y-%m-%d})이 "
                f"종료일({eval_end_ts:%Y-%m-%d})보다 늦습니다."
            ),
            details={"eval_start": str(eval_start), "eval_end": str(eval_end)},
            should_retry=False,
        )

    # 2. 도메인 키 검증, 전 도메인 KRX 16:00 KST 컷오프 인과 차단 및 Silver 품질 불량 행 진입 차단
    filtered_domains = _filter_domain_frames_up_to_date(domain_frames, eval_end_ts=eval_end_ts)
    if not filtered_domains:
        return {}

    # 3. 도메인별 패널 파생 피처 산출 후 평가 구간·가용 컷오프 단일 슬라이싱 적용
    output_tables: dict[str, pd.DataFrame] = {}
    for domain in SILVER_DOMAINS:
        domain_df = filtered_domains.get(domain)
        if domain_df is None:
            continue
        panel_df = (
            compute_ohlcv_panel_features(domain_df)
            if domain in OHLCV_SILVER_DOMAINS
            else compute_macro_panel_features(domain_df)
        )
        sliced_panel = _slice_eval_window(
            panel_df,
            eval_start_ts=eval_start_ts,
            eval_end_ts=eval_end_ts,
        )
        if not sliced_panel.empty:
            output_tables[domain] = sliced_panel

    # 4. 교차 도메인·선언적 지표·공통 달력 피처 산출 및 평가 구간 슬라이싱
    try:
        cross_df = compute_cross_domain_features(filtered_domains, indicators=indicators)
    except ValueError as exc:
        raise BuilderError(
            message=f"교차 도메인 피처 산출 중 설정·연산 오류가 발생했습니다: {exc}",
            original_exception=exc,
            should_retry=False,
        ) from exc

    sliced_cross = _slice_eval_window(
        cross_df,
        eval_start_ts=eval_start_ts,
        eval_end_ts=eval_end_ts,
    )
    if not sliced_cross.empty:
        output_tables[FEATURE_STORE_TABLE_CROSS_DOMAIN] = sliced_cross

    return output_tables


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _filter_domain_frames_up_to_date(
    domain_frames: Mapping[str, pd.DataFrame],
    *,
    eval_end_ts: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """허용된 5대 Silver 도메인 키를 검증하고 전 도메인 KRX 16:00 KST 컷오프 인과 차단 및 품질 게이트를 적용한다."""
    # 1. 미지원 도메인 키·필수 trade_date 검증 및 KRX 마감 컷오프(16:00 KST) 산출
    valid_domains = set(SILVER_DOMAINS)
    cutoff_ts = krx_market_cutoff_kst(eval_end_ts)
    filtered: dict[str, pd.DataFrame] = {}
    for domain, raw_df in domain_frames.items():
        if domain not in valid_domains:
            raise BuilderError(
                message=(
                    f"지원하지 않는 Silver 도메인 키입니다: {domain!r} "
                    f"(허용: {SILVER_DOMAINS})."
                ),
                details={"domain": domain},
                should_retry=False,
            )
        if raw_df is None or raw_df.empty:
            continue
        if "trade_date" not in raw_df.columns:
            raise BuilderError(
                message=f"도메인 '{domain}' 프레임에 필수 컬럼 'trade_date'가 누락되었습니다.",
                details={"domain": domain},
                should_retry=False,
            )

        # 2. 전 도메인·전 주기 인과성 차단: trade_date <= eval_end_ts AND available_at <= cutoff_ts
        normalized_dates = normalize_trade_date_series(raw_df["trade_date"])
        causal_mask = normalized_dates.notna() & (normalized_dates <= eval_end_ts)
        resolved_available_at = (
            _resolve_available_at_series(raw_df, domain) if causal_mask.any() else None
        )
        if resolved_available_at is not None:
            causal_mask = (
                causal_mask
                & resolved_available_at.notna()
                & (resolved_available_at <= cutoff_ts)
            )
        if not causal_mask.any():
            continue

        # 3. Silver is_quality_valid=False 진입 차단 게이트 및 차단 건수 경고 로깅
        if "is_quality_valid" in raw_df.columns:
            eligible_total = int(causal_mask.sum())
            quality_valid_mask = raw_df["is_quality_valid"].eq(True).to_numpy(
                dtype=bool, na_value=False
            )
            valid_mask = causal_mask & quality_valid_mask
            blocked_count = eligible_total - int(valid_mask.sum())
            if blocked_count > 0:
                logger = LogManager.get_logger(__name__)
                if not valid_mask.any():
                    logger.warning(
                        f"Silver 도메인 '{domain}'에서 품질 불량 행(is_quality_valid=False) "
                        f"{blocked_count}/{eligible_total}건을 전량 차단하여 유효 행이 남지 않아 빈 결과로 격리합니다."
                    )
                else:
                    logger.warning(
                        f"Silver 도메인 '{domain}'에서 품질 불량 행(is_quality_valid=False) "
                        f"{blocked_count}/{eligible_total}건을 차단했습니다."
                    )
            causal_mask = valid_mask
            if not causal_mask.any():
                continue

        causal_df = raw_df.loc[causal_mask].copy()
        causal_df["trade_date"] = normalized_dates.loc[causal_mask]
        if resolved_available_at is not None:
            causal_df["available_at"] = resolved_available_at.loc[causal_mask]
        filtered[domain] = causal_df.reset_index(drop=True)
    return filtered


def _resolve_available_at_series(raw_df: pd.DataFrame, domain: str) -> pd.Series | None:
    """도메인 원장의 일중 시각 보존 가용 시각(macro는 결측·부재 시 as_of_date 보완)을 산출한다."""
    # 1. available_at 우선 정규화, macro는 결측 셀 또는 미보유 시 as_of_date로 보완
    has_avail = "available_at" in raw_df.columns
    has_macro_as_of = domain == "macro" and "as_of_date" in raw_df.columns
    if not has_avail and not has_macro_as_of:
        return None
    if has_avail:
        avail_ts = normalize_datetime_series(raw_df["available_at"])
        if has_macro_as_of and avail_ts.isna().any():
            avail_ts = avail_ts.fillna(normalize_datetime_series(raw_df["as_of_date"]))
        return avail_ts
    return normalize_datetime_series(raw_df["as_of_date"])


def _slice_eval_window(
    df: pd.DataFrame,
    *,
    eval_start_ts: pd.Timestamp,
    eval_end_ts: pd.Timestamp,
) -> pd.DataFrame:
    """산출된 Gold 테이블에서 평가 구간 및 KRX 가용 컷오프 (prev_cutoff, end_cutoff] 행을 추출한다."""
    # 1. 빈 프레임 조기 반환 후 기본 trade_date 평가 구간 마스크 생성
    if df.empty:
        return df
    trade_dates = normalize_trade_date_series(df["trade_date"])
    window_mask = (
        trade_dates.notna() & (trade_dates >= eval_start_ts) & (trade_dates <= eval_end_ts)
    )

    # 2. available_at 보유 시 전일 16:00 KST 초과~종료일 16:00 KST 이하 신규 가용 행 합집합 보존
    if "available_at" in df.columns:
        prev_cutoff = krx_market_cutoff_kst(eval_start_ts - pd.Timedelta(days=1))
        end_cutoff = krx_market_cutoff_kst(eval_end_ts)
        avail_ts = normalize_datetime_series(df["available_at"])
        avail_window = avail_ts.notna() & (avail_ts > prev_cutoff) & (avail_ts <= end_cutoff)
        window_mask = window_mask | avail_window

    return df.loc[window_mask].reset_index(drop=True)
