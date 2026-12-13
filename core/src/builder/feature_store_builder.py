"""전 도메인 Silver 원장에서 선행 편향 없이 Gold Feature Store 물리 테이블들을 조립한다."""

from __future__ import annotations

import datetime
from collections.abc import Mapping

import pandas as pd

from src.builder.silver_table_builder import (
    OHLCV_SILVER_DOMAINS,
    SILVER_DOMAINS,
    _normalize_boundary_timestamp,
    normalize_trade_date_series,
)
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

    모든 입력 도메인 프레임에서 ``trade_date <= eval_end``로 미래 거래일을 원천 차단(선행 편향 0 보장)한
    상태로 과거 룩백 이력 전체를 보존해 도메인별 보편 패널 피처와 교차 도메인 피처(``cross_domain``)를
    산출한다. 이후 각 출력 테이블을 평가 대상 구간 ``[eval_start, eval_end]``로 슬라이싱해 비어 있지 않은
    테이블만 반환하므로, 단일일(``eval_start == eval_end``) 휴장일에는 자연스럽게 빈 딕셔너리가 반환되어
    중복 적재가 자동 차단된다.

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

    # 2. 도메인 키 검증 및 미래 거래일(trade_date > eval_end) 원천 차단
    filtered_domains = _filter_domain_frames_up_to_date(domain_frames, eval_end_ts=eval_end_ts)
    if not filtered_domains:
        return {}

    # 3. 도메인별 패널 파생 피처 산출 후 평가 구간 [eval_start, eval_end] 슬라이싱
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
    """허용된 5대 Silver 도메인 키를 검증하고 각 프레임에서 미래 거래일(trade_date > eval_end)을 차단한다."""
    # 1. 미지원 도메인 키 즉시 차단 및 비어 있지 않은 프레임의 trade_date <= eval_end 필터링
    valid_domains = set(SILVER_DOMAINS)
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

        normalized_dates = normalize_trade_date_series(raw_df["trade_date"])
        causal_mask = normalized_dates.notna() & (normalized_dates <= eval_end_ts)
        if not causal_mask.any():
            continue

        causal_df = raw_df.loc[causal_mask].copy()
        causal_df["trade_date"] = normalized_dates.loc[causal_mask]
        filtered[domain] = causal_df.reset_index(drop=True)
    return filtered


def _slice_eval_window(
    df: pd.DataFrame,
    *,
    eval_start_ts: pd.Timestamp,
    eval_end_ts: pd.Timestamp,
) -> pd.DataFrame:
    """산출된 Feature Store 테이블에서 평가 대상 구간 [eval_start, eval_end] 행만 추출한다."""
    # 1. 빈 프레임 조기 반환 후 trade_date 구간 슬라이싱
    if df.empty:
        return df
    trade_dates = normalize_trade_date_series(df["trade_date"])
    window_mask = (
        trade_dates.notna() & (trade_dates >= eval_start_ts) & (trade_dates <= eval_end_ts)
    )
    return df.loc[window_mask].reset_index(drop=True)
