"""Silver 원천 변환 결과를 5대 도메인 표준 Long 원장과 사실 기반 구조 품질 플래그로 조립한다."""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.common.dates import (
    compute_available_at_kst,
    normalize_boundary_timestamp,
    normalize_trade_date_series,
    resolve_period_end_dates,
)
from src.common.dtos import ResolvedJobSpec
from src.exceptions import BuilderError
from src.preprocessor.tasks._common import HIDDEN_ZERO_EPSILON

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 5대 Silver 표준 도메인 계약 상수 (외부 빌더·파이프라인 공용 SSOT)
SILVER_DOMAINS: tuple[str, ...] = ("macro", "market", "commodity", "crypto", "equity")  # 5대 Silver 표준 도메인 분류
OHLCV_SILVER_DOMAINS: tuple[str, ...] = ("market", "commodity", "crypto", "equity")  # 공통 OHLCV 기반 시세 4대 도메인

# 시세 4도메인별 고유 스키마 확장 요소 선언 테이블
_OHLCV_DOMAIN_EXTRAS: dict[str, frozenset[str]] = {  # 도메인별 선택 컬럼(instrument_type, trading_value, futures_prev, price_change_sign) 명세
    "market": frozenset({"instrument_type", "trading_value", "futures_prev", "price_change_sign"}),
    "commodity": frozenset({"price_change_sign"}),
    "crypto": frozenset({"trading_value"}),
    "equity": frozenset({"trading_value"}),
}


# ==============================================================================
# Public API Functions
# ==============================================================================
def build_silver_domain_tables(
    job_frames: Mapping[str, pd.DataFrame],
    job_specs: Mapping[str, ResolvedJobSpec],
    *,
    schedule_group: str,
    as_of_date: datetime.date,
) -> dict[str, pd.DataFrame]:
    """작업별 변환 DataFrame을 5대 도메인별 표준 Silver Long 원장으로 라우팅·정제·조립한다.

    각 작업은 ``ResolvedJobSpec.asset_class``에 따라 ``macro``, ``market``, ``commodity``,
    ``crypto``, ``equity`` 도메인으로 라우팅되며, 미지원 ``asset_class``나 미정의 ``job_id``는
    침묵 누락을 방지하기 위해 즉시 ``BuilderError``를 발생시킨다. 5대 도메인 모두에 KST 물리
    확정 시각(``available_at``)을 부여하며, 거시(``macro``) 도메인은 비일간 기간 말일 보정과
    결정론적 가용일(``as_of_date = available_at.dt.normalize()``) 고정을 적용한다. 시세
    4도메인에는 양수 필수 가격의 비유한값·숨은 0(``|x| < 1e-8``) ``NaN`` 치환과 사실 기반
    구조 품질 플래깅을 적용하고, 도메인별로 ``(job_id, trade_date)`` PK 중복 제거 및
    ``["trade_date", "job_id"]`` 오름차순 정렬을 수행한다.

    Args:
        job_frames (Mapping[str, pd.DataFrame]): ``job_id``별 스키마 변환 완료 DataFrame 매핑.
        job_specs (Mapping[str, ResolvedJobSpec]): ``job_id``별 메타데이터(``asset_class``,
            ``canonical_key``, ``instrument_type``, ``frequency``, ``release_lag_days`` 등) 매핑.
        schedule_group (str): 소속 배치 스케줄 시장 그룹(예: ``"asia"``, ``"global"``, ``"crypto"``).
        as_of_date (datetime.date): 이번 수집·정제 배치 기준일(경계 유효성 검증용).

    Returns:
        dict[str, pd.DataFrame]: 비어 있지 않은 도메인명만 키로 포함한 표준 Silver Long DataFrame 매핑.

    Raises:
        BuilderError: ``schedule_group``·``as_of_date``가 유효하지 않거나, ``job_specs``에 미정의
            ``job_id`` 또는 미지원 ``asset_class``가 유입되었거나, 비어 있지 않은 프레임에
            ``trade_date`` 컬럼이 누락된 경우.
    """
    # 1. 공통 메타 인자(schedule_group, as_of_date) 경계 유효성 검증
    if not isinstance(schedule_group, str) or not schedule_group.strip():
        raise BuilderError(
            message=f"유효하지 않은 schedule_group입니다 (비공백 문자열 필요): {schedule_group!r}",
            should_retry=False,
        )
    clean_schedule_group = schedule_group.strip().lower()
    _normalize_boundary_timestamp(as_of_date, field_name="as_of_date")

    # 2. 작업별 도메인 라우팅 검증 및 도메인 스키마 정규화 프레임 누적
    domain_parts: dict[str, list[pd.DataFrame]] = {domain: [] for domain in SILVER_DOMAINS}
    for job_id, raw_df in job_frames.items():
        spec = job_specs.get(job_id)
        if spec is None:
            raise BuilderError(
                message=f"job_specs에 등록되지 않은 job_id가 유입되었습니다: {job_id!r}",
                details={"job_id": job_id},
                should_retry=False,
            )
        domain = (spec.asset_class or "").strip().lower()
        if domain not in domain_parts:
            raise BuilderError(
                message=(
                    f"지원하지 않는 asset_class('{spec.asset_class}')가 유입되었습니다 "
                    f"(job_id={job_id!r}, 허용: {SILVER_DOMAINS})."
                ),
                details={"job_id": job_id, "asset_class": spec.asset_class},
                should_retry=False,
            )
        if raw_df is None or raw_df.empty:
            continue
        if "trade_date" not in raw_df.columns:
            raise BuilderError(
                message=f"job_id='{job_id}' 프레임에 필수 컬럼 'trade_date'가 누락되었습니다.",
                details={"job_id": job_id, "domain": domain},
                should_retry=False,
            )

        if domain == "macro":
            normalized = _normalize_macro_frame(
                raw_df,
                spec,
                schedule_group=clean_schedule_group,
            )
        else:
            normalized = _normalize_ohlcv_frame(
                raw_df,
                spec,
                domain=domain,
                schedule_group=clean_schedule_group,
            )
        if not normalized.empty:
            domain_parts[domain].append(normalized)

    # 3. 도메인별 결합·PK 중복 제거·정렬 후 비어 있지 않은 도메인 테이블만 반환
    result_tables: dict[str, pd.DataFrame] = {}
    for domain in SILVER_DOMAINS:
        parts = domain_parts[domain]
        if parts:
            result_tables[domain] = _finalize_domain_table(parts)
    return result_tables


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _normalize_boundary_timestamp(boundary: Any, *, field_name: str) -> pd.Timestamp:
    """날짜·일시 경계값을 검증해 tz-naive 자정 기준 datetime64[ns] pd.Timestamp로 정규화한다."""
    # 1. 공용 날짜 경계 정규화 호출 후 ValueError를 BuilderError로 래핑
    try:
        return normalize_boundary_timestamp(boundary, field_name=field_name)
    except ValueError as exc:
        raise BuilderError(
            message=str(exc),
            details={"field_name": field_name},
            original_exception=exc,
            should_retry=False,
        ) from exc


def _select_valid_date_rows(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """유효 거래일 행만 선별해 전체 유효 시 0-copy 읽기 전용 참조와 정규화 거래일을 반환한다."""
    # 1. 거래일 정규화 후 전체 무효 조기 반환·전체 유효 0-copy 참조·부분 무효 슬라이싱 분기
    normalized_dates = normalize_trade_date_series(raw_df["trade_date"])
    valid_mask = normalized_dates.notna()
    if not valid_mask.any():
        return pd.DataFrame(), pd.Series(dtype="datetime64[ns]")
    if valid_mask.all():
        return raw_df, normalized_dates.reset_index(drop=True)
    return raw_df.loc[valid_mask], normalized_dates.loc[valid_mask].reset_index(drop=True)


def _normalize_macro_frame(
    raw_df: pd.DataFrame,
    spec: ResolvedJobSpec,
    *,
    schedule_group: str,
) -> pd.DataFrame:
    """단일 거시경제·금리 DataFrame을 표준 macro Silver Long 스키마로 정규화한다."""
    # 1. 거래일 정규화·유효 행 선별 및 비일간(M/Q/S/A) 기간 말일 강제 보정
    work, trade_dates = _select_valid_date_rows(raw_df)
    if trade_dates.empty:
        return pd.DataFrame()
    result_index = pd.RangeIndex(len(trade_dates))

    freq = (spec.frequency or "D").strip().upper() or "D"
    trade_dates = resolve_period_end_dates(trade_dates, freq).reset_index(drop=True)

    # 2. 물리 확정 시각(available_at) 및 결정론적 가용일(as_of_date) 산출
    available_at = compute_available_at_kst(
        trade_dates,
        schedule_group=schedule_group,
        domain="macro",
        frequency=freq,
        release_lag_days=getattr(spec, "release_lag_days", 0),
    ).reset_index(drop=True)
    as_of_dates = available_at.dt.normalize().dt.as_unit("ns")

    # 3. 거시 측정치 float32 정제 및 구조·물리 손상(±inf·오버플로우) 전용 품질 플래그 산출
    clean_value, is_non_finite = _sanitize_numeric_column(
        work,
        "value",
        dtype_name="float32",
        target_index=result_index,
    )

    # 4. 표준 macro 스키마(9컬럼) 조립 반환 (순수 NaN 결측은 is_quality_valid=True 유지)
    return pd.DataFrame(
        {
            "trade_date": trade_dates,
            "job_id": spec.job_id,
            "canonical_key": spec.canonical_key or spec.job_id,
            "schedule_group": schedule_group,
            "frequency": freq,
            "value": clean_value,
            "as_of_date": as_of_dates,
            "available_at": available_at,
            "is_quality_valid": ~is_non_finite,
        },
        index=result_index,
    )


def _normalize_ohlcv_frame(
    raw_df: pd.DataFrame,
    spec: ResolvedJobSpec,
    *,
    domain: str,
    schedule_group: str,
) -> pd.DataFrame:
    """단일 시세 DataFrame을 도메인별 고유 스키마(market/commodity/crypto/equity)로 정규화·정제한다."""
    # 1. 거래일 정규화 및 유효 행 선별 (전체 유효 시 원본 0-copy 읽기 전용 참조)
    work, trade_dates = _select_valid_date_rows(raw_df)
    if trade_dates.empty:
        return pd.DataFrame()
    result_index = pd.RangeIndex(len(trade_dates))

    # 2. 공통 메타 컬럼 및 market 전용 instrument_type 배치
    extras = _OHLCV_DOMAIN_EXTRAS[domain]
    result = pd.DataFrame(index=result_index)
    result["trade_date"] = trade_dates
    result["job_id"] = spec.job_id
    result["canonical_key"] = spec.canonical_key or spec.job_id
    if "instrument_type" in extras:
        instrument_val = (
            spec.instrument_type.strip()
            if isinstance(spec.instrument_type, str) and spec.instrument_type.strip()
            else pd.NA
        )
        result["instrument_type"] = pd.Series(instrument_val, index=result_index, dtype="string")
    result["schedule_group"] = schedule_group

    # 3. 공통 양수 필수 가격(open, high, low, close, prev_close) 숨은 0·비유한값·음수 정제
    zero_fixed = pd.Series(False, index=result_index, dtype=bool)
    invalid_negative_price = pd.Series(False, index=result_index, dtype=bool)
    invalid_non_finite = pd.Series(False, index=result_index, dtype=bool)
    for col in ("open", "high", "low", "close", "prev_close"):
        clean_col, col_zero, col_neg, col_non_finite = _sanitize_positive_price_column(
            work, col, target_index=result_index
        )
        result[col] = clean_col
        zero_fixed = zero_fixed | col_zero
        invalid_negative_price = invalid_negative_price | col_neg
        invalid_non_finite = invalid_non_finite | col_non_finite

    # 4. 공통 변동·거래량 및 도메인별 선택 수치 컬럼(trading_value, futures_prev_*) 정제
    for col, dtype_name in (
        ("change_price", "float32"),
        ("change_rate", "float32"),
        ("volume", "float64"),
    ):
        clean_col, col_non_finite = _sanitize_numeric_column(
            work, col, dtype_name=dtype_name, target_index=result_index
        )
        result[col] = clean_col
        invalid_non_finite = invalid_non_finite | col_non_finite

    invalid_val = pd.Series(False, index=result_index, dtype=bool)
    if "trading_value" in extras:
        clean_tv, tv_non_finite = _sanitize_numeric_column(
            work, "trading_value", dtype_name="float64", target_index=result_index
        )
        result["trading_value"] = clean_tv
        invalid_non_finite = invalid_non_finite | tv_non_finite
        invalid_val = clean_tv.notna() & (clean_tv < 0.0)

    if "futures_prev" in extras:
        for col in ("futures_prev_open", "futures_prev_high", "futures_prev_low"):
            clean_col, col_zero, col_neg, col_non_finite = _sanitize_positive_price_column(
                work, col, target_index=result_index
            )
            result[col] = clean_col
            zero_fixed = zero_fixed | col_zero
            invalid_negative_price = invalid_negative_price | col_neg
            invalid_non_finite = invalid_non_finite | col_non_finite

    if "price_change_sign" in extras:
        result["price_change_sign"] = (
            work["price_change_sign"].astype("string").reset_index(drop=True)
            if "price_change_sign" in work.columns
            else pd.Series(pd.NA, index=result_index, dtype="string")
        )

    # 5. 물리 확정 시각(available_at) 부여 및 사실 기반 구조 품질 플래그 확정
    freq = (spec.frequency or "D").strip().upper() or "D"
    result["available_at"] = compute_available_at_kst(
        trade_dates,
        schedule_group=schedule_group,
        domain=domain,
        frequency=freq,
        release_lag_days=getattr(spec, "release_lag_days", 0),
    ).reset_index(drop=True)
    invalid_hl = result["high"].notna() & result["low"].notna() & (result["high"] < result["low"])
    invalid_vol = result["volume"].notna() & (result["volume"] < 0.0)
    result["is_zero_price_fixed"] = zero_fixed
    result["is_quality_valid"] = ~(
        invalid_hl | invalid_negative_price | invalid_vol | invalid_val | invalid_non_finite
    )
    return result


def _sanitize_positive_price_column(
    work: pd.DataFrame,
    col: str,
    *,
    target_index: pd.RangeIndex,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """양수 필수 가격 컬럼의 비유한값·숨은 0·float32 오버플로우를 NaN으로 정제하고 품질 마스크를 반환한다."""
    # 1. 미보유 컬럼은 float32 NaN 및 전체 False 마스크 조기 반환
    if col not in work.columns:
        false_mask = pd.Series(False, index=target_index, dtype=bool)
        return (
            pd.Series(np.nan, index=target_index, dtype="float32"),
            false_mask,
            false_mask,
            false_mask,
        )

    # 2. float64 정규화 → 비유한·숨은 0(|x| < 1e-8) 마스킹 → 음수 판정 → float32 무복사 isinf 판정
    raw_values = pd.to_numeric(work[col], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    is_inf_arr = np.isinf(raw_values)
    if is_inf_arr.any():
        raw_values = np.where(is_inf_arr, np.nan, raw_values)

    is_hidden_zero_arr = np.abs(raw_values) < HIDDEN_ZERO_EPSILON
    if is_hidden_zero_arr.any():
        raw_values = np.where(is_hidden_zero_arr, np.nan, raw_values)

    is_negative_arr = raw_values < 0.0

    with np.errstate(over="ignore"):
        cast_arr = raw_values.astype(np.float32)
    cast_inf_arr = np.isinf(cast_arr)
    if cast_inf_arr.any():
        cast_arr[cast_inf_arr] = np.nan

    return (
        pd.Series(cast_arr, index=target_index, dtype="float32"),
        pd.Series(is_hidden_zero_arr, index=target_index, dtype=bool),
        pd.Series(is_negative_arr, index=target_index, dtype=bool),
        pd.Series(is_inf_arr | cast_inf_arr, index=target_index, dtype=bool),
    )


def _sanitize_numeric_column(
    work: pd.DataFrame,
    col: str,
    *,
    dtype_name: str,
    target_index: pd.RangeIndex,
) -> tuple[pd.Series, pd.Series]:
    """비-가격 수치 컬럼을 목표 dtype으로 캐스팅하고 비유한값·오버플로우를 NaN 정제한다."""
    # 1. 미보유 컬럼은 목표 dtype NaN 및 전체 False 마스크 조기 반환
    if col not in work.columns:
        return (
            pd.Series(np.nan, index=target_index, dtype=dtype_name),
            pd.Series(False, index=target_index, dtype=bool),
        )

    # 2. float64 정규화 → 목표 dtype 캐스팅 → 무복사 isinf 단일 패스 판정 및 원본 무변경 NaN 치환
    raw_values = pd.to_numeric(work[col], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    with np.errstate(over="ignore"):
        cast_arr = raw_values.astype(dtype_name, copy=False)
    is_non_finite_arr = np.isinf(cast_arr)
    if is_non_finite_arr.any():
        cast_arr = cast_arr.copy()
        cast_arr[is_non_finite_arr] = np.nan
    return (
        pd.Series(cast_arr, index=target_index, dtype=dtype_name),
        pd.Series(is_non_finite_arr, index=target_index, dtype=bool),
    )


def _finalize_domain_table(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """단일 도메인으로 라우팅된 정규화 프레임들을 결합해 PK 중복 제거 및 안정 정렬한다."""
    # 1. 결합 후 (job_id, trade_date) PK 최신 유지 중복 제거 및 (trade_date, job_id) 오름차순 정렬
    combined = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    combined = combined.drop_duplicates(subset=["job_id", "trade_date"], keep="last")
    return combined.sort_values(["trade_date", "job_id"], kind="mergesort").reset_index(drop=True)
