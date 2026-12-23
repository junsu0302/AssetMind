"""Gold Data Mart 태스크 종속 피처(벤치마크 상대 강도) 및 미래 예측 타겟 산출 순수 함수 엔진.

KRX 거래일 축으로 As-Of 정렬이 완료된 Wide Feature 패널에서 기준 벤치마크 대비 상대 강도
파생 피처(자산당 5종)를 결정론적 스키마로 일괄 조립하고, 앵커 지수 원장으로부터 국면 적응형
표준화 예측 타겟과 확정 여부(``is_confirmed``) 메타 컬럼을 산출한다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.common.dates import KRX_CLOSE_HOUR_KST, normalize_trade_date_series
from src.exceptions import TargetGenerationError
from src.feature.store.panel_features import (
    _safe_divide,
    _sanitize_finite_numeric,
    _sanitize_positive_numeric,
    _validate_required_columns,
)
from src.preprocessor.tasks._common import HIDDEN_ZERO_EPSILON

# ==============================================================================
# Constants & Configuration
# ==============================================================================
BENCHMARK_RELATIVE_METRICS: tuple[str, ...] = (  # 자산별 벤치마크 대비 상대 강도 파생 피처 5종 고정 순서
    "excess_return_5d",
    "excess_return_20d",
    "excess_return_60d",
    "vol_scaled_excess_return_20d",
    "excess_ma_disparity_5d_20d",
)
DEFAULT_FORECAST_HORIZON_DAYS: int = 20  # 미래 누적 로그 수익률 타겟 기본 예측 시평(거래일)


# ==============================================================================
# Public API Functions
# ==============================================================================
def build_target_output_cols(
    forecast_horizon_days: int = DEFAULT_FORECAST_HORIZON_DAYS,
) -> tuple[str, ...]:
    """예측 시평(``forecast_horizon_days``)에 대응하는 표준 7컬럼 타겟 출력 스키마를 반환한다.

    Args:
        forecast_horizon_days (int, optional): 미래 예측 시평(1 이상의 거래일 정수).
            기본값은 ``DEFAULT_FORECAST_HORIZON_DAYS``(20).

    Returns:
        tuple[str, ...]: 고정 순서의 7개 타겟 출력 컬럼명 튜플
            (``trade_date``, ``entity_id``, ``raw_return_{H}d``, ``target_return_{H}d``,
            ``target_end_date``, ``target_available_at``, ``is_confirmed``).

    Raises:
        ValueError: ``forecast_horizon_days``가 ``bool``이거나 1 미만의 비정수인 경우.
    """
    # 1. 예측 시평 양의 정수 불변식 검증 후 표준 7컬럼 튜플 조립 반환
    horizon = _validate_min_int(forecast_horizon_days, field_name="forecast_horizon_days")
    return (
        "trade_date",
        "entity_id",
        f"raw_return_{horizon}d",
        f"target_return_{horizon}d",
        "target_end_date",
        "target_available_at",
        "is_confirmed",
    )


def compute_benchmark_relative_features(
    wide_panel_df: pd.DataFrame,
    *,
    target_job_ids: Sequence[str],
    benchmark_job_id: str = "kis_kospi_daily",
    prefix: str = "rel_kospi",
) -> pd.DataFrame:
    """KRX As-Of 정렬 완료 Wide 패널에서 자산별 벤치마크 대비 상대 강도 피처(자산당 5종)를 산출한다.

    입력 ``wide_panel_df``를 수정하지 않으며, ``target_job_ids``에서 ``benchmark_job_id`` 자신과
    중복 항목을 제거하되 선언 순서를 유지한다. 정적 스키마 안정성을 위해 일부 자산이나
    벤치마크 컬럼이 입력에 부재하더라도 대상 자산당 5개 컬럼을 모두 ``float64``(결측 ``NaN``)로
    결정론적 순서대로 생성하고 단일 딕셔너리 조립으로 DataFrame 파편화 경고를 원천 차단한다.

    Args:
        wide_panel_df (pd.DataFrame): KRX 거래일 축으로 As-Of 정렬된 Wide Feature DataFrame
            (``{job_id}__{feature_col}`` 형식 컬럼 포함).
        target_job_ids (Sequence[str]): 벤치마크 상대 강도를 산출할 대상 자산 ``job_id`` 목록.
        benchmark_job_id (str, optional): 기준 벤치마크 ``job_id``. 기본값 ``"kis_kospi_daily"``.
        prefix (str, optional): 출력 컬럼 접두사. 기본값 ``"rel_kospi"``.

    Returns:
        pd.DataFrame: ``wide_panel_df.index``를 보존하고 모든 컬럼이 비유한값 정제 완료된
            ``float64``인 벤치마크 상대 강도 피처 DataFrame. 유효 대상 자산이 없으면
            0컬럼 빈 DataFrame(원본 인덱스 유지)을 반환한다.

    Raises:
        ValueError: ``benchmark_job_id`` 또는 ``prefix``가 공백 문자열이거나,
            ``target_job_ids``에 시퀀스 대신 단일 문자열이 전달된 경우.
    """
    # 1. 벤치마크·접두사 비공백 검증 및 자기 자신·중복이 제거된 대상 job_id 순서 확정
    clean_benchmark = benchmark_job_id.strip() if isinstance(benchmark_job_id, str) else ""
    clean_prefix = prefix.strip() if isinstance(prefix, str) else ""
    if not clean_benchmark:
        raise ValueError("benchmark_job_id는 비어 있지 않은 문자열이어야 합니다.")
    if not clean_prefix:
        raise ValueError("prefix는 비어 있지 않은 문자열이어야 합니다.")

    filtered_targets = _resolve_target_job_ids(target_job_ids, clean_benchmark)
    if not filtered_targets:
        return pd.DataFrame(index=wide_panel_df.index)

    # 2. 자산별 5종 상대 강도 시리즈를 결정론적 순서의 딕셔너리로 일괄 조립해 파편화 없이 반환
    output_cols = _compute_relative_metric_columns(
        wide_panel_df,
        target_job_ids=filtered_targets,
        benchmark_job_id=clean_benchmark,
        prefix=clean_prefix,
    )
    return pd.DataFrame(output_cols, index=wide_panel_df.index)


def compute_horizon_targets(
    anchor_df: pd.DataFrame,
    *,
    entity_id: str = "KOSPI",
    forecast_horizon_days: int = DEFAULT_FORECAST_HORIZON_DAYS,
    regime_window_days: int = 60,
    clamp_sigma: float = 3.0,
    price_col: str = "close",
) -> pd.DataFrame:
    """앵커 지수 원장으로부터 미래 T+H 누적 로그 수익률 및 국면 적응형 표준화 타겟을 산출한다.

    입력 ``anchor_df``를 수정하지 않으며, 거래일 정규화·중복 제거·오름차순 정렬 후 양수 가격
    정제(``<= 0``·``±inf`` → ``NaN``, ``ffill=False``)를 적용한다. 과거 ``regime_window_days``
    일별 수익률의 롤링 평균·표준편차로 국면 적응형 Z-Score 표준화 및 ``±clamp_sigma`` 클리핑을
    수행하며, 미래 가격·표준화 타겟·종료일이 모두 확정된 행(``is_confirmed=True``)만 선별 반환한다.

    Args:
        anchor_df (pd.DataFrame): 앵커 자산 시계열 DataFrame(필수 컬럼: ``trade_date``, ``price_col``).
        entity_id (str, optional): 출력 ``entity_id`` 컬럼에 기록할 엔티티 식별자. 기본값 ``"KOSPI"``.
        forecast_horizon_days (int, optional): 미래 예측 시평(1 이상의 거래일 정수).
            기본값 ``DEFAULT_FORECAST_HORIZON_DAYS``(20).
        regime_window_days (int, optional): 과거 드리프트·변동성 추정 롤링 윈도우(2 이상의 정수).
            기본값 60.
        clamp_sigma (float, optional): 표준화 타겟 극단치 클리핑 상하한 시그마(양의 유한 실수).
            기본값 3.0.
        price_col (str, optional): 기준 가격 컬럼명. 기본값 ``"close"``.

    Returns:
        pd.DataFrame: ``build_target_output_cols(forecast_horizon_days)`` 스키마의 확정 타겟
            DataFrame(``["trade_date", "entity_id"]`` 오름차순 정렬 + ``RangeIndex``).
            입력이 비어 있거나 확정 행이 0건이면 표준 7컬럼 빈 DataFrame을 반환한다.

    Raises:
        TargetGenerationError: 하이퍼파라미터 불변식 위반, 유효 양수 가격 전무, 또는 타겟
            연산 중 예기치 않은 오류가 발생한 경우.
        RequiredColumnNotFoundError: ``trade_date`` 또는 ``price_col`` 컬럼이 누락된 경우.
    """
    # 1. 하이퍼파라미터 불변식 선행 검증(실패 시 TargetGenerationError 즉시 발생)
    clean_entity, clean_price_col, horizon, regime_window, sigma = _validate_horizon_target_params(
        entity_id=entity_id,
        price_col=price_col,
        forecast_horizon_days=forecast_horizon_days,
        regime_window_days=regime_window_days,
        clamp_sigma=clamp_sigma,
    )

    # 2. 완전 빈 입력 조기 반환 및 필수 컬럼(trade_date, price_col) 존재 여부 검증
    if anchor_df.empty and len(anchor_df.columns) == 0:
        return _empty_target_frame(horizon)
    _validate_required_columns(
        anchor_df,
        ("trade_date", clean_price_col),
        task_name="compute_horizon_targets",
    )
    if anchor_df.empty:
        return _empty_target_frame(horizon)

    try:
        # 3. 거래일 정규화·중복 제거·오름차순 정렬 및 양수 가격 정제(ffill=False)
        prepared = _prepare_anchor_frame(anchor_df, clean_price_col)
        if prepared.empty:
            return _empty_target_frame(horizon)

        price = _sanitize_positive_numeric(prepared[clean_price_col])
        if price.isna().all():
            raise TargetGenerationError(
                message=(
                    f"[compute_horizon_targets] 기준 가격 컬럼({clean_price_col})에 "
                    "유효 양수 가격이 존재하지 않아 타겟을 생성할 수 없습니다."
                ),
                target_horizon=horizon,
            )

        # 4. 로그 가격 1회 산출 후 미래 T+H 원시 로그 수익률·종료일·가용 시각(KRX 16:00 KST) 및 표준화 타겟 산출
        trade_dates = prepared["trade_date"]
        log_price = np.log(price)
        raw_return = (log_price.shift(-horizon) - log_price).replace([np.inf, -np.inf], np.nan)
        target_end_date = trade_dates.shift(-horizon).dt.as_unit("ns")
        target_available_at = (
            target_end_date + pd.Timedelta(hours=KRX_CLOSE_HOUR_KST)
        ).dt.as_unit("ns")
        target_return = _compute_regime_standardized_target(
            log_price,
            raw_return,
            horizon=horizon,
            regime_window=regime_window,
            clamp_sigma=sigma,
        )

        # 5. 확정 행만 필터링해 표준 7컬럼 스키마로 정렬·조립 반환
        confirmed_mask = raw_return.notna() & target_return.notna() & target_end_date.notna()
        if not confirmed_mask.any():
            return _empty_target_frame(horizon)

        confirmed_count = int(confirmed_mask.sum())
        output_cols = build_target_output_cols(horizon)
        result = pd.DataFrame(
            {
                output_cols[0]: trade_dates.loc[confirmed_mask].to_numpy(),
                output_cols[1]: pd.Series([clean_entity] * confirmed_count, dtype="object"),
                output_cols[2]: raw_return.loc[confirmed_mask].to_numpy(dtype=np.float64),
                output_cols[3]: target_return.loc[confirmed_mask].to_numpy(dtype=np.float64),
                output_cols[4]: target_end_date.loc[confirmed_mask].to_numpy(),
                output_cols[5]: target_available_at.loc[confirmed_mask].to_numpy(),
                output_cols[6]: np.ones(confirmed_count, dtype=bool),
            }
        )
        return (
            result.loc[:, list(output_cols)]
            .sort_values(["trade_date", "entity_id"], kind="mergesort")
            .reset_index(drop=True)
        )
    except TargetGenerationError:
        raise
    except Exception as exc:
        raise TargetGenerationError(
            message=f"[compute_horizon_targets] 타겟 피처 산출 연산 중 예기치 않은 오류가 발생했습니다: {exc}",
            target_horizon=horizon,
            original_exception=exc,
        ) from exc


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_min_int(value: Any, *, field_name: str, min_value: int = 1) -> int:
    """값이 bool이 아닌 min_value 이상의 정수임을 검증하고 파이썬 int로 변환한다."""
    # 1. bool 차단 및 정수 타입·최솟값 하한(>= min_value) 확인
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < min_value
    ):
        raise ValueError(f"{field_name}는 {min_value} 이상의 정수여야 합니다 (입력값: {value!r}).")
    return int(value)


def _resolve_target_job_ids(
    target_job_ids: Sequence[str],
    benchmark_job_id: str,
) -> tuple[str, ...]:
    """대상 job_id 시퀀스에서 벤치마크 자신과 중복·공백 항목을 제거해 입력 순서대로 반환한다."""
    # 1. 단일 문자열 오입력 차단 후 공백 제거·벤치마크 제외·선언 순서 중복 제거
    if isinstance(target_job_ids, str):
        raise ValueError("target_job_ids는 단일 문자열이 아닌 문자열 시퀀스여야 합니다.")

    cleaned: list[str] = []
    for raw_job_id in target_job_ids:
        job_id = raw_job_id.strip() if isinstance(raw_job_id, str) else ""
        if not job_id or job_id == benchmark_job_id:
            continue
        cleaned.append(job_id)
    return tuple(dict.fromkeys(cleaned))


def _extract_wide_series(
    wide_panel_df: pd.DataFrame,
    col_name: str,
    fallback: pd.Series,
    *,
    positive_only: bool = False,
) -> pd.Series:
    """Wide 패널에서 지정 컬럼을 비파괴 추출해 유한 또는 엄격 양수 float64 시리즈로 정제한다."""
    # 1. 컬럼 부재 시 공용 NaN 폴백 반환, 존재 시 수치 정제 적용
    if col_name not in wide_panel_df.columns:
        return fallback
    series = wide_panel_df[col_name]
    if positive_only:
        return _sanitize_positive_numeric(series)
    return _sanitize_finite_numeric(series)


def _compute_relative_metric_columns(
    wide_panel_df: pd.DataFrame,
    *,
    target_job_ids: tuple[str, ...],
    benchmark_job_id: str,
    prefix: str,
) -> dict[str, pd.Series]:
    """벤치마크 기준 시리즈를 1회 추출한 뒤 대상 자산별 5종 상대 강도 컬럼 매핑을 생성한다."""
    # 1. 공용 NaN 시리즈 및 벤치마크 5개 기준 컬럼 선행 추출(volatility는 엄격 양수 정제)
    nan_series = pd.Series(np.nan, index=wide_panel_df.index, dtype="float64")
    bench_lr5 = _extract_wide_series(wide_panel_df, f"{benchmark_job_id}__log_return_5d", nan_series)
    bench_lr20 = _extract_wide_series(
        wide_panel_df, f"{benchmark_job_id}__log_return_20d", nan_series
    )
    bench_lr60 = _extract_wide_series(
        wide_panel_df, f"{benchmark_job_id}__log_return_60d", nan_series
    )
    bench_vol20 = _extract_wide_series(
        wide_panel_df,
        f"{benchmark_job_id}__volatility_20d",
        nan_series,
        positive_only=True,
    )
    bench_disp = _extract_wide_series(
        wide_panel_df, f"{benchmark_job_id}__ma_disparity_5d_20d", nan_series
    )

    # 2. 대상 자산별 5종 지표를 BENCHMARK_RELATIVE_METRICS 고정 순서로 조립
    output_cols: dict[str, pd.Series] = {}
    for job_id in target_job_ids:
        asset_lr5 = _extract_wide_series(wide_panel_df, f"{job_id}__log_return_5d", nan_series)
        asset_lr20 = _extract_wide_series(wide_panel_df, f"{job_id}__log_return_20d", nan_series)
        asset_lr60 = _extract_wide_series(wide_panel_df, f"{job_id}__log_return_60d", nan_series)
        asset_disp = _extract_wide_series(
            wide_panel_df, f"{job_id}__ma_disparity_5d_20d", nan_series
        )

        excess_20d = _sanitize_finite_numeric(asset_lr20 - bench_lr20)
        metric_values: dict[str, pd.Series] = {
            "excess_return_5d": _sanitize_finite_numeric(asset_lr5 - bench_lr5),
            "excess_return_20d": excess_20d,
            "excess_return_60d": _sanitize_finite_numeric(asset_lr60 - bench_lr60),
            "vol_scaled_excess_return_20d": _safe_divide(excess_20d, bench_vol20),
            "excess_ma_disparity_5d_20d": _sanitize_finite_numeric(asset_disp - bench_disp),
        }
        for metric_name in BENCHMARK_RELATIVE_METRICS:
            output_cols[f"{prefix}__{job_id}__{metric_name}"] = metric_values[metric_name]
    return output_cols


def _validate_horizon_target_params(
    *,
    entity_id: Any,
    price_col: Any,
    forecast_horizon_days: Any,
    regime_window_days: Any,
    clamp_sigma: Any,
) -> tuple[str, str, int, int, float]:
    """미래 호라이즌 타겟 산출 하이퍼파라미터를 검증하고 정규화 튜플을 반환한다."""
    # 1. 예측 시평 정수 추출(예외 컨텍스트에 유효 정수 시평 전달)
    fallback_horizon = (
        int(forecast_horizon_days)
        if not isinstance(forecast_horizon_days, (bool, np.bool_))
        and isinstance(forecast_horizon_days, (int, np.integer))
        else DEFAULT_FORECAST_HORIZON_DAYS
    )
    try:
        horizon = _validate_min_int(
            forecast_horizon_days, field_name="forecast_horizon_days", min_value=1
        )
        regime_window = _validate_min_int(
            regime_window_days, field_name="regime_window_days", min_value=2
        )
    except ValueError as exc:
        raise TargetGenerationError(
            message=f"[compute_horizon_targets] {exc}",
            target_horizon=fallback_horizon,
            original_exception=exc,
        ) from exc

    # 2. entity_id·price_col 비공백 문자열 및 clamp_sigma 양의 유한 실수(bool 차단) 검증
    clean_entity = entity_id.strip() if isinstance(entity_id, str) else ""
    if not clean_entity:
        raise TargetGenerationError(
            message=f"[compute_horizon_targets] entity_id는 비어 있지 않은 문자열이어야 합니다 (입력값: {entity_id!r}).",
            target_horizon=horizon,
        )
    clean_price_col = price_col.strip() if isinstance(price_col, str) else ""
    if not clean_price_col:
        raise TargetGenerationError(
            message=f"[compute_horizon_targets] price_col은 비어 있지 않은 문자열이어야 합니다 (입력값: {price_col!r}).",
            target_horizon=horizon,
        )
    if (
        isinstance(clamp_sigma, (bool, np.bool_))
        or not isinstance(clamp_sigma, (int, float, np.integer, np.floating))
        or not math.isfinite(float(clamp_sigma))
        or float(clamp_sigma) <= 0.0
    ):
        raise TargetGenerationError(
            message=f"[compute_horizon_targets] clamp_sigma는 0보다 큰 유한 실수여야 합니다 (입력값: {clamp_sigma!r}).",
            target_horizon=horizon,
        )

    return clean_entity, clean_price_col, horizon, regime_window, float(clamp_sigma)


def _empty_target_frame(horizon: int) -> pd.DataFrame:
    """표준 7컬럼 스키마와 정확한 dtype을 갖춘 빈 타겟 DataFrame을 생성한다."""
    # 1. 호라이즌별 출력 컬럼 계약에 맞춰 dtype별 빈 시리즈 조립
    output_cols = build_target_output_cols(horizon)
    return pd.DataFrame(
        {
            output_cols[0]: pd.Series(dtype="datetime64[ns]"),
            output_cols[1]: pd.Series(dtype="object"),
            output_cols[2]: pd.Series(dtype="float64"),
            output_cols[3]: pd.Series(dtype="float64"),
            output_cols[4]: pd.Series(dtype="datetime64[ns]"),
            output_cols[5]: pd.Series(dtype="datetime64[ns]"),
            output_cols[6]: pd.Series(dtype="bool"),
        }
    )


def _prepare_anchor_frame(anchor_df: pd.DataFrame, price_col: str) -> pd.DataFrame:
    """앵커 원장에서 날짜·가격 컬럼만 선별 복사해 정규화·중복 제거·오름차순 정렬한다."""
    # 1. 필요 컬럼만 선별 복사해 원본 보호 및 거래일 KST naive ns 정규화
    work = anchor_df.loc[:, ["trade_date", price_col]].copy()
    work["trade_date"] = normalize_trade_date_series(work["trade_date"])
    work = work.dropna(subset=["trade_date"])
    if work.empty:
        return work

    # 2. 거래일 중복 제거(최신 유지) 및 오름차순 안정 정렬 + RangeIndex 보장
    work = work.drop_duplicates(subset=["trade_date"], keep="last")
    return work.sort_values("trade_date", kind="mergesort").reset_index(drop=True)


def _compute_regime_standardized_target(
    log_price: pd.Series,
    raw_return: pd.Series,
    *,
    horizon: int,
    regime_window: int,
    clamp_sigma: float,
) -> pd.Series:
    """사전 산출된 로그 가격의 과거 롤링 수익률 통계로 국면 적응형 Z-Score 타겟을 산출한다."""
    # 1. 로그 가격 차분 기반 과거 일별 수익률과 롤링 평균·표준편차 산출(나눗셈 언더플로·미래 누수 차단)
    daily_return = (log_price - log_price.shift(1)).replace([np.inf, -np.inf], np.nan)
    effective_min_periods = min(20, regime_window)
    rolling_daily_mean = daily_return.rolling(
        window=regime_window, min_periods=effective_min_periods
    ).mean()
    rolling_daily_std = daily_return.rolling(
        window=regime_window, min_periods=effective_min_periods
    ).std()

    # 2. 호라이즌 스케일 기대 드리프트·변동성 추정(극소 변동성 NaN 마스킹 후 직전 유효값 전방 채움)
    expected_drift = rolling_daily_mean * float(horizon)
    expected_vol = rolling_daily_std * np.sqrt(float(horizon))
    expected_vol = expected_vol.mask(expected_vol <= HIDDEN_ZERO_EPSILON).ffill()

    # 3. 표준화 타겟 산출, 비유한값 NaN 격리 및 ±clamp_sigma 클리핑
    standardized = ((raw_return - expected_drift) / expected_vol).replace(
        [np.inf, -np.inf], np.nan
    )
    return standardized.clip(lower=-clamp_sigma, upper=clamp_sigma).astype("float64")
