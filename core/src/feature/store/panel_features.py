"""타겟·호라이즌·벤치마크 독립적 Gold Feature Store 패널 파생 피처 수리 연산 엔진.

Silver 시세(market·commodity·crypto·equity) 및 거시(macro) Long 원장을 입력받아
자산(``job_id``)별 완전 격리 패널 벡터화 연산으로 보편 파생 피처를 산출한다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from src.common.dates import normalize_datetime_series, normalize_trade_date_series
from src.exceptions import RequiredColumnNotFoundError
from src.preprocessor.tasks._common import HIDDEN_ZERO_EPSILON

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 공통 키·시세(OHLCV) 패널 스키마 및 컬럼 역할 계약 상수 (외부 Gold 빌더·카탈로그 재사용)
PANEL_KEY_COLS: tuple[str, ...] = (  # 패널 피처 공통 식별 키·인과 가용 시각 4컬럼
    "trade_date",
    "job_id",
    "canonical_key",
    "available_at",
)
OHLCV_DISPLAY_LEVEL_COLS: tuple[str, ...] = (  # 시세 패널 원시 수준·차트 표시용 레벨 13컬럼
    "open",
    "high",
    "low",
    "close",
    "volume",
    "trading_value",
    "ma_5d",
    "ma_20d",
    "ma_60d",
    "ma_120d",
    "ma_200d",
    "bb_upper_20d",
    "bb_lower_20d",
)
OHLCV_MODEL_FEATURE_COLS: tuple[str, ...] = (  # 시세 패널 모델 입력용 무차원·정규화 파생 피처 49컬럼
    # 수익률·모멘텀 (7)
    "log_return_1d",
    "log_return_5d",
    "log_return_20d",
    "log_return_60d",
    "log_return_120d",
    "log_return_200d",
    "risk_adjusted_return_20d",
    # 이격도·추세 (7)
    "ma_disparity_5d_20d",
    "ma_disparity_20d_60d",
    "ma_disparity_60d_120d",
    "ma_disparity_60d_200d",
    "close_ma_disparity_200d",
    "macd_hist_norm_12_26_9",
    "adx_14d",
    # 오실레이터 (5)
    "rsi_7d",
    "rsi_14d",
    "stoch_k_14d",
    "stoch_d_14d",
    "price_position_20d",
    # 볼린저 파생 (4)
    "bb_percent_b_20d",
    "bb_bandwidth_20d",
    "bb_upper_gap_20d",
    "bb_lower_gap_20d",
    # 변동성·진폭·분포·낙폭 (14)
    "volatility_20d",
    "volatility_60d",
    "volatility_120d",
    "volatility_ratio_20d_60d",
    "atr_ratio_14d",
    "normalized_atr_20d",
    "return_skewness_20d",
    "return_skewness_60d",
    "return_kurtosis_20d",
    "return_kurtosis_60d",
    "drawdown_20d",
    "drawdown_60d",
    "drawdown_120d",
    "drawdown_200d",
    # 일중·갭 (3)
    "overnight_gap_return",
    "intraday_return",
    "intraday_range_ratio",
    # 거래량·자금흐름 (7)
    "volume_ratio_5d",
    "volume_ratio_20d",
    "volume_ratio_60d",
    "trading_value_ratio_5d",
    "trading_value_ratio_20d",
    "trading_value_ratio_60d",
    "mfi_14d",
    # 선물 호환 슬롯 (2)
    "futures_basis_ratio",
    "futures_intraday_range_ratio",
)
OHLCV_PANEL_FEATURE_COLS: tuple[str, ...] = (  # 시세 패널 전체 수치 피처 62컬럼 고정 순서
    OHLCV_DISPLAY_LEVEL_COLS + OHLCV_MODEL_FEATURE_COLS
)
OHLCV_PANEL_OUTPUT_COLS: tuple[str, ...] = (  # 시세 패널 고정 66컬럼 출력 스키마
    PANEL_KEY_COLS + OHLCV_PANEL_FEATURE_COLS
)
OHLCV_COLUMN_ROLES: Mapping[str, str] = {  # 시세 패널 66컬럼의 역할(key/display_level/model_feature) 매핑
    **{col: "key" for col in PANEL_KEY_COLS},
    **{col: "display_level" for col in OHLCV_DISPLAY_LEVEL_COLS},
    **{col: "model_feature" for col in OHLCV_MODEL_FEATURE_COLS},
}

# 거시(Macro) 패널 스키마 및 컬럼 역할 계약 상수 (외부 Gold 빌더·카탈로그 재사용)
MACRO_LEVEL_COLS: tuple[str, ...] = (  # 거시 패널 원시 수준 표시용 1컬럼
    "value",
)
MACRO_DAILY_ONLY_COLS: tuple[str, ...] = (  # 거시 패널 일간(D) 전용 파생 피처 4컬럼
    "value_change_5d",
    "value_change_20d",
    "value_change_60d",
    "value_zscore_60d",
)
MACRO_NON_DAILY_ONLY_COLS: tuple[str, ...] = (  # 거시 패널 비일간(W/M/Q/S/A 등) 전용 파생 피처 3컬럼
    "value_pct_change_1p",
    "value_yoy_change",
    "value_yoy_pct",
)
MACRO_MODEL_FEATURE_COLS: tuple[str, ...] = (  # 거시 패널 모델 입력용 파생 피처 8컬럼 고정 순서
    ("value_change_1d",) + MACRO_DAILY_ONLY_COLS + MACRO_NON_DAILY_ONLY_COLS
)
MACRO_PANEL_FEATURE_COLS: tuple[str, ...] = (  # 거시 패널 전체 수치 피처 9컬럼 고정 순서
    MACRO_LEVEL_COLS + MACRO_MODEL_FEATURE_COLS
)
MACRO_PANEL_OUTPUT_COLS: tuple[str, ...] = (  # 거시 패널 고정 13컬럼 출력 스키마
    PANEL_KEY_COLS + MACRO_PANEL_FEATURE_COLS
)
MACRO_COLUMN_ROLES: Mapping[str, str] = {  # 거시 패널 13컬럼의 역할(key/display_level/model_feature) 매핑
    **{col: "key" for col in PANEL_KEY_COLS},
    **{col: "display_level" for col in MACRO_LEVEL_COLS},
    **{col: "model_feature" for col in MACRO_MODEL_FEATURE_COLS},
}

# 다수 파생 지표 공용 시차·롤링 윈도우 설정
_FAST_WINDOW: int = 5  # 단기 수익률·이동평균·거래량 비율·거시 차분 공용 5거래일 윈도우
_OSC_WINDOW: int = 14  # RSI·Stochastic·ATR·ADX·MFI 공용 14거래일 오실레이터 윈도우
_SHORT_ROLLING_WINDOW: int = 20  # 단기 변동성·볼린저·모멘텀·낙폭·거래량 비율 공용 20거래일 윈도우
_LONG_ROLLING_WINDOW: int = 60  # 중장기 변동성·이동평균·낙폭·거시 Z-Score 공용 60거래일 윈도우
_EXTENDED_WINDOW: int = 120  # 반기 수익률·이동평균·변동성·낙폭 공용 120거래일 윈도우
_TREND_WINDOW: int = 200  # 장기 추세 수익률·이동평균·이격도·낙폭 공용 200거래일 윈도우
_DAILY_ROLLING_WINDOWS: tuple[int, ...] = (  # 거래량/거래대금 비율·거시 일간 차분 공용 (5, 20, 60) 윈도우
    _FAST_WINDOW,
    _SHORT_ROLLING_WINDOW,
    _LONG_ROLLING_WINDOW,
)


# ==============================================================================
# Public API Functions
# ==============================================================================
def compute_ohlcv_panel_features(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """Silver 시세 Long 원장에서 자산별 독립 보편 파생 피처(66컬럼)를 산출한다.

    ``market``, ``commodity``, ``crypto``, ``equity`` 도메인의 시세 원장에 공통 적용되며,
    특정 타겟·호라이즌·벤치마크에 종속되지 않는 표시 레벨(13컬럼)과 추세·오실레이터·볼린저·
    변동성·낙폭·일중 갭·거래량·자금흐름·선물 피처(49컬럼)를 ``job_id``별 완전 격리 패널
    벡터화 연산으로 계산한다. 벤치마크 차감과 극단값 임의 클리핑은 수행하지 않으며, 양수 필수
    컬럼의 ``<= 0``·비유한값 및 역전 시세(``high < low``)는 ``NaN``으로 안전하게 격리한다.
    FRED 공휴일(``"."``) 등 무효 종가(``NaN``/``<= 0``/``±inf``) 행은 출력에서 제거하지 않고
    그대로 유지하며, 종가 시계열 의존 파생 40개 피처만 유효 종가 슬라이스에서
    ``shift``/``rolling``/``ewm``을 계산해 원래 인덱스로 재매핑(무효 행 ``NaN``)하여 롤링 창
    리셋을 차단한다. 원시 OHLCV 표시 레벨 6종과 OHLCV 연계 파생 16종은 전체 정렬 패널 기준으로
    계산한다.

    Args:
        ohlcv_df (pd.DataFrame): Silver 시세 Long DataFrame.
            필수 컬럼은 ``trade_date``, ``job_id``, ``close``이며, 선택 컬럼으로
            ``canonical_key``, ``available_at``, ``open``, ``high``, ``low``, ``volume``,
            ``trading_value``, ``futures_prev_open``, ``futures_prev_high``,
            ``futures_prev_low``를 지원한다.

    Returns:
        pd.DataFrame: ``OHLCV_PANEL_OUTPUT_COLS``(키 4개 + 표시 레벨 13개 + 모델 피처 49개,
            총 66컬럼) 스키마를 따르며 ``["trade_date", "job_id"]`` 오름차순으로 정렬된
            DataFrame. 입력이 비어 있으면 표준 66컬럼의 빈 DataFrame을 반환한다.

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

    # 3. 파이썬 루프 없는 패널 일괄 벡터화 연산 후 표준 66컬럼 스키마 정제·정렬 반환
    raw_features = _compute_ohlcv_panel_vectorized(prepared)
    return _finalize_panel_output(
        raw_features, OHLCV_PANEL_OUTPUT_COLS, OHLCV_PANEL_FEATURE_COLS
    )


def compute_macro_panel_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    """Silver 거시(macro) Long 원장에서 지표별 보편 파생 피처(13컬럼)를 산출한다.

    금리·물가·스프레드 등 음수와 0이 정상 관측치인 거시 시계열 특성을 보존하기 위해
    ``<= 0`` 마스킹은 적용하지 않고 비유한값(``±inf``)만 ``NaN``으로 치환한다.
    정제된 원시 수준 ``value``를 포함해 출력하며, FRED 공휴일(``"."``) 등 순수 결측 행이
    60일 롤링 윈도우를 리셋하지 않도록 유효 관측 행(``value.notna()``)만 선별해
    ``job_id``별 완전 격리 패널 벡터화 연산을 수행한다. 일간(``D``/공백) 행은 일간 전용 4종을
    보존하고 비일간 전용 3종을 ``NaN`` 마스킹하며, 비일간(``W/M/Q/S/A`` 등) 행은 1기 차분
    (``value_change_1d``)과 1기 변화율(``value_pct_change_1p``), 주기별 전년동기(YoY) 변화량·
    변화율을 보존하고 일간 전용 4종을 ``NaN``으로 마스킹한다.

    Args:
        macro_df (pd.DataFrame): Silver 거시 Long DataFrame.
            필수 컬럼은 ``trade_date``, ``job_id``, ``value``이며, 선택 컬럼으로
            ``canonical_key``, ``available_at``, ``frequency``를 지원한다.

    Returns:
        pd.DataFrame: ``MACRO_PANEL_OUTPUT_COLS``(키 4개 + 원시 수준 1개 + 모델 피처 8개,
            총 13컬럼) 스키마를 따르며 ``["trade_date", "job_id"]`` 오름차순으로 정렬된
            DataFrame. 입력이 비어 있거나 유효 관측 행이 없으면 표준 13컬럼의 빈 DataFrame을
            반환한다.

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

    # 4. 파이썬 루프 없는 패널 일괄 벡터화 연산 후 표준 13컬럼 스키마 정제·정렬 반환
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


def _compute_wilder_ewm(
    series: pd.Series,
    job_ids: pd.Series,
    window: int,
) -> pd.Series:
    """그룹별 Wilder EMA(ignore_na=True)를 산출하고 입력 결측 행의 순방향 채움을 차단한다."""
    # 1. 유효 관측치 가중치 보존(ignore_na=True)으로 Wilder EMA 계산 후 입력 결측 행 NaN 마스킹
    ema = (
        series.groupby(job_ids, sort=False)
        .ewm(alpha=1.0 / float(window), adjust=False, min_periods=window, ignore_na=True)
        .mean()
        .droplevel(0)
    )
    return ema.where(series.notna(), np.nan)


def _compute_wilder_rsi(
    gain: pd.Series,
    loss: pd.Series,
    job_ids: pd.Series,
    window: int,
) -> pd.Series:
    """Wilder EMA 기반 RSI를 그룹 격리 계산하며 무변동(50.0)·무손실(100.0) 경계를 보정한다."""
    # 1. 그룹별 Wilder EMA(ignore_na=True, 결측 행 마스킹) 평균 상승·하락폭 산출
    avg_gain = _compute_wilder_ewm(gain, job_ids, window)
    avg_loss = _compute_wilder_ewm(loss, job_ids, window)

    # 2. 0 나눗셈 경고 없는 동치식(100 * avg_gain / (avg_gain + avg_loss)) 계산 및 경계 보정
    total = avg_gain + avg_loss
    safe_total = total.where(total > HIDDEN_ZERO_EPSILON, np.nan)
    rsi = 100.0 * avg_gain / safe_total
    valid_avg = avg_gain.notna() & avg_loss.notna()
    both_zero = valid_avg & (avg_gain <= HIDDEN_ZERO_EPSILON) & (avg_loss <= HIDDEN_ZERO_EPSILON)
    loss_zero = valid_avg & (avg_loss <= HIDDEN_ZERO_EPSILON) & (avg_gain > HIDDEN_ZERO_EPSILON)
    return rsi.where(~both_zero, 50.0).where(~loss_zero, 100.0)


def _compute_rolling_moments(
    log_return_1d: pd.Series,
    job_ids: pd.Series,
    lr1_count: pd.Series,
    window: int,
) -> tuple[pd.Series, pd.Series]:
    """유효 관측치 >= window 그룹만 선별해 All-NaN 경고 없이 롤링 왜도·첨도를 산출한다."""
    # 1. 기본 NaN 시리즈 준비 후 적격 그룹 슬라이스에서만 롤링 skew/kurt 계산
    skewness = pd.Series(np.nan, index=log_return_1d.index, dtype="float64")
    kurtosis = pd.Series(np.nan, index=log_return_1d.index, dtype="float64")
    eligible = lr1_count >= window
    if eligible.any():
        eligible_grp = log_return_1d.loc[eligible].groupby(job_ids.loc[eligible], sort=False)
        skewness.loc[eligible] = eligible_grp.rolling(window=window).skew().droplevel(0)
        kurtosis.loc[eligible] = eligible_grp.rolling(window=window).kurt().droplevel(0)
    return skewness, kurtosis


def _compute_atr_and_adx(
    safe_high: pd.Series,
    safe_low: pd.Series,
    close: pd.Series,
    prev_close: pd.Series,
    job_ids: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """역전 격리 고·저가와 종가로부터 Wilder 14일 ATR 비율 및 ADX를 그룹 격리 산출한다."""
    # 1. 3항 행별 최댓값(어느 한 항이라도 결측이면 NaN) True Range 및 Wilder ATR 비율 계산
    hl_range = safe_high - safe_low
    hc_range = (safe_high - prev_close).abs()
    lc_range = (safe_low - prev_close).abs()
    true_range = np.maximum(np.maximum(hl_range, hc_range), lc_range)
    atr_14 = _compute_wilder_ewm(true_range, job_ids, _OSC_WINDOW)
    atr_ratio_14d = _safe_divide(atr_14, close)

    # 2. 방향성 이동량(+DM/-DM)·방향성 지표(+DI/-DI)·DX 및 Wilder 14일 ADX 계산
    up_move = safe_high - safe_high.groupby(job_ids, sort=False).shift(1)
    down_move = safe_low.groupby(job_ids, sort=False).shift(1) - safe_low
    valid_move = up_move.notna() & down_move.notna() & true_range.notna()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0).where(
        valid_move, np.nan
    )
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0).where(
        valid_move, np.nan
    )
    plus_dm_14 = _compute_wilder_ewm(plus_dm, job_ids, _OSC_WINDOW)
    minus_dm_14 = _compute_wilder_ewm(minus_dm, job_ids, _OSC_WINDOW)
    plus_di = 100.0 * _safe_divide(plus_dm_14, atr_14)
    minus_di = 100.0 * _safe_divide(minus_dm_14, atr_14)
    dx = 100.0 * _safe_divide((plus_di - minus_di).abs(), plus_di + minus_di)
    adx_14d = _compute_wilder_ewm(dx, job_ids, _OSC_WINDOW)
    return atr_ratio_14d, adx_14d


def _compute_mfi(
    safe_high: pd.Series,
    safe_low: pd.Series,
    close: pd.Series,
    clean_volume: pd.Series,
    job_ids: pd.Series,
) -> pd.Series:
    """역전 격리 고·저가와 종가·거래량으로부터 14일 MFI(Money Flow Index)를 산출한다."""
    # 1. 대표가격(TP)·원시자금흐름(RMF) 및 전일 TP 대비 유입·유출 자금흐름 분리
    typical_price = (safe_high + safe_low + close) / 3.0
    raw_money_flow = typical_price * clean_volume
    tp_diff = typical_price - typical_price.groupby(job_ids, sort=False).shift(1)
    valid_mf = tp_diff.notna() & raw_money_flow.notna()
    pos_mf = raw_money_flow.where(tp_diff > 0.0, 0.0).where(valid_mf, np.nan)
    neg_mf = raw_money_flow.where(tp_diff < 0.0, 0.0).where(valid_mf, np.nan)

    # 2. 14일 누적 유입·유출합 기반 0 나눗셈 안전 MFI 계산(총흐름 0 -> 50.0)
    pos_sum = pos_mf.groupby(job_ids, sort=False).rolling(window=_OSC_WINDOW).sum().droplevel(0)
    neg_sum = neg_mf.groupby(job_ids, sort=False).rolling(window=_OSC_WINDOW).sum().droplevel(0)
    total_mf = pos_sum + neg_sum
    safe_total = total_mf.where(total_mf > HIDDEN_ZERO_EPSILON, np.nan)
    mfi = 100.0 * pos_sum / safe_total
    valid_sum = pos_sum.notna() & neg_sum.notna()
    zero_total = valid_sum & (total_mf <= HIDDEN_ZERO_EPSILON)
    return mfi.where(~zero_total, 50.0)


def _compute_rolling_ratio_features(
    series: pd.Series,
    job_ids: pd.Series,
    *,
    prefix: str,
) -> dict[str, pd.Series]:
    """거래량·거래대금 시리즈의 5/20/60거래일 롤링 평균 대비 비율 3종을 일괄 산출한다."""
    # 1. 그룹 객체 1회 구성 후 5/20/60일 롤링 평균 대비 안전 비율 계산
    grouped = series.groupby(job_ids, sort=False)
    return {
        f"{prefix}_{window}d": _safe_divide(
            series,
            grouped.rolling(window=window).mean().droplevel(0),
        )
        for window in _DAILY_ROLLING_WINDOWS
    }


def _compute_close_series_features(
    close: pd.Series,
    job_ids: pd.Series,
) -> dict[str, pd.Series]:
    """유효 종가(NaN 제외) 정렬 슬라이스에서 종가 시계열 의존 40개 피처를 벡터화 산출한다."""
    # 불변식: close·job_ids는 ["job_id", "trade_date"] 오름차순·고유 인덱스를 유지하며 결측치가 없음.
    # 1. 다기간 로그수익률(1/5/20/60/120/200일)·변동성(20/60/120일) 및 이동평균(5/20/60/120/200일) 계산
    log_close = np.log(close)
    log_close_grp = log_close.groupby(job_ids, sort=False)
    lookback_windows = (
        1,
        _FAST_WINDOW,
        _SHORT_ROLLING_WINDOW,
        _LONG_ROLLING_WINDOW,
        _EXTENDED_WINDOW,
        _TREND_WINDOW,
    )
    log_returns = {window: log_close - log_close_grp.shift(window) for window in lookback_windows}
    log_return_1d = log_returns[1]
    lr1_grp = log_return_1d.groupby(job_ids, sort=False)
    volatility_20d = lr1_grp.rolling(window=_SHORT_ROLLING_WINDOW).std().droplevel(0)
    volatility_60d = lr1_grp.rolling(window=_LONG_ROLLING_WINDOW).std().droplevel(0)
    volatility_120d = lr1_grp.rolling(window=_EXTENDED_WINDOW).std().droplevel(0)

    close_grp = close.groupby(job_ids, sort=False)
    ma_windows = (
        _FAST_WINDOW,
        _SHORT_ROLLING_WINDOW,
        _LONG_ROLLING_WINDOW,
        _EXTENDED_WINDOW,
        _TREND_WINDOW,
    )
    ma_map = {
        window: close_grp.rolling(window=window).mean().droplevel(0)
        for window in ma_windows
    }

    # 2. 볼린저 밴드 6종(표시 레벨 2종 + 파생 4종, 음수 하단밴드 보호 포함) 계산
    ma_20 = ma_map[_SHORT_ROLLING_WINDOW]
    std_20 = close_grp.rolling(window=_SHORT_ROLLING_WINDOW).std(ddof=1).droplevel(0)
    bb_upper_20d = ma_20 + 2.0 * std_20
    bb_lower_20d = ma_20 - 2.0 * std_20
    bb_width = bb_upper_20d - bb_lower_20d
    bb_percent_b_20d = _safe_divide(close - bb_lower_20d, bb_width)
    bb_bandwidth_20d = _safe_divide(bb_width, ma_20)
    bb_upper_gap_20d = _safe_divide(close, bb_upper_20d) - 1.0
    bb_lower_gap_20d = _safe_divide(close, bb_lower_20d.where(bb_lower_20d > 0.0, np.nan)) - 1.0

    # 3. 정규화 MACD(12, 26, 9) 히스토그램 및 Wilder RSI(7일·14일) 계산
    ema_12 = close_grp.ewm(span=12, adjust=False, min_periods=12).mean().droplevel(0)
    ema_26 = close_grp.ewm(span=26, adjust=False, min_periods=26).mean().droplevel(0)
    macd_line = ema_12 - ema_26
    macd_signal = (
        macd_line.groupby(job_ids, sort=False)
        .ewm(span=9, adjust=False, min_periods=9, ignore_na=True)
        .mean()
        .droplevel(0)
        .where(macd_line.notna(), np.nan)
    )
    macd_hist_norm_12_26_9 = _safe_divide(macd_line - macd_signal, close)

    close_delta = close - close_grp.shift(1)
    gain = close_delta.clip(lower=0.0)
    loss = (-close_delta).clip(lower=0.0)
    rsi_7d = _compute_wilder_rsi(gain, loss, job_ids, 7)
    rsi_14d = _compute_wilder_rsi(gain, loss, job_ids, _OSC_WINDOW)

    # 4. 적격 그룹 선별 고차 모멘트(20/60일 왜도·첨도), 다기간 낙폭(20/60/120/200일) 및 20일 레인지 계산
    lr1_count = lr1_grp.transform("count")
    return_skewness_20d, return_kurtosis_20d = _compute_rolling_moments(
        log_return_1d, job_ids, lr1_count, _SHORT_ROLLING_WINDOW
    )
    return_skewness_60d, return_kurtosis_60d = _compute_rolling_moments(
        log_return_1d, job_ids, lr1_count, _LONG_ROLLING_WINDOW
    )

    drawdown_windows = (
        _SHORT_ROLLING_WINDOW,
        _LONG_ROLLING_WINDOW,
        _EXTENDED_WINDOW,
        _TREND_WINDOW,
    )
    rolling_max_map = {
        window: close_grp.rolling(window=window).max().droplevel(0)
        for window in drawdown_windows
    }
    drawdowns = {
        window: (_safe_divide(close, rolling_max_map[window]) - 1.0).clip(upper=0.0)
        for window in drawdown_windows
    }
    rolling_min_20 = close_grp.rolling(window=_SHORT_ROLLING_WINDOW).min().droplevel(0)
    price_range_20 = rolling_max_map[_SHORT_ROLLING_WINDOW] - rolling_min_20
    rolling_range_mean_20 = (
        price_range_20.groupby(job_ids, sort=False)
        .rolling(window=_SHORT_ROLLING_WINDOW)
        .mean()
        .droplevel(0)
    )

    # 5. 종가 시계열 의존 40개 피처(표시 레벨 7종 + 모델 피처 33종) 매핑 반환
    return {
        "ma_5d": ma_map[_FAST_WINDOW],
        "ma_20d": ma_20,
        "ma_60d": ma_map[_LONG_ROLLING_WINDOW],
        "ma_120d": ma_map[_EXTENDED_WINDOW],
        "ma_200d": ma_map[_TREND_WINDOW],
        "bb_upper_20d": bb_upper_20d,
        "bb_lower_20d": bb_lower_20d,
        "log_return_1d": log_return_1d,
        "log_return_5d": log_returns[_FAST_WINDOW],
        "log_return_20d": log_returns[_SHORT_ROLLING_WINDOW],
        "log_return_60d": log_returns[_LONG_ROLLING_WINDOW],
        "log_return_120d": log_returns[_EXTENDED_WINDOW],
        "log_return_200d": log_returns[_TREND_WINDOW],
        "risk_adjusted_return_20d": _safe_divide(
            log_returns[_SHORT_ROLLING_WINDOW], volatility_20d
        ),
        "ma_disparity_5d_20d": _safe_divide(ma_map[_FAST_WINDOW], ma_20) - 1.0,
        "ma_disparity_20d_60d": _safe_divide(ma_20, ma_map[_LONG_ROLLING_WINDOW]) - 1.0,
        "ma_disparity_60d_120d": _safe_divide(
            ma_map[_LONG_ROLLING_WINDOW], ma_map[_EXTENDED_WINDOW]
        )
        - 1.0,
        "ma_disparity_60d_200d": _safe_divide(
            ma_map[_LONG_ROLLING_WINDOW], ma_map[_TREND_WINDOW]
        )
        - 1.0,
        "close_ma_disparity_200d": _safe_divide(close, ma_map[_TREND_WINDOW]) - 1.0,
        "macd_hist_norm_12_26_9": macd_hist_norm_12_26_9,
        "rsi_7d": rsi_7d,
        "rsi_14d": rsi_14d,
        "price_position_20d": _safe_divide(close - rolling_min_20, price_range_20),
        "bb_percent_b_20d": bb_percent_b_20d,
        "bb_bandwidth_20d": bb_bandwidth_20d,
        "bb_upper_gap_20d": bb_upper_gap_20d,
        "bb_lower_gap_20d": bb_lower_gap_20d,
        "volatility_20d": volatility_20d,
        "volatility_60d": volatility_60d,
        "volatility_120d": volatility_120d,
        "volatility_ratio_20d_60d": _safe_divide(volatility_20d, volatility_60d),
        "normalized_atr_20d": _safe_divide(rolling_range_mean_20, close),
        "return_skewness_20d": return_skewness_20d,
        "return_kurtosis_20d": return_kurtosis_20d,
        "return_skewness_60d": return_skewness_60d,
        "return_kurtosis_60d": return_kurtosis_60d,
        "drawdown_20d": drawdowns[_SHORT_ROLLING_WINDOW],
        "drawdown_60d": drawdowns[_LONG_ROLLING_WINDOW],
        "drawdown_120d": drawdowns[_EXTENDED_WINDOW],
        "drawdown_200d": drawdowns[_TREND_WINDOW],
    }


def _compute_ohlcv_panel_vectorized(prepared: pd.DataFrame) -> pd.DataFrame:
    """정렬된 OHLCV 패널 전체에서 62개 보편 파생 피처를 그룹별 일괄 벡터화 산출한다."""
    # 불변식: prepared는 ["job_id", "trade_date"] 오름차순 + RangeIndex로 정렬 완료되어
    # groupby(job_ids, sort=False) 기반 shift/rolling/ewm().droplevel(0) 인덱스가 prepared.index와 1:1 일치함.
    # 1. 공용 NaN 기본 슬롯 및 원시 OHLCV 표시 레벨 6종 양수 정제
    job_ids = prepared["job_id"]
    nan_series = pd.Series(np.nan, index=prepared.index, dtype="float64")
    feature_map: dict[str, pd.Series] = {col: nan_series for col in OHLCV_PANEL_FEATURE_COLS}

    close = _sanitize_positive_numeric(prepared["close"])
    clean_open = (
        _sanitize_positive_numeric(prepared["open"]) if "open" in prepared.columns else nan_series
    )
    clean_high = (
        _sanitize_positive_numeric(prepared["high"]) if "high" in prepared.columns else nan_series
    )
    clean_low = (
        _sanitize_positive_numeric(prepared["low"]) if "low" in prepared.columns else nan_series
    )
    clean_volume = (
        _sanitize_positive_numeric(prepared["volume"])
        if "volume" in prepared.columns
        else nan_series
    )
    clean_trading_value = (
        _sanitize_positive_numeric(prepared["trading_value"])
        if "trading_value" in prepared.columns
        else nan_series
    )
    feature_map.update(
        {
            "open": clean_open,
            "high": clean_high,
            "low": clean_low,
            "close": close,
            "volume": clean_volume,
            "trading_value": clean_trading_value,
        }
    )

    # 2. 종가 시계열 의존 피처(40종): 유효 종가 슬라이스에서만 shift/rolling/ewm 계산 후 원래 인덱스 재매핑
    valid_close_mask = close.notna()
    if valid_close_mask.all():
        feature_map.update(_compute_close_series_features(close, job_ids))
    elif valid_close_mask.any():
        valid_features = _compute_close_series_features(
            close.loc[valid_close_mask],
            job_ids.loc[valid_close_mask],
        )
        feature_map.update(
            {col: series.reindex(prepared.index) for col, series in valid_features.items()}
        )

    # 3. OHLCV 연계 피처: 역전 시세(high < low) NaN 격리 후 Stochastic·ATR/ADX·일중/갭·거래량·MFI·선물 계산
    has_open = "open" in prepared.columns
    has_hl = {"high", "low"}.issubset(prepared.columns)
    prev_close = close.groupby(job_ids, sort=False).shift(1) if (has_hl or has_open) else nan_series

    if has_hl:
        valid_hl = clean_high.notna() & clean_low.notna() & (clean_high >= clean_low)
        safe_high = clean_high.where(valid_hl, np.nan)
        safe_low = clean_low.where(valid_hl, np.nan)

        rolling_low_14 = (
            safe_low.groupby(job_ids, sort=False).rolling(window=_OSC_WINDOW).min().droplevel(0)
        )
        rolling_high_14 = (
            safe_high.groupby(job_ids, sort=False).rolling(window=_OSC_WINDOW).max().droplevel(0)
        )
        stoch_k_14d = 100.0 * _safe_divide(close - rolling_low_14, rolling_high_14 - rolling_low_14)
        stoch_d_14d = stoch_k_14d.groupby(job_ids, sort=False).rolling(window=3).mean().droplevel(0)
        atr_ratio_14d, adx_14d = _compute_atr_and_adx(
            safe_high, safe_low, close, prev_close, job_ids
        )
        feature_map.update(
            {
                "stoch_k_14d": stoch_k_14d,
                "stoch_d_14d": stoch_d_14d,
                "atr_ratio_14d": atr_ratio_14d,
                "adx_14d": adx_14d,
            }
        )
        if has_open:
            feature_map["intraday_range_ratio"] = _safe_divide(safe_high - safe_low, clean_open)
        if "volume" in prepared.columns:
            feature_map["mfi_14d"] = _compute_mfi(
                safe_high, safe_low, close, clean_volume, job_ids
            )

    if has_open:
        log_open = np.log(clean_open)
        feature_map["overnight_gap_return"] = log_open - np.log(prev_close)
        feature_map["intraday_return"] = np.log(close) - log_open

    if "volume" in prepared.columns:
        feature_map.update(
            _compute_rolling_ratio_features(clean_volume, job_ids, prefix="volume_ratio")
        )
    if "trading_value" in prepared.columns:
        feature_map.update(
            _compute_rolling_ratio_features(
                clean_trading_value, job_ids, prefix="trading_value_ratio"
            )
        )
    if "futures_prev_open" in prepared.columns:
        futures_open = _sanitize_positive_numeric(prepared["futures_prev_open"])
        feature_map["futures_basis_ratio"] = _safe_divide(futures_open, close) - 1.0
    if {"futures_prev_high", "futures_prev_low", "futures_prev_open"}.issubset(prepared.columns):
        feature_map["futures_intraday_range_ratio"] = _compute_intraday_range(
            prepared["futures_prev_high"],
            prepared["futures_prev_low"],
            prepared["futures_prev_open"],
        )

    # 4. 고정 66컬럼(키 4개 + 피처 62개) 단일 프레임 조립 반환
    return pd.DataFrame(
        {
            "trade_date": prepared["trade_date"],
            "job_id": job_ids,
            "canonical_key": prepared["canonical_key"],
            "available_at": prepared["available_at"],
            **feature_map,
        },
        index=prepared.index,
    )


def _compute_macro_panel_vectorized(prepared: pd.DataFrame, value: pd.Series) -> pd.DataFrame:
    """정렬된 유효 거시 패널 전체에서 원시 수준 및 8개 보편 파생 피처를 일괄 벡터화 산출한다."""
    # 불변식: prepared는 ["job_id", "trade_date"] 오름차순 + RangeIndex + 유효 관측치(value.notna())만
    # 포함하므로 groupby(job_ids, sort=False) 기반 shift/rolling().droplevel(0) 인덱스가 prepared.index와 1:1 일치함.
    # 1. 다기간 차분(1/5/20/60기) 및 60기 롤링 Z-Score 계산(표준편차 0 또는 극소 시 NaN 격리)
    job_ids = prepared["job_id"]
    value_grp = value.groupby(job_ids, sort=False)
    prev_1 = value_grp.shift(1)
    changes: dict[int, pd.Series] = {1: value - prev_1}
    for window in _DAILY_ROLLING_WINDOWS:
        changes[window] = value - value_grp.shift(window)

    rolling_mean_60 = value_grp.rolling(window=_LONG_ROLLING_WINDOW).mean().droplevel(0)
    rolling_std_60 = value_grp.rolling(window=_LONG_ROLLING_WINDOW).std().droplevel(0)
    value_zscore_60d = _safe_divide(value - rolling_mean_60, rolling_std_60)

    # 2. 주기별 분리 마스킹: 비일간(W/M/Q/S/A 등)은 일간 전용 4종 NaN 마스킹 + 1기 변화율·YoY 3종 산출
    nan_series = pd.Series(np.nan, index=prepared.index, dtype="float64")
    value_pct_change_1p = nan_series
    value_yoy_change = nan_series
    value_yoy_pct = nan_series

    if "frequency" in prepared.columns:
        freq_norm = prepared["frequency"].astype("string").fillna("D").str.strip().str.upper()
        non_daily_mask = ((freq_norm != "D") & (freq_norm != "")).to_numpy(dtype=bool)
        if non_daily_mask.any():
            daily_mask = ~non_daily_mask
            for window in _DAILY_ROLLING_WINDOWS:
                changes[window] = changes[window].where(daily_mask, np.nan)
            value_zscore_60d = value_zscore_60d.where(daily_mask, np.nan)

            value_pct_change_1p = _safe_divide(changes[1], prev_1.abs()).where(
                non_daily_mask, np.nan
            )

            # 주기별 전년동기(YoY) 시차 테이블 적용(혼합 frequency 테스트에도 행별 마스크로 안전 격리)
            yoy_lags = {"W": 52, "M": 12, "Q": 4, "S": 2, "A": 1}
            prev_yoy = pd.Series(np.nan, index=prepared.index, dtype="float64")
            for freq_code, lag in yoy_lags.items():
                freq_mask = (freq_norm == freq_code).to_numpy(dtype=bool)
                if freq_mask.any():
                    shifted = value_grp.shift(lag)
                    prev_yoy.loc[freq_mask] = shifted.loc[freq_mask]
            value_yoy_change = value - prev_yoy
            value_yoy_pct = _safe_divide(value_yoy_change, prev_yoy.abs())

    # 3. 고정 13컬럼(키 4개 + 원시 수준 1개 + 모델 피처 8개) 단일 프레임 조립 반환
    return pd.DataFrame(
        {
            "trade_date": prepared["trade_date"],
            "job_id": job_ids,
            "canonical_key": prepared["canonical_key"],
            "available_at": prepared["available_at"],
            "value": value,
            "value_change_1d": changes[1],
            "value_change_5d": changes[_FAST_WINDOW],
            "value_change_20d": changes[_SHORT_ROLLING_WINDOW],
            "value_change_60d": changes[_LONG_ROLLING_WINDOW],
            "value_zscore_60d": value_zscore_60d,
            "value_pct_change_1p": value_pct_change_1p,
            "value_yoy_change": value_yoy_change,
            "value_yoy_pct": value_yoy_pct,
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
