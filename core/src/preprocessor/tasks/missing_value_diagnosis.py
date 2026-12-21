"""슬라이딩 윈도우 내 금융 시계열의 시공간적 결측 패턴을 진단하고 통계적 마스크를 생성하는 태스크."""

from collections.abc import Sequence
from typing import Any

import pandas as pd

from src.common.decorators import log_decorator
from src.exceptions import EmptyInputDataError
from src.preprocessor.tasks._common import (
    POSITIVE_PRICE_SUFFIXES,
    compute_gap_threshold_days,
    identify_hidden_zero_mask,
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class MissingValueDiagnosis:
    """슬라이딩 윈도우 기반으로 시장 휴장일을 선행 분리한 뒤 비휴장 영업일 기준 결측을 진단하는 태스크 클래스."""

    def __init__(
        self,
        lookback_window_size: int = 20,
        medium_gap_threshold_ratio: float = 0.25,
        co_missing_threshold_ratio: float = 0.95,
        positive_price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
    ) -> None:
        """진단에 필요한 시간적·단면적 임계치와 양수 필수 가격 접미사를 초기화한다.

        Args:
            lookback_window_size (int, optional): 슬라이딩 윈도우 크기(비휴장 영업일). 기본값 20.
            medium_gap_threshold_ratio (float, optional): 중기/장기 결측 분기 비율 임계치. 기본값 0.25.
            co_missing_threshold_ratio (float, optional): 시장 휴장 판정 단면 동시 결측 임계 비율. 기본값 0.95.
            positive_price_suffixes (Sequence[str], optional): 숨은 0 결측을 판정할 양수 필수 가격 접미사 목록.
                기본값은 ``POSITIVE_PRICE_SUFFIXES``.
        """
        # 1. 윈도우·결측 비율 임계치 및 양수 필수 가격 접미사 바인딩
        self._lookback_window_size = lookback_window_size
        self._medium_gap_threshold_ratio = medium_gap_threshold_ratio
        self._co_missing_threshold_ratio = co_missing_threshold_ratio
        self._positive_price_suffixes: tuple[str, ...] = tuple(positive_price_suffixes)

    @log_decorator()
    def execute(self, market_data_verified: pd.DataFrame) -> dict[str, Any]:
        """휴장일 선행 분리 후 비휴장 영업일 기준 결측 패턴 진단과 장기 격리 통계 마스크 생성을 실행한다.

        Args:
            market_data_verified (pd.DataFrame): 원본 금융 시계열 데이터프레임.

        Returns:
            dict[str, Any]: Cold Start 플래그, 비휴장 유효 윈도우 길이, 장기 결측 일수 임계치,
                시장 휴장일, 자산별 비휴장 최대 연속 결측일수, 지시자·가중치 마스크 리포트.

        Raises:
            EmptyInputDataError: 입력 데이터프레임이 비어 있는 경우.
        """
        # 1. 빈 입력 차단 및 명시적 NaN·숨은 0 통합 결측 매트릭스 판별
        if market_data_verified.empty:
            raise EmptyInputDataError(
                message="진단 태스크의 입력 데이터프레임이 빈 상태(Empty DataFrame)로 유입되어 연산을 기동할 수 없습니다."
            )
        missing_matrix = _identify_hidden_missing(market_data_verified, self._positive_price_suffixes)

        # 2. 단면 동시 결측 비율로 시장 공통 휴장일 행을 선행 분리
        holiday_mask = _identify_market_holiday_mask(missing_matrix, self._co_missing_threshold_ratio)
        holiday_flags = holiday_mask.to_numpy()
        market_holiday_timestamps = [str(timestamp) for timestamp in missing_matrix.index[holiday_flags]]

        # 3. 휴장일을 제외한 비휴장 영업일만으로 유효 윈도우·Cold Start·장기 임계일수·연속 결측장 산출
        trading_day_missing = missing_matrix.loc[~holiday_flags]
        effective_window_size = len(trading_day_missing)
        is_cold_start = effective_window_size == 0 or effective_window_size < self._lookback_window_size
        long_gap_threshold_days = compute_gap_threshold_days(
            effective_window_size,
            self._medium_gap_threshold_ratio,
        )
        asset_max_run_length = _calculate_temporal_run_length(trading_day_missing)

        # 4. 비휴장 기준 장기 격리 확정 자산에 한해 전체 시계열 축의 통계 마스크 생성
        missing_indicator_mask, target_sample_weights = _generate_statistical_masks(
            missing_matrix,
            asset_max_run_length,
            long_gap_threshold_days,
        )

        return {
            "is_cold_start": is_cold_start,
            "effective_window_size": effective_window_size,
            "long_gap_threshold_days": long_gap_threshold_days,
            "market_holiday_timestamps": market_holiday_timestamps,
            "asset_max_run_length": asset_max_run_length,
            "missing_indicator_mask": missing_indicator_mask,
            "target_sample_weights": target_sample_weights,
        }


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _identify_hidden_missing(
    market_data_verified: pd.DataFrame,
    positive_price_suffixes: Sequence[str],
) -> pd.DataFrame:
    """명시적 NaN과 양수 필수 가격 컬럼의 숨은 0 결측을 통합 불리언 매트릭스로 판별한다."""
    # 1. 명시적 NaN과 가격 컬럼 한정 숨은 0 마스크를 논리합 결합
    is_explicit_nan = market_data_verified.isna()
    is_hidden_zero = identify_hidden_zero_mask(
        market_data_verified,
        price_suffixes=positive_price_suffixes,
    )
    return (is_explicit_nan | is_hidden_zero).astype(bool)


def _identify_market_holiday_mask(
    missing_matrix: pd.DataFrame,
    co_missing_threshold_ratio: float,
) -> pd.Series:
    """단면 동시 결측 비율이 임계치 이상인 시장 공통 휴장일 행의 불리언 마스크를 판별한다."""
    # 1. 행별 단면 결측 비율 계산 후 휴장일 임계치 이상 행을 True로 마킹
    cross_sectional_ratios = missing_matrix.sum(axis=1) / missing_matrix.shape[1]
    return (cross_sectional_ratios >= co_missing_threshold_ratio).astype(bool)


def _calculate_temporal_run_length(trading_day_missing: pd.DataFrame) -> dict[str, int]:
    """각 자산별 비휴장 영업일 윈도우 내 최대 연속 결측 거래일수를 산출한다."""
    # 1. 비휴장 영업일이 전혀 없는 극단 구간은 전 자산 0일로 즉시 반환
    if trading_day_missing.empty:
        return {column_name: 0 for column_name in trading_day_missing.columns}

    # 2. 비결측 시점 누적합을 블록 ID로 사용해 자산별 최대 연속 결측 길이 계산
    asset_max_run_length: dict[str, int] = {}
    for column_name in trading_day_missing.columns:
        asset_series = trading_day_missing[column_name]
        if not asset_series.any():
            asset_max_run_length[column_name] = 0
            continue
        block_ids = (~asset_series).cumsum()
        run_lengths = block_ids[asset_series].value_counts()
        asset_max_run_length[column_name] = int(run_lengths.max())
    return asset_max_run_length


def _generate_statistical_masks(
    missing_matrix: pd.DataFrame,
    asset_max_run_length: dict[str, int],
    long_gap_threshold_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """장기 결측 임계치를 초과한 자산에 대해 피처 지시자 마스크와 타겟 샘플 가중치를 생성한다."""
    # 1. 기본 정상 마스크 생성 후 장기 결측 자산의 결측 좌표만 태깅
    missing_indicator_mask = pd.DataFrame(
        False,
        index=missing_matrix.index,
        columns=missing_matrix.columns,
        dtype=bool,
    )
    target_sample_weights = pd.DataFrame(
        1.0,
        index=missing_matrix.index,
        columns=missing_matrix.columns,
        dtype=float,
    )

    for column_name, max_run in asset_max_run_length.items():
        if max_run > long_gap_threshold_days:
            missing_positions = missing_matrix[column_name].astype(bool)
            missing_indicator_mask[column_name] = missing_positions
            target_sample_weights.loc[missing_positions, column_name] = 0.0

    return missing_indicator_mask, target_sample_weights
