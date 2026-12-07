"""이동평균선 평균 회귀 감쇄 모델로 단기 결측치를 보간하는 전략 모듈."""

import pandas as pd

from src.preprocessor.tasks.missing_value.abstract_imputer import (
    AbstractImputer,
    compute_consecutive_nan_counts,
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class MovingAverageImputer(AbstractImputer):
    """최근 이동평균선으로의 지수 감쇄 회귀를 기반으로 단기 결측치를 보간하는 전략 클래스."""

    def __init__(
        self,
        rolling_window: int = 20,
        reversion_speed: float = 0.5,
    ) -> None:
        """이동평균 회귀 보간 파라미터를 초기화한다.

        Args:
            rolling_window (int, optional): 이동평균 계산 윈도우 크기. 기본값 20.
            reversion_speed (float, optional): 평균 회귀 강도 (0 < reversion_speed <= 1). 기본값 0.5.
        """
        # 1. 이동평균 윈도우 및 회귀 속도 파라미터 바인딩
        self._rolling_window = rolling_window
        self._reversion_speed = reversion_speed

    def _impute_numeric(self, imputed_df: pd.DataFrame, numeric_assets: list[str]) -> None:
        """수치형 대상 자산 컬럼을 이동평균 회귀 경로로 보간한다."""
        # 1. 직전값 기준 이동평균선 및 연속 결측 일수 계산
        num_target_df = imputed_df[numeric_assets]
        base_locf = num_target_df.ffill(axis=0).bfill(axis=0)
        moving_averages = base_locf.rolling(window=self._rolling_window, min_periods=1).mean()
        consecutive_nan_counts = compute_consecutive_nan_counts(num_target_df)

        # 2. 지수 감쇄 회귀 경로로 결측 위치만 선택 대치
        decay_factors = (1.0 - self._reversion_speed) ** consecutive_nan_counts
        interpolated = moving_averages + (base_locf - moving_averages) * decay_factors
        imputed_df[numeric_assets] = num_target_df.where(num_target_df.notna(), interpolated)
