"""단변량 로컬 레벨 상태 공간 모델(Kalman Filter + RTS Smoothing)로 중기 결측치를 보간하는 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks.missing_value.abstract_imputer import AbstractImputer


# ==============================================================================
# Public API Classes
# ==============================================================================
class KalmanImputer(AbstractImputer):
    """단변량 칼만 필터 및 RTS 평활화를 기반으로 중기 결측치를 보간하는 전략 클래스."""

    def __init__(
        self,
        transition_covariance: float = 0.05,
        observation_covariance: float = 1.0,
    ) -> None:
        """상태 공간 모델 공분산 하이퍼파라미터를 초기화한다.

        Args:
            transition_covariance (float, optional): 상태 전이 공분산(Q). 기본값 0.05.
            observation_covariance (float, optional): 관측 잡음 공분산(R). 기본값 1.0.
        """
        # 1. 상태 전이·관측 잡음 공분산 바인딩
        self._transition_covariance = transition_covariance
        self._observation_covariance = observation_covariance

    def _impute_numeric(self, imputed_df: pd.DataFrame, numeric_assets: list[str]) -> None:
        """수치형 대상 자산별 단변량 칼만 필터 평활화 추정치로 결측 구간을 보간한다."""
        # 1. 자산별 비유한 값을 NaN으로 정규화하고 전방 필터링 + 후방 RTS 평활화 적용
        q_var = self._transition_covariance
        r_var = self._observation_covariance

        for asset in numeric_assets:
            series = imputed_df[asset].to_numpy(dtype=float, na_value=np.nan).copy()
            series[~np.isfinite(series)] = np.nan

            valid_indices = np.flatnonzero(~np.isnan(series))
            if valid_indices.size == 0:
                imputed_df[asset] = 0.0
                continue

            smoothed = _smooth_univariate_series(
                series=series,
                first_valid_value=float(series[valid_indices[0]]),
                q_var=q_var,
                r_var=r_var,
            )
            nan_mask = np.isnan(series)
            series[nan_mask] = smoothed[nan_mask]
            imputed_df[asset] = series


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _smooth_univariate_series(
    series: np.ndarray,
    first_valid_value: float,
    q_var: float,
    r_var: float,
) -> np.ndarray:
    """단변량 시계열에 Forward Kalman Filter와 Backward RTS Smoothing을 수행한다."""
    n_samples = len(series)
    x_filtered = np.zeros(n_samples)
    p_filtered = np.zeros(n_samples)
    x_predicted = np.zeros(n_samples)
    p_predicted = np.zeros(n_samples)

    # 1. 전방 칼만 필터링 패스
    for t in range(n_samples):
        if t == 0:
            x_predicted[t] = first_valid_value
            p_predicted[t] = 1.0
        else:
            x_predicted[t] = x_filtered[t - 1]
            p_predicted[t] = p_filtered[t - 1] + q_var

        if not np.isfinite(series[t]):
            x_filtered[t] = x_predicted[t]
            p_filtered[t] = p_predicted[t]
        else:
            gain_denom = p_predicted[t] + r_var
            kalman_gain = p_predicted[t] / gain_denom if gain_denom > 0.0 else 0.0
            x_filtered[t] = x_predicted[t] + kalman_gain * (series[t] - x_predicted[t])
            p_filtered[t] = (1.0 - kalman_gain) * p_predicted[t]

    # 2. 후방 RTS(Rauch-Tung-Striebel) 평활화 패스
    x_smoothed = np.copy(x_filtered)
    for t in range(n_samples - 2, -1, -1):
        smoothing_gain = p_filtered[t] / p_predicted[t + 1] if p_predicted[t + 1] > 0.0 else 0.0
        x_smoothed[t] = x_filtered[t] + smoothing_gain * (x_smoothed[t + 1] - x_predicted[t + 1])

    return x_smoothed
