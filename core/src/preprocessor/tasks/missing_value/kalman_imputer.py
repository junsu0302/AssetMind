"""단변량 로컬 레벨 상태 공간 모델(순수 전방 Kalman Filter)로 중기 결측치를 인과 보간하는 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks.missing_value.abstract_imputer import AbstractImputer


# ==============================================================================
# Public API Classes
# ==============================================================================
class KalmanImputer(AbstractImputer):
    """단변량 순수 전방 칼만 필터(Forward-Only Kalman Filter)로 중기 결측치를 인과 보간하는 전략 클래스."""

    def __init__(
        self,
        transition_covariance: float = 0.05,
        observation_covariance: float = 1.0,
    ) -> None:
        """상태 공간 모델 공분산 하이퍼파라미터를 검증하고 초기화한다.

        Args:
            transition_covariance (float, optional): 상태 전이 공분산(Q). 기본값 0.05.
            observation_covariance (float, optional): 관측 잡음 공분산(R). 기본값 1.0.

        Raises:
            ValueError: 공분산 파라미터가 0 이상의 유한 실수가 아니거나 불리언인 경우.
        """
        # 1. 상태 전이·관측 잡음 공분산 유효성 검증 및 바인딩
        self._transition_covariance = _validate_covariance(
            transition_covariance,
            "transition_covariance",
        )
        self._observation_covariance = _validate_covariance(
            observation_covariance,
            "observation_covariance",
        )

    def _impute_numeric(self, imputed_df: pd.DataFrame, numeric_assets: list[str]) -> None:
        """수치형 대상 자산별 단변량 순수 전방 칼만 필터 추정치로 결측 구간을 인과 보간한다."""
        # 1. 자산별 비유한 값을 NaN으로 정규화하고 첫 유효 관측 이후 결측만 전방 필터로 대치
        q_var = self._transition_covariance
        r_var = self._observation_covariance

        for asset in numeric_assets:
            series = imputed_df[asset].to_numpy(dtype=float, na_value=np.nan, copy=True)
            series[~np.isfinite(series)] = np.nan

            nan_mask = np.isnan(series)
            valid_indices = np.flatnonzero(~nan_mask)
            if valid_indices.size == 0:
                imputed_df[asset] = series
                continue

            first_valid_index = int(valid_indices[0])
            if not nan_mask[first_valid_index + 1 :].any():
                imputed_df[asset] = series
                continue

            filtered = _filter_univariate_series(
                series=series,
                first_valid_index=first_valid_index,
                q_var=q_var,
                r_var=r_var,
            )
            series[nan_mask] = filtered[nan_mask]
            imputed_df[asset] = series


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_covariance(value: float, param_name: str) -> float:
    """공분산 하이퍼파라미터가 0 이상의 유한 실수인지 검증해 float로 반환한다."""
    # 1. 불리언 및 비수치 타입 차단 후 유한성·비음수 조건 확인
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{param_name}는 0 이상의 유한 실수여야 합니다: {value!r}")
    numeric_value = float(value)
    if not np.isfinite(numeric_value) or numeric_value < 0.0:
        raise ValueError(f"{param_name}는 0 이상의 유한 실수여야 합니다: {value!r}")
    return numeric_value


def _filter_univariate_series(
    series: np.ndarray,
    first_valid_index: int,
    q_var: float,
    r_var: float,
) -> np.ndarray:
    """단변량 시계열에 무정보 사전분포 기반 순수 전방 칼만 필터링을 수행한다."""
    # 1. 선행 결측 구간은 NaN으로 보존하고 첫 유효 관측 시점에 Diffuse Prior 사후 초기값 설정
    n_samples = len(series)
    x_filtered = np.full(n_samples, np.nan, dtype=float)
    x_state = float(series[first_valid_index])
    p_state = float(r_var)
    x_filtered[first_valid_index] = x_state

    # 2. 첫 유효 관측 이후 매 시점 전방 예측 및 유한 관측 존재 시 칼만 이득 갱신 수행
    for t in range(first_valid_index + 1, n_samples):
        x_pred = x_state
        p_pred = p_state + q_var

        if np.isfinite(series[t]):
            gain_denom = p_pred + r_var
            if not np.isfinite(gain_denom):
                if not np.isfinite(p_pred):
                    kalman_gain = 1.0
                    p_state = r_var
                else:
                    scale = max(p_pred, r_var)
                    scaled_p = p_pred / scale
                    scaled_r = r_var / scale
                    kalman_gain = scaled_p / (scaled_p + scaled_r)
                    p_state = (1.0 - kalman_gain) * p_pred
            else:
                kalman_gain = p_pred / gain_denom if gain_denom > 0.0 else 0.0
                p_state = (1.0 - kalman_gain) * p_pred
            x_state = x_pred + kalman_gain * (series[t] - x_pred)
        else:
            x_state = x_pred
            p_state = p_pred

        x_filtered[t] = x_state

    return x_filtered
