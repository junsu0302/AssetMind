r"""학습용 미래 T+Horizon 연속 로그 수익률($Y_t = \ln(P_{t+H}) - \ln(P_t)$) 타겟 변수를 생성하는 모듈."""

import numpy as np
import pandas as pd

from src.exceptions import TargetGenerationError
from src.feature.tasks.abstract_feature import AbstractFeature


# ==============================================================================
# Public API Classes
# ==============================================================================
class TargetFeature(AbstractFeature):
    """미래 T+Horizon 로그 수익률 및 선택적 국면 적응형 Z-Score 타겟을 산출하는 태스크."""

    def __init__(
        self,
        task_name: str,
        source_price: str,
        target_name: str,
        forecast_horizon_days: int,
        use_adaptive_standardization: bool = True,
        regime_window_days: int = 60,
        clamp_sigma: float = 3.0,
    ) -> None:
        """TargetFeature 인스턴스를 초기화한다.

        Args:
            task_name (str): 모듈 식별 명칭.
            source_price (str): 타겟 산출 기준 가격 컬럼명.
            target_name (str): 생성할 타겟 컬럼명.
            forecast_horizon_days (int): 예측 시평(영업일).
            use_adaptive_standardization (bool, optional): 국면 적응형 Z-Score 표준화 적용 여부. 기본값 True.
            regime_window_days (int, optional): 과거 드리프트·변동성 추정 롤링 윈도우. 기본값 60.
            clamp_sigma (float, optional): 표준화 타겟 극단치 클리핑 상하한 시그마. 기본값 3.0.
        """
        super().__init__(task_name=task_name)
        self.source_price: str = source_price
        self.target_name: str = target_name
        self.forecast_horizon_days: int = forecast_horizon_days
        self.use_adaptive_standardization: bool = use_adaptive_standardization
        self.regime_window_days: int = regime_window_days
        self.clamp_sigma: float = clamp_sigma

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """원시 가격 컬럼으로부터 학습용 예측 타겟 컬럼을 산출해 결합한다.

        Args:
            df (pd.DataFrame): 정제가 완료된 입력 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 예측 타겟 컬럼이 추가된 데이터프레임.

        Raises:
            RequiredColumnNotFoundError: 기준 가격 컬럼이 누락된 경우.
            TargetGenerationError: 유효 가격이 없거나 타겟 계산 중 오류가 발생한 경우.
        """
        self._validate_required_columns(df=df, required_columns=[self.source_price])

        try:
            # 1. 0 이하 비정상 가격은 과거 가격으로 채우지 않고 NaN 유지 (가짜 정답 라벨 차단)
            processed_df = df.copy()
            raw_price_series = processed_df[self.source_price]
            price_series = self._sanitize_positive_series(raw_price_series, ffill=False)
            if price_series.isna().all():
                raise TargetGenerationError(
                    message=f"[{self.task_name}] 원시 가격 컬럼({self.source_price}) 내에 유효 가격이 존재하지 않아 로그 타겟을 생성할 수 없습니다.",
                    target_horizon=self.forecast_horizon_days,
                )

            # 2. 미래 T+Horizon 원시 누적 로그 수익률 산출
            raw_target_series = np.log(price_series.shift(-self.forecast_horizon_days)) - np.log(price_series)
            if not self.use_adaptive_standardization:
                processed_df[self.target_name] = raw_target_series
                return processed_df

            # 3. 과거 W영업일 일별 수익률 통계로 국면 적응형 Z-Score 표준화 및 클리핑 (미래 변동성 누수 차단)
            daily_return_series = np.log(price_series / price_series.shift(1))
            effective_min_periods = min(20, self.regime_window_days)
            rolling_daily_mean = daily_return_series.rolling(
                window=self.regime_window_days, min_periods=effective_min_periods
            ).mean()
            rolling_daily_std = daily_return_series.rolling(
                window=self.regime_window_days, min_periods=effective_min_periods
            ).std()

            expected_drift_horizon = rolling_daily_mean * float(self.forecast_horizon_days)
            expected_vol_horizon = rolling_daily_std * np.sqrt(float(self.forecast_horizon_days))
            expected_vol_horizon = expected_vol_horizon.mask(expected_vol_horizon <= 1e-8).ffill()

            standardized_target = (raw_target_series - expected_drift_horizon) / expected_vol_horizon
            processed_df[self.target_name] = standardized_target.clip(
                lower=-self.clamp_sigma, upper=self.clamp_sigma
            )
            return processed_df

        except TargetGenerationError:
            raise
        except Exception as unexpected_err:
            raise TargetGenerationError(
                message=f"[{self.task_name}] 타겟 피처({self.target_name}) 계산 연산 중 예기치 않은 예외가 발생했습니다.",
                target_horizon=self.forecast_horizon_days,
                original_exception=unexpected_err,
            ) from unexpected_err
