"""날짜 주축 정보를 바탕으로 월 주기 삼각함수 인코딩 및 월말·분기말 리밸런싱 플래그를 산출하는 모듈."""

import numpy as np
import pandas as pd

from src.exceptions import FeatureCalculationExecutionError
from src.feature.tasks.abstract_feature import AbstractFeature


# ==============================================================================
# Public API Classes
# ==============================================================================
class CalendarSeasonality(AbstractFeature):
    """시계열 날짜 정보를 바탕으로 월 주기 삼각함수 인코딩 및 월말·분기말 플래그를 산출하는 태스크.

    Attributes:
        task_name (str): 모듈 식별 명칭.
        enable_cyclical_month_encoding (bool): 월 주기 삼각함수(Sin/Cos) 인코딩 포함 여부.
        period_end_threshold_days (int): 월말/분기말 판단 임계 거래일 수.
    """

    def __init__(
        self,
        task_name: str,
        enable_cyclical_month_encoding: bool,
        period_end_threshold_days: int,
    ) -> None:
        """CalendarSeasonality 인스턴스를 초기화한다.

        Args:
            task_name (str): 모듈 식별 명칭.
            enable_cyclical_month_encoding (bool): 월 주기 삼각함수 인코딩 포함 여부.
            period_end_threshold_days (int): 월말/분기말 판단 임계 일수.
        """
        super().__init__(task_name=task_name)
        self.enable_cyclical_month_encoding: bool = enable_cyclical_month_encoding
        self.period_end_threshold_days: int = period_end_threshold_days

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """입력 데이터프레임의 날짜 정보를 바탕으로 계절성·달력 파생 피처를 산출한다.

        Args:
            df (pd.DataFrame): 정제가 완료된 입력 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 계절성 파생 피처들이 추가된 데이터프레임.

        Raises:
            FeatureCalculationExecutionError: 날짜 정보를 파싱할 수 없거나 연산 중 오류가 발생한 경우.
        """
        try:
            # 1. trade_date 컬럼 또는 DatetimeIndex에서 날짜 시계열 추출
            processed_dataframe = df.copy()
            if "trade_date" in processed_dataframe.columns:
                date_series = pd.to_datetime(processed_dataframe["trade_date"])
            elif isinstance(processed_dataframe.index, pd.DatetimeIndex):
                date_series = processed_dataframe.index.to_series()
            else:
                raise FeatureCalculationExecutionError(
                    message=f"[{self.task_name}] 데이터프레임 내에 'trade_date' 컬럼이나 DatetimeIndex가 존재하지 않아 계절성 피처를 산출할 수 없습니다.",
                    feature_name="calendar_seasonality_all",
                    task_name=self.task_name,
                )

            # 2. 월 주기 삼각함수 인코딩(Sin/Cos) 및 월말·분기말 리밸런싱 플래그 산출
            month_series = date_series.dt.month
            if self.enable_cyclical_month_encoding:
                processed_dataframe["month_sin"] = np.sin(2.0 * np.pi * month_series / 12.0)
                processed_dataframe["month_cos"] = np.cos(2.0 * np.pi * month_series / 12.0)

            is_month_end_series = (
                (date_series.dt.days_in_month - date_series.dt.day) < self.period_end_threshold_days
            ).astype(int)
            processed_dataframe["is_month_end"] = is_month_end_series
            processed_dataframe["is_quarter_end"] = (
                month_series.isin([3, 6, 9, 12]) & (is_month_end_series == 1)
            ).astype(int)

            return processed_dataframe

        except FeatureCalculationExecutionError:
            raise
        except Exception as unexpected_err:
            raise FeatureCalculationExecutionError(
                message=f"[{self.task_name}] 계절성/달력 피처 연산 중 예기치 않은 시스템 예외가 발생했습니다.",
                feature_name="calendar_seasonality_all",
                task_name=self.task_name,
                original_exception=unexpected_err,
            ) from unexpected_err
