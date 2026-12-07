"""선물-현물 추정 괴리율, 선물 장중 변동 폭 및 거래량·거래대금 이상치 비율을 산출하는 모듈."""

import numpy as np
import pandas as pd

from src.config.schemas.feature_config import (
    FuturesBasisConfig,
    FuturesIntradayRangeConfig,
    VolumeValueAnomalyConfig,
)
from src.exceptions import FeatureCalculationExecutionError
from src.feature.tasks.abstract_feature import AbstractFeature


# ==============================================================================
# Public API Classes
# ==============================================================================
class DerivativesVolume(AbstractFeature):
    """선물·현물 가격 및 거래량·거래대금 시계열을 바탕으로 파생 수급 피처를 산출하는 태스크.

    Attributes:
        task_name (str): 모듈 식별 명칭.
        futures_basis (FuturesBasisConfig | None): 선물-현물 괴리율 관련 가격 컬럼·윈도우 설정.
        futures_intraday_range (FuturesIntradayRangeConfig | None): 선물 장중 변동 폭 관련 가격 컬럼 설정.
        volume_and_value_anomaly (VolumeValueAnomalyConfig | None): 거래량/거래대금 이상치 관련 컬럼 및 윈도우 설정.
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
    """

    def __init__(
        self,
        task_name: str,
        futures_basis: FuturesBasisConfig | None = None,
        futures_intraday_range: FuturesIntradayRangeConfig | None = None,
        volume_and_value_anomaly: VolumeValueAnomalyConfig | None = None,
        output_prefix: str | None = None,
    ) -> None:
        """DerivativesVolume 인스턴스를 초기화한다.

        Args:
            task_name (str): 모듈 식별 명칭.
            futures_basis (FuturesBasisConfig | None, optional): 선물 괴리율 설정.
            futures_intraday_range (FuturesIntradayRangeConfig | None, optional): 선물 변동 폭 설정.
            volume_and_value_anomaly (VolumeValueAnomalyConfig | None, optional): 거래량/대금 설정.
            output_prefix (str | None, optional): 출력 컬럼명 앞에 부착할 선택 접두사.
        """
        super().__init__(task_name=task_name)
        self.futures_basis: FuturesBasisConfig | None = futures_basis
        self.futures_intraday_range: FuturesIntradayRangeConfig | None = futures_intraday_range
        self.volume_and_value_anomaly: VolumeValueAnomalyConfig | None = volume_and_value_anomaly
        self.output_prefix: str | None = output_prefix

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """설정된(None이 아닌) 선물·현물·거래량 서브 블록별 파생 수급 피처를 산출한다.

        Args:
            df (pd.DataFrame): 정제가 완료된 입력 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 활성 서브 블록의 파생상품 및 거래량/대금 이상치 피처가 추가된 데이터프레임.

        Raises:
            RequiredColumnNotFoundError: 활성 서브 블록의 필수 입력 컬럼이 누락된 경우.
            FeatureCalculationExecutionError: 파생상품·거래량 연산 중 오류가 발생한 경우.
        """
        # 1. 활성 서브 블록에 필요한 선물/현물/거래량 컬럼만 수집해 사전 검증
        required_cols: list[str] = []
        if self.futures_basis is not None:
            required_cols.extend([self.futures_basis.futures_price, self.futures_basis.spot_price])
        if self.futures_intraday_range is not None:
            required_cols.extend(
                [
                    self.futures_intraday_range.high_price,
                    self.futures_intraday_range.low_price,
                    self.futures_intraday_range.open_price,
                ]
            )
        if self.volume_and_value_anomaly is not None:
            required_cols.append(self.volume_and_value_anomaly.equity_volume)
        self._validate_required_columns(df=df, required_columns=required_cols)

        try:
            processed_dataframe = df.copy()
            prefix = self._resolve_output_prefix(self.output_prefix)

            # 2. 롤링 Z-Score 국소 표준화 선물-현물 괴리율(proxy_basis_rate) 산출
            if self.futures_basis is not None:
                futs_price = self._sanitize_positive_series(
                    processed_dataframe[self.futures_basis.futures_price],
                    ffill=True,
                )
                spot_price = self._sanitize_positive_series(
                    processed_dataframe[self.futures_basis.spot_price],
                    ffill=True,
                )
                raw_basis_rate = (futs_price / spot_price) - 1.0
                basis_window = self.futures_basis.zscore_window_days
                rolling_basis_mean = raw_basis_rate.rolling(window=basis_window).mean()
                rolling_basis_std = raw_basis_rate.rolling(window=basis_window).std()
                safe_basis_std = rolling_basis_std.replace(0, np.nan).clip(lower=1e-4)
                processed_dataframe[f"{prefix}proxy_basis_rate"] = (
                    (raw_basis_rate - rolling_basis_mean) / safe_basis_std
                ).clip(-4.0, 4.0)

            # 3. 선물 장중 변동 폭 비율(futures_intraday_range) 산출
            if self.futures_intraday_range is not None:
                futs_high = self._sanitize_positive_series(
                    processed_dataframe[self.futures_intraday_range.high_price],
                    ffill=True,
                )
                futs_low = self._sanitize_positive_series(
                    processed_dataframe[self.futures_intraday_range.low_price],
                    ffill=True,
                )
                futs_open = self._sanitize_positive_series(
                    processed_dataframe[self.futures_intraday_range.open_price],
                    ffill=True,
                )
                processed_dataframe[f"{prefix}futures_intraday_range"] = (
                    (futs_high - futs_low) / futs_open
                ).clip(lower=0.0)

            # 4. 주식 거래량 및 선택적 코인 거래대금 이상치 비율 산출
            if self.volume_and_value_anomaly is not None:
                anomaly_win = self.volume_and_value_anomaly.anomaly_window_days
                eq_vol = self._sanitize_positive_series(
                    processed_dataframe[self.volume_and_value_anomaly.equity_volume],
                    ffill=True,
                )
                processed_dataframe[f"{prefix}volume_anomaly_{anomaly_win}d"] = (
                    eq_vol / eq_vol.rolling(window=anomaly_win).mean()
                )

                coin_val_col = self.volume_and_value_anomaly.coin_value
                if coin_val_col and coin_val_col in processed_dataframe.columns:
                    coin_val = self._sanitize_positive_series(
                        processed_dataframe[coin_val_col],
                        ffill=True,
                    )
                    processed_dataframe[f"{prefix}value_anomaly_{anomaly_win}d"] = (
                        coin_val / coin_val.rolling(window=anomaly_win).mean()
                    )

            return processed_dataframe

        except FeatureCalculationExecutionError:
            raise
        except Exception as unexpected_err:
            raise FeatureCalculationExecutionError(
                message=f"[{self.task_name}] 파생상품/거래량 피처 연산 중 예기치 않은 시스템 예외가 발생했습니다.",
                feature_name="derivatives_volume_all",
                task_name=self.task_name,
                original_exception=unexpected_err,
            ) from unexpected_err
