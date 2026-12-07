"""거시경제 금리 스프레드·기준금리 모멘텀 및 글로벌 교차 자산 시차·상관 피처를 산출하는 모듈."""

import numpy as np
import pandas as pd

from src.config.schemas.feature_config import (
    CoinEquityCorrelationConfig,
    UsKrMarketLagConfig,
    UsKrRateDifferenceConfig,
    UsTreasurySpreadConfig,
)
from src.exceptions import FeatureCalculationExecutionError
from src.feature.tasks.abstract_feature import AbstractFeature


# ==============================================================================
# Public API Classes
# ==============================================================================
class MacroCrossAsset(AbstractFeature):
    """거시경제 금리 및 교차 자산(미국 증시, 가상자산) 시계열을 바탕으로 매크로 파생 피처를 산출하는 태스크.

    Attributes:
        task_name (str): 모듈 식별 명칭.
        us_treasury_spread (UsTreasurySpreadConfig | None): 미국 국채 금리 컬럼 및 윈도우 설정.
        us_kr_rate_difference (UsKrRateDifferenceConfig | None): 한/미 기준금리 컬럼 및 윈도우 설정.
        us_kr_market_lag (UsKrMarketLagConfig | None): 미국/한국 증시 컬럼 및 시차 설정.
        coin_equity_correlation (CoinEquityCorrelationConfig | None): 가상자산/증시 컬럼 및 상관계수 윈도우 설정.
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
    """

    def __init__(
        self,
        task_name: str,
        us_treasury_spread: UsTreasurySpreadConfig | None = None,
        us_kr_rate_difference: UsKrRateDifferenceConfig | None = None,
        us_kr_market_lag: UsKrMarketLagConfig | None = None,
        coin_equity_correlation: CoinEquityCorrelationConfig | None = None,
        output_prefix: str | None = None,
    ) -> None:
        """MacroCrossAsset 인스턴스를 초기화한다.

        Args:
            task_name (str): 모듈 식별 명칭.
            us_treasury_spread (UsTreasurySpreadConfig | None, optional): 미국 국채 스프레드 설정.
            us_kr_rate_difference (UsKrRateDifferenceConfig | None, optional): 한/미 기준금리 차이 설정.
            us_kr_market_lag (UsKrMarketLagConfig | None, optional): 미국/한국 증시 시차 갭 설정.
            coin_equity_correlation (CoinEquityCorrelationConfig | None, optional): 코인-증시 롤링 상관계수 설정.
            output_prefix (str | None, optional): 출력 컬럼명 앞에 부착할 선택 접두사.
        """
        super().__init__(task_name=task_name)
        self.us_treasury_spread: UsTreasurySpreadConfig | None = us_treasury_spread
        self.us_kr_rate_difference: UsKrRateDifferenceConfig | None = us_kr_rate_difference
        self.us_kr_market_lag: UsKrMarketLagConfig | None = us_kr_market_lag
        self.coin_equity_correlation: CoinEquityCorrelationConfig | None = coin_equity_correlation
        self.output_prefix: str | None = output_prefix

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """설정된(None이 아닌) 거시경제 및 교차 자산 서브 블록별 파생 피처를 산출한다.

        Args:
            df (pd.DataFrame): 정제가 완료된 입력 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 활성 서브 블록의 매크로·교차 자산 파생 피처가 추가된 데이터프레임.

        Raises:
            RequiredColumnNotFoundError: 활성 서브 블록의 필수 입력 컬럼이 누락된 경우.
            FeatureCalculationExecutionError: 피처 연산 중 오류가 발생한 경우.
        """
        # 1. 활성 서브 블록에 필요한 매크로·타 자산 컬럼만 수집해 사전 검증
        required_cols: list[str] = []
        if self.us_treasury_spread is not None:
            required_cols.extend(
                [self.us_treasury_spread.ten_year_yield, self.us_treasury_spread.two_year_yield]
            )
        if self.us_kr_rate_difference is not None:
            required_cols.extend(
                [self.us_kr_rate_difference.korea_base_rate, self.us_kr_rate_difference.us_base_rate]
            )
        if self.us_kr_market_lag is not None:
            required_cols.extend(
                [self.us_kr_market_lag.us_equity, self.us_kr_market_lag.korea_equity]
            )
        if self.coin_equity_correlation is not None:
            required_cols.extend(
                [self.coin_equity_correlation.coin_price, self.coin_equity_correlation.equity_price]
            )
        self._validate_required_columns(df=df, required_columns=required_cols)

        try:
            processed_dataframe = df.copy()
            prefix = self._resolve_output_prefix(self.output_prefix)

            # 2. 미국 장단기 금리차(10Y - 2Y) 변화량 산출
            if self.us_treasury_spread is not None:
                us_10y = processed_dataframe[self.us_treasury_spread.ten_year_yield]
                us_2y = processed_dataframe[self.us_treasury_spread.two_year_yield]
                change_win = self.us_treasury_spread.change_lookback_days
                yield_spread_series = us_10y - us_2y
                processed_dataframe[f"{prefix}us_yield_spread_change_{change_win}d"] = (
                    yield_spread_series - yield_spread_series.shift(change_win)
                )

            # 3. 한/미 기준금리 격차(KR - US) 모멘텀 산출
            if self.us_kr_rate_difference is not None:
                kr_rate = processed_dataframe[self.us_kr_rate_difference.korea_base_rate]
                us_rate = processed_dataframe[self.us_kr_rate_difference.us_base_rate]
                mom_win = self.us_kr_rate_difference.momentum_window_days
                rate_diff_series = kr_rate - us_rate
                processed_dataframe[f"{prefix}korea_us_rate_diff_momentum"] = (
                    rate_diff_series - rate_diff_series.shift(mom_win)
                )

            # 4. 미국/한국 증시 시차 갭(T-lag 미국 로그 수익률 - T 한국 로그 수익률) 산출
            if self.us_kr_market_lag is not None:
                safe_us_eq = self._sanitize_positive_series(
                    processed_dataframe[self.us_kr_market_lag.us_equity],
                    ffill=True,
                )
                safe_kr_eq = self._sanitize_positive_series(
                    processed_dataframe[self.us_kr_market_lag.korea_equity],
                    ffill=True,
                )
                lag_days = self.us_kr_market_lag.time_lag_days
                us_eq_log_return = np.log(safe_us_eq) - np.log(safe_us_eq.shift(1))
                kr_eq_log_return = np.log(safe_kr_eq) - np.log(safe_kr_eq.shift(1))
                processed_dataframe[f"{prefix}us_kr_market_lag_return"] = (
                    us_eq_log_return.shift(lag_days) - kr_eq_log_return
                )

            # 5. 가상자산-증시 롤링 상관계수 산출
            if self.coin_equity_correlation is not None:
                safe_coin_price = self._sanitize_positive_series(
                    processed_dataframe[self.coin_equity_correlation.coin_price],
                    ffill=True,
                )
                safe_corr_equity = self._sanitize_positive_series(
                    processed_dataframe[self.coin_equity_correlation.equity_price],
                    ffill=True,
                )
                corr_win = self.coin_equity_correlation.correlation_window_days
                coin_log_return = np.log(safe_coin_price) - np.log(safe_coin_price.shift(1))
                corr_equity_log_return = np.log(safe_corr_equity) - np.log(safe_corr_equity.shift(1))
                processed_dataframe[f"{prefix}btc_equity_corr_{corr_win}d"] = coin_log_return.rolling(
                    window=corr_win
                ).corr(corr_equity_log_return)

            return processed_dataframe

        except FeatureCalculationExecutionError:
            raise
        except Exception as unexpected_err:
            raise FeatureCalculationExecutionError(
                message=f"[{self.task_name}] 매크로/교차 자산 피처 연산 중 예기치 않은 시스템 예외가 발생했습니다.",
                feature_name="macro_cross_asset_all",
                task_name=self.task_name,
                original_exception=unexpected_err,
            ) from unexpected_err
