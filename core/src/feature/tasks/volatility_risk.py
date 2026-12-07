r"""롤링 역사적 변동성($\sigma$), 변동성 레짐 비율, 고차 모멘트(왜도·첨도) 및 정규화 가격 위치·변동 폭 피처를 산출하는 모듈."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.config.schemas.feature_config import WindowPairConfig
from src.exceptions import FeatureCalculationExecutionError
from src.feature.tasks.abstract_feature import (
    DEFAULT_EXCLUDE_PRICE_SUFFIXES,
    AbstractFeature,
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class VolatilityRisk(AbstractFeature):
    """원시 가격 데이터를 바탕으로 롤링 변동성, 레짐 비율, 왜도/첨도 및 가격 위치 피처를 산출하는 태스크.

    Attributes:
        task_name (str): 모듈 식별 명칭.
        source_price (str): 기준 원시 가격 컬럼명 또는 접미사 패턴(예: "_close").
        benchmark_price (str | None): 무접두사 대표 피처 출력용 기준 벤치마크 가격 컬럼명.
        exclude_price_suffixes (tuple[str, ...]): 접미사 패턴 매칭 시 제외할 파생 가격 접미사 목록.
        volatility_lookback_days (list[int]): 역사적 변동성 산출 주기 목록.
        volatility_regime_windows (WindowPairConfig): 단기/장기 변동성 레짐 윈도우 설정.
        higher_moments_window_days (int): 고차 모멘트(왜도/첨도) 산출 윈도우 거래일 수.
        price_range_window_days (int): 가격 위치 및 변동 폭 산출 윈도우 거래일 수.
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
    """

    def __init__(
        self,
        task_name: str,
        source_price: str,
        volatility_lookback_days: Sequence[int],
        volatility_regime_windows: WindowPairConfig,
        higher_moments_window_days: int,
        price_range_window_days: int,
        benchmark_price: str | None = "kis_kospi_daily_close",
        exclude_price_suffixes: Sequence[str] = DEFAULT_EXCLUDE_PRICE_SUFFIXES,
        output_prefix: str | None = None,
    ) -> None:
        """VolatilityRisk 인스턴스를 초기화한다.

        Args:
            task_name (str): 모듈 식별 명칭.
            source_price (str): 기준 원시 가격 컬럼명 또는 접미사 패턴.
            volatility_lookback_days (Sequence[int]): 변동성 주기 목록.
            volatility_regime_windows (WindowPairConfig): 단기/장기 레짐 윈도우 설정.
            higher_moments_window_days (int): 고차 모멘트 윈도우 크기.
            price_range_window_days (int): 가격 범위 윈도우 크기.
            benchmark_price (str | None, optional): 무접두사 대표 자산 컬럼명.
            exclude_price_suffixes (Sequence[str], optional): 패턴 매칭 시 제외할 가격 접미사 목록.
            output_prefix (str | None, optional): 모든 신규 출력 컬럼명 앞에 부착할 선택 접두사.
        """
        super().__init__(task_name=task_name)
        self.source_price: str = source_price
        self.benchmark_price: str | None = benchmark_price
        self.exclude_price_suffixes: tuple[str, ...] = tuple(exclude_price_suffixes)
        self.volatility_lookback_days: list[int] = list(volatility_lookback_days)
        self.volatility_regime_windows: WindowPairConfig = volatility_regime_windows
        self.higher_moments_window_days: int = higher_moments_window_days
        self.price_range_window_days: int = price_range_window_days
        self.output_prefix: str | None = output_prefix

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """대상 종가 시계열을 바탕으로 변동성·위험 레짐 파생 피처를 일괄 산출한다.

        Args:
            df (pd.DataFrame): 정제가 완료된 입력 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 변동성·위험 레짐 파생 피처가 추가된 데이터프레임.

        Raises:
            RequiredColumnNotFoundError: 매칭되는 가격 컬럼이 존재하지 않는 경우.
            FeatureCalculationExecutionError: 변동성 연산 중 오류가 발생한 경우.
        """
        # 1. 패턴 매칭(_close) 또는 단일 컬럼 기반 대상 종가 목록 추출 및 검증
        target_price_columns = self._resolve_price_columns(
            df,
            self.source_price,
            exclude_suffixes=self.exclude_price_suffixes,
        )

        try:
            processed_dataframe = df.copy()
            new_cols: dict[str, pd.Series] = {}

            # 2. 대상 종가별 변동성·레짐·고차 모멘트·정규화 가격 위치 계산 (단편화 방지 dict 수집)
            output_prefix = self._resolve_output_prefix(self.output_prefix)
            for price_col in target_price_columns:
                price_series = self._sanitize_positive_series(processed_dataframe[price_col], ffill=True)
                if price_series.isna().all():
                    continue

                asset_prefix = self._resolve_feature_prefix(price_col, self.benchmark_price)
                prefix = f"{output_prefix}{asset_prefix}"

                daily_log_return_series = np.log(price_series) - np.log(price_series.shift(1))

                # 롤링 역사적 변동성 및 지연 재사용 캐시
                vol_cache: dict[int, pd.Series] = {}
                for window_days in self.volatility_lookback_days:
                    vol_series = daily_log_return_series.rolling(window=window_days).std()
                    vol_cache[window_days] = vol_series
                    new_cols[f"{prefix}volatility_{window_days}d"] = vol_series

                # 변동성 레짐 비율 (short_vol / long_vol)
                short_win = self.volatility_regime_windows.short_window_days
                long_win = self.volatility_regime_windows.long_window_days
                short_vol_series = (
                    vol_cache[short_win]
                    if short_win in vol_cache
                    else daily_log_return_series.rolling(window=short_win).std()
                )
                long_vol_series = (
                    vol_cache[long_win]
                    if long_win in vol_cache
                    else daily_log_return_series.rolling(window=long_win).std()
                )
                new_cols[f"{prefix}vol_regime_ratio"] = short_vol_series / long_vol_series.replace(0, np.nan)

                # 고차 모멘트 (왜도·첨도)
                moments_win = self.higher_moments_window_days
                new_cols[f"{prefix}rolling_skew_{moments_win}d"] = daily_log_return_series.rolling(
                    window=moments_win
                ).skew()
                new_cols[f"{prefix}rolling_kurt_{moments_win}d"] = daily_log_return_series.rolling(
                    window=moments_win
                ).kurt()

                # 정규화된 가격 위치 및 변동 폭 (norm_atr)
                range_win = self.price_range_window_days
                rolling_max_series = price_series.rolling(window=range_win).max()
                rolling_min_series = price_series.rolling(window=range_win).min()
                price_range_series = rolling_max_series - rolling_min_series

                new_cols[f"{prefix}price_position_{range_win}d"] = (
                    price_series - rolling_min_series
                ) / price_range_series.replace(0, np.nan)
                new_cols[f"{prefix}norm_atr_{range_win}d"] = (
                    price_range_series.rolling(window=range_win).mean() / price_series
                )

            # 3. 신규 피처 컬럼 단일 결합 반환
            if new_cols:
                processed_dataframe = pd.concat(
                    [processed_dataframe, pd.DataFrame(new_cols, index=processed_dataframe.index)],
                    axis=1,
                )
            return processed_dataframe

        except FeatureCalculationExecutionError:
            raise
        except Exception as unexpected_err:
            raise FeatureCalculationExecutionError(
                message=f"[{self.task_name}] 변동성/위험 피처 연산 중 예기치 않은 시스템 예외가 발생했습니다.",
                feature_name="volatility_risk_all",
                task_name=self.task_name,
                original_exception=unexpected_err,
            ) from unexpected_err
