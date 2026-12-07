r"""다기간 로그 수익률($R_{t, k} = \ln(P_t) - \ln(P_{t-k})$), 이동평균 이격 비율 및 위험 조정 모멘텀 피처를 산출하는 모듈."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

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
class TrendMomentum(AbstractFeature):
    """원시 가격 데이터를 바탕으로 다기간 수익률, 이동평균 이격도, 위험조정 모멘텀 피처를 산출하는 태스크.

    Attributes:
        task_name (str): 모듈 식별 명칭.
        source_price (str): 기준 원시 가격 컬럼명 또는 접미사 패턴(예: "_close").
        benchmark_price (str | None): 시장 초과 모멘텀·무접두사 기준 벤치마크 가격 컬럼명.
        exclude_price_suffixes (tuple[str, ...]): 접미사 패턴 매칭 시 제외할 파생 가격 접미사 목록.
        return_lookback_days (list[int]): 로그 수익률 산출 주기 목록.
        moving_average_ratios (tuple[WindowPairConfig, ...]): 단기/장기 이동평균 윈도우 쌍 목록.
        risk_adjusted_window_days (int): 위험 조정 모멘텀 산출 윈도우 거래일 수.
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
    """

    def __init__(
        self,
        task_name: str,
        source_price: str,
        return_lookback_days: Sequence[int],
        moving_average_ratios: Sequence[WindowPairConfig],
        risk_adjusted_window_days: int,
        benchmark_price: str | None = "kis_kospi_daily_close",
        exclude_price_suffixes: Sequence[str] = DEFAULT_EXCLUDE_PRICE_SUFFIXES,
        output_prefix: str | None = None,
    ) -> None:
        """TrendMomentum 인스턴스를 초기화한다.

        Args:
            task_name (str): 모듈 식별 명칭.
            source_price (str): 기준 원시 가격 컬럼명 또는 접미사 패턴.
            return_lookback_days (Sequence[int]): 로그 수익률 주기 목록.
            moving_average_ratios (Sequence[WindowPairConfig]): 이동평균선 쌍 윈도우 설정.
            risk_adjusted_window_days (int): 위험 조정 모멘텀 윈도우 크기.
            benchmark_price (str | None, optional): 시장 초과 수익률 기준 벤치마크 컬럼명.
                None이면 전 자산에 절대 수익률 모드로 산출한다.
            exclude_price_suffixes (Sequence[str], optional): 패턴 매칭 시 제외할 가격 접미사 목록.
            output_prefix (str | None, optional): 모든 신규 출력 컬럼명 앞에 부착할 선택 접두사.
        """
        super().__init__(task_name=task_name)
        self.source_price: str = source_price
        self.benchmark_price: str | None = benchmark_price
        self.exclude_price_suffixes: tuple[str, ...] = tuple(exclude_price_suffixes)
        self.return_lookback_days: list[int] = list(return_lookback_days)
        self.moving_average_ratios: tuple[WindowPairConfig, ...] = tuple(moving_average_ratios)
        self.risk_adjusted_window_days: int = risk_adjusted_window_days
        self.output_prefix: str | None = output_prefix

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """대상 종가 컬럼을 기반으로 추세·모멘텀 파생 피처를 일괄 산출한다.

        Args:
            df (pd.DataFrame): 정제가 완료된 입력 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 추세·모멘텀 파생 피처가 추가된 데이터프레임.

        Raises:
            RequiredColumnNotFoundError: 매칭되는 가격 컬럼이 존재하지 않는 경우.
            FeatureCalculationExecutionError: 피처 연산 중 오류가 발생한 경우.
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

            # 2. 벤치마크 시계열 수익률·이동평균 비율 사전 캐싱 (자산별 중복 연산 방지)
            benchmark_cache = self._build_benchmark_cache(processed_dataframe)

            # 3. 대상 종가별 초과 모멘텀·MA 이격 비율·위험조정 수익률 계산 (단편화 방지 dict 수집)
            for price_col in target_price_columns:
                asset_features = self._compute_asset_trend_features(
                    raw_price_series=processed_dataframe[price_col],
                    price_col=price_col,
                    benchmark_cache=benchmark_cache,
                )
                new_cols.update(asset_features)

            # 4. 신규 피처 컬럼 단일 결합 반환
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
                message=f"[{self.task_name}] 추세/모멘텀 피처 연산 중 예기치 않은 시스템 예외가 발생했습니다.",
                feature_name="trend_momentum_all",
                task_name=self.task_name,
                original_exception=unexpected_err,
            ) from unexpected_err

    def _build_benchmark_cache(self, df: pd.DataFrame) -> _BenchmarkTrendCache | None:
        """벤치마크 가격 시계열의 일간·다기간 수익률과 이동평균 비율을 사전 계산한다."""
        # 1. 벤치마크 컬럼 존재 및 유효 양수 가격 존재 여부 확인
        bench_col = self.benchmark_price
        if not bench_col or bench_col not in df.columns:
            return None

        bench_clean = self._sanitize_positive_series(df[bench_col], ffill=True)
        if bench_clean.isna().all():
            return None

        # 2. 벤치마크 일간 수익률, 다기간 수익률, 이동평균 비율 캐시 구성
        bench_log_series = np.log(bench_clean)
        bench_daily_ret = bench_log_series - bench_log_series.shift(1)
        bench_period_rets = {
            lb: bench_log_series - bench_log_series.shift(lb)
            for lb in self.return_lookback_days
        }
        bench_ma_ratios = {
            (ma_pair.short_window_days, ma_pair.long_window_days): (
                bench_clean.rolling(window=ma_pair.short_window_days).mean()
                / bench_clean.rolling(window=ma_pair.long_window_days).mean()
            )
            - 1.0
            for ma_pair in self.moving_average_ratios
        }
        return _BenchmarkTrendCache(
            daily_ret=bench_daily_ret,
            period_rets=bench_period_rets,
            ma_ratios=bench_ma_ratios,
        )

    def _compute_asset_trend_features(
        self,
        raw_price_series: pd.Series,
        price_col: str,
        benchmark_cache: _BenchmarkTrendCache | None,
    ) -> dict[str, pd.Series]:
        """단일 자산 가격 시계열에서 모멘텀·이동평균 이격·위험조정 수익률 피처를 산출한다."""
        # 1. 양수 정제 및 전체 결측 시계열 조기 스킵
        price_series = self._sanitize_positive_series(raw_price_series, ffill=True)
        if price_series.isna().all():
            return {}

        asset_prefix = self._resolve_feature_prefix(price_col, self.benchmark_price)
        use_benchmark = benchmark_cache is not None and asset_prefix != ""
        prefix = f"{self._resolve_output_prefix(self.output_prefix)}{asset_prefix}"
        log_price_series = np.log(price_series)
        asset_daily_ret = log_price_series - log_price_series.shift(1)
        asset_cols: dict[str, pd.Series] = {}

        # 2. 변동성 표준화 시장 초과(또는 절대) 모멘텀 산출
        for lookback_days in self.return_lookback_days:
            asset_ret = log_price_series - log_price_series.shift(lookback_days)
            if use_benchmark:
                assert benchmark_cache is not None
                period_ret = asset_ret - benchmark_cache.period_rets[lookback_days]
                daily_ret = asset_daily_ret - benchmark_cache.daily_ret
            else:
                period_ret = asset_ret
                daily_ret = asset_daily_ret

            if lookback_days < 2:
                scaled_feature = period_ret
            else:
                rolling_vol = daily_ret.rolling(window=lookback_days).std() * np.sqrt(lookback_days)
                scaled_feature = period_ret / rolling_vol.replace(0, np.nan).clip(lower=1e-4)

            asset_cols[f"{prefix}return_lag_{lookback_days}d"] = scaled_feature.clip(-4.0, 4.0)

        # 3. 시장 초과 상대(또는 절대) 이동평균 이격 비율 산출
        for ma_pair in self.moving_average_ratios:
            short_days = ma_pair.short_window_days
            long_days = ma_pair.long_window_days
            asset_ma_ratio = (
                price_series.rolling(window=short_days).mean()
                / price_series.rolling(window=long_days).mean()
            ) - 1.0
            ma_feature_name = f"{prefix}ma_ratio_{short_days}_{long_days}"
            if use_benchmark:
                assert benchmark_cache is not None
                asset_cols[ma_feature_name] = asset_ma_ratio - benchmark_cache.ma_ratios[(short_days, long_days)]
            else:
                asset_cols[ma_feature_name] = asset_ma_ratio

        # 4. 위험 조정 모멘텀 산출 (극소 분산 수치 폭발 방지를 위한 하한 클립 적용)
        rolling_volatility = asset_daily_ret.rolling(window=self.risk_adjusted_window_days).std()
        period_log_return = log_price_series - log_price_series.shift(self.risk_adjusted_window_days)
        asset_cols[f"{prefix}risk_adjusted_return_{self.risk_adjusted_window_days}d"] = (
            period_log_return / rolling_volatility.replace(0, np.nan).clip(lower=1e-4)
        )
        return asset_cols


# ==============================================================================
# Internal Helper Types
# ==============================================================================
class _BenchmarkTrendCache(NamedTuple):
    """벤치마크 기준 수익률 및 이동평균 비율 사전 계산 캐시."""

    daily_ret: pd.Series
    period_rets: dict[int, pd.Series]
    ma_ratios: dict[tuple[int, int], pd.Series]
