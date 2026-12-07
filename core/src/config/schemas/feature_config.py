"""피처 엔지니어링 도메인(configs/feature.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from src.config.schemas._validators import validate_non_empty_unique_strings
from src.config.schemas.base import BaseConfig


# ==============================================================================
# Public API Classes
# ==============================================================================
class TargetFeatureConfig(BaseConfig):
    """학습 전용 예측 타겟(Label) 생성 정책 스키마.

    미래 구간 수익률을 산출하므로 추론(Inference) 경로와 격리 관리한다.

    Attributes:
        enabled (bool): 타겟 생성 활성화 여부.
        source_price (str): 타겟 산출 기준 가격 컬럼명.
        target_name (str): 생성될 타겟 컬럼명.
        forecast_horizon_days (int): 미래 예측 기간(거래일).
        use_adaptive_standardization (bool): 변동성 레짐 적응형 표준화 적용 여부.
        regime_window_days (int): 적응형 표준화 레짐 윈도우(거래일).
        clamp_sigma (float): 극단치 시그마 클램핑 상하한.
    """

    enabled: bool = True
    source_price: str = Field(min_length=1)
    target_name: str = Field(min_length=1)
    forecast_horizon_days: int = Field(ge=1)
    use_adaptive_standardization: bool = True
    regime_window_days: int = Field(ge=2)
    clamp_sigma: float = Field(gt=0.0)


class WindowPairConfig(BaseConfig):
    """단기·장기 이동 윈도우 쌍 스키마.

    Attributes:
        short_window_days (int): 단기 윈도우 크기(거래일).
        long_window_days (int): 장기 윈도우 크기(거래일).
    """

    short_window_days: int = Field(ge=1)
    long_window_days: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_window_order(self) -> Self:
        """단기 윈도우가 장기 윈도우보다 작음을 검증한다."""
        # 1. short < long 불변식 확인
        if self.short_window_days >= self.long_window_days:
            raise ValueError(
                f"short_window_days({self.short_window_days})는 "
                f"long_window_days({self.long_window_days})보다 작아야 합니다."
            )
        return self


class TrendMomentumParamsConfig(BaseConfig):
    """중기 추세 및 모멘텀 피처 파라미터 스키마.

    Attributes:
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
        source_price (str): 대상 가격 컬럼 접미사 또는 컬럼명.
        benchmark_price (str | None): 초과 수익률 산출 기준 벤치마크 가격 컬럼명.
        exclude_price_suffixes (list[str]): 패턴 매칭 시 제외할 가격 컬럼 접미사 목록.
        return_lookback_days (list[int]): 수익률 산출 룩백 기간 목록.
        moving_average_ratios (list[WindowPairConfig]): 이동평균 비율 윈도우 쌍 목록.
        risk_adjusted_window_days (int): 리스크 조정 모멘텀 윈도우(거래일).
    """

    output_prefix: str | None = Field(default=None, min_length=1)
    source_price: str = Field(min_length=1)
    benchmark_price: str | None = Field(default="kis_kospi_daily_close", min_length=1)
    exclude_price_suffixes: list[str] = Field(default_factory=lambda: ["_prev_close"])
    return_lookback_days: list[int] = Field(min_length=1)
    moving_average_ratios: list[WindowPairConfig] = Field(min_length=1)
    risk_adjusted_window_days: int = Field(ge=2)

    @model_validator(mode="after")
    def _validate_lookbacks(self) -> Self:
        """제외 접미사 공백·중복, 수익률 룩백 양수·중복, 이동평균 쌍 중복 없음을 검증한다."""
        # 1. 제외 가격 접미사 공백·중복 차단
        validate_non_empty_unique_strings(self.exclude_price_suffixes, "exclude_price_suffixes")

        # 2. 수익률 룩백 양수 및 중복 검증
        _validate_unique_min_days(self.return_lookback_days, "return_lookback_days", min_days=1)

        # 3. moving_average_ratios (short, long) 중복 쌍 차단
        pairs = [(pair.short_window_days, pair.long_window_days) for pair in self.moving_average_ratios]
        if len(set(pairs)) != len(pairs):
            raise ValueError(f"moving_average_ratios에 중복된 윈도우 쌍이 존재합니다: {pairs}")
        return self


class VolatilityRiskParamsConfig(BaseConfig):
    """변동성 및 리스크 레짐 피처 파라미터 스키마.

    Attributes:
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
        source_price (str): 대상 가격 컬럼 접미사 또는 컬럼명.
        benchmark_price (str | None): 무접두사 대표 피처 출력 기준 벤치마크 가격 컬럼명.
        exclude_price_suffixes (list[str]): 패턴 매칭 시 제외할 가격 컬럼 접미사 목록.
        volatility_lookback_days (list[int]): 변동성 산출 룩백 기간 목록.
        volatility_regime_windows (WindowPairConfig): 장·단기 변동성 레짐 윈도우 쌍.
        higher_moments_window_days (int): 왜도·첨도 등 고차 적률 윈도우(거래일).
        price_range_window_days (int): 가격 변동폭 산출 윈도우(거래일).
    """

    output_prefix: str | None = Field(default=None, min_length=1)
    source_price: str = Field(min_length=1)
    benchmark_price: str | None = Field(default="kis_kospi_daily_close", min_length=1)
    exclude_price_suffixes: list[str] = Field(default_factory=lambda: ["_prev_close"])
    volatility_lookback_days: list[int] = Field(min_length=1)
    volatility_regime_windows: WindowPairConfig
    higher_moments_window_days: int = Field(ge=4)
    price_range_window_days: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_lookbacks(self) -> Self:
        """제외 접미사 공백·중복 및 변동성 산출 윈도우 최소 기간(>=2)·중복 없음을 검증한다."""
        # 1. 제외 가격 접미사 공백·중복 차단
        validate_non_empty_unique_strings(self.exclude_price_suffixes, "exclude_price_suffixes")

        # 2. 변동성 룩백 기간 최소 2거래일 이상 및 중복 검증
        _validate_unique_min_days(self.volatility_lookback_days, "volatility_lookback_days", min_days=2)

        # 3. 변동성 레짐 단기 윈도우 최소 2거래일 이상 검증 (표본 표준편차 산출 보장)
        if self.volatility_regime_windows.short_window_days < 2:
            raise ValueError(
                "volatility_regime_windows.short_window_days는 표본 표준편차 산출을 위해 2 이상이어야 합니다: "
                f"{self.volatility_regime_windows.short_window_days}"
            )
        return self


class UsTreasurySpreadConfig(BaseConfig):
    """미국 장단기 국채 금리 스프레드 파라미터 스키마.

    Attributes:
        ten_year_yield (str): 미국 10년물 국채 금리 컬럼명.
        two_year_yield (str): 미국 2년물 국채 금리 컬럼명.
        change_lookback_days (int): 스프레드 변화율 룩백 기간(거래일).
    """

    ten_year_yield: str = Field(min_length=1)
    two_year_yield: str = Field(min_length=1)
    change_lookback_days: int = Field(ge=1)


class UsKrRateDifferenceConfig(BaseConfig):
    """한미 기준금리 격차 파라미터 스키마.

    Attributes:
        korea_base_rate (str): 한국 기준금리 컬럼명.
        us_base_rate (str): 미국 기준금리 컬럼명.
        momentum_window_days (int): 금리차 모멘텀 윈도우(거래일).
    """

    korea_base_rate: str = Field(min_length=1)
    us_base_rate: str = Field(min_length=1)
    momentum_window_days: int = Field(ge=1)


class UsKrMarketLagConfig(BaseConfig):
    """미국·한국 증시 시차 전이 피처 파라미터 스키마.

    Attributes:
        us_equity (str): 미국 주가지수 종가 컬럼명.
        korea_equity (str): 한국 주가지수 종가 컬럼명.
        time_lag_days (int): 시차(거래일).
    """

    us_equity: str = Field(min_length=1)
    korea_equity: str = Field(min_length=1)
    time_lag_days: int = Field(ge=1)


class CoinEquityCorrelationConfig(BaseConfig):
    """가상자산·증시 상관관계 피처 파라미터 스키마.

    Attributes:
        coin_price (str): 가상자산 종가 컬럼명.
        equity_price (str): 주가지수 종가 컬럼명.
        correlation_window_days (int): 롤링 상관계수 윈도우(거래일).
    """

    coin_price: str = Field(min_length=1)
    equity_price: str = Field(min_length=1)
    correlation_window_days: int = Field(ge=2)


class MacroCrossAssetParamsConfig(BaseConfig):
    """매크로 및 교차 자산 피처 파라미터 묶음 스키마.

    각 하위 서브 피처 블록은 개별적으로 생략(None) 가능하며, 최소 1개 이상 지정해야 한다.

    Attributes:
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
        us_treasury_spread (UsTreasurySpreadConfig | None): 미국 장단기 금리 스프레드 설정.
        us_kr_rate_difference (UsKrRateDifferenceConfig | None): 한미 금리차 설정.
        us_kr_market_lag (UsKrMarketLagConfig | None): 한미 증시 시차 전이 설정.
        coin_equity_correlation (CoinEquityCorrelationConfig | None): 크립토-증시 상관관계 설정.
    """

    output_prefix: str | None = Field(default=None, min_length=1)
    us_treasury_spread: UsTreasurySpreadConfig | None = None
    us_kr_rate_difference: UsKrRateDifferenceConfig | None = None
    us_kr_market_lag: UsKrMarketLagConfig | None = None
    coin_equity_correlation: CoinEquityCorrelationConfig | None = None

    @model_validator(mode="after")
    def _validate_at_least_one_block(self) -> Self:
        """하위 매크로 피처 블록이 최소 1개 이상 설정되었는지 검증한다."""
        # 1. 모든 서브 피처 블록이 비어 있는 무의미한 구성 차단
        if not any(
            (
                self.us_treasury_spread,
                self.us_kr_rate_difference,
                self.us_kr_market_lag,
                self.coin_equity_correlation,
            )
        ):
            raise ValueError("MacroCrossAsset은 최소 1개 이상의 하위 피처 블록이 필요합니다.")
        return self


class FuturesBasisConfig(BaseConfig):
    """선물-현물 베이시스 파라미터 스키마.

    Attributes:
        futures_price (str): 선물 가격 컬럼명.
        spot_price (str): 현물 가격 컬럼명.
        zscore_window_days (int): 베이시스 국소 Z-Score 롤링 윈도우(거래일).
    """

    futures_price: str = Field(min_length=1)
    spot_price: str = Field(min_length=1)
    zscore_window_days: int = Field(default=20, ge=2)


class FuturesIntradayRangeConfig(BaseConfig):
    """선물 일중 변동폭 파라미터 스키마.

    Attributes:
        high_price (str): 선물 고가 컬럼명.
        low_price (str): 선물 저가 컬럼명.
        open_price (str): 선물 시가 컬럼명.
    """

    high_price: str = Field(min_length=1)
    low_price: str = Field(min_length=1)
    open_price: str = Field(min_length=1)


class VolumeValueAnomalyConfig(BaseConfig):
    """거래량·거래대금 이상치 피처 파라미터 스키마.

    Attributes:
        equity_volume (str): 주식 지수 거래량 컬럼명.
        coin_value (str | None): 선택적 가상자산 거래대금 컬럼명.
        anomaly_window_days (int): 이상치 탐지 롤링 윈도우(거래일).
    """

    equity_volume: str = Field(min_length=1)
    coin_value: str | None = Field(default=None, min_length=1)
    anomaly_window_days: int = Field(ge=2)


class DerivativesVolumeParamsConfig(BaseConfig):
    """파생상품 및 거래량 피처 파라미터 묶음 스키마.

    각 하위 서브 피처 블록은 개별적으로 생략(None) 가능하며, 최소 1개 이상 지정해야 한다.

    Attributes:
        output_prefix (str | None): 다중 인스턴스 출력 컬럼 충돌 방지용 선택 접두사.
        futures_basis (FuturesBasisConfig | None): 선물-현물 베이시스 설정.
        futures_intraday_range (FuturesIntradayRangeConfig | None): 선물 일중 변동폭 설정.
        volume_and_value_anomaly (VolumeValueAnomalyConfig | None): 거래량·거래대금 이상치 설정.
    """

    output_prefix: str | None = Field(default=None, min_length=1)
    futures_basis: FuturesBasisConfig | None = None
    futures_intraday_range: FuturesIntradayRangeConfig | None = None
    volume_and_value_anomaly: VolumeValueAnomalyConfig | None = None

    @model_validator(mode="after")
    def _validate_at_least_one_block(self) -> Self:
        """하위 파생·거래량 피처 블록이 최소 1개 이상 설정되었는지 검증한다."""
        # 1. 모든 서브 피처 블록이 비어 있는 무의미한 구성 차단
        if not any(
            (
                self.futures_basis,
                self.futures_intraday_range,
                self.volume_and_value_anomaly,
            )
        ):
            raise ValueError("DerivativesVolume은 최소 1개 이상의 하위 피처 블록이 필요합니다.")
        return self


class CalendarSeasonalityParamsConfig(BaseConfig):
    """계절성 및 달력 피처 파라미터 스키마.

    Attributes:
        enable_cyclical_month_encoding (bool): 월별 사인/코사인 주기 인코딩 활성화 여부.
        period_end_threshold_days (int): 월말/분기말 판정 기준 일수.
    """

    enable_cyclical_month_encoding: bool = True
    period_end_threshold_days: int = Field(ge=1, le=15)


class _BaseFeatureTaskConfig(BaseConfig):
    """모든 파생 피처 태스크 스키마가 공유하는 공통 베이스 모델.

    Attributes:
        task_name (str): Discriminated Union 태스크 판별자.
        id (str | None): 동일 task_name 다중 인스턴스 구분용 고유 식별자.
        enabled (bool): 태스크 활성화 여부.
    """

    task_name: str
    id: str | None = Field(default=None, min_length=1)
    enabled: bool = True

    @property
    def resolved_id(self) -> str:
        """명시적 id가 없으면 task_name을 기본 고유 식별자로 반환한다.

        Returns:
            str: 태스크 고유 식별자.
        """
        # 1. 명시적 id 우선, 미지정 시 task_name으로 폴백
        return self.id or self.task_name

    def required_lookback(self) -> int:
        """이 피처 태스크가 요구하는 최소 과거 룩백 거래일 수를 반환한다.

        Returns:
            int: 최소 과거 룩백 거래일 수 (기본값 0).
        """
        # 1. 룩백 불필요 태스크 기본값 반환
        return 0


class TrendMomentumTaskConfig(_BaseFeatureTaskConfig):
    """TrendMomentum 피처 태스크 스키마.

    Attributes:
        task_name (Literal["TrendMomentum"]): Discriminated Union 태스크 판별자.
        id (str | None): 선택적 태스크 고유 식별자.
        enabled (bool): 태스크 활성화 여부.
        params (TrendMomentumParamsConfig): 중기 추세·모멘텀 파라미터.
    """

    task_name: Literal["TrendMomentum"]
    params: TrendMomentumParamsConfig

    def required_lookback(self) -> int:
        """수익률(W+1)·이동평균(long)·위험조정 모멘텀(W+1) 산출에 필요한 최소 행 수를 반환한다.

        Returns:
            int: TrendMomentum 최소 과거 룩백 행 수.
        """
        # 1. 일별 로그 수익률(shift 1)과 윈도우를 결합한 실제 최소 필요 행 수 중 최댓값 산출
        return max(
            *(w + 1 for w in self.params.return_lookback_days),
            *(pair.long_window_days for pair in self.params.moving_average_ratios),
            self.params.risk_adjusted_window_days + 1,
        )


class VolatilityRiskTaskConfig(_BaseFeatureTaskConfig):
    """VolatilityRisk 피처 태스크 스키마.

    Attributes:
        task_name (Literal["VolatilityRisk"]): Discriminated Union 태스크 판별자.
        id (str | None): 선택적 태스크 고유 식별자.
        enabled (bool): 태스크 활성화 여부.
        params (VolatilityRiskParamsConfig): 변동성·리스크 레짐 파라미터.
    """

    task_name: Literal["VolatilityRisk"]
    params: VolatilityRiskParamsConfig

    def required_lookback(self) -> int:
        """변동성·레짐·고차적률(W+1) 및 이중 롤링 norm_atr(2W-1) 최소 필요 행 수를 반환한다.

        Returns:
            int: VolatilityRisk 최소 과거 룩백 행 수.
        """
        # 1. 일별 수익률 기반 윈도우(W+1)와 이중 롤링 가격범위(2W-1) 중 최댓값 산출
        return max(
            *(w + 1 for w in self.params.volatility_lookback_days),
            self.params.volatility_regime_windows.long_window_days + 1,
            self.params.higher_moments_window_days + 1,
            2 * self.params.price_range_window_days - 1,
        )


class MacroCrossAssetTaskConfig(_BaseFeatureTaskConfig):
    """MacroCrossAsset 피처 태스크 스키마.

    Attributes:
        task_name (Literal["MacroCrossAsset"]): Discriminated Union 태스크 판별자.
        id (str | None): 선택적 태스크 고유 식별자.
        enabled (bool): 태스크 활성화 여부.
        params (MacroCrossAssetParamsConfig): 매크로·교차 자산 파라미터.
    """

    task_name: Literal["MacroCrossAsset"]
    params: MacroCrossAssetParamsConfig

    def required_lookback(self) -> int:
        """활성화된 매크로·교차 자산 서브 블록의 실제 최소 필요 행 수 중 최댓값을 반환한다.

        Returns:
            int: MacroCrossAsset 최소 과거 룩백 행 수.
        """
        # 1. None이 아닌 활성 서브 블록별 shift·수익률 차분을 반영한 필요 행 수 수집
        windows: list[int] = []
        if self.params.us_treasury_spread is not None:
            windows.append(self.params.us_treasury_spread.change_lookback_days + 1)
        if self.params.us_kr_rate_difference is not None:
            windows.append(self.params.us_kr_rate_difference.momentum_window_days + 1)
        if self.params.us_kr_market_lag is not None:
            windows.append(self.params.us_kr_market_lag.time_lag_days + 2)
        if self.params.coin_equity_correlation is not None:
            windows.append(self.params.coin_equity_correlation.correlation_window_days + 1)
        return max(windows, default=0)


class DerivativesVolumeTaskConfig(_BaseFeatureTaskConfig):
    """DerivativesVolume 피처 태스크 스키마.

    Attributes:
        task_name (Literal["DerivativesVolume"]): Discriminated Union 태스크 판별자.
        id (str | None): 선택적 태스크 고유 식별자.
        enabled (bool): 태스크 활성화 여부.
        params (DerivativesVolumeParamsConfig): 파생상품·거래량 파라미터.
    """

    task_name: Literal["DerivativesVolume"]
    params: DerivativesVolumeParamsConfig

    def required_lookback(self) -> int:
        """활성화된 파생·거래량 서브 블록 롤링 윈도우 중 최댓값을 반환한다.

        Returns:
            int: DerivativesVolume 최소 과거 룩백 거래일 수.
        """
        # 1. 롤링 윈도우를 사용하는 활성 서브 블록에서 최댓값 산출
        windows: list[int] = []
        if self.params.futures_basis is not None:
            windows.append(self.params.futures_basis.zscore_window_days)
        if self.params.volume_and_value_anomaly is not None:
            windows.append(self.params.volume_and_value_anomaly.anomaly_window_days)
        return max(windows, default=0)


class CalendarSeasonalityTaskConfig(_BaseFeatureTaskConfig):
    """CalendarSeasonality 피처 태스크 스키마.

    Attributes:
        task_name (Literal["CalendarSeasonality"]): Discriminated Union 태스크 판별자.
        id (str | None): 선택적 태스크 고유 식별자.
        enabled (bool): 태스크 활성화 여부.
        params (CalendarSeasonalityParamsConfig): 계절성·달력 파라미터.
    """

    task_name: Literal["CalendarSeasonality"]
    params: CalendarSeasonalityParamsConfig


FeatureTaskConfig = Annotated[
    TrendMomentumTaskConfig
    | VolatilityRiskTaskConfig
    | MacroCrossAssetTaskConfig
    | DerivativesVolumeTaskConfig
    | CalendarSeasonalityTaskConfig,
    Field(discriminator="task_name"),
]


class FeatureConfig(BaseConfig):
    """configs/feature.yaml의 feature 섹션에 대응하는 통합 피처 정책 스키마.

    Attributes:
        target (TargetFeatureConfig | None): 단일 학습 전용 예측 타겟 생성 정책 (targets와 상호 배타).
        targets (list[TargetFeatureConfig]): 다중 학습 전용 예측 타겟 생성 정책 목록 (target과 상호 배타).
        features (list[FeatureTaskConfig]): 학습·추론 공용 과거 기반 파생 피처 태스크 시퀀스.
    """

    target: TargetFeatureConfig | None = None
    targets: list[TargetFeatureConfig] = Field(default_factory=list)
    features: list[FeatureTaskConfig] = Field(min_length=1)

    @property
    def resolved_targets(self) -> tuple[TargetFeatureConfig, ...]:
        """단일 target 또는 다중 targets 선언을 일관된 불변 튜플로 정규화해 반환한다.

        Returns:
            tuple[TargetFeatureConfig, ...]: 정규화된 예측 타겟 설정 튜플.
        """
        # 1. 단일 target 존재 시 1-원소 튜플, 다중 targets 존재 시 튜플 변환 반환
        if self.target is not None:
            return (self.target,)
        return tuple(self.targets)

    @model_validator(mode="after")
    def _validate_targets_and_tasks(self) -> Self:
        """target/targets 상호 배타성, target_name 중복, 피처 태스크 resolved_id 중복을 검증한다."""
        # 1. target과 targets 상호 배타 검증 (둘 다 지정 또는 둘 다 비어 있으면 차단)
        has_single_target = self.target is not None
        has_multi_targets = len(self.targets) > 0
        if has_single_target == has_multi_targets:
            raise ValueError(
                "feature 설정은 target(단일) 또는 targets(다중) 중 정확히 하나만 지정해야 합니다."
            )

        # 2. 정규화된 타겟 목록 내 target_name 중복 차단
        seen_targets: set[str] = set()
        dup_targets: list[str] = []
        for target_cfg in self.resolved_targets:
            if target_cfg.target_name in seen_targets:
                dup_targets.append(target_cfg.target_name)
            seen_targets.add(target_cfg.target_name)

        if dup_targets:
            raise ValueError(f"중복된 타겟 컬럼명(target_name)이 존재합니다: {sorted(set(dup_targets))}")

        # 3. 피처 태스크 시퀀스 내 resolved_id 중복 차단
        seen_ids: set[str] = set()
        duplicate_ids: list[str] = []
        for task in self.features:
            task_id = task.resolved_id
            if task_id in seen_ids:
                duplicate_ids.append(task_id)
            seen_ids.add(task_id)

        if duplicate_ids:
            raise ValueError(f"중복된 피처 태스크가 존재합니다: {sorted(set(duplicate_ids))}")
        return self

    def required_min_lookback(self, *, include_target: bool = False) -> int:
        """활성 피처 태스크(및 선택적 타겟)가 요구하는 최소 과거 룩백 거래일 수를 반환한다.

        Args:
            include_target (bool, optional): 학습용 활성 타겟의 적응형 표준화 레짐 윈도우를
                포함할지 여부. 추론 시에는 False(기본값)를 사용한다.

        Returns:
            int: 활성 피처·타겟 룩백 윈도우 중 최댓값 (활성 윈도우가 없으면 0).
        """
        # 1. 활성화된 파생 피처 태스크별 요구 룩백 윈도우 수집
        windows: list[int] = [
            task.required_lookback() for task in self.features if task.enabled
        ]

        # 2. 학습 모드(include_target=True) 시 활성 타겟의 적응형 표준화 윈도우 추가
        if include_target:
            windows.extend(
                target_cfg.regime_window_days
                for target_cfg in self.resolved_targets
                if target_cfg.enabled and target_cfg.use_adaptive_standardization
            )

        return max(windows, default=0)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_unique_min_days(days: list[int], field_name: str, *, min_days: int) -> None:
    """룩백 거래일 목록의 모든 원소가 최소 기간 이상이며 중복이 없음을 검증한다."""
    # 1. 최소 기간 조건 확인
    if any(day < min_days for day in days):
        raise ValueError(f"{field_name}의 모든 값은 {min_days} 이상이어야 합니다: {days}")

    # 2. 중복 값 차단
    if len(set(days)) != len(days):
        raise ValueError(f"{field_name}에 중복된 기간이 존재합니다: {days}")
