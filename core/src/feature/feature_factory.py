"""피처 도메인 설정(FeatureConfig)으로부터 활성 피처 태스크 체인을 조립하는 함수형 팩토리."""

from collections.abc import Callable
from typing import Any

from src.config.schemas.feature_config import (
    CalendarSeasonalityTaskConfig,
    DerivativesVolumeTaskConfig,
    FeatureConfig,
    MacroCrossAssetTaskConfig,
    TargetFeatureConfig,
    TrendMomentumTaskConfig,
    VolatilityRiskTaskConfig,
)
from src.exceptions import FeatureError, FeatureInitializationError
from src.feature.tasks.abstract_feature import AbstractFeature
from src.feature.tasks.calendar_seasonality import CalendarSeasonality
from src.feature.tasks.derivatives_volume import DerivativesVolume
from src.feature.tasks.macro_cross_asset import MacroCrossAsset
from src.feature.tasks.target_feature import TargetFeature
from src.feature.tasks.trend_momentum import TrendMomentum
from src.feature.tasks.volatility_risk import VolatilityRisk

# ==============================================================================
# Constants & Configuration
# ==============================================================================
FeatureTaskBuilder = Callable[[Any], AbstractFeature]  # 피처 태스크 설정 → 인스턴스 빌더 계약 타입 별칭


# ==============================================================================
# Public API Functions
# ==============================================================================
def create_feature_tasks(
    feature_config: FeatureConfig,
    include_target: bool = False,
) -> list[AbstractFeature]:
    """FeatureConfig에서 활성화된 피처 태스크 체인을 조립해 반환한다.

    Args:
        feature_config (FeatureConfig): 스키마 검증이 완료된 피처 도메인 설정.
        include_target (bool, optional): 학습용 미래 타겟 생성 태스크 포함 여부.
            추론 시 미래 누수를 막기 위해 기본값은 False다.

    Returns:
        list[AbstractFeature]: 순차 실행할 활성 피처 태스크 인스턴스 목록.

    Raises:
        FeatureInitializationError: 지원하지 않는 태스크이거나 활성 태스크가 없거나
            태스크 조립 중 오류가 발생한 경우.
    """
    try:
        # 1. 학습 모드(include_target=True) 시 활성 예측 타겟 태스크 선행 조립
        tasks: list[AbstractFeature] = []
        if include_target:
            for target_cfg in feature_config.resolved_targets:
                if target_cfg.enabled:
                    tasks.append(_build_target_feature(target_cfg))

        # 2. 활성화된 과거 기반 파생 피처 태스크를 명시 타입 빌더로 순차 조립
        for task_cfg in feature_config.features:
            if not task_cfg.enabled:
                continue
            builder = _FEATURE_TASK_BUILDERS.get(task_cfg.task_name)
            if builder is None:
                raise FeatureInitializationError(
                    message=f"[feature_factory] 지원하지 않는 피처 태스크입니다: {task_cfg.task_name}"
                )
            tasks.append(builder(task_cfg))

        # 3. 실행 가능한 활성 태스크 부재 시 조기 실패
        if not tasks:
            raise FeatureInitializationError(
                message="[feature_factory] 활성화된(enabled=True) 피처 태스크가 존재하지 않습니다."
            )
        return tasks
    except FeatureError:
        raise
    except Exception as exc:
        raise FeatureInitializationError(
            message="[feature_factory] 피처 태스크 체인 조립 중 예기치 않은 오류가 발생했습니다.",
            original_exception=exc,
        ) from exc


# ==============================================================================
# Internal Helper Functions & Feature Task Builder Registry
# ==============================================================================
def _build_target_feature(target_cfg: TargetFeatureConfig) -> TargetFeature:
    """TargetFeatureConfig로부터 학습 전용 TargetFeature 인스턴스를 조립한다."""
    # 1. 다중 타겟 구분을 위해 target_name을 포함한 식별자로 타겟 태스크 생성
    return TargetFeature(
        task_name=f"TargetFeature:{target_cfg.target_name}",
        source_price=target_cfg.source_price,
        target_name=target_cfg.target_name,
        forecast_horizon_days=target_cfg.forecast_horizon_days,
        use_adaptive_standardization=target_cfg.use_adaptive_standardization,
        regime_window_days=target_cfg.regime_window_days,
        clamp_sigma=target_cfg.clamp_sigma,
    )


def _build_trend_momentum(task_cfg: TrendMomentumTaskConfig) -> TrendMomentum:
    """TrendMomentumTaskConfig로부터 TrendMomentum 인스턴스를 조립한다."""
    # 1. 불변 파라미터 객체와 선택 접두사를 명시 타입 인자로 전달해 태스크 생성
    params = task_cfg.params
    return TrendMomentum(
        task_name=task_cfg.resolved_id,
        source_price=params.source_price,
        return_lookback_days=params.return_lookback_days,
        moving_average_ratios=params.moving_average_ratios,
        risk_adjusted_window_days=params.risk_adjusted_window_days,
        benchmark_price=params.benchmark_price,
        exclude_price_suffixes=params.exclude_price_suffixes,
        output_prefix=params.output_prefix,
    )


def _build_volatility_risk(task_cfg: VolatilityRiskTaskConfig) -> VolatilityRisk:
    """VolatilityRiskTaskConfig로부터 VolatilityRisk 인스턴스를 조립한다."""
    # 1. 불변 파라미터 객체와 선택 접두사를 명시 타입 인자로 전달해 태스크 생성
    params = task_cfg.params
    return VolatilityRisk(
        task_name=task_cfg.resolved_id,
        source_price=params.source_price,
        volatility_lookback_days=params.volatility_lookback_days,
        volatility_regime_windows=params.volatility_regime_windows,
        higher_moments_window_days=params.higher_moments_window_days,
        price_range_window_days=params.price_range_window_days,
        benchmark_price=params.benchmark_price,
        exclude_price_suffixes=params.exclude_price_suffixes,
        output_prefix=params.output_prefix,
    )


def _build_macro_cross_asset(task_cfg: MacroCrossAssetTaskConfig) -> MacroCrossAsset:
    """MacroCrossAssetTaskConfig로부터 MacroCrossAsset 인스턴스를 조립한다."""
    # 1. 4종 매크로 서브 스키마와 선택 접두사를 직접 주입해 태스크 생성
    params = task_cfg.params
    return MacroCrossAsset(
        task_name=task_cfg.resolved_id,
        us_treasury_spread=params.us_treasury_spread,
        us_kr_rate_difference=params.us_kr_rate_difference,
        us_kr_market_lag=params.us_kr_market_lag,
        coin_equity_correlation=params.coin_equity_correlation,
        output_prefix=params.output_prefix,
    )


def _build_derivatives_volume(task_cfg: DerivativesVolumeTaskConfig) -> DerivativesVolume:
    """DerivativesVolumeTaskConfig로부터 DerivativesVolume 인스턴스를 조립한다."""
    # 1. 3종 파생·거래량 서브 스키마와 선택 접두사를 직접 주입해 태스크 생성
    params = task_cfg.params
    return DerivativesVolume(
        task_name=task_cfg.resolved_id,
        futures_basis=params.futures_basis,
        futures_intraday_range=params.futures_intraday_range,
        volume_and_value_anomaly=params.volume_and_value_anomaly,
        output_prefix=params.output_prefix,
    )


def _build_calendar_seasonality(task_cfg: CalendarSeasonalityTaskConfig) -> CalendarSeasonality:
    """CalendarSeasonalityTaskConfig로부터 CalendarSeasonality 인스턴스를 조립한다."""
    # 1. 달력·계절성 파라미터를 명시 인자로 전달해 태스크 생성
    params = task_cfg.params
    return CalendarSeasonality(
        task_name=task_cfg.resolved_id,
        enable_cyclical_month_encoding=params.enable_cyclical_month_encoding,
        period_end_threshold_days=params.period_end_threshold_days,
    )


_FEATURE_TASK_BUILDERS: dict[str, FeatureTaskBuilder] = {  # task_name → 명시 타입 피처 태스크 빌더 매핑
    "TrendMomentum": _build_trend_momentum,
    "VolatilityRisk": _build_volatility_risk,
    "MacroCrossAsset": _build_macro_cross_asset,
    "DerivativesVolume": _build_derivatives_volume,
    "CalendarSeasonality": _build_calendar_seasonality,
}
