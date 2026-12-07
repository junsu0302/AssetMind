"""최근 로그 수익률 평균 드리프트 기반 복리 외삽으로 단기 결측치를 보간하는 전략 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks.missing_value.abstract_imputer import (
    AbstractImputer,
    compute_consecutive_nan_counts,
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class LogReturnImputer(AbstractImputer):
    """최근 역사적 로그 수익률 추세를 기반으로 단기 결측치를 복리 외삽 보간하는 전략 클래스."""

    def _impute_numeric(self, imputed_df: pd.DataFrame, numeric_assets: list[str]) -> None:
        """수치형 대상 자산 컬럼을 로그 수익률 드리프트 복리 외삽으로 보간한다."""
        # 1. 양수 가격 구간에 한해 평균 로그 수익률 드리프트 산출
        num_target_df = imputed_df[numeric_assets]
        safe_positive_df = num_target_df.where(num_target_df > 0.0)
        log_returns = np.log(safe_positive_df / safe_positive_df.shift(1))
        mean_drifts = (
            log_returns.replace([np.inf, -np.inf], np.nan)
            .mean(axis=0, skipna=True)
            .fillna(0.0)
        )

        # 2. 전 관측치가 양수인 가격 컬럼에만 복리 외삽을 적용하고 음수·0 허용 컬럼은 LOCF로 안전 폴백
        consecutive_nan_counts = compute_consecutive_nan_counts(num_target_df)
        base_locf = num_target_df.ffill(axis=0).bfill(axis=0)
        strictly_positive_cols = ~(num_target_df <= 0.0).any(axis=0)
        effective_drifts = mean_drifts.where(strictly_positive_cols, 0.0)
        exponents = np.clip(consecutive_nan_counts.mul(effective_drifts, axis=1), -20.0, 20.0)
        extrapolated = base_locf * np.exp(exponents)
        imputed_df[numeric_assets] = num_target_df.where(num_target_df.notna(), extrapolated)
