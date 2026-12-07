"""직전값 유지(LOCF) 기법으로 단기 결측치를 벡터화 보간하는 전략 모듈."""

import pandas as pd

from src.preprocessor.tasks.missing_value.abstract_imputer import AbstractImputer


# ==============================================================================
# Public API Classes
# ==============================================================================
class LocfImputer(AbstractImputer):
    """직전값 유지(LOCF) 기반으로 단기 자산 결측치를 벡터화 대치하는 전략 클래스."""

    def _impute_numeric(self, imputed_df: pd.DataFrame, numeric_assets: list[str]) -> None:
        """수치형 대상 자산 컬럼을 미래 누수 없는 인과적 전방향 채우기(ffill)로 보간한다."""
        # 1. 수치형 대상 자산에 인과적 ffill만 적용 (선행 결측은 NaN 유지)
        imputed_df[numeric_assets] = imputed_df[numeric_assets].ffill(axis=0)
