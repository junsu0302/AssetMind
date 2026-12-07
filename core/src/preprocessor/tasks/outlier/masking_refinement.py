"""이상치 진단 마스크 좌표를 결측 격리한 뒤 인과적 전방 복원(ffill + 0.0 마감)까지 완결하는 정제 전략 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks.outlier.abstract_refinement import AbstractOutlierRefinement


# ==============================================================================
# Public API Classes
# ==============================================================================
class MaskingRefinement(AbstractOutlierRefinement):
    """진단 마스크가 지목한 이상치를 NaN 격리 후 미래 참조 없는 전방 복원으로 완결하는 전략 클래스."""

    def refine(self, df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
        """이상치 마스크 좌표를 격리한 뒤 인과적 전방 복원(ffill + 수치형 0.0 마감)으로 정제한다.

        Args:
            df (pd.DataFrame): 1차 보간이 완료된 시계열 가격 데이터프레임.
            mask (pd.DataFrame): df와 동일한 축의 이상치 불리언 마스크 데이터프레임.

        Returns:
            pd.DataFrame: 이상치가 인과적으로 복원되어 NaN 없이 완결된 시계열 데이터프레임 복사본.
        """
        # 1. 원본 보호 복사 후 수치형 컬럼의 이상치 좌표를 NaN으로 격리
        refined_df = df.copy()
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        if numeric_columns.empty:
            return refined_df

        numeric_mask = mask[numeric_columns].fillna(False).astype(bool)
        masked_numeric = refined_df[numeric_columns].mask(numeric_mask, np.nan)

        # 2. 미래 데이터 누수를 차단하는 단방향 전방 복원(ffill) 후 선행 결측만 0.0으로 마감
        refined_df[numeric_columns] = masked_numeric.ffill(axis=0).fillna(0.0)
        return refined_df
