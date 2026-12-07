"""이상치 진단 마스크가 지목한 극단값 좌표만 IQR 상하한 경계(Winsorization)로 수렴시키는 정제 전략 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks._common import compute_iqr_bounds
from src.preprocessor.tasks.outlier.abstract_refinement import AbstractOutlierRefinement


# ==============================================================================
# Public API Classes
# ==============================================================================
class ClippingRefinement(AbstractOutlierRefinement):
    """진단 마스크가 포착한 이상치 좌표만 사분위 상하한선으로 치환 정제하는 전략 클래스."""

    def __init__(self, multiplier: float = 1.5) -> None:
        """IQR 임계 경계 배수를 초기화한다.

        Args:
            multiplier (float, optional): IQR 상하한 확장 배수. 기본값 1.5.
        """
        # 1. 클리핑 배수 파라미터 바인딩
        self._multiplier: float = multiplier

    def refine(self, df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
        """이상치 마스크가 True인 수치 좌표만 IQR 상하한선으로 선택 클리핑해 반환한다.

        Args:
            df (pd.DataFrame): 1차 보간이 완료된 시계열 가격 데이터프레임.
            mask (pd.DataFrame): df와 동일한 축의 이상치 불리언 마스크 데이터프레임.

        Returns:
            pd.DataFrame: 정상 좌표는 보존하고 마스크된 이상치만 상하한으로 수렴한 복사본.
        """
        # 1. 원본 보호 복사 후 수치형 컬럼의 공용 IQR 상하한 경계 산출
        refined_df = df.copy()
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        if numeric_columns.empty:
            return refined_df

        numeric_df = df[numeric_columns]
        lower_bound, upper_bound = compute_iqr_bounds(numeric_df, self._multiplier)

        # 2. 진단 마스크가 True인 좌표에만 상하한 클리핑을 선택 적용 (탐지기별 결과 보존)
        numeric_mask = mask[numeric_columns].fillna(False).astype(bool)
        numeric_clipped = numeric_df.clip(lower=lower_bound, upper=upper_bound, axis=1)
        refined_df[numeric_columns] = numeric_df.where(~numeric_mask, numeric_clipped)
        return refined_df
