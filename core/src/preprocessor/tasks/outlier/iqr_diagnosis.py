"""사분위간 범위(IQR) 기반으로 자산별 극단 변동성 이상치를 진단하는 전략 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks._common import compute_iqr_bounds
from src.preprocessor.tasks.outlier.abstract_diagnosis import AbstractOutlierDiagnosis


# ==============================================================================
# Public API Classes
# ==============================================================================
class IqrDiagnosis(AbstractOutlierDiagnosis):
    """사분위수 상하한 임계 경계선으로 개별 자산별 이상치 좌표를 마스킹하는 진단 클래스."""

    def __init__(self, multiplier: float = 1.5) -> None:
        """IQR 상하한 확장 배수 파라미터를 초기화한다.

        Args:
            multiplier (float, optional): 사분위간 범위(IQR) 확장 배수. 기본값 1.5.
        """
        # 1. IQR 임계 배수 바인딩
        self._multiplier: float = multiplier

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """공용 IQR 경계선을 기반으로 상하한 이탈 좌표를 불리언 마스크로 반환한다.

        Args:
            df (pd.DataFrame): 1차 보간이 완료된 금융 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 원본 행렬과 인덱스·컬럼이 1:1 일치하는 bool 마스크 데이터프레임.
        """
        # 1. 기본 False 마스크 초기화 및 수치형 컬럼 선별
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        outlier_mask = pd.DataFrame(False, index=df.index, columns=df.columns, dtype=bool)
        if numeric_columns.empty:
            return outlier_mask

        # 2. 공용 IQR 상하한 경계 산출 후 경계 이탈 좌표 마스킹
        numeric_df = df[numeric_columns]
        lower_bound, upper_bound = compute_iqr_bounds(numeric_df, self._multiplier)
        outlier_mask[numeric_columns] = (numeric_df < lower_bound) | (numeric_df > upper_bound)
        return outlier_mask
