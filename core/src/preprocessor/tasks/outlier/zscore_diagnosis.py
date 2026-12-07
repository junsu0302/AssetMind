"""표준화 점수(Z-Score) 기반으로 단기 변동성 임계치를 이탈한 이상치 좌표를 진단하는 전략 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks._common import HIDDEN_ZERO_EPSILON
from src.preprocessor.tasks.outlier.abstract_diagnosis import AbstractOutlierDiagnosis


# ==============================================================================
# Public API Classes
# ==============================================================================
class ZScoreDiagnosis(AbstractOutlierDiagnosis):
    """float64 정밀도 Z-Score와 극소 분산 가드로 이상치 좌표를 마스킹하는 진단 클래스."""

    def __init__(self, threshold: float = 3.0) -> None:
        """Z-Score 표준편차 임계 배수 파라미터를 초기화한다.

        Args:
            threshold (float, optional): 정상 범주 상한 표준편차 배수. 기본값 3.0.
        """
        # 1. Z-Score 임계 배수 바인딩
        self._threshold: float = threshold

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """float64 승격 표준화 점수 연산으로 이상치 불리언 마스크를 생성한다.

        상수 시계열(float32 반올림 오차 또는 초대규모 스케일 포함)의 극소 분산 오탐을
        표준편차·범위 동시 임계치로 차단한다.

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

        # 2. float64 승격·무한대 사전 분리 후 평균·표준편차·범위 산출 및 상수/극소 분산 컬럼 가드
        raw_numeric = df[numeric_columns].astype(np.float64)
        inf_mask = np.isinf(raw_numeric)
        numeric_df = raw_numeric.replace([np.inf, -np.inf], np.nan)
        means = numeric_df.mean(axis=0)
        stds = numeric_df.std(axis=0)
        ranges = numeric_df.max(axis=0) - numeric_df.min(axis=0)
        valid_std = stds.where((stds > HIDDEN_ZERO_EPSILON) & (ranges > HIDDEN_ZERO_EPSILON))

        # 3. 안전 Z-Score 절대값 임계치 초과 좌표와 무한대 좌표를 합쳐 이상치 마스킹
        z_scores = (numeric_df - means).div(valid_std, axis=1).abs().fillna(0.0)
        outlier_mask[numeric_columns] = (z_scores > self._threshold) | inf_mask
        return outlier_mask
