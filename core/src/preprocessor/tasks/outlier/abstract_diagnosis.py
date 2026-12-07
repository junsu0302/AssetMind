"""이상치 탐지(Diagnosis) 전략 클래스들이 준수해야 하는 공통 추상 인터페이스를 정의하는 모듈."""

from abc import ABC, abstractmethod

import pandas as pd


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractOutlierDiagnosis(ABC):
    """모든 구체 이상치 탐지 전략의 표준 실행 인터페이스를 정의하는 추상 클래스."""

    @abstractmethod
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """시계열 데이터프레임에서 이상치 좌표를 판별해 불리언 마스크를 생성한다.

        하위 구체 클래스는 원본 행렬의 셰이프·인덱스·컬럼 축을 변형 없이 보존한
        bool 데이터프레임을 반환해야 한다.

        Args:
            df (pd.DataFrame): 1차 결측 보간이 완료된 조밀한 금융 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 원본 행렬과 1:1 축이 일치하며 이상치 좌표가 True인 불리언 마스크.
        """
