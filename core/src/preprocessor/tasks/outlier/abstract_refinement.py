"""이상치 정제(Refinement) 전략 클래스들이 준수해야 하는 공통 추상 인터페이스를 정의하는 모듈."""

from abc import ABC, abstractmethod

import pandas as pd


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractOutlierRefinement(ABC):
    """모든 구체 이상치 정제 전략(Clipping, Masking 등)의 표준 실행 인터페이스를 정의하는 추상 클래스."""

    @abstractmethod
    def refine(self, df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
        """이상치 진단 마스크가 지목한 좌표를 전략별 수리 정책으로 정제한다.

        하위 구체 클래스는 행·컬럼 삭제 없이 원본과 동일한 인덱스·컬럼·셰이프를 보존한
        복사본을 반환해야 한다.

        Args:
            df (pd.DataFrame): 1차 결측 보간이 완료된 조밀한 시계열 데이터프레임.
            mask (pd.DataFrame): df와 1:1 축이 일치하며 이상치 좌표가 True인 불리언 마스크.

        Returns:
            pd.DataFrame: 원본과 동일한 축 구조를 유지하면서 이상치 좌표만 정제된 데이터프레임 복사본.
        """
