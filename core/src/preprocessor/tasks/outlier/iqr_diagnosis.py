"""사분위간 범위(IQR) 기반으로 시계열 인과성을 보장하며 이상치를 진단하는 전략 모듈."""

from collections.abc import Sequence

import pandas as pd

from src.preprocessor.tasks._common import (
    DEFAULT_IQR_MIN_PERIODS,
    DEFAULT_IQR_MULTIPLIER,
    DEFAULT_IQR_WINDOW_SIZE,
    POSITIVE_PRICE_SUFFIXES,
    detect_causal_iqr_outliers,
    validate_causal_iqr_params,
)
from src.preprocessor.tasks.outlier.abstract_diagnosis import AbstractOutlierDiagnosis


# ==============================================================================
# Public API Classes
# ==============================================================================
class IqrDiagnosis(AbstractOutlierDiagnosis):
    """과거 인과 롤링 IQR 경계선으로 개별 자산별 이상치 좌표를 마스킹하는 진단 클래스."""

    def __init__(
        self,
        multiplier: float = DEFAULT_IQR_MULTIPLIER,
        window_size: int = DEFAULT_IQR_WINDOW_SIZE,
        min_periods: int = DEFAULT_IQR_MIN_PERIODS,
        positive_price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
    ) -> None:
        """인과 롤링 IQR 상하한 확장 배수·윈도우·가격 접미사 파라미터를 검증·초기화한다.

        Args:
            multiplier (float, optional): 사분위간 범위(IQR) 확장 배수. 기본값 1.5.
            window_size (int, optional): 과거 인과 롤링 윈도우 크기(거래일). 기본값 20.
            min_periods (int, optional): 경계 산출 최소 과거 유효 관측치 수. 기본값 4.
            positive_price_suffixes (Sequence[str], optional): 로그 수익률 공간을 적용할 양수
                가격 컬럼 접미사 목록. 기본값은 ``POSITIVE_PRICE_SUFFIXES``.

        Raises:
            ValueError: ``multiplier``, ``window_size``, ``min_periods`` 불변식 위반 시.
        """
        # 1. 파라미터 불변식 Fail-Fast 검증 후 불변 속성으로 바인딩
        validate_causal_iqr_params(multiplier, window_size, min_periods)
        self._multiplier: float = float(multiplier)
        self._window_size: int = int(window_size)
        self._min_periods: int = int(min_periods)
        self._positive_price_suffixes: tuple[str, ...] = tuple(positive_price_suffixes)

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """공용 인과 롤링 IQR 엔진으로 상하한 이탈 좌표를 불리언 마스크로 반환한다.

        양수 가격 컬럼은 축차 기준가 기반 로그 수익률 공간에서, 비가격 수치 컬럼은 레벨 공간의
        과거 윈도우(``shift(1)``)에서 경계를 산출해 미래 누수와 자기 오염을 차단한다.

        Args:
            df (pd.DataFrame): 1차 보간이 완료된 금융 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 원본 행렬과 인덱스·컬럼이 1:1 일치하는 bool 마스크 데이터프레임.
        """
        # 1. 공용 인과 IQR 진단 엔진에 위임해 가격/비가격 공간별 이상치 마스크 생성
        return detect_causal_iqr_outliers(
            df,
            multiplier=self._multiplier,
            window_size=self._window_size,
            min_periods=self._min_periods,
            positive_price_suffixes=self._positive_price_suffixes,
        )
