"""이상치 진단 마스크가 지목한 극단값 좌표만 인과 롤링 IQR 상하한 경계(Winsorization)로 수렴시키는 정제 전략 모듈."""

from collections.abc import Sequence

import pandas as pd

from src.preprocessor.tasks._common import (
    DEFAULT_IQR_MIN_PERIODS,
    DEFAULT_IQR_MULTIPLIER,
    DEFAULT_IQR_WINDOW_SIZE,
    POSITIVE_PRICE_SUFFIXES,
    clip_causal_iqr_outliers,
    validate_causal_iqr_params,
)
from src.preprocessor.tasks.outlier.abstract_refinement import AbstractOutlierRefinement


# ==============================================================================
# Public API Classes
# ==============================================================================
class ClippingRefinement(AbstractOutlierRefinement):
    """진단 마스크가 포착한 이상치 좌표만 인과 롤링 IQR 상하한선으로 치환 정제하는 전략 클래스."""

    def __init__(
        self,
        multiplier: float = DEFAULT_IQR_MULTIPLIER,
        window_size: int = DEFAULT_IQR_WINDOW_SIZE,
        min_periods: int = DEFAULT_IQR_MIN_PERIODS,
        positive_price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
    ) -> None:
        """인과 롤링 IQR 클리핑 배수·윈도우·가격 접미사 파라미터를 검증·초기화한다.

        Args:
            multiplier (float, optional): IQR 상하한 확장 배수. 기본값 1.5.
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

    def refine(self, df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
        """이상치 마스크가 True인 수치 좌표만 공용 인과 롤링 IQR 상하한선으로 선택 클리핑한다.

        양수 가격 컬럼은 축차 기준가 로그 수익률 공간에서, 비가격 수치 컬럼은 과거 롤링 레벨
        공간에서 ``mask == True`` 좌표만 선택 정제하며 정상 좌표는 원본을 그대로 보존한다.

        Args:
            df (pd.DataFrame): 1차 보간이 완료된 시계열 가격 데이터프레임.
            mask (pd.DataFrame): ``df``와 동일한 축의 이상치 불리언 마스크 데이터프레임.

        Returns:
            pd.DataFrame: 정상 좌표는 보존하고 마스크된 이상치만 상하한으로 수렴한 복사본.
        """
        # 1. 공용 인과 IQR 정제 엔진에 위임해 외부 마스크 기반 선택 클리핑 수행
        return clip_causal_iqr_outliers(
            df,
            mask,
            multiplier=self._multiplier,
            window_size=self._window_size,
            min_periods=self._min_periods,
            positive_price_suffixes=self._positive_price_suffixes,
        )
