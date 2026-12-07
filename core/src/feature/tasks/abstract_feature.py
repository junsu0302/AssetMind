"""모든 피처 엔지니어링 태스크가 상속하는 최상위 추상 베이스 클래스 모듈."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.exceptions import RequiredColumnNotFoundError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
DEFAULT_EXCLUDE_PRICE_SUFFIXES: tuple[str, ...] = ("_prev_close",)  # 종가 접미사 매칭 시 기본 제외할 파생 가격 접미사


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractFeature(ABC):
    """모든 피처 엔지니어링 태스크의 추상 인터페이스 및 공통 스키마 검증을 제공하는 베이스 클래스.

    Attributes:
        task_name (str): 실행 대상 피처 태스크의 식별 명칭.
    """

    def __init__(self, task_name: str) -> None:
        """AbstractFeature 인스턴스를 초기화한다.

        Args:
            task_name (str): 피처 태스크 식별 명칭.
        """
        # 1. 무상태 피처 태스크 식별자 바인딩
        self.task_name: str = task_name

    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """입력 데이터프레임에 파생 피처 컬럼을 계산·결합한다.

        Args:
            df (pd.DataFrame): 정제가 완료된 금융 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 파생 피처 컬럼들이 추가된 데이터프레임.

        Raises:
            RequiredColumnNotFoundError: 필수 입력 컬럼이 누락된 경우.
            FeatureCalculationExecutionError: 피처 연산 중 오류가 발생한 경우.
        """

    def _validate_required_columns(
        self,
        df: pd.DataFrame,
        required_columns: list[str],
    ) -> None:
        """피처 계산에 필요한 필수 컬럼들의 존재 여부를 사전 검증한다."""
        # 1. 누락 컬럼 일괄 수집 후 즉시 예외 발생
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise RequiredColumnNotFoundError(
                message=f"[{self.task_name}] 피처 산출에 필요한 필수 입력 컬럼이 누락되었습니다.",
                missing_columns=missing_columns,
                task_name=self.task_name,
            )

    def _resolve_price_columns(
        self,
        df: pd.DataFrame,
        source_price: str,
        exclude_suffixes: Sequence[str] = DEFAULT_EXCLUDE_PRICE_SUFFIXES,
    ) -> list[str]:
        """접미사 패턴('_close') 또는 단일 컬럼명으로 대상 가격 컬럼 목록을 추출·검증한다."""
        # 1. 접미사 패턴 매칭 시 제외 접미사 필터링 (의도적 동일 접미사 조회 자가 차단 방지)
        if source_price.startswith("_"):
            active_excludes = tuple(excl for excl in exclude_suffixes if excl != source_price)
            matched = [
                col
                for col in df.columns
                if col.endswith(source_price) and not any(col.endswith(excl) for excl in active_excludes)
            ]
            if not matched:
                raise RequiredColumnNotFoundError(
                    message=f"[{self.task_name}] 패턴 '{source_price}'에 매칭되는 가격 컬럼이 존재하지 않습니다.",
                    missing_columns=[source_price],
                    task_name=self.task_name,
                )
            return matched

        # 2. 명시적 단일 컬럼 존재 여부 검증 후 반환
        target_columns = [source_price]
        self._validate_required_columns(df=df, required_columns=target_columns)
        return target_columns

    @staticmethod
    def _resolve_feature_prefix(price_col: str, benchmark_price: str | None) -> str:
        """벤치마크 가격 컬럼은 무접두사(''), 그 외 자산은 정규화된 자산 접두사를 반환한다."""
        # 1. 벤치마크 컬럼 여부 판정 후 접두사 결정
        if benchmark_price and price_col == benchmark_price:
            return ""
        asset_key = price_col.removesuffix("_daily_close").removesuffix("_close")
        return f"{asset_key}_"

    @staticmethod
    def _resolve_output_prefix(output_prefix: str | None) -> str:
        """선택적 출력 컬럼 접두사를 '<prefix>_' 형태로 정규화한다."""
        # 1. 미지정 또는 밑줄 전용 문자열은 빈 접두사, 유효 접두사는 단일 밑줄 부착
        cleaned = output_prefix.rstrip("_") if output_prefix else ""
        return f"{cleaned}_" if cleaned else ""

    @staticmethod
    def _sanitize_positive_series(series: pd.Series, *, ffill: bool = True) -> pd.Series:
        """0 이하의 비정상 가격/거래량 값을 NaN으로 치환하고 선택적으로 과거 값(ffill)으로 보정한다."""
        # 1. 0 이하 비정상 수치 마스킹 후 선택적 과거 값 전방 채움 적용
        sanitized = series.mask(series <= 0.0, np.nan)
        return sanitized.ffill() if ffill else sanitized
