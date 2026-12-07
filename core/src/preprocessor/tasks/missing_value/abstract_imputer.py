"""결측치 보간 전략의 공통 템플릿 메서드 베이스 클래스와 연속 결측 계산 헬퍼를 정의하는 모듈."""

from abc import ABC, abstractmethod

import pandas as pd

from src.exceptions import AriaError, ImputationExecutionError


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
class AbstractImputer(ABC):
    """모든 구체 결측치 보간 알고리즘의 표준 실행 템플릿을 제공하는 추상 클래스."""

    def transform(
        self,
        df: pd.DataFrame,
        target_assets: list[str],
    ) -> pd.DataFrame:
        """배치 윈도우 데이터프레임에서 지정된 자산 컬럼의 결측치(NaN)를 보간한다.

        입력 타입 검증, 빈 대상 자산 조기 반환, 비수치형 컬럼 LOCF 폴백,
        도메인 예외 래핑을 공통 템플릿으로 처리하고 수치형 컬럼만 하위 훅에 위임한다.

        Args:
            df (pd.DataFrame): 원본 금융 시계열 데이터프레임.
            target_assets (list[str]): 보간 대상 자산 컬럼 목록.

        Returns:
            pd.DataFrame: 대상 자산의 결측치가 보간된 데이터프레임 복사본.

        Raises:
            ImputationExecutionError: 입력 타입 오류 또는 보간 연산 중 장애 발생 시.
        """
        # 1. 입력 데이터프레임 타입 검증 및 빈 대상 자산 조기 복사 반환
        if not isinstance(df, pd.DataFrame):
            raise ImputationExecutionError(
                message="입력 데이터 매트릭스가 유효한 pd.DataFrame 타입이 아닙니다.",
                imputer_type=self.__class__.__name__,
                target_assets=target_assets,
            )
        if not target_assets:
            return df.copy()

        try:
            # 2. 원본 보호 복사 후 수치형·비수치형 대상 자산 분류
            imputed_df = df.copy()
            target_df = imputed_df[target_assets]
            numeric_assets = target_df.select_dtypes(include=["number"]).columns.tolist()
            non_numeric_assets = [col for col in target_assets if col not in numeric_assets]

            # 3. 비수치형 컬럼은 전방·후방 경계 보간으로 폴백 처리
            if non_numeric_assets:
                imputed_df[non_numeric_assets] = (
                    imputed_df[non_numeric_assets].ffill(axis=0).bfill(axis=0)
                )

            # 4. 수치형 컬럼만 하위 전략의 핵심 보간 훅으로 위임
            if numeric_assets:
                self._impute_numeric(imputed_df, numeric_assets)

            return imputed_df

        except AriaError:
            raise
        except Exception as original_error:
            raise ImputationExecutionError(
                message=f"{self.__class__.__name__} 결측 보간 연산 중 치명적 장애가 발생했습니다: {original_error}",
                imputer_type=self.__class__.__name__,
                target_assets=target_assets,
                original_exception=original_error,
            ) from original_error

    @abstractmethod
    def _impute_numeric(self, imputed_df: pd.DataFrame, numeric_assets: list[str]) -> None:
        """수치형 대상 자산 컬럼의 결측치를 인플레이스로 보간한다."""


def compute_consecutive_nan_counts(df: pd.DataFrame) -> pd.DataFrame:
    """각 컬럼별 연속 결측(NaN) 누적 일수를 계산하며, 선행 결측 구간은 0.0으로 고정한다.

    Args:
        df (pd.DataFrame): 연속 결측 길이를 산출할 수치형 시계열 데이터프레임.

    Returns:
        pd.DataFrame: 원본과 동일한 인덱스·컬럼을 갖는 float 타입 연속 결측 일수 행렬.
    """
    # 1. 유효 관측 블록 ID를 누적 산출해 각 결측 셀의 연속 결측 일수 계산 (선행 결측은 0 고정)
    consecutive_nan_counts = pd.DataFrame(0.0, index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        valid_block_id = df[col].notna().cumsum(axis=0)
        counts = df[col].isna().groupby(valid_block_id).cumcount()
        consecutive_nan_counts[col] = counts.where(valid_block_id > 0, 0).astype(float)
    return consecutive_nan_counts
