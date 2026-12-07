"""타겟 독립적 도메인 파생 지표(configs/pipeline/indicators.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Literal, Self

from pydantic import Field, model_validator

from src.config.schemas.base import BaseConfig

# ==============================================================================
# Constants & Configuration
# ==============================================================================
IndicatorScope = Literal["asia", "global", "crypto", "cross"]  # 도메인 지표 산출 계층·시장 범위
IndicatorOperation = Literal["spread", "ratio_minus_one", "intraday_range"]  # 지원 단일 시점 연산 유형


# ==============================================================================
# Public API Classes
# ==============================================================================
class DomainIndicatorConfig(BaseConfig):
    """단일 시점(Point-in-Time) 타겟 독립적 도메인 파생 지표 정의 스키마.

    Attributes:
        description (str): 도메인 지표 설명.
        scope (IndicatorScope): 산출 범위 ("asia"/"global"/"crypto"는 Silver, "cross"는 Gold).
        category (str): 지표 분류 태그 (예: "yield_spread", "credit_spread", "basis", "range").
        operation (IndicatorOperation): 단일 시점 연산 유형 ("spread", "ratio_minus_one", "intraday_range").
        left_job (str): 좌항(또는 기준 자산) job_id.
        left_col (str): 좌항 컬럼명 (예: "value", "high", "futures_prev_open").
        right_job (str): 우항(또는 비교 자산) job_id.
        right_col (str): 우항 컬럼명 (예: "value", "low", "close").
        denom_col (str | None): ``intraday_range`` 연산 시 분모 컬럼명 (예: "open").
    """

    description: str = Field(min_length=1)
    scope: IndicatorScope
    category: str = Field(min_length=1)
    operation: IndicatorOperation
    left_job: str = Field(min_length=1)
    left_col: str = Field(min_length=1)
    right_job: str = Field(min_length=1)
    right_col: str = Field(min_length=1)
    denom_col: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_operation_operands(self) -> Self:
        """연산 유형별 필수·금지 피연산자(denom_col 및 동일 자산·항등 연산 여부) 정합성을 검증한다."""
        # 1. 좌항과 우항이 완전히 동일한 항등(0/상수) 연산 차단
        if self.left_job == self.right_job and self.left_col == self.right_col:
            raise ValueError(
                f"도메인 지표의 좌항과 우항이 동일합니다({self.left_job}.{self.left_col}): "
                "서로 다른 시계열 또는 컬럼을 지정해야 합니다."
            )

        # 2. intraday_range는 denom_col과 동일 job 필수, 그 외 연산은 denom_col 지정 금지(침묵 스킵 예방)
        if self.operation == "intraday_range":
            if self.denom_col is None:
                raise ValueError(
                    "operation='intraday_range'인 도메인 지표는 denom_col(분모 컬럼명)이 필수입니다."
                )
            if self.left_job != self.right_job:
                raise ValueError(
                    "operation='intraday_range'인 도메인 지표는 left_job과 right_job이 동일해야 합니다."
                )
        elif self.denom_col is not None:
            raise ValueError(
                f"operation='{self.operation}'인 도메인 지표에는 denom_col을 지정할 수 없습니다 "
                f"(입력값: {self.denom_col!r})."
            )
        return self
