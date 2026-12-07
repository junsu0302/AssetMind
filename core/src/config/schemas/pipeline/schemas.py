"""원천 응답 정규화(configs/pipeline/schemas.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Literal, Self

from pydantic import Field, model_validator

from src.config.schemas._validators import (
    validate_non_empty_mapping_keys,
    validate_non_empty_unique_strings,
)
from src.config.schemas.base import BaseConfig
from src.config.schemas.pipeline.types import Provider

# ==============================================================================
# Constants & Configuration
# ==============================================================================
SchemaColumnType = Literal[  # Silver 표준 컬럼 강제 캐스팅 타입 목록
    "date", "datetime", "string", "int32", "int64", "float32", "float64", "bool"
]


# ==============================================================================
# Public API Classes
# ==============================================================================
class ColumnMappingConfig(BaseConfig):
    """원천 필드 → Silver 표준 컬럼 매핑 스키마.

    Attributes:
        name (str): Silver 표준 컬럼명.
        type (SchemaColumnType): 강제 캐스팅 대상 데이터 타입.
    """

    name: str = Field(min_length=1)
    type: SchemaColumnType


class SchemaPolicyConfig(BaseConfig):
    """원천 응답 정규화 및 Silver 데이터 계약(Data Contract) 스키마.

    Attributes:
        provider (Provider): 변환기 라우팅 공급자 식별자 (대문자 표준).
        payload_type (Literal["dict", "list"]): 최상위 원천 JSON 구조 타입.
        explode_targets (list[str]): 평탄화(Flattening) 대상 중첩 키 또는 점-경로(예: "StatisticSearch.row") 목록.
        columns (dict[str, ColumnMappingConfig]): 원천 필드명 → Silver 표준 컬럼 계약 매핑.
    """

    provider: Provider
    payload_type: Literal["dict", "list"] = "dict"
    explode_targets: list[str] = Field(default_factory=list)
    columns: dict[str, ColumnMappingConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_schema_contract(self) -> Self:
        """원천 키·점-경로 세그먼트 공백, 타겟 컬럼명 중복, trade_date 타입·필수를 검증한다."""
        # 1. explode_targets 공백·중복·점-경로 세그먼트 공백 및 columns 원천 키 공백 차단
        validate_non_empty_unique_strings(self.explode_targets, "explode_targets")
        for target in self.explode_targets:
            if any(not seg.strip() for seg in target.split(".")):
                raise ValueError(
                    f"explode_targets의 점-경로 세그먼트는 비어 있을 수 없습니다: '{target}'"
                )
        validate_non_empty_mapping_keys(self.columns, "columns")

        # 2. 타겟 컬럼명 중복 검사 및 trade_date 타입 수집
        seen: dict[str, SchemaColumnType] = {}
        duplicates: list[str] = []
        for col in self.columns.values():
            if col.name in seen:
                duplicates.append(col.name)
            seen[col.name] = col.type

        if duplicates:
            raise ValueError(f"단일 스키마 내 중복 타겟 컬럼명이 존재합니다: {sorted(set(duplicates))}")

        # 3. Silver 와이드 테이블 조인 키(trade_date) 필수 포함 및 날짜 타입 검증
        trade_date_type = seen.get("trade_date")
        if trade_date_type is None:
            raise ValueError("모든 스키마 계약은 반드시 'trade_date' 타겟 컬럼을 포함해야 합니다.")
        if trade_date_type not in ("date", "datetime"):
            raise ValueError(
                f"'trade_date' 컬럼 타입은 'date' 또는 'datetime'이어야 합니다 (실제: '{trade_date_type}')."
            )

        # 4. 최상위 리스트 응답은 중첩 dict 키 평탄화 대상을 두지 않도록 검증
        if self.payload_type == "list" and self.explode_targets:
            raise ValueError("payload_type='list'인 스키마에는 explode_targets를 비워 두어야 합니다.")

        return self
