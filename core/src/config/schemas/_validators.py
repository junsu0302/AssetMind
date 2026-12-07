"""설정 스키마 전반에서 재사용하는 공용 필드·매핑 검증 헬퍼를 제공한다."""

from collections.abc import Mapping, Sequence
from typing import Any


# ==============================================================================
# Public API Functions
# ==============================================================================
def validate_non_empty_unique_strings(items: Sequence[str], field_name: str) -> None:
    """문자열 시퀀스에 공백 원소나 중복 항목이 없음을 검증한다.

    Args:
        items (Sequence[str]): 검증 대상 문자열 시퀀스.
        field_name (str): 오류 메시지에 표기할 필드명.

    Raises:
        ValueError: 빈 문자열·공백 원소 또는 중복 항목이 존재할 때.
    """
    # 1. 빈 문자열·공백 원소 차단
    if any(not item.strip() for item in items):
        raise ValueError(f"{field_name}에 빈 문자열이 포함될 수 없습니다: {items}")

    # 2. 중복 항목 차단
    if len(set(items)) != len(items):
        raise ValueError(f"{field_name}에 중복 항목이 존재합니다: {items}")


def validate_non_empty_mapping_keys(mapping: Mapping[str, Any], field_name: str) -> None:
    """매핑 딕셔너리의 모든 키가 비어 있지 않은 문자열임을 검증한다.

    Args:
        mapping (Mapping[str, Any]): 검증 대상 매핑 객체.
        field_name (str): 오류 메시지에 표기할 필드명.

    Raises:
        ValueError: 공백 전용 또는 빈 문자열 키가 존재할 때.
    """
    # 1. 빈 문자열·공백 키 차단
    if any(not key.strip() for key in mapping):
        raise ValueError(f"{field_name}에 빈 키가 포함될 수 없습니다.")
