"""파이프라인 전역에서 공용으로 사용하는 날짜 문자열 검증·파싱 유틸리티."""

import datetime
from typing import Any


# ==============================================================================
# Public API Functions
# ==============================================================================
def parse_compact_date(raw_date: Any, *, field_name: str = "date") -> datetime.date:
    """8자리 압축 날짜 문자열(YYYYMMDD)을 검증하여 datetime.date 객체로 파싱한다.

    Args:
        raw_date (Any): 파싱 대상 원본 날짜 값(YYYYMMDD 8자리 문자열).
        field_name (str, optional): 검증 실패 시 오류 메시지에 표기할 필드명. 기본값은 "date".

    Returns:
        datetime.date: 달력 유효성 검증을 통과한 날짜 객체.

    Raises:
        ValueError: 문자열이 아니거나 8자리 숫자가 아니거나 달력상 존재하지 않는 날짜인 경우.
    """
    # 1. 문자열 정규화 및 8자리 순수 ASCII 숫자 형식 검증
    cleaned = raw_date.strip() if isinstance(raw_date, str) else ""
    if len(cleaned) != 8 or not (cleaned.isascii() and cleaned.isdigit()):
        raise ValueError(
            f"{field_name}는 YYYYMMDD 8자리 숫자 형식이어야 합니다: {raw_date!r}"
        )

    # 2. 달력 유효성(윤년·월말) 파싱 후 date 객체 반환
    return datetime.datetime.strptime(cleaned, "%Y%m%d").date()
