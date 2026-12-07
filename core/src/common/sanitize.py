"""로그·예외·파라미터 직렬화 과정에서 민감 정보(API 키·토큰·비밀번호)를 마스킹하는 공용 유틸리티."""

import re
from collections.abc import Mapping
from typing import Any

# ==============================================================================
# Constants & Configuration
# ==============================================================================
SENSITIVE_KEY_TOKENS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "apikey",
        "appkey",
        "appsecret",
        "accesskey",
        "authorization",
        "credential",
        "privatekey",
        "cardnumber",
    }
)  # 정규화된 키 이름 부분 매칭으로 민감 정보를 식별하는 토큰 집합
MASK_PLACEHOLDER: str = "***MASKED***"  # 민감 정보 치환용 표준 마스킹 문자열

_SENSITIVE_ASSIGNMENT_KEYS: str = (  # JSON·할당 문자열에서 값 마스킹 대상이 되는 민감 키 정규식 분기
    r"secret_?access_?key|access_?key_?id|api_?key|app_?key|app_?secret"
    r"|secret_?key|access_?key|private_?key|access_?token|refresh_?token"
    r"|password|passwd|secret|token|authorization"
)

# URL 쿼리 시크릿, ECOS Path Variable 인증키, Bearer 토큰, JSON·할당 키-값 순차 마스킹 정규식 테이블
_SENSITIVE_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)([?&](?:secret_?access_?key|access_?key_?id|api_?key|app_?key|app_?secret"
            r"|secret_?key|access_?key|private_?key|access_?token|refresh_?token"
            r"|token|secret|password|passwd|key)=)([^&\s'\"]+)"
        ),
        rf"\1{MASK_PLACEHOLDER}",
    ),
    (
        re.compile(r"(?i)(/Statistic[A-Za-z0-9_]+/)([^/\s]+)(/(?:json|xml)/)"),
        rf"\1{MASK_PLACEHOLDER}\3",
    ),
    (
        re.compile(r"(?i)(Bearer\s+)([A-Za-z0-9._\-+/=]+)"),
        rf"\1{MASK_PLACEHOLDER}",
    ),
    (
        re.compile(rf"""(?i)(["']?(?:{_SENSITIVE_ASSIGNMENT_KEYS})["']?\s*[:=]\s*")([^"\r\n]+)"""),
        rf"\1{MASK_PLACEHOLDER}",
    ),
    (
        re.compile(rf"""(?i)(["']?(?:{_SENSITIVE_ASSIGNMENT_KEYS})["']?\s*[:=]\s*')([^'\r\n]+)"""),
        rf"\1{MASK_PLACEHOLDER}",
    ),
    (
        re.compile(
            rf"""(?i)(["']?(?:{_SENSITIVE_ASSIGNMENT_KEYS})["']?\s*[:=]\s*(?:(?:Bearer|Basic)\s+)?)"""
            r"""([^"'\s,}&;\])]+)"""
        ),
        rf"\1{MASK_PLACEHOLDER}",
    ),
)


# ==============================================================================
# Public API Functions
# ==============================================================================
def mask_sensitive_text(text: str) -> str:
    """문자열 내 URL 쿼리 시크릿, ECOS 경로 인증키, Bearer 토큰 및 JSON·할당 민감 값을 일괄 마스킹한다.

    Args:
        text (str): 민감 정보가 포함될 수 있는 원본 문자열.

    Returns:
        str: 민감 패턴이 ``***MASKED***``로 치환된 문자열.
    """
    # 1. 빈 문자열은 즉시 반환
    if not text:
        return text

    # 2. 등록된 민감 패턴 테이블을 순차 적용해 평문 시크릿 제거
    masked = text
    for pattern, replacement in _SENSITIVE_TEXT_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked


def sanitize_value(value: Any, max_depth: int = 4) -> Any:
    """중첩 컨테이너와 문자열을 재귀 순회하여 민감 키·토큰을 안전하게 마스킹한다.

    Args:
        value (Any): 정제할 원본 값(매핑, 시퀀스, 집합, 문자열 또는 임의 객체).
        max_depth (int, optional): 재귀 탐색 최대 깊이. 0 이하에 도달하면 컨테이너는
            요약 문자열로 축약하고 그 외 값은 문자열 마스킹을 적용한다. 기본값은 4.

    Returns:
        Any: 원본 컨테이너 타입을 유지하면서 민감 정보가 마스킹된 정제 값.
    """
    # 1. 최대 재귀 깊이 도달 시 컨테이너 요약 또는 문자열 마스킹으로 안전 종료
    if max_depth <= 0:
        return _summarize_at_depth_limit(value)

    # 2. 매핑(dict/Mapping) 키 기반 마스킹 및 값 재귀 정제
    if isinstance(value, Mapping):
        return {
            key: (
                MASK_PLACEHOLDER
                if _is_sensitive_key(key)
                else sanitize_value(item, max_depth - 1)
            )
            for key, item in value.items()
        }

    # 3. 순차·집합 컨테이너는 원본 타입을 유지하며 원소별 재귀 정제
    if isinstance(value, list):
        return [sanitize_value(item, max_depth - 1) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_value(item, max_depth - 1) for item in value)
    if isinstance(value, set):
        return {sanitize_value(item, max_depth - 1) for item in value}

    # 4. 문자열은 텍스트 패턴 마스킹 적용, 그 외 스칼라·객체는 원본 유지
    if isinstance(value, str):
        return mask_sensitive_text(value)
    return value


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _is_sensitive_key(key: Any) -> bool:
    """키 이름을 소문자·구분자 제거 정규화한 뒤 민감 키 여부를 판별한다."""
    # 1. 대소문자 및 언더스코어/하이픈 제거 정규화
    normalized = str(key).lower().replace("_", "").replace("-", "")

    # 2. 정확히 'auth'이거나 민감 토큰 집합 중 하나를 부분 포함하면 민감 키로 간주
    if normalized == "auth":
        return True
    return any(token in normalized for token in SENSITIVE_KEY_TOKENS)


def _summarize_at_depth_limit(value: Any) -> str:
    """재귀 깊이 상한 도달 시 컨테이너 평문 유출을 차단하는 안전 문자열을 생성한다."""
    # 1. 중첩 컨테이너는 내부 평문 노출 없이 타입·길이 요약 문자열만 반환
    if isinstance(value, (Mapping, list, tuple, set)):
        return f"<{type(value).__name__} len={len(value)} (max depth exceeded)>"

    # 2. 스칼라·문자열·일반 객체는 문자열 변환 후 텍스트 패턴 마스킹 적용
    return mask_sensitive_text(str(value))
