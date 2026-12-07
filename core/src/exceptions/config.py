"""설정(YAML·환경변수·시크릿) 로딩 및 검증 계층의 오류 코드와 예외를 정의한다."""

from enum import StrEnum
from pathlib import Path
from typing import Any

from src.exceptions.base import AriaError


# ==============================================================================
# Public API Classes
# ==============================================================================
class ConfigErrorCode(StrEnum):
    """설정 로딩·병합·검증·시크릿 단계의 표준 오류 분류 코드."""

    AMBIGUOUS_DOMAIN_CONFIG = "AMBIGUOUS_DOMAIN_CONFIG"
    DISALLOWED_OVERRIDE_NAMESPACE = "DISALLOWED_OVERRIDE_NAMESPACE"
    DOMAIN_NOT_FOUND = "DOMAIN_NOT_FOUND"
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    INVALID_CONFIG_DIR = "INVALID_CONFIG_DIR"
    INVALID_CONFIG_PATH = "INVALID_CONFIG_PATH"
    INVALID_DOMAINS = "INVALID_DOMAINS"
    INVALID_ENV = "INVALID_ENV"
    INVALID_NAMESPACE = "INVALID_NAMESPACE"
    INVALID_OVERRIDE = "INVALID_OVERRIDE"
    INVALID_YAML_STRUCTURE = "INVALID_YAML_STRUCTURE"
    KEY_CONFLICT = "KEY_CONFLICT"
    OVERRIDE_CONFLICT = "OVERRIDE_CONFLICT"
    PROJECT_ROOT_NOT_FOUND = "PROJECT_ROOT_NOT_FOUND"
    SCHEMA_VALIDATION = "SCHEMA_VALIDATION"
    SECRET_VALIDATION = "SECRET_VALIDATION"
    UNSUPPORTED_YAML_EXTENSION = "UNSUPPORTED_YAML_EXTENSION"
    YAML_LOAD_ERROR = "YAML_LOAD_ERROR"


class ConfigurationError(AriaError):
    """필수 설정 누락, YAML 구문·병합·스키마 검증 실패, 시크릿 오류 등 설정 장애 예외.

    정적 구성 오류이므로 항상 should_retry=False로 고정한다.
    """

    def __init__(
        self,
        message: str,
        key_name: str | None = None,
        *,
        file_path: Path | str | None = None,
        error_code: ConfigErrorCode | str | None = None,
        details: dict[str, Any] | None = None,
        original_exception: Exception | None = None,
    ) -> None:
        """ConfigurationError 인스턴스를 초기화한다.

        Args:
            message (str): 설정 오류 상세 메시지.
            key_name (str | None, optional): 오류가 발생한 설정 키 또는 점 표기 경로.
            file_path (Path | str | None, optional): 오류가 발생한 설정 파일 경로.
            error_code (ConfigErrorCode | str | None, optional): 설정 오류 세부분류 코드.
            details (dict[str, Any] | None, optional): 추가 구조화 문맥 딕셔너리.
            original_exception (Exception | None, optional): 근본 원인이 된 원본 예외.
        """
        # 1. 호출자 details 얕은 복사 및 키·파일 경로 메타데이터 병합
        merged_details: dict[str, Any] = dict(details) if details else {}
        if key_name:
            merged_details["key_name"] = key_name
        if file_path is not None:
            merged_details["file_path"] = str(file_path)

        # 2. 재시도 불가(should_retry=False) 정책으로 상위 베이스 초기화
        super().__init__(
            message=message,
            details=merged_details,
            original_exception=original_exception,
            should_retry=False,
            error_code=str(error_code) if error_code is not None else None,
        )
