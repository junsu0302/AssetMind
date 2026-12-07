"""애플리케이션 전역 커스텀 예외의 최상위 베이스 클래스를 정의한다."""

from typing import Any

from src.common.sanitize import mask_sensitive_text


# ==============================================================================
# Public API Classes
# ==============================================================================
class AriaError(Exception):
    """Aria 프로젝트 전역 커스텀 예외의 최상위 베이스 클래스.

    구조화 로깅(to_dict), 재시도 정책(should_retry), 오류 코드(error_code),
    원본 예외 추적(original_exception)을 표준 규약으로 제공한다.

    Attributes:
        message (str): 장애 발생 사유 메시지.
        details (dict[str, Any]): JSON 직렬화 안전성이 보장된 구조화 문맥 정보.
        original_exception (Exception | None): 근본 원인이 된 원본 예외 객체.
        should_retry (bool): 재시도 가능 여부.
        error_code (str | None): 모니터링·분류용 선택적 오류 코드.
    """

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
        original_exception: Exception | None = None,
        should_retry: bool = False,
        error_code: str | None = None,
    ) -> None:
        """AriaError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            details (dict[str, Any] | None, optional): 구조화 문맥 딕셔너리.
            original_exception (Exception | None, optional): 근본 원인이 된 원본 예외.
            should_retry (bool, optional): 일시적 장애 여부(재시도 허용 여부).
            error_code (str | None, optional): 장애 유형 분류 코드.
        """
        # 1. 표준 Exception 초기화 및 속성 바인딩
        super().__init__(message)
        self.message: str = message
        self.details: dict[str, Any] = _sanitize_details(details)
        self.original_exception: Exception | None = original_exception
        self.should_retry: bool = should_retry
        self.error_code: str | None = error_code

    def __str__(self) -> str:
        """콘솔 디버깅용 요약 문자열을 반환한다.

        Returns:
            str: 예외 클래스명, 메시지 및 원인 예외 유형 요약 문자열.
        """
        # 1. 클래스명과 메시지 조합 후 원인 예외 존재 시 접미사 추가
        base = f"[{self.__class__.__name__}] {self.message}"
        if self.original_exception is not None:
            base += f" (Caused by: {type(self.original_exception).__name__})"
        return base

    def to_dict(self) -> dict[str, Any]:
        """중앙 로그 시스템(JSON Formatter) 적재용 딕셔너리를 반환한다.

        ColorFormatter 정규식 호환을 위해 첫 두 키(error_type, message) 순서를 고정한다.

        Returns:
            dict[str, Any]: 직렬화 가능한 구조화 예외 페이로드.
        """
        # 1. 표준 구조화 로그 페이로드 조립 (error_type, message 키 순서 고정)
        payload: dict[str, Any] = {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
            "should_retry": self.should_retry,
            "cause": (
                mask_sensitive_text(str(self.original_exception))
                if self.original_exception is not None
                else None
            ),
        }
        if self.error_code is not None:
            payload["error_code"] = self.error_code
        return payload


ETLError = AriaError  # 기존 ETL 전역 참조 호환용 최상위 예외 별칭


# ==============================================================================
# Public API Functions
# ==============================================================================
def cause_type_details(original_exception: Exception | None) -> dict[str, str]:
    """원본 예외가 있으면 예외 클래스명 딕셔너리를 반환한다.

    Args:
        original_exception (Exception | None): 근본 원인이 된 원본 예외 객체.

    Returns:
        dict[str, str]: 원본 예외가 존재하면 ``{"original_exception_type": <클래스명>}``,
            없으면 빈 딕셔너리.
    """
    # 1. 원본 예외 부재 시 빈 딕셔너리 반환
    if original_exception is None:
        return {}

    # 2. 원본 예외 클래스명을 구조화 문맥 딕셔너리로 반환
    return {"original_exception_type": type(original_exception).__name__}


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _sanitize_details(details: dict[str, Any] | None) -> dict[str, Any]:
    """details 딕셔너리를 얕게 복사하고 JSON 비직렬화 타입을 안전하게 정규화한다."""
    # 1. None 입력 시 빈 딕셔너리 반환
    if not details:
        return {}

    # 2. 최상위 및 중첩 컨테이너 내 Path 등 비직렬화 값 정규화
    return {str(key): _normalize_json_value(value) for key, value in details.items()}


def _normalize_json_value(value: Any) -> Any:
    """json.dumps 호출 시 TypeError를 유발할 수 있는 값을 안전하게 변환한다."""
    # 1. 기본 JSON 스칼라 타입은 그대로 유지
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    # 2. 컨테이너 타입은 재귀 정규화 (set/tuple은 JSON 직렬화 가능한 list로 변환)
    if isinstance(value, dict):
        return {str(k): _normalize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalize_json_value(item) for item in value]

    # 3. Path 및 기타 사용자 정의 객체는 문자열 표현으로 폴백
    return str(value)
