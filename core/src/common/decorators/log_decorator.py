"""동기·비동기 함수의 생명주기 로깅, 지연 시간 측정, 민감 정보 마스킹 및 예외 표준화 데코레이터."""

import functools
import inspect
import json
import logging
import time
from collections.abc import Callable
from typing import Any

from src.common.log import LogManager, request_id_ctx
from src.common.sanitize import mask_sensitive_text, sanitize_value
from src.exceptions import AriaError


# ==============================================================================
# Public API Classes & Aliases
# ==============================================================================
class LoggingDecorator:
    """함수 실행 전후의 구조화 로깅, Request ID 보정 및 예외 표준화를 수행하는 데코레이터.

    Attributes:
        logger_name (str | None): 명시적으로 지정된 로거 이름. 미지정 시 대상 함수의 모듈명을 사용한다.
        suppress_error (bool): True이면 예외 로깅 후 전파하지 않고 None을 반환한다.
        truncate_limit (int): 반환값 DEBUG 로그의 최대 허용 문자 길이.
    """

    def __init__(
        self,
        logger_name: str | None = None,
        suppress_error: bool = False,
        truncate_limit: int = 2000,
    ) -> None:
        """LoggingDecorator 정책 옵션을 초기화한다.

        Args:
            logger_name (str | None, optional): 사용할 로거 이름. 기본값은 None(대상 모듈명 사용).
            suppress_error (bool, optional): 예외 발생 시 전파 대신 None 반환 여부. 기본값은 False.
            truncate_limit (int, optional): 반환값 로그 최대 허용 길이. 기본값은 2000.
        """
        # 1. 인스턴스 불변 정책 속성 바인딩
        self.logger_name: str | None = logger_name
        self.suppress_error: bool = suppress_error
        self.truncate_limit: int = truncate_limit

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """대상 함수의 동기/비동기 특성을 판별해 로깅 래퍼 함수를 반환한다.

        Args:
            func (Callable[..., Any]): 데코레이팅할 원본 함수 또는 코루틴 함수.

        Returns:
            Callable[..., Any]: 로깅 및 예외 표준화 정책이 적용된 래퍼 함수.
        """
        # 1. 인스턴스 변이 없이 지역 변수로 로거 이름을 결정해 클로저에 캡처
        resolved_logger_name = self.logger_name or func.__module__

        # 2. 코루틴 여부에 따라 비동기/동기 래퍼 분기 생성
        if inspect.iscoroutinefunction(func):
            return self._create_async_wrapper(func, resolved_logger_name)
        return self._create_sync_wrapper(func, resolved_logger_name)

    def _ensure_context(self) -> None:
        """현재 실행 컨텍스트에 Request ID가 없으면 새 UUID를 자동 발급한다."""
        # 1. 기본값('system') 상태인 경우에만 멱등하게 Request ID 부여
        if request_id_ctx.get() == "system":
            LogManager.set_context()

    def _log_entry(
        self,
        logger: logging.Logger,
        func_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """함수 진입 시점의 START 로그와 민감 정보가 마스킹된 파라미터를 기록한다."""
        # 1. 진입 생명주기 INFO 로그 기록
        logger.info(f"[{func_name}] START")

        # 2. 입력 인자 마스킹·직렬화 실패가 본 로직에 영향을 주지 않도록 Fail-Safe 처리
        try:
            sanitized_input = _sanitize_args(args, kwargs)
            params_str = json.dumps(sanitized_input, ensure_ascii=False, default=str)
            logger.debug(f"[{func_name}] Params: {params_str}")
        except (TypeError, ValueError, OverflowError, RecursionError):
            logger.debug(f"[{func_name}] Params: (Serialization Failed)")

    def _log_exit(
        self,
        logger: logging.Logger,
        func_name: str,
        result: Any,
        elapsed_time: float,
    ) -> None:
        """함수 정상 종료 시점의 처리 시간과 마스킹·축약된 반환값을 기록한다."""
        # 1. 종료 지연 시간 INFO 로그 및 마스킹·축약 결과 DEBUG 로그 기록
        logger.info(f"[{func_name}] END | Time: {elapsed_time:.4f}s")
        truncated_result = _truncate_output(result, self.truncate_limit)
        logger.debug(f"[{func_name}] Result: {truncated_result}")

    def _log_error(
        self,
        logger: logging.Logger,
        func_name: str,
        error: Exception,
        elapsed_time: float,
    ) -> None:
        """함수 실패 시 민감 정보를 마스킹한 구조화 에러 로그를 출력한다."""
        # 1. AriaError 계열이면 details 재귀 마스킹 후 구조화 메시지 조립
        if isinstance(error, AriaError):
            error_info = error.to_dict()
            sanitized_details = sanitize_value(error_info["details"])
            error_msg = (
                f"[{func_name}] FAILED | Time: {elapsed_time:.4f}s | "
                f"Type: {error_info['error_type']} | "
                f"Retry: {error_info['should_retry']} | "
                f"Details: {json.dumps(sanitized_details, ensure_ascii=False, default=str)}"
            )
        else:
            masked_message = mask_sensitive_text(str(error))
            error_msg = (
                f"[{func_name}] FAILED | Time: {elapsed_time:.4f}s | "
                f"Error: {type(error).__name__} - {masked_message}"
            )

        # 2. 예외 객체 직접 전달(exc_info=error)로 스택 트레이스 안전 기록
        logger.error(error_msg, exc_info=error)

    def _create_sync_wrapper(
        self,
        func: Callable[..., Any],
        resolved_logger_name: str,
    ) -> Callable[..., Any]:
        """동기 함수용 생명주기 로깅·예외 래핑 클로저를 생성한다."""
        func_name = func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 1. 로거 획득, Request ID 보정 및 진입 로깅
            logger = LogManager.get_logger(resolved_logger_name)
            self._ensure_context()
            self._log_entry(logger, func_name, args, kwargs)

            # 2. 대상 함수 실행 및 결과·예외 로깅
            start_time = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start_time
                self._log_exit(logger, func_name, result, elapsed)
                return result
            except Exception as exc:
                elapsed = time.perf_counter() - start_time
                wrapped = _wrap_unexpected_error(func_name, exc)
                self._log_error(logger, func_name, wrapped, elapsed)
                if self.suppress_error:
                    return None
                if wrapped is exc:
                    raise
                raise wrapped from exc

        return wrapper

    def _create_async_wrapper(
        self,
        func: Callable[..., Any],
        resolved_logger_name: str,
    ) -> Callable[..., Any]:
        """비동기 코루틴 함수용 생명주기 로깅·예외 래핑 클로저를 생성한다."""
        func_name = func.__qualname__

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 1. 로거 획득, Request ID 보정 및 진입 로깅
            logger = LogManager.get_logger(resolved_logger_name)
            self._ensure_context()
            self._log_entry(logger, func_name, args, kwargs)

            # 2. 대상 코루틴 실행 및 결과·예외 로깅
            start_time = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                elapsed = time.perf_counter() - start_time
                self._log_exit(logger, func_name, result, elapsed)
                return result
            except Exception as exc:
                elapsed = time.perf_counter() - start_time
                wrapped = _wrap_unexpected_error(func_name, exc)
                self._log_error(logger, func_name, wrapped, elapsed)
                if self.suppress_error:
                    return None
                if wrapped is exc:
                    raise
                raise wrapped from exc

        return wrapper


log_decorator = LoggingDecorator  # 함수 데코레이터 스타일 사용 편의용 별칭


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _is_dataframe(obj: Any) -> bool:
    """pandas 임포트 없이 Duck Typing으로 DataFrame 여부를 판별한다."""
    # 1. 클래스명 및 shape 속성 존재 여부 확인
    return obj.__class__.__name__ == "DataFrame" and hasattr(obj, "shape")


def _serialize_value(
    value: Any,
    string_limit: int = 100,
    container_preview_limit: int = 50,
) -> str:
    """객체 타입별 안전한 로깅용 요약 문자열을 생성하고 민감 패턴을 마스킹한다."""
    # 1. DataFrame은 대용량 직렬화 방지를 위해 shape 요약만 반환
    if _is_dataframe(value):
        return f"[DataFrame shape={value.shape}]"

    # 2. 컨테이너 타입은 마스킹 후 길이·미리보기 형식으로 축약
    if isinstance(value, (list, dict, set, tuple)):
        count = len(value)
        s_value = mask_sensitive_text(str(value))
        prefix = f"[{type(value).__name__} len={count}] : "
        if len(s_value) > container_preview_limit:
            return prefix + s_value[:container_preview_limit] + "..."
        return prefix + s_value

    # 3. 일반 스칼라·객체는 텍스트 마스킹 후 길이 제한 적용
    s_value = mask_sensitive_text(str(value))
    if len(s_value) > string_limit:
        return s_value[:string_limit] + f"... (truncated, total={len(s_value)})"
    return s_value


def _sanitize_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """함수의 위치·키워드 인자에서 민감 키와 텍스트 시크릿을 재귀 마스킹한다."""
    # 1. 위치 인자 재귀 정제 및 직렬화
    sanitized: dict[str, Any] = {}
    for idx, arg in enumerate(args):
        sanitized[f"arg_{idx}"] = _serialize_value(sanitize_value(arg))

    # 2. 키워드 인자 키·값 재귀 마스킹 후 안전한 문자열 직렬화
    sanitized_kwargs = sanitize_value(kwargs)
    for key, value in sanitized_kwargs.items():
        sanitized[str(key)] = _serialize_value(value)
    return sanitized


def _truncate_output(value: Any, limit: int) -> str:
    """반환값 내 민감 정보를 먼저 마스킹한 뒤 허용 길이 이내로 축약한다."""
    # 1. DataFrame은 shape 요약으로 즉시 반환
    if _is_dataframe(value):
        return f"[DataFrame shape={value.shape}]"

    # 2. 재귀 마스킹 및 텍스트 패턴 마스킹 적용 후 길이 제한
    sanitized = sanitize_value(value)
    s_value = mask_sensitive_text(str(sanitized))
    if len(s_value) > limit:
        return s_value[:limit] + f"... (truncated, total_len={len(s_value)})"
    return s_value


def _wrap_unexpected_error(func_name: str, exc: Exception) -> Exception:
    """미정의 예외를 민감 정보가 마스킹된 표준 AriaError(should_retry=False)로 단일 래핑한다."""
    # 1. AriaError 계열과 명시적 미지원 계약(NotImplementedError)은 원형 그대로 보존
    if isinstance(exc, (AriaError, NotImplementedError)):
        return exc

    # 2. 일반 예외는 메시지 내 시크릿 마스킹 후 재시도 불가 표준 예외로 래핑
    return AriaError(
        message=f"{func_name} 실행 중 예기치 못한 오류 발생",
        details={"raw_error": mask_sensitive_text(str(exc))},
        original_exception=exc,
        should_retry=False,
    )
