"""일시적 장애 발생 시 Exponential Backoff, Equal Jitter 및 Retry-After 기반 재시도를 수행하는 데코레이터."""

import asyncio
import functools
import inspect
import logging
import random
import time
from collections.abc import Callable
from typing import Any

from src.common.log import LogManager
from src.common.sanitize import mask_sensitive_text, sanitize_value
from src.exceptions import AriaError


# ==============================================================================
# Public API Classes & Aliases
# ==============================================================================
class RetryDecorator:
    """동기·비동기 함수 실패 시 지수 백오프와 선별적 재시도 정책을 적용하는 데코레이터.

    Attributes:
        max_retries (int): 최초 실행 외 최대 재시도 횟수.
        base_delay (float): 1회차 재시도 기준 대기 시간(초).
        backoff_factor (float): 재시도 차수별 대기 시간 증가 배율.
        max_delay (float): 재시도 대기 시간 상한(초).
        exceptions (type[Exception] | tuple[type[Exception], ...]): 재시도 대상 예외 타입.
        logger_name (str | None): 명시적 로거 이름. 미지정 시 대상 함수의 모듈명을 사용한다.
        jitter (bool): Equal Jitter 적용 여부.
    """

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        backoff_factor: float = 2.0,
        max_delay: float = 60.0,
        exceptions: type[Exception] | tuple[type[Exception], ...] = Exception,
        logger_name: str | None = None,
        jitter: bool = True,
    ) -> None:
        """RetryDecorator 정책 파라미터를 초기화한다.

        Args:
            max_retries (int, optional): 최대 재시도 횟수(0 이상). 기본값은 3.
            base_delay (float, optional): 초기 기준 대기 시간(초). 기본값은 1.0.
            backoff_factor (float, optional): 지수 증가 배율. 기본값은 2.0.
            max_delay (float, optional): 최대 허용 대기 시간 상한(초). 기본값은 60.0.
            exceptions (type[Exception] | tuple[type[Exception], ...], optional):
                재시도를 트리거할 예외 클래스 또는 튜플. 기본값은 Exception.
            logger_name (str | None, optional): 사용할 로거 이름. 기본값은 None.
            jitter (bool, optional): Equal Jitter 활성화 여부. 기본값은 True.

        Raises:
            ValueError: ``max_retries``가 음수이거나 ``base_delay``·``max_delay``가 음수인 경우.
        """
        # 1. 재시도 정책 파라미터 범위 검증 및 속성 바인딩
        if max_retries < 0:
            raise ValueError(f"max_retries는 0 이상이어야 합니다: {max_retries!r}")
        if base_delay < 0 or max_delay < 0:
            raise ValueError(
                f"base_delay와 max_delay는 0 이상이어야 합니다: base={base_delay!r}, max={max_delay!r}"
            )
        self.max_retries: int = max_retries
        self.base_delay: float = base_delay
        self.backoff_factor: float = backoff_factor
        self.max_delay: float = max_delay
        self.exceptions: type[Exception] | tuple[type[Exception], ...] = exceptions
        self.logger_name: str | None = logger_name
        self.jitter: bool = jitter

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """대상 함수의 동기/비동기 여부에 맞춰 재시도 래퍼를 생성한다.

        Args:
            func (Callable[..., Any]): 데코레이팅할 원본 함수 또는 코루틴 함수.

        Returns:
            Callable[..., Any]: 재시도 정책이 결합된 래퍼 함수.
        """
        # 1. 인스턴스 변이 없이 로거 이름을 지역 변수로 확정해 클로저에 캡처
        resolved_logger_name = self.logger_name or func.__module__

        # 2. 코루틴 여부에 따라 비동기/동기 래퍼 분기 반환
        if inspect.iscoroutinefunction(func):
            return self._create_async_wrapper(func, resolved_logger_name)
        return self._create_sync_wrapper(func, resolved_logger_name)

    def _calculate_delay(
        self,
        attempt: int,
        retry_after: float | None = None,
    ) -> float:
        """현재 재시도 차수와 서버 권장 Retry-After를 반영한 대기 시간(초)을 산출한다."""
        # 1. max_delay 상한이 적용된 지수 백오프 기본값 계산
        capped = min(
            self.max_delay,
            self.base_delay * (self.backoff_factor ** (attempt - 1)),
        )

        # 2. jitter 정책 분기 (False면 확정 대기, True면 Equal Jitter 적용)
        if not self.jitter:
            delay = capped
        else:
            delay = capped * 0.5 + random.uniform(0.0, capped * 0.5)

        # 3. RateLimitError 등의 retry_after가 양수이면 하한선으로 존중하되 max_delay 초과 방지
        if retry_after is not None and retry_after > 0:
            delay = min(max(delay, retry_after), self.max_delay)

        return round(delay, 2)

    def _log_retry(
        self,
        logger: logging.Logger,
        func_name: str,
        attempt: int,
        error: Exception,
        next_delay: float,
    ) -> None:
        """재시도 예정 사실과 다음 대기 시간을 WARNING 레벨로 기록한다."""
        # 1. 예외 상세를 민감 정보 마스킹 후 경고 로깅
        error_detail = _format_error_detail(error)
        logger.warning(
            f"[{func_name}] RETRY ({attempt}/{self.max_retries}) | "
            f"Error: {error_detail} | Next Retry in {next_delay:.2f}s"
        )

    def _log_giveup(
        self,
        logger: logging.Logger,
        func_name: str,
        error: Exception,
        attempt: int = 0,
        should_retry: bool = True,
    ) -> None:
        """재시도 불가 또는 최대 횟수 소진 시 ERROR 레벨로 최종 실패를 기록한다."""
        # 1. 최종 실패 예외 상세를 마스킹 후 중단 사유(즉시 중단 vs 최대 재시도 소진)별 메시지 구성
        error_detail = _format_error_detail(error)
        if not should_retry:
            reason = (
                "ABORTED without retry (should_retry=False)"
                if attempt == 0
                else f"ABORTED after {attempt} retries (should_retry=False)"
            )
        else:
            reason = f"GAVE UP after {self.max_retries} retries"
        logger.error(f"[{func_name}] {reason} | Final Error: {error_detail}")

    def _create_sync_wrapper(
        self,
        func: Callable[..., Any],
        resolved_logger_name: str,
    ) -> Callable[..., Any]:
        """동기 함수용 재시도 래퍼 클로저를 생성한다."""
        func_name = func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 1. 최초 실행(0회차) + 최대 max_retries회 재시도 루프 수행
            logger = LogManager.get_logger(resolved_logger_name)
            for attempt in range(self.max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except self.exceptions as exc:
                    should_retry_attr = bool(getattr(exc, "should_retry", True))
                    if attempt == self.max_retries or not should_retry_attr:
                        self._log_giveup(
                            logger,
                            func_name,
                            exc,
                            attempt=attempt,
                            should_retry=should_retry_attr,
                        )
                        raise

                    retry_after = _extract_retry_after(exc)
                    delay = self._calculate_delay(attempt + 1, retry_after=retry_after)
                    self._log_retry(logger, func_name, attempt + 1, exc, delay)
                    time.sleep(delay)

            raise RuntimeError(f"{func_name} 재시도 루프가 예기치 않게 종료되었습니다.")

        return wrapper

    def _create_async_wrapper(
        self,
        func: Callable[..., Any],
        resolved_logger_name: str,
    ) -> Callable[..., Any]:
        """비동기 코루틴 함수용 재시도 래퍼 클로저를 생성한다."""
        func_name = func.__qualname__

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 1. 최초 실행(0회차) + 최대 max_retries회 비동기 재시도 루프 수행
            logger = LogManager.get_logger(resolved_logger_name)
            for attempt in range(self.max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except self.exceptions as exc:
                    should_retry_attr = bool(getattr(exc, "should_retry", True))
                    if attempt == self.max_retries or not should_retry_attr:
                        self._log_giveup(
                            logger,
                            func_name,
                            exc,
                            attempt=attempt,
                            should_retry=should_retry_attr,
                        )
                        raise

                    retry_after = _extract_retry_after(exc)
                    delay = self._calculate_delay(attempt + 1, retry_after=retry_after)
                    self._log_retry(logger, func_name, attempt + 1, exc, delay)
                    await asyncio.sleep(delay)

            raise RuntimeError(f"{func_name} 비동기 재시도 루프가 예기치 않게 종료되었습니다.")

        return wrapper


retry = RetryDecorator  # 함수 데코레이터 스타일 사용 편의용 별칭


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _extract_retry_after(exc: Exception) -> float | None:
    """예외 객체에 유효한 수치형 retry_after 속성이 있으면 float로 추출한다."""
    # 1. RateLimitError 등 retry_after 속성의 수치형 여부 검증 (bool 제외)
    raw_value = getattr(exc, "retry_after", None)
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        return float(raw_value)
    return None


def _format_error_detail(error: Exception) -> Any:
    """재시도 로그 출력 전 예외 상세에서 민감 정보를 마스킹한다."""
    # 1. AriaError는 구조화 딕셔너리 재귀 마스킹, 일반 예외는 텍스트 패턴 마스킹 적용
    if isinstance(error, AriaError):
        return sanitize_value(error.to_dict())
    return mask_sensitive_text(str(error))
