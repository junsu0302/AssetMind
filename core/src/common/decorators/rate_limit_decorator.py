"""클라이언트 사이드 Throttling과 Fail-Fast 대기 시간 제어를 제공하는 속도 제한 데코레이터."""

import asyncio
import functools
import inspect
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from src.common.log import LogManager
from src.exceptions import AriaError, RateLimitError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_buckets: dict[str, "RateLimitBucket"] = {}  # 버킷 키별 공유 속도 제한 인스턴스 저장소
_buckets_lock: threading.Lock = threading.Lock()  # 전역 버킷 저장소 스레드 안전 보호 락


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
class RateLimitBucket:
    """단조 시계(monotonic)와 스레드 락으로 개별 속도 제한 구역 상태를 관리하는 버킷.

    Attributes:
        limit (int): 허용 기간(period) 내 최대 호출 횟수.
        period (float): 슬라이딩 윈도우 기간(초).
        timestamps (deque[float]): 예약된 호출 시각(monotonic 초) 큐.
    """

    def __init__(self, limit: int, period: float) -> None:
        """RateLimitBucket 인스턴스를 초기화한다.

        Args:
            limit (int): 허용 기간 내 최대 호출 횟수(1 이상).
            period (float): 슬라이딩 윈도우 기간(초, 0 초과).

        Raises:
            ValueError: ``limit``이 0 이하이거나 ``period``가 0 이하인 경우.
        """
        # 1. 제한 정책 범위 검증 및 단조 시계 큐·단일 스레드 락 초기화
        if limit <= 0:
            raise ValueError(f"limit은 양의 정수여야 합니다: {limit!r}")
        if period <= 0:
            raise ValueError(f"period는 양수여야 합니다: {period!r}")
        self.limit: int = limit
        self.period: float = period
        self.timestamps: deque[float] = deque()
        self._lock: threading.Lock = threading.Lock()

    def _cleanup(self, now: float) -> None:
        """현재 단조 시각 기준으로 윈도우를 벗어난 만료 타임스탬프를 제거한다."""
        # 1. period를 초과해 경과한 과거 타임스탬프 순차 제거
        cutoff = now - self.period
        while self.timestamps and self.timestamps[0] <= cutoff:
            self.timestamps.popleft()

    def get_wait_time(self, max_wait_seconds: float | None = None) -> float:
        """현재 호출의 대기 시간(초)을 스레드 안전하게 계산하고 허용 범위 내 슬롯을 예약한다.

        락 내부에서는 절대로 sleep하지 않고 산술 계산과 큐 갱신만 원자적으로 수행한다.

        Args:
            max_wait_seconds (float | None, optional): 최대 허용 대기 시간(초).
                지정 시 산출된 대기 시간이 이를 초과하면 슬롯을 예약하지 않고 반환한다.

        Returns:
            float: 즉시 실행 가능 시 0.0, 한도 초과 시 대기해야 할 초 단위 지연 시간.
        """
        # 1. 단일 스레드 락 내부에서 monotonic 시계 기반 대기 시간 계산
        with self._lock:
            now = time.monotonic()
            self._cleanup(now)

            if len(self.timestamps) < self.limit:
                if not self.timestamps or self.timestamps[-1] <= now:
                    wait_time = 0.0
                else:
                    earliest_available = self.timestamps[-1] + (self.period / self.limit)
                    wait_time = max(0.0, earliest_available - now)
            else:
                reference_timestamp = self.timestamps[-self.limit]
                wait_time = max(0.0, (reference_timestamp + self.period) - now)

            # 2. 허용 대기 시간 이내인 경우에만 실행 슬롯 예약 (거부 호출의 버킷 오염 방지)
            if max_wait_seconds is None or wait_time <= max_wait_seconds:
                self.timestamps.append(now + wait_time)
            return wait_time


class RateLimitDecorator:
    """동기·비동기 함수 호출에 슬라이딩 윈도우 속도 제한을 적용하는 데코레이터.

    Attributes:
        limit (int): 허용 기간 내 최대 호출 횟수.
        period (float): 제한 윈도우 기간(초).
        bucket_key (str | None): 전역 버킷 공유 키. 미지정 시 대상 함수의 ``__qualname__`` 사용.
        max_wait_seconds (float): 최대 대기 허용 시간(초). 초과 시 ``RateLimitError`` 발생.
        bucket (RateLimitBucket | None): 전역 저장소 대신 직접 주입해 사용할 전용 버킷 인스턴스.
    """

    def __init__(
        self,
        limit: int = 10,
        period: float = 1.0,
        bucket_key: str | None = None,
        max_wait_seconds: float = 120.0,
        bucket: RateLimitBucket | None = None,
    ) -> None:
        """RateLimitDecorator 정책 및 선택적 전용 버킷을 초기화한다.

        Args:
            limit (int, optional): 허용 호출 횟수. 기본값은 10.
            period (float, optional): 제한 기간(초). 기본값은 1.0.
            bucket_key (str | None, optional): 제한을 공유할 전역 버킷 키. 기본값은 None.
            max_wait_seconds (float, optional): 최대 대기 허용 시간(초). 기본값은 120.0.
            bucket (RateLimitBucket | None, optional): 명시적으로 주입할 버킷 인스턴스. 기본값은 None.
        """
        # 1. 인스턴스 불변 정책 및 선택적 외부 버킷 바인딩
        self.limit: int = limit
        self.period: float = period
        self.bucket_key: str | None = bucket_key
        self.max_wait_seconds: float = max_wait_seconds
        self.bucket: RateLimitBucket | None = bucket

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """대상 함수의 동기/비동기 여부에 맞춰 속도 제한 래퍼를 반환한다.

        Args:
            func (Callable[..., Any]): 데코레이팅할 원본 함수 또는 코루틴 함수.

        Returns:
            Callable[..., Any]: 속도 제한이 적용된 래퍼 함수.
        """
        # 1. 인스턴스 변이 없이 버킷 키를 지역 변수로 확정해 클로저에 캡처
        resolved_bucket_key = self.bucket_key or func.__qualname__

        # 2. 코루틴 여부에 따라 비동기/동기 래퍼 분기 반환
        if inspect.iscoroutinefunction(func):
            return self._create_async_wrapper(func, resolved_bucket_key)
        return self._create_sync_wrapper(func, resolved_bucket_key)

    def _resolve_bucket(self, resolved_bucket_key: str) -> RateLimitBucket:
        """주입된 전용 버킷이 있으면 반환하고, 없으면 전역 공유 버킷을 조회·생성한다."""
        # 1. 명시적 주입 버킷 우선 사용, 미주입 시 전역 버킷 레지스트리 조회
        if self.bucket is not None:
            return self.bucket
        return _get_bucket(resolved_bucket_key, self.limit, self.period)

    def _log_throttling(
        self,
        func_name: str,
        wait_time: float,
        resolved_bucket_key: str,
    ) -> None:
        """유의미한 대기(0.1초 초과)가 발생했을 때 DEBUG 레벨로 기록한다."""
        # 1. 과도한 로그 노이즈를 피하기 위해 0.1초 초과 대기만 디버그 기록
        if wait_time > 0.1:
            logger = LogManager.get_logger("RateLimit")
            logger.debug(
                f"[{func_name}] Throttling: Waiting {wait_time:.2f}s "
                f"(Bucket: {resolved_bucket_key})"
            )

    def _handle_wait_time(
        self,
        wait_time: float,
        func_name: str,
        resolved_bucket_key: str,
    ) -> None:
        """산출된 대기 시간이 허용 상한을 초과하면 RateLimitError를 발생시킨다."""
        # 1. Fail-Fast 상한 검증
        if wait_time > self.max_wait_seconds:
            raise RateLimitError(
                message=(
                    f"로컬 허용 대기 시간 초과. 최대 허용 대기 시간: {self.max_wait_seconds}s"
                ),
                retry_after=math.ceil(wait_time),
            )

        # 2. 허용 범위 내 대기 발생 시 디버그 로깅
        if wait_time > 0:
            self._log_throttling(func_name, wait_time, resolved_bucket_key)

    def _create_sync_wrapper(
        self,
        func: Callable[..., Any],
        resolved_bucket_key: str,
    ) -> Callable[..., Any]:
        """동기 함수용 속도 제한 래퍼 클로저를 생성한다."""
        func_name = func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 1. 버킷 슬롯 획득 및 동기 대기 구간 (이 구간 오류만 RateLimitError/AriaError 처리)
            try:
                target_bucket = self._resolve_bucket(resolved_bucket_key)
                wait_time = target_bucket.get_wait_time(
                    max_wait_seconds=self.max_wait_seconds
                )
                self._handle_wait_time(wait_time, func_name, resolved_bucket_key)
                if wait_time > 0:
                    time.sleep(wait_time)
            except RateLimitError as exc:
                exc.details.update({"bucket_key": resolved_bucket_key})
                raise
            except Exception as exc:
                raise AriaError(
                    message=f"RateLimitDecorator 실행 중 예기치 못한 오류 발생: {exc}",
                    original_exception=exc,
                    details={"bucket_key": resolved_bucket_key},
                ) from exc

            # 2. 대상 함수 호출은 try 블록 바깥에서 실행하여 모든 도메인 예외를 원형 그대로 전파
            return func(*args, **kwargs)

        return wrapper

    def _create_async_wrapper(
        self,
        func: Callable[..., Any],
        resolved_bucket_key: str,
    ) -> Callable[..., Any]:
        """비동기 코루틴 함수용 속도 제한 래퍼 클로저를 생성한다."""
        func_name = func.__qualname__

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 1. 버킷 슬롯 획득 및 비동기 대기 구간 (락 외부에서 asyncio.sleep 수행)
            try:
                target_bucket = self._resolve_bucket(resolved_bucket_key)
                wait_time = target_bucket.get_wait_time(
                    max_wait_seconds=self.max_wait_seconds
                )
                self._handle_wait_time(wait_time, func_name, resolved_bucket_key)
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
            except RateLimitError as exc:
                exc.details.update({"bucket_key": resolved_bucket_key})
                raise
            except Exception as exc:
                raise AriaError(
                    message=f"RateLimitDecorator 실행 중 예기치 못한 오류 발생: {exc}",
                    original_exception=exc,
                    details={"bucket_key": resolved_bucket_key},
                ) from exc

            # 2. 대상 코루틴 호출은 try 블록 바깥에서 실행하여 모든 도메인 예외를 원형 그대로 전파
            return await func(*args, **kwargs)

        return wrapper


rate_limit = RateLimitDecorator  # 함수 데코레이터 스타일 사용 편의용 별칭


def reset_rate_limit_buckets(bucket_key: str | None = None) -> None:
    """전역 속도 제한 버킷 저장소를 전체 또는 지정된 키 단위로 초기화한다.

    Args:
        bucket_key (str | None, optional): 제거할 특정 버킷 키.
            None이면 등록된 모든 공유 버킷을 초기화한다.
    """
    # 1. 전역 버킷 락 내부에서 단건 제거 또는 전체 초기화 수행
    with _buckets_lock:
        if bucket_key is None:
            _buckets.clear()
        else:
            _buckets.pop(bucket_key, None)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _get_bucket(bucket_key: str, limit: int, period: float) -> RateLimitBucket:
    """전역 버킷 저장소에서 키에 해당하는 공유 버킷을 스레드 안전하게 조회하거나 생성한다."""
    # 1. 전역 버킷 락 내부에서 조회 후 미존재 시 새 RateLimitBucket 생성
    with _buckets_lock:
        bucket = _buckets.get(bucket_key)
        if bucket is None:
            bucket = RateLimitBucket(limit, period)
            _buckets[bucket_key] = bucket
        return bucket
