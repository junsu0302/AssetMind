"""aiohttp 기반 비동기 HTTP 클라이언트 어댑터(AsyncHttpAdapter)를 제공하는 모듈."""

import asyncio
from types import TracebackType
from typing import Any, Self

import aiohttp

from src.common.decorators import log_decorator, retry
from src.common.sanitize import mask_sensitive_text
from src.exceptions import AuthError, HttpError, NetworkConnectionError, RateLimitError


# ==============================================================================
# Public API Classes
# ==============================================================================
class AsyncHttpAdapter:
    """aiohttp를 사용해 IHttpClient 프로토콜을 구조적으로 준수하는 비동기 HTTP 어댑터.

    외부 API 통신을 전담하며, 네트워크·HTTP 상태 코드 예외를 재시도 정책에 맞는
    도메인 예외(NetworkConnectionError, HttpError, RateLimitError, AuthError)로 변환한다.

    Attributes:
        max_connection_limit (int): TCP 커넥션 풀 최대 동시 연결 수.
        dns_cache_ttl (int): DNS 캐시 유지 시간(초).
        total_timeout_seconds (float): 전체 HTTP 요청 타임아웃(초).
        connect_timeout_seconds (float): TCP 연결 타임아웃(초).
    """

    def __init__(
        self,
        max_connection_limit: int = 30,
        dns_cache_ttl: int = 300,
        total_timeout_seconds: float = 30.0,
        connect_timeout_seconds: float = 10.0,
    ) -> None:
        """AsyncHttpAdapter 인스턴스를 초기화한다.

        Args:
            max_connection_limit (int, optional): 커넥션 풀 최대 연결 수. 기본값은 30.
            dns_cache_ttl (int, optional): DNS 캐시 TTL(초). 기본값은 300.
            total_timeout_seconds (float, optional): 전체 요청 타임아웃(초). 기본값은 30.0.
            connect_timeout_seconds (float, optional): 연결 타임아웃(초). 기본값은 10.0.
        """
        # 1. 커넥션 풀·타임아웃 정책 바인딩 및 지연 세션 상태 초기화
        self.max_connection_limit: int = max_connection_limit
        self.dns_cache_ttl: int = dns_cache_ttl
        self.total_timeout_seconds: float = total_timeout_seconds
        self.connect_timeout_seconds: float = connect_timeout_seconds
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> Self:
        """비동기 컨텍스트 진입 시 HTTP 세션을 준비한다.

        Returns:
            Self: 세션이 초기화된 현재 어댑터 인스턴스.
        """
        # 1. 내부 aiohttp 세션 사전 확보 후 인스턴스 반환
        await self._get_session()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """비동기 컨텍스트 종료 시 활성 세션을 안전하게 닫는다.

        Args:
            exc_type (type[BaseException] | None): 발생한 예외 타입.
            exc_val (BaseException | None): 발생한 예외 인스턴스.
            exc_tb (TracebackType | None): 예외 트레이스백 정보.
        """
        # 1. 보유 세션 및 커넥션 풀 리소스 해제
        await self.close()

    async def close(self) -> None:
        """사용 중인 aiohttp 세션을 종료하고 커넥션 리소스를 반환한다."""
        # 1. 열려 있는 세션 종료 후 재진입 안전을 위해 참조 초기화
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    @log_decorator(logger_name="HTTP")
    @retry(
        max_retries=3,
        base_delay=0.5,
        backoff_factor=2.0,
        exceptions=(NetworkConnectionError, HttpError, asyncio.TimeoutError),
    )
    async def get(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """비동기 HTTP GET 요청을 수행하고 파싱된 응답 페이로드를 반환한다.

        Args:
            url (str): 요청 대상 엔드포인트 URL.
            headers (dict[str, Any] | None, optional): HTTP 요청 헤더. 기본값은 None.
            params (dict[str, Any] | None, optional): URL 쿼리 파라미터. 기본값은 None.

        Returns:
            Any: Content-Type이 JSON이면 파싱된 객체, 그 외에는 텍스트 문자열.

        Raises:
            AuthError: HTTP 401/403 인증·인가 실패 시 (재시도 안 함).
            RateLimitError: HTTP 429 한도 초과가 최대 재시도 후에도 지속된 경우.
            HttpError: HTTP 4xx(즉시 실패) 또는 5xx(재시도 소진) 오류 발생 시.
            NetworkConnectionError: 물리적 네트워크 장애 또는 타임아웃 소진 시.
        """
        # 1. 세션 획득 및 GET 호출 후 응답 상태 검증·파싱
        session = await self._get_session()
        try:
            async with session.get(url, headers=headers, params=params) as response:
                return await self._handle_response(response, url, "GET")
        except (TimeoutError, aiohttp.ClientError) as exc:
            # 2. 인프라 예외에 포함된 민감 정보(API 키·토큰)를 마스킹해 도메인 예외로 래핑
            safe_url = mask_sensitive_text(url)
            safe_err = mask_sensitive_text(str(exc))
            raise NetworkConnectionError(
                f"GET 요청 실패 ({safe_url}): {safe_err}",
                url=safe_url,
                original_exception=exc,
            ) from exc

    @log_decorator(logger_name="HTTP")
    @retry(
        max_retries=3,
        base_delay=0.5,
        backoff_factor=2.0,
        exceptions=(NetworkConnectionError, HttpError, asyncio.TimeoutError),
    )
    async def post(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        """비동기 HTTP POST 요청을 수행하고 파싱된 응답 페이로드를 반환한다.

        Args:
            url (str): 요청 대상 엔드포인트 URL.
            headers (dict[str, Any] | None, optional): HTTP 요청 헤더. 기본값은 None.
            data (dict[str, Any] | None, optional): JSON 요청 바디 데이터. 기본값은 None.

        Returns:
            Any: Content-Type이 JSON이면 파싱된 객체, 그 외에는 텍스트 문자열.

        Raises:
            AuthError: HTTP 401/403 인증·인가 실패 시 (재시도 안 함).
            RateLimitError: HTTP 429 한도 초과가 최대 재시도 후에도 지속된 경우.
            HttpError: HTTP 4xx(즉시 실패) 또는 5xx(재시도 소진) 오류 발생 시.
            NetworkConnectionError: 물리적 네트워크 장애 또는 타임아웃 소진 시.
        """
        # 1. 세션 획득 및 JSON POST 호출 후 응답 상태 검증·파싱
        session = await self._get_session()
        try:
            async with session.post(url, headers=headers, json=data) as response:
                return await self._handle_response(response, url, "POST")
        except (TimeoutError, aiohttp.ClientError) as exc:
            # 2. 인프라 예외에 포함된 민감 정보(API 키·토큰)를 마스킹해 도메인 예외로 래핑
            safe_url = mask_sensitive_text(url)
            safe_err = mask_sensitive_text(str(exc))
            raise NetworkConnectionError(
                f"POST 요청 실패 ({safe_url}): {safe_err}",
                url=safe_url,
                original_exception=exc,
            ) from exc

    async def _get_session(self) -> aiohttp.ClientSession:
        """재사용 가능한 aiohttp.ClientSession을 지연 생성해 반환한다."""
        # 1. 미초기화 또는 종료 상태이면 커넥션 풀·타임아웃 설정으로 새 세션 생성
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit=self.max_connection_limit,
                ttl_dns_cache=self.dns_cache_ttl,
                use_dns_cache=True,
            )
            timeout = aiohttp.ClientTimeout(
                total=self.total_timeout_seconds,
                connect=self.connect_timeout_seconds,
            )
            self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._session

    async def _handle_response(
        self,
        response: aiohttp.ClientResponse,
        url: str,
        method: str,
    ) -> Any:
        """HTTP 상태 코드를 분류해 적절한 도메인 예외를 발생시키거나 페이로드를 파싱한다."""
        # 1. HTTP 4xx/5xx 상태 코드별 민감 정보 마스킹 및 재시도 정책 분기
        if response.status >= 400:
            safe_url = mask_sensitive_text(url)
            safe_body = mask_sensitive_text(await response.text())

            if response.status in (401, 403):
                raise AuthError(
                    message=f"HTTP {response.status} 인증 에러 ({method} {safe_url}): {safe_body}",
                    status_code=response.status,
                )
            if response.status == 429:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                raise RateLimitError(
                    message=f"HTTP 429 요청 한도 초과 ({method} {safe_url}): {safe_body}",
                    retry_after=retry_after,
                )
            if response.status >= 500:
                raise HttpError(
                    message=f"HTTP {response.status} 서버 에러 ({method} {safe_url}): {safe_body}",
                    status_code=response.status,
                    response_body=safe_body,
                    should_retry=True,
                )
            raise HttpError(
                message=f"HTTP {response.status} 클라이언트 에러 ({method} {safe_url}): {safe_body}",
                status_code=response.status,
                response_body=safe_body,
                should_retry=False,
            )

        # 2. 정상 응답 파싱 (JSON 우선, 파싱 실패 또는 비-JSON은 원문 텍스트 반환)
        try:
            content_type = response.headers.get("Content-Type", "").lower()
            if "application/json" in content_type:
                return await response.json()
            return await response.text()
        except (ValueError, aiohttp.ContentTypeError):
            return await response.text()


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _parse_retry_after(header_value: str | None) -> int | None:
    """Retry-After 응답 헤더 문자열에서 비음수 정수 대기 시간(초)을 파싱한다."""
    # 1. 헤더 부재 또는 비숫자 값(HTTP-date 포함)은 None 반환으로 지수 백오프 폴백 허용
    if not header_value:
        return None
    stripped = header_value.strip()
    if not (stripped.isascii() and stripped.isdigit()):
        return None
    return int(stripped)
