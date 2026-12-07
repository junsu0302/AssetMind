"""HTTP 클라이언트 및 API 인증 전략의 구조적 계약(Protocol)을 정의한다."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


# ==============================================================================
# Public API Protocols
# ==============================================================================
@runtime_checkable
class IHttpClient(Protocol):
    """비동기 HTTP 통신 어댑터의 최소 구조적 계약 프로토콜."""

    async def get(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """비동기 GET 요청을 수행한다.

        Args:
            url (str): 요청 대상 URL.
            headers (dict[str, Any] | None, optional): HTTP 요청 헤더.
            params (dict[str, Any] | None, optional): URL 쿼리 파라미터.

        Returns:
            Any: HTTP 응답 페이로드 또는 응답 객체.
        """
        ...

    async def post(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        """비동기 POST 요청을 수행한다.

        Args:
            url (str): 요청 대상 URL.
            headers (dict[str, Any] | None, optional): HTTP 요청 헤더.
            data (dict[str, Any] | None, optional): 요청 바디 데이터.

        Returns:
            Any: HTTP 응답 페이로드 또는 응답 객체.
        """
        ...

    async def close(self) -> None:
        """보유 중인 비동기 HTTP 커넥션 및 세션을 안전하게 종료한다."""
        ...


@runtime_checkable
class IAuthStrategy(Protocol):
    """외부 API 인증 토큰 발급·갱신 전략의 최소 구조적 계약 프로토콜."""

    async def get_token(self, http_client: IHttpClient) -> str:
        """유효한 API 인증 토큰 또는 서명 문자열을 반환한다.

        Args:
            http_client (IHttpClient): 토큰 발급·갱신 요청에 사용할 HTTP 클라이언트.

        Returns:
            str: 외부 API 요청 인증에 사용할 토큰 문자열.
        """
        ...
