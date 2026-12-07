"""전개된 작업 명세와 시크릿 설정을 바탕으로 외부 API 수집을 오케스트레이션하는 서비스 계층."""

from collections.abc import Mapping
from types import TracebackType
from typing import Any, Self

from src.common.dtos import ExtractedDTO, RequestDTO, ResolvedJobSpec
from src.common.interfaces import IHttpClient
from src.common.log import LogManager
from src.config.secrets import BaseSecretSettings, validate_provider_settings
from src.exceptions import (
    AriaError,
    ConfigErrorCode,
    ConfigurationError,
    ExtractorError,
)
from src.extractor.extractor_factory import ExtractorFactory
from src.extractor.providers.abstract_extractor import AbstractExtractor


# ==============================================================================
# Public API Classes
# ==============================================================================
class ExtractorService:
    """수집 작업 명세(ResolvedJobSpec)와 시크릿을 팩토리에 전달해 수집을 실행하는 서비스.

    Attributes:
        _job_specs (dict[str, ResolvedJobSpec]): 실행 가능한 작업 명세 맵.
        _factory (ExtractorFactory): 구체 수집기 조립 팩토리.
        _extractor_cache (dict[str, AbstractExtractor]): job_id별 생성된 수집기 재사용 캐시.
        _logger (logging.Logger): 서비스 로거.
        _http_client (IHttpClient | None): 비동기 HTTP 커넥션 어댑터(Protocol).
        _owns_client (bool): 컨텍스트 종료 시 HTTP 클라이언트 직접 해제 여부.
    """

    def __init__(
        self,
        job_specs: Mapping[str, ResolvedJobSpec],
        provider_settings: Mapping[str, BaseSecretSettings | None],
        http_client: IHttpClient | None = None,
    ) -> None:
        """ExtractorService 인스턴스를 초기화하고 필수 시크릿 정합성을 사전 검증한다.

        Args:
            job_specs (Mapping[str, ResolvedJobSpec]): 카탈로그에서 전개된 작업 명세 맵.
            provider_settings (Mapping[str, BaseSecretSettings | None]): 공급자별 시크릿 설정 맵.
            http_client (IHttpClient | None, optional): 외부 주입 HTTP 클라이언트(Protocol).
                None이면 비동기 컨텍스트 진입 시 기본 어댑터를 내부에서 지연 생성한다.

        Raises:
            ConfigurationError: 작업 명세에 필요한 공급자 시크릿이 누락되거나 타입이 불일치한 경우.
        """
        # 1. 작업 명세에 필요한 공급자 시크릿 존재·타입 정합성 사전 검증 (Fail-Fast)
        validate_provider_settings(
            (spec.provider for spec in job_specs.values()),
            provider_settings,
        )

        # 2. 작업 명세·팩토리·캐시 및 HTTP 클라이언트 소유권 초기화
        self._job_specs: dict[str, ResolvedJobSpec] = dict(job_specs)
        self._factory = ExtractorFactory(provider_settings=provider_settings)
        self._extractor_cache: dict[str, AbstractExtractor] = {}
        self._logger = LogManager.get_logger("ExtractorService")

        self._success_count: int = 0
        self._fail_count: int = 0
        self._failed_jobs: list[str] = []

        if http_client is not None:
            self._http_client: IHttpClient | None = http_client
            self._owns_client = False
        else:
            self._http_client = None
            self._owns_client = True

    async def __aenter__(self) -> Self:
        """비동기 컨텍스트 진입 시 내부 HTTP 클라이언트를 지연 초기화한다.

        Returns:
            Self: HTTP 클라이언트가 준비된 현재 서비스 인스턴스.
        """
        # 1. 소유 클라이언트 미생성 상태면 기본 AsyncHttpAdapter 지연 임포트 후 초기화
        if self._http_client is None and self._owns_client:
            from src.extractor.adapters.http_client import AsyncHttpAdapter

            self._http_client = AsyncHttpAdapter()
            self._logger.info("ExtractorService 내부 HTTP 클라이언트를 초기화합니다.")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """비동기 컨텍스트 종료 시 소유 HTTP 클라이언트 세션을 안전하게 닫고 캐시를 정리한다.

        Args:
            exc_type (type[BaseException] | None): 컨텍스트 내부에서 발생한 예외 타입.
            exc_val (BaseException | None): 컨텍스트 내부에서 발생한 예외 인스턴스.
            exc_tb (TracebackType | None): 예외 트레이스백 객체.
        """
        # 1. 내부 생성 클라이언트 해제 및 재진입 안전을 위한 참조·수집기 캐시 초기화
        if self._owns_client and self._http_client is not None:
            try:
                await self._http_client.close()
                self._logger.info("ExtractorService 내부 HTTP client 종료.")
            finally:
                self._http_client = None
                self._extractor_cache.clear()

    async def extract_job(
        self,
        job_id: str,
        override_params: dict[str, Any] | None = None,
    ) -> ExtractedDTO:
        """단일 수집 작업을 실행하고 표준 ExtractedDTO를 반환하며 성공·실패를 자체 집계한다.

        Args:
            job_id (str): 실행할 작업 고유 식별자.
            override_params (dict[str, Any] | None, optional): 런타임 덮어쓰기 파라미터 맵.

        Returns:
            ExtractedDTO: 표준 메타데이터와 원천 데이터를 포함한 결과 객체.

        Raises:
            RuntimeError: 비동기 컨텍스트 진입 전 HTTP 클라이언트가 미초기화된 경우.
            ConfigurationError: job_id에 대응하는 작업 명세가 없는 경우.
            ExtractorError: 수집기 조립 또는 API 수집 중 오류가 발생한 경우.
        """
        # 1. HTTP 클라이언트 활성 상태 및 작업 명세 존재 검증
        if self._http_client is None:
            raise RuntimeError(
                "HTTP Client is not initialized. Use 'async with ExtractorService(...) as service:' pattern."
            )

        job_spec = self._job_specs.get(job_id)
        if job_spec is None:
            raise ConfigurationError(
                f"Job ID '{job_id}'를 찾을 수 없습니다.",
                key_name="job_id",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )

        # 2. 수집기 캐시 조회·생성 → 런타임 오버라이드만 전달해 실행 → 자체 성공·실패 집계
        try:
            extractor = self._extractor_cache.get(job_id)
            if extractor is None:
                extractor = self._factory.create_extractor(
                    job_spec=job_spec,
                    http_client=self._http_client,
                )
                self._extractor_cache[job_id] = extractor

            request_dto = RequestDTO(
                job_id=job_id,
                params=dict(override_params) if override_params else {},
            )
            response = await extractor.extract(request_dto)
        except ConfigurationError:
            raise
        except AriaError:
            self._fail_count += 1
            self._failed_jobs.append(job_id)
            raise
        except Exception as exc:
            self._fail_count += 1
            self._failed_jobs.append(job_id)
            raise ExtractorError(
                message=f"Job '{job_id}' 작업 중 예상치 못한 오류가 발생.",
                details={
                    "job_id": job_id,
                    "step": "execution_layer",
                    "raw_error_type": type(exc).__name__,
                },
                original_exception=exc,
            ) from exc

        self._success_count += 1
        return response

    def log_batch_summary(self) -> None:
        """누적된 수집 성공·실패 통계와 실패 목록을 출력하고 카운터를 초기화한다."""
        # 1. 정산 요약 및 실패 작업 경고 출력
        total_count = self._success_count + self._fail_count
        self._logger.info(
            f"[Extractor 요약 리포트] 총 {total_count}건 중 성공 {self._success_count}건, 실패 {self._fail_count}건"
        )
        if self._failed_jobs:
            self._logger.warning(f"[EXTRACT_WARN] 수집 실패한 Job ID 목록: {self._failed_jobs}")

        # 2. 다음 배치를 위한 누적 카운터 초기화
        self._success_count = 0
        self._fail_count = 0
        self._failed_jobs.clear()
