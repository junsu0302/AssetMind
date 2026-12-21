"""작업 명세(ResolvedJobSpec)와 공급자 시크릿 설정으로 Extractor 인스턴스를 조립하는 팩토리."""

import threading
from collections.abc import Callable, Mapping
from typing import Any

from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import ResolvedJobSpec
from src.common.interfaces import IAuthStrategy, IHttpClient
from src.config.secrets import (
    BaseSecretSettings,
    ECOSSettings,
    FREDSettings,
    KISSettings,
    UPBITSettings,
    validate_provider_settings,
)
from src.exceptions import ConfigurationError, ExtractorError
from src.extractor.providers.abstract_extractor import AbstractExtractor

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_AuthStrategyBuilder = Callable[[Any], IAuthStrategy]  # 공급자 시크릿으로 인증 전략을 지연 조립하는 빌더 시그니처
_ExtractorBuilder = Callable[..., AbstractExtractor]  # 공급자별 구체 수집기를 지연 조립하는 빌더 시그니처


# ==============================================================================
# Public API Classes
# ==============================================================================
class ExtractorFactory:
    """공급자 시크릿 맵을 보유하고 인증 전략을 스레드 안전하게 캐싱해 수집기를 조립하는 팩토리.

    Attributes:
        _provider_settings (dict[str, BaseSecretSettings | None]): 공급자별 시크릿 설정 맵.
        _auth_cache (dict[str, IAuthStrategy]): 공급자별 지연 생성·공유 인증 전략 캐시.
    """

    def __init__(self, provider_settings: Mapping[str, BaseSecretSettings | None]) -> None:
        """ExtractorFactory 인스턴스를 초기화한다.

        Args:
            provider_settings (Mapping[str, BaseSecretSettings | None]): 대문자 공급자명을 키로 하는
                시크릿 설정 모델 맵 (무인증 공개 공급자는 생략 또는 None 허용).
        """
        # 1. 공급자 시크릿 매핑 정규화 및 스레드 안전 인증 전략 캐시 초기화
        self._provider_settings: dict[str, BaseSecretSettings | None] = {
            str(k).strip().upper(): v for k, v in provider_settings.items()
        }
        self._auth_cache: dict[str, IAuthStrategy] = {}
        self._auth_lock: threading.Lock = threading.Lock()

    @log_decorator()
    def create_extractor(
        self,
        job_spec: ResolvedJobSpec,
        http_client: IHttpClient,
    ) -> AbstractExtractor:
        """ResolvedJobSpec과 HTTP 클라이언트로 구체 AbstractExtractor 인스턴스를 생성한다.

        Args:
            job_spec (ResolvedJobSpec): 카탈로그에서 전개된 단건 수집 작업 명세.
            http_client (IHttpClient): 수집기들이 공유할 비동기 HTTP 클라이언트.

        Returns:
            AbstractExtractor: 의존성 주입이 완료된 구체 수집기 인스턴스.

        Raises:
            ExtractorError: 미지원 공급자이거나 수집기 초기화에 실패한 경우.
            ConfigurationError: 필수 공급자 시크릿이 누락되었거나 타입이 불일치하는 경우.
        """
        # 1. 공급자 대문자 정규화 및 지원 빌더 존재 확인
        provider = job_spec.provider.strip().upper()
        builder = _EXTRACTOR_BUILDERS.get(provider)
        if builder is None:
            raise ExtractorError(f"지원하지 않는 제공자입니다: '{provider}'")

        # 2. 공용 검증기(validate_provider_settings)로 필수 시크릿·타입 일괄 Fail-Fast 검증
        validate_provider_settings([provider], self._provider_settings)
        settings = self._provider_settings.get(provider)

        # 3. 필요 시 공유 인증 전략 확보 후 등록된 빌더로 구체 수집기 조립
        try:
            auth_strategy = self._get_or_create_auth(provider, settings)
            if auth_strategy is not None:
                return builder(http_client, settings, job_spec, auth_strategy)
            return builder(http_client, settings, job_spec)
        except (ConfigurationError, ExtractorError):
            raise
        except Exception as exc:
            raise ExtractorError(
                f"'{provider}' 수집기 초기화에 실패했습니다: {exc}",
                original_exception=exc,
            ) from exc

    def _get_or_create_auth(
        self,
        provider: str,
        settings: BaseSecretSettings | None,
    ) -> IAuthStrategy | None:
        """인증 전략이 등록된 공급자의 IAuthStrategy를 스레드 안전하게 지연 생성·캐싱한다."""
        # 1. 인증 전략이 불필요한 공급자는 None 반환
        auth_builder = _AUTH_STRATEGY_BUILDERS.get(provider)
        if auth_builder is None:
            return None

        # 2. Double-Checked Locking으로 공급자당 단일 인증 전략 인스턴스 보장
        cached = self._auth_cache.get(provider)
        if cached is not None:
            return cached
        with self._auth_lock:
            cached = self._auth_cache.get(provider)
            if cached is None:
                cached = auth_builder(settings)
                self._auth_cache[provider] = cached
            return cached


# ==============================================================================
# Internal Helper Functions & Provider Builder Registry
# ==============================================================================
def _build_kis_auth_strategy(settings: Any) -> IAuthStrategy:
    """KIS OAuth2 인증 전략을 지연 임포트해 인스턴스화한다."""
    # 1. PyJWT 등 인증 전용 의존성 격리를 위해 KISAuthStrategy 지연 임포트
    from src.extractor.adapters.auth import KISAuthStrategy

    return KISAuthStrategy(settings)


def _build_upbit_auth_strategy(settings: Any) -> IAuthStrategy:
    """UPBIT 선택적 JWT 인증 전략을 지연 임포트해 인스턴스화한다."""
    # 1. PyJWT 의존성 격리를 위해 UPBITAuthStrategy 지연 임포트
    from src.extractor.adapters.auth import UPBITAuthStrategy

    return UPBITAuthStrategy(settings)


def _build_kis_extractor(
    http_client: IHttpClient,
    settings: KISSettings,
    job_spec: ResolvedJobSpec,
    auth_strategy: IAuthStrategy,
) -> AbstractExtractor:
    """공유 KIS OAuth2 인증 전략으로 KISExtractor를 지연 임포트·조립한다."""
    # 1. KIS 수집기 지연 임포트 및 의존성 주입
    from src.extractor.providers.kis_extractor import KISExtractor

    return KISExtractor(
        http_client=http_client,
        auth_strategy=auth_strategy,
        kis_settings=settings,
        job_spec=job_spec,
    )


def _build_upbit_extractor(
    http_client: IHttpClient,
    settings: UPBITSettings,
    job_spec: ResolvedJobSpec,
    auth_strategy: IAuthStrategy,
) -> AbstractExtractor:
    """공유 UPBIT 선택적 JWT 인증 전략으로 UPBITExtractor를 지연 임포트·조립한다."""
    # 1. UPBIT 수집기 지연 임포트 및 의존성 주입
    from src.extractor.providers.upbit_extractor import UPBITExtractor

    return UPBITExtractor(
        http_client=http_client,
        auth_strategy=auth_strategy,
        upbit_settings=settings,
        job_spec=job_spec,
    )


def _build_fred_extractor(
    http_client: IHttpClient,
    settings: FREDSettings,
    job_spec: ResolvedJobSpec,
) -> AbstractExtractor:
    """FREDSettings로 FREDExtractor를 지연 임포트·조립한다."""
    # 1. FRED 수집기 지연 임포트 및 의존성 주입
    from src.extractor.providers.fred_extractor import FREDExtractor

    return FREDExtractor(http_client=http_client, fred_settings=settings, job_spec=job_spec)


def _build_ecos_extractor(
    http_client: IHttpClient,
    settings: ECOSSettings,
    job_spec: ResolvedJobSpec,
) -> AbstractExtractor:
    """ECOSSettings로 ECOSExtractor를 지연 임포트·조립한다."""
    # 1. ECOS 수집기 지연 임포트 및 의존성 주입
    from src.extractor.providers.ecos_extractor import ECOSExtractor

    return ECOSExtractor(http_client=http_client, ecos_settings=settings, job_spec=job_spec)


_AUTH_STRATEGY_BUILDERS: dict[str, _AuthStrategyBuilder] = {  # 공급자 식별자 → 인증 전략 빌더 매핑
    "KIS": _build_kis_auth_strategy,
    "UPBIT": _build_upbit_auth_strategy,
}
_EXTRACTOR_BUILDERS: dict[str, _ExtractorBuilder] = {  # 공급자 식별자 → 수집기 빌더 매핑
    "KIS": _build_kis_extractor,
    "UPBIT": _build_upbit_extractor,
    "FRED": _build_fred_extractor,
    "ECOS": _build_ecos_extractor,
}
