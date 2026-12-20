"""외부 데이터 프로바이더 및 내부 인프라의 민감 정보(.env / OS 환경변수) 전용 설정 모델을 정의한다."""

import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Self
from urllib.parse import urlparse

from dotenv import dotenv_values
from pydantic import (
    AfterValidator,
    AliasChoices,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from src.config._paths import resolve_env_file
from src.exceptions import ConfigErrorCode, ConfigurationError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_AUTO_ENV_FILE: str = "<auto>"  # 인스턴스화 시점에 resolve_env_file() 지연 평가를 지시하는 센티넬
ENV_SETTINGS_CONFIG: SettingsConfigDict = SettingsConfigDict(  # 모든 시크릿 모델이 공유하는 기본 설정 규격
    env_file=_AUTO_ENV_FILE,
    env_file_encoding="utf-8",
    extra="ignore",
    frozen=True,
    str_strip_whitespace=True,
    validate_by_name=True,
    validate_by_alias=True,
    hide_input_in_errors=True,
)


def _validate_base_url_value(value: str) -> str:
    """API 기본 URL의 http(s) 스킴 및 호스트 유효성을 검증한다."""
    # 1. 공용 HTTP URL 검증 헬퍼 위임
    return _validate_http_url(value, "base_url")


HttpUrlStr = Annotated[str, AfterValidator(_validate_base_url_value)]  # http(s) URL 검증이 내장된 공용 문자열 타입


# ==============================================================================
# Public API Classes
# ==============================================================================
class BaseSecretSettings(BaseSettings):
    """모든 민감 정보 설정 모델이 상속하는 보안 강화 베이스 클래스.

    공개 PydanticBaseSettingsSource API만을 사용해 OS 환경변수 및 .env에서
    명시적 alias만 조회(공백 전용 값 제외)하며, 검증 실패 시 평문 시크릿이
    유출되지 않는 ConfigurationError로 통일 래핑한다.
    """

    model_config = SettingsConfigDict(**ENV_SETTINGS_CONFIG)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """명시적 alias 전용·공백 제외 커스텀 소스로 환경변수 및 .env 소스를 교체한다.

        Args:
            settings_cls (type[BaseSettings]): 대상 설정 모델 클래스.
            init_settings (PydanticBaseSettingsSource): 명시적 생성자 인자 소스.
            env_settings (PydanticBaseSettingsSource): 기본 OS 환경변수 소스(교체 대상).
            dotenv_settings (PydanticBaseSettingsSource): 기본 .env 파일 소스(경로 추출용).
            file_secret_settings (PydanticBaseSettingsSource): 파일 시크릿 소스.

        Returns:
            tuple[PydanticBaseSettingsSource, ...]: 우선순위순 커스텀 설정 소스 튜플.
        """
        # 1. OS 환경변수 및 .env 파일 매핑을 공개 API 기반 커스텀 소스로 감쌈 (센티넬이면 지연 평가)
        env_file = getattr(dotenv_settings, "env_file", cls.model_config.get("env_file"))
        if env_file == _AUTO_ENV_FILE:
            env_file = resolve_env_file()
        env_encoding = getattr(
            dotenv_settings,
            "env_file_encoding",
            cls.model_config.get("env_file_encoding"),
        )
        custom_env_source = _AliasOnlyMappingSource(settings_cls, os.environ)
        custom_dotenv_source = _AliasOnlyMappingSource(
            settings_cls,
            _load_dotenv_mapping(env_file, env_encoding),
        )
        return (init_settings, custom_env_source, custom_dotenv_source, file_secret_settings)

    @model_validator(mode="before")
    @classmethod
    def _strip_secret_and_string_inputs(cls, data: Any) -> Any:
        """문자열·SecretStr 앞뒤 공백을 정리하고 공백 상위 alias 섀도잉을 제거한다."""
        # 1. 매핑 입력이 아닌 경우 그대로 통과
        if not isinstance(data, Mapping):
            return data

        # 2. AliasChoices 필드에서 공백 상위 alias가 후순위 alias를 가리지 않도록 정리
        normalized_data = _drop_shadowed_blank_aliases(cls.model_fields, data)

        # 3. 문자열 및 SecretStr 값의 앞뒤 공백 정리
        cleaned: dict[str, Any] = {}
        for key, value in normalized_data.items():
            if isinstance(value, str):
                cleaned[key] = value.strip()
            elif isinstance(value, SecretStr):
                cleaned[key] = SecretStr(value.get_secret_value().strip())
            else:
                cleaned[key] = value
        return cleaned

    if not TYPE_CHECKING:

        def __init__(self, **values: Any) -> None:
            """시크릿 설정 인스턴스를 초기화하고 검증 오류를 안전한 ConfigurationError로 래핑한다.

            Args:
                **values (Any): 필드명 또는 환경변수 alias 기반 초기 설정값.

            Raises:
                ConfigurationError: 스키마 검증 실패 시 (평문 입력값 비노출).
            """
            # 1. InitSettingsSource가 AliasChoices를 평가하기 전 공백 상위 alias 제거 후 초기화
            try:
                super().__init__(**_drop_shadowed_blank_aliases(type(self).model_fields, values))
            except ValidationError as exc:
                raise _build_secret_config_error(type(self).__name__, exc) from None

    @classmethod
    def model_validate(cls, obj: Any, **kwargs: Any) -> Self:
        """model_validate 경로의 ValidationError를 안전한 ConfigurationError로 래핑한다.

        Args:
            obj (Any): 검증할 입력 객체 또는 매핑.
            **kwargs (Any): Pydantic BaseModel.model_validate 전달 옵션.

        Returns:
            Self: 검증 완료된 불변 시크릿 설정 인스턴스.

        Raises:
            ConfigurationError: 스키마 검증 실패 시 (평문 입력값 비노출).
        """
        # 1. 상위 model_validate 위임 및 예외 래핑
        try:
            return super().model_validate(obj, **kwargs)
        except ValidationError as exc:
            raise _build_secret_config_error(cls.__name__, exc) from None

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs: Any) -> Self:
        """model_validate_json 경로의 ValidationError를 안전한 ConfigurationError로 래핑한다.

        Args:
            json_data (str | bytes | bytearray): 검증할 JSON 문자열 또는 바이트.
            **kwargs (Any): Pydantic BaseModel.model_validate_json 전달 옵션.

        Returns:
            Self: 검증 완료된 불변 시크릿 설정 인스턴스.

        Raises:
            ConfigurationError: JSON 파싱 또는 스키마 검증 실패 시 (평문 입력값 비노출).
        """
        # 1. 상위 model_validate_json 위임 및 예외 래핑
        try:
            return super().model_validate_json(json_data, **kwargs)
        except ValidationError as exc:
            raise _build_secret_config_error(cls.__name__, exc) from None

    @classmethod
    def model_validate_strings(cls, obj: Any, **kwargs: Any) -> Self:
        """model_validate_strings 경로의 ValidationError를 안전한 ConfigurationError로 래핑한다.

        Args:
            obj (Any): 문자열 매핑 입력 객체.
            **kwargs (Any): Pydantic BaseModel.model_validate_strings 전달 옵션.

        Returns:
            Self: 검증 완료된 불변 시크릿 설정 인스턴스.

        Raises:
            ConfigurationError: 스키마 검증 실패 시 (평문 입력값 비노출).
        """
        # 1. 상위 model_validate_strings 위임 및 예외 래핑
        try:
            return super().model_validate_strings(obj, **kwargs)
        except ValidationError as exc:
            raise _build_secret_config_error(cls.__name__, exc) from None


class KISSettings(BaseSecretSettings):
    """한국투자증권(KIS) API 전용 인증 및 연결 설정 모델.

    Attributes:
        app_key (SecretStr): KIS API 앱 키 (KIS_APP_KEY).
        app_secret (SecretStr): KIS API 앱 시크릿 (KIS_APP_SECRET).
        base_url (HttpUrlStr): KIS API 기본 엔드포인트 URL (KIS_BASE_URL).
        token_cache_ssm_param (str | None): 토큰 공유 캐시용 SSM 파라미터명 (KIS_TOKEN_CACHE_SSM_PARAM).
        aws_region (str | None): SSM 연동용 AWS 리전명 (AWS_REGION 우선, 미설정·공백 시 AWS_DEFAULT_REGION 폴백).
    """

    app_key: SecretStr = Field(alias="KIS_APP_KEY", min_length=1)
    app_secret: SecretStr = Field(alias="KIS_APP_SECRET", min_length=1)
    base_url: HttpUrlStr = Field(alias="KIS_BASE_URL", min_length=1)
    token_cache_ssm_param: str | None = Field(
        default=None, alias="KIS_TOKEN_CACHE_SSM_PARAM", min_length=1
    )
    aws_region: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AWS_REGION", "AWS_DEFAULT_REGION"),
        serialization_alias="AWS_REGION",
        min_length=1,
    )

    @field_validator("token_cache_ssm_param", "aws_region", mode="before")
    @classmethod
    def _normalize_optional_fields(cls, value: Any) -> Any:
        """명시적 입력으로 전달된 빈 문자열·공백 전용 문자열을 None으로 정규화한다."""
        # 1. 공용 빈 값 정규화 헬퍼 위임
        return _empty_value_to_none(value)


class FREDSettings(BaseSecretSettings):
    """FRED(Federal Reserve Economic Data) API 전용 인증 및 연결 설정 모델.

    Attributes:
        api_key (SecretStr): FRED API 키 (FRED_API_KEY).
        base_url (HttpUrlStr): FRED API 기본 엔드포인트 URL (FRED_BASE_URL).
    """

    api_key: SecretStr = Field(alias="FRED_API_KEY", min_length=1)
    base_url: HttpUrlStr = Field(alias="FRED_BASE_URL", min_length=1)


class ECOSSettings(BaseSecretSettings):
    """한국은행 경제통계시스템(ECOS) API 전용 인증 및 연결 설정 모델.

    Attributes:
        api_key (SecretStr): ECOS API 키 (ECOS_API_KEY).
        base_url (HttpUrlStr): ECOS API 기본 엔드포인트 URL (ECOS_BASE_URL).
    """

    api_key: SecretStr = Field(alias="ECOS_API_KEY", min_length=1)
    base_url: HttpUrlStr = Field(alias="ECOS_BASE_URL", min_length=1)


class UPBITSettings(BaseSecretSettings):
    """업비트(UPBIT) API 전용 인증 및 연결 설정 모델.

    공개 시세 조회 시에는 API 키 쌍을 생략(None)할 수 있으며,
    자격증명을 지정할 때는 두 키를 반드시 함께 설정해야 한다.

    Attributes:
        api_key (SecretStr | None): UPBIT API 액세스 키 (UPBIT_API_KEY).
        secret_key (SecretStr | None): UPBIT API 시크릿 키 (UPBIT_SECRET_KEY).
        base_url (HttpUrlStr): UPBIT API 기본 엔드포인트 URL (UPBIT_BASE_URL).
    """

    api_key: SecretStr | None = Field(default=None, alias="UPBIT_API_KEY", min_length=1)
    secret_key: SecretStr | None = Field(default=None, alias="UPBIT_SECRET_KEY", min_length=1)
    base_url: HttpUrlStr = Field(alias="UPBIT_BASE_URL", min_length=1)

    @field_validator("api_key", "secret_key", mode="before")
    @classmethod
    def _normalize_optional_credentials(cls, value: Any) -> Any:
        """명시적 입력으로 전달된 빈 문자열·공백 SecretStr을 None으로 정규화한다."""
        # 1. 공용 빈 값 정규화 헬퍼 위임
        return _empty_value_to_none(value)

    @model_validator(mode="after")
    def _validate_upbit_contract(self) -> Self:
        """UPBIT API 자격증명 쌍(pair) 일괄 지정 여부를 검증한다."""
        # 1. api_key와 secret_key 중 하나만 설정된 반쪽 자격증명 차단
        _validate_credential_pair(
            self.api_key,
            self.secret_key,
            "UPBIT_API_KEY와 UPBIT_SECRET_KEY는 둘 다 설정하거나 둘 다 생략해야 합니다.",
        )
        return self


class S3Settings(BaseSecretSettings):
    """AWS S3 / 로컬 MinIO·LocalStack 접속 자격증명 및 엔드포인트 설정 모델.

    운영 AWS IAM Role 환경에서는 키·엔드포인트를 생략(None)할 수 있다.
    endpoint_url은 S3_ENDPOINT_URL을 최우선으로 조회하고 미설정·공백 시
    LOCAL_S3_ENDPOINT로 폴백한다.

    Attributes:
        access_key_id (SecretStr | None): AWS/MinIO 액세스 키 ID (AWS_ACCESS_KEY_ID).
        secret_access_key (SecretStr | None): AWS/MinIO 시크릿 키 (AWS_SECRET_ACCESS_KEY).
        endpoint_url (str | None): 로컬 MinIO/LocalStack 커스텀 엔드포인트 URL.
    """

    access_key_id: SecretStr | None = Field(default=None, alias="AWS_ACCESS_KEY_ID", min_length=1)
    secret_access_key: SecretStr | None = Field(
        default=None, alias="AWS_SECRET_ACCESS_KEY", min_length=1
    )
    endpoint_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("S3_ENDPOINT_URL", "LOCAL_S3_ENDPOINT"),
        serialization_alias="S3_ENDPOINT_URL",
        min_length=1,
    )

    @field_validator("access_key_id", "secret_access_key", "endpoint_url", mode="before")
    @classmethod
    def _normalize_optional_fields(cls, value: Any) -> Any:
        """명시적 입력으로 전달된 빈 문자열·공백 SecretStr을 None으로 정규화한다."""
        # 1. 공용 빈 값 정규화 헬퍼 위임
        return _empty_value_to_none(value)

    @model_validator(mode="after")
    def _validate_s3_contract(self) -> Self:
        """AWS 자격증명 쌍(pair) 일괄 지정 및 endpoint_url URL 스킴·호스트 유효성을 검증한다."""
        # 1. access_key_id와 secret_access_key 중 하나만 설정된 반쪽 자격증명 차단
        _validate_credential_pair(
            self.access_key_id,
            self.secret_access_key,
            "AWS_ACCESS_KEY_ID와 AWS_SECRET_ACCESS_KEY는 둘 다 설정하거나 둘 다 생략해야 합니다.",
        )

        # 2. endpoint_url 지정 시 공용 HTTP URL 검증 수행
        if self.endpoint_url is not None:
            _validate_http_url(self.endpoint_url, "S3 endpoint_url")

        return self


# 공급자별 시크릿 설정 모델 단일 진실 공급원(SSOT) — 무인증 공개 공급자는 None으로 등록 허용
PROVIDER_SECRET_MODELS: dict[str, type[BaseSecretSettings] | None] = {
    "KIS": KISSettings,
    "FRED": FREDSettings,
    "ECOS": ECOSSettings,
    "UPBIT": UPBITSettings,
}


# ==============================================================================
# Public API Functions
# ==============================================================================
def validate_provider_settings(
    required_providers: Iterable[str],
    provider_settings: Mapping[str, BaseSecretSettings | None],
) -> None:
    """필수 공급자 집합 대비 시크릿 모델 등록·존재·타입 정합성을 검증한다.

    Args:
        required_providers (Iterable[str]): 실행 대상 작업들이 요구하는 공급자 식별자 목록.
        provider_settings (Mapping[str, BaseSecretSettings | None]): 공급자별 주입된 시크릿 설정 맵.

    Raises:
        ConfigurationError: 미등록 공급자, 필수 시크릿 누락, 또는 기대 모델 타입 불일치 시.
    """
    # 1. 공급자 키 대문자 정규화 및 결정론적 검증 순서 확정
    normalized_settings: dict[str, BaseSecretSettings | None] = {
        str(key).strip().upper(): value for key, value in provider_settings.items()
    }
    normalized_providers = sorted({str(provider).strip().upper() for provider in required_providers})

    # 2. 공급자별 등록 여부·공개 공급자 예외·존재·타입 정합성 순차 검증
    for provider in normalized_providers:
        if provider not in PROVIDER_SECRET_MODELS:
            raise ConfigurationError(
                f"공급자 '{provider}'에 대한 시크릿 정책이 PROVIDER_SECRET_MODELS에 등록되지 않았습니다.",
                key_name=provider,
                error_code=ConfigErrorCode.SECRET_VALIDATION,
            )

        expected_cls = PROVIDER_SECRET_MODELS[provider]
        if expected_cls is None:
            continue

        settings = normalized_settings.get(provider)
        if settings is None:
            raise ConfigurationError(
                f"공급자 '{provider}'의 필수 시크릿 설정({expected_cls.__name__})이 누락되었습니다.",
                key_name=provider,
                error_code=ConfigErrorCode.SECRET_VALIDATION,
            )
        if not isinstance(settings, expected_cls):
            raise ConfigurationError(
                f"공급자 '{provider}'의 시크릿 타입이 올바르지 않습니다 "
                f"(필요: {expected_cls.__name__}, 입력: {type(settings).__name__}).",
                key_name=provider,
                error_code=ConfigErrorCode.SECRET_VALIDATION,
            )


# ==============================================================================
# Internal Helper Functions & Public-API Settings Source
# ==============================================================================
def _empty_value_to_none(value: Any) -> Any:
    """빈 문자열 또는 공백 전용 문자열·SecretStr을 None으로 정규화한다."""
    # 1. 빈 문자열·공백 전용 문자열을 None으로 변환
    if isinstance(value, str) and not value.strip():
        return None
    # 2. 공백 전용 SecretStr 인스턴스를 None으로 변환
    if isinstance(value, SecretStr) and not value.get_secret_value().strip():
        return None
    return value


def _validate_credential_pair(first: Any, second: Any, message: str) -> None:
    """자격증명 쌍이 둘 다 설정되거나 둘 다 None인지 검증한다."""
    # 1. 한쪽만 설정된 반쪽 자격증명 차단
    if (first is not None) != (second is not None):
        raise ValueError(message)


def _drop_shadowed_blank_aliases(
    model_fields: Mapping[str, FieldInfo],
    data: Mapping[str, Any],
) -> Mapping[str, Any]:
    """매핑 입력에서 공백 상위 alias가 후순위 alias 폴백을 가리지 않도록 제거한다."""
    # 1. 다중 alias(AliasChoices) 필드에서 후순위 키와 공존하는 공백 상위 키 수집
    shadowed_keys: set[str] = set()
    for field in model_fields.values():
        aliases = _extract_explicit_aliases(field)
        if len(aliases) < 2:
            continue
        present_indices = [idx for idx, alias in enumerate(aliases) if alias in data]
        if len(present_indices) < 2:
            continue
        last_idx = present_indices[-1]
        for idx in present_indices:
            if idx == last_idx:
                break
            alias = aliases[idx]
            value = data[alias]
            if value is not None and _empty_value_to_none(value) is None:
                shadowed_keys.add(alias)

    # 2. 제거 대상이 없으면 원본 반환, 있으면 섀도잉 키만 제외
    if not shadowed_keys:
        return data
    return {key: value for key, value in data.items() if key not in shadowed_keys}


def _validate_http_url(value: str, field_label: str) -> str:
    """URL 문자열이 유효한 호스트를 포함한 http 또는 https 형식인지 검증한다."""
    # 1. urlparse로 스킴과 호스트(netloc) 동시 검증
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"{field_label}은 유효한 호스트를 포함한 'http://' 또는 'https://' URL이어야 합니다."
        )
    return value


def _extract_explicit_aliases(field: FieldInfo) -> tuple[str, ...]:
    """필드 메타데이터에서 명시적으로 선언된 환경변수 alias 후보 목록을 순서대로 추출한다."""
    # 1. validation_alias 우선, 미지정 시 단일 alias 사용
    alias_spec = field.validation_alias if field.validation_alias is not None else field.alias
    if isinstance(alias_spec, str):
        return (alias_spec,)
    if isinstance(alias_spec, AliasChoices):
        return tuple(choice for choice in alias_spec.choices if isinstance(choice, str))
    return ()


def _load_dotenv_mapping(env_file: Any, encoding: str | None) -> dict[str, str | None]:
    """지정된 .env 경로(단일 또는 시퀀스)를 읽어 병합된 환경변수 딕셔너리를 반환한다."""
    # 1. _env_file=None 등 비활성화 시 빈 매핑 반환
    if not env_file:
        return {}

    # 2. 단일 경로와 다중 경로 시퀀스를 통일 정규화
    if isinstance(env_file, (str, os.PathLike)):
        file_candidates: Sequence[Any] = (env_file,)
    elif isinstance(env_file, Sequence):
        file_candidates = env_file
    else:
        return {}

    # 3. 존재하는 .env 파일들을 순서대로 읽어 병합
    merged: dict[str, str | None] = {}
    resolved_encoding = encoding or "utf-8"
    for candidate in file_candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_file():
            merged.update(dotenv_values(path, encoding=resolved_encoding))
    return merged


def _build_secret_config_error(model_name: str, exc: ValidationError) -> ConfigurationError:
    """ValidationError에서 평문 시크릿 입력값을 배제한 안전한 ConfigurationError를 생성한다."""
    # 1. include_input=False로 평문 시크릿이 제외된 오류 요약 목록 추출
    sanitized_errors = exc.errors(include_input=False, include_url=False)
    error_summaries: list[str] = []
    failed_fields: list[str] = []
    for err in sanitized_errors:
        loc_path = ".".join(str(part) for part in err.get("loc", ()))
        if loc_path:
            failed_fields.append(loc_path)
            error_summaries.append(f"{loc_path}: {err.get('msg', 'invalid value')}")
        else:
            error_summaries.append(str(err.get("msg", "invalid value")))

    # 2. 원본 ValidationError를 체이닝하지 않고 안전한 구조화 예외 반환
    detail_message = "; ".join(error_summaries)
    return ConfigurationError(
        message=f"시크릿 설정 검증 실패 ({model_name}): {detail_message}",
        error_code=ConfigErrorCode.SECRET_VALIDATION,
        details={
            "model": model_name,
            "failed_fields": failed_fields,
            "error_count": len(sanitized_errors),
        },
    )


class _AliasOnlyMappingSource(PydanticBaseSettingsSource):
    """공개 PydanticBaseSettingsSource API로 명시적 alias만 조회(공백 제외)하는 환경 소스."""

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        raw_mapping: Mapping[str, str | None],
    ) -> None:
        """공백 전용 항목을 제외하고 대소문자 무관 조회용 매핑을 구축한다."""
        # 1. 상위 초기화 및 비어 있지 않은 문자열 항목만 casefold 인덱싱
        super().__init__(settings_cls)
        self._normalized_vars: dict[str, str] = {
            key.casefold(): value
            for key, value in raw_mapping.items()
            if isinstance(value, str) and value.strip()
        }

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        """필드의 명시적 alias 목록에서 첫 번째 비공백 값을 조회한다."""
        # 1. 명시적 alias 후보를 우선순위순으로 조회 (파이썬 필드명 미조회로 $USER 등 차단)
        for alias in _extract_explicit_aliases(field):
            candidate = self._normalized_vars.get(alias.casefold())
            if candidate is not None:
                return candidate, field_name, False
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        """모델 전체 필드에 대해 명시적 alias로 매칭된 값을 필드명 키로 반환한다."""
        # 1. field_name 키로 반환하여 init_settings > OS env > .env 우선순위를 일관 유지
        resolved: dict[str, Any] = {}
        for field_name, field in self.settings_cls.model_fields.items():
            value, key, _ = self.get_field_value(field, field_name)
            if value is not None:
                resolved[key] = value
        return resolved
