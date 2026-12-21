"""src.config.secrets 모듈(BaseSecretSettings 및 5종 시크릿 모델)의 격리·보안 단위 테스트."""

import json
from pathlib import Path

import pytest
from pydantic import Field, SecretStr

from src.config import (
    BaseSecretSettings,
    ECOSSettings,
    FREDSettings,
    KISSettings,
    S3Settings,
    UPBITSettings,
)
from src.config import secrets as secrets_module
from src.config.secrets import ENV_SETTINGS_CONFIG, validate_provider_settings
from src.exceptions import ConfigErrorCode, ConfigurationError


# ==============================================================================
# 1. 소스 우선순위(init > OS env > .env) 및 명시적 Alias 전용 조회 격리
# ==============================================================================
def test_source_precedence_init_over_env_over_multi_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    env_base = tmp_path / "base.env"
    env_override = tmp_path / "override.env"
    env_base.write_text(
        "FRED_API_KEY=base_key\nFRED_BASE_URL=https://base.example.com\nUNRELATED_VAR=ignored\n",
        encoding="utf-8",
    )
    env_override.write_text("FRED_API_KEY=override_key\n", encoding="utf-8")

    # 실행 (Act)
    from_dotenv = FREDSettings(_env_file=(env_base, env_override))

    monkeypatch.setenv("FRED_API_KEY", "   ")
    monkeypatch.setenv("FRED_BASE_URL", "https://env.example.com")
    from_env_and_fallback = FREDSettings(_env_file=(env_base, env_override))

    from_init = FREDSettings(_env_file=(env_base, env_override), FRED_API_KEY="init_key")

    # 검증 (Assert)
    assert from_dotenv.api_key.get_secret_value() == "override_key"
    assert from_dotenv.base_url == "https://base.example.com"
    assert from_env_and_fallback.api_key.get_secret_value() == "override_key"
    assert from_env_and_fallback.base_url == "https://env.example.com"
    assert from_init.api_key.get_secret_value() == "init_key"
    assert from_init.base_url == "https://env.example.com"


def test_alias_only_isolation_blocks_os_user_collision_and_supports_casefold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — macOS/Linux의 $USER 등 파이썬 필드명과 동일한 OS 환경변수 주입
    class _AliasScopedSettings(BaseSecretSettings):
        host: str = Field(alias="DEMO_SVC_HOST", min_length=1)
        port: int = Field(default=5432, alias="DEMO_SVC_PORT", ge=1, le=65535)
        user: str = Field(alias="DEMO_SVC_USER", min_length=1)

    for key in ("DEMO_SVC_USER", "demo_svc_user", "DEMO_SVC_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("USER", "os_host_user")
    monkeypatch.setenv("HOST", "os_host_name")
    monkeypatch.setenv("DEMO_SVC_HOST", "svc.local")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        _AliasScopedSettings(_env_file=None)

    monkeypatch.setenv("demo_svc_user", "aria_user")
    cfg = _AliasScopedSettings(_env_file=None)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.SECRET_VALIDATION
    assert "DEMO_SVC_USER" in exc_info.value.details["failed_fields"]
    assert cfg.user == "aria_user"
    assert cfg.port == 5432


def test_all_four_provider_settings_bind_explicit_env_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    env_values = {
        "KIS_APP_KEY": "kis-ak",
        "KIS_APP_SECRET": "kis-as",
        "KIS_BASE_URL": "https://openapi.koreainvestment.com:9443",
        "FRED_API_KEY": "fred-k",
        "FRED_BASE_URL": "https://api.stlouisfed.org/fred",
        "ECOS_API_KEY": "ecos-k",
        "ECOS_BASE_URL": "https://ecos.bok.or.kr/api",
        "UPBIT_API_KEY": "upbit-k",
        "UPBIT_SECRET_KEY": "upbit-s",
        "UPBIT_BASE_URL": "https://api.upbit.com",
    }
    for key, val in env_values.items():
        monkeypatch.setenv(key, val)

    # 실행 (Act)
    kis = KISSettings()
    fred = FREDSettings()
    ecos = ECOSSettings()
    upbit = UPBITSettings()

    # 검증 (Assert)
    assert kis.app_key.get_secret_value() == "kis-ak"
    assert kis.app_secret.get_secret_value() == "kis-as"
    assert fred.api_key.get_secret_value() == "fred-k"
    assert ecos.api_key.get_secret_value() == "ecos-k"
    assert upbit.api_key.get_secret_value() == "upbit-k"
    assert upbit.secret_key.get_secret_value() == "upbit-s"


def test_secret_str_whitespace_stripping_masking_and_immutability() -> None:
    # 준비 (Arrange)
    padded_secret = SecretStr("  ecos-secret-token  ")
    padded_url = "  https://ecos.bok.or.kr/api  "

    # 실행 (Act) — 커스텀 공백 트리밍 및 공백 전용 시크릿 차단 검증
    cfg = ECOSSettings(api_key=padded_secret, base_url=padded_url)
    with pytest.raises(ConfigurationError) as exc_blank:
        ECOSSettings(api_key=SecretStr("   "), base_url="https://ecos.bok.or.kr")

    # 검증 (Assert)
    assert cfg.api_key.get_secret_value() == "ecos-secret-token"
    assert cfg.base_url == "https://ecos.bok.or.kr/api"
    assert exc_blank.value.error_code == ConfigErrorCode.SECRET_VALIDATION


# ==============================================================================
# 2. 4개 검증 진입점의 평문 시크릿 비노출 보안 계약
# ==============================================================================
def test_validation_errors_never_leak_plaintext_secrets_across_all_entrypoints() -> None:
    # 준비 (Arrange)
    secret_token = "SUPER_SECRET_DO_NOT_LEAK_999"
    bad_url = "ftp://leaked-host.internal/token-xyz"
    payload = {
        "KIS_APP_KEY": secret_token,
        "KIS_APP_SECRET": secret_token,
        "KIS_BASE_URL": bad_url,
    }
    entrypoints = (
        lambda: KISSettings(**payload),
        lambda: KISSettings.model_validate(payload),
        lambda: KISSettings.model_validate_json(json.dumps(payload)),
        lambda: KISSettings.model_validate_strings(payload),
        lambda: KISSettings.model_validate(secret_token),
        lambda: KISSettings.model_validate_json(f'{{"KIS_APP_KEY": "{secret_token}"'),
        lambda: KISSettings.model_validate_strings(secret_token),
    )

    # 실행 (Act)
    captured_errors: list[ConfigurationError] = []
    for invoke in entrypoints:
        with pytest.raises(ConfigurationError) as exc_info:
            invoke()
        captured_errors.append(exc_info.value)

    # 검증 (Assert)
    for err in captured_errors:
        serialized = json.dumps(err.to_dict(), ensure_ascii=False)
        assert err.error_code == ConfigErrorCode.SECRET_VALIDATION
        assert err.should_retry is False
        assert err.__cause__ is None
        assert err.original_exception is None
        assert err.details["model"] == "KISSettings"
        assert err.details["error_count"] >= 1
        assert secret_token not in str(err)
        assert secret_token not in serialized
        assert bad_url not in str(err)
        assert bad_url not in serialized


# ==============================================================================
# 3. Provider URL · S3 자격증명 쌍 & Endpoint 폴백 계약
# ==============================================================================
@pytest.mark.parametrize("bad_url", ["ftp://api.upbit.com", "https://"])
def test_provider_settings_reject_invalid_scheme_and_missing_host(bad_url: str) -> None:
    # 준비 (Arrange) — parametrize 비정상 스킴·호스트 누락 URL 사용
    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        UPBITSettings(
            UPBIT_API_KEY="access",
            UPBIT_SECRET_KEY="secret",
            UPBIT_BASE_URL=bad_url,
        )

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.SECRET_VALIDATION


def test_s3_settings_iam_role_mode_and_blank_normalization() -> None:
    # 준비 (Arrange)
    blank_secret = SecretStr("   ")

    # 실행 (Act)
    iam_role_cfg = S3Settings()
    blank_normalized = S3Settings(
        AWS_ACCESS_KEY_ID="   ",
        AWS_SECRET_ACCESS_KEY=blank_secret,
        S3_ENDPOINT_URL="   ",
    )
    with_keys = S3Settings(
        AWS_ACCESS_KEY_ID="ak",
        AWS_SECRET_ACCESS_KEY="sk",
        S3_ENDPOINT_URL="http://localhost:9000",
    )

    # 검증 (Assert)
    assert iam_role_cfg.access_key_id is None
    assert iam_role_cfg.secret_access_key is None
    assert iam_role_cfg.endpoint_url is None
    assert blank_normalized.access_key_id is None
    assert blank_normalized.secret_access_key is None
    assert blank_normalized.endpoint_url is None
    assert with_keys.model_dump(by_alias=True)["S3_ENDPOINT_URL"] == "http://localhost:9000"


def test_s3_settings_model_validator_rejects_half_credentials_and_bad_endpoint_without_leaking() -> None:
    # 준비 (Arrange)
    secret_ak = "AKIA_SECRET_KEY_LEAK_CHECK"
    bad_endpoint = "s3://private-bucket-leak-check"

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_half_ak:
        S3Settings(AWS_ACCESS_KEY_ID=secret_ak)
    with pytest.raises(ConfigurationError) as exc_half_sk:
        S3Settings(AWS_SECRET_ACCESS_KEY=secret_ak)
    with pytest.raises(ConfigurationError) as exc_bad_ep:
        S3Settings(S3_ENDPOINT_URL=bad_endpoint)

    # 검증 (Assert) — 모델 레벨 오류(loc=())에서도 평문 비노출·원인 미체이닝 계약 준수
    for err in (exc_half_ak.value, exc_half_sk.value, exc_bad_ep.value):
        serialized = json.dumps(err.to_dict(), ensure_ascii=False)
        assert err.error_code == ConfigErrorCode.SECRET_VALIDATION
        assert err.details["failed_fields"] == []
        assert err.__cause__ is None
        assert err.original_exception is None
        assert secret_ak not in str(err) and secret_ak not in serialized
        assert bad_endpoint not in str(err) and bad_endpoint not in serialized


def test_s3_endpoint_alias_choices_and_blank_shadowing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("LOCAL_S3_ENDPOINT=http://dotenv-minio:9000\n", encoding="utf-8")

    # 실행 (Act)
    monkeypatch.setenv("S3_ENDPOINT_URL", "   ")
    from_env_fallback = S3Settings(_env_file=dotenv_path)

    monkeypatch.setenv("S3_ENDPOINT_URL", "https://s3.custom.local")
    monkeypatch.setenv("LOCAL_S3_ENDPOINT", "http://localhost:9000")
    primary_wins = S3Settings()

    via_init = S3Settings(S3_ENDPOINT_URL="   ", LOCAL_S3_ENDPOINT="http://init-minio:9000")
    via_validate = S3Settings.model_validate(
        {"S3_ENDPOINT_URL": "   ", "LOCAL_S3_ENDPOINT": "http://validate-minio:9000"}
    )

    # 검증 (Assert)
    assert from_env_fallback.endpoint_url == "http://dotenv-minio:9000"
    assert primary_wins.endpoint_url == "https://s3.custom.local"
    assert via_init.endpoint_url == "http://init-minio:9000"
    assert via_validate.endpoint_url == "http://validate-minio:9000"


def test_upbit_settings_keyless_mode_blank_normalization_and_half_credential_guard() -> None:
    # 준비 (Arrange) — 공개 시세 조회용 키리스·공백 정규화 및 반쪽 자격증명 평문 비노출 점검 데이터
    secret_ak = "UPBIT_ACCESS_KEY_LEAK_CHECK"
    secret_sk = "UPBIT_SECRET_KEY_LEAK_CHECK"
    blank_secret = SecretStr("   ")

    # 실행 (Act)
    keyless_cfg = UPBITSettings(UPBIT_BASE_URL="https://api.upbit.com")
    blank_normalized = UPBITSettings(
        UPBIT_API_KEY="   ",
        UPBIT_SECRET_KEY=blank_secret,
        UPBIT_BASE_URL="https://api.upbit.com",
    )
    with pytest.raises(ConfigurationError) as exc_only_ak:
        UPBITSettings(UPBIT_API_KEY=secret_ak, UPBIT_BASE_URL="https://api.upbit.com")
    with pytest.raises(ConfigurationError) as exc_only_sk:
        UPBITSettings(UPBIT_SECRET_KEY=secret_sk, UPBIT_BASE_URL="https://api.upbit.com")

    # 검증 (Assert)
    assert keyless_cfg.api_key is None
    assert keyless_cfg.secret_key is None
    assert keyless_cfg.base_url == "https://api.upbit.com"
    assert blank_normalized.api_key is None
    assert blank_normalized.secret_key is None

    for err, leaked_value in ((exc_only_ak.value, secret_ak), (exc_only_sk.value, secret_sk)):
        serialized = json.dumps(err.to_dict(), ensure_ascii=False)
        assert err.error_code == ConfigErrorCode.SECRET_VALIDATION
        assert err.details["model"] == "UPBITSettings"
        assert err.details["failed_fields"] == []
        assert err.__cause__ is None
        assert err.original_exception is None
        assert leaked_value not in str(err) and leaked_value not in serialized


def test_kis_settings_optional_ssm_param_and_aws_region_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — KIS 필수 자격증명 기본값
    base_kwargs = {
        "KIS_APP_KEY": "kis-ak",
        "KIS_APP_SECRET": "kis-as",
        "KIS_BASE_URL": "https://kis.example.com",
    }

    # 실행 (Act) — 미설정·공백 정규화, AWS_REGION 공백 시 AWS_DEFAULT_REGION 폴백 및 우선순위 확인
    default_cfg = KISSettings(**base_kwargs)
    blank_cfg = KISSettings(
        **base_kwargs,
        KIS_TOKEN_CACHE_SSM_PARAM="   ",
        AWS_REGION="   ",
    )

    monkeypatch.setenv("KIS_TOKEN_CACHE_SSM_PARAM", "  /assetmind/kis/token  ")
    monkeypatch.setenv("AWS_REGION", "   ")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-northeast-2")
    fallback_env_cfg = KISSettings(**base_kwargs)

    monkeypatch.setenv("AWS_REGION", "us-east-1")
    primary_env_cfg = KISSettings(**base_kwargs)

    init_fallback_cfg = KISSettings(
        **base_kwargs,
        AWS_REGION="   ",
        AWS_DEFAULT_REGION="ap-northeast-2",
    )
    init_primary_cfg = KISSettings(
        **base_kwargs,
        AWS_REGION="us-west-2",
        AWS_DEFAULT_REGION="ap-northeast-2",
    )

    # 검증 (Assert)
    assert default_cfg.token_cache_ssm_param is None
    assert default_cfg.aws_region is None
    assert blank_cfg.token_cache_ssm_param is None
    assert blank_cfg.aws_region is None

    assert fallback_env_cfg.token_cache_ssm_param == "/assetmind/kis/token"
    assert fallback_env_cfg.aws_region == "ap-northeast-2"
    assert fallback_env_cfg.model_dump(by_alias=True)["AWS_REGION"] == "ap-northeast-2"
    assert fallback_env_cfg.model_dump(by_alias=True)["KIS_TOKEN_CACHE_SSM_PARAM"] == "/assetmind/kis/token"

    assert primary_env_cfg.aws_region == "us-east-1"
    assert primary_env_cfg.model_dump(by_alias=True)["AWS_REGION"] == "us-east-1"
    assert init_fallback_cfg.aws_region == "ap-northeast-2"
    assert init_primary_cfg.aws_region == "us-west-2"


# ==============================================================================
# 4. resolve_env_file 지연 평가 및 validate_provider_settings 검증
# ==============================================================================
def test_resolve_env_file_is_evaluated_lazily_and_isolated_by_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — import 이후 서로 다른 두 임시 .env 파일 및 기본 지연 평가 모드 복원
    env_a = tmp_path / "a.env"
    env_b = tmp_path / "b.env"
    env_a.write_text(
        "FRED_API_KEY=key_from_a\nFRED_BASE_URL=https://a.example.com\n",
        encoding="utf-8",
    )
    env_b.write_text(
        "FRED_API_KEY=key_from_b\nFRED_BASE_URL=https://b.example.com\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(FREDSettings.model_config, "env_file", ENV_SETTINGS_CONFIG["env_file"])

    # 실행 (Act) — import 이후 resolve_env_file 동적 전환 및 _env_file=None 격리 확인
    monkeypatch.setattr("src.config.secrets.resolve_env_file", lambda: env_a)
    cfg_a = FREDSettings()

    monkeypatch.setattr("src.config.secrets.resolve_env_file", lambda: env_b)
    cfg_b = FREDSettings()

    with pytest.raises(ConfigurationError) as exc_isolated:
        FREDSettings(_env_file=None)

    # 검증 (Assert)
    assert cfg_a.api_key.get_secret_value() == "key_from_a"
    assert cfg_a.base_url == "https://a.example.com"
    assert cfg_b.api_key.get_secret_value() == "key_from_b"
    assert cfg_b.base_url == "https://b.example.com"
    assert exc_isolated.value.error_code == ConfigErrorCode.SECRET_VALIDATION


def test_validate_provider_settings_checks_presence_type_and_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 유효 시크릿 및 오타입·미등록·공개 공급자 시나리오 구성
    fred_cfg = FREDSettings(FRED_API_KEY="fk", FRED_BASE_URL="https://fred.example.com")
    ecos_cfg = ECOSSettings(ECOS_API_KEY="ek", ECOS_BASE_URL="https://ecos.example.com")
    monkeypatch.setitem(secrets_module.PROVIDER_SECRET_MODELS, "PUBLIC_FEED", None)

    # 실행 (Act) — 정상 통과 + 누락·타입 불일치·미등록 공급자 예외 수집
    validate_provider_settings(["fred", "ECOS", "public_feed"], {"FRED": fred_cfg, "ecos": ecos_cfg})
    with pytest.raises(ConfigurationError) as exc_missing:
        validate_provider_settings(["FRED"], {})
    with pytest.raises(ConfigurationError) as exc_type:
        validate_provider_settings(["FRED"], {"FRED": ecos_cfg})
    with pytest.raises(ConfigurationError) as exc_unregistered:
        validate_provider_settings(["UNKNOWN_VENDOR"], {})

    # 검증 (Assert) — 에러 코드·메시지·details['key_name'] 일관 검증
    assert exc_missing.value.error_code == ConfigErrorCode.SECRET_VALIDATION
    assert exc_missing.value.details["key_name"] == "FRED"
    assert "누락" in str(exc_missing.value)

    assert exc_type.value.error_code == ConfigErrorCode.SECRET_VALIDATION
    assert exc_type.value.details["key_name"] == "FRED"
    assert "타입이 올바르지 않습니다" in str(exc_type.value)

    assert exc_unregistered.value.error_code == ConfigErrorCode.SECRET_VALIDATION
    assert exc_unregistered.value.details["key_name"] == "UNKNOWN_VENDOR"
    assert "등록되지 않았습니다" in str(exc_unregistered.value)
