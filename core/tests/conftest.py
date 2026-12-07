"""전체 pytest 세션의 환경변수·.env·전역 로거·컨텍스트·속도 제한 상태를 완전 격리하는 공용 픽스처."""

import os
from collections.abc import Iterator

import pytest

from src.common.decorators.rate_limit_decorator import reset_rate_limit_buckets
from src.common.log import LogManager, request_id_ctx
from src.config.secrets import (
    BaseSecretSettings,
    ECOSSettings,
    FREDSettings,
    KISSettings,
    PostgresSettings,
    S3Settings,
    UPBITSettings,
)

# 테스트 실행 시 호스트 환경으로부터 격리할 런타임·로깅·시크릿 환경변수 목록
_ISOLATED_ENV_VARS: tuple[str, ...] = (
    "APP_ENV",
    "APP_CONFIG_DIR",
    "TARGET_TASK",
    "EXECUTION_DATE",
    "START_DATE",
    "END_DATE",
    "EXTRACT_MODE",
    "AIRFLOW_APP_ENV",
    "LOG_TASK_NAME",
    "LOG_LEVEL",
    "LOG_DIR",
    "LOG_FILENAME",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "AIRFLOW_CONN_POSTGRES_DEFAULT",
    "MINIO_ROOT_USER",
    "MINIO_ROOT_PASSWORD",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "S3_ENDPOINT_URL",
    "LOCAL_S3_ENDPOINT",
    "ECOS_API_KEY",
    "ECOS_BASE_URL",
    "FRED_API_KEY",
    "FRED_BASE_URL",
    "KIS_APP_KEY",
    "KIS_APP_SECRET",
    "KIS_BASE_URL",
    "UPBIT_API_KEY",
    "UPBIT_SECRET_KEY",
    "UPBIT_BASE_URL",
)

# 실제 디스크 <project_root>/.env 읽기를 차단할 시크릿 설정 모델 목록
_SECRET_SETTINGS_CLASSES: tuple[type[BaseSecretSettings], ...] = (
    BaseSecretSettings,
    PostgresSettings,
    S3Settings,
    ECOSSettings,
    FREDSettings,
    KISSettings,
    UPBITSettings,
)


@pytest.fixture(autouse=True)
def _isolate_test_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """각 테스트 전후로 환경변수, .env 파일 탐색, LogManager, 컨텍스트 변수, 속도 제한 버킷을 격리한다."""
    # 1. 호스트 환경변수(대소문자 무관) 및 실제 .env 파일 로딩 경로 차단
    isolated_casefold = {env_key.casefold() for env_key in _ISOLATED_ENV_VARS}
    for env_key in list(os.environ):
        if env_key.casefold() in isolated_casefold:
            monkeypatch.delenv(env_key, raising=False)
    for settings_cls in _SECRET_SETTINGS_CLASSES:
        monkeypatch.setitem(settings_cls.model_config, "env_file", None)

    # 2. 전역 로거(비파일 모드)·컨텍스트 변수·속도 제한 버킷 초기화
    LogManager.reset()
    request_id_ctx.set("system")
    reset_rate_limit_buckets()
    LogManager.configure(level="INFO", enable_file_handler=False)
    try:
        yield
    finally:
        # 3. 테스트 종료 후 전역 싱글톤·컨텍스트·버킷 상태 원복
        LogManager.reset()
        request_id_ctx.set("system")
        reset_rate_limit_buckets()
