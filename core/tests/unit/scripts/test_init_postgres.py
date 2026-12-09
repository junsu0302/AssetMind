"""infra.scripts.init_postgres 순수 연결 스펙 매핑 및 시크릿 누락 Fail-Fast 단위 테스트."""

import pytest

from infra.scripts import init_postgres
from src.config import PostgresSettings
from src.exceptions import AriaError, ConfigurationError


def test_init_postgres_build_connection_spec_maps_settings_cleanly() -> None:
    # 준비 (Arrange) — 유효한 PostgresSettings 구성
    pg_settings = PostgresSettings(
        POSTGRES_HOST="pg.internal",
        POSTGRES_PORT=5433,
        POSTGRES_DB="aria_warehouse",
        POSTGRES_USER="aria_user",
        POSTGRES_PASSWORD="aria_secret_password",
    )

    # 실행 (Act)
    spec = init_postgres.build_postgres_connection_spec(pg_settings)

    # 검증 (Assert)
    assert spec == {
        "conn_id": "postgres_conn",
        "conn_type": "postgres",
        "host": "pg.internal",
        "port": 5433,
        "schema": "aria_warehouse",
        "login": "aria_user",
        "password": "aria_secret_password",
    }


def test_init_postgres_fails_fast_with_connection_setup_error_when_env_missing() -> None:
    # 준비 (Arrange) — conftest 격리로 POSTGRES_* 환경변수가 비어 있는 상태
    # 실행 (Act) — Airflow Meta DB 접근 전 설정 로드 단계에서 Fail-Fast 래핑 확인
    with pytest.raises(init_postgres.ConnectionSetupError) as exc_info:
        init_postgres.upsert_postgres_connection()

    # 검증 (Assert)
    err = exc_info.value
    assert isinstance(err, AriaError)
    assert err.should_retry is False
    assert isinstance(err.__cause__, ConfigurationError)
    assert err.details["conn_id"] == "postgres_conn"
