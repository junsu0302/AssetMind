"""Airflow Metadata DB에 PostgreSQL Connection('postgres_conn')을 멱등 등록·갱신하는 초기화 스크립트."""

from typing import Any

from src.common.decorators.log_decorator import log_decorator
from src.common.log import LogManager
from src.config.secrets import PostgresSettings
from src.exceptions import AriaError, ConfigurationError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
CONNECTION_ID: str = "postgres_conn"  # Airflow Metadata DB에 등록할 PostgreSQL 연결 식별자
CONNECTION_TYPE: str = "postgres"  # Airflow Connection 공급자 유형


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
class ConnectionSetupError(AriaError):
    """Airflow PostgreSQL 연결 설정 검증 또는 메타데이터 DB 등록 실패 예외."""

    def __init__(
        self,
        message: str,
        conn_id: str = CONNECTION_ID,
        original_exception: Exception | None = None,
    ) -> None:
        """ConnectionSetupError 인스턴스를 초기화한다.

        Args:
            message (str): 장애 상세 메시지.
            conn_id (str, optional): 대상 Airflow Connection ID. 기본값은 CONNECTION_ID.
            original_exception (Exception | None, optional): 근본 원인이 된 원본 예외.
        """
        # 1. 연결 식별자 문맥과 함께 표준 AriaError 초기화
        super().__init__(
            message=message,
            details={"conn_id": conn_id},
            original_exception=original_exception,
            should_retry=False,
        )


def build_postgres_connection_spec(settings: PostgresSettings) -> dict[str, Any]:
    """PostgresSettings로부터 Airflow Connection 생성·갱신용 스펙 딕셔너리를 조립한다.

    Args:
        settings (PostgresSettings): 검증이 완료된 PostgreSQL 접속 설정 객체.

    Returns:
        dict[str, Any]: Airflow Connection ORM 필드에 대응하는 연결 스펙 딕셔너리.
    """
    # 1. 시크릿 모델 필드를 Airflow Connection 속성 규격으로 매핑
    return {
        "conn_id": CONNECTION_ID,
        "conn_type": CONNECTION_TYPE,
        "host": settings.host,
        "port": settings.port,
        "schema": settings.database,
        "login": settings.user,
        "password": settings.password.get_secret_value(),
    }


@log_decorator(logger_name="InitPostgres", suppress_error=False)
def upsert_postgres_connection(settings: PostgresSettings | None = None) -> None:
    """Airflow Metadata DB에 PostgreSQL Connection을 멱등하게 생성하거나 갱신한다.

    Args:
        settings (PostgresSettings | None, optional): 주입할 PostgreSQL 시크릿 설정.
            None이면 환경변수 및 .env에서 PostgresSettings를 로드한다.

    Raises:
        ConnectionSetupError: 시크릿 설정 검증 또는 Airflow Meta DB 세션 처리 실패 시.
    """
    # 1. PostgreSQL 접속 시크릿 설정 확정 및 Airflow Connection 스펙 조립
    resolved_settings = settings if settings is not None else _load_postgres_settings()
    connection_spec = build_postgres_connection_spec(resolved_settings)

    # 2. Airflow Meta DB 세션에 연결 정보 멱등 반영 및 요약 로그 출력 (임포트 부작용 방지를 위해 지연 로거 획득)
    _upsert_airflow_connection(connection_spec)
    logger = LogManager.get_logger(__name__)
    logger.info(
        f"[요약] Airflow Connection '{CONNECTION_ID}' 갱신/생성 작업이 성공적으로 완료되었습니다."
    )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _load_postgres_settings() -> PostgresSettings:
    """환경변수 및 .env에서 PostgresSettings를 로드하고 검증 실패를 ConnectionSetupError로 변환한다."""
    # 1. PostgresSettings 검증 및 설정 오류 표준 래핑
    try:
        return PostgresSettings()
    except ConfigurationError as exc:
        raise ConnectionSetupError(
            message=f"PostgreSQL 접속 시크릿 설정 로드 실패: {exc.message}",
            conn_id=CONNECTION_ID,
            original_exception=exc,
        ) from exc


def _upsert_airflow_connection(connection_spec: dict[str, Any]) -> None:
    """Airflow Meta DB 세션을 열어 Connection 레코드를 멱등 삽입 또는 갱신한다."""
    # 1. 순수 함수 단위 테스트 시 Airflow 초기화 오버헤드를 피하기 위해 런타임 지연 임포트
    from airflow.models.connection import Connection
    from airflow.utils.session import create_session

    # 2. 기존 Connection 조회 후 Upsert 및 트랜잭션 커밋
    conn_id = str(connection_spec["conn_id"])
    try:
        with create_session() as session:
            existing_conn = (
                session.query(Connection)
                .filter(Connection.conn_id == conn_id)
                .first()
            )
            if existing_conn is not None:
                existing_conn.conn_type = connection_spec["conn_type"]
                existing_conn.host = connection_spec["host"]
                existing_conn.port = connection_spec["port"]
                existing_conn.schema = connection_spec["schema"]
                existing_conn.login = connection_spec["login"]
                existing_conn.password = connection_spec["password"]
            else:
                session.add(Connection(**connection_spec))
            session.commit()
    except ConnectionSetupError:
        raise
    except Exception as exc:
        raise ConnectionSetupError(
            message=f"Airflow Meta DB 세션 트랜잭션 실패: {exc}",
            conn_id=conn_id,
            original_exception=exc,
        ) from exc


if __name__ == "__main__":
    upsert_postgres_connection()
