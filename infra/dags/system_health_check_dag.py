"""PostgreSQL 통합 데이터베이스 연결성과 쿼리 실행 가능 여부를 정기 점검하는 Airflow DAG 모듈."""

from contextlib import closing
from datetime import datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

from src.common.decorators.log_decorator import log_decorator
from src.common.log import LogManager

# ==============================================================================
# Constants & Configuration
# ==============================================================================
TARGET_CONN_ID: str = "postgres_conn"  # 연결성 점검 대상 Airflow PostgreSQL Connection ID


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
class DatabaseConnectivityError(Exception):
    """DB 통신 실패 시 발생하는 커스텀 예외 (AriaError로 자동 래핑됨)."""


@log_decorator(logger_name="HealthCheck", suppress_error=False)
def check_postgres_connectivity(**context: Any) -> str:
    """PostgresHook을 사용하여 통합 데이터베이스와의 통신 및 쿼리 실행을 검증한다.

    Args:
        **context (Any): Airflow Task Instance 실행 컨텍스트.

    Returns:
        str: DB 통신 및 헬스 체크 쿼리 실행 성공 메시지.

    Raises:
        DatabaseConnectivityError: 연결 실패 또는 쿼리 결과가 예상과 다른 경우.
    """
    # 1. 임포트 시점 디스크 로그 파일 생성 부작용을 막기 위해 태스크 실행 시점에 로거 획득
    del context
    logger = LogManager.get_logger(__name__)

    # 2. SELECT 1 헬스 체크 쿼리 실행 및 결과 검증
    try:
        if _execute_postgres_health_query(TARGET_CONN_ID):
            success_msg = (
                f"[요약] DB('{TARGET_CONN_ID}') 통신 및 쿼리 실행이 정상적으로 확인되었습니다."
            )
            logger.info(success_msg)
            return success_msg

        error_msg = f"DB('{TARGET_CONN_ID}') 연결 검증 실패: 쿼리 결과가 예상과 다릅니다."
        logger.error(error_msg)
        raise DatabaseConnectivityError(error_msg)
    except DatabaseConnectivityError:
        raise
    except Exception as exc:
        error_msg = f"DB('{TARGET_CONN_ID}') 연결 실패: {exc!s}"
        logger.error(error_msg)
        raise DatabaseConnectivityError(error_msg) from exc


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _execute_postgres_health_query(conn_id: str) -> bool:
    """PostgreSQL 커넥션과 커서를 안전하게 닫으며 SELECT 1 헬스 체크 쿼리를 실행한다."""
    # 1. PostgresHook 연결 획득 후 closing 컨텍스트로 cursor·connection 누수 원천 차단
    hook = PostgresHook(postgres_conn_id=conn_id)
    with closing(hook.get_conn()) as connection, closing(connection.cursor()) as cursor:
        cursor.execute("SELECT 1;")
        result = cursor.fetchone()
    return bool(result and result[0] == 1)


# ==============================================================================
# DAG Definition
# ==============================================================================
with DAG(
    dag_id="infra_connectivity_health_check",
    default_args={
        "owner": "DataPlatform-Admin",
        "depends_on_past": False,
        "start_date": datetime(2024, 4, 27),
        "email_on_failure": False,
        "email_on_retry": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
    description="인프라 연결성 정기 점검용 DAG",
    schedule="@hourly",
    catchup=False,
    tags=["infra", "health-check", "monitoring"],
) as dag:
    PythonOperator(
        task_id="check_postgres_connectivity",
        python_callable=check_postgres_connectivity,
    )
