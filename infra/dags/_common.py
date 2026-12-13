"""Airflow 메달리온(Bronze/Silver/Gold) ETL·구간 백필 DAG 공용 팩토리 및 APP_ENV 가드 모듈.

주의:
    Airflow DagBag의 DAG 오탐을 방지하기 위해 이 모듈 전역에서는 DAG 인스턴스를 절대 생성하지 않는다.
"""

from __future__ import annotations

import itertools
import shlex
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from airflow import DAG
    from airflow.operators.bash import BashOperator

# ==============================================================================
# Constants & Configuration
# ==============================================================================
PROJECT_ROOT_DIR: str = "/opt/airflow"  # Airflow 컨테이너 내 파이프라인 루트 디렉터리
MARKET_SCHEDULES: tuple[tuple[str, str, str, str], ...] = (  # 시장별 (시장명, 타임존, 태스크 키, CRON) 규격
    ("asia", "Asia/Seoul", "daily_asia", "0 0 * * *"),
    ("crypto", "Asia/Seoul", "daily_crypto", "10 9 * * *"),
    ("global", "America/New_York", "daily_global", "0 0 * * *"),
)
APP_ENV_GUARD_CMD: str = (  # APP_ENV 미설정 시 즉시 실패(Fail-Fast)시키는 Bash 가드 명령
    'APP_ENV="${AIRFLOW_APP_ENV:-${APP_ENV:-}}" '
    '&& : "${APP_ENV:?APP_ENV must be set via dag_run.conf, Airflow Variable, or container env (dev/prod)}" '
    "&& export APP_ENV"
)
DEFAULT_EXECUTION_DATE_TEMPLATE: str = (  # DAG 타임존 기준 처리 대상 거래일(YYYYMMDD) Jinja 템플릿
    "{{ data_interval_start.in_timezone(dag.timezone).strftime('%Y%m%d') }}"
)

LayerName = Literal["bronze", "silver", "gold"]  # 메달리온 레이어 식별자 타입 별칭


# ==============================================================================
# Public API Functions
# ==============================================================================
def build_pipeline_bash_command(project_root_dir: str = PROJECT_ROOT_DIR) -> str:
    """APP_ENV Fail-Fast 가드와 src.main 실행 명령을 결합한 Bash 커맨드를 반환한다.

    Args:
        project_root_dir (str, optional): Airflow 컨테이너 내 프로젝트 루트 경로.
            기본값은 PROJECT_ROOT_DIR.

    Returns:
        str: APP_ENV 검증 후 PYTHONPATH를 설정하고 ``python -m src.main``을 실행하는 Bash 명령.

    Raises:
        ValueError: ``project_root_dir``가 비어 있거나 공백 문자열인 경우.
    """
    # 1. 프로젝트 루트 경로 공백 검증
    cleaned_root = project_root_dir.strip()
    if not cleaned_root:
        raise ValueError("project_root_dir는 비어 있을 수 없습니다.")

    # 2. APP_ENV Fail-Fast 가드와 셸 이스케이프된 경로 기반 파이프라인 실행 명령 결합
    quoted_root = shlex.quote(cleaned_root)
    return (
        f"{APP_ENV_GUARD_CMD} "
        f"&& cd {quoted_root} "
        f"&& export PYTHONPATH={quoted_root} "
        "&& python -m src.main"
    )


def build_pipeline_task_env(
    target_task: str,
    *,
    execution_date_template: str = DEFAULT_EXECUTION_DATE_TEMPLATE,
    app_env: str | None = None,
    extract_mode: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, str]:
    """BashOperator에 주입할 파이프라인 실행 환경변수 딕셔너리를 조립한다.

    ``append_env=True`` 사용 시 컨테이너 OS 환경변수 ``APP_ENV``가 빈 문자열로
    덮어써지지 않도록 별도 키 ``AIRFLOW_APP_ENV``로 전달한다.

    Args:
        target_task (str): ``src.main``에 전달할 대상 태스크 식별자 (예: ``bronze_daily_asia``).
        execution_date_template (str, optional): 처리 대상 거래일(YYYYMMDD) Jinja 템플릿 또는 문자열.
        app_env (str | None, optional): 명시적 실행 환경명(예: ``"dev"``, ``"prod"``).
        extract_mode (str | None, optional): 수집 범위 모드(예: ``"TODAY"``, ``"RANGE"``).
        start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
        end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

    Returns:
        dict[str, str]: 파이프라인 실행 환경변수 매핑.

    Raises:
        ValueError: ``target_task`` 또는 ``execution_date_template``이 비어 있는 경우.
    """
    # 1. 필수 태스크·날짜 템플릿 비공백 검증
    cleaned_task = target_task.strip()
    if not cleaned_task:
        raise ValueError("target_task는 비어 있을 수 없습니다.")
    cleaned_date_template = execution_date_template.strip()
    if not cleaned_date_template:
        raise ValueError("execution_date_template은 비어 있을 수 없습니다.")

    # 2. 명시적 app_env 또는 None-안전 Airflow 런타임(dag_run.conf / Variable) 템플릿 결정
    resolved_app_env = (
        app_env
        if app_env is not None
        else "{{ ((dag_run.conf or {}).get('app_env') if dag_run else '') or var.value.get('APP_ENV', '') }}"
    )

    # 3. 기본 환경변수 및 선택적 구간 백필 환경변수 조립
    env: dict[str, str] = {
        "AIRFLOW_APP_ENV": resolved_app_env,
        "EXECUTION_DATE": cleaned_date_template,
        "TARGET_TASK": cleaned_task,
    }
    if extract_mode is not None and extract_mode.strip():
        env["EXTRACT_MODE"] = extract_mode.strip().upper()
    if start_date is not None and start_date.strip():
        env["START_DATE"] = start_date.strip()
    if end_date is not None and end_date.strip():
        env["END_DATE"] = end_date.strip()
    return env


def create_medallion_dag(
    dag_id: str,
    description: str,
    schedule: str | None,
    timezone: str,
    task_key: str,
    layers: Sequence[LayerName],
    start_date: tuple[int, int, int],
    end_date: tuple[int, int, int] | None = None,
    catchup: bool = False,
    retries: int = 3,
    retry_delay_minutes: int = 10,
    max_retry_delay_minutes: int = 30,
    max_active_runs: int = 1,
    tags: Sequence[str] = (),
    app_env: str | None = None,
) -> DAG:
    """메달리온(Bronze/Silver/Gold) 레이어 체이닝을 갖춘 일간 Airflow DAG 객체를 생성한다.

    Bronze·Silver 태스크는 날짜 독립 재처리를 위해 ``depends_on_past=False``를 적용하고,
    시계열 룩백 순서 의존성이 있는 Gold 태스크에만 ``depends_on_past=True``를 적용한다.

    Args:
        dag_id (str): Airflow UI에 등록될 DAG 고유 식별자.
        description (str): DAG 설명 문자열.
        schedule (str | None): CRON 표현식 등 Airflow 스케줄 문자열.
        timezone (str): DAG 논리 실행일 및 스케줄 기준 IANA 타임존.
        task_key (str): 시장·배치 태스크 접미사 (예: ``daily_asia``, ``daily_feature_store``).
        layers (Sequence[LayerName]): 순차 실행할 메달리온 레이어 시퀀스.
        start_date (tuple[int, int, int]): 시작일 ``(year, month, day)`` 튜플.
        end_date (tuple[int, int, int] | None, optional): 종료일 ``(year, month, day)`` 튜플.
        catchup (bool, optional): 과거 미실행 구간 백필 여부. 기본값은 False.
        retries (int, optional): 태스크 실패 시 최대 재시도 횟수. 기본값은 3.
        retry_delay_minutes (int, optional): 기본 재시도 대기 시간(분). 기본값은 10.
        max_retry_delay_minutes (int, optional): 지수 백오프 최대 대기 시간(분). 기본값은 30.
        max_active_runs (int, optional): 동시 활성 DAG Run 상한(월별 Upsert 직렬화 기본값 1).
        tags (Sequence[str], optional): Airflow UI 필터링용 태그 시퀀스.
        app_env (str | None, optional): 태스크에 고정 주입할 실행 환경명.

    Returns:
        DAG: 레이어별 BashOperator와 순차 의존성(``>>``)이 구성된 Airflow DAG 인스턴스.

    Raises:
        ValueError: ``layers``가 비어 있거나 미지원·중복 레이어가 포함된 경우.
    """
    # 1. Airflow 및 pendulum 지연 임포트(경량 테스트 환경에서 순수 헬퍼 임포트 지원)
    import pendulum
    from airflow import DAG

    # 2. 실행 대상 메달리온 레이어 검증 및 공용 실행 정책 조립
    validated_layers = _validate_layers(layers)
    default_args = _build_default_args(
        retries=retries,
        retry_delay_minutes=retry_delay_minutes,
        max_retry_delay_minutes=max_retry_delay_minutes,
    )
    bash_command = build_pipeline_bash_command()

    # 3. 타임존이 고정된 시작·종료 일시 계산
    resolved_start_date = pendulum.datetime(*start_date, tz=timezone)
    resolved_end_date = (
        pendulum.datetime(*end_date, tz=timezone) if end_date is not None else None
    )

    # 4. DAG 컨텍스트 내 레이어별 BashOperator 생성 및 순차 체이닝(>>)
    with DAG(
        dag_id=dag_id,
        description=description,
        default_args=default_args,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
        schedule=schedule,
        catchup=catchup,
        max_active_runs=max_active_runs,
        tags=list(tags),
    ) as dag:
        operators = [
            _build_layer_operator(
                layer=layer,
                task_key=task_key,
                bash_command=bash_command,
                app_env=app_env,
            )
            for layer in validated_layers
        ]
        for upstream, downstream in itertools.pairwise(operators):
            upstream >> downstream

    return dag


def create_range_backfill_dag(
    dag_id: str,
    description: str,
    range_start: str,
    range_end: str,
    *,
    include_bronze: bool = True,
    gold_task_key: str = "daily_feature_store",
    retries: int = 3,
    retry_delay_minutes: int = 5,
    max_retry_delay_minutes: int = 15,
    tags: Sequence[str] = (),
    app_env: str | None = None,
) -> DAG:
    """지정 기간(range_start~range_end)을 1회 EXTRACT_MODE=RANGE로 일괄 백필하는 DAG를 생성한다.

    Args:
        dag_id (str): Airflow UI에 등록될 DAG 고유 식별자.
        description (str): DAG 설명 문자열.
        range_start (str): 구간 백필 시작일 (YYYYMMDD).
        range_end (str): 구간 백필 종료일 (YYYYMMDD).
        include_bronze (bool, optional): Bronze 수집 단계 포함 여부. 기본값 True.
        gold_task_key (str, optional): 통합 Gold 워크플로우 접미사. 기본값 ``"daily_feature_store"``.
        retries (int, optional): 태스크 실패 시 최대 재시도 횟수. 기본값 3.
        retry_delay_minutes (int, optional): 기본 재시도 대기 시간(분). 기본값 5.
        max_retry_delay_minutes (int, optional): 지수 백오프 최대 대기 시간(분). 기본값 15.
        tags (Sequence[str], optional): Airflow UI 필터링용 태그 시퀀스.
        app_env (str | None, optional): 태스크에 고정 주입할 실행 환경명.

    Returns:
        DAG: 시장별 Bronze/Silver 병렬 분기 후 통합 Gold로 수렴하는 수동 구간 백필 DAG.

    Raises:
        TypeError: ``range_start`` 또는 ``range_end``가 문자열이 아닌 경우.
        ValueError: ``range_start``/``range_end``가 유효한 8자리 달력 날짜(YYYYMMDD)가 아니거나
            시작일이 종료일보다 늦은 경우.
    """
    # 1. 구간 백필 날짜 형식·순서 사전 검증 및 Airflow·pendulum 지연 임포트
    cleaned_start, cleaned_end = _validate_compact_date_range(range_start, range_end)
    import pendulum
    from airflow import DAG

    default_args = _build_default_args(
        retries=retries,
        retry_delay_minutes=retry_delay_minutes,
        max_retry_delay_minutes=max_retry_delay_minutes,
    )
    bash_command = build_pipeline_bash_command()

    # 2. 시장별 (Bronze → Silver) 분기 생성 후 통합 Gold 태스크로 팬인(Fan-in) 연결
    with DAG(
        dag_id=dag_id,
        description=description,
        default_args=default_args,
        start_date=pendulum.datetime(2024, 1, 1, tz="Asia/Seoul"),
        schedule=None,
        catchup=False,
        max_active_runs=1,
        tags=list(tags),
    ) as dag:
        gold_op = _build_layer_operator(
            layer="gold",
            task_key=gold_task_key,
            bash_command=bash_command,
            app_env=app_env,
            execution_date_template=cleaned_end,
            extract_mode="RANGE",
            start_date=cleaned_start,
            end_date=cleaned_end,
            depends_on_past=False,
        )

        for _, _, task_key, _ in MARKET_SCHEDULES:
            silver_op = _build_layer_operator(
                layer="silver",
                task_key=task_key,
                bash_command=bash_command,
                app_env=app_env,
                execution_date_template=cleaned_end,
                extract_mode="RANGE",
                start_date=cleaned_start,
                end_date=cleaned_end,
                depends_on_past=False,
            )
            if include_bronze:
                bronze_op = _build_layer_operator(
                    layer="bronze",
                    task_key=task_key,
                    bash_command=bash_command,
                    app_env=app_env,
                    execution_date_template=cleaned_end,
                    extract_mode="RANGE",
                    start_date=cleaned_start,
                    end_date=cleaned_end,
                    depends_on_past=False,
                )
                bronze_op >> silver_op >> gold_op
            else:
                silver_op >> gold_op

    return dag


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_compact_date_range(range_start: str, range_end: str) -> tuple[str, str]:
    """구간 백필용 8자리 YYYYMMDD 시작·종료일의 달력 유효성과 순서를 검증한다."""
    # 1. 양쪽 8자리 숫자 형식 및 실제 달력 날짜 검증 후 역전 구간 차단
    parsed_dates: list[tuple[str, datetime]] = []
    for field_name, raw in (("range_start", range_start), ("range_end", range_end)):
        if not isinstance(raw, str):
            raise TypeError(f"{field_name}는 8자리 YYYYMMDD 문자열이어야 합니다: {raw!r}")
        cleaned = raw.strip()
        if len(cleaned) != 8 or not (cleaned.isascii() and cleaned.isdigit()):
            raise ValueError(f"{field_name}는 8자리 YYYYMMDD 형식이어야 합니다: {raw!r}")
        try:
            dt = datetime.strptime(cleaned, "%Y%m%d")
        except ValueError as exc:
            raise ValueError(f"유효하지 않은 달력 날짜({field_name})입니다: {raw!r}") from exc
        parsed_dates.append((cleaned, dt))

    (clean_start, start_dt), (clean_end, end_dt) = parsed_dates
    if start_dt > end_dt:
        raise ValueError(
            f"구간 백필 시작일({clean_start})이 종료일({clean_end})보다 늦습니다."
        )
    return clean_start, clean_end


def _validate_layers(layers: Sequence[LayerName]) -> tuple[LayerName, ...]:
    """요청된 메달리온 레이어 시퀀스의 비공백·유효성·중복 여부를 검증한다."""
    # 1. 빈 시퀀스 및 허용 레이어 외 값·중복 값 차단
    valid_layers = {"bronze", "silver", "gold"}
    layer_tuple = tuple(layers)
    if not layer_tuple:
        raise ValueError("최소 1개 이상의 메달리온 레이어가 필요합니다.")

    seen: set[str] = set()
    for layer in layer_tuple:
        if layer not in valid_layers:
            raise ValueError(f"지원하지 않는 메달리온 레이어입니다: {layer!r}")
        if layer in seen:
            raise ValueError(f"중복된 메달리온 레이어가 지정되었습니다: {layer!r}")
        seen.add(layer)
    return layer_tuple


def _build_default_args(
    retries: int,
    retry_delay_minutes: int,
    max_retry_delay_minutes: int,
) -> dict[str, Any]:
    """재시도 지수 백오프 기본 인자를 조립한다(depends_on_past는 레이어별 개별 제어)."""
    # 1. Airflow DAG default_args 딕셔너리 생성 (Bronze/Silver 장애 연쇄 차단 위해 기본 False)
    return {
        "owner": "AssetMind_DE",
        "depends_on_past": False,
        "retries": retries,
        "retry_delay": timedelta(minutes=retry_delay_minutes),
        "retry_exponential_backoff": True,
        "max_retry_delay": timedelta(minutes=max_retry_delay_minutes),
    }


def _build_layer_operator(
    layer: LayerName,
    task_key: str,
    bash_command: str,
    app_env: str | None,
    *,
    execution_date_template: str = DEFAULT_EXECUTION_DATE_TEMPLATE,
    extract_mode: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    depends_on_past: bool | None = None,
) -> BashOperator:
    """단일 메달리온 레이어(Bronze/Silver/Gold) 실행용 BashOperator를 생성한다."""
    # 1. Airflow BashOperator 지연 임포트 및 레이어별 풀·의존성 옵션 조립
    from airflow.operators.bash import BashOperator

    resolved_depends_on_past = (layer == "gold") if depends_on_past is None else depends_on_past
    operator_kwargs: dict[str, Any] = {
        "task_id": f"run_{layer}_{task_key}",
        "bash_command": bash_command,
        "env": build_pipeline_task_env(
            target_task=f"{layer}_{task_key}",
            execution_date_template=execution_date_template,
            app_env=app_env,
            extract_mode=extract_mode,
            start_date=start_date,
            end_date=end_date,
        ),
        "append_env": True,
        "depends_on_past": resolved_depends_on_past,
    }
    if layer == "bronze":
        operator_kwargs["pool"] = "external_api_pool"

    # 2. BashOperator 인스턴스 반환
    return BashOperator(**operator_kwargs)
