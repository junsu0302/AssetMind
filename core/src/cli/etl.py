"""ETL 도메인 실행 계획 수립, CLI·Lambda 공용 실행 진입점, argparse 서브파서를 정의한다."""

from __future__ import annotations

import argparse
import asyncio
import calendar
import contextlib
import datetime
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.common.dtos import EXTRACT_MODE_RANGE, EXTRACT_MODE_TODAY
from src.common.log import LogManager
from src.common.s3 import create_boto3_s3_client
from src.common.s3_lock import DEFAULT_LOCK_TTL_SECONDS, acquire_s3_lock, build_lock_key
from src.common.sanitize import mask_sensitive_text
from src.config import ConfigManager, S3Settings, load_config
from src.exceptions import ConfigErrorCode, ConfigurationError
from src.pipeline.abstract_pipeline import STATUS_SUCCESS, parse_date_range, parse_execution_date

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 내부 식별자·포맷 공용 상수 (2회 이상 참조)
_LAYER_BRONZE: str = "bronze"  # Bronze 원천 레이어 식별자
_LAYER_SILVER: str = "silver"  # Silver 정규화 레이어 식별자
_LAYER_GOLD_FEATURE_STORE: str = "gold_feature_store"  # Gold Feature Store 레이어 식별자
_LAYER_GOLD_DATA_MART: str = "gold_data_mart"  # Gold Data Mart 레이어 식별자
_LAYER_GOLD: str = "gold"  # Gold 데이터셋 및 카탈로그 레이어 식별자
_DEFAULT_GOLD_DATA_MART_WORKFLOW: str = "gold_data_mart_kospi_swing_20d"  # 기본 Gold Data Mart 워크플로우 ID
_ACTION_RUN: str = "run"  # 단건 일일 배치 실행 액션명
_ACTION_BACKFILL: str = "backfill"  # 구간 분할 백필 실행 액션명
_ACTION_CATALOG: str = "catalog"  # 카탈로그 단독 발행 액션명
_ACTION_WORKFLOW: str = "workflow"  # 개별 워크플로우 직접 실행 액션명
_CHUNK_NONE: str = "none"  # 기간 분할 없음 모드
_DEFAULT_CATALOG_LAYER: str = "all"  # 카탈로그 기본 발행 대상(silver + gold)
_STEP_KIND_WORKFLOW: Literal["workflow"] = "workflow"  # 워크플로우 실행 스텝 종류
_STEP_KIND_CATALOG: Literal["catalog"] = "catalog"  # 카탈로그 발행 스텝 종류
_DOMAIN_ETL: str = "etl"  # ETL CLI 도메인 및 S3 락 도메인명
_DATE_FORMAT_COMPACT: str = "%Y%m%d"  # 표준 8자리 압축 날짜 포맷
_BOOL_PAYLOAD_KEYS: tuple[str, ...] = (  # 엄격한 bool 검증이 적용되는 요청 키 목록
    "publish_catalog", "dry_run", "no_lock", "catalog_strict",
)

# 외부 계약 Public 상수
ETL_LAYERS: tuple[str, ...] = (  # 위상 정렬 기준 지원 ETL 레이어 목록
    _LAYER_BRONZE, _LAYER_SILVER, _LAYER_GOLD_FEATURE_STORE, _LAYER_GOLD_DATA_MART,
)
SCHEDULE_GROUPS: tuple[str, ...] = ("asia", "crypto", "global")  # 일일 배치 스케줄 그룹 순서
GROUP_ALL: str = "all"  # 전체 스케줄 그룹 전개 선택자
CHUNK_MODES: tuple[str, ...] = (_CHUNK_NONE, "year", "month")  # 허용된 백필 기간 분할 단위
CATALOG_LAYERS: tuple[str, ...] = (_DEFAULT_CATALOG_LAYER, _LAYER_SILVER, _LAYER_GOLD)  # 허용된 카탈로그 발행 대상
GROUP_DEFAULT_TIMEZONES: dict[str, str] = {  # 스케줄 그룹별 기본 D-1 기준 IANA 타임존
    "asia": "Asia/Seoul",
    "crypto": "Asia/Seoul",
    "global": "America/New_York",
    GROUP_ALL: "Asia/Seoul",
}
GOLD_DEFAULT_TIMEZONE: str = "America/New_York"  # gold_feature_store·gold_data_mart 전용 실행 시 기본 IANA 타임존
ETL_ACTIONS: tuple[str, ...] = (_ACTION_RUN, _ACTION_BACKFILL, _ACTION_CATALOG, _ACTION_WORKFLOW)  # 허용된 ETL 액션 목록

# CLI·Lambda 공용 요청 페이로드 허용 키 화이트리스트
_SUPPORTED_PAYLOAD_KEYS: frozenset[str] = frozenset(  # execute_etl_request 및 CLI 어댑터 공용 허용 키
    {
        "action", "layers", "group", "date", "start_date", "end_date",
        "chunk_by", "timezone", "catalog_layer", "workflow_id",
        "lock_ttl_seconds", "lock_scope", *_BOOL_PAYLOAD_KEYS,
    }
)


# ==============================================================================
# Public API Classes
# ==============================================================================
@dataclass(frozen=True)
class EtlStep:
    """단일 ETL 실행 계획 스텝(워크플로우 실행 또는 카탈로그 발행)을 나타내는 불변 명세.

    Attributes:
        kind (Literal["workflow", "catalog"]): 스텝 실행 유형.
        target (str): 실행 대상 워크플로우 ID 또는 카탈로그 레이어명.
        extract_mode (str | None): 워크플로우 수집 모드(``TODAY`` 또는 ``RANGE``). 카탈로그 스텝은 ``None``.
        execution_date (str | None): ``TODAY`` 모드 실행 기준일(YYYYMMDD).
        start_date (str | None): ``RANGE`` 모드 구간 시작일(YYYYMMDD).
        end_date (str | None): ``RANGE`` 모드 구간 종료일(YYYYMMDD).
    """

    kind: Literal["workflow", "catalog"]
    target: str
    extract_mode: str | None = None
    execution_date: str | None = None
    start_date: str | None = None
    end_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """스텝 명세를 JSON 직렬화 가능한 딕셔너리로 변환한다.

        Returns:
            dict[str, Any]: 스텝의 모든 필드를 담은 딕셔너리.
        """
        # 1. 고정 필드 순서를 유지한 직렬화 딕셔너리 반환
        return {
            "kind": self.kind,
            "target": self.target,
            "extract_mode": self.extract_mode,
            "execution_date": self.execution_date,
            "start_date": self.start_date,
            "end_date": self.end_date,
        }


# ==============================================================================
# Public API Functions
# ==============================================================================
def resolve_default_target_date(
    timezone_name: str,
    now_utc: datetime.datetime | None = None,
) -> str:
    """지정된 IANA 타임존 기준 직전 달력일(D-1)을 ``YYYYMMDD`` 문자열로 산출한다.

    Args:
        timezone_name (str): 변환 기준 IANA 타임존명(예: ``"Asia/Seoul"``, ``"America/New_York"``).
        now_utc (datetime.datetime | None, optional): 기준 UTC 시각. ``None``이면 현재 UTC 시각을 사용하며,
            naive ``datetime``이 전달되면 UTC로 해석한다.

    Returns:
        str: 해당 타임존의 로컬 날짜에서 1일 전(D-1)을 나타내는 8자리 ``YYYYMMDD`` 문자열.

    Raises:
        ConfigurationError: ``timezone_name``이 비어 있거나 유효한 IANA 타임존이 아닌 경우,
            또는 ``now_utc``가 ``datetime.datetime`` 객체가 아닌 경우.
    """
    # 1. IANA 타임존 검증·로드 및 기준 UTC 시각 확정
    zone = _load_timezone(timezone_name)
    if now_utc is None:
        current_utc = datetime.datetime.now(datetime.UTC)
    elif not isinstance(now_utc, datetime.datetime):
        raise _config_error(f"now_utc는 datetime.datetime 객체여야 합니다: {now_utc!r}", key_name="now_utc")
    elif now_utc.tzinfo is None:
        current_utc = now_utc.replace(tzinfo=datetime.UTC)
    else:
        current_utc = now_utc.astimezone(datetime.UTC)

    # 2. 로컬 달력 날짜 기준 D-1 산출(DST 23/25시간 일자 안전)
    return (current_utc.astimezone(zone).date() - datetime.timedelta(days=1)).strftime(_DATE_FORMAT_COMPACT)


def split_date_range(
    start_date: str | None,
    end_date: str | None,
    chunk_by: str = _CHUNK_NONE,
) -> list[tuple[str, str]]:
    """백필 기간(start_date~end_date)을 검증하고 지정된 단위의 inclusive 청크 목록으로 분할한다.

    Args:
        start_date (str | None): 시작일(YYYYMMDD).
        end_date (str | None): 종료일(YYYYMMDD).
        chunk_by (str, optional): 분할 단위(``"none"``, ``"year"``, ``"month"``). 기본값은 ``"none"``.

    Returns:
        list[tuple[str, str]]: 각 청크의 ``(시작일, 종료일)`` YYYYMMDD inclusive 쌍 목록.

    Raises:
        ConfigurationError: 날짜 누락·형식 오류·역전 구간이거나 ``chunk_by``가 허용값이 아닌 경우.
    """
    # 1. 공용 날짜 구간 파서 재사용 검증 및 분할 단위 정규화
    parsed = parse_date_range(start_date, end_date)
    if parsed is None:
        raise _config_error("백필 구간은 start_date와 end_date를 모두 지정해야 합니다.", key_name="start_date")
    mode = _normalize_choice(chunk_by, CHUNK_MODES, key_name="chunk_by")
    start_dt, end_dt = parsed
    if mode == _CHUNK_NONE:
        return [(start_dt.strftime(_DATE_FORMAT_COMPACT), end_dt.strftime(_DATE_FORMAT_COMPACT))]

    # 2. 달력 연도/월 경계에 맞춰 inclusive 청크 순차 생성(9999-12-31 오버플로 방지 포함)
    chunks: list[tuple[str, str]] = []
    cursor = start_dt
    while cursor <= end_dt:
        boundary = (
            datetime.date(cursor.year, 12, 31)
            if mode == "year"
            else datetime.date(cursor.year, cursor.month, calendar.monthrange(cursor.year, cursor.month)[1])
        )
        chunk_end = min(boundary, end_dt)
        chunks.append((cursor.strftime(_DATE_FORMAT_COMPACT), chunk_end.strftime(_DATE_FORMAT_COMPACT)))
        if chunk_end >= end_dt:
            break
        cursor = chunk_end + datetime.timedelta(days=1)
    return chunks


def plan_etl_steps(
    action: str,
    *,
    layers: str | Sequence[str] | None = None,
    group: str = GROUP_ALL,
    date: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    chunk_by: str = _CHUNK_NONE,
    timezone_name: str | None = None,
    publish_catalog: bool = False,
    catalog_layer: str = _DEFAULT_CATALOG_LAYER,
    workflow_id: str | None = None,
    available_workflows: Mapping[str, Any] | Collection[str] | None = None,
    now_utc: datetime.datetime | None = None,
) -> list[EtlStep]:
    """요청 인자를 검증하고 위상 정렬된 순차 ETL 실행 스텝 목록을 생성한다.

    Args:
        action (str): 실행 액션(``"run"``, ``"backfill"``, ``"catalog"``, ``"workflow"``).
        layers (str | Sequence[str] | None, optional): 실행할 레이어 목록(쉼표 구분 문자열 또는 시퀀스).
        group (str, optional): 대상 스케줄 그룹(``"asia"``, ``"crypto"``, ``"global"``, ``"all"``).
        date (str | None, optional): 단건 실행 기준일(YYYYMMDD). ``run``에서 미지정 시 D-1 자동 산출.
        start_date (str | None, optional): 구간 백필 또는 ``workflow`` RANGE 모드 시작일(YYYYMMDD).
        end_date (str | None, optional): 구간 백필 또는 ``workflow`` RANGE 모드 종료일(YYYYMMDD).
        chunk_by (str, optional): ``backfill`` 기간 분할 단위(``"none"``, ``"year"``, ``"month"``).
        timezone_name (str | None, optional): ``run`` 기본 기준일(D-1) 산출용 IANA 타임존 우선 지정값.
        publish_catalog (bool, optional): 실행 완료 후 카탈로그 발행 스텝 추가 여부.
        catalog_layer (str, optional): 카탈로그 발행 대상(``"all"``, ``"silver"``, ``"gold"``).
        workflow_id (str | None, optional): ``workflow`` 액션 실행 대상 워크플로우 ID.
        available_workflows (Mapping[str, Any] | Collection[str] | None, optional): 설정에 등록된 워크플로우
            매핑(``WorkflowConfig`` 등) 또는 ID 컬렉션. 지정 시 ``gold_data_mart`` 다중 워크플로우 전개와
            계획된 모든 워크플로우 스텝의 존재 여부를 검증한다.
        now_utc (datetime.datetime | None, optional): D-1 산출 시 사용할 기준 UTC 시각.

    Returns:
        list[EtlStep]: 위상 정렬(``bronze`` → ``silver`` → ``gold_feature_store`` → ``gold_data_mart`` → 선택적 ``catalog``)된 스텝 목록.

    Raises:
        ConfigurationError: 액션·레이어·그룹·날짜·분할 단위·타임존·워크플로우 인자가 유효하지 않거나
            상호 모순되거나 ``available_workflows``에 누락된 워크플로우가 포함된 경우.
    """
    # 1. 공통 입력(chunk_by·non-None timezone_name 포함) 사전 검증으로 오타 조기 차단
    normalized_action = _normalize_choice(action, ETL_ACTIONS, key_name="action")
    normalized_group = _normalize_choice(group, (*SCHEDULE_GROUPS, GROUP_ALL), key_name="group")
    normalized_chunk_by = _normalize_choice(chunk_by, CHUNK_MODES, key_name="chunk_by")
    normalized_catalog_layer = _normalize_choice(catalog_layer, CATALOG_LAYERS, key_name="catalog_layer")
    should_publish = _require_strict_bool(publish_catalog, key_name="publish_catalog")
    if timezone_name is not None:
        _load_timezone(timezone_name)
    normalized_layers = _normalize_layers(layers)
    target_groups = SCHEDULE_GROUPS if normalized_group == GROUP_ALL else (normalized_group,)

    # 2. 액션별 금지 인자 차단 및 실행 스텝 전개
    if normalized_action == _ACTION_RUN:
        steps = _plan_run_steps(
            normalized_layers, normalized_group, target_groups,
            date, start_date, end_date, timezone_name, workflow_id, available_workflows, now_utc,
        )
    elif normalized_action == _ACTION_BACKFILL:
        _reject_disallowed_args(_ACTION_BACKFILL, {"date": date, "workflow_id": workflow_id})
        if not normalized_layers:
            raise _config_error(
                f"backfill 액션은 1개 이상의 layers를 지정해야 합니다 (허용: {list(ETL_LAYERS)}).",
                key_name="layers",
            )
        gold_data_mart_targets = (
            _resolve_gold_data_mart_targets(available_workflows)
            if _LAYER_GOLD_DATA_MART in normalized_layers
            else ()
        )
        steps = [
            step
            for chunk_start, chunk_end in split_date_range(start_date, end_date, chunk_by=normalized_chunk_by)
            for step in _expand_layer_steps(
                normalized_layers, target_groups,
                extract_mode=EXTRACT_MODE_RANGE, start_date=chunk_start, end_date=chunk_end,
                gold_data_mart_targets=gold_data_mart_targets,
            )
        ]
    elif normalized_action == _ACTION_CATALOG:
        _reject_disallowed_args(
            _ACTION_CATALOG,
            {"layers": normalized_layers, "workflow_id": workflow_id, "date": date, "start_date": start_date, "end_date": end_date},
        )
        steps = [EtlStep(kind=_STEP_KIND_CATALOG, target=normalized_catalog_layer)]
    else:
        steps = _plan_workflow_steps(workflow_id, normalized_layers, date, start_date, end_date)

    # 3. 비-catalog 액션에서 publish_catalog=True면 전체 스텝 마지막에 1회만 카탈로그 스텝 추가
    if normalized_action != _ACTION_CATALOG and should_publish:
        steps.append(EtlStep(kind=_STEP_KIND_CATALOG, target=normalized_catalog_layer))

    # 4. 등록 워크플로우 목록이 주어진 경우 모든 워크플로우 타깃 존재 여부 검증
    if available_workflows is not None:
        known = set(available_workflows)
        missing = sorted({s.target for s in steps if s.kind == _STEP_KIND_WORKFLOW and s.target not in known})
        if missing:
            raise _config_error(f"설정에 정의되지 않은 워크플로우가 포함되어 있습니다: {missing}", key_name="workflow_id")
    return steps


def execute_etl_request(
    payload: Mapping[str, Any],
    *,
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any]:
    """CLI와 Lambda 어댑터가 공유하는 단일 계약으로 ETL 요청을 계획·직렬화·실행한다.

    Args:
        payload (Mapping[str, Any]): 허용된 ETL 요청 키(``action``, ``layers``, ``group``, ``date``,
            ``start_date``, ``end_date``, ``chunk_by``, ``timezone``, ``publish_catalog``,
            ``catalog_layer``, ``workflow_id``, ``dry_run``, ``lock_ttl_seconds``, ``lock_scope``,
            ``no_lock``, ``catalog_strict``) 매핑. 불리언 필드는 엄격한 ``bool`` 타입만 허용한다.
        now_utc (datetime.datetime | None, optional): D-1 기본 기준일 산출용 기준 UTC 시각.

    Returns:
        dict[str, Any]: ``dry_run=True``이면 로깅 파일·S3·락·시크릿 접근 없이 ``DRY_RUN`` 계획 딕셔너리,
            실행 모드이면 ``SUCCESS`` 또는 ``SUCCESS_WITH_WARNINGS`` 결과 딕셔너리.

    Raises:
        ConfigurationError: 미지원 키, 타입 오류, 잘못된 실행 계획 또는 설정 로드 오류 시.
        S3LockAcquisitionError: ``no_lock=False`` 상태에서 S3 직렬화 락 획득에 실패한 경우.
        AriaError: 충돌 외 S3 락 I/O 오류(권한·네트워크·``BotoCoreError`` 등)가 발생한 경우.
        RuntimeError: 개별 워크플로우 실행이 실패한 경우.
        Exception: ``action == "catalog"``이거나 ``catalog_strict=True``인 상태에서 카탈로그 발행이 실패한 경우.
    """
    # 1. 요청 페이로드 화이트리스트·엄격 타입 파싱 및 파이프라인 설정 로드
    request = _parse_etl_payload(payload)
    config = load_config(domains=["pipeline"])
    if config.pipeline is None:
        raise ConfigurationError(
            "ETL 실행 실패: pipeline 도메인이 로드된 ConfigManager가 필요합니다.",
            key_name="pipeline",
            error_code=ConfigErrorCode.DOMAIN_NOT_FOUND,
        )

    # 2. 실행 계획 수립 및 dry_run 조기 반환(로깅 파일·S3·락·시크릿 부작용 완전 차단)
    steps = plan_etl_steps(
        request["action"],
        layers=request["layers"],
        group=request["group"],
        date=request["date"],
        start_date=request["start_date"],
        end_date=request["end_date"],
        chunk_by=request["chunk_by"],
        timezone_name=request["timezone"],
        publish_catalog=request["publish_catalog"],
        catalog_layer=request["catalog_layer"],
        workflow_id=request["workflow_id"],
        available_workflows=config.pipeline.workflows,
        now_utc=now_utc,
    )
    serialized_steps = [step.to_dict() for step in steps]
    if request["dry_run"]:
        return {
            "status": "DRY_RUN",
            "env": config.env,
            "action": request["action"],
            "steps": serialized_steps,
            "warnings": [],
        }

    # 3. 실실행 모드에서만 전역 로깅 구성·S3 시크릿 로드·선택적 락 획득 후 단일 이벤트 루프 실행
    logging_cfg = config.global_config.logging
    LogManager.configure(
        level=logging_cfg.level,
        log_dir=config.global_config.paths.log_dir,
        filename=logging_cfg.filename,
        enable_file_handler=logging_cfg.enable_file_handler,
        console_format=logging_cfg.console_format,
    )
    s3_settings = S3Settings()
    with _open_etl_lock(
        config, s3_settings,
        no_lock=request["no_lock"], lock_scope=request["lock_scope"], lock_ttl_seconds=request["lock_ttl_seconds"],
    ) as lock_info:
        results, warnings = asyncio.run(
            _execute_steps(steps, request["action"], config, s3_settings, request["catalog_strict"])
        )

    # 4. 최종 실행 상태 및 스텝별 결과 리포트 반환
    return {
        "status": "SUCCESS_WITH_WARNINGS" if warnings else STATUS_SUCCESS,
        "env": config.env,
        "action": request["action"],
        "lock": lock_info,
        "steps": serialized_steps,
        "results": results,
        "warnings": warnings,
    }


def register_etl_subparser(subparsers: Any) -> None:
    """루트 argparse 서브파서에 ``etl`` 도메인 및 하위 액션 서브커맨드를 등록한다.

    Args:
        subparsers (Any): ``ArgumentParser.add_subparsers()``로 생성된 루트 서브파서 액션 객체.
    """
    # 1. etl 루트 서브파서 및 액션별 하위 서브파서 컨테이너 등록
    etl_parser = subparsers.add_parser(_DOMAIN_ETL, help="ETL 파이프라인 일배치 실행·백필·카탈로그 발행")
    actions = etl_parser.add_subparsers(dest="action", required=True, metavar="ACTION")

    # 2. run 서브커맨드 등록
    run_parser = actions.add_parser(_ACTION_RUN, help="지정 레이어 단건 일배치 실행")
    _add_layer_group_arguments(run_parser)
    run_parser.add_argument("--date", default=None, help="실행 기준일 (YYYYMMDD, 미지정 시 D-1)")
    run_parser.add_argument("--timezone", default=None, help="기본 기준일(D-1) 산출용 IANA 타임존")
    _add_catalog_publish_arguments(run_parser)
    _add_execution_arguments(run_parser)

    # 3. backfill 서브커맨드 등록
    backfill_parser = actions.add_parser(_ACTION_BACKFILL, help="지정 기간 분할 백필 실행")
    _add_layer_group_arguments(backfill_parser)
    backfill_parser.add_argument("--from", dest="start_date", required=True, help="백필 시작일 (YYYYMMDD)")
    backfill_parser.add_argument("--to", dest="end_date", required=True, help="백필 종료일 (YYYYMMDD)")
    backfill_parser.add_argument("--chunk-by", default=_CHUNK_NONE, choices=CHUNK_MODES, help="백필 기간 분할 단위 (기본값: none)")
    _add_catalog_publish_arguments(backfill_parser)
    _add_execution_arguments(backfill_parser)

    # 4. catalog 서브커맨드 등록
    catalog_parser = actions.add_parser(_ACTION_CATALOG, help="Silver·Gold 카탈로그 단독 발행")
    catalog_parser.add_argument("--catalog-layer", default=_DEFAULT_CATALOG_LAYER, choices=CATALOG_LAYERS, help="발행 대상 카탈로그 레이어 (기본값: all)")
    _add_execution_arguments(catalog_parser)

    # 5. workflow 서브커맨드 등록
    workflow_parser = actions.add_parser(_ACTION_WORKFLOW, help="개별 워크플로우 ID 직접 실행")
    workflow_parser.add_argument("workflow_id", help="실행할 워크플로우 ID")
    workflow_parser.add_argument("--date", default=None, help="TODAY 모드 실행 기준일 (YYYYMMDD)")
    workflow_parser.add_argument("--from", dest="start_date", default=None, help="RANGE 모드 시작일 (YYYYMMDD)")
    workflow_parser.add_argument("--to", dest="end_date", default=None, help="RANGE 모드 종료일 (YYYYMMDD)")
    _add_catalog_publish_arguments(workflow_parser)
    _add_execution_arguments(workflow_parser)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _config_error(
    message: str, *, key_name: str, original_exception: Exception | None = None
) -> ConfigurationError:
    """ETL 입력·계획 검증 실패용 표준 ConfigurationError를 생성한다."""
    # 1. SCHEMA_VALIDATION 코드로 설정 예외 조립
    return ConfigurationError(
        message=message,
        key_name=key_name,
        error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        original_exception=original_exception,
    )


def _require_strict_bool(value: Any, *, key_name: str) -> bool:
    """문자열이나 정수를 허용하지 않고 순수 bool 인스턴스만 통과시킨다."""
    # 1. 엄격한 bool 타입 검사
    if not isinstance(value, bool):
        raise _config_error(f"{key_name}는 엄격한 bool 값이어야 합니다: {value!r}", key_name=key_name)
    return value


def _normalize_choice(value: Any, allowed: tuple[str, ...], *, key_name: str) -> str:
    """문자열 입력을 공백 제거·소문자 정규화한 뒤 허용 튜플 포함 여부를 검증한다."""
    # 1. 비공백 문자열 검증 및 소문자 정규화 후 허용 집합 확인
    if not isinstance(value, str) or not value.strip():
        raise _config_error(
            f"{key_name}는 비어 있지 않은 문자열이어야 합니다 (허용: {list(allowed)}): {value!r}",
            key_name=key_name,
        )
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise _config_error(
            f"지원하지 않는 {key_name} 값입니다: {value!r} (허용: {list(allowed)})",
            key_name=key_name,
        )
    return normalized


def _load_timezone(timezone_name: Any) -> ZoneInfo:
    """IANA 타임존 문자열을 검증해 ZoneInfo 객체로 반환한다."""
    # 1. 비공백 문자열 검증 및 ZoneInfo 로드
    if not isinstance(timezone_name, str) or not timezone_name.strip():
        raise _config_error(f"timezone은 비어 있지 않은 문자열이어야 합니다: {timezone_name!r}", key_name="timezone")
    try:
        return ZoneInfo(timezone_name.strip())
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise _config_error(f"유효하지 않은 타임존입니다: {timezone_name!r}", key_name="timezone", original_exception=exc) from exc


def _reject_disallowed_args(action: str, values: Mapping[str, Any], *, reason: str = "") -> None:
    """특정 액션에서 허용되지 않는 인자가 전달된 경우 즉시 ConfigurationError를 발생한다."""
    # 1. None 및 빈 튜플(())이 아닌 금지 인자(빈 문자열 포함)를 감지해 차단
    suffix = f" ({reason})" if reason else ""
    for key_name, value in values.items():
        if value is not None and value != ():
            raise _config_error(f"{action} 액션에서는 {key_name}를 지정할 수 없습니다{suffix}.", key_name=key_name)


def _normalize_layers(layers: str | Sequence[str] | None) -> tuple[str, ...]:
    """쉼표 구분 문자열 또는 문자열 시퀀스를 정규화·중복 제거하고 ETL_LAYERS 위상 순서로 정렬한다."""
    # 1. None·빈 문자열 처리 및 쉼표 문자열/문자열 시퀀스 원소 추출(bytes 차단)
    if layers is None or (isinstance(layers, str) and not layers.strip()):
        return ()
    if isinstance(layers, str):
        raw_items = [part.strip().lower() for part in layers.split(",")]
        if any(not item for item in raw_items):
            raise _config_error(f"layers에 빈 항목이 포함되어 있습니다: {layers!r}", key_name="layers")
    elif isinstance(layers, Sequence) and not isinstance(layers, (bytes, bytearray)):
        if any(not isinstance(entry, str) or not entry.strip() for entry in layers):
            raise _config_error(f"layers의 모든 원소는 비어 있지 않은 문자열이어야 합니다: {layers!r}", key_name="layers")
        raw_items = [entry.strip().lower() for entry in layers]
    else:
        raise _config_error(f"layers는 쉼표 구분 문자열 또는 문자열 시퀀스여야 합니다: {layers!r}", key_name="layers")

    # 2. 미지원 레이어 차단 후 중복 제거 및 ETL_LAYERS 위상 순서 정렬
    layer_set = set(raw_items)
    unknown = sorted(layer_set - set(ETL_LAYERS))
    if unknown:
        raise _config_error(f"지원하지 않는 layers 값입니다: {unknown} (허용: {list(ETL_LAYERS)})", key_name="layers")
    return tuple(layer for layer in ETL_LAYERS if layer in layer_set)


def _resolve_gold_data_mart_targets(
    available_workflows: Mapping[str, Any] | Collection[str] | None,
) -> tuple[str, ...]:
    """설정 워크플로우 매핑의 layer 메타데이터 또는 기본 계약으로부터 gold_data_mart 타깃 목록을 산출한다."""
    # 1. layer 속성을 보유한 워크플로우 매핑(실제 WorkflowConfig 등)이면 선언 순서대로 gold_data_mart 추출
    if isinstance(available_workflows, Mapping) and any(
        isinstance(getattr(wf, "layer", None), str) for wf in available_workflows.values()
    ):
        matched = tuple(
            str(wf_id)
            for wf_id, wf in available_workflows.items()
            if getattr(wf, "layer", None) == _LAYER_GOLD_DATA_MART
        )
        if not matched:
            raise _config_error(
                f"설정에 '{_LAYER_GOLD_DATA_MART}' 레이어 워크플로우가 정의되어 있지 않습니다.",
                key_name="layers",
            )
        return matched

    # 2. 미주입(None)·문자열 리스트·스텁 dict 등 layer 메타 부재 시 기본 Gold Data Mart 워크플로우 반환
    return (_DEFAULT_GOLD_DATA_MART_WORKFLOW,)


def _expand_layer_steps(
    layers: tuple[str, ...],
    target_groups: tuple[str, ...],
    *,
    extract_mode: str,
    execution_date: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    gold_data_mart_targets: tuple[str, ...] = (_DEFAULT_GOLD_DATA_MART_WORKFLOW,),
) -> list[EtlStep]:
    """위상 정렬된 레이어 튜플과 대상 그룹을 워크플로우 EtlStep 목록으로 전개한다."""
    # 1. 레이어별 타깃 목록(bronze/silver는 그룹별, gold_feature_store는 단일, gold_data_mart는 선언 목록) 확장
    steps: list[EtlStep] = []
    for layer in layers:
        if layer in (_LAYER_BRONZE, _LAYER_SILVER):
            targets = tuple(f"{layer}_daily_{group_name}" for group_name in target_groups)
        elif layer == _LAYER_GOLD_FEATURE_STORE:
            targets = ("gold_daily_feature_store",)
        elif layer == _LAYER_GOLD_DATA_MART:
            targets = gold_data_mart_targets
        else:
            raise _config_error(f"지원하지 않는 ETL 레이어입니다: {layer!r} (허용: {list(ETL_LAYERS)})", key_name="layers")
        steps.extend(
            EtlStep(
                kind=_STEP_KIND_WORKFLOW,
                target=target,
                extract_mode=extract_mode,
                execution_date=execution_date,
                start_date=start_date,
                end_date=end_date,
            )
            for target in targets
        )
    return steps


def _plan_run_steps(
    layers: tuple[str, ...],
    group: str,
    target_groups: tuple[str, ...],
    date: str | None,
    start_date: str | None,
    end_date: str | None,
    timezone_name: str | None,
    workflow_id: str | None,
    available_workflows: Mapping[str, Any] | Collection[str] | None,
    now_utc: datetime.datetime | None,
) -> list[EtlStep]:
    """run 액션의 필수 인자 검증·기본 D-1 기준일 산출·위상 전개 스텝을 생성한다."""
    # 1. 필수 layers 및 모순 인자(start_date/end_date/workflow_id) 차단
    _reject_disallowed_args(_ACTION_RUN, {"start_date": start_date, "end_date": end_date, "workflow_id": workflow_id})
    if not layers:
        raise _config_error(
            f"run 액션은 1개 이상의 layers를 지정해야 합니다 (허용: {list(ETL_LAYERS)}).",
            key_name="layers",
        )

    # 2. 기준일 확정(명시 date 우선, 미지정 시 timezone_name > Gold 전용 레이어 > 그룹 기본 타임존 D-1)
    if date is not None:
        target_date = parse_execution_date(date).strftime(_DATE_FORMAT_COMPACT)
    else:
        is_gold_only = set(layers) <= {_LAYER_GOLD_FEATURE_STORE, _LAYER_GOLD_DATA_MART}
        resolved_tz = (
            timezone_name
            if timezone_name is not None
            else (GOLD_DEFAULT_TIMEZONE if is_gold_only else GROUP_DEFAULT_TIMEZONES[group])
        )
        target_date = resolve_default_target_date(resolved_tz, now_utc)
    gold_data_mart_targets = (
        _resolve_gold_data_mart_targets(available_workflows)
        if _LAYER_GOLD_DATA_MART in layers
        else ()
    )
    return _expand_layer_steps(
        layers, target_groups, extract_mode=EXTRACT_MODE_TODAY, execution_date=target_date,
        gold_data_mart_targets=gold_data_mart_targets,
    )


def _plan_workflow_steps(
    workflow_id: str | None,
    layers: tuple[str, ...],
    date: str | None,
    start_date: str | None,
    end_date: str | None,
) -> list[EtlStep]:
    """workflow 액션의 단일 대상 워크플로우 ID와 TODAY/RANGE 모드를 확정한다."""
    # 1. 필수 workflow_id 검증 및 모순 layers 차단
    _reject_disallowed_args(_ACTION_WORKFLOW, {"layers": layers})
    if not isinstance(workflow_id, str) or not workflow_id.strip():
        raise _config_error("workflow 액션은 비어 있지 않은 workflow_id를 지정해야 합니다.", key_name="workflow_id")
    clean_workflow_id = workflow_id.strip()

    # 2. 구간(start_date/end_date) 유무에 따라 RANGE 또는 TODAY 스텝 조립
    parsed_range = parse_date_range(start_date, end_date)
    if parsed_range is not None:
        _reject_disallowed_args(_ACTION_WORKFLOW, {"date": date}, reason="start_date/end_date와 동시 지정 불가")
        return [
            EtlStep(
                kind=_STEP_KIND_WORKFLOW,
                target=clean_workflow_id,
                extract_mode=EXTRACT_MODE_RANGE,
                start_date=parsed_range[0].strftime(_DATE_FORMAT_COMPACT),
                end_date=parsed_range[1].strftime(_DATE_FORMAT_COMPACT),
            )
        ]

    target_date = parse_execution_date(date).strftime(_DATE_FORMAT_COMPACT) if date is not None else None
    return [EtlStep(kind=_STEP_KIND_WORKFLOW, target=clean_workflow_id, extract_mode=EXTRACT_MODE_TODAY, execution_date=target_date)]


def _parse_etl_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """execute_etl_request 입력 매핑의 허용 키·엄격 불리언·락 옵션을 검증해 정규화한다."""
    # 1. Mapping 타입 및 허용 키 화이트리스트 검증(비문자열 키 혼합 정렬 안전)
    if not isinstance(payload, Mapping):
        raise _config_error(f"ETL 요청 payload는 매핑(dict)이어야 합니다: {payload!r}", key_name="payload")
    unknown_keys = sorted(set(payload.keys()) - _SUPPORTED_PAYLOAD_KEYS, key=str)
    if unknown_keys:
        raise _config_error(f"지원하지 않는 ETL 요청 키가 포함되어 있습니다: {unknown_keys}", key_name=str(unknown_keys[0]))

    # 2. 액션 정규화 및 락 옵션·엄격 bool 필드 검증
    normalized_action = _normalize_choice(payload.get("action"), ETL_ACTIONS, key_name="action")
    raw_ttl = payload.get("lock_ttl_seconds")
    lock_ttl_seconds = DEFAULT_LOCK_TTL_SECONDS if raw_ttl is None else raw_ttl
    if isinstance(lock_ttl_seconds, bool) or not isinstance(lock_ttl_seconds, int) or lock_ttl_seconds < 1:
        raise _config_error(f"lock_ttl_seconds는 1 이상의 정수여야 합니다: {lock_ttl_seconds!r}", key_name="lock_ttl_seconds")

    raw_scope = payload.get("lock_scope")
    default_scope = _ACTION_CATALOG if normalized_action == _ACTION_CATALOG else "pipeline"
    lock_scope = default_scope if raw_scope is None else raw_scope
    build_lock_key(_DOMAIN_ETL, lock_scope)
    bool_flags = {key: _require_strict_bool(payload.get(key, False), key_name=key) for key in _BOOL_PAYLOAD_KEYS}

    # 3. 기본값이 반영된 정규화 요청 딕셔너리 반환
    return {
        "action": normalized_action,
        "layers": payload.get("layers"),
        "group": GROUP_ALL if payload.get("group") is None else payload["group"],
        "date": payload.get("date"),
        "start_date": payload.get("start_date"),
        "end_date": payload.get("end_date"),
        "chunk_by": _CHUNK_NONE if payload.get("chunk_by") is None else payload["chunk_by"],
        "timezone": payload.get("timezone"),
        "catalog_layer": _DEFAULT_CATALOG_LAYER if payload.get("catalog_layer") is None else payload["catalog_layer"],
        "workflow_id": payload.get("workflow_id"),
        "lock_ttl_seconds": lock_ttl_seconds,
        "lock_scope": lock_scope,
        **bool_flags,
    }


def _open_etl_lock(
    config: ConfigManager,
    s3_settings: S3Settings,
    *,
    no_lock: bool,
    lock_scope: str,
    lock_ttl_seconds: int,
) -> contextlib.AbstractContextManager[dict[str, Any] | None]:
    """no_lock 여부에 따라 nullcontext 또는 gold 버킷 기반 S3 직렬화 락 컨텍스트를 반환한다."""
    # 1. no_lock=True면 S3 클라이언트 생성 없이 빈 컨텍스트 반환
    if no_lock:
        return contextlib.nullcontext(None)

    # 2. gold 데이터셋 버킷과 백엔드 정책으로 Boto3 S3 클라이언트를 재사용해 락 컨텍스트 구성
    gold_dataset, s3_backend = config.global_config.storage.resolve_s3_dataset(_LAYER_GOLD)
    s3_client = create_boto3_s3_client(s3_backend.region, s3_settings, io_policy=s3_backend.io_policy)
    return acquire_s3_lock(
        s3_client, gold_dataset.bucket_name, domain=_DOMAIN_ETL, scope=lock_scope, ttl_seconds=lock_ttl_seconds
    )


async def _execute_steps(
    steps: Sequence[EtlStep],
    action: str,
    config: ConfigManager,
    s3_settings: S3Settings,
    catalog_strict: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    """단일 이벤트 루프 내에서 계획된 워크플로우·카탈로그 스텝을 순차 실행한다."""
    # 1. 워크플로우 스텝 존재 시 run_workflow를 루프 진입 전 1회만 지연 임포트
    run_workflow_fn: Callable[..., Awaitable[Any]] | None = None
    if any(step.kind == _STEP_KIND_WORKFLOW for step in steps):
        from src.main import run_workflow

        run_workflow_fn = run_workflow

    # 2. 스텝 순회 실행(비-catalog 비엄격 모드의 카탈로그 예외만 마스킹된 warning으로 격리)
    results: list[dict[str, Any]] = []
    warnings: list[str] = []
    for step in steps:
        if step.kind == _STEP_KIND_WORKFLOW:
            if not callable(run_workflow_fn):
                raise RuntimeError("src.main.run_workflow가 호출 가능한 객체가 아닙니다.")
            step_result = await run_workflow_fn(
                step.target,
                execution_date=step.execution_date,
                start_date=step.start_date,
                end_date=step.end_date,
                extract_mode=step.extract_mode,
                config=config,
                s3_settings=s3_settings,
            )
            step_status = (step_result.get("status") if isinstance(step_result, Mapping) else None) or STATUS_SUCCESS
            results.append({"step": step.to_dict(), "status": step_status, "result": step_result})
        elif step.kind == _STEP_KIND_CATALOG:
            try:
                catalog_result = _execute_catalog_step(step, config, s3_settings)
            except Exception as exc:
                if action == _ACTION_CATALOG or catalog_strict:
                    raise
                masked_error = mask_sensitive_text(str(exc))
                warning_msg = f"카탈로그 발행({step.target}) 실패 (적재된 데이터 산출물은 보존됨): {masked_error}"
                LogManager.get_logger(__name__).warning(warning_msg)
                warnings.append(warning_msg)
                results.append({"step": step.to_dict(), "status": "WARNING", "error": masked_error})
            else:
                results.append({"step": step.to_dict(), "status": STATUS_SUCCESS, "result": catalog_result})
        else:
            raise _config_error(f"지원하지 않는 ETL 스텝 종류입니다: {step.kind!r}", key_name="kind")
    return results, warnings


def _execute_catalog_step(step: EtlStep, config: ConfigManager, s3_settings: S3Settings) -> dict[str, Any]:
    """카탈로그 발행 함수를 지연 임포트해 선택된 레이어(all/silver/gold)를 발행한다."""
    # 1. 무거운 pandas/pyarrow 임포트를 실행 시점으로 지연 후 대상 레이어 발행
    from src.pipeline.controls.catalog import publish_gold_catalog, publish_silver_catalog

    published: dict[str, Any] = {}
    if step.target in (_DEFAULT_CATALOG_LAYER, _LAYER_SILVER):
        published[_LAYER_SILVER] = publish_silver_catalog(config, s3_settings)
    if step.target in (_DEFAULT_CATALOG_LAYER, _LAYER_GOLD):
        published[_LAYER_GOLD] = publish_gold_catalog(config, s3_settings)
    return published


def _add_layer_group_arguments(parser: argparse.ArgumentParser) -> None:
    """run·backfill 서브파서에 공통 --layers 및 --group 옵션을 추가한다."""
    # 1. 필수 layers 및 기본값이 all인 group 옵션 등록
    parser.add_argument("--layers", required=True, help=f"실행 레이어 목록(쉼표 구분, 허용: {', '.join(ETL_LAYERS)})")
    parser.add_argument("--group", default=GROUP_ALL, choices=(*SCHEDULE_GROUPS, GROUP_ALL), help="대상 스케줄 그룹 (기본값: all)")


def _add_catalog_publish_arguments(parser: argparse.ArgumentParser) -> None:
    """서브파서에 후행 카탈로그 발행 관련 공통 CLI 옵션을 추가한다."""
    # 1. publish-catalog, catalog-layer, catalog-strict 옵션 등록
    parser.add_argument("--publish-catalog", action="store_true", help="실행 완료 후 카탈로그 메타데이터를 함께 발행")
    parser.add_argument("--catalog-layer", default=_DEFAULT_CATALOG_LAYER, choices=CATALOG_LAYERS, help="후행 카탈로그 발행 대상 레이어 (기본값: all)")
    parser.add_argument("--catalog-strict", action="store_true", help="후행 카탈로그 발행 실패 시 경고가 아닌 즉시 실패로 종료")


def _add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    """서브파서에 dry-run·S3 락 제어 공통 옵션과 실행 핸들러를 바인딩한다."""
    # 1. dry-run·락 제어 옵션 등록 및 루트 CLI 디스패치용 공통 핸들러 바인딩
    parser.add_argument("--dry-run", action="store_true", help="S3·락·시크릿 접근 없이 실행 계획(JSON)만 출력")
    parser.add_argument("--lock-scope", default=None, help="S3 직렬화 락 스코프 오버라이드")
    parser.add_argument("--lock-ttl", dest="lock_ttl_seconds", type=int, default=None, help=f"S3 직렬화 락 TTL(초, 기본값: {DEFAULT_LOCK_TTL_SECONDS})")
    parser.add_argument("--no-lock", action="store_true", help="S3 직렬화 락 없이 실행")
    parser.set_defaults(handler=_handle_etl_command)


def _handle_etl_command(args: argparse.Namespace) -> dict[str, Any]:
    """파싱된 argparse Namespace에서 ETL 계약 키만 추출해 execute_etl_request를 호출한다."""
    # 1. CLI 라우팅 속성(handler/domain)을 제외하고 공용 페이로드 키만 전달
    raw_vars = vars(args)
    return execute_etl_request({key: raw_vars[key] for key in _SUPPORTED_PAYLOAD_KEYS if key in raw_vars})
