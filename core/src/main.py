"""데이터 파이프라인 애플리케이션의 조합 루트(Composition Root) 겸 최상위 진입점."""

import asyncio
import os
from typing import Any

from src.common.dtos import (
    EXTRACT_MODE_RANGE,
    EXTRACT_MODE_TODAY,
    ResolvedJobSpec,
    normalize_extract_mode,
)
from src.common.log import LogManager
from src.config import (
    PROVIDER_SECRET_MODELS,
    BaseSecretSettings,
    ConfigManager,
    S3Settings,
    load_config,
)
from src.config.schemas.pipeline import BronzeWorkflowConfig
from src.exceptions import ConfigErrorCode, ConfigurationError
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY,
    STATUS_EMPTY_JOBS,
    STATUS_SUCCESS,
    parse_date_range,
    parse_execution_date,
)
from src.pipeline.pipeline_factory import create_pipeline, resolve_workflow_jobs

# ==============================================================================
# Constants & Configuration
# ==============================================================================
ALLOWED_SUCCESS_STATUSES: frozenset[str] = frozenset(  # 정상 종료(exit 0)로 인정하는 배치 상태 화이트리스트
    {STATUS_SUCCESS, STATUS_EMPTY_JOBS, STATUS_EMPTY}
)


# ==============================================================================
# Public API Functions
# ==============================================================================
async def run_workflow(
    workflow_id: str,
    *,
    execution_date: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    extract_mode: str | None = None,
    config: ConfigManager | None = None,
    s3_settings: S3Settings | None = None,
) -> dict[str, Any]:
    """단일 워크플로우의 실행 인자를 검증하고 파이프라인 배치를 비동기 실행한다.

    Args:
        workflow_id (str): 실행할 파이프라인 워크플로우 ID.
        execution_date (str | None, optional): 8자리 기준 거래일(YYYYMMDD).
        start_date (str | None, optional): 구간 백필 시작일(YYYYMMDD).
        end_date (str | None, optional): 구간 백필 종료일(YYYYMMDD).
        extract_mode (str | None, optional): 수집 모드(TODAY/RANGE 등).
            미지정 시 구간 날짜 유무에 따라 RANGE 또는 TODAY로 자동 추론한다.
        config (ConfigManager | None, optional): 사전 로드된 설정 객체.
            미지정 시 ``load_config(domains=["pipeline"])``으로 로드하고
            ``LogManager.configure``를 호출한다. 외부에서 주입한 경우에는 호출자가
            로깅 초기화를 완료했다고 간주해 ``LogManager.configure``를 재호출하지 않는다.
        s3_settings (S3Settings | None, optional): 사전 로드된 S3 시크릿 설정.
            미지정 시 ``S3Settings()``로 생성한다.

    Returns:
        dict[str, Any]: ``pipeline.run_batch``가 반환한 실행 결과 딕셔너리.

    Raises:
        ConfigurationError: 워크플로우 ID 공백, 잘못된 날짜·수집 모드 조합 또는 설정·시크릿 검증 실패 시.
        RuntimeError: 파이프라인 실행 결과가 ``ALLOWED_SUCCESS_STATUSES`` 외의 실패 상태를 반환한 경우.
    """
    # 1. 워크플로우 ID·기준일·구간 백필 날짜·수집 모드 정규화 및 조합 검증 (Fail-Fast)
    (
        resolved_workflow_id,
        resolved_execution_date,
        resolved_extract_mode,
        resolved_start_date,
        resolved_end_date,
    ) = _resolve_workflow_params(
        workflow_id=workflow_id,
        execution_date=execution_date,
        start_date=start_date,
        end_date=end_date,
        extract_mode=extract_mode,
    )

    # 2. 파이프라인 설정 확보 (미주입 시 직접 로드 및 전역 로깅 정책 1회 초기화)
    if config is None:
        resolved_config = load_config(domains=["pipeline"])
        _configure_logging(resolved_config)
    else:
        resolved_config = config
    logger = LogManager.get_logger("main")
    if resolved_start_date and resolved_end_date:
        logger.info(
            f"구간 백필 범위({resolved_start_date}~{resolved_end_date}, "
            f"모드: {resolved_extract_mode})로 실행을 진행합니다."
        )
    elif resolved_execution_date:
        logger.info(
            f"배치 스케줄러 기준 거래일({resolved_execution_date})로 실행을 진행합니다."
        )

    # 3. S3 및 Bronze 공급자 시크릿 초기화 (Fail-Fast)
    resolved_s3_settings = s3_settings if s3_settings is not None else S3Settings()
    bronze_jobs, provider_settings = _load_bronze_jobs_and_secrets(
        resolved_config, resolved_workflow_id
    )

    # 4. 팩토리로 파이프라인 그래프 조립 후 비동기 컨텍스트 실행 및 결과 검증
    async with create_pipeline(
        workflow_id=resolved_workflow_id,
        config=resolved_config,
        s3_settings=resolved_s3_settings,
        provider_settings=provider_settings,
        resolved_jobs=bronze_jobs,
        extract_mode=resolved_extract_mode,
    ) as pipeline:
        result = await pipeline.run_batch(
            execution_date=resolved_execution_date,
            start_date=resolved_start_date,
            end_date=resolved_end_date,
        )
        status = result.get("status")
        logger.info(f"[{resolved_workflow_id}] 실행 완료. 상태: {status}")

        if status not in ALLOWED_SUCCESS_STATUSES:
            raise RuntimeError(
                f"[{resolved_workflow_id}] 파이프라인 내부 가동 중 치명적 배치 오류가 발생했습니다. "
                f"상태코드: {status}, 에러상세: {result.get('error_info')}"
            )
    return result


async def main() -> None:
    """실행 환경설정·로깅·시크릿을 1회 로드하고 대상 워크플로우 파이프라인을 비동기 실행한다.

    Raises:
        ConfigurationError: TARGET_TASK 누락, 잘못된 EXTRACT_MODE 또는 YAML·시크릿 검증 실패 시.
        RuntimeError: 파이프라인 실행 결과가 치명적 실패 상태를 반환한 경우.
    """
    # 1. TARGET_TASK 필수 여부 확인 및 전체 환경변수 인자 사전 검증 (설정 I/O 전 Fail-Fast)
    target_task = (os.environ.get("TARGET_TASK") or "").strip()
    if not target_task:
        raise ConfigurationError(
            "치명적 설정 오류: 'TARGET_TASK' 환경 변수가 설정되지 않았습니다. "
            "배치 스케줄러의 환경 설정이나 로컬 환경 변수 주입을 확인하세요.",
            key_name="TARGET_TASK",
            error_code=ConfigErrorCode.INVALID_ENV,
        )
    (
        resolved_workflow_id,
        resolved_execution_date,
        resolved_extract_mode,
        resolved_start_date,
        resolved_end_date,
    ) = _resolve_workflow_params(
        workflow_id=target_task,
        execution_date=os.environ.get("EXECUTION_DATE"),
        start_date=os.environ.get("START_DATE"),
        end_date=os.environ.get("END_DATE"),
        extract_mode=os.environ.get("EXTRACT_MODE"),
    )

    # 2. 조합 루트에서 파이프라인 설정·전역 로깅·S3 시크릿을 1회 초기화 후 공용 실행기에 위임
    config = load_config(domains=["pipeline"])
    _configure_logging(config)
    s3_settings = S3Settings()
    await run_workflow(
        resolved_workflow_id,
        execution_date=resolved_execution_date,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
        extract_mode=resolved_extract_mode,
        config=config,
        s3_settings=s3_settings,
    )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _configure_logging(config: ConfigManager) -> None:
    """전역 설정 객체의 로깅·경로 정책을 LogManager에 1회 반영한다."""
    # 1. logging·paths 설정을 추출해 LogManager.configure 호출
    logging_cfg = config.global_config.logging
    paths_cfg = config.global_config.paths
    LogManager.configure(
        level=logging_cfg.level,
        log_dir=paths_cfg.log_dir,
        filename=logging_cfg.filename,
        enable_file_handler=logging_cfg.enable_file_handler,
        console_format=logging_cfg.console_format,
    )


def _resolve_workflow_params(
    *,
    workflow_id: str,
    execution_date: str | None,
    start_date: str | None,
    end_date: str | None,
    extract_mode: str | None,
) -> tuple[str, str | None, str, str | None, str | None]:
    """워크플로우 ID·기준일·수집 모드·구간 백필 날짜를 정규화하고 조합 유효성을 검증한다."""
    # 1. workflow_id 필수 여부 확인 (공백 문자열 차단)
    resolved_workflow_id = workflow_id.strip() if isinstance(workflow_id, str) else ""
    if not resolved_workflow_id:
        raise ConfigurationError(
            "치명적 설정 오류: 'workflow_id'가 비어 있습니다.",
            key_name="workflow_id",
            error_code=ConfigErrorCode.INVALID_ENV,
        )

    # 2. 선택적 EXECUTION_DATE(YYYYMMDD) 및 구간 백필 START_DATE/END_DATE 검증
    raw_execution_date = (execution_date or "").strip() or None
    resolved_execution_date = (
        parse_execution_date(raw_execution_date).strftime("%Y%m%d")
        if raw_execution_date is not None
        else None
    )
    raw_start_date = (start_date or "").strip() or None
    raw_end_date = (end_date or "").strip() or None
    parsed_range = parse_date_range(raw_start_date, raw_end_date)
    resolved_start_date = parsed_range[0].strftime("%Y%m%d") if parsed_range is not None else None
    resolved_end_date = parsed_range[1].strftime("%Y%m%d") if parsed_range is not None else None

    # 3. EXTRACT_MODE 정규화 (구간 날짜 지정 + EXTRACT_MODE 미지정 시 RANGE 자동 추론)
    raw_extract_mode = (extract_mode or "").strip()
    if not raw_extract_mode:
        raw_extract_mode = EXTRACT_MODE_RANGE if parsed_range is not None else EXTRACT_MODE_TODAY
    try:
        resolved_extract_mode = normalize_extract_mode(raw_extract_mode)
    except ValueError as exc:
        raise ConfigurationError(
            f"치명적 설정 오류: {exc}",
            key_name="EXTRACT_MODE",
            error_code=ConfigErrorCode.INVALID_ENV,
            original_exception=exc,
        ) from exc

    if resolved_extract_mode == EXTRACT_MODE_RANGE and parsed_range is None:
        raise ConfigurationError(
            "치명적 설정 오류: EXTRACT_MODE='RANGE'에는 START_DATE와 END_DATE가 모두 필요합니다.",
            key_name="START_DATE",
            error_code=ConfigErrorCode.INVALID_ENV,
        )
    if resolved_extract_mode != EXTRACT_MODE_RANGE and parsed_range is not None:
        raise ConfigurationError(
            f"치명적 설정 오류: START_DATE/END_DATE 지정 시 EXTRACT_MODE는 'RANGE'여야 합니다 "
            f"(현재 모드: {resolved_extract_mode!r}).",
            key_name="EXTRACT_MODE",
            error_code=ConfigErrorCode.INVALID_ENV,
        )
    return (
        resolved_workflow_id,
        resolved_execution_date,
        resolved_extract_mode,
        resolved_start_date,
        resolved_end_date,
    )


def _load_bronze_jobs_and_secrets(
    config: ConfigManager,
    workflow_id: str,
) -> tuple[dict[str, ResolvedJobSpec] | None, dict[str, BaseSecretSettings]]:
    """Bronze 워크플로우인 경우 카탈로그를 1회 전개하고 활성 공급자 시크릿만 로드한다."""
    # 1. Bronze 워크플로우 여부 확인 (Silver·Gold는 외부 API 키 불필요)
    pipeline_cfg = config.pipeline
    if pipeline_cfg is None or not isinstance(pipeline_cfg.workflows.get(workflow_id), BronzeWorkflowConfig):
        return None, {}

    # 2. 전역 data_root 기준으로 작업 명세 전개 후 활성 공급자 시크릿만 인스턴스화 (무인증 공개 공급자 None 허용)
    job_specs = resolve_workflow_jobs(
        pipeline_cfg,
        workflow_id,
        data_root=config.global_config.paths.data_root,
    )
    required_providers = sorted({spec.provider.strip().upper() for spec in job_specs.values()})
    provider_settings: dict[str, BaseSecretSettings] = {}
    for provider in required_providers:
        if provider not in PROVIDER_SECRET_MODELS:
            raise ConfigurationError(
                f"공급자 '{provider}'에 대한 시크릿 정책이 PROVIDER_SECRET_MODELS에 등록되지 않았습니다.",
                key_name=provider,
                error_code=ConfigErrorCode.SECRET_VALIDATION,
            )
        secret_cls = PROVIDER_SECRET_MODELS[provider]
        if secret_cls is not None:
            provider_settings[provider] = secret_cls()
    return job_specs, provider_settings


if __name__ == "__main__":
    asyncio.run(main())
