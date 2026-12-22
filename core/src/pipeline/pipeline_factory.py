"""통합 설정(ConfigManager)과 시크릿을 받아 메달리온 레이어별 파이프라인을 조립하는 팩토리."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from src.common.dtos import EXTRACT_MODE_TODAY, ResolvedJobSpec
from src.config import find_project_root
from src.config.schemas.config import ConfigManager
from src.config.schemas.pipeline import (
    BronzeWorkflowConfig,
    GoldDataMartWorkflowConfig,
    GoldWorkflowConfig,
    PipelineConfig,
    SilverWorkflowConfig,
    SourceCatalogConfig,
    SourceEndpointConfig,
    WorkflowSelectorConfig,
)
from src.config.secrets import BaseSecretSettings, S3Settings
from src.exceptions import ConfigErrorCode, ConfigurationError
from src.pipeline.abstract_pipeline import AbstractPipeline

if TYPE_CHECKING:
    from src.pipeline.controls.manifest import S3ManifestStore


# ==============================================================================
# Public API Functions
# ==============================================================================
def resolve_workflow_jobs(
    pipeline_config: PipelineConfig,
    workflow_id: str,
    project_root: Path | None = None,
    data_root: Path | None = None,
) -> dict[str, ResolvedJobSpec]:
    """워크플로우 셀렉터와 활성 카탈로그 CSV(vendor_symbols.csv 등)를 결합해 작업 명세를 전개한다.

    Args:
        pipeline_config (PipelineConfig): 스키마 검증이 완료된 파이프라인 도메인 설정.
        workflow_id (str): 전개할 워크플로우 식별자 (예: "bronze_daily_asia", "silver_daily_asia").
        project_root (Path | None, optional): 카탈로그 상대 경로 해석 기준 루트. None이면 자동 탐색한다.
        data_root (Path | None, optional): 전역 데이터 루트 경로(global.paths.data_root).
            지정 시 "data/" 접두사 카탈로그 경로를 해당 디렉토리 기준으로 치환 해석한다.

    Returns:
        dict[str, ResolvedJobSpec]: 작업 ID(job_id)를 키로 하는 불변 작업 명세 딕셔너리.
            Gold 워크플로우처럼 카탈로그 작업 전개가 불필요한 레이어는 빈 딕셔너리({})를 반환한다.

    Raises:
        ConfigurationError: 워크플로우 미존재, 루트 탐색 실패, CSV 누락·컬럼·FK·조인·빈 셀 오류,
            중복 job_id 또는 활성 작업 0건인 경우.
    """
    # 1. 워크플로우 유형별 적용 셀렉터 추출 (Silver는 상류 Bronze 셀렉터 상속)
    selector = _extract_workflow_selector(pipeline_config, workflow_id)
    if selector is None:
        return {}

    # 2. 프로젝트 루트 확정 후 셀렉터 조건에 맞는 소스별 카탈로그 CSV 전개
    resolved_root = project_root if project_root is not None else find_project_root()
    if resolved_root is None or not resolved_root.is_dir():
        raise ConfigurationError(
            f"유효한 프로젝트 루트(pyproject.toml) 디렉토리를 찾을 수 없습니다: {resolved_root}",
            file_path=resolved_root,
            error_code=(
                ConfigErrorCode.INVALID_CONFIG_DIR
                if project_root is not None
                else ConfigErrorCode.PROJECT_ROOT_NOT_FOUND
            ),
        )

    resolved_jobs: dict[str, ResolvedJobSpec] = {}
    csv_cache: dict[Path, tuple[list[str], list[dict[str, str]]]] = {}

    for source_id, source in pipeline_config.sources.items():
        if (
            (selector.enabled_only and not source.enabled)
            or (selector.sources is not None and source_id not in selector.sources)
            or (selector.asset_classes is not None and source.asset_class not in selector.asset_classes)
        ):
            continue
        expanded = _expand_source_jobs(
            source_id=source_id,
            source=source,
            selector=selector,
            project_root=resolved_root,
            data_root=data_root,
            csv_cache=csv_cache,
        )
        for job_id, job_spec in expanded.items():
            if job_id in resolved_jobs:
                raise ConfigurationError(
                    f"카탈로그 전개 중 중복된 job_id('{job_id}')가 발견되었습니다 "
                    f"(기존: '{resolved_jobs[job_id].source_id}', 신규: '{source_id}').",
                    key_name=job_id,
                    error_code=ConfigErrorCode.KEY_CONFLICT,
                )
            resolved_jobs[job_id] = job_spec

    # 3. 실행 가능 작업 부재 시 조기 실패
    if not resolved_jobs:
        raise ConfigurationError(
            f"워크플로우 '{workflow_id}' 셀렉터 조건에 일치하는 활성 작업이 없습니다.",
            key_name=workflow_id,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    return resolved_jobs


def create_pipeline(
    workflow_id: str,
    config: ConfigManager,
    s3_settings: S3Settings,
    provider_settings: Mapping[str, BaseSecretSettings] | None = None,
    project_root: Path | None = None,
    resolved_jobs: dict[str, ResolvedJobSpec] | None = None,
    extract_mode: str = EXTRACT_MODE_TODAY,
) -> AbstractPipeline:
    """workflow_id에 해당하는 레이어 파이프라인과 하위 서비스·팩토리를 조립해 반환한다.

    Args:
        workflow_id (str): 실행할 워크플로우 고유 식별자 (예: "bronze_daily_asia").
        config (ConfigManager): 진입점에서 로드·검증된 통합 설정 객체.
        s3_settings (S3Settings): 진입점에서 로드된 S3 접속 시크릿 설정.
        provider_settings (Mapping[str, BaseSecretSettings] | None, optional):
            Bronze 수집에 필요한 외부 API 공급자 시크릿 매핑.
        project_root (Path | None, optional): 카탈로그 CSV 상대 경로 해석 루트.
        resolved_jobs (dict[str, ResolvedJobSpec] | None, optional):
            진입점에서 이미 전개된 작업 명세. 주입 시 CSV 중복 파싱을 생략한다.
        extract_mode (str, optional): Bronze 파이프라인에 바인딩할 기본 수집 범위 모드.
            기본값 EXTRACT_MODE_TODAY.

    Returns:
        AbstractPipeline: 의존성 주입이 완료된 Bronze/Silver/Gold/GoldDataMart 파이프라인 인스턴스.

    Raises:
        ConfigurationError: pipeline 도메인 미로드 또는 workflow_id 미존재·미지원 유형 시.
    """
    # 1. 통합 설정의 pipeline 도메인 및 대상 워크플로우 존재 검증 (Fail-Fast)
    if config.pipeline is None:
        raise ConfigurationError(
            "파이프라인 조립 실패: pipeline 도메인이 로드된 ConfigManager가 필요합니다.",
            key_name="pipeline",
            error_code=ConfigErrorCode.DOMAIN_NOT_FOUND,
        )
    pipeline_cfg = config.pipeline
    workflow = pipeline_cfg.workflows.get(workflow_id)
    if workflow is None:
        raise ConfigurationError(
            f"워크플로우 '{workflow_id}'를 pipeline.workflows에서 찾을 수 없습니다.",
            key_name=workflow_id,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )

    # 2. Discriminated Union 워크플로우 유형별 파이프라인 서비스 그래프 조립 (global_config는 분기 내부에서만 접근)
    if isinstance(workflow, BronzeWorkflowConfig):
        return _create_bronze_pipeline(
            workflow_id=workflow_id,
            workflow=workflow,
            config=config,
            pipeline_cfg=pipeline_cfg,
            s3_settings=s3_settings,
            provider_settings=provider_settings or {},
            project_root=project_root,
            resolved_jobs=resolved_jobs,
            extract_mode=extract_mode,
        )
    if isinstance(workflow, SilverWorkflowConfig):
        return _create_silver_pipeline(
            workflow_id=workflow_id,
            workflow=workflow,
            config=config,
            pipeline_cfg=pipeline_cfg,
            s3_settings=s3_settings,
            project_root=project_root,
            resolved_jobs=resolved_jobs,
        )
    if isinstance(workflow, GoldWorkflowConfig):
        return _create_gold_pipeline(
            workflow_id=workflow_id,
            workflow=workflow,
            config=config,
            pipeline_cfg=pipeline_cfg,
            s3_settings=s3_settings,
        )
    if isinstance(workflow, GoldDataMartWorkflowConfig):
        return _create_gold_data_mart_pipeline(
            workflow_id=workflow_id,
            workflow=workflow,
            config=config,
            pipeline_cfg=pipeline_cfg,
            s3_settings=s3_settings,
            project_root=project_root,
        )
    raise ConfigurationError(
        f"지원하지 않는 파이프라인 워크플로우 유형입니다: {type(workflow).__name__}",
        key_name=workflow_id,
        error_code=ConfigErrorCode.SCHEMA_VALIDATION,
    )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _create_bronze_pipeline(
    workflow_id: str,
    workflow: BronzeWorkflowConfig,
    config: ConfigManager,
    pipeline_cfg: PipelineConfig,
    s3_settings: S3Settings,
    provider_settings: Mapping[str, BaseSecretSettings],
    project_root: Path | None,
    resolved_jobs: dict[str, ResolvedJobSpec] | None,
    extract_mode: str,
) -> AbstractPipeline:
    """BronzePipeline과 ExtractorService·LoaderService·S3ManifestStore 의존 그래프를 조립한다."""
    # 1. 지연 임포트로 미사용 레이어 로딩 차단 및 data_root 기반 카탈로그 작업 명세 재사용·전개
    from src.extractor.extractor_service import ExtractorService
    from src.loader.loader_service import LoaderService
    from src.pipeline.bronze_pipeline import BronzePipeline

    data_root = config.global_config.paths.data_root
    job_specs = (
        resolved_jobs
        if resolved_jobs is not None
        else resolve_workflow_jobs(
            pipeline_cfg,
            workflow_id,
            project_root=project_root,
            data_root=data_root,
        )
    )
    extractor_service = ExtractorService(
        job_specs=job_specs,
        provider_settings=provider_settings,
    )
    loader_service = LoaderService(
        storage_config=config.global_config.storage,
        target_dataset=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    manifest_store = _create_manifest_store(
        config=config,
        dataset_key=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    return BronzePipeline(
        task_name=workflow_id,
        workflow_config=workflow,
        extractor_service=extractor_service,
        loader_service=loader_service,
        job_specs=job_specs,
        manifest_store=manifest_store,
        extract_mode=extract_mode,
    )


def _create_silver_pipeline(
    workflow_id: str,
    workflow: SilverWorkflowConfig,
    config: ConfigManager,
    pipeline_cfg: PipelineConfig,
    s3_settings: S3Settings,
    project_root: Path | None,
    resolved_jobs: dict[str, ResolvedJobSpec] | None,
) -> AbstractPipeline:
    """SilverPipeline과 Reader·Transformer·Loader·ManifestStore 의존 그래프를 조립한다."""
    # 1. 지연 임포트 및 상류 셀렉터 기반 작업 명세·시장 그룹 전개
    from src.loader.loader_service import LoaderService
    from src.pipeline.silver_pipeline import SilverPipeline
    from src.reader.reader_service import ReaderService
    from src.transformer.transformer_service import TransformerService

    data_root = config.global_config.paths.data_root
    job_specs = (
        resolved_jobs
        if resolved_jobs is not None
        else resolve_workflow_jobs(
            pipeline_cfg,
            workflow_id,
            project_root=project_root,
            data_root=data_root,
        )
    )
    job_schema_map = {job_id: spec.schema_id for job_id, spec in job_specs.items()}
    market = _resolve_silver_market(pipeline_cfg, workflow_id)

    # 2. 스토리지·변환·매니페스트 서비스 조립 및 파티션 정책 주입
    reader_service = ReaderService(
        storage_config=config.global_config.storage,
        s3_settings=s3_settings,
    )
    transformer_service = TransformerService(
        schemas=pipeline_cfg.schemas,
        job_schema_map=job_schema_map,
    )
    loader_service = LoaderService(
        storage_config=config.global_config.storage,
        target_dataset=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    manifest_store = _create_manifest_store(
        config=config,
        dataset_key=workflow.source_dataset,
        s3_settings=s3_settings,
    )
    silver_manifest_store = _create_manifest_store(
        config=config,
        dataset_key=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    partition_cols = config.global_config.storage.datasets[workflow.target_dataset].partition_cols
    return SilverPipeline(
        task_name=workflow_id,
        workflow_config=workflow,
        reader_service=reader_service,
        transformer_service=transformer_service,
        loader_service=loader_service,
        job_specs=job_specs,
        market=market,
        manifest_store=manifest_store,
        silver_manifest_store=silver_manifest_store,
        partition_cols=partition_cols,
    )


def _create_gold_pipeline(
    workflow_id: str,
    workflow: GoldWorkflowConfig,
    config: ConfigManager,
    pipeline_cfg: PipelineConfig,
    s3_settings: S3Settings,
) -> AbstractPipeline:
    """GoldPipeline과 Reader·Loader·통합 상류 시장·선언적 지표 의존 그래프를 조립한다."""
    # 1. 지연 임포트 및 상류 Silver 워크플로우별 스케줄 그룹 목록 추출
    from src.loader.loader_service import LoaderService
    from src.pipeline.gold_pipeline import GoldPipeline
    from src.reader.reader_service import ReaderService

    upstream_markets = tuple(
        dict.fromkeys(
            _resolve_silver_market(pipeline_cfg, upstream_silver_id)
            for upstream_silver_id in workflow.resolved_upstreams()
        )
    )
    reader_service = ReaderService(
        storage_config=config.global_config.storage,
        s3_settings=s3_settings,
    )
    loader_service = LoaderService(
        storage_config=config.global_config.storage,
        target_dataset=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    silver_manifest_store = _create_manifest_store(
        config=config,
        dataset_key=workflow.source_dataset,
        s3_settings=s3_settings,
    )
    gold_manifest_store = _create_manifest_store(
        config=config,
        dataset_key=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    partition_cols = config.global_config.storage.datasets[workflow.target_dataset].partition_cols
    return GoldPipeline(
        task_name=workflow_id,
        workflow_config=workflow,
        reader_service=reader_service,
        loader_service=loader_service,
        upstream_markets=upstream_markets,
        indicators=pipeline_cfg.indicators,
        silver_manifest_store=silver_manifest_store,
        gold_manifest_store=gold_manifest_store,
        partition_cols=partition_cols,
    )


def _create_gold_data_mart_pipeline(
    workflow_id: str,
    workflow: GoldDataMartWorkflowConfig,
    config: ConfigManager,
    pipeline_cfg: PipelineConfig,
    s3_settings: S3Settings,
    project_root: Path | None,
) -> AbstractPipeline:
    """GoldDataMartPipeline과 Reader·Loader·카탈로그·스키마 메타·전처리·매니페스트 의존 그래프를 조립한다."""
    # 1. 지연 임포트 및 소스별 원천 표준 컬럼 맵·정적 카탈로그 엔트리 수집
    from src.loader.loader_service import LoaderService
    from src.pipeline.controls.catalog import collect_static_catalog_entries
    from src.pipeline.gold_data_mart_pipeline import GoldDataMartPipeline
    from src.reader.reader_service import ReaderService

    source_raw_cols = {
        source_id: frozenset(col.name for col in pipeline_cfg.schemas[src.schema_id].columns.values())
        for source_id, src in pipeline_cfg.sources.items()
    }
    catalog_entries = collect_static_catalog_entries(
        pipeline_cfg,
        project_root=project_root,
        data_root=config.global_config.paths.data_root,
    )

    # 2. 선택적 전처리·스토리지·Gold 매니페스트 서비스 조립 및 파티션 정책 주입
    preprocessor_service = None
    if workflow.preprocess_enabled:
        from src.preprocessor.preprocessor_service import PreprocessorService

        preprocessor_service = PreprocessorService(pipeline_cfg.preprocessing)
    reader_service = ReaderService(
        storage_config=config.global_config.storage,
        s3_settings=s3_settings,
    )
    loader_service = LoaderService(
        storage_config=config.global_config.storage,
        target_dataset=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    gold_manifest_store = _create_manifest_store(
        config=config,
        dataset_key=workflow.target_dataset,
        s3_settings=s3_settings,
    )
    partition_cols = config.global_config.storage.datasets[workflow.target_dataset].partition_cols
    return GoldDataMartPipeline(
        task_name=workflow_id,
        workflow_config=workflow,
        reader_service=reader_service,
        loader_service=loader_service,
        catalog_entries=catalog_entries,
        source_raw_cols=source_raw_cols,
        indicators=pipeline_cfg.indicators,
        preprocessor_service=preprocessor_service,
        gold_manifest_store=gold_manifest_store,
        partition_cols=partition_cols,
    )


def _create_manifest_store(
    *,
    config: ConfigManager,
    dataset_key: str,
    s3_settings: S3Settings,
) -> S3ManifestStore:
    """지정된 논리 데이터셋(Bronze·Silver·Gold)의 S3 백엔드 정책으로 S3ManifestStore를 생성한다."""
    # 1. 논리 데이터셋·S3 백엔드 해석 후 S3ManifestStore 조립
    from src.pipeline.controls.manifest import S3ManifestStore

    dataset_cfg, backend_cfg = config.global_config.storage.resolve_s3_dataset(dataset_key)
    return S3ManifestStore(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        prefix=dataset_cfg.prefix,
        s3_settings=s3_settings,
        io_policy=backend_cfg.io_policy,
    )


def _resolve_silver_market(pipeline_cfg: PipelineConfig, silver_workflow_id: str) -> str:
    """Silver 워크플로우의 상류 Bronze 셀렉터에서 소속 시장 스케줄 그룹을 추출한다."""
    # 1. Silver 상류 Bronze의 schedule_group 조회
    selector = _extract_workflow_selector(pipeline_cfg, silver_workflow_id)
    if selector is None:
        raise ConfigurationError(
            f"Silver 워크플로우 '{silver_workflow_id}'의 상류 Bronze 셀렉터를 찾을 수 없습니다.",
            key_name=silver_workflow_id,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    return selector.schedule_group


def _extract_workflow_selector(
    pipeline_config: PipelineConfig,
    workflow_id: str,
) -> WorkflowSelectorConfig | None:
    """워크플로우 유형에 따라 Bronze 셀렉터 또는 상류 Bronze의 셀렉터를 반환한다."""
    # 1. 워크플로우 조회 및 레이어별 셀렉터 결정 (Pydantic이 Silver upstream=Bronze 보장)
    workflow = pipeline_config.workflows.get(workflow_id)
    if workflow is None:
        raise ConfigurationError(
            f"파이프라인 워크플로우 '{workflow_id}'를 찾을 수 없습니다.",
            key_name=workflow_id,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    if isinstance(workflow, BronzeWorkflowConfig):
        return workflow.selector
    if isinstance(workflow, SilverWorkflowConfig):
        upstream_wf = pipeline_config.workflows[workflow.upstream]
        if isinstance(upstream_wf, BronzeWorkflowConfig):
            return upstream_wf.selector
    return None


def _resolve_catalog_path(
    raw_path: str,
    project_root: Path,
    data_root: Path | None,
) -> Path:
    """카탈로그·거래소·마스터 CSV 경로를 절대 경로 또는 data_root·project_root 기준으로 해석한다."""
    # 1. 절대 경로는 그대로 정규화해 반환
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()

    # 2. data_root 지정 및 'data/' 접두사 경로는 data_root 하위 경로로 치환
    if data_root is not None and raw_path.startswith("data/"):
        resolved_data_root = data_root if data_root.is_absolute() else project_root / data_root
        return (resolved_data_root / raw_path.removeprefix("data/")).resolve()

    # 3. 일반 상대 경로는 프로젝트 루트 기준으로 해석
    return (project_root / candidate).resolve()


def _expand_source_jobs(
    source_id: str,
    source: SourceEndpointConfig,
    selector: WorkflowSelectorConfig,
    project_root: Path,
    data_root: Path | None,
    csv_cache: dict[Path, tuple[list[str], list[dict[str, str]]]],
) -> dict[str, ResolvedJobSpec]:
    """단일 소스 엔드포인트에 매칭되는 카탈로그 행을 검증·조인해 ResolvedJobSpec 맵으로 전개한다."""
    # 1. 카탈로그 CSV 및 선택적 거래소 참조 CSV 캐시 로드 (선행 '0' 문자열 보존)
    catalog = source.catalog
    csv_path = _resolve_catalog_path(catalog.file, project_root, data_root)
    if csv_path not in csv_cache:
        csv_cache[csv_path] = _read_csv_rows(csv_path)
    fieldnames, rows = csv_cache[csv_path]

    exchange_headers, exchange_lookup = _load_exchange_lookup(
        catalog=catalog,
        project_root=project_root,
        data_root=data_root,
        csv_cache=csv_cache,
    )

    # 2. 행 순회 전 카탈로그 필수 헤더 검증 및 선택적 마스터 PK 집합 1회 로드 (Fail-Fast)
    id_source_col = _resolve_job_id_source_column(catalog, fieldnames)
    _validate_catalog_headers(
        fieldnames=fieldnames,
        exchange_headers=exchange_headers,
        source=source,
        selector=selector,
        csv_path=csv_path,
        id_source_col=id_source_col,
    )
    master_keys, master_frequencies = _load_master_keys(
        catalog=catalog,
        project_root=project_root,
        data_root=data_root,
        csv_cache=csv_cache,
    )

    # 3. 원본 CSV 1차 필터 → 엄격 거래소 조인 → 조인 컬럼 2차 필터 → 마스터 FK 검증 → 조립
    base_headers = set(fieldnames)
    has_joined_filter = _has_joined_filter_columns(source, selector, base_headers)
    jobs: dict[str, ResolvedJobSpec] = {}
    for row_index, row in enumerate(rows, start=1):
        if not _matches_catalog_row(row, source, selector, available_columns=base_headers):
            continue

        if catalog.exchange_column is not None:
            exchange_key = row[catalog.exchange_column]
            if not exchange_key or exchange_key not in exchange_lookup:
                raise ConfigurationError(
                    f"카탈로그 '{catalog.file}' {row_index}행의 거래소 코드 '{exchange_key}'가 "
                    f"거래소 참조 CSV('{catalog.exchanges_file}')에 존재하지 않습니다.",
                    key_name=catalog.exchange_column,
                    file_path=csv_path,
                    error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                )
            enriched_row = {**exchange_lookup[exchange_key], **row}
        else:
            enriched_row = row

        if has_joined_filter and not _matches_catalog_row(enriched_row, source, selector):
            continue

        canonical_key = ""
        if master_keys is not None and catalog.canonical_key_column is not None:
            canonical_key = row[catalog.canonical_key_column]
            if not canonical_key or canonical_key not in master_keys:
                raise ConfigurationError(
                    f"카탈로그 '{catalog.file}' {row_index}행의 '{catalog.canonical_key_column}' 값"
                    f"('{canonical_key}')이 마스터 CSV('{catalog.master_file}')의 "
                    f"'{catalog.master_key_column}' PK 집합에 존재하지 않습니다.",
                    key_name=catalog.canonical_key_column,
                    file_path=csv_path,
                    error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                )

        if (
            master_frequencies is not None
            and catalog.master_frequency_column is not None
            and catalog.master_file is not None
        ):
            master_freq = master_frequencies.get(canonical_key, "").strip().upper()
            if not master_freq:
                raise ConfigurationError(
                    f"마스터 CSV('{catalog.master_file}')의 '{catalog.master_key_column}'="
                    f"'{canonical_key}' 행에 '{catalog.master_frequency_column}' 값이 비어 있습니다.",
                    key_name=catalog.master_frequency_column,
                    file_path=_resolve_catalog_path(catalog.master_file, project_root, data_root),
                    error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                )
            if master_freq != source.frequency:
                raise ConfigurationError(
                    f"카탈로그 '{catalog.file}' {row_index}행('{canonical_key}')의 마스터 주기"
                    f"('{master_freq}')가 소스 '{source_id}'의 frequency('{source.frequency}')와 "
                    "일치하지 않습니다.",
                    key_name=catalog.master_frequency_column,
                    file_path=csv_path,
                    error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                )

        job_spec = _build_resolved_job_spec(
            source_id=source_id,
            source=source,
            enriched_row=enriched_row,
            id_source_col=id_source_col,
            row_index=row_index,
            csv_path=csv_path,
        )
        if job_spec.job_id in jobs:
            raise ConfigurationError(
                f"소스 '{source_id}' 카탈로그('{catalog.file}') 내 중복된 job_id('{job_spec.job_id}')가 발견되었습니다.",
                key_name=job_spec.job_id,
                file_path=csv_path,
                error_code=ConfigErrorCode.KEY_CONFLICT,
            )
        jobs[job_spec.job_id] = job_spec
    return jobs


def _load_exchange_lookup(
    catalog: SourceCatalogConfig,
    project_root: Path,
    data_root: Path | None,
    csv_cache: dict[Path, tuple[list[str], list[dict[str, str]]]],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """거래소 참조 CSV가 설정된 경우 캐시에서 로드해 (헤더 목록, 거래소 코드 매핑)을 반환한다."""
    # 1. 거래소 조인 미설정 소스는 빈 결과 반환
    if catalog.exchanges_file is None or catalog.exchange_column is None:
        return [], {}

    # 2. 경로 해석·캐시 로드 후 조인 키 헤더 검증 및 룩업 딕셔너리 생성
    exchange_path = _resolve_catalog_path(catalog.exchanges_file, project_root, data_root)
    if exchange_path not in csv_cache:
        csv_cache[exchange_path] = _read_csv_rows(exchange_path)
    exchange_headers, exchange_rows = csv_cache[exchange_path]
    if catalog.exchange_column not in exchange_headers:
        raise ConfigurationError(
            f"거래소 참조 CSV('{catalog.exchanges_file}')에 조인 키 컬럼 "
            f"'{catalog.exchange_column}'이 존재하지 않습니다.",
            key_name=catalog.exchange_column,
            file_path=exchange_path,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    exchange_lookup = {
        ex_row[catalog.exchange_column]: ex_row
        for ex_row in exchange_rows
        if ex_row.get(catalog.exchange_column)
    }
    return exchange_headers, exchange_lookup


def _load_master_keys(
    catalog: SourceCatalogConfig,
    project_root: Path,
    data_root: Path | None,
    csv_cache: dict[Path, tuple[list[str], list[dict[str, str]]]],
) -> tuple[set[str] | None, dict[str, str] | None]:
    """순수 도메인 마스터 CSV를 1회 스캔해 유효 PK 집합과 선택적 주기(frequency) 맵을 반환한다."""
    # 1. 마스터 FK 바인딩 미설정 소스는 (None, None) 반환
    if catalog.master_file is None or catalog.master_key_column is None:
        return None, None

    # 2. 경로 해석·캐시 로드 후 PK 및 선택적 주기 헤더 존재 검증
    master_path = _resolve_catalog_path(catalog.master_file, project_root, data_root)
    if master_path not in csv_cache:
        csv_cache[master_path] = _read_csv_rows(master_path)
    master_headers, master_rows = csv_cache[master_path]
    pk_col = catalog.master_key_column
    if pk_col not in master_headers:
        raise ConfigurationError(
            f"마스터 CSV('{catalog.master_file}')에 PK 컬럼 '{pk_col}'이 존재하지 않습니다.",
            key_name=pk_col,
            file_path=master_path,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    freq_col = catalog.master_frequency_column
    if freq_col is not None and freq_col not in master_headers:
        raise ConfigurationError(
            f"마스터 CSV('{catalog.master_file}')에 주기 컬럼 '{freq_col}'이 존재하지 않습니다.",
            key_name=freq_col,
            file_path=master_path,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )

    # 3. 마스터 행 단일 순회로 비공백 PK 집합과 선택적 PK -> frequency 맵 구성
    master_keys: set[str] = set()
    master_frequencies: dict[str, str] | None = {} if freq_col is not None else None
    for master_row in master_rows:
        pk_value = master_row.get(pk_col)
        if not pk_value:
            continue
        master_keys.add(pk_value)
        if master_frequencies is not None and freq_col is not None:
            master_frequencies[pk_value] = master_row.get(freq_col, "")
    return master_keys, master_frequencies


def _parse_release_lag_days(
    raw_value: object,
    default_days: int,
    col_name: str,
    catalog_file: str,
    row_index: int,
    csv_path: Path,
) -> int:
    """카탈로그 행의 release_lag_days 값을 0 이상 정수로 파싱하거나 빈 문자열 시 기본값으로 폴백한다."""
    # 1. 빈 문자열은 엔드포인트 기본값 폴백, bool 제외 0 이상 정수 및 ASCII 숫자 문자열만 허용
    if isinstance(raw_value, int) and not isinstance(raw_value, bool) and raw_value >= 0:
        return raw_value
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return default_days
        if text.isascii() and text.isdigit():
            return int(text)

    # 2. bool·음수·소수·비숫자 입력은 즉시 SCHEMA_VALIDATION 오류로 차단
    raise ConfigurationError(
        f"카탈로그 '{catalog_file}' {row_index}행의 '{col_name}' 값은 "
        f"0 이상의 정수여야 합니다: {raw_value!r}",
        key_name=col_name,
        file_path=csv_path,
        error_code=ConfigErrorCode.SCHEMA_VALIDATION,
    )


def _build_resolved_job_spec(
    source_id: str,
    source: SourceEndpointConfig,
    enriched_row: dict[str, str],
    id_source_col: str,
    row_index: int,
    csv_path: Path,
) -> ResolvedJobSpec:
    """검증·필터링된 카탈로그 행과 엔드포인트 정책을 결합해 불변 ResolvedJobSpec을 생성한다."""
    # 1. job_id 원천 식별자 비공백 검증 및 결정론적 job_id 생성
    catalog = source.catalog
    raw_key = enriched_row.get(id_source_col, "")
    if not raw_key:
        raise ConfigurationError(
            f"카탈로그 '{catalog.file}' {row_index}행에 필수 식별자 컬럼 '{id_source_col}' 값이 비어 있습니다.",
            key_name=id_source_col,
            file_path=csv_path,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    job_id = raw_key if catalog.job_id_column is not None else f"{source_id}_{raw_key.lower()}"

    # 2. 고정 파라미터에 카탈로그 매핑 컬럼 결합 (빈 셀은 즉시 차단)
    merged_params = dict(source.params)
    for api_param, csv_col in catalog.param_columns.items():
        param_value = enriched_row.get(csv_col, "")
        if not param_value:
            raise ConfigurationError(
                f"카탈로그 '{catalog.file}' {row_index}행의 파라미터 매핑 컬럼 '{csv_col}'"
                f"(API 파라미터 '{api_param}') 값이 비어 있습니다.",
                key_name=csv_col,
                file_path=csv_path,
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )
        merged_params[api_param] = param_value

    # 3. 엔드포인트 규격·카탈로그 메타데이터·병합 파라미터로 불변 ResolvedJobSpec 반환
    canonical_key = (
        enriched_row.get(catalog.canonical_key_column, "")
        if catalog.canonical_key_column is not None
        else raw_key
    )
    schedule_group = (
        enriched_row.get(catalog.schedule_group_column, "")
        if catalog.schedule_group_column is not None
        else (source.schedule_group or "")
    )
    release_lag_days = (
        _parse_release_lag_days(
            raw_value=enriched_row.get(catalog.release_lag_days_column, ""),
            default_days=source.release_lag_days,
            col_name=catalog.release_lag_days_column,
            catalog_file=catalog.file,
            row_index=row_index,
            csv_path=csv_path,
        )
        if catalog.release_lag_days_column is not None
        else source.release_lag_days
    )
    return ResolvedJobSpec(
        job_id=job_id,
        source_id=source_id,
        provider=source.provider,
        schema_id=source.schema_id,
        path=source.path,
        tr_id=source.tr_id,
        domain=source.domain,
        chunk_size=source.chunk_size,
        base_date=source.base_date,
        frequency=source.frequency,
        params=merged_params,
        canonical_key=canonical_key,
        asset_class=source.asset_class,
        schedule_group=schedule_group,
        lookback_fetch_days=source.lookback_fetch_days,
        instrument_type=source.instrument_type,
        release_lag_days=release_lag_days,
        chunk_overlap_days=source.chunk_overlap_days,
    )


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """CSV 파일을 모든 셀 문자열로 읽어 (헤더 목록, 공백 정리된 행 딕셔너리 리스트)를 반환한다."""
    # 1. 파일 존재 검증 및 UTF-8 파싱 (초과·누락 컬럼 행 차단)
    if not csv_path.is_file():
        raise ConfigurationError(
            f"카탈로그 CSV 파일을 찾을 수 없습니다: {csv_path}",
            file_path=csv_path,
            error_code=ConfigErrorCode.FILE_NOT_FOUND,
        )
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                return [], []
            fieldnames = list(reader.fieldnames)
            rows: list[dict[str, str]] = []
            for row_index, row in enumerate(reader, start=1):
                if None in row:
                    raise ConfigurationError(
                        f"카탈로그 CSV('{csv_path}') {row_index}행에 헤더 컬럼 수를 초과하는 필드가 존재합니다.",
                        file_path=csv_path,
                        error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                    )
                if any(val is None for val in row.values()):
                    raise ConfigurationError(
                        f"카탈로그 CSV('{csv_path}') {row_index}행의 컬럼 수가 헤더 수보다 부족합니다.",
                        file_path=csv_path,
                        error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                    )
                rows.append({key: val.strip() for key, val in row.items()})
            return fieldnames, rows
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ConfigurationError(
            f"카탈로그 CSV 파일 읽기 실패 ({csv_path}): {exc}",
            file_path=csv_path,
            error_code=ConfigErrorCode.YAML_LOAD_ERROR,
            original_exception=exc,
        ) from exc


def _resolve_job_id_source_column(
    catalog: SourceCatalogConfig,
    fieldnames: list[str],
) -> str:
    """카탈로그의 job_id 생성에 사용할 기준 컬럼명을 결정한다."""
    # 1. 명시적 job_id_column 우선, 미지정 시 ticker 또는 첫 번째 param_columns 컬럼 사용
    if catalog.job_id_column is not None:
        return catalog.job_id_column
    if "ticker" in fieldnames:
        return "ticker"
    return next(iter(catalog.param_columns.values()))


def _validate_catalog_headers(
    fieldnames: list[str],
    exchange_headers: list[str],
    source: SourceEndpointConfig,
    selector: WorkflowSelectorConfig,
    csv_path: Path,
    id_source_col: str,
) -> None:
    """카탈로그 및 조인 거래소 CSV 헤더에 필수 컬럼이 모두 존재하는지 1회 검증한다."""
    # 1. 원본 카탈로그 필수 헤더(거래소 조인 키, 마스터 FK 키) 존재 확인
    base_headers = set(fieldnames)
    joined_headers = base_headers | set(exchange_headers)
    catalog = source.catalog
    if catalog.exchange_column is not None and catalog.exchange_column not in base_headers:
        raise ConfigurationError(
            f"카탈로그 CSV('{catalog.file}')에 거래소 조인 컬럼 '{catalog.exchange_column}'이 존재하지 않습니다.",
            key_name=catalog.exchange_column,
            file_path=csv_path,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    if (
        catalog.master_file is not None
        and catalog.canonical_key_column is not None
        and catalog.canonical_key_column not in base_headers
    ):
        raise ConfigurationError(
            f"카탈로그 CSV('{catalog.file}')에 마스터 참조 컬럼 '{catalog.canonical_key_column}'이 존재하지 않습니다.",
            key_name=catalog.canonical_key_column,
            file_path=csv_path,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )

    # 2. 조인 포함 유효 헤더 집합에서 filter·enabled·schedule_group·job_id·param_columns 확인
    required_columns: list[tuple[str, str]] = [
        (col_name, "filter") for col_name in catalog.filter
    ]
    if selector.enabled_only and catalog.enabled_column is not None:
        required_columns.append((catalog.enabled_column, "enabled"))
    if catalog.schedule_group_column is not None:
        required_columns.append((catalog.schedule_group_column, "schedule_group"))
    if catalog.release_lag_days_column is not None:
        required_columns.append((catalog.release_lag_days_column, "release_lag_days"))
    required_columns.append((id_source_col, "job_id"))
    for csv_col in catalog.param_columns.values():
        required_columns.append((csv_col, "매핑"))

    for col_name, role in required_columns:
        if col_name not in joined_headers:
            raise ConfigurationError(
                f"카탈로그 CSV('{catalog.file}')에 {role} 컬럼 '{col_name}'이 존재하지 않습니다.",
                key_name=col_name,
                file_path=csv_path,
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )


def _has_joined_filter_columns(
    source: SourceEndpointConfig,
    selector: WorkflowSelectorConfig,
    base_headers: set[str],
) -> bool:
    """필터·활성화·스케줄 그룹 조건 중 거래소 조인 후에만 존재하는 컬럼이 있는지 판별한다."""
    # 1. filter·enabled_column·schedule_group_column의 원본 CSV 외 컬럼 참조 여부 확인
    catalog = source.catalog
    if any(col_name not in base_headers for col_name in catalog.filter):
        return True
    if (
        selector.enabled_only
        and catalog.enabled_column is not None
        and catalog.enabled_column not in base_headers
    ):
        return True
    return (
        catalog.schedule_group_column is not None
        and catalog.schedule_group_column not in base_headers
    )


def _matches_catalog_row(
    row: dict[str, str],
    source: SourceEndpointConfig,
    selector: WorkflowSelectorConfig,
    available_columns: set[str] | None = None,
) -> bool:
    """카탈로그 행이 filter·활성화 플래그·schedule_group 조건을 모두 만족하는지 검사한다."""
    # 1. 정적 filter 조건 확인 (available_columns 지정 시 현재 보유 컬럼만 평가)
    catalog = source.catalog
    for col_name, expected in catalog.filter.items():
        if available_columns is not None and col_name not in available_columns:
            continue
        actual = row[col_name]
        if (actual != expected) if isinstance(expected, str) else (actual not in expected):
            return False

    # 2. enabled_only 활성화 플래그 및 schedule_group 일치 여부 판정
    if (
        selector.enabled_only
        and catalog.enabled_column is not None
        and (available_columns is None or catalog.enabled_column in available_columns)
        and row[catalog.enabled_column].lower() not in {"true", "1", "yes", "y"}
    ):
        return False

    if catalog.schedule_group_column is not None:
        if available_columns is not None and catalog.schedule_group_column not in available_columns:
            return True
        row_group = row[catalog.schedule_group_column]
    else:
        row_group = source.schedule_group or ""
    return row_group == selector.schedule_group
