"""전역 스토리지 카탈로그(StorageConfig)와 S3 자격증명을 기반으로 데이터 적재를 중재하는 서비스 계층."""

import threading
from collections.abc import Callable, Sequence
from typing import Any

from src.common.dates import parse_compact_date
from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import ExtractedDTO, TransformedDTO
from src.common.log import LogManager
from src.common.s3 import (
    S3CredentialsProtocol,
    build_hive_partition_prefix,
    normalize_s3_prefix,
)
from src.config.schemas.global_config import (
    DatasetStorageConfig,
    S3BackendConfig,
    StorageConfig,
)
from src.exceptions import ConfigErrorCode, ConfigurationError, LoaderError
from src.loader.providers.abstract_loader import AbstractLoader

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_LoaderBuilder = Callable[  # 논리 데이터셋·S3 백엔드 설정으로 구체 로더를 조립하는 빌더 시그니처
    [DatasetStorageConfig, S3BackendConfig, S3CredentialsProtocol],
    AbstractLoader,
]


# ==============================================================================
# Public API Classes
# ==============================================================================
class LoaderService:
    """논리 데이터셋 카탈로그를 해석해 구체 로더를 지연 생성·캐싱하고 적재를 실행하는 서비스.

    Attributes:
        _storage_config (StorageConfig): 전역 스토리지 설정.
        _dataset_key (str): 적재 대상 논리 데이터셋 키 (예: "bronze", "silver", "gold").
        _s3_settings (S3CredentialsProtocol): S3/MinIO 접속 자격증명·엔드포인트 설정.
        _logger (logging.Logger): 서비스 로거.
        _loader (AbstractLoader | None): 지연 초기화 후 캐싱된 단일 로더 인스턴스.
    """

    def __init__(
        self,
        storage_config: StorageConfig,
        target_dataset: str,
        s3_settings: S3CredentialsProtocol,
    ) -> None:
        """LoaderService 인스턴스를 초기화하고 대상 데이터셋·백엔드 정합성을 사전 검증한다.

        Args:
            storage_config (StorageConfig): 전역 스토리지 설정.
            target_dataset (str): 적재 대상 논리 데이터셋 키 (global.storage.datasets 참조).
            s3_settings (S3CredentialsProtocol): 주입된 S3 자격증명·엔드포인트 설정.

        Raises:
            ConfigurationError: target_dataset이 비어 있거나 대상 데이터셋/S3 백엔드가 미등록되었거나
                지원하지 않는 (format, compression) 조합인 경우.
        """
        # 1. 대상 데이터셋 키 정규화 및 공백 차단
        dataset_key = target_dataset.strip().lower() if isinstance(target_dataset, str) else ""
        if not dataset_key:
            raise ConfigurationError(
                f"LoaderService 초기화 실패: 유효하지 않은 target_dataset입니다 ({target_dataset!r}).",
                key_name="global.storage.datasets",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )

        # 2. 논리 데이터셋·S3 물리 백엔드 해석 및 로더 빌더 1회 확정 (Fail-Fast)
        self._storage_config = storage_config
        self._dataset_key = dataset_key
        dataset_cfg, backend_cfg = self._storage_config.resolve_s3_dataset(self._dataset_key)
        self._loader_builder = _resolve_loader_builder(dataset_cfg)
        self._dataset_cfg = dataset_cfg
        self._backend_cfg = backend_cfg
        self._s3_settings = s3_settings
        self._logger = LogManager.get_logger(self.__class__.__name__)
        self._lock = threading.Lock()
        self._loader: AbstractLoader | None = None

        self._success_count: int = 0
        self._fail_count: int = 0
        self._failed_jobs: list[str] = []
        self._loaded_paths: dict[str, None] = {}

    @log_decorator()
    def execute_load(self, dto: ExtractedDTO | TransformedDTO) -> bool:
        """전달받은 DTO를 캐싱된 구체 로더를 통해 타겟 스토리지에 적재한다.

        Args:
            dto (ExtractedDTO | TransformedDTO): 적재할 데이터 및 메타데이터 전송 객체.

        Returns:
            bool: 물리적 적재 성공 여부.

        Raises:
            ConfigurationError: 로더 지연 초기화 중 설정·자격증명 오류가 발생한 경우.
            LoaderError: DTO 타입이 유효하지 않거나 적재 중 오류가 발생한 경우.
        """
        # 1. DTO 타입 계약 검증 (Fail-Fast)
        if not isinstance(dto, (ExtractedDTO, TransformedDTO)):
            raise LoaderError(
                message=f"잘못된 DTO 타입 전달. ExtractedDTO 또는 TransformedDTO가 필요합니다. (Type: {type(dto)})",
                details={"provided_type": str(type(dto))},
                should_retry=False,
            )

        job_id = (
            str(
                dto.meta.get("source_id")
                or dto.meta.get("job_id")
                or dto.meta.get("table_path")
                or dto.meta.get("task_name")
                or "Unknown"
            )
            if isinstance(dto.meta, dict)
            else "Unknown"
        )

        # 2. 스레드 안전 로더 획득 후 물리 적재는 락 밖에서 실행하고, 성공·실패 통계는 락 내부에서 일관 기록
        try:
            loader = self._get_or_create_loader()
            is_loaded = loader.load(dto)
        except Exception:
            with self._lock:
                self._fail_count += 1
                self._failed_jobs.append(job_id)
            raise

        if is_loaded:
            try:
                target_uri = self._resolve_loaded_uri(loader, dto)
            except (LoaderError, TypeError, ValueError, AttributeError) as exc:
                self._logger.warning(
                    f"[{self._dataset_key.upper()}] 적재 완료 후 요약 URI 해석 실패 ({job_id}): {exc}"
                )
                fallback_prefix = normalize_s3_prefix(self._dataset_cfg.prefix, allow_empty=True)
                target_uri = (
                    f"s3://{self._dataset_cfg.bucket_name}/{fallback_prefix}"
                    if fallback_prefix
                    else f"s3://{self._dataset_cfg.bucket_name}"
                )
            with self._lock:
                self._success_count += 1
                self._loaded_paths[target_uri] = None
        else:
            with self._lock:
                self._fail_count += 1
                self._failed_jobs.append(job_id)
        return is_loaded

    def resolve_target_key(self, dto: ExtractedDTO | TransformedDTO) -> str:
        """DTO가 물리적으로 적재되는 S3 오브젝트 키(버킷명 제외)를 반환한다.

        Args:
            dto (ExtractedDTO | TransformedDTO): 적재 대상 데이터 전송 객체.

        Returns:
            str: ``s3://{bucket}/`` 접두사가 제거된 오브젝트 키 또는 프리픽스.
        """
        # 1. 구체 로더 획득 후 URI에서 버킷 접두사를 제거해 키만 반환
        loader = self._get_or_create_loader()
        uri = self._resolve_loaded_uri(loader, dto)
        bucket_prefix = f"s3://{self._dataset_cfg.bucket_name}/"
        return uri.removeprefix(bucket_prefix)

    def log_batch_summary(self) -> None:
        """적재 배치 종료 후 성공·실패 건수 및 물리 적재 경로 요약을 출력하고 카운터를 초기화한다."""
        # 1. 락 내부에서 누적 요약 스냅샷 추출 및 상태 초기화
        with self._lock:
            success_count = self._success_count
            fail_count = self._fail_count
            loaded_paths = list(self._loaded_paths.keys())
            failed_jobs = list(self._failed_jobs)
            self._success_count = 0
            self._fail_count = 0
            self._failed_jobs.clear()
            self._loaded_paths.clear()

        # 2. 스냅샷 기준 성공·실패 요약 및 적재 경로 로그 출력
        total_count = success_count + fail_count
        self._logger.info(
            f"[Loader 요약 리포트] 총 {total_count}건 중 성공 {success_count}건, 실패 {fail_count}건"
        )
        if loaded_paths:
            self._logger.info("[물리적 S3 데이터 적재 완료 타겟 경로 목록]")
            for path in loaded_paths:
                self._logger.info(f"  - Target URI: {path}")
        if failed_jobs:
            self._logger.warning(f"[S3_LOAD] 적재 실패한 Job ID: {failed_jobs}")

    def _get_or_create_loader(self) -> AbstractLoader:
        """사전 확정된 빌더로 구체 로더를 스레드 안전하게 지연 초기화·캐싱한다."""
        # 1. 캐싱 완료 시 락 없이 즉시 반환 (Fast Path)
        if self._loader is not None:
            return self._loader

        # 2. 스레드 락 내부 재확인 후 1회 지연 초기화
        with self._lock:
            if self._loader is not None:
                return self._loader

            try:
                self._loader = self._loader_builder(
                    self._dataset_cfg,
                    self._backend_cfg,
                    self._s3_settings,
                )
                return self._loader
            except ConfigurationError:
                raise
            except Exception as exc:
                raise LoaderError(
                    message=f"[{self._dataset_key.upper()}] 로더 지연 초기화 중 오류 발생",
                    details={"target_dataset": self._dataset_key, "error": str(exc)},
                    original_exception=exc,
                    should_retry=False,
                ) from exc

    def _resolve_loaded_uri(
        self,
        loader: AbstractLoader,
        dto: ExtractedDTO | TransformedDTO,
    ) -> str:
        """구체 로더의 URI 해석 훅을 우선 사용하고, 미구현 로더는 데이터셋 메타 기반으로 요약 URI를 조립한다."""
        # 1. 구체 로더(예: S3ZstdLoader)가 실제 적재 URI 훅을 제공하면 그대로 사용
        resolve_uri_fn = getattr(loader, "resolve_target_uri", None)
        if callable(resolve_uri_fn):
            return str(resolve_uri_fn(dto))

        # 2. Bronze(ExtractedDTO) + 훅 미구현 스텁 로더인 경우 공용 Hive 파티션 프리픽스 조립
        if isinstance(dto, ExtractedDTO):
            return _resolve_extracted_target_uri(
                self._dataset_cfg.bucket_name,
                self._dataset_cfg.prefix,
                self._dataset_cfg.partition_cols,
                dto.meta,
            )

        # 3. Silver/Gold(TransformedDTO)는 Parquet 로더와 동일한 우선순위로 요약 URI 조립
        return _resolve_target_uri(
            self._dataset_cfg.bucket_name,
            self._dataset_cfg.prefix,
            dto.meta,
        )


# ==============================================================================
# Internal Helper Functions & Provider Builder Registry
# ==============================================================================
def _build_s3_zstd_loader(
    dataset_cfg: DatasetStorageConfig,
    backend_cfg: S3BackendConfig,
    s3_settings: S3CredentialsProtocol,
) -> AbstractLoader:
    """JSON+Zstd 데이터셋 정책으로 S3ZstdLoader 인스턴스를 조립한다."""
    # 1. 구체 로더 지연 임포트 후 파티션·I/O·멀티파트 튜닝 스칼라 인자 주입
    from src.loader.providers.s3_zstd_loader import S3ZstdLoader

    return S3ZstdLoader(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        prefix=dataset_cfg.prefix,
        s3_settings=s3_settings,
        multipart_threshold_mb=backend_cfg.tuning.multipart_threshold_mb,
        max_concurrency=backend_cfg.tuning.max_concurrency,
        io_policy=backend_cfg.io_policy,
        partition_cols=dataset_cfg.partition_cols,
    )


def _build_s3_parquet_loader(
    dataset_cfg: DatasetStorageConfig,
    backend_cfg: S3BackendConfig,
    s3_settings: S3CredentialsProtocol,
) -> AbstractLoader:
    """Parquet 데이터셋 정책으로 S3ParquetLoader 인스턴스를 조립한다."""
    # 1. 구체 로더 지연 임포트 후 파티션·압축·I/O 정책 주입
    from src.loader.providers.s3_parquet_loader import S3ParquetLoader

    return S3ParquetLoader(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        prefix=dataset_cfg.prefix,
        s3_settings=s3_settings,
        partition_cols=dataset_cfg.partition_cols,
        compression=dataset_cfg.compression,
        io_policy=backend_cfg.io_policy,
    )


_LOADER_BUILDERS: dict[tuple[str, str | None], _LoaderBuilder] = {  # (format, compression | None) → 로더 빌더 매핑
    ("json", "zstd"): _build_s3_zstd_loader,
    ("parquet", None): _build_s3_parquet_loader,
}


def _resolve_loader_builder(dataset_cfg: DatasetStorageConfig) -> _LoaderBuilder:
    """데이터셋의 (format, compression) 조합에 대응하는 구체 로더 빌더를 조회한다."""
    # 1. 정확 일치 키((format, compression)) 우선 조회 후 압축 무관 키((format, None)) 폴백
    builder = _LOADER_BUILDERS.get((dataset_cfg.format, dataset_cfg.compression))
    if builder is None:
        builder = _LOADER_BUILDERS.get((dataset_cfg.format, None))
    if builder is None:
        raise ConfigurationError(
            f"지원하지 않는 로더 포맷·압축 조합입니다: format={dataset_cfg.format!r}, compression={dataset_cfg.compression!r}",
            key_name="global.storage.datasets",
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    return builder


def _resolve_extracted_target_uri(
    bucket_name: str,
    prefix: str,
    partition_cols: Sequence[str],
    meta: Any,
) -> str:
    """ExtractedDTO 메타데이터로 공용 Hive 파티션 프리픽스 기반 Bronze 요약 S3 URI를 조립한다."""
    # 1. 유효한 파티션 일자와 job_id/source_id가 있으면 공용 build_hive_partition_prefix 재사용
    if isinstance(meta, dict):
        raw_date = meta.get("partition_date") or meta.get("execution_date")
        raw_source = meta.get("source_id")
        raw_job = meta.get("job_id") or raw_source
        raw_provider = meta.get("source")
        if isinstance(raw_job, str) and raw_job.strip():
            try:
                partition_date = parse_compact_date(raw_date, field_name="partition_date")
                hive_prefix = build_hive_partition_prefix(
                    prefix,
                    raw_job.strip().lower(),
                    partition_date,
                    partition_cols=partition_cols,
                    provider=raw_provider if isinstance(raw_provider, str) else None,
                    source=raw_source.strip().lower() if isinstance(raw_source, str) and raw_source.strip() else None,
                )
                return f"s3://{bucket_name}/{hive_prefix}"
            except (TypeError, ValueError):
                pass

    # 2. 필수 파티션 메타 부재 시 기본 경로 조합 폴백
    return _resolve_target_uri(bucket_name, prefix, meta)


def _resolve_target_uri(bucket_name: str, prefix: str, meta: Any) -> str:
    """S3ParquetLoader와 동일 우선순위(table_path > bucket_name > job_id > task_name)로 요약 S3 URI를 조립한다."""
    # 1. 루트 프리픽스 및 메타데이터 서브경로 정규화
    clean_prefix = normalize_s3_prefix(prefix, allow_empty=True)
    subpath = (
        meta.get("table_path")
        or meta.get("bucket_name")
        or meta.get("job_id")
        or meta.get("task_name")
        if isinstance(meta, dict)
        else None
    )
    clean_subpath = normalize_s3_prefix(str(subpath), allow_empty=True) if subpath else ""

    # 2. 경로 세그먼트 단위 중복을 차단하며 최종 S3 URI 결합
    if clean_prefix and clean_subpath:
        if clean_prefix == clean_subpath or clean_prefix.endswith(f"/{clean_subpath}"):
            return f"s3://{bucket_name}/{clean_prefix}"
        return f"s3://{bucket_name}/{clean_prefix}/{clean_subpath}"
    resolved_path = clean_prefix or clean_subpath
    return f"s3://{bucket_name}/{resolved_path}" if resolved_path else f"s3://{bucket_name}"
