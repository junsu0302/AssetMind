"""전역 스토리지 카탈로그(StorageConfig)와 S3 자격증명을 기반으로 데이터 판독을 중재하는 서비스 계층."""

import datetime
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pandas as pd

from src.common.dates import parse_compact_date
from src.common.decorators.log_decorator import log_decorator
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
from src.exceptions import (
    ConfigErrorCode,
    ConfigurationError,
    ReaderInitializationError,
    ReaderServiceError,
)
from src.reader.providers.abstract_reader import DEFAULT_BATCH_SIZE, AbstractReader

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_ReaderBuilder = Callable[  # 논리 데이터셋·S3 백엔드 설정으로 구체 리더를 조립하는 빌더 시그니처
    [str, DatasetStorageConfig, S3BackendConfig, S3CredentialsProtocol],
    AbstractReader,
]


# ==============================================================================
# Public API Classes
# ==============================================================================
class ReaderService:
    """논리 데이터셋 카탈로그를 해석해 구체 리더를 지연 생성·캐싱하고 판독을 실행하는 서비스.

    Attributes:
        _storage_config (StorageConfig): 물리 백엔드 및 논리 데이터셋 카탈로그 설정.
        _s3_settings (S3CredentialsProtocol): S3/MinIO 접속 자격증명·엔드포인트 설정.
        _logger (logging.Logger): 서비스 로거.
        _reader_cache (dict[str, AbstractReader]): 소스 레이어별 캐싱된 리더 인스턴스 맵.
    """

    def __init__(
        self,
        storage_config: StorageConfig,
        s3_settings: S3CredentialsProtocol,
    ) -> None:
        """ReaderService 인스턴스를 초기화한다.

        Args:
            storage_config (StorageConfig): 전역 스토리지 설정(backends, datasets).
            s3_settings (S3CredentialsProtocol): 주입된 S3 자격증명·엔드포인트 설정.
        """
        # 1. 스토리지 설정·자격증명 바인딩 및 레이어별 리더 캐시·집계 상태 초기화
        self._storage_config = storage_config
        self._s3_settings = s3_settings
        self._logger = LogManager.get_logger(self.__class__.__name__)
        self._lock = threading.Lock()
        self._reader_cache: dict[str, AbstractReader] = {}

        self._success_count: int = 0
        self._empty_count: int = 0
        self._fail_count: int = 0
        self._warning_logs: list[str] = []

    @log_decorator()
    def read_stream(
        self,
        job_id: str,
        execution_date: str,
        source_layer: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
        provider: str | None = None,
        source: str | None = None,
    ) -> Iterator[Any]:
        """지정된 작업 ID·실행일·소스 레이어에 대응하는 S3 파티션 스트림을 반환한다.

        Args:
            job_id (str): 판독할 작업 식별자 (예: "kis_kospi_daily", "silver_daily_asia").
            execution_date (str): 파티션 날짜 (YYYYMMDD).
            source_layer (str): global.storage.datasets에 등록된 논리 데이터셋 키 (예: "bronze", "silver").
            batch_size (int, optional): 청크당 최대 레코드 수. 기본값 10000.
            provider (str | None, optional): Bronze 파티션 경로에 사용할 명시적 공급자 식별자.
            source (str | None, optional): Bronze 소스 묶음 파티션용 소스 식별자.

        Returns:
            Iterator[Any]: 청크 단위로 데이터를 반환하는 제너레이터.

        Raises:
            ConfigurationError: 등록되지 않은 데이터셋 키이거나 지원하지 않는 스토리지 포맷인 경우.
            ReaderInitializationError: 구체 리더 인스턴스 초기화 또는 경로 검증 실패 시.
            ReaderServiceError: 입력 파라미터가 유효하지 않거나 스트림 구동 중 오류가 발생한 경우.
        """
        # 1. 입력 파라미터 사전 검증 및 실행 기준일 파싱
        parsed_date = _validate_stream_args(job_id, execution_date, source_layer)
        clean_job_id = job_id.strip()
        layer_key = source_layer.strip().lower()

        # 2. 데이터셋 1회 조회·Hive 파티션 경로 조립·리더 획득 및 스트림 래퍼 반환 (모든 초기화 실패 집계)
        try:
            dataset_cfg, backend_cfg = self._storage_config.resolve_s3_dataset(layer_key)
            partition_job_id = clean_job_id.lower()
            try:
                source_path = build_hive_partition_prefix(
                    dataset_cfg.prefix,
                    partition_job_id,
                    parsed_date,
                    partition_cols=dataset_cfg.partition_cols,
                    provider=provider,
                    source=source,
                )
            except (TypeError, ValueError) as exc:
                raise ReaderServiceError(
                    message=f"S3 파티션 경로 조립 실패: {exc}",
                    source_layer=layer_key,
                ) from exc

            reader = self._get_or_create_reader(
                layer_key,
                resolved=(dataset_cfg, backend_cfg),
            )
            raw_stream = reader.read_stream(source_path=source_path, batch_size=batch_size)
            return self._wrap_stream_with_report(
                job_id=clean_job_id,
                layer_key=layer_key,
                stream=raw_stream,
            )
        except Exception as exc:
            with self._lock:
                self._fail_count += 1
                self._warning_logs.append(
                    f"[{layer_key.upper()}] 스트림 구동 실패 - Job ID: {clean_job_id} | 원인: {exc}"
                )
            if isinstance(exc, (ConfigurationError, ReaderInitializationError, ReaderServiceError)):
                raise
            raise ReaderServiceError(
                message=f"하부 리더 스트림 구동 중 예기치 못한 오류 발생: {exc}",
                source_layer=layer_key,
            ) from exc

    @log_decorator()
    def read_object_stream(
        self,
        s3_key: str,
        source_layer: str,
        *,
        label: str = "",
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> Iterator[Any]:
        """Manifest 등으로 확정된 단일 S3 오브젝트 키를 스트리밍 판독한다.

        Args:
            s3_key (str): 판독할 S3 오브젝트 키.
            source_layer (str): global.storage.datasets에 등록된 논리 데이터셋 키.
            label (str, optional): 요약 리포트 집계용 식별자(미지정 시 s3_key 사용).
            batch_size (int, optional): 청크당 최대 레코드 수. 기본값 10000.

        Returns:
            Iterator[Any]: 청크 단위 원천 데이터 제너레이터.

        Raises:
            ReaderServiceError: s3_key 또는 source_layer가 비어 있거나 스트림 구동에 실패한 경우.
        """
        # 1. 입력 키(슬래시 전용·디렉터리 키 차단)·레이어 검증 및 캐시 리더 획득
        layer_key = _validate_source_layer(source_layer)
        if not isinstance(s3_key, str) or not s3_key.strip():
            raise ReaderServiceError(
                message=f"유효하지 않은 S3 오브젝트 키입니다: {s3_key!r}",
                source_layer=layer_key,
            )
        clean_key = s3_key.strip().lstrip("/")
        if not clean_key or clean_key.endswith("/"):
            raise ReaderServiceError(
                message=f"단일 S3 오브젝트 키는 비어 있거나 디렉터리('/')로 끝날 수 없습니다: {s3_key!r}",
                source_layer=layer_key,
                invalid_path=s3_key,
            )
        report_label = label.strip() or clean_key

        try:
            reader = self._get_or_create_reader(layer_key)
            raw_stream = reader.read_stream(source_path=clean_key, batch_size=batch_size)
            return self._wrap_stream_with_report(
                job_id=report_label,
                layer_key=layer_key,
                stream=raw_stream,
            )
        except Exception as exc:
            with self._lock:
                self._fail_count += 1
                self._warning_logs.append(
                    f"[{layer_key.upper()}] 오브젝트 스트림 구동 실패 - Key: {clean_key} | 원인: {exc}"
                )
            if isinstance(exc, (ConfigurationError, ReaderInitializationError, ReaderServiceError)):
                raise
            raise ReaderServiceError(
                message=f"오브젝트 스트림 구동 중 오류 발생: {exc}",
                source_layer=layer_key,
                invalid_path=clean_key,
            ) from exc

    @log_decorator()
    def read_date_range(
        self,
        subpath: str,
        start_date: datetime.date,
        end_date: datetime.date,
        *,
        source_layer: str = "silver",
        date_col: str = "trade_date",
        filenames: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """월별 파티션 프루닝과 날짜 필터로 지정 구간의 Parquet DataFrame을 일괄 판독한다.

        Args:
            subpath (str): 데이터셋 루트 프리픽스 하위의 논리 테이블 경로(예: ``domain=market``).
            start_date (datetime.date): 조회 시작일(포함).
            end_date (datetime.date): 조회 종료일(포함).
            source_layer (str, optional): 논리 데이터셋 키. 기본값 ``"silver"``.
            date_col (str, optional): 날짜 필터 기준 컬럼명. 기본값 ``"trade_date"``.
            filenames (Sequence[str] | None, optional): 월별 파티션 내 판독할 Parquet 파일명 목록.
                ``None``이면 하위 리더의 기본 파일명 정책을 그대로 따른다.

        Returns:
            pd.DataFrame: 지정 구간 데이터가 결합된 DataFrame(부재 시 빈 DataFrame).

        Raises:
            ConfigurationError: 등록되지 않은 데이터셋 키이거나 지원하지 않는 포맷인 경우.
            ReaderInitializationError: 구체 리더 초기화 또는 경로·날짜 구간·파일명 검증 실패 시.
            ReaderServiceError: 범위 판독을 지원하지 않는 리더이거나 입력 레이어·경로가 잘못된 경우.
            DataReadStreamError: S3 I/O 또는 Parquet 역직렬화·날짜 컬럼 검증 실패 시.
        """
        # 1. 레이어·서브경로 사전 검증 후 전체 S3 프리픽스 조립 및 범위 판독 지원 리더 확인
        layer_key = _validate_source_layer(source_layer)
        try:
            clean_subpath = normalize_s3_prefix(subpath, allow_empty=False)
        except (TypeError, ValueError) as exc:
            raise ReaderServiceError(
                message=f"유효하지 않은 범위 판독 subpath입니다: {subpath!r}",
                source_layer=layer_key,
                invalid_path=str(subpath),
            ) from exc
        try:
            dataset_cfg, backend_cfg = self._storage_config.resolve_s3_dataset(layer_key)
            clean_root = normalize_s3_prefix(dataset_cfg.prefix, allow_empty=True)
            if clean_root:
                full_path = (
                    clean_subpath
                    if clean_subpath.startswith(f"{clean_root}/") or clean_subpath == clean_root
                    else f"{clean_root}/{clean_subpath}"
                )
            else:
                full_path = clean_subpath

            reader = self._get_or_create_reader(layer_key, resolved=(dataset_cfg, backend_cfg))
            read_range_fn = getattr(reader, "read_date_range", None)
            if not callable(read_range_fn):
                raise ReaderServiceError(
                    message=f"[{layer_key.upper()}] 리더({type(reader).__name__})는 날짜 범위 판독을 지원하지 않습니다.",
                    source_layer=layer_key,
                )

            # 2. 하위 리더 범위 판독 실행(filenames 미지정 시 기존 호출 계약 유지) 및 건수 집계
            read_kwargs: dict[str, Any] = {"date_col": date_col}
            if filenames is not None:
                read_kwargs["filenames"] = filenames
            result_df: pd.DataFrame = read_range_fn(
                full_path,
                start_date,
                end_date,
                **read_kwargs,
            )
            with self._lock:
                if result_df.empty:
                    self._empty_count += 1
                else:
                    self._success_count += 1
            return result_df
        except Exception as exc:
            with self._lock:
                self._fail_count += 1
                self._warning_logs.append(
                    f"[{layer_key.upper()}] 범위 판독 실패 - Path: {subpath} | 원인: {exc}"
                )
            raise

    @log_decorator()
    def read_dataframe(
        self,
        source_path: str,
        job_id: str,
        source_layer: str = "gold",
    ) -> pd.DataFrame:
        """지정된 S3 파티션 경로를 단일 인메모리 DataFrame으로 일괄 판독한다.

        Args:
            source_path (str): S3 파티션 물리 경로.
            job_id (str): 실행 작업 식별자.
            source_layer (str, optional): global.storage.datasets 논리 데이터셋 키. 기본값 "gold".

        Returns:
            pd.DataFrame: 판독된 시계열 데이터프레임.

        Raises:
            ConfigurationError: 등록되지 않은 데이터셋 키이거나 지원하지 않는 포맷인 경우.
            ReaderServiceError: source_layer가 비어 있거나 문자열이 아닌 경우.
            ReaderInitializationError: 구체 리더 초기화 또는 경로 검증 실패 시.
            NotImplementedError: 해당 레이어 리더가 Bulk DataFrame 판독을 지원하지 않는 경우.
            DataReadStreamError: S3 I/O 또는 파일 디코딩 실패 시.
        """
        # 1. 레이어 검증 후 캐시 리더 조회 및 Bulk DataFrame 판독
        layer_key = _validate_source_layer(source_layer)
        try:
            reader = self._get_or_create_reader(layer_key)
            dataframe_result = reader.read_dataframe(source_path)
            with self._lock:
                if dataframe_result.empty:
                    self._empty_count += 1
                    self._warning_logs.append(
                        f"[{layer_key.upper()}] Bulk 데이터 공백 감지 (빈값) - Job ID: {job_id}"
                    )
                else:
                    self._success_count += 1
            return dataframe_result
        except Exception as exc:
            with self._lock:
                self._fail_count += 1
                self._warning_logs.append(
                    f"[{layer_key.upper()}] Bulk 데이터 로드 실패 - Job ID: {job_id} | 원인: {exc}"
                )
            raise

    @log_decorator()
    def log_batch_summary(self) -> None:
        """누적된 판독 성공·공백·실패 요약 리포트를 출력하고 카운터를 초기화한다."""
        # 1. 락 내부에서 요약 스냅샷 추출 및 상태 초기화
        with self._lock:
            success_count = self._success_count
            empty_count = self._empty_count
            fail_count = self._fail_count
            warning_logs = list(self._warning_logs)
            self._success_count = 0
            self._empty_count = 0
            self._fail_count = 0
            self._warning_logs.clear()

        # 2. 스냅샷 기준 판독 요약 및 경고 메시지 출력
        total_count = success_count + empty_count + fail_count
        self._logger.info(
            f"[Reader 요약 리포트] 총 {total_count}건 중 "
            f"성공 {success_count}건, 빈값 {empty_count}건, 실패 {fail_count}건"
        )
        for log_msg in warning_logs:
            self._logger.warning(log_msg)

    def _get_or_create_reader(
        self,
        source_layer: str,
        resolved: tuple[DatasetStorageConfig, S3BackendConfig] | None = None,
    ) -> AbstractReader:
        """레이어에 대응하는 데이터셋 카탈로그를 조회해 구체 리더를 스레드 안전하게 지연 생성·캐싱한다."""
        # 1. 캐시 히트 시 락 없이 즉시 반환 (Fast Path)
        layer_key = source_layer.strip().lower()
        cached = self._reader_cache.get(layer_key)
        if cached is not None:
            return cached

        # 2. 스레드 락 내부 재확인 후 구체 리더 조립 및 캐싱
        with self._lock:
            cached = self._reader_cache.get(layer_key)
            if cached is not None:
                return cached
            try:
                dataset_cfg, backend_cfg = (
                    resolved
                    if resolved is not None
                    else self._storage_config.resolve_s3_dataset(layer_key)
                )
                builder = _resolve_reader_builder(dataset_cfg)
                provider_name = f"S3_{layer_key.upper()}_READER"
                reader_instance = builder(
                    provider_name,
                    dataset_cfg,
                    backend_cfg,
                    self._s3_settings,
                )
                self._reader_cache[layer_key] = reader_instance
                return reader_instance
            except (ConfigurationError, ReaderInitializationError):
                raise
            except Exception as exc:
                raise ReaderInitializationError(
                    message=f"[{layer_key.upper()}] 리더 인스턴스 초기화 중 예기치 않은 오류 발생",
                    provider_name=layer_key,
                    original_exception=exc,
                ) from exc

    def _wrap_stream_with_report(
        self,
        job_id: str,
        layer_key: str,
        stream: Iterator[Any],
    ) -> Iterator[Any]:
        """스트림 청크 소비 중 성공·공백(0청크 포함)·실패 건수를 스레드 안전하게 누적 기록한다."""
        # 1. 스트림 청크 순회 및 조기 종료(GeneratorExit) 시 하위 제너레이터 즉시 정리
        chunk_seen = False
        try:
            while True:
                try:
                    batch = next(stream)
                except StopIteration:
                    if not chunk_seen:
                        with self._lock:
                            self._empty_count += 1
                            self._warning_logs.append(
                                f"[{layer_key.upper()}] 원본 데이터 공백 감지 (0청크) - Job ID: {job_id}"
                            )
                    break
                except Exception as exc:
                    with self._lock:
                        self._fail_count += 1
                        self._warning_logs.append(
                            f"[{layer_key.upper()}] 원본 데이터 스트림 로드 실패 - Job ID: {job_id} | 원인: {exc}"
                        )
                    raise

                chunk_seen = True
                if batch is None or (isinstance(batch, list) and not batch):
                    with self._lock:
                        self._empty_count += 1
                        self._warning_logs.append(
                            f"[{layer_key.upper()}] 원본 데이터 공백 감지 (빈값) - Job ID: {job_id}"
                        )
                else:
                    with self._lock:
                        self._success_count += 1
                yield batch
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()


# ==============================================================================
# Internal Helper Functions & Provider Builder Registry
# ==============================================================================
def _build_s3_zstd_reader(
    provider_name: str,
    dataset_cfg: DatasetStorageConfig,
    backend_cfg: S3BackendConfig,
    s3_settings: S3CredentialsProtocol,
) -> AbstractReader:
    """JSON+Zstd 데이터셋 정책으로 S3ZstdStreamingReader 인스턴스를 조립한다."""
    # 1. 구체 리더 지연 임포트 후 I/O·병렬 다운로드 정책 주입
    from src.reader.providers.s3_zstd_reader import S3ZstdStreamingReader

    return S3ZstdStreamingReader(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        s3_settings=s3_settings,
        provider_name=provider_name,
        io_policy=backend_cfg.io_policy,
        max_concurrency=backend_cfg.tuning.max_concurrency,
    )


def _build_s3_parquet_reader(
    provider_name: str,
    dataset_cfg: DatasetStorageConfig,
    backend_cfg: S3BackendConfig,
    s3_settings: S3CredentialsProtocol,
) -> AbstractReader:
    """Parquet 데이터셋 정책으로 S3ParquetStreamingReader 인스턴스를 조립한다."""
    # 1. 구체 리더 지연 임포트 후 I/O 정책 주입
    from src.reader.providers.s3_parquet_reader import S3ParquetStreamingReader

    return S3ParquetStreamingReader(
        bucket_name=dataset_cfg.bucket_name,
        region=backend_cfg.region,
        s3_settings=s3_settings,
        provider_name=provider_name,
        io_policy=backend_cfg.io_policy,
        max_concurrency=backend_cfg.tuning.max_concurrency,
    )


_READER_BUILDERS: dict[tuple[str, str | None], _ReaderBuilder] = {  # (format, compression | None) → 리더 빌더 매핑
    ("json", "zstd"): _build_s3_zstd_reader,
    ("parquet", None): _build_s3_parquet_reader,
}


def _resolve_reader_builder(dataset_cfg: DatasetStorageConfig) -> _ReaderBuilder:
    """데이터셋의 (format, compression) 조합에 대응하는 구체 리더 빌더를 조회한다."""
    # 1. 정확 일치 키((format, compression)) 우선 조회 후 압축 무관 키((format, None)) 폴백
    builder = _READER_BUILDERS.get((dataset_cfg.format, dataset_cfg.compression))
    if builder is None:
        builder = _READER_BUILDERS.get((dataset_cfg.format, None))
    if builder is None:
        raise ConfigurationError(
            f"지원하지 않는 리더 포맷·압축 조합입니다: format={dataset_cfg.format!r}, compression={dataset_cfg.compression!r}",
            key_name="global.storage.datasets",
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    return builder


def _validate_source_layer(source_layer: Any) -> str:
    """소스 레이어 문자열 인자의 타입·비공백 여부를 검증하고 소문자로 정규화한다."""
    # 1. 비문자열 또는 공백 전용 문자열 즉시 차단
    if not isinstance(source_layer, str) or not source_layer.strip():
        raise ReaderServiceError(
            message=f"유효하지 않은 소스 레이어(source_layer)입니다. (입력값: {source_layer!r})",
            source_layer=str(source_layer),
        )
    return source_layer.strip().lower()


def _validate_stream_args(
    job_id: str,
    execution_date: str,
    source_layer: str,
) -> datetime.date:
    """read_stream 입력 인자의 비공백 여부 및 8자리 YYYYMMDD 날짜 형식을 검증·파싱한다."""
    # 1. 필수 문자열 인자 공백 차단
    layer_key = _validate_source_layer(source_layer)
    if not isinstance(job_id, str) or not job_id.strip():
        raise ReaderServiceError(
            message=f"유효하지 않은 작업 식별자(job_id)입니다. (입력값: {job_id!r})",
            source_layer=layer_key,
        )

    # 2. 공용 날짜 파서로 YYYYMMDD 형식·달력 유효성 검증
    try:
        return parse_compact_date(execution_date, field_name="execution_date")
    except ValueError as exc:
        raise ReaderServiceError(
            message=f"유효하지 않은 실행 날짜(execution_date)입니다(8자리 YYYYMMDD 필요). (입력값: {execution_date!r})",
            source_layer=layer_key,
        ) from exc
