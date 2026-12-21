"""원천 수집 데이터(ExtractedDTO)를 Zstd 압축해 S3 버킷에 적재하는 로더 모듈."""

import datetime
import io
import json
import threading
from collections.abc import Sequence
from typing import Any

import zstandard as zstd
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError

from src.common.dates import parse_compact_date
from src.common.dtos import ExtractedDTO, TransformedDTO
from src.common.s3 import (
    IOPolicyProtocol,
    S3CredentialsProtocol,
    build_hive_partition_prefix,
    create_boto3_s3_client,
    normalize_s3_prefix,
)
from src.exceptions import (
    ConfigErrorCode,
    ConfigurationError,
    LoaderValidationError,
    S3UploadError,
    ZstdCompressionError,
)
from src.loader.providers.abstract_loader import AbstractLoader


# ==============================================================================
# Public API Classes
# ==============================================================================
class S3ZstdLoader(AbstractLoader):
    """금융 원천 데이터의 Zstandard 압축 및 S3 멀티파트 업로드를 수행하는 로더.

    Attributes:
        _bucket_name (str): 대상 S3 버킷명.
        _prefix (str): S3 오브젝트 키 접두사.
        _partition_cols (tuple[str, ...]): Hive 파티션 컬럼 순서.
        _multipart_threshold_bytes (int): 멀티파트 업로드 전환 임계 크기(바이트).
        _max_concurrency (int): 멀티파트 업로드 최대 병렬 스레드 수.
    """

    def __init__(
        self,
        bucket_name: str,
        region: str,
        prefix: str,
        s3_settings: S3CredentialsProtocol,
        multipart_threshold_mb: int = 10,
        max_concurrency: int = 10,
        io_policy: IOPolicyProtocol | None = None,
        partition_cols: Sequence[str] | None = None,
    ) -> None:
        """S3ZstdLoader 인스턴스를 초기화하고 업로드·파티션 설정을 바인딩한다(클라이언트는 지연 생성).

        Args:
            bucket_name (str): 대상 S3 버킷명.
            region (str): AWS 리전명.
            prefix (str): S3 경로 접두사.
            s3_settings (S3CredentialsProtocol): 주입된 S3 자격증명·엔드포인트 설정.
            multipart_threshold_mb (int, optional): 멀티파트 임계 크기(MB). 기본값 10.
            max_concurrency (int, optional): 병렬 전송 스레드 수. 기본값 10.
            io_policy (IOPolicyProtocol | None, optional): S3 I/O 타임아웃·재시도 정책.
            partition_cols (Sequence[str] | None, optional): Hive 파티션 컬럼 순서.
                None이면 ``("provider", "job", "year", "month", "day")``를 사용하고,
                빈 시퀀스(``[]``)를 전달하면 비파티션 경로 계약을 보존한다.

        Raises:
            ConfigurationError: S3 Prefix가 누락되었거나 슬래시('/')만으로 구성된 경우.
        """
        # 1. 부모 초기화 및 공용 프리픽스 정규화·검증 (Fail-Fast)
        super().__init__()
        try:
            clean_prefix = normalize_s3_prefix(prefix)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                "S3 Prefix 경로가 누락되었거나 슬래시('/')만으로 구성되어 있습니다.",
                key_name="storage.datasets.prefix",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                original_exception=exc,
            ) from exc

        # 2. 불변 설정·파티션 규약(빈 시퀀스 보존)·튜닝 바인딩 (Boto3 클라이언트는 실제 업로드 시 지연 생성)
        self._bucket_name = bucket_name
        self._prefix = clean_prefix
        self._partition_cols: tuple[str, ...] = (
            tuple(partition_cols)
            if partition_cols is not None
            else ("provider", "job", "year", "month", "day")
        )
        self._multipart_threshold_bytes = multipart_threshold_mb * 1024 * 1024
        self._max_concurrency = max_concurrency
        self._region = region
        self._s3_settings = s3_settings
        self._io_policy = io_policy
        self._client_lock = threading.Lock()
        self._boto3_client: Any = None

    def _ensure_client(self) -> Any:
        """실제 업로드 시점에만 Boto3 S3 클라이언트를 스레드 안전하게 1회 지연 생성한다."""
        # 1. Fast Path 확인 후 Double-Checked Locking으로 다중 스레드 초기화 경합 차단
        if self._boto3_client is not None:
            return self._boto3_client
        with self._client_lock:
            if self._boto3_client is None:
                self._boto3_client = create_boto3_s3_client(
                    self._region,
                    self._s3_settings,
                    io_policy=self._io_policy,
                )
            return self._boto3_client

    def resolve_target_uri(self, dto: ExtractedDTO | TransformedDTO) -> str:
        """DTO가 물리적으로 적재되는 실제 S3 오브젝트 URI를 반환한다.

        Args:
            dto (ExtractedDTO | TransformedDTO): 적재 대상 ExtractedDTO.

        Returns:
            str: ``s3://{bucket}/{key}`` 형식의 실제 적재 대상 URI.

        Raises:
            LoaderValidationError: DTO 구조나 파티션 필수 메타데이터가 유효하지 않은 경우.
        """
        # 1. DTO 사전 검증 후 실제 업로드 키 조립 로직을 그대로 재사용해 URI 반환
        self._validate_dto(dto)
        return f"s3://{self._bucket_name}/{self._generate_s3_key(dto)}"

    def _validate_dto(self, dto: ExtractedDTO | TransformedDTO) -> None:
        """ExtractedDTO의 페이로드 및 파티셔닝 필수 메타데이터를 검증한다."""
        # 1. DTO 타입·데이터 및 메타 딕셔너리 존재 확인
        dto_name = dto.__class__.__name__
        if not isinstance(dto, ExtractedDTO):
            raise LoaderValidationError(
                message=f"S3ZstdLoader는 ExtractedDTO만 허용합니다. (현재 타입: {type(dto)})",
                invalid_fields=["dto"],
                dto_name=dto_name,
            )
        if dto.data is None:
            raise LoaderValidationError(
                message="검증 실패: ExtractedDTO의 'data' 속성이 비어 있습니다.",
                invalid_fields=["data"],
                dto_name=dto_name,
            )
        if not isinstance(dto.meta, dict):
            raise LoaderValidationError(
                message="검증 실패: ExtractedDTO의 'meta' 속성이 딕셔너리가 아닙니다.",
                invalid_fields=["meta"],
                dto_name=dto_name,
            )

        # 2. 파티셔닝 필수 문자열 메타 키 존재·타입·공백·슬래시 오염 검증 (source_id 또는 job_id 중 하나 필수)
        invalid_fields: list[str] = []
        clean_provider = _extract_non_empty_meta_str(dto.meta, "source")
        if clean_provider is None or "/" in clean_provider:
            invalid_fields.append("meta.source")

        raw_source_id = dto.meta.get("source_id")
        raw_job_id = dto.meta.get("job_id")
        if raw_source_id is not None and not isinstance(raw_source_id, str):
            invalid_fields.append("meta.source_id")
        if raw_job_id is not None and not isinstance(raw_job_id, str):
            invalid_fields.append("meta.job_id")

        clean_source_id = _extract_non_empty_meta_str(dto.meta, "source_id")
        clean_job_id = _extract_non_empty_meta_str(dto.meta, "job_id")
        if clean_source_id is None and clean_job_id is None and "meta.job_id" not in invalid_fields:
            invalid_fields.append("meta.job_id")
        if clean_source_id is not None and "/" in clean_source_id:
            invalid_fields.append("meta.source_id")
        if clean_job_id is not None and "/" in clean_job_id:
            invalid_fields.append("meta.job_id")

        raw_schedule_group = dto.meta.get("schedule_group")
        if raw_schedule_group is not None and (
            not isinstance(raw_schedule_group, str)
            or not (clean_group := raw_schedule_group.strip())
            or any(tok in clean_group for tok in ("/", "\\", "..", "\x00"))
        ):
            invalid_fields.append("meta.schedule_group")

        if invalid_fields:
            raise LoaderValidationError(
                message=f"검증 실패: S3 파티셔닝에 필요한 유효한 문자열 메타 키가 누락되었거나 오염되었습니다: {invalid_fields}",
                invalid_fields=invalid_fields,
                dto_name=dto_name,
            )

    def _apply_load(self, dto: ExtractedDTO | TransformedDTO) -> bool:
        """검증 완료된 DTO를 JSON/JSONL Zstd 압축 스트림으로 변환해 S3에 업로드한다."""
        # 1. 결정론적 Hive 파티션 S3 Key 생성 (YYYYMMDD 날짜 형식 검증 포함)
        s3_key = self._generate_s3_key(dto)
        is_jsonl = bool(dto.meta.get("bundle_format") == "jsonl" or "source" in self._partition_cols)

        # 2. 데이터 직렬화·압축 후 멀티파트 업로드 수행
        compressed_bytes = _compress_to_zstd_stream(dto.data, jsonl=is_jsonl)
        return _execute_multipart_upload(
            client=self._ensure_client(),
            bucket_name=self._bucket_name,
            s3_key=s3_key,
            stream=compressed_bytes,
            multipart_threshold=self._multipart_threshold_bytes,
            max_concurrency=self._max_concurrency,
        )

    def _generate_s3_key(self, dto: ExtractedDTO | TransformedDTO) -> str:
        """메타데이터의 파티션 일자·소스/작업 식별자로 멱등한 S3 Key를 생성한다."""
        # 1. 공용 날짜 파서로 파티션 날짜(YYYYMMDD) 검증·파싱
        dto_name = dto.__class__.__name__
        raw_date = dto.meta.get("partition_date") or dto.meta.get("execution_date")
        try:
            partition_date = parse_compact_date(raw_date, field_name="partition_date")
        except ValueError as exc:
            raise LoaderValidationError(
                message=f"유효하지 않은 파티션 날짜 형식입니다(8자리 YYYYMMDD 필요): {raw_date!r}",
                invalid_fields=["meta.partition_date"],
                dto_name=dto_name,
            ) from exc

        # 2. 공용 Hive 파티션 프리픽스 빌더와 결정론적 오브젝트 파일명 결합
        provider = (_extract_non_empty_meta_str(dto.meta, "source") or "").lower()
        clean_source = _extract_non_empty_meta_str(dto.meta, "source_id")
        clean_job = _extract_non_empty_meta_str(dto.meta, "job_id")
        source_id = (clean_source or clean_job or "").lower()
        entity_id = (clean_job or source_id).lower()
        try:
            hive_prefix = build_hive_partition_prefix(
                self._prefix,
                entity_id,
                partition_date,
                partition_cols=self._partition_cols,
                provider=provider,
                source=source_id,
            )
        except (TypeError, ValueError) as exc:
            raise LoaderValidationError(
                message=f"S3 Hive 파티션 경로 조립에 실패했습니다: {exc}",
                invalid_fields=["meta.source", "meta.job_id"],
                dto_name=dto_name,
            ) from exc

        try:
            file_date = _resolve_file_date_suffix(partition_date, dto.meta)
        except ValueError as exc:
            raise LoaderValidationError(
                message=f"유효하지 않은 구간 백필 날짜 메타데이터입니다: {exc}",
                invalid_fields=["meta.start_date", "meta.end_date"],
                dto_name=dto_name,
            ) from exc
        is_jsonl = bool(dto.meta.get("bundle_format") == "jsonl" or "source" in self._partition_cols)
        clean_schedule_group = _extract_non_empty_meta_str(dto.meta, "schedule_group")
        if is_jsonl:
            file_stem = (
                f"{source_id}_{clean_schedule_group.lower()}"
                if clean_schedule_group is not None
                else source_id
            )
        else:
            file_stem = entity_id
        extension = "jsonl.zst" if is_jsonl else "json.zst"
        return f"{hive_prefix}{file_stem}_{file_date}.{extension}"


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _extract_non_empty_meta_str(meta: dict[str, Any], key: str) -> str | None:
    """메타 딕셔너리에서 지정 키의 비공백 문자열을 정제 추출하고 없으면 None을 반환한다."""
    # 1. 문자열 타입 및 비공백 여부 확인 후 앞뒤 공백 제거 반환
    value = meta.get(key)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            return cleaned
    return None


def _resolve_file_date_suffix(partition_date: datetime.date, meta: dict[str, Any]) -> str:
    """일배치 파티션 날짜 또는 구간 백필(start_date~end_date) 파일명 접미사를 생성한다."""
    # 1. 구간 백필 메타의 쌍 완결성·형식·순서 검증 후 {start}_{end} 접미사 반환
    raw_start = meta.get("start_date")
    raw_end = meta.get("end_date")
    if bool(raw_start) != bool(raw_end):
        raise ValueError(
            f"start_date와 end_date는 함께 지정되어야 합니다 (start_date={raw_start!r}, end_date={raw_end!r})."
        )
    if raw_start and raw_end:
        start_dt = parse_compact_date(raw_start, field_name="start_date")
        end_dt = parse_compact_date(raw_end, field_name="end_date")
        if start_dt > end_dt:
            raise ValueError(
                f"start_date({start_dt:%Y%m%d})가 end_date({end_dt:%Y%m%d})보다 늦습니다."
            )
        return f"{start_dt:%Y%m%d}_{end_dt:%Y%m%d}"
    return partition_date.strftime("%Y%m%d")


def _compress_to_zstd_stream(data_chunks: Any, *, jsonl: bool = False) -> bytes:
    """파이썬 객체를 UTF-8 JSON/JSONL 바이트로 직렬화한 뒤 Zstandard 스트림으로 압축한다."""
    # 1. 입력 타입 및 JSONL 묶음 여부에 따라 UTF-8 바이트 직렬화
    try:
        if isinstance(data_chunks, bytes):
            raw_bytes = data_chunks
        elif isinstance(data_chunks, str):
            raw_bytes = data_chunks.encode("utf-8")
        elif jsonl and isinstance(data_chunks, list):
            lines = [json.dumps(item, ensure_ascii=False) for item in data_chunks]
            raw_bytes = "\n".join(lines).encode("utf-8")
        else:
            raw_bytes = json.dumps(data_chunks, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ZstdCompressionError(
            "데이터를 Bytes로 직렬화하는 데 실패했습니다.",
            original_exception=exc,
        ) from exc

    # 2. Zstd 압축 수행 및 압축 오류 래핑
    try:
        compressor = zstd.ZstdCompressor(level=3)
        return compressor.compress(raw_bytes)
    except Exception as exc:
        raise ZstdCompressionError(
            "Zstd 압축 처리 중 예기치 않은 오류가 발생했습니다.",
            data_size_bytes=len(raw_bytes),
            original_exception=exc,
        ) from exc


def _execute_multipart_upload(
    client: Any,
    bucket_name: str,
    s3_key: str,
    stream: bytes,
    multipart_threshold: int,
    max_concurrency: int,
) -> bool:
    """압축된 바이트 스트림을 Boto3 TransferConfig로 S3에 업로드한다."""
    # 1. 인메모리 버퍼 및 멀티파트 전송 설정 구성
    file_obj = io.BytesIO(stream)
    transfer_config = TransferConfig(
        multipart_threshold=multipart_threshold,
        max_concurrency=max_concurrency,
    )
    is_multipart = len(stream) >= multipart_threshold

    # 2. S3 업로드 실행 및 SDK·소켓 예외를 S3UploadError로 변환
    try:
        client.upload_fileobj(
            Fileobj=file_obj,
            Bucket=bucket_name,
            Key=s3_key,
            Config=transfer_config,
        )
        return True
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code", "Unknown")
        raise S3UploadError(
            message=f"S3 업로드 중 Boto3 ClientError 발생 (Code: {error_code})",
            bucket_name=bucket_name,
            s3_key=s3_key,
            is_multipart=is_multipart,
            original_exception=exc,
        ) from exc
    except Exception as exc:
        raise S3UploadError(
            message="S3 멀티파트 업로드 중 예기치 않은 네이티브 오류 발생",
            bucket_name=bucket_name,
            s3_key=s3_key,
            is_multipart=is_multipart,
            original_exception=exc,
        ) from exc
