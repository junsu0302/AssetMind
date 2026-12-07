"""S3 오브젝트 스토리지 기반 스트리밍 리더들의 공통 클라이언트·검증·청킹 로직을 제공하는 추상 클래스."""

from abc import abstractmethod
from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from botocore.exceptions import ClientError

from src.common.s3 import (
    IOPolicyProtocol,
    S3CredentialsProtocol,
    create_boto3_s3_client,
    normalize_s3_prefix,
)
from src.exceptions import DataReadStreamError, ReaderInitializationError
from src.reader.providers.abstract_reader import AbstractReader


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractS3Reader(AbstractReader):
    """Boto3 S3 Paginator 기반 오브젝트 탐색과 O(M) 청크 분할을 공통화한 S3 리더 베이스 클래스.

    Attributes:
        ALLOWED_SUFFIXES (ClassVar[tuple[str, ...]]): 하위 구현체가 허용하는 S3 오브젝트 확장자 목록.
        _bucket_name (str): 판독 대상 S3 버킷명.
        _region (str): AWS 리전명.
        _s3_settings (S3CredentialsProtocol): S3/MinIO 자격증명 및 커스텀 엔드포인트 설정.
        _io_policy (IOPolicyProtocol | None): S3 I/O 타임아웃·재시도 정책.
    """

    ALLOWED_SUFFIXES: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        bucket_name: str,
        region: str,
        s3_settings: S3CredentialsProtocol,
        provider_name: str,
        io_policy: IOPolicyProtocol | None = None,
    ) -> None:
        """AbstractS3Reader 인스턴스를 초기화한다.

        Args:
            bucket_name (str): 데이터를 읽어올 S3 버킷명.
            region (str): S3 버킷의 AWS 리전명.
            s3_settings (S3CredentialsProtocol): 주입된 S3 자격증명·엔드포인트 설정.
            provider_name (str): 로깅·에러 식별용 리더 명칭.
            io_policy (IOPolicyProtocol | None, optional): S3 I/O 타임아웃·재시도 정책.

        Raises:
            ReaderInitializationError: provider_name, bucket_name 또는 region이 비어 있는 경우.
        """
        # 1. 부모 초기화 및 필수 S3 버킷·리전 인자 검증 (Fail-Fast)
        super().__init__(provider_name=provider_name)
        if (
            not isinstance(bucket_name, str)
            or not bucket_name.strip()
            or not isinstance(region, str)
            or not region.strip()
        ):
            raise ReaderInitializationError(
                message=f"{self.__class__.__name__} 초기화 실패: bucket_name과 region이 필요합니다.",
                provider_name=self.provider_name,
            )

        # 2. 정규화된 불변 S3 접속 메타·정책 바인딩
        self._bucket_name = bucket_name.strip()
        self._region = region.strip()
        self._s3_settings = s3_settings
        self._io_policy = io_policy

    def _initialize_client(self) -> Any:
        """주입된 S3 자격증명·리전·I/O 정책으로 Boto3 S3 클라이언트를 지연 초기화한다."""
        # 1. 공용 Boto3 클라이언트 빌더 호출 및 초기화 실패 시 ReaderInitializationError 래핑
        try:
            return create_boto3_s3_client(
                self._region,
                self._s3_settings,
                io_policy=self._io_policy,
            )
        except Exception as exc:
            raise ReaderInitializationError(
                message="Boto3 S3 클라이언트 초기화 중 오류가 발생했습니다.",
                provider_name=self.provider_name,
                original_exception=exc,
            ) from exc

    def _validate_source(self, source_path: str) -> None:
        """읽기 대상 S3 Prefix 경로가 공백이거나 버킷 루트('/')가 아닌지 검증한다."""
        # 1. 공용 프리픽스 정규화로 공백·루트 전체 스캔 차단
        try:
            normalize_s3_prefix(source_path)
        except (TypeError, ValueError) as exc:
            raise ReaderInitializationError(
                message="source_path(S3 Prefix) 정보가 누락되었거나 버킷 루트('/')는 허용되지 않습니다.",
                provider_name=self.provider_name,
                original_exception=exc,
            ) from exc
        self.logger.debug(f"[{self.provider_name}] 파티션 디렉터리 경로 검증 완료: {source_path}")

    def _list_target_keys(self, source_path: str) -> list[str]:
        """단일 오브젝트 키를 직접 반환하거나 S3 Prefix 하위의 허용 확장자 오브젝트 키를 수집한다."""
        # 1. 선행 슬래시 제거 후 허용 확장자로 끝나는 단일 오브젝트 키는 목록 조회 없이 직접 반환
        normalized_prefix = source_path.strip().lstrip("/")
        if self.ALLOWED_SUFFIXES and normalized_prefix.endswith(self.ALLOWED_SUFFIXES):
            return [normalized_prefix]

        # 2. 디렉터리 탐색 프리픽스는 후행 슬래시('/') 강제로 인접 파티션(Prefix Collision) 오탐 차단
        if not normalized_prefix.endswith("/"):
            normalized_prefix = f"{normalized_prefix}/"

        paginator = self._ensure_client().get_paginator("list_objects_v2")
        return [
            obj["Key"]
            for page in paginator.paginate(Bucket=self._bucket_name, Prefix=normalized_prefix)
            for obj in page.get("Contents", [])
            if not self.ALLOWED_SUFFIXES or obj["Key"].endswith(self.ALLOWED_SUFFIXES)
        ]

    def _generate_chunks(
        self,
        source_path: str,
        batch_size: int,
    ) -> Iterator[list[Any]]:
        """S3 Prefix 하위 오브젝트를 읽어 O(M) 오프셋 청크로 분할해 스트리밍 반환한다."""
        # 1. 대상 키 수집 및 빈 파티션 조기 종료
        try:
            target_keys = self._list_target_keys(source_path)
            if not target_keys:
                self.logger.warning(
                    f"[{self.provider_name}] 지정된 파티션 경로({source_path}) 내부에 "
                    f"처리할 파일({self.ALLOWED_SUFFIXES})이 없습니다."
                )
                return

            # 2. 하위 리더가 생성한 레코드 배치를 O(M) 오프셋 분할 루프로 방출
            yield from _chunk_record_batches(
                self._iter_object_records(target_keys, batch_size),
                batch_size,
            )
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            raise DataReadStreamError(
                message=f"S3 파티션 접근 실패 (Code: {error_code})",
                source_path=source_path,
                original_exception=exc,
            ) from exc

    @abstractmethod
    def _iter_object_records(
        self,
        keys: list[str],
        batch_size: int,
    ) -> Iterable[list[Any]]:
        """수집된 S3 오브젝트 키 목록에서 레코드 배치 이터러블을 생성한다."""


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _chunk_record_batches(
    record_batches: Iterable[list[Any]],
    batch_size: int,
) -> Iterator[list[Any]]:
    """레코드 배치 이터러블을 O(M) 오프셋 슬라이싱으로 고정 크기 청크로 재분할한다."""
    # 1. 누적 버퍼에서 batch_size 단위 슬라이스 방출 및 잔여분 이월
    batch_buffer: list[Any] = []
    for records in record_batches:
        if not records:
            continue
        batch_buffer.extend(records)
        offset = 0
        while len(batch_buffer) - offset >= batch_size:
            yield batch_buffer[offset : offset + batch_size]
            offset += batch_size
        if offset:
            batch_buffer = batch_buffer[offset:]

    # 2. 잔여 레코드가 있으면 마지막 부분 청크로 방출
    if batch_buffer:
        yield batch_buffer
