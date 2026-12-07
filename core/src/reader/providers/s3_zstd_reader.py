"""S3에 적재된 Zstandard 압축 JSONL 데이터를 스트리밍으로 읽어들이는 리더 모듈."""

import io
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from functools import partial
from typing import Any, ClassVar

import zstandard as zstd

from src.common.s3 import IOPolicyProtocol, S3CredentialsProtocol
from src.exceptions import DataReadStreamError
from src.reader.providers.abstract_s3_reader import AbstractS3Reader


# ==============================================================================
# Public API Classes
# ==============================================================================
class S3ZstdStreamingReader(AbstractS3Reader):
    """S3에 저장된 Zstandard 압축 JSONL 파일을 청크 단위로 스트리밍 판독하는 리더.

    Attributes:
        ALLOWED_SUFFIXES (ClassVar[tuple[str, ...]]): 판독 대상 Zstd 압축 파일 확장자 목록.
        _max_concurrency (int): 다중 오브젝트 병렬 다운로드 최대 스레드 수.
    """

    ALLOWED_SUFFIXES: ClassVar[tuple[str, ...]] = (".zst", ".zstd")

    def __init__(
        self,
        bucket_name: str,
        region: str,
        s3_settings: S3CredentialsProtocol,
        provider_name: str = "S3_ZSTD_READER",
        io_policy: IOPolicyProtocol | None = None,
        max_concurrency: int = 8,
    ) -> None:
        """S3ZstdStreamingReader 인스턴스를 초기화한다.

        Args:
            bucket_name (str): 데이터를 읽어올 S3 버킷명.
            region (str): S3 버킷의 AWS 리전명.
            s3_settings (S3CredentialsProtocol): 주입된 S3 자격증명·엔드포인트 설정.
            provider_name (str, optional): 로깅·에러 식별용 리더 명칭. 기본값 "S3_ZSTD_READER".
            io_policy (IOPolicyProtocol | None, optional): S3 I/O 타임아웃·재시도 정책.
            max_concurrency (int, optional): 다중 파일 병렬 다운로드 최대 스레드 수. 기본값 8.

        Raises:
            ReaderInitializationError: 버킷 이름이나 리전 정보가 누락된 경우.
        """
        # 1. 부모 S3 리더 초기화 및 병렬 다운로드 스레드 상한 바인딩
        super().__init__(
            bucket_name=bucket_name,
            region=region,
            s3_settings=s3_settings,
            provider_name=provider_name,
            io_policy=io_policy,
        )
        self._max_concurrency = max(1, max_concurrency)

    def _iter_object_records(
        self,
        keys: list[str],
        batch_size: int,
    ) -> Iterator[list[Any]]:
        """대상 Zstd 오브젝트 키 목록을 단일 동기 또는 병렬 스레드풀로 역직렬화해 반환한다."""
        # 1. 단일 파일은 동기 직접 호출, 다중 파일은 max_concurrency 상한 스레드풀로 병렬 파싱
        fetch_fn = partial(
            _fetch_and_parse_zstd_object,
            self._client,
            self._bucket_name,
            provider_name=self.provider_name,
            logger=self.logger,
        )
        if len(keys) == 1:
            yield fetch_fn(keys[0])
            return

        executor = ThreadPoolExecutor(max_workers=min(self._max_concurrency, len(keys)))
        futures = [executor.submit(fetch_fn, key) for key in keys]
        try:
            for future in futures:
                yield future.result()
        finally:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _fetch_and_parse_zstd_object(
    client: Any,
    bucket_name: str,
    object_key: str,
    provider_name: str,
    logger: Any,
) -> list[Any]:
    """단일 S3 Zstd 객체를 스트리밍 압축 해제하고 JSON 라인 목록으로 파싱한다."""
    # 1. ExitStack으로 StreamingBody·Zstd 해제기·TextIOWrapper 전 계층의 예외 안전 해제를 보장
    records_list: list[Any] = []
    with ExitStack() as stack:
        response = client.get_object(Bucket=bucket_name, Key=object_key)
        streaming_body = stack.enter_context(closing(response["Body"]))
        decompressor = zstd.ZstdDecompressor()
        zstd_reader = stack.enter_context(
            decompressor.stream_reader(
                streaming_body,
                read_across_frames=True,
            )
        )
        text_stream = stack.enter_context(io.TextIOWrapper(zstd_reader, encoding="utf-8"))

        # 2. 개행 단위로 JSON 역직렬화 수행 (손상 라인은 침묵 스킵 대신 DataReadStreamError 전파)
        for line_number, line in enumerate(text_stream, start=1):
            stripped_line = line.strip()
            if not stripped_line:
                continue
            try:
                records_list.append(json.loads(stripped_line))
            except json.JSONDecodeError as exc:
                error_msg = (
                    f"[{provider_name}] 손상된 JSON 라인 감지 "
                    f"(Line {line_number} in {object_key}): {exc}"
                )
                logger.error(error_msg)
                raise DataReadStreamError(
                    message=error_msg,
                    source_path=object_key,
                    chunk_index=line_number,
                    original_exception=exc,
                ) from exc

    return records_list
