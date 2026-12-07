"""내부 스토리지(S3 등) 데이터 판독기의 공통 생명주기와 예외 규약을 정의하는 추상 클래스."""

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

import pandas as pd

from src.common.decorators.log_decorator import log_decorator
from src.common.log import LogManager
from src.exceptions import AriaError, DataReadStreamError, ReaderInitializationError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
DEFAULT_BATCH_SIZE: int = 10000  # 스트리밍 판독 기본 배치 레코드 수


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractReader(ABC):
    """데이터 리더(Reader) 템플릿 메서드 및 스트리밍·일괄 판독 계약을 정의하는 추상 클래스.

    Attributes:
        provider_name (str): 리더 구현체 고유 식별자.
        logger (logging.Logger): 구현체별 격리된 로거 인스턴스.
    """

    def __init__(self, provider_name: str) -> None:
        """AbstractReader 인스턴스를 초기화한다.

        Args:
            provider_name (str): 구체 리더 식별자.

        Raises:
            ReaderInitializationError: provider_name이 비어 있는 경우.
        """
        # 1. 필수 식별자 타입·공백 검증 및 로거·클라이언트 상태 초기화 (설정 직접 로딩 배제)
        if not isinstance(provider_name, str) or not provider_name.strip():
            raise ReaderInitializationError(
                message="Reader 초기화 실패: provider_name은 비어 있지 않은 문자열이어야 합니다.",
                provider_name="Unknown",
            )

        self.provider_name = provider_name.strip()
        self.logger = LogManager.get_logger(self.__class__.__name__)
        self._client_lock = threading.Lock()
        self._client: Any = None

    @log_decorator()
    def read_stream(
        self,
        source_path: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> Iterator[Any]:
        """지정된 경로의 데이터를 청크 단위 제너레이터 스트림으로 읽어 반환한다.

        Args:
            source_path (str): 읽어올 데이터의 논리·물리 경로.
            batch_size (int, optional): 한 번에 yield할 최대 레코드 수. 1 이상의 정수여야 한다.

        Returns:
            Iterator[Any]: 청크 단위로 분할된 레코드 스트림 이터레이터.

        Raises:
            ReaderInitializationError: batch_size·경로 검증 또는 클라이언트 초기화 실패 시.
            DataReadStreamError: 스트림 판독·디코딩 중 오류가 발생한 경우.
        """
        # 1. batch_size(bool/float 차단)·경로 인메모리 선행 검증 후 클라이언트 지연 초기화 (Fail-Fast)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ReaderInitializationError(
                message=f"[{self.provider_name}] batch_size는 1 이상의 정수여야 합니다. (입력값: {batch_size!r})",
                provider_name=self.provider_name,
            )
        self._validate_source(source_path)
        self._ensure_client()

        # 2. 예외 래핑이 적용된 내부 스트림 제너레이터 반환
        return self._iter_wrapped_chunks(source_path, batch_size)

    @log_decorator()
    def read_dataframe(self, source_path: str) -> pd.DataFrame:
        """지정된 경로의 데이터를 단일 인메모리 DataFrame으로 일괄 판독한다.

        Args:
            source_path (str): 읽기 대상 물리 경로 또는 S3 Prefix.

        Returns:
            pd.DataFrame: 결합이 완료된 시계열 데이터프레임.

        Raises:
            ReaderInitializationError: source_path 사전 검증 실패 시.
            NotImplementedError: 하위 리더가 일괄 DataFrame 판독을 지원하지 않는 경우.
            DataReadStreamError: S3 I/O 또는 파일 디코딩 실패 시.
        """
        # 1. 경로 사전 검증 후 일괄 DataFrame 생성 훅 위임 (미사용 Boto3 클라이언트 강제 초기화 배제)
        self._validate_source(source_path)
        try:
            return self._generate_dataframe(source_path)
        except (AriaError, NotImplementedError):
            raise
        except Exception as exc:
            error_msg = f"[{self.__class__.__name__}] Bulk Dataframe 읽기 실패 - Path: {source_path}"
            self.logger.exception(error_msg)
            raise DataReadStreamError(
                message=error_msg,
                source_path=source_path,
                original_exception=exc,
            ) from exc

    def _ensure_client(self) -> Any:
        """물리 스토리지 클라이언트가 미초기화 상태이면 스레드 안전하게 지연 생성해 반환한다."""
        # 1. Fast Path 확인 후 Double-Checked Locking으로 지연 초기화
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                self._client = self._initialize_client()
            return self._client

    def _iter_wrapped_chunks(
        self,
        source_path: str,
        batch_size: int,
    ) -> Iterator[Any]:
        """하위 _generate_chunks 스트림 소비 중 발생하는 예외를 표준 예외로 정규화한다."""
        # 1. 청크 스트림 순회 및 AriaError 원형 보존·기타 예외 DataReadStreamError 래핑
        try:
            yield from self._generate_chunks(source_path, batch_size)
        except AriaError:
            raise
        except Exception as exc:
            error_msg = f"[{self.provider_name}] 데이터 스트림 런타임 오류 발생: {source_path}"
            self.logger.exception(error_msg)
            raise DataReadStreamError(
                message=error_msg,
                source_path=source_path,
                original_exception=exc,
            ) from exc

    @abstractmethod
    def _initialize_client(self) -> Any:
        """스토리지 접근용 물리 클라이언트를 지연 초기화한다."""

    @abstractmethod
    def _validate_source(self, source_path: str) -> None:
        """판독 대상 경로의 유효성을 사전 검증한다."""

    @abstractmethod
    def _generate_chunks(
        self,
        source_path: str,
        batch_size: int,
    ) -> Iterator[Any]:
        """물리 스토리지에서 데이터를 청크 단위로 읽어 순차 반환한다."""

    def _generate_dataframe(self, source_path: str) -> pd.DataFrame:
        """물리 스토리지 데이터를 일괄 DataFrame으로 반환한다."""
        raise NotImplementedError(
            f"{self.__class__.__name__}는 read_dataframe을 지원하지 않습니다."
        )
