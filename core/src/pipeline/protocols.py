"""파이프라인 레이어가 소비하는 하위 서비스들의 경량 구조적 계약(Protocol)을 정의한다."""

from __future__ import annotations

import datetime
from collections.abc import Iterator
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from src.common.dtos import ExtractedDTO

if TYPE_CHECKING:
    import pandas as pd

    from src.pipeline.manifest import BronzeRunManifest

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_TDto_contra = TypeVar(  # 적재 서비스가 소비하는 반공변(Contravariant) DTO 타입 변수
    "_TDto_contra", contravariant=True
)


# ==============================================================================
# Public API Protocols
# ==============================================================================
class ExtractorServiceProtocol(Protocol):
    """Bronze 파이프라인이 의존하는 외부 API 수집 서비스의 구조적 계약 프로토콜."""

    async def __aenter__(self) -> Any:
        """비동기 컨텍스트 진입 시 HTTP 세션 등 수집 리소스를 준비한다."""
        ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """비동기 컨텍스트 종료 시 수집 리소스를 안전하게 해제한다."""
        ...

    async def extract_job(
        self,
        job_id: str,
        override_params: dict[str, Any] | None = None,
    ) -> ExtractedDTO:
        """단일 수집 작업을 실행하고 표준 ExtractedDTO를 반환한다.

        Args:
            job_id (str): 실행할 수집 작업 고유 식별자.
            override_params (dict[str, Any] | None, optional): 런타임 덮어쓰기 파라미터.

        Returns:
            ExtractedDTO: 원천 데이터와 표준 메타데이터가 담긴 수집 결과 DTO.
        """
        ...

    def log_batch_summary(self) -> None:
        """누적된 수집 배치 성공·실패 요약 리포트를 출력하고 카운터를 초기화한다."""
        ...


class LoaderServiceProtocol(Protocol[_TDto_contra]):
    """Bronze·Silver·Gold 파이프라인이 의존하는 스토리지 적재 서비스의 구조적 계약 프로토콜."""

    def execute_load(self, dto: _TDto_contra) -> bool:
        """전달받은 도메인 DTO를 타겟 스토리지에 적재한다.

        Args:
            dto (_TDto_contra): 적재 대상 데이터 및 메타데이터 전송 객체.

        Returns:
            bool: 물리적 적재 성공 여부.
        """
        ...

    def resolve_target_key(self, dto: _TDto_contra) -> str:
        """전달받은 DTO가 적재되는 S3 오브젝트 키(또는 프리픽스)를 반환한다.

        Args:
            dto (_TDto_contra): 적재 대상 데이터 및 메타데이터 전송 객체.

        Returns:
            str: 버킷명을 제외한 S3 오브젝트 키 또는 프리픽스.
        """
        ...

    def log_batch_summary(self) -> None:
        """누적된 적재 배치 성공·실패 및 타겟 경로 요약 리포트를 출력한다."""
        ...


class ManifestStoreProtocol(Protocol):
    """Bronze 실행 매니페스트의 영속화 및 조회 계약 프로토콜."""

    def save_manifest(self, manifest: BronzeRunManifest) -> str:
        """Bronze 실행 매니페스트를 저장하고 저장된 키를 반환한다.

        Args:
            manifest (BronzeRunManifest): 영속화할 실행 매니페스트 객체.

        Returns:
            str: 저장된 매니페스트 오브젝트 키.
        """
        ...

    def load_manifest(
        self,
        workflow_id: str,
        execution_date: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> BronzeRunManifest | None:
        """상류 Bronze 워크플로우의 실행 매니페스트를 조회한다.

        Args:
            workflow_id (str): 상류 Bronze 워크플로우 식별자.
            execution_date (str): 기준 실행일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            BronzeRunManifest | None: 존재 시 매니페스트 객체, 미존재 시 None.
        """
        ...


class ReaderServiceProtocol(Protocol):
    """Silver·Gold 파이프라인이 의존하는 스토리지 스트리밍·범위 판독 서비스 프로토콜."""

    def read_stream(
        self,
        job_id: str,
        execution_date: str,
        source_layer: str,
        batch_size: int = ...,
        provider: str | None = None,
        source: str | None = None,
    ) -> Iterator[Any]:
        """지정된 작업·기준일·소스 레이어 파티션의 스트리밍 이터레이터를 반환한다.

        Args:
            job_id (str): 판독할 작업 또는 소스 식별자.
            execution_date (str): 파티션 기준일 (YYYYMMDD).
            source_layer (str): 논리 데이터셋 키 (예: "bronze", "silver").
            batch_size (int, optional): 청크당 최대 레코드 수.
            provider (str | None, optional): Bronze 파티션 경로용 공급자 식별자.
            source (str | None, optional): Bronze 소스 묶음 파티션용 소스 식별자.

        Returns:
            Iterator[Any]: 청크 단위 원천 데이터 이터레이터.
        """
        ...

    def read_object_stream(
        self,
        s3_key: str,
        source_layer: str,
        *,
        label: str = "",
        batch_size: int = ...,
    ) -> Iterator[Any]:
        """Manifest 등으로 확정된 단일 S3 오브젝트 키를 스트리밍 판독한다.

        Args:
            s3_key (str): 판독할 S3 오브젝트 키.
            source_layer (str): 논리 데이터셋 키 (예: "bronze").
            label (str, optional): 리포트 집계용 식별자.
            batch_size (int, optional): 청크당 최대 레코드 수.

        Returns:
            Iterator[Any]: 청크 단위 원천 데이터 이터레이터.
        """
        ...

    def read_date_range(
        self,
        subpath: str,
        start_date: datetime.date,
        end_date: datetime.date,
        *,
        source_layer: str = "silver",
        date_col: str = "trade_date",
    ) -> pd.DataFrame:
        """월별 파티션 프루닝과 날짜 조건 필터로 지정 구간의 Parquet DataFrame을 일괄 판독한다.

        Args:
            subpath (str): 데이터셋 루트 프리픽스 하위의 논리 테이블 경로.
            start_date (datetime.date): 조회 시작일(포함).
            end_date (datetime.date): 조회 종료일(포함).
            source_layer (str, optional): 논리 데이터셋 키. 기본값 "silver".
            date_col (str, optional): 날짜 필터 기준 컬럼명. 기본값 "trade_date".

        Returns:
            pd.DataFrame: 지정 구간의 행이 결합된 DataFrame(데이터 부재 시 빈 DataFrame).
        """
        ...

    def log_batch_summary(self) -> None:
        """누적된 판독 성공·공백·실패 요약 리포트를 출력하고 카운터를 초기화한다."""
        ...


class TransformerServiceProtocol(Protocol):
    """Silver 파이프라인이 의존하는 스키마 정규화 변환 서비스의 구조적 계약 프로토콜."""

    def transform_stream(
        self,
        job_id: str,
        data_stream: Iterator[list[Any] | pd.DataFrame],
    ) -> Iterator[pd.DataFrame]:
        """원천 데이터 스트림을 순회하며 스키마 정규화된 DataFrame 청크를 생성한다.

        Args:
            job_id (str): 변환 대상 작업 고유 식별자.
            data_stream (Iterator[list[Any] | pd.DataFrame]): 원천 데이터 청크 스트림.

        Returns:
            Iterator[pd.DataFrame]: 스키마 정규화가 완료된 DataFrame 청크 이터레이터.
        """
        ...

    def log_batch_summary(self) -> None:
        """누적된 변환 성공·공백·실패 요약 리포트를 출력하고 카운터를 초기화한다."""
        ...


class PreprocessorServiceProtocol(Protocol):
    """Gold 파이프라인이 의존하는 다형성 전처리 오케스트레이션 서비스의 구조적 계약 프로토콜."""

    def execute_preprocessing_job(self, market_data: pd.DataFrame) -> dict[str, Any]:
        """룩백 시계열 매트릭스에 전처리 파이프라인을 적용해 산출물 딕셔너리를 반환한다.

        Args:
            market_data (pd.DataFrame): 시간순 정렬된 시계열 가격 데이터프레임.

        Returns:
            dict[str, Any]: 정제 버킷(bucket_*) 및 통계 진단 마스크 딕셔너리.
        """
        ...

    def log_preprocessing_summary(self) -> None:
        """최근 완료된 전처리 단계별 요약 메트릭 리포트를 출력한다."""
        ...
