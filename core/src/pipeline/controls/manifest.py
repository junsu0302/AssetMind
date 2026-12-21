"""Bronze·Silver·Gold 실행 결과 매니페스트(Manifest) 모델 및 S3 단일 PUT/GET 영속화 모듈."""

from __future__ import annotations

import datetime
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from botocore.exceptions import ClientError

from src.common.dates import parse_compact_date
from src.common.log import KST_TIMEZONE, LogManager
from src.common.s3 import (
    IOPolicyProtocol,
    S3CredentialsProtocol,
    create_boto3_s3_client,
    normalize_s3_prefix,
)
from src.exceptions import ConfigurationError, LoaderError, ReaderError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# Bronze 매니페스트 작업 상태 상수
MANIFEST_JOB_SUCCESS: str = "SUCCESS"  # 유효 레코드 1건 이상 수집·적재 완료 상태
MANIFEST_JOB_EMPTY: str = "EMPTY_MARKET"  # API 정상 응답이나 휴장 등으로 레코드 0건 상태
MANIFEST_JOB_FAILED: str = "FAILED"  # 외부 수집 또는 S3 적재 장애 실패 상태
VALID_MANIFEST_JOB_STATUSES: frozenset[str] = frozenset(  # Bronze 매니페스트 허용 작업 상태 집합
    {MANIFEST_JOB_SUCCESS, MANIFEST_JOB_EMPTY, MANIFEST_JOB_FAILED}
)

# Silver 매니페스트 실행 상태 상수
MANIFEST_SILVER_SUCCESS: str = "SUCCESS"  # Silver 도메인 원장 1건 이상 Upsert 완료 상태
MANIFEST_SILVER_EMPTY: str = "EMPTY_MARKET"  # 전 작업 휴장·공백으로 적재 대상 0건 정상 종료 상태
MANIFEST_SILVER_FAILED: str = "FAILED"  # 상류 차단·판독·변환·적재 장애 실패 상태
VALID_MANIFEST_SILVER_STATUSES: frozenset[str] = frozenset(  # Silver 매니페스트 허용 실행 상태 집합
    {MANIFEST_SILVER_SUCCESS, MANIFEST_SILVER_EMPTY, MANIFEST_SILVER_FAILED}
)

# Gold 매니페스트 실행 상태 상수
MANIFEST_GOLD_SUCCESS: str = "SUCCESS"  # Gold Feature Store 테이블 1건 이상 Upsert 완료 상태
MANIFEST_GOLD_EMPTY: str = "EMPTY_MARKET"  # 상류 전원 휴장·원천/산출 공백으로 적재 대상 0건 정상 종료 상태
MANIFEST_GOLD_FAILED: str = "FAILED"  # 상류 게이트 차단·판독·피처 조립·적재 장애 실패 상태
VALID_MANIFEST_GOLD_STATUSES: frozenset[str] = frozenset(  # Gold 매니페스트 허용 실행 상태 집합
    {MANIFEST_GOLD_SUCCESS, MANIFEST_GOLD_EMPTY, MANIFEST_GOLD_FAILED}
)


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
@dataclass(frozen=True)
class SourceBundleRecord:
    """소스 단위로 묶여 S3에 적재된 Bronze JSONL.zst 번들 메타데이터."""

    source_id: str
    provider: str
    s3_key: str
    job_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """소스 번들 메타데이터를 JSON 직렬화 가능한 딕셔너리로 변환한다.

        Returns:
            dict[str, Any]: 직렬화된 소스 번들 딕셔너리.
        """
        # 1. 불변 튜플을 JSON 배열(list)로 변환해 반환
        return {
            "source_id": self.source_id,
            "provider": self.provider,
            "s3_key": self.s3_key,
            "job_ids": list(self.job_ids),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SourceBundleRecord:
        """딕셔너리에서 SourceBundleRecord를 복원한다.

        Args:
            raw (dict[str, Any]): 역직렬화된 JSON 딕셔너리.

        Returns:
            SourceBundleRecord: 검증된 불변 소스 번들 레코드.
        """
        # 1. 필수 필드 추출 및 job_ids 튜플 정규화
        return cls(
            source_id=str(raw["source_id"]),
            provider=str(raw["provider"]),
            s3_key=str(raw["s3_key"]),
            job_ids=tuple(str(item) for item in raw.get("job_ids", ())),
        )


@dataclass(frozen=True)
class JobRunRecord:
    """단일 수집 작업(job_id)의 Bronze 실행 결과 레코드."""

    job_id: str
    source_id: str
    provider: str
    status: str
    record_count: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """단건 작업 실행 결과를 JSON 직렬화 가능한 딕셔너리로 변환한다.

        Returns:
            dict[str, Any]: 직렬화된 작업 실행 레코드.
        """
        # 1. 표준 스키마 키로 딕셔너리 조립
        return {
            "job_id": self.job_id,
            "source_id": self.source_id,
            "provider": self.provider,
            "status": self.status,
            "record_count": self.record_count,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> JobRunRecord:
        """딕셔너리에서 JobRunRecord를 복원한다.

        Args:
            raw (dict[str, Any]): 역직렬화된 JSON 딕셔너리.

        Returns:
            JobRunRecord: 검증된 불변 작업 실행 레코드.

        Raises:
            ValueError: 허용되지 않은 작업 상태 코드가 포함된 경우.
        """
        # 1. 작업 상태 화이트리스트 검증 후 불변 레코드 생성
        status = str(raw["status"])
        if status not in VALID_MANIFEST_JOB_STATUSES:
            raise ValueError(f"유효하지 않은 매니페스트 작업 상태입니다: {status!r}")
        raw_error = raw.get("error")
        return cls(
            job_id=str(raw["job_id"]),
            source_id=str(raw["source_id"]),
            provider=str(raw["provider"]),
            status=status,
            record_count=int(raw.get("record_count", 0)),
            error=str(raw_error) if raw_error is not None else None,
        )


@dataclass(frozen=True)
class BronzeRunManifest:
    """단일 Bronze 배치 실행의 소스 번들 및 작업별 성공·휴장·실패 매니페스트."""

    workflow_id: str
    execution_date: str
    extract_mode: str
    created_at: str
    sources: dict[str, SourceBundleRecord]
    jobs: dict[str, JobRunRecord]
    start_date: str | None = None
    end_date: str | None = None

    @property
    def failed_job_ids(self) -> list[str]:
        """장애 실패(FAILED) 상태인 작업 ID 목록을 정렬해 반환한다."""
        # 1. FAILED 상태 작업만 선별·정렬
        return sorted(
            job_id for job_id, record in self.jobs.items() if record.status == MANIFEST_JOB_FAILED
        )

    @property
    def empty_job_ids(self) -> list[str]:
        """정상 휴장·공백(EMPTY_MARKET) 상태인 작업 ID 목록을 정렬해 반환한다."""
        # 1. EMPTY_MARKET 상태 작업만 선별·정렬
        return sorted(
            job_id for job_id, record in self.jobs.items() if record.status == MANIFEST_JOB_EMPTY
        )

    def to_dict(self) -> dict[str, Any]:
        """매니페스트 전체를 JSON 직렬화 가능한 딕셔너리로 변환한다.

        Returns:
            dict[str, Any]: 집계 요약·소스 번들·작업 상태가 포함된 매니페스트 딕셔너리.
        """
        # 1. 상태별 건수 집계 및 중첩 레코드 직렬화
        success_count = sum(1 for r in self.jobs.values() if r.status == MANIFEST_JOB_SUCCESS)
        empty_count = sum(1 for r in self.jobs.values() if r.status == MANIFEST_JOB_EMPTY)
        failed_count = sum(1 for r in self.jobs.values() if r.status == MANIFEST_JOB_FAILED)
        return {
            "workflow_id": self.workflow_id,
            "execution_date": self.execution_date,
            "extract_mode": self.extract_mode,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "created_at": self.created_at,
            "summary": {
                "total_jobs": len(self.jobs),
                "success_jobs": success_count,
                "empty_jobs": empty_count,
                "failed_jobs": failed_count,
            },
            "sources": {sid: rec.to_dict() for sid, rec in self.sources.items()},
            "jobs": {jid: rec.to_dict() for jid, rec in self.jobs.items()},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BronzeRunManifest:
        """JSON 딕셔너리로부터 BronzeRunManifest 인스턴스를 역직렬화한다.

        Args:
            raw (dict[str, Any]): 파싱된 JSON 매니페스트 딕셔너리.

        Returns:
            BronzeRunManifest: 복원된 불변 매니페스트 객체.
        """
        # 1. 소스 번들·작업 레코드 하위 매핑 복원 후 최상위 매니페스트 조립
        raw_sources = raw.get("sources") or {}
        raw_jobs = raw.get("jobs") or {}
        return cls(
            workflow_id=str(raw["workflow_id"]),
            execution_date=str(raw["execution_date"]),
            extract_mode=str(raw["extract_mode"]),
            start_date=str(raw["start_date"]) if raw.get("start_date") else None,
            end_date=str(raw["end_date"]) if raw.get("end_date") else None,
            created_at=str(raw.get("created_at") or datetime.datetime.now(KST_TIMEZONE).isoformat()),
            sources={sid: SourceBundleRecord.from_dict(rec) for sid, rec in raw_sources.items()},
            jobs={jid: JobRunRecord.from_dict(rec) for jid, rec in raw_jobs.items()},
        )


@dataclass(frozen=True)
class SilverRunManifest:
    """단일 Silver 배치 실행의 도메인별 적재 건수·품질 경고·실패 상태 매니페스트."""

    workflow_id: str
    market: str
    execution_date: str
    status: str
    created_at: str
    loaded_tables: dict[str, int]
    invalid_quality_rows: int = 0
    max_trade_date: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        """인스턴스 생성 시 Silver 매니페스트 상태 화이트리스트 불변식을 검증한다.

        Raises:
            ValueError: ``status``가 ``VALID_MANIFEST_SILVER_STATUSES``에 속하지 않는 경우.
        """
        # 1. 직접 생성·역직렬화 경로 모두에서 오염된 상태 코드 저장 차단
        if self.status not in VALID_MANIFEST_SILVER_STATUSES:
            raise ValueError(f"유효하지 않은 Silver 매니페스트 상태입니다: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        """Silver 매니페스트 전체를 JSON 직렬화 가능한 딕셔너리로 변환한다.

        Returns:
            dict[str, Any]: 도메인별 적재 건수·품질 경고·최신 거래일이 포함된 매니페스트 딕셔너리.
        """
        # 1. 표준 스키마 키로 딕셔너리 조립 및 loaded_tables 복사본 직렬화
        return {
            "workflow_id": self.workflow_id,
            "market": self.market,
            "execution_date": self.execution_date,
            "status": self.status,
            "created_at": self.created_at,
            "loaded_tables": dict(self.loaded_tables),
            "invalid_quality_rows": self.invalid_quality_rows,
            "max_trade_date": self.max_trade_date,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SilverRunManifest:
        """JSON 딕셔너리로부터 SilverRunManifest 인스턴스를 역직렬화한다.

        Args:
            raw (dict[str, Any]): 파싱된 JSON 매니페스트 딕셔너리.

        Returns:
            SilverRunManifest: 상태 불변식 검증이 완료된 불변 Silver 매니페스트 객체.

        Raises:
            TypeError: ``loaded_tables``가 딕셔너리 형식이 아닌 경우.
            ValueError: 허용되지 않은 Silver 매니페스트 상태가 포함된 경우(``__post_init__`` 검증).
        """
        # 1. loaded_tables 매핑 형식 검증 및 필드 정규화 후 불변 인스턴스 생성(__post_init__에서 상태 검증)
        loaded_tables = _parse_manifest_mapping(
            raw,
            "loaded_tables",
            layer_label="Silver",
            value_caster=int,
        )

        raw_max_trade_date = raw.get("max_trade_date")
        raw_error = raw.get("error")
        return cls(
            workflow_id=str(raw["workflow_id"]),
            market=str(raw["market"]),
            execution_date=str(raw["execution_date"]),
            status=str(raw["status"]),
            created_at=str(raw.get("created_at") or datetime.datetime.now(KST_TIMEZONE).isoformat()),
            loaded_tables=loaded_tables,
            invalid_quality_rows=int(raw.get("invalid_quality_rows", 0)),
            max_trade_date=str(raw_max_trade_date) if raw_max_trade_date is not None else None,
            start_date=str(raw["start_date"]) if raw.get("start_date") else None,
            end_date=str(raw["end_date"]) if raw.get("end_date") else None,
            error=str(raw_error) if raw_error is not None else None,
        )


@dataclass(frozen=True)
class GoldRunManifest:
    """단일 Gold Feature Store 배치 실행의 테이블별 적재 건수·상류 계보·실패 상태 매니페스트."""

    workflow_id: str
    execution_date: str
    status: str
    created_at: str
    loaded_tables: dict[str, int]
    evaluated_days: int = 0
    upstream_manifests: dict[str, str] = field(default_factory=dict)
    start_date: str | None = None
    end_date: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        """인스턴스 생성 시 Gold 매니페스트 상태 화이트리스트 불변식을 검증한다.

        Raises:
            ValueError: ``status``가 ``VALID_MANIFEST_GOLD_STATUSES``에 속하지 않는 경우.
        """
        # 1. 직접 생성·역직렬화 경로 모두에서 오염된 상태 코드 저장 차단
        if self.status not in VALID_MANIFEST_GOLD_STATUSES:
            raise ValueError(f"유효하지 않은 Gold 매니페스트 상태입니다: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        """Gold 매니페스트 전체를 JSON 직렬화 가능한 딕셔너리로 변환한다.

        Returns:
            dict[str, Any]: 테이블별 적재 건수·평가 일수·상류 매니페스트 계보가 포함된 딕셔너리.
        """
        # 1. 표준 스키마 키로 딕셔너리 조립 및 가변 매핑 필드 방어 복사
        return {
            "workflow_id": self.workflow_id,
            "execution_date": self.execution_date,
            "status": self.status,
            "created_at": self.created_at,
            "loaded_tables": dict(self.loaded_tables),
            "evaluated_days": self.evaluated_days,
            "upstream_manifests": dict(self.upstream_manifests),
            "start_date": self.start_date,
            "end_date": self.end_date,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GoldRunManifest:
        """JSON 딕셔너리로부터 GoldRunManifest 인스턴스를 역직렬화한다.

        Args:
            raw (dict[str, Any]): 파싱된 JSON 매니페스트 딕셔너리.

        Returns:
            GoldRunManifest: 상태 불변식 검증이 완료된 불변 Gold 매니페스트 객체.

        Raises:
            TypeError: ``loaded_tables`` 또는 ``upstream_manifests``가 딕셔너리 형식이 아닌 경우.
            ValueError: 허용되지 않은 Gold 매니페스트 상태가 포함된 경우(``__post_init__`` 검증).
        """
        # 1. loaded_tables·upstream_manifests 매핑 형식 검증 및 필드 정규화 후 불변 인스턴스 생성
        loaded_tables = _parse_manifest_mapping(
            raw,
            "loaded_tables",
            layer_label="Gold",
            value_caster=int,
        )
        upstream_manifests = _parse_manifest_mapping(
            raw,
            "upstream_manifests",
            layer_label="Gold",
            value_caster=str,
        )
        raw_error = raw.get("error")
        return cls(
            workflow_id=str(raw["workflow_id"]),
            execution_date=str(raw["execution_date"]),
            status=str(raw["status"]),
            created_at=str(raw.get("created_at") or datetime.datetime.now(KST_TIMEZONE).isoformat()),
            loaded_tables=loaded_tables,
            evaluated_days=int(raw.get("evaluated_days", 0)),
            upstream_manifests=upstream_manifests,
            start_date=str(raw["start_date"]) if raw.get("start_date") else None,
            end_date=str(raw["end_date"]) if raw.get("end_date") else None,
            error=str(raw_error) if raw_error is not None else None,
        )


class S3ManifestStore:
    """S3 Bronze·Silver·Gold 버킷에 실행 매니페스트 JSON을 단일 PUT/GET으로 영속화하는 저장소.

    Attributes:
        _bucket_name (str): 매니페스트를 저장할 대상 S3 버킷명.
        _prefix (str): 데이터셋 루트 S3 프리픽스.
        _region (str): AWS S3 리전명.
    """

    def __init__(
        self,
        bucket_name: str,
        region: str,
        prefix: str,
        s3_settings: S3CredentialsProtocol,
        io_policy: IOPolicyProtocol | None = None,
    ) -> None:
        """S3ManifestStore 인스턴스를 초기화한다.

        Args:
            bucket_name (str): 대상 S3 버킷명.
            region (str): AWS S3 리전명.
            prefix (str): 대상 데이터셋 루트 프리픽스.
            s3_settings (S3CredentialsProtocol): S3/MinIO 자격증명·엔드포인트 설정.
            io_policy (IOPolicyProtocol | None, optional): S3 타임아웃·재시도 정책.
        """
        # 1. 불변 스토리지 설정 및 스레드 안전 지연 클라이언트 슬롯 초기화
        self._bucket_name = bucket_name
        self._region = region
        self._prefix = normalize_s3_prefix(prefix, allow_empty=True)
        self._s3_settings = s3_settings
        self._io_policy = io_policy
        self._client_lock = threading.Lock()
        self._boto3_client: Any = None
        self._logger = LogManager.get_logger(self.__class__.__name__)

    @property
    def prefix(self) -> str:
        """정규화된 매니페스트 데이터셋 루트 S3 프리픽스를 반환한다."""
        # 1. 초기화 시 정규화된 불변 프리픽스 반환
        return self._prefix

    def save_manifest(self, manifest: BronzeRunManifest) -> str:
        """Bronze 매니페스트를 결정론적 S3 키에 단일 원자적 PUT으로 저장하고 키를 반환한다.

        Args:
            manifest (BronzeRunManifest): 영속화할 Bronze 실행 매니페스트.

        Returns:
            str: 저장이 완료된 S3 오브젝트 키.

        Raises:
            ConfigurationError: S3 클라이언트 초기화 설정·자격증명 오류가 발생한 경우.
            LoaderError: S3 PUT 업로드 또는 JSON 직렬화에 실패한 경우.
        """
        # 1. 결정론적 Bronze 매니페스트 키 산출 후 공용 JSON PUT 헬퍼 위임
        manifest_key = build_bronze_manifest_key(
            self._prefix,
            manifest.workflow_id,
            manifest.execution_date,
            start_date=manifest.start_date,
            end_date=manifest.end_date,
        )
        return self._put_manifest_json(manifest_key, manifest.to_dict(), layer_label="Bronze")

    def load_manifest(
        self,
        workflow_id: str,
        execution_date: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> BronzeRunManifest | None:
        """지정된 워크플로우·실행일(또는 백필 구간)의 Bronze 매니페스트를 S3에서 로드한다.

        Args:
            workflow_id (str): 상류 Bronze 워크플로우 식별자.
            execution_date (str): 기준 실행일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            BronzeRunManifest | None: 매니페스트가 존재하면 역직렬화된 객체, 미존재(NoSuchKey)면 None.

        Raises:
            ConfigurationError: S3 클라이언트 초기화 설정·자격증명 오류가 발생한 경우.
            ReaderError: S3 접근 장애 또는 매니페스트 JSON 손상 시.
        """
        # 1. 결정론적 Bronze 키 조회 및 공용 모델 역직렬화 헬퍼 위임
        manifest_key = build_bronze_manifest_key(
            self._prefix,
            workflow_id,
            execution_date,
            start_date=start_date,
            end_date=end_date,
        )
        return self._load_manifest_model(
            manifest_key,
            layer_label="Bronze",
            parser=BronzeRunManifest.from_dict,
        )

    def save_silver_manifest(self, manifest: SilverRunManifest) -> str:
        """Silver 매니페스트를 결정론적 S3 키에 단일 원자적 PUT으로 저장하고 키를 반환한다.

        Args:
            manifest (SilverRunManifest): 영속화할 Silver 실행 매니페스트.

        Returns:
            str: 저장이 완료된 S3 오브젝트 키.

        Raises:
            ConfigurationError: S3 클라이언트 초기화 설정·자격증명 오류가 발생한 경우.
            LoaderError: S3 PUT 업로드 또는 JSON 직렬화에 실패한 경우.
        """
        # 1. 결정론적 Silver 매니페스트 키 산출 후 공용 JSON PUT 헬퍼 위임
        manifest_key = build_silver_manifest_key(
            self._prefix,
            manifest.workflow_id,
            manifest.execution_date,
            start_date=manifest.start_date,
            end_date=manifest.end_date,
        )
        return self._put_manifest_json(manifest_key, manifest.to_dict(), layer_label="Silver")

    def load_silver_manifest(
        self,
        workflow_id: str,
        execution_date: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> SilverRunManifest | None:
        """지정된 워크플로우·실행일(또는 백필 구간)의 Silver 매니페스트를 S3에서 로드한다.

        Args:
            workflow_id (str): 상류 Silver 워크플로우 식별자.
            execution_date (str): 기준 실행일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            SilverRunManifest | None: 매니페스트가 존재하면 역직렬화된 객체, 미존재(NoSuchKey)면 None.

        Raises:
            ConfigurationError: S3 클라이언트 초기화 설정·자격증명 오류가 발생한 경우.
            ReaderError: S3 접근 장애 또는 매니페스트 JSON 손상 시.
        """
        # 1. 결정론적 Silver 키 조회 및 공용 모델 역직렬화 헬퍼 위임
        manifest_key = build_silver_manifest_key(
            self._prefix,
            workflow_id,
            execution_date,
            start_date=start_date,
            end_date=end_date,
        )
        return self._load_manifest_model(
            manifest_key,
            layer_label="Silver",
            parser=SilverRunManifest.from_dict,
        )

    def save_gold_manifest(self, manifest: GoldRunManifest) -> str:
        """Gold 매니페스트를 결정론적 S3 키에 단일 원자적 PUT으로 저장하고 키를 반환한다.

        Args:
            manifest (GoldRunManifest): 영속화할 Gold 실행 매니페스트.

        Returns:
            str: 저장이 완료된 S3 오브젝트 키.

        Raises:
            ConfigurationError: S3 클라이언트 초기화 설정·자격증명 오류가 발생한 경우.
            LoaderError: S3 PUT 업로드 또는 JSON 직렬화에 실패한 경우.
        """
        # 1. 결정론적 Gold 매니페스트 키 산출 후 공용 JSON PUT 헬퍼 위임
        manifest_key = build_gold_manifest_key(
            self._prefix,
            manifest.workflow_id,
            manifest.execution_date,
            start_date=manifest.start_date,
            end_date=manifest.end_date,
        )
        return self._put_manifest_json(manifest_key, manifest.to_dict(), layer_label="Gold")

    def load_gold_manifest(
        self,
        workflow_id: str,
        execution_date: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> GoldRunManifest | None:
        """지정된 워크플로우·실행일(또는 백필 구간)의 Gold 매니페스트를 S3에서 로드한다.

        Args:
            workflow_id (str): Gold 워크플로우 식별자.
            execution_date (str): 기준 실행일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            GoldRunManifest | None: 매니페스트가 존재하면 역직렬화된 객체, 미존재(NoSuchKey)면 None.

        Raises:
            ConfigurationError: S3 클라이언트 초기화 설정·자격증명 오류가 발생한 경우.
            ReaderError: S3 접근 장애 또는 매니페스트 JSON 손상 시.
        """
        # 1. 결정론적 Gold 키 조회 및 공용 모델 역직렬화 헬퍼 위임
        manifest_key = build_gold_manifest_key(
            self._prefix,
            workflow_id,
            execution_date,
            start_date=start_date,
            end_date=end_date,
        )
        return self._load_manifest_model(
            manifest_key,
            layer_label="Gold",
            parser=GoldRunManifest.from_dict,
        )

    def _load_manifest_model[T](
        self,
        manifest_key: str,
        *,
        layer_label: str,
        parser: Callable[[dict[str, Any]], T],
    ) -> T | None:
        """지정된 S3 키의 매니페스트 JSON을 조회해 대상 모델로 역직렬화한다."""
        # 1. 공용 JSON GET 조회 후 미존재(None) 조기 반환 및 역직렬화 오류 래핑
        parsed = self._get_manifest_json(manifest_key, layer_label=layer_label)
        if parsed is None:
            return None
        try:
            return parser(parsed)
        except Exception as exc:
            raise ReaderError(
                message=f"{layer_label} 매니페스트 역직렬화 실패 ({manifest_key}): {exc}",
                details={"bucket_name": self._bucket_name, "s3_key": manifest_key},
                original_exception=exc,
                should_retry=False,
            ) from exc

    def _put_manifest_json(
        self,
        manifest_key: str,
        payload: dict[str, Any],
        *,
        layer_label: str,
    ) -> str:
        """매니페스트 딕셔너리를 UTF-8 JSON으로 직렬화해 지정된 S3 키에 단일 PUT 저장한다."""
        # 1. UTF-8 JSON 인코딩 및 S3 PutObject 실행 (ConfigurationError는 원형 재전파)
        try:
            payload_bytes = json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")
            self._ensure_client().put_object(
                Bucket=self._bucket_name,
                Key=manifest_key,
                Body=payload_bytes,
                ContentType="application/json",
            )
            self._logger.info(
                f"{layer_label} 매니페스트 저장 완료: s3://{self._bucket_name}/{manifest_key}"
            )
            return manifest_key
        except ConfigurationError:
            raise
        except Exception as exc:
            raise LoaderError(
                message=f"{layer_label} 매니페스트 S3 저장 실패 ({manifest_key}): {exc}",
                details={"bucket_name": self._bucket_name, "s3_key": manifest_key},
                original_exception=exc,
                should_retry=True,
            ) from exc

    def _get_manifest_json(
        self,
        manifest_key: str,
        *,
        layer_label: str,
    ) -> dict[str, Any] | None:
        """지정된 S3 키에서 매니페스트 JSON 객체를 조회하고 미존재 시 None을 반환한다."""
        # 1. S3 GetObject 실행 및 루트 JSON 딕셔너리 파싱 (NoSuchKey/404는 None 반환)
        try:
            response = self._ensure_client().get_object(
                Bucket=self._bucket_name,
                Key=manifest_key,
            )
            body = response["Body"]
            try:
                raw_bytes = body.read()
            finally:
                body.close()
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise TypeError("매니페스트 루트는 JSON 객체여야 합니다.")
            return parsed
        except ConfigurationError:
            raise
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code in ("NoSuchKey", "404", "NotFound"):
                return None
            raise ReaderError(
                message=f"{layer_label} 매니페스트 S3 조회 실패 ({manifest_key}, Code: {error_code})",
                details={"bucket_name": self._bucket_name, "s3_key": manifest_key},
                original_exception=exc,
                should_retry=True,
            ) from exc
        except Exception as exc:
            raise ReaderError(
                message=f"{layer_label} 매니페스트 역직렬화 실패 ({manifest_key}): {exc}",
                details={"bucket_name": self._bucket_name, "s3_key": manifest_key},
                original_exception=exc,
                should_retry=False,
            ) from exc

    def _ensure_client(self) -> Any:
        """매니페스트 입출력 시점에 Boto3 S3 클라이언트를 스레드 안전하게 지연 생성한다."""
        # 1. Fast Path 확인 후 Double-Checked Locking으로 클라이언트 초기화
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


def build_bronze_manifest_key(
    prefix: str,
    workflow_id: str,
    execution_date: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Bronze 워크플로우와 실행일(또는 백필 구간)로부터 결정론적 매니페스트 S3 키를 생성한다.

    Args:
        prefix (str): Bronze 루트 S3 프리픽스.
        workflow_id (str): 대상 Bronze 워크플로우 식별자.
        execution_date (str): 기준 실행일 (YYYYMMDD).
        start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
        end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

    Returns:
        str: 정규화된 Bronze 매니페스트 S3 오브젝트 키.

    Raises:
        ValueError: workflow_id가 공백이거나 슬래시('/')를 포함했거나, 실행일·구간 날짜 형식이 잘못되었거나,
            start_date/end_date 중 한쪽만 지정되었거나, start_date가 end_date보다 늦은 경우.
    """
    # 1. 공용 매니페스트 키 빌더에 위임
    return _build_manifest_key(
        prefix,
        workflow_id,
        execution_date,
        start_date=start_date,
        end_date=end_date,
    )


def build_silver_manifest_key(
    prefix: str,
    workflow_id: str,
    execution_date: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Silver 워크플로우와 실행일(또는 백필 구간)로부터 결정론적 매니페스트 S3 키를 생성한다.

    Args:
        prefix (str): Silver 루트 S3 프리픽스.
        workflow_id (str): 대상 Silver 워크플로우 식별자.
        execution_date (str): 기준 실행일 (YYYYMMDD).
        start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
        end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

    Returns:
        str: 정규화된 Silver 매니페스트 S3 오브젝트 키.

    Raises:
        ValueError: workflow_id가 공백이거나 슬래시('/')를 포함했거나, 실행일·구간 날짜 형식이 잘못되었거나,
            start_date/end_date 중 한쪽만 지정되었거나, start_date가 end_date보다 늦은 경우.
    """
    # 1. 공용 매니페스트 키 빌더에 위임
    return _build_manifest_key(
        prefix,
        workflow_id,
        execution_date,
        start_date=start_date,
        end_date=end_date,
    )


def build_gold_manifest_key(
    prefix: str,
    workflow_id: str,
    execution_date: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Gold 워크플로우와 실행일(또는 백필 구간)로부터 결정론적 매니페스트 S3 키를 생성한다.

    Args:
        prefix (str): Gold 루트 S3 프리픽스.
        workflow_id (str): 대상 Gold 워크플로우 식별자.
        execution_date (str): 기준 실행일 (YYYYMMDD).
        start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
        end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

    Returns:
        str: 정규화된 Gold 매니페스트 S3 오브젝트 키.

    Raises:
        ValueError: workflow_id가 공백이거나 슬래시('/')를 포함했거나, 실행일·구간 날짜 형식이 잘못되었거나,
            start_date/end_date 중 한쪽만 지정되었거나, start_date가 end_date보다 늦은 경우.
    """
    # 1. 공용 매니페스트 키 빌더에 위임
    return _build_manifest_key(
        prefix,
        workflow_id,
        execution_date,
        start_date=start_date,
        end_date=end_date,
    )


def count_extracted_records(payload: Any) -> int:
    """수집된 원천 페이로드(KIS/FRED/ECOS/UPBIT)의 실제 시계열 레코드 건수를 산출한다.

    Args:
        payload (Any): ``ExtractedDTO.data`` 원천 응답 객체.

    Returns:
        int: 유효 시계열 관측치 건수(비어 있거나 빈 딕셔너리 원소뿐이면 0).
    """
    # 1. 최상위 배열(UPBIT 등)은 비공백 레코드 수 반환
    if isinstance(payload, list):
        return _count_non_empty_items(payload)
    if not isinstance(payload, dict):
        return 0

    # 2. KIS(output2·output), FRED(observations) 표준 시계열 배열의 비공백 레코드 수 집계
    for key in ("output2", "output", "observations"):
        series = payload.get(key)
        if isinstance(series, list):
            return _count_non_empty_items(series)

    # 3. ECOS(StatisticSearch 등 임의 루트 서비스 키 하위의 row 배열) 비공백 레코드 수 집계
    for value in payload.values():
        if isinstance(value, dict) and isinstance(value.get("row"), list):
            return _count_non_empty_items(value["row"])

    return 0


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _parse_manifest_mapping[V](
    raw: dict[str, Any],
    field_name: str,
    *,
    layer_label: str,
    value_caster: Callable[[Any], V],
) -> dict[str, V]:
    """매니페스트 JSON 딕셔너리에서 매핑 필드의 타입을 검증하고 방어 복사·변환한다."""
    # 1. 누락·None은 빈 딕셔너리로 정규화하고 비-dict 입력은 TypeError로 차단
    raw_mapping = raw.get(field_name)
    if raw_mapping is None:
        return {}
    if not isinstance(raw_mapping, dict):
        raise TypeError(f"{layer_label} 매니페스트의 {field_name}는 JSON 객체여야 합니다.")
    return {str(key): value_caster(value) for key, value in raw_mapping.items()}


def _build_manifest_key(
    prefix: str,
    workflow_id: str,
    execution_date: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """프리픽스·워크플로우·기준일(또는 구간)로부터 결정론적 매니페스트 S3 키를 조립한다."""
    # 1. 프리픽스·워크플로우 검증 및 기준일·구간 백필 쌍/순서 검증
    clean_prefix = normalize_s3_prefix(prefix, allow_empty=True)
    if not isinstance(workflow_id, str) or not workflow_id.strip() or "/" in workflow_id:
        raise ValueError(
            f"workflow_id는 슬래시('/') 없는 비공백 문자열이어야 합니다: {workflow_id!r}"
        )
    clean_wf = workflow_id.strip().lower()
    exec_dt = parse_compact_date(execution_date, field_name="execution_date")
    if (start_date is not None) != (end_date is not None):
        raise ValueError(
            f"매니페스트 구간 키는 start_date와 end_date를 함께 지정해야 합니다 "
            f"(start_date={start_date!r}, end_date={end_date!r})."
        )

    # 2. 일배치/구간 백필 파일명 분기 및 최종 S3 오브젝트 키 반환
    if start_date is not None and end_date is not None:
        start_dt = parse_compact_date(start_date, field_name="start_date")
        end_dt = parse_compact_date(end_date, field_name="end_date")
        if start_dt > end_dt:
            raise ValueError(
                f"매니페스트 구간 시작일({start_dt:%Y%m%d})이 종료일({end_dt:%Y%m%d})보다 늦습니다."
            )
        filename = f"manifest_{start_dt:%Y%m%d}_{end_dt:%Y%m%d}.json"
    else:
        filename = "manifest.json"

    base_path = f"_manifests/workflow={clean_wf}/date={exec_dt:%Y%m%d}/{filename}"
    return f"{clean_prefix}/{base_path}" if clean_prefix else base_path


def _count_non_empty_items(items: list[Any]) -> int:
    """시계열 리스트에서 빈 딕셔너리({}) 플레이스홀더를 제외한 유효 원소 건수를 센다."""
    # 1. KIS 휴장 시 반환되는 [{}] 같은 빈 딕셔너리 원소 제외 후 유효 건수 집계
    return sum(1 for item in items if not isinstance(item, dict) or bool(item))
