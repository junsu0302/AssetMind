"""Bronze 레이어(외부 API 수집 → 소스 단위 JSONL.zst 묶음 적재 → 실행 매니페스트 기록) 오케스트레이터."""

from __future__ import annotations

import asyncio
import datetime
from collections import defaultdict
from collections.abc import Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import (
    EXTRACT_MODE_RANGE,
    EXTRACT_MODE_TODAY,
    ExtractedDTO,
    ResolvedJobSpec,
    normalize_extract_mode,
)
from src.common.log import KST_TIMEZONE
from src.config.schemas.pipeline import BronzeWorkflowConfig
from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError, LoaderError
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY_JOBS,
    STATUS_FAIL_LOAD,
    STATUS_SUCCESS,
    STATUS_SYSTEM_ERROR,
    WEEKDAY_NAMES,
    AbstractPipeline,
    parse_date_range,
    parse_execution_date,
)
from src.pipeline.controls.manifest import (
    MANIFEST_JOB_EMPTY,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    BronzeRunManifest,
    JobRunRecord,
    SourceBundleRecord,
    count_extracted_records,
)

if TYPE_CHECKING:
    from src.extractor.extractor_service import ExtractorService
    from src.loader.loader_service import LoaderService
    from src.pipeline.controls.manifest import S3ManifestStore

# ==============================================================================
# Constants & Configuration
# ==============================================================================
STATUS_FAIL_EXTRACT: str = "FAIL_EXTRACT"  # 수집 단계 실패 상태 코드


# ==============================================================================
# Public API Classes
# ==============================================================================
class BronzePipeline(AbstractPipeline):
    """외부 API 수집 결과를 소스 단위 JSONL.zst로 묶어 S3에 적재하고 매니페스트를 기록하는 파이프라인.

    Attributes:
        _workflow_config (BronzeWorkflowConfig): Bronze 워크플로우 정책(concurrency, min_success_rate).
        _extractor_service (ExtractorService): 외부 API 수집 서비스.
        _loader_service (LoaderService): S3 Zstd 적재 서비스.
        _manifest_store (S3ManifestStore | None): Bronze 실행 매니페스트 저장소.
        _job_specs (dict[str, ResolvedJobSpec]): 실행 대상 작업 명세 매핑.
        _extract_mode (str): 기본 수집 범위 모드 ("TODAY", "LEGACY" 또는 "RANGE").
    """

    def __init__(
        self,
        task_name: str,
        workflow_config: BronzeWorkflowConfig,
        extractor_service: ExtractorService,
        loader_service: LoaderService,
        job_specs: Mapping[str, ResolvedJobSpec],
        manifest_store: S3ManifestStore | None = None,
        extract_mode: str = EXTRACT_MODE_TODAY,
    ) -> None:
        """BronzePipeline 인스턴스를 초기화하고 기본 수집 모드를 검증·바인딩한다.

        Args:
            task_name (str): 워크플로우 고유 식별자.
            workflow_config (BronzeWorkflowConfig): Bronze 워크플로우 설정 모델.
            extractor_service (ExtractorService): 주입된 수집 서비스.
            loader_service (LoaderService): 주입된 적재 서비스.
            job_specs (Mapping[str, ResolvedJobSpec]): 카탈로그에서 전개된 작업 명세 매핑.
            manifest_store (S3ManifestStore | None, optional): 실행 매니페스트 S3 저장소.
            extract_mode (str, optional): 기본 수집 범위 모드 ("TODAY"/"LEGACY"/"RANGE").

        Raises:
            ConfigurationError: extract_mode가 유효한 수집 모드가 아닌 경우.
        """
        # 1. 부모 초기화, 수집 모드 사전 검증 및 의존 서비스·작업 명세 바인딩
        super().__init__(task_name=task_name)
        self._workflow_config = workflow_config
        self._extractor_service = extractor_service
        self._loader_service = loader_service
        self._manifest_store = manifest_store
        self._job_specs: dict[str, ResolvedJobSpec] = dict(job_specs)
        self._extract_mode: str = _validate_extract_mode(extract_mode)

    async def __aenter__(self) -> Self:
        """비동기 컨텍스트 진입 시 하위 수집 서비스 HTTP 세션을 개방한다."""
        # 1. 상위 타이머 시작 후 수집 서비스 세션 진입
        await super().__aenter__()
        await self._extractor_service.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """비동기 컨텍스트 종료 시 하위 수집 서비스 세션을 안전하게 닫는다."""
        # 1. 수집 서비스 세션 해제 중 예외가 발생해도 상위 종료 훅을 반드시 호출
        try:
            await self._extractor_service.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            await super().__aexit__(exc_type, exc_val, exc_tb)

    @log_decorator()
    async def run_batch(
        self,
        execution_date: str | None = None,
        *,
        extract_mode: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """할당된 Bronze 작업을 동시 수집해 소스 단위 JSONL.zst로 적재하고 매니페스트를 기록한다.

        Args:
            execution_date (str | None, optional): 처리 대상 거래 기준일 (YYYYMMDD).
            extract_mode (str | None, optional): 이번 배치에 적용할 수집 범위 모드 오버라이드.
            start_date (str | None, optional): 구간 백필(RANGE) 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필(RANGE) 종료일 (YYYYMMDD).

        Returns:
            dict[str, Any]: 총 건수·성공·휴장 공백·실패·매니페스트 키가 담긴 배치 요약 리포트.

        Raises:
            ConfigurationError: execution_date, extract_mode 또는 RANGE 날짜 쌍이 유효하지 않은 경우.
            AriaError: 최종 수집 성공률이 min_success_rate 임계치에 미달한 경우.
        """
        # 1. 실행 대상 작업 부재 시 조기 반환 및 실행 기준일·구간·수집 모드 확정
        if not self._job_specs:
            return {"status": STATUS_EMPTY_JOBS, "total": 0, "success": 0, "fail": 0, "details": []}

        normalized_mode = (
            self._extract_mode
            if extract_mode is None
            else _validate_extract_mode(extract_mode)
        )
        date_range = parse_date_range(start_date, end_date)
        if normalized_mode == EXTRACT_MODE_RANGE and date_range is None:
            raise ConfigurationError(
                "EXTRACT_MODE='RANGE' 실행 시 START_DATE와 END_DATE를 모두 지정해야 합니다.",
                key_name="START_DATE",
                error_code=ConfigErrorCode.INVALID_ENV,
            )
        if normalized_mode != EXTRACT_MODE_RANGE and date_range is not None:
            raise ConfigurationError(
                f"START_DATE/END_DATE 구간 백필은 EXTRACT_MODE='RANGE'에서만 사용할 수 있습니다 "
                f"(현재 모드: {normalized_mode!r}).",
                key_name="EXTRACT_MODE",
                error_code=ConfigErrorCode.INVALID_ENV,
            )

        exec_dt = date_range[1] if date_range is not None else parse_execution_date(execution_date)
        resolved_date = exec_dt.strftime("%Y%m%d")
        resolved_start = date_range[0].strftime("%Y%m%d") if date_range is not None else None
        resolved_end = date_range[1].strftime("%Y%m%d") if date_range is not None else None

        weekday_str = WEEKDAY_NAMES[exec_dt.weekday()]
        self._logger.info(
            f"[{self._task_name}] Bronze ETL 파이프라인을 시작합니다. "
            f"(기준일: {resolved_date} ({weekday_str}), 모드: {normalized_mode})"
        )

        # 2. 워크플로우 concurrency 한도 내에서 모든 job_id 비동기 수집 실행
        runtime_params: dict[str, Any] = {
            "EXECUTION_DATE": resolved_date,
            "EXTRACT_MODE": normalized_mode,
        }
        if resolved_start and resolved_end:
            runtime_params["START_DATE"] = resolved_start
            runtime_params["END_DATE"] = resolved_end

        semaphore = asyncio.Semaphore(self._workflow_config.concurrency)
        extract_results = await self._extract_all_jobs(runtime_params, semaphore)
        self._extractor_service.log_batch_summary()

        # 3. 수집 완료된 페이로드를 source_id 단위로 묶어 NDJSON.zst 병렬 적재 및 매니페스트 조립
        bundle_records, job_records, details = await self._bundle_and_load_sources(
            extract_results=extract_results,
            partition_date=resolved_date,
            start_date=resolved_start,
            end_date=resolved_end,
            semaphore=semaphore,
        )
        self._loader_service.log_batch_summary()

        # 4. 실패 포함 실행 이력 추적을 위해 임계치 판정 전 S3 매니페스트 선행 영속화
        manifest = BronzeRunManifest(
            workflow_id=self._task_name,
            execution_date=resolved_date,
            extract_mode=normalized_mode,
            start_date=resolved_start,
            end_date=resolved_end,
            created_at=datetime.datetime.now(KST_TIMEZONE).isoformat(),
            sources=bundle_records,
            jobs=job_records,
        )
        manifest_key: str | None = None
        if self._manifest_store is not None:
            manifest_key = await asyncio.to_thread(self._manifest_store.save_manifest, manifest)

        # 5. 정상 수집(유효 데이터 + 정상 휴장 공백) 기준 성공률 임계치 검증 및 요약 반환
        total_count = len(self._job_specs)
        success_count = sum(1 for r in job_records.values() if r.status == MANIFEST_JOB_SUCCESS)
        empty_count = sum(1 for r in job_records.values() if r.status == MANIFEST_JOB_EMPTY)
        fail_count = sum(1 for r in job_records.values() if r.status == MANIFEST_JOB_FAILED)
        ok_count = success_count + empty_count

        summary = {
            "status": STATUS_SUCCESS,
            "task_name": self._task_name,
            "execution_date": resolved_date,
            "extract_mode": normalized_mode,
            "start_date": resolved_start,
            "end_date": resolved_end,
            "manifest_key": manifest_key,
            "total": total_count,
            "success": ok_count,
            "data_jobs": success_count,
            "empty_jobs": empty_count,
            "fail": fail_count,
            "source_bundles": len(bundle_records),
            "details": details,
        }
        self._logger.info(
            f"[Bronze Pipeline 요약 리포트] 총 {total_count}건 중 "
            f"정상 {ok_count}건(데이터 {success_count} · 휴장 {empty_count}), "
            f"실패 {fail_count}건 | 소스 번들 {len(bundle_records)}건 적재"
        )

        current_rate = ok_count / total_count
        threshold = self._workflow_config.min_success_rate
        if current_rate < threshold:
            raise AriaError(
                message=(
                    f"수집 성공률이 기준치에 미달하여 태스크를 실패 처리합니다. "
                    f"(성공률: {current_rate:.2%} < 기준: {threshold:.2%})"
                ),
                details={
                    "total_jobs": total_count,
                    "success_jobs": ok_count,
                    "fail_jobs": fail_count,
                    "current_rate": current_rate,
                    "threshold_rate": threshold,
                    "manifest_key": manifest_key,
                },
            )
        return summary

    async def _extract_all_jobs(
        self,
        runtime_params: dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> list[tuple[str, ExtractedDTO | None, dict[str, Any] | None]]:
        """모든 job_id의 외부 API 수집을 세마포어 한도 내에서 병렬 실행한다."""
        # 1. 작업별 코루틴 태스크 생성 및 치명 예외 시 잔여 태스크 일괄 취소
        tasks = [
            asyncio.create_task(
                self._extract_single_job(job_id, runtime_params, semaphore)
            )
            for job_id in self._job_specs
        ]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _extract_single_job(
        self,
        job_id: str,
        runtime_params: dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> tuple[str, ExtractedDTO | None, dict[str, Any] | None]:
        """단일 job_id를 수집해 (job_id, ExtractedDTO | None, error_info | None)을 반환한다."""
        # 1. 동시성 세마포어 획득 후 설정 오류는 즉시 전파하고 API 오류는 단건 격리
        async with semaphore:
            try:
                dto = await self._extractor_service.extract_job(job_id, runtime_params.copy())
                return job_id, dto, None
            except ConfigurationError:
                raise
            except AriaError as exc:
                return job_id, None, exc.to_dict()
            except Exception as exc:
                self._logger.exception(f"[{self._task_name}] Job '{job_id}' 수집 중 예기치 않은 오류 발생")
                return job_id, None, {"message": str(exc)}

    async def _bundle_and_load_sources(
        self,
        *,
        extract_results: list[tuple[str, ExtractedDTO | None, dict[str, Any] | None]],
        partition_date: str,
        start_date: str | None,
        end_date: str | None,
        semaphore: asyncio.Semaphore,
    ) -> tuple[dict[str, SourceBundleRecord], dict[str, JobRunRecord], list[dict[str, Any]]]:
        """수집된 DTO를 source_id 단위로 묶어 JSONL.zst로 병렬 적재하고 매니페스트 레코드를 반환한다."""
        # 1. 작업별 수집 결과를 source_id 버킷과 실패 레코드로 분류
        source_envelopes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        source_job_records: dict[str, dict[str, JobRunRecord]] = defaultdict(dict)
        job_records: dict[str, JobRunRecord] = {}
        details: list[dict[str, Any]] = []

        for job_id, dto, err_info in extract_results:
            spec = self._job_specs[job_id]
            if dto is None:
                err_msg = str((err_info or {}).get("message") or "수집 실패")
                job_records[job_id] = JobRunRecord(
                    job_id=job_id,
                    source_id=spec.source_id,
                    provider=spec.provider,
                    status=MANIFEST_JOB_FAILED,
                    record_count=0,
                    error=err_msg,
                )
                details.append({"job_id": job_id, "status": STATUS_FAIL_EXTRACT, "error_info": err_info})
                continue

            record_count = count_extracted_records(dto.data)
            job_status = MANIFEST_JOB_SUCCESS if record_count > 0 else MANIFEST_JOB_EMPTY
            source_job_records[spec.source_id][job_id] = JobRunRecord(
                job_id=job_id,
                source_id=spec.source_id,
                provider=spec.provider,
                status=job_status,
                record_count=record_count,
            )
            source_envelopes[spec.source_id].append(
                {
                    "job_id": job_id,
                    "source_id": spec.source_id,
                    "provider": spec.provider,
                    "extracted_at": dto.meta.get("extracted_at"),
                    "payload": dto.data,
                }
            )

        # 2. 소스 단위 JSONL.zst 번들을 병렬 적재하고 성공·실패 상태를 작업 레코드에 일관 반영
        load_tasks = [
            asyncio.create_task(
                self._load_source_bundle(
                    source_id=source_id,
                    envelopes=envelopes,
                    partition_date=partition_date,
                    start_date=start_date,
                    end_date=end_date,
                    semaphore=semaphore,
                )
            )
            for source_id, envelopes in source_envelopes.items()
        ]
        try:
            load_outcomes = await asyncio.gather(*load_tasks)
        except BaseException:
            for task in load_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*load_tasks, return_exceptions=True)
            raise

        bundle_records: dict[str, SourceBundleRecord] = {}
        for source_id, provider, s3_key, load_status, err_info in load_outcomes:
            scoped_jobs = source_job_records[source_id]
            if load_status == STATUS_SUCCESS and s3_key is not None:
                bundle_records[source_id] = SourceBundleRecord(
                    source_id=source_id,
                    provider=provider,
                    s3_key=s3_key,
                    job_ids=tuple(scoped_jobs.keys()),
                )
                for job_id, rec in scoped_jobs.items():
                    job_records[job_id] = rec
                    details.append({"job_id": job_id, "status": STATUS_SUCCESS, "error_info": None})
            else:
                err_msg = str((err_info or {}).get("message") or "소스 번들 적재 실패")
                for job_id, rec in scoped_jobs.items():
                    job_records[job_id] = JobRunRecord(
                        job_id=job_id,
                        source_id=rec.source_id,
                        provider=rec.provider,
                        status=MANIFEST_JOB_FAILED,
                        record_count=rec.record_count,
                        error=err_msg,
                    )
                    details.append({"job_id": job_id, "status": load_status, "error_info": err_info})

        return bundle_records, job_records, details

    async def _load_source_bundle(
        self,
        *,
        source_id: str,
        envelopes: list[dict[str, Any]],
        partition_date: str,
        start_date: str | None,
        end_date: str | None,
        semaphore: asyncio.Semaphore,
    ) -> tuple[str, str, str | None, str, dict[str, Any] | None]:
        """단일 source_id의 수집 엔벨로프 목록을 워커 스레드에서 JSONL.zst로 적재한다."""
        # 1. 소스 번들 DTO 조립 및 S3 적재 실행 (이벤트 루프 차단 방지)
        provider = str(envelopes[0]["provider"])
        meta: dict[str, Any] = {
            "source": provider,
            "source_id": source_id,
            "job_id": source_id,
            "schedule_group": self._workflow_config.selector.schedule_group,
            "execution_date": partition_date,
            "partition_date": partition_date,
            "bundle_format": "jsonl",
            "job_count": len(envelopes),
        }
        if start_date and end_date:
            meta["start_date"] = start_date
            meta["end_date"] = end_date
        bundle_dto = ExtractedDTO(data=envelopes, meta=meta)

        async with semaphore:
            try:
                is_loaded = await asyncio.to_thread(self._loader_service.execute_load, bundle_dto)
                if is_loaded:
                    s3_key = self._loader_service.resolve_target_key(bundle_dto)
                    return source_id, provider, s3_key, STATUS_SUCCESS, None
                return source_id, provider, None, STATUS_FAIL_LOAD, {"message": "Loader returned False"}
            except ConfigurationError:
                raise
            except LoaderError as exc:
                return source_id, provider, None, STATUS_FAIL_LOAD, exc.to_dict()
            except Exception as exc:
                self._logger.exception(f"[{self._task_name}] Source '{source_id}' 브론즈 번들 적재 중 미정의 오류")
                unexpected = AriaError(
                    message=f"브론즈 번들 적재 중 미정의 오류: {exc}",
                    original_exception=exc,
                )
                return source_id, provider, None, STATUS_SYSTEM_ERROR, unexpected.to_dict()


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_extract_mode(extract_mode: str) -> str:
    """공용 normalize_extract_mode로 수집 모드를 검증하고 실패 시 INVALID_ENV 예외로 변환한다."""
    # 1. 공용 수집 모드 정규화기 호출 및 ValueError 표준 설정 예외 래핑
    try:
        return normalize_extract_mode(extract_mode)
    except ValueError as exc:
        raise ConfigurationError(
            f"지원하지 않는 extract_mode 값입니다: {extract_mode!r}",
            key_name="extract_mode",
            error_code=ConfigErrorCode.INVALID_ENV,
            original_exception=exc,
        ) from exc
