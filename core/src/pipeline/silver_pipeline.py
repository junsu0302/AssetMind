"""Silver 레이어(Manifest 검증 → 병렬 Bronze 판독·변환 → Long 정규화·도메인 지표 → 월별 Upsert) 오케스트레이터."""

import asyncio
import datetime
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from src.builder import (
    SILVER_TABLE_DOMAIN_INDICATORS,
    SILVER_TABLE_MACRO_SERIES,
    SILVER_TABLE_MARKET_OHLCV,
    build_canonical_silver_tables,
    compute_silver_domain_indicators,
)
from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import ResolvedJobSpec, TransformedDTO
from src.config.schemas.pipeline import DomainIndicatorConfig, SilverWorkflowConfig
from src.exceptions import (
    AriaError,
    BuilderError,
    ConfigurationError,
    LoaderError,
    ReaderError,
    TransformerError,
)
from src.loader.providers.s3_parquet_loader import WRITE_MODE_UPSERT_MONTHLY
from src.pipeline.abstract_pipeline import (
    COL_TRADE_DATE,
    MONTHLY_DATE_PARTITION_COLS,
    STATUS_EMPTY_JOBS,
    STATUS_FAIL_PROCESS,
    STATUS_FAIL_UNKNOWN,
    STATUS_SUCCESS,
    STATUS_SYSTEM_ERROR,
    WEEKDAY_NAMES,
    AbstractPipeline,
    attach_date_partitions,
    parse_date_range,
    parse_execution_date,
)
from src.pipeline.manifest import MANIFEST_JOB_EMPTY, BronzeRunManifest
from src.pipeline.protocols import (
    LoaderServiceProtocol,
    ManifestStoreProtocol,
    ReaderServiceProtocol,
    TransformerServiceProtocol,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
STATUS_SKIPPED_EMPTY: str = "SKIPPED_EMPTY"  # 원천 데이터 부재(휴장 등)로 인한 작업 스킵 상태 코드
STATUS_FAIL_READ: str = "FAIL_READ"  # 원천 스토리지 판독 단계 실패 상태 코드
STATUS_FAIL_TRANSFORM: str = "FAIL_TRANSFORM"  # 스키마 변환·조인 키 누락 실패 상태 코드


# ==============================================================================
# Public API Classes
# ==============================================================================
class SilverPipeline(AbstractPipeline):
    """Bronze 소스 번들을 병렬 판독·변환해 Long 원장 및 도메인 지표로 월별 Upsert하는 파이프라인.

    Attributes:
        _workflow_config (SilverWorkflowConfig): Silver 워크플로우 정책(upstream, source/target_dataset).
        _reader_service (ReaderServiceProtocol): 원천 스토리지 판독 서비스.
        _transformer_service (TransformerServiceProtocol): 스키마 정규화 변환 서비스.
        _loader_service (LoaderServiceProtocol[TransformedDTO]): Silver Parquet Upsert 적재 서비스.
        _manifest_store (ManifestStoreProtocol | None): 상류 Bronze 매니페스트 조회 저장소.
        _job_specs (dict[str, ResolvedJobSpec]): 상류 셀렉터에서 전개된 작업 명세 매핑.
        _market (str): 소속 시장 스케줄 그룹(``"asia"``, ``"global"``, ``"crypto"``).
        _indicators (dict[str, DomainIndicatorConfig]): 선언적 도메인 파생 지표 설정 매핑.
        _partition_cols (tuple[str, ...]): Silver 타겟 Hive 날짜 파티션 컬럼 목록.
    """

    def __init__(
        self,
        task_name: str,
        workflow_config: SilverWorkflowConfig,
        reader_service: ReaderServiceProtocol,
        transformer_service: TransformerServiceProtocol,
        loader_service: LoaderServiceProtocol[TransformedDTO],
        job_specs: Mapping[str, ResolvedJobSpec],
        *,
        market: str,
        manifest_store: ManifestStoreProtocol | None = None,
        indicators: Mapping[str, DomainIndicatorConfig] | None = None,
        partition_cols: Sequence[str] = MONTHLY_DATE_PARTITION_COLS,
        max_read_workers: int = 8,
    ) -> None:
        """SilverPipeline 인스턴스를 초기화한다.

        Args:
            task_name (str): 워크플로우 고유 식별자.
            workflow_config (SilverWorkflowConfig): Silver 워크플로우 설정 모델.
            reader_service (ReaderServiceProtocol): 주입된 데이터 판독 서비스.
            transformer_service (TransformerServiceProtocol): 주입된 스키마 변환 서비스.
            loader_service (LoaderServiceProtocol[TransformedDTO]): 주입된 Parquet 적재 서비스.
            job_specs (Mapping[str, ResolvedJobSpec]): 상류 셀렉터에서 전개된 작업 명세 매핑.
            market (str): 소속 시장 스케줄 그룹(``"asia"``, ``"global"``, ``"crypto"``).
            manifest_store (ManifestStoreProtocol | None, optional): 상류 Bronze 매니페스트 저장소.
            indicators (Mapping[str, DomainIndicatorConfig] | None, optional): 선언적 도메인 지표 매핑.
            partition_cols (Sequence[str], optional): 타겟 Parquet 날짜 파티션 컬럼 목록.
            max_read_workers (int, optional): 소스 번들 병렬 S3 판독 워커 스레드 상한. 기본값 8.
        """
        # 1. 부모 초기화 및 의존 서비스·작업 명세·시장·지표 정책 바인딩
        super().__init__(task_name=task_name)
        self._workflow_config = workflow_config
        self._reader_service = reader_service
        self._transformer_service = transformer_service
        self._loader_service = loader_service
        self._manifest_store = manifest_store
        self._job_specs: dict[str, ResolvedJobSpec] = dict(job_specs)
        self._market = market.strip().lower()
        self._indicators: dict[str, DomainIndicatorConfig] = dict(indicators or {})
        self._partition_cols: tuple[str, ...] = tuple(partition_cols)
        self._max_read_workers = max(1, max_read_workers)

    @log_decorator()
    async def run_batch(
        self,
        execution_date: str | None = None,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """기준일(또는 백필 구간) Bronze 데이터를 검증·변환·정규화해 Silver 월별 원장에 Upsert한다.

        Args:
            execution_date (str | None, optional): 처리 대상 거래 기준일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            dict[str, Any]: Silver 배치 처리 통계 및 상태 리포트.
        """
        # 1. 대상 작업 부재 시 조기 반환
        if not self._job_specs:
            return self._build_batch_summary(STATUS_EMPTY_JOBS)

        try:
            # 2. 처리 대상 거래 기준일 및 선택적 구간 백필 범위 확정 (이중 T-1 차감 제거)
            date_range = parse_date_range(start_date, end_date)
            target_dt = date_range[1] if date_range is not None else parse_execution_date(execution_date)
            resolved_date = target_dt.strftime("%Y%m%d")
            resolved_start = date_range[0].strftime("%Y%m%d") if date_range is not None else None
            resolved_end = date_range[1].strftime("%Y%m%d") if date_range is not None else None
            weekday_str = WEEKDAY_NAMES[target_dt.weekday()]

            self._logger.info(
                f"[{self._task_name}] Silver ETL 파이프라인을 시작합니다. "
                f"(시장: {self._market}, 기준일: {resolved_date} ({weekday_str}))"
            )

            # 3. 상류 Bronze 매니페스트 검증: 장애 실패 작업 존재 시 불완전 적재 원천 차단
            manifest = await self._load_upstream_manifest(
                resolved_date,
                start_date=resolved_start,
                end_date=resolved_end,
            )
            if manifest is not None and manifest.failed_job_ids:
                failed_ids = manifest.failed_job_ids
                self._logger.error(
                    f"[{self._task_name}] 상류 Bronze({self._workflow_config.upstream}) 매니페스트에 "
                    f"실패 작업 {len(failed_ids)}건이 존재하여 불완전 Silver 적재를 차단합니다: {failed_ids}"
                )
                return self._build_batch_summary(
                    STATUS_FAIL_PROCESS,
                    execution_date=resolved_date,
                    counts={"success": 0, "skip": len(manifest.empty_job_ids), "fail": len(failed_ids)},
                    details=[
                        {"job_id": jid, "status": STATUS_FAIL_READ, "reason": manifest.jobs[jid].error}
                        for jid in failed_ids
                    ],
                    error_info={
                        "message": f"상류 Bronze 수집 실패 {len(failed_ids)}건 감지(Manifest 기반 차단)",
                        "failed_job_ids": failed_ids,
                    },
                )

            # 4. 소스 번들 병렬 판독 → 작업별 스키마 변환·날짜 범위 필터링
            job_frames, counts, job_details = await asyncio.to_thread(
                self._read_and_transform_jobs,
                resolved_date=resolved_date,
                target_dt=target_dt,
                date_range=date_range,
                manifest=manifest,
            )
            self._reader_service.log_batch_summary()
            self._transformer_service.log_batch_summary()

            if counts["fail"] > 0:
                self._log_summary(counts, job_details)
                self._logger.error(
                    f"[{self._task_name}] 기준일({resolved_date}) 처리 중 {counts['fail']}건의 판독·변환 장애가 "
                    "발생하여 Silver 적재를 중단합니다."
                )
                return self._build_batch_summary(
                    STATUS_FAIL_PROCESS,
                    execution_date=resolved_date,
                    counts=counts,
                    details=job_details,
                    error_info={
                        "message": f"개별 작업 판독·변환 실패 {counts['fail']}건 발생으로 S3 적재 차단",
                        "fail_jobs": counts["fail"],
                    },
                )

            # 5. Long Format 정규화(market_ohlcv, macro_series) 및 단일 시장 도메인 파생 지표 산출
            market_ohlcv_df, macro_series_df = build_canonical_silver_tables(
                job_frames=job_frames,
                job_specs=self._job_specs,
                market=self._market,
                as_of_date=target_dt,
            )
            domain_indicators_df = compute_silver_domain_indicators(
                market_ohlcv_df=market_ohlcv_df,
                macro_series_df=macro_series_df,
                indicators=self._indicators,
                scope=self._market,
            )

            if market_ohlcv_df.empty and macro_series_df.empty and domain_indicators_df.empty:
                self._logger.warning(
                    f"[{self._task_name}] 기준일({resolved_date})에 적재할 유효 데이터가 없습니다(휴장일). "
                    "적재를 생략하고 정상 완료합니다."
                )
                return self._build_batch_summary(
                    STATUS_SUCCESS,
                    execution_date=resolved_date,
                    counts=counts,
                    details=job_details,
                )

            # 6. 3개 표준 Long 테이블 월별 Atomic PUT Upsert 적재
            loaded_tables = await self._upsert_silver_tables(
                market_ohlcv_df=market_ohlcv_df,
                macro_series_df=macro_series_df,
                domain_indicators_df=domain_indicators_df,
            )
            self._loader_service.log_batch_summary()

            # 7. 최종 요약 로깅 및 반환
            self._log_summary(counts, job_details)
            summary = self._build_batch_summary(
                STATUS_SUCCESS,
                execution_date=resolved_date,
                counts=counts,
                details=job_details,
            )
            summary["loaded_tables"] = loaded_tables
            return summary

        except (ConfigurationError, ReaderError, TransformerError, BuilderError, LoaderError) as exc:
            self._logger.error(f"[{self._task_name}] Silver 파이프라인 처리 단계 오류 발생: {exc}")
            return self._build_batch_summary(STATUS_FAIL_PROCESS, error_info=exc.to_dict())
        except Exception as exc:
            self._logger.critical(
                f"[{self._task_name}] Silver 오케스트레이터 내부 시스템 오류 발생: {exc}",
                exc_info=True,
            )
            unexpected = AriaError(
                message=f"Silver 파이프라인 시스템 런타임 크래시: {exc}",
                original_exception=exc,
                should_retry=False,
            )
            return self._build_batch_summary(STATUS_SYSTEM_ERROR, error_info=unexpected.to_dict())

    async def _load_upstream_manifest(
        self,
        execution_date: str,
        *,
        start_date: str | None,
        end_date: str | None,
    ) -> BronzeRunManifest | None:
        """상류 Bronze 워크플로우의 실행 매니페스트를 워커 스레드에서 조회한다."""
        # 1. 매니페스트 저장소 미주입 시 None 반환
        if self._manifest_store is None:
            return None
        return await asyncio.to_thread(
            self._manifest_store.load_manifest,
            self._workflow_config.upstream,
            execution_date,
            start_date=start_date,
            end_date=end_date,
        )

    def _read_and_transform_jobs(
        self,
        *,
        resolved_date: str,
        target_dt: datetime.date,
        date_range: tuple[datetime.date, datetime.date] | None,
        manifest: BronzeRunManifest | None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, int], list[dict[str, Any]]]:
        """소스 번들을 병렬 판독해 작업별 페이로드를 추출하고 스키마 변환·날짜 필터링을 수행한다."""
        # 1. 소스 번들 병렬 S3 판독으로 job_id → 원천 페이로드 매핑 구축
        job_payloads, read_errors = self._read_source_bundles_parallel(
            resolved_date=resolved_date,
            manifest=manifest,
        )

        # 2. 작업별 스키마 변환 및 날짜 범위 필터링 (미래 누수 차단 + 리프레시 윈도우 반영)
        job_frames: dict[str, pd.DataFrame] = {}
        counts = {"success": 0, "skip": 0, "fail": 0}
        job_details: list[dict[str, Any]] = []
        target_ts = pd.Timestamp(target_dt)
        start_ts = pd.Timestamp(date_range[0]) if date_range is not None else None

        for job_id, spec in self._job_specs.items():
            if spec.source_id in read_errors:
                counts["fail"] += 1
                job_details.append(
                    {
                        "job_id": job_id,
                        "status": STATUS_FAIL_READ,
                        "reason": read_errors[spec.source_id],
                    }
                )
                continue

            if manifest is not None:
                manifest_job = manifest.jobs.get(job_id)
                if manifest_job is not None and manifest_job.status == MANIFEST_JOB_EMPTY:
                    counts["skip"] += 1
                    job_details.append(
                        {
                            "job_id": job_id,
                            "status": STATUS_SKIPPED_EMPTY,
                            "reason": "Bronze 매니페스트 정상 휴장/공백 기록(EMPTY_MARKET)",
                        }
                    )
                    continue

            payloads = job_payloads.get(job_id)
            if not payloads:
                if manifest is not None and job_id in manifest.jobs:
                    counts["fail"] += 1
                    job_details.append(
                        {
                            "job_id": job_id,
                            "status": STATUS_FAIL_READ,
                            "reason": "Bronze 매니페스트에는 존재하나 소스 번들 파일에서 페이로드가 누락되었습니다.",
                        }
                    )
                else:
                    counts["skip"] += 1
                    job_details.append(
                        {
                            "job_id": job_id,
                            "status": STATUS_SKIPPED_EMPTY,
                            "reason": "해당 일자 Bronze 소스 번들에 데이터가 없습니다.",
                        }
                    )
                continue

            try:
                transformed_stream = self._transformer_service.transform_stream(
                    job_id=job_id,
                    data_stream=iter([payloads]),
                )
                chunks = list(transformed_stream)
                job_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
                job_df = _filter_trade_date_window(job_df, target_ts=target_ts, start_ts=start_ts)

                if job_df.empty:
                    counts["skip"] += 1
                    job_details.append(
                        {
                            "job_id": job_id,
                            "status": STATUS_SKIPPED_EMPTY,
                            "reason": "변환 및 기준일 필터링 결과 유효 행이 없습니다(휴장일 또는 공백).",
                        }
                    )
                elif COL_TRADE_DATE not in job_df.columns:
                    counts["fail"] += 1
                    job_details.append(
                        {
                            "job_id": job_id,
                            "status": STATUS_FAIL_TRANSFORM,
                            "reason": f"필수 조인 키('{COL_TRADE_DATE}')가 유실되었습니다.",
                        }
                    )
                else:
                    counts["success"] += 1
                    job_details.append({"job_id": job_id, "status": STATUS_SUCCESS, "reason": None})
                    job_frames[job_id] = job_df
            except ConfigurationError:
                raise
            except TransformerError as exc:
                counts["fail"] += 1
                job_details.append(
                    {"job_id": job_id, "status": STATUS_FAIL_TRANSFORM, "reason": str(exc.message)}
                )
            except Exception as exc:
                self._logger.exception(f"[{self._task_name}] Job '{job_id}' 변환 중 미정의 오류 발생")
                counts["fail"] += 1
                job_details.append({"job_id": job_id, "status": STATUS_FAIL_UNKNOWN, "reason": str(exc)})

        return job_frames, counts, job_details

    def _read_source_bundles_parallel(
        self,
        *,
        resolved_date: str,
        manifest: BronzeRunManifest | None,
    ) -> tuple[dict[str, list[Any]], dict[str, str]]:
        """대상 source_id 번들 파일들을 ThreadPoolExecutor로 병렬 판독해 job_id별 페이로드로 전개한다."""
        # 1. Manifest 우선 또는 카탈로그 기반 (source_id, provider, s3_key | None) 읽기 계획 구성
        read_targets: list[tuple[str, str, str | None]] = []
        if manifest is not None:
            for source_id, bundle in manifest.sources.items():
                read_targets.append((source_id, bundle.provider, bundle.s3_key))
        else:
            seen_sources: dict[str, str] = {}
            for spec in self._job_specs.values():
                seen_sources.setdefault(spec.source_id, spec.provider)
            for source_id, provider in seen_sources.items():
                read_targets.append((source_id, provider, None))

        if not read_targets:
            return {}, {}

        # 2. 다중 소스 번들 병렬 판독 후 엔벨로프(job_id, payload) 언패킹
        def _fetch_one(target: tuple[str, str, str | None]) -> tuple[str, list[Any], str | None]:
            source_id, provider, s3_key = target
            try:
                if s3_key is not None:
                    stream = self._reader_service.read_object_stream(
                        s3_key=s3_key,
                        source_layer=self._workflow_config.source_dataset,
                        label=source_id,
                    )
                else:
                    stream = self._reader_service.read_stream(
                        job_id=source_id,
                        execution_date=resolved_date,
                        source_layer=self._workflow_config.source_dataset,
                        provider=provider,
                        source=source_id,
                    )
                records: list[Any] = []
                for batch in stream:
                    if isinstance(batch, list):
                        records.extend(batch)
                    elif batch is not None:
                        records.append(batch)
                return source_id, records, None
            except ConfigurationError:
                raise
            except ReaderError as exc:
                return source_id, [], str(exc.message)
            except (AriaError, OSError, RuntimeError, ValueError, TypeError) as exc:
                return source_id, [], str(exc)

        if len(read_targets) == 1:
            outcomes = [_fetch_one(read_targets[0])]
        else:
            max_workers = min(self._max_read_workers, len(read_targets))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                outcomes = list(executor.map(_fetch_one, read_targets))

        job_payloads: dict[str, list[Any]] = defaultdict(list)
        read_errors: dict[str, str] = {}
        for source_id, records, error_msg in outcomes:
            if error_msg is not None:
                read_errors[source_id] = error_msg
                continue
            for rec in records:
                if isinstance(rec, dict) and "job_id" in rec and "payload" in rec:
                    job_payloads[str(rec["job_id"])].append(rec["payload"])
        return job_payloads, read_errors

    async def _upsert_silver_tables(
        self,
        *,
        market_ohlcv_df: pd.DataFrame,
        macro_series_df: pd.DataFrame,
        domain_indicators_df: pd.DataFrame,
    ) -> dict[str, int]:
        """비어 있지 않은 3개 Silver Long 원장을 월별 Atomic PUT Upsert로 S3에 적재한다."""
        # 1. 테이블별 (논리 테이블명, DataFrame, Upsert PK 컬럼) 적재 계획 조립
        table_specs: list[tuple[str, pd.DataFrame, tuple[str, ...]]] = [
            (SILVER_TABLE_MARKET_OHLCV, market_ohlcv_df, ("job_id", COL_TRADE_DATE)),
            (SILVER_TABLE_MACRO_SERIES, macro_series_df, ("job_id", COL_TRADE_DATE)),
            (SILVER_TABLE_DOMAIN_INDICATORS, domain_indicators_df, ("indicator_id", COL_TRADE_DATE)),
        ]
        loaded_counts: dict[str, int] = {}

        for table_name, table_df, upsert_keys in table_specs:
            if table_df.empty:
                continue
            partitioned = attach_date_partitions(
                table_df,
                partition_cols=self._partition_cols,
            )
            dto = TransformedDTO(
                data=partitioned,
                meta={
                    "job_id": self._task_name,
                    "table_path": f"{table_name}/market={self._market}",
                    "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                    "upsert_keys": upsert_keys,
                    "sort_by": (COL_TRADE_DATE, upsert_keys[0]),
                },
            )
            is_loaded = await asyncio.to_thread(self._loader_service.execute_load, dto)
            if not is_loaded:
                raise LoaderError(f"Silver '{table_name}' 월별 Upsert 적재가 False를 반환했습니다.")
            loaded_counts[table_name] = len(table_df)

        return loaded_counts

    def _build_batch_summary(
        self,
        status: str,
        execution_date: str | None = None,
        counts: dict[str, int] | None = None,
        details: list[dict[str, Any]] | None = None,
        error_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Silver 배치 실행 결과를 일관된 요약 딕셔너리 스키마로 조립한다."""
        # 1. 건수 기본값 보정 및 표준 응답 스키마 조립
        resolved_counts = counts or {"success": 0, "skip": 0, "fail": 0}
        return {
            "status": status,
            "task_name": self._task_name,
            "market": self._market,
            "execution_date": execution_date,
            "total_jobs": len(self._job_specs),
            "success_jobs": resolved_counts["success"],
            "skip_jobs": resolved_counts["skip"],
            "fail_jobs": resolved_counts["fail"],
            "details": details if details is not None else [],
            "error_info": error_info,
        }

    def _log_summary(self, counts: dict[str, int], job_details: list[dict[str, Any]]) -> None:
        """Silver 배치 처리 건수 및 스킵·실패된 작업 내역을 로깅한다."""
        # 1. 요약 및 스킵·실패 사유 출력
        self._logger.info(
            f"[Silver Pipeline 요약 리포트] 시장={self._market} | 총 {len(self._job_specs)}건 중 "
            f"[성공: {counts['success']}건 / 스킵: {counts['skip']}건 / 실패: {counts['fail']}건]"
        )
        for detail in job_details:
            if detail["status"] == STATUS_SKIPPED_EMPTY:
                self._logger.warning(
                    f"데이터 스킵 대상 Job ID: {detail['job_id']} | 사유: {detail['reason']}"
                )
            elif detail["status"] in (STATUS_FAIL_READ, STATUS_FAIL_TRANSFORM, STATUS_FAIL_UNKNOWN):
                self._logger.error(
                    f"작업 실패 대상 Job ID: {detail['job_id']} | 상태: {detail['status']} | 사유: {detail['reason']}"
                )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _filter_trade_date_window(
    job_df: pd.DataFrame,
    *,
    target_ts: pd.Timestamp,
    start_ts: pd.Timestamp | None,
) -> pd.DataFrame:
    """미래 거래일 누수를 차단하고 구간 백필 시 지정 시작일 이후 유효 행만 선별한다."""
    # 1. 빈 프레임이거나 trade_date가 없으면 호출자의 누락 키 검증 분기로 그대로 반환
    if job_df.empty or COL_TRADE_DATE not in job_df.columns:
        return job_df

    # 2. tz-naive 일 단위 날짜 정규화 후 미래 거래일(trade_date > target_ts) 차단 및 선택적 start_ts 하한 적용
    parsed_dates = pd.to_datetime(job_df[COL_TRADE_DATE], errors="coerce")
    if getattr(parsed_dates.dt, "tz", None) is not None:
        parsed_dates = parsed_dates.dt.tz_localize(None)
    trade_dates = parsed_dates.dt.normalize()
    mask = trade_dates.notna() & (trade_dates <= target_ts)
    if start_ts is not None:
        mask = mask & (trade_dates >= start_ts)
    return job_df.loc[mask].reset_index(drop=True)
