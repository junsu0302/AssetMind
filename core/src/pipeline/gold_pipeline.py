"""Gold 레이어(5대 도메인 Silver 병렬 판독 → Feature Store 피처 조립 → 월별 Upsert) 오케스트레이터."""

from __future__ import annotations

import asyncio
import datetime
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.builder import (
    FEATURE_STORE_TABLE_CROSS_DOMAIN,
    build_feature_store_tables,
    normalize_trade_date_series,
)
from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import TransformedDTO
from src.common.log import KST_TIMEZONE
from src.config.schemas.pipeline import DomainIndicatorConfig, GoldWorkflowConfig
from src.exceptions import (
    AriaError,
    BuilderError,
    ConfigErrorCode,
    ConfigurationError,
    FeatureError,
    LoaderError,
    ReaderError,
)
from src.loader.providers.s3_parquet_loader import WRITE_MODE_UPSERT_MONTHLY
from src.pipeline.abstract_pipeline import (
    COL_TRADE_DATE,
    MONTHLY_DATE_PARTITION_COLS,
    STATUS_EMPTY,
    STATUS_FAIL_LOAD,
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
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_EMPTY,
    MANIFEST_GOLD_FAILED,
    MANIFEST_GOLD_SUCCESS,
    GoldRunManifest,
    build_silver_manifest_key,
)
from src.pipeline.controls.validators import (
    find_insufficient_lookback_domains,
    validate_silver_domains_completeness,
    validate_upstream_silver_manifests,
)

if TYPE_CHECKING:
    from src.loader.loader_service import LoaderService
    from src.pipeline.controls.manifest import S3ManifestStore, SilverRunManifest
    from src.reader.reader_service import ReaderService


# ==============================================================================
# Public API Classes
# ==============================================================================
class GoldPipeline(AbstractPipeline):
    """5대 도메인 Silver 원장을 병렬 판독해 Gold Feature Store 테이블로 월별 Upsert하는 파이프라인.

    Attributes:
        _workflow_config (GoldWorkflowConfig): Gold 워크플로우 정책(domains, max_search_days, target_subpath 등).
        _reader_service (ReaderService): Silver 도메인 월별 범위 판독 서비스.
        _loader_service (LoaderService): Gold Feature Store 월별 Upsert 적재 서비스.
        _upstream_markets (tuple[str, ...]): 통합 판독 대상 상류 스케줄 그룹 목록(예: ``("asia", "global", "crypto")``).
        _market_filenames (tuple[str, ...]): 상류 스케줄 그룹별 월별 Parquet 파일명 목록.
        _indicators (dict[str, DomainIndicatorConfig]): 선언적 교차 도메인 지표 설정 매핑.
        _silver_manifest_store (S3ManifestStore | None): 상류 Silver 실행 매니페스트 조회 저장소.
        _gold_manifest_store (S3ManifestStore | None): Gold 실행 매니페스트 영속화 저장소.
        _require_upstream_manifests (bool): 상류 Silver 매니페스트 존재 필수 여부.
        _partition_cols (tuple[str, ...]): 타겟 데이터셋 Hive 날짜 파티션 컬럼 목록.
    """

    def __init__(
        self,
        task_name: str,
        workflow_config: GoldWorkflowConfig,
        reader_service: ReaderService,
        loader_service: LoaderService,
        *,
        upstream_markets: Sequence[str],
        indicators: Mapping[str, DomainIndicatorConfig] | None = None,
        silver_manifest_store: S3ManifestStore | None = None,
        gold_manifest_store: S3ManifestStore | None = None,
        require_upstream_manifests: bool = True,
        partition_cols: Sequence[str] = MONTHLY_DATE_PARTITION_COLS,
        max_read_workers: int = 8,
    ) -> None:
        """GoldPipeline 인스턴스를 초기화한다.

        Args:
            task_name (str): 워크플로우 고유 식별자.
            workflow_config (GoldWorkflowConfig): Gold 워크플로우 설정 모델.
            reader_service (ReaderService): 주입된 Silver 범위 판독 서비스.
            loader_service (LoaderService): 주입된 Gold Parquet Upsert 적재 서비스.
            upstream_markets (Sequence[str]): 통합 대상 상류 스케줄 그룹 목록.
            indicators (Mapping[str, DomainIndicatorConfig] | None, optional): 선언적 도메인 지표 설정 매핑.
            silver_manifest_store (S3ManifestStore | None, optional): 상류 Silver 실행 매니페스트 저장소.
            gold_manifest_store (S3ManifestStore | None, optional): Gold 실행 매니페스트 영속화 저장소.
            require_upstream_manifests (bool, optional): ``silver_manifest_store`` 주입 시 상류 Silver
                매니페스트 미존재를 차단할지 여부. 기본값 True.
            partition_cols (Sequence[str], optional): 타겟 Parquet 날짜 파티션 컬럼 목록.
            max_read_workers (int, optional): 도메인별 Silver 병렬 판독 워커 스레드 상한. 기본값 8.

        Raises:
            ConfigurationError: ``upstream_markets``가 문자열 시퀀스가 아니거나 비어 있거나,
                원소가 비문자열·공백·경로 탐색 문자를 포함한 경우.
        """
        # 1. 부모 초기화 및 상류 스케줄 그룹(문자열 분해·비시퀀스·공백·경로 탐색 Fail-Fast) 검증
        super().__init__(task_name=task_name)
        self._workflow_config = workflow_config
        self._reader_service = reader_service
        self._loader_service = loader_service
        if isinstance(upstream_markets, (str, bytes, bytearray)) or not isinstance(
            upstream_markets, Sequence
        ):
            raise ConfigurationError(
                f"GoldPipeline 초기화 실패: upstream_markets는 문자열 시퀀스여야 합니다 ({upstream_markets!r}).",
                key_name="upstream_markets",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )
        normalized_markets: list[str] = []
        for raw_market in upstream_markets:
            if not isinstance(raw_market, str) or not raw_market.strip():
                raise ConfigurationError(
                    "GoldPipeline 초기화 실패: upstream_markets 원소는 비어 있지 않은 "
                    f"문자열이어야 합니다 ({raw_market!r}).",
                    key_name="upstream_markets",
                    error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                )
            cleaned = raw_market.strip().lower()
            if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
                raise ConfigurationError(
                    "GoldPipeline 초기화 실패: upstream_markets 원소에 경로 구분자 또는 "
                    f"탐색 문자를 포함할 수 없습니다 ({raw_market!r}).",
                    key_name="upstream_markets",
                    error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                )
            normalized_markets.append(cleaned)
        self._upstream_markets: tuple[str, ...] = tuple(dict.fromkeys(normalized_markets))
        if not self._upstream_markets:
            raise ConfigurationError(
                "GoldPipeline 초기화 실패: 최소 1개 이상의 유효한 upstream_markets가 필요합니다.",
                key_name="upstream_markets",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )

        # 2. 상류 마켓 파일명·지표·Silver 매니페스트·파티션·병렬 판독 정책 바인딩
        self._market_filenames: tuple[str, ...] = tuple(
            f"{market}.parquet" for market in self._upstream_markets
        )
        self._indicators: dict[str, DomainIndicatorConfig] = dict(indicators or {})
        self._silver_manifest_store = silver_manifest_store
        self._gold_manifest_store = gold_manifest_store
        self._require_upstream_manifests = require_upstream_manifests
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
        """기준일(또는 백필 구간) Silver 도메인 원장을 통합해 Gold Feature Store에 월별 Upsert한다.

        Args:
            execution_date (str | None, optional): 처리 대상 거래 기준일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            dict[str, Any]: Gold Feature Store 배치 실행 요약 및 상태 리포트.
        """
        target_date_str: str | None = None
        resolved_start: str | None = None
        resolved_end: str | None = None
        evaluated_days = 0
        loaded_tables: dict[str, int] = {}
        upstream_manifest_keys: dict[str, str] = {}
        try:
            # 1. 평가 구간 [eval_start, eval_end] 및 백필 키 식별 문자열 확정
            date_range = parse_date_range(start_date, end_date)
            if date_range is not None:
                eval_start, eval_end = date_range
                resolved_start = eval_start.strftime("%Y%m%d")
                resolved_end = eval_end.strftime("%Y%m%d")
            else:
                single_dt = parse_execution_date(execution_date)
                eval_start, eval_end = single_dt, single_dt
            target_date_str = eval_end.strftime("%Y%m%d")
            weekday_str = WEEKDAY_NAMES[eval_end.weekday()]
            self._logger.info(
                f"[{self._task_name}] Gold Feature Store 파이프라인을 시작합니다. "
                f"(평가 구간: {eval_start:%Y%m%d}~{eval_end:%Y%m%d} ({weekday_str}), "
                f"도메인: {list(self._workflow_config.domains)}, "
                f"상류 시장: {list(self._upstream_markets)})"
            )

            # 2. 완결성 게이트 1: 상류 Silver 매니페스트 전체 로드·검증 및 전원 휴장 조기 종료
            expected_domains: frozenset[str] = frozenset()
            if self._silver_manifest_store is not None:
                upstreams = self._workflow_config.resolved_upstreams()
                upstream_manifests = await self._load_upstream_silver_manifests(
                    upstreams=upstreams,
                    execution_date=target_date_str,
                    start_date=resolved_start,
                    end_date=resolved_end,
                )
                if self._gold_manifest_store is not None:
                    upstream_manifest_keys = _build_upstream_manifest_keys(
                        self._silver_manifest_store.prefix,
                        upstream_manifests,
                        execution_date=target_date_str,
                        start_date=resolved_start,
                        end_date=resolved_end,
                    )
                upstream_check = validate_upstream_silver_manifests(
                    upstream_manifests,
                    upstream_workflows=upstreams,
                    configured_domains=self._workflow_config.domains,
                    require_manifests=self._require_upstream_manifests,
                )
                if not upstream_check.is_valid:
                    err_msg = str(
                        (upstream_check.error_info or {}).get("message")
                        or "상류 Silver 매니페스트 검증 실패"
                    )
                    self._logger.error(f"[{self._task_name}] {err_msg}")
                    return await self._fail_with_manifest(
                        STATUS_FAIL_PROCESS,
                        execution_date=target_date_str,
                        start_date=resolved_start,
                        end_date=resolved_end,
                        upstream_manifests=upstream_manifest_keys,
                        error_info=upstream_check.error_info,
                        extra_fields={"execution_date": target_date_str},
                    )
                if upstream_check.all_empty:
                    return await self._return_empty(
                        target_date_str,
                        "모든 상류 Silver 워크플로우가 정상 휴장(EMPTY_MARKET) 상태입니다.",
                        start_date=resolved_start,
                        end_date=resolved_end,
                        upstream_manifests=upstream_manifest_keys,
                    )
                expected_domains = upstream_check.expected_domains

            # 3. 선언된 Silver 도메인별 확장 판독 창 기반 {schedule_group}.parquet 월별 병렬 판독
            try:
                domain_frames = await asyncio.to_thread(
                    self._read_silver_domains_range,
                    eval_start=eval_start,
                    fetch_end=eval_end,
                )
            finally:
                self._reader_service.log_batch_summary()

            # 4. 완결성 게이트 2(기대 도메인 누락 차단) · 공백 가드 · 룩백 워밍업 부족 경고
            if expected_domains:
                completeness = validate_silver_domains_completeness(expected_domains, domain_frames)
                if not completeness.is_valid:
                    err_msg = str(
                        (completeness.error_info or {}).get("message")
                        or "Silver 기대 도메인 판독 누락"
                    )
                    self._logger.error(f"[{self._task_name}] {err_msg}")
                    return await self._fail_with_manifest(
                        STATUS_FAIL_PROCESS,
                        execution_date=target_date_str,
                        start_date=resolved_start,
                        end_date=resolved_end,
                        upstream_manifests=upstream_manifest_keys,
                        error_info=completeness.error_info,
                        extra_fields={"execution_date": target_date_str},
                    )

            if not domain_frames:
                return await self._return_empty(
                    target_date_str,
                    "대상 조회 윈도우 범위 내 Silver 도메인 원장 데이터가 전무합니다.",
                    start_date=resolved_start,
                    end_date=resolved_end,
                    upstream_manifests=upstream_manifest_keys,
                )

            insufficient_lookback = find_insufficient_lookback_domains(
                domain_frames,
                eval_start=eval_start,
                lookback_trading_days=self._workflow_config.lookback_trading_days,
            )
            if insufficient_lookback:
                self._logger.warning(
                    f"[{self._task_name}] 평가 시작일({eval_start:%Y%m%d}) 기준 최소 룩백 거래일"
                    f"({self._workflow_config.lookback_trading_days}일)에 미달하는 Silver 도메인이 "
                    f"감지되었습니다: {insufficient_lookback}"
                )

            # 5. 도메인 패널·교차 도메인 Feature Store 테이블 일괄 조립 (미래 차단 + 평가 구간 슬라이싱)
            feature_tables = await asyncio.to_thread(
                build_feature_store_tables,
                domain_frames=domain_frames,
                eval_start=eval_start,
                eval_end=eval_end,
                indicators=self._indicators,
            )
            if not feature_tables:
                return await self._return_empty(
                    target_date_str,
                    f"평가 구간({eval_start:%Y%m%d}~{eval_end:%Y%m%d})에 산출된 Feature Store 행이 없습니다(휴장일).",
                    start_date=resolved_start,
                    end_date=resolved_end,
                    upstream_manifests=upstream_manifest_keys,
                )

            # 6. 산출된 Feature Store 테이블을 feature_store/{table_name} 경로에 월별 병렬 Upsert 적재
            evaluated_days = _count_evaluated_days(feature_tables)
            try:
                loaded_tables, fail_count, table_details = await self._upsert_feature_store_tables(
                    feature_tables=feature_tables,
                    target_date_str=target_date_str,
                )
            finally:
                self._loader_service.log_batch_summary()

            success_count = len(loaded_tables)
            if fail_count > 0:
                self._log_summary(
                    target_date_str,
                    STATUS_FAIL_PROCESS,
                    evaluated_days=evaluated_days,
                    success=success_count,
                    fail=fail_count,
                )
                failed_tables = [detail for detail in table_details if detail["status"] != STATUS_SUCCESS]
                return await self._fail_with_manifest(
                    STATUS_FAIL_PROCESS,
                    execution_date=target_date_str,
                    start_date=resolved_start,
                    end_date=resolved_end,
                    loaded_tables=loaded_tables,
                    evaluated_days=evaluated_days,
                    upstream_manifests=upstream_manifest_keys,
                    error_info={
                        "message": (
                            f"Gold Feature Store 적재 실패 "
                            f"(실패 {fail_count}건 / 성공 {success_count}건)"
                        ),
                        "failed_tables": failed_tables,
                    },
                    extra_fields={
                        "execution_date": target_date_str,
                        "evaluated_days": evaluated_days,
                        "success": success_count,
                        "fail": fail_count,
                        "loaded_tables": loaded_tables,
                        "details": table_details,
                    },
                )

            # 7. Gold SUCCESS 실행 매니페스트 영속화 및 최종 요약 반환
            manifest_key = await self._save_gold_manifest(
                execution_date=target_date_str,
                status=MANIFEST_GOLD_SUCCESS,
                loaded_tables=loaded_tables,
                evaluated_days=evaluated_days,
                upstream_manifests=upstream_manifest_keys,
                start_date=resolved_start,
                end_date=resolved_end,
            )
            self._log_summary(
                target_date_str,
                STATUS_SUCCESS,
                evaluated_days=evaluated_days,
                success=success_count,
                fail=fail_count,
            )
            return {
                "status": STATUS_SUCCESS,
                "task_name": self._task_name,
                "execution_date": target_date_str,
                "evaluated_days": evaluated_days,
                "total_tables": success_count,
                "loaded_tables": loaded_tables,
                "details": table_details,
                "manifest_key": manifest_key,
            }
        except (ConfigurationError, ReaderError, BuilderError, FeatureError, LoaderError) as exc:
            self._logger.error(f"[{self._task_name}] Gold 파이프라인 처리 단계 오류 발생: {exc}")
            return await self._fail_with_manifest(
                STATUS_FAIL_PROCESS,
                execution_date=target_date_str,
                start_date=resolved_start,
                end_date=resolved_end,
                loaded_tables=loaded_tables,
                evaluated_days=evaluated_days,
                upstream_manifests=upstream_manifest_keys,
                error_info=exc.to_dict(),
            )
        except Exception as exc:
            self._logger.exception(f"[{self._task_name}] Gold 오케스트레이터 시스템 오류 발생")
            unexpected = AriaError(
                message=f"Gold 파이프라인 시스템 런타임 크래시: {exc}",
                original_exception=exc,
                should_retry=False,
            )
            return await self._fail_with_manifest(
                STATUS_SYSTEM_ERROR,
                execution_date=target_date_str,
                start_date=resolved_start,
                end_date=resolved_end,
                loaded_tables=loaded_tables,
                evaluated_days=evaluated_days,
                upstream_manifests=upstream_manifest_keys,
                error_info=unexpected.to_dict(),
            )

    async def _load_upstream_silver_manifests(
        self,
        *,
        upstreams: tuple[str, ...],
        execution_date: str,
        start_date: str | None,
        end_date: str | None,
    ) -> dict[str, SilverRunManifest | None]:
        """선언된 모든 상류 Silver 워크플로우의 실행 매니페스트를 워커 스레드에서 병렬 로드한다."""
        # 1. 저장소 미주입·상류 부재 조기 반환 후 상류별 S3 매니페스트 병렬 조회
        if self._silver_manifest_store is None or not upstreams:
            return {}
        store = self._silver_manifest_store
        tasks = [
            asyncio.create_task(
                asyncio.to_thread(
                    store.load_silver_manifest,
                    upstream_id,
                    execution_date,
                    start_date=start_date,
                    end_date=end_date,
                )
            )
            for upstream_id in upstreams
        ]
        try:
            loaded = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return dict(zip(upstreams, loaded, strict=True))

    def _read_silver_domains_range(
        self,
        *,
        eval_start: datetime.date,
        fetch_end: datetime.date,
    ) -> dict[str, pd.DataFrame]:
        """선언된 Silver 도메인 목록에 대해 도메인별 확장 판독 창으로 상류 시장 파일들을 병렬 판독한다."""
        # 1. 빈 도메인 조기 반환 후 도메인별 개별 역산 시작일 산출 및 병렬 범위 판독 실행
        domains = tuple(self._workflow_config.domains)
        if not domains:
            return {}
        source_layer = self._workflow_config.source_dataset

        def _fetch_one(domain: str) -> tuple[str, pd.DataFrame]:
            search_days = _resolve_domain_search_days(self._workflow_config, domain)
            domain_fetch_start = eval_start - datetime.timedelta(days=search_days)
            df = self._reader_service.read_date_range(
                subpath=domain,
                start_date=domain_fetch_start,
                end_date=fetch_end,
                source_layer=source_layer,
                date_col=COL_TRADE_DATE,
                filenames=self._market_filenames,
            )
            return domain, df

        if len(domains) == 1:
            results = [_fetch_one(domains[0])]
        else:
            max_workers = min(self._max_read_workers, len(domains))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(_fetch_one, domains))

        # 2. 비어 있지 않은 도메인 프레임만 선별 반환
        return {domain: df for domain, df in results if not df.empty}

    async def _upsert_feature_store_tables(
        self,
        *,
        feature_tables: Mapping[str, pd.DataFrame],
        target_date_str: str,
    ) -> tuple[dict[str, int], int, list[dict[str, Any]]]:
        """조립된 Gold Feature Store 테이블들을 월별 Atomic PUT Upsert로 병렬 적재한다."""
        # 1. 정규화된 target_subpath 기반 적재 계획 조립 및 비동기 병렬 Upsert 태스크 실행
        clean_base = self._workflow_config.target_subpath.strip().strip("/")
        load_specs: list[tuple[str, pd.DataFrame, str, tuple[str, ...]]] = [
            (
                table_name,
                table_df,
                f"{clean_base}/{table_name}" if clean_base else table_name,
                ("feature_id", COL_TRADE_DATE)
                if table_name == FEATURE_STORE_TABLE_CROSS_DOMAIN
                else ("job_id", COL_TRADE_DATE),
            )
            for table_name, table_df in feature_tables.items()
        ]
        tasks = [
            asyncio.create_task(
                self._upsert_single_table(
                    table_name=table_name,
                    table_df=table_df,
                    table_path=table_path,
                    upsert_keys=upsert_keys,
                    target_date_str=target_date_str,
                )
            )
            for table_name, table_df, table_path, upsert_keys in load_specs
        ]
        try:
            outcomes = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        # 2. 테이블별 성공 건수·실패 건수 및 상세 리포트 집계
        loaded_tables: dict[str, int] = {}
        fail_count = 0
        table_details: list[dict[str, Any]] = []
        for (table_name, table_df, _, _), (loaded_ok, detail) in zip(
            load_specs, outcomes, strict=True
        ):
            table_details.append(detail)
            if loaded_ok:
                loaded_tables[table_name] = len(table_df)
            else:
                fail_count += 1
        return loaded_tables, fail_count, table_details

    async def _upsert_single_table(
        self,
        *,
        table_name: str,
        table_df: pd.DataFrame,
        table_path: str,
        upsert_keys: tuple[str, ...],
        target_date_str: str,
    ) -> tuple[bool, dict[str, Any]]:
        """단일 Feature Store 테이블에 월별 날짜 파티션을 부착해 Atomic PUT Upsert한다."""
        # 1. 월별 파티션 컬럼 부착 후 기본 파일명(data.parquet) 월별 Upsert 실행
        try:
            export_df = attach_date_partitions(
                table_df,
                fallback_date=target_date_str,
                partition_cols=self._partition_cols,
            )
            gold_dto = TransformedDTO(
                data=export_df,
                meta={
                    "task_name": self._task_name,
                    "execution_date": target_date_str,
                    "layer": self._workflow_config.target_dataset,
                    "table_path": table_path,
                    "job_id": table_name,
                    "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                    "upsert_keys": upsert_keys,
                    "sort_by": (COL_TRADE_DATE, upsert_keys[0]),
                },
            )
            is_loaded = await asyncio.to_thread(self._loader_service.execute_load, gold_dto)
            if is_loaded:
                return True, {
                    "table_name": table_name,
                    "table_path": table_path,
                    "rows": len(table_df),
                    "status": STATUS_SUCCESS,
                    "error": None,
                }
            return False, {
                "table_name": table_name,
                "table_path": table_path,
                "rows": 0,
                "status": STATUS_FAIL_LOAD,
                "error": "Gold Feature Store Parquet Upsert 반환 False",
            }
        except ConfigurationError:
            raise
        except LoaderError as exc:
            return False, {
                "table_name": table_name,
                "table_path": table_path,
                "rows": 0,
                "status": STATUS_FAIL_LOAD,
                "error": exc.to_dict(),
            }
        except Exception as exc:
            self._logger.exception(
                f"[{self._task_name}] Feature Store 테이블 '{table_name}' 적재 중 미정의 오류 발생"
            )
            return False, {
                "table_name": table_name,
                "table_path": table_path,
                "rows": 0,
                "status": STATUS_FAIL_UNKNOWN,
                "error": str(exc),
            }

    async def _save_gold_manifest(
        self,
        *,
        execution_date: str,
        status: str,
        loaded_tables: Mapping[str, int] | None = None,
        evaluated_days: int = 0,
        upstream_manifests: Mapping[str, str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        error: str | None = None,
    ) -> str | None:
        """Gold 실행 매니페스트를 조립해 주입된 저장소에 워커 스레드로 영속화하고 S3 키를 반환한다."""
        # 1. Gold 매니페스트 저장소 미주입 시 생략(None 반환) 후 단일 PUT 위임
        if self._gold_manifest_store is None:
            return None
        manifest = GoldRunManifest(
            workflow_id=self._task_name,
            execution_date=execution_date,
            status=status,
            created_at=datetime.datetime.now(KST_TIMEZONE).isoformat(),
            loaded_tables=dict(loaded_tables or {}),
            evaluated_days=evaluated_days,
            upstream_manifests=dict(upstream_manifests or {}),
            start_date=start_date,
            end_date=end_date,
            error=error,
        )
        return await asyncio.to_thread(self._gold_manifest_store.save_gold_manifest, manifest)

    async def _fail_with_manifest(
        self,
        status: str,
        *,
        execution_date: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        loaded_tables: Mapping[str, int] | None = None,
        evaluated_days: int = 0,
        upstream_manifests: Mapping[str, str] | None = None,
        error_info: dict[str, Any] | None = None,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """실패 상태를 best-effort Gold 매니페스트로 영속화하고 실패 배치 리포트를 반환한다."""
        # 1. 기준일과 Gold 매니페스트 저장소가 유효하면 FAILED 매니페스트 best-effort 기록
        manifest_key: str | None = None
        if self._gold_manifest_store is not None and execution_date is not None:
            error_msg = str((error_info or {}).get("message") or status)
            try:
                manifest_key = await self._save_gold_manifest(
                    execution_date=execution_date,
                    status=MANIFEST_GOLD_FAILED,
                    loaded_tables=loaded_tables,
                    evaluated_days=evaluated_days,
                    upstream_manifests=upstream_manifests,
                    start_date=start_date,
                    end_date=end_date,
                    error=error_msg,
                )
            except Exception as save_exc:
                self._logger.warning(
                    f"[{self._task_name}] 실패 Gold 매니페스트 best-effort 저장 실패(원인 오류 유지): "
                    f"{save_exc}"
                )

        # 2. 분기별 기존 리포트 스키마를 보존하고 manifest_key를 포함해 반환
        report: dict[str, Any] = {
            "status": status,
            "task_name": self._task_name,
        }
        if extra_fields:
            report.update(extra_fields)
        report["error_info"] = error_info
        report["manifest_key"] = manifest_key
        return report

    async def _return_empty(
        self,
        target_date_str: str,
        reason: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        upstream_manifests: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """평가 대상 데이터가 없을 때 EMPTY_MARKET 매니페스트 저장과 표준 STATUS_EMPTY 리포트를 반환한다."""
        # 1. EMPTY_MARKET Gold 매니페스트 영속화 후 공백 요약 로깅 및 조기 반환
        manifest_key = await self._save_gold_manifest(
            execution_date=target_date_str,
            status=MANIFEST_GOLD_EMPTY,
            upstream_manifests=upstream_manifests,
            start_date=start_date,
            end_date=end_date,
        )
        self._log_summary(
            target_date_str,
            STATUS_EMPTY,
            evaluated_days=0,
            success=0,
            fail=0,
        )
        self._logger.warning(f"[{self._task_name}] {reason} 적재를 생략하고 조기 종료합니다.")
        return {
            "status": STATUS_EMPTY,
            "task_name": self._task_name,
            "execution_date": target_date_str,
            "evaluated_days": 0,
            "manifest_key": manifest_key,
        }

    def _log_summary(
        self,
        execution_date: str,
        status: str,
        *,
        evaluated_days: int,
        success: int,
        fail: int,
    ) -> None:
        """Gold Feature Store 배치 실행 핵심 지표를 구조화된 요약 리포트로 출력한다."""
        # 1. 기준일·평가 거래일 수·테이블 적재 성공/실패 건수 요약 로깅
        self._logger.info(
            f"[Gold Pipeline 요약 리포트] task={self._task_name} | date={execution_date} | "
            f"status={status} | evaluated_days={evaluated_days} | "
            f"tables(ok={success}, fail={fail})"
        )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _build_upstream_manifest_keys(
    silver_prefix: str,
    upstream_manifests: Mapping[str, SilverRunManifest | None],
    *,
    execution_date: str,
    start_date: str | None,
    end_date: str | None,
) -> dict[str, str]:
    """로드 성공한 상류 Silver 매니페스트의 결정론적 S3 키 매핑을 조립한다."""
    # 1. 미존재(None) 상류를 제외하고 워크플로우 ID별 Silver 매니페스트 S3 키 생성
    return {
        upstream_id: build_silver_manifest_key(
            silver_prefix,
            upstream_id,
            execution_date,
            start_date=start_date,
            end_date=end_date,
        )
        for upstream_id, manifest in upstream_manifests.items()
        if manifest is not None
    }


def _resolve_domain_search_days(
    workflow_config: GoldWorkflowConfig,
    domain: str,
) -> int:
    """도메인별 Silver 역산 탐색 일수를 resolve_search_days 계약(미보유 시 max_search_days 폴백)으로 산출한다."""
    # 1. GoldWorkflowConfig.resolve_search_days 우선 호출, 미보유 구 스키마는 max_search_days 폴백
    resolver = getattr(workflow_config, "resolve_search_days", None)
    if callable(resolver):
        return int(resolver(domain))
    return int(workflow_config.max_search_days)


def _count_evaluated_days(feature_tables: Mapping[str, pd.DataFrame]) -> int:
    """산출된 모든 Feature Store 테이블에 걸친 고유 평가 거래일 수 합집합을 계산한다."""
    # 1. 안전 날짜 정규화(자정 절사·TZ 제거·혼합 포맷 대응) 후 고유 거래일 수 산출
    unique_dates: set[pd.Timestamp] = set()
    for frame in feature_tables.values():
        if COL_TRADE_DATE in frame.columns and not frame.empty:
            normalized = normalize_trade_date_series(frame[COL_TRADE_DATE]).dropna()
            unique_dates.update(normalized.unique())
    return len(unique_dates)
