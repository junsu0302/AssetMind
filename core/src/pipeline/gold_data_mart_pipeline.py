"""Gold Data Mart 레이어(Feature Store 병렬 판독 → 태스크 마트 조립 → 월별 Upsert) 오케스트레이터."""

from __future__ import annotations

import asyncio
import datetime
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.builder import FEATURE_STORE_TABLE_CROSS_DOMAIN, normalize_trade_date_series
from src.builder.data_mart_builder import (
    DATA_MART_PK_COLS,
    DATA_MART_TABLE_FEATURES,
    build_data_mart_tables,
)
from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import TransformedDTO
from src.common.log import KST_TIMEZONE
from src.common.s3 import normalize_s3_prefix
from src.config.schemas.pipeline import DomainIndicatorConfig, GoldDataMartWorkflowConfig
from src.exceptions import (
    AriaError,
    BuilderError,
    ConfigurationError,
    FeatureError,
    LoaderError,
    PreprocessorError,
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
    build_gold_manifest_key,
)
from src.pipeline.controls.validators import (
    find_insufficient_lookback_domains,
    validate_upstream_gold_manifest,
)
from src.reader.providers.s3_parquet_reader import MONTHLY_PARQUET_FILENAME

if TYPE_CHECKING:
    from src.loader.loader_service import LoaderService
    from src.pipeline.controls.manifest import S3ManifestStore
    from src.preprocessor.preprocessor_service import PreprocessorService
    from src.reader.reader_service import ReaderService


# ==============================================================================
# Public API Classes
# ==============================================================================
class GoldDataMartPipeline(AbstractPipeline):
    """Gold Feature Store 테이블을 병렬 판독해 태스크별 Data Mart(features/targets/masks)로 월별 Upsert하는 파이프라인.

    Attributes:
        _workflow_config (GoldDataMartWorkflowConfig): Gold Data Mart 워크플로우 정책.
        _reader_service (ReaderService): Gold Feature Store 월별 범위 판독 서비스.
        _loader_service (LoaderService): Gold Data Mart 월별 Upsert 적재 서비스.
        _catalog_entries (tuple[Mapping[str, Any], ...]): 정적 메타데이터 카탈로그 엔트리 목록.
        _source_raw_cols (dict[str, frozenset[str]]): 소스 ID별 Silver 표준 스키마 원천 컬럼 집합.
        _indicators (dict[str, DomainIndicatorConfig]): 선언적 교차 도메인 지표 설정 매핑.
        _preprocessor_service (PreprocessorService | None): 선택적 4단계 전처리 파사드 서비스.
        _gold_manifest_store (S3ManifestStore | None): 상류·자체 Gold 실행 매니페스트 저장소.
        _require_upstream_manifest (bool): 상류 Gold Feature Store 매니페스트 존재 필수 여부.
        _partition_cols (tuple[str, ...]): 타겟 데이터셋 Hive 날짜 파티션 컬럼 목록.
        _max_read_workers (int): Feature Store 테이블 병렬 판독 워커 스레드 상한.
    """

    def __init__(
        self,
        task_name: str,
        workflow_config: GoldDataMartWorkflowConfig,
        reader_service: ReaderService,
        loader_service: LoaderService,
        *,
        catalog_entries: Sequence[Mapping[str, Any]],
        source_raw_cols: Mapping[str, Collection[str]],
        indicators: Mapping[str, DomainIndicatorConfig] | None = None,
        preprocessor_service: PreprocessorService | None = None,
        gold_manifest_store: S3ManifestStore | None = None,
        require_upstream_manifest: bool = True,
        partition_cols: Sequence[str] = MONTHLY_DATE_PARTITION_COLS,
        max_read_workers: int = 8,
    ) -> None:
        """GoldDataMartPipeline 인스턴스를 초기화한다.

        Args:
            task_name (str): 워크플로우 고유 식별자.
            workflow_config (GoldDataMartWorkflowConfig): Gold Data Mart 워크플로우 설정 모델.
            reader_service (ReaderService): 주입된 Gold Feature Store 범위 판독 서비스.
            loader_service (LoaderService): 주입된 Gold Data Mart Parquet Upsert 적재 서비스.
            catalog_entries (Sequence[Mapping[str, Any]]): 정적 메타데이터 카탈로그 엔트리 시퀀스.
            source_raw_cols (Mapping[str, Collection[str]]): 소스별 Silver 원천 표준 컬럼명 집합 매핑.
            indicators (Mapping[str, DomainIndicatorConfig] | None, optional): 선언적 도메인 지표 설정 매핑.
            preprocessor_service (PreprocessorService | None, optional): 마트 피처 정제용 전처리 서비스.
            gold_manifest_store (S3ManifestStore | None, optional): 상류 조회 및 자체 영속화용 Gold 매니페스트 저장소.
            require_upstream_manifest (bool, optional): ``gold_manifest_store`` 주입 시 상류 Gold
                매니페스트 미존재를 차단할지 여부. 기본값 True.
            partition_cols (Sequence[str], optional): 타겟 Parquet 날짜 파티션 컬럼 목록.
            max_read_workers (int, optional): Feature Store 병렬 판독 워커 스레드 상한. 기본값 8.
        """
        # 1. 부모 초기화 및 핵심 서비스·카탈로그·스키마 메타·전처리·매니페스트 정책 바인딩
        super().__init__(task_name=task_name)
        self._workflow_config = workflow_config
        self._reader_service = reader_service
        self._loader_service = loader_service
        self._catalog_entries: tuple[dict[str, Any], ...] = tuple(
            dict(entry) for entry in catalog_entries
        )
        self._source_raw_cols: dict[str, frozenset[str]] = {
            str(source_id): frozenset(cols) for source_id, cols in source_raw_cols.items()
        }
        self._indicators: dict[str, DomainIndicatorConfig] = dict(indicators or {})
        self._preprocessor_service = preprocessor_service
        self._gold_manifest_store = gold_manifest_store
        self._require_upstream_manifest = require_upstream_manifest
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
        """기준일(또는 백필 구간) Gold Feature Store를 판독해 태스크 Data Mart에 월별 Upsert한다.

        Args:
            execution_date (str | None, optional): 처리 대상 거래 기준일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            dict[str, Any]: Gold Data Mart 배치 실행 요약 및 상태 리포트.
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
            configured_tables = (*self._workflow_config.domains, FEATURE_STORE_TABLE_CROSS_DOMAIN)
            self._logger.info(
                f"[{self._task_name}] Gold Data Mart 파이프라인을 시작합니다. "
                f"(task_id={self._workflow_config.task_id}, entity={self._workflow_config.entity_id}, "
                f"평가 구간: {eval_start:%Y%m%d}~{eval_end:%Y%m%d} ({weekday_str}), "
                f"상류: {self._workflow_config.upstream})"
            )

            # 2. 완결성 게이트 1: 상류 Gold Feature Store 매니페스트 로드·검증 및 휴장 조기 종료
            expected_tables: frozenset[str] = frozenset()
            if self._gold_manifest_store is not None:
                upstream_id = self._workflow_config.upstream
                upstream_manifest = await asyncio.to_thread(
                    self._gold_manifest_store.load_gold_manifest,
                    upstream_id,
                    target_date_str,
                    start_date=resolved_start,
                    end_date=resolved_end,
                )
                if upstream_manifest is not None:
                    upstream_manifest_keys = {
                        upstream_id: build_gold_manifest_key(
                            self._gold_manifest_store.prefix,
                            upstream_id,
                            target_date_str,
                            start_date=resolved_start,
                            end_date=resolved_end,
                        )
                    }
                upstream_check = validate_upstream_gold_manifest(
                    upstream_manifest,
                    upstream_workflow=upstream_id,
                    configured_tables=configured_tables,
                    require_manifest=self._require_upstream_manifest,
                )
                if not upstream_check.is_valid:
                    err_msg = str(
                        (upstream_check.error_info or {}).get("message")
                        or "상류 Gold Feature Store 매니페스트 검증 실패"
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
                        f"상류 Gold Feature Store('{upstream_id}')가 정상 휴장(EMPTY_MARKET) 상태입니다.",
                        start_date=resolved_start,
                        end_date=resolved_end,
                        upstream_manifests=upstream_manifest_keys,
                    )
                expected_tables = upstream_check.expected_tables

            # 3. Feature Store 도메인·교차 도메인 테이블 월별 범위 병렬 판독
            try:
                feature_store_frames = await asyncio.to_thread(
                    self._read_feature_store_tables_range,
                    tables=configured_tables,
                    eval_start=eval_start,
                    fetch_end=eval_end,
                )
            finally:
                self._reader_service.log_batch_summary()

            # 4. 완결성 게이트 2(기대 테이블 누락 차단) · 공백 가드 · 룩백 워밍업 부족 경고
            if expected_tables:
                missing_tables, loaded_names = _evaluate_feature_store_completeness(
                    expected_tables, feature_store_frames
                )
                if missing_tables:
                    err_info = {
                        "message": (
                            f"상류 Gold Feature Store 매니페스트 기준 기대 테이블 {list(missing_tables)}이 "
                            "실제 S3 판독 결과에서 누락되어 Gold Data Mart 적재를 차단합니다."
                        ),
                        "expected_tables": sorted(expected_tables),
                        "loaded_tables": list(loaded_names),
                        "missing_tables": list(missing_tables),
                    }
                    self._logger.error(f"[{self._task_name}] {err_info['message']}")
                    return await self._fail_with_manifest(
                        STATUS_FAIL_PROCESS,
                        execution_date=target_date_str,
                        start_date=resolved_start,
                        end_date=resolved_end,
                        upstream_manifests=upstream_manifest_keys,
                        error_info=err_info,
                        extra_fields={"execution_date": target_date_str},
                    )

            if not feature_store_frames:
                return await self._return_empty(
                    target_date_str,
                    "대상 조회 윈도우 범위 내 Gold Feature Store 데이터가 전무합니다.",
                    start_date=resolved_start,
                    end_date=resolved_end,
                    upstream_manifests=upstream_manifest_keys,
                )

            domain_frames_only = {
                name: frame
                for name, frame in feature_store_frames.items()
                if name in self._workflow_config.domains
            }
            insufficient_lookback = find_insufficient_lookback_domains(
                domain_frames_only,
                eval_start=eval_start,
                lookback_trading_days=self._workflow_config.lookback_trading_days,
            )
            if insufficient_lookback:
                self._logger.warning(
                    f"[{self._task_name}] 평가 시작일({eval_start:%Y%m%d}) 기준 최소 룩백 거래일"
                    f"({self._workflow_config.lookback_trading_days}일)에 미달하는 Feature Store 도메인이 "
                    f"감지되었습니다: {insufficient_lookback}"
                )

            # 5. Gold Data Mart 3대 테이블(features/targets/masks) 조립 및 전처리 요약 출력
            active_preprocessor = (
                self._preprocessor_service if self._workflow_config.preprocess_enabled else None
            )
            raw_mart_tables = await asyncio.to_thread(
                build_data_mart_tables,
                feature_store_frames=feature_store_frames,
                eval_start=eval_start,
                eval_end=eval_end,
                catalog_entries=self._catalog_entries,
                source_raw_cols=self._source_raw_cols,
                indicators=self._indicators,
                entity_id=self._workflow_config.entity_id,
                anchor_job_id=self._workflow_config.anchor_job_id,
                domains=self._workflow_config.domains,
                forecast_horizon_days=self._workflow_config.forecast_horizon_days,
                regime_window_days=self._workflow_config.regime_window_days,
                clamp_sigma=self._workflow_config.clamp_sigma,
                bounded_level_allowlist=self._workflow_config.bounded_level_allowlist,
                benchmark_relative_tier=self._workflow_config.benchmark_relative_tier,
                preprocessor_service=active_preprocessor,
                preprocess_enabled=self._workflow_config.preprocess_enabled,
            )
            mart_tables = {
                table_name: table_df
                for table_name, table_df in (raw_mart_tables or {}).items()
                if table_df is not None and not table_df.empty
            }
            if mart_tables:
                _log_preprocessing_summary_if_recorded(active_preprocessor)
            if not mart_tables:
                return await self._return_empty(
                    target_date_str,
                    f"평가 구간({eval_start:%Y%m%d}~{eval_end:%Y%m%d})에 산출된 Gold Data Mart 행이 없습니다(휴장일).",
                    start_date=resolved_start,
                    end_date=resolved_end,
                    upstream_manifests=upstream_manifest_keys,
                )

            # 6. 산출된 Data Mart 테이블을 data_mart/{task_id}/{table_name} 경로에 월별 병렬 Upsert 적재
            evaluated_days = _count_evaluated_days(mart_tables)
            try:
                loaded_tables, fail_count, table_details = await self._upsert_data_mart_tables(
                    mart_tables=mart_tables,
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
                            f"Gold Data Mart 적재 실패 "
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

            # 7. Gold SUCCESS 실행 매니페스트 영속화 및 표준 요약 리포트 반환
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
        except (
            ConfigurationError,
            ReaderError,
            BuilderError,
            FeatureError,
            PreprocessorError,
            LoaderError,
        ) as exc:
            self._logger.error(f"[{self._task_name}] Gold Data Mart 파이프라인 처리 단계 오류 발생: {exc}")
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
            self._logger.exception(f"[{self._task_name}] Gold Data Mart 오케스트레이터 시스템 오류 발생")
            unexpected = AriaError(
                message=f"Gold Data Mart 파이프라인 시스템 런타임 크래시: {exc}",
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

    def _read_feature_store_tables_range(
        self,
        *,
        tables: Sequence[str],
        eval_start: datetime.date,
        fetch_end: datetime.date,
    ) -> dict[str, pd.DataFrame]:
        """선언된 Feature Store 도메인 및 교차 도메인 테이블을 확장 판독 창으로 병렬 판독한다."""
        # 1. 판독 대상 테이블 중복 제거 및 정규화된 source_subpath 확정
        unique_tables = tuple(dict.fromkeys(tables))
        if not unique_tables:
            return {}
        clean_source_subpath = normalize_s3_prefix(
            self._workflow_config.source_subpath, allow_empty=True
        )
        source_layer = self._workflow_config.source_dataset

        def _fetch_one(table_name: str) -> tuple[str, pd.DataFrame]:
            search_days = _resolve_table_search_days(self._workflow_config, table_name)
            table_fetch_start = eval_start - datetime.timedelta(days=search_days)
            subpath = f"{clean_source_subpath}/{table_name}" if clean_source_subpath else table_name
            df = self._reader_service.read_date_range(
                subpath=subpath,
                start_date=table_fetch_start,
                end_date=fetch_end,
                source_layer=source_layer,
                date_col=COL_TRADE_DATE,
                filenames=(MONTHLY_PARQUET_FILENAME,),
            )
            return table_name, df

        # 2. 워커 스레드 병렬 판독 실행 후 비어 있지 않은 테이블만 선별 반환
        if len(unique_tables) == 1:
            results = [_fetch_one(unique_tables[0])]
        else:
            max_workers = min(self._max_read_workers, len(unique_tables))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(_fetch_one, unique_tables))
        return {table_name: df for table_name, df in results if not df.empty}

    async def _upsert_data_mart_tables(
        self,
        *,
        mart_tables: Mapping[str, pd.DataFrame],
        target_date_str: str,
    ) -> tuple[dict[str, int], int, list[dict[str, Any]]]:
        """조립된 Gold Data Mart 테이블들을 월별 Atomic PUT Upsert로 병렬 적재한다."""
        # 1. 정규화된 target_subpath/task_id 기반 적재 계획 조립 및 비동기 병렬 Upsert 실행
        clean_base = normalize_s3_prefix(self._workflow_config.target_subpath, allow_empty=True)
        clean_task_id = self._workflow_config.task_id.strip().strip("/")
        task_prefix = f"{clean_base}/{clean_task_id}" if clean_base else clean_task_id
        load_specs: list[tuple[str, pd.DataFrame, str]] = [
            (table_name, table_df, f"{task_prefix}/{table_name}")
            for table_name, table_df in mart_tables.items()
        ]
        tasks = [
            asyncio.create_task(
                self._upsert_single_table(
                    table_name=table_name,
                    table_df=table_df,
                    table_path=table_path,
                    target_date_str=target_date_str,
                )
            )
            for table_name, table_df, table_path in load_specs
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
        for (table_name, table_df, _), (loaded_ok, detail) in zip(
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
        target_date_str: str,
    ) -> tuple[bool, dict[str, Any]]:
        """단일 Gold Data Mart 테이블에 월별 날짜 파티션을 부착해 Atomic PUT Upsert한다."""
        # 1. 월별 파티션 컬럼 부착 후 (trade_date, entity_id) PK 기준 월별 Upsert 실행
        try:
            export_df = attach_date_partitions(
                table_df,
                fallback_date=target_date_str,
                partition_cols=self._partition_cols,
            )
            mart_dto = TransformedDTO(
                data=export_df,
                meta={
                    "task_name": self._task_name,
                    "execution_date": target_date_str,
                    "layer": self._workflow_config.target_dataset,
                    "table_path": table_path,
                    "job_id": table_name,
                    "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                    "upsert_keys": DATA_MART_PK_COLS,
                    "sort_by": DATA_MART_PK_COLS,
                },
            )
            is_loaded = await asyncio.to_thread(self._loader_service.execute_load, mart_dto)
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
                "error": "Gold Data Mart Parquet Upsert 반환 False",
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
                f"[{self._task_name}] Gold Data Mart 테이블 '{table_name}' 적재 중 미정의 오류 발생"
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
        """Gold Data Mart 실행 매니페스트를 조립해 주입된 저장소에 영속화하고 S3 키를 반환한다."""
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
        # 1. 기준일과 매니페스트 저장소가 유효하면 FAILED 매니페스트 best-effort 기록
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
                    f"[{self._task_name}] 실패 Gold Data Mart 매니페스트 best-effort 저장 실패(원인 오류 유지): "
                    f"{save_exc}"
                )

        # 2. 표준 리포트 스키마 조립 및 manifest_key 포함 반환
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
        """Gold Data Mart 배치 실행 핵심 지표를 구조화된 요약 리포트로 출력한다."""
        # 1. 기준일·태스크·평가 거래일 수·테이블 적재 성공/실패 건수 요약 로깅
        self._logger.info(
            f"[Gold Data Mart Pipeline 요약 리포트] task={self._task_name} "
            f"(task_id={self._workflow_config.task_id}) | date={execution_date} | "
            f"status={status} | evaluated_days={evaluated_days} | "
            f"tables(ok={success}, fail={fail})"
        )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_table_search_days(
    workflow_config: GoldDataMartWorkflowConfig,
    table_name: str,
) -> int:
    """Feature Store 테이블별 역산 판독 일수(market은 소급 확정 타겟 버퍼 하한 보장)를 산출한다."""
    # 1. 교차 도메인 테이블은 max_search_days 적용, 도메인 테이블은 resolve_search_days 위임
    if table_name == FEATURE_STORE_TABLE_CROSS_DOMAIN:
        return int(workflow_config.max_search_days)
    search_days = int(workflow_config.resolve_search_days(table_name))
    # 2. 앵커 시세(market)는 소급 확정 타겟 판독 안전 하한(target_retroactive_buffer_days) 이상 보장
    if table_name == "market":
        return max(search_days, int(workflow_config.target_retroactive_buffer_days))
    return search_days


def _evaluate_feature_store_completeness(
    expected_tables: Collection[str],
    loaded_frames: Mapping[str, pd.DataFrame],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """기대 테이블 대비 누락 테이블과 비공백 실제 판독 테이블 목록을 단일 기준으로 정렬 반환한다."""
    # 1. 비어 있지 않은 실제 판독 테이블 집합 확정 후 기대 테이블과의 차집합 계산
    present_tables = {
        table_name
        for table_name, frame in loaded_frames.items()
        if frame is not None and not (isinstance(frame, pd.DataFrame) and frame.empty)
    }
    missing_tables = tuple(sorted(set(expected_tables) - present_tables))
    return missing_tables, tuple(sorted(present_tables))


def _count_evaluated_days(mart_tables: Mapping[str, pd.DataFrame]) -> int:
    """산출된 Data Mart 테이블(features 우선, 부재 시 전체 합집합)의 고유 평가 거래일 수를 계산한다."""
    # 1. features 테이블이 존재하면 평가 구간 거래일 축을 우선 집계(소급 확정 targets 날짜 혼입 방지)
    features_df = mart_tables.get(DATA_MART_TABLE_FEATURES)
    target_frames = (
        (features_df,)
        if features_df is not None and not features_df.empty and COL_TRADE_DATE in features_df.columns
        else tuple(mart_tables.values())
    )
    unique_dates: set[pd.Timestamp] = set()
    for frame in target_frames:
        if COL_TRADE_DATE in frame.columns and not frame.empty:
            normalized = normalize_trade_date_series(frame[COL_TRADE_DATE]).dropna()
            unique_dates.update(normalized.unique())
    return len(unique_dates)


def _log_preprocessing_summary_if_recorded(
    preprocessor_service: PreprocessorService | None,
) -> None:
    """전처리 실행 메트릭이 실제로 1회 이상 기록된 경우에만 요약 리포트를 출력한다."""
    # 1. 미활성화 또는 빈 메트릭 레지스트리(전처리 미호출 구간) 시 불필요한 warning 출력 생략
    if preprocessor_service is None:
        return
    registry = getattr(preprocessor_service, "_job_metrics_registry", None)
    if isinstance(registry, Mapping) and not registry:
        return
    log_fn = getattr(preprocessor_service, "log_preprocessing_summary", None)
    if callable(log_fn):
        log_fn()
