"""Gold 레이어(통합 Silver 월별 범위 판독 → 교차 도메인 지표 → 단일 확정 전처리 → 월별 마트 Upsert) 오케스트레이터."""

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
    compute_cross_domain_indicators,
    pivot_silver_tables_to_wide,
)
from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import TransformedDTO
from src.config.schemas.pipeline import DomainIndicatorConfig, GoldWorkflowConfig
from src.exceptions import (
    AriaError,
    ConfigErrorCode,
    ConfigurationError,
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
from src.pipeline.protocols import (
    LoaderServiceProtocol,
    PreprocessorServiceProtocol,
    ReaderServiceProtocol,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
MASK_ARTIFACT_KEYS: tuple[str, ...] = (  # persist_masks=True 시 영속화할 통계 진단 마스크 아티팩트 키
    "missing_indicator_mask",
    "target_sample_weights",
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class GoldPipeline(AbstractPipeline):
    """다중 시장 Silver Long 원장을 범위 판독·통합해 단일 정제 마트로 월별 Upsert하는 파이프라인.

    Attributes:
        _workflow_config (GoldWorkflowConfig): Gold 워크플로우 정책(lookback/max_search, target_subpath 등).
        _reader_service (ReaderServiceProtocol): Silver 월별 범위 판독 서비스.
        _preprocessor_service (PreprocessorServiceProtocol): 확정 전처리 정책 실행 서비스.
        _loader_service (LoaderServiceProtocol[TransformedDTO]): Gold 월별 Upsert 적재 서비스.
        _upstream_markets (tuple[str, ...]): 통합 대상 상류 시장 목록(예: ``("asia", "global", "crypto")``).
        _indicators (dict[str, DomainIndicatorConfig]): 교차 시장(scope='cross') 도메인 지표 정책 매핑.
        _partition_cols (tuple[str, ...]): 타겟 데이터셋 Hive 날짜 파티션 컬럼 목록.
    """

    def __init__(
        self,
        task_name: str,
        workflow_config: GoldWorkflowConfig,
        reader_service: ReaderServiceProtocol,
        preprocessor_service: PreprocessorServiceProtocol,
        loader_service: LoaderServiceProtocol[TransformedDTO],
        *,
        upstream_markets: Sequence[str],
        indicators: Mapping[str, DomainIndicatorConfig] | None = None,
        partition_cols: Sequence[str] = MONTHLY_DATE_PARTITION_COLS,
        max_read_workers: int = 8,
    ) -> None:
        """GoldPipeline 인스턴스를 초기화한다.

        Args:
            task_name (str): 워크플로우 고유 식별자.
            workflow_config (GoldWorkflowConfig): Gold 워크플로우 설정 모델.
            reader_service (ReaderServiceProtocol): 주입된 데이터 판독 서비스.
            preprocessor_service (PreprocessorServiceProtocol): 주입된 전처리 서비스.
            loader_service (LoaderServiceProtocol[TransformedDTO]): 주입된 적재 서비스.
            upstream_markets (Sequence[str]): 통합 대상 상류 시장 목록.
            indicators (Mapping[str, DomainIndicatorConfig] | None, optional): 도메인 파생 지표 설정 매핑.
            partition_cols (Sequence[str], optional): 타겟 Parquet 날짜 파티션 컬럼 목록.
            max_read_workers (int, optional): 다중 시장 Silver 병렬 판독 워커 스레드 상한. 기본값 8.

        Raises:
            ConfigurationError: 유효한 상류 시장(upstream_markets)이 1개도 없는 경우.
        """
        # 1. 부모 초기화 및 의존 서비스·통합 시장(비공백 Fail-Fast)·지표·파티션 정책 바인딩
        super().__init__(task_name=task_name)
        self._workflow_config = workflow_config
        self._reader_service = reader_service
        self._preprocessor_service = preprocessor_service
        self._loader_service = loader_service
        self._upstream_markets: tuple[str, ...] = tuple(
            dict.fromkeys(m.strip().lower() for m in upstream_markets if isinstance(m, str) and m.strip())
        )
        if not self._upstream_markets:
            raise ConfigurationError(
                "GoldPipeline 초기화 실패: 최소 1개 이상의 유효한 upstream_markets가 필요합니다.",
                key_name="upstream_markets",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )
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
        """기준일(또는 백필 구간) Silver 원장을 통합·전처리해 Gold 마트에 월별 Upsert한다.

        Args:
            execution_date (str | None, optional): 처리 대상 거래 기준일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            dict[str, Any]: Gold 배치 실행 요약 및 상태 리포트.
        """
        try:
            # 1. 처리 대상 거래 기준일(단일 파싱으로 자정 경계 경합 차단) 또는 구간 백필 범위 확정
            date_range = parse_date_range(start_date, end_date)
            if date_range is not None:
                eval_start, eval_end = date_range
            else:
                single_dt = parse_execution_date(execution_date)
                eval_start, eval_end = single_dt, single_dt
            target_date_str = eval_end.strftime("%Y%m%d")
            weekday_str = WEEKDAY_NAMES[eval_end.weekday()]
            self._logger.info(
                f"[{self._task_name}] Gold 통합 마트 파이프라인을 시작합니다. "
                f"(평가 구간: {eval_start:%Y%m%d}~{eval_end:%Y%m%d} ({weekday_str}), "
                f"통합 시장: {list(self._upstream_markets)})"
            )

            # 2. Silver 3개 Long 원장을 월별 파티션 범위 판독으로 1회 일괄 수집 (미래 누수 차단)
            fetch_start = eval_start - datetime.timedelta(days=self._workflow_config.max_search_days)
            try:
                ohlcv_df, macro_df, indicators_df = await asyncio.to_thread(
                    self._read_silver_tables_range,
                    fetch_start=fetch_start,
                    fetch_end=eval_end,
                )
            finally:
                self._reader_service.log_batch_summary()

            # 3. 통합 Wide 피벗 및 교차 시장(scope='cross') 타겟 독립적 도메인 지표 결합
            wide_df = pivot_silver_tables_to_wide(ohlcv_df, macro_df, indicators_df)
            if wide_df.empty:
                return self._return_empty(target_date_str, "대상 윈도우 범위 내 Silver 원장 데이터가 전무합니다.")

            wide_df = _filter_up_to_date(wide_df, eval_end)
            wide_df = compute_cross_domain_indicators(wide_df, self._indicators)

            # 4. 평가 대상 실제 거래일 선별 (일배치 휴장일 재전처리·중복 적재 원천 차단)
            eval_timestamps = _select_eval_timestamps(
                wide_df.index,
                eval_start=eval_start,
                eval_end=eval_end,
                is_range_mode=date_range is not None,
            )
            if not eval_timestamps:
                return self._return_empty(
                    target_date_str,
                    f"평가 기준({eval_start:%Y%m%d}~{eval_end:%Y%m%d})에 신규 Silver 거래 데이터가 없습니다(휴장일).",
                )

            # 5. 각 평가 거래일마다 과거 lookback_trading_days 인과 슬라이딩 윈도우로 전처리 실행·누적
            aggregated_artifacts = _run_sliding_preprocessing(
                wide_df=wide_df,
                eval_timestamps=eval_timestamps,
                lookback_trading_days=self._workflow_config.lookback_trading_days,
                preprocessor_service=self._preprocessor_service,
            )
            self._preprocessor_service.log_preprocessing_summary()

            # 6. 확정 단일 전처리 마트 및 선택적 통계 마스크 월별 Atomic PUT Upsert 적재
            bucket_success, persisted_masks, fail_count, job_details = await self._upsert_gold_artifacts(
                aggregated_artifacts=aggregated_artifacts,
                target_date_str=target_date_str,
            )
            self._loader_service.log_batch_summary()

            if fail_count > 0 or bucket_success == 0:
                self._log_summary(
                    target_date_str,
                    STATUS_FAIL_PROCESS,
                    evaluated_days=len(eval_timestamps),
                    success=bucket_success,
                    persisted_masks=persisted_masks,
                    fail=fail_count,
                )
                failed_buckets = [detail for detail in job_details if detail["status"] != STATUS_SUCCESS]
                error_message = (
                    f"Gold 마트 적재 실패 ({fail_count}건 실패 / "
                    f"버킷 {bucket_success}건·마스크 {persisted_masks}건 성공)"
                    if fail_count > 0
                    else "전처리 산출물에 적재 대상 bucket_* 아티팩트가 0건입니다."
                )
                return {
                    "status": STATUS_FAIL_PROCESS,
                    "task_name": self._task_name,
                    "execution_date": target_date_str,
                    "evaluated_days": len(eval_timestamps),
                    "success": bucket_success,
                    "persisted_masks": persisted_masks,
                    "fail": fail_count,
                    "details": job_details,
                    "error_info": {"message": error_message, "failed_buckets": failed_buckets},
                }

            self._log_summary(
                target_date_str,
                STATUS_SUCCESS,
                evaluated_days=len(eval_timestamps),
                success=bucket_success,
                persisted_masks=persisted_masks,
                fail=fail_count,
            )
            return {
                "status": STATUS_SUCCESS,
                "task_name": self._task_name,
                "execution_date": target_date_str,
                "evaluated_days": len(eval_timestamps),
                "total_buckets": bucket_success,
                "persisted_masks": persisted_masks,
                "details": job_details,
            }
        except (ConfigurationError, ReaderError, PreprocessorError) as exc:
            self._logger.error(f"[{self._task_name}] Gold 파이프라인 처리 단계 오류 발생: {exc}")
            return {"status": STATUS_FAIL_PROCESS, "task_name": self._task_name, "error_info": exc.to_dict()}
        except Exception as exc:
            self._logger.exception(f"[{self._task_name}] Gold 오케스트레이터 시스템 오류 발생")
            unexpected = AriaError(
                message=f"Gold 파이프라인 시스템 런타임 크래시: {exc}",
                original_exception=exc,
                should_retry=False,
            )
            return {"status": STATUS_SYSTEM_ERROR, "task_name": self._task_name, "error_info": unexpected.to_dict()}

    def _read_silver_tables_range(
        self,
        *,
        fetch_start: datetime.date,
        fetch_end: datetime.date,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """모든 상류 시장의 Silver 3개 원장을 월별 파티션 범위 판독으로 병렬 수집해 결합한다."""
        # 1. (테이블명, 시장) 조합별 범위 판독 태스크 목록 조립
        table_names = (
            SILVER_TABLE_MARKET_OHLCV,
            SILVER_TABLE_MACRO_SERIES,
            SILVER_TABLE_DOMAIN_INDICATORS,
        )
        read_tasks = [
            (table_name, market)
            for table_name in table_names
            for market in self._upstream_markets
        ]
        source_layer = self._workflow_config.source_dataset

        def _fetch_one(item: tuple[str, str]) -> tuple[str, pd.DataFrame]:
            table_name, market = item
            subpath = f"{table_name}/market={market}"
            df = self._reader_service.read_date_range(
                subpath=subpath,
                start_date=fetch_start,
                end_date=fetch_end,
                source_layer=source_layer,
                date_col=COL_TRADE_DATE,
            )
            return table_name, df

        # __init__에서 upstream_markets >= 1을 보장하므로 read_tasks는 항상 3개 이상
        with ThreadPoolExecutor(max_workers=min(self._max_read_workers, len(read_tasks))) as executor:
            results = list(executor.map(_fetch_one, read_tasks))

        # 2. 테이블별 비어 있지 않은 프레임만 concat 결합
        grouped: dict[str, list[pd.DataFrame]] = defaultdict(list)
        for table_name, df in results:
            if not df.empty:
                grouped[table_name].append(df)

        def _concat_table(name: str) -> pd.DataFrame:
            parts = grouped.get(name, [])
            return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

        return (
            _concat_table(SILVER_TABLE_MARKET_OHLCV),
            _concat_table(SILVER_TABLE_MACRO_SERIES),
            _concat_table(SILVER_TABLE_DOMAIN_INDICATORS),
        )

    async def _upsert_gold_artifacts(
        self,
        *,
        aggregated_artifacts: dict[str, pd.DataFrame],
        target_date_str: str,
    ) -> tuple[int, int, int, list[dict[str, Any]]]:
        """전처리된 마트 및 진단 마스크를 고정 논리 경로에 월별 Atomic PUT Upsert로 병렬 적재한다."""
        # 1. bucket_* 마트 프레임 선별 (단일 확정 정책이면 전략명 없는 고정 target_subpath 사용)
        bucket_items = [
            (key, df)
            for key, df in aggregated_artifacts.items()
            if key.startswith("bucket_") and isinstance(df, pd.DataFrame) and not df.empty
        ]
        if not bucket_items:
            return 0, 0, 0, []

        base_subpath = self._workflow_config.target_subpath
        is_single_policy = len(bucket_items) == 1
        load_specs: list[tuple[str, pd.DataFrame, str, bool]] = [
            (
                artifact_key,
                artifact_df,
                base_subpath if is_single_policy else f"{base_subpath}/{artifact_key}",
                False,
            )
            for artifact_key, artifact_df in bucket_items
        ]

        # 2. persist_masks 활성화 시 통계 진단 마스크 아티팩트 적재 대상 추가
        if self._workflow_config.persist_masks:
            for mask_key in MASK_ARTIFACT_KEYS:
                mask_df = aggregated_artifacts.get(mask_key)
                if isinstance(mask_df, pd.DataFrame) and not mask_df.empty:
                    load_specs.append(
                        (mask_key, mask_df, f"{base_subpath}_masks/{mask_key}", True)
                    )

        # 3. 마트·마스크 월별 Upsert 병렬 실행 및 결과 집계
        tasks = [
            asyncio.create_task(
                self._upsert_single_artifact(
                    artifact_key=artifact_key,
                    artifact_df=artifact_df,
                    table_path=table_path,
                    target_date_str=target_date_str,
                )
            )
            for artifact_key, artifact_df, table_path, _ in load_specs
        ]
        try:
            outcomes = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        bucket_success = 0
        persisted_masks = 0
        fail_count = 0
        job_details: list[dict[str, Any]] = []
        for (_, _, _, is_mask), (loaded_ok, detail) in zip(load_specs, outcomes, strict=True):
            job_details.append(detail)
            if loaded_ok:
                if is_mask:
                    persisted_masks += 1
                else:
                    bucket_success += 1
            else:
                fail_count += 1
        return bucket_success, persisted_masks, fail_count, job_details

    async def _upsert_single_artifact(
        self,
        *,
        artifact_key: str,
        artifact_df: pd.DataFrame,
        table_path: str,
        target_date_str: str,
    ) -> tuple[bool, dict[str, Any]]:
        """단일 Gold 아티팩트의 trade_date 보존·파티셔닝 후 월별 Atomic PUT Upsert를 실행한다."""
        # 1. trade_date 본문 컬럼 승격 → 월별 파티션 컬럼 부착 → 워커 스레드 Upsert 적재
        try:
            preserved_df = _preserve_trade_date_column(artifact_df)
            export_df = attach_date_partitions(
                preserved_df,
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
                    "job_id": artifact_key,
                    "write_mode": WRITE_MODE_UPSERT_MONTHLY,
                    "upsert_keys": (COL_TRADE_DATE,),
                    "sort_by": (COL_TRADE_DATE,),
                },
            )
            is_loaded = await asyncio.to_thread(self._loader_service.execute_load, gold_dto)
            if is_loaded:
                return True, {"bucket_id": artifact_key, "table_path": table_path, "status": STATUS_SUCCESS, "error": None}
            return False, {
                "bucket_id": artifact_key,
                "table_path": table_path,
                "status": STATUS_FAIL_LOAD,
                "error": "Gold Parquet Upsert 반환 False",
            }
        except ConfigurationError:
            raise
        except LoaderError as exc:
            return False, {"bucket_id": artifact_key, "table_path": table_path, "status": STATUS_FAIL_LOAD, "error": exc.to_dict()}
        except Exception as exc:
            self._logger.exception(f"[{self._task_name}] 아티팩트 '{artifact_key}' 적재 중 미정의 오류 발생")
            return False, {"bucket_id": artifact_key, "table_path": table_path, "status": STATUS_FAIL_UNKNOWN, "error": str(exc)}

    def _return_empty(self, target_date_str: str, reason: str) -> dict[str, Any]:
        """평가 대상 데이터가 없을 때 요약 로깅과 표준 STATUS_EMPTY 리포트를 반환한다."""
        # 1. 공백 요약 로깅 및 조기 반환
        self._log_summary(
            target_date_str,
            STATUS_EMPTY,
            evaluated_days=0,
            success=0,
            persisted_masks=0,
            fail=0,
        )
        self._logger.warning(f"[{self._task_name}] {reason} 적재를 생략하고 조기 종료합니다.")
        return {
            "status": STATUS_EMPTY,
            "task_name": self._task_name,
            "execution_date": target_date_str,
            "evaluated_days": 0,
        }

    def _log_summary(
        self,
        execution_date: str,
        status: str,
        *,
        evaluated_days: int,
        success: int,
        persisted_masks: int,
        fail: int,
    ) -> None:
        """Gold 배치 실행 핵심 지표를 구조화된 요약 리포트로 출력한다."""
        # 1. 기준일·평가 거래일 수·마트/마스크 적재 건수 요약 로깅
        self._logger.info(
            f"[Gold Pipeline 요약 리포트] task={self._task_name} | date={execution_date} | "
            f"status={status} | evaluated_days={evaluated_days} | "
            f"marts(ok={success}, fail={fail}) | masks={persisted_masks}"
        )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _filter_up_to_date(wide_df: pd.DataFrame, max_date: datetime.date) -> pd.DataFrame:
    """통합 Wide DataFrame에서 평가 종료일 이후 미래 거래일 행을 원천 차단한다."""
    # 1. DatetimeIndex 기준 max_date 이하 행만 보존
    max_ts = pd.Timestamp(max_date)
    return wide_df.loc[wide_df.index <= max_ts].copy()


def _select_eval_timestamps(
    index: pd.Index,
    *,
    eval_start: datetime.date,
    eval_end: datetime.date,
    is_range_mode: bool,
) -> list[pd.Timestamp]:
    """일배치(정확 일치) 또는 구간 백필(범위 내 실제 거래일) 평가 타임스탬프 목록을 선별한다."""
    # 1. 일배치는 eval_end 당일 실제 거래 행이 존재할 때만 평가(휴장일 중복 적재 차단)
    start_ts = pd.Timestamp(eval_start)
    end_ts = pd.Timestamp(eval_end)
    if not is_range_mode:
        return [end_ts] if end_ts in index else []

    # 2. 구간 백필은 [eval_start, eval_end] 구간에 실존하는 거래일 전체를 오름차순 반환
    mask = (index >= start_ts) & (index <= end_ts)
    return list(index[mask])


def _run_sliding_preprocessing(
    *,
    wide_df: pd.DataFrame,
    eval_timestamps: list[pd.Timestamp],
    lookback_trading_days: int,
    preprocessor_service: PreprocessorServiceProtocol,
) -> dict[str, pd.DataFrame]:
    """각 평가 거래일별 과거 lookback_trading_days 인과 슬라이딩 윈도우로 전처리를 실행·누적한다."""
    # 1. 각 거래일 t에 대해 wide_df[:t].tail(lookback_trading_days)로 미래 누수 없이 1행씩 산출
    collected: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for eval_ts in eval_timestamps:
        window_df = wide_df.loc[:eval_ts].tail(lookback_trading_days)
        if window_df.empty:
            continue
        day_artifacts = preprocessor_service.execute_preprocessing_job(market_data=window_df)
        for key, frame in day_artifacts.items():
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                collected[key].append(frame)

    # 2. 누적된 일별 1행 프레임을 아티팩트 키별 단일 시계열 DataFrame으로 결합
    return {
        key: pd.concat(frames, axis=0).sort_index(kind="mergesort")
        for key, frames in collected.items()
        if frames
    }


def _preserve_trade_date_column(artifact_df: pd.DataFrame) -> pd.DataFrame:
    """DatetimeIndex 또는 trade_date 인덱스를 본문 컬럼으로 승격해 index=False 적재 시 유실을 방지한다."""
    # 1. 이미 trade_date 본문 컬럼이 존재하거나 날짜 기반 인덱스가 아니면 그대로 반환
    if COL_TRADE_DATE in artifact_df.columns:
        return artifact_df
    if not (
        isinstance(artifact_df.index, pd.DatetimeIndex)
        or artifact_df.index.name == COL_TRADE_DATE
    ):
        return artifact_df

    # 2. 인덱스명을 trade_date로 통일(이름이 None인 경우 포함)한 뒤 본문 컬럼으로 승격
    preserved = artifact_df.copy()
    if preserved.index.name != COL_TRADE_DATE:
        preserved.index = preserved.index.rename(COL_TRADE_DATE)
    return preserved.reset_index()
