"""src.pipeline(AbstractPipeline · BronzePipeline · SilverPipeline · GoldPipeline) 단위 테스트."""

import asyncio
import datetime
import logging
import math
from collections.abc import Iterator
from types import TracebackType
from typing import Any, Self

import pandas as pd
import pytest

from src.common.dtos import ExtractedDTO, ResolvedJobSpec
from src.common.log import LogManager
from src.config.schemas.pipeline import (
    BronzeWorkflowConfig,
    DomainIndicatorConfig,
    GoldWorkflowConfig,
    SchemaPolicyConfig,
    SilverWorkflowConfig,
    WorkflowSelectorConfig,
)
from src.exceptions import (
    AriaError,
    ConfigErrorCode,
    ConfigurationError,
    ExtractorError,
    LoaderError,
    ReaderError,
    TransformerError,
)
from src.loader.providers.s3_parquet_loader import WRITE_MODE_UPSERT_MONTHLY
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY,
    STATUS_EMPTY_JOBS,
    STATUS_FAIL_LOAD,
    STATUS_FAIL_PROCESS,
    STATUS_FAIL_UNKNOWN,
    STATUS_SUCCESS,
    STATUS_SYSTEM_ERROR,
    attach_date_partitions,
    parse_date_range,
    parse_execution_date,
)
from src.pipeline.bronze_pipeline import STATUS_FAIL_EXTRACT, BronzePipeline
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_EMPTY,
    MANIFEST_GOLD_FAILED,
    MANIFEST_GOLD_SUCCESS,
    MANIFEST_JOB_EMPTY,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    MANIFEST_SILVER_EMPTY,
    MANIFEST_SILVER_FAILED,
    MANIFEST_SILVER_SUCCESS,
    BronzeRunManifest,
    GoldRunManifest,
    JobRunRecord,
    SilverRunManifest,
    SourceBundleRecord,
    build_gold_manifest_key,
)
from src.pipeline.gold_pipeline import GoldPipeline
from src.pipeline.silver_pipeline import (
    STATUS_FAIL_READ,
    STATUS_FAIL_TRANSFORM,
    STATUS_SKIPPED_EMPTY,
    SilverPipeline,
)
from src.transformer.transformer_service import TransformerService


# ==============================================================================
# Shared Lightweight Protocol Doubles
# ==============================================================================
def _make_spec(
    job_id: str,
    *,
    source_id: str = "src_a",
    provider: str = "KIS",
    schema_id: str = "kis",
    asset_class: str = "market",
    frequency: str = "D",
    schedule_group: str = "asia",
    instrument_type: str | None = None,
) -> ResolvedJobSpec:
    return ResolvedJobSpec(
        job_id=job_id,
        source_id=source_id,
        provider=provider,
        schema_id=schema_id,
        path="/",
        tr_id=None,
        domain=None,
        chunk_size=100,
        base_date="20200101",
        frequency=frequency,
        canonical_key=job_id.upper(),
        asset_class=asset_class,
        schedule_group=schedule_group,
        instrument_type=instrument_type,
    )


class _SpyLoaderSvc:
    """적재 DTO 기록, target key 결정론 반환, 선택적 실패 주입용 Protocol 더블."""

    def __init__(
        self,
        fail_source_id: str | None = None,
        return_false: bool = False,
        table_outcomes: dict[str, bool | Exception] | None = None,
    ) -> None:
        self._fail_source_id = fail_source_id
        self._return_false = return_false
        self._table_outcomes: dict[str, bool | Exception] = table_outcomes or {}
        self.loaded_dtos: list[Any] = []
        self.summary_calls: int = 0

    def execute_load(self, dto: Any) -> bool:
        self.loaded_dtos.append(dto)
        if self._fail_source_id and dto.meta.get("source_id") == self._fail_source_id:
            raise LoaderError("load boom")
        table_path = dto.meta.get("table_path")
        if table_path in self._table_outcomes:
            outcome = self._table_outcomes[table_path]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return not self._return_false

    def resolve_target_key(self, dto: Any) -> str:
        sid = dto.meta.get("source_id") or dto.meta.get("job_id") or "bundle"
        dt = dto.meta.get("partition_date") or "20260515"
        return f"bronze/api_raw/source={sid}/{sid}_{dt}.jsonl.zst"

    def log_batch_summary(self) -> None:
        self.summary_calls += 1


class _InMemoryManifestStore:
    """Bronze ↔ Silver 매니페스트 핸드오프 검증용 인메모리 저장소 더블."""

    def __init__(self, preset: BronzeRunManifest | None = None) -> None:
        self.saved: list[BronzeRunManifest] = []
        self.load_calls: list[dict[str, Any]] = []
        self._preset = preset

    def save_manifest(self, manifest: BronzeRunManifest) -> str:
        self.saved.append(manifest)
        self._preset = manifest
        return f"bronze/api_raw/_manifests/workflow={manifest.workflow_id}/date={manifest.execution_date}/manifest.json"

    def load_manifest(
        self,
        workflow_id: str,
        execution_date: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> BronzeRunManifest | None:
        self.load_calls.append(
            {
                "workflow_id": workflow_id,
                "execution_date": execution_date,
                "start_date": start_date,
                "end_date": end_date,
            }
        )
        return self._preset


class _InMemorySilverManifestStore:
    """Silver ↔ Gold 매니페스트 영속화·조회 검증용 인메모리 저장소 더블."""

    def __init__(
        self,
        manifests: dict[str, SilverRunManifest | None] | None = None,
        *,
        prefix: str = "silver",
        fail_on_save: bool = False,
        fail_on_load: bool = False,
    ) -> None:
        self._manifests: dict[str, SilverRunManifest | None] = dict(manifests or {})
        self._prefix = prefix
        self._fail_on_save = fail_on_save
        self._fail_on_load = fail_on_load
        self.saved: list[SilverRunManifest] = []
        self.load_calls: list[dict[str, Any]] = []

    @property
    def prefix(self) -> str:
        return self._prefix

    def save_silver_manifest(self, manifest: SilverRunManifest) -> str:
        if self._fail_on_save:
            raise LoaderError("silver manifest save failed")
        self.saved.append(manifest)
        self._manifests[manifest.workflow_id] = manifest
        return f"silver/_manifests/workflow={manifest.workflow_id}/date={manifest.execution_date}/manifest.json"

    def load_silver_manifest(
        self,
        workflow_id: str,
        execution_date: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> SilverRunManifest | None:
        self.load_calls.append(
            {
                "workflow_id": workflow_id,
                "execution_date": execution_date,
                "start_date": start_date,
                "end_date": end_date,
            }
        )
        if self._fail_on_load:
            raise ReaderError(f"silver manifest read boom ({workflow_id})")
        return self._manifests.get(workflow_id)


class _InMemoryGoldManifestStore:
    """Gold 매니페스트 영속화·저장 실패 검증용 인메모리 저장소 더블."""

    def __init__(
        self,
        *,
        prefix: str = "gold/feature_store",
        fail_on_save: bool = False,
    ) -> None:
        self._prefix = prefix
        self._fail_on_save = fail_on_save
        self.saved: list[GoldRunManifest] = []

    @property
    def prefix(self) -> str:
        return self._prefix

    def save_gold_manifest(self, manifest: GoldRunManifest) -> str:
        if self._fail_on_save:
            raise LoaderError("gold manifest save failed")
        self.saved.append(manifest)
        return build_gold_manifest_key(
            self._prefix,
            manifest.workflow_id,
            manifest.execution_date,
            start_date=manifest.start_date,
            end_date=manifest.end_date,
        )


# ==============================================================================
# 1. AbstractPipeline 공용 유틸(parse_execution_date · parse_date_range · attach_date_partitions)
# ==============================================================================
def test_abstract_pipeline_date_parsers_and_attach_date_partitions() -> None:
    # 준비 (Arrange) — 거래일 컬럼 · DatetimeIndex · 빈 DatetimeIndex · 날짜 부재 DataFrame
    df_col = pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "close": [2600.0]})
    df_idx = pd.DataFrame({"close": [2600.0]}, index=pd.DatetimeIndex(["2026-05-14"]))
    df_empty_idx = pd.DataFrame({"close": pd.Series(dtype=float)}, index=pd.DatetimeIndex([], name="trade_date"))
    df_no_date = pd.DataFrame({"close": [2600.0]})

    # 실행 (Act)
    parsed = parse_execution_date(" 20260515 ")
    parsed_none_range = parse_date_range(None, None)
    parsed_valid_range = parse_date_range("20260501", "20260515")
    part_from_col = attach_date_partitions(df_col, partition_cols=["year", "month"])
    part_from_idx = attach_date_partitions(df_idx, partition_cols=["year", "month", "day"])
    part_empty_idx = attach_date_partitions(df_empty_idx, partition_cols=["year", "month"])
    part_fallback = attach_date_partitions(df_no_date, fallback_date="20260514", partition_cols=["year"])
    part_noop = attach_date_partitions(df_no_date, partition_cols=[])
    with pytest.raises(ConfigurationError) as exc_bad_date:
        parse_execution_date("20260230")
    with pytest.raises(ConfigurationError) as exc_half_range:
        parse_date_range("20260501", None)
    with pytest.raises(ConfigurationError) as exc_rev_range:
        parse_date_range("20260520", "20260515")
    with pytest.raises(KeyError) as exc_no_date:
        attach_date_partitions(df_no_date, partition_cols=["year"])

    # 검증 (Assert)
    assert parsed == datetime.date(2026, 5, 15)
    assert parsed_none_range is None
    assert parsed_valid_range == (datetime.date(2026, 5, 1), datetime.date(2026, 5, 15))
    assert list(part_from_col[["year", "month"]].iloc[0]) == ["2026", "05"]
    assert list(part_from_idx[["year", "month", "day"]].iloc[0]) == ["2026", "05", "14"]
    assert list(part_empty_idx.columns) == ["close", "year", "month"] and part_empty_idx.empty
    assert part_fallback["year"].iloc[0] == "2026"
    assert list(part_noop.columns) == ["close"]
    assert exc_bad_date.value.error_code == ConfigErrorCode.INVALID_ENV
    assert exc_half_range.value.error_code == ConfigErrorCode.INVALID_ENV
    assert exc_rev_range.value.error_code == ConfigErrorCode.INVALID_ENV
    assert exc_no_date.value is not None


# ==============================================================================
# 2. BronzePipeline 소스 번들링 · Manifest 선행 저장 · EMPTY_MARKET · SLA 게이트 · RANGE 가드
# ==============================================================================
def test_bronze_pipeline_bundles_by_source_persists_manifest_and_enforces_sla_and_range_guards() -> None:
    # 준비 (Arrange) — 데이터 성공 · 휴장(0건) · 수집 실패 · 번들 적재 실패 혼합 시나리오
    class _DummyExtractorSvc:
        def __init__(self) -> None:
            self.recorded_params: list[tuple[str, dict[str, Any]]] = []

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            return None

        async def extract_job(self, job_id: str, override_params: dict[str, Any] | None = None) -> ExtractedDTO:
            self.recorded_params.append((job_id, dict(override_params or {})))
            if job_id == "fail_extract":
                raise ExtractorError("extract boom")
            if job_id == "config_boom":
                raise ConfigurationError("bad config", error_code=ConfigErrorCode.SCHEMA_VALIDATION)
            if job_id == "empty_holiday":
                return ExtractedDTO(data={"output2": [{}]}, meta={"source": "KIS", "job_id": job_id})
            return ExtractedDTO(
                data={"output2": [{"stck_bsop_date": "20260515"}]},
                meta={"source": "KIS", "job_id": job_id},
            )

        def log_batch_summary(self) -> None:
            return None

    def _make_bronze(
        specs: dict[str, ResolvedJobSpec],
        *,
        min_success_rate: float,
        extract_mode: str = "TODAY",
    ) -> tuple[BronzePipeline, _SpyLoaderSvc, _InMemoryManifestStore, _DummyExtractorSvc]:
        extractor = _DummyExtractorSvc()
        loader = _SpyLoaderSvc(fail_source_id="src_fail_load")
        manifest_store = _InMemoryManifestStore()
        pipe = BronzePipeline(
            task_name="bronze_daily_asia",
            workflow_config=BronzeWorkflowConfig(
                description="test bronze",
                layer="bronze",
                target_dataset="bronze",
                selector=WorkflowSelectorConfig(schedule_group="asia"),
                concurrency=2,
                min_success_rate=min_success_rate,
            ),
            extractor_service=extractor,
            loader_service=loader,
            job_specs=specs,
            manifest_store=manifest_store,
            extract_mode=extract_mode,
        )
        return pipe, loader, manifest_store, extractor

    mixed_specs = {
        "ok_job": _make_spec("ok_job", source_id="src_ok"),
        "empty_holiday": _make_spec("empty_holiday", source_id="src_ok"),
        "fail_extract": _make_spec("fail_extract", source_id="src_ok"),
        "fail_load": _make_spec("fail_load", source_id="src_fail_load"),
    }

    # 실행 (Act) — 1) 성공 2건(데이터1+휴장1)/총 4건 = 50% >= 40% 통과  2) 90% SLA 실패  3) run_batch extract_mode 런타임 오버라이드
    ok_pipe, ok_loader, ok_mstore, _ = _make_bronze(mixed_specs, min_success_rate=0.4)
    sla_pipe, _, sla_mstore, _ = _make_bronze(mixed_specs, min_success_rate=0.9)
    cfg_pipe, _, _, _ = _make_bronze({"config_boom": _make_spec("config_boom")}, min_success_rate=0.3)
    empty_pipe, _, _, _ = _make_bronze({}, min_success_rate=0.3)
    override_pipe, override_loader, override_mstore, override_ext = _make_bronze(
        {"ok_job": _make_spec("ok_job", source_id="src_ok")},
        min_success_rate=1.0,
        extract_mode="TODAY",
    )

    ok_summary = asyncio.run(ok_pipe.run_batch(execution_date="20260515"))
    override_summary = asyncio.run(
        override_pipe.run_batch(start_date="20260501", end_date="20260515", extract_mode="range")
    )
    empty_summary = asyncio.run(empty_pipe.run_batch(execution_date="20260515"))
    with pytest.raises(AriaError):
        asyncio.run(sla_pipe.run_batch(execution_date="20260515"))
    with pytest.raises(ConfigurationError):
        asyncio.run(cfg_pipe.run_batch(execution_date="20260515"))
    with pytest.raises(ConfigurationError) as exc_mode_conflict:
        asyncio.run(ok_pipe.run_batch(start_date="20260501", end_date="20260515"))

    # 검증 (Assert) — D-1 미차감("20260515"), source_id JSONL 번들링·실패 소스 미등록, 매니페스트 3상태·런타임 모드 오버라이드
    assert ok_summary["status"] == STATUS_SUCCESS
    assert (ok_summary["success"], ok_summary["data_jobs"], ok_summary["empty_jobs"], ok_summary["fail"]) == (2, 1, 1, 2)
    assert ok_summary["source_bundles"] == 1
    assert all(dto.meta["partition_date"] == "20260515" for dto in ok_loader.loaded_dtos)
    assert all(dto.meta["bundle_format"] == "jsonl" for dto in ok_loader.loaded_dtos)
    assert all(dto.meta["schedule_group"] == "asia" for dto in ok_loader.loaded_dtos)
    src_ok_dto = next(dto for dto in ok_loader.loaded_dtos if dto.meta["source_id"] == "src_ok")
    assert {env["job_id"] for env in src_ok_dto.data} == {"ok_job", "empty_holiday"}
    assert {d["job_id"]: d["status"] for d in ok_summary["details"]} == {
        "ok_job": STATUS_SUCCESS,
        "empty_holiday": STATUS_SUCCESS,
        "fail_extract": STATUS_FAIL_EXTRACT,
        "fail_load": STATUS_FAIL_LOAD,
    }
    assert len(ok_mstore.saved) == 1
    assert list(ok_mstore.saved[0].sources) == ["src_ok"]
    assert "src_fail_load" not in ok_mstore.saved[0].sources
    assert ok_mstore.saved[0].sources["src_ok"].s3_key == "bronze/api_raw/source=src_ok/src_ok_20260515.jsonl.zst"
    assert set(ok_mstore.saved[0].sources["src_ok"].job_ids) == {"ok_job", "empty_holiday"}
    assert ok_mstore.saved[0].empty_job_ids == ["empty_holiday"]
    assert ok_mstore.saved[0].failed_job_ids == ["fail_extract", "fail_load"]
    assert override_summary["status"] == STATUS_SUCCESS
    assert override_summary["extract_mode"] == "RANGE"
    assert override_summary["execution_date"] == "20260515"
    assert override_mstore.saved[0].extract_mode == "RANGE"
    assert override_mstore.saved[0].execution_date == "20260515"
    assert (override_mstore.saved[0].start_date, override_mstore.saved[0].end_date) == ("20260501", "20260515")
    assert override_ext.recorded_params[0][1]["EXTRACT_MODE"] == "RANGE"
    assert override_ext.recorded_params[0][1]["EXECUTION_DATE"] == "20260515"
    assert override_loader.loaded_dtos[0].meta["partition_date"] == "20260515"
    assert len(sla_mstore.saved) == 1  # SLA 예외 전 매니페스트 선행 영속화 확인
    assert empty_summary["status"] == STATUS_EMPTY_JOBS
    assert exc_mode_conflict.value.error_code == ConfigErrorCode.INVALID_ENV


def test_bronze_pipeline_range_mode_context_lifecycle_and_error_isolation() -> None:
    # 준비 (Arrange) — 컨텍스트 매니저 수명주기, RANGE 정상/누락 가드, 비-AriaError 수집·적재 장애 격리
    lifecycle_events: list[str] = []
    received_params: list[dict[str, Any]] = []

    class _LifecycleExtractorSvc:
        async def __aenter__(self) -> Self:
            lifecycle_events.append("enter")
            return self

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            lifecycle_events.append("exit")

        async def extract_job(self, job_id: str, override_params: dict[str, Any] | None = None) -> ExtractedDTO:
            received_params.append(dict(override_params or {}))
            if job_id == "crash_extract":
                raise RuntimeError("unexpected network crash")
            return ExtractedDTO(
                data={"output2": [{"stck_bsop_date": "20260515"}]},
                meta={"source": "KIS", "job_id": job_id},
            )

        def log_batch_summary(self) -> None:
            return None

    class _OutcomeLoaderSvc(_SpyLoaderSvc):
        def __init__(self, source_outcomes: dict[str, bool | Exception] | None = None) -> None:
            super().__init__()
            self._source_outcomes = source_outcomes or {}

        def execute_load(self, dto: Any) -> bool:
            self.loaded_dtos.append(dto)
            sid = dto.meta.get("source_id")
            if sid in self._source_outcomes:
                outcome = self._source_outcomes[sid]
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
            return True

    wf_global = BronzeWorkflowConfig(
        description="test bronze global",
        layer="bronze",
        target_dataset="bronze",
        selector=WorkflowSelectorConfig(schedule_group="global"),
        concurrency=2,
        min_success_rate=0.25,
    )
    range_loader = _OutcomeLoaderSvc()
    range_mstore = _InMemoryManifestStore()
    range_pipe = BronzePipeline(
        task_name="bronze_daily_global",
        workflow_config=wf_global,
        extractor_service=_LifecycleExtractorSvc(),
        loader_service=range_loader,
        job_specs={"j_ok": _make_spec("j_ok", source_id="src_ok", schedule_group="global")},
        manifest_store=range_mstore,
        extract_mode="RANGE",
    )

    err_loader = _OutcomeLoaderSvc(
        source_outcomes={
            "src_false": False,
            "src_crash": RuntimeError("s3 crash"),
        }
    )
    err_pipe = BronzePipeline(
        task_name="bronze_daily_global",
        workflow_config=wf_global,
        extractor_service=_LifecycleExtractorSvc(),
        loader_service=err_loader,
        job_specs={
            "j_ok": _make_spec("j_ok", source_id="src_ok", schedule_group="global"),
            "crash_extract": _make_spec("crash_extract", source_id="src_ok", schedule_group="global"),
            "j_false": _make_spec("j_false", source_id="src_false", schedule_group="global"),
            "j_crash": _make_spec("j_crash", source_id="src_crash", schedule_group="global"),
        },
    )
    cfg_load_pipe = BronzePipeline(
        task_name="bronze_daily_global",
        workflow_config=wf_global,
        extractor_service=_LifecycleExtractorSvc(),
        loader_service=_OutcomeLoaderSvc(
            source_outcomes={
                "src_cfg": ConfigurationError("bad bucket", error_code=ConfigErrorCode.SCHEMA_VALIDATION)
            }
        ),
        job_specs={"j_cfg": _make_spec("j_cfg", source_id="src_cfg", schedule_group="global")},
    )

    # 실행 (Act) — 1) async with + RANGE 백필 정상  2) 무효 모드·RANGE 날짜 누락 차단  3) 일반 예외·False 적재 격리·설정 오류 전파
    async def _run_range_in_context() -> dict[str, Any]:
        async with range_pipe:
            return await range_pipe.run_batch(start_date="20260501", end_date="20260515")

    range_summary = asyncio.run(_run_range_in_context())
    with pytest.raises(ConfigurationError) as exc_bad_mode:
        BronzePipeline("b_bad", wf_global, _LifecycleExtractorSvc(), _SpyLoaderSvc(), {}, extract_mode="BAD")
    with pytest.raises(ConfigurationError) as exc_range_missing:
        asyncio.run(range_pipe.run_batch(execution_date="20260515"))

    err_summary = asyncio.run(err_pipe.run_batch(execution_date="20260515"))
    with pytest.raises(ConfigurationError):
        asyncio.run(cfg_load_pipe.run_batch(execution_date="20260515"))

    # 검증 (Assert)
    assert lifecycle_events == ["enter", "exit"]
    assert range_summary["status"] == STATUS_SUCCESS
    assert range_summary["execution_date"] == "20260515"
    assert (range_summary["start_date"], range_summary["end_date"]) == ("20260501", "20260515")
    assert received_params[0]["EXECUTION_DATE"] == "20260515"
    assert received_params[0]["START_DATE"] == "20260501"
    assert received_params[0]["END_DATE"] == "20260515"
    assert range_loader.loaded_dtos[0].meta["partition_date"] == "20260515"
    assert range_loader.loaded_dtos[0].meta["schedule_group"] == "global"
    assert range_loader.loaded_dtos[0].meta["start_date"] == "20260501"
    assert range_loader.loaded_dtos[0].meta["end_date"] == "20260515"
    assert range_mstore.saved[0].execution_date == "20260515"
    assert range_mstore.saved[0].start_date == "20260501"
    assert range_mstore.saved[0].end_date == "20260515"
    assert exc_bad_mode.value.error_code == ConfigErrorCode.INVALID_ENV
    assert exc_range_missing.value.error_code == ConfigErrorCode.INVALID_ENV
    assert err_summary["manifest_key"] is None
    assert (err_summary["success"], err_summary["data_jobs"], err_summary["empty_jobs"], err_summary["fail"]) == (
        1,
        1,
        0,
        3,
    )
    assert {d["job_id"]: d["status"] for d in err_summary["details"]} == {
        "j_ok": STATUS_SUCCESS,
        "crash_extract": STATUS_FAIL_EXTRACT,
        "j_false": STATUS_FAIL_LOAD,
        "j_crash": STATUS_SYSTEM_ERROR,
    }


# ==============================================================================
# 3. SilverPipeline Manifest 게이트 · 5대 도메인 순수 원장 Upsert · 미래일 차단 · 장애 가드
# ==============================================================================
def test_silver_pipeline_builds_five_pure_domain_ledgers_upserts_by_market_filename_and_blocks_future_dates() -> None:
    # 준비 (Arrange) — 5대 도메인(macro · market[index/fx] · commodity · crypto · equity) + 휴장 + 미래 거래일
    kis_policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output1", "output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "stck_oprc": {"name": "open", "type": "float32"},
            "stck_hgpr": {"name": "high", "type": "float32"},
            "stck_lwpr": {"name": "low", "type": "float32"},
            "bstp_nmix_prpr": {"name": "close", "type": "float32"},
            "acml_vol": {"name": "volume", "type": "float64"},
            "acml_tr_pbmn": {"name": "trading_value", "type": "float64"},
        },
    )
    ecos_policy = SchemaPolicyConfig(
        provider="ECOS",
        payload_type="dict",
        explode_targets=["StatisticSearch.row"],
        columns={
            "TIME": {"name": "trade_date", "type": "date"},
            "DATA_VALUE": {"name": "value", "type": "float32"},
        },
    )
    upbit_policy = SchemaPolicyConfig(
        provider="UPBIT",
        payload_type="list",
        explode_targets=[],
        columns={
            "candle_date_time_utc": {"name": "trade_date", "type": "date"},
            "opening_price": {"name": "open", "type": "float32"},
            "high_price": {"name": "high", "type": "float32"},
            "low_price": {"name": "low", "type": "float32"},
            "trade_price": {"name": "close", "type": "float32"},
            "candle_acc_trade_volume": {"name": "volume", "type": "float64"},
            "candle_acc_trade_price": {"name": "trading_value", "type": "float64"},
        },
    )
    job_specs = {
        "ecos_10y": _make_spec("ecos_10y", source_id="ecos_daily", provider="ECOS", schema_id="ecos", asset_class="macro"),
        "kis_kospi": _make_spec(
            "kis_kospi", source_id="kis_mkt", provider="KIS", schema_id="kis", asset_class="market", instrument_type="index"
        ),
        "kis_usdkrw": _make_spec(
            "kis_usdkrw", source_id="kis_mkt", provider="KIS", schema_id="kis", asset_class="market", instrument_type="fx"
        ),
        "kis_holiday": _make_spec(
            "kis_holiday", source_id="kis_mkt", provider="KIS", schema_id="kis", asset_class="market", instrument_type="index"
        ),
        "kis_gold": _make_spec("kis_gold", source_id="kis_cmd", provider="KIS", schema_id="kis", asset_class="commodity"),
        "upbit_btc": _make_spec("upbit_btc", source_id="upbit_daily", provider="UPBIT", schema_id="upbit", asset_class="crypto"),
        "kis_samsung": _make_spec("kis_samsung", source_id="kis_eq", provider="KIS", schema_id="kis", asset_class="equity"),
    }
    transformer_svc = TransformerService(
        schemas={"kis": kis_policy, "ecos": ecos_policy, "upbit": upbit_policy},
        job_schema_map={jid: spec.schema_id for jid, spec in job_specs.items()},
    )
    manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T00:00:00+09:00",
        sources={
            "ecos_daily": SourceBundleRecord("ecos_daily", "ECOS", "bronze/ecos.jsonl.zst", ("ecos_10y",)),
            "kis_mkt": SourceBundleRecord("kis_mkt", "KIS", "bronze/kis_mkt.jsonl.zst", ("kis_kospi", "kis_usdkrw", "kis_holiday")),
            "kis_cmd": SourceBundleRecord("kis_cmd", "KIS", "bronze/kis_cmd.jsonl.zst", ("kis_gold",)),
            "upbit_daily": SourceBundleRecord("upbit_daily", "UPBIT", "bronze/upbit.jsonl.zst", ("upbit_btc",)),
            "kis_eq": SourceBundleRecord("kis_eq", "KIS", "bronze/kis_eq.jsonl.zst", ("kis_samsung",)),
        },
        jobs={
            "ecos_10y": JobRunRecord("ecos_10y", "ecos_daily", "ECOS", MANIFEST_JOB_SUCCESS, 1),
            "kis_kospi": JobRunRecord("kis_kospi", "kis_mkt", "KIS", MANIFEST_JOB_SUCCESS, 2),
            "kis_usdkrw": JobRunRecord("kis_usdkrw", "kis_mkt", "KIS", MANIFEST_JOB_SUCCESS, 1),
            "kis_holiday": JobRunRecord("kis_holiday", "kis_mkt", "KIS", MANIFEST_JOB_EMPTY, 0),
            "kis_gold": JobRunRecord("kis_gold", "kis_cmd", "KIS", MANIFEST_JOB_SUCCESS, 1),
            "upbit_btc": JobRunRecord("upbit_btc", "upbit_daily", "UPBIT", MANIFEST_JOB_SUCCESS, 1),
            "kis_samsung": JobRunRecord("kis_samsung", "kis_eq", "KIS", MANIFEST_JOB_SUCCESS, 1),
        },
    )

    def _kis_bar(dt: str, close: str) -> dict[str, str]:
        return {
            "stck_bsop_date": dt,
            "stck_oprc": close,
            "stck_hgpr": close,
            "stck_lwpr": close,
            "bstp_nmix_prpr": close,
            "acml_vol": "1000",
            "acml_tr_pbmn": "5000000",
        }

    bundle_map: dict[str, list[dict[str, Any]]] = {
        "bronze/ecos.jsonl.zst": [
            {
                "job_id": "ecos_10y",
                "payload": {
                    "StatisticSearch": {
                        "row": [
                            {"TIME": "20260513", "DATA_VALUE": "3.50"},  # 구간 백필 하한 미만 제외 검증용
                            {"TIME": "20260514", "DATA_VALUE": "3.55"},  # 구간 백필 하한 경계 포함 검증용
                            {"TIME": "20260515", "DATA_VALUE": "3.60"},
                            {"TIME": "20260516", "DATA_VALUE": "9.99"},  # 미래 거래일 차단 대상
                        ]
                    }
                },
            }
        ],
        "bronze/kis_mkt.jsonl.zst": [
            {
                "job_id": "kis_kospi",
                "payload": {
                    "rt_cd": "0",
                    "output1": {},
                    "output2": [
                        _kis_bar("20260515", "2650.5"),
                        _kis_bar("20260516", "9999.0"),  # 미래 거래일 차단 대상
                    ],
                },
            },
            {
                "job_id": "kis_usdkrw",
                "payload": {"rt_cd": "0", "output1": {}, "output2": [_kis_bar("20260515", "1375.0")]},
            },
        ],
        "bronze/kis_cmd.jsonl.zst": [
            {"job_id": "kis_gold", "payload": {"rt_cd": "0", "output1": {}, "output2": [_kis_bar("20260515", "2350.0")]}}
        ],
        "bronze/upbit.jsonl.zst": [
            {
                "job_id": "upbit_btc",
                "payload": [
                    {
                        "candle_date_time_utc": "2026-05-15T00:00:00",
                        "opening_price": 95000000.0,
                        "high_price": 96000000.0,
                        "low_price": 94500000.0,
                        "trade_price": 95500000.0,
                        "candle_acc_trade_volume": 120.5,
                        "candle_acc_trade_price": 11500000000.0,
                    }
                ],
            }
        ],
        "bronze/kis_eq.jsonl.zst": [
            {"job_id": "kis_samsung", "payload": {"rt_cd": "0", "output1": {}, "output2": [_kis_bar("20260515", "78000.0")]}}
        ],
    }

    class _BundleReaderSvc:
        def read_object_stream(
            self, s3_key: str, *, source_layer: str, batch_size: int = 10000, label: str = ""
        ) -> Iterator[Any]:
            yield bundle_map[s3_key]

        def read_stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
            return iter([])

        def log_batch_summary(self) -> None:
            return None

    loader_svc = _SpyLoaderSvc()
    loader_range = _SpyLoaderSvc()
    silver_wf = SilverWorkflowConfig(
        description="silver asia",
        layer="silver",
        upstream="bronze_daily_asia",
        source_dataset="bronze",
        target_dataset="silver",
    )
    silver = SilverPipeline(
        task_name="silver_daily_asia",
        workflow_config=silver_wf,
        reader_service=_BundleReaderSvc(),
        transformer_service=transformer_svc,
        loader_service=loader_svc,
        job_specs=job_specs,
        market="asia",
        manifest_store=_InMemoryManifestStore(preset=manifest),
    )
    range_bronze_mstore = _InMemoryManifestStore(preset=manifest)
    range_silver_mstore = _InMemorySilverManifestStore()
    silver_range = SilverPipeline(
        task_name="silver_daily_asia",
        workflow_config=silver_wf,
        reader_service=_BundleReaderSvc(),
        transformer_service=transformer_svc,
        loader_service=loader_range,
        job_specs=job_specs,
        market="asia",
        manifest_store=range_bronze_mstore,
        silver_manifest_store=range_silver_mstore,
    )

    # 실행 (Act) — 1) 단일 기준일(20260515) 5대 도메인 적재  2) 구간 백필(20260514~20260515) 하한·상한 경계 필터링
    summary = asyncio.run(silver.run_batch(execution_date="20260515"))
    range_summary = asyncio.run(silver_range.run_batch(start_date="20260514", end_date="20260515"))

    # 검증 (Assert) — 5대 순수 원장 월별 Upsert(파생 지표 미생성), filename="asia.parquet", instrument_type, 미래일·하한 경계 차단
    assert summary["status"] == STATUS_SUCCESS
    assert (summary["success_jobs"], summary["skip_jobs"], summary["fail_jobs"]) == (6, 1, 0)
    assert {d["job_id"]: d["status"] for d in summary["details"]}["kis_holiday"] == STATUS_SKIPPED_EMPTY
    assert summary["loaded_tables"] == {"macro": 3, "market": 2, "commodity": 1, "crypto": 1, "equity": 1}

    by_table = {dto.meta["table_path"]: dto for dto in loader_svc.loaded_dtos}
    assert set(by_table) == {"macro", "market", "commodity", "crypto", "equity"}
    assert "domain_indicators" not in by_table
    for dto in loader_svc.loaded_dtos:
        assert dto.meta["filename"] == "asia.parquet"
        assert dto.meta["write_mode"] == WRITE_MODE_UPSERT_MONTHLY
        assert dto.meta["upsert_keys"] == ("job_id", "trade_date")
        assert dto.meta["sort_by"] == ("trade_date", "job_id")
        assert {"year", "month"} <= set(dto.data.columns)
        assert "day" not in dto.data.columns
        assert set(zip(dto.data["year"], dto.data["month"], strict=True)) == {("2026", "05")}

    market_df = by_table["market"].data
    assert list(market_df["trade_date"]) == [pd.Timestamp("2026-05-15"), pd.Timestamp("2026-05-15")]
    market_by_job = market_df.set_index("job_id")
    assert market_by_job.loc["kis_kospi", "close"] == pytest.approx(2650.5)
    assert market_by_job.loc["kis_kospi", "instrument_type"] == "index"
    assert market_by_job.loc["kis_usdkrw", "instrument_type"] == "fx"

    for non_market in ("macro", "commodity", "crypto", "equity"):
        assert "instrument_type" not in by_table[non_market].data.columns

    # 구간 백필 하한 경계 + 상류 Bronze 매니페스트 구간 조회 인자 및 하류 Silver 매니페스트 구간 영속화 검증
    assert range_summary["status"] == STATUS_SUCCESS
    assert range_bronze_mstore.load_calls == [
        {
            "workflow_id": "bronze_daily_asia",
            "execution_date": "20260515",
            "start_date": "20260514",
            "end_date": "20260515",
        }
    ]
    assert len(range_silver_mstore.saved) == 1
    assert (range_silver_mstore.saved[0].start_date, range_silver_mstore.saved[0].end_date) == (
        "20260514",
        "20260515",
    )
    range_macro_df = next(dto.data for dto in loader_range.loaded_dtos if dto.meta["table_path"] == "macro")
    assert list(range_macro_df["trade_date"]) == list(pd.to_datetime(["2026-05-14", "2026-05-15"]))
    assert list(range_macro_df["value"]) == pytest.approx([3.55, 3.60])


def test_silver_pipeline_guards_manifest_failures_missing_bundles_all_holiday_and_load_errors() -> None:
    # 준비 (Arrange) — 1) 무효 market / 빈 job_specs  2) Manifest 실패·번들 누락  3) 전체 휴장·범위 폴백  4) 판독·변환·부분 적재 오류
    specs_single = {"j1": _make_spec("j1", source_id="src_1", provider="ECOS", schema_id="ecos", asset_class="macro")}
    specs_dual = {
        "j1": _make_spec("j1", source_id="src_1", provider="ECOS", schema_id="ecos", asset_class="macro"),
        "j2": _make_spec("j2", source_id="src_2", provider="KIS", schema_id="kis", asset_class="market"),
    }
    ecos_policy = SchemaPolicyConfig(
        provider="ECOS",
        payload_type="dict",
        explode_targets=["StatisticSearch.row"],
        columns={"TIME": {"name": "trade_date", "type": "date"}, "DATA_VALUE": {"name": "value", "type": "float32"}},
    )
    kis_policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output2"],
        columns={"stck_bsop_date": {"name": "trade_date", "type": "date"}, "bstp_nmix_prpr": {"name": "close", "type": "float32"}},
    )
    ts_single = TransformerService(schemas={"ecos": ecos_policy}, job_schema_map={"j1": "ecos"})
    ts_dual = TransformerService(
        schemas={"ecos": ecos_policy, "kis": kis_policy},
        job_schema_map={"j1": "ecos", "j2": "kis"},
    )
    wf = SilverWorkflowConfig(
        description="s",
        layer="silver",
        upstream="bronze_daily_asia",
        source_dataset="bronze",
        target_dataset="silver",
    )

    failed_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T00:00:00+09:00",
        sources={},
        jobs={"j1": JobRunRecord("j1", "src_1", "ECOS", MANIFEST_JOB_FAILED, 0, "api err")},
    )
    missing_bundle_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T00:00:00+09:00",
        sources={},
        jobs={"j1": JobRunRecord("j1", "src_1", "ECOS", MANIFEST_JOB_SUCCESS, 1)},
    )

    class _ConfigurableReader:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        def read_object_stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
            return iter([])

        def read_stream(self, *, job_id: str, **kwargs: Any) -> Iterator[Any]:
            if self._mode == "empty":
                return iter([])
            if self._mode == "holiday_out_of_range":
                # 단일 dict 청크(비리스트) 분기 + 날짜 구간 밖 데이터로 전체 휴장 유도
                yield {
                    "job_id": "j1",
                    "payload": {"StatisticSearch": {"row": [{"TIME": "20260510", "DATA_VALUE": "3.5"}]}},
                }
            elif self._mode == "reader_error":
                raise ReaderError("s3 read boom")
            elif self._mode == "runtime_error":
                raise RuntimeError("socket reset")
            elif self._mode == "config_error":
                raise ConfigurationError("bad dataset", error_code=ConfigErrorCode.SCHEMA_VALIDATION)
            elif self._mode == "dual_valid":
                if job_id == "src_1":
                    yield [{"job_id": "j1", "payload": {"StatisticSearch": {"row": [{"TIME": "20260515", "DATA_VALUE": "3.5"}]}}}]
                else:
                    yield [{"job_id": "j2", "payload": {"rt_cd": "0", "output2": [{"stck_bsop_date": "20260515", "bstp_nmix_prpr": "2600.0"}]}}]

        def log_batch_summary(self) -> None:
            return None

    class _FaultyTransformer:
        def __init__(self, mode: str) -> None:
            self._mode = mode

        def transform_stream(self, job_id: str, data_stream: Any) -> Iterator[pd.DataFrame]:
            if self._mode == "missing_date":
                yield pd.DataFrame({"value": [1.0]})
            elif self._mode == "transform_err":
                raise TransformerError("schema mismatch")
            elif self._mode == "unknown_err":
                raise ValueError("unexpected transform crash")
            elif self._mode == "config_err":
                raise ConfigurationError("bad schema", error_code=ConfigErrorCode.SCHEMA_VALIDATION)

        def log_batch_summary(self) -> None:
            return None

    class _CrashingManifestStore:
        def load_manifest(self, *args: Any, **kwargs: Any) -> BronzeRunManifest | None:
            raise RuntimeError("manifest crash")

    # 실행 (Act)
    with pytest.raises(ConfigurationError):
        SilverPipeline("s_bad_mkt", wf, _ConfigurableReader("empty"), ts_single, _SpyLoaderSvc(), job_specs=specs_single, market="   ")

    res_empty_jobs = asyncio.run(
        SilverPipeline("s_no_jobs", wf, _ConfigurableReader("empty"), ts_single, _SpyLoaderSvc(), job_specs={}, market="asia").run_batch(
            execution_date="20260515"
        )
    )
    loader_fail_mf = _SpyLoaderSvc()
    res_failed_mf = asyncio.run(
        SilverPipeline(
            "s_fail", wf, _ConfigurableReader("empty"), ts_single, loader_fail_mf, job_specs=specs_single, market="asia",
            manifest_store=_InMemoryManifestStore(failed_manifest),
        ).run_batch(execution_date="20260515")
    )
    loader_miss = _SpyLoaderSvc()
    res_missing_bundle = asyncio.run(
        SilverPipeline(
            "s_miss", wf, _ConfigurableReader("empty"), ts_single, loader_miss, job_specs=specs_single, market="asia",
            manifest_store=_InMemoryManifestStore(missing_bundle_manifest),
        ).run_batch(execution_date="20260515")
    )
    loader_holiday = _SpyLoaderSvc()
    res_holiday = asyncio.run(
        SilverPipeline(
            "s_hol", wf, _ConfigurableReader("holiday_out_of_range"), ts_single, loader_holiday, job_specs=specs_single, market="asia"
        ).run_batch(start_date="20260514", end_date="20260515")
    )
    res_no_manifest_empty = asyncio.run(
        SilverPipeline(
            "s_nomf_empty", wf, _ConfigurableReader("empty"), ts_single, _SpyLoaderSvc(), job_specs=specs_single, market="asia"
        ).run_batch(execution_date="20260515")
    )
    res_reader_err = asyncio.run(
        SilverPipeline(
            "s_rd_err", wf, _ConfigurableReader("reader_error"), ts_single, _SpyLoaderSvc(), job_specs=specs_single, market="asia"
        ).run_batch(execution_date="20260515")
    )
    res_runtime_rd_err = asyncio.run(
        SilverPipeline(
            "s_rt_err", wf, _ConfigurableReader("runtime_error"), ts_single, _SpyLoaderSvc(), job_specs=specs_single, market="asia"
        ).run_batch(execution_date="20260515")
    )
    res_cfg_rd_err = asyncio.run(
        SilverPipeline(
            "s_cfg_rd", wf, _ConfigurableReader("config_error"), ts_single, _SpyLoaderSvc(), job_specs=specs_single, market="asia"
        ).run_batch(execution_date="20260515")
    )
    res_missing_date = asyncio.run(
        SilverPipeline(
            "s_nodt", wf, _ConfigurableReader("dual_valid"), _FaultyTransformer("missing_date"), _SpyLoaderSvc(),
            job_specs=specs_single, market="asia",
        ).run_batch(execution_date="20260515")
    )
    silver_mf_tr_err = _InMemorySilverManifestStore()
    res_tr_err = asyncio.run(
        SilverPipeline(
            "s_tr",
            wf,
            _ConfigurableReader("dual_valid"),
            _FaultyTransformer("transform_err"),
            _SpyLoaderSvc(),
            job_specs=specs_single,
            market="asia",
            silver_manifest_store=silver_mf_tr_err,
        ).run_batch(execution_date="20260515")
    )
    res_tr_unknown = asyncio.run(
        SilverPipeline(
            "s_unk", wf, _ConfigurableReader("dual_valid"), _FaultyTransformer("unknown_err"), _SpyLoaderSvc(),
            job_specs=specs_single, market="asia",
        ).run_batch(execution_date="20260515")
    )
    res_tr_cfg = asyncio.run(
        SilverPipeline(
            "s_tcfg", wf, _ConfigurableReader("dual_valid"), _FaultyTransformer("config_err"), _SpyLoaderSvc(),
            job_specs=specs_single, market="asia",
        ).run_batch(execution_date="20260515")
    )
    # 부분 적재 실패(macro 성공 후 market False 반환 -> LoaderError -> STATUS_FAIL_PROCESS + FAILED 매니페스트)
    loader_partial = _SpyLoaderSvc(table_outcomes={"market": False})
    silver_mf_partial = _InMemorySilverManifestStore()
    res_partial_load = asyncio.run(
        SilverPipeline(
            "s_pload",
            wf,
            _ConfigurableReader("dual_valid"),
            ts_dual,
            loader_partial,
            job_specs=specs_dual,
            market="asia",
            silver_manifest_store=silver_mf_partial,
        ).run_batch(execution_date="20260515")
    )
    res_sys_crash = asyncio.run(
        SilverPipeline(
            "s_crash", wf, _ConfigurableReader("empty"), ts_single, _SpyLoaderSvc(), job_specs=specs_single, market="asia",
            manifest_store=_CrashingManifestStore(),  # type: ignore[arg-type]
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert)
    assert res_empty_jobs["status"] == STATUS_EMPTY_JOBS
    assert res_failed_mf["status"] == STATUS_FAIL_PROCESS and loader_fail_mf.loaded_dtos == []
    assert res_missing_bundle["status"] == STATUS_FAIL_PROCESS and loader_miss.loaded_dtos == []
    assert res_missing_bundle["details"][0]["status"] == STATUS_FAIL_READ
    assert res_holiday["status"] == STATUS_SUCCESS and loader_holiday.loaded_dtos == []
    assert res_no_manifest_empty["status"] == STATUS_SUCCESS and res_no_manifest_empty["skip_jobs"] == 1
    assert res_reader_err["status"] == STATUS_FAIL_PROCESS and res_reader_err["details"][0]["status"] == STATUS_FAIL_READ
    assert res_runtime_rd_err["status"] == STATUS_FAIL_PROCESS and res_runtime_rd_err["details"][0]["status"] == STATUS_FAIL_READ
    assert res_cfg_rd_err["status"] == STATUS_FAIL_PROCESS
    assert res_cfg_rd_err["error_info"]["error_type"] == "ConfigurationError"
    assert res_cfg_rd_err["details"] == [] and res_cfg_rd_err["fail_jobs"] == 0
    assert res_missing_date["status"] == STATUS_FAIL_PROCESS and res_missing_date["details"][0]["status"] == STATUS_FAIL_TRANSFORM
    assert res_tr_err["status"] == STATUS_FAIL_PROCESS and res_tr_err["details"][0]["status"] == STATUS_FAIL_TRANSFORM
    assert res_tr_err["manifest_key"] is not None
    assert len(silver_mf_tr_err.saved) == 1
    assert silver_mf_tr_err.saved[0].status == MANIFEST_SILVER_FAILED
    assert silver_mf_tr_err.saved[0].loaded_tables == {}
    assert silver_mf_tr_err.saved[0].error and "판독·변환 실패" in silver_mf_tr_err.saved[0].error
    assert res_tr_unknown["status"] == STATUS_FAIL_PROCESS and res_tr_unknown["details"][0]["status"] == STATUS_FAIL_UNKNOWN
    assert res_tr_cfg["status"] == STATUS_FAIL_PROCESS
    assert res_tr_cfg["error_info"]["error_type"] == "ConfigurationError"
    assert res_tr_cfg["details"] == [] and res_tr_cfg["fail_jobs"] == 0
    assert res_partial_load["status"] == STATUS_FAIL_PROCESS and loader_partial.summary_calls == 1
    assert res_partial_load["manifest_key"] is not None
    assert len(silver_mf_partial.saved) == 1
    assert silver_mf_partial.saved[0].status == MANIFEST_SILVER_FAILED
    assert silver_mf_partial.saved[0].loaded_tables == {}
    assert silver_mf_partial.saved[0].error and "market" in silver_mf_partial.saved[0].error
    assert res_sys_crash["status"] == STATUS_SYSTEM_ERROR


def test_silver_pipeline_enforces_manifest_gate_and_persists_silver_run_manifests() -> None:
    # 준비 (Arrange) — 상류 Bronze 매니페스트 필수 게이트(require_manifest=True) 및 다중 도메인 SilverRunManifest 3상태 기록 검증
    kis_policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "stck_oprc": {"name": "open", "type": "float32"},
            "stck_hgpr": {"name": "high", "type": "float32"},
            "stck_lwpr": {"name": "low", "type": "float32"},
            "bstp_nmix_prpr": {"name": "close", "type": "float32"},
            "acml_vol": {"name": "volume", "type": "float64"},
        },
    )
    ecos_policy = SchemaPolicyConfig(
        provider="ECOS",
        payload_type="dict",
        explode_targets=["StatisticSearch.row"],
        columns={
            "TIME": {"name": "trade_date", "type": "date"},
            "DATA_VALUE": {"name": "value", "type": "float64"},
        },
    )
    job_specs = {
        "ecos_10y": _make_spec(
            "ecos_10y",
            source_id="ecos_daily",
            provider="ECOS",
            schema_id="ecos",
            asset_class="macro",
        ),
        "kis_kospi": _make_spec(
            "kis_kospi",
            source_id="kis_mkt",
            provider="KIS",
            schema_id="kis",
            asset_class="market",
            instrument_type="index",
        ),
    }
    transformer_svc = TransformerService(
        schemas={"ecos": ecos_policy, "kis": kis_policy},
        job_schema_map={"ecos_10y": "ecos", "kis_kospi": "kis"},
    )
    wf = SilverWorkflowConfig(
        description="silver asia",
        layer="silver",
        upstream="bronze_daily_asia",
        source_dataset="bronze",
        target_dataset="silver",
    )

    class _MultiDomainBundleReader:
        def __init__(
            self,
            market_rows: list[dict[str, str]],
            macro_rows: list[dict[str, str]],
        ) -> None:
            self._market_rows = market_rows
            self._macro_rows = macro_rows

        def read_object_stream(self, s3_key: str, *args: Any, **kwargs: Any) -> Iterator[Any]:
            if "ecos" in s3_key:
                yield [{"job_id": "ecos_10y", "payload": {"StatisticSearch": {"row": self._macro_rows}}}]
            else:
                yield [{"job_id": "kis_kospi", "payload": {"rt_cd": "0", "output2": self._market_rows}}]

        def read_stream(self, *, job_id: str, **kwargs: Any) -> Iterator[Any]:
            if job_id == "ecos_daily":
                if not self._macro_rows:
                    return iter([])
                yield [{"job_id": "ecos_10y", "payload": {"StatisticSearch": {"row": self._macro_rows}}}]
            else:
                if not self._market_rows:
                    return iter([])
                yield [{"job_id": "kis_kospi", "payload": {"rt_cd": "0", "output2": self._market_rows}}]

        def log_batch_summary(self) -> None:
            return None

    # macro(20260514, float32 오버플로우 1행) + market(20260514 high<low 1행 + 20260515 정상 1행)
    # → 다중 도메인 합산 invalid_quality_rows == 2, max_trade_date == "20260515"
    mixed_macro_rows = [{"TIME": "20260514", "DATA_VALUE": "1e40"}]
    mixed_quality_rows = [
        {
            "stck_bsop_date": "20260514",
            "stck_oprc": "2550",
            "stck_hgpr": "2500",
            "stck_lwpr": "2600",
            "bstp_nmix_prpr": "2550",
            "acml_vol": "1000",
        },
        {
            "stck_bsop_date": "20260515",
            "stck_oprc": "2590",
            "stck_hgpr": "2620",
            "stck_lwpr": "2580",
            "bstp_nmix_prpr": "2600",
            "acml_vol": "1200",
        },
    ]
    valid_bronze_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T16:00:00+09:00",
        sources={
            "ecos_daily": SourceBundleRecord("ecos_daily", "ECOS", "bronze/ecos_daily.jsonl.zst", ("ecos_10y",)),
            "kis_mkt": SourceBundleRecord("kis_mkt", "KIS", "bronze/kis_mkt.jsonl.zst", ("kis_kospi",)),
        },
        jobs={
            "ecos_10y": JobRunRecord("ecos_10y", "ecos_daily", "ECOS", MANIFEST_JOB_SUCCESS, 1),
            "kis_kospi": JobRunRecord("kis_kospi", "kis_mkt", "KIS", MANIFEST_JOB_SUCCESS, 2),
        },
    )
    all_empty_bronze_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T16:00:00+09:00",
        sources={},
        jobs={
            "ecos_10y": JobRunRecord("ecos_10y", "ecos_daily", "ECOS", MANIFEST_JOB_EMPTY, 0),
            "kis_kospi": JobRunRecord("kis_kospi", "kis_mkt", "KIS", MANIFEST_JOB_EMPTY, 0),
        },
    )

    # 실행 (Act) — 1) manifest_store 주입 + 상류 누락(기본 require_manifest=True) → Fail-Fast + FAILED 매니페스트 기록
    silver_mf_missing = _InMemorySilverManifestStore()
    loader_missing = _SpyLoaderSvc()
    res_missing = asyncio.run(
        SilverPipeline(
            task_name="silver_daily_asia",
            workflow_config=wf,
            reader_service=_MultiDomainBundleReader(mixed_quality_rows, mixed_macro_rows),
            transformer_service=transformer_svc,
            loader_service=loader_missing,
            job_specs=job_specs,
            market="asia",
            manifest_store=_InMemoryManifestStore(preset=None),
            silver_manifest_store=silver_mf_missing,
        ).run_batch(execution_date="20260515")
    )

    # 2) 다중 도메인 정상 실행 → SUCCESS 매니페스트(loaded_tables, invalid_quality_rows=2, max_trade_date="20260515") 기록
    silver_mf_ok = _InMemorySilverManifestStore()
    res_ok = asyncio.run(
        SilverPipeline(
            task_name="silver_daily_asia",
            workflow_config=wf,
            reader_service=_MultiDomainBundleReader(mixed_quality_rows, mixed_macro_rows),
            transformer_service=transformer_svc,
            loader_service=_SpyLoaderSvc(),
            job_specs=job_specs,
            market="asia",
            manifest_store=_InMemoryManifestStore(preset=valid_bronze_manifest),
            silver_manifest_store=silver_mf_ok,
        ).run_batch(execution_date="20260515")
    )

    # 3) 휴장 종료(전원 EMPTY_MARKET) → STATUS_SUCCESS + EMPTY_MARKET 매니페스트 기록 + 데이터 S3 적재 생략
    silver_mf_empty = _InMemorySilverManifestStore()
    loader_empty = _SpyLoaderSvc()
    res_empty = asyncio.run(
        SilverPipeline(
            task_name="silver_daily_asia",
            workflow_config=wf,
            reader_service=_MultiDomainBundleReader([], []),
            transformer_service=transformer_svc,
            loader_service=loader_empty,
            job_specs=job_specs,
            market="asia",
            manifest_store=_InMemoryManifestStore(preset=all_empty_bronze_manifest),
            silver_manifest_store=silver_mf_empty,
        ).run_batch(execution_date="20260515")
    )

    # 4) require_manifest=False 폴백 허용 + 실패 매니페스트 best-effort 저장 실패 시 원인 오류 보존
    silver_mf_opt = _InMemorySilverManifestStore()
    res_opt = asyncio.run(
        SilverPipeline(
            task_name="silver_daily_asia",
            workflow_config=wf,
            reader_service=_MultiDomainBundleReader(mixed_quality_rows, mixed_macro_rows),
            transformer_service=transformer_svc,
            loader_service=_SpyLoaderSvc(),
            job_specs=job_specs,
            market="asia",
            manifest_store=_InMemoryManifestStore(preset=None),
            silver_manifest_store=silver_mf_opt,
            require_manifest=False,
        ).run_batch(execution_date="20260515")
    )
    res_save_fail = asyncio.run(
        SilverPipeline(
            task_name="silver_daily_asia",
            workflow_config=wf,
            reader_service=_MultiDomainBundleReader(mixed_quality_rows, mixed_macro_rows),
            transformer_service=transformer_svc,
            loader_service=_SpyLoaderSvc(),
            job_specs=job_specs,
            market="asia",
            manifest_store=_InMemoryManifestStore(preset=None),
            silver_manifest_store=_InMemorySilverManifestStore(fail_on_save=True),
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert)
    assert res_missing["status"] == STATUS_FAIL_PROCESS
    assert res_missing["error_info"]["missing_manifest"] is True
    assert loader_missing.loaded_dtos == []
    assert len(silver_mf_missing.saved) == 1
    assert silver_mf_missing.saved[0].status == MANIFEST_SILVER_FAILED
    assert silver_mf_missing.saved[0].loaded_tables == {}
    assert silver_mf_missing.saved[0].error is not None
    assert res_missing["manifest_key"] is not None

    assert res_ok["status"] == STATUS_SUCCESS
    assert res_ok["invalid_quality_rows"] == 2
    assert res_ok["manifest_key"] is not None
    assert len(silver_mf_ok.saved) == 1
    assert silver_mf_ok.saved[0].status == MANIFEST_SILVER_SUCCESS
    assert silver_mf_ok.saved[0].loaded_tables == {"macro": 1, "market": 2}
    assert silver_mf_ok.saved[0].invalid_quality_rows == 2
    assert silver_mf_ok.saved[0].max_trade_date == "20260515"

    assert res_empty["status"] == STATUS_SUCCESS
    assert loader_empty.loaded_dtos == []
    assert len(silver_mf_empty.saved) == 1
    assert silver_mf_empty.saved[0].status == MANIFEST_SILVER_EMPTY
    assert silver_mf_empty.saved[0].loaded_tables == {}
    assert silver_mf_empty.saved[0].max_trade_date is None

    assert res_opt["status"] == STATUS_SUCCESS
    assert silver_mf_opt.saved[0].status == MANIFEST_SILVER_SUCCESS

    assert res_save_fail["status"] == STATUS_FAIL_PROCESS
    assert res_save_fail["manifest_key"] is None
    assert res_save_fail["error_info"]["missing_manifest"] is True


# ==============================================================================
# 4. GoldPipeline 5대 도메인 다중 파일명 판독 · Feature Store Upsert · 선행 편향 차단 · 가드
# ==============================================================================
def test_gold_pipeline_reads_five_domains_with_market_filenames_builds_feature_store_and_blocks_lookahead() -> None:
    # 준비 (Arrange) — 5대 도메인 Silver Long 원장(미래 거래일 2026-05-16 혼입) + 선언적 교차 지표
    dates_with_future = pd.to_datetime(["2026-05-12", "2026-05-13", "2026-05-14", "2026-05-15", "2026-05-16"])
    silver_domains: dict[str, pd.DataFrame] = {
        "macro": pd.DataFrame(
            {
                "trade_date": list(dates_with_future) * 2,
                "job_id": ["kr_10y"] * 5 + ["us_10y"] * 5,
                "canonical_key": ["KR10Y"] * 5 + ["US10Y"] * 5,
                "value": [3.45, 3.50, 3.55, 3.60, 999.0, 4.45, 4.50, 4.65, 4.70, 1.0],
            }
        ),
        "market": pd.DataFrame(
            {
                "trade_date": dates_with_future,
                "job_id": ["kis_kospi_daily"] * 5,
                "canonical_key": ["KOSPI"] * 5,
                "open": [2440.0, 2490.0, 2540.0, 2590.0, 9990.0],
                "high": [2460.0, 2510.0, 2560.0, 2610.0, 9999.0],
                "low": [2430.0, 2480.0, 2530.0, 2580.0, 9980.0],
                "close": [2450.0, 2500.0, 2550.0, 2600.0, 9999.0],
                "volume": [1000.0, 1100.0, 1200.0, 1300.0, 9999.0],
            }
        ),
        "commodity": pd.DataFrame(
            {
                "trade_date": dates_with_future,
                "job_id": ["kis_gold_daily"] * 5,
                "canonical_key": ["GOLD"] * 5,
                "open": [2300.0, 2310.0, 2320.0, 2330.0, 9990.0],
                "high": [2315.0, 2325.0, 2335.0, 2345.0, 9999.0],
                "low": [2295.0, 2305.0, 2315.0, 2325.0, 9980.0],
                "close": [2310.0, 2320.0, 2330.0, 2340.0, 9999.0],
                "volume": [500.0, 520.0, 540.0, 560.0, 9999.0],
            }
        ),
        "crypto": pd.DataFrame(
            {
                "trade_date": dates_with_future,
                "job_id": ["upbit_krw_btc_daily"] * 5,
                "canonical_key": ["KRW-BTC"] * 5,
                "open": [90.0, 92.0, 94.0, 96.0, 999.0],
                "high": [93.0, 95.0, 97.0, 99.0, 999.0],
                "low": [89.0, 91.0, 93.0, 95.0, 998.0],
                "close": [92.0, 94.0, 96.0, 98.0, 999.0],
                "volume": [10.0, 11.0, 12.0, 13.0, 99.0],
                "trading_value": [920.0, 1034.0, 1152.0, 1274.0, 9999.0],
            }
        ),
        "equity": pd.DataFrame(
            {
                "trade_date": dates_with_future,
                "job_id": ["kis_aapl_daily"] * 5,
                "canonical_key": ["AAPL"] * 5,
                "open": [180.0, 182.0, 184.0, 186.0, 999.0],
                "high": [183.0, 185.0, 187.0, 189.0, 999.0],
                "low": [179.0, 181.0, 183.0, 185.0, 998.0],
                "close": [182.0, 184.0, 186.0, 188.0, 999.0],
                "volume": [200.0, 210.0, 220.0, 230.0, 999.0],
                "trading_value": [36400.0, 38640.0, 40920.0, 43240.0, 99999.0],
            }
        ),
    }

    recorded_calls: list[dict[str, Any]] = []

    class _RangeSilverReader:
        def read_date_range(
            self,
            subpath: str,
            start_date: datetime.date,
            end_date: datetime.date,
            *,
            source_layer: str,
            date_col: str = "trade_date",
            filenames: tuple[str, ...] | None = None,
        ) -> pd.DataFrame:
            recorded_calls.append(
                {
                    "subpath": subpath,
                    "start_date": start_date,
                    "end_date": end_date,
                    "source_layer": source_layer,
                    "filenames": filenames,
                }
            )
            return silver_domains.get(subpath, pd.DataFrame()).copy()

        def log_batch_summary(self) -> None:
            return None

    cross_indicators = {
        "kr_us_10y_spread": DomainIndicatorConfig(
            description="한-미 10년 금리차",
            category="cross_rate_spread",
            operation="spread",
            left_job="kr_10y",
            left_col="value",
            right_job="us_10y",
            right_col="value",
        )
    }

    def _gold_cfg(target_subpath: str) -> GoldWorkflowConfig:
        return GoldWorkflowConfig(
            description="gold feature store",
            layer="gold",
            upstream=["silver_daily_asia", "silver_daily_global", "silver_daily_crypto"],
            source_dataset="silver",
            target_dataset="gold",
            target_subpath=target_subpath,
            domains=["macro", "market", "commodity", "crypto", "equity"],
            lookback_trading_days=3,
            max_search_days=10,
        )

    loader_range = _SpyLoaderSvc()
    loader_single = _SpyLoaderSvc()

    # 실행 (Act) — 1) RANGE(05-14~05-15) + target_subpath 슬래시/공백 정규화  2) 단일 일배치(05-15)
    res_range = asyncio.run(
        GoldPipeline(
            task_name="gold_daily_feature_store",
            workflow_config=_gold_cfg(" /custom_fs/ "),
            reader_service=_RangeSilverReader(),
            loader_service=loader_range,
            upstream_markets=("  ASIA ", "global", "crypto", "asia"),
            indicators=cross_indicators,
        ).run_batch(start_date="20260514", end_date="20260515")
    )
    res_single = asyncio.run(
        GoldPipeline(
            task_name="gold_daily_feature_store",
            workflow_config=_gold_cfg("feature_store"),
            reader_service=_RangeSilverReader(),
            loader_service=loader_single,
            upstream_markets=("asia", "global", "crypto"),
            indicators=cross_indicators,
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert) — 1) 5대 도메인 다중 파일명 범위 판독 파라미터 확인
    range_calls = recorded_calls[:5]
    assert {c["subpath"] for c in range_calls} == {"macro", "market", "commodity", "crypto", "equity"}
    for call in range_calls:
        assert call["filenames"] == ("asia.parquet", "global.parquet", "crypto.parquet")
        assert call["start_date"] == datetime.date(2026, 5, 4)
        assert call["end_date"] == datetime.date(2026, 5, 15)
        assert call["source_layer"] == "silver"

    # 2) Feature Store 6테이블(5도메인 + cross_domain) 월별 Upsert(기본 data.parquet) 및 선행 편향 차단
    assert res_range["status"] == STATUS_SUCCESS
    assert res_range["execution_date"] == "20260515"
    assert (res_range["evaluated_days"], res_range["total_tables"]) == (2, 6)
    by_path = {dto.meta["table_path"]: dto for dto in loader_range.loaded_dtos}
    assert set(by_path) == {
        "custom_fs/macro",
        "custom_fs/market",
        "custom_fs/commodity",
        "custom_fs/crypto",
        "custom_fs/equity",
        "custom_fs/cross_domain",
    }
    expected_dates = {pd.Timestamp("2026-05-14"), pd.Timestamp("2026-05-15")}
    for table_path, dto in by_path.items():
        assert dto.meta["write_mode"] == WRITE_MODE_UPSERT_MONTHLY
        assert "filename" not in dto.meta  # 기본 파일명(data.parquet) 계약
        assert pd.Timestamp("2026-05-16") not in set(dto.data["trade_date"])
        assert set(dto.data["trade_date"]) == expected_dates
        assert {"year", "month"} <= set(dto.data.columns)
        assert "day" not in dto.data.columns
        assert set(zip(dto.data["year"], dto.data["month"], strict=True)) == {("2026", "05")}
        if table_path.endswith("/cross_domain"):
            assert dto.meta["upsert_keys"] == ("feature_id", "trade_date")
            assert dto.meta["sort_by"] == ("trade_date", "feature_id")
        else:
            assert dto.meta["upsert_keys"] == ("job_id", "trade_date")
            assert dto.meta["sort_by"] == ("trade_date", "job_id")

    # 3) 손계산 피처 정합성 검증 (선언적 스프레드 · 로그수익률 · 거시 1일 차분)
    cross_df = by_path["custom_fs/cross_domain"].data
    spread_rows = cross_df.loc[cross_df["feature_id"] == "kr_us_10y_spread"].sort_values("trade_date")
    assert list(spread_rows["value"]) == pytest.approx([-1.10, -1.10])

    market_df = by_path["custom_fs/market"].data.sort_values("trade_date")
    assert market_df["log_return_1d"].iloc[-1] == pytest.approx(math.log(2600.0 / 2550.0))

    macro_df = by_path["custom_fs/macro"].data
    kr_0515 = macro_df.loc[(macro_df["job_id"] == "kr_10y") & (macro_df["trade_date"] == pd.Timestamp("2026-05-15"))]
    assert kr_0515["value_change_1d"].iloc[0] == pytest.approx(0.05)

    # 4) 단일 일배치 검증
    assert res_single["status"] == STATUS_SUCCESS and res_single["evaluated_days"] == 1
    assert all(dto.meta["table_path"].startswith("feature_store/") for dto in loader_single.loaded_dtos)


def test_gold_pipeline_guards_upstream_markets_empty_domains_holiday_and_stage_errors() -> None:
    # 준비 (Arrange) — upstream_markets 위반 · 빈 domains · 휴장일 · 판독/빌드/적재 단계별 예외 시나리오
    class _FixedReader:
        def __init__(self, df: pd.DataFrame | None = None, *, error: Exception | None = None) -> None:
            self._df = df if df is not None else pd.DataFrame()
            self._error = error
            self.summary_calls = 0

        def read_date_range(self, subpath: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
            if self._error is not None:
                raise self._error
            return self._df.copy() if subpath == "market" else pd.DataFrame()

        def log_batch_summary(self) -> None:
            self.summary_calls += 1

    wf_single_domain = GoldWorkflowConfig(
        description="gold single domain",
        layer="gold",
        upstream=["silver_daily_asia"],
        source_dataset="silver",
        target_dataset="gold",
        domains=["market"],
        lookback_trading_days=2,
        max_search_days=4,
    )
    wf_bare_subpath = wf_single_domain.model_copy(update={"target_subpath": "/"})
    wf_empty_domains = GoldWorkflowConfig.model_construct(
        description="empty domains",
        layer="gold",
        upstream=["silver_daily_asia"],
        source_dataset="silver",
        target_dataset="gold",
        target_subpath="feature_store",
        lookback_trading_days=2,
        max_search_days=4,
        domains=[],
    )

    valid_market = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-14", "2026-05-15"]),
            "job_id": ["kis_kospi_daily", "kis_kospi_daily"],
            "canonical_key": ["KOSPI", "KOSPI"],
            "close": [2550.0, 2600.0],
        }
    )
    holiday_market = valid_market.iloc[[0]].copy()
    missing_close_market = pd.DataFrame(
        {"trade_date": [pd.Timestamp("2026-05-15")], "job_id": ["kis_kospi_daily"]}
    )

    # 실행 (Act) — 1) upstream_markets 문자열 분해·공백·경로 탐색 Fail-Fast
    for bad_markets in (
        (),
        "asia",
        b"asia",
        {"asia"},
        ("   ",),
        (123,),
        ("..asia",),
        ("sub/asia",),
        ("sub\\asia",),
        ("asia\x00",),
    ):
        with pytest.raises(ConfigurationError):
            GoldPipeline(
                "g_bad", wf_single_domain, _FixedReader(), _SpyLoaderSvc(), upstream_markets=bad_markets  # type: ignore[arg-type]
            )

    # 2) target_subpath="/" 정규화(선행 슬래시 없이 bare 테이블명 적재)
    loader_bare = _SpyLoaderSvc()
    res_bare = asyncio.run(
        GoldPipeline(
            "g_bare", wf_bare_subpath, _FixedReader(valid_market), loader_bare, upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )

    # 3) 빈 domains / Silver 공백 / 휴장일 -> 모두 STATUS_EMPTY
    loader_empty_dom = _SpyLoaderSvc()
    res_empty_domains = asyncio.run(
        GoldPipeline(
            "g_emp_dom", wf_empty_domains, _FixedReader(valid_market), loader_empty_dom, upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )
    reader_empty_silver = _FixedReader(pd.DataFrame())
    res_empty_silver = asyncio.run(
        GoldPipeline(
            "g_emp_slv", wf_single_domain, reader_empty_silver, _SpyLoaderSvc(), upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )
    loader_holiday = _SpyLoaderSvc()
    res_holiday = asyncio.run(
        GoldPipeline(
            "g_hol", wf_single_domain, _FixedReader(holiday_market), loader_holiday, upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )

    # 4) 판독 오류(ReaderError / RuntimeError) 및 실제 FeatureError(필수 close 컬럼 누락)
    reader_err = _FixedReader(error=ReaderError("s3 read boom"))
    res_reader_err = asyncio.run(
        GoldPipeline("g_rd_err", wf_single_domain, reader_err, _SpyLoaderSvc(), upstream_markets=("asia",)).run_batch(
            execution_date="20260515"
        )
    )
    res_reader_crash = asyncio.run(
        GoldPipeline(
            "g_rd_crash", wf_single_domain, _FixedReader(error=RuntimeError("boom")), _SpyLoaderSvc(), upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )
    loader_feat_err = _SpyLoaderSvc()
    res_feat_err = asyncio.run(
        GoldPipeline(
            "g_feat_err", wf_single_domain, _FixedReader(missing_close_market), loader_feat_err, upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )

    # 5) 적재 부분 실패(False 반환 · LoaderError · 예상치 못한 RuntimeError · ConfigurationError)
    res_load_false = asyncio.run(
        GoldPipeline(
            "g_ld_false",
            wf_single_domain,
            _FixedReader(valid_market),
            _SpyLoaderSvc(table_outcomes={"feature_store/market": False}),
            upstream_markets=("asia",),
        ).run_batch(execution_date="20260515")
    )
    res_load_err = asyncio.run(
        GoldPipeline(
            "g_ld_err",
            wf_single_domain,
            _FixedReader(valid_market),
            _SpyLoaderSvc(
                table_outcomes={
                    "feature_store/market": LoaderError("put failed"),
                    "feature_store/cross_domain": LoaderError("cross put failed"),
                }
            ),
            upstream_markets=("asia",),
        ).run_batch(execution_date="20260515")
    )
    res_load_unknown = asyncio.run(
        GoldPipeline(
            "g_ld_unk",
            wf_single_domain,
            _FixedReader(valid_market),
            _SpyLoaderSvc(table_outcomes={"feature_store/market": RuntimeError("disk full")}),
            upstream_markets=("asia",),
        ).run_batch(execution_date="20260515")
    )
    res_load_cfg = asyncio.run(
        GoldPipeline(
            "g_ld_cfg",
            wf_single_domain,
            _FixedReader(valid_market),
            _SpyLoaderSvc(
                table_outcomes={
                    "feature_store/market": ConfigurationError("bad target", error_code=ConfigErrorCode.SCHEMA_VALIDATION)
                }
            ),
            upstream_markets=("asia",),
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert)
    assert res_bare["status"] == STATUS_SUCCESS
    assert {dto.meta["table_path"] for dto in loader_bare.loaded_dtos} == {"market", "cross_domain"}
    assert res_empty_domains["status"] == STATUS_EMPTY and loader_empty_dom.loaded_dtos == []
    assert res_empty_silver["status"] == STATUS_EMPTY and reader_empty_silver.summary_calls == 1
    assert res_holiday["status"] == STATUS_EMPTY and loader_holiday.loaded_dtos == []
    assert res_reader_err["status"] == STATUS_FAIL_PROCESS and reader_err.summary_calls == 1
    assert res_reader_crash["status"] == STATUS_SYSTEM_ERROR
    assert res_feat_err["status"] == STATUS_FAIL_PROCESS and loader_feat_err.loaded_dtos == []

    assert res_load_false["status"] == STATUS_FAIL_PROCESS and (res_load_false["success"], res_load_false["fail"]) == (1, 1)
    assert {d["table_name"]: d["status"] for d in res_load_false["details"]} == {
        "market": STATUS_FAIL_LOAD,
        "cross_domain": STATUS_SUCCESS,
    }
    assert res_load_err["status"] == STATUS_FAIL_PROCESS and (res_load_err["success"], res_load_err["fail"]) == (0, 2)
    assert {d["table_name"]: d["status"] for d in res_load_err["details"]} == {
        "market": STATUS_FAIL_LOAD,
        "cross_domain": STATUS_FAIL_LOAD,
    }
    assert res_load_unknown["status"] == STATUS_FAIL_PROCESS
    assert {d["table_name"]: d["status"] for d in res_load_unknown["details"]}["market"] == STATUS_FAIL_UNKNOWN
    assert res_load_cfg["status"] == STATUS_FAIL_PROCESS
    assert res_load_cfg["error_info"]["error_type"] == "ConfigurationError"
    assert "details" not in res_load_cfg


def test_gold_pipeline_enforces_completeness_gates_domain_search_days_and_lookback_warning() -> None:
    # 준비 (Arrange) — 3시장 Silver 매니페스트 · 도메인별 확장 판독 창(macro 540d / 기본 150d) · 룩백 미달 경고 캡처
    upstreams = ["silver_daily_asia", "silver_daily_global", "silver_daily_crypto"]

    def _silver_mf(
        wf_id: str,
        market: str,
        status: str,
        loaded_tables: dict[str, int] | None = None,
        error: str | None = None,
    ) -> SilverRunManifest:
        return SilverRunManifest(
            workflow_id=wf_id,
            market=market,
            execution_date="20260515",
            status=status,
            created_at="2026-05-15T16:10:00+09:00",
            loaded_tables=loaded_tables if loaded_tables is not None else {},
            error=error,
        )

    gold_wf = GoldWorkflowConfig(
        description="gold with gates and domain search days",
        layer="gold",
        upstream=upstreams,
        source_dataset="silver",
        target_dataset="gold",
        domains=["macro", "market"],
        lookback_trading_days=5,
        max_search_days=150,
        domain_search_days={"macro": 540},
    )

    macro_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-15"]),
            "job_id": ["kr_10y"] * 3,
            "canonical_key": ["KR10Y"] * 3,
            "value": [3.50, 3.55, 3.60],
        }
    )
    market_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-15"]),
            "job_id": ["kis_kospi_daily"] * 3,
            "canonical_key": ["KOSPI"] * 3,
            "open": [2500.0, 2550.0, 2600.0],
            "high": [2520.0, 2570.0, 2620.0],
            "low": [2490.0, 2540.0, 2590.0],
            "close": [2510.0, 2560.0, 2610.0],
            "volume": [1000.0, 1100.0, 1200.0],
        }
    )

    class _SpyDomainReader:
        def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
            self._frames = frames
            self.calls: list[dict[str, Any]] = []

        def read_date_range(
            self,
            subpath: str,
            start_date: datetime.date,
            end_date: datetime.date,
            *,
            source_layer: str,
            date_col: str = "trade_date",
            filenames: tuple[str, ...] | None = None,
        ) -> pd.DataFrame:
            self.calls.append(
                {
                    "subpath": subpath,
                    "start_date": start_date,
                    "end_date": end_date,
                    "filenames": filenames,
                }
            )
            return self._frames.get(subpath, pd.DataFrame()).copy()

        def log_batch_summary(self) -> None:
            return None

    class _ListWarningHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__(level=logging.WARNING)
            self.messages: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.messages.append(record.getMessage())

    # 실행 (Act) — 1) Gate 1: 상류 매니페스트 누락 차단  2) Gate 1: 상류 FAILED 차단  3) Gate 1: 전원 EMPTY_MARKET 조기 종료
    reader_g1_missing = _SpyDomainReader({"macro": macro_df, "market": market_df})
    loader_g1_missing = _SpyLoaderSvc()
    res_g1_missing = asyncio.run(
        GoldPipeline(
            "gold_g1_miss",
            gold_wf,
            reader_g1_missing,
            loader_g1_missing,
            upstream_markets=("asia", "global", "crypto"),
            silver_manifest_store=_InMemorySilverManifestStore(
                {
                    "silver_daily_asia": _silver_mf("silver_daily_asia", "asia", MANIFEST_SILVER_SUCCESS, {"macro": 3}),
                    "silver_daily_global": None,
                    "silver_daily_crypto": _silver_mf("silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY),
                }
            ),
        ).run_batch(execution_date="20260515")
    )

    reader_g1_failed = _SpyDomainReader({"macro": macro_df, "market": market_df})
    res_g1_failed = asyncio.run(
        GoldPipeline(
            "gold_g1_fail",
            gold_wf,
            reader_g1_failed,
            _SpyLoaderSvc(),
            upstream_markets=("asia", "global", "crypto"),
            silver_manifest_store=_InMemorySilverManifestStore(
                {
                    "silver_daily_asia": _silver_mf("silver_daily_asia", "asia", MANIFEST_SILVER_SUCCESS, {"macro": 3}),
                    "silver_daily_global": _silver_mf(
                        "silver_daily_global", "global", MANIFEST_SILVER_FAILED, error="silver read err"
                    ),
                    "silver_daily_crypto": _silver_mf("silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY),
                }
            ),
        ).run_batch(execution_date="20260515")
    )

    reader_g1_empty = _SpyDomainReader({"macro": macro_df, "market": market_df})
    loader_g1_empty = _SpyLoaderSvc()
    res_g1_empty = asyncio.run(
        GoldPipeline(
            "gold_g1_empty",
            gold_wf,
            reader_g1_empty,
            loader_g1_empty,
            upstream_markets=("asia", "global", "crypto"),
            silver_manifest_store=_InMemorySilverManifestStore(
                {
                    "silver_daily_asia": _silver_mf("silver_daily_asia", "asia", MANIFEST_SILVER_EMPTY),
                    "silver_daily_global": _silver_mf("silver_daily_global", "global", MANIFEST_SILVER_EMPTY),
                    "silver_daily_crypto": _silver_mf("silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY),
                }
            ),
        ).run_batch(execution_date="20260515")
    )

    # 4) Gate 1: 상류 매니페스트 S3 조회 장애(ReaderError) 차단 및 Gate 2: 기대 도메인 판독 누락 차단
    reader_g1_read_err = _SpyDomainReader({"macro": macro_df, "market": market_df})
    res_g1_read_err = asyncio.run(
        GoldPipeline(
            "gold_g1_rd_err",
            gold_wf,
            reader_g1_read_err,
            _SpyLoaderSvc(),
            upstream_markets=("asia", "global", "crypto"),
            silver_manifest_store=_InMemorySilverManifestStore(fail_on_load=True),
        ).run_batch(execution_date="20260515")
    )

    valid_upstream_manifests = {
        "silver_daily_asia": _silver_mf(
            "silver_daily_asia", "asia", MANIFEST_SILVER_SUCCESS, {"macro": 3, "market": 3}
        ),
        "silver_daily_global": _silver_mf("silver_daily_global", "global", MANIFEST_SILVER_EMPTY),
        "silver_daily_crypto": _silver_mf("silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY),
    }
    loader_g2_partial = _SpyLoaderSvc()
    res_g2_partial = asyncio.run(
        GoldPipeline(
            "gold_g2_partial",
            gold_wf,
            _SpyDomainReader({"macro": macro_df, "market": pd.DataFrame()}),
            loader_g2_partial,
            upstream_markets=("asia", "global", "crypto"),
            silver_manifest_store=_InMemorySilverManifestStore(valid_upstream_manifests),
        ).run_batch(execution_date="20260515")
    )

    # 5) 정상 2단계 게이트 통과 + 도메인별 확장 판독 창(macro 540d vs market 150d) + lookback_trading_days 미달 WARNING 로깅
    reader_ok = _SpyDomainReader({"macro": macro_df, "market": market_df})
    loader_ok = _SpyLoaderSvc()
    mf_store_ok = _InMemorySilverManifestStore(valid_upstream_manifests)
    gold_logger = LogManager.get_logger("GoldPipeline")
    warn_handler = _ListWarningHandler()
    gold_logger.addHandler(warn_handler)
    try:
        res_ok = asyncio.run(
            GoldPipeline(
                "gold_ok_gates",
                gold_wf,
                reader_ok,
                loader_ok,
                upstream_markets=("asia", "global", "crypto"),
                silver_manifest_store=mf_store_ok,
            ).run_batch(start_date="20260514", end_date="20260515")
        )
    finally:
        gold_logger.removeHandler(warn_handler)

    # 6) require_upstream_manifests=False + 상류 1건 누락 + 1건 SUCCESS → Gate 1 통과 및 존재하는 매니페스트 기대 도메인 정상 적재
    loader_opt_manifest = _SpyLoaderSvc()
    res_opt_manifest = asyncio.run(
        GoldPipeline(
            "gold_opt_manifests",
            gold_wf,
            _SpyDomainReader({"macro": macro_df, "market": market_df}),
            loader_opt_manifest,
            upstream_markets=("asia", "global", "crypto"),
            silver_manifest_store=_InMemorySilverManifestStore(
                {
                    "silver_daily_asia": _silver_mf(
                        "silver_daily_asia", "asia", MANIFEST_SILVER_SUCCESS, {"macro": 3, "market": 3}
                    ),
                    "silver_daily_global": None,
                    "silver_daily_crypto": _silver_mf("silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY),
                }
            ),
            require_upstream_manifests=False,
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert)
    assert res_g1_missing["status"] == STATUS_FAIL_PROCESS
    assert res_g1_missing["error_info"]["missing_workflows"] == ["silver_daily_global"]
    assert reader_g1_missing.calls == [] and loader_g1_missing.loaded_dtos == []

    assert res_g1_failed["status"] == STATUS_FAIL_PROCESS
    assert "silver_daily_global" in res_g1_failed["error_info"]["failed_workflows"]
    assert reader_g1_failed.calls == []

    assert res_g1_empty["status"] == STATUS_EMPTY
    assert reader_g1_empty.calls == [] and loader_g1_empty.loaded_dtos == []

    assert res_g1_read_err["status"] == STATUS_FAIL_PROCESS
    assert reader_g1_read_err.calls == []

    assert res_g2_partial["status"] == STATUS_FAIL_PROCESS
    assert res_g2_partial["error_info"]["missing_domains"] == ["market"]
    assert loader_g2_partial.loaded_dtos == []

    assert res_ok["status"] == STATUS_SUCCESS
    assert res_ok["execution_date"] == "20260515"
    assert len(mf_store_ok.load_calls) == 3
    assert all(
        call["execution_date"] == "20260515"
        and call["start_date"] == "20260514"
        and call["end_date"] == "20260515"
        for call in mf_store_ok.load_calls
    )
    calls_by_domain = {call["subpath"]: call for call in reader_ok.calls}
    assert calls_by_domain["macro"]["start_date"] == datetime.date(2026, 5, 14) - datetime.timedelta(days=540)
    assert calls_by_domain["market"]["start_date"] == datetime.date(2026, 5, 14) - datetime.timedelta(days=150)
    assert any(
        "최소 룩백 거래일(5일)에 미달" in msg and "'macro': 2" in msg and "'market': 2" in msg
        for msg in warn_handler.messages
    )

    assert res_opt_manifest["status"] == STATUS_SUCCESS
    assert res_opt_manifest["execution_date"] == "20260515"
    assert {"macro", "market"} <= set(res_opt_manifest["loaded_tables"])
    assert {"feature_store/macro", "feature_store/market"} <= {
        dto.meta["table_path"] for dto in loader_opt_manifest.loaded_dtos
    }


_GOLD_MANIFEST_UPSTREAMS: tuple[str, ...] = (
    "silver_daily_asia",
    "silver_daily_global",
    "silver_daily_crypto",
)


def _make_silver_manifest_fixture(
    wf_id: str,
    market: str,
    status: str,
    loaded_tables: dict[str, int] | None = None,
) -> SilverRunManifest:
    """Gold 매니페스트 영속화 테스트용 최소 SilverRunManifest 픽스처를 생성한다."""
    return SilverRunManifest(
        workflow_id=wf_id,
        market=market,
        execution_date="20260515",
        status=status,
        created_at="2026-05-15T16:10:00+09:00",
        loaded_tables=loaded_tables if loaded_tables is not None else {},
    )


def _expected_silver_manifest_keys(
    workflows: tuple[str, ...] = _GOLD_MANIFEST_UPSTREAMS,
    *,
    prefix: str = "silver",
    execution_date: str = "20260515",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, str]:
    """상류 Silver 매니페스트 기대 S3 키 매핑(독립 문자열 규약 오라클)을 생성한다."""
    filename = f"manifest_{start_date}_{end_date}.json" if start_date and end_date else "manifest.json"
    return {
        wf: f"{prefix}/_manifests/workflow={wf}/date={execution_date}/{filename}"
        for wf in workflows
    }


def _make_gold_manifest_frames() -> dict[str, pd.DataFrame]:
    """2거래일(2026-05-14~15) 최소 macro·market Silver 원장을 생성한다."""
    return {
        "macro": pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-14", "2026-05-15"]),
                "job_id": ["kr_10y", "kr_10y"],
                "canonical_key": ["KR10Y", "KR10Y"],
                "value": [3.55, 3.60],
            }
        ),
        "market": pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-05-14", "2026-05-15"]),
                "job_id": ["kis_kospi_daily", "kis_kospi_daily"],
                "canonical_key": ["KOSPI", "KOSPI"],
                "close": [2550.0, 2600.0],
            }
        ),
    }


def _run_gold_with_manifests(
    task_name: str,
    *,
    frames: dict[str, pd.DataFrame] | None = None,
    read_error: Exception | None = None,
    read_subpaths: list[str] | None = None,
    table_outcomes: dict[str, bool | Exception] | None = None,
    silver_store: _InMemorySilverManifestStore | None = None,
    gold_store: _InMemoryGoldManifestStore | None = None,
    require_upstream_manifests: bool = True,
    execution_date: str | None = "20260515",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """공용 GoldWorkflowConfig와 경량 Protocol 더블로 GoldPipeline.run_batch를 실행한다."""
    resolved_frames = frames if frames is not None else _make_gold_manifest_frames()

    class _StubDomainReader:
        def read_date_range(self, subpath: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
            if read_subpaths is not None:
                read_subpaths.append(subpath)
            if read_error is not None:
                raise read_error
            return resolved_frames.get(subpath, pd.DataFrame()).copy()

        def log_batch_summary(self) -> None:
            return None

    gold_wf = GoldWorkflowConfig(
        description="gold manifest persistence",
        layer="gold",
        upstream=list(_GOLD_MANIFEST_UPSTREAMS),
        source_dataset="silver",
        target_dataset="gold",
        domains=["macro", "market"],
        lookback_trading_days=2,
        max_search_days=5,
    )
    pipeline = GoldPipeline(
        task_name,
        gold_wf,
        _StubDomainReader(),
        _SpyLoaderSvc(table_outcomes=table_outcomes),
        upstream_markets=("asia", "global", "crypto"),
        silver_manifest_store=silver_store,
        gold_manifest_store=gold_store,
        require_upstream_manifests=require_upstream_manifests,
    )
    return asyncio.run(
        pipeline.run_batch(execution_date=execution_date, start_date=start_date, end_date=end_date)
    )


def test_gold_pipeline_persists_gold_manifest_on_success_and_empty_outcomes() -> None:
    # 준비 (Arrange) — 정상·전원 휴장·부분 휴장(누락 1건) 상류 Silver 매니페스트 및 2거래일/직전일 전용 원장
    base_frames = _make_gold_manifest_frames()
    prior_only_frames = {domain: df.iloc[[0]].copy() for domain, df in base_frames.items()}
    valid_upstreams: dict[str, SilverRunManifest | None] = {
        "silver_daily_asia": _make_silver_manifest_fixture(
            "silver_daily_asia", "asia", MANIFEST_SILVER_SUCCESS, {"macro": 2, "market": 2}
        ),
        "silver_daily_global": _make_silver_manifest_fixture(
            "silver_daily_global", "global", MANIFEST_SILVER_EMPTY
        ),
        "silver_daily_crypto": _make_silver_manifest_fixture(
            "silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY
        ),
    }
    all_empty_upstreams: dict[str, SilverRunManifest | None] = {
        "silver_daily_asia": _make_silver_manifest_fixture(
            "silver_daily_asia", "asia", MANIFEST_SILVER_EMPTY
        ),
        "silver_daily_global": _make_silver_manifest_fixture(
            "silver_daily_global", "global", MANIFEST_SILVER_EMPTY
        ),
        "silver_daily_crypto": _make_silver_manifest_fixture(
            "silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY
        ),
    }
    partial_empty_upstreams: dict[str, SilverRunManifest | None] = {
        "silver_daily_asia": _make_silver_manifest_fixture(
            "silver_daily_asia", "asia", MANIFEST_SILVER_EMPTY
        ),
        "silver_daily_global": None,
        "silver_daily_crypto": _make_silver_manifest_fixture(
            "silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY
        ),
    }

    # 실행 (Act) — 단일일(커스텀 prefix)·구간 SUCCESS 및 EMPTY_MARKET 3분기(전원 휴장·빈 domain_frames·빈 평가 구간) + silver_store=None
    store_ok_daily = _InMemoryGoldManifestStore()
    res_ok_daily = _run_gold_with_manifests(
        "gold_ok_daily",
        frames=base_frames,
        silver_store=_InMemorySilverManifestStore(valid_upstreams, prefix="custom/silver"),
        gold_store=store_ok_daily,
    )

    store_ok_range = _InMemoryGoldManifestStore()
    res_ok_range = _run_gold_with_manifests(
        "gold_ok_range",
        frames=base_frames,
        silver_store=_InMemorySilverManifestStore(valid_upstreams),
        gold_store=store_ok_range,
        execution_date=None,
        start_date="20260514",
        end_date="20260515",
    )

    all_empty_reads: list[str] = []
    store_empty_all = _InMemoryGoldManifestStore()
    res_empty_all = _run_gold_with_manifests(
        "gold_empty_all",
        frames=base_frames,
        read_subpaths=all_empty_reads,
        silver_store=_InMemorySilverManifestStore(all_empty_upstreams),
        gold_store=store_empty_all,
        execution_date=None,
        start_date="20260514",
        end_date="20260515",
    )

    empty_domains_reads: list[str] = []
    store_empty_domains = _InMemoryGoldManifestStore()
    res_empty_domains = _run_gold_with_manifests(
        "gold_empty_domains",
        frames={},
        read_subpaths=empty_domains_reads,
        silver_store=_InMemorySilverManifestStore(partial_empty_upstreams),
        gold_store=store_empty_domains,
        require_upstream_manifests=False,
        execution_date=None,
        start_date="20260514",
        end_date="20260515",
    )

    empty_win_reads: list[str] = []
    store_empty_win = _InMemoryGoldManifestStore()
    res_empty_win = _run_gold_with_manifests(
        "gold_empty_win",
        frames=prior_only_frames,
        read_subpaths=empty_win_reads,
        silver_store=_InMemorySilverManifestStore(valid_upstreams),
        gold_store=store_empty_win,
        execution_date=None,
        start_date="20260515",
        end_date="20260516",
    )

    store_no_silver = _InMemoryGoldManifestStore()
    res_no_silver = _run_gold_with_manifests(
        "gold_no_silver",
        frames={},
        silver_store=None,
        gold_store=store_no_silver,
    )

    # 검증 (Assert) — 단일일/구간 키·커스텀 prefix·EMPTY 3분기(판독 호출 여부로 분기 구별)·저장 1건·계보 전파
    assert res_ok_daily["status"] == STATUS_SUCCESS
    assert (
        res_ok_daily["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_ok_daily/date=20260515/manifest.json"
    )
    assert len(store_ok_daily.saved) == 1
    saved_daily = store_ok_daily.saved[0]
    assert saved_daily.status == MANIFEST_GOLD_SUCCESS
    assert saved_daily.loaded_tables == res_ok_daily["loaded_tables"]
    assert saved_daily.loaded_tables["macro"] == 1
    assert saved_daily.loaded_tables["market"] == 1
    assert saved_daily.loaded_tables["cross_domain"] > 0
    assert saved_daily.evaluated_days == 1
    assert saved_daily.start_date is None and saved_daily.end_date is None and saved_daily.error is None
    assert saved_daily.upstream_manifests == _expected_silver_manifest_keys(prefix="custom/silver")

    assert res_ok_range["status"] == STATUS_SUCCESS
    assert (
        res_ok_range["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_ok_range/date=20260515/manifest_20260514_20260515.json"
    )
    assert len(store_ok_range.saved) == 1
    saved_range = store_ok_range.saved[0]
    assert saved_range.status == MANIFEST_GOLD_SUCCESS
    assert (saved_range.start_date, saved_range.end_date) == ("20260514", "20260515")
    assert saved_range.evaluated_days == 2
    assert saved_range.loaded_tables == res_ok_range["loaded_tables"]
    assert saved_range.loaded_tables["macro"] == 2 and saved_range.loaded_tables["market"] == 2
    assert saved_range.upstream_manifests == _expected_silver_manifest_keys(
        start_date="20260514", end_date="20260515"
    )

    assert res_empty_all["status"] == STATUS_EMPTY and all_empty_reads == []
    assert (
        res_empty_all["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_empty_all/date=20260515/manifest_20260514_20260515.json"
    )
    assert len(store_empty_all.saved) == 1
    saved_empty_all = store_empty_all.saved[0]
    assert saved_empty_all.status == MANIFEST_GOLD_EMPTY
    assert (saved_empty_all.start_date, saved_empty_all.end_date) == ("20260514", "20260515")
    assert saved_empty_all.loaded_tables == {} and saved_empty_all.evaluated_days == 0
    assert saved_empty_all.upstream_manifests == _expected_silver_manifest_keys(
        start_date="20260514", end_date="20260515"
    )

    # Gate 1 통과 후 Silver 원장 판독 결과 공백(if not domain_frames) 분기 도달 확인
    assert res_empty_domains["status"] == STATUS_EMPTY and set(empty_domains_reads) == {"macro", "market"}
    assert (
        res_empty_domains["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_empty_domains/date=20260515/manifest_20260514_20260515.json"
    )
    assert len(store_empty_domains.saved) == 1
    saved_empty_domains = store_empty_domains.saved[0]
    assert saved_empty_domains.status == MANIFEST_GOLD_EMPTY
    assert (saved_empty_domains.start_date, saved_empty_domains.end_date) == ("20260514", "20260515")
    assert saved_empty_domains.loaded_tables == {} and saved_empty_domains.evaluated_days == 0
    assert saved_empty_domains.upstream_manifests == _expected_silver_manifest_keys(
        ("silver_daily_asia", "silver_daily_crypto"), start_date="20260514", end_date="20260515"
    )

    # Gate 2 통과 후 평가 구간 산출 공백(if not feature_tables) 분기 도달 확인
    assert res_empty_win["status"] == STATUS_EMPTY and set(empty_win_reads) == {"macro", "market"}
    assert (
        res_empty_win["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_empty_win/date=20260516/manifest_20260515_20260516.json"
    )
    assert len(store_empty_win.saved) == 1
    saved_empty_win = store_empty_win.saved[0]
    assert saved_empty_win.status == MANIFEST_GOLD_EMPTY
    assert (saved_empty_win.start_date, saved_empty_win.end_date) == ("20260515", "20260516")
    assert saved_empty_win.loaded_tables == {} and saved_empty_win.evaluated_days == 0
    assert saved_empty_win.upstream_manifests == _expected_silver_manifest_keys(
        execution_date="20260516", start_date="20260515", end_date="20260516"
    )

    # 대표 1건: silver_manifest_store=None 시 upstream_manifests는 빈 매핑 유지
    assert res_no_silver["status"] == STATUS_EMPTY
    assert len(store_no_silver.saved) == 1
    assert store_no_silver.saved[0].status == MANIFEST_GOLD_EMPTY
    assert store_no_silver.saved[0].upstream_manifests == {}


def test_gold_pipeline_persists_gold_manifest_on_failures_and_compat_modes() -> None:
    # 준비 (Arrange) — 정상 및 1건 누락 상류 Silver 매니페스트와 2거래일 원장
    base_frames = _make_gold_manifest_frames()
    valid_upstreams: dict[str, SilverRunManifest | None] = {
        "silver_daily_asia": _make_silver_manifest_fixture(
            "silver_daily_asia", "asia", MANIFEST_SILVER_SUCCESS, {"macro": 2, "market": 2}
        ),
        "silver_daily_global": _make_silver_manifest_fixture(
            "silver_daily_global", "global", MANIFEST_SILVER_EMPTY
        ),
        "silver_daily_crypto": _make_silver_manifest_fixture(
            "silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY
        ),
    }
    missing_global_upstreams: dict[str, SilverRunManifest | None] = {
        "silver_daily_asia": _make_silver_manifest_fixture(
            "silver_daily_asia", "asia", MANIFEST_SILVER_SUCCESS, {"macro": 2}
        ),
        "silver_daily_global": None,
        "silver_daily_crypto": _make_silver_manifest_fixture(
            "silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY
        ),
    }

    # 실행 (Act) — Gate 1/2 · 부분 적재 · 도메인(구간)/시스템 예외 · 실패 best-effort · SUCCESS 저장 실패 · bad_date · store=None
    store_g1 = _InMemoryGoldManifestStore()
    res_g1 = _run_gold_with_manifests(
        "gold_g1",
        frames=base_frames,
        silver_store=_InMemorySilverManifestStore(missing_global_upstreams),
        gold_store=store_g1,
    )

    store_g2 = _InMemoryGoldManifestStore()
    res_g2 = _run_gold_with_manifests(
        "gold_g2",
        frames={"macro": base_frames["macro"], "market": pd.DataFrame()},
        silver_store=_InMemorySilverManifestStore(valid_upstreams),
        gold_store=store_g2,
    )

    store_partial = _InMemoryGoldManifestStore()
    res_partial = _run_gold_with_manifests(
        "gold_partial",
        frames=base_frames,
        table_outcomes={"feature_store/market": False},
        silver_store=_InMemorySilverManifestStore(valid_upstreams),
        gold_store=store_partial,
    )

    store_domain_err = _InMemoryGoldManifestStore()
    res_domain_err = _run_gold_with_manifests(
        "gold_domain_err",
        read_error=ReaderError("s3 read boom"),
        silver_store=_InMemorySilverManifestStore(valid_upstreams),
        gold_store=store_domain_err,
        execution_date=None,
        start_date="20260514",
        end_date="20260515",
    )

    store_sys_err = _InMemoryGoldManifestStore()
    res_sys_err = _run_gold_with_manifests(
        "gold_sys_err",
        read_error=RuntimeError("unexpected crash"),
        silver_store=_InMemorySilverManifestStore(valid_upstreams),
        gold_store=store_sys_err,
    )

    store_fail_save_err = _InMemoryGoldManifestStore(fail_on_save=True)
    res_fail_save_err = _run_gold_with_manifests(
        "gold_fail_save_err",
        frames=base_frames,
        silver_store=_InMemorySilverManifestStore(missing_global_upstreams),
        gold_store=store_fail_save_err,
    )

    store_success_save_err = _InMemoryGoldManifestStore(fail_on_save=True)
    res_success_save_err = _run_gold_with_manifests(
        "gold_success_save_err",
        frames=base_frames,
        silver_store=_InMemorySilverManifestStore(valid_upstreams),
        gold_store=store_success_save_err,
    )

    store_bad_date = _InMemoryGoldManifestStore()
    res_bad_date = _run_gold_with_manifests(
        "gold_bad_date",
        frames=base_frames,
        gold_store=store_bad_date,
        execution_date="20260230",
    )

    res_no_store_ok = _run_gold_with_manifests("gold_no_store_ok", frames=base_frames, gold_store=None)
    res_no_store_fail = _run_gold_with_manifests(
        "gold_no_store_fail", read_error=ReaderError("no store err"), gold_store=None
    )

    # 검증 (Assert) — 전 실패 분기 저장 1건·계보/구간 키 전파, best-effort vs 비-best-effort, 하위 호환
    assert res_g1["status"] == STATUS_FAIL_PROCESS
    assert res_g1["manifest_key"] == "gold/feature_store/_manifests/workflow=gold_g1/date=20260515/manifest.json"
    assert len(store_g1.saved) == 1
    assert store_g1.saved[0].status == MANIFEST_GOLD_FAILED
    assert store_g1.saved[0].error is not None
    # 미존재(None) 상류 silver_daily_global은 계보 매핑에서 제외되어야 함
    assert store_g1.saved[0].upstream_manifests == _expected_silver_manifest_keys(
        ("silver_daily_asia", "silver_daily_crypto")
    )

    assert res_g2["status"] == STATUS_FAIL_PROCESS
    assert res_g2["manifest_key"] == "gold/feature_store/_manifests/workflow=gold_g2/date=20260515/manifest.json"
    assert len(store_g2.saved) == 1
    assert store_g2.saved[0].status == MANIFEST_GOLD_FAILED
    assert store_g2.saved[0].error and "market" in store_g2.saved[0].error
    assert store_g2.saved[0].upstream_manifests == _expected_silver_manifest_keys()

    assert res_partial["status"] == STATUS_FAIL_PROCESS
    assert (
        res_partial["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_partial/date=20260515/manifest.json"
    )
    assert len(store_partial.saved) == 1
    saved_partial = store_partial.saved[0]
    assert saved_partial.status == MANIFEST_GOLD_FAILED
    assert "market" not in saved_partial.loaded_tables
    assert saved_partial.loaded_tables["macro"] == 1
    assert saved_partial.evaluated_days == 1
    assert saved_partial.error and "적재 실패" in saved_partial.error
    assert saved_partial.upstream_manifests == _expected_silver_manifest_keys()

    assert res_domain_err["status"] == STATUS_FAIL_PROCESS
    assert (
        res_domain_err["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_domain_err/date=20260515/manifest_20260514_20260515.json"
    )
    assert len(store_domain_err.saved) == 1
    saved_domain_err = store_domain_err.saved[0]
    assert saved_domain_err.status == MANIFEST_GOLD_FAILED
    assert (saved_domain_err.start_date, saved_domain_err.end_date) == ("20260514", "20260515")
    assert saved_domain_err.error == "s3 read boom"
    assert saved_domain_err.upstream_manifests == _expected_silver_manifest_keys(
        start_date="20260514", end_date="20260515"
    )

    assert res_sys_err["status"] == STATUS_SYSTEM_ERROR
    assert (
        res_sys_err["manifest_key"]
        == "gold/feature_store/_manifests/workflow=gold_sys_err/date=20260515/manifest.json"
    )
    assert len(store_sys_err.saved) == 1
    assert store_sys_err.saved[0].status == MANIFEST_GOLD_FAILED
    assert store_sys_err.saved[0].error and "unexpected crash" in store_sys_err.saved[0].error
    assert store_sys_err.saved[0].upstream_manifests == _expected_silver_manifest_keys()

    # 실패 경로 best-effort: 저장 실패 시에도 원래 Gate 1 실패 상태·error_info를 마스킹하지 않음
    assert res_fail_save_err["status"] == STATUS_FAIL_PROCESS
    assert res_fail_save_err["manifest_key"] is None
    assert res_fail_save_err["error_info"]["missing_workflows"] == ["silver_daily_global"]
    assert store_fail_save_err.saved == []

    # SUCCESS 경로 비-best-effort: 매니페스트 저장 실패 시 LoaderError가 배치 실패로 전파·보존됨
    assert res_success_save_err["status"] == STATUS_FAIL_PROCESS
    assert res_success_save_err["manifest_key"] is None
    assert res_success_save_err["error_info"]["error_type"] == "LoaderError"
    assert "gold manifest save failed" in res_success_save_err["error_info"]["message"]
    assert store_success_save_err.saved == []

    assert res_bad_date["status"] == STATUS_FAIL_PROCESS
    assert res_bad_date["manifest_key"] is None
    assert store_bad_date.saved == []

    assert res_no_store_ok["status"] == STATUS_SUCCESS and res_no_store_ok["manifest_key"] is None
    assert res_no_store_fail["status"] == STATUS_FAIL_PROCESS and res_no_store_fail["manifest_key"] is None
