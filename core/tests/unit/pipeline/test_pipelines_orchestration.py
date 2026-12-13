"""src.pipeline(AbstractPipeline · BronzePipeline · SilverPipeline · GoldPipeline) 단위 테스트."""

import asyncio
import datetime
import math
from collections.abc import Iterator
from types import TracebackType
from typing import Any, Self

import pandas as pd
import pytest

from src.common.dtos import ExtractedDTO, ResolvedJobSpec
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
from src.pipeline.gold_pipeline import GoldPipeline
from src.pipeline.manifest import (
    MANIFEST_JOB_EMPTY,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    BronzeRunManifest,
    JobRunRecord,
    SourceBundleRecord,
)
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
        return self._preset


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
    ) -> tuple[BronzePipeline, _SpyLoaderSvc, _InMemoryManifestStore]:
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
            extractor_service=_DummyExtractorSvc(),
            loader_service=loader,
            job_specs=specs,
            manifest_store=manifest_store,
            extract_mode=extract_mode,
        )
        return pipe, loader, manifest_store

    mixed_specs = {
        "ok_job": _make_spec("ok_job", source_id="src_ok"),
        "empty_holiday": _make_spec("empty_holiday", source_id="src_ok"),
        "fail_extract": _make_spec("fail_extract", source_id="src_ok"),
        "fail_load": _make_spec("fail_load", source_id="src_fail_load"),
    }

    # 실행 (Act) — 1) 성공 2건(데이터1+휴장1)/총 4건 = 50% >= 40% 통과  2) 90% SLA 실패(매니페스트 선행 저장)
    ok_pipe, ok_loader, ok_mstore = _make_bronze(mixed_specs, min_success_rate=0.4)
    sla_pipe, _, sla_mstore = _make_bronze(mixed_specs, min_success_rate=0.9)
    cfg_pipe, _, _ = _make_bronze({"config_boom": _make_spec("config_boom")}, min_success_rate=0.3)
    empty_pipe, _, _ = _make_bronze({}, min_success_rate=0.3)

    ok_summary = asyncio.run(ok_pipe.run_batch(execution_date="20260515"))
    empty_summary = asyncio.run(empty_pipe.run_batch(execution_date="20260515"))
    with pytest.raises(AriaError):
        asyncio.run(sla_pipe.run_batch(execution_date="20260515"))
    with pytest.raises(ConfigurationError):
        asyncio.run(cfg_pipe.run_batch(execution_date="20260515"))
    with pytest.raises(ConfigurationError) as exc_mode_conflict:
        asyncio.run(ok_pipe.run_batch(start_date="20260501", end_date="20260515"))

    # 검증 (Assert) — D-1 미차감("20260515"), source_id JSONL 번들링, 매니페스트 3상태 기록
    assert ok_summary["status"] == STATUS_SUCCESS
    assert (ok_summary["success"], ok_summary["data_jobs"], ok_summary["empty_jobs"], ok_summary["fail"]) == (2, 1, 1, 2)
    assert all(dto.meta["partition_date"] == "20260515" for dto in ok_loader.loaded_dtos)
    assert all(dto.meta["bundle_format"] == "jsonl" for dto in ok_loader.loaded_dtos)
    assert {d["job_id"]: d["status"] for d in ok_summary["details"]} == {
        "ok_job": STATUS_SUCCESS,
        "empty_holiday": STATUS_SUCCESS,
        "fail_extract": STATUS_FAIL_EXTRACT,
        "fail_load": STATUS_FAIL_LOAD,
    }
    assert len(ok_mstore.saved) == 1
    assert ok_mstore.saved[0].empty_job_ids == ["empty_holiday"]
    assert ok_mstore.saved[0].failed_job_ids == ["fail_extract", "fail_load"]
    assert len(sla_mstore.saved) == 1  # SLA 예외 전 매니페스트 선행 영속화 확인
    assert empty_summary["status"] == STATUS_EMPTY_JOBS
    assert exc_mode_conflict.value.error_code == ConfigErrorCode.INVALID_ENV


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
    silver_range = SilverPipeline(
        task_name="silver_daily_asia",
        workflow_config=silver_wf,
        reader_service=_BundleReaderSvc(),
        transformer_service=transformer_svc,
        loader_service=loader_range,
        job_specs=job_specs,
        market="asia",
        manifest_store=_InMemoryManifestStore(preset=manifest),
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

    market_df = by_table["market"].data
    assert list(market_df["trade_date"]) == [pd.Timestamp("2026-05-15"), pd.Timestamp("2026-05-15")]
    market_by_job = market_df.set_index("job_id")
    assert market_by_job.loc["kis_kospi", "close"] == pytest.approx(2650.5)
    assert market_by_job.loc["kis_kospi", "instrument_type"] == "index"
    assert market_by_job.loc["kis_usdkrw", "instrument_type"] == "fx"

    for non_market in ("macro", "commodity", "crypto", "equity"):
        assert "instrument_type" not in by_table[non_market].data.columns

    # 구간 백필 하한 경계 검증: 2026-05-13(< start_date) 및 2026-05-16(> end_date) 제외, 2026-05-14~15 유지
    assert range_summary["status"] == STATUS_SUCCESS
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
    res_tr_err = asyncio.run(
        SilverPipeline(
            "s_tr", wf, _ConfigurableReader("dual_valid"), _FaultyTransformer("transform_err"), _SpyLoaderSvc(),
            job_specs=specs_single, market="asia",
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
    # 부분 적재 실패(macro 성공 후 market False 반환 -> LoaderError -> STATUS_FAIL_PROCESS)
    loader_partial = _SpyLoaderSvc(table_outcomes={"market": False})
    res_partial_load = asyncio.run(
        SilverPipeline(
            "s_pload", wf, _ConfigurableReader("dual_valid"), ts_dual, loader_partial, job_specs=specs_dual, market="asia"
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
    assert res_missing_date["status"] == STATUS_FAIL_PROCESS and res_missing_date["details"][0]["status"] == STATUS_FAIL_TRANSFORM
    assert res_tr_err["status"] == STATUS_FAIL_PROCESS and res_tr_err["details"][0]["status"] == STATUS_FAIL_TRANSFORM
    assert res_tr_unknown["status"] == STATUS_FAIL_PROCESS and res_tr_unknown["details"][0]["status"] == STATUS_FAIL_UNKNOWN
    assert res_tr_cfg["status"] == STATUS_FAIL_PROCESS
    assert res_partial_load["status"] == STATUS_FAIL_PROCESS and loader_partial.summary_calls == 1
    assert res_sys_crash["status"] == STATUS_SYSTEM_ERROR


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
            _SpyLoaderSvc(table_outcomes={"feature_store/market": LoaderError("put failed")}),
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
    assert res_load_err["status"] == STATUS_FAIL_PROCESS
    assert {d["table_name"]: d["status"] for d in res_load_err["details"]}["market"] == STATUS_FAIL_LOAD
    assert res_load_unknown["status"] == STATUS_FAIL_PROCESS
    assert {d["table_name"]: d["status"] for d in res_load_unknown["details"]}["market"] == STATUS_FAIL_UNKNOWN
    assert res_load_cfg["status"] == STATUS_FAIL_PROCESS
