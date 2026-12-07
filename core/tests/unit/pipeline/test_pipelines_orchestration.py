"""src.pipeline(AbstractPipeline · BronzePipeline · SilverPipeline · GoldPipeline) 단위 테스트."""

import asyncio
import datetime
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
    PreprocessorError,
)
from src.loader.providers.s3_parquet_loader import WRITE_MODE_UPSERT_MONTHLY
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY,
    STATUS_EMPTY_JOBS,
    STATUS_FAIL_LOAD,
    STATUS_FAIL_PROCESS,
    STATUS_SUCCESS,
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
        schedule_group="asia",
    )


class _SpyLoaderSvc:
    """적재 DTO 기록, target key 결정론 반환, 선택적 실패 주입용 Protocol 더블."""

    def __init__(self, fail_source_id: str | None = None, return_false: bool = False) -> None:
        self._fail_source_id = fail_source_id
        self._return_false = return_false
        self.loaded_dtos: list[Any] = []
        self.summary_calls: int = 0

    def execute_load(self, dto: Any) -> bool:
        self.loaded_dtos.append(dto)
        if self._fail_source_id and dto.meta.get("source_id") == self._fail_source_id:
            raise LoaderError("load boom")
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

    # 검증 (Assert)
    assert parsed == datetime.date(2026, 5, 15)
    assert parsed_none_range is None
    assert parsed_valid_range == (datetime.date(2026, 5, 1), datetime.date(2026, 5, 15))
    assert list(part_from_col[["year", "month"]].iloc[0]) == ["2026", "05"]
    assert list(part_from_idx[["year", "month", "day"]].iloc[0]) == ["2026", "05", "14"]
    assert list(part_empty_idx.columns) == ["close", "year", "month"] and part_empty_idx.empty
    assert part_fallback["year"].iloc[0] == "2026"
    assert list(part_noop.columns) == ["close"]

    with pytest.raises(ConfigurationError) as exc_bad_date:
        parse_execution_date("20260230")
    assert exc_bad_date.value.error_code == ConfigErrorCode.INVALID_ENV
    with pytest.raises(ConfigurationError):
        parse_date_range("20260501", None)
    with pytest.raises(ConfigurationError):
        parse_date_range("20260520", "20260515")
    with pytest.raises(KeyError):
        attach_date_partitions(df_no_date, partition_cols=["year"])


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
# 3. SilverPipeline Manifest 게이트 · 3테이블 Long 정규화 · 도메인 지표 · 미래일 차단
# ==============================================================================
def test_silver_pipeline_reads_manifest_bundles_builds_three_long_tables_and_blocks_future_dates() -> None:
    # 준비 (Arrange) — KIS 시세(미래일 포함) + ECOS 금리 2종(장단기 금리차 산출) + 휴장 1종
    kis_policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output1", "output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "bstp_nmix_prpr": {"name": "close", "type": "float32"},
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
    job_specs = {
        "kis_kospi": _make_spec("kis_kospi", source_id="kis_dom", provider="KIS", schema_id="kis", asset_class="market"),
        "kis_holiday": _make_spec("kis_holiday", source_id="kis_dom", provider="KIS", schema_id="kis", asset_class="market"),
        "ecos_10y": _make_spec("ecos_10y", source_id="ecos_daily", provider="ECOS", schema_id="ecos", asset_class="macro"),
        "ecos_3y": _make_spec("ecos_3y", source_id="ecos_daily", provider="ECOS", schema_id="ecos", asset_class="macro"),
    }
    transformer_svc = TransformerService(
        schemas={"kis": kis_policy, "ecos": ecos_policy},
        job_schema_map={jid: spec.schema_id for jid, spec in job_specs.items()},
    )
    manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T00:00:00+09:00",
        sources={
            "kis_dom": SourceBundleRecord("kis_dom", "KIS", "bronze/kis_dom.jsonl.zst", ("kis_kospi", "kis_holiday")),
            "ecos_daily": SourceBundleRecord("ecos_daily", "ECOS", "bronze/ecos_daily.jsonl.zst", ("ecos_10y", "ecos_3y")),
        },
        jobs={
            "kis_kospi": JobRunRecord("kis_kospi", "kis_dom", "KIS", MANIFEST_JOB_SUCCESS, 2),
            "kis_holiday": JobRunRecord("kis_holiday", "kis_dom", "KIS", MANIFEST_JOB_EMPTY, 0),
            "ecos_10y": JobRunRecord("ecos_10y", "ecos_daily", "ECOS", MANIFEST_JOB_SUCCESS, 1),
            "ecos_3y": JobRunRecord("ecos_3y", "ecos_daily", "ECOS", MANIFEST_JOB_SUCCESS, 1),
        },
    )

    class _BundleReaderSvc:
        def read_object_stream(self, s3_key: str, *, source_layer: str, batch_size: int = 10000, label: str = "") -> Iterator[Any]:
            if s3_key == "bronze/kis_dom.jsonl.zst":
                yield [
                    {
                        "job_id": "kis_kospi",
                        "payload": {
                            "rt_cd": "0",
                            "output1": {},
                            "output2": [
                                {"stck_bsop_date": "20260515", "bstp_nmix_prpr": "2650.5"},
                                {"stck_bsop_date": "20260516", "bstp_nmix_prpr": "9999.0"},  # 미래 거래일 차단 대상
                            ],
                        },
                    }
                ]
            else:
                yield [
                    {"job_id": "ecos_10y", "payload": {"StatisticSearch": {"row": [{"TIME": "20260515", "DATA_VALUE": "3.60"}]}}},
                    {"job_id": "ecos_3y", "payload": {"StatisticSearch": {"row": [{"TIME": "20260515", "DATA_VALUE": "3.20"}]}}},
                ]

        def read_stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
            return iter([])

        def log_batch_summary(self) -> None:
            return None

    indicators = {
        "kr_spread_10y_3y": DomainIndicatorConfig(
            description="국고채 금리차",
            scope="asia",
            category="yield_spread",
            operation="spread",
            left_job="ecos_10y",
            left_col="value",
            right_job="ecos_3y",
            right_col="value",
        )
    }
    loader_svc = _SpyLoaderSvc()
    silver = SilverPipeline(
        task_name="silver_daily_asia",
        workflow_config=SilverWorkflowConfig(
            description="silver asia",
            layer="silver",
            upstream="bronze_daily_asia",
            source_dataset="bronze",
            target_dataset="silver",
        ),
        reader_service=_BundleReaderSvc(),
        transformer_service=transformer_svc,
        loader_service=loader_svc,
        job_specs=job_specs,
        market="asia",
        manifest_store=_InMemoryManifestStore(preset=manifest),
        indicators=indicators,
    )

    # 실행 (Act)
    summary = asyncio.run(silver.run_batch(execution_date="20260515"))

    # 검증 (Assert) — 3개 Long 원장(market_ohlcv, macro_series, domain_indicators) 월별 Upsert + 미래일 차단
    assert summary["status"] == STATUS_SUCCESS
    assert (summary["success_jobs"], summary["skip_jobs"], summary["fail_jobs"]) == (3, 1, 0)
    assert {d["job_id"]: d["status"] for d in summary["details"]}["kis_holiday"] == STATUS_SKIPPED_EMPTY
    by_table = {dto.meta["table_path"]: dto for dto in loader_svc.loaded_dtos}
    assert set(by_table) == {
        "market_ohlcv/market=asia",
        "macro_series/market=asia",
        "domain_indicators/market=asia",
    }
    assert all(dto.meta["write_mode"] == WRITE_MODE_UPSERT_MONTHLY for dto in loader_svc.loaded_dtos)

    ohlcv_df = by_table["market_ohlcv/market=asia"].data
    assert list(ohlcv_df["trade_date"]) == [pd.Timestamp("2026-05-15")]
    assert ohlcv_df["close"].iloc[0] == pytest.approx(2650.5)

    ind_df = by_table["domain_indicators/market=asia"].data
    assert ind_df["indicator_id"].iloc[0] == "kr_spread_10y_3y"
    assert ind_df["value"].iloc[0] == pytest.approx(0.40, abs=1e-5)


def test_silver_pipeline_blocks_load_on_manifest_failures_or_missing_source_bundle() -> None:
    # 준비 (Arrange) — 1) Manifest에 failed_job_ids 존재  2) Manifest는 성공이나 소스 번들 누락
    specs = {"j1": _make_spec("j1", source_id="src_1", provider="ECOS", schema_id="ecos", asset_class="macro")}
    ecos_policy = SchemaPolicyConfig(
        provider="ECOS",
        payload_type="dict",
        explode_targets=["StatisticSearch.row"],
        columns={"TIME": {"name": "trade_date", "type": "date"}, "DATA_VALUE": {"name": "value", "type": "float32"}},
    )
    ts = TransformerService(schemas={"ecos": ecos_policy}, job_schema_map={"j1": "ecos"})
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
        sources={},  # src_1 번들 누락
        jobs={"j1": JobRunRecord("j1", "src_1", "ECOS", MANIFEST_JOB_SUCCESS, 1)},
    )

    class _EmptyReader:
        def read_object_stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
            return iter([])

        def read_stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
            return iter([])

        def log_batch_summary(self) -> None:
            return None

    loader_a = _SpyLoaderSvc()
    loader_b = _SpyLoaderSvc()

    # 실행 (Act)
    res_failed = asyncio.run(
        SilverPipeline(
            "s_fail", wf, _EmptyReader(), ts, loader_a, job_specs=specs, market="asia", manifest_store=_InMemoryManifestStore(failed_manifest)
        ).run_batch(execution_date="20260515")
    )
    res_missing_bundle = asyncio.run(
        SilverPipeline(
            "s_miss", wf, _EmptyReader(), ts, loader_b, job_specs=specs, market="asia", manifest_store=_InMemoryManifestStore(missing_bundle_manifest)
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert)
    assert res_failed["status"] == STATUS_FAIL_PROCESS and loader_a.loaded_dtos == []
    assert res_missing_bundle["status"] == STATUS_FAIL_PROCESS and loader_b.loaded_dtos == []
    assert res_missing_bundle["details"][0]["status"] == STATUS_FAIL_READ


# ==============================================================================
# 4. GoldPipeline 다중 시장 범위 판독 · 교차 지표 · 인과 슬라이딩 · 휴장일 · 에러 가드
# ==============================================================================
def test_gold_pipeline_merges_markets_computes_cross_indicators_and_slides_causally() -> None:
    # 준비 (Arrange) — asia(금리·지수) + global(미국 금리) Silver Long 원장 + 교차 지표(kr_us_10y_spread)
    ohlcv_asia = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-15", "2026-05-16"]),
            "job_id": ["kospi"] * 4,
            "close": [2500.0, 2550.0, 2600.0, 9999.0],  # 05-16은 미래 행 차단 대상
        }
    )
    macro_asia = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-15"]),
            "job_id": ["kr_10y"] * 3,
            "frequency": ["D"] * 3,
            "value": [3.50, 3.55, 3.60],
        }
    )
    macro_global = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-15"]),
            "job_id": ["us_10y"] * 3,
            "frequency": ["D"] * 3,
            "value": [4.50, 4.65, 4.70],
        }
    )

    class _RangeSilverReader:
        def read_date_range(
            self,
            subpath: str,
            start_date: datetime.date,
            end_date: datetime.date,
            *,
            source_layer: str,
            date_col: str = "trade_date",
        ) -> pd.DataFrame:
            mapping = {
                "market_ohlcv/market=asia": ohlcv_asia,
                "macro_series/market=asia": macro_asia,
                "macro_series/market=global": macro_global,
            }
            return mapping.get(subpath, pd.DataFrame()).copy()

        def log_batch_summary(self) -> None:
            return None

    captured_windows: list[pd.DataFrame] = []

    class _CapturingPreproc:
        def execute_preprocessing_job(self, market_data: pd.DataFrame) -> dict[str, pd.DataFrame]:
            captured_windows.append(market_data.copy())
            last_row = market_data.iloc[[-1]]
            return {
                "bucket_impute_locf_detect_iqr_refine_clipping": last_row.copy(),
                "missing_indicator_mask": pd.DataFrame(0, index=last_row.index, columns=last_row.columns),
                "target_sample_weights": pd.DataFrame(1.0, index=last_row.index, columns=last_row.columns),
            }

        def log_preprocessing_summary(self) -> None:
            return None

    cross_indicators = {
        "kr_us_10y_spread": DomainIndicatorConfig(
            description="한-미 10년 금리차",
            scope="cross",
            category="cross_rate_spread",
            operation="spread",
            left_job="kr_10y",
            left_col="value",
            right_job="us_10y",
            right_col="value",
        )
    }

    def _gold_cfg(persist_masks: bool) -> GoldWorkflowConfig:
        return GoldWorkflowConfig(
            description="gold market",
            layer="gold",
            upstream=["silver_daily_asia", "silver_daily_global"],
            source_dataset="silver",
            target_dataset="gold",
            target_subpath="market_mart",
            lookback_trading_days=2,
            max_search_days=5,
            persist_masks=persist_masks,
        )

    loader_range = _SpyLoaderSvc()
    loader_no_masks = _SpyLoaderSvc()

    # 실행 (Act) — 1) RANGE(05-14~05-15) 2거래일 인과 슬라이딩 + 마스크 영속화  2) 단일 일배치 persist_masks=False
    res_range = asyncio.run(
        GoldPipeline(
            task_name="gold_daily_market",
            workflow_config=_gold_cfg(persist_masks=True),
            reader_service=_RangeSilverReader(),
            preprocessor_service=_CapturingPreproc(),
            loader_service=loader_range,
            upstream_markets=("asia", "global"),
            indicators=cross_indicators,
        ).run_batch(start_date="20260514", end_date="20260515")
    )
    res_no_masks = asyncio.run(
        GoldPipeline(
            task_name="gold_daily_market",
            workflow_config=_gold_cfg(persist_masks=False),
            reader_service=_RangeSilverReader(),
            preprocessor_service=_CapturingPreproc(),
            loader_service=loader_no_masks,
            upstream_markets=("asia", "global"),
            indicators=cross_indicators,
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert) — 1) 첫 슬라이딩(05-14)에 05-15 미래 누수 없음, 두 번째(05-15)에 05-16 없음
    assert res_range["status"] == STATUS_SUCCESS
    assert (res_range["evaluated_days"], res_range["total_buckets"], res_range["persisted_masks"]) == (2, 1, 2)
    assert list(captured_windows[0].index) == list(pd.to_datetime(["2026-05-13", "2026-05-14"]))
    assert list(captured_windows[1].index) == list(pd.to_datetime(["2026-05-14", "2026-05-15"]))

    # 2) 단일 정책 고정 subpath="market_mart" 및 교차 지표 손계산 [-1.10, -1.10]
    mart_dto = next(d for d in loader_range.loaded_dtos if d.meta["table_path"] == "market_mart")
    assert mart_dto.meta["write_mode"] == WRITE_MODE_UPSERT_MONTHLY
    assert list(mart_dto.data["indicator_kr_us_10y_spread"]) == pytest.approx([-1.10, -1.10])
    assert (res_no_masks["persisted_masks"], len(loader_no_masks.loaded_dtos)) == (0, 1)


def test_gold_pipeline_guards_empty_markets_holiday_skip_empty_buckets_and_preprocessor_error() -> None:
    # 준비 (Arrange)
    class _FixedReader:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df
            self.summary_calls = 0

        def read_date_range(self, subpath: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
            return self._df.copy() if subpath == "market_ohlcv/market=asia" else pd.DataFrame()

        def log_batch_summary(self) -> None:
            self.summary_calls += 1

    class _EmptyBucketPreproc:
        def execute_preprocessing_job(self, market_data: pd.DataFrame) -> dict[str, pd.DataFrame]:
            return {"missing_indicator_mask": market_data}

        def log_preprocessing_summary(self) -> None:
            return None

    class _ErrorPreproc:
        def execute_preprocessing_job(self, market_data: pd.DataFrame) -> dict[str, pd.DataFrame]:
            raise PreprocessorError("preprocess boom")

        def log_preprocessing_summary(self) -> None:
            return None

    wf = GoldWorkflowConfig(
        description="gold guards",
        layer="gold",
        upstream=["silver_daily_asia"],
        source_dataset="silver",
        target_dataset="gold",
        lookback_trading_days=2,
        max_search_days=4,
        persist_masks=True,
    )
    valid_ohlcv = pd.DataFrame(
        {"trade_date": [pd.Timestamp("2026-05-15")], "job_id": ["kospi"], "close": [2600.0]}
    )
    holiday_only_ohlcv = pd.DataFrame(
        {"trade_date": [pd.Timestamp("2026-05-14")], "job_id": ["kospi"], "close": [2550.0]}
    )
    err_reader = _FixedReader(valid_ohlcv)
    holiday_loader = _SpyLoaderSvc()
    empty_loader = _SpyLoaderSvc()
    err_loader = _SpyLoaderSvc()

    # 실행 (Act)
    with pytest.raises(ConfigurationError):
        GoldPipeline("g_bad", wf, err_reader, _EmptyBucketPreproc(), err_loader, upstream_markets=())

    # 일배치 기준일(05-15)에 신규 거래 행이 없으면(휴장일) 재전처리·중복 적재 없이 STATUS_EMPTY
    res_holiday = asyncio.run(
        GoldPipeline(
            "g_hol", wf, _FixedReader(holiday_only_ohlcv), _EmptyBucketPreproc(), holiday_loader, upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )
    res_empty = asyncio.run(
        GoldPipeline(
            "g_emp", wf, _FixedReader(valid_ohlcv), _EmptyBucketPreproc(), empty_loader, upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )
    res_err = asyncio.run(
        GoldPipeline(
            "g_err", wf, err_reader, _ErrorPreproc(), err_loader, upstream_markets=("asia",)
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert)
    assert res_holiday["status"] == STATUS_EMPTY and holiday_loader.loaded_dtos == []
    assert res_empty["status"] == STATUS_FAIL_PROCESS and empty_loader.loaded_dtos == []
    assert res_err["status"] == STATUS_FAIL_PROCESS and err_reader.summary_calls == 1 and err_loader.loaded_dtos == []
