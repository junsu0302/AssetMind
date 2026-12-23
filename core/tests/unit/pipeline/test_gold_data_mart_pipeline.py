"""src.pipeline.gold_data_mart_pipeline(GoldDataMartPipeline 오케스트레이션) 단위 테스트."""

from __future__ import annotations

import asyncio
import datetime
import logging
from typing import Any

import pandas as pd

from src.common.log import LogManager
from src.config.schemas.pipeline import GoldDataMartWorkflowConfig, PreprocessingConfig
from src.exceptions import (
    ConfigErrorCode,
    ConfigurationError,
    LoaderError,
    PreprocessorServiceError,
    ReaderError,
)
from src.loader.providers.s3_parquet_loader import WRITE_MODE_UPSERT_MONTHLY
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY,
    STATUS_FAIL_LOAD,
    STATUS_FAIL_PROCESS,
    STATUS_FAIL_UNKNOWN,
    STATUS_SUCCESS,
    STATUS_SYSTEM_ERROR,
)
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_EMPTY,
    MANIFEST_GOLD_FAILED,
    MANIFEST_GOLD_SUCCESS,
    GoldRunManifest,
    build_gold_manifest_key,
)
from src.pipeline.gold_data_mart_pipeline import GoldDataMartPipeline
from src.preprocessor.preprocessor_service import PreprocessorService
from src.reader.providers.s3_parquet_reader import MONTHLY_PARQUET_FILENAME


# ==============================================================================
# Lightweight In-Memory Doubles & Deterministic Toy Fixtures
# ==============================================================================
def _make_workflow_config(**overrides: Any) -> GoldDataMartWorkflowConfig:
    """결정론적 소형 GoldDataMartWorkflowConfig를 생성한다."""
    payload: dict[str, Any] = {
        "description": "synthetic KOSPI data mart",
        "layer": "gold_data_mart",
        "upstream": "gold_daily_feature_store",
        "source_dataset": "gold",
        "target_dataset": "gold",
        "task_id": "kospi_swing_20d",
        "entity_id": "KOSPI",
        "anchor_job_id": "kis_kospi_daily",
        "domains": ["macro", "market"],
        "forecast_horizon_days": 2,
        "regime_window_days": 3,
        "clamp_sigma": 3.0,
        "lookback_trading_days": 4,
        "max_search_days": 60,
        "target_retroactive_buffer_days": 45,
        "preprocess_enabled": False,
    }
    payload.update(overrides)
    return GoldDataMartWorkflowConfig.model_validate(payload)


def _make_preprocessing_cfg() -> PreprocessingConfig:
    """실제 YAML 없이 동작하는 단일 정책 소형 PreprocessingConfig를 생성한다."""
    return PreprocessingConfig.model_validate(
        {
            "gap_thresholds": {"short_ratio": 0.10, "medium_ratio": 0.25},
            "missing_value_diagnosis": {
                "lookback_window_size": 5,
                "co_missing_threshold_ratio": 0.95,
            },
            "missing_value_imputation": {
                "locf": {"enabled": True},
                "log_return": {"enabled": False},
                "moving_average": {"enabled": False, "rolling_window": 3, "reversion_speed": 0.5},
                "kalman": {"transition_covariance": 0.05, "observation_covariance": 1.0},
            },
            "outlier_diagnosis": {
                "iqr": {"enabled": True, "multiplier": 1.5},
                "zscore": {"enabled": False, "threshold": 3.0},
                "isolation_forest": {"enabled": False, "contamination": 0.05, "random_state": 42},
            },
            "outlier_refinement": {
                "clipping": {"enabled": True, "multiplier": 1.5},
                "masking": {"enabled": False},
            },
        }
    )


def _make_toy_feature_store(
    *,
    dates: list[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]], dict[str, set[str]]]:
    """실제 build_data_mart_tables가 완주할 수 있는 10거래일 합성 Feature Store를 생성한다."""
    date_strs = dates or [
        "2026-05-04",
        "2026-05-05",
        "2026-05-06",
        "2026-05-07",
        "2026-05-08",
        "2026-05-11",
        "2026-05-12",
        "2026-05-13",
        "2026-05-14",
        "2026-05-15",
    ]
    ts = pd.to_datetime(date_strs)
    available = ts + pd.Timedelta(hours=16)
    n = len(ts)

    market_df = pd.DataFrame(
        {
            "trade_date": ts,
            "job_id": ["kis_kospi_daily"] * n,
            "canonical_key": ["KOSPI"] * n,
            "available_at": available,
            "close": [2500.0 + idx * 15.0 + (idx % 3) * 5.0 for idx in range(n)],
            "log_return_1d": [0.005 * ((idx % 3) - 1) for idx in range(n)],
        }
    )
    macro_df = pd.DataFrame(
        {
            "trade_date": ts,
            "job_id": ["kr_10y"] * n,
            "canonical_key": ["KR10Y"] * n,
            "available_at": available,
            "value": [3.50 + idx * 0.02 for idx in range(n)],
            "value_change_1d": [0.02] * n,
        }
    )
    cross_df = pd.DataFrame(
        {
            "trade_date": ts,
            "feature_id": ["month_sin"] * n,
            "category": ["calendar"] * n,
            "value": [0.5] * n,
            "available_at": available,
        }
    )
    catalog_entries = [
        {
            "job_id": "kis_kospi_daily",
            "canonical_key": "KOSPI",
            "domain": "market",
            "source_id": "kis_mkt",
            "frequency": "D",
            "tier": "core",
            "is_active": True,
        },
        {
            "job_id": "kr_10y",
            "canonical_key": "KR10Y",
            "domain": "macro",
            "source_id": "ecos_daily",
            "frequency": "D",
            "units": "%",
            "is_active": True,
        },
    ]
    source_raw_cols = {
        "kis_mkt": {"trade_date", "close"},
        "ecos_daily": {"trade_date", "value"},
    }
    frames = {"market": market_df, "macro": macro_df, "cross_domain": cross_df}
    return frames, catalog_entries, source_raw_cols


class _SpyFeatureStoreReader:
    """Feature Store 범위 판독 파라미터 기록 및 프레임/예외 주입용 인메모리 스텁."""

    def __init__(
        self,
        frames_by_table: dict[str, pd.DataFrame] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._frames = frames_by_table or {}
        self._error = error
        self.calls: list[dict[str, Any]] = []
        self.summary_calls: int = 0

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
                "source_layer": source_layer,
                "date_col": date_col,
                "filenames": filenames,
            }
        )
        if self._error is not None:
            raise self._error
        table_name = subpath.rsplit("/", maxsplit=1)[-1]
        frame = self._frames.get(table_name)
        return frame.copy() if frame is not None else pd.DataFrame()

    def log_batch_summary(self) -> None:
        self.summary_calls += 1


class _SpyLoaderService:
    """Data Mart 월별 Upsert DTO 수집 및 테이블별 성공/실패 주입용 인메모리 스텁."""

    def __init__(self, table_outcomes: dict[str, bool | Exception] | None = None) -> None:
        self._table_outcomes = table_outcomes or {}
        self.loaded_dtos: list[Any] = []
        self.summary_calls: int = 0

    def execute_load(self, dto: Any) -> bool:
        self.loaded_dtos.append(dto)
        table_name = dto.meta.get("job_id")
        if table_name in self._table_outcomes:
            outcome = self._table_outcomes[table_name]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return True

    def log_batch_summary(self) -> None:
        self.summary_calls += 1


class _InMemoryGoldManifestStore:
    """상류 조회 및 자체 GoldRunManifest 영속화 검증용 인메모리 스텁."""

    def __init__(
        self,
        upstream_manifest: GoldRunManifest | None = None,
        *,
        prefix: str = "gold",
        fail_on_save: bool = False,
    ) -> None:
        self._prefix = prefix
        self._upstream = upstream_manifest
        self._fail_on_save = fail_on_save
        self.load_calls: list[dict[str, Any]] = []
        self.saved: list[GoldRunManifest] = []

    @property
    def prefix(self) -> str:
        return self._prefix

    def load_gold_manifest(
        self,
        workflow_id: str,
        execution_date: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> GoldRunManifest | None:
        self.load_calls.append(
            {
                "workflow_id": workflow_id,
                "execution_date": execution_date,
                "start_date": start_date,
                "end_date": end_date,
            }
        )
        return self._upstream

    def save_gold_manifest(self, manifest: GoldRunManifest) -> str:
        if self._fail_on_save:
            raise LoaderError("manifest save boom")
        self.saved.append(manifest)
        return build_gold_manifest_key(
            self._prefix,
            manifest.workflow_id,
            manifest.execution_date,
            start_date=manifest.start_date,
            end_date=manifest.end_date,
        )


class _ListWarningHandler(logging.Handler):
    """GoldDataMartPipeline 경고 로그 포착용 경량 핸들러."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _make_upstream_manifest(
    status: str,
    *,
    loaded_tables: dict[str, int] | None = None,
    error: str | None = None,
) -> GoldRunManifest:
    return GoldRunManifest(
        workflow_id="gold_daily_feature_store",
        execution_date="20260515",
        status=status,
        created_at="2026-05-15T17:00:00+09:00",
        loaded_tables=loaded_tables if loaded_tables is not None else {},
        evaluated_days=1 if status == MANIFEST_GOLD_SUCCESS else 0,
        error=error,
    )


# ==============================================================================
# 1. 정상 TODAY / RANGE 실행 · 탐색 창 하한 · 병렬 Upsert · evaluated_days 기준
# ==============================================================================
def test_gold_data_mart_pipeline_today_and_range_reads_search_windows_and_upserts_all_tables() -> None:
    # 준비 (Arrange) — market 오버라이드(10일 < 버퍼 45일), macro 오버라이드(120일), 기본 max_search_days(60일)
    frames, catalog_entries, source_raw_cols = _make_toy_feature_store()
    upstream_ok = _make_upstream_manifest(
        MANIFEST_GOLD_SUCCESS,
        loaded_tables={"macro": 10, "market": 10, "cross_domain": 10},
    )
    wf_buffered = _make_workflow_config(
        domain_search_days={"market": 10, "macro": 120},
        max_search_days=60,
        target_retroactive_buffer_days=45,
        preprocess_enabled=True,
    )
    wf_default_market = _make_workflow_config(
        max_search_days=60,
        target_retroactive_buffer_days=45,
        preprocess_enabled=False,
    )

    reader_today = _SpyFeatureStoreReader(frames)
    loader_today = _SpyLoaderService()
    mstore_today = _InMemoryGoldManifestStore(upstream_ok)
    real_prep = PreprocessorService(_make_preprocessing_cfg())

    reader_range = _SpyFeatureStoreReader(frames)
    loader_range = _SpyLoaderService()
    mstore_range = _InMemoryGoldManifestStore(upstream_ok)

    class _SpyNoopPreprocessor:
        """preprocess_enabled=False일 때 호출되지 않아야 하는 감시 스텁."""

        def __init__(self) -> None:
            self.called = False
            self._job_metrics_registry = {"k": "v"}

        @property
        def lookback_window_size(self) -> int:
            return 5

        def execute_preprocessing_range(self, *args: Any, **kwargs: Any) -> Any:
            self.called = True
            raise AssertionError("preprocess_enabled=False에서 전처리가 호출되면 안 됩니다.")

        def log_preprocessing_summary(self) -> None:
            self.called = True

    disabled_prep_spy = _SpyNoopPreprocessor()

    # 실행 (Act) — 1) TODAY 모드(전처리 활성)  2) RANGE 모드(2일 백필, 전처리 비활성)
    res_today = asyncio.run(
        GoldDataMartPipeline(
            task_name="gold_data_mart_kospi_swing_20d",
            workflow_config=wf_buffered,
            reader_service=reader_today,  # type: ignore[arg-type]
            loader_service=loader_today,  # type: ignore[arg-type]
            catalog_entries=catalog_entries,
            source_raw_cols=source_raw_cols,
            preprocessor_service=real_prep,
            gold_manifest_store=mstore_today,  # type: ignore[arg-type]
        ).run_batch(execution_date="20260515")
    )
    res_range = asyncio.run(
        GoldDataMartPipeline(
            task_name="gold_data_mart_kospi_swing_20d",
            workflow_config=wf_default_market,
            reader_service=reader_range,  # type: ignore[arg-type]
            loader_service=loader_range,  # type: ignore[arg-type]
            catalog_entries=catalog_entries,
            source_raw_cols=source_raw_cols,
            preprocessor_service=disabled_prep_spy,  # type: ignore[arg-type]
            gold_manifest_store=mstore_range,  # type: ignore[arg-type]
        ).run_batch(start_date="20260514", end_date="20260515")
    )

    # 검증 (Assert) — 1) 테이블별 판독 탐색 창(market=max(10,45)=45d, macro=120d, cross_domain=60d)
    today_calls = {c["subpath"]: c for c in reader_today.calls}
    assert set(today_calls) == {
        "feature_store/market",
        "feature_store/macro",
        "feature_store/cross_domain",
    }
    assert today_calls["feature_store/market"]["start_date"] == datetime.date(2026, 5, 15) - datetime.timedelta(days=45)
    assert today_calls["feature_store/macro"]["start_date"] == datetime.date(2026, 5, 15) - datetime.timedelta(days=120)
    assert today_calls["feature_store/cross_domain"]["start_date"] == datetime.date(2026, 5, 15) - datetime.timedelta(days=60)
    for call in today_calls.values():
        assert call["end_date"] == datetime.date(2026, 5, 15)
        assert call["source_layer"] == "gold"
        assert call["filenames"] == (MONTHLY_PARQUET_FILENAME,)
    assert reader_today.summary_calls == 1
    assert loader_today.summary_calls == 1

    # RANGE 기본 market(60 > 45) → 60일 창 확인
    range_calls = {c["subpath"]: c for c in reader_range.calls}
    assert range_calls["feature_store/market"]["start_date"] == datetime.date(2026, 5, 14) - datetime.timedelta(days=60)
    assert disabled_prep_spy.called is False

    # 2) features/targets/masks 3대 테이블 병렬 월별 Upsert 및 소급 targets 날짜와 분리된 evaluated_days 검증
    assert res_today["status"] == STATUS_SUCCESS
    assert res_today["execution_date"] == "20260515"
    assert (res_today["evaluated_days"], res_today["total_tables"]) == (1, 3)
    assert set(res_today["loaded_tables"]) == {"features", "targets", "masks"}

    today_dtos = {dto.meta["job_id"]: dto for dto in loader_today.loaded_dtos}
    assert set(today_dtos) == {"features", "targets", "masks"}
    for name, dto in today_dtos.items():
        assert dto.meta["table_path"] == f"data_mart/kospi_swing_20d/{name}"
        assert dto.meta["write_mode"] == WRITE_MODE_UPSERT_MONTHLY
        assert dto.meta["upsert_keys"] == ("trade_date", "entity_id")
        assert dto.meta["sort_by"] == ("trade_date", "entity_id")
        assert {"year", "month"} <= set(dto.data.columns)
    # 소급 확정 targets의 trade_date(2026-05-13)가 features(2026-05-15)와 달라도 evaluated_days는 features 기준 1일
    assert set(today_dtos["features"].data["trade_date"]) == {pd.Timestamp("2026-05-15")}
    assert set(today_dtos["targets"].data["trade_date"]) == {pd.Timestamp("2026-05-13")}

    assert res_range["status"] == STATUS_SUCCESS
    assert (res_range["evaluated_days"], res_range["total_tables"]) == (2, 3)

    # 3) GoldRunManifest(SUCCESS) 영속화 계약 (TODAY vs RANGE 조회·키·상류 매니페스트 링크)
    expected_today_upstream_key = build_gold_manifest_key(
        "gold", "gold_daily_feature_store", "20260515"
    )
    expected_today_self_key = build_gold_manifest_key(
        "gold", "gold_data_mart_kospi_swing_20d", "20260515"
    )
    expected_range_upstream_key = build_gold_manifest_key(
        "gold",
        "gold_daily_feature_store",
        "20260515",
        start_date="20260514",
        end_date="20260515",
    )
    expected_range_self_key = build_gold_manifest_key(
        "gold",
        "gold_data_mart_kospi_swing_20d",
        "20260515",
        start_date="20260514",
        end_date="20260515",
    )
    assert mstore_today.load_calls == [
        {
            "workflow_id": "gold_daily_feature_store",
            "execution_date": "20260515",
            "start_date": None,
            "end_date": None,
        }
    ]
    assert len(mstore_today.saved) == 1
    mf_today = mstore_today.saved[0]
    assert mf_today.status == MANIFEST_GOLD_SUCCESS
    assert mf_today.evaluated_days == 1
    assert mf_today.start_date is None and mf_today.end_date is None
    assert mf_today.upstream_manifests == {"gold_daily_feature_store": expected_today_upstream_key}
    assert res_today["manifest_key"] == expected_today_self_key

    assert mstore_range.load_calls == [
        {
            "workflow_id": "gold_daily_feature_store",
            "execution_date": "20260515",
            "start_date": "20260514",
            "end_date": "20260515",
        }
    ]
    assert len(mstore_range.saved) == 1
    mf_range = mstore_range.saved[0]
    assert (mf_range.start_date, mf_range.end_date, mf_range.evaluated_days) == ("20260514", "20260515", 2)
    assert mf_range.upstream_manifests == {"gold_daily_feature_store": expected_range_upstream_key}
    assert res_range["manifest_key"] == expected_range_self_key


# ==============================================================================
# 2. 빈 targets 안전 스킵 · 룩백 부족 경고 · bare 서브경로 · 매니페스트 미주입
# ==============================================================================
def test_gold_data_mart_pipeline_skips_empty_targets_warns_low_lookback_and_handles_bare_subpath() -> None:
    # 준비 (Arrange) — 3거래일(horizon=5보다 짧아 targets 비어 있음, lookback=10 미달), bare 서브경로, 매니페스트 미주입
    short_frames, catalog_entries, source_raw_cols = _make_toy_feature_store(
        dates=["2026-05-13", "2026-05-14", "2026-05-15"]
    )
    wf = _make_workflow_config(
        forecast_horizon_days=5,
        lookback_trading_days=10,
        max_search_days=30,
        preprocess_enabled=True,
    ).model_copy(update={"source_subpath": "/", "target_subpath": "/"})

    class _RecordingPreprocessor:
        """메트릭이 기록된 경우 log_preprocessing_summary가 호출됨을 확인하는 경량 스텁."""

        def __init__(self, real_svc: PreprocessorService) -> None:
            self._real = real_svc
            self._job_metrics_registry: dict[str, Any] = {"MISSING_VALUE_DIAGNOSIS": {"ok": True}}
            self.summary_logged = 0

        @property
        def lookback_window_size(self) -> int:
            return self._real.lookback_window_size

        def execute_preprocessing_range(self, *args: Any, **kwargs: Any) -> Any:
            return self._real.execute_preprocessing_range(*args, **kwargs)

        def log_preprocessing_summary(self) -> None:
            self.summary_logged += 1

    prep_spy = _RecordingPreprocessor(PreprocessorService(_make_preprocessing_cfg()))
    reader = _SpyFeatureStoreReader(short_frames)
    loader = _SpyLoaderService()
    warn_handler = _ListWarningHandler()
    logger = LogManager.get_logger("GoldDataMartPipeline")
    logger.addHandler(warn_handler)

    # 실행 (Act)
    try:
        res = asyncio.run(
            GoldDataMartPipeline(
                task_name="gold_dm_short",
                workflow_config=wf,
                reader_service=reader,  # type: ignore[arg-type]
                loader_service=loader,  # type: ignore[arg-type]
                catalog_entries=catalog_entries,
                source_raw_cols=source_raw_cols,
                preprocessor_service=prep_spy,  # type: ignore[arg-type]
                gold_manifest_store=None,
            ).run_batch(execution_date="20260515")
        )
    finally:
        logger.removeHandler(warn_handler)

    # 검증 (Assert) — 빈 targets 안전 스킵(features·masks만 적재), bare 경로 정규화, 룩백 경고, 전처리 요약 호출
    assert res["status"] == STATUS_SUCCESS
    assert res["manifest_key"] is None
    assert (res["evaluated_days"], res["total_tables"]) == (1, 2)
    assert set(res["loaded_tables"]) == {"features", "masks"}
    assert "targets" not in res["loaded_tables"]
    assert {c["subpath"] for c in reader.calls} == {"market", "macro", "cross_domain"}
    assert {dto.meta["table_path"] for dto in loader.loaded_dtos} == {
        "kospi_swing_20d/features",
        "kospi_swing_20d/masks",
    }
    assert prep_spy.summary_logged == 1
    assert any("최소 룩백 거래일(10일)에 미달" in msg for msg in warn_handler.messages)


# ==============================================================================
# 3. 상류 게이트 1(매니페스트) · 게이트 2(테이블 완결성) · 공백/휴장 조기 종료
# ==============================================================================
def test_gold_data_mart_pipeline_enforces_upstream_gates_and_empty_market_short_circuits() -> None:
    # 준비 (Arrange) — 정상 Feature Store + 게이트 1(누락·FAILED·EMPTY·선택적 누락) 및 게이트 2(테이블 누락)·공백/휴장
    frames, catalog_entries, source_raw_cols = _make_toy_feature_store()
    wf = _make_workflow_config()

    def _run_case(
        *,
        reader_frames: dict[str, pd.DataFrame],
        manifest_store: _InMemoryGoldManifestStore | None,
        require_manifest: bool = True,
        execution_date: str = "20260515",
    ) -> tuple[dict[str, Any], _SpyFeatureStoreReader, _SpyLoaderService]:
        reader = _SpyFeatureStoreReader(reader_frames)
        loader = _SpyLoaderService()
        result = asyncio.run(
            GoldDataMartPipeline(
                task_name="gold_dm_gate",
                workflow_config=wf,
                reader_service=reader,  # type: ignore[arg-type]
                loader_service=loader,  # type: ignore[arg-type]
                catalog_entries=catalog_entries,
                source_raw_cols=source_raw_cols,
                gold_manifest_store=manifest_store,  # type: ignore[arg-type]
                require_upstream_manifest=require_manifest,
            ).run_batch(execution_date=execution_date)
        )
        return result, reader, loader

    # 실행 (Act) — Gate 1: 누락 / FAILED / EMPTY_MARKET / require_upstream_manifest=False
    mf_missing = _InMemoryGoldManifestStore(None)
    res_g1_miss, rd_g1_miss, ld_g1_miss = _run_case(reader_frames=frames, manifest_store=mf_missing)

    mf_failed = _InMemoryGoldManifestStore(
        _make_upstream_manifest(MANIFEST_GOLD_FAILED, error="upstream build failed")
    )
    res_g1_fail, rd_g1_fail, ld_g1_fail = _run_case(reader_frames=frames, manifest_store=mf_failed)

    mf_empty = _InMemoryGoldManifestStore(_make_upstream_manifest(MANIFEST_GOLD_EMPTY))
    res_g1_empty, rd_g1_empty, ld_g1_empty = _run_case(reader_frames=frames, manifest_store=mf_empty)

    mf_optional = _InMemoryGoldManifestStore(None)
    res_g1_opt, _, ld_g1_opt = _run_case(
        reader_frames=frames, manifest_store=mf_optional, require_manifest=False
    )

    # Gate 2: 상류 매니페스트가 macro·market·cross_domain을 예고했으나 macro S3 판독 결과가 빈 프레임
    mf_g2 = _InMemoryGoldManifestStore(
        _make_upstream_manifest(
            MANIFEST_GOLD_SUCCESS,
            loaded_tables={"macro": 10, "market": 10, "cross_domain": 10},
        )
    )
    partial_frames = {"market": frames["market"], "macro": pd.DataFrame(), "cross_domain": frames["cross_domain"]}
    res_g2_miss, _, ld_g2_miss = _run_case(reader_frames=partial_frames, manifest_store=mf_g2)

    # 공백 Feature Store 및 주말 휴장일(2026-05-16 토요일 → 평가 행 0건)
    mf_no_frames = _InMemoryGoldManifestStore(None)
    res_no_frames, _, ld_no_frames = _run_case(
        reader_frames={}, manifest_store=mf_no_frames, require_manifest=False
    )
    mf_holiday = _InMemoryGoldManifestStore(None)
    res_holiday, _, ld_holiday = _run_case(
        reader_frames=frames,
        manifest_store=mf_holiday,
        require_manifest=False,
        execution_date="20260516",
    )

    # 검증 (Assert)
    assert res_g1_miss["status"] == STATUS_FAIL_PROCESS
    assert rd_g1_miss.calls == [] and ld_g1_miss.loaded_dtos == []
    assert len(mf_missing.saved) == 1 and mf_missing.saved[0].status == MANIFEST_GOLD_FAILED

    assert res_g1_fail["status"] == STATUS_FAIL_PROCESS
    assert rd_g1_fail.calls == [] and ld_g1_fail.loaded_dtos == []
    assert len(mf_failed.saved) == 1 and mf_failed.saved[0].status == MANIFEST_GOLD_FAILED
    assert "gold_daily_feature_store" in mf_failed.saved[0].upstream_manifests

    assert res_g1_empty["status"] == STATUS_EMPTY and res_g1_empty["evaluated_days"] == 0
    assert rd_g1_empty.calls == [] and ld_g1_empty.loaded_dtos == []
    assert len(mf_empty.saved) == 1 and mf_empty.saved[0].status == MANIFEST_GOLD_EMPTY

    assert res_g1_opt["status"] == STATUS_SUCCESS and len(ld_g1_opt.loaded_dtos) == 3

    assert res_g2_miss["status"] == STATUS_FAIL_PROCESS
    assert ld_g2_miss.loaded_dtos == []
    assert res_g2_miss["error_info"]["missing_tables"] == ["macro"]
    assert len(mf_g2.saved) == 1 and mf_g2.saved[0].status == MANIFEST_GOLD_FAILED

    assert res_no_frames["status"] == STATUS_EMPTY and ld_no_frames.loaded_dtos == []
    assert len(mf_no_frames.saved) == 1 and mf_no_frames.saved[0].status == MANIFEST_GOLD_EMPTY

    assert res_holiday["status"] == STATUS_EMPTY and ld_holiday.loaded_dtos == []
    assert len(mf_holiday.saved) == 1 and mf_holiday.saved[0].status == MANIFEST_GOLD_EMPTY


# ==============================================================================
# 4. 단계별 실패 · 부분 적재 실패 · 잘못된 날짜 인자 · 매니페스트 저장 실패 보존
# ==============================================================================
def test_gold_data_mart_pipeline_propagates_stage_errors_partial_load_and_manifest_save_failure() -> None:
    # 준비 (Arrange) — 날짜 인자 오류, Reader/Builder/Preprocessor/Loader 실패, 매니페스트 저장 실패 시나리오
    frames, catalog_entries, source_raw_cols = _make_toy_feature_store()
    wf = _make_workflow_config()

    class _FailingPreprocessor:
        @property
        def lookback_window_size(self) -> int:
            return 5

        def execute_preprocessing_range(self, *args: Any, **kwargs: Any) -> Any:
            raise PreprocessorServiceError("preprocessor boom")

    # 실행 (Act) — 1) 잘못된 날짜 인자 (역전 구간, 반쪽 구간, 존재하지 않는 날짜)
    mstore_date_err = _InMemoryGoldManifestStore(None)
    date_pipe = GoldDataMartPipeline(
        task_name="gold_dm_err",
        workflow_config=wf,
        reader_service=_SpyFeatureStoreReader(frames),  # type: ignore[arg-type]
        loader_service=_SpyLoaderService(),  # type: ignore[arg-type]
        catalog_entries=catalog_entries,
        source_raw_cols=source_raw_cols,
        gold_manifest_store=mstore_date_err,  # type: ignore[arg-type]
    )
    res_rev_date = asyncio.run(date_pipe.run_batch(start_date="20260520", end_date="20260515"))
    res_half_date = asyncio.run(date_pipe.run_batch(start_date="20260515", end_date=None))
    res_bad_date = asyncio.run(date_pipe.run_batch(execution_date="20260230"))

    # 2) ReaderError 및 예상치 못한 RuntimeError(SYSTEM_ERROR)
    rd_err = _SpyFeatureStoreReader(error=ReaderError("s3 read failed"))
    mf_rd_err = _InMemoryGoldManifestStore(None)
    res_rd_err = asyncio.run(
        GoldDataMartPipeline(
            "gold_dm_rd", wf, rd_err, _SpyLoaderService(),  # type: ignore[arg-type]
            catalog_entries=catalog_entries, source_raw_cols=source_raw_cols,
            gold_manifest_store=mf_rd_err, require_upstream_manifest=False,  # type: ignore[arg-type]
        ).run_batch(execution_date="20260515")
    )
    mf_sys_err = _InMemoryGoldManifestStore(None)
    res_sys_err = asyncio.run(
        GoldDataMartPipeline(
            "gold_dm_sys", wf, _SpyFeatureStoreReader(error=RuntimeError("unexpected crash")), _SpyLoaderService(),  # type: ignore[arg-type]
            catalog_entries=catalog_entries, source_raw_cols=source_raw_cols,
            gold_manifest_store=mf_sys_err, require_upstream_manifest=False,  # type: ignore[arg-type]
        ).run_batch(execution_date="20260515")
    )

    # 3) BuilderError(빈 entity_id) · PreprocessorServiceError + 매니페스트 저장 자체 실패 시 원본 오류 보존
    bad_entity_wf = wf.model_copy(update={"entity_id": "   "})
    mf_builder_save_fail = _InMemoryGoldManifestStore(None, fail_on_save=True)
    ld_builder = _SpyLoaderService()
    res_builder_err = asyncio.run(
        GoldDataMartPipeline(
            "gold_dm_bld", bad_entity_wf, _SpyFeatureStoreReader(frames), ld_builder,  # type: ignore[arg-type]
            catalog_entries=catalog_entries, source_raw_cols=source_raw_cols,
            gold_manifest_store=mf_builder_save_fail, require_upstream_manifest=False,  # type: ignore[arg-type]
        ).run_batch(execution_date="20260515")
    )
    mf_prep_err = _InMemoryGoldManifestStore(None)
    ld_prep = _SpyLoaderService()
    res_prep_err = asyncio.run(
        GoldDataMartPipeline(
            "gold_dm_prep",
            _make_workflow_config(preprocess_enabled=True),
            _SpyFeatureStoreReader(frames),  # type: ignore[arg-type]
            ld_prep,  # type: ignore[arg-type]
            catalog_entries=catalog_entries,
            source_raw_cols=source_raw_cols,
            preprocessor_service=_FailingPreprocessor(),  # type: ignore[arg-type]
            gold_manifest_store=mf_prep_err,  # type: ignore[arg-type]
            require_upstream_manifest=False,
        ).run_batch(execution_date="20260515")
    )

    # 4) 적재 부분 실패 (False 반환 · LoaderError · RuntimeError · ConfigurationError)
    mf_partial_false = _InMemoryGoldManifestStore(None)
    res_load_false = asyncio.run(
        GoldDataMartPipeline(
            "gold_dm_ld_false",
            wf,
            _SpyFeatureStoreReader(frames),  # type: ignore[arg-type]
            _SpyLoaderService(table_outcomes={"masks": False}),  # type: ignore[arg-type]
            catalog_entries=catalog_entries,
            source_raw_cols=source_raw_cols,
            gold_manifest_store=mf_partial_false,  # type: ignore[arg-type]
            require_upstream_manifest=False,
        ).run_batch(execution_date="20260515")
    )
    res_load_err = asyncio.run(
        GoldDataMartPipeline(
            "gold_dm_ld_err",
            wf,
            _SpyFeatureStoreReader(frames),  # type: ignore[arg-type]
            _SpyLoaderService(  # type: ignore[arg-type]
                table_outcomes={"features": LoaderError("s3 put boom"), "masks": RuntimeError("disk full")}
            ),
            catalog_entries=catalog_entries,
            source_raw_cols=source_raw_cols,
        ).run_batch(execution_date="20260515")
    )
    res_load_cfg = asyncio.run(
        GoldDataMartPipeline(
            "gold_dm_ld_cfg",
            wf,
            _SpyFeatureStoreReader(frames),  # type: ignore[arg-type]
            _SpyLoaderService(  # type: ignore[arg-type]
                table_outcomes={
                    "features": ConfigurationError("bad target", error_code=ConfigErrorCode.SCHEMA_VALIDATION)
                }
            ),
            catalog_entries=catalog_entries,
            source_raw_cols=source_raw_cols,
        ).run_batch(execution_date="20260515")
    )

    # 검증 (Assert)
    for res_date in (res_rev_date, res_half_date, res_bad_date):
        assert res_date["status"] == STATUS_FAIL_PROCESS
        assert res_date["error_info"]["error_type"] == "ConfigurationError"
        assert res_date["manifest_key"] is None
    assert mstore_date_err.saved == []

    assert res_rd_err["status"] == STATUS_FAIL_PROCESS and rd_err.summary_calls == 1
    assert len(mf_rd_err.saved) == 1 and mf_rd_err.saved[0].status == MANIFEST_GOLD_FAILED

    assert res_sys_err["status"] == STATUS_SYSTEM_ERROR
    assert len(mf_sys_err.saved) == 1 and mf_sys_err.saved[0].status == MANIFEST_GOLD_FAILED

    # 매니페스트 저장 자체가 실패해도 원본 BuilderError 결과 보존
    assert res_builder_err["status"] == STATUS_FAIL_PROCESS
    assert res_builder_err["error_info"]["error_type"] == "BuilderError"
    assert res_builder_err["manifest_key"] is None
    assert ld_builder.loaded_dtos == []

    assert res_prep_err["status"] == STATUS_FAIL_PROCESS
    assert res_prep_err["error_info"]["error_type"] == "PreprocessorServiceError"
    assert ld_prep.loaded_dtos == []
    assert len(mf_prep_err.saved) == 1 and mf_prep_err.saved[0].status == MANIFEST_GOLD_FAILED

    assert res_load_false["status"] == STATUS_FAIL_PROCESS
    assert (res_load_false["success"], res_load_false["fail"], res_load_false["evaluated_days"]) == (2, 1, 1)
    assert set(res_load_false["loaded_tables"]) == {"features", "targets"}
    assert {d["table_name"]: d["status"] for d in res_load_false["details"]} == {
        "features": STATUS_SUCCESS,
        "targets": STATUS_SUCCESS,
        "masks": STATUS_FAIL_LOAD,
    }
    assert len(mf_partial_false.saved) == 1 and mf_partial_false.saved[0].status == MANIFEST_GOLD_FAILED
    assert mf_partial_false.saved[0].loaded_tables == {"features": 1, "targets": 1}

    assert res_load_err["status"] == STATUS_FAIL_PROCESS
    assert {d["table_name"]: d["status"] for d in res_load_err["details"]} == {
        "features": STATUS_FAIL_LOAD,
        "targets": STATUS_SUCCESS,
        "masks": STATUS_FAIL_UNKNOWN,
    }
    assert res_load_cfg["status"] == STATUS_FAIL_PROCESS
    assert res_load_cfg["error_info"]["error_type"] == "ConfigurationError"
    assert "details" not in res_load_cfg
