"""src.config.schemas 패키지(전역·파이프라인·도메인 지표·ConfigManager 교차 불변식) 단위 테스트."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.config.schemas import (
    BoundedLevelAllowlistConfig,
    BronzeWorkflowConfig,
    ConfigManager,
    DatasetStorageConfig,
    GapThresholdsConfig,
    GlobalConfig,
    GoldDataMartWorkflowConfig,
    GoldWorkflowConfig,
    IsolationForestParamsConfig,
    LoggingConfig,
    MacroBoundedLevelConfig,
    MarketBoundedLevelConfig,
    PathsConfig,
    PipelineConfig,
    PreprocessingConfig,
    S3BackendConfig,
    SchemaPolicyConfig,
    SilverWorkflowConfig,
    SourceCatalogConfig,
    SourceEndpointConfig,
    StorageConfig,
    WorkflowSelectorConfig,
    ZScoreParamsConfig,
)
from src.config.schemas.pipeline import DomainIndicatorConfig
from src.config.schemas.pipeline import data_mart as data_mart_facade
from src.config.schemas.pipeline import workflows as workflows_module
from src.exceptions import ConfigErrorCode, ConfigurationError


# ==============================================================================
# Minimal Synthetic Payload Builders
# ==============================================================================
def _make_global_payload(seed: int = 42) -> dict[str, Any]:
    return {
        "seed": seed,
        "storage": {
            "backends": {
                "s3": {"type": "s3", "region": "ap-northeast-2"},
            },
            "datasets": {
                "bronze": {
                    "backend": "s3",
                    "bucket_name": "dev-bronze",
                    "prefix": "bronze",
                    "format": "json",
                    "compression": "zstd",
                },
                "silver": {
                    "backend": "s3",
                    "bucket_name": "dev-silver",
                    "prefix": "silver",
                    "format": "parquet",
                    "compression": "snappy",
                    "partition_cols": ["year", "month", "day"],
                },
                "gold": {
                    "backend": "s3",
                    "bucket_name": "dev-gold",
                    "prefix": "gold",
                    "format": "parquet",
                    "compression": "snappy",
                },
            },
        },
    }


def _make_preprocessing_payload(
    *,
    diag_window: int = 20,
    ma_window: int = 20,
    random_state: int | None = None,
) -> dict[str, Any]:
    return {
        "gap_thresholds": {"short_ratio": 0.10, "medium_ratio": 0.25},
        "missing_value_diagnosis": {
            "lookback_window_size": diag_window,
            "co_missing_threshold_ratio": 0.95,
        },
        "missing_value_imputation": {
            "moving_average": {"rolling_window": ma_window, "reversion_speed": 0.5},
            "kalman": {"transition_covariance": 0.05, "observation_covariance": 1.0},
        },
        "outlier_diagnosis": {
            "iqr": {"multiplier": 1.5},
            "zscore": {"threshold": 3.0},
            "isolation_forest": {"contamination": 0.05, "random_state": random_state},
        },
        "outlier_refinement": {"clipping": {"multiplier": 1.5}},
    }


def _make_source_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "asset_class": "market",
        "provider": "KIS",
        "schema_id": "kis_schema",
        "description": "KIS test source",
        "path": "/api/test",
        "chunk_size": 100,
        "base_date": "20200101",
        "schedule_group": "asia",
        "catalog": {
            "file": "data/metadata/vendor_symbols.csv",
            "param_columns": {"ISCD": "vendor_symbol"},
        },
    }
    payload.update(overrides)
    return payload


def _make_schema_policy_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "provider": "KIS",
        "payload_type": "dict",
        "explode_targets": ["output2"],
        "columns": {
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "close_px": {"name": "close", "type": "float32"},
        },
    }
    payload.update(overrides)
    return payload


def _make_pipeline_payload(
    *,
    random_state: int | None = None,
    diag_window: int = 20,
    ma_window: int = 20,
    gold_lookback: int = 20,
) -> dict[str, Any]:
    return {
        "sources": {"kis_idx": _make_source_payload()},
        "schemas": {"kis_schema": _make_schema_policy_payload()},
        "preprocessing": _make_preprocessing_payload(
            diag_window=diag_window,
            ma_window=ma_window,
            random_state=random_state,
        ),
        "workflows": {
            "bronze_asia": {
                "description": "bronze",
                "layer": "bronze",
                "target_dataset": "bronze",
                "selector": {"schedule_group": "asia", "sources": ["kis_idx"]},
            },
            "silver_asia": {
                "description": "silver",
                "layer": "silver",
                "upstream": "bronze_asia",
                "source_dataset": "bronze",
                "target_dataset": "silver",
            },
            "gold_asia": {
                "description": "gold",
                "layer": "gold",
                "upstream": "silver_asia",
                "source_dataset": "silver",
                "target_dataset": "gold",
                "lookback_trading_days": gold_lookback,
                "max_search_days": max(40, gold_lookback),
            },
        },
    }


# ==============================================================================
# 1. BaseConfig & GlobalConfig 불변식
# ==============================================================================
def test_base_config_enforces_extra_forbid_whitespace_strip_immutability_and_finite_float() -> None:
    # 준비 (Arrange)
    padded_filename = "  app.log  "

    # 실행 (Act)
    cfg = LoggingConfig(level="INFO", filename=padded_filename)
    with pytest.raises(ValidationError) as exc_blank:
        LoggingConfig(level="INFO", filename="   ")
    with pytest.raises(ValidationError) as exc_extra:
        LoggingConfig.model_validate({"level": "INFO", "unknown_key": 1})
    with pytest.raises(ValidationError) as exc_frozen:
        cfg.level = "DEBUG"  # type: ignore[misc]
    with pytest.raises(ValidationError) as exc_inf:
        ZScoreParamsConfig(threshold=float("inf"))

    # 검증 (Assert)
    assert cfg.filename == "app.log"
    assert exc_blank.value.error_count() >= 1
    assert exc_extra.value.error_count() >= 1
    assert exc_frozen.value.error_count() >= 1
    assert exc_inf.value.error_count() >= 1


def test_paths_config_strips_valid_strings_and_rejects_blank_path() -> None:
    # 준비 (Arrange)
    padded_str = "  custom_data  "
    path_obj = Path("custom_artifacts")

    # 실행 (Act)
    cfg = PathsConfig(data_root=padded_str, artifact_root=path_obj)
    with pytest.raises(ValidationError) as exc_blank:
        PathsConfig(data_root="   ")  # type: ignore[arg-type]

    # 검증 (Assert)
    assert cfg.data_root == Path("custom_data")
    assert cfg.artifact_root == path_obj
    assert "빈 문자열" in str(exc_blank.value)


def test_storage_config_resolves_discriminated_backends_and_rejects_bad_partition_cols() -> None:
    # 준비 (Arrange)
    storage_payload = _make_global_payload()["storage"]

    # 실행 (Act)
    valid = StorageConfig.model_validate(storage_payload)
    with pytest.raises(ValidationError) as exc_blank_col:
        DatasetStorageConfig(
            backend="s3",
            bucket_name="b",
            prefix="p",
            format="parquet",
            partition_cols=["year", "  "],
        )
    with pytest.raises(ValidationError) as exc_dup_col:
        DatasetStorageConfig(
            backend="s3",
            bucket_name="b",
            prefix="p",
            format="parquet",
            partition_cols=["year", "year"],
        )

    # 검증 (Assert)
    assert isinstance(valid.backends["s3"], S3BackendConfig)
    assert "partition_cols" in str(exc_blank_col.value)
    assert "partition_cols" in str(exc_dup_col.value)


def test_storage_config_rejects_blank_keys_missing_backend_and_non_s3_backend_ref() -> None:
    # 준비 (Arrange)
    blank_backend_key = {"backends": {"   ": {"type": "s3", "region": "ap-northeast-2"}}}
    blank_dataset_key = {
        "backends": {"s3": {"type": "s3", "region": "ap-northeast-2"}},
        "datasets": {"   ": {"backend": "s3", "bucket_name": "b", "prefix": "p", "format": "json"}},
    }
    missing_ref = {
        "backends": {},
        "datasets": {"bronze": {"backend": "missing", "bucket_name": "b", "prefix": "p", "format": "json"}},
    }
    invalid_backend_type = {
        "backends": {"other": {"type": "gcs", "region": "ap-northeast-2"}},
        "datasets": {"bronze": {"backend": "other", "bucket_name": "b", "prefix": "p", "format": "json"}},
    }
    non_s3_constructed = StorageConfig.model_construct(
        backends={"other": SimpleNamespace(type="gcs")},  # type: ignore[dict-item]
        datasets={
            "bronze": DatasetStorageConfig.model_construct(
                backend="other", bucket_name="b", prefix="p", format="json"
            )
        },
    )

    # 실행 (Act)
    with pytest.raises(ValidationError) as exc_blank_backend:
        StorageConfig.model_validate(blank_backend_key)
    with pytest.raises(ValidationError) as exc_blank_dataset:
        StorageConfig.model_validate(blank_dataset_key)
    with pytest.raises(ValidationError) as exc_missing:
        StorageConfig.model_validate(missing_ref)
    with pytest.raises(ValidationError) as exc_invalid_type:
        StorageConfig.model_validate(invalid_backend_type)
    with pytest.raises(ValueError) as exc_non_s3:
        non_s3_constructed._validate_dataset_backend_refs()

    # 검증 (Assert)
    assert "storage.backends" in str(exc_blank_backend.value)
    assert "storage.datasets" in str(exc_blank_dataset.value)
    assert "미정의 스토리지 백엔드" in str(exc_missing.value)
    assert exc_invalid_type.value.errors()[0]["type"] == "union_tag_invalid"
    assert "'s3' 타입 백엔드만" in str(exc_non_s3.value)


# ==============================================================================
# 2. DomainIndicatorConfig 및 Gold 5대 도메인 · Crypto · Feature Store 불변식
# ==============================================================================
def test_domain_indicator_config_enforces_three_operations_operand_identity_and_denom_contract() -> None:
    # 준비 (Arrange) — 정상 3연산(spread · ratio_minus_one · intraday_range) 생성
    valid_spread = DomainIndicatorConfig(
        description="미국 장단기 금리차",
        category="yield_spread",
        operation="spread",
        left_job="fred_us_treasury_10y_daily",
        left_col="value",
        right_job="fred_us_treasury_2y_daily",
        right_col="value",
    )
    valid_ratio = DomainIndicatorConfig(
        description="금/은 비율 변동",
        category="commodity_ratio",
        operation="ratio_minus_one",
        left_job="kis_gold_daily",
        left_col="close",
        right_job="kis_silver_daily",
        right_col="close",
    )
    valid_range = DomainIndicatorConfig(
        description="KOSPI 일중 변동폭",
        category="range",
        operation="intraday_range",
        left_job="kis_kospi_daily",
        left_col="high",
        right_job="kis_kospi_daily",
        right_col="low",
        denom_col="open",
    )

    # 실행 (Act) — 제거된 scope, 미지원 연산, 항등 연산, intraday_range 제약, denom_col 금지 위반 차단
    with pytest.raises(ValidationError) as exc_removed_scope:
        DomainIndicatorConfig.model_validate(
            {
                "description": "legacy scope",
                "scope": "global",
                "category": "spread",
                "operation": "spread",
                "left_job": "a",
                "left_col": "value",
                "right_job": "b",
                "right_col": "value",
            }
        )
    with pytest.raises(ValidationError) as exc_bad_op:
        DomainIndicatorConfig.model_validate(
            {
                "description": "unsupported op",
                "category": "spread",
                "operation": "log_ratio",
                "left_job": "a",
                "left_col": "value",
                "right_job": "b",
                "right_col": "value",
            }
        )
    with pytest.raises(ValidationError, match="동일합니다"):
        DomainIndicatorConfig(
            description="identity",
            category="spread",
            operation="spread",
            left_job="a",
            left_col="value",
            right_job="a",
            right_col="value",
        )
    with pytest.raises(ValidationError, match="denom_col"):
        DomainIndicatorConfig(
            description="missing denom",
            category="range",
            operation="intraday_range",
            left_job="k",
            left_col="high",
            right_job="k",
            right_col="low",
        )
    with pytest.raises(ValidationError, match="left_job과 right_job이 동일"):
        DomainIndicatorConfig(
            description="cross job range",
            category="range",
            operation="intraday_range",
            left_job="k1",
            left_col="high",
            right_job="k2",
            right_col="low",
            denom_col="open",
        )
    with pytest.raises(ValidationError, match="denom_col을 지정할 수 없습니다"):
        DomainIndicatorConfig(
            description="extra denom on spread",
            category="spread",
            operation="spread",
            left_job="a",
            left_col="value",
            right_job="b",
            right_col="value",
            denom_col="close",
        )
    with pytest.raises(ValidationError, match="denom_col을 지정할 수 없습니다"):
        DomainIndicatorConfig(
            description="extra denom on ratio_minus_one",
            category="ratio",
            operation="ratio_minus_one",
            left_job="a",
            left_col="close",
            right_job="b",
            right_col="close",
            denom_col="open",
        )

    # 검증 (Assert)
    assert valid_spread.operation == "spread" and valid_spread.denom_col is None
    assert valid_ratio.operation == "ratio_minus_one" and valid_ratio.denom_col is None
    assert valid_range.operation == "intraday_range" and valid_range.denom_col == "open"
    assert exc_removed_scope.value.errors()[0]["type"] == "extra_forbidden"
    assert exc_bad_op.value.error_count() >= 1


def test_gold_feature_store_domains_multi_upstream_crypto_asset_and_indicator_invariants() -> None:
    # 준비 (Arrange) — 5대 도메인(crypto 자산군 포함) · 다중 상류 · Feature Store Gold 파이프라인 페이로드
    payload = _make_pipeline_payload()
    payload["schemas"]["upbit_schema"] = {
        "provider": "UPBIT",
        "payload_type": "list",
        "explode_targets": [],
        "columns": {"candle_date_time_utc": {"name": "trade_date", "type": "date"}},
    }
    payload["sources"]["upbit_daily"] = _make_source_payload(
        asset_class="crypto",
        provider="UPBIT",
        schema_id="upbit_schema",
        schedule_group="crypto",
        lookback_fetch_days=3,
    )
    payload["workflows"]["bronze_crypto"] = {
        "description": "bronze crypto",
        "layer": "bronze",
        "target_dataset": "bronze",
        "selector": {
            "schedule_group": "crypto",
            "asset_classes": ["crypto"],
            "sources": ["upbit_daily"],
        },
    }
    payload["workflows"]["silver_crypto"] = {
        "description": "silver crypto",
        "layer": "silver",
        "upstream": "bronze_crypto",
        "source_dataset": "bronze",
        "target_dataset": "silver",
    }
    payload["workflows"]["gold_asia"]["upstream"] = ["silver_asia", "silver_crypto"]
    payload["workflows"]["gold_asia"]["domains"] = [
        "macro",
        "market",
        "commodity",
        "crypto",
        "equity",
    ]
    payload["indicators"] = {
        "kr_us_spread": {
            "description": "cross spread",
            "category": "spread",
            "operation": "spread",
            "left_job": "kr_10y",
            "left_col": "value",
            "right_job": "us_10y",
            "right_col": "value",
        }
    }

    bad_blank_ind = {**payload, "indicators": {"   ": payload["indicators"]["kr_us_spread"]}}
    bad_missing_up = {
        **payload,
        "workflows": {
            **payload["workflows"],
            "gold_asia": {
                **payload["workflows"]["gold_asia"],
                "upstream": ["silver_asia", "silver_nonexistent"],
            },
        },
    }
    gold_base: dict[str, Any] = {
        "description": "gold feature store",
        "layer": "gold",
        "upstream": ["silver_asia"],
        "source_dataset": "silver",
        "target_dataset": "gold",
    }

    # 실행 (Act) — 정상 5대 도메인 검증 + Gold 스키마 위반(persist_masks 제거, domains/upstream/subpath) 차단
    cfg = PipelineConfig.model_validate(payload)
    default_gold = GoldWorkflowConfig.model_validate(gold_base)

    with pytest.raises(ValidationError) as exc_persist_masks:
        GoldWorkflowConfig.model_validate({**gold_base, "persist_masks": True})
    with pytest.raises(ValidationError):
        GoldWorkflowConfig.model_validate({**gold_base, "upstream": []})
    with pytest.raises(ValidationError):
        GoldWorkflowConfig.model_validate({**gold_base, "upstream": "   "})
    with pytest.raises(ValidationError):
        GoldWorkflowConfig.model_validate({**gold_base, "upstream": ["silver_asia", "silver_asia"]})
    with pytest.raises(ValidationError):
        GoldWorkflowConfig.model_validate({**gold_base, "domains": []})
    with pytest.raises(ValidationError, match="gold.domains"):
        GoldWorkflowConfig.model_validate({**gold_base, "domains": ["macro", "macro"]})
    with pytest.raises(ValidationError):
        GoldWorkflowConfig.model_validate({**gold_base, "domains": ["derivatives"]})
    with pytest.raises(ValidationError):
        GoldWorkflowConfig.model_validate({**gold_base, "target_subpath": "   "})
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(bad_blank_ind)
    with pytest.raises(ValidationError, match="silver_nonexistent"):
        PipelineConfig.model_validate(bad_missing_up)

    # 검증 (Assert)
    gold_wf = cfg.workflows["gold_asia"]
    assert isinstance(gold_wf, GoldWorkflowConfig)
    assert gold_wf.resolved_upstreams() == ("silver_asia", "silver_crypto")
    assert gold_wf.domains == ["macro", "market", "commodity", "crypto", "equity"]
    assert default_gold.target_subpath == "feature_store"
    assert default_gold.domains == ["macro", "market", "commodity", "crypto"]
    assert (default_gold.lookback_trading_days, default_gold.max_search_days) == (70, 150)
    assert default_gold.domain_search_days == {}
    assert default_gold.resolve_search_days("macro") == 150
    assert cfg.workflows["bronze_asia"].min_success_rate == pytest.approx(1.0)
    assert cfg.sources["upbit_daily"].asset_class == "crypto"
    assert cfg.sources["upbit_daily"].lookback_fetch_days == 3
    assert exc_persist_masks.value.errors()[0]["type"] == "extra_forbidden"


# ==============================================================================
# 3. Pipeline 서브 스키마(Sources · Schemas · Preprocessing · Workflows) 불변식
# ==============================================================================
def test_source_catalog_rejects_blank_mappings_bad_filters_and_partial_reference_tuples() -> None:
    # 준비 (Arrange) — 유효 문자열·목록 filter 및 완전 마스터·거래소 참조 + 위반 입력
    valid_catalog = SourceCatalogConfig(
        file="vendor.csv",
        filter={"status": "ACTIVE", "exchange": ["NAS", "NYS"]},
        master_file="indices.csv",
        master_key_column="symbol",
        canonical_key_column="symbol",
        exchanges_file="exchanges.csv",
        exchange_column="exchange",
        param_columns={"k": "v"},
    )
    bad_filters = ({"": "ACTIVE"}, {"status": "  "}, {"exchange": []}, {"exchange": ["KFE", " "]})

    # 실행 (Act)
    with pytest.raises(ValidationError) as exc_param_key:
        SourceCatalogConfig(file="meta.csv", param_columns={"": "col"})
    with pytest.raises(ValidationError) as exc_param_val:
        SourceCatalogConfig(file="meta.csv", param_columns={"ISCD": "   "})
    with pytest.raises(ValidationError) as exc_master:
        SourceCatalogConfig(
            file="vendor.csv",
            master_file="indices.csv",
            master_key_column="symbol",
            param_columns={"k": "v"},
        )
    with pytest.raises(ValidationError) as exc_exchange:
        SourceCatalogConfig(
            file="equities.csv",
            exchanges_file="exchanges.csv",
            param_columns={"k": "v"},
        )
    filter_errors: list[ValidationError] = []
    for bad_filter in bad_filters:
        with pytest.raises(ValidationError) as exc_filter:
            SourceCatalogConfig(file="meta.csv", filter=bad_filter, param_columns={"k": "v"})
        filter_errors.append(exc_filter.value)

    # 검증 (Assert)
    assert valid_catalog.filter == {"status": "ACTIVE", "exchange": ["NAS", "NYS"]}
    assert "param_columns" in str(exc_param_key.value)
    assert "param_columns" in str(exc_param_val.value)
    assert "함께 지정" in str(exc_master.value)
    assert "반드시 함께 지정" in str(exc_exchange.value)
    assert len(filter_errors) == len(bad_filters)
    assert all("catalog.filter" in str(err) for err in filter_errors)


def test_source_endpoint_validates_calendar_base_date_schedule_group_and_instrument_type() -> None:
    # 준비 (Arrange) — 윤년/비윤년, CSV schedule_group, instrument_type(None/index/fx/etf/오류), crypto 자산군
    leap_payload = _make_source_payload(base_date="20240229", instrument_type="index")
    fx_payload = _make_source_payload(instrument_type="fx")
    etf_payload = _make_source_payload(instrument_type="etf")
    non_leap_payload = _make_source_payload(base_date="20230229")
    csv_schedule_payload = _make_source_payload(
        schedule_group=None,
        catalog={
            "file": "data/metadata/vendor_symbols.csv",
            "schedule_group_column": "schedule_group",
            "param_columns": {"ISCD": "vendor_symbol"},
        },
    )
    missing_schedule_payload = _make_source_payload(schedule_group=None)
    invalid_instrument_payload = _make_source_payload(instrument_type="bond")
    invalid_asset_payload = _make_source_payload(asset_class="real_estate")

    # 실행 (Act)
    leap_ep = SourceEndpointConfig.model_validate(leap_payload)
    fx_ep = SourceEndpointConfig.model_validate(fx_payload)
    etf_ep = SourceEndpointConfig.model_validate(etf_payload)
    csv_schedule_ep = SourceEndpointConfig.model_validate(csv_schedule_payload)
    with pytest.raises(ValidationError) as exc_date:
        SourceEndpointConfig.model_validate(non_leap_payload)
    with pytest.raises(ValidationError) as exc_schedule:
        SourceEndpointConfig.model_validate(missing_schedule_payload)
    with pytest.raises(ValidationError) as exc_instrument:
        SourceEndpointConfig.model_validate(invalid_instrument_payload)
    with pytest.raises(ValidationError) as exc_asset:
        SourceEndpointConfig.model_validate(invalid_asset_payload)

    # 검증 (Assert)
    assert leap_ep.base_date == "20240229"
    assert leap_ep.instrument_type == "index"
    assert fx_ep.instrument_type == "fx"
    assert etf_ep.instrument_type == "etf"
    assert csv_schedule_ep.instrument_type is None
    assert csv_schedule_ep.schedule_group is None
    assert csv_schedule_ep.catalog.schedule_group_column == "schedule_group"
    assert "유효하지 않은 base_date" in str(exc_date.value)
    assert "schedule_group" in str(exc_schedule.value)
    assert exc_instrument.value.error_count() >= 1
    assert exc_asset.value.error_count() >= 1


def test_source_endpoint_enforces_vendor_frequency_param_consistency() -> None:
    # 준비 (Arrange) — 공급자별 정상 매칭 케이스 및 주기 불일치·미지원 코드 시나리오
    valid_cases = (
        _make_source_payload(provider="ECOS", frequency="M", params={"cycle": "M"}),
        _make_source_payload(provider="FRED", frequency="Q", params={"frequency": "q"}),
        _make_source_payload(provider="KIS", frequency="A", params={"FID_PERIOD_DIV_CODE": "Y"}),
    )
    mismatch_cases = (
        _make_source_payload(provider="ECOS", frequency="D", params={"cycle": "M"}),
        _make_source_payload(provider="FRED", frequency="D", params={"frequency": "q"}),
        _make_source_payload(provider="KIS", frequency="D", params={"FID_PERIOD_DIV_CODE": "W"}),
    )
    unsupported_code = _make_source_payload(provider="KIS", frequency="D", params={"FID_PERIOD_DIV_CODE": "Z"})

    # 실행 (Act)
    validated = [SourceEndpointConfig.model_validate(payload) for payload in valid_cases]
    mismatch_errors: list[ValidationError] = []
    for payload in mismatch_cases:
        with pytest.raises(ValidationError) as exc_mismatch:
            SourceEndpointConfig.model_validate(payload)
        mismatch_errors.append(exc_mismatch.value)
    with pytest.raises(ValidationError) as exc_unsupported:
        SourceEndpointConfig.model_validate(unsupported_code)

    # 검증 (Assert)
    assert [ep.frequency for ep in validated] == ["M", "Q", "A"]
    assert len(mismatch_errors) == len(mismatch_cases)
    assert all("일치하지 않습니다" in str(err) for err in mismatch_errors)
    assert "지원되지 않는 주기 코드" in str(exc_unsupported.value)


def test_schema_policy_enforces_trade_date_uniqueness_and_list_contract() -> None:
    # 준비 (Arrange)
    valid_list_payload = _make_schema_policy_payload(
        payload_type="list",
        explode_targets=[],
        columns={"ts": {"name": "trade_date", "type": "datetime"}},
    )
    dup_target_payload = _make_schema_policy_payload(
        columns={
            "dt": {"name": "trade_date", "type": "date"},
            "a": {"name": "close", "type": "float32"},
            "b": {"name": "close", "type": "float32"},
        }
    )

    # 실행 (Act)
    valid_list = SchemaPolicyConfig.model_validate(valid_list_payload)
    with pytest.raises(ValidationError) as exc_dup_target:
        SchemaPolicyConfig.model_validate(dup_target_payload)
    with pytest.raises(ValidationError) as exc_no_trade_date:
        SchemaPolicyConfig.model_validate(
            _make_schema_policy_payload(columns={"c": {"name": "close", "type": "float32"}})
        )
    with pytest.raises(ValidationError) as exc_bad_date_type:
        SchemaPolicyConfig.model_validate(
            _make_schema_policy_payload(columns={"dt": {"name": "trade_date", "type": "string"}})
        )
    with pytest.raises(ValidationError) as exc_list_explode:
        SchemaPolicyConfig.model_validate(
            _make_schema_policy_payload(payload_type="list", explode_targets=["obs"])
        )

    # 검증 (Assert)
    assert valid_list.payload_type == "list"
    assert "중복 타겟 컬럼명" in str(exc_dup_target.value)
    assert "'trade_date'" in str(exc_no_trade_date.value)
    assert "'date' 또는 'datetime'" in str(exc_bad_date_type.value)
    assert "explode_targets" in str(exc_list_explode.value)


def test_schema_policy_rejects_duplicate_or_empty_dot_path_segments_and_blank_column_keys() -> None:
    # 준비 (Arrange) — 동등 분할 대표값 1건으로 빈 점-경로 세그먼트 검증
    dup_explode = _make_schema_policy_payload(explode_targets=["output1", "output1"])
    bad_dot_path = _make_schema_policy_payload(explode_targets=["StatisticSearch..row"])
    blank_col_key = _make_schema_policy_payload(
        columns={
            "   ": {"name": "trade_date", "type": "date"},
        }
    )

    # 실행 (Act)
    with pytest.raises(ValidationError) as exc_explode:
        SchemaPolicyConfig.model_validate(dup_explode)
    with pytest.raises(ValidationError) as exc_dot:
        SchemaPolicyConfig.model_validate(bad_dot_path)
    with pytest.raises(ValidationError) as exc_col_key:
        SchemaPolicyConfig.model_validate(blank_col_key)

    # 검증 (Assert)
    assert "explode_targets" in str(exc_explode.value)
    assert "점-경로 세그먼트" in str(exc_dot.value)
    assert "columns" in str(exc_col_key.value)


def test_preprocessing_gap_thresholds_and_with_default_seed() -> None:
    # 준비 (Arrange)
    unseeded = PreprocessingConfig.model_validate(_make_preprocessing_payload(random_state=None))
    zero_seeded = PreprocessingConfig.model_validate(_make_preprocessing_payload(random_state=0))

    # 실행 (Act)
    inherited = unseeded.with_default_seed(77)
    preserved_zero = zero_seeded.with_default_seed(77)
    with pytest.raises(ValidationError) as exc_gap:
        GapThresholdsConfig(short_ratio=0.25, medium_ratio=0.25)

    # 검증 (Assert) — None만 상속(원본 불변), 명시적 0은 덮어쓰지 않고 동일 인스턴스 반환
    assert "short_ratio" in str(exc_gap.value)
    assert unseeded.outlier_diagnosis.isolation_forest.random_state is None
    assert inherited is not unseeded
    assert inherited.outlier_diagnosis.isolation_forest.random_state == 77
    assert preserved_zero is zero_seeded
    assert preserved_zero.outlier_diagnosis.isolation_forest.random_state == 0


def test_workflow_selector_and_gold_lookback_bounds() -> None:
    # 준비 (Arrange)
    equal_gold_kwargs: dict[str, Any] = {
        "description": "gold",
        "layer": "gold",
        "upstream": "silver_asia",
        "source_dataset": "silver",
        "target_dataset": "gold",
        "lookback_trading_days": 20,
        "max_search_days": 20,
    }

    # 실행 (Act)
    equal_gold = GoldWorkflowConfig(**equal_gold_kwargs)
    with pytest.raises(ValidationError) as exc_gold:
        GoldWorkflowConfig(**{**equal_gold_kwargs, "max_search_days": 19})
    with pytest.raises(ValidationError) as exc_dup_asset:
        WorkflowSelectorConfig(schedule_group="asia", asset_classes=["market", "market"])
    with pytest.raises(ValidationError) as exc_blank_source:
        WorkflowSelectorConfig(schedule_group="asia", sources=["  "])

    # 검증 (Assert)
    assert equal_gold.max_search_days == 20
    assert "max_search_days" in str(exc_gold.value)
    assert "selector.asset_classes" in str(exc_dup_asset.value)
    assert "selector.sources" in str(exc_blank_source.value)


# ==============================================================================
# 4. PipelineConfig & ConfigManager 교차 참조 및 전역 시드 상속 불변식
# ==============================================================================
def test_pipeline_validates_source_schema_references_and_blank_top_level_keys() -> None:
    # 준비 (Arrange) — sources 미지정 셀렉터(schedule_group 전체 선택) 포함 정상 페이로드 + 위반 3종
    valid_payload = _make_pipeline_payload()
    valid_payload["workflows"]["bronze_asia_all"] = {
        "description": "bronze all asia sources",
        "layer": "bronze",
        "target_dataset": "bronze",
        "selector": {"schedule_group": "asia"},
    }
    missing_schema = _make_pipeline_payload()
    missing_schema["sources"]["kis_idx"]["schema_id"] = "nonexistent_schema"
    provider_mismatch = _make_pipeline_payload()
    provider_mismatch["schemas"]["kis_schema"]["provider"] = "FRED"
    blank_source_key = _make_pipeline_payload()
    blank_source_key["sources"]["   "] = _make_source_payload()

    # 실행 (Act)
    valid = PipelineConfig.model_validate(valid_payload)
    with pytest.raises(ValidationError) as exc_missing_schema:
        PipelineConfig.model_validate(missing_schema)
    with pytest.raises(ValidationError) as exc_provider:
        PipelineConfig.model_validate(provider_mismatch)
    with pytest.raises(ValidationError) as exc_blank_key:
        PipelineConfig.model_validate(blank_source_key)

    # 검증 (Assert)
    assert isinstance(valid.workflows["bronze_asia"], BronzeWorkflowConfig)
    assert isinstance(valid.workflows["bronze_asia_all"], BronzeWorkflowConfig)
    assert valid.workflows["bronze_asia_all"].selector.sources is None
    assert isinstance(valid.workflows["silver_asia"], SilverWorkflowConfig)
    assert isinstance(valid.workflows["gold_asia"], GoldWorkflowConfig)
    assert "미정의 스키마" in str(exc_missing_schema.value)
    assert "공급자" in str(exc_provider.value)
    assert "pipeline.sources" in str(exc_blank_key.value)


def test_pipeline_validates_workflow_dag_layer_order_and_dataset_continuity() -> None:
    # 준비 (Arrange)
    bad_selector = _make_pipeline_payload()
    bad_selector["workflows"]["bronze_asia"]["selector"]["sources"] = ["missing_source"]

    self_loop = _make_pipeline_payload()
    self_loop["workflows"]["silver_asia"]["target_dataset"] = "bronze"

    missing_upstream = _make_pipeline_payload()
    missing_upstream["workflows"]["silver_asia"]["upstream"] = "ghost_bronze"

    wrong_layer = _make_pipeline_payload()
    wrong_layer["workflows"]["gold_asia"]["upstream"] = "bronze_asia"
    wrong_layer["workflows"]["gold_asia"]["source_dataset"] = "bronze"

    bad_dataset_chain = _make_pipeline_payload()
    bad_dataset_chain["workflows"]["gold_asia"]["source_dataset"] = "bronze"

    # 실행 (Act)
    with pytest.raises(ValidationError) as exc_selector:
        PipelineConfig.model_validate(bad_selector)
    with pytest.raises(ValidationError) as exc_loop:
        PipelineConfig.model_validate(self_loop)
    with pytest.raises(ValidationError) as exc_upstream:
        PipelineConfig.model_validate(missing_upstream)
    with pytest.raises(ValidationError) as exc_layer:
        PipelineConfig.model_validate(wrong_layer)
    with pytest.raises(ValidationError) as exc_chain:
        PipelineConfig.model_validate(bad_dataset_chain)

    # 검증 (Assert)
    assert "미정의 소스" in str(exc_selector.value)
    assert "동일할 수 없습니다" in str(exc_loop.value)
    assert "존재하지 않습니다" in str(exc_upstream.value)
    assert "'silver' 계층이어야" in str(exc_layer.value)
    assert "target_dataset" in str(exc_chain.value)


def test_pipeline_decouples_gold_feature_store_from_preprocessing_and_computes_required_min_lookback() -> None:
    # 준비 (Arrange) — Gold Feature Store는 preprocessing 윈도우와 분리되어 독립 lookback 허용
    diag_binding = _make_pipeline_payload(diag_window=30, ma_window=10, gold_lookback=15)
    ma_binding = _make_pipeline_payload(diag_window=10, ma_window=30, gold_lookback=15)

    # 실행 (Act)
    cfg_diag = PipelineConfig.model_validate(diag_binding)
    cfg_ma = PipelineConfig.model_validate(ma_binding)

    # 검증 (Assert) — PipelineConfig는 통과하되 PreprocessingConfig.required_min_lookback()은 두 윈도우 최댓값 유지
    assert cfg_diag.preprocessing.required_min_lookback() == 30
    assert cfg_ma.preprocessing.required_min_lookback() == 30
    gold_wf = cfg_diag.workflows["gold_asia"]
    assert isinstance(gold_wf, GoldWorkflowConfig)
    assert gold_wf.lookback_trading_days == 15


def test_config_manager_inherits_global_seed_across_validate_and_init_entrypoints() -> None:
    # 준비 (Arrange)
    global_zero_seed = GlobalConfig.model_validate(_make_global_payload(seed=0))
    pipeline_unseeded = PipelineConfig.model_validate(_make_pipeline_payload(random_state=None))
    pipeline_explicit_zero = PipelineConfig.model_validate(_make_pipeline_payload(random_state=0))

    # 실행 (Act)
    via_validate = ConfigManager.model_validate(
        {
            "env": "dev",
            "global": _make_global_payload(seed=123),
            "pipeline": _make_pipeline_payload(random_state=None),
        }
    )
    via_init_zero_seed = ConfigManager(env="dev", global_config=global_zero_seed, pipeline=pipeline_unseeded)
    via_init_explicit = ConfigManager(
        env="dev",
        global_config=GlobalConfig.model_validate(_make_global_payload(seed=99)),
        pipeline=pipeline_explicit_zero,
    )

    # 검증 (Assert)
    assert via_validate.pipeline is not None
    assert via_validate.pipeline.preprocessing.outlier_diagnosis.isolation_forest.random_state == 123
    assert via_init_zero_seed.pipeline is not None
    assert via_init_zero_seed.pipeline.preprocessing.outlier_diagnosis.isolation_forest.random_state == 0
    assert via_init_explicit.pipeline is not None
    assert via_init_explicit.pipeline.preprocessing.outlier_diagnosis.isolation_forest.random_state == 0


def test_config_manager_rejects_unregistered_source_and_target_datasets() -> None:
    # 준비 (Arrange) — gold 삭제(target_dataset 위반) 및 silver 삭제(source_dataset·target_dataset 위반)
    missing_gold = _make_global_payload()
    del missing_gold["storage"]["datasets"]["gold"]

    missing_silver = _make_global_payload()
    del missing_silver["storage"]["datasets"]["silver"]

    # 실행 (Act)
    with pytest.raises(ValidationError) as exc_target:
        ConfigManager.model_validate(
            {"env": "dev", "global": missing_gold, "pipeline": _make_pipeline_payload()}
        )
    with pytest.raises(ValidationError) as exc_source:
        ConfigManager.model_validate(
            {"env": "dev", "global": missing_silver, "pipeline": _make_pipeline_payload()}
        )

    # 검증 (Assert)
    assert "gold_asia.target_dataset" in str(exc_target.value)
    assert "gold_asia.source_dataset" in str(exc_source.value)


# ==============================================================================
# 5. StorageConfig.resolve_s3_dataset · Preprocessing 토글 · SourceEndpoint 경계
# ==============================================================================
def test_storage_config_resolve_s3_dataset_returns_pair_and_fails_fast_on_unknown_or_non_s3() -> None:
    # 준비 (Arrange) — 정상 S3 StorageConfig 및 비-S3 백엔드가 주입된 손상 StorageConfig
    storage_cfg = StorageConfig.model_validate(_make_global_payload()["storage"])
    bad_dataset = DatasetStorageConfig.model_construct(
        backend="other",
        bucket_name="b",
        prefix="p",
        format="parquet",
        compression="snappy",
        partition_cols=[],
    )
    corrupted_storage = StorageConfig.model_construct(
        backends={**storage_cfg.backends, "other": SimpleNamespace(type="gcs")},  # type: ignore[dict-item]
        datasets={"bad_ds": bad_dataset},
    )

    # 실행 (Act)
    dataset_cfg, backend_cfg = storage_cfg.resolve_s3_dataset("bronze")
    with pytest.raises(ConfigurationError) as exc_missing:
        storage_cfg.resolve_s3_dataset("unknown_layer")
    with pytest.raises(ConfigurationError) as exc_non_s3:
        corrupted_storage.resolve_s3_dataset("bad_ds")

    # 검증 (Assert)
    assert dataset_cfg.bucket_name == "dev-bronze"
    assert isinstance(backend_cfg, S3BackendConfig)
    assert exc_missing.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_missing.value.details["key_name"] == "global.storage.datasets.unknown_layer"
    assert exc_non_s3.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION


def test_preprocessing_toggles_and_n_jobs_zero_guard() -> None:
    # 준비 (Arrange) — 전략 토글 전량 비활성화 및 moving_average 비활성 룩백 완화 케이스
    disabled_ma_payload = _make_pipeline_payload(diag_window=10, ma_window=30, gold_lookback=15)
    disabled_ma_payload["preprocessing"]["missing_value_imputation"]["moving_average"]["enabled"] = False

    no_imputers = _make_preprocessing_payload()
    for strategy in ("log_return", "moving_average", "locf"):
        no_imputers["missing_value_imputation"].setdefault(strategy, {})["enabled"] = False

    no_diagnosis = _make_preprocessing_payload()
    for strategy in ("zscore", "iqr", "isolation_forest"):
        no_diagnosis["outlier_diagnosis"].setdefault(strategy, {})["enabled"] = False

    no_refinement = _make_preprocessing_payload()
    for strategy in ("clipping", "masking"):
        no_refinement["outlier_refinement"].setdefault(strategy, {})["enabled"] = False

    # 실행 (Act)
    valid_n_jobs = (
        IsolationForestParamsConfig(contamination=0.05, n_jobs=-1),
        IsolationForestParamsConfig(contamination=0.05, n_jobs=1),
    )
    relaxed_pipeline = PipelineConfig.model_validate(disabled_ma_payload)
    with pytest.raises(ValidationError) as exc_zero_jobs:
        IsolationForestParamsConfig(contamination=0.05, n_jobs=0)
    with pytest.raises(ValidationError) as exc_no_imp:
        PreprocessingConfig.model_validate(no_imputers)
    with pytest.raises(ValidationError) as exc_no_diag:
        PreprocessingConfig.model_validate(no_diagnosis)
    with pytest.raises(ValidationError) as exc_no_ref:
        PreprocessingConfig.model_validate(no_refinement)

    # 검증 (Assert)
    assert [cfg.n_jobs for cfg in valid_n_jobs] == [-1, 1]
    assert relaxed_pipeline.preprocessing.required_min_lookback() == 10
    assert exc_zero_jobs.value.error_count() >= 1
    assert "최소 1개 이상" in str(exc_no_imp.value)
    assert "최소 1개 이상" in str(exc_no_diag.value)
    assert "최소 1개 이상" in str(exc_no_ref.value)


def test_source_endpoint_upbit_and_non_string_cycle_guard() -> None:
    # 준비 (Arrange) — UPBIT 공급자 및 비문자열 ECOS cycle 파라미터
    upbit_source = _make_source_payload(provider="UPBIT", schedule_group="crypto")
    bad_cycle_source = _make_source_payload(provider="ECOS")
    bad_cycle_source["params"] = {"cycle": 123}

    # 실행 (Act)
    valid_upbit = SourceEndpointConfig.model_validate(upbit_source)
    with pytest.raises(ValidationError) as exc_bad_cycle:
        SourceEndpointConfig.model_validate(bad_cycle_source)

    # 검증 (Assert)
    assert valid_upbit.provider == "UPBIT"
    assert valid_upbit.schedule_group == "crypto"
    assert exc_bad_cycle.value.error_count() >= 1


def test_source_release_lag_days_and_gold_domain_search_days_contract() -> None:
    # 준비 (Arrange) — SourceEndpointConfig.release_lag_days · Gold domain_search_days 경계(1 vs 0)
    default_source = _make_source_payload()
    lagged_source = _make_source_payload(frequency="M", release_lag_days=15)
    negative_lag_source = _make_source_payload(release_lag_days=-1)
    gold_base: dict[str, Any] = {
        "description": "gold feature store",
        "layer": "gold",
        "upstream": ["silver_asia"],
        "source_dataset": "silver",
        "target_dataset": "gold",
    }

    # 실행 (Act)
    ep_default = SourceEndpointConfig.model_validate(default_source)
    ep_lagged = SourceEndpointConfig.model_validate(lagged_source)
    gold_override = GoldWorkflowConfig.model_validate(
        {**gold_base, "domain_search_days": {"macro": 540, "market": 1}}
    )
    with pytest.raises(ValidationError) as exc_neg_lag:
        SourceEndpointConfig.model_validate(negative_lag_source)
    with pytest.raises(ValidationError) as exc_bad_domain:
        GoldWorkflowConfig.model_validate({**gold_base, "domain_search_days": {"derivatives": 200}})
    with pytest.raises(ValidationError, match="1 이상") as exc_zero_days:
        GoldWorkflowConfig.model_validate({**gold_base, "domain_search_days": {"macro": 0}})

    # 검증 (Assert)
    assert ep_default.release_lag_days == 0
    assert ep_lagged.release_lag_days == 15
    assert gold_override.resolve_search_days("macro") == 540
    assert gold_override.resolve_search_days("market") == 1
    assert gold_override.resolve_search_days("crypto") == 150
    assert exc_neg_lag.value.error_count() >= 1
    assert exc_bad_domain.value.error_count() >= 1
    assert exc_zero_days.value.error_count() >= 1


def test_source_catalog_frequency_lag_columns_and_endpoint_chunk_overlap_contract() -> None:
    # 준비 (Arrange) — 마스터 FK 동반 정상 지정, 단독/공백 컬럼명 위반, chunk_overlap_days 경계(기본 0/양수 14/음수 -1)
    master_binding: dict[str, Any] = {
        "file": "vendor.csv",
        "master_file": "macro.csv",
        "master_key_column": "series_id",
        "canonical_key_column": "series_id",
        "param_columns": {"series_id": "vendor_symbol"},
    }

    # 실행 (Act)
    valid_catalog = SourceCatalogConfig(
        **master_binding,
        release_lag_days_column="  release_lag_days  ",
        master_frequency_column="  frequency  ",
    )
    with pytest.raises(ValidationError) as exc_orphan_freq:
        SourceCatalogConfig(
            file="vendor.csv",
            master_frequency_column="frequency",
            param_columns={"k": "v"},
        )
    with pytest.raises(ValidationError) as exc_blank_lag:
        SourceCatalogConfig(
            file="vendor.csv",
            release_lag_days_column="   ",
            param_columns={"k": "v"},
        )
    with pytest.raises(ValidationError) as exc_blank_freq:
        SourceCatalogConfig(**master_binding, master_frequency_column="   ")

    ep_default = SourceEndpointConfig.model_validate(_make_source_payload())
    ep_overlap = SourceEndpointConfig.model_validate(_make_source_payload(chunk_overlap_days=14))
    with pytest.raises(ValidationError) as exc_neg_overlap:
        SourceEndpointConfig.model_validate(_make_source_payload(chunk_overlap_days=-1))

    # 검증 (Assert)
    assert valid_catalog.release_lag_days_column == "release_lag_days"
    assert valid_catalog.master_frequency_column == "frequency"
    assert "master_file" in str(exc_orphan_freq.value)
    assert exc_blank_lag.value.errors()[0]["loc"] == ("release_lag_days_column",)
    assert exc_blank_lag.value.errors()[0]["type"] == "string_too_short"
    assert exc_blank_freq.value.errors()[0]["loc"] == ("master_frequency_column",)
    assert exc_blank_freq.value.errors()[0]["type"] == "string_too_short"
    assert ep_default.chunk_overlap_days == 0
    assert ep_overlap.chunk_overlap_days == 14
    assert exc_neg_overlap.value.errors()[0]["loc"] == ("chunk_overlap_days",)
    assert exc_neg_overlap.value.errors()[0]["type"] == "greater_than_equal"


# ==============================================================================
# 6. GoldDataMartWorkflowConfig · 서브경로 격리 · 유계 화이트리스트 · 파사드 · DAG 검증
# ==============================================================================
def test_gold_data_mart_workflow_schema_subpath_isolation_allowlist_and_facade_reexport() -> None:
    # 준비 (Arrange) — GoldDataMartWorkflowConfig 기본/커스텀 페이로드 및 서브경로·task_id·화이트리스트 경계 입력
    dm_base: dict[str, Any] = {
        "description": "KOSPI 20d swing data mart",
        "layer": "gold_data_mart",
        "upstream": "gold_asia",
        "source_dataset": "gold",
        "target_dataset": "gold",
        "task_id": "kospi_swing_20d",
    }
    gold_base: dict[str, Any] = {
        "description": "gold feature store",
        "layer": "gold",
        "upstream": "silver_asia",
        "source_dataset": "silver",
        "target_dataset": "gold",
    }

    # 실행 (Act) — 1) 기본값·오버라이드·resolve_search_days 및 data_mart 파사드 동일 객체 확인
    dm_default = GoldDataMartWorkflowConfig.model_validate(dm_base)
    dm_custom = GoldDataMartWorkflowConfig.model_validate(
        {
            **dm_base,
            "source_subpath": "/feature_store/",
            "target_subpath": "/data_mart/v2/",
            "domain_search_days": {"macro": 540, "market": 60},
            "regime_window_days": 2,
            "preprocess_enabled": False,
            "bounded_level_allowlist": {
                "market": {"canonical_keys": ["VIX", "USDKRW"]},
                "macro": {
                    "allowed_units": ["%"],
                    "allowed_job_prefixes": ["ecos_bok_", "fred_us_treasury_"],
                },
            },
        }
    )

    # 2) 유계 화이트리스트 공백·중복 차단 (MarketBoundedLevelConfig · MacroBoundedLevelConfig)
    with pytest.raises(ValidationError, match="canonical_keys"):
        MarketBoundedLevelConfig(canonical_keys=["VIX", "VIX"])
    with pytest.raises(ValidationError, match="canonical_keys"):
        MarketBoundedLevelConfig(canonical_keys=["   "])
    with pytest.raises(ValidationError, match="allowed_units"):
        MacroBoundedLevelConfig(allowed_units=["%", "%"])
    with pytest.raises(ValidationError, match="allowed_job_prefixes"):
        MacroBoundedLevelConfig(allowed_job_prefixes=["  "])

    # 3) task_id 경로 세그먼트 보안 차단 (구분자/이탈 토큰 대표값 및 단독 '.')
    for bad_task_id in ("a/b", "..", ".", "a\\b", "a\x00b"):
        with pytest.raises(ValidationError, match="task_id"):
            GoldDataMartWorkflowConfig.model_validate({**dm_base, "task_id": bad_task_id})

    # 4) 서브경로 정규화·경로 이탈 차단(Gold 및 Data Mart 공용 _normalize_and_validate_subpath)
    for bad_subpath in ("bad\\path", "bad\x00path", "///", "fs//sub", "fs/./sub", "fs/../secret"):
        with pytest.raises(ValidationError):
            GoldWorkflowConfig.model_validate({**gold_base, "target_subpath": bad_subpath})
    with pytest.raises(ValidationError, match="source_subpath"):
        GoldDataMartWorkflowConfig.model_validate({**dm_base, "source_subpath": "fs/../secret"})
    with pytest.raises(ValidationError, match="target_subpath"):
        GoldDataMartWorkflowConfig.model_validate({**dm_base, "target_subpath": "dm/../secret"})

    # 5) 동일 서브경로 및 양방향 상호 프리픽스 중첩 차단 · 공통 접두사 형제 경로 양방향 허용
    dm_sibling_fwd = GoldDataMartWorkflowConfig.model_validate(
        {**dm_base, "source_subpath": "feature_store", "target_subpath": "feature_store_mart"}
    )
    dm_sibling_rev = GoldDataMartWorkflowConfig.model_validate(
        {**dm_base, "source_subpath": "data_mart_src", "target_subpath": "data_mart"}
    )
    with pytest.raises(ValidationError, match="중첩될 수 없습니다"):
        GoldDataMartWorkflowConfig.model_validate(
            {**dm_base, "source_subpath": "/feature_store/", "target_subpath": "feature_store"}
        )
    with pytest.raises(ValidationError, match="중첩될 수 없습니다"):
        GoldDataMartWorkflowConfig.model_validate(
            {**dm_base, "source_subpath": "feature_store", "target_subpath": "feature_store/sub"}
        )
    with pytest.raises(ValidationError, match="중첩될 수 없습니다"):
        GoldDataMartWorkflowConfig.model_validate(
            {**dm_base, "source_subpath": "feature_store/sub", "target_subpath": "feature_store"}
        )

    # 6) regime_window_days 하한(ge=2) · lookback/search_days 정책 위반 차단
    with pytest.raises(ValidationError) as exc_regime:
        GoldDataMartWorkflowConfig.model_validate({**dm_base, "regime_window_days": 1})
    with pytest.raises(ValidationError, match="max_search_days"):
        GoldDataMartWorkflowConfig.model_validate(
            {**dm_base, "lookback_trading_days": 90, "max_search_days": 89}
        )
    with pytest.raises(ValidationError, match="1 이상"):
        GoldDataMartWorkflowConfig.model_validate({**dm_base, "domain_search_days": {"macro": 0}})

    # 검증 (Assert)
    assert dm_default.source_subpath == "feature_store"
    assert dm_default.target_subpath == "data_mart"
    assert dm_default.preprocess_enabled is True
    assert dm_default.regime_window_days == 60
    assert dm_default.resolve_search_days("macro") == 180
    assert dm_custom.resolve_search_days("macro") == 540
    assert dm_custom.resolve_search_days("market") == 60
    assert dm_custom.resolve_search_days("crypto") == 180
    assert dm_custom.preprocess_enabled is False
    assert dm_custom.bounded_level_allowlist.market.canonical_keys == ["VIX", "USDKRW"]
    assert dm_custom.bounded_level_allowlist.macro.allowed_units == ["%"]
    assert (dm_sibling_fwd.source_subpath, dm_sibling_fwd.target_subpath) == (
        "feature_store",
        "feature_store_mart",
    )
    assert (dm_sibling_rev.source_subpath, dm_sibling_rev.target_subpath) == (
        "data_mart_src",
        "data_mart",
    )
    assert exc_regime.value.errors()[0]["loc"] == ("regime_window_days",)
    assert exc_regime.value.errors()[0]["type"] == "greater_than_equal"

    # data_mart.py 단방향 파사드 동일 객체(SSOT) 재노출 확인
    assert data_mart_facade.GoldDataMartWorkflowConfig is workflows_module.GoldDataMartWorkflowConfig
    assert data_mart_facade.BoundedLevelAllowlistConfig is BoundedLevelAllowlistConfig
    assert data_mart_facade.MarketBoundedLevelConfig is MarketBoundedLevelConfig
    assert data_mart_facade.MacroBoundedLevelConfig is MacroBoundedLevelConfig


def test_pipeline_validates_gold_data_mart_dag_layer_and_subpath_continuity() -> None:
    # 준비 (Arrange) — 동일 gold 버킷 내 서브경로 분리 정상 DAG + 서브경로 불일치·비-Gold 상류 위반 케이스
    valid_payload = _make_pipeline_payload()
    valid_payload["workflows"]["gold_dm_kospi"] = {
        "description": "KOSPI 20d data mart",
        "layer": "gold_data_mart",
        "upstream": "gold_asia",
        "source_dataset": "gold",
        "target_dataset": "gold",
        "task_id": "kospi_swing_20d",
        "source_subpath": "/feature_store/",
        "target_subpath": "data_mart",
    }
    subpath_mismatch = _make_pipeline_payload()
    subpath_mismatch["workflows"]["gold_dm_kospi"] = {
        **valid_payload["workflows"]["gold_dm_kospi"],
        "source_subpath": "other_feature_store",
    }
    non_gold_upstream = _make_pipeline_payload()
    non_gold_upstream["workflows"]["gold_dm_kospi"] = {
        **valid_payload["workflows"]["gold_dm_kospi"],
        "upstream": "silver_asia",
        "source_dataset": "silver",
    }

    # 실행 (Act)
    valid_cfg = PipelineConfig.model_validate(valid_payload)
    with pytest.raises(ValidationError) as exc_subpath:
        PipelineConfig.model_validate(subpath_mismatch)
    with pytest.raises(ValidationError) as exc_layer:
        PipelineConfig.model_validate(non_gold_upstream)

    # 검증 (Assert)
    dm_wf = valid_cfg.workflows["gold_dm_kospi"]
    assert isinstance(dm_wf, GoldDataMartWorkflowConfig)
    assert (dm_wf.source_dataset, dm_wf.target_dataset) == ("gold", "gold")
    assert "source_subpath('other_feature_store')" in str(exc_subpath.value)
    assert "target_subpath('feature_store')" in str(exc_subpath.value)
    assert "'gold' 계층이어야" in str(exc_layer.value)
