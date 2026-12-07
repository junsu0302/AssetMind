"""실제 configs/*.yaml · src.config(로더·스키마) · src.exceptions의 파이프라인 도메인 통합 로딩 및 예외 전파 테스트."""

import pytest
from pydantic import ValidationError

from src.config import find_project_root, load_config
from src.config.schemas import (
    BronzeWorkflowConfig,
    GoldWorkflowConfig,
    PostgresBackendConfig,
    S3BackendConfig,
    SilverWorkflowConfig,
)
from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError


# ==============================================================================
# 1. 실제 configs/*.yaml 정상 로딩 및 교차 결합 흐름 (Global + Pipeline)
# ==============================================================================
def test_load_dev_and_prod_configs_with_storage_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 메달리온 3계층 대상 지정
    target_layers = ("bronze", "silver", "gold")

    # 실행 (Act) — APP_ENV 기반 실제 configs/*.yaml(pipeline 도메인) 로드
    monkeypatch.setenv("APP_ENV", "dev")
    dev_cfg = load_config(domains=["pipeline"])
    monkeypatch.setenv("APP_ENV", "prod")
    prod_cfg = load_config(domains=["pipeline"])

    # 검증 (Assert) — 구형 루트 *.yml 0건, dev/prod 물리 격리, 로깅 정책 및 global.seed 상속
    project_root = find_project_root()
    assert project_root is not None
    assert list((project_root / "configs").glob("*.yml")) == []
    assert dev_cfg.env == "dev"
    assert prod_cfg.env == "prod"
    assert dev_cfg.pipeline is not None and prod_cfg.pipeline is not None

    dev_s3 = dev_cfg.global_config.storage.backends["s3"]
    dev_pg = dev_cfg.global_config.storage.backends["postgres"]
    prod_pg = prod_cfg.global_config.storage.backends["postgres"]
    assert isinstance(dev_s3, S3BackendConfig)
    assert isinstance(dev_pg, PostgresBackendConfig)
    assert isinstance(prod_pg, PostgresBackendConfig)
    assert dev_cfg.global_config.logging.level == "DEBUG"
    assert prod_cfg.global_config.logging.level == "INFO"
    assert prod_cfg.global_config.logging.enable_file_handler is False
    assert prod_cfg.global_config.logging.console_format == "json"
    assert dev_pg.default_schema != prod_pg.default_schema
    assert prod_pg.pool.max_size >= dev_pg.pool.max_size
    assert (
        dev_cfg.pipeline.preprocessing.outlier_diagnosis.isolation_forest.random_state
        == dev_cfg.global_config.seed
    )

    bronze_ds = dev_cfg.global_config.storage.datasets["bronze"]
    assert bronze_ds.prefix == "bronze/api_raw"
    assert bronze_ds.partition_cols == ["provider", "source", "year", "month", "day"]
    for layer in target_layers:
        dev_bucket = dev_cfg.global_config.storage.datasets[layer].bucket_name
        prod_bucket = prod_cfg.global_config.storage.datasets[layer].bucket_name
        assert "-dev-" in dev_bucket
        assert "-dev-" not in prod_bucket
        assert dev_bucket != prod_bucket


def test_load_configs_propagates_runtime_overrides_and_supports_selective_domains() -> None:
    # 준비 (Arrange) — 시드 전파 런타임 오버라이드 구성
    override_seed = 2026
    runtime_overrides = {
        "global.seed": override_seed,
        "pipeline.workflows.gold_daily_market.persist_masks": False,
    }

    # 실행 (Act)
    overridden_cfg = load_config(env="dev", domains=["pipeline"], overrides=runtime_overrides)
    global_only = load_config(env="dev", domains=[])

    # 검증 (Assert)
    assert overridden_cfg.pipeline is not None
    assert (
        overridden_cfg.pipeline.preprocessing.outlier_diagnosis.isolation_forest.random_state
        == override_seed
    )
    gold_wf = overridden_cfg.pipeline.workflows["gold_daily_market"]
    assert isinstance(gold_wf, GoldWorkflowConfig)
    assert gold_wf.persist_masks is False
    assert global_only.pipeline is None


def test_load_configs_satisfies_pipeline_domain_contracts() -> None:
    # 준비 (Arrange) — 5대 자산군, 3개 시장 그룹, 단일 통합 Gold 및 선언적 도메인 지표 기대 계약
    expected_asset_classes = {"market", "macro", "equity", "commodity", "derivatives"}
    expected_markets = ("asia", "global", "crypto")

    # 실행 (Act)
    cfg = load_config(env="dev", domains=["pipeline"])

    # 검증 (Assert) — 자산군, 3시장 Bronze→Silver 체인, 통합 Gold 마트, 단일 전처리 정책, 도메인 지표
    assert cfg.pipeline is not None
    assert {src.asset_class for src in cfg.pipeline.sources.values()} == expected_asset_classes

    for group in expected_markets:
        bronze = cfg.pipeline.workflows[f"bronze_daily_{group}"]
        silver = cfg.pipeline.workflows[f"silver_daily_{group}"]
        assert isinstance(bronze, BronzeWorkflowConfig)
        assert isinstance(silver, SilverWorkflowConfig)
        assert bronze.selector.schedule_group == group
        assert silver.upstream == f"bronze_daily_{group}"

    gold = cfg.pipeline.workflows["gold_daily_market"]
    assert isinstance(gold, GoldWorkflowConfig)
    assert gold.resolved_upstreams() == (
        "silver_daily_asia",
        "silver_daily_global",
        "silver_daily_crypto",
    )
    assert gold.target_subpath == "market_mart"
    assert gold.persist_masks is True
    assert len(cfg.pipeline.indicators) == 9
    assert {ind.scope for ind in cfg.pipeline.indicators.values()} == {"asia", "global", "cross"}

    prep = cfg.pipeline.preprocessing
    assert prep.missing_value_imputation.locf.enabled is True
    assert prep.missing_value_imputation.log_return.enabled is False
    assert prep.missing_value_imputation.moving_average.enabled is False
    assert prep.outlier_diagnosis.iqr.enabled is True
    assert prep.outlier_diagnosis.zscore.enabled is False
    assert prep.outlier_diagnosis.isolation_forest.enabled is False
    assert prep.outlier_refinement.clipping.enabled is True
    assert prep.outlier_refinement.masking.enabled is False


# ==============================================================================
# 2. 실제 configs/*.yaml 기반 실패 및 예외·로그 전파 흐름
# ==============================================================================
def test_runtime_override_violating_real_cross_domain_invariants_propagates_configuration_error() -> None:
    # 준비 (Arrange) — 실제 preprocessing.yaml(lookback=20) 및 global.yaml(datasets)과 충돌하는 오버라이드
    short_lookback_override = {"pipeline.workflows.gold_daily_market.lookback_trading_days": 5}
    unregistered_dataset_override = {
        "pipeline.workflows.gold_daily_market.target_dataset": "unregistered_layer"
    }

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_lookback:
        load_config(env="dev", domains=["pipeline"], overrides=short_lookback_override)
    with pytest.raises(ConfigurationError) as exc_dataset:
        load_config(env="dev", domains=["pipeline"], overrides=unregistered_dataset_override)

    # 검증 (Assert) — 원시 ValidationError가 ConfigurationError·to_dict() 계약으로 일관 전파
    for err in (exc_lookback.value, exc_dataset.value):
        payload = err.to_dict()
        assert isinstance(err, AriaError)
        assert err.error_code == ConfigErrorCode.SCHEMA_VALIDATION
        assert err.should_retry is False
        assert isinstance(err.__cause__, ValidationError)
        assert payload["error_code"] == "SCHEMA_VALIDATION"


def test_invalid_runtime_env_and_inactive_domain_override_propagate_structured_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    monkeypatch.setenv("APP_ENV", "staging")

    # 실행 (Act) — 1) 실제 configs/env/에 없는 환경 로드  2) 미로드 도메인 오버라이드 시도
    with pytest.raises(ConfigurationError) as exc_missing_env:
        load_config(domains=["pipeline"])
    with pytest.raises(ConfigurationError) as exc_inactive_domain:
        load_config(env="dev", domains=[], overrides={"pipeline.workflows.gold_daily_market.persist_masks": False})

    # 검증 (Assert)
    assert exc_missing_env.value.error_code == ConfigErrorCode.FILE_NOT_FOUND
    assert exc_missing_env.value.should_retry is False
    assert isinstance(exc_missing_env.value.__cause__, FileNotFoundError)

    assert exc_inactive_domain.value.error_code == ConfigErrorCode.DISALLOWED_OVERRIDE_NAMESPACE
    assert exc_inactive_domain.value.should_retry is False
