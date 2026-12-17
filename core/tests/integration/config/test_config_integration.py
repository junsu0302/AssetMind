"""실제 configs/*.yaml · src.config(로더·스키마) · src.exceptions의 파이프라인 도메인 통합 로딩 및 예외 전파 테스트."""

import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.builder import SILVER_DOMAINS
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

    # 검증 (Assert) — 구형 루트 *.yml 0건, dev/prod 물리 격리, 파티션 규약, 로깅 정책 및 global.seed 상속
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
    silver_ds = dev_cfg.global_config.storage.datasets["silver"]
    gold_ds = dev_cfg.global_config.storage.datasets["gold"]
    assert bronze_ds.prefix == "bronze/api_raw"
    assert bronze_ds.partition_cols == ["provider", "source", "year", "month", "day"]
    assert silver_ds.partition_cols == ["year", "month"]
    assert gold_ds.partition_cols == ["year", "month"]
    for layer in target_layers:
        dev_bucket = dev_cfg.global_config.storage.datasets[layer].bucket_name
        prod_bucket = prod_cfg.global_config.storage.datasets[layer].bucket_name
        assert "-dev-" in dev_bucket
        assert "-dev-" not in prod_bucket
        assert dev_bucket != prod_bucket


def test_load_configs_propagates_runtime_overrides_and_supports_selective_domains() -> None:
    # 준비 (Arrange) — 시드 전파 및 5대 Silver 도메인 확장 런타임 오버라이드 구성
    override_seed = 2026
    five_domains = list(SILVER_DOMAINS)
    runtime_overrides = {
        "global.seed": override_seed,
        "pipeline.workflows.gold_daily_feature_store.domains": five_domains,
        "pipeline.workflows.gold_daily_feature_store.lookback_trading_days": 80,
    }

    # 실행 (Act) — 런타임 오버라이드 로드, global 단독 로드, 원본 재로드
    overridden_cfg = load_config(env="dev", domains=["pipeline"], overrides=runtime_overrides)
    global_only = load_config(env="dev", domains=[])
    clean_cfg = load_config(env="dev", domains=["pipeline"])

    # 검증 (Assert) — 오버라이드 반영, 선택 도메인 격리, 원본 무오염 확인
    assert overridden_cfg.pipeline is not None
    assert (
        overridden_cfg.pipeline.preprocessing.outlier_diagnosis.isolation_forest.random_state
        == override_seed
    )
    gold_wf = overridden_cfg.pipeline.workflows["gold_daily_feature_store"]
    assert isinstance(gold_wf, GoldWorkflowConfig)
    assert gold_wf.domains == ["macro", "market", "commodity", "crypto", "equity"]
    assert gold_wf.lookback_trading_days == 80
    assert global_only.pipeline is None

    assert clean_cfg.pipeline is not None
    clean_gold = clean_cfg.pipeline.workflows["gold_daily_feature_store"]
    assert isinstance(clean_gold, GoldWorkflowConfig)
    assert clean_gold.lookback_trading_days == 70


def test_load_configs_satisfies_pipeline_domain_contracts() -> None:
    # 준비 (Arrange) — 전체 자산군·5대 Silver 도메인·3시장 그룹·Gold Feature Store·지표 18종 계약 정의
    expected_all_asset_classes = {"macro", "market", "commodity", "crypto", "equity", "derivatives"}
    expected_enabled_domains = {"macro", "market", "commodity", "crypto"}
    expected_markets = ("asia", "global", "crypto")
    expected_indicator_ids = {
        "us_yield_spread_10y_2y",
        "us_yield_spread_30y_10y",
        "kr_yield_spread_10y_3y",
        "kr_credit_spread_bbb_aa",
        "kr_credit_spread_aa_ktb3y",
        "kr_us_10y_spread",
        "kr_us_2y_spread",
        "kr_us_base_rate_spread",
        "kr_cp_cd_spread",
        "us_yield_spread_10y_3m",
        "kr_trade_balance_monthly",
        "copper_gold_ratio",
        "ewy_kospi_ratio",
        "us_m1_m2_ratio",
        "kr_m1_m2_ratio",
        "us_growth_defensive_xlk_xlu_ratio",
        "us_credit_risk_hyg_tlt_ratio",
        "kr_mfg_shipment_inventory_ratio",
    }

    # 실행 (Act) — 실제 configs/*.yaml 로드
    cfg = load_config(env="dev", domains=["pipeline"])

    # 검증 (Assert) — 자산군·instrument_type, 3시장 체인, gold_daily_feature_store, 지표 18종(scope 제거), 전처리 정책
    assert cfg.pipeline is not None
    assert {src.asset_class for src in cfg.pipeline.sources.values()} == expected_all_asset_classes
    assert {
        src.asset_class for src in cfg.pipeline.sources.values() if src.enabled
    } == expected_enabled_domains
    assert set(SILVER_DOMAINS) == {"macro", "market", "commodity", "crypto", "equity"}

    assert cfg.pipeline.sources["kis_domestic_index"].instrument_type == "index"
    assert cfg.pipeline.sources["kis_domestic_index"].chunk_size == 60
    assert cfg.pipeline.sources["kis_overseas_index"].instrument_type == "index"
    assert cfg.pipeline.sources["kis_overseas_index"].chunk_size == 80
    assert cfg.pipeline.sources["kis_fx"].instrument_type == "fx"
    assert cfg.pipeline.sources["kis_fx"].chunk_size == 80
    assert cfg.pipeline.sources["kis_commodity"].enabled is False
    assert cfg.pipeline.sources["fred_daily"].instrument_type is None
    assert cfg.pipeline.sources["upbit_daily"].instrument_type is None

    assert cfg.pipeline.sources["fred_daily"].release_lag_days == 1
    assert cfg.pipeline.sources["ecos_daily"].release_lag_days == 0
    assert cfg.pipeline.sources["ecos_monthly"].release_lag_days == 45
    assert cfg.pipeline.sources["ecos_quarterly"].release_lag_days == 60

    for group in expected_markets:
        bronze = cfg.pipeline.workflows[f"bronze_daily_{group}"]
        silver = cfg.pipeline.workflows[f"silver_daily_{group}"]
        assert isinstance(bronze, BronzeWorkflowConfig)
        assert isinstance(silver, SilverWorkflowConfig)
        assert bronze.selector.schedule_group == group
        assert bronze.min_success_rate == 1.0
        assert silver.upstream == f"bronze_daily_{group}"

    assert "gold_daily_market" not in cfg.pipeline.workflows
    gold = cfg.pipeline.workflows["gold_daily_feature_store"]
    assert isinstance(gold, GoldWorkflowConfig)
    assert gold.resolved_upstreams() == (
        "silver_daily_asia",
        "silver_daily_global",
        "silver_daily_crypto",
    )
    assert gold.target_subpath == "feature_store"
    assert gold.lookback_trading_days == 70
    assert gold.max_search_days == 150
    assert gold.domain_search_days == {"macro": 540}
    assert gold.resolve_search_days("macro") == 540
    assert gold.resolve_search_days("market") == 150
    assert gold.domains == ["macro", "market", "commodity", "crypto"]
    assert not hasattr(gold, "persist_masks")

    assert set(cfg.pipeline.indicators) == expected_indicator_ids
    assert all(not hasattr(ind, "scope") for ind in cfg.pipeline.indicators.values())
    assert {ind.operation for ind in cfg.pipeline.indicators.values()} == {
        "spread",
        "ratio_minus_one",
    }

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
# 2. 실제 configs/*.yaml 및 tmp_path 합성 YAML 오버라이드 Fail-Fast 예외 전파 흐름
# ==============================================================================
def test_runtime_override_violating_real_cross_domain_invariants_propagates_configuration_error() -> None:
    # 준비 (Arrange) — 현행 GoldWorkflowConfig·ConfigManager 교차 불변식을 위반하는 런타임 오버라이드
    invalid_overrides = (
        {"pipeline.workflows.gold_daily_feature_store.lookback_trading_days": 151},  # max_search_days(150) 초과
        {"pipeline.workflows.gold_daily_feature_store.target_dataset": "unregistered_layer"},  # 미등록 데이터셋
        {"pipeline.workflows.gold_daily_feature_store.persist_masks": True},  # 제거된 필드(extra=forbid)
        {"pipeline.workflows.gold_daily_feature_store.domains": ["derivatives"]},  # 미허용 SilverDomain
    )

    # 실행 (Act) — 각 위반 오버라이드 적용 시 ConfigurationError 포착
    captured_errors: list[ConfigurationError] = []
    for override in invalid_overrides:
        with pytest.raises(ConfigurationError) as exc_info:
            load_config(env="dev", domains=["pipeline"], overrides=override)
        captured_errors.append(exc_info.value)

    # 검증 (Assert) — 원시 ValidationError가 ConfigurationError·to_dict() 계약으로 일관 전파
    for err in captured_errors:
        payload = err.to_dict()
        assert isinstance(err, AriaError)
        assert err.error_code == ConfigErrorCode.SCHEMA_VALIDATION
        assert err.should_retry is False
        assert isinstance(err.__cause__, ValidationError)
        assert payload["error_code"] == "SCHEMA_VALIDATION"

    assert "max_search_days" in str(captured_errors[0].__cause__)
    assert "global.storage.datasets" in str(captured_errors[1].__cause__)
    assert "persist_masks" in str(captured_errors[2].__cause__)
    assert "derivatives" in str(captured_errors[3].__cause__)


def test_tmp_path_synthetic_yaml_override_fails_fast_without_polluting_real_configs(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 실제 configs/를 tmp_path에 격리 복제 후 교차 검증 위반 YAML 변조 준비
    project_root = find_project_root()
    assert project_root is not None
    isolated_configs = tmp_path / "configs"
    shutil.copytree(project_root / "configs", isolated_configs)

    workflows_yaml = isolated_configs / "pipeline" / "workflows.yaml"
    original_workflows_text = workflows_yaml.read_text(encoding="utf-8")
    indicators_yaml = isolated_configs / "pipeline" / "indicators.yaml"
    original_indicators_text = indicators_yaml.read_text(encoding="utf-8")

    # 실행 (Act) — 1) 미등록 target_dataset  2) 삭제된 indicator scope  3) 비표준 .yml 오배치
    workflows_yaml.write_text(
        original_workflows_text.replace('target_dataset: "gold"', 'target_dataset: "ghost_gold"'),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError) as exc_bad_dataset:
        load_config(env="dev", domains=["pipeline"], config_dir=isolated_configs)

    workflows_yaml.write_text(original_workflows_text, encoding="utf-8")
    indicators_yaml.write_text(
        original_indicators_text.replace(
            'category: "yield_spread"',
            'scope: "cross"\n      category: "yield_spread"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError) as exc_legacy_scope:
        load_config(env="dev", domains=["pipeline"], config_dir=isolated_configs)

    indicators_yaml.write_text(original_indicators_text, encoding="utf-8")
    (isolated_configs / "pipeline" / "rogue.yml").write_text("pipeline: {}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_bad_ext:
        load_config(env="dev", domains=["pipeline"], config_dir=isolated_configs)

    # 실제 프로젝트 configs/ 재로드로 원본 설정 무오염 확인
    real_cfg = load_config(env="dev", domains=["pipeline"])

    # 검증 (Assert) — 에러 코드별 Fail-Fast 전파 및 원본 configs/*.yaml 완전 무오염
    assert exc_bad_dataset.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert "global.storage.datasets" in str(exc_bad_dataset.value.__cause__)

    assert exc_legacy_scope.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert "scope" in str(exc_legacy_scope.value.__cause__)

    assert exc_bad_ext.value.error_code == ConfigErrorCode.UNSUPPORTED_YAML_EXTENSION
    assert exc_bad_ext.value.should_retry is False

    assert real_cfg.pipeline is not None
    real_gold = real_cfg.pipeline.workflows["gold_daily_feature_store"]
    assert isinstance(real_gold, GoldWorkflowConfig)
    assert real_gold.target_dataset == "gold"
    assert real_gold.target_subpath == "feature_store"
    assert len(real_cfg.pipeline.indicators) == 18


def test_invalid_runtime_env_and_inactive_domain_override_propagate_structured_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    monkeypatch.setenv("APP_ENV", "staging")

    # 실행 (Act) — 1) 실제 configs/env/에 없는 환경 로드  2) 미로드 도메인 오버라이드 시도
    with pytest.raises(ConfigurationError) as exc_missing_env:
        load_config(domains=["pipeline"])
    with pytest.raises(ConfigurationError) as exc_inactive_domain:
        load_config(
            env="dev",
            domains=[],
            overrides={"pipeline.workflows.gold_daily_feature_store.target_subpath": "custom_store"},
        )

    # 검증 (Assert)
    assert exc_missing_env.value.error_code == ConfigErrorCode.FILE_NOT_FOUND
    assert exc_missing_env.value.should_retry is False
    assert isinstance(exc_missing_env.value.__cause__, FileNotFoundError)

    assert exc_inactive_domain.value.error_code == ConfigErrorCode.DISALLOWED_OVERRIDE_NAMESPACE
    assert exc_inactive_domain.value.should_retry is False
