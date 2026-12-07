"""src.pipeline.pipeline_factory(resolve_workflow_jobs · create_pipeline 3계층 조립) 완전 격리 단위 테스트."""

from pathlib import Path
from typing import Any

import pytest

from src.config.schemas.config import ConfigManager
from src.config.schemas.pipeline import (
    BronzeWorkflowConfig,
    DomainIndicatorConfig,
    GoldWorkflowConfig,
    PipelineConfig,
    PreprocessingConfig,
    SchemaPolicyConfig,
    SilverWorkflowConfig,
    SourceCatalogConfig,
    SourceEndpointConfig,
    WorkflowSelectorConfig,
)
from src.config.secrets import KISSettings, S3Settings
from src.exceptions import ConfigErrorCode, ConfigurationError
from src.pipeline.bronze_pipeline import BronzePipeline
from src.pipeline.gold_pipeline import GoldPipeline
from src.pipeline.pipeline_factory import create_pipeline, resolve_workflow_jobs
from src.pipeline.silver_pipeline import SilverPipeline


def _make_preprocessing_cfg() -> PreprocessingConfig:
    """실제 configs/*.yaml 의존 없이 단일 확정 정책 합성 PreprocessingConfig를 생성한다."""
    return PreprocessingConfig.model_validate(
        {
            "gap_thresholds": {"short_ratio": 0.10, "medium_ratio": 0.25},
            "missing_value_diagnosis": {
                "lookback_window_size": 10,
                "co_missing_threshold_ratio": 0.95,
            },
            "missing_value_imputation": {
                "locf": {"enabled": True},
                "log_return": {"enabled": False},
                "moving_average": {"enabled": False, "rolling_window": 5, "reversion_speed": 0.5},
                "kalman": {"transition_covariance": 0.05, "observation_covariance": 1.0},
            },
            "outlier_diagnosis": {
                "iqr": {"enabled": True, "multiplier": 1.5},
                "zscore": {"enabled": False, "threshold": 3.0},
                "isolation_forest": {"enabled": False, "contamination": 0.05, "random_state": 42},
            },
            "outlier_refinement": {"clipping": {"enabled": True, "multiplier": 1.5}, "masking": {"enabled": False}},
        }
    )


def _make_equity_pipeline_cfg(
    *,
    source_enabled: bool = True,
    enabled_only: bool = True,
    filter_spec: dict[str, Any] | None = None,
    catalog_overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """단위 테스트용 합성 PipelineConfig(KIS 해외주식 카탈로그 + 거래소 조인)를 생성한다."""
    catalog_kwargs: dict[str, Any] = {
        "file": "data/metadata/equities.csv",
        "filter": filter_spec if filter_spec is not None else {"status": "ACTIVE"},
        "exchanges_file": "data/metadata/exchanges.csv",
        "exchange_column": "exchange",
        "param_columns": {"SYMB": "ticker", "EXCD": "kis_excd"},
    }
    if catalog_overrides:
        catalog_kwargs.update(catalog_overrides)

    return PipelineConfig(
        sources={
            "kis_sp500_daily": SourceEndpointConfig(
                enabled=source_enabled,
                asset_class="equity",
                provider="KIS",
                domain="overseas-price",
                schema_id="kis_equity",
                description="synthetic equity source",
                path="/uapi/overseas-price/v1/quotations/dailyprice",
                tr_id="HHDFS76240000",
                chunk_size=100,
                base_date="20200101",
                lookback_fetch_days=5,
                schedule_group="global",
                catalog=SourceCatalogConfig(**catalog_kwargs),
                params={"GUBN": "0"},
            )
        },
        schemas={
            "kis_equity": SchemaPolicyConfig(
                provider="KIS",
                payload_type="dict",
                explode_targets=["output2"],
                columns={"xymd": {"name": "trade_date", "type": "date"}},
            )
        },
        preprocessing=_make_preprocessing_cfg(),
        workflows={
            "bronze_sp500": BronzeWorkflowConfig(
                description="synthetic sp500 bronze",
                layer="bronze",
                target_dataset="bronze",
                selector=WorkflowSelectorConfig(
                    schedule_group="global",
                    enabled_only=enabled_only,
                    sources=["kis_sp500_daily"],
                ),
            ),
            "silver_sp500": SilverWorkflowConfig(
                description="synthetic sp500 silver",
                layer="silver",
                upstream="bronze_sp500",
                source_dataset="bronze",
                target_dataset="silver",
            ),
            "gold_sp500": GoldWorkflowConfig(
                description="synthetic sp500 gold",
                layer="gold",
                upstream=["silver_sp500"],
                source_dataset="silver",
                target_dataset="gold",
                lookback_trading_days=10,
                max_search_days=20,
            ),
        },
        indicators={
            "global_spread": DomainIndicatorConfig(
                description="global spread",
                scope="global",
                category="spread",
                operation="spread",
                left_job="a",
                left_col="value",
                right_job="b",
                right_col="value",
            ),
            "cross_spread": DomainIndicatorConfig(
                description="cross spread",
                scope="cross",
                category="spread",
                operation="spread",
                left_job="a",
                left_col="value",
                right_job="c",
                right_col="value",
            ),
        },
    )


def test_resolve_workflow_jobs_expands_join_preserves_metadata_and_inherits_layers(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — DELISTED 행 미등록 거래소 무시, 조인 필터, Silver 상속, Gold 공백 반환
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\nNYSE,NYS\n", encoding="utf-8")
    (meta_dir / "equities.csv").write_text(
        "ticker,exchange,status\nAAPL,NASDAQ,ACTIVE\nOLDCO,DEAD_EX,DELISTED\nMSFT,NYSE,ACTIVE\n",
        encoding="utf-8",
    )
    cfg = _make_equity_pipeline_cfg(filter_spec={"status": "ACTIVE"})

    # 실행 (Act)
    active_jobs = resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)
    silver_jobs = resolve_workflow_jobs(cfg, "silver_sp500", project_root=tmp_path)
    gold_jobs = resolve_workflow_jobs(cfg, "gold_sp500", project_root=tmp_path)
    nasdaq_jobs = resolve_workflow_jobs(
        _make_equity_pipeline_cfg(filter_spec={"status": "ACTIVE", "kis_excd": ["NAS"]}),
        "bronze_sp500",
        project_root=tmp_path,
    )

    # 검증 (Assert)
    assert set(active_jobs) == {"kis_sp500_daily_aapl", "kis_sp500_daily_msft"}
    aapl = active_jobs["kis_sp500_daily_aapl"]
    assert aapl.params == {"GUBN": "0", "SYMB": "AAPL", "EXCD": "NAS"}
    assert (aapl.asset_class, aapl.schedule_group, aapl.lookback_fetch_days) == ("equity", "global", 5)
    assert set(silver_jobs) == set(active_jobs)
    assert gold_jobs == {}
    assert list(nasdaq_jobs) == ["kis_sp500_daily_aapl"]


def test_resolve_workflow_jobs_supports_disabled_sources_data_root_and_blocks_bad_join_or_blank_param(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 커스텀 data_root, 비활성 소스·행 포함 vs 제외, 미등록 거래소·빈 셀 차단
    custom_data_root = tmp_path / "custom_data"
    meta_dir = custom_data_root / "metadata"
    meta_dir.mkdir(parents=True)
    exchanges_csv = meta_dir / "exchanges.csv"
    equities_csv = meta_dir / "equities.csv"
    exchanges_csv.write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    equities_csv.write_text("ticker,exchange,status,is_active\nAAPL,NASDAQ,ACTIVE,false\n", encoding="utf-8")

    include_disabled = _make_equity_pipeline_cfg(
        source_enabled=False,
        enabled_only=False,
        catalog_overrides={"enabled_column": "is_active"},
    )
    enabled_only = _make_equity_pipeline_cfg(
        source_enabled=False,
        enabled_only=True,
        catalog_overrides={"enabled_column": "is_active"},
    )

    # 실행 (Act)
    jobs = resolve_workflow_jobs(include_disabled, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root)
    with pytest.raises(ConfigurationError) as exc_excluded:
        resolve_workflow_jobs(enabled_only, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root)

    equities_csv.write_text("ticker,exchange,status,is_active\nAAPL,UNKNOWN_EX,ACTIVE,true\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_bad_ex:
        resolve_workflow_jobs(include_disabled, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root)

    equities_csv.write_text("ticker,exchange,status,is_active\nAAPL,NASDAQ,ACTIVE,true\n", encoding="utf-8")
    exchanges_csv.write_text("exchange,kis_excd\nNASDAQ,\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_blank:
        resolve_workflow_jobs(include_disabled, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root)

    # 검증 (Assert)
    assert list(jobs) == ["kis_sp500_daily_aapl"]
    assert exc_excluded.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_bad_ex.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_blank.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION


def test_resolve_workflow_jobs_rejects_missing_or_malformed_csv(tmp_path: Path) -> None:
    # 준비 (Arrange) — 파일 누락 · 빈 파일 · 헤더 누락 · 열 개수 불일치 CSV 시나리오
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    equities_csv = meta_dir / "equities.csv"
    cfg = _make_equity_pipeline_cfg()

    # 실행 (Act) & 검증 (Assert)
    with pytest.raises(ConfigurationError) as exc_unknown_wf:
        resolve_workflow_jobs(cfg, "nonexistent_wf", project_root=tmp_path)
    assert exc_unknown_wf.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION

    with pytest.raises(ConfigurationError) as exc_missing:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)
    assert exc_missing.value.error_code == ConfigErrorCode.FILE_NOT_FOUND

    for bad_csv in ("", "wrong_col\nval\n", "a,b\n1,2,extra\n", "a,b\nonly_one\n"):
        equities_csv.write_text(bad_csv, encoding="utf-8")
        with pytest.raises(ConfigurationError) as exc_bad:
            resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)
        assert exc_bad.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION


def test_resolve_workflow_jobs_rejects_duplicate_job_id_and_master_fk_violation(tmp_path: Path) -> None:
    # 준비 (Arrange) — master_file FK 참조를 포함한 합성 카탈로그
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    (meta_dir / "master.csv").write_text("canonical_key\nAAPL\n", encoding="utf-8")
    equities_csv = meta_dir / "equities.csv"
    cfg = _make_equity_pipeline_cfg(
        catalog_overrides={
            "job_id_column": "job_id",
            "master_file": "data/metadata/master.csv",
            "master_key_column": "canonical_key",
            "canonical_key_column": "canonical_key",
        }
    )
    header = "job_id,ticker,exchange,status,canonical_key\n"

    # 실행 (Act)
    equities_csv.write_text(header + "dup,AAPL,NASDAQ,ACTIVE,AAPL\ndup,AAPL,NASDAQ,ACTIVE,AAPL\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_dup:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    equities_csv.write_text(header + "j1,AAPL,NASDAQ,ACTIVE,GHOST_KEY\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_fk:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    # 검증 (Assert)
    assert exc_dup.value.error_code == ConfigErrorCode.KEY_CONFLICT
    assert exc_fk.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION


def test_create_pipeline_wires_all_three_layers_and_rejects_missing_domain_or_unknown_workflow(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 격리 CSV + 3계층 워크플로우·도메인 지표를 포함한 합성 ConfigManager
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    (meta_dir / "equities.csv").write_text("ticker,exchange,status\nAAPL,NASDAQ,ACTIVE\n", encoding="utf-8")

    pipeline_cfg = _make_equity_pipeline_cfg()
    cfg = ConfigManager.model_validate(
        {
            "env": "dev",
            "global": {
                "paths": {"data_root": str(tmp_path / "data")},
                "storage": {
                    "backends": {"s3": {"type": "s3", "region": "ap-northeast-2"}},
                    "datasets": {
                        "bronze": {"backend": "s3", "bucket_name": "b", "prefix": "bronze", "format": "json", "compression": "zstd"},
                        "silver": {"backend": "s3", "bucket_name": "s", "prefix": "silver", "format": "parquet", "compression": "snappy"},
                        "gold": {"backend": "s3", "bucket_name": "g", "prefix": "gold", "format": "parquet", "compression": "snappy"},
                    },
                },
            },
            "pipeline": pipeline_cfg.model_dump(),
        }
    )
    empty_domain_cfg = ConfigManager.model_validate({"env": "dev", "global": {}})
    s3_settings = S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk")
    kis_settings = {"KIS": KISSettings(KIS_APP_KEY="k", KIS_APP_SECRET="s", KIS_BASE_URL="https://kis.example.com")}

    # 실행 (Act) — 3계층 정상 조립 및 도메인/워크플로우 누락 차단
    bronze = create_pipeline("bronze_sp500", cfg, s3_settings, kis_settings)
    silver = create_pipeline("silver_sp500", cfg, s3_settings)
    gold = create_pipeline("gold_sp500", cfg, s3_settings)

    with pytest.raises(ConfigurationError) as exc_no_domain:
        create_pipeline("bronze_sp500", empty_domain_cfg, s3_settings)
    with pytest.raises(ConfigurationError) as exc_unknown_wf:
        create_pipeline("unknown_wf", cfg, s3_settings)

    # 검증 (Assert)
    assert isinstance(bronze, BronzePipeline) and bronze._manifest_store is not None
    assert isinstance(silver, SilverPipeline) and silver._market == "global"
    assert set(silver._indicators) == {"global_spread", "cross_spread"}
    assert isinstance(gold, GoldPipeline) and gold._upstream_markets == ("global",)
    assert set(gold._indicators) == {"global_spread", "cross_spread"}
    assert exc_no_domain.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND
    assert exc_unknown_wf.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
