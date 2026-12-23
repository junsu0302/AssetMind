"""src.pipeline.pipeline_factory(resolve_workflow_jobs · create_pipeline 3계층 조립) 완전 격리 단위 테스트."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.schemas.config import ConfigManager
from src.config.schemas.pipeline import (
    BronzeWorkflowConfig,
    DomainIndicatorConfig,
    GoldDataMartWorkflowConfig,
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
from src.pipeline.controls.manifest import S3ManifestStore
from src.pipeline.gold_data_mart_pipeline import GoldDataMartPipeline
from src.pipeline.gold_pipeline import GoldPipeline
from src.pipeline.pipeline_factory import create_pipeline, resolve_workflow_jobs
from src.pipeline.silver_pipeline import SilverPipeline
from src.preprocessor.preprocessor_service import PreprocessorService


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
    asset_class: str = "equity",
    instrument_type: str | None = None,
    frequency: str = "D",
    chunk_overlap_days: int = 0,
    release_lag_days: int = 0,
    schedule_group: str | None = "global",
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
                asset_class=asset_class,  # type: ignore[arg-type]
                instrument_type=instrument_type,  # type: ignore[arg-type]
                provider="KIS",
                domain="overseas-price",
                schema_id="kis_equity",
                frequency=frequency,  # type: ignore[arg-type]
                description="synthetic equity source",
                path="/uapi/overseas-price/v1/quotations/dailyprice",
                tr_id="HHDFS76240000",
                chunk_size=100,
                chunk_overlap_days=chunk_overlap_days,
                base_date="20200101",
                lookback_fetch_days=5,
                release_lag_days=release_lag_days,
                schedule_group=schedule_group,  # type: ignore[arg-type]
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
                target_subpath="feature_store",
                domains=["macro", "market", "commodity", "crypto", "equity"],
                lookback_trading_days=10,
                max_search_days=20,
            ),
        },
        indicators={
            "global_spread": DomainIndicatorConfig(
                description="global spread",
                category="spread",
                operation="spread",
                left_job="a",
                left_col="value",
                right_job="b",
                right_col="value",
            ),
            "cross_spread": DomainIndicatorConfig(
                description="cross spread",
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
    # 준비 (Arrange) — DELISTED 행 미등록 거래소 무시, 절대 경로·조인 schedule_group 2차 필터, Silver 상속, Gold 공백 반환
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text(
        "exchange,kis_excd,ex_group\nNASDAQ,NAS,global\nNYSE,NYS,asia\n",
        encoding="utf-8",
    )
    equities_path = meta_dir / "equities.csv"
    equities_path.write_text(
        "ticker,exchange,status\nAAPL,NASDAQ,ACTIVE\nOLDCO,DEAD_EX,DELISTED\nMSFT,NYSE,ACTIVE\n",
        encoding="utf-8",
    )
    (meta_dir / "symbols_no_ticker.csv").write_text(
        "symbol,exchange,status\nNVDA,NASDAQ,ACTIVE\n",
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
    lagged_jobs = resolve_workflow_jobs(
        _make_equity_pipeline_cfg(asset_class="macro", release_lag_days=15),
        "bronze_sp500",
        project_root=tmp_path,
    )
    abs_path_jobs = resolve_workflow_jobs(
        _make_equity_pipeline_cfg(catalog_overrides={"file": str(equities_path.resolve())}),
        "bronze_sp500",
        project_root=tmp_path,
    )
    joined_group_jobs = resolve_workflow_jobs(
        _make_equity_pipeline_cfg(
            schedule_group=None,
            catalog_overrides={"schedule_group_column": "ex_group"},
        ),
        "bronze_sp500",
        project_root=tmp_path,
    )
    param_fallback_jobs = resolve_workflow_jobs(
        _make_equity_pipeline_cfg(
            catalog_overrides={
                "file": "data/metadata/symbols_no_ticker.csv",
                "param_columns": {"SYMB": "symbol", "EXCD": "kis_excd"},
            }
        ),
        "bronze_sp500",
        project_root=tmp_path,
    )

    # 검증 (Assert)
    assert set(active_jobs) == {"kis_sp500_daily_aapl", "kis_sp500_daily_msft"}
    aapl = active_jobs["kis_sp500_daily_aapl"]
    assert aapl.params == {"GUBN": "0", "SYMB": "AAPL", "EXCD": "NAS"}
    assert (
        aapl.asset_class,
        aapl.schedule_group,
        aapl.lookback_fetch_days,
        aapl.instrument_type,
        aapl.release_lag_days,
    ) == (
        "equity",
        "global",
        5,
        None,
        0,
    )
    assert set(silver_jobs) == set(active_jobs)
    assert gold_jobs == {}
    assert list(nasdaq_jobs) == ["kis_sp500_daily_aapl"]
    assert lagged_jobs["kis_sp500_daily_aapl"].release_lag_days == 15
    assert set(abs_path_jobs) == set(active_jobs)
    assert list(joined_group_jobs) == ["kis_sp500_daily_aapl"]
    assert joined_group_jobs["kis_sp500_daily_aapl"].schedule_group == "global"
    assert list(param_fallback_jobs) == ["kis_sp500_daily_nvda"]
    assert param_fallback_jobs["kis_sp500_daily_nvda"].canonical_key == "NVDA"
    assert param_fallback_jobs["kis_sp500_daily_nvda"].params == {
        "GUBN": "0",
        "SYMB": "NVDA",
        "EXCD": "NAS",
    }


def test_resolve_workflow_jobs_propagates_instrument_type_and_enforces_cross_source_guards(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — index/fx/macro 3개 소스로 instrument_type 전파 · asset_classes/sources 제외 · 교차 중복 차단 검증
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "vendor_symbols.csv").write_text(
        "job_id,symbol,schedule_group\n"
        "kis_kospi_daily,0001,asia\n"
        "kis_usdkrw_daily,FX@KRW,asia\n"
        "ecos_10y_daily,KR10Y,asia\n"
        "kis_sp500_daily,SPX,global\n",
        encoding="utf-8",
    )
    (meta_dir / "master_symbols.csv").write_text(
        "symbol\n0001\nFX@KRW\nKR10Y\nSPX\n",
        encoding="utf-8",
    )

    def _build_multi_cfg(*, duplicate_cross_source: bool = False) -> PipelineConfig:
        fx_filter = {"job_id": "kis_kospi_daily"} if duplicate_cross_source else {"job_id": "kis_usdkrw_daily"}
        return PipelineConfig(
            sources={
                "kis_index": SourceEndpointConfig(
                    asset_class="market",
                    instrument_type="index",
                    provider="KIS",
                    schema_id="kis_mkt",
                    description="index source",
                    path="/idx",
                    chunk_size=100,
                    base_date="20200101",
                    catalog=SourceCatalogConfig(
                        file="data/metadata/vendor_symbols.csv",
                        filter={"job_id": "kis_kospi_daily"},
                        master_file="data/metadata/master_symbols.csv",
                        master_key_column="symbol",
                        canonical_key_column="symbol",
                        job_id_column="job_id",
                        schedule_group_column="schedule_group",
                        param_columns={"ISCD": "symbol"},
                    ),
                ),
                "kis_fx": SourceEndpointConfig(
                    asset_class="market",
                    instrument_type="fx",
                    provider="KIS",
                    schema_id="kis_mkt",
                    description="fx source",
                    path="/fx",
                    chunk_size=100,
                    base_date="20200101",
                    catalog=SourceCatalogConfig(
                        file="data/metadata/vendor_symbols.csv",
                        filter=fx_filter,
                        job_id_column="job_id",
                        schedule_group_column="schedule_group",
                        param_columns={"ISCD": "symbol"},
                    ),
                ),
                "ecos_macro": SourceEndpointConfig(
                    asset_class="macro",
                    provider="KIS",
                    schema_id="kis_mkt",
                    description="non-market macro source",
                    path="/macro",
                    chunk_size=100,
                    base_date="20200101",
                    catalog=SourceCatalogConfig(
                        file="data/metadata/vendor_symbols.csv",
                        filter={"job_id": "ecos_10y_daily"},
                        job_id_column="job_id",
                        schedule_group_column="schedule_group",
                        param_columns={"ISCD": "symbol"},
                    ),
                ),
            },
            schemas={
                "kis_mkt": SchemaPolicyConfig(
                    provider="KIS",
                    payload_type="dict",
                    explode_targets=["output2"],
                    columns={"stck_bsop_date": {"name": "trade_date", "type": "date"}},
                )
            },
            preprocessing=_make_preprocessing_cfg(),
            workflows={
                "bronze_asia": BronzeWorkflowConfig(
                    description="asia bronze",
                    layer="bronze",
                    target_dataset="bronze",
                    selector=WorkflowSelectorConfig(
                        schedule_group="asia",
                        asset_classes=["market"],
                    ),
                ),
                "bronze_asia_index_only": BronzeWorkflowConfig(
                    description="asia index only bronze",
                    layer="bronze",
                    target_dataset="bronze",
                    selector=WorkflowSelectorConfig(
                        schedule_group="asia",
                        sources=["kis_index"],
                    ),
                ),
            },
        )

    # 실행 (Act) — asset_classes/sources 제외 필터링 · 정상 전파 · 교차 소스 job_id 충돌 · 무효 project_root 차단
    cfg = _build_multi_cfg()
    asia_jobs = resolve_workflow_jobs(cfg, "bronze_asia", project_root=tmp_path)
    index_only_jobs = resolve_workflow_jobs(cfg, "bronze_asia_index_only", project_root=tmp_path)
    with pytest.raises(ConfigurationError) as exc_cross_dup:
        resolve_workflow_jobs(
            _build_multi_cfg(duplicate_cross_source=True),
            "bronze_asia",
            project_root=tmp_path,
        )
    with pytest.raises(ConfigurationError) as exc_bad_root:
        resolve_workflow_jobs(
            cfg,
            "bronze_asia",
            project_root=tmp_path / "nonexistent_dir",
        )

    # 검증 (Assert) — asset_classes=["market"]가 macro 제외, sources=["kis_index"]가 kis_fx·ecos_macro 제외
    assert set(asia_jobs) == {"kis_kospi_daily", "kis_usdkrw_daily"}
    assert list(index_only_jobs) == ["kis_kospi_daily"]
    assert asia_jobs["kis_kospi_daily"].instrument_type == "index"
    assert asia_jobs["kis_kospi_daily"].canonical_key == "0001"
    assert asia_jobs["kis_kospi_daily"].schedule_group == "asia"
    assert asia_jobs["kis_usdkrw_daily"].instrument_type == "fx"
    assert exc_cross_dup.value.error_code == ConfigErrorCode.KEY_CONFLICT
    assert exc_bad_root.value.error_code == ConfigErrorCode.INVALID_CONFIG_DIR


def test_resolve_workflow_jobs_supports_disabled_sources_row_enabled_filter_and_data_root(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 절대/상대 data_root, 행별·조인 거래소 enabled_column(true/false), 비활성 소스 포함/제외, 미등록 거래소·빈 셀 차단
    custom_data_root = tmp_path / "custom_data"
    meta_dir = custom_data_root / "metadata"
    meta_dir.mkdir(parents=True)
    exchanges_csv = meta_dir / "exchanges.csv"
    equities_csv = meta_dir / "equities.csv"
    exchanges_csv.write_text(
        "exchange,kis_excd,ex_active\nNASDAQ,NAS,true\nNYSE,NYS,false\n",
        encoding="utf-8",
    )
    equities_csv.write_text(
        "ticker,exchange,status,is_active\n"
        "AAPL,NASDAQ,ACTIVE,true\n"
        "MSFT,NASDAQ,ACTIVE,false\n"
        "IBM,NYSE,ACTIVE,true\n",
        encoding="utf-8",
    )

    row_enabled_only = _make_equity_pipeline_cfg(
        source_enabled=True,
        enabled_only=True,
        catalog_overrides={"enabled_column": "is_active"},
    )
    joined_enabled_only = _make_equity_pipeline_cfg(
        source_enabled=True,
        enabled_only=True,
        catalog_overrides={"enabled_column": "ex_active"},
    )
    include_disabled = _make_equity_pipeline_cfg(
        source_enabled=False,
        enabled_only=False,
        catalog_overrides={"enabled_column": "is_active"},
    )
    disabled_source_only = _make_equity_pipeline_cfg(
        source_enabled=False,
        enabled_only=True,
        catalog_overrides={"enabled_column": "is_active"},
    )

    # 실행 (Act) — 행별·조인 거래소 enabled_column 2차 필터링, 상대 data_root 해석, 비활성 포함/제외, 미등록 거래소·빈 매핑 셀 Fail-Fast
    active_only_jobs = resolve_workflow_jobs(
        row_enabled_only, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root
    )
    relative_data_root_jobs = resolve_workflow_jobs(
        row_enabled_only, "bronze_sp500", project_root=tmp_path, data_root=Path("custom_data")
    )
    joined_enabled_jobs = resolve_workflow_jobs(
        joined_enabled_only, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root
    )
    all_jobs = resolve_workflow_jobs(
        include_disabled, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root
    )
    with pytest.raises(ConfigurationError) as exc_excluded:
        resolve_workflow_jobs(
            disabled_source_only, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root
        )

    equities_csv.write_text("ticker,exchange,status,is_active\nAAPL,UNKNOWN_EX,ACTIVE,true\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_bad_ex:
        resolve_workflow_jobs(include_disabled, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root)

    equities_csv.write_text("ticker,exchange,status,is_active\nAAPL,NASDAQ,ACTIVE,true\n", encoding="utf-8")
    exchanges_csv.write_text("exchange,kis_excd,ex_active\nNASDAQ,,true\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_blank:
        resolve_workflow_jobs(include_disabled, "bronze_sp500", project_root=tmp_path, data_root=custom_data_root)

    # 검증 (Assert) — 행별 is_active=true(AAPL·IBM) 생존·상대 data_root 일치, 조인 ex_active=true(NASDAQ)만 생존·NYSE(IBM) 제외
    assert set(active_only_jobs) == {"kis_sp500_daily_aapl", "kis_sp500_daily_ibm"}
    assert set(relative_data_root_jobs) == set(active_only_jobs)
    assert set(joined_enabled_jobs) == {"kis_sp500_daily_aapl", "kis_sp500_daily_msft"}
    assert "kis_sp500_daily_ibm" not in joined_enabled_jobs
    assert set(all_jobs) == {"kis_sp500_daily_aapl", "kis_sp500_daily_msft", "kis_sp500_daily_ibm"}
    assert exc_excluded.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_bad_ex.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_blank.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION


def test_resolve_workflow_jobs_fails_fast_on_missing_headers_and_blank_identifier(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 5개 순수 코어 Fail-Fast 경로(거래소 조인키·마스터 PK·빈 식별자·FK 헤더·일반 필터 헤더 누락)
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    exchanges_csv = meta_dir / "exchanges.csv"
    master_csv = meta_dir / "master.csv"
    equities_csv = meta_dir / "equities.csv"

    cfg_with_master = _make_equity_pipeline_cfg(
        catalog_overrides={
            "job_id_column": "job_id",
            "master_file": "data/metadata/master.csv",
            "master_key_column": "canonical_key",
            "canonical_key_column": "canonical_key",
        }
    )
    cfg_basic = _make_equity_pipeline_cfg()

    # 실행 (Act) — 1) exchanges.csv 조인 키 누락
    exchanges_csv.write_text("wrong_ex,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    master_csv.write_text("canonical_key\nAAPL\n", encoding="utf-8")
    equities_csv.write_text("job_id,ticker,exchange,status,canonical_key\nj1,AAPL,NASDAQ,ACTIVE,AAPL\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_ex_header:
        resolve_workflow_jobs(cfg_with_master, "bronze_sp500", project_root=tmp_path)

    # 2) master.csv PK 컬럼 누락
    exchanges_csv.write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    master_csv.write_text("wrong_pk\nAAPL\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_master_header:
        resolve_workflow_jobs(cfg_with_master, "bronze_sp500", project_root=tmp_path)

    # 3) 카탈로그 행 필수 식별자(job_id) 빈 셀
    master_csv.write_text("canonical_key\nAAPL\n", encoding="utf-8")
    equities_csv.write_text("job_id,ticker,exchange,status,canonical_key\n,AAPL,NASDAQ,ACTIVE,AAPL\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_blank_id:
        resolve_workflow_jobs(cfg_with_master, "bronze_sp500", project_root=tmp_path)

    # 4) 카탈로그 CSV canonical_key_column 누락
    equities_csv.write_text("job_id,ticker,exchange,status\nj1,AAPL,NASDAQ,ACTIVE\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_missing_fk_col:
        resolve_workflow_jobs(cfg_with_master, "bronze_sp500", project_root=tmp_path)

    # 5) 일반 filter 헤더(status) 누락 (exchange는 존재해 L721에 선점되지 않도록 구성)
    equities_csv.write_text("ticker,exchange\nAAPL,NASDAQ\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_missing_filter_col:
        resolve_workflow_jobs(cfg_basic, "bronze_sp500", project_root=tmp_path)

    # 검증 (Assert)
    expected_failures = (
        (exc_ex_header.value, "exchange"),
        (exc_master_header.value, "canonical_key"),
        (exc_blank_id.value, "job_id"),
        (exc_missing_fk_col.value, "canonical_key"),
        (exc_missing_filter_col.value, "status"),
    )
    for err, expected_key in expected_failures:
        assert err.error_code == ConfigErrorCode.SCHEMA_VALIDATION
        assert err.details.get("key_name") == expected_key


def test_resolve_workflow_jobs_rejects_missing_or_malformed_csv(tmp_path: Path) -> None:
    # 준비 (Arrange) — 파일 누락 · 빈 파일 · 헤더 누락 · 열 개수 불일치 CSV 시나리오
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    equities_csv = meta_dir / "equities.csv"
    cfg = _make_equity_pipeline_cfg()
    malformed_samples = ("", "wrong_col\nval\n", "a,b\n1,2,extra\n", "a,b\nonly_one\n")

    # 실행 (Act) — 미등록 워크플로우 · 파일 누락 · 4종 손상 CSV 예외 포획
    with pytest.raises(ConfigurationError) as exc_unknown_wf:
        resolve_workflow_jobs(cfg, "nonexistent_wf", project_root=tmp_path)
    with pytest.raises(ConfigurationError) as exc_missing:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    malformed_codes: list[ConfigErrorCode | None] = []
    for bad_csv in malformed_samples:
        equities_csv.write_text(bad_csv, encoding="utf-8")
        with pytest.raises(ConfigurationError) as exc_bad:
            resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)
        malformed_codes.append(exc_bad.value.error_code)

    equities_csv.write_bytes(b"\xff\xfe\x00invalid_utf8")
    with pytest.raises(ConfigurationError) as exc_bad_encoding:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    # 검증 (Assert)
    assert exc_unknown_wf.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_missing.value.error_code == ConfigErrorCode.FILE_NOT_FOUND
    assert malformed_codes == [ConfigErrorCode.SCHEMA_VALIDATION] * len(malformed_samples)
    assert exc_bad_encoding.value.error_code == ConfigErrorCode.YAML_LOAD_ERROR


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
    # 준비 (Arrange) — 격리 CSV + 다중 상류(global/asia) 3계층 워크플로우·지표 포함 합성 ConfigManager
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    (meta_dir / "equities.csv").write_text("ticker,exchange,status\nAAPL,NASDAQ,ACTIVE\n", encoding="utf-8")

    base_pipeline_dict = _make_equity_pipeline_cfg(
        asset_class="market",
        instrument_type="index",
    ).model_dump()
    base_pipeline_dict["workflows"]["bronze_asia"] = {
        "description": "synthetic asia bronze",
        "layer": "bronze",
        "target_dataset": "bronze",
        "selector": {"schedule_group": "asia"},
    }
    base_pipeline_dict["workflows"]["silver_asia"] = {
        "description": "synthetic asia silver",
        "layer": "silver",
        "upstream": "bronze_asia",
        "source_dataset": "bronze",
        "target_dataset": "silver",
    }
    base_pipeline_dict["workflows"]["gold_sp500"]["upstream"] = ["silver_sp500", "silver_asia"]

    cfg = ConfigManager.model_validate(
        {
            "env": "dev",
            "global": {
                "paths": {"data_root": str(tmp_path / "data")},
                "storage": {
                    "backends": {"s3": {"type": "s3", "region": "ap-northeast-2"}},
                    "datasets": {
                        "bronze": {
                            "backend": "s3",
                            "bucket_name": "b",
                            "prefix": "bronze",
                            "format": "json",
                            "compression": "zstd",
                        },
                        "silver": {
                            "backend": "s3",
                            "bucket_name": "s",
                            "prefix": "silver",
                            "format": "parquet",
                            "compression": "snappy",
                            "partition_cols": ["year", "month"],
                        },
                        "gold": {
                            "backend": "s3",
                            "bucket_name": "g",
                            "prefix": "gold",
                            "format": "parquet",
                            "compression": "snappy",
                            "partition_cols": ["year", "month"],
                        },
                    },
                },
            },
            "pipeline": base_pipeline_dict,
        }
    )
    empty_domain_cfg = ConfigManager.model_validate({"env": "dev", "global": {}})
    s3_settings = S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk")
    kis_settings = {"KIS": KISSettings(KIS_APP_KEY="k", KIS_APP_SECRET="s", KIS_BASE_URL="https://kis.example.com")}

    # 실행 (Act) — 3계층 정상 조립 · 사전 전개 resolved_jobs 재사용(CSV 삭제 후 재파싱 생략) · 도메인/워크플로우 누락 차단
    bronze = create_pipeline("bronze_sp500", cfg, s3_settings, kis_settings)
    silver = create_pipeline("silver_sp500", cfg, s3_settings)
    gold = create_pipeline("gold_sp500", cfg, s3_settings)

    pre_resolved = dict(bronze._job_specs) if isinstance(bronze, BronzePipeline) else {}
    (meta_dir / "equities.csv").unlink()
    bronze_pre = create_pipeline(
        "bronze_sp500",
        cfg,
        s3_settings,
        kis_settings,
        resolved_jobs=pre_resolved,
        extract_mode="LEGACY",
    )
    silver_pre = create_pipeline(
        "silver_sp500",
        cfg,
        s3_settings,
        resolved_jobs=pre_resolved,
    )

    with pytest.raises(ConfigurationError) as exc_no_domain:
        create_pipeline("bronze_sp500", empty_domain_cfg, s3_settings)
    with pytest.raises(ConfigurationError) as exc_unknown_wf:
        create_pipeline("unknown_wf", cfg, s3_settings)

    # 검증 (Assert) — Silver Bronze+Silver ManifestStore 배선 · Gold Silver+Gold ManifestStore 배선 · resolved_jobs 재사용·모드 바인딩
    assert isinstance(bronze, BronzePipeline) and isinstance(bronze._manifest_store, S3ManifestStore)
    assert (bronze._manifest_store._bucket_name, bronze._manifest_store._prefix) == ("b", "bronze")
    assert bronze._job_specs["kis_sp500_daily_aapl"].instrument_type == "index"

    assert isinstance(bronze_pre, BronzePipeline)
    assert bronze_pre._extract_mode == "LEGACY"
    assert bronze_pre._job_specs == pre_resolved

    assert isinstance(silver, SilverPipeline) and silver._market == "global"
    assert not hasattr(silver, "_indicators")
    assert isinstance(silver._manifest_store, S3ManifestStore)
    assert (silver._manifest_store._bucket_name, silver._manifest_store._prefix) == ("b", "bronze")
    assert isinstance(silver._silver_manifest_store, S3ManifestStore)
    assert (silver._silver_manifest_store._bucket_name, silver._silver_manifest_store._prefix) == ("s", "silver")
    assert silver._partition_cols == ("year", "month")

    assert isinstance(silver_pre, SilverPipeline)
    assert silver_pre._job_specs == pre_resolved

    assert isinstance(gold, GoldPipeline)
    assert not hasattr(gold, "_preprocessor_service")
    assert isinstance(gold._silver_manifest_store, S3ManifestStore)
    assert (gold._silver_manifest_store._bucket_name, gold._silver_manifest_store._prefix) == ("s", "silver")
    assert isinstance(gold._gold_manifest_store, S3ManifestStore)
    assert (gold._gold_manifest_store._bucket_name, gold._gold_manifest_store.prefix) == ("g", "gold")
    assert gold._upstream_markets == ("global", "asia")
    assert gold._market_filenames == ("global.parquet", "asia.parquet")
    assert gold._workflow_config.domains == ["macro", "market", "commodity", "crypto", "equity"]
    assert gold._workflow_config.target_subpath == "feature_store"
    assert set(gold._indicators) == {"global_spread", "cross_spread"}
    assert gold._partition_cols == ("year", "month")

    assert exc_no_domain.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND
    assert exc_unknown_wf.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION


def test_resolve_workflow_jobs_validates_release_lag_override_and_propagates_chunk_overlap(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 행별 release_lag_days_column(빈 셀 폴백·0·18 오버라이드·헤더 누락·비허용 값) 및 chunk_overlap_days
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    equities_csv = meta_dir / "equities.csv"
    cfg_lag = _make_equity_pipeline_cfg(
        release_lag_days=7,
        chunk_overlap_days=14,
        catalog_overrides={"release_lag_days_column": "release_lag_days"},
    )
    cfg_default = _make_equity_pipeline_cfg()

    # 실행 (Act) — 1) 헤더 누락 Fail-Fast  2) 빈 문자열 폴백·"0"·"18" 정상 반영  3) 비허용 문자열 4종 차단
    equities_csv.write_text("ticker,exchange,status\nAAPL,NASDAQ,ACTIVE\n", encoding="utf-8")
    default_jobs = resolve_workflow_jobs(cfg_default, "bronze_sp500", project_root=tmp_path)
    with pytest.raises(ConfigurationError) as exc_missing_header:
        resolve_workflow_jobs(cfg_lag, "bronze_sp500", project_root=tmp_path)

    equities_csv.write_text(
        "ticker,exchange,status,release_lag_days\n"
        "FALLBACK,NASDAQ,ACTIVE,\n"
        "ZERO,NASDAQ,ACTIVE,0\n"
        "OVERRIDDEN,NASDAQ,ACTIVE,18\n",
        encoding="utf-8",
    )
    lag_jobs = resolve_workflow_jobs(cfg_lag, "bronze_sp500", project_root=tmp_path)

    invalid_str_errors: list[ConfigurationError] = []
    for bad_lag in ("-1", "1.5", "abc", "²"):
        equities_csv.write_text(
            f"ticker,exchange,status,release_lag_days\nAAPL,NASDAQ,ACTIVE,{bad_lag}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigurationError) as exc_bad_lag:
            resolve_workflow_jobs(cfg_lag, "bronze_sp500", project_root=tmp_path)
        invalid_str_errors.append(exc_bad_lag.value)

    # 검증 (Assert)
    assert default_jobs["kis_sp500_daily_aapl"].chunk_overlap_days == 0
    assert exc_missing_header.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_missing_header.value.details["key_name"] == "release_lag_days"
    assert exc_missing_header.value.details["file_path"] == str(equities_csv.resolve())

    assert lag_jobs["kis_sp500_daily_fallback"].release_lag_days == 7
    assert lag_jobs["kis_sp500_daily_zero"].release_lag_days == 0
    assert lag_jobs["kis_sp500_daily_overridden"].release_lag_days == 18
    assert lag_jobs["kis_sp500_daily_overridden"].chunk_overlap_days == 14

    assert len(invalid_str_errors) == 4
    assert all(
        err.error_code == ConfigErrorCode.SCHEMA_VALIDATION
        and err.details["key_name"] == "release_lag_days"
        and err.details["file_path"] == str(equities_csv.resolve())
        for err in invalid_str_errors
    )


def test_resolve_workflow_jobs_cross_checks_master_frequency_and_reports_source_file_path(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — master_frequency_column 헤더 누락·빈 주기·불일치·대소문자 무시 일치 및 마스터 빈 PK 스킵
    meta_dir = tmp_path / "data" / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    master_csv = meta_dir / "master.csv"
    equities_csv = meta_dir / "equities.csv"
    equities_csv.write_text(
        "ticker,exchange,status,canonical_key\nAAPL,NASDAQ,ACTIVE,AAPL\n",
        encoding="utf-8",
    )
    cfg = _make_equity_pipeline_cfg(
        frequency="D",
        catalog_overrides={
            "master_file": "data/metadata/master.csv",
            "master_key_column": "canonical_key",
            "canonical_key_column": "canonical_key",
            "master_frequency_column": "frequency",
        },
    )

    # 실행 (Act) — 1) 마스터 헤더 누락  2) 마스터 빈 주기  3) 주기 불일치  4) 대소문자 무시("d"=="D") + 빈 PK 행 무시
    master_csv.write_text("canonical_key\nAAPL\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_missing_col:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    master_csv.write_text("canonical_key,frequency\nAAPL,\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_blank_freq:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    master_csv.write_text("canonical_key,frequency\nAAPL,M\n", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc_mismatch:
        resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    master_csv.write_text("canonical_key,frequency\n,M\nAAPL,d\n", encoding="utf-8")
    matched_jobs = resolve_workflow_jobs(cfg, "bronze_sp500", project_root=tmp_path)

    # 검증 (Assert) — 헤더 누락·빈 주기는 마스터 CSV 경로, 주기 불일치는 카탈로그 CSV 경로 보고
    assert exc_missing_col.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_missing_col.value.details["key_name"] == "frequency"
    assert exc_missing_col.value.details["file_path"] == str(master_csv.resolve())
    assert "존재하지" in str(exc_missing_col.value)

    assert exc_blank_freq.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_blank_freq.value.details["key_name"] == "frequency"
    assert exc_blank_freq.value.details["file_path"] == str(master_csv.resolve())
    assert "비어" in str(exc_blank_freq.value)

    assert exc_mismatch.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_mismatch.value.details["key_name"] == "frequency"
    assert exc_mismatch.value.details["file_path"] == str(equities_csv.resolve())
    assert "일치하지" in str(exc_mismatch.value)

    assert list(matched_jobs) == ["kis_sp500_daily_aapl"]
    assert matched_jobs["kis_sp500_daily_aapl"].frequency == "D"


def test_create_pipeline_wires_gold_data_mart_preprocessing_toggle_and_errors(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — project_root/"data"와 분리된 custom_data 루트 및 전처리 활성화/비활성화 2종 설정
    custom_data_root = tmp_path / "custom_data"
    meta_dir = custom_data_root / "metadata"
    meta_dir.mkdir(parents=True)
    (meta_dir / "exchanges.csv").write_text("exchange,kis_excd\nNASDAQ,NAS\n", encoding="utf-8")
    equities_csv = meta_dir / "equities.csv"
    equities_csv.write_text("ticker,exchange,status\nAAPL,NASDAQ,ACTIVE\n", encoding="utf-8")

    base_pipeline_dict = _make_equity_pipeline_cfg(
        asset_class="market",
        instrument_type="index",
    ).model_dump()
    base_pipeline_dict["schemas"]["kis_equity"]["columns"]["clos"] = {
        "name": "close",
        "type": "float32",
    }
    base_pipeline_dict["workflows"]["gold_dm_prep_on"] = GoldDataMartWorkflowConfig(
        description="data mart with preprocessing",
        layer="gold_data_mart",
        upstream="gold_sp500",
        source_dataset="gold",
        target_dataset="gold",
        task_id="kospi_swing_20d",
        preprocess_enabled=True,
    ).model_dump()
    base_pipeline_dict["workflows"]["gold_dm_prep_off"] = GoldDataMartWorkflowConfig(
        description="data mart without preprocessing",
        layer="gold_data_mart",
        upstream="gold_sp500",
        source_dataset="gold",
        target_dataset="gold",
        task_id="kospi_raw_20d",
        preprocess_enabled=False,
    ).model_dump()

    cfg = ConfigManager.model_validate(
        {
            "env": "dev",
            "global": {
                "paths": {"data_root": str(custom_data_root)},
                "storage": {
                    "backends": {"s3": {"type": "s3", "region": "ap-northeast-2"}},
                    "datasets": {
                        "bronze": {
                            "backend": "s3",
                            "bucket_name": "b",
                            "prefix": "bronze",
                            "format": "json",
                            "compression": "zstd",
                        },
                        "silver": {
                            "backend": "s3",
                            "bucket_name": "s",
                            "prefix": "silver",
                            "format": "parquet",
                            "compression": "snappy",
                            "partition_cols": ["year", "month"],
                        },
                        "gold": {
                            "backend": "s3",
                            "bucket_name": "g",
                            "prefix": "gold",
                            "format": "parquet",
                            "compression": "snappy",
                            "partition_cols": ["year", "month"],
                        },
                    },
                },
            },
            "pipeline": base_pipeline_dict,
        }
    )
    s3_settings = S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk")

    # 실행 (Act) — 1) preprocess_enabled=True/False 조립 및 resolve_workflow_jobs 빈 맵 반환
    assert cfg.pipeline is not None
    dm_jobs = resolve_workflow_jobs(cfg.pipeline, "gold_dm_prep_on", project_root=tmp_path)
    dm_on = create_pipeline("gold_dm_prep_on", cfg, s3_settings, project_root=tmp_path)
    dm_off = create_pipeline("gold_dm_prep_off", cfg, s3_settings, project_root=tmp_path)

    # 2) 카탈로그 CSV 누락 시 gold_data_mart 설정 오류 전파 및 미지원 워크플로우 유형 차단
    equities_csv.unlink()
    with pytest.raises(ConfigurationError) as exc_missing_csv:
        create_pipeline("gold_dm_prep_on", cfg, s3_settings, project_root=tmp_path)

    unsupported_pipeline = cfg.pipeline.model_copy(
        update={"workflows": {**cfg.pipeline.workflows, "bad_wf": SimpleNamespace(layer="platinum")}}
    )
    unsupported_cfg = cfg.model_copy(update={"pipeline": unsupported_pipeline})
    with pytest.raises(ConfigurationError) as exc_unsupported:
        create_pipeline("bad_wf", unsupported_cfg, s3_settings, project_root=tmp_path)

    # 검증 (Assert)
    assert dm_jobs == {}
    assert isinstance(dm_on, GoldDataMartPipeline)
    assert isinstance(dm_on._preprocessor_service, PreprocessorService)
    assert dm_on._source_raw_cols == {"kis_sp500_daily": frozenset({"trade_date", "close"})}
    assert len(dm_on._catalog_entries) == 1
    assert dm_on._catalog_entries[0]["job_id"] == "kis_sp500_daily_aapl"
    assert set(dm_on._indicators) == {"global_spread", "cross_spread"}
    assert isinstance(dm_on._gold_manifest_store, S3ManifestStore)
    assert (dm_on._gold_manifest_store._bucket_name, dm_on._gold_manifest_store.prefix) == ("g", "gold")
    assert dm_on._partition_cols == ("year", "month")

    assert isinstance(dm_off, GoldDataMartPipeline)
    assert dm_off._preprocessor_service is None

    assert exc_missing_csv.value.error_code == ConfigErrorCode.FILE_NOT_FOUND
    assert exc_unsupported.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert "지원하지 않는 파이프라인 워크플로우 유형" in str(exc_unsupported.value)
