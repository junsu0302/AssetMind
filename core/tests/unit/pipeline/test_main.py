"""src.main 진입점(환경변수 검증 · RANGE 자동 추론 · 화이트리스트 상태 판정 · Bronze 전용 시크릿) 단위 테스트."""

import asyncio
from typing import Any, Self

import pytest

import src.main as main_module
from src.common.dtos import EXTRACT_MODE_RANGE, EXTRACT_MODE_TODAY, ResolvedJobSpec
from src.config.schemas.config import ConfigManager
from src.config.schemas.pipeline import (
    BronzeWorkflowConfig,
    PipelineConfig,
    PreprocessingConfig,
    SchemaPolicyConfig,
    SilverWorkflowConfig,
    SourceCatalogConfig,
    SourceEndpointConfig,
    WorkflowSelectorConfig,
)
from src.config.secrets import S3Settings
from src.exceptions import ConfigErrorCode, ConfigurationError
from src.pipeline.abstract_pipeline import (
    STATUS_EMPTY,
    STATUS_EMPTY_JOBS,
    STATUS_FAIL_LOAD,
    STATUS_SUCCESS,
)


def _make_synthetic_config_manager() -> ConfigManager:
    """실제 configs/*.yaml 없이 src.main 테스트에 사용할 최소 ConfigManager를 생성한다."""
    preprocessing = PreprocessingConfig.model_validate(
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
    pipeline_cfg = PipelineConfig(
        sources={
            "ecos_src": SourceEndpointConfig(
                enabled=True,
                asset_class="macro",
                provider="ECOS",
                schema_id="ecos_s",
                description="test",
                path="/StatisticSearch",
                chunk_size=100,
                base_date="20200101",
                schedule_group="asia",
                catalog=SourceCatalogConfig(
                    file="data/metadata/macro.csv",
                    param_columns={"series_id": "series_id"},
                ),
            )
        },
        schemas={
            "ecos_s": SchemaPolicyConfig(
                provider="ECOS",
                payload_type="dict",
                columns={"TIME": {"name": "trade_date", "type": "date"}},
            )
        },
        preprocessing=preprocessing,
        workflows={
            "bronze_daily_asia": BronzeWorkflowConfig(
                description="b",
                layer="bronze",
                target_dataset="bronze",
                selector=WorkflowSelectorConfig(schedule_group="asia"),
            ),
            "silver_daily_asia": SilverWorkflowConfig(
                description="s",
                layer="silver",
                upstream="bronze_daily_asia",
                source_dataset="bronze",
                target_dataset="silver",
            ),
        },
    )
    return ConfigManager.model_validate(
        {
            "env": "dev",
            "global": {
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
                        },
                    },
                }
            },
            "pipeline": pipeline_cfg.model_dump(),
        }
    )


def test_main_fails_fast_on_invalid_env_and_range_mode_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 무효 env 시나리오 6종(누락·오류 모드·오류 날짜·반쪽 구간·RANGE 날짜 누락·TODAY+구간 충돌)
    bad_env_cases: list[dict[str, str]] = [
        {},
        {"TARGET_TASK": "silver_daily_asia", "EXTRACT_MODE": "INVALID_MODE"},
        {"TARGET_TASK": "silver_daily_asia", "EXECUTION_DATE": "2026-99-99"},
        {"TARGET_TASK": "silver_daily_asia", "START_DATE": "20261101"},
        {"TARGET_TASK": "silver_daily_asia", "EXTRACT_MODE": "RANGE"},
        {
            "TARGET_TASK": "silver_daily_asia",
            "EXTRACT_MODE": "TODAY",
            "START_DATE": "20261101",
            "END_DATE": "20261204",
        },
    ]

    # 실행 (Act) & 검증 (Assert)
    for env_case in bad_env_cases:
        for key in ("TARGET_TASK", "EXTRACT_MODE", "EXECUTION_DATE", "START_DATE", "END_DATE"):
            monkeypatch.delenv(key, raising=False)
        for key, val in env_case.items():
            monkeypatch.setenv(key, val)

        with pytest.raises(ConfigurationError) as exc_info:
            asyncio.run(main_module.main())
        assert exc_info.value.error_code == ConfigErrorCode.INVALID_ENV


def test_main_infers_range_mode_enforces_status_whitelist_and_loads_bronze_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 합성 ConfigManager와 호출 인자를 기록하는 파이프라인 더블
    synthetic_cfg = _make_synthetic_config_manager()
    factory_calls: list[dict[str, Any]] = []
    batch_calls: list[dict[str, Any]] = []

    class _StatusPipeline:
        def __init__(self, status: str) -> None:
            self._status = status

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def run_batch(self, **kwargs: Any) -> dict[str, Any]:
            batch_calls.append(kwargs)
            return {"status": self._status, "error_info": {"message": "synthetic"}}

    def _spy_factory(status: str) -> Any:
        def _create(**kwargs: Any) -> _StatusPipeline:
            factory_calls.append(kwargs)
            return _StatusPipeline(status)

        return _create

    monkeypatch.setattr(main_module, "load_config", lambda **kwargs: synthetic_cfg)
    monkeypatch.setattr(
        main_module,
        "S3Settings",
        lambda: S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk"),
    )
    monkeypatch.setattr(main_module.LogManager, "configure", lambda **kwargs: None)

    # 실행 (Act) — 1) START_DATE+END_DATE 시 RANGE 자동 추론 & 화이트리스트 상태 통과
    monkeypatch.setenv("TARGET_TASK", "silver_daily_asia")
    monkeypatch.setenv("START_DATE", "20261101")
    monkeypatch.setenv("END_DATE", "20261204")
    for ok_status in (STATUS_SUCCESS, STATUS_EMPTY, STATUS_EMPTY_JOBS):
        monkeypatch.setattr(main_module, "create_pipeline", _spy_factory(ok_status))
        asyncio.run(main_module.main())

    # 2) 실패 상태 RuntimeError 차단
    monkeypatch.setattr(main_module, "create_pipeline", _spy_factory(STATUS_FAIL_LOAD))
    with pytest.raises(RuntimeError, match="FAIL_LOAD"):
        asyncio.run(main_module.main())

    # 3) Bronze 공개 공급자(None) 통과 vs 미등록 공급자 ConfigurationError(SECRET_VALIDATION)
    monkeypatch.delenv("START_DATE", raising=False)
    monkeypatch.delenv("END_DATE", raising=False)
    monkeypatch.setenv("TARGET_TASK", "bronze_daily_asia")
    monkeypatch.setenv("EXECUTION_DATE", "20261204")
    public_spec = ResolvedJobSpec(
        job_id="pub_job",
        source_id="pub_src",
        provider="PUBLIC_DEMO",
        schema_id="s",
        path="/",
        tr_id=None,
        domain=None,
        chunk_size=10,
        base_date="20200101",
    )
    monkeypatch.setitem(main_module.PROVIDER_SECRET_MODELS, "PUBLIC_DEMO", None)
    monkeypatch.setattr(main_module, "resolve_workflow_jobs", lambda *a, **kw: {"pub_job": public_spec})
    monkeypatch.setattr(main_module, "create_pipeline", _spy_factory(STATUS_SUCCESS))
    asyncio.run(main_module.main())

    unreg_spec = ResolvedJobSpec(
        job_id="u_job",
        source_id="u_src",
        provider="UNREGISTERED_VENDOR",
        schema_id="s",
        path="/",
        tr_id=None,
        domain=None,
        chunk_size=10,
        base_date="20200101",
    )
    monkeypatch.setattr(main_module, "resolve_workflow_jobs", lambda *a, **kw: {"u_job": unreg_spec})
    with pytest.raises(ConfigurationError) as exc_unreg:
        asyncio.run(main_module.main())

    # 검증 (Assert)
    assert factory_calls[0]["extract_mode"] == EXTRACT_MODE_RANGE
    assert factory_calls[0]["resolved_jobs"] is None
    assert factory_calls[0]["provider_settings"] == {}
    assert batch_calls[0] == {"execution_date": None, "start_date": "20261101", "end_date": "20261204"}

    bronze_call = factory_calls[-1]
    assert bronze_call["extract_mode"] == EXTRACT_MODE_TODAY
    assert bronze_call["resolved_jobs"] == {"pub_job": public_spec}
    assert bronze_call["provider_settings"] == {}
    assert batch_calls[-1] == {"execution_date": "20261204", "start_date": None, "end_date": None}
    assert exc_unreg.value.error_code == ConfigErrorCode.SECRET_VALIDATION


def test_run_workflow_with_injected_config_and_s3_skips_reload_and_returns_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 사전 로드된 config·s3_settings 주입 시 로더·로깅·S3Settings 재호출 차단 검증
    synthetic_cfg = _make_synthetic_config_manager()
    injected_s3 = S3Settings(AWS_ACCESS_KEY_ID="injected-ak", AWS_SECRET_ACCESS_KEY="injected-sk")
    expected_result: dict[str, Any] = {"status": STATUS_SUCCESS, "processed": 3}

    load_config_calls: list[dict[str, Any]] = []
    configure_calls: list[dict[str, Any]] = []
    s3_calls: list[int] = []
    factory_calls: list[dict[str, Any]] = []
    batch_calls: list[dict[str, Any]] = []

    class _RecordingPipeline:
        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def run_batch(self, **kwargs: Any) -> dict[str, Any]:
            batch_calls.append(kwargs)
            return expected_result

    def _spy_factory(**kwargs: Any) -> _RecordingPipeline:
        factory_calls.append(kwargs)
        return _RecordingPipeline()

    monkeypatch.setattr(main_module, "load_config", lambda **kw: load_config_calls.append(kw))
    monkeypatch.setattr(main_module.LogManager, "configure", lambda **kw: configure_calls.append(kw))
    monkeypatch.setattr(main_module, "S3Settings", lambda: s3_calls.append(1))
    monkeypatch.setattr(main_module, "create_pipeline", _spy_factory)

    # 실행 (Act)
    result = asyncio.run(
        main_module.run_workflow(
            "  silver_daily_asia  ",
            execution_date="20261204",
            config=synthetic_cfg,
            s3_settings=injected_s3,
        )
    )

    # 검증 (Assert)
    assert result == expected_result
    assert load_config_calls == []
    assert configure_calls == []
    assert s3_calls == []
    assert len(factory_calls) == 1
    assert factory_calls[0]["workflow_id"] == "silver_daily_asia"
    assert factory_calls[0]["config"] is synthetic_cfg
    assert factory_calls[0]["s3_settings"] is injected_s3
    assert factory_calls[0]["extract_mode"] == EXTRACT_MODE_TODAY
    assert batch_calls == [{"execution_date": "20261204", "start_date": None, "end_date": None}]


def test_run_workflow_loads_defaults_when_uninjected_and_rejects_blank_workflow_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — config=None·s3_settings=None 직접 호출 및 공백 workflow_id Fail-Fast 검증
    synthetic_cfg = _make_synthetic_config_manager()
    fallback_s3 = S3Settings(AWS_ACCESS_KEY_ID="default-ak", AWS_SECRET_ACCESS_KEY="default-sk")
    expected_result: dict[str, Any] = {"status": STATUS_SUCCESS, "processed": 1}

    load_config_calls: list[dict[str, Any]] = []
    configure_calls: list[dict[str, Any]] = []
    s3_calls: list[int] = []
    factory_calls: list[dict[str, Any]] = []
    batch_calls: list[dict[str, Any]] = []

    class _RecordingPipeline:
        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def run_batch(self, **kwargs: Any) -> dict[str, Any]:
            batch_calls.append(kwargs)
            return expected_result

    def _spy_load_config(**kwargs: Any) -> ConfigManager:
        load_config_calls.append(kwargs)
        return synthetic_cfg

    def _spy_s3() -> S3Settings:
        s3_calls.append(1)
        return fallback_s3

    def _spy_factory(**kwargs: Any) -> _RecordingPipeline:
        factory_calls.append(kwargs)
        return _RecordingPipeline()

    monkeypatch.setattr(main_module, "load_config", _spy_load_config)
    monkeypatch.setattr(main_module.LogManager, "configure", lambda **kw: configure_calls.append(kw))
    monkeypatch.setattr(main_module, "S3Settings", _spy_s3)
    monkeypatch.setattr(main_module, "create_pipeline", _spy_factory)

    # 실행 (Act) — 1) 공백 workflow_id Fail-Fast (설정 로드 전 차단)  2) config=None 기본 로드 실행
    with pytest.raises(ConfigurationError) as exc_blank:
        asyncio.run(main_module.run_workflow("   "))
    result = asyncio.run(main_module.run_workflow("silver_daily_asia"))

    # 검증 (Assert)
    assert exc_blank.value.error_code == ConfigErrorCode.INVALID_ENV
    assert exc_blank.value.details["key_name"] == "workflow_id"

    assert result == expected_result
    assert load_config_calls == [{"domains": ["pipeline"]}]
    assert len(configure_calls) == 1
    assert configure_calls[0] == {
        "level": synthetic_cfg.global_config.logging.level,
        "log_dir": synthetic_cfg.global_config.paths.log_dir,
        "filename": synthetic_cfg.global_config.logging.filename,
        "enable_file_handler": synthetic_cfg.global_config.logging.enable_file_handler,
        "console_format": synthetic_cfg.global_config.logging.console_format,
    }
    assert s3_calls == [1]
    assert len(factory_calls) == 1
    assert factory_calls[0]["config"] is synthetic_cfg
    assert factory_calls[0]["s3_settings"] is fallback_s3
    assert factory_calls[0]["extract_mode"] == EXTRACT_MODE_TODAY
    assert batch_calls == [{"execution_date": None, "start_date": None, "end_date": None}]
