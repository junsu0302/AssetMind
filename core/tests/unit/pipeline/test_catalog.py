"""src.pipeline.controls.catalog(정적 카탈로그 전개 · Silver/Gold 스냅샷 조립 · 온라인 S3 발행 · CLI) 단위 테스트."""

from __future__ import annotations

import copy
import csv
import datetime
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from botocore.exceptions import ClientError

import src.pipeline.controls.catalog as catalog_module
from src.builder.feature_store_builder import FEATURE_STORE_TABLE_CROSS_DOMAIN
from src.builder.silver_table_builder import SILVER_DOMAINS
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
from src.config.secrets import S3Settings
from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError, LoaderError, ReaderError
from src.feature.store.cross_domain_features import INVESTOR_FLOW_CUM_SPECS
from src.pipeline.controls.catalog import (
    DATA_MART_CATALOG_TABLES,
    GOLD_CATALOG_SUBKEY,
    SERIES_CATALOG_COLUMNS,
    SILVER_CATALOG_SERIES_SUBKEY,
    SILVER_CATALOG_TABLES_SUBKEY,
    build_data_mart_catalog_snapshot,
    build_gold_catalog_snapshot,
    build_silver_catalog_snapshot,
    collect_static_catalog_entries,
    main,
    publish_gold_catalog,
    publish_silver_catalog,
)

_BASE_HEADER = "job_id,canonical_key,symbol,exchange,schedule_group,enabled,status"
_BASE_ROW = "j1,K1,S1,NYSE,global,true,ACTIVE"
_VALID_TABLES_STUB: dict[str, Any] = {
    "generated_at": "2026-05-15T18:00:00+09:00",
    "layer": "silver",
    "tables": {},
}


class _BadStr:
    """CSV 직렬화 경로에서 TypeError를 유발하기 위한 테스트 전용 객체."""

    def __str__(self) -> str:
        raise TypeError("cannot stringify")


def _make_parquet_bytes(table: pa.Table) -> bytes:
    """실제 PyArrow 테이블을 Parquet 바이트 버퍼로 직렬화한다."""
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _make_client_error(code: str, operation: str) -> ClientError:
    """botocore ClientError 테스트 인스턴스를 생성한다."""
    return ClientError({"Error": {"Code": code, "Message": f"{operation} failed"}}, operation)


def _make_in_memory_s3_client(
    objects: dict[str, bytes],
    *,
    put_records: list[dict[str, str]] | None = None,
    page_size: int = 2,
    list_error: Exception | None = None,
    get_error_keys: dict[str, Exception] | None = None,
    put_error: Exception | None = None,
) -> Any:
    """list_objects_v2 페이지네이터·GET·PUT을 지원하는 경량 인메모리 S3 클라이언트 더블을 생성한다."""
    records = put_records if put_records is not None else []
    failing_gets = get_error_keys or {}

    class _Paginator:
        def paginate(self, *, Bucket: str, Prefix: str) -> list[dict[str, Any]]:
            if list_error is not None:
                raise list_error
            matched = sorted(key for key in objects if key.startswith(Prefix))
            if not matched:
                return [{}]
            return [
                {"Contents": [{"Key": key} for key in matched[idx : idx + page_size]]}
                for idx in range(0, len(matched), page_size)
            ]

    class _InMemoryS3Client:
        def get_paginator(self, operation_name: str) -> _Paginator:
            assert operation_name == "list_objects_v2"
            return _Paginator()

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if Key in failing_gets:
                raise failing_gets[Key]
            if Key not in objects:
                raise _make_client_error("NoSuchKey", "GetObject")
            return {"Body": io.BytesIO(objects[Key])}

        def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
            if put_error is not None:
                raise put_error
            objects[Key] = Body
            records.append({"bucket": Bucket, "key": Key, "content_type": ContentType})

    return _InMemoryS3Client()


def _make_preprocessing_cfg() -> PreprocessingConfig:
    """실제 YAML 없이 사용할 최소 PreprocessingConfig를 생성한다."""
    return PreprocessingConfig.model_validate(
        {
            "gap_thresholds": {"short_ratio": 0.10, "medium_ratio": 0.25},
            "missing_value_diagnosis": {"lookback_window_size": 10, "co_missing_threshold_ratio": 0.95},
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


def _make_source(
    *,
    file: str = "data/metadata/catalog.csv",
    param_columns: dict[str, str] | None = None,
    enabled: bool = True,
    asset_class: str = "macro",
    instrument_type: str | None = None,
    provider: str = "FRED",
    frequency: str = "D",
    release_lag_days: int = 2,
    schedule_group: str | None = "global",
    catalog_overrides: dict[str, Any] | None = None,
) -> SourceEndpointConfig:
    """카탈로그 단위 테스트용 최소 SourceEndpointConfig를 생성한다."""
    catalog_kwargs: dict[str, Any] = {
        "file": file,
        "param_columns": param_columns if param_columns is not None else {"series_id": "symbol"},
    }
    if catalog_overrides:
        catalog_kwargs.update(catalog_overrides)
    return SourceEndpointConfig(
        enabled=enabled,
        asset_class=asset_class,  # type: ignore[arg-type]
        instrument_type=instrument_type,  # type: ignore[arg-type]
        provider=provider,  # type: ignore[arg-type]
        schema_id=f"{provider.lower()}_schema",
        frequency=frequency,  # type: ignore[arg-type]
        description="synthetic source",
        path="/series",
        chunk_size=100,
        base_date="20200101",
        release_lag_days=release_lag_days,
        schedule_group=schedule_group,  # type: ignore[arg-type]
        catalog=SourceCatalogConfig(**catalog_kwargs),
    )


def _make_pipeline_config(
    sources: dict[str, SourceEndpointConfig],
    *,
    indicators: dict[str, DomainIndicatorConfig] | None = None,
    gold_target_subpath: str | None = None,
    data_mart_workflows: Mapping[str, GoldDataMartWorkflowConfig] | None = None,
) -> PipelineConfig:
    """주어진 소스·지표·선택적 Gold/Data Mart 워크플로우로 합성 PipelineConfig를 생성한다."""
    schemas = {
        src.schema_id: SchemaPolicyConfig(
            provider=src.provider,
            payload_type="dict",
            columns={"date": {"name": "trade_date", "type": "date"}},
        )
        for src in sources.values()
    }
    workflows: dict[str, Any] = {
        "bronze_wf": BronzeWorkflowConfig(
            description="b",
            layer="bronze",
            target_dataset="bronze",
            selector=WorkflowSelectorConfig(schedule_group="global"),
        ),
        "silver_wf": SilverWorkflowConfig(
            description="s",
            layer="silver",
            upstream="bronze_wf",
            source_dataset="bronze",
            target_dataset="silver",
        ),
    }
    if gold_target_subpath is not None:
        workflows["gold_wf"] = GoldWorkflowConfig(
            description="g",
            layer="gold",
            upstream="silver_wf",
            source_dataset="silver",
            target_dataset="gold",
            target_subpath=gold_target_subpath,
        )
    if data_mart_workflows:
        workflows.update(data_mart_workflows)
    return PipelineConfig(
        sources=sources,
        schemas=schemas,
        preprocessing=_make_preprocessing_cfg(),
        indicators=indicators or {},
        workflows=workflows,
    )


def _full_catalog_overrides(**extra: Any) -> dict[str, Any]:
    """거래소·마스터·식별자·활성 컬럼을 모두 바인딩한 공용 catalog_overrides 딕셔너리를 반환한다."""
    return {
        "job_id_column": "job_id",
        "canonical_key_column": "canonical_key",
        "schedule_group_column": "schedule_group",
        "enabled_column": "enabled",
        "exchanges_file": "data/metadata/exchanges.csv",
        "exchange_column": "exchange",
        "master_file": "data/metadata/master.csv",
        "master_key_column": "series_id",
        **extra,
    }


def _make_config_manager(
    *,
    pipeline_cfg: PipelineConfig | None = None,
    data_root: str | Path | None = None,
    silver_prefix: str = "silver",
    gold_prefix: str = "gold",
) -> ConfigManager:
    """실제 configs/*.yaml 없이 합성 ConfigManager를 생성한다."""
    global_payload: dict[str, Any] = {
        "storage": {
            "backends": {"s3": {"type": "s3", "region": "ap-northeast-2"}},
            "datasets": {
                "bronze": {"backend": "s3", "bucket_name": "bucket-b", "prefix": "bronze", "format": "json", "compression": "zstd"},
                "silver": {"backend": "s3", "bucket_name": "bucket-s", "prefix": silver_prefix, "format": "parquet", "compression": "snappy"},
                "gold": {"backend": "s3", "bucket_name": "bucket-g", "prefix": gold_prefix, "format": "parquet", "compression": "snappy"},
            },
        },
        "logging": {"enable_file_handler": False},
    }
    if data_root is not None:
        global_payload["paths"] = {"data_root": str(data_root)}
    payload: dict[str, Any] = {"env": "dev", "global": global_payload}
    if pipeline_cfg is not None:
        payload["pipeline"] = pipeline_cfg.model_dump()
    return ConfigManager.model_validate(payload)


def _make_s3_settings() -> S3Settings:
    """테스트용 최소 S3Settings를 생성한다."""
    return S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk")


def _write_csv(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    """부모 디렉토리를 생성하고 CSV 텍스트를 지정 인코딩으로 기록한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)
    return path


def _make_simple_silver_config(tmp_path: Path, csv_text: str = "symbol\nDGS10\n", *, use_job_id: bool = False) -> ConfigManager:
    """Silver 발행 테스트용 최소 CSV와 ConfigManager를 생성한다."""
    data_root = tmp_path / "data"
    _write_csv(data_root / "metadata/catalog.csv", csv_text)
    overrides = {"job_id_column": "job_id"} if use_job_id else None
    pipeline_cfg = _make_pipeline_config({"src": _make_source(catalog_overrides=overrides)})
    return _make_config_manager(pipeline_cfg=pipeline_cfg, data_root=data_root)


def _header_without(col: str) -> str:
    """기본 카탈로그 헤더에서 지정 컬럼 하나를 제거한 1줄 문자열을 반환한다."""
    return ",".join(c for c in _BASE_HEADER.split(",") if c != col) + "\n"


def _prepare_valid_catalog_files(
    root: Path,
    *,
    main_bytes: bytes | None = None,
    main_text: str | None = None,
    exchanges_text: str = "exchange,region\nNYSE,US\n",
    master_text: str = "series_id,name\nK1,Name\n",
    write_main: bool = True,
    include_job_id_col: bool = True,
) -> PipelineConfig:
    """실패 케이스 파라미터 테스트용 기본 카탈로그·거래소·마스터 CSV와 PipelineConfig를 준비한다."""
    _write_csv(root / "data/metadata/exchanges.csv", exchanges_text)
    _write_csv(root / "data/metadata/master.csv", master_text)
    main_path = root / "data/metadata/main.csv"
    if write_main:
        main_path.parent.mkdir(parents=True, exist_ok=True)
        if main_bytes is not None:
            main_path.write_bytes(main_bytes)
        else:
            main_path.write_text(
                main_text if main_text is not None else f"{_BASE_HEADER}\n{_BASE_ROW}\n",
                encoding="utf-8",
            )
    overrides = _full_catalog_overrides(filter={"status": "ACTIVE"})
    if not include_job_id_col:
        overrides.pop("job_id_column")
    return _make_pipeline_config(
        {"src": _make_source(file="data/metadata/main.csv", schedule_group=None, catalog_overrides=overrides)}
    )


def _make_bad_snapshot(kind: str) -> tuple[dict[str, Any], pd.DataFrame]:
    """직렬화 오류 테스트용 스냅샷 튜플을 생성한다."""
    valid_df = pd.DataFrame(columns=list(SERIES_CATALOG_COLUMNS))
    if kind == "csv_unicode_value_error":
        return _VALID_TABLES_STUB, pd.DataFrame([{"job_id": "\ud800"}])
    if kind == "csv_type_error":
        return _VALID_TABLES_STUB, pd.DataFrame([{"job_id": _BadStr()}])
    return {"generated_at": "2026-05-15", "layer": "silver", "tables": {"bad": float("nan")}}, valid_df


_MALFORMED_CSV_CASES: list[tuple[str, dict[str, Any], ConfigErrorCode, str | None]] = [
    ("empty_zero_bytes", {"main_bytes": b""}, ConfigErrorCode.SCHEMA_VALIDATION, None),
    ("missing_enabled_col", {"main_text": _header_without("enabled")}, ConfigErrorCode.SCHEMA_VALIDATION, "enabled"),
    ("missing_exchange_col", {"main_text": _header_without("exchange")}, ConfigErrorCode.SCHEMA_VALIDATION, "exchange"),
    ("missing_filter_col", {"main_text": _header_without("status")}, ConfigErrorCode.SCHEMA_VALIDATION, "status"),
    (
        "missing_fallback_id_source_col",
        {"main_text": "canonical_key,exchange,schedule_group,enabled,status\n", "include_job_id_col": False},
        ConfigErrorCode.SCHEMA_VALIDATION,
        "symbol",
    ),
    ("missing_exchange_lookup_key", {"exchanges_text": "code,region\nNYSE,US\n"}, ConfigErrorCode.SCHEMA_VALIDATION, "exchange"),
    ("missing_master_lookup_key", {"master_text": "canonical_key,name\nK1,Name\n"}, ConfigErrorCode.SCHEMA_VALIDATION, "series_id"),
    ("extra_column_row", {"main_text": f"{_BASE_HEADER}\n{_BASE_ROW},EXTRA\n"}, ConfigErrorCode.SCHEMA_VALIDATION, None),
    ("short_column_row", {"main_text": f"{_BASE_HEADER}\nj1,K1,S1,NYSE,global,true\n"}, ConfigErrorCode.SCHEMA_VALIDATION, None),
    ("unknown_exchange_code", {"main_text": f"{_BASE_HEADER}\nj1,K1,S1,UNKNOWN,global,true,ACTIVE\n"}, ConfigErrorCode.SCHEMA_VALIDATION, "exchange"),
    ("empty_job_id_value", {"main_text": f"{_BASE_HEADER}\n ,K1,S1,NYSE,global,true,ACTIVE\n"}, ConfigErrorCode.SCHEMA_VALIDATION, "job_id"),
    ("missing_file", {"write_main": False}, ConfigErrorCode.FILE_NOT_FOUND, None),
    ("invalid_utf8", {"main_bytes": b"\xff\xfe"}, ConfigErrorCode.YAML_LOAD_ERROR, None),
]


def test_collect_static_catalog_entries_expands_bom_joins_filters_and_fallbacks(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — BOM CSV, 공백 셀(비덮어쓰기), 마스터·거래소 조인, 문자열/리스트 필터, 캐시 공유 소스
    project_root = tmp_path / "repo"
    project_root.mkdir()
    data_root = tmp_path / "ext_data"
    _write_csv(
        data_root / "metadata/exchanges.csv",
        "exchange,region,tier\nNYSE,US,ex_tier\nKRX,KR,ex_tier\nLSE,EU,ex_tier\n",
    )
    _write_csv(
        data_root / "metadata/master.csv",
        "series_id,name,units,seasonal_adjustment\n"
        " US10Y , Master 10Y , Percent , NSA \n"
        "US2Y,,Percent,\n"
        ",Blank Key Ignored,NA,NA\n",
    )
    _write_csv(
        data_root / "metadata/main.csv",
        f"{_BASE_HEADER},release_lag_days,tier,name,units\n"
        " job_a , US10Y , DGS10 , NYSE , global , false , ACTIVE , 5 , , Row Name , Row Unit \n"
        "job_b,US2Y,DGS2,KRX,asia,YES,ACTIVE,0,core,Row 2Y,Row Unit\n"
        "job_c,UNMATCHED,UNK,NYSE,global,maybe,WATCH,,satellite,,\n"
        "job_blank,,BLK,NYSE,global,true,ACTIVE,,,,\n"
        "job_skip_base,US10Y,SKIP1,UNREG,global,true,INACTIVE,1,core,Skip,\n"
        "job_skip_join,US10Y,SKIP2,LSE,global,true,ACTIVE,1,core,Skip,\n",
        encoding="utf-8-sig",
    )
    pipeline_cfg = _make_pipeline_config(
        {
            "src_us": _make_source(
                file="data/metadata/main.csv",
                asset_class="market",
                instrument_type="index",
                provider="KIS",
                release_lag_days=2,
                schedule_group=None,
                catalog_overrides=_full_catalog_overrides(filter={"status": ["ACTIVE", "WATCH"], "region": "US"}),
            ),
            "src_kr": _make_source(
                file="data/metadata/main.csv",
                asset_class="macro",
                provider="FRED",
                release_lag_days=2,
                schedule_group=None,
                catalog_overrides=_full_catalog_overrides(filter={"status": "ACTIVE", "region": "KR"}),
            ),
        }
    )

    # 실행 (Act)
    entries = collect_static_catalog_entries(pipeline_cfg, project_root=project_root, data_root=data_root)

    # 검증 (Assert) — 트리밍·마스터 우선·행 폴백·거래소 2차 필터·미등록 enabled 토큰
    by_id = {entry["job_id"]: entry for entry in entries}
    assert [entry["job_id"] for entry in entries] == ["job_a", "job_b", "job_blank", "job_c"]
    assert "job_skip_base" not in by_id and "job_skip_join" not in by_id
    # 비덮어쓰기 job_a: 앞뒤 공백 트리밍 및 비공백 마스터가 비공백 행 값 우선, 원본 빈 tier가 거래소 tier 우선
    assert (by_id["job_a"]["canonical_key"], by_id["job_a"]["release_lag_days"], by_id["job_a"]["tier"]) == ("US10Y", 5, "")
    assert (by_id["job_a"]["name"], by_id["job_a"]["units"], by_id["job_a"]["seasonal_adjustment"]) == ("Master 10Y", "Percent", "NSA")
    assert (by_id["job_a"]["domain"], by_id["job_a"]["provider"], by_id["job_a"]["frequency"]) == ("market", "KIS", "D")
    assert by_id["job_a"]["is_active"] is False
    assert by_id["job_a"]["schedule_group"] == "global"
    # job_b: lag="0" 오버라이드, 마스터 빈 name은 행 값 폴백, 원본 tier가 거래소 tier 우선
    assert (by_id["job_b"]["is_active"], by_id["job_b"]["release_lag_days"], by_id["job_b"]["tier"]) == (True, 0, "core")
    assert (by_id["job_b"]["name"], by_id["job_b"]["units"], by_id["job_b"]["seasonal_adjustment"]) == ("Row 2Y", "Percent", "")
    assert by_id["job_b"]["schedule_group"] == "asia"
    assert by_id["job_b"]["instrument_type"] == ""
    # job_blank: 빈 canonical_key는 master.csv의 빈 키 행(",Blank Key Ignored,NA,NA")에 매칭되지 않음
    assert (by_id["job_blank"]["canonical_key"], by_id["job_blank"]["name"], by_id["job_blank"]["units"], by_id["job_blank"]["seasonal_adjustment"]) == ("", "", "", "")
    # job_c: 미등록 enabled("maybe")->False, 빈 lag->소스 기본값(2), 미매칭 마스터->""
    assert (by_id["job_c"]["is_active"], by_id["job_c"]["release_lag_days"], by_id["job_c"]["instrument_type"]) == (False, 2, "index")
    assert (by_id["job_c"]["name"], by_id["job_c"]["units"], by_id["job_c"]["seasonal_adjustment"]) == ("", "", "")


def test_collect_static_catalog_entries_deduplicates_job_ids_and_derives_default_ids(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 중복 job_id 4조합, 절대/비-data 상대 경로, ticker vs param_columns 폴백, 비활성 소스
    project_root = tmp_path / "repo"
    data_root = tmp_path / "ext_data"
    _write_csv(
        data_root / "metadata/first.csv",
        "job_id,symbol,enabled,tier\n"
        "job_a,S1,false,first_inactive\n"
        "job_b,S2,true,first_active\n"
        "job_c,S3,false,first_inactive\n",
    )
    _write_csv(
        project_root / "extra/second.csv",
        "job_id,symbol,enabled,tier\n"
        "job_a,S1,true,promoted\n"
        "job_b,S2,true,ignored_active\n"
        "job_b,S2,false,ignored_demote\n"
        "job_c,S3,false,ignored_inactive\n",
    )
    abs_csv = _write_csv(tmp_path / "abs/equities.csv", "ticker,code\nAAPL,001\n")
    _write_csv(project_root / "extra/param_only.csv", "vendor_code,quote\nBTC-KRW,KRW\nETH-USD,USD\n")
    pipeline_cfg = _make_pipeline_config(
        {
            "src_first": _make_source(
                file="data/metadata/first.csv",
                catalog_overrides={"job_id_column": "job_id", "enabled_column": "enabled"},
            ),
            "src_second": _make_source(
                file="extra/second.csv",
                catalog_overrides={"job_id_column": "job_id", "enabled_column": "enabled"},
            ),
            "src_disabled": _make_source(
                file=str(abs_csv),
                param_columns={"symb": "code"},
                enabled=False,
                asset_class="equity",
                provider="KIS",
                release_lag_days=3,
            ),
            "src_param": _make_source(
                file="extra/param_only.csv",
                param_columns={"market": "vendor_code"},
                asset_class="crypto",
                provider="UPBIT",
                release_lag_days=1,
                schedule_group="crypto",
                catalog_overrides={"filter": {"quote": "KRW"}},
            ),
        }
    )

    # 실행 (Act)
    entries = collect_static_catalog_entries(pipeline_cfg, project_root=project_root, data_root=data_root)

    # 검증 (Assert) — 활성 우선·최초 유지 병합, ticker 우선(code 무시), 비활성 소스 및 누락 컬럼 폴백
    by_id = {entry["job_id"]: entry for entry in entries}
    assert [entry["job_id"] for entry in entries] == [
        "job_a",
        "job_b",
        "job_c",
        "src_disabled_aapl",
        "src_param_btc-krw",
    ]
    assert (by_id["job_a"]["is_active"], by_id["job_a"]["source_id"], by_id["job_a"]["tier"]) == (True, "src_second", "promoted")
    assert (by_id["job_b"]["is_active"], by_id["job_b"]["source_id"], by_id["job_b"]["tier"]) == (True, "src_first", "first_active")
    assert (by_id["job_c"]["is_active"], by_id["job_c"]["source_id"], by_id["job_c"]["tier"]) == (False, "src_first", "first_inactive")
    assert (by_id["src_disabled_aapl"]["is_active"], by_id["src_disabled_aapl"]["release_lag_days"], by_id["src_disabled_aapl"]["tier"]) == (False, 3, "")
    assert by_id["src_param_btc-krw"]["canonical_key"] == "BTC-KRW"
    assert by_id["src_param_btc-krw"]["is_active"] is True
    assert by_id["src_param_btc-krw"]["schedule_group"] == "crypto"


def test_collect_static_catalog_entries_returns_empty_for_valid_header_only_csv(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — 유효 헤더만 존재하는 카탈로그·거래소·마스터 CSV와 상대 data_root
    rel_data = tmp_path / "custom_data"
    _write_csv(rel_data / "metadata/items.csv", f"{_BASE_HEADER}\n")
    _write_csv(rel_data / "metadata/exchanges.csv", "exchange,region\n")
    _write_csv(rel_data / "metadata/master.csv", "series_id,name\n")
    pipeline_cfg = _make_pipeline_config(
        {
            "empty_src": _make_source(
                file="data/metadata/items.csv",
                schedule_group=None,
                catalog_overrides=_full_catalog_overrides(filter={"status": "ACTIVE"}),
            )
        }
    )

    # 실행 (Act)
    entries = collect_static_catalog_entries(pipeline_cfg, project_root=tmp_path, data_root="custom_data")

    # 검증 (Assert)
    assert entries == []


@pytest.mark.parametrize(
    ("case_name", "setup_kwargs", "expected_code", "expected_key"),
    _MALFORMED_CSV_CASES,
    ids=[case[0] for case in _MALFORMED_CSV_CASES],
)
def test_collect_static_catalog_entries_fails_fast_on_malformed_csv_and_missing_headers(
    tmp_path: Path,
    case_name: str,
    setup_kwargs: dict[str, Any],
    expected_code: ConfigErrorCode,
    expected_key: str | None,
) -> None:
    # 준비 (Arrange) — 개별 CSV 스키마·파일·인코딩 결함 시나리오 구성
    pipeline_cfg = _prepare_valid_catalog_files(tmp_path, **setup_kwargs)

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        collect_static_catalog_entries(pipeline_cfg, project_root=tmp_path)

    # 검증 (Assert)
    assert exc_info.value.error_code == expected_code, case_name
    if expected_key is not None:
        assert exc_info.value.details.get("key_name") == expected_key, case_name


@pytest.mark.parametrize("bad_lag", ["-1", "abc"])
def test_collect_static_catalog_entries_rejects_invalid_release_lag_days(
    tmp_path: Path, bad_lag: str
) -> None:
    # 준비 (Arrange) — 음수·비정수 문자열 release_lag_days 포함 CSV
    _write_csv(tmp_path / "data/metadata/lag.csv", f"symbol,release_lag_days\nDGS10,{bad_lag}\n")
    pipeline_cfg = _make_pipeline_config({"src": _make_source(file="data/metadata/lag.csv")})

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        collect_static_catalog_entries(pipeline_cfg, project_root=tmp_path)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_info.value.details.get("key_name") == "release_lag_days"


def test_collect_static_catalog_entries_rejects_invalid_or_missing_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 준비 (Arrange) — 미존재 project_root와 find_project_root() None 반환 상황
    pipeline_cfg = _make_pipeline_config({"src": _make_source()})
    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.setattr(catalog_module, "find_project_root", lambda: None)

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_explicit:
        collect_static_catalog_entries(pipeline_cfg, project_root=missing_dir)
    with pytest.raises(ConfigurationError) as exc_auto:
        collect_static_catalog_entries(pipeline_cfg, project_root=None)

    # 검증 (Assert)
    assert exc_explicit.value.error_code == ConfigErrorCode.INVALID_CONFIG_DIR
    assert exc_auto.value.error_code == ConfigErrorCode.PROJECT_ROOT_NOT_FOUND


def test_build_silver_catalog_snapshot_merges_orphans_null_rates_and_preserves_inputs() -> None:
    # 준비 (Arrange) — 고아·도메인 폴백·비문자열 키·혼합 null_rate·명시 series_count=0·빈 문자열 lag 입력
    table_summaries: dict[str, dict[str, Any]] = {
        "custom_extra": {"columns": {"k": "string"}, "row_count": 0, "file_count": 0},
        "market": {
            "columns": {"close": "float"},
            "row_count": 3,
            "series_count": 0,
            "min_trade_date": "2026-05-01",
            "max_trade_date": "2026-05-03",
            "invalid_quality_rows": 1,
            "file_count": 1,
        },
        "macro": {
            "columns": {"value": "float"},
            "row_count": 2,
            "min_trade_date": "2026-05-01",
            "max_trade_date": "2026-05-02",
            "invalid_quality_rows": 0,
            "file_count": 1,
        },
    }
    series_summaries: dict[Any, dict[str, Any]] = {
        123: {"domain": "macro", "row_count": 2, "null_count": 0, "invalid_quality_rows": 0, "min_trade_date": "2026-05-01", "max_trade_date": "2026-05-02"},
        "z_orphan": {"domain": "market", "row_count": 3, "null_count": 1, "invalid_quality_rows": 1, "min_trade_date": "2026-05-01", "max_trade_date": "2026-05-03"},
        "b_blank_domain": {"domain": "macro", "row_count": 1, "null_count": 0},
        "c_none_domain": {"domain": "market", "row_count": 0, "null_count": 0},
    }
    catalog_entries = [
        {"job_id": "a_zero", "domain": "macro", "is_active": False, "release_lag_days": 9},
        {"job_id": "a_zero", "domain": "macro", "is_active": True, "release_lag_days": "4"},
        {"job_id": "b_blank_domain", "domain": "", "is_active": True, "release_lag_days": None},
        {"job_id": "c_none_domain", "domain": None, "is_active": True, "release_lag_days": ""},
    ]
    orig_tables = copy.deepcopy(table_summaries)
    orig_series = copy.deepcopy(series_summaries)
    orig_entries = copy.deepcopy(catalog_entries)

    # 실행 (Act)
    tables_payload, series_df = build_silver_catalog_snapshot(
        table_summaries, series_summaries, catalog_entries, generated_at="2026-05-15T18:00:00+09:00"
    )

    # 검증 (Assert) — 정렬·고아·폴백·손계산 null_rate·명시 series_count 우선·원본 불변
    rows_by_id = {row["job_id"]: row for row in series_df.to_dict(orient="records")}
    assert (tables_payload["layer"], tables_payload["generated_at"]) == ("silver", "2026-05-15T18:00:00+09:00")
    assert list(tables_payload["tables"].keys()) == ["macro", "market", "custom_extra"]
    assert tables_payload["tables"]["macro"]["primary_key"] == ["job_id", "trade_date"]
    assert tables_payload["tables"]["macro"]["series_count"] == 2
    assert tables_payload["tables"]["market"]["series_count"] == 0
    assert list(series_df.columns) == list(SERIES_CATALOG_COLUMNS)
    assert list(series_df["job_id"]) == ["123", "a_zero", "b_blank_domain", "c_none_domain", "z_orphan"]
    assert (rows_by_id["z_orphan"]["is_active"], rows_by_id["z_orphan"]["name"], rows_by_id["z_orphan"]["domain"]) == (False, "", "market")
    assert rows_by_id["z_orphan"]["null_rate"] == pytest.approx(0.333333, abs=1e-12)
    assert rows_by_id["123"]["null_rate"] == pytest.approx(0.0, abs=1e-12)
    assert pd.isna(rows_by_id["a_zero"]["null_rate"]) and pd.isna(rows_by_id["c_none_domain"]["null_rate"])
    assert (rows_by_id["a_zero"]["is_active"], rows_by_id["a_zero"]["release_lag_days"]) == (True, 4)
    assert (rows_by_id["b_blank_domain"]["domain"], rows_by_id["b_blank_domain"]["release_lag_days"]) == ("macro", 0)
    assert (rows_by_id["c_none_domain"]["domain"], rows_by_id["c_none_domain"]["release_lag_days"]) == ("market", 0)
    tables_payload["tables"]["macro"]["columns"]["mutated"] = "int64"
    assert (table_summaries, series_summaries, catalog_entries) == (orig_tables, orig_series, orig_entries)


def test_build_silver_catalog_snapshot_all_zero_rows_and_empty_inputs() -> None:
    # 준비 (Arrange) — 전량 0행 스냅샷과 완전 빈 스냅샷 입력
    zero_entries = [{"job_id": "j_empty", "domain": "macro", "is_active": True}]

    # 실행 (Act)
    _, zero_df = build_silver_catalog_snapshot({}, {}, zero_entries, generated_at="2026-05-15T18:00:00+09:00")
    empty_payload, empty_df = build_silver_catalog_snapshot({}, {}, [], generated_at="2026-05-15T18:00:00+09:00")

    # 검증 (Assert)
    assert zero_df.loc[0, "null_rate"] is None
    assert empty_payload["tables"] == {}
    assert empty_df.empty
    assert list(empty_df.columns) == list(SERIES_CATALOG_COLUMNS)


def test_build_gold_catalog_snapshot_sets_primary_keys_and_cross_domain_features() -> None:
    # 준비 (Arrange) — 도메인·cross_domain·추가 테이블 및 선언 지표 2종(동일 좌/우항 포함)
    table_summaries = {
        "zz_extra": {"columns": {"x": "double"}, "row_count": 1, "entity_count": 1, "file_count": 1},
        FEATURE_STORE_TABLE_CROSS_DOMAIN: {
            "columns": {"feature_id": "string", "trade_date": "date32[day]"},
            "row_count": 5,
            "entity_count": 2,
            "file_count": 1,
        },
        "market": {"columns": {"job_id": "string"}, "row_count": 4, "entity_count": 2, "file_count": 1},
        "macro": {"columns": {}, "row_count": 0, "entity_count": 0, "file_count": 0},
    }
    indicators = {
        "z_spread": DomainIndicatorConfig(
            description="금리차", category="yield_spread", operation="spread",
            left_job="j_10y", left_col="value", right_job="j_2y", right_col="value",
        ),
        "a_range": DomainIndicatorConfig(
            description="일중 변동폭", category="volatility", operation="intraday_range",
            left_job="j_kospi", left_col="high", right_job="j_kospi", right_col="low", denom_col="open",
        ),
    }

    # 실행 (Act)
    snapshot = build_gold_catalog_snapshot(
        table_summaries, indicators, generated_at="2026-05-15T18:00:00+09:00", target_subpath="/custom/store/"
    )
    builtin_only = build_gold_catalog_snapshot({}, None, generated_at="2026-05-15T18:00:00+09:00")

    # 검증 (Assert) — PK, 계약 외 expected_columns 미포함(키 집합 일치), 선언+내장 8종, 차감 방향 설명
    assert (snapshot["layer"], snapshot["target_subpath"]) == ("gold", "custom/store")
    assert list(snapshot["tables"].keys()) == ["macro", "market", FEATURE_STORE_TABLE_CROSS_DOMAIN, "zz_extra"]
    assert snapshot["tables"][FEATURE_STORE_TABLE_CROSS_DOMAIN]["primary_key"] == ["feature_id", "trade_date"]
    for name in ("macro", "market", "zz_extra"):
        assert snapshot["tables"][name]["primary_key"] == ["job_id", "trade_date"]
    expected_table_keys = {
        "primary_key",
        "columns",
        "column_roles",
        "row_count",
        "entity_count",
        "min_trade_date",
        "max_trade_date",
        "file_count",
    }
    for meta in snapshot["tables"].values():
        assert set(meta.keys()) == expected_table_keys
    assert snapshot["tables"][FEATURE_STORE_TABLE_CROSS_DOMAIN]["columns"] == {
        "feature_id": "string",
        "trade_date": "date32[day]",
    }
    snapshot["tables"][FEATURE_STORE_TABLE_CROSS_DOMAIN]["columns"]["injected"] = "int64"
    assert "injected" not in table_summaries[FEATURE_STORE_TABLE_CROSS_DOMAIN]["columns"]

    features = snapshot["cross_domain_features"]
    assert len(features) == 2 + 20
    assert [f["feature_id"] for f in features[:2]] == ["a_range", "z_spread"]
    assert all(f["source"] == "indicators.yaml" for f in features[:2])
    assert (features[0]["inputs"], features[1]["inputs"]) == (["j_kospi"], ["j_10y", "j_2y"])
    builtin_features = builtin_only["cross_domain_features"]
    assert len(builtin_features) == 20
    assert {f["feature_id"] for f in builtin_features if f["source"] == "builtin_cross_domain"} == {
        "us_yield_spread_change_20d",
        "korea_us_rate_diff_momentum_20d",
        "nasdaq_kospi_lag_return_1d",
        "btc_nasdaq_correlation_20d",
    }
    assert sum(1 for f in builtin_features if f["source"] == "builtin_investor_flow") == 12
    assert {f["feature_id"] for f in builtin_features if f["source"] == "builtin_calendar"} == {
        "month_sin",
        "month_cos",
        "is_month_end",
        "is_quarter_end",
    }
    lag_desc = next(f["description"] for f in features if f["feature_id"] == "nasdaq_kospi_lag_return_1d")
    assert lag_desc.index("NASDAQ") < lag_desc.index("-") < lag_desc.index("KOSPI")


def test_publish_silver_catalog_paginates_filters_paths_and_guards_null_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 준비 (Arrange) — 다중 페이지(page_size=1), 제외·인접 경로, pa.null() 비덮어쓰기·업그레이드 Parquet
    config = _make_simple_silver_config(tmp_path)
    macro_typed = pa.table(
        {
            "trade_date": pa.array([datetime.date(2026, 5, 5)], type=pa.date32()),
            "job_id": pa.array(["m1"], type=pa.string()),
            "value": pa.array([1.5], type=pa.float32()),
            "optional_col": pa.array([None], type=pa.null()),
            "only_null": pa.array([None], type=pa.null()),
        }
    )
    macro_null_after = pa.table(
        {
            "trade_date": pa.array([None], type=pa.null()),
            "job_id": pa.array(["m1"], type=pa.string()),
            "value": pa.array([None], type=pa.null()),
            "optional_col": pa.array([2.5], type=pa.float32()),
        }
    )
    objects: dict[str, bytes] = {
        "silver/macro/a_typed.parquet": _make_parquet_bytes(macro_typed),
        "silver/macro/b_null.parquet": _make_parquet_bytes(macro_null_after),
        "silver/macro/_manifests/skip.parquet": b"ignored",
        "silver/macro/_catalog/skip.parquet": b"ignored",
        "silver/macro/notes.json": b"{}",
        "silver/macro_extra/adjacent.parquet": b"ignored",
        "silver/_catalog/stale.parquet": b"ignored",
    }
    put_records: list[dict[str, str]] = []
    client = _make_in_memory_s3_client(objects, put_records=put_records, page_size=1)
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: client)

    # 실행 (Act)
    result = publish_silver_catalog(config, _make_s3_settings(), project_root=tmp_path)

    # 검증 (Assert) — 발행 키·ContentType·PUT 순서·seen_job_ids 미노출·스키마 null 가드
    expected_tables_key = f"silver/{SILVER_CATALOG_TABLES_SUBKEY}"
    expected_series_key = f"silver/{SILVER_CATALOG_SERIES_SUBKEY}"
    assert result == {"tables_key": expected_tables_key, "series_key": expected_series_key}
    assert [(r["key"], r["content_type"]) for r in put_records] == [
        (expected_tables_key, "application/json"),
        (expected_series_key, "text/csv; charset=utf-8"),
    ]
    tables_payload = json.loads(objects[expected_tables_key].decode("utf-8"))
    assert "seen_job_ids" not in tables_payload
    assert tuple(tables_payload["tables"].keys()) == SILVER_DOMAINS
    assert all("seen_job_ids" not in meta for meta in tables_payload["tables"].values())
    macro_tbl = tables_payload["tables"]["macro"]
    assert (macro_tbl["row_count"], macro_tbl["file_count"], macro_tbl["series_count"]) == (2, 2, 1)
    assert (macro_tbl["min_trade_date"], macro_tbl["max_trade_date"]) == ("2026-05-05", "2026-05-05")
    assert macro_tbl["columns"]["trade_date"] == "date32[day]"
    assert macro_tbl["columns"]["value"] == "float"
    assert macro_tbl["columns"]["optional_col"] == "float"
    assert macro_tbl["columns"]["only_null"] == "null"
    header = next(csv.reader(io.StringIO(objects[expected_series_key].decode("utf-8"))))
    assert header == list(SERIES_CATALOG_COLUMNS)


def test_publish_silver_catalog_aggregates_dictionary_index_and_kst_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 준비 (Arrange) — 사전 인코딩(미사용 카테고리), nullable bool, MultiIndex 보존, UTC->KST 분리 job_id
    config = _make_simple_silver_config(tmp_path, "job_id,symbol\nmacro_1,DGS10\nmacro_unloaded,UNL\n", use_job_id=True)
    macro_f1 = pa.table(
        {
            "trade_date": pa.array(
                [datetime.date(2026, 5, 10), datetime.date(2026, 5, 12), datetime.date(2026, 5, 11)],
                type=pa.date32(),
            ),
            "job_id": pa.DictionaryArray.from_arrays(
                pa.array([0, 0, 1], type=pa.int8()),
                pa.array(["macro_1", "macro_2", "unused_cat"]),
            ),
            "value": pa.array([1.0, None, 2.0], type=pa.float32()),
            "is_quality_valid": pa.array([True, False, None], type=pa.bool_()),
        }
    )
    indexed_df = pd.DataFrame(
        {"value": [9.0]},
        index=pd.MultiIndex.from_tuples([("macro_2", datetime.date(2026, 5, 1))], names=["job_id", "trade_date"]),
        dtype="float32",
    )
    macro_f2_indexed = pa.Table.from_pandas(indexed_df, preserve_index=True)
    macro_f3_utc = pa.table(
        {
            "trade_date": pa.array(
                [
                    datetime.datetime(2026, 5, 14, 0, 0, 0, tzinfo=datetime.timezone.utc),
                    datetime.datetime(2026, 5, 15, 14, 59, 59, tzinfo=datetime.timezone.utc),
                    datetime.datetime(2026, 5, 15, 15, 0, 0, tzinfo=datetime.timezone.utc),
                ],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "job_id": pa.array(["macro_1", "utc_before_kst_midnight", "utc_at_kst_midnight"], type=pa.string()),
            "value": pa.array([3.0, 4.0, 5.0], type=pa.float32()),
            "is_quality_valid": pa.array([True, True, True], type=pa.bool_()),
        }
    )
    objects = {
        "silver/macro/a.parquet": _make_parquet_bytes(macro_f1),
        "silver/macro/b.parquet": _make_parquet_bytes(macro_f2_indexed),
        "silver/macro/c.parquet": _make_parquet_bytes(macro_f3_utc),
    }
    client = _make_in_memory_s3_client(objects)
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: client)

    # 실행 (Act)
    result = publish_silver_catalog(config, _make_s3_settings(), project_root=tmp_path)

    # 검증 (Assert) — 다중 파일 머지, 미사용 카테고리 제외, 인덱스 보존, UTC->KST 하한/상한 독립 단언
    tables_payload = json.loads(objects[result["tables_key"]].decode("utf-8"))
    macro_tbl = tables_payload["tables"]["macro"]
    assert (macro_tbl["row_count"], macro_tbl["file_count"], macro_tbl["series_count"], macro_tbl["invalid_quality_rows"]) == (7, 3, 4, 2)
    assert (macro_tbl["min_trade_date"], macro_tbl["max_trade_date"]) == ("2026-05-01", "2026-05-16")
    by_id = {row["job_id"]: row for row in csv.DictReader(io.StringIO(objects[result["series_key"]].decode("utf-8")))}
    assert "unused_cat" not in by_id
    # macro_1: f1(2행, null 1, invalid 1) + f3(1행, null 0) -> null_rate = 1/3 = 0.333333, max 2026-05-12 -> 2026-05-14
    assert (by_id["macro_1"]["row_count"], by_id["macro_1"]["invalid_quality_rows"]) == ("3", "1")
    assert float(by_id["macro_1"]["null_rate"]) == pytest.approx(0.333333, abs=1e-12)
    assert (by_id["macro_1"]["min_trade_date"], by_id["macro_1"]["max_trade_date"]) == ("2026-05-10", "2026-05-14")
    # macro_2: f1(1행, 2026-05-11, is_quality_valid=None -> invalid 1) + f2_indexed(1행, 2026-05-01, is_quality_valid 부재 -> valid)
    assert (by_id["macro_2"]["row_count"], by_id["macro_2"]["invalid_quality_rows"]) == ("2", "1")
    assert (by_id["macro_2"]["min_trade_date"], by_id["macro_2"]["max_trade_date"]) == ("2026-05-01", "2026-05-11")
    assert float(by_id["macro_2"]["null_rate"]) == pytest.approx(0.0, abs=1e-12)
    assert by_id["macro_unloaded"]["null_rate"] == ""
    assert (by_id["utc_before_kst_midnight"]["min_trade_date"], by_id["utc_before_kst_midnight"]["max_trade_date"]) == ("2026-05-15", "2026-05-15")
    assert (by_id["utc_at_kst_midnight"]["min_trade_date"], by_id["utc_at_kst_midnight"]["max_trade_date"]) == ("2026-05-16", "2026-05-16")


def test_publish_silver_catalog_handles_market_close_zero_row_and_missing_core_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 준비 (Arrange) — market close 지표·0행·무핵심컬럼 Parquet 및 crypto job_id/날짜 누락·공백 job_id Parquet
    config = _make_simple_silver_config(tmp_path)
    objects = {
        "silver/market/a.parquet": _make_parquet_bytes(
            pa.table(
                {
                    "trade_date": pa.array([datetime.date(2026, 5, 5), datetime.date(2026, 5, 6), datetime.date(2026, 5, 7)], type=pa.date32()),
                    "job_id": pa.array(["mkt_1", "mkt_1", "mkt_1"]),
                    "close": pa.array([100.0, None, None], type=pa.float32()),
                }
            )
        ),
        "silver/market/b_zero.parquet": _make_parquet_bytes(
            pa.table({"trade_date": pa.array([], type=pa.date32()), "job_id": pa.array([], type=pa.string()), "close": pa.array([], type=pa.float32())})
        ),
        "silver/market/c_nocore.parquet": _make_parquet_bytes(pa.table({"extra_note": pa.array(["a", "b"])})),
        "silver/crypto/a_nojob.parquet": _make_parquet_bytes(pa.table({"is_quality_valid": pa.array([True, False], type=pa.bool_())})),
        "silver/crypto/b_min.parquet": _make_parquet_bytes(pa.table({"job_id": pa.array(["   ", None, "btc_1"], type=pa.string())})),
    }
    client = _make_in_memory_s3_client(objects)
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: client)

    # 실행 (Act)
    result = publish_silver_catalog(config, _make_s3_settings(), project_root=tmp_path)

    # 검증 (Assert)
    tables_payload = json.loads(objects[result["tables_key"]].decode("utf-8"))
    market_tbl = tables_payload["tables"]["market"]
    crypto_tbl = tables_payload["tables"]["crypto"]
    assert (market_tbl["row_count"], market_tbl["file_count"], market_tbl["series_count"]) == (5, 3, 1)
    assert market_tbl["columns"]["extra_note"] == "string"
    assert (crypto_tbl["row_count"], crypto_tbl["file_count"], crypto_tbl["series_count"], crypto_tbl["invalid_quality_rows"]) == (5, 2, 1, 1)
    by_id = {row["job_id"]: row for row in csv.DictReader(io.StringIO(objects[result["series_key"]].decode("utf-8")))}
    assert "None" not in by_id and "" not in by_id
    assert float(by_id["mkt_1"]["null_rate"]) == pytest.approx(0.666667, abs=1e-12)
    assert (by_id["btc_1"]["min_trade_date"], by_id["btc_1"]["max_trade_date"], by_id["btc_1"]["invalid_quality_rows"]) == ("", "", "0")
    assert float(by_id["btc_1"]["null_rate"]) == pytest.approx(0.0, abs=1e-12)


def test_publish_gold_catalog_aggregates_entities_and_custom_subpath(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 커스텀 target_subpath Gold 버킷(도메인·cross_domain·키 누락·제외 경로)
    custom_config = _make_config_manager(
        pipeline_cfg=_make_pipeline_config(
            {"s": _make_source()},
            indicators={
                "term_spread": DomainIndicatorConfig(
                    description="장단기차", category="yield_spread", operation="spread",
                    left_job="j1", left_col="value", right_job="j2", right_col="value",
                )
            },
            gold_target_subpath="/custom/fs/",
        ),
        gold_prefix="gold",
    )
    objects: dict[str, bytes] = {
        "gold/custom/fs/macro/p1.parquet": _make_parquet_bytes(pa.table({"trade_date": [datetime.date(2026, 5, 1)], "job_id": ["j1"]})),
        "gold/custom/fs/macro/p2.parquet": _make_parquet_bytes(
            pa.table({"trade_date": [datetime.date(2026, 5, 2), datetime.date(2026, 5, 3), datetime.date(2026, 5, 4)], "job_id": ["j1", "  ", None]})
        ),
        "gold/custom/fs/cross_domain/c1.parquet": _make_parquet_bytes(pa.table({"trade_date": [datetime.date(2026, 5, 1)], "feature_id": ["f1"]})),
        "gold/custom/fs/cross_domain/c2.parquet": _make_parquet_bytes(pa.table({"trade_date": [datetime.date(2026, 5, 2)], "feature_id": ["f2"]})),
        "gold/custom/fs/cross_domain/c3_nokey.parquet": _make_parquet_bytes(pa.table({"trade_date": [datetime.date(2026, 5, 3)]})),
        "gold/custom/fs/cross_domain/c4_zero.parquet": _make_parquet_bytes(
            pa.table({"trade_date": pa.array([], type=pa.date32()), "feature_id": pa.array([], type=pa.string())})
        ),
        "gold/custom/fs/cross_domain/_manifests/skip.parquet": b"ignored",
        "gold/custom/fs/cross_domain/skip.json": b"{}",
    }
    put_records: list[dict[str, str]] = []
    client = _make_in_memory_s3_client(objects, put_records=put_records, page_size=1)
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: client)

    # 실행 (Act)
    result = publish_gold_catalog(custom_config, _make_s3_settings())

    # 검증 (Assert)
    assert result == {"catalog_key": "gold/custom/fs/_catalog/catalog.json"}
    assert put_records == [{"bucket": "bucket-g", "key": "gold/custom/fs/_catalog/catalog.json", "content_type": "application/json"}]
    payload = json.loads(objects[result["catalog_key"]].decode("utf-8"))
    assert payload["target_subpath"] == "custom/fs"
    macro = payload["tables"]["macro"]
    cross = payload["tables"][FEATURE_STORE_TABLE_CROSS_DOMAIN]
    assert (macro["row_count"], macro["entity_count"], macro["file_count"]) == (4, 1, 2)
    assert (macro["min_trade_date"], macro["max_trade_date"]) == ("2026-05-01", "2026-05-04")
    assert (cross["row_count"], cross["entity_count"], cross["file_count"]) == (3, 2, 4)
    assert (cross["min_trade_date"], cross["max_trade_date"]) == ("2026-05-01", "2026-05-03")
    assert any(f["feature_id"] == "term_spread" and f["source"] == "indicators.yaml" for f in payload["cross_domain_features"])


def test_publish_gold_catalog_handles_empty_rootless_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — GoldWorkflowConfig 미정의(기본 target_subpath) 및 루트리스("/") 빈 버킷
    empty_config = _make_config_manager(pipeline_cfg=_make_pipeline_config({"s": _make_source()}), gold_prefix="/")
    empty_objects: dict[str, bytes] = {}
    empty_client = _make_in_memory_s3_client(empty_objects)
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: empty_client)

    # 실행 (Act)
    result = publish_gold_catalog(empty_config, _make_s3_settings())

    # 검증 (Assert)
    assert result == {"catalog_key": GOLD_CATALOG_SUBKEY}
    payload = json.loads(empty_objects[GOLD_CATALOG_SUBKEY].decode("utf-8"))
    assert len(payload["tables"]) == len(SILVER_DOMAINS) + 1
    assert all((t["row_count"], t["entity_count"], t["file_count"]) == (0, 0, 0) for t in payload["tables"].values())


@pytest.mark.parametrize(
    ("snapshot_kind", "expected_subkey"),
    [
        ("csv_unicode_value_error", SILVER_CATALOG_SERIES_SUBKEY),
        ("csv_type_error", SILVER_CATALOG_SERIES_SUBKEY),
        ("tables_json_nan", SILVER_CATALOG_TABLES_SUBKEY),
    ],
    ids=["csv_unicode_value_error", "csv_type_error", "tables_json_nan"],
)
def test_publish_silver_catalog_blocks_partial_publish_on_serialization_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    snapshot_kind: str,
    expected_subkey: str,
) -> None:
    # 준비 (Arrange) — 직렬화 오류를 유발하는 공개 스냅샷 경계 주입 및 PUT 호출 추적기
    config = _make_simple_silver_config(tmp_path)
    bad_snapshot = _make_bad_snapshot(snapshot_kind)
    put_records: list[dict[str, str]] = []
    client = _make_in_memory_s3_client({}, put_records=put_records)
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: client)
    monkeypatch.setattr(catalog_module, "build_silver_catalog_snapshot", lambda *a, **kw: bad_snapshot)

    # 실행 (Act)
    with pytest.raises(LoaderError) as exc_info:
        publish_silver_catalog(config, _make_s3_settings(), project_root=tmp_path)

    # 검증 (Assert) — 재시도 불가 LoaderError, 대상 s3_key 문맥 및 PUT 0회
    assert exc_info.value.should_retry is False
    assert exc_info.value.details.get("s3_key") == f"silver/{expected_subkey}"
    assert len(put_records) == 0


def test_publish_catalog_rejects_config_without_pipeline(tmp_path: Path) -> None:
    # 준비 (Arrange) — pipeline 도메인이 None인 ConfigManager
    no_pipeline_cfg = _make_config_manager(pipeline_cfg=None, data_root=tmp_path / "data")
    settings = _make_s3_settings()

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_silver:
        publish_silver_catalog(no_pipeline_cfg, settings)
    with pytest.raises(ConfigurationError) as exc_gold:
        publish_gold_catalog(no_pipeline_cfg, settings)

    # 검증 (Assert)
    assert exc_silver.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND
    assert exc_gold.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND


@pytest.mark.parametrize(
    ("layer", "objects", "client_kwargs", "expected_exc", "expected_retry"),
    [
        ("gold", {}, {"list_error": _make_client_error("AccessDenied", "ListObjectsV2")}, ReaderError, True),
        (
            "silver",
            {"silver/macro/a.parquet": b"placeholder"},
            {"get_error_keys": {"silver/macro/a.parquet": _make_client_error("InternalError", "GetObject")}},
            ReaderError,
            True,
        ),
        ("silver", {"silver/macro/bad.parquet": b"not-a-parquet"}, {}, ReaderError, False),
        ("silver", {}, {"put_error": _make_client_error("SlowDown", "PutObject")}, LoaderError, True),
    ],
    ids=["list_client_error", "get_client_error", "corrupt_parquet", "silver_put_client_error"],
)
def test_publish_catalog_wraps_s3_and_corrupt_parquet_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layer: str,
    objects: dict[str, bytes],
    client_kwargs: dict[str, Any],
    expected_exc: type[AriaError],
    expected_retry: bool,
) -> None:
    # 준비 (Arrange) — S3 오류 또는 손상 Parquet가 주입된 인메모리 클라이언트
    config = _make_simple_silver_config(tmp_path)
    settings = _make_s3_settings()
    client = _make_in_memory_s3_client(dict(objects), **client_kwargs)
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: client)

    # 실행 (Act)
    with pytest.raises(expected_exc) as exc_info:
        if layer == "silver":
            publish_silver_catalog(config, settings, project_root=tmp_path)
        else:
            publish_gold_catalog(config, settings)

    # 검증 (Assert)
    assert exc_info.value.should_retry is expected_retry


_ALL_CATALOG_KEYS = {
    f"silver/{SILVER_CATALOG_TABLES_SUBKEY}",
    f"silver/{SILVER_CATALOG_SERIES_SUBKEY}",
    f"gold/{GOLD_CATALOG_SUBKEY}",
}


@pytest.mark.parametrize(
    ("argv", "expected_layers", "expected_keys"),
    [
        ([], {"silver", "gold"}, _ALL_CATALOG_KEYS),
        (["--layer", "all"], {"silver", "gold"}, _ALL_CATALOG_KEYS),
        (["--layer", "silver"], {"silver"}, {f"silver/{SILVER_CATALOG_TABLES_SUBKEY}", f"silver/{SILVER_CATALOG_SERIES_SUBKEY}"}),
        (["--layer", "gold"], {"gold"}, {f"gold/{GOLD_CATALOG_SUBKEY}"}),
    ],
    ids=["default_all", "all", "silver", "gold"],
)
def test_main_cli_dispatches_selected_layers_without_creating_bronze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_layers: set[str],
    expected_keys: set[str],
) -> None:
    # 준비 (Arrange) — 허용 4개 경계 심볼만 monkeypatch하고 절대 data_root로 실제 CSV 격리
    config = _make_simple_silver_config(tmp_path)
    objects: dict[str, bytes] = {}
    client = _make_in_memory_s3_client(objects)
    load_calls: list[Any] = []
    log_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(catalog_module, "load_config", lambda **kw: load_calls.append(kw) or config)
    monkeypatch.setattr(catalog_module, "S3Settings", _make_s3_settings)
    monkeypatch.setattr(catalog_module.LogManager, "configure", lambda **kw: log_calls.append(kw))
    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: client)

    # 실행 (Act)
    published = main(argv)

    # 검증 (Assert)
    assert load_calls == [{"domains": ["pipeline"]}]
    assert len(log_calls) == 1
    assert set(published.keys()) == expected_layers
    assert set(objects.keys()) == expected_keys
    assert not any("bronze" in key for key in objects)


def test_build_gold_catalog_snapshot_maps_column_roles_and_38_cross_domain_features() -> None:
    # 준비 (Arrange) — OHLCV·macro·cross_domain·미등록 테이블 스키마 및 18종 선언 지표(내장 20종 결합 시 총 38종)
    table_summaries = {
        "market": {
            "columns": {
                "trade_date": "date32[day]",
                "job_id": "string",
                "close": "float",
                "log_return_1d": "double",
                "unmapped_extra": "string",
            },
            "row_count": 10,
            "entity_count": 2,
            "file_count": 1,
        },
        "macro": {
            "columns": {
                "trade_date": "date32[day]",
                "value": "double",
                "value_change_1d": "double",
                "unknown_col": "int64",
            },
            "row_count": 8,
            "entity_count": 1,
            "file_count": 1,
        },
        FEATURE_STORE_TABLE_CROSS_DOMAIN: {
            "columns": {
                "trade_date": "date32[day]",
                "feature_id": "string",
                "category": "string",
                "available_at": "timestamp[ns]",
                "value": "double",
            },
            "row_count": 38,
            "entity_count": 38,
            "file_count": 1,
        },
        "custom_extra": {"columns": {"x": "double"}, "row_count": 1, "entity_count": 1, "file_count": 1},
    }
    declared_18 = {
        f"ind_{idx:02d}": DomainIndicatorConfig(
            description=f"선언 지표 {idx}",
            category="spread",
            operation="spread",
            left_job=f"left_{idx}",
            left_col="value",
            right_job=f"right_{idx}",
            right_col="value",
        )
        for idx in range(18)
    }

    # 실행 (Act)
    snapshot = build_gold_catalog_snapshot(
        table_summaries, declared_18, generated_at="2026-05-15T18:00:00+09:00"
    )

    # 검증 (Assert) — 테이블 유형별 column_roles 계약 및 총 38종(선언 18 + 내장 4 + 수급 12 + 달력 4)
    assert snapshot["tables"]["market"]["column_roles"] == {
        "trade_date": "key",
        "job_id": "key",
        "close": "display_level",
        "log_return_1d": "model_feature",
    }
    assert snapshot["tables"]["macro"]["column_roles"] == {
        "trade_date": "key",
        "value": "display_level",
        "value_change_1d": "model_feature",
    }
    assert snapshot["tables"][FEATURE_STORE_TABLE_CROSS_DOMAIN]["column_roles"] == {
        "trade_date": "key",
        "feature_id": "key",
        "category": "key",
        "available_at": "key",
        "value": "model_feature",
    }
    assert snapshot["tables"]["custom_extra"]["column_roles"] == {}

    features = snapshot["cross_domain_features"]
    assert len(features) == 38
    flow_entries = [f for f in features if f["source"] == "builtin_investor_flow"]
    assert len(flow_entries) == len(INVESTOR_FLOW_CUM_SPECS) == 12
    assert {f["feature_id"] for f in flow_entries} == {spec[0] for spec in INVESTOR_FLOW_CUM_SPECS}
    assert all(f["category"] == "investor_flow" and ("KOSPI" in f["description"] or "KOSDAQ" in f["description"]) for f in flow_entries)


def test_build_data_mart_catalog_snapshot_summarizes_tables_diagnostics_and_empty_inputs() -> None:
    # 준비 (Arrange) — features/targets/masks 정상 요약, 비유한 masks 비율(NaN), 빈 요약 입력
    summaries: dict[str, dict[str, Any]] = {
        "masks": {
            "columns": {"trade_date": "date32[day]", "missing_feature_ratio": "double"},
            "row_count": 4,
            "min_trade_date": "2026-05-10",
            "max_trade_date": "2026-05-15",
            "file_count": 2,
            "avg_missing_feature_ratio": 0.1234567,
            "max_long_missing_feature_count": 3,
        },
        "targets": {
            "columns": {"trade_date": "date32[day]", "entity_id": "string", "is_confirmed": "bool"},
            "row_count": 3,
            "min_trade_date": "2026-04-10",
            "max_trade_date": "2026-04-15",
            "file_count": 1,
            "latest_confirmed_target_date": "2026-04-14",
            "max_target_end_date": "2026-05-15",
        },
        "features": {
            "columns": {"trade_date": "date32[day]", "entity_id": "string", "f1": "double"},
            "column_count": 120,
            "row_count": 4,
            "min_trade_date": "2026-05-10",
            "max_trade_date": "2026-05-15",
            "file_count": 1,
        },
    }
    nan_masks_summary = {
        "masks": {
            "columns": {"trade_date": "date32[day]"},
            "row_count": 1,
            "file_count": 1,
            "avg_missing_feature_ratio": float("nan"),
            "max_long_missing_feature_count": None,
        }
    }
    orig = copy.deepcopy(summaries)

    # 실행 (Act)
    snapshot = build_data_mart_catalog_snapshot(
        summaries,
        task_id=" /kospi_swing_20d/ ",
        entity_id=" KOSPI ",
        generated_at="2026-05-15T18:00:00+09:00",
        target_subpath="/data_mart/",
    )
    nan_snapshot = build_data_mart_catalog_snapshot(
        nan_masks_summary,
        task_id="kospi_swing_20d",
        entity_id="KOSPI",
        generated_at="2026-05-15T18:00:00+09:00",
    )
    empty_snapshot = build_data_mart_catalog_snapshot(
        {},
        task_id="kospi_swing_20d",
        entity_id="KOSPI",
        generated_at="2026-05-15T18:00:00+09:00",
    )

    # 검증 (Assert) — 표준 순서(features→targets→masks), PK·전용 진단 지표·비유한 None 정규화·원본 불변
    assert (snapshot["layer"], snapshot["task_id"], snapshot["entity_id"], snapshot["target_subpath"]) == (
        "gold_data_mart",
        "kospi_swing_20d",
        "KOSPI",
        "data_mart/kospi_swing_20d",
    )
    assert tuple(snapshot["tables"].keys()) == DATA_MART_CATALOG_TABLES
    assert all(meta["primary_key"] == ["trade_date", "entity_id"] for meta in snapshot["tables"].values())
    assert snapshot["tables"]["features"]["column_count"] == 120
    assert snapshot["tables"]["targets"]["column_count"] == 3
    assert snapshot["tables"]["targets"]["latest_confirmed_target_date"] == "2026-04-14"
    assert snapshot["tables"]["targets"]["max_target_end_date"] == "2026-05-15"
    assert snapshot["tables"]["masks"]["avg_missing_feature_ratio"] == pytest.approx(0.123457, abs=1e-12)
    assert snapshot["tables"]["masks"]["max_long_missing_feature_count"] == 3

    assert nan_snapshot["tables"]["masks"]["avg_missing_feature_ratio"] is None
    assert nan_snapshot["tables"]["masks"]["max_long_missing_feature_count"] is None
    assert empty_snapshot["tables"] == {}
    assert summaries == orig


def test_publish_gold_catalog_publishes_data_mart_with_column_pruning_and_weighted_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 준비 (Arrange) — tmp_path에 실제 PyArrow Parquet(Wide features, targets, masks) 작성 및 경량 S3 스텁 구성
    dm_wf = GoldDataMartWorkflowConfig(
        description="KOSPI 20d data mart",
        layer="gold_data_mart",
        upstream="gold_wf",
        source_dataset="gold",
        target_dataset="gold",
        task_id="kospi_swing_20d",
        entity_id="KOSPI",
        source_subpath="feature_store",
        target_subpath="data_mart",
    )
    empty_dm_wf = GoldDataMartWorkflowConfig(
        description="KOSDAQ 5d empty data mart",
        layer="gold_data_mart",
        upstream="gold_wf",
        source_dataset="gold",
        target_dataset="gold",
        task_id="kosdaq_empty_5d",
        entity_id="KOSDAQ",
        source_subpath="feature_store",
        target_subpath="data_mart",
    )
    config = _make_config_manager(
        pipeline_cfg=_make_pipeline_config(
            {"s": _make_source()},
            gold_target_subpath="feature_store",
            data_mart_workflows={"gold_dm_kospi": dm_wf, "gold_dm_empty": empty_dm_wf},
        ),
        gold_prefix="gold",
    )

    # 실제 Parquet 파일을 tmp_path에 저장 (features는 Wide 10컬럼, masks는 3행 vs 1행으로 행 가중 평균 검증)
    parquet_root = tmp_path / "s3_local"
    file_specs: dict[str, pa.Table] = {
        "gold/feature_store/market/2026-05.parquet": pa.table(
            {"trade_date": [datetime.date(2026, 5, 15)], "job_id": ["kis_kospi_daily"], "close": [2600.0]}
        ),
        "gold/data_mart/kospi_swing_20d/features/2026-04.parquet": pa.table(
            {
                "trade_date": pa.array([datetime.date(2026, 4, 28), datetime.date(2026, 4, 30)], type=pa.date32()),
                "entity_id": pa.array(["KOSPI", "KOSPI"], type=pa.string()),
                **{f"feat_{i}": pa.array([float(i), float(i + 1)], type=pa.float64()) for i in range(8)},
            }
        ),
        "gold/data_mart/kospi_swing_20d/features/2026-05-empty.parquet": pa.table(
            {"trade_date": pa.array([], type=pa.date32()), "entity_id": pa.array([], type=pa.string())}
        ),
        "gold/data_mart/kospi_swing_20d/targets/2026-04.parquet": pa.table(
            {
                "trade_date": pa.array([datetime.date(2026, 4, 1), datetime.date(2026, 4, 2)], type=pa.date32()),
                "target_end_date": pa.array([datetime.date(2026, 4, 29), datetime.date(2026, 4, 30)], type=pa.date32()),
                "is_confirmed": pa.array([True, False], type=pa.bool_()),
            }
        ),
        "gold/data_mart/kospi_swing_20d/targets/2026-05.parquet": pa.table(
            {
                "trade_date": pa.array([datetime.date(2026, 4, 3), datetime.date(2026, 4, 10)], type=pa.date32()),
                "target_end_date": pa.array([datetime.date(2026, 5, 4), datetime.date(2026, 5, 12)], type=pa.date32()),
                "is_confirmed": pa.array([True, None], type=pa.bool_()),
            }
        ),
        # 역순 과거 파일(확정일 최댓값 비퇴행 및 전원 미확정 파일 보존 검증)
        "gold/data_mart/kospi_swing_20d/targets/2026-05-older-confirmed.parquet": pa.table(
            {
                "trade_date": pa.array([datetime.date(2026, 3, 25)], type=pa.date32()),
                "target_end_date": pa.array([datetime.date(2026, 4, 22)], type=pa.date32()),
                "is_confirmed": pa.array([True], type=pa.bool_()),
            }
        ),
        "gold/data_mart/kospi_swing_20d/targets/2026-05-older.parquet": pa.table(
            {
                "trade_date": pa.array([datetime.date(2026, 3, 20)], type=pa.date32()),
                "target_end_date": pa.array([datetime.date(2026, 4, 20)], type=pa.date32()),
                "is_confirmed": pa.array([False], type=pa.bool_()),
            }
        ),
        "gold/data_mart/kospi_swing_20d/masks/2026-04.parquet": pa.table(
            {
                "trade_date": pa.array(
                    [datetime.date(2026, 4, 28), datetime.date(2026, 4, 29), datetime.date(2026, 4, 30)],
                    type=pa.date32(),
                ),
                "missing_feature_ratio": pa.array([0.1, 0.1, 0.1], type=pa.float64()),
                "long_missing_feature_count": pa.array([1, 2, 1], type=pa.int64()),
            }
        ),
        "gold/data_mart/kospi_swing_20d/masks/2026-05.parquet": pa.table(
            {
                "trade_date": pa.array([datetime.date(2026, 5, 4), datetime.date(2026, 5, 5)], type=pa.date32()),
                "missing_feature_ratio": pa.array([0.5, float("nan")], type=pa.float64()),
                "long_missing_feature_count": pa.array([4, None], type=pa.int64()),
            }
        ),
        # 후행 파일의 비유한(inf) 비율 필터링 및 낮은 long_missing_feature_count 최댓값 비퇴행 검증
        "gold/data_mart/kospi_swing_20d/masks/2026-05-lower.parquet": pa.table(
            {
                "trade_date": pa.array([datetime.date(2026, 5, 6)], type=pa.date32()),
                "missing_feature_ratio": pa.array([float("inf")], type=pa.float64()),
                "long_missing_feature_count": pa.array([1], type=pa.int64()),
            }
        ),
    }
    key_to_path: dict[str, Path] = {}
    for s3_key, arrow_tbl in file_specs.items():
        local_file = parquet_root / s3_key
        local_file.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(arrow_tbl, local_file)
        key_to_path[s3_key] = local_file

    uploaded: dict[str, bytes] = {}
    read_columns_by_key: list[tuple[str, list[str] | None]] = []
    current_key = {"key": ""}
    real_read_table = pq.read_table

    def _spy_read_table(source: Any, *, columns: list[str] | None = None, **kwargs: Any) -> pa.Table:
        read_columns_by_key.append((current_key["key"], list(columns) if columns is not None else None))
        return real_read_table(source, columns=columns, **kwargs)

    class _LocalFileS3Stub:
        def get_paginator(self, operation_name: str) -> Any:
            assert operation_name == "list_objects_v2"

            class _Pag:
                def paginate(self, *, Bucket: str, Prefix: str) -> list[dict[str, Any]]:
                    matched = sorted(k for k in key_to_path if k.startswith(Prefix))
                    return [{"Contents": [{"Key": k} for k in matched]}] if matched else [{}]

            return _Pag()

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            current_key["key"] = Key
            return {"Body": io.BytesIO(key_to_path[Key].read_bytes())}

        def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
            uploaded[Key] = Body

    monkeypatch.setattr(catalog_module, "create_boto3_s3_client", lambda *a, **kw: _LocalFileS3Stub())
    monkeypatch.setattr(catalog_module.pq, "read_table", _spy_read_table)

    # 실행 (Act)
    result = publish_gold_catalog(config, _make_s3_settings())

    # 검증 (Assert) — Feature Store + 다중 Data Mart(적재 1건 · 빈 마트 1건) 발행 · 프루닝 · 가중 평균(0.2)
    fs_key = "gold/feature_store/_catalog/catalog.json"
    dm_key = "gold/data_mart/kospi_swing_20d/_catalog/catalog.json"
    empty_dm_key = "gold/data_mart/kosdaq_empty_5d/_catalog/catalog.json"
    assert result == {
        "catalog_key": fs_key,
        "data_mart_catalog_keys": {
            "kospi_swing_20d": dm_key,
            "kosdaq_empty_5d": empty_dm_key,
        },
    }
    assert set(uploaded.keys()) == {fs_key, dm_key, empty_dm_key}

    cols_map = dict(read_columns_by_key)
    assert cols_map["gold/data_mart/kospi_swing_20d/features/2026-04.parquet"] == ["trade_date"]
    assert cols_map["gold/data_mart/kospi_swing_20d/targets/2026-04.parquet"] == [
        "trade_date",
        "target_end_date",
        "is_confirmed",
    ]
    assert cols_map["gold/data_mart/kospi_swing_20d/masks/2026-04.parquet"] == [
        "trade_date",
        "missing_feature_ratio",
        "long_missing_feature_count",
    ]

    dm_payload = json.loads(uploaded[dm_key].decode("utf-8"))
    assert dm_payload["layer"] == "gold_data_mart"
    assert dm_payload["task_id"] == "kospi_swing_20d"
    assert dm_payload["entity_id"] == "KOSPI"
    features_meta = dm_payload["tables"]["features"]
    assert (features_meta["column_count"], features_meta["row_count"], features_meta["file_count"]) == (10, 2, 2)
    assert (features_meta["min_trade_date"], features_meta["max_trade_date"]) == ("2026-04-28", "2026-04-30")

    targets_meta = dm_payload["tables"]["targets"]
    assert (targets_meta["row_count"], targets_meta["file_count"]) == (6, 4)
    assert targets_meta["latest_confirmed_target_date"] == "2026-04-03"
    assert targets_meta["max_target_end_date"] == "2026-05-12"

    masks_meta = dm_payload["tables"]["masks"]
    assert (masks_meta["row_count"], masks_meta["file_count"]) == (6, 3)
    # 행 가중 평균 = (0.1 + 0.1 + 0.1 + 0.5) / 4 = 0.2 (단순 파일 평균 0.3과 구분, NaN·inf 제외)
    assert masks_meta["avg_missing_feature_ratio"] == pytest.approx(0.2, abs=1e-12)
    assert masks_meta["max_long_missing_feature_count"] == 4

    # S3 Parquet 0건인 두 번째 빈 Data Mart: ZeroDivisionError 미발생 및 진단 지표 None 유지
    empty_dm_payload = json.loads(uploaded[empty_dm_key].decode("utf-8"))
    assert (empty_dm_payload["task_id"], empty_dm_payload["entity_id"]) == ("kosdaq_empty_5d", "KOSDAQ")
    assert all((t["row_count"], t["file_count"]) == (0, 0) for t in empty_dm_payload["tables"].values())
    assert empty_dm_payload["tables"]["targets"]["latest_confirmed_target_date"] is None
    assert empty_dm_payload["tables"]["targets"]["max_target_end_date"] is None
    assert empty_dm_payload["tables"]["masks"]["avg_missing_feature_ratio"] is None
    assert empty_dm_payload["tables"]["masks"]["max_long_missing_feature_count"] is None
