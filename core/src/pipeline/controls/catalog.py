"""Silver·Gold 레이어 누적 카탈로그 메타데이터 조립 및 S3 단일 PUT 발행 모듈.

정적 마스터·심볼로지 SSOT(``configs/pipeline/sources/*.yaml``, ``data/metadata/*.csv``)와
S3 Parquet 파일별 컬럼 프루닝 온라인 집계를 결합해 Silver(``_catalog/tables.json``,
``_catalog/series.csv``), Gold Feature Store(``feature_store/_catalog/catalog.json``) 및
Gold Data Mart(``data_mart/{task_id}/_catalog/catalog.json``) 카탈로그를 생성한다.
Bronze 카탈로그는 생성하지 않는다.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import io
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from botocore.exceptions import BotoCoreError, ClientError

from src.builder.feature_store_builder import FEATURE_STORE_TABLE_CROSS_DOMAIN
from src.builder.silver_table_builder import OHLCV_SILVER_DOMAINS, SILVER_DOMAINS
from src.common.dates import normalize_trade_date_series
from src.common.log import KST_TIMEZONE, LogManager
from src.common.s3 import create_boto3_s3_client, normalize_s3_prefix
from src.config import ConfigManager, S3Settings, find_project_root, load_config
from src.config.schemas.pipeline import (
    GoldDataMartWorkflowConfig, GoldWorkflowConfig, PipelineConfig,
    SourceCatalogConfig, SourceEndpointConfig,
)
from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError, LoaderError, ReaderError
from src.feature.store.cross_domain_features import INVESTOR_FLOW_CUM_SPECS
from src.feature.store.panel_features import MACRO_COLUMN_ROLES, OHLCV_COLUMN_ROLES
from src.pipeline.abstract_pipeline import COL_TRADE_DATE

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 카탈로그 경로·계층·컬럼 공용 내부 상수
_CATALOG_DIR: str = "_catalog"  # 레이어별 카탈로그 산출물 저장 디렉토리명
_DEFAULT_GOLD_TARGET_SUBPATH: str = "feature_store"  # Gold Feature Store 기본 서브경로
_GOLD_CATALOG_TAIL: str = f"{_CATALOG_DIR}/catalog.json"  # Gold 카탈로그 공통 하위 상대 경로
_LAYER_ALL: str = "all"  # CLI 전체 대상 레이어(silver + gold) 선택자
_LAYER_SILVER: str = "silver"  # Silver 레이어 및 논리 데이터셋 키
_LAYER_GOLD: str = "gold"  # Gold 레이어 및 논리 데이터셋 키
_GOLD_TABLES: tuple[str, ...] = (*SILVER_DOMAINS, FEATURE_STORE_TABLE_CROSS_DOMAIN)  # Gold 표준 6대 테이블 순서
_COL_JOB_ID: str = "job_id"  # 시계열 작업 식별자 공통 컬럼명
_COL_FEATURE_ID: str = "feature_id"  # 교차 도메인 피처 식별자 공통 컬럼명
_DATA_MART_TABLE_TARGETS: str = "targets"  # Gold Data Mart 타겟 테이블 식별자
_DATA_MART_TABLE_MASKS: str = "masks"  # Gold Data Mart 마스크 테이블 식별자
_CsvCache = dict[Path, tuple[list[str], list[dict[str, str]]]]  # CSV 경로별 파싱 결과 재사용 캐시 타입

# Gold 고정 교차 시계열 4종 + 국내 수급 누적 12종(SSOT 동적 결합) + 공통 달력 4종 메타 스펙 (총 20종)
_BUILTIN_CROSS_DOMAIN_SPECS: tuple[tuple[str, str, str, str, str, tuple[str, ...]], ...] = (  # (feature_id, category, source, operation, description, inputs)
    ("us_yield_spread_change_20d", "yield_spread", "builtin_cross_domain", "spread_change_20d",
     "미국 국채 10년-2년 금리차 20거래일 변화량", ("fred_us_treasury_10y_daily", "fred_us_treasury_2y_daily")),
    ("korea_us_rate_diff_momentum_20d", "rate_diff", "builtin_cross_domain", "spread_change_20d",
     "한-미 기준금리 격차 20거래일 변화량", ("ecos_bok_base_rate_daily", "fred_us_base_rate_daily", "fred_us_base_rate")),
    ("nasdaq_kospi_lag_return_1d", "market_lag", "builtin_cross_domain", "lag_return_1d",
     "직전 가용 NASDAQ - 당일 KOSPI 1일 로그수익률 차이", ("kis_nasdaq_composite_daily", "kis_kospi_daily")),
    ("btc_nasdaq_correlation_20d", "cross_correlation", "builtin_cross_domain", "rolling_corr_20d",
     "BTC-NASDAQ 20거래일 롤링 수익률 상관계수", ("upbit_krw_btc_daily", "kis_nasdaq_composite_daily")),
    *(
        (
            feature_id,
            "investor_flow",
            "builtin_investor_flow",
            f"rolling_sum_{window}d",
            (
                f"{market} {actor} 순매수 {window}거래일 누적"
                if market and actor
                else f"국내 투자자 수급 {window}거래일 누적 ({source_job_id})"
            ),
            (source_job_id,),
        )
        for feature_id, source_job_id, window in INVESTOR_FLOW_CUM_SPECS
        for parts in (feature_id.split("_"),)
        for market in ({"kospi": "KOSPI", "kosdaq": "KOSDAQ"}.get(parts[1] if len(parts) > 2 else "", ""),)
        for actor in ({"foreign": "외국인", "institution": "기관", "individual": "개인"}.get(parts[2] if len(parts) > 2 else "", ""),)
    ),
    ("month_sin", "calendar", "builtin_calendar", "calendar", "월 주기 사인 인코딩", ()),
    ("month_cos", "calendar", "builtin_calendar", "calendar", "월 주기 코사인 인코딩", ()),
    ("is_month_end", "calendar", "builtin_calendar", "calendar", "월말 3일 이내 여부 플래그", ()),
    ("is_quarter_end", "calendar", "builtin_calendar", "calendar", "분기말(3·6·9·12월) 월말 3일 이내 여부 플래그", ()),
)

# 외부 계약 Public 상수 (S3 상대 서브키, Gold Data Mart 표준 테이블 순서 및 series.csv 고정 20컬럼 스키마)
SILVER_CATALOG_TABLES_SUBKEY: str = f"{_CATALOG_DIR}/tables.json"  # Silver 테이블 요약 카탈로그 상대 키
SILVER_CATALOG_SERIES_SUBKEY: str = f"{_CATALOG_DIR}/series.csv"  # Silver 지표별 상세 카탈로그 상대 키
GOLD_CATALOG_SUBKEY: str = f"{_DEFAULT_GOLD_TARGET_SUBPATH}/{_GOLD_CATALOG_TAIL}"  # Gold 기본 카탈로그 상대 키
DATA_MART_CATALOG_TABLES: tuple[str, ...] = (  # Gold Data Mart 표준 3대 테이블 순서
    "features", _DATA_MART_TABLE_TARGETS, _DATA_MART_TABLE_MASKS,
)
SERIES_CATALOG_COLUMNS: tuple[str, ...] = (  # Silver series.csv 고정 출력 컬럼 순서(20컬럼)
    _COL_JOB_ID, "canonical_key", "name", "domain", "instrument_type",
    "provider", "source_id", "schedule_group", "frequency", "units",
    "seasonal_adjustment", "release_lag_days", "tier", "is_active",
    "min_trade_date", "max_trade_date", "row_count", "null_rate",
    "invalid_quality_rows", "updated_at",
)


# ==============================================================================
# Public API Functions
# ==============================================================================
def collect_static_catalog_entries(
    pipeline_config: PipelineConfig,
    *,
    project_root: Path | str | None = None,
    data_root: Path | str | None = None,
) -> list[dict[str, Any]]:
    """파이프라인 소스 설정과 메타데이터 CSV에서 정적 카탈로그 엔트리 목록을 수집한다.

    ``catalog.file``이 지정된 모든 소스를 비활성 항목까지 포함해(``enabled_only=False``)
    순회한다. 유효한 헤더만 있는 빈 CSV(예: ``equities/*.csv``)는 0건으로 처리하고 ``master_file``에서
    ``name``·``units``·``seasonal_adjustment``를 조회(미보유 시 ``""``)한다. CSV의
    ``release_lag_days``·``tier``는 부재·공백 시 각각 ``source.release_lag_days``·``""``로
    폴백하며, 중복 ``job_id``는 활성 우선·동일 상태 시 최초 등장 항목을 유지한다.

    Args:
        pipeline_config (PipelineConfig): 소스 정의가 포함된 파이프라인 도메인 설정.
        project_root (Path | str | None, optional): 상대 CSV 해석 루트. ``None``이면 자동 탐색.
        data_root (Path | str | None, optional): ``"data/"`` 접두사 치환용 전역 데이터 루트.

    Returns:
        list[dict[str, Any]]: ``job_id`` 오름차순으로 정렬된 정적 메타 엔트리 목록.

    Raises:
        ConfigurationError: 루트 탐색 실패, CSV 누락·파싱 오류, 필수 헤더·식별자·조인 키
            누락 또는 잘못된 ``release_lag_days`` 값이 감지된 경우.
    """
    # 1. 프로젝트 루트·데이터 루트 확정 및 CSV 파싱 캐시 준비
    resolved_root = Path(project_root) if project_root is not None else find_project_root()
    if resolved_root is None or not resolved_root.is_dir():
        code = ConfigErrorCode.INVALID_CONFIG_DIR if project_root is not None else ConfigErrorCode.PROJECT_ROOT_NOT_FOUND
        raise ConfigurationError(f"유효한 프로젝트 루트를 찾을 수 없습니다: {resolved_root}", file_path=resolved_root, error_code=code)
    resolved_data_root = Path(data_root) if data_root is not None else None
    csv_cache: _CsvCache = {}
    entries_by_id: dict[str, dict[str, Any]] = {}

    # 2. catalog.file 보유 소스 전개 및 최초/활성 우선 규칙으로 job_id 중복 병합
    for source_id, source in pipeline_config.sources.items():
        catalog = source.catalog
        if not catalog.file:
            continue
        expanded = _expand_static_source_entries(source_id, source, resolved_root, resolved_data_root, csv_cache)
        for entry in expanded:
            _merge_static_entry(entries_by_id, entry)

    # 3. 결정론적 출력을 위해 job_id 오름차순 정렬 반환
    return [entries_by_id[job_id] for job_id in sorted(entries_by_id)]


def build_silver_catalog_snapshot(
    table_summaries: Mapping[str, Mapping[str, Any]],
    series_summaries: Mapping[str, Mapping[str, Any]],
    catalog_entries: Sequence[Mapping[str, Any]],
    *,
    generated_at: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Silver 버킷 집계 요약과 정적 메타 엔트리를 결합해 스냅샷 JSON·DataFrame을 생성한다.

    정적 카탈로그에 없는 적재 완료 ``job_id``(고아 지표)도 ``is_active=False``, ``name=""``
    등으로 누락 없이 포함한다. ``null_rate``는 ``row_count > 0``이면
    ``round(null_count / row_count, 6)``, 아니면 ``None``이다. ``row_count > 0`` 행과 ``0`` 행이
    혼합되면 반환 ``DataFrame``의 ``null_rate``는 ``float64`` ``NaN``으로 승격되며 CSV 직렬화 시 빈 문자열로 출력된다.

    Args:
        table_summaries (Mapping[str, Mapping[str, Any]]): 도메인별 테이블 집계 요약 매핑
            (``columns``, ``row_count``, ``min_trade_date``, ``max_trade_date``, ``invalid_quality_rows``, ``file_count``, 선택 ``series_count``).
        series_summaries (Mapping[str, Mapping[str, Any]]): ``job_id``별 적재 집계 요약 매핑
            (``min_trade_date``, ``max_trade_date``, ``row_count``, ``null_count``, ``invalid_quality_rows``, 선택 ``domain``).
        catalog_entries (Sequence[Mapping[str, Any]]): 정적 메타 엔트리 시퀀스(활성·비활성 포함).
        generated_at (str): 카탈로그 스냅샷 생성 시각(ISO 8601 문자열).

    Returns:
        tuple[dict[str, Any], pd.DataFrame]: ``(_catalog/tables.json 딕셔너리, SERIES_CATALOG_COLUMNS 순서 DataFrame)``.
    """
    # 1. 정적 엔트리 인덱싱·적재 요약 키 문자열 정규화 후 합집합(고아 지표 포함) 조립
    timestamp = str(generated_at)
    static_by_id: dict[str, dict[str, Any]] = {}
    for entry in catalog_entries:
        _merge_static_entry(static_by_id, entry)
    normalized_stats = {str(key): value for key, value in series_summaries.items()}

    series_rows: list[dict[str, Any]] = []
    series_count_by_domain: dict[str, int] = {}
    for job_id in sorted(set(static_by_id) | set(normalized_stats)):
        row = _build_silver_series_row(job_id, static_by_id.get(job_id), normalized_stats.get(job_id), timestamp)
        series_rows.append(row)
        if row["domain"] and row["row_count"] > 0:
            series_count_by_domain[row["domain"]] = series_count_by_domain.get(row["domain"], 0) + 1

    # 2. 도메인별 테이블 요약 조립(명시적 series_count 우선, 미지정 시 도메인별 집계 폴백)
    tables: dict[str, dict[str, Any]] = {}
    for domain in _order_table_names(table_summaries.keys(), SILVER_DOMAINS):
        summary = table_summaries[domain]
        explicit_count = summary.get("series_count")
        tables[domain] = {
            "primary_key": [_COL_JOB_ID, COL_TRADE_DATE],
            "columns": dict(summary.get("columns") or {}),
            "row_count": int(summary.get("row_count", 0)),
            "series_count": int(explicit_count) if explicit_count is not None else series_count_by_domain.get(domain, 0),
            "min_trade_date": summary.get("min_trade_date"),
            "max_trade_date": summary.get("max_trade_date"),
            "invalid_quality_rows": int(summary.get("invalid_quality_rows", 0)),
            "file_count": int(summary.get("file_count", 0)),
        }

    # 3. tables.json 페이로드와 고정 20컬럼 series DataFrame 반환
    return (
        {"generated_at": timestamp, "layer": _LAYER_SILVER, "tables": tables},
        pd.DataFrame(series_rows, columns=list(SERIES_CATALOG_COLUMNS)),
    )


def build_gold_catalog_snapshot(
    table_summaries: Mapping[str, Mapping[str, Any]],
    indicators: Mapping[str, Any] | None,
    *,
    generated_at: str,
    target_subpath: str = _DEFAULT_GOLD_TARGET_SUBPATH,
) -> dict[str, Any]:
    """Gold Feature Store 집계 요약과 교차 도메인 피처 정의로 카탈로그 JSON 스냅샷을 생성한다.

    ``primary_key``는 ``cross_domain``이면 ``["feature_id", "trade_date"]``, 그 외는
    ``["job_id", "trade_date"]``로 지정하고 각 테이블의 ``columns`` 존재 컬럼 기준
    ``column_roles``(``key``/``display_level``/``model_feature``)를 포함한다.
    ``cross_domain_features``에는 ``indicators.yaml`` 선언 지표, 고정 교차 시계열 4종,
    국내 투자자 수급 누적 12종, 공통 달력 4종을 순서대로 포함한다.

    Args:
        table_summaries (Mapping[str, Mapping[str, Any]]): 테이블명별 집계 요약 매핑
            (``columns``, ``row_count``, ``entity_count``, ``min_trade_date``, ``max_trade_date``, ``file_count``).
        indicators (Mapping[str, Any] | None): ``indicators.yaml`` 선언적 지표 설정 매핑.
        generated_at (str): 카탈로그 스냅샷 생성 시각(ISO 8601 문자열).
        target_subpath (str, optional): Gold 버킷 내 Feature Store 서브경로. 기본값 ``"feature_store"``.

    Returns:
        dict[str, Any]: ``_catalog/catalog.json`` 직렬화용 Gold 카탈로그 딕셔너리.
    """
    # 1. 서브경로 정규화 및 Gold 테이블별 메타데이터(column_roles 포함) 조립
    clean_subpath = normalize_s3_prefix(target_subpath, allow_empty=True)
    tables: dict[str, dict[str, Any]] = {}
    for table_name in _order_table_names(table_summaries.keys(), _GOLD_TABLES):
        summary = table_summaries[table_name]
        key_col = _COL_FEATURE_ID if table_name == FEATURE_STORE_TABLE_CROSS_DOMAIN else _COL_JOB_ID
        columns = dict(summary.get("columns") or {})
        tables[table_name] = {
            "primary_key": [key_col, COL_TRADE_DATE],
            "columns": columns,
            "column_roles": _resolve_gold_column_roles(table_name, columns),
            "row_count": int(summary.get("row_count", 0)),
            "entity_count": int(summary.get("entity_count", 0)),
            "min_trade_date": summary.get("min_trade_date"),
            "max_trade_date": summary.get("max_trade_date"),
            "file_count": int(summary.get("file_count", 0)),
        }

    # 2. indicators.yaml 선언 지표 + 고정 교차 시계열 4종 + 수급 누적 12종 + 공통 달력 4종 구성
    cross_domain_features = [
        {
            _COL_FEATURE_ID: str(iid), "category": str(cfg.category), "source": "indicators.yaml",
            "operation": str(cfg.operation), "description": str(cfg.description),
            "inputs": list(dict.fromkeys((str(cfg.left_job), str(cfg.right_job)))),
        }
        for iid, cfg in sorted((indicators or {}).items(), key=lambda item: str(item[0]))
    ]
    cross_domain_features.extend(
        {_COL_FEATURE_ID: fid, "category": cat, "source": src, "operation": op, "description": desc, "inputs": list(inputs)}
        for fid, cat, src, op, desc, inputs in _BUILTIN_CROSS_DOMAIN_SPECS
    )

    # 3. 최상위 Gold 카탈로그 스냅샷 반환
    return {
        "generated_at": str(generated_at), "layer": _LAYER_GOLD, "target_subpath": clean_subpath,
        "tables": tables, "cross_domain_features": cross_domain_features,
    }


def build_data_mart_catalog_snapshot(
    table_summaries: Mapping[str, Mapping[str, Any]],
    *,
    task_id: str,
    entity_id: str,
    generated_at: str,
    target_subpath: str = "data_mart",
) -> dict[str, Any]:
    """Gold Data Mart(features/targets/masks) 집계 요약으로 태스크 카탈로그 JSON 스냅샷을 생성한다.

    모든 테이블에 복합 기본키 ``["trade_date", "entity_id"]``와 ``column_count``를 부여하며,
    ``targets`` 테이블에는 ``latest_confirmed_target_date``·``max_target_end_date``를,
    ``masks`` 테이블에는 ``avg_missing_feature_ratio``·``max_long_missing_feature_count``를 포함한다.

    Args:
        table_summaries (Mapping[str, Mapping[str, Any]]): 마트 테이블명별 집계 요약 매핑
            (``columns``, ``row_count``, ``min_trade_date``, ``max_trade_date``, ``file_count`` 및 테이블별 전용 지표).
        task_id (str): Gold Data Mart 태스크 식별자(예: ``"kospi_swing_20d"``).
        entity_id (str): 예측 타겟 엔티티 식별자(예: ``"KOSPI"``).
        generated_at (str): 카탈로그 스냅샷 생성 시각(ISO 8601 문자열).
        target_subpath (str, optional): Gold 버킷 내 Data Mart 기본 서브경로. 기본값 ``"data_mart"``.

    Returns:
        dict[str, Any]: ``data_mart/{task_id}/_catalog/catalog.json`` 직렬화용 Data Mart 카탈로그 딕셔너리.
    """
    # 1. 태스크·서브경로 정규화 및 표준 순서(features → targets → masks) 테이블 메타 조립
    clean_task_id = str(task_id).strip().strip("/")
    resolved_subpath = _join_s3_key(target_subpath, clean_task_id)
    tables: dict[str, dict[str, Any]] = {}
    for table_name in _order_table_names(table_summaries.keys(), DATA_MART_CATALOG_TABLES):
        summary = table_summaries[table_name]
        columns = dict(summary.get("columns") or {})
        explicit_col_count = summary.get("column_count")
        table_meta: dict[str, Any] = {
            "primary_key": [COL_TRADE_DATE, "entity_id"],
            "columns": columns,
            "column_count": int(explicit_col_count) if explicit_col_count is not None else len(columns),
            "row_count": int(summary.get("row_count", 0)),
            "min_trade_date": summary.get("min_trade_date"),
            "max_trade_date": summary.get("max_trade_date"),
            "file_count": int(summary.get("file_count", 0)),
        }
        if table_name == _DATA_MART_TABLE_TARGETS:
            table_meta["latest_confirmed_target_date"] = summary.get("latest_confirmed_target_date")
            table_meta["max_target_end_date"] = summary.get("max_target_end_date")
        elif table_name == _DATA_MART_TABLE_MASKS:
            raw_avg_ratio = summary.get("avg_missing_feature_ratio")
            avg_ratio = (
                round(float(raw_avg_ratio), 6)
                if raw_avg_ratio is not None and math.isfinite(float(raw_avg_ratio))
                else None
            )
            raw_max_long = summary.get("max_long_missing_feature_count")
            table_meta["avg_missing_feature_ratio"] = avg_ratio
            table_meta["max_long_missing_feature_count"] = (
                int(raw_max_long) if raw_max_long is not None else None
            )
        tables[table_name] = table_meta

    # 2. 최상위 Gold Data Mart 카탈로그 스냅샷 반환
    return {
        "generated_at": str(generated_at),
        "layer": "gold_data_mart",
        "task_id": clean_task_id,
        "entity_id": str(entity_id).strip(),
        "target_subpath": resolved_subpath,
        "tables": tables,
    }


def publish_silver_catalog(
    config: ConfigManager,
    s3_settings: S3Settings,
    *,
    project_root: Path | str | None = None,
) -> dict[str, str]:
    """Silver S3 버킷을 파일 단위 온라인 집계해 카탈로그 JSON·CSV를 단일 PUT으로 발행한다.

    5대 도메인 하위 ``.parquet``만 ``list_objects_v2`` 페이지네이터로 순회(``_manifests/``,
    ``_catalog/`` 제외)하며 핵심 컬럼만 프루닝 판독해 전체 DataFrame 결합 없이
    파일 간 누적 메모리 O(지표 수)로 머지한다.

    Args:
        config (ConfigManager): ``pipeline`` 도메인이 로드된 통합 설정 객체.
        s3_settings (S3Settings): S3/MinIO 접속 자격증명·엔드포인트 설정.
        project_root (Path | str | None, optional): 정적 카탈로그 CSV 상대 경로 해석 루트.

    Returns:
        dict[str, str]: 저장된 S3 오브젝트 키 매핑(``{"tables_key": ..., "series_key": ...}``).

    Raises:
        ConfigurationError: ``pipeline`` 미로드, ``silver`` 데이터셋·S3 초기화·CSV 설정 오류 시.
        ReaderError: S3 목록 조회·다운로드 또는 Parquet 파싱·집계 실패 시.
        LoaderError: ``tables.json``·``series.csv`` 직렬화 또는 S3 PUT 실패 시.
    """
    # 1. Silver 스토리지 컨텍스트 해석 및 정적 카탈로그 엔트리 수집
    pipeline_cfg, s3_client, bucket_name, base_prefix = _resolve_layer_context(config, _LAYER_SILVER, s3_settings)
    catalog_entries = collect_static_catalog_entries(
        pipeline_cfg, project_root=project_root, data_root=config.global_config.paths.data_root
    )

    # 2. 5대 도메인별 Parquet 온라인 프루닝 집계 및 고유 job_id 수(series_count) 산출
    table_summaries: dict[str, dict[str, Any]] = {}
    series_summaries: dict[str, dict[str, Any]] = {}
    for domain in SILVER_DOMAINS:
        table_state = _new_table_state(invalid_quality_rows=0, series_count=0)
        seen_job_ids: set[str] = set()
        for s3_key in _list_parquet_keys(s3_client, bucket_name, _join_s3_key(base_prefix, domain), base_prefix):
            _merge_silver_parquet_file(
                s3_client, bucket_name, s3_key, domain, table_state, series_summaries, seen_job_ids
            )
        table_state["series_count"] = len(seen_job_ids)
        table_summaries[domain] = table_state

    # 3. 스냅샷 조립·series.csv 선행 직렬화(부분 발행 차단) 및 tables.json · series.csv 단일 PUT 발행
    generated_at = datetime.datetime.now(KST_TIMEZONE).isoformat()
    tables_payload, series_df = build_silver_catalog_snapshot(
        table_summaries, series_summaries, catalog_entries, generated_at=generated_at
    )
    tables_key = _join_s3_key(base_prefix, SILVER_CATALOG_TABLES_SUBKEY)
    series_key = _join_s3_key(base_prefix, SILVER_CATALOG_SERIES_SUBKEY)
    try:
        csv_bytes = series_df.to_csv(index=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LoaderError(
            message=f"카탈로그 CSV 직렬화 실패 ({series_key}): {exc}",
            details={"bucket_name": bucket_name, "s3_key": series_key}, original_exception=exc, should_retry=False,
        ) from exc
    _put_s3_json(s3_client, bucket_name, tables_key, tables_payload)
    _put_s3_object(s3_client, bucket_name, series_key, csv_bytes, "text/csv; charset=utf-8")
    LogManager.get_logger(__name__).info(f"Silver 카탈로그 발행 완료: s3://{bucket_name}/{tables_key}, s3://{bucket_name}/{series_key}")
    return {"tables_key": tables_key, "series_key": series_key}


def publish_gold_catalog(config: ConfigManager, s3_settings: S3Settings) -> dict[str, Any]:
    """Gold Feature Store 및 등록된 Gold Data Mart 카탈로그 JSON을 온라인 집계해 S3에 단일 PUT 발행한다.

    ``gold/{target_subpath}/{table}/`` (``*SILVER_DOMAINS``, ``cross_domain``) 하위 ``.parquet``를
    프루닝 집계해 ``feature_store/_catalog/catalog.json``을 발행한 뒤, ``pipeline.workflows``에
    ``GoldDataMartWorkflowConfig``가 등록되어 있으면 각 태스크의 ``features``(``trade_date``만 프루닝),
    ``targets``(확정일·종료일 프루닝), ``masks``(결측 비율·장기 결측 수 프루닝)를 온라인 집계해
    ``{target_subpath}/{task_id}/_catalog/catalog.json``을 함께 발행한다.

    Args:
        config (ConfigManager): ``pipeline`` 도메인이 로드된 통합 설정 객체.
        s3_settings (S3Settings): S3/MinIO 접속 자격증명·엔드포인트 설정.

    Returns:
        dict[str, Any]: 저장된 S3 오브젝트 키 매핑. 등록된 Data Mart 워크플로우가 없으면
            ``{"catalog_key": ...}``, 1건 이상이면 ``{"catalog_key": ..., "data_mart_catalog_keys": {task_id: key, ...}}``.

    Raises:
        ConfigurationError: ``pipeline`` 미로드, ``gold`` 데이터셋 미등록 또는 S3 초기화 실패 시.
        ReaderError: S3 목록 조회·다운로드 또는 Parquet 파싱·집계 실패 시.
        LoaderError: ``catalog.json`` 직렬화 또는 S3 PUT 실패 시.
    """
    # 1. Gold 스토리지 컨텍스트 및 Feature Store target_subpath 해석
    pipeline_cfg, s3_client, bucket_name, base_prefix = _resolve_layer_context(config, _LAYER_GOLD, s3_settings)
    target_subpath = next(
        (normalize_s3_prefix(wf.target_subpath, allow_empty=True) for wf in pipeline_cfg.workflows.values() if isinstance(wf, GoldWorkflowConfig)),
        _DEFAULT_GOLD_TARGET_SUBPATH,
    )

    # 2. 6대 Gold Feature Store 테이블별 Parquet 온라인 프루닝 집계 및 고유 엔티티 수 산출
    table_summaries: dict[str, dict[str, Any]] = {}
    for table_name in _GOLD_TABLES:
        key_col = _COL_FEATURE_ID if table_name == FEATURE_STORE_TABLE_CROSS_DOMAIN else _COL_JOB_ID
        table_state = _new_table_state(entity_count=0)
        entities: set[str] = set()
        scan_prefix = _join_s3_key(base_prefix, target_subpath, table_name)
        for s3_key in _list_parquet_keys(s3_client, bucket_name, scan_prefix, base_prefix):
            _merge_gold_parquet_file(s3_client, bucket_name, s3_key, key_col, table_state, entities)
        table_state["entity_count"] = len(entities)
        table_summaries[table_name] = table_state

    # 3. Feature Store 스냅샷 조립 및 catalog.json 단일 PUT 발행
    generated_at = datetime.datetime.now(KST_TIMEZONE).isoformat()
    catalog_payload = build_gold_catalog_snapshot(
        table_summaries,
        pipeline_cfg.indicators,
        generated_at=generated_at,
        target_subpath=target_subpath,
    )
    catalog_key = _join_s3_key(base_prefix, target_subpath, _GOLD_CATALOG_TAIL)
    _put_s3_json(s3_client, bucket_name, catalog_key, catalog_payload)
    logger = LogManager.get_logger(__name__)
    logger.info(f"Gold 카탈로그 발행 완료: s3://{bucket_name}/{catalog_key}")

    # 4. 등록된 Gold Data Mart 워크플로우별 프루닝 온라인 집계 및 태스크 카탈로그 발행
    data_mart_workflows = [
        wf for wf in pipeline_cfg.workflows.values() if isinstance(wf, GoldDataMartWorkflowConfig)
    ]
    if not data_mart_workflows:
        return {"catalog_key": catalog_key}

    data_mart_catalog_keys: dict[str, str] = {}
    for dm_wf in data_mart_workflows:
        dm_key = _publish_single_data_mart_catalog(
            s3_client=s3_client,
            bucket_name=bucket_name,
            base_prefix=base_prefix,
            workflow=dm_wf,
            generated_at=generated_at,
        )
        data_mart_catalog_keys[dm_wf.task_id.strip().strip("/")] = dm_key
        logger.info(f"Gold Data Mart 카탈로그 발행 완료: s3://{bucket_name}/{dm_key}")
    return {"catalog_key": catalog_key, "data_mart_catalog_keys": data_mart_catalog_keys}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Silver·Gold 카탈로그 메타데이터 발행 CLI 진입점.

    Args:
        argv (Sequence[str] | None, optional): 파싱할 CLI 인자 목록. ``None``이면 ``sys.argv[1:]`` 사용.

    Returns:
        dict[str, Any]: 실행된 레이어별 발행 키 매핑(예: ``{"silver": {...}, "gold": {...}}``).

    Raises:
        ConfigurationError: 설정·시크릿 로드 또는 카탈로그 CSV 검증 실패 시.
        ReaderError: S3 스캔·Parquet 판독 실패 시.
        LoaderError: S3 카탈로그 업로드 실패 시.
    """
    # 1. CLI 인자 파싱(--layer: all/silver/gold)
    parser = argparse.ArgumentParser(description="Silver·Gold 카탈로그 메타데이터 생성 및 S3 발행")
    parser.add_argument("--layer", choices=(_LAYER_ALL, _LAYER_SILVER, _LAYER_GOLD), default=_LAYER_ALL, help="대상 레이어 (기본값: all)")
    args = parser.parse_args(argv)

    # 2. 파이프라인 설정·로깅 정책·S3 시크릿 초기화
    config = load_config(domains=["pipeline"])
    log_cfg = config.global_config.logging
    LogManager.configure(
        level=log_cfg.level, log_dir=config.global_config.paths.log_dir, filename=log_cfg.filename,
        enable_file_handler=log_cfg.enable_file_handler, console_format=log_cfg.console_format,
    )
    s3_settings = S3Settings()

    # 3. 선택된 레이어 카탈로그 발행 및 결과 반환
    published: dict[str, Any] = {}
    if args.layer in (_LAYER_ALL, _LAYER_SILVER):
        published[_LAYER_SILVER] = publish_silver_catalog(config, s3_settings)
    if args.layer in (_LAYER_ALL, _LAYER_GOLD):
        published[_LAYER_GOLD] = publish_gold_catalog(config, s3_settings)
    return published


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _schema_error(message: str, file_path: Path, key_name: str | None = None, exc: Exception | None = None) -> ConfigurationError:
    """카탈로그 CSV 스키마 검증 실패용 ConfigurationError를 생성한다."""
    # 1. 공통 SCHEMA_VALIDATION 오류 코드로 설정 예외 조립
    return ConfigurationError(message, key_name=key_name, file_path=file_path, error_code=ConfigErrorCode.SCHEMA_VALIDATION, original_exception=exc)


def _reader_error(message: str, bucket_name: str, exc: Exception, *, should_retry: bool, **ctx: Any) -> ReaderError:
    """S3·Parquet 판독 및 집계 실패용 ReaderError를 생성한다."""
    # 1. 버킷·추가 문맥과 재시도 가능 여부를 담아 ReaderError 조립
    return ReaderError(message=message, details={"bucket_name": bucket_name, **ctx}, original_exception=exc, should_retry=should_retry)


def _resolve_catalog_path(raw_path: str, project_root: Path, data_root: Path | None) -> Path:
    """카탈로그·거래소·마스터 CSV 경로를 절대 경로 또는 data_root·project_root 기준으로 해석한다."""
    # 1. 절대 경로 → data_root 치환('data/' 접두사) → project_root 순으로 해석
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    if data_root is not None and raw_path.startswith("data/"):
        resolved_data = data_root if data_root.is_absolute() else project_root / data_root
        return (resolved_data / raw_path.removeprefix("data/")).resolve()
    return (project_root / candidate).resolve()


def _read_csv_rows(csv_path: Path, csv_cache: _CsvCache) -> tuple[list[str], list[dict[str, str]]]:
    """CSV를 utf-8-sig 문자열로 캐시 판독하며 초과·누락 컬럼 행을 차단한다."""
    # 1. 캐시 조회 및 미스 시 파일 존재·UTF-8 파싱 수행
    if csv_path in csv_cache:
        return csv_cache[csv_path]
    if not csv_path.is_file():
        raise ConfigurationError(f"카탈로그 CSV 파일을 찾을 수 없습니다: {csv_path}", file_path=csv_path, error_code=ConfigErrorCode.FILE_NOT_FOUND)
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            fieldnames = list(reader.fieldnames) if reader.fieldnames is not None else []
            raw_rows = list(enumerate(reader, start=1)) if fieldnames else []
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ConfigurationError(
            f"카탈로그 CSV 파일 읽기 실패 ({csv_path}): {exc}", file_path=csv_path,
            error_code=ConfigErrorCode.YAML_LOAD_ERROR, original_exception=exc,
        ) from exc

    # 2. 행별 컬럼 수 정합성 검증·셀 공백 정리 후 캐시 저장
    rows: list[dict[str, str]] = []
    for row_index, row in raw_rows:
        if None in row or any(val is None for val in row.values()):
            reason = "초과" if None in row else "부족"
            raise _schema_error(f"카탈로그 CSV('{csv_path}') {row_index}행 컬럼 수가 헤더보다 {reason}합니다.", csv_path)
        rows.append({key: val.strip() for key, val in row.items()})
    csv_cache[csv_path] = (fieldnames, rows)
    return fieldnames, rows


def _load_lookup_csv(
    raw_path: str | None, key_column: str | None, label: str,
    project_root: Path, data_root: Path | None, csv_cache: _CsvCache,
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """선택적 참조 CSV(거래소·마스터)를 캐시 로드해 지정 키 컬럼 기준 매핑을 반환한다."""
    # 1. 미설정 시 빈 결과 반환, 설정 시 키 컬럼 존재 검증 후 인덱싱
    if not raw_path or not key_column:
        return [], {}
    target_path = _resolve_catalog_path(raw_path, project_root, data_root)
    headers, rows = _read_csv_rows(target_path, csv_cache)
    if key_column not in headers:
        raise _schema_error(f"{label} CSV('{raw_path}')에 키 컬럼 '{key_column}'이 없습니다.", target_path, key_column)
    return headers, {row[key_column]: row for row in rows if row.get(key_column)}


def _validate_static_headers(
    catalog: SourceCatalogConfig, base_headers: set[str],
    exchange_headers: Sequence[str], id_source_col: str, csv_path: Path,
) -> None:
    """카탈로그 CSV에 선언된 필수 헤더 컬럼 존재 여부를 1회 검증한다."""
    # 1. 조인 포함 헤더 집합에서 선언된 필수·필터 컬럼 누락 차단
    joined_headers = base_headers | set(exchange_headers)
    required: list[tuple[str | None, str]] = [
        (catalog.enabled_column, "enabled"), (catalog.schedule_group_column, "schedule_group"),
        (catalog.canonical_key_column, "canonical_key"), (catalog.job_id_column, _COL_JOB_ID),
        (id_source_col, _COL_JOB_ID), *((col, "filter") for col in catalog.filter),
    ]
    for col_name, role in required:
        if col_name is not None and col_name not in joined_headers:
            raise _schema_error(f"카탈로그 CSV('{catalog.file}')에 {role} 컬럼 '{col_name}'이 없습니다.", csv_path, col_name)


def _matches_filter(row: Mapping[str, str], filter_spec: Mapping[str, str | Sequence[str]], available_columns: set[str] | None) -> bool:
    """카탈로그 행이 소스의 정적 filter 조건을 모두 만족하는지 판정한다."""
    # 1. 부분 헤더 모드에서는 보유 컬럼만 검사하며 문자열 일치 또는 시퀀스 포함 여부 판정
    for col_name, expected in filter_spec.items():
        if available_columns is not None and col_name not in available_columns:
            continue
        actual = row[col_name]
        if (actual != expected) if isinstance(expected, str) else (actual not in expected):
            return False
    return True


def _parse_release_lag_days(raw_value: str | None, default_lag: int, file_label: str, row_index: int, csv_path: Path) -> int:
    """행별 release_lag_days 문자열을 비음수 정수로 파싱하고 공백 시 소스 기본값으로 폴백한다."""
    # 1. 공백 폴백 후 정수 변환 및 음수 차단
    if not raw_value:
        return default_lag
    try:
        parsed = int(raw_value)
    except ValueError as exc:
        raise _schema_error(f"카탈로그 '{file_label}' {row_index}행 release_lag_days('{raw_value}')는 정수여야 합니다.", csv_path, "release_lag_days", exc) from exc
    if parsed < 0:
        raise _schema_error(f"카탈로그 '{file_label}' {row_index}행 release_lag_days({parsed})는 0 이상이어야 합니다.", csv_path, "release_lag_days")
    return parsed


def _build_static_entry(
    source_id: str, source: SourceEndpointConfig, enriched: Mapping[str, str],
    master_lookup: Mapping[str, Mapping[str, str]], id_source_col: str, row_index: int, csv_path: Path,
) -> dict[str, Any]:
    """조인·필터링된 단일 카탈로그 행과 마스터·소스 메타로 정적 엔트리 딕셔너리를 조립한다."""
    # 1. 식별자·정규 키·스케줄 그룹·활성 플래그·마스터 설명 조회
    catalog = source.catalog
    raw_key = enriched.get(id_source_col, "")
    if not raw_key:
        raise _schema_error(f"카탈로그 '{catalog.file}' {row_index}행 식별자 컬럼 '{id_source_col}' 값이 비어 있습니다.", csv_path, id_source_col)
    job_id = raw_key if catalog.job_id_column is not None else f"{source_id}_{raw_key.lower()}"
    canonical_key = enriched.get(catalog.canonical_key_column, "") if catalog.canonical_key_column is not None else raw_key
    schedule_group = enriched.get(catalog.schedule_group_column, "") if catalog.schedule_group_column is not None else (source.schedule_group or "")
    row_active = enriched[catalog.enabled_column].lower() in {"true", "1", "yes", "y"} if catalog.enabled_column is not None else True
    master_row = master_lookup.get(canonical_key, {})

    # 2. 마스터 우선 설명 필드와 소스·행 메타 결합 반환
    return {
        _COL_JOB_ID: job_id, "canonical_key": canonical_key,
        "name": master_row.get("name") or enriched.get("name", ""),
        "domain": str(source.asset_class), "instrument_type": str(source.instrument_type or ""),
        "provider": str(source.provider), "source_id": source_id,
        "schedule_group": schedule_group, "frequency": str(source.frequency),
        "units": master_row.get("units") or enriched.get("units", ""),
        "seasonal_adjustment": master_row.get("seasonal_adjustment") or enriched.get("seasonal_adjustment", ""),
        "release_lag_days": _parse_release_lag_days(enriched.get("release_lag_days"), int(source.release_lag_days), catalog.file, row_index, csv_path),
        "tier": enriched.get("tier", ""), "is_active": bool(source.enabled) and row_active,
    }


def _expand_static_source_entries(
    source_id: str, source: SourceEndpointConfig, project_root: Path, data_root: Path | None, csv_cache: _CsvCache,
) -> list[dict[str, Any]]:
    """단일 소스의 카탈로그 CSV와 선택적 거래소·마스터 CSV를 결합해 정적 엔트리 목록을 생성한다."""
    # 1. 카탈로그 CSV 로드 및 필수 헤더 Fail-Fast 검증(유효 헤더 전용 빈 CSV는 검증 후 0건 반환)
    catalog = source.catalog
    csv_path = _resolve_catalog_path(catalog.file, project_root, data_root)
    fieldnames, rows = _read_csv_rows(csv_path, csv_cache)
    base_headers = set(fieldnames)
    if catalog.exchange_column is not None and catalog.exchange_column not in base_headers:
        raise _schema_error(f"카탈로그 CSV('{catalog.file}')에 거래소 조인 컬럼 '{catalog.exchange_column}'이 없습니다.", csv_path, catalog.exchange_column)
    exchange_headers, exchange_lookup = _load_lookup_csv(catalog.exchanges_file, catalog.exchange_column, "거래소 참조", project_root, data_root, csv_cache)
    _, master_lookup = _load_lookup_csv(catalog.master_file, catalog.master_key_column, "마스터", project_root, data_root, csv_cache)
    id_source_col = (
        catalog.job_id_column if catalog.job_id_column is not None
        else ("ticker" if "ticker" in base_headers else next(iter(catalog.param_columns.values())))
    )
    _validate_static_headers(catalog, base_headers, exchange_headers, id_source_col, csv_path)
    if not rows:
        return []
    has_joined_filter = any(col_name not in base_headers for col_name in catalog.filter)

    # 2. 1차 필터 → 거래소 조인 → 2차 필터 → 정적 엔트리 조립
    entries: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows, start=1):
        if not _matches_filter(row, catalog.filter, base_headers):
            continue
        enriched = _join_exchange_row(row, catalog, exchange_lookup, row_index, csv_path)
        if has_joined_filter and not _matches_filter(enriched, catalog.filter, None):
            continue
        entries.append(_build_static_entry(source_id, source, enriched, master_lookup, id_source_col, row_index, csv_path))
    return entries


def _join_exchange_row(
    row: dict[str, str], catalog: SourceCatalogConfig,
    exchange_lookup: Mapping[str, Mapping[str, str]], row_index: int, csv_path: Path,
) -> Mapping[str, str]:
    """거래소 조인이 설정된 경우 해당 행에 거래소 참조 컬럼을 병합한다."""
    # 1. 거래소 조인 미설정 시 원본 반환, 설정 시 코드 존재 검증 후 원본 우선 병합
    if catalog.exchange_column is None:
        return row
    exchange_key = row[catalog.exchange_column]
    if not exchange_key or exchange_key not in exchange_lookup:
        raise _schema_error(
            f"카탈로그 '{catalog.file}' {row_index}행 거래소 코드 '{exchange_key}'가 '{catalog.exchanges_file}'에 없습니다.",
            csv_path, catalog.exchange_column,
        )
    return {**exchange_lookup[exchange_key], **row}


def _merge_static_entry(entries_by_id: dict[str, dict[str, Any]], entry: Mapping[str, Any]) -> None:
    """정적 엔트리를 최초 등장·활성(is_active=True) 우선 규칙으로 job_id 맵에 병합한다."""
    # 1. 신규 job_id 삽입 또는 기존 비활성 항목을 신규 활성 항목으로 교체
    job_id = str(entry[_COL_JOB_ID])
    existing = entries_by_id.get(job_id)
    if existing is None or (bool(entry.get("is_active")) and not bool(existing.get("is_active"))):
        entries_by_id[job_id] = dict(entry)


def _build_silver_series_row(job_id: str, meta: Mapping[str, Any] | None, stats: Mapping[str, Any] | None, generated_at: str) -> dict[str, Any]:
    """단일 job_id의 정적 메타와 적재 통계를 결합해 series.csv 20컬럼 레코드를 조립한다."""
    # 1. 적재 건수·결측률·폴백 도메인 산출(미적재 시 row_count=0, null_rate=None)
    meta_map = meta or {}
    stats_map = stats or {}
    row_count = int(stats_map.get("row_count", 0))
    null_count = int(stats_map.get("null_count", 0))
    raw_lag = meta_map.get("release_lag_days")
    inferred_domain = str(stats_map.get("domain") or "")

    # 2. 정적 메타(빈 domain은 적재 도메인 폴백, 고아 지표는 기본값)와 집계값 결합
    return {
        _COL_JOB_ID: job_id, "canonical_key": str(meta_map.get("canonical_key") or ""),
        "name": str(meta_map.get("name") or ""), "domain": str(meta_map.get("domain") or "") or inferred_domain,
        "instrument_type": str(meta_map.get("instrument_type") or ""), "provider": str(meta_map.get("provider") or ""),
        "source_id": str(meta_map.get("source_id") or ""), "schedule_group": str(meta_map.get("schedule_group") or ""),
        "frequency": str(meta_map.get("frequency") or ""), "units": str(meta_map.get("units") or ""),
        "seasonal_adjustment": str(meta_map.get("seasonal_adjustment") or ""),
        "release_lag_days": int(raw_lag) if raw_lag not in (None, "") else 0,
        "tier": str(meta_map.get("tier") or ""), "is_active": bool(meta_map.get("is_active", False)),
        "min_trade_date": stats_map.get("min_trade_date"), "max_trade_date": stats_map.get("max_trade_date"),
        "row_count": row_count, "null_rate": round(null_count / row_count, 6) if row_count > 0 else None,
        "invalid_quality_rows": int(stats_map.get("invalid_quality_rows", 0)), "updated_at": generated_at,
    }


def _order_table_names(names: Iterable[str], preferred_order: Sequence[str]) -> list[str]:
    """테이블명 집합을 표준 우선 순서대로 배치하고 추가 테이블명은 사전순으로 뒤에 붙인다."""
    # 1. 표준 순서 교집합 후 미포함 키 사전순 결합
    name_set = set(names)
    return [*(n for n in preferred_order if n in name_set), *sorted(name_set - set(preferred_order))]


def _new_table_state(**extra: Any) -> dict[str, Any]:
    """Silver·Gold 공용 테이블 온라인 집계용 초기 상태 딕셔너리를 생성한다."""
    # 1. 공통 스키마·건수·날짜 경계 슬롯에 레이어별 추가 필드 병합
    return {"columns": {}, "row_count": 0, "min_trade_date": None, "max_trade_date": None, "file_count": 0, **extra}


def _resolve_layer_context(config: ConfigManager, dataset_key: str, s3_settings: S3Settings) -> tuple[PipelineConfig, Any, str, str]:
    """pipeline 도메인 존재를 검증하고 대상 레이어의 S3 클라이언트·버킷·프리픽스를 반환한다."""
    # 1. pipeline 도메인 로드 여부 검증 및 S3 데이터셋·클라이언트 초기화
    if config.pipeline is None:
        raise ConfigurationError("카탈로그 발행 실패: pipeline 도메인이 로드된 ConfigManager가 필요합니다.", key_name="pipeline", error_code=ConfigErrorCode.DOMAIN_NOT_FOUND)
    dataset_cfg, backend_cfg = config.global_config.storage.resolve_s3_dataset(dataset_key)
    s3_client = create_boto3_s3_client(backend_cfg.region, s3_settings, io_policy=backend_cfg.io_policy)
    return config.pipeline, s3_client, dataset_cfg.bucket_name, normalize_s3_prefix(dataset_cfg.prefix, allow_empty=True)


def _join_s3_key(*parts: str) -> str:
    """비어 있지 않은 S3 경로 세그먼트를 정규화해 단일 슬래시('/')로 결합한다."""
    # 1. 각 세그먼트의 선·후행 슬래시를 제거한 뒤 비공백 항목만 결합
    return "/".join(seg for raw in parts if (seg := normalize_s3_prefix(raw, allow_empty=True)))


def _list_parquet_keys(s3_client: Any, bucket_name: str, scan_prefix: str, base_prefix: str) -> list[str]:
    """list_objects_v2 페이지네이터로 제어 경로(_manifests, _catalog)를 제외한 .parquet 키를 조회한다."""
    # 1. 후행 슬래시 부여로 인접 프리픽스 충돌 차단 후 페이지네이션 키 수집
    normalized_scan = f"{scan_prefix}/" if scan_prefix and not scan_prefix.endswith("/") else scan_prefix
    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        raw_keys = [
            str(obj.get("Key", ""))
            for page in paginator.paginate(Bucket=bucket_name, Prefix=normalized_scan)
            for obj in page.get("Contents", ())
        ]
    except (BotoCoreError, ClientError, OSError) as exc:
        raise _reader_error(f"S3 Parquet 목록 조회 실패 (s3://{bucket_name}/{normalized_scan}): {exc}", bucket_name, exc, should_retry=True, prefix=normalized_scan) from exc

    # 2. .parquet 확장자 선별 및 _manifests·_catalog 세그먼트 제외 후 사전순 정렬
    base_strip = f"{base_prefix}/" if base_prefix else ""
    excluded = frozenset({"_manifests", _CATALOG_DIR})
    return sorted(
        key for key in raw_keys
        if key.startswith(normalized_scan) and key.endswith(".parquet") and not excluded.intersection(key.removeprefix(base_strip).split("/"))
    )


def _scan_parquet_into_table_state(
    s3_client: Any, bucket_name: str, s3_key: str, desired_cols: Sequence[str], table_state: dict[str, Any],
) -> tuple[pd.DataFrame | None, pd.Series | None]:
    """단일 S3 Parquet를 프루닝 판독하고 공통 테이블 상태(스키마·건수·날짜 경계)를 갱신한다."""
    # 1. S3 오브젝트 바이트 다운로드 및 스트림 안전 종료
    try:
        with contextlib.closing(s3_client.get_object(Bucket=bucket_name, Key=s3_key)["Body"]) as body:
            raw_bytes = body.read()
    except (BotoCoreError, ClientError, OSError) as exc:
        raise _reader_error(f"S3 Parquet 오브젝트 조회 실패 ({s3_key}): {exc}", bucket_name, exc, should_retry=True, s3_key=s3_key) from exc

    # 2. 스키마 추출(pa.null() 덮어쓰기 차단)·핵심 컬럼 프루닝·trade_date 경계 갱신
    try:
        buffer = io.BytesIO(raw_bytes)
        columns_map = {field.name: str(field.type) for field in pq.read_schema(buffer)}
        cols = table_state["columns"]
        for col, col_type in columns_map.items():
            if col_type != "null" or cols.get(col) in (None, "null"):
                cols[col] = col_type

        present_cols = [col for col in desired_cols if col in columns_map]
        buffer.seek(0)
        table_state["file_count"] += 1
        if not present_cols:
            table_state["row_count"] += int(pq.read_metadata(buffer).num_rows)
            return None, None
        arrow_table = pq.read_table(buffer, columns=present_cols)
        table_state["row_count"] += int(arrow_table.num_rows)
        if arrow_table.num_rows == 0:
            return None, None

        df = arrow_table.to_pandas(ignore_metadata=True)
        trade_dates = normalize_trade_date_series(df[COL_TRADE_DATE]) if COL_TRADE_DATE in df.columns else None
        if trade_dates is not None:
            _update_date_bounds(table_state, _format_iso_date(trade_dates.min()), _format_iso_date(trade_dates.max()))
        return df, trade_dates
    except AriaError:
        raise
    except Exception as exc:
        raise _reader_error(f"Parquet 판독 또는 날짜 정규화 실패 ({s3_key}): {exc}", bucket_name, exc, should_retry=False, s3_key=s3_key) from exc


def _merge_silver_parquet_file(
    s3_client: Any, bucket_name: str, s3_key: str, domain: str,
    table_state: dict[str, Any], series_summaries: dict[str, dict[str, Any]], seen_job_ids: set[str],
) -> None:
    """단일 Silver Parquet 파일의 프루닝 집계 결과를 도메인·지표 상태에 온라인 누적한다."""
    # 1. 공통 스캔 헬퍼로 핵심 컬럼 프루닝 판독 및 스키마·행 수·날짜 경계 갱신
    metric_col = "value" if domain == "macro" else "close"
    df, trade_dates = _scan_parquet_into_table_state(
        s3_client, bucket_name, s3_key, (COL_TRADE_DATE, _COL_JOB_ID, "is_quality_valid", metric_col), table_state
    )
    if df is None:
        return

    # 2. 품질 불량 건수 및 job_id별 지표 통계를 온라인 머지(예외 시 ReaderError 래핑)
    try:
        is_invalid = ~df["is_quality_valid"].eq(True).to_numpy(dtype=bool, na_value=False) if "is_quality_valid" in df.columns else None
        if is_invalid is not None:
            table_state["invalid_quality_rows"] += int(is_invalid.sum())
        if _COL_JOB_ID not in df.columns:
            return
        stats_frame = pd.DataFrame({
            _COL_JOB_ID: df[_COL_JOB_ID],
            "_is_null": df[metric_col].isna().to_numpy(dtype=bool) if metric_col in df.columns else False,
            "_is_invalid": is_invalid if is_invalid is not None else False,
        })
        agg_spec: dict[str, tuple[str, str]] = {"row_count": (_COL_JOB_ID, "size"), "null_count": ("_is_null", "sum"), "invalid_quality_rows": ("_is_invalid", "sum")}
        if trade_dates is not None:
            stats_frame["_trade_date"] = trade_dates
            agg_spec.update(min_date=("_trade_date", "min"), max_date=("_trade_date", "max"))
        for row in stats_frame.groupby(_COL_JOB_ID, sort=False, observed=True, dropna=True).agg(**agg_spec).itertuples(index=True, name=None):
            if not (job_id := str(row[0]).strip()):
                continue
            seen_job_ids.add(job_id)
            min_d = _format_iso_date(row[4]) if trade_dates is not None else None
            max_d = _format_iso_date(row[5]) if trade_dates is not None else None
            existing = series_summaries.setdefault(
                job_id,
                {"domain": domain, "min_trade_date": None, "max_trade_date": None, "row_count": 0, "null_count": 0, "invalid_quality_rows": 0},
            )
            existing["row_count"] += int(row[1])
            existing["null_count"] += int(row[2])
            existing["invalid_quality_rows"] += int(row[3])
            _update_date_bounds(existing, min_d, max_d)
    except AriaError:
        raise
    except Exception as exc:
        raise _reader_error(f"Silver Parquet 지표 집계 실패 ({s3_key}): {exc}", bucket_name, exc, should_retry=False, s3_key=s3_key) from exc


def _merge_gold_parquet_file(
    s3_client: Any, bucket_name: str, s3_key: str, key_col: str, table_state: dict[str, Any], entities: set[str],
) -> None:
    """단일 Gold Parquet 파일의 프루닝 집계 결과를 테이블 상태와 고유 엔티티 집합에 누적한다."""
    # 1. 공통 스캔 헬퍼로 trade_date·키 컬럼 프루닝 판독 및 공통 상태 갱신
    df, _ = _scan_parquet_into_table_state(s3_client, bucket_name, s3_key, (COL_TRADE_DATE, key_col), table_state)
    if df is None or key_col not in df.columns:
        return

    # 2. 고유 엔티티 ID 온라인 누적(예외 시 ReaderError 래핑)
    try:
        entities.update(entity for raw in df[key_col].dropna().unique() if (entity := str(raw).strip()))
    except AriaError:
        raise
    except Exception as exc:
        raise _reader_error(f"Gold Parquet 엔티티 집계 실패 ({s3_key}): {exc}", bucket_name, exc, should_retry=False, s3_key=s3_key) from exc


def _resolve_gold_column_roles(table_name: str, columns: Mapping[str, Any]) -> dict[str, str]:
    """Gold Feature Store 테이블 유형별 계약 스키마 기준으로 존재하는 컬럼의 역할을 매핑한다."""
    # 1. 빈 스키마 조기 반환 및 도메인·교차 도메인별 역할 기준 테이블 선택
    if not columns:
        return {}
    if table_name in OHLCV_SILVER_DOMAINS:
        role_map = OHLCV_COLUMN_ROLES
    elif table_name == "macro":
        role_map = MACRO_COLUMN_ROLES
    elif table_name == FEATURE_STORE_TABLE_CROSS_DOMAIN:
        role_map = {
            COL_TRADE_DATE: "key",
            _COL_FEATURE_ID: "key",
            "available_at": "key",
            "category": "key",
            "value": "model_feature",
        }
    else:
        return {}
    return {col: role_map[col] for col in columns if col in role_map}


def _publish_single_data_mart_catalog(
    *,
    s3_client: Any,
    bucket_name: str,
    base_prefix: str,
    workflow: GoldDataMartWorkflowConfig,
    generated_at: str,
) -> str:
    """단일 Gold Data Mart 워크플로우의 3대 테이블을 프루닝 집계해 태스크 catalog.json을 발행한다."""
    # 1. features/targets/masks별 최소 프루닝 컬럼셋으로 온라인 집계 실행
    clean_dm_subpath = normalize_s3_prefix(workflow.target_subpath, allow_empty=True)
    clean_task_id = workflow.task_id.strip().strip("/")
    table_summaries: dict[str, dict[str, Any]] = {}
    for table_name in DATA_MART_CATALOG_TABLES:
        extra_state: dict[str, Any] = {}
        if table_name == _DATA_MART_TABLE_TARGETS:
            extra_state = {"latest_confirmed_target_date": None, "max_target_end_date": None}
        elif table_name == _DATA_MART_TABLE_MASKS:
            extra_state = {"avg_missing_feature_ratio": None, "max_long_missing_feature_count": None}
        table_state = _new_table_state(**extra_state)
        mask_acc: dict[str, float | int] = {"sum": 0.0, "count": 0}

        scan_prefix = _join_s3_key(base_prefix, clean_dm_subpath, clean_task_id, table_name)
        for s3_key in _list_parquet_keys(s3_client, bucket_name, scan_prefix, base_prefix):
            _merge_data_mart_parquet_file(
                s3_client, bucket_name, s3_key, table_name, table_state, mask_acc
            )
        if table_name == _DATA_MART_TABLE_MASKS and mask_acc["count"] > 0:
            table_state["avg_missing_feature_ratio"] = round(
                float(mask_acc["sum"]) / int(mask_acc["count"]), 6
            )
        table_summaries[table_name] = table_state

    # 2. Data Mart 스냅샷 조립 및 단일 PUT 발행
    dm_payload = build_data_mart_catalog_snapshot(
        table_summaries,
        task_id=clean_task_id,
        entity_id=workflow.entity_id,
        generated_at=generated_at,
        target_subpath=clean_dm_subpath,
    )
    dm_key = _join_s3_key(base_prefix, clean_dm_subpath, clean_task_id, _GOLD_CATALOG_TAIL)
    _put_s3_json(s3_client, bucket_name, dm_key, dm_payload)
    return dm_key


def _merge_data_mart_parquet_file(
    s3_client: Any,
    bucket_name: str,
    s3_key: str,
    table_name: str,
    table_state: dict[str, Any],
    mask_acc: dict[str, float | int],
) -> None:
    """단일 Gold Data Mart Parquet 파일의 최소 프루닝 컬럼을 판독해 테이블 상태에 온라인 누적한다."""
    # 1. 테이블 유형별 최소 프루닝 컬럼 결정(features는 trade_date만 판독해 대용량 Wide 디코딩 차단)
    if table_name == _DATA_MART_TABLE_TARGETS:
        desired_cols: tuple[str, ...] = (COL_TRADE_DATE, "target_end_date", "is_confirmed")
    elif table_name == _DATA_MART_TABLE_MASKS:
        desired_cols = (COL_TRADE_DATE, "missing_feature_ratio", "long_missing_feature_count")
    else:
        desired_cols = (COL_TRADE_DATE,)

    df, trade_dates = _scan_parquet_into_table_state(
        s3_client, bucket_name, s3_key, desired_cols, table_state
    )
    if df is None:
        return

    # 2. targets·masks 전용 품질/확정 메트릭 온라인 머지(예외 시 ReaderError 래핑)
    try:
        if table_name == _DATA_MART_TABLE_TARGETS:
            if trade_dates is not None and "is_confirmed" in df.columns:
                confirmed_mask = df["is_confirmed"].eq(True).to_numpy(dtype=bool, na_value=False)
                if confirmed_mask.any():
                    confirmed_max = _format_iso_date(trade_dates.loc[confirmed_mask].max())
                    if confirmed_max is not None and (
                        table_state["latest_confirmed_target_date"] is None
                        or confirmed_max > table_state["latest_confirmed_target_date"]
                    ):
                        table_state["latest_confirmed_target_date"] = confirmed_max
            if "target_end_date" in df.columns:
                end_dates = normalize_trade_date_series(df["target_end_date"]).dropna()
                if not end_dates.empty:
                    max_end = _format_iso_date(end_dates.max())
                    if max_end is not None and (
                        table_state["max_target_end_date"] is None
                        or max_end > table_state["max_target_end_date"]
                    ):
                        table_state["max_target_end_date"] = max_end
        elif table_name == _DATA_MART_TABLE_MASKS:
            if "missing_feature_ratio" in df.columns:
                ratios = pd.to_numeric(df["missing_feature_ratio"], errors="coerce")
                valid_ratios = [float(v) for v in ratios.dropna() if math.isfinite(float(v))]
                if valid_ratios:
                    mask_acc["sum"] = float(mask_acc["sum"]) + sum(valid_ratios)
                    mask_acc["count"] = int(mask_acc["count"]) + len(valid_ratios)
            if "long_missing_feature_count" in df.columns:
                counts = pd.to_numeric(df["long_missing_feature_count"], errors="coerce")
                valid_counts = [int(v) for v in counts.dropna() if math.isfinite(float(v))]
                if valid_counts:
                    candidate_max = max(valid_counts)
                    current_max = table_state["max_long_missing_feature_count"]
                    if current_max is None or candidate_max > current_max:
                        table_state["max_long_missing_feature_count"] = candidate_max
    except AriaError:
        raise
    except Exception as exc:
        raise _reader_error(
            f"Gold Data Mart Parquet 집계 실패 ({s3_key}): {exc}",
            bucket_name,
            exc,
            should_retry=False,
            s3_key=s3_key,
        ) from exc


def _format_iso_date(value: Any) -> str | None:
    """날짜·타임스탬프 스칼라를 YYYY-MM-DD 문자열로 변환하고 결측(NaT/None) 시 None을 반환한다."""
    # 1. 결측값은 None, 유효값은 ISO 날짜 문자열 반환
    return None if (value is None or pd.isna(value)) else pd.Timestamp(value).strftime("%Y-%m-%d")


def _update_date_bounds(target: dict[str, Any], min_date: str | None, max_date: str | None) -> None:
    """대상 딕셔너리의 min_trade_date·max_trade_date ISO 문자열 경계를 제자리에서 확장한다."""
    # 1. ISO 날짜 문자열 사전순 비교로 최소·최대 경계 갱신
    if min_date is not None and (target["min_trade_date"] is None or min_date < target["min_trade_date"]):
        target["min_trade_date"] = min_date
    if max_date is not None and (target["max_trade_date"] is None or max_date > target["max_trade_date"]):
        target["max_trade_date"] = max_date


def _put_s3_json(s3_client: Any, bucket_name: str, s3_key: str, payload: Mapping[str, Any]) -> None:
    """딕셔너리를 엄격 UTF-8 JSON(NaN 비허용)으로 직렬화해 S3 단일 PUT으로 저장한다."""
    # 1. UTF-8 JSON 직렬화(직렬화 오류는 재시도 불가 LoaderError 래핑) 후 PUT 위임
    try:
        body = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LoaderError(
            message=f"카탈로그 JSON 직렬화 실패 ({s3_key}): {exc}",
            details={"bucket_name": bucket_name, "s3_key": s3_key}, original_exception=exc, should_retry=False,
        ) from exc
    _put_s3_object(s3_client, bucket_name, s3_key, body, "application/json")


def _put_s3_object(s3_client: Any, bucket_name: str, s3_key: str, body: bytes, content_type: str) -> None:
    """바이트 페이로드를 지정된 Content-Type으로 S3에 단일 PUT 저장한다."""
    # 1. PutObject 실행 및 S3 전송 오류 재시도 가능 LoaderError 래핑
    try:
        s3_client.put_object(Bucket=bucket_name, Key=s3_key, Body=body, ContentType=content_type)
    except (BotoCoreError, ClientError, OSError) as exc:
        raise LoaderError(
            message=f"카탈로그 S3 저장 실패 ({s3_key}): {exc}",
            details={"bucket_name": bucket_name, "s3_key": s3_key}, original_exception=exc, should_retry=True,
        ) from exc


if __name__ == "__main__":
    main()
