"""Gold Feature Store 물리 테이블로부터 선행 편향 없는 Gold Data Mart 3테이블을 조립하는 순수 함수 엔진."""

from __future__ import annotations

import datetime
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.builder.feature_store_builder import FEATURE_STORE_TABLE_CROSS_DOMAIN
from src.builder.silver_table_builder import (
    OHLCV_SILVER_DOMAINS,
    SILVER_DOMAINS,
    _normalize_boundary_timestamp,
)
from src.common.dates import (
    KRX_CLOSE_HOUR_KST,
    krx_market_cutoff_kst,
    normalize_datetime_series,
    normalize_trade_date_series,
)
from src.config.schemas.pipeline.data_mart import BoundedLevelAllowlistConfig
from src.exceptions import BuilderError
from src.feature.mart import (
    BENCHMARK_RELATIVE_METRICS,
    compute_benchmark_relative_features,
    compute_horizon_targets,
)
from src.feature.store import (
    INVESTOR_FLOW_CUM_SPECS,
    MACRO_DAILY_ONLY_COLS,
    MACRO_MODEL_FEATURE_COLS,
    MACRO_NON_DAILY_ONLY_COLS,
    OHLCV_MODEL_FEATURE_COLS,
)
from src.preprocessor.preprocessor_service import PreprocessorService
from src.preprocessor.tasks._common import POSITIVE_PRICE_SUFFIXES, identify_hidden_zero_mask

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# Gold Data Mart 출력 테이블·PK·진단 마스크 고정 스키마 계약 (외부 파이프라인 공용 SSOT)
DATA_MART_TABLE_FEATURES: str = "features"  # 학습·추론용 Wide 정제 피처 테이블명
DATA_MART_TABLE_TARGETS: str = "targets"  # 소급 확정 미래 예측 타겟 테이블명
DATA_MART_TABLE_MASKS: str = "masks"  # 평가 거래일별 전처리 품질·결측 진단 테이블명
DATA_MART_TABLES: tuple[str, ...] = (  # Gold Data Mart 표준 3대 출력 테이블 순서
    DATA_MART_TABLE_FEATURES,
    DATA_MART_TABLE_TARGETS,
    DATA_MART_TABLE_MASKS,
)
DATA_MART_PK_COLS: tuple[str, str] = ("trade_date", "entity_id")  # Data Mart 공통 복합 기본키
DATA_MART_MASK_COLS: tuple[str, ...] = (  # masks/ 테이블 고정 9컬럼 출력 스키마
    "trade_date",
    "entity_id",
    "total_feature_count",
    "missing_feature_ratio",
    "long_missing_feature_count",
    "imputed_feature_count",
    "clipped_feature_count",
    "target_sample_weight",
    "long_missing_features",
)

# 교차 도메인·이상치 보호 공용 내부 상수
_CALENDAR_FEATURE_IDS: tuple[str, ...] = (  # 공통 달력 피처 4종(스키마 순서·이상치 보호 공용)
    "month_sin",
    "month_cos",
    "is_month_end",
    "is_quarter_end",
)


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
@dataclass(frozen=True)
class StaticMartSchema:
    """날짜와 무관하게 100% 결정론적으로 확정되는 Gold Data Mart 정적 스키마 DTO.

    Attributes:
        domain_columns (dict[str, dict[str, tuple[str, ...]]]): 도메인별 ``{job_id: (col, ...)}`` 피처 목록.
        cross_domain_ids (tuple[str, ...]): ``cross_domain`` 테이블 ``feature_id`` 결정론적 순서.
        benchmark_relative_jobs (tuple[str, ...]): 벤치마크 상대 강도 피처 대상 ``job_id`` 오름차순 목록.
        feature_columns (tuple[str, ...]): 최종 ``features/`` 피처 컬럼 전체 순서(PK 제외).
        skip_outlier_cols (frozenset[str]): 이상치 클리핑 제외 컬럼 집합(비일간 거시·달력·비일간 교차지표).
    """

    domain_columns: dict[str, dict[str, tuple[str, ...]]]
    cross_domain_ids: tuple[str, ...]
    benchmark_relative_jobs: tuple[str, ...]
    feature_columns: tuple[str, ...]
    skip_outlier_cols: frozenset[str]


def resolve_static_mart_schema(
    catalog_entries: Sequence[Mapping[str, Any]],
    source_raw_cols: Mapping[str, Collection[str]],
    *,
    indicators: Mapping[str, Any] | None = None,
    domains: Sequence[str] = ("macro", "market", "commodity", "crypto"),
    entity_id: str = "KOSPI",
    anchor_job_id: str = "kis_kospi_daily",
    bounded_level_allowlist: BoundedLevelAllowlistConfig | Mapping[str, Any] | None = None,
    benchmark_relative_tier: str = "core",
) -> StaticMartSchema:
    """정적 카탈로그·원천 스키마·지표 선언만으로 날짜 무관 결정론적 Data Mart 스키마를 산출한다.

    실제 관측 데이터의 존재 여부나 날짜 범위에 의존하지 않으므로 과거 백필(RANGE)과
    일간 증분(TODAY) 간 스키마 드리프트(Schema Drift)를 원천 차단한다. 구조적 All-NaN
    파생 피처(선물 슬롯, 미제공 OHLCV/거래량/거래대금 파생, 거시 주기 불일치 피처)를
    정적으로 배제하고, ``bounded_level_allowlist``에 부합하는 유계 원시 레벨(``close``/``value``)만
    선별 허용하며, 비일간 거시·달력·비일간 교차 지표를 이상치 클리핑 보호 집합에 등록한다.

    Args:
        catalog_entries (Sequence[Mapping[str, Any]]): 정적 메타 카탈로그 엔트리 시퀀스.
        source_raw_cols (Mapping[str, Collection[str]]): ``source_id``별 원천 스키마 제공 컬럼 집합.
        indicators (Mapping[str, Any] | None, optional): 선언적 교차 도메인 지표 설정 매핑.
        domains (Sequence[str], optional): 마트에 편입할 대상 Silver 도메인 순서.
            기본값 ``("macro", "market", "commodity", "crypto")``.
        entity_id (str, optional): 타겟 엔티티 식별자(상대 강도 접두사 생성용). 기본값 ``"KOSPI"``.
        anchor_job_id (str, optional): 기준 벤치마크 ``job_id``(상대 강도 대상에서 자신 제외).
            기본값 ``"kis_kospi_daily"``.
        bounded_level_allowlist (BoundedLevelAllowlistConfig | Mapping[str, Any] | None, optional):
            유계 원시 레벨 허용 화이트리스트 설정.
        benchmark_relative_tier (str, optional): 벤치마크 상대 강도 피처 산출 대상 티어. 기본값 ``"core"``.

    Returns:
        StaticMartSchema: 도메인별 피처 맵, 교차 지표 ID, 상대 강도 대상, 전체 컬럼 순서,
            이상치 보호 컬럼 집합을 담은 불변 스키마 객체.

    Raises:
        BuilderError: 도메인·엔티티·앵커·허용 목록이 유효하지 않거나 중복 피처 컬럼이 감지된 경우.
    """
    # 1. 입력 파라미터(도메인·엔티티·앵커·티어·유계 허용 화이트리스트) 정규화 및 검증
    configured_domains = _normalize_domains(domains)
    clean_entity = _require_non_empty_str(entity_id, field_name="entity_id")
    clean_anchor = _require_non_empty_str(anchor_job_id, field_name="anchor_job_id")
    clean_tier = _require_non_empty_str(
        benchmark_relative_tier, field_name="benchmark_relative_tier"
    )
    allowlist = _coerce_bounded_allowlist(bounded_level_allowlist)

    # 2. 활성 엔트리 정제·정렬 및 도메인별(시세/거시) 정적 피처 컬럼·비일간 거시 집합 산출
    active_entries, all_non_daily_macro_jobs = _filter_and_sort_active_entries(
        catalog_entries,
        configured_domains=frozenset(configured_domains),
    )
    domain_columns: dict[str, dict[str, tuple[str, ...]]] = {
        domain: {} for domain in configured_domains
    }
    skip_outlier_cols: set[str] = set()
    benchmark_jobs: list[str] = []

    market_allow_keys = frozenset(allowlist.market.canonical_keys)
    macro_allow_units = frozenset(allowlist.macro.allowed_units)
    macro_allow_prefixes = tuple(allowlist.macro.allowed_job_prefixes)
    relative_domains = frozenset({"market", "commodity", "crypto"})

    for entry in active_entries:
        domain = str(entry["domain"]).strip().lower()
        job_id = str(entry["job_id"]).strip()
        if domain in OHLCV_SILVER_DOMAINS:
            selected_cols = _resolve_ohlcv_job_columns(
                entry,
                domain=domain,
                source_raw_cols=source_raw_cols,
                market_allow_keys=market_allow_keys,
            )
            if (
                domain in relative_domains
                and str(entry.get("tier") or "").strip() == clean_tier
                and job_id != clean_anchor
            ):
                benchmark_jobs.append(job_id)
        else:
            selected_cols, is_non_daily = _resolve_macro_job_columns(
                entry,
                job_id=job_id,
                macro_allow_units=macro_allow_units,
                macro_allow_prefixes=macro_allow_prefixes,
            )
            if is_non_daily:
                skip_outlier_cols.update(f"{job_id}__{col}" for col in selected_cols)
        domain_columns[domain][job_id] = selected_cols

    # 3. 교차 도메인 피처 ID 결정론적 순서 확정 및 달력·비일간 교차 지표 이상치 보호 등록
    cross_domain_ids = _resolve_cross_domain_ids(indicators)
    skip_outlier_cols.update(f"cross__{fid}" for fid in _CALENDAR_FEATURE_IDS)
    if indicators:
        for ind_id, ind_cfg in indicators.items():
            left_job, right_job = _extract_indicator_jobs(ind_cfg)
            if left_job in all_non_daily_macro_jobs or right_job in all_non_daily_macro_jobs:
                skip_outlier_cols.add(f"cross__{ind_id}")

    # 4. 최종 feature_columns 순서(도메인 순서 → cross__* → rel_*__*) 조립 및 중복 0건 검증
    rel_prefix = f"rel_{clean_entity.lower()}"
    benchmark_relative_jobs = tuple(benchmark_jobs)
    feature_columns = _assemble_static_feature_columns(
        configured_domains=configured_domains,
        domain_columns=domain_columns,
        cross_domain_ids=cross_domain_ids,
        benchmark_relative_jobs=benchmark_relative_jobs,
        rel_prefix=rel_prefix,
    )

    return StaticMartSchema(
        domain_columns=domain_columns,
        cross_domain_ids=cross_domain_ids,
        benchmark_relative_jobs=benchmark_relative_jobs,
        feature_columns=feature_columns,
        skip_outlier_cols=frozenset(skip_outlier_cols),
    )


def build_data_mart_tables(
    feature_store_frames: Mapping[str, pd.DataFrame],
    *,
    eval_start: datetime.date,
    eval_end: datetime.date,
    catalog_entries: Sequence[Mapping[str, Any]],
    source_raw_cols: Mapping[str, Collection[str]],
    indicators: Mapping[str, Any] | None = None,
    entity_id: str = "KOSPI",
    anchor_job_id: str = "kis_kospi_daily",
    domains: Sequence[str] = ("macro", "market", "commodity", "crypto"),
    forecast_horizon_days: int = 20,
    regime_window_days: int = 60,
    clamp_sigma: float = 3.0,
    bounded_level_allowlist: BoundedLevelAllowlistConfig | Mapping[str, Any] | None = None,
    benchmark_relative_tier: str = "core",
    preprocessor_service: PreprocessorService | None = None,
    preprocess_enabled: bool = True,
) -> dict[str, pd.DataFrame]:
    """Gold Feature Store 테이블들로부터 평가 구간 ``[eval_start, eval_end]``의 Gold Data Mart를 조립한다.

    모든 입력 테이블에 ``trade_date <= eval_end`` 및 ``available_at <= krx_market_cutoff_kst(eval_end)``
    선행 차단을 적용해 Look-ahead Bias를 원천 봉쇄한다. KRX 앵커 거래일 축을 기준으로
    소급 확정 타겟(``eval_start <= target_end_date <= eval_end``)과 그룹별 ``np.searchsorted``
    인과 As-Of Wide 피처·벤치마크 상대 강도 피처·인과 슬라이딩 전처리 결과 및 경량 진단
    마스크를 산출해 비어 있지 않은 테이블(``features``, ``targets``, ``masks``)만 반환한다.

    Args:
        feature_store_frames (Mapping[str, pd.DataFrame]): Gold Feature Store 테이블명
            (도메인명 및 ``"cross_domain"``)별 DataFrame 매핑.
        eval_start (datetime.date): 평가 구간 시작일(포함).
        eval_end (datetime.date): 평가 구간 종료일(포함) 겸 미래 차단 상한일.
        catalog_entries (Sequence[Mapping[str, Any]]): 정적 메타 카탈로그 엔트리 시퀀스.
        source_raw_cols (Mapping[str, Collection[str]]): ``source_id``별 원천 스키마 제공 컬럼 집합.
        indicators (Mapping[str, Any] | None, optional): 선언적 교차 도메인 지표 설정 매핑.
        entity_id (str, optional): 타겟 엔티티 식별자. 기본값 ``"KOSPI"``.
        anchor_job_id (str, optional): 거래일 축 및 타겟 기준 앵커 자산 ``job_id``.
            기본값 ``"kis_kospi_daily"``.
        domains (Sequence[str], optional): 마트에 편입할 Silver 도메인 순서.
            기본값 ``("macro", "market", "commodity", "crypto")``.
        forecast_horizon_days (int, optional): 미래 예측 시평(거래일). 기본값 20.
        regime_window_days (int, optional): 국면 적응형 표준화 롤링 윈도우(거래일). 기본값 60.
        clamp_sigma (float, optional): 표준화 타겟 극단치 클리핑 시그마 상하한. 기본값 3.0.
        bounded_level_allowlist (BoundedLevelAllowlistConfig | Mapping[str, Any] | None, optional):
            유계 원시 레벨 허용 화이트리스트 설정.
        benchmark_relative_tier (str, optional): 벤치마크 상대 강도 피처 산출 대상 티어. 기본값 ``"core"``.
        preprocessor_service (PreprocessorService | None, optional): 인과 슬라이딩 전처리 서비스 인스턴스.
        preprocess_enabled (bool, optional): 전처리 파이프라인 실행 여부. 기본값 ``True``.

    Returns:
        dict[str, pd.DataFrame]: 비어 있지 않은 Gold Data Mart 물리 테이블 매핑
            (``"features"``, ``"targets"``, ``"masks"`` 중 행이 1건 이상인 테이블).

    Raises:
        BuilderError: 날짜 경계·도메인·스키마·테이블 입력 계약 위반 시.
        RequiredColumnNotFoundError: 앵커 시계열에 필수 컬럼(``trade_date`` 또는 ``close``)이 누락된 경우.
        TargetGenerationError: 타겟 하이퍼파라미터 불변식 위반 또는 유효 양수 가격 전무 시.
        PreprocessorError: 하위 전처리 실행 중 도메인 예외 발생 시.
    """
    # 1. 평가 구간 경계·도메인·엔티티·앵커 파라미터 Fail-Fast 검증
    eval_start_ts = _normalize_boundary_timestamp(eval_start, field_name="eval_start")
    eval_end_ts = _normalize_boundary_timestamp(eval_end, field_name="eval_end")
    if eval_start_ts > eval_end_ts:
        raise BuilderError(
            message=(
                f"Data Mart 평가 시작일({eval_start_ts:%Y-%m-%d})이 "
                f"종료일({eval_end_ts:%Y-%m-%d})보다 늦습니다."
            ),
            details={"eval_start": str(eval_start), "eval_end": str(eval_end)},
            should_retry=False,
        )
    configured_domains = _normalize_domains(domains)
    clean_entity = _require_non_empty_str(entity_id, field_name="entity_id")
    clean_anchor = _require_non_empty_str(anchor_job_id, field_name="anchor_job_id")

    # 2. 정적 스키마 산출 및 전 테이블 KRX 16:00 KST 마감 컷오프 선행 차단
    schema = resolve_static_mart_schema(
        catalog_entries,
        source_raw_cols,
        indicators=indicators,
        domains=configured_domains,
        entity_id=clean_entity,
        anchor_job_id=clean_anchor,
        bounded_level_allowlist=bounded_level_allowlist,
        benchmark_relative_tier=benchmark_relative_tier,
    )
    filtered_tables = _filter_feature_store_up_to_date(
        feature_store_frames,
        eval_end_ts=eval_end_ts,
    )

    # 3. KRX 앵커 시계열 추출(부재 시 빈 결과 조기 반환) 및 평가 위치 산출
    anchor_df = _extract_anchor_series(filtered_tables.get("market"), anchor_job_id=clean_anchor)
    if anchor_df.empty:
        return {}
    anchor_dates = pd.DatetimeIndex(anchor_df["trade_date"]).as_unit("ns")
    eval_positions = np.flatnonzero(
        (anchor_dates >= eval_start_ts) & (anchor_dates <= eval_end_ts)
    )

    # 4. 소급 확정 타겟(eval_start <= target_end_date <= eval_end) 산출
    output_tables: dict[str, pd.DataFrame] = {}
    targets_df = compute_horizon_targets(
        anchor_df,
        entity_id=clean_entity,
        forecast_horizon_days=forecast_horizon_days,
        regime_window_days=regime_window_days,
        clamp_sigma=clamp_sigma,
    )
    if not targets_df.empty:
        confirmed_mask = (targets_df["target_end_date"] >= eval_start_ts) & (
            targets_df["target_end_date"] <= eval_end_ts
        )
        sliced_targets = (
            targets_df.loc[confirmed_mask]
            .sort_values(list(DATA_MART_PK_COLS), kind="mergesort")
            .reset_index(drop=True)
        )
        if not sliced_targets.empty:
            output_tables[DATA_MART_TABLE_TARGETS] = sliced_targets

    # 5. 평가 거래일이 비어 있으면(한국 휴장일/주말) 피처·마스크 조립 생략 후 조기 반환
    if eval_positions.size == 0:
        return output_tables

    # 6. 필요 룩백 구간 한정 As-Of Wide 피처 및 벤치마크 상대 강도 피처 일괄 조립
    use_preprocessor = bool(preprocess_enabled) and preprocessor_service is not None
    slice_start, slice_end, local_eval_positions = _resolve_asof_slice_bounds(
        eval_positions=eval_positions,
        preprocessor_service=preprocessor_service if use_preprocessor else None,
    )
    slice_dates = anchor_dates[slice_start:slice_end]
    slice_cutoffs = (slice_dates + pd.Timedelta(hours=KRX_CLOSE_HOUR_KST)).to_numpy()
    raw_wide_df = _assemble_asof_wide_features(
        filtered_tables=filtered_tables,
        schema=schema,
        configured_domains=configured_domains,
        slice_dates=slice_dates,
        slice_cutoffs=slice_cutoffs,
        anchor_job_id=clean_anchor,
        rel_prefix=f"rel_{clean_entity.lower()}",
    )

    # 7. 인과 슬라이딩 전처리(또는 비활성 기본 진단) 실행 후 features/·masks/ 최종 조립
    if use_preprocessor and preprocessor_service is not None:
        prep_result = preprocessor_service.execute_preprocessing_range(
            raw_wide_df,
            local_eval_positions,
            skip_outlier_cols=schema.skip_outlier_cols,
        )
        features_body = prep_result["refined_df"]
        diag_df = prep_result["diagnostics"]
    else:
        features_body = raw_wide_df.iloc[local_eval_positions].copy()
        diag_df = _build_unpreprocessed_diagnostics(features_body)

    output_tables[DATA_MART_TABLE_FEATURES] = _finalize_features_table(
        features_body=features_body,
        entity_id=clean_entity,
        feature_columns=schema.feature_columns,
    )
    output_tables[DATA_MART_TABLE_MASKS] = _finalize_masks_table(
        eval_dates=features_body.index,
        entity_id=clean_entity,
        diag_df=diag_df,
    )
    return output_tables


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _require_non_empty_str(value: Any, *, field_name: str) -> str:
    """문자열 파라미터가 비어 있지 않음을 검증하고 앞뒤 공백을 제거해 반환한다."""
    # 1. 문자열 타입 및 공백 제거 후 비공백 검증
    cleaned = value.strip() if isinstance(value, str) else ""
    if not cleaned:
        raise BuilderError(
            message=f"{field_name}는 비어 있지 않은 문자열이어야 합니다 (입력값: {value!r}).",
            details={"field_name": field_name},
            should_retry=False,
        )
    return cleaned


def _normalize_domains(domains: Sequence[str]) -> tuple[str, ...]:
    """대상 Silver 도메인 목록의 비공백·화이트리스트·중복 제거 정규화 튜플을 반환한다."""
    # 1. 단일 문자열 오입력 및 빈 시퀀스 차단
    if isinstance(domains, (str, bytes)) or not domains:
        raise BuilderError(
            message="domains는 최소 1개 이상의 유효한 Silver 도메인 시퀀스여야 합니다.",
            should_retry=False,
        )
    valid_domains = set(SILVER_DOMAINS)
    normalized: list[str] = []
    for raw_domain in domains:
        domain = raw_domain.strip().lower() if isinstance(raw_domain, str) else ""
        if domain not in valid_domains:
            raise BuilderError(
                message=f"지원하지 않는 Silver 도메인입니다: {raw_domain!r} (허용: {SILVER_DOMAINS}).",
                details={"domain": raw_domain},
                should_retry=False,
            )
        normalized.append(domain)
    return tuple(dict.fromkeys(normalized))


def _coerce_bounded_allowlist(
    raw_allowlist: BoundedLevelAllowlistConfig | Mapping[str, Any] | None,
) -> BoundedLevelAllowlistConfig:
    """유계 원시 레벨 화이트리스트 인자를 BoundedLevelAllowlistConfig로 정규화·검증한다."""
    # 1. None/설정 모델/매핑 입력을 표준 Pydantic 모델로 통일
    if raw_allowlist is None:
        return BoundedLevelAllowlistConfig()
    if isinstance(raw_allowlist, BoundedLevelAllowlistConfig):
        return raw_allowlist
    if isinstance(raw_allowlist, Mapping):
        try:
            return BoundedLevelAllowlistConfig.model_validate(raw_allowlist)
        except ValidationError as exc:
            raise BuilderError(
                message=f"bounded_level_allowlist 설정 검증에 실패했습니다: {exc}",
                original_exception=exc,
                should_retry=False,
            ) from exc
    raise BuilderError(
        message=(
            "bounded_level_allowlist는 BoundedLevelAllowlistConfig, Mapping 또는 None이어야 합니다 "
            f"(입력 타입: {type(raw_allowlist).__name__})."
        ),
        should_retry=False,
    )


def _filter_and_sort_active_entries(
    catalog_entries: Sequence[Mapping[str, Any]],
    *,
    configured_domains: frozenset[str],
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """활성 카탈로그 엔트리를 도메인 필터링·job_id 중복 제거·오름차순 정렬하고 비일간 거시 집합을 수집한다."""
    # 1. 활성 엔트리 순회: 비일간 거시 job_id 전역 수집 및 configured_domains 소속 엔트리 인덱싱
    entries_by_job: dict[str, dict[str, Any]] = {}
    non_daily_macro_jobs: set[str] = set()

    for raw_entry in catalog_entries:
        if not bool(raw_entry.get("is_active")):
            continue
        job_id = str(raw_entry.get("job_id") or "").strip()
        if not job_id:
            raise BuilderError(
                message="활성 카탈로그 엔트리에 유효한 'job_id'가 누락되었습니다.",
                should_retry=False,
            )
        domain = str(raw_entry.get("domain") or "").strip().lower()
        if domain == "macro":
            freq = str(raw_entry.get("frequency") or "D").strip().upper() or "D"
            if freq != "D":
                non_daily_macro_jobs.add(job_id)
        if domain not in configured_domains:
            continue
        if job_id not in entries_by_job:
            entries_by_job[job_id] = dict(raw_entry)

    # 2. job_id 오름차순 결정론적 정렬 반환
    sorted_entries = [entries_by_job[jid] for jid in sorted(entries_by_job)]
    return sorted_entries, frozenset(non_daily_macro_jobs)


def _resolve_ohlcv_job_columns(
    entry: Mapping[str, Any],
    *,
    domain: str,
    source_raw_cols: Mapping[str, Collection[str]],
    market_allow_keys: frozenset[str],
) -> tuple[str, ...]:
    """시세 도메인 단일 자산의 원천 컬럼·상품유형·화이트리스트 기반 정적 피처 컬럼 튜플을 결정한다."""
    # 1. 원천 스키마 제공 컬럼 검증(단일 문자열 분해 차단) 및 상품 유형(fx) 기준 구조적 All-NaN 제외 산출
    source_id = str(entry.get("source_id") or "").strip()
    raw_col_spec = source_raw_cols.get(source_id, ())
    if isinstance(raw_col_spec, (str, bytes, bytearray)) or not isinstance(
        raw_col_spec, Collection
    ):
        raise BuilderError(
            message=(
                f"source_raw_cols['{source_id}']는 단일 문자열/바이트열이 아닌 "
                f"컬럼명 컬렉션이어야 합니다 (입력값: {raw_col_spec!r})."
            ),
            details={"source_id": source_id},
            should_retry=False,
        )
    raw_cols = {str(col).strip() for col in raw_col_spec}
    instrument_type = str(entry.get("instrument_type") or "").strip().lower()

    excluded: set[str] = {"futures_basis_ratio", "futures_intraday_range_ratio"}
    if "open" not in raw_cols:
        excluded.update({"overnight_gap_return", "intraday_return", "intraday_range_ratio"})
    if "high" not in raw_cols or "low" not in raw_cols:
        excluded.update(
            {
                "stoch_k_14d",
                "stoch_d_14d",
                "atr_ratio_14d",
                "adx_14d",
                "intraday_range_ratio",
                "mfi_14d",
            }
        )
    if "volume" not in raw_cols or instrument_type == "fx":
        excluded.update({"volume_ratio_5d", "volume_ratio_20d", "volume_ratio_60d", "mfi_14d"})
    if "trading_value" not in raw_cols or instrument_type == "fx":
        excluded.update(
            {"trading_value_ratio_5d", "trading_value_ratio_20d", "trading_value_ratio_60d"}
        )

    # 2. 정적 모델 피처 필터링 및 market 유계 지표(VIX/VKOSPI 등) 원시 close 허용 추가
    selected = [col for col in OHLCV_MODEL_FEATURE_COLS if col not in excluded]
    canonical_key = str(entry.get("canonical_key") or "").strip()
    if domain == "market" and canonical_key in market_allow_keys:
        selected.append("close")
    return tuple(selected)


def _resolve_macro_job_columns(
    entry: Mapping[str, Any],
    *,
    job_id: str,
    macro_allow_units: frozenset[str],
    macro_allow_prefixes: tuple[str, ...],
) -> tuple[tuple[str, ...], bool]:
    """거시 도메인 단일 자산의 주기(일간/비일간)와 유계 허용 화이트리스트 기반 정적 피처 컬럼을 결정한다."""
    # 1. 주기 판별 후 주기 불일치 구조적 All-NaN 컬럼 배제
    freq = str(entry.get("frequency") or "D").strip().upper() or "D"
    is_non_daily = freq != "D"
    excluded = set(MACRO_DAILY_ONLY_COLS) if is_non_daily else set(MACRO_NON_DAILY_ONLY_COLS)
    selected = [col for col in MACRO_MODEL_FEATURE_COLS if col not in excluded]

    # 2. 허용 단위 또는 허용 job_id 접두사 일치 시 원시 level(value) 추가
    units = str(entry.get("units") or "").strip()
    if units in macro_allow_units or any(
        job_id.startswith(prefix) for prefix in macro_allow_prefixes
    ):
        selected.append("value")
    return tuple(selected), is_non_daily


def _resolve_cross_domain_ids(indicators: Mapping[str, Any] | None) -> tuple[str, ...]:
    """선언 지표·내장 교차 4종·달력 4종·투자자 수급 누적 12종의 결정론적 feature_id 순서를 산출한다."""
    # 1. 4개 피처 그룹을 고정 우선순위로 결합하고 중복 제거
    declared_ids = sorted(str(key) for key in (indicators or {}).keys())
    builtin_cross_ids = (
        "us_yield_spread_change_20d",
        "korea_us_rate_diff_momentum_20d",
        "nasdaq_kospi_lag_return_1d",
        "btc_nasdaq_correlation_20d",
    )
    flow_ids = tuple(spec[0] for spec in INVESTOR_FLOW_CUM_SPECS)
    return tuple(
        dict.fromkeys((*declared_ids, *builtin_cross_ids, *_CALENDAR_FEATURE_IDS, *flow_ids))
    )


def _extract_indicator_jobs(ind_cfg: Any) -> tuple[str, str]:
    """선언적 지표 설정 객체 또는 딕셔너리에서 (left_job, right_job) 쌍을 추출한다."""
    # 1. Mapping과 설정 모델 속성 접근을 모두 지원해 참조 job_id 반환
    if isinstance(ind_cfg, Mapping):
        return str(ind_cfg.get("left_job") or "").strip(), str(
            ind_cfg.get("right_job") or ""
        ).strip()
    return str(getattr(ind_cfg, "left_job", "") or "").strip(), str(
        getattr(ind_cfg, "right_job", "") or ""
    ).strip()


def _assemble_static_feature_columns(
    *,
    configured_domains: tuple[str, ...],
    domain_columns: Mapping[str, Mapping[str, tuple[str, ...]]],
    cross_domain_ids: tuple[str, ...],
    benchmark_relative_jobs: tuple[str, ...],
    rel_prefix: str,
) -> tuple[str, ...]:
    """도메인 → 교차 도메인 → 벤치마크 상대 강도 순서로 전체 피처 컬럼을 조립하고 중복을 차단한다."""
    # 1. 고정 섹션 순서대로 전체 피처명 수집
    ordered_cols: list[str] = []
    for domain in configured_domains:
        for job_id, cols in domain_columns[domain].items():
            ordered_cols.extend(f"{job_id}__{col}" for col in cols)
    ordered_cols.extend(f"cross__{fid}" for fid in cross_domain_ids)
    for job_id in benchmark_relative_jobs:
        ordered_cols.extend(
            f"{rel_prefix}__{job_id}__{metric}" for metric in BENCHMARK_RELATIVE_METRICS
        )

    # 2. 피처명 중복 0건 불변식 검증
    if len(ordered_cols) != len(set(ordered_cols)):
        seen: set[str] = set()
        duplicates = sorted({col for col in ordered_cols if col in seen or seen.add(col)})
        raise BuilderError(
            message=f"정적 Data Mart 스키마에 중복 피처 컬럼이 감지되었습니다: {duplicates}",
            details={"duplicates": duplicates},
            should_retry=False,
        )
    return tuple(ordered_cols)


def _filter_feature_store_up_to_date(
    feature_store_frames: Mapping[str, pd.DataFrame],
    *,
    eval_end_ts: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """모든 Gold Feature Store 입력 테이블을 검증하고 eval_end 기준 KRX 16:00 KST 선행 차단을 적용한다."""
    # 1. 허용 테이블 키 검증 및 KRX 마감 컷오프 시각 산출
    valid_table_keys = set(SILVER_DOMAINS) | {FEATURE_STORE_TABLE_CROSS_DOMAIN}
    eval_end_cutoff = krx_market_cutoff_kst(eval_end_ts)
    filtered: dict[str, pd.DataFrame] = {}

    for table_name, raw_df in feature_store_frames.items():
        if table_name not in valid_table_keys:
            raise BuilderError(
                message=(
                    f"지원하지 않는 Feature Store 테이블 키입니다: {table_name!r} "
                    f"(허용: {sorted(valid_table_keys)})."
                ),
                details={"table_name": table_name},
                should_retry=False,
            )
        if raw_df is None:
            continue
        if not isinstance(raw_df, pd.DataFrame):
            raise BuilderError(
                message=(
                    f"Feature Store 테이블 '{table_name}' 값이 유효한 pd.DataFrame이 아닙니다 "
                    f"(입력 타입: {type(raw_df).__name__})."
                ),
                details={"table_name": table_name, "actual_type": type(raw_df).__name__},
                should_retry=False,
            )
        if raw_df.empty:
            continue
        if "trade_date" not in raw_df.columns:
            raise BuilderError(
                message=f"Feature Store 테이블 '{table_name}'에 필수 컬럼 'trade_date'가 누락되었습니다.",
                details={"table_name": table_name},
                should_retry=False,
            )

        # 2. 원본 비변경 상태로 trade_date <= eval_end 및 available_at <= eval_end_cutoff 인과 차단
        normalized_dates = normalize_trade_date_series(raw_df["trade_date"])
        causal_mask = normalized_dates.notna() & (normalized_dates <= eval_end_ts)
        has_avail = "available_at" in raw_df.columns
        normalized_avail: pd.Series | None = None
        if has_avail and causal_mask.any():
            normalized_avail = normalize_datetime_series(raw_df["available_at"])
            causal_mask = (
                causal_mask
                & normalized_avail.notna()
                & (normalized_avail <= eval_end_cutoff)
            )
        if not causal_mask.any():
            continue

        causal_df = raw_df.loc[causal_mask].copy()
        causal_df["trade_date"] = normalized_dates.loc[causal_mask]
        if normalized_avail is not None:
            causal_df["available_at"] = normalized_avail.loc[causal_mask]
        filtered[table_name] = causal_df.reset_index(drop=True)

    return filtered


def _extract_anchor_series(
    market_df: pd.DataFrame | None,
    *,
    anchor_job_id: str,
) -> pd.DataFrame:
    """market 테이블에서 앵커 자산 시계열을 선별해 거래일 중복 제거·오름차순 정렬한다."""
    # 1. 빈 market 프레임 조기 반환 및 비공백 프레임의 필수 job_id 컬럼 Fail-Fast 검증
    if market_df is None or market_df.empty:
        return pd.DataFrame()
    if "job_id" not in market_df.columns:
        raise BuilderError(
            message="Feature Store 도메인 테이블 'market'에 필수 컬럼 'job_id'가 누락되었습니다.",
            details={"domain": "market"},
            should_retry=False,
        )
    anchor_rows = market_df.loc[market_df["job_id"] == anchor_job_id]
    if anchor_rows.empty:
        return pd.DataFrame()

    # 2. 동일 trade_date 최신 관측 유지 및 오름차순 안정 정렬 반환
    return (
        anchor_rows.drop_duplicates(subset=["trade_date"], keep="last")
        .sort_values("trade_date", kind="mergesort")
        .reset_index(drop=True)
    )


def _resolve_asof_slice_bounds(
    *,
    eval_positions: np.ndarray,
    preprocessor_service: PreprocessorService | None,
) -> tuple[int, int, np.ndarray]:
    """전처리 룩백 윈도우를 고려해 As-Of 매핑이 필요한 최소 앵커 행 범위와 로컬 평가 위치를 산출한다."""
    # 1. 전처리 비활성 시 평가 구간만 매핑, 활성 시 직전 lookback 거래일까지만 선행 확보
    min_pos = int(eval_positions[0])
    max_pos = int(eval_positions[-1])
    if preprocessor_service is None:
        slice_start = min_pos
    else:
        lookback = getattr(preprocessor_service, "lookback_window_size", None)
        slice_start = max(0, min_pos - int(lookback)) if isinstance(lookback, int) else 0
    slice_end = max_pos + 1
    return slice_start, slice_end, eval_positions - slice_start


def _assemble_asof_wide_features(
    *,
    filtered_tables: Mapping[str, pd.DataFrame],
    schema: StaticMartSchema,
    configured_domains: tuple[str, ...],
    slice_dates: pd.DatetimeIndex,
    slice_cutoffs: np.ndarray,
    anchor_job_id: str,
    rel_prefix: str,
) -> pd.DataFrame:
    """단일 연속 float64 버퍼와 그룹별 searchsorted As-Of 매핑으로 Wide 피처 프레임을 조립한다."""
    # 1. 도메인·교차 컬럼 오프셋 매핑 구축 및 단일 NaN float64 연속 행렬 선할당
    panel_cols: list[str] = []
    domain_col_offsets: dict[str, dict[str, int]] = {}
    for domain in configured_domains:
        offsets: dict[str, int] = {}
        for job_id, cols in schema.domain_columns[domain].items():
            offsets[job_id] = len(panel_cols)
            panel_cols.extend(f"{job_id}__{col}" for col in cols)
        domain_col_offsets[domain] = offsets

    cross_offset_start = len(panel_cols)
    panel_cols.extend(f"cross__{fid}" for fid in schema.cross_domain_ids)

    n_slice = len(slice_dates)
    panel_mat = np.full((n_slice, len(panel_cols)), np.nan, dtype=np.float64)

    # 2. 도메인별(job_id) 그룹당 1회 searchsorted + 2D 인덱싱으로 As-Of 매핑
    for domain in configured_domains:
        domain_df = filtered_tables.get(domain)
        job_cols_map = schema.domain_columns[domain]
        if domain_df is None or domain_df.empty or not job_cols_map:
            continue
        _fill_domain_asof_matrix(
            domain_df=domain_df,
            domain=domain,
            job_cols_map=job_cols_map,
            job_offsets=domain_col_offsets[domain],
            target_cutoffs=slice_cutoffs,
            target_mat=panel_mat,
        )

    # 3. 교차 도메인(feature_id) 그룹당 1회 searchsorted로 As-Of 매핑
    cross_df = filtered_tables.get(FEATURE_STORE_TABLE_CROSS_DOMAIN)
    if cross_df is not None and not cross_df.empty and schema.cross_domain_ids:
        _fill_cross_domain_asof_matrix(
            cross_df=cross_df,
            cross_ids=schema.cross_domain_ids,
            cross_offset_start=cross_offset_start,
            target_cutoffs=slice_cutoffs,
            target_mat=panel_mat,
        )

    # 4. 벤치마크 상대 강도 피처 결합(market 도메인 제외 시에도 앵커 5컬럼 보완 후 단일 hstack)
    wide_panel_df = pd.DataFrame(panel_mat, index=slice_dates, columns=panel_cols)
    if not schema.benchmark_relative_jobs:
        return wide_panel_df

    rel_source_df = _attach_missing_benchmark_columns(
        wide_panel_df=wide_panel_df,
        market_df=filtered_tables.get("market"),
        anchor_job_id=anchor_job_id,
        slice_dates=slice_dates,
        slice_cutoffs=slice_cutoffs,
    )
    rel_df = compute_benchmark_relative_features(
        rel_source_df,
        target_job_ids=schema.benchmark_relative_jobs,
        benchmark_job_id=anchor_job_id,
        prefix=rel_prefix,
    )
    full_mat = np.hstack([panel_mat, rel_df.to_numpy(dtype=np.float64, copy=False)])
    return pd.DataFrame(full_mat, index=slice_dates, columns=schema.feature_columns)


def _attach_missing_benchmark_columns(
    *,
    wide_panel_df: pd.DataFrame,
    market_df: pd.DataFrame | None,
    anchor_job_id: str,
    slice_dates: pd.DatetimeIndex,
    slice_cutoffs: np.ndarray,
) -> pd.DataFrame:
    """market 도메인이 마트 출력에서 제외된 경우 상대 강도 계산용 앵커 5컬럼만 임시 보완한다."""
    # 1. 기준 앵커 피처가 이미 wide_panel_df에 존재하거나 market 프레임이 없으면 원본 그대로 반환
    bench_base_cols = (
        "log_return_5d",
        "log_return_20d",
        "log_return_60d",
        "volatility_20d",
        "ma_disparity_5d_20d",
    )
    missing_base = tuple(
        col for col in bench_base_cols if f"{anchor_job_id}__{col}" not in wide_panel_df.columns
    )
    if not missing_base or market_df is None or market_df.empty:
        return wide_panel_df

    # 2. 누락된 앵커 컬럼만 공용 As-Of 엔진으로 매핑해 임시 결합 프레임 반환
    bench_mat = np.full((len(slice_dates), len(missing_base)), np.nan, dtype=np.float64)
    _fill_domain_asof_matrix(
        domain_df=market_df,
        domain="market",
        job_cols_map={anchor_job_id: missing_base},
        job_offsets={anchor_job_id: 0},
        target_cutoffs=slice_cutoffs,
        target_mat=bench_mat,
    )
    bench_df = pd.DataFrame(
        bench_mat,
        index=slice_dates,
        columns=[f"{anchor_job_id}__{col}" for col in missing_base],
    )
    return pd.concat([wide_panel_df, bench_df], axis=1)


def _fill_domain_asof_matrix(
    *,
    domain_df: pd.DataFrame,
    domain: str,
    job_cols_map: Mapping[str, tuple[str, ...]],
    job_offsets: Mapping[str, int],
    target_cutoffs: np.ndarray,
    target_mat: np.ndarray,
) -> None:
    """도메인 패널 테이블을 job_id별 1회 searchsorted 및 2D NumPy 인덱싱으로 대상 행렬에 채운다."""
    # 1. 필수 job_id 컬럼 확인 및 대상 job_id 행 선별·(available_at, trade_date) 안정 정렬
    if "job_id" not in domain_df.columns:
        raise BuilderError(
            message=f"Feature Store 도메인 테이블 '{domain}'에 필수 컬럼 'job_id'가 누락되었습니다.",
            details={"domain": domain},
            should_retry=False,
        )
    target_jobs = set(job_cols_map.keys())
    matched = domain_df.loc[domain_df["job_id"].isin(target_jobs)]
    if matched.empty:
        return

    needed_value_cols = sorted(
        {col for cols in job_cols_map.values() for col in cols if col in matched.columns}
    )
    if not needed_value_cols:
        return

    sorted_work = _prepare_asof_sorted_frame(
        matched,
        group_col="job_id",
        value_cols=needed_value_cols,
    )
    avail_arr = sorted_work["_asof_avail"].to_numpy()
    col_arrays = {
        col: _series_to_float64_array(sorted_work[col]) for col in needed_value_cols
    }

    # 2. 그룹 경계(slice) 기반 0-copy 슬라이싱 + 그룹당 1회 searchsorted로 2D 매핑
    group_ids = sorted_work["job_id"].to_numpy()
    for raw_job_id, grp_start, grp_end in _iter_sorted_group_slices(group_ids):
        job_id = str(raw_job_id)
        cols = job_cols_map.get(job_id)
        if not cols:
            continue
        pos = np.searchsorted(avail_arr[grp_start:grp_end], target_cutoffs, side="right") - 1
        valid = pos >= 0
        if not valid.any():
            continue
        matched_rows = grp_start + pos[valid]
        offset = job_offsets[job_id]
        for col_idx, col_name in enumerate(cols):
            arr = col_arrays.get(col_name)
            if arr is not None:
                target_mat[valid, offset + col_idx] = arr[matched_rows]


def _fill_cross_domain_asof_matrix(
    *,
    cross_df: pd.DataFrame,
    cross_ids: tuple[str, ...],
    cross_offset_start: int,
    target_cutoffs: np.ndarray,
    target_mat: np.ndarray,
) -> None:
    """교차 도메인 Long 테이블을 feature_id별 1회 searchsorted로 대상 행렬에 매핑한다."""
    # 1. 필수 컬럼(feature_id, value) 검증 및 대상 feature_id 선별·안정 정렬
    for required_col in ("feature_id", "value"):
        if required_col not in cross_df.columns:
            raise BuilderError(
                message=(
                    f"Feature Store '{FEATURE_STORE_TABLE_CROSS_DOMAIN}' 테이블에 "
                    f"필수 컬럼 '{required_col}'가 누락되었습니다."
                ),
                details={"missing_column": required_col},
                should_retry=False,
            )
    id_to_col_idx = {fid: cross_offset_start + idx for idx, fid in enumerate(cross_ids)}
    matched = cross_df.loc[cross_df["feature_id"].isin(id_to_col_idx)]
    if matched.empty:
        return

    sorted_work = _prepare_asof_sorted_frame(
        matched,
        group_col="feature_id",
        value_cols=("value",),
    )
    avail_arr = sorted_work["_asof_avail"].to_numpy()
    val_arr = _series_to_float64_array(sorted_work["value"])
    group_ids = sorted_work["feature_id"].to_numpy()

    # 2. feature_id별 1회 searchsorted로 최신 인과 관측치 매핑
    for raw_fid, grp_start, grp_end in _iter_sorted_group_slices(group_ids):
        col_idx = id_to_col_idx.get(str(raw_fid))
        if col_idx is None:
            continue
        pos = np.searchsorted(avail_arr[grp_start:grp_end], target_cutoffs, side="right") - 1
        valid = pos >= 0
        if valid.any():
            target_mat[valid, col_idx] = val_arr[grp_start + pos[valid]]


def _prepare_asof_sorted_frame(
    df: pd.DataFrame,
    *,
    group_col: str,
    value_cols: Sequence[str],
) -> pd.DataFrame:
    """As-Of 조인용 필요 컬럼만 선별해 PK 중복 제거 후 (group_col, available_at, trade_date) 안정 정렬한다."""
    # 1. available_at 보유 시 trade_date 하한 클램프(max(available_at, trade_date))로 조기 공시 불일치 차단
    has_avail = "available_at" in df.columns
    select_cols = [group_col, "trade_date", *value_cols]
    if has_avail:
        select_cols.append("available_at")
    work = df.loc[:, select_cols].copy()
    work = work.drop_duplicates(subset=[group_col, "trade_date"], keep="last")
    if has_avail:
        avail_col = work["available_at"]
        work["_asof_avail"] = avail_col.where(avail_col >= work["trade_date"], work["trade_date"])
    else:
        work["_asof_avail"] = work["trade_date"]

    # 2. 동일 available_at 중복 시 최신 trade_date가 마지막에 위치하도록 mergesort 안정 정렬
    return work.sort_values(
        [group_col, "_asof_avail", "trade_date"],
        kind="mergesort",
    ).reset_index(drop=True)


def _iter_sorted_group_slices(group_ids: np.ndarray) -> list[tuple[Any, int, int]]:
    """정렬된 1차원 그룹 키 배열의 연속 구간 (group_id, start, end) 목록을 산출한다."""
    # 1. 인접 키 변경 지점을 단일 패스로 탐지해 O(N) 그룹 경계 산출
    total = len(group_ids)
    if total == 0:
        return []
    change_points = np.flatnonzero(group_ids[1:] != group_ids[:-1]) + 1
    starts = np.concatenate(([0], change_points))
    ends = np.concatenate((change_points, [total]))
    return [
        (group_ids[s], int(s), int(e))
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
    ]


def _series_to_float64_array(series: pd.Series) -> np.ndarray:
    """피처 시리즈를 float64 1차원 NumPy 배열로 안전 변환한다."""
    # 1. 이미 float64/수치형이면 고속 변환, 비수치 객체면 강제 coerce 후 변환
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _build_unpreprocessed_diagnostics(features_body: pd.DataFrame) -> pd.DataFrame:
    """전처리 비활성 시 원시 결측 비율만 집계한 기본 7컬럼 경량 진단 프레임을 생성한다."""
    # 1. 명시적 NaN과 양수 가격 숨은 0 결측을 합산해 행별 원시 결측 비율 산출
    n_rows, n_cols = features_body.shape
    explicit_na = features_body.isna().to_numpy(dtype=bool, na_value=True)
    hidden_zero = identify_hidden_zero_mask(
        features_body, price_suffixes=POSITIVE_PRICE_SUFFIXES
    ).to_numpy(dtype=bool, na_value=False)
    raw_missing_counts = (explicit_na | hidden_zero).sum(axis=1)
    missing_ratios = raw_missing_counts.astype(np.float64) / float(max(n_cols, 1))

    # 2. DATA_MART_MASK_COLS 상수 기반 전처리 미실행 기본값 조립
    return pd.DataFrame(
        {
            DATA_MART_MASK_COLS[2]: np.full(n_rows, n_cols, dtype=np.int32),
            DATA_MART_MASK_COLS[3]: missing_ratios,
            DATA_MART_MASK_COLS[4]: np.zeros(n_rows, dtype=np.int32),
            DATA_MART_MASK_COLS[5]: np.zeros(n_rows, dtype=np.int32),
            DATA_MART_MASK_COLS[6]: np.zeros(n_rows, dtype=np.int32),
            DATA_MART_MASK_COLS[7]: np.ones(n_rows, dtype=np.float64),
            DATA_MART_MASK_COLS[8]: pd.Series(
                ["[]"] * n_rows, index=features_body.index, dtype="object"
            ),
        },
        index=features_body.index,
    )


def _finalize_features_table(
    *,
    features_body: pd.DataFrame,
    entity_id: str,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    """정제된 피처 본문에 PK 2컬럼을 결합하고 고정 순서·오름차순 정렬·RangeIndex를 보장한다."""
    # 1. PK 2컬럼 프레임과 고정 순서 피처 본문을 단일 concat으로 파편화 없이 결합
    n_rows = len(features_body)
    pk_df = pd.DataFrame(
        {
            DATA_MART_PK_COLS[0]: pd.Series(
                features_body.index, dtype="datetime64[ns]"
            ).to_numpy(),
            DATA_MART_PK_COLS[1]: pd.Series([entity_id] * n_rows, dtype="object").to_numpy(),
        }
    )
    ordered_body = (
        features_body
        if tuple(features_body.columns) == feature_columns
        else features_body.loc[:, list(feature_columns)]
    ).reset_index(drop=True)
    combined = pd.concat([pk_df, ordered_body], axis=1)

    # 2. 이미 단조 오름차순이면 복사 없이 반환, 아니면 (trade_date, entity_id) 안정 정렬
    if combined[DATA_MART_PK_COLS[0]].is_monotonic_increasing:
        return combined
    return combined.sort_values(list(DATA_MART_PK_COLS), kind="mergesort").reset_index(drop=True)


def _finalize_masks_table(
    *,
    eval_dates: pd.Index,
    entity_id: str,
    diag_df: pd.DataFrame,
) -> pd.DataFrame:
    """진단 요약 프레임에 PK 2컬럼을 결합해 DATA_MART_MASK_COLS 9컬럼 스키마·dtype을 확정한다."""
    # 1. 고정 9컬럼 스키마와 정확한 dtype으로 masks 테이블 조립
    n_rows = len(eval_dates)
    masks_df = pd.DataFrame(
        {
            DATA_MART_MASK_COLS[0]: pd.Series(eval_dates, dtype="datetime64[ns]").to_numpy(),
            DATA_MART_MASK_COLS[1]: pd.Series([entity_id] * n_rows, dtype="object").to_numpy(),
            DATA_MART_MASK_COLS[2]: diag_df[DATA_MART_MASK_COLS[2]].to_numpy(dtype=np.int32),
            DATA_MART_MASK_COLS[3]: diag_df[DATA_MART_MASK_COLS[3]].to_numpy(dtype=np.float64),
            DATA_MART_MASK_COLS[4]: diag_df[DATA_MART_MASK_COLS[4]].to_numpy(dtype=np.int32),
            DATA_MART_MASK_COLS[5]: diag_df[DATA_MART_MASK_COLS[5]].to_numpy(dtype=np.int32),
            DATA_MART_MASK_COLS[6]: diag_df[DATA_MART_MASK_COLS[6]].to_numpy(dtype=np.int32),
            DATA_MART_MASK_COLS[7]: diag_df[DATA_MART_MASK_COLS[7]].to_numpy(dtype=np.float64),
            DATA_MART_MASK_COLS[8]: pd.Series(
                diag_df[DATA_MART_MASK_COLS[8]].to_numpy(), dtype="object"
            ),
        }
    )

    # 2. (trade_date, entity_id) 오름차순 정렬 및 RangeIndex 보장
    if masks_df[DATA_MART_PK_COLS[0]].is_monotonic_increasing:
        return masks_df
    return masks_df.sort_values(list(DATA_MART_PK_COLS), kind="mergesort").reset_index(drop=True)
