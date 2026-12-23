"""Silver·Gold·Data Mart 배치 실행 전후의 매니페스트·도메인 완결성·룩백 워밍업 검증 게이트 순수 함수 모듈."""

from __future__ import annotations

import datetime
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.builder import normalize_trade_date_series
from src.pipeline.abstract_pipeline import COL_TRADE_DATE
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_EMPTY,
    MANIFEST_GOLD_SUCCESS,
    MANIFEST_SILVER_EMPTY,
    MANIFEST_SILVER_SUCCESS,
    BronzeRunManifest,
    GoldRunManifest,
    SilverRunManifest,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
ALLOWED_UPSTREAM_SILVER_STATUSES: frozenset[str] = frozenset(  # Gold 진행을 허용하는 정상 상류 Silver 상태 화이트리스트
    {MANIFEST_SILVER_SUCCESS, MANIFEST_SILVER_EMPTY}
)
ALLOWED_UPSTREAM_GOLD_STATUSES: frozenset[str] = frozenset(  # Gold Data Mart 진행을 허용하는 정상 상류 Gold 상태 화이트리스트
    {MANIFEST_GOLD_SUCCESS, MANIFEST_GOLD_EMPTY}
)


# ==============================================================================
# Public API Functions
# ==============================================================================
@dataclass(frozen=True)
class BronzeManifestValidationResult:
    """상류 Bronze 매니페스트 완결성 검증 결과를 담는 불변 DTO."""

    is_valid: bool
    failed_job_ids: tuple[str, ...] = ()
    empty_job_count: int = 0
    failed_details: tuple[dict[str, Any], ...] = ()
    error_info: dict[str, Any] | None = None


@dataclass(frozen=True)
class SilverManifestValidationResult:
    """상류 Silver 매니페스트 집합 완결성 검증 및 기대 도메인 산출 결과를 담는 불변 DTO."""

    is_valid: bool
    all_empty: bool = False
    expected_domains: frozenset[str] = frozenset()
    missing_workflows: tuple[str, ...] = ()
    failed_workflows: tuple[str, ...] = ()
    error_info: dict[str, Any] | None = None


@dataclass(frozen=True)
class GoldManifestValidationResult:
    """상류 Gold Feature Store 매니페스트 완결성 검증 및 기대 테이블 산출 결과를 담는 불변 DTO."""

    is_valid: bool
    all_empty: bool = False
    expected_tables: frozenset[str] = frozenset()
    missing_workflows: tuple[str, ...] = ()
    failed_workflows: tuple[str, ...] = ()
    error_info: dict[str, Any] | None = None


@dataclass(frozen=True)
class DomainCompletenessValidationResult:
    """기대 Silver 도메인 대비 실제 판독 도메인 완결성 검증 결과를 담는 불변 DTO."""

    is_valid: bool
    missing_domains: tuple[str, ...] = ()
    error_info: dict[str, Any] | None = None


def validate_upstream_bronze_manifest(
    manifest: BronzeRunManifest | None,
    *,
    upstream_workflow: str = "",
    require_manifest: bool = True,
    fail_status: str = "FAIL_READ",
) -> BronzeManifestValidationResult:
    """상류 Bronze 실행 매니페스트의 존재 여부와 실패 작업 유무를 검증한다.

    Args:
        manifest (BronzeRunManifest | None): S3에서 로드된 상류 Bronze 매니페스트 객체.
        upstream_workflow (str, optional): 진단 메시지에 표시할 상류 Bronze 워크플로우 ID.
        require_manifest (bool, optional): True이면 매니페스트 미존재(None) 시 실패로 차단한다.
            기본값 True.
        fail_status (str, optional): 실패 작업 상세 레코드에 기록할 상태 코드. 기본값 ``"FAIL_READ"``.

    Returns:
        BronzeManifestValidationResult: 검증 통과 여부·실패 작업 목록·상세 오류 정보를 담은 불변 결과.
    """
    # 1. 매니페스트 미존재 시 require_manifest 정책에 따라 Silent Fallback 차단 또는 통과
    workflow_label = f"Bronze({upstream_workflow})" if upstream_workflow else "Bronze"
    if manifest is None:
        if require_manifest:
            return BronzeManifestValidationResult(
                is_valid=False,
                error_info={
                    "message": (
                        f"상류 {workflow_label} 매니페스트가 존재하지 않아 "
                        "Silver 적재를 차단합니다(Silent Fallback 금지)."
                    ),
                    "upstream_workflow": upstream_workflow or None,
                    "missing_manifest": True,
                },
            )
        return BronzeManifestValidationResult(is_valid=True)

    # 2. 상류 Bronze 실패 작업 존재 시 불완전 Silver 적재 차단
    failed_ids = tuple(manifest.failed_job_ids)
    if failed_ids:
        failed_details = tuple(
            {
                "job_id": job_id,
                "status": fail_status,
                "reason": manifest.jobs[job_id].error,
            }
            for job_id in failed_ids
        )
        return BronzeManifestValidationResult(
            is_valid=False,
            failed_job_ids=failed_ids,
            empty_job_count=len(manifest.empty_job_ids),
            failed_details=failed_details,
            error_info={
                "message": (
                    f"상류 {workflow_label} 수집 실패 {len(failed_ids)}건 감지(Manifest 기반 차단)"
                ),
                "upstream_workflow": upstream_workflow or None,
                "failed_job_ids": list(failed_ids),
            },
        )

    return BronzeManifestValidationResult(is_valid=True, empty_job_count=len(manifest.empty_job_ids))


def validate_upstream_silver_manifests(
    manifests: Mapping[str, SilverRunManifest | None],
    upstream_workflows: Sequence[str],
    configured_domains: Collection[str],
    *,
    require_manifests: bool = True,
) -> SilverManifestValidationResult:
    """Gold 실행 전 모든 상류 Silver 매니페스트의 완결성을 검증하고 기대 도메인 집합을 산출한다.

    Args:
        manifests (Mapping[str, SilverRunManifest | None]): 상류 Silver 워크플로우 ID별 로드된 매니페스트 맵.
        upstream_workflows (Sequence[str]): Gold 워크플로우가 선언한 상류 Silver 워크플로우 ID 목록.
        configured_domains (Collection[str]): Gold 워크플로우가 판독하도록 설정된 Silver 도메인 집합.
        require_manifests (bool, optional): True이면 상류 매니페스트 1건이라도 미존재(None) 시 실패로 차단한다.
            기본값 True.

    Returns:
        SilverManifestValidationResult: 검증 통과 여부·전원 휴장(``all_empty``)·기대 도메인 집합·실패 상세.
    """
    # 1. 상류 워크플로우별 매니페스트 누락 및 정상 화이트리스트 외 비정상 상태 분류
    unique_upstreams = tuple(dict.fromkeys(upstream_workflows))
    valid_manifests, missing_workflows, invalid_statuses = _classify_upstream_silver_manifests(
        manifests=manifests,
        upstream_workflows=unique_upstreams,
        require_manifests=require_manifests,
    )

    # 2. 미존재 또는 FAILED·비정상 상태가 1건이라도 존재하면 Gold 배치 차단
    if missing_workflows or invalid_statuses:
        reason_parts: list[str] = []
        if missing_workflows:
            reason_parts.append(f"매니페스트 미존재 {list(missing_workflows)}")
        if invalid_statuses:
            reason_parts.append(f"비정상/실패 상태 {list(invalid_statuses.keys())}")
        return SilverManifestValidationResult(
            is_valid=False,
            missing_workflows=missing_workflows,
            failed_workflows=tuple(invalid_statuses.keys()),
            error_info={
                "message": (
                    f"상류 Silver 매니페스트 검증 실패로 Gold 적재를 차단합니다: "
                    f"{', '.join(reason_parts)}"
                ),
                "missing_workflows": list(missing_workflows),
                "failed_workflows": invalid_statuses,
            },
        )

    # 3. 전원 정상 휴장 여부(all_empty) 판정 및 row_count > 0 기준 기대 도메인 산출
    all_empty = (
        bool(unique_upstreams)
        and len(valid_manifests) == len(unique_upstreams)
        and all(manifest.status == MANIFEST_SILVER_EMPTY for manifest in valid_manifests)
    )
    expected_domains = _collect_expected_silver_domains(valid_manifests, configured_domains)
    return SilverManifestValidationResult(
        is_valid=True,
        all_empty=all_empty,
        expected_domains=expected_domains,
    )


def validate_upstream_gold_manifest(
    manifest: GoldRunManifest | None,
    *,
    upstream_workflow: str = "",
    configured_tables: Collection[str] = (),
    require_manifest: bool = True,
) -> GoldManifestValidationResult:
    """Gold Data Mart 실행 전 상류 Gold 매니페스트의 완결성을 검증하고 기대 테이블 집합을 산출한다.

    Args:
        manifest (GoldRunManifest | None): S3에서 로드된 상류 Gold Feature Store 매니페스트 객체.
        upstream_workflow (str, optional): 진단 메시지와 결과 레코드에 표기할 상류 Gold 워크플로우 ID.
        configured_tables (Collection[str], optional): 기대 테이블 산출 시 교집합으로 제한할 설정 테이블 집합.
            비어 있으면 ``row_count > 0``인 전체 적재 테이블을 반환한다.
        require_manifest (bool, optional): True이면 매니페스트 미존재(None) 시 실패로 차단한다.
            기본값 True.

    Returns:
        GoldManifestValidationResult: 검증 통과 여부·휴장 여부(``all_empty``)·기대 테이블 집합·실패 상세.
    """
    # 1. 상류 워크플로우 식별자 정리 및 매니페스트 미존재(None) 게이트 처리
    clean_workflow = upstream_workflow.strip()
    if manifest is None:
        missing_workflows = (clean_workflow,) if clean_workflow else ()
        workflow_label = f"Gold({clean_workflow})" if clean_workflow else "Gold"
        if require_manifest:
            return GoldManifestValidationResult(
                is_valid=False,
                missing_workflows=missing_workflows,
                error_info={
                    "message": (
                        f"상류 {workflow_label} 매니페스트가 존재하지 않아 "
                        "Gold Data Mart 적재를 차단합니다(Silent Fallback 금지)."
                    ),
                    "upstream_workflow": clean_workflow or None,
                    "missing_workflows": list(missing_workflows),
                    "missing_manifest": True,
                },
            )
        return GoldManifestValidationResult(is_valid=True)

    # 2. 매니페스트 보유 시 단일 워크플로우 식별자 기준으로 FAILED·비정상 상태 차단
    resolved_workflow = clean_workflow or manifest.workflow_id.strip()
    if manifest.status not in ALLOWED_UPSTREAM_GOLD_STATUSES:
        failed_workflows = (resolved_workflow,) if resolved_workflow else ()
        workflow_label = f"Gold({resolved_workflow})" if resolved_workflow else "Gold"
        failed_detail = {
            "status": manifest.status,
            "error": manifest.error,
        }
        return GoldManifestValidationResult(
            is_valid=False,
            failed_workflows=failed_workflows,
            error_info={
                "message": (
                    f"상류 {workflow_label} 매니페스트 비정상/실패 상태({manifest.status})로 "
                    "Gold Data Mart 적재를 차단합니다."
                ),
                "upstream_workflow": resolved_workflow or None,
                "status": manifest.status,
                "error": manifest.error,
                "failed_workflows": {resolved_workflow: failed_detail} if resolved_workflow else {},
            },
        )

    # 3. 정상 휴장(EMPTY_MARKET) 조기 통과 및 SUCCESS 시 row_count > 0 기대 테이블 산출
    if manifest.status == MANIFEST_GOLD_EMPTY:
        return GoldManifestValidationResult(
            is_valid=True,
            all_empty=True,
            expected_tables=frozenset(),
        )

    expected_tables = _collect_expected_gold_tables(manifest, configured_tables)
    return GoldManifestValidationResult(
        is_valid=True,
        all_empty=False,
        expected_tables=expected_tables,
    )


def validate_silver_domains_completeness(
    expected_domains: Collection[str],
    loaded_domain_frames: Mapping[str, pd.DataFrame],
) -> DomainCompletenessValidationResult:
    """상류 Silver 매니페스트가 적재 예고한 기대 도메인이 실제 S3 판독 결과에 모두 존재하는지 검증한다.

    Args:
        expected_domains (Collection[str]): 상류 Silver 매니페스트에서 ``row_count > 0``으로 산출된 기대 도메인 집합.
        loaded_domain_frames (Mapping[str, pd.DataFrame]): 실제 S3에서 판독된 도메인별 DataFrame 매핑.

    Returns:
        DomainCompletenessValidationResult: 완결성 통과 여부 및 누락 도메인 목록·오류 상세.
    """
    # 1. 비어 있지 않은 실제 판독 도메인 집합과 기대 도메인 차집합 계산
    present_domains = {
        domain
        for domain, frame in loaded_domain_frames.items()
        if frame is not None and not (isinstance(frame, pd.DataFrame) and frame.empty)
    }
    missing_domains = tuple(sorted(set(expected_domains) - present_domains))

    # 2. 누락 도메인 존재 시 Silent Partial Mart 방지를 위해 즉시 실패 반환
    if missing_domains:
        return DomainCompletenessValidationResult(
            is_valid=False,
            missing_domains=missing_domains,
            error_info={
                "message": (
                    f"상류 Silver 매니페스트 기준 기대 도메인 {list(missing_domains)}이 "
                    "실제 S3 판독 결과에서 누락되어 Gold 적재를 차단합니다."
                ),
                "expected_domains": sorted(expected_domains),
                "loaded_domains": sorted(present_domains),
                "missing_domains": list(missing_domains),
            },
        )
    return DomainCompletenessValidationResult(is_valid=True)


def find_insufficient_lookback_domains(
    domain_frames: Mapping[str, pd.DataFrame],
    eval_start: datetime.date,
    lookback_trading_days: int,
    *,
    date_col: str = COL_TRADE_DATE,
) -> dict[str, int]:
    """각 도메인에서 평가 시작일(``eval_start``) 이하 고유 거래일 수가 룩백 임계치 미만인 도메인을 탐지한다.

    Args:
        domain_frames (Mapping[str, pd.DataFrame]): S3에서 판독된 도메인별 Silver 원장 DataFrame 매핑.
        eval_start (datetime.date): 평가 구간 시작일(구간 백필 시작점의 워밍업 부족 포함 기준일).
        lookback_trading_days (int): 요구되는 최소 룩백 고유 거래일 수 임계치.
        date_col (str, optional): 거래일 기준 컬럼명. 기본값 ``COL_TRADE_DATE``.

    Returns:
        dict[str, int]: 고유 거래일 수가 ``lookback_trading_days`` 미만인 ``{domain: observed_days}`` 매핑.
    """
    # 1. 임계치 하한 확인 및 eval_start 타임스탬프 tz-naive 자정 정규화
    if lookback_trading_days <= 0:
        return {}
    cutoff_ts = pd.Timestamp(eval_start)
    if cutoff_ts.tzinfo is not None:
        cutoff_ts = cutoff_ts.tz_localize(None)
    cutoff_ts = cutoff_ts.normalize().as_unit("ns")

    # 2. 도메인별 eval_start 이하 고유 거래일 수 집계 및 워밍업 부족 도메인 선별
    insufficient: dict[str, int] = {}
    for domain, frame in domain_frames.items():
        observed_days = _count_observed_trading_days(
            frame,
            cutoff_ts=cutoff_ts,
            date_col=date_col,
        )
        if observed_days < lookback_trading_days:
            insufficient[domain] = observed_days
    return insufficient


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _classify_upstream_silver_manifests(
    *,
    manifests: Mapping[str, SilverRunManifest | None],
    upstream_workflows: tuple[str, ...],
    require_manifests: bool,
) -> tuple[list[SilverRunManifest], tuple[str, ...], dict[str, dict[str, Any]]]:
    """상류 Silver 매니페스트 맵을 정상 목록·미존재 목록·비정상 상태 상세 맵으로 분류한다."""
    # 1. 각 상류 워크플로우의 매니페스트 존재 여부 및 정상 상태 화이트리스트 검증
    valid_manifests: list[SilverRunManifest] = []
    missing_workflows: list[str] = []
    invalid_statuses: dict[str, dict[str, Any]] = {}

    for workflow_id in upstream_workflows:
        manifest = manifests.get(workflow_id)
        if manifest is None:
            if require_manifests:
                missing_workflows.append(workflow_id)
            continue
        if manifest.status not in ALLOWED_UPSTREAM_SILVER_STATUSES:
            invalid_statuses[workflow_id] = {
                "status": manifest.status,
                "error": manifest.error,
            }
            continue
        valid_manifests.append(manifest)

    return valid_manifests, tuple(missing_workflows), invalid_statuses


def _collect_expected_silver_domains(
    valid_manifests: Sequence[SilverRunManifest],
    configured_domains: Collection[str],
) -> frozenset[str]:
    """정상 상류 Silver 매니페스트에서 적재 건수가 1건 이상인 도메인만 설정 도메인과 교집합 산출한다."""
    # 1. row_count > 0 도메인 합집합 후 Gold 설정 도메인 집합과 교집합 반환(0건 항목 거짓 실패 방지)
    non_empty_loaded = {
        domain
        for manifest in valid_manifests
        for domain, row_count in manifest.loaded_tables.items()
        if row_count > 0
    }
    return frozenset(non_empty_loaded & set(configured_domains))


def _collect_expected_gold_tables(
    manifest: GoldRunManifest,
    configured_tables: Collection[str],
) -> frozenset[str]:
    """정상 상류 Gold 매니페스트에서 적재 건수가 1건 이상인 테이블 집합을 산출한다."""
    # 1. row_count > 0 테이블만 추출 후 configured_tables 지정 시 교집합으로 제한
    non_empty_loaded = {
        table_name
        for table_name, row_count in manifest.loaded_tables.items()
        if row_count > 0
    }
    if configured_tables:
        return frozenset(non_empty_loaded & set(configured_tables))
    return frozenset(non_empty_loaded)


def _count_observed_trading_days(
    frame: pd.DataFrame,
    *,
    cutoff_ts: pd.Timestamp,
    date_col: str,
) -> int:
    """단일 도메인 프레임에서 기준일(cutoff_ts) 이하 고유 거래일 수를 안전하게 집계한다."""
    # 1. 빈 프레임·거래일 컬럼 누락 조기 반환 후 날짜 정규화 및 고유일 카운트
    if frame is None or frame.empty or date_col not in frame.columns:
        return 0
    normalized = normalize_trade_date_series(frame[date_col]).dropna()
    if normalized.empty:
        return 0
    return int(normalized.loc[normalized <= cutoff_ts].nunique())
