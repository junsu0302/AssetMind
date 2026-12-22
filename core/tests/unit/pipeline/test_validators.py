"""src.pipeline.controls.validators(매니페스트 게이트 · 도메인 완결성 · 룩백 워밍업 순수 검증) 단위 테스트."""

import datetime
from types import SimpleNamespace
from typing import Any

import pandas as pd

from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_EMPTY,
    MANIFEST_GOLD_FAILED,
    MANIFEST_GOLD_SUCCESS,
    MANIFEST_JOB_EMPTY,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    MANIFEST_SILVER_EMPTY,
    MANIFEST_SILVER_FAILED,
    MANIFEST_SILVER_SUCCESS,
    BronzeRunManifest,
    GoldRunManifest,
    JobRunRecord,
    SilverRunManifest,
)
from src.pipeline.controls.validators import (
    find_insufficient_lookback_domains,
    validate_silver_domains_completeness,
    validate_upstream_bronze_manifest,
    validate_upstream_gold_manifest,
    validate_upstream_silver_manifests,
)


def _make_silver_manifest(
    workflow_id: str,
    market: str,
    status: str,
    *,
    loaded_tables: dict[str, int] | None = None,
    error: str | None = None,
) -> SilverRunManifest:
    """결정론적 SilverRunManifest 소형 픽스처 객체를 생성한다."""
    return SilverRunManifest(
        workflow_id=workflow_id,
        market=market,
        execution_date="20260515",
        status=status,
        created_at="2026-05-15T16:10:00+09:00",
        loaded_tables=loaded_tables if loaded_tables is not None else {},
        error=error,
    )


def test_validate_upstream_bronze_manifest_handles_valid_missing_failed_and_all_empty() -> None:
    # 준비 (Arrange) — 정상(일부 휴장 포함), 전원 휴장, 실패 혼재 BronzeRunManifest
    valid_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T16:00:00+09:00",
        sources={},
        jobs={
            "kospi": JobRunRecord("kospi", "kis_mkt", "KIS", MANIFEST_JOB_SUCCESS, 5),
            "kosdaq_holiday": JobRunRecord("kosdaq_holiday", "kis_mkt", "KIS", MANIFEST_JOB_EMPTY, 0),
        },
    )
    all_empty_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T16:00:00+09:00",
        sources={},
        jobs={
            "kospi": JobRunRecord("kospi", "kis_mkt", "KIS", MANIFEST_JOB_EMPTY, 0),
            "ecos_10y": JobRunRecord("ecos_10y", "ecos_daily", "ECOS", MANIFEST_JOB_EMPTY, 0),
        },
    )
    failed_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T16:00:00+09:00",
        sources={},
        jobs={
            "z_fail": JobRunRecord("z_fail", "kis_mkt", "KIS", MANIFEST_JOB_FAILED, 0, "timeout"),
            "a_fail": JobRunRecord("a_fail", "ecos_daily", "ECOS", MANIFEST_JOB_FAILED, 0, "500 err"),
            "holiday_job": JobRunRecord("holiday_job", "kis_mkt", "KIS", MANIFEST_JOB_EMPTY, 0),
        },
    )

    # 실행 (Act) — 정상·전원 휴장·누락(필수/선택)·실패 작업 존재 5개 핵심 분기 검증
    res_valid = validate_upstream_bronze_manifest(
        valid_manifest, upstream_workflow="bronze_daily_asia"
    )
    res_all_empty = validate_upstream_bronze_manifest(
        all_empty_manifest, upstream_workflow="bronze_daily_asia"
    )
    res_missing_required = validate_upstream_bronze_manifest(
        None, upstream_workflow="bronze_daily_asia", require_manifest=True
    )
    res_missing_unlabeled = validate_upstream_bronze_manifest(None, require_manifest=True)
    res_missing_optional = validate_upstream_bronze_manifest(
        None, upstream_workflow="bronze_daily_asia", require_manifest=False
    )
    res_failed = validate_upstream_bronze_manifest(
        failed_manifest,
        upstream_workflow="bronze_daily_asia",
        fail_status="FAIL_READ",
    )

    # 검증 (Assert)
    assert res_valid.is_valid is True
    assert res_valid.failed_job_ids == ()
    assert res_valid.empty_job_count == 1
    assert res_valid.error_info is None

    assert res_all_empty.is_valid is True
    assert res_all_empty.failed_job_ids == ()
    assert res_all_empty.empty_job_count == len(all_empty_manifest.jobs)

    assert res_missing_required.is_valid is False
    assert res_missing_required.error_info is not None
    assert res_missing_required.error_info["missing_manifest"] is True
    assert res_missing_required.error_info["upstream_workflow"] == "bronze_daily_asia"
    assert "Bronze(bronze_daily_asia)" in res_missing_required.error_info["message"]

    assert res_missing_unlabeled.is_valid is False
    assert res_missing_unlabeled.error_info is not None
    assert res_missing_unlabeled.error_info["upstream_workflow"] is None

    assert res_missing_optional.is_valid is True
    assert res_missing_optional.error_info is None

    assert res_failed.is_valid is False
    assert res_failed.failed_job_ids == ("a_fail", "z_fail")
    assert res_failed.empty_job_count == 1
    assert res_failed.failed_details == (
        {"job_id": "a_fail", "status": "FAIL_READ", "reason": "500 err"},
        {"job_id": "z_fail", "status": "FAIL_READ", "reason": "timeout"},
    )
    assert res_failed.error_info is not None
    assert res_failed.error_info["failed_job_ids"] == ["a_fail", "z_fail"]


def test_validate_upstream_silver_manifests_computes_expected_domains_and_blocks_missing_or_failed() -> None:
    # 준비 (Arrange) — 3시장(asia·global·crypto) 상류 워크플로우 및 설정 도메인
    upstreams = ("silver_daily_asia", "silver_daily_global", "silver_daily_crypto")
    configured = ("macro", "market", "commodity", "crypto")

    all_success = {
        "silver_daily_asia": _make_silver_manifest(
            "silver_daily_asia",
            "asia",
            MANIFEST_SILVER_SUCCESS,
            loaded_tables={"macro": 3, "market": 5, "equity": 10},  # equity는 configured 밖 → 제외
        ),
        "silver_daily_global": _make_silver_manifest(
            "silver_daily_global",
            "global",
            MANIFEST_SILVER_SUCCESS,
            loaded_tables={"market": 4, "commodity": 0},  # 0건 도메인 → 거짓 실패 방지 제외
        ),
        "silver_daily_crypto": _make_silver_manifest(
            "silver_daily_crypto",
            "crypto",
            MANIFEST_SILVER_SUCCESS,
            loaded_tables={"crypto": 2},
        ),
    }
    mixed_missing_and_failed = {
        "silver_daily_asia": all_success["silver_daily_asia"],
        "silver_daily_global": None,
        "silver_daily_crypto": _make_silver_manifest(
            "silver_daily_crypto",
            "crypto",
            MANIFEST_SILVER_FAILED,
            error="upbit read error",
        ),
    }
    only_missing = {
        "silver_daily_asia": all_success["silver_daily_asia"],
        "silver_daily_global": None,
        "silver_daily_crypto": all_success["silver_daily_crypto"],
    }
    only_failed = {
        "silver_daily_asia": all_success["silver_daily_asia"],
        "silver_daily_global": all_success["silver_daily_global"],
        "silver_daily_crypto": _make_silver_manifest(
            "silver_daily_crypto",
            "crypto",
            MANIFEST_SILVER_FAILED,
            error="loader failed",
        ),
    }

    # 실행 (Act) — 3시장 정상(중복 upstream 정규화 포함), 누락+실패 동시 차단, 단독 누락 차단, 단독 실패 차단
    res_ok = validate_upstream_silver_manifests(
        all_success,
        (*upstreams, "silver_daily_asia"),
        configured,
        require_manifests=True,
    )
    res_both = validate_upstream_silver_manifests(
        mixed_missing_and_failed, upstreams, configured, require_manifests=True
    )
    res_missing = validate_upstream_silver_manifests(
        only_missing, (*upstreams, "silver_daily_global"), configured, require_manifests=True
    )
    res_failed = validate_upstream_silver_manifests(
        only_failed, upstreams, configured, require_manifests=True
    )

    # 검증 (Assert) — 기대 도메인 = configured ∩ (loaded_tables > 0), 누락·실패 상세 보존
    assert res_ok.is_valid is True
    assert res_ok.all_empty is False
    assert res_ok.expected_domains == frozenset({"macro", "market", "crypto"})
    assert res_ok.missing_workflows == ()
    assert res_ok.failed_workflows == ()
    assert res_ok.error_info is None

    assert res_both.is_valid is False
    assert res_both.missing_workflows == ("silver_daily_global",)
    assert res_both.failed_workflows == ("silver_daily_crypto",)
    assert res_both.error_info is not None
    assert res_both.error_info["missing_workflows"] == ["silver_daily_global"]
    assert res_both.error_info["failed_workflows"] == {
        "silver_daily_crypto": {"status": MANIFEST_SILVER_FAILED, "error": "upbit read error"}
    }

    assert res_missing.is_valid is False
    assert res_missing.missing_workflows == ("silver_daily_global",)
    assert res_missing.failed_workflows == ()
    assert res_missing.error_info is not None
    assert res_missing.error_info["missing_workflows"] == ["silver_daily_global"]
    assert res_missing.error_info["failed_workflows"] == {}
    assert "매니페스트 미존재" in res_missing.error_info["message"]
    assert "비정상/실패 상태" not in res_missing.error_info["message"]

    assert res_failed.is_valid is False
    assert res_failed.missing_workflows == ()
    assert res_failed.failed_workflows == ("silver_daily_crypto",)


def test_validate_upstream_silver_manifests_all_empty_and_partial_missing_invariant() -> None:
    # 준비 (Arrange) — 전원 휴장, 일부 휴장+일부 성공, require_manifests=False + 일부 누락 + 나머지 휴장 조합
    upstreams = ("silver_daily_asia", "silver_daily_global", "silver_daily_crypto")
    configured = ("macro", "market", "crypto")

    all_empty = {
        "silver_daily_asia": _make_silver_manifest("silver_daily_asia", "asia", MANIFEST_SILVER_EMPTY),
        "silver_daily_global": _make_silver_manifest("silver_daily_global", "global", MANIFEST_SILVER_EMPTY),
        "silver_daily_crypto": _make_silver_manifest("silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY),
    }
    mixed_success_and_empty = {
        "silver_daily_asia": _make_silver_manifest("silver_daily_asia", "asia", MANIFEST_SILVER_EMPTY),
        "silver_daily_global": _make_silver_manifest("silver_daily_global", "global", MANIFEST_SILVER_EMPTY),
        "silver_daily_crypto": _make_silver_manifest(
            "silver_daily_crypto",
            "crypto",
            MANIFEST_SILVER_SUCCESS,
            loaded_tables={"crypto": 1},
        ),
    }
    missing_plus_empty = {
        "silver_daily_asia": None,
        "silver_daily_global": _make_silver_manifest("silver_daily_global", "global", MANIFEST_SILVER_EMPTY),
        "silver_daily_crypto": _make_silver_manifest("silver_daily_crypto", "crypto", MANIFEST_SILVER_EMPTY),
    }

    # 실행 (Act)
    res_all_empty = validate_upstream_silver_manifests(all_empty, upstreams, configured)
    res_mixed = validate_upstream_silver_manifests(mixed_success_and_empty, upstreams, configured)
    res_missing_optional_empty = validate_upstream_silver_manifests(
        missing_plus_empty,
        upstreams,
        configured,
        require_manifests=False,
    )
    res_no_upstreams = validate_upstream_silver_manifests({}, (), configured)

    # 검증 (Assert) — 전원 휴장만 all_empty=True; 일부 누락+나머지 휴장은 all_empty=False 불변식 엄수
    assert res_all_empty.is_valid is True
    assert res_all_empty.all_empty is True
    assert res_all_empty.expected_domains == frozenset()

    assert res_mixed.is_valid is True
    assert res_mixed.all_empty is False
    assert res_mixed.expected_domains == frozenset({"crypto"})

    assert res_missing_optional_empty.is_valid is True
    assert res_missing_optional_empty.all_empty is False
    assert res_missing_optional_empty.expected_domains == frozenset()

    assert res_no_upstreams.is_valid is True
    assert res_no_upstreams.all_empty is False


def test_validate_silver_domains_completeness_blocks_missing_and_empty_frames() -> None:
    # 준비 (Arrange) — 행 보유 도메인 vs 빈 DataFrame vs 키 누락 도메인
    non_empty_df = pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-15")], "close": [2600.0]})
    empty_df = pd.DataFrame(columns=["trade_date", "close"])

    # 실행 (Act) — 1) 기대 도메인 전원 존재(추가 도메인 허용)  2) 키 누락 + 빈 프레임(row_count==0) 차단  3) 기대 도메인 공집합
    res_complete = validate_silver_domains_completeness(
        expected_domains=("macro", "market"),
        loaded_domain_frames={"macro": non_empty_df, "market": non_empty_df, "crypto": non_empty_df},
    )
    res_partial = validate_silver_domains_completeness(
        expected_domains=("macro", "market", "crypto"),
        loaded_domain_frames={
            "macro": non_empty_df,
            "market": empty_df,  # Silent Partial Mart: 키는 있으나 0행
            # crypto: 키 자체가 누락
        },
    )
    res_empty_expected = validate_silver_domains_completeness(
        expected_domains=(),
        loaded_domain_frames={},
    )

    # 검증 (Assert)
    assert res_complete.is_valid is True
    assert res_complete.missing_domains == ()
    assert res_complete.error_info is None

    assert res_partial.is_valid is False
    assert res_partial.missing_domains == ("crypto", "market")
    assert res_partial.error_info is not None
    assert res_partial.error_info["expected_domains"] == ["crypto", "macro", "market"]
    assert res_partial.error_info["loaded_domains"] == ["macro"]
    assert res_partial.error_info["missing_domains"] == ["crypto", "market"]

    assert res_empty_expected.is_valid is True


def _make_gold_manifest(
    workflow_id: str,
    status: str,
    *,
    loaded_tables: dict[str, int] | None = None,
    error: str | None = None,
) -> GoldRunManifest:
    """결정론적 GoldRunManifest 소형 픽스처 객체를 생성한다."""
    return GoldRunManifest(
        workflow_id=workflow_id,
        execution_date="20260515",
        status=status,
        created_at="2026-05-15T17:00:00+09:00",
        loaded_tables=loaded_tables if loaded_tables is not None else {},
        evaluated_days=1 if status == MANIFEST_GOLD_SUCCESS else 0,
        error=error,
    )


def test_validate_upstream_gold_manifest_handles_four_branches_and_workflow_labels() -> None:
    # 준비 (Arrange) — Gold 상류 4분기(None, FAILED/미허용 상태, EMPTY_MARKET, SUCCESS) 및 라벨 포맷팅 입력
    failed_mf = _make_gold_manifest(
        "  gold_from_manifest  ",
        MANIFEST_GOLD_FAILED,
        error="feature store write failed",
    )
    disallowed_status_mf: Any = SimpleNamespace(
        workflow_id="   ",
        status="RUNNING",
        error="still running",
    )
    empty_mf = _make_gold_manifest("gold_daily_feature_store", MANIFEST_GOLD_EMPTY)
    success_mf = _make_gold_manifest(
        "gold_daily_feature_store",
        MANIFEST_GOLD_SUCCESS,
        loaded_tables={"macro": 5, "market": 0, "equity": 10, "cross_domain": 3},
    )

    # 실행 (Act) — 1) manifest is None (필수/라벨명시, 필수/공백라벨, 선택)
    res_none_labeled = validate_upstream_gold_manifest(
        None, upstream_workflow="  gold_daily_feature_store  ", require_manifest=True
    )
    res_none_blank = validate_upstream_gold_manifest(
        None, upstream_workflow="   ", require_manifest=True
    )
    res_none_optional = validate_upstream_gold_manifest(
        None, upstream_workflow="gold_daily_feature_store", require_manifest=False
    )

    # 2) FAILED 및 미허용 상태 — 명시 라벨 vs manifest.workflow_id 폴백 vs 둘 다 공백
    res_failed_explicit = validate_upstream_gold_manifest(
        failed_mf, upstream_workflow="explicit_gold_wf"
    )
    res_failed_fallback = validate_upstream_gold_manifest(failed_mf, upstream_workflow="   ")
    res_disallowed_unlabeled = validate_upstream_gold_manifest(
        disallowed_status_mf, upstream_workflow=""
    )

    # 3) EMPTY_MARKET 조기 통과
    res_empty = validate_upstream_gold_manifest(
        empty_mf,
        upstream_workflow="gold_daily_feature_store",
        configured_tables=("macro", "market"),
    )

    # 4) SUCCESS — configured_tables 교집합(0건·미설정 테이블 제외) vs configured_tables 생략(row_count > 0 전체)
    res_success_filtered = validate_upstream_gold_manifest(
        success_mf,
        upstream_workflow="gold_daily_feature_store",
        configured_tables=("macro", "market", "cross_domain"),
    )
    res_success_all = validate_upstream_gold_manifest(
        success_mf,
        upstream_workflow="gold_daily_feature_store",
    )

    # 검증 (Assert)
    assert res_none_labeled.is_valid is False
    assert res_none_labeled.missing_workflows == ("gold_daily_feature_store",)
    assert res_none_labeled.error_info is not None
    assert res_none_labeled.error_info["missing_manifest"] is True
    assert res_none_labeled.error_info["upstream_workflow"] == "gold_daily_feature_store"
    assert "Gold(gold_daily_feature_store)" in res_none_labeled.error_info["message"]

    assert res_none_blank.is_valid is False
    assert res_none_blank.missing_workflows == ()
    assert res_none_blank.error_info is not None
    assert res_none_blank.error_info["upstream_workflow"] is None
    assert "Gold 매니페스트" in res_none_blank.error_info["message"]

    assert res_none_optional.is_valid is True
    assert res_none_optional.all_empty is False
    assert res_none_optional.expected_tables == frozenset()

    assert res_failed_explicit.is_valid is False
    assert res_failed_explicit.failed_workflows == ("explicit_gold_wf",)
    assert res_failed_explicit.error_info is not None
    assert res_failed_explicit.error_info["upstream_workflow"] == "explicit_gold_wf"
    assert "Gold(explicit_gold_wf)" in res_failed_explicit.error_info["message"]
    assert res_failed_explicit.error_info["failed_workflows"] == {
        "explicit_gold_wf": {"status": MANIFEST_GOLD_FAILED, "error": "feature store write failed"}
    }

    assert res_failed_fallback.is_valid is False
    assert res_failed_fallback.failed_workflows == ("gold_from_manifest",)
    assert res_failed_fallback.error_info is not None
    assert res_failed_fallback.error_info["upstream_workflow"] == "gold_from_manifest"
    assert "Gold(gold_from_manifest)" in res_failed_fallback.error_info["message"]

    assert res_disallowed_unlabeled.is_valid is False
    assert res_disallowed_unlabeled.failed_workflows == ()
    assert res_disallowed_unlabeled.error_info is not None
    assert res_disallowed_unlabeled.error_info["upstream_workflow"] is None
    assert res_disallowed_unlabeled.error_info["failed_workflows"] == {}
    assert res_disallowed_unlabeled.error_info["status"] == "RUNNING"
    assert "Gold 매니페스트" in res_disallowed_unlabeled.error_info["message"]

    assert res_empty.is_valid is True
    assert res_empty.all_empty is True
    assert res_empty.expected_tables == frozenset()
    assert res_empty.error_info is None

    assert res_success_filtered.is_valid is True
    assert res_success_filtered.all_empty is False
    assert res_success_filtered.expected_tables == frozenset({"macro", "cross_domain"})
    assert res_success_all.is_valid is True
    assert res_success_all.expected_tables == frozenset({"macro", "equity", "cross_domain"})


def test_find_insufficient_lookback_domains_counts_unique_dates_up_to_eval_start_and_boundaries() -> None:
    # 준비 (Arrange) — 충분(3일), 중복일 행 다수·고유일 미달(2일), 미래일 제외 후 미달(2일), 빈 프레임·날짜 누락·전부 무효 날짜
    eval_start = datetime.date(2026, 5, 15)
    domain_frames: dict[str, pd.DataFrame] = {
        "sufficient_exact": pd.DataFrame(
            {"trade_date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-15"])}
        ),
        "duplicate_days_insufficient": pd.DataFrame(
            {
                "trade_date": pd.to_datetime(
                    ["2026-05-14", "2026-05-14", "2026-05-15", "2026-05-15"]
                )
            }
        ),
        "future_excluded_insufficient": pd.DataFrame(
            {
                "trade_date": pd.to_datetime(
                    ["2026-05-14", "2026-05-15", "2026-05-16", "2026-05-17"]
                )
            }
        ),
        "empty_frame": pd.DataFrame(columns=["trade_date"]),
        "missing_date_col": pd.DataFrame({"close": [100.0, 101.0, 102.0]}),
        "all_invalid_dates": pd.DataFrame({"trade_date": ["not-a-date", None]}),
    }

    # 실행 (Act) — 기본 eval_start, tz-aware Timestamp 경계, lookback <= 0 조기 반환, 커스텀 date_col
    insufficient = find_insufficient_lookback_domains(
        domain_frames,
        eval_start=eval_start,
        lookback_trading_days=3,
    )
    insufficient_tz = find_insufficient_lookback_domains(
        {"market": domain_frames["duplicate_days_insufficient"]},
        eval_start=pd.Timestamp("2026-05-15 16:00:00", tz="Asia/Seoul"),  # type: ignore[arg-type]
        lookback_trading_days=3,
    )
    disabled_zero = find_insufficient_lookback_domains(
        domain_frames, eval_start=eval_start, lookback_trading_days=0
    )
    custom_col = find_insufficient_lookback_domains(
        {"macro": pd.DataFrame({"obs_dt": ["2026-05-14", "2026-05-15"]})},
        eval_start=eval_start,
        lookback_trading_days=3,
        date_col="obs_dt",
    )

    # 검증 (Assert)
    assert insufficient == {
        "duplicate_days_insufficient": 2,
        "future_excluded_insufficient": 2,
        "empty_frame": 0,
        "missing_date_col": 0,
        "all_invalid_dates": 0,
    }
    assert "sufficient_exact" not in insufficient
    assert insufficient_tz == {"market": 2}
    assert disabled_zero == {}
    assert custom_col == {"macro": 2}
