"""ETL 도메인 계획 수립·실행 엔진(src.cli.etl) 및 통합 CLI 진입점(src.cli.__main__) 단위 테스트."""

from __future__ import annotations

import datetime
import io
import json
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import pytest

from src.cli import __main__ as cli_main
from src.cli import etl as etl_module
from src.cli.etl import (
    ETL_LAYERS,
    EtlStep,
    execute_etl_request,
    plan_etl_steps,
    resolve_default_target_date,
    split_date_range,
)
from src.common.dtos import EXTRACT_MODE_RANGE, EXTRACT_MODE_TODAY
from src.exceptions import ConfigErrorCode, ConfigurationError


def _make_stub_config(
    workflows: dict[str, Any] | None = None,
    *,
    env: str = "test",
    with_pipeline: bool = True,
) -> SimpleNamespace:
    """execute_etl_request 실실행·dry_run 경계 검증용 최소 설정 스텁을 생성한다."""
    default_workflows = {
        "bronze_daily_asia": {},
        "bronze_daily_crypto": {},
        "bronze_daily_global": {},
        "silver_daily_asia": {},
        "silver_daily_crypto": {},
        "silver_daily_global": {},
        "gold_daily_feature_store": {},
    }
    gold_dataset = SimpleNamespace(bucket_name="assetmind-gold")
    s3_backend = SimpleNamespace(region="ap-northeast-2", io_policy=None)
    storage = SimpleNamespace(resolve_s3_dataset=lambda layer: (gold_dataset, s3_backend))
    logging_cfg = SimpleNamespace(
        level="INFO",
        filename="etl.log",
        enable_file_handler=False,
        console_format="color",
    )
    paths_cfg = SimpleNamespace(log_dir="/tmp/assetmind-test-logs")
    return SimpleNamespace(
        env=env,
        pipeline=SimpleNamespace(workflows=default_workflows if workflows is None else workflows) if with_pipeline else None,
        global_config=SimpleNamespace(logging=logging_cfg, paths=paths_cfg, storage=storage),
    )


class _MiniLockS3:
    """execute_etl_request 락 경계 검증용 최소 인메모리 S3 페이크."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, str]] = {}
        self.acquired_keys: list[str] = []

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        key = kwargs["Key"]
        self.acquired_keys.append(key)
        self.objects[(kwargs["Bucket"], key)] = (bytes(kwargs["Body"]), '"etag-1"')
        return {"ETag": '"etag-1"'}

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        body, etag = self.objects[(kwargs["Bucket"], kwargs["Key"])]
        return {"Body": io.BytesIO(body), "ETag": etag}

    def delete_object(self, **kwargs: Any) -> dict[str, Any]:
        self.objects.pop((kwargs["Bucket"], kwargs["Key"]), None)
        return {}


def test_resolve_default_target_date_handles_normal_dst_boundaries_and_invalid_inputs() -> None:
    # 준비 (Arrange) — 일반일·미국 서머타임(23시간 봄 전진·25시간 가을 후퇴) 경계 UTC 시각 및 naive/비-UTC aware 입력
    # 2026-04-15 16:00 UTC == 2026-04-16 01:00 Asia/Seoul → D-1 == 20260415
    seoul_utc = datetime.datetime(2026, 4, 15, 16, 0, tzinfo=datetime.UTC)
    # 2026-01-15 03:00 UTC == 2026-01-14 22:00 America/New_York (EST) → D-1 == 20260113
    ny_winter_naive = datetime.datetime(2026, 1, 15, 3, 0)
    # 미국 DST 봄 전진(2026-03-08, 23시간 일자): 2026-03-09 04:30 UTC == 2026-03-09 00:30 EDT
    # (24시간 차감 시 2026-03-07 23:30 EST로 오산되지만 로컬 달력일 D-1은 20260308)
    dst_spring_forward_utc = datetime.datetime(2026, 3, 9, 4, 30, tzinfo=datetime.UTC)
    # 미국 DST 가을 후퇴(2026-11-01, 25시간 일자): 2026-11-02 04:30 UTC == 2026-11-01 23:30 EST
    # (24시간 차감 시 2026-11-01 00:30 EDT로 오산되지만 로컬 달력일 D-1은 20261031)
    dst_fall_back_utc = datetime.datetime(2026, 11, 2, 4, 30, tzinfo=datetime.UTC)
    # KST(+09:00) aware 시각 전달 시 UTC 정규화 후 America/New_York 변환: 2026-04-16 05:00+09:00 == 2026-04-15 20:00 UTC == 2026-04-15 16:00 EDT → D-1 == 20260414
    kst_aware = datetime.datetime(2026, 4, 16, 5, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=9)))

    # 실행 (Act)
    seoul_date = resolve_default_target_date("Asia/Seoul", seoul_utc)
    ny_winter_date = resolve_default_target_date("America/New_York", ny_winter_naive)
    dst_spring_date = resolve_default_target_date("America/New_York", dst_spring_forward_utc)
    dst_fall_date = resolve_default_target_date("America/New_York", dst_fall_back_utc)
    ny_from_kst = resolve_default_target_date("America/New_York", kst_aware)
    default_now_date = resolve_default_target_date("Asia/Seoul")

    # 검증 (Assert)
    assert seoul_date == "20260415"
    assert ny_winter_date == "20260113"
    assert dst_spring_date == "20260308"
    assert dst_fall_date == "20261031"
    assert ny_from_kst == "20260414"
    assert len(default_now_date) == 8 and default_now_date.isdigit()

    for bad_tz in ("", "Mars/Olympus", 123):
        with pytest.raises(ConfigurationError) as exc_info:
            resolve_default_target_date(bad_tz, seoul_utc)  # type: ignore[arg-type]
        assert exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    with pytest.raises(ConfigurationError) as dt_exc:
        resolve_default_target_date("Asia/Seoul", datetime.date(2026, 4, 15))  # type: ignore[arg-type]
    assert dt_exc.value.details["key_name"] == "now_utc"


def test_split_date_range_chunks_none_year_month_leap_overflow_and_rejects_invalid() -> None:
    # 준비 (Arrange) — 윤년·연말·9999-12-31 상한 경계 구간 및 오류 입력

    # 실행 (Act)
    none_chunks = split_date_range("20240228", "20240301", chunk_by="none")
    year_chunks = split_date_range("20231115", "20250210", chunk_by="YEAR")
    max_date_chunks = split_date_range("99981215", "99991231", chunk_by="year")
    month_leap_chunks = split_date_range("20240120", "20240305", chunk_by="month")
    month_exact_end_boundary = split_date_range("20240228", "20240301", chunk_by="month")
    month_year_boundary = split_date_range("20241220", "20250110", chunk_by="month")

    # 검증 (Assert)
    assert none_chunks == [("20240228", "20240301")]
    assert year_chunks == [("20231115", "20231231"), ("20240101", "20241231"), ("20250101", "20250210")]
    assert max_date_chunks == [("99981215", "99981231"), ("99990101", "99991231")]
    assert month_leap_chunks == [("20240120", "20240131"), ("20240201", "20240229"), ("20240301", "20240305")]
    assert month_exact_end_boundary == [("20240228", "20240229"), ("20240301", "20240301")]
    assert month_year_boundary == [("20241220", "20241231"), ("20250101", "20250110")]

    for start, end, mode in (
        (None, None, "none"),
        ("20240101", None, "none"),
        ("20240201", "20240101", "none"),
        ("20240101", "20240131", "week"),
    ):
        with pytest.raises(ConfigurationError):
            split_date_range(start, end, chunk_by=mode)


def test_plan_etl_steps_run_topological_sort_timezones_catalog_and_validation() -> None:
    # 준비 (Arrange) — 서울(2026-04-16 05:00)과 뉴욕(2026-04-15 16:00)의 로컬 날짜가 갈리는 UTC 기준 시각
    split_utc = datetime.datetime(2026, 4, 15, 20, 0, tzinfo=datetime.UTC)

    # 실행 (Act) — 역순·중복 문자열 레이어 + global 그룹 + publish_catalog, 시퀀스 레이어 + 단독 gold_feature_store D-1
    global_steps = plan_etl_steps(
        "run",
        layers="gold_feature_store, silver, BRONZE, silver",
        group="global",
        publish_catalog=True,
        catalog_layer="gold",
        now_utc=split_utc,
    )
    asia_steps = plan_etl_steps("run", layers=["bronze"], group="asia", now_utc=split_utc)
    asia_mixed_gold_steps = plan_etl_steps("run", layers="bronze,gold_feature_store", group="asia", now_utc=split_utc)
    all_group_bronze_steps = plan_etl_steps("run", layers=["bronze"], group="all", now_utc=split_utc)
    gold_only_steps = plan_etl_steps("run", layers=("gold_feature_store",), group="all", now_utc=split_utc)
    tz_override_steps = plan_etl_steps(
        "run",
        layers="bronze",
        group="global",
        timezone_name="Asia/Seoul",
        now_utc=split_utc,
    )
    explicit_tz_date_steps = plan_etl_steps(
        "run",
        layers="bronze",
        group="global",
        date="20260410",
        timezone_name="Asia/Seoul",
        now_utc=split_utc,
    )

    # 검증 (Assert) — 위상 정렬(bronze -> silver -> gold_feature_store -> catalog 1회), 타임존 D-1 분기, 불변 DTO 직렬화
    assert [(s.kind, s.target, s.extract_mode, s.execution_date) for s in global_steps] == [
        ("workflow", "bronze_daily_global", EXTRACT_MODE_TODAY, "20260414"),
        ("workflow", "silver_daily_global", EXTRACT_MODE_TODAY, "20260414"),
        ("workflow", "gold_daily_feature_store", EXTRACT_MODE_TODAY, "20260414"),
        ("catalog", "gold", None, None),
    ]
    assert global_steps[0].to_dict() == {
        "kind": "workflow",
        "target": "bronze_daily_global",
        "extract_mode": EXTRACT_MODE_TODAY,
        "execution_date": "20260414",
        "start_date": None,
        "end_date": None,
    }
    with pytest.raises(FrozenInstanceError):
        global_steps[0].target = "mutated"  # type: ignore[misc]

    assert asia_steps == [
        EtlStep(kind="workflow", target="bronze_daily_asia", extract_mode=EXTRACT_MODE_TODAY, execution_date="20260415")
    ]
    assert [(s.target, s.execution_date) for s in asia_mixed_gold_steps] == [
        ("bronze_daily_asia", "20260415"),
        ("gold_daily_feature_store", "20260415"),
    ]
    assert [s.target for s in all_group_bronze_steps] == [
        "bronze_daily_asia",
        "bronze_daily_crypto",
        "bronze_daily_global",
    ]
    assert all(s.execution_date == "20260415" for s in all_group_bronze_steps)
    assert gold_only_steps == [
        EtlStep(kind="workflow", target="gold_daily_feature_store", extract_mode=EXTRACT_MODE_TODAY, execution_date="20260414")
    ]
    assert tz_override_steps == [
        EtlStep(kind="workflow", target="bronze_daily_global", extract_mode=EXTRACT_MODE_TODAY, execution_date="20260415")
    ]
    assert explicit_tz_date_steps[0].execution_date == "20260410"

    # 금지 인자·빈/잘못된 layers·bytes·잘못된 timezone_name 조기 차단·미등록 워크플로우 차단 검증
    invalid_calls: tuple[dict[str, Any], ...] = (
        {"layers": "bronze", "start_date": "20260401"},
        {"layers": "bronze", "workflow_id": "bronze_daily_global"},
        {"layers": ""},
        {"layers": "bronze,,silver"},
        {"layers": ["bronze", "   "]},
        {"layers": b"bronze"},
        {"layers": 123},
        {"layers": "platinum"},
        {"layers": "bronze", "date": "20260410", "timezone_name": "Mars/Olympus"},
        {"layers": "bronze", "group": "global", "available_workflows": ["bronze_daily_asia"]},
    )
    for kwargs in invalid_calls:
        with pytest.raises(ConfigurationError):
            plan_etl_steps("run", **kwargs)


def test_plan_etl_steps_backfill_catalog_and_workflow_actions() -> None:
    # 준비 (Arrange) — backfill 청크·catalog 3종·workflow TODAY/RANGE 계획 입력

    # 실행 (Act)
    backfill_month = plan_etl_steps(
        "backfill",
        layers="silver,bronze",
        group="global",
        start_date="20240220",
        end_date="20240305",
        chunk_by="month",
        publish_catalog=True,
    )
    backfill_year = plan_etl_steps(
        "backfill",
        layers="gold_feature_store",
        start_date="20241220",
        end_date="20250110",
        chunk_by="year",
    )
    catalog_steps = [
        plan_etl_steps("catalog", catalog_layer=layer, publish_catalog=True)
        for layer in ("all", "silver", "gold")
    ]
    wf_today_none = plan_etl_steps("workflow", workflow_id="  bronze_daily_global ")
    wf_today_date = plan_etl_steps("workflow", workflow_id="silver_daily_global", date="20260410")
    wf_range = plan_etl_steps("workflow", workflow_id="gold_daily_feature_store", start_date="20260401", end_date="20260410")

    # 검증 (Assert) — 청크별 위상 전개 + 후행 카탈로그 1회, catalog 중복 방지, workflow TODAY/RANGE
    assert [(s.kind, s.target, s.extract_mode, s.start_date, s.end_date) for s in backfill_month] == [
        ("workflow", "bronze_daily_global", EXTRACT_MODE_RANGE, "20240220", "20240229"),
        ("workflow", "silver_daily_global", EXTRACT_MODE_RANGE, "20240220", "20240229"),
        ("workflow", "bronze_daily_global", EXTRACT_MODE_RANGE, "20240301", "20240305"),
        ("workflow", "silver_daily_global", EXTRACT_MODE_RANGE, "20240301", "20240305"),
        ("catalog", "all", None, None, None),
    ]
    assert [(s.start_date, s.end_date) for s in backfill_year] == [
        ("20241220", "20241231"),
        ("20250101", "20250110"),
    ]
    assert catalog_steps == [
        [EtlStep(kind="catalog", target="all")],
        [EtlStep(kind="catalog", target="silver")],
        [EtlStep(kind="catalog", target="gold")],
    ]
    assert wf_today_none == [EtlStep(kind="workflow", target="bronze_daily_global", extract_mode=EXTRACT_MODE_TODAY, execution_date=None)]
    assert wf_today_date == [EtlStep(kind="workflow", target="silver_daily_global", extract_mode=EXTRACT_MODE_TODAY, execution_date="20260410")]
    assert wf_range == [
        EtlStep(
            kind="workflow",
            target="gold_daily_feature_store",
            extract_mode=EXTRACT_MODE_RANGE,
            start_date="20260401",
            end_date="20260410",
        )
    ]

    # 액션별 금지 인자 및 누락 인자 차단
    for action, kwargs in (
        ("backfill", {"layers": "bronze", "start_date": "20240101", "end_date": "20240102", "date": "20240101"}),
        ("backfill", {"layers": "bronze", "start_date": "20240101", "end_date": "20240102", "workflow_id": "bronze_daily_global"}),
        ("backfill", {"start_date": "20240101", "end_date": "20240102"}),
        ("catalog", {"layers": "silver"}),
        ("catalog", {"date": "20260415"}),
        ("workflow", {"workflow_id": "bronze_daily_global", "date": "20260410", "start_date": "20260401", "end_date": "20260410"}),
        ("workflow", {"workflow_id": "bronze_daily_global", "layers": "bronze"}),
        ("workflow", {"workflow_id": "   "}),
    ):
        with pytest.raises(ConfigurationError):
            plan_etl_steps(action, **kwargs)


def test_execute_etl_request_dry_run_has_zero_side_effects_and_validates_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — dry_run 시 로깅·시크릿·락·워크플로우 호출을 즉시 실패시키는 감시 스텁 주입
    stub_config = _make_stub_config()
    monkeypatch.setattr(etl_module, "load_config", lambda domains=None: stub_config)
    monkeypatch.setattr(
        etl_module.LogManager,
        "configure",
        staticmethod(lambda **_kw: pytest.fail("dry_run에서 LogManager.configure가 호출되면 안 됩니다.")),
    )
    monkeypatch.setattr(etl_module, "S3Settings", lambda: pytest.fail("dry_run에서 S3Settings가 호출되면 안 됩니다."))
    monkeypatch.setattr(etl_module, "acquire_s3_lock", lambda *_a, **_kw: pytest.fail("dry_run에서 락이 호출되면 안 됩니다."))
    monkeypatch.setattr(
        etl_module, "create_boto3_s3_client", lambda *_a, **_kw: pytest.fail("dry_run에서 S3 클라이언트가 생성되면 안 됩니다.")
    )
    monkeypatch.setattr(
        etl_module.asyncio, "run", lambda *_a, **_kw: pytest.fail("dry_run에서 워크플로우가 실행되면 안 됩니다.")
    )

    # 실행 (Act)
    dry_result = execute_etl_request(
        {"action": "run", "layers": "bronze,silver", "group": "global", "date": "20260415", "dry_run": True}
    )

    # 검증 (Assert)
    assert dry_result == {
        "status": "DRY_RUN",
        "env": "test",
        "action": "run",
        "steps": [
            {
                "kind": "workflow",
                "target": "bronze_daily_global",
                "extract_mode": EXTRACT_MODE_TODAY,
                "execution_date": "20260415",
                "start_date": None,
                "end_date": None,
            },
            {
                "kind": "workflow",
                "target": "silver_daily_global",
                "extract_mode": EXTRACT_MODE_TODAY,
                "execution_date": "20260415",
                "start_date": None,
                "end_date": None,
            },
        ],
        "warnings": [],
    }

    # 화이트리스트 외 키(비문자열 포함)·비공백 선택자·비엄격 bool·잘못된 lock 옵션·비매핑·pipeline 도메인 누락 차단
    invalid_payloads: tuple[Any, ...] = (
        ["not-a-mapping"],
        {"action": "   "},
        {"action": "catalog", 123: "non-str-key", "unknown_flag": True},
        {"action": "catalog", "dry_run": "true"},
        {"action": "catalog", "no_lock": 1},
        {"action": "catalog", "lock_ttl_seconds": 0},
        {"action": "catalog", "lock_ttl_seconds": True},
        {"action": "catalog", "lock_ttl_seconds": 1.5},
        {"action": "catalog", "lock_scope": "bad/scope"},
    )
    for bad_payload in invalid_payloads:
        with pytest.raises(ConfigurationError) as exc_info:
            execute_etl_request(bad_payload)
        assert exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION

    monkeypatch.setattr(etl_module, "load_config", lambda domains=None: _make_stub_config(with_pipeline=False))
    with pytest.raises(ConfigurationError) as missing_domain_exc:
        execute_etl_request({"action": "catalog", "dry_run": True})
    assert missing_domain_exc.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND


def test_execute_etl_request_real_execution_locks_and_catalog_failure_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 최소 설정·인메모리 락 S3·워크플로우·카탈로그 경계 스텁 구성
    import src.main as main_module
    import src.pipeline.controls.catalog as catalog_module

    stub_config = _make_stub_config()
    stub_s3_settings = SimpleNamespace(endpoint_url=None)
    mini_s3 = _MiniLockS3()
    workflow_calls: list[dict[str, Any]] = []
    catalog_calls: list[str] = []
    s3_client_creations = 0

    async def _fake_run_workflow(workflow_id: str, **kwargs: Any) -> dict[str, Any]:
        workflow_calls.append({"workflow_id": workflow_id, **kwargs})
        return {"status": "SUCCESS", "workflow_id": workflow_id}

    def _fake_create_s3(region: Any, settings: Any, io_policy: Any = None) -> _MiniLockS3:
        nonlocal s3_client_creations
        s3_client_creations += 1
        return mini_s3

    monkeypatch.setattr(etl_module, "load_config", lambda domains=None: stub_config)
    monkeypatch.setattr(etl_module, "S3Settings", lambda: stub_s3_settings)
    monkeypatch.setattr(etl_module, "create_boto3_s3_client", _fake_create_s3)
    monkeypatch.setattr(main_module, "run_workflow", _fake_run_workflow)
    monkeypatch.setattr(
        catalog_module,
        "publish_silver_catalog",
        lambda cfg, s3: (catalog_calls.append("silver"), {"layer": "silver"})[1],
    )
    monkeypatch.setattr(
        catalog_module,
        "publish_gold_catalog",
        lambda cfg, s3: (catalog_calls.append("gold"), {"layer": "gold"})[1],
    )

    # 실행 (Act) 1 — no_lock=True 단건 실행(S3 락 미생성)
    no_lock_result = execute_etl_request(
        {"action": "run", "layers": "bronze", "group": "global", "date": "20260415", "no_lock": True}
    )

    # 실행 (Act) 2 — 기본 락 스코프(pipeline + 하한 ttl=1 / catalog), 커스텀 lock_scope 오버라이드 + 카탈로그 성공
    locked_run = execute_etl_request(
        {"action": "run", "layers": "silver", "group": "global", "date": "20260415", "lock_ttl_seconds": 1}
    )
    locked_catalog = execute_etl_request({"action": "catalog", "catalog_layer": "all"})
    custom_scope_catalog = execute_etl_request(
        {"action": "catalog", "catalog_layer": "silver", "lock_scope": "custom_scope"}
    )
    gold_only_catalog = execute_etl_request({"action": "catalog", "catalog_layer": "gold", "no_lock": True})

    # 검증 (Assert) 1·2
    assert no_lock_result["status"] == "SUCCESS"
    assert no_lock_result["lock"] is None
    assert locked_run["lock"]["scope"] == "pipeline"
    assert locked_run["lock"]["ttl_seconds"] == 1
    assert locked_catalog["lock"]["scope"] == "catalog"
    assert custom_scope_catalog["lock"]["scope"] == "custom_scope"
    assert custom_scope_catalog["results"][0]["result"] == {"silver": {"layer": "silver"}}
    assert gold_only_catalog["results"][0]["result"] == {"gold": {"layer": "gold"}}
    assert s3_client_creations == 3
    assert mini_s3.acquired_keys == [
        "_locks/etl/pipeline.lock",
        "_locks/etl/catalog.lock",
        "_locks/etl/custom_scope.lock",
    ]
    assert mini_s3.objects == {}
    assert workflow_calls == [
        {
            "workflow_id": "bronze_daily_global",
            "execution_date": "20260415",
            "start_date": None,
            "end_date": None,
            "extract_mode": EXTRACT_MODE_TODAY,
            "config": stub_config,
            "s3_settings": stub_s3_settings,
        },
        {
            "workflow_id": "silver_daily_global",
            "execution_date": "20260415",
            "start_date": None,
            "end_date": None,
            "extract_mode": EXTRACT_MODE_TODAY,
            "config": stub_config,
            "s3_settings": stub_s3_settings,
        },
    ]
    assert catalog_calls == ["silver", "gold", "silver", "gold"]

    # 준비 (Arrange) 3 — 카탈로그 발행 예외(민감 Bearer 토큰 포함) 주입
    monkeypatch.setattr(
        catalog_module,
        "publish_gold_catalog",
        lambda cfg, s3: (_ for _ in ()).throw(RuntimeError("catalog boom Bearer top-secret-token-999")),
    )

    # 실행 (Act) & 검증 (Assert) 3 — publish_catalog 비엄격 실패는 마스킹 경고 + SUCCESS_WITH_WARNINGS
    warn_result = execute_etl_request(
        {
            "action": "run",
            "layers": "gold_feature_store",
            "date": "20260415",
            "publish_catalog": True,
            "catalog_layer": "gold",
            "no_lock": True,
        }
    )
    assert warn_result["status"] == "SUCCESS_WITH_WARNINGS"
    assert len(warn_result["warnings"]) == 1
    assert "적재된 데이터 산출물은 보존됨" in warn_result["warnings"][0]
    assert "***MASKED***" in warn_result["warnings"][0]
    assert "top-secret-token-999" not in warn_result["warnings"][0]
    assert warn_result["results"][0]["status"] == "SUCCESS"
    assert warn_result["results"][1]["status"] == "WARNING"
    assert "***MASKED***" in warn_result["results"][1]["error"]
    assert "top-secret-token-999" not in warn_result["results"][1]["error"]

    # 실행 (Act) & 검증 (Assert) 4 — catalog_strict=True 및 action="catalog" 실패는 예외 즉시 전파
    with pytest.raises(RuntimeError, match="catalog boom"):
        execute_etl_request(
            {
                "action": "run",
                "layers": "gold_feature_store",
                "date": "20260415",
                "publish_catalog": True,
                "catalog_layer": "gold",
                "catalog_strict": True,
                "no_lock": True,
            }
        )
    with pytest.raises(RuntimeError, match="catalog boom"):
        execute_etl_request({"action": "catalog", "catalog_layer": "gold", "no_lock": True})


def test_cli_main_isolates_stdout_to_pure_single_line_json_and_masks_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 준비 (Arrange) — 핸들러 내부 print()가 발생해도 stdout은 순수 단일 라인 JSON만 출력되는지 검증
    captured_payloads: list[dict[str, Any]] = []

    def _noisy_execute(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.append(dict(payload))
        print("handler-internal-noisy-stdout")
        return {"status": "DRY_RUN", "action": payload["action"], "steps": []}

    monkeypatch.setattr(etl_module, "execute_etl_request", _noisy_execute)

    # 실행 (Act) 1 — run --dry-run 및 backfill·workflow 인자 파싱 위임 확인
    rc_run = cli_main.main(
        [
            "etl",
            "run",
            "--layers",
            "bronze,silver",
            "--group",
            "global",
            "--date",
            "20260415",
            "--timezone",
            "Asia/Seoul",
            "--dry-run",
        ]
    )
    out_run = capsys.readouterr()

    rc_backfill = cli_main.main(
        [
            "etl",
            "backfill",
            "--layers",
            "gold_feature_store",
            "--from",
            "20260101",
            "--to",
            "20260131",
            "--chunk-by",
            "month",
            "--publish-catalog",
            "--catalog-layer",
            "gold",
            "--catalog-strict",
            "--lock-scope",
            "backfill",
            "--lock-ttl",
            "600",
            "--no-lock",
            "--dry-run",
        ]
    )
    rc_workflow = cli_main.main(
        ["etl", "workflow", "gold_daily_feature_store", "--from", "20260401", "--to", "20260410", "--dry-run"]
    )
    capsys.readouterr()

    # 검증 (Assert) 1
    assert rc_run == 0
    assert rc_backfill == 0
    assert rc_workflow == 0
    stdout_lines = out_run.out.splitlines()
    assert len(stdout_lines) == 1
    assert json.loads(stdout_lines[0]) == {"status": "DRY_RUN", "action": "run", "steps": []}
    assert "handler-internal-noisy-stdout" in out_run.err
    assert "domain" not in captured_payloads[0] and "handler" not in captured_payloads[0]
    assert captured_payloads[0]["action"] == "run"
    assert captured_payloads[0]["layers"] == "bronze,silver"
    assert captured_payloads[0]["group"] == "global"
    assert captured_payloads[0]["date"] == "20260415"
    assert captured_payloads[0]["timezone"] == "Asia/Seoul"
    assert captured_payloads[0]["dry_run"] is True
    assert captured_payloads[1]["start_date"] == "20260101"
    assert captured_payloads[1]["end_date"] == "20260131"
    assert captured_payloads[1]["lock_ttl_seconds"] == 600
    assert captured_payloads[1]["catalog_strict"] is True
    assert captured_payloads[2]["action"] == "workflow"
    assert captured_payloads[2]["workflow_id"] == "gold_daily_feature_store"
    assert captured_payloads[2]["start_date"] == "20260401"
    assert captured_payloads[2]["end_date"] == "20260410"
    assert captured_payloads[2]["dry_run"] is True
    assert "domain" not in captured_payloads[2] and "handler" not in captured_payloads[2]

    # 준비 (Arrange) 2 — 예외 메시지에 민감 토큰(api_key) 포함
    monkeypatch.setattr(
        etl_module,
        "execute_etl_request",
        lambda _p: (_ for _ in ()).throw(RuntimeError("upstream error api_key=plain-secret-abc123")),
    )

    # 실행 (Act) 2
    rc_err = cli_main.main(["etl", "catalog", "--catalog-layer", "silver"])
    out_err = capsys.readouterr()

    # 검증 (Assert) 2 — exit 1, stdout 무출력, stderr 마스킹 확인
    assert rc_err == 1
    assert out_err.out == ""
    assert "[ERROR] RuntimeError:" in out_err.err
    assert "***MASKED***" in out_err.err
    assert "plain-secret-abc123" not in out_err.err


def test_plan_etl_steps_gold_data_mart_topology_dynamic_expansion_and_timezone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 서울(2026-04-16)과 뉴욕(2026-04-15) 날짜가 갈리는 UTC 시각 및 타입 보유 워크플로우 맵
    split_utc = datetime.datetime(2026, 4, 15, 20, 0, tzinfo=datetime.UTC)
    typed_workflows_multi = {
        "bronze_daily_global": SimpleNamespace(layer="bronze"),
        "silver_daily_global": SimpleNamespace(layer="silver"),
        "gold_daily_feature_store": SimpleNamespace(layer="gold"),
        "gold_dm_z_kosdaq_5d": SimpleNamespace(layer="gold_data_mart"),
        "gold_dm_a_kospi_20d": SimpleNamespace(layer="gold_data_mart"),
    }
    typed_workflows_no_dm = {
        "bronze_daily_global": SimpleNamespace(layer="bronze"),
        "silver_daily_global": SimpleNamespace(layer="silver"),
        "gold_daily_feature_store": SimpleNamespace(layer="gold"),
    }

    # 실행 (Act) — 1) 4계층 역순 입력 위상 정렬(기본 폴백) 및 다중 Data Mart 선언 순서 동적 전개(run · backfill)
    topo_default = plan_etl_steps(
        "run",
        layers="gold_data_mart, gold_feature_store, silver, bronze",
        group="global",
        date="20260415",
    )
    multi_run = plan_etl_steps(
        "run",
        layers="gold_feature_store,gold_data_mart",
        group="all",
        available_workflows=typed_workflows_multi,
        now_utc=split_utc,
    )
    multi_backfill = plan_etl_steps(
        "backfill",
        layers="gold_data_mart,gold_feature_store",
        start_date="20260401",
        end_date="20260410",
        available_workflows=typed_workflows_multi,
    )

    # 2) gold_data_mart 단독·결합 America/New_York D-1 vs 비-Gold 혼합 그룹 타임존 해석
    dm_only_run = plan_etl_steps(
        "run",
        layers="gold_data_mart",
        group="all",
        now_utc=split_utc,
    )
    mixed_asia_run = plan_etl_steps(
        "run",
        layers="silver,gold_data_mart",
        group="asia",
        now_utc=split_utc,
    )

    # 3) 등록된 gold_data_mart 워크플로우 0건 시 run · backfill 모두 즉시 Fail-Fast
    with pytest.raises(ConfigurationError) as exc_zero_run:
        plan_etl_steps(
            "run",
            layers="gold_data_mart",
            date="20260415",
            available_workflows=typed_workflows_no_dm,
        )
    with pytest.raises(ConfigurationError) as exc_zero_backfill:
        plan_etl_steps(
            "backfill",
            layers="gold_data_mart",
            start_date="20260401",
            end_date="20260410",
            available_workflows=typed_workflows_no_dm,
        )

    # 4) execute_etl_request dry_run에서 다중 gold_data_mart 동적 전개 연동 확인
    monkeypatch.setattr(
        etl_module,
        "load_config",
        lambda domains=None: _make_stub_config(workflows=typed_workflows_multi),
    )
    dry_dm = execute_etl_request(
        {"action": "run", "layers": "gold_data_mart", "dry_run": True},
        now_utc=split_utc,
    )

    # 검증 (Assert)
    assert ETL_LAYERS == ("bronze", "silver", "gold_feature_store", "gold_data_mart")
    assert [s.target for s in topo_default] == [
        "bronze_daily_global",
        "silver_daily_global",
        "gold_daily_feature_store",
        "gold_data_mart_kospi_swing_20d",
    ]
    assert [(s.target, s.execution_date) for s in multi_run] == [
        ("gold_daily_feature_store", "20260414"),
        ("gold_dm_z_kosdaq_5d", "20260414"),
        ("gold_dm_a_kospi_20d", "20260414"),
    ]
    assert [(s.target, s.extract_mode, s.start_date, s.end_date) for s in multi_backfill] == [
        ("gold_daily_feature_store", EXTRACT_MODE_RANGE, "20260401", "20260410"),
        ("gold_dm_z_kosdaq_5d", EXTRACT_MODE_RANGE, "20260401", "20260410"),
        ("gold_dm_a_kospi_20d", EXTRACT_MODE_RANGE, "20260401", "20260410"),
    ]
    assert dm_only_run == [
        EtlStep(
            kind="workflow",
            target="gold_data_mart_kospi_swing_20d",
            extract_mode=EXTRACT_MODE_TODAY,
            execution_date="20260414",
        )
    ]
    assert [(s.target, s.execution_date) for s in mixed_asia_run] == [
        ("silver_daily_asia", "20260415"),
        ("gold_data_mart_kospi_swing_20d", "20260415"),
    ]
    assert exc_zero_run.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_zero_run.value.details.get("key_name") == "layers"
    assert exc_zero_backfill.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert [s["target"] for s in dry_dm["steps"]] == ["gold_dm_z_kosdaq_5d", "gold_dm_a_kospi_20d"]
    assert all(s["execution_date"] == "20260414" for s in dry_dm["steps"])
