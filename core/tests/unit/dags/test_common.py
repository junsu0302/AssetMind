"""dags._common 순수 헬퍼(환경 가드·셸 이스케이프·구간 날짜 검증·재시도 정책·태스크 env) 단위 테스트."""

import subprocess

import pytest

import dags._common as dags_common


def test_dags_common_app_env_guard_blocks_missing_or_empty_and_prioritizes_airflow_override() -> None:
    # 준비 (Arrange) — APP_ENV 미설정/공백 차단 및 AIRFLOW_APP_ENV 최우선 덮어쓰기 확인 명령
    guard_with_echo = f'{dags_common.APP_ENV_GUARD_CMD} && printf "%s" "$APP_ENV"'

    # 실행 (Act) — 경량 /bin/sh로 셸 가드 동작 계약 직접 검증
    missing_res = subprocess.run(["/bin/sh", "-c", guard_with_echo], env={}, capture_output=True, text=True, check=False)
    empty_res = subprocess.run(
        ["/bin/sh", "-c", guard_with_echo], env={"APP_ENV": ""}, capture_output=True, text=True, check=False
    )
    dev_res = subprocess.run(
        ["/bin/sh", "-c", guard_with_echo], env={"APP_ENV": "dev"}, capture_output=True, text=True, check=False
    )
    override_res = subprocess.run(
        ["/bin/sh", "-c", guard_with_echo],
        env={"APP_ENV": "dev", "AIRFLOW_APP_ENV": "prod"},
        capture_output=True,
        text=True,
        check=False,
    )

    # 검증 (Assert)
    assert missing_res.returncode != 0
    assert empty_res.returncode != 0
    assert dev_res.returncode == 0 and dev_res.stdout == "dev"
    assert override_res.returncode == 0 and override_res.stdout == "prod"


def test_dags_common_bash_command_quotes_special_paths_and_blocks_blank_root() -> None:
    # 준비 (Arrange) — 공백·셸 메타문자가 포함된 프로젝트 경로
    tricky_root = "/opt/my airflow;rm -rf /tmp/aria"

    # 실행 (Act)
    quoted_cmd = dags_common.build_pipeline_bash_command(tricky_root)

    # 검증 (Assert) — shlex.quote 단일 따옴표 이스케이프 및 공백 경로 Fail-Fast 차단
    assert dags_common.APP_ENV_GUARD_CMD in quoted_cmd
    assert "cd '/opt/my airflow;rm -rf /tmp/aria'" in quoted_cmd
    assert "export PYTHONPATH='/opt/my airflow;rm -rf /tmp/aria'" in quoted_cmd
    assert quoted_cmd.endswith("&& python -m src.main")
    with pytest.raises(ValueError):
        dags_common.build_pipeline_bash_command("   ")


def test_dags_common_task_env_and_default_args_enforce_serialization_and_range_contract() -> None:
    # 준비 (Arrange) — 기본 일배치 / 구간 백필(RANGE) / 고정 환경 태스크 파라미터
    # 실행 (Act)
    valid_layers = dags_common._validate_layers(["bronze", "silver", "gold"])
    default_args = dags_common._build_default_args(
        retries=3,
        retry_delay_minutes=5,
        max_retry_delay_minutes=30,
    )
    daily_env = dags_common.build_pipeline_task_env("bronze_daily_crypto")
    range_env = dags_common.build_pipeline_task_env(
        "gold_daily_market",
        execution_date_template="20261204",
        extract_mode=" range ",
        start_date=" 20261101 ",
        end_date=" 20261204 ",
        app_env="prod",
    )

    # 검증 (Assert) — Bronze/Silver 기본 depends_on_past=False, RANGE 대문자·트리밍, 공백 차단
    assert valid_layers == ("bronze", "silver", "gold")
    assert default_args["depends_on_past"] is False
    assert default_args["retry_exponential_backoff"] is True
    assert "APP_ENV" not in daily_env
    assert daily_env["TARGET_TASK"] == "bronze_daily_crypto"
    assert "(dag_run.conf or {}).get('app_env')" in daily_env["AIRFLOW_APP_ENV"]
    assert "var.value.get('APP_ENV', '')" in daily_env["AIRFLOW_APP_ENV"]
    assert "{{" in daily_env["EXECUTION_DATE"] and "}}" in daily_env["EXECUTION_DATE"]
    assert range_env == {
        "AIRFLOW_APP_ENV": "prod",
        "EXECUTION_DATE": "20261204",
        "EXTRACT_MODE": "RANGE",
        "START_DATE": "20261101",
        "END_DATE": "20261204",
        "TARGET_TASK": "gold_daily_market",
    }

    with pytest.raises(ValueError):
        dags_common._validate_layers([])
    with pytest.raises(ValueError):
        dags_common._validate_layers(["bronze", "bronze"])
    with pytest.raises(ValueError):
        dags_common._validate_layers(["platinum"])
    with pytest.raises(ValueError):
        dags_common.build_pipeline_task_env("   ")
    with pytest.raises(ValueError):
        dags_common.build_pipeline_task_env("bronze_daily_asia", execution_date_template="   ")


def test_dags_common_validate_compact_date_range_checks_calendar_type_and_order() -> None:
    # 준비 (Arrange) — 윤년 구간 및 동일일 경계
    # 실행 (Act)
    leap_pair = dags_common._validate_compact_date_range(" 20240228 ", " 20240229 ")
    same_day = dags_common._validate_compact_date_range("20261204", "20261204")

    # 검증 (Assert) — 정상 통과 및 비문자열·비-ASCII·무효 달력일·역전 구간 차단
    assert leap_pair == ("20240228", "20240229")
    assert same_day == ("20261204", "20261204")
    with pytest.raises(TypeError):
        dags_common._validate_compact_date_range(20261101, "20261204")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dags_common._validate_compact_date_range("20250229", "20250301")
    with pytest.raises(ValueError):
        dags_common._validate_compact_date_range("２０２６１１０１", "20261204")
    with pytest.raises(ValueError, match="늦습니다"):
        dags_common._validate_compact_date_range("20261205", "20261204")
