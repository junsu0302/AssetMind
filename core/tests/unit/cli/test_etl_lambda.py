"""AWS Lambda 진입점 어댑터(infra.prod.entrypoints.etl_lambda) 단위 테스트."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from infra.prod.entrypoints import etl_lambda
from src.cli import etl as etl_module


@pytest.fixture(autouse=True)
def _isolate_lambda_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """각 테스트 전후로 SSM warm 캐시, SSM_PARAMETER_PREFIX, 테스트 중 추가된 환경변수를 완전 격리한다."""
    # 준비 (Arrange) — 모듈 전역 캐시 초기화 및 기존 환경변수 키 스냅샷
    before_keys = set(os.environ)
    monkeypatch.setattr(etl_lambda, "_LOADED_SSM_PREFIXES", set())
    monkeypatch.delenv("SSM_PARAMETER_PREFIX", raising=False)
    try:
        yield
    finally:
        for added_key in set(os.environ) - before_keys:
            os.environ.pop(added_key, None)


def test_handler_normalizes_none_shallow_copies_mapping_and_rejects_non_mapping_before_ssm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 호출자 매핑 변이 감시용 실행기 및 SSM 호출 금지 boto3 스텁
    received_payloads: list[dict[str, Any]] = []

    def _fake_execute(payload: dict[str, Any]) -> dict[str, Any]:
        received_payloads.append(dict(payload))
        payload["mutated_by_callee"] = True
        return {"status": "DRY_RUN", "received": dict(payload)}

    ssm_called = False

    def _fail_boto3_client(service: str) -> Any:
        nonlocal ssm_called
        ssm_called = True
        raise AssertionError(f"예상치 못한 boto3.client({service!r}) 호출")

    monkeypatch.setattr(etl_module, "execute_etl_request", _fake_execute)
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=_fail_boto3_client))
    caller_event = {"action": "run", "layers": "bronze", "group": "global", "dry_run": True}

    # 실행 (Act)
    none_result = etl_lambda.handler(None)
    dict_result = etl_lambda.handler(caller_event)
    proxy_result = etl_lambda.handler(MappingProxyType({"action": "catalog", "dry_run": True}))

    # 검증 (Assert) — None → {}, 원본 caller_event 비변이, MappingProxyType 허용
    assert received_payloads == [
        {},
        {"action": "run", "layers": "bronze", "group": "global", "dry_run": True},
        {"action": "catalog", "dry_run": True},
    ]
    assert "mutated_by_callee" not in caller_event
    assert none_result["status"] == "DRY_RUN"
    assert dict_result["status"] == "DRY_RUN"
    assert proxy_result["status"] == "DRY_RUN"

    # 비-매핑 이벤트는 SSM_PARAMETER_PREFIX가 설정되어도 boto3 호출 전에 즉시 TypeError 발생
    monkeypatch.setenv("SSM_PARAMETER_PREFIX", "/assetmind/prod/providers")
    with pytest.raises(TypeError, match="Mapping"):
        etl_lambda.handler(["not-a-mapping"])  # type: ignore[arg-type]
    assert ssm_called is False


def test_handler_skips_ssm_when_prefix_unset_or_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    # 준비 (Arrange) — boto3 호출 시 즉시 실패하는 스텁과 위임 대상 execute_etl_request 스텁
    expected = {"status": "DRY_RUN", "action": "catalog", "steps": []}
    monkeypatch.setattr(etl_module, "execute_etl_request", lambda payload: expected)
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        SimpleNamespace(client=lambda _svc: pytest.fail("SSM_PARAMETER_PREFIX 미설정/공백 시 boto3를 호출하면 안 됩니다.")),
    )

    # 실행 (Act)
    result_unset = etl_lambda.handler({"action": "catalog", "dry_run": True})
    monkeypatch.setenv("SSM_PARAMETER_PREFIX", "   \t  ")
    result_blank = etl_lambda.handler({"action": "catalog", "dry_run": True})

    # 검증 (Assert)
    assert result_unset is expected
    assert result_blank is expected


def test_handler_loads_multipage_ssm_preserves_existing_env_and_caches_normalized_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 2페이지(NextToken) 응답, 말미 슬래시, 기존 환경변수 보존, warm 캐시 재호출 시나리오
    ssm_requests: list[dict[str, Any]] = []
    client_creations = 0

    class _FakeSSMClient:
        def get_parameters_by_path(self, **kwargs: Any) -> dict[str, Any]:
            ssm_requests.append(dict(kwargs))
            if "NextToken" not in kwargs:
                return {
                    "Parameters": [
                        {"Name": "/assetmind/prod/providers/SSM_TEST_ALPHA", "Value": "alpha-from-ssm"},
                        {"Name": "/assetmind/prod/providers/SSM_TEST_EXISTING", "Value": "should-not-overwrite"},
                        {"Name": "/assetmind/prod/providers/SSM_TEST_NON_STR", "Value": 123},
                        {"Name": None, "Value": "ignored"},
                    ],
                    "NextToken": "page-2-token",
                }
            return {
                "Parameters": [
                    {"Name": "/assetmind/prod/providers/nested/SSM_TEST_BETA/", "Value": "beta-from-ssm"},
                    {"Name": "/assetmind/prod/providers/SSM_TEST_ALPHA", "Value": "duplicate-later-ignored"},
                ]
            }

    def _create_client(service: str) -> _FakeSSMClient:
        nonlocal client_creations
        assert service == "ssm"
        client_creations += 1
        return _FakeSSMClient()

    monkeypatch.setenv("SSM_TEST_EXISTING", "pre-existing-value")
    monkeypatch.setenv("SSM_PARAMETER_PREFIX", "/assetmind/prod/providers")
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=_create_client))
    monkeypatch.setattr(etl_module, "execute_etl_request", lambda payload: {"status": "SUCCESS", "payload": payload})

    # 실행 (Act) — 1회차 적재 후, 말미 슬래시가 붙은 동일 prefix로 2회차 warm 재호출
    first_result = etl_lambda.handler({"action": "run", "layers": "bronze", "group": "global"})
    monkeypatch.setenv("SSM_PARAMETER_PREFIX", " /assetmind/prod/providers/ ")
    second_result = etl_lambda.handler({"action": "run", "layers": "silver", "group": "global"})

    # 검증 (Assert) — 다중 페이지 조회, 마지막 세그먼트 추출, 기존 env 보존, 2회차 SSM 미호출
    assert first_result["status"] == "SUCCESS"
    assert second_result["status"] == "SUCCESS"
    assert client_creations == 1
    assert ssm_requests == [
        {"Path": "/assetmind/prod/providers", "Recursive": True, "WithDecryption": True},
        {
            "Path": "/assetmind/prod/providers",
            "Recursive": True,
            "WithDecryption": True,
            "NextToken": "page-2-token",
        },
    ]
    assert os.environ["SSM_TEST_ALPHA"] == "alpha-from-ssm"
    assert os.environ["SSM_TEST_BETA"] == "beta-from-ssm"
    assert os.environ["SSM_TEST_EXISTING"] == "pre-existing-value"
    assert "SSM_TEST_NON_STR" not in os.environ


def test_handler_ssm_mid_pagination_failure_avoids_partial_env_pollution_and_allows_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 1회차 호출은 2페이지에서 예외 발생, 2회차 재시도는 정상 완료되는 페이크 SSM 클라이언트
    should_fail_page_two = True
    client_creations = 0

    class _FlakySSMClient:
        def get_parameters_by_path(self, **kwargs: Any) -> dict[str, Any]:
            if "NextToken" not in kwargs:
                return {
                    "Parameters": [{"Name": "/assetmind/prod/providers/SSM_ATOMIC_A", "Value": "val-a"}],
                    "NextToken": "page-2",
                }
            if should_fail_page_two:
                raise RuntimeError("SSM throttling on page 2")
            return {
                "Parameters": [{"Name": "/assetmind/prod/providers/SSM_ATOMIC_B", "Value": "val-b"}],
            }

    def _create_client(_svc: str) -> _FlakySSMClient:
        nonlocal client_creations
        client_creations += 1
        return _FlakySSMClient()

    monkeypatch.setenv("SSM_PARAMETER_PREFIX", "/assetmind/prod/providers")
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=_create_client))
    monkeypatch.setattr(etl_module, "execute_etl_request", lambda payload: {"status": "SUCCESS"})

    # 실행 (Act) 1 — 중간 페이지 실패 시 예외 전파 및 부분 환경변수 미오염 확인
    with pytest.raises(RuntimeError, match="SSM throttling"):
        etl_lambda.handler({"action": "catalog"})

    # 검증 (Assert) 1
    assert client_creations == 1
    assert "SSM_ATOMIC_A" not in os.environ
    assert "SSM_ATOMIC_B" not in os.environ

    # 실행 (Act) 2 — 장애 복구 후 재시도 적재 및 이후 warm 재호출 SSM 스킵 확인
    should_fail_page_two = False
    retry_result = etl_lambda.handler({"action": "catalog"})
    warm_result = etl_lambda.handler({"action": "catalog"})

    # 검증 (Assert) 2 — 실패 시 캐시 미등록(재시도 2회차 호출) 및 성공 후 캐시 적중(3회차 미호출)
    assert retry_result == {"status": "SUCCESS"}
    assert warm_result == {"status": "SUCCESS"}
    assert client_creations == 2
    assert os.environ["SSM_ATOMIC_A"] == "val-a"
    assert os.environ["SSM_ATOMIC_B"] == "val-b"
