"""src.exceptions.base 모듈(AriaError · ETLError)의 단위 테스트."""

import json
from pathlib import Path

from src.exceptions import AriaError, ETLError, cause_type_details


class _CustomContextObj:
    """JSON 비직렬화 사용자 객체의 문자열 폴백 검증용 더미 객체."""

    def __str__(self) -> str:
        return "custom-context-repr"


def test_etl_error_is_exact_alias_of_aria_error() -> None:
    # 준비 (Arrange)
    message = "legacy alias error"

    # 실행 (Act)
    err = ETLError(message)

    # 검증 (Assert)
    assert ETLError is AriaError
    assert isinstance(err, AriaError)


def test_aria_error_str_and_to_dict_without_cause_or_code() -> None:
    # 준비 (Arrange)
    err = AriaError("설정 파일 파싱 실패")

    # 실행 (Act)
    rendered = str(err)
    payload = err.to_dict()

    # 검증 (Assert)
    assert rendered == "[AriaError] 설정 파일 파싱 실패"
    assert list(payload.keys())[:2] == ["error_type", "message"]
    assert payload == {
        "error_type": "AriaError",
        "message": "설정 파일 파싱 실패",
        "details": {},
        "should_retry": False,
        "cause": None,
    }
    assert "error_code" not in payload


def test_aria_error_str_and_to_dict_with_cause_retry_and_error_code() -> None:
    # 준비 (Arrange) — 원인 예외 문자열에 시크릿이 포함되어도 to_dict()["cause"]에서 마스킹 검증
    cause = ValueError("invalid key AWS_SECRET_ACCESS_KEY=TOP_SECRET_999")
    err = AriaError(
        "수치 변환 실패",
        details={"column": "close"},
        original_exception=cause,
        should_retry=True,
        error_code="PARSE_FAIL",
    )

    # 실행 (Act)
    rendered = str(err)
    payload = err.to_dict()

    # 검증 (Assert)
    assert rendered == "[AriaError] 수치 변환 실패 (Caused by: ValueError)"
    assert list(payload.keys())[:2] == ["error_type", "message"]
    assert payload["should_retry"] is True
    assert "TOP_SECRET_999" not in str(payload["cause"])
    assert "***" in str(payload["cause"])
    assert payload["error_code"] == "PARSE_FAIL"
    assert err.original_exception is cause


def test_aria_error_sanitizes_non_json_details_and_isolates_caller_dict() -> None:
    # 준비 (Arrange)
    nested_list = [Path("configs/global.yaml"), (1, 2)]
    raw_details = {
        "path": Path("/tmp/example.yaml"),
        "nested": nested_list,
        "tags": {"alpha"},
        "custom": _CustomContextObj(),
        "flags": {1: True, "empty": None, "ratio": 0.25},
    }

    # 실행 (Act)
    err = AriaError("직렬화 검증", details=raw_details)
    raw_details["path"] = "mutated"
    nested_list.append("mutated_item")
    payload = err.to_dict()
    serialized = json.dumps(payload, ensure_ascii=False)

    # 검증 (Assert)
    assert err.details["path"] == "/tmp/example.yaml"
    assert err.details["nested"] == ["configs/global.yaml", [1, 2]]
    assert err.details["tags"] == ["alpha"]
    assert err.details["custom"] == "custom-context-repr"
    assert err.details["flags"] == {"1": True, "empty": None, "ratio": 0.25}
    assert json.loads(serialized)["details"] == err.details


def test_cause_type_details_returns_empty_or_exception_class_name() -> None:
    # 준비 (Arrange)
    cause = ValueError("bad input")

    # 실행 (Act)
    without_cause = cause_type_details(None)
    with_cause = cause_type_details(cause)

    # 검증 (Assert)
    assert without_cause == {}
    assert with_cause == {"original_exception_type": "ValueError"}
