"""src.exceptions.config 모듈(ConfigErrorCode · ConfigurationError)의 단위 테스트."""

import json
from pathlib import Path

from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError


def test_configuration_error_defaults_to_non_retryable() -> None:
    # 준비 (Arrange)
    message = "필수 설정 누락"

    # 실행 (Act)
    err = ConfigurationError(message)

    # 검증 (Assert)
    assert isinstance(err, AriaError)
    assert err.should_retry is False
    assert err.details == {}
    assert err.error_code is None
    assert "error_code" not in err.to_dict()


def test_configuration_error_merges_metadata_without_mutating_caller_details() -> None:
    # 준비 (Arrange)
    caller_details = {"source": "loader", "extra_path": Path("configs/env/dev.yaml")}
    cause = FileNotFoundError("dev.yaml not found")

    # 실행 (Act)
    err = ConfigurationError(
        "환경 파일 누락",
        key_name="global.logging.level",
        file_path=Path("configs/env/dev.yaml"),
        error_code=ConfigErrorCode.FILE_NOT_FOUND,
        details=caller_details,
        original_exception=cause,
    )
    payload = err.to_dict()

    # 검증 (Assert)
    assert caller_details == {"source": "loader", "extra_path": Path("configs/env/dev.yaml")}
    assert err.should_retry is False
    assert err.error_code == "FILE_NOT_FOUND"
    assert isinstance(ConfigErrorCode.FILE_NOT_FOUND, str)
    assert err.details == {
        "source": "loader",
        "extra_path": "configs/env/dev.yaml",
        "key_name": "global.logging.level",
        "file_path": "configs/env/dev.yaml",
    }
    assert payload["error_code"] == "FILE_NOT_FOUND"
    assert payload["cause"] == "dev.yaml not found"
    assert json.loads(json.dumps(payload))["error_code"] == "FILE_NOT_FOUND"


def test_configuration_error_omits_empty_key_name_and_accepts_str_error_code() -> None:
    # 준비 (Arrange)
    file_path = "configs/global.yaml"
    custom_code = "CUSTOM_CONFIG_ERR"

    # 실행 (Act)
    err = ConfigurationError(
        "빈 키 테스트",
        key_name="",
        file_path=file_path,
        error_code=custom_code,
    )

    # 검증 (Assert)
    assert "key_name" not in err.details
    assert err.details == {"file_path": file_path}
    assert err.error_code == custom_code
