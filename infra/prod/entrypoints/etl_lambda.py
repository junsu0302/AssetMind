"""AWS Lambda에서 ``src.cli.etl`` 요청을 실행하는 얇은 진입점 어댑터 모듈."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

# ==============================================================================
# Constants & Configuration
# ==============================================================================
LOGGER: logging.Logger = logging.getLogger(__name__)  # Lambda 어댑터 모듈 로거
_LOADED_SSM_PREFIXES: set[str] = set()  # warm 컨테이너에서 적재 완료한 SSM 접두사 캐시


# ==============================================================================
# Public API Functions
# ==============================================================================
def handler(event: Mapping[str, Any] | None, context: Any = None) -> dict[str, Any]:
    """AWS Lambda 이벤트를 검증하고 필요 시 SSM 환경변수를 적재한 뒤 ETL을 실행한다.

    Args:
        event (Mapping[str, Any] | None): ETL 요청 페이로드 매핑. ``None``이면 빈 딕셔너리.
        context (Any, optional): AWS Lambda 런타임 컨텍스트 객체.

    Returns:
        dict[str, Any]: ``src.cli.etl.execute_etl_request`` 실행 결과 딕셔너리.

    Raises:
        TypeError: ``event``가 ``None`` 또는 ``Mapping`` 인스턴스가 아닌 경우.
    """
    # 1. 이벤트 타입 검증 및 딕셔너리 정규화 (잘못된 입력 시 SSM 호출 전 즉시 실패)
    payload = _normalize_event(event)

    # 2. SSM_PARAMETER_PREFIX가 지정된 경우 하위 파라미터를 OS 환경변수로 1회 적재
    ssm_prefix = os.environ.get("SSM_PARAMETER_PREFIX", "").strip()
    if ssm_prefix:
        _load_ssm_environment(ssm_prefix)

    # 3. ETL 실행 계층을 지연 임포트하고 요청 실행 결과를 그대로 반환
    LOGGER.info("ETL Lambda 요청 실행: action=%s", payload.get("action"))
    from src.cli.etl import execute_etl_request

    return execute_etl_request(payload)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _normalize_event(event: Mapping[str, Any] | None) -> dict[str, Any]:
    """Lambda 입력 이벤트를 검증하고 얕은 복사된 딕셔너리로 정규화한다."""
    # 1. None은 빈 페이로드로 허용하고 그 외 비-매핑 입력은 즉시 차단
    if event is None:
        return {}
    if not isinstance(event, Mapping):
        raise TypeError(f"Lambda event는 Mapping 타입이어야 합니다: {type(event).__name__}")

    # 2. 호출자 매핑 변이를 방지하기 위해 얕은 복사본 반환
    return dict(event)


def _load_ssm_environment(prefix: str) -> None:
    """지정 SSM 경로 하위 파라미터를 전량 조회한 뒤 미설정 환경변수에 일괄 적재한다."""
    # 1. 공백·말미 슬래시 정규화(/a/b와 /a/b/ 동일 캐시) 및 warm 재호출 스킵
    stripped = prefix.strip()
    if not stripped:
        return
    normalized_prefix = stripped.rstrip("/") or "/"
    if normalized_prefix in _LOADED_SSM_PREFIXES:
        return

    # 2. boto3를 지연 임포트해 전 페이지를 임시 딕셔너리에 수집 (중간 실패 시 부분 오염 방지)
    import boto3

    client = boto3.client("ssm")
    next_token: str | None = None
    pending: dict[str, str] = {}
    while True:
        params: dict[str, Any] = {"Path": normalized_prefix, "Recursive": True, "WithDecryption": True}
        if next_token:
            params["NextToken"] = next_token
        response = client.get_parameters_by_path(**params)
        for item in response.get("Parameters", ()):
            raw_name, raw_value = item.get("Name"), item.get("Value")
            env_key = raw_name.rstrip("/").rsplit("/", 1)[-1].strip() if isinstance(raw_name, str) else ""
            if env_key and isinstance(raw_value, str):
                pending.setdefault(env_key, raw_value)
        next_token = response.get("NextToken")
        if not next_token:
            break

    # 3. 전체 조회 성공 후에만 기존 환경변수를 보존하며 일괄 커밋 및 캐시 등록
    loaded_count = sum(1 for k in pending if k not in os.environ)
    for env_key, raw_value in pending.items():
        os.environ.setdefault(env_key, raw_value)
    _LOADED_SSM_PREFIXES.add(normalized_prefix)
    LOGGER.info("SSM 파라미터 적재 완료: prefix=%s, loaded_count=%d", normalized_prefix, loaded_count)
