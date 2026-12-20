"""S3 조건부 쓰기(IfNoneMatch/IfMatch) 기반 직렬화 분산 락 유틸리티."""

from __future__ import annotations

import contextlib
import datetime
import json
import re
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from src.common.log import LogManager
from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError, cause_type_details

# ==============================================================================
# Constants & Configuration
# ==============================================================================
DEFAULT_LOCK_TTL_SECONDS: int = 1200  # 기본 락 TTL(초): 20분 (Lambda 최대 15분 타임아웃 초과)
LOCK_PREFIX: str = "_locks"  # S3 버킷 루트 하위 락 오브젝트 공용 프리픽스

_LOCK_SEGMENT_PATTERN: re.Pattern[str] = re.compile(r"[A-Za-z0-9_-]+", re.ASCII)  # domain·scope 순수 ASCII 허용 문자셋
_CONFLICT_ERROR_CODES: frozenset[str] = frozenset(  # 조건부 PUT 충돌 판정용 S3 오류 코드 집합
    {"PreconditionFailed", "412", "ConditionalRequestConflict", "409"}
)
_MISSING_KEY_CODES: frozenset[str] = frozenset(  # 오브젝트 미존재 판정용 S3 오류 코드 집합
    {"NoSuchKey", "404", "NotFound"}
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class S3LockAcquisitionError(AriaError):
    """S3 조건부 직렬화 락 획득이 기존 락 점유 또는 탈취 경합으로 실패했을 때 발생하는 예외.

    동시 실행 간 일시적 경합이므로 ``should_retry=True``와 ``error_code="S3_LOCK_CONFLICT"``를 고정한다.
    """

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
        original_exception: Exception | None = None,
    ) -> None:
        """S3LockAcquisitionError 인스턴스를 초기화한다.

        Args:
            message (str): 락 획득 실패 사유 메시지.
            details (dict[str, Any] | None, optional): ``bucket``, ``key``, ``owner_id``,
                ``expires_at`` 등 구조화 문맥 딕셔너리.
            original_exception (Exception | None, optional): 원인이 된 원본 SDK 예외.
        """
        # 1. 재시도 가능 충돌 오류 코드로 상위 AriaError 초기화
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=True,
            error_code="S3_LOCK_CONFLICT",
        )


# ==============================================================================
# Public API Functions
# ==============================================================================
def build_lock_key(domain: str, scope: str) -> str:
    """도메인명과 스코프명을 정규화·검증해 S3 락 오브젝트 키를 생성한다.

    Args:
        domain (str): 락 도메인 식별자(예: ``"etl"``). ASCII 영문·숫자·``_``·``-``만 허용.
        scope (str): 락 스코프 식별자(예: ``"pipeline"``, ``"catalog"``). ASCII 영문·숫자·``_``·``-``만 허용.

    Returns:
        str: ``_locks/{domain}/{scope}.lock`` 형식의 소문자 정규화 S3 오브젝트 키.

    Raises:
        ConfigurationError: ``domain`` 또는 ``scope``가 문자열이 아니거나 비어 있거나,
            공백·슬래시·``..``·비ASCII 문자를 포함한 경우.
    """
    # 1. domain·scope 개별 검증 및 소문자 정규화 후 고정 프리픽스 키 조립
    normalized_domain = _normalize_lock_segment(domain, key_name="domain")
    normalized_scope = _normalize_lock_segment(scope, key_name="scope")
    return f"{LOCK_PREFIX}/{normalized_domain}/{normalized_scope}.lock"


@contextmanager
def acquire_s3_lock(
    s3_client: Any,
    bucket_name: str,
    domain: str,
    scope: str,
    *,
    ttl_seconds: int = DEFAULT_LOCK_TTL_SECONDS,
    max_stale_retries: int = 2,
) -> Iterator[dict[str, Any]]:
    """S3 조건부 PUT으로 직렬화 락을 획득하고 컨텍스트 종료 시 소유자 일치 시에만 해제한다.

    신규 획득에는 ``IfNoneMatch="*"``를 사용하며, 충돌 시 기존 락을 조회해 만료(``now_utc >= expires_at``)
    또는 ``expires_at`` 파싱 불가 상태이고 ``ETag``가 존재할 때만 ``IfMatch=etag``로 원자적
    탈취를 시도한다. 해제 단계에서는 현재 ``owner_id``가 본 실행의 ``owner_id``와 일치할 때만
    ``delete_object``를 호출해 TTL 초과 후 타 실행이 탈취한 락을 삭제하지 않도록 보호한다.

    Args:
        s3_client (Any): Boto3 호환 S3 클라이언트(``put_object``, ``get_object``, ``delete_object``).
        bucket_name (str): 락 오브젝트를 저장할 대상 S3 버킷명.
        domain (str): 락 도메인 식별자(ASCII 영문·숫자·``_``·``-``).
        scope (str): 락 스코프 식별자(ASCII 영문·숫자·``_``·``-``).
        ttl_seconds (int, optional): 락 만료 TTL(초, 1 이상 정수). 기본값은 ``DEFAULT_LOCK_TTL_SECONDS``.
        max_stale_retries (int, optional): 경쟁 해제(``NoSuchKey``) 또는 만료 락 탈취 시 최대 재시도 횟수
            (0 이상 정수). 기본값은 ``2``.

    Yields:
        dict[str, Any]: 획득한 락 페이로드 사본(``owner_id``, ``acquired_at``, ``expires_at``,
            ``domain``, ``scope``, ``ttl_seconds``).

    Raises:
        ConfigurationError: ``bucket_name``, ``domain``, ``scope``, ``ttl_seconds``,
            ``max_stale_retries`` 중 유효하지 않은 값이 전달된 경우.
        S3LockAcquisitionError: 유효한 기존 락이 점유 중이거나, 만료 락에 ``ETag``가 없거나,
            재시도 횟수를 모두 소진한 경우.
        AriaError: 충돌 외의 ``ClientError`` 또는 ``BotoCoreError``가 발생한 경우(``should_retry=True``).
    """
    # 1. 입력 인자 및 락 키 사전 검증
    clean_bucket, lock_key, normalized_domain, normalized_scope = _validate_lock_inputs(
        bucket_name, domain, scope, ttl_seconds, max_stale_retries
    )

    # 2. UTC 기반 락 페이로드 생성 및 조건부 쓰기 획득(만료 락 원자적 탈취 포함)
    payload = _build_lock_payload(normalized_domain, normalized_scope, ttl_seconds)
    owner_id = str(payload["owner_id"])
    _acquire_lock_with_retries(s3_client, clean_bucket, lock_key, payload, max_stale_retries)

    # 3. 호출자 블록 실행 후 소유자 일치 검증 기반 안전 해제(본문 예외 마스킹 차단)
    try:
        yield dict(payload)
    finally:
        _release_s3_lock(s3_client, clean_bucket, lock_key, owner_id)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _normalize_lock_segment(value: Any, *, key_name: str) -> str:
    """락 키의 단일 세그먼트를 원본 기준 순수 ASCII로 검증한 뒤 소문자로 정규화한다."""
    # 1. 문자열 여부 및 원본 기준 ASCII 허용 문자셋(영문·숫자·_·-) 전체 일치 검증 후 소문자 변환
    if not isinstance(value, str):
        raise ConfigurationError(
            f"S3 락 {key_name}는 문자열이어야 합니다: {value!r}",
            key_name=key_name,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    if not _LOCK_SEGMENT_PATTERN.fullmatch(value):
        raise ConfigurationError(
            f"S3 락 {key_name}는 ASCII 영문·숫자·'_'·'-'만 허용되며 공백·슬래시·'..'는 사용할 수 없습니다: {value!r}",
            key_name=key_name,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    return value.lower()


def _validate_int_bound(value: Any, *, key_name: str, min_value: int) -> None:
    """정수 인자가 bool이 아니며 하한(min_value) 이상인지 검증한다."""
    # 1. bool·비정수·하한 미만 입력 차단
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ConfigurationError(
            f"S3 락 {key_name}는 {min_value} 이상의 정수여야 합니다: {value!r}",
            key_name=key_name,
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )


def _validate_lock_inputs(
    bucket_name: Any, domain: Any, scope: Any, ttl_seconds: Any, max_stale_retries: Any
) -> tuple[str, str, str, str]:
    """acquire_s3_lock의 모든 입력 인자를 1회 검증하고 정규화된 버킷·키·세그먼트를 반환한다."""
    # 1. 버킷명 비공백 검증 및 정수 옵션 하한 검증
    if not isinstance(bucket_name, str) or not bucket_name.strip():
        raise ConfigurationError(
            f"S3 락 bucket_name은 비어 있지 않은 문자열이어야 합니다: {bucket_name!r}",
            key_name="bucket_name",
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
    _validate_int_bound(ttl_seconds, key_name="ttl_seconds", min_value=1)
    _validate_int_bound(max_stale_retries, key_name="max_stale_retries", min_value=0)

    # 2. domain·scope 단일 정규화 후 S3 락 키 직접 조립(이중 검증 방지)
    normalized_domain = _normalize_lock_segment(domain, key_name="domain")
    normalized_scope = _normalize_lock_segment(scope, key_name="scope")
    return (
        bucket_name.strip(),
        f"{LOCK_PREFIX}/{normalized_domain}/{normalized_scope}.lock",
        normalized_domain,
        normalized_scope,
    )


def _build_lock_payload(domain: str, scope: str, ttl_seconds: int) -> dict[str, Any]:
    """UUID4 소유자 식별자와 UTC ISO 만료 시각이 담긴 락 페이로드를 생성한다."""
    # 1. 현재 UTC 시각과 TTL 기준 만료 시각 산출 후 표준 페이로드 조립
    now_utc = datetime.datetime.now(datetime.UTC)
    return {
        "owner_id": uuid.uuid4().hex,
        "acquired_at": now_utc.isoformat(),
        "expires_at": (now_utc + datetime.timedelta(seconds=ttl_seconds)).isoformat(),
        "domain": domain,
        "scope": scope,
        "ttl_seconds": ttl_seconds,
    }


def _extract_client_error_code(exc: ClientError) -> str:
    """botocore ClientError 응답 매핑에서 문자열 오류 코드를 추출한다."""
    # 1. Error.Code 존재 시 문자열 반환, 부재 시 빈 문자열 반환
    response = exc.response if isinstance(exc.response, Mapping) else {}
    error_info = response.get("Error")
    if isinstance(error_info, Mapping) and error_info.get("Code") is not None:
        return str(error_info["Code"])
    return ""


def _build_conflict_error(
    message: str,
    bucket_name: str,
    lock_key: str,
    owner_id: str | None,
    expires_at: Any,
    attempts: int,
    original_exception: Exception | None,
) -> S3LockAcquisitionError:
    """표준 details 메타데이터를 포함한 S3LockAcquisitionError를 생성한다."""
    # 1. 충돌 추적 필수 필드(bucket, key, owner_id, expires_at, attempts) 조립
    return S3LockAcquisitionError(
        message=message,
        details={
            "bucket": bucket_name,
            "key": lock_key,
            "owner_id": owner_id,
            "expires_at": expires_at,
            "attempts": attempts,
        },
        original_exception=original_exception,
    )


def _build_lock_io_error(
    action_label: str, bucket_name: str, lock_key: str, exc: Exception
) -> AriaError:
    """충돌 외 S3 I/O 예외를 S3LockAcquisitionError와 구분되는 AriaError로 래핑한다."""
    # 1. ClientError 코드 및 원본 예외 유형을 담아 재시도 가능 AriaError 반환
    details: dict[str, Any] = {"bucket": bucket_name, "key": lock_key, **cause_type_details(exc)}
    if isinstance(exc, ClientError):
        details["s3_error_code"] = _extract_client_error_code(exc)
    return AriaError(
        message=f"S3 락 {action_label} 중 오류가 발생했습니다 (s3://{bucket_name}/{lock_key}): {exc}",
        details=details,
        original_exception=exc,
        should_retry=True,
        error_code="S3_LOCK_ERROR",
    )


def _put_lock_object(
    s3_client: Any, bucket_name: str, lock_key: str, body: bytes, takeover_etag: str | None
) -> ClientError | None:
    """조건부 PUT(IfNoneMatch 또는 IfMatch)을 수행하고 충돌·동시삭제 시 ClientError를 반환한다."""
    # 1. 신규 획득(IfNoneMatch="*") 또는 스테일 탈취(IfMatch=etag) 조건 인자 구성
    put_kwargs: dict[str, Any] = {
        "Bucket": bucket_name,
        "Key": lock_key,
        "Body": body,
        "ContentType": "application/json",
    }
    if takeover_etag is None:
        put_kwargs["IfNoneMatch"] = "*"
    else:
        put_kwargs["IfMatch"] = takeover_etag

    # 2. PutObject 호출 후 충돌(및 탈취 중 동시 삭제 NoSuchKey/404)은 반환, 기타 SDK 오류는 래핑
    try:
        s3_client.put_object(**put_kwargs)
        return None
    except ClientError as exc:
        code = _extract_client_error_code(exc)
        if code in _CONFLICT_ERROR_CODES or (takeover_etag is not None and code in _MISSING_KEY_CODES):
            return exc
        raise _build_lock_io_error("저장", bucket_name, lock_key, exc) from exc
    except BotoCoreError as exc:
        raise _build_lock_io_error("저장", bucket_name, lock_key, exc) from exc


def _read_lock_record(
    s3_client: Any, bucket_name: str, lock_key: str
) -> tuple[dict[str, Any] | None, str] | None:
    """현재 S3 락 오브젝트의 JSON 딕셔너리(파싱 실패 시 None)와 ETag를 조회한다."""
    # 1. GetObject 수행(미존재 코드는 None 반환, 기타 SDK 오류는 AriaError 래핑)
    try:
        response = s3_client.get_object(Bucket=bucket_name, Key=lock_key)
        with contextlib.closing(response["Body"]) as body:
            raw_bytes = body.read()
    except ClientError as exc:
        if _extract_client_error_code(exc) in _MISSING_KEY_CODES:
            return None
        raise _build_lock_io_error("조회", bucket_name, lock_key, exc) from exc
    except BotoCoreError as exc:
        raise _build_lock_io_error("조회", bucket_name, lock_key, exc) from exc

    # 2. ETag 추출 및 UTF-8 JSON 객체 파싱(손상 페이로드는 스테일 판정을 위해 None 반환)
    raw_etag = response.get("ETag")
    etag = str(raw_etag).strip() if raw_etag is not None else ""
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return None, etag
    return (decoded if isinstance(decoded, dict) else None), etag


def _is_lock_stale(payload: Mapping[str, Any] | None) -> bool:
    """락 페이로드의 expires_at이 파싱·변환 불가이거나 현재 UTC 시각 이하이면 True를 반환한다."""
    # 1. 페이로드 또는 expires_at 문자열 부재 시 즉시 스테일 판정
    if payload is None:
        return True
    raw_expires_at = payload.get("expires_at")
    if not isinstance(raw_expires_at, str) or not raw_expires_at.strip():
        return True

    # 2. ISO 8601 파싱 및 UTC 변환(극단 오프셋 OverflowError 포함) 실패 시 스테일 판정
    try:
        expires_at = datetime.datetime.fromisoformat(raw_expires_at.strip())
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=datetime.UTC)
        expires_at_utc = expires_at.astimezone(datetime.UTC)
    except (ValueError, OverflowError):
        return True
    return datetime.datetime.now(datetime.UTC) >= expires_at_utc


def _acquire_lock_with_retries(
    s3_client: Any,
    bucket_name: str,
    lock_key: str,
    payload: Mapping[str, Any],
    max_stale_retries: int,
) -> None:
    """초기 획득과 최대 max_stale_retries회 범위의 만료 락 탈취 재시도를 수행한다."""
    # 1. 페이로드 직렬화 및 최초 IfNoneMatch 모드 상태 초기화
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    takeover_etag: str | None = None
    last_exc: Exception | None = None
    last_owner_id: str | None = None
    last_expires_at: Any = None
    lock_uri = f"s3://{bucket_name}/{lock_key}"

    # 2. 조건부 PUT 시도 및 충돌 시 경쟁 해제·유효 점유·만료 락 탈취 분기 처리
    for attempt in range(max_stale_retries + 1):
        conflict_exc = _put_lock_object(s3_client, bucket_name, lock_key, body, takeover_etag)
        if conflict_exc is None:
            return
        last_exc = conflict_exc

        record = _read_lock_record(s3_client, bucket_name, lock_key)
        if record is None:
            takeover_etag = last_owner_id = last_expires_at = None
            continue

        existing_payload, etag = record
        raw_owner = existing_payload.get("owner_id") if existing_payload is not None else None
        last_owner_id = str(raw_owner) if raw_owner is not None else None
        last_expires_at = existing_payload.get("expires_at") if existing_payload is not None else None
        if not _is_lock_stale(existing_payload):
            raise _build_conflict_error(
                f"S3 락이 이미 다른 실행에 의해 점유 중입니다 ({lock_uri}).",
                bucket_name, lock_key, last_owner_id, last_expires_at, attempt + 1, conflict_exc,
            ) from conflict_exc

        if not etag:
            raise _build_conflict_error(
                f"만료된 S3 락의 ETag가 없어 원자적 탈취를 수행할 수 없습니다 ({lock_uri}).",
                bucket_name, lock_key, last_owner_id, last_expires_at, attempt + 1, conflict_exc,
            ) from conflict_exc
        takeover_etag = etag

    # 3. 재시도 소진 시 마지막 충돌 문맥을 포함해 S3LockAcquisitionError 발생
    raise _build_conflict_error(
        f"S3 락 획득 및 만료 락 탈취 재시도를 초과했습니다 ({lock_uri}).",
        bucket_name, lock_key, last_owner_id, last_expires_at, max_stale_retries + 1, last_exc,
    ) from last_exc


def _release_s3_lock(s3_client: Any, bucket_name: str, lock_key: str, owner_id: str) -> None:
    """현재 락의 owner_id가 일치할 때만 S3 오브젝트를 삭제하며 실패 시 경고만 지연 기록한다."""
    # 1. 현재 락 조회 후 미존재면 무시, 소유자 일치 시에만 삭제 수행(정상 경로는 로거 미초기화)
    warning_message: str | None = None
    lock_uri = f"s3://{bucket_name}/{lock_key}"
    try:
        record = _read_lock_record(s3_client, bucket_name, lock_key)
        if record is None:
            return
        current_payload, _ = record
        current_owner = current_payload.get("owner_id") if current_payload is not None else None
        if current_owner != owner_id:
            warning_message = (
                f"S3 락 소유자가 변경되어 해제를 건너뜁니다 "
                f"({lock_uri}, expected={owner_id}, actual={current_owner!r})."
            )
        else:
            s3_client.delete_object(Bucket=bucket_name, Key=lock_key)
    except ClientError as exc:
        if _extract_client_error_code(exc) not in _MISSING_KEY_CODES:
            warning_message = f"S3 락 해제 중 ClientError가 발생했습니다 ({lock_uri}): {exc}"
    except Exception as exc:
        warning_message = f"S3 락 해제 중 예상치 못한 오류가 발생했습니다 ({lock_uri}): {exc}"

    # 2. 경고 발생 분기에서만 로거를 지연 호출하고 로깅 오류도 삼켜 본문 예외 마스킹 차단
    if warning_message is not None:
        with contextlib.suppress(Exception):
            LogManager.get_logger(__name__).warning(warning_message)
