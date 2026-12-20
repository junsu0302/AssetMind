"""S3 조건부 쓰기(IfNoneMatch/IfMatch) 기반 직렬화 분산 락 단위 테스트."""

from __future__ import annotations

import datetime
import io
import json
from collections.abc import Callable
from typing import Any

import pytest
from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError

from src.common import s3_lock
from src.common.s3_lock import S3LockAcquisitionError, acquire_s3_lock, build_lock_key
from src.exceptions import AriaError, ConfigErrorCode, ConfigurationError


def _client_error(code: str, operation: str = "PutObject") -> ClientError:
    """지정 S3 오류 코드를 담은 botocore ClientError를 생성한다."""
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


class _InMemoryConditionalS3:
    """S3 조건부 쓰기(IfNoneMatch/IfMatch)·조회·삭제 프로토콜을 재현하는 경량 인메모리 페이크."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, str | None]] = {}
        self.put_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self._etag_seq: int = 0
        self.on_put: Callable[[dict[str, Any], _InMemoryConditionalS3], None] | None = None
        self.on_get: Callable[[dict[str, Any], _InMemoryConditionalS3], None] | None = None
        self.on_delete: Callable[[dict[str, Any], _InMemoryConditionalS3], None] | None = None

    def seed(self, bucket: str, key: str, body: bytes | dict[str, Any], etag: str | None = '"etag-seed"') -> str | None:
        """테스트 초기 상태용 오브젝트를 직접 적재한다."""
        raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.objects[(bucket, key)] = (raw, etag)
        return etag

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        self.put_calls.append(dict(kwargs))
        if self.on_put is not None:
            self.on_put(kwargs, self)

        bucket, key = kwargs["Bucket"], kwargs["Key"]
        existing = self.objects.get((bucket, key))
        if kwargs.get("IfNoneMatch") == "*" and existing is not None:
            raise _client_error("PreconditionFailed", "PutObject")
        if "IfMatch" in kwargs:
            if existing is None:
                raise _client_error("NoSuchKey", "PutObject")
            if existing[1] != kwargs["IfMatch"]:
                raise _client_error("PreconditionFailed", "PutObject")

        self._etag_seq += 1
        new_etag = f'"etag-{self._etag_seq}"'
        self.objects[(bucket, key)] = (bytes(kwargs["Body"]), new_etag)
        return {"ETag": new_etag}

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        self.get_calls.append(dict(kwargs))
        if self.on_get is not None:
            self.on_get(kwargs, self)

        existing = self.objects.get((kwargs["Bucket"], kwargs["Key"]))
        if existing is None:
            raise _client_error("NoSuchKey", "GetObject")
        raw_body, etag = existing
        response: dict[str, Any] = {"Body": io.BytesIO(raw_body)}
        if etag is not None:
            response["ETag"] = etag
        return response

    def delete_object(self, **kwargs: Any) -> dict[str, Any]:
        self.delete_calls.append(dict(kwargs))
        if self.on_delete is not None:
            self.on_delete(kwargs, self)
        self.objects.pop((kwargs["Bucket"], kwargs["Key"]), None)
        return {}


def test_build_lock_key_normalizes_ascii_and_rejects_invalid_segments() -> None:
    # 준비 (Arrange) — 대소문자 혼합 정상 세그먼트와 비문자열·빈값·공백·슬래시·..·유니코드 켈빈 기호(\u212a)
    invalid_pairs: tuple[tuple[Any, Any, str], ...] = (
        (123, "pipeline", "domain"),
        ("etl", None, "scope"),
        ("", "pipeline", "domain"),
        ("etl prod", "pipeline", "domain"),
        ("etl", "pipe/line", "scope"),
        ("etl", "..", "scope"),
        ("\u212a", "pipeline", "domain"),  # .lower() 시 'k'로 변환되는 켈빈 기호 우회 차단 검증
    )

    # 실행 (Act)
    normalized = build_lock_key("ETL_Core-01", "Gold_Catalog-V2")

    # 검증 (Assert)
    assert normalized == "_locks/etl_core-01/gold_catalog-v2.lock"
    for domain, scope, expected_key in invalid_pairs:
        with pytest.raises(ConfigurationError) as exc_info:
            build_lock_key(domain, scope)
        assert exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
        assert exc_info.value.details["key_name"] == expected_key


def test_acquire_s3_lock_rejects_invalid_bucket_ttl_and_retries() -> None:
    # 준비 (Arrange) — 빈 버킷명, bool/하한 미만 입력 및 유효 하한 경계값(ttl_seconds=1, max_stale_retries=0)
    fake_s3 = _InMemoryConditionalS3()
    lock_key = "_locks/etl/pipeline.lock"
    invalid_cases: tuple[tuple[dict[str, Any], str], ...] = (
        ({"bucket_name": "   ", "domain": "etl", "scope": "pipeline"}, "bucket_name"),
        ({"bucket_name": 123, "domain": "etl", "scope": "pipeline"}, "bucket_name"),
        ({"bucket_name": "gold-bucket", "domain": "etl", "scope": "pipeline", "ttl_seconds": 0}, "ttl_seconds"),
        ({"bucket_name": "gold-bucket", "domain": "etl", "scope": "pipeline", "ttl_seconds": True}, "ttl_seconds"),
        ({"bucket_name": "gold-bucket", "domain": "etl", "scope": "pipeline", "ttl_seconds": 1.5}, "ttl_seconds"),
        ({"bucket_name": "gold-bucket", "domain": "etl", "scope": "pipeline", "max_stale_retries": -1}, "max_stale_retries"),
        ({"bucket_name": "gold-bucket", "domain": "etl", "scope": "pipeline", "max_stale_retries": False}, "max_stale_retries"),
        ({"bucket_name": "gold-bucket", "domain": "etl", "scope": "pipeline", "max_stale_retries": "1"}, "max_stale_retries"),
    )

    # 실행 (Act) & 검증 (Assert) — 하한 미만·비정상 타입 차단
    for kwargs, expected_key in invalid_cases:
        with pytest.raises(ConfigurationError) as exc_info:
            with acquire_s3_lock(fake_s3, **kwargs):
                pass
        assert exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
        assert exc_info.value.details["key_name"] == expected_key
    assert fake_s3.put_calls == []

    # 유효 하한 경계값(ttl_seconds=1, max_stale_retries=0) 정상 획득 및 만료 락 즉시 소진(attempts=1)
    with acquire_s3_lock(fake_s3, "gold-bucket", "etl", "pipeline", ttl_seconds=1, max_stale_retries=0) as payload:
        assert payload["ttl_seconds"] == 1
        assert (
            datetime.datetime.fromisoformat(payload["expires_at"])
            - datetime.datetime.fromisoformat(payload["acquired_at"])
            == datetime.timedelta(seconds=1)
        )

    fake_s3.seed(
        "gold-bucket",
        lock_key,
        {"owner_id": "stale-owner", "expires_at": "2020-01-01T00:00:00+00:00"},
        etag='"etag-stale-0"',
    )
    with pytest.raises(S3LockAcquisitionError) as zero_retry_exc:
        with acquire_s3_lock(fake_s3, "gold-bucket", "etl", "pipeline", ttl_seconds=1, max_stale_retries=0):
            pass
    assert zero_retry_exc.value.details["attempts"] == 1


def test_acquire_s3_lock_yields_isolated_copy_and_deletes_owned_lock_on_exit() -> None:
    # 준비 (Arrange) — 빈 인메모리 S3와 앞뒤 공백 포함 버킷명
    fake_s3 = _InMemoryConditionalS3()
    lock_key = "_locks/etl/pipeline.lock"

    # 실행 (Act) — 락 획득·TTL 만료 산출·보유 중 중첩 획득 차단·반환 페이로드 변이 격리 확인
    with acquire_s3_lock(fake_s3, "  assetmind-gold  ", "ETL", "Pipeline", ttl_seconds=90) as payload:
        acquired_owner = payload["owner_id"]
        assert payload["domain"] == "etl"
        assert payload["scope"] == "pipeline"
        assert payload["ttl_seconds"] == 90
        assert (
            datetime.datetime.fromisoformat(payload["expires_at"])
            - datetime.datetime.fromisoformat(payload["acquired_at"])
            == datetime.timedelta(seconds=90)
        )
        assert ("assetmind-gold", lock_key) in fake_s3.objects

        with pytest.raises(S3LockAcquisitionError) as nested_exc:
            with acquire_s3_lock(fake_s3, "assetmind-gold", "etl", "pipeline"):
                pass
        assert nested_exc.value.error_code == "S3_LOCK_CONFLICT"
        assert nested_exc.value.details["owner_id"] == acquired_owner

        payload["owner_id"] = "caller-mutated-owner"

    # 검증 (Assert)
    assert ("assetmind-gold", lock_key) not in fake_s3.objects
    assert len(fake_s3.put_calls) == 2
    assert fake_s3.put_calls[0]["IfNoneMatch"] == "*"
    assert fake_s3.put_calls[1]["IfNoneMatch"] == "*"
    assert len(fake_s3.delete_calls) == 1
    assert fake_s3.delete_calls[0] == {"Bucket": "assetmind-gold", "Key": lock_key}


def test_acquire_s3_lock_raises_conflict_error_when_active_lock_held() -> None:
    # 준비 (Arrange) — 만료 전(미래 시각) 활성 락 사전 적재
    fake_s3 = _InMemoryConditionalS3()
    lock_key = "_locks/etl/pipeline.lock"
    future_expires = (datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=10)).isoformat()
    fake_s3.seed(
        "assetmind-gold",
        lock_key,
        {"owner_id": "active-worker-1", "expires_at": future_expires},
        etag='"etag-active"',
    )

    # 실행 (Act)
    with pytest.raises(S3LockAcquisitionError) as exc_info:
        with acquire_s3_lock(fake_s3, "assetmind-gold", "etl", "pipeline"):
            pass

    # 검증 (Assert) — 재시도 가능 충돌 오류 코드·details 계약·기존 락 보존 확인
    err = exc_info.value
    assert err.error_code == "S3_LOCK_CONFLICT"
    assert err.should_retry is True
    assert err.details == {
        "bucket": "assetmind-gold",
        "key": lock_key,
        "owner_id": "active-worker-1",
        "expires_at": future_expires,
        "attempts": 1,
    }
    assert isinstance(err.__cause__, ClientError)
    assert fake_s3.objects[("assetmind-gold", lock_key)][1] == '"etag-active"'


@pytest.mark.parametrize(
    "stale_body",
    [
        {"owner_id": "old-aware", "expires_at": "2020-01-01T00:00:00+00:00"},
        {"owner_id": "old-naive", "expires_at": "2020-01-01T00:00:00"},
        b"{corrupted-json",
        b'["not-a-dict"]',
        {"owner_id": "blank-exp", "expires_at": "   "},
        {"owner_id": "overflow-exp", "expires_at": "9999-12-31T23:59:59-12:00"},
    ],
    ids=[
        "expired_aware_utc",
        "expired_naive_iso",
        "corrupted_json",
        "non_dict_json",
        "blank_expires_at",
        "overflow_offset",
    ],
)
def test_acquire_s3_lock_atomically_takes_over_stale_or_corrupted_lock_with_if_match(
    stale_body: bytes | dict[str, Any],
) -> None:
    # 준비 (Arrange) — 만료 또는 손상 페이로드의 기존 락 적재
    fake_s3 = _InMemoryConditionalS3()
    lock_key = "_locks/etl/pipeline.lock"
    stale_etag = fake_s3.seed("assetmind-gold", lock_key, stale_body, etag='"etag-stale"')

    # 실행 (Act)
    with acquire_s3_lock(fake_s3, "assetmind-gold", "etl", "pipeline") as payload:
        stored_raw, stored_etag = fake_s3.objects[("assetmind-gold", lock_key)]
        stored = json.loads(stored_raw.decode("utf-8"))
        assert stored["owner_id"] == payload["owner_id"]
        assert stored_etag != stale_etag

    # 검증 (Assert) — 1차 IfNoneMatch 충돌 후 2차 IfMatch=stale_etag 원자적 탈취 및 종료 시 삭제
    assert len(fake_s3.put_calls) == 2
    assert fake_s3.put_calls[0]["IfNoneMatch"] == "*"
    assert fake_s3.put_calls[1]["IfMatch"] == stale_etag
    assert ("assetmind-gold", lock_key) not in fake_s3.objects


def test_acquire_s3_lock_retries_with_if_none_match_when_stale_lock_deleted_concurrently() -> None:
    # 준비 (Arrange) — 만료 락 탈취(IfMatch) 직전 기존 소유자가 동시 삭제해 NoSuchKey가 발생하는 경합 구성
    fake_s3 = _InMemoryConditionalS3()
    lock_key = "_locks/etl/pipeline.lock"
    fake_s3.seed(
        "assetmind-gold",
        lock_key,
        {"owner_id": "departing-worker", "expires_at": "2020-01-01T00:00:00+00:00"},
        etag='"etag-stale-1"',
    )
    deleted_once = False

    def _delete_before_takeover(kwargs: dict[str, Any], store: _InMemoryConditionalS3) -> None:
        nonlocal deleted_once
        if not deleted_once and kwargs.get("IfMatch") == '"etag-stale-1"':
            deleted_once = True
            store.objects.pop(("assetmind-gold", lock_key), None)

    fake_s3.on_put = _delete_before_takeover

    # 실행 (Act) — 1차 IfNoneMatch(412) → 2차 IfMatch(NoSuchKey) → 3차 IfNoneMatch(*) 획득 성공
    with acquire_s3_lock(fake_s3, "assetmind-gold", "etl", "pipeline", max_stale_retries=2) as payload:
        assert ("assetmind-gold", lock_key) in fake_s3.objects
        assert payload["owner_id"]

    # 검증 (Assert)
    assert [
        ("IfNoneMatch" if "IfNoneMatch" in call else "IfMatch") for call in fake_s3.put_calls
    ] == ["IfNoneMatch", "IfMatch", "IfNoneMatch"]
    assert ("assetmind-gold", lock_key) not in fake_s3.objects


def test_acquire_s3_lock_raises_on_retry_exhaustion_and_missing_etag() -> None:
    # 준비 (Arrange) — (A) 매 탈취마다 다른 워커가 ETag를 갱신해 재시도 소진, (B) ETag 없는 만료 락
    exhausted_s3 = _InMemoryConditionalS3()
    lock_key = "_locks/etl/pipeline.lock"
    exhausted_s3.seed(
        "assetmind-gold",
        lock_key,
        {"owner_id": "racer-0", "expires_at": "2020-01-01T00:00:00+00:00"},
        etag='"etag-r0"',
    )
    race_turn = 0

    def _bump_etag_on_if_match(kwargs: dict[str, Any], store: _InMemoryConditionalS3) -> None:
        nonlocal race_turn
        if "IfMatch" in kwargs:
            race_turn += 1
            store.seed(
                "assetmind-gold",
                lock_key,
                {"owner_id": f"racer-{race_turn}", "expires_at": "2020-01-01T00:00:00+00:00"},
                etag=f'"etag-r{race_turn}"',
            )

    exhausted_s3.on_put = _bump_etag_on_if_match

    no_etag_s3 = _InMemoryConditionalS3()
    no_etag_s3.seed(
        "assetmind-gold",
        lock_key,
        {"owner_id": "stale-no-etag", "expires_at": "2020-01-01T00:00:00+00:00"},
        etag=None,
    )

    # 실행 (Act) & 검증 (Assert) — 재시도 소진 및 ETag 부재 모두 S3LockAcquisitionError 발생
    with pytest.raises(S3LockAcquisitionError) as exhausted_exc:
        with acquire_s3_lock(exhausted_s3, "assetmind-gold", "etl", "pipeline", max_stale_retries=1):
            pass
    assert exhausted_exc.value.error_code == "S3_LOCK_CONFLICT"
    assert exhausted_exc.value.details["attempts"] == 2

    with pytest.raises(S3LockAcquisitionError) as no_etag_exc:
        with acquire_s3_lock(no_etag_s3, "assetmind-gold", "etl", "pipeline"):
            pass
    assert no_etag_exc.value.error_code == "S3_LOCK_CONFLICT"
    assert no_etag_exc.value.details["attempts"] == 1
    assert "ETag" in no_etag_exc.value.message


def test_acquire_s3_lock_wraps_non_conflict_client_and_botocore_errors_as_aria_error() -> None:
    # 준비 (Arrange) — Put/Get의 비충돌 ClientError(AccessDenied, 빈 Code) 및 BotoCoreError 시나리오
    access_denied_s3 = _InMemoryConditionalS3()
    access_denied_s3.on_put = lambda _kw, _s: (_ for _ in ()).throw(_client_error("AccessDenied", "PutObject"))

    get_access_denied_s3 = _InMemoryConditionalS3()
    get_access_denied_s3.seed("assetmind-gold", "_locks/etl/pipeline.lock", {"owner_id": "x"})
    get_access_denied_s3.on_get = lambda _kw, _s: (_ for _ in ()).throw(_client_error("AccessDenied", "GetObject"))

    get_botocore_s3 = _InMemoryConditionalS3()
    get_botocore_s3.seed("assetmind-gold", "_locks/etl/pipeline.lock", {"owner_id": "x"})
    get_botocore_s3.on_get = lambda _kw, _s: (_ for _ in ()).throw(
        EndpointConnectionError(endpoint_url="http://localhost:9000")
    )

    put_botocore_s3 = _InMemoryConditionalS3()
    put_botocore_s3.on_put = lambda _kw, _s: (_ for _ in ()).throw(BotoCoreError())

    empty_code_s3 = _InMemoryConditionalS3()
    empty_code_s3.on_put = lambda _kw, _s: (_ for _ in ()).throw(ClientError({}, "PutObject"))

    # 실행 (Act) & 검증 (Assert) — 충돌 예외가 아닌 일반 재시도 가능 AriaError(S3_LOCK_ERROR)로 래핑
    for fake_s3, expected_s3_code in (
        (access_denied_s3, "AccessDenied"),
        (get_access_denied_s3, "AccessDenied"),
        (get_botocore_s3, None),
        (put_botocore_s3, None),
        (empty_code_s3, ""),
    ):
        with pytest.raises(AriaError) as exc_info:
            with acquire_s3_lock(fake_s3, "assetmind-gold", "etl", "pipeline"):
                pass
        err = exc_info.value
        assert not isinstance(err, S3LockAcquisitionError)
        assert err.error_code == "S3_LOCK_ERROR"
        assert err.should_retry is True
        assert err.details["bucket"] == "assetmind-gold"
        assert err.details["key"] == "_locks/etl/pipeline.lock"
        if expected_s3_code is not None:
            assert err.details["s3_error_code"] == expected_s3_code


def test_acquire_s3_lock_release_preserves_other_owner_and_never_masks_body_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 경고 로깅 호출 횟수·메시지 감시 스파이 설정
    lock_key = "_locks/etl/pipeline.lock"
    warning_messages: list[str] = []
    get_logger_calls = 0

    class _SpyLogger:
        def warning(self, message: str) -> None:
            warning_messages.append(message)

    def _spy_get_logger(_name: str) -> _SpyLogger:
        nonlocal get_logger_calls
        get_logger_calls += 1
        return _SpyLogger()

    monkeypatch.setattr(s3_lock.LogManager, "get_logger", staticmethod(_spy_get_logger))

    # 실행 (Act) A — 소유자가 변경되면 delete_object를 호출하지 않고 경고를 기록함
    stolen_s3 = _InMemoryConditionalS3()
    with acquire_s3_lock(stolen_s3, "assetmind-gold", "etl", "pipeline"):
        stolen_s3.seed(
            "assetmind-gold",
            lock_key,
            {"owner_id": "new-takeover-worker", "expires_at": "2099-01-01T00:00:00+00:00"},
            etag='"etag-new"',
        )

    # 검증 (Assert) A
    assert stolen_s3.delete_calls == []
    assert stolen_s3.objects[("assetmind-gold", lock_key)][1] == '"etag-new"'
    assert get_logger_calls == 1
    assert len(warning_messages) == 1 and "소유자가 변경되어" in warning_messages[0]

    # 실행 (Act) & 검증 (Assert) B — 본문 중 락이 이미 제거되었으면 delete_object·로거 미호출
    already_gone_s3 = _InMemoryConditionalS3()
    with acquire_s3_lock(already_gone_s3, "assetmind-gold", "etl", "pipeline"):
        already_gone_s3.objects.pop(("assetmind-gold", lock_key), None)
    assert already_gone_s3.delete_calls == []
    assert get_logger_calls == 1

    # 실행 (Act) & 검증 (Assert) C — delete_object 시점 NoSuchKey는 로거 미호출(무경고), AccessDenied는 경고 기록
    missing_on_delete_s3 = _InMemoryConditionalS3()
    missing_on_delete_s3.on_delete = lambda _kw, _s: (_ for _ in ()).throw(_client_error("NoSuchKey", "DeleteObject"))
    with acquire_s3_lock(missing_on_delete_s3, "assetmind-gold", "etl", "pipeline"):
        pass
    assert len(missing_on_delete_s3.delete_calls) == 1
    assert get_logger_calls == 1

    denied_on_delete_s3 = _InMemoryConditionalS3()
    denied_on_delete_s3.on_delete = lambda _kw, _s: (_ for _ in ()).throw(_client_error("AccessDenied", "DeleteObject"))
    with acquire_s3_lock(denied_on_delete_s3, "assetmind-gold", "etl", "pipeline"):
        pass
    assert get_logger_calls == 2
    assert len(warning_messages) == 2 and "ClientError" in warning_messages[1]

    # 준비 (Arrange) D — delete_object ClientError / 예상치 못한 RuntimeError 및 로거 초기화 오류 동시 주입
    broken_logger_calls = 0

    def _broken_get_logger(_name: str) -> Any:
        nonlocal broken_logger_calls
        broken_logger_calls += 1
        raise RuntimeError("logger-init-broken")

    monkeypatch.setattr(s3_lock.LogManager, "get_logger", staticmethod(_broken_get_logger))
    for release_error in (_client_error("AccessDenied", "DeleteObject"), RuntimeError("unexpected-release-boom")):
        masked_s3 = _InMemoryConditionalS3()
        masked_s3.on_delete = lambda _kw, _s, err=release_error: (_ for _ in ()).throw(err)
        # 실행 (Act) & 검증 (Assert) D — 로거 호출 시도 후에도 본문 예외 원형이 마스킹 없이 전파됨
        with pytest.raises(ValueError, match="workflow-body-failure"):
            with acquire_s3_lock(masked_s3, "assetmind-gold", "etl", "pipeline"):
                raise ValueError("workflow-body-failure")
    assert broken_logger_calls == 2
