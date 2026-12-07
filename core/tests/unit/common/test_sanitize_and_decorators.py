"""src.common(LogManager·포매터·필터·마스킹·RateLimit·Retry·Logging 데코레이터) 단위 테스트."""

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.common.decorators.log_decorator import log_decorator
from src.common.decorators.rate_limit_decorator import (
    RateLimitBucket,
    RateLimitDecorator,
    rate_limit,
    reset_rate_limit_buckets,
)
from src.common.decorators.retry_decorator import RetryDecorator, retry
from src.common.log import (
    ColorFormatter,
    ConsoleNoiseFilter,
    ContextFilter,
    JsonFormatter,
    LogManager,
    request_id_ctx,
)
from src.common.sanitize import MASK_PLACEHOLDER, mask_sensitive_text, sanitize_value
from src.exceptions import AriaError, AuthError, NetworkConnectionError, RateLimitError


# ==============================================================================
# 1. LogManager 설정·재설정·환경변수 검증 및 포매터·필터 검증
# ==============================================================================
def test_log_manager_configure_reconfigure_and_invalid_env_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 격리된 두 로그 경로 준비
    dir_enabled = tmp_path / "enabled_logs"
    dir_disabled = tmp_path / "disabled_logs"

    # 실행 (Act) — 파일 활성 구성 → 파일 비활성·JSON 재구성 → 잘못된 인자·환경변수 차단
    LogManager.configure(
        level="DEBUG",
        log_dir=dir_enabled,
        filename="pipeline.log",
        enable_file_handler=True,
        console_format="color",
    )
    root_logger = LogManager.get_logger()
    root_logger.debug("first message")
    handlers_first = list(root_logger.handlers)

    LogManager.configure(
        level="WARNING",
        log_dir=dir_disabled,
        filename="should_not_exist.log",
        enable_file_handler=False,
        console_format="json",
    )
    root_logger_after = LogManager.get_logger()
    handlers_second = list(root_logger_after.handlers)

    with pytest.raises(ValueError, match="로그 레벨"):
        LogManager.configure(level="NOT_A_LEVEL")
    with pytest.raises(ValueError, match="console_format"):
        LogManager.configure(console_format="xml")  # type: ignore[arg-type]

    LogManager.reset()
    monkeypatch.setenv("LOG_LEVEL", "INVALID_ENV_LEVEL")
    with pytest.raises(ValueError, match="로그 레벨"):
        LogManager.configure(enable_file_handler=False)

    # 검증 (Assert)
    assert (dir_enabled / "pipeline.log").is_file()
    assert len(handlers_first) == 2
    assert not dir_disabled.exists()
    assert root_logger_after.level == logging.WARNING
    assert len(handlers_second) == 1
    assert isinstance(handlers_second[0].formatter, JsonFormatter)


def test_formatters_and_filters_enforce_pid_context_noise_and_exception_masking() -> None:
    # 준비 (Arrange) — fork 워커 PID, 컨텍스트, 노이즈 경로, 시크릿 포함 예외 레코드
    secret_key = "AWS_SECRET_ACCESS_KEY=SUPER_SECRET_XYZ"
    LogManager.set_context(request_id="req-42")
    ctx_filter = ContextFilter()
    noise_filter = ConsoleNoiseFilter()
    json_fmt = JsonFormatter()
    color_fmt = ColorFormatter()

    fake_pid = os.getpid() + 10_000
    record = logging.LogRecord(
        name="aria.worker",
        level=logging.ERROR,
        pathname=__file__,
        lineno=42,
        msg="failure with %s",
        args=(secret_key,),
        exc_info=None,
    )
    record.process = fake_pid
    try:
        raise RuntimeError(f"boom {secret_key}")
    except RuntimeError:
        import sys

        record.exc_info = sys.exc_info()

    noisy_record = logging.LogRecord(
        name="aria.worker",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="[MySvc.run] START",
        args=(),
        exc_info=None,
    )

    # 실행 (Act)
    passed_ctx = ctx_filter.filter(record)
    blocked_noise = noise_filter.filter(noisy_record)
    json_payload = json.loads(json_fmt.format(record))
    color_line = color_fmt.format(record)

    # 검증 (Assert)
    assert passed_ctx is True
    assert blocked_noise is False
    assert json_payload["pid"] == fake_pid
    assert json_payload["request_id"] == "req-42"
    assert "SUPER_SECRET_XYZ" not in json.dumps(json_payload, ensure_ascii=False)
    assert "SUPER_SECRET_XYZ" not in color_line
    assert MASK_PLACEHOLDER in json_payload["message"]
    assert request_id_ctx.get() == "req-42"


# ==============================================================================
# 2. 민감 정보 마스킹(ECOS·FRED·KIS·AWS·UPBIT·JSON·Bearer) 검증
# ==============================================================================
def test_mask_sensitive_text_and_sanitize_value_cover_all_provider_and_aws_patterns() -> None:
    # 준비 (Arrange) — 모든 공급자·AWS·UPBIT·JSON·Base64 Bearer 패턴
    secrets_map = {
        "ecos": "ECOS_SECRET_KEY_888",
        "fred": "FRED_API_SECRET_777",
        "kis_key": "KIS_APPKEY_XYZ",
        "kis_sec": "KIS_APPSECRET_UVW",
        "aws_ak": "AKIA_TEST_ACCESS_111",
        "aws_sk": "AWS_SECRET_VAL_222",
        "upbit_sk": "UPBIT_SECRET_VAL_333",
        "bearer": "YWJj+ZGVm/Z2hp==",
    }
    ecos_url = (
        f"https://ecos.bok.or.kr/api/StatisticSearch/{secrets_map['ecos']}"
        "/JSON/kr/1/100/722Y001/D/20260501/20260515/0101000"
    )
    query_url = (
        f"https://api.example.com/v1?api_key={secrets_map['fred']}"
        f"&secret_key={secrets_map['upbit_sk']}&access_key={secrets_map['aws_ak']}"
    )
    assignment_text = (
        f"AWS_ACCESS_KEY_ID={secrets_map['aws_ak']} "
        f"AWS_SECRET_ACCESS_KEY={secrets_map['aws_sk']} "
        f"UPBIT_SECRET_KEY={secrets_map['upbit_sk']} "
        f'{{"appkey": "{secrets_map["kis_key"]}", "secret_key": "{secrets_map["upbit_sk"]}"}} '
        f"Header: Bearer {secrets_map['bearer']}"
    )
    nested_payload = {
        "url": ecos_url,
        "data": {"grant_type": "client_credentials", "appsecret": secrets_map["kis_sec"]},
        "headers": {"Authorization": f"Bearer {secrets_map['bearer']}"},
        "nested_list": [{"token": "inner-tok", "safe": "ok"}],
    }

    # 실행 (Act)
    masked_ecos = mask_sensitive_text(ecos_url)
    masked_query = mask_sensitive_text(query_url)
    masked_assign = mask_sensitive_text(assignment_text)
    sanitized = sanitize_value(nested_payload)
    depth_limited = sanitize_value({"level1": {"appkey": secrets_map["kis_key"]}}, max_depth=1)

    # 검증 (Assert) — 평문 시크릿 0건 노출 + 비민감 구조 보존
    assert secrets_map["ecos"] not in masked_ecos
    assert masked_ecos.endswith("/JSON/kr/1/100/722Y001/D/20260501/20260515/0101000")
    for leaked in (secrets_map["fred"], secrets_map["upbit_sk"], secrets_map["aws_ak"]):
        assert leaked not in masked_query
    for leaked in (
        secrets_map["aws_ak"],
        secrets_map["aws_sk"],
        secrets_map["upbit_sk"],
        secrets_map["kis_key"],
        secrets_map["bearer"],
    ):
        assert leaked not in masked_assign

    serialized = json.dumps(sanitized, ensure_ascii=False)
    for leaked in (secrets_map["ecos"], secrets_map["kis_sec"], secrets_map["bearer"], "inner-tok"):
        assert leaked not in serialized
    assert sanitized["data"]["grant_type"] == "client_credentials"
    assert sanitized["nested_list"] == [{"token": MASK_PLACEHOLDER, "safe": "ok"}]
    assert secrets_map["kis_key"] not in str(depth_limited)


# ==============================================================================
# 3. RateLimitBucket · @rate_limit 결정론 시계·크로스루프·멀티스레드·키 비오염
# ==============================================================================
def test_rate_limit_deterministic_clock_future_slots_and_rejected_call_non_pollution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 고정 단조 시계 및 sleep 스파이로 월클럭 의존 제거
    clock = {"now": 100.0}
    sync_sleeps: list[float] = []
    monkeypatch.setattr(
        "src.common.decorators.rate_limit_decorator.time.monotonic",
        lambda: clock["now"],
    )
    monkeypatch.setattr("src.common.decorators.rate_limit_decorator.time.sleep", sync_sleeps.append)

    bucket = RateLimitBucket(limit=2, period=10.0)

    @rate_limit(limit=1, period=10.0, bucket_key="throttle_probe", max_wait_seconds=15.0)
    def _throttled() -> str:
        return "ok"

    @rate_limit(limit=1, period=10.0, bucket_key="reject_probe", max_wait_seconds=1.0)
    def _fast_fail() -> str:
        return "ok"

    # 실행 (Act) — 1) 2회 즉시 통과 후 3회차 미래 슬롯 계산  2) 거부 호출의 버킷 비오염  3) 스로틀링 sleep
    w1 = bucket.get_wait_time()
    w2 = bucket.get_wait_time()
    w3 = bucket.get_wait_time(max_wait_seconds=1.0)
    w4 = bucket.get_wait_time()

    first_ok = _throttled()
    second_ok = _throttled()
    fast_ok = _fast_fail()
    with pytest.raises(RateLimitError):
        _fast_fail()

    # 검증 (Assert)
    assert w1 == pytest.approx(0.0)
    assert w2 == pytest.approx(0.0)
    assert w3 == pytest.approx(10.0)
    assert len(bucket.timestamps) == 3  # w3 거부 시 미예약, w4만 예약
    assert w4 == pytest.approx(10.0)
    assert (first_ok, second_ok, fast_ok) == ("ok", "ok", "ok")
    assert sync_sleeps == [pytest.approx(10.0)]


def test_rate_limit_cross_loop_multithread_and_instance_reuse() -> None:
    # 준비 (Arrange) — 충분히 큰 period(10.0)로 월클럭 만료 플래키 원천 차단
    injected_bucket = RateLimitBucket(limit=2, period=10.0)
    shared_bucket = RateLimitBucket(limit=3, period=10.0)
    reusable_limiter = RateLimitDecorator(limit=1, period=10.0, max_wait_seconds=0.01)

    @rate_limit(limit=2, period=10.0, bucket=injected_bucket)
    async def _async_ping(value: int) -> int:
        return value * 2

    @reusable_limiter
    def _fn_a() -> str:
        return "a"

    @reusable_limiter
    def _fn_b() -> str:
        return "b"

    @rate_limit(limit=5, period=10.0, bucket=RateLimitBucket(limit=5, period=10.0))
    def _raise_auth() -> None:
        raise AuthError("invalid credentials", status_code=401)

    # 실행 (Act)
    first_res = asyncio.run(_async_ping(3))
    second_res = asyncio.run(_async_ping(4))
    with ThreadPoolExecutor(max_workers=6) as executor:
        wait_times = list(executor.map(lambda _: shared_bucket.get_wait_time(), range(6)))

    res_a = _fn_a()
    res_b = _fn_b()
    with pytest.raises(RateLimitError) as exc_rate:
        _fn_a()
    with pytest.raises(AuthError) as exc_auth:
        _raise_auth()

    injected_len_before = len(injected_bucket.timestamps)
    reset_rate_limit_buckets()

    # 검증 (Assert)
    assert (first_res, second_res) == (6, 8)
    assert len(shared_bucket.timestamps) == 6
    assert sum(1 for wt in wait_times if wt == 0.0) == 3
    assert sum(1 for wt in wait_times if wt > 0.0) == 3
    assert reusable_limiter.bucket_key is None
    assert (res_a, res_b) == ("a", "b")
    assert exc_rate.value.details["bucket_key"].endswith("_fn_a")
    assert type(exc_auth.value) is AuthError
    assert len(injected_bucket.timestamps) == injected_len_before


# ==============================================================================
# 4. RetryDecorator · LoggingDecorator 핵심 계약 및 예외 래핑 검증
# ==============================================================================
def test_retry_decorator_backoff_jitter_abort_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 준비 (Arrange) — sleep 격리 및 caplog 수집
    sync_sleeps: list[float] = []
    async_sleeps: list[float] = []
    monkeypatch.setattr("src.common.decorators.retry_decorator.time.sleep", sync_sleeps.append)

    async def _fake_async_sleep(delay: float) -> None:
        async_sleeps.append(delay)

    monkeypatch.setattr("src.common.decorators.retry_decorator.asyncio.sleep", _fake_async_sleep)
    monkeypatch.setattr("src.common.decorators.retry_decorator.random.uniform", lambda a, b: b * 0.5)

    backoff_calls = 0

    @RetryDecorator(
        max_retries=3,
        base_delay=2.0,
        backoff_factor=3.0,
        max_delay=5.0,
        exceptions=NetworkConnectionError,
        jitter=False,
    )
    def _always_network_fail() -> None:
        nonlocal backoff_calls
        backoff_calls += 1
        raise NetworkConnectionError("timeout")

    jitter_calls = 0

    @retry(max_retries=2, base_delay=1.0, max_delay=10.0, jitter=True, exceptions=ValueError)
    def _jitter_recover() -> str:
        nonlocal jitter_calls
        jitter_calls += 1
        if jitter_calls == 1:
            raise ValueError("transient")
        return "jitter_ok"

    @retry(max_retries=3, base_delay=1.0, jitter=False, exceptions=AriaError, logger_name="retry_probe")
    def _fail_non_retryable() -> None:
        raise AuthError("forbidden", status_code=403)

    rate_calls = 0
    retry_after_seq = [4.5, 99.0]

    @retry(max_retries=2, base_delay=0.5, max_delay=10.0, jitter=False, exceptions=RateLimitError)
    async def _rate_limited_then_succeed() -> str:
        nonlocal rate_calls
        idx = rate_calls
        rate_calls += 1
        if idx < len(retry_after_seq):
            raise RateLimitError(retry_after=retry_after_seq[idx])
        return "recovered"

    # 실행 (Act)
    with pytest.raises(ValueError):
        RetryDecorator(max_retries=-1)
    with pytest.raises(ValueError):
        RetryDecorator(base_delay=-0.1)
    with pytest.raises(NetworkConnectionError):
        _always_network_fail()
    jitter_res = _jitter_recover()
    with caplog.at_level(logging.ERROR, logger="APP.retry_probe"):
        # 자식 로거 propagate=True를 통해 caplog로 안전 수집 (전역 핸들러 누수 없음)
        LogManager.get_logger().propagate = True
        with pytest.raises(AuthError):
            _fail_non_retryable()
    recovered = asyncio.run(_rate_limited_then_succeed())

    # 검증 (Assert)
    assert backoff_calls == 4
    assert sync_sleeps[:3] == pytest.approx([2.0, 5.0, 5.0])
    assert jitter_res == "jitter_ok"
    assert sync_sleeps[3] == pytest.approx(0.75)
    assert recovered == "recovered"
    assert async_sleeps == pytest.approx([4.5, 10.0])
    assert "ABORTED without retry (should_retry=False)" in caplog.text


def test_log_decorator_preserves_not_implemented_wraps_unexpected_and_supports_suppress_and_async() -> None:
    # 준비 (Arrange) — 동기/비동기·예외 래핑·NotImplementedError 원형 보존·suppress_error=True·DataFrame 요약
    class _DuckFrame:
        shape = (5, 3)

    _DuckFrame.__name__ = "DataFrame"

    @log_decorator()
    def _not_impl() -> None:
        raise NotImplementedError("bulk dataframe unsupported")

    @log_decorator()
    def _boom_with_secret() -> None:
        raise ValueError("failed AWS_SECRET_ACCESS_KEY=TOP_SECRET_999")

    @log_decorator(suppress_error=True)
    def _suppressed() -> str:
        raise RuntimeError("swallowed")

    @log_decorator()
    async def _async_frame() -> _DuckFrame:
        return _DuckFrame()

    # 실행 (Act)
    with pytest.raises(NotImplementedError, match="bulk dataframe unsupported"):
        _not_impl()
    with pytest.raises(AriaError) as exc_wrapped:
        _boom_with_secret()
    suppressed_res = _suppressed()
    frame_res = asyncio.run(_async_frame())

    # 검증 (Assert)
    assert exc_wrapped.value.should_retry is False
    assert isinstance(exc_wrapped.value.__cause__, ValueError)
    assert "TOP_SECRET_999" not in json.dumps(exc_wrapped.value.to_dict(), ensure_ascii=False)
    assert MASK_PLACEHOLDER in exc_wrapped.value.details["raw_error"]
    assert suppressed_res is None
    assert frame_res.shape == (5, 3)


def test_log_and_retry_decorator_instance_reuse_preserves_independent_logger_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 서로 다른 __module__ 함수에 단일 데코레이터 인스턴스 재사용
    requested_loggers: list[str | None] = []
    real_get_logger = LogManager.get_logger

    def _spy_get_logger(name: str | None = None) -> logging.Logger:
        requested_loggers.append(name)
        return real_get_logger(name)

    monkeypatch.setattr(LogManager, "get_logger", staticmethod(_spy_get_logger))
    shared_log = log_decorator()
    shared_retry = retry(max_retries=0)

    def _alpha_log() -> str:
        return "alpha"

    def _beta_log() -> str:
        return "beta"

    _alpha_log.__module__ = "pkg.alpha_log"
    _beta_log.__module__ = "pkg.beta_log"
    wrapped_alpha_log = shared_log(_alpha_log)
    wrapped_beta_log = shared_log(_beta_log)

    def _alpha_retry() -> str:
        return "r_alpha"

    def _beta_retry() -> str:
        return "r_beta"

    _alpha_retry.__module__ = "pkg.alpha_retry"
    _beta_retry.__module__ = "pkg.beta_retry"
    wrapped_alpha_retry = shared_retry(_alpha_retry)
    wrapped_beta_retry = shared_retry(_beta_retry)

    # 실행 (Act)
    results = (
        wrapped_alpha_log(),
        wrapped_beta_log(),
        wrapped_alpha_retry(),
        wrapped_beta_retry(),
    )

    # 검증 (Assert)
    assert results == ("alpha", "beta", "r_alpha", "r_beta")
    assert shared_log.logger_name is None
    assert shared_retry.logger_name is None
    assert requested_loggers == [
        "pkg.alpha_log",
        "pkg.beta_log",
        "pkg.alpha_retry",
        "pkg.beta_retry",
    ]
