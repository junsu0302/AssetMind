"""데이터 파이프라인 도메인 예외(extractor · loader · reader · transformer · builder · preprocessor) 단위 테스트."""

import json

from src.exceptions import (
    AriaError,
    AuthError,
    BuilderDataMismatchError,
    BuilderError,
    DataReadStreamError,
    EmptyInputDataError,
    ExtractorError,
    HttpError,
    ImputationExecutionError,
    LoaderError,
    LoaderValidationError,
    NetworkConnectionError,
    OutlierDiagnosisExecutionError,
    OutlierRefinementExecutionError,
    PreprocessorError,
    PreprocessorFactoryError,
    PreprocessorServiceError,
    RateLimitError,
    ReaderError,
    ReaderInitializationError,
    ReaderServiceError,
    S3UploadError,
    TransformerError,
    TransformerInitializationError,
    ZstdCompressionError,
)


def test_http_error_body_truncation_exact_boundaries() -> None:
    # 준비 (Arrange) — None, 빈 문자열, 정확히 상한 길이, 상한+1 길이 응답 본문
    exact_limit_body = "x" * HttpError.MAX_BODY_LOG_LENGTH
    over_limit_body = "y" * (HttpError.MAX_BODY_LOG_LENGTH + 1)

    # 실행 (Act)
    none_err = HttpError("none body", status_code=500, response_body=None)
    empty_str_err = HttpError("empty str", status_code=500, response_body="")
    exact_err = HttpError("exact body", status_code=400, response_body=exact_limit_body)
    truncated_err = HttpError(
        "long body",
        status_code=502,
        response_body=over_limit_body,
        should_retry=True,
    )

    # 검증 (Assert)
    assert none_err.details == {"status_code": 500, "response_body_preview": "Empty"}
    assert empty_str_err.details == {"status_code": 500, "response_body_preview": "Empty"}
    assert none_err.should_retry is False
    assert exact_err.details["response_body_preview"] == exact_limit_body
    assert truncated_err.details["response_body_preview"] == (
        ("y" * HttpError.MAX_BODY_LOG_LENGTH) + "...(truncated)"
    )
    assert truncated_err.should_retry is True


def test_conditional_branch_exceptions_handle_none_zero_and_empty_string_boundaries() -> None:
    # 준비 (Arrange) — 조건 분기를 가진 파이프라인 도메인 예외 경계값 입력
    cause = TimeoutError("dns timeout")

    # 실행 (Act)
    net_with_url = NetworkConnectionError("timeout", url="https://api.example.com", original_exception=cause)
    net_empty_url = NetworkConnectionError("timeout", url="")
    rate_none = RateLimitError(retry_after=None)
    rate_zero = RateLimitError(retry_after=0.0)
    rate_default = RateLimitError()
    reader_empty_strings = ReaderServiceError("empty", source_layer="", invalid_path="")
    reader_minimal = ReaderServiceError("minimal")

    # 검증 (Assert)
    assert net_with_url.details == {"url": "https://api.example.com"}
    assert net_with_url.original_exception is cause
    assert net_empty_url.details == {}

    assert rate_none.retry_after is None and "retry_after" not in rate_none.details
    assert rate_zero.retry_after == 0.0 and rate_zero.details["retry_after"] == 0.0
    assert rate_default.retry_after == 60 and rate_default.details["status_code"] == 429

    assert reader_empty_strings.details == {"source_layer": "", "invalid_path": ""}
    assert reader_minimal.details == {}


def test_transient_vs_deterministic_retry_contract_and_hierarchy_across_pipeline_domains() -> None:
    # 준비 (Arrange) — 일시적 장애(should_retry=True) vs 결정적 오류(should_retry=False) 파이프라인 예외 계층
    cause = OSError("root cause")
    transient_cases: list[tuple[AriaError, type[AriaError]]] = [
        (NetworkConnectionError("net", original_exception=cause), ExtractorError),
        (RateLimitError(retry_after=30), HttpError),
        (S3UploadError("upload", bucket_name="b", s3_key="k", original_exception=cause), LoaderError),
        (DataReadStreamError("stream", source_path="s3://b/k", original_exception=cause), ReaderError),
    ]
    deterministic_cases: list[tuple[AriaError, type[AriaError]]] = [
        (AuthError("unauth", status_code=401), HttpError),
        (TransformerInitializationError("init", original_exception=cause), TransformerError),
        (LoaderValidationError("dto", invalid_fields=["trade_date"]), LoaderError),
        (ZstdCompressionError("zstd", data_size_bytes=128, original_exception=cause), LoaderError),
        (ReaderInitializationError("reader", provider_name="s3", original_exception=cause), ReaderError),
        (ReaderServiceError("svc"), ReaderError),
        (BuilderDataMismatchError("mismatch", df_count=2, job_count=1), BuilderError),
        (EmptyInputDataError("empty"), PreprocessorError),
        (ImputationExecutionError("imp", imputer_type="kalman", target_assets=["kospi"]), PreprocessorError),
        (OutlierDiagnosisExecutionError("diag", strategy_type="iqr", original_exception=cause), PreprocessorError),
        (OutlierRefinementExecutionError("ref", refinement_policy="clip", original_exception=cause), PreprocessorError),
        (PreprocessorFactoryError("pf", original_exception=cause), PreprocessorError),
        (PreprocessorServiceError("ps", original_exception=cause), PreprocessorError),
    ]

    # 실행 (Act) — 모든 파이프라인 예외의 to_dict() JSON 직렬화 및 원인 전파 점검
    serialized_transient = [json.loads(json.dumps(err.to_dict())) for err, _ in transient_cases]
    serialized_deterministic = [json.loads(json.dumps(err.to_dict())) for err, _ in deterministic_cases]

    # 검증 (Assert)
    for (err, parent), payload in zip(transient_cases, serialized_transient, strict=True):
        assert isinstance(err, parent)
        assert err.should_retry is True
        assert payload["error_type"] == type(err).__name__

    for (err, parent), payload in zip(deterministic_cases, serialized_deterministic, strict=True):
        assert isinstance(err, parent)
        assert err.should_retry is False
        assert payload["error_type"] == type(err).__name__

    assert PreprocessorFactoryError("pf", original_exception=cause).details == {
        "original_exception_type": "OSError"
    }
