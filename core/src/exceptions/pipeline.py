"""데이터 파이프라인(Extractor·Transformer·Loader·Reader·Builder·Preprocessor) 도메인 예외를 정의한다."""

from typing import Any

from src.exceptions.base import AriaError, cause_type_details


# ==============================================================================
# Public API Classes — Extractor
# ==============================================================================
class ExtractorError(AriaError):
    """데이터 수집(Extractor) 단계 최상위 예외."""


class NetworkConnectionError(ExtractorError):
    """DNS 실패·타임아웃 등 물리적 네트워크 연결 예외 (재시도 허용)."""

    def __init__(
        self,
        message: str,
        url: str | None = None,
        original_exception: Exception | None = None,
    ) -> None:
        """NetworkConnectionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            url (str | None, optional): 요청 대상 URL.
            original_exception (Exception | None, optional): 원본 네트워크 예외.
        """
        # 1. URL 문맥 조립 및 재시도 허용 정책 적용
        details = {"url": url} if url else {}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=True,
        )


class HttpError(ExtractorError):
    """외부 API HTTP 4xx/5xx 응답 예외."""

    MAX_BODY_LOG_LENGTH: int = 500  # HTTP 에러 응답 본문 로그 최대 보존 길이

    def __init__(
        self,
        message: str,
        status_code: int,
        response_body: str | None = None,
        should_retry: bool = False,
    ) -> None:
        """HttpError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            status_code (int): HTTP 상태 코드.
            response_body (str | None, optional): 응답 본문(500자 초과 시 자동 축약).
            should_retry (bool, optional): 재시도 허용 여부.
        """
        # 1. 대용량 응답 본문 축약 후 상태 코드와 함께 details 구성
        preview = _truncate_response_body(response_body, self.MAX_BODY_LOG_LENGTH)
        details: dict[str, Any] = {
            "status_code": status_code,
            "response_body_preview": preview,
        }
        super().__init__(message=message, details=details, should_retry=should_retry)


class RateLimitError(HttpError):
    """HTTP 429 Too Many Requests 응답 예외 (재시도 허용)."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: float | None = 60,
    ) -> None:
        """RateLimitError 인스턴스를 초기화한다.

        Args:
            message (str, optional): 에러 상세 메시지.
            retry_after (float | None, optional): 재시도 권장 대기 시간(초).
        """
        # 1. 429 재시도 허용 초기화 및 retry_after 존재 시 문맥 기록
        super().__init__(message=message, status_code=429, should_retry=True)
        self.retry_after: float | None = retry_after
        if retry_after is not None:
            self.details["retry_after"] = retry_after


class AuthError(HttpError):
    """HTTP 401/403 인증·인가 실패 예외 (재시도 불가)."""

    def __init__(self, message: str, status_code: int = 401) -> None:
        """AuthError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            status_code (int, optional): 인증 실패 HTTP 상태 코드 (401 또는 403).
        """
        # 1. 재시도 불가 인증 오류 초기화
        super().__init__(message=message, status_code=status_code, should_retry=False)


# ==============================================================================
# Public API Classes — Transformer
# ==============================================================================
class TransformerError(AriaError):
    """데이터 변환(Transformer) 단계 최상위 예외."""


class TransformerInitializationError(TransformerError):
    """Transformer 지연 초기화·동적 임포트·정책 바인딩 실패 예외."""

    def __init__(
        self,
        message: str,
        original_exception: Exception | None = None,
    ) -> None:
        """TransformerInitializationError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            original_exception (Exception | None, optional): 근본 원인이 된 원본 예외.
        """
        # 1. TransformerError 하위 계층으로 재시도 불가 예외 초기화
        super().__init__(
            message=message,
            original_exception=original_exception,
            should_retry=False,
        )


# ==============================================================================
# Public API Classes — Loader
# ==============================================================================
class LoaderError(AriaError):
    """데이터 적재(Loader) 단계 최상위 예외."""


class LoaderValidationError(LoaderError):
    """적재 전 DTO 필수 필드·스키마 검증 실패 예외."""

    def __init__(
        self,
        message: str,
        invalid_fields: list[str],
        dto_name: str = "ExtractedDTO",
    ) -> None:
        """LoaderValidationError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            invalid_fields (list[str]): 검증에 실패한 필드명 목록.
            dto_name (str, optional): 대상 DTO 클래스명.
        """
        # 1. 검증 실패 필드 목록 및 DTO 명칭 기록
        details = {"invalid_fields": invalid_fields, "dto_name": dto_name}
        super().__init__(message=message, details=details, should_retry=False)


class ZstdCompressionError(LoaderError):
    """Zstd 스트림 압축 처리 실패 예외."""

    def __init__(
        self,
        message: str,
        data_size_bytes: int | None = None,
        original_exception: Exception | None = None,
    ) -> None:
        """ZstdCompressionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            data_size_bytes (int | None, optional): 압축 시도 원본 바이트 크기.
            original_exception (Exception | None, optional): 원본 압축 예외.
        """
        # 1. 원본 크기 문맥과 함께 재시도 불가 예외 초기화
        details = {"data_size_bytes": data_size_bytes}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class S3UploadError(LoaderError):
    """S3 오브젝트 업로드·멀티파트 업로드 실패 예외 (재시도 허용)."""

    def __init__(
        self,
        message: str,
        bucket_name: str,
        s3_key: str,
        upload_id: str | None = None,
        is_multipart: bool = False,
        original_exception: Exception | None = None,
    ) -> None:
        """S3UploadError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            bucket_name (str): 대상 S3 버킷명.
            s3_key (str): 대상 S3 오브젝트 키.
            upload_id (str | None, optional): 멀티파트 업로드 ID.
            is_multipart (bool, optional): 멀티파트 업로드 여부.
            original_exception (Exception | None, optional): boto3 등 원본 예외.
        """
        # 1. S3 적재 문맥 조립 및 재시도 허용 정책 적용
        details: dict[str, Any] = {
            "bucket_name": bucket_name,
            "s3_key": s3_key,
            "upload_id": upload_id,
            "is_multipart": is_multipart,
        }
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=True,
        )


# ==============================================================================
# Public API Classes — Reader
# ==============================================================================
class ReaderError(AriaError):
    """데이터 판독(Reader) 단계 최상위 예외."""


class ReaderInitializationError(ReaderError):
    """Reader 클라이언트 초기화·구성 실패 예외."""

    def __init__(
        self,
        message: str,
        provider_name: str,
        original_exception: Exception | None = None,
    ) -> None:
        """ReaderInitializationError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            provider_name (str): 초기화에 실패한 리더 공급자명.
            original_exception (Exception | None, optional): 원본 예외.
        """
        # 1. 리더 공급자 문맥과 함께 재시도 불가 예외 초기화
        details = {"provider_name": provider_name}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class DataReadStreamError(ReaderError):
    """스트리밍 데이터 판독·압축 해제 중 발생하는 I/O 예외 (재시도 허용)."""

    def __init__(
        self,
        message: str,
        source_path: str,
        chunk_index: int | None = None,
        original_exception: Exception | None = None,
    ) -> None:
        """DataReadStreamError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            source_path (str): 판독 대상 소스 경로.
            chunk_index (int | None, optional): 실패한 청크 인덱스.
            original_exception (Exception | None, optional): 원본 I/O 예외.
        """
        # 1. 스트림 경로·청크 문맥 조립 및 재시도 허용 정책 적용
        details: dict[str, Any] = {"source_path": source_path, "chunk_index": chunk_index}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=True,
        )


class ReaderServiceError(ReaderError):
    """ReaderService 진입점 파라미터 검증·라우팅 실패 예외."""

    def __init__(
        self,
        message: str,
        source_layer: str | None = None,
        invalid_path: str | None = None,
    ) -> None:
        """ReaderServiceError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            source_layer (str | None, optional): 요청된 소스 레이어 식별자.
            invalid_path (str | None, optional): 유효하지 않은 소스 경로.
        """
        # 1. None이 아닌 문맥 키만 선별 기록
        details: dict[str, Any] = {}
        if source_layer is not None:
            details["source_layer"] = source_layer
        if invalid_path is not None:
            details["invalid_path"] = invalid_path
        super().__init__(message=message, details=details, should_retry=False)


# ==============================================================================
# Public API Classes — Builder
# ==============================================================================
class BuilderError(AriaError):
    """와이드 테이블 합성(Builder) 단계 최상위 예외."""


class BuilderDataMismatchError(BuilderError):
    """입력 데이터프레임 수량과 작업 식별자 수량 불일치 예외."""

    def __init__(self, message: str, df_count: int, job_count: int) -> None:
        """BuilderDataMismatchError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            df_count (int): 유입된 데이터프레임 개수.
            job_count (int): 매핑된 작업 ID 개수.
        """
        # 1. 불일치 수량 문맥 기록
        details = {"df_count": df_count, "job_count": job_count}
        super().__init__(message=message, details=details, should_retry=False)


# ==============================================================================
# Public API Classes — Preprocessor
# ==============================================================================
class PreprocessorError(AriaError):
    """Gold 전처리(Preprocessor) 단계 최상위 예외."""


class EmptyInputDataError(PreprocessorError):
    """전처리 입력 데이터프레임이 비어 있을 때 발생하는 예외."""


class ImputationExecutionError(PreprocessorError):
    """결측치 보간 태스크 실행 중 발생하는 예외."""

    def __init__(
        self,
        message: str,
        imputer_type: str,
        target_assets: list[str],
        original_exception: Exception | None = None,
    ) -> None:
        """ImputationExecutionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            imputer_type (str): 장애가 발생한 보간 전략명.
            target_assets (list[str]): 보간 대상 자산 컬럼 목록.
            original_exception (Exception | None, optional): 원본 연산 예외.
        """
        # 1. 보간 전략·대상 자산 문맥 기록
        details = {"imputer_type": imputer_type, "target_assets": target_assets}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class OutlierDiagnosisExecutionError(PreprocessorError):
    """이상치 진단 태스크 실행 중 발생하는 예외."""

    def __init__(
        self,
        message: str,
        strategy_type: str,
        original_exception: Exception | None = None,
    ) -> None:
        """OutlierDiagnosisExecutionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            strategy_type (str): 장애가 발생한 이상치 진단 전략명.
            original_exception (Exception | None, optional): 원본 연산 예외.
        """
        # 1. 진단 전략 문맥 기록
        details = {"strategy_type": strategy_type}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class OutlierRefinementExecutionError(PreprocessorError):
    """이상치 정제 태스크 실행 중 발생하는 예외."""

    def __init__(
        self,
        message: str,
        refinement_policy: str,
        original_exception: Exception | None = None,
    ) -> None:
        """OutlierRefinementExecutionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            refinement_policy (str): 장애가 발생한 이상치 정제 정책명.
            original_exception (Exception | None, optional): 원본 연산 예외.
        """
        # 1. 정제 정책 문맥 기록
        details = {"refinement_policy": refinement_policy}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class PreprocessorFactoryError(PreprocessorError):
    """PreprocessorFactory 태스크 체인 조립 실패 예외."""

    def __init__(
        self,
        message: str,
        original_exception: Exception | None = None,
    ) -> None:
        """PreprocessorFactoryError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            original_exception (Exception | None, optional): 근본 원인이 된 원본 예외.
        """
        # 1. 원본 예외 유형 기록
        super().__init__(
            message=message,
            details=cause_type_details(original_exception),
            original_exception=original_exception,
            should_retry=False,
        )


class PreprocessorServiceError(PreprocessorError):
    """PreprocessorService 오케스트레이션 실행 실패 예외."""

    def __init__(
        self,
        message: str,
        original_exception: Exception | None = None,
    ) -> None:
        """PreprocessorServiceError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            original_exception (Exception | None, optional): 근본 원인이 된 원본 예외.
        """
        # 1. 원본 예외 유형 기록
        super().__init__(
            message=message,
            details=cause_type_details(original_exception),
            original_exception=original_exception,
            should_retry=False,
        )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _truncate_response_body(response_body: str | None, max_length: int) -> str:
    """HTTP 응답 본문을 로그 저장 허용 길이 이내로 축약한다."""
    # 1. 빈 본문 처리
    if not response_body:
        return "Empty"

    # 2. 허용 길이 초과 시 접미사를 붙여 축약
    if len(response_body) > max_length:
        return response_body[:max_length] + "...(truncated)"
    return response_body
