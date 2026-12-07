"""피처 엔지니어링(Feature) 도메인 예외를 정의한다."""

from src.exceptions.base import AriaError, cause_type_details


# ==============================================================================
# Public API Classes
# ==============================================================================
class FeatureError(AriaError):
    """피처 엔지니어링 및 정상성 변환 단계 최상위 예외."""


class FeatureInitializationError(FeatureError):
    """FeatureFactory 파라미터 바인딩·태스크 객체 초기화 실패 예외."""

    def __init__(
        self,
        message: str,
        task_name: str | None = None,
        original_exception: Exception | None = None,
    ) -> None:
        """FeatureInitializationError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            task_name (str | None, optional): 초기화에 실패한 피처 태스크명.
            original_exception (Exception | None, optional): 원본 예외.
        """
        # 1. 실패 태스크명 문맥 기록
        details = {"task_name": task_name} if task_name else {}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class RequiredColumnNotFoundError(FeatureError):
    """피처 산출에 필요한 필수 입력 컬럼 누락 예외."""

    def __init__(
        self,
        message: str,
        missing_columns: list[str],
        task_name: str | None = None,
    ) -> None:
        """RequiredColumnNotFoundError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            missing_columns (list[str]): 누락된 필수 컬럼명 목록.
            task_name (str | None, optional): 컬럼 누락이 감지된 피처 태스크명.
        """
        # 1. 누락 컬럼 목록과 태스크명 기록
        details = {
            "missing_columns": missing_columns,
            "task_name": task_name or "UnknownTask",
        }
        super().__init__(message=message, details=details, should_retry=False)


class FeatureCalculationExecutionError(FeatureError):
    """피처 태스크 수리·통계 연산 실행 중 발생하는 예외."""

    def __init__(
        self,
        message: str,
        feature_name: str,
        task_name: str,
        original_exception: Exception | None = None,
    ) -> None:
        """FeatureCalculationExecutionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            feature_name (str): 산출 실패 피처 컬럼명.
            task_name (str): 연산 수행 피처 태스크명.
            original_exception (Exception | None, optional): 원본 수치 연산 예외.
        """
        # 1. 실패 피처명·태스크명 문맥 기록
        details = {"feature_name": feature_name, "task_name": task_name}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class TargetGenerationError(FeatureError):
    """학습용 예측 타겟(Label) 산출 및 shift 연산 실패 예외."""

    def __init__(
        self,
        message: str,
        target_horizon: int = 20,
        original_exception: Exception | None = None,
    ) -> None:
        """TargetGenerationError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            target_horizon (int, optional): 설정된 타겟 예측 기간(거래일).
            original_exception (Exception | None, optional): 원본 예외.
        """
        # 1. 타겟 예측 기간 문맥 기록
        details = {"target_horizon": target_horizon}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class FeatureServiceError(FeatureError):
    """FeatureService 오케스트레이션 실행 실패 예외."""

    def __init__(
        self,
        message: str,
        original_exception: Exception | None = None,
    ) -> None:
        """FeatureServiceError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            original_exception (Exception | None, optional): 근본 원인이 된 원본 예외.
        """
        # 1. 원본 예외 유형 문맥 기록
        super().__init__(
            message=message,
            details=cause_type_details(original_exception),
            original_exception=original_exception,
            should_retry=False,
        )
