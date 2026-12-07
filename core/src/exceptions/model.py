"""모델링·학습·아티팩트(Model) 도메인 예외를 정의한다."""

from typing import Any

from src.exceptions.base import AriaError


# ==============================================================================
# Public API Classes
# ==============================================================================
class ModelError(AriaError):
    """모델 학습·추론·아티팩트 관리 단계 최상위 예외."""


class ModelNotFittedError(ModelError):
    """학습(fit)되지 않은 모델로 추론·평가·XAI 연산을 시도할 때 발생하는 예외."""

    def __init__(
        self,
        message: str,
        model_name: str | None = None,
        operation_type: str | None = None,
    ) -> None:
        """ModelNotFittedError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            model_name (str | None, optional): 호출된 모델 컴포넌트명.
            operation_type (str | None, optional): 시도된 연산명(예: predict, evaluate).
        """
        # 1. 지정된 모델·연산 문맥 선별 기록
        details: dict[str, Any] = {}
        if model_name:
            details["model_name"] = model_name
        if operation_type:
            details["operation_type"] = operation_type
        super().__init__(message=message, details=details, should_retry=False)


class ModelTrainingExecutionError(ModelError):
    """모델 학습(fit) 또는 튜닝 중 수리적 발산·연산 실패 시 발생하는 예외."""

    def __init__(
        self,
        message: str,
        model_name: str,
        hyperparameters: dict[str, Any] | None = None,
        original_exception: Exception | None = None,
    ) -> None:
        """ModelTrainingExecutionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            model_name (str): 학습 중이던 모델 컴포넌트명.
            hyperparameters (dict[str, Any] | None, optional): 주입된 하이퍼파라미터 설정.
            original_exception (Exception | None, optional): 원본 학습 라이브러리 예외.
        """
        # 1. 모델명 및 하이퍼파라미터 문맥 기록
        details = {"model_name": model_name, "hyperparameters": hyperparameters or {}}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )


class ModelArtifactError(ModelError):
    """모델 아티팩트 저장(save) 또는 복원(load) 중 발생하는 I/O 예외."""

    def __init__(
        self,
        message: str,
        artifact_path: str,
        operation_type: str,
        original_exception: Exception | None = None,
    ) -> None:
        """ModelArtifactError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            artifact_path (str): 아티팩트 저장·복원 대상 물리 경로.
            operation_type (str): 수행 중이던 I/O 유형('save' 또는 'load').
            original_exception (Exception | None, optional): 원본 직렬화·파일 I/O 예외.
        """
        # 1. 아티팩트 경로 및 I/O 작업 유형 기록
        details = {"artifact_path": artifact_path, "operation_type": operation_type}
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )
