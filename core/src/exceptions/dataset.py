"""오프라인 데이터셋(Dataset) 도메인 예외를 정의한다."""

from src.exceptions.base import AriaError


# ==============================================================================
# Public API Classes
# ==============================================================================
class DatasetError(AriaError):
    """데이터셋 분할·샘플링·감사 단계 최상위 예외."""


class DatasetSplitExecutionError(DatasetError):
    """시계열 데이터셋 분할 및 Purged Gap 격리 실행 중 발생하는 예외."""

    def __init__(
        self,
        message: str,
        split_mode: str = "train_test",
        forecast_horizon: int = 20,
        original_exception: Exception | None = None,
    ) -> None:
        """DatasetSplitExecutionError 인스턴스를 초기화한다.

        Args:
            message (str): 에러 상세 메시지.
            split_mode (str, optional): 설정된 데이터셋 분할 모드.
            forecast_horizon (int, optional): 설정된 예측 기간 및 Purged Gap(거래일).
            original_exception (Exception | None, optional): 원본 예외.
        """
        # 1. 분할 모드 및 예측 기간 문맥 기록
        details = {
            "split_mode": split_mode,
            "forecast_horizon": forecast_horizon,
        }
        super().__init__(
            message=message,
            details=details,
            original_exception=original_exception,
            should_retry=False,
        )
