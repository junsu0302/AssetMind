"""모든 구체 데이터 적재기(Loader)의 공통 생명주기와 예외 규약을 강제하는 추상 클래스."""

from abc import ABC, abstractmethod

from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import ExtractedDTO, TransformedDTO
from src.common.log import LogManager
from src.exceptions import AriaError, LoaderError


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractLoader(ABC):
    """데이터 적재기(Loader) 템플릿 메서드를 제공하는 최상위 추상 클래스.

    Attributes:
        _logger (logging.Logger): 구현체별 격리된 로거 인스턴스.
    """

    def __init__(self) -> None:
        """AbstractLoader 인스턴스를 초기화한다."""
        # 1. 구현체 클래스명 기준 로거 바인딩 (설정 직접 로딩 배제)
        self._logger = LogManager.get_logger(self.__class__.__name__)

    @log_decorator()
    def load(self, dto: ExtractedDTO | TransformedDTO) -> bool:
        """DTO 무결성 검증 후 물리 적재를 실행한다.

        Args:
            dto (ExtractedDTO | TransformedDTO): 적재할 데이터와 메타데이터가 포함된 전송 객체.

        Returns:
            bool: 물리적 적재 성공 여부.

        Raises:
            LoaderValidationError: DTO 사전 무결성 검증 실패 시.
            LoaderError: 하위 적재 엔진 예외 발생 시.
        """
        loader_name = self.__class__.__name__

        try:
            # 1. 사전 검증 훅 실행 후 하위 구현체 물리 적재 위임
            self._validate_dto(dto)
            return self._apply_load(dto)
        except AriaError:
            raise
        except Exception as exc:
            raise LoaderError(
                message=f"[{loader_name}] 데이터 적재 중 예기치 않은 오류가 발생했습니다.",
                details={"loader": loader_name, "raw_error": str(exc)},
                original_exception=exc,
                should_retry=False,
            ) from exc

    @abstractmethod
    def _validate_dto(self, dto: ExtractedDTO | TransformedDTO) -> None:
        """적재 전 DTO의 페이로드 및 메타데이터 무결성을 검증한다."""

    @abstractmethod
    def _apply_load(self, dto: ExtractedDTO | TransformedDTO) -> bool:
        """대상 물리 스토리지에 실제 데이터 적재를 수행한다."""
