"""모든 메달리온 레이어 파이프라인 서비스의 공통 생명주기를 정의하는 추상 클래스."""

from __future__ import annotations

import datetime
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from src.common.dates import parse_compact_date
from src.common.log import KST_TIMEZONE, LogManager
from src.exceptions import ConfigErrorCode, ConfigurationError

if TYPE_CHECKING:
    import pandas as pd

# ==============================================================================
# Constants & Configuration
# ==============================================================================
STATUS_SUCCESS: str = "SUCCESS"  # 정상 종료 상태 코드
STATUS_FAIL_PROCESS: str = "FAIL_PROCESSING"  # 변환·전처리·적재 처리 실패 상태 코드
STATUS_FAIL_LOAD: str = "FAIL_LOAD"  # 적재 단계 실패 상태 코드
STATUS_FAIL_UNKNOWN: str = "FAIL_UNKNOWN"  # 미분류 개별 작업 실패 상태 코드
STATUS_SYSTEM_ERROR: str = "CRITICAL_SYSTEM_ERROR"  # 미정의 시스템 오류 상태 코드
STATUS_EMPTY_JOBS: str = "EMPTY_JOBS"  # 실행 대상 작업 부재 상태 코드
STATUS_EMPTY: str = "EMPTY_DATA"  # 조회 윈도우 내 원천 데이터 부재 상태 코드
COL_TRADE_DATE: str = "trade_date"  # 시계열 병합·파티션 기준 거래일 컬럼명
WEEKDAY_NAMES: tuple[str, ...] = ("월", "화", "수", "목", "금", "토", "일")  # 요일 로깅용 튜플
DEFAULT_DATE_PARTITION_COLS: tuple[str, ...] = ("year", "month", "day")  # 기본 일별 Hive 날짜 파티션 컬럼 목록
MONTHLY_DATE_PARTITION_COLS: tuple[str, ...] = ("year", "month")  # Silver·Gold 공용 월별 Hive 날짜 파티션 컬럼 목록
DATE_PARTITION_FORMATS: dict[str, str] = {  # Hive 날짜 파티션 컬럼명 → strftime 포맷 매핑
    "year": "%Y",
    "month": "%m",
    "day": "%d",
}


# ==============================================================================
# Public API Functions
# ==============================================================================
def parse_execution_date(execution_date: str | None) -> datetime.date:
    """8자리 실행 기준일(YYYYMMDD) 문자열을 검증·파싱해 date 객체로 반환한다.

    Args:
        execution_date (str | None): 8자리 기준일 문자열. None이면 한국 표준시(KST) 오늘 날짜를 반환한다.

    Returns:
        datetime.date: 파싱된 실행 기준일 객체.

    Raises:
        ConfigurationError: 8자리 YYYYMMDD 형식이 아니거나 유효하지 않은 달력 날짜인 경우.
    """
    # 1. None 입력은 KST 당일 기준일 반환
    if execution_date is None:
        return datetime.datetime.now(KST_TIMEZONE).date()

    # 2. 공용 8자리 날짜 파서로 검증·파싱 후 실패 시 INVALID_ENV 설정 예외로 래핑
    try:
        return parse_compact_date(execution_date, field_name="EXECUTION_DATE")
    except ValueError as exc:
        raise ConfigurationError(
            f"유효하지 않은 execution_date 형식입니다 (8자리 YYYYMMDD 필요): {execution_date!r}",
            key_name="execution_date",
            error_code=ConfigErrorCode.INVALID_ENV,
            original_exception=exc,
        ) from exc


def parse_date_range(
    start_date: str | None,
    end_date: str | None,
) -> tuple[datetime.date, datetime.date] | None:
    """구간 백필용 (start_date, end_date) 문자열 쌍을 검증·파싱한다.

    Args:
        start_date (str | None): 시작일 (YYYYMMDD).
        end_date (str | None): 종료일 (YYYYMMDD).

    Returns:
        tuple[datetime.date, datetime.date] | None: 둘 다 None이면 None, 둘 다 유효하면 날짜 쌍.

    Raises:
        ConfigurationError: 한쪽만 지정되었거나, YYYYMMDD 형식이 잘못되었거나, 시작일이 종료일보다 늦은 경우.
    """
    # 1. 둘 다 미지정이면 단건 일배치 모드(None) 반환, 한쪽만 지정 시 차단
    if start_date is None and end_date is None:
        return None
    if start_date is None or end_date is None:
        raise ConfigurationError(
            f"구간 백필은 START_DATE와 END_DATE를 함께 지정해야 합니다 "
            f"(start_date={start_date!r}, end_date={end_date!r}).",
            key_name="START_DATE",
            error_code=ConfigErrorCode.INVALID_ENV,
        )

    # 2. 공용 날짜 파서 검증 및 역전 구간 차단
    start_dt = parse_execution_date(start_date)
    end_dt = parse_execution_date(end_date)
    if start_dt > end_dt:
        raise ConfigurationError(
            f"구간 백필 시작일({start_dt:%Y%m%d})이 종료일({end_dt:%Y%m%d})보다 늦습니다.",
            key_name="START_DATE",
            error_code=ConfigErrorCode.INVALID_ENV,
        )
    return start_dt, end_dt


def attach_date_partitions(
    df: pd.DataFrame,
    trade_date_col: str = COL_TRADE_DATE,
    fallback_date: str | None = None,
    partition_cols: Sequence[str] = DEFAULT_DATE_PARTITION_COLS,
) -> pd.DataFrame:
    """DatetimeIndex 또는 거래일 컬럼에서 지정된 Hive 날짜 파티션 컬럼을 파생 결합한다.

    Args:
        df (pd.DataFrame): 파티션 컬럼을 추가할 대상 데이터프레임.
        trade_date_col (str, optional): 기준 거래일 컬럼명. 기본값 COL_TRADE_DATE.
        fallback_date (str | None, optional): DatetimeIndex와 거래일 컬럼이 모두 없을 때 사용할 기준일 문자열.
        partition_cols (Sequence[str], optional): 생성할 날짜 파티션 컬럼 목록.
            기본값 DEFAULT_DATE_PARTITION_COLS. 비어 있으면 복사본을 그대로 반환한다.

    Returns:
        pd.DataFrame: 요청된 날짜 파티션 컬럼이 추가된 복사본.
    """
    # 1. pandas 지연 임포트 및 요청된 날짜 파티션 컬럼 선별
    import pandas as pd

    partitioned = df.copy()
    target_cols = [col for col in partition_cols if col in DATE_PARTITION_FORMATS]
    if not target_cols:
        return partitioned

    # 2. DatetimeIndex(빈 프레임 포함) → 거래일 컬럼 → fallback_date 순으로 기준 시각 축 결정
    if isinstance(partitioned.index, pd.DatetimeIndex):
        dt_axis: pd.DatetimeIndex | pd.Timestamp = partitioned.index
    elif trade_date_col in partitioned.columns:
        dt_axis = pd.DatetimeIndex(pd.to_datetime(partitioned[trade_date_col]))
    elif fallback_date is not None:
        dt_axis = pd.to_datetime(fallback_date)
    else:
        raise KeyError(f"파티션 파생 기준 컬럼('{trade_date_col}') 또는 DatetimeIndex가 없습니다.")

    # 3. strftime 통일로 요청된 문자열 날짜 파티션 컬럼 부착 (NaT의 "nan" 우회 차단)
    for col in target_cols:
        partitioned[col] = dt_axis.strftime(DATE_PARTITION_FORMATS[col])
    return partitioned


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractPipeline(ABC):
    """Bronze·Silver·Gold 파이프라인의 표준 비동기 실행 계약을 정의하는 추상 클래스.

    Attributes:
        _task_name (str): 실행 대상 워크플로우 식별자.
        _logger (logging.Logger): 파이프라인 구현체별 격리된 로거.
        _start_time (float | None): 비동기 컨텍스트 진입 시각(초).
    """

    def __init__(self, task_name: str) -> None:
        """AbstractPipeline 인스턴스를 초기화한다.

        Args:
            task_name (str): 실행 대상 워크플로우 고유 식별자.
        """
        # 1. 워크플로우 식별자·로거 및 타이머 상태 초기화
        self._task_name = task_name
        self._logger = LogManager.get_logger(self.__class__.__name__)
        self._start_time: float | None = None

    async def __aenter__(self) -> Self:
        """비동기 컨텍스트 진입 시 리소스 할당 및 실행 타이머를 시작한다."""
        # 1. 실행 시작 시각 기록
        self._logger.info(
            f"[{self._task_name}] {self.__class__.__name__} 리소스 할당 프로세스를 시작합니다."
        )
        self._start_time = time.perf_counter()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """비동기 컨텍스트 종료 시 소요 시간을 계산하고 자원을 정리한다."""
        # 1. 경과 시간 산출 및 종료 로깅
        elapsed_time = (
            time.perf_counter() - self._start_time if self._start_time is not None else 0.0
        )
        self._logger.info(
            f"[{self._task_name}] {self.__class__.__name__} 리소스 해제가 완료되었습니다. "
            f"(총 실행 소요 시간: {elapsed_time:.4f}초)"
        )

    @abstractmethod
    async def run_batch(
        self,
        execution_date: str | None = None,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """지정된 실행 기준일 또는 백필 구간으로 레이어 배치 작업을 실행한다.

        Args:
            execution_date (str | None, optional): 데이터 기준일 (YYYYMMDD).
            start_date (str | None, optional): 구간 백필 시작일 (YYYYMMDD).
            end_date (str | None, optional): 구간 백필 종료일 (YYYYMMDD).

        Returns:
            dict[str, Any]: 실행 상태 및 건수 요약 리포트 딕셔너리.
        """
