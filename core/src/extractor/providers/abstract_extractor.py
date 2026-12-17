"""외부 API 데이터 수집기(Extractor)의 공통 생명주기와 청킹 템플릿을 정의하는 추상 클래스."""

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any

from src.common.dates import parse_compact_date
from src.common.decorators.log_decorator import log_decorator
from src.common.dtos import (
    EXTRACT_MODE_RANGE,
    EXTRACT_MODE_TODAY,
    ExtractedDTO,
    RequestDTO,
    ResolvedJobSpec,
    normalize_extract_mode,
)
from src.common.interfaces import IHttpClient
from src.common.log import KST_TIMEZONE, LogManager
from src.exceptions import ExtractorError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
DATE_FORMAT_COMPACT: str = "%Y%m%d"  # 표준 압축 날짜 문자열 포맷
DATE_FORMAT_DASH: str = "%Y-%m-%d"  # 하이픈 구분 날짜 문자열 포맷
PARAM_EXTRACT_MODE: str = "EXTRACT_MODE"  # 수집 범위 모드 런타임 예약 키
PARAM_EXECUTION_DATE: str = "EXECUTION_DATE"  # 수집 기준일 런타임 예약 키
PARAM_START_DATE: str = "START_DATE"  # 구간 백필(RANGE) 시작일 런타임 예약 키
PARAM_END_DATE: str = "END_DATE"  # 구간 백필(RANGE) 종료일 런타임 예약 키
_RUNTIME_RESERVED_PARAMS: frozenset[str] = frozenset(  # API 쿼리에 직접 전달하지 않는 런타임 예약 키 집합
    {PARAM_EXTRACT_MODE, PARAM_EXECUTION_DATE, PARAM_START_DATE, PARAM_END_DATE}
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class AbstractExtractor(ABC):
    """모든 외부 API 수집기가 상속받는 템플릿 메서드 추상 클래스.

    Attributes:
        http_client (IHttpClient): 비동기 HTTP 통신 어댑터.
        job_spec (ResolvedJobSpec): 주입받은 단일 작업 실행 명세.
        logger (logging.Logger): 구현체별 격리된 로거 인스턴스.
    """

    MAX_CONCURRENT_REQUESTS: int = 5  # 단일 수집기 인스턴스당 최대 동시 요청 수

    def __init__(self, http_client: IHttpClient, job_spec: ResolvedJobSpec) -> None:
        """AbstractExtractor 인스턴스를 초기화한다.

        Args:
            http_client (IHttpClient): 비동기 HTTP 클라이언트 어댑터.
            job_spec (ResolvedJobSpec): 팩토리가 주입한 불변 작업 명세.
        """
        # 1. 필수 의존성 바인딩 및 인스턴스별 동시성 세마포어 초기화
        self.http_client = http_client
        self.job_spec = job_spec
        self.logger = LogManager.get_logger(self.__class__.__name__)
        self._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT_REQUESTS)

    @log_decorator()
    async def extract(self, request: RequestDTO) -> ExtractedDTO:
        """요청 검증, 기간 청킹, 병렬 비동기 수집, 응답 포장을 순차 실행한다.

        Args:
            request (RequestDTO): 실행할 작업 ID와 런타임 파라미터가 담긴 요청 객체.

        Returns:
            ExtractedDTO: 정규화된 원천 데이터와 메타데이터를 포함한 표준 응답 객체.

        Raises:
            ExtractorError: ID 불일치, 파라미터 오류 또는 수집·파싱 중 오류가 발생한 경우.
        """
        # 1. 주입된 작업 명세와의 job_id 일치 여부 검증
        job_id = request.job_id
        if job_id != self.job_spec.job_id:
            raise ExtractorError(
                f"작업 명세 불일치: 요청 job_id='{job_id}', 주입된 명세='{self.job_spec.job_id}'"
            )

        # 2. 구현체별 사전 검증 훅 실행
        self._validate_request(request)

        # 3. chunk_size 기준 날짜 구간 분할 및 매크로 치환
        chunked_params_list = self._prepare_chunked_params(self.job_spec, request.params)

        # 4. 세마포어 제어 하에 분할 청크 병렬 비동기 호출 (부분 실패 시 잔여 청크 즉시 취소·정리)
        async def _bounded_fetch(chunk_req: RequestDTO) -> Any:
            async with self._semaphore:
                return await self._fetch_raw_data(chunk_req)

        tasks = [
            asyncio.create_task(_bounded_fetch(RequestDTO(job_id=job_id, params=chunk_param)))
            for chunk_param in chunked_params_list
        ]
        try:
            raw_data_list = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        # 5. 다중 청크 병합 및 ExtractedDTO 포장
        return self._create_response(raw_data_list, job_id)

    def _resolve_date_range(
        self,
        extract_mode: str,
        target_dt: datetime,
        base_date: str,
        runtime_params: dict[str, Any] | None = None,
    ) -> tuple[datetime, datetime]:
        """수집 모드(TODAY/RANGE/LEGACY)와 기준일에 따라 (시작일, 종료일) 구간을 결정하는 보호 훅 메서드."""
        # 1. TODAY 모드는 target_dt(처리 대상 거래일) 마감 기준 lookback_fetch_days 슬라이딩 윈도우 반환
        if extract_mode == EXTRACT_MODE_TODAY:
            lookback_days = max(1, self.job_spec.lookback_fetch_days)
            return target_dt - timedelta(days=lookback_days - 1), target_dt

        # 2. RANGE 모드는 런타임 START_DATE ~ END_DATE 구간 백필 범위 검증·반환
        if extract_mode == EXTRACT_MODE_RANGE:
            params = runtime_params or {}
            raw_start = params.get(PARAM_START_DATE)
            raw_end = params.get(PARAM_END_DATE)
            try:
                start_dt = datetime.combine(
                    parse_compact_date(raw_start, field_name=PARAM_START_DATE),
                    datetime.min.time(),
                )
                end_dt = datetime.combine(
                    parse_compact_date(raw_end, field_name=PARAM_END_DATE),
                    datetime.min.time(),
                )
            except ValueError as exc:
                raise ExtractorError(
                    f"RANGE 모드는 유효한 8자리 {PARAM_START_DATE}/{PARAM_END_DATE}가 필요합니다: "
                    f"start={raw_start!r}, end={raw_end!r}",
                    original_exception=exc,
                ) from exc
            return start_dt, end_dt

        # 3. LEGACY 모드는 명세의 base_date ~ target_dt 구간 반환
        try:
            base_dt = datetime.combine(
                parse_compact_date(base_date, field_name="base_date"),
                datetime.min.time(),
            )
        except ValueError as exc:
            raise ExtractorError(
                f"유효하지 않은 base_date 포맷입니다 (8자리 YYYYMMDD 필요): {base_date!r}",
                original_exception=exc,
            ) from exc
        return base_dt, target_dt

    def _prepare_chunked_params(
        self,
        job_spec: ResolvedJobSpec,
        runtime_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """실행 모드(TODAY/RANGE/LEGACY), chunk_size, chunk_overlap_days를 반영해 날짜 분할 파라미터 목록을 생성한다."""
        # 1. 수집 모드 허용값 정규화·검증 및 실행 기준일(YYYYMMDD) 파싱
        raw_mode = runtime_params.get(PARAM_EXTRACT_MODE)
        if raw_mode is None or (isinstance(raw_mode, str) and not raw_mode.strip()):
            extract_mode = EXTRACT_MODE_TODAY
        else:
            try:
                extract_mode = normalize_extract_mode(raw_mode)
            except ValueError as exc:
                raise ExtractorError(str(exc), original_exception=exc) from exc

        raw_exec_date = runtime_params.get(PARAM_EXECUTION_DATE)
        if raw_exec_date is None or (isinstance(raw_exec_date, str) and not raw_exec_date.strip()):
            target_date = datetime.now(KST_TIMEZONE).date()
        else:
            try:
                target_date = parse_compact_date(raw_exec_date, field_name=PARAM_EXECUTION_DATE)
            except ValueError as exc:
                raise ExtractorError(
                    f"유효하지 않은 {PARAM_EXECUTION_DATE} 포맷입니다 (8자리 YYYYMMDD 필요): {raw_exec_date!r}",
                    original_exception=exc,
                ) from exc
        target_dt = datetime.combine(target_date, datetime.min.time())

        # 2. 프로바이더별 기간 결정 훅 호출 및 시작일/종료일 역전 검증
        start_dt, end_dt = self._resolve_date_range(
            extract_mode,
            target_dt,
            job_spec.base_date,
            runtime_params=runtime_params,
        )
        if start_dt > end_dt:
            raise ExtractorError(
                f"수집 시작일({start_dt.strftime(DATE_FORMAT_COMPACT)})이 "
                f"종료일({end_dt.strftime(DATE_FORMAT_COMPACT)})보다 늦어 청크를 생성할 수 없습니다."
            )

        # 3. 정적 명세 파라미터에 런타임 오버라이드 병합 (예약어 제외)
        base_params = dict(job_spec.params)
        for key, value in runtime_params.items():
            if key not in _RUNTIME_RESERVED_PARAMS:
                base_params[key] = value

        # 4. chunk_size·chunk_overlap_days 유효성 검증 후 날짜 구간 슬라이싱(첫 청크 포함 좌측 오버랩) 및 매크로 치환
        if (
            isinstance(job_spec.chunk_size, bool)
            or not isinstance(job_spec.chunk_size, int)
            or job_spec.chunk_size < 1
        ):
            raise ExtractorError(
                f"job_spec.chunk_size는 1 이상의 정수여야 합니다: {job_spec.chunk_size!r}"
            )
        overlap_days = job_spec.chunk_overlap_days
        if isinstance(overlap_days, bool) or not isinstance(overlap_days, int) or overlap_days < 0:
            raise ExtractorError(
                f"job_spec.chunk_overlap_days는 0 이상의 정수여야 합니다: {overlap_days!r}"
            )
        chunked_list: list[dict[str, Any]] = []
        current_start = start_dt
        while current_start <= end_dt:
            current_end = min(current_start + timedelta(days=job_spec.chunk_size - 1), end_dt)
            fetch_start = current_start - timedelta(days=overlap_days)
            chunked_list.append(self._replace_macros(base_params, fetch_start, current_end))
            current_start = current_end + timedelta(days=1)

        return chunked_list

    def _replace_macros(
        self,
        params: dict[str, Any],
        start_dt: datetime,
        end_dt: datetime,
    ) -> dict[str, Any]:
        """파라미터 딕셔너리의 표준 날짜 매크로를 YYYYMMDD·YYYY-MM-DD 문자열로 치환한다."""
        # 1. 표준 날짜 포맷 매크로 치환 맵 구성
        macro_map = {
            "$START_DATE": start_dt.strftime(DATE_FORMAT_COMPACT),
            "$END_DATE": end_dt.strftime(DATE_FORMAT_COMPACT),
            "$START_DATE_DASH": start_dt.strftime(DATE_FORMAT_DASH),
            "$END_DATE_DASH": end_dt.strftime(DATE_FORMAT_DASH),
        }
        return {
            key: macro_map.get(value, value) if isinstance(value, str) else value
            for key, value in params.items()
        }

    def _build_success_dto(
        self,
        data: Any,
        job_id: str,
        status_code: str,
        chunks_merged: int,
    ) -> ExtractedDTO:
        """수집 완료된 데이터를 표준 성공 메타데이터와 함께 ExtractedDTO로 포장한다."""
        # 1. 표준 성공 상태('success') 및 수집 추적 메타데이터 결합
        return ExtractedDTO(
            data=data,
            meta={
                "source": self.job_spec.provider.strip().upper(),
                "job_id": job_id,
                "status": "success",
                "status_code": status_code,
                "extracted_at": datetime.now(KST_TIMEZONE).isoformat(),
                "chunks_merged": chunks_merged,
            },
        )

    @abstractmethod
    def _validate_request(self, request: RequestDTO) -> None:
        """수집 요청 및 작업 명세의 공급자·필수 파라미터를 사전 검증한다."""

    @abstractmethod
    async def _fetch_raw_data(self, request: RequestDTO) -> Any:
        """외부 API 비동기 호출을 수행해 원본 응답 페이로드를 반환한다."""

    @abstractmethod
    def _create_response(self, raw_data_list: list[Any], job_id: str) -> ExtractedDTO:
        """청크별 원본 응답을 검증·병합해 표준 ExtractedDTO로 포장한다."""
