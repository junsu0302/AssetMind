"""한국은행 경제통계시스템(ECOS) Open API 거시·금리 시계열을 수집하는 모듈."""

from typing import Any

from src.common.decorators.rate_limit_decorator import rate_limit
from src.common.dtos import ExtractedDTO, RequestDTO, ResolvedJobSpec
from src.common.interfaces import IHttpClient
from src.config.secrets import ECOSSettings
from src.exceptions import ExtractorError
from src.extractor.providers.abstract_extractor import AbstractExtractor

# ==============================================================================
# Constants & Configuration
# ==============================================================================
ECOS_RESULT_KEY: str = "RESULT"  # ECOS API 상태 블록 키
ECOS_SUCCESS_CODE: str = "INFO-000"  # ECOS API 정상 응답 코드
ECOS_MAX_ROWS_PER_REQUEST: int = 100_000  # ECOS 단일 요청 최대 조회 행 수


# ==============================================================================
# Public API Classes
# ==============================================================================
class ECOSExtractor(AbstractExtractor):
    """주입된 ECOSSettings와 ResolvedJobSpec을 기반으로 동작하는 ECOS API 수집기.

    `series_id`('stat_code/item_code1[/item_code2[/item_code3[/item_code4]]]' 형식)를 파싱해 ECOS Path Variable URL을 조립한다.

    Attributes:
        base_url (str): ECOS API 기본 URL.
        api_key (str): ECOS API 인증 키.
    """

    def __init__(
        self,
        http_client: IHttpClient,
        ecos_settings: ECOSSettings,
        job_spec: ResolvedJobSpec,
    ) -> None:
        """ECOSExtractor 인스턴스를 초기화한다.

        Args:
            http_client (IHttpClient): 비동기 HTTP 클라이언트 어댑터.
            ecos_settings (ECOSSettings): 주입된 ECOS API 시크릿 설정.
            job_spec (ResolvedJobSpec): 주입된 단건 수집 작업 명세.
        """
        # 1. 부모 초기화 및 ECOS 엔드포인트·인증 키 바인딩
        super().__init__(http_client=http_client, job_spec=job_spec)
        self.base_url = ecos_settings.base_url.rstrip("/")
        self.api_key = ecos_settings.api_key.get_secret_value()

    def _validate_request(self, request: RequestDTO) -> None:
        """ECOS 필수 series_id 파싱 가능 여부 및 cycle 파라미터 존재를 검증한다."""
        # 1. 정적·런타임 병합 기준 series_id와 cycle 비공백 확인
        merged = {**self.job_spec.params, **request.params}
        _resolve_ecos_codes(merged, request.job_id)
        if not str(merged.get("cycle") or "").strip():
            raise ExtractorError(
                f"ECOS 필수 파라미터 'cycle'이 누락되었습니다 (job_id={request.job_id})."
            )

    @rate_limit(limit=20, period=1.0, bucket_key="ECOS")
    async def _fetch_raw_data(self, request: RequestDTO) -> Any:
        """ECOS Path Variable 규격 URL을 조립해 비동기 GET 호출을 수행한다."""
        # 1. 청크 병합 완료 파라미터에서 코드·주기를 추출하고 주기별 날짜 포맷으로 변환해 URL 조립
        stat_code, item_code = _resolve_ecos_codes(request.params, request.job_id)
        cycle = str(request.params.get("cycle") or "").strip().upper()
        start_date = _format_ecos_date(str(request.params.get("start_date") or "").strip(), cycle)
        end_date = _format_ecos_date(str(request.params.get("end_date") or "").strip(), cycle)

        base_path = self.job_spec.path.strip("/")
        url = (
            f"{self.base_url}/{base_path}/"
            f"{self.api_key}/json/kr/1/{ECOS_MAX_ROWS_PER_REQUEST}/"
            f"{stat_code}/{cycle}/{start_date}/{end_date}/{item_code}"
        )
        return await self.http_client.get(url)

    def _create_response(self, raw_data_list: list[Any], job_id: str) -> ExtractedDTO:
        """ECOS 청크 응답의 RESULT 코드를 검증하고 row 배열을 병합한다."""
        # 1. 루트 서비스 키 기준 row 병합 후 표준 성공 DTO 반환
        root_key = self.job_spec.path.strip("/").split("/")[0]
        merged_data = _merge_ecos_chunks(raw_data_list, root_key)
        return self._build_success_dto(merged_data, job_id, ECOS_SUCCESS_CODE, len(raw_data_list))


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _format_ecos_date(date_str: str, cycle: str) -> str:
    """8자리 일자 문자열(YYYYMMDD)을 ECOS 통계 주기(D/M/Q/S/A) 규격 날짜로 변환한다."""
    # 1. 이미 주기 포맷으로 전달되었거나 8자리 숫자가 아니면 원형 유지
    if len(date_str) != 8 or not date_str.isdigit():
        return date_str

    year = date_str[:4]
    month = int(date_str[4:6])
    if cycle == "M":
        return date_str[:6]
    if cycle == "Q":
        return f"{year}Q{(month - 1) // 3 + 1}"
    if cycle == "S":
        return f"{year}S{1 if month <= 6 else 2}"
    if cycle == "A":
        return year
    return date_str


def _resolve_ecos_codes(params: dict[str, Any], job_id: str) -> tuple[str, str]:
    """ECOS series_id('stat_code/item_code1[/...4]')를 분리해 (stat_code, item_codes_path)를 반환한다."""
    # 1. '/' 분할 후 공백 정리·빈 세그먼트·세그먼트 수(2~5, 항목코드 1~4개) 검증
    series_id = str(params.get("series_id") or "").strip()
    segments = [part.strip() for part in series_id.split("/")]
    if 2 <= len(segments) <= 5 and all(segments):
        return segments[0], "/".join(segments[1:])

    raise ExtractorError(
        f"ECOS 통계 식별자가 누락되었거나 형식이 잘못되었습니다 (job_id={job_id}, series_id={series_id!r})."
    )


def _check_ecos_result(container: dict[str, Any], chunk_index: int, total_chunks: int) -> bool:
    """ECOS RESULT 상태 블록을 검증하고 빈 결과(INFO-200) 스킵 여부를 반환한다."""
    # 1. RESULT 키 존재 시 dict 타입 및 상태 코드 확인
    if ECOS_RESULT_KEY not in container:
        return False
    result_info = container[ECOS_RESULT_KEY]
    if not isinstance(result_info, dict):
        raise ExtractorError(
            f"ECOS API 비정상 {ECOS_RESULT_KEY} 형식 (Chunk {chunk_index}/{total_chunks}): "
            f"dict가 필요합니다. (Type: {type(result_info).__name__})"
        )
    code = result_info.get("CODE")
    msg = result_info.get("MESSAGE")
    if code == "INFO-200":
        return True
    if code != ECOS_SUCCESS_CODE:
        raise ExtractorError(
            f"ECOS API 부분 실패 (Chunk {chunk_index}/{total_chunks}): {msg} (Code: {code})"
        )
    return False


def _validate_ecos_chunk_rows(
    result_body: dict[str, Any],
    current_rows: list[Any],
    chunk_no: int,
    total_chunks: int,
) -> None:
    """단일 ECOS 청크의 침묵 절단(list_total_count 초과) 및 내부 중복 TIME을 차단한다."""
    # 1. list_total_count가 bool 제외 int일 때 수신 건수 또는 단일 요청 상한 초과 여부 검사
    list_total_count = result_body.get("list_total_count")
    if (
        isinstance(list_total_count, int)
        and not isinstance(list_total_count, bool)
        and (list_total_count > len(current_rows) or list_total_count > ECOS_MAX_ROWS_PER_REQUEST)
    ):
        raise ExtractorError(
            f"ECOS API 응답 절단 감지 (Chunk {chunk_no}/{total_chunks}): "
            f"list_total_count={list_total_count}, 수신 row={len(current_rows)}, "
            f"최대 허용={ECOS_MAX_ROWS_PER_REQUEST}"
        )

    # 2. 단일 청크 내부 비공백 TIME 중복 차단 (청크 간 경계 중복은 허용)
    seen_times: set[str] = set()
    for row in current_rows:
        if not isinstance(row, dict):
            continue
        time_key = str(row.get("TIME") or "").strip()
        if not time_key:
            continue
        if time_key in seen_times:
            raise ExtractorError(
                f"ECOS API 단일 청크 내 중복 TIME 감지 (Chunk {chunk_no}/{total_chunks}): "
                f"TIME='{time_key}' (하위 항목코드 누락 여부를 확인하세요.)"
            )
        seen_times.add(time_key)


def _merge_ecos_chunks(raw_data_list: list[Any], root_key: str) -> dict[str, Any]:
    """ECOS 응답 청크에서 INFO-200(데이터 없음)을 안전 처리하고 row 리스트를 결합한다."""
    # 1. 청크 순회 및 RESULT·중첩 컨테이너 타입·절단·중복 검증 후 row 병합
    merged_data: dict[str, Any] | None = None
    total_chunks = len(raw_data_list)

    for idx, raw_data in enumerate(raw_data_list):
        chunk_no = idx + 1
        if not isinstance(raw_data, dict):
            raise ExtractorError(
                f"ECOS API 비정상 응답 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"dict가 필요합니다. (Type: {type(raw_data).__name__})"
            )
        if _check_ecos_result(raw_data, chunk_no, total_chunks):
            continue

        if root_key not in raw_data:
            raise ExtractorError(f"ECOS API 알 수 없는 응답 구조: '{root_key}' 키를 찾을 수 없습니다.")

        result_body = raw_data[root_key]
        if not isinstance(result_body, dict):
            raise ExtractorError(
                f"ECOS API 비정상 본문 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"'{root_key}'는 dict여야 합니다. (Type: {type(result_body).__name__})"
            )
        if _check_ecos_result(result_body, chunk_no, total_chunks):
            continue

        raw_rows = result_body.get("row")
        if raw_rows is None:
            current_rows: list[Any] = []
        elif isinstance(raw_rows, list):
            current_rows = raw_rows
        else:
            raise ExtractorError(
                f"ECOS API 비정상 row 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"list가 필요합니다. (Type: {type(raw_rows).__name__})"
            )

        _validate_ecos_chunk_rows(result_body, current_rows, chunk_no, total_chunks)

        if merged_data is None:
            merged_data = dict(raw_data)
            merged_body = dict(result_body)
            merged_body["row"] = list(current_rows)
            merged_data[root_key] = merged_body
            continue

        if current_rows:
            merged_data[root_key]["row"].extend(current_rows)

    # 2. 모든 청크가 INFO-200일 경우 빈 표준 구조 반환, 아니면 총 건수 보정
    if merged_data is None:
        return {root_key: {"list_total_count": 0, "row": []}}
    merged_data[root_key]["list_total_count"] = len(merged_data[root_key]["row"])
    return merged_data
