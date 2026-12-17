"""FRED(Federal Reserve Economic Data) API 거시경제 시계열 데이터를 수집하는 모듈."""

from typing import Any

from src.common.decorators.rate_limit_decorator import rate_limit
from src.common.dtos import ExtractedDTO, RequestDTO, ResolvedJobSpec
from src.common.interfaces import IHttpClient
from src.config.secrets import FREDSettings
from src.exceptions import ExtractorError
from src.extractor.providers.abstract_extractor import AbstractExtractor

# ==============================================================================
# Constants & Configuration
# ==============================================================================
FRED_OBSERVATIONS_KEY: str = "observations"  # FRED 시계열 관측치 배열 루트 키


# ==============================================================================
# Public API Classes
# ==============================================================================
class FREDExtractor(AbstractExtractor):
    """주입된 FREDSettings와 ResolvedJobSpec을 기반으로 동작하는 FRED API 수집기.

    Attributes:
        base_url (str): FRED API 기본 URL.
        api_key (str): FRED API 인증 키.
    """

    def __init__(
        self,
        http_client: IHttpClient,
        fred_settings: FREDSettings,
        job_spec: ResolvedJobSpec,
    ) -> None:
        """FREDExtractor 인스턴스를 초기화한다.

        Args:
            http_client (IHttpClient): 비동기 HTTP 클라이언트 어댑터.
            fred_settings (FREDSettings): 주입된 FRED API 시크릿 설정.
            job_spec (ResolvedJobSpec): 주입된 단건 수집 작업 명세.
        """
        # 1. 부모 초기화 및 FRED 엔드포인트·인증 키 바인딩
        super().__init__(http_client=http_client, job_spec=job_spec)
        self.base_url = fred_settings.base_url.rstrip("/")
        self.api_key = fred_settings.api_key.get_secret_value()

    def _validate_request(self, request: RequestDTO) -> None:
        """FRED 필수 series_id 파라미터 비공백 존재를 검증한다."""
        # 1. 정적·런타임 병합 기준 series_id 비공백 확인
        merged = {**self.job_spec.params, **request.params}
        if not str(merged.get("series_id") or "").strip():
            raise ExtractorError(f"파라미터 누락: 작업 '{request.job_id}'에 비공백 'series_id'가 필요합니다.")

    @rate_limit(limit=2, period=1.0, bucket_key="FRED")
    async def _fetch_raw_data(self, request: RequestDTO) -> Any:
        """청크 파라미터에 인증 키와 JSON 포맷을 결합해 FRED API를 호출한다."""
        # 1. URL 정규화 및 쿼리 파라미터 구성 후 GET 요청 수행
        url = f"{self.base_url}/{self.job_spec.path.lstrip('/')}"
        params = {**request.params, "file_type": "json", "api_key": self.api_key}
        return await self.http_client.get(url, params=params)

    def _create_response(self, raw_data_list: list[Any], job_id: str) -> ExtractedDTO:
        """FRED 청크 응답의 비즈니스 에러를 검증하고 observations 배열을 병합한다."""
        # 1. 청크별 error_message 검사·observations 병합 후 표준 성공 DTO 반환
        merged_data = _merge_fred_chunks(raw_data_list)
        return self._build_success_dto(merged_data, job_id, "200", len(raw_data_list))


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _merge_fred_chunks(raw_data_list: list[Any]) -> dict[str, Any]:
    """FRED 응답 청크에서 error_message·절단 여부를 검증하고 observations 목록을 하나로 합친다."""
    # 1. 빈 청크 목록 조기 방어 후 청크별 오류·observations 스키마 검증 및 병합
    if not raw_data_list:
        return {FRED_OBSERVATIONS_KEY: [], "count": 0}

    merged_data: dict[str, Any] = {}
    total_chunks = len(raw_data_list)

    for idx, raw_data in enumerate(raw_data_list):
        chunk_no = idx + 1
        if not isinstance(raw_data, dict):
            raise ExtractorError(
                f"FRED API 비정상 응답 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"dict가 필요합니다. (Type: {type(raw_data).__name__})"
            )
        if "error_message" in raw_data:
            msg = raw_data.get("error_message")
            code = raw_data.get("error_code", "Unknown")
            raise ExtractorError(
                f"FRED API 부분 실패 (Chunk {chunk_no}/{total_chunks}): {msg} (Code: {code})"
            )

        if FRED_OBSERVATIONS_KEY not in raw_data:
            raise ExtractorError(
                f"FRED API 알 수 없는 응답 구조 (Chunk {chunk_no}/{total_chunks}): "
                f"'{FRED_OBSERVATIONS_KEY}' 키를 찾을 수 없습니다."
            )
        raw_observations = raw_data[FRED_OBSERVATIONS_KEY]
        if raw_observations is None:
            current_observations: list[Any] = []
        elif isinstance(raw_observations, list):
            current_observations = raw_observations
        else:
            raise ExtractorError(
                f"FRED API 비정상 {FRED_OBSERVATIONS_KEY} 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"list가 필요합니다. (Type: {type(raw_observations).__name__})"
            )

        raw_count = raw_data.get("count")
        raw_limit = raw_data.get("limit")
        raw_offset = raw_data.get("offset", 0)
        offset = raw_offset if isinstance(raw_offset, int) and not isinstance(raw_offset, bool) else 0
        if (
            isinstance(raw_count, int)
            and not isinstance(raw_count, bool)
            and isinstance(raw_limit, int)
            and not isinstance(raw_limit, bool)
            and raw_limit > 0
            and offset + len(current_observations) < raw_count
        ):
            raise ExtractorError(
                f"FRED API 응답 절단 감지 (Chunk {chunk_no}/{total_chunks}): "
                f"offset={offset}, 수신={len(current_observations)}, count={raw_count}, limit={raw_limit}"
            )

        if idx == 0:
            merged_data = dict(raw_data)
            merged_data[FRED_OBSERVATIONS_KEY] = list(current_observations)
        elif current_observations:
            merged_data[FRED_OBSERVATIONS_KEY].extend(current_observations)

    merged_data["count"] = len(merged_data[FRED_OBSERVATIONS_KEY])
    return merged_data
