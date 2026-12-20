"""업비트(UPBIT) 오픈 API에서 가상자산 일봉 캔들 데이터를 수집하는 모듈."""

from datetime import datetime, timedelta
from typing import Any

from src.common.decorators.rate_limit_decorator import rate_limit
from src.common.dtos import (
    ExtractedDTO,
    RequestDTO,
    ResolvedJobSpec,
)
from src.common.interfaces import IAuthStrategy, IHttpClient
from src.config.secrets import UPBITSettings
from src.exceptions import ExtractorError
from src.extractor.providers.abstract_extractor import AbstractExtractor


# ==============================================================================
# Public API Classes
# ==============================================================================
class UPBITExtractor(AbstractExtractor):
    """주입된 UPBITSettings와 ResolvedJobSpec을 기반으로 동작하는 UPBIT API 수집기.

    Attributes:
        auth_strategy (IAuthStrategy): UPBIT 선택적 JWT 서명 전략.
        base_url (str): UPBIT API 기본 URL.
    """

    def __init__(
        self,
        http_client: IHttpClient,
        auth_strategy: IAuthStrategy,
        upbit_settings: UPBITSettings,
        job_spec: ResolvedJobSpec,
    ) -> None:
        """UPBITExtractor 인스턴스를 초기화한다.

        Args:
            http_client (IHttpClient): 비동기 HTTP 클라이언트 어댑터.
            auth_strategy (IAuthStrategy): UPBIT 선택적 JWT 인증 전략 객체.
            upbit_settings (UPBITSettings): 주입된 UPBIT API 시크릿 설정.
            job_spec (ResolvedJobSpec): 주입된 단건 수집 작업 명세.
        """
        # 1. 부모 초기화 및 UPBIT 인증·엔드포인트 바인딩
        super().__init__(http_client=http_client, job_spec=job_spec)
        self.auth_strategy = auth_strategy
        self.base_url = upbit_settings.base_url.rstrip("/")

    def _validate_request(self, request: RequestDTO) -> None:
        """UPBIT 필수 market 파라미터 비공백 존재를 검증한다."""
        # 1. 정적·런타임 병합 기준 필수 market 파라미터 비공백 확인
        merged = {**self.job_spec.params, **request.params}
        if not str(merged.get("market") or "").strip():
            raise ExtractorError(f"파라미터 누락: 작업 '{request.job_id}'에 비공백 'market'이 필요합니다.")

    @rate_limit(limit=10, period=1.0, bucket_key="UPBIT")
    async def _fetch_raw_data(self, request: RequestDTO) -> Any:
        """선택적 JWT 인증 헤더와 청크 파라미터로 UPBIT API를 비동기 GET 호출한다."""
        # 1. 선택적 JWT 토큰 생성 및 URL·헤더 조립 후 GET 요청 수행
        token = await self.auth_strategy.get_token(self.http_client)
        url = f"{self.base_url}/{self.job_spec.path.lstrip('/')}"
        headers = {"accept": "application/json"}
        if token:
            headers["authorization"] = token
        return await self.http_client.get(url, headers=headers, params=request.params)

    def _create_response(self, raw_data_list: list[Any], job_id: str) -> ExtractedDTO:
        """UPBIT 배열 응답의 비즈니스 에러를 검증하고 단일 리스트로 병합한다."""
        # 1. 배열 청크 병합 후 표준 성공 DTO 반환
        merged_data = _merge_upbit_chunks(raw_data_list)
        return self._build_success_dto(merged_data, job_id, "OK", len(raw_data_list))

    def _replace_macros(
        self,
        params: dict[str, Any],
        start_dt: datetime,
        end_dt: datetime,
    ) -> dict[str, Any]:
        """기본 날짜 매크로 치환에 더해 $END_DATE_UPBIT 및 $CHUNK_COUNT를 치환한다."""
        # 1. 부모 기본 매크로 치환 후 UPBIT 마감 시각(+1일 00:00Z) 및 청크 일수 산출
        replaced = super()._replace_macros(params, start_dt, end_dt)
        upbit_target_utc = (end_dt + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
        chunk_count = min((end_dt - start_dt).days + 1, self.job_spec.chunk_size)

        # 2. 예약 매크로만 치환하고 명시적 정수 오버라이드(예: count=5)는 원형 보존
        result: dict[str, Any] = {}
        for key, value in replaced.items():
            if value == "$END_DATE_UPBIT":
                result[key] = upbit_target_utc
            elif value == "$CHUNK_COUNT":
                result[key] = chunk_count
            else:
                result[key] = value
        return result


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _merge_upbit_chunks(raw_data_list: list[Any]) -> list[Any]:
    """UPBIT 응답 청크에서 error 페이로드를 차단하고 캔들 배열을 하나로 결합한다."""
    # 1. 청크별 error 페이로드 및 list 타입 확인 후 병합
    merged_data: list[Any] = []
    total_chunks = len(raw_data_list)
    for idx, raw_data in enumerate(raw_data_list):
        chunk_no = idx + 1
        if isinstance(raw_data, dict) and "error" in raw_data:
            error_payload = raw_data["error"]
            if isinstance(error_payload, dict):
                error_name = error_payload.get("name", "알 수 없는 오류")
                error_msg = error_payload.get("message", "메시지 없음")
            else:
                error_name = type(error_payload).__name__
                error_msg = str(error_payload)
            raise ExtractorError(
                f"UPBIT API 부분 실패 (Chunk {chunk_no}/{total_chunks}): {error_msg} ({error_name})"
            )
        if not isinstance(raw_data, list):
            raise ExtractorError(
                f"UPBIT API 비정상 응답 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"배열(list)이 필요합니다. (Type: {type(raw_data).__name__})"
            )
        if raw_data:
            merged_data.extend(raw_data)

    return merged_data
