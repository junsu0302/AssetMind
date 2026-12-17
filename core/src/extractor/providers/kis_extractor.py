"""한국투자증권(KIS) 오픈 API에서 주식·지수·환율·원자재 시세를 수집하는 모듈."""

import math
from typing import Any

from src.common.decorators.rate_limit_decorator import rate_limit
from src.common.decorators.retry_decorator import retry
from src.common.dtos import ExtractedDTO, RequestDTO, ResolvedJobSpec
from src.common.interfaces import IAuthStrategy, IHttpClient
from src.config.secrets import KISSettings
from src.exceptions import ExtractorError, RateLimitError
from src.extractor.providers.abstract_extractor import AbstractExtractor

# ==============================================================================
# Constants & Configuration
# ==============================================================================
KIS_SUCCESS_CODE: str = "0"  # KIS API 정상 응답 rt_cd 값
KIS_SUMMARY_KEY: str = "output1"  # KIS 단건 요약 정보 응답 키
KIS_SERIES_KEY: str = "output2"  # KIS 일별 시계열 배열 응답 키
KIS_ALT_SERIES_KEY: str = "output"  # KIS 단일 배열형 시계열 응답 키(예: FHPTJ04040000)
KIS_RATE_LIMIT_MSG_CODES: frozenset[str] = frozenset(  # KIS 비즈니스 레이트 리밋 응답 코드 집합
    {"EGW00201", "EGW00202"}
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class KISExtractor(AbstractExtractor):
    """주입된 KISSettings와 ResolvedJobSpec을 기반으로 동작하는 KIS API 수집기.

    Attributes:
        auth_strategy (IAuthStrategy): KIS OAuth2 토큰 제공 전략.
        base_url (str): KIS API 기본 엔드포인트 URL.
        app_key (str): KIS API 앱 키.
        app_secret (str): KIS API 앱 시크릿.
    """

    def __init__(
        self,
        http_client: IHttpClient,
        auth_strategy: IAuthStrategy,
        kis_settings: KISSettings,
        job_spec: ResolvedJobSpec,
    ) -> None:
        """KISExtractor 인스턴스를 초기화한다.

        Args:
            http_client (IHttpClient): 비동기 HTTP 클라이언트 어댑터.
            auth_strategy (IAuthStrategy): KIS 인증 토큰 전략 객체.
            kis_settings (KISSettings): 주입된 KIS API 시크릿 설정.
            job_spec (ResolvedJobSpec): 주입된 단건 수집 작업 명세.
        """
        # 1. 부모 초기화 및 KIS 인증·자격증명 바인딩
        super().__init__(http_client=http_client, job_spec=job_spec)
        self.auth_strategy = auth_strategy
        self.base_url = kis_settings.base_url.rstrip("/")
        self.app_key = kis_settings.app_key.get_secret_value()
        self.app_secret = kis_settings.app_secret.get_secret_value()

    def _validate_request(self, request: RequestDTO) -> None:
        """작업 명세의 필수 tr_id 존재를 검증한다."""
        # 1. 필수 tr_id 비공백 확인
        if not (self.job_spec.tr_id and self.job_spec.tr_id.strip()):
            raise ExtractorError(f"설정 오류: '{request.job_id}' 정책에 비공백 'tr_id'가 누락되었습니다.")

    @retry(max_retries=3, base_delay=0.5, backoff_factor=2.0, exceptions=(RateLimitError,))
    @rate_limit(limit=5, period=1.0, bucket_key="KIS")
    async def _fetch_raw_data(self, request: RequestDTO) -> Any:
        """인증 토큰과 요청 파라미터를 조립해 KIS API를 비동기 GET 호출한다."""
        # 1. 인증 토큰 확보 및 URL·헤더 조립
        token = await self.auth_strategy.get_token(self.http_client)
        url = f"{self.base_url}/{self.job_spec.path.lstrip('/')}"
        headers = {
            "content-type": "application/json",
            "authorization": token,
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": (self.job_spec.tr_id or "").strip(),
            "custtype": "P",
        }

        # 2. 국내 업종지수(FID_COND_MRKT_DIV_CODE == "U") 전용 5자리 코드(코스피 0xxxx·코스닥 1xxxx) 4자리 보정
        params = dict(request.params)
        if (
            self.job_spec.domain == "domestic-stock"
            and params.get("FID_COND_MRKT_DIV_CODE") == "U"
            and "FID_INPUT_ISCD" in params
        ):
            iscd = str(params["FID_INPUT_ISCD"]).strip()
            if len(iscd) == 5 and iscd.isdigit():
                params["FID_INPUT_ISCD"] = iscd[1:]

        # 3. API 호출 후 KIS 비즈니스 레이트 리밋 코드(EGW00201/EGW00202) 감지 시 RateLimitError 발생
        response = await self.http_client.get(url, headers=headers, params=params)
        if isinstance(response, dict) and response.get("rt_cd") != KIS_SUCCESS_CODE:
            msg_cd = str(response.get("msg_cd") or "").strip()
            if msg_cd in KIS_RATE_LIMIT_MSG_CODES:
                msg = response.get("msg1", response.get("msg", "요청 한도 초과"))
                raise RateLimitError(
                    f"KIS API 요청 한도 초과: {msg} (msg_cd: {msg_cd})",
                    retry_after=1.0,
                )
        return response

    def _create_response(self, raw_data_list: list[Any], job_id: str) -> ExtractedDTO:
        """KIS 청크 응답들의 비즈니스 에러를 검증하고 단일 ExtractedDTO로 병합한다."""
        # 1. 청크별 rt_cd·시세 누락 검증 및 배열 병합 후 표준 성공 DTO 반환
        merged_data = _merge_kis_chunks(raw_data_list, job_id)
        return self._build_success_dto(merged_data, job_id, KIS_SUCCESS_CODE, len(raw_data_list))


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _is_zero_numeric(value: Any) -> bool:
    """스칼라 또는 숫자 문자열 값이 유한한 0.0인지 판별한다."""
    # 1. 불리언·None은 숫자 0으로 오인하지 않도록 조기 제외
    if value is None or isinstance(value, bool):
        return False

    # 2. 정수·실수 및 숫자 문자열을 float 파싱해 유한 0.0 여부 확인
    if isinstance(value, (int, float)):
        return math.isfinite(value) and value == 0.0
    if isinstance(value, str):
        stripped = value.strip().replace(",", "")
        if not stripped:
            return False
        try:
            parsed = float(stripped)
        except ValueError:
            return False
        return math.isfinite(parsed) and parsed == 0.0
    return False


def _has_zero_quote_placeholder(output1: dict[str, Any]) -> bool:
    """KIS 요약 응답(output1)의 가격 계열 필드에 0.0 플레이스홀더가 포함되어 있는지 판별한다."""
    # 1. 현재가·종가 계열 키(*_prpr, *_clpr, clos, last, last_price) 전수 검사
    for key, value in output1.items():
        if (
            isinstance(key, str)
            and (key.endswith(("_prpr", "_clpr")) or key in {"clos", "last", "last_price"})
            and _is_zero_numeric(value)
        ):
            return True
    return False


def _resolve_kis_series_key(
    raw_data: dict[str, Any],
    chunk_no: int,
    total_chunks: int,
) -> str | None:
    """KIS 응답 딕셔너리의 시계열 키(output2 또는 output)를 판별하고 미확정 시 None을 반환한다."""
    # 1. output2·output 키 존재 시 허용 타입(output2: None|list, output: None|list|dict) 검증
    has_output2 = KIS_SERIES_KEY in raw_data
    if has_output2:
        raw_output2 = raw_data[KIS_SERIES_KEY]
        if raw_output2 is not None and not isinstance(raw_output2, list):
            raise ExtractorError(
                f"KIS API 비정상 {KIS_SERIES_KEY} 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"list가 필요합니다. (Type: {type(raw_output2).__name__})"
            )

    has_output = KIS_ALT_SERIES_KEY in raw_data
    raw_output = raw_data.get(KIS_ALT_SERIES_KEY)
    if raw_output is not None and not isinstance(raw_output, (list, dict)):
        raise ExtractorError(
            f"KIS API 비정상 {KIS_ALT_SERIES_KEY} 형식 (Chunk {chunk_no}/{total_chunks}): "
            f"list 또는 dict가 필요합니다. (Type: {type(raw_output).__name__})"
        )

    # 2. output2와 output 키 동시 공존(None·{} 포함) 차단 후 output2/output(list) 확정, 그 외는 미확정(None)
    if has_output2 and has_output:
        raise ExtractorError(
            f"KIS API 시계열 키 혼재 감지 (Chunk {chunk_no}/{total_chunks}): "
            f"'{KIS_SERIES_KEY}'와 '{KIS_ALT_SERIES_KEY}'가 함께 존재합니다."
        )
    if has_output2:
        return KIS_SERIES_KEY
    if isinstance(raw_output, list):
        return KIS_ALT_SERIES_KEY
    return None


def _merge_kis_chunks(raw_data_list: list[Any], job_id: str) -> dict[str, Any]:
    """KIS 청크 응답을 검증하고 시계열 배열(output2 또는 output)과 최신 요약(output1)을 결합한다."""
    # 1. 청크별 rt_cd·시계열 키 일관성 및 단건 output dict 혼재 여부를 검증하며 시계열 누적
    merged_data: dict[str, Any] = {}
    merged_series: list[Any] = []
    series_key: str | None = None
    has_output_key = False
    has_nonempty_output_dict = False
    total_chunks = len(raw_data_list)

    for idx, raw_data in enumerate(raw_data_list):
        chunk_no = idx + 1
        if not isinstance(raw_data, dict):
            raise ExtractorError(
                f"KIS API 비정상 응답 형식 (Chunk {chunk_no}/{total_chunks}): "
                f"dict가 필요합니다. (Type: {type(raw_data).__name__})"
            )

        rt_cd = raw_data.get("rt_cd", "")
        if rt_cd != KIS_SUCCESS_CODE:
            msg = raw_data.get("msg1", raw_data.get("msg", "알 수 없는 오류"))
            raise ExtractorError(
                f"KIS API 부분 실패 (Chunk {chunk_no}/{total_chunks}): {msg} (Code: {rt_cd})"
            )

        chunk_series_key = _resolve_kis_series_key(raw_data, chunk_no, total_chunks)
        if KIS_ALT_SERIES_KEY in raw_data:
            has_output_key = True
        raw_output = raw_data.get(KIS_ALT_SERIES_KEY)
        if isinstance(raw_output, dict) and raw_output:
            has_nonempty_output_dict = True

        if chunk_series_key is not None and series_key is not None and chunk_series_key != series_key:
            raise ExtractorError(
                f"KIS API 시계열 키 불일치 (Chunk {chunk_no}/{total_chunks}): "
                f"기존 '{series_key}', 신규 '{chunk_series_key}'"
            )
        if chunk_series_key is not None:
            series_key = chunk_series_key
        if has_output_key and series_key == KIS_SERIES_KEY:
            raise ExtractorError(
                f"KIS API 시계열 키 혼재 감지 (Chunk {chunk_no}/{total_chunks}): "
                f"'{KIS_SERIES_KEY}'와 '{KIS_ALT_SERIES_KEY}'가 함께 존재합니다."
            )
        if has_nonempty_output_dict and series_key is not None:
            raise ExtractorError(
                f"KIS API 비정상 {KIS_ALT_SERIES_KEY} 혼재 (Chunk {chunk_no}/{total_chunks}): "
                f"단건 dict 응답과 시계열 '{series_key}'가 함께 존재합니다."
            )

        # 휴장일 빈 딕셔너리 플레이스홀더([{}])를 제거해 다중 청크 혼입 차단
        raw_series = raw_data.get(chunk_series_key) if chunk_series_key is not None else None
        if isinstance(raw_series, list):
            merged_series.extend(
                item for item in raw_series if not (isinstance(item, dict) and not item)
            )

        if idx == 0:
            merged_data = dict(raw_data)
            continue

        # 후속 청크에 유효한 최신 output1 요약 딕셔너리가 있으면 최신 값으로 갱신
        raw_output1 = raw_data.get(KIS_SUMMARY_KEY)
        if isinstance(raw_output1, dict) and raw_output1:
            merged_data[KIS_SUMMARY_KEY] = dict(raw_output1)

    # 2. 루프 종료 후 확정 키(미확정 시 기본 output2)에 누적 시계열을 대입하고 0.0 플레이스홀더 차단
    final_series_key = series_key or KIS_SERIES_KEY
    if raw_data_list:
        merged_data[final_series_key] = merged_series
    merged_output1 = merged_data.get(KIS_SUMMARY_KEY)
    if (
        not merged_data.get(final_series_key)
        and isinstance(merged_output1, dict)
        and _has_zero_quote_placeholder(merged_output1)
    ):
        raise ExtractorError(f"[{job_id}] API 응답은 정상이나 실제 시세 데이터가 누락되었습니다.")

    return merged_data
