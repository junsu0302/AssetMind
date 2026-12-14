"""src.extractor(UPBIT·KIS·FRED·ECOS 수집기, 팩토리, 서비스, 인증 전략) 단위 테스트."""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

import jwt
import pytest

from src.common.dtos import RequestDTO, ResolvedJobSpec
from src.config.secrets import ECOSSettings, FREDSettings, KISSettings, UPBITSettings
from src.exceptions import (
    ConfigErrorCode,
    ConfigurationError,
    ExtractorError,
)
from src.extractor.adapters.auth import KISAuthStrategy, UPBITAuthStrategy
from src.extractor.extractor_factory import ExtractorFactory
from src.extractor.extractor_service import ExtractorService
from src.extractor.providers.ecos_extractor import ECOSExtractor
from src.extractor.providers.fred_extractor import FREDExtractor
from src.extractor.providers.kis_extractor import KISExtractor
from src.extractor.providers.upbit_extractor import UPBITExtractor


# ==============================================================================
# Shared Lightweight Protocol Doubles (Zero Network I/O)
# ==============================================================================
class _StubAuthStrategy:
    """테스트용 고정 Bearer 토큰 인증 전략."""

    async def get_token(self, http_client: Any) -> str:
        return "Bearer stub-token"


class _RecordingHttpClient:
    """요청 인자를 기록하고 시퀀스 또는 고정 응답을 반환하는 IHttpClient 더블."""

    def __init__(
        self,
        get_response: Any = None,
        post_response: Any = None,
        get_sequence: list[Any] | None = None,
    ) -> None:
        self._get_response = get_response
        self._post_response = post_response
        self._get_sequence = list(get_sequence) if get_sequence is not None else None
        self.get_calls: list[dict[str, Any]] = []
        self.post_calls: list[dict[str, Any]] = []
        self.closed = False

    async def get(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        self.get_calls.append({"url": url, "headers": headers, "params": params})
        if self._get_sequence is not None:
            return self._get_sequence.pop(0)
        return self._get_response

    async def post(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        self.post_calls.append({"url": url, "headers": headers, "data": data})
        return self._post_response

    async def close(self) -> None:
        self.closed = True


# ==============================================================================
# 1. AbstractExtractor (TODAY · RANGE · LEGACY · lookback_fetch_days · chunk_size 가드)
# ==============================================================================
def test_upbit_extract_supports_today_range_legacy_lookback_and_validation() -> None:
    # 준비 (Arrange) — 기본 lookback_fetch_days=2(D-1 이중 차감 제거), lookback=1, RANGE, LEGACY 및 오류 입력
    upbit_settings = UPBITSettings(
        UPBIT_API_KEY="upbit-ak",
        UPBIT_SECRET_KEY="upbit-sk",
        UPBIT_BASE_URL="https://api.upbit.com",
    )

    def _make_upbit_spec(*, lookback_fetch_days: int = 2, chunk_size: int = 200, market: str | None = "KRW-BTC") -> ResolvedJobSpec:
        params: dict[str, Any] = {"to": "$END_DATE_UPBIT", "count": "$CHUNK_COUNT"}
        if market is not None:
            params["market"] = market
        return ResolvedJobSpec(
            job_id="upbit_krw_btc_daily",
            source_id="upbit_daily",
            provider="UPBIT",
            schema_id="upbit_candle",
            path="/v1/candles/days",
            tr_id=None,
            domain=None,
            chunk_size=chunk_size,
            base_date="20250101",
            lookback_fetch_days=lookback_fetch_days,
            params=params,
        )

    sample_candle = [{"candle_date_time_kst": "2026-05-15T09:00:00"}]
    http_today = _RecordingHttpClient(get_response=sample_candle)
    http_lookback1 = _RecordingHttpClient(get_response=sample_candle)
    http_range = _RecordingHttpClient(get_response=sample_candle)
    http_legacy = _RecordingHttpClient(get_response=sample_candle)
    http_override = _RecordingHttpClient(get_response=sample_candle)

    # 실행 (Act)
    today_dto = asyncio.run(
        UPBITExtractor(http_today, _StubAuthStrategy(), upbit_settings, _make_upbit_spec()).extract(
            RequestDTO(job_id="upbit_krw_btc_daily", params={"EXECUTION_DATE": "20260515", "EXTRACT_MODE": "TODAY"})
        )
    )
    lookback1_dto = asyncio.run(
        UPBITExtractor(http_lookback1, _StubAuthStrategy(), upbit_settings, _make_upbit_spec(lookback_fetch_days=1)).extract(
            RequestDTO(job_id="upbit_krw_btc_daily", params={"EXECUTION_DATE": "20260515", "EXTRACT_MODE": "TODAY"})
        )
    )
    range_dto = asyncio.run(
        UPBITExtractor(http_range, _StubAuthStrategy(), upbit_settings, _make_upbit_spec()).extract(
            RequestDTO(
                job_id="upbit_krw_btc_daily",
                params={"EXTRACT_MODE": "RANGE", "START_DATE": "20260501", "END_DATE": "20260510"},
            )
        )
    )
    legacy_dto = asyncio.run(
        UPBITExtractor(http_legacy, _StubAuthStrategy(), upbit_settings, _make_upbit_spec()).extract(
            RequestDTO(job_id="upbit_krw_btc_daily", params={"EXECUTION_DATE": "20260515", "EXTRACT_MODE": "LEGACY"})
        )
    )
    override_dto = asyncio.run(
        UPBITExtractor(http_override, _StubAuthStrategy(), upbit_settings, _make_upbit_spec()).extract(
            RequestDTO(
                job_id="upbit_krw_btc_daily",
                params={"EXECUTION_DATE": "20260515", "EXTRACT_MODE": "TODAY", "count": 5},
            )
        )
    )

    # 검증 (Assert) — 기준 거래일(20260515) 그대로 마감(to=2026-05-16T00:00:00Z) 및 예약 키 비누출
    expected_legacy_days = (datetime(2026, 5, 15) - datetime(2025, 1, 1)).days + 1
    assert today_dto.meta["status"] == "success"
    assert http_today.get_calls[0]["params"]["count"] == 2
    assert http_today.get_calls[0]["params"]["to"] == "2026-05-16T00:00:00Z"
    assert "EXTRACT_MODE" not in http_today.get_calls[0]["params"]
    assert "EXECUTION_DATE" not in http_today.get_calls[0]["params"]

    assert lookback1_dto.meta["status"] == "success"
    assert http_lookback1.get_calls[0]["params"]["count"] == 1

    assert range_dto.meta["status"] == "success"
    assert http_range.get_calls[0]["params"]["count"] == 10
    assert http_range.get_calls[0]["params"]["to"] == "2026-05-11T00:00:00Z"
    assert "START_DATE" not in http_range.get_calls[0]["params"]

    assert legacy_dto.meta["status"] == "success"
    legacy_counts = [c["params"]["count"] for c in http_legacy.get_calls]
    assert legacy_counts == [200, 200, 100]
    assert sum(legacy_counts) == expected_legacy_days

    assert override_dto.meta["status"] == "success"
    assert http_override.get_calls[0]["params"]["count"] == 5

    # Fail-Fast 가드: RANGE 역전/누락, chunk_size<=0/bool, market 누락, UPBIT error 페이로드
    with pytest.raises(ExtractorError):
        asyncio.run(
            UPBITExtractor(_RecordingHttpClient(), _StubAuthStrategy(), upbit_settings, _make_upbit_spec()).extract(
                RequestDTO(job_id="upbit_krw_btc_daily", params={"EXTRACT_MODE": "RANGE", "START_DATE": "20260510", "END_DATE": "20260501"})
            )
        )
    with pytest.raises(ExtractorError, match="chunk_size"):
        asyncio.run(
            UPBITExtractor(_RecordingHttpClient(), _StubAuthStrategy(), upbit_settings, _make_upbit_spec(chunk_size=0)).extract(
                RequestDTO(job_id="upbit_krw_btc_daily", params={"EXECUTION_DATE": "20260515"})
            )
        )
    with pytest.raises(ExtractorError, match="chunk_size"):
        asyncio.run(
            UPBITExtractor(_RecordingHttpClient(), _StubAuthStrategy(), upbit_settings, _make_upbit_spec(chunk_size=True)).extract(  # type: ignore[arg-type]
                RequestDTO(job_id="upbit_krw_btc_daily", params={"EXECUTION_DATE": "20260515"})
            )
        )
    with pytest.raises(ExtractorError, match="market"):
        asyncio.run(
            UPBITExtractor(_RecordingHttpClient(), _StubAuthStrategy(), upbit_settings, _make_upbit_spec(market=None)).extract(
                RequestDTO(job_id="upbit_krw_btc_daily", params={"EXECUTION_DATE": "20260515"})
            )
        )
    with pytest.raises(ExtractorError):
        asyncio.run(
            UPBITExtractor(
                _RecordingHttpClient(get_response={"error": {"name": "invalid_market", "message": "not found"}}),
                _StubAuthStrategy(),
                upbit_settings,
                _make_upbit_spec(),
            ).extract(RequestDTO(job_id="upbit_krw_btc_daily", params={"EXECUTION_DATE": "20260515"}))
        )


# ==============================================================================
# 2. KIS · FRED · ECOS 공개 extract() 계약 및 에러 분기
# ==============================================================================
def test_kis_extract_blocks_zero_quote_allows_holiday_merges_chunks_and_adjusts_index_code() -> None:
    # 준비 (Arrange) — 국내 업종지수("U") vs 개별주식("J") vs 해외 도메인("overseas-price"), 다중 청크, tr_id 누락
    kis_settings = KISSettings(
        KIS_APP_KEY="kis-ak",
        KIS_APP_SECRET="kis-as",
        KIS_BASE_URL="https://kis.example.com",
    )

    def _make_kis_spec(
        job_id: str,
        mrkt: str,
        iscd: str,
        *,
        tr_id: str | None = "FHKUP03500100",
        domain: str = "domestic-stock",
        chunk_size: int = 100,
    ) -> ResolvedJobSpec:
        return ResolvedJobSpec(
            job_id=job_id,
            source_id="kis_src",
            provider="KIS",
            schema_id="kis_domestic_index",
            path="/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice",
            tr_id=tr_id,
            domain=domain,
            chunk_size=chunk_size,
            base_date="20200101",
            params={"FID_COND_MRKT_DIV_CODE": mrkt, "FID_INPUT_ISCD": iscd},
        )

    index_spec = _make_kis_spec("kis_kospi_daily", "U", "00001")
    kosdaq_spec = _make_kis_spec("kis_kosdaq_daily", "U", "11001")
    equity_spec = _make_kis_spec("kis_samsung_daily", "J", "00593")
    overseas_spec = _make_kis_spec("kis_overseas_daily", "U", "00001", domain="overseas-price")
    multi_spec = _make_kis_spec("kis_kospi_daily", "U", "00001", chunk_size=5)

    zero_quote_http = _RecordingHttpClient(
        get_response={"rt_cd": "0", "output1": {"stck_prpr": "0.00"}, "output2": []}
    )
    api_err_http = _RecordingHttpClient(get_response={"rt_cd": "1", "msg1": "invalid tr"})
    holiday_http = _RecordingHttpClient(
        get_response={"rt_cd": "0", "output1": {"bstp_nmix_prpr": "2650.50"}, "output2": []}
    )
    kosdaq_http = _RecordingHttpClient(
        get_response={"rt_cd": "0", "output1": {"bstp_nmix_prpr": "850.10"}, "output2": []}
    )
    equity_http = _RecordingHttpClient(
        get_response={"rt_cd": "0", "output1": {"stck_prpr": "75000"}, "output2": []}
    )
    overseas_http = _RecordingHttpClient(
        get_response={"rt_cd": "0", "output1": {"ovrs_nmix_prpr": "5200.0"}, "output2": []}
    )
    multi_http = _RecordingHttpClient(
        get_sequence=[
            {"rt_cd": "0", "output1": {"bstp_nmix_prpr": "2500.0"}, "output2": [{"stck_bsop_date": "20260501"}]},
            {"rt_cd": "0", "output1": {"bstp_nmix_prpr": "2600.0"}, "output2": [{"stck_bsop_date": "20260508"}]},
        ]
    )

    req_idx = RequestDTO(job_id="kis_kospi_daily", params={"EXECUTION_DATE": "20260515"})

    # 실행 (Act)
    holiday_dto = asyncio.run(KISExtractor(holiday_http, _StubAuthStrategy(), kis_settings, index_spec).extract(req_idx))
    kosdaq_dto = asyncio.run(
        KISExtractor(kosdaq_http, _StubAuthStrategy(), kis_settings, kosdaq_spec).extract(
            RequestDTO(job_id="kis_kosdaq_daily", params={"EXECUTION_DATE": "20260515"})
        )
    )
    equity_dto = asyncio.run(
        KISExtractor(equity_http, _StubAuthStrategy(), kis_settings, equity_spec).extract(
            RequestDTO(job_id="kis_samsung_daily", params={"EXECUTION_DATE": "20260515"})
        )
    )
    overseas_dto = asyncio.run(
        KISExtractor(overseas_http, _StubAuthStrategy(), kis_settings, overseas_spec).extract(
            RequestDTO(job_id="kis_overseas_daily", params={"EXECUTION_DATE": "20260515"})
        )
    )
    multi_dto = asyncio.run(
        KISExtractor(multi_http, _StubAuthStrategy(), kis_settings, multi_spec).extract(
            RequestDTO(
                job_id="kis_kospi_daily",
                params={"EXTRACT_MODE": "RANGE", "START_DATE": "20260501", "END_DATE": "20260508"},
            )
        )
    )
    with pytest.raises(ExtractorError) as exc_zero:
        asyncio.run(KISExtractor(zero_quote_http, _StubAuthStrategy(), kis_settings, index_spec).extract(req_idx))
    with pytest.raises(ExtractorError) as exc_api:
        asyncio.run(KISExtractor(api_err_http, _StubAuthStrategy(), kis_settings, index_spec).extract(req_idx))
    with pytest.raises(ExtractorError) as exc_tr:
        asyncio.run(
            KISExtractor(
                holiday_http, _StubAuthStrategy(), kis_settings, _make_kis_spec("kis_kospi_daily", "U", "00001", tr_id="   ")
            ).extract(req_idx)
        )

    # 검증 (Assert) — URL·필수 인증 헤더·도메인별 코드 보정 가드·다중 청크 병합·예외 차단
    assert holiday_dto.meta["status"] == "success" and holiday_dto.data["output2"] == []
    assert holiday_http.get_calls[0]["url"] == (
        "https://kis.example.com/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice"
    )
    assert holiday_http.get_calls[0]["headers"] == {
        "content-type": "application/json",
        "authorization": "Bearer stub-token",
        "appkey": "kis-ak",
        "appsecret": "kis-as",
        "tr_id": "FHKUP03500100",
        "custtype": "P",
    }
    assert holiday_http.get_calls[0]["params"]["FID_INPUT_ISCD"] == "0001"
    assert kosdaq_dto.meta["status"] == "success"
    assert kosdaq_http.get_calls[0]["params"]["FID_INPUT_ISCD"] == "1001"
    assert equity_dto.meta["status"] == "success"
    assert equity_http.get_calls[0]["params"]["FID_INPUT_ISCD"] == "00593"
    assert overseas_dto.meta["status"] == "success"
    assert overseas_http.get_calls[0]["params"]["FID_INPUT_ISCD"] == "00001"
    assert multi_dto.data["output1"]["bstp_nmix_prpr"] == "2600.0"
    assert len(multi_dto.data["output2"]) == 2
    assert "시세 데이터가 누락" in str(exc_zero.value)
    assert "invalid tr" in str(exc_api.value)
    assert "tr_id" in str(exc_tr.value)


def test_kis_extract_strips_empty_dict_output2_placeholders_and_guards_zero_quote_and_malformed_chunks() -> None:
    # 준비 (Arrange) — 빈 {} 플레이스홀더 청크 병합, 0.0 시세 방어, 비정상 응답 형식 및 4자리 코드 보존
    kis_settings = KISSettings(
        KIS_APP_KEY="kis-ak",
        KIS_APP_SECRET="kis-as",
        KIS_BASE_URL="https://kis.example.com",
    )
    multi_spec = ResolvedJobSpec(
        job_id="kis_kospi_daily",
        source_id="kis_src",
        provider="KIS",
        schema_id="kis_domestic_index",
        path="/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice",
        tr_id="FHKUP03500100",
        domain="domestic-stock",
        chunk_size=5,
        base_date="20200101",
        params={"FID_COND_MRKT_DIV_CODE": "U", "FID_INPUT_ISCD": "0001"},
    )
    single_spec = ResolvedJobSpec(
        job_id="kis_kospi_daily",
        source_id="kis_src",
        provider="KIS",
        schema_id="kis_domestic_index",
        path="/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice",
        tr_id="FHKUP03500100",
        domain="domestic-stock",
        chunk_size=100,
        base_date="20200101",
        params={"FID_COND_MRKT_DIV_CODE": "U", "FID_INPUT_ISCD": "0001"},
    )
    # 다중 청크: 1청크 output1에 0.0 가격 포함 + output2 유효행 공존(오탐 차단), 2청크 output1={}·output2=[{}]
    multi_placeholder_http = _RecordingHttpClient(
        get_sequence=[
            {
                "rt_cd": "0",
                "output1": {"bstp_nmix_prpr": "2550.0", "stck_clpr": "0.00"},
                "output2": [{}, {"stck_bsop_date": "20260501", "bstp_nmix_prpr": "2550.0"}],
            },
            {
                "rt_cd": "0",
                "output1": {},
                "output2": [{}],
            },
        ]
    )
    # 단일 휴장 청크 output2=[{}] + None/bool/공백/비숫자/비문자열 필드는 0.0 오탐 금지
    holiday_placeholder_http = _RecordingHttpClient(
        get_response={
            "rt_cd": "0",
            "output1": {
                "bstp_nmix_prpr": "2650.50",
                "stck_clpr": None,
                "last": False,
                "clos": "   ",
                "ovrs_nmix_prpr": "N/A",
                "last_price": ["unexpected"],
            },
            "output2": [{}],
        }
    )
    # output2=[{}] 제거 후 output1 수치 0.0 플레이스홀더 차단
    placeholder_zero_quote_http = _RecordingHttpClient(
        get_response={"rt_cd": "0", "output1": {"last": 0}, "output2": [{}]}
    )
    non_dict_chunk_http = _RecordingHttpClient(get_response=["not-a-dict"])
    non_list_output2_http = _RecordingHttpClient(get_response={"rt_cd": "0", "output2": "bad"})

    req_single = RequestDTO(job_id="kis_kospi_daily", params={"EXECUTION_DATE": "20260515"})

    # 실행 (Act)
    merged_dto = asyncio.run(
        KISExtractor(multi_placeholder_http, _StubAuthStrategy(), kis_settings, multi_spec).extract(
            RequestDTO(
                job_id="kis_kospi_daily",
                params={"EXTRACT_MODE": "RANGE", "START_DATE": "20260501", "END_DATE": "20260508"},
            )
        )
    )
    holiday_dto = asyncio.run(
        KISExtractor(holiday_placeholder_http, _StubAuthStrategy(), kis_settings, single_spec).extract(req_single)
    )

    # 검증 (Assert)
    assert multi_placeholder_http.get_calls[0]["params"]["FID_INPUT_ISCD"] == "0001"
    assert merged_dto.data["output1"] == {"bstp_nmix_prpr": "2550.0", "stck_clpr": "0.00"}
    assert merged_dto.data["output2"] == [{"stck_bsop_date": "20260501", "bstp_nmix_prpr": "2550.0"}]
    assert holiday_dto.meta["status"] == "success" and holiday_dto.data["output2"] == []

    with pytest.raises(ExtractorError, match="시세 데이터가 누락"):
        asyncio.run(
            KISExtractor(placeholder_zero_quote_http, _StubAuthStrategy(), kis_settings, single_spec).extract(req_single)
        )
    with pytest.raises(ExtractorError, match="비정상 응답 형식"):
        asyncio.run(
            KISExtractor(non_dict_chunk_http, _StubAuthStrategy(), kis_settings, single_spec).extract(req_single)
        )
    with pytest.raises(ExtractorError, match="비정상 output2 형식"):
        asyncio.run(
            KISExtractor(non_list_output2_http, _StubAuthStrategy(), kis_settings, single_spec).extract(req_single)
        )


def test_fred_extractor_merges_chunks_and_guards_errors() -> None:
    # 준비 (Arrange) — 공개 extract()를 통한 다중 청크 병합 및 오류 페이로드 차단
    fred_settings = FREDSettings(FRED_API_KEY="fred-k", FRED_BASE_URL="https://api.stlouisfed.org")
    spec = ResolvedJobSpec(
        job_id="fred_dgs10",
        source_id="fred_daily",
        provider="FRED",
        schema_id="fred_series",
        path="/fred/series/observations",
        tr_id=None,
        domain=None,
        chunk_size=10,
        base_date="20260501",
        params={"series_id": "DGS10", "observation_start": "$START_DATE", "observation_end": "$END_DATE"},
    )
    ok_http = _RecordingHttpClient(
        get_sequence=[
            {"observations": [{"date": "2026-05-01", "value": "4.1"}]},
            {"observations": [{"date": "2026-05-12", "value": "4.2"}]},
        ]
    )
    err_http = _RecordingHttpClient(get_response={"error_code": 400, "error_message": "bad series"})

    # 실행 (Act)
    merged_dto = asyncio.run(
        FREDExtractor(ok_http, fred_settings, spec).extract(
            RequestDTO(job_id="fred_dgs10", params={"EXECUTION_DATE": "20260515", "EXTRACT_MODE": "LEGACY"})
        )
    )

    # 검증 (Assert)
    assert merged_dto.meta["status"] == "success"
    assert merged_dto.data["count"] == 2
    assert len(merged_dto.data["observations"]) == 2
    with pytest.raises(ExtractorError, match="bad series"):
        asyncio.run(
            FREDExtractor(err_http, fred_settings, spec).extract(
                RequestDTO(job_id="fred_dgs10", params={"EXECUTION_DATE": "20260515"})
            )
        )


def test_ecos_extractor_formats_all_cycles_skips_info200_and_raises_on_error_payload() -> None:
    # 준비 (Arrange) — ECOS 주기 포맷(M/Q/S/A), INFO-200 무데이터 스킵, 에러 코드 차단
    ecos_settings = ECOSSettings(ECOS_API_KEY="ecos-k", ECOS_BASE_URL="https://ecos.example.com")

    def _make_ecos_spec(cycle: str) -> ResolvedJobSpec:
        return ResolvedJobSpec(
            job_id=f"ecos_test_{cycle.lower()}",
            source_id="ecos_src",
            provider="ECOS",
            schema_id="ecos_series",
            path="/StatisticSearch",
            tr_id=None,
            domain=None,
            chunk_size=1000,
            base_date="20260101",
            lookback_fetch_days=1,
            params={"series_id": "722Y001/0101000", "cycle": cycle, "start_date": "$START_DATE", "end_date": "$END_DATE"},
        )

    cycle_clients = {
        cycle: _RecordingHttpClient(
            get_response={"StatisticSearch": {"list_total_count": 1, "row": [{"TIME": "202605", "DATA_VALUE": "3.0"}]}}
        )
        for cycle in ("M", "Q", "S", "A")
    }
    info200_http = _RecordingHttpClient(get_response={"RESULT": {"CODE": "INFO-200", "MESSAGE": "해당하는 데이터가 없습니다."}})
    err_http = _RecordingHttpClient(get_response={"RESULT": {"CODE": "ERROR-300", "MESSAGE": "invalid key"}})

    # 실행 (Act)
    cycle_urls: dict[str, str] = {}
    for cycle, client in cycle_clients.items():
        asyncio.run(
            ECOSExtractor(client, ecos_settings, _make_ecos_spec(cycle)).extract(
                RequestDTO(job_id=f"ecos_test_{cycle.lower()}", params={"EXECUTION_DATE": "20260515"})
            )
        )
        cycle_urls[cycle] = client.get_calls[0]["url"]

    empty_dto = asyncio.run(
        ECOSExtractor(info200_http, ecos_settings, _make_ecos_spec("D")).extract(
            RequestDTO(job_id="ecos_test_d", params={"EXECUTION_DATE": "20260515"})
        )
    )
    with pytest.raises(ExtractorError) as exc_err:
        asyncio.run(
            ECOSExtractor(err_http, ecos_settings, _make_ecos_spec("D")).extract(
                RequestDTO(job_id="ecos_test_d", params={"EXECUTION_DATE": "20260515"})
            )
        )

    # 검증 (Assert)
    assert "/722Y001/M/202605/202605/0101000" in cycle_urls["M"]
    assert "/722Y001/Q/2026Q2/2026Q2/0101000" in cycle_urls["Q"]
    assert "/722Y001/S/2026S1/2026S1/0101000" in cycle_urls["S"]
    assert "/722Y001/A/2026/2026/0101000" in cycle_urls["A"]
    assert empty_dto.data["StatisticSearch"]["row"] == []
    assert "ERROR-300" in str(exc_err.value)


# ==============================================================================
# 3. ExtractorFactory · ExtractorService 생명주기 및 Fail-Fast 검증
# ==============================================================================
def test_extractor_factory_and_service_lifecycle_and_validation() -> None:
    # 준비 (Arrange)
    ecos_spec = ResolvedJobSpec(
        job_id="ecos_rate",
        source_id="ecos_daily",
        provider="ECOS",
        schema_id="ecos_series",
        path="/StatisticSearch",
        tr_id=None,
        domain=None,
        chunk_size=1000,
        base_date="20200101",
        params={"series_id": "722Y001/0101000", "cycle": "D", "start_date": "$START_DATE", "end_date": "$END_DATE"},
    )
    unknown_spec = ResolvedJobSpec(
        job_id="unknown_job",
        source_id="unknown_src",
        provider="UNKNOWN_VENDOR",
        schema_id="s",
        path="/",
        tr_id=None,
        domain=None,
        chunk_size=10,
        base_date="20200101",
        params={},
    )
    ecos_settings = ECOSSettings(ECOS_API_KEY="ek", ECOS_BASE_URL="https://ecos.example.com")
    fake_http = _RecordingHttpClient(
        get_response={"StatisticSearch": {"list_total_count": 1, "row": [{"TIME": "20260515", "DATA_VALUE": "3.25"}]}}
    )
    factory = ExtractorFactory({"ECOS": ecos_settings})

    # 실행 (Act) — 1) 미지원 공급자·시크릿 누락 Fail-Fast  2) 컨텍스트 미진입 RuntimeError  3) 정상 실행
    with pytest.raises(ExtractorError, match="지원하지 않는 제공자"):
        factory.create_extractor(unknown_spec, fake_http)
    with pytest.raises(ConfigurationError) as exc_missing_secret:
        ExtractorService(job_specs={"ecos_rate": ecos_spec}, provider_settings={})

    svc_unentered = ExtractorService(
        job_specs={"ecos_rate": ecos_spec},
        provider_settings={"ECOS": ecos_settings},
    )
    with pytest.raises(RuntimeError):
        asyncio.run(svc_unentered.extract_job("ecos_rate", {"EXECUTION_DATE": "20260515"}))

    async def _run() -> Any:
        async with ExtractorService(
            job_specs={"ecos_rate": ecos_spec},
            provider_settings={"ECOS": ecos_settings},
            http_client=fake_http,
        ) as svc:
            return await svc.extract_job("ecos_rate", {"EXECUTION_DATE": "20260515"})

    dto = asyncio.run(_run())

    # 검증 (Assert)
    assert exc_missing_secret.value.error_code == str(ConfigErrorCode.SECRET_VALIDATION)
    assert dto.meta["status"] == "success"
    assert "722Y001/D/" in fake_http.get_calls[0]["url"]
    assert fake_http.closed is False  # 외부 주입 클라이언트는 서비스가 닫지 않음


# ==============================================================================
# 4. KISAuthStrategy 파일 캐시·배리어 동시성·취소 복구 및 UPBITAuthStrategy JWT
# ==============================================================================
def test_kis_auth_shares_file_cache_with_event_barrier_and_upbit_signs_hs256_jwt(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — asyncio.Event 배리어로 동시 락 경합을 결정론적으로 확정
    kis_settings = KISSettings(
        KIS_APP_KEY="shared-kis-ak",
        KIS_APP_SECRET="shared-kis-as",
        KIS_BASE_URL="https://kis.example.com",
    )
    upbit_settings = UPBITSettings(
        UPBIT_API_KEY="upbit-access-id",
        UPBIT_SECRET_KEY="upbit-hs256-secret-key-32bytes!!",
        UPBIT_BASE_URL="https://api.upbit.com",
    )
    auth_first = KISAuthStrategy(kis_settings=kis_settings, cache_dir=tmp_path)
    auth_second = KISAuthStrategy(kis_settings=kis_settings, cache_dir=tmp_path)
    auth_third = KISAuthStrategy(kis_settings=kis_settings, cache_dir=tmp_path)

    async def _run_concurrent() -> tuple[str, str, str, int]:
        post_started = asyncio.Event()
        release_post = asyncio.Event()
        post_count = 0

        class _BarrierHttpClient(_RecordingHttpClient):
            async def post(self, url: str, headers: Any = None, data: Any = None) -> Any:
                nonlocal post_count
                post_count += 1
                post_started.set()
                await release_post.wait()
                return {"access_token": "kis-shared-token-001"}

        client = _BarrierHttpClient()
        t1 = asyncio.create_task(auth_first.get_token(client))
        await asyncio.wait_for(post_started.wait(), timeout=2.0)
        t2 = asyncio.create_task(auth_second.get_token(client))
        await asyncio.sleep(0)
        release_post.set()
        tok1, tok2 = await asyncio.gather(t1, t2)
        tok3 = await auth_third.get_token(client)
        return tok1, tok2, tok3, post_count

    # 실행 (Act)
    tok1, tok2, tok3, post_count = asyncio.run(_run_concurrent())
    upbit_header = asyncio.run(UPBITAuthStrategy(upbit_settings).get_token(_RecordingHttpClient()))
    decoded = jwt.decode(
        upbit_header.removeprefix("Bearer "),
        upbit_settings.secret_key.get_secret_value(),
        algorithms=["HS256"],
    )

    # 검증 (Assert)
    assert (tok1, tok2, tok3) == (
        "Bearer kis-shared-token-001",
        "Bearer kis-shared-token-001",
        "Bearer kis-shared-token-001",
    )
    assert post_count == 1
    assert len(list(tmp_path.glob(".kis_token_cache_*.json"))) == 1
    assert decoded["access_key"] == "upbit-access-id"
    assert isinstance(decoded["nonce"], str) and len(decoded["nonce"]) > 0


def test_kis_auth_releases_file_lock_on_post_and_lock_wait_cancellation(tmp_path: Path) -> None:
    # 준비 (Arrange) — POST 발급 중 취소 + 파일 락 대기 중 취소 후 후속 인스턴스 정상 발급 검증
    kis_settings = KISSettings(
        KIS_APP_KEY="cancel-kis-ak",
        KIS_APP_SECRET="cancel-kis-as",
        KIS_BASE_URL="https://kis.example.com",
    )

    async def _run_cancellations() -> str:
        started = asyncio.Event()

        class _HangingHttpClient(_RecordingHttpClient):
            async def post(self, url: str, headers: Any = None, data: Any = None) -> Any:
                started.set()
                await asyncio.Event().wait()

        holder = KISAuthStrategy(kis_settings=kis_settings, cache_dir=tmp_path)
        waiter = KISAuthStrategy(kis_settings=kis_settings, cache_dir=tmp_path)
        followup = KISAuthStrategy(kis_settings=kis_settings, cache_dir=tmp_path)

        holder_task = asyncio.create_task(holder.get_token(_HangingHttpClient()))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        waiter_task = asyncio.create_task(waiter.get_token(_RecordingHttpClient()))
        await asyncio.sleep(0.02)
        waiter_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter_task

        holder_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holder_task

        fast_http = _RecordingHttpClient(post_response={"access_token": "kis-recovered-token"})
        return await asyncio.wait_for(followup.get_token(fast_http), timeout=2.0)

    # 실행 (Act)
    recovered_token = asyncio.run(_run_cancellations())

    # 검증 (Assert)
    assert recovered_token == "Bearer kis-recovered-token"
