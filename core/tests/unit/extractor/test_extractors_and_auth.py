"""src.extractor(UPBIT·KIS·FRED·ECOS 수집기, 팩토리, 서비스, 인증 전략) 단위 테스트."""

import asyncio
import copy
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
import pytest

from src.common.decorators.rate_limit_decorator import reset_rate_limit_buckets
from src.common.dtos import RequestDTO, ResolvedJobSpec
from src.common.log import KST_TIMEZONE, LogManager
from src.config.secrets import ECOSSettings, FREDSettings, KISSettings, UPBITSettings
from src.exceptions import (
    ConfigErrorCode,
    ConfigurationError,
    ExtractorError,
    RateLimitError,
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


class _FakeSSMClientError(Exception):
    """botocore 비의존 SSM 클라이언트 오류 응답 더블."""

    def __init__(self, code: str, message: str = "ssm error") -> None:
        super().__init__(f"{code}: {message}")
        self.response = {"Error": {"Code": code, "Message": message}}


class _FakeSSMClient:
    """SSM Parameter Store GetParameter/PutParameter 계약을 재현하는 경량 인메모리 페이크."""

    def __init__(
        self,
        initial: dict[str, str] | None = None,
        *,
        get_error: Exception | None = None,
        put_error: Exception | None = None,
    ) -> None:
        self.store: dict[str, str] = dict(initial or {})
        self.get_error = get_error
        self.put_error = put_error
        self.get_calls: list[dict[str, Any]] = []
        self.put_calls: list[dict[str, Any]] = []

    def get_parameter(self, *, Name: str, WithDecryption: bool = False) -> dict[str, Any]:
        self.get_calls.append({"Name": Name, "WithDecryption": WithDecryption})
        if self.get_error is not None:
            raise self.get_error
        if Name not in self.store:
            raise _FakeSSMClientError("ParameterNotFound", f"{Name} not found")
        return {"Parameter": {"Name": Name, "Value": self.store[Name]}}

    def put_parameter(
        self,
        *,
        Name: str,
        Value: str,
        Type: str,
        Overwrite: bool = False,
    ) -> dict[str, Any]:
        self.put_calls.append(
            {"Name": Name, "Value": Value, "Type": Type, "Overwrite": Overwrite}
        )
        if self.put_error is not None:
            raise self.put_error
        self.store[Name] = Value
        return {"Version": len(self.put_calls)}


class _ListLogHandler(logging.Handler):
    """테스트 중 특정 로거에 기록된 LogRecord를 수집하는 경량 핸들러."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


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


# ==============================================================================
# 5. 청크 좌측 오버랩 · KIS EGW00201 재시도/대칭 병합 · ECOS/FRED 절단·중복 가드
# ==============================================================================
def test_abstract_extractor_applies_left_chunk_overlap_and_rejects_invalid_overlap_days() -> None:
    # 준비 (Arrange) — 2026-05-01~2026-05-25(chunk_size=10, overlap=14): 첫 청크 포함 좌측 14일 확장, 전진은 +1일
    kis_settings = KISSettings(
        KIS_APP_KEY="kis-ak",
        KIS_APP_SECRET="kis-as",
        KIS_BASE_URL="https://kis.example.com",
    )

    def _make_spec(overlap_days: Any) -> ResolvedJobSpec:
        return ResolvedJobSpec(
            job_id="kis_spx_daily",
            source_id="kis_overseas_index",
            provider="KIS",
            schema_id="kis_overseas",
            path="/uapi/overseas-price/v1/quotations/inquire-daily-chartprice",
            tr_id="FHKST03030100",
            domain="overseas-price",
            chunk_size=10,
            chunk_overlap_days=overlap_days,
            base_date="20200101",
            params={"FID_INPUT_DATE_1": "$START_DATE", "FID_INPUT_DATE_2": "$END_DATE"},
        )

    http_client = _RecordingHttpClient(get_response={"rt_cd": "0", "output2": []})
    range_req = RequestDTO(
        job_id="kis_spx_daily",
        params={"EXTRACT_MODE": "RANGE", "START_DATE": "20260501", "END_DATE": "20260525"},
    )

    # 실행 (Act)
    dto = asyncio.run(
        KISExtractor(http_client, _StubAuthStrategy(), kis_settings, _make_spec(14)).extract(range_req)
    )
    with pytest.raises(ExtractorError, match="chunk_overlap_days"):
        asyncio.run(
            KISExtractor(_RecordingHttpClient(), _StubAuthStrategy(), kis_settings, _make_spec(-1)).extract(range_req)
        )
    with pytest.raises(ExtractorError, match="chunk_overlap_days"):
        asyncio.run(
            KISExtractor(_RecordingHttpClient(), _StubAuthStrategy(), kis_settings, _make_spec(True)).extract(range_req)
        )

    # 검증 (Assert)
    assert dto.meta["status"] == "success"
    assert [
        (call["params"]["FID_INPUT_DATE_1"], call["params"]["FID_INPUT_DATE_2"])
        for call in http_client.get_calls
    ] == [
        ("20260417", "20260510"),
        ("20260427", "20260520"),
        ("20260507", "20260525"),
    ]


def test_kis_extractor_retries_business_rate_limit_and_raises_after_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — EGW00201/EGW00202 2회 후 복구, 4회 소진 RateLimitError, 비-한도 코드 무재시도 (sleep 노옵)
    recorded_delays: list[float] = []

    async def _noop_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    kis_settings = KISSettings(
        KIS_APP_KEY="kis-ak",
        KIS_APP_SECRET="kis-as",
        KIS_BASE_URL="https://kis.example.com",
    )
    spec = ResolvedJobSpec(
        job_id="kis_kospi_daily",
        source_id="kis_src",
        provider="KIS",
        schema_id="kis_idx",
        path="/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice",
        tr_id="FHKUP03500100",
        domain="domestic-stock",
        chunk_size=100,
        base_date="20200101",
        params={},
    )
    req = RequestDTO(job_id="kis_kospi_daily", params={"EXECUTION_DATE": "20260515"})
    recover_http = _RecordingHttpClient(
        get_sequence=[
            {"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수 초과"},
            {"rt_cd": "1", "msg_cd": "EGW00202", "msg": "요청 한도 초과"},
            {"rt_cd": "0", "output2": [{"stck_bsop_date": "20260515"}]},
        ]
    )
    exhaust_http = _RecordingHttpClient(
        get_sequence=[{"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수 초과"}] * 4
    )
    non_limit_http = _RecordingHttpClient(
        get_sequence=[{"rt_cd": "1", "msg_cd": "EGW00123", "msg1": "invalid tr"}]
    )

    # 실행 (Act)
    recovered_dto = asyncio.run(KISExtractor(recover_http, _StubAuthStrategy(), kis_settings, spec).extract(req))
    recover_delays = list(recorded_delays)

    recorded_delays.clear()
    reset_rate_limit_buckets("KIS")
    with pytest.raises(RateLimitError) as exc_exhausted:
        asyncio.run(KISExtractor(exhaust_http, _StubAuthStrategy(), kis_settings, spec).extract(req))
    exhaust_delays = list(recorded_delays)

    recorded_delays.clear()
    reset_rate_limit_buckets("KIS")
    with pytest.raises(ExtractorError) as exc_non_limit:
        asyncio.run(KISExtractor(non_limit_http, _StubAuthStrategy(), kis_settings, spec).extract(req))

    # 검증 (Assert)
    assert recovered_dto.meta["status"] == "success"
    assert recovered_dto.data["output2"] == [{"stck_bsop_date": "20260515"}]
    assert len(recover_http.get_calls) == 3
    assert len(recover_delays) == 2 and all(delay >= 1.0 for delay in recover_delays)

    assert "EGW00201" in str(exc_exhausted.value)
    assert exc_exhausted.value.retry_after == pytest.approx(1.0)
    assert len(exhaust_http.get_calls) == 4
    assert len(exhaust_delays) == 3 and all(delay >= 1.0 for delay in exhaust_delays)

    assert type(exc_non_limit.value) is ExtractorError
    assert "invalid tr" in str(exc_non_limit.value)
    assert len(non_limit_http.get_calls) == 1
    assert recorded_delays == []


def test_kis_create_response_merges_output_series_and_blocks_symmetric_key_mixing() -> None:
    # 준비 (Arrange) — FHPTJ04040000 단일 배열 output 병합, 공존·순서 대칭 혼재, 미확정 output2=[] 폴백, 빈 입력
    kis_settings = KISSettings(
        KIS_APP_KEY="kis-ak",
        KIS_APP_SECRET="kis-as",
        KIS_BASE_URL="https://kis.example.com",
    )
    spec = ResolvedJobSpec(
        job_id="kis_flow_daily",
        source_id="kis_flow",
        provider="KIS",
        schema_id="kis_flow",
        path="/uapi/domestic-stock/v1/quotations/inquire-investor",
        tr_id="FHPTJ04040000",
        domain="domestic-stock",
        chunk_size=100,
        base_date="20200101",
        params={},
    )
    extractor = KISExtractor(_RecordingHttpClient(), _StubAuthStrategy(), kis_settings, spec)

    output_chunks: list[dict[str, Any]] = [
        {
            "rt_cd": "0",
            "output1": {"stck_clpr": "0.00"},
            "output": [{}, {"stck_bsop_date": "20260501", "frgn_ntby_qty": "-100"}],
        },
        {"rt_cd": "0", "output": [{"stck_bsop_date": "20260502", "frgn_ntby_qty": "250"}, {}]},
    ]
    output_snapshot = copy.deepcopy(output_chunks)
    promoted_chunks: list[dict[str, Any]] = [
        {"rt_cd": "0", "output": {}},
        {"rt_cd": "0", "output": [{}, {"stck_bsop_date": "20260502"}]},
    ]
    single_coexist_cases = (
        {"rt_cd": "0", "output2": [], "output": None},
        {"rt_cd": "0", "output2": None, "output": {}},
    )
    symmetric_mix_pairs: tuple[tuple[dict[str, Any], dict[str, Any], str], ...] = (
        ({"rt_cd": "0", "output2": []}, {"rt_cd": "0", "output": []}, "시계열 키 불일치"),
        ({"rt_cd": "0", "output2": None}, {"rt_cd": "0", "output": None}, "시계열 키 혼재"),
        ({"rt_cd": "0", "output2": []}, {"rt_cd": "0", "output": {}}, "시계열 키 혼재"),
        ({"rt_cd": "0", "output": {"a": 1}}, {"rt_cd": "0", "output": []}, "비정상 output 혼재"),
    )

    # 실행 (Act)
    merged_output = extractor._create_response(output_chunks, "kis_flow_daily")
    promoted_output = extractor._create_response(promoted_chunks, "kis_flow_daily")
    fallback_dict = extractor._create_response([{"rt_cd": "0", "output": {"a": 1}}], "kis_flow_daily")
    fallback_none = extractor._create_response([{"rt_cd": "0", "output": None}], "kis_flow_daily")
    fallback_absent = extractor._create_response([{"rt_cd": "0"}], "kis_flow_daily")
    empty_dto = extractor._create_response([], "kis_flow_daily")

    # 검증 (Assert)
    assert merged_output.data["output"] == [
        {"stck_bsop_date": "20260501", "frgn_ntby_qty": "-100"},
        {"stck_bsop_date": "20260502", "frgn_ntby_qty": "250"},
    ]
    assert merged_output.data["output1"] == {"stck_clpr": "0.00"}
    assert "output2" not in merged_output.data
    assert output_chunks == output_snapshot  # 입력 원본 청크 리스트 미오염

    assert promoted_output.data["output"] == [{"stck_bsop_date": "20260502"}]
    assert "output2" not in promoted_output.data

    assert fallback_dict.data == {"rt_cd": "0", "output": {"a": 1}, "output2": []}
    assert fallback_none.data == {"rt_cd": "0", "output": None, "output2": []}
    assert fallback_absent.data == {"rt_cd": "0", "output2": []}
    assert empty_dto.data == {} and empty_dto.meta["chunks_merged"] == 0

    for payload in single_coexist_cases:
        with pytest.raises(ExtractorError, match="시계열 키 혼재"):
            extractor._create_response([payload], "kis_flow_daily")
    for first, second, expected_msg in symmetric_mix_pairs:
        for ordered in ([first, second], [second, first]):
            with pytest.raises(ExtractorError, match=expected_msg):
                extractor._create_response(ordered, "kis_flow_daily")
    with pytest.raises(ExtractorError, match="비정상 output 형식"):
        extractor._create_response([{"rt_cd": "0", "output": 123}], "kis_flow_daily")
    with pytest.raises(ExtractorError, match="시세 데이터가 누락"):
        extractor._create_response(
            [{"rt_cd": "0", "output1": {"stck_prpr": "0.00"}, "output": [{}]}],
            "kis_flow_daily",
        )


def test_ecos_extractor_validates_segment_bounds_truncation_and_duplicate_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 2~5 세그먼트 URL 조립, 1/6/빈 세그먼트 차단, list_total_count 절단, 단일 청크 중복 TIME vs 청크 간 허용
    ecos_settings = ECOSSettings(ECOS_API_KEY="ecos-k", ECOS_BASE_URL="https://ecos.example.com")

    def _make_ecos_spec(series_id: str) -> ResolvedJobSpec:
        return ResolvedJobSpec(
            job_id="ecos_multi_seg",
            source_id="ecos_src",
            provider="ECOS",
            schema_id="ecos_series",
            path="/StatisticSearch",
            tr_id=None,
            domain=None,
            chunk_size=100,
            base_date="20260101",
            lookback_fetch_days=1,
            params={"series_id": series_id, "cycle": "D", "start_date": "$START_DATE", "end_date": "$END_DATE"},
        )

    req = RequestDTO(job_id="ecos_multi_seg", params={"EXECUTION_DATE": "20260515"})
    ok_payload = {"StatisticSearch": {"list_total_count": 1, "row": [{"TIME": "20260515", "DATA_VALUE": "1.0"}]}}
    http_two = _RecordingHttpClient(get_response=ok_payload)
    http_five = _RecordingHttpClient(get_response=ok_payload)
    http_invalid = _RecordingHttpClient()
    extractor = ECOSExtractor(_RecordingHttpClient(), ecos_settings, _make_ecos_spec("stat/a"))

    # 실행 (Act) — 1) 세그먼트 URL 조립(기본 상한 100000 포함) 및 잘못된 세그먼트 차단
    asyncio.run(ECOSExtractor(http_two, ecos_settings, _make_ecos_spec("stat/a")).extract(req))
    asyncio.run(ECOSExtractor(http_five, ecos_settings, _make_ecos_spec("stat/a/b/c/d")).extract(req))
    for bad_series in ("only_stat", "stat/a/b/c/d/e", "stat/"):
        with pytest.raises(ExtractorError):
            asyncio.run(ECOSExtractor(http_invalid, ecos_settings, _make_ecos_spec(bad_series)).extract(req))

    # 2) 청크 간 중복 TIME 허용 + 중첩 INFO-200 · row=None · 비-dict/빈 TIME 행 경계
    cross_chunk_dto = extractor._create_response(
        [
            {"StatisticSearch": {"RESULT": {"CODE": "INFO-200", "MESSAGE": "데이터 없음"}}},
            {"StatisticSearch": {"list_total_count": 0, "row": None}},
            {
                "StatisticSearch": {
                    "list_total_count": 4,
                    "row": ["non-dict", {"TIME": ""}, {"TIME": "   "}, {"TIME": "20260515", "DATA_VALUE": "1.0"}],
                }
            },
            {
                "StatisticSearch": {
                    "RESULT": {"CODE": "INFO-000", "MESSAGE": "정상"},
                    "list_total_count": 1,
                    "row": [{"TIME": "20260515", "DATA_VALUE": "1.0"}],
                }
            },
        ],
        "ecos_multi_seg",
    )

    # 3) 단일 요청 상한(ECOS_MAX_ROWS_PER_REQUEST) 경계는 소형 상수로 축소해 == 통과 및 > 차단(len(row) 동일) 검증
    monkeypatch.setattr("src.extractor.providers.ecos_extractor.ECOS_MAX_ROWS_PER_REQUEST", 2)
    at_limit_dto = extractor._create_response(
        [
            {
                "StatisticSearch": {
                    "list_total_count": 2,
                    "row": [{"TIME": "20260514", "DATA_VALUE": "1"}, {"TIME": "20260515", "DATA_VALUE": "2"}],
                }
            }
        ],
        "ecos_multi_seg",
    )
    bool_count_dto = extractor._create_response(
        [{"StatisticSearch": {"list_total_count": True, "row": []}}],
        "ecos_multi_seg",
    )

    # 검증 (Assert)
    assert http_two.get_calls[0]["url"].endswith("/json/kr/1/100000/stat/D/20260515/20260515/a")
    assert http_five.get_calls[0]["url"].endswith("/json/kr/1/100000/stat/D/20260515/20260515/a/b/c/d")
    assert http_invalid.get_calls == []
    assert cross_chunk_dto.data["StatisticSearch"]["list_total_count"] == 5
    assert cross_chunk_dto.data["StatisticSearch"]["row"] == [
        "non-dict",
        {"TIME": ""},
        {"TIME": "   "},
        {"TIME": "20260515", "DATA_VALUE": "1.0"},
        {"TIME": "20260515", "DATA_VALUE": "1.0"},
    ]
    assert at_limit_dto.data["StatisticSearch"]["list_total_count"] == 2
    assert bool_count_dto.data["StatisticSearch"] == {"list_total_count": 0, "row": []}

    with pytest.raises(ExtractorError, match="응답 절단"):
        extractor._create_response(
            [{"StatisticSearch": {"list_total_count": 2, "row": [{"TIME": "20260515"}]}}],
            "ecos_multi_seg",
        )
    with pytest.raises(ExtractorError, match="응답 절단"):
        extractor._create_response(
            [
                {
                    "StatisticSearch": {
                        "list_total_count": 3,
                        "row": [{"TIME": "20260513"}, {"TIME": "20260514"}, {"TIME": "20260515"}],
                    }
                }
            ],
            "ecos_multi_seg",
        )
    with pytest.raises(ExtractorError, match="중복 TIME"):
        extractor._create_response(
            [
                {
                    "StatisticSearch": {
                        "list_total_count": 2,
                        "row": [{"TIME": "20260515", "DATA_VALUE": "1"}, {"TIME": " 20260515 ", "DATA_VALUE": "2"}],
                    }
                }
            ],
            "ecos_multi_seg",
        )


def test_fred_create_response_guards_truncation_and_handles_limit_zero_and_bool_metadata() -> None:
    # 준비 (Arrange) — offset+len < count 차단, == 통과, limit=0·bool count/limit 무시, bool offset=0 폴백
    fred_settings = FREDSettings(FRED_API_KEY="fred-k", FRED_BASE_URL="https://api.stlouisfed.org")
    spec = ResolvedJobSpec(
        job_id="fred_dgs10",
        source_id="fred_daily",
        provider="FRED",
        schema_id="fred_series",
        path="/fred/series/observations",
        tr_id=None,
        domain=None,
        chunk_size=100,
        base_date="20260501",
        params={"series_id": "DGS10"},
    )
    extractor = FREDExtractor(_RecordingHttpClient(), fred_settings, spec)
    two_obs = [{"date": "2026-05-01", "value": "4.1"}, {"date": "2026-05-02", "value": "4.2"}]

    # 실행 (Act)
    exact_dto = extractor._create_response(
        [{"offset": 2, "limit": 5, "count": 4, "observations": two_obs}],
        "fred_dgs10",
    )
    zero_limit_dto = extractor._create_response(
        [{"offset": 0, "limit": 0, "count": 10, "observations": two_obs[:1]}],
        "fred_dgs10",
    )
    bool_count_dto = extractor._create_response(
        [{"limit": 10, "count": True, "observations": []}],
        "fred_dgs10",
    )
    bool_limit_dto = extractor._create_response(
        [{"offset": 0, "limit": True, "count": 10, "observations": []}],
        "fred_dgs10",
    )

    # 검증 (Assert)
    assert exact_dto.data["count"] == 2 and exact_dto.data["observations"] == two_obs
    assert zero_limit_dto.data["count"] == 1
    assert bool_count_dto.data["count"] == 0 and bool_count_dto.data["observations"] == []
    assert bool_limit_dto.data["count"] == 0 and bool_limit_dto.data["observations"] == []

    with pytest.raises(ExtractorError, match="응답 절단"):
        extractor._create_response(
            [{"offset": 2, "limit": 5, "count": 5, "observations": two_obs}],
            "fred_dgs10",
        )
    with pytest.raises(ExtractorError, match="응답 절단"):
        extractor._create_response(
            [{"offset": True, "limit": 10, "count": 1, "observations": []}],
            "fred_dgs10",
        )


# ==============================================================================
# 6. Phase A 보강: KISAuthStrategy SSM 공유 캐시 & UPBIT 키리스 공개 시세 조회
# ==============================================================================
def test_kis_auth_ssm_cache_miss_publishes_secure_string_and_shares_across_instances(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — SSM ParameterNotFound 초기 상태, 분리된 로컬 cache_dir 2개, KISAuth 경고 수집
    param_name = "/assetmind/dev/kis/token"
    kis_settings = KISSettings(
        KIS_APP_KEY="ssm-kis-ak",
        KIS_APP_SECRET="ssm-kis-as",
        KIS_BASE_URL="https://kis.example.com",
        KIS_TOKEN_CACHE_SSM_PARAM=param_name,
        AWS_REGION="ap-northeast-2",
    )
    fake_ssm = _FakeSSMClient()
    future_kst = (datetime.now(KST_TIMEZONE) + timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S")
    http_issuer = _RecordingHttpClient(
        post_response={
            "access_token": "kis-ssm-token-001",
            "access_token_token_expired": future_kst,
        }
    )
    http_consumer = _RecordingHttpClient(post_response={"access_token": "should-not-be-called"})
    http_local_mirror = _RecordingHttpClient(post_response={"access_token": "should-not-be-called"})

    auth_issuer = KISAuthStrategy(
        kis_settings=kis_settings,
        cache_dir=tmp_path / "node_a",
        ssm_client=fake_ssm,
    )
    auth_consumer = KISAuthStrategy(
        kis_settings=kis_settings,
        cache_dir=tmp_path / "node_b",
        ssm_client=fake_ssm,
    )
    # 동일 node_b 로컬 파일 캐시만 사용해 SSM 미러링 결과를 확인 (SSM 비활성화)
    auth_local_mirror = KISAuthStrategy(
        kis_settings=kis_settings,
        cache_dir=tmp_path / "node_b",
        ssm_parameter_name="   ",
    )

    kis_logger = LogManager.get_logger("KISAuth")
    log_handler = _ListLogHandler()
    kis_logger.addHandler(log_handler)
    try:
        # 실행 (Act) — 1) ParameterNotFound 정상 미스→외부 발급·SSM 저장  2) 타 노드 SSM 히트→메모리·파일 미러링
        tok_issued = asyncio.run(auth_issuer.get_token(http_issuer))
        tok_from_ssm = asyncio.run(auth_consumer.get_token(http_consumer))
        tok_from_memory = asyncio.run(auth_consumer.get_token(http_consumer))
        tok_from_mirrored_file = asyncio.run(auth_local_mirror.get_token(http_local_mirror))
    finally:
        kis_logger.removeHandler(log_handler)

    # 검증 (Assert)
    assert tok_issued == "Bearer kis-ssm-token-001"
    assert tok_from_ssm == "Bearer kis-ssm-token-001"
    assert tok_from_memory == "Bearer kis-ssm-token-001"
    assert tok_from_mirrored_file == "Bearer kis-ssm-token-001"

    assert len(http_issuer.post_calls) == 1
    assert http_consumer.post_calls == []
    assert http_local_mirror.post_calls == []

    # ParameterNotFound는 정상 캐시 미스이므로 WARNING 미발생, SecureString/Overwrite 및 account_digest 저장
    warning_records = [r for r in log_handler.records if r.levelno >= logging.WARNING]
    assert warning_records == []
    assert fake_ssm.get_calls == [
        {"Name": param_name, "WithDecryption": True},
        {"Name": param_name, "WithDecryption": True},
    ]
    assert len(fake_ssm.put_calls) == 1
    put_call = fake_ssm.put_calls[0]
    assert put_call["Name"] == param_name
    assert put_call["Type"] == "SecureString"
    assert put_call["Overwrite"] is True
    stored_payload = json.loads(put_call["Value"])
    assert stored_payload["access_token"] == "kis-ssm-token-001"
    assert isinstance(stored_payload["account_digest"], str) and len(stored_payload["account_digest"]) == 12
    assert len(list((tmp_path / "node_b").glob(".kis_token_cache_*.json"))) == 1


def test_kis_auth_ssm_cache_ignores_digest_mismatch_missing_digest_and_expiring_token(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — account_digest 누락, 타 계정 digest 불일치, 만료 임박(60분 버퍼 이내) 3가지 무효 SSM 케이스
    param_name = "/assetmind/dev/kis/shared"
    kis_account_a = KISSettings(
        KIS_APP_KEY="account-a-ak",
        KIS_APP_SECRET="account-a-as",
        KIS_BASE_URL="https://kis.example.com",
        KIS_TOKEN_CACHE_SSM_PARAM=param_name,
    )
    kis_account_b = KISSettings(
        KIS_APP_KEY="account-b-ak",
        KIS_APP_SECRET="account-b-as",
        KIS_BASE_URL="https://kis.example.com",
        KIS_TOKEN_CACHE_SSM_PARAM=param_name,
    )
    valid_future_iso = (datetime.now(KST_TIMEZONE) + timedelta(hours=6)).isoformat()
    expiring_soon_iso = (datetime.now(KST_TIMEZONE) + timedelta(minutes=30)).isoformat()

    # 초기 SSM 값: account_digest 누락 페이로드
    fake_ssm = _FakeSSMClient(
        initial={
            param_name: json.dumps(
                {"access_token": "legacy-no-digest", "expires_at": valid_future_iso}
            )
        }
    )
    http_a_missing = _RecordingHttpClient(post_response={"access_token": "tok-a-fresh"})
    http_b_mismatch = _RecordingHttpClient(post_response={"access_token": "tok-b-fresh"})
    http_a_expiring = _RecordingHttpClient(post_response={"access_token": "tok-a-renewed"})

    # 실행 (Act)
    # 1) account_digest 누락 → 무시·재발급·SSM 덮어쓰기(account_a의 digest 확보)
    auth_a_1 = KISAuthStrategy(kis_settings=kis_account_a, cache_dir=tmp_path / "c1", ssm_client=fake_ssm)
    tok_after_missing = asyncio.run(auth_a_1.get_token(http_a_missing))
    digest_a = json.loads(fake_ssm.put_calls[0]["Value"])["account_digest"]

    # 2) account_digest 불일치(account_b가 account_a의 SSM을 조회) → 무시·재발급·SSM 덮어쓰기
    auth_b = KISAuthStrategy(kis_settings=kis_account_b, cache_dir=tmp_path / "c2", ssm_client=fake_ssm)
    tok_after_mismatch = asyncio.run(auth_b.get_token(http_b_mismatch))
    digest_b = json.loads(fake_ssm.put_calls[1]["Value"])["account_digest"]

    # 3) account_digest 일치하지만 만료 임박(30분 잔여 < 60분 버퍼) → 무시·재발급·SSM 덮어쓰기
    fake_ssm.store[param_name] = json.dumps(
        {
            "account_digest": digest_a,
            "access_token": "tok-a-expiring",
            "expires_at": expiring_soon_iso,
        }
    )
    auth_a_2 = KISAuthStrategy(kis_settings=kis_account_a, cache_dir=tmp_path / "c3", ssm_client=fake_ssm)
    tok_after_expiring = asyncio.run(auth_a_2.get_token(http_a_expiring))

    # 검증 (Assert)
    assert tok_after_missing == "Bearer tok-a-fresh"
    assert tok_after_mismatch == "Bearer tok-b-fresh"
    assert tok_after_expiring == "Bearer tok-a-renewed"
    assert len(http_a_missing.post_calls) == 1
    assert len(http_b_mismatch.post_calls) == 1
    assert len(http_a_expiring.post_calls) == 1
    assert digest_a != digest_b
    assert len(fake_ssm.put_calls) == 3
    assert all(call["Type"] == "SecureString" and call["Overwrite"] is True for call in fake_ssm.put_calls)
    latest_stored = json.loads(fake_ssm.store[param_name])
    assert latest_stored["account_digest"] == digest_a
    assert latest_stored["access_token"] == "tok-a-renewed"


def test_kis_auth_ssm_failures_and_corrupted_payload_warn_and_fallback_without_raising(
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — SSM 조회 예외(AccessDenied·일반 예외), 손상 페이로드(비JSON·비객체·빈값), 저장 예외 시나리오
    param_name = "/assetmind/dev/kis/faulty"
    kis_settings = KISSettings(
        KIS_APP_KEY="fault-kis-ak",
        KIS_APP_SECRET="fault-kis-as",
        KIS_BASE_URL="https://kis.example.com",
        KIS_TOKEN_CACHE_SSM_PARAM=param_name,
    )
    ssm_access_denied = _FakeSSMClient(
        get_error=_FakeSSMClientError("AccessDeniedException", "no permission")
    )
    ssm_get_and_put_fail = _FakeSSMClient(
        get_error=RuntimeError("ssm endpoint timeout"),
        put_error=RuntimeError("ssm write denied"),
    )
    corrupted_clients = [
        ("corrupt_json", _FakeSSMClient(initial={param_name: "{not-valid-json"})),
        ("non_dict_json", _FakeSSMClient(initial={param_name: '["not-a-dict"]'})),
        ("empty_value", _FakeSSMClient(initial={param_name: "   "})),
    ]

    kis_logger = LogManager.get_logger("KISAuth")
    log_handler = _ListLogHandler()
    kis_logger.addHandler(log_handler)
    try:
        # 실행 (Act) — 1) AccessDenied 조회 실패→외부 발급 폴백
        http_denied = _RecordingHttpClient(post_response={"access_token": "tok-after-denied"})
        tok_denied = asyncio.run(
            KISAuthStrategy(kis_settings, cache_dir=tmp_path / "denied", ssm_client=ssm_access_denied).get_token(
                http_denied
            )
        )

        # 2) 조회·저장 동시 예외→외부 발급 후 로컬 파일 캐시 유지 및 후속 인스턴스 파일 캐시 폴백
        shared_local_dir = tmp_path / "fallback_local"
        http_rw_fail = _RecordingHttpClient(post_response={"access_token": "tok-local-fallback"})
        tok_rw_fail = asyncio.run(
            KISAuthStrategy(kis_settings, cache_dir=shared_local_dir, ssm_client=ssm_get_and_put_fail).get_token(
                http_rw_fail
            )
        )
        http_file_hit = _RecordingHttpClient(post_response={"access_token": "should-not-call"})
        tok_from_file_after_ssm_fail = asyncio.run(
            KISAuthStrategy(kis_settings, cache_dir=shared_local_dir, ssm_client=ssm_get_and_put_fail).get_token(
                http_file_hit
            )
        )

        # 3) 손상 JSON / 비객체 루트 / 빈 Value → 경고 후 외부 재발급 폴백
        corrupt_tokens: list[str] = []
        for label, bad_ssm in corrupted_clients:
            http_bad = _RecordingHttpClient(post_response={"access_token": f"tok-{label}"})
            corrupt_tokens.append(
                asyncio.run(
                    KISAuthStrategy(kis_settings, cache_dir=tmp_path / label, ssm_client=bad_ssm).get_token(
                        http_bad
                    )
                )
            )
    finally:
        kis_logger.removeHandler(log_handler)

    # 검증 (Assert)
    assert tok_denied == "Bearer tok-after-denied"
    assert tok_rw_fail == "Bearer tok-local-fallback"
    assert tok_from_file_after_ssm_fail == "Bearer tok-local-fallback"
    assert http_file_hit.post_calls == []
    # 후속 인스턴스는 로컬 파일 캐시 히트로 SSM을 재호출하지 않음 (최초 1회 실패 호출만 존재)
    assert len(ssm_get_and_put_fail.get_calls) == 1
    assert len(ssm_get_and_put_fail.put_calls) == 1
    assert corrupt_tokens == [
        "Bearer tok-corrupt_json",
        "Bearer tok-non_dict_json",
        "Bearer tok-empty_value",
    ]

    warning_messages = [r.getMessage() for r in log_handler.records if r.levelno == logging.WARNING]
    assert sum("SSM 캐시 조회 실패" in msg for msg in warning_messages) == 2
    assert sum("SSM 캐시 저장 실패" in msg for msg in warning_messages) == 1
    assert sum("SSM 캐시 파싱 실패" in msg for msg in warning_messages) == 3


def test_upbit_keyless_auth_returns_empty_token_and_extractor_omits_authorization_header() -> None:
    # 준비 (Arrange) — 키리스 UPBITSettings 대조군과 자격증명 설정 UPBITSettings를 실제 UPBITAuthStrategy와 조합
    keyless_settings = UPBITSettings(UPBIT_BASE_URL="https://api.upbit.com")
    auth_settings = UPBITSettings(
        UPBIT_API_KEY="upbit-access-id",
        UPBIT_SECRET_KEY="upbit-hs256-secret-key-32bytes!!",
        UPBIT_BASE_URL="https://api.upbit.com",
    )
    keyless_auth = UPBITAuthStrategy(keyless_settings)
    signed_auth = UPBITAuthStrategy(auth_settings)
    sample_candle = [{"candle_date_time_kst": "2026-05-15T09:00:00", "trade_price": 120000000.0}]
    http_keyless = _RecordingHttpClient(get_response=sample_candle)
    http_signed = _RecordingHttpClient(get_response=sample_candle)
    spec = ResolvedJobSpec(
        job_id="upbit_krw_btc_public",
        source_id="upbit_daily",
        provider="UPBIT",
        schema_id="upbit_candle",
        path="/v1/candles/days",
        tr_id=None,
        domain=None,
        chunk_size=200,
        base_date="20250101",
        lookback_fetch_days=1,
        params={"market": "KRW-BTC", "to": "$END_DATE_UPBIT", "count": "$CHUNK_COUNT"},
    )
    request = RequestDTO(job_id="upbit_krw_btc_public", params={"EXECUTION_DATE": "20260515"})

    # 실행 (Act)
    keyless_token = asyncio.run(keyless_auth.get_token(http_keyless))
    keyless_dto = asyncio.run(
        UPBITExtractor(http_keyless, keyless_auth, keyless_settings, spec).extract(request)
    )
    signed_dto = asyncio.run(
        UPBITExtractor(http_signed, signed_auth, auth_settings, spec).extract(request)
    )

    # 검증 (Assert)
    assert keyless_token == ""
    assert keyless_dto.meta["status"] == "success"
    assert keyless_dto.data == sample_candle
    assert len(http_keyless.get_calls) == 1
    assert http_keyless.get_calls[0]["headers"] == {"accept": "application/json"}

    assert signed_dto.meta["status"] == "success"
    assert len(http_signed.get_calls) == 1
    signed_headers = http_signed.get_calls[0]["headers"]
    assert signed_headers["accept"] == "application/json"
    assert signed_headers["authorization"].startswith("Bearer ")
