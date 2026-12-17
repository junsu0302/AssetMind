"""ETL 파이프라인 단계 간 도메인 데이터 전송 객체(DTO) 및 수집 모드 정규화 함수를 정의한다."""

from dataclasses import dataclass, field
from typing import Any

# ==============================================================================
# Constants & Configuration
# ==============================================================================
EXTRACT_MODE_TODAY: str = "TODAY"  # 일별 증분 수집 모드 상수
EXTRACT_MODE_LEGACY: str = "LEGACY"  # 전체 과거 이력 수집 모드 상수
EXTRACT_MODE_RANGE: str = "RANGE"  # 지정 기간 구간 백필 수집 모드 상수
VALID_EXTRACT_MODES: frozenset[str] = frozenset(  # 허용된 데이터 수집 모드 집합
    {EXTRACT_MODE_TODAY, EXTRACT_MODE_LEGACY, EXTRACT_MODE_RANGE}
)


# ==============================================================================
# Public API Classes
# ==============================================================================
@dataclass
class RequestDTO:
    """수집기(Extractor)에 전달되는 요청 정보."""

    job_id: str  # 실행할 작업 ID
    params: dict[str, Any] = field(default_factory=dict)  # 실행 파라미터(기간, 종목코드 등)


@dataclass
class ExtractedDTO:
    """수집(Extract) 단계 결과 원본 데이터 전송 객체."""

    data: Any = None  # 수집된 원본 데이터(JSON, list, dict 등)
    meta: dict[str, Any] = field(default_factory=dict)  # 수집 메타데이터(공급자, 날짜 등)


@dataclass
class TransformedDTO:
    """변환(Transform) 단계 결과 정제 데이터 전송 객체."""

    data: Any = None  # 정규화 및 전처리가 완료된 데이터
    meta: dict[str, Any] = field(default_factory=dict)  # 변환 메타데이터(스키마, 타임스탬프 등)


@dataclass(frozen=True)
class ResolvedJobSpec:
    """소스 엔드포인트 정책과 카탈로그 행이 결합된 불변 수집·변환 작업 명세.

    Attributes:
        job_id (str): 수집·변환 파이프라인 고유 작업 식별자.
        source_id (str): 소속 외부 API 소스 엔드포인트 식별자.
        provider (str): 외부 데이터 공급자 표준 대문자 식별자(KIS, FRED, ECOS, UPBIT).
        schema_id (str): Silver 정규화에 적용할 스키마 정책 ID.
        path (str): 공급자 API 상대 경로.
        tr_id (str | None): KIS 등 공급자 트랜잭션 ID.
        domain (str | None): 공급자 내 세부 API 도메인 구분자.
        chunk_size (int): 단일 API 요청당 최대 조회 일수/건수 단위.
        base_date (str): LEGACY 전체 백필 기준 시작일 (YYYYMMDD).
        frequency (str): 시계열 수집 주기 표준 코드(D/W/M/Q/S/A).
        params (dict[str, Any]): 고정·카탈로그 바인딩 완료 API 요청 파라미터 맵.
        canonical_key (str): 마스터 카탈로그 정규 자산 식별자(symbol/series_id).
        asset_class (str): 소속 표준 자산군(macro/market/commodity/crypto/equity/derivatives).
        schedule_group (str): 소속 배치 스케줄 시장 그룹(asia/global/crypto).
        lookback_fetch_days (int): TODAY 증분 수집 시 발표 지연·수정을 포괄하는 룩백 일수.
        instrument_type (str | None): 동일 자산군 내 세부 상품 구분자(예: "index", "fx", "etf").
        release_lag_days (int): 공식 발표·공표 지연 보정 일수(available_at_kst 산출 기준, 기본값 0).
        chunk_overlap_days (int): 청크 좌측 오버랩 일수(기본값 0).
    """

    job_id: str  # 고유 수집·변환 작업 식별자
    source_id: str  # 소속 소스 엔드포인트 ID
    provider: str  # 외부 데이터 공급자 식별자
    schema_id: str  # Silver 정규화 스키마 ID
    path: str  # API 상대 경로
    tr_id: str | None  # 공급자 트랜잭션 ID
    domain: str | None  # 공급자 세부 도메인 구분자
    chunk_size: int  # 단일 요청 최대 조회 단위
    base_date: str  # 백필 기준 시작일 (YYYYMMDD)
    frequency: str = "D"  # 시계열 수집 주기 표준 코드
    params: dict[str, Any] = field(default_factory=dict)  # 바인딩 완료 API 쿼리 파라미터
    canonical_key: str = ""  # 도메인 마스터 정규 자산 키
    asset_class: str = ""  # 소속 표준 자산군
    schedule_group: str = ""  # 소속 배치 스케줄 그룹
    lookback_fetch_days: int = 2  # TODAY 모드 증분 룩백 일수
    instrument_type: str | None = None  # 동일 자산군 내 세부 상품 구분자(예: index, fx, etf)
    release_lag_days: int = 0  # 공식 발표·공표 지연 보정 일수(available_at_kst 산출용)
    chunk_overlap_days: int = 0  # 청크 좌측 오버랩 일수


# ==============================================================================
# Public API Functions
# ==============================================================================
def normalize_extract_mode(raw_mode: Any) -> str:
    """수집 모드를 대문자로 정규화하고 허용 집합(VALID_EXTRACT_MODES)을 검증한다.

    Args:
        raw_mode (Any): 원본 수집 모드 입력값(예: "today", "LEGACY").

    Returns:
        str: 앞뒤 공백이 제거되고 대문자로 정규화된 유효 수집 모드.

    Raises:
        ValueError: 문자열이 아니거나 공백 문자열이거나 허용되지 않은 수집 모드인 경우.
    """
    # 1. 비어 있지 않은 문자열 여부 검증
    if not isinstance(raw_mode, str) or not raw_mode.strip():
        raise ValueError(f"EXTRACT_MODE는 비어 있지 않은 문자열이어야 합니다: {raw_mode!r}")

    # 2. 대문자 정규화 및 허용 수집 모드 집합 검증
    normalized = raw_mode.strip().upper()
    if normalized not in VALID_EXTRACT_MODES:
        raise ValueError(
            f"지원하지 않는 EXTRACT_MODE입니다: {normalized!r} (허용: {sorted(VALID_EXTRACT_MODES)})"
        )
    return normalized
