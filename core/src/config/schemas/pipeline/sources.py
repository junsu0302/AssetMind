"""외부 수집 소스(configs/pipeline/sources/*.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Any, Self

from pydantic import Field, model_validator

from src.common.dates import parse_compact_date
from src.config.schemas._validators import validate_non_empty_mapping_keys
from src.config.schemas.base import BaseConfig
from src.config.schemas.pipeline.types import (
    AssetClass,
    Frequency,
    InstrumentType,
    Provider,
    ScheduleGroup,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_VENDOR_FREQUENCY_PARAM_SPECS: dict[Provider, tuple[str, dict[str, Frequency]]] = {  # 공급자별 주기 파라미터명 및 코드→Frequency 매핑
    "ECOS": (
        "cycle",
        {"D": "D", "W": "W", "M": "M", "Q": "Q", "S": "S", "A": "A"},
    ),
    "FRED": (
        "frequency",
        {"d": "D", "w": "W", "m": "M", "q": "Q", "sa": "S", "a": "A"},
    ),
    "KIS": (
        "FID_PERIOD_DIV_CODE",
        {"D": "D", "W": "W", "M": "M", "Y": "A"},
    ),
}


# ==============================================================================
# Public API Classes
# ==============================================================================
class SourceCatalogConfig(BaseConfig):
    """외부 수집 엔드포인트가 참조하는 메타데이터 CSV 카탈로그 바인딩 스키마.

    Attributes:
        file (str): 수집 대상 카탈로그 CSV 파일의 프로젝트 루트 기준 상대 경로.
        filter (dict[str, str | list[str]]): CSV 행 필터링 조건 매핑.
        master_file (str | None): 순수 도메인 마스터 CSV 경로(vendor_symbols.csv 분리 시 참조 검증용).
        master_key_column (str | None): 순수 도메인 마스터 CSV의 PK 컬럼명(예: symbol, series_id).
        canonical_key_column (str | None): 카탈로그 CSV에서 마스터 PK를 참조하는 FK 컬럼명.
        job_id_column (str | None): 수집 작업 ID 컬럼명(미지정 시 엔드포인트·티커 기반 생성).
        schedule_group_column (str | None): 행별 스케줄 그룹(asia/global/crypto) 컬럼명.
        enabled_column (str | None): 행별 활성화 여부(true/false) 컬럼명.
        release_lag_days_column (str | None): 행별 공식 발표 지연 일수(0 이상 정수) 오버라이드 컬럼명.
        master_frequency_column (str | None): 마스터 CSV에서 소스의 frequency와 대조할 주기 컬럼명.
        param_columns (dict[str, str]): API 파라미터명 → CSV(또는 조인된 exchanges.csv) 컬럼명 매핑.
        exchanges_file (str | None): 거래소 참조 마스터 CSV 경로.
        exchange_column (str | None): 거래소 조인 키 컬럼명.
    """

    file: str = Field(min_length=1)
    filter: dict[str, str | list[str]] = Field(default_factory=dict)
    master_file: str | None = Field(default=None, min_length=1)
    master_key_column: str | None = Field(default=None, min_length=1)
    canonical_key_column: str | None = Field(default=None, min_length=1)
    job_id_column: str | None = Field(default=None, min_length=1)
    schedule_group_column: str | None = Field(default=None, min_length=1)
    enabled_column: str | None = Field(default=None, min_length=1)
    release_lag_days_column: str | None = Field(default=None, min_length=1)
    master_frequency_column: str | None = Field(default=None, min_length=1)
    param_columns: dict[str, str] = Field(min_length=1)
    exchanges_file: str | None = Field(default=None, min_length=1)
    exchange_column: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_catalog_consistency(self) -> Self:
        """거래소·마스터 참조 짝과 필터·파라미터 매핑 값의 유효성을 검증한다."""
        # 1. param_columns의 키·값 공백 문자열 차단
        validate_non_empty_mapping_keys(self.param_columns, "catalog.param_columns")
        for api_param, csv_col in self.param_columns.items():
            if not csv_col.strip():
                raise ValueError(
                    f"catalog.param_columns의 값은 비어 있을 수 없습니다: {api_param!r} -> {csv_col!r}"
                )

        # 2. filter 조건 키·값 유효성 확인 (빈 문자열 또는 빈 목록 차단)
        validate_non_empty_mapping_keys(self.filter, "catalog.filter")
        for col_name, condition in self.filter.items():
            if isinstance(condition, str):
                if not condition.strip():
                    raise ValueError(f"catalog.filter['{col_name}'] 값은 비어 있을 수 없습니다.")
            elif not condition or any(not item.strip() for item in condition):
                raise ValueError(
                    f"catalog.filter['{col_name}'] 목록은 비어 있지 않은 문자열 원소를 포함해야 합니다."
                )

        # 3. 순수 마스터 FK 바인딩 3종(master_file, master_key_column, canonical_key_column) 및 주기 컬럼 의존성 확인
        master_fields = (self.master_file, self.master_key_column, self.canonical_key_column)
        if any(master_fields) and not all(master_fields):
            raise ValueError(
                "catalog.master_file, master_key_column, canonical_key_column은 함께 지정되어야 합니다."
            )
        if self.master_frequency_column is not None and self.master_file is None:
            raise ValueError(
                "catalog.master_frequency_column은 catalog.master_file과 함께 지정되어야 합니다."
            )

        # 4. exchanges_file ↔ exchange_column 양방향 일괄 지정 확인
        if bool(self.exchanges_file) != bool(self.exchange_column):
            raise ValueError("catalog.exchanges_file과 exchange_column은 반드시 함께 지정되어야 합니다.")

        return self


class SourceEndpointConfig(BaseConfig):
    """외부 API 수집 엔드포인트 규격(How) 스키마.

    Attributes:
        enabled (bool): 엔드포인트 수집 활성화 여부.
        asset_class (AssetClass): 소속 표준 자산군.
        instrument_type (InstrumentType | None): 동일 자산군 내 세부 상품 유형 구분자("index", "fx", "etf").
        provider (Provider): 외부 데이터 공급자 (대문자 표준 식별자).
        schema_id (str): configs/pipeline/schemas.yaml의 정규화 스키마 ID.
        frequency (Frequency): 시계열 수집 주기 표준 코드 (기본값 "D").
        description (str): 엔드포인트 설명.
        path (str): API 상대 경로.
        tr_id (str | None): KIS 등 트랜잭션 ID.
        domain (str | None): 공급자 내 세부 API 도메인.
        chunk_size (int): 단일 요청 최대 조회 단위.
        chunk_overlap_days (int): 청크 좌측 오버랩 일수(기본값 0).
        base_date (str): 백필 기준 시작일 (YYYYMMDD).
        lookback_fetch_days (int): TODAY 모드 증분 수집 시 발표 지연·수정을 포괄하는 룩백 일수.
        release_lag_days (int): 공식 발표·공표 지연 보정 일수(available_at_kst 산출용, 기본값 0).
        schedule_group (ScheduleGroup | None): 엔드포인트 고정 스케줄 그룹(CSV 행별 컬럼 미사용 시).
        catalog (SourceCatalogConfig): 메타데이터 CSV 카탈로그 바인딩 정보.
        params (dict[str, Any]): API 고정/템플릿 쿼리 파라미터.
    """

    enabled: bool = True
    asset_class: AssetClass
    instrument_type: InstrumentType | None = None
    provider: Provider
    schema_id: str = Field(min_length=1)
    frequency: Frequency = "D"
    description: str = Field(min_length=1)
    path: str = Field(min_length=1)
    tr_id: str | None = Field(default=None, min_length=1)
    domain: str | None = Field(default=None, min_length=1)
    chunk_size: int = Field(ge=1)
    chunk_overlap_days: int = Field(default=0, ge=0)
    base_date: str = Field(pattern=r"^\d{8}$")
    lookback_fetch_days: int = Field(default=2, ge=1)
    release_lag_days: int = Field(default=0, ge=0)
    schedule_group: ScheduleGroup | None = None
    catalog: SourceCatalogConfig
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_endpoint_contract(self) -> Self:
        """기준일 달력 유효성, 스케줄 그룹 결정 경로, 벤더 주기 파라미터 일관성을 검증한다."""
        # 1. base_date 실제 달력 날짜 유효성 확인 (공용 날짜 파서 위임)
        try:
            parse_compact_date(self.base_date, field_name="base_date")
        except ValueError as exc:
            raise ValueError(f"유효하지 않은 base_date(YYYYMMDD)입니다: '{self.base_date}'") from exc

        # 2. 스케줄 그룹은 엔드포인트 고정값 또는 CSV 행별 컬럼 중 최소 하나가 존재해야 함
        if self.schedule_group is None and self.catalog.schedule_group_column is None:
            raise ValueError(
                "schedule_group 또는 catalog.schedule_group_column 중 하나는 반드시 지정해야 합니다."
            )

        # 3. 공급자별 주기 파라미터가 params에 존재하면 frequency와의 교차 일치 검증
        _validate_vendor_frequency_param(self.provider, self.frequency, self.params)

        return self


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_vendor_frequency_param(
    provider: Provider,
    frequency: Frequency,
    params: dict[str, Any],
) -> None:
    """공급자별 주기 쿼리 파라미터가 선언된 frequency와 일치하는지 검증한다."""
    # 1. 공급자별 주기 파라미터 규격 조회 및 미존재 시 통과
    spec = _VENDOR_FREQUENCY_PARAM_SPECS.get(provider)
    if spec is None:
        return

    param_key, code_map = spec
    if param_key not in params:
        return

    # 2. 벤더 주기 코드를 표준 Frequency로 매핑해 미지원 값 및 불일치 차단
    raw_value = params[param_key]
    mapped_frequency = code_map.get(raw_value.strip()) if isinstance(raw_value, str) else None
    if mapped_frequency is None:
        raise ValueError(
            f"{provider} params['{param_key}'] 값({raw_value!r})은 지원되지 않는 주기 코드입니다 "
            f"(허용: {sorted(code_map.keys())})."
        )
    if mapped_frequency != frequency:
        raise ValueError(
            f"{provider} 소스의 frequency('{frequency}')와 "
            f"params['{param_key}']('{raw_value}' -> '{mapped_frequency}')가 일치하지 않습니다."
        )
