"""메달리온 배치 워크플로우(configs/pipeline/workflows.yaml)의 Pydantic V2 스키마를 정의한다."""

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Literal, Self

from pydantic import Field, model_validator

from src.common.s3 import normalize_s3_prefix
from src.config.schemas._validators import validate_non_empty_unique_strings
from src.config.schemas.base import BaseConfig
from src.config.schemas.pipeline.types import AssetClass, ScheduleGroup, SilverDomain

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_DEFAULT_FEATURE_STORE_SUBPATH: str = "feature_store"  # Gold Feature Store 출력 및 Data Mart 입력 기본 서브경로
_DEFAULT_GOLD_DOMAINS: tuple[SilverDomain, ...] = (  # Gold·Data Mart 워크플로우 기본 판독 대상 Silver 도메인 목록
    "macro",
    "market",
    "commodity",
    "crypto",
)


# ==============================================================================
# Internal Base Classes
# ==============================================================================
class _BaseWorkflowConfig(BaseConfig):
    """모든 메달리온 계층 워크플로우가 공유하는 내부 기본 스키마."""

    description: str = Field(min_length=1)
    target_dataset: str = Field(min_length=1)

    def required_datasets(self) -> tuple[tuple[str, str], ...]:
        """이 워크플로우가 참조하는 (필드명, 논리 데이터셋 키) 쌍 목록을 반환한다.

        Returns:
            tuple[tuple[str, str], ...]: 출력 데이터셋 참조 튜플.
        """
        # 1. 출력 대상 논리 데이터셋 참조 반환
        return (("target_dataset", self.target_dataset),)


class _DownstreamWorkflowConfig(_BaseWorkflowConfig):
    """상류 워크플로우와 입력 데이터셋을 소비하는 하류(Silver/Gold/Data Mart) 공통 내부 베이스 스키마."""

    expected_upstream_layer: ClassVar[str]

    upstream: str | list[str]
    source_dataset: str = Field(min_length=1)

    def resolved_upstreams(self) -> tuple[str, ...]:
        """단일 또는 다중 상류 워크플로우 ID를 선언 순서를 유지한 튜플로 반환한다.

        Returns:
            tuple[str, ...]: 상류 워크플로우 식별자 튜플.
        """
        # 1. 단일 문자열과 리스트 입력을 동일한 튜플 계약으로 통일
        if isinstance(self.upstream, str):
            return (self.upstream,)
        return tuple(self.upstream)

    def required_datasets(self) -> tuple[tuple[str, str], ...]:
        """이 하류 워크플로우가 참조하는 입력·출력 (필드명, 데이터셋 키) 쌍 목록을 반환한다.

        Returns:
            tuple[tuple[str, str], ...]: source_dataset 및 target_dataset 참조 튜플.
        """
        # 1. 입력 데이터셋과 상위 출력 데이터셋 참조 결합 반환
        return (("source_dataset", self.source_dataset), *super().required_datasets())


# ==============================================================================
# Public API Classes
# ==============================================================================
class WorkflowSelectorConfig(BaseConfig):
    """Bronze 수집 대상을 메타데이터 속성으로 선택하는 셀렉터 스키마.

    Attributes:
        schedule_group (ScheduleGroup): 배치 스케줄 그룹 ("asia", "global" 또는 "crypto").
        enabled_only (bool): 활성화된 소스·심볼만 포함할지 여부.
        asset_classes (list[AssetClass] | None): 특정 자산군으로 제한할 경우의 비어 있지 않은 목록.
        sources (list[str] | None): 특정 source_id로 제한할 경우의 비어 있지 않은 목록.
    """

    schedule_group: ScheduleGroup
    enabled_only: bool = True
    asset_classes: list[AssetClass] | None = Field(default=None, min_length=1)
    sources: list[str] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_selector_lists(self) -> Self:
        """선택 목록 내 공백 원소 및 중복 항목이 없음을 검증한다."""
        # 1. asset_classes 공백·중복 차단 (공용 공변 시퀀스 검증기 재사용)
        if self.asset_classes is not None:
            validate_non_empty_unique_strings(self.asset_classes, "selector.asset_classes")

        # 2. sources 공백 문자열 및 중복 차단
        if self.sources is not None:
            validate_non_empty_unique_strings(self.sources, "selector.sources")

        return self


class BronzeWorkflowConfig(_BaseWorkflowConfig):
    """Bronze 계층(외부 API 원천 수집) 워크플로우 스키마.

    Attributes:
        description (str): 워크플로우 설명.
        layer (Literal["bronze"]): Discriminated Union 계층 판별자.
        target_dataset (str): 출력 논리 데이터셋 키 (global.storage.datasets 참조).
        selector (WorkflowSelectorConfig): 수집 대상 메타데이터 셀렉터.
        concurrency (int): 비동기 동시 실행 세마포어 한도.
        min_success_rate (float): 배치 정상 종료 최소 성공률 임계치.
    """

    layer: Literal["bronze"]
    selector: WorkflowSelectorConfig
    concurrency: int = Field(default=10, ge=1)
    min_success_rate: float = Field(default=1.0, gt=0.0, le=1.0)


class SilverWorkflowConfig(_DownstreamWorkflowConfig):
    """Silver 계층(원천 정규화 및 Long 원장·도메인 지표 적재) 워크플로우 스키마.

    Attributes:
        description (str): 워크플로우 설명.
        layer (Literal["silver"]): Discriminated Union 계층 판별자.
        upstream (str): 선행 상류 Bronze 워크플로우 ID.
        source_dataset (str): 입력 논리 데이터셋 키.
        target_dataset (str): 출력 논리 데이터셋 키.
    """

    expected_upstream_layer: ClassVar[str] = "bronze"

    layer: Literal["silver"]
    upstream: str = Field(min_length=1)


class GoldWorkflowConfig(_DownstreamWorkflowConfig):
    """Gold 계층(5대 도메인 Silver 통합·보편 파생 피처 Feature Store 적재) 워크플로우 스키마.

    Attributes:
        description (str): 워크플로우 설명.
        layer (Literal["gold"]): Discriminated Union 계층 판별자.
        upstream (str | list[str]): 선행 상류 Silver 워크플로우 ID(단일 또는 다중 통합).
        source_dataset (str): 입력 논리 데이터셋 키.
        target_dataset (str): 출력 논리 데이터셋 키.
        target_subpath (str): Gold 버킷 내 고정 논리 서브경로 (기본값 "feature_store").
        lookback_trading_days (int): 역산 확보 최소 거래일 수 (기본값 70).
        max_search_days (int): 휴장일 포함 최대 역산 탐색 일수 (기본값 150).
        domain_search_days (dict[SilverDomain, int]): 도메인별 개별 역산 탐색 일수 오버라이드 매핑.
        domains (list[SilverDomain]): 통합 판독할 대상 Silver 도메인 목록.
    """

    expected_upstream_layer: ClassVar[str] = "silver"

    layer: Literal["gold"]
    target_subpath: str = Field(default=_DEFAULT_FEATURE_STORE_SUBPATH, min_length=1)
    lookback_trading_days: int = Field(default=70, ge=1)
    max_search_days: int = Field(default=150, ge=1)
    domain_search_days: dict[SilverDomain, int] = Field(default_factory=dict)
    domains: list[SilverDomain] = Field(
        default_factory=lambda: list(_DEFAULT_GOLD_DOMAINS),
        min_length=1,
    )

    def resolve_search_days(self, domain: str) -> int:
        """도메인별 역산 탐색 일수를 조회하고 미지정 시 기본 ``max_search_days``를 반환한다.

        Args:
            domain (str): 조회할 Silver 도메인명(예: ``"macro"``, ``"market"``).

        Returns:
            int: 해당 도메인에 적용할 휴장일 포함 최대 역산 탐색 일수.
        """
        # 1. 도메인 전용 오버라이드 조회 후 미지정 시 공통 max_search_days 반환
        return self.domain_search_days.get(domain, self.max_search_days)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _validate_gold_contract(self) -> Self:
        """상류 워크플로우·서브경로 안전성·대상 도메인·룩백·도메인별 탐색 일수 하한을 검증한다."""
        # 1. 단일·다중 upstream 공백 및 중복 차단
        upstreams = self.resolved_upstreams()
        if not upstreams:
            raise ValueError("gold 워크플로우 upstream은 최소 1개 이상 지정해야 합니다.")
        validate_non_empty_unique_strings(upstreams, "gold.upstream")

        # 2. target_subpath 비공백 및 경로 이탈 세그먼트 차단
        _normalize_and_validate_subpath(self.target_subpath, "gold.target_subpath")

        # 3. 공통 도메인·룩백·도메인별 역산 탐색 일수 불변식 검증
        _validate_gold_search_policy(
            layer_label="gold",
            domains=self.domains,
            lookback_trading_days=self.lookback_trading_days,
            max_search_days=self.max_search_days,
            domain_search_days=self.domain_search_days,
        )
        return self


class MarketBoundedLevelConfig(BaseConfig):
    """Market 도메인에서 원시 레벨 컬럼을 마트에 허용할 유계 지표 화이트리스트 스키마.

    Attributes:
        canonical_keys (list[str]): 원시 레벨(``close`` 등) 피처를 보존할 표준 자산 키 목록.
    """

    canonical_keys: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_canonical_keys(self) -> Self:
        """허용 표준 자산 키 목록 내 공백 원소 및 중복 항목이 없음을 검증한다."""
        # 1. canonical_keys 공백 및 중복 차단
        validate_non_empty_unique_strings(
            self.canonical_keys,
            "bounded_level_allowlist.market.canonical_keys",
        )
        return self


class MacroBoundedLevelConfig(BaseConfig):
    """Macro 도메인에서 원시 레벨 컬럼을 마트에 허용할 유계 지표 화이트리스트 스키마.

    Attributes:
        allowed_units (list[str]): 원시 레벨 보존을 허용할 거시 지표 단위 목록(예: ``"%"``).
        allowed_job_prefixes (list[str]): 원시 레벨 보존을 허용할 거시 ``job_id`` 접두사 목록.
    """

    allowed_units: list[str] = Field(default_factory=list)
    allowed_job_prefixes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_macro_allowlist(self) -> Self:
        """허용 단위 및 job_id 접두사 목록 내 공백 원소 및 중복 항목이 없음을 검증한다."""
        # 1. allowed_units 및 allowed_job_prefixes 공백·중복 차단
        validate_non_empty_unique_strings(
            self.allowed_units,
            "bounded_level_allowlist.macro.allowed_units",
        )
        validate_non_empty_unique_strings(
            self.allowed_job_prefixes,
            "bounded_level_allowlist.macro.allowed_job_prefixes",
        )
        return self


class BoundedLevelAllowlistConfig(BaseConfig):
    """Gold Data Mart에서 비정상성 원시 레벨 중 유계 지표만 선별 보존하기 위한 화이트리스트 스키마.

    Attributes:
        market (MarketBoundedLevelConfig): Market 도메인 유계 지표 허용 정책.
        macro (MacroBoundedLevelConfig): Macro 도메인 유계 지표 허용 정책.
    """

    market: MarketBoundedLevelConfig = Field(default_factory=MarketBoundedLevelConfig)
    macro: MacroBoundedLevelConfig = Field(default_factory=MacroBoundedLevelConfig)


class GoldDataMartWorkflowConfig(_DownstreamWorkflowConfig):
    """Gold Data Mart 계층(태스크 종속 피처·미래 타겟 학습/추론 마트 적재) 워크플로우 스키마.

    Attributes:
        description (str): 워크플로우 설명.
        layer (Literal["gold_data_mart"]): Discriminated Union 계층 판별자.
        upstream (str): 선행 상류 Gold Feature Store 워크플로우 ID.
        source_dataset (str): 입력 논리 데이터셋 키 (보통 ``"gold"``).
        target_dataset (str): 출력 논리 데이터셋 키 (보통 ``"gold"``).
        task_id (str): 마트 경로 격리용 태스크 식별자(경로 구분자 금지).
        entity_id (str): 타겟 엔티티 식별자 (기본값 ``"KOSPI"``).
        anchor_job_id (str): 거래일 축 및 타겟 기준 앵커 자산 ``job_id`` (기본값 ``"kis_kospi_daily"``).
        forecast_horizon_days (int): 미래 예측 시평(거래일, 기본값 20).
        regime_window_days (int): 국면 적응형 표준화 롤링 윈도우(2 이상의 거래일, 기본값 60).
        clamp_sigma (float): 표준화 타겟 극단치 클리핑 상하한 시그마 (기본값 3.0).
        source_subpath (str): 상류 Gold Feature Store 서브경로 (기본값 ``"feature_store"``).
        target_subpath (str): Data Mart 출력 서브경로 (기본값 ``"data_mart"``).
        lookback_trading_days (int): 역산 확보 최소 거래일 수 (기본값 90).
        max_search_days (int): 휴장일 포함 최대 역산 탐색 일수 (기본값 180).
        domain_search_days (dict[SilverDomain, int]): 도메인별 개별 역산 탐색 일수 오버라이드 매핑.
        domains (list[SilverDomain]): 판독·조립 대상 Silver 도메인 목록.
        target_retroactive_buffer_days (int): 미래 타겟 소급 확정 버퍼 일수 (기본값 45).
        bounded_level_allowlist (BoundedLevelAllowlistConfig): 유계 원시 레벨 피처 허용 화이트리스트.
        benchmark_relative_tier (str): 벤치마크 상대 강도 피처 산출 대상 티어 (기본값 ``"core"``).
        preprocess_enabled (bool): 마트 조립 시 전처리 파이프라인 활성화 여부 (기본값 ``True``).
    """

    expected_upstream_layer: ClassVar[str] = "gold"

    layer: Literal["gold_data_mart"]
    upstream: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    entity_id: str = Field(default="KOSPI", min_length=1)
    anchor_job_id: str = Field(default="kis_kospi_daily", min_length=1)
    forecast_horizon_days: int = Field(default=20, ge=1)
    regime_window_days: int = Field(default=60, ge=2)
    clamp_sigma: float = Field(default=3.0, gt=0.0)
    source_subpath: str = Field(default=_DEFAULT_FEATURE_STORE_SUBPATH, min_length=1)
    target_subpath: str = Field(default="data_mart", min_length=1)
    lookback_trading_days: int = Field(default=90, ge=1)
    max_search_days: int = Field(default=180, ge=1)
    domain_search_days: dict[SilverDomain, int] = Field(default_factory=dict)
    domains: list[SilverDomain] = Field(
        default_factory=lambda: list(_DEFAULT_GOLD_DOMAINS),
        min_length=1,
    )
    target_retroactive_buffer_days: int = Field(default=45, ge=1)
    bounded_level_allowlist: BoundedLevelAllowlistConfig = Field(
        default_factory=BoundedLevelAllowlistConfig
    )
    benchmark_relative_tier: str = Field(default="core", min_length=1)
    preprocess_enabled: bool = True

    def resolve_search_days(self, domain: str) -> int:
        """도메인별 역산 탐색 일수를 조회하고 미지정 시 기본 ``max_search_days``를 반환한다.

        Args:
            domain (str): 조회할 Silver 도메인명(예: ``"macro"``, ``"market"``).

        Returns:
            int: 해당 도메인에 적용할 휴장일 포함 최대 역산 탐색 일수.
        """
        # 1. 도메인 전용 오버라이드 조회 후 미지정 시 공통 max_search_days 반환
        return self.domain_search_days.get(domain, self.max_search_days)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _validate_data_mart_contract(self) -> Self:
        """task_id 경로 안전성, 입출력 서브경로 분리 불변식, 도메인·룩백 정책을 검증한다."""
        # 1. task_id 경로 구분자 및 상위 경로 이동 토큰 차단
        _validate_safe_path_segment(self.task_id, "gold_data_mart.task_id")

        # 2. 입출력 서브경로 안전성 검증 및 동일·상호 프리픽스 중첩 차단
        source_norm = _normalize_and_validate_subpath(
            self.source_subpath, "gold_data_mart.source_subpath"
        )
        target_norm = _normalize_and_validate_subpath(
            self.target_subpath, "gold_data_mart.target_subpath"
        )
        if (
            source_norm == target_norm
            or source_norm.startswith(f"{target_norm}/")
            or target_norm.startswith(f"{source_norm}/")
        ):
            raise ValueError(
                f"gold_data_mart 워크플로우의 source_subpath('{source_norm}')와 "
                f"target_subpath('{target_norm}')는 동일하거나 상위·하위 프리픽스로 중첩될 수 없습니다."
            )

        # 3. 공통 도메인·룩백·도메인별 역산 탐색 일수 불변식 검증
        _validate_gold_search_policy(
            layer_label="gold_data_mart",
            domains=self.domains,
            lookback_trading_days=self.lookback_trading_days,
            max_search_days=self.max_search_days,
            domain_search_days=self.domain_search_days,
        )
        return self


WorkflowConfig = Annotated[
    BronzeWorkflowConfig
    | SilverWorkflowConfig
    | GoldWorkflowConfig
    | GoldDataMartWorkflowConfig,
    Field(discriminator="layer"),
]


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_gold_search_policy(
    *,
    layer_label: str,
    domains: Sequence[str],
    lookback_trading_days: int,
    max_search_days: int,
    domain_search_days: Mapping[str, int],
) -> None:
    """Gold 및 Gold Data Mart 워크플로우의 도메인·룩백·도메인별 탐색 일수 공통 불변식을 검증한다."""
    # 1. 판독 대상 Silver 도메인 목록 공백 및 중복 차단
    validate_non_empty_unique_strings(domains, f"{layer_label}.domains")

    # 2. max_search_days >= lookback_trading_days 불변식 확인
    if max_search_days < lookback_trading_days:
        raise ValueError(
            f"{layer_label} 워크플로우 max_search_days({max_search_days})는 "
            f"lookback_trading_days({lookback_trading_days}) 이상이어야 합니다."
        )

    # 3. 도메인별 역산 탐색 일수 하한(>= 1) 검증
    for domain_name, search_days in domain_search_days.items():
        if search_days < 1:
            raise ValueError(
                f"{layer_label} 워크플로우 domain_search_days['{domain_name}']({search_days})는 "
                "1 이상이어야 합니다."
            )


def _validate_safe_path_segment(value: str, field_name: str) -> None:
    """S3 경로 세그먼트 식별자에 경로 구분자 및 상위 이동 토큰이 포함되지 않았음을 검증한다."""
    # 1. 슬래시·역슬래시·상위 디렉터리(..)·널 바이트 및 단독 현재 경로(.) 차단
    if any(token in value for token in ("/", "\\", "..", "\x00")) or value == ".":
        raise ValueError(
            f"{field_name}에 경로 구분자 또는 허용되지 않는 경로 토큰을 포함할 수 없습니다: {value!r}"
        )


def _normalize_and_validate_subpath(raw_subpath: str, field_name: str) -> str:
    """S3 논리 서브경로의 앞뒤 슬래시를 정규화하고 공백·경로 이탈 세그먼트를 차단한다."""
    # 1. 역슬래시·널 바이트 차단 및 앞뒤 공백·슬래시 제거 후 비공백 검증
    if "\\" in raw_subpath or "\x00" in raw_subpath:
        raise ValueError(
            f"{field_name}에 허용되지 않는 경로 문자(\\, \\x00)를 포함할 수 없습니다: {raw_subpath!r}"
        )
    normalized = normalize_s3_prefix(raw_subpath, allow_empty=True)
    if not normalized:
        raise ValueError(f"{field_name}는 비어 있을 수 없습니다: {raw_subpath!r}")

    # 2. '/' 분할 세그먼트별 빈 세그먼트('//')·'.'·'..' 경로 이탈 토큰 차단
    for segment in normalized.split("/"):
        clean_seg = segment.strip()
        if not clean_seg or clean_seg in (".", ".."):
            raise ValueError(
                f"{field_name}에 유효하지 않은 경로 세그먼트가 포함되어 있습니다: {raw_subpath!r}"
            )
    return normalized
