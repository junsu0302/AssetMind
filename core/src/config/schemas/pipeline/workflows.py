"""메달리온 배치 워크플로우(configs/pipeline/workflows.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Annotated, ClassVar, Literal, Self

from pydantic import Field, model_validator

from src.config.schemas._validators import validate_non_empty_unique_strings
from src.config.schemas.base import BaseConfig
from src.config.schemas.pipeline.types import AssetClass, ScheduleGroup, SilverDomain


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
    """상류 워크플로우와 입력 데이터셋을 소비하는 하류(Silver/Gold) 공통 내부 베이스 스키마."""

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
    target_subpath: str = Field(default="feature_store", min_length=1)
    lookback_trading_days: int = Field(default=70, ge=1)
    max_search_days: int = Field(default=150, ge=1)
    domain_search_days: dict[SilverDomain, int] = Field(default_factory=dict)
    domains: list[SilverDomain] = Field(
        default_factory=lambda: ["macro", "market", "commodity", "crypto"],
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
        """상류 워크플로우·대상 도메인 목록의 비공백·중복 여부와 룩백·도메인별 탐색 일수 하한을 검증한다."""
        # 1. 단일·다중 upstream 공백 및 중복 차단
        upstreams = self.resolved_upstreams()
        if not upstreams:
            raise ValueError("gold 워크플로우 upstream은 최소 1개 이상 지정해야 합니다.")
        validate_non_empty_unique_strings(upstreams, "gold.upstream")

        # 2. 통합 대상 Silver 도메인 목록 공백 및 중복 차단
        validate_non_empty_unique_strings(self.domains, "gold.domains")

        # 3. max_search_days >= lookback_trading_days 불변식 확인
        if self.max_search_days < self.lookback_trading_days:
            raise ValueError(
                f"gold 워크플로우 max_search_days({self.max_search_days})는 "
                f"lookback_trading_days({self.lookback_trading_days}) 이상이어야 합니다."
            )

        # 4. 도메인별 역산 탐색 일수 하한(>= 1) 검증
        for domain_name, search_days in self.domain_search_days.items():
            if search_days < 1:
                raise ValueError(
                    f"gold 워크플로우 domain_search_days['{domain_name}']({search_days})는 "
                    "1 이상이어야 합니다."
                )
        return self


WorkflowConfig = Annotated[
    BronzeWorkflowConfig | SilverWorkflowConfig | GoldWorkflowConfig,
    Field(discriminator="layer"),
]
