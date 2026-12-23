"""configs/pipeline/ 도메인 전체 설정을 통합하고 교차 참조를 검증하는 최상위 스키마를 정의한다."""

from collections.abc import Mapping
from typing import Self

from pydantic import Field, model_validator

from src.common.s3 import normalize_s3_prefix
from src.config.schemas._validators import validate_non_empty_mapping_keys
from src.config.schemas.base import BaseConfig
from src.config.schemas.pipeline.indicators import DomainIndicatorConfig
from src.config.schemas.pipeline.preprocessing import PreprocessingConfig
from src.config.schemas.pipeline.schemas import SchemaPolicyConfig
from src.config.schemas.pipeline.sources import SourceEndpointConfig
from src.config.schemas.pipeline.workflows import (
    BronzeWorkflowConfig,
    GoldDataMartWorkflowConfig,
    GoldWorkflowConfig,
    WorkflowConfig,
    _DownstreamWorkflowConfig,
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class PipelineConfig(BaseConfig):
    """configs/pipeline/ 도메인 전체 설정을 통합 검증하는 최상위 파이프라인 스키마.

    Attributes:
        sources (dict[str, SourceEndpointConfig]): 자산군별 수집 엔드포인트 매핑.
        schemas (dict[str, SchemaPolicyConfig]): 원천 → Silver 정규화 스키마 매핑.
        preprocessing (PreprocessingConfig): Gold 데이터 진단·기본 전처리 정책.
        indicators (dict[str, DomainIndicatorConfig]): 타겟 독립적 도메인 파생 지표 매핑.
        workflows (dict[str, WorkflowConfig]): 메달리온 계층별 워크플로우 매핑.
    """

    sources: dict[str, SourceEndpointConfig] = Field(min_length=1)
    schemas: dict[str, SchemaPolicyConfig] = Field(min_length=1)
    preprocessing: PreprocessingConfig
    indicators: dict[str, DomainIndicatorConfig] = Field(default_factory=dict)
    workflows: dict[str, WorkflowConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_cross_references(self) -> Self:
        """매핑 키 공백, 소스↔스키마, 워크플로우 DAG·데이터셋 무결성을 검증한다."""
        # 1. 최상위 매핑 키 공백 문자열 차단
        validate_non_empty_mapping_keys(self.sources, "pipeline.sources")
        validate_non_empty_mapping_keys(self.schemas, "pipeline.schemas")
        validate_non_empty_mapping_keys(self.indicators, "pipeline.indicators")
        validate_non_empty_mapping_keys(self.workflows, "pipeline.workflows")

        # 2. 모든 소스의 schema_id 존재 및 대문자 공급자(provider) 일치 여부 검증
        invalid_schema_refs: list[str] = []
        provider_mismatches: list[str] = []
        for source_id, source in self.sources.items():
            schema_policy = self.schemas.get(source.schema_id)
            if schema_policy is None:
                invalid_schema_refs.append(f"{source_id} -> '{source.schema_id}'")
            elif source.provider != schema_policy.provider:
                provider_mismatches.append(
                    f"{source_id}({source.provider}) -> {source.schema_id}({schema_policy.provider})"
                )

        if invalid_schema_refs:
            raise ValueError(
                f"미정의 스키마를 참조하는 소스가 존재합니다: {', '.join(invalid_schema_refs)}"
            )
        if provider_mismatches:
            raise ValueError(
                f"소스와 스키마의 공급자(provider)가 일치하지 않습니다: {', '.join(provider_mismatches)}"
            )

        # 3. 워크플로우 계층별 selector.sources 및 하류 DAG 계층·데이터셋·서브경로 일치 검증
        for workflow_id, workflow in self.workflows.items():
            if isinstance(workflow, BronzeWorkflowConfig) and workflow.selector.sources is not None:
                unknown_sources = [s for s in workflow.selector.sources if s not in self.sources]
                if unknown_sources:
                    raise ValueError(
                        f"워크플로우 '{workflow_id}'가 미정의 소스를 참조합니다: {unknown_sources}"
                    )
            elif isinstance(workflow, _DownstreamWorkflowConfig):
                _validate_downstream_workflow(workflow_id, workflow, self.workflows)

        return self

    def with_default_seed(self, seed: int) -> Self:
        """전처리 하위 정책의 미지정 시드에 전역 시드를 상속한 복사본을 반환한다.

        Args:
            seed (int): 상위 전역 설정(global.seed)에서 전달된 기본 난수 시드.

        Returns:
            Self: 변경 사항이 없으면 자기 자신, 시드 상속 시 갱신된 불변 복사본.
        """
        # 1. PreprocessingConfig에 기본 시드 상속 위임
        updated_preproc = self.preprocessing.with_default_seed(seed)
        if updated_preproc is self.preprocessing:
            return self
        return self.model_copy(update={"preprocessing": updated_preproc})


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_downstream_workflow(
    workflow_id: str,
    workflow: _DownstreamWorkflowConfig,
    workflows: Mapping[str, WorkflowConfig],
) -> None:
    """하류 워크플로우의 입출력 데이터셋 분리 및 상류 DAG 계층·데이터셋·서브경로 일치를 검증한다."""
    # 1. Silver·Gold는 입출력 동일 데이터셋 금지(Gold Data Mart는 동일 버킷 내 서브경로 분리 허용)
    if (
        not isinstance(workflow, GoldDataMartWorkflowConfig)
        and workflow.source_dataset == workflow.target_dataset
    ):
        raise ValueError(
            f"워크플로우 '{workflow_id}'의 source_dataset과 target_dataset은 "
            f"동일할 수 없습니다: '{workflow.source_dataset}'"
        )

    # 2. 상류 워크플로우 존재·기대 계층·target_dataset 일치 및 Data Mart 서브경로 일치 검증
    source_subpath_norm = (
        normalize_s3_prefix(workflow.source_subpath, allow_empty=True)
        if isinstance(workflow, GoldDataMartWorkflowConfig)
        else ""
    )
    for upstream_id in workflow.resolved_upstreams():
        upstream_wf = workflows.get(upstream_id)
        if upstream_wf is None:
            raise ValueError(
                f"워크플로우 '{workflow_id}'의 upstream '{upstream_id}'이 존재하지 않습니다."
            )
        expected_layer = workflow.expected_upstream_layer
        if upstream_wf.layer != expected_layer:
            raise ValueError(
                f"워크플로우 '{workflow_id}'({workflow.layer})의 upstream '{upstream_id}'은 "
                f"'{expected_layer}' 계층이어야 합니다 (실제: '{upstream_wf.layer}')."
            )
        if workflow.source_dataset != upstream_wf.target_dataset:
            raise ValueError(
                f"워크플로우 '{workflow_id}'의 source_dataset('{workflow.source_dataset}')은 "
                f"upstream '{upstream_id}'의 target_dataset('{upstream_wf.target_dataset}')과 "
                f"일치해야 합니다."
            )
        if not (
            isinstance(workflow, GoldDataMartWorkflowConfig)
            and isinstance(upstream_wf, GoldWorkflowConfig)
        ):
            continue
        upstream_subpath_norm = normalize_s3_prefix(upstream_wf.target_subpath, allow_empty=True)
        if source_subpath_norm != upstream_subpath_norm:
            raise ValueError(
                f"워크플로우 '{workflow_id}'의 source_subpath('{source_subpath_norm}')은 "
                f"upstream '{upstream_id}'의 target_subpath('{upstream_subpath_norm}')과 "
                f"일치해야 합니다."
            )
