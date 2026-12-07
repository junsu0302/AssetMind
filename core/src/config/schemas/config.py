"""전체 시스템 설정을 통합하는 최상위 ConfigManager 스키마를 정의한다."""

from typing import Any, Self

from pydantic import ConfigDict, Field, model_validator

from src.config.schemas.base import BaseConfig
from src.config.schemas.feature_config import FeatureConfig
from src.config.schemas.global_config import GlobalConfig
from src.config.schemas.pipeline import PipelineConfig

# ==============================================================================
# Constants & Configuration
# ==============================================================================
ALLOWED_DOMAINS: tuple[str, ...] = ("pipeline", "feature", "dataset", "model")  # 허용된 최상위 도메인 설정 슬롯 목록


# ==============================================================================
# Public API Classes
# ==============================================================================
class ConfigManager(BaseConfig):
    """애플리케이션 전체 설정을 담는 최상위 불변 통합 스키마.

    Attributes:
        env (str): 적용된 실행 환경명 (예: "dev", "prod").
        global_config (GlobalConfig): YAML의 "global" 섹션에 매핑되는 전역 설정.
        pipeline (PipelineConfig | None): 데이터 파이프라인 도메인 설정 슬롯.
        feature (FeatureConfig | None): 피처 엔지니어링 도메인 설정 슬롯.
        dataset (dict[str, Any] | None): 오프라인 데이터셋 도메인 설정 슬롯.
        model (dict[str, Any] | None): 모델링·평가 도메인 설정 슬롯.
    """

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)

    env: str = Field(min_length=1)
    global_config: GlobalConfig = Field(alias="global")
    pipeline: PipelineConfig | None = None
    feature: FeatureConfig | None = None
    dataset: dict[str, Any] | None = None
    model: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_and_resolve_cross_domain(self) -> Self:
        """도메인 간 데이터셋 참조 무결성을 검증하고 전역 기본값(global.seed)을 위임 상속한다."""
        # 1. 파이프라인 도메인이 로드되지 않았으면 교차 검증·상속 생략
        if self.pipeline is None:
            return self

        # 2. 모든 워크플로우의 필수 데이터셋 참조가 global.storage.datasets에 등록됐는지 확인
        registered_datasets = self.global_config.storage.datasets
        missing_refs: list[str] = []
        for workflow_id, workflow in self.pipeline.workflows.items():
            for field_name, dataset_key in workflow.required_datasets():
                if dataset_key not in registered_datasets:
                    missing_refs.append(f"{workflow_id}.{field_name} -> '{dataset_key}'")

        if missing_refs:
            raise ValueError(
                f"global.storage.datasets에 미등록된 데이터셋을 참조합니다: {', '.join(missing_refs)}"
            )

        # 3. 파이프라인 도메인에 전역 시드 상속을 위임하고 변경 시 self에 바인딩(__init__ 경로 호환)
        updated_pipeline = self.pipeline.with_default_seed(self.global_config.seed)
        if updated_pipeline is not self.pipeline:
            object.__setattr__(self, "pipeline", updated_pipeline)
        return self
