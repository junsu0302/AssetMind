"""이상치 진단 마스크를 기반으로 보간 x 탐지 x 정제 실험 버킷을 동적 정제하는 태스크."""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from src.exceptions import OutlierRefinementExecutionError
from src.preprocessor.tasks._common import find_axes_mismatch_reason
from src.preprocessor.tasks.outlier.abstract_refinement import AbstractOutlierRefinement


# ==============================================================================
# Public API Classes
# ==============================================================================
class OutlierRefinement:
    """이상치 진단 리포트와 주입된 정제 전략을 동적 교차 실행해 실험 버킷을 생성하는 태스크."""

    def __init__(self, refiners: Mapping[str, AbstractOutlierRefinement]) -> None:
        """하위 이상치 정제 전략 레지스트리를 의존성 주입으로 초기화한다.

        Args:
            refiners (Mapping[str, AbstractOutlierRefinement]): 정제 전략명 → 정제기 인스턴스 매핑.

        Raises:
            OutlierRefinementExecutionError: 주입된 정제 전략 매핑이 비어 있는 경우.
        """
        # 1. 비어 있지 않은 정제 전략 레지스트리 검증·보관
        if not refiners:
            raise OutlierRefinementExecutionError(
                message="최소 1개 이상의 이상치 정제 전략(refiners)이 필요합니다.",
                refinement_policy="INIT_VALIDATION",
            )
        self._refinement_registry: dict[str, AbstractOutlierRefinement] = dict(refiners)

    def execute(
        self,
        imputation_artifacts: dict[str, Any],
        diagnosis_report: dict[str, dict[str, pd.DataFrame]],
    ) -> dict[str, pd.DataFrame]:
        """진단 리포트의 모든 보간 버킷·탐지 마스크와 주입된 정제 전략을 교차 실행한다.

        Args:
            imputation_artifacts (dict[str, Any]): MissingValueImputation의 보간 버킷 사전.
            diagnosis_report (dict[str, dict[str, pd.DataFrame]]): OutlierDiagnosis의 이상치 마스크 리포트.

        Returns:
            dict[str, pd.DataFrame]: 'bucket_impute_{보간}_detect_{탐지}_refine_{정제}' 규격의 정제 버킷 사전.

        Raises:
            OutlierRefinementExecutionError: 입력 계약 위반, 정제 실패 또는 버킷 수·차원 불변성 훼손 시.
        """
        # 1. 입력 아티팩트·진단 리포트 계약 사전 검증
        self._validate_inputs(imputation_artifacts, diagnosis_report)

        try:
            # 2. 보간 버킷 x 탐지 전략 x 정제 전략 동적 교차 실행
            outlier_refinement_artifacts: dict[str, pd.DataFrame] = {}
            expected_count = 0
            for impute_key, detector_masks in diagnosis_report.items():
                current_price_df = imputation_artifacts[impute_key]
                impute_name = impute_key.removeprefix("bucket_")

                for detect_key, current_mask_df in detector_masks.items():
                    for refine_key, refinement_engine in self._refinement_registry.items():
                        artifact_key = f"bucket_impute_{impute_name}_detect_{detect_key}_refine_{refine_key}"
                        outlier_refinement_artifacts[artifact_key] = refinement_engine.refine(
                            current_price_df, current_mask_df
                        )
                        expected_count += 1

            # 3. 동적 산출 버킷 총수 및 첫 기준 버킷 대비 shape·인덱스·컬럼 불변성 검증
            reference_key = next(iter(diagnosis_report))
            self._validate_invariants(
                sample_df=imputation_artifacts[reference_key],
                final_artifacts=outlier_refinement_artifacts,
                expected_count=expected_count,
            )
            return outlier_refinement_artifacts

        except OutlierRefinementExecutionError:
            raise
        except Exception as original_error:
            raise OutlierRefinementExecutionError(
                message="이상치 다차원 매트릭스 실험 교차 정제(Outlier Cross-Refinement Loop) 연산 중 치명적 오류가 발생했습니다.",
                refinement_policy="CROSS_COMBINATION_ORCHESTRATOR",
                original_exception=original_error,
            ) from original_error

    def _validate_inputs(
        self,
        imputation_artifacts: dict[str, Any],
        diagnosis_report: dict[str, dict[str, pd.DataFrame]],
    ) -> None:
        """입력 사전 타입 및 진단 리포트의 각 버킷·마스크 대응 대칭성을 검증한다."""
        # 1. 딕셔너리 타입 및 비어 있지 않은 진단 리포트·대응 보간 버킷 확인
        if not isinstance(imputation_artifacts, dict) or not isinstance(diagnosis_report, dict):
            raise OutlierRefinementExecutionError(
                message="정제 태스크로 주입된 아티팩트 구조들이 유효한 Python Dict 형태가 아닙니다.",
                refinement_policy="INPUT_VALIDATION",
            )
        if not diagnosis_report:
            raise OutlierRefinementExecutionError(
                message="이상치 정제를 수행할 진단 리포트(diagnosis_report)가 비어 있습니다.",
                refinement_policy="INPUT_VALIDATION",
            )
        for bucket_key, detector_masks in diagnosis_report.items():
            if bucket_key not in imputation_artifacts or not isinstance(imputation_artifacts[bucket_key], pd.DataFrame):
                raise OutlierRefinementExecutionError(
                    message=f"이상치 정제를 위한 보간 버킷 프레임 '{bucket_key}' 요소가 손상되었거나 누락되었습니다.",
                    refinement_policy="INPUT_VALIDATION",
                )
            if not isinstance(detector_masks, dict) or not detector_masks:
                raise OutlierRefinementExecutionError(
                    message=f"이상치 정제를 위한 버킷 '{bucket_key}'의 진단 마스크 맵이 비어 있습니다.",
                    refinement_policy="INPUT_VALIDATION",
                )

    def _validate_invariants(
        self,
        sample_df: pd.DataFrame,
        final_artifacts: dict[str, pd.DataFrame],
        expected_count: int,
    ) -> None:
        """예상 조합 개수(보간 x 탐지 x 정제)와 행렬 shape·인덱스·컬럼 축 일치 불변성을 검증한다."""
        # 1. 동적 버킷 총수 검증
        if len(final_artifacts) != expected_count:
            raise OutlierRefinementExecutionError(
                message=(
                    f"불변성 파괴 감지: 사출된 최종 실험 데이터프레임의 총 본수({len(final_artifacts)}개)가 "
                    f"예상 조합 본수({expected_count}개)와 불합치합니다."
                ),
                refinement_policy="INVARIANT_VALIDATION",
            )

        # 2. 기준 버킷 대비 최종 정제 버킷별 공용 축 정합성 검증
        for artifact_key, refined_df in final_artifacts.items():
            mismatch_reason = find_axes_mismatch_reason(sample_df, refined_df)
            if mismatch_reason is not None:
                raise OutlierRefinementExecutionError(
                    message=(
                        f"불변성 파괴 감지: 최종 청정 버킷 [{artifact_key}] "
                        f"검증 실패 ({mismatch_reason})."
                    ),
                    refinement_policy=artifact_key,
                )
