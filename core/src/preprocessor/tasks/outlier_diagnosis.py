"""보간 버킷들을 대상으로 주입된 이상치 진단 전략들을 동적 교차 실행하는 태스크."""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from src.exceptions import OutlierDiagnosisExecutionError
from src.preprocessor.tasks._common import find_axes_mismatch_reason
from src.preprocessor.tasks.outlier.abstract_diagnosis import AbstractOutlierDiagnosis


# ==============================================================================
# Public API Classes
# ==============================================================================
class OutlierDiagnosis:
    """보간 버킷과 주입된 이상치 진단 전략을 동적 교차 실행해 불리언 마스크 리포트를 생성하는 태스크."""

    def __init__(self, detectors: Mapping[str, AbstractOutlierDiagnosis]) -> None:
        """하위 이상치 진단 전략 레지스트리를 의존성 주입으로 초기화한다.

        Args:
            detectors (Mapping[str, AbstractOutlierDiagnosis]): 탐지 전략명 → 진단기 인스턴스 매핑.

        Raises:
            OutlierDiagnosisExecutionError: 주입된 탐지 전략 매핑이 비어 있는 경우.
        """
        # 1. 비어 있지 않은 진단 전략 레지스트리 검증·보관
        if not detectors:
            raise OutlierDiagnosisExecutionError(
                message="최소 1개 이상의 이상치 진단 전략(detectors)이 필요합니다.",
                strategy_type=self.__class__.__name__,
            )
        self._diagnosis_registry: dict[str, AbstractOutlierDiagnosis] = dict(detectors)

    def execute(self, imputation_artifacts: dict[str, Any]) -> dict[str, dict[str, pd.DataFrame]]:
        """전달된 모든 보간 버킷(`bucket_*`)과 진단 전략의 교차 불리언 마스크 리포트를 생성한다.

        Args:
            imputation_artifacts (dict[str, Any]): MissingValueImputation이 반환한 아티팩트 사전.

        Returns:
            dict[str, dict[str, pd.DataFrame]]: 보간 버킷별·탐지 엔진별 이상치 불리언 마스크 사전.

        Raises:
            OutlierDiagnosisExecutionError: 입력 계약 위반, 탐지 연산 실패 또는 차원 불변성 훼손 시.
        """
        # 1. 입력 아티팩트에서 보간 버킷(`bucket_*` DataFrame) 동적 추출 및 검증
        bucket_keys = self._extract_bucket_keys(imputation_artifacts)

        try:
            # 2. 보간 버킷 x 주입된 진단 전략 동적 교차 실행
            outlier_diagnosis_report: dict[str, dict[str, pd.DataFrame]] = {}
            for bucket_key in bucket_keys:
                current_df = imputation_artifacts[bucket_key]
                outlier_diagnosis_report[bucket_key] = {
                    engine_key: diagnostic_engine.detect(current_df)
                    for engine_key, diagnostic_engine in self._diagnosis_registry.items()
                }

            # 3. 입출력 차원·인덱스·컬럼 불변성 검증
            self._validate_invariants(imputation_artifacts, outlier_diagnosis_report)
            return outlier_diagnosis_report

        except OutlierDiagnosisExecutionError:
            raise
        except Exception as original_error:
            raise OutlierDiagnosisExecutionError(
                message="이상치 다중 매트릭스 실험 교차 진단(Outlier Cross-Diagnosis Loop) 연산 중 치명적 런타임 오류가 발생했습니다.",
                strategy_type="CROSS_COMBINATION_ORCHESTRATOR",
                original_exception=original_error,
            ) from original_error

    def _extract_bucket_keys(self, imputation_artifacts: dict[str, Any]) -> list[str]:
        """입력 아티팩트 사전에서 유효한 보간 버킷(`bucket_*` DataFrame) 키 목록을 추출한다."""
        # 1. 딕셔너리 타입 확인 후 bucket_ 접두사 DataFrame 키 수집
        if not isinstance(imputation_artifacts, dict):
            raise OutlierDiagnosisExecutionError(
                message="진단 태스크로 주입된 아티팩트 버킷이 유효한 Python Dict 구조가 아닙니다.",
                strategy_type=self.__class__.__name__,
            )
        bucket_keys = [
            key
            for key, value in imputation_artifacts.items()
            if key.startswith("bucket_") and isinstance(value, pd.DataFrame)
        ]
        if not bucket_keys:
            raise OutlierDiagnosisExecutionError(
                message="이상치 진단을 수행할 보간 버킷('bucket_*' DataFrame)이 존재하지 않습니다.",
                strategy_type=self.__class__.__name__,
            )
        return bucket_keys

    def _validate_invariants(
        self,
        imputation_artifacts: dict[str, Any],
        report: dict[str, dict[str, pd.DataFrame]],
    ) -> None:
        """출력 마스크의 shape·인덱스·컬럼이 원본 보간 프레임과 1:1 일치하는지 검증한다."""
        # 1. 버킷·엔진별 공용 축 정합성 검증
        for bucket_key, engines in report.items():
            orig_df = imputation_artifacts[bucket_key]
            for engine_key, mask_df in engines.items():
                mismatch_reason = find_axes_mismatch_reason(orig_df, mask_df)
                if mismatch_reason is not None:
                    raise OutlierDiagnosisExecutionError(
                        message=(
                            f"불변성 파괴 감지: 버킷 [{bucket_key}] 내 엔진 [{engine_key}] "
                            f"출력 마스크 검증 실패 ({mismatch_reason})."
                        ),
                        strategy_type=engine_key,
                    )
