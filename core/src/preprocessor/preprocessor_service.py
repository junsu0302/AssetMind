"""Gold 전처리 태스크 체인의 순차 실행과 요약 정산을 오케스트레이션하는 서비스 계층."""

import threading
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.common.decorators.log_decorator import log_decorator
from src.common.log import LogManager
from src.config.schemas.pipeline import PreprocessingConfig
from src.exceptions import (
    EmptyInputDataError,
    PreprocessorError,
    PreprocessorServiceError,
)
from src.preprocessor.preprocessor_factory import (
    PreprocessorTasks,
    create_preprocessor_tasks,
)
from src.preprocessor.tasks._common import compute_gap_threshold_days
from src.preprocessor.tasks.missing_value_imputation import build_holiday_row_mask

# ==============================================================================
# Constants & Configuration
# ==============================================================================
METRIC_KEY_MISSING_DIAGNOSIS: str = "MISSING_VALUE_DIAGNOSIS"  # 결측치 진단 요약 메트릭 키
METRIC_KEY_MISSING_IMPUTATION: str = "MISSING_VALUE_IMPUTATION"  # 결측치 보간 요약 메트릭 키
METRIC_KEY_OUTLIER_DIAGNOSIS: str = "OUTLIER_DIAGNOSIS"  # 이상치 진단 요약 메트릭 키
METRIC_KEY_OUTLIER_REFINEMENT: str = "OUTLIER_REFINEMENT"  # 이상치 정제 요약 메트릭 키


# ==============================================================================
# Public API Classes
# ==============================================================================
class PreprocessorService:
    """전처리 설정으로 4단계 정제 태스크를 조립·보유하고 순차 실행하는 파사드 서비스.

    Attributes:
        _config (PreprocessingConfig): 주입받은 전처리 도메인 설정.
        _logger (logging.Logger): 서비스 실행 요약 로거.
        _tasks (PreprocessorTasks): 팩토리에서 1회 조립된 4단계 전처리 태스크 번들.
        _metrics_lock (threading.Lock): 실행 메트릭 스냅샷 교체·조회 동기화 락.
        _job_metrics_registry (dict[str, Any]): 최근 완료된 실행의 단계별 요약 저장소.
    """

    def __init__(self, preprocessing_config: PreprocessingConfig) -> None:
        """PreprocessorService 인스턴스를 초기화하고 4단계 전처리 태스크를 1회 조립한다.

        Args:
            preprocessing_config (PreprocessingConfig): 상위 파이프라인이 주입한 전처리 설정.

        Raises:
            PreprocessorError: 태스크 초기화 중 도메인 불변식 위반이 발생한 경우.
            PreprocessorFactoryError: 태스크 조립 과정에서 예기치 않은 오류가 발생한 경우.
        """
        # 1. 함수형 팩토리에 위임해 4단계 태스크 1회 조립 및 스레드 안전 메트릭 저장소 초기화
        self._tasks: PreprocessorTasks = create_preprocessor_tasks(preprocessing_config)
        self._config = preprocessing_config
        self._logger = LogManager.get_logger("PreprocessorService")
        self._metrics_lock = threading.Lock()
        self._job_metrics_registry: dict[str, Any] = {}

    @log_decorator()
    def execute_preprocessing_job(self, market_data: pd.DataFrame) -> dict[str, Any]:
        """4단계 전처리 태스크를 순차 실행해 목표일 기준 정제 버킷과 2개 통계 마스크를 반환한다.

        Args:
            market_data (pd.DataFrame): 룩백 윈도우 기간의 시계열 가격 데이터프레임.

        Returns:
            dict[str, Any]: 목표 거래일(마지막 행)로 슬라이싱된 정제 버킷 및 마스크 딕셔너리.

        Raises:
            PreprocessorServiceError: 입력 형식 오류 또는 체인 오케스트레이션 중 예외 발생 시.
            PreprocessorError: 하위 수리 연산 태스크가 발생시킨 도메인 예외 전파.
        """
        # 1. 입력 데이터프레임 타입 및 공백 사전 검증 (Fail-Fast)
        if not isinstance(market_data, pd.DataFrame):
            raise PreprocessorServiceError(
                message="서비스 레이어로 주입된 입력 데이터 매트릭스가 유효한 pd.DataFrame 구조가 아닙니다."
            )
        if market_data.empty:
            raise EmptyInputDataError(
                message="전처리 입력 데이터프레임이 비어 있습니다."
            )

        run_metrics: dict[str, Any] = {}

        try:
            # 2. 4단계 전처리 파이프라인(결측 진단 → 보간 → 이상치 진단 → 정제) 순차 실행
            current_df = market_data.copy()
            diagnosis_report = self._tasks.missing_diagnosis.execute(current_df)
            run_metrics[METRIC_KEY_MISSING_DIAGNOSIS] = diagnosis_report

            imputation_artifacts = self._tasks.missing_imputation.execute(current_df, diagnosis_report)
            run_metrics[METRIC_KEY_MISSING_IMPUTATION] = imputation_artifacts[
                "imputation_summary_report"
            ]

            outlier_report, refinement_result = _execute_outlier_stages(
                imputation_artifacts=imputation_artifacts,
                full_index=current_df.index,
                holiday_timestamps=diagnosis_report.get("market_holiday_timestamps", []),
                outlier_diagnosis=self._tasks.outlier_diagnosis,
                outlier_refinement=self._tasks.outlier_refinement,
            )
            run_metrics[METRIC_KEY_OUTLIER_DIAGNOSIS] = outlier_report
            run_metrics[METRIC_KEY_OUTLIER_REFINEMENT] = refinement_result
            final_artifacts = {
                **refinement_result,
                "missing_indicator_mask": imputation_artifacts["missing_indicator_mask"],
                "target_sample_weights": imputation_artifacts["target_sample_weights"],
            }

            # 3. 목표 거래일(마지막 행) 기준 1행 슬라이싱 후 메트릭 레지스트리 원자적 교체
            sliced_artifacts = {
                artifact_key: df.iloc[[-1]]
                for artifact_key, df in final_artifacts.items()
            }
            with self._metrics_lock:
                self._job_metrics_registry = run_metrics
            return sliced_artifacts

        except PreprocessorError:
            raise
        except Exception as original_exception:
            raise PreprocessorServiceError(
                message="PreprocessorService에서 전처리 시퀀스 체인 오케스트레이션 구동 중 시스템 오류가 감지되었습니다.",
                original_exception=original_exception,
            ) from original_exception

    def log_preprocessing_summary(self) -> None:
        """누적된 4단계 전처리 실행 메트릭 레지스트리 스냅샷을 구조화 요약 로그로 출력한다."""
        # 1. 락 하에 메트릭 스냅샷 확보 및 부재 시 조기 반환
        with self._metrics_lock:
            metrics_snapshot = dict(self._job_metrics_registry)

        if not metrics_snapshot:
            self._logger.warning("레지스트리 허브 내부에 정산 발표할 전처리 실행 metrics 메타데이터가 존재하지 않습니다.")
            return

        # 2. 진단 리포트의 실제 장기 결측 일수 기준을 우선 반영해 단계별 요약 통계 출력
        lookback_window_size = self._config.missing_value_diagnosis.lookback_window_size
        medium_ratio = self._config.gap_thresholds.medium_ratio
        default_long_gap_threshold_days = compute_gap_threshold_days(
            lookback_window_size,
            medium_ratio,
        )

        self._logger.info("[Preprocessor 종합 요약 리포트]")
        _log_diagnosis_summary(
            self._logger,
            metrics_snapshot,
            default_long_gap_threshold_days=default_long_gap_threshold_days,
            medium_ratio=medium_ratio,
        )
        _log_imputation_summary(self._logger, metrics_snapshot)
        _log_outlier_diagnosis_summary(self._logger, metrics_snapshot)
        _log_outlier_refinement_summary(self._logger, metrics_snapshot)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _execute_outlier_stages(
    *,
    imputation_artifacts: dict[str, Any],
    full_index: pd.Index,
    holiday_timestamps: Sequence[Any],
    outlier_diagnosis: Any,
    outlier_refinement: Any,
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, pd.DataFrame]]:
    """휴장일을 제외한 비휴장 영업일 기준으로 3·4단계 이상치 진단·정제를 실행하고 전체 축으로 복원한다."""
    # 1. 휴장일이 없거나 전 행이 휴장일이면 기존 전체 아티팩트 경로로 그대로 실행
    holiday_mask = build_holiday_row_mask(full_index, holiday_timestamps)
    trading_mask = ~holiday_mask
    if not holiday_mask.any() or not trading_mask.any():
        outlier_report = outlier_diagnosis.execute(imputation_artifacts)
        refinement_result = outlier_refinement.execute(imputation_artifacts, outlier_report)
        return outlier_report, refinement_result

    # 2. 비휴장 영업일 행만 필터링한 보간 버킷으로 3단계 이상치 진단 및 4단계 정제 실행
    trading_imputation_artifacts = {
        key: value.loc[trading_mask]
        for key, value in imputation_artifacts.items()
        if key.startswith("bucket_") and isinstance(value, pd.DataFrame)
    }
    trading_outlier_report = outlier_diagnosis.execute(trading_imputation_artifacts)
    trading_refinement_result = outlier_refinement.execute(
        trading_imputation_artifacts,
        trading_outlier_report,
    )

    # 3. 이상치 마스크 및 정제 버킷을 전체 시계열 축으로 복원 (휴장일 ffill + 원천 NaN 보존)
    outlier_report = _restore_outlier_report_with_holidays(
        trading_outlier_report,
        full_index=full_index,
        holiday_mask=holiday_mask,
    )
    refinement_result = _restore_refinement_result_with_holidays(
        trading_refinement_result,
        trading_outlier_report=trading_outlier_report,
        imputation_artifacts=imputation_artifacts,
        full_index=full_index,
        holiday_mask=holiday_mask,
    )
    return outlier_report, refinement_result


def _restore_outlier_report_with_holidays(
    trading_outlier_report: dict[str, dict[str, pd.DataFrame]],
    *,
    full_index: pd.Index,
    holiday_mask: np.ndarray,
) -> dict[str, dict[str, pd.DataFrame]]:
    """비휴장 이상치 마스크 리포트를 전체 시계열 인덱스로 복원하고 휴장일 행은 False로 채운다."""
    # 1. 위치 기반 대입으로 중복 인덱스에서도 안전하게 전체 bool 마스크 프레임 복원
    trading_positions = np.flatnonzero(~holiday_mask)
    restored_report: dict[str, dict[str, pd.DataFrame]] = {}
    for bucket_key, engines in trading_outlier_report.items():
        restored_engines: dict[str, pd.DataFrame] = {}
        for engine_key, mask_df in engines.items():
            full_mask = pd.DataFrame(
                False,
                index=full_index,
                columns=mask_df.columns,
                dtype=bool,
            )
            full_mask.iloc[trading_positions] = mask_df.to_numpy(dtype=bool, copy=False)
            restored_engines[engine_key] = full_mask
        restored_report[bucket_key] = restored_engines
    return restored_report


def _build_source_bucket_matchers(
    trading_outlier_report: dict[str, dict[str, pd.DataFrame]],
    imputation_artifacts: dict[str, Any],
) -> list[tuple[str, pd.DataFrame]]:
    """진단 리포트의 (보간, 탐지) 키 조합으로 최장 접두사 원천 버킷 매칭 목록을 구성한다."""
    # 1. 유효한 원천 보간 DataFrame이 존재하는 조합의 표준 접두사를 길이 내림차순으로 정렬
    matchers: list[tuple[str, pd.DataFrame]] = []
    for impute_key, detector_masks in trading_outlier_report.items():
        source_df = imputation_artifacts.get(impute_key)
        if not isinstance(source_df, pd.DataFrame):
            continue
        impute_name = impute_key.removeprefix("bucket_")
        for detect_key in detector_masks:
            prefix = f"bucket_impute_{impute_name}_detect_{detect_key}_refine_"
            matchers.append((prefix, source_df))
    matchers.sort(key=lambda item: len(item[0]), reverse=True)
    return matchers


def _restore_refinement_result_with_holidays(
    trading_refinement_result: dict[str, pd.DataFrame],
    *,
    trading_outlier_report: dict[str, dict[str, pd.DataFrame]],
    imputation_artifacts: dict[str, Any],
    full_index: pd.Index,
    holiday_mask: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """비휴장 정제 버킷을 전체 축으로 복원하되 휴장일 전방 대치·원천 유효값·결측·ExtensionDtype을 보존한다."""
    # 1. 비휴장 행 위치 매핑 및 구조적 원천 버킷 접두사 매처 준비
    n_rows = len(full_index)
    trading_positions = np.flatnonzero(~holiday_mask)
    full_to_refined = np.full(n_rows, -1, dtype=np.intp)
    full_to_refined[trading_positions] = np.arange(len(trading_positions), dtype=np.intp)
    source_matchers = _build_source_bucket_matchers(trading_outlier_report, imputation_artifacts)

    # 2. 버킷·컬럼별 위치 기반 복원(직접/최장 접두사 원천 매칭 + 선행 휴장일 유효값·ExtensionDtype 보존)
    restored_artifacts: dict[str, pd.DataFrame] = {}
    for artifact_key, refined_df in trading_refinement_result.items():
        direct_source = imputation_artifacts.get(artifact_key)
        if isinstance(direct_source, pd.DataFrame):
            source_imputed_df: pd.DataFrame | None = direct_source
        else:
            source_imputed_df = next(
                (src_df for prefix, src_df in source_matchers if artifact_key.startswith(prefix)),
                None,
            )

        restored_columns: dict[Any, Any] = {}
        for col in refined_df.columns:
            col_series = refined_df[col]
            valid_trading = col_series.notna().to_numpy()
            refined_valid_idx = np.full(n_rows, -1, dtype=np.intp)
            refined_valid_idx[trading_positions[valid_trading]] = np.flatnonzero(valid_trading)
            ffill_refined_idx = np.maximum.accumulate(refined_valid_idx)
            target_idx = np.where(holiday_mask, ffill_refined_idx, full_to_refined)

            source_col = (
                source_imputed_df[col]
                if source_imputed_df is not None and col in source_imputed_df.columns
                else None
            )
            use_source_mask = np.zeros(n_rows, dtype=bool)
            if source_col is not None:
                source_is_na = source_col.isna().to_numpy()
                use_source_mask = holiday_mask & (ffill_refined_idx < 0) & (~source_is_na)
                target_idx = np.where(holiday_mask & source_is_na, -1, target_idx)

            base_series = col_series.iloc[np.maximum(target_idx, 0)].reset_index(drop=True)
            if use_source_mask.any() and source_col is not None:
                base_series = base_series.where(~use_source_mask, source_col.reset_index(drop=True))

            missing_mask = (target_idx < 0) & (~use_source_mask)
            if missing_mask.any():
                na_value = (
                    pd.NA
                    if isinstance(base_series.dtype, pd.api.extensions.ExtensionDtype)
                    else np.nan
                )
                base_series = base_series.mask(missing_mask, na_value)

            restored_columns[col] = base_series.array

        restored_artifacts[artifact_key] = pd.DataFrame(
            restored_columns,
            index=full_index,
            columns=refined_df.columns,
        )

    return restored_artifacts


def _log_diagnosis_summary(
    logger: Any,
    registry: dict[str, Any],
    *,
    default_long_gap_threshold_days: int,
    medium_ratio: float,
) -> None:
    """1단계 결측치 진단 요약 통계를 로깅한다."""
    # 1. 진단 리포트에 기록된 실제 장기 결측 임계일수 기준으로 휴장일·장기 정지 자산 수 출력
    if METRIC_KEY_MISSING_DIAGNOSIS not in registry:
        return
    diag_data = registry[METRIC_KEY_MISSING_DIAGNOSIS]
    holiday_count = len(diag_data.get("market_holiday_timestamps", []))
    max_run_dict = diag_data.get("asset_max_run_length", {})
    long_gap_threshold_days = diag_data.get(
        "long_gap_threshold_days",
        default_long_gap_threshold_days,
    )
    halted_count = sum(1 for r in max_run_dict.values() if r > long_gap_threshold_days)
    ratio_pct = round(medium_ratio * 100)
    min_halted_days = long_gap_threshold_days + 1

    logger.info(" 1. MISSING_VALUE_DIAGNOSIS (결측치 시공간 탐지 및 진단 국면)")
    logger.info(f"  ├── 시장 공통 휴장 / 시스템 다운 전체 암전 일수 : {holiday_count} 일")
    logger.info(
        f"  └── {ratio_pct}% 임계치({min_halted_days}일 이상) 장기 거래정지 및 격리 자산수 : {halted_count} 종"
    )
    logger.info("  │")


def _log_imputation_summary(logger: Any, registry: dict[str, Any]) -> None:
    """2단계 결측치 보간 라우팅 요약 통계를 로깅한다."""
    # 1. 보간 메트릭 존재 시 단기·중기·장기 처리 자산 수 출력
    if METRIC_KEY_MISSING_IMPUTATION not in registry:
        return
    impute_data = registry[METRIC_KEY_MISSING_IMPUTATION]
    short_count = impute_data.get("short_term_locf_asset_count", 0)
    medium_count = impute_data.get("medium_term_kalman_asset_count", 0)
    long_count = impute_data.get("long_term_neutralized_asset_count", 0)

    logger.info("2. MISSING_VALUE_IMPUTATION (결측치 다형성 라우팅 보간 국면)")
    logger.info(f"  ├── 단기 결측 처리 자산 수 (LOCF/LogReturn/MA 병렬 분기)  : {short_count} 종")
    logger.info(f"  ├── 중기 결측 처리 자산 수 (단변량 전방 Kalman Filter)    : {medium_count} 종")
    logger.info(f"  └── 장기 결측 격리 무력화 자산 수 (Loss Neutralization 마스크) : {long_count} 종")
    logger.info("  │")


def _log_outlier_diagnosis_summary(logger: Any, registry: dict[str, Any]) -> None:
    """3단계 이상치 진단 버킷·엔진별 오염도를 로깅한다."""
    # 1. 이상치 진단 메트릭 존재 시 버킷-엔진 트리 출력
    if METRIC_KEY_OUTLIER_DIAGNOSIS not in registry:
        return
    outlier_diag_data = registry[METRIC_KEY_OUTLIER_DIAGNOSIS]
    logger.info("3. OUTLIER_DIAGNOSIS (이상치 다차원 매트릭스 교차 진단 국면)")

    bucket_keys = list(outlier_diag_data.keys())
    for b_idx, b_key in enumerate(bucket_keys):
        is_last_bucket = b_idx == len(bucket_keys) - 1
        b_prefix = "  └──" if is_last_bucket else "  ├──"
        logger.info(f"{b_prefix} 국면 버킷 명칭: [{b_key}]")

        engines_dict = outlier_diag_data[b_key]
        engine_keys = list(engines_dict.keys())
        for e_idx, e_key in enumerate(engine_keys):
            mask_df = engines_dict[e_key]
            total_cells = mask_df.size
            outlier_cells = mask_df.sum().sum()
            contamination_ratio = (outlier_cells / total_cells) * 100 if total_cells > 0 else 0.0

            e_parent_prefix = "        " if is_last_bucket else "  │   "
            e_child_prefix = "└──" if (e_idx == len(engine_keys) - 1) else "├──"
            logger.info(
                f"{e_parent_prefix}{e_child_prefix} 수리 엔진 [{e_key:<16}] -> 오염도: "
                f"{contamination_ratio:>5.2f}% (총 {outlier_cells:>3}개 비정상 좌표 검출)"
            )
    logger.info("  │")


def _log_outlier_refinement_summary(logger: Any, registry: dict[str, Any]) -> None:
    """4단계 이상치 정제 전략별 실험 버킷 생성 건수를 동적 집계해 로깅한다."""
    # 1. 정제 전략 접미사('_refine_{strategy}') 기준 Counter 동적 집계 출력
    if METRIC_KEY_OUTLIER_REFINEMENT not in registry:
        return
    refine_data = registry[METRIC_KEY_OUTLIER_REFINEMENT]
    total_buckets = len(refine_data)
    strategy_counts = Counter(
        key.rsplit("_refine_", 1)[-1] if "_refine_" in key else "unknown"
        for key in refine_data
    )

    logger.info("4. OUTLIER_REFINEMENT (이상치 실험 경로 사출 및 복원 국면)")
    logger.info(f"  ├── 총 병렬 분기 사출 완료된 최종 전처리 실험 우주 버킷 본수 : {total_buckets} 종")
    items = list(strategy_counts.items())
    for idx, (strategy_name, count) in enumerate(items):
        prefix = "  └──" if idx == len(items) - 1 else "  ├──"
        logger.info(f"{prefix} 정제 전략 [{strategy_name}] 사출 버킷 : {count} 종")
