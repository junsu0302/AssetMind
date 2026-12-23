"""Gold 전처리 태스크 체인의 순차 실행과 요약 정산을 오케스트레이션하는 서비스 계층."""

import json
import threading
from collections import Counter
from collections.abc import Collection, Sequence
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
from src.preprocessor.tasks._common import (
    DEFAULT_IQR_MIN_PERIODS,
    HIDDEN_ZERO_EPSILON,
    POSITIVE_PRICE_SUFFIXES,
    QUARTILE_LOWER,
    QUARTILE_UPPER,
    _run_causal_price_return_iqr,
    compute_gap_threshold_days,
    identify_hidden_zero_mask,
    is_positive_price_column,
)
from src.preprocessor.tasks.missing_value.kalman_imputer import _filter_univariate_series
from src.preprocessor.tasks.missing_value_imputation import build_holiday_row_mask

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# 단계별 실행 요약 메트릭 레지스트리 키
METRIC_KEY_MISSING_DIAGNOSIS: str = "MISSING_VALUE_DIAGNOSIS"  # 결측치 진단 요약 메트릭 키
METRIC_KEY_MISSING_IMPUTATION: str = "MISSING_VALUE_IMPUTATION"  # 결측치 보간 요약 메트릭 키
METRIC_KEY_OUTLIER_DIAGNOSIS: str = "OUTLIER_DIAGNOSIS"  # 이상치 진단 요약 메트릭 키
METRIC_KEY_OUTLIER_REFINEMENT: str = "OUTLIER_REFINEMENT"  # 이상치 정제 요약 메트릭 키

# 구간 전처리 경량 진단 프레임 컬럼 계약
_RANGE_DIAGNOSTIC_COLS: tuple[str, ...] = (  # 평가 거래일별 전처리 진단 요약 7컬럼 고정 순서
    "total_feature_count",
    "missing_feature_ratio",
    "long_missing_feature_count",
    "imputed_feature_count",
    "clipped_feature_count",
    "target_sample_weight",
    "long_missing_features",
)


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

    @property
    def lookback_window_size(self) -> int:
        """결측 진단 및 인과 슬라이딩 전처리에 사용하는 과거 룩백 윈도우 크기(거래일)를 반환한다.

        Returns:
            int: 설정된 과거 룩백 윈도우 거래일 수.
        """
        # 1. 설정의 결측 진단 룩백 윈도우 크기 반환
        return self._config.missing_value_diagnosis.lookback_window_size

    @log_decorator()
    def execute_preprocessing_job(
        self,
        market_data: pd.DataFrame,
        *,
        skip_outlier_cols: Collection[str] = (),
    ) -> dict[str, Any]:
        """4단계 전처리 태스크를 순차 실행해 목표일 기준 정제 버킷과 2개 통계 마스크를 반환한다.

        Args:
            market_data (pd.DataFrame): 룩백 윈도우 기간의 시계열 가격 데이터프레임.
            skip_outlier_cols (Collection[str], optional): 1·2단계 결측 진단·보간은 정상 적용하되
                3·4단계 이상치 진단·정제에서 보호할 컬럼명 컬렉션(비일간 거시 스텝 시리즈,
                달력 플래그 등). 기본값은 빈 튜플.

        Returns:
            dict[str, Any]: 목표 거래일(마지막 행)로 슬라이싱된 정제 버킷 및 마스크 딕셔너리.

        Raises:
            PreprocessorServiceError: 입력 형식 오류 또는 체인 오케스트레이션 중 예외 발생 시.
            PreprocessorError: 하위 수리 연산 태스크가 발생시킨 도메인 예외 전파.
        """
        # 1. 입력 데이터프레임 타입·공백 및 이상치 보호 컬럼 컬렉션 사전 검증 (Fail-Fast)
        _validate_input_dataframe(market_data)
        skip_set = _normalize_skip_outlier_cols(skip_outlier_cols)
        run_metrics: dict[str, Any] = {}

        try:
            # 2. 4단계 전처리 파이프라인(결측 진단 → 보간 → 이상치 진단 → 정제) 순차 실행
            current_df = market_data.copy()
            diagnosis_report = self._tasks.missing_diagnosis.execute(current_df)
            run_metrics[METRIC_KEY_MISSING_DIAGNOSIS] = diagnosis_report

            imputation_artifacts = self._tasks.missing_imputation.execute(
                current_df, diagnosis_report
            )
            run_metrics[METRIC_KEY_MISSING_IMPUTATION] = imputation_artifacts[
                "imputation_summary_report"
            ]

            outlier_report, refinement_result = _execute_outlier_stages(
                imputation_artifacts=imputation_artifacts,
                full_index=current_df.index,
                holiday_timestamps=diagnosis_report.get("market_holiday_timestamps", []),
                outlier_diagnosis=self._tasks.outlier_diagnosis,
                outlier_refinement=self._tasks.outlier_refinement,
                skip_outlier_cols=skip_set,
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
                artifact_key: df.iloc[[-1]] for artifact_key, df in final_artifacts.items()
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

    @log_decorator()
    def execute_preprocessing_range(
        self,
        full_df: pd.DataFrame,
        eval_positions: Sequence[int] | None = None,
        *,
        skip_outlier_cols: Collection[str] = (),
    ) -> dict[str, Any]:
        """평가 구간 각 거래일에 대해 직전 ``lookback + 1``행 인과 슬라이딩 전처리를 일괄 수행한다.

        표준 운영 단일 정책(``locf`` + ``iqr`` + ``clipping``)이고 전 컬럼이 ``float64``이며
        해당 윈도우에 시장 공통 휴장일이 0건인 경우 벡터화 고속 경로(Fast-Path)를 적용한다.
        다중 전략 조합, 비-``float64`` 스키마, 또는 공통 휴장일이 존재하는 윈도우는 기존 4단계
        태스크 체인 일반 경로로 안전 폴백하여 1일 루프 결과와 수치 동치를 보장한다.

        Args:
            full_df (pd.DataFrame): 룩백 구간을 포함한 전체 시계열 피처 데이터프레임.
            eval_positions (Sequence[int] | None, optional): 전처리 결과를 산출할 0-based 행 위치
                목록(오름차순). ``None``이면 전 행(``range(len(full_df))``)을 대상으로 실행한다.
            skip_outlier_cols (Collection[str], optional): 3·4단계 이상치 진단·정제에서 보호할
                컬럼명 컬렉션. 기본값은 빈 튜플.

        Returns:
            dict[str, Any]: ``"refined_df"``(평가 행 대표 정제 피처 DataFrame)와
                ``"diagnostics"``(평가 행별 7컬럼 경량 진단 요약 DataFrame) 딕셔너리.

        Raises:
            EmptyInputDataError: ``full_df``가 비어 있는 경우.
            PreprocessorServiceError: 입력 타입·위치 범위·컬렉션 계약 위반 또는 실행 오류 시.
            PreprocessorError: 하위 수리 연산 태스크가 발생시킨 도메인 예외 전파.
        """
        # 1. 입력 프레임·평가 위치·보호 컬럼 계약 사전 검증 및 빈 평가 구간 조기 반환
        _validate_input_dataframe(full_df)
        skip_set = _normalize_skip_outlier_cols(skip_outlier_cols)
        positions = _resolve_eval_positions(eval_positions, row_count=len(full_df))
        if positions.size == 0:
            empty_index = full_df.index[positions]
            return {
                "refined_df": full_df.iloc[positions].copy(),
                "diagnostics": _build_empty_diagnostics_frame(empty_index),
            }

        try:
            # 2. 표준 단일 정책·float64 고속 경로 적격 판별 후 고속 벡터화 또는 일반 경로 실행
            if _is_range_fast_path_eligible(self._config, full_df):
                return _execute_range_fast_path(
                    full_df=full_df,
                    positions=positions,
                    skip_set=skip_set,
                    config=self._config,
                    tasks=self._tasks,
                )
            return _execute_range_general_path(
                full_df=full_df,
                positions=positions,
                skip_set=skip_set,
                lookback_window_size=self._config.missing_value_diagnosis.lookback_window_size,
                tasks=self._tasks,
            )
        except PreprocessorError:
            raise
        except Exception as original_exception:
            raise PreprocessorServiceError(
                message="PreprocessorService 인과 구간 전처리(execute_preprocessing_range) 실행 중 시스템 오류가 감지되었습니다.",
                original_exception=original_exception,
            ) from original_exception

    def log_preprocessing_summary(self) -> None:
        """누적된 4단계 전처리 실행 메트릭 레지스트리 스냅샷을 구조화 요약 로그로 출력한다."""
        # 1. 락 하에 메트릭 스냅샷 확보 및 부재 시 조기 반환
        with self._metrics_lock:
            metrics_snapshot = dict(self._job_metrics_registry)

        if not metrics_snapshot:
            self._logger.warning(
                "레지스트리 허브 내부에 정산 발표할 전처리 실행 metrics 메타데이터가 존재하지 않습니다."
            )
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
def _validate_input_dataframe(df: Any) -> None:
    """입력 데이터프레임의 타입과 비공백 계약을 Fail-Fast 검증한다."""
    # 1. DataFrame 타입 확인 후 빈 프레임 차단
    if not isinstance(df, pd.DataFrame):
        raise PreprocessorServiceError(
            message="서비스 레이어로 주입된 입력 데이터 매트릭스가 유효한 pd.DataFrame 구조가 아닙니다."
        )
    if df.empty:
        raise EmptyInputDataError(message="전처리 입력 데이터프레임이 비어 있습니다.")


def _normalize_skip_outlier_cols(skip_outlier_cols: Collection[str]) -> frozenset[str]:
    """이상치 보호 컬럼 컬렉션을 검증하고 O(1) 조회용 frozenset으로 정규화한다."""
    # 1. 단일 문자열·바이트열 및 비컬렉션 오입력 차단 후 불변 집합 변환
    if isinstance(skip_outlier_cols, (str, bytes, bytearray)) or not isinstance(
        skip_outlier_cols, Collection
    ):
        raise PreprocessorServiceError(
            message="skip_outlier_cols는 단일 문자열/바이트열이 아닌 컬럼명 컬렉션이어야 합니다."
        )
    return frozenset(skip_outlier_cols)


def _resolve_eval_positions(
    eval_positions: Sequence[int] | None,
    *,
    row_count: int,
) -> np.ndarray:
    """평가 대상 0-based 행 위치 목록을 검증해 1차원 정수 배열로 정규화한다."""
    # 1. None 입력은 전체 행 범위로 확장하고 시퀀스/1D 배열 외 오입력·bool·범위 이탈 차단
    if eval_positions is None:
        return np.arange(row_count, dtype=np.intp)
    if isinstance(eval_positions, (str, bytes, bytearray)) or not isinstance(
        eval_positions, (Sequence, np.ndarray)
    ):
        raise PreprocessorServiceError(
            message="eval_positions는 정수 시퀀스(또는 1차원 배열)여야 합니다."
        )
    if isinstance(eval_positions, np.ndarray) and eval_positions.ndim != 1:
        raise PreprocessorServiceError(
            message=f"eval_positions 배열은 1차원이어야 합니다 (입력 차원: {eval_positions.ndim})."
        )

    validated: list[int] = []
    for raw_pos in eval_positions:
        if isinstance(raw_pos, (bool, np.bool_)) or not isinstance(raw_pos, (int, np.integer)):
            raise PreprocessorServiceError(
                message=f"eval_positions 원소는 정수여야 합니다 (입력값: {raw_pos!r})."
            )
        pos = int(raw_pos)
        if pos < 0 or pos >= row_count:
            raise PreprocessorServiceError(
                message=f"eval_positions 원소({pos})가 유효 범위 [0, {row_count - 1}]를 벗어났습니다."
            )
        validated.append(pos)
    return np.asarray(validated, dtype=np.intp)


def _is_range_fast_path_eligible(
    config: PreprocessingConfig,
    full_df: pd.DataFrame,
) -> bool:
    """표준 단일 운영 정책과 순수 float64 고유 컬럼 구조의 고속 경로 적격 여부를 판별한다."""
    # 1. 표준 단일 전략 조합(locf + iqr + clipping) 활성화 여부 확인
    imp_cfg = config.missing_value_imputation
    out_diag_cfg = config.outlier_diagnosis
    out_ref_cfg = config.outlier_refinement
    is_single_standard = (
        imp_cfg.locf.enabled
        and not imp_cfg.log_return.enabled
        and not imp_cfg.moving_average.enabled
        and out_diag_cfg.iqr.enabled
        and not out_diag_cfg.zscore.enabled
        and not out_diag_cfg.isolation_forest.enabled
        and out_ref_cfg.clipping.enabled
        and not out_ref_cfg.masking.enabled
    )
    if not is_single_standard or full_df.shape[1] == 0 or not full_df.columns.is_unique:
        return False

    # 2. 모든 컬럼이 표준 NumPy float64인 경우에만 무손실 벡터화 고속 경로 허용
    float64_dtype = np.dtype(np.float64)
    return all(dtype == float64_dtype for dtype in full_df.dtypes)


def _execute_range_fast_path(
    *,
    full_df: pd.DataFrame,
    positions: np.ndarray,
    skip_set: frozenset[str],
    config: PreprocessingConfig,
    tasks: PreprocessorTasks,
) -> dict[str, Any]:
    """표준 단일 정책(locf+iqr+clipping)에 대해 벡터화 고속 경로와 휴장일 안전 폴백을 실행한다."""
    # 1. 전체 행렬의 원시 결측(NaN | 가격 숨은 0)·누적합·휴장일 마스크 및 컬럼 분할을 1회 선계산
    n_rows, n_cols = full_df.shape
    col_names = tuple(full_df.columns)
    col_name_strs = tuple(str(col) for col in col_names)
    raw_vals = full_df.to_numpy(dtype=np.float64, copy=False)

    is_price_col = np.fromiter(
        (is_positive_price_column(col, POSITIVE_PRICE_SUFFIXES) for col in col_names),
        dtype=bool,
        count=n_cols,
    )
    is_skip_col = np.fromiter(
        (col in skip_set for col in col_names),
        dtype=bool,
        count=n_cols,
    )
    active_level_idx = np.flatnonzero(~is_skip_col & ~is_price_col)
    active_price_idx = np.flatnonzero(~is_skip_col & is_price_col)

    is_nan = np.isnan(raw_vals)
    hidden_zero = np.zeros_like(is_nan)
    if is_price_col.any():
        price_cols_idx = np.flatnonzero(is_price_col)
        price_vals = raw_vals[:, price_cols_idx]
        hidden_zero[:, price_cols_idx] = (~np.isnan(price_vals)) & (
            np.abs(price_vals) < HIDDEN_ZERO_EPSILON
        )
    raw_missing = is_nan | hidden_zero
    normalized_vals = raw_vals.copy()
    if hidden_zero.any():
        normalized_vals[hidden_zero] = np.nan

    missing_cumsum = np.empty((n_rows + 1, n_cols), dtype=np.int32)
    missing_cumsum[0] = 0
    np.cumsum(raw_missing, axis=0, out=missing_cumsum[1:])

    co_missing_ratio = config.missing_value_diagnosis.co_missing_threshold_ratio
    row_missing_counts = raw_missing.sum(axis=1)
    is_holiday_row = (row_missing_counts / float(n_cols)) >= co_missing_ratio

    # 2. 전처리 파라미터 및 출력 버퍼 초기화
    lookback = config.missing_value_diagnosis.lookback_window_size
    window_len = lookback + 1
    short_ratio = config.gap_thresholds.short_ratio
    medium_ratio = config.gap_thresholds.medium_ratio
    q_var = config.missing_value_imputation.kalman.transition_covariance
    r_var = config.missing_value_imputation.kalman.observation_covariance
    detect_mult = float(config.outlier_diagnosis.iqr.multiplier)
    refine_mult = float(config.outlier_refinement.clipping.multiplier)
    denom = float(max(n_cols, 1))

    n_eval = int(positions.size)
    out_refined = np.empty((n_eval, n_cols), dtype=np.float64)
    total_counts = np.full(n_eval, n_cols, dtype=np.int32)
    missing_ratios = np.empty(n_eval, dtype=np.float64)
    long_counts = np.empty(n_eval, dtype=np.int32)
    imputed_counts = np.empty(n_eval, dtype=np.int32)
    clipped_counts = np.empty(n_eval, dtype=np.int32)
    sample_weights = np.empty(n_eval, dtype=np.float64)
    long_features_json: list[str] = []

    # 3. 평가 거래일별 인과 슬라이딩 윈도우 정제(공통 휴장일 포함 시 일반 경로 안전 폴백)
    for out_idx, pos in enumerate(positions.tolist()):
        win_start = max(0, pos - window_len + 1)
        win_end = pos + 1

        if is_holiday_row[win_start:win_end].any():
            win_df = full_df.iloc[win_start:win_end]
            refined_row, diag_row = _execute_single_window_general(
                win_df=win_df,
                raw_missing_last=raw_missing[pos],
                skip_set=skip_set,
                col_name_strs=col_name_strs,
                tasks=tasks,
            )
            out_refined[out_idx] = refined_row.to_numpy(dtype=np.float64, copy=False)
            missing_ratios[out_idx] = diag_row[0]
            long_counts[out_idx] = diag_row[1]
            imputed_counts[out_idx] = diag_row[2]
            clipped_counts[out_idx] = diag_row[3]
            sample_weights[out_idx] = diag_row[4]
            long_features_json.append(diag_row[5])
            continue

        win_vals = normalized_vals[win_start:win_end]
        win_len_actual = win_end - win_start
        win_missing_counts = missing_cumsum[win_end] - missing_cumsum[win_start]
        dirty_cols = np.flatnonzero(win_missing_counts > 0)

        # 3-1. 결측 1건 이상인 소수 컬럼만 1·2단계 진단·보간 실행 (정상 컬럼 95%+ 스킵)
        dirty_vals: np.ndarray | None = None
        long_global_cols = np.empty(0, dtype=np.intp)
        stage2_last = win_vals[-1].copy()
        if dirty_cols.size > 0:
            dirty_vals, long_global_cols = _compute_fast_stage2_dirty_window(
                win_vals=win_vals,
                win_missing=raw_missing[win_start:win_end],
                dirty_cols=dirty_cols,
                lookback_window_size=lookback,
                short_ratio=short_ratio,
                medium_ratio=medium_ratio,
                q_var=q_var,
                r_var=r_var,
            )
            stage2_last[dirty_cols] = dirty_vals[-1]

        # 3-2. 3·4단계 이상치 정제(비가격 벡터화 1회 사분위수 + 가격 축차 로그수익률 IQR)
        refined_last = stage2_last.copy()
        if active_level_idx.size > 0 and lookback >= DEFAULT_IQR_MIN_PERIODS and (win_len_actual - 1) >= DEFAULT_IQR_MIN_PERIODS:
            _apply_fast_level_iqr_clipping(
                win_vals=win_vals,
                dirty_cols=dirty_cols,
                dirty_vals=dirty_vals,
                active_level_idx=active_level_idx,
                stage2_last=stage2_last,
                refined_last=refined_last,
                detect_mult=detect_mult,
                refine_mult=refine_mult,
                min_periods=DEFAULT_IQR_MIN_PERIODS,
            )
        if active_price_idx.size > 0 and lookback >= DEFAULT_IQR_MIN_PERIODS:
            _apply_fast_price_iqr_clipping(
                win_vals=win_vals,
                dirty_cols=dirty_cols,
                dirty_vals=dirty_vals,
                active_price_idx=active_price_idx,
                refined_last=refined_last,
                detect_mult=detect_mult,
                refine_mult=refine_mult,
                window_size=lookback,
                min_periods=DEFAULT_IQR_MIN_PERIODS,
            )

        # 3-3. 정제 행 및 7종 경량 진단 지표 기록
        out_refined[out_idx] = refined_last
        raw_miss_last = raw_missing[pos]
        long_count = int(long_global_cols.size)
        missing_ratios[out_idx] = float(row_missing_counts[pos]) / denom
        long_counts[out_idx] = long_count
        imputed_counts[out_idx] = int((raw_miss_last & (~np.isnan(stage2_last))).sum())
        changed_mask = (np.isnan(stage2_last) != np.isnan(refined_last)) | (
            (~np.isnan(stage2_last)) & (stage2_last != refined_last)
        )
        clipped_counts[out_idx] = int(changed_mask.sum())
        sample_weights[out_idx] = 1.0 - (long_count / denom)
        if long_count == 0:
            long_features_json.append("[]")
        else:
            sorted_long = sorted(col_name_strs[idx] for idx in long_global_cols.tolist())
            long_features_json.append(json.dumps(sorted_long, ensure_ascii=False))

    # 4. 평가 인덱스·원본 컬럼 메타데이터를 보존한 최종 반환 딕셔너리 조립
    out_index = full_df.index[positions]
    refined_df = pd.DataFrame(out_refined, index=out_index, columns=full_df.columns)
    diagnostics_df = _build_diagnostics_frame(
        index=out_index,
        total_counts=total_counts,
        missing_ratios=missing_ratios,
        long_counts=long_counts,
        imputed_counts=imputed_counts,
        clipped_counts=clipped_counts,
        sample_weights=sample_weights,
        long_features_json=long_features_json,
    )
    return {"refined_df": refined_df, "diagnostics": diagnostics_df}


def _execute_range_general_path(
    *,
    full_df: pd.DataFrame,
    positions: np.ndarray,
    skip_set: frozenset[str],
    lookback_window_size: int,
    tasks: PreprocessorTasks,
) -> dict[str, Any]:
    """다중 전략 조합이나 혼합 dtype 입력에 대해 4단계 태스크 체인으로 구간 인과 전처리를 수행한다."""
    # 1. 전체 입력의 원시 결측(NaN | 가격 숨은 0) 매트릭스 1회 산출 및 출력 누적 버퍼 준비
    n_cols = full_df.shape[1]
    col_name_strs = tuple(str(col) for col in full_df.columns)
    raw_missing_matrix = _compute_raw_missing_matrix(full_df)
    window_len = lookback_window_size + 1

    n_eval = int(positions.size)
    refined_rows: list[pd.DataFrame] = []
    total_counts = np.full(n_eval, n_cols, dtype=np.int32)
    missing_ratios = np.empty(n_eval, dtype=np.float64)
    long_counts = np.empty(n_eval, dtype=np.int32)
    imputed_counts = np.empty(n_eval, dtype=np.int32)
    clipped_counts = np.empty(n_eval, dtype=np.int32)
    sample_weights = np.empty(n_eval, dtype=np.float64)
    long_features_json: list[str] = []

    # 2. 평가 위치별 직전 window_len행 슬라이스 4단계 정제 및 진단 집계
    for out_idx, pos in enumerate(positions.tolist()):
        win_start = max(0, pos - window_len + 1)
        win_df = full_df.iloc[win_start : pos + 1]
        refined_row_series, diag_row = _execute_single_window_general(
            win_df=win_df,
            raw_missing_last=raw_missing_matrix[pos],
            skip_set=skip_set,
            col_name_strs=col_name_strs,
            tasks=tasks,
            return_frame_row=True,
        )
        refined_rows.append(refined_row_series)
        missing_ratios[out_idx] = diag_row[0]
        long_counts[out_idx] = diag_row[1]
        imputed_counts[out_idx] = diag_row[2]
        clipped_counts[out_idx] = diag_row[3]
        sample_weights[out_idx] = diag_row[4]
        long_features_json.append(diag_row[5])

    # 3. 1행 결과 결합(ExtensionDtype·columns.name 보존) 및 7컬럼 진단 프레임 반환
    out_index = full_df.index[positions]
    refined_df = pd.concat(refined_rows, axis=0)
    refined_df.index = out_index
    refined_df.columns = full_df.columns
    diagnostics_df = _build_diagnostics_frame(
        index=out_index,
        total_counts=total_counts,
        missing_ratios=missing_ratios,
        long_counts=long_counts,
        imputed_counts=imputed_counts,
        clipped_counts=clipped_counts,
        sample_weights=sample_weights,
        long_features_json=long_features_json,
    )
    return {"refined_df": refined_df, "diagnostics": diagnostics_df}


def _execute_single_window_general(
    *,
    win_df: pd.DataFrame,
    raw_missing_last: np.ndarray,
    skip_set: frozenset[str],
    col_name_strs: tuple[str, ...],
    tasks: PreprocessorTasks,
    return_frame_row: bool = False,
) -> tuple[Any, tuple[float, int, int, int, float, str]]:
    """단일 슬라이딩 윈도우에 기존 4단계 태스크 체인을 실행하고 말단 행 결과와 진단 튜플을 반환한다."""
    # 1. 4단계 태스크 순차 실행 및 대표 정제 버킷·대응 2단계 보간 버킷 선별
    current_df = win_df.copy()
    diagnosis_report = tasks.missing_diagnosis.execute(current_df)
    imputation_artifacts = tasks.missing_imputation.execute(current_df, diagnosis_report)
    outlier_report, refinement_result = _execute_outlier_stages(
        imputation_artifacts=imputation_artifacts,
        full_index=current_df.index,
        holiday_timestamps=diagnosis_report.get("market_holiday_timestamps", []),
        outlier_diagnosis=tasks.outlier_diagnosis,
        outlier_refinement=tasks.outlier_refinement,
        skip_outlier_cols=skip_set,
    )

    rep_key = next(iter(refinement_result))
    refined_bucket = refinement_result[rep_key]
    source_matchers = _build_source_bucket_matchers(outlier_report, imputation_artifacts)
    stage2_bucket = _resolve_source_bucket_df(rep_key, imputation_artifacts, source_matchers)

    # 2. 말단 평가일 기준 7종 경량 진단 지표 계산
    n_cols = len(col_name_strs)
    denom = float(max(n_cols, 1))
    missing_ratio = float(raw_missing_last.sum()) / denom

    long_mask_last = (
        imputation_artifacts["missing_indicator_mask"].iloc[-1].astype(bool).to_numpy()
    )
    long_count = int(long_mask_last.sum())

    stage2_last = (
        stage2_bucket.iloc[-1] if stage2_bucket is not None else refined_bucket.iloc[-1]
    )
    refined_last = refined_bucket.iloc[-1]
    imputed_count = int((raw_missing_last & stage2_last.notna().to_numpy(dtype=bool)).sum())
    clipped_count = _count_changed_row_cells(stage2_last, refined_last)
    sample_weight = 1.0 - (long_count / denom)
    if long_count == 0:
        long_json = "[]"
    else:
        sorted_long = sorted(
            col_name_strs[idx] for idx in np.flatnonzero(long_mask_last).tolist()
        )
        long_json = json.dumps(sorted_long, ensure_ascii=False)

    row_output: Any = refined_bucket.iloc[[-1]] if return_frame_row else refined_last
    return row_output, (
        missing_ratio,
        long_count,
        imputed_count,
        clipped_count,
        sample_weight,
        long_json,
    )


def _compute_fast_stage2_dirty_window(
    *,
    win_vals: np.ndarray,
    win_missing: np.ndarray,
    dirty_cols: np.ndarray,
    lookback_window_size: int,
    short_ratio: float,
    medium_ratio: float,
    q_var: float,
    r_var: float,
) -> tuple[np.ndarray, np.ndarray]:
    """결측이 1건 이상 존재하는 소수 컬럼에 대해 1·2단계 진단·라우팅 보간을 벡터화 실행한다."""
    # 1. 대상 컬럼 슬라이스 추출 및 Cold Start 분기 처리(전방 채움 후 잔여 NaN만 장기 마스크)
    win_len = win_vals.shape[0]
    dirty_vals = win_vals[:, dirty_cols].copy()
    if win_len < lookback_window_size:
        _ffill_2d_inplace(dirty_vals)
        long_local = np.flatnonzero(np.isnan(dirty_vals[-1]))
        return dirty_vals, dirty_cols[long_local]

    # 2. 정상 윈도우: 컬럼별 최대 연속 결측 길이 산출 후 단기·중기·장기 라우팅 분류
    dirty_missing = win_missing[:, dirty_cols]
    d_count = dirty_cols.size
    cur_run = np.zeros(d_count, dtype=np.int32)
    max_runs = np.zeros(d_count, dtype=np.int32)
    for row_idx in range(win_len):
        row_miss = dirty_missing[row_idx]
        cur_run = np.where(row_miss, cur_run + 1, 0)
        np.maximum(max_runs, cur_run, out=max_runs)

    short_days = compute_gap_threshold_days(win_len, short_ratio)
    medium_days = compute_gap_threshold_days(win_len, medium_ratio)
    short_local = np.flatnonzero(max_runs <= short_days)
    medium_local = np.flatnonzero((max_runs > short_days) & (max_runs <= medium_days))
    long_local = np.flatnonzero(max_runs > medium_days)

    # 3. 단기(LOCF ffill)·중기(순수 전방 Kalman Filter + _apply_final_protection 동치 후행 ffill)·장기(NaN 격리) 적용
    if short_local.size > 0:
        short_block = dirty_vals[:, short_local]
        _ffill_2d_inplace(short_block)
        dirty_vals[:, short_local] = short_block

    if medium_local.size > 0:
        for local_idx in medium_local.tolist():
            dirty_vals[:, local_idx] = _apply_fast_kalman_column(
                dirty_vals[:, local_idx],
                q_var=q_var,
                r_var=r_var,
            )
        medium_block = dirty_vals[:, medium_local]
        if np.isnan(medium_block).any():
            _ffill_2d_inplace(medium_block)
            dirty_vals[:, medium_local] = medium_block

    if long_local.size == 0:
        return dirty_vals, np.empty(0, dtype=np.intp)
    last_long_local = long_local[dirty_missing[-1, long_local]]
    return dirty_vals, dirty_cols[last_long_local]


def _ffill_2d_inplace(values: np.ndarray) -> None:
    """2차원 float64 배열의 각 컬럼에 인과적 전방 채우기(ffill)를 제자리 적용한다."""
    # 1. 행 축 순차 순회로 직전 비-NaN 관측치를 현재 NaN 위치에 전파(선행 NaN·±inf 보존)
    for row_idx in range(1, values.shape[0]):
        nan_mask = np.isnan(values[row_idx])
        if nan_mask.any():
            values[row_idx, nan_mask] = values[row_idx - 1, nan_mask]


def _apply_fast_kalman_column(
    column_values: np.ndarray,
    *,
    q_var: float,
    r_var: float,
) -> np.ndarray:
    """단일 float64 시계열에 KalmanImputer와 100% 동일한 비유한 정규화 및 순수 전방 칼만 보간을 적용한다."""
    # 1. 비유한값 NaN 정규화 후 첫 유효 관측 이후 결측 존재 시 공용 칼만 필터 헬퍼 위임
    series = column_values.copy()
    series[~np.isfinite(series)] = np.nan
    nan_mask = np.isnan(series)
    valid_indices = np.flatnonzero(~nan_mask)
    if valid_indices.size == 0:
        return series
    first_valid_index = int(valid_indices[0])
    if not nan_mask[first_valid_index + 1 :].any():
        return series
    with np.errstate(over="ignore", invalid="ignore"):
        filtered = _filter_univariate_series(
            series=series,
            first_valid_index=first_valid_index,
            q_var=q_var,
            r_var=r_var,
        )
    series[nan_mask] = filtered[nan_mask]
    return series


def _apply_fast_level_iqr_clipping(
    *,
    win_vals: np.ndarray,
    dirty_cols: np.ndarray,
    dirty_vals: np.ndarray | None,
    active_level_idx: np.ndarray,
    stage2_last: np.ndarray,
    refined_last: np.ndarray,
    detect_mult: float,
    refine_mult: float,
    min_periods: int,
) -> None:
    """비가격 수치 컬럼 전체의 직전 과거 윈도우 IQR 경계를 1회 벡터화 산출해 말단 행을 제자리 클리핑한다."""
    # 1. 2단계 보간이 반영된 직전 과거 행렬(win[:-1])에서 비가격 활성 컬럼 슬라이스 구성
    if dirty_vals is not None and dirty_cols.size > 0:
        past_full = win_vals[:-1].copy()
        past_full[:, dirty_cols] = dirty_vals[:-1]
        past_level = past_full[:, active_level_idx]
    else:
        past_level = win_vals[:-1, active_level_idx]

    past_len, n_level = past_level.shape
    finite_mask = np.isfinite(past_level)
    valid_counts = finite_mask.sum(axis=0)

    # 2. 전 행 유한(np.quantile)·부분 유한(np.nanquantile) 사분위수 및 IQR 경계 산출(오버플로 경고 차단)
    q1 = np.full(n_level, np.nan, dtype=np.float64)
    q3 = np.full(n_level, np.nan, dtype=np.float64)
    full_pos = np.flatnonzero(valid_counts == past_len)
    part_pos = np.flatnonzero((valid_counts >= min_periods) & (valid_counts < past_len))

    with np.errstate(over="ignore", invalid="ignore"):
        if full_pos.size > 0:
            q_full = np.quantile(
                past_level[:, full_pos], (QUARTILE_LOWER, QUARTILE_UPPER), axis=0
            )
            q1[full_pos] = q_full[0]
            q3[full_pos] = q_full[1]

        if part_pos.size > 0:
            part_mat = np.where(finite_mask[:, part_pos], past_level[:, part_pos], np.nan)
            q_part = np.nanquantile(part_mat, (QUARTILE_LOWER, QUARTILE_UPPER), axis=0)
            q1[part_pos] = q_part[0]
            q3[part_pos] = q_part[1]

        # 3. _compute_causal_level_iqr_bounds와 100% 동일한 유한/비유한·극소분산·오버플로 규칙 적용
        iqr = q3 - q1
        has_window_bounds = np.isfinite(q1) & np.isfinite(q3) & np.isfinite(iqr)
        det_raw_lower = q1 - (detect_mult * iqr)
        det_raw_upper = q3 + (detect_mult * iqr)
        det_finite_valid = (
            has_window_bounds
            & (iqr > HIDDEN_ZERO_EPSILON)
            & np.isfinite(det_raw_lower)
            & np.isfinite(det_raw_upper)
        )
        det_lower = np.where(
            has_window_bounds, np.where(det_finite_valid, det_raw_lower, q1), np.nan
        )
        det_upper = np.where(
            has_window_bounds, np.where(det_finite_valid, det_raw_upper, q3), np.nan
        )

    cur_level = stage2_last[active_level_idx]
    cur_finite = np.isfinite(cur_level)
    cur_inf = np.isinf(cur_level)
    is_outlier = (
        det_finite_valid & cur_finite & ((cur_level < det_lower) | (cur_level > det_upper))
    ) | (has_window_bounds & cur_inf)
    if not is_outlier.any():
        return

    # 4. 탐지 배수와 정제 배수가 다르면 정제 전용 경계를 산출해 이상치 좌표만 클리핑 반영
    if detect_mult == refine_mult:
        ref_lower, ref_upper, ref_finite_valid = det_lower, det_upper, det_finite_valid
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            ref_raw_lower = q1 - (refine_mult * iqr)
            ref_raw_upper = q3 + (refine_mult * iqr)
            ref_finite_valid = (
                has_window_bounds
                & (iqr > HIDDEN_ZERO_EPSILON)
                & np.isfinite(ref_raw_lower)
                & np.isfinite(ref_raw_upper)
            )
            ref_lower = np.where(
                has_window_bounds, np.where(ref_finite_valid, ref_raw_lower, q1), np.nan
            )
            ref_upper = np.where(
                has_window_bounds, np.where(ref_finite_valid, ref_raw_upper, q3), np.nan
            )

    apply_mask = is_outlier & ((ref_finite_valid & cur_finite) | (has_window_bounds & cur_inf))
    if apply_mask.any():
        clipped = np.clip(cur_level[apply_mask], ref_lower[apply_mask], ref_upper[apply_mask])
        refined_last[active_level_idx[apply_mask]] = clipped


def _apply_fast_price_iqr_clipping(
    *,
    win_vals: np.ndarray,
    dirty_cols: np.ndarray,
    dirty_vals: np.ndarray | None,
    active_price_idx: np.ndarray,
    refined_last: np.ndarray,
    detect_mult: float,
    refine_mult: float,
    window_size: int,
    min_periods: int,
) -> None:
    """양수 필수 가격 컬럼에 공용 축차 로그수익률 IQR 엔진을 재사용해 말단 행을 정제한다."""
    # 1. 결측 보간 컬럼 위치 맵 및 동일 배수 1패스 마스크 준비
    dirty_lookup = (
        {int(col_idx): local_idx for local_idx, col_idx in enumerate(dirty_cols.tolist())}
        if dirty_vals is not None and dirty_cols.size > 0
        else {}
    )
    all_true_mask = (
        np.ones(win_vals.shape[0], dtype=bool) if detect_mult == refine_mult else None
    )

    # 2. 가격 컬럼별 축차 로그수익률 인과 IQR 정제 실행 및 말단 값 반영
    for col_idx in active_price_idx.tolist():
        local_idx = dirty_lookup.get(col_idx)
        col_window = (
            dirty_vals[:, local_idx]
            if local_idx is not None and dirty_vals is not None
            else win_vals[:, col_idx]
        )
        if all_true_mask is not None:
            _, refined_arr, modified = _run_causal_price_return_iqr(
                col_window,
                all_true_mask,
                multiplier=detect_mult,
                window_size=window_size,
                min_periods=min_periods,
            )
        else:
            det_mask, _, _ = _run_causal_price_return_iqr(
                col_window,
                None,
                multiplier=detect_mult,
                window_size=window_size,
                min_periods=min_periods,
            )
            _, refined_arr, modified = _run_causal_price_return_iqr(
                col_window,
                det_mask,
                multiplier=refine_mult,
                window_size=window_size,
                min_periods=min_periods,
            )
        if modified:
            refined_last[col_idx] = refined_arr[-1]


def _compute_raw_missing_matrix(df: pd.DataFrame) -> np.ndarray:
    """명시적 결측(NaN/NA)과 양수 필수 가격 숨은 0 결측을 통합 2D bool 배열로 산출한다."""
    # 1. 공용 숨은 0 마스크와 명시적 isna를 논리합 결합해 NumPy 2D bool 배열 반환
    explicit_na = df.isna().to_numpy(dtype=bool, na_value=True)
    hidden_zero = identify_hidden_zero_mask(
        df, price_suffixes=POSITIVE_PRICE_SUFFIXES
    ).to_numpy(dtype=bool, na_value=False)
    return explicit_na | hidden_zero


def _count_changed_row_cells(before_row: pd.Series, after_row: pd.Series) -> int:
    """2단계 보간 말단 행 대비 4단계 이상치 정제 후 값이 변경된 피처 개수를 집계한다."""
    # 1. 결측 상태 전이 또는 양쪽 유효값의 불일치 좌표를 안전하게 집계
    changed = 0
    for before_val, after_val in zip(before_row.tolist(), after_row.tolist(), strict=True):
        before_na = bool(pd.isna(before_val))
        after_na = bool(pd.isna(after_val))
        if before_na and after_na:
            continue
        if before_na != after_na or before_val != after_val:
            changed += 1
    return changed


def _build_diagnostics_frame(
    *,
    index: pd.Index,
    total_counts: np.ndarray,
    missing_ratios: np.ndarray,
    long_counts: np.ndarray,
    imputed_counts: np.ndarray,
    clipped_counts: np.ndarray,
    sample_weights: np.ndarray,
    long_features_json: list[str],
) -> pd.DataFrame:
    """구간 전처리 경량 진단 7컬럼 DataFrame을 고정 스키마·dtype으로 조립한다."""
    # 1. _RANGE_DIAGNOSTIC_COLS 고정 순서와 정확한 dtype으로 진단 프레임 생성
    return pd.DataFrame(
        {
            _RANGE_DIAGNOSTIC_COLS[0]: total_counts,
            _RANGE_DIAGNOSTIC_COLS[1]: missing_ratios,
            _RANGE_DIAGNOSTIC_COLS[2]: long_counts,
            _RANGE_DIAGNOSTIC_COLS[3]: imputed_counts,
            _RANGE_DIAGNOSTIC_COLS[4]: clipped_counts,
            _RANGE_DIAGNOSTIC_COLS[5]: sample_weights,
            _RANGE_DIAGNOSTIC_COLS[6]: pd.Series(long_features_json, index=index, dtype="object"),
        },
        index=index,
    )


def _build_empty_diagnostics_frame(index: pd.Index) -> pd.DataFrame:
    """빈 평가 구간에 대응하는 7컬럼 경량 진단 빈 DataFrame을 정확한 dtype으로 생성한다."""
    # 1. 고정 7컬럼 스키마와 정확한 dtype을 갖춘 빈 진단 프레임 반환
    return pd.DataFrame(
        {
            _RANGE_DIAGNOSTIC_COLS[0]: pd.Series(dtype="int32", index=index),
            _RANGE_DIAGNOSTIC_COLS[1]: pd.Series(dtype="float64", index=index),
            _RANGE_DIAGNOSTIC_COLS[2]: pd.Series(dtype="int32", index=index),
            _RANGE_DIAGNOSTIC_COLS[3]: pd.Series(dtype="int32", index=index),
            _RANGE_DIAGNOSTIC_COLS[4]: pd.Series(dtype="int32", index=index),
            _RANGE_DIAGNOSTIC_COLS[5]: pd.Series(dtype="float64", index=index),
            _RANGE_DIAGNOSTIC_COLS[6]: pd.Series(dtype="object", index=index),
        },
        index=index,
    )


def _execute_outlier_stages(
    *,
    imputation_artifacts: dict[str, Any],
    full_index: pd.Index,
    holiday_timestamps: Sequence[Any],
    outlier_diagnosis: Any,
    outlier_refinement: Any,
    skip_outlier_cols: frozenset[str] = frozenset(),
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, pd.DataFrame]]:
    """휴장일 격리와 이상치 보호 컬럼 제외를 반영해 3·4단계 이상치 진단·정제를 실행하고 전체 축으로 복원한다."""
    # 1. 이상치 보호 컬럼(skip_outlier_cols)이 실제 프레임에 존재하면 활성 컬럼만 추출해 3·4단계 격리 실행
    ref_bucket = next(
        (
            val
            for key, val in imputation_artifacts.items()
            if key.startswith("bucket_") and isinstance(val, pd.DataFrame)
        ),
        None,
    )
    has_present_skips = ref_bucket is not None and bool(skip_outlier_cols) and any(
        col in skip_outlier_cols for col in ref_bucket.columns
    )
    stage_artifacts = (
        {
            key: value.loc[:, [col for col in value.columns if col not in skip_outlier_cols]]
            for key, value in imputation_artifacts.items()
            if key.startswith("bucket_") and isinstance(value, pd.DataFrame)
        }
        if has_present_skips
        else imputation_artifacts
    )

    # 2. 휴장일이 없거나 전 행이 휴장일이면 전체 행 경로, 아니면 비휴장 영업일 격리 후 복원
    holiday_mask = build_holiday_row_mask(full_index, holiday_timestamps)
    trading_mask = ~holiday_mask
    if not holiday_mask.any() or not trading_mask.any():
        outlier_report = outlier_diagnosis.execute(stage_artifacts)
        refinement_result = outlier_refinement.execute(stage_artifacts, outlier_report)
    else:
        trading_imputation_artifacts = {
            key: value.loc[trading_mask]
            for key, value in stage_artifacts.items()
            if key.startswith("bucket_") and isinstance(value, pd.DataFrame)
        }
        trading_outlier_report = outlier_diagnosis.execute(trading_imputation_artifacts)
        trading_refinement_result = outlier_refinement.execute(
            trading_imputation_artifacts,
            trading_outlier_report,
        )
        outlier_report = _restore_outlier_report_with_holidays(
            trading_outlier_report,
            full_index=full_index,
            holiday_mask=holiday_mask,
        )
        refinement_result = _restore_refinement_result_with_holidays(
            trading_refinement_result,
            trading_outlier_report=trading_outlier_report,
            imputation_artifacts=stage_artifacts,
            full_index=full_index,
            holiday_mask=holiday_mask,
        )

    # 3. 이상치 보호 컬럼이 제외되었던 경우 False 마스크·2단계 보간 원값으로 원래 컬럼 순서 복원
    if has_present_skips and ref_bucket is not None:
        return _restore_skipped_outlier_columns(
            outlier_report=outlier_report,
            refinement_result=refinement_result,
            imputation_artifacts=imputation_artifacts,
            full_columns=ref_bucket.columns,
            full_index=full_index,
        )
    return outlier_report, refinement_result


def _restore_skipped_outlier_columns(
    *,
    outlier_report: dict[str, dict[str, pd.DataFrame]],
    refinement_result: dict[str, pd.DataFrame],
    imputation_artifacts: dict[str, Any],
    full_columns: pd.Index,
    full_index: pd.Index,
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, pd.DataFrame]]:
    """이상치 3·4단계에서 보호된 컬럼을 False 마스크와 2단계 보간 원값으로 원래 컬럼 순서에 복원한다."""
    # 1. 이상치 마스크 리포트 복원(보호 컬럼은 전 행 False 강제)
    n_rows = len(full_index)
    false_col = np.zeros(n_rows, dtype=bool)
    restored_report: dict[str, dict[str, pd.DataFrame]] = {}
    for bucket_key, engines in outlier_report.items():
        restored_engines: dict[str, pd.DataFrame] = {}
        for engine_key, active_mask_df in engines.items():
            active_cols = set(active_mask_df.columns)
            mask_data = {
                col: (active_mask_df[col].to_numpy(dtype=bool, copy=False) if col in active_cols else false_col)
                for col in full_columns
            }
            restored_mask = pd.DataFrame(mask_data, index=full_index, columns=full_columns, dtype=bool)
            restored_engines[engine_key] = restored_mask
        restored_report[bucket_key] = restored_engines

    # 2. 정제 버킷 복원(보호 컬럼은 대응 2단계 보간 버킷의 원값·ExtensionDtype 그대로 보존)
    source_matchers = _build_source_bucket_matchers(restored_report, imputation_artifacts)
    restored_refinement: dict[str, pd.DataFrame] = {}
    for artifact_key, active_refined_df in refinement_result.items():
        source_imputed_df = _resolve_source_bucket_df(
            artifact_key, imputation_artifacts, source_matchers
        )
        active_cols = set(active_refined_df.columns)
        col_data: dict[Any, Any] = {}
        for col in full_columns:
            if col in active_cols:
                col_data[col] = active_refined_df[col].array
            elif source_imputed_df is not None and col in source_imputed_df.columns:
                col_data[col] = source_imputed_df[col].array
        restored_refinement[artifact_key] = pd.DataFrame(
            col_data,
            index=full_index,
            columns=full_columns,
        )

    return restored_report, restored_refinement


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


def _resolve_source_bucket_df(
    artifact_key: str,
    imputation_artifacts: dict[str, Any],
    source_matchers: Sequence[tuple[str, pd.DataFrame]],
) -> pd.DataFrame | None:
    """정제 아티팩트 키에 대응하는 2단계 보간 원천 DataFrame을 직접·최장 접두사 매칭으로 조회한다."""
    # 1. 직접 키 일치 우선 조회 후 최장 접두사 매처 폴백
    direct_source = imputation_artifacts.get(artifact_key)
    if isinstance(direct_source, pd.DataFrame):
        return direct_source
    return next(
        (src_df for prefix, src_df in source_matchers if artifact_key.startswith(prefix)),
        None,
    )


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
        source_imputed_df = _resolve_source_bucket_df(
            artifact_key, imputation_artifacts, source_matchers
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
                base_series = base_series.where(
                    ~use_source_mask, source_col.reset_index(drop=True)
                )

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
    logger.info(
        f"  ├── 단기 결측 처리 자산 수 (LOCF/LogReturn/MA 병렬 분기)  : {short_count} 종"
    )
    logger.info(f"  ├── 중기 결측 처리 자산 수 (단변량 전방 Kalman Filter)    : {medium_count} 종")
    logger.info(
        f"  └── 장기 결측 격리 무력화 자산 수 (Loss Neutralization 마스크) : {long_count} 종"
    )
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
