"""결측치 진단 리포트를 기반으로 단기·중기·장기 결측 자산을 라우팅 보간하는 오케스트레이터 태스크."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.exceptions import ImputationExecutionError
from src.preprocessor.tasks._common import (
    POSITIVE_PRICE_SUFFIXES,
    compute_gap_threshold_days,
    identify_hidden_zero_mask,
)
from src.preprocessor.tasks.missing_value.abstract_imputer import AbstractImputer


# ==============================================================================
# Public API Classes & Functions
# ==============================================================================
def build_holiday_row_mask(
    index: pd.Index,
    holiday_timestamps: Sequence[Any],
) -> np.ndarray:
    """시계열 인덱스에서 시장 공통 휴장일 타임스탬프와 일치하는 행의 불리언 마스크를 생성한다.

    pandas ``DatetimeIndex.astype(str)``(``YYYY-MM-DD``)와 원소별 ``str(idx)``
    (``YYYY-MM-DD 00:00:00``)를 모두 매칭해 날짜·타임스탬프·정수·중복 인덱스 전반의
    포맷 불일치를 방지한다.

    Args:
        index (pd.Index): 휴장일 행을 판별할 시계열 인덱스.
        holiday_timestamps (Sequence[Any]): 시장 공통 휴장일로 진단된 타임스탬프 목록.

    Returns:
        np.ndarray: ``index``와 동일한 길이를 갖는 1차원 ``bool`` 불리언 배열.
    """
    # 1. 빈 인덱스 또는 빈 휴장일 목록이면 전 행 False 마스크 즉시 반환
    row_count = len(index)
    if row_count == 0 or len(holiday_timestamps) == 0:
        return np.zeros(row_count, dtype=bool)

    # 2. 인덱스 문자열 표현과 원소별 str() 표현을 논리합 결합해 휴장일 행 마스크 생성
    holiday_set = {str(timestamp) for timestamp in holiday_timestamps}
    str_index_mask = np.asarray(index.astype(str).isin(holiday_set), dtype=bool)
    element_str_mask = np.fromiter(
        (str(idx) in holiday_set for idx in index),
        dtype=bool,
        count=row_count,
    )
    return str_index_mask | element_str_mask


class MissingValueImputation:
    """주입된 보간 전략 맵을 기반으로 단기 실험 버킷과 중·장기 결측 보간 아티팩트를 생성하는 태스크."""

    def __init__(
        self,
        short_term_threshold: float = 0.10,
        medium_term_threshold: float = 0.25,
        *,
        short_term_imputers: Mapping[str, AbstractImputer],
        medium_term_imputer: AbstractImputer,
        positive_price_suffixes: Sequence[str] = POSITIVE_PRICE_SUFFIXES,
    ) -> None:
        """임계치 및 필수 단기·중기 보간 전략 인스턴스를 의존성 주입으로 초기화한다.

        Args:
            short_term_threshold (float, optional): 단기 결측 비율 임계치. 기본값 0.10.
            medium_term_threshold (float, optional): 중기 결측 비율 임계치. 기본값 0.25.
            short_term_imputers (Mapping[str, AbstractImputer]): 단기 실험 축 보간 전략 맵(필수 DI).
            medium_term_imputer (AbstractImputer): 중기 결측 보간 전략 인스턴스(필수 DI).
            positive_price_suffixes (Sequence[str], optional): 숨은 0 정규화 대상 양수 필수 가격 접미사 목록.
                기본값은 ``POSITIVE_PRICE_SUFFIXES``.

        Raises:
            ImputationExecutionError: 주입된 short_term_imputers가 비어 있거나 medium_term_imputer가 누락된 경우.
        """
        # 1. 임계치 및 필수 단기·중기 보간 전략 의존성 검증·바인딩
        self._short_term_threshold = short_term_threshold
        self._medium_term_threshold = medium_term_threshold
        self._short_term_imputers: dict[str, AbstractImputer] = dict(short_term_imputers)
        if not self._short_term_imputers:
            raise ImputationExecutionError(
                message="최소 1개 이상의 단기 보간 전략(short_term_imputers)이 필요합니다.",
                imputer_type=self.__class__.__name__,
                target_assets=[],
            )
        if medium_term_imputer is None:
            raise ImputationExecutionError(
                message="중기 결측 보간 전략(medium_term_imputer)은 필수 의존성입니다.",
                imputer_type=self.__class__.__name__,
                target_assets=[],
            )
        self._medium_term_imputer: AbstractImputer = medium_term_imputer
        self._positive_price_suffixes: tuple[str, ...] = tuple(positive_price_suffixes)

    def execute(self, df: pd.DataFrame, diagnosis_report: dict[str, Any]) -> dict[str, Any]:
        """원본 시계열과 진단 리포트를 바탕으로 단기 보간 버킷과 통계 마스크 패키지를 생성한다.

        Args:
            df (pd.DataFrame): 원본 금융 시계열 데이터프레임.
            diagnosis_report (dict[str, Any]): MissingValueDiagnosis의 진단 결과 리포트.

        Returns:
            dict[str, Any]: 단기 보간 버킷(`bucket_*`), 결측 지시자 마스크, 타겟 샘플 가중치, 요약 리포트.

        Raises:
            ImputationExecutionError: 입력 타입 오류, 진단 리포트 누락 또는 하위 보간 연산 실패 시.
        """
        # 1. 입력 데이터프레임 및 진단 리포트 계약 검증 (Fail-Fast)
        if not isinstance(df, pd.DataFrame):
            raise ImputationExecutionError(
                message="오케스트레이터 태스크 주입 데이터가 유효한 pd.DataFrame 구조가 아닙니다.",
                imputer_type=self.__class__.__name__,
                target_assets=[],
            )
        if not diagnosis_report or "asset_max_run_length" not in diagnosis_report:
            raise ImputationExecutionError(
                message="결측치 처리를 위한 상위 진단 리포트 아티팩트가 누락되었거나 파싱할 수 없습니다.",
                imputer_type=self.__class__.__name__,
                target_assets=[],
            )

        try:
            # 2. 양수 필수 가격 컬럼 숨은 0 정규화 및 유효 윈도우 검증·Cold Start 조기 폴백 처리
            working_df = _normalize_hidden_zeros(df, self._positive_price_suffixes)
            effective_window_size = _resolve_effective_window_size(
                diagnosis_report,
                default_window_size=len(working_df),
                imputer_type=self.__class__.__name__,
            )
            if diagnosis_report.get("is_cold_start", False) or effective_window_size == 0:
                return _build_cold_start_artifacts(working_df, self._short_term_imputers.keys())

            # 3. 비휴장 유효 윈도우 길이 기준 단기·중기·장기 결측 자산군 라우팅 분류
            short_term_assets, medium_term_assets, long_term_assets = _classify_assets_by_gap(
                diagnosis_report["asset_max_run_length"],
                window_length=effective_window_size,
                short_term_threshold=self._short_term_threshold,
                medium_term_threshold=self._medium_term_threshold,
            )

            # 4. 공통 전처리: 휴장일 선제 ffill(장기 격리 제외) → 통계 마스크 확정 → 중기 보간 1회 적용
            working_df = _ffill_market_holidays(
                working_df,
                diagnosis_report.get("market_holiday_timestamps", []),
                isolated_assets=long_term_assets,
            )
            missing_indicator_mask, target_sample_weights = _resolve_statistical_masks(
                working_df=working_df,
                diagnosis_report=diagnosis_report,
                long_term_assets=long_term_assets,
            )

            if medium_term_assets:
                working_df = self._medium_term_imputer.transform(working_df, medium_term_assets)

            # 5. 주입된 단기 보간 전략 맵 순회 실행 및 장기 격리 자산 보호 인과 마감
            bucket_outputs: dict[str, pd.DataFrame] = {}
            for strategy_name, imputer in self._short_term_imputers.items():
                imputed = (
                    imputer.transform(working_df, short_term_assets)
                    if short_term_assets
                    else working_df.copy()
                )
                bucket_outputs[f"bucket_{strategy_name}"] = _apply_final_protection(
                    imputed,
                    isolated_assets=long_term_assets,
                )

            return {
                **bucket_outputs,
                "missing_indicator_mask": missing_indicator_mask,
                "target_sample_weights": target_sample_weights,
                "imputation_summary_report": {
                    "short_term_locf_asset_count": len(short_term_assets),
                    "medium_term_kalman_asset_count": len(medium_term_assets),
                    "long_term_neutralized_asset_count": len(long_term_assets),
                },
            }

        except ImputationExecutionError:
            raise
        except Exception as original_error:
            raise ImputationExecutionError(
                message="결측치 처리 최상위 오케스트레이션(Execution Imputation Job) 연산 중 치명적 런타임 오류가 발생했습니다.",
                imputer_type=self.__class__.__name__,
                target_assets=list(diagnosis_report.get("asset_max_run_length", {}).keys()),
                original_exception=original_error,
            ) from original_error


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_effective_window_size(
    diagnosis_report: Mapping[str, Any],
    *,
    default_window_size: int,
    imputer_type: str,
) -> int:
    """진단 리포트의 비휴장 유효 윈도우 길이를 검증해 반환하고 부재 시 기본 길이를 사용한다."""
    # 1. 유효 윈도우 길이 미기재 시 폴백 반환, 기재 시 0 이상 정수 계약 검증
    raw_window_size = diagnosis_report.get("effective_window_size")
    if raw_window_size is None:
        return default_window_size
    if (
        isinstance(raw_window_size, bool)
        or not isinstance(raw_window_size, (int, np.integer))
        or int(raw_window_size) < 0
    ):
        raise ImputationExecutionError(
            message=f"진단 리포트의 effective_window_size는 0 이상의 정수여야 합니다: {raw_window_size!r}",
            imputer_type=imputer_type,
            target_assets=[],
        )
    return int(raw_window_size)


def _build_cold_start_artifacts(
    working_df: pd.DataFrame,
    imputer_names: Iterable[str],
) -> dict[str, Any]:
    """Cold Start 구간에서 인과적 보호 보간 버킷과 실제 잔여 NaN 기반 통계 마스크 아티팩트를 조립한다."""
    # 1. 인과적 보호 보간 후 실제 잔여 결측(선행·미상장 NaN) 좌표에만 마스크(1)·가중치(0.0) 일치 반영
    cleaned_df = _apply_final_protection(working_df)
    remaining_nan = cleaned_df.isna()
    missing_indicator_mask = remaining_nan.astype(int)
    target_sample_weights = pd.DataFrame(
        1.0, index=cleaned_df.index, columns=cleaned_df.columns, dtype=float
    ).mask(remaining_nan, 0.0)

    buckets = {f"bucket_{name}": cleaned_df.copy() for name in imputer_names}
    return {
        **buckets,
        "missing_indicator_mask": missing_indicator_mask,
        "target_sample_weights": target_sample_weights,
        "imputation_summary_report": {
            "short_term_locf_asset_count": len(working_df.columns),
            "medium_term_kalman_asset_count": 0,
            "long_term_neutralized_asset_count": int(remaining_nan.any(axis=0).sum()),
        },
    }


def _classify_assets_by_gap(
    asset_max_run_length: Mapping[str, int],
    *,
    window_length: int,
    short_term_threshold: float,
    medium_term_threshold: float,
) -> tuple[list[str], list[str], list[str]]:
    """최대 연속 결측일수를 유효 윈도우 기준 단기·중기·장기 자산 목록으로 분류한다."""
    # 1. 진단 태스크와 동일한 공용 계산식으로 단기·중기 허용 거래일 경계 산출
    short_term_days = compute_gap_threshold_days(window_length, short_term_threshold)
    medium_term_days = compute_gap_threshold_days(window_length, medium_term_threshold)

    # 2. 결측이 존재하는 자산만 단기·중기·장기 버킷으로 라우팅
    short_term_assets: list[str] = []
    medium_term_assets: list[str] = []
    long_term_assets: list[str] = []
    for asset_code, max_run in asset_max_run_length.items():
        if max_run == 0:
            continue
        if max_run <= short_term_days:
            short_term_assets.append(asset_code)
        elif max_run <= medium_term_days:
            medium_term_assets.append(asset_code)
        else:
            long_term_assets.append(asset_code)
    return short_term_assets, medium_term_assets, long_term_assets


def _resolve_statistical_masks(
    working_df: pd.DataFrame,
    diagnosis_report: dict[str, Any],
    long_term_assets: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """진단 단계에서 생성된 통계 마스크를 우선 재사용하고 부재 시 장기 결측 기준으로 산출한다."""
    # 1. 진단 리포트에 완결된 마스크·가중치가 있으면 int/float 규격으로 재사용
    diag_mask = diagnosis_report.get("missing_indicator_mask")
    diag_weights = diagnosis_report.get("target_sample_weights")
    if isinstance(diag_mask, pd.DataFrame) and isinstance(diag_weights, pd.DataFrame):
        return diag_mask.astype(int), diag_weights.astype(float).copy()

    # 2. 단독 호출 등 진단 마스크 부재 시 장기 결측 자산 기준 폴백 생성
    missing_indicator_mask = pd.DataFrame(0, index=working_df.index, columns=working_df.columns)
    target_sample_weights = pd.DataFrame(1.0, index=working_df.index, columns=working_df.columns)
    for asset in long_term_assets:
        nan_positions = working_df[asset].isna()
        missing_indicator_mask.loc[nan_positions, asset] = 1
        target_sample_weights.loc[nan_positions, asset] = 0.0
    return missing_indicator_mask, target_sample_weights


def _apply_final_protection(
    target_df: pd.DataFrame,
    *,
    isolated_assets: Sequence[str] = (),
) -> pd.DataFrame:
    """장기 격리 자산을 제외한 컬럼에만 인과적 전방 채우기(ffill)를 적용하고 선행·장기 결측은 NaN으로 보존한다."""
    # 1. 장기 결측 격리 자산은 NaN 원형을 보존하고, 일반 컬럼만 미래 누수 없는 ffill 적용 (가격 0.0 오염 차단)
    protected = target_df.copy()
    isolated_set = set(isolated_assets)
    fill_cols = [col for col in protected.columns if col not in isolated_set]
    if fill_cols:
        protected[fill_cols] = protected[fill_cols].ffill(axis=0)
    return protected


def _normalize_hidden_zeros(
    df: pd.DataFrame,
    positive_price_suffixes: Sequence[str],
) -> pd.DataFrame:
    """진단 태스크와 동일하게 양수 필수 가격 컬럼의 숨은 0을 NaN으로 정규화한다."""
    # 1. 공용 숨은 0 마스크 산출 후 원본 보호 복사본에 NaN 치환 적용
    hidden_zero_mask = identify_hidden_zero_mask(df, price_suffixes=positive_price_suffixes)
    return df.copy().mask(hidden_zero_mask, np.nan)


def _ffill_market_holidays(
    working_df: pd.DataFrame,
    holiday_timestamps: Sequence[Any],
    *,
    isolated_assets: Sequence[str] = (),
) -> pd.DataFrame:
    """전사적 시장 휴장일 행의 결측치를 장기 격리 자산을 제외하고 직전 유효 영업일 값으로 전방 대치한다."""
    # 1. 공용 휴장일 행 마스크와 ffill 허용 컬럼(장기 격리 자산 제외) 선별
    holiday_mask = build_holiday_row_mask(working_df.index, holiday_timestamps)
    if not holiday_mask.any():
        return working_df

    isolated_set = set(isolated_assets)
    fill_cols = [col for col in working_df.columns if col not in isolated_set]
    if not fill_cols:
        return working_df

    # 2. 허용 컬럼에 한해 휴장일 행만 ffill 결과로 선택 치환 (장기 결측 NaN 격리 불변식 유지)
    updated = working_df.copy()
    col_mask = np.broadcast_to(holiday_mask[:, None], (len(updated), len(fill_cols)))
    updated[fill_cols] = updated[fill_cols].mask(col_mask, updated[fill_cols].ffill(axis=0))
    return updated
