"""전처리 인과성(휴장일 선행 분리·순수 전방 칼만·인과 롤링 IQR·서비스 격리 복원) 단위 테스트."""

import logging
import math
import re
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.common.log import LogManager
from src.config.schemas import PreprocessingConfig
from src.exceptions import (
    EmptyInputDataError,
    ImputationExecutionError,
    PreprocessorFactoryError,
)
from src.preprocessor.preprocessor_factory import create_preprocessor_tasks
from src.preprocessor.preprocessor_service import PreprocessorService
from src.preprocessor.tasks._common import (
    find_axes_mismatch_reason,
    identify_hidden_zero_mask,
    is_positive_price_column,
    validate_causal_iqr_params,
)
from src.preprocessor.tasks.missing_value.kalman_imputer import KalmanImputer
from src.preprocessor.tasks.missing_value.locf_imputer import LocfImputer
from src.preprocessor.tasks.missing_value_diagnosis import MissingValueDiagnosis
from src.preprocessor.tasks.missing_value_imputation import (
    MissingValueImputation,
    build_holiday_row_mask,
)
from src.preprocessor.tasks.outlier.clipping_refinement import ClippingRefinement
from src.preprocessor.tasks.outlier.iqr_diagnosis import IqrDiagnosis


# ==============================================================================
# Deterministic Synthetic Config Helpers
# ==============================================================================
def _make_preprocessing_config(
    *,
    lookback: int = 20,
    short_ratio: float = 0.10,
    medium_ratio: float = 0.25,
    co_missing_ratio: float = 0.95,
    log_return_enabled: bool = False,
    iqr_enabled: bool = True,
    zscore_enabled: bool = False,
    clipping_enabled: bool = True,
    masking_enabled: bool = False,
    multiplier: float = 1.5,
) -> PreprocessingConfig:
    """단위 테스트용 검증된 PreprocessingConfig 합성 설정을 생성한다."""
    return PreprocessingConfig.model_validate(
        {
            "gap_thresholds": {"short_ratio": short_ratio, "medium_ratio": medium_ratio},
            "missing_value_diagnosis": {
                "lookback_window_size": lookback,
                "co_missing_threshold_ratio": co_missing_ratio,
            },
            "missing_value_imputation": {
                "locf": {"enabled": True},
                "log_return": {"enabled": log_return_enabled},
                "moving_average": {"enabled": False, "rolling_window": 5, "reversion_speed": 0.5},
                "kalman": {"transition_covariance": 0.05, "observation_covariance": 1.0},
            },
            "outlier_diagnosis": {
                "iqr": {"enabled": iqr_enabled, "multiplier": multiplier},
                "zscore": {"enabled": zscore_enabled, "threshold": 3.0},
                "isolation_forest": {"enabled": False, "contamination": 0.05, "random_state": 42},
            },
            "outlier_refinement": {
                "clipping": {"enabled": clipping_enabled, "multiplier": multiplier},
                "masking": {"enabled": masking_enabled},
            },
        }
    )


# ==============================================================================
# A. 휴장일 선행 분리 · 비휴장 영업일 진단/보간
# ==============================================================================
def test_missing_value_diagnosis_separates_holidays_and_counts_trading_day_runs() -> None:
    # 준비 (Arrange) — 20 비휴장 영업일 + 5일 연속 공통 연휴(인덱스 10~14) 합성 시계열
    dates = pd.date_range("2026-01-01", periods=25, freq="B")
    holiday_slice = slice(10, 15)

    normal_close = np.linspace(100.0, 124.0, 25)
    bridged_close = np.linspace(200.0, 224.0, 25)
    long_close = np.linspace(300.0, 324.0, 25)

    # 공통 연휴 5일 전 자산 NaN
    normal_close[holiday_slice] = np.nan
    bridged_close[holiday_slice] = np.nan
    long_close[holiday_slice] = np.nan

    # bridged_close: [결측(idx 9), 5일 연휴(idx 10~14), 결측(idx 15)] -> 비휴장 기준 연속 2일
    bridged_close[9] = np.nan
    bridged_close[15] = np.nan
    # long_close: 비휴장 연속 6일 결측(idx 2~7) > int(20 * 0.25) = 5 -> 장기 격리 대상
    long_close[2:8] = np.nan

    df = pd.DataFrame(
        {
            "normal_close": normal_close,
            "bridged_close": bridged_close,
            "long_close": long_close,
        },
        index=dates,
    )
    snapshot = df.copy(deep=True)
    diagnosis = MissingValueDiagnosis(
        lookback_window_size=20,
        medium_gap_threshold_ratio=0.25,
        co_missing_threshold_ratio=0.95,
    )

    # 실행 (Act)
    report = diagnosis.execute(df)

    # 검증 (Assert) — 입력 원본 비변경 · 휴장일 선행 분리 · 비휴장 영업일 기준 연속 결측·마스크 정합성
    pd.testing.assert_frame_equal(df, snapshot)
    assert report["effective_window_size"] == 20
    assert report["is_cold_start"] is False
    assert report["long_gap_threshold_days"] == 5
    assert report["market_holiday_timestamps"] == [str(ts) for ts in dates[holiday_slice]]
    assert report["asset_max_run_length"] == {
        "normal_close": 0,
        "bridged_close": 2,
        "long_close": 6,
    }
    assert not report["missing_indicator_mask"]["normal_close"].any()
    assert not report["missing_indicator_mask"]["bridged_close"].any()
    assert int(report["missing_indicator_mask"]["long_close"].sum()) == 11  # 6 영업일 + 5 연휴
    assert (report["target_sample_weights"].loc[dates[2:8], "long_close"] == 0.0).all()
    assert (report["target_sample_weights"].loc[dates[holiday_slice], "long_close"] == 0.0).all()
    assert (report["target_sample_weights"]["normal_close"] == 1.0).all()


def test_missing_value_diagnosis_handles_all_holiday_window_and_empty_input() -> None:
    # 준비 (Arrange) — 전 행 공통 휴장일(전 셀 NaN) 5행 프레임과 빈 데이터프레임
    dates = pd.date_range("2026-02-02", periods=5, freq="B")
    all_holiday_df = pd.DataFrame(
        {"a_close": [np.nan] * 5, "b_close": [np.nan] * 5},
        index=dates,
    )
    diagnosis = MissingValueDiagnosis(lookback_window_size=20, medium_gap_threshold_ratio=0.25)

    # 실행 (Act)
    report = diagnosis.execute(all_holiday_df)

    # 검증 (Assert) — 전 행 휴장일 Cold Start 0일 계약 및 빈 입력 EmptyInputDataError
    assert report["effective_window_size"] == 0
    assert report["is_cold_start"] is True
    assert report["long_gap_threshold_days"] == 0
    assert len(report["market_holiday_timestamps"]) == 5
    assert report["asset_max_run_length"] == {"a_close": 0, "b_close": 0}
    assert not report["missing_indicator_mask"].any().any()
    assert (report["target_sample_weights"] == 1.0).all().all()

    with pytest.raises(EmptyInputDataError):
        diagnosis.execute(pd.DataFrame())


def test_build_holiday_row_mask_matches_datetime_formats_duplicates_and_array_inputs() -> None:
    # 준비 (Arrange) — 중복 날짜를 포함한 일별 DatetimeIndex와 다양한 휴장일 시퀀스 타입
    dup_dates = pd.DatetimeIndex(["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-05"])

    # 실행 (Act) — YYYY-MM-DD, YYYY-MM-DD 00:00:00, np.ndarray, pd.Index, 빈 입력
    mask_mixed_str = build_holiday_row_mask(
        dup_dates,
        ["2026-01-01", "2026-01-02 00:00:00"],
    )
    mask_ndarray = build_holiday_row_mask(
        dup_dates,
        np.array(["2026-01-05 00:00:00"]),
    )
    mask_pd_index = build_holiday_row_mask(
        dup_dates,
        pd.Index(["2026-01-02"]),
    )
    mask_empty_holidays = build_holiday_row_mask(dup_dates, np.array([]))
    mask_empty_index = build_holiday_row_mask(pd.Index([]), ["2026-01-01"])

    # 검증 (Assert) — 포맷·중복 행·배열 타입·빈 입력 모두 정확한 bool 마스크 반환
    np.testing.assert_array_equal(mask_mixed_str, np.array([True, True, True, False]))
    np.testing.assert_array_equal(mask_ndarray, np.array([False, False, False, True]))
    np.testing.assert_array_equal(mask_pd_index, np.array([False, True, True, False]))
    np.testing.assert_array_equal(mask_empty_holidays, np.array([False, False, False, False]))
    assert mask_empty_index.dtype == bool and len(mask_empty_index) == 0


def test_missing_value_imputation_syncs_effective_window_and_prefills_holidays_before_kalman() -> None:
    # 준비 (Arrange) — 25행(20 비휴장 + 5 연휴) 일별 DatetimeIndex에서 진단-보간 경계 동기화 및 휴장일 선제 ffill 손계산
    dates = pd.date_range("2026-03-02", periods=25, freq="B")
    holiday_slice = slice(10, 15)

    clean_close = np.linspace(100.0, 124.0, 25)
    short_close = np.linspace(200.0, 224.0, 25)
    medium_close = np.full(25, 100.0, dtype=float)
    medium_close[9] = 120.0
    medium_close[20:] = 150.0
    long_close = np.linspace(300.0, 324.0, 25)

    for arr in (clean_close, short_close, medium_close, long_close):
        arr[holiday_slice] = np.nan

    short_close[3:5] = np.nan  # 비휴장 2일 == int(20 * 0.10)=2 -> 단기 LOCF 경계
    medium_close[15:20] = np.nan  # 비휴장 5일 == int(20 * 0.25)=5 -> 중기 Kalman 상한 경계
    long_close[2:8] = np.nan  # 비휴장 6일 > int(20 * 0.25)=5 (전체 25행 기준이면 6<=6 오분류 위험!) -> 장기 격리

    df = pd.DataFrame(
        {
            "clean_close": clean_close,
            "short_close": short_close,
            "medium_close": medium_close,
            "long_close": long_close,
        },
        index=dates,
    )
    q_var, r_var = 0.05, 1.0

    # 독립 손계산: 휴장일(idx 10~14)이 Kalman 호출 전 120.0으로 선제 ffill되었을 때의 전방 상태 전이
    x_state = 100.0
    p_state = r_var
    prefilled_observations = [100.0] * 9 + [120.0] + [120.0] * 5  # idx 0..14
    for obs in prefilled_observations[1:]:
        p_pred = p_state + q_var
        gain = p_pred / (p_pred + r_var)
        x_state = x_state + gain * (obs - x_state)
        p_state = (1.0 - gain) * p_pred
    expected_kalman_at_gap = x_state

    diagnosis = MissingValueDiagnosis(lookback_window_size=20, medium_gap_threshold_ratio=0.25)
    imputation = MissingValueImputation(
        short_term_threshold=0.10,
        medium_term_threshold=0.25,
        short_term_imputers={"locf": LocfImputer()},
        medium_term_imputer=KalmanImputer(transition_covariance=q_var, observation_covariance=r_var),
    )

    # 실행 (Act)
    report = diagnosis.execute(df)
    artifacts = imputation.execute(df, report)

    # 검증 (Assert) — 1) 비휴장 effective_window_size=20 경계(2/5/6일) 동기화로 단·중·장기 라우팅 일치
    bucket = artifacts["bucket_locf"]
    assert report["asset_max_run_length"]["medium_close"] == 5
    assert artifacts["imputation_summary_report"] == {
        "short_term_locf_asset_count": 1,
        "medium_term_kalman_asset_count": 1,
        "long_term_neutralized_asset_count": 1,
    }
    assert bucket.loc[dates[2:8], "long_close"].isna().all()
    assert bucket.loc[dates[holiday_slice], "long_close"].isna().all()

    # 2) 일별 DatetimeIndex에서 휴장일 선제 ffill이 Kalman 호출 전 실제 적용됨을 5일 전 구간 손계산으로 증명
    # (선제 ffill이 침묵 스킵되었다면 휴장일 idx 10~14는 120.0이 아니라 < 120.0인 칼만 추정치로 채워짐)
    np.testing.assert_allclose(bucket.loc[dates[holiday_slice], "medium_close"].to_numpy(), np.full(5, 120.0))
    np.testing.assert_allclose(
        bucket.loc[dates[15:20], "medium_close"].to_numpy(),
        np.full(5, expected_kalman_at_gap),
    )
    np.testing.assert_allclose(
        bucket.loc[dates[holiday_slice], "clean_close"].to_numpy(),
        np.full(5, clean_close[9]),
    )
    np.testing.assert_allclose(
        bucket.loc[dates[3:5], "short_close"].to_numpy(),
        np.full(2, short_close[2]),
    )


def test_missing_value_imputation_zero_window_cold_start_fallback_masks_and_all_isolated() -> None:
    # 준비 (Arrange) — 1) effective_window_size == 0 단독 호출  2) 진단 마스크·유효윈도우 부재 + 전 컬럼 장기 격리
    dates = pd.date_range("2026-04-01", periods=5, freq="B")
    zero_win_df = pd.DataFrame(
        {"a_close": [np.nan, 100.0, np.nan, 102.0, 103.0]},
        index=dates,
    )
    all_isolated_df = pd.DataFrame(
        {"long_only_close": [100.0, np.nan, np.nan, np.nan, 105.0]},
        index=dates,
    )
    imputation = MissingValueImputation(
        short_term_threshold=0.10,
        medium_term_threshold=0.25,
        short_term_imputers={"locf": LocfImputer()},
        medium_term_imputer=KalmanImputer(),
    )

    # 실행 (Act)
    cold_res = imputation.execute(
        zero_win_df,
        {
            "is_cold_start": False,
            "effective_window_size": 0,
            "asset_max_run_length": {"a_close": 1},
        },
    )
    fallback_res = imputation.execute(
        all_isolated_df,
        {
            "asset_max_run_length": {"long_only_close": 3},
            "market_holiday_timestamps": [str(dates[2])],
        },
    )

    # 검증 (Assert) — 1) effective_window_size==0 -> Cold Start 라우팅(선행 NaN만 mask=1, 내부 결측 LOCF)
    assert pd.isna(cold_res["bucket_locf"].loc[dates[0], "a_close"])
    assert cold_res["bucket_locf"].loc[dates[2], "a_close"] == pytest.approx(100.0)
    assert cold_res["missing_indicator_mask"]["a_close"].tolist() == [1, 0, 0, 0, 0]
    np.testing.assert_allclose(
        cold_res["target_sample_weights"]["a_close"].to_numpy(),
        [0.0, 1.0, 1.0, 1.0, 1.0],
    )

    # 2) 진단 마스크 미제공 폴백 생성 + 전 자산 장기 격리(fill_cols 공집합) 시 휴장일 포함 NaN 보존
    assert fallback_res["bucket_locf"].loc[dates[1:4], "long_only_close"].isna().all()
    assert fallback_res["missing_indicator_mask"]["long_only_close"].tolist() == [0, 1, 1, 1, 0]
    np.testing.assert_allclose(
        fallback_res["target_sample_weights"]["long_only_close"].to_numpy(),
        [1.0, 0.0, 0.0, 0.0, 1.0],
    )
    assert fallback_res["imputation_summary_report"] == {
        "short_term_locf_asset_count": 0,
        "medium_term_kalman_asset_count": 0,
        "long_term_neutralized_asset_count": 1,
    }


@pytest.mark.parametrize("bad_window_size", [True, -1, 4.5])
def test_missing_value_imputation_rejects_invalid_effective_window_size(bad_window_size: Any) -> None:
    # 준비 (Arrange) — bool · 음수 · 비정수 대표 경계값
    df = pd.DataFrame({"a_close": [100.0, 101.0]}, index=pd.date_range("2026-01-01", periods=2, freq="B"))
    imputation = MissingValueImputation(
        short_term_imputers={"locf": LocfImputer()},
        medium_term_imputer=KalmanImputer(),
    )

    # 실행 (Act)
    with pytest.raises(ImputationExecutionError) as exc_info:
        imputation.execute(
            df,
            {"asset_max_run_length": {"a_close": 0}, "effective_window_size": bad_window_size},
        )

    # 검증 (Assert)
    assert "effective_window_size" in str(exc_info.value)


def test_missing_value_imputation_fail_fast_init_and_input_guards() -> None:
    # 준비 (Arrange) — 정상 인스턴스 및 유효 미니 프레임
    df = pd.DataFrame({"a_close": [100.0, 101.0]}, index=pd.date_range("2026-01-01", periods=2, freq="B"))
    valid_imputation = MissingValueImputation(
        short_term_imputers={"locf": LocfImputer()},
        medium_term_imputer=KalmanImputer(),
    )

    # 실행 (Act) — 빈 단기 맵 · 누락 중기 보간기 · 비-DF · 누락 리포트 · 하위 예기치 않은 예외 래핑 수집
    with pytest.raises(ImputationExecutionError) as empty_short_exc:
        MissingValueImputation(short_term_imputers={}, medium_term_imputer=KalmanImputer())
    with pytest.raises(ImputationExecutionError) as none_medium_exc:
        MissingValueImputation(short_term_imputers={"locf": LocfImputer()}, medium_term_imputer=None)  # type: ignore[arg-type]
    with pytest.raises(ImputationExecutionError) as non_df_exc:
        valid_imputation.execute("not_df", {"asset_max_run_length": {"a_close": 0}})  # type: ignore[arg-type]
    with pytest.raises(ImputationExecutionError) as empty_report_exc:
        valid_imputation.execute(df, {})
    with pytest.raises(ImputationExecutionError) as wrapped_exc:
        valid_imputation.execute(df, {"asset_max_run_length": {"a_close": "invalid_run"}})

    # 검증 (Assert)
    assert "short_term_imputers" in str(empty_short_exc.value)
    assert "medium_term_imputer" in str(none_medium_exc.value)
    assert "pd.DataFrame" in str(non_df_exc.value)
    assert "진단 리포트" in str(empty_report_exc.value)
    assert isinstance(wrapped_exc.value.__cause__, TypeError)


# ==============================================================================
# B. 순수 전방 칼만 필터 (KalmanImputer)
# ==============================================================================
def test_kalman_imputer_matches_independent_hand_calculation_and_preserves_leading_and_all_nan() -> None:
    # 준비 (Arrange) — Diffuse Prior(x_t0=y_t0, P_t0=R) 7행 손계산 · 전구간 ±inf/NaN · 선행 ±inf 조기 스킵
    dates = pd.date_range("2026-01-01", periods=7, freq="B")
    df = pd.DataFrame(
        {
            "hand_calc": [np.nan, 10.0, 14.0, np.nan, np.nan, 20.0, np.nan],
            "all_nonfinite": [np.nan, np.inf, -np.inf, np.nan, np.inf, np.nan, -np.inf],
            "leading_inf_only": [np.inf, -np.inf, 100.0, 105.0, 110.0, 115.0, 120.0],
        },
        index=dates,
    )
    snapshot = df.copy(deep=True)
    # 독립 손계산 (Q=0.5, R=1.0):
    # t=1: x1=10.0, P1=1.0
    # t=2 (y=14.0): P_pred=1.5, K2=1.5/2.5=0.6, x2=10.0+0.6*4.0=12.4, P2=0.4*1.5=0.6
    # t=3 (NaN): x3=12.4, P3=1.1 -> 대치값 12.4
    # t=4 (NaN): x4=12.4, P4=1.6 -> 대치값 12.4
    # t=5 (y=20.0): P_pred=2.1, K5=2.1/3.1, x5=12.4+(2.1/3.1)*(20.0-12.4)
    # t=6 (NaN): x6=x5 -> 대치값 x5
    expected_t3_t4 = 12.4
    expected_t6 = 12.4 + (2.1 / 3.1) * (20.0 - 12.4)

    # 실행 (Act)
    out = KalmanImputer(transition_covariance=0.5, observation_covariance=1.0).transform(
        df,
        ["hand_calc", "all_nonfinite", "leading_inf_only"],
    )

    # 검증 (Assert)
    pd.testing.assert_frame_equal(df, snapshot)
    assert pd.isna(out.loc[dates[0], "hand_calc"])  # 선행 결측 백필 차단
    assert out.loc[dates[1], "hand_calc"] == pytest.approx(10.0)
    assert out.loc[dates[2], "hand_calc"] == pytest.approx(14.0)
    assert out.loc[dates[3], "hand_calc"] == pytest.approx(expected_t3_t4)
    assert out.loc[dates[4], "hand_calc"] == pytest.approx(expected_t3_t4)
    assert out.loc[dates[5], "hand_calc"] == pytest.approx(20.0)
    assert out.loc[dates[6], "hand_calc"] == pytest.approx(expected_t6)

    assert out["all_nonfinite"].isna().all()
    assert out.loc[dates[:2], "leading_inf_only"].isna().all()
    np.testing.assert_allclose(
        out.loc[dates[2:], "leading_inf_only"].to_numpy(),
        [100.0, 105.0, 110.0, 115.0, 120.0],
    )


def test_kalman_imputer_prefix_invariance_under_future_perturbation_and_truncation() -> None:
    # 준비 (Arrange) — 선행 결측 + 내부 다중 결측이 포함된 12행 시계열
    dates = pd.date_range("2026-01-01", periods=12, freq="B")
    base_df = pd.DataFrame(
        {
            "asset_close": [np.nan, 100.0, 104.0, np.nan, np.nan, 112.0, 109.0, np.nan, 115.0, 120.0, np.nan, 125.0],
        },
        index=dates,
    )
    imputer = KalmanImputer(transition_covariance=0.05, observation_covariance=1.0)

    # 실행 (Act)
    full_out = imputer.transform(base_df, ["asset_close"])

    # 검증 (Assert) — 다중 절단 시점 T에서 절단 입력 및 미래 극단 교란 모두 과거 구간 비트 단위 동치
    for cutoff in (4, 8, 10):
        truncated_out = imputer.transform(base_df.iloc[:cutoff], ["asset_close"])
        pd.testing.assert_frame_equal(full_out.iloc[:cutoff], truncated_out, check_exact=True)

        perturbed_df = base_df.copy()
        perturbed_df.iloc[cutoff:, 0] = [1e7 if idx % 2 == 0 else np.nan for idx in range(len(base_df) - cutoff)]
        perturbed_out = imputer.transform(perturbed_df, ["asset_close"])
        pd.testing.assert_frame_equal(full_out.iloc[:cutoff], perturbed_out.iloc[:cutoff], check_exact=True)


@pytest.mark.parametrize("bad_cov", [-0.1, np.nan, np.inf, True, "0.5"])
def test_kalman_imputer_rejects_invalid_covariance_params(bad_cov: Any) -> None:
    # 준비 (Arrange) — 음수 · NaN · inf · bool · 비수치 대표 위반값
    valid_q, valid_r = 0.05, 1.0

    # 실행 (Act)
    with pytest.raises(ValueError) as q_exc:
        KalmanImputer(transition_covariance=bad_cov, observation_covariance=valid_r)
    with pytest.raises(ValueError) as r_exc:
        KalmanImputer(transition_covariance=valid_q, observation_covariance=bad_cov)

    # 검증 (Assert)
    assert "transition_covariance" in str(q_exc.value)
    assert "observation_covariance" in str(r_exc.value)


def test_kalman_imputer_degenerate_zero_and_extreme_covariance_overflow_guards() -> None:
    # 준비 (Arrange) — 퇴화 경계(Q=0, R=0) 및 2종 오버플로 경로(5e307+1e308 스케일링 / 1e308+1e308 p_pred 발산)
    dates = pd.date_range("2026-01-01", periods=3, freq="B")
    df = pd.DataFrame({"v": [10.0, 20.0, np.nan]}, index=dates)

    # 실행 (Act) — RuntimeWarning 0건 검증
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out_zero = KalmanImputer(transition_covariance=0.0, observation_covariance=0.0).transform(df, ["v"])
        out_scaled = KalmanImputer(transition_covariance=5e307, observation_covariance=1e308).transform(df, ["v"])
        out_p_inf = KalmanImputer(transition_covariance=1e308, observation_covariance=1e308).transform(df, ["v"])

    # 검증 (Assert) — 손계산 일치:
    # 1) Q=0, R=0 -> gain_denom=0 -> K=0 -> x_1=10.0 -> t=2: 10.0
    # 2) Q=5e307, R=1e308 -> p_pred=1.5e308(유한), gain_denom=inf -> scale=1.5e308, K=1/(1+2/3)=0.6 -> x_1=16.0
    # 3) Q=1e308, R=1e308 -> p_pred=inf -> K=1.0 -> x_1=20.0
    assert out_zero.loc[dates[2], "v"] == pytest.approx(10.0)
    assert out_scaled.loc[dates[2], "v"] == pytest.approx(16.0)
    assert out_p_inf.loc[dates[2], "v"] == pytest.approx(20.0)
    assert np.isfinite(out_scaled["v"]).all() and np.isfinite(out_p_inf["v"]).all()


# ==============================================================================
# C. 가격 수익률 축차 · 비가격 롤링 인과 IQR 및 팩토리
# ==============================================================================
def test_common_ssot_price_column_hidden_zero_non_numeric_and_axes_mismatch_helpers() -> None:
    # 준비 (Arrange) — SSOT 가격 컬럼 케이스 · 비수치/bool 숨은 0 입력 · 축 불일치 3종 프레임
    dates = pd.date_range("2026-01-01", periods=3, freq="B")
    base_df = pd.DataFrame(
        {"flag_close": [True, False, True], "text_close": ["0", "0.0", "1"]},
        index=dates,
    )
    wrong_shape = pd.DataFrame({"flag_close": [True, False]}, index=dates[:2])
    wrong_index = pd.DataFrame(
        {"flag_close": [True, False, True], "text_close": ["0", "0.0", "1"]},
        index=pd.date_range("2026-02-01", periods=3, freq="B"),
    )
    wrong_cols = pd.DataFrame(
        {"text_close": ["0", "0.0", "1"], "flag_close": [True, False, True]},
        index=dates,
    )

    # 실행 (Act)
    hidden_mask = identify_hidden_zero_mask(base_df)
    ok_reason = find_axes_mismatch_reason(base_df, base_df.copy())
    shape_reason = find_axes_mismatch_reason(base_df, wrong_shape)
    index_reason = find_axes_mismatch_reason(base_df, wrong_index)
    cols_reason = find_axes_mismatch_reason(base_df, wrong_cols)

    # 검증 (Assert)
    assert is_positive_price_column("kospi_close") is True
    assert is_positive_price_column("OPEN") is True
    assert is_positive_price_column("kospi_volume") is False
    assert is_positive_price_column("close", price_suffixes=()) is True
    assert is_positive_price_column("kospi_close", price_suffixes=()) is False

    assert not hidden_mask.any().any()
    assert ok_reason is None
    assert shape_reason is not None and "셰이프 불일치" in shape_reason
    assert index_reason == "시계열 타임스탬프 인덱스 축 불일치"
    assert cols_reason == "자산 컬럼 축 순서 또는 라벨 불일치"


def test_causal_price_return_iqr_preserves_trends_and_hand_calculates_spike_and_drop_recovery() -> None:
    # 준비 (Arrange) — 강세/약세 추세 + 상한 스파이크(200) 및 하한 급락(50) 후 익일 정상 복귀(100) Toy 시계열
    dates_trend = pd.date_range("2026-01-01", periods=15, freq="B")
    trend_df = pd.DataFrame(
        {
            "bull_close": 100.0 * (1.02 ** np.arange(15)),
            "bear_close": 100.0 * (0.98 ** np.arange(15)),
        },
        index=dates_trend,
    )
    dates_shock = pd.date_range("2026-01-01", periods=7, freq="B")
    base_prefix = [100.0, 102.0, 99.0, 102.0, 100.0]
    shock_df = pd.DataFrame(
        {
            "spike_close": [*base_prefix, 200.0, 100.0],
            "drop_close": [*base_prefix, 50.0, 100.0],
        },
        index=dates_shock,
    )

    # 독립 기준치(NumPy linear quantile): t=5 직전 4개 로그 수익률의 상한·하한 클리핑 복원 가격
    past_4_returns = [math.log(base_prefix[i] / base_prefix[i - 1]) for i in range(1, 5)]
    q1, q3 = np.quantile(past_4_returns, [0.25, 0.75], method="linear")
    expected_upper_ret = float(q3 + 1.5 * (q3 - q1))
    expected_lower_ret = float(q1 - 1.5 * (q3 - q1))
    expected_clipped_spike_t5 = 100.0 * math.exp(expected_upper_ret)
    expected_clipped_drop_t5 = 100.0 * math.exp(expected_lower_ret)

    detector = IqrDiagnosis(multiplier=1.5, window_size=20, min_periods=4)
    refiner = ClippingRefinement(multiplier=1.5, window_size=20, min_periods=4)

    # 실행 (Act)
    trend_mask = detector.detect(trend_df)
    trend_refined = refiner.refine(trend_df, trend_mask)
    shock_mask = detector.detect(shock_df)
    shock_refined = refiner.refine(shock_df, shock_mask)

    # 검증 (Assert) — 추세 오탐 0건, 상한 스파이크·하한 급락 손계산 일치, 익일(t=6) 정상 복귀 100.0 무손상 보존
    assert not trend_mask.any().any()
    pd.testing.assert_frame_equal(trend_refined, trend_df, check_exact=True)

    assert shock_mask["spike_close"].tolist() == [False, False, False, False, False, True, False]
    assert shock_refined.loc[dates_shock[5], "spike_close"] == pytest.approx(expected_clipped_spike_t5)
    assert shock_refined.loc[dates_shock[6], "spike_close"] == pytest.approx(100.0)
    pd.testing.assert_series_equal(shock_refined["spike_close"].iloc[:5], shock_df["spike_close"].iloc[:5])

    assert shock_mask["drop_close"].tolist() == [False, False, False, False, False, True, False]
    assert shock_refined.loc[dates_shock[5], "drop_close"] == pytest.approx(expected_clipped_drop_t5)
    assert shock_refined.loc[dates_shock[6], "drop_close"] == pytest.approx(100.0)
    pd.testing.assert_series_equal(shock_refined["drop_close"].iloc[:5], shock_df["drop_close"].iloc[:5])


def test_causal_level_iqr_shift1_fifo_eviction_excludes_non_numeric_and_object_mask_no_warning() -> None:
    # 준비 (Arrange) — window_size=4 FIFO 탈락 상·하한 손계산 · 비수치/bool 제외 · object 마스크 + 역순 인덱스 정렬
    dates = pd.date_range("2026-01-01", periods=6, freq="B")
    df = pd.DataFrame(
        {
            "volume": [1000.0, 10.0, 11.0, 12.0, 13.0, 50.0],
            "drop_volume": [1000.0, 10.0, 11.0, 12.0, 13.0, 1.0],
            "is_halted": [False, False, True, False, False, True],
            "sector": ["A", "A", "B", "B", "C", "C"],
        },
        index=dates,
    )
    # t=5에서 1000.0이 FIFO 탈락한 과거 4개 [10, 11, 12, 13]: Q1=10.75, Q3=12.25, IQR=1.5 -> 하한=8.5, 상한=14.5
    expected_upper_t5 = 14.5
    expected_lower_t5 = 8.5

    object_mask = pd.DataFrame(
        {
            "volume": pd.Series([True, False, None, False, False, False], index=dates[::-1], dtype=object),
            "drop_volume": pd.Series([True, False, None, False, False, False], index=dates[::-1], dtype=object),
            "is_halted": pd.Series([True] * 6, index=dates[::-1], dtype=object),
            "sector": pd.Series([True] * 6, index=dates[::-1], dtype=object),
        }
    )

    # 실행 (Act) — FutureWarning 차단 상태에서 탐지 및 object 마스크 정제 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        detected = IqrDiagnosis(multiplier=1.5, window_size=4, min_periods=4).detect(df)
        refined = ClippingRefinement(multiplier=1.5, window_size=4, min_periods=4).refine(df, object_mask)

    # 검증 (Assert)
    assert detected["volume"].tolist() == [False, False, False, False, False, True]
    assert detected["drop_volume"].tolist() == [False, False, False, False, False, True]
    assert not detected["is_halted"].any() and not detected["sector"].any()
    assert refined.loc[dates[5], "volume"] == pytest.approx(expected_upper_t5)
    assert refined.loc[dates[5], "drop_volume"] == pytest.approx(expected_lower_t5)
    pd.testing.assert_series_equal(refined["volume"].iloc[:5], df["volume"].iloc[:5])
    pd.testing.assert_series_equal(refined["drop_volume"].iloc[:5], df["drop_volume"].iloc[:5])
    pd.testing.assert_series_equal(refined["is_halted"], df["is_halted"])
    pd.testing.assert_series_equal(refined["sector"], df["sector"])


def test_causal_iqr_tiny_variance_overflow_inf_direction_and_safe_price_saturation_no_warning() -> None:
    # 준비 (Arrange) — 1) 동결 후 정상 인하·평탄 가격 정상 변동 보존  2) 상수/오버플로 ±inf 방향성 보존  3) 지수 포화·ratio 폴백
    dates = pd.date_range("2026-01-01", periods=7, freq="B")
    const_df = pd.DataFrame(
        {
            "macro_rate_value": [3.50, 3.50, 3.50, 3.50, 3.25, 3.25, 3.25],
            "const_rate_inf": [3.50, 3.50, 3.50, 3.50, 3.50, np.inf, -np.inf],
            "flat_close": [100.0, 100.0, 100.0, 100.0, 100.0, 101.0, 101.0],
            "flat_inf_close": [100.0, 100.0, 100.0, 100.0, 100.0, np.inf, -np.inf],
        },
        index=dates,
    )
    dates_ovf = pd.date_range("2026-01-01", periods=8, freq="B")
    overflow_df = pd.DataFrame(
        {
            "spread_val": [10.0, 12.0, 14.0, 16.0, 100.0, np.inf, -np.inf, 15.0],
            "px_close": [100.0, 500.0, 100.0, 500.0, 100.0, 5000.0, np.inf, -np.inf],
        },
        index=dates_ovf,
    )
    sat_df = pd.DataFrame(
        {
            "hi_close": [1e307, 1.02e307, 1.01e307, 1.04e307, 1.03e307, np.inf, 1.03e307],
            "lo_close": [1e-307, 1.02e-307, 1.01e-307, 1.04e-307, 1.03e-307, -np.inf, 1.03e-307],
            "ratio_ovf_close": [1e-200, 1e200, 1.1e200, 1.05e200, 1.15e200, 1.12e200, np.inf],
        },
        index=dates,
    )

    # 실행 (Act) — 전 경로 RuntimeWarning 0건 검증 (자체 탐지 마스크 + 전 셀 True 외부 마스크 병행)
    const_all_true = pd.DataFrame(True, index=const_df.index, columns=const_df.columns, dtype=bool)
    ovf_all_true = pd.DataFrame(True, index=overflow_df.index, columns=overflow_df.columns, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        const_mask = IqrDiagnosis(multiplier=1.5, window_size=5, min_periods=4).detect(const_df)
        const_refined = ClippingRefinement(multiplier=1.5, window_size=5, min_periods=4).refine(
            const_df, const_mask
        )
        const_refined_all_true = ClippingRefinement(multiplier=1.5, window_size=5, min_periods=4).refine(
            const_df, const_all_true
        )

        ovf_mask = IqrDiagnosis(multiplier=1e308, window_size=5, min_periods=4).detect(overflow_df)
        ovf_refined = ClippingRefinement(multiplier=1e308, window_size=5, min_periods=4).refine(
            overflow_df, ovf_mask
        )
        ovf_refined_all_true = ClippingRefinement(multiplier=1e308, window_size=5, min_periods=4).refine(
            overflow_df, ovf_all_true
        )

        sat_mask = IqrDiagnosis(multiplier=1e4, window_size=5, min_periods=4).detect(sat_df)
        sat_refined = ClippingRefinement(multiplier=1e4, window_size=5, min_periods=4).refine(
            sat_df, sat_mask
        )

    # 검증 (Assert) — 1) 기준금리 인하(3.50->3.25) 및 평탄 가격 정상 변동 보존, 상수 윈도우 ±inf 일관 클리핑
    assert not const_mask["macro_rate_value"].any()
    assert const_refined.loc[dates[4], "macro_rate_value"] == pytest.approx(3.25)
    assert const_mask.loc[dates[5:], "const_rate_inf"].all()
    assert const_refined.loc[dates[5], "const_rate_inf"] == pytest.approx(3.50)
    assert const_refined.loc[dates[6], "const_rate_inf"] == pytest.approx(3.50)

    assert not const_mask["flat_close"].any()
    pd.testing.assert_series_equal(const_refined["flat_close"], const_df["flat_close"])
    assert const_mask.loc[dates[5:], "flat_inf_close"].all()
    assert const_refined.loc[dates[5], "flat_inf_close"] == pytest.approx(100.0)
    assert const_refined.loc[dates[6], "flat_inf_close"] == pytest.approx(100.0)

    # 전 셀 True 외부 마스크에서도 극소 분산 유한 변동(3.25, 101.0)은 비훼손 보존, ±inf만 클리핑
    assert const_refined_all_true.loc[dates[4], "macro_rate_value"] == pytest.approx(3.25)
    assert const_refined_all_true.loc[dates[5], "flat_close"] == pytest.approx(101.0)
    pd.testing.assert_frame_equal(const_refined_all_true, const_refined, check_exact=True)

    # 2) 대형 배수 오버플로(1e308)에서 유한값은 보존되고 ±inf는 (q1, q3) 방향성(+inf -> q3 > q1 <- -inf) 유지
    # t=5 과거 [10, 12, 14, 16, 100]: Q3=16.0 / t=6 과거 [12, 14, 16, 100]: Q1=13.5
    assert bool(ovf_mask.loc[dates_ovf[4], "spread_val"]) is False
    assert ovf_refined.loc[dates_ovf[4], "spread_val"] == pytest.approx(100.0)
    assert ovf_mask.loc[dates_ovf[5:7], "spread_val"].all()
    assert ovf_refined.loc[dates_ovf[5], "spread_val"] == pytest.approx(16.0)
    assert ovf_refined.loc[dates_ovf[6], "spread_val"] == pytest.approx(13.5)
    assert ovf_refined.loc[dates_ovf[5], "spread_val"] > ovf_refined.loc[dates_ovf[6], "spread_val"]

    # px_close: r=±ln(5) -> iqr=2*ln(5) -> 1e308*iqr=inf 폴백(q1=-ln(5), q3=+ln(5))
    # t=5(5000.0) 유한 보존, t=6(+inf)->5000*5=25000.0, t=7(-inf)->25000/5=5000.0
    assert bool(ovf_mask.loc[dates_ovf[5], "px_close"]) is False
    assert ovf_refined.loc[dates_ovf[5], "px_close"] == pytest.approx(5000.0)
    assert ovf_mask.loc[dates_ovf[6:], "px_close"].all()
    assert ovf_refined.loc[dates_ovf[6], "px_close"] == pytest.approx(25000.0)
    assert ovf_refined.loc[dates_ovf[7], "px_close"] == pytest.approx(5000.0)

    # 전 셀 True 외부 마스크에서도 오버플로 유한값(100.0, 5000.0) 보존 + ±inf 방향성(16.0/13.5, 25000.0/5000.0) 유지
    assert ovf_refined_all_true.loc[dates_ovf[4], "spread_val"] == pytest.approx(100.0)
    assert ovf_refined_all_true.loc[dates_ovf[5], "px_close"] == pytest.approx(5000.0)
    pd.testing.assert_frame_equal(ovf_refined_all_true, ovf_refined, check_exact=True)

    # 3) _compute_safe_next_price 극단 지수 상·하한 포화 및 ratio 오버플로 로그 차분 폴백(말단 +inf 탐지·포화) 검증
    assert bool(sat_mask.loc[dates[5], "hi_close"]) is True
    assert sat_refined.loc[dates[5], "hi_close"] == sys.float_info.max
    assert bool(sat_mask.loc[dates[5], "lo_close"]) is True
    assert sat_refined.loc[dates[5], "lo_close"] == sys.float_info.min
    assert bool(sat_mask.loc[dates[6], "ratio_ovf_close"]) is True
    assert sat_refined.loc[dates[6], "ratio_ovf_close"] == sys.float_info.max
    assert np.isfinite(sat_refined["ratio_ovf_close"]).all()


def test_causal_iqr_external_mask_respect_short_window_noop_and_param_validation() -> None:
    # 준비 (Arrange) — 선행 +inf/0/음수 + 외부 mask==False ±inf 비오염 격리 및 유한 가격 스파이크(200) 보존 + 단기 무연산
    dates = pd.date_range("2026-01-01", periods=11, freq="B")
    df = pd.DataFrame(
        {
            "px_close": [np.inf, 0.0, -5.0, 100.0, 102.0, 99.0, 102.0, 100.0, np.inf, np.inf, 200.0],
            "vol": [10.0, 11.0, 12.0, 13.0, 14.0, 500.0, np.inf, 12.0, 13.0, 14.0, 15.0],
        },
        index=dates,
    )
    # idx 8(+inf)·idx 10(유한 스파이크 200.0)는 mask=False로 원본 보존, idx 9(+inf)만 mask=True로 클리핑
    ext_mask = pd.DataFrame(
        {
            "px_close": [False, False, False, False, False, False, False, False, False, True, False],
            "vol": [False] * 11,
        },
        index=dates,
        dtype=bool,
    )

    # 실행 (Act)
    detected = IqrDiagnosis(multiplier=1.5, window_size=20, min_periods=4).detect(df)
    refined = ClippingRefinement(multiplier=1.5, window_size=20, min_periods=4).refine(df, ext_mask)
    short_mask = IqrDiagnosis(multiplier=1.5, window_size=2, min_periods=4).detect(df)
    short_refined = ClippingRefinement(multiplier=1.5, window_size=2, min_periods=4).refine(df, ext_mask)
    empty_mask = IqrDiagnosis().detect(pd.DataFrame())
    empty_refined = ClippingRefinement().refine(pd.DataFrame(), pd.DataFrame())

    # 검증 (Assert) — 1) mask==False 원본 보존(유한 스파이크 200.0 + +inf) 및 +inf 버퍼 비오염 격리
    assert bool(detected.loc[dates[10], "px_close"]) is True  # 진단 자체는 유한 스파이크 200.0을 이상치로 탐지
    assert math.isinf(refined.loc[dates[0], "px_close"])
    assert math.isinf(refined.loc[dates[8], "px_close"])
    assert np.isfinite(refined.loc[dates[9], "px_close"]) and refined.loc[dates[9], "px_close"] > 100.0
    assert refined.loc[dates[10], "px_close"] == pytest.approx(200.0)
    pd.testing.assert_series_equal(refined["vol"], df["vol"], check_exact=True)

    # 2) window_size < min_periods 및 빈 DF 안전 무연산
    assert not short_mask.any().any()
    pd.testing.assert_frame_equal(short_refined, df, check_exact=True)
    assert empty_mask.empty and empty_refined.empty

    # 3) validate_causal_iqr_params 대표 경계 위반 ValueError
    invalid_cases = [
        (0.0, 20, 4),
        (np.nan, 20, 4),
        (True, 20, 4),
        ("1.5", 20, 4),
        (1.5, 0, 4),
        (1.5, 4.5, 4),
        (1.5, True, 4),
        (1.5, 20, 0),
        (1.5, 20, 2.5),
        (1.5, 20, False),
    ]
    for mult, win, min_p in invalid_cases:
        with pytest.raises(ValueError):
            validate_causal_iqr_params(mult, win, min_p)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        IqrDiagnosis(multiplier=0.0)
    with pytest.raises(ValueError):
        ClippingRefinement(window_size=0)


def test_causal_iqr_prefix_invariance_with_mixed_price_level_nan_and_inf() -> None:
    # 준비 (Arrange) — 가격 + 비가격 + NaN + ±inf + 문자열 혼합 12행 시계열
    dates = pd.date_range("2026-01-01", periods=12, freq="B")
    base_df = pd.DataFrame(
        {
            "kospi_close": [100.0, 102.0, 99.0, 102.0, np.nan, 100.0, 220.0, 101.0, np.inf, 102.0, 99.0, 300.0],
            "kospi_volume": [10.0, 11.0, 12.0, 13.0, 14.0, 90.0, np.nan, 12.0, -np.inf, 13.0, 11.0, 500.0],
            "tag": ["S"] * 12,
        },
        index=dates,
    )
    detector = IqrDiagnosis(multiplier=1.5, window_size=6, min_periods=4)
    refiner = ClippingRefinement(multiplier=1.5, window_size=6, min_periods=4)

    # 실행 (Act)
    full_mask = detector.detect(base_df)
    full_refined = refiner.refine(base_df, full_mask)

    # 검증 (Assert) — 다중 절단 및 미래 극단 교란 시 진단·정제 전 시점 비트 단위 동치
    for cutoff in (6, 9, 10):
        trunc_mask = detector.detect(base_df.iloc[:cutoff])
        trunc_refined = refiner.refine(base_df.iloc[:cutoff], trunc_mask)
        pd.testing.assert_frame_equal(full_mask.iloc[:cutoff], trunc_mask, check_exact=True)
        pd.testing.assert_frame_equal(full_refined.iloc[:cutoff], trunc_refined, check_exact=True)

        perturbed_df = base_df.copy()
        perturbed_df.loc[dates[cutoff:], "kospi_close"] = 1e9
        perturbed_df.loc[dates[cutoff:], "kospi_volume"] = np.inf
        pert_mask = detector.detect(perturbed_df)
        pert_refined = refiner.refine(perturbed_df, pert_mask)
        pd.testing.assert_frame_equal(full_mask.iloc[:cutoff], pert_mask.iloc[:cutoff], check_exact=True)
        pd.testing.assert_frame_equal(full_refined.iloc[:cutoff], pert_refined.iloc[:cutoff], check_exact=True)


def test_preprocessor_factory_injects_lookback_window_handles_short_lookback_and_wraps_errors() -> None:
    # 준비 (Arrange) — lookback=5(상한 16.0 < 17.0 < window=20 상한 17.5 경계값), lookback=2 스파이크 무연산, 비-IQR 전략
    dates = pd.date_range("2026-01-01", periods=7, freq="B")
    fifo_df = pd.DataFrame(
        {"volume": [1000.0, 10.0, 11.0, 12.0, 13.0, 14.0, 17.0]},
        index=dates,
    )
    short_spike_df = pd.DataFrame(
        {"volume": [10.0, 11.0, 12.0, 13.0, 14.0, 100.0]},
        index=dates[:6],
    )
    cfg_5 = _make_preprocessing_config(lookback=5)
    cfg_2 = _make_preprocessing_config(lookback=2)
    cfg_alt = _make_preprocessing_config(
        lookback=5,
        iqr_enabled=False,
        zscore_enabled=True,
        clipping_enabled=False,
        masking_enabled=True,
    )

    # 실행 (Act)
    tasks_5 = create_preprocessor_tasks(cfg_5)
    diag_5 = tasks_5.outlier_diagnosis.execute({"bucket_locf": fifo_df})
    refined_5 = tasks_5.outlier_refinement.execute({"bucket_locf": fifo_df}, diag_5)

    tasks_2 = create_preprocessor_tasks(cfg_2)
    diag_2 = tasks_2.outlier_diagnosis.execute({"bucket_locf": short_spike_df})
    res_2 = PreprocessorService(preprocessing_config=cfg_2).execute_preprocessing_job(short_spike_df)

    tasks_alt = create_preprocessor_tasks(cfg_alt)
    diag_alt = tasks_alt.outlier_diagnosis.execute({"bucket_locf": fifo_df})

    # 검증 (Assert) — 1) lookback=5 주입 경계값(17.0): iqr·clipping 어느 쪽 주입이 빠져도 상한 17.5로 즉시 실패
    bucket_5 = refined_5["bucket_impute_locf_detect_iqr_refine_clipping"]
    assert bool(diag_5["bucket_locf"]["iqr"].loc[dates[6], "volume"]) is True
    assert bucket_5.loc[dates[6], "volume"] == pytest.approx(16.0)

    # 2) lookback=2 초단기(< min_periods=4) 설정에서 6행 스파이크(100.0)가 탐지 0건·클리핑 없이 보존
    assert not diag_2["bucket_locf"]["iqr"].any().any()
    assert res_2["bucket_impute_locf_detect_iqr_refine_clipping"].loc[dates[5], "volume"] == pytest.approx(100.0)

    # 3) 비-IQR/비-Clipping 전략 토글 조립 정상 동작
    assert list(diag_alt["bucket_locf"].keys()) == ["zscore"]

    # 4) 비정상 설정 PreprocessorFactoryError 래핑 및 도메인 PreprocessorError 직접 전파
    with pytest.raises(PreprocessorFactoryError) as factory_exc:
        create_preprocessor_tasks(None)  # type: ignore[arg-type]
    assert factory_exc.value.__cause__ is not None

    broken_impute_cfg = cfg_5.missing_value_imputation.model_copy(
        update={"locf": cfg_5.missing_value_imputation.locf.model_copy(update={"enabled": False})}
    )
    broken_cfg = cfg_5.model_copy(update={"missing_value_imputation": broken_impute_cfg})
    with pytest.raises(ImputationExecutionError):
        create_preprocessor_tasks(broken_cfg)


# ==============================================================================
# D. PreprocessorService 휴장일 격리 3·4단계 실행 · 복원 · 인과성 · 요약 로깅
# ==============================================================================
def test_preprocessor_service_holiday_isolation_matches_trading_only_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 준비 (Arrange) — 비휴장 20거래일 데이터와 동일 영업일에 5일 연속 공통 연휴를 삽입한 25거래일 데이터
    dates_25 = pd.date_range("2026-01-01", periods=25, freq="B")
    holiday_mask = np.zeros(25, dtype=bool)
    holiday_mask[10:15] = True
    trading_dates = dates_25[~holiday_mask]

    # 정상 변동 + 거래일 12 및 최종 목표일(거래일 19) 스파이크 포함
    osc = np.array([1.0, 1.015, 0.99, 1.02, 1.005] * 4, dtype=float)
    base_prices = 100.0 * np.cumprod(osc)
    base_prices[12] *= 1.8
    base_prices[19] *= 2.0
    volumes = np.linspace(1000.0, 1190.0, 20)
    volumes[19] = 9000.0

    df_20 = pd.DataFrame(
        {"kospi_close": base_prices, "kospi_volume": volumes},
        index=trading_dates,
    )
    df_25 = pd.DataFrame(np.nan, index=dates_25, columns=df_20.columns, dtype=float)
    df_25.loc[trading_dates] = df_20

    cfg = _make_preprocessing_config(lookback=20)
    svc_20 = PreprocessorService(preprocessing_config=cfg)
    svc_25 = PreprocessorService(preprocessing_config=cfg)
    monkeypatch.setattr(LogManager.get_logger(), "propagate", True)
    monkeypatch.setattr(LogManager.get_logger("PreprocessorService"), "propagate", True)

    # 실행 (Act) — 연휴 직후 첫 영업일 · 스파이크 영업일 · 최종 영업일 다중 컷오프 공개 API 실행 + 요약 로그 수집
    cutoff_pairs = [
        (df_25.iloc[:16], df_20.iloc[:11]),  # 연휴 직후 첫 영업일 (거래일 10)
        (df_25.iloc[:18], df_20.iloc[:13]),  # 스파이크 영업일 (거래일 12)
        (df_25, df_20),  # 최종 영업일 (거래일 19)
    ]
    cutoff_outputs = [
        (svc_25.execute_preprocessing_job(sub_25), svc_20.execute_preprocessing_job(sub_20))
        for sub_25, sub_20 in cutoff_pairs
    ]
    with caplog.at_level(logging.INFO):
        caplog.clear()
        svc_20.log_preprocessing_summary()
        log_20 = caplog.text
        caplog.clear()
        svc_25.log_preprocessing_summary()
        log_25 = caplog.text

    # 검증 (Assert) — 1) 3개 핵심 영업일 컷오프 모두 정제 버킷·마스크·가중치 비트 단위 동치
    bucket_key = "bucket_impute_locf_detect_iqr_refine_clipping"
    for out_25, out_20 in cutoff_outputs:
        for key in (bucket_key, "missing_indicator_mask", "target_sample_weights"):
            pd.testing.assert_frame_equal(out_25[key], out_20[key], check_exact=True, check_freq=False)

    # 2) 25일·20일 요약 로그의 IQR 검출 이상치 좌표 총수 완전 일치 (5일 휴장일 오탐·분포 붕괴 0건)
    match_20 = re.search(r"수리 엔진 \[iqr\s+\] -> 오염도:.*총\s*(\d+)개 비정상 좌표 검출", log_20)
    match_25 = re.search(r"수리 엔진 \[iqr\s+\] -> 오염도:.*총\s*(\d+)개 비정상 좌표 검출", log_25)
    assert match_20 is not None and match_25 is not None
    assert int(match_25.group(1)) == int(match_20.group(1)) > 0
    assert "전체 암전 일수 : 0 일" in log_20
    assert "전체 암전 일수 : 5 일" in log_25


def test_preprocessor_service_propagates_clipped_value_across_holidays_isolates_long_gap_all_holiday_and_duplicates() -> None:
    # 준비 (Arrange) — 1) 연휴 직전일 스파이크 + 말단 2일 연휴 + 장기 격리  2) 전 행 휴장일  3) 중복 인덱스 말단
    dates = pd.date_range("2026-01-01", periods=22, freq="B")
    osc = np.array([1.0, 1.015, 0.99, 1.02, 1.005] * 4, dtype=float)
    kospi_trading = 100.0 * np.cumprod(osc)
    kospi_trading[19] = 9000.0  # 연휴 직전일 극단 스파이크

    halted_trading = np.linspace(50.0, 69.0, 20)
    halted_trading[2:9] = np.nan  # 비휴장 7일 결측 > int(20*0.25)=5 -> 장기 격리

    df_trailing_holiday = pd.DataFrame(
        {
            "kospi_close": np.concatenate([kospi_trading, [np.nan, np.nan]]),
            "halted_close": np.concatenate([halted_trading, [np.nan, np.nan]]),
        },
        index=dates,
    )
    all_holiday_df = pd.DataFrame(
        {"kospi_close": [np.nan] * 5, "halted_close": [np.nan] * 5},
        index=dates[:5],
    )
    dup_index = pd.DatetimeIndex(list(dates[:6]) + [dates[5]])
    dup_df = pd.DataFrame(
        {
            "kospi_close": [100.0, 101.0, np.nan, 102.0, 103.0, 104.0, 105.0],
            "halted_close": [200.0, 201.0, np.nan, 202.0, 203.0, 204.0, 205.0],
        },
        index=dup_index,
    )

    cfg = _make_preprocessing_config(lookback=20)
    svc = PreprocessorService(preprocessing_config=cfg)
    bucket_key = "bucket_impute_locf_detect_iqr_refine_clipping"

    # 실행 (Act)
    pre_holiday_res = svc.execute_preprocessing_job(df_trailing_holiday.iloc[:20])
    holiday_res = svc.execute_preprocessing_job(df_trailing_holiday)
    all_holiday_res = svc.execute_preprocessing_job(all_holiday_df)
    dup_res = svc.execute_preprocessing_job(dup_df)

    # 검증 (Assert) — 1) 연휴 직전일 클리핑 값이 말단 휴장일에 정확히 전파되고 장기 격리 자산은 휴장일에도 NaN 보존
    clipped_pre_holiday = float(pre_holiday_res[bucket_key].iloc[0]["kospi_close"])
    assert clipped_pre_holiday < 9000.0
    assert holiday_res[bucket_key].iloc[0]["kospi_close"] == pytest.approx(clipped_pre_holiday)
    assert pd.isna(holiday_res[bucket_key].iloc[0]["halted_close"])
    assert int(holiday_res["missing_indicator_mask"].iloc[0]["halted_close"]) == 1
    assert float(holiday_res["target_sample_weights"].iloc[0]["halted_close"]) == 0.0

    # 2) 전 행 휴장일 Cold Start 1행 반환 및 전 셀 mask=1, weight=0.0
    assert len(all_holiday_res[bucket_key]) == 1
    assert all_holiday_res[bucket_key].isna().all().all()
    assert (all_holiday_res["missing_indicator_mask"] == 1).all().all()
    assert (all_holiday_res["target_sample_weights"] == 0.0).all().all()

    # 3) 중복 타임스탬프 말단에서도 정확히 마지막 1행(iloc[[-1]])만 슬라이싱 반환
    assert len(dup_res[bucket_key]) == 1
    assert dup_res[bucket_key].iloc[0]["kospi_close"] == pytest.approx(105.0)


def test_preprocessor_service_preserves_holiday_source_value_extension_dtypes_and_columns_name() -> None:
    # 준비 (Arrange) — 말단 행(idx 7)이 공통 휴장일(10/11 결측 >= 0.85)인 5종 ExtensionDtype + columns.name 프레임
    # - holiday_valid_close: 앞선 영업일 전부 pd.NA · 말단 휴장일만 원천 유효값 500.0 -> use_source_mask 복원 검증
    # - long_*: 비휴장 4일 결측(> int(7*0.25)=1, 장기 격리) -> 말단 휴장일 pd.NA + ExtensionDtype 보존 검증
    # - ok_*: 정상 자산 -> 말단 휴장일 직전 영업일 전방 대치 + ExtensionDtype 보존 검증
    dates = pd.date_range("2026-01-01", periods=8, freq="B")
    ext_df = pd.DataFrame(
        {
            "holiday_valid_close": pd.array(
                [pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, 500.0],
                dtype="Float64",
            ),
            "long_float": pd.array(
                [10.0, pd.NA, pd.NA, pd.NA, pd.NA, 12.0, 13.0, pd.NA],
                dtype="Float64",
            ),
            "long_int": pd.array([1, pd.NA, pd.NA, pd.NA, pd.NA, 2, 3, pd.NA], dtype="Int64"),
            "long_bool": pd.array(
                [True, pd.NA, pd.NA, pd.NA, pd.NA, False, True, pd.NA],
                dtype="boolean",
            ),
            "long_str": pd.array(["A", pd.NA, pd.NA, pd.NA, pd.NA, "B", "C", pd.NA], dtype="string"),
            "long_cat": pd.Categorical(["low", pd.NA, pd.NA, pd.NA, pd.NA, "mid", "high", pd.NA]),
            "ok_float": pd.array([100.0, 102.0, 99.0, 102.0, 100.0, 101.0, 103.0, pd.NA], dtype="Float64"),
            "ok_int": pd.array([1, 2, 3, 4, 5, 6, 7, pd.NA], dtype="Int64"),
            "ok_bool": pd.array([True, False, True, False, True, False, True, pd.NA], dtype="boolean"),
            "ok_str": pd.array(["A", "B", "C", "A", "B", "C", "Z", pd.NA], dtype="string"),
            "ok_cat": pd.Categorical(["low", "mid", "high", "low", "mid", "high", "mid", pd.NA]),
        },
        index=dates,
    )
    ext_df.columns.name = "asset_feature_axis"
    cfg = _make_preprocessing_config(lookback=6, co_missing_ratio=0.85)
    svc = PreprocessorService(preprocessing_config=cfg)

    # 실행 (Act) — 오직 공개 API만으로 FutureWarning/RuntimeWarning 0건 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", RuntimeWarning)
        out = svc.execute_preprocessing_job(ext_df)

    # 검증 (Assert) — 1) columns.name 및 5종 ExtensionDtype 전 컬럼 무손실 보존
    bucket_key = "bucket_impute_locf_detect_iqr_refine_clipping"
    mart_row = out[bucket_key]
    assert len(mart_row) == 1 and mart_row.index[0] == dates[-1]
    assert mart_row.columns.name == "asset_feature_axis"
    for col in ext_df.columns:
        assert mart_row[col].dtype == ext_df[col].dtype

    # 2) 선행 영업일 무관측 휴장일 원천 유효값(500.0), 장기 격리 5종 pd.NA, 정상 5종 전방 대치 확인
    assert float(mart_row.iloc[0]["holiday_valid_close"]) == pytest.approx(500.0)
    for long_col in ("long_float", "long_int", "long_bool", "long_str", "long_cat"):
        assert pd.isna(mart_row.iloc[0][long_col])
    assert float(mart_row.iloc[0]["ok_float"]) == pytest.approx(103.0)
    assert int(mart_row.iloc[0]["ok_int"]) == 7
    assert bool(mart_row.iloc[0]["ok_bool"]) is True
    assert str(mart_row.iloc[0]["ok_str"]) == "Z"
    assert str(mart_row.iloc[0]["ok_cat"]) == "mid"


def test_preprocessor_service_target_day_causality_with_holidays_and_summary_logging(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 준비 (Arrange) — 동일 과거(3일 연휴 포함) + 목표일 스파이크 크기만 다른 2개 입력(200 vs 9000) + 다중 전략 로깅
    dates = pd.date_range("2026-01-01", periods=20, freq="B")
    osc = np.array([1.0, 1.015, 0.99, 1.02, 1.005] * 4, dtype=float)
    prices = 100.0 * np.cumprod(osc)
    volumes = np.linspace(1000.0, 1190.0, 20)
    prices[5:8] = np.nan
    volumes[5:8] = np.nan

    df_spike_a = pd.DataFrame({"kospi_close": prices.copy(), "kospi_volume": volumes.copy()}, index=dates)
    df_spike_a.loc[dates[-1], "kospi_close"] = 200.0
    df_spike_a.loc[dates[-1], "kospi_volume"] = 3000.0

    df_spike_b = df_spike_a.copy()
    df_spike_b.loc[dates[-1], "kospi_close"] = 9000.0
    df_spike_b.loc[dates[-1], "kospi_volume"] = 999999.0

    cfg_single = _make_preprocessing_config(lookback=15)
    svc_single = PreprocessorService(preprocessing_config=cfg_single)

    cfg_multi = _make_preprocessing_config(
        lookback=15,
        log_return_enabled=True,
        iqr_enabled=True,
        zscore_enabled=True,
        clipping_enabled=True,
        masking_enabled=True,
    )
    svc_multi = PreprocessorService(preprocessing_config=cfg_multi)
    monkeypatch.setattr(LogManager.get_logger(), "propagate", True)
    monkeypatch.setattr(LogManager.get_logger("PreprocessorService"), "propagate", True)

    # 실행 (Act) — 1) 목표일 스파이크 크기 독립성(자기 오염·전역 IQR 차단) 검증  2) 요약 로그 미실행/실행 후 캡처
    out_a = svc_single.execute_preprocessing_job(df_spike_a)
    out_b = svc_single.execute_preprocessing_job(df_spike_b)

    with caplog.at_level(logging.INFO):
        caplog.clear()
        svc_multi.log_preprocessing_summary()
        empty_records = list(caplog.records)

        caplog.clear()
        multi_artifacts = svc_multi.execute_preprocessing_job(df_spike_a)
        svc_multi.log_preprocessing_summary()
        summary_text = caplog.text

    # 검증 (Assert) — 1) 엄격 과거(shift(1)) 비휴장 15거래일 독립 손계산 상한 일치 + 목표일 크기 불변 비트 동치
    # kospi_volume: 비휴장 과거 15개 [1010..1040, 1080..1180] -> Q1=1060.0, Q3=1145.0, IQR=85.0 -> 상한=1272.5
    # kospi_close: 비휴장 과거 16개 가격의 15개 로그 수익률 선형 Q1/Q3 상한으로 복원
    past_trading_prices = prices[~np.isnan(prices)][:-1]
    past_trading_returns = np.diff(np.log(past_trading_prices))[-15:]
    q1_ret, q3_ret = np.quantile(past_trading_returns, [0.25, 0.75], method="linear")
    expected_upper_ret = float(q3_ret + 1.5 * (q3_ret - q1_ret))
    expected_clipped_close = float(past_trading_prices[-1]) * math.exp(expected_upper_ret)

    bucket_key = "bucket_impute_locf_detect_iqr_refine_clipping"
    assert float(out_a[bucket_key].iloc[0]["kospi_close"]) == pytest.approx(expected_clipped_close)
    assert float(out_a[bucket_key].iloc[0]["kospi_volume"]) == pytest.approx(1272.5)
    pd.testing.assert_frame_equal(out_a[bucket_key], out_b[bucket_key], check_exact=True)

    # 2) 다중 전략 산출물(8 버킷) 및 log_preprocessing_summary WARNING·핵심 요약 수치 단언
    refined_buckets = [k for k in multi_artifacts if k.startswith("bucket_")]
    assert len(refined_buckets) == 8
    assert all(len(multi_artifacts[k]) == 1 for k in refined_buckets)
    assert any(rec.levelno == logging.WARNING and "존재하지 않습니다" in rec.getMessage() for rec in empty_records)
    assert "[Preprocessor 종합 요약 리포트]" in summary_text
    assert "전체 암전 일수 : 3 일" in summary_text
    assert "최종 전처리 실험 우주 버킷 본수 : 8 종" in summary_text
    assert "정제 전략 [clipping] 사출 버킷 : 4 종" in summary_text
    assert "정제 전략 [masking] 사출 버킷 : 4 종" in summary_text
