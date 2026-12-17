"""src.preprocessor(인과 LOCF · 장기 NaN 격리 · 수치 안전성 · 단일 확정 정책) 단위 테스트."""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.config.schemas import PreprocessingConfig
from src.exceptions import (
    EmptyInputDataError,
    ImputationExecutionError,
    PreprocessorServiceError,
)
from src.preprocessor.preprocessor_service import PreprocessorService
from src.preprocessor.tasks._common import identify_hidden_zero_mask
from src.preprocessor.tasks.missing_value.abstract_imputer import AbstractImputer
from src.preprocessor.tasks.missing_value.kalman_imputer import KalmanImputer
from src.preprocessor.tasks.missing_value.locf_imputer import LocfImputer
from src.preprocessor.tasks.missing_value.log_return_imputer import LogReturnImputer
from src.preprocessor.tasks.missing_value.moving_average_imputer import (
    MovingAverageImputer,
)
from src.preprocessor.tasks.missing_value_diagnosis import MissingValueDiagnosis
from src.preprocessor.tasks.missing_value_imputation import MissingValueImputation
from src.preprocessor.tasks.outlier.clipping_refinement import ClippingRefinement
from src.preprocessor.tasks.outlier.iqr_diagnosis import IqrDiagnosis
from src.preprocessor.tasks.outlier.isolation_forest_diagnosis import (
    IsolationForestDiagnosis,
)
from src.preprocessor.tasks.outlier.masking_refinement import MaskingRefinement
from src.preprocessor.tasks.outlier.zscore_diagnosis import ZScoreDiagnosis


def _make_active_single_policy_cfg(*, lookback: int = 10) -> PreprocessingConfig:
    """현행 운영 단일 확정 정책(locf + iqr + clipping) 합성 설정을 생성한다."""
    return PreprocessingConfig.model_validate(
        {
            "gap_thresholds": {"short_ratio": 0.10, "medium_ratio": 0.25},
            "missing_value_diagnosis": {
                "lookback_window_size": lookback,
                "co_missing_threshold_ratio": 0.95,
            },
            "missing_value_imputation": {
                "locf": {"enabled": True},
                "log_return": {"enabled": False},
                "moving_average": {"enabled": False, "rolling_window": 5, "reversion_speed": 0.5},
                "kalman": {"transition_covariance": 0.05, "observation_covariance": 1.0},
            },
            "outlier_diagnosis": {
                "iqr": {"enabled": True, "multiplier": 1.5},
                "zscore": {"enabled": False, "threshold": 3.0},
                "isolation_forest": {"enabled": False, "contamination": 0.05, "random_state": 42},
            },
            "outlier_refinement": {
                "clipping": {"enabled": True, "multiplier": 1.5},
                "masking": {"enabled": False},
            },
        }
    )


# ==============================================================================
# 1. 인과성(Leading NaN 보존 · 0.0 대치 폐지 · 장기 격리 · Cold Start 마스크 일치)
# ==============================================================================
def test_locf_imputer_is_strictly_causal_and_preserves_leading_nan_without_bfill() -> None:
    # 준비 (Arrange) — 선행 결측(0~1행)과 내부 결측(3행)이 공존하는 Toy 시계열
    dates = pd.date_range("2026-01-01", periods=5, freq="B")
    df = pd.DataFrame({"asset_close": [np.nan, np.nan, 100.0, np.nan, 120.0]}, index=dates)
    backup = df.copy(deep=True)

    # 실행 (Act)
    out = LocfImputer().transform(df, ["asset_close"])

    # 검증 (Assert) — 입력 원본 비변경, 선행 NaN 미래 누수(bfill) 차단, 내부 결측만 직전값 전방 채움
    pd.testing.assert_frame_equal(df, backup)
    assert pd.isna(out.loc[dates[0], "asset_close"])
    assert pd.isna(out.loc[dates[1], "asset_close"])
    assert out.loc[dates[3], "asset_close"] == pytest.approx(100.0)
    assert out.loc[dates[4], "asset_close"] == pytest.approx(120.0)


def test_missing_value_imputation_isolates_long_term_nan_and_aligns_cold_start_masks() -> None:
    # 준비 (Arrange) — 1) 20일 정상 윈도우(장기 6일 결측 · 선행 미상장 결측)  2) 4일 Cold Start 윈도우
    dates = pd.date_range("2026-01-01", periods=20, freq="B")
    long_asset = np.linspace(200.0, 219.0, 20)
    long_asset[4:10] = np.nan  # 6일 > int(20*0.25)=5 -> 장기 격리 대상
    leading_asset = np.linspace(100.0, 119.0, 20)
    leading_asset[:2] = np.nan  # 단기 선행 결측(2일 <= 2) -> bfill/0.0 오염 금지

    df_20 = pd.DataFrame(
        {
            "long_close": long_asset,
            "leading_close": leading_asset,
            "clean_close": np.linspace(2500.0, 2690.0, 20),
        },
        index=dates,
    )
    df_cold = pd.DataFrame(
        {
            "new_listing_close": [np.nan, np.nan, 50.0, 51.0],
            "clean_close": [100.0, 101.0, 102.0, 103.0],
        },
        index=dates[:4],
    )
    imputer = MissingValueImputation(
        short_term_threshold=0.10,
        medium_term_threshold=0.25,
        short_term_imputers={"locf": LocfImputer()},
        medium_term_imputer=KalmanImputer(),
    )

    # 실행 (Act) — FutureWarning 차단 상태에서 정상·Cold Start 양쪽 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        diag_20 = MissingValueDiagnosis(lookback_window_size=20, medium_gap_threshold_ratio=0.25).execute(df_20)
        res_20 = imputer.execute(df_20, diag_20)

        diag_cold = MissingValueDiagnosis(lookback_window_size=20, medium_gap_threshold_ratio=0.25).execute(df_cold)
        res_cold = imputer.execute(df_cold, diag_cold)

    # 검증 (Assert) — 1) 장기 결측 및 선행 결측 모두 0.0 오염 없이 NaN 보존
    bucket_20 = res_20["bucket_locf"]
    assert bucket_20.loc[dates[4:10], "long_close"].isna().all()
    assert bucket_20.loc[dates[:2], "leading_close"].isna().all()
    assert int(res_20["missing_indicator_mask"]["long_close"].sum()) == 6
    assert (res_20["target_sample_weights"].loc[dates[4:10], "long_close"] == 0.0).all()

    # 2) Cold Start: 실제 잔여 NaN(선행 2행)에만 mask=1, weight=0.0 일치 반영
    bucket_cold = res_cold["bucket_locf"]
    assert bucket_cold.loc[dates[:2], "new_listing_close"].isna().all()
    assert list(res_cold["missing_indicator_mask"]["new_listing_close"]) == [1, 1, 0, 0]
    np.testing.assert_allclose(res_cold["target_sample_weights"]["new_listing_close"].to_numpy(), [0.0, 0.0, 1.0, 1.0])
    assert res_cold["imputation_summary_report"]["long_term_neutralized_asset_count"] == 1


# ==============================================================================
# 2. 숨은 0 보존 · ZScore(상수·5σ·Inf 안전) · IQR · Clipping · IsolationForest
# ==============================================================================
def test_hidden_zero_detection_preserves_non_price_zeros_and_masks_only_price_columns() -> None:
    # 준비 (Arrange) — 가격 컬럼(*_close, *_open)과 정상 0.0 허용 컬럼 4종 혼합
    dates = pd.date_range("2026-01-01", periods=10, freq="B")
    df = pd.DataFrame(
        {
            "kospi_close": [2500.0, 2510.0, 0.0, 2520.0, 2530.0, 2540.0, 2550.0, 2560.0, 2570.0, 2580.0],
            "kospi_open": [2495.0, 0.0, 2505.0, 2515.0, 2525.0, 2535.0, 2545.0, 2555.0, 2565.0, 2575.0],
            "kospi_change_rate": [0.01, 0.0, -0.01, 0.0, 0.02, 0.0, 0.01, 0.0, -0.01, 0.0],
            "kospi_change_price": [10.0, 0.0, -5.0, 0.0, 15.0, 0.0, 8.0, 0.0, -4.0, 0.0],
            "kospi_volume": [1000.0, 0.0, 1200.0, 1100.0, 0.0, 1300.0, 1400.0, 1500.0, 1600.0, 1700.0],
            "macro_rate_value": [3.5, 0.0, 3.5, 3.5, 0.0, 3.5, 3.5, 3.5, 3.5, 3.5],
        },
        index=dates,
    )

    # 실행 (Act)
    hidden_mask = identify_hidden_zero_mask(df)
    report = MissingValueDiagnosis(lookback_window_size=10, medium_gap_threshold_ratio=0.25).execute(df)
    imputed_bucket = MissingValueImputation(
        short_term_threshold=0.10,
        medium_term_threshold=0.25,
        short_term_imputers={"locf": LocfImputer()},
        medium_term_imputer=KalmanImputer(),
    ).execute(df, report)["bucket_locf"]

    # 검증 (Assert)
    assert bool(hidden_mask.loc[dates[2], "kospi_close"]) is True
    assert bool(hidden_mask.loc[dates[1], "kospi_open"]) is True
    for preserved_col in ("kospi_change_rate", "kospi_change_price", "kospi_volume", "macro_rate_value"):
        assert not hidden_mask[preserved_col].any()
        assert report["asset_max_run_length"][preserved_col] == 0
        pd.testing.assert_series_equal(imputed_bucket[preserved_col], df[preserved_col])
    assert imputed_bucket.loc[dates[2], "kospi_close"] == pytest.approx(2510.0)
    assert imputed_bucket.loc[dates[1], "kospi_open"] == pytest.approx(2495.0)


def test_zscore_iqr_and_clipping_handle_constants_spikes_and_infinite_values() -> None:
    # 준비 (Arrange) — Inf 포함 컬럼, float32/1e13 상수, 5σ 스파이크, IQR+Clipping 손계산 검증
    dates = pd.date_range("2026-01-01", periods=30, freq="B")
    spiky = np.full(30, 100.0, dtype=np.float64)
    spiky[15] = 200.0
    with_inf = spiky.copy()
    with_inf[5] = np.inf

    df = pd.DataFrame(
        {
            "const_f32": np.full(30, 2500.1, dtype=np.float32),
            "const_1e13": np.full(30, 1e13, dtype=np.float64),
            "spiky_asset": spiky,
            "inf_asset": with_inf,
        },
        index=dates,
    )
    iqr_df = pd.DataFrame({"v": [10.0, 11.0, 12.0, 13.0, 14.0, 100.0]}, index=dates[:6])
    # 엄격 과거 윈도우(iloc[:5] = [10, 11, 12, 13, 14]) 기준 손계산: Q1=11.0, Q3=13.0, IQR=2.0 -> 상한=16.0
    q1, q3 = float(iqr_df["v"].iloc[:5].quantile(0.25)), float(iqr_df["v"].iloc[:5].quantile(0.75))
    expected_upper = q3 + 1.5 * (q3 - q1)

    # 실행 (Act)
    z_mask = ZScoreDiagnosis(threshold=5.0).detect(df)
    iqr_mask = IqrDiagnosis(multiplier=1.5).detect(iqr_df)
    clipped = ClippingRefinement(multiplier=1.5).refine(iqr_df, iqr_mask)

    # 검증 (Assert)
    assert not z_mask["const_f32"].any() and not z_mask["const_1e13"].any()
    assert int(z_mask["spiky_asset"].sum()) == 1 and bool(z_mask.loc[dates[15], "spiky_asset"]) is True
    assert bool(z_mask.loc[dates[5], "inf_asset"]) is True and bool(z_mask.loc[dates[15], "inf_asset"]) is True
    assert bool(iqr_mask.loc[dates[5], "v"]) is True and int(iqr_mask["v"].sum()) == 1
    assert clipped.loc[dates[5], "v"] == pytest.approx(expected_upper)
    pd.testing.assert_series_equal(clipped["v"].iloc[:5], iqr_df["v"].iloc[:5])


def test_isolation_forest_masking_mixed_scales_seed_reproducibility_and_n_jobs_guard() -> None:
    # 준비 (Arrange) — 3개 이상 비-상수 활성 컬럼으로 시드 재현성 및 n_jobs=0 가드 검증
    dates = pd.date_range("2026-01-01", periods=20, freq="B")
    trend = np.linspace(-1.0, 1.0, 20)
    corrupted = np.full(20, 100.0, dtype=np.float64)
    corrupted[10] = 5000.0
    mixed_df = pd.DataFrame(
        {
            "trading_value_a": 1.0e13 + trend * 5.0e11,
            "close_a": 2500.0 + trend * 50.0,
            "close_b": 3000.0 + trend * 60.0,
            "change_rate_a": 0.01 + trend * 0.005,
            "const_price": np.full(20, 2500.1, dtype=np.float32),
            "corrupted_asset": corrupted,
        },
        index=dates,
    )
    low_active_df = pd.DataFrame(
        {"a1": 100.0 + trend, "a2": 200.0 + trend, "c1": np.full(20, 50.0)},
        index=dates,
    )

    # 실행 (Act)
    detector = IsolationForestDiagnosis(contamination=0.1, random_state=42)
    mask_1 = detector.detect(mixed_df)
    mask_2 = IsolationForestDiagnosis(contamination=0.1, random_state=42).detect(mixed_df)
    refined = MaskingRefinement().refine(mixed_df, mask_1)
    low_mask = detector.detect(low_active_df)

    # 검증 (Assert)
    pd.testing.assert_frame_equal(mask_1, mask_2)
    assert not mask_1["const_price"].any() and not mask_1["trading_value_a"].any()
    assert bool(mask_1.loc[dates[10], "corrupted_asset"]) is True
    assert refined.loc[dates[10], "corrupted_asset"] == pytest.approx(100.0)
    assert not low_mask.any().any()
    with pytest.raises(ValueError):
        IsolationForestDiagnosis(n_jobs=0)


# ==============================================================================
# 3. 보간 전략 손계산(LogReturn · MovingAverage · Kalman · AbstractImputer) 및 서비스
# ==============================================================================
def test_imputers_handle_positive_vs_negative_columns_hand_calc_ma_kalman_and_template() -> None:
    # 준비 (Arrange) — 양수 복리 외삽 · 음수 LOCF 안전 폴백 · MA(window=2, speed=0.5) 손계산
    dates = pd.date_range("2026-01-01", periods=5, freq="B")
    df = pd.DataFrame(
        {
            "pos_price": [100.0, 110.0, np.nan, 133.1, 146.41],
            "neg_rate": [-0.05, -0.02, np.nan, 0.03, 0.04],
            "all_nan": [np.nan] * 5,
            "label": ["UP", None, "DOWN", "UP", "UP"],
        },
        index=dates,
    )
    snap = df.copy(deep=True)
    # MovingAverageImputer(rolling_window=3, reversion_speed=0.5):
    # base_locf=[100, 110, 110, ...] -> t=2 이동평균=(100+110+110)/3 -> 회귀값=ma + (110 - ma) * (1 - 0.5)^1
    ma_t2 = (100.0 + 110.0 + 110.0) / 3.0
    expected_ma_t2 = ma_t2 + (110.0 - ma_t2) * 0.5

    class _ConstImputer(AbstractImputer):
        def _impute_numeric(self, imputed_df: pd.DataFrame, numeric_assets: list[str]) -> None:
            imputed_df[numeric_assets] = imputed_df[numeric_assets].fillna(999.0)

    # 실행 (Act)
    log_out = LogReturnImputer().transform(df, ["pos_price", "neg_rate"])
    ma_out = MovingAverageImputer(rolling_window=3, reversion_speed=0.5).transform(df, ["pos_price"])
    kalman_out = KalmanImputer().transform(df, ["pos_price", "all_nan"])
    tmpl_out = _ConstImputer().transform(df, ["pos_price", "label"])

    # 검증 (Assert)
    pd.testing.assert_frame_equal(df, snap)
    assert log_out.loc[dates[2], "pos_price"] == pytest.approx(121.0, rel=1e-4)
    assert log_out.loc[dates[2], "neg_rate"] == pytest.approx(-0.02)
    assert ma_out.loc[dates[2], "pos_price"] == pytest.approx(expected_ma_t2)
    assert kalman_out.loc[dates[0], "pos_price"] == pytest.approx(100.0)
    assert np.isfinite(kalman_out.loc[dates[2], "pos_price"])
    assert kalman_out["all_nan"].isna().all()
    assert tmpl_out["label"].tolist() == ["UP", "UP", "DOWN", "UP", "UP"]
    with pytest.raises(ImputationExecutionError):
        _ConstImputer().transform("not_df", ["pos_price"])  # type: ignore[arg-type]


def test_preprocessor_service_outputs_single_active_policy_last_row_and_guards_empty() -> None:
    # 준비 (Arrange) — 현행 운영 단일 정책(locf + iqr + clipping) 및 12행 합성 시계열
    dates = pd.date_range("2026-01-01", periods=12, freq="B")
    df = pd.DataFrame(
        {
            "kospi_close": [2500.0, 2510.0, 2520.0, 2530.0, 2540.0, 2550.0, 2560.0, 2570.0, 2580.0, 2590.0, 2600.0, 9000.0],
            "aux_close": np.linspace(100.0, 111.0, 12),
        },
        index=dates,
    )
    backup = df.copy(deep=True)
    svc = PreprocessorService(preprocessing_config=_make_active_single_policy_cfg(lookback=10))

    # 실행 (Act)
    artifacts = svc.execute_preprocessing_job(df)

    # 검증 (Assert) — 단일 버킷 + 마지막 1행 슬라이싱 + 입력 비변경 + 빈/비-DF Fail-Fast
    pd.testing.assert_frame_equal(df, backup)
    buckets = [k for k in artifacts if k.startswith("bucket_")]
    assert buckets == ["bucket_impute_locf_detect_iqr_refine_clipping"]
    mart_row = artifacts[buckets[0]]
    assert len(mart_row) == 1 and mart_row.index[0] == dates[-1]
    assert mart_row.loc[dates[-1], "kospi_close"] < 9000.0  # IQR 클리핑 적용 확인
    assert len(artifacts["missing_indicator_mask"]) == 1
    assert len(artifacts["target_sample_weights"]) == 1

    with pytest.raises(EmptyInputDataError):
        svc.execute_preprocessing_job(pd.DataFrame())
    with pytest.raises(PreprocessorServiceError):
        svc.execute_preprocessing_job("not-a-df")  # type: ignore[arg-type]
