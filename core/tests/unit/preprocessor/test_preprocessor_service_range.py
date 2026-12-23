"""src.preprocessor.preprocessor_service(lookback · skip_outlier_cols · range Fast-Path/폴백 · 극단값 안전성) 단위 테스트."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Collection
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config.schemas import PreprocessingConfig
from src.exceptions import EmptyInputDataError, PreprocessorServiceError
from src.preprocessor.preprocessor_factory import create_preprocessor_tasks
from src.preprocessor.preprocessor_service import PreprocessorService
from src.preprocessor.tasks._common import POSITIVE_PRICE_SUFFIXES, identify_hidden_zero_mask


# ==============================================================================
# Deterministic Synthetic Config & Oracle Helpers
# ==============================================================================
def _make_config(
    *,
    lookback: int = 10,
    short_ratio: float = 0.10,
    medium_ratio: float = 0.30,
    co_missing_ratio: float = 0.95,
    log_return_enabled: bool = False,
    moving_average_enabled: bool = False,
    iqr_enabled: bool = True,
    zscore_enabled: bool = False,
    isolation_forest_enabled: bool = False,
    clipping_enabled: bool = True,
    masking_enabled: bool = False,
    detect_multiplier: float = 1.5,
    refine_multiplier: float | None = None,
) -> PreprocessingConfig:
    """PreprocessorService 테스트용 검증된 PreprocessingConfig를 생성한다."""
    clip_mult = detect_multiplier if refine_multiplier is None else refine_multiplier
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
                "moving_average": {
                    "enabled": moving_average_enabled,
                    "rolling_window": 4,
                    "reversion_speed": 0.5,
                },
                "kalman": {"transition_covariance": 0.05, "observation_covariance": 1.0},
            },
            "outlier_diagnosis": {
                "iqr": {"enabled": iqr_enabled, "multiplier": detect_multiplier},
                "zscore": {"enabled": zscore_enabled, "threshold": 3.0},
                "isolation_forest": {
                    "enabled": isolation_forest_enabled,
                    "contamination": 0.1,
                    "random_state": 42,
                },
            },
            "outlier_refinement": {
                "clipping": {"enabled": clipping_enabled, "multiplier": clip_mult},
                "masking": {"enabled": masking_enabled},
            },
        }
    )


def _run_single_day_loop_oracle(
    svc: PreprocessorService,
    cfg: PreprocessingConfig,
    full_df: pd.DataFrame,
    eval_positions: list[int],
    *,
    skip_outlier_cols: Collection[str] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """execute_preprocessing_job을 거래일별 1일 루프로 호출해 정제 프레임과 진단 지표를 독립 산출한다."""
    lookback = svc.lookback_window_size
    window_len = lookback + 1
    n_cols = full_df.shape[1]
    denom = float(max(n_cols, 1))
    col_strs = [str(c) for c in full_df.columns]
    oracle_tasks = create_preprocessor_tasks(cfg)

    explicit_na = full_df.isna().to_numpy(dtype=bool, na_value=True)
    hidden_zero = identify_hidden_zero_mask(
        full_df, price_suffixes=POSITIVE_PRICE_SUFFIXES
    ).to_numpy(dtype=bool, na_value=False)
    raw_missing = explicit_na | hidden_zero

    refined_rows: list[pd.DataFrame] = []
    diag_records: list[dict[str, Any]] = []

    for pos in eval_positions:
        win_start = max(0, pos - window_len + 1)
        win_df = full_df.iloc[win_start : pos + 1]
        artifacts = svc.execute_preprocessing_job(win_df, skip_outlier_cols=skip_outlier_cols)
        rep_key = next(k for k in artifacts if k.startswith("bucket_"))
        refined_row_df = artifacts[rep_key]
        refined_rows.append(refined_row_df)

        # 공개 팩토리 태스크로 동일 윈도우 2단계 보간 산출물을 독립 계산해 imputed/clipped 건수 교차 검산
        diag_rep = oracle_tasks.missing_diagnosis.execute(win_df.copy())
        imp_art = oracle_tasks.missing_imputation.execute(win_df.copy(), diag_rep)
        stage2_bucket = imp_art["bucket_locf"]

        long_mask = artifacts["missing_indicator_mask"].iloc[0].astype(bool).to_numpy()
        long_count = int(long_mask.sum())
        long_names = sorted(col_strs[i] for i in np.flatnonzero(long_mask).tolist())

        raw_miss_last = raw_missing[pos]
        s2_last = stage2_bucket.iloc[-1]
        ref_last = refined_row_df.iloc[0]
        imputed_count = int((raw_miss_last & s2_last.notna().to_numpy(dtype=bool)).sum())
        clipped_count = sum(
            1
            for b, a in zip(s2_last.tolist(), ref_last.tolist(), strict=True)
            if (bool(pd.isna(b)) != bool(pd.isna(a)))
            or (not bool(pd.isna(b)) and not bool(pd.isna(a)) and b != a)
        )
        diag_records.append(
            {
                "total_feature_count": np.int32(n_cols),
                "missing_feature_ratio": float(raw_miss_last.sum()) / denom,
                "long_missing_feature_count": np.int32(long_count),
                "imputed_feature_count": np.int32(imputed_count),
                "clipped_feature_count": np.int32(clipped_count),
                "target_sample_weight": 1.0 - (long_count / denom),
                "long_missing_features": json.dumps(long_names, ensure_ascii=False),
            }
        )

    out_index = full_df.index[eval_positions]
    oracle_refined = pd.concat(refined_rows, axis=0)
    oracle_refined.index = out_index
    oracle_refined.columns = full_df.columns

    oracle_diag = pd.DataFrame(diag_records, index=out_index)
    oracle_diag["total_feature_count"] = oracle_diag["total_feature_count"].astype(np.int32)
    oracle_diag["long_missing_feature_count"] = oracle_diag["long_missing_feature_count"].astype(np.int32)
    oracle_diag["imputed_feature_count"] = oracle_diag["imputed_feature_count"].astype(np.int32)
    oracle_diag["clipped_feature_count"] = oracle_diag["clipped_feature_count"].astype(np.int32)
    oracle_diag["long_missing_features"] = oracle_diag["long_missing_features"].astype("object")
    return oracle_refined, oracle_diag


# ==============================================================================
# 1. lookback_window_size 프로퍼티 · execute_preprocessing_job skip_outlier_cols
# ==============================================================================
def test_preprocessor_service_lookback_window_size_property() -> None:
    # 준비 (Arrange) — 서로 다른 룩백 설정 2종
    svc_small = PreprocessorService(_make_config(lookback=5))
    svc_large = PreprocessorService(_make_config(lookback=20))

    # 실행 (Act) & 검증 (Assert)
    assert svc_small.lookback_window_size == 5
    assert svc_large.lookback_window_size == 20


def test_execute_preprocessing_job_skip_outlier_cols_isolates_step_jumps_multivariate_and_holidays() -> None:
    # 준비 (Arrange) — 1) 표준 단일 정책: 과거 IQR > 0 유한 분산 대비 스텝 급변·단기 결측 보호 컬럼 + 일반 스파이크 + ExtensionDtype
    dates = pd.date_range("2026-01-01", periods=12, freq="B")
    df_std = pd.DataFrame(
        {
            "macro_cpi_step": [300.0, 301.0, 302.0, 303.0, 304.0, 301.0, 302.0, 303.0, 304.0, 302.0, 303.0, 450.0],
            "macro_gap_step": [10.0, 11.0, 12.0, 13.0, 14.0, 11.0, 12.0, 13.0, 14.0, 100.0, np.nan, np.nan],
            "normal_vol": [10.0, 11.0, 12.0, 13.0, 14.0, 11.0, 12.0, 13.0, 14.0, 12.0, 13.0, 999.0],
            "calendar_flag": pd.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 100], dtype="Int64"),
        },
        index=dates,
    )
    # 2) 다변량(IsolationForest) + Masking 오염 차단 반사실 검증(보호 컬럼 점프 유무가 타 컬럼에 0 영향)
    dates_mv = pd.date_range("2026-02-02", periods=20, freq="B")
    trend = np.linspace(-1.0, 1.0, 20)
    spiky = np.full(20, 100.0, dtype=np.float64)
    spiky[-1] = 5000.0
    df_mv_flat = pd.DataFrame(
        {
            "a1": 100.0 + trend,
            "a2": 200.0 + trend * 2.0,
            "a3": spiky,
            "macro_protected": 3.5 + 0.1 * trend,
        },
        index=dates_mv,
    )
    df_mv_jump = df_mv_flat.copy()
    df_mv_jump.loc[dates_mv[-1], "macro_protected"] = 1e9

    # 3) 공통 휴장일 포함 윈도우 + skip_outlier_cols 결합
    df_holiday = df_std.copy()
    df_holiday.iloc[5] = np.nan

    svc_std = PreprocessorService(_make_config(lookback=10, short_ratio=0.20, medium_ratio=0.40))
    svc_mv = PreprocessorService(
        _make_config(
            lookback=15,
            iqr_enabled=False,
            isolation_forest_enabled=True,
            clipping_enabled=False,
            masking_enabled=True,
        )
    )
    skip_cols = ("macro_cpi_step", "macro_gap_step", "calendar_flag", "nonexistent_col")

    # 실행 (Act)
    out_std = svc_std.execute_preprocessing_job(df_std, skip_outlier_cols=skip_cols)
    out_hol = svc_std.execute_preprocessing_job(df_holiday, skip_outlier_cols=skip_cols)
    out_mv_flat = svc_mv.execute_preprocessing_job(df_mv_flat, skip_outlier_cols={"macro_protected"})
    out_mv_jump = svc_mv.execute_preprocessing_job(df_mv_jump, skip_outlier_cols={"macro_protected"})

    # 검증 (Assert) — 1) 보호 컬럼 2단계 보간은 수행되되 3·4단계 미클리핑 + 컬럼 순서·dtype 복원
    b_std = out_std["bucket_impute_locf_detect_iqr_refine_clipping"]
    assert list(b_std.columns) == list(df_std.columns)
    assert b_std["calendar_flag"].dtype == pd.Int64Dtype()
    assert float(b_std.iloc[0]["macro_cpi_step"]) == pytest.approx(450.0)
    assert float(b_std.iloc[0]["macro_gap_step"]) == pytest.approx(100.0)  # LOCF 보간 적용 + 미클리핑
    assert int(b_std.iloc[0]["calendar_flag"]) == 100
    assert float(b_std.iloc[0]["normal_vol"]) < 999.0  # 일반 컬럼은 정상 IQR 클리핑

    # 2) 휴장일 격리·복원 + 보호 컬럼 복원 동시 성립
    b_hol = out_hol["bucket_impute_locf_detect_iqr_refine_clipping"]
    assert float(b_hol.iloc[0]["macro_cpi_step"]) == pytest.approx(450.0)
    assert float(b_hol.iloc[0]["macro_gap_step"]) == pytest.approx(100.0)
    assert float(b_hol.iloc[0]["normal_vol"]) < 999.0

    # 3) 다변량 IsolationForest + Masking: 보호 컬럼 원값(1e9) 비마스킹 보존 + 타 컬럼 비트 동치(오염 0건)
    mv_key = "bucket_impute_locf_detect_isolation_forest_refine_masking"
    assert float(out_mv_jump[mv_key].iloc[0]["macro_protected"]) == pytest.approx(1e9)
    pd.testing.assert_frame_equal(
        out_mv_flat[mv_key].drop(columns=["macro_protected"]),
        out_mv_jump[mv_key].drop(columns=["macro_protected"]),
        check_exact=True,
    )

    # 4) skip_outlier_cols 단일 str / bytes / bytearray / 비컬렉션 Fail-Fast
    for bad_skip in ("macro_cpi_step", b"macro_cpi_step", bytearray(b"a"), 123, None):
        with pytest.raises(PreprocessorServiceError):
            svc_std.execute_preprocessing_job(df_std, skip_outlier_cols=bad_skip)  # type: ignore[arg-type]


# ==============================================================================
# 2. execute_preprocessing_range: Fast-Path vs 일반 1일 루프 비트 동치성
# ==============================================================================
def test_execute_preprocessing_range_fast_path_matches_single_day_job_bit_exact() -> None:
    # 준비 (Arrange) — 표준 단일 정책(locf+iqr+clipping, float64, 무휴장) 혼합 시나리오 20행 프레임:
    # lookback=10, short_ratio=0.10(1일), medium_ratio=0.30(3일) -> 장기 4일+
    dates = pd.date_range("2026-03-02", periods=20, freq="B")
    idx = np.arange(20, dtype=np.float64)

    clean_level = 100.0 + 2.0 * np.sin(idx)
    clean_level[19] = -500.0  # 비가격 레벨 하한 급락 스파이크 (cur_level < det_lower)

    short_gap_level = 50.0 + np.cos(idx)
    short_gap_level[3] = np.nan  # Cold Start(pos=3) 직전 유효값 이후 단기 결측 (_ffill_2d_inplace 검증)
    short_gap_level[13] = np.nan  # 정상 윈도우 1일 단기 결측 (LOCF)

    medium_gap_level = 200.0 + 5.0 * np.sin(idx * 0.5)
    medium_gap_level[12:15] = np.nan  # 3일 중기 결측 (Kalman)

    medium_leading_only = np.linspace(30.0, 49.0, 20)
    medium_leading_only[5:8] = np.nan  # pos=15 윈도우(5..15) 선행 3일만 NaN, 첫 유효 이후 결측 0건

    medium_inf_only = np.full(20, np.inf, dtype=np.float64)
    medium_inf_only[6:9] = np.nan  # pos=15 윈도우(5..15) 중기 3일 결측+inf / pos=19(9..19)는 medium_gap_level 단독 완결

    long_gap_level = np.linspace(80.0, 99.0, 20)
    long_gap_level[11:16] = np.nan  # 5일 장기 결측 (pos=15 말단 격리, pos=17 과거 장기지만 말단 유효)

    # Cold Start(pos=8, win_len=9 < 10 -> ffill) vs 정상(pos=9, win_len=10 == 10 -> 4일 장기 격리 NaN) 전환 경계
    cold_boundary_gap = np.linspace(40.0, 59.0, 20)
    cold_boundary_gap[6:10] = np.nan

    leading_nan_level = 10.0 + np.sin(idx)
    leading_nan_level[:3] = np.nan  # Cold Start 선행 결측 + 부분 유한(part_pos) IQR 분기
    leading_nan_level[16] = 500.0  # 비가격 상한 스파이크

    const_and_inf_level = np.full(20, 3.5, dtype=np.float64)
    const_and_inf_level[16] = 3.25  # 상수 과거 윈도우(iqr=0) 유한 변동 미클리핑 보존
    const_and_inf_level[17] = np.inf  # 유효 상수 윈도우 +inf -> q3(3.5) 클리핑
    const_and_inf_level[18] = -np.inf  # 유효 상수 윈도우 -inf -> q1(3.5) 클리핑

    inf_spread_level = np.array([10.0, 12.0, 14.0, 16.0] * 5, dtype=np.float64)
    inf_spread_level[16] = np.inf  # 정상 분산 윈도우(has_window_bounds & cur_inf) +inf -> 상한 클리핑
    inf_spread_level[17] = -np.inf  # 정상 분산 윈도우 -inf -> 하한 클리핑

    price_osc = np.array([1.0, 1.015, 0.99, 1.02, 0.995] * 4, dtype=np.float64)
    hidden_zero_close = 100.0 * np.cumprod(price_osc)
    hidden_zero_close[14] = 0.0  # 양수 가격 숨은 0 결측(단기 LOCF 보간)
    hidden_zero_close[17] = 260.0  # 가격 상한 스파이크(축차 로그수익률 IQR 클리핑)

    clean_price_close = 300.0 * np.cumprod(price_osc[::-1])
    clean_price_close[18] = 60.0  # 가격 하한 급락 스파이크

    # 과거 윈도우 IQR > 0(4.0..5.5) 대비 초과 스파이크(900.0) -> skip_outlier_cols 미전파 시 즉시 클리핑 실패
    skip_macro_step = 4.0 + 0.5 * (idx % 4)
    skip_macro_step[15:] = 900.0

    df = pd.DataFrame(
        {
            "clean_level": clean_level,
            "short_gap_level": short_gap_level,
            "medium_gap_level": medium_gap_level,
            "medium_leading_only": medium_leading_only,
            "medium_inf_only": medium_inf_only,
            "long_gap_level": long_gap_level,
            "cold_boundary_gap": cold_boundary_gap,
            "leading_nan_level": leading_nan_level,
            "const_and_inf_level": const_and_inf_level,
            "inf_spread_level": inf_spread_level,
            "hidden_zero_close": hidden_zero_close,
            "clean_price_close": clean_price_close,
            "skip_macro_step": skip_macro_step,
        },
        index=dates,
        dtype=np.float64,
    )
    backup = df.copy(deep=True)
    cfg = _make_config(lookback=10, short_ratio=0.10, medium_ratio=0.30)
    svc = PreprocessorService(cfg)
    eval_positions = [0, 3, 8, 9, 13, 14, 15, 16, 17, 18, 19]

    # 실행 (Act) — Fast-Path 일괄 실행(RuntimeWarning 0건) vs 1일 루프 기준선
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        range_res = svc.execute_preprocessing_range(
            df, eval_positions, skip_outlier_cols={"skip_macro_step"}
        )
    oracle_refined, oracle_diag = _run_single_day_loop_oracle(
        svc, cfg, df, eval_positions, skip_outlier_cols={"skip_macro_step"}
    )

    # 검증 (Assert) — 1) refined_df 및 diagnostics 7컬럼 1일 루프와 비트 단위 완전 일치
    pd.testing.assert_frame_equal(df, backup)
    pd.testing.assert_frame_equal(range_res["refined_df"], oracle_refined, check_exact=True)
    pd.testing.assert_frame_equal(range_res["diagnostics"], oracle_diag, check_exact=True)

    # 2) 핵심 행동 검증: Cold Start ffill·전환 경계(pos=8 vs pos=9), 보호 컬럼, 장기 격리, 상·하한 클리핑, 상수·±inf
    ref_df = range_res["refined_df"]
    diag_df = range_res["diagnostics"]
    assert float(ref_df.loc[dates[3], "short_gap_level"]) == pytest.approx(float(short_gap_level[2]))
    assert float(ref_df.loc[dates[8], "cold_boundary_gap"]) == pytest.approx(float(cold_boundary_gap[5]))
    assert int(diag_df.loc[dates[8], "long_missing_feature_count"]) == 0
    assert pd.isna(ref_df.loc[dates[9], "cold_boundary_gap"])
    assert int(diag_df.loc[dates[9], "long_missing_feature_count"]) == 1
    assert json.loads(str(diag_df.loc[dates[9], "long_missing_features"])) == ["cold_boundary_gap"]
    assert (ref_df.loc[dates[15:], "skip_macro_step"] == 900.0).all()
    assert json.loads(str(diag_df.loc[dates[15], "long_missing_features"])) == ["long_gap_level"]
    assert str(diag_df.loc[dates[17], "long_missing_features"]) == "[]"
    assert float(ref_df.loc[dates[14], "hidden_zero_close"]) == pytest.approx(
        float(hidden_zero_close[13])
    )
    assert float(ref_df.loc[dates[16], "leading_nan_level"]) < 500.0
    assert float(ref_df.loc[dates[19], "clean_level"]) > -500.0
    assert float(ref_df.loc[dates[16], "const_and_inf_level"]) == pytest.approx(3.25)
    assert float(ref_df.loc[dates[17], "const_and_inf_level"]) == pytest.approx(3.5)
    assert float(ref_df.loc[dates[18], "const_and_inf_level"]) == pytest.approx(3.5)
    assert np.isfinite(ref_df.loc[dates[16], "inf_spread_level"])
    assert np.isfinite(ref_df.loc[dates[17], "inf_spread_level"])
    assert float(ref_df.loc[dates[16], "inf_spread_level"]) > float(
        ref_df.loc[dates[17], "inf_spread_level"]
    )
    assert float(ref_df.loc[dates[17], "hidden_zero_close"]) < 260.0
    assert float(ref_df.loc[dates[18], "clean_price_close"]) > 60.0


def test_execute_preprocessing_range_fast_path_distinct_multipliers_and_clean_window() -> None:
    # 준비 (Arrange) — 1) 무결측(dirty_cols=0) 윈도우 + detect(1.5) < refine(2.5)
    # 2) detect(2.5) > refine(1.5) 2패스 분기: 중간값(ref < x <= det) 미탐지 보존 & 극단값(x > det) refine 상한 클리핑
    dates = pd.date_range("2026-04-01", periods=11, freq="B")
    osc = np.array([1.0, 1.02, 0.99, 1.02, 0.995, 1.015, 0.99, 1.02, 1.00], dtype=np.float64)
    base_prices = 100.0 * np.cumprod(osc)

    # 케이스 1: detect(1.5) < refine(2.5)
    prices_lo_hi = np.concatenate([base_prices, [350.0, 110.0]])
    levels_lo_hi = np.array(
        [10.0, 10.0, 10.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 40.0, 12.0], dtype=np.float64
    )
    df_lo_hi = pd.DataFrame({"px_close": prices_lo_hi, "vol": levels_lo_hi}, index=dates, dtype=np.float64)
    cfg_lo_hi = _make_config(lookback=6, detect_multiplier=1.5, refine_multiplier=2.5)
    svc_lo_hi = PreprocessorService(cfg_lo_hi)

    # 케이스 2: detect(2.5) > refine(1.5) 비가격·가격 2패스 손계산 입력
    # 비가격 pos=9 과거 6개 [10..15]: ref_upper(1.5)=17.5, det_upper(2.5)=20.0 -> 중간값 19.0 미탐지 보존
    # 비가격 pos=10 과거 6개 [11..15, 19]: Q1=12.25, Q3=14.75, IQR=2.5 -> ref_upper(1.5)=18.5, det_upper(2.5)=21.0 -> 40.0 클리핑(18.5)
    levels_hi_lo = np.array(
        [10.0, 10.0, 10.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 19.0, 40.0], dtype=np.float64
    )
    # 가격 pos=9 슬라이딩 윈도우(idx 3..9, window_len=7)의 과거 6개 가격(3..8) -> 5개 로그수익률(r_4..r_8)
    past_rets_9 = np.diff(np.log(base_prices[3:9]))
    q1_r9, q3_r9 = np.quantile(past_rets_9, [0.25, 0.75], method="linear")
    iqr_r9 = float(q3_r9 - q1_r9)
    mid_ret_9 = float(q3_r9 + 2.0 * iqr_r9)  # ref(1.5) < 2.0 < det(2.5) -> 미탐지 원값 보존
    mid_price_9 = float(base_prices[8] * math.exp(mid_ret_9))
    extreme_price_10 = mid_price_9 * 5.0  # det(2.5) 크게 초과 -> refine(1.5) 상한으로 클리핑

    # 가격 pos=10 슬라이딩 윈도우(idx 4..10)의 과거 6개 가격(4..9) -> 5개 로그수익률(r_5..r_9)
    past_rets_10 = np.concatenate([past_rets_9[1:], [mid_ret_9]])
    q1_r10, q3_r10 = np.quantile(past_rets_10, [0.25, 0.75], method="linear")
    expected_px_10 = float(mid_price_9 * math.exp(float(q3_r10 + 1.5 * (q3_r10 - q1_r10))))

    prices_hi_lo = np.concatenate([base_prices, [mid_price_9, extreme_price_10]])
    df_hi_lo = pd.DataFrame({"px_close": prices_hi_lo, "vol": levels_hi_lo}, index=dates, dtype=np.float64)
    cfg_hi_lo = _make_config(lookback=6, detect_multiplier=2.5, refine_multiplier=1.5)
    svc_hi_lo = PreprocessorService(cfg_hi_lo)

    # 실행 (Act)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_lo_hi = svc_lo_hi.execute_preprocessing_range(df_lo_hi, [7, 8, 9])
        res_hi_lo = svc_hi_lo.execute_preprocessing_range(df_hi_lo, [8, 9, 10])
    ora_lo_ref, ora_lo_diag = _run_single_day_loop_oracle(svc_lo_hi, cfg_lo_hi, df_lo_hi, [7, 8, 9])
    ora_hi_ref, ora_hi_diag = _run_single_day_loop_oracle(svc_hi_lo, cfg_hi_lo, df_hi_lo, [8, 9, 10])

    # 검증 (Assert) — 1) detect(1.5) < refine(2.5): 비트 동치 및 비가격 상한 20.0 손계산 일치
    pd.testing.assert_frame_equal(res_lo_hi["refined_df"], ora_lo_ref, check_exact=True)
    pd.testing.assert_frame_equal(res_lo_hi["diagnostics"], ora_lo_diag, check_exact=True)
    assert float(res_lo_hi["refined_df"].loc[dates[9], "vol"]) == pytest.approx(20.0)
    assert int(res_lo_hi["diagnostics"].loc[dates[9], "clipped_feature_count"]) == 2
    assert int(res_lo_hi["diagnostics"].loc[dates[7], "clipped_feature_count"]) == 0

    # 2) detect(2.5) > refine(1.5): 비트 동치 + pos=9 중간값 미탐지 원값 보존 + pos=10 극단값 refine(1.5) 상한 클리핑
    pd.testing.assert_frame_equal(res_hi_lo["refined_df"], ora_hi_ref, check_exact=True)
    pd.testing.assert_frame_equal(res_hi_lo["diagnostics"], ora_hi_diag, check_exact=True)
    assert float(res_hi_lo["refined_df"].loc[dates[9], "vol"]) == pytest.approx(19.0)
    assert float(res_hi_lo["refined_df"].loc[dates[9], "px_close"]) == pytest.approx(mid_price_9)
    assert int(res_hi_lo["diagnostics"].loc[dates[9], "clipped_feature_count"]) == 0
    assert float(res_hi_lo["refined_df"].loc[dates[10], "vol"]) == pytest.approx(18.5)
    assert float(res_hi_lo["refined_df"].loc[dates[10], "px_close"]) == pytest.approx(expected_px_10)
    assert int(res_hi_lo["diagnostics"].loc[dates[10], "clipped_feature_count"]) == 2


# ==============================================================================
# 3. 중기 Kalman 극단값(±1e308 교대) 오버플로 후행 _ffill_2d_inplace & 경고 0건
# ==============================================================================
def test_execute_preprocessing_range_fast_path_kalman_extreme_overflow_ffill_no_warning() -> None:
    # 준비 (Arrange) — ±1e308 교대 후 3일 중기 결측으로 Kalman 상태가 NaN 발산 -> 후행 _ffill_2d_inplace 복원 및 np.quantile 오버플로
    dates = pd.date_range("2026-05-01", periods=12, freq="B")
    extreme_col = np.array(
        [
            -1e308,
            1e308,
            -1e308,
            1e308,
            -1e308,
            1e308,
            -1e308,
            np.nan,
            np.nan,
            np.nan,  # 3일 중기 결측(<= int(10*0.30)=3): Kalman x_state NaN -> ffill로 -1e308 복원
            100.0,
            200.0,  # past_level에 ±1e308 존재 -> np.quantile 오버플로 경고 차단 검증
        ],
        dtype=np.float64,
    )
    normal_col = np.linspace(10.0, 21.0, 12, dtype=np.float64)
    df = pd.DataFrame({"extreme_kalman": extreme_col, "normal": normal_col}, index=dates)
    cfg = _make_config(lookback=10, short_ratio=0.10, medium_ratio=0.30)
    svc = PreprocessorService(cfg)
    eval_positions = [9, 10, 11]

    # 실행 (Act) — Fast-Path는 RuntimeWarning 0건(-W error) 하에서 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        range_res = svc.execute_preprocessing_range(df, eval_positions)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        oracle_refined, oracle_diag = _run_single_day_loop_oracle(svc, cfg, df, eval_positions)

    # 검증 (Assert) — 1) 후행 _ffill_2d_inplace가 NaN을 직전 유한값(-1e308)으로 복원
    # 2) Fast-Path와 일반 1일 루프 결과 비트 동치
    assert float(range_res["refined_df"].loc[dates[9], "extreme_kalman"]) == -1e308
    assert np.isfinite(range_res["refined_df"]["extreme_kalman"]).all()
    pd.testing.assert_frame_equal(range_res["refined_df"], oracle_refined, check_exact=True)
    pd.testing.assert_frame_equal(range_res["diagnostics"], oracle_diag, check_exact=True)


# ==============================================================================
# 4. 일반 경로 안전 폴백: (a) 비표준/다중 정책 (b) 혼합 dtype/중복 컬럼 (c) 공통 휴장일
# ==============================================================================
def test_execute_preprocessing_range_safe_fallback_to_general_path() -> None:
    # 준비 (Arrange) — (a) 비표준/다중 정책(log_return + zscore + masking), (b) 혼합 dtype + columns.name, (c) 공통 휴장일
    dates = pd.date_range("2026-06-01", periods=16, freq="B")
    idx = np.arange(16, dtype=np.float64)

    # (a) 다중 정책(log_return + iqr + masking) 입력: 장기 결측 + 스파이크 + 과거 IQR > 0 대비 보호 스텝 급변
    base_num = pd.DataFrame(
        {
            "px_close": 100.0 * (1.01 ** idx),
            "long_metric": np.linspace(10.0, 25.0, 16),
            "spiky_metric": [10.0, 11.0, 12.0, 13.0, 14.0, 11.0, 12.0, 13.0, 14.0, 12.0, 13.0, 12.0, 13.0, 14.0, 500.0, 12.0],
            "step_protected": [5.0, 5.5, 6.0, 6.5, 5.0, 5.5, 6.0, 6.5, 5.0, 5.5, 6.0, 6.5, 5.0, 5.5, 500.0, 500.0],
        },
        index=dates,
        dtype=np.float64,
    )
    base_num.loc[dates[10:15], "long_metric"] = np.nan  # 5일 장기 결측

    cfg_multi = _make_config(
        lookback=10,
        log_return_enabled=True,
        iqr_enabled=True,
        zscore_enabled=True,
        clipping_enabled=False,
        masking_enabled=True,
    )
    svc_multi = PreprocessorService(cfg_multi)

    # (b) 비-float64 혼합 dtype(float32, Int64, Float64, string) + 장기 격리 + 과거 IQR > 0 보호 스텝 급변 + columns.name
    df_mixed = pd.DataFrame(
        {
            "f32_col": np.linspace(10.0, 25.0, 16, dtype=np.float32),
            "ext_float": pd.array(
                [10.0, 11.0, 12.0, 13.0, 14.0, 11.0, 12.0, 13.0, 14.0, 12.0, 13.0, 12.0, 13.0, 14.0, 999.0, 12.0],
                dtype="Float64",
            ),
            "long_ext": pd.array(
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, 16.0],
                dtype="Float64",
            ),
            "step_protected": pd.array(
                [5.0, 5.5, 6.0, 6.5, 5.0, 5.5, 6.0, 6.5, 5.0, 5.5, 6.0, 6.5, 5.0, 5.5, 500.0, 500.0],
                dtype="Float64",
            ),
            "ext_int": pd.array(list(range(1, 17)), dtype="Int64"),
            "tag": pd.array(["A"] * 16, dtype="string"),
        },
        index=dates,
    )
    df_mixed.columns.name = "feature_axis"

    # (c) 표준 단일 정책 + float64 + 공통 휴장일(idx 5~6):
    # lookback=8(window_len=9) -> pos=12([4..12], 휴장일 폴백) 및 pos=15([7..15], 휴장일 이탈 Fast-Path) 단일 호출 경유
    df_holiday = pd.DataFrame(
        {
            "kospi_close": 100.0 * (1.01 ** idx),
            "vol": np.linspace(1000.0, 1150.0, 16),
            "step_protected": [
                4.0, 4.5, 5.0, 5.5, 4.0, 4.5, 5.0, 5.5, 4.0, 4.5, 5.0, 5.5, 400.0, 4.5, 5.0, 450.0
            ],
        },
        index=dates,
        dtype=np.float64,
    )
    df_holiday.iloc[5:7] = np.nan  # 공통 휴장일 2일(인덱스 5, 6)
    df_holiday.loc[dates[12], "vol"] = 9000.0  # 휴장일 포함 윈도우([4..12]) 내 스파이크
    df_holiday.loc[dates[15], "vol"] = 9500.0  # 휴장일 이탈 Fast-Path 윈도우([7..15]) 내 스파이크
    cfg_std = _make_config(lookback=8)
    svc_std = PreprocessorService(cfg_std)

    # 실행 (Act) — 3종 폴백 경로 모두 skip_outlier_cols 포함해 1일 루프와 대조
    skip_cols = {"step_protected"}
    eval_pos_a = [13, 14, 15]
    res_multi = svc_multi.execute_preprocessing_range(base_num, eval_pos_a, skip_outlier_cols=skip_cols)
    ora_multi_ref, ora_multi_diag = _run_single_day_loop_oracle(
        svc_multi, cfg_multi, base_num, eval_pos_a, skip_outlier_cols=skip_cols
    )

    res_mixed = svc_std.execute_preprocessing_range(df_mixed, [14, 15], skip_outlier_cols=skip_cols)
    ora_mixed_ref, ora_mixed_diag = _run_single_day_loop_oracle(
        svc_std, cfg_std, df_mixed, [14, 15], skip_outlier_cols=skip_cols
    )

    eval_pos_hol = [11, 12, 15]
    res_hol = svc_std.execute_preprocessing_range(df_holiday, eval_pos_hol, skip_outlier_cols=skip_cols)
    ora_hol_ref, ora_hol_diag = _run_single_day_loop_oracle(
        svc_std, cfg_std, df_holiday, eval_pos_hol, skip_outlier_cols=skip_cols
    )

    # 검증 (Assert) — (a) 다중/마스킹 정책: 1일 루프 동치 + 보호 스텝 500.0 보존 + 변경 셀 2건 + 장기 JSON
    pd.testing.assert_frame_equal(res_multi["refined_df"], ora_multi_ref, check_exact=True)
    pd.testing.assert_frame_equal(res_multi["diagnostics"], ora_multi_diag, check_exact=True)
    assert float(res_multi["refined_df"].loc[dates[14], "spiky_metric"]) == pytest.approx(14.0)
    assert float(res_multi["refined_df"].loc[dates[14], "step_protected"]) == pytest.approx(500.0)
    assert int(res_multi["diagnostics"].loc[dates[14], "clipped_feature_count"]) == 2
    assert json.loads(str(res_multi["diagnostics"].loc[dates[14], "long_missing_features"])) == [
        "long_metric"
    ]

    # (b) 혼합 dtype: 비클리핑 float32·Int64·string·보호 Float64 dtype과 columns.name 보존 + 1일 루프 비트 동치
    pd.testing.assert_frame_equal(res_mixed["refined_df"], ora_mixed_ref, check_exact=True)
    pd.testing.assert_frame_equal(res_mixed["diagnostics"], ora_mixed_diag, check_exact=True)
    assert res_mixed["refined_df"].columns.name == "feature_axis"
    assert res_mixed["refined_df"]["f32_col"].dtype == np.dtype(np.float32)
    assert res_mixed["refined_df"]["step_protected"].dtype == pd.Float64Dtype()
    assert res_mixed["refined_df"]["ext_int"].dtype == pd.Int64Dtype()
    assert res_mixed["refined_df"]["tag"].dtype == pd.StringDtype()
    assert float(res_mixed["refined_df"].loc[dates[14], "ext_float"]) < 999.0
    assert float(res_mixed["refined_df"].loc[dates[14], "step_protected"]) == pytest.approx(500.0)

    # (c) 공통 휴장일 포함([4..12])·이탈 Fast-Path([7..15]) 윈도우 모두 1일 루프 비트 동치 + 보호 스텝 400/450 보존
    pd.testing.assert_frame_equal(res_hol["refined_df"], ora_hol_ref, check_exact=True)
    pd.testing.assert_frame_equal(res_hol["diagnostics"], ora_hol_diag, check_exact=True)
    assert float(res_hol["refined_df"].loc[dates[12], "step_protected"]) == pytest.approx(400.0)
    assert float(res_hol["refined_df"].loc[dates[15], "step_protected"]) == pytest.approx(450.0)
    assert float(res_hol["refined_df"].loc[dates[12], "vol"]) < 9000.0
    assert float(res_hol["refined_df"].loc[dates[15], "vol"]) < 9500.0


# ==============================================================================
# 5. eval_positions 경계 · 빈 구간 · 예외 Fail-Fast 계약
# ==============================================================================
def test_execute_preprocessing_range_eval_positions_boundaries_and_fail_fast_guards() -> None:
    # 준비 (Arrange) — 6행 합성 float64 프레임
    dates = pd.date_range("2026-07-01", periods=6, freq="B")
    df = pd.DataFrame(
        {"a": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0], "b": [20.0, 21.0, 22.0, 23.0, 24.0, 25.0]},
        index=dates,
        dtype=np.float64,
    )
    svc = PreprocessorService(_make_config(lookback=4))

    # 실행 (Act) — 1) eval_positions=None(전 행), 1D ndarray, 임의 순서/반복 위치, 빈 시퀀스
    res_all = svc.execute_preprocessing_range(df, eval_positions=None)
    res_ndarray = svc.execute_preprocessing_range(df, eval_positions=np.array([2, 5], dtype=np.int64))
    res_reordered = svc.execute_preprocessing_range(df, eval_positions=(4, 1, 4))
    res_empty = svc.execute_preprocessing_range(df, eval_positions=[])

    # 검증 (Assert) — 1) 정상 경계 결과 계약
    assert len(res_all["refined_df"]) == 6
    assert list(res_all["refined_df"].index) == list(dates)
    assert list(res_ndarray["refined_df"].index) == [dates[2], dates[5]]
    assert list(res_reordered["refined_df"].index) == [dates[4], dates[1], dates[4]]

    assert res_empty["refined_df"].empty
    assert list(res_empty["refined_df"].columns) == ["a", "b"]
    empty_diag = res_empty["diagnostics"]
    assert empty_diag.empty
    assert list(empty_diag.columns) == [
        "total_feature_count",
        "missing_feature_ratio",
        "long_missing_feature_count",
        "imputed_feature_count",
        "clipped_feature_count",
        "target_sample_weight",
        "long_missing_features",
    ]
    assert empty_diag["total_feature_count"].dtype == np.int32
    assert empty_diag["missing_feature_ratio"].dtype == np.float64
    assert empty_diag["long_missing_features"].dtype == object

    # 2) 빈/비-DataFrame 입력 및 skip_outlier_cols 오입력 Fail-Fast
    with pytest.raises(EmptyInputDataError):
        svc.execute_preprocessing_range(pd.DataFrame())
    with pytest.raises(PreprocessorServiceError):
        svc.execute_preprocessing_range([[1.0, 2.0]])  # type: ignore[arg-type]
    with pytest.raises(PreprocessorServiceError):
        svc.execute_preprocessing_range(df, [0], skip_outlier_cols="a")

    # 3) 잘못된 eval_positions 컨테이너·차원·타입·범위 이탈 Fail-Fast
    invalid_positions: list[Any] = [
        "01",
        b"0",
        {0, 1},
        np.array([[0, 1]]),
        [True],
        [np.bool_(False)],
        [1.5],
        ["0"],
        [-1],
        [6],
    ]
    for bad_pos in invalid_positions:
        with pytest.raises(PreprocessorServiceError):
            svc.execute_preprocessing_range(df, eval_positions=bad_pos)

    # 4) 중복 컬럼명 프레임은 Fast-Path 미적격으로 일반 경로에 폴백되어 job·range 일관 PreprocessorServiceError 래핑
    dup_col_df = pd.DataFrame(
        np.column_stack([np.linspace(10.0, 15.0, 6), np.linspace(20.0, 25.0, 6)]),
        index=dates,
        columns=["dup", "dup"],
    )
    with pytest.raises(PreprocessorServiceError):
        svc.execute_preprocessing_job(dup_col_df)
    with pytest.raises(PreprocessorServiceError):
        svc.execute_preprocessing_range(dup_col_df, [5])
