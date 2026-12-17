"""실제 configs/*.yaml 기반 전처리 4단계 인과성·휴장일 격리·멀티 전략·Fail-Fast 통합 테스트.

핵심 `>` 흐름 1:1 매핑:
1. 흐름 1 (정상 흐름 — 실제 YAML 기반 4단계 인과 전처리 · 휴장일 격리 및 다중 도메인 동시 정제):
   `test_real_yaml_four_stage_causality_holiday_isolation_and_multi_domain_refinement`
2. 흐름 2 (시계열 인과성 · 롤링 시뮬레이션 흐름 — 멀티 스텝 Prefix Invariance):
   `test_multi_step_rolling_and_prefix_invariance_guarantees_zero_lookahead_bias`
3. 흐름 3 (모듈 연동 · 런타임 오버라이드 흐름 — 멀티 전략 교차 버킷 · 초단기 lookback · Cold Start · ExtensionDtype 보존):
   `test_runtime_overrides_short_lookback_cold_start_multi_strategy_and_extension_dtypes`
4. 흐름 4 (실패 · 경계 흐름 — 설정 스키마 오류 및 서비스 입력 계약 Fail-Fast):
   `test_invalid_config_overrides_service_contract_fail_fast_and_snapshot_isolation`
"""

import logging
import math
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.common.log import LogManager
from src.config import load_config
from src.exceptions import (
    AriaError,
    ConfigErrorCode,
    ConfigurationError,
    EmptyInputDataError,
    ImputationExecutionError,
    PreprocessorServiceError,
)
from src.preprocessor.preprocessor_factory import PreprocessorTasks, create_preprocessor_tasks
from src.preprocessor.preprocessor_service import PreprocessorService
from src.preprocessor.tasks.missing_value_imputation import build_holiday_row_mask

_DEFAULT_BUCKET_KEY = "bucket_impute_locf_detect_iqr_refine_clipping"
_IQR_DETECT_PATTERN = re.compile(
    r"수리 엔진 \[iqr\s+\] -> 오염도:\s+[0-9.]+% \(총\s+(\d+)개 비정상 좌표 검출\)"
)


def _build_flow1_trading_and_holiday_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """흐름 1 검증용 비휴장 20거래일 프레임과 5일 공통 연휴 포함 25거래일 프레임을 생성한다."""
    all_dates = pd.date_range("2026-01-05", periods=25, freq="B")
    holiday_slice = slice(12, 17)  # 중간 5거래일 공통 휴장일 (비휴장 12일 + 휴장 5일 + 비휴장 8일)
    trading_dates = all_dates[:12].append(all_dates[17:])  # 비휴장 20거래일 (목표일 all_dates[-1] 공유)

    # 1) 강세 추세(양수 가격 컬럼): 일간 수익률 +0.8%~+1.2% 완만한 상승 -> 오탐 없이 보존
    kospi_factors = [1.008, 1.012, 1.009, 1.011]
    kospi_close = [2500.0]
    for step in range(19):
        kospi_close.append(kospi_close[-1] * kospi_factors[step % len(kospi_factors)])

    # 2) 단기 연휴 양옆 2일 결측(trading idx 11, 12 -> 25일 프레임에서는 연휴 포함 7행 연속 NaN)
    bridge_factors = [1.005, 0.996, 1.004, 0.995]
    bridge_close = [100.0]
    for step in range(19):
        bridge_close.append(bridge_close[-1] * bridge_factors[step % len(bridge_factors)])
    bridge_close[11] = np.nan
    bridge_close[12] = np.nan

    # 3) 중기 5일 결측(trading idx 6..10, 연휴 이전 위치 -> 비휴장/연휴 프레임 칼만 추정치 완전 동일)
    mid_factors = [1.008, 0.993, 1.009, 0.992]
    mid_close = [500.0]
    for step in range(19):
        mid_close.append(mid_close[-1] * mid_factors[step % len(mid_factors)])
    for gap_idx in range(6, 11):
        mid_close[gap_idx] = np.nan

    # 4) 장기 6일 결측(trading idx 14..19, 목표일 포함 -> NaN 격리 · mask=1 · weight=0.0)
    long_close = [300.0 + float(i) for i in range(20)]
    for gap_idx in range(14, 20):
        long_close[gap_idx] = np.nan

    # 5) 금리 동결 후 정상 인하(비가격 레벨 컬럼: 19일 3.50 동결 -> 목표일 3.25 정상 인하)
    bok_rate = [3.50] * 19 + [3.25]

    # 6) 비가격 거래량 극단 스파이크(t=0..18 정상 분포 -> 목표일 t=19 극단 스파이크 50_000.0)
    volume = [1000.0 + 50.0 * float(i % 5) for i in range(19)] + [50_000.0]

    # 7) 가격 단일 스파이크 후 정상 복귀(t=17 단일 스파이크 250.0 -> t=18, 19 정상 복귀 보존)
    spiky_factors = [1.008, 0.993, 1.007, 0.992]
    spiky_close = [100.0]
    for step in range(16):
        spiky_close.append(spiky_close[-1] * spiky_factors[step % len(spiky_factors)])
    spiky_close.extend([250.0, spiky_close[-1] * 1.004, 100.3])

    # 8) 보조 컬럼(비가격 무결측 거시·환율 지표)
    aux_fx = [1350.0 + 2.0 * float(i % 4) for i in range(20)]

    df_20 = pd.DataFrame(
        {
            "kis_kospi_daily_close": kospi_close,
            "bridge_close": bridge_close,
            "mid_close": mid_close,
            "long_close": long_close,
            "ecos_bok_base_rate_daily_value": bok_rate,
            "kis_kospi_daily_volume": volume,
            "spiky_close": spiky_close,
            "aux_usd_krw_daily_value": aux_fx,
        },
        index=trading_dates,
    )

    df_25 = pd.DataFrame(np.nan, index=all_dates, columns=df_20.columns, dtype=float)
    df_25.loc[trading_dates] = df_20
    assert df_25.iloc[holiday_slice].isna().all().all()
    return df_20, df_25, all_dates[-1]


def _build_flow2_causality_frame() -> tuple[pd.DataFrame, list[int]]:
    """흐름 2 검증용 30거래일 + 3일 연휴(총 33행) 시계열과 각 비휴장 거래일의 행 위치를 반환한다."""
    all_dates = pd.date_range("2026-01-05", periods=33, freq="B")
    holiday_positions = {5, 6, 7}
    trading_positions = [pos for pos in range(len(all_dates)) if pos not in holiday_positions]
    assert len(trading_positions) == 30

    # 비휴장 30거래일 기준 시계열 구성
    kospi_factors = [1.007, 1.011, 1.008, 1.010]
    kospi_close = [2500.0]
    for step in range(29):
        kospi_close.append(kospi_close[-1] * kospi_factors[step % len(kospi_factors)])

    # 단기 2일 결측(trading idx 4, 5 -> 연휴 양옆 2거래일) + t=22(trading idx 21) 단독 결측 -> 슬라이딩 bfill 변이 탐지
    short_factors = [1.004, 0.996, 1.005, 0.995]
    short_close = [150.0]
    for step in range(29):
        short_close.append(short_close[-1] * short_factors[step % len(short_factors)])
    short_close[4] = np.nan
    short_close[5] = np.nan
    short_close[21] = np.nan  # t=22 슬라이딩 평가 시점 LOCF 인과 검증(bfill 차단)

    # 중기 4일 결측(trading idx 10..13) + t=20(idx 19)·t=24(idx 23) 단독 결측 -> 접두사·슬라이딩 RTS 변이 동시 탐지
    # 양방향 변동성 + 직전일(step=17) 상승으로 칼만 추정치와 직전 관측치(LOCF) 간 명확한 괴리 확보
    mid_factors = [0.990, 1.012, 0.992, 1.011]
    mid_close = [400.0]
    for step in range(29):
        mid_close.append(mid_close[-1] * mid_factors[step % len(mid_factors)])
    for gap_idx in range(10, 14):
        mid_close[gap_idx] = np.nan
    mid_close[19] = np.nan  # t=20 시점에 칼만 전방 추정치·공분산 주입 직접 검증
    mid_close[23] = np.nan  # t=24 슬라이딩 평가 시점 칼만 전방 인과 검증(RTS 차단)

    # 장기 8일 결측(trading idx 12..19, t=20 포함 -> 모든 20~30일 윈도우에서 장기 NaN 격리)
    long_close = [300.0 + float(i) for i in range(30)]
    for gap_idx in range(12, 20):
        long_close[gap_idx] = np.nan

    # 비가격 거래량: t=22(trading idx 21)에 목표일 극단 스파이크 주입
    volume = [1000.0 + 50.0 * float(i % 5) for i in range(30)]
    volume[21] = 80_000.0

    # 가격 스파이크: t=23(trading idx 22)에 극단 스파이크 후 t=24(trading idx 23) 정상 복귀
    spiky_factors = [1.008, 0.993, 1.007, 0.992]
    spiky_close = [100.0]
    for step in range(29):
        spiky_close.append(spiky_close[-1] * spiky_factors[step % len(spiky_factors)])
    spiky_close[22] = 300.0
    spiky_close[23] = spiky_close[21] * 1.003

    aux_rate = [3.50] * 30

    df_33 = pd.DataFrame(
        np.nan,
        index=all_dates,
        columns=[
            "kis_kospi_daily_close",
            "short_close",
            "mid_close",
            "long_close",
            "kis_kospi_daily_volume",
            "spiky_close",
            "ecos_bok_base_rate_daily_value",
        ],
        dtype=float,
    )
    trading_index = all_dates[trading_positions]
    df_33.loc[trading_index, "kis_kospi_daily_close"] = kospi_close
    df_33.loc[trading_index, "short_close"] = short_close
    df_33.loc[trading_index, "mid_close"] = mid_close
    df_33.loc[trading_index, "long_close"] = long_close
    df_33.loc[trading_index, "kis_kospi_daily_volume"] = volume
    df_33.loc[trading_index, "spiky_close"] = spiky_close
    df_33.loc[trading_index, "ecos_bok_base_rate_daily_value"] = aux_rate
    return df_33, trading_positions


def _compute_forward_kalman_last_estimate(
    series: pd.Series,
    holiday_mask: np.ndarray,
    *,
    q_var: float,
    r_var: float,
) -> float:
    """휴장일 선제 ffill 반영 후 무정보 사전분포 순수 전방 칼만 필터의 최종 시점 상태 추정치를 독립 산출한다."""
    ffilled = series.ffill()
    prepared = series.where(~holiday_mask, ffilled).to_numpy(dtype=float)
    first_valid_idx = int(np.flatnonzero(np.isfinite(prepared))[0])
    x_state = float(prepared[first_valid_idx])
    p_state = float(r_var)
    for idx in range(first_valid_idx + 1, len(prepared)):
        p_pred = p_state + q_var
        val = prepared[idx]
        if np.isfinite(val):
            gain = p_pred / (p_pred + r_var)
            x_state = x_state + gain * (float(val) - x_state)
            p_state = (1.0 - gain) * p_pred
        else:
            p_state = p_pred
    return x_state


def _run_full_horizon_real_tasks(
    df: pd.DataFrame,
    tasks: PreprocessorTasks,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """사전 조립된 4단계 태스크를 전체 시계열에 실배선 실행해 비휴장 정제 버킷과 마스크를 반환한다."""
    diag = tasks.missing_diagnosis.execute(df)
    imp = tasks.missing_imputation.execute(df, diag)
    holiday_mask = build_holiday_row_mask(df.index, diag["market_holiday_timestamps"])
    trading_buckets = {
        key: value.loc[~holiday_mask]
        for key, value in imp.items()
        if key.startswith("bucket_") and isinstance(value, pd.DataFrame)
    }
    out_diag = tasks.outlier_diagnosis.execute(trading_buckets)
    out_ref = tasks.outlier_refinement.execute(trading_buckets, out_diag)
    return (
        out_ref[_DEFAULT_BUCKET_KEY],
        imp["missing_indicator_mask"],
        imp["target_sample_weights"],
    )


# ==============================================================================
# 흐름 1: 정상 흐름 — 실제 YAML 기반 4단계 인과 전처리 · 휴장일 격리 및 다중 도메인 동시 정제
# ==============================================================================
def test_real_yaml_four_stage_causality_holiday_isolation_and_multi_domain_refinement(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 준비 (Arrange) — 실제 configs/*.yaml 로드, 20일 vs 25일(중간 5일 공통 연휴) 다중 도메인 프레임 및 독립 손계산 상한 구성
    cfg = load_config(env="dev", domains=["pipeline"])
    assert cfg.pipeline is not None
    prep_cfg = cfg.pipeline.preprocessing

    df_20, df_25, target_date = _build_flow1_trading_and_holiday_frames()
    snap_20 = df_20.copy(deep=True)
    snap_25 = df_25.copy(deep=True)

    # 비가격 거래량 과거 19거래일(shift(1)) 독립 손계산 IQR 상한 (multiplier=1.5)
    past_19_volume = df_20["kis_kospi_daily_volume"].iloc[:19].to_numpy(dtype=float)
    q1_vol = float(np.quantile(past_19_volume, 0.25))
    q3_vol = float(np.quantile(past_19_volume, 0.75))
    expected_volume_upper = q3_vol + prep_cfg.outlier_refinement.clipping.multiplier * (q3_vol - q1_vol)

    monkeypatch.setattr(LogManager.get_logger(), "propagate", True)
    svc_25 = PreprocessorService(prep_cfg)
    svc_20 = PreprocessorService(prep_cfg)

    # 실행 (Act) — FutureWarning/RuntimeWarning 차단 하에 25일·20일 실배선 실행 및 요약 로깅 수집
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", RuntimeWarning)
        res_25 = svc_25.execute_preprocessing_job(df_25)
        res_20 = svc_20.execute_preprocessing_job(df_20)

    with caplog.at_level(logging.INFO, logger="APP.PreprocessorService"):
        caplog.clear()
        svc_25.log_preprocessing_summary()
        summary_log_25 = caplog.text

        caplog.clear()
        svc_20.log_preprocessing_summary()
        summary_log_20 = caplog.text

    # 검증 (Assert) — 입력 불변성, 25일 vs 20일 비트 동치, 추세·금리·스파이크 복원·거래량 손계산, 요약 로그 일치
    pd.testing.assert_frame_equal(df_20, snap_20)
    pd.testing.assert_frame_equal(df_25, snap_25)

    assert set(res_25.keys()) == {
        _DEFAULT_BUCKET_KEY,
        "missing_indicator_mask",
        "target_sample_weights",
    }
    assert set(res_20.keys()) == set(res_25.keys())

    bucket_25 = res_25[_DEFAULT_BUCKET_KEY]
    bucket_20 = res_20[_DEFAULT_BUCKET_KEY]
    mask_25 = res_25["missing_indicator_mask"]
    mask_20 = res_20["missing_indicator_mask"]
    weights_25 = res_25["target_sample_weights"]
    weights_20 = res_20["target_sample_weights"]

    assert len(bucket_25) == 1 and bucket_25.index[0] == target_date
    pd.testing.assert_frame_equal(bucket_25, bucket_20, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(mask_25, mask_20, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(weights_25, weights_20, check_exact=True, check_freq=False)

    # 다중 도메인 정제 결과 검증: 강세 추세 보존 · 금리 인하 보존 · 거래량 손계산 클리핑 · 가격 스파이크 복귀 보존 · 장기 NaN 격리
    assert bucket_25.loc[target_date, "kis_kospi_daily_close"] == pytest.approx(
        df_20.loc[target_date, "kis_kospi_daily_close"]
    )
    assert bucket_25.loc[target_date, "mid_close"] == pytest.approx(
        df_20.loc[target_date, "mid_close"]
    )
    assert bucket_25.loc[target_date, "aux_usd_krw_daily_value"] == pytest.approx(
        df_20.loc[target_date, "aux_usd_krw_daily_value"]
    )
    assert bucket_25.loc[target_date, "ecos_bok_base_rate_daily_value"] == pytest.approx(3.25)
    assert bucket_25.loc[target_date, "kis_kospi_daily_volume"] == pytest.approx(expected_volume_upper)
    assert bucket_25.loc[target_date, "spiky_close"] == pytest.approx(100.3)
    assert pd.isna(bucket_25.loc[target_date, "long_close"])
    assert int(mask_25.loc[target_date, "long_close"]) == 1
    assert float(weights_25.loc[target_date, "long_close"]) == pytest.approx(0.0)
    assert int(mask_25.loc[target_date, "bridge_close"]) == 0
    assert float(weights_25.loc[target_date, "bridge_close"]) == pytest.approx(1.0)
    assert int(mask_25.loc[target_date, "mid_close"]) == 0
    assert float(weights_25.loc[target_date, "mid_close"]) == pytest.approx(1.0)

    # caplog 요약 로그 검증: 휴장일 5일 vs 0일, 단기 1 / 중기 1 / 장기 1, 두 실행 IQR 검출 좌표 총수 일치
    assert "시장 공통 휴장 / 시스템 다운 전체 암전 일수 : 5 일" in summary_log_25
    assert "시장 공통 휴장 / 시스템 다운 전체 암전 일수 : 0 일" in summary_log_20
    for log_text in (summary_log_25, summary_log_20):
        assert "25% 임계치(6일 이상) 장기 거래정지 및 격리 자산수 : 1 종" in log_text
        assert "단기 결측 처리 자산 수 (LOCF/LogReturn/MA 병렬 분기)  : 1 종" in log_text
        assert "중기 결측 처리 자산 수 (단변량 전방 Kalman Filter)    : 1 종" in log_text
        assert "장기 결측 격리 무력화 자산 수 (Loss Neutralization 마스크) : 1 종" in log_text

    match_25 = _IQR_DETECT_PATTERN.search(summary_log_25)
    match_20 = _IQR_DETECT_PATTERN.search(summary_log_20)
    assert match_25 is not None and match_20 is not None
    iqr_count_25 = int(match_25.group(1))
    iqr_count_20 = int(match_20.group(1))
    assert iqr_count_25 == iqr_count_20 == 2


# ==============================================================================
# 흐름 2: 시계열 인과성 · 롤링 시뮬레이션 흐름 — 멀티 스텝 Prefix Invariance
# ==============================================================================
def test_multi_step_rolling_and_prefix_invariance_guarantees_zero_lookahead_bias() -> None:
    # 준비 (Arrange) — 실제 YAML 기반 PreprocessorService 및 30거래일(+3일 연휴) 시계열 구성
    cfg = load_config(env="dev", domains=["pipeline"])
    assert cfg.pipeline is not None
    prep_cfg = cfg.pipeline.preprocessing

    base_df, trading_positions = _build_flow2_causality_frame()
    base_snapshot = base_df.copy(deep=True)
    eval_trading_days = (20, 21, 22, 23, 24)  # 1-based 거래일 번호 (trading_positions[19..23])

    # t=20(거래일 인덱스 19) mid_close의 실제 YAML Q/R 및 비기본 오버라이드(Q=0.5, R=0.2) 독립 전방 칼만 손계산
    t20_cutoff = trading_positions[19] + 1
    t20_holiday_mask = np.zeros(t20_cutoff, dtype=bool)
    t20_holiday_mask[5:8] = True
    expected_t20_mid_kalman = _compute_forward_kalman_last_estimate(
        base_df["mid_close"].iloc[:t20_cutoff],
        t20_holiday_mask,
        q_var=prep_cfg.missing_value_imputation.kalman.transition_covariance,
        r_var=prep_cfg.missing_value_imputation.kalman.observation_covariance,
    )
    last_valid_mid_before_t20 = float(base_df.iloc[trading_positions[18]]["mid_close"])

    override_q, override_r = 0.5, 0.2
    kalman_override_cfg = load_config(
        env="dev",
        domains=["pipeline"],
        overrides={
            "pipeline.preprocessing.missing_value_imputation.kalman.transition_covariance": override_q,
            "pipeline.preprocessing.missing_value_imputation.kalman.observation_covariance": override_r,
        },
    )
    assert kalman_override_cfg.pipeline is not None
    expected_t20_mid_kalman_override = _compute_forward_kalman_last_estimate(
        base_df["mid_close"].iloc[:t20_cutoff],
        t20_holiday_mask,
        q_var=override_q,
        r_var=override_r,
    )
    kalman_override_svc = PreprocessorService(kalman_override_cfg.pipeline.preprocessing)

    # t=22(거래일 인덱스 21) 비가격 거래량 스파이크의 과거 20 비휴장 영업일(shift(1)) 독립 손계산 상한
    trading_only_volume = base_df.iloc[trading_positions]["kis_kospi_daily_volume"].to_numpy(dtype=float)
    past_20_volume = trading_only_volume[1:21]
    q1_vol = float(np.quantile(past_20_volume, 0.25))
    q3_vol = float(np.quantile(past_20_volume, 0.75))
    expected_t22_volume_upper = q3_vol + prep_cfg.outlier_refinement.clipping.multiplier * (q3_vol - q1_vol)

    # t=23(거래일 인덱스 22) 가격 스파이크의 과거 20 비휴장 로그 수익률 독립 손계산 클리핑 상한
    trading_only_spiky = base_df.iloc[trading_positions]["spiky_close"].to_numpy(dtype=float)
    past_20_log_rets = np.diff(np.log(trading_only_spiky[1:22]))  # 길이 20 (idx 1->2 .. idx 20->21)
    q1_ret = float(np.quantile(past_20_log_rets, 0.25))
    q3_ret = float(np.quantile(past_20_log_rets, 0.75))
    upper_ret = q3_ret + prep_cfg.outlier_refinement.clipping.multiplier * (q3_ret - q1_ret)
    expected_t23_spiky_clipped = float(trading_only_spiky[21]) * math.exp(upper_ret)

    svc = PreprocessorService(prep_cfg)
    real_tasks = create_preprocessor_tasks(prep_cfg)
    future_cols = [
        "kis_kospi_daily_close",
        "short_close",
        "mid_close",
        "kis_kospi_daily_volume",
        "spiky_close",
        "ecos_bok_base_rate_daily_value",
    ]
    sliding_trading_days = (22, 23, 24)  # slide_start_pos > 0인 실제 창 이동 시점

    # 실행 (Act) — 1) 전체 30거래일 기준 실행  2) t=20..24 확장 접두사·t=22..24 슬라이딩·미래 교란 대조 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", RuntimeWarning)

        full_clean_bucket, full_clean_mask, full_clean_weights = _run_full_horizon_real_tasks(
            base_df,
            real_tasks,
        )
        t20_kalman_override_res = kalman_override_svc.execute_preprocessing_job(base_df.iloc[:t20_cutoff])

        prefix_results: dict[int, dict[str, pd.DataFrame]] = {}
        perturbed_full_results: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
        sliding_clean_results: dict[int, dict[str, pd.DataFrame]] = {}
        sliding_perturbed_full_results: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

        for trading_day in eval_trading_days:
            end_pos = trading_positions[trading_day - 1]
            cutoff = end_pos + 1

            # t+1 이후 미래 구간을 극단 유한값(1e8), 무한대(np.inf), 결측(NaN)으로 교란
            perturbed_df = base_df.copy(deep=True)
            perturbed_df.iloc[cutoff, perturbed_df.columns.get_indexer(future_cols)] = 1e8
            perturbed_df.iloc[cutoff + 1, perturbed_df.columns.get_indexer(future_cols)] = np.inf
            perturbed_df.iloc[
                cutoff + 2,
                perturbed_df.columns.get_indexer(["mid_close", "kis_kospi_daily_volume"]),
            ] = np.nan
            perturbed_df.iloc[cutoff + 3 :, perturbed_df.columns.get_indexer(future_cols)] = 1e8

            # 동일 서비스 인스턴스에 극단 미래 포함 전체 프레임을 먼저 통과시켜 호출 간 상태 무오염도 동시 검증
            svc.execute_preprocessing_job(perturbed_df)
            prefix_results[trading_day] = svc.execute_preprocessing_job(base_df.iloc[:cutoff])
            perturbed_full_results[trading_day] = _run_full_horizon_real_tasks(perturbed_df, real_tasks)

            # 창이 실제 이동하는 t=22..24: 절단 슬라이딩 윈도우 vs 미래 교란 포함 슬라이딩 전체 실배선 대조
            if trading_day in sliding_trading_days:
                slide_start_pos = trading_positions[trading_day - 21]
                sliding_clean_results[trading_day] = svc.execute_preprocessing_job(
                    base_df.iloc[slide_start_pos:cutoff]
                )
                sliding_perturbed_full_results[trading_day] = _run_full_horizon_real_tasks(
                    perturbed_df.iloc[slide_start_pos:],
                    real_tasks,
                )

    # 검증 (Assert) — 확장 접두사(t=20..24)·슬라이딩(t=22..24) 비트 단위 Prefix Invariance 및 독립 손계산 일치
    pd.testing.assert_frame_equal(base_df, base_snapshot)

    for trading_day in eval_trading_days:
        target_ts = base_df.index[trading_positions[trading_day - 1]]
        prefix_art = prefix_results[trading_day]
        pert_bucket, pert_mask, pert_weights = perturbed_full_results[trading_day]

        pd.testing.assert_frame_equal(
            prefix_art[_DEFAULT_BUCKET_KEY],
            full_clean_bucket.loc[[target_ts]],
            check_exact=True,
            check_freq=False,
        )
        pd.testing.assert_frame_equal(
            prefix_art[_DEFAULT_BUCKET_KEY],
            pert_bucket.loc[[target_ts]],
            check_exact=True,
            check_freq=False,
        )
        pd.testing.assert_frame_equal(
            prefix_art["missing_indicator_mask"],
            full_clean_mask.loc[[target_ts]],
            check_exact=True,
            check_freq=False,
        )
        pd.testing.assert_frame_equal(
            prefix_art["missing_indicator_mask"],
            pert_mask.loc[[target_ts]],
            check_exact=True,
            check_freq=False,
        )
        pd.testing.assert_frame_equal(
            prefix_art["target_sample_weights"],
            full_clean_weights.loc[[target_ts]],
            check_exact=True,
            check_freq=False,
        )
        pd.testing.assert_frame_equal(
            prefix_art["target_sample_weights"],
            pert_weights.loc[[target_ts]],
            check_exact=True,
            check_freq=False,
        )

        if trading_day in sliding_trading_days:
            slide_art = sliding_clean_results[trading_day]
            slide_pert_bucket, slide_pert_mask, slide_pert_weights = sliding_perturbed_full_results[
                trading_day
            ]
            pd.testing.assert_frame_equal(
                slide_art[_DEFAULT_BUCKET_KEY],
                slide_pert_bucket.loc[[target_ts]],
                check_exact=True,
                check_freq=False,
            )
            pd.testing.assert_frame_equal(
                slide_art["missing_indicator_mask"],
                slide_pert_mask.loc[[target_ts]],
                check_exact=True,
                check_freq=False,
            )
            pd.testing.assert_frame_equal(
                slide_art["target_sample_weights"],
                slide_pert_weights.loc[[target_ts]],
                check_exact=True,
                check_freq=False,
            )

    # t=20 중기 결측 전방 칼만 추정치: 기본 YAML(0.05/1.0) 및 비기본 오버라이드(0.5/0.2) 공분산 실배선 검증
    t20_ts = base_df.index[trading_positions[19]]
    t20_mid_val = float(prefix_results[20][_DEFAULT_BUCKET_KEY].loc[t20_ts, "mid_close"])
    t20_mid_override_val = float(t20_kalman_override_res[_DEFAULT_BUCKET_KEY].loc[t20_ts, "mid_close"])
    assert t20_mid_val == pytest.approx(expected_t20_mid_kalman, rel=1e-12, abs=1e-12)
    assert abs(t20_mid_val - last_valid_mid_before_t20) > 0.1
    assert t20_mid_override_val == pytest.approx(expected_t20_mid_kalman_override, rel=1e-12, abs=1e-12)
    assert abs(t20_mid_override_val - t20_mid_val) > 1.0
    assert pd.isna(prefix_results[20][_DEFAULT_BUCKET_KEY].loc[t20_ts, "long_close"])
    assert int(prefix_results[20]["missing_indicator_mask"].loc[t20_ts, "long_close"]) == 1
    assert float(prefix_results[20]["target_sample_weights"].loc[t20_ts, "long_close"]) == pytest.approx(0.0)

    # t=22 목표일 거래량 스파이크 손계산 일치 + t=22 short_close LOCF 인과 보간 확인
    t22_ts = base_df.index[trading_positions[21]]
    assert prefix_results[22][_DEFAULT_BUCKET_KEY].loc[t22_ts, "kis_kospi_daily_volume"] == pytest.approx(
        expected_t22_volume_upper
    )
    assert sliding_clean_results[22][_DEFAULT_BUCKET_KEY].loc[t22_ts, "kis_kospi_daily_volume"] == pytest.approx(
        expected_t22_volume_upper
    )
    expected_t22_short_locf = float(base_df.iloc[trading_positions[20]]["short_close"])
    assert sliding_clean_results[22][_DEFAULT_BUCKET_KEY].loc[t22_ts, "short_close"] == pytest.approx(
        expected_t22_short_locf
    )

    # t=23 목표일 가격 스파이크: 과거 20개 로그 수익률 독립 손계산 상한으로 클리핑되고 t=24 정상 복귀·중기 결측 전방 보간
    t23_ts = base_df.index[trading_positions[22]]
    t24_ts = base_df.index[trading_positions[23]]
    assert prefix_results[23][_DEFAULT_BUCKET_KEY].loc[t23_ts, "spiky_close"] == pytest.approx(
        expected_t23_spiky_clipped
    )
    assert prefix_results[24][_DEFAULT_BUCKET_KEY].loc[t24_ts, "spiky_close"] == pytest.approx(
        float(base_df.loc[t24_ts, "spiky_close"])
    )
    assert np.isfinite(float(sliding_clean_results[24][_DEFAULT_BUCKET_KEY].loc[t24_ts, "mid_close"]))


# ==============================================================================
# 흐름 3: 모듈 연동 · 런타임 오버라이드 흐름 — 멀티 전략 · 초단기 lookback · Cold Start · ExtensionDtype
# ==============================================================================
def test_runtime_overrides_short_lookback_cold_start_multi_strategy_and_extension_dtypes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 준비 (Arrange) — (a) 초단기 lookback=2, (b) 전 행 휴장일 Cold Start, (c) 멀티 전략 8종 + 말단 휴장일 + ExtensionDtype 5종
    # (a) 초단기 lookback_window_size=2 오버라이드 및 6행 스파이크 입력
    short_lb_cfg = load_config(
        env="dev",
        domains=["pipeline"],
        overrides={"pipeline.preprocessing.missing_value_diagnosis.lookback_window_size": 2},
    )
    assert short_lb_cfg.pipeline is not None
    short_lb_dates = pd.date_range("2026-02-02", periods=6, freq="B")
    short_lb_df = pd.DataFrame(
        {
            "metric_value": [10.0, 11.0, 12.0, 13.0, 14.0, 100.0],
            "price_close": [10.0, 10.1, 10.2, 10.3, 10.4, 100.0],
        },
        index=short_lb_dates,
    )

    # (b) 전 행 휴장일(5행 전부 NaN) 입력
    default_cfg = load_config(env="dev", domains=["pipeline"])
    assert default_cfg.pipeline is not None
    all_holiday_dates = pd.date_range("2026-02-16", periods=5, freq="B")
    all_holiday_df = pd.DataFrame(
        {
            "kospi_close": [np.nan] * 5,
            "kospi_volume": [np.nan] * 5,
        },
        index=all_holiday_dates,
    )

    # (c) 멀티 전략 2x2x2 오버라이드 + 말단 휴장일 + 5종 ExtensionDtype + columns.name 메타데이터 데이터
    multi_cfg = load_config(
        env="dev",
        domains=["pipeline"],
        overrides={
            "pipeline.preprocessing.missing_value_imputation.moving_average.enabled": True,
            "pipeline.preprocessing.outlier_diagnosis.zscore.enabled": True,
            "pipeline.preprocessing.outlier_refinement.masking.enabled": True,
        },
    )
    assert multi_cfg.pipeline is not None

    multi_dates = pd.date_range("2026-03-02", periods=21, freq="B")  # 20거래일 + 말단 1일 공통 휴장일
    multi_data: dict[str, Any] = {}
    for idx in range(13):
        vals = [100.0 + float(idx) + 0.5 * float(day % 4) for day in range(20)] + [np.nan]
        multi_data[f"aux_{idx:02d}_value"] = vals

    # 양방향 변동성을 가진 상승 추세 + 말단 직전 2일 단기 결측 -> LOCF(직전 고점) vs MA(평균 회귀) 차이 명확화
    short_gap_factors = [1.05, 0.975, 1.045, 0.978]
    short_gap_close: list[float] = [190.0]
    for step in range(17):
        short_gap_close.append(short_gap_close[-1] * short_gap_factors[step % len(short_gap_factors)])
    short_gap_close.extend([np.nan, np.nan, np.nan])  # 거래일 18·19 단기 결측 + 말단 휴장일 20
    multi_data["short_gap_close"] = short_gap_close

    spiky_volume = [1000.0 + 50.0 * float(day % 5) for day in range(19)] + [50_000.0, np.nan]
    multi_data["spiky_volume"] = spiky_volume

    multi_data["count_int"] = pd.Series(list(range(10, 30)) + [pd.NA], index=multi_dates, dtype="Int64")
    multi_data["score_float"] = pd.Series(
        [1.5 + 0.1 * float(day) for day in range(20)] + [pd.NA],
        index=multi_dates,
        dtype="Float64",
    )
    multi_data["is_active"] = pd.Series(
        [(day % 2 == 0) for day in range(20)] + [pd.NA],
        index=multi_dates,
        dtype="boolean",
    )
    multi_data["sector_cat"] = pd.Series(
        pd.Categorical(
            ["tech" if day % 2 == 0 else "finance" for day in range(20)] + [None],
            categories=["tech", "finance"],
        ),
        index=multi_dates,
    )
    # 선행 20거래일 전구간 미관측(pd.NA) + 말단 휴장일 원천 유효값 보유 (19/20 = 0.95 >= 0.95 -> 말단 휴장일 유지)
    multi_data["holiday_note_str"] = pd.Series(
        [pd.NA] * 20 + ["HOLIDAY_ONLY_EVENT"],
        index=multi_dates,
        dtype="string",
    )

    multi_df = pd.DataFrame(multi_data, index=multi_dates)
    multi_df.columns.name = "asset_feature"
    multi_snapshot = multi_df.copy(deep=True)
    expected_ext_dtypes = {
        "count_int": multi_df["count_int"].dtype,
        "score_float": multi_df["score_float"].dtype,
        "is_active": multi_df["is_active"].dtype,
        "sector_cat": multi_df["sector_cat"].dtype,
        "holiday_note_str": multi_df["holiday_note_str"].dtype,
    }
    expected_8_buckets = {
        f"bucket_impute_{imp}_detect_{det}_refine_{ref}"
        for imp in ("locf", "moving_average")
        for det in ("iqr", "zscore")
        for ref in ("clipping", "masking")
    }

    monkeypatch.setattr(LogManager.get_logger(), "propagate", True)

    # 실행 (Act) — FutureWarning/RuntimeWarning 차단 하에 (a), (b), (c) 전 시나리오 실배선 실행 및 요약 로깅
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", RuntimeWarning)

        short_lb_res = PreprocessorService(short_lb_cfg.pipeline.preprocessing).execute_preprocessing_job(
            short_lb_df
        )
        all_holiday_res = PreprocessorService(default_cfg.pipeline.preprocessing).execute_preprocessing_job(
            all_holiday_df
        )
        multi_svc = PreprocessorService(multi_cfg.pipeline.preprocessing)
        multi_res = multi_svc.execute_preprocessing_job(multi_df)

    with caplog.at_level(logging.INFO, logger="APP.PreprocessorService"):
        caplog.clear()
        multi_svc.log_preprocessing_summary()
        multi_summary_log = caplog.text

    # 검증 (Assert) — (a) 초단기 무연산 보존, (b) 전 행 휴장일 Cold Start 일관성, (c) 8종 버킷·ExtensionDtype·메타·요약 로그
    # (a) lookback_window_size=2 안전 무연산 검증
    short_lb_bucket = short_lb_res[_DEFAULT_BUCKET_KEY]
    assert short_lb_bucket.loc[short_lb_dates[-1], "metric_value"] == pytest.approx(100.0)
    assert short_lb_bucket.loc[short_lb_dates[-1], "price_close"] == pytest.approx(100.0)

    # (b) 전 행 휴장일(5행 전부 NaN) Cold Start 일관성 검증 (형상·인덱스 단언으로 진공 참 차단)
    cold_bucket = all_holiday_res[_DEFAULT_BUCKET_KEY]
    cold_mask = all_holiday_res["missing_indicator_mask"]
    cold_weights = all_holiday_res["target_sample_weights"]
    assert cold_bucket.shape == (1, 2)
    assert cold_bucket.index[0] == all_holiday_dates[-1]
    assert cold_mask.shape == (1, 2)
    assert cold_weights.shape == (1, 2)
    assert cold_bucket.isna().all().all()
    assert (cold_mask == 1).all().all()
    assert (cold_weights == 0.0).all().all()

    # (c) 멀티 전략 8종 버킷 · ExtensionDtype 5종 · columns.name · 선행 영업일 무관측 휴장일 원천 유효값 보존 검증
    pd.testing.assert_frame_equal(multi_df, multi_snapshot)
    actual_buckets = {key for key in multi_res if key.startswith("bucket_")}
    assert actual_buckets == expected_8_buckets

    trailing_holiday_ts = multi_dates[-1]
    for bucket_key in sorted(expected_8_buckets):
        bucket_df = multi_res[bucket_key]
        assert len(bucket_df) == 1 and bucket_df.index[0] == trailing_holiday_ts
        assert bucket_df.columns.name == "asset_feature"
        for col_name, expected_dtype in expected_ext_dtypes.items():
            assert bucket_df[col_name].dtype == expected_dtype
        assert bucket_df.loc[trailing_holiday_ts, "holiday_note_str"] == "HOLIDAY_ONLY_EVENT"
        assert int(bucket_df.loc[trailing_holiday_ts, "count_int"]) == 29
        assert float(bucket_df.loc[trailing_holiday_ts, "score_float"]) == pytest.approx(3.4)
        assert bool(bucket_df.loc[trailing_holiday_ts, "is_active"]) is False
        assert bucket_df.loc[trailing_holiday_ts, "sector_cat"] == "finance"
        assert float(bucket_df.loc[trailing_holiday_ts, "spiky_volume"]) < 50_000.0

    # 교차 전략 실제 분화 확인: locf vs moving_average 보간 차이 · clipping vs masking 정제 차이
    locf_iqr_clip = multi_res["bucket_impute_locf_detect_iqr_refine_clipping"]
    ma_iqr_clip = multi_res["bucket_impute_moving_average_detect_iqr_refine_clipping"]
    locf_iqr_mask = multi_res["bucket_impute_locf_detect_iqr_refine_masking"]
    assert float(ma_iqr_clip.loc[trailing_holiday_ts, "short_gap_close"]) < float(
        locf_iqr_clip.loc[trailing_holiday_ts, "short_gap_close"]
    )
    assert float(locf_iqr_clip.loc[trailing_holiday_ts, "spiky_volume"]) == pytest.approx(1300.0)
    assert float(locf_iqr_mask.loc[trailing_holiday_ts, "spiky_volume"]) == pytest.approx(1150.0)

    assert "시장 공통 휴장 / 시스템 다운 전체 암전 일수 : 1 일" in multi_summary_log
    assert "총 병렬 분기 사출 완료된 최종 전처리 실험 우주 버킷 본수 : 8 종" in multi_summary_log
    assert "정제 전략 [clipping] 사출 버킷 : 4 종" in multi_summary_log
    assert "정제 전략 [masking] 사출 버킷 : 4 종" in multi_summary_log


# ==============================================================================
# 흐름 4: 실패 · 경계 흐름 — 설정 스키마 오류 및 서비스 입력 계약 Fail-Fast
# ==============================================================================
def test_invalid_config_overrides_service_contract_fail_fast_and_snapshot_isolation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 준비 (Arrange) — 위반 런타임 오버라이드 2종, 유효 서비스 기준 프레임(2일 휴장 + 1종 단기 결측), 손상 진단 리포트 3종
    invalid_overrides = (
        {
            "pipeline.preprocessing.gap_thresholds.short_ratio": 0.30,
            "pipeline.preprocessing.gap_thresholds.medium_ratio": 0.25,
        },
        {
            "pipeline.preprocessing.missing_value_imputation.locf.enabled": False,
            "pipeline.preprocessing.missing_value_imputation.log_return.enabled": False,
            "pipeline.preprocessing.missing_value_imputation.moving_average.enabled": False,
        },
    )

    valid_cfg = load_config(env="dev", domains=["pipeline"])
    assert valid_cfg.pipeline is not None
    prep_cfg = valid_cfg.pipeline.preprocessing

    dates = pd.date_range("2026-04-01", periods=22, freq="B")
    valid_df = pd.DataFrame(
        {
            "kospi_close": [2500.0 + 10.0 * float(i) for i in range(22)],
            "short_close": [100.0 + float(i) for i in range(22)],
            "aux_value": [50.0 + 0.5 * float(i) for i in range(22)],
        },
        index=dates,
    )
    valid_df.iloc[5:7] = np.nan  # 2일 공통 휴장일
    valid_df.iloc[12, valid_df.columns.get_loc("short_close")] = np.nan  # 1일 단기 결측

    svc = PreprocessorService(prep_cfg)
    tasks = create_preprocessor_tasks(prep_cfg)
    corrupted_reports: tuple[dict[str, Any], ...] = (
        {"asset_max_run_length": {"kospi_close": 0}, "effective_window_size": -1},
        {"asset_max_run_length": {"kospi_close": 0}, "effective_window_size": True},
        {"is_cold_start": False, "effective_window_size": 20},
    )

    monkeypatch.setattr(LogManager.get_logger(), "propagate", True)

    # 실행 (Act) — 1) 스키마 위반 오버라이드 Fail-Fast  2) 유효 실행 후 빈/비-DF 예외 및 스냅샷 요약 확인  3) 손상 리포트 Fail-Fast
    config_errors: list[ConfigurationError] = []
    for bad_override in invalid_overrides:
        with pytest.raises(ConfigurationError) as exc_info:
            load_config(env="dev", domains=["pipeline"], overrides=bad_override)
        config_errors.append(exc_info.value)

    valid_result = svc.execute_preprocessing_job(valid_df)

    with pytest.raises(EmptyInputDataError) as exc_empty:
        svc.execute_preprocessing_job(pd.DataFrame())
    with pytest.raises(PreprocessorServiceError) as exc_non_df:
        svc.execute_preprocessing_job("not_a_dataframe")  # type: ignore[arg-type]

    with caplog.at_level(logging.INFO, logger="APP.PreprocessorService"):
        caplog.clear()
        svc.log_preprocessing_summary()
        preserved_summary_log = caplog.text

    imputation_errors: list[ImputationExecutionError] = []
    for bad_report in corrupted_reports:
        with pytest.raises(ImputationExecutionError) as exc_imp:
            tasks.missing_imputation.execute(valid_df, bad_report)
        imputation_errors.append(exc_imp.value)

    # 검증 (Assert) — 커스텀 예외 계약·원인 체이닝·직전 유효 메트릭 스냅샷 무오염·손상 리포트 Fail-Fast 확인
    for err in config_errors:
        assert isinstance(err, AriaError)
        assert err.error_code == ConfigErrorCode.SCHEMA_VALIDATION
        assert err.should_retry is False
        assert isinstance(err.__cause__, ValidationError)
    assert "short_ratio" in str(config_errors[0].__cause__)
    assert "missing_value_imputation" in str(config_errors[1].__cause__)

    assert len(valid_result[_DEFAULT_BUCKET_KEY]) == 1
    assert isinstance(exc_empty.value, AriaError)
    assert isinstance(exc_non_df.value, AriaError)

    assert "[Preprocessor 종합 요약 리포트]" in preserved_summary_log
    assert "존재하지 않습니다" not in preserved_summary_log
    assert "시장 공통 휴장 / 시스템 다운 전체 암전 일수 : 2 일" in preserved_summary_log
    assert "단기 결측 처리 자산 수 (LOCF/LogReturn/MA 병렬 분기)  : 1 종" in preserved_summary_log
    assert "정제 전략 [clipping] 사출 버킷 : 1 종" in preserved_summary_log

    assert len(imputation_errors) == 3
    assert all(err.should_retry is False for err in imputation_errors)
    assert "effective_window_size" in str(imputation_errors[0])
    assert "effective_window_size" in str(imputation_errors[1])
    assert "진단 리포트" in str(imputation_errors[2])
