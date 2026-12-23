"""src.builder.data_mart_builder(정적 스키마 · 선행 편향 0건 · TODAY/RANGE 동치 · 마스크 진단) 단위 테스트."""

from __future__ import annotations

import datetime
import json
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.builder import (
    DATA_MART_MASK_COLS,
    DATA_MART_PK_COLS,
    DATA_MART_TABLE_FEATURES,
    DATA_MART_TABLE_MASKS,
    DATA_MART_TABLE_TARGETS,
    FEATURE_STORE_TABLE_CROSS_DOMAIN,
    StaticMartSchema,
    build_data_mart_tables,
    resolve_static_mart_schema,
)
from src.config.schemas import PreprocessingConfig
from src.config.schemas.pipeline.data_mart import BoundedLevelAllowlistConfig
from src.config.schemas.pipeline.indicators import DomainIndicatorConfig
from src.exceptions import BuilderError, RequiredColumnNotFoundError
from src.feature.mart import BENCHMARK_RELATIVE_METRICS
from src.feature.store import (
    INVESTOR_FLOW_CUM_SPECS,
    MACRO_DAILY_ONLY_COLS,
    MACRO_NON_DAILY_ONLY_COLS,
    OHLCV_DISPLAY_LEVEL_COLS,
)
from src.preprocessor.preprocessor_service import PreprocessorService


# ==============================================================================
# Deterministic Toy Data & Config Helpers
# ==============================================================================
def _make_preprocessing_config(
    *,
    lookback: int = 6,
    short_ratio: float = 0.17,
    medium_ratio: float = 0.34,
    multiplier: float = 1.5,
) -> PreprocessingConfig:
    """단위 테스트용 표준 단일 전처리 정책(locf + iqr + clipping) 설정을 생성한다."""
    return PreprocessingConfig.model_validate(
        {
            "gap_thresholds": {"short_ratio": short_ratio, "medium_ratio": medium_ratio},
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
                "iqr": {"enabled": True, "multiplier": multiplier},
                "zscore": {"enabled": False, "threshold": 3.0},
                "isolation_forest": {"enabled": False, "contamination": 0.05, "random_state": 42},
            },
            "outlier_refinement": {
                "clipping": {"enabled": True, "multiplier": multiplier},
                "masking": {"enabled": False},
            },
        }
    )


def _make_catalog_entry(
    *,
    job_id: str,
    domain: str,
    source_id: str = "kis",
    canonical_key: str | None = None,
    tier: str = "core",
    frequency: str = "D",
    units: str = "",
    instrument_type: str = "",
    is_active: bool = True,
) -> dict[str, Any]:
    """정적 메타 카탈로그 엔트리 딕셔너리를 생성한다."""
    return {
        "job_id": job_id,
        "domain": domain,
        "source_id": source_id,
        "canonical_key": canonical_key or job_id,
        "tier": tier,
        "frequency": frequency,
        "units": units,
        "instrument_type": instrument_type,
        "is_active": is_active,
    }


def _make_ohlcv_fs_frame(
    job_id: str,
    dates: pd.DatetimeIndex,
    closes: np.ndarray,
    *,
    available_at: Sequence[Any] | pd.DatetimeIndex | None = None,
    log_return_5d: np.ndarray | None = None,
    log_return_20d: np.ndarray | None = None,
    log_return_60d: np.ndarray | None = None,
    volatility_20d: np.ndarray | None = None,
    ma_disparity_5d_20d: np.ndarray | None = None,
    extra_cols: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """결정론적 Gold Feature Store OHLCV 패널 Toy DataFrame을 생성한다."""
    n = len(dates)
    idx = np.arange(n, dtype=np.float64)
    data: dict[str, Any] = {
        "trade_date": dates,
        "job_id": [job_id] * n,
        "canonical_key": [job_id] * n,
        "close": np.asarray(closes, dtype=np.float64),
        "log_return_1d": 0.002 + 0.0005 * np.sin(idx),
        "log_return_5d": (
            np.asarray(log_return_5d, dtype=np.float64)
            if log_return_5d is not None
            else 0.01 + 0.002 * np.cos(idx)
        ),
        "log_return_20d": (
            np.asarray(log_return_20d, dtype=np.float64)
            if log_return_20d is not None
            else 0.03 + 0.003 * np.sin(idx)
        ),
        "log_return_60d": (
            np.asarray(log_return_60d, dtype=np.float64)
            if log_return_60d is not None
            else 0.05 + 0.004 * np.cos(idx)
        ),
        "volatility_20d": (
            np.asarray(volatility_20d, dtype=np.float64)
            if volatility_20d is not None
            else np.full(n, 0.02, dtype=np.float64)
        ),
        "ma_disparity_5d_20d": (
            np.asarray(ma_disparity_5d_20d, dtype=np.float64)
            if ma_disparity_5d_20d is not None
            else 0.01 + 0.001 * np.sin(idx)
        ),
        "rsi_14d": 50.0 + 3.0 * np.cos(idx),
    }
    if available_at is not None:
        data["available_at"] = list(available_at)
    if extra_cols:
        data.update(extra_cols)
    return pd.DataFrame(data)


def _make_macro_fs_frame(
    job_id: str,
    dates: pd.DatetimeIndex,
    values: np.ndarray,
    *,
    available_at: Sequence[Any] | pd.DatetimeIndex | None = None,
    extra_cols: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """결정론적 Gold Feature Store Macro 패널 Toy DataFrame을 생성한다."""
    n = len(dates)
    vals = np.asarray(values, dtype=np.float64)
    diffs = np.concatenate([[0.0], np.diff(vals)])
    data: dict[str, Any] = {
        "trade_date": dates,
        "job_id": [job_id] * n,
        "canonical_key": [job_id] * n,
        "value": vals,
        "value_change_1d": diffs,
        "value_change_5d": diffs * 2.0,
        "value_change_20d": diffs * 3.0,
        "value_change_60d": diffs * 4.0,
        "value_zscore_60d": np.linspace(-0.5, 0.5, n),
        "value_pct_change_1p": np.full(n, 0.01, dtype=np.float64),
        "value_yoy_change": np.full(n, 0.5, dtype=np.float64),
        "value_yoy_pct": np.full(n, 0.02, dtype=np.float64),
    }
    if available_at is not None:
        data["available_at"] = list(available_at)
    if extra_cols:
        data.update(extra_cols)
    return pd.DataFrame(data)


def _make_cross_domain_fs_frame(
    rows: Sequence[tuple[pd.Timestamp, str, Any, pd.Timestamp | None]],
) -> pd.DataFrame:
    """결정론적 Gold Feature Store cross_domain Long Toy DataFrame을 생성한다."""
    has_avail = any(r[3] is not None for r in rows)
    data: dict[str, Any] = {
        "trade_date": [r[0] for r in rows],
        "feature_id": [r[1] for r in rows],
        "category": ["synthetic"] * len(rows),
        "value": [r[2] for r in rows],
    }
    if has_avail:
        data["available_at"] = [r[3] for r in rows]
    return pd.DataFrame(data)


# ==============================================================================
# 1. resolve_static_mart_schema: 정제된 B안 규칙 · 결정론성 · 예외 Fail-Fast
# ==============================================================================
def test_resolve_static_mart_schema_enforces_option_b_filtering_allowlist_and_determinism() -> None:
    # 준비 (Arrange) — 5대 도메인·비활성·중복·FX·원천 컬럼 부분 제공·일간/비일간 거시·화이트리스트 카탈로그
    catalog = [
        _make_catalog_entry(
            job_id="kis_kospi_daily",
            domain="market",
            source_id="src_full",
            canonical_key="KOSPI",
            tier="core",
        ),
        _make_catalog_entry(
            job_id="kis_vix_daily",
            domain="market",
            source_id="src_close_only",
            canonical_key="VIX",
            tier="core",
        ),
        _make_catalog_entry(
            job_id="kis_vkospi_daily",
            domain="market",
            source_id="src_no_val",
            canonical_key="VKOSPI",
            tier="auxiliary",
        ),
        _make_catalog_entry(
            job_id="kis_usdkrw_daily",
            domain="market",
            source_id="src_full",
            canonical_key="USDKRW",
            tier="core",
            instrument_type="fx",
        ),
        _make_catalog_entry(
            job_id="kis_wti_daily",
            domain="commodity",
            source_id="src_no_open",
            canonical_key="VIX",  # commodity 도메인에서는 canonical_key 일치해도 close 미허용
            tier="core",
        ),
        _make_catalog_entry(
            job_id="upbit_krw_btc_daily",
            domain="crypto",
            source_id="src_full",
            canonical_key="BTC",
            tier="core",
        ),
        _make_catalog_entry(
            job_id="kis_005930_daily",
            domain="equity",
            source_id="src_full",
            canonical_key="005930",
            tier="core",
        ),
        _make_catalog_entry(
            job_id="fred_us10y_daily",
            domain="macro",
            source_id="src_macro",
            frequency="D",
            units="%",
        ),
        _make_catalog_entry(
            job_id="kis_flow_kospi_foreign_daily",
            domain="macro",
            source_id="src_macro",
            frequency="D",
            units="krw_billion",
        ),
        _make_catalog_entry(
            job_id="fred_cpi_monthly",
            domain="macro",
            source_id="src_macro",
            frequency="M",
            units="index",
        ),
        _make_catalog_entry(
            job_id="ecos_rate_weekly",
            domain="macro",
            source_id="src_macro",
            frequency="W",
            units="%",
        ),
        _make_catalog_entry(
            job_id="inactive_job",
            domain="market",
            source_id="src_full",
            is_active=False,
        ),
        # 동일 job_id 중복 엔트리(후행 엔트리 무시 검증)
        _make_catalog_entry(
            job_id="kis_kospi_daily",
            domain="market",
            source_id="src_close_only",
            canonical_key="VIX",
            tier="auxiliary",
        ),
    ]
    source_raw_cols = {
        "src_full": ("open", "high", "low", "close", "volume", "trading_value"),
        "src_no_open": ("high", "low", "close", "volume", "trading_value"),
        "src_no_val": ("open", "high", "low", "close", "volume"),
        "src_close_only": ("close",),
        "src_macro": ("value",),
    }
    allowlist_dict = {
        "market": {"canonical_keys": ["VIX", "VKOSPI"]},
        "macro": {"allowed_units": ["%"], "allowed_job_prefixes": ["kis_flow_"]},
    }
    allowlist_cfg = BoundedLevelAllowlistConfig.model_validate(allowlist_dict)
    indicators: dict[str, Any] = {
        "daily_spread": DomainIndicatorConfig(
            description="일간 스프레드",
            category="yield_spread",
            operation="spread",
            left_job="fred_us10y_daily",
            left_col="value",
            right_job="kis_flow_kospi_foreign_daily",
            right_col="value",
        ),
        "monthly_cpi_vs_daily": {
            "left_job": "fred_cpi_monthly",
            "right_job": "fred_us10y_daily",
        },
        "daily_vs_weekly_rate": {
            "left_job": "fred_us10y_daily",
            "right_job": "ecos_rate_weekly",
        },
    }

    # 실행 (Act) — 정순 + Config 모델 vs 역순 + dict 매핑 + 중복/공백 도메인 입력 비교
    schema_forward = resolve_static_mart_schema(
        catalog,
        source_raw_cols,
        indicators=indicators,
        domains=("macro", "market", "commodity", "crypto", "equity"),
        bounded_level_allowlist=allowlist_cfg,
    )
    schema_reversed = resolve_static_mart_schema(
        list(reversed(catalog[:-1])) + [catalog[-1]],
        source_raw_cols,
        indicators=indicators,
        domains=(" Macro ", "MARKET", "commodity", "crypto", "equity", "market"),
        bounded_level_allowlist=allowlist_dict,
    )

    # 검증 (Assert) — 1) 입력 순서·화이트리스트 표현·도메인 대소문자/중복과 무관한 100% 결정론성
    assert isinstance(schema_forward, StaticMartSchema)
    assert schema_forward == schema_reversed
    assert "inactive_job" not in schema_forward.domain_columns["market"]

    # 2) display_level 전면 제외 + market 유계 화이트리스트(VIX/VKOSPI만 close 허용, commodity/일반 자산 미허용)
    display_without_close = set(OHLCV_DISPLAY_LEVEL_COLS) - {"close"}
    for domain in ("market", "commodity", "crypto", "equity"):
        for job_id, cols in schema_forward.domain_columns[domain].items():
            col_set = set(cols)
            assert col_set.isdisjoint(display_without_close)
            assert "futures_basis_ratio" not in col_set
            assert "futures_intraday_range_ratio" not in col_set
            if domain == "market" and job_id in {"kis_vix_daily", "kis_vkospi_daily"}:
                assert "close" in col_set
            else:
                assert "close" not in col_set

    # 3) 원천 미제공 컬럼 및 FX 상품 유형 조건부 배제
    kospi_cols = set(schema_forward.domain_columns["market"]["kis_kospi_daily"])
    assert {"overnight_gap_return", "adx_14d", "volume_ratio_5d", "trading_value_ratio_5d", "mfi_14d"} <= kospi_cols

    fx_cols = set(schema_forward.domain_columns["market"]["kis_usdkrw_daily"])
    assert fx_cols.isdisjoint(
        {
            "volume_ratio_5d",
            "volume_ratio_20d",
            "volume_ratio_60d",
            "trading_value_ratio_5d",
            "trading_value_ratio_20d",
            "trading_value_ratio_60d",
            "mfi_14d",
        }
    )
    assert "overnight_gap_return" in fx_cols and "adx_14d" in fx_cols

    wti_cols = set(schema_forward.domain_columns["commodity"]["kis_wti_daily"])
    assert wti_cols.isdisjoint({"overnight_gap_return", "intraday_return", "intraday_range_ratio"})
    assert {"adx_14d", "volume_ratio_5d", "trading_value_ratio_5d"} <= wti_cols

    vix_cols = set(schema_forward.domain_columns["market"]["kis_vix_daily"])
    assert vix_cols.isdisjoint(
        {
            "overnight_gap_return",
            "intraday_return",
            "intraday_range_ratio",
            "stoch_k_14d",
            "stoch_d_14d",
            "atr_ratio_14d",
            "adx_14d",
            "volume_ratio_5d",
            "trading_value_ratio_5d",
            "mfi_14d",
        }
    )
    assert {"log_return_1d", "rsi_14d", "close"} <= vix_cols

    vkospi_cols = set(schema_forward.domain_columns["market"]["kis_vkospi_daily"])
    assert "volume_ratio_5d" in vkospi_cols
    assert vkospi_cols.isdisjoint(
        {"trading_value_ratio_5d", "trading_value_ratio_20d", "trading_value_ratio_60d"}
    )

    # 4) Macro 일간 vs 비일간 주기 분리 및 유계 value 허용 · skip_outlier_cols 자동 등록
    us10y_cols = schema_forward.domain_columns["macro"]["fred_us10y_daily"]
    assert set(MACRO_DAILY_ONLY_COLS) <= set(us10y_cols)
    assert set(MACRO_NON_DAILY_ONLY_COLS).isdisjoint(us10y_cols)
    assert "value" in us10y_cols  # allowed_units="%"

    flow_cols = schema_forward.domain_columns["macro"]["kis_flow_kospi_foreign_daily"]
    assert "value" in flow_cols  # allowed_job_prefixes="kis_flow_"
    assert "kis_flow_kospi_foreign_daily__value" not in schema_forward.skip_outlier_cols

    cpi_cols = schema_forward.domain_columns["macro"]["fred_cpi_monthly"]
    assert set(MACRO_NON_DAILY_ONLY_COLS) <= set(cpi_cols)
    assert set(MACRO_DAILY_ONLY_COLS).isdisjoint(cpi_cols)
    assert "value" not in cpi_cols  # units="index" 미허용

    weekly_cols = schema_forward.domain_columns["macro"]["ecos_rate_weekly"]
    assert "value" in weekly_cols
    for col in cpi_cols:
        assert f"fred_cpi_monthly__{col}" in schema_forward.skip_outlier_cols
    for col in weekly_cols:
        assert f"ecos_rate_weekly__{col}" in schema_forward.skip_outlier_cols
    assert "fred_us10y_daily__value" not in schema_forward.skip_outlier_cols

    # 5) 교차 도메인 피처 순서 및 달력·비일간 교차지표 skip_outlier_cols
    assert schema_forward.cross_domain_ids[:3] == (
        "daily_spread",
        "daily_vs_weekly_rate",
        "monthly_cpi_vs_daily",
    )
    assert set(spec[0] for spec in INVESTOR_FLOW_CUM_SPECS) <= set(schema_forward.cross_domain_ids)
    expected_cross_skips = {
        "cross__month_sin",
        "cross__month_cos",
        "cross__is_month_end",
        "cross__is_quarter_end",
        "cross__monthly_cpi_vs_daily",
        "cross__daily_vs_weekly_rate",
    }
    assert expected_cross_skips <= schema_forward.skip_outlier_cols
    assert "cross__daily_spread" not in schema_forward.skip_outlier_cols

    # 6) 벤치마크 상대 강도 대상(market/commodity/crypto core만 포함, 앵커·auxiliary·equity 제외)
    assert schema_forward.benchmark_relative_jobs == (
        "kis_usdkrw_daily",
        "kis_vix_daily",
        "kis_wti_daily",
        "upbit_krw_btc_daily",
    )
    rel_cols = [c for c in schema_forward.feature_columns if c.startswith("rel_kospi__")]
    assert len(rel_cols) == len(schema_forward.benchmark_relative_jobs) * len(
        BENCHMARK_RELATIVE_METRICS
    )
    assert len(schema_forward.feature_columns) == len(set(schema_forward.feature_columns))


def test_resolve_static_mart_schema_fail_fast_on_invalid_inputs_and_duplicate_columns() -> None:
    # 준비 (Arrange) — 유효 최소 카탈로그 및 위반 케이스
    valid_catalog = [
        _make_catalog_entry(job_id="kis_kospi_daily", domain="market", source_id="s1")
    ]
    valid_raw_cols = {"s1": ("close",)}

    # 실행 (Act) & 검증 (Assert) — 1) domains 위반(단일 str / 빈 시퀀스 / 미지원 도메인)
    for bad_domains in ("market", (), ("unknown_domain",)):
        with pytest.raises(BuilderError) as exc_info:
            resolve_static_mart_schema(valid_catalog, valid_raw_cols, domains=bad_domains)  # type: ignore[arg-type]
        assert exc_info.value.should_retry is False

    # 2) entity_id / anchor_job_id / benchmark_relative_tier 공백 차단
    with pytest.raises(BuilderError) as entity_exc:
        resolve_static_mart_schema(valid_catalog, valid_raw_cols, entity_id="   ")
    assert entity_exc.value.should_retry is False
    with pytest.raises(BuilderError):
        resolve_static_mart_schema(valid_catalog, valid_raw_cols, anchor_job_id="")
    with pytest.raises(BuilderError):
        resolve_static_mart_schema(valid_catalog, valid_raw_cols, benchmark_relative_tier=" ")

    # 3) bounded_level_allowlist 비정상 타입 및 Pydantic 검증 실패 래핑
    with pytest.raises(BuilderError) as bad_type_exc:
        resolve_static_mart_schema(
            valid_catalog, valid_raw_cols, bounded_level_allowlist=["VIX"]  # type: ignore[arg-type]
        )
    assert bad_type_exc.value.should_retry is False
    with pytest.raises(BuilderError) as bad_val_exc:
        resolve_static_mart_schema(
            valid_catalog,
            valid_raw_cols,
            bounded_level_allowlist={"market": {"canonical_keys": ["", "VIX"]}},
        )
    assert isinstance(bad_val_exc.value.__cause__, ValidationError)
    assert bad_val_exc.value.should_retry is False

    # 4) 활성 엔트리 job_id 누락 차단
    with pytest.raises(BuilderError) as missing_job_exc:
        resolve_static_mart_schema(
            [{"job_id": "  ", "domain": "market", "is_active": True}],
            valid_raw_cols,
        )
    assert missing_job_exc.value.should_retry is False

    # 5) source_raw_cols 단일 str / bytes / 비컬렉션 차단
    for bad_raw_spec in ("close", b"close", 123):
        with pytest.raises(BuilderError) as raw_spec_exc:
            resolve_static_mart_schema(valid_catalog, {"s1": bad_raw_spec})  # type: ignore[dict-item]
        assert raw_spec_exc.value.should_retry is False

    # 6) 최종 피처 컬럼 중복 감지(macro job_id="cross" + indicators={"value": ...} -> cross__value 충돌)
    dup_catalog = [
        _make_catalog_entry(
            job_id="cross", domain="macro", source_id="m", frequency="D", units="%"
        )
    ]
    with pytest.raises(BuilderError) as dup_exc:
        resolve_static_mart_schema(
            dup_catalog,
            {"m": ("value",)},
            indicators={"value": {"left_job": "a", "right_job": "b"}},
            domains=("macro",),
            bounded_level_allowlist={"macro": {"allowed_units": ["%"]}},
        )
    assert dup_exc.value.should_retry is False
    assert "cross__value" in str(dup_exc.value)


# ==============================================================================
# 2. build_data_mart_tables: 선행 편향 0건 반사실 · 조기 공시 하한 클램프
# ==============================================================================
def test_build_data_mart_tables_counterfactual_zero_lookahead_and_early_disclosure_clamp() -> None:
    # 준비 (Arrange) — 5대 도메인(macro, market, commodity, crypto, cross_domain) 8거래일 합성 패널
    dates = pd.bdate_range("2026-06-01", periods=8)
    asia_avail = dates + pd.Timedelta(hours=16)  # T 16:00 KST
    global_avail = dates + pd.Timedelta(days=1, hours=6)  # T+1 06:00 KST
    crypto_avail = dates + pd.Timedelta(days=1, hours=9)  # T+1 09:00 KST

    catalog = [
        _make_catalog_entry(
            job_id="kis_kospi_daily", domain="market", source_id="s_close", canonical_key="KOSPI"
        ),
        _make_catalog_entry(
            job_id="kis_nasdaq_daily", domain="market", source_id="s_close", canonical_key="NDX"
        ),
        _make_catalog_entry(
            job_id="kis_after_close_daily",
            domain="market",
            source_id="s_close",
            canonical_key="AFTER_CLOSE",
            tier="auxiliary",
        ),
        _make_catalog_entry(
            job_id="kis_wti_daily", domain="commodity", source_id="s_close", canonical_key="WTI"
        ),
        _make_catalog_entry(
            job_id="upbit_krw_btc_daily", domain="crypto", source_id="s_close", canonical_key="BTC"
        ),
        _make_catalog_entry(
            job_id="fred_us10y_daily", domain="macro", source_id="s_macro", frequency="D", units="%"
        ),
    ]
    source_raw_cols = {"s_close": ("close",), "s_macro": ("value",)}
    allowlist = {"macro": {"allowed_units": ["%"]}}
    indicators = {
        "us_spread": {"left_job": "fred_us10y_daily", "right_job": "kis_nasdaq_daily"},
        "same_avail_tie": {"left_job": "fred_us10y_daily", "right_job": "kis_kospi_daily"},
    }

    kospi_closes = np.linspace(2500.0, 2570.0, 8)
    ndx_closes = np.linspace(16000.0, 16070.0, 8)
    wti_closes = np.linspace(70.0, 77.0, 8)
    btc_closes = np.linspace(90000.0, 90700.0, 8)
    us10y_vals = np.linspace(4.0, 4.7, 8)

    # 당일 T = dates[3](2026-06-04 목), 익일 T+1 = dates[4](2026-06-05 금, 연속 평일), 미래 = dates[5..7]
    # 1) 비정상 조기 공시: macro의 T+1 행이 available_at = T 09:00 KST (< trade_date=T+1) 로 기록됨
    macro_avail = list(asia_avail)
    macro_avail[4] = dates[3] + pd.Timedelta(hours=9)
    # 2) 장 마감 1초 후 공시 경계: T일 행이 available_at = T 16:00:01 KST (당일 16:00:00 차단, 익일 T+1 반영)
    after_close_avail = list(asia_avail[:4])
    after_close_avail[3] = dates[3] + pd.Timedelta(hours=16, seconds=1)

    base_frames: dict[str, pd.DataFrame] = {
        "market": pd.concat(
            [
                _make_ohlcv_fs_frame("kis_kospi_daily", dates, kospi_closes, available_at=asia_avail),
                _make_ohlcv_fs_frame("kis_nasdaq_daily", dates, ndx_closes, available_at=global_avail),
                _make_ohlcv_fs_frame(
                    "kis_after_close_daily",
                    dates[:4],
                    np.linspace(100.0, 103.0, 4),
                    available_at=after_close_avail,
                ),
            ],
            ignore_index=True,
        ),
        "commodity": _make_ohlcv_fs_frame(
            "kis_wti_daily", dates, wti_closes, available_at=None  # available_at 미제공 안전 경로
        ),
        "crypto": _make_ohlcv_fs_frame(
            "upbit_krw_btc_daily", dates, btc_closes, available_at=crypto_avail
        ),
        "macro": _make_macro_fs_frame(
            "fred_us10y_daily", dates, us10y_vals, available_at=macro_avail
        ),
        "cross_domain": _make_cross_domain_fs_frame(
            [
                # 문자열 숫자 object dtype + 조기 공시(연속 평일 T+1 행에 T 09:00)
                (dates[2], "us_spread", "1.10", dates[2] + pd.Timedelta(hours=16)),
                (dates[3], "us_spread", "1.20", dates[4] + pd.Timedelta(hours=6)),  # 글로벌 시차: T+1 06:00
                (dates[4], "us_spread", "1.30", dates[3] + pd.Timedelta(hours=9)),  # 조기 공시: 하한 클램프 T+1 00:00
                (dates[5], "us_spread", "1.40", dates[5] + pd.Timedelta(hours=16)),
                # 동일 available_at(dates[3] 15:00)에 서로 다른 trade_date 역순 입력 -> 최신 trade_date(222.5) 우선
                (dates[3], "same_avail_tie", "222.5", dates[3] + pd.Timedelta(hours=15)),
                (dates[2], "same_avail_tie", "111.5", dates[3] + pd.Timedelta(hours=15)),
            ]
        ),
    }

    # 반사실 충격 프레임:
    # (a) T일 글로벌/크립토/교차 행(available_at = T+1 06:00 / 09:00)에 극단 충격 주입
    # (b) T일 장 마감 1초 후 공시 행(available_at = T 16:00:01)에 극단 충격 주입
    # (c) T+1일 조기 공시 macro/cross_domain 행(available_at = T 09:00 < trade_date=T+1)에 극단 충격 주입
    # (d) 미래 거래일(dates[5:]) 행에 극단 충격 주입
    shocked_frames = {k: df.copy(deep=True) for k, df in base_frames.items()}
    ndx_mask = shocked_frames["market"]["job_id"] == "kis_nasdaq_daily"
    shocked_frames["market"].loc[
        ndx_mask & (shocked_frames["market"]["trade_date"] == dates[3]), "log_return_1d"
    ] = 9999.0
    after_close_mask = shocked_frames["market"]["job_id"] == "kis_after_close_daily"
    shocked_frames["market"].loc[
        after_close_mask & (shocked_frames["market"]["trade_date"] == dates[3]), "log_return_1d"
    ] = 3333.0
    shocked_frames["crypto"].loc[
        shocked_frames["crypto"]["trade_date"] == dates[3], "log_return_1d"
    ] = 8888.0
    shocked_frames["macro"].loc[
        shocked_frames["macro"]["trade_date"] == dates[4], "value"
    ] = 7777.0
    us_spread_mask = shocked_frames["cross_domain"]["feature_id"] == "us_spread"
    shocked_frames["cross_domain"].loc[
        us_spread_mask & (shocked_frames["cross_domain"]["trade_date"] == dates[3]), "value"
    ] = "6666.0"
    shocked_frames["cross_domain"].loc[
        us_spread_mask & (shocked_frames["cross_domain"]["trade_date"] == dates[4]), "value"
    ] = "5555.0"
    shocked_frames["commodity"].loc[
        shocked_frames["commodity"]["trade_date"] >= dates[5], "log_return_1d"
    ] = 4444.0

    backups = {k: df.copy(deep=True) for k, df in base_frames.items()}
    common_kwargs: dict[str, Any] = {
        "catalog_entries": catalog,
        "source_raw_cols": source_raw_cols,
        "indicators": indicators,
        "bounded_level_allowlist": allowlist,
        "forecast_horizon_days": 2,
        "regime_window_days": 3,
        "preprocess_enabled": False,
    }

    # 실행 (Act) — RuntimeWarning 0건 하에서 당일 T(목), 익일 T+1(금), 그리고 다중일 RANGE([T, T+1]) 평가
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        base_day_t = build_data_mart_tables(
            base_frames, eval_start=dates[3].date(), eval_end=dates[3].date(), **common_kwargs
        )
        shocked_day_t = build_data_mart_tables(
            shocked_frames, eval_start=dates[3].date(), eval_end=dates[3].date(), **common_kwargs
        )
        shocked_day_t1 = build_data_mart_tables(
            shocked_frames, eval_start=dates[4].date(), eval_end=dates[4].date(), **common_kwargs
        )
        shocked_range = build_data_mart_tables(
            shocked_frames, eval_start=dates[3].date(), eval_end=dates[4].date(), **common_kwargs
        )

    # 검증 (Assert) — 1) 당일 T(16:00 KST)에는 글로벌 T+1 06:00, 장 마감 1초 후(16:00:01), 조기 공시(max clamp), 미래행 충격 전부 0건 누출
    for tbl_name, base_df in base_day_t.items():
        pd.testing.assert_frame_equal(base_df, shocked_day_t[tbl_name], check_exact=True)
    # 역순 입력된 동일 available_at(dates[3] 15:00) 행 중 최신 trade_date(dates[3], 222.5) 우선 선택
    assert base_day_t[DATA_MART_TABLE_FEATURES].loc[0, "cross__same_avail_tie"] == pytest.approx(222.5)

    # 2) 다중일 RANGE([T, T+1]): T+1 조기 공시 행(7777.0/"5555.0", available_at=T 09:00)이 1차 필터 통과 후에도
    #    max(available_at, trade_date) 하한 클램프로 T 행에 역누출 0건(base_day_t와 비트 일치), T+1 행은 shocked_day_t1과 일치
    range_feat = shocked_range[DATA_MART_TABLE_FEATURES]
    assert len(range_feat) == 2
    pd.testing.assert_frame_equal(
        range_feat.iloc[[0]].reset_index(drop=True),
        base_day_t[DATA_MART_TABLE_FEATURES],
        check_exact=True,
    )
    assert float(range_feat.loc[0, "cross__us_spread"]) == pytest.approx(1.10)
    assert float(range_feat.loc[0, "fred_us10y_daily__value"]) == pytest.approx(us10y_vals[3])
    pd.testing.assert_frame_equal(
        range_feat.iloc[[1]].reset_index(drop=True),
        shocked_day_t1[DATA_MART_TABLE_FEATURES],
        check_exact=True,
    )

    # 3) 익일 T+1(16:00 KST)에는 T일 글로벌/크립토·장 마감 1초 후 공시 충격 및 T+1일 하한 클램프(T+1 00:00) 행이 비로소 반영
    f_t1 = shocked_day_t1[DATA_MART_TABLE_FEATURES]
    assert f_t1.loc[0, "kis_nasdaq_daily__log_return_1d"] == pytest.approx(9999.0)
    assert f_t1.loc[0, "kis_after_close_daily__log_return_1d"] == pytest.approx(3333.0)
    assert f_t1.loc[0, "upbit_krw_btc_daily__log_return_1d"] == pytest.approx(8888.0)
    assert f_t1.loc[0, "fred_us10y_daily__value"] == pytest.approx(7777.0)
    # cross_domain us_spread: T+1 06:00(6666.0) > T+1 00:00(5555.0)이므로 최신 available_at인 6666.0 선택
    assert f_t1.loc[0, "cross__us_spread"] == pytest.approx(6666.0)

    # 3) 입력 원본 비변경 및 features 테이블 내 타겟 컬럼 0건 불변식
    for key, orig_df in backups.items():
        pd.testing.assert_frame_equal(base_frames[key], orig_df)
    assert not any(
        col.startswith(("raw_return_", "target_return_"))
        for col in base_day_t[DATA_MART_TABLE_FEATURES].columns
    )


# ==============================================================================
# 3. TODAY 일별 누적 vs RANGE 일괄 동치성 · 소급 확정 타겟
# ==============================================================================
def test_build_data_mart_tables_today_incremental_equals_range_batch_and_retroactive_targets() -> None:
    # 준비 (Arrange) — 16거래일 5대 도메인 + 일간/월간 거시 + PreprocessorService 활성
    dates = pd.bdate_range("2026-07-01", periods=16)
    asia_avail = dates + pd.Timedelta(hours=16)
    global_avail = dates + pd.Timedelta(days=1, hours=6)

    osc = np.array([1.0, 1.012, 0.994, 1.018, 0.996, 1.008, 1.015, 0.992] * 2, dtype=np.float64)
    kospi_closes = 2500.0 * np.cumprod(osc)
    vix_closes = 18.0 + np.sin(np.arange(16, dtype=np.float64)) * 2.0
    vix_closes[11] = 85.0  # 평가 구간 내 스파이크(전처리 클리핑 대상)
    wti_closes = 70.0 + np.linspace(0.0, 7.5, 16)
    btc_closes = 90000.0 + np.linspace(0.0, 4500.0, 16)
    us10y_vals = 4.0 + np.linspace(0.0, 0.45, 16)
    # 과거 윈도우 IQR > 0(300..303) 대비 초과 스텝 점프(360.0) -> skip_outlier_cols 미전파 시 즉시 클리핑 실패
    cpi_vals = np.array(
        [300.0, 301.0, 302.0, 303.0, 300.0, 301.0, 302.0, 303.0, 300.0, 301.0] + [360.0] * 6,
        dtype=np.float64,
    )

    catalog = [
        _make_catalog_entry(
            job_id="kis_kospi_daily", domain="market", source_id="s_close", canonical_key="KOSPI"
        ),
        _make_catalog_entry(
            job_id="kis_vix_daily", domain="market", source_id="s_close", canonical_key="VIX"
        ),
        _make_catalog_entry(
            job_id="kis_wti_daily", domain="commodity", source_id="s_close", canonical_key="WTI"
        ),
        _make_catalog_entry(
            job_id="upbit_krw_btc_daily", domain="crypto", source_id="s_close", canonical_key="BTC"
        ),
        _make_catalog_entry(
            job_id="fred_us10y_daily", domain="macro", source_id="s_macro", frequency="D", units="%"
        ),
        _make_catalog_entry(
            job_id="fred_cpi_monthly", domain="macro", source_id="s_macro", frequency="M", units="%"
        ),
    ]
    source_raw_cols = {"s_close": ("close",), "s_macro": ("value",)}
    allowlist = {
        "market": {"canonical_keys": ["VIX"]},
        "macro": {"allowed_units": ["%"]},
    }
    frames = {
        "market": pd.concat(
            [
                _make_ohlcv_fs_frame("kis_kospi_daily", dates, kospi_closes, available_at=asia_avail),
                _make_ohlcv_fs_frame("kis_vix_daily", dates, vix_closes, available_at=global_avail),
            ],
            ignore_index=True,
        ),
        "commodity": _make_ohlcv_fs_frame(
            "kis_wti_daily", dates, wti_closes, available_at=global_avail
        ),
        "crypto": _make_ohlcv_fs_frame(
            "upbit_krw_btc_daily", dates, btc_closes, available_at=global_avail
        ),
        "macro": pd.concat(
            [
                _make_macro_fs_frame("fred_us10y_daily", dates, us10y_vals, available_at=global_avail),
                _make_macro_fs_frame("fred_cpi_monthly", dates, cpi_vals, available_at=asia_avail),
            ],
            ignore_index=True,
        ),
        "cross_domain": _make_cross_domain_fs_frame(
            [(dt, "month_sin", float(math.sin(i * 0.2)), dt + pd.Timedelta(hours=16)) for i, dt in enumerate(dates)]
        ),
    }
    backups = {k: df.copy(deep=True) for k, df in frames.items()}
    svc = PreprocessorService(_make_preprocessing_config(lookback=6))
    horizon = 3
    eval_slice = dates[8:14]  # 6거래일 평가 구간
    eval_start = eval_slice[0].date()
    eval_end = eval_slice[-1].date()

    common_kwargs: dict[str, Any] = {
        "catalog_entries": catalog,
        "source_raw_cols": source_raw_cols,
        "bounded_level_allowlist": allowlist,
        "forecast_horizon_days": horizon,
        "regime_window_days": 4,
        "preprocessor_service": svc,
        "preprocess_enabled": True,
    }

    # 실행 (Act) — RANGE 1회 일괄 실행 vs TODAY 일별 6회 누적 실행
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        range_tables = build_data_mart_tables(
            frames, eval_start=eval_start, eval_end=eval_end, **common_kwargs
        )
        today_buckets: dict[str, list[pd.DataFrame]] = {
            DATA_MART_TABLE_FEATURES: [],
            DATA_MART_TABLE_TARGETS: [],
            DATA_MART_TABLE_MASKS: [],
        }
        for dt in eval_slice:
            day_tables = build_data_mart_tables(
                frames, eval_start=dt.date(), eval_end=dt.date(), **common_kwargs
            )
            for key in today_buckets:
                if key in day_tables:
                    today_buckets[key].append(day_tables[key])

    # 검증 (Assert) — 1) features / targets / masks 3테이블 모두 TODAY 누적 == RANGE 일괄 비트 동치
    assert set(range_tables.keys()) == {
        DATA_MART_TABLE_FEATURES,
        DATA_MART_TABLE_TARGETS,
        DATA_MART_TABLE_MASKS,
    }
    for tbl_key in (DATA_MART_TABLE_FEATURES, DATA_MART_TABLE_TARGETS, DATA_MART_TABLE_MASKS):
        today_merged = pd.concat(today_buckets[tbl_key], ignore_index=True)
        pd.testing.assert_frame_equal(range_tables[tbl_key], today_merged, check_exact=True)

    # 2) targets 소급 확정 범위(eval_start <= target_end_date <= eval_end) · 최근 H일 차단 · 손계산 정합성
    targets_df = range_tables[DATA_MART_TABLE_TARGETS]
    assert (targets_df["target_end_date"] >= pd.Timestamp(eval_start)).all()
    assert (targets_df["target_end_date"] <= pd.Timestamp(eval_end)).all()
    assert targets_df["is_confirmed"].all()
    # 최근 H=3거래일(dates[11], dates[12], dates[13])은 eval_end(dates[13]) 시점 미확정이므로 차단
    unconfirmed_dates = set(dates[11:14])
    assert set(targets_df["trade_date"]).isdisjoint(unconfirmed_dates)
    # 첫 확정 타겟 행(trade_date=dates[5], target_end_date=dates[8])의 원시 3일 로그수익률 손계산 검증
    row0 = targets_df.loc[targets_df["trade_date"] == dates[5]].iloc[0]
    assert row0["target_end_date"] == dates[8]
    assert row0["raw_return_3d"] == pytest.approx(math.log(kospi_closes[8] / kospi_closes[5]))

    # 3) 비일간 거시 스텝 점프(360.0)가 skip_outlier_cols로 미클리핑 보존 & 입력 원본 비변경
    assert (range_tables[DATA_MART_TABLE_FEATURES]["fred_cpi_monthly__value"].iloc[2:] == 360.0).all()
    for key, orig_df in backups.items():
        pd.testing.assert_frame_equal(frames[key], orig_df)


# ==============================================================================
# 4. masks 9컬럼 스키마·dtype·손계산 진단값 및 비전처리 경로
# ==============================================================================
def test_build_data_mart_tables_masks_schema_hand_calculation_and_unpreprocessed_mode() -> None:
    # 준비 (Arrange) — 10거래일 합성 패널:
    # lookback=6, short_ratio=0.17(1일), medium_ratio=0.34(2일) -> 장기 결측 기준 > 2일(3일+)
    dates = pd.bdate_range("2026-08-03", periods=10)
    avail = dates + pd.Timedelta(hours=16)

    catalog = [
        _make_catalog_entry(
            job_id="kis_kospi_daily",
            domain="market",
            source_id="s_close",
            canonical_key="KOSPI",
            tier="core",
        ),
        _make_catalog_entry(
            job_id="kis_vix_daily",
            domain="market",
            source_id="s_close",
            canonical_key="VIX",
            tier="auxiliary",
        ),
        _make_catalog_entry(
            job_id="fred_cpi_monthly",
            domain="macro",
            source_id="s_macro",
            frequency="M",
            units="%",
        ),
    ]
    source_raw_cols = {"s_close": ("close",), "s_macro": ("value",)}
    allowlist = {
        "market": {"canonical_keys": ["VIX"]},
        "macro": {"allowed_units": ["%"]},
    }
    schema = resolve_static_mart_schema(
        catalog,
        source_raw_cols,
        domains=("macro", "market"),
        bounded_level_allowlist=allowlist,
    )

    # 스키마 내 실제 모든 피처 컬럼에 유한 기준값 채운 뒤 평가일(idx 9)에 결측·이상치 정밀 주입
    kospi_df = _make_ohlcv_fs_frame(
        "kis_kospi_daily", dates, np.linspace(2500.0, 2590.0, 10), available_at=avail
    )
    for col in schema.domain_columns["market"]["kis_kospi_daily"]:
        if col not in kospi_df.columns:
            kospi_df[col] = np.linspace(0.1, 0.2, 10)
    # 1) 단기 1일 결측 (idx 9 -> LOCF 보간 대상, imputed +1)
    kospi_df.loc[9, "log_return_1d"] = np.nan
    # 2) 장기 4일 연속 결측 (idx 6..9 -> 격리 대상, long_missing +1, imputed 0)
    kospi_df.loc[6:9, "rsi_14d"] = np.nan
    # 3) 일반 비가격 피처 극단 스파이크 (idx 9 -> 클리핑 대상, clipped +1)
    kospi_df["log_return_5d"] = [0.01, 0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018, 99.0]

    vix_closes = np.array([18.0, 18.2, 18.1, 18.3, 18.2, 18.4, 18.3, 18.5, 18.4, 0.0])  # idx 9 숨은 0!
    vix_df = _make_ohlcv_fs_frame("kis_vix_daily", dates, vix_closes, available_at=avail)
    for col in schema.domain_columns["market"]["kis_vix_daily"]:
        if col not in vix_df.columns:
            vix_df[col] = np.linspace(0.2, 0.3, 10)

    # 4) 비일간 월간 거시 스텝 급변 (과거 윈도우 IQR > 0 대비 idx 9 300.0 -> skip_outlier_cols 미전파 시 즉시 클리핑)
    cpi_vals = np.array([10.0, 11.0, 12.0, 13.0, 10.0, 11.0, 12.0, 13.0, 11.0, 300.0], dtype=np.float64)
    macro_df = _make_macro_fs_frame("fred_cpi_monthly", dates, cpi_vals, available_at=avail)

    # 교차 도메인 전 피처에 정상 유한값 제공해 미제공 NaN 변수를 완전히 제거
    cross_rows = [
        (dt, fid, float(0.1 * (i + 1)), dt + pd.Timedelta(hours=16))
        for i, dt in enumerate(dates)
        for fid in schema.cross_domain_ids
    ]
    frames = {
        "market": pd.concat([kospi_df, vix_df], ignore_index=True),
        "macro": macro_df,
        "cross_domain": _make_cross_domain_fs_frame(cross_rows),
    }

    svc = PreprocessorService(_make_preprocessing_config(lookback=6, short_ratio=0.17, medium_ratio=0.34))
    eval_day = dates[9].date()
    common_kwargs: dict[str, Any] = {
        "eval_start": eval_day,
        "eval_end": eval_day,
        "catalog_entries": catalog,
        "source_raw_cols": source_raw_cols,
        "domains": ("macro", "market"),
        "bounded_level_allowlist": allowlist,
        "forecast_horizon_days": 5,
        "regime_window_days": 4,
    }

    # 실행 (Act) — 전처리 활성 vs 비활성(preprocess_enabled=False / preprocessor_service=None)
    res_prep = build_data_mart_tables(
        frames, preprocessor_service=svc, preprocess_enabled=True, **common_kwargs
    )
    res_disabled = build_data_mart_tables(
        frames, preprocessor_service=svc, preprocess_enabled=False, **common_kwargs
    )
    res_no_svc = build_data_mart_tables(
        frames, preprocessor_service=None, preprocess_enabled=True, **common_kwargs
    )

    # 검증 (Assert) — 1) masks 9컬럼 스키마·dtype 계약
    masks_prep = res_prep[DATA_MART_TABLE_MASKS]
    assert tuple(masks_prep.columns) == DATA_MART_MASK_COLS
    assert masks_prep["trade_date"].dtype == np.dtype("datetime64[ns]")
    assert masks_prep["entity_id"].dtype == object
    assert masks_prep["total_feature_count"].dtype == np.int32
    assert masks_prep["missing_feature_ratio"].dtype == np.float64
    assert masks_prep["long_missing_feature_count"].dtype == np.int32
    assert masks_prep["imputed_feature_count"].dtype == np.int32
    assert masks_prep["clipped_feature_count"].dtype == np.int32
    assert masks_prep["target_sample_weight"].dtype == np.float64
    assert masks_prep["long_missing_features"].dtype == object

    # 2) 전처리 활성 경로 독립 손계산 일치:
    # 원시 결측 3건(kis_kospi_daily__log_return_1d NaN, kis_kospi_daily__rsi_14d 장기 NaN, kis_vix_daily__close 숨은 0)
    # 단기 보간 2건(log_return_1d, vix close), 장기 격리 1건(rsi_14d), 클리핑 1건(log_return_5d, 월간 거시 300.0 보호)
    total_cols = len(schema.feature_columns)
    row_p = masks_prep.iloc[0]
    assert int(row_p["total_feature_count"]) == total_cols
    assert float(row_p["missing_feature_ratio"]) == pytest.approx(3.0 / total_cols)
    assert int(row_p["long_missing_feature_count"]) == 1
    assert int(row_p["imputed_feature_count"]) == 2
    assert int(row_p["clipped_feature_count"]) == 1
    assert float(row_p["target_sample_weight"]) == pytest.approx(1.0 - (1.0 / total_cols))
    assert json.loads(str(row_p["long_missing_features"])) == ["kis_kospi_daily__rsi_14d"]

    feat_p = res_prep[DATA_MART_TABLE_FEATURES].iloc[0]
    assert float(feat_p["fred_cpi_monthly__value"]) == pytest.approx(300.0)  # 보호 보존
    assert float(feat_p["kis_kospi_daily__log_return_5d"]) < 99.0  # 클리핑 적용
    assert float(feat_p["kis_vix_daily__close"]) == pytest.approx(18.4)  # 숨은 0 LOCF 보간
    assert pd.isna(feat_p["kis_kospi_daily__rsi_14d"])  # 장기 결측 NaN 격리

    # 3) 비전처리 경로(preprocess_enabled=False == preprocessor_service=None) 및 숨은 0 원시 결측 합산 확인
    pd.testing.assert_frame_equal(
        res_disabled[DATA_MART_TABLE_FEATURES], res_no_svc[DATA_MART_TABLE_FEATURES], check_exact=True
    )
    pd.testing.assert_frame_equal(
        res_disabled[DATA_MART_TABLE_MASKS], res_no_svc[DATA_MART_TABLE_MASKS], check_exact=True
    )
    row_u = res_disabled[DATA_MART_TABLE_MASKS].iloc[0]
    assert float(row_u["missing_feature_ratio"]) == pytest.approx(3.0 / total_cols)
    assert int(row_u["long_missing_feature_count"]) == 0
    assert int(row_u["imputed_feature_count"]) == 0
    assert int(row_u["clipped_feature_count"]) == 0
    assert float(row_u["target_sample_weight"]) == pytest.approx(1.0)
    assert str(row_u["long_missing_features"]) == "[]"
    assert float(res_disabled[DATA_MART_TABLE_FEATURES].iloc[0]["kis_kospi_daily__log_return_5d"]) == pytest.approx(99.0)


# ==============================================================================
# 5. market 도메인 제외 시 벤치마크 보완 · 휴장일/미확정 조기 반환 · 부분 누락 안전 처리
# ==============================================================================
def test_build_data_mart_tables_market_excluded_benchmark_attachment_and_empty_eval_paths() -> None:
    # 준비 (Arrange) — 5거래일 앵커(market) + commodity(core) + 미도래/컬럼누락/미래전용 테이블 경계 구성
    dates = pd.bdate_range("2026-09-07", periods=5)  # 월~금
    avail = dates + pd.Timedelta(hours=16)
    global_avail = dates + pd.Timedelta(days=1, hours=6)  # 첫 거래일(dates[0]) 16:00 시점 미도래

    kospi_df = _make_ohlcv_fs_frame(
        "kis_kospi_daily",
        dates,
        np.array([2500.0, 2510.0, 2520.0, 2530.0, 2540.0]),
        available_at=avail,
        log_return_5d=np.array([0.01, 0.02, 0.03, 0.04, 0.05]),
        log_return_20d=np.array([0.05, 0.06, 0.07, 0.08, 0.09]),
        log_return_60d=np.array([0.10, 0.11, 0.12, 0.13, 0.14]),
        volatility_20d=np.array([0.02, 0.02, 0.02, 0.02, 0.02]),
        ma_disparity_5d_20d=np.array([0.01, 0.01, 0.01, 0.01, 0.01]),
    )
    wti_df = _make_ohlcv_fs_frame(
        "kis_wti_daily",
        dates,
        np.array([70.0, 71.0, 72.0, 73.0, 74.0]),
        available_at=avail,
        log_return_5d=np.array([0.04, 0.05, 0.06, 0.09, 0.10]),
        log_return_20d=np.array([0.11, 0.12, 0.13, 0.16, 0.17]),
        log_return_60d=np.array([0.15, 0.16, 0.17, 0.21, 0.22]),
        volatility_20d=np.array([0.04, 0.04, 0.04, 0.04, 0.04]),
        ma_disparity_5d_20d=np.array([0.03, 0.03, 0.03, 0.05, 0.06]),
    )
    catalog = [
        _make_catalog_entry(
            job_id="kis_wti_daily", domain="commodity", source_id="s_close", tier="core"
        ),
        _make_catalog_entry(
            job_id="upbit_krw_btc_daily", domain="crypto", source_id="s_close", tier="auxiliary"
        ),
        _make_catalog_entry(
            job_id="fred_missing_job", domain="macro", source_id="s_macro", frequency="D"
        ),
        _make_catalog_entry(
            job_id="kis_005930_daily", domain="equity", source_id="s_close", tier="auxiliary"
        ),
    ]
    source_raw_cols = {"s_close": ("close",), "s_macro": ("value",)}
    frames: dict[str, Any] = {
        "market": kospi_df,
        "commodity": wti_df,
        "macro": pd.DataFrame(
            {"trade_date": dates, "job_id": ["other_job"] * 5, "value": [1.0, 2.0, 3.0, 4.0, 5.0]}
        ),  # 매칭 job_id 부재 안전 스킵 분기
        "crypto": pd.DataFrame(
            {"trade_date": dates, "job_id": ["upbit_krw_btc_daily"] * 5}
        ),  # 매칭 job_id는 있으나 요구 피처 컬럼 전무(needed_value_cols 공집합) 안전 스킵 분기
        "equity": _make_ohlcv_fs_frame(
            "kis_005930_daily",
            pd.bdate_range("2026-09-21", periods=2),  # 전부 eval_end 이후 미래 행 -> 인과 필터 후 0행 스킵
            np.array([80000.0, 81000.0]),
        ),
        "cross_domain": pd.DataFrame(
            {"trade_date": dates, "feature_id": ["unmatched_fid"] * 5, "value": [1.0, 2.0, 3.0, 4.0, 5.0]}
        ),  # 매칭 feature_id 부재 안전 스킵 분기
    }

    # 첫 거래일(dates[0]) 평가용: 글로벌/교차 피처가 전부 dates[0] 16:00 이후 공시(미도래 -> NaN)
    # + 앵커 5거래일(horizon=2, regime=2 -> 과거 타겟 존재하나 dates[0] 평가 구간엔 target_end_date 미해당)
    day0_frames: dict[str, Any] = {
        "market": kospi_df,
        "commodity": _make_ohlcv_fs_frame(
            "kis_wti_daily", dates, np.array([70.0, 71.0, 72.0, 73.0, 74.0]), available_at=global_avail
        ),
        "crypto": None,  # None 테이블 안전 무시 분기
        "cross_domain": _make_cross_domain_fs_frame(
            [(dates[0], "month_sin", 0.5, global_avail[0])]
        ),
    }

    # eval_end=토요일(KRX 휴장일)에 토요일 09:00 KST 관측만 존재하는 도메인·교차 프레임
    # -> _filter_feature_store_up_to_date(토 16:00) 통과 후 직전 영업일(금 16:00) 컷오프로 역누출 차단(valid.any()==False)
    saturday = pd.Timestamp("2026-09-12")
    holiday_only_obs_frames: dict[str, Any] = {
        "market": kospi_df,
        "commodity": _make_ohlcv_fs_frame(
            "kis_wti_daily",
            pd.DatetimeIndex([saturday]),
            np.array([999.0]),
            available_at=[saturday + pd.Timedelta(hours=9)],
        ),
        "cross_domain": _make_cross_domain_fs_frame(
            [(saturday, "month_sin", 0.99, saturday + pd.Timedelta(hours=9))]
        ),
    }

    # 실행 (Act) — 1) market 도메인 제외 + 타겟 미확정(horizon=10 > 5일)
    # 2) 첫 거래일(dates[0]) 미도래 피처 pos==-1 차단 및 휴장일 관측 역누출 차단
    # 3) 주말 평가 구간(앵커 거래일 0건)  4) 앵커 부재 / 빈 market
    res_no_market = build_data_mart_tables(
        frames,
        eval_start=dates[3].date(),
        eval_end=dates[3].date(),
        catalog_entries=catalog,
        source_raw_cols=source_raw_cols,
        domains=("macro", "commodity", "crypto", "equity"),
        forecast_horizon_days=10,
        regime_window_days=2,
        preprocess_enabled=False,
    )
    res_day0 = build_data_mart_tables(
        day0_frames,
        eval_start=dates[0].date(),
        eval_end=dates[3].date(),
        catalog_entries=catalog,
        source_raw_cols=source_raw_cols,
        domains=("commodity", "crypto"),
        forecast_horizon_days=2,
        regime_window_days=2,
        preprocess_enabled=False,
    )
    res_day0_only = build_data_mart_tables(
        day0_frames,
        eval_start=dates[0].date(),
        eval_end=dates[0].date(),
        catalog_entries=catalog,
        source_raw_cols=source_raw_cols,
        domains=("commodity", "crypto"),
        forecast_horizon_days=1,
        regime_window_days=2,
        preprocess_enabled=False,
    )
    res_holiday_end_no_backleak = build_data_mart_tables(
        holiday_only_obs_frames,
        eval_start=dates[4].date(),  # 금요일
        eval_end=saturday.date(),  # 토요일(휴장일 09:00 관측이 1차 필터 통과 후 금 16:00으로 역누출 금지)
        catalog_entries=catalog,
        source_raw_cols=source_raw_cols,
        domains=("commodity",),
        forecast_horizon_days=10,
        regime_window_days=2,
        preprocess_enabled=False,
    )
    res_weekend = build_data_mart_tables(
        frames,
        eval_start=datetime.date(2026, 9, 12),  # 토요일 (평일 과거 타겟은 존재하나 주말 구간 내 target_end_date 0건)
        eval_end=datetime.date(2026, 9, 13),  # 일요일
        catalog_entries=catalog,
        source_raw_cols=source_raw_cols,
        domains=("commodity",),
        forecast_horizon_days=2,
        regime_window_days=2,
        preprocess_enabled=False,
    )
    res_no_anchor = build_data_mart_tables(
        {"market": wti_df},  # anchor_job_id="kis_kospi_daily" 부재
        eval_start=dates[0].date(),
        eval_end=dates[3].date(),
        catalog_entries=catalog,
        source_raw_cols=source_raw_cols,
        domains=("commodity",),
        preprocess_enabled=False,
    )
    res_empty_market = build_data_mart_tables(
        {"market": pd.DataFrame()},
        eval_start=dates[0].date(),
        eval_end=dates[3].date(),
        catalog_entries=catalog,
        source_raw_cols=source_raw_cols,
        domains=("commodity",),
        preprocess_enabled=False,
    )

    # 검증 (Assert) — 1) market 제외 시에도 앵커 5컬럼 보완으로 상대 강도 손계산 정확 일치 & 타겟 미확정 시 키 생략
    assert set(res_no_market.keys()) == {DATA_MART_TABLE_FEATURES, DATA_MART_TABLE_MASKS}
    feat = res_no_market[DATA_MART_TABLE_FEATURES]
    assert list(feat.columns[:2]) == list(DATA_MART_PK_COLS)
    assert not any(c.startswith("kis_kospi_daily__") for c in feat.columns)
    assert float(feat.loc[0, "rel_kospi__kis_wti_daily__excess_return_5d"]) == pytest.approx(0.09 - 0.04)
    assert float(feat.loc[0, "rel_kospi__kis_wti_daily__excess_return_20d"]) == pytest.approx(0.16 - 0.08)
    assert float(feat.loc[0, "rel_kospi__kis_wti_daily__excess_return_60d"]) == pytest.approx(0.21 - 0.13)
    assert float(feat.loc[0, "rel_kospi__kis_wti_daily__vol_scaled_excess_return_20d"]) == pytest.approx(
        (0.16 - 0.08) / 0.02
    )
    assert float(feat.loc[0, "rel_kospi__kis_wti_daily__excess_ma_disparity_5d_20d"]) == pytest.approx(
        0.05 - 0.01
    )
    assert pd.isna(feat.loc[0, "fred_missing_job__value_change_1d"])
    assert pd.isna(feat.loc[0, "upbit_krw_btc_daily__log_return_1d"])
    assert pd.isna(feat.loc[0, "kis_005930_daily__log_return_1d"])

    # 2) dates[0..3] 구간(res_day0) 및 단건(res_day0_only) 모두 첫 거래일 pos==-1 음수 역인덱싱 차단(NaN) 후 익일 반영
    assert set(res_day0_only.keys()) == {DATA_MART_TABLE_FEATURES, DATA_MART_TABLE_MASKS}
    assert pd.isna(res_day0_only[DATA_MART_TABLE_FEATURES].loc[0, "kis_wti_daily__log_return_1d"])
    assert pd.isna(res_day0_only[DATA_MART_TABLE_FEATURES].loc[0, "cross__month_sin"])
    assert pd.isna(res_day0[DATA_MART_TABLE_FEATURES].loc[0, "kis_wti_daily__log_return_1d"])
    assert pd.isna(res_day0[DATA_MART_TABLE_FEATURES].loc[0, "cross__month_sin"])
    assert float(res_day0[DATA_MART_TABLE_FEATURES].loc[1, "cross__month_sin"]) == pytest.approx(0.5)

    # 3) 휴장일(토요일 09:00) 전용 관측은 직전 영업일(금요일 16:00) 컷오프로 역누출되지 않고 NaN 보존
    hol_feat = res_holiday_end_no_backleak[DATA_MART_TABLE_FEATURES]
    assert len(hol_feat) == 1 and hol_feat.loc[0, "trade_date"] == dates[4]
    assert pd.isna(hol_feat.loc[0, "kis_wti_daily__log_return_1d"])
    assert pd.isna(hol_feat.loc[0, "cross__month_sin"])

    # 4) 주말·앵커 부재·빈 market 모두 빈 딕셔너리 안전 조기 반환
    assert res_weekend == {}
    assert res_no_anchor == {}
    assert res_empty_market == {}


# ==============================================================================
# 6. build_data_mart_tables: 경계 및 스키마 오류 Fail-Fast 검증
# ==============================================================================
def test_build_data_mart_tables_fail_fast_boundary_and_schema_errors() -> None:
    # 준비 (Arrange) — 최소 유효 앵커 및 카탈로그
    dates = pd.bdate_range("2026-10-01", periods=3)
    valid_market = _make_ohlcv_fs_frame(
        "kis_kospi_daily", dates, np.array([2500.0, 2510.0, 2520.0])
    )
    catalog = [
        _make_catalog_entry(job_id="kis_kospi_daily", domain="market", source_id="s1"),
        _make_catalog_entry(job_id="fred_us10y_daily", domain="macro", source_id="m1"),
    ]
    raw_cols = {"s1": ("close",), "m1": ("value",)}
    base_kwargs: dict[str, Any] = {
        "eval_start": dates[0].date(),
        "eval_end": dates[2].date(),
        "catalog_entries": catalog,
        "source_raw_cols": raw_cols,
        "domains": ("macro", "market"),
        "preprocess_enabled": False,
    }

    # 실행 (Act) & 검증 (Assert) — 1) eval_start > eval_end
    with pytest.raises(BuilderError) as order_exc:
        build_data_mart_tables(
            {"market": valid_market},
            eval_start=dates[2].date(),
            eval_end=dates[0].date(),
            catalog_entries=catalog,
            source_raw_cols=raw_cols,
            preprocess_enabled=False,
        )
    assert order_exc.value.should_retry is False

    # 2) 미지원 테이블 키 / 비-DataFrame 테이블 값 / trade_date 누락
    for bad_frames in (
        {"unsupported_table": valid_market},
        {"market": [{"trade_date": dates[0]}]},
        {"market": pd.DataFrame({"job_id": ["kis_kospi_daily"], "close": [2500.0]})},
    ):
        with pytest.raises(BuilderError) as frame_exc:
            build_data_mart_tables(bad_frames, **base_kwargs)  # type: ignore[arg-type]
        assert frame_exc.value.should_retry is False

    # 3) 비공백 market / macro 테이블에 job_id 누락
    with pytest.raises(BuilderError) as market_job_exc:
        build_data_mart_tables(
            {"market": pd.DataFrame({"trade_date": dates, "close": [1.0, 2.0, 3.0]})},
            **base_kwargs,
        )
    assert market_job_exc.value.should_retry is False

    with pytest.raises(BuilderError) as macro_job_exc:
        build_data_mart_tables(
            {
                "market": valid_market,
                "macro": pd.DataFrame({"trade_date": dates, "value": [1.0, 2.0, 3.0]}),
            },
            **base_kwargs,
        )
    assert macro_job_exc.value.should_retry is False

    # 4) 비공백 cross_domain 테이블에 feature_id 또는 value 누락
    for bad_cross in (
        pd.DataFrame({"trade_date": dates, "value": [1.0, 2.0, 3.0]}),
        pd.DataFrame({"trade_date": dates, "feature_id": ["month_sin"] * 3}),
    ):
        with pytest.raises(BuilderError) as cross_exc:
            build_data_mart_tables(
                {"market": valid_market, FEATURE_STORE_TABLE_CROSS_DOMAIN: bad_cross},
                **base_kwargs,
            )
        assert cross_exc.value.should_retry is False

    # 5) 앵커 close 컬럼 누락 시 하위 RequiredColumnNotFoundError 전파
    with pytest.raises(RequiredColumnNotFoundError):
        build_data_mart_tables(
            {"market": pd.DataFrame({"trade_date": dates, "job_id": ["kis_kospi_daily"] * 3})},
            **base_kwargs,
        )
