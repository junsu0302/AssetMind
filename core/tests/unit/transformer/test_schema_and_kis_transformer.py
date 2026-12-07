"""src.transformer(SchemaTransformer · KISTransformer · TransformerService) 단위 테스트."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config.schemas.pipeline import SchemaPolicyConfig
from src.exceptions import ConfigErrorCode, ConfigurationError, TransformerError
from src.transformer.processors.providers.kis_transformer import KISTransformer
from src.transformer.processors.schema_transformer import SchemaTransformer
from src.transformer.transformer_service import TransformerService


# ==============================================================================
# 1. KISTransformer 휴장(빈 output2) · 혼합 · output1=None · 다중 행 우선순위
# ==============================================================================
def test_kis_transformer_handles_holiday_mixed_none_output1_and_multi_row_precedence() -> None:
    # 준비 (Arrange) — KIS output1 + output2 정책 및 4가지 경계 페이로드
    policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output1", "output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "bstp_nmix_prpr": {"name": "close", "type": "float32"},
            "prdy_nmix": {"name": "prev_close", "type": "float32"},
        },
    )
    transformer = KISTransformer(policy=policy)
    holiday_payload = [
        {"rt_cd": "0", "output1": {"bstp_nmix_prpr": "2650.50"}, "output2": []},
    ]
    mixed_and_multi_payload = [
        {"rt_cd": "0", "output1": {"bstp_nmix_prpr": "9999.00", "prdy_nmix": "2640.00"}, "output2": []},
        {
            "rt_cd": "0",
            "output1": {"bstp_nmix_prpr": "1111.00", "prdy_nmix": "2640.00"},
            "output2": [
                {"stck_bsop_date": "20260513", "bstp_nmix_prpr": "2650.00"},
                {"stck_bsop_date": "20260514", "bstp_nmix_prpr": "2655.25"},
            ],
        },
        {
            "rt_cd": "0",
            "output1": None,
            "output2": [{"stck_bsop_date": "20260515", "bstp_nmix_prpr": "2660.00"}],
        },
    ]

    # 실행 (Act)
    holiday_df = transformer.transform(holiday_payload)
    multi_df = transformer.transform(mixed_and_multi_payload)

    # 검증 (Assert) — 휴장 0행, output2 값 우선(1111 덮어씀), output1=None 행 보존
    expected_dates = pd.Series(
        [pd.Timestamp("2026-05-13"), pd.Timestamp("2026-05-14"), pd.Timestamp("2026-05-15")],
        name="trade_date",
        dtype="datetime64[ns]",
    )
    assert holiday_df.empty
    pd.testing.assert_series_equal(multi_df["trade_date"], expected_dates)
    np.testing.assert_allclose(multi_df["close"].to_numpy(), [2650.0, 2655.25, 2660.0], rtol=1e-5)
    assert multi_df["prev_close"].iloc[0] == pytest.approx(2640.0, rel=1e-5)
    assert pd.isna(multi_df["prev_close"].iloc[2])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "프로덕션 결함: KISTransformer._flatten_kis_target이 최종 타겟 output2=[{}]의 "
        "빈 딕셔너리 플레이스홀더를 제거하지 않아 trade_date 누락 TransformerError 발생"
    ),
)
def test_kis_transformer_treats_empty_dict_output2_placeholder_as_holiday() -> None:
    # 준비 (Arrange) — manifest.count_extracted_records가 0건(휴장)으로 취급하는 KIS output2=[{}] 응답
    policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output1", "output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "bstp_nmix_prpr": {"name": "close", "type": "float32"},
        },
    )
    transformer = KISTransformer(policy=policy)
    empty_dict_holiday = [{"rt_cd": "0", "output1": {"bstp_nmix_prpr": "2650.50"}, "output2": [{}]}]

    # 실행 (Act)
    result = transformer.transform(empty_dict_holiday)

    # 검증 (Assert)
    assert result.empty


# ==============================================================================
# 2. SchemaTransformer 8종 타입·수치 안전장치·int64 경계·원본 비변경·Fail-Fast
# ==============================================================================
def test_schema_transformer_casts_all_dtypes_and_preserves_input_dataframe() -> None:
    # 준비 (Arrange) — date/datetime/string/int32/int64/float32/float64/bool 전 타입 및 2^63-1·2^53+1 경계
    policy = SchemaPolicyConfig(
        provider="UPBIT",
        payload_type="list",
        explode_targets=[],
        columns={
            "dt": {"name": "trade_date", "type": "date"},
            "ts": {"name": "event_time", "type": "datetime"},
            "sym": {"name": "symbol", "type": "string"},
            "cnt": {"name": "count", "type": "int32"},
            "big_id": {"name": "big_id", "type": "int64"},
            "px": {"name": "close", "type": "float32"},
            "vol": {"name": "volume", "type": "float64"},
            "flag": {"name": "is_active", "type": "bool"},
        },
    )
    raw_df = pd.DataFrame(
        {
            "dt": ["20260514", "20260515"],
            "ts": ["2026-05-14T09:30:00Z", "2026-05-15T15:00:00Z"],
            "sym": ["BTC", "ETH"],
            "cnt": ["10", None],
            "big_id": [str(2**63 - 1), str(2**53 + 1)],
            "px": ["100.5", "200.25"],
            "vol": ["1234.5", "5678.25"],
            "flag": ["false", "true"],
        }
    )
    snapshot_before = raw_df.copy(deep=True)

    # 실행 (Act)
    result_df = SchemaTransformer(policy).transform(raw_df)

    # 검증 (Assert) — 입력 원본 비변경 + 전 타입 정합성 + int64 정밀도 보존 + 'false'->False
    pd.testing.assert_frame_equal(raw_df, snapshot_before)
    assert result_df["trade_date"].dtype == "datetime64[ns]"
    assert result_df["event_time"].dt.tz is None
    assert str(result_df["count"].dtype) == "Int32"
    assert str(result_df["big_id"].dtype) == "Int64"
    assert int(result_df["big_id"].iloc[0]) == 2**63 - 1
    assert int(result_df["big_id"].iloc[1]) == 2**53 + 1
    assert result_df["close"].dtype == np.float32
    assert result_df["volume"].dtype == np.float64
    assert result_df["is_active"].tolist() == [False, True]


def test_schema_transformer_blocks_int64_overflow_fraction_inf_bad_bool_and_missing_trade_date() -> None:
    # 준비 (Arrange) — 수치·불리언·비-dict·필수 trade_date 누락 Fail-Fast 시나리오
    int_policy = SchemaPolicyConfig(
        provider="FRED",
        payload_type="dict",
        explode_targets=[],
        columns={
            "d": {"name": "trade_date", "type": "date"},
            "n": {"name": "n", "type": "int64"},
        },
    )
    float_policy = SchemaPolicyConfig(
        provider="FRED",
        payload_type="dict",
        explode_targets=[],
        columns={
            "d": {"name": "trade_date", "type": "date"},
            "v": {"name": "v", "type": "float32"},
        },
    )
    bool_policy = SchemaPolicyConfig(
        provider="FRED",
        payload_type="dict",
        explode_targets=[],
        columns={
            "d": {"name": "trade_date", "type": "date"},
            "b": {"name": "b", "type": "bool"},
        },
    )
    explode_policy = SchemaPolicyConfig(
        provider="ECOS",
        payload_type="dict",
        explode_targets=["StatisticSearch.row"],
        columns={"TIME": {"name": "trade_date", "type": "date"}},
    )

    # 실행 (Act)
    with pytest.raises(TransformerError, match="허용 범위") as exc_max:
        SchemaTransformer(int_policy).transform([{"d": "20260514", "n": str(2**63)}])
    with pytest.raises(TransformerError, match="허용 범위") as exc_min:
        SchemaTransformer(int_policy).transform([{"d": "20260514", "n": str(-(2**63) - 1)}])
    with pytest.raises(TransformerError, match="소수부") as exc_frac:
        SchemaTransformer(int_policy).transform([{"d": "20260514", "n": "12.5"}])
    with pytest.raises(TransformerError, match="오버플로우|무한대") as exc_inf:
        SchemaTransformer(float_policy).transform([{"d": "20260514", "v": 1e39}])
    with pytest.raises(TransformerError) as exc_bool:
        SchemaTransformer(bool_policy).transform([{"d": "20260514", "b": "maybe"}])
    with pytest.raises(TransformerError, match="dict가 아닌") as exc_nondict:
        SchemaTransformer(explode_policy).transform([{"StatisticSearch": {"row": ["not-a-dict"]}}])
    with pytest.raises(TransformerError, match="trade_date") as exc_missing_dt:
        SchemaTransformer(float_policy).transform([{"wrong_date_col": "20260514", "v": "1.0"}])
    with pytest.raises(TransformerError) as exc_missing_root:
        SchemaTransformer(explode_policy).transform([{"OtherKey": {"row": []}}])

    # 검증 (Assert) — 모든 위험 입력이 재시도 불가(should_retry=False) TransformerError로 차단됨
    for exc in (exc_max, exc_min, exc_frac, exc_inf, exc_bool, exc_nondict, exc_missing_dt, exc_missing_root):
        assert exc.value.should_retry is False
    assert exc_missing_dt.value.details["missing_column"] == "trade_date"


def test_schema_transformer_flattens_providers_and_parses_mixed_period_dates() -> None:
    # 준비 (Arrange) — UPBIT/FRED/ECOS 평탄화 + 반기(S1/S2)·분기(Q1/Q4)·월간·연간 날짜 파싱
    ecos_policy = SchemaPolicyConfig(
        provider="ECOS",
        payload_type="dict",
        explode_targets=["StatisticSearch.row"],
        columns={
            "TIME": {"name": "trade_date", "type": "date"},
            "DATA_VALUE": {"name": "value", "type": "float32"},
        },
    )
    fred_policy = SchemaPolicyConfig(
        provider="FRED",
        payload_type="dict",
        explode_targets=["observations"],
        columns={
            "date": {"name": "trade_date", "type": "date"},
            "value": {"name": "value", "type": "float32"},
        },
    )
    ecos_tr = SchemaTransformer(ecos_policy)

    # 실행 (Act)
    mixed_df = ecos_tr.transform(
        [
            {
                "StatisticSearch": {
                    "row": [
                        {"TIME": "2026S1", "DATA_VALUE": "1.0"},
                        {"TIME": "2026S2", "DATA_VALUE": "2.0"},
                        {"TIME": "2026Q1", "DATA_VALUE": "3.0"},
                        {"TIME": "2026Q4", "DATA_VALUE": "4.0"},
                        {"TIME": "202605", "DATA_VALUE": "5.0"},
                        {"TIME": "2026.0", "DATA_VALUE": "6.0"},
                    ]
                }
            }
        ]
    )
    ecos_empty_df = ecos_tr.transform([{"StatisticSearch": {"row": []}}])
    fred_df = SchemaTransformer(fred_policy).transform(
        [{"observations": [{"date": "2026-05-14", "value": "4.25"}]}]
    )

    # 검증 (Assert)
    expected_dates = pd.Series(
        [
            pd.Timestamp("2026-01-01"),
            pd.Timestamp("2026-07-01"),
            pd.Timestamp("2026-01-01"),
            pd.Timestamp("2026-10-01"),
            pd.Timestamp("2026-05-01"),
            pd.Timestamp("2026-01-01"),
        ],
        name="trade_date",
        dtype="datetime64[ns]",
    )
    pd.testing.assert_series_equal(mixed_df["trade_date"], expected_dates)
    assert ecos_empty_df.empty
    assert fred_df["value"].iloc[0] == pytest.approx(4.25, rel=1e-5)


# ==============================================================================
# 3. TransformerService Fail-Fast · 라우팅 · 스트림 close() 보장
# ==============================================================================
def test_transformer_service_validates_refs_routes_jobs_and_closes_stream() -> None:
    # 준비 (Arrange)
    upbit_policy = SchemaPolicyConfig(
        provider="UPBIT",
        payload_type="list",
        explode_targets=[],
        columns={
            "candle_date_time_kst": {"name": "trade_date", "type": "date"},
            "trade_price": {"name": "close", "type": "float32"},
        },
    )
    closed = {"flag": False}

    def _tracked_stream() -> Any:
        try:
            yield None  # 빈 청크 안전 스킵 검증
            yield []
            yield [[{"candle_date_time_kst": "2026-05-15T09:00:00", "trade_price": "105.0"}]]
        finally:
            closed["flag"] = True

    # 실행 (Act) — 빈 스키마·미정의 스키마·미등록 job Fail-Fast + 정상 스트림 소비·종료
    with pytest.raises(ConfigurationError) as exc_empty:
        TransformerService(schemas={}, job_schema_map={})
    with pytest.raises(ConfigurationError) as exc_missing_schema:
        TransformerService(schemas={"upbit": upbit_policy}, job_schema_map={"j1": "ghost"})

    svc = TransformerService(schemas={"upbit": upbit_policy}, job_schema_map={"btc": "upbit"})
    with pytest.raises(ConfigurationError) as exc_unknown_job:
        list(svc.transform_stream("unknown_job", iter([])))
    frames = list(svc.transform_stream("btc", _tracked_stream()))

    # 검증 (Assert)
    assert exc_empty.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_missing_schema.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert exc_unknown_job.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert len(frames) == 1
    assert frames[0]["close"].iloc[0] == pytest.approx(105.0, rel=1e-5)
    assert closed["flag"] is True
