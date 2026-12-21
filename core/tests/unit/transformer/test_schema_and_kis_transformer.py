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


def test_kis_transformer_treats_empty_dict_output2_placeholder_as_holiday() -> None:
    # 준비 (Arrange) — 단일·다중 타겟 빈 {} 제거, 비공백 선행 리스트 보존, 0행 DF 및 다중 타겟 조기 종료
    multi_policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output1", "output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "bstp_nmix_prpr": {"name": "close", "type": "float32"},
            "prdy_nmix": {"name": "prev_close", "type": "float32"},
        },
    )
    output2_only_policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "bstp_nmix_prpr": {"name": "close", "type": "float32"},
        },
    )
    multi_explode_schema_policy = SchemaPolicyConfig(
        provider="FRED",
        payload_type="dict",
        explode_targets=["first", "second"],
        columns={"d": {"name": "trade_date", "type": "date"}},
    )
    empty_dict_holiday = [{"rt_cd": "0", "output1": {"bstp_nmix_prpr": "2650.50"}, "output2": [{}]}]
    mixed_placeholder = [
        {
            "rt_cd": "0",
            "output1": [],
            "output2": [{}, {"stck_bsop_date": "20260514", "bstp_nmix_prpr": "2650.50"}, {}],
        }
    ]
    non_empty_list_output1 = [
        {
            "rt_cd": "0",
            "output1": [{"prdy_nmix": "2640.00"}],
            "output2": [{"stck_bsop_date": "20260514", "bstp_nmix_prpr": "2650.50"}],
        }
    ]
    zero_row_kis_df = pd.DataFrame(columns=["output1", "output2"])
    first_empty_multi_target = [{"first": [], "second": [{"d": "20260514"}]}]

    # 실행 (Act)
    multi_holiday_df = KISTransformer(policy=multi_policy).transform(empty_dict_holiday)
    output2_holiday_df = KISTransformer(policy=output2_only_policy).transform(empty_dict_holiday)
    filtered_df = KISTransformer(policy=multi_policy).transform(mixed_placeholder)
    list_output1_df = KISTransformer(policy=multi_policy).transform(non_empty_list_output1)
    zero_row_out_df = KISTransformer(policy=multi_policy).transform(zero_row_kis_df)
    early_stop_df = SchemaTransformer(policy=multi_explode_schema_policy).transform(first_empty_multi_target)

    # 검증 (Assert) — 빈 {} 제거, 비공백 리스트 선행 타겟 보존, 0행·다중 타겟 공백 조기 종료
    assert multi_holiday_df.empty
    assert output2_holiday_df.empty
    assert len(filtered_df) == 1
    assert filtered_df["trade_date"].iloc[0] == pd.Timestamp("2026-05-14")
    assert filtered_df["close"].iloc[0] == pytest.approx(2650.5, rel=1e-5)
    assert len(list_output1_df) == 1
    assert list_output1_df["prev_close"].iloc[0] == pytest.approx(2640.0, rel=1e-5)
    assert list_output1_df["close"].iloc[0] == pytest.approx(2650.5, rel=1e-5)
    assert zero_row_out_df.empty
    assert early_stop_df.empty


def test_kis_overseas_commodity_maps_ovrs_nmix_fields_without_output1_broadcast() -> None:
    # 준비 (Arrange) — kis_overseas_commodity 실측 계약(output2 전용 ovrs_nmix_*) 및 output1 오염 감시값
    policy = SchemaPolicyConfig(
        provider="KIS",
        payload_type="dict",
        explode_targets=["output2"],
        columns={
            "stck_bsop_date": {"name": "trade_date", "type": "date"},
            "ovrs_nmix_prpr": {"name": "close", "type": "float32"},
            "ovrs_nmix_oprc": {"name": "open", "type": "float32"},
            "ovrs_nmix_hgpr": {"name": "high", "type": "float32"},
            "ovrs_nmix_lwpr": {"name": "low", "type": "float32"},
            "acml_vol": {"name": "volume", "type": "float64"},
        },
    )
    payload = [
        {
            "rt_cd": "0",
            "output1": {
                "ovrs_nmix_prpr": "9999.99",
                "ovrs_prod_oprc": "8888.88",
                "futs_prdy_oprc": "7777.77",
            },
            "output2": [
                {},
                {
                    "stck_bsop_date": "20260514",
                    "ovrs_nmix_oprc": "2340.5",
                    "ovrs_nmix_hgpr": "2360.0",
                    "ovrs_nmix_lwpr": "2335.0",
                    "ovrs_nmix_prpr": "2355.25",
                    "acml_vol": "123456.0",
                },
                {
                    "stck_bsop_date": "20260515",
                    "ovrs_nmix_oprc": "2356.0",
                    "ovrs_nmix_hgpr": "2375.5",
                    "ovrs_nmix_lwpr": "2350.0",
                    "ovrs_nmix_prpr": "2370.0",
                    "acml_vol": "234567.0",
                },
            ],
        }
    ]

    # 실행 (Act)
    result_df = KISTransformer(policy=policy).transform(payload)

    # 검증 (Assert) — ovrs_nmix_* 정확 매핑 및 output1 비브로드캐스트 보장
    assert list(result_df.columns) == ["trade_date", "close", "open", "high", "low", "volume"]
    pd.testing.assert_series_equal(
        result_df["trade_date"],
        pd.Series(
            [pd.Timestamp("2026-05-14"), pd.Timestamp("2026-05-15")],
            name="trade_date",
            dtype="datetime64[ns]",
        ),
    )
    np.testing.assert_allclose(result_df["open"].to_numpy(), [2340.5, 2356.0], rtol=1e-5)
    np.testing.assert_allclose(result_df["high"].to_numpy(), [2360.0, 2375.5], rtol=1e-5)
    np.testing.assert_allclose(result_df["low"].to_numpy(), [2335.0, 2350.0], rtol=1e-5)
    np.testing.assert_allclose(result_df["close"].to_numpy(), [2355.25, 2370.0], rtol=1e-5)
    np.testing.assert_allclose(result_df["volume"].to_numpy(), [123456.0, 234567.0], rtol=1e-12)
    assert not np.isclose(result_df["close"].to_numpy(), 9999.99).any()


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
    # 준비 (Arrange) — ECOS 기간 종료일(Period End: S1/S2/Q1/Q4/M/YYYY), 순수 월별 윤년, JSON/리터럴 중첩 문자열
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
                        {"TIME": "2026Q2", "DATA_VALUE": "3.5"},
                        {"TIME": "2026Q3", "DATA_VALUE": "3.7"},
                        {"TIME": "2026Q4", "DATA_VALUE": "4.0"},
                        {"TIME": "202605", "DATA_VALUE": "5.0"},
                        {"TIME": "2026.0", "DATA_VALUE": "6.0"},
                    ]
                }
            }
        ]
    )
    monthly_only_df = ecos_tr.transform(
        [
            {
                "StatisticSearch": '{"row": [{"TIME": "202402", "DATA_VALUE": "1.0"}, '
                '{"TIME": "202502", "DATA_VALUE": "2.0"}, {"TIME": "202604", "DATA_VALUE": "3.0"}]}'
            }
        ]
    )
    literal_nested_df = ecos_tr.transform(
        [{"StatisticSearch": "{'row': [{'TIME': '20260514', 'DATA_VALUE': '7.5'}]}"}]
    )
    non_dict_intermediate_df = ecos_tr.transform([{"StatisticSearch": "plain-text"}])
    ecos_empty_df = ecos_tr.transform([{"StatisticSearch": {"row": []}}])
    fred_df = SchemaTransformer(fred_policy).transform(
        [{"observations": [{"date": "2026-05-14", "value": "4.25"}]}]
    )

    # 검증 (Assert) — 기간 종료일(Period End) 계약 및 순수 월별 윤년 말일 확인
    expected_dates = pd.Series(
        [
            pd.Timestamp("2026-06-30"),
            pd.Timestamp("2026-12-31"),
            pd.Timestamp("2026-03-31"),
            pd.Timestamp("2026-06-30"),
            pd.Timestamp("2026-09-30"),
            pd.Timestamp("2026-12-31"),
            pd.Timestamp("2026-05-31"),
            pd.Timestamp("2026-12-31"),
        ],
        name="trade_date",
        dtype="datetime64[ns]",
    )
    expected_monthly = pd.Series(
        [
            pd.Timestamp("2024-02-29"),
            pd.Timestamp("2025-02-28"),
            pd.Timestamp("2026-04-30"),
        ],
        name="trade_date",
        dtype="datetime64[ns]",
    )
    pd.testing.assert_series_equal(mixed_df["trade_date"], expected_dates)
    pd.testing.assert_series_equal(monthly_only_df["trade_date"], expected_monthly)
    assert literal_nested_df["trade_date"].iloc[0] == pd.Timestamp("2026-05-14")
    assert non_dict_intermediate_df.empty
    assert ecos_empty_df.empty
    assert fred_df["value"].iloc[0] == pytest.approx(4.25, rel=1e-5)


def test_schema_transformer_preserves_datetime_intraday_empty_tz_aware_and_strict_casts() -> None:
    # 준비 (Arrange) — datetime 일중 시각 보존(KST 변환+naive 드리프트 차단), 빈 tz-aware, 정수/불리언 경계
    policy = SchemaPolicyConfig(
        provider="UPBIT",
        payload_type="list",
        explode_targets=[],
        columns={
            "dt": {"name": "trade_date", "type": "date"},
            "ts": {"name": "event_time", "type": "datetime"},
            "i32": {"name": "small_int", "type": "int32"},
            "i64": {"name": "big_int", "type": "int64"},
            "flag": {"name": "flag", "type": "bool"},
        },
    )
    transformer = SchemaTransformer(policy)
    intraday_df = pd.DataFrame(
        {
            "dt": ["2026-05-14T15:30:15Z", "2026-05-14 09:45:00", "2026-05-15 11:00:00", "2026-05-16 12:00:00"],
            "ts": ["2026-05-14T15:30:15Z", "2026-05-14 09:45:00", "2026-05-15 11:00:00", "2026-05-16 12:00:00"],
            "i32": pd.Series([10, 20, 30, 40], dtype="int64"),
            "i64": [str(2**53 + 1), None, "100", "200"],
            "flag": [True, 0, 1, None],
        }
    )
    empty_tz_df = pd.DataFrame(
        {
            "dt": pd.Series([], dtype="datetime64[ns, UTC]"),
            "ts": pd.Series([], dtype="datetime64[ns, UTC]"),
            "i32": pd.Series([], dtype="object"),
            "i64": pd.Series([], dtype="object"),
            "flag": pd.Series([], dtype="bool"),
        }
    )
    non_empty_tz_df = pd.DataFrame(
        {
            "dt": pd.to_datetime(["2026-05-14T15:30:15Z", "2026-05-14T00:15:00Z"]),
            "ts": pd.to_datetime(["2026-05-14T15:30:15Z", "2026-05-14T00:15:00Z"]),
        }
    )

    # 실행 (Act)
    out_intraday = transformer.transform(intraday_df)
    out_empty_tz = transformer.transform(empty_tz_df)
    out_non_empty_tz = transformer.transform(non_empty_tz_df)
    out_all_null_int = transformer.transform(
        [{"dt": "20260514", "ts": "2026-05-14 09:00:00", "i32": None, "i64": None, "flag": ""}]
    )

    # 검증 (Assert) — 일중 시각 보존·KST 자정 전환·빈 tz-aware 무오류·정수/불리언 경계 차단
    pd.testing.assert_series_equal(
        out_intraday["trade_date"],
        pd.Series(
            [
                pd.Timestamp("2026-05-15"),
                pd.Timestamp("2026-05-14"),
                pd.Timestamp("2026-05-15"),
                pd.Timestamp("2026-05-16"),
            ],
            dtype="datetime64[ns]",
            name="trade_date",
        ),
    )
    pd.testing.assert_series_equal(
        out_intraday["event_time"],
        pd.Series(
            [
                pd.Timestamp("2026-05-15 00:30:15"),
                pd.Timestamp("2026-05-14 09:45:00"),
                pd.Timestamp("2026-05-15 11:00:00"),
                pd.Timestamp("2026-05-16 12:00:00"),
            ],
            dtype="datetime64[ns]",
            name="event_time",
        ),
    )
    assert out_intraday["small_int"].tolist() == [10, 20, 30, 40]
    assert int(out_intraday["big_int"].iloc[0]) == 2**53 + 1
    assert pd.isna(out_intraday["big_int"].iloc[1])
    assert out_intraday["flag"].iloc[:3].tolist() == [True, False, True]
    assert pd.isna(out_intraday["flag"].iloc[3])

    assert out_empty_tz.empty
    assert out_empty_tz["trade_date"].dtype == "datetime64[ns]"
    assert out_empty_tz["event_time"].dtype == "datetime64[ns]"
    pd.testing.assert_series_equal(
        out_non_empty_tz["trade_date"],
        pd.Series(
            [pd.Timestamp("2026-05-15"), pd.Timestamp("2026-05-14")],
            dtype="datetime64[ns]",
            name="trade_date",
        ),
    )
    pd.testing.assert_series_equal(
        out_non_empty_tz["event_time"],
        pd.Series(
            [pd.Timestamp("2026-05-15 00:30:15"), pd.Timestamp("2026-05-14 09:15:00")],
            dtype="datetime64[ns]",
            name="event_time",
        ),
    )
    assert pd.isna(out_all_null_int["small_int"].iloc[0])
    assert pd.isna(out_all_null_int["flag"].iloc[0])

    # 추가 경계 Fail-Fast: 비지원 입력 타입, 정수 dtype int32 오버플로우, Inf int64, 2^53 이상 소수부, 비정상 bool 수치
    with pytest.raises(TransformerError, match="지원하지 않는 입력 타입"):
        transformer.transform("not-a-dataframe-or-list")  # type: ignore[arg-type]
    with pytest.raises(TransformerError, match="허용 범위"):
        transformer.transform(
            pd.DataFrame({"dt": ["20260514"], "ts": ["2026-05-14"], "i32": pd.Series([2**31], dtype="int64")})
        )
    with pytest.raises(TransformerError, match="허용 범위"):
        transformer.transform([{"dt": "20260514", "ts": "2026-05-14", "i32": str(2**31)}])
    with pytest.raises(TransformerError, match="무한대"):
        transformer.transform([{"dt": "20260514", "ts": "2026-05-14", "i64": float("inf")}])
    with pytest.raises(TransformerError, match="소수부"):
        transformer.transform([{"dt": "20260514", "ts": "2026-05-14", "i64": "9007199254740993.5"}])
    with pytest.raises(TransformerError, match="불리언"):
        transformer.transform([{"dt": "20260514", "ts": "2026-05-14", "flag": 2}])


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
