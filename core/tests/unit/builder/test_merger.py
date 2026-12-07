"""src.builder.processors.merger(build_wide_table) 순수 코어 불변식 단위 테스트."""

import pandas as pd
import pytest

from src.builder.processors.merger import build_wide_table
from src.exceptions import BuilderDataMismatchError, BuilderError


def test_build_wide_table_outer_joins_deduplicates_keep_last_and_preserves_inputs() -> None:
    # 준비 (Arrange) — 동일 job 내 중복 trade_date(keep='last' M:N 폭증 방지) 및 비대칭 거래일
    df_a = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-14"]),
            "close": [100.0, 105.0, 110.0],
        }
    )
    df_b = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-14", "2026-05-12"]),
            "rate": [3.5, 3.25],
        }
    )
    snap_a = df_a.copy(deep=True)
    snap_b = df_b.copy(deep=True)

    # 실행 (Act)
    merged = build_wide_table([df_a, df_b], ["kospi", "bok_rate"], merge_key="trade_date")

    # 검증 (Assert) — M:N 폭증 없음(정확히 3행), 오름차순 정렬, keep='last'(110.0), 원본 비변경
    expected = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-05-12", "2026-05-13", "2026-05-14"]),
            "kospi_close": [float("nan"), 100.0, 110.0],
            "bok_rate_rate": [3.25, float("nan"), 3.5],
        }
    )
    pd.testing.assert_frame_equal(merged, expected)
    pd.testing.assert_frame_equal(df_a, snap_a)
    pd.testing.assert_frame_equal(df_b, snap_b)


def test_build_wide_table_fails_fast_on_length_mismatch_even_when_one_side_empty() -> None:
    # 준비 (Arrange) — 한쪽만 빈 불일치 (1 vs 0), (0 vs 1) 및 양쪽 빈 (0 vs 0)
    one_df = pd.DataFrame({"trade_date": pd.to_datetime(["2026-05-14"]), "close": [100.0]})

    # 실행 (Act)
    both_empty = build_wide_table([], [], merge_key="trade_date")
    with pytest.raises(BuilderDataMismatchError):
        build_wide_table([one_df], [], merge_key="trade_date")
    with pytest.raises(BuilderDataMismatchError):
        build_wide_table([], ["kospi"], merge_key="trade_date")
    with pytest.raises(BuilderError):
        build_wide_table([one_df], ["kospi"], merge_key="   ")

    # 검증 (Assert)
    assert both_empty.empty


def test_build_wide_table_rejects_heterogeneous_index_tz_and_column_collisions() -> None:
    # 준비 (Arrange) — tz-naive vs tz-aware 혼재 및 접두사 결합 후 컬럼명 충돌(a_b_c == a + b_c)
    df_naive = pd.DataFrame({"trade_date": pd.to_datetime(["2026-05-14"]), "val": [1.0]})
    df_aware = pd.DataFrame(
        {"trade_date": pd.to_datetime(["2026-05-14"]).tz_localize("UTC"), "val": [2.0]}
    )
    df_coll_1 = pd.DataFrame({"trade_date": pd.to_datetime(["2026-05-14"]), "b_c": [1.0]})
    df_coll_2 = pd.DataFrame({"trade_date": pd.to_datetime(["2026-05-14"]), "c": [2.0]})

    # 실행 (Act)
    with pytest.raises(BuilderError) as exc_tz:
        build_wide_table([df_naive, df_aware], ["j1", "j2"], merge_key="trade_date")
    with pytest.raises(BuilderError) as exc_col:
        build_wide_table([df_coll_1, df_coll_2], ["a", "a_b"], merge_key="trade_date")

    # 검증 (Assert) — 타임존 불일치 및 컬럼 네임스페이스 충돌 모두 Fail-Fast(should_retry=False) 차단
    assert exc_tz.value.should_retry is False
    assert exc_col.value.should_retry is False
