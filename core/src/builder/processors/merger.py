"""N개의 개별 DataFrame을 기준 키(merge_key)로 가로 병합해 단일 Wide Table을 생성하는 모듈."""

from logging import Logger

import pandas as pd

from src.common.decorators.log_decorator import log_decorator
from src.common.log import LogManager
from src.exceptions import (
    AriaError,
    BuilderDataMismatchError,
    BuilderError,
    cause_type_details,
)


# ==============================================================================
# Public API Functions
# ==============================================================================
@log_decorator(logger_name="build_wide_table")
def build_wide_table(
    dfs: list[pd.DataFrame],
    job_ids: list[str],
    merge_key: str,
) -> pd.DataFrame:
    """다수의 DataFrame을 기준 키(merge_key)로 고속 가로 병합해 단일 Wide Table을 생성한다.

    Args:
        dfs (list[pd.DataFrame]): 병합할 대상 데이터프레임 리스트.
        job_ids (list[str]): 각 데이터프레임에 대응하는 고유 식별자 리스트 (컬럼 접두사용).
        merge_key (str): 병합 기준 컬럼명 (예: 'trade_date').

    Returns:
        pd.DataFrame: merge_key 기준으로 정렬·병합된 단일 Wide DataFrame.

    Raises:
        BuilderError: merge_key가 비어 있거나 컬럼 충돌·예기치 않은 병합 오류가 발생한 경우.
        BuilderDataMismatchError: dfs와 job_ids의 길이가 불일치할 경우.
    """
    logger = LogManager.get_logger("build_wide_table")

    try:
        # 1. merge_key 및 입력 리스트 정합성 검증 (Fail-Fast)
        normalized_key = (merge_key or "").strip()
        if not normalized_key:
            raise BuilderError(
                message="유효하지 않은 merge_key입니다 (비공백 문자열 필요).",
                should_retry=False,
            )

        if len(dfs) != len(job_ids):
            raise BuilderDataMismatchError(
                message=f"데이터프레임 개수({len(dfs)})와 Job ID 개수({len(job_ids)})가 일치하지 않습니다.",
                df_count=len(dfs),
                job_count=len(job_ids),
            )

        if not dfs:
            logger.warning("병합 결과가 비어 있습니다. 빈 데이터프레임을 반환합니다.")
            return pd.DataFrame()

        # 2. 조인 키 정제·인덱스 승격 및 단일 {job_id}_{col} 컬럼 네임스페이스 격리
        indexed_dfs = _prepare_indexed_frames(dfs, job_ids, normalized_key, logger)
        if not indexed_dfs:
            logger.warning("병합 결과가 비어 있습니다. 빈 데이터프레임을 반환합니다.")
            return pd.DataFrame()

        # 3. 병합 대상 간 merge_key 인덱스 dtype 호환성 사전 검증
        _validate_merge_index_dtypes(indexed_dfs, normalized_key)

        # 4. 벡터화 1-Shot 가로 병합(Outer Concat) 및 중복 컬럼 충돌 차단
        wide_df = pd.concat(indexed_dfs, axis=1)
        if wide_df.columns.has_duplicates:
            dup_cols = sorted(set(wide_df.columns[wide_df.columns.duplicated()].tolist()))
            raise BuilderError(
                message=f"와이드 테이블 병합 중 중복 컬럼명이 감지되었습니다: {dup_cols}",
                details={"duplicate_columns": dup_cols},
                should_retry=False,
            )

        # 5. 메모리 단편화 해소 후 인덱스 정렬·merge_key 복원 및 요약 리포트 로깅
        wide_df = wide_df.copy().sort_index()
        wide_df.index.name = normalized_key
        result_df = wide_df.reset_index()

        if result_df.empty:
            logger.warning("병합 결과가 비어 있습니다. 빈 데이터프레임을 반환합니다.")
        else:
            logger.info(
                f"[Builder 요약 리포트] 총 {len(job_ids)}개 지표 병합 완료: "
                f"{result_df.shape[0]} Rows x {result_df.shape[1]} Cols (Key: {normalized_key})"
            )
        return result_df

    except AriaError:
        raise
    except Exception as exc:
        raise BuilderError(
            message=f"병합 연산 중 예기치 않은 오류 발생: {exc}",
            details=cause_type_details(exc),
            original_exception=exc,
            should_retry=False,
        ) from exc


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _prepare_indexed_frames(
    dfs: list[pd.DataFrame],
    job_ids: list[str],
    merge_key: str,
    logger: Logger,
) -> list[pd.DataFrame]:
    """각 소스 프레임의 결측·중복 조인 키를 정리하고 컬럼에 job_id 접두사를 부여한다."""
    # 1. 유효 프레임만 선별해 조인 키 정제·인덱스 승격 및 네임스페이스 격리 수행
    indexed_dfs: list[pd.DataFrame] = []
    for df, job_id in zip(dfs, job_ids, strict=True):
        if df.empty or merge_key not in df.columns:
            continue

        non_null_df = df.dropna(subset=[merge_key])
        dup_count = int(non_null_df.duplicated(subset=[merge_key]).sum())
        if dup_count > 0:
            logger.warning(
                f"[build_wide_table] job_id='{job_id}'의 '{merge_key}' 컬럼에서 "
                f"중복 키 {dup_count}건이 감지되어 마지막 레코드 기준으로 병합합니다."
            )
        clean_df = non_null_df.drop_duplicates(subset=[merge_key], keep="last")
        if clean_df.empty:
            continue

        df_indexed = clean_df.set_index(merge_key)
        if df_indexed.columns.empty:
            continue

        rename_map = {col: f"{job_id}_{col}" for col in df_indexed.columns}
        indexed_dfs.append(df_indexed.rename(columns=rename_map))
    return indexed_dfs


def _validate_merge_index_dtypes(indexed_dfs: list[pd.DataFrame], merge_key: str) -> None:
    """병합 대상 DataFrame들의 인덱스 dtype 카테고리(datetime vs 비-datetime, tz 유무) 일치를 검증한다."""
    # 1. 인덱스 dtype 카테고리를 수집해 이종 타입 혼재 여부 검사
    categories: set[str] = set()
    for frame in indexed_dfs:
        idx = frame.index
        if pd.api.types.is_datetime64_any_dtype(idx):
            tz_tag = "tz_aware" if getattr(idx, "tz", None) is not None else "tz_naive"
            categories.add(f"datetime_{tz_tag}")
        elif pd.api.types.is_numeric_dtype(idx):
            categories.add("numeric")
        else:
            categories.add("object_or_string")

    if len(categories) > 1:
        raise BuilderError(
            message=f"병합 기준 키('{merge_key}')의 인덱스 dtype이 소스 간 불일치합니다: {sorted(categories)}",
            details={"merge_key": merge_key, "index_categories": sorted(categories)},
            should_retry=False,
        )
