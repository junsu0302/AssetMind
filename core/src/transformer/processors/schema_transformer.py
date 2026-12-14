"""스키마 정책(SchemaPolicyConfig) 기반으로 원천 응답을 Silver DataFrame으로 정규화하는 범용 변환기."""

import ast
import json
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
import pandas as pd

from src.common.dates import (
    normalize_datetime_series,
    resolve_period_end_dates,
)
from src.common.decorators.log_decorator import log_decorator
from src.common.log import LogManager
from src.config.schemas.pipeline import SchemaPolicyConfig
from src.exceptions import AriaError, TransformerError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
_MONTHLY_DATE_PATTERN: str = r"^\d{6}$"  # 6자리 월별 날짜(YYYYMM) 판별 정규식
_DATE_NORMALIZATION_PATTERNS: tuple[tuple[str, str], ...] = (  # 원천 날짜 포맷 → 기간 종료일 기준 표준 ISO 문자열 치환 테이블
    (r"^(\d{4})(\d{2})(\d{2})$", r"\1-\2-\3"),  # 8자리 일별 (YYYYMMDD)
    (r"^(\d{4})(\d{2})$", r"\1-\2-01"),  # 6자리 월별 (YYYYMM, 임시 1일 파싱 후 윤년 포함 말일 보정)
    (r"(?i)^(\d{4})S1$", r"\1-06-30"),  # 반기 상반기 종료일 (YYYYS1)
    (r"(?i)^(\d{4})S2$", r"\1-12-31"),  # 반기 하반기 종료일 (YYYYS2)
    (r"(?i)^(\d{4})Q1$", r"\1-03-31"),  # 분기 1분기 종료일 (YYYYQ1)
    (r"(?i)^(\d{4})Q2$", r"\1-06-30"),  # 분기 2분기 종료일 (YYYYQ2)
    (r"(?i)^(\d{4})Q3$", r"\1-09-30"),  # 분기 3분기 종료일 (YYYYQ3)
    (r"(?i)^(\d{4})Q4$", r"\1-12-31"),  # 분기 4분기 종료일 (YYYYQ4)
    (r"^(\d{4})$", r"\1-12-31"),  # 4자리 연간 종료일 (YYYY)
)


# ==============================================================================
# Public API Classes
# ==============================================================================
class SchemaTransformer:
    """선언적 SchemaPolicyConfig만으로 중첩 평탄화·스키마 강제화를 수행하는 범용 변환기.

    평면 JSON(UPBIT), 단일 배열(FRED), 점-경로 중첩 배열(ECOS ``StatisticSearch.row``)을
    단일 구현으로 처리하며, 특수 평탄화가 필요한 공급자(KIS)는 ``_apply_transform`` 훅을
    오버라이드해 확장한다.

    Attributes:
        policy (SchemaPolicyConfig): 주입받은 Silver 스키마 계약 설정.
        logger (logging.Logger): 구현체별 격리된 로거 인스턴스.
    """

    def __init__(self, policy: SchemaPolicyConfig) -> None:
        """SchemaTransformer 인스턴스를 초기화한다.

        Args:
            policy (SchemaPolicyConfig): Silver 정규화 스키마 정책.
        """
        # 1. 스키마 정책 바인딩 및 로거 초기화
        self.policy = policy
        self.logger = LogManager.get_logger(self.__class__.__name__)

    @log_decorator()
    def transform(self, data: pd.DataFrame | list[Any]) -> pd.DataFrame:
        """입력 변환, 사전 검증, 평탄화, 스키마 강제화를 순차 실행한다.

        Args:
            data (pd.DataFrame | list[Any]): 변환할 원천 레코드 목록 또는 DataFrame.

        Returns:
            pd.DataFrame: 정규화가 완료된 Silver DataFrame.

        Raises:
            TransformerError: 입력 타입 오류, 무결성 검증 실패 또는 변환 중 런타임 오류 시.
        """
        # 1. 입력 정규화 → 무결성 검증 → 구조 평탄화 → 스키마 강제화 순차 실행
        transformer_name = self.__class__.__name__
        try:
            df_data = _coerce_input_dataframe(data, self.policy.payload_type, transformer_name)
            self._validate(df_data)
            transformed_data = self._apply_transform(df_data)
            return self._enforce_schema(transformed_data)
        except AriaError:
            raise
        except Exception as exc:
            self.logger.exception(f"[{transformer_name}] 변환 로직 수행 중 예기치 않은 오류 발생")
            raise TransformerError(
                message=f"[{transformer_name}] 변환 로직 수행 중 예기치 않은 네이티브 오류 발생",
                details={"transformer": transformer_name, "raw_error": str(exc)},
                original_exception=exc,
                should_retry=False,
            ) from exc

    def _validate(self, data: pd.DataFrame) -> None:
        """변환 전 정책의 각 explode_targets 최상위 루트 컬럼이 입력에 존재하는지 검증한다."""
        # 1. 점-경로 타겟의 최상위 루트 컬럼 누락 시 즉시 예외 발생
        for target in self.policy.explode_targets:
            root_col = target.split(".", 1)[0]
            if root_col not in data.columns:
                raise TransformerError(
                    message=(
                        f"[{self.__class__.__name__}] 무결성 오류: "
                        f"평탄화 대상 컬럼 '{root_col}' (target='{target}')이(가) 데이터에 존재하지 않습니다."
                    ),
                    should_retry=False,
                )

    def _apply_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """정책의 explode_targets 점-경로를 순회하며 중첩 배열을 행·열로 평탄화한다."""
        # 1. 평탄화 대상이 없는 평면 페이로드(UPBIT 등)는 즉시 반환
        if not self.policy.explode_targets:
            return data

        # 2. 각 점-경로 타겟을 루트 컬럼과 중첩 키로 분해해 순차 평탄화
        df = data
        for target in self.policy.explode_targets:
            if df.empty:
                return df
            root_col, *nested_keys = target.split(".")
            if root_col in df.columns:
                df = self._explode_path_target(df, root_col, nested_keys)
        return df

    def _enforce_schema(self, data: pd.DataFrame) -> pd.DataFrame:
        """SchemaPolicyConfig.columns 계약에 따라 컬럼명 치환, 필터링, 타입 캐스팅을 수행한다."""
        # 1. 입력 중복 컬럼을 먼저 정리한 뒤 계약된 원천 컬럼만 선별해 표준 컬럼명으로 치환
        deduped = data.loc[:, ~data.columns.duplicated(keep="last")]
        rename_map: dict[str, str] = {}
        type_map: dict[str, str] = {}
        source_columns: list[str] = []
        for orig_col, col_spec in self.policy.columns.items():
            if orig_col in deduped.columns:
                source_columns.append(orig_col)
                rename_map[orig_col] = col_spec.name
                type_map[col_spec.name] = col_spec.type

        df = deduped[source_columns].rename(columns=rename_map).copy()
        policy_targets = {spec.name for spec in self.policy.columns.values()}
        if not deduped.empty and "trade_date" in policy_targets and "trade_date" not in df.columns:
            raise TransformerError(
                message=(
                    f"[{self.__class__.__name__}] 비공백 응답에 필수 기준 날짜 컬럼('trade_date')이 "
                    f"누락되었습니다 (수신 컬럼: {list(deduped.columns)})."
                ),
                details={"missing_column": "trade_date"},
                should_retry=False,
            )

        # 2. 계약된 목표 타입으로 벡터화 캐스팅 (date/datetime/float/int/bool 전용 계약 준수)
        for col, dtype in type_map.items():
            try:
                if dtype == "date":
                    df[col] = self._cast_datetime_vectorized(df[col]).dt.normalize()
                elif dtype == "datetime":
                    df[col] = self._cast_datetime_vectorized(df[col])
                elif dtype in ("float32", "float64"):
                    df[col] = _cast_float_vectorized(df[col], dtype)
                elif dtype in ("int32", "int64"):
                    df[col] = _cast_int_vectorized(df[col], dtype)
                elif dtype == "bool":
                    df[col] = _cast_bool_vectorized(df[col])
                else:
                    df[col] = df[col].astype(dtype)
            except Exception as exc:
                raise TransformerError(
                    message=f"[{self.__class__.__name__}] 스키마 타입 변환 실패 ({col} -> {dtype}): {exc}",
                    details={"column": col, "target_dtype": dtype},
                    original_exception=exc,
                    should_retry=False,
                ) from exc

        return df

    def _cast_datetime_vectorized(self, series: pd.Series) -> pd.Series:
        """다양한 API 날짜 문자열(일·월·분기·반기·연간·ISO)을 KST 기준 tz-naive datetime64[ns]로 변환한다."""
        # 1. 빈 시리즈(tz-aware 포함) 및 기존 datetime64 시리즈는 공용 KST 정규화기에 즉시 위임
        if series.empty or pd.api.types.is_datetime64_any_dtype(series.dtype):
            return normalize_datetime_series(series)

        # 2. float 승격 4/6/8자리 날짜("2026.0", "202601.0", "20260101.0")의 소수점 제거
        clean_series = (
            series.astype("string")
            .str.strip()
            .str.replace(r"^(\d{4}|\d{6}|\d{8})\.0+$", r"\1", regex=True)
        )
        non_null = clean_series.dropna()

        # 3. 일별(8자리)·월별(6자리, 기간 종료일) 단일 포맷 고속 파싱
        if not non_null.empty and non_null.str.match(r"^\d{8}$").all():
            return pd.to_datetime(clean_series, format="%Y%m%d", errors="coerce").dt.as_unit("ns")
        if not non_null.empty and non_null.str.match(_MONTHLY_DATE_PATTERN).all():
            parsed_monthly = pd.to_datetime(clean_series, format="%Y%m", errors="coerce")
            return resolve_period_end_dates(parsed_monthly, "M")

        # 4. 반기·분기·연간·월별·혼합 포맷 치환 후 공용 KST 정규화기에 위임하고 월별(YYYYMM) 행만 말일 보정
        monthly_mask = clean_series.str.match(_MONTHLY_DATE_PATTERN, na=False)
        normalized_series = clean_series
        for pattern, replacement in _DATE_NORMALIZATION_PATTERNS:
            normalized_series = normalized_series.str.replace(pattern, replacement, regex=True)

        result = normalize_datetime_series(normalized_series)
        if monthly_mask.any():
            result = result.copy()
            result.loc[monthly_mask] = resolve_period_end_dates(
                result.loc[monthly_mask], "M"
            ).to_numpy()
        return result

    @staticmethod
    def _parse_nested_value(val: Any) -> Any:
        """문자열화된 JSON 또는 파이썬 리터럴을 dict/list 객체로 안전 역직렬화한다."""
        # 1. 공용 중첩 값 역직렬화 헬퍼 위임
        return _parse_nested_value(val)

    @classmethod
    def _explode_path_target(
        cls,
        df: pd.DataFrame,
        root_col: str,
        nested_keys: list[str],
    ) -> pd.DataFrame:
        """점-경로 타겟에서 레코드 배열을 추출·전개하고 빈 행 제거 후 dict 컬럼을 가로 결합한다."""
        # 1. 점-경로 순회로 list 추출 후 explode().dropna() 순서로 빈 배열의 NaN 잔존 원천 차단
        work = df.copy()
        work[root_col] = work[root_col].apply(lambda val: _extract_path_rows(val, nested_keys))
        work = work.explode(root_col).dropna(subset=[root_col]).reset_index(drop=True)

        # 2. 유효 레코드가 있으면 dict 검증·평탄화 결합, 비어 있으면 루트 컬럼 제거 후 0행 반환
        if not work.empty:
            return cls._normalize_and_concat_dicts(work, root_col)
        return work.drop(columns=[root_col])

    @classmethod
    def _normalize_and_concat_dicts(cls, work: pd.DataFrame, target: int | str) -> pd.DataFrame:
        """대상 컬럼의 dict 원소 무결성을 검증한 뒤 json_normalize로 평탄화해 가로 결합한다."""
        # 1. 비-dict 원소 차단 후 평탄화 및 중복 컬럼 정리 결합
        records = work[target].tolist()
        if not all(isinstance(rec, dict) for rec in records):
            bad_types = sorted({type(rec).__name__ for rec in records if not isinstance(rec, dict)})
            raise TransformerError(
                message=(
                    f"[{cls.__name__}] 평탄화 대상 '{target}' 내부에 dict가 아닌 원소가 포함되어 있습니다 "
                    f"(Types: {bad_types})."
                ),
                should_retry=False,
            )
        exploded_df = pd.json_normalize(records)
        base = work.drop(columns=[target])
        overlap_cols = [col for col in exploded_df.columns if col in base.columns]
        if overlap_cols:
            base = base.drop(columns=overlap_cols)
        return pd.concat([base, exploded_df], axis=1)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _coerce_input_dataframe(
    data: pd.DataFrame | list[Any],
    payload_type: str,
    transformer_name: str,
) -> pd.DataFrame:
    """리스트 또는 DataFrame 입력을 표준 DataFrame으로 정규화한다."""
    # 1. DataFrame은 원본 보호를 위해 복사본 반환
    if isinstance(data, pd.DataFrame):
        return data.copy()

    # 2. 리스트 입력 시 최상위 배열(list) 중첩 청크 평탄화 처리
    if isinstance(data, list):
        if payload_type == "list":
            flattened: list[Any] = []
            for item in data:
                if isinstance(item, list):
                    flattened.extend(item)
                else:
                    flattened.append(item)
            return pd.DataFrame(flattened)
        return pd.DataFrame(data)

    raise TransformerError(
        message=f"[{transformer_name}] 지원하지 않는 입력 타입입니다. (Type: {type(data)})",
        should_retry=False,
    )


def _parse_nested_value(val: Any) -> Any:
    """JSON 문자열 또는 파이썬 리터럴 문자열을 dict/list 객체로 안전 역직렬화한다."""
    # 1. 문자열이 아니면 원본 그대로 반환
    if not isinstance(val, str):
        return val

    # 2. 표준 JSON(null/true/false 포함) 우선 파싱 후 파이썬 리터럴 폴백
    stripped = val.strip()
    if not stripped:
        return val
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(stripped)
        except (ValueError, SyntaxError, TypeError):
            return val


def _extract_path_rows(val: Any, nested_keys: list[str]) -> list[Any]:
    """셀 값을 역직렬화하고 중첩 키 경로를 순회해 최종 레코드 리스트를 추출한다."""
    # 1. 최상위 값 파싱 후 중첩 dict 키 체인 순회
    current = _parse_nested_value(val)
    for key in nested_keys:
        if not isinstance(current, dict):
            return []
        current = _parse_nested_value(current.get(key))

    # 2. 최종 값이 list인 경우에만 반환 (None/{}/키 누락/스칼라는 빈 리스트로 정규화)
    return current if isinstance(current, list) else []


def _cast_float_vectorized(series: pd.Series, dtype: str) -> pd.Series:
    """수치 시리즈를 부동소수점 타입으로 캐스팅하고 원천 Inf 및 오버플로우 Inf를 차단한다."""
    # 1. 부동소수점 캐스팅 후 원천 Inf 및 float32 오버플로우 Inf를 단일 패스로 검증
    casted = pd.to_numeric(series, errors="coerce").astype(dtype)
    if np.isinf(casted.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"무한대(Inf/-Inf) 또는 '{dtype}' 오버플로우 값이 포함되어 변환할 수 없습니다.")
    return casted


def _cast_int_vectorized(series: pd.Series, dtype: str) -> pd.Series:
    """수치 시리즈를 결측 허용 정수(Int32/Int64)로 안전 변환하고 Inf·비정수·범위 초과를 차단한다."""
    bounds = np.iinfo(np.dtype(dtype))
    nullable_dtype = "Int32" if dtype == "int32" else "Int64"

    # 1. 이미 정수 dtype인 경우 float64 승격 없이 직접 정수 범위만 검증
    if pd.api.types.is_integer_dtype(series):
        if ((series < bounds.min) | (series > bounds.max)).any():
            raise ValueError(f"'{dtype}' 허용 범위를 초과하는 정수 값이 포함되어 있습니다.")
        return series.astype(nullable_dtype)

    # 2. 일반 입력 수치 변환 후 Inf 사전 차단
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError(f"무한대(Inf/-Inf) 값이 포함되어 '{dtype}'로 변환할 수 없습니다.")

    finite_vals = values[~np.isnan(values)]
    if finite_vals.size == 0:
        return numeric.astype(nullable_dtype)

    # 3. int64 정밀도 경계(|v| >= 2^53) 도달 시 Decimal 정밀 검증으로 float64 반올림 우회 차단
    if dtype == "int64" and np.any(np.abs(finite_vals) >= 2**53):
        exact_values: list[int | Any] = []
        for raw, num_val in zip(series.tolist(), values.tolist(), strict=True):
            if np.isnan(num_val):
                exact_values.append(pd.NA)
                continue
            try:
                dec = Decimal(str(raw).strip())
            except InvalidOperation as exc:
                raise ValueError(f"'{dtype}' 변환 중 정밀 수치 파싱에 실패했습니다: {raw!r}") from exc
            if dec != dec.to_integral_value():
                raise ValueError(f"소수부가 포함된 값이 있어 '{dtype}'로 손실 없이 변환할 수 없습니다.")
            int_val = int(dec)
            if int_val < bounds.min or int_val > bounds.max:
                raise ValueError(f"'{dtype}' 허용 범위를 초과하는 정수 값이 포함되어 있습니다.")
            exact_values.append(int_val)
        return pd.Series(pd.array(exact_values, dtype=nullable_dtype), index=series.index)

    # 4. IEEE 754 float64 완전 정수 구간(|v| < 2^53) 벡터화 소수부·범위 검증
    if not np.all(np.mod(finite_vals, 1.0) == 0.0):
        raise ValueError(f"소수부가 포함된 값이 있어 '{dtype}'로 손실 없이 변환할 수 없습니다.")
    if np.any((finite_vals < bounds.min) | (finite_vals > bounds.max)):
        raise ValueError(f"'{dtype}' 허용 범위를 초과하는 정수 값이 포함되어 있습니다.")
    return numeric.astype(nullable_dtype)


def _cast_bool_vectorized(series: pd.Series) -> pd.Series:
    """불리언·문자열 토큰을 결측 허용 boolean 시리즈로 엄격 변환해 'false'->True 침묵 오염을 차단한다."""
    # 1. 이미 불리언 dtype이면 nullable boolean으로 정규화 반환
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")

    # 2. 명시적 참·거짓 토큰만 허용하고 미정의 문자열은 예외로 차단
    true_tokens = {"true", "1", "yes", "y"}
    false_tokens = {"false", "0", "no", "n"}
    converted: list[Any] = []
    for raw in series.tolist():
        if pd.isna(raw):
            converted.append(pd.NA)
        elif isinstance(raw, bool):
            converted.append(raw)
        elif isinstance(raw, (int, float, np.integer, np.floating)):
            if raw == 1:
                converted.append(True)
            elif raw == 0:
                converted.append(False)
            else:
                raise ValueError(f"불리언으로 변환할 수 없는 수치 값입니다: {raw!r}")
        else:
            token = str(raw).strip().lower()
            if not token:
                converted.append(pd.NA)
            elif token in true_tokens:
                converted.append(True)
            elif token in false_tokens:
                converted.append(False)
            else:
                raise ValueError(f"불리언으로 변환할 수 없는 문자열 토큰입니다: {raw!r}")
    return pd.Series(converted, index=series.index, dtype="boolean")
