"""Silver·Gold 정형 데이터프레임(TransformedDTO)을 S3 Parquet으로 적재·월별 Upsert하는 로더 모듈."""

import datetime
import io
import math
import numbers
import threading
from collections.abc import Sequence
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from src.common.dates import normalize_datetime_series, normalize_trade_date_series
from src.common.dtos import ExtractedDTO, TransformedDTO
from src.common.s3 import (
    IOPolicyProtocol,
    S3CredentialsProtocol,
    build_s3fs_storage_options,
    create_boto3_s3_client,
    normalize_s3_prefix,
)
from src.exceptions import (
    ConfigErrorCode,
    ConfigurationError,
    LoaderError,
    LoaderValidationError,
)
from src.loader.providers.abstract_loader import AbstractLoader

# ==============================================================================
# Constants & Configuration
# ==============================================================================
WRITE_MODE_UPSERT_MONTHLY: str = "upsert_monthly"  # 월별 Parquet Atomic PUT Upsert 모드
MONTHLY_PARQUET_FILENAME: str = "data.parquet"  # 월별 파티션 기본 Parquet 파일명
PARQUET_FILE_EXT: str = ".parquet"  # 허용된 Parquet 파일 확장자


# ==============================================================================
# Public API Classes
# ==============================================================================
class S3ParquetLoader(AbstractLoader):
    """Silver·Gold 데이터프레임을 PyArrow 기반으로 S3에 적재하거나 월별 Atomic PUT Upsert하는 로더.

    Attributes:
        _bucket_name (str): 대상 S3 버킷명.
        _region (str): AWS 리전명.
        _prefix (str): S3 최상위 경로 접두사.
        _partition_cols (list[str]): Hive 파티셔닝 컬럼 목록.
        _compression (str | None): Parquet 압축 코덱 (예: "snappy", "zstd", None).
        _s3_settings (S3CredentialsProtocol): S3/MinIO 자격증명 및 엔드포인트 설정.
        _io_policy (IOPolicyProtocol | None): S3 I/O 타임아웃·재시도 정책.
    """

    def __init__(
        self,
        bucket_name: str,
        region: str,
        prefix: str,
        s3_settings: S3CredentialsProtocol,
        partition_cols: Sequence[str] | None = None,
        compression: str | None = "snappy",
        io_policy: IOPolicyProtocol | None = None,
    ) -> None:
        """S3ParquetLoader 인스턴스를 초기화한다.

        Args:
            bucket_name (str): 데이터를 적재할 S3 버킷명.
            region (str): S3 백엔드 AWS 리전명.
            prefix (str): S3 버킷 내 최상위 접두사 경로.
            s3_settings (S3CredentialsProtocol): 주입된 S3 자격증명·엔드포인트 설정.
            partition_cols (Sequence[str] | None, optional): 파티셔닝 컬럼 목록. None이면 연/월 기본값 사용.
            compression (str | None, optional): Parquet 압축 코덱. 기본값 "snappy". None 또는 "none"이면 무압축.
            io_policy (IOPolicyProtocol | None, optional): S3 I/O 타임아웃·재시도 정책.

        Raises:
            ConfigurationError: S3 Prefix가 누락되었거나 슬래시('/')만으로 구성된 경우.
        """
        # 1. 부모 초기화 및 공용 프리픽스 정규화·검증 (Fail-Fast)
        super().__init__()
        try:
            clean_prefix = normalize_s3_prefix(prefix)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                "S3 Prefix 경로가 누락되었거나 슬래시('/')만으로 구성되어 있습니다.",
                key_name="storage.datasets.prefix",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
                original_exception=exc,
            ) from exc

        # 2. 스토리지 메타·시크릿·I/O 정책 및 스레드 안전 Boto3 클라이언트 슬롯 바인딩
        self._bucket_name = bucket_name
        self._region = region
        self._prefix = clean_prefix
        self._partition_cols = (
            list(partition_cols) if partition_cols is not None else ["year", "month"]
        )
        self._compression: str | None = None if compression in (None, "none") else compression
        self._s3_settings = s3_settings
        self._io_policy = io_policy
        self._client_lock = threading.Lock()
        self._boto3_client: Any = None

        self._logger.info(
            f"S3ParquetLoader 초기화 (Bucket: {self._bucket_name}, "
            f"Prefix: {self._prefix}, Partitioning: {self._partition_cols})"
        )

    def resolve_target_uri(self, dto: ExtractedDTO | TransformedDTO) -> str:
        """DTO가 물리적으로 적재되는 S3 대상 프리픽스 URI를 반환한다.

        Args:
            dto (ExtractedDTO | TransformedDTO): 적재 대상 TransformedDTO.

        Returns:
            str: ``s3://{bucket}/{target_prefix}`` 형식의 적재 대상 URI.
        """
        # 1. 메타데이터 서브경로 결합 후 대상 S3 URI 조립
        target_prefix = _resolve_target_prefix(self._prefix, dto.meta)
        return f"s3://{self._bucket_name}/{target_prefix}"

    def _ensure_boto3_client(self) -> Any:
        """월별 Upsert 입출력 시점에만 Boto3 S3 클라이언트를 스레드 안전하게 지연 생성한다."""
        # 1. Fast Path 확인 후 Double-Checked Locking으로 클라이언트 생성
        if self._boto3_client is not None:
            return self._boto3_client
        with self._client_lock:
            if self._boto3_client is None:
                self._boto3_client = create_boto3_s3_client(
                    self._region,
                    self._s3_settings,
                    io_policy=self._io_policy,
                )
            return self._boto3_client

    def _validate_dto(self, dto: ExtractedDTO | TransformedDTO) -> None:
        """적재 전 데이터프레임 타입·공백 여부 및 파티션 컬럼 포함·결측 여부를 검증한다."""
        # 1. DataFrame 타입·비어 있음 검증
        dto_name = dto.__class__.__name__
        df = dto.data
        if not isinstance(df, pd.DataFrame):
            raise LoaderValidationError(
                message=f"입력 데이터가 DataFrame이 아닙니다. (현재 타입: {type(df)})",
                invalid_fields=["data"],
                dto_name=dto_name,
            )
        if df.empty:
            raise LoaderValidationError(
                message="데이터프레임이 비어있어 적재를 중단합니다.",
                invalid_fields=["data"],
                dto_name=dto_name,
            )

        # 2. 필수 파티션 컬럼 존재 및 결측치(NaN/None) 유입 차단 검증
        missing_cols = [col for col in self._partition_cols if col not in df.columns]
        if missing_cols:
            raise LoaderValidationError(
                message=f"데이터프레임에 파티셔닝 필수 컬럼이 누락되었습니다: {missing_cols}",
                invalid_fields=missing_cols,
                dto_name=dto_name,
            )
        null_partition_cols = [col for col in self._partition_cols if df[col].isna().any()]
        if null_partition_cols:
            raise LoaderValidationError(
                message=f"파티셔닝 필수 컬럼에 결측치(NaN/None)가 포함되어 있습니다: {null_partition_cols}",
                invalid_fields=null_partition_cols,
                dto_name=dto_name,
            )

    def _apply_load(self, dto: ExtractedDTO | TransformedDTO) -> bool:
        """적재 모드(월별 Atomic PUT Upsert vs 일반 파티션 쓰기)에 따라 S3 Parquet 적재를 실행한다."""
        # 1. 월별 Atomic PUT Upsert 모드 분기
        meta = dto.meta if isinstance(dto.meta, dict) else {}
        if meta.get("write_mode") == WRITE_MODE_UPSERT_MONTHLY:
            return self._apply_monthly_upsert(dto.data, meta)

        # 2. 기본 PyArrow 파티션/단일 파일 적재 경로
        df: pd.DataFrame = dto.data
        target_prefix = _resolve_target_prefix(self._prefix, meta)
        base_uri = f"s3://{self._bucket_name}/{target_prefix}"
        s3_path = (
            base_uri
            if self._partition_cols or base_uri.endswith(PARQUET_FILE_EXT)
            else f"{base_uri}/{MONTHLY_PARQUET_FILENAME}"
        )
        storage_options = build_s3fs_storage_options(
            self._region,
            self._s3_settings,
            io_policy=self._io_policy,
        )

        parquet_kwargs: dict[str, Any] = {
            "path": s3_path,
            "engine": "pyarrow",
            "compression": self._compression,
            "index": False,
            "storage_options": storage_options,
        }
        if self._partition_cols:
            parquet_kwargs["partition_cols"] = self._partition_cols
            parquet_kwargs["existing_data_behavior"] = "delete_matching"

        try:
            df.to_parquet(**parquet_kwargs)
            self._logger.info(
                f"S3ParquetLoader: S3에 Parquet 파일로 성공적으로 적재되었습니다. (Path: {s3_path})"
            )
            return True
        except Exception as exc:
            self._logger.exception(
                "[S3ParquetLoader] 물리 S3 Parquet 파일 쓰기 중 네이티브 I/O 에러 발생"
            )
            raise LoaderError(
                message=f"S3 Parquet 적재 중 시스템 I/O 오류 발생: {exc}",
                original_exception=exc,
                should_retry=False,
            ) from exc

    def _apply_monthly_upsert(self, df: pd.DataFrame, meta: dict[str, Any]) -> bool:
        """월별 파티션(year/month) 단위로 기존 월별 Parquet 파일과 병합·중복 제거 후 단일 PUT 교체한다."""
        # 1. 필수 연·월 파티션 컬럼 존재·결측 여부 및 파일명·Upsert·정렬 키 정규화 검증
        if "year" not in df.columns or "month" not in df.columns:
            raise LoaderValidationError(
                message="upsert_monthly 모드는 'year', 'month' 파티션 컬럼이 필수입니다.",
                invalid_fields=["year", "month"],
                dto_name="TransformedDTO",
            )
        null_ym = [col for col in ("year", "month") if df[col].isna().any()]
        if null_ym:
            raise LoaderValidationError(
                message=f"upsert_monthly 모드의 파티션 컬럼에 결측치가 포함되어 있습니다: {null_ym}",
                invalid_fields=null_ym,
                dto_name="TransformedDTO",
            )
        target_prefix = _resolve_target_prefix(self._prefix, meta)
        parquet_filename = _resolve_parquet_filename(meta.get("filename"))
        raw_keys = meta.get("upsert_keys") if meta.get("upsert_keys") is not None else ("trade_date",)
        upsert_keys = _normalize_column_list(raw_keys, field_name="meta.upsert_keys")
        raw_sort = meta.get("sort_by") if meta.get("sort_by") is not None else upsert_keys
        sort_cols = _normalize_column_list(raw_sort, field_name="meta.sort_by")
        client = self._ensure_boto3_client()

        # 2. (year, month) 파티션 키 사전 정규화(혼합 타입 충돌·중복 PUT 차단) 후 월별 Atomic PUT 교체
        try:
            normalized_years = df["year"].map(
                lambda v: _format_partition_int(v, field_name="year", min_val=1, max_val=9999, width=4)
            )
            normalized_months = df["month"].map(
                lambda v: _format_partition_int(v, field_name="month", min_val=1, max_val=12, width=2)
            )
            uploaded_months = 0
            for (year_str, month_str), month_group in df.groupby(
                [normalized_years, normalized_months], sort=True
            ):
                s3_key = f"{target_prefix}/year={year_str}/month={month_str}/{parquet_filename}"

                new_body = month_group.drop(columns=["year", "month"], errors="ignore").reset_index(
                    drop=True
                )
                existing_body = _read_existing_parquet(client, self._bucket_name, s3_key)
                merged_body = _merge_upsert_frames(
                    existing_df=existing_body,
                    incoming_df=new_body,
                    upsert_keys=upsert_keys,
                    sort_cols=sort_cols,
                )
                parquet_bytes = _serialize_dataframe_to_parquet_bytes(
                    merged_body,
                    compression=self._compression,
                )
                client.put_object(
                    Bucket=self._bucket_name,
                    Key=s3_key,
                    Body=parquet_bytes,
                )
                uploaded_months += 1

            self._logger.info(
                f"S3ParquetLoader: 월별 Atomic PUT Upsert 완료 "
                f"(Prefix: s3://{self._bucket_name}/{target_prefix}, "
                f"파일명: {parquet_filename}, 갱신 월수: {uploaded_months})"
            )
            return True
        except LoaderError:
            raise
        except Exception as exc:
            self._logger.exception(
                "[S3ParquetLoader] 월별 Atomic PUT Upsert 수행 중 I/O 오류 발생"
            )
            raise LoaderError(
                message=f"S3 Parquet 월별 Upsert 중 오류 발생: {exc}",
                original_exception=exc,
                should_retry=True,
            ) from exc


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_target_prefix(base_prefix: str, meta: Any) -> str:
    """DTO 메타데이터의 table_path·bucket_name·job_id·task_name으로 하위 S3 프리픽스를 결합한다."""
    # 1. 메타 딕셔너리에서 우선순위에 따라 서브경로 추출 및 경로 세그먼트 단위 중복 확인
    if not isinstance(meta, dict):
        return base_prefix

    subpath = (
        meta.get("table_path")
        or meta.get("bucket_name")
        or meta.get("job_id")
        or meta.get("task_name")
    )
    if not subpath:
        return base_prefix
    clean_subpath = normalize_s3_prefix(str(subpath), allow_empty=True)
    if (
        clean_subpath
        and base_prefix != clean_subpath
        and not base_prefix.endswith(f"/{clean_subpath}")
    ):
        return f"{base_prefix}/{clean_subpath}"
    return base_prefix


def _resolve_parquet_filename(raw_filename: Any) -> str:
    """월별 Upsert 대상 Parquet 파일명을 검증·정규화하고 미지정 시 기본 파일명을 반환한다."""
    # 1. 미지정(None) 시 기본 월별 파일명 반환
    if raw_filename is None:
        return MONTHLY_PARQUET_FILENAME

    # 2. 비공백 문자열 여부 검증
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        raise LoaderValidationError(
            message=f"meta.filename은 비어 있지 않은 문자열이어야 합니다: {raw_filename!r}",
            invalid_fields=["meta.filename"],
            dto_name="TransformedDTO",
        )
    cleaned = raw_filename.strip()

    # 3. 경로 구분자·상위 디렉터리 탐색 문자 및 .parquet 확장자 강제 검증
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
        raise LoaderValidationError(
            message=f"meta.filename에 경로 구분자 또는 탐색 문자를 포함할 수 없습니다: {raw_filename!r}",
            invalid_fields=["meta.filename"],
            dto_name="TransformedDTO",
        )
    if not cleaned.endswith(PARQUET_FILE_EXT) or cleaned == PARQUET_FILE_EXT:
        raise LoaderValidationError(
            message=(
                f"meta.filename은 '{PARQUET_FILE_EXT}' 확장자를 가진 유효한 파일명이어야 합니다: "
                f"{raw_filename!r}"
            ),
            invalid_fields=["meta.filename"],
            dto_name="TransformedDTO",
        )
    return cleaned


def _read_existing_parquet(client: Any, bucket_name: str, s3_key: str) -> pd.DataFrame | None:
    """기존 월별 Parquet 객체를 S3에서 읽어 DataFrame으로 반환하고 미존재(NoSuchKey) 시 None을 반환한다."""
    # 1. S3 get_object 조회 및 NoSuchKey/404 정상 공백 처리
    try:
        response = client.get_object(Bucket=bucket_name, Key=s3_key)
        body = response["Body"]
        try:
            raw_bytes = body.read()
        finally:
            body.close()
        return pq.read_table(io.BytesIO(raw_bytes)).to_pandas()
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code", "")
        if error_code in ("NoSuchKey", "404", "NotFound"):
            return None
        raise


def _normalize_column_list(raw: Any, *, field_name: str) -> list[str]:
    """단일 문자열 또는 시퀀스 입력을 비공백 컬럼명 리스트로 정규화한다."""
    # 1. 단일 문자열 문자 분해 차단 및 시퀀스 원소 문자열·공백 검증
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            raise LoaderValidationError(
                message=f"{field_name}는 비어 있을 수 없습니다.",
                invalid_fields=[field_name],
                dto_name="TransformedDTO",
            )
        return [cleaned]

    if not isinstance(raw, Sequence) or isinstance(raw, (bytes, bytearray)):
        raise LoaderValidationError(
            message=f"{field_name}는 문자열 또는 문자열 시퀀스여야 합니다: {raw!r}",
            invalid_fields=[field_name],
            dto_name="TransformedDTO",
        )

    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise LoaderValidationError(
                message=f"{field_name}의 원소는 비공백 문자열이어야 합니다: {item!r}",
                invalid_fields=[field_name],
                dto_name="TransformedDTO",
            )
        normalized.append(item.strip())

    if not normalized:
        raise LoaderValidationError(
            message=f"{field_name}는 최소 1개 이상의 컬럼명이 필요합니다.",
            invalid_fields=[field_name],
            dto_name="TransformedDTO",
        )
    return normalized


def _format_partition_int(
    value: Any,
    *,
    field_name: str,
    min_val: int,
    max_val: int,
    width: int,
) -> str:
    """연·월 파티션 값을 엄격한 정수로 검증해 제로패딩 문자열로 포매팅한다."""
    # 1. bool(Python/NumPy)·비-ASCII 숫자·비유한/소수 실수를 차단하고 정수 범위 검증 후 제로패딩 반환
    parsed_int: int | None = None
    if pd.api.types.is_bool(value):
        parsed_int = None
    elif isinstance(value, numbers.Integral):
        parsed_int = int(value)
    elif isinstance(value, numbers.Real):
        try:
            as_float = float(value)
            if math.isfinite(as_float) and as_float.is_integer():
                parsed_int = int(as_float)
        except (TypeError, ValueError, OverflowError):
            parsed_int = None
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.isascii() and stripped.isdigit():
            parsed_int = int(stripped)

    if parsed_int is None or not (min_val <= parsed_int <= max_val):
        raise LoaderValidationError(
            message=f"유효하지 않은 {field_name} 파티션 값입니다({min_val}~{max_val} 정수 필요): {value!r}",
            invalid_fields=[field_name],
            dto_name="TransformedDTO",
        )
    return f"{parsed_int:0{width}d}"


def _is_datetime_series(series: pd.Series, col_name: str) -> bool:
    """시리즈가 datetime64·date/datetime 객체이거나 표준 거래일 컬럼인지 판별한다."""
    # 1. datetime64 dtype 또는 trade_date 컬럼명 우선 판별 후 object 시리즈 내 date/Timestamp 검사
    if col_name == "trade_date" or pd.api.types.is_datetime64_any_dtype(series):
        return True
    if series.dtype == object:
        non_null = series.dropna()
        if not non_null.empty:
            return bool(non_null.map(lambda v: isinstance(v, (datetime.date, pd.Timestamp))).any())
    return False


def _has_pure_date_objects(series: pd.Series) -> bool:
    """object 시리즈에 시·분·초가 없는 순수 datetime.date 객체가 포함되었는지 판별한다."""
    # 1. datetime.datetime(date 서브클래스)을 제외한 순수 datetime.date 원소 존재 여부 확인
    if series.dtype != object:
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    return bool(
        non_null.map(
            lambda v: isinstance(v, datetime.date) and not isinstance(v, datetime.datetime)
        ).any()
    )


def _normalize_date_series(
    series: pd.Series,
    *,
    col_name: str,
    truncate_to_date: bool,
) -> pd.Series:
    """날짜·타임스탬프 시리즈를 공용 KST 정규화기로 통일하고 파싱 불가 손상 값을 즉시 차단한다."""
    # 1. 공용 KST 정규화기에 위임(일 단위 키는 자정 정규화, 일중 키는 시각 정밀도 보존)
    normalized = (
        normalize_trade_date_series(series)
        if truncate_to_date
        else normalize_datetime_series(series)
    )

    # 2. 비결측 원소가 NaT로 변환된 파싱 불가 손상 값(빈 문자열 포함)을 재시도 불가 예외로 차단
    corrupt_mask = series.notna() & normalized.isna()
    if corrupt_mask.any():
        sample_value = series.loc[corrupt_mask].iloc[0]
        raise LoaderValidationError(
            message=f"Upsert/정렬 날짜 컬럼('{col_name}') 파싱에 실패했습니다: {sample_value!r}",
            invalid_fields=[col_name],
            dto_name="TransformedDTO",
        )
    return normalized


def _merge_upsert_frames(
    *,
    existing_df: pd.DataFrame | None,
    incoming_df: pd.DataFrame,
    upsert_keys: list[str],
    sort_cols: list[str],
) -> pd.DataFrame:
    """기존 월별 프레임과 신규 프레임을 결합해 Upsert 키 기준 최신 행을 유지하고 안정 정렬한다."""
    # 1. 신규·기존 프레임의 필수 Upsert 키 존재 여부 검증 (부분 키 중복 제거로 인한 데이터 유실 차단)
    missing_incoming = [col for col in upsert_keys if col not in incoming_df.columns]
    if missing_incoming:
        raise LoaderValidationError(
            message=f"신규 프레임에 필수 Upsert 키 컬럼이 누락되었습니다: {missing_incoming}",
            invalid_fields=missing_incoming,
            dto_name="TransformedDTO",
        )
    has_existing = existing_df is not None and not existing_df.empty
    if has_existing and existing_df is not None:
        missing_existing = [col for col in upsert_keys if col not in existing_df.columns]
        if missing_existing:
            raise LoaderValidationError(
                message=f"기존 Parquet 프레임에 필수 Upsert 키 컬럼이 누락되었습니다: {missing_existing}",
                invalid_fields=missing_existing,
                dto_name="TransformedDTO",
            )

    # 2. 날짜·타임스탬프 키의 dtype 불일치 통일(일중 datetime64 정밀도 보존, trade_date/순수 date만 자정 정규화)
    incoming_work = incoming_df.copy()
    existing_work = existing_df.copy() if has_existing and existing_df is not None else None
    key_and_sort_cols = list(dict.fromkeys([*upsert_keys, *sort_cols]))
    for col in key_and_sort_cols:
        in_present = col in incoming_work.columns
        ex_present = existing_work is not None and col in existing_work.columns
        in_is_dt = in_present and _is_datetime_series(incoming_work[col], col)
        ex_is_dt = ex_present and existing_work is not None and _is_datetime_series(existing_work[col], col)
        if in_is_dt or ex_is_dt:
            truncate_to_date = (
                col == "trade_date"
                or (in_present and _has_pure_date_objects(incoming_work[col]))
                or (ex_present and existing_work is not None and _has_pure_date_objects(existing_work[col]))
            )
            if in_present:
                incoming_work[col] = _normalize_date_series(
                    incoming_work[col],
                    col_name=col,
                    truncate_to_date=truncate_to_date,
                )
            if ex_present and existing_work is not None:
                existing_work[col] = _normalize_date_series(
                    existing_work[col],
                    col_name=col,
                    truncate_to_date=truncate_to_date,
                )

    # 3. 기존·신규 결합 후 전체 Upsert 키 기준 최신 행 유지 및 안정 정렬
    combined = (
        incoming_work
        if existing_work is None
        else pd.concat([existing_work, incoming_work], ignore_index=True)
    )
    missing_sort = [col for col in sort_cols if col not in combined.columns]
    if missing_sort:
        raise LoaderValidationError(
            message=f"정렬 기준(sort_by) 컬럼이 결합 프레임에 존재하지 않습니다: {missing_sort}",
            invalid_fields=missing_sort,
            dto_name="TransformedDTO",
        )
    combined = combined.drop_duplicates(subset=upsert_keys, keep="last")
    combined = combined.sort_values(sort_cols, kind="mergesort")
    return combined.reset_index(drop=True)


def _serialize_dataframe_to_parquet_bytes(
    df: pd.DataFrame,
    *,
    compression: str | None,
) -> bytes:
    """DataFrame을 PyArrow Parquet 인메모리 바이트로 직렬화한다."""
    # 1. Arrow Table 변환 후 BytesIO 버퍼에 단일 Parquet 파일 작성
    table = pa.Table.from_pandas(df, preserve_index=False)
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression=compression)
    return buffer.getvalue()
