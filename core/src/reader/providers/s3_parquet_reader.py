"""S3에 적재된 Silver·Gold Parquet 데이터를 스트리밍·일괄·날짜 범위 판독하는 리더 모듈."""

import datetime
import io
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, ClassVar

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from src.common.s3 import (
    IOPolicyProtocol,
    S3CredentialsProtocol,
    build_pyarrow_s3_filesystem,
    normalize_s3_prefix,
)
from src.exceptions import DataReadStreamError, ReaderInitializationError
from src.reader.providers.abstract_s3_reader import AbstractS3Reader

# ==============================================================================
# Constants & Configuration
# ==============================================================================
MONTHLY_PARQUET_FILENAME: str = "data.parquet"  # 월별 파티션 단일 Parquet 파일명


# ==============================================================================
# Public API Classes
# ==============================================================================
class S3ParquetStreamingReader(AbstractS3Reader):
    """S3 버킷의 파티션 Parquet 파일을 스트림·일괄·월별 범위 판독하는 리더.

    Attributes:
        ALLOWED_SUFFIXES (ClassVar[tuple[str, ...]]): 판독 대상 Parquet 파일 확장자 목록.
        _pyarrow_fs (Any): 지연 캐싱된 PyArrow 네이티브 S3FileSystem 인스턴스.
        _max_concurrency (int): 다중 월별 파티션 병렬 판독 스레드 상한.
    """

    ALLOWED_SUFFIXES: ClassVar[tuple[str, ...]] = (".parquet",)

    def __init__(
        self,
        bucket_name: str,
        region: str,
        s3_settings: S3CredentialsProtocol,
        provider_name: str = "S3_PARQUET_READER",
        io_policy: IOPolicyProtocol | None = None,
        max_concurrency: int = 8,
    ) -> None:
        """S3ParquetStreamingReader 인스턴스를 초기화한다.

        Args:
            bucket_name (str): 데이터를 추출할 S3 버킷명.
            region (str): S3 버킷의 AWS 리전명.
            s3_settings (S3CredentialsProtocol): 주입된 S3 자격증명·엔드포인트 설정.
            provider_name (str, optional): 로깅·에러 식별용 리더 명칭. 기본값 "S3_PARQUET_READER".
            io_policy (IOPolicyProtocol | None, optional): S3 I/O 타임아웃·재시도 정책.
            max_concurrency (int, optional): 다중 월 파일 병렬 판독 스레드 상한. 기본값 8.

        Raises:
            ReaderInitializationError: 버킷 이름이나 리전 정보가 누락된 경우.
        """
        # 1. 부모 S3 리더 초기화 및 PyArrow 파일시스템·병렬도 바인딩
        super().__init__(
            bucket_name=bucket_name,
            region=region,
            s3_settings=s3_settings,
            provider_name=provider_name,
            io_policy=io_policy,
        )
        self._pyarrow_fs: Any = None
        self._max_concurrency = max(1, max_concurrency)

    def read_date_range(
        self,
        source_path: str,
        start_date: datetime.date,
        end_date: datetime.date,
        *,
        date_col: str = "trade_date",
        filenames: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """지정된 날짜 구간의 월별 Parquet 파일만 직접 판독해 조건 필터링된 DataFrame을 반환한다.

        Args:
            source_path (str): 월별 파티션 상위 S3 프리픽스(예: ``silver/domain=market``).
            start_date (datetime.date): 조회 시작일(포함).
            end_date (datetime.date): 조회 종료일(포함).
            date_col (str, optional): 날짜 필터 기준 컬럼명. 기본값 ``"trade_date"``.
            filenames (Sequence[str] | None, optional): 월별 파티션 내 판독할 Parquet 파일명 목록.
                ``None``이면 기본 단일 파일(``data.parquet``)을 판독한다.

        Returns:
            pd.DataFrame: ``[start_date, end_date]`` 구간의 결합 DataFrame(부재 시 빈 DataFrame).

        Raises:
            ReaderInitializationError: ``source_path``가 비어 있거나 ``start_date > end_date``이거나
                ``filenames``가 유효하지 않은 경우.
            DataReadStreamError: S3 I/O 또는 Parquet 역직렬화 실패 시.
        """
        # 1. 경로·날짜 구간·파일명 엄격 검증(None/NaT/int/경로 탐색·중복 차단) 및 Boto3 클라이언트 확보
        self._validate_source(source_path)
        start_ts = _normalize_boundary_timestamp(
            start_date, field_name="start_date", provider_name=self.provider_name
        )
        end_ts = _normalize_boundary_timestamp(
            end_date, field_name="end_date", provider_name=self.provider_name
        )
        if start_ts > end_ts:
            raise ReaderInitializationError(
                message=f"[{self.provider_name}] 조회 시작일({start_date})이 종료일({end_date})보다 늦습니다.",
                provider_name=self.provider_name,
            )
        target_filenames = _normalize_parquet_filenames(
            filenames,
            allowed_suffixes=self.ALLOWED_SUFFIXES,
            provider_name=self.provider_name,
        )
        client = self._ensure_client()
        clean_prefix = normalize_s3_prefix(source_path)

        # 2. [start_date, end_date]에 걸치는 (year, month) × filename 키만 산출해 단일/병렬 Arrow Table 판독
        month_keys = [
            f"{clean_prefix}/year={year:04d}/month={month:02d}/{filename}"
            for year, month in _iter_year_months(start_ts.date(), end_ts.date())
            for filename in target_filenames
        ]
        try:
            tables = _fetch_monthly_tables(
                client=client,
                bucket_name=self._bucket_name,
                month_keys=month_keys,
                max_concurrency=self._max_concurrency,
            )
            if not tables:
                return pd.DataFrame()

            combined_table = pa.concat_tables(tables, promote_options="permissive")
            if combined_table.num_rows == 0:
                return pd.DataFrame()

            # 3. Pandas 변환, 필수 날짜 컬럼 존재 검증 및 datetime64 벡터 구간 필터링(미래 누수 차단)
            df = combined_table.to_pandas()
            if date_col not in df.columns:
                raise DataReadStreamError(
                    message=f"[{self.provider_name}] 날짜 필터 기준 컬럼('{date_col}')이 Parquet 데이터에 존재하지 않습니다.",
                    source_path=source_path,
                )
            parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
            corrupt_mask = df[date_col].notna() & parsed_dates.isna()
            if corrupt_mask.any():
                raise DataReadStreamError(
                    message=(
                        f"[{self.provider_name}] 날짜 컬럼('{date_col}')에 파싱 불가 손상 값이 "
                        f"{int(corrupt_mask.sum())}건 존재합니다."
                    ),
                    source_path=source_path,
                )
            if getattr(parsed_dates.dt, "tz", None) is not None:
                parsed_dates = parsed_dates.dt.tz_localize(None)
            normalized_dates = parsed_dates.dt.normalize()
            mask = normalized_dates.notna() & (normalized_dates >= start_ts) & (normalized_dates <= end_ts)
            df = df.loc[mask].copy()
            df[date_col] = normalized_dates.loc[mask]
            return df.reset_index(drop=True)
        except DataReadStreamError:
            raise
        except Exception as exc:
            error_msg = (
                f"[{self.provider_name}] 월별 범위 Parquet 판독 실패 "
                f"(Path: {source_path}, Range: {start_date}~{end_date})"
            )
            self.logger.exception(error_msg)
            raise DataReadStreamError(
                message=error_msg,
                source_path=source_path,
                original_exception=exc,
            ) from exc

    def _iter_object_records(
        self,
        keys: list[str],
        batch_size: int,
    ) -> Iterator[list[Any]]:
        """대상 Parquet 오브젝트 키 목록을 순회하며 RecordBatch 단위 딕셔너리 배치를 방출한다."""
        # 1. 각 Parquet 파일에서 PyArrow RecordBatch 스트림을 순차 방출
        for key in keys:
            yield from _iter_parquet_object_batches(
                self._client,
                self._bucket_name,
                key,
                batch_size,
            )

    def _ensure_pyarrow_fs(self) -> Any:
        """PyArrow 네이티브 S3FileSystem을 Double-Checked Locking으로 스레드 안전하게 지연 생성한다."""
        # 1. Fast Path 확인 후 self._client_lock 내부에서 1회 생성 및 초기화 오류 표준 래핑
        if self._pyarrow_fs is not None:
            return self._pyarrow_fs
        with self._client_lock:
            if self._pyarrow_fs is None:
                try:
                    self._pyarrow_fs = build_pyarrow_s3_filesystem(
                        self._region,
                        self._s3_settings,
                        io_policy=self._io_policy,
                    )
                except Exception as exc:
                    raise ReaderInitializationError(
                        message="PyArrow S3FileSystem 초기화 중 오류가 발생했습니다.",
                        provider_name=self.provider_name,
                        original_exception=exc,
                    ) from exc
            return self._pyarrow_fs

    def _generate_dataframe(self, source_path: str) -> pd.DataFrame:
        """PyArrow Dataset 엔진으로 S3 Hive 파티션 데이터를 일괄 DataFrame으로 읽는다."""
        # 1. 공용 PyArrow S3FileSystem 스레드 안전 지연 캐싱 및 Dataset 스캔
        pyarrow_fs = self._ensure_pyarrow_fs()
        clean_source_path = normalize_s3_prefix(source_path)
        target_s3_uri = f"{self._bucket_name}/{clean_source_path}"

        dataset: ds.Dataset = ds.dataset(
            target_s3_uri,
            filesystem=pyarrow_fs,
            format="parquet",
            partitioning="hive",
        )
        table: pa.Table = dataset.to_table()
        if table.num_rows == 0:
            return pd.DataFrame()

        # 2. Pandas 변환 후 Hive 날짜 파티션(year/month/day 전체·부분집합) 제거 및 3컬럼 완비 시 trade_date 복원
        combined_df: pd.DataFrame = table.to_pandas()
        existing_date_parts = [
            col for col in ("year", "month", "day") if col in combined_df.columns
        ]
        if existing_date_parts:
            trade_date_series: pd.Series | None = None
            if len(existing_date_parts) == 3 and "trade_date" not in combined_df.columns:
                trade_date_series = pd.to_datetime(
                    combined_df[existing_date_parts].astype(int)
                ).rename("trade_date")
            combined_df = combined_df.drop(columns=existing_date_parts)
            if trade_date_series is not None:
                combined_df = pd.concat([trade_date_series, combined_df], axis=1)
        return combined_df


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _normalize_boundary_timestamp(
    boundary: Any,
    *,
    field_name: str,
    provider_name: str,
) -> pd.Timestamp:
    """날짜·일시 경계값의 타입·NaT 여부를 엄격 검증하고 tz-naive 자정 기준 pd.Timestamp로 정규화한다."""
    # 1. datetime.date/pd.Timestamp 외 입력(None, int, bool, str 등) 및 NaT 즉시 차단
    if not isinstance(boundary, (datetime.date, pd.Timestamp)) or pd.isna(boundary):
        raise ReaderInitializationError(
            message=f"[{provider_name}] {field_name}는 유효한 datetime.date/datetime 객체여야 합니다: {boundary!r}",
            provider_name=provider_name,
        )
    ts = pd.Timestamp(boundary)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _normalize_parquet_filenames(
    filenames: Sequence[str] | None,
    *,
    allowed_suffixes: tuple[str, ...],
    provider_name: str,
) -> tuple[str, ...]:
    """월별 범위 판독 대상 Parquet 파일명 목록을 검증·정규화해 불변 튜플로 반환한다."""
    # 1. 미지정(None) 시 하위 호환 기본 단일 파일명 튜플 반환
    if filenames is None:
        return (MONTHLY_PARQUET_FILENAME,)

    # 2. 단일 문자열·바이트 오입력 및 빈 시퀀스 차단
    if isinstance(filenames, (str, bytes, bytearray)) or not isinstance(filenames, Sequence):
        raise ReaderInitializationError(
            message=f"[{provider_name}] filenames는 파일명 문자열 시퀀스여야 합니다: {filenames!r}",
            provider_name=provider_name,
        )
    if not filenames:
        raise ReaderInitializationError(
            message=f"[{provider_name}] filenames는 최소 1개 이상의 파일명이 필요합니다.",
            provider_name=provider_name,
        )

    # 3. 개별 파일명의 공백·경로 구분자·허용 확장자·중복 검증 후 순서 유지 튜플 생성
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_name in filenames:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ReaderInitializationError(
                message=f"[{provider_name}] filenames 원소는 비어 있지 않은 문자열이어야 합니다: {raw_name!r}",
                provider_name=provider_name,
            )
        cleaned = raw_name.strip()
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
            raise ReaderInitializationError(
                message=(
                    f"[{provider_name}] filenames 원소에 경로 구분자 또는 탐색 문자를 포함할 수 없습니다: "
                    f"{raw_name!r}"
                ),
                provider_name=provider_name,
            )
        if allowed_suffixes and (not cleaned.endswith(allowed_suffixes) or cleaned in allowed_suffixes):
            raise ReaderInitializationError(
                message=(
                    f"[{provider_name}] filenames 원소는 허용 확장자({allowed_suffixes})를 가진 "
                    f"유효한 파일명이어야 합니다: {raw_name!r}"
                ),
                provider_name=provider_name,
            )
        if cleaned in seen:
            raise ReaderInitializationError(
                message=f"[{provider_name}] filenames에 중복된 파일명이 존재합니다: {cleaned!r}",
                provider_name=provider_name,
            )
        seen.add(cleaned)
        normalized.append(cleaned)
    return tuple(normalized)


def _iter_year_months(
    start_date: datetime.date,
    end_date: datetime.date,
) -> list[tuple[int, int]]:
    """시작일부터 종료일까지 포함되는 모든 (year, month) 쌍을 오름차순으로 생성한다."""
    # 1. 연·월 정수 커서를 1개월씩 전진시키며 중복 없는 (year, month) 목록 조립
    months: list[tuple[int, int]] = []
    year, month = start_date.year, start_date.month
    while (year, month) <= (end_date.year, end_date.month):
        months.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def _read_single_monthly_table(
    client: Any,
    bucket_name: str,
    s3_key: str,
) -> pa.Table | None:
    """단일 월별 Parquet 오브젝트를 읽어 PyArrow Table로 반환하고 미존재 시 None을 반환한다."""
    # 1. S3 get_object 조회 및 NoSuchKey/404 정상 공백 처리
    try:
        response = client.get_object(Bucket=bucket_name, Key=s3_key)
        body = response["Body"]
        try:
            raw_bytes = body.read()
        finally:
            body.close()
        return pq.read_table(io.BytesIO(raw_bytes))
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code", "")
        if error_code in ("NoSuchKey", "404", "NotFound"):
            return None
        raise DataReadStreamError(
            message=f"S3 월별 Parquet 접근 실패 (Code: {error_code})",
            source_path=s3_key,
            original_exception=exc,
        ) from exc


def _fetch_monthly_tables(
    *,
    client: Any,
    bucket_name: str,
    month_keys: list[str],
    max_concurrency: int,
) -> list[pa.Table]:
    """월별 S3 키 목록을 단일 동기 또는 병렬 스레드풀로 읽어 비어 있지 않은 Table만 반환한다."""
    # 1. 1개월은 동기 직접 조회, 다중 월은 ThreadPoolExecutor 병렬 조회
    fetch_fn = partial(_read_single_monthly_table, client, bucket_name)
    if len(month_keys) == 1:
        table = fetch_fn(month_keys[0])
        return [table] if table is not None and table.num_rows > 0 else []

    executor = ThreadPoolExecutor(max_workers=min(max_concurrency, len(month_keys)))
    futures = [executor.submit(fetch_fn, key) for key in month_keys]
    try:
        results = [future.result() for future in futures]
    finally:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
    return [tbl for tbl in results if tbl is not None and tbl.num_rows > 0]


def _iter_parquet_object_batches(
    client: Any,
    bucket_name: str,
    object_key: str,
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    """단일 S3 Parquet 객체를 메모리 버퍼로 읽어 RecordBatch 크기별 리스트를 반환한다."""
    # 1. S3 오브젝트 바이트 로드 및 스트림 즉시 해제
    response = client.get_object(Bucket=bucket_name, Key=object_key)
    streaming_body = response["Body"]
    try:
        parquet_bytes = streaming_body.read()
    finally:
        streaming_body.close()

    # 2. PyArrow ParquetFile 배치 단위 역직렬화
    parquet_file = pq.ParquetFile(io.BytesIO(parquet_bytes))
    for record_batch in parquet_file.iter_batches(batch_size=batch_size):
        yield record_batch.to_pylist()
