"""S3 연결 인자, Hive 파티션 프리픽스, Boto3·s3fs·PyArrow 클라이언트를 조립하는 공용 S3 유틸리티."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from typing import Any, Protocol
from urllib.parse import urlparse

from src.exceptions import ConfigErrorCode, ConfigurationError


# ==============================================================================
# Public API Protocols
# ==============================================================================
class S3CredentialsProtocol(Protocol):
    """S3 접속 자격증명 및 커스텀 엔드포인트의 구조적 계약 프로토콜."""

    @property
    def endpoint_url(self) -> str | None:
        """커스텀 S3/MinIO 엔드포인트 URL을 반환한다."""
        ...

    @property
    def access_key_id(self) -> _SecretValueProtocol | None:
        """AWS/MinIO 액세스 키 시크릿 객체를 반환한다."""
        ...

    @property
    def secret_access_key(self) -> _SecretValueProtocol | None:
        """AWS/MinIO 시크릿 액세스 키 객체를 반환한다."""
        ...


class IOPolicyProtocol(Protocol):
    """스토리지 I/O 타임아웃 및 최대 재시도 횟수의 구조적 계약 프로토콜."""

    @property
    def timeout_sec(self) -> int:
        """네트워크 연결·읽기 타임아웃(초)을 반환한다."""
        ...

    @property
    def max_retries(self) -> int:
        """일시적 장애 시 최대 재시도 횟수를 반환한다."""
        ...


# ==============================================================================
# Public API Functions
# ==============================================================================
def normalize_s3_prefix(prefix: str, *, allow_empty: bool = False) -> str:
    """S3 오브젝트 키 프리픽스의 앞뒤 공백과 슬래시(/)를 정규화한다.

    Args:
        prefix (str): 정규화할 원본 S3 프리픽스 문자열.
        allow_empty (bool, optional): 정규화 결과가 빈 문자열일 때 허용할지 여부. 기본값은 False.

    Returns:
        str: 앞뒤 공백 및 선·후행 슬래시가 제거된 프리픽스 문자열.

    Raises:
        TypeError: ``prefix``가 문자열이 아닌 경우.
        ValueError: ``allow_empty=False`` 상태에서 정규화 결과가 비어 있는 경우.
    """
    # 1. 타입 검증 및 앞뒤 공백·슬래시 제거
    if not isinstance(prefix, str):
        raise TypeError(f"S3 prefix는 문자열이어야 합니다: {prefix!r}")
    cleaned = prefix.strip().strip("/").strip()

    # 2. 빈 프리픽스 허용 여부 검증
    if not cleaned and not allow_empty:
        raise ValueError("S3 prefix는 비어 있을 수 없습니다.")
    return cleaned


def build_hive_partition_prefix(
    prefix: str,
    job_id: str,
    partition_date: datetime.date,
    *,
    partition_cols: Sequence[str] = ("year", "month", "day"),
    provider: str | None = None,
    source: str | None = None,
) -> str:
    """레이어 파티션 규약(Bronze vs Silver/Gold)에 따라 Hive 스타일 S3 프리픽스를 조립한다.

    ``partition_cols``에 ``"job"`` 또는 ``"source"``가 포함되면 각 파티션 컬럼을 순서대로
    ``key=value`` 세그먼트로 조립하고, 둘 다 없으면 ``job_id`` 하위에 지정된 파티션 컬럼
    (``provider``/``year``/``month``/``day``)을 순서대로 결합한다.

    Args:
        prefix (str): 레이어 루트 프리픽스(빈 문자열 허용).
        job_id (str): 대상 작업·소스 또는 데이터셋 식별자.
        partition_date (datetime.date): 파티션 기준 날짜.
        partition_cols (Sequence[str], optional): Hive 파티션 컬럼 순서. 기본값은 ``("year", "month", "day")``.
        provider (str | None, optional): Bronze ``"provider"`` 파티션 사용 시 필수 공급자명.
        source (str | None, optional): Bronze ``"source"`` 파티션 사용 시 소스 식별자(미지정 시 ``job_id`` 사용).

    Returns:
        str: 후행 슬래시(``/``)로 끝나는 정규화된 Hive 파티션 S3 프리픽스.

    Raises:
        TypeError: ``prefix`` 또는 ``job_id``가 문자열이 아닌 경우.
        ValueError: ``job_id``가 비어 있거나, ``"provider"`` 파티션 값이 누락되었거나,
            파티션 세그먼트 값에 슬래시(``/``)가 포함되었거나, 지원하지 않는 파티션 컬럼이 포함된 경우.
    """
    # 1. 프리픽스 및 작업 ID 정규화·검증
    clean_prefix = normalize_s3_prefix(prefix, allow_empty=True)
    if not isinstance(job_id, str):
        raise TypeError(f"job_id는 문자열이어야 합니다: {job_id!r}")
    clean_job = job_id.strip().strip("/").strip()
    if not clean_job:
        raise ValueError("job_id는 비어 있을 수 없습니다.")

    # 2. Bronze(job/source 파티션 포함) vs Silver/Gold(서브경로 하위 날짜 파티션) 세그먼트 조립
    cols = tuple(partition_cols)
    segments = _build_hive_segments(clean_job, partition_date, cols, provider, source)

    # 3. 루트 프리픽스 결합 및 후행 슬래시 부여
    if clean_prefix:
        segments.insert(0, clean_prefix)
    return "/".join(segments) + "/"


def create_boto3_s3_client(
    region: str,
    s3_settings: S3CredentialsProtocol,
    io_policy: IOPolicyProtocol | None = None,
) -> Any:
    """리전, S3 자격증명, 선택적 I/O 정책을 기반으로 Boto3 S3 클라이언트를 생성한다.

    Args:
        region (str): AWS S3 리전명.
        s3_settings (S3CredentialsProtocol): S3 자격증명 및 엔드포인트 설정 객체.
        io_policy (IOPolicyProtocol | None, optional): 타임아웃·최대 재시도 정책.
            지정 시 ``botocore.config.Config``로 반영한다.

    Returns:
        Any: 초기화가 완료된 ``boto3`` S3 클라이언트 인스턴스.

    Raises:
        ConfigurationError: Boto3 클라이언트 생성 중 SDK·리전 설정 오류가 발생한 경우.
    """
    # 1. boto3/botocore 지연 임포트 및 기본 연결 인자 조립
    import boto3
    from botocore.config import Config as BotoConfig
    from botocore.exceptions import BotoCoreError, ClientError

    client_kwargs = _build_s3_client_kwargs(region, s3_settings)

    # 2. I/O 정책 지정 시 botocore 타임아웃·표준 재시도 설정 반영
    if io_policy is not None:
        client_kwargs["config"] = BotoConfig(**_build_botocore_config_kwargs(io_policy))

    # 3. 클라이언트 초기화 및 SDK 오류 표준 래핑
    try:
        return boto3.client("s3", **client_kwargs)
    except (BotoCoreError, ClientError, ValueError) as exc:
        raise ConfigurationError(
            f"AWS S3 클라이언트 초기화 오류: {exc}",
            error_code=ConfigErrorCode.SECRET_VALIDATION,
            original_exception=exc,
        ) from exc


def build_s3fs_storage_options(
    region: str,
    s3_settings: S3CredentialsProtocol,
    io_policy: IOPolicyProtocol | None = None,
) -> dict[str, Any]:
    """s3fs·pandas Parquet I/O용 ``storage_options`` 딕셔너리를 조립한다.

    Args:
        region (str): AWS S3 리전명.
        s3_settings (S3CredentialsProtocol): S3 자격증명 및 엔드포인트 설정 객체.
        io_policy (IOPolicyProtocol | None, optional): 타임아웃·재시도 정책.
            지정 시 ``config_kwargs``에 ``connect_timeout``, ``read_timeout``, ``retries``를 포함한다.

    Returns:
        dict[str, Any]: ``client_kwargs``, 선택적 ``key``/``secret`` 및 ``config_kwargs`` 매핑.
    """
    # 1. 공용 연결 인자 생성 후 정적 자격증명만 s3fs 최상위 키(key/secret)로 분리
    raw_kwargs = _build_s3_client_kwargs(region, s3_settings)
    storage_options: dict[str, Any] = {}
    if "aws_access_key_id" in raw_kwargs and "aws_secret_access_key" in raw_kwargs:
        storage_options["key"] = raw_kwargs.pop("aws_access_key_id")
        storage_options["secret"] = raw_kwargs.pop("aws_secret_access_key")
    storage_options["client_kwargs"] = raw_kwargs

    # 2. I/O 정책 지정 시 botocore/aiobotocore 호환 config_kwargs 반영
    if io_policy is not None:
        storage_options["config_kwargs"] = _build_botocore_config_kwargs(io_policy)
    return storage_options


def build_pyarrow_s3_filesystem(
    region: str,
    s3_settings: S3CredentialsProtocol,
    io_policy: IOPolicyProtocol | None = None,
) -> Any:
    """PyArrow 네이티브 ``S3FileSystem`` 인스턴스를 생성한다.

    Args:
        region (str): AWS S3 리전명.
        s3_settings (S3CredentialsProtocol): S3 자격증명 및 커스텀 엔드포인트 설정 객체.
        io_policy (IOPolicyProtocol | None, optional): 연결·요청 타임아웃 및 재시도 전략 정책.

    Returns:
        Any: 초기화가 완료된 ``pyarrow.fs.S3FileSystem`` 인스턴스.

    Raises:
        ConfigurationError: PyArrow S3FileSystem 생성 중 SDK·리전·자격증명 설정 오류가 발생한 경우.
    """
    # 1. pyarrow·pyarrow.fs 지연 임포트 및 리전·커스텀 엔드포인트 파싱
    import pyarrow as pa
    import pyarrow.fs as pafs

    fs_kwargs: dict[str, Any] = {"region": region}
    if s3_settings.endpoint_url is not None:
        parsed = urlparse(s3_settings.endpoint_url)
        endpoint_override = f"{parsed.netloc}{parsed.path.rstrip('/')}"
        fs_kwargs["endpoint_override"] = endpoint_override or s3_settings.endpoint_url.rstrip("/")
        if parsed.scheme:
            fs_kwargs["scheme"] = parsed.scheme.lower()

    # 2. 정적 자격증명 쌍 반영
    if s3_settings.access_key_id is not None and s3_settings.secret_access_key is not None:
        fs_kwargs["access_key"] = s3_settings.access_key_id.get_secret_value()
        fs_kwargs["secret_key"] = s3_settings.secret_access_key.get_secret_value()

    # 3. I/O 정책 지정 시 타임아웃 및 AWS 표준 재시도 전략 반영 후 파일시스템 초기화
    if io_policy is not None:
        fs_kwargs["connect_timeout"] = float(io_policy.timeout_sec)
        fs_kwargs["request_timeout"] = float(io_policy.timeout_sec)
        if hasattr(pafs, "AwsStandardS3RetryStrategy"):
            fs_kwargs["retry_strategy"] = pafs.AwsStandardS3RetryStrategy(
                max_attempts=io_policy.max_retries + 1
            )

    try:
        return pafs.S3FileSystem(**fs_kwargs)
    except (pa.ArrowException, OSError, ValueError, TypeError) as exc:
        raise ConfigurationError(
            f"PyArrow S3FileSystem 초기화 오류: {exc}",
            error_code=ConfigErrorCode.SECRET_VALIDATION,
            original_exception=exc,
        ) from exc


# ==============================================================================
# Internal Helper Protocols
# ==============================================================================
class _SecretValueProtocol(Protocol):
    """평문 시크릿 값을 반환하는 내부 전용 최소 시크릿 래퍼 프로토콜."""

    def get_secret_value(self) -> str:
        """래핑된 평문 시크릿 문자열을 반환한다."""
        ...


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _build_s3_client_kwargs(region: str, s3_settings: S3CredentialsProtocol) -> dict[str, Any]:
    """리전과 S3 자격증명 프로토콜을 Boto3·s3fs 공용 연결 인자 딕셔너리로 변환한다."""
    # 1. 기본 리전 설정 구성
    client_kwargs: dict[str, Any] = {"region_name": region}

    # 2. 선택적 로컬 엔드포인트 및 정적 자격증명 쌍 반영
    if s3_settings.endpoint_url is not None:
        client_kwargs["endpoint_url"] = s3_settings.endpoint_url
    if s3_settings.access_key_id is not None and s3_settings.secret_access_key is not None:
        client_kwargs["aws_access_key_id"] = s3_settings.access_key_id.get_secret_value()
        client_kwargs["aws_secret_access_key"] = s3_settings.secret_access_key.get_secret_value()

    return client_kwargs


def _build_botocore_config_kwargs(io_policy: IOPolicyProtocol) -> dict[str, Any]:
    """I/O 정책에서 botocore·s3fs 공용 타임아웃 및 표준 재시도 설정 인자를 생성한다."""
    # 1. connect/read 타임아웃 및 총 시도 횟수(최초 1회 + max_retries) 조립
    return {
        "connect_timeout": io_policy.timeout_sec,
        "read_timeout": io_policy.timeout_sec,
        "retries": {"max_attempts": io_policy.max_retries + 1, "mode": "standard"},
    }


def _format_date_partition_segment(col: str, partition_date: datetime.date) -> str | None:
    """날짜 파티션 컬럼(year/month/day)을 Hive key=value 세그먼트로 변환한다."""
    # 1. 지원되는 날짜 단위별 제로패딩 Hive 세그먼트 포매팅
    if col == "year":
        return f"year={partition_date:%Y}"
    if col == "month":
        return f"month={partition_date:%m}"
    if col == "day":
        return f"day={partition_date:%d}"
    return None


def _build_hive_segments(
    clean_job: str,
    partition_date: datetime.date,
    cols: tuple[str, ...],
    provider: str | None,
    source: str | None = None,
) -> list[str]:
    """파티션 컬럼 규약에 따라 Hive 경로 세그먼트 목록을 단일 패스로 생성한다."""
    # 1. "job"/"source" 파티션 미포함 시 clean_job을 최상위 세그먼트로 선행 배치해 경로 격리 유지
    segments: list[str] = [] if ("job" in cols or "source" in cols) else [clean_job]

    # 2. 지정된 파티션 컬럼(provider/source/job/year/month/day)을 선언 순서대로 key=value 세그먼트로 조립
    for col in cols:
        if col == "provider":
            if not isinstance(provider, str) or not provider.strip():
                raise ValueError(
                    "provider 파티션 컬럼 사용 시 비어 있지 않은 provider가 필요합니다."
                )
            clean_provider = provider.strip().lower()
            if "/" in clean_provider:
                raise ValueError(
                    f"provider 파티션 값에는 슬래시('/')를 포함할 수 없습니다: {provider!r}"
                )
            segments.append(f"provider={clean_provider}")
        elif col == "source":
            resolved_source = (
                source.strip().lower()
                if isinstance(source, str) and source.strip()
                else clean_job.lower()
            )
            if "/" in resolved_source:
                raise ValueError(
                    f"source 파티션 값에는 슬래시('/')를 포함할 수 없습니다: {resolved_source!r}"
                )
            segments.append(f"source={resolved_source}")
        elif col == "job":
            if "/" in clean_job:
                raise ValueError(
                    f"job 파티션 값에는 슬래시('/')를 포함할 수 없습니다: {clean_job!r}"
                )
            segments.append(f"job={clean_job}")
        else:
            date_segment = _format_date_partition_segment(col, partition_date)
            if date_segment is None:
                raise ValueError(f"지원하지 않는 파티션 컬럼입니다: {col!r}")
            segments.append(date_segment)
    return segments
