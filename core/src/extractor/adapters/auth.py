"""외부 API(KIS, UPBIT) 인증 토큰 발급·캐싱·서명 전략을 제공하는 모듈."""

import asyncio
import hashlib
import json
import logging
import os
import tempfile
import threading
import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

from src.common.interfaces import IHttpClient
from src.common.log import KST_TIMEZONE, LogManager
from src.config.secrets import KISSettings, UPBITSettings
from src.exceptions import AuthError, HttpError, NetworkConnectionError

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]


# ==============================================================================
# Public API Classes
# ==============================================================================
class KISAuthStrategy:
    """한국투자증권(KIS) OAuth2 토큰을 프로세스 간 안전하게 캐싱·갱신하는 인증 전략.

    IAuthStrategy 프로토콜을 구조적으로 준수하며, 이벤트 루프별 비동기 락과
    POSIX 파일 락(fcntl.flock)을 결합해 다중 프로세스 환경의 TOCTOU 중복 발급을 차단한다.

    Attributes:
        app_key (str): KIS API 앱 키.
        app_secret (str): KIS API 앱 시크릿.
        base_url (str): KIS API 기본 URL.
    """

    def __init__(
        self,
        kis_settings: KISSettings,
        cache_dir: Path | str | None = None,
        ssm_parameter_name: str | None = None,
        ssm_region: str | None = None,
        ssm_client: Any | None = None,
    ) -> None:
        """KISAuthStrategy 인스턴스를 초기화한다.

        Args:
            kis_settings (KISSettings): 검증 완료된 KIS API 시크릿 설정 모델.
            cache_dir (Path | str | None, optional): 토큰 캐시 및 락 파일 저장 디렉토리.
                미지정 시 시스템 임시 디렉토리(tempfile.gettempdir())를 사용한다.
            ssm_parameter_name (str | None, optional): 토큰 공유 캐시용 SSM Parameter 이름.
                미지정(None) 시 ``kis_settings.token_cache_ssm_param``을 사용한다.
            ssm_region (str | None, optional): SSM 클라이언트 AWS 리전명.
                미지정(None) 시 ``kis_settings.aws_region``을 사용한다.
            ssm_client (Any | None, optional): 테스트·DI용 SSM 클라이언트 객체.
                미지정 시 SSM 실제 사용 시점에 ``boto3.client("ssm")``을 지연 생성한다.
        """
        # 1. 자격증명 바인딩 및 계정·환경별 토큰 캐시·락 파일 경로 구성
        self.app_key: str = kis_settings.app_key.get_secret_value()
        self.app_secret: str = kis_settings.app_secret.get_secret_value()
        self.base_url: str = kis_settings.base_url.rstrip("/")
        self._account_digest: str = hashlib.sha256(
            f"{self.base_url}:{self.app_key}".encode()
        ).hexdigest()[:12]
        resolved_dir = Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir())
        self._cache_file: str = str(resolved_dir / f".kis_token_cache_{self._account_digest}.json")
        self._lock_file: Path = resolved_dir / f".kis_token_cache_{self._account_digest}.lock"

        # 2. 선택적 SSM Parameter Store 공유 캐시 설정 바인딩 (클라이언트는 사용 시 지연 생성)
        self._ssm_parameter_name: str | None = _normalize_optional_str(
            ssm_parameter_name
            if ssm_parameter_name is not None
            else kis_settings.token_cache_ssm_param
        )
        self._ssm_region: str | None = _normalize_optional_str(
            ssm_region if ssm_region is not None else kis_settings.aws_region
        )
        self._ssm_client: Any | None = ssm_client

        # 3. 다중 이벤트 루프(asyncio.run 반복 호출) 안전을 위한 루프별 지연 락 맵 초기화
        self._loop_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
            WeakKeyDictionary()
        )
        self._logger = LogManager.get_logger("KISAuth")
        self._access_token: str | None = None
        self._expires_at: datetime | None = None

    async def get_token(self, http_client: IHttpClient) -> str:
        """유효한 Bearer Access Token을 반환하고 만료 시 프로세스 간 안전하게 갱신한다.

        Args:
            http_client (IHttpClient): 토큰 발급 요청용 비동기 HTTP 클라이언트.

        Returns:
            str: "Bearer {access_token}" 형식의 인증 헤더 값.

        Raises:
            AuthError: 인증 실패 또는 유효한 접근 토큰을 획득하지 못한 경우.
            HttpError: 일시적 5xx/429 서버 오류로 토큰 엔드포인트 호출에 실패한 경우.
            NetworkConnectionError: 일시적 네트워크 오류로 토큰 엔드포인트 호출에 실패한 경우.
        """
        # 1. 빠른 경로: 메모리 캐시가 유효하면 락 없이 즉시 반환
        if not self._is_token_expired():
            return f"Bearer {self._access_token}"

        # 2. 프로세스 내 루프 락 + 프로세스 간 파일 락으로 Double-Checked Locking 수행
        async with self._get_async_lock():
            if self._is_token_expired():
                cancel_event = threading.Event()
                acquire_task: asyncio.Task[int | None] = asyncio.create_task(
                    asyncio.to_thread(
                        _acquire_file_lock,
                        self._lock_file,
                        self._logger,
                        cancel_event,
                    )
                )
                try:
                    lock_fd = await asyncio.shield(acquire_task)
                except BaseException:
                    cancel_event.set()
                    if acquire_task.done():
                        _release_orphaned_lock(acquire_task)
                    else:
                        acquire_task.add_done_callback(_release_orphaned_lock)
                    raise

                try:
                    # 3. 락 내부에서 최신 파일 캐시·SSM 캐시 순차 확인 후 여전히 만료된 경우에만 외부 발급
                    self._load_file_cache()
                    if self._is_token_expired() and self._ssm_parameter_name:
                        await self._load_ssm_cache(self._ssm_parameter_name)
                    if self._is_token_expired():
                        await self._issue_token(http_client)
                finally:
                    if lock_fd is not None:
                        _release_file_lock(lock_fd)

        return f"Bearer {self._access_token}"

    def _get_async_lock(self) -> asyncio.Lock:
        """현재 실행 중인 이벤트 루프에 바인딩된 asyncio.Lock을 지연 획득한다."""
        # 1. 현재 루프 기준 전용 락 조회 및 미생성 시 지연 할당
        loop = asyncio.get_running_loop()
        lock = self._loop_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._loop_locks[loop] = lock
        return lock

    def _is_token_expired(self) -> bool:
        """메모리 캐시 토큰의 부재 또는 만료 임박(60분 버퍼) 여부를 읽기 전용으로 확인한다."""
        # 1. 메모리 내 토큰·만료 시각 부재 또는 공용 만료 판정 헬퍼 위임
        if not self._access_token or not self._expires_at:
            return True
        return _is_expired_at(self._expires_at)

    async def _issue_token(self, http_client: IHttpClient) -> None:
        """KIS OAuth2 엔드포인트에서 새 토큰을 발급받아 메모리·파일 캐시 및 설정 시 SSM을 갱신한다."""
        # 1. 토큰 발급 요청 페이로드 구성
        url = f"{self.base_url}/oauth2/tokenP"
        headers = {"content-type": "application/json"}
        body = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
        }

        # 2. HTTP POST 요청, 응답 유효성 검증 및 구조화된 예외 타입별 직결 처리
        try:
            response: Any = await http_client.post(url, headers=headers, data=body)
            if not isinstance(response, dict):
                raise AuthError(
                    f"유효하지 않은 토큰 응답 형식: dict가 필요합니다 (Type: {type(response).__name__})."
                )
            token = response.get("access_token")
            if not isinstance(token, str) or not token.strip():
                raise AuthError("유효하지 않은 토큰 응답: 비공백 문자열 'access_token' 필드 누락")
            self._update_state(response)
        except AuthError:
            raise
        except HttpError as exc:
            if exc.should_retry:
                raise
            raw_status = exc.details.get("status_code", 401)
            status_code = raw_status if isinstance(raw_status, int) else 401
            raise AuthError(f"유효하지 않은 인증·요청 오류: {exc}", status_code=status_code) from exc
        except NetworkConnectionError:
            raise
        except Exception as exc:
            raise AuthError(f"토큰 발급 중 예기치 못한 오류 발생: {exc}") from exc

        # 3. SSM 파라미터 설정 시 발급된 토큰을 SecureString으로 동기화 (실패 시 메모리·파일 캐시 유지)
        if self._ssm_parameter_name and self._access_token and self._expires_at:
            await asyncio.to_thread(
                self._put_ssm_token_sync,
                self._ssm_parameter_name,
                self._access_token,
                self._expires_at,
            )

    def _update_state(self, response: dict[str, Any]) -> None:
        """발급된 토큰과 KST 만료 시각을 메모리·파일 캐시에 동기화한다."""
        # 1. 토큰 및 KST 만료 시각 파싱 (파싱 실패 시 기본 12시간 수명 적용)
        access_token = response["access_token"].strip()
        expired_str = response.get("access_token_token_expired")
        parsed_expires_at: datetime | None = None
        if isinstance(expired_str, str) and expired_str.strip():
            try:
                parsed_expires_at = datetime.strptime(
                    expired_str.strip(), "%Y-%m-%d %H:%M:%S"
                ).replace(tzinfo=KST_TIMEZONE)
            except ValueError:
                parsed_expires_at = None

        expires_at = (
            parsed_expires_at
            if parsed_expires_at is not None
            else datetime.now(KST_TIMEZONE) + timedelta(hours=12)
        )
        self._access_token = access_token
        self._expires_at = expires_at
        self._logger.info(
            f"KIS 접근 토큰을 신규 발급·갱신했습니다. (만료 시각: {expires_at.isoformat()})"
        )

        # 2. 프로세스 간 재사용을 위해 계정별 파일 캐시 원자적 저장
        self._save_file_cache(access_token, expires_at)

    def _load_file_cache(self) -> None:
        """계정·환경별 로컬 파일 캐시에서 토큰 상태를 검증 후 메모리로 복원한다."""
        # 1. 캐시 파일 존재 시 공용 파서로 완전 검증 후 인스턴스 상태 일괄 반영
        if not os.path.exists(self._cache_file):
            return
        try:
            with open(self._cache_file, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
            cached_token, resolved_expires_at = _parse_token_cache_payload(cache_data)
            self._access_token = cached_token
            self._expires_at = resolved_expires_at
        except (OSError, ValueError, TypeError) as exc:
            self._logger.warning(f"KIS 토큰 파일 캐시 로드 실패로 재발급을 진행합니다: {exc}")
            self._access_token = None
            self._expires_at = None

    async def _load_ssm_cache(self, parameter_name: str) -> None:
        """SSM Parameter Store에서 유효한 KIS 토큰을 조회해 메모리와 로컬 파일 캐시에 미러링한다."""
        # 1. 워커 스레드에서 SSM 파라미터 조회 및 유효성 검증
        ssm_token = await asyncio.to_thread(self._fetch_ssm_token_sync, parameter_name)
        if ssm_token is None:
            return

        # 2. 만료 임박이 아닌 유효 토큰만 메모리·로컬 파일 캐시에 반영
        access_token, expires_at = ssm_token
        if _is_expired_at(expires_at):
            return
        self._access_token = access_token
        self._expires_at = expires_at
        self._save_file_cache(access_token, expires_at)

    def _get_ssm_client(self) -> Any:
        """주입·캐싱된 SSM 클라이언트를 반환하거나 최초 사용 시 boto3로 지연 생성한다."""
        # 1. 기존 주입·캐싱된 클라이언트 재사용
        if self._ssm_client is not None:
            return self._ssm_client

        # 2. SSM 사용 시점에만 boto3 지연 임포트 후 클라이언트 생성
        import boto3

        client_kwargs: dict[str, Any] = {}
        if self._ssm_region:
            client_kwargs["region_name"] = self._ssm_region
        self._ssm_client = boto3.client("ssm", **client_kwargs)
        return self._ssm_client

    def _fetch_ssm_token_sync(self, parameter_name: str) -> tuple[str, datetime] | None:
        """SSM Parameter Store에서 암호화된 토큰 JSON을 조회하고 검증된 (토큰, 만료시각)을 반환한다."""
        # 1. SSM GetParameter 호출 (ParameterNotFound는 정상 캐시 미스, 기타 예외는 경고 후 폴백)
        try:
            client = self._get_ssm_client()
            response: Any = client.get_parameter(Name=parameter_name, WithDecryption=True)
        except Exception as exc:
            if _is_ssm_parameter_not_found(exc):
                return None
            self._logger.warning(f"KIS 토큰 SSM 캐시 조회 실패로 무시하고 재발급을 진행합니다: {exc}")
            return None

        # 2. 응답 JSON 파싱, account_digest 필수 일치 확인 및 공용 토큰 페이로드 검증
        try:
            raw_param = response.get("Parameter") if isinstance(response, dict) else None
            raw_value = raw_param.get("Value") if isinstance(raw_param, dict) else None
            if not isinstance(raw_value, str) or not raw_value.strip():
                raise ValueError("SSM 파라미터 응답의 Parameter.Value가 비어 있습니다.")
            cache_data = json.loads(raw_value)
            if not isinstance(cache_data, dict):
                raise TypeError("캐시 루트가 JSON 객체가 아닙니다.")
            if cache_data.get("account_digest") != self._account_digest:
                self._logger.info(
                    "KIS 토큰 SSM 캐시의 account_digest가 누락되었거나 현재 계정과 불일치해 무시합니다."
                )
                return None
            return _parse_token_cache_payload(cache_data)
        except (ValueError, TypeError) as exc:
            self._logger.warning(f"KIS 토큰 SSM 캐시 파싱 실패로 무시하고 재발급을 진행합니다: {exc}")
            return None

    def _put_ssm_token_sync(
        self,
        parameter_name: str,
        access_token: str,
        expires_at: datetime,
    ) -> None:
        """발급된 KIS 토큰과 계정 다이제스트를 SSM SecureString으로 덮어쓰기 저장한다."""
        # 1. JSON 직렬화 및 SSM PutParameter 호출 (실패 시 경고 후 메모리·파일 캐시 유지)
        try:
            payload = json.dumps(
                {
                    "account_digest": self._account_digest,
                    "access_token": access_token,
                    "expires_at": expires_at.isoformat(),
                },
                ensure_ascii=False,
            )
            client = self._get_ssm_client()
            client.put_parameter(
                Name=parameter_name,
                Value=payload,
                Type="SecureString",
                Overwrite=True,
            )
        except Exception as exc:
            self._logger.warning(f"KIS 토큰 SSM 캐시 저장 실패 (메모리·파일 캐시 유지): {exc}")

    def _save_file_cache(self, access_token: str, expires_at: datetime) -> None:
        """유효 토큰 상태를 소유자 전용 권한(0o600) 임시 파일로 원자적 교체 저장한다."""
        # 1. 대상 디렉토리 보장 및 mkstemp 임시 파일 작성 후 os.replace로 원자적 교체
        cache_dir = os.path.dirname(self._cache_file)
        tmp_path: str | None = None
        try:
            os.makedirs(cache_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".kis_token_tmp_", dir=cache_dir)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "access_token": access_token,
                        "expires_at": expires_at.isoformat(),
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            os.replace(tmp_path, self._cache_file)
            tmp_path = None
        except (OSError, TypeError, ValueError) as exc:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            self._logger.warning(f"KIS 토큰 파일 캐시 저장 실패 (메모리 캐시 유지): {exc}")


class UPBITAuthStrategy:
    """업비트(UPBIT) API 요청에 선택적으로 JWT를 서명하는 무상태 인증 전략.

    IAuthStrategy 프로토콜을 구조적으로 준수하며, API 키 쌍이 모두 설정된 경우에만
    HS256 JWT를 생성하고 미설정 시 공개 시세 조회용 빈 문자열("")을 반환한다.

    Attributes:
        access_key (str | None): UPBIT API 액세스 키 (미설정 시 None).
        secret_key (str | None): UPBIT API 시크릿 키 (미설정 시 None).
    """

    def __init__(self, upbit_settings: UPBITSettings) -> None:
        """UPBITAuthStrategy 인스턴스를 초기화한다.

        Args:
            upbit_settings (UPBITSettings): 검증 완료된 UPBIT API 시크릿 설정 모델.
        """
        # 1. 선택적 UPBIT API 자격증명 바인딩
        self.access_key: str | None = (
            upbit_settings.api_key.get_secret_value()
            if upbit_settings.api_key is not None
            else None
        )
        self.secret_key: str | None = (
            upbit_settings.secret_key.get_secret_value()
            if upbit_settings.secret_key is not None
            else None
        )

    async def get_token(self, http_client: IHttpClient) -> str:
        """자격증명이 모두 설정된 경우 요청별 Nonce를 포함한 Bearer HS256 JWT를 생성한다.

        Args:
            http_client (IHttpClient): IAuthStrategy 프로토콜 규격 준수용 HTTP 클라이언트.

        Returns:
            str: 자격증명 설정 시 "Bearer {jwt_token}", 미설정 시 빈 문자열("").
        """
        # 1. 공개 시세 조회(키 미설정) 시 PyJWT 임포트 없이 빈 문자열 반환
        if self.access_key is None or self.secret_key is None:
            return ""

        # 2. Nonce 페이로드 조립 및 HS256 JWT 서명 생성 (UPBIT 전용 지연 임포트로 KIS 결합 차단)
        import jwt

        payload = {
            "access_key": self.access_key,
            "nonce": str(uuid.uuid4()),
        }
        jwt_token = jwt.encode(payload, self.secret_key, algorithm="HS256")
        return f"Bearer {jwt_token}"


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _normalize_optional_str(value: str | None) -> str | None:
    """선택 문자열의 앞뒤 공백을 제거하고 빈 값이면 None을 반환한다."""
    # 1. None 또는 공백 전용 문자열을 None으로 정규화
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _is_expired_at(expires_at: datetime) -> bool:
    """토큰 만료 시각이 KST 기준 60분 갱신 버퍼 이내인지 판정한다."""
    # 1. 현재 KST 시각 + 60분 버퍼와 만료 시각 비교
    return datetime.now(KST_TIMEZONE) + timedelta(minutes=60) > expires_at


def _parse_token_cache_payload(cache_data: Any) -> tuple[str, datetime]:
    """토큰 캐시 JSON 객체에서 비공백 access_token과 타임존 포함 expires_at을 추출한다."""
    # 1. 루트 매핑 타입 및 필수 필드 유효성 확인
    if not isinstance(cache_data, dict):
        raise TypeError("캐시 파일 루트가 JSON 객체가 아닙니다.")

    cached_token = cache_data.get("access_token")
    expires_at_str = cache_data.get("expires_at")
    if (
        not isinstance(cached_token, str)
        or not cached_token.strip()
        or not isinstance(expires_at_str, str)
    ):
        raise ValueError("캐시의 access_token 또는 expires_at 필드가 유효하지 않습니다.")

    # 2. ISO-8601 만료 시각 파싱 및 naive datetime KST 보정
    parsed_dt = datetime.fromisoformat(expires_at_str)
    resolved_expires_at = (
        parsed_dt.replace(tzinfo=KST_TIMEZONE) if parsed_dt.tzinfo is None else parsed_dt
    )
    return cached_token.strip(), resolved_expires_at


def _is_ssm_parameter_not_found(exc: Exception) -> bool:
    """예외 응답 페이로드가 SSM ParameterNotFound 오류인지 판별한다."""
    # 1. botocore 비의존 검사로 response.Error.Code == "ParameterNotFound" 여부 확인
    response = getattr(exc, "response", None)
    if not isinstance(response, Mapping):
        return False
    error = response.get("Error")
    return isinstance(error, Mapping) and error.get("Code") == "ParameterNotFound"


def _acquire_file_lock(
    lock_file: Path,
    logger: logging.Logger,
    cancel_event: threading.Event | None = None,
) -> int | None:
    """전용 락 파일에 POSIX 배타 락(fcntl.flock)을 획득하고 열린 파일 디스크립터를 반환한다."""
    # 1. 비-POSIX 플랫폼이거나 진입 시 이미 취소된 경우 파일 락 생략
    if fcntl is None or (cancel_event is not None and cancel_event.is_set()):
        return None

    # 2. 락 파일 디렉토리 보장 및 소유자 전용 권한(0o600) 오픈 후 배타 락 획득
    fd: int | None = None
    try:
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        if cancel_event is not None and cancel_event.is_set():
            _release_file_lock(fd)
            return None
        return fd
    except OSError as exc:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        logger.warning(f"KIS 토큰 파일 락 획득 실패로 프로세스 내 락만 사용합니다: {exc}")
        return None


def _release_orphaned_lock(done_task: asyncio.Task[int | None]) -> None:
    """비동기 취소 이후 늦게 완료된 파일 락 획득 태스크의 잔여 fd를 즉시 반납한다."""
    # 1. 취소·예외 태스크는 무시하고 정상 반환된 fd만 즉시 해제
    if done_task.cancelled() or done_task.exception() is not None:
        return
    late_fd = done_task.result()
    if late_fd is not None:
        _release_file_lock(late_fd)


def _release_file_lock(lock_fd: int) -> None:
    """획득된 POSIX 파일 락을 해제하고 파일 디스크립터를 안전하게 닫는다."""
    # 1. 배타 락 해제 후 예외 여부와 무관하게 파일 디스크립터 정리
    try:
        if fcntl is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            pass
