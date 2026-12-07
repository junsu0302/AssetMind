"""애플리케이션 전역 구조화 로깅(JSON·ANSI 컬러 콘솔) 및 Request ID 컨텍스트 관리 모듈."""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import sys
import threading
import uuid
from contextlib import suppress
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from src.common.sanitize import mask_sensitive_text, sanitize_value
from src.exceptions import AriaError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
CTX_KEY_REQUEST_ID: str = "request_id"  # ContextVar 기반 요청 추적 ID 키
DEFAULT_ENCODING: str = "utf-8"  # 로그 파일 한글 깨짐 방지 인코딩
HOSTNAME: str = socket.gethostname()  # 분산 노드 식별용 호스트명
KST_TIMEZONE: timezone = timezone(timedelta(hours=9))  # 한국 표준시(UTC+9) 타임존 오프셋
request_id_ctx: ContextVar[str] = ContextVar(
    CTX_KEY_REQUEST_ID, default="system"
)  # 비동기 태스크·스레드 간 Request ID 격리용 ContextVar


# ==============================================================================
# Public API Classes
# ==============================================================================
class ContextFilter(logging.Filter):
    """LogRecord에 현재 실행 컨텍스트의 Request ID와 한국 표준시(KST)를 주입하는 필터."""

    def filter(self, record: logging.LogRecord) -> bool:
        """LogRecord에 request_id 및 korean_time 속성을 부착한다.

        Args:
            record (logging.LogRecord): 로깅 파이프라인을 통과 중인 현재 로그 레코드.

        Returns:
            bool: 로그 레코드 통과 허용 여부(항상 True).
        """
        # 1. ContextVar에서 현재 실행 컨텍스트의 Request ID 주입
        record.request_id = request_id_ctx.get()

        # 2. 모든 포매터가 재사용할 수 있도록 KST 시각 문자열 사전 계산
        dt_kst = datetime.fromtimestamp(record.created, tz=KST_TIMEZONE)
        record.korean_time = dt_kst.strftime("%Y-%m-%d %H:%M:%S")
        return True


class ConsoleNoiseFilter(logging.Filter):
    """컬러 콘솔 출력에서 데코레이터 생명주기(START/END) 노이즈 로그를 차단하는 필터."""

    def filter(self, record: logging.LogRecord) -> bool:
        """INFO 레벨의 데코레이터 START/END 패턴을 콘솔 출력에서 제외한다.

        Args:
            record (logging.LogRecord): 검사 대상 로그 레코드.

        Returns:
            bool: 콘솔에 출력할 레코드이면 True, 필터링 대상이면 False.
        """
        # 1. INFO 레벨의 log_decorator 생명주기 로그만 선별 차단
        if record.levelno == logging.INFO:
            msg = record.getMessage()
            if msg.endswith("] START") or "] END | Time:" in msg:
                return False
        return True


class JsonFormatter(logging.Formatter):
    """중앙 로그 수집기(ELK/CloudWatch/Datadog) 적재용 구조화 JSON 포매터."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        """로그 생성 시각을 UTC 기반 ISO 8601 문자열로 변환한다.

        Args:
            record (logging.LogRecord): 현재 로그 레코드.
            datefmt (str | None, optional): 표준 Formatter 인터페이스 호환용 미사용 인자.

        Returns:
            str: ``YYYY-MM-DDTHH:MM:SS.mmmmmmZ`` 형식의 UTC 타임스탬프.
        """
        # 1. UTC 기준 ISO 8601 포맷 변환
        dt = datetime.fromtimestamp(record.created, tz=UTC)
        return dt.isoformat().replace("+00:00", "Z")

    def format(self, record: logging.LogRecord) -> str:
        """LogRecord를 구조화된 단일 라인 JSON 문자열로 직렬화한다.

        Args:
            record (logging.LogRecord): 직렬화할 로그 레코드.

        Returns:
            str: JSON 직렬화된 로그 페이로드 문자열.
        """
        # 1. 표준 메타데이터 조립 (fork 워커 안전성을 위해 record.process 사용)
        log_record: dict[str, Any] = {
            "time": self.formatTime(record),
            "korean_time": getattr(record, "korean_time", "unknown"),
            "level": record.levelname,
            "name": record.name,
            "message": mask_sensitive_text(record.getMessage()),
            "request_id": getattr(record, "request_id", "unknown"),
            "file": record.filename,
            "line": record.lineno,
            "host": HOSTNAME,
            "pid": record.process,
        }

        # 2. 예외 정보 존재 시 민감 정보 마스킹 후 AriaError 구조화 필드 또는 스택 트레이스 병합
        if record.exc_info:
            _, exc_value, _ = record.exc_info
            if isinstance(exc_value, AriaError):
                log_record.update(sanitize_value(exc_value.to_dict()))
                log_record["stack_trace"] = mask_sensitive_text(
                    self.formatException(record.exc_info)
                )
            else:
                log_record["exception"] = mask_sensitive_text(
                    self.formatException(record.exc_info)
                )

        # 3. 직렬화 불가 객체에도 프로세스가 중단되지 않도록 Fail-Safe 직렬화 수행
        try:
            return json.dumps(log_record, ensure_ascii=False, default=_safe_json_default)
        except (TypeError, ValueError, OverflowError):
            return json.dumps(
                {
                    "level": "ERROR",
                    "message": "치명적 오류: 로그 메시지 직렬화 실패",
                    "raw_message": mask_sensitive_text(str(record.getMessage())),
                },
                ensure_ascii=False,
            )


class ColorFormatter(logging.Formatter):
    """로컬 개발 및 터미널 모니터링 가독성을 높이는 ANSI 컬러 텍스트 포매터."""

    COLORS: ClassVar[dict[str, str]] = {
        "DEBUG": "\033[90m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[1;31m",
    }
    RESET: ClassVar[str] = "\033[0m"
    DIM: ClassVar[str] = "\033[90m"
    SUMMARY_COLOR: ClassVar[str] = "\033[1;94m"

    def format(self, record: logging.LogRecord) -> str:
        """로그 레코드에 레벨별 ANSI 색상과 요약 포맷을 적용한다.

        Args:
            record (logging.LogRecord): 포매팅할 로그 레코드.

        Returns:
            str: 터미널 출력용 ANSI 컬러 포맷 문자열.
        """
        # 1. 시간·레벨·모듈명·Request ID 헤더 조립
        color = self.COLORS.get(record.levelname, self.RESET)
        time_str = f"{self.DIM}[{getattr(record, 'korean_time', '')}]{self.RESET}"
        level_str = f"{color}{record.levelname:^7}{self.RESET}"

        short_name = record.name.split(".")[-1]
        pascal_name = _format_name_to_pascal(short_name)
        name_str = f"{pascal_name:<20}"

        raw_req_id = getattr(record, "request_id", "system")
        short_req_id = raw_req_id[:8] if raw_req_id != "system" else "system"
        req_id = f"{self.DIM}[{short_req_id:^8}]{self.RESET}"

        # 2. 민감 정보 마스킹 및 WARNING 이상 메시지의 Raw 딕셔너리 노이즈 정리·길이 제한
        msg = mask_sensitive_text(record.getMessage())
        if record.levelno >= logging.WARNING:
            msg = re.sub(
                r"\{'?error_type'?:\s*['\"]([^'\"]+)['\"],\s*'?message'?:\s*['\"]([^'\"]+)['\"].*?(?:\}|$)",
                r"[\1] \2",
                msg,
            )
            if " | Details: " in msg:
                msg = msg.split(" | Details: ")[0]
            if len(msg) > 100:
                msg = msg[:100] + "..."
            msg += f" {self.DIM}(상세 내용은 JSON 파일 참조){self.RESET}"

        # 3. 레벨별 하이라이팅 적용 (요약/리포트 강조)
        if record.levelno >= logging.WARNING:
            msg = f"{color}{msg}{self.RESET}"
        elif record.levelno == logging.INFO and ("요약" in msg or "리포트" in msg):
            msg = f"{self.SUMMARY_COLOR}{msg}{self.RESET}"

        return f"{time_str} {level_str} | {name_str} | {req_id} {msg}"


class LogManager:
    """애플리케이션 전역 로거와 핸들러 생명주기를 관리하는 스레드 안전 싱글톤 매니저."""

    _instance: ClassVar[LogManager | None] = None
    _initialized: ClassVar[bool] = False
    _lock: ClassVar[threading.RLock] = threading.RLock()

    def __new__(cls) -> Self:
        """Double-Checked Locking으로 단일 LogManager 인스턴스를 반환한다."""
        # 1. 스레드 안전 싱글톤 생성
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance  # type: ignore[return-value]

    def __init__(self) -> None:
        """최초 생성 시 환경변수 기본값으로 콘솔·파일 핸들러를 초기화한다."""
        # 1. 중복 초기화 방지 (Double-Checked Locking)
        if type(self)._initialized:
            return

        with type(self)._lock:
            if type(self)._initialized:
                return
            self._init_defaults()
            self._rebuild_handlers()
            type(self)._initialized = True

    def _init_defaults(self) -> None:
        """환경변수 기반 기본 로깅 속성과 루트 태스크 로거를 바인딩한다."""
        # 1. 환경변수 폴백 기본 설정 로드
        self.task_name: str = os.getenv("LOG_TASK_NAME", "APP")
        self.log_level: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
        self.log_dir_path: str = os.getenv("LOG_DIR", "logs")
        self.log_filename: str = os.getenv("LOG_FILENAME", "app.log")
        self.enable_file_handler: bool = True
        self.console_format: Literal["color", "json"] = "color"
        self.logger: logging.Logger = logging.getLogger(self.task_name)

    def _rebuild_handlers(self) -> None:
        """기존 핸들러를 안전 종료·제거한 뒤 현재 정책으로 콘솔 및 선택적 파일 핸들러를 재구성한다."""
        # 1. 기존 핸들러 안전 해제 및 로그 레벨 검증·전파 정책 설정
        if self.log_level not in logging.getLevelNamesMapping():
            raise ValueError(f"지원하지 않는 로그 레벨입니다: {self.log_level!r}")
        _clear_logger_handlers(self.logger)
        self.logger.setLevel(self.log_level)
        self.logger.propagate = False

        # 2. 선택된 포맷(color/json)으로 콘솔 핸들러 부착
        ctx_filter = ContextFilter()
        console_handler = _build_console_handler(self.console_format, ctx_filter)
        self.logger.addHandler(console_handler)

        # 3. 파일 핸들러 활성화 시에만 디렉토리 생성 및 JSON 로테이팅 핸들러 부착
        if self.enable_file_handler:
            self._setup_file_handler(JsonFormatter(), ctx_filter)

    def _setup_file_handler(
        self,
        formatter: logging.Formatter,
        filter_: logging.Filter,
    ) -> None:
        """일자별 롤링 JSON 파일 핸들러를 생성하여 로거에 부착한다."""
        # 1. 로그 디렉토리 생성 및 자정 기준 7일 보관 로테이팅 핸들러 구성
        log_dir = Path(self.log_dir_path)
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file_path = log_dir / self.log_filename
            file_handler = TimedRotatingFileHandler(
                filename=log_file_path,
                when="midnight",
                interval=1,
                backupCount=7,
                encoding=DEFAULT_ENCODING,
            )
            file_handler.setFormatter(formatter)
            file_handler.addFilter(filter_)
            self.logger.addHandler(file_handler)
        except OSError as exc:
            # 파일 권한·경로 오류 시에도 메인 파이프라인이 중단되지 않도록 stderr 기록 후 계속 진행
            sys.stderr.write(f"[LogManager] 치명적 오류: 파일 핸들러 설정 실패. {exc}\n")

    @classmethod
    def configure(
        cls,
        *,
        level: str | None = None,
        log_dir: Path | str | None = None,
        filename: str | None = None,
        enable_file_handler: bool | None = None,
        console_format: Literal["color", "json"] | None = None,
    ) -> None:
        """런타임 로깅 정책을 갱신하고 기존 핸들러를 안전하게 재바인딩한다.

        Args:
            level (str | None, optional): 로그 레벨명(예: "DEBUG", "INFO").
            log_dir (Path | str | None, optional): 로그 파일 저장 디렉토리 경로.
            filename (str | None, optional): 로그 파일명.
            enable_file_handler (bool | None, optional): 파일 핸들러 생성 여부.
                False로 지정하면 파일 디렉토리 및 파일 핸들러를 생성하지 않는다.
            console_format (Literal["color", "json"] | None, optional): 콘솔 출력 포맷.

        Raises:
            ValueError: 지원하지 않는 ``console_format`` 또는 유효하지 않은 ``level``이 전달된 경우.
        """
        # 1. 상태 변이 전 입력 인자 사전 검증
        normalized_level: str | None = None
        if level is not None:
            normalized_level = level.strip().upper()
            if normalized_level not in logging.getLevelNamesMapping():
                raise ValueError(f"지원하지 않는 로그 레벨입니다: {level!r}")

        if console_format is not None and console_format not in ("color", "json"):
            raise ValueError(
                f"지원하지 않는 console_format입니다: {console_format!r} (허용: 'color', 'json')"
            )

        # 2. 락 내부에서 인스턴스 확보·정책 반영·핸들러 안전 재바인딩 수행
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._init_defaults()
            elif not cls._initialized:
                cls._instance._init_defaults()

            manager = cls._instance
            if normalized_level is not None:
                manager.log_level = normalized_level
            if log_dir is not None:
                manager.log_dir_path = str(log_dir)
            if filename is not None:
                manager.log_filename = filename
            if enable_file_handler is not None:
                manager.enable_file_handler = enable_file_handler
            if console_format is not None:
                manager.console_format = console_format

            manager._rebuild_handlers()
            cls._initialized = True

    @classmethod
    def reset(cls) -> None:
        """테스트 격리를 위해 등록된 핸들러를 종료·해제하고 싱글톤 상태를 초기화한다."""
        # 1. 락 내부에서 기존 루트 로거 핸들러 해제 및 싱글톤 참조 초기화
        with cls._lock:
            if cls._instance is not None:
                _clear_logger_handlers(cls._instance.logger)
            cls._instance = None
            cls._initialized = False

    @classmethod
    def get_logger(cls, name: str | None = None) -> logging.Logger:
        """초기화된 루트 태스크 로거 또는 하위 모듈 Child 로거를 반환한다.

        Args:
            name (str | None, optional): 하위 모듈 식별용 로거 이름.

        Returns:
            logging.Logger: 사용할 준비가 완료된 로거 인스턴스.
        """
        # 1. 싱글톤 초기화 보장 후 선택적 Child 로거 반환
        manager = cls()
        if name:
            return manager.logger.getChild(name)
        return manager.logger

    @staticmethod
    def set_context(request_id: str | None = None) -> str:
        """현재 실행 컨텍스트(ContextVar)에 고유 Request ID를 바인딩한다.

        Args:
            request_id (str | None, optional): 명시적 요청 ID. 미지정 시 UUID4를 생성한다.

        Returns:
            str: 컨텍스트에 설정된 Request ID 문자열.
        """
        # 1. 요청 ID 미지정 시 UUID4 발급 후 ContextVar 갱신
        resolved_id = request_id or str(uuid.uuid4())
        request_id_ctx.set(resolved_id)
        return resolved_id


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _format_name_to_pascal(name: str) -> str:
    """스네이크 케이스 모듈명을 콘솔 표시용 파스칼 케이스로 변환한다."""
    # 1. 언더스코어 구분 단어를 파스칼 케이스로 결합
    if "_" in name:
        return "".join(word.capitalize() for word in name.split("_"))
    return name[0].upper() + name[1:] if name else name


def _safe_json_default(value: Any) -> str:
    """json.dumps의 default 콜백에서 비직렬화 객체를 안전하게 문자열로 변환한다."""
    # 1. str() 변환 시도 후 실패 시 클래스명 요약 문자열 폴백
    try:
        return str(value)
    except (TypeError, ValueError, AttributeError, RuntimeError):
        return f"<unserializable {type(value).__name__}>"


def _clear_logger_handlers(logger: logging.Logger) -> None:
    """로거에 부착된 모든 핸들러를 안전하게 닫고 제거한다."""
    # 1. 복사본을 순회하며 핸들러 분리 및 리소스(파일 디스크립터) 해제
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        with suppress(OSError, ValueError):
            handler.close()


def _build_console_handler(
    console_format: Literal["color", "json"],
    ctx_filter: logging.Filter,
) -> logging.StreamHandler[Any]:
    """지정된 콘솔 포맷(color/json)과 컨텍스트 필터가 적용된 stdout 핸들러를 생성한다."""
    # 1. stdout 스트림 핸들러 생성 및 포맷별 포매터·노이즈 필터 조합
    console_handler: logging.StreamHandler[Any] = logging.StreamHandler(sys.stdout)
    console_handler.addFilter(ctx_filter)
    if console_format == "json":
        console_handler.setFormatter(JsonFormatter())
    else:
        console_handler.setFormatter(ColorFormatter())
        console_handler.addFilter(ConsoleNoiseFilter())
    return console_handler
