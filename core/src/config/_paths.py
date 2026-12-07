"""설정 로더와 시크릿 모델이 공유하는 프로젝트 루트·환경 파일 경로 탐색 유틸리티를 제공한다."""

from pathlib import Path


# ==============================================================================
# Public API Functions
# ==============================================================================
def find_project_root(anchor_file: Path | None = None) -> Path | None:
    """pyproject.toml 마커를 기준으로 프로젝트 루트 디렉토리를 상향 탐색한다.

    Args:
        anchor_file (Path | None, optional): 탐색 시작 기준 파일 또는 디렉토리 경로.
            None이면 현재 모듈 파일 위치를 기준으로 사용한다.

    Returns:
        Path | None: pyproject.toml이 위치한 프로젝트 루트 경로. 미발견 시 None.
    """
    # 1. 탐색 기준 경로 확정
    resolved_anchor = (anchor_file or Path(__file__)).resolve()
    candidates = (resolved_anchor, *resolved_anchor.parents) if resolved_anchor.is_dir() else resolved_anchor.parents

    # 2. 상위 디렉토리 중 pyproject.toml 파일이 존재하는 첫 경로 반환
    return next((parent for parent in candidates if (parent / "pyproject.toml").is_file()), None)


def resolve_env_file() -> Path | str:
    """프로젝트 루트 기준 .env 절대 경로를 반환하고 루트 미발견 시 기본 상대 경로로 폴백한다.

    Returns:
        Path | str: 프로젝트 루트 내 .env 경로 또는 컨테이너·배포 환경 폴백 문자열(".env").
    """
    # 1. 프로젝트 루트 탐색 후 .env 경로 조립
    project_root = find_project_root()
    if project_root is not None:
        return project_root / ".env"

    # 2. pyproject.toml 부재 환경에서는 OS 환경변수 중심으로 안전 폴백
    return ".env"
