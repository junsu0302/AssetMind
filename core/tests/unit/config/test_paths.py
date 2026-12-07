"""src.config._paths 모듈(find_project_root · resolve_env_file)의 단위 테스트."""

from pathlib import Path

import pytest

from src.config import find_project_root
from src.config._paths import resolve_env_file


def test_find_project_root_resolves_from_nested_file_and_root_dir(tmp_path: Path) -> None:
    # 준비 (Arrange)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    nested_file = tmp_path / "src" / "config" / "loader.py"
    nested_file.parent.mkdir(parents=True)
    nested_file.write_text("", encoding="utf-8")

    # 실행 (Act)
    from_file = find_project_root(anchor_file=nested_file)
    from_root_dir = find_project_root(anchor_file=tmp_path)

    # 검증 (Assert)
    assert from_file == tmp_path.resolve()
    assert from_root_dir == tmp_path.resolve()


def test_find_project_root_skips_directory_named_pyproject_and_finds_outer_file(tmp_path: Path) -> None:
    # 준비 (Arrange) — 상위 디렉토리에 진짜 pyproject.toml 파일, 하위에 동명 디렉토리 배치
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'outer'\n", encoding="utf-8")
    inner_dir = tmp_path / "inner"
    (inner_dir / "pyproject.toml").mkdir(parents=True)
    child_dir = inner_dir / "sub"
    child_dir.mkdir()

    # 실행 (Act)
    result = find_project_root(anchor_file=child_dir)

    # 검증 (Assert) — 디렉토리 마커를 건너뛰고 실제 파일 마커가 있는 상위 루트 반환
    assert result == tmp_path.resolve()


def test_find_project_root_returns_none_when_no_marker_in_ancestors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 상위 경로에 pyproject.toml이 절대 없는 격리 상태 강제
    child_dir = tmp_path / "isolated_no_marker"
    child_dir.mkdir()
    orig_is_file = Path.is_file

    def _isolated_is_file(self: Path) -> bool:
        if self.name == "pyproject.toml":
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _isolated_is_file)

    # 실행 (Act)
    result = find_project_root(anchor_file=child_dir)

    # 검증 (Assert) — 마커 부재 시 무조건 None 반환
    assert result is None


def test_resolve_env_file_uses_project_root_when_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    monkeypatch.setattr("src.config._paths.find_project_root", lambda: tmp_path)

    # 실행 (Act)
    resolved = resolve_env_file()

    # 검증 (Assert)
    assert resolved == tmp_path / ".env"


def test_resolve_env_file_falls_back_to_relative_dotenv_when_root_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    monkeypatch.setattr("src.config._paths.find_project_root", lambda: None)

    # 실행 (Act)
    resolved = resolve_env_file()

    # 검증 (Assert)
    assert resolved == ".env"
