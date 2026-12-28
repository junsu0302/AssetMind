"""src.config.config 모듈(load_config)의 완전 격리 단위 테스트."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from src.config import ConfigManager, load_config
from src.exceptions import ConfigErrorCode, ConfigurationError

# ==============================================================================
# Fixtures & Minimal Synthetic YAML Helpers
# ==============================================================================
# 기본값("app.log")과 다른 filename("custom.log")을 사용해 깊은 병합 시 형제 키 보존을 검증
MINIMAL_GLOBAL_YAML: str = """\
global:
  logging:
    level: "INFO"
    filename: "custom.log"
  seed: 42
  storage:
    backends:
      s3:
        type: "s3"
        region: "ap-northeast-2"
    datasets:
      bronze:
        backend: "s3"
        bucket_name: "dev-bronze"
        prefix: "bronze"
        format: "json"
        compression: "zstd"
      silver:
        backend: "s3"
        bucket_name: "dev-silver"
        prefix: "silver"
        format: "parquet"
        compression: "snappy"
      gold:
        backend: "s3"
        bucket_name: "dev-gold"
        prefix: "gold"
        format: "parquet"
        compression: "snappy"
"""

MINIMAL_DEV_YAML: str = """\
global:
  logging:
    level: "DEBUG"
"""

MINIMAL_PROD_YAML: str = """\
global:
  logging:
    level: "WARNING"
"""

MINIMAL_FEATURE_YAML: str = """\
feature:
  target:
    enabled: true
    source_price: "kospi_close"
    target_name: "target_20d"
    forecast_horizon_days: 20
    regime_window_days: 60
    clamp_sigma: 3.0
  features:
    - task_name: "CalendarSeasonality"
      enabled: true
      params:
        enable_cyclical_month_encoding: true
        period_end_threshold_days: 3
"""


def _write_yaml(path: Path, content: str) -> Path:
    """테스트용 YAML 파일을 부모 디렉토리와 함께 생성한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def isolated_config_dir(tmp_path: Path) -> Path:
    """최소 global.yaml과 dev/prod 환경 오버라이드만 포함한 격리 설정 디렉토리."""
    config_root = tmp_path / "configs"
    _write_yaml(config_root / "global.yaml", MINIMAL_GLOBAL_YAML)
    _write_yaml(config_root / "env" / "dev.yaml", MINIMAL_DEV_YAML)
    _write_yaml(config_root / "env" / "prod.yaml", MINIMAL_PROD_YAML)
    return config_root


# ==============================================================================
# 1. config_dir · env 우선순위 및 경로 안전성 검증
# ==============================================================================
def test_config_dir_env_precedence_and_deep_merge_preserves_siblings(
    isolated_config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    alt_dir = tmp_path / "alt_configs"
    _write_yaml(alt_dir / "global.yaml", MINIMAL_GLOBAL_YAML.replace("seed: 42", "seed: 7"))
    _write_yaml(alt_dir / "env" / "dev.yaml", MINIMAL_DEV_YAML)
    _write_yaml(alt_dir / "env" / "prod.yaml", MINIMAL_PROD_YAML)
    monkeypatch.setenv("APP_CONFIG_DIR", str(alt_dir))
    monkeypatch.setenv("APP_ENV", "  prod  ")

    # 실행 (Act)
    from_env = load_config()
    from_explicit = load_config(env=" dev ", config_dir=str(isolated_config_dir))

    # 검증 (Assert) — 명시 인자 > OS 환경변수 및 비오버라이드 형제 키(filename) 보존
    assert from_env.env == "prod"
    assert from_env.global_config.seed == 7
    assert from_env.global_config.logging.level == "WARNING"
    assert from_env.global_config.logging.filename == "custom.log"
    assert from_explicit.env == "dev"
    assert from_explicit.global_config.seed == 42
    assert from_explicit.global_config.logging.level == "DEBUG"
    assert from_explicit.global_config.logging.filename == "custom.log"


def test_blank_app_env_and_app_config_dir_fall_back_to_defaults(
    isolated_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    monkeypatch.setenv("APP_ENV", "   ")
    monkeypatch.setenv("APP_CONFIG_DIR", "   ")
    monkeypatch.setattr("src.config.config.find_project_root", lambda: isolated_config_dir.parent)

    # 실행 (Act)
    cfg = load_config()

    # 검증 (Assert)
    assert cfg.env == "dev"
    assert cfg.global_config.logging.level == "DEBUG"


@pytest.mark.parametrize("bad_dir", ["   ", 123])
def test_invalid_config_dir_input_raises_invalid_config_dir(bad_dir: Any) -> None:
    # 준비 (Arrange) — parametrize 비정상 config_dir 입력 사용
    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(config_dir=bad_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.INVALID_CONFIG_DIR


def test_missing_or_non_directory_config_dir_raises_invalid_config_dir(tmp_path: Path) -> None:
    # 준비 (Arrange)
    missing_dir = tmp_path / "missing_dir"
    plain_file = tmp_path / "plain.txt"
    plain_file.write_text("x", encoding="utf-8")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_missing:
        load_config(config_dir=missing_dir)
    with pytest.raises(ConfigurationError) as exc_file:
        load_config(config_dir=plain_file)

    # 검증 (Assert)
    assert exc_missing.value.error_code == ConfigErrorCode.INVALID_CONFIG_DIR
    assert exc_file.value.error_code == ConfigErrorCode.INVALID_CONFIG_DIR


def test_missing_project_root_raises_project_root_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    # 준비 (Arrange)
    monkeypatch.setattr("src.config.config.find_project_root", lambda: None)

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config()

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.PROJECT_ROOT_NOT_FOUND


@pytest.mark.parametrize("bad_env", ["   ", 123, "../global", "dev\x00"])
def test_invalid_or_traversal_env_raises_invalid_env(
    isolated_config_dir: Path,
    bad_env: Any,
) -> None:
    # 준비 (Arrange) — parametrize 비정상·경로 탐색 env 입력 사용
    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(env=bad_env, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.INVALID_ENV


def test_traversal_via_app_env_is_blocked(
    isolated_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange)
    monkeypatch.setenv("APP_ENV", "../global")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.INVALID_ENV


# ==============================================================================
# 2. 도메인 선택 · 승격 폴더 · 심볼릭 링크 · 비표준 .yml 처리
# ==============================================================================
def test_domains_selection_auto_discover_empty_and_deduplication(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "feature.yaml", MINIMAL_FEATURE_YAML)
    (isolated_config_dir / "dataset").mkdir()

    # 실행 (Act)
    auto_cfg = load_config(config_dir=isolated_config_dir)
    global_only_cfg = load_config(domains=[], config_dir=isolated_config_dir)
    dedup_cfg = load_config(domains=["feature", "feature"], config_dir=isolated_config_dir)

    # 검증 (Assert) — 빈 도메인 폴더는 자동 탐색 시 None으로 스킵됨
    assert auto_cfg.feature is not None
    assert auto_cfg.pipeline is None
    assert auto_cfg.dataset is None
    assert auto_cfg.model is None
    assert global_only_cfg.feature is None
    assert dedup_cfg.feature is not None
    assert dedup_cfg.feature.target.target_name == "target_20d"


@pytest.mark.parametrize("bad_domains", ["feature", {"feature"}, ["unknown_domain"]])
def test_invalid_domains_argument_raises_invalid_domains(
    isolated_config_dir: Path,
    bad_domains: Any,
) -> None:
    # 준비 (Arrange) — parametrize 비정상 domains 입력 사용
    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(domains=bad_domains, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.INVALID_DOMAINS


def test_missing_global_config_raises_domain_not_found(tmp_path: Path) -> None:
    # 준비 (Arrange)
    empty_dir = tmp_path / "no_global"
    _write_yaml(empty_dir / "env" / "dev.yaml", MINIMAL_DEV_YAML)

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(config_dir=empty_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND


def test_missing_or_empty_explicit_domain_raises_domain_not_found(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    (isolated_config_dir / "dataset").mkdir()

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_missing:
        load_config(domains=["feature"], config_dir=isolated_config_dir)
    with pytest.raises(ConfigurationError) as exc_empty_dir:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_missing.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND
    assert exc_missing.value.details["key_name"] == "feature"
    assert exc_empty_dir.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND
    assert exc_empty_dir.value.details["key_name"] == "dataset"


def test_promoted_folder_recursive_merge_skips_empty_yaml_and_ignores_root_yml(tmp_path: Path) -> None:
    # 준비 (Arrange) — global/·dataset/ 승격 폴더 및 도메인명과 동일한 루트 구버전 model.yml 공존
    config_root = tmp_path / "configs"
    _write_yaml(config_root / "global" / "01_base.yaml", "global:\n  seed: 99\n")
    _write_yaml(config_root / "global" / "02_log.yaml", "global:\n  logging:\n    level: 'INFO'\n")
    _write_yaml(config_root / "global" / "03_empty.yaml", "# comment only\n")
    _write_yaml(config_root / "dataset" / "sub" / "a.yaml", "dataset:\n  split:\n    train: 0.8\n")
    _write_yaml(config_root / "dataset" / "sub" / "b.yaml", "dataset:\n  split:\n    test: 0.2\n")
    _write_yaml(config_root / "model.yml", "broken: [unclosed\n")
    _write_yaml(config_root / "env" / "dev.yaml", MINIMAL_DEV_YAML)

    # 실행 (Act)
    auto_cfg = load_config(config_dir=config_root)
    with pytest.raises(ConfigurationError) as exc_legacy_only:
        load_config(domains=["model"], config_dir=config_root)

    # 검증 (Assert) — 루트 model.yml은 자동 탐색·명시 로드 모두에서 무시됨
    assert auto_cfg.global_config.seed == 99
    assert auto_cfg.global_config.logging.level == "DEBUG"
    assert auto_cfg.dataset == {"split": {"train": 0.8, "test": 0.2}}
    assert auto_cfg.model is None
    assert exc_legacy_only.value.error_code == ConfigErrorCode.DOMAIN_NOT_FOUND


def test_ambiguous_single_file_and_folder_raises_error(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "dataset.yaml", "dataset:\n  a: 1\n")
    _write_yaml(isolated_config_dir / "dataset" / "b.yaml", "dataset:\n  b: 2\n")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.AMBIGUOUS_DOMAIN_CONFIG


def test_misplaced_yml_inside_promoted_folder_raises_unsupported_extension(
    isolated_config_dir: Path,
) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "dataset" / "valid.yaml", "dataset:\n  a: 1\n")
    bad_yml = _write_yaml(isolated_config_dir / "dataset" / "sub" / "legacy.YML", "dataset:\n  b: 2\n")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.UNSUPPORTED_YAML_EXTENSION
    assert exc_info.value.details["file_path"] == str(bad_yml)


def test_sibling_key_conflict_in_promoted_folder_raises_key_conflict(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "dataset" / "a.yaml", "dataset:\n  split:\n    ratio: 0.8\n")
    _write_yaml(isolated_config_dir / "dataset" / "b.yaml", "dataset:\n  split:\n    ratio: 0.7\n")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.KEY_CONFLICT
    assert exc_info.value.details["key_name"] == "dataset.split.ratio"


def test_domain_single_file_wrong_type_or_broken_symlink_raises_invalid_config_path(
    isolated_config_dir: Path,
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — single_file 위치에 디렉토리(dataset.yaml) 및 깨진 심볼릭 링크(model.yaml) 배치
    (isolated_config_dir / "dataset.yaml").mkdir()
    (isolated_config_dir / "model.yaml").symlink_to(tmp_path / "missing_target.yaml")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_dir:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)
    with pytest.raises(ConfigurationError) as exc_broken_link:
        load_config(domains=["model"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_dir.value.error_code == ConfigErrorCode.INVALID_CONFIG_PATH
    assert exc_broken_link.value.error_code == ConfigErrorCode.INVALID_CONFIG_PATH


def test_domain_dir_wrong_type_or_broken_symlink_raises_invalid_config_path(
    isolated_config_dir: Path,
    tmp_path: Path,
) -> None:
    # 준비 (Arrange) — domain_dir 위치에 일반 파일(dataset) 및 깨진 심볼릭 링크(model) 배치
    (isolated_config_dir / "dataset").write_text("not a dir", encoding="utf-8")
    (isolated_config_dir / "model").symlink_to(tmp_path / "missing_dir")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_file:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)
    with pytest.raises(ConfigurationError) as exc_broken_dir_link:
        load_config(domains=["model"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_file.value.error_code == ConfigErrorCode.INVALID_CONFIG_PATH
    assert exc_broken_dir_link.value.error_code == ConfigErrorCode.INVALID_CONFIG_PATH


def test_inner_broken_symlink_blocked_and_valid_symlink_allowed(
    isolated_config_dir: Path,
    tmp_path: Path,
) -> None:
    # 준비 (Arrange)
    broken_dir = isolated_config_dir / "dataset"
    broken_dir.mkdir()
    (broken_dir / "broken.yaml").symlink_to(tmp_path / "does_not_exist.yaml")

    valid_dir = isolated_config_dir / "model"
    valid_dir.mkdir()
    real_target = _write_yaml(
        tmp_path / "external_model.yaml",
        "model:\n  validation:\n    dsr:\n      min_probability: 0.85\n",
    )
    (valid_dir / "linked.yaml").symlink_to(real_target)

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_broken:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)
    valid_cfg = load_config(domains=["model"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_broken.value.error_code == ConfigErrorCode.INVALID_CONFIG_PATH
    assert valid_cfg.model is not None and valid_cfg.model.validation.dsr.min_probability == 0.85


# ==============================================================================
# 3. YAML 파싱 · 최상위 네임스페이스 · 환경 필터링 계약
# ==============================================================================
def test_missing_env_file_raises_file_not_found_with_cause(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    missing_env = "staging"

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(env=missing_env, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.FILE_NOT_FOUND
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)


def test_yaml_syntax_and_utf8_decode_errors_raise_yaml_load_error(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "env" / "broken.yaml", "global:\n  logging: [unclosed\n")
    bad_utf8 = isolated_config_dir / "env" / "badbytes.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_syntax:
        load_config(env="broken", config_dir=isolated_config_dir)
    with pytest.raises(ConfigurationError) as exc_utf8:
        load_config(env="badbytes", config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_syntax.value.error_code == ConfigErrorCode.YAML_LOAD_ERROR
    assert isinstance(exc_syntax.value.__cause__, yaml.YAMLError)
    assert exc_utf8.value.error_code == ConfigErrorCode.YAML_LOAD_ERROR
    assert isinstance(exc_utf8.value.__cause__, UnicodeDecodeError)


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "- item1\n- item2\n",
        "dataset:\n",
        "dataset: 'scalar_value'\n",
    ],
)
def test_invalid_domain_yaml_structure_raises_invalid_yaml_structure(
    isolated_config_dir: Path,
    bad_yaml: str,
) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "dataset.yaml", bad_yaml)

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.INVALID_YAML_STRUCTURE


def test_unexpected_namespace_in_domain_and_env_yaml_raises_invalid_namespace(
    isolated_config_dir: Path,
) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "dataset.yaml", "feature:\n  x: 1\n")
    _write_yaml(isolated_config_dir / "env" / "bad_ns.yaml", "unknown_section:\n  a: 1\n")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_domain:
        load_config(domains=["dataset"], config_dir=isolated_config_dir)
    with pytest.raises(ConfigurationError) as exc_env:
        load_config(env="bad_ns", domains=[], config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_domain.value.error_code == ConfigErrorCode.INVALID_NAMESPACE
    assert exc_env.value.error_code == ConfigErrorCode.INVALID_NAMESPACE


def test_env_yaml_scalar_section_rejected_and_empty_file_allowed(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "env" / "scalar.yaml", "global: 123\n")
    _write_yaml(isolated_config_dir / "env" / "empty.yaml", "# empty env file\n")

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_scalar:
        load_config(env="scalar", config_dir=isolated_config_dir)
    empty_cfg = load_config(env="empty", config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_scalar.value.error_code == ConfigErrorCode.INVALID_YAML_STRUCTURE
    assert empty_cfg.global_config.logging.level == "INFO"


def test_env_yaml_skips_null_sections_and_filters_inactive_namespaces(
    isolated_config_dir: Path,
) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "feature.yaml", MINIMAL_FEATURE_YAML)
    _write_yaml(
        isolated_config_dir / "env" / "dev.yaml",
        (
            "global:\n"
            "feature:\n"
            "  target:\n"
            "    enabled: false\n"
            "dataset:\n"
            "  injected: true\n"
        ),
    )

    # 실행 (Act)
    global_only = load_config(domains=[], config_dir=isolated_config_dir)
    auto_loaded = load_config(domains=None, config_dir=isolated_config_dir)

    # 검증 (Assert) — 비활성/미구축 네임스페이스는 env 파일에서 침묵 주입되지 않음
    assert global_only.global_config.logging.level == "INFO"
    assert global_only.feature is None
    assert global_only.dataset is None
    assert auto_loaded.feature is not None
    assert auto_loaded.feature.target.enabled is False
    assert auto_loaded.dataset is None


# ==============================================================================
# 4. 런타임 overrides 우선순위 · 신규 키 추가 · 충돌 차단 · 깊은 복사 격리
# ==============================================================================
def test_runtime_overrides_precedence_nested_dotted_keys_new_key_and_isolation(
    isolated_config_dir: Path,
) -> None:
    # 준비 (Arrange)
    _write_yaml(isolated_config_dir / "dataset.yaml", "dataset:\n  tags: ['base']\n")
    caller_tags = ["override_tag"]
    caller_overrides: dict[str, Any] = {
        "global": {"logging.level": "ERROR", "seed": 123},
        "dataset.tags": caller_tags,
        "dataset.added_key": "new_value",
    }

    # 실행 (Act)
    cfg = load_config(domains=["dataset"], overrides=caller_overrides, config_dir=isolated_config_dir)
    caller_tags.append("mutated_after_load")

    # 검증 (Assert) — overrides > env > base, 신규 키 주입, 형제 키 보존 및 호출자 가변 컬렉션 격리
    assert cfg.global_config.logging.level == "ERROR"
    assert cfg.global_config.logging.filename == "custom.log"
    assert cfg.global_config.seed == 123
    assert cfg.dataset == {"tags": ["override_tag"], "added_key": "new_value"}


def test_empty_overrides_is_noop(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    empty_overrides: dict[str, Any] = {}

    # 실행 (Act)
    cfg = load_config(overrides=empty_overrides, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert cfg.global_config.logging.level == "DEBUG"


@pytest.mark.parametrize(
    ("bad_overrides", "expected_key"),
    [
        (["global.seed=1"], None),
        ({"": 1}, None),
        ({"global..seed": 1}, "global..seed"),
        ({"global. logging.level": "ERROR"}, "global. logging.level"),
        ({"global": None}, "global"),
    ],
)
def test_invalid_overrides_syntax_or_type_raises_invalid_override(
    isolated_config_dir: Path,
    bad_overrides: Any,
    expected_key: str | None,
) -> None:
    # 준비 (Arrange) — parametrize 비정상 overrides 입력 및 기대 key_name 사용
    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(overrides=bad_overrides, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.INVALID_OVERRIDE
    assert exc_info.value.details.get("key_name") == expected_key


@pytest.mark.parametrize(
    "disallowed_overrides",
    [
        {"env": "prod"},
        {"feature.target.enabled": False},
    ],
)
def test_disallowed_or_inactive_namespace_override_is_blocked(
    isolated_config_dir: Path,
    disallowed_overrides: dict[str, Any],
) -> None:
    # 준비 (Arrange) — feature.yaml은 존재하나 domains=[]로 비활성화
    _write_yaml(isolated_config_dir / "feature.yaml", MINIMAL_FEATURE_YAML)

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(domains=[], overrides=disallowed_overrides, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.DISALLOWED_OVERRIDE_NAMESPACE


@pytest.mark.parametrize(
    ("conflicting_overrides", "expected_key"),
    [
        ({"global.seed": 1, "global": {"seed": 2}}, "global.seed"),
        ({"global.logging": "bad", "global.logging.level": "INFO"}, "global.logging"),
        ({"global.logging.level": "INFO", "global.logging": "bad"}, "global.logging"),
    ],
)
def test_duplicate_leaf_and_structural_override_conflicts_raise_override_conflict(
    isolated_config_dir: Path,
    conflicting_overrides: dict[str, Any],
    expected_key: str,
) -> None:
    # 준비 (Arrange) — parametrize 충돌 overrides 입력 사용
    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(overrides=conflicting_overrides, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.OVERRIDE_CONFLICT
    assert exc_info.value.details["key_name"] == expected_key


# ==============================================================================
# 5. 최종 스키마 래핑 · 불변성 · 무상태 재호출 독립성
# ==============================================================================
def test_schema_validation_failure_wraps_pydantic_error(isolated_config_dir: Path) -> None:
    # 준비 (Arrange)
    invalid_override = {"global.logging.level": "INVALID_LEVEL"}

    # 실행 (Act)
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(overrides=invalid_override, config_dir=isolated_config_dir)

    # 검증 (Assert)
    assert exc_info.value.error_code == ConfigErrorCode.SCHEMA_VALIDATION
    assert isinstance(exc_info.value.__cause__, ValidationError)


def test_load_config_is_stateless_across_repeated_env_calls(
    isolated_config_dir: Path,
) -> None:
    # 준비 (Arrange) — 격리 설정 디렉토리 픽스처 사용
    # 실행 (Act)
    dev_cfg = load_config(env="dev", config_dir=isolated_config_dir)
    prod_cfg = load_config(env="prod", config_dir=isolated_config_dir)

    # 검증 (Assert) — 호출 간 환경 상태가 오염되지 않음
    assert isinstance(dev_cfg, ConfigManager)
    assert dev_cfg.global_config.logging.level == "DEBUG"
    assert prod_cfg.global_config.logging.level == "WARNING"
