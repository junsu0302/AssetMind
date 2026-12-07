"""도메인 계층형 YAML 설정을 탐색·병합·검증하는 무상태 설정 로더를 제공한다."""

import copy
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from src.config._paths import find_project_root
from src.config.schemas.config import ALLOWED_DOMAINS, ConfigManager
from src.exceptions import ConfigErrorCode, ConfigurationError

# ==============================================================================
# Constants & Configuration
# ==============================================================================
YAML_EXT: str = ".yaml"  # 표준 설정 파일 확장자
GLOBAL_KEY: str = "global"  # 전역 설정 파일명 및 최상위 네임스페이스 키


# ==============================================================================
# Public API Functions
# ==============================================================================
def load_config(
    env: str | None = None,
    domains: Sequence[str] | None = None,
    overrides: dict[str, Any] | None = None,
    config_dir: Path | str | None = None,
) -> ConfigManager:
    """YAML 설정 파일들을 탐색·병합·검증하여 불변 ConfigManager 인스턴스를 반환한다.

    캐싱을 수행하지 않는 무상태(Stateless) 로더이며, 호출 시점에 결정된
    실행 환경과 선택 도메인만 로드한 뒤 환경별 오버라이드와 런타임 오버라이드를
    순차 적용하고 Pydantic V2 스키마로 최종 검증한다.

    Args:
        env (str | None, optional): 실행 환경명 (예: "dev", "prod").
            None이면 OS 환경변수 APP_ENV, 미설정 또는 공백이면 "dev"를 사용한다.
        domains (Sequence[str] | None, optional): 로드할 도메인 목록.
            None이면 허용된 전체 도메인을 자동 탐색하며 미구축 도메인은 None으로 둔다.
            시퀀스를 명시한 경우(예: ["pipeline"]) 요청된 도메인의 설정 파일/폴더가
            없거나 비어 있으면 ConfigurationError를 발생시킨다. 빈 시퀀스([])이면 global만 로드한다.
        overrides (dict[str, Any] | None, optional): 최우선 덮어쓰기 설정.
            점 표기법 키(예: {"global.logging.level": "DEBUG"})와 중첩 딕셔너리를 지원하며,
            실제 로드된 활성 네임스페이스 하위 매핑 키만 허용하고 동일 리프 키 중복 및
            구조 충돌·최상위 네임스페이스 비-dict 대입을 차단한다.
        config_dir (Path | str | None, optional): 설정 루트 디렉토리 경로.
            None이면 OS 환경변수 APP_CONFIG_DIR, 미설정 또는 공백이면 pyproject.toml 기준 configs/를 탐색한다.

    Returns:
        ConfigManager: 스키마 검증이 완료된 불변 통합 설정 객체.

    Raises:
        ConfigurationError: 경로 탐색 실패, 필수 YAML 파일 또는 명시 도메인 미존재,
            미허용 도메인, 폴더 내 비표준 .yml 오배치, YAML 파싱·최상위 네임스페이스 오류,
            형제 파일 키 충돌, 잘못된 오버라이드 키·중복 지정·비활성 네임스페이스 지정,
            스키마 검증 실패 시.
    """
    # 1. 설정 디렉토리, 실행 환경, 로드 대상 도메인 확정
    resolved_dir = _resolve_config_dir(config_dir)
    resolved_env = _resolve_env(env)
    explicit_domains = domains is not None
    selected_domains = _resolve_domains(domains)

    # 2. 필수 전역 설정(global.yaml 또는 향후 승격된 global/ 폴더) 로드 및 존재 검증
    merged_data = _load_domain_configs(resolved_dir, GLOBAL_KEY)
    if GLOBAL_KEY not in merged_data:
        raise ConfigurationError(
            f"필수 전역 설정({GLOBAL_KEY}{YAML_EXT} 또는 {GLOBAL_KEY}/)을 찾을 수 없거나 비어 있습니다: "
            f"{resolved_dir}",
            file_path=resolved_dir,
            error_code=ConfigErrorCode.DOMAIN_NOT_FOUND,
        )

    # 3. 선택된 도메인 설정 탐색·엄격 병합 및 실제 로드된 네임스페이스 누적 (미구축 도메인 침묵 주입 차단)
    loaded_namespaces: set[str] = {GLOBAL_KEY}
    for domain in selected_domains:
        domain_data = _load_domain_configs(resolved_dir, domain)
        if domain not in domain_data:
            if explicit_domains:
                raise ConfigurationError(
                    f"명시 요청된 도메인 '{domain}' 설정({domain}{YAML_EXT} 또는 {domain}/)을 "
                    f"찾을 수 없거나 비어 있습니다: {resolved_dir}",
                    key_name=domain,
                    file_path=resolved_dir,
                    error_code=ConfigErrorCode.DOMAIN_NOT_FOUND,
                )
            continue
        merged_data = _merge_dicts(
            merged_data,
            domain_data,
            allow_override=False,
            source_label=domain,
        )
        loaded_namespaces.add(domain)

    # 4. 환경별 설정(env/{env}.yaml)에서 실제 로드된 네임스페이스만 추출해 덮어쓰기 병합
    env_overrides = _load_env_overrides(resolved_dir, resolved_env, loaded_namespaces)
    if env_overrides:
        merged_data = _merge_dicts(merged_data, env_overrides, allow_override=True)

    # 5. 런타임 오버라이드 정규화·범위 검증(실제 로드된 네임스페이스 한정) 및 최우선 덮어쓰기 병합
    if overrides is not None:
        normalized_overrides = _normalize_overrides(overrides, loaded_namespaces)
        if normalized_overrides:
            merged_data = _merge_dicts(merged_data, normalized_overrides, allow_override=True)

    # 6. 확정 환경명 주입 및 최종 Pydantic V2 스키마 검증
    merged_data["env"] = resolved_env
    return _validate_config_manager(merged_data)


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_config_dir(config_dir: Path | str | None) -> Path:
    """우선순위 규칙에 따라 설정 루트 디렉토리 경로를 확정한다."""
    # 1. 우선순위(명시 인자 > OS 환경변수 > 프로젝트 루트 기준 configs/)에 따라 후보 경로 결정
    candidate = _select_config_dir_candidate(config_dir)

    # 2. 확정된 경로가 실제 존재하는 디렉토리인지 검증
    if not candidate.is_dir():
        raise ConfigurationError(
            f"설정 디렉토리가 존재하지 않거나 디렉토리가 아닙니다: {candidate}",
            file_path=candidate,
            error_code=ConfigErrorCode.INVALID_CONFIG_DIR,
        )

    return candidate


def _select_config_dir_candidate(config_dir: Path | str | None) -> Path:
    """우선순위 3단계(명시 인자 → 환경변수 → 프로젝트 루트)에 따라 설정 디렉토리 후보를 선택한다."""
    # 1. 명시 인자 우선 처리
    if isinstance(config_dir, Path):
        return config_dir
    if isinstance(config_dir, str):
        stripped_dir = config_dir.strip()
        if not stripped_dir:
            raise ConfigurationError(
                "설정 디렉토리 경로(config_dir)는 빈 문자열일 수 없습니다.",
                error_code=ConfigErrorCode.INVALID_CONFIG_DIR,
            )
        return Path(stripped_dir)
    if config_dir is not None:
        raise ConfigurationError(
            f"설정 디렉토리 경로(config_dir)는 Path 또는 str이어야 합니다: {type(config_dir).__name__}",
            error_code=ConfigErrorCode.INVALID_CONFIG_DIR,
        )

    # 2. OS 환경변수 APP_CONFIG_DIR 확인
    env_config_dir = (os.getenv("APP_CONFIG_DIR") or "").strip()
    if env_config_dir:
        return Path(env_config_dir)

    # 3. 공용 프로젝트 루트 탐색 헬퍼로 configs/ 경로 산출
    project_root = find_project_root()
    if project_root is None:
        raise ConfigurationError(
            "프로젝트 루트(pyproject.toml)를 찾을 수 없습니다.",
            error_code=ConfigErrorCode.PROJECT_ROOT_NOT_FOUND,
        )
    return project_root / "configs"


def _resolve_env(env: str | None) -> str:
    """우선순위 규칙에 따라 실행 환경명을 확정하고 경로 안전성을 검증한다."""
    # 1. 우선순위(명시 인자 > OS 환경변수 APP_ENV > 기본값 "dev")에 따라 후보 환경명 결정
    if env is not None:
        if not isinstance(env, str) or not env.strip():
            raise ConfigurationError(
                f"실행 환경명(env)은 비어 있지 않은 문자열이어야 합니다: {env!r}",
                error_code=ConfigErrorCode.INVALID_ENV,
            )
        resolved = env.strip()
    else:
        env_from_os = os.getenv("APP_ENV")
        if env_from_os is None or not env_from_os.strip():
            return "dev"
        resolved = env_from_os.strip()

    # 2. 경로 탐색(Path Traversal) 및 널 바이트 등 비정상 경로 세그먼트 차단
    if (
        "/" in resolved
        or "\\" in resolved
        or "\x00" in resolved
        or resolved in {".", ".."}
        or Path(resolved).name != resolved
    ):
        raise ConfigurationError(
            f"실행 환경명(env)은 경로 구분자가 없는 단일 환경명이어야 합니다: {resolved!r}",
            error_code=ConfigErrorCode.INVALID_ENV,
        )

    return resolved


def _resolve_domains(domains: Sequence[str] | None) -> tuple[str, ...]:
    """로드 대상 도메인 목록을 검증하고 순서를 유지한 채 중복을 제거해 반환한다."""
    # 1. None 입력 시 허용된 전체 도메인 반환
    if domains is None:
        return ALLOWED_DOMAINS

    # 2. 단일 문자열 오입력 및 시퀀스가 아닌 타입 차단
    if isinstance(domains, (str, bytes)) or not isinstance(domains, Sequence):
        raise ConfigurationError(
            f"domains는 도메인명 시퀀스여야 합니다 (단일 문자열 불가): {type(domains).__name__}",
            error_code=ConfigErrorCode.INVALID_DOMAINS,
        )

    # 3. 허용 도메인 여부 검증 후 삽입 순서를 유지해 중복 제거
    for domain in domains:
        if domain not in ALLOWED_DOMAINS:
            raise ConfigurationError(
                f"허용되지 않은 도메인입니다: '{domain}' (허용 목록: {ALLOWED_DOMAINS})",
                key_name=str(domain),
                error_code=ConfigErrorCode.INVALID_DOMAINS,
            )

    return tuple(dict.fromkeys(domains))


def _load_yaml_file(
    file_path: Path,
    allowed_root_keys: set[str],
    *,
    allow_null_sections: bool = False,
) -> dict[str, Any]:
    """단일 YAML 파일을 안전하게 읽어 딕셔너리 구조와 최상위 네임스페이스 값을 검증한다."""
    # 1. UTF-8 인코딩으로 YAML 파싱 및 파일 미존재·I/O·디코딩·구문 오류 래핑 (EAFP)
    try:
        with file_path.open("r", encoding="utf-8") as file_obj:
            data = yaml.safe_load(file_obj)
    except FileNotFoundError as exc:
        raise ConfigurationError(
            f"필수 설정 파일을 찾을 수 없습니다: {file_path}",
            file_path=file_path,
            error_code=ConfigErrorCode.FILE_NOT_FOUND,
            original_exception=exc,
        ) from exc
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigurationError(
            f"YAML 파일 로드 실패 ({file_path}): {exc}",
            file_path=file_path,
            error_code=ConfigErrorCode.YAML_LOAD_ERROR,
            original_exception=exc,
        ) from exc

    # 2. 빈 파일 처리 및 최상위 매핑(dict) 타입 검증
    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ConfigurationError(
            f"YAML 최상위 구조는 딕셔너리(dict)여야 합니다 ({file_path}): {type(data).__name__}",
            file_path=file_path,
            error_code=ConfigErrorCode.INVALID_YAML_STRUCTURE,
        )

    # 3. 허용된 최상위 네임스페이스 외 키 존재 여부 검증
    unexpected_keys = set(data.keys()) - allowed_root_keys
    if unexpected_keys:
        sorted_keys = sorted(map(str, unexpected_keys))
        raise ConfigurationError(
            f"허용되지 않은 최상위 네임스페이스 키가 존재합니다 ({file_path}): {sorted_keys}",
            file_path=file_path,
            error_code=ConfigErrorCode.INVALID_NAMESPACE,
        )

    # 4. 각 최상위 네임스페이스 값이 딕셔너리(dict)인지 검증 (null 도메인 침묵 통과·증발 차단)
    validated: dict[str, Any] = {}
    for namespace, section in data.items():
        if section is None:
            if allow_null_sections:
                continue
            raise ConfigurationError(
                f"최상위 네임스페이스 '{namespace}' 섹션이 비어(null) 있습니다 ({file_path}).",
                key_name=str(namespace),
                file_path=file_path,
                error_code=ConfigErrorCode.INVALID_YAML_STRUCTURE,
            )
        if not isinstance(section, dict):
            raise ConfigurationError(
                f"최상위 네임스페이스 '{namespace}' 값은 딕셔너리(dict)여야 합니다 "
                f"({file_path}): {type(section).__name__}",
                key_name=str(namespace),
                file_path=file_path,
                error_code=ConfigErrorCode.INVALID_YAML_STRUCTURE,
            )
        validated[namespace] = section

    return validated


def _load_domain_configs(config_dir: Path, domain: str) -> dict[str, Any]:
    """단일 파일 또는 폴더 승격 구조의 도메인 YAML 설정을 로드해 엄격 병합한다."""
    # 1. 단일 파일과 폴더 승격 경로의 존재 여부 및 경로 타입 유효성 확인
    single_file = config_dir / f"{domain}{YAML_EXT}"
    domain_dir = config_dir / domain
    has_single_file = single_file.is_file()
    has_domain_dir = domain_dir.is_dir()

    if (single_file.exists() or single_file.is_symlink()) and not has_single_file:
        raise ConfigurationError(
            f"도메인 '{domain}' 설정 파일 경로가 일반 파일이 아니거나 깨진 심볼릭 링크입니다: {single_file}",
            file_path=single_file,
            error_code=ConfigErrorCode.INVALID_CONFIG_PATH,
        )

    if (domain_dir.exists() or domain_dir.is_symlink()) and not has_domain_dir:
        raise ConfigurationError(
            f"도메인 '{domain}' 설정 폴더 경로가 디렉토리가 아니거나 깨진 심볼릭 링크입니다: {domain_dir}",
            file_path=domain_dir,
            error_code=ConfigErrorCode.INVALID_CONFIG_PATH,
        )

    # 2. 단일 파일과 폴더 동시 존재 모호성 차단 및 미구축 도메인 처리
    if has_single_file and has_domain_dir:
        raise ConfigurationError(
            f"도메인 '{domain}' 설정은 단일 파일({single_file})과 "
            f"폴더({domain_dir})가 동시에 존재할 수 없습니다.",
            file_path=domain_dir,
            error_code=ConfigErrorCode.AMBIGUOUS_DOMAIN_CONFIG,
        )

    if not has_single_file and not has_domain_dir:
        return {}

    # 3. 단일 파일 구조이면 바로 로드하여 반환
    if has_single_file:
        return _load_yaml_file(single_file, allowed_root_keys={domain})

    # 4. 승격 폴더 내부를 1회 재귀 순회해 비표준 .yml 오배치와 표준 .yaml 대상을 동시 분류
    misplaced_yml: list[Path] = []
    yaml_paths: list[Path] = []
    for path in sorted(domain_dir.rglob("*")):
        suffix_lower = path.suffix.lower()
        if suffix_lower == ".yml":
            misplaced_yml.append(path)
        elif suffix_lower == YAML_EXT:
            yaml_paths.append(path)

    if misplaced_yml:
        raise ConfigurationError(
            f"도메인 폴더 '{domain_dir}' 내부에 비표준 '.yml' 파일이 존재합니다 ('.yaml' 사용 필수): "
            f"{[str(p) for p in misplaced_yml]}",
            file_path=misplaced_yml[0],
            error_code=ConfigErrorCode.UNSUPPORTED_YAML_EXTENSION,
        )

    # 5. 분류된 .yaml 파일들을 경로 사전순으로 로드해 엄격 병합
    merged_domain: dict[str, Any] = {}
    for yaml_path in yaml_paths:
        if not yaml_path.is_file():
            raise ConfigurationError(
                f"도메인 폴더 내 YAML 경로가 일반 파일이 아니거나 깨진 심볼릭 링크입니다: {yaml_path}",
                file_path=yaml_path,
                error_code=ConfigErrorCode.INVALID_CONFIG_PATH,
            )
        file_data = _load_yaml_file(yaml_path, allowed_root_keys={domain})
        if file_data:
            merged_domain = _merge_dicts(
                merged_domain,
                file_data,
                allow_override=False,
                source_label=str(yaml_path),
            )

    return merged_domain


def _load_env_overrides(
    config_dir: Path,
    env: str,
    active_namespaces: set[str],
) -> dict[str, Any]:
    """환경별 설정 파일에서 활성 네임스페이스 섹션만 검증·추출한다."""
    # 1. 환경별 YAML 파일 로드 (주석·빈 섹션 null은 스킵 허용, 비-dict 스칼라는 차단)
    env_path = config_dir / "env" / f"{env}{YAML_EXT}"
    env_data = _load_yaml_file(
        env_path,
        allowed_root_keys={GLOBAL_KEY, *ALLOWED_DOMAINS},
        allow_null_sections=True,
    )

    # 2. 실제 로드된 활성 네임스페이스에 해당하는 최상위 섹션만 필터링해 반환
    return {key: value for key, value in env_data.items() if key in active_namespaces}


def _merge_dicts(
    base: dict[str, Any],
    incoming: dict[str, Any],
    *,
    allow_override: bool,
    source_label: str = "",
    path_prefix: str = "",
) -> dict[str, Any]:
    """두 딕셔너리를 재귀 병합하며 allow_override 정책에 따라 키 충돌을 차단하거나 덮어쓴다."""
    # 1. 기준 딕셔너리 키를 순회하며 비충돌 키는 1회 복사, 공통 dict는 재귀 병합, 리프 충돌은 정책별 처리
    result: dict[str, Any] = {}
    for key, base_value in base.items():
        if key not in incoming:
            result[key] = copy.deepcopy(base_value)
            continue

        incoming_value = incoming[key]
        full_key = f"{path_prefix}.{key}" if path_prefix else str(key)
        if isinstance(base_value, dict) and isinstance(incoming_value, dict):
            result[key] = _merge_dicts(
                base_value,
                incoming_value,
                allow_override=allow_override,
                source_label=source_label,
                path_prefix=full_key,
            )
        elif allow_override:
            result[key] = copy.deepcopy(incoming_value)
        else:
            raise ConfigurationError(
                f"설정 키 충돌이 발생했습니다 (source={source_label}, key='{full_key}').",
                key_name=full_key,
                error_code=ConfigErrorCode.KEY_CONFLICT,
            )

    # 2. 기준 딕셔너리에 없는 신규 유입 키를 깊은 복사로 추가
    for key, incoming_value in incoming.items():
        if key not in base:
            result[key] = copy.deepcopy(incoming_value)

    return result


def _normalize_overrides(
    overrides: dict[str, Any],
    active_namespaces: set[str],
) -> dict[str, Any]:
    """점 표기법 키와 중첩 딕셔너리가 혼재된 오버라이드를 정규화하고 허용 범위를 검증한다."""
    # 1. 최상위 overrides 입력 타입 검증
    if not isinstance(overrides, dict):
        raise ConfigurationError(
            f"overrides는 딕셔너리(dict)여야 합니다: {type(overrides).__name__}",
            error_code=ConfigErrorCode.INVALID_OVERRIDE,
        )

    # 2. 점 표기법 및 중첩 딕셔너리 재귀 확장
    normalized: dict[str, Any] = {}
    _expand_override_mapping(overrides, normalized)

    # 3. 정규화된 최상위 키가 활성 네임스페이스에 속하는지 검증
    disallowed_namespaces = set(normalized.keys()) - active_namespaces
    if disallowed_namespaces:
        sorted_keys = sorted(disallowed_namespaces)
        raise ConfigurationError(
            f"허용되지 않거나 비활성화된 네임스페이스 오버라이드입니다: {sorted_keys}",
            error_code=ConfigErrorCode.DISALLOWED_OVERRIDE_NAMESPACE,
        )

    # 4. 최상위 네임스페이스 값 자체가 None/스칼라로 도메인 전체를 덮어쓰는 행위 차단
    for namespace, section in normalized.items():
        if not isinstance(section, dict):
            raise ConfigurationError(
                f"최상위 네임스페이스 '{namespace}' 오버라이드 값은 딕셔너리(dict)여야 합니다: "
                f"{type(section).__name__}",
                key_name=namespace,
                error_code=ConfigErrorCode.INVALID_OVERRIDE,
            )

    return normalized


def _expand_override_mapping(
    source: dict[str, Any],
    target: dict[str, Any],
    path_prefix: str = "",
) -> None:
    """점 표기법 키와 중첩 딕셔너리를 재귀 확장하며 키 형식·구조·중복 리프 충돌을 검증한다."""
    for raw_key, raw_value in source.items():
        # 1. 키 타입 및 점 표기법 세그먼트 유효성 검증
        if not isinstance(raw_key, str) or not raw_key:
            raise ConfigurationError(
                f"오버라이드 키는 비어 있지 않은 문자열이어야 합니다: {raw_key!r}",
                error_code=ConfigErrorCode.INVALID_OVERRIDE,
            )

        segments = raw_key.split(".")
        if "" in segments or any(ch.isspace() for ch in raw_key):
            invalid_path = f"{path_prefix}.{raw_key}" if path_prefix else raw_key
            raise ConfigurationError(
                f"유효하지 않은 오버라이드 키 형식입니다: '{invalid_path}'",
                key_name=invalid_path,
                error_code=ConfigErrorCode.INVALID_OVERRIDE,
            )

        # 2. 중간 경로 세그먼트를 순회하며 중첩 dict 생성 및 스칼라↔dict 구조 충돌 차단
        is_dict_value = isinstance(raw_value, dict)
        branch_segments = segments if is_dict_value else segments[:-1]
        cursor = target
        current_path = path_prefix
        for seg in branch_segments:
            current_path = f"{current_path}.{seg}" if current_path else seg
            if seg not in cursor:
                cursor[seg] = {}
            elif not isinstance(cursor[seg], dict):
                raise ConfigurationError(
                    f"오버라이드 경로 구조 충돌이 발생했습니다: '{current_path}'",
                    key_name=current_path,
                    error_code=ConfigErrorCode.OVERRIDE_CONFLICT,
                )
            cursor = cursor[seg]

        # 3. 말단 반영 (dict는 재귀 확장, 리프 값은 구조·중복 충돌 검증 후 깊은 복사 격리)
        if is_dict_value:
            _expand_override_mapping(raw_value, cursor, current_path)
        else:
            leaf = segments[-1]
            leaf_path = f"{current_path}.{leaf}" if current_path else leaf
            if leaf in cursor:
                conflict_kind = "경로 구조" if isinstance(cursor[leaf], dict) else "동일 리프 키 중복"
                raise ConfigurationError(
                    f"오버라이드 {conflict_kind} 충돌이 발생했습니다: '{leaf_path}'",
                    key_name=leaf_path,
                    error_code=ConfigErrorCode.OVERRIDE_CONFLICT,
                )
            cursor[leaf] = copy.deepcopy(raw_value)


def _validate_config_manager(raw_data: dict[str, Any]) -> ConfigManager:
    """병합 완료된 원시 딕셔너리를 ConfigManager 스키마로 검증해 반환한다."""
    # 1. Pydantic V2 스키마 검증 수행 및 검증 실패 시 원인 체이닝과 함께 ConfigurationError 래핑
    try:
        return ConfigManager.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigurationError(
            f"설정 스키마 검증 실패: {exc}",
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            original_exception=exc,
        ) from exc
