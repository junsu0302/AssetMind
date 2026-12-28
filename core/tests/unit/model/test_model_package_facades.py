"""모델 5대 PEP 562 지연 배럴 파사드, deployment/_layout SSOT 및 ChampionModelSelector 다형성 타입 계약 단위 테스트."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType, ModuleType
from typing import Any, Iterator, Mapping, get_args, get_origin, get_type_hints

import pytest

from src.model.core.base.abstract_regressor import AbstractRegressor
from src.model.deployment import _layout as deployment_layout
from src.model.deployment import single_model_deployer, single_model_loader
from src.model.evaluation.champion_selector import (
    ChampionModelSelector,
    ChampionSelectionResult,
)


# ==============================================================================
# Facade Specifications & Independent AST Oracle / Isolation Helpers
# ==============================================================================
@dataclass(frozen=True)
class _LazyFacadeSpec:
    """PEP 562 지연 배럴 파사드 공개 계약 명세."""

    package_name: str
    non_all_submodule_exports: frozenset[str] = frozenset()


_LAZY_FACADE_SPECS: tuple[_LazyFacadeSpec, ...] = (
    _LazyFacadeSpec(
        package_name="src.model.optimization",
        non_all_submodule_exports=frozenset({"overfit"}),
    ),
    _LazyFacadeSpec(package_name="src.model.evaluation"),
    _LazyFacadeSpec(package_name="src.model.xai"),
    _LazyFacadeSpec(package_name="src.model.visualization"),
    _LazyFacadeSpec(package_name="src.model.deployment"),
)

_CORE_DIR: Path = Path(__file__).resolve().parents[3]


def _resolve_import_from_module(
    package_name: str,
    module_name: str | None,
    level: int,
) -> str:
    """``ast.ImportFrom`` 노드의 절대 원천 모듈 경로를 패키지 기준으로 해석한다."""
    if level == 0:
        return module_name or ""
    package_parts = package_name.split(".")
    anchor_parts = package_parts if level == 1 else package_parts[: -(level - 1)]
    anchor = ".".join(anchor_parts)
    return f"{anchor}.{module_name}" if module_name else anchor


def _extract_type_checking_oracle(
    module_file: Path,
    package_name: str,
) -> dict[str, tuple[str, str | None]]:
    """``if TYPE_CHECKING:`` AST에서 ``노출 심볼명 -> (원천 모듈 경로, 원천 속성명 | None)`` 오라클을 추출한다."""
    tree = ast.parse(module_file.read_text(encoding="utf-8"))
    oracle: dict[str, tuple[str, str | None]] = {}
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        is_type_checking = (
            isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
        ) or (
            isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING"
        )
        if not is_type_checking:
            continue
        for stmt in node.body:
            if isinstance(stmt, ast.ImportFrom):
                base_module = _resolve_import_from_module(
                    package_name=package_name,
                    module_name=stmt.module,
                    level=stmt.level,
                )
                for alias in stmt.names:
                    exposed_name = alias.asname or alias.name
                    if base_module == package_name:
                        # 패키지 직속 서브모듈 재노출(예: from src.model.evaluation import metrics)
                        oracle[exposed_name] = (f"{package_name}.{alias.name}", None)
                    else:
                        oracle[exposed_name] = (base_module, alias.name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    exposed_name = alias.asname or alias.name.split(".")[0]
                    oracle[exposed_name] = (alias.name, None)
    return oracle


@contextmanager
def _uncached_package_attributes(
    package: ModuleType,
    attr_names: set[str],
) -> Iterator[None]:
    """테스트 실행 전후로 패키지의 지연 캐시 속성을 임시 제거·원복해 순서 비의존 격리를 보장한다."""
    sentinel = object()
    previous_values: dict[str, Any] = {
        name: package.__dict__.pop(name, sentinel) for name in attr_names
    }
    try:
        yield
    finally:
        for name, prev in previous_values.items():
            if prev is sentinel:
                package.__dict__.pop(name, None)
            else:
                package.__dict__[name] = prev


# ==============================================================================
# 1. PEP 562 지연 배럴 파사드 공개 계약 (독립 AST 오라클 · __all__ · 지연 캐싱 · dir)
# ==============================================================================
@pytest.mark.parametrize(
    "spec",
    _LAZY_FACADE_SPECS,
    ids=[spec.package_name.rsplit(".", 1)[-1] for spec in _LAZY_FACADE_SPECS],
)
def test_lazy_facade_type_checking_and_all_contract(
    spec: _LazyFacadeSpec,
) -> None:
    # 준비 (Arrange) — 대상 파사드 패키지 로드 및 소스 경로·공개 __all__ 조회
    package = importlib.import_module(spec.package_name)
    assert package.__file__ is not None
    module_file = Path(package.__file__)
    all_symbols: list[str] = list(package.__all__)

    # 실행 (Act) — 독립 TYPE_CHECKING AST 오라클 추출 및 공개 __all__ 집합 대조
    type_checking_oracle = _extract_type_checking_oracle(
        module_file=module_file,
        package_name=spec.package_name,
    )
    oracle_keys = set(type_checking_oracle.keys())
    all_symbol_set = set(all_symbols)

    # 검증 (Assert) — 정적 타입 힌트(TYPE_CHECKING)와 공개 __all__ 간 무드리프트 불변식
    assert len(all_symbols) > 0
    assert len(all_symbols) == len(all_symbol_set)
    assert all_symbol_set.issubset(oracle_keys)
    assert oracle_keys - all_symbol_set == set(spec.non_all_submodule_exports)
    for non_all_key in spec.non_all_submodule_exports:
        assert type_checking_oracle[non_all_key][1] is None


@pytest.mark.parametrize(
    "spec",
    _LAZY_FACADE_SPECS,
    ids=[spec.package_name.rsplit(".", 1)[-1] for spec in _LAZY_FACADE_SPECS],
)
def test_lazy_facade_resolves_caches_and_exposes_dir_symbols(
    spec: _LazyFacadeSpec,
) -> None:
    # 준비 (Arrange) — TYPE_CHECKING 독립 AST 오라클 추출 및 미캐시 __dict__ 격리 준비
    package = importlib.import_module(spec.package_name)
    assert package.__file__ is not None
    type_checking_oracle = _extract_type_checking_oracle(
        module_file=Path(package.__file__),
        package_name=spec.package_name,
    )
    all_symbol_set = set(package.__all__)
    oracle_keys = set(type_checking_oracle.keys())

    with _uncached_package_attributes(package, oracle_keys):
        # 실행 (Act) — 미캐시 상태 dir() 조회 및 오라클 전 심볼 1차/2차 지연 해석
        dir_before = dir(package)
        resolved_pairs: dict[str, tuple[Any, Any, Any]] = {}
        for name in type_checking_oracle:
            # 선행 심볼 임포트의 전이적 서브모듈 바인딩(예: overfit, metrics)을 제거해 __getattr__ 경로를 개별 검증
            package.__dict__.pop(name, None)
            assert name not in package.__dict__
            first = getattr(package, name)
            cached = package.__dict__.get(name)
            second = getattr(package, name)
            resolved_pairs[name] = (first, cached, second)
        dir_after = dir(package)

    # 검증 (Assert) — 독립 AST 오라클 원천 객체 동일성(is), __dict__ 캐싱, 재조회 동일성, dir() 노출
    assert dir_before == sorted(dir_before)
    assert all_symbol_set.issubset(set(dir_before))
    assert oracle_keys.issubset(set(dir_before))
    assert all_symbol_set.issubset(set(dir_after))

    for name, (origin_module_path, origin_attr_name) in type_checking_oracle.items():
        origin_module = importlib.import_module(origin_module_path)
        expected_origin = (
            origin_module
            if origin_attr_name is None
            else getattr(origin_module, origin_attr_name)
        )
        first, cached, second = resolved_pairs[name]
        assert first is expected_origin
        assert cached is first
        assert second is first
        if origin_attr_name is None:
            assert isinstance(first, ModuleType)


def test_lazy_facade_rejects_unknown_attributes_and_legacy_overfit_service() -> None:
    # 준비 (Arrange) — 5대 지연 배럴 패키지, optimization.overfit 서브패키지 및 미등록 속성명 준비
    packages = [
        importlib.import_module(spec.package_name) for spec in _LAZY_FACADE_SPECS
    ]
    optimization_pkg = importlib.import_module("src.model.optimization")
    overfit_pkg = importlib.import_module("src.model.optimization.overfit")
    missing_attr = "__nonexistent_lazy_facade_attr__"

    # 실행 (Act) — 미등록 속성 및 폐기된 OverfitService 접근 시 AttributeError 발생 유도
    for package in packages:
        with pytest.raises(AttributeError, match=missing_attr):
            getattr(package, missing_attr)

    for target_pkg in (optimization_pkg, overfit_pkg):
        with pytest.raises(AttributeError, match="OverfitService"):
            getattr(target_pkg, "OverfitService")

    # 검증 (Assert) — 실패한 접근의 __dict__ 미오염 및 OverfitService 공개 목록·dir() 완전 부재
    for package in packages:
        assert missing_attr not in package.__dict__

    for target_pkg in (optimization_pkg, overfit_pkg):
        assert "OverfitService" not in target_pkg.__all__
        assert "OverfitService" not in dir(target_pkg)


def test_non_target_package_and_legacy_files_do_not_exist() -> None:
    # 준비 (Arrange) — 비목표 배럴 미생성 경로 및 폐기된 레거시 overfit_service.py 경로 목록
    forbidden_files: tuple[Path, ...] = (
        _CORE_DIR / "src" / "model" / "__init__.py",
        _CORE_DIR / "src" / "model" / "core" / "__init__.py",
        _CORE_DIR / "src" / "model" / "tracker" / "__init__.py",
        _CORE_DIR / "src" / "model" / "optimization" / "overfit" / "overfit_service.py",
    )

    # 실행 (Act) — 각 대상 경로의 상위 디렉터리 유효성 및 파일 존재 여부 조회
    path_states = [
        (path, path.parent.is_dir(), path.exists()) for path in forbidden_files
    ]

    # 검증 (Assert) — 상위 패키지 디렉터리는 존재하되 비목표 __init__.py 및 레거시 파일은 부재
    for path, parent_exists, file_exists in path_states:
        assert parent_exists, f"상위 디렉터리가 존재하지 않습니다: {path.parent}"
        assert not file_exists, f"존재해서는 안 되는 파일이 발견되었습니다: {path}"


# ==============================================================================
# 2. 클린 서브프로세스 7단계 단조 증가 의존성 격리 불변식
# ==============================================================================
def test_lazy_facades_preserve_clean_subprocess_dependency_isolation() -> None:
    # 준비 (Arrange) — 실제 의존성 단조 증가 순서의 7단계 경량→중량 임포트 격리 스크립트
    isolation_script = (
        "import sys\n"
        "def assert_unloaded(stage: str, forbidden: tuple[str, ...]) -> None:\n"
        "    loaded = [\n"
        "        target for target in forbidden\n"
        "        if any(m == target or m.startswith(target + '.') for m in sys.modules)\n"
        "    ]\n"
        "    assert not loaded, f'[{stage}] Unexpected modules loaded: {loaded}'\n"
        "\n"
        "# 1. visualization.VisualizationTheme 순수 스키마 지연 임포트 (matplotlib·타 패키지 미로드)\n"
        "from src.model.visualization import VisualizationTheme\n"
        "assert VisualizationTheme is not None\n"
        "assert_unloaded(\n"
        "    '1_visualization_theme',\n"
        "    (\n"
        "        'matplotlib',\n"
        "        'src.model.visualization.evaluation_visualizer',\n"
        "        'src.model.visualization.optimizer_visualizer',\n"
        "        'src.model.visualization.shap_visualizer',\n"
        "        'src.model.evaluation',\n"
        "        'src.model.optimization',\n"
        "        'src.model.xai',\n"
        "        'src.model.deployment',\n"
        "    ),\n"
        ")\n"
        "\n"
        "# 2. deployment.normalize_model_identifier 순수 레이아웃 지연 임포트\n"
        "from src.model.deployment import normalize_model_identifier\n"
        "assert normalize_model_identifier('XGB_Boost') == 'xgbboost'\n"
        "assert_unloaded(\n"
        "    '2_deployment_normalize_identifier',\n"
        "    (\n"
        "        'src.model.deployment.single_model_loader',\n"
        "        'src.model.deployment.single_model_deployer',\n"
        "        'joblib',\n"
        "        'matplotlib',\n"
        "        'pandas',\n"
        "        'src.model.evaluation',\n"
        "        'src.model.optimization',\n"
        "        'src.model.xai',\n"
        "    ),\n"
        ")\n"
        "\n"
        "# 3. xai.shap_schema 경량 스키마 임포트 (shap·torch·shap_explainer 미로드)\n"
        "import src.model.xai.shap_schema as _shap_schema\n"
        "assert hasattr(_shap_schema, 'ShapResult')\n"
        "assert_unloaded(\n"
        "    '3_xai_shap_schema',\n"
        "    (\n"
        "        'shap',\n"
        "        'torch',\n"
        "        'src.model.xai.shap_explainer',\n"
        "        'src.model.evaluation',\n"
        "        'src.model.optimization',\n"
        "    ),\n"
        ")\n"
        "\n"
        "# 4. evaluation.metrics / criteria 경량 임포트 (D-12 격리 및 동패키지 중량 모듈 미로드)\n"
        "import src.model.evaluation.metrics as _metrics\n"
        "import src.model.evaluation.criteria as _criteria\n"
        "assert callable(_metrics.rank_ic) and _criteria.OverfitGate is not None\n"
        "assert_unloaded(\n"
        "    '4_evaluation_metrics_criteria',\n"
        "    (\n"
        "        'torch',\n"
        "        'optuna',\n"
        "        'shap',\n"
        "        'matplotlib',\n"
        "        'mlflow',\n"
        "        'src.model.optimization.overfit',\n"
        "        'src.model.evaluation.model_evaluator',\n"
        "        'src.model.evaluation.champion_selector',\n"
        "        'src.model.evaluation.composite_score',\n"
        "        'src.model.evaluation.ensemble_evaluator',\n"
        "    ),\n"
        ")\n"
        "\n"
        "# 5. optimization.overfit 경량 임포트 (HPO·DL·동패키지 중량 최적화 모듈 미로드)\n"
        "import src.model.optimization.overfit as _overfit\n"
        "assert hasattr(_overfit, 'OverfitValidator')\n"
        "assert_unloaded(\n"
        "    '5_optimization_overfit',\n"
        "    (\n"
        "        'optuna',\n"
        "        'torch',\n"
        "        'xgboost',\n"
        "        'catboost',\n"
        "        'shap',\n"
        "        'matplotlib',\n"
        "        'src.model.optimization.model_optimizer',\n"
        "        'src.model.optimization.walk_forward_optimizer',\n"
        "        'src.model.optimization.search_space',\n"
        "        'src.model.optimization.ensemble_optimizer',\n"
        "        'src.model.optimization.ensemble_pruner',\n"
        "    ),\n"
        ")\n"
        "\n"
        "# 6. deployment.load_single_model 지연 임포트 (matplotlib 배포기 미로드)\n"
        "from src.model.deployment import load_single_model\n"
        "assert callable(load_single_model)\n"
        "assert_unloaded(\n"
        "    '6_deployment_load_single_model',\n"
        "    (\n"
        "        'src.model.deployment.single_model_deployer',\n"
        "        'matplotlib',\n"
        "        'torch',\n"
        "        'optuna',\n"
        "        'shap',\n"
        "    ),\n"
        ")\n"
        "\n"
        "# 7. visualization.EvaluationVisualizer 지연 임포트 (optuna·shap·torch·타 시각화기 미로드)\n"
        "from src.model.visualization import EvaluationVisualizer\n"
        "assert EvaluationVisualizer is not None\n"
        "assert_unloaded(\n"
        "    '7_visualization_evaluation_visualizer',\n"
        "    (\n"
        "        'optuna',\n"
        "        'shap',\n"
        "        'torch',\n"
        "        'src.model.visualization.optimizer_visualizer',\n"
        "        'src.model.visualization.shap_visualizer',\n"
        "    ),\n"
        ")\n"
    )
    subprocess_env = {**os.environ, "PYTHONPATH": str(_CORE_DIR)}

    # 실행 (Act) — 호스트 sys.modules와 완전 격리된 클린 파이썬 서브프로세스 1회 실행
    completed = subprocess.run(
        [sys.executable, "-c", isolation_script],
        env=subprocess_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    # 검증 (Assert) — 7단계 단조 증가 의존성 격리 불변식 전수 통과
    assert completed.returncode == 0, (
        "Dependency isolation check failed:\n"
        f"stdout={completed.stdout}\nstderr={completed.stderr}"
    )


# ==============================================================================
# 3. deployment/_layout.py 식별자 정규화 · 불변 매핑 · SSOT 상수 동일 참조 계약
# ==============================================================================
def test_normalize_model_identifier_contract_idempotency_and_type_guard() -> None:
    # 준비 (Arrange) — 공백·대소문자·`_`·`-` 혼용, 빈 문자열, 동치 변형, 비문자열 경계 대표값
    normalize = deployment_layout.normalize_model_identifier
    mixed_raw = "  Light_GBM-Regressor  "
    equivalent_variants = ("Cat_Boost", "cat-boost", "  CATBOOST  ")

    # 실행 (Act) — 손계산 기대 입력 및 2회 반복(멱등성) 정규화 수행
    normalized_mixed = normalize(mixed_raw)
    normalized_twice = normalize(normalized_mixed)
    normalized_empty = normalize("")
    normalized_delimiters_only = normalize(" _- ")
    normalized_variants = [normalize(variant) for variant in equivalent_variants]

    # 검증 (Assert) — 손계산 정합성, 멱등성, 동치성, 비문자열 Fail-Fast, 하위 호환 별칭 동일 참조
    assert normalized_mixed == "lightgbmregressor"
    assert normalized_twice == normalized_mixed
    assert normalized_empty == ""
    assert normalized_delimiters_only == ""
    assert normalized_variants == ["catboost", "catboost", "catboost"]

    for invalid_input in (123, None):
        with pytest.raises(TypeError, match="문자열"):
            normalize(invalid_input)  # type: ignore[arg-type]

    assert single_model_loader._normalize_model_identifier is normalize


def test_deployment_layout_immutability_and_ssot_constant_identity() -> None:
    # 준비 (Arrange) — _layout 불변 매핑 및 deployer·loader 공용 상수 목록 수집
    immutable_mappings: tuple[Mapping[str, Any], ...] = (
        deployment_layout.EVALUATION_FIGURE_FILENAMES,
        deployment_layout.XAI_FIGURE_FILENAMES,
    )
    layout_constant_names = [
        name
        for name in vars(deployment_layout)
        if name.isupper() and not name.startswith("_")
    ]

    # 실행 (Act) — deployer 및 loader가 재바인딩한 _layout 공용 상수 목록 추출
    deployer_shared = [
        name for name in layout_constant_names if hasattr(single_model_deployer, name)
    ]
    loader_shared = [
        name for name in layout_constant_names if hasattr(single_model_loader, name)
    ]

    # 검증 (Assert) — MappingProxyType 쓰기 차단(TypeError) 및 _layout 상수 동일 객체 참조(is)
    for mapping in immutable_mappings:
        assert isinstance(mapping, MappingProxyType)
        with pytest.raises(TypeError):
            mapping["__illegal_mutation__"] = "mutated"  # type: ignore[index]

    assert len(deployer_shared) > 0
    assert len(loader_shared) > 0
    assert (
        single_model_deployer.EVALUATION_FIGURE_FILENAMES
        is deployment_layout.EVALUATION_FIGURE_FILENAMES
    )
    assert (
        single_model_loader.EVALUATION_FIGURE_FILENAMES
        is deployment_layout.EVALUATION_FIGURE_FILENAMES
    )
    assert (
        single_model_deployer.XAI_FIGURE_FILENAMES
        is deployment_layout.XAI_FIGURE_FILENAMES
    )
    assert (
        single_model_loader.XAI_FIGURE_FILENAMES
        is deployment_layout.XAI_FIGURE_FILENAMES
    )
    for name in deployer_shared:
        assert getattr(single_model_deployer, name) is getattr(deployment_layout, name)
    for name in loader_shared:
        assert getattr(single_model_loader, name) is getattr(deployment_layout, name)


# ==============================================================================
# 4. ChampionModelSelector 다형성 AbstractRegressor 타입 힌트 계약
# ==============================================================================
def test_champion_selector_polymorphic_abstract_regressor_type_contract() -> None:
    # 준비 (Arrange) — ChampionSelectionResult DTO 및 ChampionModelSelector.select_champion 메서드

    # 실행 (Act) — 런타임 평가된 타입 힌트 딕셔너리 조회
    result_hints = get_type_hints(ChampionSelectionResult)
    select_hints = get_type_hints(ChampionModelSelector.select_champion)
    models_param_hint = select_hints["models"]

    # 검증 (Assert) — champion_model 및 select_champion(models) 값 타입이 AbstractRegressor로 계약됨
    assert result_hints["champion_model"] is AbstractRegressor
    assert get_origin(models_param_hint) is dict
    assert get_args(models_param_hint) == (str, AbstractRegressor)
    assert select_hints["return"] is ChampionSelectionResult
