"""단일 모델 배포(qualified_models 영속화) 및 로더 Fail-Closed 적격 풀 인계 계약 단위 테스트."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from src.model.deployment.single_model_deployer import (
    FINAL_VERDICT_COL,
    VERDICT_DISQUALIFIED,
    VERDICT_QUALIFIED,
    deploy_single_model,
)
from src.model.deployment.single_model_loader import (
    LoadedSingleModelArtifacts,
    load_single_model,
)


# ==============================================================================
# Deterministic Picklable Dummy Regressors & Toy Artifact Builders
# ==============================================================================


class DeterministicLinearRegressor:
    """joblib 직렬화 가능한 초소형 결정론적 선형 회귀기(scikit-learn get_params 호환)."""

    def __init__(self, tag: str = "base", scale: float = 1.0, bias: float = 0.0) -> None:
        self.tag = tag
        self.scale = scale
        self.bias = bias

    def get_params(self) -> Dict[str, Any]:
        """하이퍼파라미터 추출 계약 검증용 파라미터 딕셔너리를 반환합니다."""
        return {"tag": self.tag, "scale": self.scale, "bias": self.bias}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """첫 번째 피처에 결정론적 선형 변환을 적용한 예측 벡터를 반환합니다."""
        first_col = X.iloc[:, 0].to_numpy(dtype=np.float64)
        return first_col * self.scale + self.bias


class MinimalPredictOnlyRegressor:
    """get_params 인터페이스가 없는 최소 회귀기(하이퍼파라미터 빈 딕셔너리 폴백 검증용)."""

    def __init__(self, constant_prediction: float = 0.01) -> None:
        self.constant_prediction = constant_prediction

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """고정 상수 예측 벡터를 반환합니다."""
        return np.full(len(X), self.constant_prediction, dtype=np.float64)


def _build_toy_holdout_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """고정된 6행 DatetimeIndex Holdout 피처 행렬과 타깃 시계열을 생성합니다."""
    dates = pd.date_range("2025-01-02", periods=6, freq="B")
    X_test = pd.DataFrame(
        {
            "f_mom": [0.10, 0.20, 0.30, -0.10, -0.20, -0.30],
            "f_vol": [0.50, 0.40, 0.30, 0.60, 0.70, 0.80],
        },
        index=dates,
        dtype=np.float64,
    )
    y_test = pd.Series(
        [0.08, 0.10, 0.19, -0.06, -0.07, -0.18],
        index=dates,
        name="target_return_20d",
        dtype=np.float64,
    )
    return X_test, y_test


def _build_toy_shap_result(
    n_rows: int,
    *,
    as_dataframe: bool = False,
    as_3d_array: bool = False,
    with_precomputed_importance: bool = True,
    with_optional_audits: bool = False,
    use_fallback_additivity_report: bool = False,
) -> SimpleNamespace:
    """결정론적 초소형 SHAP 결과 DTO를 구성합니다."""
    # 피처 2개(f_mom, f_vol)에 대해 손계산 가능한 고정 SHAP 행렬 생성
    base_matrix = np.array(
        [
            [0.10, -0.02],
            [0.20, -0.04],
            [0.30, -0.06],
            [-0.10, 0.02],
            [-0.20, 0.04],
            [-0.30, 0.06],
        ][:n_rows],
        dtype=np.float64,
    )
    if as_dataframe:
        raw_shap: Any = pd.DataFrame(base_matrix, columns=["f_mom", "f_vol"])
    elif as_3d_array:
        raw_shap = base_matrix[:, :, np.newaxis]
    else:
        raw_shap = base_matrix

    attrs: Dict[str, Any] = {
        "model_name": "XGBoost",
        "shap_values": raw_shap,
        "base_value": 0.015,
        "background_samples_count": n_rows,
    }

    if use_fallback_additivity_report:
        attrs["additivity_audit"] = None
        attrs["audit_summary_report"] = pd.DataFrame({"max_residual": [2.5e-5]})
    else:
        attrs["additivity_audit"] = SimpleNamespace(maximum_absolute_error=1.25e-6)

    if with_precomputed_importance:
        attrs["feature_importance_report"] = pd.DataFrame(
            {
                "Feature Name": ["f_mom", "f_vol"],
                "Mean |SHAP|": [0.20, 0.04],
                "Contribution Ratio": [83.3333333333, 16.6666666667],
                "SHAP Std": [0.2160246899, 0.0432049380],
                "Signal Corr": [1.0, -1.0],
                "Rank": [1, 2],
            }
        )

    if with_optional_audits:
        attrs["inflection_policy_result"] = SimpleNamespace(
            policy_summary_dataframe=pd.DataFrame(
                {"feature": ["f_mom"], "cutoff": [0.05], "regime": ["bull"]}
            )
        )
        attrs["regime_cohort_result"] = SimpleNamespace(
            regime_audit_dataframe=pd.DataFrame(
                {"regime": ["bull", "bear"], "mean_target": [0.03, -0.02]}
            )
        )

    return SimpleNamespace(**attrs)


def _build_candidate_models() -> Dict[str, Any]:
    """서로 다른 예측식과 식별 태그를 갖는 후보 단일 모델 3종 딕셔너리를 반환합니다."""
    return {
        "XGBoost": DeterministicLinearRegressor(tag="xgb", scale=0.5, bias=0.01),
        "Random_Forest": DeterministicLinearRegressor(tag="rf", scale=0.25, bias=0.02),
        "ElasticNet": DeterministicLinearRegressor(tag="enet", scale=-0.1, bias=0.0),
    }


def _build_batch_result(
    best_models: Dict[str, Any],
    *,
    include_leaderboard: bool = True,
) -> SimpleNamespace:
    """일괄 HPO 결과 DTO를 구성합니다."""
    leaderboard: Optional[pd.DataFrame] = None
    if include_leaderboard:
        leaderboard = pd.DataFrame(
            {
                "model_name": list(best_models.keys()),
                "cv_score": [round(0.90 - 0.10 * idx, 2) for idx in range(len(best_models))],
            }
        )
    return SimpleNamespace(
        best_models=best_models,
        total_elapsed_seconds=12.5,
        leaderboard=leaderboard,
    )


def _clone_artifacts(baseline_root: Path, destination: Path) -> Path:
    """읽기 전용 베이스라인 아티팩트를 함수별 tmp_path로 복제해 변조 테스트를 완전 격리합니다."""
    shutil.copytree(baseline_root, destination)
    return destination


@pytest.fixture
def toy_holdout_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """테스트별 독립된 6행 DatetimeIndex Holdout 피처 행렬과 타깃 시계열을 제공합니다."""
    return _build_toy_holdout_dataset()


@pytest.fixture(scope="module")
def standard_deployed_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """적격 2종(XGBoost, Random_Forest)·탈락 1종(ElasticNet)이 1회 배포된 읽기 전용 베이스라인입니다."""
    X_test, y_test = _build_toy_holdout_dataset()
    best_models = _build_candidate_models()
    qualified_names: Tuple[str, ...] = ("XGBoost", "Random_Forest")
    audit_report = pd.DataFrame(
        {
            FINAL_VERDICT_COL: [
                VERDICT_QUALIFIED if name in qualified_names else VERDICT_DISQUALIFIED
                for name in best_models
            ],
            "composite_score": [0.91, 0.84, 0.42],
        },
        index=pd.Index(list(best_models.keys()), name="model_name"),
    )
    champion_result = SimpleNamespace(
        champion_model_name="XGBoost",
        champion_model=best_models["XGBoost"],
        is_fallback=False,
        evaluation_results={name: SimpleNamespace(ok=True) for name in best_models},
        audit_report=audit_report,
        qualified_model_names=qualified_names,
    )
    baseline_root = tmp_path_factory.mktemp("baseline_qualified_artifacts")
    deploy_single_model(
        champion_result=champion_result,
        shap_result=_build_toy_shap_result(len(X_test)),
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=_build_batch_result(best_models),
        artifact_root=baseline_root,
    )
    return baseline_root


# ==============================================================================
# A. 적격/탈락 메타데이터 영속화 계약 (deploy_single_model)
# ==============================================================================


def test_deploy_persists_qualification_metadata_from_index_audit_report_with_nan_verdict(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — 인덱스형 audit_report(소문자·공백 패딩 + NaN 판정)와 상충하는 qualified_model_names 동시 주입
    X_test, y_test = toy_holdout_dataset
    X_before = X_test.copy(deep=True)
    best_models: Dict[str, Any] = {
        **_build_candidate_models(),
        "Ridge_NaN": DeterministicLinearRegressor(tag="ridge", scale=0.1, bias=0.0),
        "Unlisted_Minimal": MinimalPredictOnlyRegressor(constant_prediction=0.005),
    }
    audit_report = pd.DataFrame(
        {
            FINAL_VERDICT_COL: [
                VERDICT_QUALIFIED,
                "  qualified  ",
                VERDICT_DISQUALIFIED,
                np.nan,
            ],
            "holdout_score": np.array([0.92, 0.85, 0.41, 0.30], dtype=np.float64),
        },
        index=["XGBoost", "Random_Forest", "ElasticNet", "Ridge_NaN"],
    )
    summary_report = pd.DataFrame(
        {
            "metric": ["rank_ic"],
            "value": [np.float64(0.18)],
            "as_of": [pd.Timestamp("2025-01-09")],
            "artifact_dir": [tmp_path],
        }
    )
    champion_result = SimpleNamespace(
        champion_model_name="XGBoost",
        champion_model=best_models["XGBoost"],
        is_fallback=False,
        evaluation_results={
            "XGBoost": SimpleNamespace(),
            "Random_Forest": SimpleNamespace(),
            "ElasticNet": SimpleNamespace(),
            "Ridge_NaN": SimpleNamespace(),
            "Unlisted_Minimal": SimpleNamespace(),
        },
        audit_report=audit_report,
        # audit_report 최우선 순위 검증을 위해 의도적으로 상충하는 적격 목록을 동시 주입
        qualified_model_names=("ElasticNet", "Ridge_NaN"),
        champion_summary_report=summary_report,
    )
    artifact_root = tmp_path / "artifacts_index_audit"

    # 실행 (Act)
    paths = deploy_single_model(
        champion_result=champion_result,
        shap_result=_build_toy_shap_result(
            len(X_test),
            as_dataframe=True,
            with_precomputed_importance=True,
            with_optional_audits=True,
        ),
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=_build_batch_result(best_models),
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — 입력 불변성, audit_report 최우선 적격·탈락·NaN 처리 및 예측 계약 정합
    pd.testing.assert_frame_equal(X_test, X_before)

    champion_meta = json.loads(
        (paths["metadata"] / "champion_metadata.json").read_text(encoding="utf-8")
    )
    assert champion_meta["model_name"] == "XGBoost"
    assert champion_meta["is_fallback"] is False
    assert champion_meta["qualified_models"] == ["XGBoost", "Random_Forest"]
    assert champion_meta["disqualified_models"] == [
        "ElasticNet",
        "Ridge_NaN",
        "Unlisted_Minimal",
    ]
    assert champion_meta["qualified_count"] == 2
    assert champion_meta["feature_names"] == ["f_mom", "f_vol"]
    assert champion_meta["feature_count"] == 2
    assert champion_meta["hyperparameters"] == {"tag": "xgb", "scale": 0.5, "bias": 0.01}
    assert len(champion_meta["audit_report"]) == 4
    assert len(champion_meta["champion_summary_report"]) == 1

    trained_meta = json.loads(
        (paths["metadata"] / "trained_models_metadata.json").read_text(encoding="utf-8")
    )
    assert trained_meta["model_count"] == 5
    assert trained_meta["qualified_models"] == ["XGBoost", "Random_Forest"]
    assert trained_meta["disqualified_models"] == [
        "ElasticNet",
        "Ridge_NaN",
        "Unlisted_Minimal",
    ]
    assert trained_meta["qualified_count"] == 2
    assert trained_meta["models"]["XGBoost"][FINAL_VERDICT_COL] == VERDICT_QUALIFIED
    assert trained_meta["models"]["Random_Forest"][FINAL_VERDICT_COL] == VERDICT_QUALIFIED
    assert trained_meta["models"]["ElasticNet"][FINAL_VERDICT_COL] == VERDICT_DISQUALIFIED
    assert trained_meta["models"]["Ridge_NaN"][FINAL_VERDICT_COL] == VERDICT_DISQUALIFIED
    assert trained_meta["models"]["Unlisted_Minimal"][FINAL_VERDICT_COL] == VERDICT_DISQUALIFIED
    assert trained_meta["models"]["Unlisted_Minimal"]["hyperparameters"] == {}

    predictions_df = pd.read_parquet(paths["strategy_handoff"] / "test_predictions.parquet")
    expected_preds = X_test["f_mom"].to_numpy() * 0.5 + 0.01
    expected_residuals = np.array([0.02, -0.01, 0.03, -0.02, 0.02, -0.04], dtype=np.float64)
    np.testing.assert_allclose(
        predictions_df["target_true"].to_numpy(),
        y_test.to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(predictions_df["prediction"].to_numpy(), expected_preds, atol=1e-12)
    np.testing.assert_allclose(
        predictions_df["residual"].to_numpy(),
        expected_residuals,
        atol=1e-12,
    )
    assert isinstance(predictions_df.index, pd.DatetimeIndex)
    assert (paths["data"] / "inflection_policy_summary.parquet").is_file()
    assert (paths["data"] / "regime_cohort_audit.parquet").is_file()


def test_deploy_persists_qualification_metadata_from_model_name_column_audit_report(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — RangeIndex + model_name 컬럼형 audit_report(비표준 판정 "PENDING" 포함), evaluation_results 부재
    X_test, y_test = toy_holdout_dataset
    best_models = _build_candidate_models()
    audit_report = pd.DataFrame(
        {
            "model_name": ["XGBoost", "Random_Forest", "ElasticNet"],
            FINAL_VERDICT_COL: ["QUALIFIED", "PENDING", "disqualified"],
        }
    )
    champion_result = SimpleNamespace(
        champion_model_name="XGBoost",
        champion_model=best_models["XGBoost"],
        is_fallback=False,
        audit_report=audit_report,
    )
    artifact_root = tmp_path / "artifacts_col_audit"

    # 실행 (Act)
    paths = deploy_single_model(
        champion_result=champion_result,
        shap_result=_build_toy_shap_result(len(X_test)),
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=_build_batch_result(best_models),
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — model_name 컬럼 기준 QUALIFIED 외 비표준 판정("PENDING")도 Fail-Closed 탈락 분류 확인
    champion_meta = json.loads(
        (paths["metadata"] / "champion_metadata.json").read_text(encoding="utf-8")
    )
    trained_meta = json.loads(
        (paths["metadata"] / "trained_models_metadata.json").read_text(encoding="utf-8")
    )

    assert champion_meta["qualified_models"] == ["XGBoost"]
    assert champion_meta["disqualified_models"] == ["Random_Forest", "ElasticNet"]
    assert champion_meta["qualified_count"] == 1

    assert trained_meta["qualified_models"] == ["XGBoost"]
    assert trained_meta["disqualified_models"] == ["Random_Forest", "ElasticNet"]
    assert trained_meta["qualified_count"] == 1
    assert trained_meta["models"]["XGBoost"][FINAL_VERDICT_COL] == VERDICT_QUALIFIED
    assert trained_meta["models"]["Random_Forest"][FINAL_VERDICT_COL] == "PENDING"
    assert trained_meta["models"]["ElasticNet"][FINAL_VERDICT_COL] == VERDICT_DISQUALIFIED


@pytest.mark.parametrize(
    "audit_report_case",
    ["none", "empty_dataframe", "missing_final_verdict_col"],
)
def test_deploy_uses_qualified_model_names_tuple_when_audit_report_unavailable(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
    audit_report_case: str,
) -> None:
    # 준비 (Arrange) — audit_report가 None·빈 DataFrame·final_verdict 결손일 때 qualified_model_names 폴백
    X_test, y_test = toy_holdout_dataset
    best_models = _build_candidate_models()
    if audit_report_case == "none":
        audit_report: Optional[pd.DataFrame] = None
    elif audit_report_case == "empty_dataframe":
        audit_report = pd.DataFrame(columns=[FINAL_VERDICT_COL])
    else:
        audit_report = pd.DataFrame({"score": [0.9]})

    champion_result = SimpleNamespace(
        champion_model_name="XGBoost",
        champion_model=best_models["XGBoost"],
        is_fallback=False,
        audit_report=audit_report,
        qualified_model_names=("XGBoost", "Random_Forest", "XGBoost"),
    )
    artifact_root = tmp_path / f"artifacts_attr_fallback_{audit_report_case}"

    # 실행 (Act)
    paths = deploy_single_model(
        champion_result=champion_result,
        shap_result=_build_toy_shap_result(len(X_test)),
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=_build_batch_result(best_models),
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — KeyError 없이 중복 제거된 적격 목록과 탈락 모델(ElasticNet) 정확 분리 확인
    champion_meta = json.loads(
        (paths["metadata"] / "champion_metadata.json").read_text(encoding="utf-8")
    )
    trained_meta = json.loads(
        (paths["metadata"] / "trained_models_metadata.json").read_text(encoding="utf-8")
    )

    assert champion_meta["qualified_models"] == ["XGBoost", "Random_Forest"]
    assert champion_meta["disqualified_models"] == []
    assert champion_meta["qualified_count"] == 2

    assert trained_meta["qualified_models"] == ["XGBoost", "Random_Forest"]
    assert trained_meta["disqualified_models"] == ["ElasticNet"]
    assert trained_meta["qualified_count"] == 2
    assert trained_meta["models"]["XGBoost"][FINAL_VERDICT_COL] == VERDICT_QUALIFIED
    assert trained_meta["models"]["Random_Forest"][FINAL_VERDICT_COL] == VERDICT_QUALIFIED
    assert trained_meta["models"]["ElasticNet"][FINAL_VERDICT_COL] == VERDICT_DISQUALIFIED


def test_deploy_preserves_empty_qualified_model_names_fail_closed_without_legacy_fallback(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — audit_report 부재 + 빈 튜플 qualified_model_names=() + is_fallback=True
    X_test, y_test = toy_holdout_dataset
    best_models = _build_candidate_models()
    champion_result = SimpleNamespace(
        champion_model_name="ElasticNet",
        champion_model=best_models["ElasticNet"],
        is_fallback=True,
        audit_report=None,
        qualified_model_names=(),
    )
    artifact_root = tmp_path / "artifacts_empty_tuple"

    # 실행 (Act)
    paths = deploy_single_model(
        champion_result=champion_result,
        shap_result=_build_toy_shap_result(len(X_test)),
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=_build_batch_result(best_models),
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — 레거시 전체 적격 폴백으로 오작동하지 않고 공집합 Fail-Closed 보존
    champion_meta = json.loads(
        (paths["metadata"] / "champion_metadata.json").read_text(encoding="utf-8")
    )
    trained_meta = json.loads(
        (paths["metadata"] / "trained_models_metadata.json").read_text(encoding="utf-8")
    )

    assert champion_meta["is_fallback"] is True
    assert champion_meta["qualified_models"] == []
    assert champion_meta["disqualified_models"] == ["ElasticNet"]
    assert champion_meta["qualified_count"] == 0

    assert trained_meta["qualified_models"] == []
    assert trained_meta["disqualified_models"] == ["XGBoost", "Random_Forest", "ElasticNet"]
    assert trained_meta["qualified_count"] == 0
    for model_name in best_models:
        assert trained_meta["models"][model_name][FINAL_VERDICT_COL] == VERDICT_DISQUALIFIED


def test_deploy_legacy_champion_result_without_qualification_attrs_falls_back_safely(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — audit_report 및 qualified_model_names 모두 없는 레거시 객체 + 3D SHAP·동적 중요도·무명 y_test
    X_test, y_test = toy_holdout_dataset
    unnamed_y = y_test.rename(None)
    best_models = {
        "XGBoost": DeterministicLinearRegressor(tag="xgb", scale=0.5, bias=0.01),
        "ElasticNet": DeterministicLinearRegressor(tag="enet", scale=-0.1, bias=0.0),
    }
    legacy_champion_result = SimpleNamespace(
        champion_model_name="XGBoost",
        champion_model=best_models["XGBoost"],
    )
    artifact_root = tmp_path / "artifacts_legacy"

    # 실행 (Act)
    paths = deploy_single_model(
        champion_result=legacy_champion_result,
        shap_result=_build_toy_shap_result(
            len(X_test),
            as_3d_array=True,
            with_precomputed_importance=False,
            use_fallback_additivity_report=True,
        ),
        X_test=X_test,
        y_test=unnamed_y,
        batch_optimization_result=_build_batch_result(best_models, include_leaderboard=False),
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — 레거시 객체 하위 호환 안전 폴백(전 후보 적격) 및 동적 XAI·기본 타깃명 검증
    champion_meta = json.loads(
        (paths["metadata"] / "champion_metadata.json").read_text(encoding="utf-8")
    )
    trained_meta = json.loads(
        (paths["metadata"] / "trained_models_metadata.json").read_text(encoding="utf-8")
    )
    xai_summary = json.loads(
        (paths["data"] / "xai_summary.json").read_text(encoding="utf-8")
    )
    importance_df = pd.read_parquet(paths["data"] / "feature_importance_report.parquet")
    features_target_df = pd.read_parquet(
        paths["strategy_handoff"] / "test_features_and_target.parquet"
    )

    assert champion_meta["qualified_models"] == ["XGBoost"]
    assert champion_meta["disqualified_models"] == []
    assert champion_meta["qualified_count"] == 1
    assert champion_meta["is_fallback"] is False

    assert trained_meta["qualified_models"] == ["XGBoost", "ElasticNet"]
    assert trained_meta["disqualified_models"] == []
    assert trained_meta["qualified_count"] == 2
    assert trained_meta["models"]["XGBoost"][FINAL_VERDICT_COL] == VERDICT_QUALIFIED
    assert trained_meta["models"]["ElasticNet"][FINAL_VERDICT_COL] == VERDICT_QUALIFIED

    assert "target_return_20d" in features_target_df.columns
    assert xai_summary["max_additivity_axiom_error"] == pytest.approx(2.5e-5, abs=1e-12)
    # 손계산 오라클: |f_mom| 평균 = (0.1+0.2+0.3+0.1+0.2+0.3)/6 = 0.20, |f_vol| 평균 = 0.04
    assert list(importance_df["Feature Name"]) == ["f_mom", "f_vol"]
    assert importance_df.loc[0, "Mean |SHAP|"] == pytest.approx(0.20, abs=1e-12)
    assert importance_df.loc[1, "Mean |SHAP|"] == pytest.approx(0.04, abs=1e-12)
    assert list(importance_df["Rank"]) == [1, 2]


# ==============================================================================
# B. 적격 풀 전용 로드 & Fail-Closed 계약 (load_single_model)
# ==============================================================================


def test_load_qualified_deserializes_only_qualified_models_and_never_loads_disqualified(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
    standard_deployed_artifacts: Path,
) -> None:
    # 준비 (Arrange) — 베이스라인 복제 후 탈락 바이너리(ElasticNet.pkl)를 의도적 비정상 바이트로 훼손
    X_test, _ = toy_holdout_dataset
    artifact_root = _clone_artifacts(
        standard_deployed_artifacts,
        tmp_path / "artifacts_qualified_only",
    )
    (artifact_root / "models" / "ElasticNet.pkl").write_bytes(b"CORRUPTED_DISQUALIFIED_BINARY")

    # 실행 (Act)
    loaded = load_single_model(model="qualified", artifact_root=artifact_root)

    # 검증 (Assert) — 적격 모델 2종만 역직렬화, 탈락 모델 배제 및 qualified_model_names 정합
    assert isinstance(loaded, LoadedSingleModelArtifacts)
    assert list(loaded.models.keys()) == ["XGBoost", "Random_Forest"]
    assert "ElasticNet" not in loaded.models
    assert loaded.qualified_model_names == ("XGBoost", "Random_Forest")
    assert loaded.model is loaded.models["XGBoost"]
    assert loaded.models["XGBoost"].tag == "xgb"
    assert loaded.models["Random_Forest"].tag == "rf"
    assert loaded.metadata["model_name"] == "XGBoost"
    assert loaded.metadata["hyperparameters"]["tag"] == "xgb"

    np.testing.assert_allclose(
        loaded.models["XGBoost"].predict(X_test),
        X_test["f_mom"].to_numpy() * 0.5 + 0.01,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        loaded.models["Random_Forest"].predict(X_test),
        X_test["f_mom"].to_numpy() * 0.25 + 0.02,
        atol=1e-12,
    )
    assert loaded.batch_leaderboard is not None
    assert len(loaded.test_predictions) == len(X_test)
    assert loaded.artifact_paths["trained_models_metadata"].is_file()


def test_load_qualified_resolves_case_and_delimiter_normalized_names(
    tmp_path: Path,
    standard_deployed_artifacts: Path,
) -> None:
    # 준비 (Arrange) — 공백 패딩·대소문자·구분자 변형 및 중복 항목이 포함된 qualified_models 구성
    artifact_root = _clone_artifacts(
        standard_deployed_artifacts,
        tmp_path / "artifacts_qualified_norm",
    )
    trained_meta_path = artifact_root / "models" / "metadata" / "trained_models_metadata.json"
    trained_meta = json.loads(trained_meta_path.read_text(encoding="utf-8"))
    trained_meta["qualified_models"] = ["  xgboost  ", "random-forest", "xgboost"]
    trained_meta_path.write_text(json.dumps(trained_meta), encoding="utf-8")

    # 실행 (Act)
    loaded = load_single_model(model="qualified", artifact_root=artifact_root)

    # 검증 (Assert) — strip·중복 제거 및 정규화 매칭을 통해 정규 디스크 파일명 키로 적격 2종 정확 복원
    assert list(loaded.models.keys()) == ["XGBoost", "Random_Forest"]
    assert loaded.models["XGBoost"].tag == "xgb"
    assert loaded.models["Random_Forest"].tag == "rf"
    assert loaded.qualified_model_names == ("xgboost", "random-forest")


def test_load_qualified_explicit_empty_list_in_trained_metadata_blocks_champion_fallback(
    tmp_path: Path,
    standard_deployed_artifacts: Path,
) -> None:
    # 준비 (Arrange) — champion_metadata에는 적격 모델이 있으나 trained_models_metadata에 qualified_models: [] 명시
    artifact_root = _clone_artifacts(
        standard_deployed_artifacts,
        tmp_path / "artifacts_explicit_empty",
    )
    trained_meta_path = artifact_root / "models" / "metadata" / "trained_models_metadata.json"
    trained_meta = json.loads(trained_meta_path.read_text(encoding="utf-8"))
    trained_meta["qualified_models"] = []
    trained_meta_path.write_text(json.dumps(trained_meta), encoding="utf-8")

    # 실행 및 검증 (Act & Assert) — champion_metadata로 오폴백하지 않고 즉시 ValueError(Fail-Closed)
    with pytest.raises(ValueError, match="비어 있거나 메타데이터에 존재하지 않습니다"):
        load_single_model(model="qualified", artifact_root=artifact_root)


@pytest.mark.parametrize("trained_meta_state", ["key_absent", "explicit_null"])
def test_load_qualified_falls_back_to_champion_metadata_when_key_absent_or_null(
    tmp_path: Path,
    standard_deployed_artifacts: Path,
    trained_meta_state: str,
) -> None:
    # 준비 (Arrange) — trained_models_metadata의 qualified_models가 키 부재 또는 null이고 champion_metadata만 유효
    artifact_root = _clone_artifacts(
        standard_deployed_artifacts,
        tmp_path / f"artifacts_fallback_{trained_meta_state}",
    )
    champion_meta_path = artifact_root / "models" / "metadata" / "champion_metadata.json"
    champion_meta = json.loads(champion_meta_path.read_text(encoding="utf-8"))
    champion_meta["qualified_models"] = ["XGBoost"]
    champion_meta_path.write_text(json.dumps(champion_meta), encoding="utf-8")

    trained_meta_path = artifact_root / "models" / "metadata" / "trained_models_metadata.json"
    trained_meta = json.loads(trained_meta_path.read_text(encoding="utf-8"))
    if trained_meta_state == "key_absent":
        del trained_meta["qualified_models"]
    else:
        trained_meta["qualified_models"] = None
    trained_meta_path.write_text(json.dumps(trained_meta), encoding="utf-8")

    # 실행 (Act)
    loaded = load_single_model(model="qualified", artifact_root=artifact_root)

    # 검증 (Assert) — 키 부재·null 시에만 champion_metadata로 안전 폴백하여 적격 1종만 로드
    assert list(loaded.models.keys()) == ["XGBoost"]
    assert loaded.qualified_model_names == ("XGBoost",)
    assert loaded.models["XGBoost"].tag == "xgb"


@pytest.mark.parametrize(
    ("scenario", "expected_pattern"),
    [
        ("empty_qualified_list", "비어 있거나 메타데이터에 존재하지 않습니다"),
        ("missing_qualified_key_in_both", "비어 있거나 메타데이터에 존재하지 않습니다"),
        ("corrupted_non_list_string", "형식이 올바르지 않습니다"),
        ("missing_qualified_binary", r"바이너리\(\.pkl\)가 디스크에 누락되었습니다.*Random_Forest"),
    ],
)
def test_load_qualified_raises_value_error_on_fail_closed_violations(
    tmp_path: Path,
    standard_deployed_artifacts: Path,
    scenario: str,
    expected_pattern: str,
) -> None:
    # 준비 (Arrange) — 공집합·계약 누락·비리스트 오염·적격 바이너리 유실 각 Fail-Closed 위반 시나리오 구성
    artifact_root = _clone_artifacts(
        standard_deployed_artifacts,
        tmp_path / f"artifacts_{scenario}",
    )
    trained_meta_path = artifact_root / "models" / "metadata" / "trained_models_metadata.json"
    champion_meta_path = artifact_root / "models" / "metadata" / "champion_metadata.json"
    trained_meta = json.loads(trained_meta_path.read_text(encoding="utf-8"))
    champion_meta = json.loads(champion_meta_path.read_text(encoding="utf-8"))

    if scenario == "empty_qualified_list":
        trained_meta["qualified_models"] = ["  "]
        champion_meta["qualified_models"] = []
    elif scenario == "missing_qualified_key_in_both":
        trained_meta.pop("qualified_models", None)
        champion_meta.pop("qualified_models", None)
    elif scenario == "corrupted_non_list_string":
        trained_meta["qualified_models"] = "XGBoost"
    elif scenario == "missing_qualified_binary":
        (artifact_root / "models" / "Random_Forest.pkl").unlink()

    trained_meta_path.write_text(json.dumps(trained_meta), encoding="utf-8")
    champion_meta_path.write_text(json.dumps(champion_meta), encoding="utf-8")

    # 실행 및 검증 (Act & Assert) — 탈락 모델(ElasticNet) 대체 없이 가드 고유 ValueError 차단 확인
    with pytest.raises(ValueError, match=expected_pattern):
        load_single_model(model="qualified", artifact_root=artifact_root)


# ==============================================================================
# C. 기존 모드 하위 호환 및 핵심 경계·Fail-Fast 검증
# ==============================================================================


def test_load_legacy_modes_preserve_selection_and_qualified_metadata(
    standard_deployed_artifacts: Path,
) -> None:
    # 준비 (Arrange) — 읽기 전용 표준 베이스라인 아티팩트 직접 참조
    artifact_root = standard_deployed_artifacts

    # 실행 (Act) — champion, all, 단일 모델(대소문자·구분자 변형), 복수 모델 리스트(champion 별칭 포함) 로드
    loaded_champion = load_single_model(model="champion", artifact_root=artifact_root)
    loaded_all = load_single_model(model="all", artifact_root=artifact_root)
    loaded_single = load_single_model(model="random-forest", artifact_root=artifact_root)
    loaded_list = load_single_model(
        model=["ELASTIC_NET", "champion"],
        artifact_root=artifact_root,
    )

    # 검증 (Assert) — 모드별 역직렬화 모델 집합, 주 모델 메타데이터 동기화 및 qualified_model_names 일관성 확인
    expected_qualified = ("XGBoost", "Random_Forest")

    assert list(loaded_champion.models.keys()) == ["XGBoost"]
    assert loaded_champion.model.tag == "xgb"
    assert loaded_champion.metadata["model_name"] == "XGBoost"
    assert loaded_champion.qualified_model_names == expected_qualified

    assert set(loaded_all.models.keys()) == {"XGBoost", "Random_Forest", "ElasticNet"}
    assert loaded_all.qualified_model_names == expected_qualified

    assert list(loaded_single.models.keys()) == ["Random_Forest"]
    assert loaded_single.model.tag == "rf"
    assert loaded_single.metadata["model_name"] == "Random_Forest"
    assert loaded_single.metadata["hyperparameters"]["tag"] == "rf"
    assert loaded_single.qualified_model_names == expected_qualified

    assert list(loaded_list.models.keys()) == ["ElasticNet", "champion_single_model"]
    assert loaded_list.model.tag == "enet"
    assert loaded_list.models["champion_single_model"].tag == "xgb"
    assert loaded_list.qualified_model_names == expected_qualified


def test_load_champion_mode_normalizes_missing_qualified_keys_to_empty_tuple(
    tmp_path: Path,
    standard_deployed_artifacts: Path,
) -> None:
    # 준비 (Arrange) — 양쪽 메타데이터에서 qualified_models 키를 모두 제거한 레거시 아티팩트 복제
    artifact_root = _clone_artifacts(
        standard_deployed_artifacts,
        tmp_path / "artifacts_legacy_no_qualified_key",
    )
    for filename in ("trained_models_metadata.json", "champion_metadata.json"):
        meta_path = artifact_root / "models" / "metadata" / filename
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        payload.pop("qualified_models", None)
        meta_path.write_text(json.dumps(payload), encoding="utf-8")

    # 실행 (Act)
    loaded = load_single_model(model="champion", artifact_root=artifact_root)

    # 검증 (Assert) — 레거시 champion 모드 정상 복원 및 qualified_model_names 빈 튜플(()) 계약 확인
    assert list(loaded.models.keys()) == ["XGBoost"]
    assert loaded.model.tag == "xgb"
    assert isinstance(loaded.qualified_model_names, tuple)
    assert loaded.qualified_model_names == ()


def test_load_recovers_feature_importance_from_shap_and_tolerates_corrupt_optional_tables(
    tmp_path: Path,
    standard_deployed_artifacts: Path,
) -> None:
    # 준비 (Arrange) — 베이스라인 복제 후 feature_importance_report 및 선택 감사 테이블 손상 구성
    artifact_root = _clone_artifacts(
        standard_deployed_artifacts,
        tmp_path / "artifacts_xai_recovery",
    )
    xai_data_dir = artifact_root / "xai" / "data"
    (xai_data_dir / "feature_importance_report.parquet").write_bytes(b"NOT_A_PARQUET")
    (xai_data_dir / "inflection_policy_summary.parquet").write_bytes(b"NOT_A_PARQUET")
    (xai_data_dir / "regime_cohort_audit.parquet").write_bytes(b"NOT_A_PARQUET")

    # 실행 (Act)
    loaded = load_single_model(model="champion", artifact_root=artifact_root)

    # 검증 (Assert) — 원시 SHAP 행렬 기반 중요도표 자동 복원 및 선택 테이블 None 안전 격리
    assert list(loaded.feature_importance_report["Feature Name"]) == ["f_mom", "f_vol"]
    assert loaded.feature_importance_report.loc[0, "Mean |SHAP|"] == pytest.approx(0.20, abs=1e-12)
    assert loaded.feature_importance_report.loc[1, "Mean |SHAP|"] == pytest.approx(0.04, abs=1e-12)
    assert loaded.feature_importance_report.loc[0, "Signal Corr"] == pytest.approx(1.0, abs=1e-12)
    assert loaded.inflection_policy_summary is None
    assert loaded.regime_cohort_audit is None


@pytest.mark.parametrize(
    ("case_name", "expected_pattern"),
    [
        ("length_mismatch", "일치하지 않습니다"),
        ("empty_dataset", "비어 있습니다"),
        ("non_datetime_index", "DatetimeIndex"),
    ],
)
def test_deploy_fail_fast_on_invalid_inputs(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
    case_name: str,
    expected_pattern: str,
) -> None:
    # 준비 (Arrange) — 입력 길이 불일치, 빈 데이터셋, 비-DatetimeIndex 경계 위반 입력 구성
    X_test, y_test = toy_holdout_dataset
    if case_name == "length_mismatch":
        bad_X, bad_y = X_test, y_test.iloc[:-1]
    elif case_name == "empty_dataset":
        bad_X, bad_y = X_test.iloc[:0], y_test.iloc[:0]
    else:
        bad_X, bad_y = X_test.reset_index(drop=True), y_test.reset_index(drop=True)

    champion_result = SimpleNamespace(
        champion_model_name="XGBoost",
        champion_model=DeterministicLinearRegressor(),
    )

    # 실행 및 검증 (Act & Assert) — 파일 생성 전 즉시 ValueError Fail-Fast 발생
    with pytest.raises(ValueError, match=expected_pattern):
        deploy_single_model(
            champion_result=champion_result,
            shap_result=_build_toy_shap_result(len(X_test)),
            X_test=bad_X,
            y_test=bad_y,
            artifact_root=tmp_path / f"bad_{case_name}",
        )


def test_deploy_champion_only_without_batch_and_load_champion_metadata_fallback(
    tmp_path: Path,
    toy_holdout_dataset: Tuple[pd.DataFrame, pd.Series],
) -> None:
    # 준비 (Arrange) — batch_optimization_result 없이 챔피언 단독 배포 구성
    X_test, y_test = toy_holdout_dataset
    champion_model = DeterministicLinearRegressor(tag="xgb", scale=0.5, bias=0.01)
    audit_report = pd.DataFrame(
        {FINAL_VERDICT_COL: [VERDICT_QUALIFIED]},
        index=["XGBoost"],
    )
    champion_result = SimpleNamespace(
        champion_model_name="XGBoost",
        champion_model=champion_model,
        is_fallback=False,
        audit_report=audit_report,
    )
    artifact_root = tmp_path / "artifacts_champion_only"

    # 실행 (Act) — batch 없이 배포 후 champion 모드로 복원
    paths = deploy_single_model(
        champion_result=champion_result,
        shap_result=_build_toy_shap_result(len(X_test)),
        X_test=X_test,
        y_test=y_test,
        batch_optimization_result=None,
        artifact_root=artifact_root,
    )
    loaded = load_single_model(model="champion", artifact_root=artifact_root)

    # 검증 (Assert) — 배치 산출물 미생성 상태에서도 champion_metadata 기반 적격 목록 및 모델 정상 복원
    assert not (paths["metadata"] / "trained_models_metadata.json").exists()
    assert not (paths["metadata"] / "batch_leaderboard.parquet").exists()
    assert loaded.trained_models_metadata == {}
    assert loaded.batch_leaderboard is None
    assert loaded.qualified_model_names == ("XGBoost",)
    assert loaded.model.tag == "xgb"


@pytest.mark.parametrize(
    ("missing_target", "expected_pattern"),
    [
        ("missing_root_dir", "루트 디렉터리"),
        ("missing_metadata_dir", "하위 디렉터리"),
        ("missing_champion_metadata", "단일 모델 메타데이터 파일이 누락되었습니다"),
    ],
)
def test_load_fail_fast_on_missing_directories_and_required_files(
    tmp_path: Path,
    standard_deployed_artifacts: Path,
    missing_target: str,
    expected_pattern: str,
) -> None:
    # 준비 (Arrange) — 루트 디렉터리·필수 하위 디렉터리·필수 메타데이터 파일 동등 분할 대표 3종 결손 구성
    if missing_target == "missing_root_dir":
        artifact_root = tmp_path / "does_not_exist"
    else:
        artifact_root = _clone_artifacts(
            standard_deployed_artifacts,
            tmp_path / f"artifacts_{missing_target}",
        )
        if missing_target == "missing_metadata_dir":
            shutil.rmtree(artifact_root / "models" / "metadata")
        elif missing_target == "missing_champion_metadata":
            (artifact_root / "models" / "metadata" / "champion_metadata.json").unlink()

    # 실행 및 검증 (Act & Assert) — 프로덕션 사전 검증 가드 고유 메시지로 FileNotFoundError 발생 확인
    with pytest.raises(FileNotFoundError, match=expected_pattern):
        load_single_model(model="champion", artifact_root=artifact_root)


@pytest.mark.parametrize(
    ("invalid_selector", "expected_pattern"),
    [
        ("nonexistent_model", "찾을 수 없습니다"),
        ([], "비어 있습니다"),
        (123, "지원하지 않는"),
    ],
)
def test_load_fail_fast_on_invalid_model_selector(
    standard_deployed_artifacts: Path,
    invalid_selector: Any,
    expected_pattern: str,
) -> None:
    # 준비 (Arrange) — 읽기 전용 표준 베이스라인 아티팩트 직접 참조
    artifact_root = standard_deployed_artifacts

    # 실행 및 검증 (Act & Assert) — 미등록 모델명, 빈 리스트, 미지원 타입 요청 시 가드 고유 ValueError 발생
    with pytest.raises(ValueError, match=expected_pattern):
        load_single_model(model=invalid_selector, artifact_root=artifact_root)
