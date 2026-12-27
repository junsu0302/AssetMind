"""
[모듈 목적 및 상세 설명]
`ensemble_optimizer.optimize_ensemble`에서 확정된 가중치 패키지와 8종(또는 임의의 M >= 2종)
단일 모델들의 Out-of-Fold(OOF) 및 Holdout Test 예측 행렬을 입력받아, 사후 분산 참조(Look-ahead Bias)가
차단된 10대 평가지표 산출, 5대 도메인 게이트 적격성 감사, 최적화 단계별 Ablation 워터폴,
다각화 시너지 진단 및 Champion-Challenger 통계적 우월성 검정을 일괄 오케스트레이션하는
앙상블 사후 평가 전담 모듈입니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: 최적화 결과 패키지(`optimization_package`), OOF 예측 행렬(`oof_predictions`) 및 타깃(`y_oof`),
   선택적 Holdout Test 예측 행렬(`test_predictions`) 및 타깃(`y_test`), CV Fold 식별자(`oof_fold_ids`),
   5대 도메인 게이트 및 복합 점수 가중치 설정 DTO.
2. Input Validation & Prediction Synthesis (`_validate_evaluation_inputs` -> `_synthesize_candidate_predictions`):
   패키지 가중치 정규화·인덱스·시계열 순서 무결성 검증 후 앙상블 3종 및 단일 모델 예측 시계열을 합성하고
   OOF 기준 예측 표준편차(`pred_std`)와 타깃 표준편차(`cv_target_std`)를 동결.
3. OOF Partition Evaluation & Gate Audit (`_evaluate_partition_candidates` -> `get_score_report` -> `get_score`):
   동결 스케일과 예측 호라이즌을 반영하여 전 후보의 OOF 10대 지표·복합 점수·감사 리포트·리더보드 산출.
4. Holdout Test & Overfit Verification (`_evaluate_partition_candidates` -> `_build_overfit_cv_context`):
   Test 데이터 제공 시 OOF 동결 `pred_std`를 주입해 지표를 산출하고, Fold 편차(`cv_score_std`) 및
   다중검정 보정 DSR을 결합해 `OverfitGate` 포함 5대 전수 게이트 감사 및 적격 리더보드 도출.
5. Superiority, Ablation & Diversification Audit
   (`_evaluate_statistical_superiority` -> `_build_ablation_waterfall` -> `_compute_diversification_diagnostics`):
   단일 1위 및 균등 앙상블 대비 Diebold-Mariano·Newey-West 검정, 4단계 성능 워터폴, 생존 정예 모델 간
   잔차 상관행렬 및 오차·낙폭 절감률을 집계하여 정형 감사 패키지(`Dict[str, Any]`) 반환.

주요 기능:
- [Look-Ahead Bias Isolation] OOF 구간에서 산출·동결한 후보별 `pred_std`를 Holdout Test 금융·통계 지표에
  일관 주입하여 사후 변동성 참조 누수를 원천 차단.
- [Unified 5-Gate Governance] `criteria.get_score_report`와 `composite_score.get_score` 간 게이트 인스턴스 및
  `OverfitGate` 적격 필터를 일원화하여 감사표와 리더보드의 판정 정합성 보장.
- [Statistical & Structural Synergy Proof] HAC 보정 Diebold-Mariano 손실 차분 검정, 4단계 Ablation 워터폴,
  정예 모델 잔차 다각화 비율을 통해 최적 가중 앙상블의 실전 채택 근거를 정량 입증.

Usage:
    from src.model.evaluation.ensemble_evaluator import evaluate_ensemble

    evaluation_report = evaluate_ensemble(
        optimization_package=optimization_package,
        oof_predictions=oof_prediction_frame,
        y_oof=y_oof_series,
        test_predictions=test_prediction_frame,
        y_test=y_test_series,
    )
"""

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.model.core.ensemble.ensemble_builder import (
    MIN_ENSEMBLE_MODELS,
    SIMPLEX_SUM_TOLERANCE,
)
from src.model.evaluation import metrics
from src.model.evaluation.composite_score import (
    compute_layer_scores,
    get_score,
    get_trial_score,
)
from src.model.evaluation.criteria import (
    FactorQualityGate,
    FinanceGate,
    MLValidityGate,
    OverfitGate,
    StatisticalGate,
    Weights,
    check_overfit_gate,
    get_score_report,
)
from src.model.evaluation.model_evaluator import (
    DEFAULT_FALLBACK_STD,
    MIN_SAMPLES_FOR_STD,
    PREDICTION_SERIES_SUFFIX,
    SAMPLE_STD_DDOF,
)
from src.model.evaluation.schema import (
    EvaluationMetric,
    EvaluationResult,
)
from src.model.optimization.overfit import (
    ANNUAL_TRADING_DAYS,
    MIN_PHASE_OBSERVATIONS,
    evaluate_oof_dsr_overfit,
)

# ==============================================================================
# [Constants & Configuration]
# ==============================================================================
# Module Logger Configuration
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스

# Canonical Ensemble Candidate Identifiers
OPTIMIZED_ENSEMBLE_NAME: str = "WeightedEnsemble"  # 사후 가지치기가 완료된 최종 최적 가중 앙상블 식별자
UNIFORM_ENSEMBLE_NAME: str = "UniformEnsemble"  # 초기 1/M 균등 배분 기준선 앙상블 식별자
PRE_PRUNING_ENSEMBLE_NAME: str = "PrePruningEnsemble"  # 반복 탐색 직후 가지치기 진입 전 가중 앙상블 식별자

# Statistical Hypothesis Testing Configuration
DEFAULT_SIGNIFICANCE_LEVEL: float = 0.05  # 우월성 및 알파 유의성 가설검정 기본 유의수준(alpha)
SUPPORTED_DM_LOSS_METRICS: Tuple[str, ...] = (
    "squared",
    "absolute",
)  # Diebold-Mariano 검정 지원 손실 차분 함수 규격


# ==============================================================================
# [Public API Functions]
# ==============================================================================
def evaluate_ensemble(
    optimization_package: Mapping[str, Any],
    oof_predictions: pd.DataFrame,
    y_oof: pd.Series,
    test_predictions: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series] = None,
    oof_fold_ids: Optional[pd.Series] = None,
    forecast_horizon: Optional[int] = None,
    metric_weights: Optional[Weights] = None,
    ml_gate: Optional[MLValidityGate] = None,
    factor_gate: Optional[FactorQualityGate] = None,
    finance_gate: Optional[FinanceGate] = None,
    stat_gate: Optional[StatisticalGate] = None,
    overfit_gate: Optional[OverfitGate] = None,
    dsr_overrides: Optional[Mapping[str, float]] = None,
    significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> Dict[str, Any]:
    """확정된 앙상블 최적화 패키지와 OOF·Test 데이터를 받아 전수 지표 평가, 게이트 감사 및 우월성 진단을 총괄 수행합니다.

    OOF 구간에서 동결한 후보별 예측 표준편차(`pred_std`)와 타깃 표준편차(`cv_target_std`)를 Holdout Test 평가에
    일관 주입하여 사후 분산 참조(Look-ahead Bias)를 차단하며, 5대 도메인 게이트 적격 판정, Champion-Challenger
    쌍대 우월성 검정, 4단계 Ablation 워터폴, 생존 정예 모델 간 잔차 다각화 진단을 통합 리포트로 반환합니다.

    Args:
        optimization_package (Mapping[str, Any]): `optimize_ensemble`가 반환한 가중 앙상블 결과 패키지.
            `optimal_weights`, `initial_weights`, `pre_pruning_weights` 키를 필수로 포함해야 합니다.
        oof_predictions (pd.DataFrame): 단일 모델별 OOF 예측 행렬, shape `(N_oof, M)`.
        y_oof (pd.Series): 실현 OOF 타깃 수익률 시계열, shape `(N_oof,)`.
        test_predictions (Optional[pd.DataFrame]): 단일 모델별 Holdout Test 예측 행렬, shape `(N_test, M)`.
            제공 시 반드시 `y_test`와 쌍으로 입력해야 합니다. 기본값은 `None`.
        y_test (Optional[pd.Series]): 실현 Holdout Test 타깃 수익률 시계열, shape `(N_test,)`.
            제공 시 반드시 `test_predictions`와 쌍으로 입력해야 합니다. 기본값은 `None`.
        oof_fold_ids (Optional[pd.Series]): `y_oof` 인덱스와 정렬된 Walk-Forward CV Fold 식별자 시리즈.
            제공 시 Fold별 점수 표준편차(`cv_score_std`)를 산출하여 동적 신뢰 하한 검증에 반영합니다.
        forecast_horizon (Optional[int]): 타깃 예측 호라이즌 영업일 수. `None`일 경우 `optimization_package`
            메타데이터의 `forecast_horizon`을 계승하며, 부재 시 `DEFAULT_FORECAST_HORIZON`(20)을 적용합니다.
        metric_weights (Optional[Weights]): 복합 점수 산출용 2계층 가중치 설정 DTO. `None` 시 기본값 적용.
        ml_gate (Optional[MLValidityGate]): Tier 1 ML 기초 유효성 게이트 DTO. `None` 시 기본값 적용.
        factor_gate (Optional[FactorQualityGate]): Tier 2 팩터 신호 품질 게이트 DTO. `None` 시 기본값 적용.
        finance_gate (Optional[FinanceGate]): Tier 3 금융 리스크 성과 게이트 DTO. `None` 시 기본값 적용.
        stat_gate (Optional[StatisticalGate]): Tier 4 통계적 유의성 게이트 DTO. `None` 시 기본값 적용.
        overfit_gate (Optional[OverfitGate]): CV 대비 Test 일반화 열화 검증 게이트 DTO. `None` 시 기본값 적용.
        dsr_overrides (Optional[Mapping[str, float]]): 모델별 사전 산출된 DSR 신뢰확률 `[0.0, 1.0]` 주입 맵.
        significance_level (float): Diebold-Mariano 및 Newey-West 검정 유의수준 `(0.0, 1.0)`.
            기본값은 `DEFAULT_SIGNIFICANCE_LEVEL`(0.05).

    Returns:
        Dict[str, Any]: 사후 평가 및 거버넌스 전수 감사 패키지 딕셔너리.
            - "ensemble_verdict" (str): 최종 평가 파티션 기준 `WeightedEnsemble` 적격 판정("QUALIFIED"/"DISQUALIFIED").
            - "oof_results" (Dict[str, EvaluationResult]): 앙상블 3종 및 단일 모델 M종의 OOF 평가 결과 맵.
            - "test_results" (Optional[Dict[str, EvaluationResult]]): Test 제공 시 전체 후보의 평가 결과 맵.
            - "oof_audit_report" (pd.DataFrame): OOF 4대 절대 도메인 게이트 통과 현황 및 위반 사유 감사표.
            - "test_audit_report" (Optional[pd.DataFrame]): Test 제공 시 OverfitGate 포함 5대 게이트 감사표.
            - "oof_leaderboard" (pd.DataFrame): OOF 적격 후보들의 계층 점수, `composite_score` 및 `rank` 리더보드.
            - "test_leaderboard" (Optional[pd.DataFrame]): Test 5대 전수 게이트 통과 후보들의 최종 리더보드.
            - "full_comparison_table" (pd.DataFrame): 탈락 모델 포함 전체 후보의 OOF·Test 전수 지표 비교표.
            - "overfit_diagnostics_table" (Optional[pd.DataFrame]): Test 제공 시 GDR·RIR·DSR·PBO 일반화 열화 진단표.
            - "superiority_table" (pd.DataFrame): 단일 1위 및 균등 기준선 대비 DM·Newey-West 우월성 검정표.
            - "ablation_waterfall_table" (pd.DataFrame): 단일 1위 -> 균등 -> 가지치기 전 -> 최종 4단계 성능 추적표.
            - "diversification_summary" (Dict[str, Any]): 정예 모델 잔차 상관행렬 및 RMSE·MDD 절감률 요약.
            - "frozen_scales" (Dict[str, Any]): Look-ahead Bias 차단에 적용된 동결 `pred_std` 및 타깃 표준편차 맵.
            - "metadata" (Dict[str, Any]): 평가 파티션, 단일 1위 모델명, 활성/탈락 모델 목록 등 감사 메타데이터.

    Raises:
        TypeError: 패키지, 예측 데이터프레임, 타깃 시리즈, Fold 시리즈 또는 게이트 DTO 타입이 유효하지 않은 경우.
        ValueError: 필수 가중치 키 누락, 가중치 정규화 위반, 컬럼·인덱스 불일치, Test 쌍 부분 누락, 결측·무한대 포함,
            OOF-Test 시계열 역전/중첩, 최소 표본 수 미달 또는 제어 상수가 유효 범위를 벗어난 경우.
    """
    # [설계 의도] 1. 평가 파이프라인 진입 시점에 가중치 패키지·행렬·타깃 무결성과 시계열 누수 여부를 선제 검증함
    effective_forecast_horizon: int = _validate_evaluation_inputs(
        optimization_package=optimization_package,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        test_predictions=test_predictions,
        y_test=y_test,
        oof_fold_ids=oof_fold_ids,
        forecast_horizon=forecast_horizon,
        metric_weights=metric_weights,
        ml_gate=ml_gate,
        factor_gate=factor_gate,
        finance_gate=finance_gate,
        stat_gate=stat_gate,
        overfit_gate=overfit_gate,
        dsr_overrides=dsr_overrides,
        significance_level=significance_level,
    )

    # [설계 의도] 감사 리포트(get_score_report)와 리더보드(get_score) 간 판정 기준 불일치를 원천 차단하기 위해
    # 진입부에서 가중치 및 5대 게이트 불변 DTO 인스턴스를 단일 기준으로 확정함
    effective_weights: Weights = metric_weights or Weights()
    effective_ml_gate: MLValidityGate = ml_gate or MLValidityGate()
    effective_factor_gate: FactorQualityGate = factor_gate or FactorQualityGate()
    effective_finance_gate: FinanceGate = finance_gate or FinanceGate()
    effective_stat_gate: StatisticalGate = stat_gate or StatisticalGate()
    effective_overfit_gate: OverfitGate = overfit_gate or OverfitGate()

    # [설계 의도] 2. 앙상블 3종 및 단일 모델 예측 시계열을 합성하고 OOF 기준 예측·타깃 표준편차를 동결함
    synthesis_bundle: Dict[str, Any] = _synthesize_candidate_predictions(
        optimization_package=optimization_package,
        oof_predictions=oof_predictions,
        y_oof=y_oof,
        test_predictions=test_predictions,
        y_test=y_test,
    )
    model_names: Tuple[str, ...] = synthesis_bundle["model_names"]
    candidate_names: Tuple[str, ...] = synthesis_bundle["candidate_names"]
    oof_predictions_map: Dict[str, pd.Series] = synthesis_bundle[
        "oof_predictions_map"
    ]
    test_predictions_map: Optional[Dict[str, pd.Series]] = synthesis_bundle[
        "test_predictions_map"
    ]
    frozen_pred_stds: Dict[str, float] = synthesis_bundle["frozen_pred_stds"]
    cv_target_std: float = float(synthesis_bundle["cv_target_std"])
    test_target_std: Optional[float] = synthesis_bundle["test_target_std"]

    # [설계 의도] 3. OOF 파티션 내 모든 후보에 대해 동결 스케일과 호라이즌이 반영된 10대 지표 및 복합 점수를 산출함
    oof_results: Dict[str, EvaluationResult] = _evaluate_partition_candidates(
        candidate_predictions_map=oof_predictions_map,
        y_true=y_oof,
        frozen_pred_stds=frozen_pred_stds,
        partition_target_std=cv_target_std,
        forecast_horizon=effective_forecast_horizon,
        metric_weights=effective_weights,
    )

    # [설계 의도] Test 사후 선택 편향을 방지하기 위해 단일 1위 벤치마크 모델은 순수 OOF 성적만으로 확정함
    best_single_model_name: str = max(
        model_names,
        key=lambda name: (
            oof_results[name].composite_score,
            oof_results[name].metrics[EvaluationMetric.RANK_IC],
        ),
    )

    # [설계 의도] 4~5. OOF(전구간 양측 HAC 검정, is_holdout=False) 4대 절대 도메인 게이트 감사 리포트와
    # 적격 후보 리더보드를 일관된 게이트로 산출함
    oof_metrics_by_model: Dict[str, Dict[EvaluationMetric, float]] = {
        candidate_name: dict(result.metrics)
        for candidate_name, result in oof_results.items()
    }
    oof_audit_report: pd.DataFrame = get_score_report(
        candidates_metrics=oof_metrics_by_model,
        ml_gate=effective_ml_gate,
        factor_gate=effective_factor_gate,
        finance_gate=effective_finance_gate,
        stat_gate=effective_stat_gate,
        overfit_gate=effective_overfit_gate,
        cv_context=None,
        target_std=cv_target_std,
        is_holdout=False,
    )
    oof_leaderboard: pd.DataFrame = get_score(
        candidates_metrics=oof_metrics_by_model,
        ml_gate=effective_ml_gate,
        factor_gate=effective_factor_gate,
        finance_gate=effective_finance_gate,
        stat_gate=effective_stat_gate,
        weights=effective_weights,
        target_std=cv_target_std,
    )

    # [설계 의도] 6. Holdout Test 데이터가 제공된 경우 OOF 동결 pred_std를 주입해 사후 누수 없는 Test 평가를 수행하고
    # OverfitGate 통과 후보만을 적격 리더보드에 편입하여 감사 리포트와의 정합성을 100% 보장함
    test_results: Optional[Dict[str, EvaluationResult]] = None
    test_audit_report: Optional[pd.DataFrame] = None
    test_leaderboard: Optional[pd.DataFrame] = None
    overfit_diagnostics_table: Optional[pd.DataFrame] = None
    has_test_partition: bool = (
        test_predictions_map is not None
        and y_test is not None
        and test_target_std is not None
    )

    if (
        has_test_partition
        and test_predictions_map is not None
        and y_test is not None
        and test_target_std is not None
    ):
        test_results = _evaluate_partition_candidates(
            candidate_predictions_map=test_predictions_map,
            y_true=y_test,
            frozen_pred_stds=frozen_pred_stds,
            partition_target_std=test_target_std,
            forecast_horizon=effective_forecast_horizon,
            metric_weights=effective_weights,
        )
        overfit_context, overfit_diagnostics_table = _build_overfit_cv_context(
            optimization_package=optimization_package,
            oof_results=oof_results,
            test_results=test_results,
            y_oof=y_oof,
            cv_target_std=cv_target_std,
            test_target_std=test_target_std,
            overfit_gate=effective_overfit_gate,
            oof_fold_ids=oof_fold_ids,
            forecast_horizon=effective_forecast_horizon,
            metric_weights=effective_weights,
            dsr_overrides=dsr_overrides,
        )
        test_metrics_by_model: Dict[str, Dict[EvaluationMetric, float]] = {
            candidate_name: dict(result.metrics)
            for candidate_name, result in test_results.items()
        }
        test_audit_report = get_score_report(
            candidates_metrics=test_metrics_by_model,
            ml_gate=effective_ml_gate,
            factor_gate=effective_factor_gate,
            finance_gate=effective_finance_gate,
            stat_gate=effective_stat_gate,
            overfit_gate=effective_overfit_gate,
            cv_context=overfit_context,
            target_std=test_target_std,
            is_holdout=True,
        )
        holdout_stat_gate: StatisticalGate = StatisticalGate(
            min_factor_tstat=effective_stat_gate.min_holdout_factor_tstat,
            min_holdout_factor_tstat=effective_stat_gate.min_holdout_factor_tstat,
        )
        overfit_passed_test_metrics: Dict[str, Dict[EvaluationMetric, float]] = {
            candidate_name: metric_map
            for candidate_name, metric_map in test_metrics_by_model.items()
            if bool(test_audit_report.loc[candidate_name, "overfit_gate_pass"])
        }
        test_leaderboard = get_score(
            candidates_metrics=overfit_passed_test_metrics,
            ml_gate=effective_ml_gate,
            factor_gate=effective_factor_gate,
            finance_gate=effective_finance_gate,
            stat_gate=holdout_stat_gate,
            weights=effective_weights,
            target_std=test_target_std,
        )

    # [설계 의도] 7. 게이트 탈락 여부와 무관하게 전체 후보의 계층별 부분 점수 및 10대 원천 지표를 단일 표로 병합함
    comparison_records: List[Dict[str, Any]] = []
    for candidate_name in candidate_names:
        oof_candidate_result: EvaluationResult = oof_results[candidate_name]
        oof_layer_scores: Dict[str, float] = compute_layer_scores(
            metrics=oof_candidate_result.metrics,
            target_std=cv_target_std,
        )
        record: Dict[str, Any] = {
            "model_name": candidate_name,
            "oof_verdict": str(
                oof_audit_report.loc[candidate_name, "final_verdict"]
            ),
            "oof_composite_score": float(oof_candidate_result.composite_score),
            "oof_score_l1_ml": float(oof_layer_scores["score_l1_ml"]),
            "oof_score_l2_factor": float(oof_layer_scores["score_l2_factor"]),
        }
        for metric_enum, metric_value in oof_candidate_result.metrics.items():
            record[f"oof_{metric_enum.value}"] = float(metric_value)

        if (
            test_results is not None
            and test_audit_report is not None
            and test_target_std is not None
        ):
            test_candidate_result: EvaluationResult = test_results[
                candidate_name
            ]
            test_layer_scores: Dict[str, float] = compute_layer_scores(
                metrics=test_candidate_result.metrics,
                target_std=test_target_std,
            )
            record["test_verdict"] = str(
                test_audit_report.loc[candidate_name, "final_verdict"]
            )
            record["test_composite_score"] = float(
                test_candidate_result.composite_score
            )
            record["test_score_l1_ml"] = float(test_layer_scores["score_l1_ml"])
            record["test_score_l2_factor"] = float(
                test_layer_scores["score_l2_factor"]
            )
            for (
                metric_enum,
                metric_value,
            ) in test_candidate_result.metrics.items():
                record[f"test_{metric_enum.value}"] = float(metric_value)

        comparison_records.append(record)

    full_comparison_table: pd.DataFrame = pd.DataFrame(
        comparison_records
    ).set_index("model_name")

    # [설계 의도] 8~10. 최종 평가 기준 파티션(Test 우선, 미제공 시 OOF)을 대상으로 우월성 검정, 워터폴, 다각화 진단을 수행함
    evaluation_partition: str = "test" if has_test_partition else "oof"
    primary_results: Mapping[str, EvaluationResult] = (
        test_results
        if (has_test_partition and test_results is not None)
        else oof_results
    )
    primary_target: pd.Series = (
        y_test if (has_test_partition and y_test is not None) else y_oof
    )
    primary_audit_report: pd.DataFrame = (
        test_audit_report
        if (has_test_partition and test_audit_report is not None)
        else oof_audit_report
    )

    superiority_table: pd.DataFrame = _evaluate_statistical_superiority(
        partition_name=evaluation_partition,
        partition_results=primary_results,
        y_true=primary_target,
        best_single_model_name=best_single_model_name,
        frozen_pred_stds=frozen_pred_stds,
        forecast_horizon=effective_forecast_horizon,
        significance_level=significance_level,
    )
    ablation_waterfall_table: pd.DataFrame = _build_ablation_waterfall(
        optimization_package=optimization_package,
        oof_results=oof_results,
        best_single_model_name=best_single_model_name,
        test_results=test_results,
    )
    diversification_summary: Dict[str, Any] = (
        _compute_diversification_diagnostics(
            partition_name=evaluation_partition,
            optimization_package=optimization_package,
            partition_results=primary_results,
            y_true=primary_target,
        )
    )

    ensemble_verdict: str = str(
        primary_audit_report.loc[OPTIMIZED_ENSEMBLE_NAME, "final_verdict"]
    )
    optimal_weights_map: Mapping[str, float] = optimization_package[
        "optimal_weights"
    ]
    active_models: Tuple[str, ...] = tuple(
        model_name
        for model_name in model_names
        if float(optimal_weights_map[model_name]) > SIMPLEX_SUM_TOLERANCE
    )
    dropped_models: Tuple[str, ...] = tuple(
        model_name
        for model_name in model_names
        if float(optimal_weights_map[model_name]) <= SIMPLEX_SUM_TOLERANCE
    )

    frozen_scales: Dict[str, Any] = {
        "pred_stds": dict(frozen_pred_stds),
        "cv_target_std": cv_target_std,
        "test_target_std": test_target_std,
    }
    evaluation_metadata: Dict[str, Any] = {
        "evaluation_partition": evaluation_partition,
        "has_test_partition": has_test_partition,
        "best_single_model_name": best_single_model_name,
        "model_names": model_names,
        "active_models": active_models,
        "dropped_models": dropped_models,
        "forecast_horizon": effective_forecast_horizon,
        "significance_level": float(significance_level),
        "n_oof_observations": int(len(y_oof)),
        "n_test_observations": int(len(y_test)) if y_test is not None else 0,
    }

    logger.info(
        "Ensemble evaluation finished (partition=%s, verdict=%s): "
        "weighted_score=%.6f, uniform_score=%.6f, best_single(%s)=%.6f.",
        evaluation_partition,
        ensemble_verdict,
        primary_results[OPTIMIZED_ENSEMBLE_NAME].composite_score,
        primary_results[UNIFORM_ENSEMBLE_NAME].composite_score,
        best_single_model_name,
        primary_results[best_single_model_name].composite_score,
    )

    return {
        "ensemble_verdict": ensemble_verdict,
        "oof_results": oof_results,
        "test_results": test_results,
        "oof_audit_report": oof_audit_report,
        "test_audit_report": test_audit_report,
        "oof_leaderboard": oof_leaderboard,
        "test_leaderboard": test_leaderboard,
        "full_comparison_table": full_comparison_table,
        "overfit_diagnostics_table": overfit_diagnostics_table,
        "superiority_table": superiority_table,
        "ablation_waterfall_table": ablation_waterfall_table,
        "diversification_summary": diversification_summary,
        "frozen_scales": frozen_scales,
        "metadata": evaluation_metadata,
    }


# ==============================================================================
# [Internal Helper Functions]
# ==============================================================================
def _validate_evaluation_inputs(
    optimization_package: Mapping[str, Any],
    oof_predictions: pd.DataFrame,
    y_oof: pd.Series,
    test_predictions: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series] = None,
    oof_fold_ids: Optional[pd.Series] = None,
    forecast_horizon: Optional[int] = None,
    metric_weights: Optional[Weights] = None,
    ml_gate: Optional[MLValidityGate] = None,
    factor_gate: Optional[FactorQualityGate] = None,
    finance_gate: Optional[FinanceGate] = None,
    stat_gate: Optional[StatisticalGate] = None,
    overfit_gate: Optional[OverfitGate] = None,
    dsr_overrides: Optional[Mapping[str, float]] = None,
    significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL,
) -> int:
    """최적화 패키지 가중치 무결성, OOF·Test 행렬/타깃 인덱스 일치성, 시계열 순서 역전 여부 및 제어 파라미터를 검증합니다."""
    # [설계 의도] 1. 최적화 결과 패키지의 매핑 타입 및 3단계 필수 가중치 딕셔너리의 확률 단체(Simplex) 정규화 상태를 검증함
    if not isinstance(optimization_package, Mapping):
        error_message: str = (
            "optimization_package must be a Mapping, "
            f"got {type(optimization_package).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    required_weight_keys: Tuple[str, ...] = (
        "optimal_weights",
        "initial_weights",
        "pre_pruning_weights",
    )
    reserved_ensemble_names: Set[str] = {
        OPTIMIZED_ENSEMBLE_NAME,
        UNIFORM_ENSEMBLE_NAME,
        PRE_PRUNING_ENSEMBLE_NAME,
    }
    reference_model_keys: Optional[Set[str]] = None

    for weight_key in required_weight_keys:
        if weight_key not in optimization_package:
            error_message = (
                f"optimization_package is missing required key '{weight_key}'."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        weight_mapping: Any = optimization_package[weight_key]
        if not isinstance(weight_mapping, Mapping):
            error_message = (
                f"optimization_package['{weight_key}'] must be a Mapping, "
                f"got {type(weight_mapping).__name__}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        if len(weight_mapping) < MIN_ENSEMBLE_MODELS:
            error_message = (
                f"optimization_package['{weight_key}'] must contain at least "
                f"{MIN_ENSEMBLE_MODELS} models, got {len(weight_mapping)}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        weight_sum: float = 0.0
        for model_name, weight_value in weight_mapping.items():
            if not isinstance(model_name, str) or not model_name.strip():
                error_message = (
                    f"Model keys in '{weight_key}' must be non-empty strings, "
                    f"got {model_name!r}."
                )
                logger.error(error_message)
                raise ValueError(error_message)
            if model_name in reserved_ensemble_names:
                error_message = (
                    f"Model key '{model_name}' conflicts with reserved ensemble identifier."
                )
                logger.error(error_message)
                raise ValueError(error_message)
            if (
                isinstance(weight_value, bool)
                or not isinstance(weight_value, (int, float))
                or not np.isfinite(float(weight_value))
                or float(weight_value) < 0.0
            ):
                error_message = (
                    f"Weight for '{model_name}' in '{weight_key}' must be a non-negative "
                    f"finite float, got {weight_value!r}."
                )
                logger.error(error_message)
                raise ValueError(error_message)
            weight_sum += float(weight_value)

        if abs(weight_sum - 1.0) > SIMPLEX_SUM_TOLERANCE:
            error_message = (
                f"Weights in '{weight_key}' must sum to 1.0 within "
                f"{SIMPLEX_SUM_TOLERANCE}, got {weight_sum:.8f}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        current_keys: Set[str] = set(weight_mapping.keys())
        if reference_model_keys is None:
            reference_model_keys = current_keys
        elif current_keys != reference_model_keys:
            error_message = (
                f"Model keys in '{weight_key}' do not match 'optimal_weights': "
                f"missing={sorted(reference_model_keys - current_keys)}, "
                f"unexpected={sorted(current_keys - reference_model_keys)}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    # [설계 의도] 2. 예측 호라이즌 계승값, 유의수준, 선택적 게이트 DTO 및 DSR 오버라이드 맵의 유효성을 검증함
    resolved_horizon: Any = forecast_horizon
    if resolved_horizon is None:
        package_metadata: Any = optimization_package.get("metadata")
        if (
            isinstance(package_metadata, Mapping)
            and "forecast_horizon" in package_metadata
        ):
            resolved_horizon = package_metadata["forecast_horizon"]
        else:
            resolved_horizon = DEFAULT_FORECAST_HORIZON

    if (
        isinstance(resolved_horizon, bool)
        or not isinstance(resolved_horizon, int)
        or resolved_horizon < 1
    ):
        error_message = (
            f"forecast_horizon must be an integer >= 1, got {resolved_horizon!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if (
        isinstance(significance_level, bool)
        or not isinstance(significance_level, (int, float))
        or not np.isfinite(float(significance_level))
        or not (0.0 < float(significance_level) < 1.0)
    ):
        error_message = (
            "significance_level must be in (0.0, 1.0) "
            f"(default={DEFAULT_SIGNIFICANCE_LEVEL}), got {significance_level!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    dto_type_specifications: Tuple[Tuple[str, Any, Any], ...] = (
        ("metric_weights", metric_weights, Weights),
        ("ml_gate", ml_gate, MLValidityGate),
        ("factor_gate", factor_gate, FactorQualityGate),
        ("finance_gate", finance_gate, FinanceGate),
        ("stat_gate", stat_gate, StatisticalGate),
        ("overfit_gate", overfit_gate, OverfitGate),
    )
    for parameter_name, parameter_value, expected_type in dto_type_specifications:
        if parameter_value is not None and not isinstance(
            parameter_value, expected_type
        ):
            error_message = (
                f"{parameter_name} must be an instance of {expected_type.__name__}, "
                f"got {type(parameter_value).__name__}."
            )
            logger.error(error_message)
            raise TypeError(error_message)

    if dsr_overrides is not None:
        if not isinstance(dsr_overrides, Mapping):
            error_message = (
                f"dsr_overrides must be a Mapping, got {type(dsr_overrides).__name__}."
            )
            logger.error(error_message)
            raise TypeError(error_message)
        for override_name, override_value in dsr_overrides.items():
            if not isinstance(override_name, str) or not override_name.strip():
                error_message = (
                    "All keys in dsr_overrides must be non-empty strings, "
                    f"got {override_name!r}."
                )
                logger.error(error_message)
                raise ValueError(error_message)
            if (
                isinstance(override_value, bool)
                or not isinstance(override_value, (int, float))
                or not np.isfinite(float(override_value))
                or not (0.0 <= float(override_value) <= 1.0)
            ):
                error_message = (
                    f"DSR override for '{override_name}' must be in [0.0, 1.0], "
                    f"got {override_value!r}."
                )
                logger.error(error_message)
                raise ValueError(error_message)

    # [설계 의도] 3. OOF 예측 행렬·타깃 시계열·선택적 CV Fold 시리즈의 스키마 일치성 및 유한성을 검증함
    if not isinstance(oof_predictions, pd.DataFrame):
        error_message = (
            "oof_predictions must be a pandas DataFrame, "
            f"got {type(oof_predictions).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    if not isinstance(y_oof, pd.Series):
        error_message = (
            f"y_oof must be a pandas Series, got {type(y_oof).__name__}."
        )
        logger.error(error_message)
        raise TypeError(error_message)

    if oof_predictions.columns.duplicated().any():
        error_message = (
            "oof_predictions must not contain duplicate model columns."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    expected_model_keys: Set[str] = reference_model_keys or set()
    actual_oof_columns: Set[str] = set(oof_predictions.columns)
    if expected_model_keys != actual_oof_columns:
        error_message = (
            "optimal_weights keys and oof_predictions columns must match exactly: "
            f"missing={sorted(expected_model_keys - actual_oof_columns)}, "
            f"unexpected={sorted(actual_oof_columns - expected_model_keys)}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if not oof_predictions.index.equals(y_oof.index):
        error_message = "oof_predictions and y_oof indices must match exactly."
        logger.error(error_message)
        raise ValueError(error_message)

    required_min_oof_samples: int = max(
        resolved_horizon * MIN_PHASE_OBSERVATIONS,
        resolved_horizon * 2,
    )
    if len(y_oof) < required_min_oof_samples:
        error_message = (
            f"OOF sample size ({len(y_oof)}) must be at least "
            f"{required_min_oof_samples} for horizon={resolved_horizon}."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    try:
        oof_prediction_values: np.ndarray = oof_predictions.to_numpy(
            dtype=np.float64
        )
        oof_target_values: np.ndarray = y_oof.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as conversion_error:
        error_message = (
            "oof_predictions and y_oof must contain numeric values: "
            f"{conversion_error}"
        )
        logger.error(error_message)
        raise ValueError(error_message) from conversion_error

    if not np.all(np.isfinite(oof_prediction_values)) or not np.all(
        np.isfinite(oof_target_values)
    ):
        error_message = (
            "oof_predictions and y_oof must contain only finite values without NaN or Inf."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if oof_fold_ids is not None:
        if not isinstance(oof_fold_ids, pd.Series):
            error_message = (
                "oof_fold_ids must be a pandas Series, "
                f"got {type(oof_fold_ids).__name__}."
            )
            logger.error(error_message)
            raise TypeError(error_message)
        if not oof_fold_ids.index.equals(y_oof.index):
            error_message = (
                "oof_fold_ids and y_oof indices must match exactly."
            )
            logger.error(error_message)
            raise ValueError(error_message)
        if oof_fold_ids.isna().any():
            error_message = "oof_fold_ids must not contain missing values."
            logger.error(error_message)
            raise ValueError(error_message)

    # [설계 의도] 4. Holdout Test 데이터 쌍의 부분 누락, 스키마 불일치 및 OOF와의 시간 순서 역전(Data Leakage)을 검증함
    if (test_predictions is None) != (y_test is None):
        error_message = (
            "test_predictions and y_test must be provided together as a pair "
            "or both omitted."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    if test_predictions is not None and y_test is not None:
        if not isinstance(test_predictions, pd.DataFrame):
            error_message = (
                "test_predictions must be a pandas DataFrame, "
                f"got {type(test_predictions).__name__}."
            )
            logger.error(error_message)
            raise TypeError(error_message)

        if not isinstance(y_test, pd.Series):
            error_message = (
                f"y_test must be a pandas Series, got {type(y_test).__name__}."
            )
            logger.error(error_message)
            raise TypeError(error_message)

        if test_predictions.columns.duplicated().any():
            error_message = (
                "test_predictions must not contain duplicate model columns."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        actual_test_columns: Set[str] = set(test_predictions.columns)
        if expected_model_keys != actual_test_columns:
            error_message = (
                "optimal_weights keys and test_predictions columns must match exactly: "
                f"missing={sorted(expected_model_keys - actual_test_columns)}, "
                f"unexpected={sorted(actual_test_columns - expected_model_keys)}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        if not test_predictions.index.equals(y_test.index):
            error_message = (
                "test_predictions and y_test indices must match exactly."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        required_min_test_samples: int = max(resolved_horizon * 2, 5)
        if len(y_test) < required_min_test_samples:
            error_message = (
                f"Test sample size ({len(y_test)}) must be at least "
                f"{required_min_test_samples} for horizon={resolved_horizon}."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        try:
            test_prediction_values: np.ndarray = test_predictions.to_numpy(
                dtype=np.float64
            )
            test_target_values: np.ndarray = y_test.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as conversion_error:
            error_message = (
                "test_predictions and y_test must contain numeric values: "
                f"{conversion_error}"
            )
            logger.error(error_message)
            raise ValueError(error_message) from conversion_error

        if not np.all(np.isfinite(test_prediction_values)) or not np.all(
            np.isfinite(test_target_values)
        ):
            error_message = (
                "test_predictions and y_test must contain only finite values without NaN or Inf."
            )
            logger.error(error_message)
            raise ValueError(error_message)

        try:
            has_temporal_overlap: bool = bool(
                oof_predictions.index.max() >= test_predictions.index.min()
            )
        except TypeError as comparison_error:
            error_message = (
                "oof_predictions and test_predictions indices must be mutually comparable "
                f"to verify chronological ordering: {comparison_error}"
            )
            logger.error(error_message)
            raise ValueError(error_message) from comparison_error

        if has_temporal_overlap:
            error_message = (
                "Temporal leakage detected: oof_predictions max index "
                f"({oof_predictions.index.max()!r}) must strictly precede "
                f"test_predictions min index ({test_predictions.index.min()!r})."
            )
            logger.error(error_message)
            raise ValueError(error_message)

    return int(resolved_horizon)


def _synthesize_candidate_predictions(
    optimization_package: Mapping[str, Any],
    oof_predictions: pd.DataFrame,
    y_oof: pd.Series,
    test_predictions: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """최적·균등·가지치기 전 앙상블 및 개별 단일 모델의 예측 시계열을 생성하고 OOF 기준 표준편차를 동결합니다."""
    # [설계 의도] 1. 단일 모델 열 순서를 고정하고 확률 단체 가중치 벡터 3종을 재정규화하여 행렬 내적 오차를 방지함
    optimal_weights_map: Mapping[str, float] = optimization_package[
        "optimal_weights"
    ]
    initial_weights_map: Mapping[str, float] = optimization_package[
        "initial_weights"
    ]
    pre_pruning_weights_map: Mapping[str, float] = optimization_package[
        "pre_pruning_weights"
    ]
    model_names: Tuple[str, ...] = tuple(optimal_weights_map.keys())

    ensemble_weight_vectors: Tuple[Tuple[str, np.ndarray], ...] = (
        (
            OPTIMIZED_ENSEMBLE_NAME,
            np.asarray(
                [float(optimal_weights_map[name]) for name in model_names],
                dtype=np.float64,
            ),
        ),
        (
            UNIFORM_ENSEMBLE_NAME,
            np.asarray(
                [float(initial_weights_map[name]) for name in model_names],
                dtype=np.float64,
            ),
        ),
        (
            PRE_PRUNING_ENSEMBLE_NAME,
            np.asarray(
                [float(pre_pruning_weights_map[name]) for name in model_names],
                dtype=np.float64,
            ),
        ),
    )

    # [설계 의도] 2. 원본 데이터프레임을 변조하지 않고 벡터 내적(@)으로 OOF 앙상블 3종 및 단일 모델 시계열을 생성함
    aligned_oof_matrix: np.ndarray = oof_predictions.loc[
        :, list(model_names)
    ].to_numpy(dtype=np.float64, copy=True)
    oof_index: pd.Index = oof_predictions.index.copy()
    oof_predictions_map: Dict[str, pd.Series] = {}

    for ensemble_name, raw_weight_vector in ensemble_weight_vectors:
        normalized_weights: np.ndarray = raw_weight_vector / float(
            np.sum(raw_weight_vector)
        )
        oof_predictions_map[ensemble_name] = pd.Series(
            data=aligned_oof_matrix @ normalized_weights,
            index=oof_index,
            dtype=np.float64,
            name=f"{ensemble_name}{PREDICTION_SERIES_SUFFIX}",
        )

    for column_position, model_name in enumerate(model_names):
        oof_predictions_map[model_name] = pd.Series(
            data=aligned_oof_matrix[:, column_position].copy(),
            index=oof_index,
            dtype=np.float64,
            name=f"{model_name}{PREDICTION_SERIES_SUFFIX}",
        )

    # [설계 의도] 3. Holdout Test 제공 시 동일한 정규화 가중치 벡터로 Test 예측 시계열을 합성함
    test_predictions_map: Optional[Dict[str, pd.Series]] = None
    if test_predictions is not None:
        aligned_test_matrix: np.ndarray = test_predictions.loc[
            :, list(model_names)
        ].to_numpy(dtype=np.float64, copy=True)
        test_index: pd.Index = test_predictions.index.copy()
        test_predictions_map = {}

        for ensemble_name, raw_weight_vector in ensemble_weight_vectors:
            normalized_weights = raw_weight_vector / float(
                np.sum(raw_weight_vector)
            )
            test_predictions_map[ensemble_name] = pd.Series(
                data=aligned_test_matrix @ normalized_weights,
                index=test_index,
                dtype=np.float64,
                name=f"{ensemble_name}{PREDICTION_SERIES_SUFFIX}",
            )

        for column_position, model_name in enumerate(model_names):
            test_predictions_map[model_name] = pd.Series(
                data=aligned_test_matrix[:, column_position].copy(),
                index=test_index,
                dtype=np.float64,
                name=f"{model_name}{PREDICTION_SERIES_SUFFIX}",
            )

    # [설계 의도] 4. Test 평가 시 사후 분산 참조(Look-ahead Bias)를 차단하기 위해 OOF 예측 표준편차를 동결함
    frozen_pred_stds: Dict[str, float] = {}
    for candidate_name, oof_series in oof_predictions_map.items():
        oof_values: np.ndarray = oof_series.to_numpy(dtype=np.float64)
        if len(oof_values) >= MIN_SAMPLES_FOR_STD:
            calculated_pred_std: float = float(
                np.std(oof_values, ddof=SAMPLE_STD_DDOF)
            )
            frozen_pred_stds[candidate_name] = (
                calculated_pred_std
                if (
                    calculated_pred_std > 0.0
                    and np.isfinite(calculated_pred_std)
                )
                else DEFAULT_FALLBACK_STD
            )
        else:
            frozen_pred_stds[candidate_name] = DEFAULT_FALLBACK_STD

    y_oof_values: np.ndarray = y_oof.to_numpy(dtype=np.float64)
    raw_cv_target_std: float = (
        float(np.std(y_oof_values, ddof=SAMPLE_STD_DDOF))
        if len(y_oof_values) >= MIN_SAMPLES_FOR_STD
        else DEFAULT_FALLBACK_STD
    )
    cv_target_std: float = (
        raw_cv_target_std
        if (raw_cv_target_std > 0.0 and np.isfinite(raw_cv_target_std))
        else DEFAULT_FALLBACK_STD
    )

    test_target_std: Optional[float] = None
    if y_test is not None:
        y_test_values: np.ndarray = y_test.to_numpy(dtype=np.float64)
        raw_test_target_std: float = (
            float(np.std(y_test_values, ddof=SAMPLE_STD_DDOF))
            if len(y_test_values) >= MIN_SAMPLES_FOR_STD
            else DEFAULT_FALLBACK_STD
        )
        test_target_std = (
            raw_test_target_std
            if (raw_test_target_std > 0.0 and np.isfinite(raw_test_target_std))
            else DEFAULT_FALLBACK_STD
        )

    return {
        "model_names": model_names,
        "candidate_names": tuple(oof_predictions_map.keys()),
        "oof_predictions_map": oof_predictions_map,
        "test_predictions_map": test_predictions_map,
        "frozen_pred_stds": frozen_pred_stds,
        "cv_target_std": cv_target_std,
        "test_target_std": test_target_std,
    }


def _evaluate_partition_candidates(
    candidate_predictions_map: Mapping[str, pd.Series],
    y_true: pd.Series,
    frozen_pred_stds: Mapping[str, float],
    partition_target_std: float,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
) -> Dict[str, EvaluationResult]:
    """단일 파티션 내 모든 후보 시계열에 대해 동결 스케일이 반영된 10대 평가지표와 복합 점수를 산출합니다."""
    y_true_values: np.ndarray = y_true.to_numpy(dtype=np.float64, copy=True)
    partition_results: Dict[str, EvaluationResult] = {}

    # [설계 의도] OOF에서 동결된 pred_std와 예측 호라이즌을 원자 지표 함수에 일괄 바인딩하여
    # ensemble_optimizer 목적함수 점수와의 완벽한 수치 일치성 및 누수 차단 평가를 달성함
    for candidate_name, prediction_series in candidate_predictions_map.items():
        y_pred_values: np.ndarray = prediction_series.to_numpy(
            dtype=np.float64, copy=True
        )
        candidate_pred_std: Optional[float] = frozen_pred_stds.get(
            candidate_name
        )

        factor_t_statistic, factor_p_value = metrics.newey_west_tstat(
            y_true=y_true_values,
            y_pred=y_pred_values,
            holding_period=forecast_horizon,
            pred_std=candidate_pred_std,
        )
        candidate_metrics: Dict[EvaluationMetric, float] = {
            EvaluationMetric.MDA: float(
                metrics.mda(y_true=y_true_values, y_pred=y_pred_values)
            ),
            EvaluationMetric.RMSE: float(
                metrics.rmse(y_true=y_true_values, y_pred=y_pred_values)
            ),
            EvaluationMetric.MAE: float(
                metrics.mae(y_true=y_true_values, y_pred=y_pred_values)
            ),
            EvaluationMetric.RANK_IC: float(
                metrics.rank_ic(
                    y_true=y_true_values,
                    y_pred=y_pred_values,
                    holding_period=forecast_horizon,
                )
            ),
            EvaluationMetric.ICIR: float(
                metrics.icir(
                    y_true=y_true_values,
                    y_pred=y_pred_values,
                    holding_period=forecast_horizon,
                )
            ),
            EvaluationMetric.SIGNAL_SHARPE: float(
                metrics.signal_sharpe(
                    y_true=y_true_values,
                    y_pred=y_pred_values,
                    holding_period=forecast_horizon,
                    annual_days=ANNUAL_TRADING_DAYS,
                    pred_std=candidate_pred_std,
                )
            ),
            EvaluationMetric.SORTINO_RATIO: float(
                metrics.sortino_ratio(
                    y_true=y_true_values,
                    y_pred=y_pred_values,
                    holding_period=forecast_horizon,
                    annual_days=ANNUAL_TRADING_DAYS,
                    pred_std=candidate_pred_std,
                )
            ),
            EvaluationMetric.MDD: float(
                metrics.mdd(
                    y_true=y_true_values,
                    y_pred=y_pred_values,
                    holding_period=forecast_horizon,
                    pred_std=candidate_pred_std,
                )
            ),
            EvaluationMetric.FACTOR_T_STAT: float(factor_t_statistic),
            EvaluationMetric.FACTOR_P_VAL: float(factor_p_value),
        }
        candidate_composite_score: float = float(
            get_trial_score(
                metrics=candidate_metrics,
                weights=metric_weights,
                target_std=partition_target_std,
            )
        )

        partition_results[candidate_name] = EvaluationResult(
            model_name=candidate_name,
            predictions=prediction_series.copy(),
            metrics=candidate_metrics,
            composite_score=candidate_composite_score,
        )

    return partition_results


def _build_overfit_cv_context(
    optimization_package: Mapping[str, Any],
    oof_results: Mapping[str, EvaluationResult],
    test_results: Mapping[str, EvaluationResult],
    y_oof: pd.Series,
    cv_target_std: float,
    test_target_std: float,
    overfit_gate: OverfitGate,
    oof_fold_ids: Optional[pd.Series] = None,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    metric_weights: Optional[Weights] = None,
    dsr_overrides: Optional[Mapping[str, float]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """CV Fold별 점수 편차, 다중검정 보정 DSR 및 선택적 PBO를 집계하여 OverfitGate 컨텍스트와 일반화 열화 진단표를 조립합니다."""
    y_oof_values: np.ndarray = y_oof.to_numpy(dtype=np.float64, copy=True)

    # [설계 의도] 1. oof_fold_ids가 제공된 경우 Student-t 동적 신뢰 하한 검증을 위해 Fold별 복합 점수 표준편차를 산출함
    fold_score_stds: Dict[str, Optional[float]] = {
        candidate_name: None for candidate_name in oof_results
    }
    if oof_fold_ids is not None:
        unique_fold_identifiers: np.ndarray = pd.unique(oof_fold_ids)
        if len(unique_fold_identifiers) >= MIN_SAMPLES_FOR_STD:
            fold_masks: List[np.ndarray] = [
                (oof_fold_ids == fold_identifier).to_numpy(dtype=bool)
                for fold_identifier in unique_fold_identifiers
            ]
            for candidate_name, oof_result in oof_results.items():
                candidate_oof_values: np.ndarray = (
                    oof_result.predictions.to_numpy(dtype=np.float64)
                )
                fold_scores: List[float] = []
                for fold_mask in fold_masks:
                    if int(np.sum(fold_mask)) < MIN_SAMPLES_FOR_STD:
                        continue
                    fold_y_true: np.ndarray = y_oof_values[fold_mask]
                    fold_y_pred: np.ndarray = candidate_oof_values[fold_mask]
                    fold_trial_metrics: Dict[EvaluationMetric, float] = {
                        EvaluationMetric.MDA: float(
                            metrics.mda(fold_y_true, fold_y_pred)
                        ),
                        EvaluationMetric.RANK_IC: float(
                            metrics.rank_ic(
                                fold_y_true,
                                fold_y_pred,
                                holding_period=forecast_horizon,
                            )
                        ),
                        EvaluationMetric.ICIR: float(
                            metrics.icir(
                                fold_y_true,
                                fold_y_pred,
                                holding_period=forecast_horizon,
                            )
                        ),
                    }
                    fold_score: float = float(
                        get_trial_score(
                            metrics=fold_trial_metrics,
                            weights=metric_weights,
                            target_std=cv_target_std,
                        )
                    )
                    if np.isfinite(fold_score):
                        fold_scores.append(fold_score)

                if len(fold_scores) >= MIN_SAMPLES_FOR_STD:
                    computed_fold_std: float = float(
                        np.std(
                            np.asarray(fold_scores, dtype=np.float64),
                            ddof=SAMPLE_STD_DDOF,
                        )
                    )
                    if computed_fold_std > 0.0 and np.isfinite(
                        computed_fold_std
                    ):
                        fold_score_stds[candidate_name] = computed_fold_std

    # [설계 의도] 2. 최적화 전 과정(반복 탐색 + 사후 가지치기)의 누적 샤프 이력으로부터 다중검정 편향 보정 DSR을 산출함
    baseline_sharpe: float = float(
        oof_results[UNIFORM_ENSEMBLE_NAME].metrics[
            EvaluationMetric.SIGNAL_SHARPE
        ]
    )
    raw_trial_history: Any = optimization_package.get("trial_history", ())
    search_trial_sharpes: List[float] = [baseline_sharpe]
    if isinstance(raw_trial_history, Sequence):
        for history_entry in raw_trial_history:
            if (
                isinstance(history_entry, Mapping)
                and "signal_sharpe" in history_entry
            ):
                sharpe_entry: float = float(history_entry["signal_sharpe"])
                if np.isfinite(sharpe_entry):
                    search_trial_sharpes.append(sharpe_entry)

    pruning_summary: Any = optimization_package.get("pruning_summary")
    full_trial_sharpes: List[float] = list(search_trial_sharpes)
    if (
        isinstance(pruning_summary, Mapping)
        and "updated_trial_sharpes" in pruning_summary
        and isinstance(pruning_summary["updated_trial_sharpes"], Sequence)
    ):
        extracted_sharpes: List[float] = [
            float(value)
            for value in pruning_summary["updated_trial_sharpes"]
            if isinstance(value, (int, float)) and np.isfinite(float(value))
        ]
        if extracted_sharpes:
            full_trial_sharpes = extracted_sharpes

    ensemble_sharpe_histories: Dict[str, Sequence[float]] = {
        PRE_PRUNING_ENSEMBLE_NAME: (
            search_trial_sharpes
            if len(search_trial_sharpes) >= 2
            else full_trial_sharpes
        ),
        OPTIMIZED_ENSEMBLE_NAME: full_trial_sharpes,
    }

    # [설계 의도] 3. 최적화 패키지의 PBO 진단값(pbo_report 또는 metadata["pbo"])을 추출하고
    # 후보별 DSR·PBO·Fold 표준편차·레짐 타깃 표준편차를 결합하여 check_overfit_gate 정량 진단을 수행함
    ensemble_pbo: Optional[float] = _extract_ensemble_pbo(optimization_package)
    overfit_context: Dict[str, Dict[str, Any]] = {}
    diagnostics_records: List[Dict[str, Any]] = []

    for candidate_name, oof_result in oof_results.items():
        test_result: EvaluationResult = test_results[candidate_name]

        if dsr_overrides is not None and candidate_name in dsr_overrides:
            candidate_dsr: float = float(dsr_overrides[candidate_name])
        elif candidate_name in ensemble_sharpe_histories:
            sharpe_history: Sequence[float] = ensemble_sharpe_histories[
                candidate_name
            ]
            if len(sharpe_history) >= 2:
                dsr_report: Dict[str, Any] = evaluate_oof_dsr_overfit(
                    y_true=y_oof_values,
                    y_pred=oof_result.predictions.to_numpy(
                        dtype=np.float64, copy=True
                    ),
                    trial_sharpes=sharpe_history,
                    forecast_horizon=forecast_horizon,
                )
                candidate_dsr = float(dsr_report["dsr_probability"])
            else:
                candidate_dsr = 1.0
        else:
            candidate_dsr = 1.0

        candidate_pbo: Optional[float] = (
            ensemble_pbo
            if candidate_name
            in (OPTIMIZED_ENSEMBLE_NAME, PRE_PRUNING_ENSEMBLE_NAME)
            else None
        )
        candidate_cv_score_std: Optional[float] = fold_score_stds[
            candidate_name
        ]
        is_passed, gdr_score, gdr_mdd, rir, violations = check_overfit_gate(
            cv_metrics=oof_result.metrics,
            test_metrics=test_result.metrics,
            cv_score=oof_result.composite_score,
            test_score=test_result.composite_score,
            gate=overfit_gate,
            dsr=candidate_dsr,
            cv_target_std=cv_target_std,
            test_target_std=test_target_std,
            cv_score_std=candidate_cv_score_std,
            pbo=candidate_pbo,
        )

        overfit_context[candidate_name] = {
            "cv_metrics": dict(oof_result.metrics),
            "cv_score": float(oof_result.composite_score),
            "test_score": float(test_result.composite_score),
            "dsr": candidate_dsr,
            "pbo": candidate_pbo,
            "cv_target_std": float(cv_target_std),
            "cv_score_std": candidate_cv_score_std,
        }
        diagnostics_records.append(
            {
                "model_name": candidate_name,
                "cv_score": float(oof_result.composite_score),
                "test_score": float(test_result.composite_score),
                "cv_score_std": (
                    float(candidate_cv_score_std)
                    if candidate_cv_score_std is not None
                    else float("nan")
                ),
                "gdr_score": float(gdr_score),
                "gdr_mdd": float(gdr_mdd),
                "rir": float(rir),
                "dsr": candidate_dsr,
                "pbo": (
                    float(candidate_pbo)
                    if candidate_pbo is not None
                    else float("nan")
                ),
                "overfit_gate_pass": bool(is_passed),
                "key_violations": (
                    " | ".join(violations) if violations else "None"
                ),
            }
        )

    overfit_diagnostics_table: pd.DataFrame = pd.DataFrame(
        diagnostics_records
    ).set_index("model_name")
    return overfit_context, overfit_diagnostics_table


def _extract_ensemble_pbo(
    optimization_package: Mapping[str, Any],
) -> Optional[float]:
    """최적화 패키지의 pbo_report 또는 metadata에서 앙상블 PBO 확률을 안전하게 추출합니다."""
    # 1. 최상위 pbo_report 존재 시 컨테이너 구조 무결성을 선제 검증하고 비정상 구조는 Fail-Closed(NaN) 차단
    source_name: Optional[str] = None
    raw_pbo: Any = None

    pbo_report: Any = optimization_package.get("pbo_report")
    if pbo_report is not None:
        if not isinstance(pbo_report, Mapping):
            logger.warning(
                "Invalid non-mapping pbo_report in optimization_package (%r); "
                "converting to NaN to fail OverfitGate safely.",
                pbo_report,
            )
            return float("nan")
        if len(pbo_report) > 0 and "pbo" not in pbo_report:
            logger.warning(
                "Malformed pbo_report missing 'pbo' key in optimization_package (keys=%s); "
                "converting to NaN to fail OverfitGate safely.",
                sorted(str(k) for k in pbo_report.keys()),
            )
            return float("nan")
        if pbo_report.get("pbo") is not None:
            source_name = "pbo_report['pbo']"
            raw_pbo = pbo_report["pbo"]

    # 2. pbo_report가 미제공·None·빈 매핑 또는 {"pbo": None}인 경우에만 metadata["pbo"] 보조 조회
    if source_name is None:
        package_metadata: Any = optimization_package.get("metadata")
        if (
            isinstance(package_metadata, Mapping)
            and package_metadata.get("pbo") is not None
        ):
            source_name = "metadata['pbo']"
            raw_pbo = package_metadata["pbo"]

    # 3. PBO가 미제공 또는 명시적 None이면 기존 호환성 유지를 위해 None 반환
    if source_name is None:
        return None

    # 4. bool·np.bool_ 제외 파이썬·NumPy 수치 스칼라는 float 변환, 비수치 오염 값은 경고 후 NaN 반환
    if not isinstance(raw_pbo, (bool, np.bool_)) and isinstance(
        raw_pbo, (int, float, np.integer, np.floating)
    ):
        return float(raw_pbo)

    logger.warning(
        "Invalid non-numeric PBO value in optimization_package.%s (%r); "
        "converting to NaN to fail OverfitGate safely.",
        source_name,
        raw_pbo,
    )
    return float("nan")


def _evaluate_statistical_superiority(
    partition_name: str,
    partition_results: Mapping[str, EvaluationResult],
    y_true: pd.Series,
    best_single_model_name: str,
    frozen_pred_stds: Mapping[str, float],
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL,
    loss_metrics: Sequence[str] = SUPPORTED_DM_LOSS_METRICS,
) -> pd.DataFrame:
    """단일 1위 모델 및 균등 앙상블 대비 최적 가중 앙상블의 Diebold-Mariano 및 Newey-West 검정표를 산출합니다."""
    y_true_values: np.ndarray = y_true.to_numpy(dtype=np.float64, copy=True)
    challenger_predictions: np.ndarray = partition_results[
        OPTIMIZED_ENSEMBLE_NAME
    ].predictions.to_numpy(dtype=np.float64, copy=True)

    # [설계 의도] 1. 중첩 호라이즌의 MA(h-1) 자기상관을 보정한 Newey-West HAC 검정으로 전략 수익 알파 유의성을 산출함
    challenger_nw_tstat, challenger_nw_pvalue = metrics.newey_west_tstat(
        y_true=y_true_values,
        y_pred=challenger_predictions,
        holding_period=forecast_horizon,
        pred_std=frozen_pred_stds.get(OPTIMIZED_ENSEMBLE_NAME),
    )
    challenger_alpha_significant: bool = bool(
        (challenger_nw_tstat > 0.0)
        and (challenger_nw_pvalue <= significance_level)
    )

    benchmark_names: Tuple[str, ...] = (
        best_single_model_name,
        UNIFORM_ENSEMBLE_NAME,
    )
    superiority_records: List[Dict[str, Any]] = []

    # [설계 의도] 2. 제곱(MSE) 및 절대(MAE) 손실 차분에 대해 단측 Diebold-Mariano 검정을 수행하여 예측 우월성을 판정함
    for champion_name in benchmark_names:
        champion_predictions: np.ndarray = partition_results[
            champion_name
        ].predictions.to_numpy(dtype=np.float64, copy=True)
        champion_nw_tstat, champion_nw_pvalue = metrics.newey_west_tstat(
            y_true=y_true_values,
            y_pred=champion_predictions,
            holding_period=forecast_horizon,
            pred_std=frozen_pred_stds.get(champion_name),
        )

        for loss_metric in loss_metrics:
            if loss_metric not in SUPPORTED_DM_LOSS_METRICS:
                error_message: str = (
                    f"Unsupported DM loss_metric '{loss_metric}'. "
                    f"Supported: {SUPPORTED_DM_LOSS_METRICS}."
                )
                logger.error(error_message)
                raise ValueError(error_message)

            dm_statistic, dm_pvalue = metrics.diebold_mariano_test(
                y_true=y_true_values,
                y_pred_champion=champion_predictions,
                y_pred_challenger=challenger_predictions,
                loss_metric=loss_metric,
            )
            is_statistically_superior: bool = bool(
                (dm_statistic > 0.0) and (dm_pvalue <= significance_level)
            )
            superiority_records.append(
                {
                    "partition": partition_name,
                    "challenger_model": OPTIMIZED_ENSEMBLE_NAME,
                    "champion_benchmark": champion_name,
                    "loss_metric": loss_metric,
                    "dm_statistic": float(dm_statistic),
                    "dm_p_value": float(dm_pvalue),
                    "is_statistically_superior": is_statistically_superior,
                    "challenger_nw_tstat": float(challenger_nw_tstat),
                    "challenger_nw_p_value": float(challenger_nw_pvalue),
                    "champion_nw_tstat": float(champion_nw_tstat),
                    "champion_nw_p_value": float(champion_nw_pvalue),
                    "challenger_alpha_significant": challenger_alpha_significant,
                    "significance_level": float(significance_level),
                }
            )

    return pd.DataFrame(superiority_records)


def _build_ablation_waterfall(
    optimization_package: Mapping[str, Any],
    oof_results: Mapping[str, EvaluationResult],
    best_single_model_name: str,
    test_results: Optional[Mapping[str, EvaluationResult]] = None,
) -> pd.DataFrame:
    """단일 1위부터 균등 배분, 가지치기 전, 최종 가중 앙상블에 이르는 4단계 성능 변화 워터폴 테이블을 구성합니다."""
    optimal_weights_map: Mapping[str, float] = optimization_package[
        "optimal_weights"
    ]
    pre_pruning_weights_map: Mapping[str, float] = optimization_package[
        "pre_pruning_weights"
    ]

    total_model_count: int = len(optimal_weights_map)
    pre_pruning_active_count: int = sum(
        1
        for weight_value in pre_pruning_weights_map.values()
        if float(weight_value) > SIMPLEX_SUM_TOLERANCE
    )
    final_active_count: int = sum(
        1
        for weight_value in optimal_weights_map.values()
        if float(weight_value) > SIMPLEX_SUM_TOLERANCE
    )

    waterfall_stages: Tuple[Tuple[str, str, int], ...] = (
        ("1_best_single_model", best_single_model_name, 1),
        ("2_uniform_baseline", UNIFORM_ENSEMBLE_NAME, total_model_count),
        (
            "3_pre_pruning_ensemble",
            PRE_PRUNING_ENSEMBLE_NAME,
            pre_pruning_active_count,
        ),
        (
            "4_post_pruning_ensemble",
            OPTIMIZED_ENSEMBLE_NAME,
            final_active_count,
        ),
    )

    # [설계 의도] 균등 결합 이득, 반복 가중치 탐색 이득, 사후 가지치기 정예화 효과를 단계별 증감(Delta)으로 분해함
    waterfall_records: List[Dict[str, Any]] = []
    previous_oof_score: Optional[float] = None
    previous_test_score: Optional[float] = None

    for stage_name, candidate_name, active_count in waterfall_stages:
        oof_stage_result: EvaluationResult = oof_results[candidate_name]
        oof_score: float = float(oof_stage_result.composite_score)
        oof_delta: float = (
            0.0
            if previous_oof_score is None
            else float(oof_score - previous_oof_score)
        )
        previous_oof_score = oof_score

        stage_record: Dict[str, Any] = {
            "stage": stage_name,
            "model_name": candidate_name,
            "active_model_count": int(active_count),
            "oof_composite_score": oof_score,
            "oof_score_delta": oof_delta,
            "oof_mda": float(oof_stage_result.metrics[EvaluationMetric.MDA]),
            "oof_rank_ic": float(
                oof_stage_result.metrics[EvaluationMetric.RANK_IC]
            ),
            "oof_icir": float(oof_stage_result.metrics[EvaluationMetric.ICIR]),
            "oof_signal_sharpe": float(
                oof_stage_result.metrics[EvaluationMetric.SIGNAL_SHARPE]
            ),
            "oof_mdd": float(oof_stage_result.metrics[EvaluationMetric.MDD]),
            "oof_rmse": float(oof_stage_result.metrics[EvaluationMetric.RMSE]),
        }

        if test_results is not None:
            test_stage_result: EvaluationResult = test_results[candidate_name]
            test_score: float = float(test_stage_result.composite_score)
            test_delta: float = (
                0.0
                if previous_test_score is None
                else float(test_score - previous_test_score)
            )
            previous_test_score = test_score

            stage_record["test_composite_score"] = test_score
            stage_record["test_score_delta"] = test_delta
            stage_record["test_mda"] = float(
                test_stage_result.metrics[EvaluationMetric.MDA]
            )
            stage_record["test_rank_ic"] = float(
                test_stage_result.metrics[EvaluationMetric.RANK_IC]
            )
            stage_record["test_icir"] = float(
                test_stage_result.metrics[EvaluationMetric.ICIR]
            )
            stage_record["test_signal_sharpe"] = float(
                test_stage_result.metrics[EvaluationMetric.SIGNAL_SHARPE]
            )
            stage_record["test_mdd"] = float(
                test_stage_result.metrics[EvaluationMetric.MDD]
            )
            stage_record["test_rmse"] = float(
                test_stage_result.metrics[EvaluationMetric.RMSE]
            )

        waterfall_records.append(stage_record)

    return pd.DataFrame(waterfall_records).set_index("stage")


def _compute_diversification_diagnostics(
    partition_name: str,
    optimization_package: Mapping[str, Any],
    partition_results: Mapping[str, EvaluationResult],
    y_true: pd.Series,
) -> Dict[str, Any]:
    """활성 정예 모델 간 예측 잔차 상관행렬과 가중 평균 대비 결합 오차(RMSE)·최대 낙폭(MDD) 절감률을 산출합니다."""
    optimal_weights_map: Mapping[str, float] = optimization_package[
        "optimal_weights"
    ]
    active_models: Tuple[str, ...] = tuple(
        model_name
        for model_name, weight_value in optimal_weights_map.items()
        if float(weight_value) > SIMPLEX_SUM_TOLERANCE
    )
    active_weight_vector: np.ndarray = np.asarray(
        [float(optimal_weights_map[name]) for name in active_models],
        dtype=np.float64,
    )
    active_weight_vector = active_weight_vector / float(
        np.sum(active_weight_vector)
    )

    # [설계 의도] 1. 생존 정예 모델들의 오차 동조화 정도를 측정하기 위해 예측 잔차(y_true - y_pred) 상관행렬을 산출함
    y_true_values: np.ndarray = y_true.to_numpy(dtype=np.float64, copy=True)
    residual_columns: Dict[str, np.ndarray] = {
        model_name: (
            y_true_values
            - partition_results[model_name].predictions.to_numpy(
                dtype=np.float64
            )
        )
        for model_name in active_models
    }
    residual_frame: pd.DataFrame = pd.DataFrame(
        residual_columns,
        index=y_true.index,
    )
    correlation_values: np.ndarray = (
        residual_frame.corr(method="pearson")
        .fillna(0.0)
        .to_numpy(dtype=np.float64, copy=True)
    )
    np.fill_diagonal(correlation_values, 1.0)
    residual_correlation_matrix: pd.DataFrame = pd.DataFrame(
        correlation_values,
        index=list(active_models),
        columns=list(active_models),
    )

    if len(active_models) >= MIN_ENSEMBLE_MODELS:
        upper_triangle_indices: Tuple[np.ndarray, np.ndarray] = np.triu_indices(
            len(active_models), k=1
        )
        mean_pairwise_residual_correlation: float = float(
            np.mean(correlation_values[upper_triangle_indices])
        )
    else:
        mean_pairwise_residual_correlation = 1.0

    # [설계 의도] 2. 개별 정예 모델의 가중 평균 오차·낙폭 대비 결합 앙상블의 분산 감소(Diversification Gain) 효과를 정량화함
    individual_rmses: np.ndarray = np.asarray(
        [
            float(partition_results[name].metrics[EvaluationMetric.RMSE])
            for name in active_models
        ],
        dtype=np.float64,
    )
    individual_mdds: np.ndarray = np.asarray(
        [
            float(partition_results[name].metrics[EvaluationMetric.MDD])
            for name in active_models
        ],
        dtype=np.float64,
    )

    weighted_average_rmse: float = float(
        np.dot(active_weight_vector, individual_rmses)
    )
    ensemble_rmse: float = float(
        partition_results[OPTIMIZED_ENSEMBLE_NAME].metrics[
            EvaluationMetric.RMSE
        ]
    )
    rmse_reduction_pct: float = (
        float(
            (weighted_average_rmse - ensemble_rmse)
            / weighted_average_rmse
            * 100.0
        )
        if weighted_average_rmse > 0.0
        else 0.0
    )

    weighted_average_mdd: float = float(
        np.dot(active_weight_vector, individual_mdds)
    )
    ensemble_mdd: float = float(
        partition_results[OPTIMIZED_ENSEMBLE_NAME].metrics[EvaluationMetric.MDD]
    )
    mdd_reduction_pct: float = (
        float(
            (weighted_average_mdd - ensemble_mdd) / weighted_average_mdd * 100.0
        )
        if weighted_average_mdd > 0.0
        else 0.0
    )
    effective_model_count: float = float(
        1.0 / np.sum(active_weight_vector**2)
    )

    return {
        "partition": partition_name,
        "active_models": active_models,
        "effective_model_count": effective_model_count,
        "residual_correlation_matrix": residual_correlation_matrix,
        "mean_pairwise_residual_correlation": mean_pairwise_residual_correlation,
        "weighted_average_rmse": weighted_average_rmse,
        "ensemble_rmse": ensemble_rmse,
        "rmse_reduction_pct": rmse_reduction_pct,
        "weighted_average_mdd": weighted_average_mdd,
        "ensemble_mdd": ensemble_mdd,
        "mdd_reduction_pct": mdd_reduction_pct,
    }