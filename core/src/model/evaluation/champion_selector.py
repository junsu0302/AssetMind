from dataclasses import dataclass
import logging
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

from src.config.schemas.model import ModelConfig
from src.model.core.base.abstract_ml_regressor import AbstractMLRegressor
from src.model.evaluation import metrics
from src.model.evaluation.criteria import (
    DEFAULT_N_CV_FOLDS,
    FactorQualityGate,
    FinanceGate,
    MLValidityGate,
    OverfitGate,
    StatisticalGate,
    Weights,
    build_evaluation_gates,
    get_score_report,
)
from src.model.evaluation.composite_score import compute_layer_scores, get_score
from src.model.evaluation.schema import (
    EvaluationMetric,
    EvaluationResult,
)
from src.model.evaluation.model_evaluator import (
    DEFAULT_HOLDING_PERIOD,
    ModelEvaluator,
)


# ==============================================================================
# Constants & Configuration
# ==============================================================================
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스
GATE_PASS_COLUMNS: Tuple[str, ...] = (
    "ml_gate_pass",
    "factor_gate_pass",
    "finance_gate_pass",
    "stat_gate_pass",
    "overfit_gate_pass",
)  # 5대 도메인 게이트 통과 여부 감사 리포트 컬럼 목록


# ==============================================================================
# Public API Classes
# ==============================================================================

@dataclass(frozen=True)
class ChampionSelectionResult:
    """최종 챔피언 모델 선별 결과 및 감사 메타데이터를 캡슐화한 불변 DTO.

    Attributes:
        champion_model_name (str): 리더보드 1위로 선정된 챔피언 모델 식별 명칭.
        champion_model (AbstractMLRegressor): 학습 완료된 챔피언 모델 인스턴스.
        champion_composite_score (float): 챔피언 모델의 2대 핵심 계층 가중 복합 스코어.
        champion_metrics (Dict[EvaluationMetric, float]): 챔피언 모델의 10대 원시 지표 맵.
        leaderboard (pd.DataFrame): 2단계 게이트를 통과한 적격 후보군 리더보드.
        audit_report (pd.DataFrame): 전 후보 모델의 게이트 통과 현황 및 위반 사유 감사 대시보드.
        evaluation_results (Dict[str, EvaluationResult]): 전 후보 모델의 평가 결과 DTO 맵.
        ml_validity_gate (MLValidityGate): 기계학습 기초 유효성 게이트 DTO (Tier 1).
        factor_quality_gate (FactorQualityGate): 팩터 신호 품질 게이트 DTO (Tier 2).
        finance_gate (FinanceGate): 금융 성과 및 리스크 게이트 DTO (Tier 3).
        statistical_gate (StatisticalGate): 알파 통계적 유의성 게이트 DTO (Tier 4).
        overfit_gate (OverfitGate): 일반화 과적합 감사 게이트 DTO (Tier 5).
        weights (Weights): 2대 핵심 계층(ML, Factor) 가중치 DTO.
        scoring_formula (str): 복합 스코어 수학적 계산 공식 명세.
        champion_layer_scores (Dict[str, float]): 챔피언 모델의 계층별 원천 부분 점수 (score_l1_ml, score_l2_factor).
        is_fallback (bool): 전 후보 게이트 탈락에 따른 안전 폴백 선정 여부 (기본값: False).
        fallback_reason (Optional[str]): 폴백 선정 시 탈락 사유 요약 문구 (정상 선정 시 None).
        qualified_model_names (Tuple[str, ...]): 5대 도메인 게이트를 전수 통과(QUALIFIED)한 모델명 튜플 (기본값: ()).
        dm_vs_zero (Optional[Tuple[float, float]]): Zero-Skill(0 예측) 베이스라인 대비 최종 챔피언의
            Diebold-Mariano MSE 우월성 단측 검정 (dm_stat, p_value) 진단 결과 (기본값: None).
    """
    champion_model_name: str
    champion_model: AbstractMLRegressor
    champion_composite_score: float
    champion_metrics: Dict[EvaluationMetric, float]
    leaderboard: pd.DataFrame
    audit_report: pd.DataFrame
    evaluation_results: Dict[str, EvaluationResult]
    ml_validity_gate: MLValidityGate
    factor_quality_gate: FactorQualityGate
    finance_gate: FinanceGate
    statistical_gate: StatisticalGate
    overfit_gate: OverfitGate
    weights: Weights
    scoring_formula: str
    champion_layer_scores: Dict[str, float]
    is_fallback: bool = False
    fallback_reason: Optional[str] = None
    qualified_model_names: Tuple[str, ...] = ()
    dm_vs_zero: Optional[Tuple[float, float]] = None

    @property
    def gate_spec_report(self) -> pd.DataFrame:
        """5대 평가 게이트 기준 및 CompositeScore 계산 산식 명세를 담은 감사 데이터프레임을 생성합니다.

        Returns:
            pd.DataFrame: 평가 계층을 인덱스로 갖는 게이트웨이 명세 데이터프레임.
        """
        # 1. OverfitGate 점수 판정 정책(명시적 정적 캡 병행 vs 단일 GDR(Score)) 명세 조립
        overfit_score_spec: str = (
            f"GDR(Score) ≤ {self.overfit_gate.max_gdr_score:.1f}%, "
            f"Score Cap ≤ {self.overfit_gate.max_score_lower_bound:.2f}"
            if self.overfit_gate.max_score_lower_bound is not None
            else f"GDR(Score) ≤ {self.overfit_gate.max_gdr_score:.1f}%"
        )

        # 2. 구조화 감사 테이블 동적 생성
        records = [
            {
                "평가 계층 (Tier)": "Tier 1: ML Validity Gate",
                "핵심 검증 지표": "MDA, RMSE Ratio",
                "임계 기준 (Threshold)": f"MDA ≥ {self.ml_validity_gate.min_mda * 100:.0f}%, RMSE Ratio ≤ {self.ml_validity_gate.max_rmse_ratio:.2f}",
                "통제 및 감사 목적": "기계학습 기본 방향성(50% 동전 던지기) 붕괴 및 타겟 분산 초과 발산 차단",
            },
            {
                "평가 계층 (Tier)": "Tier 2: Factor Quality Gate",
                "핵심 검증 지표": "Rank IC, ICIR",
                "임계 기준 (Threshold)": f"Rank IC > {self.factor_quality_gate.min_rank_ic:.2f}, ICIR ≥ {self.factor_quality_gate.min_icir:.2f}",
                "통제 및 감사 목적": "예측 신호의 횡단면 순위 단조성 및 시계열 정보 안정성 보장",
            },
            {
                "평가 계층 (Tier)": "Tier 3: Finance Gate",
                "핵심 검증 지표": "Sharpe, Sortino, MDD",
                "임계 기준 (Threshold)": f"Sharpe ≥ {self.finance_gate.min_sharpe:.2f}, Sortino ≥ {self.finance_gate.min_sortino:.2f}, MDD ≤ {self.finance_gate.max_mdd * 100:.0f}%",
                "통제 및 감사 목적": "포지션 진입 시 위험조정수익성 및 궤멸적 극단 하방 자본 파산 차단",
            },
            {
                "평가 계층 (Tier)": "Tier 4: Statistical Gate",
                "핵심 검증 지표": "베타 중립 HAC 알파 t-stat (p-value)",
                "임계 기준 (Threshold)": (
                    f"Holdout 단측 HAC t ≥ {self.statistical_gate.min_holdout_factor_tstat:.2f} "
                    f"(OOF 양측 ≥ {self.statistical_gate.min_factor_tstat:.2f})"
                ),
                "통제 및 감사 목적": "베타 중립 Newey-West HAC 보정 단일 알파 t-stat 유의성 강제 (Holdout α=0.10 단측 / OOF α=0.05 양측)",
            },
            {
                "평가 계층 (Tier)": "Tier 5: Overfit Gate",
                "핵심 검증 지표": "GDR(Score), GDR(MDD), RIR, DSR, PBO",
                "임계 기준 (Threshold)": (
                    f"{overfit_score_spec}, "
                    f"GDR(MDD) ≤ {self.overfit_gate.base_gdr_mdd:.1f}% (1차 변동성 레짐 보정), "
                    f"RIR ≤ {self.overfit_gate.max_rir:.2f}, "
                    f"DSR ≥ {self.overfit_gate.min_dsr:.2f}, "
                    f"PBO ≤ {self.overfit_gate.max_pbo:.2f}"
                ),
                "통제 및 감사 목적": "Train CV 대비 Holdout Test 일반화 열화 및 다중 시도 과적합 편향 차단",
            },
            {
                "평가 계층 (Tier)": "Scoring Formula",
                "핵심 검증 지표": "Composite Score",
                "임계 기준 (Threshold)": self.scoring_formula,
                "통제 및 감사 목적": "백테스트 과적합 방지를 위해 순수 신호 품질(L1, L2)만 가중 선형 결합",
            },
        ]
        return pd.DataFrame(records).set_index("평가 계층 (Tier)")

    @property
    def champion_summary_report(self) -> pd.DataFrame:
        """최종 1위 챔피언 모델의 성적표 및 복합 스코어 세부 분해 명세 데이터프레임을 생성합니다.

        Returns:
            pd.DataFrame: 평가 항목을 인덱스로 갖는 챔피언 성적표 데이터프레임.
        """
        # 1. 계층별 가중치, 부분 점수 및 DM 진단 결과 포맷 준비
        m = self.champion_metrics
        l1 = self.champion_layer_scores.get("score_l1_ml", 0.0)
        l2 = self.champion_layer_scores.get("score_l2_factor", 0.0)
        w1 = self.weights.layer_1_ml
        w2 = self.weights.layer_2_factor
        total_w = (w1 + w2) if (w1 + w2) > 0.0 else 1.0

        selection_summary: str = (
            f"[FALLBACK 선정] 전 후보 게이트 탈락으로 폴백 챔피언 선정 "
            f"(사유: {self.fallback_reason or '게이트 미충족'})"
            if self.is_fallback
            else "5대 게이트 전수 통과 및 종합 리더보드 Rank 1위"
        )
        dm_summary_value: str = (
            f"DM={self.dm_vs_zero[0]:.2f} (p={self.dm_vs_zero[1]:.4f})"
            if self.dm_vs_zero is not None
            else "N/A"
        )

        # 2. Composite Score 세부 기여도, 10대 원자적 지표 및 Zero-Skill DM 진단 행 조립
        records = [
            {"항목": "선정 모델 식별 명칭", "값 / 수치": self.champion_model_name, "세부 설명 및 산출 공식": selection_summary},
            {"항목": "최종 복합 스코어", "값 / 수치": f"{self.champion_composite_score:.4f}", "세부 설명 및 산출 공식": f"Composite Score = ({w1:.2f}×L1 + {w2:.2f}×L2) / {total_w:.2f}"},
            {"항목": "Layer 1 (ML 기본 방향성)", "값 / 수치": f"{l1:.4f} (가중 기여: {w1 * l1 / total_w:+.4f})", "세부 설명 및 산출 공식": "Clip((MDA - 0.50) / 0.15, -1.0, 1.5)"},
            {"항목": "Layer 2 (팩터 신호 품질)", "값 / 수치": f"{l2:.4f} (가중 기여: {w2 * l2 / total_w:+.4f})", "세부 설명 및 산출 공식": "0.70×Clip(Rank IC/0.15, -1.0, 1.5) + 0.30×Clip(ICIR/1.5, 0.0, 1.0)"},
            {"항목": "MDA (방향성 적중률)", "값 / 수치": f"{m.get(EvaluationMetric.MDA, 0.0) * 100.0:.2f}%", "세부 설명 및 산출 공식": "Mean Directional Accuracy (부호 일치율)"},
            {"항목": "RMSE (평균 제곱근 오차)", "값 / 수치": f"{m.get(EvaluationMetric.RMSE, 0.0):.6f}", "세부 설명 및 산출 공식": "Root Mean Squared Error"},
            {"항목": "MAE (평균 절대 오차)", "값 / 수치": f"{m.get(EvaluationMetric.MAE, 0.0):.6f}", "세부 설명 및 산출 공식": "Mean Absolute Error"},
            {"항목": "Rank IC (순위 정보 계수)", "값 / 수치": f"{m.get(EvaluationMetric.RANK_IC, 0.0):.4f}", "세부 설명 및 산출 공식": "비중첩 위상 평균 Spearman Rank Correlation"},
            {"항목": "ICIR (팩터 정보 비율)", "값 / 수치": f"{m.get(EvaluationMetric.ICIR, 0.0):.4f}", "세부 설명 및 산출 공식": "Rank IC 평균 / 시계열 표본 표준편차"},
            {"항목": "Signal Sharpe (샤프 지수)", "값 / 수치": f"{m.get(EvaluationMetric.SIGNAL_SHARPE, 0.0):.2f}", "세부 설명 및 산출 공식": "신호 기반 보유 연율화 위험조정수익률"},
            {"항목": "Sortino Ratio (소르티노)", "값 / 수치": f"{m.get(EvaluationMetric.SORTINO_RATIO, 0.0):.2f}", "세부 설명 및 산출 공식": "하방 변동성 통제 연율화 소르티노 지수"},
            {"항목": "MDD (최대 낙폭)", "값 / 수치": f"{m.get(EvaluationMetric.MDD, 0.0) * 100.0:.2f}%", "세부 설명 및 산출 공식": "비중첩 위상 앙상블 평균 최대 낙폭"},
            {"항목": "Factor t-stat (유의성)", "값 / 수치": f"{m.get(EvaluationMetric.FACTOR_T_STAT, 0.0):.2f}", "세부 설명 및 산출 공식": f"베타 중립 Newey-West HAC 보정 단일 알파 t-통계량 (p-val: {m.get(EvaluationMetric.FACTOR_P_VAL, 0.0):.4f})"},
            {"항목": "DM Test vs Zero (진단)", "값 / 수치": dm_summary_value, "세부 설명 및 산출 공식": "Zero-Skill(0 예측) 대비 Diebold-Mariano MSE 우월성 단측 검정 (DM > 0 우월, 게이트 미차단 감사 지표)"},
        ]
        return pd.DataFrame(records).set_index("항목")


# ==============================================================================
# 챔피언 모델 선별 오케스트레이터 클래스 (Main Class)
# ==============================================================================

class ChampionModelSelector:
    """3대 회귀 모델군 대상 다차원 벤치마크 평가, 5대 도메인 게이트 감사 및 1위 챔피언 선발 오케스트레이터."""

    def __init__(
        self,
        ml_validity_gate: Optional[MLValidityGate] = None,
        factor_quality_gate: Optional[FactorQualityGate] = None,
        finance_gate: Optional[FinanceGate] = None,
        statistical_gate: Optional[StatisticalGate] = None,
        overfit_gate: Optional[OverfitGate] = None,
        weights: Optional[Weights] = None,
        evaluator: Optional[ModelEvaluator] = None,
        allow_fallback: bool = False,
    ) -> None:
        """ChampionModelSelector 인스턴스를 초기화합니다.

        Args:
            ml_validity_gate (Optional[MLValidityGate]): 머신러닝 기초 유효성 게이트 DTO (None일 경우 기본값 적용).
            factor_quality_gate (Optional[FactorQualityGate]): 팩터 신호 품질 게이트 DTO (None일 경우 기본값 적용).
            finance_gate (Optional[FinanceGate]): 금융 성과 및 리스크 게이트 DTO (None일 경우 기본값 적용).
            statistical_gate (Optional[StatisticalGate]): 알파 통계적 유의성 게이트 DTO (None일 경우 기본값 적용).
            overfit_gate (Optional[OverfitGate]): 일반화 과적합 감사 게이트 DTO (None일 경우 기본값 적용).
            weights (Optional[Weights]): 2대 핵심 계층(ML, Factor) 가중치 DTO (None일 경우 기본값 적용).
            evaluator (Optional[ModelEvaluator]): 모델 전담 평가 엔진 (None일 경우 신규 생성).
            allow_fallback (bool): 전 후보 게이트 탈락 시 안전 폴백 챔피언 선정 허용 여부
                (기본값: False, Fail-Closed로 ValueError 및 전체 감사표 출력).
        """
        # 1. 5대 독립 도메인 게이트, 가중치, 평가 엔진 및 폴백 정책 초기화
        self.ml_validity_gate: MLValidityGate = ml_validity_gate or MLValidityGate()
        self.factor_quality_gate: FactorQualityGate = factor_quality_gate or FactorQualityGate()
        self.finance_gate: FinanceGate = finance_gate or FinanceGate()
        self.statistical_gate: StatisticalGate = statistical_gate or StatisticalGate()
        self.overfit_gate: OverfitGate = overfit_gate or OverfitGate()
        self.weights: Weights = weights or Weights()
        self.evaluator: ModelEvaluator = evaluator or ModelEvaluator(weights=self.weights)
        self.allow_fallback: bool = bool(allow_fallback)

    @classmethod
    def from_config(
        cls,
        model_config: ModelConfig,
        evaluator: Optional[ModelEvaluator] = None,
    ) -> "ChampionModelSelector":
        """ModelConfig 도메인 설정으로부터 ChampionModelSelector 인스턴스를 생성합니다.

        Args:
            model_config (ModelConfig): configs/model/ 도메인 통합 설정 스키마.
            evaluator (Optional[ModelEvaluator]): 외부 주입 평가 엔진
                (None 시 가중치 및 optimization.cv.forecast_horizon 기반 신규 생성).

        Returns:
            ChampionModelSelector: 설정 스키마의 5대 게이트·가중치·폴백 정책이 반영된 오케스트레이터 인스턴스.

        Raises:
            TypeError: model_config가 ModelConfig 인스턴스가 아닌 경우 발생.
        """
        # 1. 입력 설정 스키마 타입 검증
        if not isinstance(model_config, ModelConfig):
            raise TypeError(
                f"model_config must be a ModelConfig instance, got {type(model_config).__name__}."
            )

        # 2. build_evaluation_gates 팩토리를 재사용해 5대 게이트·가중치·폴백 정책 일괄 변환
        gate_kwargs: Dict[str, Any] = build_evaluation_gates(model_config.evaluation)

        # 3. 외부 평가 엔진 미주입 시 CV forecast_horizon과 동기화된 ModelEvaluator 생성
        resolved_evaluator: ModelEvaluator = (
            evaluator
            if evaluator is not None
            else ModelEvaluator(
                weights=gate_kwargs["weights"],
                holding_period=model_config.optimization.cv.forecast_horizon,
            )
        )
        return cls(**gate_kwargs, evaluator=resolved_evaluator)

    def select_champion(
        self,
        models: Dict[str, AbstractMLRegressor],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        target_std: Optional[float] = None,
        optimization_results: Optional[Dict[str, Any]] = None,
        overfit_gate: Optional[OverfitGate] = None,
        cv_target_std: Optional[float] = None,
        allow_fallback: Optional[bool] = None,
    ) -> ChampionSelectionResult:
        """후보 모델들을 전수 평가하고, 5대 게이트 감사 및 리더보드 연산을 거쳐 최종 1위 챔피언 모델을 발탁합니다.

        Args:
            models (Dict[str, AbstractMLRegressor]): 모델 식별 명칭을 키로 하고 학습 완료된 모델 객체를 값으로 갖는 딕셔너리.
            X_test (pd.DataFrame): Out-of-Sample 평가용 테스트 피처 데이터프레임.
            y_test (pd.Series): Out-of-Sample 평가용 테스트 정답 타겟 시리즈.
            target_std (Optional[float]): RMSE/MAE 정규화용 타겟 표준편차 (None 시 y_test 표준편차 자동 산출).
            optimization_results (Optional[Dict[str, Any]]): 최적화 결과 딕셔너리 (None 시 과적합 대조 생략).
            overfit_gate (Optional[OverfitGate]): 과적합 감사 게이트 오버라이드 (None 시 인스턴스 기본값 적용).
            cv_target_std (Optional[float]): CV 타겟 표준편차 오버라이드 (None 시 optimization_results에서 추출).
            allow_fallback (Optional[bool]): 전 후보 탈락 시 폴백 허용 오버라이드 (None 시 인스턴스 기본값 적용).

        Returns:
            ChampionSelectionResult: 챔피언 모델, 리더보드, 감사 리포트 및 폴백 메타데이터가 바인딩된 결과 DTO.

        Raises:
            ValueError: 평가할 후보 모델이 비어 있거나, 폴백 비허용 상태에서 모든 후보 모델이 게이트 검정에서 탈락한 경우 발생.
        """
        # 1. 후보 모델 입력 무결성 선제 검증
        if not models:
            raise ValueError("[ChampionModelSelector] 평가할 후보 모델 딕셔너리가 비어 있습니다.")

        # 2. 전 후보 모델 평가 집행 및 메트릭 맵 분리
        candidate_evaluations: Dict[str, EvaluationResult] = _evaluate_all_candidates(
            evaluator=self.evaluator,
            models=models,
            X_test=X_test,
            y_test=y_test,
            target_std=target_std,
        )
        candidate_metrics: Dict[str, Dict[EvaluationMetric, float]] = {
            model_name: eval_result.metrics
            for model_name, eval_result in candidate_evaluations.items()
        }

        # 3. Optimization 단계의 CV 성적표·DSR·PBO·Fold 수 컨텍스트 조립 및 타겟 표준편차 확정
        cv_context: Optional[Dict[str, Dict[str, Any]]] = _build_cv_context(
            optimization_results=optimization_results,
            candidate_evaluations=candidate_evaluations,
            cv_target_std=cv_target_std,
        )
        effective_target_std: float = (
            target_std
            if (target_std is not None and target_std > 0.0 and np.isfinite(target_std))
            else float(y_test.std(ddof=1)) if len(y_test) > 1 else 1.0
        )
        effective_overfit_gate: OverfitGate = overfit_gate or self.overfit_gate
        effective_allow_fallback: bool = (
            self.allow_fallback if allow_fallback is None else bool(allow_fallback)
        )

        # 4. Holdout 기준 5대 도메인 게이트(ML, Factor, Finance, Statistical 단측, Overfit) 통합 감사 리포트 생성
        audit_report: pd.DataFrame = get_score_report(
            candidates_metrics=candidate_metrics,
            ml_gate=self.ml_validity_gate,
            factor_gate=self.factor_quality_gate,
            finance_gate=self.finance_gate,
            stat_gate=self.statistical_gate,
            overfit_gate=effective_overfit_gate,
            cv_context=cv_context,
            target_std=effective_target_std,
            is_holdout=True,
        )

        # 5. 5대 도메인 게이트 전수 통과(QUALIFIED) 후보만 Holdout 통계 기준과 일치하는 리더보드 산출 대상으로 한정
        qualified_model_names: Tuple[str, ...] = tuple(
            str(name)
            for name, row in audit_report.iterrows()
            if row["final_verdict"] == "QUALIFIED"
        )
        qualified_candidates_metrics = {
            name: candidate_metrics[name]
            for name in qualified_model_names
            if name in candidate_metrics
        }
        holdout_stat_gate: StatisticalGate = StatisticalGate(
            min_factor_tstat=self.statistical_gate.min_holdout_factor_tstat,
            min_holdout_factor_tstat=self.statistical_gate.min_holdout_factor_tstat,
        )
        leaderboard: pd.DataFrame = get_score(
            candidates_metrics=qualified_candidates_metrics,
            ml_gate=self.ml_validity_gate,
            factor_gate=self.factor_quality_gate,
            finance_gate=self.finance_gate,
            stat_gate=holdout_stat_gate,
            weights=self.weights,
            target_std=effective_target_std,
        )

        # 6. 적격 모델 부재 시 폴백 정책(allow_fallback)에 따라 안전 폴백 또는 Fail-Fast 예외 분기
        is_fallback: bool = False
        fallback_reason: Optional[str] = None
        if leaderboard.empty:
            if not effective_allow_fallback:
                raise ValueError(
                    "[ChampionModelSelector] 모든 후보 모델이 평가 게이트를 통과하지 못했습니다.\n"
                    f"감사 리포트 확인 요망:\n{audit_report.to_string()}"
                )
            leaderboard, fallback_reason = _select_fallback_champion(
                audit_report=audit_report,
                candidate_evaluations=candidate_evaluations,
                candidate_metrics=candidate_metrics,
                target_std=effective_target_std,
            )
            is_fallback = True

        # 7. 최종 1위 챔피언 모델 정보, 계층별 부분 점수 및 Zero-Skill DM 진단 지표 산출
        champion_name: str = str(leaderboard.index[0])
        champion_score: float = float(leaderboard.iloc[0]["composite_score"])
        champion_model_instance: AbstractMLRegressor = models[champion_name]
        champion_raw_metrics: Dict[EvaluationMetric, float] = candidate_metrics[champion_name]
        champion_layer_scores: Dict[str, float] = compute_layer_scores(
            metrics=champion_raw_metrics,
            target_std=effective_target_std,
        )
        scoring_formula: str = (
            f"{self.weights.layer_1_ml:.2f}×L1(오차) + {self.weights.layer_2_factor:.2f}×L2(팩터품질)"
        )

        # Zero-Skill(0 예측) 베이스라인 대비 Diebold-Mariano MSE 우월성 단측 검정 (감사 진단 지표)
        zero_baseline: np.ndarray = np.zeros_like(y_test, dtype=np.float64)
        champion_predictions: pd.Series = candidate_evaluations[champion_name].predictions
        effective_holding_period: int = int(
            getattr(self.evaluator, "holding_period", DEFAULT_HOLDING_PERIOD)
        )
        dm_vs_zero: Tuple[float, float] = metrics.diebold_mariano_test(
            y_true=y_test,
            y_pred_champion=zero_baseline,
            y_pred_challenger=champion_predictions,
            loss_metric="squared",
            holding_period=effective_holding_period,
        )

        return ChampionSelectionResult(
            champion_model_name=champion_name,
            champion_model=champion_model_instance,
            champion_composite_score=champion_score,
            champion_metrics=champion_raw_metrics,
            leaderboard=leaderboard,
            audit_report=audit_report,
            evaluation_results=candidate_evaluations,
            ml_validity_gate=self.ml_validity_gate,
            factor_quality_gate=self.factor_quality_gate,
            finance_gate=self.finance_gate,
            statistical_gate=self.statistical_gate,
            overfit_gate=effective_overfit_gate,
            weights=self.weights,
            scoring_formula=scoring_formula,
            champion_layer_scores=champion_layer_scores,
            is_fallback=is_fallback,
            fallback_reason=fallback_reason,
            qualified_model_names=qualified_model_names,
            dm_vs_zero=dm_vs_zero,
        )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================

def _evaluate_all_candidates(
    evaluator: ModelEvaluator,
    models: Dict[str, AbstractMLRegressor],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_std: Optional[float] = None,
) -> Dict[str, EvaluationResult]:
    """후보 모델 딕셔너리를 순회하여 ModelEvaluator를 통해 일괄 평가를 집행합니다."""
    # 단일 모델 평가 로직의 중복을 배제하고 ModelEvaluator의 다형성 인터페이스를 일괄 호출
    evaluation_results: Dict[str, EvaluationResult] = {}

    for model_name, model_instance in models.items():
        result: EvaluationResult = evaluator.evaluate(
            model=model_instance,
            X_test=X_test,
            y_test=y_test,
            target_std=target_std,
        )
        evaluation_results[model_name] = result

    return evaluation_results


def _build_cv_context(
    optimization_results: Optional[Dict[str, Any]],
    candidate_evaluations: Dict[str, EvaluationResult],
    cv_target_std: Optional[float],
) -> Optional[Dict[str, Dict[str, Any]]]:
    """최적화 결과로부터 Tier 5 OverfitGate 검증용 CV 대조 컨텍스트(DSR·PBO·Fold 수 포함)를 조립합니다."""
    # 1. 최적화 결과가 비어 있으면 과적합 대조 생략
    if not optimization_results:
        return None

    cv_context: Dict[str, Dict[str, Any]] = {}

    # 2. 평가 대상 모델별 원시 CV 점수, 타겟 표준편차, Fold 표준편차·개수, DSR 및 PBO 추출
    for model_name, opt_res in optimization_results.items():
        if model_name not in candidate_evaluations:
            continue

        # 페널티 미차감 원시 CV 점수(raw_cv_score)가 유한 수치면 우선 사용해 Test 원시 점수와 척도 정합화
        raw_cv_score: Any = getattr(opt_res, "raw_cv_score", None)
        if (
            raw_cv_score is not None
            and not isinstance(raw_cv_score, (bool, np.bool_))
            and isinstance(raw_cv_score, (int, float, np.integer, np.floating))
            and bool(np.isfinite(float(raw_cv_score)))
        ):
            extracted_cv_score: float = float(raw_cv_score)
        else:
            extracted_cv_score = float(opt_res.best_score)

        # CV 타겟 표준편차 우선순위: 명시 cv_target_std > opt_res.cv_target_std > opt_res.target_std
        opt_cv_target_std = getattr(opt_res, "cv_target_std", None)
        opt_target_std = getattr(opt_res, "target_std", None)
        if cv_target_std is not None:
            extracted_cv_std = cv_target_std
        elif opt_cv_target_std is not None:
            extracted_cv_std = opt_cv_target_std
        else:
            extracted_cv_std = opt_target_std

        # Fold 안정성 감사표에서 표준편차 및 실제 Fold 컬럼 개수 추출
        extracted_cv_score_std: Optional[float] = getattr(opt_res, "cv_score_std", None)
        extracted_n_cv_folds: int = DEFAULT_N_CV_FOLDS
        fold_stability_df = getattr(opt_res, "fold_stability_df", None)
        if isinstance(fold_stability_df, pd.DataFrame):
            if (
                extracted_cv_score_std is None
                and "Composite Score" in fold_stability_df.index
                and "Std (σ)" in fold_stability_df.columns
            ):
                extracted_cv_score_std = float(fold_stability_df.loc["Composite Score", "Std (σ)"])

            fold_columns = [
                col
                for col in fold_stability_df.columns
                if isinstance(col, str) and col.startswith("Fold ") and col[5:].strip().isdigit()
            ]
            if fold_columns:
                extracted_n_cv_folds = len(fold_columns)

        cv_context[model_name] = {
            "cv_metrics": opt_res.tuned_metrics,
            "cv_score": extracted_cv_score,
            "test_score": candidate_evaluations[model_name].composite_score,
            "dsr": getattr(opt_res, "dsr", 1.0),
            "pbo": getattr(opt_res, "pbo", None),
            "cv_target_std": extracted_cv_std,
            "cv_score_std": extracted_cv_score_std,
            "n_cv_folds": extracted_n_cv_folds,
        }

    return cv_context if cv_context else None


def _select_fallback_champion(
    audit_report: pd.DataFrame,
    candidate_evaluations: Dict[str, EvaluationResult],
    candidate_metrics: Dict[str, Dict[EvaluationMetric, float]],
    target_std: float,
) -> Tuple[pd.DataFrame, str]:
    """전 후보 게이트 탈락 시 최소 위반(최다 통과)·최고 복합 스코어 폴백 챔피언과 1행 리더보드를 구성합니다."""
    # 1. 후보별 5대 게이트 통과 개수와 유한 복합 스코어를 산출하여 최선 폴백 모델 선정
    passed_gate_counts: Dict[str, int] = {
        str(model_name): int(
            sum(bool(audit_report.loc[model_name, col]) for col in GATE_PASS_COLUMNS)
        )
        for model_name in audit_report.index
    }

    def _ranking_key(model_name: str) -> Tuple[int, float]:
        raw_score: float = float(candidate_evaluations[model_name].composite_score)
        safe_score: float = raw_score if np.isfinite(raw_score) else float("-inf")
        return passed_gate_counts[model_name], safe_score

    fallback_name: str = max(passed_gate_counts.keys(), key=_ranking_key)
    fallback_passed_count: int = passed_gate_counts[fallback_name]
    fallback_composite_score: float = float(candidate_evaluations[fallback_name].composite_score)

    # 2. 다운스트림 크래시 방지를 위해 정상 리더보드와 동일한 스키마의 1행 DataFrame 구성
    fallback_layer_scores: Dict[str, float] = compute_layer_scores(
        metrics=candidate_metrics[fallback_name],
        target_std=target_std,
    )
    fallback_row: Dict[str, Any] = {
        metric.value: float(value)
        for metric, value in candidate_metrics[fallback_name].items()
    }
    fallback_row["score_l1_ml"] = float(fallback_layer_scores["score_l1_ml"])
    fallback_row["score_l2_factor"] = float(fallback_layer_scores["score_l2_factor"])
    fallback_row["composite_score"] = fallback_composite_score
    fallback_row["rank"] = 1
    fallback_leaderboard: pd.DataFrame = pd.DataFrame([fallback_row], index=[fallback_name])

    # 3. 탈락 사유 요약 구성 및 운영 경고 로그 출력
    violations_summary: str = str(audit_report.loc[fallback_name, "key_violations"])
    fallback_reason: str = (
        f"전 후보({len(audit_report)}개) 게이트 미충족으로 폴백 선정 "
        f"(통과 게이트 {fallback_passed_count}/{len(GATE_PASS_COLUMNS)}, "
        f"composite_score={fallback_composite_score:.4f}, 위반 사유: {violations_summary})"
    )
    logger.warning(
        "[ChampionModelSelector] 모든 후보 모델이 5대 게이트를 통과하지 못해 "
        "폴백 챔피언 '%s'을(를) 선정합니다. (%s)",
        fallback_name,
        fallback_reason,
    )

    return fallback_leaderboard, fallback_reason