from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.config.schemas.model.evaluation import EvaluationConfig
from src.config.schemas.model.validation import (
    DEFAULT_MAX_PBO,
    DEFAULT_MIN_DSR_PROBABILITY,
)
from src.model.evaluation.schema import EvaluationMetric


# ==============================================================================
# Constants & Configuration (Public Immutable Gate DTOs)
# ==============================================================================
DEFAULT_N_CV_FOLDS: int = 5  # CV Fold 수 미제공 시 Student-t 예측구간 표준오차 계산에 사용하는 기본 Fold 수


@dataclass(frozen=True)
class MLValidityGate:
    """기계학습 기본 수렴 및 방향성 붕괴 차단을 위한 기초 유효성 게이트 DTO (Tier 1).

    Attributes:
        min_mda (float): 최소 허용 방향성 적중률 (기본값: 0.50, 무작위 동전 던지기 기준선).
        max_rmse_ratio (float): 타겟 표준편차(target_std) 대비 허용 최대 RMSE 배수 (기본값: 1.00).
    """
    min_mda: float = 0.50
    max_rmse_ratio: float = 1.00


@dataclass(frozen=True)
class FactorQualityGate:
    """예측 신호의 상대적 랭킹 단조성 및 시계열 일관성 검증 게이트 DTO (Tier 2).

    Attributes:
        min_rank_ic (float): 최소 허용 순위 정보 계수 (기본값: 0.00).
        min_icir (float): 최소 허용 팩터 정보 비율 (기본값: 0.30).
    """
    min_rank_ic: float = 0.00
    min_icir: float = 0.30


@dataclass(frozen=True)
class FinanceGate:
    """포지션 진입 시 위험조정수익성 및 극단 하방 자본 파산 차단을 위한 금융 성과 게이트 DTO (Tier 3).

    Attributes:
        min_sharpe (float): 최소 허용 연율화 샤프 지수 (기본값: 0.50).
        min_sortino (float): 최소 허용 연율화 소르티노 지수 (기본값: 0.70).
        max_mdd (float): 최대 허용 낙폭 비율 (기본값: 0.30, 즉 30%).
    """
    min_sharpe: float = 0.50
    min_sortino: float = 0.70
    max_mdd: float = 0.30


@dataclass(frozen=True)
class StatisticalGate:
    """Newey-West HAC 보정 단일 알파 신호의 통계적 유의성 검증 게이트 DTO (Tier 4).

    Attributes:
        min_factor_tstat (float): OOF·전구간 양측 HAC 검정 최소 허용 t-통계량
            (기본값: 1.96, 유의수준 α=0.05 기각역).
        min_holdout_factor_tstat (float): 2년 Holdout 단측 확인 검정 최소 허용 t-통계량
            (기본값: 1.32, 유의수준 α=0.10 단측 기각역).
    """
    # [설계 의도] OOF/전구간에서는 양측 α=0.05(1.96)로 가짜 알파를 엄격 차단하고,
    # 표본이 제한된 2년 Holdout 확인 검정에서는 단측 α=0.10(1.32) 임계치를 분리 적용함
    min_factor_tstat: float = 1.96
    min_holdout_factor_tstat: float = 1.32


@dataclass(frozen=True)
class Weights:
    """HPO 최적화 및 챔피언 선별을 위한 순수 신호 품질 중심의 2계층 가중치 DTO.

    Attributes:
        layer_1_ml (float): 기계학습 기본 방향성(MDA) 계층 가중치 (기본값: 0.30).
        layer_2_factor (float): 퀀트 팩터 신호 품질(Rank IC & ICIR) 계층 가중치 (기본값: 0.70).
    """
    layer_1_ml: float = 0.30
    layer_2_factor: float = 0.70

@dataclass(frozen=True)
class OverfitGate:
    """일반화 붕괴 및 과적합 통제를 위한 상대적 평가 게이트 DTO (Tier 5).

    Attributes:
        k_score_sigma (float): CV 표본오차 연동 점수 허용 하한 배수 (기본값: 2.132, Student-t df=4 95% 단측 임계치).
        base_gdr_mdd (float): 기준 MDD 최대 허용 악화율 (%, 기본값: 30.0).
        max_rir (float): CV 대비 Test RMSE 최대 허용 팽창 배수 (기본값: 1.25, 표본오차 5% 반영).
        min_dsr (float): HPO 다중 시도 편향 보정 최소 신뢰확률 (기본값: validation.DEFAULT_MIN_DSR_PROBABILITY=0.80).
        max_gdr_score (float): OOS 자연 감쇄율(Harvey et al. 2016 30~50%) 반영 최대 허용 열화율 (%, 기본값: 38.0).
        max_gdr_mdd (float): 하위 호환용 기본 악화율 (기본값: 30.0).
        max_score_lower_bound (Optional[float]): 명시적 정적 점수 하한 상한선 캡
            (기본값: None, 미지정 시 단일 GDR(Score) 열화율(max_gdr_score) 기준만 판정;
            명시 float 주입 시 하위 호환 정적 상한 캡 및 동적 신뢰 하한 병행 적용).
        max_pbo (float): CSCV 기반 최대 허용 백테스트 과적합 확률 (기본값: validation.DEFAULT_MAX_PBO=0.50).
    """

    k_score_sigma: float = 2.132
    base_gdr_mdd: float = 30.0
    max_rir: float = 1.25
    min_dsr: float = DEFAULT_MIN_DSR_PROBABILITY
    max_gdr_score: float = 38.0
    max_gdr_mdd: float = 30.0
    max_score_lower_bound: Optional[float] = None
    max_pbo: float = DEFAULT_MAX_PBO


# ==============================================================================
# Public API Functions
# ==============================================================================

def build_evaluation_gates(eval_config: EvaluationConfig) -> Dict[str, Any]:
    """EvaluationConfig 스키마를 5대 평가 게이트 DTO, 가중치 및 폴백 정책 딕셔너리로 변환합니다.

    단독 생성된 EvaluationConfig에서 overfit_gate.min_dsr 또는 overfit_gate.max_pbo가
    None으로 비어 있는 경우에도 SSOT 기본값(DEFAULT_MIN_DSR_PROBABILITY, DEFAULT_MAX_PBO)으로
    안전하게 폴백하여 일관된 게이트 객체를 구성합니다.

    Args:
        eval_config (EvaluationConfig): 모델 5대 평가 게이트, 가중치 및 폴백 정책 설정 스키마.

    Returns:
        Dict[str, Any]: ChampionModelSelector 및 평가 함수에 즉시 주입 가능한 설정 딕셔너리.
            - "ml_validity_gate" (MLValidityGate): Tier 1 기계학습 기초 유효성 게이트 DTO.
            - "factor_quality_gate" (FactorQualityGate): Tier 2 팩터 신호 품질 게이트 DTO.
            - "finance_gate" (FinanceGate): Tier 3 금융 성과 및 리스크 게이트 DTO.
            - "statistical_gate" (StatisticalGate): Tier 4 통계적 유의성 게이트 DTO.
            - "overfit_gate" (OverfitGate): Tier 5 일반화 과적합 게이트 DTO.
            - "weights" (Weights): 2계층 복합 스코어 가중치 DTO.
            - "allow_fallback" (bool): 전 후보 게이트 탈락 시 폴백 챔피언 선정 허용 여부.

    Raises:
        TypeError: eval_config가 EvaluationConfig 인스턴스가 아닌 경우 발생.
    """
    # 1. 입력 설정 스키마 타입 검증
    if not isinstance(eval_config, EvaluationConfig):
        raise TypeError(
            f"eval_config must be an EvaluationConfig instance, got {type(eval_config).__name__}."
        )

    # 2. 단독 EvaluationConfig의 미해석(None) 과적합 SSOT 임계치를 기본값으로 안전 폴백
    overfit_cfg = eval_config.overfit_gate
    resolved_min_dsr: float = (
        overfit_cfg.min_dsr
        if overfit_cfg.min_dsr is not None
        else DEFAULT_MIN_DSR_PROBABILITY
    )
    resolved_max_pbo: float = (
        overfit_cfg.max_pbo
        if overfit_cfg.max_pbo is not None
        else DEFAULT_MAX_PBO
    )

    # 3. 5대 평가 게이트 DTO, 2계층 가중치 및 챔피언 폴백 정책 조립 반환
    return {
        "ml_validity_gate": MLValidityGate(
            min_mda=eval_config.ml_validity_gate.min_mda,
            max_rmse_ratio=eval_config.ml_validity_gate.max_rmse_ratio,
        ),
        "factor_quality_gate": FactorQualityGate(
            min_rank_ic=eval_config.factor_quality_gate.min_rank_ic,
            min_icir=eval_config.factor_quality_gate.min_icir,
        ),
        "finance_gate": FinanceGate(
            min_sharpe=eval_config.finance_gate.min_sharpe,
            min_sortino=eval_config.finance_gate.min_sortino,
            max_mdd=eval_config.finance_gate.max_mdd,
        ),
        "statistical_gate": StatisticalGate(
            min_factor_tstat=eval_config.statistical_gate.min_factor_tstat,
            min_holdout_factor_tstat=eval_config.statistical_gate.min_holdout_factor_tstat,
        ),
        "overfit_gate": OverfitGate(
            k_score_sigma=overfit_cfg.k_score_sigma,
            base_gdr_mdd=overfit_cfg.base_gdr_mdd,
            max_rir=overfit_cfg.max_rir,
            min_dsr=resolved_min_dsr,
            max_gdr_score=overfit_cfg.max_gdr_score,
            max_gdr_mdd=overfit_cfg.max_gdr_mdd,
            max_score_lower_bound=overfit_cfg.max_score_lower_bound,
            max_pbo=resolved_max_pbo,
        ),
        "weights": Weights(
            layer_1_ml=eval_config.weights.layer_1_ml,
            layer_2_factor=eval_config.weights.layer_2_factor,
        ),
        "allow_fallback": bool(eval_config.champion_fallback.allow_fallback),
    }

def check_ml_validity_gate(
    metrics: Union[Dict[EvaluationMetric, float], Dict[str, float]],
    gate: MLValidityGate,
    target_std: float = 1.0,
) -> Tuple[bool, List[str]]:
    """머신러닝 기본 방향성 및 오차 발산 여부를 검증합니다 (Tier 1).

    Args:
        metrics: 모델의 산출 지표 딕셔너리.
        gate: ML 유효성 게이트 설정 DTO.
        target_std: 타겟 시계열 표준편차 (RMSE 상한 기준 분모).

    Returns:
        Tuple[bool, List[str]]: (전수 통과 여부, 위반 사유 목록).
    """
    # 1. 입력 지표 정규화 및 RMSE 허용 상한 산출
    clean_metrics: Dict[EvaluationMetric, float] = _standardize_metrics_map(metrics)
    violations: List[str] = []
    safe_std: float = target_std if (target_std > 0.0 and np.isfinite(target_std)) else 1.0
    max_allowable_rmse: float = safe_std * gate.max_rmse_ratio

    # 2. MDA 비유한(NaN/Inf) 선제 Fail-Closed 차단 및 방향성 하한 검증
    actual_mda = clean_metrics.get(EvaluationMetric.MDA, 0.0)
    if _is_non_finite(actual_mda):
        violations.append(f"MDA 비유한 값 ({actual_mda})")
    elif actual_mda < gate.min_mda:
        violations.append(f"MDA 미달 ({actual_mda:.4f} < {gate.min_mda:.4f})")

    # 3. RMSE 비유한(NaN/Inf) 선제 Fail-Closed 차단 및 타겟 분산 대비 발산 상한 검증
    actual_rmse = clean_metrics.get(EvaluationMetric.RMSE, float("inf"))
    if _is_non_finite(actual_rmse):
        violations.append(f"RMSE 비유한 값 ({actual_rmse})")
    elif actual_rmse > max_allowable_rmse:
        violations.append(f"RMSE 초과 ({actual_rmse:.4f} > {max_allowable_rmse:.4f})")

    return len(violations) == 0, violations


def check_factor_quality_gate(
    metrics: Union[Dict[EvaluationMetric, float], Dict[str, float]],
    gate: FactorQualityGate,
) -> Tuple[bool, List[str]]:
    """팩터 신호의 순위 단조성과 시계열 안정성을 검증합니다 (Tier 2).

    Args:
        metrics: 모델의 산출 지표 딕셔너리.
        gate: 팩터 품질 게이트 설정 DTO.

    Returns:
        Tuple[bool, List[str]]: (전수 통과 여부, 위반 사유 목록).
    """
    # 1. 입력 지표 정규화
    clean_metrics: Dict[EvaluationMetric, float] = _standardize_metrics_map(metrics)
    violations: List[str] = []

    # 2. Rank IC 비유한 값 Fail-Closed 차단 및 엄격 하한 검증
    actual_rank_ic = clean_metrics.get(EvaluationMetric.RANK_IC, -1.0)
    if _is_non_finite(actual_rank_ic):
        violations.append(f"Rank IC 비유한 값 ({actual_rank_ic})")
    elif actual_rank_ic <= gate.min_rank_ic:
        violations.append(f"Rank IC 미달 ({actual_rank_ic:.4f} <= {gate.min_rank_ic:.4f})")

    # 3. ICIR 비유한 값 Fail-Closed 차단 및 시계열 안정성 하한 검증
    actual_icir = clean_metrics.get(EvaluationMetric.ICIR, -999.0)
    if _is_non_finite(actual_icir):
        violations.append(f"ICIR 비유한 값 ({actual_icir})")
    elif actual_icir < gate.min_icir:
        violations.append(f"ICIR 미달 ({actual_icir:.4f} < {gate.min_icir:.4f})")

    return len(violations) == 0, violations


def check_finance_gate(
    metrics: Union[Dict[EvaluationMetric, float], Dict[str, float]],
    gate: FinanceGate,
) -> Tuple[bool, List[str]]:
    """신호 기반 단순 매매 집행 시의 금융 리스크 및 하방 위험을 검증합니다 (Tier 3).

    Args:
        metrics: 모델의 산출 지표 딕셔너리.
        gate: 금융 성과 게이트 설정 DTO.

    Returns:
        Tuple[bool, List[str]]: (전수 통과 여부, 위반 사유 목록).
    """
    # 1. 입력 지표 정규화
    clean_metrics: Dict[EvaluationMetric, float] = _standardize_metrics_map(metrics)
    violations: List[str] = []

    # 2. Signal Sharpe 비유한 값 Fail-Closed 차단 및 최소 기준 검증
    actual_sharpe = clean_metrics.get(EvaluationMetric.SIGNAL_SHARPE, -999.0)
    if _is_non_finite(actual_sharpe):
        violations.append(f"Signal Sharpe 비유한 값 ({actual_sharpe})")
    elif actual_sharpe < gate.min_sharpe:
        violations.append(f"Signal Sharpe 미달 ({actual_sharpe:.4f} < {gate.min_sharpe:.4f})")

    # 3. Sortino Ratio 비유한 값 Fail-Closed 차단 및 하방 위험조정수익 검증
    actual_sortino = clean_metrics.get(EvaluationMetric.SORTINO_RATIO, -999.0)
    if _is_non_finite(actual_sortino):
        violations.append(f"Sortino Ratio 비유한 값 ({actual_sortino})")
    elif actual_sortino < gate.min_sortino:
        violations.append(f"Sortino Ratio 미달 ({actual_sortino:.4f} < {gate.min_sortino:.4f})")

    # 4. MDD 비유한 값 Fail-Closed 차단 및 최대 허용 낙폭 상한 검증
    actual_mdd = clean_metrics.get(EvaluationMetric.MDD, 1.0)
    if _is_non_finite(actual_mdd):
        violations.append(f"MDD 비유한 값 ({actual_mdd})")
    elif actual_mdd > gate.max_mdd:
        violations.append(f"MDD 한도 초과 ({actual_mdd:.4f} > {gate.max_mdd:.4f})")

    return len(violations) == 0, violations


def check_statistical_gate(
    metrics: Union[Dict[EvaluationMetric, float], Dict[str, float]],
    gate: StatisticalGate,
    *,
    is_holdout: bool = False,
) -> Tuple[bool, List[str]]:
    """Newey-West HAC t-통계량을 통한 단일 신호 알파 유의성을 검증합니다 (Tier 4).

    Args:
        metrics (Union[Dict[EvaluationMetric, float], Dict[str, float]]): 모델의 산출 지표 딕셔너리.
        gate (StatisticalGate): 통계적 유의성 게이트 설정 DTO.
        is_holdout (bool): Holdout 단측 확인 검정 임계치(min_holdout_factor_tstat) 적용 여부.
            False이면 OOF/전구간 양측 임계치(min_factor_tstat)를 적용합니다. 기본값은 False.

    Returns:
        Tuple[bool, List[str]]: (통과 여부, 위반 사유 목록).
    """
    # 1. 입력 지표 키 정규화 및 평가 파티션 성격(Holdout 단측 vs 양측)에 따른 유효 임계치 결정
    clean_metrics: Dict[EvaluationMetric, float] = _standardize_metrics_map(metrics)
    violations: List[str] = []
    effective_threshold: float = (
        gate.min_holdout_factor_tstat if is_holdout else gate.min_factor_tstat
    )
    test_mode_label: str = "Holdout 단측" if is_holdout else "양측"

    # 2. Factor t-stat 비유한 값(NaN/±Inf) 우선 차단 후 유한 임계치 비교 수행
    actual_tstat: float = clean_metrics.get(EvaluationMetric.FACTOR_T_STAT, 0.0)
    if _is_non_finite(actual_tstat):
        violations.append(
            f"Factor t-stat 유의성 미달 [{test_mode_label}] (비유한 값: {actual_tstat})"
        )
    elif actual_tstat < effective_threshold:
        violations.append(
            f"Factor t-stat 유의성 미달 [{test_mode_label}] "
            f"({actual_tstat:.4f} < {effective_threshold:.4f})"
        )

    return len(violations) == 0, violations


def check_overfit_gate(
    cv_metrics: Dict[EvaluationMetric, float],
    test_metrics: Dict[EvaluationMetric, float],
    cv_score: float,
    test_score: float,
    gate: OverfitGate,
    dsr: float = 1.0,
    cv_target_std: Optional[float] = None,
    test_target_std: Optional[float] = None,
    cv_score_std: Optional[float] = None,
    pbo: Optional[float] = None,
    n_cv_folds: int = DEFAULT_N_CV_FOLDS,
) -> Tuple[bool, float, float, float, List[str]]:
    """CV 대비 Test의 일반화 열화 지표(GDR, RIR), 다중검정 보정 DSR 및 선택적 PBO를 검증합니다 (Tier 5).

    Args:
        cv_metrics (Dict[EvaluationMetric, float]): CV 검증 구간의 표준 평가 지표 딕셔너리.
        test_metrics (Dict[EvaluationMetric, float]): Holdout Test 구간의 표준 평가 지표 딕셔너리.
        cv_score (float): CV 구간의 복합 스코어.
        test_score (float): Holdout Test 구간의 복합 스코어.
        gate (OverfitGate): 일반화 과적합 통제 게이트 DTO.
        dsr (float): HPO 다중 시도 편향 보정 신뢰확률 (기본값: 1.0).
        cv_target_std (Optional[float]): CV 구간 타겟 표준편차 (레짐 변동성 보정 분모).
        test_target_std (Optional[float]): Test 구간 타겟 표준편차 (레짐 변동성 보정 분자).
        cv_score_std (Optional[float]): CV Fold 간 복합 스코어 표본 표준편차 (명시적 정적 캡 지정 시 동적 하한용).
        pbo (Optional[float]): CSCV 기반 백테스트 과적합 확률 (None일 경우 PBO 판정 생략).
        n_cv_folds (int): CV Fold 개수 (명시적 정적 캡 지정 시 Student-t 예측구간 표준오차 계산에 사용, 기본값: 5).

    Returns:
        Tuple[bool, float, float, float, List[str]]:
            (is_passed, gdr_score, gdr_mdd, rir, violations)
    """
    violations: List[str] = []
    has_valid_target_stds: bool = (
        cv_target_std is not None
        and test_target_std is not None
        and cv_target_std > 0.0
        and test_target_std > 0.0
        and bool(np.isfinite(cv_target_std))
        and bool(np.isfinite(test_target_std))
    )

    # 1. Score: 비유한 값 선제 Fail-Closed 차단 후 GDR(Score) 및 (명시 캡 시) 동적 신뢰 하한 판정
    if _is_non_finite(cv_score) or _is_non_finite(test_score):
        gdr_score: float = float("nan")
        violations.append(
            f"Score 비유한 값 (cv_score={cv_score}, test_score={test_score})"
        )
    else:
        gdr_score = (
            max(0.0, float((cv_score - test_score) / cv_score * 100.0))
            if cv_score > 1e-8
            else 0.0
        )

        # max_score_lower_bound 명시 시 하위 호환 정적 캡 + Student-t 예측구간 하한 검증 유지
        # None(기본값)일 때는 동적 캡이 GDR(Score)과 수리적으로 100% 중복되므로 단일 GDR 기준만 판정
        if (
            gate.max_score_lower_bound is not None
            and cv_score_std is not None
            and cv_score_std > 0.0
            and np.isfinite(cv_score_std)
        ):
            effective_folds: int = max(1, int(n_cv_folds))
            t_crit: float = gate.k_score_sigma
            score_se: float = cv_score_std * float(np.sqrt(1.0 + (1.0 / effective_folds)))
            raw_score_lower_bound: float = cv_score - (t_crit * score_se)
            score_lower_bound_cap: float = float(gate.max_score_lower_bound)
            score_lower_bound: float = min(raw_score_lower_bound, score_lower_bound_cap)
            if test_score < score_lower_bound:
                violations.append(
                    f"Score 동적 신뢰 하한 미달 ({test_score:.4f} < {score_lower_bound:.4f} "
                    f"[raw: {raw_score_lower_bound:.4f}, cap(explicit): {score_lower_bound_cap:.4f}])"
                )

        if gdr_score > gate.max_gdr_score:
            violations.append(
                f"GDR(Score) 열화 초과 ({gdr_score:.2f}% > {gate.max_gdr_score:.1f}%)"
            )

    # 2. GDR MDD: 비유한 차단 후 1차 변동성 선형 비례 레짐 보정 악화 한도 검증
    raw_cv_mdd: float = cv_metrics.get(EvaluationMetric.MDD, 0.0)
    raw_test_mdd: float = test_metrics.get(EvaluationMetric.MDD, 0.0)
    if _is_non_finite(raw_cv_mdd) or _is_non_finite(raw_test_mdd):
        gdr_mdd: float = float("nan")
        violations.append(
            f"MDD 비유한 값 (cv_mdd={raw_cv_mdd}, test_mdd={raw_test_mdd})"
        )
    else:
        cv_mdd: float = max(1e-8, float(raw_cv_mdd))
        test_mdd: float = float(raw_test_mdd)
        # CV MDD가 10% 미만인 초저위험 구간의 극소 분모 기저 왜곡을 방어하기 위해 분모 바닥선(0.10) 적용
        denominator_mdd: float = max(0.10, cv_mdd)
        gdr_mdd = max(0.0, float((test_mdd - cv_mdd) / denominator_mdd * 100.0))

        # MDD는 변동성에 1차 선형 비례하므로 제곱 과대 완화를 배제하고 1차 비율(test_std / cv_std) 적용
        regime_ratio: float = (
            max(1.0, float(test_target_std / cv_target_std))  # type: ignore[operator]
            if has_valid_target_stds
            else 1.0
        )
        effective_max_gdr_mdd: float = gate.base_gdr_mdd * regime_ratio

        # 절대 저위험 안전권(Test MDD <= 15.0%) 내 감점 면제 및 절대·상대 혼합형 게이트 적용
        if test_mdd > 0.15 and gdr_mdd > effective_max_gdr_mdd:
            violations.append(
                f"GDR(MDD) 악화 초과 (+{gdr_mdd:.2f}% > {effective_max_gdr_mdd:.1f}% "
                f"[레짐 보정 {regime_ratio:.2f}x])"
            )

    # 3. RIR: 타겟 표준편차 보정 잔차 팽창비 산출 및 비유한 값 Fail-Closed 차단
    raw_cv_rmse: float = cv_metrics.get(EvaluationMetric.RMSE, 1.0)
    raw_test_rmse: float = test_metrics.get(EvaluationMetric.RMSE, 1.0)
    if _is_non_finite(raw_cv_rmse) or _is_non_finite(raw_test_rmse):
        rir: float = float("nan")
        violations.append(
            f"RIR 비유한 값 (cv_rmse={raw_cv_rmse}, test_rmse={raw_test_rmse})"
        )
    else:
        cv_rmse: float = max(1e-8, float(raw_cv_rmse))
        test_rmse: float = float(raw_test_rmse)
        if has_valid_target_stds:
            cv_nrmse = cv_rmse / float(cv_target_std)  # type: ignore[arg-type]
            test_nrmse = test_rmse / float(test_target_std)  # type: ignore[arg-type]
            rir = float(test_nrmse / max(1e-8, cv_nrmse))
        else:
            rir = float(test_rmse / cv_rmse)

        if _is_non_finite(rir):
            violations.append(f"RIR 비유한 값 ({rir})")
        elif rir > gate.max_rir:
            violations.append(f"RIR(잔차팽창) 초과 ({rir:.3f} > {gate.max_rir:.2f})")

    # 4. DSR: 다중 시도 편향 보정 신뢰확률 비유한 값 차단 및 하한 검증
    if _is_non_finite(dsr):
        violations.append(f"DSR 비유한 값 ({dsr})")
    elif dsr < gate.min_dsr:
        violations.append(f"DSR 신뢰도 미달 ({dsr:.3f} < {gate.min_dsr:.2f})")

    # 5. PBO: CSCV 기반 백테스트 과적합 확률 검증 (선택적 주입 시에만 판정)
    if pbo is not None:
        if isinstance(pbo, (bool, np.bool_)) or not isinstance(
            pbo, (int, float, np.integer, np.floating)
        ):
            violations.append(f"PBO 비수치/오염 값 ({pbo!r}) - 과적합 판정 불가")
        else:
            pbo_value: float = float(pbo)
            if _is_non_finite(pbo_value):
                violations.append(f"PBO 비유한 값 ({pbo_value}) - 과적합 판정 불가")
            elif not (0.0 <= pbo_value <= 1.0):
                violations.append(
                    f"PBO 확률 범위 이탈 ({pbo_value:.3f} not in [0.0, 1.0])"
                )
            elif pbo_value > gate.max_pbo:
                violations.append(
                    f"PBO 과적합 초과 ({pbo_value:.3f} > {gate.max_pbo:.2f})"
                )

    is_passed: bool = len(violations) == 0
    return is_passed, gdr_score, gdr_mdd, rir, violations


def get_score_report(
    candidates_metrics: Union[Dict[str, Dict[Any, float]], pd.DataFrame],
    ml_gate: Optional[MLValidityGate] = None,
    factor_gate: Optional[FactorQualityGate] = None,
    finance_gate: Optional[FinanceGate] = None,
    stat_gate: Optional[StatisticalGate] = None,
    overfit_gate: Optional[OverfitGate] = None,
    cv_context: Optional[Dict[str, Dict[str, Any]]] = None,
    target_std: float = 1.0,
    is_holdout: bool = False,
) -> pd.DataFrame:
    """5대 도메인 게이트(ML, Factor, Finance, Statistical, Overfit) 단계별 감사 리포트를 생성합니다.

    Args:
        candidates_metrics (Union[Dict[str, Dict[Any, float]], pd.DataFrame]): 모델명을 키로 하는
            메트릭 맵 또는 모델별 지표 행렬 DataFrame.
        ml_gate (Optional[MLValidityGate]): ML 유효성 게이트 DTO (None일 경우 기본값 적용).
        factor_gate (Optional[FactorQualityGate]): 팩터 품질 게이트 DTO (None일 경우 기본값 적용).
        finance_gate (Optional[FinanceGate]): 금융 성과 게이트 DTO (None일 경우 기본값 적용).
        stat_gate (Optional[StatisticalGate]): 통계적 유의성 게이트 DTO (None일 경우 기본값 적용).
        overfit_gate (Optional[OverfitGate]): 과적합 게이트 DTO (None일 경우 기본값 적용).
        cv_context (Optional[Dict[str, Dict[str, Any]]]): CV 대비 Test 일반화 검증 컨텍스트.
        target_std (float): 타겟 시계열 표준편차.
        is_holdout (bool): Holdout 단측 확인 검정 통계 게이트 임계치 적용 여부 (기본값: False).

    Returns:
        pd.DataFrame: 모델명을 인덱스로 가지며 최종 판정 및 도메인별 통과 현황을 명시한 감사 리포트.
    """
    # 1. 미주입 도메인 게이트 DTO를 기본 인스턴스로 확정하고 후보 메트릭 맵을 표준화
    effective_ml_gate = ml_gate or MLValidityGate()
    effective_factor_gate = factor_gate or FactorQualityGate()
    effective_finance_gate = finance_gate or FinanceGate()
    effective_stat_gate = stat_gate or StatisticalGate()
    effective_overfit_gate = overfit_gate or OverfitGate()

    standardized_candidates = _standardize_candidates(candidates_metrics)
    audit_records: List[Dict[str, Any]] = []

    # 2. 후보별 5대 도메인 게이트 순차 감사 및 위반 사유 집계
    for model_name, metric_map in standardized_candidates.items():
        ml_pass, ml_v = check_ml_validity_gate(metric_map, effective_ml_gate, target_std=target_std)
        factor_pass, factor_v = check_factor_quality_gate(metric_map, effective_factor_gate)
        fin_pass, fin_v = check_finance_gate(metric_map, effective_finance_gate)
        stat_pass, stat_v = check_statistical_gate(
            metric_map,
            effective_stat_gate,
            is_holdout=is_holdout,
        )

        overfit_pass: bool = True
        overfit_v: List[str] = []
        if cv_context and model_name in cv_context:
            ctx = cv_context[model_name]
            overfit_pass, _, _, _, overfit_v = check_overfit_gate(
                cv_metrics=ctx["cv_metrics"],
                test_metrics=metric_map,
                cv_score=ctx["cv_score"],
                test_score=ctx["test_score"],
                gate=effective_overfit_gate,
                dsr=ctx.get("dsr", 1.0),
                cv_target_std=ctx.get("cv_target_std"),
                test_target_std=target_std,
                cv_score_std=ctx.get("cv_score_std"),
                pbo=ctx.get("pbo"),
                n_cv_folds=ctx.get("n_cv_folds") or DEFAULT_N_CV_FOLDS,
            )

        is_qualified = ml_pass and factor_pass and fin_pass and stat_pass and overfit_pass
        all_violations = ml_v + factor_v + fin_v + stat_v + overfit_v

        audit_records.append({
            "model_name": model_name,
            "final_verdict": "QUALIFIED" if is_qualified else "DISQUALIFIED",
            "ml_gate_pass": ml_pass,
            "factor_gate_pass": factor_pass,
            "finance_gate_pass": fin_pass,
            "stat_gate_pass": stat_pass,
            "overfit_gate_pass": overfit_pass,
            "key_violations": " | ".join(all_violations) if all_violations else "None",
        })

    return pd.DataFrame(audit_records).set_index("model_name")


# ==============================================================================
# Internal Helper Functions
# ==============================================================================

def _is_non_finite(value: float) -> bool:
    """수치 지표가 NaN 또는 ±Inf 등 비유한 값인지 판정합니다."""
    # IEEE-754 비교에서 NaN이 모든 부등식을 False로 평가해 게이트를 침묵 우회하는 결함을 선제 차단
    return bool(not np.isfinite(value))


def _standardize_metrics_map(
    raw_metrics: Union[Dict[EvaluationMetric, float], Dict[str, float]],
) -> Dict[EvaluationMetric, float]:
    """임의의 키 형식(str 또는 EvaluationMetric)을 갖는 메트릭 맵을 표준 Enum 키 딕셔너리로 정규화합니다."""
    # 문자열 소문자 변환 후 Enum 생성자를 호출하여 대소문자 차이로 인한 키 누락 방어
    standardized: Dict[EvaluationMetric, float] = {}
    for key, value in raw_metrics.items():
        if isinstance(key, EvaluationMetric):
            standardized[key] = float(value)
        elif isinstance(key, str):
            try:
                standardized[EvaluationMetric(key.lower())] = float(value)
            except ValueError:
                continue
    return standardized


def _standardize_candidates(
    candidates_metrics: Union[Dict[str, Dict[Any, float]], pd.DataFrame],
) -> Dict[str, Dict[EvaluationMetric, float]]:
    """입력 데이터 형식을 표준 다중 모델 메트릭 맵으로 변환합니다."""
    # 외부 입력 형식의 다양성을 수용하되 내부 감사 루프 진입 전 통일된 스키마로 방어적 변환
    if isinstance(candidates_metrics, pd.DataFrame):
        return {
            str(model_name): _standardize_metrics_map(row.to_dict())
            for model_name, row in candidates_metrics.iterrows()
        }
    elif isinstance(candidates_metrics, dict):
        return {
            str(model_name): _standardize_metrics_map(metric_dict)
            for model_name, metric_dict in candidates_metrics.items()
        }
    else:
        raise TypeError(f"지원하지 않는 입력 형식입니다: {type(candidates_metrics)}")