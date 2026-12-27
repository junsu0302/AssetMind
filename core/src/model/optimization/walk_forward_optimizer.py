"""
[모듈 목적 및 상세 설명]
단일 회귀 모델 클래스 대상 Expanding Walk-Forward 교차검증 기반 Optuna HPO 집행,
시계열 순 OOF 예측 수집 및 Full Refit 이전 사후 과적합 자동 선별·안정화 파이프라인
(Study 전체 CSCV PBO 감사 -> 과적합 시 보수적 탐색 공간 1회 Auto-Retry ->
Top-K 후보 OOF DSR + Purged Block Bootstrap 검증 -> 전원 탈락 시 탐색 공간 내
강정규화 안전 기준선 또는 Default K=1 안전 폴백 및 Double Jeopardy 제거)을
통합 오케스트레이션하는 최적화 모듈입니다.

[전체 데이터 흐름 설명 (Input -> Output)]
1. Input: 학습 피처(`X_train`), 타깃(`y_train`), 모델 클래스(`model_class`), 탐색 공간(`search_space`),
   분할기(`splitter`) 및 선택적 통합 설정(`ModelConfig`).
2. Default Baseline CV (`_evaluate_cv_folds`): 기본 파라미터로 Walk-Forward CV를 수행해
   비교 기준 점수, 10대 지표, 기준 OOF 예측(`default_oof`) 및 정렬 타깃(`y_oof`)을 확보.
3. Optuna HPO Loop (`_run_hpo_study` -> `_create_objective` -> `study.optimize`):
   Fold별 RIR·MDD·t-stat·NRMSE 4대 소프트 페널티를 반영해 탐색하고, 완료 Trial의
   OOF 예측 배열과 OOF `signal_sharpe`를 스레드 안전 로컬 저장소에 수집(`study` DB 비대화 방지).
4. Post-HPO Selection & Auto-Retry (`_select_verified_candidate`):
   - Step A: 1차 Study 전체 완료 Trial OOF 행렬로 `evaluate_cscv_pbo_overfit` 실행.
   - Auto-Retry: 1차 PBO 과적합 감지 시 보수적 탐색 공간(`build_conservative_search_space`)으로
     1회 재탐색을 수행해 Step A(PBO) -> Step B(Top-K DSR + Purged OOB) 통과 후보를
     `auto_retry_trial`로 채택.
   - Step B: 상위 Top-K 완료 Trial에 대해 고정 $K_{\text{total}}$ OOF DSR 및 사전 캐싱된
     Purged Block Bootstrap 강건성 검증을 순차 적용해 최초 비과적합 후보 채택.
   - Step C: 전원 탈락 또는 과적합 미해소 시 탐색 공간 내 강정규화 안전 기준선
     (`regularized_baseline`, 빈 탐색 공간 시 `default_baseline`)으로 폴백하고
     `SingleOptimizationResult.pbo = None`으로 설정해 Holdout 이중 탈락(Double Jeopardy)을 차단.
5. Detailed CV & Full Refit (`_evaluate_cv_folds_detailed` -> Full Refit):
   확정된 단일 파라미터로 1회만 Detailed CV 및 전체 학습셋 최종 Refit을 수행해
   `SingleOptimizationResult` 불변 DTO를 반환.
"""

from dataclasses import dataclass
import logging
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import optuna
from optuna.pruners import MedianPruner, NopPruner
from optuna.samplers import TPESampler
import pandas as pd
from scipy import stats

from src.config.schemas.model import ModelConfig
from src.dataset.block_bootstrap import (
    DEFAULT_RANDOM_STATE,
    MIN_BLOCK_SIZE,
    SUPPORTED_BOOTSTRAP_METHODS,
)
from src.dataset.walk_forward_splitter import (
    DEFAULT_FORECAST_HORIZON,
    WalkForwardSplitter,
)
from src.model.core.base.abstract_regressor import AbstractRegressor
from src.model.evaluation import metrics
from src.model.evaluation.composite_score import compute_layer_scores
from src.model.evaluation.criteria import Weights
from src.model.evaluation.model_evaluator import ModelEvaluator
from src.model.evaluation.schema import EvaluationMetric
from src.model.optimization.overfit import (
    ANNUAL_TRADING_DAYS,
    DEFAULT_MAX_PBO,
    DEFAULT_N_SUBBLOCKS,
    DEFAULT_PBO_DEDUPLICATE_TOL,
    DEFAULT_WARNING_PBO,
    MAX_SUBBLOCKS,
    MIN_PBO_TRIALS,
    MIN_PHASE_OBSERVATIONS,
    MIN_SUBBLOCKS,
    OverfitValidator,
)
from src.model.optimization.search_space import (
    build_conservative_search_space,
    get_regularized_baseline_params,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [모듈 로거 및 설정 해석 센티널]
logger: logging.Logger = logging.getLogger(__name__)  # 모듈 레벨 구조화 로거 인스턴스
_UNSET: Any = object()  # 명시 인자 미전달과 None 전달을 구분하는 내부 센티널 객체

# [Post-HPO 최종 후보 선별 출처 식별자]
SELECTION_SOURCE_BEST_TRIAL: str = "best_trial"  # HPO 1위 Trial이 사후 과적합 검증을 통과해 채택된 상태
SELECTION_SOURCE_FALLBACK_TRIAL: str = "fallback_trial"  # HPO 차순위 Top-K Trial이 사후 과적합 검증을 통과해 채택된 상태
SELECTION_SOURCE_AUTO_RETRY_TRIAL: str = "auto_retry_trial"  # 1차 PBO 과적합 감지 후 보수적 탐색 공간 1회 재탐색에서 통과·채택된 상태
SELECTION_SOURCE_REGULARIZED_BASELINE: str = "regularized_baseline"  # HPO 과적합·전원 탈락 시 탐색 공간 내 강정규화 안전 기준선으로 폴백된 상태
SELECTION_SOURCE_DEFAULT_BASELINE: str = "default_baseline"  # 빈 탐색 공간 또는 유효 Trial 부재로 기본 모델로 안전 폴백된 상태

# [소프트 페널티 및 Post-HPO Auto-Retry SSOT 기본 상수]
DEFAULT_TSTAT_THRESHOLD: float = 1.32  # Holdout Tier 4 통계 게이트 연동 팩터 t-통계량 페널티 기본 기준치
DEFAULT_NRMSE_THRESHOLD: float = 1.00  # ML 유효성 게이트 연동 검증 NRMSE 페널티 개시 기본 임계치
DEFAULT_NRMSE_WEIGHT: float = 0.50  # 검증 NRMSE 초과분 소프트 페널티 기본 가중치
DEFAULT_ENABLE_PBO_AUTO_RETRY: bool = True  # 1차 PBO 과적합 감지 시 보수적 탐색 공간 1회 자동 재탐색 기본 활성화 여부
DEFAULT_RETRY_N_TRIALS_RATIO: float = 0.5  # 1차 n_trials 대비 Auto-Retry 탐색 예산 기본 비율
MIN_RETRY_TRIALS: int = 10  # Auto-Retry 최소 보장 Trial 수(1차 n_trials < 10이면 1차 n_trials 유지)

# [Purged Inner Validation 조기 종료 분할 설정]
MIN_INNER_VAL_SAMPLES: int = 20  # Inner Validation 조기 종료 손실 추정 안정성을 위한 최소 검증 행 수
MIN_INNER_TRAIN_SAMPLES: int = 20  # Inner Validation·Purged Gap 차감 후 최소 보장 학습 행 수


# ==============================================================================
# Public API Functions
# ==============================================================================
def compute_decay_sample_weights(
    n_samples: int,
    half_life_days: float,
) -> np.ndarray:
    """지수 반감기(half_life_days)에 따라 최신 관측치 가중치를 평균 1.0으로 정규화해 생성합니다.

    최신 시점(``n_samples - 1``)을 기준 가중치 ``1.0``으로 두고 과거 관측치에
    ``2 ** ((t - (n_samples - 1)) / half_life_days)`` 비율의 지수 감쇠를 적용한 뒤,
    전체 평균이 ``1.0``이 되도록 정규화해 손실 함수 스케일 왜곡을 방지합니다.

    Args:
        n_samples (int): 학습 관측치 개수(``>= 1``).
        half_life_days (float): 가중치가 절반으로 감소하는 반감기 영업일 수(``> 0.0``).

    Returns:
        np.ndarray: 길이 ``n_samples``, 평균 ``1.0``인 1차원 ``float64`` 샘플 가중치 배열.

    Raises:
        ValueError: ``n_samples``가 1 미만 정수이거나 ``half_life_days``가 양의 유한 실수가 아닌 경우.
    """
    # 1. 관측치 개수(>= 1)와 반감기(> 0.0 유한 실수, OverflowError 포함) 경계값 선제 검증
    if (
        isinstance(n_samples, (bool, np.bool_))
        or not isinstance(n_samples, (int, np.integer))
        or int(n_samples) < 1
    ):
        raise ValueError(
            f"n_samples must be an integer >= 1, got {n_samples!r}."
        )
    if isinstance(half_life_days, (bool, np.bool_)) or not isinstance(
        half_life_days, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"half_life_days must be a positive finite float, got {half_life_days!r}."
        )
    try:
        resolved_half_life: float = float(half_life_days)
    except OverflowError as exc:
        raise ValueError(
            f"half_life_days must be a positive finite float, got {half_life_days!r}."
        ) from exc
    if not np.isfinite(resolved_half_life) or resolved_half_life <= 0.0:
        raise ValueError(
            f"half_life_days must be a positive finite float, got {half_life_days!r}."
        )

    # 2. 최신 시점(n_samples - 1)을 1.0 기준으로 과거 관측치에 지수 감쇠 가중치 부여
    #    time_offsets / half_life_days를 선행 계산해 극소 양의 반감기(예: 1e-310)에서도 inf * 0.0 = NaN 차단
    sample_count: int = int(n_samples)
    time_offsets: np.ndarray = np.arange(sample_count, dtype=np.float64) - float(
        sample_count - 1
    )
    raw_weights: np.ndarray = np.exp(
        np.log(2.0) * (time_offsets / resolved_half_life)
    )

    # 3. 전체 평균이 1.0이 되도록 정규화해 손실 함수 스케일 왜곡 방지
    return raw_weights / float(np.mean(raw_weights))


@dataclass(frozen=True)
class SingleOptimizationResult:
    """단일 모델 시계열 HPO 최적화 결과 및 사후 과적합 감사 메타데이터를 캡슐화한 불변 DTO.

    Attributes:
        model_name (str): 최적화된 모델 식별 명칭.
        best_params (Dict[str, Any]): 사후 과적합 검증을 거쳐 최종 채택된 하이퍼파라미터 맵.
        best_score (float): 최종 채택 모델의 Walk-Forward CV 복합 점수.
        default_score (float): Default 베이스라인 모델의 Walk-Forward CV 복합 점수.
        best_model (AbstractRegressor): 전체 학습 데이터로 최종 Refit 완료된 모델 인스턴스.
        study (optuna.Study): 전체 탐색 이력이 기록된 Optuna Study 객체.
        default_metrics (Dict[EvaluationMetric, float]): Default 베이스라인의 CV 평균 10대 지표.
        tuned_metrics (Dict[EvaluationMetric, float]): 최종 채택 모델의 CV 평균 10대 지표.
        trial_history_df (pd.DataFrame): 완료된 Trial 이력의 내림차순 랭킹 데이터프레임.
        boundary_audit_dataframe (pd.DataFrame): 탐색 공간 경계선 도달 파라미터 감사표.
        has_boundary_hits (bool): 탐색 공간 경계선 도달 파라미터 존재 여부.
        elapsed_seconds (float): Optuna 탐색 및 사후 선별 소요 시간(초).
        fold_stability_df (pd.DataFrame): Fold별 복합·계층 점수 안정성 및 DSR 감사표.
        dsr (float): 최종 채택 모델의 OOF Deflated Sharpe Ratio 확률.
        oof_predictions (Optional[pd.Series]): 최종 채택 모델의 시계열 순 OOF 예측 시리즈.
        y_oof (Optional[pd.Series]): OOF 예측과 정렬된 실현 타깃 시계열.
        pbo (Optional[float]): 채택 Study CSCV 기반 과적합 확률(PBO). 미실행 또는 베이스라인 폴백(K=1) 시 None.
        dsr_report (Optional[Dict[str, Any]]): 최종 채택 모델의 OOF DSR 상세 감사 딕셔너리.
        bootstrap_report (Optional[Dict[str, Any]]): 최종 채택 모델의 Purged Block Bootstrap 감사 딕셔너리.
        pbo_report (Optional[Dict[str, Any]]): Study 전체 CSCV PBO 상세 감사 딕셔너리(폴백 시에도 진단 이력 보존).
        selection_source (str): 최종 채택 출처("best_trial", "fallback_trial", "auto_retry_trial",
            "regularized_baseline", "default_baseline").
        selected_trial_number (Optional[int]): 채택된 Optuna Trial 번호(베이스라인 폴백 시 None).
        raw_cv_score (Optional[float]): 소프트 페널티 및 하방 변동성 차감 전 최종 채택 모델의 순수 평균 Fold 복합 점수.
        cv_target_std (Optional[float]): OOF 타깃 시계열(`y_oof`) 표본 표준편차(퇴화 시 `target_std` 폴백).
    """

    model_name: str
    best_params: Dict[str, Any]
    best_score: float
    default_score: float
    best_model: AbstractRegressor
    study: optuna.Study
    default_metrics: Dict[EvaluationMetric, float]
    tuned_metrics: Dict[EvaluationMetric, float]
    trial_history_df: pd.DataFrame
    boundary_audit_dataframe: pd.DataFrame
    has_boundary_hits: bool
    elapsed_seconds: float
    fold_stability_df: pd.DataFrame
    dsr: float
    oof_predictions: Optional[pd.Series] = None
    y_oof: Optional[pd.Series] = None
    pbo: Optional[float] = None
    dsr_report: Optional[Dict[str, Any]] = None
    bootstrap_report: Optional[Dict[str, Any]] = None
    pbo_report: Optional[Dict[str, Any]] = None
    selection_source: str = SELECTION_SOURCE_BEST_TRIAL
    selected_trial_number: Optional[int] = None
    raw_cv_score: Optional[float] = None
    cv_target_std: Optional[float] = None

    @property
    def trials_executed(self) -> int:
        """유효 완료된 총 Trial 횟수를 단일 속성으로 사출하여 MLOps 로깅과의 결합도를 완화합니다."""
        # 1. Optuna Study 내 결측이 아닌 점수가 기록된 Trial 개수를 집계해 반환
        return len([t for t in self.study.trials if t.value is not None])

    @property
    def total_search_time_seconds(self) -> float:
        """레거시 MLOps 트래커 호환을 위한 총 탐색 소요 시간(초) 프로퍼티입니다."""
        # 1. elapsed_seconds 필드를 그대로 위임 반환
        return self.elapsed_seconds


class WalkForwardOptimizer:
    """단일 회귀 모델 클래스 대상 Expanding Walk-Forward HPO 및 Post-HPO 과적합 선별 집행 엔진.

    Attributes:
        model_class (Type[AbstractRegressor]): 최적화 대상 회귀 모델 클래스.
        search_space (Dict[str, Dict[str, Any]]): 선언적 하이퍼파라미터 탐색 공간 명세.
        splitter (WalkForwardSplitter): Expanding Window 시계열 교차검증 분할기.
        weights (Weights): 2계층(ML, Factor) 복합 스코어링 가중치 DTO.
        evaluator (ModelEvaluator): 10대 지표 산출 전담 평가 엔진.
        model_name (str): 모델 식별 명칭.
        model_config (ModelConfig): SSOT 기준이 해소된 모델 통합 설정 객체.
        overfit_validator (OverfitValidator): Post-HPO PBO·DSR·Purged Bootstrap 무상태 검증 파사드.
    """

    def __init__(
        self,
        model_class: Type[AbstractRegressor],
        search_space: Dict[str, Dict[str, Any]],
        splitter: Optional[WalkForwardSplitter] = None,
        weights: Optional[Weights] = None,
        evaluator: Optional[ModelEvaluator] = None,
        model_name: Optional[str] = None,
        n_trials: int = _UNSET,
        patience: Optional[int] = _UNSET,
        random_state: int = _UNSET,
        timeout: Optional[float] = None,
        n_jobs: int = _UNSET,
        robustness_penalty_lambda: float = _UNSET,
        pruning: bool = _UNSET,
        progress_prefix: Optional[str] = None,
        model_config: Optional[ModelConfig] = None,
        half_life_days: float = _UNSET,
        rir_threshold: float = _UNSET,
        rir_weight: float = _UNSET,
        mdd_threshold: float = _UNSET,
        mdd_weight: float = _UNSET,
        tstat_threshold: float = _UNSET,
        tstat_weight: float = _UNSET,
        max_total_penalty: float = _UNSET,
        min_dsr_probability: float = _UNSET,
        max_pbo: float = _UNSET,
        warning_pbo: float = _UNSET,
        pbo_n_subblocks: int = _UNSET,
        bootstrap_block_size: int = _UNSET,
        post_hpo_n_bootstraps: int = _UNSET,
        bootstrap_method: str = _UNSET,
        ci_alpha: float = _UNSET,
        min_oob_ci_lower: float = _UNSET,
        max_oob_loss_ratio: float = _UNSET,
        top_k_candidates: int = _UNSET,
        fallback_to_default: bool = _UNSET,
        nrmse_threshold: float = _UNSET,
        nrmse_weight: float = _UNSET,
        enable_pbo_auto_retry: bool = _UNSET,
        retry_n_trials_ratio: float = _UNSET,
    ) -> None:
        """WalkForwardOptimizer 인스턴스를 초기화합니다.

        명시적 인자가 주어지면 최우선 적용하고, 생략된 항목은 `model_config` 또는
        기본 `ModelConfig()`(SSOT)에서 일관 상속합니다.

        Args:
            model_class (Type[AbstractRegressor]): 최적화할 모델 클래스 생성자.
            search_space (Dict[str, Dict[str, Any]]): 모델별 파라미터 탐색 공간 명세.
            splitter (Optional[WalkForwardSplitter]): Expanding Window 시계열 교차검증 분할기.
                `None`이면 `model_config.optimization.cv`에서 자동 생성합니다.
            weights (Optional[Weights]): 2계층(ML, Factor) 복합 스코어링 가중치 DTO.
            evaluator (Optional[ModelEvaluator]): 10대 지표 전담 산출 평가 엔진.
            model_name (Optional[str]): 모델 식별 명칭(`None` 시 클래스명 자동 추론).
            n_trials (int): Optuna 최대 탐색 Trial 수. 기본값은 `ModelConfig` 또는 50.
            patience (Optional[int]): Optuna 조기 종료 기준 연속 미개선 Trial 수.
                `None` 또는 `0`이면 비활성화됩니다.
            random_state (int): 난수 시드값. 기본값은 `ModelConfig` 또는 42.
            timeout (Optional[float]): 최적화 최대 허용 시간(초, `None` 또는 `> 0.0`). 기본값은 `None`.
            n_jobs (int): Optuna 병렬 실행 워커 수. 기본값은 `ModelConfig` 또는 1.
            robustness_penalty_lambda (float): Fold 하방 변동성 페널티 계수.
            pruning (bool): Optuna 중간 가지치기(MedianPruner) 사용 여부.
            progress_prefix (Optional[str]): 실시간 콘솔 진행 표시 접두사.
            model_config (Optional[ModelConfig]): HPO·소프트 페널티·과적합 검증 SSOT 통합 설정.
            half_life_days (float): 지수 시간 감쇠 샘플 가중치 반감기(영업일, `> 0.0`).
            rir_threshold (float): 잔차 팽창비(RIR) 소프트 페널티 개시 임계치(기본 1.25).
            rir_weight (float): RIR 초과분 소프트 페널티 가중치.
            mdd_threshold (float): 최대 낙폭(MDD) 소프트 페널티 개시 임계치(기본 0.30).
            mdd_weight (float): MDD 초과분 소프트 페널티 가중치.
            tstat_threshold (float): 팩터 t-통계량 미달 소프트 페널티 기준치(기본 1.32, `>= 0.0`, `0.0` 시 페널티 면제).
            tstat_weight (float): 팩터 t-통계량 미달 소프트 페널티 가중치.
            max_total_penalty (float): 누적 소프트 페널티 최대 차감 상한.
            min_dsr_probability (float): Post-HPO OOF DSR 비과적합 최소 확률 임계치.
            max_pbo (float): Post-HPO Study CSCV PBO 과적합 확정 상한 임계치.
            warning_pbo (float): Post-HPO Study CSCV PBO 경고 로그 발령 임계치.
            pbo_n_subblocks (int): CSCV 대칭 분할 서브블록 수(4~16 짝수, 기본 6).
            bootstrap_block_size (int): Purged 블록 부트스트랩 블록 길이(영업일).
            post_hpo_n_bootstraps (int): Post-HPO 정밀 검증용 부트스트랩 분할 횟수.
            bootstrap_method (str): 블록 부트스트랩 방식(`"mbb"` 또는 `"cbb"`).
            ci_alpha (float): Purged OOB 하위 신뢰구간 유의수준.
            min_oob_ci_lower (float): Purged OOB 하위 신뢰구간 최소 허용 하한선.
            max_oob_loss_ratio (float): Default 기준선 대비 Purged OOB 허용 최대 열위 비율.
            top_k_candidates (int): Post-HPO 사후 검증 대상 상위 완료 Trial 수.
            fallback_to_default (bool): PBO 과적합 또는 Top-K 전원 탈락 시 안전 기준선 폴백 허용 여부.
            nrmse_threshold (float): 검증 Fold 평균 NRMSE 소프트 페널티 개시 임계치(기본 1.00, `> 0.0`).
            nrmse_weight (float): 검증 NRMSE 초과분 소프트 페널티 가중치(기본 0.50, `>= 0.0`).
            enable_pbo_auto_retry (bool): 1차 Study PBO 과적합 감지 시 보수적 공간 1회 자동 재탐색 여부(기본 True).
            retry_n_trials_ratio (float): 1차 `n_trials` 대비 Auto-Retry 예산 비율(기본 0.5, `(0.0, 1.0]`).

        Raises:
            TypeError: `model_config`가 `ModelConfig` 인스턴스나 `None`이 아닌 경우.
            ValueError: `splitter`와 `model_config`가 모두 누락되었거나 핵심 수치 제약이 위배된 경우.
        """
        # 1. ModelConfig 타입 검증 및 SSOT 기본 설정 해석
        if model_config is not None and not isinstance(model_config, ModelConfig):
            raise TypeError(
                f"model_config must be a ModelConfig instance or None, got {type(model_config).__name__}."
            )
        if splitter is None and model_config is None:
            raise ValueError(
                "WalkForwardOptimizer requires either an explicit splitter or model_config."
            )

        has_explicit_config: bool = model_config is not None
        resolved_config: ModelConfig = (
            model_config if model_config is not None else ModelConfig()
        )
        cv_cfg = resolved_config.optimization.cv
        hpo_cfg = resolved_config.optimization.hpo
        penalty_cfg = resolved_config.optimization.soft_penalty
        eval_weights_cfg = resolved_config.evaluation.weights
        val_cfg = resolved_config.validation

        # 2. 모델 클래스, 탐색 공간, 분할기, 가중치 및 평가 엔진 의존성 바인딩
        self.model_config: ModelConfig = resolved_config
        self.model_class: Type[AbstractRegressor] = model_class
        self.search_space: Dict[str, Dict[str, Any]] = search_space
        self.splitter: WalkForwardSplitter = splitter or WalkForwardSplitter(
            n_splits=cv_cfg.n_splits,
            forecast_horizon=cv_cfg.forecast_horizon,
            min_train_ratio=cv_cfg.min_train_ratio,
        )
        self.weights: Weights = weights or Weights(
            layer_1_ml=eval_weights_cfg.layer_1_ml,
            layer_2_factor=eval_weights_cfg.layer_2_factor,
        )
        self.evaluator: ModelEvaluator = evaluator or ModelEvaluator(
            weights=self.weights,
            holding_period=max(
                1,
                int(
                    getattr(
                        self.splitter,
                        "forecast_horizon",
                        DEFAULT_FORECAST_HORIZON,
                    )
                ),
            ),
        )
        self.model_name: str = model_name or getattr(
            model_class, "model_name", model_class.__name__
        )

        # 3. HPO 탐색 제어 파라미터 해석 (명시 인자 > ModelConfig > SSOT 기본값)
        raw_n_trials: Any = _resolve_param(n_trials, hpo_cfg.n_trials)
        raw_patience: Any = (
            patience if patience is not _UNSET else hpo_cfg.patience
        )
        config_seed: int = (
            hpo_cfg.random_state
            if hpo_cfg.random_state is not None
            else DEFAULT_RANDOM_STATE
        )
        raw_random_state: Any = _resolve_param(random_state, config_seed)
        raw_n_jobs: Any = _resolve_param(n_jobs, hpo_cfg.n_jobs)
        raw_pruning: Any = _resolve_param(pruning, hpo_cfg.pruning)
        raw_half_life_days: Any = _resolve_param(
            half_life_days, hpo_cfg.half_life_days
        )

        # 4. 소프트 페널티 파라미터 SSOT 해석 (RIR·MDD·t-stat·NRMSE 4대 게이트 연동)
        raw_robustness_lambda: Any = _resolve_param(
            robustness_penalty_lambda,
            penalty_cfg.robustness_penalty_lambda,
        )
        raw_rir_threshold: Any = _resolve_param(
            rir_threshold,
            penalty_cfg.rir_threshold
            if penalty_cfg.rir_threshold is not None
            else resolved_config.evaluation.overfit_gate.max_rir,
        )
        raw_rir_weight: Any = _resolve_param(rir_weight, penalty_cfg.rir_weight)
        raw_mdd_threshold: Any = _resolve_param(
            mdd_threshold,
            penalty_cfg.mdd_threshold
            if penalty_cfg.mdd_threshold is not None
            else resolved_config.evaluation.finance_gate.max_mdd,
        )
        raw_mdd_weight: Any = _resolve_param(mdd_weight, penalty_cfg.mdd_weight)

        config_tstat_threshold: Any = (
            DEFAULT_TSTAT_THRESHOLD
            if not has_explicit_config
            else (
                penalty_cfg.tstat_threshold
                if penalty_cfg.tstat_threshold is not None
                else getattr(
                    resolved_config.evaluation.statistical_gate,
                    "min_holdout_factor_tstat",
                    DEFAULT_TSTAT_THRESHOLD,
                )
            )
        )
        raw_tstat_threshold: Any = _resolve_param(
            tstat_threshold,
            config_tstat_threshold,
        )
        raw_tstat_weight: Any = _resolve_param(
            tstat_weight, penalty_cfg.tstat_weight
        )

        config_nrmse_threshold: Any = (
            DEFAULT_NRMSE_THRESHOLD
            if not has_explicit_config
            else getattr(penalty_cfg, "nrmse_threshold", None)
        )
        if config_nrmse_threshold is None:
            config_nrmse_threshold = getattr(
                resolved_config.evaluation.ml_validity_gate,
                "max_rmse_ratio",
                DEFAULT_NRMSE_THRESHOLD,
            )
        raw_nrmse_threshold: Any = _resolve_param(
            nrmse_threshold,
            config_nrmse_threshold,
        )
        raw_nrmse_weight: Any = _resolve_param(
            nrmse_weight,
            DEFAULT_NRMSE_WEIGHT
            if not has_explicit_config
            else getattr(penalty_cfg, "nrmse_weight", DEFAULT_NRMSE_WEIGHT),
        )
        raw_max_total_penalty: Any = _resolve_param(
            max_total_penalty, penalty_cfg.max_total_penalty
        )

        # 5. Post-HPO 과적합 검증 및 Auto-Retry 정책 파라미터 SSOT 해석 + PBO 경고 임계치 자동 정합
        raw_min_dsr: Any = _resolve_param(
            min_dsr_probability, val_cfg.dsr.min_probability
        )
        raw_max_pbo: Any = _resolve_param(max_pbo, val_cfg.pbo.max_pbo)
        raw_warning_pbo: Any = _resolve_param(
            warning_pbo, val_cfg.pbo.warning_pbo
        )
        if (
            warning_pbo is _UNSET
            and not isinstance(raw_max_pbo, bool)
            and isinstance(raw_max_pbo, (int, float))
            and np.isfinite(float(raw_max_pbo))
            and 0.0 < float(raw_max_pbo) < 1.0
            and float(raw_warning_pbo) >= float(raw_max_pbo)
        ):
            raw_warning_pbo = float(raw_max_pbo) * (
                DEFAULT_WARNING_PBO / DEFAULT_MAX_PBO
            )

        raw_pbo_n_subblocks: Any = _resolve_param(
            pbo_n_subblocks,
            DEFAULT_N_SUBBLOCKS
            if not has_explicit_config
            else val_cfg.pbo.n_subblocks,
        )
        raw_bootstrap_block_size: Any = _resolve_param(
            bootstrap_block_size, val_cfg.bootstrap.block_size
        )
        raw_post_hpo_n_bootstraps: Any = _resolve_param(
            post_hpo_n_bootstraps,
            val_cfg.bootstrap.post_hpo_n_bootstraps,
        )
        raw_bootstrap_method: Any = _resolve_param(
            bootstrap_method, val_cfg.bootstrap.method
        )
        raw_ci_alpha: Any = _resolve_param(ci_alpha, val_cfg.bootstrap.ci_alpha)
        raw_min_oob_ci_lower: Any = _resolve_param(
            min_oob_ci_lower, val_cfg.bootstrap.min_oob_ci_lower
        )
        raw_max_oob_loss_ratio: Any = _resolve_param(
            max_oob_loss_ratio, val_cfg.bootstrap.max_oob_loss_ratio
        )
        raw_top_k_candidates: Any = _resolve_param(
            top_k_candidates, val_cfg.post_hpo.top_k_candidates
        )
        raw_fallback_to_default: Any = _resolve_param(
            fallback_to_default, val_cfg.post_hpo.fallback_to_default
        )
        raw_enable_pbo_auto_retry: Any = _resolve_param(
            enable_pbo_auto_retry,
            DEFAULT_ENABLE_PBO_AUTO_RETRY
            if not has_explicit_config
            else getattr(
                val_cfg.post_hpo,
                "enable_pbo_auto_retry",
                DEFAULT_ENABLE_PBO_AUTO_RETRY,
            ),
        )
        raw_retry_n_trials_ratio: Any = _resolve_param(
            retry_n_trials_ratio,
            DEFAULT_RETRY_N_TRIALS_RATIO
            if not has_explicit_config
            else getattr(
                val_cfg.post_hpo,
                "retry_n_trials_ratio",
                DEFAULT_RETRY_N_TRIALS_RATIO,
            ),
        )

        # 6. HPO·소프트 페널티·DSR·PBO·Bootstrap·Auto-Retry 파라미터 일괄 Fail-Fast 검증 후 속성 바인딩
        normalized_bootstrap_method: str = _validate_init_params(
            n_trials=raw_n_trials,
            patience=raw_patience,
            random_state=raw_random_state,
            timeout=timeout,
            n_jobs=raw_n_jobs,
            half_life_days=raw_half_life_days,
            robustness_penalty_lambda=raw_robustness_lambda,
            rir_threshold=raw_rir_threshold,
            rir_weight=raw_rir_weight,
            mdd_threshold=raw_mdd_threshold,
            mdd_weight=raw_mdd_weight,
            tstat_threshold=raw_tstat_threshold,
            tstat_weight=raw_tstat_weight,
            nrmse_threshold=raw_nrmse_threshold,
            nrmse_weight=raw_nrmse_weight,
            max_total_penalty=raw_max_total_penalty,
            min_dsr_probability=raw_min_dsr,
            max_pbo=raw_max_pbo,
            warning_pbo=raw_warning_pbo,
            pbo_n_subblocks=raw_pbo_n_subblocks,
            bootstrap_block_size=raw_bootstrap_block_size,
            post_hpo_n_bootstraps=raw_post_hpo_n_bootstraps,
            bootstrap_method=raw_bootstrap_method,
            ci_alpha=raw_ci_alpha,
            min_oob_ci_lower=raw_min_oob_ci_lower,
            max_oob_loss_ratio=raw_max_oob_loss_ratio,
            top_k_candidates=raw_top_k_candidates,
            enable_pbo_auto_retry=raw_enable_pbo_auto_retry,
            retry_n_trials_ratio=raw_retry_n_trials_ratio,
        )

        self.n_trials: int = int(raw_n_trials)
        self.patience: Optional[int] = (
            int(raw_patience) if raw_patience is not None else None
        )
        self.random_state: int = int(raw_random_state)
        self.timeout: Optional[float] = (
            float(timeout) if timeout is not None else None
        )
        self.n_jobs: int = int(raw_n_jobs)
        self.pruning: bool = bool(raw_pruning)
        self.progress_prefix: Optional[str] = progress_prefix
        self.half_life_days: float = float(raw_half_life_days)
        self.robustness_penalty_lambda: float = float(raw_robustness_lambda)
        self.rir_threshold: float = float(raw_rir_threshold)
        self.rir_weight: float = float(raw_rir_weight)
        self.mdd_threshold: float = float(raw_mdd_threshold)
        self.mdd_weight: float = float(raw_mdd_weight)
        self.tstat_threshold: float = float(raw_tstat_threshold)
        self.tstat_weight: float = float(raw_tstat_weight)
        self.nrmse_threshold: float = float(raw_nrmse_threshold)
        self.nrmse_weight: float = float(raw_nrmse_weight)
        self.max_total_penalty: float = float(raw_max_total_penalty)
        self.top_k_candidates: int = int(raw_top_k_candidates)
        self.fallback_to_default: bool = bool(raw_fallback_to_default)
        self.enable_pbo_auto_retry: bool = bool(raw_enable_pbo_auto_retry)
        self.retry_n_trials_ratio: float = float(raw_retry_n_trials_ratio)

        # 7. 불변 무상태 과적합 검증 파사드(OverfitValidator) 생성 및 단일 진실 원천(SSOT) 바인딩
        effective_horizon: int = max(
            1,
            int(
                getattr(
                    self.splitter,
                    "forecast_horizon",
                    DEFAULT_FORECAST_HORIZON,
                )
            ),
        )
        self.overfit_validator: OverfitValidator = OverfitValidator(
            min_dsr_probability=float(raw_min_dsr),
            max_pbo=float(raw_max_pbo),
            warning_pbo=float(raw_warning_pbo),
            pbo_n_subblocks=int(raw_pbo_n_subblocks),
            block_size=int(raw_bootstrap_block_size),
            n_bootstraps=val_cfg.bootstrap.n_bootstraps,
            post_hpo_n_bootstraps=int(raw_post_hpo_n_bootstraps),
            bootstrap_method=normalized_bootstrap_method,
            ci_alpha=float(raw_ci_alpha),
            min_oob_ci_lower=float(raw_min_oob_ci_lower),
            max_oob_loss_ratio=float(raw_max_oob_loss_ratio),
            forecast_horizon=effective_horizon,
            metric_weights=self.weights,
            nrmse_weight=self.nrmse_weight,
            nrmse_threshold=self.nrmse_threshold,
            deduplicate_tol=DEFAULT_PBO_DEDUPLICATE_TOL,
            random_state=self.random_state,
        )

        self._optimization_start_time: float = 0.0
        self._current_best_score: Optional[float] = None

    @property
    def min_dsr_probability(self) -> float:
        """OverfitValidator SSOT에 바인딩된 최소 요구 DSR 확률 임계치를 반환합니다."""
        # 1. 이중 상태 분기(Silent Divergence) 방지를 위해 불변 파사드 속성 위임
        return self.overfit_validator.min_dsr_probability

    @property
    def max_pbo(self) -> float:
        """OverfitValidator SSOT에 바인딩된 최대 허용 PBO 확률 임계치를 반환합니다."""
        # 1. 불변 파사드 max_pbo 위임 반환
        return self.overfit_validator.max_pbo

    @property
    def warning_pbo(self) -> float:
        """OverfitValidator SSOT에 바인딩된 경고 발령 PBO 확률 임계치를 반환합니다."""
        # 1. 불변 파사드 warning_pbo 위임 반환
        return self.overfit_validator.warning_pbo

    @property
    def pbo_n_subblocks(self) -> int:
        """OverfitValidator SSOT에 바인딩된 CSCV 시계열 서브블록 개수를 반환합니다."""
        # 1. 불변 파사드 pbo_n_subblocks 위임 반환
        return self.overfit_validator.pbo_n_subblocks

    @property
    def bootstrap_block_size(self) -> int:
        """OverfitValidator SSOT에 바인딩된 Purged 블록 부트스트랩 블록 크기를 반환합니다."""
        # 1. 불변 파사드 block_size 위임 반환
        return self.overfit_validator.block_size

    @property
    def post_hpo_n_bootstraps(self) -> int:
        """OverfitValidator SSOT에 바인딩된 Post-HPO 부트스트랩 반복 횟수를 반환합니다."""
        # 1. 불변 파사드 post_hpo_n_bootstraps 위임 반환
        return self.overfit_validator.post_hpo_n_bootstraps

    @property
    def bootstrap_method(self) -> str:
        """OverfitValidator SSOT에 바인딩된 블록 부트스트랩 알고리즘 식별자를 반환합니다."""
        # 1. 불변 파사드 bootstrap_method 위임 반환
        return self.overfit_validator.bootstrap_method

    @property
    def ci_alpha(self) -> float:
        """OverfitValidator SSOT에 바인딩된 Purged OOB 하위 신뢰구간 유의수준을 반환합니다."""
        # 1. 불변 파사드 ci_alpha 위임 반환
        return self.overfit_validator.ci_alpha

    @property
    def min_oob_ci_lower(self) -> float:
        """OverfitValidator SSOT에 바인딩된 Purged OOB 신뢰구간 최소 하한을 반환합니다."""
        # 1. 불변 파사드 min_oob_ci_lower 위임 반환
        return self.overfit_validator.min_oob_ci_lower

    @property
    def max_oob_loss_ratio(self) -> float:
        """OverfitValidator SSOT에 바인딩된 기준선 대비 OOB 최대 허용 열위 비율을 반환합니다."""
        # 1. 불변 파사드 max_oob_loss_ratio 위임 반환
        return self.overfit_validator.max_oob_loss_ratio

    @classmethod
    def from_config(
        cls,
        model_class: Type[AbstractRegressor],
        search_space: Dict[str, Dict[str, Any]],
        model_config: ModelConfig,
        splitter: Optional[WalkForwardSplitter] = None,
        weights: Optional[Weights] = None,
        evaluator: Optional[ModelEvaluator] = None,
        model_name: Optional[str] = None,
        **overrides: Any,
    ) -> "WalkForwardOptimizer":
        """ModelConfig SSOT로부터 WalkForwardOptimizer 인스턴스를 일괄 구성합니다.

        Args:
            model_class (Type[AbstractRegressor]): 최적화할 회귀 모델 클래스.
            search_space (Dict[str, Dict[str, Any]]): 모델별 파라미터 탐색 공간 명세.
            model_config (ModelConfig): 검증 완료된 모델 도메인 통합 설정 스키마.
            splitter (Optional[WalkForwardSplitter]): 명시 분할기(`None`이면 `model_config.optimization.cv` 사용).
            weights (Optional[Weights]): 명시 가중치(`None`이면 `model_config.evaluation.weights` 사용).
            evaluator (Optional[ModelEvaluator]): 명시 평가 엔진.
            model_name (Optional[str]): 모델 식별 명칭.
            **overrides (Any): `__init__`에 전달해 `model_config` 값을 덮어쓸 선택 키워드 인자.

        Returns:
            WalkForwardOptimizer: `ModelConfig` 정책이 일관 바인딩된 최적화 엔진 인스턴스.

        Raises:
            TypeError: `model_config`가 `ModelConfig` 인스턴스가 아닌 경우.
        """
        # 1. ModelConfig 인스턴스 정합성 선제 검증
        if not isinstance(model_config, ModelConfig):
            raise TypeError(
                f"model_config must be a ModelConfig instance, got {type(model_config).__name__}."
            )

        # 2. 명시 인자 우선 규칙으로 WalkForwardOptimizer 생성 위임
        return cls(
            model_class=model_class,
            search_space=search_space,
            splitter=splitter,
            weights=weights,
            evaluator=evaluator,
            model_name=model_name,
            model_config=model_config,
            **overrides,
        )

    def optimize(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> SingleOptimizationResult:
        """Default 베이스라인 측정, Walk-Forward HPO, Post-HPO 3단계 과적합 선별 및 최종 Full Refit을 완결합니다.

        Args:
            X_train (pd.DataFrame): HPO 학습용 전체 피처 데이터프레임.
            y_train (pd.Series): HPO 학습용 전체 정답 타겟 시리즈.

        Returns:
            SingleOptimizationResult: 최종 확정 모델, OOF 예측 및 PBO·DSR·Bootstrap 감사 결과를 담은 불변 DTO.

        Raises:
            ValueError: 입력 데이터셋이 비어 있거나 결손된 경우 발생 (Fail-Fast).
        """
        # 1. 입력 데이터셋 무결성 검증 및 정규화용 타깃 표준편차(target_std) 1회 산출
        if X_train is None or y_train is None or X_train.empty or y_train.empty:
            raise ValueError(
                f"[{self.model_name}] 최적화 대상 데이터셋(X_train 또는 y_train)이 비어 있습니다."
            )

        start_time: float = time.perf_counter()
        self._optimization_start_time = start_time
        self._current_best_score = None

        finite_targets: np.ndarray = y_train.to_numpy(dtype=np.float64).flatten()
        finite_targets = finite_targets[np.isfinite(finite_targets)]
        target_std: float = (
            float(np.std(finite_targets, ddof=1)) if len(finite_targets) > 1 else 1.0
        )
        if target_std <= metrics.ZERO_VARIANCE_EPSILON or not np.isfinite(target_std):
            target_std = 1.0

        effective_horizon: int = max(
            1,
            int(getattr(self.splitter, "forecast_horizon", DEFAULT_FORECAST_HORIZON)),
        )

        # 2. Default 베이스라인 사전 Walk-Forward CV 평가 및 기준 OOF 예측·타깃 확보 (미튜닝 Default 동치성 유지)
        (
            default_score,
            default_metrics,
            default_oof_predictions,
            y_oof,
        ) = self._evaluate_cv_folds(
            model_params={},
            X_train=X_train,
            y_train=y_train,
            target_std=target_std,
            use_early_stopping=False,
        )
        self._current_best_score = default_score

        # 3. 1차 Optuna Study 실행 및 스레드 안전 Trial OOF·샤프 수집
        y_oof_values: np.ndarray = y_oof.to_numpy(dtype=np.float64)
        study, trial_oof_map, trial_sharpe_map = self._run_hpo_study(
            search_space=self.search_space,
            n_trials=self.n_trials,
            study_name=f"{self.model_name}_HPO",
            sampler_seed=self.random_state,
            X_train=X_train,
            y_train=y_train,
            target_std=target_std,
            y_oof_values=y_oof_values,
            forecast_horizon=effective_horizon,
            is_retry=False,
        )

        # 4. Full Refit 이전 Post-HPO 선별(PBO -> Auto-Retry -> Top-K DSR+Bootstrap -> 안전 기준선 폴백) 집행
        self._render_live_progress(stage_status="Post-HPO Overfit Audit")
        selection_outcome: Dict[str, Any] = self._select_verified_candidate(
            study=study,
            X_train=X_train,
            y_train=y_train,
            y_oof=y_oof,
            default_oof_predictions=default_oof_predictions,
            default_score=default_score,
            default_metrics=default_metrics,
            trial_oof_map=trial_oof_map,
            trial_sharpe_map=trial_sharpe_map,
            forecast_horizon=effective_horizon,
            target_std=target_std,
        )

        selected_study: optuna.Study = selection_outcome["selected_study"]
        selection_source: str = str(selection_outcome["selection_source"])
        selected_trial_number: Optional[int] = selection_outcome[
            "selected_trial_number"
        ]
        selected_params: Dict[str, Any] = dict(selection_outcome["selected_params"])
        best_score: float = float(selection_outcome["selected_score"])
        tuned_metrics: Dict[EvaluationMetric, float] = dict(
            selection_outcome["selected_metrics"]
        )
        selected_oof: Optional[pd.Series] = selection_outcome["selected_oof"]
        pbo_report: Optional[Dict[str, Any]] = selection_outcome["pbo_report"]
        dsr_report: Optional[Dict[str, Any]] = selection_outcome["dsr_report"]
        bootstrap_report: Optional[Dict[str, Any]] = selection_outcome[
            "bootstrap_report"
        ]

        elapsed_seconds: float = time.perf_counter() - start_time
        self._current_best_score = best_score
        self._render_live_progress(stage_status="Final Refit & Audit")

        # 5. 확정된 단일 파라미터로 1회만 Detailed CV 수행 후 최적 반복수를 주입해 Full Refit 완결
        is_default_fallback: bool = (
            selection_source == SELECTION_SOURCE_DEFAULT_BASELINE
        )
        best_params: Dict[str, Any] = (
            {} if is_default_fallback else selected_params.copy()
        )
        if not is_default_fallback:
            best_params["random_state"] = self.random_state

        _, _, best_fold_details, fold_best_iterations = self._evaluate_cv_folds_detailed(
            model_params=best_params,
            X_train=X_train,
            y_train=y_train,
            target_std=target_std,
            use_early_stopping=(not is_default_fallback) and bool(self.search_space),
        )

        refit_params: Dict[str, Any] = best_params.copy()
        refit_params.setdefault("random_state", self.random_state)
        if fold_best_iterations and not is_default_fallback:
            optimal_iters: int = max(
                1, int(np.round(np.mean(fold_best_iterations)))
            )
            iter_key: str = _resolve_iteration_param_key(
                model_class=self.model_class,
                model_name=self.model_name,
                refit_params=refit_params,
                search_space=self.search_space,
            )
            refit_params[iter_key] = optimal_iters
            best_params[iter_key] = optimal_iters

        # Full Refit 시에는 검증 세트가 없으므로 조기 종료 파라미터를 제거해 예외 방지
        refit_params.pop("early_stopping_rounds", None)
        best_params.pop("early_stopping_rounds", None)

        train_weights: np.ndarray = compute_decay_sample_weights(
            n_samples=len(X_train),
            half_life_days=self.half_life_days,
        )
        best_model: AbstractRegressor = self.model_class(**refit_params)
        best_model.fit(
            X_train=X_train,
            y_train=y_train,
            sample_weight=train_weights,
        )

        # Out-of-Sample 평가 시 표본 내 과적합 분산 왜곡을 차단하기 위해 OOF 예측 표준편차를 우선 동결 저장
        best_model.pred_std_ = _resolve_frozen_pred_std(
            selected_oof=selected_oof,
            best_model=best_model,
            X_train=X_train,
        )

        # 6. 경계선 감사표, Trial 이력, OOF DSR·PBO(베이스라인 폴백 시 Double Jeopardy 차단) 및 원시 CV 메타 조립 후 반환
        boundary_audit_df, has_hits = self._audit_boundaries(
            best_params=best_params,
            search_space=self.search_space,
        )
        trial_history_df: pd.DataFrame = self._build_trial_history_df(
            study=selected_study
        )
        dsr_val: float = (
            float(dsr_report["dsr_probability"])
            if dsr_report is not None
            else 1.0
        )
        is_baseline_fallback: bool = selection_source in (
            SELECTION_SOURCE_REGULARIZED_BASELINE,
            SELECTION_SOURCE_DEFAULT_BASELINE,
        )
        pbo_val: Optional[float] = (
            None
            if is_baseline_fallback
            else (float(pbo_report["pbo"]) if pbo_report is not None else None)
        )
        fold_stability_df: pd.DataFrame = self._build_fold_stability_df(
            fold_details=best_fold_details,
            dsr=dsr_val,
        )
        raw_cv_score: float = (
            float(
                np.mean(
                    [
                        float(detail["composite_score"])
                        for detail in best_fold_details
                    ]
                )
            )
            if best_fold_details
            else float(best_score)
        )
        y_oof_finite: np.ndarray = y_oof_values[np.isfinite(y_oof_values)]
        raw_cv_target_std: float = (
            float(np.std(y_oof_finite, ddof=1)) if len(y_oof_finite) > 1 else 0.0
        )
        cv_target_std: float = (
            raw_cv_target_std
            if (
                raw_cv_target_std > metrics.ZERO_VARIANCE_EPSILON
                and np.isfinite(raw_cv_target_std)
            )
            else target_std
        )

        return SingleOptimizationResult(
            model_name=self.model_name,
            best_params=best_params,
            best_score=best_score,
            default_score=default_score,
            best_model=best_model,
            study=selected_study,
            default_metrics=default_metrics,
            tuned_metrics=tuned_metrics,
            trial_history_df=trial_history_df,
            boundary_audit_dataframe=boundary_audit_df,
            has_boundary_hits=has_hits,
            elapsed_seconds=elapsed_seconds,
            fold_stability_df=fold_stability_df,
            dsr=dsr_val,
            oof_predictions=selected_oof,
            y_oof=y_oof,
            pbo=pbo_val,
            dsr_report=dsr_report,
            bootstrap_report=bootstrap_report,
            pbo_report=pbo_report,
            selection_source=selection_source,
            selected_trial_number=selected_trial_number,
            raw_cv_score=raw_cv_score,
            cv_target_std=cv_target_std,
        )

    # --------------------------------------------------------------------------
    # Internal Helper Methods
    # --------------------------------------------------------------------------
    def _run_hpo_study(
        self,
        search_space: Dict[str, Dict[str, Any]],
        n_trials: int,
        study_name: str,
        sampler_seed: int,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        target_std: float,
        y_oof_values: np.ndarray,
        forecast_horizon: int,
        is_retry: bool = False,
    ) -> Tuple[optuna.Study, Dict[int, np.ndarray], Dict[int, float]]:
        """지정 탐색 공간과 예산으로 Optuna Study를 구동하고 완료 Trial OOF·샤프 맵을 수집합니다."""
        # 1. 재현성 시드 기반 TPE 샘플러·Pruner Study 생성 및 웜스타트 예약
        study: optuna.Study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(
                seed=sampler_seed,
                multivariate=True,
                group=True,
            ),
            pruner=(
                MedianPruner(n_startup_trials=5, n_warmup_steps=1)
                if self.pruning
                else NopPruner()
            ),
            study_name=study_name,
        )
        if is_retry:
            retry_anchor: Dict[str, Any] = get_regularized_baseline_params(
                search_space=search_space,
                model_name=self.model_name,
                random_state=self.random_state,
            )
            warmstart_override: Dict[str, Any] = {
                key: value
                for key, value in retry_anchor.items()
                if key in search_space
            }
            if warmstart_override:
                study.enqueue_trial(warmstart_override)
        else:
            self._enqueue_warmstart_trial(study=study, search_space=search_space)

        # 2. 스레드 안전 OOF·샤프 로컬 저장소를 바인딩한 목적함수로 Study 최적화 실행
        trial_oof_map: Dict[int, np.ndarray] = {}
        trial_sharpe_map: Dict[int, float] = {}
        trial_store_lock: threading.Lock = threading.Lock()
        trial_label_prefix: str = "Retry" if is_retry else "Trial"

        objective_fn = self._create_objective(
            search_space=search_space,
            total_trials=n_trials,
            trial_label_prefix=trial_label_prefix,
            X_train=X_train,
            y_train=y_train,
            target_std=target_std,
            y_oof_values=y_oof_values,
            forecast_horizon=forecast_horizon,
            trial_oof_map=trial_oof_map,
            trial_sharpe_map=trial_sharpe_map,
            trial_store_lock=trial_store_lock,
        )
        callbacks = (
            [_EarlyStoppingCallback(patience=self.patience)]
            if (self.patience is not None and self.patience > 0)
            else None
        )

        study.optimize(
            objective_fn,
            n_trials=n_trials,
            timeout=self.timeout,
            n_jobs=self.n_jobs,
            show_progress_bar=False,
            callbacks=callbacks,
        )
        return study, trial_oof_map, trial_sharpe_map

    def _enqueue_warmstart_trial(
        self,
        study: optuna.Study,
        search_space: Dict[str, Dict[str, Any]],
    ) -> None:
        """기본 모델 파라미터 중 탐색 공간에 정합하는 항목을 첫 Trial로 웜스타트 예약합니다."""
        # 1. 기본 모델 인스턴스에서 파라미터 추출 후 타입·범위에 맞춰 안전 클리핑
        try:
            default_estimator = self.model_class(random_state=self.random_state)
            raw_params = default_estimator.get_params()
            warmstart_params: Dict[str, Any] = {}

            for param_name, spec in search_space.items():
                if param_name not in raw_params or raw_params[param_name] is None:
                    continue

                val = raw_params[param_name]
                param_type: str = spec.get("type", "float")
                if param_type == "categorical":
                    if val in spec.get("choices", []):
                        warmstart_params[param_name] = val
                elif param_type == "int":
                    try:
                        warmstart_params[param_name] = int(
                            np.clip(int(val), spec["low"], spec["high"])
                        )
                    except (ValueError, TypeError):
                        continue
                elif param_type == "float":
                    try:
                        flt_val = float(val)
                        low = float(spec["low"])
                        high = float(spec["high"])
                        if spec.get("log", False) and flt_val <= 0.0:
                            flt_val = low
                        warmstart_params[param_name] = float(
                            np.clip(flt_val, low, high)
                        )
                    except (ValueError, TypeError):
                        continue

            # 2. 유효한 웜스타트 파라미터가 존재하면 Study 첫 시도 큐에 주입
            if warmstart_params:
                study.enqueue_trial(warmstart_params)
        except Exception as exc:
            logger.debug("Warm-start 파라미터 큐잉 생략: %s", exc)

    def _render_live_progress(self, stage_status: str) -> None:
        """장시간 학습 모델의 동작 여부를 확인할 수 있도록 동일 라인에 실시간 진행 상태를 갱신합니다."""
        # 1. progress_prefix 미설정 시 콘솔 출력을 생략
        if not self.progress_prefix:
            return

        # 2. 경과 시간, 현재 단계 및 최고 복합 점수를 단일 라인으로 덮어쓰기 출력
        elapsed_seconds: float = time.perf_counter() - self._optimization_start_time
        running_label: str = f"{'Running':<7s}"
        elapsed_str: str = f"{f'{elapsed_seconds:.2f}s':<9s}"
        status_str: str = f"{stage_status:<25s}"
        score_str: str = (
            f"{self._current_best_score:.4f}"
            if self._current_best_score is not None
            else "N/A   "
        )
        print(
            f"\r{self.progress_prefix}{running_label} ("
            f"{elapsed_str} | {status_str} | "
            f"Best Composite Score: {score_str})",
            end="",
            flush=True,
        )

    def _create_objective(
        self,
        search_space: Dict[str, Dict[str, Any]],
        total_trials: int,
        trial_label_prefix: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        target_std: float,
        y_oof_values: np.ndarray,
        forecast_horizon: int,
        trial_oof_map: Dict[int, np.ndarray],
        trial_sharpe_map: Dict[int, float],
        trial_store_lock: threading.Lock,
    ) -> Callable[[optuna.Trial], float]:
        """Optuna Trial 평가 및 완료 Trial OOF·샤프 수집을 수행하는 목적함수 클로저를 생성합니다."""
        # 1. Trial별 파라미터 샘플링, Walk-Forward CV 평가 및 스레드 안전 유한 결과 적재 클로저 정의
        def objective(trial: optuna.Trial) -> float:
            # 1-1. 선언적 탐색 공간으로부터 후보 파라미터 제안 및 Walk-Forward CV 실행
            model_params: Dict[str, Any] = self._get_parameters(
                trial=trial,
                search_space=search_space,
            )
            trial_score, fold_metrics, trial_oof_series, _ = self._evaluate_cv_folds(
                model_params=model_params,
                X_train=X_train,
                y_train=y_train,
                target_std=target_std,
                trial=trial,
                total_trials=total_trials,
                trial_label_prefix=trial_label_prefix,
                use_early_stopping=bool(search_space),
            )
            trial.set_user_attr(
                "metrics",
                {m.value: v for m, v in fold_metrics.items()},
            )

            # 1-2. 유한 점수로 정상 완료된 Trial만 번호 키 매핑에 스레드 안전 기록(비유한 오염 및 병렬 순서 비결정성 차단)
            if np.isfinite(trial_score):
                oof_array: np.ndarray = trial_oof_series.to_numpy(dtype=np.float64)
                trial_sharpe: float = _compute_oof_signal_sharpe(
                    y_oof_values=y_oof_values,
                    oof_pred_values=oof_array,
                    forecast_horizon=forecast_horizon,
                    fallback_sharpe=float(
                        fold_metrics.get(EvaluationMetric.SIGNAL_SHARPE, 0.0)
                    ),
                )
                with trial_store_lock:
                    trial_oof_map[trial.number] = oof_array
                    trial_sharpe_map[trial.number] = trial_sharpe
                    if (
                        self._current_best_score is None
                        or trial_score > self._current_best_score
                    ):
                        self._current_best_score = trial_score

            return trial_score

        return objective

    def _get_parameters(
        self,
        trial: optuna.Trial,
        search_space: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """선언적 Search Space 메타데이터를 파싱하여 Optuna Trial 파라미터를 제안합니다."""
        # 1. 조건부 의존성 평가 후 파라미터 타입별 Optuna suggest 호출 수행
        suggested_params: Dict[str, Any] = {}
        for param_name, spec in search_space.items():
            if "depends_on" in spec:
                dep_param: str = spec["depends_on"]["param"]
                dep_value: Any = spec["depends_on"]["value"]
                if suggested_params.get(dep_param) != dep_value:
                    continue

            param_type: str = spec.get("type", "float")
            if param_type == "categorical":
                suggested_params[param_name] = trial.suggest_categorical(
                    name=param_name,
                    choices=spec["choices"],
                )
            elif param_type == "int":
                step = spec.get("step", 1)
                log = spec.get("log", False)
                if step > 1:
                    suggested_params[param_name] = trial.suggest_int(
                        name=param_name,
                        low=spec["low"],
                        high=spec["high"],
                        step=step,
                    )
                else:
                    suggested_params[param_name] = trial.suggest_int(
                        name=param_name,
                        low=spec["low"],
                        high=spec["high"],
                        log=log,
                    )
            elif param_type == "float":
                step = spec.get("step")
                log = spec.get("log", False)
                if step is not None:
                    suggested_params[param_name] = trial.suggest_float(
                        name=param_name,
                        low=spec["low"],
                        high=spec["high"],
                        step=step,
                    )
                else:
                    suggested_params[param_name] = trial.suggest_float(
                        name=param_name,
                        low=spec["low"],
                        high=spec["high"],
                        log=log,
                    )
            else:
                raise ValueError(
                    f"[{self.model_name}] 지원하지 않는 Search Space 타입: {param_type}"
                )

        return suggested_params

    def _evaluate_cv_folds(
        self,
        model_params: Dict[str, Any],
        X_train: pd.DataFrame,
        y_train: pd.Series,
        target_std: float,
        trial: Optional[optuna.Trial] = None,
        total_trials: Optional[int] = None,
        trial_label_prefix: str = "Trial",
        use_early_stopping: bool = True,
    ) -> Tuple[float, Dict[EvaluationMetric, float], pd.Series, pd.Series]:
        """Walk-Forward CV Fold를 순회해 로버스트 점수, 평균 10대 지표 및 시계열 순 OOF 예측·타깃을 반환합니다."""
        # 1. Fold별 지표, 점수, 잔차 팽창비, 검증 NRMSE, 검증 길이 및 시계열 순 OOF 버퍼 초기화
        fold_metrics_collection: List[Dict[EvaluationMetric, float]] = []
        fold_scores: List[float] = []
        fold_rirs: List[float] = []
        fold_nrmses: List[float] = []
        fold_val_sizes: List[int] = []
        oof_pred_parts: List[pd.Series] = []
        oof_target_parts: List[pd.Series] = []

        instantiation_params: Dict[str, Any] = model_params.copy()
        instantiation_params.setdefault("random_state", self.random_state)
        total_folds: int = getattr(self.splitter, "n_splits", 5)
        effective_horizon: int = max(
            1,
            int(getattr(self.splitter, "forecast_horizon", DEFAULT_FORECAST_HORIZON)),
        )
        effective_total_trials: int = (
            total_trials if total_trials is not None else self.n_trials
        )

        # 2. Expanding Walk-Forward 분할을 순회하며 Purged Inner Val 학습, 검증 추론, OOF 적재 및 가지치기 수행
        for fold_idx, (X_tr_fold, y_tr_fold, X_val_fold, y_val_fold) in enumerate(
            self.splitter.split_walk_forward(X=X_train, y=y_train)
        ):
            stage_label: str = (
                f"{trial_label_prefix} {trial.number + 1:02d}/{effective_total_trials:02d} "
                f"[Fold {fold_idx + 1}/{total_folds}]"
                if trial is not None
                else f"Baseline CV [Fold {fold_idx + 1}/{total_folds}]"
            )
            self._render_live_progress(stage_status=stage_label)

            fold_weights: np.ndarray = compute_decay_sample_weights(
                n_samples=len(X_tr_fold),
                half_life_days=self.half_life_days,
            )
            (
                fold_params,
                X_fit_tr,
                y_fit_tr,
                fit_weights,
                X_fit_val,
                y_fit_val,
            ) = _prepare_fold_fit_inputs(
                model_class=self.model_class,
                model_name=self.model_name,
                model_params=instantiation_params,
                X_tr_fold=X_tr_fold,
                y_tr_fold=y_tr_fold,
                fold_weights=fold_weights,
                forecast_horizon=effective_horizon,
                use_early_stopping=use_early_stopping,
            )
            fold_model: AbstractRegressor = self.model_class(**fold_params)
            fold_model.fit(
                X_train=X_fit_tr,
                y_train=y_fit_tr,
                X_val=X_fit_val,
                y_val=y_fit_val,
                sample_weight=fit_weights,
            )

            val_predictions: pd.Series = fold_model.predict(X_test=X_val_fold)
            aligned_val_pred: pd.Series = _align_fold_prediction_series(
                val_predictions=val_predictions,
                y_val_fold=y_val_fold,
                model_name=self.model_name,
            )
            oof_pred_parts.append(aligned_val_pred)
            oof_target_parts.append(y_val_fold)
            fold_val_sizes.append(len(y_val_fold))

            eval_result = self.evaluator.evaluate_predictions(
                y_true=y_val_fold,
                y_pred=aligned_val_pred,
                model_name=self.model_name,
                target_std=target_std,
            )
            fold_metrics_collection.append(eval_result.metrics)
            fold_scores.append(eval_result.composite_score)
            val_rmse: float = float(
                eval_result.metrics.get(EvaluationMetric.RMSE, target_std)
            )
            fold_rirs.append(
                _compute_fold_rir(
                    fold_model=fold_model,
                    X_tr_fold=X_fit_tr,
                    y_tr_fold=y_fit_tr,
                    y_val_fold=y_val_fold,
                    val_rmse=val_rmse,
                )
            )
            fold_nrmses.append(
                _compute_fold_nrmse(
                    y_val_fold=y_val_fold,
                    val_rmse=val_rmse,
                    target_std=target_std,
                )
            )

            if trial is not None and self.pruning:
                trial.report(float(np.mean(fold_scores)), step=fold_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        # 3. 빈 폴드 방어 후 Fold 지표·소프트 페널티 집계 및 시계열 순 OOF 시리즈 결합 반환
        if not fold_metrics_collection:
            return (
                0.0,
                {},
                pd.Series(dtype=np.float64, name=self.model_name),
                pd.Series(dtype=np.float64, name=y_train.name),
            )

        robust_trial_score, averaged_metrics = _aggregate_fold_cv_scores(
            fold_metrics_collection=fold_metrics_collection,
            fold_scores=fold_scores,
            fold_rirs=fold_rirs,
            fold_nrmses=fold_nrmses,
            robustness_penalty_lambda=self.robustness_penalty_lambda,
            rir_threshold=self.rir_threshold,
            rir_weight=self.rir_weight,
            mdd_threshold=self.mdd_threshold,
            mdd_weight=self.mdd_weight,
            tstat_threshold=self.tstat_threshold,
            tstat_weight=self.tstat_weight,
            nrmse_threshold=self.nrmse_threshold,
            nrmse_weight=self.nrmse_weight,
            max_total_penalty=self.max_total_penalty,
            fold_val_sizes=fold_val_sizes,
            forecast_horizon=effective_horizon,
        )
        oof_predictions: pd.Series = pd.concat(oof_pred_parts, axis=0)
        oof_predictions.name = self.model_name
        y_oof: pd.Series = pd.concat(oof_target_parts, axis=0)

        return float(robust_trial_score), averaged_metrics, oof_predictions, y_oof

    def _select_verified_candidate(
        self,
        study: optuna.Study,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        y_oof: pd.Series,
        default_oof_predictions: pd.Series,
        default_score: float,
        default_metrics: Dict[EvaluationMetric, float],
        trial_oof_map: Dict[int, np.ndarray],
        trial_sharpe_map: Dict[int, float],
        forecast_horizon: int,
        target_std: float,
    ) -> Dict[str, Any]:
        """Full Refit 이전 Post-HPO 선별(PBO -> Auto-Retry -> Top-K DSR+Bootstrap -> 안전 기준선 폴백)을 수행합니다."""
        # 1. 완료된 유한 점수 Trial들을 내림차순 정렬하고, 유효 Trial 0건이면 즉시 Default(K=1) 폴백
        completed_trials: List[optuna.trial.FrozenTrial] = _collect_completed_trials(
            study=study
        )
        if not completed_trials:
            logger.warning(
                "[%s] 유효 완료된 HPO Trial이 없어 Default 베이스라인으로 안전 폴백합니다.",
                self.model_name,
            )
            return self._build_default_selection(
                study=study,
                y_oof=y_oof,
                default_oof_predictions=default_oof_predictions,
                default_score=default_score,
                default_metrics=default_metrics,
                pbo_report=None,
            )

        # 2. Step A: 1차 Study 전체 완료 Trial OOF 행렬로 CSCV PBO 감사 수행
        y_oof_values: np.ndarray = y_oof.to_numpy(dtype=np.float64)
        default_oof_values: np.ndarray = default_oof_predictions.to_numpy(
            dtype=np.float64
        )
        pbo_report: Optional[Dict[str, Any]] = self._evaluate_study_pbo(
            completed_trials=completed_trials,
            y_oof_values=y_oof_values,
            trial_oof_map=trial_oof_map,
            target_std=target_std,
        )
        bootstrap_splits_cache: List[Optional[Dict[str, Any]]] = []

        if pbo_report is not None:
            if bool(pbo_report["is_overfit"]):
                # 2-1. 1차 PBO 과적합 감지 시 보수적 탐색 공간 1회 Auto-Retry 수행
                retry_failure_reason: str = "disabled"
                retry_pbo_report: Optional[Dict[str, Any]] = None
                if self.enable_pbo_auto_retry and bool(self.search_space):
                    primary_trial_sharpes: Tuple[float, ...] = (
                        _collect_ordered_trial_sharpes(
                            completed_trials=completed_trials,
                            trial_sharpe_map=trial_sharpe_map,
                        )
                    )
                    (
                        retry_selection,
                        retry_failure_reason,
                        retry_pbo_report,
                    ) = self._attempt_pbo_auto_retry(
                        X_train=X_train,
                        y_train=y_train,
                        y_oof=y_oof,
                        y_oof_values=y_oof_values,
                        default_oof_values=default_oof_values,
                        bootstrap_splits_cache=bootstrap_splits_cache,
                        forecast_horizon=forecast_horizon,
                        target_std=target_std,
                        primary_trial_sharpes=primary_trial_sharpes,
                    )
                    if retry_selection is not None:
                        return retry_selection

                # 2-2. Auto-Retry 미실행 또는 실패 시 사유별 정확 로그 출력 후 1차 Study·pbo_report 1:1 정합 폴백
                if self.fallback_to_default:
                    if retry_failure_reason == "disabled":
                        logger.warning(
                            "[%s] 1차 Study CSCV PBO 과적합 확정(pbo=%.4f > max_pbo=%.4f, "
                            "n_subblocks=%d, n_trials=%d, Auto-Retry 미활성): "
                            "1차 Study 기준 안전 기준선으로 폴백합니다.",
                            self.model_name,
                            float(pbo_report["pbo"]),
                            float(pbo_report["max_pbo"]),
                            int(pbo_report["n_subblocks"]),
                            int(pbo_report["n_trials"]),
                        )
                    elif retry_failure_reason == "no_completed_trials":
                        logger.warning(
                            "[%s] 1차 Study CSCV PBO 과적합(pbo=%.4f > max_pbo=%.4f, n_trials=%d) 후 "
                            "Auto-Retry 유효 완료 Trial 0건: 1차 Study 기준 안전 기준선으로 폴백합니다.",
                            self.model_name,
                            float(pbo_report["pbo"]),
                            float(pbo_report["max_pbo"]),
                            int(pbo_report["n_trials"]),
                        )
                    elif (
                        retry_failure_reason == "pbo_overfit"
                        and retry_pbo_report is not None
                    ):
                        logger.warning(
                            "[%s] 1차 Study(pbo=%.4f > max_pbo=%.4f, n_trials=%d) 및 "
                            "Auto-Retry Study(pbo=%.4f > max_pbo=%.4f, n_trials=%d) 모두 "
                            "CSCV PBO 과적합 확정: 1차 Study 기준 안전 기준선으로 폴백합니다.",
                            self.model_name,
                            float(pbo_report["pbo"]),
                            float(pbo_report["max_pbo"]),
                            int(pbo_report["n_trials"]),
                            float(retry_pbo_report["pbo"]),
                            float(retry_pbo_report["max_pbo"]),
                            int(retry_pbo_report["n_trials"]),
                        )
                    elif retry_pbo_report is not None:
                        logger.warning(
                            "[%s] 1차 Study CSCV PBO 과적합(pbo=%.4f > max_pbo=%.4f, n_trials=%d) 후 "
                            "Auto-Retry Study는 PBO 통과(pbo=%.4f <= max_pbo=%.4f, n_trials=%d)했으나 "
                            "Top-K 후보가 DSR/Bootstrap에서 전원 기각: "
                            "1차 Study 기준 안전 기준선으로 폴백합니다.",
                            self.model_name,
                            float(pbo_report["pbo"]),
                            float(pbo_report["max_pbo"]),
                            int(pbo_report["n_trials"]),
                            float(retry_pbo_report["pbo"]),
                            float(retry_pbo_report["max_pbo"]),
                            int(retry_pbo_report["n_trials"]),
                        )
                    else:
                        logger.warning(
                            "[%s] 1차 Study CSCV PBO 과적합(pbo=%.4f > max_pbo=%.4f, n_trials=%d) 후 "
                            "Auto-Retry Study PBO 스킵 및 Top-K 후보 DSR/Bootstrap 전원 기각: "
                            "1차 Study 기준 안전 기준선으로 폴백합니다.",
                            self.model_name,
                            float(pbo_report["pbo"]),
                            float(pbo_report["max_pbo"]),
                            int(pbo_report["n_trials"]),
                        )
                    return self._build_fallback_baseline_selection(
                        study=study,
                        X_train=X_train,
                        y_train=y_train,
                        y_oof=y_oof,
                        default_oof_predictions=default_oof_predictions,
                        default_score=default_score,
                        default_metrics=default_metrics,
                        target_std=target_std,
                        pbo_report=pbo_report,
                    )
                logger.warning(
                    "[%s] Study CSCV PBO 과적합 확정(pbo=%.4f > max_pbo=%.4f, "
                    "n_subblocks=%d, n_trials=%d): fallback_to_default=False "
                    "정책으로 Top-K 검증을 계속합니다.",
                    self.model_name,
                    float(pbo_report["pbo"]),
                    float(pbo_report["max_pbo"]),
                    int(pbo_report["n_subblocks"]),
                    int(pbo_report["n_trials"]),
                )
            elif bool(pbo_report["is_warning"]):
                logger.warning(
                    "[%s] Study CSCV PBO 경고: pbo=%.4f > warning_pbo=%.4f "
                    "(n_subblocks=%d, n_trials=%d).",
                    self.model_name,
                    float(pbo_report["pbo"]),
                    float(pbo_report["warning_pbo"]),
                    int(pbo_report["n_subblocks"]),
                    int(pbo_report["n_trials"]),
                )

        # 3. Step B: 1차 Study 상위 Top-K 완료 Trial에 대해 DSR -> Purged Bootstrap 순차 검증
        (
            passed_selection,
            best_trial_dsr_report,
            best_trial_bootstrap_report,
        ) = self._evaluate_topk_candidates(
            study=study,
            completed_trials=completed_trials,
            y_oof=y_oof,
            y_oof_values=y_oof_values,
            default_oof_values=default_oof_values,
            trial_oof_map=trial_oof_map,
            trial_sharpe_map=trial_sharpe_map,
            bootstrap_splits_cache=bootstrap_splits_cache,
            pbo_report=pbo_report,
            target_std=target_std,
            is_retry=False,
        )
        if passed_selection is not None:
            return passed_selection

        # 4. Step C: Top-K 전원 탈락 시 정책에 따라 안전 기준선 폴백 또는 study.best_trial 기록 채택
        if self.fallback_to_default:
            logger.warning(
                "[%s] Top-%d 후보 전원이 Post-HPO 과적합 검증에서 기각되어 안전 기준선으로 폴백합니다.",
                self.model_name,
                min(len(completed_trials), self.top_k_candidates),
            )
            return self._build_fallback_baseline_selection(
                study=study,
                X_train=X_train,
                y_train=y_train,
                y_oof=y_oof,
                default_oof_predictions=default_oof_predictions,
                default_score=default_score,
                default_metrics=default_metrics,
                target_std=target_std,
                pbo_report=pbo_report,
            )

        best_trial: optuna.trial.FrozenTrial = completed_trials[0]
        expected_len: int = int(y_oof_values.shape[0])
        best_oof_arr: Optional[np.ndarray] = trial_oof_map.get(best_trial.number)
        best_oof_series: Optional[pd.Series] = (
            pd.Series(best_oof_arr.copy(), index=y_oof.index, name=self.model_name)
            if (
                best_oof_arr is not None
                and best_oof_arr.ndim == 1
                and best_oof_arr.shape[0] == expected_len
                and np.all(np.isfinite(best_oof_arr))
            )
            else None
        )
        return {
            "selected_study": study,
            "selection_source": SELECTION_SOURCE_BEST_TRIAL,
            "selected_trial_number": int(best_trial.number),
            "selected_params": best_trial.params.copy(),
            "selected_score": float(best_trial.value),
            "selected_metrics": _extract_trial_metrics(best_trial),
            "selected_oof": best_oof_series,
            "pbo_report": pbo_report,
            "dsr_report": best_trial_dsr_report,
            "bootstrap_report": best_trial_bootstrap_report,
        }

    def _attempt_pbo_auto_retry(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        y_oof: pd.Series,
        y_oof_values: np.ndarray,
        default_oof_values: np.ndarray,
        bootstrap_splits_cache: List[Optional[Dict[str, Any]]],
        forecast_horizon: int,
        target_std: float,
        primary_trial_sharpes: Sequence[float] = (),
    ) -> Tuple[Optional[Dict[str, Any]], str, Optional[Dict[str, Any]]]:
        """1차 Study PBO 과적합 감지 시 보수적 탐색 공간으로 1회 자동 재탐색 및 사후 검증을 수행합니다."""
        # 1. 보수적 탐색 공간과 재탐색 예산 확정 후 Auto-Retry Study 실행
        conservative_space: Dict[str, Dict[str, Any]] = build_conservative_search_space(
            search_space=self.search_space,
            model_name=self.model_name,
        )
        retry_n_trials: int = _compute_retry_n_trials(
            n_trials=self.n_trials,
            retry_n_trials_ratio=self.retry_n_trials_ratio,
        )
        retry_seed: int = (self.random_state + 1) % (2**32)
        logger.warning(
            "[%s] 1차 Study PBO 과적합 감지: 보수적 탐색 공간으로 1회 Auto-Retry(n_trials=%d)를 시작합니다.",
            self.model_name,
            retry_n_trials,
        )

        retry_study, retry_oof_map, retry_sharpe_map = self._run_hpo_study(
            search_space=conservative_space,
            n_trials=retry_n_trials,
            study_name=f"{self.model_name}_HPO_Retry",
            sampler_seed=retry_seed,
            X_train=X_train,
            y_train=y_train,
            target_std=target_std,
            y_oof_values=y_oof_values,
            forecast_horizon=forecast_horizon,
            is_retry=True,
        )

        # 2. Retry Study Step A(CSCV PBO) 검증: 완료 Trial 부재 또는 PBO 재과적합 시 사유 코드와 함께 반환
        retry_completed_trials: List[optuna.trial.FrozenTrial] = (
            _collect_completed_trials(study=retry_study)
        )
        if not retry_completed_trials:
            logger.warning(
                "[%s] Auto-Retry Study 유효 완료 Trial이 0건이어서 재탐색을 기각합니다.",
                self.model_name,
            )
            return None, "no_completed_trials", None

        retry_pbo_report: Optional[Dict[str, Any]] = self._evaluate_study_pbo(
            completed_trials=retry_completed_trials,
            y_oof_values=y_oof_values,
            trial_oof_map=retry_oof_map,
            target_std=target_std,
        )
        if retry_pbo_report is not None and bool(retry_pbo_report["is_overfit"]):
            logger.warning(
                "[%s] Auto-Retry Study에서도 PBO 과적합이 지속되었습니다(pbo=%.4f > max_pbo=%.4f).",
                self.model_name,
                float(retry_pbo_report["pbo"]),
                float(retry_pbo_report["max_pbo"]),
            )
            return None, "pbo_overfit", retry_pbo_report

        if retry_pbo_report is not None and bool(retry_pbo_report["is_warning"]):
            logger.warning(
                "[%s] Auto-Retry Study CSCV PBO 경고: pbo=%.4f > warning_pbo=%.4f.",
                self.model_name,
                float(retry_pbo_report["pbo"]),
                float(retry_pbo_report["warning_pbo"]),
            )

        # 3. Retry Study Step B(Top-K DSR + Purged OOB) 통과 후보를 auto_retry_trial로 채택 반환 (누적 시행 K=N1+N2 반영)
        retry_selection, _, _ = self._evaluate_topk_candidates(
            study=retry_study,
            completed_trials=retry_completed_trials,
            y_oof=y_oof,
            y_oof_values=y_oof_values,
            default_oof_values=default_oof_values,
            trial_oof_map=retry_oof_map,
            trial_sharpe_map=retry_sharpe_map,
            bootstrap_splits_cache=bootstrap_splits_cache,
            pbo_report=retry_pbo_report,
            target_std=target_std,
            is_retry=True,
            prior_trial_sharpes=primary_trial_sharpes,
        )
        if retry_selection is not None:
            return retry_selection, "passed", retry_pbo_report
        return None, "topk_rejected", retry_pbo_report

    def _evaluate_topk_candidates(
        self,
        study: optuna.Study,
        completed_trials: Sequence[optuna.trial.FrozenTrial],
        y_oof: pd.Series,
        y_oof_values: np.ndarray,
        default_oof_values: np.ndarray,
        trial_oof_map: Dict[int, np.ndarray],
        trial_sharpe_map: Dict[int, float],
        bootstrap_splits_cache: List[Optional[Dict[str, Any]]],
        pbo_report: Optional[Dict[str, Any]],
        target_std: float,
        is_retry: bool,
        prior_trial_sharpes: Sequence[float] = (),
    ) -> Tuple[
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
    ]:
        """상위 Top-K 완료 Trial에 대해 고정 K_total OOF DSR 및 Purged OOB 강건성 검증을 순차 적용합니다."""
        # 1. 선행 탐색 이력(Auto-Retry 시 1차 Study)을 누적한 결정론적 샤프 이력 및 부트스트랩 분할 준비
        validator_horizon: int = self.overfit_validator.forecast_horizon
        current_trial_sharpes: Tuple[float, ...] = _collect_ordered_trial_sharpes(
            completed_trials=completed_trials,
            trial_sharpe_map=trial_sharpe_map,
        )
        prior_finite_sharpes: Tuple[float, ...] = tuple(
            float(val) for val in prior_trial_sharpes if np.isfinite(float(val))
        )
        accumulated_trial_sharpes: Tuple[float, ...] = (
            prior_finite_sharpes + current_trial_sharpes
        )
        if not bootstrap_splits_cache:
            bootstrap_splits_cache.append(
                self._prepare_post_hpo_bootstrap_splits(
                    y_oof_values=y_oof_values,
                    default_oof_values=default_oof_values,
                )
            )
        bootstrap_splits: Optional[Dict[str, Any]] = bootstrap_splits_cache[0]
        cached_baseline_oob_scores: Optional[np.ndarray] = None

        top_candidates: List[optuna.trial.FrozenTrial] = list(
            completed_trials[: self.top_k_candidates]
        )
        expected_len: int = int(y_oof_values.shape[0])
        y_oof_valid: bool = expected_len > 0 and bool(np.all(np.isfinite(y_oof_values)))
        can_run_dsr: bool = (
            y_oof_valid
            and expected_len >= validator_horizon * MIN_PHASE_OBSERVATIONS
        )
        if not can_run_dsr:
            logger.warning(
                "[%s] OOF 표본 길이(%d)가 DSR 최소 요건(%d) 미만이어서 OOF DSR 검증을 안전 스킵합니다.",
                self.model_name,
                expected_len,
                validator_horizon * MIN_PHASE_OBSERVATIONS,
            )

        best_trial_dsr_report: Optional[Dict[str, Any]] = None
        best_trial_bootstrap_report: Optional[Dict[str, Any]] = None

        # 2. 점수 내림차순으로 Top-K 후보를 순회하며 Layer B(DSR) -> Layer A(Bootstrap) 통과 여부 판정
        for rank_idx, candidate_trial in enumerate(top_candidates):
            cand_oof: Optional[np.ndarray] = trial_oof_map.get(candidate_trial.number)
            if (
                cand_oof is None
                or not y_oof_valid
                or cand_oof.ndim != 1
                or cand_oof.shape[0] != expected_len
                or not np.all(np.isfinite(cand_oof))
            ):
                logger.warning(
                    "[%s] Trial #%d OOF 예측이 유효하지 않아 사후 검증 후보에서 제외합니다.",
                    self.model_name,
                    candidate_trial.number,
                )
                continue

            dual_guard = self.overfit_validator.evaluate_candidate_dual_guard(
                y_true=y_oof_values,
                candidate_predictions=cand_oof,
                trial_sharpes=accumulated_trial_sharpes if can_run_dsr else None,
                bootstrap_splits=bootstrap_splits,
                baseline_predictions=(
                    default_oof_values
                    if cached_baseline_oob_scores is None
                    else None
                ),
                baseline_oob_scores=cached_baseline_oob_scores,
                target_std=target_std,
                run_dsr=can_run_dsr,
                run_bootstrap=(bootstrap_splits is not None),
                skip_split_validation=True,
            )
            dsr_report: Optional[Dict[str, Any]] = dual_guard["dsr_report"]
            dsr_is_overfit: bool = dual_guard["dsr_is_overfit"]
            bootstrap_report: Optional[Dict[str, Any]] = dual_guard[
                "bootstrap_report"
            ]
            bootstrap_is_overfit: bool = dual_guard["bootstrap_is_overfit"]
            cached_baseline_oob_scores = dual_guard["baseline_oob_scores"]

            if rank_idx == 0:
                best_trial_dsr_report = dsr_report
                best_trial_bootstrap_report = bootstrap_report

            # 3. DSR 및 Bootstrap 모두 비과적합이면 즉시 채택 패키지를 조립해 반환
            if (not dsr_is_overfit) and (not bootstrap_is_overfit):
                if is_retry:
                    resolved_source: str = SELECTION_SOURCE_AUTO_RETRY_TRIAL
                elif rank_idx == 0:
                    resolved_source = SELECTION_SOURCE_BEST_TRIAL
                else:
                    resolved_source = SELECTION_SOURCE_FALLBACK_TRIAL

                return (
                    {
                        "selected_study": study,
                        "selection_source": resolved_source,
                        "selected_trial_number": int(candidate_trial.number),
                        "selected_params": candidate_trial.params.copy(),
                        "selected_score": float(candidate_trial.value),
                        "selected_metrics": _extract_trial_metrics(candidate_trial),
                        "selected_oof": pd.Series(
                            cand_oof.copy(),
                            index=y_oof.index,
                            name=self.model_name,
                        ),
                        "pbo_report": pbo_report,
                        "dsr_report": dsr_report,
                        "bootstrap_report": bootstrap_report,
                    },
                    best_trial_dsr_report,
                    best_trial_bootstrap_report,
                )

        return None, best_trial_dsr_report, best_trial_bootstrap_report

    def _evaluate_study_pbo(
        self,
        completed_trials: Sequence[optuna.trial.FrozenTrial],
        y_oof_values: np.ndarray,
        trial_oof_map: Dict[int, np.ndarray],
        target_std: float,
    ) -> Optional[Dict[str, Any]]:
        """완료된 Trial OOF 행렬에 CSCV PBO 감사를 적용하고 표본·시행 부족 시 None으로 안전 스킵합니다."""
        # 1. 유한한 완료 Trial OOF 열 벡터를 Trial 번호 순으로 수집
        expected_len: int = int(y_oof_values.shape[0])
        if expected_len == 0 or not np.all(np.isfinite(y_oof_values)):
            logger.debug(
                "[%s] 유효한 OOF 타깃이 없어 CSCV PBO 감사를 스킵합니다.",
                self.model_name,
            )
            return None

        valid_oof_columns: List[np.ndarray] = []
        for trial in sorted(completed_trials, key=lambda t: t.number):
            cand_oof: Optional[np.ndarray] = trial_oof_map.get(trial.number)
            if (
                cand_oof is not None
                and cand_oof.ndim == 1
                and cand_oof.shape[0] == expected_len
                and np.all(np.isfinite(cand_oof))
            ):
                valid_oof_columns.append(cand_oof)

        # 2. 최소 시행 수(K >= 2) 미달 시 행렬 조립 전 안전 스킵
        if len(valid_oof_columns) < MIN_PBO_TRIALS:
            logger.warning(
                "[%s] CSCV PBO 최소 시행 요건 미달로 감사를 스킵합니다 "
                "(K_valid=%d [min=%d], N_oof=%d).",
                self.model_name,
                len(valid_oof_columns),
                MIN_PBO_TRIALS,
                expected_len,
            )
            return None

        # 3. OverfitValidator로 경계 Purge 갭·중복 제거·NRMSE 정책이 일원화된 CSCV PBO 감사 실행
        trial_pred_matrix: np.ndarray = np.column_stack(valid_oof_columns)
        return self.overfit_validator.evaluate_pbo(
            y_true=y_oof_values,
            trial_predictions=trial_pred_matrix,
            target_std=target_std,
            safe_skip=True,
        )

    def _prepare_post_hpo_bootstrap_splits(
        self,
        y_oof_values: np.ndarray,
        default_oof_values: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """Top-K 순회 중 재사용할 Purged 블록 부트스트랩 분할을 1회 생성하고 표본 부족 시 None으로 스킵합니다."""
        # 1. 타깃·Default 기준선 OOF 배열 정합성 및 유한성 선제 확인
        sample_count: int = int(y_oof_values.shape[0])
        if (
            default_oof_values.shape[0] != sample_count
            or not np.all(np.isfinite(y_oof_values))
            or not np.all(np.isfinite(default_oof_values))
        ):
            logger.warning(
                "[%s] 타깃·Default 기준선 OOF 정합성 미달로 Purged 블록 부트스트랩 검증을 스킵합니다.",
                self.model_name,
            )
            return None

        # 2. OverfitValidator로 Post-HPO 분할 1회 생성(표본·퍼지 요건 미달 시 안전 스킵)
        return self.overfit_validator.prepare_bootstrap_splits(
            n_observations=sample_count,
            for_post_hpo=True,
            safe_skip=True,
        )

    def _build_fallback_baseline_selection(
        self,
        study: optuna.Study,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        y_oof: pd.Series,
        default_oof_predictions: pd.Series,
        default_score: float,
        default_metrics: Dict[EvaluationMetric, float],
        target_std: float,
        pbo_report: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """탐색 공간 유무에 따라 강정규화 안전 기준선 또는 Default 베이스라인 폴백 패키지를 조립합니다."""
        # 1. 탐색 공간이 비어 있지 않으면 탐색 공간 내부 강정규화 안전 기준선을 평가해 반환
        if self.search_space:
            return self._build_regularized_baseline_selection(
                study=study,
                X_train=X_train,
                y_train=y_train,
                y_oof=y_oof,
                target_std=target_std,
                pbo_report=pbo_report,
            )

        # 2. 빈 탐색 공간인 경우 기존 Default 베이스라인(K=1) 폴백을 유지
        return self._build_default_selection(
            study=study,
            y_oof=y_oof,
            default_oof_predictions=default_oof_predictions,
            default_score=default_score,
            default_metrics=default_metrics,
            pbo_report=pbo_report,
        )

    def _build_regularized_baseline_selection(
        self,
        study: optuna.Study,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        y_oof: pd.Series,
        target_std: float,
        pbo_report: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """탐색 공간 내 강정규화 안전 기준선 파라미터로 CV 평가와 K=1 OOF DSR 감사를 수행합니다."""
        # 1. 강정규화 안전 기준 파라미터 도출 후 Walk-Forward CV 점수·10대 지표·OOF 예측 산출
        safe_params: Dict[str, Any] = get_regularized_baseline_params(
            search_space=self.search_space,
            model_name=self.model_name,
            random_state=self.random_state,
        )
        safe_score, safe_metrics, safe_oof_predictions, _ = self._evaluate_cv_folds(
            model_params=safe_params,
            X_train=X_train,
            y_train=y_train,
            target_std=target_std,
            use_early_stopping=True,
        )

        # 2. K=1 고정 파라미터 기준 OOF DSR 리포트 산출 및 강정규화 기준선 확정 패키지 반환
        safe_dsr_report: Optional[Dict[str, Any]] = (
            self._evaluate_single_candidate_dsr(
                y_oof=y_oof,
                candidate_oof_predictions=safe_oof_predictions,
                candidate_metrics=safe_metrics,
            )
        )
        return {
            "selected_study": study,
            "selection_source": SELECTION_SOURCE_REGULARIZED_BASELINE,
            "selected_trial_number": None,
            "selected_params": safe_params,
            "selected_score": float(safe_score),
            "selected_metrics": dict(safe_metrics),
            "selected_oof": safe_oof_predictions,
            "pbo_report": pbo_report,
            "dsr_report": safe_dsr_report,
            "bootstrap_report": None,
        }

    def _build_default_selection(
        self,
        study: optuna.Study,
        y_oof: pd.Series,
        default_oof_predictions: pd.Series,
        default_score: float,
        default_metrics: Dict[EvaluationMetric, float],
        pbo_report: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Default 베이스라인 폴백 선별 패키지와 Default 자체 K=1 OOF DSR 리포트를 조립합니다."""
        # 1. Default OOF 표본에 대해 K=1 기준 OOF DSR 리포트 산출
        default_dsr_report: Optional[Dict[str, Any]] = (
            self._evaluate_single_candidate_dsr(
                y_oof=y_oof,
                candidate_oof_predictions=default_oof_predictions,
                candidate_metrics=default_metrics,
            )
        )

        # 2. Default 베이스라인 확정 패키지 반환(selected_params={})
        return {
            "selected_study": study,
            "selection_source": SELECTION_SOURCE_DEFAULT_BASELINE,
            "selected_trial_number": None,
            "selected_params": {},
            "selected_score": float(default_score),
            "selected_metrics": dict(default_metrics),
            "selected_oof": default_oof_predictions,
            "pbo_report": pbo_report,
            "dsr_report": default_dsr_report,
            "bootstrap_report": None,
        }

    def _evaluate_single_candidate_dsr(
        self,
        y_oof: pd.Series,
        candidate_oof_predictions: pd.Series,
        candidate_metrics: Dict[EvaluationMetric, float],
    ) -> Optional[Dict[str, Any]]:
        """단일 고정 파라미터 후보(K=1)에 대한 OOF DSR 리포트를 표본 요건 충족 시 산출합니다."""
        # 1. OverfitValidator 단일 호라이즌 기준 OOF 정합성 및 최소 위상 표본 요건 확인 후 K=1 DSR 계산
        validator_horizon: int = self.overfit_validator.forecast_horizon
        y_oof_values: np.ndarray = y_oof.to_numpy(dtype=np.float64)
        cand_oof_values: np.ndarray = candidate_oof_predictions.to_numpy(
            dtype=np.float64
        )
        if not (
            y_oof_values.shape[0] >= validator_horizon * MIN_PHASE_OBSERVATIONS
            and cand_oof_values.shape[0] == y_oof_values.shape[0]
            and np.all(np.isfinite(y_oof_values))
            and np.all(np.isfinite(cand_oof_values))
        ):
            return None

        candidate_sharpe: float = _compute_oof_signal_sharpe(
            y_oof_values=y_oof_values,
            oof_pred_values=cand_oof_values,
            forecast_horizon=validator_horizon,
            fallback_sharpe=float(
                candidate_metrics.get(EvaluationMetric.SIGNAL_SHARPE, 0.0)
            ),
        )
        return self.overfit_validator.evaluate_dsr(
            y_true=y_oof_values,
            y_pred=cand_oof_values,
            trial_sharpes=[candidate_sharpe],
        )

    def _audit_boundaries(
        self,
        best_params: Dict[str, Any],
        search_space: Dict[str, Dict[str, Any]],
    ) -> Tuple[pd.DataFrame, bool]:
        """최종 채택 파라미터의 탐색 공간 경계선 도달 현황 감사표를 생성합니다."""
        # 1. 수치형 파라미터가 탐색 하한 또는 상한에 근접·도달했는지 전수 검사
        audit_records: List[Dict[str, Any]] = []
        for param_name, spec in search_space.items():
            if param_name not in best_params or spec.get("type") == "categorical":
                continue

            optimal_val = best_params[param_name]
            low = spec.get("low")
            high = spec.get("high")

            is_lower_hit: bool = low is not None and (
                optimal_val <= low
                or bool(np.isclose(float(optimal_val), float(low), atol=1e-7))
            )
            is_upper_hit: bool = high is not None and (
                optimal_val >= high
                or bool(np.isclose(float(optimal_val), float(high), atol=1e-7))
            )
            if is_lower_hit or is_upper_hit:
                audit_records.append(
                    {
                        "알고리즘 (Algorithm)": self.model_name,
                        "파라미터 명칭": param_name,
                        "탐색 하한 (Low)": low,
                        "탐색 상한 (High)": high,
                        "최적 파라미터 값 (Optimal Value)": optimal_val,
                    }
                )

        # 2. 경계 도달 기록 유무에 따라 정형 감사 DataFrame과 불리언 플래그 반환
        columns: List[str] = [
            "알고리즘 (Algorithm)",
            "파라미터 명칭",
            "탐색 하한 (Low)",
            "탐색 상한 (High)",
            "최적 파라미터 값 (Optimal Value)",
        ]
        has_hits: bool = len(audit_records) > 0
        audit_df: pd.DataFrame = (
            pd.DataFrame(audit_records) if has_hits else pd.DataFrame(columns=columns)
        )
        return audit_df, has_hits

    def _build_trial_history_df(self, study: optuna.Study) -> pd.DataFrame:
        """전체 Trial 완료 이력을 추출하고 복합 스코어 기준 내림차순 랭킹표로 가공합니다."""
        # 1. 완료 상태 Trial의 번호, 점수, 파라미터 및 소요 시간 레코드 수집
        records: List[Dict[str, Any]] = []
        for trial in study.trials:
            if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
                continue

            row: Dict[str, Any] = {
                "Trial No": trial.number,
                "Composite Score": round(float(trial.value), 4),
            }
            row.update(trial.params)
            row["Duration (s)"] = (
                round(trial.duration.total_seconds(), 2) if trial.duration else 0.0
            )
            records.append(row)

        # 2. 복합 스코어 내림차순 정렬 후 1위부터 Rank 인덱스 부여
        history_df: pd.DataFrame = pd.DataFrame(records)
        if not history_df.empty:
            history_df.sort_values(
                by="Composite Score", ascending=False, inplace=True
            )
            history_df.reset_index(drop=True, inplace=True)
            history_df.index += 1
            history_df.index.name = "Rank"

        return history_df

    def _build_fold_stability_df(
        self,
        fold_details: List[Dict[str, float]],
        dsr: float,
    ) -> pd.DataFrame:
        """Fold별 복합 스코어 및 2계층(ML, Factor) 분산 안정성을 집계한 감사표를 생성합니다."""
        # 1. 빈 Fold 상세 이력 방어 후 차원별 평균·표준편차·안정성 지수 계산
        if not fold_details:
            return pd.DataFrame()

        df_folds: pd.DataFrame = pd.DataFrame(fold_details)
        records: List[Dict[str, Any]] = []
        for col in ("composite_score", "score_l1_ml", "score_l2_factor"):
            if col not in df_folds.columns:
                continue

            vals: np.ndarray = df_folds[col].to_numpy(dtype=np.float64)
            mean_v: float = float(np.mean(vals))
            std_v: float = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            stability_idx: float = float(mean_v / std_v) if std_v > 1e-6 else np.inf

            display_name: str = (
                "Composite Score"
                if col == "composite_score"
                else col.replace("score_", "").upper()
            )
            row: Dict[str, Any] = {"Metric Dimension": display_name}
            for fold_pos, fold_val in enumerate(vals, start=1):
                row[f"Fold {fold_pos}"] = float(fold_val)
            row["Mean (μ)"] = mean_v
            row["Std (σ)"] = std_v
            row["Stability Index (μ/σ)"] = stability_idx
            row["DSR"] = dsr if col == "composite_score" else np.nan
            records.append(row)

        # 2. 지표 차원을 인덱스로 설정해 안정성 감사표 반환
        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records).set_index("Metric Dimension")

    def _evaluate_cv_folds_detailed(
        self,
        model_params: Dict[str, Any],
        X_train: pd.DataFrame,
        y_train: pd.Series,
        target_std: float,
        use_early_stopping: bool = True,
    ) -> Tuple[
        float,
        Dict[EvaluationMetric, float],
        List[Dict[str, float]],
        List[int],
    ]:
        """최종 확정 파라미터로 Fold를 완전 순회해 안정성 감사용 세부 점수 및 최적 반복수를 사출합니다."""
        # 1. Fold별 집계 버퍼, 검증 길이 및 기본 인스턴스 파라미터 준비
        fold_metrics_collection: List[Dict[EvaluationMetric, float]] = []
        fold_scores: List[float] = []
        fold_rirs: List[float] = []
        fold_nrmses: List[float] = []
        fold_val_sizes: List[int] = []
        fold_details: List[Dict[str, float]] = []
        fold_best_iterations: List[int] = []

        safe_std: float = (
            target_std
            if (
                target_std > metrics.ZERO_VARIANCE_EPSILON
                and np.isfinite(target_std)
            )
            else 1.0
        )
        instantiation_params: Dict[str, Any] = model_params.copy()
        instantiation_params.setdefault("random_state", self.random_state)
        effective_horizon: int = max(
            1,
            int(getattr(self.splitter, "forecast_horizon", DEFAULT_FORECAST_HORIZON)),
        )

        # 2. Walk-Forward 각 Fold에 대해 Purged Inner Val 적합, best_iteration 추출, 계층 점수·RIR·NRMSE 산출
        for X_tr_fold, y_tr_fold, X_val_fold, y_val_fold in (
            self.splitter.split_walk_forward(X=X_train, y=y_train)
        ):
            fold_weights: np.ndarray = compute_decay_sample_weights(
                n_samples=len(X_tr_fold),
                half_life_days=self.half_life_days,
            )
            (
                fold_params,
                X_fit_tr,
                y_fit_tr,
                fit_weights,
                X_fit_val,
                y_fit_val,
            ) = _prepare_fold_fit_inputs(
                model_class=self.model_class,
                model_name=self.model_name,
                model_params=instantiation_params,
                X_tr_fold=X_tr_fold,
                y_tr_fold=y_tr_fold,
                fold_weights=fold_weights,
                forecast_horizon=effective_horizon,
                use_early_stopping=use_early_stopping,
            )
            fold_model: AbstractRegressor = self.model_class(**fold_params)
            fold_model.fit(
                X_train=X_fit_tr,
                y_train=y_fit_tr,
                X_val=X_fit_val,
                y_val=y_fit_val,
                sample_weight=fit_weights,
            )

            best_iter = _extract_best_iteration(fold_model=fold_model)
            if best_iter is not None:
                fold_best_iterations.append(int(best_iter) + 1)

            val_predictions: pd.Series = fold_model.predict(X_test=X_val_fold)
            fold_val_sizes.append(len(y_val_fold))
            eval_result = self.evaluator.evaluate_predictions(
                y_true=y_val_fold,
                y_pred=val_predictions,
                model_name=self.model_name,
                target_std=safe_std,
            )
            fold_metrics_collection.append(eval_result.metrics)
            fold_scores.append(eval_result.composite_score)
            val_rmse: float = float(
                eval_result.metrics.get(EvaluationMetric.RMSE, safe_std)
            )
            fold_rirs.append(
                _compute_fold_rir(
                    fold_model=fold_model,
                    X_tr_fold=X_fit_tr,
                    y_tr_fold=y_fit_tr,
                    y_val_fold=y_val_fold,
                    val_rmse=val_rmse,
                )
            )
            fold_nrmses.append(
                _compute_fold_nrmse(
                    y_val_fold=y_val_fold,
                    val_rmse=val_rmse,
                    target_std=safe_std,
                )
            )

            layer_scores = compute_layer_scores(
                metrics=eval_result.metrics,
                target_std=safe_std,
            )
            fold_details.append(
                {
                    "composite_score": float(eval_result.composite_score),
                    "score_l1_ml": layer_scores["score_l1_ml"],
                    "score_l2_factor": layer_scores["score_l2_factor"],
                }
            )

        # 3. 빈 폴드 시 4-튜플 계약을 엄격 준수해 반환
        if not fold_metrics_collection:
            return 0.0, {}, [], []

        # 4. _evaluate_cv_folds와 동일한 SSOT 집계·소프트 페널티 산식으로 최종 결과 반환
        robust_trial_score, averaged_metrics = _aggregate_fold_cv_scores(
            fold_metrics_collection=fold_metrics_collection,
            fold_scores=fold_scores,
            fold_rirs=fold_rirs,
            fold_nrmses=fold_nrmses,
            robustness_penalty_lambda=self.robustness_penalty_lambda,
            rir_threshold=self.rir_threshold,
            rir_weight=self.rir_weight,
            mdd_threshold=self.mdd_threshold,
            mdd_weight=self.mdd_weight,
            tstat_threshold=self.tstat_threshold,
            tstat_weight=self.tstat_weight,
            nrmse_threshold=self.nrmse_threshold,
            nrmse_weight=self.nrmse_weight,
            max_total_penalty=self.max_total_penalty,
            fold_val_sizes=fold_val_sizes,
            forecast_horizon=effective_horizon,
        )
        return (
            float(robust_trial_score),
            averaged_metrics,
            fold_details,
            fold_best_iterations,
        )


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _resolve_param(explicit_value: Any, config_value: Any) -> Any:
    """명시 인자가 전달되면 우선 적용하고, 미전달(_UNSET) 시 ModelConfig 설정값을 반환합니다."""
    # 1. 센티널 비교로 명시 인자와 미전달 상태를 엄격 구분
    return explicit_value if explicit_value is not _UNSET else config_value


def _validate_init_params(
    n_trials: Any,
    patience: Any,
    random_state: Any,
    timeout: Any,
    n_jobs: Any,
    half_life_days: Any,
    robustness_penalty_lambda: Any,
    rir_threshold: Any,
    rir_weight: Any,
    mdd_threshold: Any,
    mdd_weight: Any,
    tstat_threshold: Any,
    tstat_weight: Any,
    nrmse_threshold: Any,
    nrmse_weight: Any,
    max_total_penalty: Any,
    min_dsr_probability: Any,
    max_pbo: Any,
    warning_pbo: Any,
    pbo_n_subblocks: Any,
    bootstrap_block_size: Any,
    post_hpo_n_bootstraps: Any,
    bootstrap_method: Any,
    ci_alpha: Any,
    min_oob_ci_lower: Any,
    max_oob_loss_ratio: Any,
    top_k_candidates: Any,
    enable_pbo_auto_retry: Any,
    retry_n_trials_ratio: Any,
) -> str:
    """WalkForwardOptimizer 초기화 시 HPO·소프트 페널티·DSR·PBO·Bootstrap·Auto-Retry 파라미터를 Fail-Fast 검증합니다."""
    # 1. HPO 실행 제어 정수 파라미터 및 시간 감쇠 반감기 검증
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError(f"n_trials must be an integer >= 1, got {n_trials!r}.")
    if patience is not None and (
        isinstance(patience, bool) or not isinstance(patience, int) or patience < 0
    ):
        raise ValueError(
            f"patience must be None or an integer >= 0, got {patience!r}."
        )
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(f"random_state must be an integer, got {random_state!r}.")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not np.isfinite(float(timeout))
        or float(timeout) <= 0.0
    ):
        raise ValueError(
            f"timeout must be None or a positive finite float, got {timeout!r}."
        )
    if (
        isinstance(n_jobs, bool)
        or not isinstance(n_jobs, int)
        or not (n_jobs == -1 or n_jobs >= 1)
    ):
        raise ValueError(
            f"n_jobs must be -1 or an integer >= 1, got {n_jobs!r}."
        )
    if (
        isinstance(half_life_days, bool)
        or not isinstance(half_life_days, (int, float))
        or not np.isfinite(float(half_life_days))
        or float(half_life_days) <= 0.0
    ):
        raise ValueError(
            f"half_life_days must be a positive finite float, got {half_life_days!r}."
        )
    if (
        isinstance(top_k_candidates, bool)
        or not isinstance(top_k_candidates, int)
        or top_k_candidates < 1
    ):
        raise ValueError(
            f"top_k_candidates must be an integer >= 1, got {top_k_candidates!r}."
        )
    if not isinstance(enable_pbo_auto_retry, bool):
        raise ValueError(
            f"enable_pbo_auto_retry must be a bool, got {enable_pbo_auto_retry!r}."
        )
    if (
        isinstance(retry_n_trials_ratio, bool)
        or not isinstance(retry_n_trials_ratio, (int, float))
        or not np.isfinite(float(retry_n_trials_ratio))
        or not (0.0 < float(retry_n_trials_ratio) <= 1.0)
    ):
        raise ValueError(
            "retry_n_trials_ratio must be a finite float in (0.0, 1.0], "
            f"got {retry_n_trials_ratio!r}."
        )

    # 2. 소프트 페널티 가중치·임계치·상한 유한성 및 방향별 범위 검증(tstat_threshold == 0.0 허용)
    non_negative_penalties: Tuple[Tuple[str, Any], ...] = (
        ("robustness_penalty_lambda", robustness_penalty_lambda),
        ("rir_weight", rir_weight),
        ("mdd_weight", mdd_weight),
        ("tstat_threshold", tstat_threshold),
        ("tstat_weight", tstat_weight),
        ("nrmse_weight", nrmse_weight),
        ("max_total_penalty", max_total_penalty),
    )
    for field_name, field_value in non_negative_penalties:
        if (
            isinstance(field_value, bool)
            or not isinstance(field_value, (int, float))
            or not np.isfinite(float(field_value))
            or float(field_value) < 0.0
        ):
            raise ValueError(
                f"{field_name} must be a non-negative finite float, got {field_value!r}."
            )

    if (
        isinstance(rir_threshold, bool)
        or not isinstance(rir_threshold, (int, float))
        or not np.isfinite(float(rir_threshold))
        or float(rir_threshold) <= 0.0
    ):
        raise ValueError(
            f"rir_threshold must be a positive finite float, got {rir_threshold!r}."
        )
    if (
        isinstance(nrmse_threshold, bool)
        or not isinstance(nrmse_threshold, (int, float))
        or not np.isfinite(float(nrmse_threshold))
        or float(nrmse_threshold) <= 0.0
    ):
        raise ValueError(
            f"nrmse_threshold must be a positive finite float, got {nrmse_threshold!r}."
        )
    if (
        isinstance(mdd_threshold, bool)
        or not isinstance(mdd_threshold, (int, float))
        or not np.isfinite(float(mdd_threshold))
        or not (0.0 < float(mdd_threshold) <= 1.0)
    ):
        raise ValueError(
            f"mdd_threshold must be a finite float in (0.0, 1.0], got {mdd_threshold!r}."
        )

    # 3. OOF DSR 및 CSCV PBO 과적합 게이트 파라미터 검증
    if (
        isinstance(min_dsr_probability, bool)
        or not isinstance(min_dsr_probability, (int, float))
        or not np.isfinite(float(min_dsr_probability))
        or not (0.0 < float(min_dsr_probability) < 1.0)
    ):
        raise ValueError(
            f"min_dsr_probability must be a finite float in (0.0, 1.0), got {min_dsr_probability!r}."
        )
    if (
        isinstance(warning_pbo, bool)
        or isinstance(max_pbo, bool)
        or not isinstance(warning_pbo, (int, float))
        or not isinstance(max_pbo, (int, float))
        or not np.isfinite(float(warning_pbo))
        or not np.isfinite(float(max_pbo))
        or not (0.0 < float(warning_pbo) < float(max_pbo) < 1.0)
    ):
        raise ValueError(
            "warning_pbo and max_pbo must be finite floats satisfying "
            f"0 < warning_pbo < max_pbo < 1, got warning_pbo={warning_pbo!r}, max_pbo={max_pbo!r}."
        )
    if (
        isinstance(pbo_n_subblocks, bool)
        or not isinstance(pbo_n_subblocks, int)
        or not (MIN_SUBBLOCKS <= pbo_n_subblocks <= MAX_SUBBLOCKS)
        or (pbo_n_subblocks % 2 != 0)
    ):
        raise ValueError(
            f"pbo_n_subblocks must be an even integer in [{MIN_SUBBLOCKS}, {MAX_SUBBLOCKS}], "
            f"got {pbo_n_subblocks!r}."
        )

    # 4. Purged Block Bootstrap 분할 및 OOB 강건성 검증 파라미터 검증
    if (
        isinstance(bootstrap_block_size, bool)
        or not isinstance(bootstrap_block_size, int)
        or bootstrap_block_size < MIN_BLOCK_SIZE
    ):
        raise ValueError(
            f"bootstrap_block_size must be an integer >= {MIN_BLOCK_SIZE}, "
            f"got {bootstrap_block_size!r}."
        )
    if (
        isinstance(post_hpo_n_bootstraps, bool)
        or not isinstance(post_hpo_n_bootstraps, int)
        or post_hpo_n_bootstraps < 1
    ):
        raise ValueError(
            f"post_hpo_n_bootstraps must be an integer >= 1, got {post_hpo_n_bootstraps!r}."
        )
    if not isinstance(bootstrap_method, str):
        raise ValueError(
            f"bootstrap_method must be one of {SUPPORTED_BOOTSTRAP_METHODS}, got {bootstrap_method!r}."
        )
    normalized_method: str = bootstrap_method.strip().lower()
    if normalized_method not in SUPPORTED_BOOTSTRAP_METHODS:
        raise ValueError(
            f"bootstrap_method must be one of {SUPPORTED_BOOTSTRAP_METHODS}, got {bootstrap_method!r}."
        )
    if (
        isinstance(ci_alpha, bool)
        or not isinstance(ci_alpha, (int, float))
        or not np.isfinite(float(ci_alpha))
        or not (0.0 < float(ci_alpha) < 1.0)
    ):
        raise ValueError(
            f"ci_alpha must be a finite float in (0.0, 1.0), got {ci_alpha!r}."
        )
    if (
        isinstance(min_oob_ci_lower, bool)
        or not isinstance(min_oob_ci_lower, (int, float))
        or not np.isfinite(float(min_oob_ci_lower))
    ):
        raise ValueError(
            f"min_oob_ci_lower must be a finite float, got {min_oob_ci_lower!r}."
        )
    if (
        isinstance(max_oob_loss_ratio, bool)
        or not isinstance(max_oob_loss_ratio, (int, float))
        or not np.isfinite(float(max_oob_loss_ratio))
        or not (0.0 <= float(max_oob_loss_ratio) <= 1.0)
    ):
        raise ValueError(
            f"max_oob_loss_ratio must be a finite float in [0.0, 1.0], got {max_oob_loss_ratio!r}."
        )

    return normalized_method


def _collect_ordered_trial_sharpes(
    completed_trials: Sequence[optuna.trial.FrozenTrial],
    trial_sharpe_map: Dict[int, float],
) -> Tuple[float, ...]:
    """완료된 Trial들을 Trial 번호순으로 정렬해 결정론적이고 유한한 누적 샤프 튜플을 추출합니다."""
    # 1. 병렬 완료 순서와 무관하게 Trial 번호 오름차순으로 유한 샤프 추출(누락 시 user_attrs 유한 검증 폴백)
    ordered_sharpes: List[float] = []
    for trial in sorted(completed_trials, key=lambda t: t.number):
        mapped_sharpe: Optional[float] = trial_sharpe_map.get(trial.number)
        if mapped_sharpe is not None and np.isfinite(float(mapped_sharpe)):
            ordered_sharpes.append(float(mapped_sharpe))
            continue

        raw_attr_sharpe: Any = trial.user_attrs.get("metrics", {}).get(
            EvaluationMetric.SIGNAL_SHARPE.value,
            0.0,
        )
        try:
            fallback_val: float = float(raw_attr_sharpe)
        except (TypeError, ValueError):
            fallback_val = 0.0
        ordered_sharpes.append(fallback_val if np.isfinite(fallback_val) else 0.0)

    return tuple(ordered_sharpes)


# 하위 호환 별칭: 기존 내부 심볼(_compute_decay_sample_weights) 직접 참조 호출부 보호
_compute_decay_sample_weights = compute_decay_sample_weights


def _align_fold_prediction_series(
    val_predictions: Any,
    y_val_fold: pd.Series,
    model_name: str,
) -> pd.Series:
    """Fold 검증 예측값을 y_val_fold 인덱스에 정렬된 float64 Series로 정규화합니다."""
    # 1. Series 입력 시 인덱스 일치 여부를 확인하고 불일치하면 y_val_fold 인덱스로 정렬
    if isinstance(val_predictions, pd.Series):
        if val_predictions.index.equals(y_val_fold.index):
            aligned = val_predictions.astype(np.float64, copy=True)
            aligned.name = model_name
            return aligned
        return pd.Series(
            val_predictions.to_numpy(dtype=np.float64).ravel(),
            index=y_val_fold.index,
            name=model_name,
        )

    # 2. 배열 입력은 1차원 평탄화 후 y_val_fold 인덱스를 바인딩해 반환
    return pd.Series(
        np.asarray(val_predictions, dtype=np.float64).ravel(),
        index=y_val_fold.index,
        name=model_name,
    )


def _compute_fold_rir(
    fold_model: AbstractRegressor,
    X_tr_fold: pd.DataFrame,
    y_tr_fold: pd.Series,
    y_val_fold: pd.Series,
    val_rmse: float,
) -> float:
    """단일 Fold의 타깃 표준편차 정규화 잔차 팽창비(NRMSE_val / max(0.5, NRMSE_train))를 산출합니다."""
    # 1. 학습 Fold 예측 오차(RMSE) 및 학습·검증 타깃 표준편차 계산(Series/ndarray 모두 허용)
    tr_predictions = fold_model.predict(X_test=X_tr_fold)
    tr_true_values: np.ndarray = np.asarray(y_tr_fold, dtype=np.float64).ravel()
    tr_pred_values: np.ndarray = np.asarray(
        tr_predictions, dtype=np.float64
    ).ravel()
    tr_rmse: float = float(np.sqrt(np.mean((tr_true_values - tr_pred_values) ** 2)))
    tr_std_raw: float = float(y_tr_fold.std(ddof=1)) if len(y_tr_fold) > 1 else 0.0
    val_std_raw: float = float(y_val_fold.std(ddof=1)) if len(y_val_fold) > 1 else 0.0
    tr_std: float = (
        tr_std_raw
        if (tr_std_raw > metrics.ZERO_VARIANCE_EPSILON and np.isfinite(tr_std_raw))
        else 1.0
    )
    val_std: float = (
        val_std_raw
        if (val_std_raw > metrics.ZERO_VARIANCE_EPSILON and np.isfinite(val_std_raw))
        else 1.0
    )

    # 2. 트리 모델 과적합 수렴(Train NRMSE -> 0) 시 분모 붕괴 방어 하한(0.5) 적용 후 RIR 반환
    tr_nrmse: float = tr_rmse / tr_std
    val_nrmse: float = float(val_rmse) / val_std
    return float(val_nrmse / max(0.5, tr_nrmse))


def _compute_retry_n_trials(
    n_trials: int,
    retry_n_trials_ratio: float,
) -> int:
    """1차 탐색 예산과 비율로부터 Auto-Retry 1회 재탐색에 배정할 Trial 수를 산출합니다."""
    # 1. 1차 예산이 MIN_RETRY_TRIALS 미만이면 축소 없이 원 예산을 유지하고, 이상이면 최소 MIN_RETRY_TRIALS 보장
    if n_trials < MIN_RETRY_TRIALS:
        return int(n_trials)
    return max(MIN_RETRY_TRIALS, int(round(n_trials * retry_n_trials_ratio)))


def _collect_completed_trials(
    study: optuna.Study,
) -> List[optuna.trial.FrozenTrial]:
    """Study에서 유한 점수로 정상 완료된 Trial 목록을 점수 내림차순으로 정렬해 반환합니다."""
    # 1. COMPLETE 상태 및 유한 점수 조건을 만족하는 Trial만 필터링해 내림차순 정렬
    return sorted(
        [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
            and np.isfinite(float(trial.value))
        ],
        key=lambda trial: float(trial.value),
        reverse=True,
    )


def _compute_fold_nrmse(
    y_val_fold: pd.Series,
    val_rmse: float,
    target_std: float,
) -> float:
    """단일 검증 Fold의 타깃 표준편차 대비 정규화 오차(NRMSE = val_rmse / val_target_std)를 산출합니다."""
    # 1. 검증 Fold 표본 표준편차(ddof=1)를 우선 사용하고 IEEE-754 영분산 잡음 이하·비유한 시 target_std 또는 1.0으로 방어함
    val_std_raw: float = (
        float(y_val_fold.std(ddof=1)) if len(y_val_fold) > 1 else 0.0
    )
    if val_std_raw > metrics.ZERO_VARIANCE_EPSILON and np.isfinite(val_std_raw):
        effective_val_std: float = val_std_raw
    elif target_std > metrics.ZERO_VARIANCE_EPSILON and np.isfinite(target_std):
        effective_val_std = float(target_std)
    else:
        effective_val_std = 1.0

    # 2. 정규화 검증 오차(NRMSE) 산출 후 반환
    return float(val_rmse) / effective_val_std


def _is_dl_regressor_class(model_class: Type[AbstractRegressor]) -> bool:
    """전달된 모델 클래스가 PyTorch 기반 AbstractDLRegressor 하위 클래스인지 지연 확인합니다."""
    # 1. ML 전용 경로에서 불필요한 PyTorch 선로드 및 OpenMP 충돌을 피하기 위해 로드된 모듈만 조회
    dl_module = sys.modules.get("src.model.core.base.abstract_dl_regressor")
    if dl_module is None:
        return False
    dl_base_cls = getattr(dl_module, "AbstractDLRegressor", None)
    return (
        isinstance(dl_base_cls, type)
        and isinstance(model_class, type)
        and issubclass(model_class, dl_base_cls)
    )


def _uses_early_stopping(
    model_class: Type[AbstractRegressor],
    model_params: Dict[str, Any],
) -> bool:
    """모델 계열과 파라미터 구성을 바탕으로 Purged Inner Validation 조기 종료 필요 여부를 판별합니다."""
    # 1. PyTorch 딥러닝 모델(AbstractDLRegressor)이거나 유효한 early_stopping_rounds가 지정된 경우만 True 반환
    if _is_dl_regressor_class(model_class):
        return True
    early_stopping_rounds: Any = model_params.get("early_stopping_rounds")
    return (
        early_stopping_rounds is not None
        and not isinstance(early_stopping_rounds, bool)
        and isinstance(early_stopping_rounds, (int, float))
        and float(early_stopping_rounds) > 0.0
    )


def _split_inner_purged_validation(
    X_tr_fold: pd.DataFrame,
    y_tr_fold: pd.Series,
    fold_weights: np.ndarray,
    forecast_horizon: int,
    val_ratio: float = 0.15,
) -> Tuple[
    pd.DataFrame,
    pd.Series,
    np.ndarray,
    Optional[pd.DataFrame],
    Optional[pd.Series],
]:
    """학습 Fold 말단에서 Purged Gap(forecast_horizon)을 격리한 조기 종료용 Inner Validation을 분리합니다."""
    # 1. 최소 학습·Purged Gap·Inner Val 행 수 조건 미달 시 누수 방지를 위해 X_val=None으로 안전 폴백
    gap: int = max(0, int(forecast_horizon))
    n_samples: int = len(X_tr_fold)
    if n_samples < MIN_INNER_TRAIN_SAMPLES + gap + MIN_INNER_VAL_SAMPLES:
        return X_tr_fold, y_tr_fold, fold_weights, None, None

    # 2. 말단 val_size를 Inner Val로 떼고 직전 gap행을 폐기한 뒤 잔여 학습 가중치 평균을 1.0으로 재정규화
    raw_val_size: int = max(MIN_INNER_VAL_SAMPLES, int(n_samples * val_ratio))
    val_size: int = min(raw_val_size, n_samples - gap - MIN_INNER_TRAIN_SAMPLES)
    train_end: int = n_samples - val_size - gap
    val_start: int = n_samples - val_size

    X_inner_tr: pd.DataFrame = X_tr_fold.iloc[:train_end]
    y_inner_tr: pd.Series = y_tr_fold.iloc[:train_end]
    X_inner_val: pd.DataFrame = X_tr_fold.iloc[val_start:]
    y_inner_val: pd.Series = y_tr_fold.iloc[val_start:]

    raw_inner_weights: np.ndarray = np.asarray(
        fold_weights[:train_end], dtype=np.float64
    )
    mean_inner_weight: float = float(np.mean(raw_inner_weights))
    inner_weights: np.ndarray = (
        raw_inner_weights / mean_inner_weight
        if (mean_inner_weight > 0.0 and np.isfinite(mean_inner_weight))
        else raw_inner_weights
    )
    return X_inner_tr, y_inner_tr, inner_weights, X_inner_val, y_inner_val


def _prepare_fold_fit_inputs(
    model_class: Type[AbstractRegressor],
    model_name: str,
    model_params: Dict[str, Any],
    X_tr_fold: pd.DataFrame,
    y_tr_fold: pd.Series,
    fold_weights: np.ndarray,
    forecast_horizon: int,
    use_early_stopping: bool,
) -> Tuple[
    Dict[str, Any],
    pd.DataFrame,
    pd.Series,
    np.ndarray,
    Optional[pd.DataFrame],
    Optional[pd.Series],
]:
    """Fold 적합용 파라미터(부스팅 조기 종료 일관 주입 포함)와 누수 차단 Purged Inner Val 분할을 준비합니다."""
    # 1. 조기 종료 비활성 모드(Default CV 및 Default 폴백)에서는 ML/DL 무관 X_tr_fold 100% + X_val=None 보장
    fold_params: Dict[str, Any] = model_params.copy()
    if not use_early_stopping:
        fold_params.pop("early_stopping_rounds", None)
        return fold_params, X_tr_fold, y_tr_fold, fold_weights, None, None

    # 2. 부스팅 모델의 조기 종료 조건을 대소문자 무관 판별로 HPO OOF 평가와 Detailed CV 간 일관 적용
    class_name_lower: str = getattr(model_class, "__name__", "").lower()
    model_name_lower: str = model_name.lower()
    is_boosting: bool = (
        "xgboost" in model_name_lower
        or "catboost" in model_name_lower
        or "xgboost" in class_name_lower
        or "catboost" in class_name_lower
    )
    if is_boosting and "early_stopping_rounds" not in fold_params:
        fold_params["early_stopping_rounds"] = 20

    # 3. 조기 종료 비대상 모델(ElasticNet, RandomForest 등)은 X_tr_fold 100%와 X_val=None으로 학습
    if not _uses_early_stopping(
        model_class=model_class,
        model_params=fold_params,
    ):
        return fold_params, X_tr_fold, y_tr_fold, fold_weights, None, None

    # 4. 조기 종료 활성 모델은 Purged Inner Val 분리 후 소표본 폴백(X_val=None) 시 조기 종료 인자를 안전 제거
    (
        X_fit_tr,
        y_fit_tr,
        fit_weights,
        X_fit_val,
        y_fit_val,
    ) = _split_inner_purged_validation(
        X_tr_fold=X_tr_fold,
        y_tr_fold=y_tr_fold,
        fold_weights=fold_weights,
        forecast_horizon=forecast_horizon,
    )
    if X_fit_val is None:
        fold_params.pop("early_stopping_rounds", None)
    return fold_params, X_fit_tr, y_fit_tr, fit_weights, X_fit_val, y_fit_val


def _resolve_iteration_param_key(
    model_class: Type[AbstractRegressor],
    model_name: str,
    refit_params: Dict[str, Any],
    search_space: Dict[str, Dict[str, Any]],
) -> str:
    """모델 계열과 파라미터 규격에 따라 최적 반복수를 주입할 하이퍼파라미터 키를 결정합니다."""
    # 1. CatBoost("iterations") -> DL("max_epochs") -> 기본 트리/부스팅("n_estimators") 순으로 대소문자 무관 판별
    class_name_lower: str = getattr(model_class, "__name__", "").lower()
    model_name_lower: str = model_name.lower()
    if (
        "iterations" in refit_params
        or "iterations" in search_space
        or "catboost" in model_name_lower
        or "catboost" in class_name_lower
    ):
        return "iterations"
    if (
        _is_dl_regressor_class(model_class)
        or "max_epochs" in refit_params
        or "max_epochs" in search_space
    ):
        return "max_epochs"
    return "n_estimators"


def _resolve_frozen_pred_std(
    selected_oof: Optional[pd.Series],
    best_model: AbstractRegressor,
    X_train: pd.DataFrame,
) -> float:
    """Out-of-Sample 포지션 스케일링용 예측 표준편차를 OOF 우선, 퇴화 시 In-Sample 폴백으로 동결합니다."""
    # 1. 유효한 OOF 예측 시계열이 존재하면 표본 표준편차(ddof=1)를 최우선 채택
    if selected_oof is not None:
        oof_values: np.ndarray = selected_oof.to_numpy(dtype=np.float64).ravel()
        if len(oof_values) > 1 and bool(np.all(np.isfinite(oof_values))):
            oof_std: float = float(np.std(oof_values, ddof=1))
            if oof_std > metrics.ZERO_VARIANCE_EPSILON and np.isfinite(oof_std):
                return oof_std

    # 2. OOF 예측이 부재하거나 영분산·비유한으로 퇴화한 경우 In-Sample 예측 표준편차로 폴백
    in_sample_predictions = best_model.predict(X_test=X_train)
    in_sample_values: np.ndarray = np.asarray(
        in_sample_predictions, dtype=np.float64
    ).ravel()
    if len(in_sample_values) > 1 and bool(np.all(np.isfinite(in_sample_values))):
        in_sample_std: float = float(np.std(in_sample_values, ddof=1))
        if (
            in_sample_std > metrics.ZERO_VARIANCE_EPSILON
            and np.isfinite(in_sample_std)
        ):
            return in_sample_std
    return 1.0


def _aggregate_fold_cv_scores(
    fold_metrics_collection: Sequence[Dict[EvaluationMetric, float]],
    fold_scores: Sequence[float],
    fold_rirs: Sequence[float],
    fold_nrmses: Sequence[float],
    robustness_penalty_lambda: float,
    rir_threshold: float,
    rir_weight: float,
    mdd_threshold: float,
    mdd_weight: float,
    tstat_threshold: float,
    tstat_weight: float,
    nrmse_threshold: float,
    nrmse_weight: float,
    max_total_penalty: float,
    fold_val_sizes: Sequence[int] = (),
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
) -> Tuple[float, Dict[EvaluationMetric, float]]:
    """Fold별 10대 지표를 평균 집계하고 하방 변동성 및 4대 소프트 배리어 페널티를 반영한 최종 점수를 산출합니다."""
    # 1. Fold별 10대 지표 산술 평균 산출 및 비중첩 유효 자유도 기반 Student-t 양측 p-value 재산출
    averaged_metrics: Dict[EvaluationMetric, float] = {}
    for metric_enum in EvaluationMetric:
        if metric_enum == EvaluationMetric.FACTOR_P_VAL:
            continue
        values = [
            f_map[metric_enum]
            for f_map in fold_metrics_collection
            if metric_enum in f_map
        ]
        averaged_metrics[metric_enum] = float(np.mean(values)) if values else 0.0

    avg_t_stat: float = averaged_metrics.get(EvaluationMetric.FACTOR_T_STAT, 0.0)
    avg_fold_val_len: int = (
        int(round(float(np.mean(fold_val_sizes)))) if fold_val_sizes else 0
    )
    effective_n_fold: int = avg_fold_val_len // max(1, int(forecast_horizon))
    df_effective: int = max(2, effective_n_fold - 1)
    averaged_metrics[EvaluationMetric.FACTOR_P_VAL] = float(
        2.0 * stats.t.sf(np.abs(avg_t_stat), df=df_effective)
    )

    # 2. Fold 실현 스코어 산술 평균(base_score)과 소르티노형 하방 편차 계산
    fold_scores_arr: np.ndarray = np.asarray(fold_scores, dtype=np.float64)
    base_score: float = (
        float(np.mean(fold_scores_arr)) if len(fold_scores_arr) > 0 else 0.0
    )
    downside_diff: np.ndarray = np.minimum(0.0, fold_scores_arr - base_score)
    downside_std: float = float(np.sqrt(np.mean(downside_diff**2)))

    # 3. RIR·MDD·t-stat·NRMSE 4대 소프트 페널티 합산 (tstat_threshold <= 0.0 영나눗셈 원천 차단)
    mean_rir: float = float(np.mean(fold_rirs)) if fold_rirs else 1.0
    rir_penalty: float = max(0.0, (mean_rir - rir_threshold) * rir_weight)

    avg_mdd: float = averaged_metrics.get(EvaluationMetric.MDD, 0.0)
    mdd_penalty: float = max(0.0, avg_mdd - mdd_threshold) * mdd_weight

    if tstat_threshold > 0.0:
        tstat_penalty: float = (
            max(0.0, (tstat_threshold - avg_t_stat) / tstat_threshold)
            * tstat_weight
        )
    else:
        tstat_penalty = 0.0

    mean_nrmse: float = float(np.mean(fold_nrmses)) if fold_nrmses else 0.0
    nrmse_penalty: float = max(0.0, (mean_nrmse - nrmse_threshold) * nrmse_weight)

    total_penalty: float = min(
        max_total_penalty,
        rir_penalty + mdd_penalty + tstat_penalty + nrmse_penalty,
    )
    robust_trial_score: float = (
        base_score - (robustness_penalty_lambda * downside_std) - total_penalty
    )
    return float(robust_trial_score), averaged_metrics


def _compute_oof_signal_sharpe(
    y_oof_values: np.ndarray,
    oof_pred_values: np.ndarray,
    forecast_horizon: int,
    fallback_sharpe: float,
) -> float:
    """결합된 OOF 시계열에서 DSR과 동일 척도의 연율화 signal_sharpe를 안전 산출합니다."""
    # 1. 유효한 OOF 시계열 쌍이 존재하면 evaluation.metrics SSOT로 연율화 샤프 직접 계산
    if (
        y_oof_values.size > 0
        and oof_pred_values.size == y_oof_values.size
        and np.all(np.isfinite(y_oof_values))
        and np.all(np.isfinite(oof_pred_values))
    ):
        computed_sharpe: float = float(
            metrics.signal_sharpe(
                y_true=y_oof_values,
                y_pred=oof_pred_values,
                holding_period=forecast_horizon,
                annual_days=ANNUAL_TRADING_DAYS,
            )
        )
        if np.isfinite(computed_sharpe):
            return computed_sharpe
        return 0.0

    # 2. OOF 시계열이 비어 있거나 비유한한 경우 유한 폴백 샤프 또는 0.0 반환
    return float(fallback_sharpe) if np.isfinite(fallback_sharpe) else 0.0


def _extract_trial_metrics(
    trial: optuna.trial.FrozenTrial,
) -> Dict[EvaluationMetric, float]:
    """Optuna Trial user_attrs에 저장된 지표 맵을 EvaluationMetric Enum 키로 복원합니다."""
    # 1. 문자열 지표 키를 표준 EvaluationMetric Enum 키로 변환
    raw_metrics: Dict[str, float] = trial.user_attrs.get("metrics", {})
    return {EvaluationMetric(k): float(v) for k, v in raw_metrics.items()}


def _extract_best_iteration(fold_model: AbstractRegressor) -> Optional[int]:
    """래퍼 및 내부 추정기 속성에서 조기 종료 최적 반복수(best_iteration)를 안전 추출합니다."""
    # 1. 내부 추정기 후보 객체를 명시적 is not None 기준으로 식별
    inner_estimator: Any = fold_model
    for estimator_attr in ("_model", "model", "_estimator", "estimator"):
        candidate_estimator = getattr(fold_model, estimator_attr, None)
        if candidate_estimator is not None:
            inner_estimator = candidate_estimator
            break

    # 2. best_iteration == 0 누락 방지를 위해 명시적 is not None 순회로 최초 유효 반복수 반환
    for target_obj in (fold_model, inner_estimator):
        for iter_attr in ("best_iteration_", "best_iteration"):
            candidate_iter = getattr(target_obj, iter_attr, None)
            if candidate_iter is not None:
                return int(candidate_iter)
    return None


class _EarlyStoppingCallback:
    """목적함수(Composite Score) 개선 정체 시 불필요한 Walk-Forward CV 반복을 조기 차단하는 콜백."""

    def __init__(self, patience: int) -> None:
        """조기 종료 허용 연속 미개선 Trial 수와 내부 스레드 잠금을 초기화합니다."""
        # 1. 허용 인내 횟수, 최고점 추적 상태 및 병렬 안전 잠금 초기화
        self.patience: int = patience
        self.best_score: Optional[float] = None
        self.no_improvement_count: int = 0
        self._lock: threading.Lock = threading.Lock()

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        """각 Trial 완료 시점에 최고 스코어 갱신 여부를 스레드 안전하게 판정하고 조기 탈출을 트리거합니다."""
        # 1. 비활성화·결측·비유한(NaN/Inf) 점수 Trial 스킵 후 최고점 대비 정체 횟수 갱신
        if self.patience <= 0 or trial.value is None:
            return

        current_score: float = float(trial.value)
        if not np.isfinite(current_score):
            return

        with self._lock:
            if self.best_score is None or current_score > self.best_score:
                self.best_score = current_score
                self.no_improvement_count = 0
            else:
                self.no_improvement_count += 1
                if self.no_improvement_count >= self.patience:
                    study.stop()
