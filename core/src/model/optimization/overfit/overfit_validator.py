"""과적합 검증 코어 3종(CSCV PBO, OOF DSR, Purged Block Bootstrap)의 무상태 설정 바인딩 파사드를 제공합니다."""

from dataclasses import dataclass
import logging
from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd

from src.config.schemas.model.model import ModelConfig
from src.config.schemas.model.validation import (
    DEFAULT_BOOTSTRAP_BLOCK_SIZE,
    DEFAULT_BOOTSTRAP_COUNT,
    DEFAULT_BOOTSTRAP_METHOD,
    DEFAULT_CI_ALPHA,
    DEFAULT_MAX_OOB_LOSS_RATIO,
    DEFAULT_MAX_PBO,
    DEFAULT_MIN_DSR_PROBABILITY,
    DEFAULT_MIN_OOB_CI_LOWER,
    DEFAULT_N_SUBBLOCKS,
    DEFAULT_WARNING_PBO,
    MAX_SUBBLOCKS,
    MIN_SUBBLOCKS,
)
from src.dataset.block_bootstrap import (
    DEFAULT_RANDOM_STATE,
    MIN_BLOCK_SIZE,
    SUPPORTED_BOOTSTRAP_METHODS,
    generate_block_bootstrap_splits,
)
from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON
from src.exceptions import DatasetSplitExecutionError
from src.model.evaluation import metrics
from src.model.evaluation.criteria import Weights
from src.model.optimization.overfit._validation import (
    validate_aligned_1d_and_2d,
    validate_bool,
    validate_finite_float,
    validate_int,
    validate_optional_callable,
    validate_pbo_thresholds,
)
from src.model.optimization.overfit.overfit_bootstrap import (
    MIN_OOB_METRICS_SAMPLES,
    evaluate_bootstrap_overfit,
)
from src.model.optimization.overfit.overfit_oof_dsr import evaluate_oof_dsr_overfit
from src.model.optimization.overfit.overfit_pbo import (
    DEFAULT_SUBBLOCK_NRMSE_THRESHOLD,
    DEFAULT_SUBBLOCK_NRMSE_WEIGHT,
    MIN_PBO_TRIALS,
    evaluate_cscv_pbo_overfit,
)
from src.model.optimization.overfit.types import (
    BootstrapReport,
    DsrReport,
    DualGuardResult,
    PboReport,
)

# ==============================================================================
# Constants & Configuration
# ==============================================================================
logger: logging.Logger = logging.getLogger(__name__)  # 과적합 파사드 구조화 로거 인스턴스
DEFAULT_PBO_DEDUPLICATE_TOL: float = 1e-10  # PBO 평가 시 중복 수렴 Trial 열 제거용 기본 L_inf 허용 오차


# ==============================================================================
# Public API Classes
# ==============================================================================
@dataclass(frozen=True)
class OverfitValidator:
    """과적합 검증 정책(DSR·PBO·Purged Bootstrap)을 불변 바인딩하는 무상태(Stateless) 파사드.

    내부에 가변 캐시나 락을 두지 않으며, 부트스트랩 분할(``bootstrap_splits``)과 기준선
    OOB 점수(``baseline_oob_scores``) 캐시 수명주기는 호출부가 명시적 인자·반환값으로 제어합니다.

    Attributes:
        min_dsr_probability (float): 비과적합 판정을 위한 최소 요구 DSR 확률 ``(0, 1)``.
        max_pbo (float): 과적합 확정 판정을 위한 최대 허용 PBO 확률 ``(0, 1)``.
        warning_pbo (float): 과적합 주의 경고 발령 PBO 확률 ``(0, max_pbo)``.
        pbo_n_subblocks (int): CSCV 시계열 짝수 서브블록 개수 ``[MIN_SUBBLOCKS, MAX_SUBBLOCKS]``.
        block_size (int): 블록 부트스트랩 단일 블록 길이(영업일, ``>= 2``).
        n_bootstraps (int): 탐색 루프 중 부트스트랩 반복 횟수(``>= 1``).
        post_hpo_n_bootstraps (int): Post-HPO 사후 정밀 검증 부트스트랩 반복 횟수(``>= 1``).
        bootstrap_method (str): 블록 리샘플링 알고리즘 (``'mbb'`` 또는 ``'cbb'``).
        ci_alpha (float): Purged OOB 하위 신뢰구간 유의수준 ``(0, 1)``.
        min_oob_ci_lower (float): Purged OOB 신뢰구간 하한 최소 허용 기준선.
        max_oob_loss_ratio (float): 기준선 대비 Purged OOB 열위 허용 최대 분할 비율 ``[0, 1]``.
        forecast_horizon (int): 타깃 예측 호라이즌 및 경계 퍼지 산출 기준 영업일 수(``>= 1``).
        metric_weights (Optional[Weights]): 복합 스코어 2계층 가중치 (``None`` 시 기본 ``Weights()`` 바인딩).
        nrmse_weight (float): PBO 기본 서브블록 스코어러 NRMSE 초과 페널티 가중치(``>= 0``).
        nrmse_threshold (float): PBO 기본 서브블록 스코어러 NRMSE 페널티 임계치(``> 0``).
        deduplicate_tol (Optional[float]): PBO 중복 Trial 열 제거용 ``L_inf`` 허용 오차(``None`` 또는 ``> 0``).
        random_state (int): 블록 부트스트랩 분할 재현성 비음수 정수 난수 시드(``>= 0``).
    """

    min_dsr_probability: float = DEFAULT_MIN_DSR_PROBABILITY
    max_pbo: float = DEFAULT_MAX_PBO
    warning_pbo: float = DEFAULT_WARNING_PBO
    pbo_n_subblocks: int = DEFAULT_N_SUBBLOCKS
    block_size: int = DEFAULT_BOOTSTRAP_BLOCK_SIZE
    n_bootstraps: int = DEFAULT_BOOTSTRAP_COUNT
    post_hpo_n_bootstraps: int = DEFAULT_BOOTSTRAP_COUNT
    bootstrap_method: str = DEFAULT_BOOTSTRAP_METHOD
    ci_alpha: float = DEFAULT_CI_ALPHA
    min_oob_ci_lower: float = DEFAULT_MIN_OOB_CI_LOWER
    max_oob_loss_ratio: float = DEFAULT_MAX_OOB_LOSS_RATIO
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON
    metric_weights: Optional[Weights] = None
    nrmse_weight: float = DEFAULT_SUBBLOCK_NRMSE_WEIGHT
    nrmse_threshold: float = DEFAULT_SUBBLOCK_NRMSE_THRESHOLD
    deduplicate_tol: Optional[float] = DEFAULT_PBO_DEDUPLICATE_TOL
    random_state: int = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        """생성 시점 불변 설정 경계값을 일괄 검증하고 표준 스칼라·가중치 타입으로 정규화합니다."""
        # 1. 모든 불변 바인딩 설정 파라미터의 타입·경계값 선제 검증 및 정규화
        normalized = _validate_and_normalize_validator_config(
            min_dsr_probability=self.min_dsr_probability,
            max_pbo=self.max_pbo,
            warning_pbo=self.warning_pbo,
            pbo_n_subblocks=self.pbo_n_subblocks,
            block_size=self.block_size,
            n_bootstraps=self.n_bootstraps,
            post_hpo_n_bootstraps=self.post_hpo_n_bootstraps,
            bootstrap_method=self.bootstrap_method,
            ci_alpha=self.ci_alpha,
            min_oob_ci_lower=self.min_oob_ci_lower,
            max_oob_loss_ratio=self.max_oob_loss_ratio,
            forecast_horizon=self.forecast_horizon,
            metric_weights=self.metric_weights,
            nrmse_weight=self.nrmse_weight,
            nrmse_threshold=self.nrmse_threshold,
            deduplicate_tol=self.deduplicate_tol,
            random_state=self.random_state,
        )

        # 2. frozen dataclass 불변 슬롯에 검증·정규화된 최종 값 확정 바인딩
        for field_name, field_value in normalized.items():
            object.__setattr__(self, field_name, field_value)

    @classmethod
    def from_config(
        cls,
        model_config: Optional[ModelConfig] = None,
        *,
        forecast_horizon: Optional[int] = None,
        metric_weights: Optional[Weights] = None,
        nrmse_weight: Optional[float] = None,
        nrmse_threshold: Optional[float] = None,
        deduplicate_tol: Optional[float] = DEFAULT_PBO_DEDUPLICATE_TOL,
        random_state: Optional[int] = None,
    ) -> "OverfitValidator":
        """``ModelConfig`` 스키마와 선택적 런타임 오버라이드로부터 ``OverfitValidator``를 생성합니다.

        Args:
            model_config (Optional[ModelConfig]): 검증 완료된 모델 도메인 설정 스키마.
                ``None``이면 validation·optimization SSOT 기본값으로 초기화합니다.
            forecast_horizon (Optional[int]): 예측 호라이즌 오버라이드 (``None`` 시 스키마 또는 기본값).
            metric_weights (Optional[Weights]): 복합 스코어 가중치 오버라이드 (``None`` 시 스키마 또는 기본 ``Weights()``).
            nrmse_weight (Optional[float]): PBO NRMSE 페널티 가중치 오버라이드.
            nrmse_threshold (Optional[float]): PBO NRMSE 페널티 임계치 오버라이드.
            deduplicate_tol (Optional[float]): PBO 중복 Trial 열 제거 허용 오차
                (``None`` 명시 시 중복 제거 비활성, 기본값 ``DEFAULT_PBO_DEDUPLICATE_TOL``).
            random_state (Optional[int]): 부트스트랩 비음수 정수 난수 시드(``>= 0``) 오버라이드.
                미지정(``None``) 시 ``explicit random_state`` > ``optimization.hpo.random_state`` >
                ``optimization.ensemble.random_state`` > ``DEFAULT_RANDOM_STATE`` 우선순위로 해석하며
                명시적 ``0`` 시드를 보존합니다.

        Returns:
            OverfitValidator: 불변 설정이 검증·바인딩된 무상태 과적합 검증 파사드 인스턴스.

        Raises:
            TypeError: ``model_config``가 ``ModelConfig`` 인스턴스 또는 ``None``이 아니거나,
                ``metric_weights``가 ``Weights`` 인스턴스 또는 ``None``이 아닌 경우 발생.
            ValueError: 오버라이드 파라미터가 허용 경계값을 벗어난 경우 발생.
        """
        # 1. model_config 미제공 시 SSOT 기본값과 명시적 오버라이드만으로 조립
        if model_config is None:
            return cls(
                forecast_horizon=(
                    forecast_horizon
                    if forecast_horizon is not None
                    else DEFAULT_FORECAST_HORIZON
                ),
                metric_weights=(
                    metric_weights if metric_weights is not None else Weights()
                ),
                nrmse_weight=(
                    nrmse_weight
                    if nrmse_weight is not None
                    else DEFAULT_SUBBLOCK_NRMSE_WEIGHT
                ),
                nrmse_threshold=(
                    nrmse_threshold
                    if nrmse_threshold is not None
                    else DEFAULT_SUBBLOCK_NRMSE_THRESHOLD
                ),
                deduplicate_tol=deduplicate_tol,
                random_state=(
                    random_state
                    if random_state is not None
                    else DEFAULT_RANDOM_STATE
                ),
            )

        # 2. model_config 타입 무결성 확인
        if not isinstance(model_config, ModelConfig):
            raise TypeError(
                "model_config must be a ModelConfig instance or None, "
                f"got {type(model_config).__name__}."
            )

        # 3. validation·evaluation·optimization SSOT 필드 추출 및 명시적 오버라이드 우선 결합
        val_cfg = model_config.validation
        eval_cfg = model_config.evaluation
        opt_cfg = model_config.optimization

        resolved_weights: Weights = (
            metric_weights
            if metric_weights is not None
            else Weights(
                layer_1_ml=eval_cfg.weights.layer_1_ml,
                layer_2_factor=eval_cfg.weights.layer_2_factor,
            )
        )
        schema_nrmse_threshold: float = (
            opt_cfg.soft_penalty.nrmse_threshold
            if opt_cfg.soft_penalty.nrmse_threshold is not None
            else eval_cfg.ml_validity_gate.max_rmse_ratio
        )
        resolved_random_state: int = _resolve_seed_from_config(
            explicit_random_state=random_state,
            hpo_seed=opt_cfg.hpo.random_state,
            ensemble_seed=opt_cfg.ensemble.random_state,
        )

        return cls(
            min_dsr_probability=val_cfg.dsr.min_probability,
            max_pbo=val_cfg.pbo.max_pbo,
            warning_pbo=val_cfg.pbo.warning_pbo,
            pbo_n_subblocks=val_cfg.pbo.n_subblocks,
            block_size=val_cfg.bootstrap.block_size,
            n_bootstraps=val_cfg.bootstrap.n_bootstraps,
            post_hpo_n_bootstraps=val_cfg.bootstrap.post_hpo_n_bootstraps,
            bootstrap_method=val_cfg.bootstrap.method,
            ci_alpha=val_cfg.bootstrap.ci_alpha,
            min_oob_ci_lower=val_cfg.bootstrap.min_oob_ci_lower,
            max_oob_loss_ratio=val_cfg.bootstrap.max_oob_loss_ratio,
            forecast_horizon=(
                forecast_horizon
                if forecast_horizon is not None
                else opt_cfg.cv.forecast_horizon
            ),
            metric_weights=resolved_weights,
            nrmse_weight=(
                nrmse_weight
                if nrmse_weight is not None
                else opt_cfg.soft_penalty.nrmse_weight
            ),
            nrmse_threshold=(
                nrmse_threshold
                if nrmse_threshold is not None
                else schema_nrmse_threshold
            ),
            deduplicate_tol=deduplicate_tol,
            random_state=resolved_random_state,
        )

    def resolve_min_oob_samples(self) -> int:
        """기본 경량 지표(Rank IC) 무결성을 보장하는 최소 요구 Purged OOB 관측치 수를 반환합니다.

        Returns:
            int: ``max(MIN_OOB_METRICS_SAMPLES, self.forecast_horizon * 2)`` 계산 결과.
        """
        # 1. 고정 하한(MIN_OOB_METRICS_SAMPLES)과 호라이즌 2배 중 큰 값을 최소 요구 표본으로 확정
        return max(MIN_OOB_METRICS_SAMPLES, self.forecast_horizon * 2)

    def prepare_bootstrap_splits(
        self,
        n_observations: int,
        *,
        for_post_hpo: bool = False,
        safe_skip: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Purged 블록 부트스트랩 분할 딕셔너리를 생성하며 선택적으로 표본 부족 시 안전 스킵합니다.

        ``n_observations`` 타입·비음수 정수 여부와 불리언 플래그는 ``safe_skip``과 무관하게
        항상 Fail-Fast 검증하며, 유효한 소표본으로 인해 최소 Purged OOB를 확보할 수 없거나
        ``DatasetSplitExecutionError``가 발생한 경우에만 ``safe_skip=True`` 시 경고 로그 후 ``None``을 반환합니다.

        Args:
            n_observations (int): 분할 대상 OOF 시계열 관측치 수(``N >= 0``).
            for_post_hpo (bool): ``True``이면 ``post_hpo_n_bootstraps``를, ``False``이면
                ``n_bootstraps``를 반복 횟수로 적용합니다. 기본값은 ``False``.
            safe_skip (bool): ``True``이면 유효한 소표본 미달이나 ``DatasetSplitExecutionError``
                발생 시 경고 로그를 남기고 ``None``을 반환합니다. ``False``이면 예외를 전파합니다.

        Returns:
            Optional[Dict[str, Any]]: 생성된 블록 부트스트랩 분할 패키지 딕셔너리.
                ``safe_skip=True``에서 소표본으로 분할 생성이 불가능하면 ``None``.

        Raises:
            ValueError: ``n_observations``가 0 이상의 정수가 아니거나 ``for_post_hpo``/``safe_skip``이
                ``bool``이 아닌 경우(``safe_skip`` 여부와 무관하게 항상 발생).
            DatasetSplitExecutionError: ``safe_skip=False``이고 블록·퍼지 조건상 분할 생성 불가 시 발생.
        """
        # 1. 입력 관측치 수(비음수 정수)와 불리언 제어 플래그를 safe_skip 여부와 무관하게 선제 검증
        sample_count: int = validate_int(
            n_observations,
            "n_observations",
            min_value=0,
            active_logger=logger,
        )
        validate_bool(for_post_hpo, "for_post_hpo", active_logger=logger)
        validate_bool(safe_skip, "safe_skip", active_logger=logger)

        # 2. 최소 요구 Purged OOB 표본 수 및 탐색·Post-HPO 모드별 반복 횟수 확정
        required_min_oob: int = self.resolve_min_oob_samples()
        active_n_bootstraps: int = (
            self.post_hpo_n_bootstraps if for_post_hpo else self.n_bootstraps
        )

        # 3. safe_skip 활성화 시 유효한 소표본의 최소 요건 미달을 선제 감지해 경고 로깅 후 안전 스킵
        if safe_skip and sample_count < required_min_oob:
            logger.warning(
                "OOF 표본(%d)이 Purged 블록 부트스트랩 최소 요건(%d) 미달로 분할 생성을 안전 스킵합니다.",
                sample_count,
                required_min_oob,
            )
            return None

        # 4. 블록 부트스트랩 분할 생성 실행 및 DatasetSplitExecutionError에 한정한 safe_skip 처리
        try:
            return dict(
                generate_block_bootstrap_splits(
                    n_observations=sample_count,
                    block_size=self.block_size,
                    forecast_horizon=self.forecast_horizon,
                    n_bootstraps=active_n_bootstraps,
                    bootstrap_method=self.bootstrap_method,
                    min_oob_observations=required_min_oob,
                    random_state=self.random_state,
                )
            )
        except DatasetSplitExecutionError as exc:
            if safe_skip:
                logger.warning(
                    "Purged 블록 부트스트랩 분할 생성 불가로 검증을 안전 스킵합니다: %s",
                    exc,
                )
                return None
            raise

    def evaluate_pbo(
        self,
        y_true: Union[pd.Series, np.ndarray],
        trial_predictions: Union[pd.DataFrame, np.ndarray],
        *,
        target_std: float = 1.0,
        scorer: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
        safe_skip: bool = False,
    ) -> Optional[PboReport]:
        """바인딩된 설정과 자동 산출된 경계 Purge 갭으로 CSCV PBO 과적합 평가를 수행합니다.

        표본 수가 충분하면 ``effective_purge_gap = max(0, self.forecast_horizon - 1)``을 자동 적용하고,
        최소 서브블록 표본 조건을 충족하지 못하면 ``0``으로 안전 완화합니다. 입력 정합성 오류
        (인덱스 불일치, NaN/Inf 오염, 1D/2D 차원·행 길이 불일치, 무효 ``target_std``/``scorer``)는
        ``safe_skip``과 무관하게 항상 ``ValueError``를 발생시키며, 정합 입력의 최소 시행(``K < 2``)
        또는 최소 표본 미달에 대해서만 ``safe_skip=True`` 시 ``None``으로 스킵합니다.

        Args:
            y_true (Union[pd.Series, np.ndarray]): 실현 타깃 1차원 시계열, shape ``(N,)``.
            trial_predictions (Union[pd.DataFrame, np.ndarray]): 후보 시행별 예측 2차원 행렬,
                shape ``(N, K)``.
            target_std (float): 기본 스코어러 NRMSE 분모 폴백용 타깃 표준편차(``> 0.0``). 기본값 ``1.0``.
            scorer (Optional[Callable[[np.ndarray, np.ndarray], float]]): 선택적 커스텀 스코어러.
            safe_skip (bool): ``True``이면 정합 입력의 최소 시행(``K < 2``) 또는 최소 표본 미달 시
                경고 로그를 기록하고 ``None``을 반환합니다. ``False``이면 예외를 전파합니다.

        Returns:
            Optional[PboReport]: CSCV PBO 평가 결과 리포트 (``safe_skip=True`` 스킵 시 ``None``).

        Raises:
            ValueError: 입력 차원·인덱스·유한성·``target_std``·``scorer``·``safe_skip`` 정합성이
                위배되거나, ``safe_skip=False``에서 시행 수(``K < 2``) 또는 표본 수가 부족할 때 발생.
        """
        # 1. safe_skip 여부와 무관하게 파라미터·배열 차원·인덱스·유한성 정합성을 선제 검증(Fail-Fast)
        validate_bool(safe_skip, "safe_skip", active_logger=logger)
        validate_finite_float(
            target_std,
            "target_std",
            min_value=0.0,
            min_inclusive=False,
            active_logger=logger,
        )
        validate_optional_callable(scorer, "scorer", active_logger=logger)
        y_true_values, trial_pred_matrix = validate_aligned_1d_and_2d(
            y_true,
            trial_predictions,
            y_name="y_true",
            matrix_name="trial_predictions",
            active_logger=logger,
        )

        # 2. 정합 입력에 대해 최소 시행 수(K >= 2) 및 최소 서브블록 표본 요건 확인
        n_samples: int = int(y_true_values.shape[0])
        n_trials: int = int(trial_pred_matrix.shape[1])
        has_custom_scorer: bool = scorer is not None
        min_subblock_samples: int = (
            2
            if has_custom_scorer
            else self.forecast_horizon * metrics.MIN_RANK_IC_SAMPLES
        )
        min_pbo_samples: int = MIN_SUBBLOCKS * min_subblock_samples

        if safe_skip and (n_trials < MIN_PBO_TRIALS or n_samples < min_pbo_samples):
            logger.warning(
                "CSCV PBO 최소 요건 미달로 감사를 안전 스킵합니다 "
                "(K=%d [min=%d], N=%d [min=%d]).",
                n_trials,
                MIN_PBO_TRIALS,
                n_samples,
                min_pbo_samples,
            )
            return None

        # 3. 표본 크기에 따라 경계 Purge 갭(max(0, h - 1) vs 0) 자동 산출
        effective_purge_gap: int = _resolve_pbo_purge_gap(
            n_samples=n_samples,
            min_subblock_samples=min_subblock_samples,
            forecast_horizon=self.forecast_horizon,
        )

        # 4. 바인딩된 PBO·NRMSE·중복 제거 정책을 일관 전달해 평가 실행 (예외 침묵 없이 직접 반환)
        return evaluate_cscv_pbo_overfit(
            y_true=y_true_values,
            trial_predictions=trial_pred_matrix,
            n_subblocks=self.pbo_n_subblocks,
            max_pbo=self.max_pbo,
            warning_pbo=self.warning_pbo,
            scorer=scorer,
            forecast_horizon=self.forecast_horizon,
            metric_weights=self.metric_weights,
            target_std=target_std,
            purge_gap=effective_purge_gap,
            nrmse_weight=self.nrmse_weight,
            nrmse_threshold=self.nrmse_threshold,
            deduplicate_tol=self.deduplicate_tol,
        )

    def evaluate_dsr(
        self,
        y_true: Union[pd.Series, np.ndarray],
        y_pred: Union[pd.Series, np.ndarray],
        trial_sharpes: Union[Sequence[float], np.ndarray, pd.Series],
        *,
        pred_std: Optional[float] = None,
    ) -> DsrReport:
        """바인딩된 호라이즌 및 최소 DSR 확률 정책으로 OOF DSR 과적합 평가를 수행합니다.

        Args:
            y_true (Union[pd.Series, np.ndarray]): 실현 OOF 타깃 수익률 1차원 시계열.
            y_pred (Union[pd.Series, np.ndarray]): 후보 OOF 예측 1차원 시계열.
            trial_sharpes (Union[Sequence[float], np.ndarray, pd.Series]): 누적 연율화 샤프 이력.
            pred_std (Optional[float]): 외부 동결 예측 표준편차(``> 0.0``). ``None`` 시 위상별 표준편차 사용.

        Returns:
            DsrReport: OOF DSR 과적합 평가 결과 리포트.

        Raises:
            ValueError: 시계열 정합성, 유효 비중첩 표본 수, 누적 샤프 또는 ``pred_std``가 유효하지 않을 때 발생.
        """
        # 1. 바인딩된 forecast_horizon·min_dsr_probability를 OOF DSR 코어에 위임
        return evaluate_oof_dsr_overfit(
            y_true=y_true,
            y_pred=y_pred,
            trial_sharpes=trial_sharpes,
            forecast_horizon=self.forecast_horizon,
            min_dsr_probability=self.min_dsr_probability,
            pred_std=pred_std,
        )

    def evaluate_candidate_dual_guard(
        self,
        y_true: Union[pd.Series, np.ndarray],
        candidate_predictions: Union[pd.Series, np.ndarray],
        trial_sharpes: Optional[
            Union[Sequence[float], np.ndarray, pd.Series]
        ] = None,
        *,
        bootstrap_splits: Optional[Dict[str, Any]] = None,
        baseline_predictions: Optional[Union[pd.Series, np.ndarray]] = None,
        baseline_oob_scores: Optional[np.ndarray] = None,
        target_std: float = 1.0,
        pred_std: Optional[float] = None,
        run_dsr: bool = True,
        run_bootstrap: bool = True,
        skip_split_validation: bool = False,
    ) -> DualGuardResult:
        """경량 OOF DSR 통과 후보에만 Purged 블록 부트스트랩을 단락 실행하는 이중 가드레일을 수행합니다.

        Args:
            y_true (Union[pd.Series, np.ndarray]): 실현 OOF 타깃 1차원 시계열.
            candidate_predictions (Union[pd.Series, np.ndarray]): 후보 모델·앙상블 OOF 예측 시계열.
            trial_sharpes (Optional[Union[Sequence[float], np.ndarray, pd.Series]]): 누적 연율화
                샤프 이력. ``run_dsr=True``일 때 필수이며, ``run_dsr=False``이면 생략(``None``)할 수 있습니다.
            bootstrap_splits (Optional[Dict[str, Any]]): 사전 생성된 Purged 블록 부트스트랩 분할.
                ``None``이면 부트스트랩 단계를 실행하지 않습니다.
            baseline_predictions (Optional[Union[pd.Series, np.ndarray]]): 기준선 OOF 예측 시계열
                (``baseline_oob_scores``가 ``None``이고 부트스트랩이 실행될 때 필요).
            baseline_oob_scores (Optional[np.ndarray]): 호출부가 유지하는 캐싱된 기준선 OOB 점수 배열.
            target_std (float): 기본 스코어러 전달용 타깃 표준편차(``> 0.0``). 기본값 ``1.0``.
            pred_std (Optional[float]): OOF DSR 산출용 외부 동결 예측 표준편차.
            run_dsr (bool): OOF DSR 단계 실행 여부. 기본값 ``True``.
            run_bootstrap (bool): Purged 블록 부트스트랩 단계 실행 허용 여부. 기본값 ``True``.
            skip_split_validation (bool): 사전 검증된 불변 ``bootstrap_splits`` 재사용 시 마스크 순회
                검증 생략 여부. 기본값은 ``False``(Fail-Closed).

        Returns:
            DualGuardResult: 단락 이중 가드레일 통합 판정, 개별 리포트 및 갱신된 ``baseline_oob_scores``.

        Raises:
            ValueError: 제어 플래그가 ``bool``이 아니거나, ``run_dsr=True``에서 ``trial_sharpes``가
                ``None``이거나, 실행 대상 단계(DSR 또는 Bootstrap)의 입력 정합성이 위배될 때 발생.
        """
        # 1. 제어 플래그(bool) 검증 및 1차 경량 OOF DSR 평가 수행(run_dsr=True 시)
        validate_bool(run_dsr, "run_dsr", active_logger=logger)
        validate_bool(run_bootstrap, "run_bootstrap", active_logger=logger)
        validate_bool(
            skip_split_validation,
            "skip_split_validation",
            active_logger=logger,
        )

        dsr_report: Optional[DsrReport] = None
        dsr_is_overfit: bool = False
        if run_dsr:
            if trial_sharpes is None:
                error_message = (
                    "trial_sharpes must be provided when run_dsr is True."
                )
                logger.error(error_message)
                raise ValueError(error_message)
            dsr_report = self.evaluate_dsr(
                y_true=y_true,
                y_pred=candidate_predictions,
                trial_sharpes=trial_sharpes,
                pred_std=pred_std,
            )
            dsr_is_overfit = bool(dsr_report["is_overfit"])

        # 2. DSR 비과적합·run_bootstrap=True·분할 존재 시에만 고비용 Purged 부트스트랩 단락 실행
        bootstrap_report: Optional[BootstrapReport] = None
        bootstrap_is_overfit: bool = False
        resolved_baseline_oob_scores: Optional[np.ndarray] = baseline_oob_scores

        if run_bootstrap and (not dsr_is_overfit) and (bootstrap_splits is not None):
            bootstrap_report = evaluate_bootstrap_overfit(
                y_true=y_true,
                candidate_predictions=candidate_predictions,
                baseline_predictions=(
                    baseline_predictions
                    if resolved_baseline_oob_scores is None
                    else None
                ),
                bootstrap_splits=bootstrap_splits,
                baseline_oob_scores=resolved_baseline_oob_scores,
                forecast_horizon=self.forecast_horizon,
                ci_alpha=self.ci_alpha,
                min_oob_ci_lower=self.min_oob_ci_lower,
                max_oob_loss_ratio=self.max_oob_loss_ratio,
                metric_weights=self.metric_weights,
                target_std=target_std,
                block_size=self.block_size,
                n_bootstraps=self.n_bootstraps,
                bootstrap_method=self.bootstrap_method,
                random_state=self.random_state,
                skip_split_validation=skip_split_validation,
            )
            resolved_baseline_oob_scores = bootstrap_report["baseline_oob_scores"]
            bootstrap_is_overfit = bool(bootstrap_report["is_overfit"])

        # 3. 이중 가드레일 통합 판정 및 호출부 재사용용 기준선 OOB 점수 캐시 반환
        return {
            "is_overfit": bool(dsr_is_overfit or bootstrap_is_overfit),
            "dsr_is_overfit": dsr_is_overfit,
            "bootstrap_is_overfit": bootstrap_is_overfit,
            "dsr_report": dsr_report,
            "bootstrap_report": bootstrap_report,
            "baseline_oob_scores": resolved_baseline_oob_scores,
        }


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_and_normalize_validator_config(
    *,
    min_dsr_probability: Any,
    max_pbo: Any,
    warning_pbo: Any,
    pbo_n_subblocks: Any,
    block_size: Any,
    n_bootstraps: Any,
    post_hpo_n_bootstraps: Any,
    bootstrap_method: Any,
    ci_alpha: Any,
    min_oob_ci_lower: Any,
    max_oob_loss_ratio: Any,
    forecast_horizon: Any,
    metric_weights: Any,
    nrmse_weight: Any,
    nrmse_threshold: Any,
    deduplicate_tol: Any,
    random_state: Any,
) -> Dict[str, Any]:
    """OverfitValidator 생성 파라미터의 경계값을 검증하고 정규화된 필드 딕셔너리를 반환합니다."""
    # 1. DSR·PBO 임계치 및 서브블록·정수 분할 파라미터 검증
    resolved_min_dsr = validate_finite_float(
        min_dsr_probability,
        "min_dsr_probability",
        min_value=0.0,
        max_value=1.0,
        min_inclusive=False,
        max_inclusive=False,
        active_logger=logger,
    )
    resolved_warning_pbo, resolved_max_pbo = validate_pbo_thresholds(
        warning_pbo=warning_pbo,
        max_pbo=max_pbo,
        active_logger=logger,
    )
    resolved_pbo_subblocks = validate_int(
        pbo_n_subblocks,
        "pbo_n_subblocks",
        min_value=MIN_SUBBLOCKS,
        max_value=MAX_SUBBLOCKS,
        even=True,
        active_logger=logger,
    )
    resolved_block_size = validate_int(
        block_size,
        "block_size",
        min_value=MIN_BLOCK_SIZE,
        active_logger=logger,
    )
    resolved_n_bootstraps = validate_int(
        n_bootstraps,
        "n_bootstraps",
        min_value=1,
        active_logger=logger,
    )
    resolved_post_hpo_bootstraps = validate_int(
        post_hpo_n_bootstraps,
        "post_hpo_n_bootstraps",
        min_value=1,
        active_logger=logger,
    )
    resolved_horizon = validate_int(
        forecast_horizon,
        "forecast_horizon",
        min_value=1,
        active_logger=logger,
    )
    resolved_random_state = validate_int(
        random_state,
        "random_state",
        min_value=0,
        active_logger=logger,
    )

    # 2. 부트스트랩 알고리즘·신뢰구간·NRMSE·중복 제거 허용 오차 및 가중치 타입 검증
    if (
        not isinstance(bootstrap_method, str)
        or bootstrap_method.strip().lower() not in SUPPORTED_BOOTSTRAP_METHODS
    ):
        error_message = (
            f"bootstrap_method must be one of {SUPPORTED_BOOTSTRAP_METHODS}, "
            f"got {bootstrap_method!r}."
        )
        logger.error(error_message)
        raise ValueError(error_message)
    resolved_method: str = bootstrap_method.strip().lower()

    resolved_ci_alpha = validate_finite_float(
        ci_alpha,
        "ci_alpha",
        min_value=0.0,
        max_value=1.0,
        min_inclusive=False,
        max_inclusive=False,
        active_logger=logger,
    )
    resolved_min_oob_ci_lower = validate_finite_float(
        min_oob_ci_lower,
        "min_oob_ci_lower",
        active_logger=logger,
    )
    resolved_max_oob_loss_ratio = validate_finite_float(
        max_oob_loss_ratio,
        "max_oob_loss_ratio",
        min_value=0.0,
        max_value=1.0,
        min_inclusive=True,
        max_inclusive=True,
        active_logger=logger,
    )
    resolved_nrmse_weight = validate_finite_float(
        nrmse_weight,
        "nrmse_weight",
        min_value=0.0,
        min_inclusive=True,
        active_logger=logger,
    )
    resolved_nrmse_threshold = validate_finite_float(
        nrmse_threshold,
        "nrmse_threshold",
        min_value=0.0,
        min_inclusive=False,
        active_logger=logger,
    )
    resolved_deduplicate_tol: Optional[float] = (
        validate_finite_float(
            deduplicate_tol,
            "deduplicate_tol",
            min_value=0.0,
            min_inclusive=False,
            active_logger=logger,
        )
        if deduplicate_tol is not None
        else None
    )

    if metric_weights is None:
        resolved_weights: Weights = Weights()
    elif isinstance(metric_weights, Weights):
        resolved_weights = metric_weights
    else:
        raise TypeError(
            "metric_weights must be a Weights instance or None, "
            f"got {type(metric_weights).__name__}."
        )

    return {
        "min_dsr_probability": resolved_min_dsr,
        "max_pbo": resolved_max_pbo,
        "warning_pbo": resolved_warning_pbo,
        "pbo_n_subblocks": resolved_pbo_subblocks,
        "block_size": resolved_block_size,
        "n_bootstraps": resolved_n_bootstraps,
        "post_hpo_n_bootstraps": resolved_post_hpo_bootstraps,
        "bootstrap_method": resolved_method,
        "ci_alpha": resolved_ci_alpha,
        "min_oob_ci_lower": resolved_min_oob_ci_lower,
        "max_oob_loss_ratio": resolved_max_oob_loss_ratio,
        "forecast_horizon": resolved_horizon,
        "metric_weights": resolved_weights,
        "nrmse_weight": resolved_nrmse_weight,
        "nrmse_threshold": resolved_nrmse_threshold,
        "deduplicate_tol": resolved_deduplicate_tol,
        "random_state": resolved_random_state,
    }


def _resolve_seed_from_config(
    *,
    explicit_random_state: Optional[int],
    hpo_seed: Optional[int],
    ensemble_seed: Optional[int],
) -> int:
    """명시적 오버라이드·HPO 시드·앙상블 시드·기본 시드 순으로 난수 시드를 결정합니다."""
    # 1. 명시 0 보존을 위해 falsy 검사 대신 None 비교로 우선순위 해석
    if explicit_random_state is not None:
        return explicit_random_state
    if hpo_seed is not None:
        return hpo_seed
    if ensemble_seed is not None:
        return ensemble_seed
    return DEFAULT_RANDOM_STATE


def _resolve_pbo_purge_gap(
    *,
    n_samples: int,
    min_subblock_samples: int,
    forecast_horizon: int,
) -> int:
    """표본 수와 최소 서브블록 크기 제약에 따라 CSCV 경계 Purge 갭(h-1 또는 0)을 산출합니다."""
    # 1. 최소 블록 크기에 candidate_purge_gap(h-1)을 더한 4개 블록 수용 가능 여부 판단
    candidate_purge_gap: int = max(0, forecast_horizon - 1)
    if n_samples >= MIN_SUBBLOCKS * (min_subblock_samples + candidate_purge_gap):
        return candidate_purge_gap
    return 0
