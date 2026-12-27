"""과적합 검증(PBO, OOF DSR, Purged Bootstrap, 이중 가드레일) 리포트의 경량 TypedDict 계약을 정의합니다."""

from typing import Any, Dict, Optional, TypedDict

import numpy as np


# ==============================================================================
# Public API Classes
# ==============================================================================
class PboReport(TypedDict):
    """CSCV 기반 Probability of Backtest Overfitting(PBO) 평가 결과 딕셔너리 계약.

    Attributes:
        is_overfit (bool): 과적합 확정 여부 (``pbo > max_pbo``).
        is_warning (bool): 과적합 주의 경고 여부 (``pbo > warning_pbo``).
        pbo (float): IS 1등 시행이 OOS 중앙값 이하(``logit <= 0``)로 하락한 조합 비율 ``[0.0, 1.0]``.
        max_pbo (float): 판정에 적용된 과적합 확정 PBO 임계치.
        warning_pbo (float): 판정에 적용된 과적합 경고 PBO 임계치.
        n_subblocks (int): 실제 적용된 짝수 시계열 서브블록 개수(``S``).
        n_combinations (int): 평가된 CSCV 대칭 분할 조합 총 개수 ``C(S, S/2)``.
        n_trials (int): 중복 정제 후 실제 평가에 투입된 유효 후보 시행 개수(``K``).
        median_logit (float): 전체 조합 로짓 분포의 중앙값.
        logits (np.ndarray): 조합별 OOS 상대 순위 로짓 1차원 배열, shape ``(C,)``, ``float64``.
        oos_relative_ranks (np.ndarray): 조합별 IS 1등 시행의 OOS 상대 순위 ``w_c``,
            shape ``(C,)``, ``float64``.
    """

    is_overfit: bool
    is_warning: bool
    pbo: float
    max_pbo: float
    warning_pbo: float
    n_subblocks: int
    n_combinations: int
    n_trials: int
    median_logit: float
    logits: np.ndarray
    oos_relative_ranks: np.ndarray


class DsrReport(TypedDict):
    """OOF Deflated Sharpe Ratio(DSR) 다중검정 보정 과적합 평가 결과 딕셔너리 계약.

    Attributes:
        is_overfit (bool): 과적합 위험 판정 여부 (``dsr_probability < min_dsr_probability``).
        dsr_probability (float): 다중검정 및 비정규성 보정 후 귀무 기준선 초과 확률 ``[0.0, 1.0]``.
        candidate_sharpe (float): 보유 주기(``h``영업일) 척도로 환산된 후보 전략 샤프 지수.
        expected_max_sharpe (float): 극단치 이론 기반 보유 주기 척도 귀무 기대 최대 샤프(``SR_0``).
        num_trials (int): 선택 편향 보정에 반영된 총 누적 탐색 시행 횟수(``K``).
        effective_sample_size (int): 중첩 자기상관을 제거한 비중첩 유효 표본 수(``floor(N / h)``).
    """

    is_overfit: bool
    dsr_probability: float
    candidate_sharpe: float
    expected_max_sharpe: float
    num_trials: int
    effective_sample_size: int


class BootstrapReport(TypedDict):
    """Purged 블록 부트스트랩 OOB 강건성 평가 및 캐시 결과 딕셔너리 계약.

    Attributes:
        is_overfit (bool): 3중 과적합 기각 조건 중 하나 이상 해당 여부.
        mean_oob_score (float): 후보 조합의 분할 평균 Purged OOB 점수.
        oob_ci_lower (float): 후보 Purged OOB 점수 분포의 하위 ``ci_alpha`` 분위수.
        oob_loss_ratio (float): 기준선 대비 Purged OOB 열위 분할 비율 ``[0.0, 1.0]``.
        ci_alpha (float): 하위 신뢰구간 산출에 적용된 분위수 파라미터.
        oob_scores (np.ndarray): 분할별 후보 Purged OOB 점수 배열, shape ``(B,)``.
        baseline_oob_scores (np.ndarray): 후속 반복 재사용용 기준선 Purged OOB 점수 배열, shape ``(B,)``.
        bootstrap_splits (Dict[str, Any]): 검증에 사용된 블록 부트스트랩 분할 딕셔너리 사본.
        n_splits (int): 검증에 사용된 블록 부트스트랩 총 분할 횟수(``B``).
    """

    is_overfit: bool
    mean_oob_score: float
    oob_ci_lower: float
    oob_loss_ratio: float
    ci_alpha: float
    oob_scores: np.ndarray
    baseline_oob_scores: np.ndarray
    bootstrap_splits: Dict[str, Any]
    n_splits: int


class DualGuardResult(TypedDict):
    """OOF DSR + Purged 블록 부트스트랩 단락(Short-Circuit) 이중 과적합 방어 결과 계약.

    Attributes:
        is_overfit (bool): DSR 또는 Bootstrap 중 하나 이상 과적합 판정 시 ``True``.
        dsr_is_overfit (bool): OOF DSR 단계 과적합 판정 여부 (미실행 시 ``False``).
        bootstrap_is_overfit (bool): Purged 블록 부트스트랩 단계 과적합 판정 여부 (미실행 시 ``False``).
        dsr_report (Optional[DsrReport]): OOF DSR 평가 리포트 (미실행 시 ``None``).
        bootstrap_report (Optional[BootstrapReport]): Purged 블록 부트스트랩 평가 리포트 (미실행 시 ``None``).
        baseline_oob_scores (Optional[np.ndarray]): 최초 부트스트랩 실행 시 지연 산출되거나
            기존 주입값을 보존한 기준선 Purged OOB 점수 캐시 배열.
    """

    is_overfit: bool
    dsr_is_overfit: bool
    bootstrap_is_overfit: bool
    dsr_report: Optional[DsrReport]
    bootstrap_report: Optional[BootstrapReport]
    baseline_oob_scores: Optional[np.ndarray]
