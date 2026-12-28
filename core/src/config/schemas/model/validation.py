"""모델 과적합 검증 정책(configs/model/validation.yaml)의 Pydantic V2 스키마를 정의한다."""

from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from src.config.schemas.base import BaseConfig

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# OOF DSR Guardrail Defaults
DEFAULT_MIN_DSR_PROBABILITY: float = 0.80  # 비과적합 판정을 위한 최소 요구 DSR 확률 기본 임계치

# CSCV PBO Guardrail Defaults
DEFAULT_MAX_PBO: float = 0.50  # 과적합 확정 판정을 위한 최대 허용 PBO 확률 기본 임계치
DEFAULT_WARNING_PBO: float = 0.30  # 과적합 주의 경고 발령을 위한 PBO 확률 기본 임계치
DEFAULT_N_SUBBLOCKS: int = 6  # CSCV 기본 시계열 서브블록 분할 개수(S)
MIN_SUBBLOCKS: int = 4  # 최소 CSCV 조합 수(C(4,2)=6) 보장을 위한 최소 서브블록 개수
MAX_SUBBLOCKS: int = 16  # 조합 폭발(C(16,8)=12,870) 방지를 위한 최대 서브블록 개수

# Purged Block Bootstrap Guardrail Defaults
DEFAULT_BOOTSTRAP_BLOCK_SIZE: int = 60  # 시계열 자기상관 보존용 기본 단일 블록 크기(영업일)
DEFAULT_BOOTSTRAP_COUNT: int = 200  # 부트스트랩 반복 분할 기본 횟수(탐색 및 Post-HPO 공통)
DEFAULT_BOOTSTRAP_METHOD: Literal["mbb", "cbb"] = "mbb"  # 기본 시계열 블록 리샘플링 알고리즘(Moving Block Bootstrap)
DEFAULT_CI_ALPHA: float = 0.10  # 비모수 Purged OOB 하위 신뢰구간 기본 유의수준(하위 10%)
DEFAULT_MIN_OOB_CI_LOWER: float = 0.0  # Purged OOB 신뢰구간 하한 최소 허용 기본 기준선
DEFAULT_MAX_OOB_LOSS_RATIO: float = 0.45  # 기준선 대비 Purged OOB 열위 허용 최대 기본 분할 비율


# ==============================================================================
# Public API Classes
# ==============================================================================
class DsrConfig(BaseConfig):
    """OOF Deflated Sharpe Ratio(DSR) 다중검정 편향 보정 임계치 스키마.

    Attributes:
        min_probability (float): 비과적합 판정을 위한 최소 요구 DSR 확률 (0 < min_probability < 1).
    """

    min_probability: float = Field(default=DEFAULT_MIN_DSR_PROBABILITY, gt=0.0, lt=1.0)


class PboConfig(BaseConfig):
    """CSCV 기반 과적합 확률(Probability of Backtest Overfitting, PBO) 검증 스키마.

    Attributes:
        max_pbo (float): 즉시 탈락 기준 최대 허용 PBO 확률 (0 < warning_pbo < max_pbo < 1).
        warning_pbo (float): 경고 로그 발령 기준 PBO 확률 (0 < warning_pbo < max_pbo < 1).
        n_subblocks (int): CSCV 대칭 분할용 시계열 서브블록 수 (4 이상 16 이하 짝수).
    """

    max_pbo: float = Field(default=DEFAULT_MAX_PBO, gt=0.0, lt=1.0)
    warning_pbo: float = Field(default=DEFAULT_WARNING_PBO, gt=0.0, lt=1.0)
    n_subblocks: int = Field(
        default=DEFAULT_N_SUBBLOCKS,
        ge=MIN_SUBBLOCKS,
        le=MAX_SUBBLOCKS,
    )

    @field_validator("n_subblocks")
    @classmethod
    def _validate_even_subblocks(cls, value: int) -> int:
        """CSCV 대칭 조합 분할을 위해 n_subblocks가 짝수임을 검증한다."""
        # 1. 홀수 서브블록 수 차단 (S / 2 대칭 분할 불가)
        if value % 2 != 0:
            raise ValueError(
                f"pbo.n_subblocks({value})는 CSCV 대칭 분할을 위해 짝수여야 합니다."
            )
        return value

    @model_validator(mode="after")
    def _validate_pbo_order(self) -> Self:
        """경고 기준(warning_pbo)이 탈락 상한(max_pbo)보다 엄격히 작음을 검증한다."""
        # 1. warning_pbo < max_pbo 불변식 확인
        if self.warning_pbo >= self.max_pbo:
            raise ValueError(
                f"pbo.warning_pbo({self.warning_pbo})는 "
                f"max_pbo({self.max_pbo})보다 작아야 합니다."
            )
        return self


class BootstrapOverfitConfig(BaseConfig):
    """Purged 블록 부트스트랩(Block Bootstrap) 기반 일반화 검증 정책 스키마.

    Attributes:
        block_size (int): 시계열 자기상관 보존용 단일 블록 크기(영업일, 2 이상).
        n_bootstraps (int): 탐색 루프 중 부트스트랩 반복 횟수(10 이상).
        post_hpo_n_bootstraps (int): Post-HPO 정밀 검증용 부트스트랩 반복 횟수(10 이상).
        method (Literal["mbb", "cbb"]): 블록 리샘플링 알고리즘 ("mbb" 또는 "cbb").
        ci_alpha (float): OOB 신뢰구간 유의수준 (0 < ci_alpha < 0.5).
        min_oob_ci_lower (float): Purged OOB 신뢰구간 하한 최소 허용 기준선.
        max_oob_loss_ratio (float): 기준선 대비 Purged OOB 열위 허용 최대 분할 비율 [0, 1].
    """

    block_size: int = Field(default=DEFAULT_BOOTSTRAP_BLOCK_SIZE, ge=2)
    n_bootstraps: int = Field(default=DEFAULT_BOOTSTRAP_COUNT, ge=10)
    post_hpo_n_bootstraps: int = Field(default=DEFAULT_BOOTSTRAP_COUNT, ge=10)
    method: Literal["mbb", "cbb"] = DEFAULT_BOOTSTRAP_METHOD
    ci_alpha: float = Field(default=DEFAULT_CI_ALPHA, gt=0.0, lt=0.5)
    min_oob_ci_lower: float = Field(default=DEFAULT_MIN_OOB_CI_LOWER)
    max_oob_loss_ratio: float = Field(default=DEFAULT_MAX_OOB_LOSS_RATIO, ge=0.0, le=1.0)


class PostHpoSelectionConfig(BaseConfig):
    """HPO 완료 후 사후 과적합 검증 후보군 선별, PBO 자동 재탐색 및 폴백 정책 스키마.

    Attributes:
        top_k_candidates (int): 사후 검증에 진입할 상위 후보 Trial 수(1 이상).
        fallback_to_default (bool): 상위 후보 전원이 검증 실패 시 기본 모델 폴백 허용 여부.
        enable_pbo_auto_retry (bool): Study PBO가 max_pbo 초과 시 보수적 탐색 공간으로 1회 자동 재탐색 허용 여부.
        retry_n_trials_ratio (float): PBO 초과 자동 재탐색 시 할당할 Trial 비율 [0.1, 1.0].
    """

    top_k_candidates: int = Field(default=5, ge=1)
    fallback_to_default: bool = True
    enable_pbo_auto_retry: bool = True
    retry_n_trials_ratio: float = Field(default=0.5, ge=0.1, le=1.0)


class ValidationConfig(BaseConfig):
    """모델 과적합 검증 정책 전체를 통합하는 스키마.

    Attributes:
        dsr (DsrConfig): OOF DSR 다중검정 보정 정책.
        pbo (PboConfig): CSCV 기반 PBO 과적합 확률 검증 정책.
        bootstrap (BootstrapOverfitConfig): Purged 블록 부트스트랩 검증 정책.
        post_hpo (PostHpoSelectionConfig): Post-HPO 후보 선별 및 폴백 정책.
    """

    dsr: DsrConfig = Field(default_factory=DsrConfig)
    pbo: PboConfig = Field(default_factory=PboConfig)
    bootstrap: BootstrapOverfitConfig = Field(default_factory=BootstrapOverfitConfig)
    post_hpo: PostHpoSelectionConfig = Field(default_factory=PostHpoSelectionConfig)
