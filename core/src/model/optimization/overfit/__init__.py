"""과적합 검증 코어(PBO, OOF DSR, Purged Block Bootstrap), 무상태 파사드, 리포트 타입 및 SSOT 상수를 공개합니다."""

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
from src.model.optimization.overfit.overfit_bootstrap import (
    MIN_OOB_METRICS_SAMPLES,
    evaluate_bootstrap_overfit,
)
from src.model.optimization.overfit.overfit_oof_dsr import (
    ANNUAL_TRADING_DAYS,
    MIN_PHASE_OBSERVATIONS,
    evaluate_oof_dsr_overfit,
)
from src.model.optimization.overfit.overfit_pbo import (
    DEFAULT_SUBBLOCK_NRMSE_THRESHOLD,
    DEFAULT_SUBBLOCK_NRMSE_WEIGHT,
    MIN_PBO_TRIALS,
    evaluate_cscv_pbo_overfit,
)
from src.model.optimization.overfit.overfit_validator import (
    DEFAULT_PBO_DEDUPLICATE_TOL,
    OverfitValidator,
)
from src.model.optimization.overfit.types import (
    BootstrapReport,
    DsrReport,
    DualGuardResult,
    PboReport,
)

__all__ = [
    "ANNUAL_TRADING_DAYS",
    "BootstrapReport",
    "DEFAULT_BOOTSTRAP_BLOCK_SIZE",
    "DEFAULT_BOOTSTRAP_COUNT",
    "DEFAULT_BOOTSTRAP_METHOD",
    "DEFAULT_CI_ALPHA",
    "DEFAULT_MAX_OOB_LOSS_RATIO",
    "DEFAULT_MAX_PBO",
    "DEFAULT_MIN_DSR_PROBABILITY",
    "DEFAULT_MIN_OOB_CI_LOWER",
    "DEFAULT_N_SUBBLOCKS",
    "DEFAULT_PBO_DEDUPLICATE_TOL",
    "DEFAULT_SUBBLOCK_NRMSE_THRESHOLD",
    "DEFAULT_SUBBLOCK_NRMSE_WEIGHT",
    "DEFAULT_WARNING_PBO",
    "DsrReport",
    "DualGuardResult",
    "MAX_SUBBLOCKS",
    "MIN_OOB_METRICS_SAMPLES",
    "MIN_PBO_TRIALS",
    "MIN_PHASE_OBSERVATIONS",
    "MIN_SUBBLOCKS",
    "OverfitValidator",
    "PboReport",
    "evaluate_bootstrap_overfit",
    "evaluate_cscv_pbo_overfit",
    "evaluate_oof_dsr_overfit",
]
