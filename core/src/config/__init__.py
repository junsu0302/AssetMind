"""설정 패키지(src.config)의 최상위 공개 진입점(Slim Facade)을 재노출한다."""

from src.config._paths import find_project_root
from src.config.config import load_config
from src.config.schemas import (
    ALLOWED_DOMAINS,
    BaseConfig,
    ConfigManager,
    FeatureConfig,
    GlobalConfig,
    PipelineConfig,
)
from src.config.secrets import (
    PROVIDER_SECRET_MODELS,
    BaseSecretSettings,
    ECOSSettings,
    FREDSettings,
    KISSettings,
    PostgresSettings,
    S3Settings,
    UPBITSettings,
    validate_provider_settings,
)

__all__ = [
    "ALLOWED_DOMAINS",
    "PROVIDER_SECRET_MODELS",
    "BaseConfig",
    "BaseSecretSettings",
    "ConfigManager",
    "ECOSSettings",
    "FREDSettings",
    "FeatureConfig",
    "GlobalConfig",
    "KISSettings",
    "PipelineConfig",
    "PostgresSettings",
    "S3Settings",
    "UPBITSettings",
    "find_project_root",
    "load_config",
    "validate_provider_settings",
]
