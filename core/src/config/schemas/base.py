"""YAML 설정 스키마의 공통 베이스 모델을 정의한다."""

from pydantic import BaseModel, ConfigDict


# ==============================================================================
# Public API Classes
# ==============================================================================
class BaseConfig(BaseModel):
    """모든 YAML 설정 스키마가 상속하는 불변·엄격 검증 베이스 모델.

    Attributes:
        model_config (ConfigDict): 런타임 변조 방지(frozen=True),
            미정의 키 즉시 차단(extra="forbid"), 문자열 앞뒤 공백 정리(str_strip_whitespace=True),
            비유한 부동소수점(NaN/Inf) 차단(allow_inf_nan=False) 정책.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )
