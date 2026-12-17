"""파이프라인 스키마 서브패키지 전반에서 공유하는 도메인 열거 타입 상수를 정의한다."""

from typing import Literal

# ==============================================================================
# Constants & Configuration
# ==============================================================================
SilverDomain = Literal["macro", "market", "commodity", "crypto", "equity"]  # 5대 Silver 표준 도메인 분류
AssetClass = Literal["macro", "market", "commodity", "crypto", "equity", "derivatives"]  # 표준 자산군 분류
InstrumentType = Literal["index", "fx", "etf"]  # market 자산군 내 세부 상품 유형 구분자
Frequency = Literal["D", "W", "M", "Q", "S", "A"]  # 시계열 수집 주기 표준 코드 (일/주/월/분기/반기/연)
Provider = Literal["KIS", "FRED", "ECOS", "UPBIT"]  # 외부 수집·변환 공급자 표준 대문자 식별자
ScheduleGroup = Literal["asia", "global", "crypto"]  # Airflow 일일 배치 스케줄 그룹
