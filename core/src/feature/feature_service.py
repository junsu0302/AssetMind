"""피처 엔지니어링 태스크 체인 실행과 학습·추론 타겟 경계를 제어하는 서비스 계층."""

import pandas as pd

from src.config.schemas.feature_config import FeatureConfig
from src.exceptions import FeatureError, FeatureServiceError
from src.feature.feature_factory import create_feature_tasks
from src.feature.tasks.abstract_feature import AbstractFeature


# ==============================================================================
# Public API Classes
# ==============================================================================
class FeatureService:
    """피처 팩토리로 활성 태스크 체인을 1회 조립·보유하고 순차 실행하는 파사드 서비스.

    Attributes:
        _tasks (list[AbstractFeature]): 활성화된 피처 태스크 인스턴스 체인.
    """

    def __init__(
        self,
        feature_config: FeatureConfig,
        include_target: bool = False,
    ) -> None:
        """FeatureService 인스턴스를 초기화하고 활성 피처 태스크 체인을 1회 조립한다.

        Args:
            feature_config (FeatureConfig): 상위 진입점이 주입한 피처 도메인 설정.
            include_target (bool, optional): 학습용 미래 타겟 생성 허용 여부.
                추론 시 미래 누수를 막기 위해 기본값은 False다.

        Raises:
            FeatureInitializationError: 활성화된 피처 태스크가 없거나 태스크 조립에 실패한 경우.
        """
        # 1. 함수형 팩토리에 위임해 활성 피처 태스크 체인 1회 조립
        self._tasks: list[AbstractFeature] = create_feature_tasks(
            feature_config=feature_config,
            include_target=include_target,
        )

    def execute(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """조립된 피처 엔지니어링 태스크 체인을 순차 실행한다.

        Args:
            market_data (pd.DataFrame): 정제가 완료된 금융 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 파생 피처(및 선택적 타겟)가 결합된 데이터프레임.

        Raises:
            FeatureServiceError: 입력 데이터가 유효하지 않거나 태스크 체인 실행 중 오류가 발생한 경우.
        """
        # 1. 입력 데이터프레임 타입 및 공백 유효성 검증
        if not isinstance(market_data, pd.DataFrame) or market_data.empty:
            raise FeatureServiceError(
                message="[FeatureService] 입력 데이터가 유효한 비어 있지 않은 pd.DataFrame이 아니므로 피처 엔지니어링을 수행할 수 없습니다."
            )

        # 2. 원본 오염 방지를 위한 복사본에 활성 태스크 체인 순차 적용 및 중복 컬럼 Fail-Fast 차단
        try:
            processed_df = market_data.copy()
            for task in self._tasks:
                processed_df = task.calculate(processed_df)
                if processed_df.columns.has_duplicates:
                    duplicate_cols = sorted(
                        {
                            str(col)
                            for col in processed_df.columns[processed_df.columns.duplicated()]
                        }
                    )
                    raise FeatureServiceError(
                        message=(
                            f"[FeatureService] 태스크 '{task.task_name}' 실행 후 중복 출력 컬럼이 "
                            f"감지되었습니다(다중 그룹 사용 시 output_prefix를 지정하세요): {duplicate_cols}"
                        )
                    )
            return processed_df
        except FeatureServiceError:
            raise
        except FeatureError as feature_err:
            raise FeatureServiceError(
                message=f"[FeatureService] 피처 엔지니어링 수행 중 오류가 감지되었습니다: {feature_err.message}",
                original_exception=feature_err,
            ) from feature_err
        except Exception as unexpected_err:
            raise FeatureServiceError(
                message="[FeatureService] 피처 엔지니어링 오케스트레이션 중 예기치 않은 시스템 예외가 발생했습니다.",
                original_exception=unexpected_err,
            ) from unexpected_err
