"""표준화된 자산 궤적에 Isolation Forest를 적용해 국소 이상치 타임스텝을 진단하는 전략 모듈."""

import numpy as np
import pandas as pd

from src.preprocessor.tasks._common import HIDDEN_ZERO_EPSILON
from src.preprocessor.tasks.outlier.abstract_diagnosis import AbstractOutlierDiagnosis


# ==============================================================================
# Public API Classes
# ==============================================================================
class IsolationForestDiagnosis(AbstractOutlierDiagnosis):
    """컬럼별 Z-Score 표준화 후 Isolation Forest로 다변량 이상 자산의 국소 이상치를 마스킹하는 클래스."""

    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int | None = 42,
        n_jobs: int = 1,
    ) -> None:
        """Isolation Forest 하이퍼파라미터를 검증하고 바인딩한다.

        Args:
            contamination (float, optional): 이상치로 추정할 자산 비율. 기본값 0.05.
            random_state (int | None, optional): 결정론적 재현용 난수 시드. 기본값 42.
            n_jobs (int, optional): 병렬 워커 스레드 수 (-1 또는 1 이상, 0 금지). 기본값 1.

        Raises:
            ValueError: ``n_jobs``가 0이거나 -1 미만인 경우.
        """
        # 1. scikit-learn 병렬 워커 수 계약 검증 (0 및 -1 미만 차단)
        if isinstance(n_jobs, bool) or n_jobs == 0 or n_jobs < -1:
            raise ValueError(f"n_jobs는 -1 또는 1 이상이어야 합니다 (입력값: {n_jobs}).")

        # 2. 모델 하이퍼파라미터 바인딩
        self._contamination: float = contamination
        self._random_state: int | None = random_state
        self._n_jobs: int = n_jobs

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """표준화 전치 행렬 기반 Isolation Forest로 이상치 자산의 국소 타임스텝을 마스킹한다.

        Args:
            df (pd.DataFrame): 1차 보간이 완료된 금융 시계열 데이터프레임.

        Returns:
            pd.DataFrame: 원본 행렬과 인덱스·컬럼이 1:1 일치하는 bool 마스크 데이터프레임.
        """
        # 1. 기본 False 마스크 초기화 및 수치형 컬럼·최소 행 수 사전 확인
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        outlier_mask = pd.DataFrame(False, index=df.index, columns=df.columns, dtype=bool)
        if numeric_columns.empty or len(df) < 2:
            return outlier_mask

        # 2. float64 승격·비유한값 정리·평균 대치 후 컬럼별 Z-Score 표준화 (스케일 이질성 제거)
        numeric_df = df[numeric_columns].astype(np.float64).replace([np.inf, -np.inf], np.nan)
        col_means = numeric_df.mean(axis=0).fillna(0.0)
        filled_df = numeric_df.fillna(col_means)

        means = filled_df.mean(axis=0)
        stds = filled_df.std(axis=0)
        ranges = filled_df.max(axis=0) - filled_df.min(axis=0)
        valid_std = stds.where((stds > HIDDEN_ZERO_EPSILON) & (ranges > HIDDEN_ZERO_EPSILON))

        # 3. 비-상수 활성 컬럼이 3개 미만이면 전체 False 조기 반환
        active_columns = valid_std[valid_std.notna()].index
        if len(active_columns) < 3:
            return outlier_mask

        # 4. 활성 자산 표준화 행렬 전치(자산 x 시점)로 Isolation Forest 예측 실행 (경량 ETL 격리를 위해 지연 임포트)
        scaled_active = (filled_df[active_columns] - means[active_columns]).div(
            valid_std[active_columns],
            axis=1,
        )
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(
            contamination=self._contamination,
            random_state=self._random_state,
            n_jobs=self._n_jobs,
        )
        predictions = model.fit_predict(scaled_active.T)
        outlier_assets = active_columns[predictions == -1]

        # 5. 이상치 판정 자산에 전 행 마스킹 대신 국소 극단 타임스텝 마스킹 적용
        for col in outlier_assets:
            outlier_mask[col] = _build_localized_outlier_mask(scaled_active[col])

        return outlier_mask


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _build_localized_outlier_mask(scaled_series: pd.Series) -> pd.Series:
    """이상치 판정 자산의 표준화 시계열에서 국소 극단 타임스텝만 선택적으로 마스킹한다."""
    # 1. 절대 Z-Score 2.0 및 상위 10% 임계선 중 큰 값으로 국소 이상치 마스킹
    abs_z = scaled_series.abs()
    cutoff = max(2.0, float(abs_z.quantile(0.90)))
    col_mask = (abs_z >= cutoff).copy()

    # 2. 최소 1개 이상치 마스킹 보장 및 전 행 마스킹(정제 시 0.0 붕괴) 원천 차단
    if not col_mask.any():
        col_mask.iloc[int(np.argmax(abs_z.to_numpy()))] = True
    if col_mask.all():
        col_mask.iloc[int(np.argmin(abs_z.to_numpy()))] = False

    return col_mask.astype(bool)
