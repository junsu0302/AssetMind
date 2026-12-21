"""한국투자증권(KIS) 중첩 JSON 응답을 Silver 평면 DataFrame으로 변환하는 모듈."""

from typing import Any

import pandas as pd

from src.transformer.processors.schema_transformer import SchemaTransformer


# ==============================================================================
# Public API Classes
# ==============================================================================
class KISTransformer(SchemaTransformer):
    """KIS API 응답의 output1(dict)/output2(list[dict]) 혼합 구조를 평탄화하는 특화 변환기."""

    def _apply_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """KIS 응답의 output1·output2 중첩 구조를 순차 평탄화한다."""
        # 1. explode_targets 순회하며 문자열 복원·리스트 explode·딕셔너리 json_normalize 수행
        df = data.copy()
        targets = self.policy.explode_targets
        for idx, target in enumerate(targets):
            if df.empty:
                return df
            if target in df.columns:
                has_remaining = any(t in df.columns for t in targets[idx + 1 :])
                df = self._flatten_kis_target(df, target, has_remaining)

        return df

    def _flatten_kis_target(
        self,
        df: pd.DataFrame,
        target: str,
        has_remaining: bool,
    ) -> pd.DataFrame:
        """단일 KIS 중첩 컬럼(dict 또는 list[dict])을 전개해 원본 DataFrame에 가로 병합한다."""
        # 1. 단일 패스로 문자열 복원·최종 타겟 빈 dict 플레이스홀더 제거·후속 타겟용 플레이스홀더 보정
        work = df.copy()
        normalized_vals: list[Any] = []
        has_list = False
        for raw_val in work[target]:
            parsed = self._parse_nested_value(raw_val)
            if isinstance(parsed, list):
                if not has_remaining:
                    parsed = [el for el in parsed if not (isinstance(el, dict) and not el)]
                elif len(parsed) == 0:
                    parsed = [{}]
                has_list = True
            elif has_remaining and (
                parsed is None or (not isinstance(parsed, dict) and bool(pd.isna(parsed)))
            ):
                parsed = {}
            normalized_vals.append(parsed)
        work[target] = normalized_vals

        # 2. 리스트 타겟 explode 후 결측(빈 output2 포함) 행 제거 — 최종 빈 배열은 0행 DF 반환
        if has_list:
            work = work.explode(target)

        work = work.dropna(subset=[target]).reset_index(drop=True)
        if work.empty:
            return work.drop(columns=[target])

        # 3. 공통 dict 검증·json_normalize 헬퍼로 가로 결합
        return self._normalize_and_concat_dicts(work, target)
