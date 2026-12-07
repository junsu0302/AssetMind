"""스키마 정책(SchemaPolicyConfig)과 작업-스키마 매핑을 기반으로 스트리밍 변환을 실행하는 서비스."""

from collections.abc import Iterator, Mapping
from typing import Any

import pandas as pd

from src.common.decorators.log_decorator import log_decorator
from src.common.log import LogManager
from src.config.schemas.pipeline import SchemaPolicyConfig
from src.exceptions import (
    AriaError,
    ConfigErrorCode,
    ConfigurationError,
    TransformerError,
    TransformerInitializationError,
)
from src.transformer.processors.providers.kis_transformer import KISTransformer
from src.transformer.processors.schema_transformer import SchemaTransformer

# ==============================================================================
# Constants & Configuration
# ==============================================================================
CUSTOM_TRANSFORMERS: dict[str, type[SchemaTransformer]] = {  # 특수 평탄화가 필요한 공급자 전용 변환기 매핑
    "KIS": KISTransformer,
}


# ==============================================================================
# Public API Classes
# ==============================================================================
class TransformerService:
    """job_id별 스키마 매핑을 해석해 변환기를 캐싱·실행하는 파사드 서비스.

    Attributes:
        _schemas (dict[str, SchemaPolicyConfig]): 스키마 ID별 정규화 정책 맵.
        _job_schema_map (dict[str, str]): 작업 ID(job_id) → 스키마 ID(schema_id) 매핑.
        _transformer_cache (dict[str, SchemaTransformer]): schema_id별 변환기 캐시.
    """

    def __init__(
        self,
        schemas: Mapping[str, SchemaPolicyConfig],
        job_schema_map: Mapping[str, str],
    ) -> None:
        """TransformerService 인스턴스를 초기화하고 작업-스키마 참조 무결성을 사전 검증한다.

        Args:
            schemas (Mapping[str, SchemaPolicyConfig]): pipeline.schemas 스키마 정책 맵.
            job_schema_map (Mapping[str, str]): 카탈로그에서 도출된 job_id → schema_id 매핑.

        Raises:
            ConfigurationError: 스키마 맵이 비어 있거나 존재하지 않는 schema_id를 참조한 경우.
        """
        # 1. 스키마 맵 비공백 및 작업-스키마 참조 무결성 검증 (Fail-Fast)
        if not schemas:
            raise ConfigurationError(
                "TransformerService 초기화 실패: 비어 있지 않은 SchemaPolicyConfig 매핑이 필요합니다.",
                key_name="pipeline.schemas",
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )

        _validate_job_schema_refs(schemas, job_schema_map)
        self._logger = LogManager.get_logger(self.__class__.__name__)
        self._schemas: dict[str, SchemaPolicyConfig] = dict(schemas)
        self._job_schema_map: dict[str, str] = dict(job_schema_map)
        self._transformer_cache: dict[str, SchemaTransformer] = {}

        self._success_count: int = 0
        self._empty_count: int = 0
        self._fail_count: int = 0
        self._warning_logs: list[str] = []

    def _get_or_create_transformer(self, job_id: str) -> SchemaTransformer:
        """job_id에 매핑된 schema_id를 조회해 캐시된 변환기를 반환하거나 새로 조립한다."""
        # 1. 작업 ID → 스키마 ID 해석
        schema_id = self._job_schema_map.get(job_id)
        if schema_id is None:
            raise ConfigurationError(
                f"Job '{job_id}'에 매핑된 schema_id가 존재하지 않습니다.",
                key_name=job_id,
                error_code=ConfigErrorCode.SCHEMA_VALIDATION,
            )

        # 2. 스키마 단위 캐시 조회 및 미스 시 특화·범용 변환기 조립
        if schema_id not in self._transformer_cache:
            try:
                self._transformer_cache[schema_id] = _instantiate_transformer(
                    self._schemas[schema_id]
                )
            except (ConfigurationError, TransformerInitializationError):
                raise
            except Exception as exc:
                raise TransformerInitializationError(
                    message=f"변환기 초기화 중 예기치 않은 오류 발생 ({schema_id}): {exc}",
                    original_exception=exc,
                ) from exc

        return self._transformer_cache[schema_id]

    @log_decorator()
    def transform_stream(
        self,
        job_id: str,
        data_stream: Iterator[list[Any] | pd.DataFrame],
    ) -> Iterator[pd.DataFrame]:
        """Reader 스트림의 청크들을 순회하며 정규화된 DataFrame을 yield하는 이터레이터를 반환한다.

        Args:
            job_id (str): 변환 대상 작업 고유 식별자.
            data_stream (Iterator[list[Any] | pd.DataFrame]): 원천 데이터 스트림.

        Returns:
            Iterator[pd.DataFrame]: 스키마 정규화가 완료된 DataFrame 청크 이터레이터.

        Raises:
            ConfigurationError: job_id에 매핑된 schema_id가 존재하지 않는 경우.
            TransformerInitializationError: 변환기 생성·초기화에 실패한 경우.
            TransformerError: 스트리밍 변환 소비 중 오류가 발생한 경우.
        """
        # 1. 작업에 대응하는 변환기 즉시 검증·획득 (진입 실패도 통계에 집계)
        try:
            transformer = self._get_or_create_transformer(job_id)
        except Exception as exc:
            self._fail_count += 1
            self._warning_logs.append(
                f"[TRANSFORMER_INIT] 변환기 초기화 실패 - Job ID: {job_id} | 원인: {exc}"
            )
            raise

        # 2. 청크 스트림 제너레이터 반환
        return self._iter_transformed_chunks(
            job_id=job_id,
            transformer=transformer,
            data_stream=data_stream,
        )

    def _iter_transformed_chunks(
        self,
        job_id: str,
        transformer: SchemaTransformer,
        data_stream: Iterator[list[Any] | pd.DataFrame],
    ) -> Iterator[pd.DataFrame]:
        """청크 스트림을 순회하며 변환을 실행하고 성공·공백·실패 통계를 기록한다."""
        # 1. 유효 데이터 존재 플래그 초기화 및 청크별 순회 변환
        has_valid_data = False
        try:
            for batch_data in data_stream:
                if batch_data is None or len(batch_data) == 0:
                    continue

                transformed_df = transformer.transform(data=batch_data)
                if not transformed_df.empty:
                    has_valid_data = True
                yield transformed_df

            # 2. 스트림 종료 후 성공·공백 통계 기록
            if has_valid_data:
                self._success_count += 1
            else:
                self._empty_count += 1
                self._warning_logs.append(
                    f"[{transformer.__class__.__name__.upper()}] 변환 후 데이터 공백 감지 (빈값) - Job ID: {job_id}"
                )
        except AriaError as exc:
            # 3. 상류 도메인 예외는 원형을 유지한 채 실패 통계만 기록 후 재전파
            self._fail_count += 1
            self._warning_logs.append(
                f"[{transformer.__class__.__name__.upper()}] 변환 파이프라인 도메인 오류 전파 - Job ID: {job_id} | 원인: {exc}"
            )
            raise
        except Exception as exc:
            self._fail_count += 1
            self._warning_logs.append(
                f"[{transformer.__class__.__name__.upper()}] 변환 파이프라인 연산 크래시 - Job ID: {job_id} | 원인: {exc}"
            )
            raise TransformerError(
                message=f"스트리밍 변환 제너레이터 실행 중 오류 발생: {exc}",
                original_exception=exc,
                should_retry=False,
            ) from exc
        finally:
            close_fn = getattr(data_stream, "close", None)
            if callable(close_fn):
                close_fn()

    def log_batch_summary(self) -> None:
        """누적된 변환 성공·공백·실패 요약 리포트를 출력하고 카운터를 초기화한다."""
        # 1. 요약 통계 및 경고 로그 일괄 출력
        total_count = self._success_count + self._empty_count + self._fail_count
        self._logger.info(
            f"[Transformer 요약 리포트] 총 {total_count} 건 중 "
            f"성공 {self._success_count}건, 빈값 {self._empty_count}건, 실패 {self._fail_count}건"
        )
        for log_msg in self._warning_logs:
            self._logger.warning(log_msg)

        # 2. 다음 배치를 위한 누적 상태 초기화
        self._success_count = 0
        self._empty_count = 0
        self._fail_count = 0
        self._warning_logs.clear()


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _instantiate_transformer(policy: SchemaPolicyConfig) -> SchemaTransformer:
    """스키마 정책의 공급자에 맞는 특화 변환기 또는 기본 SchemaTransformer를 생성한다."""
    # 1. 특화 변환기 레지스트리 조회 후 미등록 공급자는 범용 SchemaTransformer로 라우팅
    provider = policy.provider.strip().upper()
    return CUSTOM_TRANSFORMERS.get(provider, SchemaTransformer)(policy=policy)


def _validate_job_schema_refs(
    schemas: Mapping[str, SchemaPolicyConfig],
    job_schema_map: Mapping[str, str],
) -> None:
    """job_schema_map이 참조하는 모든 schema_id가 schemas에 실존하는지 검증한다."""
    # 1. 미정의 스키마 참조 일괄 탐지
    missing_refs = [
        f"{job_id} -> '{schema_id}'"
        for job_id, schema_id in job_schema_map.items()
        if schema_id not in schemas
    ]
    if missing_refs:
        raise ConfigurationError(
            f"job_schema_map이 미정의 스키마를 참조합니다: {', '.join(missing_refs)}",
            key_name="pipeline.schemas",
            error_code=ConfigErrorCode.SCHEMA_VALIDATION,
        )
