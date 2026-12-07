"""골드 레이어 18종 파생 데이터셋을 S3에서 일괄 수집·병합·정제하는 노트북 공용 로더 모듈."""

import time
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.common.s3 import (
    S3CredentialsProtocol,
    create_boto3_s3_client,
    normalize_s3_prefix,
)
from src.config import S3Settings, load_config
from src.config.schemas.global_config import StorageConfig
from src.reader.reader_service import ReaderService

# ==============================================================================
# Constants & Configuration
# ==============================================================================
DEFAULT_SOURCE_LAYER: str = "gold"  # 기본 조회 메달리온 레이어 키
ASIA_MARKET_SUBPREFIX: str = "gold_daily_asia"  # Asia 마켓 Gold 데이터셋 하위 프리픽스
DATE_COLUMN: str = "trade_date"  # 시계열 병합 및 인덱싱 기준 거래일 컬럼명


# ==============================================================================
# Public API Classes
# ==============================================================================
class GoldDatasetLoader:
    """골드 레이어 18종 파생 데이터셋 S3 배치 수집 및 시계열 정제 전담 로더.

    Attributes:
        source_layer (str): ``global.storage.datasets``에 등록된 논리 데이터셋 키.
        dataset_prefix (str): 정규화된 레이어 루트 프리픽스.
        bucket_name (str): 스캔 대상 S3 버킷명.
        scan_prefix (str): 18종 파생 버킷 폴더 스캔용 S3 프리픽스.
        s3_client (Any): Boto3 S3 메타데이터 조회 클라이언트.
        reader_service (ReaderService): Parquet Bulk 판독 서비스 인스턴스.
    """

    def __init__(
        self,
        source_layer: str = DEFAULT_SOURCE_LAYER,
        env: str | None = None,
        bucket_name: str | None = None,
        scan_prefix: str | None = None,
        storage_config: StorageConfig | None = None,
        s3_settings: S3CredentialsProtocol | None = None,
    ) -> None:
        """GoldDatasetLoader 인스턴스를 초기화한다.

        Args:
            source_layer (str, optional): 조회할 논리 데이터셋 키. 기본값은 ``"gold"``.
            env (str | None, optional): ``load_config``에 전달할 실행 환경명.
                ``storage_config``가 직접 주입되면 사용하지 않는다.
            bucket_name (str | None, optional): 스캔 대상 S3 버킷명 재정의.
                None이면 설정 카탈로그의 ``dataset_cfg.bucket_name``을 사용한다.
            scan_prefix (str | None, optional): 스캔할 S3 프리픽스 재정의.
                None이면 ``"{dataset_cfg.prefix}/gold_daily_asia/"``를 사용한다.
            storage_config (StorageConfig | None, optional): DI용 전역 스토리지 설정 객체.
            s3_settings (S3CredentialsProtocol | None, optional): DI용 S3 자격증명·엔드포인트 설정.
        """
        # 1. 전역 스토리지 카탈로그 및 S3 자격증명 확정 (DI 우선, 미주입 시 로더·시크릿 생성)
        resolved_storage = (
            storage_config
            if storage_config is not None
            else load_config(env=env, domains=[]).global_config.storage
        )
        resolved_s3_settings: S3CredentialsProtocol = (
            s3_settings if s3_settings is not None else S3Settings()
        )
        layer_key = source_layer.strip().lower()
        dataset_cfg, backend_cfg = resolved_storage.resolve_s3_dataset(layer_key)

        # 2. 데이터셋 경로 메타데이터 바인딩 및 버킷 오버라이드 시 StorageConfig 동기화
        self.source_layer: str = layer_key
        self.dataset_prefix: str = normalize_s3_prefix(dataset_cfg.prefix)
        self.bucket_name: str = bucket_name or dataset_cfg.bucket_name
        self.scan_prefix: str = (
            scan_prefix or f"{self.dataset_prefix}/{ASIA_MARKET_SUBPREFIX}/"
        )
        reader_storage = resolved_storage
        if self.bucket_name != dataset_cfg.bucket_name:
            updated_dataset = dataset_cfg.model_copy(
                update={"bucket_name": self.bucket_name}
            )
            reader_storage = resolved_storage.model_copy(
                update={"datasets": {**resolved_storage.datasets, layer_key: updated_dataset}}
            )

        # 3. 공용 S3 팩토리 및 신규 ReaderService 배선
        self.s3_client: Any = create_boto3_s3_client(
            backend_cfg.region,
            resolved_s3_settings,
            io_policy=backend_cfg.io_policy,
        )
        self.reader_service: ReaderService = ReaderService(
            storage_config=reader_storage,
            s3_settings=resolved_s3_settings,
        )

    def scan_bucket_job_ids(self) -> list[str]:
        """골드 레이어 버킷에서 유효한 18종 파생 실험 버킷 ID 목록을 스캔 및 정렬한다.

        Returns:
            list[str]: 사전순 정렬된 파생 실험 버킷 폴더 식별자 목록.
        """
        # 1. S3 CommonPrefixes 목록 조회
        response_scan = self.s3_client.list_objects_v2(
            Bucket=self.bucket_name,
            Prefix=self.scan_prefix,
            Delimiter="/",
        )

        # 2. 'bucket_' 접두사를 가진 실험 버킷 식별자 추출 및 정렬
        bucket_job_ids: list[str] = []
        for prefix_info in response_scan.get("CommonPrefixes", []):
            folder_name = prefix_info["Prefix"].replace(self.scan_prefix, "").strip("/")
            if folder_name.startswith("bucket_"):
                bucket_job_ids.append(folder_name)
        bucket_job_ids.sort()
        return bucket_job_ids

    def load_all_datasets(self) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        """18종 골드 데이터셋을 일괄 수집하고 Asia/Global 병합·결측 보간·인덱싱을 수행한다.

        Returns:
            tuple[dict[str, pd.DataFrame], pd.DataFrame]:
                - 버킷 ID별 정제 시계열 DataFrame 딕셔너리.
                - 버킷별 행·열 수, 기간, 소요 시간을 담은 수집 요약 DataFrame.
        """
        # 1. 스캔된 버킷 목록 순회 및 수집 컨테이너 초기화
        bucket_job_ids = self.scan_bucket_job_ids()
        gold_dataset_repository: dict[str, pd.DataFrame] = {}
        summary_records: list[dict[str, Any]] = []

        start_total_time = time.time()
        progress_bar = tqdm(bucket_job_ids, desc="Collecting Datasets", unit="dataset")

        for bucket_job_id in progress_bar:
            bucket_start_time = time.time()
            progress_bar.set_postfix_str(f"Processing: {bucket_job_id[:35]}...")

            # 2. Asia / Global 마켓 골드 Parquet 데이터 일괄 판독
            asia_dataframe = self.reader_service.read_dataframe(
                source_path=f"{self.dataset_prefix}/{ASIA_MARKET_SUBPREFIX}/{bucket_job_id}",
                job_id=f"job_asia_{bucket_job_id}",
                source_layer=self.source_layer,
            )
            global_dataframe = self.reader_service.read_dataframe(
                source_path=f"{self.dataset_prefix}/gold_daily_global/{bucket_job_id}",
                job_id=f"job_global_{bucket_job_id}",
                source_layer=self.source_layer,
            )

            # 3. 두 마켓 프레임 Outer Join 및 시계열 정규화(DatetimeIndex, 수치형 변환, 보간)
            merged_dataframe = _merge_market_frames(asia_dataframe, global_dataframe)
            combined_dataframe = _normalize_time_series(merged_dataframe)

            # 4. 결과 적재 및 요약 메타데이터 기록
            gold_dataset_repository[bucket_job_id] = combined_dataframe
            elapsed_seconds = time.time() - bucket_start_time
            summary_records.append(
                {
                    "Dataset Bucket ID": bucket_job_id,
                    "Total Rows": combined_dataframe.shape[0],
                    "Total Features": combined_dataframe.shape[1],
                    "Start Date": (
                        combined_dataframe.index.min().strftime("%Y-%m-%d")
                        if not combined_dataframe.empty
                        else "N/A"
                    ),
                    "End Date": (
                        combined_dataframe.index.max().strftime("%Y-%m-%d")
                        if not combined_dataframe.empty
                        else "N/A"
                    ),
                    "Load Time": f"{elapsed_seconds:.2f}s",
                }
            )

        # 5. 전체 수집 요약 출력 및 ReaderService 배치 정산 로그 호출
        total_elapsed = time.time() - start_total_time
        summary_dataframe = pd.DataFrame(summary_records)

        print("\n" + "=" * 122)
        print(
            f" 📊 [Total Dataset Ingestion Summary Dashboard] Executed in {total_elapsed:.2f}s"
        )
        print("=" * 122)

        self.reader_service.log_batch_summary()
        return gold_dataset_repository, summary_dataframe


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _merge_market_frames(
    asia_df: pd.DataFrame,
    global_df: pd.DataFrame,
) -> pd.DataFrame:
    """Asia 및 Global 마켓 데이터프레임을 거래일 기준으로 Outer Join하고 중복 컬럼을 제거한다."""
    # 1. 한쪽이 비어 있으면 유효한 프레임 복사본 즉시 반환
    if asia_df.empty:
        return global_df.copy()
    if global_df.empty:
        return asia_df.copy()

    # 2. 거래일 기준 Outer Join 후 '_dup' 접미사 중복 컬럼 제거
    combined = pd.merge(
        asia_df,
        global_df,
        on=DATE_COLUMN,
        how="outer",
        suffixes=("", "_dup"),
    )
    duplicate_columns = [col for col in combined.columns if col.endswith("_dup")]
    if duplicate_columns:
        combined = combined.drop(columns=duplicate_columns)
    return combined


def _normalize_time_series(dataframe: pd.DataFrame) -> pd.DataFrame:
    """거래일 DatetimeIndex 정렬, 수치형 강제 변환 및 전·후방 결측 보간을 적용한다."""
    # 1. 거래일 컬럼을 DatetimeIndex로 변환 및 오름차순 정렬
    normalized = dataframe.copy()
    if DATE_COLUMN in normalized.columns:
        normalized[DATE_COLUMN] = pd.to_datetime(normalized[DATE_COLUMN])
        normalized = normalized.sort_values(by=DATE_COLUMN, ascending=True).set_index(
            DATE_COLUMN
        )

    # 2. 수치형 변환 및 시계열 결측 보간(ffill -> bfill) 적용
    normalized = normalized.apply(pd.to_numeric, errors="coerce")
    return normalized.ffill().bfill()
