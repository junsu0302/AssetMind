"""2016~2021년 연도별 1회 구간 백필(EXTRACT_MODE=RANGE: Bronze→Silver→Gold) Airflow DAG 정의 모듈."""

from dags._common import create_range_backfill_dag

# ==============================================================================
# DAG Instances Generation (2016 ~ 2021)
# ==============================================================================
# API chunk_size 기반 구간 백필(RANGE)로 연도당 1회 수동 트리거 실행한다.
for _target_year in range(2016, 2022):
    globals()[f"backfill_market_{_target_year}_dag"] = create_range_backfill_dag(
        dag_id=f"backfill_market_{_target_year}",
        description=f"{_target_year}년 전 시장 Bronze-Silver-Gold 구간(RANGE) 백필 파이프라인",
        range_start=f"{_target_year}0101",
        range_end=f"{_target_year}1231",
        include_bronze=True,
        tags=("backfill", "range", str(_target_year)),
    )
