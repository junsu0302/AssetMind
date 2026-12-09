"""2016~2026년 연도별 Silver→Gold 전용 구간 백필(Bronze 제외) Airflow DAG 정의 모듈."""

from dags._common import create_range_backfill_dag

# ==============================================================================
# DAG Instances Generation (2016 ~ 2026)
# ==============================================================================
for _target_year in range(2016, 2027):
    globals()[f"backfill_silver_gold_{_target_year}_dag"] = create_range_backfill_dag(
        dag_id=f"backfill_silver_gold_{_target_year}",
        description=f"{_target_year}년 전 시장 Silver-Gold 전용 구간(RANGE) 백필 파이프라인",
        range_start=f"{_target_year}0101",
        range_end=f"{_target_year}1231",
        include_bronze=False,
        tags=("backfill", "silver_gold_only", "range", str(_target_year)),
    )
