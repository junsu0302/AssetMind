"""일간 메달리온(시장별 Bronze→Silver 및 통합 Gold Feature Store) ETL 파이프라인 Airflow DAG 정의 모듈."""

from dags._common import MARKET_SCHEDULES, create_medallion_dag

# ==============================================================================
# DAG Instances Generation
# ==============================================================================
# 1. 시장별 일간 수집·정제 DAG 등록 (Asia: KST 00:00, Crypto: KST 09:10, Global: EST/EDT 00:00)
#    data_interval_start가 곧 처리 대상 거래일(D-1)이므로 start_date는 2022-01-01로 정렬한다.
for _market, _timezone, _task_key, _schedule in MARKET_SCHEDULES:
    globals()[f"{_task_key}_dag"] = create_medallion_dag(
        dag_id=_task_key,
        description=f"{_market.upper()} 시장 일간 Bronze-Silver Long 원장 파이프라인",
        schedule=_schedule,
        timezone=_timezone,
        task_key=_task_key,
        layers=("bronze", "silver"),
        start_date=(2022, 1, 1),
        catchup=False,
        retries=3,
        retry_delay_minutes=10,
        max_retry_delay_minutes=30,
        # 월별 단일 data.parquet Atomic PUT Upsert의 동시 Lost Update 경합 차단을 위해 1로 직렬화
        max_active_runs=1,
        tags=("daily", _market),
    )

# 2. 전 시장 마감(Global 00:00 EST/EDT) 이후 통합 Gold Feature Store 적재 DAG 등록 (depends_on_past=True)
daily_gold_feature_store_dag = create_medallion_dag(
    dag_id="daily_gold_feature_store",
    description="5대 도메인 Silver 통합 Gold Feature Store 보편 파생 피처 적재 파이프라인",
    schedule="0 1 * * *",
    timezone="America/New_York",
    task_key="daily_feature_store",
    layers=("gold",),
    start_date=(2022, 1, 1),
    catchup=False,
    retries=3,
    retry_delay_minutes=10,
    max_retry_delay_minutes=30,
    max_active_runs=1,
    tags=("daily", "gold", "feature_store"),
)
