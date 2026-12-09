# AssetMind Infrastructure (`infra/`)

로컬 개발 환경 및 클라우드 운영 배포에 필요한 모든 인프라 자산(오케스트레이션·초기화 스크립트·모듈화 배포 정의)을 통합 관리하는 디렉토리입니다.

## 현재 구성
- `dags/`: Airflow 일간·구간 백필·헬스체크 DAG 정의
- `scripts/`: 인프라 기동(`setup.sh`), 스토리지 초기화(`init_aws.sh`, `init_minio.sh`), 환경·DB 초기화(`init_poetry.sh`, `init_airflow.sh`, `init_postgres.py`, `get_pipeline_task_info.sh`) 스크립트

## 확장 계획
- `modules/`: 서비스별 인프라 모듈 YAML (예: 스토리지·DB·오케스트레이션·앱 서비스)
- `local/`: 로컬 개발용 컨테이너 조합 진입점 (`data/local/` 볼륨 마운트)
- `prod/`: AWS 운영 배치·서비스 배포 정의
