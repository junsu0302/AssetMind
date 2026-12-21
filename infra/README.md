# AssetMind Infrastructure (`infra/`)

로컬 개발 환경(MinIO · ETL 컨테이너)과 AWS 경량 운영 배치(EventBridge Scheduler · Lambda `arm64` · S3 · SSM)를 단일 디렉토리에서 통합 관리합니다.
`infra/` 내부의 모든 YAML 확장자는 `.yaml`로 통일합니다.

## 디렉토리 구조

| 경로 | 역할 |
| :--- | :--- |
| `docker/etl.Dockerfile` | `public.ecr.aws/lambda/python:3.12` 기반 멀티스테이지 공용 이미지(`main` 의존성만 `/opt/venv` 격리 설치) |
| `docker/etl.Dockerfile.dockerignore` | BuildKit 전용 빌드 컨텍스트 제외 규칙(시크릿·로컬 데이터·노트북·테스트 제외) |
| `modules/minio.yaml` | 로컬 MinIO 서비스(`127.0.0.1:9000/9001`) 및 `minio-init` 버킷 초기화 모듈 |
| `modules/etl.yaml` | 로컬 ETL 배치 실행 컨테이너 모듈(`profiles: ["etl"]`, `read_only: true`, `tmpfs: ["/tmp"]`) |
| `local/compose.yaml` | `modules/`를 `include`로 조합하는 로컬 개발 진입점(`assetmind_internal`, `assetmind_local`, `assetmind_egress`) |
| `local/.env.example` | 로컬 환경변수 템플릿(플레이스홀더 전용, 실제 시크릿 금지) |
| `prod/entrypoints/etl_lambda.py` | AWS Lambda 진입점 어댑터(SSM warm 캐시 적재 후 `src.cli.etl.execute_etl_request` 위임) |
| `prod/policies/` | IAM 최소 권한 정책 템플릿(`etl-lambda.json`, `github-oidc.json`) |
| `prod/schedules.yaml` | EventBridge Scheduler 3종(`bronze-silver-asia`, `bronze-silver-crypto`, `bronze-silver-global-gold-feature-store`) 선언적 정의 |
| `prod/_common.sh` | AWS 운영 스크립트 공용 헬퍼(`resource_exists`, source 전용) |
| `prod/init_s3.sh` | S3 메달리온 3버킷(`bronze`/`silver`/`gold`) 멱등 생성 및 보안 정책(퍼블릭 차단·SSE-S3·수명주기) |
| `prod/bootstrap.sh` | AWS 최초 1회 멱등 프로비저닝(S3·ECR·Log Group·IAM Role·SNS·CloudWatch 알람·선택 GitHub OIDC) |
| `prod/deploy.sh` | `--service etl` 기준 `linux/arm64` 빌드·ECR 푸시·Lambda 생성/갱신·스케줄 동기화 |
| `prod/teardown.sh` | `--service etl` 기준 AWS 리소스 정리(S3 버킷은 기본 보호) |
| `scripts/` | 로컬 셋업(`local_setup.sh`), MinIO 초기화(`init_minio.sh`), ETL 래퍼(`etl_run.sh`, `etl_backfill.sh`) |

## 로컬 기동

```bash
# 1. 환경변수 템플릿 복사 후 플레이스홀더(YOUR_*) 입력
cp infra/local/.env.example .env

# 2. 의존성 설치 + MinIO 기동 + 빠른 테스트 (--only-etl | --with-model | --skip-tests 지원)
./infra/scripts/local_setup.sh --with-model

# (선택) Docker Compose 직접 실행 (MinIO는 env_file 미마운트, MINIO_ROOT_* 치환을 위해 --env-file .env 필수)
docker compose --env-file .env -f infra/local/compose.yaml up -d
```

> **네트워크·시크릿 격리 참고:** `assetmind_internal`은 `internal: true`로 유지하며, `minio`만 호스트 루프백 포트(`127.0.0.1:9000/9001`) 접근성 보장을 위해 로컬 브리지(`assetmind_local`)를 병행 연결합니다(`minio-init`은 `assetmind_internal` 단독, 외부 인바운드는 `127.0.0.1` 바인딩으로 차단). 또한 `minio`/`minio-init`에는 `env_file`을 연결하지 않아 외부 API 키 주입을 차단합니다.

## ETL CLI 실행

모든 배치는 단일 진입점 `PYTHONPATH=core poetry run python -m src.cli etl {run|backfill|catalog|workflow}`를 사용합니다.

| 작업 | 실행 명령 예시 |
| :--- | :--- |
| 일간/단일 실행 | `./infra/scripts/etl_run.sh --layers bronze,silver --group asia --date 20261218` |
| 구간 백필 (로컬) | `./infra/scripts/etl_backfill.sh --layers bronze,silver --group global --from 20261201 --to 20261218 --chunk-by month --dry-run` |
| 구간 백필 (운영 가드) | `APP_ENV=prod ./infra/scripts/etl_backfill.sh ...` (`--dry-run`·`--yes`·`--help` 미지정 시 확인 프롬프트 출력) |
| 카탈로그 발행 | `PYTHONPATH=core poetry run python -m src.cli etl catalog --catalog-layer gold` |
| 단일 워크플로우 | `PYTHONPATH=core poetry run python -m src.cli etl workflow bronze_daily_asia --date 20261218` |
| 컨테이너 실행 | `docker compose --env-file .env -f infra/local/compose.yaml run --rm etl etl run --layers bronze,silver --group crypto --dry-run` |

## Phase B: AWS 운영 세팅 · 배포 · 정리

### 1. 최초 1회 프로비저닝 (`bootstrap.sh`)

```bash
APP_ENV=prod \
AWS_DEFAULT_REGION=ap-northeast-2 \
ALERT_EMAIL=you@example.com \
GITHUB_REPO=owner/AssetMind \
  ./infra/prod/bootstrap.sh --service etl
```

> **버킷 접두사 동기화 주의:** 기본 `S3_BUCKET_PREFIX`(`data-pipeline`)를 변경하면 `bootstrap.sh`가 `configs/env/prod.yaml`의 `bronze`/`silver`/`gold` 버킷명과의 불일치 경고를 출력합니다. 런타임 오류를 방지하려면 `configs/env/prod.yaml`의 `bronze`/`silver`/`gold` `bucket_name`을 동일한 접두사로 함께 갱신하세요.

### 2. SSM Parameter Store 시크릿 등록

`bootstrap.sh`는 시크릿 값을 생성하지 않습니다. 아래 경로에 `SecureString`으로 직접 등록하세요(`etl_lambda.py`가 `/assetmind/prod/providers` 하위 마지막 세그먼트를 환경변수 키로 1회 적재합니다).

| SSM 파라미터 경로 | 용도 |
| :--- | :--- |
| `/assetmind/prod/providers/KIS_APP_KEY` | KIS 앱 키 |
| `/assetmind/prod/providers/KIS_APP_SECRET` | KIS 앱 시크릿 |
| `/assetmind/prod/providers/KIS_BASE_URL` | KIS API 기본 URL |
| `/assetmind/prod/providers/FRED_API_KEY` | FRED API 키 |
| `/assetmind/prod/providers/FRED_BASE_URL` | FRED API 기본 URL |
| `/assetmind/prod/providers/ECOS_API_KEY` | ECOS API 키 |
| `/assetmind/prod/providers/ECOS_BASE_URL` | ECOS API 기본 URL |
| `/assetmind/prod/cache/kis_access_token` | KIS 액세스 토큰 캐시(Lambda가 런타임 갱신, 읽기/쓰기 허용 경로) |

### 3. 배포 및 스케줄 동기화 (`deploy.sh`)

```bash
APP_ENV=prod AWS_DEFAULT_REGION=ap-northeast-2 ./infra/prod/deploy.sh --service etl
```

- `bronze-silver-asia` (`Asia/Seoul` 00:00): `bronze_daily_asia → silver_daily_asia` (`layers: bronze,silver`, `group: asia`, `publish_catalog: false`)
- `bronze-silver-crypto` (`Asia/Seoul` 09:10): `bronze_daily_crypto → silver_daily_crypto` (`layers: bronze,silver`, `group: crypto`, `publish_catalog: false`)
- `bronze-silver-global-gold-feature-store` (`America/New_York` 00:00): `bronze_daily_global → silver_daily_global → gold_daily_feature_store → catalog` (`layers: bronze,silver,gold_feature_store`, `group: global`, `publish_catalog: true`)
- 수동 백필·재실행은 GitHub Actions **`Manual ETL Dispatch`** (`.github/workflows/manual-etl.yml`, OIDC 시크릿 `AWS_GITHUB_OIDC_ROLE_ARN` 필요)를 사용합니다.

### 4. 리소스 정리 (`teardown.sh`)

```bash
# 기본: 스케줄·알람·Lambda·ECR·Log Group·IAM Role·SNS 정리 (S3 버킷 보호)
APP_ENV=prod ./infra/prod/teardown.sh --service etl

# S3 버킷까지 삭제할 경우 두 플래그 모두 명시 필수
APP_ENV=prod ./infra/prod/teardown.sh --service etl --include-s3 --confirm-destroy
```
