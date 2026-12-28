[← AssetMind README](../../README.md) · **전체 파이프라인** · [데이터 흐름](./data_flow.md) · [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) | [모델링 전체](./modeling_pipeline.md) · [모델 코어](./modeling_models.md) · [최적화·과적합](./modeling_optimization.md) · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind 전체 데이터 파이프라인 & 실행 인프라 아키텍처

> **4개 금융 API(`KIS` · `ECOS` · `FRED` · `UPBIT`)의 354개 활성 시계열을 단일 실행 계약(`execute_etl_request`)과 S3 조건부 락으로 직렬화해, 메달리온 아키텍처(Medallion Architecture) 4계층(`Bronze → Silver → Gold Feature Store → Gold Data Mart`)과 카탈로그로 적재하는 서버리스·로컬 겸용 배치 파이프라인**

| 항목 | 현행 기준 (SSOT) |
| :--- | :--- |
| **문서 범위** | 종단간(End-to-End) 구조 · 트리거 · CLI/Lambda 단일 계약 · S3 분산 락 · EventBridge 스케줄 · 설정/메타데이터 단일 진실 공급원(Single Source of Truth, SSOT) · 의사결정 로그 색인 |
| **상세 위임 문서** | 이원 시점(Bi-temporal)·S3 물리 스키마 매트릭스 → [데이터 흐름](./data_flow.md) · 계층별 클래스/수식 상세 → [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) |
| **3대 진입점** | ① 통합 CLI [`__main__.py#main`](../../core/src/cli/__main__.py#L18-L42) (`python -m src.cli etl ...`) ② AWS Lambda [`etl_lambda.py#handler`](../../infra/prod/entrypoints/etl_lambda.py#L20-L45) ③ 조합 루트(Composition Root) [`main.py#run_workflow`](../../core/src/main.py#L43-L136) (환경변수 단독 [`main.py#main`](../../core/src/main.py#L139-L181)) |
| **운영·로컬 런타임** | AWS EventBridge Scheduler + Lambda(`linux/arm64`, 1,024 MB / 900 s) + S3 3버킷 + SSM Parameter Store / 로컬 Docker Compose + MinIO 격리 네트워크 |

### 계층별 핵심 모듈·패러다임·책임 요약

| 계층 | 핵심 모듈 및 진입 심볼 | 설계 패러다임 | 핵심 책임 | 상세 문서 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 트리거 & 어댑터** | [`etl_lambda.py`](../../infra/prod/entrypoints/etl_lambda.py#L20-L45)([`_load_ssm_environment`](../../infra/prod/entrypoints/etl_lambda.py#L63-L98)), [`__main__.py`](../../core/src/cli/__main__.py#L18-L42), [`etl_run.sh`](../../infra/scripts/etl_run.sh), [`etl_backfill.sh`](../../infra/scripts/etl_backfill.sh), [`manual-etl.yml`](../../.github/workflows/manual-etl.yml) | 어댑터(Adapter) · 순수 JSON 계약 | EventBridge·GitHub 오픈아이디 커넥트(OpenID Connect, OIDC)·로컬 CLI 요청 정규화, SSM 웜(Warm) 1회 적재, `stdout` 순수 JSON 출력(`stderr` 로그 격리) | 본 문서 1~3절 |
| **2. 계획 & 직렬화** | [`cli/etl.py`](../../core/src/cli/etl.py)([`EtlStep`](../../core/src/cli/etl.py#L78-L112)·[`register_etl_subparser`](../../core/src/cli/etl.py#L388-L427)), [`common/s3_lock.py`](../../core/src/common/s3_lock.py#L90-L141) | 선언적 계획 · 조건부 쓰기(Conditional Write) | 4계층 위상 정렬(Topological Sort) 실행 스텝 생성, `dry_run` 무부작용 조기 반환, S3 `IfNoneMatch`/`IfMatch` 직렬화 락 관리 | 본 문서 2~3절 |
| **3. 조합 루트 & 팩토리** | [`main.py`](../../core/src/main.py#L43-L136), [`pipeline_factory.py`](../../core/src/pipeline/pipeline_factory.py)([`resolve_workflow_jobs`](../../core/src/pipeline/pipeline_factory.py#L34-L110)·[`create_pipeline`](../../core/src/pipeline/pipeline_factory.py#L113-L202)) | 의존성 주입(Dependency Injection, DI) · 판별 공용체(Discriminated Union) | 워크플로우 유형별(`Bronze`/`Silver`/`Gold`/`GoldDataMart`) 서비스 그래프 조립, 활성 공급자 시크릿 선별 로드, 카탈로그 CSV 작업 전개 | 본 문서 1~2절 |
| **4. 설정 & 시크릿** | [`config/config.py`](../../core/src/config/config.py#L26-L112), [`config/secrets.py`](../../core/src/config/secrets.py#L57-L201), [`configs/`](../../configs/global.yaml) | 무상태 계층 병합 · Pydantic V2 검증 | `global` + 도메인 YAML + `env/{env}.yaml` + 런타임 오버라이드 병합, 명시적 alias 전용 시크릿 로드(평문 비노출) | 본 문서 4절 |
| **5. 오케스트레이션** | [`abstract_pipeline.py`](../../core/src/pipeline/abstract_pipeline.py#L155-L217), [`bronze_pipeline.py`](../../core/src/pipeline/bronze_pipeline.py#L57-L455), [`silver_pipeline.py`](../../core/src/pipeline/silver_pipeline.py#L70-L684), [`gold_pipeline.py`](../../core/src/pipeline/gold_pipeline.py#L69-L750), [`gold_data_mart_pipeline.py`](../../core/src/pipeline/gold_data_mart_pipeline.py#L72-L729) | 템플릿 메서드(Template Method) · 비동기 컨텍스트 매니저 | 일간(`TODAY`)·구간(`RANGE`) 배치 생명주기 제어, 상류 매니페스트·완결성 게이트 검증, 계층별 병렬 판독·산출·적재 조율 | [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) |
| **6. 증적·게이트·카탈로그** | [`controls/manifest.py`](../../core/src/pipeline/controls/manifest.py), [`controls/validators.py`](../../core/src/pipeline/controls/validators.py), [`controls/catalog.py`](../../core/src/pipeline/controls/catalog.py#L357-L493) (`publish_silver_catalog`·`publish_gold_catalog`) | 불변 증적 · 컬럼 프루닝(Column Pruning) 온라인 집계 | Bronze→Silver→Gold→Data Mart 매니페스트 체인 기록·검증, Silver(`tables.json`·`series.csv`) 및 Gold/Data Mart(`catalog.json`) 단일 PUT 발행 | [데이터 흐름](./data_flow.md) |
| **7. 수집 & 변환** | [`extractor/`](../../core/src/extractor/extractor_service.py), [`transformer/`](../../core/src/transformer/transformer_service.py) | 전략(Strategy) · 프로바이더 팩토리 | 4개 외부 API 비동기 수집(청크 분할·오버랩·레이트 리미트·SSM 토큰 캐시) 및 응답 스키마 정규화 | [Bronze](./bronze.md) · [Silver](./silver.md) |
| **8. 피처·전처리·조립** | [`feature/`](../../core/src/feature/store/panel_features.py), [`preprocessor/`](../../core/src/preprocessor/preprocessor_service.py), [`builder/`](../../core/src/builder/silver_table_builder.py) | 순수 함수형 벡터화 · 시점 정합성(Point-in-Time, PIT) | 5대 도메인 Long 원장 조립, 보편 패널·교차 도메인 피처 산출, 인과 시점 기준(As-Of) 결합·전처리·태스크 타겟/마스크 조립 | [Silver](./silver.md) · [Gold](./gold.md) |
| **9. 스토리지 I/O & 시간** | [`reader/`](../../core/src/reader/reader_service.py), [`loader/`](../../core/src/loader/loader_service.py), [`common/dates.py`](../../core/src/common/dates.py), [`common/s3.py`](../../core/src/common/s3.py) | 프로바이더 추상화 · 단일 시간 SSOT | JSONL+Zstd 번들 및 Parquet 월별 업서트(Upsert) I/O, `ZoneInfo("Asia/Seoul")` 기반 KST 벽시계·KRX 16:00 컷오프·`available_at` 산출 | [데이터 흐름](./data_flow.md) |

## 1. 전체 구조 — 컴포넌트 다이어그램

상시 가동 스케줄러(Airflow)나 별도 메타데이터 DB 없이 운영(AWS EventBridge Scheduler + Lambda(`arm64`) + S3 3버킷)과 로컬(Docker Compose + MinIO) 배치를 `execute_etl_request` 단일 계약으로 통합 운영한다.

```mermaid
flowchart LR
    subgraph Triggers["실행 트리거"]
        T_CLI["로컬 CLI 래퍼 (etl_run.sh · etl_backfill.sh · Compose)"]
        T_GHA["GitHub Actions OIDC (manual-etl.yml · workflow_dispatch)"]
        T_EB["EventBridge Scheduler 3종 (asia · crypto · global-gold)"]
    end
    subgraph Adapters["진입 어댑터"]
        A_CLI["src.cli.__main__ (stdout JSON · stderr 로그 분리)"]
        A_LAM["etl_lambda.handler (Lambda arm64 · 1024MB · 900s)"]
        A_SSM["AWS SSM Parameter Store (시크릿 · KIS 토큰 캐시)"]
    end
    subgraph Core["계획 · 직렬화 · 조립 코어"]
        C_ETL["cli/etl.py (execute_etl_request · plan_etl_steps)"]
        C_LOCK["common/s3_lock.py (S3 조건부 락 · _locks/etl/{scope}.lock)"]
        C_MAIN["main.py & pipeline_factory.py (조합 루트 · DI 조립)"]
        C_CFG["config.py · secrets.py · configs/ · data/metadata/ (SSOT)"]
    end
    subgraph Orchestrators["4계층 오케스트레이터 & 카탈로그"]
        P_BR["BronzePipeline (API 수집 · JSONL+Zstd · 매니페스트)"]
        P_SV["SilverPipeline (매니페스트 검증 · 5도메인 Long Upsert)"]
        P_GF["GoldPipeline (Feature Store 5도메인 + cross_domain)"]
        P_GM["GoldDataMartPipeline (인과 As-Of · 전처리 · 타겟/마스크)"]
        P_CAT["controls/catalog.py (Silver/Gold/Data Mart 단일 PUT)"]
    end
    subgraph External["외부 금융 API (4대 프로바이더)"]
        EXT["KIS (169) · ECOS (91) · FRED (87) · UPBIT (7) = 활성 354 시계열"]
    end
    subgraph Storage["S3 3버킷 스토리지 (prod: AWS S3 · dev: MinIO)"]
        S_BR["bronze 버킷 (bronze/api_raw/ · _manifests/)"]
        S_SV["silver 버킷 (silver/{5도메인}/ · _manifests/ · _catalog/)"]
        S_GD["gold 버킷 (gold/feature_store/ · data_mart/ · _manifests/ · 각 _catalog/ · 루트 _locks/)"]
    end

    T_CLI --> A_CLI --> C_ETL
    T_GHA & T_EB --> A_LAM
    A_LAM --> C_ETL
    A_SSM -.->|Warm 1회 적재| A_LAM
    C_CFG -.->|설정·작업 명세| C_ETL
    C_CFG -.->|DI 조립·시크릿| C_MAIN
    C_ETL --> C_LOCK & C_MAIN & P_CAT
    C_LOCK <--> S_GD
    C_MAIN --> P_BR & P_SV & P_GF & P_GM
    EXT --> P_BR --> S_BR --> P_SV --> S_SV --> P_GF --> S_GD --> P_GM --> S_GD
    S_SV -.->|프루닝 스캔| P_CAT
    S_GD -.->|프루닝 스캔| P_CAT
    P_CAT --> S_SV & S_GD
```

- **단일 계약 수렴**: 로컬 셸([`etl_run.sh`](../../infra/scripts/etl_run.sh#L1-L14)·[`etl_backfill.sh`](../../infra/scripts/etl_backfill.sh#L1-L54))·GitHub OIDC([`manual-etl.yml`](../../.github/workflows/manual-etl.yml#L1-L219))·EventBridge([`schedules.yaml`](../../infra/prod/schedules.yaml#L1-L57)) 모두 [`execute_etl_request`](../../core/src/cli/etl.py#L297-L385)의 동일 16키 화이트리스트 규격 호출.
- **프리픽스 비중첩 불변식**: `gold` 버킷 내 `gold/feature_store/`와 `gold/data_mart/{task_id}/` 경로 중첩은 [`workflows.py#_validate_data_mart_contract`](../../core/src/config/schemas/pipeline/workflows.py#L326-L357)가 차단하며, 락 오브젝트(`_locks/etl/{scope}.lock`)는 `gold/` 프리픽스 밖 버킷 루트에 격리.
- **지연 임포트(Lazy Import)**: `cli/etl.py`·`pipeline_factory.py`가 실행 대상 계층만 런타임 임포트해 `dry_run` 및 미사용 계층의 `pandas`/`pyarrow` 로딩 회피.

## 2. 단일 계약 실행 흐름 — 시퀀스 다이어그램

```mermaid
sequenceDiagram
    autonumber
    participant Caller as 호출자 (EventBridge · OIDC · CLI)
    participant Adapter as 어댑터 (etl_lambda / __main__)
    participant SSM as AWS SSM
    participant Core as cli/etl.py (execute_etl_request)
    participant Lock as s3_lock.py (gold 루트 _locks/)
    participant Factory as main.py & pipeline_factory
    participant Pipe as 4계층 파이프라인
    participant Cat as controls/catalog.py

    Caller->>Adapter: ETL 요청 페이로드 (action, layers, group, ...)
    opt Lambda 경로 (etl_lambda.py)
        Adapter->>Adapter: _normalize_event 타입 검증·얕은 복사 (Fail-Fast)
        Adapter->>SSM: SSM_PARAMETER_PREFIX 설정 & Warm 미적재 시 _load_ssm_environment 1회 조회
        SSM-->>Adapter: os.environ.setdefault 커밋 및 접두사 캐시 등록
    end
    Adapter->>Core: execute_etl_request(payload)
    Core->>Core: _parse_etl_payload (16키 · 엄격 bool) & plan_etl_steps (4계층 위상 정렬)
    alt dry_run == True
        Core-->>Adapter: status=DRY_RUN 계획 JSON 반환 (로그·S3·락·시크릿 무부작용)
    else 실실행 (dry_run == False)
        Core->>Core: LogManager.configure() & S3Settings()
        opt no_lock == False (기본, True면 nullcontext)
            Core->>Lock: acquire_s3_lock (_locks/etl/{scope}.lock)
            alt 신규 획득 또는 만료 락 IfMatch 탈취 성공
                Lock-->>Core: lock_info (owner_id, acquired_at, expires_at)
            else 유효 락 점유·재시도 초과
                Lock-->>Caller: raise S3LockAcquisitionError (S3_LOCK_CONFLICT) 중단
            end
        end
        loop 단일 asyncio.run: bronze → silver → gold_feature_store → gold_data_mart → catalog
            alt step.kind == workflow
                Core->>Factory: await run_workflow(...) → 시크릿 선별 로드 · create_pipeline()
                Factory->>Pipe: async with pipeline: await pipeline.run_batch(...)
                Pipe-->>Factory: 배치 결과 (SUCCESS / EMPTY_DATA / EMPTY_JOBS)
                Factory-->>Core: 결과 반환 (실패 상태 시 RuntimeError 전파)
            else step.kind == catalog
                Core->>Cat: publish_silver_catalog / publish_gold_catalog
                alt 발행 성공
                    Cat-->>Core: S3 카탈로그 키 매핑 반환
                else 예외 & (action == catalog 또는 catalog_strict)
                    Cat-->>Core: 예외 즉시 전파 (배치 실패)
                else 후행 발행 예외 & catalog_strict == False (기본)
                    Core->>Core: mask_sensitive_text 경고 · status=WARNING 격리 (데이터 보존)
                end
            end
        end
        opt 락 획득 상태 (finally)
            Core->>Lock: _release_s3_lock (owner_id 일치 시 DeleteObject · 예외 시 지연 경고)
        end
        Core-->>Adapter: status=SUCCESS 또는 SUCCESS_WITH_WARNINGS JSON
        Adapter-->>Caller: 응답 반환 (CLI: stdout 순수 JSON · exit 0)
    end
```

### 단일 실행 계약 핵심 불변식

| 항목 | 계약 상세 | 근거 코드 |
| :--- | :--- | :--- |
| **4대 액션 (`ETL_ACTIONS`)** | `run`(단건 일배치 `TODAY`), `backfill`(구간 분할 `RANGE`, `chunk_by`: `none`/`year`/`month` → `split_date_range`), `catalog`(단독 발행), `workflow`(개별 워크플로우 ID) | [`etl.py`](../../core/src/cli/etl.py#L49-L63), [`split_date_range`](../../core/src/cli/etl.py#L151-L192), [`plan_etl_steps`](../../core/src/cli/etl.py#L195-L294) |
| **허용 페이로드 16키** | `action`, `layers`, `group`, `date`, `start_date`, `end_date`, `chunk_by`, `timezone`, `catalog_layer`, `workflow_id`, `lock_ttl_seconds`, `lock_scope`, `publish_catalog`, `dry_run`, `no_lock`, `catalog_strict` (불리언 4키 엄격 `bool`, 미지원 키 조기 실패(Fail-Fast)) | [`etl.py`](../../core/src/cli/etl.py#L44-L72), [`_parse_etl_payload`](../../core/src/cli/etl.py#L650-L687) |
| **4계층 위상 순서** | 임의 순서 입력도 `bronze` → `silver` → `gold_feature_store` → `gold_data_mart`로 중복 제거·정렬, `publish_catalog=True`이면 맨 끝 1회만 `catalog` 부착 | [`ETL_LAYERS`](../../core/src/cli/etl.py#L49-L51), [`_normalize_layers`](../../core/src/cli/etl.py#L491-L512) |
| **D-1 기준일·타임존** | `run`에서 `date` 미지정 시 `timezone` > Gold 전용(`America/New_York`) > 그룹 기본(`asia`/`crypto`/`all`: `Asia/Seoul`, `global`: `America/New_York`) 순 로컬 직전일(D-1) 산출(일광절약시간(Daylight Saving Time, DST) 안전) | [`resolve_default_target_date`](../../core/src/cli/etl.py#L118-L148), [`_plan_run_steps`](../../core/src/cli/etl.py#L575-L615) |
| **CLI `stdout` 격리** | `__main__.py`가 실행 전체를 `redirect_stdout(sys.stderr)`로 감싸 로그를 `stderr`로 분리, `stdout`에 UTF-8 JSON 1줄만 출력(예외 시 마스킹 후 종료 코드 `1`) | [`__main__.py`](../../core/src/cli/__main__.py#L18-L42) |
| **기본 락 스코프 분기** | `lock_scope` 미지정 시 `action == "catalog"`이면 `catalog` (`_locks/etl/catalog.lock`), 그 외는 `pipeline` (`_locks/etl/pipeline.lock`) 적용 | [`etl.py#L666-L669`](../../core/src/cli/etl.py#L666-L669) |

## 3. 분산 락 상태 전이 & 실행 인프라

### 3.1 S3 조건부 쓰기 분산 락 (`s3_lock.py`)

외부 DB 없이 `gold` 버킷 루트 `_locks/{domain}/{scope}.lock`([`build_lock_key`](../../core/src/common/s3_lock.py#L70-L87), 순수 ASCII `[A-Za-z0-9_-]+` 검증으로 경로 이탈·유니코드 우회 차단)에 [`acquire_s3_lock`](../../core/src/common/s3_lock.py#L90-L141)이 `IfNoneMatch="*"`와 엔티티 태그(Entity Tag, ETag) `IfMatch`로 직렬화한다. 기본 만료 시간(Time To Live, TTL)은 Lambda 최대 900초를 상회하는 **1,200초(20분)**다.

```mermaid
stateDiagram-v2
    [*] --> Unlocked : 락 오브젝트 미존재
    Unlocked --> Held : PutObject(IfNoneMatch=*) 성공 (UUID4 owner_id 기록)
    Held --> Unlocked : 작업 완료 → GetObject owner_id 일치 → DeleteObject
    Held --> Conflict : 타 실행 412/409 → now_utc가 expires_at 미만 (S3LockAcquisitionError)
    Conflict --> Held : 기존 소유자 점유 유지 (경합 호출자 종료)
    Held --> Stale : TTL 만료 (now_utc가 expires_at 이상) 또는 파싱 불가
    Stale --> Held : ETag 존재 → PutObject(IfMatch=etag) 원자적 탈취 (최대 2회)
    Stale --> Unlocked : 탈취 직전 동시 삭제 (404/NoSuchKey) → IfNoneMatch 재시도
    Stale --> Conflict : ETag 부재 또는 재시도 초과 (S3LockAcquisitionError)
    Held --> Held : TTL 초과 후 타 실행 탈취 시 해제 단계 owner_id 불일치 → 삭제 생략·지연 경고
```

- **오류 유형 분리**: 점유 경합·탈취 초과·`ETag` 부재는 [`S3LockAcquisitionError`](../../core/src/common/s3_lock.py#L37-L64)(`S3_LOCK_CONFLICT`, `should_retry=True`), IAM·네트워크 등 일반 SDK 예외는 `AriaError`(`S3_LOCK_ERROR`, `should_retry=True`)로 구분.
- **본문 예외 보호**: [`_release_s3_lock`](../../core/src/common/s3_lock.py#L393-L420)은 정상 해제 시 로거 미초기화, 소유자 불일치·예외 분기만 `contextlib.suppress(Exception)` 지연 경고 기록으로 업무 예외 마스킹 차단.

### 3.2 경량 `linux/arm64` 컨테이너 & AWS 서버리스 운영 스택

| 영역 | 핵심 구성·수치·정책 | 근거 파일 |
| :--- | :--- | :--- |
| **멀티스테이지 컨테이너** | `lambda/python:3.12` 2단계 멀티스테이지 빌드(Multi-stage Build). `/opt/venv`에 `main` ETL 12종만 설치(`model` 12종 제외), Python 바이트코드 정리 후 런타임 코드·설정·메타데이터만 복사(`APP_ENV=prod`) | [`etl.Dockerfile`](../../infra/docker/etl.Dockerfile#L1-L52), [`pyproject.toml`](../../pyproject.toml#L9-L45) |
| **Lambda 배포·재시도** | `deploy.sh --service etl`이 `linux/arm64` ECR 푸시·배포(`assetmind-{env}-etl`, **1,024 MB · 900 s**). 비동기 재시도 `0` + `OnFailure=SNS`, 전달 재시도는 EventBridge(3회·3,600 s) 전담 | [`deploy.sh`](../../infra/prod/deploy.sh#L57-L155), [`schedules.yaml`](../../infra/prod/schedules.yaml#L8-L12) |
| **부트스트랩·관측성** | S3 3버킷(퍼블릭 차단·AES256·멀티파트 7일)·ECR(10개)·로그(30일)·최소 권한 IAM·SNS·CloudWatch 알람 3종(`Errors`/`Duration>=80%`/`Throttles`) 멱등성(Idempotency) 구성, `resource_exists` 미존재 7종만 `1` 반환 | [`bootstrap.sh`](../../infra/prod/bootstrap.sh#L165-L322), [`init_s3.sh`](../../infra/prod/init_s3.sh#L40-L71), [`etl-lambda.json`](../../infra/prod/policies/etl-lambda.json#L1-L104), [`_common.sh`](../../infra/prod/_common.sh#L4-L21) |
| **서버리스 API 인증** | NAT Gateway 미사용 대응: ① `UPBITSettings` 선택 키 쌍(`None` 허용·반쪽 키 차단) 키리스 시세 조회 ② `KIS_TOKEN_CACHE_SSM_PARAM`(`/assetmind/{env}/cache/kis_access_token`) 토큰 캐시 공유 | [`secrets.py`](../../core/src/config/secrets.py#L204-L292), [`etl-lambda.json`](../../infra/prod/policies/etl-lambda.json#L31-L55) |
| **GitHub OIDC 백필** | `manual-etl.yml`(`timeout-minutes: 20`)이 OIDC로 `assetmind-prod-etl` 동기 호출, `--cli-read-timeout 960`·`AWS_MAX_ATTEMPTS: "1"` 강제 및 `FunctionError` 검출(기본 `dry_run: true`) | [`manual-etl.yml`](../../.github/workflows/manual-etl.yml#L1-L219), [`github-oidc.json`](../../infra/prod/policies/github-oidc.json#L1-L13) |

### 3.3 로컬 MinIO 격리 네트워크 & 개발 환경

- **Compose 조합**: [`compose.yaml`](../../infra/local/compose.yaml#L1-L23)이 모듈형 [`minio.yaml`](../../infra/modules/minio.yaml#L1-L54)·[`etl.yaml`](../../infra/modules/etl.yaml#L1-L30)을 통합.
- **3계층 네트워크 격리**: ① `assetmind_internal`(`internal: true`, 외부 차단 S3 내부망: `minio`·`minio-init`·`etl`) ② `assetmind_local`(`minio` 전용, `127.0.0.1:9000`·`9001` 루프백 한정 바인딩) ③ `assetmind_egress`(`etl` 전용, 4대 금융 API 아웃바운드 허용).
- **시크릿·컨테이너 격리**: `minio`/`minio-init`에 `env_file` 미마운트(API 키 차단), `minio-init`이 `data-pipeline-dev-{bronze,silver,gold}` 3버킷 자동 생성. `etl`(`profiles: ["etl"]`)은 운영 동일 이미지에 `APP_ENV=dev`·`S3_ENDPOINT_URL=http://minio:9000`·`read_only: true`·`tmpfs: ["/tmp"]` 적용.
- **로컬 셸 래퍼·운영 가드**: [`etl_run.sh`](../../infra/scripts/etl_run.sh#L1-L14)·[`etl_backfill.sh`](../../infra/scripts/etl_backfill.sh#L1-L54)가 `.venv/bin/python`(폴백 `poetry run`)으로 CLI 위임. `etl_backfill.sh`는 `APP_ENV=prod`에서 `--dry-run`/`--yes` 미지정 시 `'yes'` 확인 강제.

## 4. 운영 스케줄 · 설정 · 메타데이터 SSOT

### 표 1. AWS EventBridge Scheduler 일간 운영 스케줄 (`schedules.yaml`)

> 공통 정책: `flexible_time_window.mode: "OFF"` · `retry_policy`(최대 3회 / 3,600 s) ([`schedules.yaml`](../../infra/prod/schedules.yaml#L8-L12)). 3번 스케줄 식별자는 `bronze-silver-global-gold-feature-store`이나 현행 페이로드에 `gold_data_mart`까지 포함 ([`schedules.yaml#L43-L57`](../../infra/prod/schedules.yaml#L43-L57)).

| 스케줄명 | Cron (6필드) | 타임존 (시각) | 대상 레이어 (`layers`) | 그룹 | 카탈로그 | 전개 워크플로우 및 활성 시계열 규모 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **`bronze-silver-asia`** | `cron(0 0 * * ? *)` | `Asia/Seoul` (00:00) | `bronze`, `silver` | `asia` | `false` | `bronze_daily_asia` → `silver_daily_asia` (거시 97 · 시장 85 = **182개**) |
| **`bronze-silver-crypto`** | `cron(10 9 * * ? *)` | `Asia/Seoul` (09:10 · UTC 00:10) | `bronze`, `silver` | `crypto` | `false` | `bronze_daily_crypto` → `silver_daily_crypto` (Upbit 가상자산 = **7개**) |
| **`bronze-silver-global-gold-feature-store`** | `cron(0 0 * * ? *)` | `America/New_York` (ET 00:00, DST 반영) | `bronze`, `silver`, `gold_feature_store`, `gold_data_mart` | `global` | `true` (`all`) | `bronze_daily_global` → `silver_daily_global` (거시 84 · 시장 70 · 원자재 11 = **165개**) → `gold_daily_feature_store` → `gold_data_mart_kospi_swing_20d` → `catalog(all)` |

### 표 2. 선언적 설정(`configs/`) 및 354개 활성 시계열 메타데이터(`data/metadata/`) SSOT

[`load_config`](../../core/src/config/config.py#L26-L112)가 `global.yaml` + 도메인 설정 → `env/{APP_ENV}.yaml`(미설정 시 실패 안전(Fail-Safe) `"dev"`) → `overrides` 순으로 무상태 병합·검증한다. 민감 자격증명은 [`BaseSecretSettings`](../../core/src/config/secrets.py#L57-L201)·[`S3Settings`·`validate_provider_settings`](../../core/src/config/secrets.py#L295-L400)가 `init > OS env > .env` 및 명시적 alias 전용 규칙으로 분리 로드한다.

| SSOT 경로 | 구분 | 현행 실측 규모 및 핵심 정책 | 참조 |
| :--- | :--- | :--- | :--- |
| **`configs/global.yaml`** | 전역 스토리지·로깅 | S3(`ap-northeast-2`, 300 s, 재시도 3회, 멀티파트 10 MB/동시 10), 3데이터셋(`bronze` JSON+Zstd · `silver`/`gold` Parquet+Snappy), `seed: 42`, Fail-Safe 버킷 `data-pipeline-dev-{layer}` | [`global.yaml`](../../configs/global.yaml#L1-L68) |
| **`configs/env/{dev,prod}.yaml`** | 환경 오버라이드 | `dev`: `DEBUG` + `data-pipeline-dev-{bronze,silver,gold}` / `prod`: `INFO` · 파일 핸들러 off · JSON 콘솔 + `data-pipeline-{bronze,silver,gold}` | [`dev.yaml`](../../configs/env/dev.yaml#L1-L23), [`prod.yaml`](../../configs/env/prod.yaml#L1-L24) |
| **`configs/pipeline/workflows.yaml`** | 워크플로우 (**8개**) | Bronze 3(`asia`/`global` 동시 10, `crypto` 5, `min_success_rate: 1.0`), Silver 3(상류 상속), Gold 1(`gold_daily_feature_store`: 4도메인, 룩백 210d · 기본 탐색 330d · `macro` 540d), Data Mart 1(`gold_data_mart_kospi_swing_20d`: 시평 20d · 국면 60d · `preprocess_enabled: true`) | [`workflows.yaml`](../../configs/pipeline/workflows.yaml#L1-L137) |
| **`configs/pipeline/sources/*.yaml`** | 수집 소스 (**21/29 활성**) | `macro` 13/13(FRED 4·ECOS 3·KIS 수급 6), `market` 5/5(KIS 국내/해외 지수·환율·ETF 2), `commodity` 2/3(FRED 현물·KIS ETF 활성, `kis_commodity` 23종 비활성), `crypto` 1/1(UPBIT), `equity` 0/3 · `derivatives` 0/4(확장 예약) | [`macro.yaml`](../../configs/pipeline/sources/macro.yaml#L1-L265), [`market.yaml`](../../configs/pipeline/sources/market.yaml#L1-L150), [`commodity.yaml`](../../configs/pipeline/sources/commodity.yaml#L1-L87), [`crypto.yaml`](../../configs/pipeline/sources/crypto.yaml#L1-L37) |
| **`configs/pipeline/schemas.yaml`** | 응답 스키마 (**14개**) | KIS 10종(국내/해외 지수·주식·파생, 해외 원자재, 수급 3), FRED 2종(`fred_series`, `fred_commodity_series`), ECOS 1종(`ecos_series`), UPBIT 1종(`upbit_candle`) | [`schemas.yaml`](../../configs/pipeline/schemas.yaml) |
| **`configs/pipeline/indicators.yaml`** | 교차 지표 (**18개**) | `spread` 11종 + `ratio_minus_one` 7종; 코드 내장 20종(고정 교차 4·수급 누적 12·달력 4)과 합쳐 Gold `cross_domain` 총 38종 | [`indicators.yaml`](../../configs/pipeline/indicators.yaml#L1-L191) |
| **`configs/pipeline/preprocessing.yaml`** | 전처리 정책 | `gap_thresholds`(`short_ratio: 0.10`, `medium_ratio: 0.25`), `lookback_window_size: 20`, `co_missing_threshold_ratio: 0.95`, 최종 관측치 이월(Last Observation Carried Forward, LOCF) + 전방 칼만 필터(Kalman Filter, $Q=0.05, R=1.0$) + 인과 사분위간 범위(Interquartile Range, IQR) 1.5x 클리핑 | [`preprocessing.yaml`](../../configs/pipeline/preprocessing.yaml#L1-L53) |
| **`data/metadata/*.csv`** | 제3정규형(Third Normal Form, 3NF) 마스터 | `exchanges`(11), `indices`(140: ACTIVE 137 / INACTIVE 3), `fx`(18), `crypto`(7), `commodities`(25), `macro`(181), 확장 예약 빈 스키마(`equities/{kospi200,kosdaq150,sp500}.csv`, `futures.csv`, `options.csv`) | [`data/metadata/README.md`](../../data/metadata/README.md) |
| **`data/metadata/vendor_symbols.csv`** | 벤더 심볼 (**활성 354**) | 총 380행 중 `is_active=true` 377행, `enabled=true` 소스 교차 적용 시 **354개**(`is_active=false` 3 + `kis_commodity` 23 제외) — **그룹**: `asia` 182(`KIS` 91·`ECOS` 91) / `global` 165(`FRED` 87·`KIS` 78) / `crypto` 7(`UPBIT` 7); **도메인**: `macro` 181·`market` 155·`commodity` 11·`crypto` 7; **공급자**: `KIS` 169·`ECOS` 91·`FRED` 87·`UPBIT` 7; **등급**: `core` 126·`aux` 228 | [`vendor_symbols.csv`](../../data/metadata/vendor_symbols.csv) |

## 5. 아키텍처 의사결정 로그 (`docs/decisions/`)

- [`medallion_five_domain_architecture.md`](../decisions/medallion_five_domain_architecture.md): 물리 3버킷·5도메인 원장·Gold 논리 분리, builder/feature 분리 및 17배 벡터화.
- [`etl_pit_integrity.md`](../decisions/etl_pit_integrity.md): `dates.py` KST SSOT·매니페스트·`available_at`·KRX 16:00 컷오프 확립.
- [`preprocess_causality.md`](../decisions/preprocess_causality.md): 휴장일 단면 선행 분리, 순수 전방 칼만 필터 전환 및 인과 IQR 공용 엔진 통합.
- [`four_api_data_enrichment.md`](../decisions/four_api_data_enrichment.md): 4대 API 354시계열 확장, KIS 14일 오버랩·심볼 교정, 온라인 프루닝 카탈로그 구축.
- [`aws_lightweight_batch.md`](../decisions/aws_lightweight_batch.md): EventBridge·Lambda(arm64)·S3 락 전환, ETL/ML 분리 및 UPBIT 키리스.
- [`gold_data_mart.md`](../decisions/gold_data_mart.md): 태스크별 Data Mart 구축, 결측·조기 공시 누출 차단 및 전처리 고속 경로 도입.
