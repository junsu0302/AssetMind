[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · [데이터 흐름](./data_flow.md) · **Bronze** · [Silver](./silver.md) · [Gold](./gold.md) | [모델링 전체](./modeling_pipeline.md) · [모델 코어](./modeling_models.md) · [최적화·과적합](./modeling_optimization.md) · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind Bronze 파이프라인 상세 설계

> **한 줄 요약**: 4개 외부 금융 API(KIS · ECOS · FRED · UPBIT)에서 총 **354개 활성 시계열**을 비동기 병렬 수집하고, 시장 그룹(`schedule_group`) 물리 키로 격리된 Zstandard(Zstd) 압축 JSON Lines(`jsonl.zst`) 소스 번들 적재와 `BronzeRunManifest` 원자적 영속화를 수행하는 메달리온(Medallion) 원천 수집 계층.
>
> **진입점(Entrypoint)**: [`main.py#run_workflow`](../../core/src/main.py#L43-L136) · [`pipeline_factory.py#create_pipeline`](../../core/src/pipeline/pipeline_factory.py#L113-L202) · [`bronze_pipeline.py#BronzePipeline.run_batch`](../../core/src/pipeline/bronze_pipeline.py#L123-L265)
>
> **관련 의사결정(ADR)**: [`four_api_data_enrichment.md`](../decisions/four_api_data_enrichment.md) · [`aws_lightweight_batch.md`](../decisions/aws_lightweight_batch.md) · [`etl_pit_integrity.md`](../decisions/etl_pit_integrity.md)

### 워크플로우 3종 운영 요약 (카탈로그 실측 기준)

| 워크플로우 ID | 스케줄 그룹 | 활성 작업 수 | 공급자 · 자산군 구성 | 소스 버킷 수 | 동시성 (`concurrency`) | 최소 성공률 (`min_success_rate`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| [`bronze_daily_asia`](../../configs/pipeline/workflows.yaml#L18-L26) | `asia` | **182종** | `ECOS` 91 · `KIS` 91 (`macro` 97 · `market` 85) | 12 | 10 | `1.0` (100%) |
| [`bronze_daily_global`](../../configs/pipeline/workflows.yaml#L28-L36) | `global` | **165종** | `FRED` 87 · `KIS` 78 (`macro` 84 · `market` 70 · `commodity` 11) | 10 | 10 | `1.0` (100%) |
| [`bronze_daily_crypto`](../../configs/pipeline/workflows.yaml#L38-L46) | `crypto` | **7종** | `UPBIT` 7 (`crypto` 7) | 1 | 5 | `1.0` (100%) |
| **합계** | **3개 시장 그룹** | **354종** | **4개 공급자 · 4개 활성 자산군** | **23 버킷 (고유 21 소스)** | — | **`1.0` 일괄 강제** |

- **카탈로그 소스 현황**: 선언 29개 중 **21개 활성**(비활성 8개: 중단 `kis_commodity` 1 · 미확정 개별주식 3 · 파생상품 4); `kis_overseas_index`(asia 12 · global 45 = 57종)·`kis_fx`(asia 13 · global 5 = 18종) 분할 소속으로 총 23 버킷(고유 활성 21개)
- **Bronze 고유 스토리지 계약**: 논리 데이터셋 `bronze`, 프리픽스 `bronze/api_raw`, Zstd 레벨 3 `jsonl.zst` 번들, Hive 파티션 `["provider", "source", "year", "month", "day"]` 및 `schedule_group` 파일명 격리([`global.yaml#L30-L52`](../../configs/global.yaml#L30-L52)); EventBridge 스케줄·S3 버킷명·전역 I/O 정책은 [전체 파이프라인](./data_pipeline.md)·[데이터 흐름](./data_flow.md) 참조

### 핵심 모듈 요약

| 모듈 파일 | 패러다임 | 핵심 책임 |
| :--- | :--- | :--- |
| [`pipeline_factory.py`](../../core/src/pipeline/pipeline_factory.py#L34-L258) ([전개](../../core/src/pipeline/pipeline_factory.py#L517-L742)) | 함수형 팩토리 | 카탈로그 CSV 전개(`resolve_workflow_jobs`), `exchanges.csv` 조인, 마스터 기본 키(Primary Key, PK)·외래 키(Foreign Key, FK)·주기 검증, `release_lag_days` 파싱 및 판별 공용체(Discriminated Union) 의존성 주입(Dependency Injection, DI) 조립(`create_pipeline`·`_create_bronze_pipeline`) |
| [`abstract_pipeline.py`](../../core/src/pipeline/abstract_pipeline.py#L43-L217) · [`bronze_pipeline.py`](../../core/src/pipeline/bronze_pipeline.py#L57-L455) | 추상 클래스 · 오케스트레이터(Orchestrator) | 비동기 생명주기(`__aenter__`/`__aexit__`), 실행일·구간 파싱(`parse_execution_date`·`parse_date_range`), 세마포어(Semaphore) 병렬 수집, `source_id` 번들 적재(`_bundle_and_load_sources`·`_load_source_bundle`), 매니페스트(Manifest) 선행 영속화 및 `min_success_rate` 판정 |
| [`extractor_service.py`](../../core/src/extractor/extractor_service.py#L24-L195) · [`extractor_factory.py`](../../core/src/extractor/extractor_factory.py#L31-L116) | 서비스 · 팩토리 | 공급자 시크릿 빠른 실패(Fail-Fast) 사전 검증, HTTP 세션·`job_id` 수집기 캐싱(`extract_job`), `ResolvedJobSpec` 지연 조립(`create_extractor`) 및 공급자당 단일 `IAuthStrategy` 이중 검사 잠금(Double-Checked Locking) 공유 |
| [`abstract_extractor.py`](../../core/src/extractor/providers/abstract_extractor.py#L39-L280) | 템플릿 메서드(Template Method) | `TODAY`/`RANGE`/`LEGACY` 기간 산출, `chunk_size` 분할·좌측 `chunk_overlap_days` 확장, 청크 병렬 호출(`MAX_CONCURRENT_REQUESTS=5`) |
| [`kis_extractor.py`](../../core/src/extractor/providers/kis_extractor.py#L29-L265) · [`ecos_extractor.py`](../../core/src/extractor/providers/ecos_extractor.py#L23-L234) · [`fred_extractor.py`](../../core/src/extractor/providers/fred_extractor.py#L21-L135) · [`upbit_extractor.py`](../../core/src/extractor/providers/upbit_extractor.py#L21-L126) | 프로바이더 수집기 4종 | KIS(업종 보정·`EGW00201/00202`·`output2/output`·`0.0` 차단), ECOS(2~5 세그먼트 경로 변수(Path Variable)·`INFO-200`·절단/중복 `TIME` 차단), FRED(`observations` 절단 차단), UPBIT(200건 캔들 페이지네이션(Pagination)) — 상세는 3절 참조 |
| [`auth.py`](../../core/src/extractor/adapters/auth.py#L31-L419) · [`http_client.py`](../../core/src/extractor/adapters/http_client.py#L17-L233) | 인증 · HTTP 어댑터 | KIS 4단계 토큰 캐시(메모리→파일 락→로컬 파일→선택 SSM `SecureString`), UPBIT 키리스(Keyless)/선택 `HS256` JWT, `aiohttp` 커넥션 풀(`30`)·타임아웃(`30s/10s`)·민감 정보 마스킹·상태 코드 예외 분류 |
| [`rate_limit_decorator.py`](../../core/src/common/decorators/rate_limit_decorator.py#L26-L258) · [`retry_decorator.py`](../../core/src/common/decorators/retry_decorator.py#L20-L224) | 공용 데코레이터 | 단조 시계(Monotonic Clock) 슬라이딩 윈도우(Sliding Window) 속도 제한(Rate Limiting, `max_wait_seconds=120.0`) 및 지수 백오프(Exponential Backoff)·균등 지터(Equal Jitter) 재시도 |
| [`loader_service.py`](../../core/src/loader/loader_service.py#L36-L249) · [`s3_zstd_loader.py`](../../core/src/loader/providers/s3_zstd_loader.py#L36-L375) | 적재 서비스 · 로더 | `(json, zstd)` 로더 지연 초기화, `schedule_group` 격리 Hive 키 조립, 경로 이탈 검증 및 Zstd 레벨 3 멀티파트 업로드 |
| [`manifest.py`](../../core/src/pipeline/controls/manifest.py#L56-L230) ([저장소](../../core/src/pipeline/controls/manifest.py#L406-L506) · [계수](../../core/src/pipeline/controls/manifest.py#L844-L870)) | 제어 모델 · 저장소 | `BronzeRunManifest`·`SourceBundleRecord`·`JobRunRecord` 직렬화(Serialization), `S3ManifestStore` 단일 PUT/GET 및 `count_extracted_records` 집계 |
| [`sources.py`](../../core/src/config/schemas/pipeline/sources.py#L40-L174) · [`workflows.py`](../../core/src/config/schemas/pipeline/workflows.py#L76-L120) · [`dtos.py`](../../core/src/common/dtos.py#L21-L114) | 스키마 · 데이터 전송 객체(Data Transfer Object, DTO) | Pydantic v2 엔드포인트·카탈로그·워크플로우 계약 검증, 불변 `ResolvedJobSpec`·가변 `RequestDTO`/`ExtractedDTO` 및 `normalize_extract_mode` |

## 1. 실행 흐름 — 시퀀스 다이어그램

`main.run_workflow`는 `resolve_workflow_jobs`로 카탈로그 전개 검증과 활성 공급자(`required_providers`) 판별을 선행한 뒤 필요한 시크릿만 로드해 `create_pipeline`에 `resolved_jobs`·`extract_mode`를 주입한다. 이후 비동기 병렬 수집, 소스 번들 업로드, 매니페스트 선행 영속화, 성공률 판정 순으로 실행한다.

```mermaid
sequenceDiagram
    participant Caller as 진입점 (main.run_workflow)
    participant Factory as pipeline_factory
    participant Pipeline as BronzePipeline
    participant ExtSvc as ExtractorService · Providers
    participant Loader as LoaderService · S3ZstdLoader
    participant Manifest as S3ManifestStore
    participant S3 as AWS S3 / MinIO

    Caller->>Factory: resolve_workflow_jobs (CSV 전개 · exchanges.csv 조인 · PK/FK·주기·release_lag_days 검증)
    Factory-->>Caller: resolved_jobs 반환 -> 활성 공급자 시크릿만 선택 로드
    Caller->>Factory: create_pipeline(workflow_id, config, s3_settings, provider_settings, resolved_jobs, extract_mode)
    Factory->>Factory: ExtractorService(시크릿 사전 검증) · LoaderService('bronze') · S3ManifestStore 배선
    Factory-->>Caller: BronzePipeline(extract_mode 바인딩 완료) 반환
    Caller->>Pipeline: async with pipeline (__aenter__ -> ExtSvc HTTP 세션 준비)
    Caller->>Pipeline: run_batch(execution_date, start_date, end_date)
    Pipeline->>Pipeline: extract_mode(TODAY/LEGACY/RANGE)·날짜 쌍 검증 및 Semaphore(concurrency) 생성
    par 작업 단위 병렬 수집 (워크플로우 concurrency 한도)
        Pipeline->>ExtSvc: extract_job(job_id, runtime_params)
        ExtSvc->>ExtSvc: ExtractorFactory 캐싱 · 청크 분할(+좌측 overlap) · 병렬 호출(MAX=5 · @rate_limit · @retry)
        alt ConfigurationError 발생
            ExtSvc-->>Pipeline: 즉시 전파 (잔여 태스크 일괄 취소 · Fail-Fast)
        else AriaError 또는 API/파싱 오류
            ExtSvc-->>Pipeline: 단건 오류 격리 (job_id, None, error_info)
        else 정상 응답 (청크 검증 · 병합 완료)
            ExtSvc-->>Pipeline: ExtractedDTO 반환
        end
    end
    Pipeline->>Pipeline: source_id JSONL 엔벨로프 그룹화 · count_extracted_records 상태 분류
    par 소스 단위 번들 병렬 적재 (asyncio.to_thread)
        Pipeline->>Loader: execute_load(bundle_dto: meta.schedule_group 포함)
        Loader->>S3: 경로 검증 -> {source_id}_{schedule_group}_{date}.jsonl.zst Zstd(3) 업로드
        alt 업로드 성공
            Loader-->>Pipeline: True + resolve_target_key (SourceBundleRecord 확정)
        else LoaderError 또는 미정의 오류
            Loader-->>Pipeline: 실패 반환 (소속 전체 작업 FAILED 일괄 전환)
        end
    end
    Note over Pipeline,S3: 임계치 판정 전 매니페스트 선행 영속화 (실패 작업 포함 실행 증적 보존)
    Pipeline->>Manifest: asyncio.to_thread(save_manifest, BronzeRunManifest)
    Manifest->>S3: PutObject(_manifests/workflow={wf}/date={YYYYMMDD}/manifest[_start_end].json)
    alt (data_jobs + empty_jobs) / total_jobs < min_success_rate (1.0)
        Pipeline-->>Caller: AriaError 발생 (태스크 실패 · manifest_key 상세 포함)
    else 성공률 충족
        Pipeline-->>Caller: STATUS_SUCCESS 요약 리포트 반환
    end
    Caller->>Pipeline: __aexit__ (ExtractorService HTTP 세션 해제 및 캐시 정리)
```

### 실행 제어 핵심 포인트

1. **카탈로그 전개 단계 Fail-Fast** ([`pipeline_factory.py#L34-L110`](../../core/src/pipeline/pipeline_factory.py#L34-L110) · [`pipeline_factory.py#L517-L635`](../../core/src/pipeline/pipeline_factory.py#L517-L635)): API 호출 전 CSV 헤더·컬럼 불일치, `exchanges.csv` 미매칭, 마스터 PK 대비 FK 누락, 주기 불일치, 비정상 `release_lag_days`, 중복 `job_id`, 활성 작업 0건을 `ConfigurationError`로 즉시 차단
2. **이중 계층 동시성 제어·취소 안전성**: 워크플로우 `Semaphore(concurrency)`(asia·global 10, crypto 5)와 수집기 내부 `Semaphore(5)`([`abstract_extractor.py#L48-L61`](../../core/src/extractor/providers/abstract_extractor.py#L48-L61))로 동시 요청 제한; `BaseException` 시 `_extract_all_jobs`·`AbstractExtractor.extract`·`_bundle_and_load_sources` 미완료 태스크 일괄 `cancel()` 정리
3. **이벤트 루프 비차단 I/O 분리**: Zstd 압축, Boto3 멀티파트 업로드, 매니페스트 PUT, KIS 파일 락·SSM 호출을 모두 `asyncio.to_thread` 워커 스레드로 오프로딩해 비동기 수집 루프 블로킹 방지

## 2. 객체 계층 구조 — Bronze 클래스 다이어그램

Bronze 계층의 오케스트레이터·설정·DTO·수집기·인증·적재·매니페스트 간 정적 구조는 아래와 같다. 코드 기준 `ResolvedJobSpec`과 매니페스트 3모델(`BronzeRunManifest`·`SourceBundleRecord`·`JobRunRecord`)은 불변(`frozen=True`), `ExtractedDTO`는 가변 객체다.

```mermaid
classDiagram
    class AbstractPipeline {
        <<abstract>>
        +__aenter__() Self
        +run_batch(execution_date, start_date, end_date)* dict
    }
    BronzePipeline : -str _extract_mode
    BronzePipeline : +run_batch(execution_date, extract_mode, start_date, end_date) dict
    BronzeWorkflowConfig : +int concurrency
    BronzeWorkflowConfig : +float min_success_rate
    WorkflowSelectorConfig : +ScheduleGroup schedule_group
    WorkflowSelectorConfig : +bool enabled_only
    class ResolvedJobSpec {
        <<frozen dataclass>>
        +str job_id
        +str schedule_group
    }
    class ExtractedDTO {
        <<dataclass>>
        +Any data
        +dict~Any~ meta
    }
    ExtractorService : +__aenter__() Self
    ExtractorService : +extract_job(job_id, override_params) ExtractedDTO
    ExtractorFactory : -dict~IAuthStrategy~ _auth_cache
    ExtractorFactory : +create_extractor(job_spec, http_client) AbstractExtractor
    class IHttpClient {
        <<interface>>
        +get(url, headers, params) Any
        +post(url, headers, data) Any
        +close() None
    }
    AsyncHttpAdapter : +get(url, headers, params) Any
    AsyncHttpAdapter : +post(url, headers, data) Any
    class IAuthStrategy {
        <<interface>>
        +get_token(http_client) str
    }
    KISAuthStrategy : +str app_key
    KISAuthStrategy : +get_token(http_client) str
    UPBITAuthStrategy : +Optional~str~ access_key
    UPBITAuthStrategy : +get_token(http_client) str
    class AbstractExtractor {
        <<abstract>>
        +extract(request) ExtractedDTO
        #_fetch_raw_data(request)* Any
    }
    KISExtractor : +IAuthStrategy auth_strategy
    KISExtractor : #_fetch_raw_data(request) Any
    ECOSExtractor : +str api_key
    ECOSExtractor : #_fetch_raw_data(request) Any
    FREDExtractor : +str api_key
    FREDExtractor : #_fetch_raw_data(request) Any
    UPBITExtractor : +IAuthStrategy auth_strategy
    UPBITExtractor : #_replace_macros(params, start_dt, end_dt) dict
    LoaderService : +execute_load(dto) bool
    LoaderService : +resolve_target_key(dto) str
    class AbstractLoader {
        <<abstract>>
        +load(dto) bool
        #_apply_load(dto)* bool
    }
    S3ZstdLoader : +resolve_target_uri(dto) str
    S3ZstdLoader : #_generate_s3_key(dto) str
    S3ManifestStore : +save_manifest(manifest) str
    S3ManifestStore : +load_manifest(workflow_id, execution_date, start_date, end_date) Optional~BronzeRunManifest~
    BronzeRunManifest : +str workflow_id
    BronzeRunManifest : +list~str~ failed_job_ids
    SourceBundleRecord : +str s3_key
    SourceBundleRecord : +tuple~str~ job_ids
    JobRunRecord : +str status
    JobRunRecord : +int record_count
    AbstractPipeline <|-- BronzePipeline
    BronzePipeline *-- BronzeWorkflowConfig
    BronzeWorkflowConfig *-- WorkflowSelectorConfig
    BronzePipeline o-- ResolvedJobSpec
    BronzePipeline o-- ExtractorService
    BronzePipeline o-- LoaderService
    BronzePipeline o-- S3ManifestStore
    BronzePipeline ..> ExtractedDTO : 수집·번들 DTO
    ExtractorService *-- ExtractorFactory
    ExtractorService o-- IHttpClient
    ExtractorService o-- AbstractExtractor : job_id 캐시
    ExtractorFactory ..> AbstractExtractor : 조립
    ExtractorFactory o-- IAuthStrategy : 공급자 싱글턴 캐시
    IHttpClient <|.. AsyncHttpAdapter
    IAuthStrategy <|.. KISAuthStrategy
    IAuthStrategy <|.. UPBITAuthStrategy
    AbstractExtractor <|-- KISExtractor
    AbstractExtractor <|-- ECOSExtractor
    AbstractExtractor <|-- FREDExtractor
    AbstractExtractor <|-- UPBITExtractor
    KISExtractor o-- IAuthStrategy
    UPBITExtractor o-- IAuthStrategy
    LoaderService o-- AbstractLoader : 지연 캐시
    AbstractLoader <|-- S3ZstdLoader
    S3ZstdLoader ..> ExtractedDTO : 검증·압축·업로드
    S3ManifestStore ..> BronzeRunManifest : PUT/GET
    BronzeRunManifest *-- SourceBundleRecord
    BronzeRunManifest *-- JobRunRecord
```

## 3. 4개 기관 수집기 정책 및 결함 방어 비교표

공통 템플릿([`AbstractExtractor`](../../core/src/extractor/providers/abstract_extractor.py#L39-L280))과 공용 HTTP·데코레이터 계층 위에서 4개 공급자 수집기가 적용하는 수집 정책과 결함 방어 규칙은 다음과 같다.

| 비교 항목 | KIS (한국투자증권) | ECOS (한국은행) | FRED (세인트루이스 연준) | UPBIT (업비트) |
| :--- | :--- | :--- | :--- | :--- |
| **구현 · 활성 작업** | [`KISExtractor`](../../core/src/extractor/providers/kis_extractor.py#L29-L110) · **169종** (`asia` 91 · `global` 78 / 12소스) | [`ECOSExtractor`](../../core/src/extractor/providers/ecos_extractor.py#L23-L83) · **91종** (`asia` 91 / 3소스: D 29 · M 59 · Q 3) | [`FREDExtractor`](../../core/src/extractor/providers/fred_extractor.py#L21-L66) · **87종** (`global` 87 / 5소스: D 23 · W 9 · M 49 · Q 6) | [`UPBITExtractor`](../../core/src/extractor/providers/upbit_extractor.py#L21-L94) · **7종** (`crypto` 7 / 원화 6 · `USDT-BTC` 1) |
| **인증 · 시크릿** | [`KISAuthStrategy`](../../core/src/extractor/adapters/auth.py#L31-L366): 4단계 토큰 캐시(메모리 60분 버퍼→`asyncio.Lock`+`fcntl.flock`→`sha256` 다이제스트 로컬 파일 `0o600`→선택 SSM `SecureString`→`/oauth2/tokenP`) | 경로 변수 [`ECOSSettings.api_key`](../../core/src/config/secrets.py#L248-L257) 삽입, 로그 `mask_sensitive_text` 마스킹 | 쿼리 [`FREDSettings.api_key`](../../core/src/config/secrets.py#L236-L245) + `file_type=json` 주입 | [`UPBITAuthStrategy`](../../core/src/extractor/adapters/auth.py#L369-L419): 키리스(`""`, PyJWT 미임포트) 또는 선택 `HS256` JWT(`uuid4` 일회용 난수(Nonce)); 반쪽 키 [`UPBITSettings`](../../core/src/config/secrets.py#L260-L292) 차단 |
| **속도 제한 · 재시도** | **초당 5회**(`KIS`); 공용 HTTP `@retry`(3회·지수 백오프·지터) + HTTP 200 **`EGW00201`/`EGW00202`** 시 `RateLimitError(retry_after=1.0)` 재시도 | **초당 20회**(`ECOS`); 공용 `AsyncHttpAdapter` `@retry`(3회: 네트워크·5xx·타임아웃) | **초당 2회**(`FRED`); 공용 `@retry`(429 `Retry-After` 하한선 존중, 401/403·4xx 즉시 실패) | **초당 10회**(`UPBIT`); 공용 `@retry`(429·5xx·네트워크 장애 재시도) |
| **청크 · 오버랩** | [`market.yaml`](../../configs/pipeline/sources/market.yaml#L12-L150)·[`macro.yaml`](../../configs/pipeline/sources/macro.yaml#L177-L265)·[`commodity.yaml`](../../configs/pipeline/sources/commodity.yaml#L64-L87): 국내지수 `60`(50행 상한 회피) · 해외지수/환율 `80`+**`chunk_overlap_days=14`** · ETF `100` · 수급 `300` | [`macro.yaml`](../../configs/pipeline/sources/macro.yaml#L105-L175): `10000` (단일 요청 상한 `100,000`행) · 오버랩 `0` | [`macro.yaml`](../../configs/pipeline/sources/macro.yaml#L12-L103)·[`commodity.yaml`](../../configs/pipeline/sources/commodity.yaml#L42-L62): `3650`(D/W) · `10000`(M/Q) · 오버랩 `0` (W/M/Q `frequency` 미지정) | [`crypto.yaml`](../../configs/pipeline/sources/crypto.yaml#L12-L37): `200` (단일 요청 최대 200캔들) · 오버랩 `0` |
| **룩백 · 매크로** | `5`일 · `$START_DATE`, `$END_DATE` (`YYYYMMDD`) | `14`(D)/`90`(M)/`180`(Q) · `_format_ecos_date` 주기 변환 | `14`(D)/`30`(W)/`90`(M)/`180`(Q) · `$START_DATE_DASH`, `$END_DATE_DASH` | `1`일 · `$END_DATE_UPBIT`(`end_dt+1일 00:00:00Z`), `$CHUNK_COUNT` |
| **결함 방어 가드** | 업종(`"U"`) 5자리→4자리 보정, `rt_cd != "0"` 차단, **`output2`/`output` 혼재 대칭 차단**, `[{}]` 제거, 시계열 0건+`output1` 가격 키 유한 `0.0` 플레이스홀더 차단 | `series_id` **2~5 세그먼트** 검증, **`INFO-200`** 안전 빈 구간 스킵(기타 비-`INFO-000` 차단), `list_total_count` **절단(`>len`/`>100,000`)·중복 `TIME` 차단** | `error_message`·`observations` 비-`list` 차단, **`offset + len < count` 침묵 절단 차단**, 병합 후 `count` 재계산 | `"error"` 키·비-`list` 응답 차단, 200건 캔들 청크 순차 병합 |

### 수집 모드 3종 및 청크 좌측 오버랩

[`AbstractExtractor._resolve_date_range`](../../core/src/extractor/providers/abstract_extractor.py#L110-L156)와 [`_prepare_chunked_params`](../../core/src/extractor/providers/abstract_extractor.py#L158-L228)는 `EXTRACT_MODE`별 `[start_dt, end_dt]`를 산출해 청크 요청을 생성한다.

- **`TODAY` (일일 증분)**: `start_dt = target_dt - (max(1, lookback_fetch_days) - 1)일`, `end_dt = target_dt` 구간 재수집으로 발표 지연·수정 관측치 포괄
- **`RANGE` (구간 백필)**: 런타임 `START_DATE ~ END_DATE` 그대로 사용; 반쪽 지정 또는 `START_DATE > END_DATE` 시 `ConfigurationError` 즉시 차단
- **`LEGACY` (전체 백필)**: 소스 `base_date`부터 `target_dt`까지 전체 이력을 `chunk_size` 단위 분할 수집
- **좌측 오버랩(`chunk_overlap_days`)**: `current_end = min(current_start + chunk_size - 1일, end_dt)` 상한은 고정하고 요청 시작일만 `current_start - chunk_overlap_days`로 확장(`FHKST03030100` 14일 적용으로 연휴 경계 절단 복원, 중복 행은 Silver에서 멱등성(Idempotency) 있게 제거)

## 4. 소스 번들링 · 시장 격리 · `BronzeRunManifest` 정책

### 시장 그룹(`schedule_group`) 물리 키 격리 구조

단일 `source_id`(`kis_overseas_index`·`kis_fx`)가 복수 시장 그룹에 소속될 때 `BronzePipeline._load_source_bundle`이 `meta["schedule_group"]`을 주입하고 `S3ZstdLoader._generate_s3_key`가 `{source_id}_{schedule_group}` 파일명을 생성해 동일 날짜 파티션 내 덮어쓰기(손실 갱신, Lost Update)를 물리적으로 차단한다.

```mermaid
flowchart LR
    subgraph WF["동일 거래일 · 이종 시장 워크플로우"]
        ASIA["bronze_daily_asia (asia)"]
        GLOBAL["bronze_daily_global (global)"]
        CRYPTO["bronze_daily_crypto (crypto)"]
    end
    subgraph BUNDLE["S3ZstdLoader 물리 키 격리 (bronze/api_raw)"]
        K_ASIA["provider=kis/source=kis_overseas_index/year=Y/month=M/day=D/kis_overseas_index_asia_YYYYMMDD.jsonl.zst"]
        K_GLOB["provider=kis/source=kis_overseas_index/year=Y/month=M/day=D/kis_overseas_index_global_YYYYMMDD.jsonl.zst"]
        K_CRYP["provider=upbit/source=upbit_daily/year=Y/month=M/day=D/upbit_daily_crypto_YYYYMMDD.jsonl.zst"]
    end
    subgraph MAN["S3ManifestStore (단일 원자적 PUT)"]
        M_ASIA["_manifests/workflow=bronze_daily_asia/date=YYYYMMDD/manifest.json"]
        M_GLOB["_manifests/workflow=bronze_daily_global/date=YYYYMMDD/manifest.json"]
        M_CRYP["_manifests/workflow=bronze_daily_crypto/date=YYYYMMDD/manifest.json"]
    end
    ASIA --> K_ASIA
    ASIA --> M_ASIA
    GLOBAL --> K_GLOB
    GLOBAL --> M_GLOB
    CRYPTO --> K_CRYP
    CRYPTO --> M_CRYP
```

### S3 물리 경로 · 엔벨로프 · 경로 안전성 규약

| 아티팩트 유형 | 실행 모드 | 결정론적 S3 오브젝트 키 (`bronze/api_raw` 하위) | 포맷 · 안전성 규약 |
| :--- | :---: | :--- | :--- |
| **소스 번들** | `TODAY`/`LEGACY` | `provider={provider}/source={source_id}/year={Y}/month={M}/day={D}/{source_id}_{schedule_group}_{YYYYMMDD}.jsonl.zst` | UTF-8 JSONL(줄당 1 `job_id`: `job_id`, `source_id`, `provider`, `extracted_at`, `payload`) + Zstd 레벨 3 |
| **소스 번들** | `RANGE` | `provider={provider}/source={source_id}/year={Y}/month={M}/day={D}/{source_id}_{schedule_group}_{start}_{end}.jsonl.zst` | 파티션은 `end_date` 기준; `S3ZstdLoader._validate_dto`에서 `schedule_group`의 `/`, `\`, `..`, `\x00` 차단 |
| **매니페스트** | `TODAY`/`LEGACY` | `_manifests/workflow={workflow_id}/date={YYYYMMDD}/manifest.json` | 단일 PUT UTF-8 JSON (`workflow_id`, `execution_date`, `extract_mode`, `start_date`, `end_date`, `created_at`, `summary`, `sources`, `jobs`) |
| **매니페스트** | `RANGE` | `_manifests/workflow={workflow_id}/date={YYYYMMDD}/manifest_{start}_{end}.json` | `build_bronze_manifest_key`에서 슬래시 포함 `workflow_id`, 반쪽 구간 날짜, `start_date > end_date` 역전 차단 |

### `JobRunRecord` 3상태 분류 · `min_success_rate=1.0` · 하류 게이트

| `JobRunRecord.status` | 판정 조건 (`count_extracted_records` · 적재 결과) | `ok_count` 포함 | `BronzePipeline` 동작 | 하류 `SilverPipeline` 게이트 처리 |
| :--- | :--- | :---: | :--- | :--- |
| **`SUCCESS`** (`MANIFEST_JOB_SUCCESS`) | 수집 성공 + 유효 레코드 `>= 1`건 + 번들 S3 업로드 성공 | 포함 | `SourceBundleRecord.job_ids` 등록 및 정상 완료 | `sources[source_id].s3_key` 번들 병렬 판독·정규화 |
| **`EMPTY_MARKET`** (`MANIFEST_JOB_EMPTY`) | API 정상 + 번들 업로드 성공이나 유효 레코드 `0`건(휴장, `[{}]` 제외 후 0건, ECOS `INFO-200`) | 포함 | `empty_jobs` 분리 집계, 번들 엔벨로프 정상 적재 | 정상 휴장 공백으로 인식해 `SKIPPED_EMPTY` 처리 |
| **`FAILED`** (`MANIFEST_JOB_FAILED`) | 단건 수집 실패 또는 소스 번들 S3 업로드 실패(소속 전 작업 일괄 `FAILED` 전환) | **제외** | **매니페스트 선행 PUT 후** `current_rate < 1.0`으로 `AriaError` 발생 | [`validate_upstream_bronze_manifest`](../../core/src/pipeline/controls/validators.py#L82-L143)가 `failed_job_ids`·매니페스트 미존재 감지 시 Silver 즉시 차단(암묵적 폴백(Silent Fallback) 금지) |

- **유효 레코드 집계** ([`count_extracted_records`](../../core/src/pipeline/controls/manifest.py#L844-L870) · [`_count_non_empty_items`](../../core/src/pipeline/controls/manifest.py#L932-L935)): ① 최상위 `list`(UPBIT), ② `"output2"`·`"output"`(KIS)·`"observations"`(FRED), ③ 임의 서비스 키 하위 `"row"`(ECOS) 순으로 탐색하며 KIS 휴장 빈 딕셔너리(`{}`) 제외 유효 원소만 계수
