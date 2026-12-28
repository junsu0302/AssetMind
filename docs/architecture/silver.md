[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · [데이터 흐름](./data_flow.md) · [Bronze](./bronze.md) · **Silver** · [Gold](./gold.md) | [모델링 전체](./modeling_pipeline.md) · [모델 코어](./modeling_models.md) · [최적화·과적합](./modeling_optimization.md) · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind Silver 파이프라인 상세 설계

> **한 줄 요약**: 상류 Bronze 실행 매니페스트(Run Manifest) 필수 검증 게이트로 침묵 폴백(Silent Fallback)과 부분 장애 적재를 차단하고, Zstandard(Zstd) 병렬 스트리밍 판독·단건 스키마 정규화·[`dates.py`](../../core/src/common/dates.py) 시간 단일 진실 공급원(Single Source of Truth, SSOT) 기반 5대 도메인 롱 원장(Long Ledger) 조립·월별 원자적(Atomic) PUT Upsert·카탈로그 발행까지 수행하는 정제 계층이다.
>
> **조립 진입점(Composition Root)**: [`pipeline_factory.py`](../../core/src/pipeline/pipeline_factory.py#L261-L327) · **실행 오케스트레이터**: [`silver_pipeline.py`](../../core/src/pipeline/silver_pipeline.py#L144-L346) · **카탈로그 발행**: [`catalog.py`](../../core/src/pipeline/controls/catalog.py#L357-L418) · **의사결정 로그**: [`etl_pit_integrity.md`](../decisions/etl_pit_integrity.md) · [`medallion_five_domain_architecture.md`](../decisions/medallion_five_domain_architecture.md)

### 등록 워크플로우 3종 (`configs/pipeline/workflows.yaml`)

| 워크플로우 ID | 상류 Bronze (`upstream`) | 시장 그룹 (`market`) | 데이터셋 (`source` → `target`) | 월별 Parquet 파일명 | 일간 기본 `available_at` (한국 표준시, KST) | 정의 위치 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `silver_daily_asia` | `bronze_daily_asia` | `asia` | `bronze` → `silver` | `asia.parquet` | `T 16:00 KST` (`+ lag`) | [`workflows.yaml`](../../configs/pipeline/workflows.yaml#L51-L56) |
| `silver_daily_global` | `bronze_daily_global` | `global` | `bronze` → `silver` | `global.parquet` | `T+1 06:00 KST` (`+ lag`) | [`workflows.yaml`](../../configs/pipeline/workflows.yaml#L58-L63) |
| `silver_daily_crypto` | `bronze_daily_crypto` | `crypto` | `bronze` → `silver` | `crypto.parquet` | `T+1 09:00 KST` (`+ lag`) | [`workflows.yaml`](../../configs/pipeline/workflows.yaml#L65-L70) |

> 시장 그룹(`schedule_group`)별 파일명(`{market}.parquet`) 격리로 동일 연월 파티션 병렬 적재 시 덮어쓰기 경합을 차단하며, 저장소 정책(`parquet`/`snappy`/`["year", "month"]`)은 [`configs/global.yaml`](../../configs/global.yaml#L54-L60)을 따른다.

### 핵심 모듈 요약

| 계층 | 모듈 파일 | 패러다임 | 핵심 책임 |
| :--- | :--- | :--- | :--- |
| **워크플로우 스키마** | [`workflows.py`](../../core/src/config/schemas/pipeline/workflows.py#L123-L137) · [`schemas.yaml`](../../configs/pipeline/schemas.yaml#L1-L190) | Pydantic V2 + YAML | `SilverWorkflowConfig`(`expected_upstream_layer="bronze"`) 검증 및 4개 공급자(Provider) 원천→Silver 스키마 계약 |
| **조립 팩토리** | [`pipeline_factory.py`](../../core/src/pipeline/pipeline_factory.py#L261-L327) | 함수형 | 상류 Bronze 셀렉터 상속(`_resolve_silver_market`), `job_schema_map` 도출, Bronze/Silver 이중 `S3ManifestStore` 주입 |
| **오케스트레이션** | [`abstract_pipeline.py`](../../core/src/pipeline/abstract_pipeline.py#L110-L217) · [`silver_pipeline.py`](../../core/src/pipeline/silver_pipeline.py#L70-L684) | 클래스+함수형 | 비동기 수명주기·`attach_date_partitions`, 상류 게이트·병렬 번들 판독([`#L537-L607`](../../core/src/pipeline/silver_pipeline.py#L537-L607))·변환·원장 조립·Upsert([`#L609-L639`](../../core/src/pipeline/silver_pipeline.py#L609-L639)) 총괄 |
| **실행 제어 · 게이트** | [`validators.py`](../../core/src/pipeline/controls/validators.py#L39-L143) · [`manifest.py`](../../core/src/pipeline/controls/manifest.py#L234-L739) · [`build_silver_manifest_key`](../../core/src/pipeline/controls/manifest.py#L776-L807) | 불변 DTO+순수 함수+S3 | `validate_upstream_bronze_manifest` 필수 검증 게이트 및 `SilverRunManifest`(`SUCCESS`/`EMPTY_MARKET`/`FAILED`) S3 CRUD |
| **스트리밍 판독** | [`reader_service.py`](../../core/src/reader/reader_service.py#L43-L451) · [`s3_zstd_reader.py`](../../core/src/reader/providers/s3_zstd_reader.py#L21-L137) | 파사드(Facade)+템플릿 | `manifest.sources` 기반 단일 키 직접 판독([`read_object_stream`](../../core/src/reader/reader_service.py#L152-L210)) 및 `ExitStack` Zstd JSONL 스트리밍 해제 |
| **단건 스키마 변환** | [`transformer_service.py`](../../core/src/transformer/transformer_service.py#L32-L231) · [`schema_transformer.py`](../../core/src/transformer/processors/schema_transformer.py#L40-L406) · [`kis_transformer.py`](../../core/src/transformer/processors/providers/kis_transformer.py#L13-L65) | 파사드+전략 상속 | `schema_id`별 변환기 캐싱, KIS `output2`/`output` 전용 평탄화·빈 `{}` 제거, 점-경로 전개 및 엄격 타입 캐스팅 |
| **시간 SSOT** | [`dates.py`](../../core/src/common/dates.py#L1-L332) | 순수 함수형 | `Asia/Seoul`(KST) 혼합 타임존 안전 복원, 비일간 기간 말일 보정 및 `available_at` 물리 확정 시각 산출 |
| **원장 조립 · 품질** | [`silver_table_builder.py`](../../core/src/builder/silver_table_builder.py#L41-L396) | 순수 함수형 | `asset_class` 기반 5대 도메인 라우팅, 숨은 0($\lvert x \rvert < 10^{-8}$) 정제·구조 품질 판정, `(job_id, trade_date)` PK 중복 제거·정렬 |
| **월별 Upsert 적재** | [`loader_service.py`](../../core/src/loader/loader_service.py#L36-L249) · [`s3_parquet_loader.py`](../../core/src/loader/providers/s3_parquet_loader.py#L44-L588) | 파사드+템플릿 | `year`/`month` 파티션·키 검증 및 기존 Parquet GET → PK 병합·정렬 → Snappy 단일 `put_object` 교체 |
| **카탈로그 발행** | [`catalog.py`](../../core/src/pipeline/controls/catalog.py#L112-L418) | 순수 함수+온라인 집계 | 정적 CSV 마스터와 PyArrow 4컬럼 프루닝(Column Pruning) 온라인 집계를 결합해 `_catalog/tables.json`·`series.csv` 발행 |

## 1. 실행 흐름 — 시퀀스 다이어그램

`SilverPipeline.run_batch`([`silver_pipeline.py#L144-L346`](../../core/src/pipeline/silver_pipeline.py#L144-L346))는 기준일(`execution_date`) 또는 구간 백필(`start_date`~`end_date`)의 대상 거래일을 이중 `T-1` 차감 없이 확정한 뒤, 상류 Bronze 게이트 통과 시에만 병렬 판독·변환·도메인 조립·월별 Upsert·`SilverRunManifest` 영속화를 순차 실행한다.

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Caller (main.py)
    participant Slv as SilverPipeline
    participant Store as S3ManifestStore (Bronze/Silver)
    participant Gate as validators (Bronze Gate)
    participant Rdr as ReaderService / S3ZstdStreamingReader
    participant Trn as TransformerService (Schema/KIS)
    participant Bld as silver_table_builder
    participant Ldr as LoaderService / S3ParquetLoader
    Caller->>Slv: run_batch(execution_date, start_date, end_date)
    Slv->>Store: 기준일 확정 -> load_manifest(upstream, resolved_date)
    Store-->>Slv: BronzeRunManifest 또는 None
    Slv->>Gate: validate_upstream_bronze_manifest(manifest, require_manifest=True)
    Gate-->>Slv: BronzeManifestValidationResult
    alt 매니페스트 누락(None) 또는 상류 failed_job_ids 존재
        Slv->>Store: _fail_with_manifest -> save_silver_manifest(FAILED, best-effort)
        Slv-->>Caller: 요약 반환 (status=FAIL_PROCESSING, 적재 차단)
    else 상류 Bronze 게이트 통과 (is_valid=True)
        Slv->>Rdr: _read_source_bundles_parallel (ThreadPoolExecutor, read_object_stream)
        Rdr-->>Slv: source_id별 Zstd JSONL 스트림 판독 -> job_id 엔벨로프 언패킹
        loop self._job_specs 각 작업(job_id)
            Slv->>Trn: transform_stream(job_id, payloads) (EMPTY_MARKET 작업은 SKIP)
            Trn-->>Slv: 정규화 DataFrame -> _filter_trade_date_window(<= target_ts, >= start_ts)
        end
        alt 판독·변환 실패 1건 이상 (counts.fail > 0)
            Slv->>Store: _fail_with_manifest -> save_silver_manifest(FAILED, best-effort)
            Slv-->>Caller: 요약 반환 (status=FAIL_PROCESSING, S3 적재 차단)
        else 전 작업 판독·변환 무장애 (counts.fail == 0)
            Slv->>Bld: build_silver_domain_tables(job_frames, job_specs, market, target_dt)
            Bld-->>Slv: domain_tables (비공백 도메인별 표준 Long DataFrame)
            alt 적재 유효 데이터 0건 (not domain_tables, 전원 휴장)
                Slv->>Store: save_silver_manifest(SilverRunManifest status=EMPTY_MARKET)
                Slv-->>Caller: 요약 반환 (status=SUCCESS, loaded_tables 생략)
            else 도메인 원장 1건 이상 존재
                loop domain, table_df in domain_tables
                    Slv->>Ldr: attach_date_partitions(year/month) -> execute_load(upsert_monthly, {market}.parquet)
                    Ldr-->>Slv: 월별 GET -> PK 병합·정렬 -> Atomic PUT 완료 (True)
                end
                Slv->>Store: save_silver_manifest(SUCCESS, loaded_tables, invalid_quality_rows, max_trade_date)
                Slv-->>Caller: 최종 요약 반환 (status=SUCCESS, loaded_tables 포함)
            end
        end
    end
```

### 실행 제어 핵심 불변식(Invariants)
- **침묵 폴백 차단**: `manifest_store` 주입 및 `require_manifest=True`(기본값) 시 상류 `BronzeRunManifest`가 누락(`None`)되면 전체 스캔 폴백 없이 `FAILED` 매니페스트 기록 후 `FAIL_PROCESSING` 종료([`validators.py#L101-L116`](../../core/src/pipeline/controls/validators.py#L101-L116)).
- **부분 장애 적재 금지(All-or-Nothing Loading)**: 상류 `FAILED` 작업 또는 Silver 판독·변환 실패(`counts["fail"] > 0`) 1건 이상 시 S3 Parquet Upsert 진입 즉시 차단([`silver_pipeline.py#L226-L243`](../../core/src/pipeline/silver_pipeline.py#L226-L243)).
- **정상 휴장(`EMPTY_MARKET`) 구분 영속화**: 상류 전원 `EMPTY_MARKET` 또는 필터 후 적재 대상 0건(`not domain_tables`) 시 `SilverRunManifest(status="EMPTY_MARKET", loaded_tables={})`를 기록해 하류 Gold 게이트에 정상 휴장 전달([`silver_pipeline.py#L253-L278`](../../core/src/pipeline/silver_pipeline.py#L253-L278)).
- **실패 매니페스트 최선 노력(Best-Effort) 기록**: 단계 오류·크래시 시 `_fail_with_manifest`가 `FAILED` 매니페스트 저장을 시도하되, S3 저장 실패가 원본 오류 리포트를 덮어쓰지 않도록 격리([`silver_pipeline.py#L374-L421`](../../core/src/pipeline/silver_pipeline.py#L374-L421)).

## 2. 객체 계층 구조 — Silver 클래스 다이어그램

추상 베이스, 서비스 파사드, 구체 공급자 및 매니페스트·검증 DTO 간 정적 의존 관계와 핵심 공개 계약이다.

```mermaid
classDiagram
    class AbstractPipeline {
        +__aenter__() Self
        +run_batch(execution_date, start_date, end_date)* dict~Any~
    }
    class SilverPipeline {
        -_require_manifest: bool
        +run_batch(execution_date, start_date, end_date) dict~Any~
    }
    class _DownstreamWorkflowConfig {
        +source_dataset: str
        +resolved_upstreams() tuple~str~
    }
    class SilverWorkflowConfig {
        +expected_upstream_layer: str
        +upstream: str
    }
    class S3ManifestStore {
        +load_manifest(workflow_id, execution_date, start_date, end_date) BronzeRunManifest
        +save_silver_manifest(manifest) str
    }
    class BronzeRunManifest {
        +sources: dict~SourceBundleRecord~
        +failed_job_ids: list~str~
    }
    class SilverRunManifest {
        +status: str
        +loaded_tables: dict~int~
    }
    class BronzeManifestValidationResult {
        +is_valid: bool
        +failed_job_ids: tuple~str~
    }
    class ReaderService {
        +read_stream(job_id, execution_date, source_layer, batch_size) Iterator~Any~
        +read_object_stream(s3_key, source_layer, label, batch_size) Iterator~Any~
    }
    class AbstractReader {
        +read_stream(source_path, batch_size) Iterator~Any~
        #_generate_chunks(source_path, batch_size)* Iterator~Any~
    }
    class AbstractS3Reader {
        +ALLOWED_SUFFIXES: tuple~str~
        #_iter_object_records(keys, batch_size)* Iterable~list~
    }
    class S3ZstdStreamingReader {
        +ALLOWED_SUFFIXES: tuple~str~
        #_iter_object_records(keys, batch_size) Iterator~list~
    }
    class TransformerService {
        +transform_stream(job_id, data_stream) Iterator~DataFrame~
        +log_batch_summary() None
    }
    class SchemaTransformer {
        +transform(data) DataFrame
        #_apply_transform(data) DataFrame
    }
    class KISTransformer {
        #_apply_transform(data) DataFrame
    }
    class LoaderService {
        +execute_load(dto) bool
        +resolve_target_key(dto) str
    }
    class AbstractLoader {
        +load(dto) bool
        #_apply_load(dto)* bool
    }
    class S3ParquetLoader {
        +resolve_target_uri(dto) str
        #_apply_load(dto) bool
    }
    AbstractPipeline <|-- SilverPipeline
    _DownstreamWorkflowConfig <|-- SilverWorkflowConfig
    SilverPipeline --> SilverWorkflowConfig : 정책 바인딩
    SilverPipeline --> S3ManifestStore : 상류 조회 · Silver 영속화
    S3ManifestStore ..> BronzeRunManifest : load_manifest
    S3ManifestStore ..> SilverRunManifest : save_silver_manifest
    SilverPipeline ..> BronzeManifestValidationResult : 게이트 검증 소비
    SilverPipeline --> ReaderService : 병렬 번들 판독
    ReaderService --> AbstractReader : 레이어별 지연 캐싱
    AbstractReader <|-- AbstractS3Reader
    AbstractS3Reader <|-- S3ZstdStreamingReader
    SilverPipeline --> TransformerService : 스트리밍 단건 변환
    TransformerService --> SchemaTransformer : schema_id별 캐싱
    SchemaTransformer <|-- KISTransformer : CUSTOM_TRANSFORMERS(KIS)
    SilverPipeline --> LoaderService : 도메인별 Upsert 위임
    LoaderService --> AbstractLoader : 지연 초기화·캐싱
    AbstractLoader <|-- S3ParquetLoader
```

## 3. 내부 데이터 조립 & 카탈로그 발행 흐름

순수 함수 코어 [`build_silver_domain_tables`](../../core/src/builder/silver_table_builder.py#L41-L134)의 5대 도메인 원장 조립 흐름과 [`publish_silver_catalog`](../../core/src/pipeline/controls/catalog.py#L357-L418)의 온라인 카탈로그 발행 흐름이다.

```mermaid
flowchart TD
    subgraph Builder["silver_table_builder.py — 5대 도메인 순수 Long 원장 조립"]
        B1["build_silver_domain_tables -> 경계 검증 · asset_class 라우팅(미정의 시 BuilderError)"]
        B2["_select_valid_date_rows — dates.normalize_trade_date_series(전체 유효 시 0-copy)"]
        B3["_normalize_macro_frame: resolve_period_end_dates(M/Q/S/A) -> compute_available_at_kst -> as_of_date 고정"]
        B4["_sanitize_numeric_column(value, float32) — ±inf/오버플로우만 NaN·False (순수 NaN 통과)"]
        B5["_normalize_ohlcv_frame: _OHLCV_DOMAIN_EXTRAS 선택 컬럼 조립 + compute_available_at_kst"]
        B6["숨은 0(abs(x) < 1e-8) NaN 치환(is_zero_price_fixed) 및 음수·비유한 정제"]
        B7["is_quality_valid = ~(high < low ∨ 음수가격 ∨ 음수거래량 ∨ 음수거래대금 ∨ 비유한)"]
        B8["_finalize_domain_table — concat -> drop_duplicates(job_id, trade_date, keep=last) -> mergesort"]
        B1 --> B2
        B2 -->|macro| B3 --> B4 --> B8
        B2 -->|market / commodity / crypto / equity| B5 --> B6 --> B7 --> B8
    end
    S3Silver[("S3 Silver — silver/{domain}/year={YYYY}/month={MM}/{schedule_group}.parquet")]
    B8 -->|S3ParquetLoader 월별 Atomic PUT Upsert| S3Silver
    subgraph Catalog["controls/catalog.py — Silver 카탈로그 온라인 집계 및 발행"]
        C1["publish_silver_catalog(config, s3_settings)"]
        C2["collect_static_catalog_entries — 비활성 포함 전 소스 메타 수집(활성 우선 병합)"]
        C3["_list_parquet_keys — 5대 도메인 .parquet 스캔(_manifests, _catalog 제외)"]
        C4["_merge_silver_parquet_file -> _scan_parquet_into_table_state — PyArrow 4컬럼 프루닝 O(지표 수) 온라인 머지"]
        C5["build_silver_catalog_snapshot — 정적 메타 ∪ 적재 통계 합집합(고아 지표 포함) · 20컬럼"]
        C6["series.csv 선행 UTF-8 직렬화(부분 발행 차단) -> tables.json(allow_nan=False) PUT -> series.csv PUT"]
        C1 --> C2
        C1 --> C3
        S3Silver -.->|PyArrow 4컬럼 프루닝| C4
        C3 --> C4
        C2 --> C5
        C4 --> C5
        C5 --> C6
    end
```

## 4. 5대 도메인 원장 스키마 · 품질 · 방어 규칙

### 표 1. 5대 도메인 순수 롱 원장 스키마 · 구조 품질 판정 규칙

전 도메인은 [`SILVER_DOMAINS`](../../core/src/builder/silver_table_builder.py#L26)(`macro`, `market`, `commodity`, `crypto`, `equity`)로 고정되며 공통 PK `(job_id, trade_date)`(`keep="last"`), 정렬 `(trade_date, job_id)`(`mergesort`), 경로 `silver/{domain}/year={YYYY}/month={MM}/{schedule_group}.parquet`(Snappy)을 사용한다.

| 도메인 (`asset_class`) | 컬럼 수 | 전체 컬럼 스키마 (`dtype`) | 구조 품질 판정 규칙 (`is_quality_valid` · `is_zero_price_fixed`) |
| :--- | :---: | :--- | :--- |
| **`macro`** | 9 | `trade_date`(`datetime64[ns]`), `job_id`, `canonical_key`, `schedule_group`, `frequency`(`str`), `value`(`float32`), `as_of_date`·`available_at`(`datetime64[ns]`), `is_quality_valid`(`bool`) | `is_quality_valid = ~is_non_finite` (`value` `±inf`·`float32` 오버플로우만 `NaN` 치환·`False`, FRED `"."` 등 순수 `NaN` 통과, `is_zero_price_fixed` 없음, [`#L166-L214`](../../core/src/builder/silver_table_builder.py#L166-L214)) |
| **`market`** | 21 | 시세 공통 15(`trade_date`, `job_id`, `canonical_key`, `schedule_group`, `open`/`high`/`low`/`close`/`prev_close`/`change_price`/`change_rate` `float32`, `volume` `float64`, `available_at`, `is_zero_price_fixed`, `is_quality_valid`) + `instrument_type`, `trading_value`(`float64`), `futures_prev_{open,high,low}`(`float32`), `price_change_sign` | ① `is_zero_price_fixed`: 양수 가격 8종(`open`~`prev_close` + `futures_prev_*`) 숨은 0($\lvert x \rvert < 10^{-8}$, [`HIDDEN_ZERO_EPSILON`](../../core/src/preprocessor/tasks/_common.py#L16)) `NaN` 치환 시 `True`(품질 미차단). ② `is_quality_valid`: `high < low`, 음수 가격·`volume`·`trading_value`, 비유한 시 `False`([`#L217-L312`](../../core/src/builder/silver_table_builder.py#L217-L312)) |
| **`commodity`** | 16 | 시세 공통 15 + `price_change_sign`(`string`) (`_OHLCV_DOMAIN_EXTRAS`, [`#L30-L35`](../../core/src/builder/silver_table_builder.py#L30-L35)) | 양수 가격 5종(`open`~`prev_close`) 숨은 0 정제 + `high < low`·음수 가격·음수 `volume`·비유한 검사 (`trading_value`·`futures_prev_*`·`instrument_type` 제외) |
| **`crypto`** | 16 | 시세 공통 15 + `trading_value`(`float64`) | 양수 가격 5종 숨은 0 정제 + `high < low`·음수 가격·음수 `volume`·음수 `trading_value`·비유한 검사 (`price_change_sign`·`futures_prev_*`·`instrument_type` 제외) |
| **`equity`** *(예약)* | 16 | `crypto`와 동일 16컬럼 (`_OHLCV_DOMAIN_EXTRAS["equity"] = {"trading_value"}`) | `crypto`와 동일 규칙; 예약 3소스(`kis_kospi200_daily`, `kis_kosdaq150_daily`, `kis_sp500_daily` · 스키마 `kis_domestic_equity`/`kis_overseas_equity`, [`equity.yaml`](../../configs/pipeline/sources/equity.yaml#L12-L94)) 활성화 시 무변경 적재 |

> **이원 시점(Bi-temporal) 위임 및 Silver 고유 규칙**: `available_at` 산출 공식과 기간 말일 보정은 [`dates.py`](../../core/src/common/dates.py#L125-L196) 및 [데이터 흐름](./data_flow.md)을 따른다. Silver 고유 규칙으로 ① `macro` `as_of_date`는 `available_at.dt.normalize()`로 결정론적 고정(재실행 멱등성(Idempotency) 보장), ② OHLC 대소 검사는 `high < low` 역전만 `is_quality_valid`에 반영(`open`/`close`의 `[low, high]` 이탈 미포함), ③ `market` `futures_prev_{open,high,low}`는 `output1` 제거 후 하위 호환용 `float32 NaN` 슬롯으로 보존한다.

### 표 2. 단건 변환기 · 스트리밍 판독 · 적재 · 카탈로그 방어 규칙

| 영역 | 컴포넌트 | 핵심 방어 규칙 및 발행 정책 | 구현 위치 |
| :--- | :--- | :--- | :--- |
| **KIS 시계열 전용 평탄화** | `KISTransformer` · `schemas.yaml` | `explode_targets: ["output2"]` 고정(`output1` 브로드캐스트 선행 편향(Look-ahead Bias) 차단); 해외 지수·원자재 `ovrs_nmix_prpr`/`oprc`/`hgpr`/`lwpr` 매핑; 국내 수급 3종 `output` 사용 | [`schemas.yaml`](../../configs/pipeline/schemas.yaml#L16-L57) · [`#L114-L163`](../../configs/pipeline/schemas.yaml#L114-L163) · [`#L168-L190`](../../configs/pipeline/schemas.yaml#L168-L190) |
| **KIS 빈 `{}` 제거** | `KISTransformer._flatten_kis_target` | 최종 타겟(`not has_remaining`) 리스트의 빈 `{}`(`output2=[{}]`) 제거 후 `explode().dropna()` 0행 안전 반환; 중간 타겟 빈 리스트→`[{}]`, `None`/`NaN`→`{}` 보정 | [`kis_transformer.py`](../../core/src/transformer/processors/providers/kis_transformer.py#L30-L65) |
| **점-경로 전개 · 무결성** | `SchemaTransformer` | `payload_type == "list"`(UPBIT) 평탄화, `explode_targets` 루트 Fail-Fast 검증, `StatisticSearch.row`(ECOS) 점-경로 전개, 비-dict 원소 `TransformerError`, 중복 컬럼 `keep="last"`, 비공백 `trade_date` 누락 차단 | [`schema_transformer.py`](../../core/src/transformer/processors/schema_transformer.py#L93-L314) |
| **비일간 보정 · KST 복원** | `SchemaTransformer` · `dates.py` | `.0+` 제거 후 `YYYYMMDD`·`YYYYMM`(윤년 말일)·`S1`/`S2`·`Q1`~`Q4`·`YYYY` 말일 치환; `dates.py` 위임으로 혼합 타임존 침묵 `NaT`·naive KST `+9h` 드리프트 차단 | [`schema_transformer.py`](../../core/src/transformer/processors/schema_transformer.py#L173-L206) · [`dates.py`](../../core/src/common/dates.py#L53-L90) · [`#L222-L295`](../../core/src/common/dates.py#L222-L295) |
| **미래 거래일 · 백필 창** | `SilverPipeline` | 변환 직후 `trade_date.notna() & (trade_date <= target_ts)` 강제(미래 누수 차단), 백필 시 `>= start_ts` 하한 병행 | [`silver_pipeline.py`](../../core/src/pipeline/silver_pipeline.py#L492-L522) · [`#L714-L731`](../../core/src/pipeline/silver_pipeline.py#L714-L731) |
| **수치 · 정수 · 불리언 캐스팅** | `schema_transformer.py` | `float32`/`float64` `±Inf`·오버플로우 단일 `np.isinf` 차단; `int32`/`int64` `±Inf`·소수·범위 초과 차단 및 `int64` $\lvert v \rvert \ge 2^{53}$ `Decimal` 정밀 파싱; `bool` 화이트리스트(`true`/`1`/`yes`/`y`, `false`/`0`/`no`/`n`, 공백→`pd.NA`) | [`schema_transformer.py`](../../core/src/transformer/processors/schema_transformer.py#L317-L406) |
| **Zstd 스트리밍 판독** | `S3ZstdStreamingReader` · `AbstractS3Reader` | `ExitStack` 기반 `StreamingBody` → `ZstdDecompressor(read_across_frames=True)` → `TextIOWrapper(utf-8)` 안전 해제; 손상 JSON 즉시 `DataReadStreamError`, $O(M)$ 오프셋 슬라이싱 청크 | [`s3_zstd_reader.py`](../../core/src/reader/providers/s3_zstd_reader.py#L95-L137) · [`abstract_s3_reader.py`](../../core/src/reader/providers/abstract_s3_reader.py#L163-L183) |
| **적재 경로 · 키 검증** | `S3ParquetLoader` | `year`(1~9999, 4자리)·`month`(1~12, 2자리) 엄격 정수 검증, `meta.filename` 경로 탐색(`/`, `\`, `..`, `\x00`)·`.parquet` 검증, `upsert_keys`·날짜 dtype 검증 (월별 Atomic PUT Upsert 5단계 병합은 [데이터 흐름](./data_flow.md) 위임) | [`s3_parquet_loader.py`](../../core/src/loader/providers/s3_parquet_loader.py#L221-L296) · [`#L326-L357`](../../core/src/loader/providers/s3_parquet_loader.py#L326-L357) · [`#L417-L450`](../../core/src/loader/providers/s3_parquet_loader.py#L417-L450) · [`#L506-L588`](../../core/src/loader/providers/s3_parquet_loader.py#L506-L588) |
| **Silver 카탈로그 발행** | `catalog.py` | 비활성 포함 정적 메타 수집(활성 우선) + 5대 도메인 `.parquet`(`_manifests`/`_catalog` 제외) PyArrow 4컬럼 프루닝(`trade_date`, `job_id`, `is_quality_valid`, `value`/`close`, `pa.null()` 방어, 메모리 $O(\text{지표 수})$) → 고아 지표(Orphan Series) 포함 20컬럼 `SERIES_CATALOG_COLUMNS` 조립 → **`series.csv` UTF-8 선행 직렬화**(부분 발행 차단) 후 `allow_nan=False` `_catalog/tables.json` PUT → `_catalog/series.csv` PUT | [`catalog.py`](../../core/src/pipeline/controls/catalog.py#L112-L220) · [`#L357-L418`](../../core/src/pipeline/controls/catalog.py#L357-L418) · [`#L792-L903`](../../core/src/pipeline/controls/catalog.py#L792-L903) |
