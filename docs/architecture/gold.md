[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · [데이터 흐름](./data_flow.md) · [Bronze](./bronze.md) · [Silver](./silver.md) · **Gold** | [모델링 전체](./modeling_pipeline.md) · [모델 코어](./modeling_models.md) · [최적화·과적합](./modeling_optimization.md) · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind Gold 파이프라인 상세 설계

> **한 줄 요약**: 5대 도메인 Silver Long 원장을 보편 **Gold 피처 스토어(Feature Store)**(`gold_daily_feature_store`: 시세 66 · 거시 13 · 교차 38)와 시점 기준(As-Of / Point-in-Time, PIT) 결합 · **인과 전처리(Causal Preprocessing)**(`PreprocessorService`) · 소급 확정 라벨 통합 **Gold 데이터 마트(Data Mart)**(`gold_data_mart_kospi_swing_20d`: 정적 B안 8,928피처 · 3대 테이블)로 2단계 분리 구축하고, 온라인 **컬럼 프루닝(Column Pruning)** 카탈로그를 S3에 단일 발행한다.
>
> **실행 워크플로우**: `gold_daily_feature_store` ([`GoldPipeline.run_batch`](../../core/src/pipeline/gold_pipeline.py#L170-L429)) → `gold_data_mart_kospi_swing_20d` ([`GoldDataMartPipeline.run_batch`](../../core/src/pipeline/gold_data_mart_pipeline.py#L140-L445)) → 카탈로그 발행 ([`publish_gold_catalog`](../../core/src/pipeline/controls/catalog.py#L421-L493))
>
> **물리 저장소**: `s3://{gold_bucket}/gold/feature_store/{macro,market,commodity,crypto,cross_domain}/` · `s3://{gold_bucket}/gold/data_mart/kospi_swing_20d/{features,targets,masks}/` · `s3://{gold_bucket}/gold/_manifests/`
>
> **관련 의사결정(ADR)**: [`gold_data_mart.md`](../decisions/gold_data_mart.md) · [`preprocess_causality.md`](../decisions/preprocess_causality.md) · [`medallion_five_domain_architecture.md`](../decisions/medallion_five_domain_architecture.md) · [`etl_pit_integrity.md`](../decisions/etl_pit_integrity.md)

| 계층 · 영역 | 모듈 파일 | 패러다임 | 핵심 책임 |
| :--- | :--- | :--- | :--- |
| **Part A · Feature Store** | [`gold_pipeline.py`](../../core/src/pipeline/gold_pipeline.py#L69-L750) · [`feature_store_builder.py`](../../core/src/builder/feature_store_builder.py#L38-L130) | 클래스+함수형 | 상류 3시장 Silver 매니페스트(Manifest) 2중 게이트, 확장 창 병렬 판독, KRX `16:00 KST` 선행 편향(Look-ahead Bias) 차단 · 품질 격리, 월별 원자적 교체 적재(Atomic PUT Upsert) · `GoldRunManifest` 영속화 |
| **Part A · Feature Store** | [`panel_features.py`](../../core/src/feature/store/panel_features.py#L22-L290) · [`cross_domain_features.py`](../../core/src/feature/store/cross_domain_features.py#L76-L128) | 함수형 | 시세 66(`key` 4 · `display_level` 13 · `model_feature` 49) · 거시 13 패널 벡터화, 역할 매핑 단일 진실 공급원(Single Source of Truth, SSOT) · 교차 피처 38종 인과 정렬 |
| **Part B · Data Mart** | [`gold_data_mart_pipeline.py`](../../core/src/pipeline/gold_data_mart_pipeline.py#L72-L729) · [`data_mart_builder.py`](../../core/src/builder/data_mart_builder.py#L80-L385) · [`task_features.py`](../../core/src/feature/mart/task_features.py#L73-L244) | 클래스+함수형 | 상류 `GoldRunManifest` 2중 게이트, `StaticMartSchema`(8,928피처), `np.searchsorted` 인과 As-Of 결합, `core` 45종 상대 강도 225 · 국면 적응형 Z-점수(Regime-Adaptive Z-Score) 타겟 7 · 3테이블 월별 Upsert |
| **Part C · 인과 전처리** | [`preprocessor_service.py`](../../core/src/preprocessor/preprocessor_service.py#L62-L268) · [`preprocessor_factory.py`](../../core/src/preprocessor/preprocessor_factory.py#L70-L126) | 클래스+함수형 | 4단계 단건 · 구간 인과 슬라이딩 파사드(Facade), 활성 전략 레지스트리 1회 조립, `skip_outlier_cols` 보호 · 벡터화 고속 경로(Fast-Path) / 일반 경로 폴백 |
| **Part C · 인과 전처리** | [`missing_value_diagnosis.py`](../../core/src/preprocessor/tasks/missing_value_diagnosis.py#L45-L96) · [`missing_value_imputation.py`](../../core/src/preprocessor/tasks/missing_value_imputation.py#L98-L191) · [`kalman_imputer.py`](../../core/src/preprocessor/tasks/missing_value/kalman_imputer.py#L12-L125) · [`locf_imputer.py`](../../core/src/preprocessor/tasks/missing_value/locf_imputer.py#L11-L17) | 클래스+함수형 | 숨은 0 통합 결측 판별, 단면 휴장일 선행 분리, 단기 직전값 이월(Last Observation Carried Forward, LOCF) · 중기 순수 전방 칼만 필터(Forward-Only Kalman Filter) 보간 · 장기 격리 |
| **Part C · 인과 전처리** | [`iqr_diagnosis.py`](../../core/src/preprocessor/tasks/outlier/iqr_diagnosis.py) · [`clipping_refinement.py`](../../core/src/preprocessor/tasks/outlier/clipping_refinement.py) · [`_common.py`](../../core/src/preprocessor/tasks/_common.py#L167-L310) | 클래스+함수형 | 양수 가격(축차 로그수익률) vs 비가격(`shift(1)` 롤링) 이중 공간 인과 사분위간 범위(Interquartile Range, IQR) 탐지 · 클리핑 SSOT |
| **제어 · 카탈로그** | [`pipeline_factory.py`](../../core/src/pipeline/pipeline_factory.py#L330-L439) · [`validators.py`](../../core/src/pipeline/controls/validators.py#L146-L325) · [`manifest.py`](../../core/src/pipeline/controls/manifest.py#L319-L739) · [`catalog.py`](../../core/src/pipeline/controls/catalog.py#L223-L493) | 클래스+함수형 | Gold/Data Mart 의존성 주입(Dependency Injection, DI) 조립, 매니페스트 2중 게이트 · 영속화 · 온라인 프루닝 카탈로그 발행 |
| **스키마 · 정책** | [`workflows.py`](../../core/src/config/schemas/pipeline/workflows.py#L140-L366) · [`data_mart.py`](../../core/src/config/schemas/pipeline/data_mart.py#L1-L20) · [`pipeline.py`](../../core/src/config/schemas/pipeline/pipeline.py#L106-L157) · [`workflows.yaml`](../../configs/pipeline/workflows.yaml#L75-L137) · [`preprocessing.yaml`](../../configs/pipeline/preprocessing.yaml#L1-L53) | 스키마 · 정책 | 워크플로우 판별 공용체(Discriminated Union), 유계 레벨 화이트리스트, 유향 비순환 그래프(Directed Acyclic Graph, DAG) 교차 검증 · 선언 정책 |

## 1. Gold 2단계 실행 흐름 — 시퀀스 다이어그램

Gold 레이어는 **Stage 1 (`GoldPipeline`: 보편 피처 저장)** → **Stage 2 (`GoldDataMartPipeline`: 태스크 Wide 마트 · 전처리 · 확정 라벨 분리)** → **Stage 3 (`publish_gold_catalog`: 온라인 프루닝 카탈로그)** 3단계로 실행되며, 상류 매니페스트 검증(게이트 1)과 S3 실측 대조(게이트 2) 실패 시 즉시 차단해 **침묵 부분 마트(Silent Partial Mart)**와 **침묵 폴백(Silent Fallback)**을 봉쇄한다.

### 1-1. Stage 1 — Gold Feature Store (`gold_daily_feature_store`) 실행 흐름

```mermaid
sequenceDiagram
    participant Caller as 호출자 (CLI · pipeline_factory DI)
    participant GP as GoldPipeline
    participant Val as validators.py
    participant S3 as S3 (Reader · Loader · Manifest)
    participant FSB as feature_store_builder.py
    Caller->>GP: create_pipeline(상류 3시장 · indicators 18종) → run_batch(기준일/구간)
    GP->>S3: _load_upstream_silver_manifests (asia · global · crypto 병렬 GET)
    GP->>Val: validate_upstream_silver_manifests (게이트 1)
    alt 누락 · FAILED 또는 3시장 전원 EMPTY_MARKET
        GP->>S3: save_gold_manifest(FAILED 또는 EMPTY_MARKET)
        GP-->>Caller: STATUS_FAIL_PROCESS 차단 또는 STATUS_EMPTY 조기 종료
    else 상류 통과 및 expected_domains 산출
        GP->>S3: 병렬 read_date_range (macro 540d / 기본 330d · 3시장 파일)
        GP->>Val: validate_silver_domains_completeness (게이트 2: 누락 시 FAILED 차단 · 룩백 210일 경고)
        GP->>FSB: build_feature_store_tables (KRX 16:00 차단 · quality 격리 · 시세 66/거시 13/교차 38)
        FSB-->>GP: feature_tables (가용 컷오프 합집합 슬라이싱 완료)
        GP->>S3: _upsert_feature_store_tables (월별 Atomic PUT Upsert) · save_gold_manifest(SUCCESS)
        GP-->>Caller: STATUS_SUCCESS (loaded_tables · evaluated_days · manifest_key)
    end
```

### 1-2. Stage 2 & Stage 3 — Gold Data Mart (`gold_data_mart_kospi_swing_20d`) 및 카탈로그 발행 흐름

```mermaid
sequenceDiagram
    participant Caller as 호출자 (CLI · pipeline_factory DI)
    participant DMP as GoldDataMartPipeline
    participant Val as validators.py
    participant S3 as S3 (Reader · Loader · Manifest)
    participant DMB as data_mart_builder.py
    participant Prep as PreprocessorService
    participant Cat as catalog.py (Stage 3)
    Caller->>DMP: create_pipeline(정적 카탈로그 · source_raw_cols · Prep DI) → run_batch(기준일/구간)
    DMP->>S3: load_gold_manifest(gold_daily_feature_store)
    DMP->>Val: validate_upstream_gold_manifest (게이트 1)
    alt 누락 · FAILED 또는 EMPTY_MARKET
        DMP->>S3: save_gold_manifest(FAILED 또는 EMPTY_MARKET)
        DMP-->>Caller: STATUS_FAIL_PROCESS 차단 또는 STATUS_EMPTY 조기 종료
    else 상류 SUCCESS 및 expected_tables 산출
        DMP->>S3: 병렬 read_date_range (macro 450d / 기본 180d / market >= 45d)
        DMP->>DMP: _evaluate_feature_store_completeness (게이트 2: 누락 시 FAILED 차단 · 룩백 90일 경고)
        DMP->>DMB: build_data_mart_tables (StaticMartSchema 8,928 · As-Of · 상대강도 225 · 타겟)
        DMB->>Prep: execute_preprocessing_range (skip_outlier_cols=552 보호)
        Prep-->>DMB: refined_df + diagnostics (7컬럼)
        DMB-->>DMP: mart_tables (features · targets · masks)
        DMP->>S3: _upsert_data_mart_tables (월별 Atomic PUT Upsert) · save_gold_manifest(SUCCESS)
        DMP-->>Caller: STATUS_SUCCESS (loaded_tables · evaluated_days · manifest_key)
    end
    Caller->>Cat: publish_gold_catalog(config, s3_settings)
    Cat->>S3: Feature Store 6테이블 · Data Mart 3테이블 프루닝 스캔 → _catalog/catalog.json PUT
    Cat-->>Caller: catalog_key + data_mart_catalog_keys 반환
```

### Gold 단계별 운영 파라미터 · 게이트 · 물리 저장소 비교

| 항목 | Stage 1: Feature Store (`gold_daily_feature_store`) | Stage 2: Data Mart (`gold_data_mart_kospi_swing_20d`) | Stage 3: 카탈로그 (`publish_gold_catalog`) |
| :--- | :--- | :--- | :--- |
| **상류 · 2중 게이트** | `silver_daily_{asia,global,crypto}` 3건 ([`validate_upstream_silver_manifests`](../../core/src/pipeline/controls/validators.py#L146-L205)) + S3 실측 ([`validate_silver_domains_completeness`](../../core/src/pipeline/controls/validators.py#L289-L325)) | `gold_daily_feature_store` 1건 ([`validate_upstream_gold_manifest`](../../core/src/pipeline/controls/validators.py#L208-L286)) + S3 실측 ([`_evaluate_feature_store_completeness`](../../core/src/pipeline/gold_data_mart_pipeline.py#L750-L762)) | Feature Store + 등록 `GoldDataMartWorkflowConfig` 실물 (`pa.null()` 덮어쓰기 차단 · `allow_nan=False`) |
| **판독 대상 · 파일명** | `silver/{macro,market,commodity,crypto}` · `{asia,global,crypto}.parquet` | `gold/feature_store/{macro,market,commodity,crypto,cross_domain}` · `data.parquet` | `feature_store/*` 6테이블 · `data_mart/{task_id}/*` 3테이블 |
| **확장 창 (`search_days`)** | `macro` **540일** · 기본 **330일** (룩백 경고 **210거래일**) | `macro` **450일** · 기본/`cross_domain` **180일** · `market` `max(search_days, 45)` 하한 (룩백 경고 **90거래일**) | 전체 파티션 `.parquet` 1-패스 프루닝 (`_manifests/`, `_catalog/` 제외) |
| **출력 · 기본키(Primary Key, PK) · 정렬** | `gold/feature_store/{domain,cross_domain}/year=Y/month=M/data.parquet`; PK `(job_id, trade_date)` / `cross_domain` `(feature_id, trade_date)`; 정렬([`gold_pipeline.py`](../../core/src/pipeline/gold_pipeline.py#L583-L584)) `(trade_date, job_id/feature_id)` | `gold/data_mart/kospi_swing_20d/{features,targets,masks}/year=Y/month=M/data.parquet`; 공통 PK · 정렬 `(trade_date, entity_id)` | `gold/feature_store/_catalog/catalog.json` · `gold/data_mart/kospi_swing_20d/_catalog/catalog.json` |
| **매니페스트 키** | `gold/_manifests/workflow={wf}/date={YYYYMMDD}/manifest.json` (백필 `manifest_{S}_{E}.json`) | 동일 패턴(`GoldRunManifest`, `upstream_manifests` 계보 기록) | 없음 (단일 PUT 멱등 덮어쓰기) |

## 2. Gold & 인과 전처리 객체 계층 — 클래스 다이어그램

### 2-1. 워크플로우 스키마 · 파이프라인 · 매니페스트 · 정적 스키마 계층

```mermaid
classDiagram
    _BaseWorkflowConfig : +str target_dataset
    class _DownstreamWorkflowConfig {
        +str or list~str~ upstream
        +resolved_upstreams() tuple~str~
    }
    GoldWorkflowConfig : +Literal~gold~ layer
    GoldWorkflowConfig : +list~SilverDomain~ domains
    GoldWorkflowConfig : +resolve_search_days(domain) int
    GoldDataMartWorkflowConfig : +Literal~gold_data_mart~ layer
    GoldDataMartWorkflowConfig : +str task_id
    GoldDataMartWorkflowConfig : +BoundedLevelAllowlistConfig bounded_level_allowlist
    BoundedLevelAllowlistConfig : +MarketBoundedLevelConfig market
    BoundedLevelAllowlistConfig : +MacroBoundedLevelConfig macro
    MarketBoundedLevelConfig : +list~str~ canonical_keys
    MacroBoundedLevelConfig : +list~str~ allowed_units
    MacroBoundedLevelConfig : +list~str~ allowed_job_prefixes
    class AbstractPipeline {
        <<abstract>>
        +run_batch(execution_date, start_date, end_date)* dict
    }
    GoldPipeline : +run_batch(execution_date, start_date, end_date) dict
    GoldDataMartPipeline : +run_batch(execution_date, start_date, end_date) dict
    S3ManifestStore : +load_silver_manifest(workflow_id, execution_date) SilverRunManifest
    S3ManifestStore : +save_gold_manifest(manifest) str
    S3ManifestStore : +load_gold_manifest(workflow_id, execution_date) GoldRunManifest
    class GoldRunManifest {
        <<dataclass>>
        +str status
        +dict~int~ loaded_tables
        +dict~str~ upstream_manifests
    }
    class GoldManifestValidationResult {
        <<dataclass>>
        +bool is_valid
        +frozenset~str~ expected_tables
    }
    class StaticMartSchema {
        <<dataclass>>
        +tuple~str~ feature_columns
        +frozenset~str~ skip_outlier_cols
    }
    _BaseWorkflowConfig <|-- _DownstreamWorkflowConfig
    _DownstreamWorkflowConfig <|-- GoldWorkflowConfig
    _DownstreamWorkflowConfig <|-- GoldDataMartWorkflowConfig
    GoldDataMartWorkflowConfig *-- BoundedLevelAllowlistConfig
    BoundedLevelAllowlistConfig *-- MarketBoundedLevelConfig
    BoundedLevelAllowlistConfig *-- MacroBoundedLevelConfig
    AbstractPipeline <|-- GoldPipeline
    AbstractPipeline <|-- GoldDataMartPipeline
    GoldPipeline --> GoldWorkflowConfig : 정책 주입
    GoldDataMartPipeline --> GoldDataMartWorkflowConfig : 정책 주입
    GoldPipeline --> S3ManifestStore : Silver 조회 · Gold 저장
    GoldDataMartPipeline --> S3ManifestStore : Gold 조회 · 저장
    S3ManifestStore ..> GoldRunManifest : 직렬화 · 역직렬화
    GoldDataMartPipeline ..> GoldManifestValidationResult : 게이트 1 판정
    GoldDataMartPipeline ..> StaticMartSchema : 빌더 경유 산출
```

- **스키마 SSOT · DAG 조기 검증(Fail-Fast)**: [`workflows.py`](../../core/src/config/schemas/pipeline/workflows.py#L203-L366)가 판별 공용체 · Data Mart 스키마 SSOT 보유([`data_mart.py`](../../core/src/config/schemas/pipeline/data_mart.py#L1-L20) 단방향 재노출); 단일 워크플로우 계약(`task_id` 경로 안전성 · `source_subpath`/`target_subpath` 비중첩)은 `_validate_data_mart_contract`([`workflows.py`](../../core/src/config/schemas/pipeline/workflows.py#L326-L357)), 워크플로우 간 불변식(`Silver`/`Gold` 입출력 데이터셋 분리 · 상류 계층/`target_dataset` 일치 · `source_subpath == upstream.target_subpath`)은 `_validate_downstream_workflow`([`pipeline.py`](../../core/src/config/schemas/pipeline/pipeline.py#L106-L157))에서 로드 시점 검증

### 2-2. 인과 전처리 엔진 계층 (`PreprocessorService` & 4단계 전략 패턴)

```mermaid
classDiagram
    PreprocessorService : +int lookback_window_size
    PreprocessorService : +execute_preprocessing_job(market_data, skip_outlier_cols) dict
    PreprocessorService : +execute_preprocessing_range(full_df, eval_positions, skip_outlier_cols) dict
    class PreprocessorTasks {
        <<dataclass>>
        +MissingValueDiagnosis missing_diagnosis
        +MissingValueImputation missing_imputation
        +OutlierDiagnosis outlier_diagnosis
        +OutlierRefinement outlier_refinement
    }
    MissingValueDiagnosis : +execute(market_data_verified) dict
    MissingValueImputation : +execute(df, diagnosis_report) dict
    OutlierDiagnosis : +execute(imputation_artifacts) dict
    OutlierRefinement : +execute(imputation_artifacts, diagnosis_report) dict
    class AbstractImputer {
        <<abstract>>
        +transform(df, target_assets) DataFrame
        #_impute_numeric(imputed_df, numeric_assets)* None
    }
    LocfImputer : #_impute_numeric(imputed_df, numeric_assets) None
    KalmanImputer : #_impute_numeric(imputed_df, numeric_assets) None
    class AbstractOutlierDiagnosis {
        <<abstract>>
        +detect(df)* DataFrame
    }
    IqrDiagnosis : +detect(df) DataFrame
    class AbstractOutlierRefinement {
        <<abstract>>
        +refine(df, mask)* DataFrame
    }
    ClippingRefinement : +refine(df, mask) DataFrame
    PreprocessorService *-- PreprocessorTasks : 1회 조립 보유
    PreprocessorTasks *-- MissingValueDiagnosis
    PreprocessorTasks *-- MissingValueImputation
    PreprocessorTasks *-- OutlierDiagnosis
    PreprocessorTasks *-- OutlierRefinement
    MissingValueImputation o-- AbstractImputer : 단기 맵 · 중기 단일 DI
    AbstractImputer <|-- LocfImputer
    AbstractImputer <|-- KalmanImputer
    OutlierDiagnosis o-- AbstractOutlierDiagnosis : detectors DI
    AbstractOutlierDiagnosis <|-- IqrDiagnosis
    OutlierRefinement o-- AbstractOutlierRefinement : refiners DI
    AbstractOutlierRefinement <|-- ClippingRefinement
```

- **확장 전략 레지스트리**: [`preprocessor_factory.py`](../../core/src/preprocessor/preprocessor_factory.py#L34-L47)에 운영 표준(`locf`, `kalman`, `iqr`, `clipping`) 외 `LogReturnImputer` · `MovingAverageImputer` · `ZScoreDiagnosis` · `IsolationForestDiagnosis` · `MaskingRefinement` 등록; [`create_preprocessor_tasks`](../../core/src/preprocessor/preprocessor_factory.py#L70-L126)에서 활성 전략만 인스턴스화 및 `iqr` · `clipping`에 `lookback_window_size` 자동 주입

## 3. Part A — Gold Feature Store (`gold_daily_feature_store`) 상세

### 3-1. 시세 패널(66) · 거시 패널(13) · 교차 도메인(38) 구성표 ([`build_feature_store_tables`](../../core/src/builder/feature_store_builder.py#L38-L130))

#### 시세(OHLCV) 패널 66컬럼 (`key` 4 + `display_level` 13 + `model_feature` 49 · [`OHLCV_PANEL_OUTPUT_COLS`](../../core/src/feature/store/panel_features.py#L22-L112) · [`compute_ohlcv_panel_features`](../../core/src/feature/store/panel_features.py#L161-L228))

| 역할 (`OHLCV_COLUMN_ROLES`) | 카테고리 | 수 | 컬럼 구성 (`market` · `commodity` · `crypto` · `equity` 공통) |
| :--- | :--- | :---: | :--- |
| **`key`** | 식별 · 가용 시각 | **4** | `trade_date`, `job_id`, `canonical_key`, `available_at` |
| **`display_level`** | 원시 OHLCV · MA · 볼린저 | **13** | `open`, `high`, `low`, `close`, `volume`, `trading_value`, `ma_{5,20,60,120,200}d`, `bb_{upper,lower}_20d` |
| **`model_feature`** | 수익률 · 추세 · 오실레이터 · 볼린저 | **23** | `log_return_{1,5,20,60,120,200}d`, `risk_adjusted_return_20d`, `ma_disparity_{5d_20d,20d_60d,60d_120d,60d_200d}`, `close_ma_disparity_200d`, `macd_hist_norm_12_26_9`, `adx_14d`, `rsi_{7,14}d`, `stoch_{k,d}_14d`, `price_position_20d`, `bb_{percent_b,bandwidth,upper_gap,lower_gap}_20d` |
| **`model_feature`** | 변동성 · 분포 · 낙폭 · 일중 · 거래량 · 선물 | **26** | `volatility_{20,60,120}d`, `volatility_ratio_20d_60d`, `atr_ratio_14d`, `normalized_atr_20d`, `return_{skewness,kurtosis}_{20,60}d`, `drawdown_{20,60,120,200}d`, `overnight_gap_return`, `intraday_return`, `intraday_range_ratio`, `volume_ratio_{5,20,60}d`, `trading_value_ratio_{5,20,60}d`, `mfi_14d`, `futures_basis_ratio`, `futures_intraday_range_ratio` |

#### 거시(Macro) 패널 13컬럼 (`key` 4 + `value` 1 + `model_feature` 8: 일간 5 · 비일간 4 유효 · [`MACRO_PANEL_OUTPUT_COLS`](../../core/src/feature/store/panel_features.py#L115-L142) · [`compute_macro_panel_features`](../../core/src/feature/store/panel_features.py#L231-L290))

| 역할 (`MACRO_COLUMN_ROLES`) | 주기 구분 | 수 | 컬럼 구성 · 마스킹 규칙 (`macro` 단독 적용) |
| :--- | :--- | :---: | :--- |
| **`key`** | 공통 | **4** | `trade_date`, `job_id`, `canonical_key`, `available_at` |
| **`display_level`** | 원시 수준 | **1** | `value` (음수 · `0` 보존, $\pm\infty$만 `NaN` 정제) |
| **`model_feature`** | 공통 1기 (1) + 일간(`D`) 전용 (4) | **5** | `value_change_1d`(공통 1기 차분) + `value_change_{5,20,60}d`, `value_zscore_60d` (`MACRO_DAILY_ONLY_COLS` 4종 비일간 `NaN` 마스킹) |
| **`model_feature`** | 비일간(`W/M/Q/S/A`) 전용 (3) | **3** | `value_pct_change_1p`, `value_yoy_change`, `value_yoy_pct` (`MACRO_NON_DAILY_ONLY_COLS` 3종 일간 `NaN` 마스킹 · 전년동기 대비(Year-over-Year, YoY) 시차 `W:52, M:12, Q:4, S:2, A:1`) |

#### 교차 도메인(`cross_domain`) 38종 (`indicators.yaml` 18 + `_BUILTIN_CROSS_DOMAIN_SPECS` 20 · 5컬럼 Long: `trade_date`, `feature_id`, `category`, `value`, `available_at` · [`compute_cross_domain_features`](../../core/src/feature/store/cross_domain_features.py#L76-L128))

| 그룹 | 출처 | 수 | 구성 · 산출 방식 |
| :--- | :--- | :---: | :--- |
| **선언적 다중 시계열** | [`indicators.yaml`](../../configs/pipeline/indicators.yaml#L13-L191) | **18** | `spread` 11종(장단기 · 신용 · 한미 금리차, 무역수지) + `ratio_minus_one` 7종(`copper_gold_ratio`, `ewy_kospi_ratio`, `XLK/XLU`, `HYG/TLT`, 미 · 한 `M1/M2`, 출하/재고); `intraday_range` 포함 3연산 화이트리스트 |
| **내장 교차 시계열** | [`_SPREAD_CHANGE_SPECS`](../../core/src/feature/store/cross_domain_features.py#L57-L70) · [`_compute_cross_series_features`](../../core/src/feature/store/cross_domain_features.py#L444-L530) | **4** | `us_yield_spread_change_20d`, `korea_us_rate_diff_momentum_20d`, `nasdaq_kospi_lag_return_1d`(직전 NASDAQ − 당일 KOSPI 1일 로그수익률), `btc_nasdaq_correlation_20d`(공통 거래일 20일 상관) |
| **공통 달력** | [`_compute_calendar_features`](../../core/src/feature/store/cross_domain_features.py#L567-L594) | **4** | `month_sin`, `month_cos`, `is_month_end`(월말 3일 이내), `is_quarter_end`(3·6·9·12월 말 3일 이내); `available_at = trade_date` 자정 |
| **국내 수급 누적** | [`INVESTOR_FLOW_CUM_SPECS`](../../core/src/feature/store/cross_domain_features.py#L35-L48) | **12** | KOSPI · KOSDAQ × 외국인 · 기관 · 개인 × 5/20거래일 유효 누적 순매수(`flow_{kospi,kosdaq}_{foreign,institution,individual}_cum_{5,20}d`) |

### 3-2. 핵심 수치 정합성 및 선행 편향 차단 설계

1. **와일더 지수이동평균(Wilder Exponential Moving Average, Wilder EMA) `ignore_na=True` + 유효 마스크** ([`_compute_wilder_ewm`](../../core/src/feature/store/panel_features.py#L404-L417)): `ewm(alpha=1.0/window, adjust=False, min_periods=window, ignore_na=True).mean()` 직후 `.where(series.notna(), np.nan)` 적용으로 공휴일 · 역전 시세(`high < low`) 구간의 유령값(`adx_14d` 등) 및 $(1-\alpha)^k$ 감쇠 왜곡 차단(RSI 7·14일 · ATR 14일 · ADX 14일 · `macd_signal`([`panel_features.py`](../../core/src/feature/store/panel_features.py#L591-L598)) 동일 적용).
2. **유효 종가 슬라이스 40피처** ([`_compute_close_series_features`](../../core/src/feature/store/panel_features.py#L539-L688) · [`_compute_ohlcv_panel_vectorized`](../../core/src/feature/store/panel_features.py#L732-L742)): 무효 종가(`NaN`/$\le 0$/$\pm\infty$) 행은 출력에 보존하되 종가 의존 **40피처**(표시 레벨 7 + 모델 피처 33)는 `valid_close_mask` 슬라이스 연산 후 `reindex` 재매핑으로 롤링 리셋 차단; 원시 OHLCV 6 · 연계 16종은 `high < low` 격리 후 전체 패널 산출, 롤링 왜도 · 첨도는 `lr1_count >= window` 그룹 선별로 `All-NaN` 경고 차단.
3. **FRED 공휴일 `value.notna()` 비리셋 롤링** ([`compute_macro_panel_features`](../../core/src/feature/store/panel_features.py#L278-L290)): 음수 · `0` 정상 관측치를 보존하고 $\pm\infty$만 `NaN` 정제한 뒤 `value.notna()` 유효 행에서만 `shift(1/5/20/60)` · 60기 Z-점수 · 주기별 YoY를 산출해 공휴일 결측에 의한 60일 롤링 리셋 차단.
4. **KRX `16:00 KST` 인과 차단 · 품질 게이트 · 이종 시차 정렬**: [`_filter_domain_frames_up_to_date`](../../core/src/builder/feature_store_builder.py#L136-L209)에서 `trade_date <= eval_end`, `available_at <= krx_market_cutoff_kst(eval_end)`(`macro` 결측 시 `as_of_date` 보완), `is_quality_valid == False` 배제 강제; [`_slice_eval_window`](../../core/src/builder/feature_store_builder.py#L227-L250)의 `[eval_start, eval_end]` ∪ `(eval_start - 1d 16:00, eval_end 16:00]` 합집합 슬라이싱 및 [`_align_right_causal`](../../core/src/feature/store/cross_domain_features.py#L335-L378)의 이종 시차 `available_at_right <= available_at_left` 엄격 As-Of 정렬 적용(`btc_nasdaq_correlation_20d` 공통 거래일 선행 정렬, 달력 축 `kis_kospi_daily` → 비-`crypto` 합집합 → 전체 합집합 3단계 폴백).

## 4. Part B — Gold Data Mart (`gold_data_mart_kospi_swing_20d`) 상세

### 4-1. [`build_data_mart_tables`](../../core/src/builder/data_mart_builder.py#L219-L385) 내부 순수 함수 데이터 흐름

```mermaid
flowchart TD
    IN["입력: feature_store_frames + catalog_entries + source_raw_cols + indicators"] --> FILTER["_filter_feature_store_up_to_date (trade_date <= eval_end & available_at <= eval_end 16:00 KST)"]
    IN --> SCHEMA["resolve_static_mart_schema (정적 B안 8,928피처 · skip_outlier_cols 552)"]
    FILTER --> ANCHOR["_extract_anchor_series (kis_kospi_daily 중복 제거 · KRX 거래일 축)"]
    ANCHOR --> TARGETS["compute_horizon_targets (H=20d 로그수익률 · W=60d Z-점수 · c=3.0)"]
    TARGETS --> OUT_T["소급 확정 슬라이싱 (eval_start <= target_end_date <= eval_end) → targets/ (7컬럼)"]
    ANCHOR --> BOUNDS["_resolve_asof_slice_bounds (평가 구간 + 전처리 룩백 20거래일 선행 확보)"]
    FILTER --> ASOF["_assemble_asof_wide_features (그룹별 np.searchsorted · max(available_at, trade_date) <= T 16:00 KST)"]
    SCHEMA --> ASOF
    BOUNDS --> ASOF
    ASOF --> REL["compute_benchmark_relative_features (core 45종 x 5지표 = 225컬럼 · 단일 hstack)"]
    REL --> PREP["PreprocessorService.execute_preprocessing_range (skip_outlier_cols=552 보호)"]
    PREP --> OUT_F["_finalize_features_table → features/ (PK 2 + 8,928 = 8,930컬럼)"]
    PREP --> OUT_M["_finalize_masks_table → masks/ (PK 2 + 진단 7 = 9컬럼)"]
```

- **조기 공시 선행 누출 차단** ([`_prepare_asof_sorted_frame`](../../core/src/builder/data_mart_builder.py#L952-L976)): `_asof_avail = max(available_at, trade_date)` 하한 클램프 및 `(group_col, _asof_avail, trade_date)` `mergesort` 안정 정렬 후 그룹당 1회 `np.searchsorted(..., side="right") - 1` 매핑으로 조기 공시(`available_at < trade_date`) 시에도 `TODAY` · `RANGE` 완전 일치 보장

### 4-2. 3대 물리 테이블 구성표 (354개 활성 `job_id` · 8,928피처 · [`StaticMartSchema`](../../core/src/builder/data_mart_builder.py#L80-L96) · [`resolve_static_mart_schema`](../../core/src/builder/data_mart_builder.py#L99-L216))

| 테이블 | 컬럼 수 | PK · 정렬 | 스키마 · 세부 구성 |
| :--- | :---: | :--- | :--- |
| **`features/`** | **8,930** (PK 2 + **8,928**) | `(trade_date, entity_id)` | 정제 Wide `float64`: `macro`(181종, **871** · 유계 `value` 92 포함) · `market`(155종, **6,990** · 유계 `close` 2 포함) · `commodity`(11종, **475**) · `crypto`(7종, **329**) · `cross__*`(38종, **38**) · `rel_kospi__*`(`core` 45×5, **225**) |
| **`targets/`** | **7** | `(trade_date, entity_id)` | `trade_date`, `entity_id`, `raw_return_20d`, `target_return_20d`, `target_end_date`, `target_available_at`, `is_confirmed` (`eval_start <= target_end_date <= eval_end` 확정 행 소급 적재) |
| **`masks/`** | **9** | `(trade_date, entity_id)` | `trade_date`, `entity_id`, `total_feature_count`(`int32`), `missing_feature_ratio`(`float64`), `long_missing_feature_count`(`int32`), `imputed_feature_count`(`int32`), `clipped_feature_count`(`int32`), `target_sample_weight`(`float64`), `long_missing_features`(JSON 정렬 배열 문자열) |

### 4-3. 정제된 B안 정적 필터링 · `bounded_level_allowlist`(8규칙 · 94종) · `skip_outlier_cols`(552컬럼)

카탈로그 · 원천 스키마 · 설정만으로 100% 결정론적 컬럼 목록을 확정해 `TODAY` · `RANGE` 간 **스키마 드리프트(Schema Drift)**를 원천 차단한다.

| 규칙 범주 | 구현 위치 | 적용 기준 · 세부 규칙 |
| :--- | :--- | :--- |
| **OHLCV 구조적 `All-NaN` 배제** | [`_resolve_ohlcv_job_columns`](../../core/src/builder/data_mart_builder.py#L487-L538) | 49개 `OHLCV_MODEL_FEATURE_COLS` 정적 제외: 상시(2) `futures_{basis,intraday_range}_ratio`; `open` 미제공(3) `overnight_gap_return`, `intraday_return`, `intraday_range_ratio`; `high`/`low` 미제공(6) `stoch_{k,d}_14d`, `atr_ratio_14d`, `adx_14d`, `intraday_range_ratio`, `mfi_14d`; `volume` 미제공/`fx`(4) `volume_ratio_{5,20,60}d`, `mfi_14d`; `trading_value` 미제공/`fx`(3) `trading_value_ratio_{5,20,60}d` |
| **Macro 주기 불일치 배제** | [`_resolve_macro_job_columns`](../../core/src/builder/data_mart_builder.py#L541-L561) | 8개 `MACRO_MODEL_FEATURE_COLS` 중 일간(`D`) 비일간 전용 3종 배제(5컬럼), 비일간(`W/M/Q/S/A`) 일간 전용 4종 배제(4컬럼) |
| **`bounded_level_allowlist` (8규칙 · 94종)** | [`workflows.yaml`](../../configs/pipeline/workflows.yaml#L122-L135) | 비정상성(Non-stationary) 원시 레벨 기본 배제, 유계(Bounded) 지표만 8규칙 허용(실제 **94종** = `market` **2** + `macro` **92**): `market.canonical_keys`(2규칙: `VIX`, `VKOSPI` → `kis_us_vix_daily`, `kis_vkospi_daily` **2종** `close`); `macro.allowed_units`(5규칙: `Percent`, `연%`, `Percent of GDP`, `Index`, `배` → **86종** `value`); `macro.allowed_job_prefixes`(1규칙: `kis_flow_` → **6종** `value`, 중복 0건) |
| **`skip_outlier_cols` 보호 (552컬럼)** | [`resolve_static_mart_schema`](../../core/src/builder/data_mart_builder.py#L186-L197) | 계단형(Step) 비일간 공표 · 주기 플래그 3·4단계 보호: 비일간 거시 **544** + 달력 **4**(`cross__month_{sin,cos}`, `cross__is_{month,quarter}_end`) + 비일간 거시 교차 **4**(`cross__kr_m1_m2_ratio`, `cross__kr_mfg_shipment_inventory_ratio`, `cross__kr_trade_balance_monthly`, `cross__us_m1_m2_ratio`) |

### 4-4. 벤치마크 상대 강도 5종 및 국면 적응형 Z-점수 타겟 수식

**상대 강도 5종** ([`compute_benchmark_relative_features`](../../core/src/feature/mart/task_features.py#L73-L122)): `core` 45종(앵커 제외) × 5지표 = **225컬럼** (`rel_kospi__{job_id}__{metric}`).

| 지표명 (`BENCHMARK_RELATIVE_METRICS`) | 수식 ($i$: 대상 자산, $b$: `kis_kospi_daily`) |
| :--- | :--- |
| `excess_return_5d` / `20d` / `60d` | $\text{log\_return}_{w}^{(i)} - \text{log\_return}_{w}^{(b)} \quad (w \in \{5, 20, 60\})$ |
| `vol_scaled_excess_return_20d` | $\dfrac{\text{log\_return}_{20}^{(i)} - \text{log\_return}_{20}^{(b)}}{\text{volatility}_{20}^{(b)}}$ (분모 $\le 10^{-8}$ 시 `NaN` 격리) |
| `excess_ma_disparity_5d_20d` | $\text{ma\_disparity}_{5,20}^{(i)} - \text{ma\_disparity}_{5,20}^{(b)}$ |

**국면 적응형 Z-점수 타겟** ([`compute_horizon_targets`](../../core/src/feature/mart/task_features.py#L125-L244) · [`_compute_regime_standardized_target`](../../core/src/feature/mart/task_features.py#L435-L463)): 앵커 종가 $P_t > 0$ (`ffill=False`, $\ln P_t$ 1회 산출), $H = 20$거래일, $W = 60$거래일($W \ge 2$, $\text{min\_periods} = \min(20, W)$), $c = 3.0$.

$$r_{t,H} = \ln P_{t+H} - \ln P_t = \ln\!\left(\frac{P_{t+H}}{P_t}\right)$$
$$r_t^{(1)} = \ln P_t - \ln P_{t-1}, \qquad \hat{\mu}_{t,W} = \frac{1}{W}\sum_{k=0}^{W-1} r_{t-k}^{(1)}, \qquad \hat{\sigma}_{t,W} = \sqrt{\frac{1}{W-1}\sum_{k=0}^{W-1}\left(r_{t-k}^{(1)} - \hat{\mu}_{t,W}\right)^2}$$
$$\hat{\mu}_{t,H} = H \cdot \hat{\mu}_{t,W}, \qquad \hat{\sigma}_{t,H} = \sqrt{H} \cdot \hat{\sigma}_{t,W}$$
$$z_{t,H} = \operatorname{clip}\!\left(\frac{r_{t,H} - \hat{\mu}_{t,H}}{\hat{\sigma}_{t,H}},\; -c,\; +c\right)$$

- **극소 변동성 방어**: $\hat{\sigma}_{t,H} \le 10^{-8}$ 구간 `NaN` 마스킹 후 직전 유효 변동성 `ffill`로 0 나눗셈 폭발 차단.
- **소급 확정 슬라이싱**: `target_end_date` $= t_{+H}$, `target_available_at` $= t_{+H}\text{ 16:00 KST}$이며 `is_confirmed=True` 및 `eval_start <= target_end_date <= eval_end` 행만 소급 적재(`TODAY` 누적 == `RANGE` 백필 합집합 동치 증명은 [데이터 흐름](./data_flow.md) 참조).

### 4-5. 온라인 컬럼 프루닝 카탈로그 ([`publish_gold_catalog`](../../core/src/pipeline/controls/catalog.py#L421-L493) · [`build_*_catalog_snapshot`](../../core/src/pipeline/controls/catalog.py#L223-L354) · [`_scan_parquet_into_table_state`](../../core/src/pipeline/controls/catalog.py#L815-L854))

| 카탈로그 대상 | S3 출력 키 | 본문 프루닝 판독 (푸터 `pq.read_schema` · $O(1)$ 메모리) | 특화 메타데이터 |
| :--- | :--- | :--- | :--- |
| **Feature Store 6테이블** | `gold/feature_store/_catalog/catalog.json` | `(trade_date, job_id)` / `cross_domain` `(trade_date, feature_id)` | `column_roles`(`OHLCV_COLUMN_ROLES` · `MACRO_COLUMN_ROLES`), `entity_count`, `cross_domain_features` **38종** |
| **Data Mart `features/`** | `gold/data_mart/kospi_swing_20d/_catalog/catalog.json` | **`(trade_date,)` 1컬럼** | 푸터 기반 `columns` · `column_count`(8,930) · `row_count` · 날짜 경계 |
| **Data Mart `targets/`** | 동일 `catalog.json` 내부 | `(trade_date, target_end_date, is_confirmed)` | `latest_confirmed_target_date`, `max_target_end_date` |
| **Data Mart `masks/`** | 동일 `catalog.json` 내부 | `(trade_date, missing_feature_ratio, long_missing_feature_count)` | `avg_missing_feature_ratio`(행 가중 평균, 소수 6자리), `max_long_missing_feature_count` |

## 5. Part C — 인과 전처리 엔진 (`PreprocessorService`) 상세

[`PreprocessorService`](../../core/src/preprocessor/preprocessor_service.py#L62-L268)는 단건([`execute_preprocessing_job`](../../core/src/preprocessor/preprocessor_service.py#L100-L170)) · 구간 인과 슬라이딩([`execute_preprocessing_range`](../../core/src/preprocessor/preprocessor_service.py#L172-L237), 평가일별 직전 `lookback + 1 = 21`행)을 지원하며, 단일 표준 정책에서는 NumPy 벡터화 Fast-Path를, 휴장일 · 비표준 정책에서는 4단계 일반 경로로 폴백해 **100% 수치 동치**를 보장한다.

### 5-1. `execute_preprocessing_range` Fast-Path vs 일반 경로 안전 폴백 흐름

```mermaid
flowchart TD
    START["execute_preprocessing_range · 입력 프레임 · 보호 컬럼 · 평가 위치 검증"] --> ELIG{"_is_range_fast_path_eligible? (단일 locf+iqr+clipping & float64 & 고유 컬럼)"}
    ELIG -->|예 · Fast-Path| PRECOMP["1회 선계산: 결측(NaN/숨은 0) 누적합 · 단면 휴장일(>=95%) · level/price/skip 인덱스 분할"]
    PRECOMP --> LOOP["평가 시점 pos별 과거 윈도우 (max(0, pos - lookback) ~ pos) 순회"]
    LOOP --> HOL{"윈도우 내 공통 휴장일 존재?"}
    HOL -->|예 · 안전 폴백| GEN_WIN["_execute_single_window_general (4단계 태스크 체인)"]
    HOL -->|아니오 · 고속 벡터화| DIRTY{"결측 컬럼 존재?"}
    DIRTY -->|예 · 소수 컬럼 실행| STAGE2["_compute_fast_stage2_dirty_window: Cold Start ffill / 단기 LOCF / 중기 전방 Kalman+후행 ffill / 장기 NaN 격리"]
    DIRTY -->|아니오 · 95%+ 스킵| STAGE34["3·4단계 이상치 정제 (skip_outlier_cols 제외)"]
    STAGE2 --> STAGE34
    STAGE34 --> IQR["이중 공간 인과 IQR: 비가격 level(min_periods=4) · 양수 가격 _run_causal_price_return_iqr"]
    IQR --> OUT["7종 경량 진단 집계 → 반환: refined_df + diagnostics (7컬럼)"]
    ELIG -->|아니오 · 다중 전략/혼합 dtype| GEN_ALL["_execute_range_general_path → pos별 _execute_single_window_general"]
    GEN_ALL --> G1["1단계 MissingValueDiagnosis: 숨은 0 통합 → 휴장일(>=95%) 분리 → 비휴장 연속 결측 · 장기 마스크"]
    GEN_WIN --> G1
    G1 --> G2["2단계 MissingValueImputation: 휴장일 선제 ffill → 중기 Kalman → 단기 LOCF → 최종 보호"]
    G2 --> G34["3·4단계 _execute_outlier_stages: skip 분리 → 비휴장 격리 IQR/Clipping → 휴장일 · skip 원값 복원"]
    G34 --> OUT
```

### 5-2. 현행 전처리 운영 정책 ([`preprocessing.yaml`](../../configs/pipeline/preprocessing.yaml#L1-L53)) 및 핵심 수리 불변식 4종

| 정책 섹션 | 파라미터 | 현행 값 | 동작 의미 (`lookback_window_size = 20` 기준) |
| :--- | :--- | :---: | :--- |
| **`gap_thresholds`** | `short_ratio` / `medium_ratio` | `0.10` / `0.25` | 비휴장 $W_{\text{eff}}$ 기준 단기 $\le \lfloor 0.10 W_{\text{eff}} \rfloor$(2일) · 중기 $\le \lfloor 0.25 W_{\text{eff}} \rfloor$(5일) · 장기 $> 5$일 라우팅 |
| **`missing_value_diagnosis`** | `lookback_window_size` / `co_missing_threshold_ratio` | `20` / `0.95` | 20거래일 슬라이딩 윈도우(비휴장 $< 20$일 시 초기 워밍업 구간(Cold Start)), 단면 결측 $\ge 95\%$ 공통 휴장일 분리 |
| **`missing_value_imputation`** | `locf.enabled` / `kalman.(Q, R)` | `true` / `(0.05, 1.0)` | 단기 [`LocfImputer`](../../core/src/preprocessor/tasks/missing_value/locf_imputer.py#L11-L17), 중기 [`KalmanImputer`](../../core/src/preprocessor/tasks/missing_value/kalman_imputer.py#L12-L125), 장기 `NaN` 격리(`target_sample_weight` 감점) |
| **`outlier_diagnosis`** | `iqr.(enabled, multiplier)` | `true`, `1.5` | 과거 $W=20$거래일(`min_periods=4`) 인과 롤링 IQR 탐지 (`zscore`, `isolation_forest` 비활성) |
| **`outlier_refinement`** | `clipping.(enabled, multiplier)` | `true`, `1.5` | 탐지 `True` 좌표만 인과 IQR 상하한 윈저화(Winsorization) (`masking` 비활성) |

1. **휴장일 선행 분리 · 비휴장 격리** ([`missing_value_diagnosis.py`](../../core/src/preprocessor/tasks/missing_value_diagnosis.py#L64-L86) · [`build_holiday_row_mask`](../../core/src/preprocessor/tasks/missing_value_imputation.py#L21-L51) · [`_execute_outlier_stages`](../../core/src/preprocessor/preprocessor_service.py#L1016-L1043)): 단면 결측 $\ge 95\%$ 행 선행 분리로 비휴장 영업일 기준 `effective_window_size` · `asset_max_run_length` 산출(연휴 장기 격리 오분류 차단), 2단계 선제 `ffill`(`DatetimeIndex.astype(str)` · `str(idx)` 이중 매칭) 후 3·4단계는 비휴장 슬라이스 격리 실행 및 `np.maximum.accumulate` 기반 전체 축 복원(`Series.array`로 `ExtensionDtype` 보존).
2. **순수 전방 칼만 필터** ([`KalmanImputer`](../../core/src/preprocessor/tasks/missing_value/kalman_imputer.py#L12-L125)): 후방 평활화(Rauch-Tung-Striebel, RTS) · `0.0` 대치 배제로 선행 결측($t < t_0$) `NaN` 보존, 첫 유효 시점 $t_0$의 무정보 사전분포(Diffuse Prior) 사후 초기값부터 $O(N)$ 스칼라 전방 필터만 수행($P_{t|t-1}+R$ 비유한 시 오버플로 스케일링 가드).
   $$\hat{x}_{t_0|t_0} = y_{t_0}, \quad P_{t_0|t_0} = R$$
   $$\hat{x}_{t|t-1} = \hat{x}_{t-1|t-1}, \quad P_{t|t-1} = P_{t-1|t-1} + Q$$
   $$K_t = \frac{P_{t|t-1}}{P_{t|t-1} + R}, \quad \hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t\left(y_t - \hat{x}_{t|t-1}\right), \quad P_{t|t} = (1 - K_t) P_{t|t-1} \quad (\text{유한 } y_t \text{ 관측 시})$$
   결측 시점 예측 상태($\hat{x}_{t|t}=\hat{x}_{t|t-1}$, $P_{t|t}=P_{t|t-1}$) 유지 및 Fast-Path 극단값 오버플로 잔여 `NaN` 후행 `_ffill_2d_inplace` 적용(일반 경로 `_apply_final_protection` 동치).
3. **이중 공간 인과 IQR · 숨은 0 SSOT** ([`_common.py`](../../core/src/preprocessor/tasks/_common.py#L31-L521)): [`is_positive_price_column`](../../core/src/preprocessor/tasks/_common.py#L31-L53)(`open`/`high`/`low`/`close` 단독명 · `_open`/`_high`/`_low`/`_close` 접미사)으로 숨은 0(`|x| < 1e-8`)과 이상치 공간을 단일 분리([`detect_causal_iqr_outliers` · `clip_causal_iqr_outliers`](../../core/src/preprocessor/tasks/_common.py#L167-L310)). 양수 가격은 [`_run_causal_price_return_iqr`](../../core/src/preprocessor/tasks/_common.py#L401-L469)가 직전 정제 기준가 $\hat{P}_{t-1}$ 대비 $r_t = \ln(P_t / \hat{P}_{t-1})$를 과거 정제 수익률 선입선출(First-In First-Out, FIFO) 버퍼(`deque(maxlen=W)`, $\ge 4$건)의 $[Q_1 - m\cdot\text{IQR},\; Q_3 + m\cdot\text{IQR}]$로 클리핑 후 [`_compute_safe_next_price`](../../core/src/preprocessor/tasks/_common.py#L507-L521)를 거쳐 $\hat{P}_t = \exp(\ln \hat{P}_{t-1} + \operatorname{clip}(r_t))$ 복원; 비가격 수치는 [`_compute_causal_level_iqr_bounds`](../../core/src/preprocessor/tasks/_common.py#L359-L398)가 `finite_df.shift(1).rolling(W, min_periods=4)` 과거 경계로 클리핑(극소 분산 $\text{IQR} \le 10^{-8}$ · 오버플로 시 유한 정상 변동 보존, $\pm\infty$만 $(Q_1, Q_3)$ 클리핑).
4. **`skip_outlier_cols` 보호 · Fast-Path 동치** ([`_restore_skipped_outlier_columns`](../../core/src/preprocessor/preprocessor_service.py#L1057-L1102)): 일반 경로는 3·4단계 진입 전 `skip_outlier_cols`(552컬럼) 분리 후 `False` 마스크 · 2단계 원값(`Series.array`) 복원, Fast-Path는 `active_level_idx`/`active_price_idx` 분할 시 `~is_skip_col` 선행 배제로 1일 루프 일반 경로와 수치 · 진단 지표 완전 동치.
