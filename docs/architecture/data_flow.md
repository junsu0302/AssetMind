[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · **데이터 흐름** · [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) | [모델링 전체](./modeling_pipeline.md) · [모델 코어](./modeling_models.md) · [최적화·과적합](./modeling_optimization.md) · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind 종단간 데이터 흐름 및 이원 시점(Bi-temporal) 정합성 계약

> **한 줄 요약**: 외부 4대 금융 API(KIS·FRED·ECOS·UPBIT, 활성 354개 자산)의 시장 격리 적재(**Bronze**)부터 한국 표준시(Korea Standard Time, KST) 이원 시점 5대 도메인 원장 정규화(**Silver**), 한국거래소(Korea Exchange, KRX) `16:00 KST` 인과 차단·보편 피처화(**Gold Feature Store**), 정적 스키마·시점 기준(As-Of) 결합·인과 전처리·소급 확정 타겟 분리(**Gold Data Mart**)까지 종단간 변환·물리 스키마·품질 게이트·선행 편향(Look-ahead Bias) 차단 계약을 정의한다.

### 핵심 불변식 4대 원칙

| 원칙 | 핵심 계약 | 단일 진실 공급원(Single Source of Truth, SSOT) |
| :--- | :--- | :--- |
| **1. 이원 시점 분리** | `trade_date`(tz-naive 자정)·`available_at`(tz-naive KST ns) 분리 보존; 비일간 거시(`M`/`Q`/`S`/`A`) 기간 종료일(Period End) 보정 후 `release_lag_days` 가산 | [`dates.py`](../../core/src/common/dates.py#L17-L216) · [`silver_table_builder.py`](../../core/src/builder/silver_table_builder.py#L166-L312) |
| **2. KRX `16:00 KST` 컷오프** | Gold 전 연산 평가일 $E$ `16:00:00 KST` 이전 확정 행만 허용; 조기 공시(`available_at < trade_date`)에 $\max(\text{available\_at}, \text{trade\_date})$ 하한 클램프 적용 | [`feature_store_builder.py`](../../core/src/builder/feature_store_builder.py#L136-L209) · [`data_mart_builder.py`](../../core/src/builder/data_mart_builder.py#L624-L686) · [`#L952-L976`](../../core/src/builder/data_mart_builder.py#L952-L976) |
| **3. 매니페스트 2단계 게이트** | 상류 매니페스트 부재(`None`)·실패(`FAILED`) 차단(Gate 1) 및 실제 S3 판독 대조로 침묵 부분 적재(Silent Partial Mart) 봉쇄(Gate 2) | [`manifest.py`](../../core/src/pipeline/controls/manifest.py#L153-L739) · [`validators.py`](../../core/src/pipeline/controls/validators.py#L82-L325) |
| **4. `TODAY == RANGE` 동치성** | 정적 스키마·Feature Store `(prev_cutoff, end_cutoff]` 합집합·하한 클램프 As-Of·Target 소급 확정·월별 원자적 교체 적재(Atomic PUT Upsert)로 일간 누적·백필 동치 보장 | [`feature_store_builder.py`](../../core/src/builder/feature_store_builder.py#L227-L250) · [`data_mart_builder.py`](../../core/src/builder/data_mart_builder.py#L99-L385) · [`s3_parquet_loader.py`](../../core/src/loader/providers/s3_parquet_loader.py#L221-L296) |

> **문서 경계**: CLI·Lambda·분산 락 인프라는 [전체 파이프라인](./data_pipeline.md)에, 계층별 수집·변환·피처/전처리 수식은 [Bronze](./bronze.md)·[Silver](./silver.md)·[Gold](./gold.md)에, 트레이드오프·실측 검증 이력은 [`etl_pit_integrity.md`](../decisions/etl_pit_integrity.md)·[`gold_data_mart.md`](../decisions/gold_data_mart.md)에 위임한다.

## 1. 종단간 데이터 흐름 및 시점 정렬 다이어그램

```mermaid
flowchart TD
    subgraph External["외부 4대 금융 API (활성 354개 자산)"]
        API_KIS["KIS (국내·해외 지수 · 환율 · 미국 ETF · 수급)"]
        API_FRED["FRED (미국 일간·주간·월간·분기 거시 · 현물 원자재)"]
        API_ECOS["ECOS (한국 일간·월간·분기 금리 · 거시통계)"]
        API_UPBIT["UPBIT (가상자산 일봉 7종)"]
    end
    subgraph Bronze["1. Bronze (시장 격리 원천 번들)"]
        BRZ_LOAD["S3ZstdLoader (source_id별 JSONL + Zstd)"]
        BRZ_S3["bronze/api_raw/.../{source_id}_{schedule_group}_{date}.jsonl.zst"]
        BRZ_MAN["BronzeRunManifest (min_success_rate=1.0)"]
    end
    subgraph Silver["2. Silver (5대 도메인 Long 원장)"]
        SLV_GATE["Gate 1: validate_upstream_bronze_manifest"]
        SLV_READ["Bronze 병렬 판독 · 스키마 변환 (trade_date 필터)"]
        SLV_BLD["silver_table_builder (KST available_at · 말일 보정 · is_quality_valid)"]
        SLV_S3["silver/{macro,market,commodity,crypto,equity}/year=Y/month=M/{group}.parquet"]
        SLV_MAN["SilverRunManifest (loaded_tables · invalid_quality_rows)"]
        SLV_CAT["Silver 카탈로그: tables.json · series.csv (20컬럼)"]
    end
    subgraph GoldFS["3. Gold Feature Store (타겟 독립 6대 보편 테이블)"]
        FS_GATE1["Gate 1: validate_upstream_silver_manifests (3시장 · expected_domains)"]
        FS_READ["S3ParquetStreamingReader (역산 창: 기본 330일 · macro 540일)"]
        FS_GATE2["Gate 2: validate_silver_domains_completeness"]
        FS_BLD["feature_store_builder (is_quality_valid=True · available_at <= 16:00 KST)"]
        FS_CALC["panel_features (시세 66 · 거시 13) · cross_domain_features (5컬럼 · 38종)"]
        FS_SLICE["합집합 슬라이싱: trade_date in [S,E] OR available_at in (prev_cutoff, end_cutoff]"]
        FS_S3["gold/feature_store/{5도메인,cross_domain}/year=Y/month=M/data.parquet"]
        FS_MAN["GoldRunManifest (feature_store · upstream_manifests)"]
        FS_CAT["Feature Store 카탈로그: gold/feature_store/_catalog/catalog.json"]
    end
    subgraph GoldDM["4. Gold Data Mart (태스크 종속: kospi_swing_20d)"]
        DM_GATE1["Gate 1: validate_upstream_gold_manifest (expected_tables)"]
        DM_READ["S3ParquetStreamingReader (기본 180일 · macro 450일 · market 하한 45일)"]
        DM_GATE2["Gate 2: _evaluate_feature_store_completeness"]
        DM_FILTER["_filter_feature_store_up_to_date (trade_date <= E · available_at <= E 16:00)"]
        DM_SCHEMA["resolve_static_mart_schema (8,930컬럼 고정 · skip_outlier_cols 552)"]
        DM_ASOF["data_mart_builder: max(available_at, trade_date) <= T 16:00 · searchsorted As-Of"]
        DM_REL["benchmark_relative (45x5=225) · PreprocessorService 인과 전처리 (20거래일)"]
        DM_TGT["compute_horizon_targets (H=20 · W=60 · clamp=3.0) · 소급 확정 S <= end <= E"]
        DM_S3["gold/data_mart/kospi_swing_20d/{features(8,930), targets(7), masks(9)}/.../data.parquet"]
        DM_MAN["GoldRunManifest (data_mart · upstream_manifests)"]
        DM_CAT["Data Mart 카탈로그: gold/data_mart/kospi_swing_20d/_catalog/catalog.json"]
    end
    API_KIS & API_FRED & API_ECOS & API_UPBIT --> BRZ_LOAD
    BRZ_LOAD --> BRZ_S3 & BRZ_MAN
    BRZ_MAN --> SLV_GATE --> SLV_READ --> SLV_BLD --> SLV_S3 --> SLV_MAN
    BRZ_S3 --> SLV_READ
    SLV_S3 -.->|온라인 컬럼 프루닝| SLV_CAT
    SLV_MAN --> FS_GATE1 --> FS_READ --> FS_GATE2 --> FS_BLD --> FS_CALC --> FS_SLICE --> FS_S3 --> FS_MAN
    SLV_S3 --> FS_READ
    FS_S3 -.->|온라인 컬럼 프루닝| FS_CAT
    FS_MAN --> DM_GATE1 --> DM_READ --> DM_GATE2 --> DM_FILTER --> DM_ASOF --> DM_REL --> DM_S3 --> DM_MAN
    FS_S3 --> DM_READ
    DM_SCHEMA --> DM_ASOF
    DM_FILTER --> DM_TGT --> DM_S3
    DM_S3 -.->|푸터+1컬럼 프루닝| DM_CAT
```

### 단계별 핵심 데이터 변형 요약

- **Bronze → Silver (시장 격리 · 롱(Long) 원장화)**: `source_id`·`schedule_group`별 JSONL(Newline-Delimited JSON) 엔벨로프 격리로 공용 소스(`kis_fx`·`kis_overseas_index`) 덮어쓰기 차단([`S3ZstdLoader._generate_s3_key`](../../core/src/loader/providers/s3_zstd_loader.py#L210-L265)); [`build_silver_domain_tables`](../../core/src/builder/silver_table_builder.py#L41-L134)가 5대 도메인 라우팅, 비유한값(`±inf`)·숨은 0(`|x| < 1e-8`)·`float32` 오버플로우 `NaN` 정제 및 구조 손상(`high < low`·음수 가격/거래량/거래대금·비유한값)만 `is_quality_valid=False` 마킹(순수 결측 `True` 통과)
- **Silver → Gold Feature Store (품질 격리 · 합집합 슬라이싱)**: [`build_feature_store_tables`](../../core/src/builder/feature_store_builder.py#L38-L130)가 `trade_date <= E`·`available_at <= E 16:00 KST` 필터 및 `is_quality_valid=False` 행 경고 후 배제, 역산 이력으로 시세(66)·거시(13)·교차(5, 38종) 산출 뒤 평가·신규 가용 합집합 슬라이싱
- **Gold Feature Store → Gold Data Mart (정적 와이드(Wide) 결합 · 인과 전처리 · 소급 타겟)**: [`resolve_static_mart_schema`](../../core/src/builder/data_mart_builder.py#L99-L216)로 데이터 무관 8,930컬럼·`skip_outlier_cols` 552컬럼 확정; [`build_data_mart_tables`](../../core/src/builder/data_mart_builder.py#L219-L385)가 `kis_kospi_daily` 앵커 기준 그룹별 `np.searchsorted` As-Of 단일 `float64` 버퍼 결합·상대 강도 225컬럼 추가·인과 전처리(`PreprocessorService.execute_preprocessing_range`, 20거래일 룩백)로 `features`/`masks` 적재 및 만기 확정 `targets` 원 거래일 파티션 소급 Upsert

## 2. 4계층 S3 물리 레이아웃 · 스키마 · PK 통합 매트릭스

스토리지 설정 SSOT는 [`configs/global.yaml`](../../configs/global.yaml#L26-L68)(`dev` 기본값)·[`configs/env/prod.yaml`](../../configs/env/prod.yaml#L17-L24)(`prod`)이며, `ap-northeast-2`·타임아웃 300초·재시도 3회·멀티파트 10 MB·스레드 10으로 통일되어 있다. 버킷명은 `dev` `data-pipeline-dev-{layer}` / `prod` `data-pipeline-{layer}`를 따르며, **Bronze**는 `JSONL · Zstd(level=3)`·5단 Hive(`provider/source/year/month/day`)·결정론적 키 멱등 덮어쓰기, **Silver·Gold 전 테이블**은 `Parquet · Snappy`·`year/month` Hive·월별 Atomic PUT Upsert(`upsert_monthly`)를 적용한다.

### 2.1 데이터 계층 물리 레이아웃 · 스키마 · PK 통합표

| 계층 / 테이블 | 버킷 | S3 물리 오브젝트 키 패턴 | 복합 PK · 정렬 키 | 현행 실측 컬럼 수 및 구성 |
| :--- | :--- | :--- | :--- | :--- |
| **Bronze** 원천 번들 | `bronze` | `bronze/api_raw/provider={provider}/source={source_id}/year={Y}/month={M}/day={D}/{source_id}_{schedule_group}_{date\|range}.jsonl.zst` | 오브젝트 키 (`job_id`) | 엔벨로프 5필드 (`job_id`, `source_id`, `provider`, `extracted_at`, `payload`) |
| **Silver** `macro` | `silver` | `silver/macro/year={YYYY}/month={MM}/{schedule_group}.parquet` | `(job_id, trade_date)` · `(trade_date, job_id)` | **9컬럼** (`trade_date`, `job_id`, `canonical_key`, `schedule_group`, `frequency`, `value`, `as_of_date`, `available_at`, `is_quality_valid`) |
| **Silver** `market` | `silver` | `silver/market/year={YYYY}/month={MM}/{schedule_group}.parquet` | `(job_id, trade_date)` · `(trade_date, job_id)` | **21컬럼** (공통 15 + `instrument_type`, `trading_value`, `futures_prev_{open,high,low}`, `price_change_sign`) |
| **Silver** `commodity` | `silver` | `silver/commodity/year={YYYY}/month={MM}/{schedule_group}.parquet` | `(job_id, trade_date)` · `(trade_date, job_id)` | **16컬럼** (공통 15 + `price_change_sign`) |
| **Silver** `crypto` · `equity`*(예약)* | `silver` | `silver/{crypto,equity}/year={YYYY}/month={MM}/{schedule_group}.parquet` | `(job_id, trade_date)` · `(trade_date, job_id)` | **16컬럼** (공통 15 + `trading_value`; `equity` 3소스 `enabled: false`) |
| **Gold FS** 시세 4도메인 | `gold` | `gold/feature_store/{market,commodity,crypto,equity}/year={YYYY}/month={MM}/data.parquet` | `(job_id, trade_date)` · `(trade_date, job_id)` | **66컬럼** (키 4 + `display_level` 13 + `model_feature` 49, [`panel_features.py`](../../core/src/feature/store/panel_features.py#L22-L112)) |
| **Gold FS** `macro` | `gold` | `gold/feature_store/macro/year={YYYY}/month={MM}/data.parquet` | `(job_id, trade_date)` · `(trade_date, job_id)` | **13컬럼** (키 4 + `display_level` 1(`value`) + `model_feature` 8: 공통 1·일간 4·비일간 3, [`panel_features.py`](../../core/src/feature/store/panel_features.py#L115-L142)) |
| **Gold FS** `cross_domain` | `gold` | `gold/feature_store/cross_domain/year={YYYY}/month={MM}/data.parquet` | `(feature_id, trade_date)` · `(trade_date, feature_id)` | **5컬럼** (`trade_date`, `feature_id`, `category`, `value`, `available_at`; **38종**: 선언 18·내장 4·달력 4·수급 12) |
| **Gold DM** `features` | `gold` | `gold/data_mart/kospi_swing_20d/features/year={YYYY}/month={MM}/data.parquet` | `(trade_date, entity_id)` · 정렬 동일 | **8,930컬럼** (PK 2 + **8,928**: `macro` 871·`market` 6,990·`commodity` 475·`crypto` 329·`cross__*` 38·`rel_kospi__*` 225) |
| **Gold DM** `targets` | `gold` | `gold/data_mart/kospi_swing_20d/targets/year={YYYY}/month={MM}/data.parquet` | `(trade_date, entity_id)` · 정렬 동일 | **7컬럼** (`trade_date`, `entity_id`, `raw_return_20d`, `target_return_20d`, `target_end_date`, `target_available_at`, `is_confirmed`) |
| **Gold DM** `masks` | `gold` | `gold/data_mart/kospi_swing_20d/masks/year={YYYY}/month={MM}/data.parquet` | `(trade_date, entity_id)` · 정렬 동일 | **9컬럼** (PK 2 + `{total,long_missing,imputed,clipped}_feature_count`, `missing_feature_ratio`, `target_sample_weight`, `long_missing_features`) |

> **유니버스 · 공통 컬럼**: Silver 시세 공통 15컬럼은 `trade_date`, `job_id`, `canonical_key`, `schedule_group`, `open`, `high`, `low`, `close`, `prev_close`, `change_price`, `change_rate`, `volume`, `available_at`, `is_zero_price_fixed`, `is_quality_valid`이다([`silver_table_builder.py`](../../core/src/builder/silver_table_builder.py#L217-L312)). 활성 자산은 총 **354개**(`macro` 181·`market` 155·`commodity` 11·`crypto` 7 / `asia` 182·`global` 165·`crypto` 7), `skip_outlier_cols`는 **552컬럼**(비일간 거시 544[파생 504 + 유계 원시 `value` 40] + 달력 4 + 비일간 교차 4)이다.

### 2.2 실행 매니페스트 및 카탈로그 3종 물리 경로

| 제어 산출물 | 계층 | S3 물리 오브젝트 키 패턴 | 갱신 · 컬럼 프루닝(Column Pruning) 특성 |
| :--- | :--- | :--- | :--- |
| **실행 매니페스트** | 전 4계층 | `{layer_prefix}/_manifests/workflow={wf}/date={YYYYMMDD}/{manifest.json \| manifest_{START}_{END}.json}` | UTF-8 JSON 단일 PUT (`bronze/api_raw`·`silver`·`gold`; [`S3ManifestStore`](../../core/src/pipeline/controls/manifest.py#L406-L739)·[`_build_manifest_key`](../../core/src/pipeline/controls/manifest.py#L893-L929)) |
| **Silver 카탈로그** | Silver | `silver/_catalog/tables.json`, `silver/_catalog/series.csv` | JSON·CSV; 4컬럼(`trade_date`, `job_id`, `is_quality_valid`, `value\|close`) 프루닝(`series.csv` 20컬럼; [`publish_silver_catalog`](../../core/src/pipeline/controls/catalog.py#L357-L418)) |
| **Feature Store 카탈로그** | Gold FS | `gold/feature_store/_catalog/catalog.json` | JSON; 6테이블 `trade_date` + 키(`job_id\|feature_id`) 프루닝, `column_roles`·교차 38종 ([`catalog.py`](../../core/src/pipeline/controls/catalog.py#L223-L284)·[`publish_gold_catalog`](../../core/src/pipeline/controls/catalog.py#L421-L493)) |
| **Data Mart 카탈로그** | Gold DM | `gold/data_mart/{task_id}/_catalog/catalog.json` | JSON; `features/` 푸터 + `trade_date` **1컬럼** 프루닝(메모리 폭발 차단), `targets/`·`masks/` 각 3컬럼 ([`catalog.py`](../../core/src/pipeline/controls/catalog.py#L946-L1060)) |

### 2.3 월별 Atomic PUT Upsert 병합 계약

[`S3ParquetLoader._apply_monthly_upsert`](../../core/src/loader/providers/s3_parquet_loader.py#L221-L296)와 [`_merge_upsert_frames`](../../core/src/loader/providers/s3_parquet_loader.py#L506-L575)는 모든 월별 Parquet 파티션 쓰기를 다음 절차로 원자적 처리한다.

- **파티션 정규화 · 기존 판독**: `(year, month)` 엄격 정수 검증(`bool`·소수·범위 이탈 차단) 후 기존 Parquet `get_object` 판독(`NoSuchKey`/`404` 시 신규 생성)
- **날짜 dtype 통일**: `upsert_keys`·`sort_by` 날짜를 KST 정규화기로 통일(`trade_date`·순수 `date` 자정, 일중 시각 보존; 파싱 손상 값 즉시 예외 차단)
- **PK 병합 · 안정 정렬**: `concat([existing, incoming])` → `upsert_keys` 기준 `drop_duplicates(keep="last")` → `mergesort` 결정론적 정렬
- **단일 Atomic PUT**: 인메모리 PyArrow 직렬화 후 단일 `put_object` 교체로 부분 쓰기·다중 조각 파일(Small-File Problem) 누적 차단

## 3. KST 이원 시점 및 선행 편향 차단 규칙

### 3.1 단일 시간 SSOT(`dates.py`) 정규화 원칙

전역 타임스탬프는 [`dates.py`](../../core/src/common/dates.py#L17-L332)·[`normalize_datetime_series`](../../core/src/common/dates.py#L53-L74)를 경유해 KST 벽시계 **tz-naive `datetime64[ns]`**로 통일된다.

- **일광절약시간(Daylight Saving Time, DST) 정확성**: 고정 `UTC+9` 대신 `ZoneInfo("Asia/Seoul")`로 1987~1988년 서머타임 이력까지 오차 없이 변환
- **혼합 타임존 안전 복원**: [`_parse_datetime_series_to_kst_naive`](../../core/src/common/dates.py#L222-L249) 벡터 고속 경로(`format="mixed"`) 우선 적용 후 실패 셀만 [`_normalize_mixed_datetime_values`](../../core/src/common/dates.py#L260-L295)로 `tz-aware`만 KST 변환·해제(`+9시간` 드리프트 차단)
- **비일간 거시 말일 보정**: [`resolve_period_end_dates`](../../core/src/common/dates.py#L125-L153)로 `M`/`Q`/`S`/`A` 시작일을 달력 기간 종료일 자정으로 보정

### 3.2 도메인 · 시장별 `available_at` 산정 규칙표

[`compute_available_at_kst`](../../core/src/common/dates.py#L156-L196) 및 [`compute_horizon_targets`](../../core/src/feature/mart/task_features.py#L199-L205)의 확정 시각 공식과 현행 카탈로그 실측 `release_lag_days` 범위는 다음과 같다.

| 대상 · 도메인 | 그룹 / 주기 | 기준일 보정 | `available_at` (KST tz-naive ns) | 실측 `release_lag_days` | 근거 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **시세 · 일간 거시** (`market`, `macro`, `equity`) | `asia` / `D` | `trade_date` 자정 | $T + \text{lag}\text{일} + 16\text{h}$ (KRX 마감 `16:00`) | `0`일 | [`dates.py`](../../core/src/common/dates.py#L18-L23) |
| **시세 · 일간 거시** (`market`, `commodity`, `macro`, `equity`) | `global` / `D` | `trade_date` 자정 | $T + (1+\text{lag})\text{일} + 6\text{h}$ (NY 마감 $T+1$ `06:00`) | `market` `0` · `commodity` `0~1` · `macro` `1~5` | [`dates.py`](../../core/src/common/dates.py#L19-L23) |
| **가상자산** (`crypto`) | `crypto` / `D` | `trade_date` 자정 | $T + (1+\text{lag})\text{일} + 9\text{h}$ (UTC 마감 $T+1$ `09:00`) | `0`일 | [`dates.py`](../../core/src/common/dates.py#L19-L23) |
| **주간 거시** (`macro`) | `asia`·`global` / `W` | `trade_date` 자정 | $T + \text{lag}\text{일} + 9\text{h}$ (`as_of_date = available_at` 자정) | `7~14`일 (`global/W`) | [`dates.py`](../../core/src/common/dates.py#L188-L196) |
| **비일간 거시** (`macro`) | `asia`·`global` / `M`·`Q`·`S`·`A` | $\text{End}(T,f)$ | $\text{End}(T,f) + \text{lag}\text{일} + 9\text{h}$ (`as_of_date` 자정) | `M` `asia` `5~65`·`global` `10~60`; `Q` `35~60`·`35~120` | [`dates.py`](../../core/src/common/dates.py#L125-L196) · [`silver_table_builder.py`](../../core/src/builder/silver_table_builder.py#L179-L190) |
| **교차 도메인** (`cross_domain`) | 통합 / `D`·`M` | 좌항 `trade_date` | 동시 이항 $\max(a_L, a_R)$; 이종·단항 $a_L$; `nasdaq_kospi_lag_return_1d` `kospi_avail`; 수급 원천 $a$; 달력 $T\;\text{00:00}$ | 원천 전파 (달력: 자정) | [`cross_domain_features.py`](../../core/src/feature/store/cross_domain_features.py#L314-L415) · [`#L500-L594`](../../core/src/feature/store/cross_domain_features.py#L500-L594) |
| **예측 타겟** (`targets`) | `asia` / `D` ($H=20$) | $t$, 만기 $t_{\text{end}} = \text{date}_{t+H}$ | $\text{target\_available\_at} = t_{\text{end}} + 16\text{h}$ (`16:00 KST`) | 만기 $t+20$ 마감 확정 | [`task_features.py`](../../core/src/feature/mart/task_features.py#L202-L205) |

### 3.3 3중 선행 편향 차단 수식 계약

KRX 컷오프를 $\text{krx\_cutoff}(d) \triangleq d\;\text{16:00:00 KST}$([`krx_market_cutoff_kst`](../../core/src/common/dates.py#L199-L216))로 정의할 때, Gold 전 구간에 아래 3중 인과 차단이 중첩 적용된다.

1. **Gold Feature Store 인과 필터 · 이종 시차 정렬 · 증분 슬라이싱**: 5대 Silver 원장은 아래 인과·품질 조건을 통과하며([`feature_store_builder.py`](../../core/src/builder/feature_store_builder.py#L165-L208)), 레거시 `macro` 결측은 [`_resolve_available_at_series`](../../core/src/builder/feature_store_builder.py#L212-L224)가 `as_of_date`로 보완, 교차 이종 시차는 [`_align_right_causal`](../../core/src/feature/store/cross_domain_features.py#L335-L378)가 $\text{available\_at}_{\text{right}} \le \text{available\_at}_{\text{left}}$ 인과 `np.searchsorted`로 정렬 후 평가·신규 가용 합집합 슬라이싱([`_slice_eval_window`](../../core/src/builder/feature_store_builder.py#L227-L250))
   $$\text{trade\_date} \le E \;\land\; \text{available\_at} \le E\;\text{16:00 KST} \;\land\; \text{is\_quality\_valid} = \text{True}$$

   $$\mathcal{W}_{\text{FS}}(S, E) = \Big\{\, r \;\Big|\; S \le r.\text{trade\_date} \le E \;\lor\; \text{krx\_cutoff}(S - 1\text{d}) < r.\text{available\_at} \le \text{krx\_cutoff}(E) \,\Big\}$$
2. **Gold Data Mart 조기 공시 하한 클램프 · As-Of 매핑**: 1차 필터 후 앵커 $T \in [S, E]$ 결합 시 조기 공시(`available_at < trade_date`) 불일치 차단을 위해 하한 클램프 $\tilde{a}_i = \max(\text{available\_at}_i, \text{trade\_date}_i)$ 적용([`_prepare_asof_sorted_frame`](../../core/src/builder/data_mart_builder.py#L952-L976)); 그룹별 `(group_col, _asof_avail, trade_date)` `mergesort` 안정 정렬 후 `np.searchsorted(..., side="right") - 1`로 $O(N \log M)$ 벡터 매핑 및 동일 시각 최신 `trade_date` 결정론적 선택([`_fill_domain_asof_matrix`](../../core/src/builder/data_mart_builder.py#L850-L904)·[`_fill_cross_domain_asof_matrix`](../../core/src/builder/data_mart_builder.py#L907-L949))
   $$\max(\text{available\_at},\; \text{trade\_date}) \le T\;\text{16:00 KST} \iff \text{available\_at} \le T\;\text{16:00 KST} \;\land\; \text{trade\_date} \le T$$
3. **Gold Data Mart 타겟 소급 확정 계약**: `kis_kospi_daily` $H=20$거래일 국면 적응형 Z-점수(Regime-Adaptive Z-Score, $W=60$·$\kappa=3.0$) 세부 산출 수식은 [Gold](./gold.md)로 위임([`compute_horizon_targets`](../../core/src/feature/mart/task_features.py#L125-L244)); `targets/` 적재는 아래 확정 조건으로 제한([`data_mart_builder.py`](../../core/src/builder/data_mart_builder.py#L319-L338))해 $t+H$ 미도래 행 미기록 및 로더 `target_available_at <= T_train 16:00 KST` 누수 차단 보장
   $$S \le \text{target\_end\_date} \le E \;\land\; \text{is\_confirmed} = \text{True}, \qquad \text{target\_available\_at} = \text{target\_end\_date} + 16\text{h}\;(\text{KRX 16:00 KST})$$

## 4. 매니페스트 계보(Lineage) & 완결성 게이트 체인

모든 배치 결과는 S3 JSON 매니페스트로 영속화되어 **유향 비순환 그래프(Directed Acyclic Graph, DAG)** 계보를 추적하고 상류 장애·S3 누락 시 침묵 부분 적재를 차단한다.

```mermaid
flowchart LR
    subgraph L1["Bronze Manifest (3시장)"]
        BM_A["BronzeRunManifest (asia)"]
        BM_G["BronzeRunManifest (global)"]
        BM_C["BronzeRunManifest (crypto)"]
    end
    subgraph G1["Silver 게이트"]
        VG_B["validate_upstream_bronze_manifest (failed_job_ids == 0)"]
    end
    subgraph L2["Silver Manifest (3시장)"]
        SM_A["SilverRunManifest (asia)"]
        SM_G["SilverRunManifest (global)"]
        SM_C["SilverRunManifest (crypto)"]
    end
    subgraph G2["Feature Store 2단계 게이트"]
        VG_S1["Gate 1: validate_upstream_silver_manifests (expected_domains)"]
        VG_S2["Gate 2: validate_silver_domains_completeness"]
    end
    subgraph L3["Feature Store Manifest"]
        GM_FS["GoldRunManifest (feature_store · Silver 3키)"]
    end
    subgraph G3["Data Mart 2단계 게이트"]
        VG_G1["Gate 1: validate_upstream_gold_manifest (expected_tables)"]
        VG_G2["Gate 2: _evaluate_feature_store_completeness"]
    end
    subgraph L4["Data Mart Manifest"]
        GM_DM["GoldRunManifest (kospi_swing_20d · FS 키)"]
    end
    BM_A & BM_G & BM_C --> VG_B
    VG_B --> SM_A & SM_G & SM_C
    SM_A & SM_G & SM_C --> VG_S1
    VG_S1 --> VG_S2 --> GM_FS --> VG_G1 --> VG_G2 --> GM_DM
```

### 4.1 계층별 매니페스트 · 완결성 게이트 차단 규칙표

전 계층 매니페스트 허용 상태 코드는 `SUCCESS`·`EMPTY_MARKET`·`FAILED`이다.

| 계층 전환 | 매니페스트 모델 | Gate 1 (상류 매니페스트) | Gate 2 (S3 완결성) | 차단 · 휴장 조기 종료 동작 |
| :--- | :--- | :--- | :--- | :--- |
| **Bronze 기록** | [`BronzeRunManifest`](../../core/src/pipeline/controls/manifest.py#L153-L230) | `(SUCCESS + EMPTY_MARKET) / total >= 1.0` | 판정 전 `save_manifest` 선행 영속화 | 성공률 `< 1.0` 시 `AriaError` 실패 종료 |
| **Bronze → Silver** | [`SilverRunManifest`](../../core/src/pipeline/controls/manifest.py#L234-L316) | [`validate_upstream_bronze_manifest`](../../core/src/pipeline/controls/validators.py#L82-L143): `None`·`failed_job_ids` 차단 | 번들 변환 실패 `counts["fail"] > 0` 차단 | 오류 시 `FAILED` 저장 후 `FAIL_PROCESSING`; 0건 시 `EMPTY_MARKET` → `SUCCESS` |
| **Silver → Gold FS** | [`GoldRunManifest`](../../core/src/pipeline/controls/manifest.py#L320-L403) | [`validate_upstream_silver_manifests`](../../core/src/pipeline/controls/validators.py#L146-L205): 3시장 `None`/`FAILED` 차단 · `expected_domains` | [`validate_silver_domains_completeness`](../../core/src/pipeline/controls/validators.py#L289-L325) 누락 차단 + 210일 `WARNING`([`validators.py`](../../core/src/pipeline/controls/validators.py#L328-L364)) | 오류 시 `FAILED` 저장(`upstream_manifests`); 휴장·0건 시 `EMPTY_MARKET` → `EMPTY_DATA` |
| **Gold FS → Gold DM** | [`GoldRunManifest`](../../core/src/pipeline/controls/manifest.py#L320-L403) | [`validate_upstream_gold_manifest`](../../core/src/pipeline/controls/validators.py#L208-L286): 상류 `None`/`FAILED` 차단 · `expected_tables` | [`_evaluate_feature_store_completeness`](../../core/src/pipeline/gold_data_mart_pipeline.py#L750-L762) 누락 차단 + 90일 `WARNING`([`validators.py`](../../core/src/pipeline/controls/validators.py#L328-L364)) | 오류 시 `FAILED` best-effort 저장; 휴장·0건 시 `EMPTY_MARKET` → `EMPTY_DATA` |

## 5. `RANGE`(백필) vs `TODAY`(일간 증분 · 소급 확정) 실행 계약 대조표

### 5.1 계층별 `RANGE` vs `TODAY` 실행 계약 대조

확장 판독 창·소급 버퍼 설정 SSOT는 [`configs/pipeline/workflows.yaml`](../../configs/pipeline/workflows.yaml#L75-L137), 인과 전처리 룩백(`lookback_window_size=20`)은 [`configs/pipeline/preprocessing.yaml`](../../configs/pipeline/preprocessing.yaml#L19-L21)이다.

| 구분 | 계층 | `RANGE` (`start_date ~ end_date`) | `TODAY` (`execution_date = T`) |
| :--- | :--- | :--- | :--- |
| **수집 구간** | **Bronze** | `START~END` `chunk_size` 분할 (`kis_overseas_index`·`kis_fx` `chunk_overlap_days: 14`) | `T` 기준 `lookback_fetch_days` (`crypto` 1·KIS 5·일간 거시/원자재 14·주간 30·월간 90·분기 180일) |
| **변환 필터** | **Silver** | `BronzeRunManifest(S, E)` 판독 · `start_ts <= trade_date <= end_ts` | `BronzeRunManifest(T)` 판독 · `trade_date <= target_ts` (리프레시 반영·미래 차단) |
| **확장 판독 창** | **Gold FS** | `eval_start - search_days ~ eval_end` (`lookback=210` · 기본 `max_search_days=330` · `macro=540`) | `T - search_days ~ T` (동일 `210 / 330 / 540`) |
| **확장 판독 창** | **Gold DM** | `eval_start - search_days ~ eval_end` (`lookback=90` · 기본 `180` · `macro=450` · `market` 하한 `target_retroactive_buffer_days=45`) | `T - search_days ~ T` (동일 `90 / 180 / 450` + `market` 하한 `45`일; 전처리 `lookback_window_size=20` 선행) |
| **출력 슬라이싱** | **Gold FS** | `trade_date in [S, E]` $\lor$ `available_at in (krx_cutoff(S-1d), krx_cutoff(E)]` | `trade_date == T` $\lor$ `available_at in (krx_cutoff(T-1d), krx_cutoff(T)]` (지연 발표 유실 차단) |
| **출력 슬라이싱** | **Gold DM** | `features`/`masks`: $T \in [S, E]$; `targets`: $S \le \text{target\_end\_date} \le E \land \text{is\_confirmed}=\text{True}$ | `features`/`masks`: 앵커 $T$(휴장 생략); `targets`: $\text{target\_end\_date} == T$ 과거 $T-20$행 과거 월 파티션 소급 Upsert |
| **쓰기 · 매니페스트** | **전 계층** | Bronze `{source}_{group}_{START}_{END}.jsonl.zst` · 월별 Upsert · `manifest_{START}_{END}.json` | Bronze `{source}_{group}_{YYYYMMDD}.jsonl.zst` · 월별 Upsert · `manifest.json` |

### 5.2 `TODAY` 누적 == `RANGE` 일괄 동치 조건 및 IIR 감쇠 꼬리 특성(`adx_14d`)

일간 `TODAY`($d = S, \dots, E$) 누적과 구간 `RANGE([S, E])` 일괄 실행의 동치성 불변식 4종 및 실측 한계는 다음과 같다.

1. **정적 스키마 불변성**: [`resolve_static_mart_schema`](../../core/src/builder/data_mart_builder.py#L99-L216)가 데이터 유무와 무관하게 8,930컬럼 고정, 스키마 드리프트(Schema Drift) 0건 보장
2. **Feature Store 가용 구간 분할 항등식**: 반개구간(Half-open Interval) 슬라이싱으로 일간 증분 합집합·백필 구간 완전 일치
   $$\bigcup_{d=S}^{E} \big(\text{krx\_cutoff}(d - 1\text{d}),\; \text{krx\_cutoff}(d)\big] = \big(\text{krx\_cutoff}(S - 1\text{d}),\; \text{krx\_cutoff}(E)\big]$$
3. **Data Mart As-Of · 인과 전처리 동치성**: 하한 클램프로 조기 공시 불일치 봉쇄, 매 평가일 직전 20거래일 인과 전처리(`skip_outlier_cols` 552컬럼 보호) 및 NumPy Fast-Path vs 1일 루프 최대 절대 오차 `0.0` 보장
4. **Target 소급 확정 분할 항등식**: 일별 만기 확정 합집합·백필 확정 집합 완전 일치 및 원 거래일 과거 월 파티션 PK `(trade_date, entity_id)` 멱등 Upsert
   $$\bigcup_{d=S}^{E} \big\{\, r \;\big|\; r.\text{target\_end\_date} = d \,\big\} = \big\{\, r \;\big|\; S \le r.\text{target\_end\_date} \le E \,\big\}$$
5. **실측 동치 범위 및 `adx_14d` 2중 IIR 감쇠 꼬리**:
   - **Data Mart 단독(260거래일 실배선)**: `features`·`masks` **0비트 완전 동치**, `targets` **2 최소 유효 자리 단위(Unit in the Last Place, ULP)** 이내 동치 실측([`gold_data_mart.md`](../decisions/gold_data_mart.md#L41-L45))
   - **Feature Store 종단(`adx_14d`)**: 유한 임펄스 응답(Finite Impulse Response, FIR, 최대 200거래일) 지표는 `max_search_days=330` 내 완전 일치하나, [`_compute_atr_and_adx`](../../core/src/feature/store/panel_features.py#L459-L491)의 `adx_14d`는 Wilder 지수가중이동평균(Exponentially Weighted Moving Average, EMA, $\alpha=1/14$) 2단 중첩 **2중 무한 임펄스 응답(Infinite Impulse Response, IIR)** 구조로 `TODAY` 330일 창 이동에 따른 초기 감쇠 꼬리로 260거래일 종단 실배선 기준 최대 $3.94 \times 10^{-5}$ 차이 발생
