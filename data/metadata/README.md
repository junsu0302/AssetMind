[← AssetMind README](../../README.md) · [전체 파이프라인](../../docs/architecture/data_pipeline.md) · [데이터 흐름](../../docs/architecture/data_flow.md) · [Bronze](../../docs/architecture/bronze.md) · [Silver](../../docs/architecture/silver.md) · [Gold](../../docs/architecture/gold.md)

# AssetMind 메타데이터 · 증권 마스터 및 카탈로그 가이드 (`data/metadata/`)

> **한 줄 요약**: AssetMind는 **정적 선언 메타데이터(Git: `data/metadata/*.csv` + `configs/pipeline/*.yaml`)**와 **동적 운영 카탈로그(S3: `_manifests/` · `_catalog/`)** 2계층으로 단일 진실 공급원(Single Source of Truth, SSOT)을 분리해, 메타데이터만으로 4계층 메달리온(Medallion) 파이프라인 전체의 자산·스키마·적재 현황을 파악할 수 있게 구성한다.

---

## 1. 4계층 메타데이터 · 동적 카탈로그 조회 지도

정적 CSV는 **순수 금융 도메인 마스터(제3정규형(Third Normal Form, 3NF))**와 **벤더 심볼 매핑**만 담당하며, 각 계층의 실제 적재 컬럼·행 수·결측률·확정 타겟일은 파이프라인 실행 후 S3 동적 카탈로그·매니페스트로 자동 발행한다([`catalog.py`](../../core/src/pipeline/controls/catalog.py#L357-L493)).

| 계층 | 정적 정의 (Git SSOT) | 동적 카탈로그 · 증적 (S3 자동 발행) | 확인 가능한 핵심 정보 |
| :--- | :--- | :--- | :--- |
| **Bronze** (원천 수집) | `vendor_symbols.csv` · [`sources/*.yaml`](../../configs/pipeline/sources/macro.yaml) · [`workflows.yaml`](../../configs/pipeline/workflows.yaml) | `bronze/api_raw/_manifests/workflow={wf}/date={YYYYMMDD}/manifest.json` | 3개 시장 그룹(`asia`/`global`/`crypto`) 354종 작업 상태(`SUCCESS`/`EMPTY_MARKET`/`FAILED`), 레코드 수, 소스 번들 S3 키 |
| **Silver** (5대 도메인 원장) | `data/metadata/*.csv` · [`schemas.yaml`](../../configs/pipeline/schemas.yaml) | `silver/_catalog/tables.json` · `silver/_catalog/series.csv` (380행 × 20컬럼) | 5대 도메인 테이블 스키마·행 수·품질 불량 건수 + 전 시계열의 정적 메타·적재 기간·결측률(`null_rate`)·고아 지표 통합 뷰 |
| **Gold Feature Store** (보편 피처) | [`indicators.yaml`](../../configs/pipeline/indicators.yaml) · [`panel_features.py`](../../core/src/feature/store/panel_features.py#L22-L142) | `gold/feature_store/_catalog/catalog.json` | 6대 테이블 스키마·컬럼 역할(`column_roles`: 시세 66 · 거시 13)·엔티티 수·교차 도메인 피처 **38종** 명세 |
| **Gold Data Mart** (`kospi_swing_20d`) | [`workflows.yaml`](../../configs/pipeline/workflows.yaml#L98-L137) · [`preprocessing.yaml`](../../configs/pipeline/preprocessing.yaml) | `gold/data_mart/kospi_swing_20d/_catalog/catalog.json` | `features`(8,930컬럼) · `targets`(7컬럼, `latest_confirmed_target_date`·`max_target_end_date`) · `masks`(9컬럼, 평균 결측률·장기 결측) |

- **동적 카탈로그 갱신 명령**: `python -m src.cli etl catalog --layer all` (또는 일배치 `etl run ... --publish-catalog` 시 후행 자동 발행, 상세 운영은 [`infra/README.md`](../../infra/README.md) 참조).

---

## 2. 순수 금융 도메인 마스터 CSV 스키마 (`data/metadata/`)

순수 마스터 CSV는 ETL 운영 컬럼(`job_id`, `provider`, `schedule_group`)을 배제하고 `name`과 `status`(`ACTIVE` / `DELISTED` / `INACTIVE`)를 통일 적용한다. `equities/*` · `futures.csv` · `options.csv`처럼 대규모 거래소 티커 유니버스는 `vendor_symbols.csv`에 중복 나열하지 않고 `exchanges.csv` 조인으로 직접 수집한다.

### 2.1 현행 활성 마스터 6종 및 확장 예약 3종 요약

| 파일 | 규모 (실측) | PK / 주요 FK | 핵심 컬럼 구성 (PostgreSQL 호환 3NF) | 비고 |
| :--- | :---: | :--- | :--- | :--- |
| [`exchanges.csv`](./exchanges.csv) | 5컬럼 · **11건** | `PK: exchange` | `exchange`, `kis_excd`(NULL 허용: `NYS`/`NAS`/`AMS`), `country`(ISO-2), `currency`(ISO-3), `timezone`(IANA) | `KRX`, `KOSDAQ`, `KFE`, `UPBIT`, `NYSE`, `NASDAQ`, `AMEX`, `CME`, `ICE_US`, `ICE_EU`, `LME` |
| [`indices.csv`](./indices.csv) | 7컬럼 · **140건** | `PK: symbol` | `symbol`, `name`, `country`(`EU` 포함), `currency`, `timezone`, `region_group`(11개 권역), `status` | `ACTIVE` **137** / `INACTIVE` **3** (국내·해외 지수 및 미국 ETF 포함) |
| [`fx.csv`](./fx.csv) | 5컬럼 · **18건** | `PK: symbol` | `symbol`, `base_currency`(ISO-3), `quote_currency`(ISO-3), `name`, `status` | `ACTIVE` **18**; 국제 표준 호가(`EUR/USD`, `USD/KRW`) 기준 *(KIS `FX@INR`↔`FX@IDR` 서버 역전은 `vendor_symbols.csv` 교차 매핑으로 교정)* |
| [`crypto.csv`](./crypto.csv) | 6컬럼 · **7건** | `PK: symbol` · `FK: exchange` | `symbol`(`{BASE}-{QUOTE}`), `exchange`(`UPBIT`), `base_currency`, `quote_currency`(`KRW`/`USDT`), `name`, `status` | `ACTIVE` **7** (업비트 원화 6 + `USDT-BTC` 1) |
| [`commodities.csv`](./commodities.csv) | 6컬럼 · **25건** | `PK: symbol` · `FK: exchange` | `symbol`, `exchange`(`AMEX`/`CME`/`ICE_EU`/`ICE_US`/`LME`), `name`, `category`(`ENERGY`/`METALS`/`AGRICULTURE`), `is_continuous`, `status` | `ACTIVE` **25** (현물·근월물·미국 원자재 ETF) |
| [`macro.csv`](./macro.csv) | 8컬럼 · **181건** | `PK: series_id` | `series_id`, `agency`(11기관: `FRED` 68 · `BOK` 56 · `IMF` 19 · `KOSTAT` 11 · `KRX` 10 등), `name`, `country`(`EU`/`GL` 포함), `frequency`, `units`, `seasonal_adjustment`(`NSA` 135/`SA` 39/`SAAR` 7), `status` | `ACTIVE` **181**; 실측 주기 `D` 55 · `W` 9 · `M` 108 · `Q` 9(반기 `S`·연간 `A` 확장 호환). KIS 국내 수급 6건·IMF 월간 원자재 16건 포함; ECOS는 3NF 유지를 위해 `stat_code/item_code` 단일 컬럼 보관 |
| `equities/{kospi200,kosdaq150,sp500}.csv` | 7컬럼 · **예약(0건)** | `FK: exchange` | `ticker`, `exchange`, `name`, `isin`, `sector`, `as_of_date`, `status` | 개별주식 확장 예약(한국 6자리 코드 선행 `0` 보존 위해 `dtype={"ticker": "string"}` 필수) |
| [`futures.csv`](./futures.csv) · [`options.csv`](./options.csv) | 9 / 10컬럼 · **예약(0건)** | `FK: exchange` | 공통 5(`ticker`, `exchange`, `name`, `underlying_ticker`, `status`) + 선물 4(`contract_size`, `tick_size`, `expiration_date`, `settlement_method`) / 옵션 5(`option_type`, `strike_price`, `expiration_date`, `exercise_style`, `contract_size`) | 파생상품 확장 예약 (`configs/pipeline/sources/derivatives.yaml` `enabled: false`) |

---

## 3. 벤더 심볼로지 및 수집 매핑 ([`vendor_symbols.csv`](./vendor_symbols.csv) — 10컬럼 · 380행)

외부 API 고유 심볼(`M0402`, `00001`, `FX@KRW`, `722Y001/0101000`)과 파이프라인 수집 식별자를 전담 관리한다. KIS 국내 지수 코드(`00001`, `00503` 등)의 선행 `0` 유실을 막기 위해 `vendor_symbol`은 반드시 문자열(`dtype=str`)로 로드한다.

- **현행 활성 규모 (실측)**: 총 **380행** 중 `is_active=true` **377행**(`false` 3행), [`sources/*.yaml`](../../configs/pipeline/sources/commodity.yaml)의 `enabled: true` 소스(21/29개) 교차 적용 시 **실제 수집 활성 354건**(`kis_commodity` 소스 비활성 23건 제외).
  - **그룹별**: `asia` **182**(`KIS` 91 · `ECOS` 91) · `global` **165**(`FRED` 87 · `KIS` 78) · `crypto` **7**(`UPBIT` 7)
  - **도메인별**: `macro` **181** · `market` **155** · `commodity` **11** · `crypto` **7** | **등급별**: `core` **126** · `aux` **228**

| 컬럼명 | 타입 (3NF) | 필수 | 설명 (4계층 역할 포함) | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `job_id` | `VARCHAR(64)` | `PK` | 표준 수집 작업 ID — **Bronze** 엔벨로프 키 · **Silver / Feature Store** 행 PK 값 · **Data Mart** 와이드 컬럼 접두사(`{job_id}__{metric}`) | `kis_kospi_daily`, `ecos_bok_base_rate_daily` |
| `asset_class` | `VARCHAR(16)` | `NOT NULL` | Silver/Gold 라우팅 도메인 (`macro`, `market`, `commodity`, `crypto`, `equity`, `derivatives`) | `market`, `macro` |
| `canonical_key` | `VARCHAR(64)` | `NOT NULL` | 순수 마스터 CSV의 PK 참조값 (`symbol` 또는 `series_id`) | `KOSPI`, `WTI`, `722Y001/0101000` |
| `provider` | `VARCHAR(16)` | `NOT NULL` | 외부 API 공급자 (`KIS`, `FRED`, `ECOS`, `UPBIT`) | `KIS`, `FRED` |
| `source_id` | `VARCHAR(64)` | `NOT NULL` | `configs/pipeline/sources/*.yaml` 엔드포인트 ID (`enabled: true` 21개 활성) | `kis_domestic_index`, `ecos_daily` |
| `vendor_symbol` | `VARCHAR(64)` | `NOT NULL` | 공급자 API 실제 요청 심볼/시계열 ID (문자열 로드 필수) | `00001`, `FX@KRW`, `722Y001/0101000` |
| `schedule_group` | `VARCHAR(16)` | `NOT NULL` | EventBridge 일간 배치 시장 그룹 및 Bronze/Silver 물리 파일 격리 키 (`asia`, `global`, `crypto`) | `asia`, `global`, `crypto` |
| `is_active` | `BOOLEAN` | `NOT NULL` | 심볼 단위 수집 활성화 여부 (최종 활성 여부는 소속 `source_id`의 `enabled`와 AND 결합) | `true` |
| `release_lag_days` | `INTEGER` | `NULL` | 지표별 공식 발표 지연 일수 오버라이드 — 이원 시점(Bi-temporal) `available_at` 산출 기준(공백 시 소스 기본값) | `0`, `14`, `60` |
| `tier` | `VARCHAR(8)` | `NOT NULL` | 핵심/보조 지표 구분 (`core`, `aux`) — Data Mart 벤치마크 상대 강도(`rel_kospi__*`, `core` 45종) 선별 기준 | `core`, `aux` |

---

## 4. 운영 규약 및 향후 백엔드 운영 DB(PostgreSQL 3NF) 연동 규격

### 4.1 데이터 품질 및 실행 규약

- **전수 카탈로그 원칙**: 별도 `*_sample.csv`를 두지 않으며, 부분 점검·디버깅은 통합 ETL CLI(`python -m src.cli etl run --dry-run` · `etl workflow`) 또는 `load_config(overrides=...)`로 수행한다.
- **이원 시점 및 발표 시차(Release Lag)**: `macro.csv`의 비일간(`W`/`M`/`Q`) 지표는 관측 기간 종료일과 실제 발표일이 다르므로 `release_lag_days` 기반 `available_at`과 KRX `16:00 KST` 컷오프로 선행 편향(Look-ahead Bias)을 차단한다([데이터 흐름](../../docs/architecture/data_flow.md)).
- **생존 편향(Survivorship Bias)**: 향후 개별 주식(`equities/*.csv`) 확장 시 상장폐지(`DELISTED`) 종목 누락 여부를 백테스트 실험 리포트에 명시한다.

### 4.2 향후 백엔드 운영 DB 연동 규격 (`Release 1.0+` 호환)

현행 ETL 파이프라인(`core/`)은 상시 DB 없이 **CSV 마스터 + S3/Parquet + S3 매니페스트(`_manifests/`)**로 무상태 운영한다. 향후 `Release 1.0+` 백엔드·모의투자 봇 운영 DB(PostgreSQL) 도입 시 `data/metadata/*.csv`는 아래 3NF 테이블로 1:1 `COPY`/UPSERT 적재할 수 있도록 스키마 호환성을 유지한다.

1. **`exchanges`** (`exchange` PK) — 거래소 참조 테이블 (`exchanges.csv`)
2. **`instrument`** (`instrument_id` 대리키 PK, `UNIQUE(asset_class, symbol)`, `exchange` FK) — 거래 상품 공통 Supertype
3. **Subtype 1:1 확장 테이블**: `instrument_index`, `instrument_fx`, `instrument_crypto`, `instrument_commodity`, `instrument_equity`(+ `index_constituents`), `instrument_future`, `instrument_option`
4. **`macro`** (`series_id` PK) — 비거래 거시경제 통계 마스터 (`macro.csv`)
5. **`instrument_symbology`** (`job_id` PK) — 벤더 심볼·수집 매핑 테이블 (`vendor_symbols.csv`, ETL·어드민 연동 전용)
