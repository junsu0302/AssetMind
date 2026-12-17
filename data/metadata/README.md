# 다중 자산군 증권 마스터 및 벤더 심볼로지 (`data/metadata/`)

백엔드 서비스(PostgreSQL 3NF 증권 마스터)와 데이터 파이프라인(수집·정제 ETL) 간의 경계를 명확히 분리하기 위해 **순수 금융 도메인 마스터 CSV**와 **벤더 심볼·수집 매핑(`vendor_symbols.csv`)**을 2계층으로 관리하는 단일 진실 공급원(SSOT) 디렉토리입니다.

- **순수 금융 마스터 CSV** (`exchanges`, `indices`, `fx`, `crypto`, `commodities`, `macro`, `equities/*`, `futures`, `options`):
  - ETL 운영 컬럼(`job_id`, `provider`, `schedule_group`)을 배제하고, 모든 자산 파일에 `name`과 `status`(`ACTIVE` / `DELISTED` / `INACTIVE`)를 통일 적용합니다.
  - 백엔드 서버 개발자가 PostgreSQL 3NF 테이블(`exchanges`, `instrument`, `instrument_*`, `macro`)로 1:1 `COPY`/UPSERT 적재할 수 있습니다.
- **벤더 심볼로지 (`vendor_symbols.csv`)**:
  - 외부 벤더 고유 코드(`M0402`, `FX@KRW`, `00001`, `722Y001/0101000`)와 파이프라인 수집 식별자(`job_id`, `source_id`, `schedule_group`, `is_active`)만 전담 관리합니다.
  - `equities/*`, `futures.csv`, `options.csv`처럼 거래소 표준 티커 기반의 대규모 유니버스는 중복 복제를 피하기 위해 `vendor_symbols.csv`에 나열하지 않고 `exchanges.csv` 조인 규칙으로 직접 수집합니다.

---

## 1. 순수 금융 도메인 마스터 스키마

### 1.1 `exchanges.csv` (거래소 참조 마스터 — 5컬럼, 11건)
| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `exchange` | `VARCHAR(16)` | `PK` | 직관적 거래소 코드 | `KRX`, `KOSDAQ`, `KFE`, `UPBIT`, `NYSE`, `NASDAQ`, `AMEX`, `CME`, `ICE_US`, `ICE_EU`, `LME` |
| `kis_excd` | `VARCHAR(8)` | `NULL` | KIS 해외주식 API 전용 3자리 거래소 코드 | `NYS`, `NAS`, `AMS` |
| `country` | `CHAR(2)` | `NOT NULL` | ISO 3166-1 국가 코드 | `KR`, `US`, `GB` |
| `currency` | `CHAR(3)` | `NOT NULL` | ISO 4217 통화 코드 | `KRW`, `USD` |
| `timezone` | `VARCHAR(32)` | `NOT NULL` | IANA 타임존 | `Asia/Seoul`, `America/New_York`, `America/Chicago`, `Europe/London` |

### 1.2 `indices.csv` (국내·해외 주가지수 및 미국 ETF 마스터 — 7컬럼, 140건)
| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `symbol` | `VARCHAR(64)` | `PK` | 표준 내부 지수 심볼 | `KOSPI`, `SPX`, `DJI`, `JAPAN_NIKKEI225` |
| `name` | `VARCHAR(128)` | `NOT NULL` | 지수명 | `코스피 종합 지수`, `S&P500` |
| `country` | `CHAR(2)` | `NOT NULL` | ISO 국가/지역 코드 (`EU` 포함) | `KR`, `US`, `JP`, `EU` |
| `currency` | `CHAR(3)` | `NOT NULL` | ISO 4217 표시 통화 | `KRW`, `USD`, `EUR` |
| `timezone` | `VARCHAR(32)` | `NOT NULL` | IANA 시장 타임존 | `Asia/Seoul`, `America/New_York` |
| `region_group` | `VARCHAR(32)` | `NOT NULL` | 지수·ETF 권역 그룹 | `kospi`, `kosdaq`, `us_sp500`, `us_nasdaq`, `us_dow`, `us_sector`, `us_vol`, `us_etf`, `asia`, `europe`, `americas` |
| `status` | `VARCHAR(16)` | `NOT NULL` | 활성 상태 (`ACTIVE`, `INACTIVE`) | `ACTIVE` |

### 1.3 `fx.csv` (외환 환율 마스터 — 5컬럼, 18건)
> 주의: `base_currency`/`quote_currency`는 국제 외환시장 표준 호가 관행(`EUR/USD`, `USD/KRW`) 기준입니다. KIS 실측(`2026-12-17`) 결과 `FX@INR`이 `"루피아/달러"`(`USDIDR`, `18408.75`), `FX@IDR`이 `"루피/달러"`(`USDINR`, `92.136`)로 서버 응답이 뒤바뀌어 있어 `vendor_symbols.csv`에서 `vendor_symbol`을 교차 매핑해 교정했습니다.

| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `symbol` | `VARCHAR(16)` | `PK` | 표준 통화쌍 심볼 | `USDKRW`, `EURUSD`, `USDJPY` |
| `base_currency` | `CHAR(3)` | `NOT NULL` | 기준 통화 (ISO 4217) | `USD`, `EUR`, `GBP` |
| `quote_currency` | `CHAR(3)` | `NOT NULL` | 상대 통화 (ISO 4217) | `KRW`, `USD`, `JPY` |
| `name` | `VARCHAR(128)` | `NOT NULL` | 환율명 | `원/달러 환율` |
| `status` | `VARCHAR(16)` | `NOT NULL` | 활성 상태 | `ACTIVE` |

### 1.4 `crypto.csv` (가상자산 마스터 — 6컬럼, 7건)
| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `symbol` | `VARCHAR(32)` | `PK` | 표준 마켓 심볼 (`{BASE}-{QUOTE}`) | `BTC-KRW`, `ETH-KRW` |
| `exchange` | `VARCHAR(16)` | `NOT NULL` | `exchanges.exchange` FK | `UPBIT` |
| `base_currency` | `VARCHAR(16)` | `NOT NULL` | 기초 가상자산 | `BTC`, `ETH`, `SOL` |
| `quote_currency` | `VARCHAR(16)` | `NOT NULL` | 결제 통화 (`KRW`, `USDT` 등 4자 스테이블코인 포함) | `KRW`, `USDT` |
| `name` | `VARCHAR(128)` | `NOT NULL` | 자산명 | `비트코인(BTC) 원화 마켓` |
| `status` | `VARCHAR(16)` | `NOT NULL` | 활성 상태 | `ACTIVE` |

### 1.5 `commodities.csv` (원자재 마스터 — 6컬럼, 25건)
| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `symbol` | `VARCHAR(32)` | `PK` | 표준 원자재 심볼 | `WTI`, `BRENT`, `GOLD`, `COPPER` |
| `exchange` | `VARCHAR(16)` | `NOT NULL` | `exchanges.exchange` FK | `CME`, `ICE_US`, `ICE_EU`, `LME` |
| `name` | `VARCHAR(128)` | `NOT NULL` | 원자재명 | `WTI 원유 뉴욕 근월물` |
| `category` | `VARCHAR(32)` | `NOT NULL` | 대분류 (`ENERGY`, `METALS`, `AGRICULTURE`) | `ENERGY` |
| `is_continuous` | `BOOLEAN` | `NOT NULL` | 연속 근월물 여부 | `true` |
| `status` | `VARCHAR(16)` | `NOT NULL` | 활성 상태 | `ACTIVE` |

### 1.6 `macro.csv` (거시경제 시계열 마스터 — 8컬럼, 181건, 3NF 정규화)
> 주가지수는 시장 가격(OHLCV) 데이터이므로 `indices.csv`에서 관리합니다. 음수 허용이 필요한 KIS 국내 투자자별 일별 순매수(6건)와 FRED IMF 월간 원자재(16건)도 `macro` 도메인에서 함께 관리합니다. ECOS 통계표/항목 코드는 3NF 유지를 위해 `series_id`(`722Y001/0101000` 또는 다중 세그먼트 `141Y004/1A0000/X00/0950`) 단일 컬럼으로 보관하며, `ECOSExtractor`가 API 호출 시 `/` 기준으로 분리합니다.

| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `series_id` | `VARCHAR(64)` | `PK` | 발표 기관 고유 시계열 ID | `DGS10`, `722Y001/0101000` |
| `agency` | `VARCHAR(16)` | `NOT NULL` | 통계 발표 기관 | `FRED`, `BOK` |
| `name` | `VARCHAR(255)` | `NOT NULL` | 지표명 | `미국 국채 금리 10년물`, `한국은행 기준금리` |
| `country` | `CHAR(2)` | `NOT NULL` | 대상 국가/권역 (`EU`, 글로벌 IMF 원자재용 `GL` 포함) | `US`, `KR`, `EU`, `GL` |
| `frequency` | `VARCHAR(8)` | `NOT NULL` | 발표 주기 (`D`, `W`, `M`, `Q`, `A`) | `D`, `M` |
| `units` | `VARCHAR(64)` | `NOT NULL` | 측정 단위 | `Percent`, `Index` |
| `seasonal_adjustment` | `VARCHAR(16)` | `NULL` | 계절 조정 (`SA`, `NSA`, `SAAR`) | `NSA`, `SA` |
| `status` | `VARCHAR(16)` | `NOT NULL` | 활성 상태 | `ACTIVE` |

### 1.7 `equities/{kospi200,kosdaq150,sp500}.csv` (개별 주식 유니버스 — 7컬럼)
> 주의: 한국 6자리 종목코드 선행 `0` 유실 방지를 위해 반드시 `dtype={"ticker": "string"}`으로 로드합니다.

| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `ticker` | `VARCHAR(16)` | `NOT NULL` | 거래소 표준 티커/단축코드 | `005930`, `AAPL`, `BRK.B` |
| `exchange` | `VARCHAR(16)` | `NOT NULL` | `exchanges.exchange` FK | `KRX`, `KOSDAQ`, `NASDAQ`, `NYSE` |
| `name` | `VARCHAR(128)` | `NOT NULL` | 종목명 | `삼성전자`, `Apple Inc.` |
| `isin` | `CHAR(12)` | `NULL` | ISO 6166 국제증권식별번호 | `KR7005930003` |
| `sector` | `VARCHAR(64)` | `NULL` | 업종 / GICS 섹터 | `Information Technology` |
| `as_of_date` | `DATE` | `NOT NULL` | 지수 구성종목 스냅샷 기준일 | `2026-11-28` |
| `status` | `VARCHAR(16)` | `NOT NULL` | 상장 상태 (`ACTIVE`, `DELISTED`) | `ACTIVE` |

### 1.8 `futures.csv` (선물 마스터 — 9컬럼) · `options.csv` (옵션 마스터 — 10컬럼)
- `futures.csv`: `ticker`, `exchange`, `name`, `underlying_ticker`, `contract_size`, `tick_size`, `expiration_date`, `settlement_method`, `status`
- `options.csv`: `ticker`, `exchange`, `name`, `underlying_ticker`, `option_type`, `strike_price`, `expiration_date`, `exercise_style`, `contract_size`, `status`

---

## 2. 벤더 심볼로지 및 수집 매핑 (`vendor_symbols.csv` — 10컬럼, 380건 · 활성 354건)

> 주의: KIS 국내 지수 코드(`00001`, `00503` 등)의 선행 `0` 보존을 위해 `vendor_symbol`은 반드시 문자열(`dtype=str`)로 로드해야 합니다.

| 컬럼명 | PostgreSQL 타입 | 필수 | 설명 | 예시 |
| :--- | :--- | :---: | :--- | :--- |
| `job_id` | `VARCHAR(64)` | `PK` | 파이프라인 표준 수집 작업 ID (Bronze 키·Silver 컬럼 접두사) | `kis_commodity_wti_daily`, `ecos_bok_base_rate_daily` |
| `asset_class` | `VARCHAR(16)` | `NOT NULL` | 표준 자산군 (`macro`, `market`, `commodity`, `crypto`, `equity`, `derivatives`) | `commodity` |
| `canonical_key` | `VARCHAR(64)` | `NOT NULL` | 각 순수 마스터 CSV의 PK 참조값 (`symbol` 또는 `series_id`) | `WTI`, `KOSPI`, `722Y001/0101000` |
| `provider` | `VARCHAR(16)` | `NOT NULL` | 외부 API 공급자 (`KIS`, `FRED`, `ECOS`, `UPBIT`) | `KIS` |
| `source_id` | `VARCHAR(64)` | `NOT NULL` | `configs/pipeline/sources/*.yaml`의 엔드포인트 ID | `kis_commodity`, `ecos_daily` |
| `vendor_symbol` | `VARCHAR(64)` | `NOT NULL` | 공급자 API 실제 요청 심볼/시계열 ID | `M0402`, `00001`, `FX@KRW`, `722Y001/0101000` |
| `schedule_group` | `VARCHAR(16)` | `NOT NULL` | Airflow 일일 배치 스케줄 그룹 (`asia`, `global`, `crypto`) | `asia`, `global`, `crypto` |
| `is_active` | `BOOLEAN` | `NOT NULL` | 수집 활성화 여부 | `true` |
| `release_lag_days` | `INTEGER` | `NULL` | 지표별 공식 발표 지연 일수 오버라이드 (공백 시 소스 기본값 폴백) | `1`, `18`, `60` |
| `tier` | `VARCHAR(8)` | `NOT NULL` | 핵심/보조 지표 구분 (`core`, `aux`) | `core`, `aux` |

---

## 3. PostgreSQL 3NF 연동 구조 (백엔드 서비스 공용)

1. **`exchanges`** (`exchange` PK) — 거래소 참조 테이블
2. **`instrument`** (`instrument_id` 대리키 PK, `asset_class`, `symbol`, `exchange` FK, `name`, `status`, `UNIQUE(asset_class, symbol)`) — 거래 상품 공통 Supertype
3. **Subtype 1:1 확장 테이블**: `instrument_index`, `instrument_fx`, `instrument_crypto`, `instrument_commodity`, `instrument_equity` (+ `index_constituents`), `instrument_future`, `instrument_option`
4. **`macro`** (`series_id` PK) — 비거래 거시경제 통계 마스터
5. **`instrument_symbology`** (`job_id` PK, `provider`, `vendor_symbol`, `canonical_key`, `source_id`, `schedule_group`, `is_active`, `release_lag_days`, `tier`) — `vendor_symbols.csv` 1:1 적재 테이블 (ETL 전용)
6. **`ingestion_watermarks`** (`(target_type, target_id, timeframe)` PK) — Airflow Daily/Backfill 수집 상태 테이블

---

## 4. 운영 및 데이터 품질 주의사항

- **전수조사 원칙**: 별도 `*_sample.csv`는 두지 않으며, Backfill 부분 디버깅은 Airflow `dag_run.conf` 또는 `load_config(overrides=...)`로 주입합니다.
- **생존 편향(Survivorship Bias)**: 개별 주식 스냅샷 백테스트 시 `status='DELISTED'` 종목 누락 전제를 실험 리포트에 명시해야 합니다.
- **발표 시차(Release Lag)**: `macro.csv`의 월/분기 지표는 관측 기준일과 실제 발표일이 다르므로 학습 피처 결합 시 미래 정보 누수(Look-Ahead Bias)를 방지해야 합니다.
