# AssetMind

[![CI](https://github.com/junsu0302/AssetMind/actions/workflows/ci.yml/badge.svg)](https://github.com/junsu0302/AssetMind/actions/workflows/ci.yml)

> **20거래일 스윙 수익률 예측·3단계 거버넌스 자동 트레이딩 시스템과, 멀티소스 이벤트 기반 리스크·원인 진단 에이전트를 통합하는 정량 자산관리 프로젝트**

- **엔지니어링 허브:** [GitHub Discussions](https://github.com/junsu0302/AssetMind/discussions) *(Release · Sprint · Decision · Experiment · Troubleshooting)*

---

## 1. Overview & Current Status

AssetMind는 오프라인 예측 모델링에서 그치지 않고 **데이터 무결성 → 과적합 통제 → 3단계 거버넌스 의사결정 → 자동 모의투자 운영 및 사후 오차 진단**까지 닫힌 피드백 루프(Feedback Loop)를 구축하는 것을 목표로 합니다.

### Current Baseline (구현 완료 — `core/`)
- **메달리온(Medallion) ETL (Bronze→Silver):** 4개 기관(KIS·ECOS·FRED·Upbit) **354개 활성 시계열**(21 활성 소스) 수집·정규화 — Bronze 시장 격리 `JSONL+Zstd` → Silver 5대 도메인 롱 원장 `Parquet` · 이원 시점(Bi-temporal) `available_at`
- **Gold 피처 스토어(Feature Store) · 데이터 마트(Data Mart):** 시세 66·거시 13·교차 38 → `kospi_swing_20d` 마트 — 인과 전처리(Causal Preprocessing), `features` 8,928피처 · `targets` 소급 확정 타겟 · `masks` 경량 진단
- **AWS 경량 서버리스 배치 & 검증 (4계층 · 8 워크플로우):** EventBridge 3종 · Lambda `arm64` · S3 조건부 락 · 온라인 컬럼 프루닝(Column Pruning) 카탈로그, Pydantic v2 스키마 검증, 테스트 **401건 통과**(단위 372·통합 29)
- **피처 · 모델링 · XAI 검증:** 10단계 통계 피처 선별, 8종 ML/DL 벤치마크(Walk-Forward CV · 수축 샤프 비율(Deflated Sharpe Ratio, DSR) · Purged 블록 부트스트랩), 샤플리 가산 설명(SHapley Additive exPlanations, SHAP) 가산성 검증 및 방어형 거버넌스 오프라인 백테스트

### Target Expansion (진행 중 · 예정)
- **Release 1.0:** KOSPI 기준 확장형 코어 · 3단계 거버넌스(공격·일반·방어) · 자동 모의투자 봇 경량 배포
- **Release 2.0:** 소형 거대언어모델(Small Large Language Model, sLLM)+검색 증강 생성(Retrieval-Augmented Generation, RAG) 기반 일간 리스크·원인 진단 에이전트 및 SQL 사후 오차 대시보드
- **Release 3.0:** 다종목(개별 종목·ETF) 패널 확장 및 동적 국면 분류(DeepAE+스튜던트-t 은닉 마르코프 모델(Student-t Hidden Markov Model, t-HMM)) 기반 2계층 거버넌스 고도화

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Current["Current Core (Implemented)"]
        A["External APIs (KIS · ECOS · FRED · Upbit · 354 Series)"] --> B["EventBridge (3 Schedules) · AWS Lambda (arm64) · S3 Lock"]
        B --> B2["4-Layer Medallion ETL → AWS S3 (Bronze · Silver · Feature Store · Data Mart)"]
        B2 --> C["Feature · 8-Model ML/DL · SHAP · Offline Backtest"]
    end

    subgraph R1["Release 1.0 (In Progress)"]
        D["Inference & 3-Tier Governance (Aggressive · Normal · Defensive)"]
        E["1-Step Trading Bot (PAPER Default) & Ops DB Logs"]
        D --> E
    end

    subgraph R2["Release 2.0+ (Planned)"]
        F["Multi-Source Events (Macro · Flows · News · DART)"] --> G["sLLM + RAG Risk & Root-Cause Agent"]
        H["SQL Performance & Post-Hoc Error Dashboard"]
    end

    C --> D
    E --> G
    E --> H
    G -. "Defensive Override" .-> D
```

### Architecture & Design Docs

| 문서 | 구분 | 핵심 범위 |
| :--- | :---: | :--- |
| [`docs/architecture/data_pipeline.md`](docs/architecture/data_pipeline.md) | 전체 구조 | 데이터 파이프라인 구조 및 실행 인프라 — CLI · Lambda `arm64` · S3 조건부 락 · EventBridge 3스케줄 |
| [`docs/architecture/data_flow.md`](docs/architecture/data_flow.md) | 전체 구조 | 종단간 데이터 흐름 · S3 스키마·PK 매트릭스 · 이원 시점·시점 정합성(Point-in-Time, PIT) 선행 편향(Look-ahead Bias) 차단 |
| [`docs/architecture/bronze.md`](docs/architecture/bronze.md) | 계층 상세 | 4개 API 수집 · 인증 · 청크/오버랩 · 시장 격리 Zstd 번들 · 매니페스트 적재 |
| [`docs/architecture/silver.md`](docs/architecture/silver.md) | 계층 상세 | Bronze 게이트 · 단건 변환 · 5대 도메인 롱 원장 · 구조 품질 · Silver 카탈로그 |
| [`docs/architecture/gold.md`](docs/architecture/gold.md) | 계층 상세 | 피처 스토어 66/13/38 · 데이터 마트 `kospi_swing_20d` · 인과 전처리 고속 경로(Fast-Path) · 온라인 프루닝 카탈로그 |

- **의사결정 · 근본 원인 분석(Root Cause Analysis, RCA) 로그 (`docs/decisions/`):** [5대 도메인 아키텍처](docs/decisions/medallion_five_domain_architecture.md) · [이원 시점 무결성](docs/decisions/etl_pit_integrity.md) · [인과 전처리](docs/decisions/preprocess_causality.md) · [4대 API 확장·카탈로그](docs/decisions/four_api_data_enrichment.md) · [AWS 경량 배치](docs/decisions/aws_lightweight_batch.md) · [Gold 데이터 마트](docs/decisions/gold_data_mart.md)
- **운영 · 메타데이터 가이드:** [인프라 · CLI · AWS 배포 (`infra/README.md`)](infra/README.md) · [제3정규형(Third Normal Form, 3NF) 증권 마스터 · 심볼로지 (`data/metadata/README.md`)](data/metadata/README.md)

---

## 3. Tech Stack

| 영역 | 현재 적용 (`core/`) | 확장 예정 (`Release 1.0+`) |
| :--- | :--- | :--- |
| **Data & Storage** | Python 3.12, Pandas, PyArrow, Pydantic v2, Zstandard, AWS S3 / MinIO | 경량 운영 DB (SQLite / PostgreSQL) |
| **Modeling & XAI** | PyTorch, Scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, SciPy | Open-source sLLM, Hybrid DB/RAG *(Release 2.0)* |
| **Ops & Quality** | EventBridge Scheduler, AWS Lambda (`arm64`), AWS SSM, Docker, Poetry, pytest, Ruff, GitHub Actions CI | KIS 모의투자(VTS) 봇 *(Release 1.0)* |

---

## 4. Local Verification

```bash
poetry install --no-root --with model --no-interaction
poetry run ruff check core/src core/tests infra/prod/entrypoints
poetry run pytest core/tests -m "not slow" --cov=src --cov-report=term-missing
```

> 로컬 MinIO 기동, ETL CLI(`etl run`/`backfill`/`catalog`/`workflow`) 및 AWS 경량 배치(EventBridge + Lambda) 배포 절차는 [infra/README.md](infra/README.md)를 참고하세요.

---

## 5. Release & Sprint Roadmap

> 각 릴리즈·스프린트 착수 시 [GitHub Discussions](https://github.com/junsu0302/AssetMind/discussions)에 상세 계획과 실행 로그를 등록하고, 아래 표에 검증된 링크를 순차 연결합니다.

### [Release v1.0](https://github.com/junsu0302/AssetMind/discussions/1) — KOSPI 확장형 코어 · 3단계 거버넌스 · 자동 모의투자 봇 *(진행 중 · 2026.12.09 ~ 2027.01.17)*

| Sprint | 핵심 목표 | 상태 | Log |
| :--- | :--- | :---: | :---: |
| **Sprint 1** | 1인 체제 루트·의존성 정비, ETL·전처리 시점 정렬·무결성 강화, 4개 API 수집기 확장·누락 지표 보강, Airflow·미사용 DB 제거 및 AWS 경량 배치(EventBridge + Lambda · S3 · D-12) | 진행 중 | [Sprint 1](https://github.com/junsu0302/AssetMind/discussions/2) |
| **Sprint 2** | 18종 데이터셋·호라이즌 모듈화, 파생 피처 정비 및 추론 파이프라인 신설, 모델 과적합 검증(DSR·Purged 부트스트랩) 고도화 | 예정 | - |
| **Sprint 3** | 3단계 거버넌스(공격·일반·방어(최대 낙폭(Maximum Drawdown, MDD))), 1-Step 트레이딩 시스템, 모의/실투자 전환형 봇 배포 및 DB 로깅 | 예정 | - |

### Upcoming Releases

- **Release v2.0 (Sprint 4 ~ 7):** KOSPI·시장 기준 멀티소스(거시 일정·수급·뉴스) sLLM+RAG 리스크·원인 진단 에이전트, 사건 연구(Event Study) · 절제 실험(Ablation Study), 실측 모의투자 기반 SQL 성과·오차 진단 대시보드
- **Release v3.0 (Sprint 8 ~ 10):** 개별 종목·ETF 패널 포맷 확장, FinSight 동적 국면 분류(DeepAE+t-HMM) 기반 2계층 거버넌스 통합, 에이전트 종목 요인 분해·DART 개별 공시 확장
- **Release v4.0+ (Future):** 다종목 포트폴리오 비중 최적화, 장기 검증 후 실투자(`LIVE`) 전환 및 종합 자산관리 확장

---

## 6. Engineering Documentation Workflow

코드 변경의 근거와 검증 결과를 투명하게 추적하기 위해 아래 흐름으로 문서를 운영합니다.

1. **릴리즈 · 스프린트 등록:** 착수 시 `[Release]` 및 `[Sprint]` Discussion을 등록해 목표와 완료 조건(DoD)을 고정합니다.
2. **이슈 기반 개발 및 핵심 근거 선별 기록:** 기능(`Task`) 또는 장애(`Incident`) 이슈 단위로 개발하되, 구조적 트레이드오프는 **`[Decision]`(아키텍처 의사결정 기록(Architecture Decision Record, ADR))**, 정량 성능·가설 검증은 **`[Experiment]`**, 장애·누수 해결은 **`[Troubleshooting]`(RCA)**로 선별 기록합니다.
3. **PR 종합 및 로드맵 연동:** PR 본문에 관련 Discussion 링크와 검증 내역을 종합하고, 병합된 PR 링크를 해당 `[Sprint]` Discussion 댓글과 본 `README.md` 로드맵 표에 연결합니다.
