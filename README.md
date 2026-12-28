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
- **피처 · 모델링 · XAI 검증:** 10단계 통계 피처 선별, 8종 ML/DL 과적합 검증 · 5대 실패 폐쇄(Fail-Closed) 게이트 · 디리클레(Dirichlet) 앙상블, SHAP 감사 및 오프라인 백테스트

### Target Expansion (진행 중 · 예정)
- **Release 1.0:** KOSPI 기준 확장형 코어 · 3단계 거버넌스(공격·일반·방어) · 자동 모의투자 봇 경량 배포
- **Release 2.0:** 소형 거대언어모델(Small Large Language Model, sLLM)+검색 증강 생성(Retrieval-Augmented Generation, RAG) 기반 일간 리스크·원인 진단 에이전트 및 SQL 사후 오차 대시보드
- **Release 3.0:** 다종목(개별 종목·ETF) 패널 확장 및 동적 국면 분류(DeepAE+스튜던트-t 은닉 마르코프 모델(Student-t Hidden Markov Model, t-HMM)) 기반 2계층 거버넌스 고도화

---

## 2. System Architecture

전체 시스템의 논리적 데이터·모델링·운영 흐름입니다. 실선(`→`)은 현재 구현 완료(`core/`) 경로, 점선(`⇢`)은 향후 확장 예정(`Release 1.0+`) 피드백 루프를 나타냅니다.

```mermaid
flowchart TB
    subgraph ControlPlane["제어 · 설정 · 메타데이터 SSOT"]
        direction LR
        CP_CFG["선언적 YAML · Pydantic v2 교차 검증 (configs)"] ~~~ CP_META["3NF 증권 마스터 · 354 활성 심볼로지 (metadata)"] ~~~ CP_PKG["Poetry 2그룹 · PEP 562 경량 ETL/ML 격리"]
    end
    subgraph DataLayer["데이터 · 서버리스 ETL (구현)"]
        direction LR
        A_API["4대 금융 API (KIS · ECOS · FRED · Upbit)"] --> A_BATCH["EventBridge (3스케줄) · Lambda (arm64) · S3 조건부 락"] --> B_ETL["4계층 Medallion ETL (Bronze → Silver PIT → Gold FS · Data Mart)"] --> B_S3[("AWS S3 3버킷 · 매니페스트 · 프루닝 카탈로그")]
    end
    subgraph ModelingLayer["모델링 · 과적합 통제 (구현)"]
        direction LR
        C_SPLIT["피처 선별 · Purged Gap (T+20) · 5-Fold Inner Val"] --> C_HPO["8종 ML/DL HPO · OverfitValidator (PBO · DSR · OOB) · Auto-Retry"] --> C_GATE["홀드아웃 1회 · 5대 Fail-Closed 게이트 · 베타 중립 HAC"] --> C_ENS["적격 풀 2종 이상 · 디리클레 앙상블 · DM/HAC · Ablation"]
    end
    subgraph OpsLayer["설명 · MLOps · 인계 (구현)"]
        direction LR
        D_XAI["6경로 SHAP · 가산성 검정 · 5국면/변곡점 감사"] --> D_MLF[("MLflowTracker · 모델 레지스트리")] --> D_ART[("artifacts 4영역 · 적격 풀 · strategy_handoff")]
    end
    subgraph FutureLayer["트레이딩 · 진단 루프 (예정)"]
        direction LR
        E_BOT["3단계 거버넌스 (공격·일반·방어) · 모의투자 봇 · 운영 DB (R1.0)"] -.->|성과 · 오차 로그| E_AGENT["멀티소스 sLLM+RAG 진단 에이전트 · SQL 대시보드 (R2.0+)"]
        E_AGENT -.->|방어 국면 오버라이드| E_BOT
    end

    ControlPlane -.->|설정 · 메타데이터 SSOT| DataLayer
    ControlPlane -.->|정책 · 시드 SSOT| ModelingLayer
    DataLayer -->|Gold Data Mart · 8,928피처 · 소급 타겟| ModelingLayer
    ModelingLayer -->|챔피언 · 적격 모델 풀| OpsLayer
    OpsLayer -.->|추론 · 전략 인계| FutureLayer

    style ControlPlane fill:#f8fafc,stroke:#64748b,stroke-width:1.5px
    style DataLayer fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px
    style ModelingLayer fill:#eef2ff,stroke:#6366f1,stroke-width:1.5px
    style OpsLayer fill:#ecfdf5,stroke:#10b981,stroke-width:1.5px
    style FutureLayer fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,stroke-dasharray: 5 5
```

### Architecture & Design Docs

#### 1) 데이터 파이프라인 · 스토리지 (`Data Engineering · ETL`)

| 문서 | 구분 | 핵심 범위 |
| :--- | :---: | :--- |
| [`docs/architecture/data_pipeline.md`](docs/architecture/data_pipeline.md) | 전체 구조 | 데이터 파이프라인 구조 및 실행 인프라 — CLI · Lambda `arm64` · S3 조건부 락 · EventBridge 3스케줄 |
| [`docs/architecture/data_flow.md`](docs/architecture/data_flow.md) | 전체 구조 | 종단간 데이터 흐름 · S3 스키마·PK 매트릭스 · 이원 시점·시점 정합성(Point-in-Time, PIT) 선행 편향(Look-ahead Bias) 차단 |
| [`docs/architecture/bronze.md`](docs/architecture/bronze.md) | 계층 상세 | 4개 API 수집 · 인증 · 청크/오버랩 · 시장 격리 Zstd 번들 · 매니페스트 적재 |
| [`docs/architecture/silver.md`](docs/architecture/silver.md) | 계층 상세 | Bronze 게이트 · 단건 변환 · 5대 도메인 롱 원장 · 구조 품질 · Silver 카탈로그 |
| [`docs/architecture/gold.md`](docs/architecture/gold.md) | 계층 상세 | 피처 스토어 66/13/38 · 데이터 마트 `kospi_swing_20d` · 인과 전처리 고속 경로(Fast-Path) · 온라인 프루닝 카탈로그 |

- **데이터 의사결정 · RCA 로그 (`docs/decisions/`):** [5대 도메인 아키텍처](docs/decisions/medallion_five_domain_architecture.md) · [이원 시점 무결성](docs/decisions/etl_pit_integrity.md) · [인과 전처리](docs/decisions/preprocess_causality.md) · [4대 API 확장·카탈로그](docs/decisions/four_api_data_enrichment.md) · [AWS 경량 배치](docs/decisions/aws_lightweight_batch.md) · [Gold 데이터 마트](docs/decisions/gold_data_mart.md)

#### 2) 모델링 · 데이터셋 분할 · 검증 · XAI (`Modeling · Validation · XAI`)

| 문서 | 구분 | 핵심 범위 |
| :--- | :---: | :--- |
| [`docs/architecture/modeling_pipeline.md`](docs/architecture/modeling_pipeline.md) | 전체 구조 | 문제 정의 · 입출력 계약 · 종단간 컴포넌트/시퀀스 · `PEP 562` 경량 ETL 격리 · 설명 가능 인공지능(Explainable AI, XAI) · MLOps · 배포 |
| [`docs/architecture/modeling_models.md`](docs/architecture/modeling_models.md) | 모델 코어 | 4대 패밀리 8종 포트폴리오 · `AbstractRegressor` 다형성 계층 · 학습 무결성 6대 계약 · 소표본 용량 상한 |
| [`docs/architecture/modeling_optimization.md`](docs/architecture/modeling_optimization.md) | 분할 · 최적화 | Train/OOF 전용 — 퍼지 분할(`T+20`) · 소프트 페널티 HPO · 3중 과적합 검증 · Auto-Retry · 디리클레 앙상블 |
| [`docs/architecture/modeling_evaluation.md`](docs/architecture/modeling_evaluation.md) | 평가 · 설정 | 홀드아웃 1회 감사 & 설정 SSOT — 4계층 지표 · 베타 중립 HAC·DM 검정 · 5대 Fail-Closed 게이트 · Pydantic v2 |

- **모델링 의사결정 · RCA 로그 (`docs/decisions/`):** [과적합 검증 SSOT](docs/decisions/overfit_validation.md) · [단일 모델 거버넌스](docs/decisions/single_model_governance.md) · [학습·통계 무결성 강화](docs/decisions/modeling_integrity_hardening.md) · [과적합 파사드 통합](docs/decisions/overfit_service_facade.md) · [패키지 모듈화·PEP 562 격리](docs/decisions/model_package_modularization.md)

#### 3) 운영 인프라 · 메타데이터 가이드 (`Infra · Metadata`)

| 문서 | 구분 | 핵심 범위 |
| :--- | :---: | :--- |
| [`infra/README.md`](infra/README.md) | 운영 인프라 | 로컬 Docker Compose · MinIO 격리 네트워크 · ETL CLI 래퍼 · AWS EventBridge/Lambda(`arm64`) 배포 절차 |
| [`data/metadata/README.md`](data/metadata/README.md) | 메타데이터 | 제3정규형(Third Normal Form, 3NF) 증권 마스터 테이블 · 354개 활성 벤더 심볼로지 관리 규약 |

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
