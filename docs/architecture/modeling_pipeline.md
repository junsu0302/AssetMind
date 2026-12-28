[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · [데이터 흐름](./data_flow.md) · [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) | **모델링 전체** · [모델 코어](./modeling_models.md) · [최적화·과적합](./modeling_optimization.md) · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind 모델링 전체 아키텍처

> **한 줄 요약**: Gold 데이터 마트(`kospi_swing_20d`)를 `T+20` 퍼지 갭(Purged Gap)으로 시계열 격리한 뒤, 8종 머신러닝(Machine Learning, ML)·딥러닝(Deep Learning, DL) 회귀 코어 · 3중 과적합 검증 · 홀드아웃(Holdout) 실패 폐쇄(Fail-Closed) 감사 · 설명·추적·배포로 이어지는 종단간(End-to-End) 모델링 아키텍처
>
> **종단간 실행 흐름**: `Gold 마트 (kospi_swing_20d)` → **`DatasetSplitter` · `ChampionDatasetLoader`**(`T+20` 퍼지 갭 · `X_inference` 분리) → **`ModelOptimizer` · `WalkForwardOptimizer`**(8종 5-Fold HPO · `OverfitValidator` 3중 과적합 검증 · 1회 Refit · 아웃 오브 폴드(Out-of-Fold, OOF) `pred_std_` 동결) → **`ChampionModelSelector`**(홀드아웃 단 1회 · 5대 Fail-Closed 게이트 · 챔피언/적격 풀 확정) → **`ShapExplainer` · `deploy_single_model` · `MLflowTracker`**(6경로 XAI · `artifacts/` 4영역 · 레지스트리) → **`load_single_model("qualified")` → `optimize_ensemble` → `evaluate_ensemble`**(적격 2종 이상 디리클레 탐색 · 가지치기 · 홀드아웃 우월성/Ablation 감사)

### 계층별 핵심 모듈 · 설계 패러다임 · 책임 요약

| 계층 | 핵심 모듈 및 진입 심볼 | 설계 패러다임 | 핵심 책임 | 상세 위임 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 설정 SSOT** | [`configs/model/*.yaml`](../../configs/model/optimization.yaml) · [`ModelConfig`](../../core/src/config/schemas/model/model.py) · [`load_config`](../../core/src/config/config.py) | 불변 스키마(Pydantic v2) · 교차 검증 | 20개 불변 스키마로 시드 상속 · 과적합 드리프트 · 4게이트 역전 차단 및 무의존성 경량 로드 | [평가·거버넌스 5절](./modeling_evaluation.md) |
| **2. 입력 · 분할** | [`DatasetSplitter`](../../core/src/dataset/splitter.py) · [`ChampionDatasetLoader`](../../core/src/dataset/loader.py) · [`WalkForwardSplitter`](../../core/src/dataset/walk_forward_splitter.py) · [`block_bootstrap.py`](../../core/src/dataset/block_bootstrap.py) | 시계열 퍼지 격리 · 조기 실패(Fail-Fast) | 최신 20영업일 `X_inference` 격리, 파티션/Fold/부트스트랩 경계 `T+20` 퍼지 갭 차단, 파티션 결함 점검 | [최적화·과적합 1절](./modeling_optimization.md) |
| **3. 8종 코어 · 앙상블** | [`AbstractRegressor`](../../core/src/model/core/base/abstract_regressor.py) · [`core/ml/`](../../core/src/model/core/ml/xgboost_regressor.py) · [`core/dl/`](../../core/src/model/core/dl/tcn_regressor.py) · [`WeightedEnsembleRegressor`](../../core/src/model/core/ensemble/weighted_ensemble_regressor.py) | 템플릿 메서드 · 전략/합성 다형성 | 4대 이질 패밀리 8종 회귀 코어, 학습 루프-신경망 물리 분리, 학습 무결성 6대 계약, 확률 단체(Simplex) 결합 | [모델 코어 1~4절](./modeling_models.md) |
| **4. 최적화 · 과적합** | [`ModelOptimizer`](../../core/src/model/optimization/model_optimizer.py) · [`WalkForwardOptimizer`](../../core/src/model/optimization/walk_forward_optimizer.py) · [`OverfitValidator`](../../core/src/model/optimization/overfit/overfit_validator.py) · [`optimize_ensemble`](../../core/src/model/optimization/ensemble_optimizer.py) · [`prune_ensemble_weights`](../../core/src/model/optimization/ensemble_pruner.py) | 무상태 파사드(Facade) · 단락 이중 가드 | Purged Inner Val, 하방 편차·4종 소프트 페널티 HPO, 3중 과적합(PBO·DSR·OOB)·Auto-Retry, 디리클레 탐색·2단계 가지치기 | [최적화·과적합 1~6절](./modeling_optimization.md) |
| **5. 평가 · 거버넌스** | [`ModelEvaluator`](../../core/src/model/evaluation/model_evaluator.py) · [`ChampionModelSelector`](../../core/src/model/evaluation/champion_selector.py) · [`criteria.py`](../../core/src/model/evaluation/criteria.py) · [`evaluate_ensemble`](../../core/src/model/evaluation/ensemble_evaluator.py) | Fail-Closed 게이트 · 단일 레지스트리 | 4계층 11대 지표, 순수 신호 복합 스코어, 베타 중립 HAC·DM 검정, 5대 게이트 승격 판정, 앙상블 우월성·Ablation 감사 | [평가·거버넌스 1~4절](./modeling_evaluation.md) |
| **6. XAI · 시각화 · MLOps** | [`ShapExplainer`](../../core/src/model/xai/shap_explainer.py) · [`MLflowTracker`](../../core/src/model/tracker/mlflow_tracker.py) · [`visualization/`](../../core/src/model/visualization/__init__.py) | 다형성 어댑터 · 3대 파사드 | 6경로 SHAP·2차 교호작용·가산성 검정·5대 국면/변곡점 감사, 국소 로깅 MLflow 추적, 8종 감사 차트 | 본 문서 4절 |
| **7. 배포 · 적격 풀 복원** | [`_layout.py`](../../core/src/model/deployment/_layout.py) · [`deploy_single_model`](../../core/src/model/deployment/single_model_deployer.py) · [`load_single_model`](../../core/src/model/deployment/single_model_loader.py) | 단일 레이아웃 SSOT · Fail-Closed 복원 | `artifacts/` 4영역 영속화, 5모드(`champion`·`qualified` 등) 복원 및 적격 풀 결손·다양성 미달 차단 | 본 문서 4절 |

## 1. 전체 구조 — 컴포넌트 다이어그램

전체 모델링 시스템은 **설정 단일 진실 공급원(Single Source of Truth, SSOT)**, **입력·시계열 격리**, **Train/OOF 전용 최적화 계층**, **홀드아웃 단 1회 감사 계층**, **XAI·MLOps·배포 계층**으로 책임을 물리 분리한다.

```mermaid
flowchart LR
    subgraph Entrypoints["실행 진입점 · 설정 SSOT"]
        E_NB["실행 노트북 (단일 · 앙상블)"]
        E_CFG["load_config · ModelConfig (configs/model YAML)"]
    end
    subgraph DatasetLayer["입력 · 시계열 격리"]
        D_GM["Gold 마트 (kospi_swing_20d)"]
        D_SP["DatasetSplitter (Gap 20d) · Loader"]
        D_WFS["WalkForwardSplitter (5-Fold) · Bootstrap"]
    end
    subgraph SingleTrack["단일 모델 트랙"]
        S_MO["ModelOptimizer · WalkForwardOptimizer (8종 코어)"]
        S_OV["OverfitValidator (PBO · DSR · Purged OOB)"]
        S_CS["ChampionModelSelector · ModelEvaluator (5대 게이트)"]
    end
    subgraph OpsStore["설명 · 추적 · 영속화"]
        O_XAI["ShapExplainer (6경로) · 3대 Visualizer"]
        O_DEP["deploy_single_model · load_single_model"]
        O_ART["artifacts 4영역 (적격 모델 풀)"]
        O_MLF["MLflowTracker · Model Registry"]
    end
    subgraph EnsembleTrack["앙상블 트랙 (적격 2종 이상)"]
        N_EO["optimize_ensemble · prune_ensemble_weights"]
        N_EE["evaluate_ensemble (5대 게이트 · DM/HAC · Ablation)"]
    end

    E_NB --> E_CFG
    D_GM --> D_SP
    D_SP -->|Train| S_MO
    D_SP -->|Test 1회| S_CS
    D_SP -->|Test 1회| N_EE
    D_WFS --> S_MO
    E_CFG -.->|정책 주입| S_MO
    E_CFG -.->|정책 주입| S_CS
    E_CFG -.->|정책 주입| N_EO
    S_OV -.->|과적합 감사| S_MO
    S_OV -.->|과적합 감사| N_EO
    S_MO -->|Refit · 동결 표준편차| S_CS
    S_CS -->|챔피언 · 적격 풀| O_XAI
    S_CS -->|챔피언 · 적격 풀| O_DEP
    O_XAI --> O_DEP
    O_DEP --> O_ART
    O_ART -->|적격 2종 이상| N_EO
    N_EO -->|WeightedEnsemble| N_EE
    S_MO -.->|추적| O_MLF
    S_CS -.->|추적| O_MLF
    O_DEP -.->|추적| O_MLF
```

## 2. 종단간 실행 흐름 — 시퀀스 다이어그램

단일 모델 트랙과 앙상블 트랙의 시간순 호출, 데이터 핸드오프, Fail-Closed 중단 분기는 아래와 같다.

```mermaid
sequenceDiagram
    autonumber
    participant NB as 실행 노트북 (단일 / 앙상블)
    participant CFG as load_config (ModelConfig)
    participant DS as DatasetSplitter · Loader
    participant MOPT as ModelOptimizer · OverfitValidator
    participant SEL as ChampionModelSelector
    participant OPS as ShapExplainer · Deployer · MLflow
    participant ENS as optimize_ensemble · evaluate_ensemble

    NB->>CFG: load_config(domains=["model"]) (시드 상속 · SSOT 교차 검증)
    CFG-->>NB: 불변 ModelConfig 반환
    NB->>DS: Gold 마트 분할(Purged Gap 20d) · load_champion_dataset()
    DS-->>NB: X_train, y_train, X_test, y_test, X_inference

    Note over NB,MOPT: [Track 1 · Train / OOF 전용 — 홀드아웃 Test 미접촉]
    NB->>MOPT: ModelOptimizer.from_config(cfg).optimize_all(X_train, y_train)
    loop 8종 모델 (ML 4종 → DL 4종)
        MOPT->>MOPT: 5-Fold Expanding + Purged Inner Val HPO → CSCV PBO (초과 시 Auto-Retry) → DSR·OOB 단락 → 1회 Refit · OOF pred_std_ 동결
    end
    MOPT-->>NB: BatchOptimizationResult (best_models · OOF · DSR/PBO · 리더보드)

    Note over NB,SEL: [Track 1 · 홀드아웃 Test 단 1회 감사 — Fail-Closed]
    NB->>SEL: ChampionModelSelector.from_config(cfg).select_champion(models, X_test, y_test, opt_results)
    SEL->>SEL: 동결 pred_std_ 주입 → 4계층 지표·베타 중립 HAC → Tier 1~5 전수 판정
    alt 적격 모델 0건 & allow_fallback=False (프로덕션 기본)
        SEL-->>NB: raise ValueError (감사표 출력 후 승격 즉시 중단)
    else 적격 모델 1건 이상
        SEL-->>NB: ChampionSelectionResult (Rank 1 챔피언 · qualified 풀 · dm_vs_zero)
        NB->>OPS: ShapExplainer.explain() → deploy_single_model() → MLflowTracker 기록
        OPS-->>NB: artifacts/ 4영역 영속화 완료 (qualified_models 메타 기록)
    end

    Note over NB,ENS: [Track 2 · 적격 풀 기반 이기종 앙상블]
    NB->>OPS: load_single_model(model="qualified")
    alt 적격 풀 누락 또는 다양성 미달 (len < 2)
        OPS-->>NB: ValueError 차단 (앙상블 진입 봉쇄)
    else 적격 2종 이상 확보
        OPS-->>NB: 적격 base_models 반환
        NB->>ENS: optimize_ensemble(OOF, y_oof) (디리클레 탐색 · DSR→OOB · PBO · 2단계 가지치기)
        ENS-->>NB: 정예 가중치 패키지 반환
        NB->>ENS: evaluate_ensemble(package, OOF, Test) (5대 게이트 · OOF 1위 대비 DM/HAC · 4단계 Ablation)
        ENS-->>NB: 최종 홀드아웃 통합 감사 리포트 반환
    end
```

## 3. 문제 정의 및 핵심 아키텍처 선택 이유

| 설계 축 | AssetMind 채택안 | 기각 대안 | 왜 이 설계를 선택했는가 (근거) |
| :--- | :--- | :--- | :--- |
| **문제 정식화** | **연속 회귀(`target_return_20d`: 60일 국면 적응형 Z-점수, ±3σ 클리핑, 확정 행 전용) + 연속 포지션 사이징(`tanh`)** | 상승/하락 이진 분류(Classification) | 이진 분류는 0% 부근 미세 노이즈를 극단 0/1 라벨로 증폭시키고 신호 확신도 크기를 잃는다. 연속 회귀 + OOF 동결 `pred_std_` 기반 연속 포지션 전환으로 방향(L1)·순위(L2)·위험조정수익(L3)을 일관 평가한다([`task_features.py`](../../core/src/feature/mart/task_features.py)). |
| **홀드아웃 격리** | **Train/OOF 완결 탐색 + 홀드아웃 단 1회 감사 + OOF `pred_std_` 동결 주입** | 테스트셋 기준 조기종료 · 사후 분산 스케일링 | 테스트셋을 조기종료·모델 선택·포지션 표준편차 산출에 단 한 번이라도 참조하면 선행 편향(Look-ahead Bias)이 유입된다. 모든 의사결정은 Train/OOF에 가두고 홀드아웃은 단 1회 감사만 허용한다. |
| **실행 · 배포 구조** | **단일 프로세스 결정론적 실행 + `artifacts/` 4영역 로컬 번들 + `MLflowTracker`** | 상시 가동 GPU 서빙 클러스터 · 분산 학습 프레임워크 | 20거래일 스윙 소표본 금융 시계열 배치 예측에서 상시 서빙 클러스터는 비용·복잡도 대비 실익이 없다(오버엔지니어링). 경량 파일 번들과 MLflow 메타 추적으로 재현성과 전략 백테스트 연계를 간결히 달성한다. |
| **모노레포 의존성 격리** | **Poetry 2그룹(`main` 12종 / `--with model` 12종) + `PEP 420` + 5대 `PEP 562` 지연 배럴** | ETL/ML 저장소 분리 또는 일반 즉시 임포트(`__init__.py`) | AWS Lambda(`arm64`) 경량 ETL 컨테이너가 `torch`/`optuna`/`shap` 없이 `configs/model/`·`schemas/model`만 로드해야 하며, 모델 패키지 내부에서도 `evaluation ↔ optimization` 순환 참조와 경량 분석(`metrics`·`overfit`·`load_single_model`)의 중량 패키지 선로드를 차단해야 하기 때문이다([`pyproject.toml`](../../pyproject.toml)). |

### 3계층 모노레포 의존성 격리 매트릭스

| 실행 계층 | 의존성 범위 | 적용 격리 메커니즘 | 차단 효과 |
| :--- | :--- | :--- | :--- |
| **1. 경량 ETL 배치** (`Lambda arm64`) | `Poetry main` 12종 | `configs/model/` · `schemas/model` 순수 Pydantic v2 무의존성 로드 | `numpy`·`scipy`·`torch`·`optuna` 유입 0건으로 경량 이미지 유지 |
| **2. 오프라인 경량 분석** (`--with model`) | `metrics` · `overfit` · `shap_schema` · `load_single_model` | `PEP 420`(`model/`·`core/`·`tracker/`) + 5대 `PEP 562` `__getattr__` 지연 배럴([`optimization`](../../core/src/model/optimization/__init__.py)·[`evaluation`](../../core/src/model/evaluation/__init__.py)·[`xai`](../../core/src/model/xai/__init__.py)·[`visualization`](../../core/src/model/visualization/__init__.py)·[`deployment`](../../core/src/model/deployment/__init__.py)) | `evaluation ↔ optimization` 순환 참조 및 `torch`/`optuna`/`shap`/`matplotlib` 강제 선로드 차단 |
| **3. 오프라인 중량 학습·감사** (`--with model`) | `torch` · `optuna` · `xgboost` · `catboost` · `shap` · `mlflow` | 실제 호출 시점 온디맨드 임포트 + `globals()` 캐싱 | 학습·XAI·MLflow 실행 경로에서만 중량 런타임 로드 *(세부 구현 → [`model_package_modularization.md`](../decisions/model_package_modularization.md))* |

## 4. XAI · MLOps · 시각화 · 배포 계약

```mermaid
flowchart LR
    IN["챔피언 + 배경 표본(<=100) + Test"] --> ADP{"model_adapter 6경로 라우팅"}
    ADP --> P1["ML (Tree · Linear)"]
    ADP --> P2["DL (2D 텐서 · 3D TCN 인덱스)"]
    ADP --> P3["Ensemble (2D+3D 하이브리드 · 2D)"]
    P1 & P2 & P3 --> CALC["1차 SHAP · 2차 교호작용 · 가산성 공리 검정(오차 <= 1e-4)"]
    CALC --> AN["5대 시장 국면 · ECS 신호 일치도 · 90% 변곡점 정책"]
    AN --> OUT["시각화 8종 · artifacts/ 4영역 · MLflow"]
```

| 계층 · 핵심 모듈 | 아키텍처 계약 · 주요 산출물 | 왜 이렇게 설계했는가 (선정 근거) |
| :--- | :--- | :--- |
| **XAI 감사** ([`model_adapter.py`](../../core/src/model/xai/model_adapter.py) · [`shap_explainer.py`](../../core/src/model/xai/shap_explainer.py) · [`regime_analyzer.py`](../../core/src/model/xai/regime_analyzer.py) · [`policy_analyzer.py`](../../core/src/model/xai/policy_analyzer.py)) | 6경로 다형성 어댑터로 1차 샤플리 가산 설명(SHapley Additive exPlanations, SHAP)·20일 롤링·2차 교호작용 산출; 5대 국면(`Normal`·`Market Bull`·`Peak Model Alpha`·`Market Bear`·최대 낙폭(Maximum Drawdown, MDD) 스트레스)·신호 일치도(Effective Code Synchrony, ECS)·파레토 `90%` 변곡점 정책 도출 | 모델 패밀리(트리·선형·2D DL·3D 인과 윈도우 TCN·이기종 앙상블)가 다르므로 단일 Explainer로 설명하면 3D 인과 윈도우가 깨지거나 근사 오차가 폭증한다. 6경로 라우팅 + 가산성 공리(Efficiency Axiom, 오차 `<= 1e-4`) 전수 검정으로 수치 신뢰도를 담보한다. |
| **MLOps 추적** ([`mlflow_tracker.py`](../../core/src/model/tracker/mlflow_tracker.py)) | 단일 모델 HPO·과적합 지표(`DSR`·`PBO`·선정 출처) 추적 및 레지스트리 승격(`Champion_AssetMind_Regressor`); 국소 로거 격리 · 임시 디렉터리 CSV 업로드 · 레지스트리 실패 안전(Fail-Safe) 우회 | 실험 추적 장애가 핵심 학습·배포 파이프라인을 멈추거나 전역 `INFO` 로그·작업 디렉터리를 오염시키면 안 되므로 국소 격리·Fail-Safe 원칙을 적용했다. |
| **감사 시각화** ([`visualization/`](../../core/src/model/visualization/__init__.py)) | 3대 파사드(`OptimizerVisualizer` · `EvaluationVisualizer` · `ShapVisualizer`)와 불변 `VisualizationTheme` 기반 8종 감사 차트 | 차트별 스타일 드리프트를 막고, 평가/HPO 차트만 호출할 때 `optuna`·`shap`이 강제 로드되지 않도록 지연 배럴과 파사드로 분리했다. |
| **배포 · 적격 풀 복원** ([`_layout.py`](../../core/src/model/deployment/_layout.py) · [`single_model_deployer.py`](../../core/src/model/deployment/single_model_deployer.py) · [`single_model_loader.py`](../../core/src/model/deployment/single_model_loader.py)) | 단일 레이아웃 SSOT 기반 `artifacts/` 4영역(`models/`+`metadata/`, `evaluation/`, `xai/`, `strategy_handoff/`) 영속화 및 `load_single_model` 5모드(`"champion"`, `"qualified"`, 모델명, 리스트, `"all"`) 복원 | 배포기와 로더의 파일명·경로 드리프트를 `_layout.py`로 제거하고, 앙상블 진입 시 `"qualified"` 모드가 공집합·누락이면 `ValueError`로 즉시 차단해 탈락 모델이 앙상블에 섞이는 Fail-Open 사고를 방지한다. |

## 5. 모델링 의사결정 로그 (`docs/decisions/`)

- [`overfit_validation.md`](../decisions/overfit_validation.md): `configs/model/` Pydantic v2 SSOT 구축, Purged OOB 전환, PBO·DSR·`rank_ic_tstat` 수리 보정 및 데드 코드 제거.
- [`single_model_governance.md`](../decisions/single_model_governance.md): PBO `n_subblocks=6` 안정화, 보수 공간 Auto-Retry·강정규화 폴백, 이원 HAC(`1.96`/`1.32`) 및 Fail-Closed 적격 풀 계약 확립.
- [`modeling_integrity_hardening.md`](../decisions/modeling_integrity_hardening.md): Purged Inner Validation 격리, ML/DL 공통 `best_iteration_` Refit·OOF `pred_std_` 동결, 스케일 적응형 Huber·베타 중립 HAC 도입.
- [`overfit_service_facade.md`](../decisions/overfit_service_facade.md): 12종 과적합 상수 단방향 SSOT 통합, 무상태 파사드 도입 및 앙상블 PBO 경계 누수 제거.
- [`model_package_modularization.md`](../decisions/model_package_modularization.md): `OverfitValidator` 명칭 일원화, 5대 `PEP 562` 지연 배럴·`deployment/_layout.py` SSOT 통합 및 `MLflowTracker` 전역 부작용 해소.
