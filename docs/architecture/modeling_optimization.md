[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · [데이터 흐름](./data_flow.md) · [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) | [모델링 전체](./modeling_pipeline.md) · [모델 코어](./modeling_models.md) · **최적화·과적합** · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind 모델링 최적화 · 과적합 검증 상세 설계

> **한 줄 요약**: 홀드아웃(Holdout)을 영구 격리한 순수 Train/아웃 오브 폴드(Out-of-Fold, OOF) 영역에서 퍼지 시계열 분할 · 하방 편차 및 소프트 배리어 목적함수 · `OverfitValidator` 3중 과적합 검증 · 보수 공간 자동 재탐색 · 디리클레(Dirichlet) 앙상블을 통합 수행한다.
>
> **Train/OOF 실행 흐름**: `DatasetSplitter (Gap 20d)` → **`ModelOptimizer` → `WalkForwardOptimizer`**(Expanding 5-Fold + Purged Inner Val · 지수 감쇠 · 하방 편차·4종 소프트 페널티 HPO) → **`OverfitValidator`**(Study CSCV PBO → 초과 시 보수 공간 1회 Auto-Retry → Top-K OOF DSR → Purged OOB 단락 가드 → 실패 시 강정규화 기준선 폴백) → **확정 1회 Full Refit · OOF `pred_std_` 동결** → **`optimize_ensemble` · `prune_ensemble_weights`**(확률 단체 디리클레 · PBO · 2단계 가지치기)

| 항목 | 현행 기준 |
| :--- | :--- |
| **문서 범위** | Train/OOF 전용 설계 — 시간축 퍼지 분할(`flowchart`), 최적화·과적합 객체 계층(`classDiagram`), HPO 실행 흐름(`sequenceDiagram`), In-Loop 목적함수, 3중 과적합·`selection_source` 상태 전이(`stateDiagram-v2`), 디리클레 앙상블·가지치기, 핵심 설계 선택 근거 |
| **연관 문서** | 전체 컴포넌트·실행 흐름·XAI·배포 → [모델링 전체](./modeling_pipeline.md) / 4대 패밀리 8종·학습 무결성·소표본 용량 제어 → [모델 코어](./modeling_models.md) / 홀드아웃 1회 감사·5대 게이트·설정 단일 진실 공급원(Single Source of Truth, SSOT) → [평가·거버넌스](./modeling_evaluation.md) |
| **핵심 모듈** | [`splitter.py`](../../core/src/dataset/splitter.py) · [`walk_forward_splitter.py`](../../core/src/dataset/walk_forward_splitter.py) · [`block_bootstrap.py`](../../core/src/dataset/block_bootstrap.py) · [`ModelOptimizer`](../../core/src/model/optimization/model_optimizer.py) · [`WalkForwardOptimizer`](../../core/src/model/optimization/walk_forward_optimizer.py) · [`OverfitValidator`](../../core/src/model/optimization/overfit/overfit_validator.py) · [`search_space.py`](../../core/src/model/optimization/search_space.py) · [`optimize_ensemble`](../../core/src/model/optimization/ensemble_optimizer.py) · [`prune_ensemble_weights`](../../core/src/model/optimization/ensemble_pruner.py) |

## 1. 시간축 시계열 분할 & 퍼지 내부 검증 (`Purged Inner Validation`)

20거래일 선행 수익률($h=20$) 예측은 인접 시점 간 라벨이 중첩되므로, **파티션 경계(Train/Test)**, **Walk-Forward Fold 경계**, **조기종료(Early Stopping) 내부 검증 경계**, **부트스트랩 OOB 경계** 전 구간에 물리적 퍼지 갭(Purged Gap)을 적용해 선행 편향(Look-ahead Bias)을 차단한다.

```mermaid
flowchart TB
    subgraph T1["1단계: 파티션 격리"]
        direction LR
        P_TR["Train (과거)"] --> P_GAP["Purged Gap (20d 폐기)"] --> P_TE["Holdout Test (단 1회 감사)"] --> P_INF["X_inference (y=NaN 최신 20d)"]
    end
    subgraph T2["2단계: 5-Fold · Inner Val"]
        direction LR
        F_FIT["Fold 학습 (초기 85%)"] --> F_IG["Inner Gap (20d)"] --> F_IV["Inner Val (말단 15% · 조기종료)"] --> F_OG["Outer Gap (20d)"] --> F_OV["Outer Val Fold (OOF 채점)"]
    end
    subgraph T3["3단계: 확정 1회 Full Refit"]
        direction LR
        R_CF["최종 파라미터 확정"] --> R_RF["평균 best_iteration_+1 기반 1회 Refit"] --> R_FZ["OOF 표준편차로 pred_std_ 동결"]
    end

    T1 -->|Train 파티션 내부| T2
    T2 -->|OOF 검증 완료 · 파라미터 확정| T3
```

| 분할기 · 모듈 | 핵심 메커니즘 | 왜 이 분할 방식을 선택했는가 (차단 누수 · 대안 대비 강점) |
| :--- | :--- | :--- |
| **`DatasetSplitter`** ([`splitter.py`](../../core/src/dataset/splitter.py)) | `y.isna()` 최신 $h$행을 `X_inference`로 분리하고, 시간순 분할 경계마다 `purged_gap = h`(20영업일)행 폐기 | 무작위 분할이나 단순 시계열 절단은 Train 말단과 Test 초반의 **20일 라벨 중첩 누수**를 남긴다. 20행 표본 손실을 감수하더라도 경계 누수 차단이 백테스트 신뢰도보다 압도적으로 중요하다. |
| **`WalkForwardSplitter`** ([`walk_forward_splitter.py`](../../core/src/dataset/walk_forward_splitter.py)) | 초기 최소 학습 비율(`0.50`) 이후 구간을 확장형(Expanding) 5-Fold로 나누고 매 Fold 학습 말단에서 `h`행 추가 퍼지 | 일반 K-Fold의 **미래 레짐 역참조**를 차단하고, Rolling(고정 창) 대비 소표본 환경에서 과거 누적 정보를 보존하면서 다중 시장 국면 일반화를 점검한다. |
| **`generate_block_bootstrap_splits`** ([`block_bootstrap.py`](../../core/src/dataset/block_bootstrap.py)) | 이동 블록 부트스트랩(Moving Block Bootstrap, `mbb`)·순환 블록 부트스트랩(Circular Block Bootstrap, `cbb`)(60영업일)으로 In-Bag을 추출하고 1D 누적합으로 좌우 $h-1$영업일을 $O(N)$ 격리해 순수 Purged 아웃 오브 백(Out-of-Bag, OOB) 생성 | i.i.d. 부트스트랩은 시계열 자기상관을 깨고, 일반 블록 부트스트랩은 In-Bag 인접 시점의 20일 라벨 중첩을 허용한다. 60일 블록 + 좌우 퍼지 격리로 자기상관 보존과 OOB 누수 차단을 동시 달성한다. |

## 2. 객체 계층 구조 — 최적화 · 과적합 검증 클래스 다이어그램

단일 모델 배치 오케스트레이터([`ModelOptimizer`](../../core/src/model/optimization/model_optimizer.py)), 모델별 탐색·보정 엔진([`WalkForwardOptimizer`](../../core/src/model/optimization/walk_forward_optimizer.py)), 불변 무상태 과적합 파사드([`OverfitValidator`](../../core/src/model/optimization/overfit/overfit_validator.py))와 결과 DTO 간 정적 의존 관계는 아래와 같다.

```mermaid
classDiagram
    class ModelOptimizer {
        +from_config(model_config, search_spaces, splitter) ModelOptimizer
        +optimize_all(X_train, y_train, model_registry) BatchOptimizationResult
    }
    class BatchOptimizationResult {
        <<frozen dataclass>>
        +dict results
        +dict best_models
        +DataFrame leaderboard
        +DataFrame boundary_audit_summary
    }
    class WalkForwardOptimizer {
        +WalkForwardSplitter splitter
        +OverfitValidator overfit_validator
        +from_config(model_class, search_space, model_config) WalkForwardOptimizer
        +optimize(X_train, y_train) SingleOptimizationResult
    }
    class SingleOptimizationResult {
        <<frozen dataclass>>
        +str model_name
        +dict best_params
        +float raw_cv_score
        +float dsr
        +float pbo
        +str selection_source
        +AbstractRegressor best_model
        +Series oof_predictions
    }
    class OverfitValidator {
        <<frozen dataclass>>
        +float min_dsr_probability
        +float max_pbo
        +int pbo_n_subblocks
        +from_config(model_config) OverfitValidator
        +prepare_bootstrap_splits(n_observations) list
        +evaluate_pbo(y_true, trial_predictions) PboReport
        +evaluate_dsr(y_true, y_pred, trial_sharpes) DsrReport
        +evaluate_candidate_dual_guard(y_true, pred, sharpes) DualGuardResult
    }
    class WalkForwardSplitter {
        +int n_splits
        +int forecast_horizon
        +split_walk_forward(X, y) list
    }
    class PboReport {
        <<TypedDict>>
        +bool is_overfit
        +float pbo
        +int n_combinations
    }
    class DualGuardResult {
        <<TypedDict>>
        +bool is_overfit
        +DsrReport dsr_report
        +BootstrapReport bootstrap_report
    }
    class AbstractRegressor {
        <<abstract>>
        +fit(X, y, X_val, y_val)*
        +predict(X)*
    }

    ModelOptimizer *-- WalkForwardOptimizer : 모델별 순차 실행
    ModelOptimizer ..> BatchOptimizationResult : 반환
    WalkForwardOptimizer *-- WalkForwardSplitter : 5-Fold 퍼지 분할
    WalkForwardOptimizer *-- OverfitValidator : 10종 과적합 정책 SSOT
    WalkForwardOptimizer ..> SingleOptimizationResult : 반환
    WalkForwardOptimizer ..> AbstractRegressor : 탐색 · 1회 Full Refit
    OverfitValidator ..> PboReport : Layer A-1
    OverfitValidator ..> DualGuardResult : Layer B → Layer A-2 단락
```

### 클래스 계층 설계 해설 (역할 분리 · 상태 격리)

- **배치 오케스트레이터와 단일 탐색 엔진 분리 (`ModelOptimizer` `*--` `WalkForwardOptimizer`)**: `ModelOptimizer`는 8종 모델 순차 실행(macOS OpenMP 충돌 회피 순서 포함)·리더보드 집계·탐색 경계 감사를 전담하고, `WalkForwardOptimizer`는 단일 모델의 Walk-Forward HPO·과적합 보정·1회 Refit에만 집중하도록 책임을 분리했다.
- **무상태 불변 과적합 파사드 (`OverfitValidator`, `@dataclass(frozen=True)`)**: `WalkForwardOptimizer`, `optimize_ensemble`, `prune_ensemble_weights` 3개 호출부가 동일한 PBO·DSR·Purged OOB 정책을 공유하되, 내부 가변 캐시·락을 배제해 모델 8종·Auto-Retry 간 상태 오염을 원천 차단했다. 부트스트랩 분할과 기준선 OOB 점수 캐시 수명주기는 호출부가 명시적으로 제어한다([`overfit_service_facade.md`](../decisions/overfit_service_facade.md)).
- **불변 결과 계약 (`SingleOptimizationResult` · `BatchOptimizationResult`)**: 소프트 페널티 차감 전 원시 CV 점수(`raw_cv_score`), 최종 선정 출처(`selection_source`), OOF 예측, `dsr`/`pbo` 리포트를 불변 DTO에 캡슐화해 하류 `ChampionModelSelector`가 CV↔Holdout 비교 시 척도 왜곡 없이 감사할 수 있게 한다.
- **구조화 진단 반환 (`PboReport` · `DualGuardResult`)**: 과적합 검증 결과를 단순 `bool`이 아닌 `TypedDict` 리포트로 반환해, 경량 OOF DSR 기각 시 고비용 Purged OOB를 단락(Short-Circuit)하면서도 탈락 사유와 수치를 로그·MLflow·감사표로 손실 없이 전달한다.

## 3. HPO · 과적합 검증 · Refit 실행 흐름 — 시퀀스 다이어그램

[`ModelOptimizer.optimize_all`](../../core/src/model/optimization/model_optimizer.py)에서 [`WalkForwardOptimizer.optimize`](../../core/src/model/optimization/walk_forward_optimizer.py)가 5-Fold 분할, Default 기준선 확보, Optuna HPO, `OverfitValidator` 3중 감사, 확정 1회 Full Refit과 `pred_std_` 동결까지 모듈 간에 호출하는 순서다.

```mermaid
sequenceDiagram
    autonumber
    participant MO as ModelOptimizer
    participant WFO as WalkForwardOptimizer
    participant SPL as WalkForwardSplitter
    participant STUDY as Optuna Study (TPE)
    participant OV as OverfitValidator
    participant SSP as search_space
    participant REG as AbstractRegressor

    MO->>WFO: optimize(X_train, y_train)
    WFO->>SPL: split_walk_forward(X_train, y_train) (5-Fold 확장 · h행 퍼지)
    WFO->>REG: Default 기준선 CV (조기종료 미적용 · 기준 OOF 확보)
    WFO->>STUDY: 1차 Study 실행 (50 Trials · 지수 감쇠 · 하방 편차 · 4종 소프트 페널티)
    loop 각 Trial · 각 Fold
        STUDY->>WFO: 조기종료 모델만 말단 15% + h행 퍼지 Inner Val 분리 · Outer Fold OOF 채점
        WFO->>WFO: 락 기반 Trial 번호순 샤프 이력(N1) 결정론적 수집
    end
    WFO->>OV: evaluate_pbo(y_oof, trial_oof_matrix) [Layer A-1]
    opt PBO > 0.50 & enable_pbo_auto_retry=True
        WFO->>SSP: build_conservative_search_space() (용량 65% · 규제 50% · 예산 50%)
        WFO->>STUDY: 2차 Auto-Retry Study (강정규화 기준선 웜스타트 · 누적 샤프 N1+N2)
        WFO->>OV: evaluate_pbo(retry_oof_matrix) [Retry PBO 재감사]
    end
    loop Top-K (최대 5) 순위 후보
        WFO->>OV: evaluate_candidate_dual_guard(y_oof, cand_oof, 누적 샤프)
        Note over OV: Layer B(경량 DSR >= 0.80) 통과 시에만 Layer A-2(Purged OOB) 단락 실행
    end
    opt PBO 미해소 또는 Top-K 전원 기각
        WFO->>SSP: get_regularized_baseline_params() (용량 25% · 규제 75% · 강건 손실)
    end
    WFO->>REG: 확정 파라미터 1회 Detailed CV · 평균 best_iteration_+1 기반 Full Refit
    WFO->>WFO: OOF 표준편차 우선 pred_std_ 동결 · SingleOptimizationResult 조립
    WFO-->>MO: 결과 취합 · audit_search_space_boundaries 경계 감사
```

## 4. In-Loop 목적함수 & 2계층 3중 과적합 검증 코어

### 4.1 In-Loop 목적함수 (지수 감쇠 · 하방 편차 · 4종 소프트 배리어)

Optuna 하이퍼파라미터 최적화(Hyperparameter Optimization, HPO)의 트리 구조 파르젠 추정기(Tree-structured Parzen Estimator, TPE; `TPESampler(multivariate=True, group=True)`) 목적함수는 Fold별 순수 신호 복합 점수 평균 $\bar{S}$에서 하방 변동성과 4대 평가 게이트 연동 소프트 배리어(Soft Barrier) 페널티를 차감한다.

$$
J_{\text{trial}} = \bar{S} - \lambda_{\text{rob}} \sigma_{\text{down}} - \min\!\left(P_{\max},\; P_{\text{RIR}} + P_{\text{MDD}} + P_t + P_{\text{NRMSE}}\right)
$$

$$
\sigma_{\text{down}} = \sqrt{\frac{1}{K}\sum_{k=1}^{K} \min(0,\; S_k - \bar{S})^2}, \qquad \text{RIR}_k = \frac{\text{RMSE}_{\text{val},k}/\sigma_{\text{val},k}}{\max(0.5,\; \text{RMSE}_{\text{fit\_tr},k}/\sigma_{\text{fit\_tr},k})}
$$

| 목적함수 구성 요소 | 동작 메커니즘 · 설정 SSOT 연동 | 왜 이렇게 설계했는가 (방어 효과) |
| :--- | :--- | :--- |
| **지수 시간 감쇠** (`compute_decay_sample_weights`) | 반감기 `1008`영업일(약 4년) 지수 가중치를 평균 `1.0` 정규화해 학습 가중치 주입 | 구시장 구조 영향력을 완만히 줄여 **최신 레짐 적응성**과 **소표본 학습량 보존** 간 균형 확보 |
| **하방 변동성 페널티** ($\sigma_{\text{down}}$) | 평균 $\bar{S}$를 하회한 음의 Fold 편차만 제곱평균제곱근으로 집계해 $\lambda_{\text{rob}}$(`0.5`) 곱 | 일반 표준편차는 상방 초과 알파까지 벌점화하므로, **상승 국면 수익력은 보존하고 취약 Fold 붕괴만 억제** |
| **4종 소프트 배리어** ($P_{\text{RIR}}, P_{\text{MDD}}, P_t, P_{\text{NRMSE}}$) | `evaluation` 4게이트(잔차 팽창비(Residual Inflation Ratio, RIR) `1.25` · 최대 낙폭(Maximum Drawdown, MDD) `0.30` · 홀드아웃 이분산·자기상관 일치(Heteroskedasticity and Autocorrelation Consistent, HAC) $t$-stat `1.32` · 정규화 평균 제곱근 오차(Normalized Root Mean Squared Error, NRMSE) `1.00`) 상속, 상한 $P_{\max}=0.50$ | 하드 탈락 시 TPE 탐색기의 경사 정보가 소실되므로, **4종 연속 배리어로 최종 게이트 통과 영역으로 부드럽게 유도** (`RIR` 분모 하한 `0.5`로 학습 오차 0 근접 발산 차단) |

### 4.2 2계층 3중 과적합 검증 코어 (차단 실패 모드 · 20일 중첩 시계열 맞춤 보정)

단일 과적합 지표로는 경로 의존성·탐색 과최적화·다중검정 편향을 동시에 막을 수 없다. AssetMind는 서로 다른 3가지 과적합 실패 모드를 **Layer A(경로·구간 강건성) + Layer B(다중검정 통계 보정)**로 교차 차단한다.

| 계층 · 코어 모듈 | 차단하는 고유 실패 모드 | AssetMind 20일 중첩 시계열 맞춤 설계 및 방어 규칙 |
| :--- | :--- | :--- |
| **Layer A-1 · CSCV PBO** ([`overfit_pbo.py`](../../core/src/model/optimization/overfit/overfit_pbo.py)) | **① 탐색 공간 과최적화(Selection Overfitting)**: IS 1등 조합이 OOS 절반 구간에서 중앙값 이하로 역전 | 조합적 대칭 교차검증(Combinatorially Symmetric Cross-Validation, CSCV) 과적합 확률(Probability of Backtest Overfitting, PBO)을 짝수 $S=6$ 서브블록·우측 $h-1$ 퍼지로 적용(소블록 60일 롤링 잡음 해소를 위해 방향성 적중률(Mean Directional Accuracy, MDA)·순위 정보 계수(Rank Information Coefficient, Rank IC)·NRMSE 단일 패스 스코어러 채택; 중복 Trial 제거·동점 평균 순위로 순열 불변성 보장) |
| **Layer A-2 · Purged OOB Bootstrap** ([`overfit_bootstrap.py`](../../core/src/model/optimization/overfit/overfit_bootstrap.py)) | **② 특정 레짐 의존 우연성 & 기준선 대비 무개선**: 특정 구간 운에 기대거나 기본 기준선보다 낫지 않은 취약 후보 | $B=200$회 Purged OOB 분할에서 후보와 기준선(Default/Uniform)을 동시 평가해 평균 유효성·하위 분위수($q_\alpha > 0$)·열위 비율($L_{\text{ratio}} \le 0.45$) 3중 기각 판정; 비연속 인덱스 이어붙이기 왜곡을 없애기 위해 원본 위상 Rank IC와 연속 세그먼트($\ge 60$행) 한정 롤링 정보 비율(Information Coefficient Information Ratio, ICIR) 적용 |
| **Layer B · OOF DSR** ([`overfit_oof_dsr.py`](../../core/src/model/optimization/overfit/overfit_oof_dsr.py)) | **③ 다중검정 선택 편향(False Strategy) & 꼬리 비정규성**: 많은 Trial 중 우연히 높은 샤프 출현 + 왜도·첨도 과대추정 | 수축 샤프 비율(Deflated Sharpe Ratio, DSR)에 비중첩 유효 표본 $T_{\text{eff}}=\lfloor N/h \rfloor$과 보유 주기 샤프 척도, 비정규(왜도·첨도) 표준오차(분산 퇴화 시 Lo 정규분포 보수적 폴백)를 적용; Auto-Retry 및 앙상블 전 시행 샤프를 누락 없이 누적($K$) |

### 4.3 Post-HPO 자동 보정 및 5종 `selection_source` 상태 전이

과적합 감사 결과에 따라 5종 `selection_source`(`best_trial` · `fallback_trial` · `auto_retry_trial` · `regularized_baseline` · `default`) 중 단 하나가 확정되며, 최종 기준선 폴백 시 고정 파라미터($K=1$)로 간주해 `pbo=None` 처리함으로써 폐기된 Study PBO에 의한 이중 탈락(Double Jeopardy)을 차단한다(진단용 `pbo_report`는 보존).

```mermaid
stateDiagram-v2
    direction LR
    [*] --> PrimaryHPO : Default CV 완료
    PrimaryHPO --> DefaultFallback : 유효 Trial 0건 (default · pbo=None)
    PrimaryHPO --> StudyPBO : 완료 Trial >= 1건

    StudyPBO --> AutoRetry : PBO > 0.50 & Auto-Retry 활성
    StudyPBO --> TopKGuard : PBO <= 0.50
    StudyPBO --> RegFallback : PBO > 0.50 & 미재탐색

    AutoRetry --> TrialConfirmed : Retry PBO · 누적DSR(N1+N2) · OOB 통과 (auto_retry_trial)
    AutoRetry --> RegFallback : Retry 실패

    TopKGuard --> TrialConfirmed : 1순위 통과(best_trial) / 차순위 통과(fallback_trial)
    TopKGuard --> RegFallback : Top-K 전원 기각

    TrialConfirmed --> FullRefit : 확정 1회 Refit · pred_std_ 동결
    RegFallback --> FullRefit : regularized_baseline (K=1 · pbo=None)
    DefaultFallback --> FullRefit : default (pbo=None)
    FullRefit --> [*]
```

### 단일 HPO vs 이기종 앙상블 과적합 방어 적용 매트릭스

| 방어 계층 | 단일 모델 HPO (`WalkForwardOptimizer`) | 이기종 앙상블 (`optimize_ensemble` · `prune_ensemble_weights`) |
| :--- | :--- | :--- |
| **In-Loop 소프트 페널티** | Fold별 RIR · MDD · HAC $t$-stat · NRMSE + $\sigma_{\text{down}}$ | 미적용 *(순수 L1·L2 복합 스코어 직결 + 실시간 이중 가드)* |
| **CSCV PBO (`Layer A-1`)** | 1차 Study 감사 → 초과 시 보수 공간 1회 Auto-Retry → 재감사 | 반복 탐색 완료 직후 전체 후보 예측 이력 사후 감사 |
| **Purged OOB (`Layer A-2`)** | Post-HPO Top-K 단락 실행 (기준선 = Default OOF) | 최고점 경신·DSR 통과 후보 및 가지치기 후보 단락 실행 (기준선 = `1/M` 균등 OOF) |
| **OOF DSR (`Layer B`)** | 완료 Trial 누적 샤프($N_1$ 또는 $N_1+N_2$); 폴백 시 $K=1$ | 균등 기준선부터 탐색·가지치기 전 시행 샤프 실시간 누적($K$) |

## 5. 이기종 앙상블 디리클레 심플렉스 탐색 & 2단계 가지치기

[`optimize_ensemble`](../../core/src/model/optimization/ensemble_optimizer.py)은 [`build_uniform_ensemble`](../../core/src/model/core/ensemble/ensemble_builder.py) `1/M` 균등 기준선에서 출발해 확률 단체(Probability Simplex: 가중치 합 1, 비음수) 상의 전역(30%)·국소(70%) 디리클레 샘플링을 수행하고, [`prune_ensemble_weights`](../../core/src/model/optimization/ensemble_pruner.py)가 미세 노이즈 가중치와 불필요 모델을 2단계로 제거한다.

```mermaid
flowchart LR
    subgraph S1["확률 단체 디리클레 탐색"]
        IN["적격 풀 (M >= 2) · OOF"] --> UNI["1/M 균등 기준선 · 분할 1회"] --> LP{"반복 (100 · 인내 20)"}
        LP -->|30% 전역| GD["Dir(1..1)"]
        LP -->|70% 국소| LD["Dir(15 * w_best)"]
        GD & LD --> EV["복합점수 · DSR → OOB 단락"] --> LP
    end
    subgraph S2["PBO 감사 · 2단계 가지치기"]
        PBO["CSCV PBO 감사"] --> ST1["Stage 1: w < 0.02 절삭"] --> ST2["Stage 2: 후진 소거 (>= 2종)"] --> OUT["정예 가중치 패키지"]
    end
    LP -->|탐색 종료| PBO
```

- **이중 허용 오차 & 단락 검증**: 가지치기 단계에서는 직전 스텝(`current_score`)과 가지치기 전(`pre_pruning_score`) 양쪽 허용 하락 폭을 동시 검증해 점진적 성능 침식을 막고, 기준 미달 후보는 부트스트랩을 단락 스킵하되 다중검정 모수($K$) 무결성을 위해 전 후보 샤프를 빠짐없이 누적한다.

## 6. 핵심 설계 트레이드오프 (Why This, Not That)

| 설계 결정 | 채택안 | 기각 대안 | 왜 이 설계를 선택했는가 (실무 · 수리적 근거) |
| :--- | :--- | :--- | :--- |
| **조기종료 검증 격리** | 학습 Fold 말단 **Purged Inner Validation** | 외부 Fold 직접 조기종료 / 중첩 교차검증(Nested CV) | 외부 Fold 직접 사용 시 OOF 낙관 편향 발생; Nested CV는 연산 폭증(5×5) 초래 → 단일 퍼지 분할로 누수 차단과 연산 효율 동시 달성 |
| **Fold 강건성 · 게이트 유도** | **하방 편차($\sigma_{\text{down}}$) + 4종 소프트 배리어** | 전체 표준편차 + 하드 탈락 | 표준편차는 상방 초과 알파까지 벌점화하고 하드 탈락은 TPE 경사 정보를 소실 → 취약 Fold만 억제하며 게이트 통과 영역으로 유도 |
| **Study PBO 초과 대응** | **보수 공간 1회 Auto-Retry → 강정규화 폴백(`pbo=None`)** | 즉시 폐기 / 비정규화 Default 폴백 | 비정규화 기본값(`max_depth=None` 등)은 오히려 과적합을 악화 → 저용량·고규제 축소 공간에서 1회 구제 후 누적 DSR($N_1+N_2$)로 검증하고, 최종 폴백 시 고정 파라미터($K=1$)로 간주해 이중 탈락 차단 |
| **앙상블 가중치 결합** | **확률 단체 디리클레 + 2단계 가지치기** | 비제약 최소제곱(Ordinary Least Squares, OLS) 스태킹 / 경사하강법 | 복합 스코어(`MDA`·`Rank IC`·`ICIR`)는 비미분 함수이며 OLS는 음수 가중치 상쇄 과적합 유발 → 비음수 볼록 결합과 노이즈 절삭으로 분산 절감 |
