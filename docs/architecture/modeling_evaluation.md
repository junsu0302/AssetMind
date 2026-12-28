[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · [데이터 흐름](./data_flow.md) · [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) | [모델링 전체](./modeling_pipeline.md) · [모델 코어](./modeling_models.md) · [최적화·과적합](./modeling_optimization.md) · **평가·거버넌스**

# AssetMind 모델링 평가 · 거버넌스 & 설정 SSOT 상세 설계

> **한 줄 요약**: 아웃 오브 폴드(Out-of-Fold, OOF)에서 동결한 예측 표준편차(`pred_std_`)를 홀드아웃(Holdout)에 주입해 4계층 지표 · 베타 중립 통계/우월성 검정 · 5대 실패 폐쇄(Fail-Closed) 게이트 · Pydantic v2 교차 설정 단일 진실 공급원(Single Source of Truth, SSOT)으로 승격을 판정한다.
>
> **홀드아웃 감사 흐름**: `ModelConfig SSOT (build_evaluation_gates)` → **`ModelEvaluator`**(OOF 동결 `pred_std_` 주입 · 4계층 11지표 · 베타 중립 HAC) → **`ChampionModelSelector`**(Tier 1~5 Fail-Closed 게이트 · `QUALIFIED` 랭킹 · `dm_vs_zero`) → **`evaluate_ensemble`**(OOF 4게이트 · Holdout 5게이트 · OOF 1위 대비 DM/HAC · 4단계 Ablation · 잔차 다각화)

| 항목 | 현행 기준 |
| :--- | :--- |
| **문서 범위** | 홀드아웃 단 1회 감사 및 설정 SSOT — 평가·게이트·설정 스키마 객체 계층(`classDiagram`), 4계층 지표·순수 신호 스코어·통계 보정, 5대 Fail-Closed 게이트(`flowchart`), 앙상블 홀드아웃 감사(`sequenceDiagram`), Pydantic v2 교차 검증(`flowchart`), 핵심 설계 선택 근거 |
| **연관 문서** | 전체 컴포넌트·실행 흐름·XAI·배포 → [모델링 전체](./modeling_pipeline.md) / 4대 패밀리 8종·학습 무결성·소표본 용량 제어 → [모델 코어](./modeling_models.md) / Train/OOF 퍼지 분할·HPO·3중 과적합·디리클레 앙상블 → [최적화·과적합](./modeling_optimization.md) |
| **핵심 모듈** | [`schema.py`](../../core/src/model/evaluation/schema.py) · [`metrics.py`](../../core/src/model/evaluation/metrics.py) · [`composite_score.py`](../../core/src/model/evaluation/composite_score.py) · [`criteria.py`](../../core/src/model/evaluation/criteria.py) · [`ModelEvaluator`](../../core/src/model/evaluation/model_evaluator.py) · [`ChampionModelSelector`](../../core/src/model/evaluation/champion_selector.py) · [`evaluate_ensemble`](../../core/src/model/evaluation/ensemble_evaluator.py) · [`ModelConfig`](../../core/src/config/schemas/model/model.py) |

## 1. 객체 계층 구조 — 평가 · 게이트 · 설정 SSOT 클래스 다이어그램

평가 실행기([`ModelEvaluator`](../../core/src/model/evaluation/model_evaluator.py)), 챔피언 승격기([`ChampionModelSelector`](../../core/src/model/evaluation/champion_selector.py)), 5대 게이트 불변 DTO([`criteria.py`](../../core/src/model/evaluation/criteria.py)), 결과 스키마([`schema.py`](../../core/src/model/evaluation/schema.py)), 그리고 이들을 선언적으로 주입하는 Pydantic v2 [`ModelConfig`](../../core/src/config/schemas/model/model.py)의 정적 구조는 아래와 같다.

```mermaid
classDiagram
    class ModelConfig {
        <<Pydantic BaseConfig>>
        +ValidationConfig validation
        +EvaluationConfig evaluation
        +OptimizationConfig optimization
        +with_default_seed(seed) ModelConfig
    }
    class ValidationConfig {
        +DsrConfig dsr
        +PboConfig pbo
        +BootstrapOverfitConfig bootstrap
        +PostHpoSelectionConfig post_hpo
    }
    class EvaluationConfig {
        +MLValidityGateConfig ml_validity_gate
        +FactorQualityGateConfig factor_quality_gate
        +FinanceGateConfig finance_gate
        +StatisticalGateConfig statistical_gate
        +OverfitGateConfig overfit_gate
        +EvaluationWeightsConfig weights
        +ChampionFallbackConfig champion_fallback
    }
    class OptimizationConfig {
        +CrossValidationConfig cv
        +SingleHpoConfig hpo
        +SoftPenaltyConfig soft_penalty
        +EnsembleSearchConfig ensemble
        +EnsemblePruningConfig pruning
    }

    class ChampionModelSelector {
        +ModelEvaluator evaluator
        +from_config(model_config, evaluator) ChampionModelSelector
        +select_champion(models, X_test, y_test, opt_results) ChampionSelectionResult
    }
    class ModelEvaluator {
        +bool beta_neutral_tstat
        +evaluate(model, X_test, y_test, target_std) EvaluationResult
        +evaluate_predictions(y_true, y_pred, model_name) EvaluationResult
    }
    class EvaluationResult {
        <<frozen dataclass>>
        +str model_name
        +Series predictions
        +dict metrics
        +float composite_score
    }
    class ChampionSelectionResult {
        <<frozen dataclass>>
        +str champion_model_name
        +AbstractRegressor champion_model
        +DataFrame leaderboard
        +DataFrame audit_report
        +gate_spec_report() DataFrame
        +champion_summary_report() DataFrame
    }
    class OverfittingAuditResult {
        <<frozen dataclass>>
        +float gdr_score
        +float gdr_mdd
        +float rir
        +float dsr
        +float pbo
        +bool is_passed
        +list violations
    }
    class GateBundle["5대 Gate DTO · Weights (criteria.py)"] {
        <<frozen dataclasses>>
        +MLValidityGate
        +FactorQualityGate
        +FinanceGate
        +StatisticalGate
        +OverfitGate
        +Weights
    }

    ModelConfig *-- ValidationConfig
    ModelConfig *-- EvaluationConfig
    ModelConfig *-- OptimizationConfig
    ModelConfig ..> ChampionModelSelector : from_config → build_evaluation_gates
    ChampionModelSelector *-- ModelEvaluator : 예측 · 지표 산출 위임
    ChampionModelSelector *-- GateBundle : Tier 1~5 정책 보유
    ModelEvaluator ..> EvaluationResult : 산출
    ChampionModelSelector ..> ChampionSelectionResult : 승격 결과 반환
    ChampionSelectionResult *-- EvaluationResult : 후보별 평가 결과
    ChampionSelectionResult ..> OverfittingAuditResult : Tier 5 감사 근거
```

### 클래스 계층 설계 해설 (역할 분리 · 설정 경계)

- **설정 스키마(`ModelConfig`)와 실행 게이트 DTO(`criteria.py`)의 물리 분리**: `configs/model/`·`schemas/model`은 AWS Lambda(`arm64`) 경량 ETL 컨테이너에서도 `numpy`/`scipy` 없이 독립 로드되어야 한다. 순수 Python/Pydantic v2 설정 계층(`ValidationConfig` · `EvaluationConfig` · `OptimizationConfig`)이 로드 시점에 교차 SSOT를 검증하고, 실행 시점에만 `build_evaluation_gates`가 불변 게이트 DTO로 조립한다.
- **단일 모델 계측기(`ModelEvaluator`)와 다중 후보 거버넌스(`ChampionModelSelector`) 분리**: `ModelEvaluator`는 단일 모델 예측값에 OOF 동결 `pred_std_`를 주입해 4계층 11대 지표와 베타 중립 HAC 통계를 계측하고, `ChampionModelSelector`는 전 후보에 Tier 1~5 Fail-Closed 게이트·랭킹·`dm_vs_zero` 진단을 일괄 집행해 단일 평가 로직의 재사용성(CV·Holdout·앙상블 공통)을 확보한다.
- **불변 감사 증적 체인 (`EvaluationResult` · `OverfittingAuditResult` · `ChampionSelectionResult`)**: 후보별 평가 결과, Tier 5 과적합 위반 내역, 최종 승격·적격 풀(`qualified`)을 모두 불변(`frozen=True`) 데이터클래스로 고정하고 `gate_spec_report()`·`champion_summary_report()` 단일 인터페이스로 노출해 배포기·MLflow·시각화 간 보고서 드리프트를 차단한다.

## 2. 4계층 평가 지표 · 순수 신호 스코어 & 통계 보정

[`schema.py`](../../core/src/model/evaluation/schema.py)와 [`metrics.py`](../../core/src/model/evaluation/metrics.py)는 20영업일 중첩 시계열의 자기상관과 타깃 스케일 왜곡을 보정한 **4계층 11대 표준 지표**(`ModelEvaluator` 10대 원자 지표 + 수축 샤프 비율(Deflated Sharpe Ratio, `DSR`))를 산출한다.

### 2.1 4계층 11대 지표 역할 구분 (랭킹 vs 게이트)

| 평가 계층 | 표준 지표 (`EvaluationMetric`) | 산출 핵심 규격 ($h=20$, 연간 $A=252$) | 왜 이 계층으로 분리했는가 (역할 · 방어 효과) |
| :--- | :--- | :--- | :--- |
| **L1 · 머신러닝(Machine Learning, ML) 유효성** | 방향성 적중률(Mean Directional Accuracy, `MDA`), 평균 제곱근 오차(Root Mean Squared Error, `RMSE`), 평균 절대 오차(Mean Absolute Error, `MAE`) | 부호 일치율(무작위 `0.50`) 및 `target_std` 대비 정규화 오차 | **랭킹(30%) + Tier 1 게이트**: 스윙 매매의 최소 조건인 방향 예측력을 확인하고 상수 평균 이하 회귀 붕괴 차단 |
| **L2 · 팩터 품질** | 순위 정보 계수(Rank Information Coefficient, `RANK_IC`), 정보 비율(Information Coefficient Information Ratio, `ICIR`) | 위상별 비중첩 스피어만 상관 평균; `60`일 창·`30`일 보폭 롤링 `rank_ic` 평균/표준편차 | **랭킹(70%) + Tier 2 게이트**: 20일 중첩 상관 부풀림을 위상 평균으로 제거하고 극단치 강건 순위 단조성과 시계열 일관성 변별 |
| **L3 · 금융 성과** | 샤프 비율(Sharpe Ratio, `SIGNAL_SHARPE`), 소르티노 비율(Sortino Ratio, `SORTINO_RATIO`), 최대 낙폭(Maximum Drawdown, `MDD`) | OOF 동결 `pred_std_` 기반 연속 `tanh` 포지션 비중첩 위상 평균; 하방 편차 바닥선 및 타깃 스케일(Z-점수(Z-Score)/원시 수익률) 적응 낙폭 | **Tier 3 게이트 전용**: 수익성을 랭킹에 섞으면 상승장 편향 매수 모델이 과대 평가되므로 게이트로 격리해 위험조정수익·파산 위험만 통제 |
| **L4 · 통계 · 과적합** | `FACTOR_T_STAT`, `FACTOR_P_VAL`, `DSR` | 중첩 전략 수익률의 Newey-West 이분산·자기상관 일치(Heteroskedasticity and Autocorrelation Consistent, HAC) 검정($df = \max(2, \lfloor T/h \rfloor - 1)$) + 다중검정 보정 `DSR` | **Tier 4~5 게이트 전용**: 20일 자기상관과 다중검정 선택 편향을 보정해 통계적 우연 알파 승격 봉쇄 |

- **순수 신호(L1+L2) 전용 복합 스코어** ([`composite_score.py`](../../core/src/model/evaluation/composite_score.py)): HPO와 리더보드 랭킹은 방향성 30% + 순위·일관성 70% 단일 공식만 공유한다:

$$
S_{L1} = \operatorname{clip}\!\left(\frac{\text{MDA} - 0.50}{0.15},\; -1.0,\; 1.5\right), \qquad S_{L2} = 0.70\operatorname{clip}\!\left(\frac{\text{RankIC}}{0.15},\; -1.0,\; 1.5\right) + 0.30\operatorname{clip}\!\left(\frac{\text{ICIR}}{1.50},\; 0.0,\; 1.0\right)
$$

$$
\text{CompositeScore} = \frac{w_1 S_{L1} + w_2 S_{L2}}{w_1 + w_2} \qquad (w_1 = 0.30,\; w_2 = 0.70)
$$

### 2.2 3대 통계 보정 메커니즘 (왜 이 보정이 필수인가)

| 메커니즘 · 적용 위치 | AssetMind 보정 규격 | 왜 이 보정을 선택했는가 (방어하는 통계 착시) |
| :--- | :--- | :--- |
| **베타 중립 HAC 검정** (`ModelEvaluator` 기본 `beta_neutral_tstat=True`; 앙상블 직접 전략 평가는 `False`) | 포지션 평균 중심화 $\tilde{w}_t = w_t - \bar{w}$ 적용 → $\mathbb{E}[\tilde{w}_t y_t] = \operatorname{Cov}(w_t, y_t)$; 상수 예측은 즉시 `(0.0, 1.0)` 반환 | 장기 상승장에서 "항상 매수(Buy-and-Hold)"만 출력하는 모델이 시장 베타를 알파로 위장해 유의성 게이트를 통과하는 **베타 착시**를 원천 차단 |
| **Bartlett 커널 HAC 대역폭 상향** (`newey_west_tstat`, `diebold_mariano_test` 공통) | $h > 1$이면 대역폭 $L = \max\!\left(\lceil 1.5h \rceil,\; \lfloor 4(T/100)^{2/9} \rfloor\right)$ ($h=20$ 기준 $L \ge 30$) | 20일 중첩 수익률은 MA($h-1$) 자기상관을 가지므로 표준 $L=h-1$ 래그에서는 Bartlett 커널 감쇠로 고차 자기상관이 과소 반영되어 $t$-통계량이 부풀려지는 편향 해소 |
| **디볼드-마리아노(Diebold-Mariano, DM) 단측 우월성 & `dm_vs_zero`** ([`champion_selector.py`](../../core/src/model/evaluation/champion_selector.py) · [`ensemble_evaluator.py`](../../core/src/model/evaluation/ensemble_evaluator.py)) | HAC 보정 손실 차분(MSE/MAE) 단측 검정(도전자 우월성 `p <= 0.05`); `dm_vs_zero`는 Zero-Skill(`0` 예측) 대비 최종 챔피언의 MSE 우월성 감사(게이트 미차단) | 단순 복합 점수 우열만으로는 오차 감소의 통계적 유의성을 입증할 수 없으므로, 자기상관을 보정한 오차 우월성 검정으로 설명력을 강화 |

## 3. 5대 Fail-Closed 게이트 & 챔피언 승격 거버넌스

```mermaid
flowchart LR
    subgraph S1["홀드아웃 평가"]
        IN["Refit 후보 + Test"] --> EV["ModelEvaluator (OOF 동결 pred_std_)"] --> CTX["CV 기준 컨텍스트 결합"]
    end
    subgraph S2["5대 Fail-Closed 게이트"]
        CTX --> G14{"유한성 · Tier 1~4 통과?"}
        G14 -->|실패| DQ["DISQUALIFIED"]
        G14 -->|통과| G5{"Tier 5 OverfitGate 통과?"}
        G5 -->|실패| DQ
        G5 -->|통과| Q["QUALIFIED 풀 편입 · 랭킹"]
    end
    subgraph S3["승격 판정"]
        Q --> EMP{"적격 0건?"}
        EMP -->|예 기본| ERR["raise ValueError (승격 차단)"]
        EMP -->|예 fallback| FB["최다 통과 폴백"]
        EMP -->|아니오| WIN["Rank 1 챔피언 + dm_vs_zero"]
    end
```

전 게이트는 `NaN`/`±Inf` 비유한 값을 선제 차단해 부등식 침묵 우회를 봉쇄하며, 프로덕션 기본 `allow_fallback=False`로 전 후보 탈락 시 감사표와 함께 즉시 승격을 중단한다([`criteria.py`](../../core/src/model/evaluation/criteria.py)).

| Tier · 게이트 DTO | 통과 기준 (기본값) | 왜 이 임계치 · 규칙을 선택했는가 |
| :--- | :--- | :--- |
| **Tier 1 · `MLValidityGate`** | $\text{MDA} \ge 0.50$, $\text{RMSE} \le 1.00 \cdot \sigma_y$ | 동전 던지기(`0.50`)·상수 평균 예측($1.0 \cdot \sigma_y$)조차 못 넘는 기초 부적격 모델 즉시 배제 |
| **Tier 2 · `FactorQualityGate`** | $\text{Rank IC} > 0.00$ *(엄격 초과)*, $\text{ICIR} \ge 0.30$ | 양의 순위 단조성과 최소 시계열 일관성이 검증된 진성 팩터 신호만 통과 |
| **Tier 3 · `FinanceGate`** | $\text{Signal Sharpe} \ge 0.50$, $\text{Sortino} \ge 0.70$, $\text{MDD} \le 0.30$ | 신호 점수가 높아도 실전 위험조정수익 미달 또는 `30%` 초과 낙폭 모델 승격 차단 |
| **Tier 4 · `StatisticalGate`** | OOF 양측: $t_{\text{HAC}} \ge 1.96$ ($\alpha=0.05$) / 홀드아웃 단측: $t_{\text{HAC}} \ge 1.32$ ($\alpha=0.10$) | 장기 OOF는 양측으로 엄격 검증하되, 20일 비중첩 유효 표본이 적은 단기 홀드아웃에 양측 `1.96`을 일괄 강제하면 검정력 부족으로 진성 알파가 전원 탈락하는 2종 오류 발생 → 방향 확정 단측 확인 검정으로 이원화 |
| **Tier 5 · `OverfitGate`** | ① 일반화 열화율(Generalization Degradation Ratio, `GDR(Score)`) $\le 38.0\%$ (`raw_cv_score` 기준) ② 1차 선형 변동성 보정 `GDR(MDD)` $\le 30.0\% \cdot \max(1.0, \sigma_{\text{test}}/\sigma_{\text{cv}})$ *(단 $\text{MDD}_{\text{test}} \le 0.15$ 면제)* ③ 잔차 팽창비(Residual Inflation Ratio, `RIR`) $\le 1.25$ ④ `DSR` $\ge 0.80$ ⑤ 선택적 과적합 확률(Probability of Backtest Overfitting, `PBO`) $\le 0.50$ | CV 대비 홀드아웃 일반화 급락·잔차 팽창·다중검정 과적합을 통합 차단. 변동성 비율 제곱 대신 **1차 선형 보정**으로 위기 장세 오탐은 완화하되 과완화를 방지하며, `PBO`는 미제공(`None`/빈 매핑) 시 생략하되 범위 이탈·비유한·오염 입력은 Fail-Closed 즉시 탈락 |

## 4. 앙상블 홀드아웃 통합 감사 — 시퀀스 다이어그램 (`evaluate_ensemble`)

적격 풀(`qualified`, $M \ge 2$)과 [최적화·과적합 5절](./modeling_optimization.md)의 확정 가중치 패키지를 받아, [`evaluate_ensemble`](../../core/src/model/evaluation/ensemble_evaluator.py)이 입력·시계열 역전 조기 실패(Fail-Fast) 검증 후 홀드아웃 1회 통합 감사를 수행한다.

```mermaid
sequenceDiagram
    autonumber
    participant CALLER as 앙상블 파이프라인 (M >= 2)
    participant EE as evaluate_ensemble
    participant CRIT as criteria · composite_score
    participant MET as metrics (DM · HAC)

    CALLER->>EE: evaluate_ensemble(optimization_package, OOF, Test)
    EE->>EE: 입력·시계열 역전 Fail-Fast · 3종 앙상블(Weighted·Uniform·PrePruning) 합성 · OOF pred_std_ 동결
    EE->>CRIT: OOF 4게이트 & Holdout 5게이트 전수 감사
    CRIT-->>EE: test_audit_report · overfit_diagnostics_table (통과 모델만 test_leaderboard 편입)
    EE->>MET: 사전 확정 OOF 단일 1위 & 1/M 균등 대비 단측 DM · HAC 우월성 검정
    EE->>EE: 4단계 Ablation 분해 · 잔차 상관 및 유효 모델 수(N_eff) 산출
    EE-->>CALLER: 홀드아웃 통합 감사 패키지 반환
```

| 산출물 키 | 핵심 내용 | 왜 이 감사 표가 필요한가 (방어 효과) |
| :--- | :--- | :--- |
| **`test_audit_report` · `test_leaderboard`** | 앙상블 3종(`Weighted`·`Uniform`·`PrePruning`) + 단일 $M$종; OOF 동결 `frozen_pred_stds` 기반 5대 게이트, `overfit_gate_pass` 통과만 리더보드 편입 | 홀드아웃 사후 분산 누수 차단 및 감사표 통과 여부와 리더보드 노출 기준 100% 일치 |
| **`overfit_diagnostics_table`** | 전 후보 `cv_score`·`test_score`·`gdr_score`·`gdr_mdd`·`rir`·`dsr`(누적 샤프)·`pbo`·위반 사유 통합 진단 | 앙상블 탐색·가지치기에서 발생한 다중검정 비용까지 단일 모델과 동일 잣대로 감사 |
| **`superiority_table`** | `WeightedEnsemble` vs ① **사전 확정 OOF 단일 1위(`best_single_model_name`)** · ② `UniformEnsemble` 단측 DM(`MSE`/`MAE`)·HAC 검정 | 홀드아웃 사후 1위 비교로 발생하는 **테스트 선택 편향(Test Selection Bias)**을 차단하고, 1/M 균등 결합 대비 최적화 실익을 통계적으로 입증 |
| **`ablation_waterfall_table`** | 4단계 순차 분해: `1_best_single` → `2_uniform_baseline` → `3_pre_pruning` → `4_post_pruning` | 균등 결합·디리클레 탐색·2단계 가지치기 각 단계의 순기여를 분해해 성능 기여 없는 과잉 복잡도(오버엔지니어링) 여부 실증 |
| **`diversification_summary`** | 생존 정예 모델(`w_i > 1e-6`) 잔차 상관행렬·평균 상관, 유효 모델 수($N_{\text{eff}}$), 개별 모델 대비 `rmse`/`mdd` 감소율 | 특정 1종에 가중치가 쏠린 "무늬만 앙상블"을 정량 감사하고 실질 분산 절감 효과 검증 |

## 5. Pydantic v2 설정 SSOT & 교차 검증 (`configs/model/`)

[`ConfigManager`](../../core/src/config/schemas/config.py)와 [`core/src/config/schemas/model/`](../../core/src/config/schemas/model/__init__.py)의 20개 불변 스키마는 모두 [`BaseConfig`](../../core/src/config/schemas/base.py)(`frozen=True`, `extra="forbid"`, `allow_inf_nan=False`)를 상속하며, YAML 로드 시점([`load_config`](../../core/src/config/config.py))에 **시드 상속 · SSOT 드리프트 · 게이트 역전**을 ML/DL 의존성 없이 즉시 차단한다.

```mermaid
flowchart LR
    GS["global.seed (42)"]
    subgraph MC["ModelConfig (Pydantic v2 무의존성 SSOT)"]
        VAL["validation.yaml (DSR · PBO · Bootstrap · Auto-Retry)"]
        EVL["evaluation.yaml (5대 게이트 · 가중치 · Fail-Closed)"]
        OPT["optimization.yaml (CV · HPO · 소프트 페널티 · 앙상블)"]
    end
    GS -->|null 시 상속 · 0 보존| OPT
    VAL -->|DSR · PBO 상한 상속| EVL
    EVL -->|4게이트 역전 차단| OPT
```

| SSOT 파일 (상세 키 단일 원천) | 관리 정책 영역 | 핵심 기본값 · 교차 검증 불변식 |
| :--- | :--- | :--- |
| [`configs/model/validation.yaml`](../../configs/model/validation.yaml) | 3중 과적합 검증 · Post-HPO 자동 보정 | `DSR >= 0.80`, `PBO <= 0.50` (`warning 0.30`, `n_subblocks=6`), Purged `mbb` `60d`·`200회` (`ci_alpha=0.10`, `max_oob_loss_ratio=0.45`), Top-`5` · Auto-Retry(`0.5x`) · 기준선 폴백 |
| [`configs/model/evaluation.yaml`](../../configs/model/evaluation.yaml) | 5대 Fail-Closed 게이트 · 복합 가중치 · 승격 정책 | Tier 1(`MDA >= 0.50`, `NRMSE <= 1.00`), Tier 2(`Rank IC > 0`, `ICIR >= 0.30`), Tier 3(`Sharpe >= 0.50`, `Sortino >= 0.70`, `MDD <= 0.30`), Tier 4(`OOF 1.96` / `Holdout 1.32`), Tier 5(`GDR Score <= 38%`, `MDD <= 30%`, `RIR <= 1.25`, `DSR`/`PBO` `validation` 상속), `w1/w2 = 0.30/0.70`, `allow_fallback=false` |
| [`configs/model/optimization.yaml`](../../configs/model/optimization.yaml) | 시계열 CV · Optuna HPO · 소프트 페널티 · 앙상블/가지치기 | 5-Fold Expanding(`h=20`, `min_train_ratio=0.50`), `50` Trials(인내 `20`, 반감기 `1008d`), 소프트 페널티 4종(`evaluation` 4게이트 역전 차단, 상한 `0.50`), 디리클레 `100`회(국소 `0.70`, 집중도 `15.0`), 가지치기(`w < 0.02`, 최소 `2`종) |

- **왜 3파일 분리 + 로드 시점 교차 검증을 선택했는가**: 과거 DSR(`0.80` vs `0.95`), RIR(`1.20` vs `1.25`) 임계치가 최적화·평가 모듈에 흩어져 드리프트가 발생했다. 책임별로 YAML 3파일을 분리하되 `ModelConfig`가 로드 시점에 교차 상속과 역전(`soft_penalty`가 최종 게이트보다 느슨해지는 오류)을 Fail-Fast 차단해 설정 불일치를 원천 제거했다([`overfit_validation.md`](../decisions/overfit_validation.md)).
