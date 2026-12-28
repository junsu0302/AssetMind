[← AssetMind README](../../README.md) · [전체 파이프라인](./data_pipeline.md) · [데이터 흐름](./data_flow.md) · [Bronze](./bronze.md) · [Silver](./silver.md) · [Gold](./gold.md) | [모델링 전체](./modeling_pipeline.md) · **모델 코어** · [최적화·과적합](./modeling_optimization.md) · [평가·거버넌스](./modeling_evaluation.md)

# AssetMind 모델 코어 · 학습 무결성 & 소표본 용량 제어

> **한 줄 요약**: 20거래일 KOSPI 소표본 금융 시계열에서 편향-분산 균형과 앙상블 잔차 다각화를 확보하는 4대 이질 패밀리 8종 머신러닝(Machine Learning, ML)·딥러닝(Deep Learning, DL) 코어, `AbstractRegressor` 다형성 객체 계층, DL 학습 무결성 6대 계약 및 소표본 용량 상한 설계
>
> **코어 실행 흐름**: `AbstractRegressor 통합 계약` → **`AbstractMLRegressor`(4종) / `AbstractDLRegressor`(4종 · 순수 `nn.Module` 합성)**(`_isolated_torch_rng` · 스케일 적응형 후버 손실 · `AdamW` 감쇠 분리 · `best_iteration_`·`pred_std_` 영속화) → **`WeightedEnsembleRegressor`**(확률 단체 비음수 결합 · 가지치기 · 이기종 직렬화)

| 항목 | 현행 기준 |
| :--- | :--- |
| **문서 범위** | 4대 패밀리 8종 선정 근거 · 실제 클래스 계층(`classDiagram`) · DL 학습·체크포인트 실행 시퀀스(`sequenceDiagram`) · 금융 시계열 학습 무결성 6대 계약 · 소표본 용량 제어 및 설계 선택 근거 |
| **연관 문서** | 전체 컴포넌트·실행 흐름·XAI·배포 → [모델링 전체](./modeling_pipeline.md) / 퍼지 분할·HPO·3중 과적합·디리클레 앙상블 → [최적화·과적합](./modeling_optimization.md) / 홀드아웃 1회 감사·5대 게이트·설정 단일 진실 공급원(Single Source of Truth, SSOT) → [평가·거버넌스](./modeling_evaluation.md) |
| **핵심 모듈** | [`abstract_regressor.py`](../../core/src/model/core/base/abstract_regressor.py) · [`abstract_ml_regressor.py`](../../core/src/model/core/base/abstract_ml_regressor.py) · [`abstract_dl_regressor.py`](../../core/src/model/core/base/abstract_dl_regressor.py) · [`abstract_ensemble_regressor.py`](../../core/src/model/core/base/abstract_ensemble_regressor.py) · [`core/ml/`](../../core/src/model/core/ml/xgboost_regressor.py) · [`core/dl/`](../../core/src/model/core/dl/tcn_regressor.py) · [`weighted_ensemble_regressor.py`](../../core/src/model/core/ensemble/weighted_ensemble_regressor.py) · [`search_space.py`](../../core/src/model/optimization/search_space.py) |

## 1. 4대 이질 패밀리 8종 포트폴리오 선정 근거

단일 모델 군집(예: 부스팅 트리 단독)에 편중되면 레짐 전환 시 예측 오차가 동반 붕괴한다. AssetMind는 **유도 편향(Inductive Bias)이 서로 다른 4대 패밀리 8종**을 교차 배치해 벤치마크 공정성과 앙상블 잔차 비상관화(다각화) 기반을 동시에 확보한다.

```mermaid
flowchart LR
    subgraph FAM["4대 이질 유도 편향 패밀리 (8종)"]
        F1["1. 선형 · 배깅 (ElasticNet · RandomForest)"]
        F2["2. 비대칭 · 대칭 부스팅 (XGBoost · CatBoost)"]
        F3["3. 2D 정형 딥러닝 (TabularResNet · DCNv2 · FTTransformer)"]
        F4["4. 3D 시계열 딥러닝 (TCN)"]
    end
    subgraph ROLE["소표본 금융 시계열 상호 보완 역할"]
        R1["고편향 기준선 · 이상치 분산 억제"]
        R2["국소 비선형 분할 vs 전역 대칭 규제"]
        R3["연속 매니폴드 · 명시 다항 교차 · 동적 어텐션"]
        R4["단기 10일 궤적의 인과 합성곱 포착"]
    end
    F1 --> R1
    F2 --> R2
    F3 --> R3
    F4 --> R4
    R1 & R2 & R3 & R4 --> ENS["WeightedEnsembleRegressor (확률 단체 비음수 결합)"]
```

| 패밀리 · 구현 클래스 | 왜 이 모델을 선택했는가 (편향-분산 · 앙상블 다양성 역할) | 아키텍처 특성 · 디바이스 · 직렬화 |
| :--- | :--- | :--- |
| **1. 선형 기준선** · [`ElasticNetRegressor`](../../core/src/model/core/ml/elasticnet_regressor.py) | 비선형 모델이 실제로 선형 대조군보다 나은지 판별하는 고편향·저분산 기준선이자, 다중공선성 매크로·수급 피처의 L1+L2 축소 축 | `ElasticNet` · `cpu` · `joblib` |
| **1. 배깅(Bagging)** · [`RandomForestRegressor`](../../core/src/model/core/ml/random_forest_regressor.py) | 부스팅과 달리 순차 잔차 증폭이 없는 독립 병렬 트리 평균으로 극단 수익률 이상치에 대한 분산 안정성 축 담당 | 병렬 트리 평균 · `cpu` · `joblib` |
| **2. 비대칭 부스팅** · [`XGBoostRegressor`](../../core/src/model/core/ml/xgboost_regressor.py) | 깊이 우선 비대칭 분할로 국소 레짐의 비선형 임계치 상호작용을 포착하는 핵심 정형 알파 엔진 | `eval_set` 조기종료 · `cpu`/`cuda` · `joblib` |
| **2. 대칭 부스팅** · [`CatBoostRegressor`](../../core/src/model/core/ml/catboost_regressor.py) | 동일 깊이 전역 조건(Oblivious Tree)으로 비대칭 트리 대비 소표본 분산을 구조적으로 억제해 XGBoost와 잔차 비상관 보완 | `allow_writing_files=False` · `cpu`/`cuda` · `joblib` |
| **3. 2D DL · 잔차** · [`TabularResNetRegressor`](../../core/src/model/core/dl/tabular_resnet_regressor.py) | 트리의 계단형 결정 경계와 대비되는 연속 매니폴드 표현 축; 항등 잔차 연결로 소규모 심층 회귀의 기울기 안정성 확보 | [`TabularResNetNetwork`](../../core/src/model/core/dl/network/tabular_resnet_network.py) Pre-Norm(`BN→Linear→SiLU→Dropout`) · `cpu`/`cuda`/`mps` · `torch.save` |
| **3. 2D DL · 명시 교차** · [`DCNv2Regressor`](../../core/src/model/core/dl/dcn_v2_regressor.py) | 저차·고차 팩터 곱셈 상호작용을 명시 교차층(Cross Network)으로 직접 학습해 비명시 다층 퍼셉트론(Multi-Layer Perceptron, MLP)의 과매개변수화 완화 | [`DCNv2Network`](../../core/src/model/core/dl/network/dcn_v2_network.py) Full-Rank Cross + Deep MLP · `cpu`/`cuda`/`mps` · `torch.save` |
| **3. 2D DL · 어텐션** · [`FTTransformerRegressor`](../../core/src/model/core/dl/ft_transformer_regressor.py) | 피처별 독립 토큰과 자기주의(Self-Attention)로 시장 국면에 따라 동적 피처 가중을 재조정하는 고차 관계 축 | [`FTTransformerNetwork`](../../core/src/model/core/dl/network/ft_transformer_network.py) 토큰+`[CLS]`+Pre-Norm(GELU) · `cpu`/`cuda`/`mps` · `torch.save` |
| **4. 3D 시계열 DL** · [`TCNRegressor`](../../core/src/model/core/dl/tcn_regressor.py) | 단일 시점(2D) 정형 모델 7종이 놓치는 단기 연속 궤적(10영업일)을 시간 합성곱 신경망(Temporal Convolutional Network, TCN) 인과 합성곱으로 보완해 시간축 다양성 확보 | [`TCNNetwork`](../../core/src/model/core/dl/network/tcn_network.py) 좌측 `replicate` 패딩 `(N, F, L)` + 지수 팽창 인과 `Conv1d` · `cpu`/`cuda`/`mps` · `torch.save` |
| **앙상블 결합기** · [`WeightedEnsembleRegressor`](../../core/src/model/core/ensemble/weighted_ensemble_regressor.py) | 확률 단체(Probability Simplex: 가중치 합 1, 비음수) 결합으로 음수 가중치 상쇄 과적합을 차단하고 2D/3D 이기종 추론 통합 | 활성 모델 선형 내적 · `prune_models` 가지치기 · 이기종 `joblib` 직렬화 |

## 2. 객체 계층 구조 — 모델 코어 클래스 다이어그램

모든 단일 회귀기 8종과 앙상블 결합기는 [`AbstractRegressor`](../../core/src/model/core/base/abstract_regressor.py) 통합 계약을 상속하고, DL 4종은 공통 학습 루프([`AbstractDLRegressor`](../../core/src/model/core/base/abstract_dl_regressor.py))와 순수 PyTorch 신경망(`core/dl/network/*.py`)을 합성(Composition)으로 물리 분리한다.

```mermaid
classDiagram
    class AbstractRegressor {
        <<abstract>>
        +fit(X_train, y_train, X_val, y_val)* Self
        +predict(X_test)* Series
        +get_params() dict
        +set_params() Self
        +save_artifact(path) None
        +load_artifact(path) Self
        +get_feature_importance() Series
    }
    class AbstractMLRegressor {
        <<abstract>>
        +Any model
        #_build_estimator()* Any
    }
    class AbstractDLRegressor {
        <<abstract>>
        +nn.Module network
        +int best_iteration_
        +float pred_std_
        #_build_network(input_dim)* nn.Module
    }
    class AbstractEnsembleRegressor {
        <<abstract>>
        +dict base_models
        +dict weights
        +list pruned_models
        +fit_weights(weights, audit_metadata) Self
        +predict_from_matrix(prediction_matrix) Series
        +prune_models(names) Self
    }

    class ElasticNetRegressor
    class RandomForestRegressor
    class XGBoostRegressor
    class CatBoostRegressor

    class TabularResNetRegressor
    class DCNv2Regressor
    class FTTransformerRegressor
    class TCNRegressor

    class TabularResNetNetwork {
        <<nn.Module>>
    }
    class DCNv2Network {
        <<nn.Module>>
    }
    class FTTransformerNetwork {
        <<nn.Module>>
    }
    class TCNNetwork {
        <<nn.Module>>
    }
    class WeightedEnsembleRegressor {
        +fit_weights(weights, audit_metadata, normalize) Self
        +get_model_names() list
    }

    AbstractRegressor <|-- AbstractMLRegressor
    AbstractRegressor <|-- AbstractDLRegressor
    AbstractRegressor <|-- AbstractEnsembleRegressor

    AbstractMLRegressor <|-- ElasticNetRegressor
    AbstractMLRegressor <|-- RandomForestRegressor
    AbstractMLRegressor <|-- XGBoostRegressor
    AbstractMLRegressor <|-- CatBoostRegressor

    AbstractDLRegressor <|-- TabularResNetRegressor
    AbstractDLRegressor <|-- DCNv2Regressor
    AbstractDLRegressor <|-- FTTransformerRegressor
    AbstractDLRegressor <|-- TCNRegressor

    TabularResNetRegressor *-- TabularResNetNetwork : network 합성
    DCNv2Regressor *-- DCNv2Network : network 합성
    FTTransformerRegressor *-- FTTransformerNetwork : network 합성
    TCNRegressor *-- TCNNetwork : network 합성

    AbstractEnsembleRegressor <|-- WeightedEnsembleRegressor
    WeightedEnsembleRegressor o-- AbstractRegressor : base_models 결합
```

### 클래스 계층 설계 해설 (역할 분리 · 확장 포인트)

- **단일 최상위 계약 (`AbstractRegressor`)**: 최적화·평가·XAI·배포 계층이 ML(`scikit-learn`/`XGBoost`/`CatBoost`), DL(`PyTorch`), 이기종 앙상블을 구분하지 않고 `fit`·`predict`·`save_artifact`·`load_artifact` 단일 인터페이스로 다루도록 다형성 경계를 고정했다.
- **템플릿 메서드 확장 포인트 (`_build_estimator` vs `_build_network`)**: ML 4종은 추정기 조립만, DL 4종은 순수 `nn.Module` 조립만 하위 클래스가 구현한다. 학습 루프·조기종료·RNG 격리·체크포인트 직렬화는 추상 베이스(`AbstractMLRegressor`, `AbstractDLRegressor`)에 집중해 모델 추가 시 무결성 코드 중복을 차단한다.
- **상속이 아닌 합성(`*--`)으로 신경망 분리**: DL 회귀기가 `nn.Module`을 직접 상속하지 않고 `network` 속성으로 합성(Composition)해, PyTorch 텐서 연산 그래프와 scikit-learn 스타일 학습 생명주기·`best_iteration_`·`pred_std_` 상태 관리를 독립적으로 유지한다.
- **집합(`o--`) 기반 이기종 앙상블 (`WeightedEnsembleRegressor`)**: 사전 학습된 `AbstractRegressor` 적격 풀을 `base_models`로 참조 결합하며, 저장 시 하위 DL 모델만 임시 `cpu`로 이동 후 원복해 GPU/MPS↔CPU 이기종 직렬화 충돌을 방지한다.

## 3. DL 학습 무결성 · 체크포인트 생명주기 — 시퀀스 다이어그램

금융 수익률 학습에서 발생하는 기울기 폭발·검증셋 누수·전역 난수 오염·이기종 디바이스 복원 오류를 [`AbstractDLRegressor`](../../core/src/model/core/base/abstract_dl_regressor.py) 내부 계약으로 차단하는 실행 순서다.

```mermaid
sequenceDiagram
    autonumber
    participant WFO as WalkForwardOptimizer
    participant DL as AbstractDLRegressor
    participant RNG as _isolated_torch_rng
    participant Net as nn.Module (ResNet · DCNv2 · FTT · TCN)
    participant Disk as Artifact Storage (torch.save)

    WFO->>DL: fit(X_fit, y_fit, X_inner_val, y_inner_val, sample_weight)
    DL->>RNG: fork_rng(대상 디바이스 한정) + 로컬 CPU Generator 생성
    DL->>DL: y_fit 표준편차로 스케일 적응형 Huber delta_eff 산출 (y_val 미참조)
    DL->>Net: _build_network(input_dim) 및 디바이스 일괄 적재
    DL->>DL: AdamW 파라미터 그룹 분리 (bias · norm · bn · ln → weight_decay=0.0)
    loop epoch = 0 .. max_epochs - 1
        DL->>Net: 미니배치 순전파·역전파 (잔여 1샘플 배치만 drop_last · grad_clip_norm 적용)
        opt X_inner_val 존재 (조기종료 활성)
            DL->>Net: eval() 모드 검증 손실 산출
            alt 검증 손실 개선 (min_delta 초과)
                DL->>DL: 최적 state_dict 스냅샷 및 best_iteration_ 갱신
            else patience 초과
                DL->>DL: 최적 가중치 복원 후 조기종료
            end
        end
    end
    DL-->>WFO: 학습 완료 모델 반환 (best_iteration_ 노출 → Full Refit 전파)

    WFO->>DL: save_artifact(path) (OOF 동결 pred_std_ · best_iteration_ · state_dict 통합)
    DL->>Disk: torch.save() 영속화
    WFO->>DL: load_artifact(path)
    Disk-->>DL: torch.load(map_location="cpu") 로드 → 대상 디바이스 재매핑 · eval() 강제
```

### 금융 시계열 학습 무결성 6대 계약

DL 기본 손실은 타깃 스케일 변화(원시 수익률 vs Z-점수)와 검증셋 누수를 동시 차단하는 **스케일 적응형 후버 손실(Huber Loss)**이다(`y_val` 배제, 영분산 시 `1.0` 폴백):

$$
\delta_{\text{eff}} = \hat{\sigma}_{y_{\text{train}}} \cdot \delta_{\text{huber}}
$$

| 무결성 계약 · 모듈 | 차단하는 실패 모드 | 강제 설계 규칙 |
| :--- | :--- | :--- |
| **1. 스케일 적응형 후버 손실** ([`abstract_dl_regressor.py`](../../core/src/model/core/base/abstract_dl_regressor.py)) | 금융 수익률 두꺼운 꼬리(Fat-tail) 극단치에 의한 평균 제곱 오차(Mean Squared Error, MSE) 기울기 폭발 및 검증 타깃 분포 누수 | `"huber"`/`"mse"` 외 조기 실패(Fail-Fast); `y_train` 표준편차만으로 $\delta_{\text{eff}}$ 산출 후 학습·검증 손실에 일관 적용 |
| **2. `AdamW` 감쇠 파라미터 분리** ([`abstract_dl_regressor.py`](../../core/src/model/core/base/abstract_dl_regressor.py)) | 정규화(`BN`/`LN`) 스케일·편향까지 L2 감쇠가 적용되어 소표본 DL 표현력이 조기 소멸하는 현상 | 1D 이하 텐서 및 `bias`·`norm`·`bn`·`ln` 파라미터를 `weight_decay=0.0` 그룹으로 분리 |
| **3. 디바이스 RNG 격리 & 배치 보호** ([`abstract_dl_regressor.py`](../../core/src/model/core/base/abstract_dl_regressor.py)) | 전역 난수 생성기(Random Number Generator, RNG) 오염에 의한 비결정성 전파 및 `BatchNorm1d` 1샘플 분산 붕괴 | 대상 디바이스 한정 `fork_rng` 격리와 로컬 CPU `Generator` 셔플; 잔여 `1`샘플 배치만 `drop_last` |
| **4. 체크포인트 상태 영속화** ([`abstract_dl_regressor.py`](../../core/src/model/core/base/abstract_dl_regressor.py) · [`abstract_ensemble_regressor.py`](../../core/src/model/core/base/abstract_ensemble_regressor.py)) | GPU/MPS↔CPU 이기종 복원 오류, 추론 시 드롭아웃 잔존, `best_iteration_`·동결 `pred_std_` 유실로 인한 사후 편향 | DL 체크포인트에 `best_iteration_`·`pred_std_`·가중치 통합 저장; 앙상블은 DL 임시 `cpu` 이동 저장 후 `finally` 원복, 복원 시 디바이스 재매핑·`.eval()` 강제 |
| **5. `CatBoost` 침묵 트리 절단 차단** ([`catboost_regressor.py`](../../core/src/model/core/ml/catboost_regressor.py)) | 조기종료 미요청 `eval_set` 전달 시 기본 `use_best_model=True`가 검증셋 기준으로 트리를 몰래 절단하는 누수·Full Refit 불일치 | `early_stopping_rounds`/`od_wait`와 `use_best_model` 모두 미지정이면 `use_best_model=False` 명시 강제 |
| **6. 앙상블 스키마·상수 붕괴 가드** ([`abstract_ensemble_regressor.py`](../../core/src/model/core/base/abstract_ensemble_regressor.py) · [`weighted_ensemble_regressor.py`](../../core/src/model/core/ensemble/weighted_ensemble_regressor.py)) | 음수 가중치 상쇄 과적합, 전 모델 상수 예측 붕괴 및 미등록·가지치기 탈락 모델 혼입 | 확률 단체 이탈·전 활성 상수 예측·가지치기 대상 양수 가중치·비유한 입력을 Fail-Fast 차단 |

## 4. 소표본 용량 상한 & 핵심 설계 선택 이유

20거래일 스윙 예측의 유효 독립 표본 제약 하에서 하이퍼파라미터 최적화(Hyperparameter Optimization, HPO)가 고분산 구조를 탐색하지 못하도록 **패밀리별 모델 용량 상한과 경량 DL 백본을 구조적으로 고정**하고, 탐색 자유도는 규제·학습률·손실 강건성 축에 집중한다(정확한 파라미터 격자와 경계 도달 감사 `audit_search_space_boundaries`는 [`search_space.py`](../../core/src/model/optimization/search_space.py)에 단일 정의).

| 패밀리 (대상 모델) | 고정 용량 상한 · 경량 백본 | 주요 HPO 탐색 축 | 소표본 과적합 방어 효과 |
| :--- | :--- | :--- | :--- |
| **선형 기준선** (`ElasticNet`) | 선형 모델 · 조기종료 미적용 | `alpha`(log), `l1_ratio` | L1 희소화·L2 축소 비율만으로 고차원 공선성 분산 억제 |
| **배깅 · 부스팅 트리** (`RandomForest` · `XGBoost` · `CatBoost`) | 얕은 깊이 상한(`max_depth`/`depth` `2~5`), 높은 최소 리프 제약(`>= 10`) | 트리 수, 학습률(log), L1/L2·`gamma`·`random_strength`, 서브샘플링, 강건 손실(Huber·MAE 포함) | 깊은 리프 분할 금지와 높은 리프 표본 하한·강건 손실로 극단 수익률 노이즈 암기 차단 |
| **2D 정형 DL** (`TabularResNet` · `DCNv2` · `FTTransformer`) | 경량 고정 백본(`ResNet` 2블록 64D · `DCNv2` 2층 교차+(64,64) · `FTT` 1층 24D 2-Head) | `dropout_rate`, `learning_rate`(log), `weight_decay`(log), `max_epochs`, `grad_clip_norm` | 아키텍처 구조 탐색 배제로 HPO 자유도 폭발과 어텐션·심층망 과매개변수화 차단 |
| **3D 시계열 DL** (`TCN`) | 경량 인과 백본(`sequence_length=10`, 좁은 채널 `(16, 8)`, 커널 `3`, `BN` 비활성화) | 높은 `dropout_rate`, 강한 `weight_decay`, `learning_rate`, `max_epochs`, `grad_clip_norm` | 짧은 인과 창·좁은 채널·강한 정규화로 3D 시계열 경로의 단기 노이즈 암기 억제 |

### 모델 코어 핵심 설계 트레이드오프 (Why This, Not That)

| 설계 결정 | 채택안 | 기각 대안 | 왜 이 설계를 선택했는가 (근거) |
| :--- | :--- | :--- | :--- |
| **DL 구조 분리** | **`AbstractDLRegressor`(학습 루프) + 순수 `nn.Module` 합성** | 모델마다 학습 루프·체크포인트 중복 작성 | 스케일 적응형 Huber, `AdamW` 감쇠 분리, RNG 격리, `best_iteration_` 추적을 단 한 곳에서 강제해 신규 DL 아키텍처 추가 시 무결성 드리프트를 원천 차단 |
| **DL 기본 손실 함수** | **스케일 적응형 Huber (`y_train` 표준편차 비례)** | 표준 MSE / 미분 근사 RankIC 커스텀 손실 | MSE는 금융 꼬리 이상치에 과민하고, 미분 근사 RankIC 손실은 소표본 미니배치에서 기울기가 불안정함(오버엔지니어링). 스케일 적응형 Huber가 안정성과 스케일 불변성을 동시에 충족 |
| **DL HPO 탐색 전략** | **경량 고정 백본 + 규제/학습률 중심 탐색** | 층 수·은닉 차원·헤드 수 동시 아키텍처 탐색(NAS) | 20일 중첩 소표본에서 아키텍처 축까지 열면 탐색 차원이 폭발해 CSCV PBO 과최적화로 직결됨. 용량 상한을 구조적으로 잠그고 규제 강도만 탐색 |
| **앙상블 결합 제약** | **확률 단체(비음수 · 합 1) 선형 결합** | 비제약 음수 가중치 허용 선형 결합 | 음수 가중치는 상관 높은 두 모델의 차분을 증폭해 훈련 구간 잔차를 암기하는 상쇄 과적합을 유발함. 비음수 볼록 결합이 일반화 안정성을 보장 |
