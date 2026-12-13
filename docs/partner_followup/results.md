# 거래처 정책 진단 후속 결과

기존 Mixed 및 AM의 frozen checkpoint, 기존 Warehouse 관측·분류 예측·A 비용 표를 재사용했다. Distributor 재현성은 Mixed checkpoint 5개와 동일한 384개 수요 경로에서 수행했다. 여기서는 기존 RL 가중치를 복원했고 학습은 오프라인 readout과 로컬 공급 예측 기준선에 적용했다. [프로토콜](protocol.md) · [실행 설정과 해시](../../results/partner_followup/run.json)

## 1. 같은 이력에 대한 정책 probe

Mixed 수집 조건의 test ROC-AUC는 아래와 같다. 네 probe에 동일한 **51,200개 로컬 이력**을 제공했다. [두 수집 조건 전체 결과 및 AUC 구간](../../results/partner_followup/probe.csv) · [짝비교](../../results/partner_followup/probe_paired.csv) · [그림](../../results/partner_followup/01_probe_auc.png)

| 입력 | Retailer | Distributor |
| --- | ---: | ---: |
| 원래 로컬 이력 | 0.791 | 0.958 |
| Frozen Mixed hidden | 0.777 | 0.975 |
| Frozen AM embedding | 0.793 | 0.972 |
| Mixed hidden + AM embedding | 0.830 | 0.982 |

Mixed hidden에 AM embedding을 붙였을 때 log loss 짝차이는 Retailer −0.0466 [95% CI −0.0532, −0.0396], Distributor −0.0288 [−0.0308, −0.0266]이다. Base-stock 수집에서도 결합 probe의 ROC-AUC가 0.822·0.966이었고, Mixed hidden 단독은 0.772·0.945였다. Distributor 정책은 Mixed hidden 단독에서도 높은 ROC-AUC로 읽혔다. 두 표현을 결합하는 probe는 입력 차원도 늘어나는 비교다.

## 2. 원래 정책에서의 행동 선택 비용

같은 384개 Mixed snapshot에서 앞 32회로 발주를 고르고, 뒤 32회로 원래 정책에서의 비용을 평가했다. Regret은 실제 정책을 사용해 앞 32회에서 선택한 참조 발주 대비 비용이다. [전체 짝차이·구간](../../results/partner_followup/offline_cost.csv) · [Regret 그림](../../results/partner_followup/02_offline_regret.png)

| 선택 | Retailer 비용 / regret | Distributor 비용 / regret |
| --- | ---: | ---: |
| 기존 Mixed 실제 발주 | 825.12 / 21.30 | 825.12 / 21.30 |
| 50:50 평균 | 807.64 / 3.82 | 812.18 / 8.37 |
| 로컬 분류 확률 | 804.81 / 0.99 | 805.16 / 1.34 |
| 실제 B/S 참조 | 803.82 / 0.00 | 803.82 / 0.00 |

확률 가중 선택의 50:50 대비 비용 짝차이는 Retailer **−2.83** [−4.65, −1.09], Distributor **−7.02** [−8.71, −5.49]였다. Distributor의 Mixed 대비 −19.96 중 50:50 선택의 개선이 −12.94였고, 확률을 사용한 추가 차이가 −7.02였다. 실제 B/S를 유지하면 어느 거래처를 비교 대상으로 두든 동일한 물리 분기를 평가하므로 두 열의 Mixed 및 참조 비용은 같다.

Distributor에서 분류 오류는 24건이었다. 그중 확률 가중 선택이 참조와 같은 발주량을 고른 경우는 **15건**, regret이 5를 넘은 경우는 **6건**으로 후자의 평균은 21.66이었다. hard-label 발주는 오류 24건에서 평균 regret이 20.66, 확률 가중 발주는 3.58이었다. 정답 360건 중 Mixed의 비용과 참조의 비용 차이 절댓값이 1 이내인 경우는 **92건**이었다. 전체 384건 중 Mixed의 실제 발주량이 참조와 같았던 경우는 **90건**이었다. [사례별 집계](../../results/partner_followup/offline_cases.csv)

## 3. Distributor 재현성과 초기화

동일한 64개 test 경로에서 seed당 384개 snapshot을 사용했다. 총 **1,920개 snapshot, 4,915,200개 분기**를 계산했다. 256회 결과는 공통 24기간이고, 각 snapshot의 최초 64회 분기는 원래 종료 시점까지도 평가했다. 각 seed의 cold 및 warm 식별기는 각각 51,200개 test 행을 사용했다. [Seed별 비용과 disagreement](../../results/partner_followup/distributor_decision.csv) · [Seed·초기화별 식별](../../results/partner_followup/distributor_identify.csv)

| Mixed seed | 남은 episode의 held-out 가치, 64회 | 고정 24기간 held-out 가치, 256회 | 고정 24기간 선호 불일치 | Cold / warm 100기간 ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| 4 | 7.58 | 5.26 | 75.5% | 0.973 / 0.982 |
| 5 | 8.19 | 6.93 | 62.0% | 0.934 / 0.953 |
| 6 | 12.30 | 6.73 | 62.0% | 0.961 / 0.975 |
| 7 | 5.94 | 6.01 | 54.9% | 0.973 / 0.985 |
| 8 | 5.23 | 4.71 | 74.0% | 0.956 / 0.971 |

- 평가 길이를 24기간으로 고정했을 때 다섯 seed의 평균 정보 가치는 5.93 [5.47, 6.37]이었다. t=12, 44, 76에서는 각각 6.00 [4.71, 7.44], 5.17 [4.51, 5.90], 6.60 [5.73, 7.52]였다. 같은 경로에서 t=76과 t=44의 차이는 +1.43 [0.27, 2.61]이었다. [같은 평가 길이의 시간 대비](../../results/partner_followup/distributor_time_paired.csv) · [시간 비교 그림](../../results/partner_followup/03_distributor_fixed_horizon.png)
- 독립 블록당 16회에서 128회로 늘리면 최소 비용 발주량 집합이 겹치는 비율은 78.1%에서 90.5%, 후보 쌍 순서의 일치율은 87.6%에서 95.3%로 상승했다. [순위 안정성](../../results/partner_followup/distributor_ranking.csv) · [그림](../../results/partner_followup/04_distributor_ranking.png)
- 0–9기간 cold ROC-AUC는 seed에 따라 0.500–0.524, 40기간 warm-up 후에는 0.841–0.945였다. 100기간 전체에서도 warm 조건에서 더 높은 ROC-AUC를 기록했다. Warm 비교에서 상태는 burn-in을 반영하며 분류기는 평가 시작 후 로컬 관측만 받아 조건별로 적합했다. [초기화별 정확도 그림](../../results/partner_followup/05_distributor_warmup.png) · [같은 경로의 정확도 차이](../../results/partner_followup/distributor_warm_delta.csv)

## 4. 선정한 AM 보조 목표

**현재 로컬 이력으로 t+1…t+4와 t+5…t+8의 누적 실제 입고량을 각각 예측하는 두 출력의 보조 목표**를 선택했다. Seed 4 Mixed의 10기간 Ridge에서 test R²는 두 창에서 각각 **0.447, 0.436**이었다. 현재 행만 사용하면 **0.334, 0.230**이었다. 전체 t+1…t+8 누적량의 R²는 이력 사용 시 **0.618**, 현재 행 사용 시 **0.476**이었다. Base-stock 수집에서도 두 창의 R²는 각각 0.661과 0.612였다. 미결 주문이 있는데 입고가 없었던 기간 수는 두 창의 Mixed R²가 0.219와 0.204여서 보조 분석 지표로 두었다. [로컬 공급 예측 표](../../results/partner_followup/supply_targets.csv) · [그림](../../results/partner_followup/06_local_supply_targets.png)

두 창을 분리하면 기존 파이프라인의 가까운 입고와 지연된 입고를 별도로 읽을 수 있다. 이 환경에서 Warehouse의 당기 발주는 가장 빨리 t+4에 입고로 이어질 수 있고, 당기 Distributor 발주가 외부 발주·입고를 거쳐 Warehouse까지 전달되는 경로는 가장 빨라야 t+6이다. 미래 입고 정답은 해당 Warehouse의 이후 로컬 AS 채널에서 얻으며 t+8 입고는 t+9 관측에서 처음 사용할 수 있다. 학습 replay에서 미래 구간이 완성된 경우 해당 출력을 감독하고, episode 끝에 관측이 부족한 창은 마스킹한다.

후속 학습 비교는 동일 로컬 이력, episode 종료의 공급망 비용 피드백, 환경 상호작용 예산, 검증 checkpoint 선택 규칙을 공유한다. 표현 차원의 영향을 확인할 수 있도록 같은 용량의 보조 목표 없는 대조군을 포함한다. History 20·40은 모든 비교군에 동일하게 적용한다. 정책 레이블은 분석용 probe에만 쓰고, 공급 예측 학습에는 실제 Warehouse 로컬 입고를 사용한다. 검증할 질문은 다음과 같다.

> 파트너 정책을 식별할 정보가 이미 로컬 이력에 있는 상황에서, 공급 반응을 예측하도록 학습한 표현이 기존 DQN의 행동 선택과 공급망 비용을 개선하는가?

## 검증과 범위

단위 테스트 18개와 기존 RQ1 결과 검사를 통과했다. Seed 4의 원래 비용 배열 245,760개 원소, 같은 경로와 시점의 seed 간 외생 난수, 384개 factual snapshot 쌍을 확인했다. 새 fixed-horizon shard를 독립 재생해 307,200개 비용 원소를 다시 확인했다. 동일 설정으로 재개했을 때 robustness NPZ 271개가 재사용됐다. [검증 기록](../../results/partner_followup/verification.json)

행동 비용은 전체 상태의 저장된 비용 표가 주어진 한 번의 선택에 대한 평가다. 95% 구간은 고정된 체크포인트와 경로 표본에 조건부다. Warm-up 결과는 관측 범위와 수집 상태에 관한 조건별 진단이며, head의 예측력이 실제 SRDQN 행동·비용을 개선하는지는 위의 별도 통제 실험에서 측정할 대상이다. [재현 명령과 원자료 위치](protocol.md#재현)
