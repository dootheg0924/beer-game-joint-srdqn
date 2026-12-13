# Beer Game Partner Policy Diagnostics 결과

Warehouse Base-stock과 검증 선택된 frozen Mixed SRDQN을 각각 사용해 Decision Relevance와 Policy Identifiability를 실행했다. 실행 seed는 `2026121201`이다. Mixed SRDQN은 RQ1 training seed 4, checkpoint episode 3,400이다. 이 진단 중 모델 가중치 학습은 분류기에만 적용했다. [프로토콜](protocol.md) · [실행 설정과 해시](../../results/partner_diagnostics/run.json)

| 표본 | 실제 규모 |
| --- | ---: |
| 독립 수요 경로 | 384개 · train 256, validation 64, test 64 |
| Rollout | 6,144개 · 8개 거래처 조합 × 2개 Warehouse 정책 × 384경로 |
| 수집한 decision-time 관측 | 614,400개 · episode당 100기간 |
| A snapshot | 768개 · 2개 수집 정책 × 64개 test 경로 × 2개 균형 조합 × 3개 기간 |
| A 64회 branch rollout | 1,966,080개 · snapshot마다 2개 거래처 × 2개 continuation × 2개 정책 × 5개 조정량 × 64회 |
| A 32회 비교 branch rollout | 983,040개 · 같은 snapshot, 동일한 첫 32회 외생 수요 seed |
| B 최종 평가 | 조건당 512 episode와 51,200개 관측 · 2개 행동 정책 × 2개 타깃 × 6개 history 길이 × 3개 모델 |

A 표본은 기간 12·44·76의 상태다. 두 수집 정책에서 관측된 Warehouse opening backlog 최댓값은 40, 보유 재고 최댓값은 8이었다. 당기 도착 주문과 기존 backlog를 당기 입고 및 기초 재고로 충족할 수 없는 snapshot은 530/768개였다. 최근 12기간 실현 수요 표준편차의 시점별 90백분위수는 0.862–0.913이었다. [Snapshot 범위와 부족 지표](../../results/partner_diagnostics/snapshot_coverage.csv)

## A · Decision Relevance

64회 결과이며 각 행은 384개 snapshot과 64개 독립 수요 경로를 사용한다. Disagreement는 두 정책의 최소 비용 실제 발주량 집합이 겹치지 않은 비율이다. MC-confirmed는 독립 평가 draw의 동시 하한으로 두 정책의 선호 발주량이 각각 확인된 경우다. 비용은 해당 snapshot 이후 24·56·88기간에 걸쳐 누적한 공급망 비용 단위다. 대괄호는 95% 수요 경로 bootstrap 구간이다. [전체 지표, MC 표준오차 및 구간](../../results/partner_diagnostics/decision_summary.csv)

| 수집 → Continuation | 거래처 | Disagreement | MC-confirmed | Plug-in 가치 | Held-out 가치 |
| --- | --- | ---: | ---: | ---: | ---: |
| Base-stock → Base-stock | Retailer | 30.7% [27.1, 34.6] | 0.3% | 0.24 | 0.15 [0.04, 0.27] |
| Base-stock → Base-stock | Distributor | 37.8% [34.1, 41.1] | 1.3% | 0.43 | 0.39 [0.27, 0.52] |
| Base-stock → Mixed | Retailer | 40.1% [35.2, 45.1] | 0.3% | 3.32 | 2.21 [0.93, 3.61] |
| Base-stock → Mixed | Distributor | 53.1% [49.0, 57.3] | 1.0% | 3.78 | 1.94 [1.01, 2.86] |
| Mixed → Base-stock | Retailer | 30.7% [26.3, 34.9] | 2.1% | 0.72 | 0.52 [0.26, 0.78] |
| Mixed → Base-stock | Distributor | 50.8% [46.9, 54.7] | 8.6% | 1.72 | 1.64 [1.23, 2.09] |
| Mixed → Mixed | Retailer | 50.3% [45.6, 54.9] | 0.5% | 4.21 | 3.20 [1.91, 4.60] |
| Mixed → Mixed | Distributor | 78.1% [74.7, 81.8] | 5.2% | 7.95 | 7.58 [6.23, 8.99] |

- Mixed → Mixed에서 후보 실제 발주량을 평균한 B − S 비용 차이는 Retailer −73.45, Distributor −533.53이었다. 각 정책의 후보 평균을 뺀 뒤 행동별 차이의 절댓값을 평균하면 각각 22.26과 47.37이었다. [조정량별 비용·짝차이](../../results/partner_diagnostics/action_costs.csv) · [단계별 비용과 Warehouse 운영량](../../results/partner_diagnostics/stage_operations.csv)
- Mixed → Mixed의 64회 원자료에서 앞 절반씩 사용한 32회 추정의 held-out 가치는 Retailer 2.57, Distributor 6.26이었다. 전체 64회에서는 각각 3.20과 7.58이었다. Base-stock → Mixed의 Retailer 값은 1.50에서 2.21로 변했으며 이 조건을 별도로 실행한 최초 32회 추정치는 0.64 [−1.74, 2.92]였다. 최초 32회는 replication 0–15와 16–31을 사용했고, 64회 기반 절반 예산 비교는 0–15와 32–47을 사용했다. 64회에서도 snapshot별 MC SE의 평균은 조건에 따라 0.29–5.62였다. [반복 예산과 구간](../../results/partner_diagnostics/08_monte_carlo_uncertainty.png) · [최초 32회 요약](../../results/partner_diagnostics/decision_summary_32.csv)
- 시간대별 지표와 두 거래처 조건의 동일 snapshot 짝차이를 별도로 집계했다. [시점별 지표](../../results/partner_diagnostics/decision_by_time.csv) · [Distributor − Retailer 짝차이](../../results/partner_diagnostics/partner_contrasts.csv)

## B · Policy Identifiability

기존 SRDQN과 같은 history 10을 사용한 Random Forest의 test 결과다. 각 행은 해당 Warehouse 정책의 64개 test 경로와 51,200개 관측을 사용한다. 모든 조건에서 레이블 수가 같아 accuracy와 balanced accuracy가 일치했다. Majority의 accuracy와 ROC-AUC는 모두 0.500이었다. [전체 모델·이력별 성능](../../results/partner_diagnostics/classification.csv) · [Validation 선택](../../results/partner_diagnostics/classifier_selection.csv)

| Warehouse 정책 | 타깃 | Accuracy [95% CI] | ROC-AUC [95% CI] | Log loss | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| Base-stock | Retailer | 0.814 [0.803, 0.824] | 0.898 [0.887, 0.908] | 0.407 | 0.055 |
| Base-stock | Distributor | 0.880 [0.876, 0.884] | 0.962 [0.959, 0.964] | 0.266 | 0.046 |
| Mixed SRDQN | Retailer | 0.832 [0.821, 0.843] | 0.912 [0.901, 0.921] | 0.376 | 0.053 |
| Mixed SRDQN | Distributor | 0.899 [0.896, 0.903] | 0.973 [0.971, 0.975] | 0.232 | 0.049 |

- History 10의 Logistic ROC-AUC는 Retailer 0.680·0.791, Distributor 0.924·0.958이었다. 각 쌍은 Base-stock, Mixed 순이다. [이력 길이별 ROC-AUC](../../results/partner_diagnostics/05_classification_by_history.png)
- 0–9기간의 Random Forest 정확도는 Retailer 59.5%·60.0%, Distributor 50.0%·50.2%였다. 20–29기간에는 Retailer 94.9%·95.1%, Distributor 96.1%·98.6%였다. 90–99기간에는 Retailer 75.9%·78.7%, Distributor 94.1%·95.0%였다. [시간대별 정확도와 구간](../../results/partner_diagnostics/06_classification_by_time.png) · [시간대별 전체 지표](../../results/partner_diagnostics/classification_by_time.csv)
- 같은 test snapshot에서만 A의 조건부 가치와 B의 history 10 Random Forest 분류 정오를 결합했다. [일치하는 snapshot의 요약](../../results/partner_diagnostics/linked_summary.csv)

## 그림과 검증

| 그림 | 자료 |
| --- | --- |
| Retailer 정책별 조정량과 기대 비용 | [01](../../results/partner_diagnostics/01_retailer_action_cost.png) |
| Preferred action disagreement | [02](../../results/partner_diagnostics/02_preferred_disagreement.png) |
| 정책 정보 가치의 경험 분포 | [03](../../results/partner_diagnostics/03_information_value_distribution.png) |
| Retailer·Distributor 비교 | [04](../../results/partner_diagnostics/04_partner_relevance_comparison.png) |
| 이력 길이별 식별 성능 | [05](../../results/partner_diagnostics/05_classification_by_history.png) |
| Episode 시간대별 식별 성능 | [06](../../results/partner_diagnostics/06_classification_by_time.png) |
| Random Forest confusion matrices | [07](../../results/partner_diagnostics/07_confusion_matrix.png) |
| 반복 예산별 추정 불확실성 | [08](../../results/partner_diagnostics/08_monte_carlo_uncertainty.png) |
| Random Forest calibration | [09](../../results/partner_diagnostics/09_calibration.png) · [Reliability bins](../../results/partner_diagnostics/calibration.csv) |

기존 테스트를 포함한 단위 테스트 14개, RQ1 결과 검사, RQ1 CPU smoke, 이중 정책 및 Base-stock 단독 진단 smoke가 통과했다. 기존 시뮬레이터에서 behavior별 32개 일반 rollout의 Warehouse 관측과 발주를 배열 단위로 대조했다. 같은 snapshot에서 480개 분기의 단계별 비용 및 Warehouse 운영량도 대조했다. 원본과 검증 종료 시의 checkpoint 파일 해시는 같았다. 32회 전체 재실행과 64회 실행의 첫 32회 분기를 각각 비교했다. 각 비교에서 129개 NPZ의 1,755개 배열은 정확히 일치했고 분류기 부동소수점 배열 48개의 최대 차이는 각각 `4.44×10⁻¹⁶`, `5.55×10⁻¹⁶`이었다. 64회 실행을 동일 옵션으로 재개했을 때 원자료 NPZ 129개가 모두 재사용됐다. [검증 결과](../../results/partner_diagnostics/verification.json) · [테스트](../../tests/test_partner_diagnostics.py)

원자료의 기준 실행은 `logs/partner_diagnostics/full-64/`이며 초기 32회 실행과 동일 설정 재실행은 각각 `logs/partner_diagnostics/full/`과 `logs/partner_diagnostics/full-replay/`에 있다. `export`로 원자료의 표·그림을 재계산할 수 있다. [원자료 스키마와 실행 명령](protocol.md#실행-및-원자료)

## 방법론적 한계

- Snapshot은 실제 rollout에서 채집했다. 정책 교체 후에도 같은 상태가 자연적으로 얼마나 자주 발생하는지는 측정하지 않았다. 표의 비용 효과는 해당 상태, 마지막 기간 99, 고정 continuation, 50:50 정책 prior에 조건부다.
- Held-out CI는 수요 경로 표본의 변동을 반영한다. checkpoint 학습 seed, 분류기 재학습, 그리고 snapshot별 MC 오차를 통합한 구간은 계산하지 않았다. MC-confirmed 비율과 MC 표준오차를 별도로 제공한다.
- Frozen Mixed는 단일 체크포인트다. 환경은 현재 RQ1의 고정 리드타임과 iid 수요 범위만 사용했다. 학습 범위 밖 수요나 다른 고정 정책 계열, 자연 발생하는 정책 전환에 대한 일반화는 평가 범위 밖이다.
