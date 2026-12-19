# Phase 2.5 baseline calibration 결과

[학습 설정과 재현 명령](protocol.md) · [Phase 2 환경 감사](../phase2/audit.md)

## 평가 지표 재현

Primary 비용은 100기간의 네 단계 보유·결품 원비용 합을 100으로 나눈 수치다. Legacy 100과 101은 같은 궤적에 공개 SRDQN의 할인율 .99 및 1/200 스케일을 적용한 최종 누적값이다. 공개 구현의 `Ttest=100`은 101번 전이를 만들기 때문에 legacy 101에는 새로 생성한 마지막 수요와 101번째 행동·상태·비용을 모두 반영한다. [공개 SRDQN 코드](https://github.com/OptMLGroup/DeepBeerInventory-RL/tree/ca2bb90a5ee3a45fa89cfadf56354369a62bf5a8)

공식 코드의 All-BS를 동일 validation 경로에서 실행했다. Basic·Normal·Uniform 각 3개, Classic 1개 경로에서 100기간 물리 비용, legacy 100, legacy 101의 최대 오차는 모두 0이었다. 스칼라와 배치 구현의 B/S/R 비용 집계, 100기간 Phase 2 비용 보존, validation 확장 시 final 파일 접근 범위, 재시작도 검증했다. 50 episode에서 재시작한 실험과 연속 실행은 52 episode에 online·target network, 모든 optimizer 변수, replay ring, RNG, ε 및 평가 배열이 동일했다. 기존 31개를 포함해 unittest 34개가 통과했다. [공식 코드 수치 검증](../../results/phase25/upstream_metrics.json)

## 실험 읽는 법

- `BBB`, `SSS`, `RRR`은 전용 훈련 파트너를 뜻한다. Mixed는 B/S 8조합에서 훈련한다.
- 아래 100기간 비용은 validation에서 계산한다. Checkpoint best는 해당 훈련 조건 또는 혼합 8조합의 물리 비용으로 선택한다. 동일 파트너에서의 last 짝비교로 같은 예산을 비교할 수 있다.
- Classic의 비용은 고정 수요 한 경로에서 계산했다. 나머지 케이스의 경로 수는 조건당 64다. Seed 4 한 개의 결과이며, 최종 보류 경로에서 정책을 평가하지 않았다.

## 네 환경의 학습 예산

BBB와 Mixed는 각 환경에서 하나의 trajectory를 5,000 episode까지 학습했다. Basic SSS와 RRR 두 진단은 2,000 episode까지 진행했다. 총 10개 실행에서 44,000 episode, 환경 상호작용 4,400,000회, TD 업데이트 4,350,010회를 수행했다. BBB/Mixed 실행당 학습과 중간 평가에 약 21–23분이 걸렸다. Best·last 네트워크 20개를 다시 불러와 비용 및 단계별 배열을 재현했다. [학습·데이터·체크포인트 manifest](../../results/phase25/manifest.json)

| 환경 | 훈련 및 평가 범위 | BS focal | 1k last | 5k last | 5k까지 best (episode) | 후반 5개 중앙값 [최저, 최고] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Basic | BBB | 6.73 | 14.08 | 7.68 | 7.38 (4,600) | 7.69 [7.38, 8.60] |
| Basic | Mixed, 8조합 | 21.96 | 20.23 | 29.64 | 16.41 (2,600) | 19.64 [16.47, 29.64] |
| Normal | BBB | 13.28 | 29.65 | 14.19 | 14.17 (4,000) | 14.54 [14.19, 29.89] |
| Normal | Mixed, 8조합 | 18.58 | 94.24 | 19.97 | 19.23 (4,600) | 20.38 [19.23, 23.93] |
| Uniform | BBB | 12.98 | 66.72 | 173.40 | 21.27 (3,400) | 81.20 [31.28, 173.40] |
| Uniform | Mixed, 8조합 | 19.84 | 114.08 | 144.23 | 28.82 (1,200) | 98.09 [28.99, 144.23] |
| Classic | BBB | 1.80 | 159.43 | 224.44 | 14.27 (4,000) | 224.44 [20.27, 723.69] |
| Classic | Mixed, 8조합 | 14.53 | 135.55 | 114.20 | 16.63 (1,200) | 199.95 [114.20, 555.23] |

[체크포인트별 모든 조건과 단계별 비용](../../results/phase25/learning_curves.csv) · [예산별 best/last](../../results/phase25/budgets.csv) · [후반 변동](../../results/phase25/stability.csv) · [BS focal 기준](../../results/phase25/bs_reference.csv)

![환경별 validation 물리 비용 곡선](../../results/phase25/learning_curves.png)

- **Basic**에서는 BBB 전용의 후반 변동이 가장 작았다. Mixed는 2,600 episode에서 최저 비용을 기록했고, 마지막 비용은 그보다 13.23 높았다. 같은 5,000 episode에서 BBB 평가 비용은 전용 7.68, Mixed 16.79였다. 반대로 8개 조합에 대한 균등 평균은 전용 30.95, Mixed 29.64였다.
- **Normal**은 5,000 episode까지 늘렸을 때 가장 큰 개선을 보였다. BBB 평가에서 두 훈련 방식의 last는 14.19와 14.38이었다. Mixed 8조합 비용은 1,000 대비 5,000 episode에서 94.24에서 19.97로 줄었다.
- **Uniform·Classic**은 낮은 ε에 도달한 뒤에도 큰 변동이 남았다. Uniform Mixed의 3,800 episode에서 기간당 Retailer·Warehouse 결품 비용은 133.41·216.40이었다. Classic Mixed의 2,600 episode에서는 이 두 단계가 223.29·330.35였다. 두 스파이크의 주요 비용은 하류 단계의 backlog였다. Uniform·Classic에서는 5,000 episode 학습으로 안정적인 baseline을 확보했다고 판단하기 어렵다.

## 문헌 비교 기준

| 환경 | 원 SRDQN Warehouse + BBB | 원 Warehouse + SSS | 원 Warehouse + RRR | Hu SRDQN best-case | Hu All-BS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basic | All-BS의 약 1.06배 | — | — | 2.00 | 1.99 |
| Normal | 4.66 | 7.11 | 27.87 | 4.50 | 4.22 |
| Uniform | 4.69 | 5.90 | 29.62 | 4.27 | 3.94 |
| Classic | 0.47 | 2.85 | 25.92 | 0.58 | 0.34 |

Basic의 1.06배는 60,000 episode 부근 Figure 2(b)의 정규화 곡선에서 읽은 근삿값이다. 논문의 Basic은 발주할 때 AS[t]를 관측하고 후보 `β`에서 가장 좋은 설정을 고른다. Phase 2.5는 공통으로 AS[t−1]과 기존 reward shaping을 사용한다. Normal·Uniform·Classic의 원 논문 값은 Table 3의 Warehouse 행이다. 원 논문의 훈련량, 수요 및 평가 조건이 다르며, Hu의 SRDQN은 한 focal role의 best-case로 보고됐다. Hu가 공개 SRDQN과 같은 할인과 스케일을 썼는지는 확인되지 않았다. [SRDQN Figure 2(b)](https://arxiv.org/html/1708.05924v4/4_10_10000_10.png) · [SRDQN §4.2, Table 3](https://arxiv.org/html/1708.05924#S4.SS2) · [Hu Table 6](https://doi.org/10.1016/j.tre.2025.104367)

| 환경 | Phase 2.5 All-BS legacy 101 | Phase 2.5 BBB best legacy 100 | Phase 2.5 BBB best legacy 101 | Phase 2.5 Mixed best legacy 101 (8조합) |
| --- | ---: | ---: | ---: | ---: |
| Basic | 1.946 | 2.142 | 2.144 | 5.086 |
| Normal | 4.152 | 4.392 | 4.415 | 6.122 |
| Uniform | 3.964 | 6.762 | 6.802 | 9.080 |
| Classic | 0.343 | 4.475 | 4.470 | 5.239 |

Normal의 Warehouse BBB legacy 101 비용 4.415는 원 논문의 4.66 및 Hu의 4.50과 수치상 가깝다. Basic BBB best의 물리 비용은 같은 데이터의 All-BS 대비 약 1.10배였다. Uniform과 Classic에서는 공개 집계 방식을 적용해도 원 논문의 Warehouse 비용과 큰 격차가 남았다. 특히 Classic은 All-BS legacy 101 비용이 0.343으로 논문의 0.34와 가까운 반면, 학습 정책 best에서 4.470이었다. 이 설정에서는 비용 집계보다 정책 성능 차이가 크게 나타났다. [Best/last의 모든 지표](../../results/phase25/best_last.csv)

## Basic 동종 파트너 진단

BBB의 중반 비용이 All-BS에 가까워진 뒤 SSS와 RRR을 각각 2,000 episode까지 훈련했다. Mixed와 같은 seed·훈련 수요 순서·검증 경로를 사용했다.

| 평가 파트너 | BS focal | 전용 validation-best (episode) | 전용 last 1k | Mixed last 1k | 전용 last 2k | Mixed last 2k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SSS | 38.179 | 21.929 (400) | 95.552 | 36.691 | 70.885 | 43.150 |
| RRR | 62.954 | 60.161 (400) | 120.606 | 62.615 | 138.972 | 70.023 |

SSS와 RRR 모두 초기 validation-best 이후 정책 비용이 커졌다. 같은 2,000 episode의 last에서는 Mixed 비용이 SSS에서 27.735, RRR에서 68.949 낮았다. RRR은 Mixed 훈련에 포함되지 않은 파트너 환경이다. 이 결과는 seed 4의 짧은 진단이며, 동종 파트너 전용 학습의 장기 성능 판단에는 추가 학습과 반복이 필요하다. [같은 예산의 조건별 짝비교](../../results/phase25/paired_conditions.csv)

## Phase 3–4 권장 프로토콜

| 항목 | 권장 설정 |
| --- | --- |
| Primary benchmark | Basic을 첫 ablation 환경으로 사용한다. Normal을 두 번째 확인 환경으로 사용한다. Uniform과 Classic은 현재 baseline 안정성 진단 대상으로 둔다. |
| 환경별 학습 예산 | Basic·Normal은 방법당 5,000 episode, 500,000 interactions를 우선 고정한다. Uniform·Classic은 5,000 episode로 안정성을 확보하지 못했으므로 후속 진단에서 기존 checkpoint를 10,000까지 이어갈 수 있다. |
| Exploration | 초기 ε .9, 목표 .1, 5,000 episode 기준의 기존 선형 감소를 고정한다. 후속 연장에서도 감소 스케줄을 다시 시작하지 않는다. |
| Optimizer | Adam, 초기 LR .00025, 10,000 update마다 ×.98 |
| Replay 및 target | 100,000 capacity, warmup 5,000, batch 64, target sync 1,000 update 간격 |
| Validation과 checkpoint | 동일 경로·파트너로 200 episode마다 평가한다. 8조합 평균 100기간 물리 비용을 기본 선택 기준으로 삼고 last와 후반 변동을 함께 기록한다. |
| Pilot seeds | 초기 모델 비교는 seed 4와 5를 짝지어 실행한다. 5,000 episode 내에서 각 환경·seed의 모든 방법에 같은 수요와 파트너 일정을 적용한다. |
| 비용 지표 | Primary는 100기간 물리 비용, secondary는 legacy 100·101을 나란히 기록한다. |

5,000 episode는 이번 결과에 근거한 **Basic·Normal의 비교 예산**이다. 10,000·20,000 episode 결과는 아직 측정하지 않았다. Uniform·Classic의 후반에는 최저점 개선과 큰 비용 상승이 함께 발생했다. 다음 진단에서는 동일 seed의 checkpoint 연장과 추가 seed 한 개를 사용해 지속적인 개선과 변동을 구분할 수 있다. Normal·Uniform·Classic SSS/RRR 전용 학습도 추가 범위로 남겼다. 최종 보류 평가 이전에 위 기준과 모델 구성을 고정해야 한다. [상세 프로토콜](protocol.md)
