# Local Supply Prediction 실험 결과

History 10을 사용하는 Mixed, Supply matched, Supply joint, Supply detached를 비교했다. 세 Supply 방법은 16차원 encoder와 같은 Q 구조를 사용했다. Joint와 detached는 near·far 실제 누적 입고를 예측하며, joint는 TD gradient를 encoder에도 전달한다. 각 방법은 RQ1과 같은 Warehouse 환경과 episode 종료 reward correction을 사용했다. [프로토콜 및 재현 명령](protocol.md)

## Pilot과 공통 λ 선택

Pilot은 seed 104·105, joint·detached, 네 λ의 16개 run을 각 2,500 episode씩 완료했다. 총 학습은 40,000 episode, 환경 상호작용 4,000,000 step, TD 업데이트 3,920,016회다. 각 run은 200 episode마다와 마지막에 64개 경로 × 8개 거래처 조합으로 검증했다. 검증은 106,496 episode였다. Best 비용은 4단계 공급망의 기간당 원비용이다. [Run별 비용과 선택 시점](../../results/local_supply_auxiliary/pilot.csv)

| λ | Joint seed 104 | Joint seed 105 | Detached seed 104 | Detached seed 105 | 네 run 평균 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 20.485 | 26.955 | 17.699 | 28.540 | 23.420 |
| 0.01 | 17.481 | 23.101 | 17.178 | 30.607 | 22.092 |
| **0.1** | 18.785 | 19.109 | 20.549 | 27.090 | **21.383** |
| 1.0 | 18.062 | 24.426 | 24.637 | 25.207 | 23.083 |

사전에 고정한 규칙에 따라 **λ=0.1**을 joint와 detached에 공통 적용했다. 각 pilot은 245,001 update와 target sync 246회를 완료했다. 각 head의 warmup 통계에는 near 4,800개와 far 4,600개 유효 target이 사용됐다. 학습 wall time은 run당 약 503–720초였고 서로 다른 조건이 CPU를 공유했다. [λ 선택과 학습 코드 해시](../../results/local_supply_auxiliary/selection.json)

## 본 실험의 규모와 검증 선택

Seed 4–8의 네 방법, 총 **20개 run**이 각각 5,000 episode를 완료했다. 학습은 100,000 episode, **10,000,000 환경 step**, **9,900,020 TD update**였으며 run마다 495,001 update와 target sync 496회가 있었다. 검증은 256,000 episode였다. 검증 비용으로 고른 20개 checkpoint를 고정한 뒤 새 final 256개 경로를 8개 조합과 교차해 **40,960 episode**를 평가했다. Main 및 공식 pilot에서 수치 오류, 미완료 run 또는 재시작은 없었다. 본 실험의 학습 wall time은 run당 1,192–1,604초였으며 10개 동시 실행으로 캠페인 전체 학습은 약 50분이었다. [실행 목록](../../results/local_supply_auxiliary/runs.csv) · [최종 checkpoint 및 가중치 해시](../../results/local_supply_auxiliary/final_selection.json) · [보류 데이터 명세](../../results/local_supply_auxiliary/splits.json)

## 최종 공급망 비용

단위는 기간당 네 단계 holding과 backlog 원비용 합계다. 각 seed·모델의 비용은 같은 256개 경로와 여덟 조합을 동일 가중했다. 평균과 표준편차의 단위는 학습 seed다. 괄호는 각 seed에서 선택된 검증-best episode다. Last checkpoint는 모든 run에서 episode 5,000이다. [Seed별 결과와 checkpoint 경로](../../results/local_supply_auxiliary/final_seeds.csv) · [조합별 비용](../../results/local_supply_auxiliary/final_combinations.csv) · [Seed 비용과 짝차이 그림](../../results/local_supply_auxiliary/final_seed_costs.png)

| 방법 | Seed 4 | Seed 5 | Seed 6 | Seed 7 | Seed 8 | 평균 ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 21.48 (4,000) | 22.28 (4,600) | 21.52 (3,600) | 18.65 (4,600) | 19.06 (4,800) | 20.60 ± 1.63 |
| Supply matched | 17.18 (4,000) | 26.76 (4,600) | 20.10 (1,000) | 22.84 (4,200) | 19.85 (4,000) | 21.35 ± 3.63 |
| Supply joint | 18.52 (4,600) | 19.01 (5,000) | 17.48 (4,400) | 24.50 (4,600) | 16.55 (1,400) | 19.21 ± 3.10 |
| Supply detached | 18.93 (1,200) | 19.17 (800) | 26.14 (4,800) | 27.23 (3,000) | 23.56 (3,600) | 23.00 ± 3.85 |

| 짝비교 | 평균 비용 차이 | 95% CI | 비용이 감소한 seed |
| --- | ---: | ---: | ---: |
| Joint − Matched | −2.14 | [−6.93, 2.66] | 3/5 |
| Joint − Mixed | −1.39 | [−6.46, 3.68] | 4/5 |
| Joint − Detached | −3.79 | [−8.60, 1.01] | 5/5 |
| Matched − Mixed | +0.75 | [−3.90, 5.39] | 2/5 |

Joint의 평균 final 비용이 가장 낮았다. 네 짝비교의 95% 구간에는 모두 0이 포함됐다. Joint − Mixed 짝차이는 seed 6에서 −4.05, seed 7에서 +5.85였다. [방법 평균](../../results/local_supply_auxiliary/final_models.csv) · [짝차이 구간](../../results/local_supply_auxiliary/paired.csv) · [Seed별 짝차이](../../results/local_supply_auxiliary/paired_seeds.csv)

## 검증 학습곡선

각 값은 공통 budget까지의 검증 최저 비용을 학습 seed 5개에서 평균한 것이다. 1,000에서 5,000 episode는 100,000–500,000 환경 step, 95,001–495,001 TD update에 대응한다. 1,000 episode의 **해당 시점** raw 검증 평균은 Mixed 39.37, Matched 54.94, Joint 46.68, Detached 34.69였다. 5,000 episode에서 각각 37.08, 31.49, 24.55, 31.40이었다. [공통 budget의 raw 및 best-so-far 평균](../../results/local_supply_auxiliary/common_budget_models.csv) · [Seed별 예산](../../results/local_supply_auxiliary/common_budget.csv) · [검증 시계열](../../results/local_supply_auxiliary/validation_curve.csv)

| 방법 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 31.80 | 30.26 | 28.65 | 22.54 | 21.00 |
| Supply matched | 26.59 | 26.59 | 25.24 | 23.10 | 21.83 |
| Supply joint | 26.22 | 25.12 | 25.12 | 21.73 | 19.47 |
| Supply detached | 28.34 | 27.01 | 25.24 | 24.99 | 23.38 |

[Raw 곡선](../../results/local_supply_auxiliary/validation_raw_cost.png) · [Best-so-far 곡선](../../results/local_supply_auxiliary/validation_best_so_far.png) · [TD·보조 손실 및 유효 비율 CSV](../../results/local_supply_auxiliary/diagnostics.csv) · [학습 진단 그림](../../results/local_supply_auxiliary/training_diagnostics.png)

## 공급 예측과 운영량

각 모델이 final에서 방문한 궤적에서 관측된 실제 누적 입고를 평가했다. Head별 RMSE·MAE와 R²는 seed별 값을 동일 가중한 것이다. 각 방법의 유효한 near target은 983,040개, far target은 942,080개이며 mask 비율은 96%·92%다. 정규화 MSE도 각 run의 고정된 train scale로 계산했다. [Head·seed별 전체 예측 지표](../../results/local_supply_auxiliary/forecast.csv) · [방법별 요약](../../results/local_supply_auxiliary/forecast_models.csv) · [RMSE 그림](../../results/local_supply_auxiliary/supply_prediction.png)

| 방법 | Head | RMSE | MAE | R² | 정규화 MSE | 학습 평균 기준선 RMSE | 실제 / 예측 평균 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | Near | 2.155 | 1.606 | 0.560 | 0.309 | 3.378 | 4.278 / 4.410 |
| Joint | Far | 2.364 | 1.828 | 0.454 | 0.385 | 3.333 | 4.464 / 4.626 |
| Detached | Near | 1.928 | 1.349 | 0.718 | 0.251 | 3.762 | 4.418 / 4.641 |
| Detached | Far | 2.272 | 1.689 | 0.605 | 0.359 | 3.728 | 4.610 |

Detached는 각자 방문한 궤적에서 두 head 모두 평균 RMSE가 더 작았다. Joint와 detached의 평균 공급망 비용은 각각 19.21과 23.00이었다. 비용과 공급 예측 오차는 별도 결과로 집계했다.

| 방법 | Retailer 비용 | Warehouse 비용 | Distributor 비용 | Manufacturer 비용 | Warehouse 보유 / backlog | Warehouse 발주 평균 / 분산 | Warehouse 평균 입고 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 8.78 | 2.94 | 4.26 | 4.62 | 1.470 / 6.197 | 1.135 / 1.720 | 1.057 |
| Matched | 8.82 | 4.09 | 3.85 | 4.59 | 2.045 / 6.132 | 1.144 / 1.931 | 1.066 |
| Joint | 8.39 | 2.18 | 4.04 | 4.61 | 1.090 / 6.169 | 1.117 / 1.836 | 1.042 |
| Detached | 8.62 | 5.02 | 4.45 | 4.92 | 2.511 / 5.215 | 1.153 / 2.113 | 1.076 |

운영량은 100기간 각 궤적의 기말 재고와 실제 당기 발주·입고를 사용했다. 발주 분산은 각 seed의 final 기간을 합쳐 계산하고 seed별 분산을 평균했다. [단계별 비용 그림](../../results/local_supply_auxiliary/stage_costs.png) · [Seed별 운영량](../../results/local_supply_auxiliary/final_seeds.csv)

## 검증, 재개와 측정 범위

- 단위 테스트 **22개**, RQ1 결과 검사와 CPU smoke, 네 비교군의 end-to-end smoke가 통과했다. 에피소드 경계 재개 테스트에서는 연속 실행과 optimizer·online/target 텐서·replay가 정확히 일치했다. [테스트](../../tests/test_local_supply_auxiliary.py) · [Smoke 기록](../../results/local_supply_auxiliary/smoke_verification.json)
- 공식 최종 평가의 160개 사례를 원본 scalar simulator로 대조해 네 단계 비용이 모두 일치했다. Best·last checkpoint 40개에서 optimizer step을 대조했고 3,850,240개 유효 보조 target을 확인했다. 저장된 원자료를 다시 집계해 CSV·JSON·그림 22개가 최초 export와 바이트 단위로 일치함을 확인했다. [검증 기록](../../results/local_supply_auxiliary/verification.json)
- 최초 smoke checkpoint 경로 오류와 처음 일부 smoke에서 읽은 후보 final 경로는 로컬 별도 디렉터리에 보존했다. 새 final seed로 고정한 공식 pilot 16개와 본 실험 20개를 같은 설정으로 완료했다. [데이터 분리 조치](protocol.md#새-split과-재현)
- 비용 구간의 독립 단위는 학습 seed 5개다. 공급 예측 비교는 각 모델이 방문한 궤적 조건부다. 이번 측정 범위는 고정 환경의 cold 초기화와 history 10이다. 더 긴 history, 새로운 수요군, policy switching, action-conditioned decoder는 평가 범위 밖이다.

원자료와 checkpoint는 로컬 `logs/local_supply_auxiliary/`에 있다. Episode별 최종 비용은 `main_final_episodes.csv`, 조건별 예측과 실제값은 `main/<run>/final.npz`에 있다. [원자료 스키마와 재현 명령](protocol.md#새-split과-재현)
