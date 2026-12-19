# Phase 3 실행 및 검증 기록

[사전 프로토콜](protocol.md) · [기존 구현 감사](audit.md)

## 구현 검증

- 10개 Basic 모델의 3 episode smoke를 완료했다. 각 실행은 300개 환경 전이와 269개 TD update를 수행했다. [Smoke 결과](../../results/phase3/smoke.csv)
- 전체 unittest 40개가 통과했다. 일반화한 NearFar replay 및 마스크, Mixed·Joint·Detached의 짧은 고정 seed 학습, 저장된 target 및 optimizer 텐서, 100·101기간 validation이 기존 구현과 일치했다. 고정 행동 실험에서는 Warehouse 주문의 물리적 입고 효과가 가장 이르게 t+4에서 나타났다. Normal Step8 z=8의 중단·재개 회귀에서도 연속 학습과 network·optimizer·replay·normalizer·RNG·검증 배열이 정확히 일치했다.
- Synthetic fixture에서 공통 trajectory 분할, history·latent linear probe, 공분산 및 effective rank, 공통 replay gradient 측정을 smoke했다. 본실험의 결과는 충분히 학습된 checkpoint의 결과와 구분한다.
- Phase 2.5 Mixed seed 4의 Basic·Normal checkpoint를 실제로 복원했다. 환경, 수요·파트너 일정, 평가와 저장된 best/last 결과의 동치성을 확인했다.

## 계산 범위

Basic 3A는 10개 모델×두 seed를 기준으로 하며, 새 19개 실행과 동치성을 확인한 기존 Mixed 한 건을 사용한다. 각 작업은 500,000 interaction이고, 기본 CPU worker는 8개였다. 3A 마지막 대기열은 남은 메모리를 확인한 뒤 최대 11개 프로세스로 실행했다. 모델별 설정과 학습 예산은 동일하다. 데이터 및 가중치 버전은 각 run의 `run.json`, `summary.json` 및 집계 manifest에서 확인할 수 있다. 해당 단계가 끝나면 비용·정규화 오차·운영 지표 및 다음 단계의 선택 근거를 이 문서와 결과 파일에 기록한다.

## 3A · Basic 예측 타깃 비교

같은 B/S 8조합과 수요 64개로 평가한 100기간 **기간당 공급망 물리 비용**이다. 각 칸의 best/last 평균은 seed 4·5에 같은 가중치를 준다. AUC는 200~5,000 episode의 raw validation 곡선을 연속 구간 길이로 가중한 평균 비용이다. [전체 실행별 원자료](../../results/phase3/runs.csv) · [학습 곡선](../../results/phase3/learning_curves.csv) · [타깃 순위와 선택 규칙](../../results/phase3/selection_a.json)

| 모델, z=16 | Best seed 4 | Best seed 5 | 평균 best | 평균 last | Raw 곡선 평균 비용 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed (encoder 없음) | 16.41 | 19.84 | 18.12 | 36.57 | 38.59 |
| Matched | 16.52 | 21.35 | 18.94 | 24.51 | 40.46 |
| Detached-NearFar | 14.88 | 16.84 | 15.86 | 28.42 | 41.26 |
| Joint-Near | 17.38 | 23.75 | 20.57 | 34.61 | 39.55 |
| Joint-Far | 19.08 | 18.06 | 18.57 | 24.75 | 40.44 |
| Joint-Total | 19.32 | 28.49 | 23.90 | 47.54 | 44.87 |
| Joint-NearFar | 19.03 | 18.57 | 18.80 | 31.48 | 42.81 |
| Joint-Window4 | 14.77 | 21.11 | 17.94 | 28.25 | 42.24 |
| Joint-Step8 | 14.69 | 19.00 | 16.84 | 23.80 | 38.92 |
| Joint-Cumulative8 | 18.01 | 16.99 | 17.50 | 25.82 | 33.33 |

![Basic 두 seed의 validation 비용 곡선](../../results/phase3/target_learning_curves.png)

- Step8의 best는 두 seed 모두 Mixed보다 낮았다. 짝차이 Step8−Mixed는 −1.72, −0.84이며, Matched 대비는 −1.83, −2.35였다. 다만 1,000 episode의 평균 비용은 Step8 37.95, Mixed 34.90이었고 raw 곡선 평균도 비슷했다. 이번 두 seed에서 Step8의 장점은 validation-best에서 일관됐다.
- Near와 Far의 우열은 seed에 따라 바뀌었다. 미세 시간 구간의 Step8이 Joint 중 평균 best 1위였지만, Window4는 seed 4에서 Step8과 가까웠고 같은 입고 정보를 누적합으로 학습한 Cumulative8은 seed 5에서 Step8보다 낮았다. Cumulative8의 평균 raw 비용은 Mixed 38.59보다 낮은 33.33이었고 평균 후반 IQR은 1.45였다. 두 모델은 학습 과정과 validation-best에서 순위가 달랐다.
- 같은 NearFar·z=16에서 Detached의 best는 Joint보다 seed 4에서 4.15, seed 5에서 1.73 낮았다. 마지막 checkpoint의 우열은 seed별로 달랐다. 이 조건에서는 공동 경사 학습의 추가 비용 이득을 확인하지 못했다. TD-only Matched 역시 Mixed 대비 validation-best 이득을 보이지 않았다.
- 초기 BS focal 기준 비용은 21.96이다. Mixed는 두 seed 모두 600 episode에 처음 기준에 도달했다. Step8의 도달 시점은 600 및 4,600, Cumulative8은 3,000 및 800이었다. 낮은 best 또는 낮은 곡선 평균이 일관된 조기 도달로 연결되지는 않았다. [치환 조건별 비용과 운영량](../../results/phase3/policy_and_operations.csv)

## 3B · latent 용량 비교

아래 표는 **Basic seed 4의 5,000 episode까지 best**다. z=16은 3A의 동일 모델을 사용했다. λ=.1과 나머지 학습 조건은 고정했다. [비교군 차이와 후반 변동](../../results/phase3/capacity.csv) · [seed 5 반복 후보 선택](../../results/phase3/selection_b.json)

| 타깃 / 비교군 | z=4 | z=8 | z=16 | z=32 |
| --- | ---: | ---: | ---: | ---: |
| Matched | 18.26 | 17.91 | 16.52 | 17.44 |
| Total | 21.30 | 14.13 | 19.32 | 16.03 |
| NearFar | 19.76 | 18.58 | 19.03 | 17.36 |
| Step8 | 18.94 | 18.26 | 14.69 | 17.70 |

![Basic seed 4의 용량별 비용 및 Matched 대비 차이](../../results/phase3/capacity_heatmap.png)

z를 키울수록 항상 비용이 낮아지는 형태는 관찰되지 않았다. Seed 4에서 Total의 최저는 z=8, Step8은 z=16, NearFar는 z=32였다. NearFar z=32의 같은 크기 Matched 대비 이득은 0.09였다. 신규 12개 실행의 seed 4 screening 후, 같은 크기 Matched 대비 이득이 가장 컸던 Total z=8과 Matched z=8을 seed 5에서 반복했다. Total의 best는 seed 4에서 14.13 대 17.91로 개선됐고, seed 5에서 17.46 대 17.45였다. Seed 4의 이득을 독립 반복에서 같은 크기로 확인하지 못했다. 나머지 신규 seed 5 조합은 수행하지 않았으며 빈 셀로 기록했다.

Basic 추론 파라미터 수는 z=4/8/16/32에서 43,495/44,347/46,051/49,459이다. 같은 z의 Matched와 Joint는 추론 크기가 같다. Target online decoder와 optimizer state의 원소 수는 별도로 보관했다. [실행·가중치·파라미터 manifest](../../results/phase3/run_manifest.json) · [같은 probe 오차·후반 변동·추론 크기](../../results/phase3/capacity_diagnostics.png)

## 3C · 공통 표현, on-policy 및 경사 진단

공통 Basic 패널은 Warehouse의 BS/Sterman/Random과 8개 파트너 조합을 교차했다. 수요 및 trajectory 기준으로 192/96/96개를 train/validation/evaluation에 사용했다. Evaluation에서 8개 미래 입고가 모두 있는 결정 시점 8,832개에 대해 history와 각 encoder를 같은 Ridge 조건으로 평가했다. Gradient에는 별도로 같은 24개 × 64 minibatch를 사용했다. [공통 데이터·seed manifest](../../results/phase3/probe_manifest.json)

| 입력 또는 모델 | 공통 Step8 probe NRMSE | 각 모델 on-policy Step8 probe NRMSE | 유효 rank |
| --- | ---: | ---: | ---: |
| 원래 history | 0.676 | 별도 공통 입력 기준 | — |
| Matched z=16 | 0.814 | 0.743 | 7.33 |
| Detached-NearFar z=16 | 0.716 | 0.635 | 3.64 |
| Joint-NearFar z=16 | 0.733 | 0.682 | 6.22 |
| Joint-Step8 z=16 | 0.702 | 0.657 | 6.35 |
| Joint-Cumulative8 z=16 | 0.735 | 0.690 | 4.87 |
| Joint-Total z=8 | 0.781 | 0.717 | 3.28 |

모델 항목은 seed 4·5 평균이다. History의 공통 Near/Far/Total NRMSE는 각각 0.548/0.582/0.438이었다. 관찰한 latent 중 공통 Step8 probe 최저값은 Step8 z=16 seed 5의 0.693이었다. 표현이 TD-only latent보다 선형 예측에 유용한 경우에도, 이번 probe에서 원래 history는 더 많은 정보를 선형적으로 읽을 수 있었다. 공급 정보를 추가로 관측한다는 해석은 성립하지 않는다. On-policy 값은 각 정책의 방문 상태에 조건부다. [R²·MAE·정규화 RMSE](../../results/phase3/linear_probes.csv) · [공통 decoder 오차](../../results/phase3/common_decoder.csv) · [실현 및 예측 입고](../../results/phase3/onpolicy_decoder.csv)

동일한 8기간 총입고량으로 decoder 출력을 합치면 공통 MAE는 Detached-NearFar z=16 2.69, Total z=16 2.88, Step8 z=16 2.90이었다. Total z=16과 Step8 z=16은 이 예측 오차가 비슷하면서 평균 validation-best 비용은 각각 23.90과 16.84였다. [같은 총입고량의 공통 decoder 오차](../../results/phase3/common_decoder.csv)

Basic 32개 latent 실행에서 공통 step 오차와 validation-best 비용의 Spearman ρ는 0.18, raw 곡선 평균 비용과는 −0.06이었다. On-policy step 오차와 best 비용의 ρ는 0.28이었다. 상관은 실행 단위의 기술 통계이며 공통 seed, 후보 선택 및 정책 방문 분포를 고려해 해석한다. z=4/8/16/32의 유효 rank 중앙값은 각각 1.95/3.60/6.07/9.53이었다. 더 큰 z에서 사용할 수 있는 방향 수는 늘었고, 랭크와 비용의 ρ는 −0.11이었다. 완전히 비활성인 ReLU는 실행당 0~1개였다. [표현 rank와 분산](../../results/phase3/utilization.json) · [실행 단위 연관 분석](../../results/phase3/relationships.json)

Joint 24개 실행의 last encoder에서 minibatch별 가중 auxiliary/TD norm 비율의 실행 평균은 중앙값 **3.9%**, 범위 **1.3~8.7%**였다. 실행별 음의 cosine 비율 중앙값은 **47.9%**, 범위 **29.2~70.8%**였고 실행별 평균 cosine의 중앙값은 0.018이었다. Joint-NearFar의 두 seed 평균 cosine은 +0.069 및 −0.040이었다. Detached의 encoder TD norm은 정확히 0이었고 Matched의 auxiliary norm도 0이었다. 충돌률과 후반 비용 IQR의 ρ는 −0.05였다. 동일 λ에서도 타깃별 경사 비중이 달랐으며 이번 진단만으로 충돌과 불안정성 사이의 인과관계를 판단할 수 없다. [경사 층별 집계](../../results/phase3/gradient_summary.csv) · [공통 minibatch 원자료](../../results/phase3/gradient_batches.csv)

운영량에서도 같은 비용 방향이 단일 발주 전략을 뜻하지는 않았다. Step8의 best에서 Warehouse 평균 보유/결품은 seed 4의 0.05/10.20 및 seed 5의 1.72/4.40이었다. Mixed는 각각 1.11/5.64 및 2.12/5.59였다. Total z=8의 8기간 on-policy 실현 평균 입고는 두 seed에서 모두 8.48단위, 예측 평균은 8.82·8.91단위였다. [파트너별 holding·backlog와 발주 분산](../../results/phase3/policy_and_operations.csv)

## 3D · Normal 교차 검증

사전 선택 규칙에 따라 Basic 3A Joint 1위 Step8 z=16과 3B 선별 조합 Total z=8을 옮겼다. Mixed, 기존 NearFar z=16, Matched z=16·8을 대조군으로 넣었다. 두 seed 모두 5,000 episode였다. 실험 재개 시점에는 Normal의 후보만 확정돼 있었다. Phase 2.5의 Mixed seed 4만 재사용하고 나머지 11개를 학습했다. 기간당 물리 비용의 Normal BS focal 기준은 18.58이다. [후보 고정 기록](../../results/phase3/selection_normal.json) · [Normal 학습 곡선](../../results/phase3/normal_learning_curves.png)

| 모델 | Best seed 4 | Best seed 5 | 평균 best | 평균 last | Raw 곡선 평균 비용 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 19.23 | 20.07 | 19.65 | 20.22 | 43.57 |
| Matched z=16 | 19.88 | 20.05 | 19.96 | 20.13 | 50.21 |
| Joint-NearFar z=16 | 19.79 | 18.97 | 19.38 | 19.84 | 45.79 |
| Joint-Step8 z=16 | 18.84 | 19.63 | 19.24 | 103.39 | 50.57 |
| Joint-Total z=8 | 18.63 | 19.19 | 18.91 | 39.55 | 44.23 |
| Matched z=8 | 20.99 | 18.73 | 19.86 | 21.79 | 41.83 |

- Step8의 validation-best 개선은 Normal의 두 seed에서도 나타났다. Step8−Mixed는 −0.38, −0.44였다. 다섯 후반 checkpoint의 IQR은 평균 15.35로 Mixed의 1.91보다 컸다. Last 비용은 104.22 및 102.56이었다. Seed 4에서는 Warehouse 보유 비용이 91.65, seed 5에서는 Retailer 결품 비용이 85.43이었다. 크게 나빠진 두 정책의 비용은 서로 다른 단계와 재고 상태에서 발생했다.
- Total z=8은 평균 best 18.91로 Normal에서 가장 낮았다. 같은 z의 Matched 대비 best 차이는 seed 4에서 −2.36, seed 5에서 +0.45였다. Seed 5의 last는 60.47이었다. Basic에서 나타난 크기 통제 대비 개선 방향이 Normal의 두 seed에서도 모두 유지되지는 않았다.
- 기존 NearFar z=16의 평균 last는 19.84였다. 두 seed의 last가 각각 20.40과 19.28로, 실험한 Joint 후보 중 마지막 시점의 비용이 가장 낮았다. Raw validation 평균은 Mixed가 43.57, NearFar가 45.79였다. NearFar의 Normal 평균 best 개선은 seed 5에서 발생했으며, 학습 곡선 평균 비용은 Mixed보다 높았다. [두 비용 집계와 단계별 운영량](../../results/phase3/policy_and_operations.csv)

## 잠정 결론과 Phase 4

1. **타깃.** Basic과 Normal에서 Step8의 validation-best 개선이 두 seed에서 관찰됐다. Normal에서 큰 best–last 격차가 남았다. Cumulative8의 Basic 학습 곡선과 Detached-NearFar의 Basic best를 함께 보존할 가치가 있다. Near와 Far의 단독 우열은 seed에 따라 바뀌었다.
2. **용량.** 작은 z=8에서도 Total이 낮은 validation-best에 도달했다. Seed 4 screening의 최저 z는 타깃마다 달랐다. 용량 증가와 비용 개선 사이에 단조 관계나 반복적으로 확인된 상호작용은 없었다.
3. **공동 학습.** Basic에서는 같은 NearFar의 Detached가 Joint보다 낮은 best를 보였다. 공통 probe 오차와 정책 비용의 연관은 약했고, norm·cosine만으로 안정성의 차이를 설명하기 어려웠다. Normal에서는 Detached를 비교하지 않았다.
4. **다음 비교.** Phase 4에서는 안정적인 NearFar를 기존 Joint 기준으로 유지하고 Step8·Cumulative8 및 Detached의 우선순위를 사전에 지정한다. Normal에서 극단적인 보유·결품을 만든 checkpoint 구간을 재검증하고, tail 변동과 last를 선택 기준에 어떻게 반영할지 정한 뒤 architecture나 loss를 비교한다. 최종 보류 split은 이 탐색적 선택을 확인하는 후속 단계에서 연다.

총 46개 실행이 각 5,000 episode였다. 이 중 44개는 신규 학습으로 2,200만 interaction을 기록했고, Basic·Normal Mixed seed 4의 두 건은 동치 검증 후 재사용했다. 최종 집계는 모든 실행의 저장된 best·last 평가 배열을 다시 계산해 대조했다. 두 seed의 validation 결과와 3B의 일부 단일 seed screening을 사용했다. [실행·검증 manifest](../../results/phase3/run_manifest.json) · [전체 비용 요약](../../results/phase3/validation_summary.md)
