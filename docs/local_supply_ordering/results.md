# Joint SRDQN의 발주 정책과 동일 상태 행동 비용

**TL;DR.** 동일 Warehouse 상태 7,680개에서 Joint와 Matched는 실제 발주량을 63.9% 다르게 골랐다. Joint는 낮은 재고위치에서 더 주문하고 중간 이상에서 덜 주문하는 평균 패턴을 보였다. 특히 당기 도착 주문이 0인 높은 재고위치에서 차이가 뚜렷했다. 공통 Mixed continuation에서 Joint의 24기간 행동 비용은 Matched 대비 **−1.87 [−8.24, +4.50]**이었다. 새 학습은 0건이며, B/C 본 시뮬레이션은 로컬 CPU에서 **1분 14초** 걸렸다. [프로토콜](protocol.md) · [검증과 재현](verification.md) · [실행 설정·파일 해시](../../results/local_supply_ordering/run.json)

## B · 같은 상태에서 어떤 발주를 골랐는가

기존 seed 4–8의 Matched와 Joint를 수집 정책으로 사용했다. 각 seed에서 수집 정책별로 같은 32개 경로, 8개 거래처 조합, t=12·44·76을 교차했다. 네 모델의 입력은 각 행에서 물리 상태와 10×5 로컬 이력이 모두 같다. 아래 구간은 seed 평균 또는 짝차이의 Student t 95% 구간이다. [공통 상태별 집계](../../results/local_supply_ordering/b_conditions.csv) · [Seed별 집계](../../results/local_supply_ordering/b_by_seed.csv)

| 비교 | 평균 Joint 발주량 차이 [95% CI] | 실제 발주량 불일치 | 조정량 불일치 |
| --- | ---: | ---: | ---: |
| Joint − Matched | −0.023 [−0.313, +0.267] | 63.9% | 76.5% |
| Joint − Mixed | −0.215 [−0.631, +0.202] | 62.4% | 76.0% |
| Joint − Detached | −0.298 [−0.740, +0.143] | 61.6% | 75.0% |

| Opening IP | 상태 수 | Joint − Matched 실제 발주량 [95% CI] |
| --- | ---: | ---: |
| ≤−1 | 2,082 | +0.319 [−0.209, +0.846] |
| 0–3 | 2,160 | −0.072 [−0.384, +0.240] |
| 4–7 | 1,663 | −0.190 [−0.583, +0.202] |
| 8–11 | 810 | −0.273 [−0.758, +0.212] |
| ≥12 | 965 | −0.213 [−0.659, +0.234] |

당기 도착 주문을 0으로 맞추면 IP 8–11에서 **−0.406 [−0.608, −0.203]**(324행), IP ≥12에서 **−0.275 [−0.534, −0.017]**(410행)이었다. 낮은 IP의 양의 차이는 주로 도착 주문이 있는 층에서 관찰됐다. Joint는 Mixed와 Detached보다 모든 IP 구간에서 평균 발주량이 낮았다. IP 8–11의 Joint−Mixed는 −0.360 [−0.739, +0.020], IP 0–3의 Joint−Detached는 −0.281 [−0.476, −0.086]이었다. [실제 발주 곡선](../../results/local_supply_ordering/figures/b01_ip_order.pdf) · [조정량 곡선](../../results/local_supply_ordering/figures/b02_ip_adjustment.pdf) · [당기 주문 층별 곡선](../../results/local_supply_ordering/figures/b06_ip_order_incoming_strata.pdf) · [불일치율](../../results/local_supply_ordering/figures/b05_disagreement.pdf)

기대 공급을 계산한 1,920개 상태에서, IP×당기 주문 층 내 높은 공급(≥4)과 낮은 공급(<4) 간 주문량 차이의 Joint−Matched 대비는 near **+0.021 [−0.254, +0.295]**, far **+0.066 [−0.307, +0.439]**였다. IP 8–11에서는 표시 가능한 모든 near 구간에서 Joint의 점추정 발주량이 낮았지만, IP ≥12와 near ≥6의 차이는 −0.01단위였다. 공급이 많을수록 Joint가 Matched보다 발주를 더 크게 줄인다는 가설은 지지되지 않았다. [공통 공급 맥락 heatmap](../../results/local_supply_ordering/figures/b03_ip_near_supply.pdf) · [IP와 도착 주문을 층화한 공급 반응](../../results/local_supply_ordering/b_supply_response.csv)

Warehouse on-hand 1–3에서 Joint는 Matched보다 0.218단위 덜 주문했다(95% CI [−0.429, −0.007]). 실제 on-hand ≥8에서는 차이가 −0.036 [−0.288, +0.216]이었고, OO ≥12에서도 전체 평균 차이는 +0.072 [−0.126, +0.270]였다. 높은 IP이고 들어온 주문이 없는 상태의 발주 억제는 선행 연구에서 관찰된 과잉 재고 방문률 감소(Joint 4.7%, Matched 11.1%)를 설명할 수 있는 후보 패턴이다. 이미 on-hand가 8 이상이거나 pipeline이 많은 모든 상태에서 발주를 억제한다는 근거는 약하다. 두 결과를 연결해 장기 방문률 변화의 원인을 식별하지는 않았다. [On-hand × OO heatmap](../../results/local_supply_ordering/figures/b04_inventory_pipeline.pdf) · [기존 방문률](../supply_when_where/results.md#신규-정적-궤적의-시간과-상태)

## C · 같은 상태에서 어떤 첫 주문의 비용이 낮았는가

Primary 1,920개 상태에서 factual 거래처와 공통 Mixed continuation을 유지했다. 7,624개의 고유한 상태·첫 발주량 후보를 각 256회 24기간 rollout했다. 선택 128회로 reference를 고르고 별도의 평가 128회로 costs와 regret을 계산했다. 비용 단위는 네 단계의 24기간 합이다. 원래 연구의 100기간 평균과 직접 비교하려면 단위와 평가 조건을 함께 고려해야 한다. [표와 구간](../../results/local_supply_ordering/c_conditions.csv) · [Seed별 집계](../../results/local_supply_ordering/c_by_seed.csv)

| 모델 | 선택 주문 평균 비용 | Held-out regret [95% CI] |
| --- | ---: | ---: |
| Mixed | 542.11 | 24.72 [19.36, 30.08] |
| Matched | 542.10 | 24.71 [20.23, 29.20] |
| Joint | 540.23 | 22.84 [17.12, 28.56] |
| Detached | 541.70 | 24.31 [15.80, 32.82] |

Reference의 held-out 평균 비용은 517.39였다. 상태별 음수 regret은 Mixed·Matched·Joint·Detached에서 각각 49·49·44·43개였으며 그대로 보존했다. [Regret 그림](../../results/local_supply_ordering/figures/c01_heldout_regret.pdf)

| 비교 | 전체 상태의 비용 차이 [95% CI] | 다른 실제 주문을 택한 상태의 차이 [95% CI] | 불일치에서 Joint 비용이 낮은 비율 |
| --- | ---: | ---: | ---: |
| Joint − Matched | −1.87 [−8.24, +4.50] | −3.09 [−13.39, +7.21], n=1,178 | 51.7% [44.7%, 58.7%] |
| Joint − Mixed | −1.88 [−9.16, +5.41] | −3.72 [−15.79, +8.34], n=1,147 | 52.1% [42.3%, 61.9%] |
| Joint − Detached | −1.47 [−11.21, +8.28] | −1.08 [−19.11, +16.95], n=1,144 | 51.0% [37.2%, 64.8%] |

Joint−Matched의 seed 4–8 전체 대비는 +2.46, −5.76, +2.71, −0.03, −8.73이었다. Warehouse에서의 짝차이는 −1.97 [−5.18, +1.24]였다. 평균 비용과 regret은 Joint가 가장 작았으며, 세 공급망 비용 짝차이의 구간은 모두 0을 포함했다. [전체 및 주문 불일치 대비 그림](../../results/local_supply_ordering/figures/c02_paired_cost_and_disagreement.pdf)

탐색적 조건에서는 Joint−Matched 비용이 IP ≤−1에서 +4.73 [−2.74, +12.20], IP 8–11에서 −7.85 [−22.51, +6.80]이었다. On-hand 1–3에서는 발주량 감소와 함께 **−8.83 [−16.21, −1.44]**가 관찰됐고 5개 seed에서 차이가 음수였다. On-hand ≥8에서의 차이는 −7.36 [−21.49, +6.77]이었다. Near 4–<6에서는 −5.90 [−15.35, +3.54], near ≥6에서는 −0.06 [−7.19, +7.06]이었다. Far ≥6의 점추정은 +0.97이었다. [IP × near 비용 heatmap](../../results/local_supply_ordering/figures/c03_ip_near_action_cost.pdf) · [IP × far 비용 heatmap](../../results/local_supply_ordering/figures/c04_ip_far_action_cost.pdf)

Distributor B와 S의 점추정은 각각 −1.16과 −2.57이었다. t=12, 44, 76의 평균은 +1.95, −3.70, −3.86이었다. Matched가 수집한 상태에서는 −4.62, Joint가 수집한 상태에서는 +0.89였으며 두 구간 모두 0을 포함했다. 전체 평균은 두 수집 정책을 동등하게 포함한 분포에 조건부다. [조건별 비용 전체 표](../../results/local_supply_ordering/c_conditions.csv)

사전 규칙으로 뽑은 seed 4·t=44·BBB·path 0의 Matched 상태에서 Joint는 1개를, Matched와 Mixed는 3개를 주문했다. held-out 비용은 각각 291.67과 281.58이었다. Detached는 2개를 주문해 285.63이었다. 선택 draw의 reference는 3개였으며 이 예에서는 Joint의 비용이 더 높았다. [실제 상태의 주문별 비용 곡선](../../results/local_supply_ordering/figures/c05_example_cost_curve.pdf) · [곡선 수치](../../results/local_supply_ordering/c_example.csv)

### Continuation 민감도

사전에 정한 같은 480개 상태, 같은 외생 draw를 사용했다. Joint−Matched 평균은 두 continuation에서 음수였다. Joint−Mixed와 Joint−Detached의 점추정은 continuation을 바꾸면 부호가 뒤집혔다. [같은 상태에서의 민감도 그림](../../results/local_supply_ordering/figures/c06_continuation_sensitivity.pdf)

| 비교 | Mixed continuation [95% CI] | Joint continuation [95% CI] |
| --- | ---: | ---: |
| Joint − Matched | −1.47 [−7.64, +4.69] | −2.16 [−8.07, +3.74] |
| Joint − Mixed | −1.98 [−7.65, +3.69] | +1.44 [−1.33, +4.21] |
| Joint − Detached | −0.95 [−8.52, +6.61] | +1.00 [−4.45, +6.45] |

## 결과 해석과 한계

1. **어떤 발주가 달랐나?** Joint는 낮은 IP에서 Matched보다 더 주문하는 경향이 있었고, IP가 높고 당기 도착 주문이 없을 때는 덜 주문했다. 실제 수요가 같은 상태에서도 조정량 차이의 일부는 0 하한에서 같은 주문으로 합쳐졌다.
2. **첫 행동 비용은 낮았나?** 공통 Mixed continuation에서는 Joint가 가장 낮은 평균 regret을 보였다. 사전 주 비교의 95% 구간은 0을 포함했고 comparator에 따라 continuation 민감도가 있었다.
3. **과잉 재고 감소는 어디서 왔나?** 높은 IP에서 주문이 없을 때 발주를 덜 하는 패턴과, on-hand 1–3에서 발주와 행동 비용이 함께 낮아지는 패턴이 관찰됐다. 공급량이 크면 더 강하게 주문을 줄인다는 가설과 이미 높은 on-hand에서 일률적으로 주문을 줄인다는 가설은 지지되지 않았다.
4. **새 seed에서 개선이 재현됐나?** 이번 실행 범위는 B/C였다. 학습 seed 확장은 수행하지 않아 새 seed에 대한 재현성 추정은 없다.

구간은 독립 학습 seed 다섯 개만 반복 단위로 사용했다. 상태 패널, 3개 시점, 공통 continuation, MC 예산에 조건부이며 조건별 구간은 다중 비교를 보정하지 않았다. 공급 맥락은 공통 Mixed의 조정량 0에서 추정한 환경 맥락이다. Joint 내부 보조 head의 예측이 Q를 바꾼 경로를 직접 개입해 식별하지는 않았다. [프로토콜](protocol.md)
