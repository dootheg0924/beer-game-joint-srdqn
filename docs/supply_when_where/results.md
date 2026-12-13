# Joint 공급 예측의 운영 이질성과 파트너 정책 전환 결과

기존 Mixed, Matched, Joint, Detached의 검증 선택 checkpoint **20개**를 같은 100기간 Beer Game에서 고정 평가했다. A1은 기존 final **40,960개**를 재집계했다. 신규 독립 수요 경로 256개에서는 정적 **40,960개**, 전환 **81,920개** episode를 수집했다. 비용 단위는 달리 표시한 곳을 제외하면 네 단계의 기간당 원비용이다. 구간은 학습 seed 다섯 개의 Student t 95% 구간이다. [프로토콜과 실행 명령](protocol.md) · [검증](verification.md)

## A · 운영 이질성

### 기존 정적 최종 평가

Joint의 전체 짝차이는 Matched 대비 **−2.136 [−6.930, 2.659]**, Mixed 대비 **−1.390 [−6.462, 3.681]**이었다. 비용이 감소한 seed는 각각 3/5와 4/5였다. 조합별로 Joint−Matched는 BSS에서 −4.902, Joint−Mixed는 SSB에서 −4.114로 가장 작았다. 8개 조합의 두 대비 모두 seed 95% 구간에 0이 포함됐다. [조합별 seed·비용·구간](../../results/supply_when_where/experiment_a/combination_costs.csv) · [조합별 그림](../../results/supply_when_where/figures/a01_partner_combinations.png)

| 조합 | Joint − Matched | Joint − Mixed |
| --- | ---: | ---: |
| BBB | +0.163 | −0.010 |
| BBS | −1.201 | −0.823 |
| BSB | −2.897 | −1.712 |
| BSS | −4.902 | −2.186 |
| SBB | −2.593 | −0.573 |
| SBS | −0.768 | −1.229 |
| SSB | −1.972 | −4.114 |
| SSS | −2.914 | −0.475 |

| 대비 | Distributor B | Distributor S | 상호작용 S − B [95% CI] |
| --- | ---: | ---: | ---: |
| Joint − Matched | −1.100 | −3.171 | −2.072 [−7.125, 2.982] |
| Joint − Mixed | −0.659 | −2.121 | −1.463 [−5.056, 2.131] |

새로운 정적 경로에서도 Joint−Matched의 B·S 값은 −1.408·−3.248, Joint−Mixed는 −0.704·−2.169였다. 기존과 신규 평가 모두에서 S 그룹의 평균 차이가 더 작았으며, 기존 primary 상호작용 두 구간에는 0이 포함됐다. [Retailer·Distributor·Manufacturer 그룹](../../results/supply_when_where/experiment_a/partner_factor_effects.csv) · [신규 정적 기간·그룹별 비용](../../results/supply_when_where/experiment_a/time_window_costs.csv) · [상호작용 그림](../../results/supply_when_where/figures/a02_distributor_factor.png)

기존 전체 Joint−Matched 차이는 Retailer −0.434, Warehouse **−1.910**, Distributor +0.186, Manufacturer +0.022였다. Joint−Mixed는 각각 −0.396, **−0.760**, −0.222, −0.012였다. BSS의 Joint−Matched 비용은 Warehouse에서 −2.764, Retailer에서 −0.949, Manufacturer에서 −0.774, Distributor에서 −0.415였다. 같은 BSS에서 Joint의 Warehouse 보유량은 1.382, 발주량은 0.035, 입고량은 0.033 적었고 backlog는 0.078 많았다. [단계별 비용과 조합별 운영량](../../results/supply_when_where/experiment_a/stage_cost_decomposition.csv) · [단계별 그림](../../results/supply_when_where/figures/a03_stage_decomposition.png)

### 신규 정적 궤적의 시간과 상태

| 기간 | Joint − Matched 비용 | Joint − Mixed 비용 | Joint − Matched Warehouse 보유량 | Joint − Matched Warehouse backlog |
| --- | ---: | ---: | ---: | ---: |
| 0–19 | +0.132 | +0.468 | −0.010 | −0.487 |
| 20–39 | +0.235 | −2.874 | −0.271 | −0.936 |
| 40–59 | −3.564 | −1.854 | −1.295 | +0.246 |
| 60–79 | −3.902 | −0.816 | −1.652 | +0.724 |
| 80–99 | −4.541 | −2.108 | −1.969 | +0.658 |

Joint−Matched 기간당 비용 차이는 신규 경로의 0–39에서 +0.132~+0.235, 40–99에서 −4.541~−3.564였다. 80–99에서 발주와 입고는 각각 −0.023, −0.018이었다. 다섯 구간 중 Joint−Matched와 Joint−Mixed의 95% 구간은 모두 0을 포함했다. [시간 구간별 비용·발주·입고](../../results/supply_when_where/experiment_a/time_window_costs.csv) · [재고와 backlog 추이](../../results/supply_when_where/figures/a04_warehouse_inventory.png)

신규 정적 궤적에서 Joint는 Matched보다 opening backlog가 있는 기간을 더 자주 방문했고(70.1% 대 62.1%), 실제 출하가 당기 도착 주문과 기존 backlog의 합보다 적은 기간도 더 자주 방문했다(70.8% 대 62.6%). Opening on-hand ≥ 8은 Joint 4.7%, Matched 11.1%였다. Backlog가 양수인 기간의 평균 비용은 각각 16.13과 16.87이었다. 이 조건의 평균은 각 모델이 방문한 서로 다른 상태로 계산했다. [조건별 방문률과 운영량](../../results/supply_when_where/experiment_a/operational_state_summary.csv)

### 공급 예측과 비용의 관계

신규 static에서 near·far RMSE는 Joint **2.149·2.362**, Detached **1.924·2.268**이었다. Joint far RMSE는 Distributor B의 **1.951**에서 S의 **2.711**로 증가했으며, Detached도 **1.760**에서 **2.676**으로 증가했다. Joint의 near 예측은 실제 입고가 0인 창에서 평균 1.683단위를 높게, 8단위 이상인 창에서 2.146단위를 낮게 예측했다. 직전 4기간 대비 실제 입고가 4 이상 늘어난 창의 평균 예측 오차는 Joint near −1.939, far −2.140이었다. Episode RMSE와 비용의 조합 내 상관은 Joint seed별 near +0.075~+0.319, far +0.207~+0.377였다. Detached는 각각 −0.212~+0.334, −0.123~+0.467였다. 각 모델의 forecast 오차와 비용은 해당 정책의 궤적에 조건부다. [조건별 예측 오차·bias](../../results/supply_when_where/experiment_a/supply_prediction_by_condition.csv) · [예측–비용 상관](../../results/supply_when_where/experiment_a/forecast_cost_association.csv) · [시점별 예측 그림](../../results/supply_when_where/figures/a05_static_prediction.png)

## B · 정책 전환과 무전환 대비 추가 비용

t=50에 한 거래처를 바꾸고, 원래 조합을 유지한 동일 모델·seed·경로와 비교했다. 절대 비용은 전환 이후 원비용 평균이다. 추가 비용은 같은 모델에서 전환 비용 − 무전환 비용이다. 아래의 누적은 50기간 합계다. [16개 조건](../../results/supply_when_where/experiment_b/switching_scenarios.csv) · [절대 비용](../../results/supply_when_where/experiment_b/switching_costs.csv) · [모델별 추가 비용과 구간](../../results/supply_when_where/experiment_b/switching_incremental_cost.csv)

| 모델 | Retailer 절대 비용 | Retailer 추가 평균 / 누적 | Distributor 절대 비용 | Distributor 추가 평균 / 누적 |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 19.606 | +0.378 / +18.885 | 22.829 | +3.600 / +179.989 |
| Matched | 22.171 | +0.243 / +12.154 | 24.968 | +3.040 / +152.022 |
| Joint | 17.859 | −0.019 / −0.964 | 20.845 | +2.966 / +148.320 |
| Detached | 22.160 | +0.136 / +6.819 | 26.053 | +4.029 / +201.468 |

| 전환 대상 | Joint − Matched 절대 차이 [95% CI] | Joint − Matched 추가 차이 [95% CI] | Joint − Mixed 절대 차이 [95% CI] |
| --- | ---: | ---: | ---: |
| Retailer | −4.312 [−11.921, 3.297] | −0.262 [−0.552, 0.027] | −1.747 [−10.510, 7.015] |
| Distributor | −4.124 [−11.718, 3.471] | −0.074 [−1.302, 1.154] | −1.984 [−10.330, 6.362] |

Joint−Matched 추가 비용의 seed 4–8 값은 Retailer **−0.259, −0.588, +0.071, −0.255, −0.282**, Distributor **+0.166, +0.634, −1.123, +1.037, −1.084**였다. 평균 누적 차이는 각각 −13.119 및 −3.702이다. 전환 대상으로 묶었을 때 Joint−Mixed의 추가 비용 차이는 Retailer −0.397 [−1.134, 0.340], Distributor −0.633 [−3.622, 2.356]이었다. 5개 seed의 평균에서 Joint의 절대 비용이 두 대상 모두에서 Mixed와 Matched보다 낮았고, 두 primary 추가 비용 차이의 구간에는 0이 포함됐다. [Seed 수준 짝차이와 구간](../../results/supply_when_where/experiment_b/switching_paired.csv) · [절대·추가 비용 비교 그림](../../results/supply_when_where/figures/b01_absolute_and_incremental.png)

### 방향과 초기 파트너 맥락

| 대상·방향 | Matched 추가 비용 | Joint 추가 비용 | Joint − Matched [95% CI] |
| --- | ---: | ---: | ---: |
| Retailer B→S | +1.714 | +1.880 | +0.167 [−1.728, 2.061] |
| Retailer S→B | −1.228 | −1.919 | −0.691 [−2.392, 1.009] |
| Distributor B→S | +14.661 | +12.467 | −2.195 [−7.273, 2.884] |
| Distributor S→B | −8.581 | −6.534 | +2.046 [−2.502, 6.595] |

Joint−Matched 추가 비용의 Distributor − Retailer 상호작용은 +0.188 [−1.232, 1.608], B→S − S→B 상호작용은 −1.692 [−7.732, 4.349]였다. 두 미전환 거래처 맥락 BB·BS·SB·SS에서 Joint−Matched 값은 Retailer의 경우 −0.247·−0.395·−0.149·−0.258, Distributor의 경우 −1.294·+0.700·−0.322·+0.619였다. 모든 초기 조합·방향·맥락 기준의 짝차이와 구간을 파일에 포함했다. [맥락별 전체 대비](../../results/supply_when_where/experiment_b/switching_paired.csv) · [16개 전환별 그림](../../results/supply_when_where/figures/b03_switching_scenarios.png)

### 시간, 물류 및 예측

- Retailer 전환에서 Joint의 실제 발주가 가장 먼저 달라진 시점은 t=52였다. Distributor 전환의 가장 이른 발주 차이는 t=57이었다. 실제 Warehouse 입고 차이는 두 대상 모두 가장 이른 t=56에 발생했고 로컬 직전 입고 채널에는 t=57에 반영됐다. [최초 차이와 발생 비율](../../results/supply_when_where/experiment_b/switching_first_response.csv)
- Distributor 전환의 Joint 추가 비용은 t=50–59 **+0.294**, 60–69 **+9.681**, 70–79 **+3.973**, 80–99 **+0.442**였다. 60–69 구간에서 보유량은 +0.726, backlog는 −0.718, 발주는 +0.006, 입고는 +0.054였다. Retailer 전환의 같은 구간 비용은 **−0.073, −0.021, −0.196, +0.097**이었다. [구간별 정적·전환·추가 비용과 운영량](../../results/supply_when_where/experiment_b/switching_time_windows.csv) · [기간별 비용·발주·입고](../../results/supply_when_where/figures/b02_switching_dynamics.png)
- Distributor 전환에서 Joint−Matched 절대 비용 차이의 Warehouse 성분은 −3.583이었다. 추가 비용 차이에서 Warehouse 성분은 −0.095, Manufacturer 성분은 +0.259였다. [단계별 원비용과 짝차이](../../results/supply_when_where/experiment_b/switching_stage_costs.csv)
- 전환 시점을 가로지르는 창에서는 관측상 미리 예측한 값과 그 창 안 실제 입고가 대조군과 같았다. 이 창의 마지막 입고는 늦어도 t=52로 관측된 첫 입고 차이 t=56보다 앞선다. 전환 후 origin에 대한 near·far RMSE는 Joint **2.218·2.367**, 대응 무전환 궤적에서 **2.030·2.121**이었다. Detached는 각각 **2.185·2.428**, static **1.857·2.058**이었다. [Origin·target 시기별 bias와 RMSE](../../results/supply_when_where/experiment_b/switching_prediction.csv) · [전환 전후 예측 그림](../../results/supply_when_where/figures/b04_switching_prediction.png)

이 결과의 독립 단위는 고정된 다섯 학습 seed다. 정책이 방문한 운영 상태와 공급 예측 오차는 설명적 지표이며, 전환 효과는 사전에 정한 대상·시점·두 고정 규칙과 수요 분포에 조건부다. 정적 비용이 낮았던 정도와 전환 비용의 변화량은 별개로 읽어야 한다.
