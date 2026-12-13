# RQ1 실험 세부 결과 및 재현

[RQ1 통합 해석](report.md) · [결과 파일 안내](../../results/rq1/README.md)

RQ1은 같은 Warehouse 로컬 이력과 환경 상호작용 예산에서 거래처의 상태·발주를 복원하도록 학습한 AM-SRDQN이 Mixed SRDQN과 용량 대조군보다 공급망 비용을 낮추는지 묻는다. 공급망 비용은 네 단계의 기간당 보유 및 미충족 주문 비용 합계다. 거래처 유형을 나타내는 세 글자는 Retailer, Distributor, Manufacturer 순서이며 B는 Base-stock, S는 Sterman이다. [기존 실험 설계](early-protocol.md)


## 기존 실험 진행 상태

`logs/rq1-complete/`에서 14개 실행의 완료를 확인했다. 이 중 혼합 거래처 실험은 네 모델과 seed 4·5·6의 12개 실행이다. 당시 결과에서 AM의 비용은 Mixed보다 1.269(5.5%), 용량 대조군보다 4.492(17.2%) 낮았다. Mixed 대비 seed별 차이는 −5.149, +1.351, −0.009였다. 해당 테스트 경로는 후속 분석에서 탐색용으로 사용했다.

### 검증 학습 곡선

| 모델 | 200 | 400 | 600 | 800 | 1,000 | 1,200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 45.22 ± 31.03 | 35.77 ± 18.22 | 30.86 ± 11.46 | 50.43 ± 14.92 | 28.20 ± 5.56 | 36.05 ± 13.17 |
| Matched | 48.17 ± 13.11 | 39.98 ± 10.97 | 38.96 ± 16.69 | 28.63 ± 2.22 | 43.50 ± 11.09 | 26.23 ± 2.05 |
| AM | 50.80 ± 13.53 | 28.10 ± 13.11 | 36.33 ± 26.23 | 40.96 ± 20.98 | 36.56 ± 11.59 | 24.32 ± 5.90 |
| Oracle | 51.50 ± 0.16 | 37.06 ± 26.19 | 23.66 ± 11.25 | 19.14 ± 6.03 | 25.97 ± 12.09 | 29.63 ± 2.33 |

값은 seed 3개의 평균 ± 표본 표준편차다. Mixed는 1,000에서 1,200으로 갈 때 평균 비용이 올랐으며, seed 6의 최저 비용 시점은 200이었다. Matched는 1,200에서 평균 비용이 가장 낮았으나 세 seed 중 두 개의 최저 비용 시점은 600과 800이었다. 두 모델 모두 곡선 변동이 커서 마지막 두 시점으로 수렴을 판정하기 어렵다. AM의 최저 비용 시점도 400부터 1,200까지 분산됐다.

| 모델 | Seed | 선택 episode | 선택 비용 | 1,200 비용 | 선택 시 업데이트 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 4 | 1,200 | 25.754 | 25.754 | 115,001 |
| Mixed | 5 | 600 | 20.732 | 31.513 | 55,001 |
| Mixed | 6 | 200 | 20.511 | 50.898 | 15,001 |
| Matched | 4 | 1,200 | 23.865 | 23.865 | 115,001 |
| Matched | 5 | 600 | 25.002 | 27.514 | 55,001 |
| Matched | 6 | 800 | 26.330 | 27.305 | 75,001 |
| AM | 4 | 1,200 | 19.550 | 19.550 | 115,001 |
| AM | 5 | 600 | 21.643 | 30.918 | 55,001 |
| AM | 6 | 400 | 20.019 | 22.497 | 35,001 |
| Oracle | 4 | 800 | 26.056 | 27.031 | 75,001 |
| Oracle | 5 | 1,000 | 15.050 | 31.517 | 95,001 |
| Oracle | 6 | 800 | 15.028 | 30.343 | 75,001 |

기존 실행은 TensorBoard scalar 기록이 꺼져 있었다. TD loss, reconstruction loss, 실제 epsilon 및 학습률 추이는 미수집이다. 완료 시각이 남은 10개 혼합 실행의 총 경과시간은 618–859초다. 복구한 Mixed seed 4와 Oracle seed 4는 전체 실행 시간이 빠졌으나, 원 실행 stdout에 마지막 검증까지 걸린 시간 638.7초와 669.8초가 남아 있다. 별도 테스트 복구 시간은 각각 146.4초와 150.1초다. 1,200 episode의 비용은 검증 CSV에서 읽었다. 두 체크포인트 파일은 새 로거에서 구분해 저장한다. [검증 학습 곡선](../../results/rq1/learning/legacy_validation.png) · 원자료 · `logs/rq1-followup/audit/`

### 시뮬레이터 고정 정책 검증

기존 테스트 100개 수요 경로를 고정 정책 모두에 공통 적용했다. Warehouse Base-stock의 목표값은 기존 검증 16개 경로에서 0–20을 탐색해 2를 선택했다. 검증 비용은 29.763이다.

| 조건 | 실제 기간당 비용 | 논문 참고값 |
| --- | ---: | ---: |
| All-Base-stock, 목표 `[8, 8, 0, 0]` | 6.831 | 2.0705 |
| 공개 코드의 All-Sterman | 107.716 | 31.58 |
| Sterman 파트너, Warehouse Base-stock | 34.492 | 9.56 |
| All-Sterman, 목표 평균 수요 1 | 98.603 | — |
| All-Base-stock, Manufacturer 운송 리드타임 2 | 6.887 | — |
| All-Sterman, Manufacturer 운송 리드타임 2 및 목표 평균 수요 1 | 51.094 | — |

원 논문 §4.1은 정보·운송 리드타임을 모두 2로 두며 발주 전에 `AS[t]`를 관측한다. 여기서는 Manufacturer의 정보/운송 리드타임이 0/4이고, Warehouse의 발주 직전 네트워크 입력은 `[backlog, on_hand, OO, AS[t-1], AO[t]]`이다. 시점 0의 `AS[-1]`은 초기화된 0이다. `getCurState`의 feature 순서는 문서의 관측 수식 표기와 다르다. 초기 IL, AO, AS는 모두 0이다. 공개 코드의 Sterman 목표값은 상한이 배타적인 `[0,3)`에서 경계값의 평균 1.5를 사용한다. 논문 부록 B는 실제 수요 평균을 사용하며 값은 1이다. 고정 정책 민감도 결과는 이 차이가 Sterman 비용에 영향을 주며 남은 수치 차이를 전부 설명하지 못함을 보여준다. 로컬 `gameConfig=4`와 `8`의 기본 파생 설정을 비교했을 때 차이는 파트너 유형과 설정 번호였다. 기존 고정 SSS의 Warehouse SRDQN 비용은 20.341이며 Table 1의 참고값은 4.68이다. 기존 고정 실행의 1,200 episodes는 §4.1의 최대 60,000 episodes와 차이가 있다. [원 논문 §4.1, Table 1, 부록 B·J](https://arxiv.org/html/1708.05924) · [시뮬레이터 원본](https://github.com/OptMLGroup/DeepBeerInventory-RL)

코드는 수요와 도착 주문을 반영한 뒤 발주하고 `OO`와 이후 주문 도착을 갱신한다. 입고는 같은 기간에 순재고를 늘리고 해당 `OO`를 줄인다. 당기 도착 주문과 기존 backlog를 보유 재고 및 당기 입고 범위 안에서 출하하고, 당기 도착 주문을 차감한 기말 순재고로 비용을 계산한다. 테스트는 모든 단계의 `IL[t+1] = IL[t] + AS[t] − AO[t]`, `OO[t+1] = OO[t] + q[t] − AS[t]`, 파이프라인 보존, 비음수 발주 및 마지막 transition의 terminal을 검증한다. 논문의 의사코드와 실제 코드 사이에는 기간 및 backlog 재고 시점의 표기 차이가 있다. 현재 구현의 보존식은 성립한다. [회귀 테스트](../../tests/test_episode.py)

학습 보상은 `−cost[t]/200`이고 누적 보상은 `gamma × 이전 누적 보상 + 당기 보상`이다. 에피소드 종료 시점에 replay의 이번 에피소드 transition마다 `20 × (다른 세 단계의 할인 누적 보상 합 + 0.1)/(3 × T)`를 더한다. 이 보정은 해당 에피소드의 마지막 optimizer step 이후 적용되어 이후 replay sampling에서 반영된다. 논문 §3.1과 Algorithm 1도 에피소드 종료 후 피드백을 적용한다. 스케일, 상수, 분모와 할인 계산은 공개 코드의 구현 선택이다. 이번 비교는 해당 동작을 공통으로 적용했다. 평가 비용은 보정 전 물리 비용이다. [원 논문 §3.1](https://arxiv.org/html/1708.05924#S3.SS1) · 고정 정책 비용과 발주 분포 · `logs/rq1-followup/audit/`


## 기존 체크포인트 보완 평가

검증으로 고른 체크포인트를 복원해 12개 혼합 실험의 9,600개 테스트 episode 비용이 기존 CSV와 일치함을 확인했다. AM 예측 기준선은 각 seed에서 같은 frozen AM 정책으로 얻은 별도 학습용 수요 경로 32개와 검증 경로 32개를 사용했다. Ridge는 같은 50개 로컬 이력 feature를 표준화한 뒤 타깃마다 7개 정규화 후보의 검증 MSE를 비교했다. 학습 평균과 feature 표준화, 회귀 계수는 학습용 rollout에서 계산했다. 아래 값은 3개 seed와 8개 조합의 episode를 동일 가중으로 모아 얻었다.

| 거래처 | 타깃 | 실제값 평균 ± SD | 평균 기준 MAE / RMSE | Ridge MAE / RMSE | AM MAE / RMSE | AM skill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Retailer | IL | −0.852 ± 5.854 | 4.532 / 5.782 | 2.130 / 2.841 | 1.487 / 2.034 | 0.876 |
| Retailer | OO | 10.577 ± 8.525 | 6.321 / 8.424 | 0.765 / 1.035 | 0.851 / 1.117 | 0.982 |
| Retailer | 발주량 | 1.082 ± 1.140 | 0.857 / 1.140 | 0.778 / 1.039 | 0.716 / 0.928 | 0.338 |
| Distributor | IL | −2.044 ± 7.659 | 5.915 / 7.651 | 2.927 / 3.910 | 2.066 / 2.957 | 0.851 |
| Distributor | OO | 7.201 ± 6.944 | 5.218 / 6.943 | 2.997 / 4.255 | 2.737 / 3.990 | 0.670 |
| Distributor | 발주량 | 1.177 ± 1.485 | 1.185 / 1.485 | 0.498 / 0.719 | 0.384 / 0.586 | 0.844 |

Skill은 `1 − MSE(AM) / MSE(학습 평균)`이다. AM은 Ridge보다 다섯 타깃에서 RMSE가 낮았다. Retailer OO는 Ridge가 더 정확했고, Retailer 발주량은 학습 평균 대비 나머지 다섯 타깃보다 개선 폭이 작았다. seed×조합 평균을 각각 제거한 episode 수준 비용과 AM RMSE의 Pearson 상관은 Retailer의 IL·OO·발주량에서 +0.232, +0.028, −0.114, Distributor에서 +0.454, +0.362, +0.273이었다. 이 수치는 같은 모델과 경로에서의 연관성이다. 타깃·조합·seed별 오차와 Ridge 선택 · `logs/rq1-followup/legacy-analysis/`

| 운영 지표 | Mixed | Matched | AM | Oracle |
| --- | ---: | ---: | ---: | ---: |
| Warehouse 발주 평균 | 1.129 | 1.212 | 1.150 | 1.143 |
| Warehouse 발주 분산 | 1.971 | 1.908 | 1.788 | 1.823 |
| Warehouse 보유 재고 | 1.658 | 3.473 | 1.708 | 2.238 |
| Warehouse backlog | 7.493 | 7.653 | 6.454 | 6.939 |
| Warehouse 입고 | 1.050 | 1.122 | 1.070 | 1.067 |
| Warehouse 출하 | 1.009 | 1.022 | 1.027 | 1.018 |
| Warehouse bullwhip ratio | 3.015 | 2.918 | 2.735 | 2.788 |

발주 분산과 bullwhip ratio는 경로별 계산을 평균했다. Bullwhip ratio의 분모는 최종 수요 분산이다. AM의 Warehouse backlog는 Mixed보다 1.039 낮았고 발주 분산은 약 9.3% 낮았다. AM의 Warehouse 보유 재고가 조금 늘면서 자체 비용은 0.100 증가했으며 Retailer·Distributor·Manufacturer 비용이 각각 0.472·0.536·0.360 줄었다. 학습 seed 단위 짝차이의 95% t 구간은 AM − Mixed에서 [−9.785, 7.248], AM − Matched에서 [−8.561, −0.422]다. 같은 seed와 경로에서 평가한 800개 episode는 하나의 학습 seed 평균을 이룬다. 전 단계 운영 지표와 짝차이 · `logs/rq1-followup/legacy-analysis/`

Warehouse의 조정량 −2, −1, 0, +1, +2 선택 비율은 AM에서 24.0%, 20.7%, 25.7%, 15.2%, 14.5%, Mixed에서 24.2%, 22.0%, 24.6%, 13.4%, 15.8%였다. 궤적 그림은 미리 지정한 seed 4, 공통 수요 경로 0의 BBB와 SSS에서 네 모델을 비교한다. [BBB 궤적](../../results/rq1/operations/legacy_trajectory_BBB.png) · [SSS 궤적](../../results/rq1/operations/legacy_trajectory_SSS.png)


## 학습률 검토와 장기 프로토콜

기존 검증 곡선의 변동을 고려해 초기 학습률 0.00025와 0.0001을 검토했다. Mixed, Matched, AM 모두 seed 4·5에서 후보별 1,200 episodes와 115,001 업데이트, 공통 검증 32개 경로 및 200-episode 검증 간격을 사용했다. 최종 공통 학습률은 **Mixed 두 seed의 검증 선택 비용 평균이 가장 낮은 후보**로 정했다. 각 모델의 값은 검증 비용이 가장 낮은 episode의 값이다.

| 초기 학습률 | 모델 | Seed 4 | Seed 5 | 평균 |
| ---: | --- | ---: | ---: | ---: |
| 0.00025 | Mixed | 26.503 | 22.098 | 24.300 |
| 0.00025 | Matched | 25.987 | 26.557 | 26.272 |
| 0.00025 | AM | 21.600 | 24.537 | 23.069 |
| 0.0001 | Mixed | 29.606 | 24.330 | 26.968 |
| 0.0001 | Matched | 22.474 | 22.337 | 22.406 |
| 0.0001 | AM | 21.807 | 31.886 | 26.846 |

공통 학습률 **0.00025**를 채택했다. Matched의 파일럿 평균은 0.0001에서 더 낮았다. 본 비교는 사전에 정한 공통 설정에서 AM 학습 방식의 효과를 평가한다. 탐색 예산은 두 학습률에 사용했고 target sync 1,000, replay 100,000, warm-up 5,000, batch 64, gamma 0.99와 학습률 decay 설정을 유지했다. 파일럿의 경과시간은 실행당 약 348–527초였으며, CPU 8개에서 긴 실행을 병렬화했다. [파일럿 실행별 검증 및 시간](../../results/rq1/learning/pilot_results.csv)

장기 학습은 세 핵심 모델에 seed 4·5·6·7·8, 실행당 5,000 episodes와 500,000 상호작용, 495,001 업데이트로 고정했다. 모든 실행이 5,000-episode epsilon schedule로 처음부터 학습한다. 장기 run 안의 1,200과 5,000 검증 시점은 같은 schedule에서 비교할 수 있다. 기존 실험과의 차이에는 schedule 및 검증·평가 수요 경로 변화가 함께 들어간다. CPU 예산은 다섯 seed의 핵심 대조에 배정했다. Oracle은 기존 체크포인트 평가의 참고군이다.

새 검증용 32개 경로와 최종 평가용 100개 경로는 독립 RNG seed 2026121001과 2026121002에서 생성했다. 예측 기준선 학습용 경로 32개는 seed 2026121003을 사용했다. 번들 training/test의 100기간 62,000개 경로와 새 경로 164개가 모두 다름을 확인했다. 모든 모델과 seed, 여덟 조합에 같은 검증 및 최종 평가 경로를 적용한다. 체크포인트는 검증 평균 비용으로 선택한다. 최종 평가는 장기 학습을 모두 마친 뒤 실행한다. 경로 배열, ID와 SHA-256은 `logs/rq1-followup/splits/`에 저장했다. 최종 평가 배열의 SHA-256은 `1be514d7ec5cab02407257104ea3e2b9757793d31b5aee5bd12ecf97657f975d`이다. [확정 프로토콜 및 경로 해시](../../results/rq1/learning/locked_protocol.json)


### 동일 스케줄에서의 1,200 및 5,000 episode 검증 비용

다섯 seed의 장기 실행 15개가 완료됐다. 총 750만 환경 상호작용과 7,425,015 optimizer 업데이트를 검증했다. 표에서 원시 비용은 해당 episode의 가중치로 평가한 비용이며 최저 비용은 해당 시점까지 관측한 검증 비용의 최솟값이다.

| 모델 | 1,200 원시 | 1,200까지 최저 | 5,000 원시 | 5,000까지 최저 |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 64.641 | 31.601 | 24.045 | 19.619 |
| Matched | 64.899 | 27.774 | 29.913 | 22.796 |
| AM | 57.156 | 27.016 | 29.003 | 20.625 |

1,200 시점까지의 최저 비용은 AM이 Mixed보다 4.584 낮았다. 5,000 시점까지의 최저 비용은 Mixed가 AM보다 1.005 낮았다. Mixed의 최저 비용은 다섯 seed에서 모두 1,200 이후에 관찰됐다. Matched seed 6과 AM seed 4의 최저 비용은 각각 400과 800이었다. 학습·검증을 포함한 실행별 경과시간은 Mixed 28.4–35.5분, Matched 32.5–39.0분, AM 40.5–45.3분이었다. AM은 같은 상호작용 및 업데이트 예산에서 거래처 복원 학습과 검증을 추가로 수행했다. [검증 곡선](../../results/rq1/learning/long_validation.png) · [학습 진단](../../results/rq1/learning/long_diagnostics.png) · [실행별 선택 시점과 시간](../../results/rq1/learning/long_runs.csv)


## 신규 최종 평가

15개의 검증 선택 체크포인트를 공통 수요 경로 100개와 파트너 조합 8개에서 평가했다. 비용은 각 seed 안에서 여덟 조합을 동일 가중으로 평균했다. 마지막 두 행은 공통 seed·조합·수요 경로에서 짝지은 AM 비용 차이다. 음수는 AM의 비용 감소를 뜻한다.

| 모델·비교 | Seed 4 | Seed 5 | Seed 6 | Seed 7 | Seed 8 | 평균 | Seed 간 SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 15.731 | 21.090 | 22.322 | 19.551 | 19.086 | **19.556** | 2.493 |
| Matched | 22.490 | 19.829 | 28.223 | 20.286 | 21.272 | **22.420** | 3.401 |
| AM | 23.082 | 23.547 | 18.751 | 17.527 | 18.907 | **20.363** | 2.752 |
| AM − Mixed | +7.351 | +2.457 | −3.571 | −2.024 | −0.179 | **+0.807** | 4.292 |
| AM − Matched | +0.591 | +3.718 | −9.472 | −2.759 | −2.366 | **−2.057** | 4.897 |

학습 seed를 단위로 계산한 95% t 구간은 AM − Mixed가 **[−4.523, +6.137]**, AM − Matched가 **[−8.138, +4.023]**이다. AM은 두 비교에서 각각 5개 중 3개 seed의 비용을 줄였다. 기존 seed 4–6만 보면 AM − Mixed 평균은 +2.079였고 추가 seed 7–8만 보면 −1.102였다. 기존 단기 실험의 Mixed 대비 평균 −1.269는 새 평가에서 재현되지 않았다. 장기 실행 내부의 검증 결과에서도 1,200부터 5,000 사이에 Mixed가 AM보다 더 큰 폭으로 최저 비용을 낮췄다. 두 실험의 직접 비교에는 epsilon schedule과 수요 split의 변화도 함께 반영된다. [두 평가의 seed·조합별 비용](../../results/rq1/main/seed_costs.csv) · [짝차이 및 신뢰구간](../../results/rq1/main/paired_costs.csv)

| 거래처 조합 | Mixed | Matched | AM | AM − Mixed | AM − Matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| BBB | 16.588 | 13.709 | 10.879 | −5.709 | −2.830 |
| BBS | 15.132 | 20.268 | 14.889 | −0.243 | −5.380 |
| BSB | 16.436 | 18.776 | 18.223 | +1.788 | −0.553 |
| BSS | 27.840 | 30.253 | 30.130 | +2.290 | −0.123 |
| SBB | 13.314 | 16.278 | 12.200 | −1.114 | −4.078 |
| SBS | 17.275 | 26.693 | 20.527 | +3.251 | −6.167 |
| SSB | 20.611 | 23.601 | 23.849 | +3.238 | +0.248 |
| SSS | 29.252 | 29.782 | 32.205 | +2.953 | +2.424 |

Distributor 유형별 탐색 집계에서 AM − Mixed는 B일 때 −0.954, S일 때 +2.567이었다. S일 때의 차이는 seed별 −6.012에서 +12.391까지 변동했다. 기존 단기 결과에서 관찰한 Distributor S 조합의 AM 평균 개선은 이번 평가에서 재현되지 않았다. 조합별 짝차이 원자료 · `logs/rq1-followup/final-analysis/`

### 발주 행동과 단계별 운영 지표

| 지표 | Mixed | Matched | AM |
| --- | ---: | ---: | ---: |
| Retailer 비용 | 9.013 | 9.428 | 8.444 |
| Warehouse 비용 | 1.696 | 4.570 | 3.423 |
| Distributor 비용 | 4.097 | 3.907 | 3.944 |
| Manufacturer 비용 | 4.750 | 4.515 | 4.552 |
| Warehouse 보유 재고 | 0.848 | 2.285 | 1.711 |
| Warehouse backlog | 7.466 | 6.445 | 5.472 |
| Warehouse 발주 분산 | 1.900 | 1.916 | 1.703 |
| Warehouse bullwhip ratio | 2.907 | 2.932 | 2.606 |

AM은 Mixed 대비 Warehouse backlog를 1.994단위, 발주 분산을 10.4% 줄였다. Warehouse 보유 재고가 늘면서 해당 단계의 비용은 1.727 증가했고, 다른 세 단계 비용의 감소 합계는 약 0.920이었다. 따라서 관찰한 운영 지표 개선은 전체 비용 감소로 이어지지 않았다. 궤적은 기존 평가와 같은 규칙으로 seed 4의 공통 경로 0을 선택했다. [BBB 궤적](../../results/rq1/operations/final_trajectory_BBB.png) · [SSS 궤적](../../results/rq1/operations/final_trajectory_SSS.png) · 전 단계 운영 지표와 발주 조정 분포 · `logs/rq1-followup/final-analysis/`

### 거래처 예측 성능

같은 장기 AM 체크포인트의 frozen 정책으로 학습·검증용 경로를 다시 rollout해 평균과 Ridge 기준선을 맞췄다. 여섯 타깃 모두에서 AM의 RMSE가 Ridge보다 낮았다. Retailer 발주량의 skill은 0.370으로 여섯 타깃 중 가장 낮았다.

| 거래처 | 타깃 | 평균 기준 RMSE | Ridge RMSE | AM RMSE | AM skill |
| --- | --- | ---: | ---: | ---: | ---: |
| Retailer | IL | 5.419 | 2.505 | 1.634 | 0.909 |
| Retailer | OO | 8.146 | 1.032 | 0.978 | 0.986 |
| Retailer | 발주량 | 1.133 | 1.036 | 0.899 | 0.370 |
| Distributor | IL | 7.290 | 3.611 | 2.491 | 0.883 |
| Distributor | OO | 6.748 | 4.164 | 3.238 | 0.770 |
| Distributor | 발주량 | 1.454 | 0.707 | 0.541 | 0.861 |

seed×조합 평균을 제거한 episode 수준 비용과 AM RMSE의 Pearson 상관은 Retailer의 IL·OO·발주량에서 +0.287, 약 0, −0.072였고 Distributor에서 +0.348, +0.175, +0.210이었다. 거래처 복원 개선과 Mixed 대비 공급망 비용 상승이 함께 관찰됐다. 관찰된 평균 차이와 상관은 이 B/S 분포와 다섯 학습 seed에 대한 결과다. 타깃·조합·seed별 MAE/RMSE 및 상관 · `logs/rq1-followup/final-analysis/`

## 실행 및 재현

새 checkout에서는 [환경 설치](../../README.md#빠른-실행) 후 `python -m zipfile -e datasets/data.zip .`로 수요를 추출하고 [초기 학습 명령](early-protocol.md#commands)을 먼저 실행한다. 기존 완료 체크포인트의 기본 위치는 `logs/rq1-complete/`다. 다른 위치에서 초기 실험을 생성했다면 두 단계에 같은 `RQ1_EARLY_ROOT`를 지정한다. 아래 명령은 새 출력을 `logs/rq1-followup/`에 생성하며 이미 완료한 rollout과 장기 학습은 재사용한다.

```bash
set -e
early_root="${RQ1_EARLY_ROOT:-logs/rq1-complete}"
followup="${RQ1_FOLLOWUP_ROOT:-logs/rq1-followup}"

python -m unittest discover -s tests
python -m beer_game.evaluation.audit "$early_root" "$followup/audit"
if [ ! -f "$followup/splits/manifest.json" ]; then
    python -m beer_game.experiments.demand "$followup/splits"
fi

for seed in 4 5 6; do
    for model in mixed matched am oracle; do
        run="$model-mixed-$seed"
        output="$followup/legacy-rollouts/$run-legacy_test.npz"
        if [ ! -f "$output" ]; then
            python -m beer_game.evaluation.trajectory "$early_root/$run" legacy_test "$output"
        fi
    done
    for split in prediction_train validation; do
        run="am-mixed-$seed"
        output="$followup/legacy-rollouts/$run-$split.npz"
        if [ ! -f "$output" ]; then
            python -m beer_game.evaluation.trajectory "$early_root/$run" "$split" "$output" \
                --split-dir "$followup/splits"
        fi
    done
done

OPENBLAS_NUM_THREADS=1 python -m beer_game.evaluation.analysis "$followup/legacy-rollouts" \
    "$followup/legacy-analysis" --split legacy_test --seeds 4 5 6
OPENBLAS_NUM_THREADS=1 python -m beer_game.experiments.campaign "$followup" all --jobs 8
python -m beer_game.evaluation.report "$followup" "$followup/results"
python -m scripts.check_rq1_results "$followup/results"
```

단위 테스트 7개가 통과했다. 3-episode AM smoke run은 학습 진단 로거를 켜고 끈 경우의 best 체크포인트 텐서와 검증 CSV가 완전히 일치했다. 기존 AM의 세 seed에서 저장된 복원 오차 집계도 재현했다. 신규 평가 12,000건의 경로 배열 및 보고 비용과 15개의 best/last 체크포인트 업데이트 수를 독립적으로 대조했다.

개별 실행의 `config.json`에는 simulator 설정, 학습 명령, commit, Python/패키지 버전, split manifest가 들어간다. `summary.json`은 실제 상호작용과 업데이트 수, 선택 및 마지막 episode, 실행 시간을 저장한다. `best`와 `last`에 각각 검증 선택 및 최종 가중치를 저장한다. `diagnostics.csv`는 100 episodes마다 TD loss와 정규화된 reconstruction loss, epsilon, 평균 학습률, 누적 경과시간을 기록한다. `validation.csv`는 매 200 episodes의 조합·경로별 비용을 저장하며 `validation_reconstruction.csv`에는 조합·경로·거래처별 세 타깃의 MAE 및 MSE가 실린다. RMSE는 MSE를 집계한 뒤 제곱근을 취한다.

`*.npz`에서 episode 축의 `combination`과 `path_id`, 파일 단위의 `model`, `seed`, `checkpoint_episode`, `split`이 평가 키다. 배열의 두 번째 축은 0부터 시작하는 period다. `history`는 의사결정 직전의 10×5 Warehouse 이력이며 `q_values`는 다섯 Q값이다. 값은 음의 보상을 최대화하는 코드에서 쓰는 점수다. `action_index`, `adjustment`, `order`는 각각 선택 인덱스, 조정량, 비음수 제약을 적용한 실제 발주량이다. `pre_il`, `pre_oo`는 발주 전, `closing_il` 및 `cost`는 기말 기준이다. `arrival_order`, `receipt`, `shipment`는 각각 당기 도착 주문, 당기 실제 입고, 당기에 하류 또는 소비자에게 출하한 물량이다. 단계별 배열의 순서는 Retailer, Warehouse, Distributor, Manufacturer다. AM `target` 및 `prediction`의 축은 Retailer·Distributor와 IL·OO·발주량이며, `embedding`은 거래처별 8차원이다. Oracle의 상대 채널은 모델 내부에서 유지하고 trajectory의 `history`에는 공통 5개 로컬 채널을 기록한다.
