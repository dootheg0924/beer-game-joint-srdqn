# Phase 2 검증 및 실험 결과

## All-BS reference

네 단계의 기간당 물리 비용 합을 집계했다. Basic, Normal, Uniform은 신규 reference 경로 각각 100개를 사용했다. Classic은 결정론적 경로 한 개를 사용했다. `Cold`는 초기 재고와 큐를 모두 0으로 설정한 민감도이며, `21–100`은 기본 초기조건에서 첫 20기간을 제외한 평균이다. [단계별 비용과 경로 표준편차](../../results/phase2/all_bs.json)

| Case | Phase 2 | Cold | 21–100 | Hu All-BS | 차이 | Hu SRDQN | Hu MADRL 평균 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic | 6.536 | 6.536 | 5.076 | 1.99 | +4.546 | 2.00 | 2.05 |
| Normal | 14.235 | 88.208 | 13.484 | 4.22 | +10.015 | 4.50 | 4.63 |
| Uniform | 13.112 | 19.407 | 11.809 | 3.94 | +9.172 | 4.27 | 3.39 |
| Classic | 1.800 | 12.920 | 0.000 | 0.34 | +1.460 | 0.58 | 0.35 |

Basic의 AS[t] 공개 여부와 Uniform direct는 All-BS 물리 비용을 바꾸지 않았다. Normal과 Classic에서는 초기화의 영향이 컸다. Classic은 기본 초기조건에서 첫 20기간 안에 정상 상태에 도달해 이후 비용이 0이었다. 100기간 전체와 warm-up 제외 결과가 크게 달라지는 사례다.

### Hu Table 6 비용의 집계 민감도

공식 SRDQN 번들의 테스트 경로 앞 100개를 사용했다. Classic은 같은 경로 한 개를 평가했다. 공개 구현은 매 기간 비용에 1/200을 곱하고 할인율 0.99로 누적해 반환한다. 기본 `Ttest=100`에서 공개 구현은 101기간을 진행한다. [공개 코드와 번들 재실행 결과](../../results/phase2/upstream_parity.json)

| Case | 물리 비용 합 / 100 | 단계 평균 / 100 | 기존 할인·스케일 반환값, 100기간 | 공식 반환값, 101기간 | Hu All-BS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basic | 6.831 | 1.708 | 2.007 | 2.011 | 1.99 |
| Normal | 13.096 | 3.274 | 4.063 | 4.081 | 4.22 |
| Uniform | 13.052 | 3.263 | 3.989 | 4.002 | 3.94 |
| Classic | 1.800 | 0.450 | 0.347 | 0.343 | 0.34 |

할인·스케일을 포함한 101기간 공개 반환값은 네 케이스 모두 Hu 수치와의 절대 차이가 0.14 미만이었다. Classic의 0.34345는 두 자리로 반올림하면 0.34다. 이 근접성은 비용 정의를 우선 확인할 근거다. 실제 Hu 코드와 평가 경로가 있어야 정확한 집계 규칙을 확인할 수 있다. Phase 2의 기본 출력은 물리 공급망 비용이다. [Hu Table 6](https://doi.org/10.1016/j.tre.2025.104367)

## 검증 범위

| 항목 | 실행 결과 |
| --- | --- |
| 스칼라 보존식과 입력 | 6개 설정 × All-BS/고정 발주 × 22기간에서 발주·배송 큐, IL, OO, 기말 비용과 직전/당기 입고 관측 일치 |
| 공개 SRDQN 스칼라 대조 | 네 primary 케이스 × All-BS/고정 행동 × 100기간, 800개 공급망 전이 일치. 원비용 차이 최대 2.85×10⁻¹⁴ |
| Phase 2 스칼라·배치 대조 | 6개 설정 × 4 focal role × 3 B/S/R lane × 24기간, 1,728개 공급망 전이 및 전후 관측 일치 |
| 수요와 보조 목표 | 새 디렉터리에서 4개 케이스의 20개 분할 체크섬과 등록 환경 재현. Classic 예외 및 실제 입고 기반 near/far와 종료 mask 검증 |
| v1 회귀 | 기존 27개와 신규 4개 unittest 통과. v1의 20개 실행에서 저장된 40개 optimizer 스텝과 대표 스칼라 비용 160건 재검증. RQ1 공개 조합별 비용 216개 및 짝비교 4개 검증. 기존 CPU 학습·복원 smoke에서 237회 업데이트 및 독립 수요 2개 평가 |
| 역할 확장 | Track A Retailer의 Basic + RRR로 50 episode 학습, warmup 완료 및 validation checkpoint 저장 |

[검증 수치](../../results/phase2/verification.json) · [새 수요 manifest](../../results/phase2/datasets.json)

## 학습 및 평가 smoke

각 실행은 seed 4, 8 episode × 16기간, 학습 상호작용 128회와 TD 업데이트 97회다. 검증 이후 저장한 checkpoint를 복원해 별도 smoke 경로에서 기간당 원비용을 계산했다. Classic은 조건당 경로 한 개다. 아래 수치는 16기간의 동작 확인용이다.

| Case | Mixed | Matched | Detached | Joint |
| --- | ---: | ---: | ---: | ---: |
| Basic | 19.250 | 19.617 | 19.539 | 19.539 |
| Normal | 19.430 | 21.124 | 20.507 | 21.041 |
| Uniform | 22.589 | 24.208 | 24.810 | 23.388 |
| Classic | 15.961 | 20.625 | 24.426 | 24.426 |

Track B 16개 실행의 평가 episode는 총 416건이며 대표 스칼라 대조 128건이 일치했다. 기존 receipt backfill을 쓰는 Joint와 Detached의 평가 mask는 16기간당 near 12개, far 8개였다. Track A는 6개 설정에서 각각 BBB/SSS/RRR을 완료했다. 18개 실행의 평가 episode 63건과 대표 스칼라 대조 18건을 확인했다. [Track B 원자료](../../results/phase2/auxiliary_smoke.json) · [Track A 원자료](../../results/phase2/literature_smoke.json)

## Basic BBB pilot

두 seed 4 모델을 같은 순서의 훈련 수요에서 각 200 episode × 100기간 학습했다. 두 모델 모두 15,001회 TD 업데이트를 수행했다. 최종 checkpoint를 같은 새 64개 BBB validation 경로에서 평가한 기간당 비용은 BBB 전용 117.316, mixed 파트너 학습 77.704였다. v1 Mixed의 BBB 13.26 ± 4.53은 5,000 episode, 다섯 학습 seed 및 기존 final 분할에서 나온 비교 자료다. 이 짧은 pilot은 학습 및 평가 연결과 초기 비용 규모를 보여준다. 파트너 학습 조건의 성능 차이는 추가 예산과 seed로 확인해야 한다. [Pilot 원자료](../../results/phase2/basic_bbb_pilot.json) · [v1 조합별 결과](../../results/local_supply_auxiliary/final_combinations.csv)

## Acceptance와 후속 연구

- 스칼라 환경, 비용 보존, 독립 분할, 배치 parity, 체크포인트 회귀 및 네 primary 케이스 학습·평가 smoke를 완료했다. Phase 2의 최종 평가 경로는 정책 평가에 사용하지 않았다.
- 외부 결과의 직접 재현에는 Hu의 초기 재고 및 파이프라인, 실제 수요·seed, 집계 방식과 SRDQN focal role 확인이 남았다. 비용 수치와 맞추기 위한 환경 변경은 적용하지 않았다.
- 다음 Phase에서 동일한 물리 비용과 schedule을 사용해 학습이 안정화되는 예산을 확인하고, 그 예산을 고정한 뒤 auxiliary target ablation을 실행할 수 있다. Hu 수치와의 직접 비교는 외부 비용 정의가 확인된 조건을 기준으로 한다.

[실행 명령 및 케이스 계약](protocol.md) · [논문과 코드 감사](audit.md)
