# Phase 2 환경 감사

[연구 명세 및 v1 기록](https://app.notion.com/p/43ba4c67b058805397a4e27eff57a27c) · [Oroojlooyjadid et al. §3–4 및 부록 B·J](https://arxiv.org/html/1708.05924) · [공식 SRDQN 코드 ca2bb90](https://github.com/OptMLGroup/DeepBeerInventory-RL/tree/ca2bb90a5ee3a45fa89cfadf56354369a62bf5a8) · [Hu et al. §3, §5 및 Tables 3–6](https://doi.org/10.1016/j.tre.2025.104367)

| 항목 | v1 및 공개 구현의 동작 | Phase 2 결정 |
| --- | --- | --- |
| 기간 내 순서 | Retailer의 외생 수요와 상류에 도착한 주문을 적용한 후 발주한다. 당기 입고 뒤 backlog를 포함해 가능한 만큼 출하한다. 기말 순재고와 비용을 계산한다. | 스칼라 `handelAction`, `next`, `getReward`를 그대로 호출한다. Hu §3의 수량 보존식을 단계별로 검사한다. |
| 순재고와 OO | `IL[t+1] = IL[t] + AS[t] − AO[t]`, `OO[t+1] = OO[t] + q[t] − AS[t]`. OO는 미도착 배송, 상류에 아직 미도착한 발주 및 상류 미출하 잔량의 합이다. | 단계별 원비용은 기말 on-hand×holding + backlog×shortage다. 초기 순재고가 음수면 backlog이며 네 기본 케이스의 초기 backlog는 0이다. |
| 관측 | v1 Warehouse는 발주 직전 `[backlog, on-hand, OO, AS[t−1], AO[t]]` 10행이다. 처음에는 같은 첫 관측으로 history를 채운다. 원 논문 Basic은 AS[t]를 제공하며 §4.2와 Hu는 발주 후 당기 입고를 처리한다. | 직전 입고 관측을 기본으로 두고 Basic AS[t]를 별도 옵션으로 제공한다. Phase 2 Retailer의 지역 관측에는 발주 전에 당기 외생 AO를 넣는다. 기존 Retailer 입력은 외생 주문을 발주 처리 중 주입하므로 `nextObservation`과 시점 차이가 있다. |
| 정보·운송 지연 | 내부 이웃은 주문 2, 수령자 기준 배송 2다. Manufacturer는 무제한 외부 공급자에 주문한다. 공개 README가 §4.2의 제조사 지연 2+1을 CLI에서 1+2로 배분한다. | 원 논문 및 Hu Table 3의 2+1을 등록하고, 스칼라 설정이 공개 CLI와 동일한 총 3기간 입고 지연을 만든다는 것을 검증했다. Basic은 총 4기간이다. |
| 초기조건 | v1과 공식 Basic 기본값은 재고와 큐 0이다. 공식 §4.2 실행 예시는 Normal 10/10/10, Uniform·Classic 12/4/4다. 값 순서는 초기 순재고, 초기 도착 주문, 초기 입고다. Hu의 정확한 초기값은 확인할 수 없었다. | 공개 CLI 가정을 채택한다. 유효 지연 길이만큼 큐 슬롯을 채운다. 초기 재고·큐를 모두 0으로 바꾼 민감도는 별도로 계산했다. |
| Base-stock | 주문량은 `max(0, S − (IL + OO − AO))`를 고정 정책 grid에서 선택한다. 기존 Classic 분기에서 `use_initial_BS`의 bool 값과 숫자 4를 비교한다. 기본 `f_init`과 `f`는 같은 목표다. | 네 case에서 문헌의 목표를 명시적으로 등록한다. Classic은 같은 목표 벡터를 두 legacy 필드에 설정한다. Uniform과 Classic의 목표는 논문에 설명된 heuristic과 근사값이다. |
| Sterman·Random | Sterman은 AO에 재고·OO 오차 항을 더해 반올림하고 0과 정책 grid 상한 사이로 제한한다. v1은 Uniform의 exclusive upper bound를 평균 계산에 사용한다. Random은 학습 action grid에서 균등 추출한다. | Phase 2에서 이산 Uniform의 실제 평균 1 또는 4를 Appendix B에 따라 적용한다. Normal은 10, Classic은 공개 코드의 목표 IL=8, OO=6×총리드타임을 유지한다. 계수 −.5와 −.2를 사용한다. Random의 추출을 전용 trace로 재현한다. |
| 발주 행동 | `d+x`의 d는 학습 단계에 들어온 당기 주문이고, 발주량은 `max(0,d+x)`다. legacy `fixedAction`은 스크립트 정책의 one-hot index도 학습 grid로 해석한다. | direct 모드에서 RL과 Random만 q=0…20을 선택한다. BS/Sterman은 자체 발주량을 유지한다. 이 모드에서 학습 결과를 Hu의 네 agent 공동 학습 결과와 직접 비교하는 데에는 역할 차이가 남는다. |
| 보상과 평가 | 매 기간 reward는 `−cost/200`이며, 누적값은 `0.99 * cumulative_reward + reward`다. 종료 시 `distTotReward`는 다른 단계 누적 보상을 기반으로 replay reward를 보정한다. 공개 `playGame`은 `curTime <= T`까지 실행하고 부호를 바꾼 누적 보상을 반환한다. | 모델 학습의 보상 처리와 v1 optimizer를 유지한다. 평가에서는 정확히 100기간 동안 비용을 합산해 기간 수로 나눈다. 마지막 기간 이후 입고에는 terminal 비용을 따로 더하지 않는다. |
| Scalar·batch | v1 배치는 Warehouse 및 Uniform 조합 가정으로 범위를 제한한다. | 새 배치는 고정 지연의 물리량을 벡터화한다. 모든 focal role에서 같은 action index나 Random trace를 사용할 때 스칼라와 발주, AO, AS, 출하, IL, OO, 비용 및 전후 관측을 기간별로 비교한다. |
| Auxiliary | 시점 t의 replay는 즉시 쓰고, 이후 실제 AS가 `nextObservation[3]`으로 관측될 때 near `t+1…t+4`, far `t+5…t+8` 누적 입고를 채운다. | 기존 target, mask, normalizer, 경사 경로와 λ를 유지한다. 종료 직전 4/8개 표본은 해당 head를 마스킹한다. 마지막 관측까지 사용하고 episode가 끝나면 backfill 상태를 비운다. AS[t] variant는 Track A에서 실행한다. |

## 문헌 비교에서 남은 사항

- 공개 SRDQN의 비학습 스칼라 전이에는 네 케이스에서 동일한 수요 및 정책을 적용했다. 100기간 단위로 동일한 큐, 재고, 발주, 입고 및 비용을 얻었다. 공개 `playGame` 전체를 실행하면 101기간이 되는 차이를 따로 측정했다. [기간별 비교 결과](../../results/phase2/upstream_parity.json)
- 공식 SRDQN 데이터 번들의 생성기는 Normal을 최근접 정수로 반올림한다. 새 데이터 생성 시 음수 수요를 0으로 제한한다. Hu는 각 시점의 수요가 정수라고 명시했으나 반올림 및 음수 처리 규칙은 제공하지 않는다. [공식 데이터와 실행 방식](https://github.com/OptMLGroup/DeepBeerInventory-RL/tree/ca2bb90a5ee3a45fa89cfadf56354369a62bf5a8#unzip-the-data) · [Hu §5](https://doi.org/10.1016/j.tre.2025.104367)
- Hu 원문 Eq. (3)은 네 단계의 물리 비용 합으로 목적을 정의하고 Table 6 주변에서 게임당 총비용을 설명한다. 공개 SRDQN의 할인·스케일링 반환값은 Table 6과 수치상 가깝다. Hu의 평가 코드, 초기 상태, 실제 demand trace 및 집계 구현을 확보하지 못해 표의 산식을 확정할 수 없다. 논문은 요청 시 데이터 제공을 명시한다. [Hu Table 6 및 Data availability](https://doi.org/10.1016/j.tre.2025.104367)

[설정 및 실행 명령](protocol.md) · [비용 비교와 smoke 결과](results.md)
