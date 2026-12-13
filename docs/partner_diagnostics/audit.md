# Beer Game 시뮬레이터 감사

실험은 RQ1의 4단계 Warehouse 설정을 사용한다. 단계 인덱스는 Retailer 0, Warehouse 1, Distributor 2, Manufacturer 3이다. 논문의 로컬 관측과 종료 후 학습 피드백은 이 실험의 정보 경계를 정하는 데 참고했다. [논문 §3.1 및 Algorithm 1](https://arxiv.org/html/1708.05924#S3.SS1) · [RQ1의 구현 차이](../rq1/reproduction.md)

## 한 기간의 사건 순서

1. `resetGame`은 시작 재고 및 주문·배송 큐를 초기화하고, 자기 입고 큐와 상류 주문 큐의 합으로 OO를 계산한다. RQ1 초기값은 모두 0이다. 평가 horizon은 고정 100기간이다.
2. `handelAction`은 외생 수요를 Retailer의 `AO[t]`에 더한다. Retailer → Warehouse → Distributor → Manufacturer 순으로, 단계별로 발주하고 자신의 OO를 늘린다. 이어서 발주량을 상류 `AO[t + order_lead]`에 기록한다. 정보 리드타임은 `[2,2,2,0]`이며 Manufacturer는 외부 공급자로 발주한다.
3. `next`는 Manufacturer 발주량을 자기 미래 입고 큐에 먼저 기록한다. 이후 Manufacturer → Distributor → Warehouse → Retailer 순으로 입고, 출하, 순재고와 비용을 처리한다. 물류 리드타임은 수령자 기준 `[2,2,2,4]`이다. Distributor의 기간 t 출하는 Warehouse의 기간 t+2 입고가 된다.
4. 단계별 기말 상태는 `IL′ = IL + AS[t] − AO[t]`, `OO′ = OO + q[t] − AS[t]`이다. 출하량은 `min(max(IL,0)+AS[t], max(−IL,0)+AO[t])`이다. 잔여 OO는 자기 미도착 배송, 상류 미도착 주문과 상류 backlog의 합이다. Manufacturer의 OO는 외부 공급자 입고 큐의 합이다.
5. `getReward`는 기말 `2·max(IL′,0) + cp·max(−IL′,0)`를 계산한다. `cp=[2,0,0,0]`이다. `episode_cost`는 이 원비용을 단계별로 누적한다. `playGame` 반환값은 200으로 스케일한 할인 보상에서 부호를 바꾼 값이다. 진단은 기간별 원비용을 합산하며 마지막 기간 이후에 도착할 주문·물량에 별도 terminal 비용을 붙이지 않는다. [게임 순서와 비용](../../beer_game/simulator/game.py) · [상태 갱신](../../beer_game/simulator/agent.py) · [기존 보존식 테스트](../../tests/test_episode.py)

## Warehouse의 의사결정 정보

| 입력 | 의사결정 시점의 정의 |
| --- | --- |
| backlog | 발주 전 순재고 IL의 음수 부분 |
| on_hand | 발주 전 순재고 IL의 양수 부분 |
| OO | Warehouse가 이미 발주했고 아직 수령하지 못한 물량 |
| AS[t−1] | 직전 기간에 실제 입고한 물량. t=0에서는 0 |
| AO[t] | 2기간 전에 Retailer가 발주해 당기에 Warehouse에 도착한 주문 |

`IL`과 `OO`에는 기간 t의 입고나 신규 발주가 아직 반영되지 않는다. 네트워크 초기 history는 최초 관측을 10회 반복한다. 이후 매 기간 말에 다음 발주용 관측을 추가한다. `AS[t]`, 미래 큐, 상대 IL·OO·실제 발주·정책 및 외생 고객 수요는 진단 분류기의 feature 범위 밖이다. `AO[t]`는 이미 Warehouse에 도착한 메시지이므로 로컬 관측이다. [로컬 관측과 action 변환](../../beer_game/simulator/agent.py) · [SRDQN history](../../beer_game/models/srdqn.py) · [기존 trajectory 수집](../../beer_game/evaluation/trajectory.py)

- Warehouse SRDQN은 `[-2,-1,0,1,2]` 중 조정량 x를 골라 `q=max(0,AO[t]+x)`를 발주한다. 상한은 없다. 0 근처에서 여러 x가 하나의 실제 발주량으로 합쳐진다.
- Base-stock은 `max(0,f−(IL+OO−AO[t]))`를 고정 정책 발주 격자에 맞춘다. 기본 목표 `f=[8,8,0,0]`이다.
- Sterman은 `max(0,round(AO[t]−0.5(IL−a)−0.2(OO−b)))`를 같은 격자에 맞춘다. RQ1의 `a=1.5`, `b=6`은 코드에서 수요 경계와 실제 리드타임으로 계산한 값이다. 격자는 0부터 60까지의 정수이고, 공식이 격자를 넘으면 끝점으로 제한된다. [파생 설정](../../beer_game/simulator/config.py) · [고정 정책 발주 구현](../../beer_game/simulator/game.py)

## Counterfactual 시작 시점과 난수

기간 t의 공통 상태는 고객 수요 주입과 Retailer 발주 직전의 opening state다. 기간 t의 고객 수요는 원래 rollout 값으로 모든 분기에 고정한다. Retailer를 교체할 경우 기간 t 발주부터 새 규칙을 실행한다. 이미 Warehouse에 도착한 `AO[t]`와 Warehouse의 t 시점 history는 그대로 유지된다. Distributor 역시 자기 t 발주부터 변경된다. 기존 주문과 입고 큐를 지우거나 다시 만들면 Warehouse의 관측과 향후 물류가 달라지므로 큐 전체를 상태에 포함한다. 강제 action은 정상 Warehouse 발주 슬롯에 들어간다. 기존 policy 아래 도달한 물리 상태가 개입 후 policy 아래에서 흔하다는 가정은 두지 않는다.

시뮬레이터는 수요 배열을 외부에서 받는다. RQ1 held-out 생성기는 `numpy.random.default_rng(seed).integers(0,3)`를 사용한다. 시뮬레이터의 `random.Random(config.seed)`는 학습 horizon과 리드타임에 쓰인다. 한 기간에 네 개 주문 리드타임과 네 개 배송 리드타임 호출이 정책과 무관하게 같은 순서로 실행된다. RQ1 리드타임은 각 범위의 최솟값과 최댓값이 같으므로 동일한 고정 이벤트 표로 표현할 수 있다. Counterfactual에서는 현재까지의 수요와 상태를 고정하고 t+1부터 독립적으로 생성한 외생 수요를 같은 replication의 모든 정책·행동·continuation 조건에 공유한다. [RQ1 수요 생성](../../beer_game/experiments/demand.py) · [게임 RNG](../../beer_game/simulator/game.py)

## 체크포인트 확인

`logs/rq1-followup/long/mixed-mixed-4/`에 Mixed SRDQN seed 4의 로컬 `best`가 있다. 5,000 episode 실행에서 기존 검증 최솟값으로 선택된 시점은 3,400 episode다. 기존 `evaluation.trajectory`와 같은 방식으로 임시 경로에 Warehouse 모델을 만들고 TensorFlow `saver.restore`로 가중치를 복원한다. greedy action은 기존 Q 그래프에 10×5 이력을 넣고 최댓값의 첫 인덱스를 고른다. [기존 복원 코드](../../beer_game/evaluation/trajectory.py) · [장기 실행 요약](../../results/rq1/learning/long_runs.csv)

## 작업 단위

1. 시뮬레이터 감사와 개입 시점 확정.
2. 공통 rollout·snapshot과 기존 시뮬레이터 대비 검증.
3. Experiment A의 분기·집계와 Experiment B의 분할·분류기.
4. Smoke 재현, 전체 실행, 원자료 검증 및 기술 보고서.
