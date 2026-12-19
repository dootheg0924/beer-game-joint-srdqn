# 기존 공급 보조 모델 감사

Warehouse의 발주 시점 t 이전 입력은 10기간의 `[backlog, on_hand, OO, AS[t−1], AO[t]]`를 펼친 50차원이다. 원 모델은 50→32→16 ReLU encoder, 16→16→2 decoder와 history·latent 연결 뒤 180→130→61 Q 층을 사용한다. TD 학습과 shaped reward, Adam 스케줄, λ=.1을 유지한다.

입고량 정의는 `s_j = AS[t+j]`이다. 물리 입고 AS[u]는 u의 action 이후 발생하고 `nextObservation_u[3]`에서 확인된다. 마지막 period의 입고는 terminal next observation으로도 기록한다. 창 [a,b]의 정답은 `sum(s_a…s_b)`이고, t+b 종료에서만 t의 replay를 채운다. b에 도달하기 전 episode가 끝나거나 ring slot이 덮어써졌으면 창을 마스킹한다. 학습 초기에 warmup replay의 유효 값에서 head별 평균·표준편차를 고정한다. 상수 또는 비어 있는 표준편차는 1이다. head별 유효 표본 MSE를 평균하며, 한 minibatch에서 유효 표본이 없는 head의 항은 0이다. 이 집계는 legacy NearFar와 동일하다.

Basic 및 Normal의 Warehouse 주문은 Distributor에 t+2에 도착한다. 상품이 가용하면 이 주문으로 인해 Warehouse의 t+4 입고부터 달라질 수 있다. 이미 잡힌 입고와 당기 업스트림 상태에 따라 실현 효과는 더 늦거나 관찰되지 않을 수 있다. Near [1,4]도 자신의 현재 행동이 영향을 줄 수 있는 경계를 포함한다. Far [5,8]는 후속 Warehouse 및 파트너 행동에도 의존한다.

| 타깃 | 창 [시작, 끝] |
| --- | --- |
| Near | [1,4] |
| Far | [5,8] |
| Total | [1,8] |
| NearFar | [1,4], [5,8] |
| Window4 | [1,2], [3,4], [5,6], [7,8] |
| Step8 | [1,1]부터 [8,8] |
| Cumulative8 | [1,1]부터 [1,8] |

Matched에서는 TD 경사만 encoder에 도달한다. Detached의 Q 경로에서는 latent 연결을 유지하고 그 경사를 차단해 공급 decoder의 경사만 encoder에 도달한다. Joint의 encoder는 두 손실에서 모두 경사를 받는다. DQN 복제 encoder는 target network와 함께 복사된다. 미래 입고는 학습용 decoder label이며 frozen Q와 encoder는 history만 읽는다. 모든 타깃은 해당 궤적의 실현 입고를 설명한다. [v1 프로토콜](../local_supply_auxiliary/protocol.md) · [물류 규칙](../phase2/audit.md) · [기존 공급량과 정책 전환 분석](../supply_when_where/results.md)
