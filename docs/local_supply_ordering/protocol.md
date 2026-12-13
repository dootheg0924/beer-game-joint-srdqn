# Local Supply Joint 발주 정책과 행동 비용

Mixed, Matched, Joint, Detached의 Warehouse 10×5 로컬 입력과 기존 Beer Game 설정을 유지한다. 기존 가중치와 원자료는 읽기 전용으로 사용한다. [기존 체크포인트 선택](../local_supply_auxiliary/protocol.md) · [기존 운영 결과](../supply_when_where/results.md)

## B · 동일 개시 상태의 발주 정책

- Smoke와 본 평가 모두 기존 seed 4–8의 검증 선택 체크포인트를 사용한다. Smoke는 기존 validation 첫 경로, 시점 44, 8 draws를 쓰며 본 평가 집계에서 제외한다. Seed마다 Matched와 Joint를 수집 정책으로 균등 교차하고, 각각 동일한 32개 경로(신규 독립 수요 패널 ID 0–31)와 8개 거래처 조합에서 0-index 기간 12, 44, 76에 snapshot을 저장한다. 4개 모델이 모두 같은 로컬 history에서 greedy 조정량을 계산한다. Q값은 학습 보상 단위이며 각 모델의 greedy 선택에 사용한다.
- 기존 diagnostics와 follow-up의 snapshot/분기 구현은 재사용한다. 해당 원자료의 behavior와 continuation은 별도 RQ1 체크포인트다. 최초 diagnostics 비용 표는 종료가 고정된 가변 rollout 길이와 64 draws, follow-up의 고정 길이 표는 Distributor 비교를 위한 별도 benchmark다. 이번 네 모델의 체크포인트와 균형 상태 분포를 위해 새 snapshot과 비용 표를 만든다. 전환 실험의 static trace에서 history는 재구성 가능하지만 모든 선정 기간의 pending AO·AS를 바로 복원할 수는 없다.
- Snapshot은 당기 발주와 입고 반영 전이다. Net inventory는 IL, on-hand 및 backlog는 각각 IL의 양·음 부분이다. Opening inventory position은 IL + OO다. Warehouse가 이미 관측한 당기 주문 AO를 차감한 의사결정 기준 IL + OO − AO도 저장한다. Warehouse 실제 발주는 max(0, AO + adjustment)이며 고정 규칙의 상한과 별개다. 직전 4기간 actual receipt, 전체 로컬 이력, 모든 단계의 IL/OO 및 pending 주문·입고, factual 거래처와 demand path ID를 저장한다.
- IP 기준 구간은 ≤−1, 0–3, 4–7, 8–11, ≥12다. On-hand는 0, 1–3, 4–7, ≥8, backlog/OO/AO도 고정 구간으로 비교한다. AO 층별 IP 곡선과 raw 평균을 함께 제공한다. Disagreement는 조정량 및 실제 발주량을 따로 집계한다.
- 공급 맥락은 C의 primary snapshot에서 공통 조정량 0과 Mixed continuation으로 별도 128 draw를 실행해 추정한다. 공급용 seed는 `2026121303`에서 파생한다. 비용 draw와 공급 구간을 정의하는 draw가 겹치면 MC 변동이 조건부 비용 대비에 들어갈 수 있어, 비용·발주 집계의 수치를 열기 전에 이 분리를 추가했다. 공급 추정에는 마지막 target이 포함되는 t+8까지만 계산한다. Near는 t+1…t+4, far는 t+5…t+8이다. 같은 IP 안에서 공급을 0–<2, 2–<4, 4–<6, ≥6으로 층화한다. 공통 snapshot 지지 영역을 사용한다. Heatmap에는 행 수와 seed 기반 95% 구간을 제공하며 30행 미만이거나 4개 seed 미만인 셀은 가린다. 추가 supply-response 대비는 seed 내 IP×AO 층에서 기대 공급 4 미만과 4 이상의 차이를 내고 양쪽 5행 이상인 층을 동일 가중한다. 공급 맥락은 고정 continuation에 조건부이고 정책에 추가로 입력하지 않는다.

## C · 유한 기간 행동 비용

- Primary는 B의 동일 snapshot 중 경로 ID 0–7, sensitivity는 사전에 고른 같은 집단의 ID 0–1을 사용한다. 동일 원점에서 모든 실제 고유 발주량을 분기하고 factual 파트너 조합을 유지한다. 현재에만 강제 조정량 −2, −1, 0, +1, +2를 적용한 뒤 primary는 같은 seed의 frozen Mixed, sensitivity는 같은 seed의 Joint를 공통 실행한다. Sensitivity 표에는 동일 부분집합의 Mixed 결과도 포함한다.
- 기간 t부터 t+23까지 네 단계 물리 비용을 합산한다. 첫 기간 현재 수요는 factual 값으로 고정하고 이후 iid Uniform {0,1,2}를 새로 뽑는다. 모든 후보, 수집 정책, 파트너 조합, continuation, training seed에 경로 ID·시점·draw를 키로 같은 외생 수요와 리드타임 난수를 공유한다. 선택 128회와 평가 128회의 RNG seed namespace를 분리한다. 리드타임은 원래 설정에서 고정이다.
- 실제 발주량으로 정렬하고 중복의 첫 조정량을 대표로 쓴다. 선택 draw 평균이 최소인 실제 발주량을 reference로 선택하고 동률이면 작은 발주량을 고른다. 평가 draw에서 평균 선택 비용, reference 대비 regret(음수 허용), Joint−각 비교군의 짝차이와 실제 발주량 불일치 조건의 짝차이를 계산한다. 선택 및 평가 모두 paired draws를 유지한다. Reference는 해당 조건의 유한 기간 후보 최적값 추정치다.
- IP, on-hand, OO, near/far, Distributor B/S 및 시점으로 조건부 집계한다. 대표 비용 곡선은 seed 4, 기간 44에서 실제 Joint/Matched 발주량이 다른 첫 snapshot을 사용한다. 비용으로 대표 상태를 고르지 않는다.
- B/C 구간은 먼저 seed 안의 snapshot을 평균한 뒤 독립 학습 seed에 대해 paired Student t 95% 구간을 사용한다. 상태와 MC 표본은 학습 반복으로 세지 않는다. 이 구간은 채택한 수요 패널·수집 정책·MC 예산에 조건부다. 조건 비교는 탐색적이다.

## 확정 범위와 검증

사용자 요청에 따라 D는 실행 범위에서 제외했다. 학습을 시작한 run은 없다. 신규 수요 패널은 RNG seed `2026121301`로 고정한 256×100 iid 경로이며 B/C는 사전 지정한 앞부분을 사용한다. Bundled 학습·테스트, 이전 RQ1, 진단·후속 warm, Local Supply 및 Switching 경로와 중복을 검사한다.

기존 최종 비용과 검증 선택·가중치 해시, scalar/batch의 history·행동·비용, snapshot 복원, clipping, CRN 및 draw 독립성, 수요 분리를 확인한다. 실행과 원자료 위치는 결과 문서에 연결한다.
