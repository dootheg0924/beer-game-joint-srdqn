# (SR)²DQN Phase 2 벤치마크

1. Reference Benchmark v1의 스칼라 환경, 모델, 체크포인트, 분할 및 결과를 고정한다. 원 논문과 공개 구현을 대조하고 새 케이스의 환경 가정을 기록한다.
2. 케이스 레지스트리를 구현하고 고정 주문 및 All-BS 궤적으로 스칼라 환경의 상태, 비용, 관측과 리드타임을 검증한다. 공급망 기간당 원비용을 외부 결과와 비교하고 초기조건 민감도를 기록한다.
3. 각 케이스의 수요 데이터와 manifest를 생성하고 배치 환경을 스칼라 궤적과 대조한다. 일치 검증 후 동종 파트너 Track A와 혼합 파트너 Track B를 공통 환경에서 실행한다.
4. v1 체크포인트를 읽기 전용으로 재평가하고 네 케이스의 16개 Track B 학습·평가 smoke 및 Basic BBB pilot을 실행한다. 실험 결과와 미해결 사항을 이 디렉터리와 Notion 연구 페이지에 기록한다.

## 환경 및 평가 계약

| 케이스 | 수요 | 학습 행동 | 보유 비용 | 결품 비용 | BS 목표 | 초기 순재고 / 발주 큐 / 입고 큐 |
| --- | --- | --- | --- | --- | --- | --- |
| basic | 이산 U[0,2] | d+x, x=−2…2 | 2,2,2,2 | 2,0,0,0 | 8,8,0,0 | 0 / 0 / 0 |
| normal | N(10,2²), 반올림 후 0 하한 | d+x, x=−5…5 | 1,.75,.5,.25 | 10,0,0,0 | 48,43,41,30 | 10 / 10 / 10 |
| uniform | 이산 U[0,8] | d+x, x=−8…8 | .5,.5,.5,.5 | 1,1,1,1 | 19,20,20,14 | 12 / 4 / 4 |
| classic | 4기간 동안 4, 이후 8 | d+x, x=−8…8 | .5,.5,.5,.5 | 1,1,1,1 | 32,32,32,24 | 12 / 4 / 4 |
| uniform_direct | uniform과 동일 | 정수 q=0…20 | .5,.5,.5,.5 | 1,1,1,1 | 19,20,20,14 | 12 / 4 / 4 |

배열 순서는 Retailer, Warehouse, Distributor, Manufacturer다. 초기값은 각 단계와 초기 큐의 각 슬롯에 적용된다. 정보 지연 [2,2,2,2]와 배송 지연 [2,2,2,2] (Basic) 또는 [2,2,2,1] (그 외)을 스칼라 엔진의 [2,2,2,0] 및 [2,2,2,4] 또는 [2,2,2,3]으로 변환한다. [Oroojlooyjadid §4](https://arxiv.org/html/1708.05924#S4) · [Hu §3 및 Tables 3–4](https://doi.org/10.1016/j.tre.2025.104367) · [공식 실행 예시](https://github.com/OptMLGroup/DeepBeerInventory-RL/tree/ca2bb90a5ee3a45fa89cfadf56354369a62bf5a8#train-the-literature-cases)

Primary 관측은 당기 발주 도착과 직전 물류 입고를 포함한다. `basic_current_receipt`는 원 SRDQN Basic의 관측 가정에 맞춰 AS[t]만 노출하는 Track A 옵션이다. BS와 Sterman의 물리 발주 공식은 동일하게 유지한다. 기본 horizon은 100, 초기 분석과 비용 집계에는 warm-up 기간을 제외하지 않는다.

## 수요와 실행

Basic의 훈련 데이터는 v1과 동일하게 번들 `demandTr0-3.npy`의 마지막 16행을 제외한 60,984개 경로를 사용한다. v1의 validation/final과 체크포인트는 기존 경로에 보존했다. Notion 명세에 따라 새 Basic 실행의 validation/final은 v1 및 기타 과거 Basic 평가 경로와 겹치지 않는 새 경로를 사용한다. Normal과 Uniform은 각각 독립 seed로 train/validation/final 6,100/64/256개를 분리한다. Normal은 공식 생성기의 `np.round`와 같은 최근접 짝수 반올림 후 음수를 0으로 제한한다. Classic은 분할마다 같은 경로 한 개를 기록하며, 경로 수를 독립 반복으로 집계하지 않는다. Uniform direct와 Basic 현재 입고 관측은 각각 대응하는 primary case의 데이터를 공유한다. 스칼라 All-BS 및 smoke 평가는 별도 reference 100개와 smoke_eval 4개를 쓴다. [고정 수요 manifest](../../results/phase2/datasets.json)

Track A는 동종 BS/Sterman/Random 파트너마다 단일 SRDQN을 훈련한다. 기본 focal role은 Warehouse이며 `--role`로 지정한다. Track B는 Warehouse 단일 학습과 B/S 8개 조합을 사용한다. 모델별로 같은 seed의 수요·파트너 일정과 action space를 공유한다. Random 파트너는 학습 시 seed와 episode, 평가 시 고정 seed와 경로 ID로 정한 독립 action-index trace를 사용한다. 정책끼리 같은 수요·Random trace에서 비교할 수 있다.

Track B는 v1의 encoder, decoder, TD 업데이트, reward shaping, λ=0.1, 두 입고 예측 구간을 사용한다. 행동 공간 크기에 따라 Q 출력 개수만 조정된다. Smoke는 16기간 × 8 episode, warmup 32, 나머지 full-horizon 실행은 100기간과 v1의 warmup 5,000을 사용한다. 학습 checkpoint는 validation 평균 물리 비용으로 고르고 동률이면 먼저 본 checkpoint를 유지한다. 학습 실행은 final 분할을 열지 않는다.

저장소 루트에서 `requirements-lock.txt`의 CPU 환경을 활성화한 뒤 실행한다. 기존 `data/`가 없는 새 checkout은 번들을 먼저 푼다.

```bash
python -m zipfile -e datasets/data.zip .
export CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTEROP_THREADS=1

python -m beer_game.experiments.phase2 prepare
python -m beer_game.experiments.phase2 reference --report results/phase2/all_bs.json
python -m unittest discover -s tests
python -m scripts.check_rq1_results

# Track B에서 네 케이스 × 네 모델. --case normal처럼 범위를 줄일 수 있다.
python -m beer_game.experiments.phase2 smoke --report results/phase2/auxiliary_smoke.json

# Track A에서 동종 파트너 세 조건. --case를 반복해 추가할 수 있다.
python -m beer_game.experiments.phase2 smoke --track literature \
  --case basic --case normal --case uniform --case classic \
  --case basic_current_receipt --case uniform_direct \
  --report results/phase2/literature_smoke.json

# Basic 한 seed pilot. 두 실행의 마지막 정책을 동일한 BBB validation 경로에서 비교했다.
python -m beer_game.experiments.phase2 train --case basic --track literature --partner BBB --episodes 200
python -m beer_game.experiments.phase2 train --case basic --track auxiliary --episodes 200
python -m beer_game.experiments.phase2 evaluate \
  logs/phase2/literature/basic/warehouse/BBB/episodes-200/mixed-s4 --checkpoint last --condition BBB
python -m beer_game.experiments.phase2 evaluate \
  logs/phase2/auxiliary/basic/warehouse/mixed/episodes-200/mixed-s4 --checkpoint last --condition BBB
```

Normal, Uniform, Classic를 일반 학습에 사용할 때도 `train --case`에 케이스 ID를 넣는다. Track A의 `--partner`는 BBB, SSS, RRR, Track B의 `--method`는 `mixed`, `supply_matched`, `supply_detached`, `supply_joint`다. `--root`는 하위 명령 앞에 두며 기본값은 `logs/phase2`다. 같은 경로의 실행은 설정, 데이터 및 소스 체크섬이 일치할 때 마지막 검증 체크포인트에서 재시작한다. 설정을 바꾸는 경우 새 출력 루트를 사용한다. `evaluate RUN --split final`은 등록된 full-horizon checkpoint의 보류 평가용이다.

v1의 로컬 체크포인트가 있는 환경에서는 다음 읽기 전용 검증을 재실행할 수 있다. 공식 SRDQN 비교는 Git 객체가 없는 새 checkout에서 먼저 고정된 upstream 커밋을 가져온 뒤 실행한다.

```bash
python -m beer_game.experiments.local_supply_auxiliary.verify --root logs/local_supply_auxiliary
git fetch https://github.com/OptMLGroup/DeepBeerInventory-RL.git ca2bb90a5ee3a45fa89cfadf56354369a62bf5a8
python -m scripts.verify_phase2_upstream
```

[구현 감사](audit.md) · [검증 및 실험 결과](results.md)
