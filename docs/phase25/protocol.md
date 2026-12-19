# Phase 2.5 SRDQN baseline calibration

1. Phase 2의 100기간 validation 경로를 유지한다. 독립 seed로 101번째 수요를 추가하고, 기존 100·공식 101기간 집계를 같은 궤적에서 검증한다.
2. Phase 2 backbone과 물리 규칙을 사용해 Warehouse BBB 전용 SRDQN 및 B/S Mixed-SRDQN을 같은 수요 순서에서 실행한다. Basic의 1,000 episode를 먼저 확인하고, 평가 주기별 체크포인트를 보존하며 5,000 episode까지 이어갈 수 있도록 한다.
3. Basic의 학습 곡선과 소요 시간을 바탕으로 Normal, Uniform, Classic에서 짝비교를 실행한다. SSS와 RRR 전용 학습은 비용과 학습 안정성을 보고 확대한다.
4. validation에서 정책별 best/last, 단계별 비용, 상대 정책별 비용을 집계한다. 초기 예산 후보 1,000/5,000/10,000/20,000을 각각 그 시점에 도달한 장기 trajectory의 checkpoint로 해석한다. 최종 보류 split은 이번 분석에서 읽지 않는다.
5. 공식 코드의 집계, 재시작 동치성, 재현 가능한 데이터/체크포인트와 기존 회귀를 확인하고 Phase 3–4 권장 프로토콜을 기록한다.

[Phase 2 명세](../phase2/protocol.md) · [원 SRDQN 논문](https://arxiv.org/html/1708.05924#S4) · [Hu et al.](https://doi.org/10.1016/j.tre.2025.104367)

## 학습 설정

| 항목 | 설정 |
| --- | --- |
| 환경 | Phase 2의 Basic·Normal·Uniform·Classic. Warehouse만 학습 |
| Backbone | Phase 2의 Mixed-SRDQN과 동일한 TD 네트워크, Adam, episode 종료 reward shaping |
| 고정 파트너 | BBB, SSS, RRR. Mixed는 기존 B/S 조합 8개 중 매 episode 하나를 균등 추출 |
| 학습 예산 | 100기간/episode. `--stop-after`로 최대 60,000 episode까지 같은 trajectory를 이어서 실행 |
| Exploration | 초기 ε=.9, 목표 .1. warmup 이후 학습한 episode마다 `(.9−.1)/(0.8×5,000)` 감소. 5,000은 고정 exploration 기준이며 중간 정지 또는 과정을 연장해도 유지 |
| Optimizer | Adam(.9,.999,1e−8), 시작 LR .00025. 10,000 optimizer update마다 .98을 곱하는 계단형 decay |
| Replay | 100,000 capacity, 5,000 warmup, batch 64. warmup을 채운 transition부터 update |
| Target network | 첫 optimizer update 직후와 이후 1,000 update 간격으로 복사 |
| Validation | 200 episode마다 및 1k/5k/10k/20k/60k에 greedy 평가. 훈련 파트너 범위의 기간당 원비용 최소 checkpoint를 선택하고 동률이면 먼저 기록한 checkpoint 선택 |
| Checkpoint | 에피소드 경계에 online·target·Adam 슬롯, global step, replay ring, sampler·exploration·simulator RNG, ε를 저장. 일반 checkpoint들의 네트워크는 남기고 새 경계 저장 후 이전 replay만 제거 |
| 통계 단위 | Seed 4로 초기 비교. Classic은 결정론적 경로 한 개. 최종 다중 seed 검증은 별도 |
| Primary metric | 100기간의 네 단계 holding+backlog 원비용 합을 100으로 나눈 값 |
| Secondary metric | 같은 궤적의 100기간 및 101기간 legacy 비용. 각 단계별로 `C[t]=.99*C[t-1]+cost[t]/200`을 계산하고 마지막 단계별 누적값을 합산 |

길게 재개해도 optimizer, target schedule, replay와 ε가 이어진다. 예를 들어 `--stop-after 1000` 실행 다음에 같은 설정으로 `--stop-after 5000`을 지정할 수 있다. 초기 ε와 감소 기울기를 고정했기 때문에 이 1,000 episode 정책은 1,000 episode에 맞춰 ε를 별도 설정하고 처음부터 학습한 정책과 다른 프로토콜이다. 20,000 및 60,000까지 연장하는 CLI 범위를 지원하며 같은 LR decay에서는 오래 학습할수록 LR이 작아진다.

## 평가 데이터와 해석

- Phase 2의 train/validation만 재사용한다. 저장된 Phase 2 manifest의 파일 체크섬을 확인한 뒤, 같은 100기간 validation 경로의 끝에 케이스별 고정 seed로 101번째 수요를 생성한다. Classic의 추가 수요는 8이다. 마지막 1기간은 secondary metric에만 반영한다. 비결정론적 케이스는 64경로, Classic은 1경로를 평가한다.
- 모든 checkpoint에서 BBB, SSS, RRR과 나머지 B/S 조합을 함께 평가한다. Mixed 평균은 B/S 8조합을 같은 가중치로 집계한다. 같은 케이스·학습 seed에서 BBB/SSS/RRR/Mixed는 같은 훈련 수요 인덱스 순서를 사용한다. Random 파트너는 같은 평가 경로에서 같은 action index trace를 쓴다.
- checkpoint 선택에 사용한 범위를 명시한다. 예를 들어 BBB 전용 run은 BBB 비용, Mixed는 8조합 평균으로 고른다. Specialization 비교에는 동일 학습 예산의 last checkpoint와 동일 평가 조합을 사용하며, best checkpoint의 비용도 별도로 제시한다.
- 논문의 Warehouse 수치에는 원 논문의 observation, `β` 선택, 학습 횟수, demand, 초기화 가정이 적용되어 있다. Phase 2.5는 이 물리 benchmark에서 지표만 공개 구현과 같은 규칙으로 추가한다. Hu Table 6의 SRDQN은 focal role best-case로 보고됐다. [원 SRDQN §4 및 Table 3](https://arxiv.org/html/1708.05924#S4.SS2) · [Hu Table 6](https://doi.org/10.1016/j.tre.2025.104367)

## 실행

저장소 루트에서 Phase 2 [설치 절차](../phase2/protocol.md#수요와-실행)대로 데이터와 CPU 환경을 준비한다. Phase 2.5의 결과와 체크포인트는 각각 `results/phase25`, `logs/phase25`에 저장된다.

```bash
export CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTEROP_THREADS=1

python -m beer_game.experiments.calibration --case basic --partners BBB --stop-after 1000
python -m beer_game.experiments.calibration --case basic --partners BBB --stop-after 5000
python -m beer_game.experiments.calibration --case basic --partners mixed --stop-after 5000

# 같은 명령으로 다른 case와 동종 파트너를 지정한다.
python -m beer_game.experiments.calibration --case normal --partners BBB --stop-after 5000
python -m beer_game.experiments.calibration --case basic --partners SSS --stop-after 1000

python -m unittest discover -s tests
python -m beer_game.experiments.calibration.verify
python -m beer_game.experiments.calibration.report --verify-frozen
```

`--exploration-episodes` 또는 `--validate-every`를 바꿔 진단하려면 새 `--root`에서 실행한다. `calibration.verify`에는 Phase 2 [공식 코드 검증](../phase2/protocol.md#수요와-실행)과 동일한 upstream Git 객체가 필요하다. `calibration.report --verify-frozen`은 고정한 best/last 네트워크를 복원하여 validation 비용을 다시 확인한다. 기간별 검증 archive의 해시와 경로별 replay, 소스·환경, checkpoint 파일의 해시를 함께 저장한다.

`budgets.csv`는 도달한 예산에서 last와 그 시점까지의 validation-best를 기록한다. `stability.csv`는 마지막 다섯 평가의 중앙값·범위·IQR과 직전 다섯 평가 중앙값을 제시한다. `paired_conditions.csv`는 동일 episode에서 전용 학습과 Mixed를 같은 파트너에서 짝비교한다. 학습 곡선의 하강, 후반 변동의 크기, All-BS와의 차이 및 추가 계산 시간을 함께 보고 권장 예산을 정한다.
