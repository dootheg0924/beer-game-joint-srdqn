# Phase 3 · Predictive supply representation

1. 기존 공급 모델의 지연 타깃, 경사 경로 및 Warehouse 관측을 감사한다. 일반화한 타깃과 NearFar 기준 구현 사이에 회귀 검증을 수행한다.
2. Basic에서 10개 3A 모델을 smoke한 뒤 seed 4·5로 5,000 episode까지 학습한다. 3A는 모든 학습 모델의 비교에서 latent 16과 λ=.1을 사용한다.
3. 3A 결과를 저장한 뒤 3B의 Total·NearFar·Step8 × z=4,8,16,32를 검증한다. z=16은 같은 seed의 3A를 사용한다. CPU 제약에 대비해 새 12개 조합은 seed 4로 먼저 평가한다. 여기에는 세 개 dimension-matched TD-only 비교군이 포함된다. seed 5에서 반복할 후보와 Matched는 seed 4 결과를 읽기 전에 아래 규칙으로 정한다.
4. 공통 행동 정책과 경로별 분할로 3C 데이터셋을 구축한다. 같은 관측에서 표현을 probe하고, 별개 정책 궤적의 지표와 구분한다. 고정 checkpoint와 같은 데이터의 replay minibatch에서 gradient를 측정한다.
5. Basic validation 결과를 바탕으로 3D 후보를 고정한 뒤 Normal에서 학습한다. 마지막으로 탐색 결과, 재현 경로 및 남은 질문을 정리한다.

## 검증할 가설

| 질문 | 실험 대비 | 근거로 볼 지표 |
| --- | --- | --- |
| 미래 입고 보조 학습이 도움이 되는가? | 동일 seed의 Joint, Mixed 및 같은 z의 Matched | best·last 원비용, raw/best-so-far AUC, 후반 변동 |
| 어떤 구간과 시간 해상도가 유용한가? | Near/Far, Total/NearFar/Window4/Step8, Step8/Cumulative8 | 물리 비용과 공통 8기간 probe 오차. 창별 label 수와 스케일도 검토한다. |
| 예측 해상도에 따라 필요한 z가 달라지는가? | Total/NearFar/Step8 각각의 4,8,16,32와 같은 z의 Matched | Matched 대비 비용, 공통 probe 오차, rank, 추론 파라미터 수 |
| 두 목적의 경사는 어떻게 작용하는가? | NearFar Joint/Detached/Matched와 타깃별 Joint의 공통 gradient panel | TD·보조 gradient의 가중 norm과 cosine. 공동 학습 효과는 seed 짝비교로 평가한다. |
| Basic 선택이 Normal에서도 유지되는가? | Basic에서 선택한 조합과 사전에 지정한 Normal controls | 같은 조건의 Normal 물리 비용, tail, Normal BS focal 대비 비용 |

두 학습 seed에서 효과 방향이 일치하는지 기술한다. 같은 데이터로 선택하고 평가한 checkpoint와 Phase 3B의 seed 4 screening에는 선택 효과가 포함된다. 학습 seed를 독립 반복 단위로 사용하며 정책·수요 경로별 표본 수로 학습 반복을 대신하지 않는다.

## 분석 및 후보 선택 규칙

- Checkpoint는 Phase 2.5와 같은 8개 B/S 조합, 64개 검증 경로의 기간당 물리 비용 평균으로 고른다. 매 200 episode에 평가하며 동률이면 이른 checkpoint를 사용한다. 비교표에 last와 후반 다섯 점을 함께 둔다. Phase 2.5 검증 경로와 101번째 suffix를 그대로 쓴다. 최종 보류 경로는 열지 않는다.
- Sample efficiency는 1,000 episode의 비용, 실제 checkpoint 간격으로 적분한 raw/best-so-far 평균 비용, 동일 환경 All-BS+Sterman 혼합 기준 비용의 최초 관측 달성 시점으로 요약한다. Spike는 직전 세 평가 중앙값의 1.5배를 넘는 후속 평가로 정의한다.
- 3A는 두 seed의 validation-best 비용 평균으로 일곱 타깃을 순위화한다. 동률이면 마지막 다섯 점 중앙값의 seed 평균과 이름 순으로 결정한다. Normal의 새 z=16 후보는 NearFar를 제외한 순위 1위로 정한다.
- 3B seed 5는 seed 4의 비-z=16 후보 중 같은 z의 Matched 대비 비용 개선이 가장 큰 조합 한 개와 그 Matched를 반복한다. 동률이면 validation-best 비용, latent dimension, 이름 순으로 결정한다. Normal에는 이 조합과 대응 Matched를 추가한다. 후보 중복은 같은 모델을 재사용한다.
- 3C linear probe는 전체 history 및 latent에 동일한 Ridge 규칙을 적용한다. 공통 데이터의 train 통계로 입력을 표준화하고 validation에서 α∈{0.1,1,10,100}를 고른다. Evaluation split은 trajectory 단위로 독립 관리한다. R², MAE 및 train 타깃 표준편차로 정규화한 RMSE를 제공한다.
- 계산 자원으로 예산을 줄인 탐색 결과에는 실제 예산과 미실행 셀을 기록한다. 5,000 episode 비교표는 해당 예산을 완료한 실행에 한해 작성한다.

[Phase 2.5 프로토콜](../phase25/protocol.md) · [기존 공급 보조 학습](../local_supply_auxiliary/protocol.md) · [기존 발주·공급 분석](../local_supply_ordering/results.md)

## 실행과 파일 위치

Phase 2.5와 같은 Python 환경에서 실행한다. Phase 3는 Phase 2.5의 등록된 훈련·검증 파일만 확인하고 독립적으로 101번째 검증 수요를 재구성한다. 기존 phase25 로컬 가중치가 있는 경우 Mixed seed 4의 simulator, 환경 변수, 학습 스케줄, 소스와 데이터 hash, best/last 평가 배열의 동치성을 확인한 뒤 재사용한다. 기존 가중치가 없거나 서로 다른 경우에는 동일 Phase 3 프로토콜에서 Mixed를 새로 학습한다.

```bash
export CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTEROP_THREADS=1
python -m unittest discover -s tests

# 단계별 실행. B·C·D는 앞 단계의 설정 및 선택 결과를 확인한다.
python -m beer_game.experiments.phase3.campaign smoke --workers 4
python -m beer_game.experiments.phase3.campaign a --workers 8
python -m beer_game.experiments.phase3.campaign b --workers 8
python -m beer_game.experiments.phase3.campaign c
python -m beer_game.experiments.phase3.campaign d --workers 8

# 하나의 실행을 고정 스케줄로 멈췄다가 재개한다.
python -m beer_game.experiments.phase3 --variant joint-nearfar-z16 --seed 4 --stop-after 1000
python -m beer_game.experiments.phase3 --variant joint-nearfar-z16 --seed 4 --stop-after 5000
python -m beer_game.experiments.phase3.report --verify-frozen
```

신규 checkpoint는 `logs/phase3/full/{case}/{variant}/s{seed}/`에 저장한다. `run.json`은 학습 조건, seed, 데이터와 소스 checksum을 보관한다. `schedule.npz`는 고정 demand·partner 순서, `resume.json`은 현재 optimizer, replay 및 RNG를 복원할 경로와 validation 곡선을 연결한다. 결과의 `run_manifest.json`은 재사용 checkpoint를 포함한 best/last hash와 checkpoint 경로를 기록한다.

## 공통 표현 패널과 오류 해석

각 파트너 조합에서 Warehouse가 BS·Sterman·Random일 때의 trajectory를 생성한다. Train에는 행동 정책×파트너 조합당 8개, validation 및 evaluation에는 각각 4개 독립 수요 경로를 쓴다. 최초 결과를 읽기 전에 split seed를 고정하며, 같은 수요는 다른 probe split이나 Phase 2.5의 훈련·검증 분할에 배정하지 않는다. Probe에 쓰는 각 origin에는 미래 8개 물리 입고가 모두 존재한다.

공통 probe는 모든 모델에서 동일한 local history·정답을 사용한다. 각 모델이 방문하는 validation 궤적에 같은 probe를 적용한 결과는 on-policy로 따로 기록한다. Decoder 오류는 각 head의 학습 표준편차로 정규화한다. Head의 범위가 달라 타깃 간에는 공통 Step8·Near/Far·Total linear probe의 정규화 오류를 사용한다. Total을 직접 구성할 수 있는 decoder는 해당 공통 target의 MAE도 기록한다.

Gradient 패널은 Random Warehouse의 공통 학습용 trajectory에서 유효한 action index를 가진 24개 × 64 minibatch를 고정한다. 실제 물류 비용, Phase 2의 episode 보정, 다음 관측 및 창별 라벨을 사용한다. 각 모델 last checkpoint에 같은 행을 넣고 online encoder 전체, hidden 및 embedding 층의 gradient norm·cosine을 계산한다. TD나 auxiliary gradient가 0이면 cosine은 정의되지 않는다. 값이 정의된 minibatch만 충돌 비율의 분모로 쓴다.

[기존 구현과 타깃 감사](audit.md)
