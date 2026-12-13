# Local Supply Prediction 실험 프로토콜

RQ1의 Warehouse 100기간 환경과 보상·학습 일정을 사용한다. 보조 목표는 앞선 후속 실험의 로컬 입고 예측 결과를 바탕으로 선정했다. [RQ1 학습 설정](../../results/rq1/learning/locked_protocol.json) · [시뮬레이터 감사](../partner_diagnostics/audit.md) · [보조 목표 선정 근거](../partner_followup/results.md)

## 비교 및 실행 계획

1. 동일한 Beer Game 환경에서 네 비교군과 지연 입고 target을 구현한다. 작은 두 episode로 mask, reward correction, gradient, 초기화, target 동기화와 경계 재개를 검증한다.
2. 새 validation 64개와 final 256개 경로를 고정한다. 네 모델의 smoke에서 학습, validation, checkpoint, frozen 평가와 산출물까지 검증한다.
3. Pilot은 lambda 0.001·0.01·0.1·1.0, seed 104·105, joint·detached의 16개 run으로 한다. 5,000 episode의 학습 일정을 유지하며 각 run은 2,500 episode에서 끝낸다. 네 validation-best 비용의 평균이 최소인 lambda를 선택한다. 동률이면 작은 lambda를 선택한다. 이 규칙과 후보는 pilot 전에 고정한다.
4. 선택 설정을 고정한 뒤 seed 4–8의 네 모델을 각각 5,000 episode 학습한다. validation에서 checkpoint를 선택하고, 선택된 checkpoint로 보류된 final 경로를 평가한다.
5. Seed 수준 비용과 짝차이, 학습곡선, 입고 예측 및 운영량을 집계한다. 코드, 검증, 데이터 명세, 선택 설정 및 결과를 커밋 단위로 보존한다.

## 공통 학습 조건

- 입력은 Warehouse의 `[backlog, on_hand, OO, AS[t−1], AO[t]]` 10기간이다. Mixed는 기존 50차원 입력을 사용한다. Supply 세 비교군은 50→32→16 ReLU encoder, 66차원 concat Q 입력, 기존 180→130→61→5 Q를 공통 사용한다. Joint·detached decoder는 16→16 ReLU→2다. Matched는 TD로 encoder를 학습한다. Joint는 TD와 보조 loss, detached는 Q 입력 embedding의 gradient를 차단해 보조 loss로 encoder를 학습한다.
- 원래 RQ1 수요 파일의 학습 영역(마지막 16개 제외)에서 seed 기반 순열을 사용한다. 별도 파트너 RNG로 혼합 조합을 샘플링한다. 학습 seed마다 수요·파트너 순서를 공유한다. 탐색과 minibatch RNG를 분리하고 모든 방법에 같은 규칙을 쓴다. 리드타임은 설정상 고정이다.
- Replay warmup 5,000, 용량 100,000, batch 64, gamma 0.99, 초기 Adam 학습률 0.00025, target 간격 1,000이다. Epsilon과 LR decay는 RQ1 장기 설정을 사용한다. 검증은 200 episode마다와 마지막에 실행한다. 비용은 8개 거래처 조합과 새 validation 경로를 동일 가중한 4단계 기간당 물리 비용이다.
- 발주 조정량, 비용계수, 보상 스케일과 terminal bootstrap, episode 종료 replay reward correction은 기존 구현을 사용한다. TD transition 삽입과 샘플링은 기존 결정 주기에 실행하며 관측이 완성된 경우에만 보조 필드를 갱신한다. 두 target은 t+1…t+4와 t+5…t+8의 실제 누적 입고다. simulator가 마지막 기간 입고를 담은 관측 T를 전달하므로 그 관측에서 완성할 수 있는 창까지 사용한다.
- 첫 TD update 직전에 replay에서 유효한 출력별 표본으로 평균과 모집단 표준편차를 맞추고 고정한다. 표준편차가 10⁻⁶ 미만이면 1을 사용한다. 보조 손실은 head별 마스크 MSE의 평균이다. 유효 표본이 없는 head의 항은 0이다.

## 구현과 검증

| 방법 | 추론 파라미터 | 보조 decoder | Online 학습 파라미터 | Encoder gradient |
| --- | ---: | ---: | ---: | --- |
| Mixed | 41,011 | 0 | 41,011 | 기존 Q만 학습 |
| Supply matched | 46,051 | 0 | 46,051 | TD |
| Supply joint | 46,051 | 306 | 46,357 | TD와 입고 예측 |
| Supply detached | 46,051 | 306 | 46,357 | 입고 예측 |

파라미터 수에서 optimizer slot 및 target-network 복제는 별도 학습 상태로 관리한다. Supply 세 모델의 공통 online·target 초기값을 같은 seed에서 비교했다. Target encoder는 Q target과 동시에 갱신한다. TD-only와 lambda 0 joint는 짧은 학습에서 같은 발주를 했고 공통 텐서는 절대 오차 10⁻⁷ 이내였다.

학습은 기존 Warehouse simulator의 scalar period와 `distTotReward`를 사용한다. 각 transition의 TD 필드는 즉시 ring replay에 삽입한다. 매 period 후 받은 로컬 next observation에서 `AS[s]`를 얻고, 해당 episode의 t=s−4 및 t=s−8 슬롯에서 유효한 head만 backfill한다. Reward는 독립 필드다. 마지막 100번째 관측에 기간 99 입고가 들어 있으므로 100기간 episode마다 near 96개, far 92개가 완성된다. 첫 5,000 transition에서 near 4,800개, far 4,600개가 warmup 통계에 사용된다. 평가에서 관측이나 예측값은 replay를 변경하지 않는다.

TD bootstrap과 optimizer는 동일 minibatch에서 한 TensorFlow 호출로 실행한다. Reward는 기존의 64비트 산술로 bootstrap한 뒤 기존 TD 입력과 같은 32비트로 변환한다. Adam의 staircase decay는 10,000 update마다 0.98이고, 이 예산에서 최소 학습률에 도달하지 않는다. Epsilon은 0.9에서 시작해 warmup 뒤 업데이트가 있었던 episode마다 `(0.9−0.1)/(5000×0.8)`만큼 줄인다. 실제 종료 replay 보정은 Warehouse의 scaled reward에 다른 세 단계의 할인 누적 reward에 기반한 기존 보정값을 더한다. 평가 비용은 기간당 원비용이다.

Validation과 final은 테스트된 batched 물류 stepper에서 frozen Q를 실행한다. Validation은 512 episode이며, final은 checkpoint당 2,048 episode다. 공급 예측은 시점 t의 동일 10기간 입력에서 미리 수집하고 이후 실제 로컬 입고로 채점한다. 예측 오차는 각 평가 정책이 방문한 별도 궤적에서 측정한다. 최종 주 비교의 95% 구간은 같은 seed의 비용 짝차이에 대한 Student t 구간이다. Test 경로 수를 학습 반복 수로 사용하지 않는다.

## 새 split과 재현

Validation은 seed `2026121207`의 64개 경로, final은 `2026121210`의 256개 경로다. Bundled Uniform 데이터 62,000개, RQ1 별도 경로 164개, partner diagnostics 및 follow-up 평가 경로 384개와 중복을 검사했다. Smoke는 별도 예제 seed `2026121209`를 쓴다. 최초 연결 smoke에서 사용한 이전 후보 final seed `2026121208`의 256개 경로는 보류 대상에서 제외했다. 최종 256개 경로에서의 비용과 예측은 main의 20개 checkpoint를 검증으로 선택한 뒤 계산한다.

먼저 [환경 설치와 수요 데이터 압축 해제](../../README.md#빠른-실행)를 마친다. `--jobs`는 동시 프로세스 수다. 프로세스당 TensorFlow 계산 스레드는 1개이며 실제 머신의 메모리와 코어에 맞춰 조절할 수 있다.

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=1 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
module=beer_game.experiments.local_supply_auxiliary
python -m "$module" prepare
python -m "$module" smoke --jobs 2
python -m unittest discover -s tests
python -m "$module" pilot --jobs 6
python -m "$module" select
python -m "$module" main --jobs 10
python -m "$module" final
python -m "$module" export
python -m "$module.verify" --output results/local_supply_auxiliary/verification.json
```

재개는 같은 root에서 `pilot` 또는 `main`을 다시 실행한다. `run --stage main --case supply_joint-s4`처럼 개별 run을 재개할 수도 있다. 검사할 때는 `status`를 실행한다. 각 run은 200 episode와 마지막 episode, 개선된 검증 checkpoint에서 가중치·optimizer·정규화 통계·replay·탐색 및 샘플링 RNG·시뮬레이터 RNG·일정 카운터를 원자적으로 가리키는 `resume.json`을 게시한다. Episode 경계라 미결 보조 target은 없으며, 공통 수요·파트너 일정은 시작 시 고정한 파일과 seed로 복원한다. 예고 없이 정지하면 마지막 보존 경계 이후를 재실행한다. `--stop-after`는 중단 검증을 위해 추가 복원 경계를 만들고 검증 및 5,000 episode 일정은 유지한다. Best와 last는 `summary.json`에 별도로 기록한다.

| 로컬 경로 | 자료 |
| --- | --- |
| `logs/local_supply_auxiliary/splits/` | 경로 배열, 생성 seed와 경로·배열 SHA-256, 코드 해시 및 중복 검사 범위 |
| `pilot/<run>/`, `main/<run>/` | 설정, 버전, 학습 데이터 순서, epoch별 diagnostics 및 전체 validation 비용, 진행 상태, best·last 및 resume 자료 |
| `main/<run>/final.npz` | 각 경로·조합의 단계별 비용, Warehouse 운영량, joint·detached의 예측 및 실제 target·mask |
| `main_final_episodes.csv` | Episode별 최종 비용과 운영량 |
| `selection.json`, `final_selection.json` | Pilot lambda 선택 및 최종 평가 이전의 checkpoint identity lock |

`export`는 저장된 원자료로 CSV와 정적 그림을 다시 만든다. 원자료와 가중치는 로컬 로그에 두고, 데이터·체크포인트 식별자와 요약을 Git에 보존한다.
