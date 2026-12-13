# Beer Game Partner Policy Diagnostics 프로토콜

Experiment A는 도달한 물리 상태를 고정하고 거래처의 발주 규칙을 바꿨을 때 Warehouse의 선호 발주량과 기대 비용이 얼마나 달라지는지 측정한다. Experiment B는 Warehouse 로컬 관측 이력으로 두 규칙을 식별하는 오프라인 분류기의 성능을 측정한다. 두 실험의 공통 키로 같은 시점의 진단 결과를 연결할 수 있다. [시뮬레이터 코드 감사](audit.md) · [실행 결과](results.md)

## 환경과 데이터 수집

- RQ1 `gameConfig=4`의 4단계 환경, 평가 100기간, 거래처 조합 BBB·BBS·BSB·BSS·SBB·SBS·SSB·SSS를 사용한다. 거래처 기호 순서는 Retailer, Distributor, Manufacturer다. B는 Base-stock, S는 Sterman이다.
- 고객 수요는 기간별 iid discrete Uniform {0,1,2}다. 주문 리드타임은 [2,2,2,0], 수령자별 배송 리드타임은 [2,2,2,4]다. 모든 단계의 holding 비용은 단위당 2이며 Retailer backlog에만 단위당 2가 부과된다. RQ1의 파라미터와 발주·배송 시점을 그대로 사용한다.
- 수요 경로 seed는 `SeedSequence([2026121201, 0, path_id])`에서 경로별로 파생한다. 384개 경로를 train 256, validation 64, test 64로 분할한 뒤 모든 경로를 8개 거래처 조합과 각 Warehouse behavior에 교차한다. 각 split 안에서 거래처 조합과 수요 경로는 균형을 이룬다. 생성 시 기간 전체의 수요 SHA-256 중복을 확인한다. 전체 실행에서는 기존 RQ1 묶음 62,000개 및 별도 경로 164개와도 정확 일치하는 경로가 없음을 확인했다.
- Warehouse Base-stock의 목표 재고위치는 환경 기본값인 8이다. Mixed SRDQN은 기존 장기 Mixed run 중 가장 작은 training seed인 4를 사용한다. 해당 run에서 검증으로 선택된 `best`는 3,400 episode다. 양쪽 Warehouse 정책은 전체 경로와 조합에 걸쳐 고정되며 거래처 레이블을 입력으로 받지 않는다. TensorFlow는 기존 Q 그래프를 CPU에서 복원해 greedy action을 계산한다. 체크포인트가 없는 환경에서는 CLI에서 `--checkpoint`를 생략해 Base-stock 조건을 실행할 수 있다.
- 기간별 Warehouse 관측은 발주 직전의 `[backlog, on_hand, OO, AS[t−1], AO[t]]`이다. 시작 시 이전 입고는 0이다. history는 과거에서 현재 순서이며 시작 전 슬롯은 최초 관측을 복제한다. 현재 기간 입고와 상대 내부 상태는 로컬 입력에 들어가지 않는다. [관측과 정책 감사](audit.md)

## Experiment A · Decision Relevance

### 시작 상태와 분기

- Test 수요 경로마다 t=12, 44, 76에 behavior별로 두 거래처 조합을 선택한다. 조합 인덱스 0–7에서 첫 인덱스는 `(test_path_ordinal + time_index) mod 4`, 두 번째는 그 비트 보수 `7 − index`다. 각 시간에 8개 조합이 같은 수로 포함된다. 두 behavior의 기간과 조합이 일치한다. 시작 상태는 768개이며 각 behavior에 384개다. 상태 범위는 기초 재고·backlog, 당기 부족 여부와 최근 12기간의 실현 수요 표준편차로 기록한다.
- Snapshot은 t의 고객 수요 주입 및 Retailer 발주 전 IL·OO, 모든 단계의 pending AO·AS, 거래처 정책, Warehouse의 10기간 이력과 당기 고객 수요 키를 담는다. 큐 저장 길이는 최대 리드타임으로, 이미 예약된 모든 미래 이벤트를 포함한다. 재개 시 상태를 복사한다. Replay에서 필요한 나머지 외생 정보는 수요 배열과 event table로 전달한다.
- Retailer 교체는 t의 Retailer 발주부터, Distributor 교체는 t의 Distributor 발주부터 적용한다. 비교 거래처 한 곳의 규칙만 B 또는 S로 설정하고 종료까지 유지한다. Retailer가 t에 발주하기 전에 branch를 잡으므로 이미 Warehouse에 도착한 AO[t] 및 해당 시점 이력은 모든 분기에서 동일하다. Warehouse의 정상 발주 슬롯에서 조정량 `x ∈ {−2,−1,0,1,2}`를 한 번 강제하며 실제 발주는 `max(0, AO[t]+x)`다. 이후엔 지정한 Base-stock 또는 Mixed SRDQN을 사용한다. 가능한 수집 정책과 continuation 정책의 네 조합을 전부 평가한다.
- 같은 snapshot의 모든 정책·행동·continuation 조건은 당기 고객 수요와 같은 replication의 t+1 이후 수요를 공유한다. 수요 suffix는 `SeedSequence([seed, 1, path_id, t, replicate])`에서 독립 생성한다. 경로와 t가 같은 다른 snapshot에도 같은 외생 반복을 사용한다. 배송 및 주문 이벤트는 RQ1에서 고정되어 있다. 코드에서 확률 리드타임을 쓸 경우 `[seed, 2, path_id, t, replicate]`으로 파생한 별도 seed로 scalar 게임 순서의 event table을 미리 만든다. 비용은 t부터 기간 99까지의 실제 단계별 비용 합계다. 기본 32회 실행과 이후 64회 민감도 실행의 수요·상태는 동일하다.

### 지표와 불확실성

- A1은 모든 draw에서 추정한 Q의 최소 실제 발주량 집합이 B/S 사이에 교집합이 없는 비율이다. 동일한 실제 발주량으로 clipping된 조정량은 한 후보로 센다. 정확한 동률은 최소 집합에 남긴다. 표의 MC-confirmed 비율은 아래의 독립 평가 draw에서 두 정책 각각의 선택된 최소 발주량이 나머지 모든 실제 발주량보다 낮은 비용임을 확인하고 최소 발주량끼리 다른 경우다. 같은 replication의 비용 차이에 대해 one-sided Student t 하한과 snapshot 내 두 정책의 비교 수에 대한 Bonferroni 보정을 사용한다. 이 기준은 보수적이며 전체 snapshot에 대한 다중검정 보정을 적용하지 않는다.
- A2는 같은 조정량에서의 `Q_B−Q_S`와 각 정책의 후보 평균을 뺀 후의 차이를 기록한다. 절대 비용 수준은 실제 발주량 전체의 평균 차이로, 행동별 비용 변화는 실제 발주량 전체의 평균 절대 centered difference로 요약한다. 두 값과 행동별 MC 표준오차를 raw 비용에서 재계산할 수 있다.
- A3 plug-in 값은 동일 Q 표에서 B, S, 50:50 blind 최소 행동을 선택해 계산한다. Held-out 값에서는 앞 절반의 replication으로 세 발주량을 정한 뒤 뒤 절반의 독립 replication에서 `[cost_B(blind) − cost_B(B-choice) + cost_S(blind) − cost_S(S-choice)] / 2`를 평가한다. 같은 replication으로 짝을 지으며 동률에서는 가장 작은 실제 발주량을 사용한다. Held-out 값은 유한 예산에서 선택한 행동의 비용 차이여서 음수가 나올 수 있다. 절반 예산 민감도는 두 독립 집합의 앞 절반씩을 사용한다.
- A4는 단계별 누적 비용과 Warehouse 기간당 평균 기말 보유 재고, 기말 backlog, 발주량, 입고량을 저장한다. 보고서의 비용 단위는 snapshot마다 남은 기간의 합계이고, 운영량은 기간 평균이다. 계산한 Q와 정보 가치는 전체 snapshot과 지정 continuation에 조건부다. 개입 아래 발생할 snapshot 빈도와 실제 decentralized 정책의 비용 개선폭은 추정 범위 밖이다.

## Experiment B · Policy Identifiability

- 타깃은 Retailer 또는 Distributor가 B일 확률이다. 행동 정책별, 타깃별로 history 길이 1·3·5·10·20·40을 각각 학습한다. 오직 로컬 관측 배열의 현재 및 이전 행을 펼친 벡터를 사용한다. 시간 인덱스, 경로, 조합, 실제 상대 발주, 재고, 전체 상태 및 미래 배송은 feature 배열에 들어가지 않는다. 거래처 레이블은 별도 배열에 저장한다.
- 학습은 기간 0부터 4기간 간격으로 샘플링한다. Validation과 test는 모든 기간을 사용한다. 데이터 분할과 bootstrap의 단위는 수요 경로다. 동일 경로에서 나온 조합·행동 정책·인접 시점은 같은 split이다. Test에는 행동 정책별 512개 episode, 51,200개 관측이 있다.
- Majority는 학습 비율 `P(B)=0.5`를 점수로 내고 동률을 B로 판정한다. Logistic Regression은 학습 데이터에서 standardization을 적합하고 C ∈ {0.03, 1}을 비교한다. Random Forest는 64개 트리, leaf 최소 8개, 깊이 8·16을 비교한다. 각 모델에서 validation log loss가 작은 설정을 선택하고 저장한 test 예측만으로 최종 성능을 계산한다. 테스트 확률의 분류 임계값은 0.5이며 동일 확률이면 B다.
- Accuracy, balanced accuracy, ROC-AUC, log loss, confusion count, Brier score, 10-bin reliability 및 ECE를 집계한다. Episode 시간 분석은 0–9, 10–19, …, 90–99의 10기간 단위다. 주요 분석은 기존 history 길이 10의 Random Forest다. 병렬 트리 확률 합산의 부동소수점 동률을 일관되게 처리하기 위해 집계에는 소수점 아래 10자리까지 사용한다. NPZ에는 원래 정밀도의 확률을 보관한다.
- 두 실험의 95% 구간은 원 경로를 복원추출한 demand-path cluster percentile bootstrap 2,000회로 계산한다. 주요 분류기의 ROC-AUC는 경로 가중 tie-aware AUC bootstrap 500회를 쓴다. 분류기와 SRDQN 가중치는 각 bootstrap에서 고정한다. A의 구간은 관측된 Monte Carlo draw까지 고정하고 snapshot을 경로 단위로 묶으므로, snapshot별 MC 표준오차 및 반복 예산 비교와 함께 해석한다. `linked_summary.csv`는 두 실험의 `snapshot_id`와 타깃이 모두 일치하는 경우에만 분류 정오와 비용 차이를 함께 집계한다.

## 실행 및 원자료

저장소 루트에서 Python 3.12 환경을 구성한다. 두 정책 조건을 모두 재현하려면 기존 RQ1 검증 checkpoint와 검증 로그가 필요하다. 제공된 경로에 없다면 기존 로컬 실행 디렉터리를 `--checkpoint`에 지정한다. 배포된 RQ1 결과 CSV는 체크포인트 가중치를 포함하지 않는다. [기본 CPU 환경](../../README.md) · [사용한 파일 해시와 설정](../../results/partner_diagnostics/run.json)

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
checkpoint=logs/rq1-followup/long/mixed-mixed-4
python -m beer_game.experiments.partner_diagnostics all --output logs/partner_diagnostics/full-64 \
    --checkpoint "$checkpoint" --reps 64
python -m beer_game.experiments.partner_diagnostics export --output logs/partner_diagnostics/full-64 \
    --summary results/partner_diagnostics
python -m beer_game.experiments.partner_diagnostics.verify logs/partner_diagnostics/full-64
python -m unittest discover -s tests
python -m scripts.check_rq1_results
```

`all`을 동일 옵션으로 다시 실행하면 완료된 rollout, 분기 shard, 모델 예측 파일을 재사용한다. `collect`, `decision`, `identify`, `export`도 개별 실행할 수 있다. 예를 들어 `all` 대신 `collect`를 완료한 후 `decision`과 `identify`를 독립적으로 실행한다. 비교 실행은 새 `--output`을 지정한다. 32회 실행은 `--reps 32`를 사용한다. Smoke 명령에는 `--paths 8 4 4 --horizon 48 --times 6 20 40 --reps 8 --workers 2`를 적용했다. `verify <raw> --replay <repeated_raw>`는 동일 예산 실행의 NPZ를 배열 단위로 비교한다. `--shorter <raw_32>`는 큰 예산의 동일 replication prefix를 비교한다. 분류 확률과 validation loss의 비교에는 절대 허용오차 `10⁻¹²`와 보고 정밀도 일치를 적용한다. `export`는 simulator와 학습을 다시 실행하지 않고 원자료만 읽어 표·그림을 만든다.

| 원자료 | 배열 및 식별자 |
| --- | --- |
| `manifest.json`, `path_generation.json`, `paths.npz` | 실험 설정, 소스/체크포인트 해시, 라이브러리 버전, `demand_path_id`, `seed`, `split`, 수요 배열·해시 |
| `rollouts/*.npz` | 공통 `experiment_id`, `episode_id`, `demand_path_id`, `seed`, 거래처 조합, Warehouse behavior, split, 별도의 두 레이블, `observations[episode,time,feature]`, Warehouse 발주 |
| `snapshots/*.npz` | 같은 키의 `time_step`과 `snapshot_id = episode_id × horizon + time_step`, IL·OO, pending AO·AS, 현재 수요, 10×5 이력, 고정 정책 상태 |
| `decision/*.npz` | 비용·운영량의 축은 snapshot, 비교 거래처, continuation, B/S, 조정량, replication, 단계 또는 운영량이다. 조정량별 실제 발주량, replication ID, 수요 및 리드타임 seed를 저장한다. 단계 순서는 Retailer, Warehouse, Distributor, Manufacturer다. |
| `identify/*.npz` | 모델·episode·시점별 test `probability_b`, 정답, 분할, `snapshot_id`, validation 후보, log loss, 선택값, 모델 seed |
| `derived/*.csv` | snapshot별 preferred 실제 발주량·동률 집합·정보 가치·MC SE·분류 예측, 행동별 기대 비용과 짝차이·단계별 비용·운영량, snapshot 재고·수요 범위 |

원자료는 로컬 `logs/partner_diagnostics/`에 저장하며 Git에는 코드, 요약 CSV·그림 및 문서를 저장한다.
