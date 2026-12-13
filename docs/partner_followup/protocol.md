# Frozen 모델 후속 분석 프로토콜

후속 분석은 RQ1의 validation-selected checkpoint와 기존 진단의 경로, rollout, snapshot 및 비용 표를 재사용한다. 수집이나 continuation에 필요한 기존 모델은 읽기 전용으로 복원했다. 공통 경로 seed는 `2026121201`이며, 256/64/64개 train/validation/test 경로를 모든 분석에 유지했다. 경로 하나는 거래처 8개 조합 전부를 포함하며 같은 경로의 조합과 시간은 같은 split에 속한다. [기존 시뮬레이터 감사](../partner_diagnostics/audit.md) · [입력·체크포인트 해시](../../results/partner_followup/run.json)

## 1. 표현 probe

- 원래 Base-stock 및 Mixed seed 4가 수집한 데이터를 각각 평가한다. 각 수집 조건 내에서 경로·조합·시점·10기간 이력이 모두 같은 배열을 네 probe에 사용한다. 입력은 로컬 이력 50차원, Mixed의 마지막 ReLU hidden 61차원, AM의 Retailer·Distributor embedding을 합친 16차원, Mixed hidden과 embedding을 합친 77차원이다. Seed 4의 Mixed는 검증 선택 episode 3,400, AM은 episode 800이다. Mixed hidden에서 기존 output layer를 다시 적용해 원 Q 출력과 일치하는지 검사했다.
- 타깃은 각 거래처가 B인지 여부다. 네 입력 모두 train에서만 표준화하고 Logistic Regression의 C 0.03과 1을 같은 validation log loss로 고른다. Train은 기간 0부터 4기간 간격, validation과 test는 전 기간이다. 수집 조건당 test는 64개 독립 경로와 51,200행이다. 두 모델의 표현은 각각 다른 RQ1 학습 목적으로 구축되었으며 probe 자체의 용량만 동일한 선형 계열로 고정했다.

## 2. 원래 파트너 정책에서의 행동 비용

- Mixed seed 4가 실제 방문한 384개 test snapshot을 사용한다. 첫 번째 선택은 rollout에 기록된 실제 발주량이다. 나머지 세 선택은 저장된 A 비용 표의 처음 32회에서 각각 50:50 평균, 기존 history 10 Random Forest의 로컬 확률 가중 평균, 실제 B/S 레이블의 평균을 최소화한다. 상대 정책 개입은 Retailer와 Distributor를 각각 평가한다. 실제 발주량이 같은 clipping 조정량은 한 후보로 처리하고, 동률은 가장 작은 실제 발주량을 선택한다.
- 네 행동은 원래 거래처 정책이 유지된 동일 branch의 뒤쪽 32회에서 평가한다. 이후 Warehouse는 기존 Mixed 정책을 따른다. Regret은 동일 평가 draw에서 실제 정책으로 선택한 참조 행동과의 짝차이다. 참조 행동도 유한한 32회에서 선택했으므로 관측 regret은 음수일 수 있다. 확률 가중 선택의 50:50 대비 짝차이를 같이 기록한다.
- 분류 임계값은 0.5이며 동률이면 B다. 별도 hard-label 행동은 예측 라벨의 비용 열만 최소화한다. 정오·실제 발주량 일치·관측 regret 1 및 5 비용 단위의 기준을 사용해 결과를 나눈다. 이 사례 분류는 held-out 자료에 대한 기술 통계다. 모든 offline action selector는 같은 전체 상태의 Q 표를 사용한다. 이 결과의 추정 대상은 오프라인 비용과 참조 action 간 차이다.

## 3. Distributor 재현성

- 기존 Mixed seed 4·5·6·7·8의 validation-selected episode는 3,400·3,200·4,200·5,000·2,000이다. 같은 전체 demand path와 조합에서 각 checkpoint를 behavior 및 continuation으로 사용한다. 수집과 continuation을 함께 바꾸므로 seed 차이에는 방문 상태와 정책 두 효과가 들어간다.
- 각 seed의 64개 test 경로에서 기존 규칙대로 t=12·44·76에 두 조합씩 표본을 가져온다. 시간별 조합 비율은 동일하며, 동일 경로 안의 선택 조합은 시간에 따라 달라질 수 있다. 총 1,920개 snapshot이다. Distributor B/S 및 다섯 조정량을 공통 난수로 비교한다. 64회 원래 잔여 episode와 256회 공통 24기간 평가를 산출한다. 전자는 후자의 앞 64회 branch를 원래 episode 종료까지 연장해 계산한다. 공통 24기간 결과의 대비는 같은 경로에서 시간별 표본 평균을 짝짓는다. 수요 seed는 기존 A와 같고 뒤쪽 draw는 같은 파생 규칙으로 새로 생성한다.
- 고정 24기간 순위 평가는 양쪽 정책에서 각각 독립 블록의 최소 비용 실제 발주량 집합이 겹치는 비율과 후보 쌍 순서 부호가 일치하는 비율이다. 후보 쌍 순서는 동률을 별도 부호로 취급한다. 블록당 16·32·64·128회이며 시작은 0과 128이다. Held-out 정보 가치는 앞 절반에서 행동을 고르고 뒤 절반에서 그 차이를 평가한다.
- B는 cold의 0 초기화와 warm의 40기간 burn-in을 비교한다. Warm-up에서는 해당 seed와 거래처 조합을 그대로 유지하고 경로별 독립 iid 수요 prefix를 앞에 붙인다. Prefix RNG의 seed는 `SeedSequence([2026121201, 7, path_id])`에서 파생한다. 평가 100기간의 수요 및 split 키는 cold와 동일하다. 진단 분류기에는 warm-up 기간의 history를 넘기지 않고 첫 평가 관측으로 시작을 채운다. Warehouse controller는 자체 관측 이력을 이어간다. 각 초기화의 train/validation에서 같은 분류기와 선택 규칙을 별도로 적용한다. 이는 warm 상태에서 이용 가능한 신호의 비교다.

## 4. 로컬 보조 목표 후보

- 로컬 history의 `AS[s−1]` 채널에서 미래 기간 s의 실제 입고를 관측 s+1의 4번째 feature로 복원한다. 첫 후보는 누적 입고량 `sum(AS[s])`이다. 둘째 후보는 기간 s의 opening OO가 양수인데 AS[s]=0인 기간 수다. 두 타깃은 1–2, 1–4, 5–8, 1–8기간 offset에서 비교한다. 모든 창에서 같은 시점 t=0…90을 사용하며 terminal 뒤 데이터를 요구하는 행을 제외한다.
- 학습 평균, 현재 로컬 행과 10기간 로컬 이력의 Ridge를 비교했다. Ridge는 train에서만 표준화하고 validation MSE로 α 1 또는 100을 선택한다. 예측은 물리 범위에 제한한다. 테스트는 수집 조건당 64개 경로, 46,592행이다. 후보별 RMSE, R², 동일 행의 평균 기준선 대비 MSE 차이와 구간을 기록했다.

모든 평균 짝차이와 accuracy의 95% 구간은 수요 경로를 복원추출하는 2,000회 percentile bootstrap으로 구했다. 주요 ROC-AUC는 경로 가중 500회 bootstrap을 사용했다. 체크포인트, 데이터 split 및 학습된 readout은 bootstrap마다 고정했다.

## 재현

기존 진단의 CPU 환경과 추가 dependency를 사용한다. `--prior`는 64회 진단 원자료 경로, `--checkpoints`는 RQ1 장기 checkpoint 상위 경로다. 완료된 probe, supply, robustness shard는 같은 입력과 옵션에서 재사용한다. Offline은 기존 원자료에서 재집계한다. [환경 설치와 원래 진단 재생성](../partner_diagnostics/protocol.md#실행-및-원자료)

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m beer_game.experiments.partner_followup probe
python -m beer_game.experiments.partner_followup offline
python -m beer_game.experiments.partner_followup robustness --seeds 4 5 6 7 8 --reps 256
python -m beer_game.experiments.partner_followup supply
python -m beer_game.experiments.partner_followup export
python -m beer_game.experiments.partner_followup.verify --output results/partner_followup/verification.json
python -m unittest discover -s tests
```

`logs/partner_followup/main/`의 `probe/`에는 같은 episode·시점·레이블에 대한 표현별 test 확률과 validation loss가 있다. `offline/`은 snapshot ID와 선택별 실제 발주량 및 독립 평가 draw 비용, `robustness/`는 seed·시간·snapshot별 비용, 외생 수요 seed, 초기화별 test 예측을 담는다. `supply/`는 창·타깃·모델·episode·시점별 예측과 실제값이다. `derived/`의 CSV는 snapshot별 비용·regret, A의 요약 지표 및 순위 일치다.
