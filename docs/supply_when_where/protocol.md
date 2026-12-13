# Joint 공급 예측의 운영 이질성과 정책 전환 프로토콜

재현하려면 본 실험에서 생성한 20개 checkpoint와 40,960개 final episode 원자료가 필요하다. 출발점의 20개 episode 아카이브에는 비용과 예측은 있으나 기간별 물류는 없다. 새 실험에서 정적 및 전환 궤적을 같이 수집한다. [기존 실험](../local_supply_auxiliary/results.md) · [로컬 정보와 물류 시점](../partner_diagnostics/audit.md)

## 작업 단위

1. 기준·입력 감사 및 분석 프로토콜 고정.
2. 기존 final 원자료의 조합·단계·거래처별 재집계와 공개 결과 대조.
3. 기간 50의 정책 개입과 frozen 시계열 수집 구현. 전환 전 물리 상태, pipeline 보존, scalar 대조, 예측 시점 검증.
4. 새로운 256개 공통 수요 경로에서 20개 checkpoint로 8개 static 및 16개 switching 조건 평가.
5. Experiment A의 시간·운영 상태·예측 오차, Experiment B의 절대 비용·추가 비용·시나리오 상호작용 집계.
6. 재현 확인, 결과 및 검증 보고서, 그림 생성.

## 조건과 사전 지표

- Frozen Mixed, Supply matched, Supply joint, Supply detached의 seed 4–8을 사용한다. Warehouse는 기존 10×5 로컬 history만 입력받는다. Greedy 평가 중 최적화와 모델 선택을 수행하지 않는다.
- 기존 RQ1의 네 단계, 100기간, iid customer demand Uniform {0,1,2}, 원 비용, 시작값, 리드타임을 유지한다. 거래처 조합 문자는 Retailer·Distributor·Manufacturer 순서다. 새로운 수요 seed는 `2026121214`다.
- A의 primary 대비는 Joint − Matched 및 Joint − Mixed의 전체 평균과 Distributor S − B 상호작용이다. 조합·시점·수요는 공통 외생 조건이다. 재고·발주·입고·출하 상태는 각 정책이 방문한 궤적에서 요약한다. 기간은 0–19, 20–39, 40–59, 60–79, 80–99다.
- B는 Retailer 또는 Distributor의 B→S·S→B를 기간 50 해당 파트너 발주부터 적용한다. 다른 두 거래처의 네 조합을 모두 포함한다. 동일 시작 조합의 static에서 분기하므로 개입 전 모든 상태와 pipeline이 공통이다. 주요 대비는 대상별 Joint − Matched의 `(switch − static)`이다. 전환 조건의 절대 비용에서 같은 대비도 별도로 계산한다. 기간은 0–49, 50–59, 60–69, 70–79, 80–99다.
- Seed 내에서 수요 경로와 관련 조합을 균등 평균한 뒤 모델을 짝짓는다. 공식 95% 구간은 학습 seed 5개의 Student t 구간이다. 비교의 부호, 표준편차 및 비용 차이가 음수인 seed 수를 남긴다. 다수의 조건별 비교는 기술적·탐색적 결과다.
- 당기 출하 제약은 opening backlog + 당기 도착 주문이 opening on-hand + 당기 실제 입고보다 큰 경우다. 이 지표는 당기 결과를 사용한다. 의사결정 상태는 opening backlog > 0, on-hand = 0, OO > 0이면서 지난 기간 입고 0으로 구분한다. 높은 재고는 기존 Warehouse Base-stock 기준인 opening on-hand ≥ 8이다.
- Near와 far의 정답 기간은 각각 origin +1…+4 및 +5…+8이다. 마지막 기간의 입고는 terminal next observation에서 확인한다. 전환 전 origin의 창은 전체 기간이 전환 전인지, 전환을 가로지르는지, 전환 이후에만 놓이는지 구분한다. 회복 시간 단일 임계치 대신 period별 비용·행동·입고 차이를 제공한다.

## 원자료, 대비 및 재현

- 새 수요 경로의 SHA-256은 bundled Uniform 학습·테스트, RQ1 validation·final·prediction train, Local Supply validation·final, 이전 smoke/보류 후보, partner diagnostics 공통 경로 및 follow-up warm-up 궤적에서 가능한 100기간 연속 창과 대조했다. 경로는 특정 checkpoint나 시나리오별로 재생성하지 않는다.
- A1은 기존 episode CSV와 20개 NPZ의 동일 키를 대조한다. 각 조합의 256개 경로를 평균하고, 거래처 B/S별 네 조합을 동일 가중한다. 상호작용의 방향은 S 그룹의 모델 짝차이에서 B 그룹의 모델 짝차이를 뺀 값이다. Warehouse 발주 분산은 분석 범위 안에서 2차 모멘트 − 평균²로 계산한다.
- A2 신규 static의 모든 period와 5개 시간 구간은 같은 외생 조건 아래 비교한다. 상태별 방문률·조건부 비용은 모델별 기술 통계다. 여러 상태 플래그는 같은 기간에 참일 수 있다. 공급 예측은 head별 유효 target에 대한 RMSE·MAE·bias(예측−실제)를 계산한다. 실현 입고 0, 1–7, 8 이상을 따로 분류한다. 입고 증가 분류는 target 창의 합이 바로 앞 4기간의 합보다 4단위 이상 큰 경우다. 앞 4기간이 완전한 행만 증가 분류에 포함한다. 조건별 평균은 유효 표본이 있는 seed별 지표의 산술평균이다. Episode RMSE와 비용의 관계는 조합별 평균을 제거한 seed 내 Pearson 상관이다.
- B의 `cost`와 `cumulative_cost`는 t=50–99의 기간당 평균 및 50기간 누적이다. `episode_cost`는 100기간 평균이며 `pre_cost`는 t=0–49 평균이다. `switch`는 실제 전환 조건, `static`은 같은 초기 조합의 무전환 대조, `incremental`은 두 값의 짝차이다. `switching_paired.csv`에서 reference가 있는 행은 그 값을 다시 두 모델 사이에서 짝지은 차이다. 최초 조합의 맥락 대비는 두 전환 대상을 평균한 뒤 BBB를 기준으로 두고, 대상별 미전환 파트너 맥락은 방향 두 개를 평균한 뒤 BB를 기준으로 둔다. 초기 조합을 바꾸면 방향의 구성도 달라질 수 있다. 모든 대비는 같은 학습 seed·수요 경로에서 연결된다.
- 정확한 출현 시점은 실제 입고와 로컬 `AS[t−1]` 채널을 별도 측정한다. 최초 차이 표에는 차이가 생긴 episode의 비율과 그 episode에서 최초로 차이가 난 시점의 최솟값·중앙값을 기록한다. 전환으로 인해 예약된 t=50 입고나 Warehouse t=50 관측은 바뀌지 않는다.
- 원자료는 `logs/supply_when_where/trajectories/<method>-s<seed>.npz`에 저장한다. `static_` 행은 조합-major/경로-minor, `switch_` 행은 시나리오-major/경로-minor다. `coupled`는 분기마다 재사용한 static 행이다. 시점 및 예측 창의 첫·마지막 target 기간, 로컬 관측, 조정량, 모든 단계의 opening/closing IL·OO, 발주·입고·출하, 당기·누적 비용, 전환 직전 Warehouse history와 pending AO·AS가 포함된다. 예측이 있는 모델에서만 예측·실제값·mask·오차를 저장한다. `derived/`에는 기존 final의 경로별 짝차이 CSV, 신규 static 및 switching의 경로별 기간 평균 NPZ와 시간별 seed 평균 NPZ가 있다.

기존 CPU 환경과 이전 분석의 SciPy 의존성을 사용한다. 각 phase는 저장소 루트에서 실행한다. `prepare`는 체크포인트와 수요를 검증하고, 동일 `--raw`에서 `collect`를 다시 실행하면 완료된 궤적을 재사용한다. 예측 모델과 물류 평가는 원래 CPU 설정을 사용한다.

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=1 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
module=beer_game.experiments.supply_when_where
python -m "$module" a1
python -m "$module" prepare
python -m "$module" smoke --jobs 3
python -m "$module" collect --jobs 3
python -m "$module" verify
python -m "$module" export
python -m unittest discover -s tests
```

`--prior`는 Local Supply 원자료 디렉터리, `--raw`는 궤적, `--summary`는 compact 표·그림 경로를 지정한다. `export`는 체크포인트를 실행하지 않고 이미 저장된 궤적으로 집계한다. 최종 20개 궤적의 SHA-256과 원래 체크포인트 식별자는 manifest로 연결한다. [설정](../../results/supply_when_where/run.json) · [체크포인트](../../results/supply_when_where/checkpoint_manifest.json) · [수요](../../results/supply_when_where/demand_manifest.json) · [궤적](../../results/supply_when_where/trajectory_manifest.json)
