# Beer Game에서 미래 입고량 예측과 발주를 함께 학습하기

창고에 재고가 부족해도 이미 주문한 물량이 곧 도착한다면 추가 발주를 줄이는 편이 유리할 수 있다. 그런데 거래처의 재고와 출하 계획을 볼 수 없다면, 지금 얼마나 주문해야 할까?

이 프로젝트는 공급망 시뮬레이션 **Beer Game**에서 창고가 직접 관측한 주문과 입고 기록으로 이 문제를 푼다. **Joint-SRDQN**은 앞으로 들어올 물량을 예측하면서 공급망 전체 비용을 낮추는 발주 정책을 함께 학습한다. 거래처가 내부 정보를 따로 제공할 필요가 없다.

5개 학습 seed에서 Joint-SRDQN의 기간당 평균 공급망 비용은 **19.21**로, 기존 SRDQN의 **20.60**보다 **6.7%** 낮았다. 입고량을 가장 정확히 예측한 모델은 Detached-SRDQN이었지만, 이 모델의 평균 비용은 23.00으로 가장 높았다.

![왼쪽은 모델별 최종 비용과 학습 seed 5개의 분포, 오른쪽은 학습 중 각 시점까지의 최저 검증 비용 평균](docs/figures/performance.png)

[빠른 실행](#빠른-실행) · [실험 설계](docs/local_supply_auxiliary/protocol.md) · [상세 결과](docs/local_supply_auxiliary/results.md) · [발주 정책 분석](docs/local_supply_ordering/results.md)

## Warehouse가 내리는 결정

Beer Game에서는 고객 주문이 공급망을 따라 올라가고 상품은 반대 방향으로 이동한다. 주문과 배송에 시간이 걸리므로 오늘의 발주가 여러 기간 뒤의 재고와 비용에 영향을 준다.

```mermaid
flowchart LR
    C[고객] -->|주문| R[Retailer] -->|발주| W[Warehouse] -->|발주| D[Distributor] -->|발주| M[Manufacturer]
    M -->|배송| D -->|배송| W -->|배송| R -->|판매| C
    style W fill:#00796b,color:#fff,stroke:#00574d
```

학습하는 곳은 **Warehouse 한 곳**이다. 나머지 세 단계는 각각 Base-stock 또는 Sterman 정책을 사용한다. 고객 수요는 매 기간 0, 1, 2 중 하나가 같은 확률로 발생한다.

- **관측**은 최근 10기간의 미처리 주문, 보유 재고, 발주 후 아직 받지 못한 수량, 직전 입고량, 이번에 받은 주문량이다.
- **발주량**은 이번에 받은 주문량에 −2, −1, 0, 1, 2 중 하나를 더해 결정한다. 계산값이 음수면 발주하지 않는다.
- **평가 비용**은 네 단계의 재고 보유 비용과 미처리 주문 비용을 합한 뒤 100기간으로 나눈 값이다. 재고는 모든 단계에서 단위당 2, 미처리 주문은 Retailer에서만 단위당 2를 부과한다.

## 왜 미래 입고량을 예측하는가

초기에는 Retailer와 Distributor의 내부 재고와 발주량을 복원하도록 학습했다. 이 방법은 학습할 때 거래처의 실제 상태가 필요했고, [초기 실험](docs/rq1/report.md)에서 평균 비용도 SRDQN보다 4.13% 높았다. 초기 실험은 최종 비교와 평가용 수요 경로가 다르다.

거래처 정책 자체는 발주에 중요했다. 같은 공급망 상태에서 거래처 정책만 바꾸자 기대 비용이 가장 낮은 발주량이 Retailer 실험의 **50.3%**, Distributor 실험의 **78.1%**에서 달라졌다. 한편 기존 SRDQN의 내부 표현만으로도 Distributor 정책을 구분할 수 있었다([ROC-AUC 0.975](docs/partner_followup/results.md)). 그래서 [거래처 정책 진단](docs/partner_diagnostics/results.md) 이후에는 발주 시점에 필요한 정보인 **언제 얼마나 입고될지**에 집중했다.

```mermaid
flowchart LR
    H["Warehouse 관측 이력<br/>10기간 × 5개 변수"] --> E["Encoder<br/>16차원"]
    H --> Q["Q-network"]
    E --> Q --> A["발주 조정량 선택"]
    E --> P["입고량 예측<br/>학습 시에만 사용"]
    P --> N["Near · 1~4기간 뒤"]
    P --> F["Far · 5~8기간 뒤"]
    style E fill:#00796b,color:#fff,stroke:#00574d
```

발주 시점에 관측 이력을 Replay Buffer에 저장한다. 이후 Warehouse가 실제 입고량을 확인하면 과거 기록에 두 구간의 누적 입고량을 채운다. 직전 기간의 입고량을 관측하므로 시점 t의 Near는 t+5, Far는 t+9에 완성된다. 학습에는 관측이 끝난 구간만 사용한다.

Joint-SRDQN은 발주 가치를 학습하는 TD loss와 입고량 예측 오차를 함께 줄인다. 두 신호가 같은 Encoder를 갱신하므로 발주 결과도 어떤 정보를 남길지에 영향을 준다. 실제 발주 시에는 예측 모듈을 떼고 관측 이력과 Encoder 출력으로 행동을 고른다.

$$
L_{Joint} = L_{TD} + 0.1 \times \frac{L_{Near} + L_{Far}}{2}
$$

## 예측이 정확할수록 비용도 낮아질까?

| 모델 | Encoder 학습 신호 | Near RMSE | Far RMSE | 평균 비용 ± 표준편차 |
| --- | --- | ---: | ---: | ---: |
| SRDQN | 추가 Encoder 없음 | — | — | 20.60 ± 1.63 |
| Matched-SRDQN | TD | — | — | 21.35 ± 3.63 |
| Detached-SRDQN | 입고량 예측 | **1.93** | **2.27** | 23.00 ± 3.85 |
| Joint-SRDQN | TD와 입고량 예측 | 2.15 | 2.36 | **19.21 ± 3.10** |

추가 Encoder가 있는 세 모델은 추론 시 구조와 파라미터 수가 같다. Detached는 발주 학습의 gradient가 Encoder로 흐르지 않게 막는다. Joint는 Detached보다 두 구간의 예측 오차가 컸지만 5개 seed 모두에서 비용이 낮았다. 각 정책이 실제로 방문한 상태에서 예측 오차를 측정했으므로 두 모델의 예측 대상도 일부 다르다.

각 모델을 seed별로 5,000 episode 학습하고 검증 비용이 가장 낮은 checkpoint를 골랐다. 최종 평가는 새로운 수요 경로 256개와 거래처 정책 조합 8개를 교차해 총 40,960 episode를 실행했다.

**결과의 불확실성**도 크다. Joint는 SRDQN보다 5개 seed 중 4개에서 비용이 낮았지만, seed 7에서는 5.85 높았다. 같은 seed끼리 계산한 비용 차이의 평균은 −1.39이고 95% 신뢰구간은 [−6.46, 3.68]이다. 새로운 seed에서도 비용이 줄어든다고 단정하기에는 표본이 작다.

[Seed별 비용](results/local_supply_auxiliary/final_seeds.csv) · [모델 간 비용 차이](results/local_supply_auxiliary/paired.csv) · [입고량 예측 오차](results/local_supply_auxiliary/forecast_models.csv) · [검증 곡선 원자료](results/local_supply_auxiliary/validation_curve.csv)

## 비용은 어디서 줄었나?

![별도 수요 경로에서 20기간 단위로 본 Warehouse 평균 재고와 동일한 상태에서 재고 위치별로 비교한 평균 발주량](docs/figures/operations.png)

**재고 추이** · 학습을 마친 모델을 별도 수요 경로 256개에서 다시 평가했다. Joint의 평균 보유 재고는 SRDQN 대비 **1.53에서 1.13으로 26.2% 감소**했다. 특히 마지막 20기간에 격차가 컸다. 평균 미처리 주문은 6.13과 6.14로 비슷했다. 이 평가에서 전체 비용 절감액의 55.9%는 Warehouse에서 발생했다. [기간별 집계](results/supply_when_where/experiment_a/time_window_costs.csv)

**발주 행동** · 두 정책에 같은 상태 7,680개를 제시했을 때 Joint는 모든 재고 위치 구간에서 평균 발주량이 적었다. 재고 위치는 보유 재고에 미입고 발주량을 더하고 미처리 주문을 뺀 값이다. 예를 들어 8~11 구간의 평균 발주량은 SRDQN 0.94, Joint 0.58이었다. [발주량 비교](results/local_supply_ordering/b_conditions.csv)

이 중 1,920개 상태에서는 첫 발주만 각 모델이 고르고 이후에는 모두 SRDQN을 따르게 했다. Joint가 고른 첫 발주의 **24기간 누적 비용**은 평균 1.88 낮았다. 95% 신뢰구간은 [−9.16, 5.41]이다. 이 비교는 첫 발주 한 번의 영향을 추정하므로 위의 기간당 비용과 단위가 다르다. [행동별 비용 분석](docs/local_supply_ordering/results.md)

## 빠른 실행

Linux x86-64, Python 3.12, CPU 환경 기준이다. 저장소 루트에서 [uv](https://docs.astral.sh/uv/)로 환경을 만들고 기본 수요 데이터를 압축 해제한다.

```bash
uv venv --python 3.12
uv pip sync --python .venv/bin/python --require-hashes --only-binary :all: requirements-lock.txt
source .venv/bin/activate
python -m zipfile -e datasets/data.zip .
python -m unittest discover -s tests
```

다음 명령으로 네 모델의 학습부터 평가까지 짧게 실행할 수 있다. 요약 파일은 `logs/local_supply_auxiliary/smoke_summary/`에 생성된다. 위 표를 재현하려면 [전체 학습 및 평가 절차](docs/local_supply_auxiliary/protocol.md)를 따른다.

```bash
python -m beer_game.experiments.local_supply_auxiliary prepare
python -m beer_game.experiments.local_supply_auxiliary smoke --jobs 2
```

학습 없이 저장된 CSV로 이 문서의 그래프를 다시 그리려면 `python -m scripts.readme_figures`를 실행한다.

## 코드와 실험 자료

| 목적 | 코드 및 문서 |
| --- | --- |
| 공급망의 주문·배송 규칙 확인 | [시뮬레이터](beer_game/simulator/) · [관측 시점과 비용 계산](docs/partner_diagnostics/audit.md) |
| Joint-SRDQN 구현 확인 | [모델](beer_game/experiments/local_supply_auxiliary/model.py) · [Replay Buffer](beer_game/experiments/local_supply_auxiliary/replay.py) · [학습](beer_game/experiments/local_supply_auxiliary/train.py) |
| 실험 결과 확인 | [모델 비교](results/local_supply_auxiliary/) · [운영 지표와 거래처 정책 전환](docs/supply_when_where/results.md) · [동일 상태 발주 비교](results/local_supply_ordering/) |
| 초기 실험 재현 | [기존 SRDQN](docs/srdqn-baseline.md) · [거래처 상태 복원](docs/rq1/reproduction.md) · [정책 진단](docs/partner_diagnostics/protocol.md) |

저장소에는 수요 데이터와 집계 결과가 포함된다. 학습한 가중치와 개별 실행 로그는 로컬에서 생성한다. 결과 파일의 코드 해시는 실험 당시 버전을 기록한 값이다.

[OptMLGroup의 SRDQN 구현](https://github.com/OptMLGroup/DeepBeerInventory-RL)을 확장했다. 원 논문은 [A Deep Q-Network for the Beer Game](https://doi.org/10.1287/msom.2020.0939)이며 코드는 [BSD 3-Clause License](LICENSE)를 따른다.
