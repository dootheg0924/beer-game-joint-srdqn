# Beer Game에서 미래 입고량 예측과 발주를 함께 학습하기

Warehouse는 재고가 부족할 때 얼마나 발주해야 할까? 이미 주문한 물량이 곧 도착한다면 발주를 줄일 수 있다. 하지만 Warehouse가 보는 것은 자기 재고와 주문·입고 기록뿐이다.

공급망 시뮬레이션 **Beer Game**에서 이 문제를 살펴봤다. **Joint-SRDQN**은 Warehouse의 미래 입고량 예측과 발주 정책을 함께 학습한다. 5개 seed에서 기간당 평균 공급망 비용은 기존 SRDQN보다 **6.7%** 낮았다.

[빠른 실행](#빠른-실행) · [실험 설계](docs/local_supply_auxiliary/protocol.md) · [상세 결과](docs/local_supply_auxiliary/results.md) · [발주 정책 분석](docs/local_supply_ordering/results.md)

## 거래처를 더 잘 알면 발주도 나아질까?

Beer Game에서 주문은 Retailer에서 Manufacturer 방향으로 올라가고, 상품은 반대 방향으로 이동한다. 주문과 배송에는 시간이 걸린다. 이 실험에서는 Warehouse만 발주를 학습하고, 나머지 세 단계는 각각 Base-stock 또는 Sterman 정책을 따른다.

```mermaid
flowchart LR
    C[고객] -->|주문| R[Retailer] -->|발주| W[Warehouse] -->|발주| D[Distributor] -->|발주| M[Manufacturer]
    M -->|배송| D -->|배송| W -->|배송| R -->|판매| C
    style W fill:#00796b,color:#fff,stroke:#00574d
```

처음에는 Warehouse의 관측 기록으로 Retailer와 Distributor의 내부 재고와 발주량을 복원하도록 학습했다. 학습에는 거래처의 실제 데이터가 필요했고, 초기 비교에서 평균 공급망 비용은 SRDQN보다 4.13% 높았다. [거래처 상태 복원 실험](docs/rq1/report.md)

그래도 거래처 정책에는 발주에 유용한 정보가 있었다. 같은 상태에서 거래처 정책만 바꿔 비교했을 때, 기대 비용이 가장 낮은 발주 후보가 하나도 겹치지 않는 경우가 Retailer에서 50.3%, Distributor에서 78.1%였다. 기존 SRDQN의 내부 표현에서도 Distributor의 정책을 구분할 수 있었다(ROC-AUC 0.975). [거래처 정책 진단](docs/partner_diagnostics/results.md) · [SRDQN 표현 분석](docs/partner_followup/results.md)

## Warehouse가 직접 확인할 수 있는 입고량을 예측한다

다음 발주를 결정하려면 **언제 얼마나 입고될지**가 중요하다. Warehouse는 물량이 도착하면 실제 입고량을 직접 기록할 수 있다. 그래서 거래처 상태 복원에서 Warehouse의 미래 입고량 예측으로 보조 학습 목표를 바꿨다.

```mermaid
flowchart LR
    H["Warehouse 관측 이력<br/>최근 10기간"] --> E["Encoder<br/>16차원"]
    H --> Q["Q-network"]
    E --> Q --> A["발주 조정량"]
    E --> P["입고량 예측<br/>학습 시 사용"]
    P --> N["Near<br/>1~4기간 뒤 누적 입고량"]
    P --> F["Far<br/>5~8기간 뒤 누적 입고량"]
    style E fill:#00796b,color:#fff,stroke:#00574d
```

발주 시점의 관측 이력을 Replay Buffer에 저장하고, 실제 입고가 기록되면 과거 기록에 Near와 Far의 누적 입고량을 채운다. 학습에는 관측이 끝난 구간만 사용한다. **Joint-SRDQN**에서는 발주 가치를 학습하는 TD loss와 입고량 예측 loss가 같은 Encoder를 갱신한다. 평가 시에는 관측 이력과 Encoder 출력으로 발주를 결정한다.

$$
L_{Joint} = L_{TD} + 0.1 \times \frac{L_{Near} + L_{Far}}{2}
$$

## 예측이 정확할수록 비용도 낮아질까?

**Detached-SRDQN의 입고량 예측 오차가 가장 작았고, Joint-SRDQN의 공급망 비용이 가장 낮았다.** 두 모델의 차이는 TD loss가 Encoder에 전달되는지에 있다. Matched-SRDQN까지 포함한 세 모델은 추론 시 구조와 파라미터 수가 같다.

| 모델 | Encoder 학습 신호 | Near RMSE | Far RMSE | 기간당 평균 비용 ± 표준편차 |
| --- | --- | ---: | ---: | ---: |
| SRDQN | 추가 Encoder 없음 | — | — | 20.60 ± 1.63 |
| Matched-SRDQN | TD | — | — | 21.35 ± 3.63 |
| Detached-SRDQN | 입고량 예측 | **1.93** | **2.27** | 23.00 ± 3.85 |
| Joint-SRDQN | TD와 입고량 예측 | 2.15 | 2.36 | **19.21 ± 3.10** |

![왼쪽은 모델별 최종 비용과 seed 분포, 오른쪽은 학습 시점별로 각 seed의 최저 검증 비용을 평균한 값](docs/figures/performance.png)

Joint는 5개 seed 모두에서 Detached보다 비용이 낮았다. 같은 seed의 SRDQN과 비교하면 5개 중 4개에서 비용이 낮았고, 평균 차이는 −1.39였다(95% 신뢰구간 [−6.46, 3.68]). RMSE는 각 정책이 실제로 방문한 궤적에서 측정했다. [Seed별 비용](results/local_supply_auxiliary/final_seeds.csv) · [모델 간 비용 차이](results/local_supply_auxiliary/paired.csv) · [입고량 예측 오차](results/local_supply_auxiliary/forecast_models.csv)

<details>
<summary>실험 설정</summary>

- **관측과 발주** · 최근 10기간의 미처리 주문, 보유 재고, 미입고 발주량, 직전 입고량, 이번에 받은 주문량을 사용한다. 이번에 받은 주문량에 −2부터 2까지의 조정량을 더하고, 결과가 음수면 0을 발주한다.
- **수요와 비용** · 고객 수요는 매 기간 0, 1, 2가 같은 확률로 발생한다. 모든 단계에 단위당 보유 비용 2를 적용하고, Retailer에만 단위당 미처리 주문 비용 2를 적용한다. 평가 비용은 네 단계의 총비용을 100기간으로 나눈 값이다.
- **학습과 평가** · 각 모델을 seed별로 5,000 episode 학습하고 검증 비용이 가장 낮은 checkpoint를 선택했다. 새 수요 경로 256개와 거래처 정책 조합 8개를 교차해 최종 평가 40,960 episode를 실행했다.

</details>

## 발주와 재고는 어떻게 달라졌나?

![왼쪽은 20기간 단위로 본 Warehouse 평균 보유 재고, 오른쪽은 동일 상태에서 재고 위치별로 비교한 평균 발주량](docs/figures/operations.png)

**재고 추이** · 별도의 수요 경로에서 Joint를 평가했을 때, Warehouse의 평균 보유 재고는 SRDQN 대비 1.53에서 1.13으로 26.2% 줄었고, 평균 미처리 주문은 6.13과 6.14로 비슷했다. 재고 격차는 마지막 20기간에 가장 컸고, 이 평가에서 전체 비용 절감액의 55.9%가 Warehouse에서 발생했다. [기간별 집계](results/supply_when_where/experiment_a/time_window_costs.csv)

**발주 행동** · 두 정책에 같은 상태 7,680개를 제시했을 때 Joint는 SRDQN보다 모든 재고 위치 구간에서 평균 발주량이 적었다. 재고 위치(inventory position)는 보유 재고에 미입고 발주량을 더하고 미처리 주문을 뺀 값이다. 재고 위치가 8~11일 때 평균 발주량은 SRDQN 0.94, Joint 0.58이었다. [동일 상태 발주 비교](docs/local_supply_ordering/results.md)

## 빠른 실행

Linux x86-64, Python 3.12, CPU 환경 기준이다. 저장소 루트에서 uv로 환경을 만들고 기본 수요 데이터를 압축 해제한다. [uv 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)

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
| Phase 2 벤치마크 실행 | [환경 설정과 실행 명령](docs/phase2/protocol.md) · [All-BS 및 검증 결과](docs/phase2/results.md) |
| Phase 2.5 baseline calibration | [학습 설정과 실행 명령](docs/phase25/protocol.md) · [학습 곡선과 예산 비교](docs/phase25/results.md) |
| Phase 3 공급 표현 학습 | [타깃·용량 실험 프로토콜](docs/phase3/protocol.md) · [검증 및 실험 결과](docs/phase3/results.md) |
| 초기 실험 재현 | [기존 SRDQN](docs/srdqn-baseline.md) · [거래처 상태 복원](docs/rq1/reproduction.md) · [정책 진단](docs/partner_diagnostics/protocol.md) |

저장소에는 수요 데이터와 집계 결과가 포함된다. 학습한 가중치와 개별 실행 로그는 로컬에서 생성한다. 결과 파일의 코드 해시는 실험 당시 버전을 기록한 값이다.

이 프로젝트는 OptMLGroup의 SRDQN 구현을 확장했으며 BSD 3-Clause License를 따른다. [원본 코드](https://github.com/OptMLGroup/DeepBeerInventory-RL) · [원 논문](https://doi.org/10.1287/msom.2020.0939) · [라이선스](LICENSE)
