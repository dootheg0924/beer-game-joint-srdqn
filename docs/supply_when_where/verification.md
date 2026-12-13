# Frozen 평가 검증

## 입력과 기존 결과 대조

- 원래 `final_selection.json`의 20개 항목을 각 run의 summary·검증 결과·checkpoint 해시와 대조했다. 한 모델·seed를 평가할 때 원래 선택 episode와 같은 가중치를 읽기 전용으로 복원했다. Scalar 평가와 대조하는 동안 TensorFlow 변수, 정규화 통계 및 replay에 변경이 있는지 검사했다.
- 신규 256개 전체 경로의 해시를 78,488개 과거 경로 및 길이 100 창의 고유 해시와 대조했다. 동일한 신규 경로를 모든 모델·seed·시나리오에 사용했다. [수요 명세](../../results/supply_when_where/demand_manifest.json) · [체크포인트 명세](../../results/supply_when_where/checkpoint_manifest.json)
- 기존 final 40,960개의 NPZ와 CSV가 일치했다. 이를 재집계한 조합 160행, seed 20행, 방법 4행, 짝비교 4행이 종전 공개 결과와 일치했다. 같은 경로에 20개 checkpoint를 다시 실행한 비용·단계별 비용·운영량과 보조 모델의 예측·target·mask도 원래 NPZ와 정확히 일치했다. 원래 경로에서 고른 추가 20개 scalar 사례에서 조정량·발주·입고의 기간 배열을 대조했다.

## 전환과 시점

- 전환 16개 시나리오는 t=50 opening snapshot을 같은 static 경로에서 복제한다. 재고, OO, AO·AS 큐와 Warehouse history는 정책 플래그를 바꾸기 전후에 정확히 일치했다. 신규 전환 81,920개와 각각의 static 대조군에서 t=0–49의 전체 물류·발주·비용, t=50의 Warehouse 관측·조정량·당기 입고가 일치했다.
- Scalar 참조를 각 checkpoint에 5개 적용했다. 정적, Retailer B→S와 S→B, Distributor B→S와 S→B를 각각 한 번 포함했다. 총 100개 사례, 10,000기간에서 각 기간의 네 단계 발주·입고·출하·IL·OO·비용 배열과 Warehouse 관측·조정량을 정확히 대조했다. 단일 경로와 배치 경로의 보조 예측 최대 절대차는 5.72×10⁻⁶이었다.
- 네 모델 smoke의 모든 배열을 같은 설정에서 재생했고, 128개 identity switch에서 추가 비용이 0이었다. 원래 simulator의 보존식과 당기 출하 제약식을 20개 궤적 아카이브에서 검사했다. 유효 정답 11,550,720개를 실제 기간별 입고 합으로 독립 재계산했고, 전환 시점을 가로지르는 예측 창과 terminal mask를 확인했다.
- 요약 시 단계별 비용 합과 기간 폭으로 가중한 구간 합이 전체 비용과 일치했다. 경로별 추가 비용 배열에서 두 대상의 Joint−Matched seed 대비 10개를 재계산했다. 전체 단위 테스트 25개와 기존 RQ1 결과 검사도 통과했다. [수치 검증 기록](../../results/supply_when_where/verification.json) · [테스트](../../tests/test_supply_when_where.py)

## 독립 재실행

새 디렉터리에서 같은 설정으로 20개 checkpoint의 전체 평가를 다시 실행했다. 정적 40,960개와 전환 81,920개의 결과를 담은 **NPZ 20개, 배열 940개가 바이트 단위로 일치**했다. 원자료에서 다시 내보낸 CSV와 PNG 26개도 최초 집계와 바이트 단위로 일치했다. [아카이브 SHA-256](../../results/supply_when_where/trajectory_manifest.json)

원래 실행을 완료한 뒤 같은 CPU 환경에서 아래 명령으로 별도 재실행을 대조할 수 있다.

```bash
module=beer_game.experiments.supply_when_where
raw=logs/supply_when_where
replay="$raw/replay"
mkdir -p "$replay"
cp "$raw"/{run.json,checkpoint_manifest.json,demand_manifest.json,demand.npy} "$replay/"
python -m "$module" collect --raw "$replay" --jobs 3
python -m "$module" verify --replay "$replay"
```
