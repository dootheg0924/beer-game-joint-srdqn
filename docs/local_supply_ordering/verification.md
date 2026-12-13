# 실행과 검증

기존 seed 4–8의 학습을 마친 모델 20개를 복원했다. 학습 run과 optimizer update는 0건이다. B/C 본 평가 62.85초, 독립 공급 맥락 11.63초, 검증 24.41초, 최초 export 12.16초가 걸렸다. 본 평가와 공급 맥락은 로컬 CPU 프로세스 3개를 사용했다. [실행 설정](../../results/local_supply_ordering/design.json) · [결과](results.md)

| 확인한 항목 | 결과 |
| --- | --- |
| 기존 checkpoint·final 원자료 | 공개 lock과 검증 최저 비용 epoch에서 20개 체크포인트를 대조했다. 기존 final 40,960 episode의 물류 통계, 비용, 해당 모델의 공급 예측 배열을 정확히 재현했다. |
| Snapshot과 이력 | scalar 개시 상태 80개에서 IL, OO, 로컬 history, 최근 입고와 실행 주문이 일치했다. 네 모델의 총 31,040개 공통 상태 Q 벡터를 재추론해 대조했다. Frozen 모델의 가중치와 replay 상태는 평가 전후에 일치했다. |
| Factual branch·clipping | scalar branch 800개에서 4개 단계의 누적 비용이 일치했다. 모든 저장 snapshot에서 실제 주문이 같은 조정량 후보의 비용 배열이 정확히 같았다. |
| CRN과 held-out regret | 대안 주문이 외생 draw를 공유한다. 수요 key와 리드타임 key, 선택과 평가의 seed 집합을 대조했다. Mixed와 Joint 민감도 분석은 해당 수요·시점·draw에서 같은 키를 썼다. Reference 선택과 held-out regret을 아카이브에서 다시 계산했다. |
| 독립 공급 맥락 | near/far 결과 60개를 원래 scalar 모델로 대조했다. 공급 맥락 seed와 행동 비용의 수요·리드타임 seed가 겹치지 않았다. |
| 수요 분리 | 신규 패널 256개는 서로 고유하고 기존 78,744개 고유 수요 경로와 겹치지 않았다. Warm-up 경로는 모든 100기간 창을 검사했다. |
| 독립 재실행 | Seed 4의 본 평가와 공급 맥락 shard를 별도 경로에서 새로 계산해 두 파일의 바이트가 일치했다. 독립 재집계에서 CSV·JSON·PDF·PNG 36개가 바이트 단위로 일치했다. |
| 테스트 | 전체 27개가 통과했다. 새 테스트는 clipping된 후보의 합치기, 배치 분할과 CRN의 일치, 음수 regret 보존을 확인한다. |

[독립 재실행과 실측 시간](../../results/local_supply_ordering/execution.json) · [Seed별 검증 JSON](../../results/local_supply_ordering/verification.json) · [수요와 SHA-256](../../results/local_supply_ordering/demand_manifest.json) · [체크포인트와 SHA-256](../../results/local_supply_ordering/original_checkpoints.json) · [추가 테스트](../../tests/test_local_supply_ordering.py)

## 실행 및 재개

저장소 루트에서 기존 CPU 환경과 seed 4–8 체크포인트를 사용한다. CLI는 기존 checkpoint를 만들지 않고 지정한 경로에서 읽는다. [기존 환경 및 체크포인트 규약](../local_supply_auxiliary/protocol.md#새-split과-재현)

```bash
source .venv/bin/activate
module=beer_game.experiments.local_supply_ordering
python -m "$module" prepare
python -m "$module" smoke --jobs 2
python -m "$module" verify --jobs 2
python -m "$module" policy --jobs 3
python -m "$module" context --jobs 3
python -m "$module" verify --jobs 3
python -m "$module" export
python -m unittest discover -s tests
```

`prepare`는 기존 체크포인트와 수요 경로를 잠근다. `policy` 및 `context`를 같은 `--root`에서 다시 실행하면 검증 가능한 완성 seed shard를 재사용한다. 중단된 seed는 해당 단계에서 seed 처음부터 실행한다. 개별 작업은 `policy-one --case 4` 또는 `context-one --case 4`로 실행할 수 있다. 본 실험의 `policy` 단계는 로컬 tmux 세션에서 돌렸고 exit 상태는 `policy-exit`에 기록했다.

| 경로 | 원자료 |
| --- | --- |
| `logs/local_supply_auxiliary/main/<method>-s<seed>/<best>/network.*` | 원래 validation-selected checkpoint. 정확한 경로는 공개 manifest의 `checkpoint` 필드에 있다. |
| `logs/local_supply_ordering/demand.npy`, `demand_manifest.json` | 256개 고정 패널, 원본 데이터 해시 및 경로별 해시. |
| `logs/local_supply_ordering/policy/s<seed>.npz` | 공통 snapshot, AO/AS pipeline, 10×5 history, Q 점수, 실제 발주와 조정량, continuation별 MC draw seed·4단계 비용·선택 비용·regret. `primary_row`, `sensitivity_row`는 공통 상태 테이블의 행 인덱스다. |
| `logs/local_supply_ordering/context/s<seed>.npz` | 별도 공급 RNG seed, 공통 조정량 0 이후 near/far 표본과 평균. `row`로 primary 상태에 연결한다. |
| `logs/local_supply_ordering/smoke/`, `jobs/` | 간소화된 검증 결과 및 seed별 실행 로그. |
| `results/local_supply_ordering/` | CSV·JSON 집계, PNG 및 벡터 PDF 12종. `*_by_seed.csv`에는 seed별 행 수와 평균, `*_conditions.csv`에는 seed 평균과 SD·95% 구간·표시 여부가 있다. |
