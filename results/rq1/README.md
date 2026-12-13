# RQ1 결과 자료

[RQ1 통합 해석](../../docs/rq1/report.md)에서 주장을 먼저 읽고 아래 표와 그림에서 해당 근거를 확인할 수 있다.

| 근거의 역할 | 파일 | 해석 단위 |
| --- | --- | --- |
| **주 비용 비교** | [짝차이·95% 구간](main/paired_costs.csv) · [seed 및 조합별 비용](main/seed_costs.csv) · [비용 비교 그림](main/paired_and_stage_costs.png) | 동일 seed·조합·경로에서 평가한 AM−대조군. `role=primary`는 장기 신규 최종 평가, `exploratory`는 초기 평가다. |
| **학습량과 선택** | [같은 장기 스케줄의 1,200·5,000 비교](learning/budget_checkpoints.csv) · [장기 검증 곡선](learning/long_validation.png) · [초기 검증 곡선](learning/legacy_validation.png) | 검증 비용이다. `raw_cost`는 해당 시점, `best_so_far`는 그때까지의 검증 최솟값을 seed별로 구한 뒤 평균한 값이다. |
| **예측 성능** | [평균·Ridge·AM의 오차와 skill](prediction/reconstruction.csv) · [예측 오차와 비용의 상관](prediction/error_cost_correlations.csv) | 각 거래처와 타깃의 실제 물리 단위. 예측 오차와 비용 상관은 seed×조합 평균을 제거한 episode 단위다. |
| **운영 지표 및 이질성** | [단계별 비용·재고·발주](operations/stage_metrics.csv) · [조합 및 Distributor 유형별 짝차이](operations/subgroup_differences.csv) · 장기 궤적 [BBB](operations/final_trajectory_BBB.png) · [SSS](operations/final_trajectory_SSS.png) | 단계별 지표는 각 연구의 조합·경로·seed 전체 평균이다. 하위집단 짝차이는 AM−Mixed이며 seed별로 제시한다. |
| **Oracle과 환경 점검** | [초기 Oracle−Mixed](reference/oracle_costs.csv) · [고정 정책 단계별 결과](reference/fixed_policy_metrics.csv) | Oracle은 실제 상태를 관측하는 정보 참고군이다. 고정 정책 표는 시뮬레이터 진단에 쓰였다. |
| **실행 추적** | [장기 프로토콜·수요 경로 해시](learning/locked_protocol.json) · [파일럿](learning/pilot_results.csv) · [장기 실행별 선택·시간](learning/long_runs.csv) · [학습 진단 그림](learning/long_diagnostics.png) | 체크포인트 선택, 데이터 분리 및 계산 예산을 확인한다. |

`study=early`는 학습 1,200 episodes, seed 4·5·6, `split=legacy_test`를 뜻한다. `study=long`은 학습 5,000 episodes, seed 4–8, `split=final`을 뜻한다. `combination=all`은 여덟 B/S 조합을 동일 가중한 값이다. 세 글자는 Retailer, Distributor, Manufacturer 순서다. 비용 단위는 단계별 또는 전체 공급망의 기간당 평균이다.

## 재생성

```bash
python -m beer_game.evaluation.report logs/rq1-followup results/rq1
```

이 명령은 기존 분석 CSV와 고정 정책 진단을 읽어 비교표·운영표·예측표·참고표 및 비용 비교 그림을 만든다. 학습·평가를 재실행하려면 두 실험의 명령을 사용한다. 체크포인트·에피소드별 CSV·원시 시계열은 `logs/rq1-complete/`와 `logs/rq1-followup/`에서 실행별로 찾을 수 있다. [재현 명령과 로그 스키마](../../docs/rq1/reproduction.md#실행-및-재현)
