# 실험 5 자동 후속 실행

[실험 설계 08](../../../../01_plans/08_실험설계_및_기존결과.md)과 [HC 기록 검토 5절](../../../../03_reports/실험5_HC01-HC12_규칙과_의존관계.md)의 비교 순서를 따른다. 공식 비교는 A와 E 두 조건이다. B부터 D까지는 같은 1차 응답을 이용해 각 단계에서 바뀐 결과를 채점한다. 순서에 따라 달라지는 누적 효과이므로 개별 HC 규칙의 독립 효과로 해석할 수 없다.

| 디렉터리 | Yun Dev-66 | ICG Dev-54 |
|---|---|---|
| 5_first_pass | 1차 응답에서 직접 추출 | 구조 검증을 통과한 1차 응답 |
| 5_B_basic | 기본 통계 처리 및 단위 해석 | V2 정리와 참조 검사 |
| 5_C_before_quote | 안전 검사 적용, 인용 복구 전 | B와 동일 |
| 5_C_after_quote | 인용 복구 후 | V2 인용 복구 후 |
| 5_D_refinement | 기존 근거에서 조건별 재검증 | 조건부 V3 |
| 5_bundle | HC-11 조건부 재검색까지 반영 | D와 동일 |

## 실행

Windows에서 `exp_plan_v8` 디렉터리를 기준으로 기존 가상환경을 사용한다. 아래 검증 명령은 추론 서버를 시작하지 않는다.

```powershell
$python = (Resolve-Path '../../attribution-eval-v1/.venv/Scripts/python.exe').Path
& $python -B -X utf8 stage5/test_stage5.py -v
& $python -B -X utf8 stage5/start.py --dry-run
& $python -B -X utf8 stage5/start.py --check --sequence <시퀀스ID> --search-run <검색실행ID>
```

실행 예약은 마지막 명령의 `--check`를 `--execute`로 바꿔 진행 중인 시퀀스에 한 번만 연결한다. 이미 예약된 작업에는 다시 실행하지 않는다. Windows 프로세스 핸들에 대기하며 동일 시퀀스 중복 예약은 차단된다. PC를 재부팅하면 자동 복구되지 않는다.

검색·예산·추론 강도·2×2 교차 비교를 수행하는 기존 프로세스가 정상 종료되면 같은 실행 잠금을 잡고 데이터, 코드, 결과 해시, 순위와 상위 실행 연결을 대조한다. 검증 실패 시 추론을 시작하지 않는다. 3번 공식 검색 1위와 그 예산 1위를 프로세스 내에서 승계한다. 추론 강도는 exp_config.py의 THINKING_STAR를 유지한다. 2×2 탐색 순위는 별도로 기록한다.

## 결과 확인

- `05_outputs/exp_plan_v8/follow5_<시퀀스ID>/status.json`에서 waiting, verifying, preparing, running, complete 또는 failed를 확인한다. 실행 경로는 준비 이후 output에 기록된다. 진행 이력은 history.jsonl, 오류는 process.log에 남는다.
- 실행 디렉터리 최상위의 checkpoint.jsonl은 문항별 최종 처리 직후 저장한다. 채점 완료 후 각 단계의 predictions.jsonl과 summary.json, 전체 stage_metrics.tsv와 changes.tsv를 생성한다.
- stage_metrics.tsv는 직전 단계 및 A 대비 주 지표 개선·회귀, 공통 수치 정답 집합 CAER, 발동 문항 수, 요청 수, 추가 시간과 토큰을 담는다. 상세한 지표별 개선·회귀 ID는 각 summary.json의 paired에 있다. 추가 비용을 합산할 때는 sent 및 added_* 열을 사용한다. overflow, failed_calls, truncated는 각 단계까지의 누적 건수다.
- changes.tsv의 changed는 직전 단계와 처리 결과가 다른지 나타낸다. 4번 대비 입력 변화와 원인은 predictions.jsonl의 context_changed와 context_change_reason에 기록한다.
- 6개 단계의 720행은 120문항의 반복 관측이다. 최초 요청은 문항당 한 번이며 D와 E에서 조건을 만족한 경우에만 더 요청한다. 모의 실행에서는 성능을 집계하지 않는다.
