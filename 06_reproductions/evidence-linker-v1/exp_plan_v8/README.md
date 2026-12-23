# Qwen 27B 실험 2~5

[실험 기준서](../../../01_plans/08_실험설계_및_기존결과.md) · [승계 설정](exp_config.py) · [통합 러너](run.py) · [검증 기록](DRY_RUN.md)

주 모델은 Qwen3.8-27B-UD-IQ4_XS 하나다. Yun Dev-66과 ICG Dev-54만 처리한다. 스크립트는 결과를 `05_outputs/exp_plan_v8/{dry|live}_<UTC>_<난수>/`에 새로 만든다. 기존 결과를 이어 쓰거나 덮어쓰지 않는다. 먼저 실행 모드를 명시해야 한다.

## 선택 A와 표 제외 대조군

기존 full 6조건은 그대로 둔다. `--no-table`은 우승 포맷 후보와 분리된 120건이다. full 결과의 각 L0 문항과 본문·메시지 해시를 대조한 후 L0 표 블록만 제거한다. 표 제목과 각주는 함께 빠지며 본문 속 표 언급, 그림 설명과 지시문은 남는다. ICG의 원래 입력 범위 안내 문구도 비교를 위해 그대로 유지한다. 표가 없어서 입력이 같았던 문항은 unchanged_ids로 집계한다.

아래는 exp_plan_v8 폴더에서 기존 32K 결과를 재사용하는 오프라인 명령이다.

```powershell
& ../../attribution-eval-v1/.venv/Scripts/python.exe -B -X utf8 run.py --experiment 2 --no-table --full-run live_20261219T011847_bb5a8a7c3e --dry-run --ctx-size 32768 --max-tokens 4096
```

실제 실행의 루트 summary.json에서 full_comparison은 기존 6조건과 No-Table을 함께 비교한다. all은 Yun 66 + ICG 54, l4_input_fit은 L4에서 입력 초과만 뺀 50 + 45건이다. 출력 잘림은 실패로 포함한다. 입력이 길었던 문항이 빠져 95건 결과만으로 전체 성능을 추정할 수 없다. 각 조건의 paired에는 L0·L4 대비 개선·회귀와 공통 수치 정답 CAER를 제공한다.

## GPU 없이 재검증

저장소 루트 PowerShell에서 아래 명령을 사용한다. 기존 가상환경의 파이썬과 로컬 Qwen 토크나이저 JSON이 필요하다. 토크나이저 파일이 없으면 중단한다.

```powershell
$repro = 'research/icg-clinical-numeric-attribution/06_reproductions'
$python = "$repro/attribution-eval-v1/.venv/Scripts/python.exe"
$runner = "$repro/evidence-linker-v1/exp_plan_v8/run.py"
& $python -B -X utf8 $runner --experiment all --dry-run --ctx-size 16384 --max-tokens 4096
& $python -B -X utf8 "$repro/evidence-linker-v1/exp_plan_v8/test_plan.py" -v
```

`--dry-run`은 추론 서버를 띄우지 않는다. 임베딩·리랭커를 불러오지 않고 R1~R4의 순위는 R0로 대체한다. 미확정 값은 이 프로세스에서만 Coord-Row, R0, 4096, low로 대체한다. 합성 응답을 사용하는 채점기 검사와 조건부 재추출 검사는 모델 예측과 분리한다. 실제 점수·생성 토큰·추론 시간은 null이다.

## 순차 실행과 승계

실제 3번 검색부터 `--parent-run <직전 실행 폴더명>`을 지정한다. 원문 6조건 → 검색 → 예산 → 강도 → 규칙 순이다. No-Table은 승계 경로 밖에 있다. 이전 실행의 설정·문항·결과 해시와 승계 값을 확인하고 기존 full은 config.json과 조건별 predictions.jsonl로 읽는다. 선택 A에서는 L4 초과가 12건 이상이어도 경고만 남기고 검색을 허용한다.

실제 모델 사용이 승인된 경우에만 개별 단계에서 `--dry-run`을 `--execute`로 바꾼다. `all`은 점검 전용이다. 단계마다 `exp_config.py`에서 확정한 변수의 후보 한 줄을 활성화한다. 다른 모델이나 분할을 넘기는 인자는 없다.

| 순서 | CLI 선택 | 선행 조건 | 비교 |
|---|---|---|---|
| 2 | `--experiment 2` | 기본 full | L0 → L2-L3 → L4 → LOO-4 → L4-Compact → Coord-Row |
| 3 검색 | `--experiment 3 --part search` | F_STAR | R0~R4, 4096 고정 |
| 3 예산 | `--experiment 3 --part budget` | F_STAR, R_STAR | 2048, 4096, 8192 |
| 4 | `--experiment 4` | F_STAR, R_STAR, BUDGET_STAR | off, low, medium, xhigh |
| 5 | `--experiment 5` | 앞 세 값과 THINKING_STAR | 1차 원응답, 채택 번들 |

5번의 기본 강도는 low이며 4번 결과에 따라 설정 또는 `--thinking`으로만 변경한다. 다른 단계에서 이 CLI 옵션은 차단한다. 2번에서 두 기준선 L0·L4와 성능 차이가 각각 1문항 이내이고 CAER가 악화되지 않는 후보의 압축률과 누락을 검토한 뒤 F_STAR를 확정한다. 러너는 검증 점수에 근거해 승자를 자동 선택하지 않는다.

선택 A에서는 동일 근거 재실행을 생략한다. 별도 재비교가 필요하고 2번 full에서 L4 초과가 12/120건 이상이면 EXP2_INPUT_MODE를 r0_matched로 설정하고 같은 문맥·출력 한도로 `--experiment 2 --full-run <기존_full_실행_폴더명> --confirm-matched`을 사용한다. 점검용 결과로 실제 전환을 허용하지 않는다. Stage-12 R0 순위에서 Coord-Row 표현과 4096 예산을 사용해 문항당 청크 묶음을 한 번 정한다. 6개 포맷에는 그 청크를 같은 문서 순서로 넣고 개별 포맷에 맞춰 절단하지 않는다. L4가 다시 초과할 수 있다. 이 모드에서는 L0를 1번에 재사용할 수 없다.

## 입력과 채점

- Yun은 `chat-sol-high-66-20261107/inputs/cases.json`으로 Dev-66을 선택한다. 2~4번은 `paper-aligned-v2/prepared/yun.jsonl`에 보존된 기존 지시문에서 논문 부분만 교체한다. 2번 L0는 공개 초록·결과 Markdown과 동일하다. 원본 YAML 지시를 유지하며 공식 평가기는 원문 응답, Direct EM은 구조화한 값을 받는다.
- ICG full은 원본 XML의 초록·결과, 해당 절의 그림 캡션, 전체 표와 각주를 포함한다. 원문 해시를 검사한다. ICG v7의 SD 역산 금지와 Locked-70 차단을 유지한다. L0·L2-L3·LOO-4는 빈 인용 배열, L4는 원래 node_id, L4-Compact는 단축 ID를 쓴다. Coord-Row는 기존 압축 문법의 [tN]과 [R,C]를 조합해 스키마의 tN:rR,cC로 인용한다. L4 응답은 원문 ID와 짧은 ID의 대응표로 채점기 입력만 변환한다.
- L2-L3는 행별 좌표·머리글·병합·각주를 담는다. L4는 그리드와 셀별 헤더 좌표, 원본 노드 ID를 담고 LOO-4는 node_id만 제외한다. L4-Compact와 Coord-Row는 기존 표 압축기를 사용한다. 문항별로 입력에 포함된 원본 표 단위로 토큰을 집계하므로 같은 논문을 여러 문항에서 사용하면 반복 집계한다.
- 3번은 Stage-12 청크의 원문과 표 구조를 보존한다. R0는 BM25, R1·R2는 MedCPT·Qwen의 순수 임베딩 점수로 outcome/design 순위를 70/30 RRF로 결합한다. R3·R4는 각 계열의 리랭커를 상위 20개에 적용한다. 입력 예산에는 지시문이 포함된다. R0는 기존 벤치마크별 질의와 Outcome·Design 별도 BM25 점수를 사용한다. 모든 검색 조건은 pack_context_v2로 설계 근거와 관련 본문을 함께 선택하고, 큰 표는 행 묶음 단위로 선택한다. 실제 프롬프트가 넘치면 예산을 줄여 다시 패킹한 뒤 필요한 경우 보호되지 않은 청크부터 제외한다. selected_cells는 직렬화 전 선택한 원본 셀 좌표다.
- 5번은 인용과 근거 필드가 필요한 Yun grounded 프롬프트를 두 조건에 공통 적용한다. 1차 응답의 직접 기입 필드와 규칙 적용 후 결과를 비교한다. Yun은 기존 hc-11의 조건부 근거 재검색과 V3의 effect-only 가드, quote_repair, 조건부 재추출을 사용한다. 재검색은 동일 R_STAR 순위의 미선택 청크에서 선택한다. ICG는 기존 v2 인용 복구·가드와 v3 조건부 재검토를 사용한다. ICG의 후속 집계 단위 보정은 실행하지 않는다. 5번의 1차 비용은 두 조건에 공통 산입하고 재사용 여부를 기록한다. 추가 요청이 예산을 초과하면 실패로 기록하고 1차 결과를 보존한다.
- Yun 규칙은 전달한 표 문자열에서만 좌표 뷰를 만든다. Markdown에서는 표시된 첫 행만 헤더로 해석하고 없어진 원본 병합 정보나 ID를 복원하지 않는다. 후속 요청은 원래 포맷을 쓴다. 4→5의 비교는 context_changed, context_change_reason, prior_prompt_reserve와 prompt_reserve로 추적한다.
- 실제 실행에서는 모델 파일 해시를 대조하고 로컬 서버의 템플릿과 토크나이저를 사용한다. 서버는 단일 슬롯과 전체 GPU 레이어 적재 확인, 문맥 이동 금지, 별도 추론 예산 -1을 사용한다. OFF는 reasoning off와 none, 나머지는 reasoning on과 각 effort를 사용한다. JSON 응답은 json_object와 schema로 제한하고 최종 content만 파싱한다. 실제 GPU 적재량과 요청 호환성은 dry-run 범위 밖이다.

## 결과 읽기

각 조건 폴더에 `config.json`, `predictions.jsonl`, `summary.json`이 있다. 루트 요약에는 전 조건 비교가 들어간다. 2번 full에는 독립 `2_L0/l0_exp1.jsonl`을 제공하며 검증용 파일의 reusable은 false다.

- scores에는 각 EM의 분자, 분모, 비율과 ICG CAER가 있다. paired에는 기준 대비 개선·회귀 ID와 두 조건 모두 수치를 맞힌 교집합에서의 CAER가 있다. 2번은 L4와 L0, 3번은 R0 또는 4096, 4번은 low, 5번은 1차 추출이 기준이다.
- table_l4_ratio_pct는 L4를 100으로 둔 잔존율이고 table_saving_pct는 절감률이다. input_tokens는 1차, total_input_tokens는 후속 요청 포함이다. output_tokens는 전체 생성량이고 reasoning_tokens는 그중 추론 부분이다. 서버가 별도 사용량을 반환하지 않으면 분리된 추론 문자열의 토큰 수를 측정한다. 분리할 수 없으면 null이다.
- overflow는 1차 요청 초과 문항 수, overflow_calls는 후속 요청을 포함한 초과 횟수다. truncated는 한 번이라도 잘린 문항 수다. elapsed_sec는 문항별 생성 요청 시간의 합이다. 점검의 입력 토큰과 초과 여부는 로컬 BPE 추정치다.


실제 실행의 cost에는 required_input_tokens(필요량), sent_input_tokens(재사용 제외), standalone_input_tokens(1차를 독립 실행으로 계산), secondary_input_tokens 및 secondary_output_tokens, elapsed_per_question(미호출 0초 포함), elapsed_per_call(실제 전송만)이 있다. 기존 elapsed_sec와 출력량은 독립 조건 비교용이다. runtime.json에 실제 명령·빌드·적재 로그를 남긴다.
