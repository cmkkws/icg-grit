# Gemini Neon High 검토 기록

2026-12-20 · Antigravity CLI gemini-4-neon-high · 6-1 초기 구현과 계획서 발췌본의 정적 검토. 평가 데이터와 실행 결과는 제공하지 않았다. 아래 지적은 수정 전 소스 기준이다.

## 반영 내역

- 복합 순위와 NLI 최대 지지 가설을 분리했다. 모순율과 지지 조건은 NLI 가설로 계산한다.
- 직접 분모 인용만 보정에 사용한다. 문맥 추가 후보는 군명을 확인한 뒤 보조 지표에만 사용한다.
- 양 군 유지, 누락값, 병변 표현, 수치·시점 약어, 단위 후보와 실제 대상의 일치, 상태 보존을 검사한다.
- 모델 출력 범위 검사와 회귀 테스트를 추가했다. 복합 대상은 보수적으로 보류한다. 가설 수에 따른 편향 및 개발 사례의 영향은 별도 제한점으로 남긴다.
- 길이 상한 초과 시 실행 중단은 입력을 임의로 자르지 않는 원칙에 따라 유지했다.

## 검토 원문

폴더 내 코드 7개 및 프로토콜(`README.md`) 검토 결과입니다(우선순위순).

### P0 — 치명적 버그 및 핵심 타당성 결함

1. **`E4`에서 NLI 지지 기준이 아닌 복합점수로 대표 가설을 선택해 ECR·거부권 왜곡**
   - **위치**: `decision.py` — `decide`
   - **재현**: `patient`/`site` 등 복수 하위규칙 단위에서, 오답 하위규칙(예: `study_eye`)이 높은 `cos`/`rank`(0.95/0.95)와 낮은 `support`(0.05)·높은 `contra`(0.90)로 `E4=0.658`을 받고, 정답 하위규칙(`person_mean`)이 `0.40/0.40/0.85/0.02`로 `E4=0.650`을 받으면 오답 하위규칙이 `ranked[unit]`에 채택됨. 주석(L28-29)과 달리 `E4` 복합점수 기준 선택이라 `contradiction=True`(ECR 과대계상) 및 `conflicting_evidence`/`insufficient_entailment` 오차단 발생.
   - **수정**: 단위별 `support` 최대 하위규칙을 별도 추적해 `ECR`·NLI 모순·`E4` 지지 검증에 사용.

2. **`guard`·`paired_edit`의 크래시, 엔티티 누락, `keep` 오분류 및 필드 덮어쓰기**
   - **위치**: `decision.py` — `guard`, `paired_edit`; `evaluate.py` — `auxiliary`, `L128-L130` — `main`; `evidence.py` — `evidence`
   - **재현**:
     - `cases[q]["timepoint"]`가 `None`이면 `stamps(timepoint)`에서 `AttributeError`. `pred[a]` 또는 `value_records`가 `None`이거나 `"statistic"`/`"value_status"` 누락 시 `AttributeError`/`TypeError`/`KeyError`.
     - `lesions?`가 `evidence.py`와 `criteria.py`에는 있으나 `guard`의 `patterns`에 누락되어 `"37 lesions..."`는 항상 `entity_ambiguous`로 차단되고 `"37 lesions in 37 patients"`는 `len(entities)==1`로 통과. 또한 탐지된 엔티티와 `candidate` 일치 여부를 검사하지 않으며, `len(entities)!=1` 규칙은 복합 엔티티 규칙(`study_eye`, `paired_eyes`, `person_mean`, `peri_implant`)을 원천 차단.
     - 양 군 모두 `action=="keep"`이어도 `guard`를 실행해 `evaluate.py`에서 `abstained`로 오집계. `propose` 시 `aggregation_unit` 딕셔너리 전체를 `status="reported"`로 교체해 기존 필드 유실 및 상태 왜곡.
     - `guard` L55는 `span["text"]`와 일치하는 레코드가 아닌 첫 `analysis_denominator`의 `value`를 사용하며, `numbers` 정규식(`\b\d+\b`)은 소수·백분율(`3.2 mm`)을 다중 표본수로 오인하고 `dates`는 `mo`/`wk`/`yr` 약어를 누락(`"6 teeth at 6 mo"` 통과).
   - **수정**: `timepoint`·`pred[a]`·`value_records` 널가드 추가; `patterns`에 `lesions?` 포함 및 `candidate` 정합성 검증; 양 군 `keep` 시 `guard` 생략; `span["text"]` 대응 레코드에서 `n` 추출; `aggregation_unit["value"]`만 갱신.

### P1 — 높음 (로직 결함, 데이터 누수, 구성타당도)

3. **비분모 인용/`context` 스팬이 유효한 `analysis_denominator` 스팬을 가려 보정 차단**
   - **위치**: `decision.py`, `L50-L52` — `decide`, `guard`
   - **재현**: 한 군에 `analysis_denominator` 인용(점수 0.90)과 `mean` 인용 또는 `--scope context` 문장(점수 0.92)이 공존하면 후자가 `ranked[best]["span"]`을 차지해 `guard`가 `indirect_support_only`로 차단. 또한 `context`/모집 문장이 `conflicts`에 합산돼 유효 보정을 거부.
   - **수정**: 보정 후보 선정 및 `conflicts` 판정은 `analysis_denominator` 스팬 기준으로 분리하고, 추가 스팬은 보조 지표(EAS/ECR)에만 사용.

4. **Dev-54 특화 규칙 누수, 하위규칙 비대칭, `other` 타당도 및 `--scope context` 이중집계**
   - **위치**: `criteria.py` — `rules`; `evidence.py` — `evidence`
   - **재현**: `"surgical duration"`, `"trainees"`, `"eyelids"`, `"extraction socket"`, `membranes` 등 Dev-54 논문 특화 표현을 규칙/정규식에 반영해 잠금 세트 일반화를 왜곡. 특히 `other`는 3개 사례만 열거해 `membranes` 등 정당한 `other` 문항이 모든 `other` 가설과 모순되어 EAS 하락·ECR 상승 유발. `site`(6개) 대비 `tooth`/`quadrant`(1개)의 규칙 수 비대칭이 최대값·충돌 빈도를 편향시키며, `--scope context`는 동일 논문 문맥을 `arm_1`·`arm_2`에 중복 부여해 EAS/ECR을 이중집계.
   - **수정**: Dev-54 특화 가설을 일반적 정의로 일반화하거나 탐색적 한계로 격리하고, `other` 포괄 처리 및 문맥 스팬의 군 귀속/중복 제거 적용.

### P2 — 중간 (안전성·견고성)

5. **NLI 길이 초과 시 전체 중단, `qwen` 점수 범위 미검증, 경로 검증 취약성**
   - **위치**: `backends.py` — `infer`; `evaluate.py` — `read_input`
   - **재현**: 단일 스팬이 512 토큰을 넘으면 E1/E2 실행 후 전체가 `ValueError`로 중단; `family=="qwen"`의 `rank`가 `[0, 1]` 범위인지 미검증; `OUT`이 상대경로/심볼릭 링크이면 `folder.resolve()==folder` 실패.
   - **수정**: E1/E2 전 NLI 토큰 길이 사전 검사(또는 스팬 단위 제외), `sim`/`rank` 범위 검증, `folder.resolve().is_relative_to(OUT.resolve())` 사용.

### P3 — 누락 테스트

6. **핵심 판정·경계 조건 테스트 부재** — `test_units.py`
   - 누락 항목: ① `E3`/`E4` 모순 거부·`ECR` 계산·`E4` `insufficient_entailment` 및 복수 하위규칙 불일치 ② 비분모/`context` 스팬 가림 현상 및 실제 `evidence(..., "context")` 추출 ③ 양 군 `keep` 및 `keep`+`propose` 혼합 시 `abstained`/필드 보존 ④ `timepoint=None`·`lesions`·소수/약어 시점·`parsed=None`/`value_records=None` ⑤ `official()`(0분모 CAER)·비공집합 `auxiliary()`·`read_input()`/`restore()` 해시 불일치.
