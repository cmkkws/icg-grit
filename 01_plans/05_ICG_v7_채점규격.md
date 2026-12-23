# ICG Benchmark v7 전처리 · 스키마 v2 · 채점 규격 설계서

**작성일**: 2026-12-14 · **원천 파일**: `05_outputs/icg-new140-source-slots-20261203/ICG_Benchmark_v7_Final.xlsx`  
**목적**: 실제 인간 검수가 완료된 `v7` 워크북(`통합_간편검수` 16열 · 776슬롯 · 132편 + `배정목록_140편` + `문항`)과 기존 동결 설계(`attribution-eval-v1/schema_v1.py`, `scorer_v1.py`) 간의 **8대 구조 차이를 정량 해소**하고, 누수 없는 `Dev-54 / Locked-70` 동결 분할과 **ICG 확장 어댑터·채점기 v2**를 명세한다.

---

## 1. `ICG_Benchmark_v7_Final.xlsx` 실측 감사 및 최종 유효 코호트

| 구분 | 원배정 (140편) | 0슬롯 비적격 | `보류/제외` | **최종 유효 코호트** | 유효 슬롯 수 | 설계군 분포 (유효) | XML 확보 | 탐지 등록번호 중복 *(본문 기준)* |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **`ICG Dev-54`** *(개발·튜닝·C-2-Dev)* | 60편 *(dev 28 + eval 제외분 32)* | 4편 | 2편 | **54편** | **306** | 분할구강 24 · 양안 23 · 평행(치) 4 · 평행(안) 3 | **54/54** | **0건** (탐지 29 · 미기재 25) |
| **`ICG Locked-70`** *(1회 동결 최종 평가)* | 80편 (`icg-evaluation-candidate-lock.json`) | 4편 | 6편 | **70편** | **426** | 분할구강 31 · 양안 20 · 평행(안) 10 · 평행(치) 9 | **70/70** | **0건** (탐지 44 · 미기재 26) |
| **합계** | **140편** | **8편** | **8편** | **124편** | **732** | 124/124 전 문항 2-arm · 문항 내 단위 100% 일관 | **124/124** | **탐지 교차·내부 중복 0건** *(미기재 51편 투명 공개)* |

### 정합성 감사 결과 (유효 124편 · 732슬롯)
- **완결성**: `값 상태` 공란 **0건**, `집계 단위` 공란 **0건**, `측정 단위` 공란 **0건**, `보고` 행 숫자 누락/비숫자 **0건**, `보고` 행 출처 `(0,0,0)` **0건**, 비보고 행 잔여 숫자 **0건**.
- **유일한 미세 경계(무수정 투명 기록)**: `Locked-70`의 1편(`PMID39143632_Q01` `V01/V02/V04/V05` 4슬롯)에서 `값 상태 = 해당없음`에 `본문 언급 = 1`이 표기돼 있음(v7 원칙 2는 비보고 3종 `K=L=M=0` 권장). 원천 Gold를 임의로 고치지 않고 `cohort_manifest.json`의 `hygiene_warnings`에 기록하며, 채점기는 `value_status == "not_applicable"`을 출처 플래그와 무관하게 정상 처리한다.
- **중요 실측 — `Figure-only (0,0,1)` 분포**: `Dev-54`는 `4`슬롯(`1.3%`), **`Locked-70`은 `0`슬롯(`0.0%`)**이다(`Locked-70`에서 `Figure=1`인 73슬롯은 전부 `본문=1` 또는 `Table=1`과 중복 보고됨). 즉 `Locked-70`에서는 Figure OCR 없이는 원천적으로 풀 수 없는 슬롯이 0개이며, `V6` OCR 필요 여부는 `Dev-54` `C-2-Dev` 결과로만 판단한다.
- **검수 방식 투명성**: 유효 124편의 `N열` 표기는 전부 `블라인드 독립검수`이나, 작업용 통합 워크북의 `P열(초안 참고)`은 숨김 처리되지 않았다(이전 Astra Medium 감사 지적). 실제 블라인드 배포본(AI 초안 열 제거본)의 별도 아카이브 여부를 메타데이터로 함께 기록한다.

---

## 2. 기존 `schema_v1 / scorer_v1` 대비 실제 `v7` 8대 차이 및 재설계

| # | 항목 | 동결 `schema_v1 / scorer_v1` | 실제 `ICG v7` 검수 데이터 | `icg_v7` 재설계 규약 |
|---|---|---|---|---|
| 1 | **통계량 유형** | 7종 (`mean`, `SD`, `analysis_denom`, `median`, `iqr_lower/upper`, `events`) | 9종 실존: **`SE` (`standard_error`) 14슬롯**, **`비율(%)` (`proportion_percent`) 2슬롯** 추가; `IQR/범위` 2행 동일 라벨(1행=`iqr_lower`, 2행=`iqr_upper`); **`배정 N` 0슬롯** | 10종 표준 enum (`9종 실존 + allocation_denominator 예비`). `IQR/범위` 2행은 `vnum` 순·`문항` 시트 `IQR lower ... IQR upper` 순서·`lower ≤ upper` 불변식으로 엄격 검증. |
| 2 | **값 상태 (`value_status`)** | 3종 (`reported`, `not_reported`, `indeterminate`); `not_applicable` 불가 | 4종 모두 실존: `보고`, `미보고`, `판정불가`, **`해당없음` (`not_applicable`, 12슬롯)** | 4종 1급 상태 허용 + **이중 채점**: ① `Strict 4-Way` (4상태 정확 일치) ② `Abstention-Merged` (`reported` vs 비보고 3종 통합 기권). |
| 3 | **SD 역산 정책 (`cochrane_t`)** | Yun 파이프라인 기본 ON (SE/95% CI → SD 자동 환산) | **v7 원칙 1**: *"95% CI·p-value에서 SD 역산 금지 → `미보고`, SE는 별도 `SE` 슬롯"* | **ICG 어댑터 기본값 `allow_sd_derivation = False` 강제** (Yun `cochrane_t`가 ICG `미보고` SD를 False-Fill하는 버그 원천 차단!). |
| 4 | **측정 단위 (`measurement_unit`)** | 12개 alias 문자열 완전 일치 | `NA`(분모), `case`(사건수), `not reported`(56슬롯) + 물리 SI 단위 23종 + 임상 척도/점수 15종(총 41종) | **이중 단위 채점**: ① `Strict Canonical` (표준 SI/UCUM·기호 정규화: `°/deg`, `μm/um`, `mmHg`, `s/sec`, `min`, `D/diopter`, `mm²/mm2`, `logMAR` 등) ② `Scale-Tolerant` (물리 차원은 엄격 유지, 무차원 임상 척도 표현 변이만 허용). |
| 5 | **집계 단위 (`aggregation_unit`)** | 6종 (`patient`, `eye`, `tooth`, `site`, `quadrant`, `other`) | 6종 실존(`환자`, `안구`, `치아`, `부위`, `사분면`, `기타`), 문항 내 100% 일관, **미보고 행에도 질문 대상 단위 기입** | 문항·군 단위 핵심 귀속 슬롯으로 채점(`unknown` 포함 7종 enum). 비보고 문항에서도 질문 대상 단위 정확도 평가 가능. |
| 6 | **환자 공유 (`shared_participant`)** | 미포함 | `통합_간편검수` 열 없음; **`배정목록_140편`/`문항`의 `분야·설계`**로 결정 (`분할구강`·`양안` → `True`, `평행군` → `False`) | **`Design-Level Proxy`**로 스키마 v2에 추가하되, 핵심 `Strict Core EM`과 분리 보고하고 **`Full Attribution EM (+ Design Proxy)`**를 병기. |
| 7 | **근거 채점 (`evidence`)** | 셀 단위 `required_value_evidence` 필요 (비어 있으면 항상 `True` 허점) | 셀 단위 `evidence_set` 없음; **출처 3열(`본문 K`, `Table L`, `Figure M`)** 보유 | 3중 결정론 근거 감사: ① **Verbatim Quote Grounding** (인용문이 전달 문맥에 실존 + 추출 수치 포함) ② **Source Modality Hit** (인용 블록 유형 `text/table/figure`가 Gold `K/L/M=1` 모달리티와 교집합 존재) ③ **`UnsupportedCorrectRate` (2×2 매트릭스)**. |
| 8 | **동결 `scorer_v1` 병렬 호환** | 기존 v1 호환 필요 | 전체 124편 중 `v1` 7종 통계량·3상태에 맞는 하위 코호트 존재 | `icg_v7_scorer.py`가 v2 전체 지표와 함께 **`v1_compat_subset`** 투영 점수(`strict_em`, `numeric_accuracy`, `arm_swap`)를 자동 병렬 출력. |

---

## 3. 채점 지표 체계 (`icg_v7_scorer.py` 출력 계약)

### 3.1 문항(시험) 단위 핵심 지표 (Trial 균등 가중 · 1편 = 1문항)
1. **`Strict Core EM`**: 양 군의 모든 필수 값 슬롯(`Strict 4-Way` 상태 + `Decimal` 수치 일치) ∧ `aggregation_unit` 일치 ∧ `measurement_unit` (`Strict Canonical`) 일치.
2. **`Practical Attribution EM` (Abstention-Merged + Scale-Tolerant)**: 비보고 3종 통합 기권 + 물리 차원 엄격·척도 관대 단위 일치.
3. **`Full Attribution EM (+ Shared-Participant Proxy)`**: `Strict Core EM` ∧ `shared_participant` 설계 프록시 일치.
4. **`Numeric-Only EM (Arm-Agnostic, Value=1)`**: 군 교환(`ARM_SWAP`)까지 허용했을 때 모든 필수 값 슬롯이 일치하는 비율(수치 읽기 능력과 군·단위 귀속 능력의 직교 분리).
5. **`CAER` (`Conditional Attribution Error Rate`)**:
   $$\text{CAER} = P(\text{Strict Core EM} = 0 \mid \text{Value}=1)$$
   시스템 A vs B 비교 시 **공통 수치 정답 교집합(`V_A=1 ∧ V_B=1`)**에서의 귀속 정확도 비교 함수를 내장한다.

### 3.2 직교 슬롯별 정확도 · `Coverage–Risk` · 근거 신뢰도
- **슬롯별 정확도 + `Evaluability` (평가 가능 분모 명시)**:
  - `primary_stat_acc` (`mean`/`median`/`events`/`proportion_percent`)
  - `dispersion_acc` (`SD`/`SE`/`iqr_lower`/`iqr_upper`)
  - `denominator_acc` (`analysis_denominator`, `reported` vs `non_reported` 분리)
  - `arm_assignment_acc` (`1 - ARM_SWAP_rate`)
  - `aggregation_unit_acc` (전체 + 설계군별)
  - `measurement_unit_acc` (`Strict Canonical` / `Scale-Tolerant` / `not_reported` 단위 별도)
  - `shared_participant_proxy_acc` (`within_person_paired` vs `parallel`)
- **선택적 예측 (`Coverage–Risk`)**:
  - `Coverage` = 모델이 `reported`로 답한 비율 (Gold `reported` 슬롯 기준 + 전체 슬롯 기준 분리)
  - `Selective Risk` = 모델이 `reported`로 답한 슬롯 중 오답 비율 (수치 불일치 + Gold 비보고에 대한 False Fill 포함)
  - `Abstention Precision / Recall / F1` = Gold 비보고 3종(`not_reported`/`indeterminate`/`not_applicable`)에 대한 올바른 기권 성능
- **근거 충실도**:
  - `verbatim_quote_grounding_rate`
  - `source_modality_hit_rate` (Gold `K/L/M` vs 인용 블록 `text`/`table`/`figure`)
  - `unsupported_correct_rate` (`정답 ∧ quote_grounded=False / 전체 정답`)
- **층화 집계 + 통계**:
  - 설계군 4종 (`치과 분할구강` / `안과 양안 비교` / `치과 평행군` / `안과 평행군`) + 2그룹 (`Within-Person Paired` vs `Parallel`)
  - 출처 모달리티별 (`Table-only`, `Text-only`, `Multi-source`, `Figure-present`, `Figure-only`)
  - Trial/Paper 단위 Paired Cluster Bootstrap (`B=10,000`, `seed=20261213`) 95% CI 함수 내장

---

## 4. 구현 산출물 경계 (동결 구역 무수정)

| 파일 | 역할 |
|---|---|
| `05_outputs/icg-v7-benchmark-20261214/icg_dev_54.json` | 개발용 54편 (306슬롯) — 어댑터 검증·`C-2-Dev` Oracle 허용 |
| `05_outputs/icg-v7-benchmark-20261214/icg_locked_70.json` | **1회 동결 최종 평가셋 70편 (426슬롯)** — 튜닝·오류 역주입 영구 금지 |
| `05_outputs/icg-v7-benchmark-20261214/icg_excluded_16.json` | 제외 16편(비적격 8 + 보류/제외 8) 투명 사유 원장 |
| `05_outputs/icg-v7-benchmark-20261214/cohort_manifest.json` | SHA-256 해시, 본문(`<ref-list>/<back>` 제외) 탐지 등록번호 중복 0건 감사(미기재 Dev 25 / Locked 26 명시), `Yun-699` 중복 0건, **`Locked-70` ↔ `parsed-dev-93` 중복 0건**(`Dev-54`에 과거 개발 23편 안전 격리), hygiene 경고 4슬롯 기록 |
| `reproductions/evidence-linker-v1/prepare_icg_v7.py` | v7 엑셀 → 동결 JSON 변환 + Fail-Closed 외부 감사·XML 신원 확인·IQR 순서/하한≤상한·덮어쓰기 방지(`--force-overwrite` 필수) |
| `reproductions/evidence-linker-v1/icg_v7_schema.py` | ICG v2 JSON Schema 빌더, 프롬프트 빌더(`V0-E2E`/`V0-Rep`/`V1·V3`, Rule 1 vs Rule 4 정합, `allow_sd_derivation=False`), JSON-Schema 완전 동치 엄격 검증기 |
| `reproductions/evidence-linker-v1/icg_v7_scorer.py` | v7 정렬 채점기(`Strict`/`Practical`/`Full`/`CAER`+`reported-only`/`partial_arm_mix`/`Coverage–Risk`/정수 `Abstention F1`/블록 단위 부호 경계 인용 검증/검증된 `ref_id` 모달리티/공통 수치 정답 교집합 부트스트랩 CI/동결 `scorer_v1.score_prediction` 직접 호출) |
| `reproductions/evidence-linker-v1/icg_v7_adapter.py` | `open-fulltext-500` JATS XML SHA-256 검증 → `V0-E2E`(`plain_md`) / `V0-Rep`(`plain_md_matched`: 동일 검색·동일 청크 표현 어블레이션) / `V1·V3`(`coord_row`) 문맥 빌더(실제 결합 프롬프트 `≤ 4,096` 강제, 직사각형 2D Markdown 표, 구조화 `delivered_blocks`, `locked_70` 코드 경계 차단, `assert_no_sd_derivation` 가드) |
| `reproductions/evidence-linker-v1/test_icg_v7.py` | 전처리·스키마·단위 정규화·채점기·동결 v1 차분 동치·인용 경계·어댑터 3모드·Fail-Closed 회귀 테스트 11종 (Zero-GPU) |

---

## 5. 독립 감사(`gpt-6.3-astra medium`) 반영 및 `Dev-54` Zero-GPU 드라이런 검증

### 5.1 감사 반영 요약 (P0 7건 · P1 9건 전원 해소)
- **P0-1 (실제 결합 프롬프트 예산 강제)**: `system + user + chat_template_margin(64)` 실측 오버헤드를 반영해 `≤ 4,096` 초과 시 자동 재패킹·실패 차단.
- **P0-2 (`V0` 직사각형 Markdown 표 복원)**: `rowspan`/`colspan` 2D 그리드 전개, `|`·줄바꿈 이스케이프, 전 행 동일 열 수 단언(실제 `PMID31531367_Q01` 회귀 검증 통과).
- **P0-3 (표현 어블레이션 vs End-to-End 분리)**: 동일 Stage-12 `OkapiBM25` 검색·동일 선택 청크/행을 평면 Markdown으로만 재직렬화하는 `plain_md_matched` (`V0-Rep`) 추가 + `plain_md` (`V0-E2E`)와 메타데이터 명시 분리.
- **P0-4 (블록 단위 인용·부호 경계·`ref_id` 검증)**: `[p12]`/`[r,c]` 좌표 메타 제거, 부호·숫자 경계 매칭(`"12.0"` ≠ `"-12.0"`/`"112.0"`, 문장 끝 마침표 `"3.1."` 정상 인식), 짧은 숫자 셀(`"12"`) 허용, 허위 `t999` 차단, 구조화 `delivered_blocks` 전달.
- **P0-5 / P0-6 (무효 예측 분모 보존 · 스키마 검증 동치)**: 무효 예측도 모든 Gold 슬롯(`invalid_structure`)과 `v1_compat` 분모를 유지하며 기권 TP 불인정; 필수 키 누락·`NaN/Inf`·추가 키를 사전 차단해 채점기 `KeyError` 원천 봉쇄.
- **P0-7 (Fail-Closed 동결 보호)**: `assert` → `RuntimeError`, 외부 감사 파일 누락 차단, 기존 동결 파일 덮어쓰기 차단, `load_icg_split()` 내부 `locked_70` 차단, XML SHA-256 검증.
- **P1-1~P1-9**: 동결 `scorer_v1.score_prediction` 직접 호출로 `v1_compat` 100% 동치 확보, `partial_arm_mix`·`caer_reported_numeric_only` 추가, 정수 `Abstention F1`, 대소문자 보존 SI 단위(`MPa≠mPa`, `D≠d`)·물리 차원/척도 범위 우선 분리(`VAS mm≠VAS score`, `VAS 0-10≠0-100`), 공통 수치 정답 교집합 Paired Bootstrap 95% CI, Rule 1 vs Rule 4(실무 분석 N 예외) 정합, `<ref-list>/<back>` 제외 등록번호 스캔, IQR `lower ≤ upper` 및 군 간 단위 일관성 엄격 검증.

### 5.2 `ICG Dev-54` 54편 전체 Zero-GPU 드라이런 실측 (`tiktoken:cl100k_base` · `total_budget=4,096`)

| 모드 | 비교 범위 (`comparison_scope`) | 처리 문항 | 문맥 초과 | **결합 프롬프트 초과** | 문맥 토큰 (평균 / 최대) | **결합 프롬프트 토큰 (평균 / 최대)** | 자체 채점 `Strict Core EM` | 동결 `v1_compat` |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`coord_row`** (`V1/V3`) | `stage12_coord_row` | **54/54** | **0** | **0** | `3,284.11` / `3,323` | **`4,085.61` / `4,096`** | **54/54 (100%)** | **42/42 (100%)** |
| **`plain_md_matched`** (`V0-Rep`) | `representation_only_matched_retrieval` | **54/54** | **0** | **0** | `2,793.89` / `3,232` | **`3,557.39` / `3,999`** | **54/54 (100%)** | **42/42 (100%)** |
| **`plain_md`** (`V0-E2E`) | `end_to_end_plain_md_baseline` | **54/54** | **0** | **0** | `3,312.31` / `3,363` | **`4,074.81` / `4,096`** | **54/54 (100%)** | **42/42 (100%)** |

- 회귀 테스트: `pytest test_icg_v7.py test_stage12_pipeline.py test_image_figure_pipeline.py` → **40 passed, 15 subtests passed, 0 failed**.
- **GPU 추론 직전 1회 필수 스모크 체크**: `icg_v7_schema.py`의 JSON Schema(nullable union · regex pattern · `maxItems: 0` · `maxLength`)가 실제 `llama-server` GBNF 문법 변환기에서 정상 컴파일되고 실제 Qwen3.8 토크나이저 기준 `prompt_tokens`가 예산 내인지 `Dev-54` 1문항 스모크 호출로 먼저 확인한 뒤 본추론을 시작한다.
