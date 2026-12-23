# ICG Clinical Numeric Attribution & Verification Pipeline (`ICG_GRIT`)

환자 내 비교시험(치과 분할구강 · 안과 양안 비교) 및 평행군 무작위 임상시험 문헌에서 **대형 언어모델의 임상 수치 추출 정확도와 귀속 오류(CAER)**를 분리 평가하고, **구조 보존 파싱 · 다중 질의 검색 · 제약 디코딩 · 결정론적 규칙 · 오프라인 집계 단위/근거 감사** 파이프라인의 실증 효과를 재현하기 위한 연구 전용 공개 패키지입니다.

---

## 1. 저장소 구조

| 경로 | 설명 |
| :--- | :--- |
| `data/benchmark/ICG_Benchmark_v7_revised.xlsx` | **ICG v7 수정 정답 마스터 통합본** (140편 배정 목록 · 776+ 슬롯 검수 원장 · 메타데이터 및 판정 기준) |
| `01_plans/` | PRISMA 선별 기록, 집계 단위 국제표준 기준, ICG v7 채점 규격, 실험 설계서, 정답 검수 코드북 |
| `03_reports/` | 전체 실험 결과 및 연산자원 종합분석, 집계 단위 6분류 원문근거 대조, Exp 6 귀속 진단 리포트 |
| `05_outputs/` | ICG v7 분할 JSON(`Dev-54` · `Locked-70` · `Excluded-16`) 및 완료된 전체 본 실험(`Exp 1~7`, 분리 재평가, `C-2`, `C-4`)의 `config.json` · `summary.json` · `predictions.jsonl` 증빙 |
| `06_reproductions/evidence-linker-v1/` | 단계별 실행 러너(`exp_plan_v8`, `exp6_units`, `exp1_local`, `exp1_api`, `exp7_retrieval`), 스키마·채점기·직렬화·검색·규칙 핵심 모듈 및 `unittest` 단위 테스트 |
| `06_reproductions/jats-structure/` | JATS XML 구조 보존 파서(`parse_jats.py`) 및 이미지 표 메타데이터 연계 모듈 |
| `06_reproductions/{attribution-eval-v1,model-comparison-v1,yun-2024}/` | `evidence-linker-v1`가 실행 시 참조하는 최소 런타임 의존 유틸리티(스키마·채점기·검색·템플릿) |
| `env/portable_paths.template.json` | 로컬 추론 모델(GGUF) 및 `llama.cpp` 바이너리 경로 설정 템플릿 |
| `RESULT_INDEX.tsv` | 포함된 모든 실험 증빙 런 목록과 범주·용량 인덱스 |
| `MANIFEST.sha256` | 브랜치 내 전체 파일의 SHA-256 무결성 해시 목록 |

---

## 2. 파이프라인 요약 (`Plan A` · `Plan B` · `Plan B+`)

1. **기준선 (`Plan A`, `exp1_local/`)**: 검색 없이 평면 Markdown(`L0`) 직접 입력
2. **주력 제안 파이프라인 (`Plan B`, `exp_plan_v8/`)**:
   - **Exp 2**: JATS XML 구조 보존 파싱 + 행 기반 JSON 표 직렬화(`L2-L3`, 입력 초과 0건)
   - **Exp 3**: 이중 질의($q_{\text{out}}, q_{\text{des}}$) + MedCPT 밀집 검색·교차 인코더 재정렬(`R3`) + `8,192`토큰 예산 패킹(`Methods` 절 우선 보호)
   - **Exp 4**: 단일 GPU(`RTX 4080 SUPER 16 GB`, `llama.cpp b13019`) 로컬 양자화 LLM 추론(`Qwen3.8-27B-UD-IQ4_XS`, `LOW`, `temp=0`, `seed=42`, 제약 디코딩)
   - **Exp 5**: 벤치마크별 결정론적 보정 규칙 + 조건부 재추출 + 채택 검사(`icg_bundle`: `allow_sd_derivation=False` / `yun_bundle`: `HC-11`)
3. **오프라인 검증 (`Plan B+` & 근거 감사, `exp6_units/`)**:
   - **Exp 6-1**: `Qwen3-Reranker-0.6B`(`E2`) 기반 직접 인용 집계 단위 보수적 보정(최고점 `≥ 0.70`, 격차 `≥ 0.10`, 양 군 일치)
   - **Exp 6-2**: `D0~D2` 인용 실존·분석 분모·환자 공유 무수정 진단 감사

---

## 3. 빠른 검증 및 재현 방법

### 1) 환경 설치
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) 단위 테스트 실행 (오프라인 즉시 실행 가능 — 42개 테스트 검증 완료)
각 하위 디렉터리에서 `python -m unittest`로 실행합니다(원문 전문 XML 없이 즉시 통과):
```bash
(cd 06_reproductions/evidence-linker-v1/exp6_units && python -m unittest test_units.py test_denominator.py -v)
(cd 06_reproductions/evidence-linker-v1/exp1_api && python -m unittest test_report_api.py -v)
(cd 06_reproductions/evidence-linker-v1/exp7_retrieval && python -m unittest test_search.py -v)
```
> 참고: `exp_plan_v8/test_plan.py` 및 `exp_plan_v8/stage5/test_stage5.py`는 원문 PMC XML 및 Yun 원문 입력을 함께 검증하는 통합 테스트입니다.

### 3) 로컬 LLM 추론 재실행 시 사전 준비
- 저작권 준수를 위해 원문 학술지 전문(PDF/XML)과 대용량 모델 가중치(GGUF)는 저장소에 포함하지 않았습니다.
- `05_outputs/icg-new140-source-slots-20261203/manifest.json`의 PMID/PMCID 목록과 PubMed Central Open Access를 통해 원문을 확보하고, `env/portable_paths.template.json`을 참고해 `06_reproductions/evidence-linker-v1/exp1_local/local_profiles.json`에 로컬 `llama.cpp` 및 GGUF 경로를 지정하십시오.
- 외부 API 모델(`exp1_api/`) 실행 시 API 키는 코드에 하드코딩하지 않고 환경변수로 전달합니다.

---

## 4. 주의 및 라이선스 범위
- 본 패키지는 학술 연구 및 재현 검증 목적의 코드·벤치마크 메타데이터·실험 요약 및 예측 증빙을 담고 있습니다.
- 개별 임상시험 원문의 저작권은 원 출판사 및 저자에게 있으며, 본 저장소는 원문 전문 파일을 재배포하지 않습니다.
