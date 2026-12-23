# ICG v7 집계 단위 6분류와 원문 근거 대조

2026년 12월 19일 · [ICG 집계 단위 판정 기준](../01_plans/03_집계단위_국제표준_기준.md) §1–4와 [연구 마스터 계획서](../01_plans/01_연구마스터_계획서.md) §3에 대한 문헌 검토

**핵심 결론**　ICG는 참여자와 신체 부위를 나눠 보고하고, 환자 안에서 여러 관측값이 나올 수 있음을 고려하는 원칙을 수용했다. 어떤 수치가 몇 명·몇 눈·몇 치아에서 나왔는지를 일관되게 채점하기 위해 이 원칙을 6개 라벨로 구체화했다. 검토한 네 문헌에서 이 여섯 가지를 하나의 배타적 분류표로 규정한 근거는 확인되지 않았다.

이 문서는 근거의 범위를 검토한 별도 보고서다. 아래의 권고와 판정 예시는 기존 정답이나 채점 규칙을 변경하지 않는다. 문헌에 나온 표현, ICG에 이미 명문화된 규칙, 이번 검토에서 제안하는 설명을 구별했다.

## 1. 문헌이 직접 말한 내용

### P. 환자 내 무작위시험의 보고 기준

Pandis N et al. (2017). [CONSORT 2010 statement: extension checklist for reporting within person randomised trials](https://www.bmj.com/content/357/bmj.j2835). *BMJ* 357, j2835. [공개 본문](https://pmc.ncbi.nlm.nih.gov/articles/PMC5492474/)

| 위치 | 원문 또는 요지 | ICG에 적용할 때 |
|---|---|---|
| Item 6a · Outcomes | “Outcomes should be clearly defined as per site or per person.” | 같은 시험에서도 결과별로 부위 수준과 사람 수준을 구별한다. |
| Item 16 · Numbers analysed | “Number of randomised body sites in each group included in each analysis.” | 일반 CONSORT의 참여자 수에 더해 분석별·군별로 포함된 무작위배정 부위 수를 보고한다. 한쪽 부위만 탈락할 수 있다. |
| [Item 17a 해설, Item 19](https://www.bmj.com/content/bmj/357/bmj.j2835.full.pdf#page=12) | 환자 선호 결과는 참여자 수준으로도 제시하도록 권고한다. 위해는 부위와 참여자 양쪽에서 보고한다. | 선호 투표를 환자로 판정할 근거가 있다. 다만 모든 결과에 단일 수준을 일괄 적용할 근거는 없다. |

도입부의 안구·치아·구강 좌우는 환자 내 무작위배정이 가능한 대상의 예다. 특정 대상이 배정됐다는 사실만으로 어떤 표의 분모가 정해지지는 않는다.

### C. 같은 사람 안의 관측값을 다루는 통계 원칙

Higgins JP, Eldridge S, Li T. [Cochrane Handbook, Chapter 23. Including variants on randomized trials](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-23). 검토한 판본은 6.5.1, 2026년 11월 갱신본이다. 원래 기준서를 작성할 때 사용한 세부 판본은 명시돼 있지 않다.

| 위치 | 원문 또는 요지 | ICG에 적용할 때 |
|---|---|---|
| §23.1.1 | 한 사람에게 배정된 동일 처치를 “both eyes or to several teeth”에 적용하면 관측값이 환자 안에 묶인다. | 관측 부위 수와 독립적인 사람 수를 구분한다. 상관을 무시하면 분석 단위 오류가 생길 수 있다. |
| §23.2.1 | 서로 다른 처치를 환자 내 부위에 배정하면 “the analysis should account for the pairing (or matching) of parts within individuals”라고 명시한다. | 짝 구조를 고려한다. 군별 부위 수, 완전한 짝 수, 사람 수는 서로 다른 정보다. |
| §23.1.3–5 | 군집별 요약값을 쓰는 방법과 하위 관측값을 유지하며 다층모형·GEE로 상관을 반영하는 방법을 구분한다. 보정이 없을 때 메타분석을 위한 근사법으로 유효 표본 수나 표준오차 조정을 다룬다. | 모형명으로 집계 단위를 확정할 수 없다. 원문 수치의 분모와 후속 메타분석용 유효 표본 수를 구별한다. |

같은 지침의 [§6.2.7–8](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-06)은 다수 부위에 같은 처치를 하는 경우와 서로 다른 처치를 하는 경우를 직접 나눈다. ICG Case C와 A의 차이를 설명할 때 유용하다.

### L. 치과 분할구강 시험에서 부위가 뜻하는 범위

Lesaffre E et al. (2009). [The design and analysis of split-mouth studies: What statisticians and clinicians should know](https://doi.org/10.1002/sim.3634). *Statistics in Medicine* 28, 3470–3482. [공개 본문, 인쇄면 기준](https://www.researchgate.net/publication/26301645_The_design_and_analysis_of_split-mouth_studies_What_statisticians_and_clinicians_should_know)

| 위치 | 원문 또는 요지 | ICG에 적용할 때 |
|---|---|---|
| §1, p. 3470 | 구강 내 부위의 예로 “a tooth or a surface on a tooth”를 든다. 개인에 걸쳐 배정하는 경우와 구강 내 부위에 배정하는 경우를 구별한다. | 이 문헌의 넓은 site에는 치아도 들어간다. ICG는 자연치아 자체를 세면 tooth로 따로 기록한다. |
| §2, p. 3471 | 치열 분할의 예로 “quadrants or sextants”를 제시한다. | 사분면이 실제 분할 단위라는 근거다. 사분면을 별도 정답으로 만들고 육분면은 별도 라벨로 만들지 않은 결정은 ICG에 속한다. |
| §2, p. 3472 | “analysis of a split-mouth study should capitalize on the within-patient correlation” | 부위에 관측값이 여러 개 있어도 동일인 안의 상관을 고려한다. 이 문구가 6개 범주를 규정하지는 않는다. |

### A. 안과 단안·양안 자료의 처리

Armstrong RA (2013). [Statistical guidelines for the analysis of data obtained from one or both eyes](https://doi.org/10.1111/opo.12009). *Ophthalmic and Physiological Optics* 33, 7–14. [공개 본문](https://www.researchgate.net/publication/233956446_Statistical_guidelines_for_the_analysis_of_data_obtained_from_one_or_both_eyes)

| 위치 | 원문 또는 요지 | ICG에 적용할 때 |
|---|---|---|
| Summary, p. 7 | “two-eye data can be analysed incorporating eyes as a ‘within subjects’ factor.” | 양안 관측을 한 사람 안의 반복 측정으로 다룰 수 있다. |
| Concluding remarks and advice, p. 12, 권고 2 | 양쪽 모두 적격인데 한쪽만 쓸 때 다른 방식을 정당화할 근거가 없으면 무작위 선택을 권한다. “A sample of such eyes can be analysed using conventional statistics.” | 1인 1안이면 두 수가 같다. 평행군에서 이를 patient로 기록하는 것은 ICG의 표기 통일이다. |
| 양안 자료 논의, p. 9 및 Table 3, p. 10 | 양안의 상관이 매우 높고 처치가 양안에 똑같이 작용하면 평균을 고려할 수 있다. 한쪽에만 국소 처치를 한 경우 평균을 권하지 않는다. 치료안과 대조안의 비교에는 짝검정 등을 제시한다. | 양안 평균 1개와 좌우 안구별 관측값 2개를 구분한다. 환자 내 상관을 처리했다는 이유만으로 평균을 썼다고 추론할 수 없다. |

## 2. 6개 라벨을 네 문헌에 대조한 결과

아래 셀은 각 문헌에서 확인한 **개념 또는 사례**다. ‘미확인’은 해당 라벨로 고정하라는 근거를 찾지 못했다는 뜻이다. P·C·L·A는 위 절의 문헌과 위치를 가리킨다.

| ICG 라벨 | P · Pandis | C · Cochrane 23 | L · Lesaffre | A · Armstrong | ICG가 채택하거나 추가한 규칙 |
|---|---|---|---|---|---|
| 환자 `patient` | 개인 수준 결과, 선호 | 참여자와 그 안의 관측 구분 | 사람 전체와 구강 내 배정 구분 | 개인별 단안 선택, 양안 평균 | 사람당 결과 하나는 수용. 1인 1안 평행군의 표기를 환자로 통일한 부분은 자체 규칙 |
| 안구 `eye` | 환자 내 배정 가능한 장기 | 양안 동일 처치와 좌우 다른 처치 구별 | 안구 라벨 규정 미확인 | 좌우 눈별 측정, 치료안·대조안 | 눈별 결과를 독립 라벨로 명문화. 안구를 세더라도 통계적 독립성은 별개 |
| 치아 `tooth` | 구강 내 배정 사례 | 한 사람의 여러 치아 | 치아·치면 모두 넓은 의미의 부위 | 미확인 | 자연치아 자체가 분모인 경우를 별도 분류 |
| 부위 `site` | 장기·병변 등을 포괄하는 부위 | 여러 신체 부위의 관측과 짝 구조 | 구강 내 처치·측정 위치 | 안구별 관측, 눈꺼풀 매핑 미확인 | ICG의 범위가 더 좁음. 임플란트·치주낭·발치와·눈꺼풀을 이 범주로 묶는 것은 자체 매핑 |
| 사분면 `quadrant` | 구강 좌우 예시만으로 사분면 확정 불가 | 구강 양측 예시, 사분면 고정 미확인 | 사분면과 육분면을 명시 | 미확인 | 사분면이 수치의 분모일 때 독립 코드를 부여. 사분면에 배정해도 보고값이 치아별이면 둘을 구분 |
| 기타 `other` | 잔여 코드 미확인 | 잔여 코드 미확인 | 잔여 코드 미확인 | 잔여 코드 미확인 | 수복물·수련의 등 다섯 범주 밖의 대상을 위한 ICG 고유 코드. 근거 부족을 나타내는 예측값 `unknown`과 구분 |

라벨 목록과 예측 스키마의 차이는 [v7 채점규격의 집계 단위 행](../01_plans/05_ICG_v7_채점규격.md#L32)에 기록돼 있다.

## 3. 어느 지점에서 ICG가 판단을 더했는가

| 기준서 구분 | 문헌에서 수용한 점 | ICG의 결정과 그 이유 | 논문에서 밝혀야 할 한계 |
|---|---|---|---|
| A · 환자 내 비교 | 참여자와 부위를 함께 파악하고 짝을 고려 | 군별 부위 통계량은 그 부위로, 개인별 평균이나 선호 응답은 환자로 기록. 각 값이 가리키는 대상을 보존 | 짝검정 여부만으로 환자 또는 부위를 정할 수 없다. 완전한 짝 수를 보고한 경우도 있다. |
| B · 평행군 1인 1안 | 한 사람과 한 눈이 일대일로 대응 | 원문이 눈으로 표기해도 환자로 통일. 동수인 사례에서 채점 흔들림을 줄이는 선택 | 서술된 단위와 정규화된 라벨이 다를 수 있다. 수가 같다는 사실만으로 일대일 대응을 단정하지 않는다. |
| C-1 · 환자 수준 보정 | 여러 부위의 상관을 반영 | 환자별 요약값 또는 환자 수준으로 정의된 결과를 환자로 분류하는 근거는 있다. 기준서의 ‘환자 단위 추론’ 전제를 보존해야 한다. | 혼합모형·GEE 사용만으로 환자 단위라는 주장은 지지되지 않는다. 분모와 결과 정의가 무엇인지 따로 확인한다. |
| C-2 · 평행군 다부위 풀링 | 한 사람에게서 여러 관측값이 나올 때 생기는 단위 오류 위험 | 원문 수치 귀속을 평가하므로 해당 표의 관측 수를 유지한다. 메타분석용 보정 N으로 바꾸지 않는다. | 원문 분모 기록은 통계적 타당성을 승인하는 절차와 다르다. 부위별 기술통계만 보고 보정 누락을 단정하지 않는다. |

**C-1을 확인하는 보충 문헌**　[Ying et al. (2017), 초록 결론과 Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC5597052/)은 “Mixed effects or marginal models using the eye as the unit of analysis”를 명시한다. 같은 사람의 눈끼리 상관이 있어도 눈을 관측 단위로 유지할 수 있는 직접적인 예다. 이 문헌은 이번 대조에 추가했으며, ICG가 처음부터 참고한 네 문헌과 구별한다.

### 실제 사례에서 구분할 세 가지 분모

[PMID 38863249, Statistical analyses](https://pmc.ncbi.nlm.nih.gov/articles/PMC11717969/)는 “The individual participant was the unit of analysis.”라고 명시한다. 반면 [Table 2](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/idh.12834#page=6)는 지표 치아에서 관찰한 치은 퇴축 분포를 두 군 90·94로 제시한다. [Figure 2](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/idh.12834#page=7)는 이 수에 해당하는 위치를 지표 치아의 협측 중앙 부위로 설명한다.

| 묻는 대상 | 이 사례에서 기록할 정보 |
|---|---|
| 통계검정을 수행한 수준 | 논문의 선언에 따라 참여자 |
| 해당 분포·그림이 세는 대상 | 부위 90개와 94개. 기존 ICG 기준서의 `site` 판정을 설명하는 근거 |
| 메타분석에 투입할 유효 표본 수 | 90·94만으로 결정할 수 없음. 분석 방법과 분산 정보가 필요 |

따라서 이 사례는 검정 단위와 기술통계 분모가 공존하는 예로 제시하는 것이 정확하다. 개별 논문 전체를 ‘부위 단위 시험’으로 분류하거나 원저자의 분석 오류로 단정할 근거는 부족하다.

## 4. 논문에 쓸 수 있는 설명

> 환자 내 무작위시험의 CONSORT 확장 지침과 Cochrane Handbook의 분석 단위 원칙을 바탕으로 참여자와 신체 부위 수준을 구분하였다. 치과 분할구강 및 안과 양안 연구의 방법론을 참고해 각 추출 대상 통계량의 분모가 세는 대상을 환자·안구·치아·부위·사분면·기타의 여섯 범주로 기록하였다. 자연치아와 그 밖의 국소 부위를 구분하는 규칙, 1인 1안 평행군에서 환자 라벨을 사용하는 규칙, 기타 범주의 경계는 채점 일관성을 위해 본 연구에서 정하였다. 다수 부위를 통합해 제시한 표에서는 원문 수치의 귀속을 보존하기 위해 해당 통계량에 보고된 분모를 유지하였다.

**기준서의 일치율 표기에 관한 권고**　기존 §2의 100%·95%에는 대조 항목 수, 가중치, 계산식이 제시되지 않았다. 본문에서는 ‘직접 수용’, ‘분류 세분화’, ‘채점용 표기 통일’, ‘과제 목적에 따른 변형’으로 표시하는 편이 재현 가능하다. 기존 §3의 10/12는 분석 단위를 직접 선언한 논문에 한정한 내부 감사 수치다. 이를 6분류의 문헌 일치율이나 전체 124편의 일치율로 해석하지 않는다.

**검토 범위**　문헌의 기술과 설계 문서를 대조했다. 개별 데이터 전수 재판정, 최초 의사결정의 시간순 복원, 동결 라벨 변경은 수행하지 않았다.
