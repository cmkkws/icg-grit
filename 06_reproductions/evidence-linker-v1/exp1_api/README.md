# Exp 1 외부 모델 비교

보고서 표 4-1·4-2·4-14 전용. 기존 로컬 결과는 읽기 전용이다. 연구자의 실행 지시 전에는 모의 검증 명령만 쓴다.

## 오프라인 검증

이 폴더에서 PowerShell로 실행한다.

```powershell
$py = '../../attribution-eval-v1/.venv/Scripts/python.exe'
& $py -B test_report_api.py
& $py -B report_api.py --dry-run
& $py -B offline_replay.py
```

모의 실행은 R3 대신 BM25를 사용하며 Dev와 Yun 추가 표본만 처리한다. offline_replay는 기존 로컬 응답을 임시 폴더에 대입해 채점 경로를 검사한다. 모의 실행의 수치는 보고하지 않는다.

## 실제 실행 시 주의

- Vertex는 gcloud CLI의 활성 계정과 고정 프로젝트를 사용한다. AI Studio 키는 읽지 않는다. 유효한 크레딧 차감을 보장하지 않는다.
- DeepSeek는 공식 API 잔액과 현재 프로세스에서 읽을 수 있는 DEEPSEEK_API_KEY가 필요하다. 키를 명령행, 파일, 채팅에 넣지 않는다. deepseek-flash 별칭이 가리키는 버전을 실행 전에 확인한다.
- 각 공급자에 원문과 질문이 전송된다. 논문 전송 허용 범위와 비용 승인 후 실행한다. 1차 응답과 조건부 재호출은 모두 같은 예산을 사용한다.
- 다음 명령은 유료다. 공급자 하나만 선택한다. 아래 예시는 DeepSeek이며 Vertex의 경우 $provider = 'vertex', $cap = 2500으로 바꾼다. cap은 미화 센트 단위이며 각 모델의 전 단계 합산이다.

```powershell
$provider = 'deepseek'
$cap = 400
& $py -B report_api.py --provider $provider --cap-cents $cap --stage dev --execute --pilot
```

파일럿은 Yun과 ICG 첫 문항을 A/B로 처리한다. 조건부 재추출이 발생할 수 있다. pilot.json, ledger.sqlite와 실제 공급자 청구 및 잘림 여부를 확인하고 다음 단계를 각각 실행한다.

```powershell
& $py -B report_api.py --provider $provider --cap-cents $cap --stage dev --resume
& $py -B report_api.py --provider $provider --cap-cents $cap --stage yun-extra --execute
```

Locked-70은 앞 단계 완료 후 해당 공급자에 대한 명시적 별도 승인 시에만 실행한다.

```powershell
& $py -B report_api.py --provider $provider --cap-cents $cap --stage locked --execute --allow-locked-70-oneshot
```

## 결과와 복구

05_outputs/exp1_api 아래 모델별 A/B 폴더에 config.json, predictions.jsonl, summary.json을 기록한다. 각 단계의 summary.json이 완료 표식이다. 기존 단계가 중단된 경우에만 --execute를 --resume으로 대체한다. 파일럿 후 본 실행에는 --pilot을 빼고 --resume을 쓴다. 서버 응답은 요청별로 원장에 먼저 기록하므로 완료 요청을 재사용한다.

원장에 response가 NULL이면 결제 여부가 불명확하여 재개를 차단한다. 네트워크·인증 오류에도 자동 재호출하지 않는다. 원장 삭제, 새 폴더 재실행, 수동 상태 변경은 중복 청구 위험이 있다. 공급자 기록부터 대조한다. 최초 설정과 코드·데이터가 바뀌면 재개하지 않는다.

요청 전 JSON 바이트 수에 여유분과 최대 출력을 더해 보수적으로 예약한다. 응답 토큰으로 정산한 charge 합계를 10,000,000으로 나누면 할인 전 추산 USD다. 공급자 청구 한도가 아니며 환율·세금·가격 변경·불명확한 요청은 별도 확인한다.

## 비교 조건

A는 L0 원문, B는 L2-L3·R3·8192·LOW·규칙 번들이다. 공통 오프라인 Qwen 토크나이저로 문맥을 패킹하며 API 청구량은 별도 기록한다. 스키마·서버 템플릿 때문에 실제 청구 입력이 8192를 넘을 수 있다. Yun A는 원문 YAML을 유지한다. JSON 과제에서 Vertex는 responseJsonSchema를 쓰고 DeepSeek는 JSON 모드와 시스템 메시지 내 스키마를 쓴다. 온도와 시드는 강제하지 않는다. 출력 상한은 4096이다.

ICG는 로컬 비교와 같은 최초 문항을 입력하고 수정 정답(2026-12-22)으로 채점한다. revised_question이 참이면 질문 조건까지 바뀐 사례이므로 별도로 해석한다. SD 역산은 금지한다. Plan B+ 및 다른 실험은 수행하지 않는다.
