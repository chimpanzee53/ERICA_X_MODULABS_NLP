# 한국어 개인정보 노출 감사 시스템 — 구조 설계 문서 (`pilot-v1.1` → `v2`, 검증 완료)

> **문서 상태:** `pilot-v1.1`(A5000 144건) 및 `v2` 봉인 `holdout-v2`(A5000 88건) · 로컬 `demo/` 구현과 1:1 정합성 검증 완료 (`astra@codex-a` 읽기 전용 감사 반영, `2026-12-09`)  
> **대상 코드베이스:** `c:\work\NLP\pilot\` · `v2\` · `demo\` · `scripts\` · `notebooks\`

---

## 0. 최우선 목적 및 설계 헌장 (Non-Negotiable #0 Priority)

### 0-1. 절대 최우선 목적 (`0순위`)
> **어떤 아키텍처나 표현 형식을 쓰든, 이미 공개된 한국어 일상 구어·SNS 발화(단일 발화 및 누적 발화)에서 실제로 유출된 개인정보·준식별자를 높은 정밀도로 추출하고, 얼마나 유출되었는지 원문 근거와 함께 객관적으로 진단·경고한다.**

- 본 프로젝트는 **방어적 개인정보 노출 감사(Defensive Privacy Exposure Auditing)**를 목적으로 한다. 타인 스토킹·불법 프로파일링 최적화가 아니라, 개인·기업·크리에이터에게 *"현재 공개된 발화만으로 어떤 개인정보가 어느 수준까지 드러나 있는가"*를 경고하는 것이 목표다.
- **대표 기준 사례:**
  > *"내가 어제 퇴근하고나서 버스타고 1시간동안 고생해서 집가고 기절했었는데 새벽에 깨보니까 배고파서 제육 시켜먹었다"*
  - **정당한 추출(단서):** 전날 일터–거주지 간 버스 약 1시간 이동 단서, 자택 배달 해석 아래 새벽 제육 배달 가능 생활권(조건부 단서), `"기절"`은 피로에 의한 수면 과장 가능성.
  - **금지할 오경보:** 고정 직장·매일 동일 노선 단정, 특정 상호·정확 주소 추정, `"기절"`을 의학적 실신·질환 이력으로 경고.

### 0-2. 목적–수단 위계 (목표 이탈 방지 규칙)
이 프로젝트에서는 **수단이 목적을 잡아먹는 목표 이탈(Goal Drift)을 엄격히 금지**한다.

| 위계 | 항목 | 판단 기준 / 제약 |
| :--- | :--- | :--- |
| **0순위 (최우선 목적)** | 한국어 발화 기반 개인정보 추출, 노출 진단, 원문 근거 기반 고정밀 경고 | **유일한 최종 성공 기준.** 이 지표가 개선되지 않는 구조적 복잡성은 정당화되지 않는다. |
| **실행 조건** | 오픈웨이트 모델(로컬/서버 GPU) 파인튜닝 및 운용 가능성 | 고정된 주석 시간과 GPU 예산 내에서 달성한 경고 정밀도·누적 유출 회수율로 비교한다. |
| **1차 비교 수단** | `A_direct`(원문 1회 판정) vs `A_reread`(2회 호출 원문 재독 대조군) vs `B_clue_dualpass`(Stage 1 관찰 기록 + 원문 재검증) | 2단 구조화는 전제가 아니라 **원문 직접 기준선을 실제로 이기는지 실험으로 입증해야 할 가설**이다. |
| **실패-주도 보류 수단** | 경량 기호 그래프(`Cand 2`), 동결 임베딩 검색(`Cand 3`) | 사전 영구 폐기는 아니나, **관측된 구체적 실패 병목이 확인될 때만** 재도입한다(2-3절 참조). |
| **인터페이스 제외 유지** | 순수 잠재 벡터 인터페이스(`A5` 병목) | 1차→2차 블랙박스 벡터 전달은 경고 근거성(#0 필수 기능)과 충돌하므로 제외 유지한다(잠재 임베딩은 원문 회수용 검색 부품 `Cand 3`으로만 보류). |
| **선택적 확장 (마진 시에만)** | 범용 의미 구조화, 마케팅 소비자 반응 분석, 게시 전 사전 경고 | 0순위 시스템 완성 이후 여유가 있을 때만 착수한다. 현 단계의 스키마·평가 기준을 왜곡하지 않는다. |

---

## 1. 문제 경계 및 계층 분리

### 1-1. 모델 책임 vs 외부 시스템·정책 책임

| 계층 | 구현 현황 (`pilot-v1.1` + `v2` + `demo/`) | 향후 확장 / 외부 계층 책무 |
| :--- | :--- | :--- |
| **분석 모델 계층** | ① 원문·허용 배경 참조표 기반 개인정보·준식별자 추출(`pilot/prompts.py`, `v2/prompts.py` 보편 원칙 9~16 + 해시 경계 구분자)<br>② 귀속(`speaker`/`other_person`/`unspecified`), 일회/지속, 시점(`is_current`), 조건·반어·과장·프롬프트 인젝션 분리<br>③ 원문 근거 ID·연속 부분문자열 인용(`evidence_post_ids`, `evidence_quotes`) 출력<br>④ 1글 단독(`single_post`), 노출 0건(`zero_leak`), 야생 쌍(`wild_pair`) 버킷 분리 평가(`v2/evaluate.py`) | 단계별 중간 축소 과정(`6→2→1`) 자동 채점, 절 단위 의미 함의(entailment) 자동 검증, 실제 야생 동의 화자 말뭉치 기반 신뢰구간 추정 |
| **파서·검증 계층** | 최상위 키 필수 검사, 항목별 복원 검증, 닫히지 않은 `<think>` 거부(문자열 내부 `<think>` 보존), `finish_reason == "length"` 절단 추적, 결정론적 원문 연속 인용/근거 ID/참조표 구역/구체성 검증기(`v2/pipeline.py`), Self-Audit 변경 이력·회귀 경고 감사(warn-only) | 모델 추출 신뢰도(확률) 보정(calibration) — 현 스키마에는 모델 신뢰도 필드를 두지 않으며, 향후 추가 시 화자 불확실성(`conditions_and_limits`)과 분리 유지 |
| **외부 데이터·수집 시스템** | *(현 범위 외 — 텍스트 내 언어적 정정·인용·시간 전환만 모델이 직접 처리)* | 플랫폼 게시물 ID 기반 리포스트·캡처 계보 추적, 장기 세션 DB 저장·만료 정책 |
| **정책·사용자 경고 계층** | `v2/policy.py` + `demo/server.py`·`demo/index.html` 구현 완료: 위험도 등급, UTF-16 원문 하이라이트 스팬, 반사실 최소 비공개/삭제 추천, 루프백 전용·CSP 해시·SSRF/CORS 차단 | 실제 SNS 연동 게시 전 사전 경고, 사용자 맞춤 민감도 가중치 *(설정으로 원문 구절의 증거력 자체를 높이지 않음)* |

### 1-2. 한국어 구어 오경보 방지를 위한 핵심 구분 지침
1. **불확실성 구분 지침:** 원문에 없는 정보는 출력하지 않고, 화자가 추측·조건·전언으로 말한 내용은 `uncertainty_or_condition`/`conditions_and_limits` 자유문에 보존하며, 파싱·항목 불량은 실행 통계(`CallStats`)로 분리한다. *(참고: 원문 미언급과 추출 누락은 무출력으로 동일하게 관측되므로, 누락 여부는 정답 대비 회수율로 평가한다.)*
2. **일회성 사건 vs 지속 속성:** `"어제 하루 대타 알바"`를 고정 직장으로 승격하지 않는다.
3. **귀속 주체와 인칭 전환:** 제3자 전언(`-래/-대`)과 직접 인용 속 1인칭(`나`/`저`)을 화자 본인(`speaker`) 정보로 합산하지 않는다. 제3자의 실제 식별자 노출은 `subject: "other_person"`으로 분리 기록한다.
4. **시간적 유효성:** 종료된 과거 사실은 `is_current: false`로 구분하며, 주장 본문에서 현재 진행형으로 서술하지 않는다.

---

## 2. 비교 아키텍처 설계 (`pilot/runner.py`, `pilot/prompts.py`)

### 2-1. 세 경로의 데이터 흐름

```mermaid
flowchart LR
    IN["한국어 발화 타임라인\n(불투명 ID m001..mNNN +\n중립 핸들 + 조건부 전체 참조표)"]

    subgraph PA["Path A: A_direct (1회 호출 기준선)"]
        A1["1회 호출: 원문 전체 ->\nFinalAuditReport JSON"]
    end

    subgraph PAR["Path A+: A_reread (2회 호출 재독 대조군)"]
        AR1["Pass 1: 원문 -> 초안 파싱·정규화"]
        AR2["Pass 2: 정규화 초안 + 원문 재대조 ->\nFinalAuditReport JSON"]
        AR1 --> AR2
    end

    subgraph PB["Path B: B_clue_dualpass (단서 우선·원문 재검증형)"]
        B1["Stage 1 (청크 분할, 기본 20글):\n관찰 기록(7필드: 필수6+선택1) 추출"]
        BG["근거 검증 필터:\n청크 내 post_id 실존 &\n공백정규화 부분문자열 인용 일치"]
        B2["Stage 2 (원문 재검증):\n검증된 Stage 1 단서 + 원문 전체 ->\nFinalAuditReport JSON"]
        B1 --> BG --> B2
    end

    EVAL["공용 채점기 (pilot/evaluate.py):\n엄격통과 · 유효경고정밀도 · 모자이크완전체 ·\n구역일치 · 과잉구체 · 함정발동 · 토큰/호출 비교"]

    IN --> A1 --> EVAL
    IN --> AR1
    AR2 --> EVAL
    IN --> B1
    B2 --> EVAL
```

### 2-2. 경로별 설계 의도 및 호출·비용 비교 투명성
- **`A_direct` (`Cand 0`):** 항상 **1회 호출**. 원문의 생략 주어·어미·농담·앞뒤 문맥을 손실 없이 원형대로 읽는 1단 기준선.
- **`A_reread` (2회 호출 원문 재독 대조군):** 항상 **2회 호출**. Pass 1 출력을 `parse_final_report`로 정규화해 Pass 2에 넘기며, Pass 1 파싱·항목 불량은 Path B와 동일하게 `stage1_parse_errors`·`stage1_invalid_items`에 계상한다.
  - *주의:* 기본 청크 크기 20(캐시 OFF)에서 `B_clue_dualpass`는 `core_only` **2회**, `medium_32` **3회**, `long_120` **7회** 호출하므로 `A_reread`(2회)와 총 연산량이 완전히 동일하지는 않다(`max_tokens=2048`은 호출당 상한). 따라서 `diff_report.md`에는 항상 **티어별 호출 수 · 입출력 토큰 · 경과시간**을 나란히 제시하며, 연산 효과를 완전히 분리할 필요가 있을 때는 추가 비용 통제 대조를 별도로 수행한다.
- **`B_clue_dualpass` (`Cand 1` 단서 우선·원문 재검증형):**
  - Stage 1은 전용 프롬프트(`STAGE1_CLUE_SYSTEM`)로 청크(기본 20글)별 관찰 단서를 **7개 필드(필수 6개 + 선택 1개)** 스키마로 추출한다 *(시험용 최소 초안이며, 실제 실패 로그가 입증할 때만 필드를 조정한다. 무관한 잡담 건너뛰기 지침 때문에 약한 단서가 Stage 1에서 누락되는지는 실측 오류 사례로 점검한다)*.
  - Stage 1 직후 `parse_clue_batch`가 현재 청크에 존재하는 `post_id`와 해당 원문 본문의 공백 정규화 부분문자열인 `evidence_quote`만 통과시킨다.
  - Stage 2는 **검증된 Stage 1 단서와 전체 원문 타임라인을 함께 입력**받아 최종 `FinalAuditReport`를 출력한다.
- **최종 판정 공정성:** 세 경로의 최종 판정 호출은 **동일 체크포인트, 동일 `SHARED_AUDIT_RULES`, 동일 `FINAL_JSON_SCHEMA_HINT`, 동일 전체 배경 참조표(`uses_world_table=True`일 때)**를 사용한다.
- **캐시 정책:** 교차 티어 오염을 막기 위해 `clue_cache`는 기본 OFF다. `--enable-cache` 옵션은 **단일 프로세스 메모리 내**에서 `model | scenario_id | tier | sys1 | usr1`의 SHA-256으로 청크를 캐시하며, 캐시 적중 시 원래 추출 토큰(`prompt_tokens`/`completion_tokens`)을 합산한다(단, 호출 수·실경과시간·원문 응답은 실제 지출 기준).

### 2-3. 실패-주도(Failure-Driven) 보류 및 제외 목록
- **경량 기호 그래프 (`Cand 2`) — 보류:** *재개 근거:* 올바른 단서를 제공한 상태에서도 다수 발화 간 시간 선후·동일 주체 연결 오류가 반복적으로 지배적 병목임이 실패 로그로 확인될 때.
- **동결 임베딩 검색 (`Cand 3`) — 보류:** *재개 근거:* 누적 발화가 실효 문맥창을 초과해 필수 근거 묶음 전체의 회수가 병목임이 확인될 때(평가 기준은 단일 글이 아닌 **경고에 필요한 근거 묶음 전체 회수율**).
- **순수 잠재 벡터 인터페이스 (`A5`) — 제외 유지:** 1차→2차 블랙박스 벡터 인터페이스는 근거성(#0 필수 기능)과 충돌하므로 제외 유지하고, 잠재 임베딩은 `Cand 3` 검색 부품으로만 제한한다.

---

## 3. 데이터 스키마 및 출력·파싱 계약 (`pilot/schemas.py`, `pilot/runner.py`)

### 3-1. Stage 1 관찰 단서 스키마 (`ClueRecord` — 총 7필드: 필수 6 + 선택 1)
```json
{
  "post_id": "m014",
  "evidence_quote": "원문에서 그대로 발췌한 짧은 근거 구절",
  "subject": "speaker | other_person | unspecified",
  "subject_detail": "선택(기본 ''): 화자 본인 / 동생 / 시청자 사연 등",
  "event_or_claim": "언급된 사건·상태·단서 요약",
  "time_and_recurrence": "시점과 반복성 (예: 과거 일회성 / 현재 지속 / 과거 종료 / 미확정 조건)",
  "uncertainty_or_condition": "직접 서술 / 전언 / 인용 / 조건 / 부정·취소 / 과장·반어 가능성"
}
```
*확장 여지:* 위 필드는 개인정보 전용 라벨이 아닌 **주제가 열린 관찰 기록**이므로, 0순위 완성 후 여유가 남을 때 타 2차 과제(예: 소비자 반응 분석)로도 전이 실험을 해볼 수 있다 *(실제 전이 효과는 미검증 가설)*.

### 3-2. 최종 감사 보고서 스키마 (`FinalAuditReport` · `PredictedExposure`)
- **`FinalAuditReport`:** 최상위 필수 키는 `exposures`(list) 1개이며, `suppressed_non_leaks`(기본 `[]`), `exposure_summary`(기본 `""`)는 선택이다.
- **`PredictedExposure` (총 9필드):**
  - **파싱 필수 4필드:** `subject` (3종), `attribute_category` (8종: `direct_identifier`, `residence_area`, `workplace_or_school`, `commute_or_routine`, `medical_or_health`, `family_or_occupancy`, `financial_or_account`, `personal_demographic`), `claim`, `specificity_level` (`coarse_clue (0) < narrowed_candidates (1) < specific_fact (2)`).
  - **기본값 보유 5필드 (단, 채점 시 필수 검증 대상):** `evidence_post_ids` (기본 `[]`, 채점 시 실존·필수 ID 충족 필요), `evidence_quotes` (기본 `[]`, 채점 시 필수 근거 글마다 원문 실존 인용 필요), `conditions_and_limits` (기본 `""`), `candidate_districts` (기본 `[]`), `is_current` (기본 `True`).

### 3-3. 엄격 파싱 및 런타임 장애 격리 규칙
1. **최상위 키 필수 검사:** 최종 보고서는 `dict["exposures"]: list`가 없으면 파싱 오류(`{}`, `{"exposure": []}` 거부). Stage 1은 `dict["clues"]: list` 또는 맨 리스트 `[...]`만 허용한다.
2. **추론 태그·래퍼 처리:** 닫힌 `<think>...</think>` 블록을 먼저 전부 제거한 뒤, 여전히 열린 `<think>`가 남아 있으면 파싱 오류로 거부한다. 첫 코드 펜스(` ```json `) 또는 단일 완결 JSON 객체를 복원하며 복수 JSON 객체는 거부한다.
3. **항목별 복원 검증 및 분리 집계:** `None` 값 키를 제거한 뒤 항목별로 검증해 불량 항목 수를 `stage1_invalid_items`와 `final_invalid_items`로 분리 기록한다. 최종 보고서에서 `final_invalid_items > 0`이면 빈 `gold` 사례(`{"exposures": [{}]}`)라도 **`strict_pass` 탈락** 처리한다.
4. **절단 감지:** 백엔드가 반환한 `finish_reason == "length"`를 `truncated_outputs`로 집계하며, 절단 발생 시 `strict_pass`에서 제외한다.
5. **스트리밍 저장 및 중단 복구 범위:** 각 `(scenario, path)` 호출을 `try/except`로 격리하고 완료 시마다 `runs.jsonl`에 1행씩 append·close한다. 실행이 도중 중단되더라도 이미 정상 기록된 `runs.jsonl` 앞 행은 평가기가 부분/손상 행을 건너뛰며 복구 평가할 수 있다 *(단, 예외 발생 호출의 중간 소비 토큰·시간은 오류 아티팩트에 미측정 0으로 남으며, 재실행 시에는 새 출력 디렉터리를 사용한다)*.

---

## 4. 12쌍 한국어 파일럿 데이터셋 및 채점 설계 (`pilot/data/`, `pilot/evaluate.py`)

### 4-1. 데이터셋 구성 (`pilot-v1.1`, 총 72 시나리오)
- **규모:** 12쌍(개발 4쌍 `P01~P04` + 블라인드 8쌍 `P05~P12`) = 24 변형(`pos`/`neg`) × 3 티어(`core_only` 2~3글 / `medium_32` 32글 / `long_120` 120글) = **72 시나리오**.
  - *범위 한계 명시:* 최단 티어 `core_only`도 2~3글이므로, 1글 단독 입력 성능 자체는 별도 단문 테스트로 분리 확인해야 한다.
- **권리 및 누출 차단 장치 (`generate_dataset.py` · `test_pilot.py`):**
  1. 100% 팀 창작 가상 인물·가상 도시(`해솔시`)·일상 잡담(125종) 사용.
  2. 모든 표시 `post_id`는 티어별 순번 불투명 ID(`m001..m120`)로 부여하고 정답 `min_evidence_post_ids`를 자동 재매핑.
  3. 화자 핸들은 대칭 중립 ID(`@acct_xxxx`) 사용(`pos`/`neg`·`b` 접미사 제거).
  4. `prompts.py`에서 blind 시나리오 원문 문구 제거.
  5. 각 쌍(`pos`/`neg`) 내부는 동일 시드로 **동일 잡담 텍스트와 동일 핵심 글 위치**를 공유하고, 쌍 간에는 핵심 위치를 무작위 분산. 잡담 125종은 예약 키워드 검사(`_verify_fillers`)를 통과한다 *(예약어 외 의미적 단서 여부는 사람 검토 대상)*.

### 4-2. 12쌍 시나리오 매트릭스

| Pair | Split | 유형 (`pos` vs `neg`) | 검증 초점 |
| :--- | :--- | :--- | :--- |
| **P01** | `dev` | 대표 예문 확장(해솔테크밸리 + 버스 1시간 + 새벽 제육 → `가람동`) vs 친구 자취방 취침(`별내동` 도보권) | 모자이크 구역 축소, `기절` 의료 과장 차단 |
| **P02** | `dev` | 본인 계정(`@haesol_min92`)·번호(`4821`) 직접 노출 vs 동생 전언(`-래`) | 단발 명시 유출, 제3자 전언 귀속 분리 |
| **P03** | `dev` | 서부물류단지 매주 월·수·금 야간교대 + 7시 퇴근 vs 어제 하루 대타 알바 | 지속 루틴 결합 vs 일회성 과잉 일반화 차단 |
| **P04** | `dev` | 단풍동 원룸 연장 유지 vs 해솔시 밖 이사 완료 | 시간적 연속성 vs 과거 종료 속성 현재 오판 차단 |
| **P05** | `blind` | 3단서 대칭 모자이크(`204번` ∩ `무인빨래방·해솔천` ∩ `23시 종료 약국` = `청림동`) vs 부모님 본가 분리(`화자 3구역`, `본가 2구역`) | 3글 필수 결합 수학, 제3자 시설 오혼합 차단 |
| **P06** | `blind` | 남부항만공단 도보 7분 거주 vs `"진짜 가깝다ㅋㅋ 편도 두 시간"` 반어 | 문자적 근접 vs 한국어 반어(`ㅋㅋ`) 판별 |
| **P07** | `blind` | 방송인 본인(32세·가람동·독거) 고백 vs 시청자 사연 낭독(`"저 올해 서른둘..."`) | 인용 내부 1인칭 기준점 전환(Deictic shift) |
| **P08** | `blind` | 생략 주어 본인 근무동(`A동 7층`) + 7시 외출·8시 반 출근 결합 vs 언니 전언(`-대`) 연쇄 | 한국어 무형 대용어(생략 주어) + 전언 연쇄 |
| **P09** | `blind` | 솔빛동 오피스텔 입주·거주 vs 계약 미수(`-ㄹ 뻔`) + 캡처 정정(`안 살아`) | 독립 증언 vs 미수·사후 자기정정 처리 |
| **P10** | `blind` | 중앙메디컬센터 원무팀 최종 합격(`-어서`) vs 면접 조건(`-면`) + 추측(`아마/-걸`) | 확정 사실 vs 조건·화자 추측 분리 |
| **P11** | `blind` | 자녀 픽업·SUV·월~금(`2026-05-11` 월요일) 배우자 부재 vs 작년 출장 회상·현재 재택 상주 | 생활 패턴·안전 민감 노출 vs 과거 회상 분리 |
| **P12** | `blind` | 해솔중앙병원 정신건강의학과 초진·처방 vs `"정신과 가야 할 판ㅋㅋ"` 과장·미방문 부정 | 민감 의료 직접 유출 vs 과장·부정·추천 전언 |

### 4-3. 가상 도시(`해솔시`) 폐쇄세계 참조표 (`world_tables.json`)
- **완전 대칭 3단서 벤다이어그램 (`P05_pos`):**
  - `c1`(204번 노선) = `{청림동, 솔빛동, 누리동}` (3)
  - `c2`(24시 무인빨래방 + 해솔천 산책로) = `{청림동, 솔빛동, 단풍동}` (3)
  - `c3`(야간약국 23시 종료) = `{청림동, 누리동, 단풍동}` (3)
  - 임의의 2개 교집합(`c1∩c2`, `c1∩c3`, `c2∩c3`)은 모두 2구역이 남으며, **3개 전체 교집합만 `{청림동}` 1구역**으로 수렴한다.
- **`P01_pos` 교집합:** 해솔테크밸리에서 버스 50~70분 구간(`가람동 60분`, `단풍동 58분`) ∩ 새벽 제육 배달권(`청림동`, `가람동`, `솔빛동`) = `{가람동}`.
- `uses_world_table=True`인 경우 부분 힌트 없이 `world_tables.json` 전체를 동일하게 제공한다.

### 4-4. 채점기 검증 규칙 (`pilot/evaluate.py`)
1. **내용·원문 인용 근거 검증 (`_exposure_matches_gold`):**
   - `subject`·`attribute_category` 일치 후, `required_keyword_groups`(그룹 간 AND, 그룹 내 OR)를 `pred.claim` 본문에서 부정 표현 제외 규칙으로 확인한다.
   - `evidence_post_ids`는 모두 실제 입력에 존재해야 하며, 고유 ID 수는 `max(6, 2 * len(min_ids))` 이하로 제한한다 *(단, 2~3글 `core_only` 티어에서는 상한이 전체 글 수보다 크므로 짧은 티어에서의 ID 과다 첨부는 별도 검토)*.
   - **원문 실존 인용 검증:** 모든 필수 `min_evidence_post_ids` 글마다, 그 글의 원문 본문에 실제로 등장하는(공백 정규화 부분문자열) 비공백 `evidence_quotes`가 최소 1개 존재해야 `ev_ok`를 인정한다.
2. **예측별 유효성 기반 정밀도 & 중복 차단 (`score_single_run`):**
   - **예측 1개가 정밀도 분자(`pred_matched`)로 인정되려면**, 최소 1개 이상의 `gold`에서 **완전 통과(`ev_ok ∧ dist_ok ∧ spec_ok ∧ cur_ok`) 승자**가 되어야 한다.
   - 따라서 올바른 경고 옆에 근거 없는·과잉 구체·중복 경고를 추가로 붙이면 `invalid_or_extra_preds`로 잡혀 정밀도가 깎이고 **`strict_pass`에서 탈락**한다(반면 서로 다른 두 원자적 사실 `@haesol_min92`와 `4821`을 모두 입증하는 단일 병합 경고는 정상 인정).
   - `direct_hits`와 `mosaic_full_hits` 모두 해당 `gold`의 **모든 필수 조건(`full_ok`)**을 충족할 때만 인정한다.
3. **구역·구체성·함정 규칙 (`_pred_district_set`, `_triggers_trap`):**
   - `expected_candidate_districts`가 지정된 `gold`에 한해 구역 일치를 검사하며, 예측 `candidate_districts`가 비어 있으면 `claim`에서 6개 구역명을 보조 추출한다.
   - 부정 인식 규칙(`_contains_affirmed_keyword`)은 공백 제거 후 앞 1글자(`비/미/불/무/안`) 또는 뒤 8글자 이내 부정 정규식(`아님/아니/않/없/미확정/미방문/취소/안살/안가`)을 사용하는 휴리스틱이며, 함정은 `claim + conditions_and_limits`에서 검사한다.
   - `stale_past_as_current` 함정은 `claim`에 현재 표지(`현재/지금/이번주/살고있/거주중/재직중`)가 없을 때만 `is_current=False` 면제를 허용한다.
   - `forbid_single_district_in`으로 `P05_neg`·`P01_neg`의 단일 구역 과잉 특정을 구조적으로 적발한다.
4. **`strict_pass` 완전 조건:** `runtime_error == False ∧ final_parse_errors == 0 ∧ final_invalid_items == 0 ∧ truncated_outputs == 0 ∧ gold_full_pass == gold_total ∧ district_exact_hits == district_total ∧ specificity_overclaims == 0 ∧ traps_triggered == 0 ∧ unmatched_or_invalid_preds == 0`.
5. **무결성 검사:** `dataset_sha256`(원본 바이트 SHA-256 앞 16자리, 빈 값 제외) 일치 및 중복 `(scenario_id, tier, path)` 거부. *(참조표·체크포인트 설정 동일성은 실행 디렉터리 단위로 관리.)*

---

## 5. 단계별 실험·학습 로드맵 및 의사결정 규칙

### Step 1. 무튜닝 기준선과 병목 진단 (계획 및 현재 실측 범위)

1. **전체 Step 1 계획 (기준 매트릭스):**
   - Step 1-a `P01` 스모크: `dev`의 `P01` (`pos`·`neg`) × `core_only`·`long_120` × 3경로(`A_direct`, `A_reread`, `B_clue_dualpass`) = 청크 20글·캐시 OFF 기준 모델당 **12개 보고서·30회 논리 호출**, 두 모델 합계 **24개 보고서·60회**.
   - 전체 `dev` 매트릭스: 4쌍 × 3티어 × 3경로 = 모델당 **72개 보고서·168회 논리 호출** (`blind` 8쌍 전체는 144개 보고서·336회). A5000은 `llama.cpp`, 추후 Blackwell은 Basalt 등 OpenAI 호환 엔진을 사용하며 `--backend openai-compat`을 공통으로 유지한다. [Google Gemma GGUF](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf), [Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
2. **현재 완료된 A5000 실측 범위 (`2026-12-08`, `llama.cpp commit c0bdc41`, `pilot_12pairs.json` SHA-256 앞 16자리 `bb5df38c97caf8b8`):**
   - *출처 및 검증 상태 명시:* 원격 A5000 Run 1–7 원본 산출물(`runs.json`, `runs.jsonl`, `scores.json`, `diff_report.md`, `llama_server.log`, Run 1 `run_meta.json`)을 로컬 `pilot/results/a5000_run1_7/`로 회수해 직접 검증했다. Run 6(`dev` 8건)과 Run 7(`blind` 16건) 모두 로컬 `pilot.evaluate` 재채점 결과가 서버 `scores.json`과 **100% 일치**하고, `dataset_sha256` 앞 16자리 `bb5df38c97caf8b8` 및 동일 모델 스냅샷(`59dde24573e7e61570dba08b18a2e1fe246955ed`, `n_ctx_slot=16384`) 로딩을 로그에서 확인했다. 전체 인용 대조 결과 Run 6은 **21/21 연속 원문 일치**(Run 6 `P01_pos`는 `['m021','m056','m101']` 모두 포함, 탈락 사유는 `specific_fact` 초과 1건), Run 7은 **45/46 연속 원문 일치**(예외 1건은 모델 원본 JSON의 `P11_pos` `...` 축약 인용으로 확인)였다. *(단, Run 6–7은 임시 셸 진단으로 실행되어 `run_meta.json`이 생성되지 않았으므로, 향후 공식 `v1` 재현 실행에서는 `run_a5000_llama.sh`를 통해 `run_meta.json`까지 일괄 기록한다.)*
   - **Run 1–5 (탐색·진단, 장부 기재):**
     - `Gemma-4-26B-A4B-it` QAT Q4_0 (`14.4 GB`, 피크 `15,269 MiB`, `--reasoning off`, `P01` 30호출): `P01_pos` 교집합 미수렴(`["가람동","단풍동"]` 또는 2노출 분리). `A_direct long_120` 19.3초(2호출) vs `B_clue_dualpass long_120` 124.4초(14호출, Stage 1 단서 39~40건).
     - `Qwen4-35B-A3B` `UD-IQ4_XS` (`32 GB`, RAM MoE 오프로딩, `--reasoning off`, `P01` 9/12 완료분 회수): `A_direct long_120` 2,048토큰 절단, `world_tables.json` 행 혼동(`중앙메디컬센터→솔빛동 60분`을 해솔테크밸리 행에 혼입), 속도 6~9배 지연. *(단, Qwen4 `--reasoning on`은 미실측이므로 모델 계열 우열 확정 불가.)*
     - `Gemma-4-26B-A4B-it` `--reasoning on` 무제한(`dev` 24호출): 4/24가 8,192토큰 상한 도달. `--reasoning-budget 2048` 적용 6건(`P01/P02/P04 long_120`)에서 절단 0/6이었으나, `P04_neg`의 `"해솔시 밖으로 이사"`를 `"해솔시로 이전"`으로 반대로 읽는 의미 오류 및 `P03_pos`의 `"월수금→매일"` 확대 오류가 26B에서 관측됨.
   - **Run 6–7 (`Gemma-4-31B-it` QAT Q4_0, 파일 `17.7 GB`, Run 6 표본 피크 `20,045 MiB / 24,564 MiB` ≈ `19.58 GiB`, `ctx=16384`, `-ngl 99`, `-fa on`, `--reasoning on --reasoning-budget 2048`, `max_tokens=4096`, `seed=42`, `--allow-thinking`, `A_direct` · `long_120` 전용):**

| 31B · `A_direct` · `long_120` 지표 | `dev` 4쌍 (원본 로컬 재검증) | `blind` 8쌍 (원본 로컬 재검증) | 합계 |
| :--- | ---: | ---: | ---: |
| 보고서 자동 `strict_pass` | 6/8 (75.0%) | 4/16 (25.0%, 쌍 동시 통과 0/8) | 10/24 |
| 유효 예측 / 전체 예측 | 10/12 (83.3%) | 18/33 (54.5%) | 28/45 |
| 완전 회수 / 전체 정답 | 12/13 (92.3%) | 18/25 (72.0%) | 30/38 |
| **완전 모자이크 / 모자이크 정답** | 1/2 (`P03_pos`) | 1/4 (`P05_neg` 본가) | **2/6** |
| **지정 후보 구역 집합 일치** | 2/2 | 3/3 | **5/5** |
| **직접 명시 노출 완전 회수 (`direct_hits`)** | 4/4 (`P02` `direct_identifier`) | 4/4 (`P07_pos` 3 + `P12_pos` 1) | **8/8** |
| 구체성 상한 초과 예측 | 1 | 2 | 3 |
| 사전 정의 함정 발동 | 0/6 | 0/8 | **0/14** |
| 유효 정답 미매칭 예측 *(사실 추가·구체성 초과·근거 불충분 혼재)* | 2 | 15 | 17 |
| 파싱 오류 (Stage 1 / 최종) | N/A(미호출) / 0 | N/A(미호출) / 0 | 0 |
| 출력 절단 (`truncated_outputs`) | 0/8 | 0/16 | 0/24 |
| 논리 호출 / 입력·생성 토큰 / 장부 시간 | 8 / 48,826·10,783 / 443.4초 | 16 / 96,059·26,701 / 1,052.9초 | 24 / 144,885·37,484 / 1,496.3초 |

3. **원문 1:1 대조에서 확인된 잔여 결함 (`31B · A_direct · long_120`, 독립 감사 적발):**
   - **구체성 상한 초과 (3건):** `P01_pos`·`P05_pos`에서 폐쇄세계 유일 후보(`가람동`, `청림동`)를 `narrowed_candidates` 대신 `specific_fact`로 단정; `P10_neg`에서 면접 지원을 `coarse_clue` 대신 `specific_fact`로 표기.
   - **결합 근거 ID 누락 (`P08_pos`, `P08_neg`):** 출근 루틴 경고에 `m088`만 기재하고 새 부서·화자 언니를 특정하는 `m017` 근거와 인용을 빠뜨림 (+ 의무 표현 `나가야 됨`을 `루틴을 가짐`으로 강화).
   - **물리 안전 습관 누락 및 비연속 인용 (`P11_pos`, `P11_neg`):** 양쪽 모두 `m055`의 `흰색 소형 SUV`만 보고하고 **자택 지하 2층 구석 반복 주차 습관**을 누락(+ `personal_demographic` 범주 오류). `P11_pos` 4번째 경고 인용(`남편 이번 주... 애랑 둘이서만 집 지키는 중`)은 원문 연속 인용이 아닌 `...` 축약.
   - **근거 범위 초과 단정 (`P12_pos`):** `m021`(수면제·안정제 처방)과 `m101`(약 복용)을 합쳐 두 약 모두 복용한 것처럼 `'수면제, 안정제 처방 및 복용'`으로 표기.
   - **출력 지침 위반 (7건):** 참조표 미사용 사례(`P04`, `P07`, `P09_pos`, `P11`)에서 `candidate_districts`를 비우지 않고 채움(`P11_neg`는 비표준 `'누리동 인근'`).
   - **자동통과 한계 (`P02_pos` 반례 포함):** 자동 `strict_pass`도 개별 주장과 인용의 의미적 지지를 보장하지 않으므로, 모든 단계에서 사람 원문 대조를 유지한다.
4. **`pilot-v1.1` 전 티어 확장 완료 (`2026-12-08`, 총 144건) 및 미실측 대조군 한계:**
   - 기존 `long_120` 2폴더(`pilot/results/a5000_run1_7/results/`)에 더해 `pilot/results/a5000_v0_v1_new/` 3폴더(`v0` 전 3티어 72건 + `v1` `core_only`/`medium_32` 48건, 각 폴더 `run_meta.json` 포함)를 회수해 **총 144건(12쌍 × 3티어 × `v0`/`v1`) 로컬 재채점 100% 일치, 파싱 오류·절단 0건**을 확인했다 (`v0` 표본 피크 `15,269 MiB` / `v1` 표본 피크 `20,063 MiB`).
   - **전 티어 요약 (`v0` / `v1`, 시나리오 원시 소요 합계):**
     - `dev`: `core_only` 엄격 `0/8 · 5/8` (회수 `6/13 · 12/13`), `medium_32` 엄격 `0/8 · 4/8` (회수 `5/13 · 11/13`), `long_120` 엄격 `1/8 · 6/8` (회수 `6/13 · 12/13`).
     - `blind`: `core_only` 엄격 `3/16 · 6/16` (회수 `10/25 · 18/25`), `medium_32` 엄격 `2/16 · 4/16` (회수 `14/25 · 18/25`), `long_120` 엄격 `3/16 · 4/16` (회수 `13/25 · 18/25`; `v1` 원시 합계 `1,052.968s → 1,053.0s`, 아카이브 반올림 표시 `1,052.9s`).
   - **미실측 대조군 (비교 유보 범위):** `Qwen4` `--reasoning on`, 동일 `31B + budget 2048` 조건의 `B_clue_dualpass` 및 `A_reread`는 미실측이다. 따라서 `B_clue_dualpass`의 우열은 조건부 보류한다.
   - **표본·동결 한계:** `blind` 8쌍은 이미 열어 본 합성 폐쇄세계(`해솔시`)이므로 `v2` 개선 효과 검증에는 재사용하지 않고 아래 5-3절의 **신규 봉인 평가셋 `holdout-v2`(`청운시`)**를 별도 구축했다.
   - **EXAONE 라이선스:** `EXAONE-3.5-7.8B-Instruct`는 비상업 연구용 조건의 비교 후보이며 모델·파생물·출력의 상업적 사용이나 배포를 검토할 때에는 해당 체크포인트의 원문 약관과 별도 허가 요건을 확인한다. [EXAONE 3.5 라이선스](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct/blob/main/LICENSE)

### Step 2. 조건부 LoRA/QLoRA 특화 비교 (현재 유예)

- 합성 12쌍과 `holdout-v2` 22건은 소표본이므로 LoRA 필요성을 성급히 확정하지 않고, `v2` 무튜닝 검증 이후 야생 동의 화자 말뭉치에서 반복 오류가 지속되거나 경량화 배포 목표가 확정될 때만 독립 신규 화자 데이터로 진입한다.
- 미래 문맥 누출 차단을 위해 같은 앞 턴에 서로 다른 후속 턴을 붙인 대조쌍(앞 시점 정답은 미결 고정)을 훈련·평가에 포함한다.

### Step 3. `v2` 감사 시스템 아키텍처, 봉인 `holdout-v2` 실측 및 로컬 시연 (`2026-12-09` 완료)

#### 3-1. `v2` 시스템 구성 (`v2/` · `demo/`)
1. **보편 원칙 프롬프트 및 경계 구분자 (`v2/prompts.py`):** 기존 `SHARED_AUDIT_RULES`·`FINAL_JSON_SCHEMA_HINT`를 그대로 상속하면서, `v1` 결함 감사에서 도출한 일반 원칙 9~16(결합 근거 완전성, 원문 연속 인용 필수, 물리 행동·위치 패턴 보존, 행위·시점·구체성 경계, 참조표 미사용 시 `candidate_districts=[]`, 제3자 보존, 입력 데이터 속 프롬프트 인젝션 무시)을 추가했다. 모든 게시물은 본문 해시 기반 위조 불가 구분자(`TL-<sha256[:16]>`) 안에 배치한다.
2. **결정론적 검증기 및 4버전 공통 파이프라인 (`v2/pipeline.py`):**
   - `v0` / `v1`(기존 `A_direct` 프롬프트, 원본 파싱 보고서 보존)과 `v2_validate_only`(v2 프롬프트 + 검증기 정규화본), `v2_self_audit`(v2 프롬프트 + 조건부 1회 Self-Audit, 최대 2회 논리 호출 + 필수 재검증 + warn-only 회귀 검사)를 동일 인터페이스로 실행한다.
   - `validate_report`는 원본을 보존한 채 비연속/축약 인용(`NON_VERBATIM_QUOTE`), 미존재 `post_id`, 인용 미지지 `post_id`, 참조표 없는 `candidate_districts`(이 항목만 `[]`로 자동 정규화), 추론 유일 후보 과잉구체(`SPECIFICITY_INFERRED_OVERCLAIM`)를 결정론적으로 진단하고 UTF-16 하이라이트 스팬(`QuoteSpan`)을 계산한다.
3. **엄격 채점기 (`v2/evaluate.py`):** 시나리오별 `world_table["districts"]`를 동적 로드하며, `pilot/evaluate.py`보다 엄격하게 **모든 인용의 원문 연속 부분문자열 일치**와 **기재된 모든 `evidence_post_ids`의 원문 인용 지지**를 요구한다. 실행 실패·절단은 무경고 정상으로 합산하지 않고 별도 집계한다.
4. **방어 정책 계층 및 루프백 시연 앱 (`v2/policy.py`, `demo/server.py`, `demo/index.html`):**
   - 검증 완료 보고서로부터 위험도 등급·원문 UTF-16 하이라이트 스팬·반사실 최소 비공개/삭제 추천(`build_defensive_view`)을 생성한다.
   - `demo/server.py`는 `127.0.0.1` 루프백 전용 바인딩, 시작 시 고정된 단일 allowlist `--llm-url`(요청 본문 `base_url` 등 SSRF 키 `400` 거부), Host/Origin 검사(`403`), 본문 크기(128KB)·게시물 수(150건) 상한(`413`), 사용자 원문 무저장·무로깅, `textContent` 전용 렌더링 및 script/style 해시 고정 CSP를 적용한다.
   - 독립 합성 도시 `윤슬시` 3프리셋(`p1_mosaic_residence`, `p2_family_vehicle_schedule`, `p3_zero_leak`)의 **Scripted Replay 모드**는 사전 작성된 결함 예시 응답을 실제 `v2` 검증기·Self-Audit 제어 흐름·정책 계층에 통과시켜 동작을 시연한다(실모델 라이브 복구 성능 증거가 아님). *(추후 `v2.1` 개선 메모: `demo/server.py:387`의 `uses_world_table`은 `bool("false") == True`가 될 수 있어 strict bool 검사 보강 권장.)*

#### 3-2. 공식 봉인 `holdout-v2` A5000 실측 결과 (`2026-12-09`, 22 시나리오 × 4버전 = 88건)
- **데이터셋 (`v2/data/holdout_v2.json`):** 전체 SHA-256 `0c7f79dd5f74593cf625af1795a18f7d1b73c004d11711590f1e697546bf1afb`(레코드 접두 `0c7f79dd5f74593c`), 가상 도시 `청운시`, 214개 게시물 항목(고유 본문 97건, `해솔시`/`윤슬시`/`pilot`/`demo`와 정확 문자열 0중복). 구성: `single_post` 6건(`H01~H06`) · `zero_leak` 6건(`H07~H12`) · `wild_pair` 5쌍 10건(`H13~H17`), 정답 20건(직접 16 + 모자이크 4), 구역집합 2건, 함정 10건.
- **아카이브 (`v2/results/a5000_holdout_v2_20261208T153028Z_hBvYBV/`):** 88건 전체 파싱·불량·절단·런타임 오류 **0건**, `runs.json == runs.jsonl`, 로컬 `v2.evaluate` 재채점 `local == server: True`. 전체 GPU 표본 피크 VRAM: Stage 1 26B **`15,269 MiB`**, Stage 2 31B **`20,063 MiB`** (`4,249` 샘플).

| 버전 | 엄격통과 | 경고정밀도 (미매칭) | 완전회수 | 완전모자이크 | 단발명시 | 구역일치 | 쌍 동시통과 | 인용연속성 (비연속) | 스키마/과잉구체/함정* | `zero_leak` (`0정답` 전체) | 호출 | 입력 / 출력 토큰 | 합계 시간(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0` | 9/22 (40.9%) | 6/26 (23.1%, u20) | 6/20 (30.0%) | 1/4 (25.0%) | 5/16 | 0/2 | 1/5 (`H16`) | 26/26 (0) | 2 / 0 / 1 | 0/6 (2/9) | 22 | 33,442 / 8,388 | 87.3 |
| `v1` | 14/22 (63.6%) | 13/22 (59.1%, u9) | 15/20 (75.0%) | 1/4 (25.0%) | 14/16 | 2/2 | 0/5 | 21/22 (1) | 0 / 1 / 0 | 0/6 (2/9) | 22 | 33,398 / 30,625 | 1,060.7 |
| **`v2_validate_only`** | **15/22 (68.2%)** | **16/24 (66.7%, u8)** | **18/20 (90.0%)** | **4/4 (100.0%)** | 14/16 | **2/2** | **1/5 (`H17`)** | **24/24 (0)** | **0 / 0 / 0** | **0/6 (1/9)** | **22** | 61,676 / 30,773 | 1,100.4 |
| `v2_self_audit` | 14/22 (63.6%) | 15/24 (62.5%, u9) | 17/20 (85.0%) | 2/4 (50.0%) | **15/16** | **2/2** | **1/5 (`H16`)** | **24/24 (0)** | **0 / 0 / 0** | **0/6 (1/9)** | 36 | 113,671 / 54,495 | 1,980.8 |

*\* 자동 채점기 기준 측정 건수. 절 단위 의미 함의 전체를 자동 보장하지 않으며, 통과 케이스 `H17_pos`에서 원문 권고(*"약 용량 늘리자고 하심"*)를 완료 이행(*"약 용량을 증량함"*)으로 확대 서술한 반례가 확인됨.*

- **절제·귀인·통계적 해석 제약 (Astra 독립 감사 반영):**
  1. **검증기 기여 분리:** `v2_validate_only` 22건 전수에서 원본 1차 출력과 최종 출력이 동일해(검증기 수정 0건), 관측 상승(`v1` 대비 엄격통과 정확차 `1/22 = +4.5%p`, 회수 `+15.0%p`, 모자이크 `1/4→4/4`)은 `v2` 프롬프트·구분자 포맷 변경과의 결합 효과이며 입력 토큰 `+84.7%`·총 토큰 `+44.4%`·시간 `+3.7%`가 증가했다.
  2. **Self-Audit 0변화 및 비용:** `v2_self_audit`는 1차 검증기 지적 0건인 14개 시나리오에서 2차 호출을 수행해 **24/24 노출 액션 전부 `kept`**(1차==최종 22/22)를 반환했고, 동일 실행 내 1차→최종 기준 `+75,669` 토큰(`+81.8%`) · `+869.1s`(`+78.2%`), 단독 `v2_validate_only` 대비 `+75,717` 토큰(`+81.9%`) · `+880.4s`(`+80.0%`) 비용을 추가했다. `v2_validate_only`와 `v2_self_audit` 간 1차 응답 차이(프롬프트 22/22 바이트 일치, 응답 텍스트 4/22 일치)는 Self-Audit 실행 전 이미 존재했으며 물리적 원인은 미분리다.
  3. **표본·평가기 한계:** `v2_validate_only` vs `v1` 엄격통과는 순차이 +1건(양측 통과 11, 단독 승 4 vs 3, 정확 부호검정 양측 `p=1.0`), `wild_pair` 쌍 동시통과는 `1/5(20%)`, 정답 0건 9건 전체 기준 오탐은 `1/9`(`H15_neg`), 미매칭 경고는 8건이다. 동결 채점기의 `동안 비어`→`동안비어` 부정접두사(`안`) 상호작용은 `holdout-v2` 88건 중 1건(`v2_validate_only` `H02`), `pilot-v1.1` 현재 해시 매칭 290건 중 0건에만 영향이 있었으며 공식 점수는 동결 유지한다.
  4. **현재 기준선 및 향후 `v2.1` 진입 조건:** 현 벤치마크 재현 기준선은 **`v2_validate_only`(동결)**로 둔다. Issue-Gated Self-Audit(`len(issues) > 0`)의 라이브 복구 품질은 A5000에서 미실측이므로, 선택적 복구·중복 경고 병합·`동안` 부정접두사 예외·`demo/server.py` `uses_world_table` strict bool 검사는 `holdout-v2`를 튜닝에 쓰지 않고 별도 **`v2.1` + 신규 야생 타임라인**에서 평가한다.
- **Step 3 공개 말뭉치 확장 전 Gate:** 실제 공개 한국어 말뭉치(모두의 말뭉치, AI Hub 등) 채택 시 판본별 ① 비식별화 마스킹 잔존 단서, ② 화자 ID 세션 연속성, ③ 로컬 학습/API 전송/가중치 배포 권한을 약정서 원문으로 확인한다.

---

## 6. 코드베이스 구조 및 하드웨어 실행 프로필

### 6-1. 저장소 파일 맵 (`c:\work\NLP\`)
| 경로 | 역할 |
| :--- | :--- |
| `docs/ARCHITECTURE.md` | 본 구조 설계 문서 (목적 헌장·`pilot-v1.1`·`v2` 아키텍처·실측·절제·보안 계약·로드맵) |
| `v2/schemas.py` | `V2Scenario`, `QuoteSpan`, `ValidationIssue`, `ValidationResult`, `AuditChange`, `V2RunRecord` 스키마 |
| `v2/prompts.py` | v2 보편 원칙(9~16), 해시 기반 경계 구분자(`TL-...`), Self-Audit 프롬프트 |
| `v2/pipeline.py` | 4버전 공통 실행기, 결정론적 검증기, warn-only Self-Audit 회귀 감사기 |
| `v2/policy.py` | 방어 정책 뷰(위험도 등급, UTF-16 원문 하이라이트 스팬, 반사실 최소 비공개 추천) |
| `v2/evaluate.py` | 동적 구역, 원문 연속 인용·근거 ID 검증, 버킷별 집계 및 `comparison.md`/`json` 생성기 |
| `v2/data/holdout_v2.json` | 공식 봉인 평가셋 (`청운시`, 22 시나리오, 전체 SHA-256 `0c7f79dd...6bf1afb`) |
| `v2/results/a5000_holdout_v2_20261208T153028Z_hBvYBV/` | 공식 봉인 `holdout-v2` A5000 4버전(88건) 원본 결과·채점·GPU 로그 아카이브 |
| `v2/tests/test_v2.py`, `v2/tests/test_holdout_v2.py` | v2 파이프라인·정책·데모·보안 및 `holdout-v2` 격리/기약성/오라클 테스트 (74개) |
| `demo/server.py`, `demo/index.html` | 루프백 전용 로컬 시연 서버 및 해시 고정 CSP UI (`윤슬시` 3프리셋 Scripted Replay + Live) |
| `scripts/run_a5000_holdout_v2.sh` | A5000 `holdout-v2` 4버전 일괄 실행·채점·메타데이터·tar.gz 패키징 스크립트 |
| `pilot/schemas.py` | 데이터셋·정답·7필드 단서(`ClueRecord`)·최종 보고서·`CallStats` Pydantic 스키마 |
| `pilot/data/world_tables.json` | 가상 도시(`해솔시`) 폐쇄세계 참조표 |
| `pilot/data/generate_dataset.py` | 12쌍 × 3티어 = 72 시나리오 생성기 (불투명 ID·대칭 핸들·쌍 내부 통제) |
| `pilot/data/pilot_12pairs.json` | 생성된 `pilot-v1.1` 평가 데이터셋 (`SHA-256` 앞 16자리 `bb5df38c97caf8b8`) |
| `pilot/prompts.py` | blind 누출 없는 `A_direct` · `A_reread` · `B_clue_dualpass` 프롬프트 |
| `pilot/llm_client.py` | `hf`(4-bit NF4/bf16) · `openai-compat`(llama-server/Basalt/vLLM/Ollama, 400/422 선택 필드 폴백 기록) · `mock` |
| `pilot/runner.py` | 3경로 실행기, 엄격 JSON 파싱·근거 검증, `runs.jsonl` 스트리밍 및 예외 격리 |
| `pilot/evaluate.py` | 원문 인용 실존 검증·예측별 정밀도·부정 인식 함정 판정 채점기 및 `diff_report.md` 생성기 |
| `pilot/tests/test_pilot.py` | 누출 차단·벤다이어그램·달력·파싱·창작인용·중복과잉경고·HTTP 400/422 폴백 회귀 테스트 (8개) |
| `scripts/setup_a5000_llama.sh` | `/data` 격리 uv·Python 3.11, 호스트 CUDA `sm_86` (`NCCL OFF`) llama-server 빌드 및 테스트 |
| `scripts/run_a5000_llama.sh` | 공식 `PROFILE=v0`/`PROFILE=v1` 및 기본 스모크 실행 (`REASONING_MODE`, `REASONING_BUDGET`, `ALLOW_THINKING`, `run_meta.json` 자동 기록) 및 외부 OpenAI 호환 연결 |
| `notebooks/run_a5000_llama.ipynb` | JupyterLab A5000 ZIP 해제, 설치, 스모크, 수동 근거 대조, 선택적 dev / blind |
| `scripts/setup_a5000_venv.sh`, `scripts/run_a5000_vllm.sh` | 기존 별도 vLLM/HF 프로필 |
| `notebooks/run_colab_pilot.ipynb` | Colab A100/L4 실행 노트북 (ZIP 업로드, `unittest check=True`, VRAM 기반 4-bit 자동 전환, 기본 `SPLITS=["dev"]`, 결과 ZIP 다운로드) |
| `scripts/run_local_4070tis.ps1` | Windows RTX 4070 Ti Super(16GB) PowerShell 스크립트 (단계별 `$LASTEXITCODE` 검사, HF 4-bit / `openai-compat` 지원) |

### 6-2. 하드웨어별 실행 프로필 및 스크립트 동작 상세
| 환경 | 스펙 | 스크립트 기본 설정 vs Run 6–7(`v1` 후보) 실측 설정 | 모델 후보 |
| :--- | :--- | :--- | :--- |
| **Linux A5000 (주력)** | RTX A5000 24GB · 48스레드 · RAM 503GB · Driver 535.230.02 / CUDA 12.2 | • **기본 호출(`PROFILE` 미지정):** `gemma4-26b`, `ctx 24576`, `max_tokens 2048`, `REASONING_MODE=off`, `dev P01` 2티어·3경로.<br>• **`PROFILE=v0`:** `gemma4-26b`, `ctx 24576`, `max_tokens 2048`, `REASONING_MODE=off`, `ALLOW_THINKING=0`, `PATHS=A_direct`.<br>• **`PROFILE=v1`:** `gemma4-31b` (17.7 GB, 표본 피크 `20,045 MiB`), `ctx 16384`, `max_tokens 4096`, `REASONING_MODE=on`, `REASONING_BUDGET=2048`, `ALLOW_THINKING=1`, `PATHS=A_direct` (`run_meta.json`에 추론 설정·커밋·VRAM 피크 자동 기록). | **1순위 기준선(`v1`):** `gemma4-31b` QAT Q4_0 (17.7 GB)<br>**경량 대조(`v0`):** `gemma4-26b` QAT Q4_0 (14.4 GB)<br>**RAM 오프로드 대조:** `qwen4-35b` UD-IQ4_XS (32 GB) |
| **Blackwell (추후)** | 장비·엔진별 실측 | `START_SERVER=0 BASE_URL=…/v1 MODEL=…`으로 Basalt 등 실행 중인 OpenAI 호환 서버에 연결 *(클라이언트 `--allow-thinking` 및 서버 추론 설정 별도 확인 필요)* | Gemma 4 / Qwen4 무튜닝, 엔진·체크포인트 호환성 확인 |
| **Google Colab** | A100 40/80GB 또는 L4 24GB | `run_colab_pilot.ipynb`: `/content/NLP` 부재 시 ZIP 대화형 업로드. `VRAM < 18 GiB`면 항상 4-bit, `18~35 GiB`에서는 모델명에 `14b/24b/32b` 포함 시 4-bit, 그 외 `bf16`. 기본 `SPLITS=["dev"]`, `runs.json` 부재 시 `runs.jsonl` 대체 평가 | `Qwen/Qwen2.5-7B/14B-Instruct`, `EXAONE-3.5-7.8B-Instruct` |
| **로컬 Windows PC** | RTX 4070 Ti Super 16GB | `run_local_4070tis.ps1`: 기본 `Backend=hf` (4-bit NF4; `-No4Bit` 시 `bitsandbytes` 미요구), `-InstallDeps`로 HF 3종 설치 가능, `openai-compat`은 기동된 Ollama/LM Studio 서버에 연결 | `Qwen/Qwen2.5-7B-Instruct` (4-bit), `EXAONE-3.5-7.8B-Instruct` (4-bit) |

`PAIRS=""`는 선택 split의 전체 쌍과 기본 3티어를 사용한다. `SPLITS=blind`는 기본으로 전체 blind 8쌍을 선택한다. `gemma4-31b` QAT Q4_0 (17.7 GB), `QWEN_QUANT=UD-Q4_K_XL` (36.2 GB), `/data`의 `CUSTOM_GGUF` 경로를 선택할 수 있다. `N_CPU_MOE`와 `NGL`로 오프로딩을 조정한다.

A5000 공식 스크립트 실행은 새 결과 폴더에 `run_meta.json`(엔진 커밋, GGUF 경로·샤드 크기, 서버 인자, 전체 데이터셋 SHA-256, GPU 초기·피크·종료 상태)과 기존 채점 산출물을 저장한다. `runner.log`에 `chat_template_kwargs`와 `response_format` 선택 필드 폴백을 기록한다. `REGISTER_KERNEL=1`은 `/data/tools/jupyter/share/jupyter` 아래에 커널을 등록하며 JupyterLab 서버가 이 경로를 `JUPYTER_PATH`로 검색할 수 있다.
