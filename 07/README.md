# 한국어 개인정보 노출 감사 시스템 (`pilot-v1.1` → `v2` · 봉인 `holdout-v2`)

0순위 목표(**한국어 단일·누적 구어 발화에서 실제로 유출된 개인정보·준식별자를 높은 정밀도로 추출하고, 원문 근거와 함께 객관적으로 진단·경고**)를 기준으로 설계·구현·실측한 방어적 개인정보 노출 감사 시스템이다.

- **1단계 (`pilot/` · `pilot-v1.1`):** 동일 오픈웨이트 모델에서 3경로(`A_direct` · `A_reread` · `B_clue_dualpass`) 및 `v0`(26B 무사고) vs `v1`(31B 사고 예산 2048) 기준선 비교 (가상 도시 `해솔시`, 12쌍 × 3티어 = 72 시나리오, A5000 144건 실측 완료).
- **2단계 (`v2/` · 봉인 `holdout-v2`):** `v1` 결함 분석에서 도출한 보편 원칙 프롬프트·경계 구분자·결정론적 인용/스키마 검증기·경량 Self-Audit·방어 정책 계층을 구현하고, **신규 봉인 평가셋 `holdout-v2`(가상 도시 `청운시`, 22 시나리오)**에서 `v0` → `v1` → `v2_validate_only` → `v2_self_audit` 4버전(88건)을 일괄 실측했다.
- **3단계 (`demo/`):** 루프백 전용 로컬 웹 시연 앱(`demo/server.py`, `demo/index.html`, 독립 합성 프리셋 `윤슬시` 3종, CSP·SSRF·CORS 보안 계약 및 Scripted Replay / Live 추론 지원).
- **4단계 (`phase1/`):** 공개 한국어 대화 데이터셋(`KDPII`) 기반 4경로(`v2_baseline` · `B0_clean_direct` · `L1_adapted_open` · `F0_frontier_ref`) 비교 평가 및 2단계 경계 필터링(`stage2_filter.py`) 하네스. 상세 실행법은 [`phase1/README.md`](phase1/README.md)를 참고한다.

> **공개 저장소(GitHub) 데이터 구성 안내:** 본 저장소에는 **공개 데이터셋([KDPII 수정판](https://zenodo.org/records/16759166), CC BY 4.0)**에서 발췌·주석한 대화 평가본(`phase1/frozen.jsonl` 25창, `phase1/frozen_v1_1_ext_kdpii10.jsonl` 10창, `docs/20261214_phase1_plan/kdpii_p01_candidates_25.jsonl` 25창)과 **자체 제작 합성 데이터셋**(`pilot/data/pilot_12pairs.json`, `v2/data/holdout_v2.json`, `docs/20261214_phase1_plan/eval_schema_and_examples.json`, `demo/` 프리셋)만 포함되어 있다. 외부 인터넷 방송·커뮤니티 기반 평가 자료(`just_chatting` 4창, `sns_community` 1창) 및 로컬 실행 결과 아카이브(`results/`)는 제외했다.

---

## 공식 실측 요약 (NVIDIA RTX A5000 24GB · `llama.cpp commit c0bdc41`)

> 아래 두 패널은 채점기 엄격도가 다르므로(`pilot-v1.1`은 공백 정규화 인용 허용, `v2`는 전체 인용 원문 연속 부분문자열 + 기재된 모든 `evidence_post_ids` 근거 확인) 별도로 해석한다. 모든 아카이브는 `runs.json == runs.jsonl` 및 로컬 재채점 100% 일치를 검증했다(`astra@codex-a` 읽기 전용 독립 감사 반영).

### 1. 봉인 `holdout-v2` 4버전 일괄 비교 (`청운시`, 22 시나리오 × 4버전 = 88건)

- **데이터셋:** `v2/data/holdout_v2.json` (`SHA-256`: `0c7f79dd5f74593cf625af1795a18f7d1b73c004d11711590f1e697546bf1afb`, 레코드 접두 `0c7f79dd5f74593c`) — `single_post` 6 · `zero_leak` 6 · `wild_pair` 10(5쌍), 정답 노출 20건(직접 16 + 모자이크 4), 구역집합 2건, 함정 10건. `해솔시`/`윤슬시` 및 `pilot`·`demo` 게시물과 정확 문자열 중복 0건.
- **아카이브:** `v2/results/a5000_holdout_v2_20261208T153028Z_hBvYBV/` (파싱 오류·불량 항목·출력 절단·런타임 실패 전건 **0건**, 전체 GPU 표본 피크 VRAM: Stage 1 26B `15,269 MiB` / Stage 2 31B `20,063 MiB`).

| 버전 | 모델 / 설정 | 엄격통과 | 경고정밀도 (미매칭) | 완전회수 | 완전모자이크 | 단발명시 | 구역일치 | 쌍 동시통과 | 인용연속성 (비연속) | 스키마/과잉구체/함정* | `zero_leak` 오탐 (`0정답` 전체) | 논리 호출 | 입력 / 출력 토큰 | 시나리오 합계(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0` | Gemma-4-26B-A4B (think off) | 9/22 (40.9%) | 6/26 (23.1%, u20) | 6/20 (30.0%) | 1/4 (25.0%) | 5/16 | 0/2 | 1/5 (`H16`) | 26/26 (0) | 2 / 0 / 1 | 0/6 (2/9) | 22 | 33,442 / 8,388 | 87.3 |
| `v1` | Gemma-4-31B (think 2048) | 14/22 (63.6%) | 13/22 (59.1%, u9) | 15/20 (75.0%) | 1/4 (25.0%) | 14/16 | 2/2 | 0/5 | 21/22 (1) | 0 / 1 / 0 | 0/6 (2/9) | 22 | 33,398 / 30,625 | 1,060.7 |
| **`v2_validate_only`** | **31B + v2 프롬프트 + 검증기** | **15/22 (68.2%)** | **16/24 (66.7%, u8)** | **18/20 (90.0%)** | **4/4 (100.0%)** | 14/16 | **2/2** | **1/5 (`H17`)** | **24/24 (0)** | **0 / 0 / 0** | **0/6 (1/9)** | **22** | 61,676 / 30,773 | 1,100.4 |
| `v2_self_audit` | 31B + v2 + 검증기 + Self-Audit | 14/22 (63.6%) | 15/24 (62.5%, u9) | 17/20 (85.0%) | 2/4 (50.0%) | **15/16** | **2/2** | **1/5 (`H16`)** | **24/24 (0)** | **0 / 0 / 0** | **0/6 (1/9)** | 36 | 113,671 / 54,495 | 1,980.8 |

*\* 자동 채점기 기준 측정된 위반 건수. 원문 절 함의(entailment) 전체를 자동 검증하지는 않는다(예: `H17_pos`는 자동 통과했으나 원문 *"약 용량 늘리자고 하심"*[권고]을 *"약 용량을 증량함"*[이행]으로 확대 서술).*

- **핵심 관측 및 해석 한계:**
  - 본 1회 실행에서 `v2_validate_only`가 엄격통과(`+27.3%p` vs `v0`, 정확차 `1/22 = +4.5%p` vs `v1`), 정밀도(`66.7%`, 미매칭 8건), 완전회수(`90.0%`), 완전모자이크(`4/4`, 2개 쌍 가족 `H13`·`H17`) 최고치를 기록했다. 단, `v1` 대비 엄격통과 순차이는 +1건(4승 3패, 정확 부호검정 양측 `p=1.0`), `wild_pair` 쌍 동시통과는 `1/5(20.0%)`, 정답 0건 전체 9건 기준 오탐은 `1/9`(`H15_neg`)이며, `v1 → v2_validate_only`는 시나리오 합계 시간 `+3.7%` 외에 **입력 토큰 `+84.7%` · 총 토큰 `+44.4%`**가 증가했다.
  - `v2_validate_only`의 22건 전수에서 원본 1차 출력과 최종 출력이 동일해(검증기 수정 0건), 관측 상승은 `v2` 프롬프트·구분자 포맷 변경의 결합 효과다.
  - `v2_self_audit`는 22건 전수 1차 검증기 지적이 0건인데도 노출이 존재하는 14건에서 2차 호출이 실행되어 **24/24 노출 액션이 전부 `kept`**(1차==최종 22/22)로 끝났다. 비용은 동일 실행 내 1차→최종 기준 **`+75,669` 토큰(`+81.8%`) · `+869.1s`(`+78.2%`)**, 단독 `v2_validate_only` 대비 **`+75,717` 토큰(`+81.9%`) · `+880.4s`(`+80.0%`)** 증가했다. `v2_validate_only`(`15/22`)와 `v2_self_audit`(`14/22`)의 1차 출력 차이(프롬프트 22/22 일치, 응답 텍스트 4/22 일치)는 Self-Audit 실행 전 이미 존재했으며 물리적 원인은 미분리다.
  - 동결 채점기 민감도 참고: `H02`의 `"동안 비어"`에서 공백 제거 후 `동안` 끝 `안`이 `NEG_PREFIX_CHARS`에 걸린 사례는 `holdout-v2` 88건 중 1건(`v2_validate_only` `H02`), `pilot-v1.1` 현재 해시 매칭 290건 중 0건이었다(공식 점수는 동결 유지).

### 2. `pilot-v1.1` 전체 실측 요약 (`해솔시`, 12쌍 × 3티어 × `v0`/`v1` = 144건)

- **데이터셋:** `pilot/data/pilot_12pairs.json` (`SHA-256` 앞 16자리 `bb5df38c97caf8b8`) — 개발 4쌍(`P01~P04`) + 블라인드 8쌍(`P05~P12`) = 24 변형 × 3 누적 길이(`core_only`, `medium_32`, `long_120`).
- **아카이브:** `pilot/results/a5000_v0_v1_new/` 3폴더 + `pilot/results/a5000_run1_7/results/` `long_120` 2폴더 (전 144건 로컬 재채점 일치, 파싱 오류·절단 0건).

| Split | Tier | 버전 | 엄격통과 | 경고정밀도 | 완전회수 | 모자이크 | 단발명시 | 구역일치 | 과잉구체 | 함정 | 소요시간(s)* |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `core_only` | `v0` / **`v1`** | 0/8 / **5/8 (62.5%)** | 6/15 (40.0%) / **10/13 (76.9%)** | 6/13 (46.2%) / **12/13 (92.3%)** | 0/2 / 1/2 | 0/4 / **4/4** | 1/2 / **2/2** | 0 / 1 | 0/6 / 0/6 | 35.6 / 327.2 |
| `dev` | `medium_32` | `v0` / **`v1`** | 0/8 / **4/8 (50.0%)** | 5/14 (35.7%) / **9/14 (64.3%)** | 5/13 (38.5%) / **11/13 (84.6%)** | 0/2 / 1/2 | 0/4 / **4/4** | 1/2 / **2/2** | 0 / 1 | 0/6 / 0/6 | 41.0 / 450.7 |
| `dev` | `long_120` | `v0` / **`v1`** | 1/8 / **6/8 (75.0%)** | 6/15 (40.0%) / **10/12 (83.3%)** | 6/13 (46.2%) / **12/13 (92.3%)** | 0/2 / 1/2 | 0/4 / **4/4** | 1/2 / **2/2** | 0 / 1 | 0/6 / 0/6 | 57.1 / 443.4 |
| `blind` | `core_only` | `v0` / **`v1`** | 3/16 / **6/16 (37.5%)** | 10/30 (33.3%) / **18/33 (54.5%)** | 10/25 (40.0%) / **18/25 (72.0%)** | 0/4 / 1/4 | 3/4 / **4/4** | 1/3 / **3/3** | 0 / 1 | 0/8 / 0/8 | 76.9 / 779.9 |
| `blind` | `medium_32` | `v0` / **`v1`** | 2/16 / **4/16 (25.0%)** | 14/31 (45.2%) / **18/32 (56.2%)** | 14/25 (56.0%) / **18/25 (72.0%)** | 0/4 / 1/4 | 4/4 / **4/4** | 1/3 / **3/3** | 1 / 2 | 1/8 / 1/8 | 88.5 / 971.5 |
| `blind` | `long_120` | `v0` / **`v1`** | 3/16 / **4/16 (25.0%)** | 13/36 (36.1%) / **18/33 (54.5%)** | 13/25 (52.0%) / **18/25 (72.0%)** | 0/4 / 1/4 | 3/4 / **4/4** | 0/3 / **3/3** | 1 / 2 | 0/8 / 0/8 | 125.1 / 1,053.0** |

*\* 시나리오별 원시 소요시간 합계(서버 기동 제외). \*\* `v1 blind long_120` 원시 합계 `1,052.968s → 1,053.0s`(아카이브 `diff_report.md` 반올림 누적 표시는 `1,052.9s`). 미실측 대조군(`Qwen4 --reasoning on`, `31B` `B_clue_dualpass`·`A_reread`)은 조건부 보류 유지.*

**사람 전수 대조 필수.** 자동 `strict_pass` 보고서(`pilot` `P02_pos`, `holdout-v2` `H17_pos` 등)라도 개별 절의 의미 함의를 완전 보장하지 않으므로, 모든 최종 결론은 원문 대조를 병행한다.

**EXAONE 라이선스.** `EXAONE-3.5-7.8B-Instruct`는 비상업 연구용 조건의 비교 후보이며 모델·파생물·출력의 상업적 사용 또는 배포 전 해당 판본의 원문 약관과 허가 요건을 확인한다. [EXAONE 3.5 라이선스](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct/blob/main/LICENSE)

---

## 환경별 실행

### 1. 테스트 검증 (로컬 / 서버 공통)

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s phase1/tests # 38 tests
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s v2/tests     # 74 tests
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s pilot/tests  # 8 tests
```

### 2. 로컬 방어 감사 시연 앱 (`demo/server.py`)

루프백(`127.0.0.1`) 전용 서버로, 사전 작성된 합성 결함 응답을 실제 `v2` 검증기·Self-Audit 제어 흐름·방어 정책 계층에 통과시켜 시연하는 **Scripted Replay 모드**와 로컬 OpenAI 호환 서버 연동 **Live 모드**를 지원한다.

```powershell
# 오프라인 Scripted Replay 전용 (GPU/외부 서버 불필요)
python -B demo/server.py --port 8500 --no-live

# 로컬 llama-server(127.0.0.1:8080) 연동 Live + Replay 겸용
# (주의: --allow-thinking만으로 A5000의 31B 모델·컨텍스트·reasoning-budget이 자동 복제되지 않음)
python -B demo/server.py --port 8500 --llm-url http://127.0.0.1:8080/v1 --allow-thinking
```

브라우저에서 `http://127.0.0.1:8500/` 접속.

### 3. Linux RTX A5000 · Driver 535.230.02 / CUDA 12.2

`/data/nlp_pilot`에 압축 해제 후 실행한다.

```bash
# 최초 1회 · Python 3.11 격리 환경 및 호스트 CUDA llama-server 빌드 (단일 GPU용 NCCL OFF 포함)
bash scripts/setup_a5000_llama.sh

# 공식 봉인 holdout-v2 4버전 일괄 실행 (v0 → v1 → v2_validate_only → v2_self_audit + comparison.md + tar.gz)
bash scripts/run_a5000_holdout_v2.sh

# pilot-v1.1 공식 프로필 실행 예시
PROFILE=v0 SPLITS="dev blind" PAIRS="" TIERS="long_120" bash scripts/run_a5000_llama.sh
PROFILE=v1 SPLITS="dev blind" PAIRS="" TIERS="long_120" bash scripts/run_a5000_llama.sh
PROFILE=v1 SPLITS="dev blind" PAIRS="" TIERS="core_only medium_32" bash scripts/run_a5000_llama.sh

# 실행 중인 OpenAI 호환 서버에 연결 (Basalt 등)
START_SERVER=0 ALLOW_THINKING=1 MAX_TOKENS=4096 BASE_URL=http://127.0.0.1:8000/v1 MODEL="<서버 모델 ID>" bash scripts/run_a5000_llama.sh
```

Python 3.11·빌드·캐시·커널은 `/data`에 격리한다. 시스템 Python 3.9.5와 `/data/GPU_test(삭제금지).ipynb`는 보존한다. 모델 파일은 `/data/hf_cache`에 저장한다. [Google Gemma GGUF](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf), [Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

### 4. Google Colab (`notebooks/run_colab_pilot.ipynb`) & 로컬 Windows (`scripts/run_local_4070tis.ps1`)

```powershell
# 오프라인 Mock 점검
.\scripts\run_local_4070tis.ps1 -Backend mock -Splits @("dev") -Tiers @("core_only")

# 최초 1회 HF 의존성 설치 + Qwen2.5-7B-Instruct 4-bit 실행
.\scripts\run_local_4070tis.ps1 -InstallDeps -Model "Qwen/Qwen2.5-7B-Instruct" -Splits @("dev")

# 로컬 Ollama / LM Studio 서버 연동
.\scripts\run_local_4070tis.ps1 -Backend openai-compat -BaseUrl "http://127.0.0.1:11434/v1" -Model "qwen2.5:7b-instruct"
```

---

## 출력 산출물 및 실행 파일 맵

- **`v2/results/a5000_holdout_v2_.../`:** 버전별 `runs.jsonl`·`runs.json`, `eval/comparison.md`·`eval/comparison.json`, `run_meta.json`, `gpu_samples.csv`, `runner_*.log`
- **`pilot/results/`:** 실행별 `runs.jsonl`·`runs.json`·`scores.json`·`diff_report.md`·`run_meta.json`·`runner.log`

| 경로 | 역할 |
| --- | --- |
| `v2/prompts.py` | v2 보편 감사 원칙(9~16), 해시 기반 타임라인 경계 구분자, Self-Audit 프롬프트 |
| `v2/pipeline.py` | `v0`/`v1`/`v2_validate_only`/`v2_self_audit` 공통 실행기, 결정론적 인용·스키마 검증기, 회귀 경고 검사기 |
| `v2/policy.py` | 방어 정책 계층(위험도 등급, UTF-16 원문 하이라이트 스팬, 반사실 최소 비공개/삭제 추천) |
| `v2/evaluate.py` | 동적 구역, 원문 연속 인용·근거 ID 검증, 버킷별 집계, `comparison.md`/`comparison.json` 생성기 |
| `v2/schemas.py` | `V2Scenario`, `ValidationResult`, `QuoteSpan`, `AuditChange`, `V2RunRecord` 스키마 |
| `v2/data/holdout_v2.json` | 공식 봉인 평가셋 (`청운시`, 22 시나리오, `SHA-256: 0c7f79dd5f74593c...`) |
| `v2/tests/test_v2.py`, `v2/tests/test_holdout_v2.py` | v2 파이프라인·정책·데모·보안 및 `holdout-v2` 격리/기약성/오라클 테스트 (74개) |
| `demo/server.py`, `demo/index.html` | 루프백 전용 로컬 시연 서버 및 해시 고정 CSP UI (`윤슬시` 3프리셋 Scripted Replay + Live) |
| `scripts/run_a5000_holdout_v2.sh` | A5000 `holdout-v2` 4버전 일괄 실행·채점·메타데이터·tar.gz 패키징 스크립트 |
| `scripts/setup_a5000_llama.sh`, `scripts/run_a5000_llama.sh` | `/data` 격리 CUDA `sm_86` llama-server 빌드 및 `pilot-v1.1` `PROFILE=v0/v1` 실행 |
| `pilot/` (`schemas.py`, `prompts.py`, `llm_client.py`, `runner.py`, `evaluate.py`, `data/`, `tests/`) | `pilot-v1.1` 3경로 파일럿 엔진, `해솔시` 12쌍 데이터셋 및 회귀 테스트 (8개) |
| `notebooks/run_a5000_llama.ipynb`, `notebooks/run_colab_pilot.ipynb`, `scripts/run_local_4070tis.ps1` | JupyterLab A5000 · Colab · Windows 실행 프로필 |
| `docs/ARCHITECTURE.md` | 전체 구조 설계 문서 (`pilot-v1.1` + `v2` 아키텍처·실측·절제·보안 계약·로드맵) |
