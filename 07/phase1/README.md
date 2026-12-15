# Phase 1 한국어 개인정보 추출 비교

저장소 루트에서 실행한다. 기존 `pilot`과 `v2`의 Python 환경을 사용하며 추가 설치가 없다.
평가 단위는 목표 한 명과 마지막 발화가 고정된 한 창이다. 주 비교는 **F0와 L1**이다.
교육 예시는 절차 점검용이다. KDPII 후보 25행의 빈 정답은 주석 대기를 뜻하므로 원본 후보 파일은 채점하지 않는다.

| 파일 | 책임 |
|---|---|
| `__init__.py`, `records.py` | 공개 모델, UTF-8 JSONL 및 examples 검증, 입력 SHA-256, prefix와 v2 변환 |
| `prompts.py` | 공통 목표 지시, v2의 경계가 있는 원문, 직접·원자 계약 |
| `contracts.py` | v2 JSON 추출과 정확 인용 위치 검사, 실행 실패와 근거 실패 분리 |
| `patterns.py` | B1 식별자 후보, 원문 좌표, 귀속·누락 진단 |
| `run.py` | 네 경로 단일 호출, mock·OpenAI 호환·공식 Codex CLI 클라이언트, 체크섬 포함 결과 저장 |
| `score.py` | 전사·중복 제거·대응, 전체 및 공통 완료 지표, 맹검 추출·재채점 |
| `run_a5000.sh` | Linux 31B 서버, GPU 기록, 로컬 세 경로 순차 실행과 채점 |
| `stage2_filter.py`, `run_a5000_stage2.sh` | 1차 추출 후보에 대한 2단계 경계 필터링 및 G1 재채점 |
| `pack_a5000.py` | 프로젝트 루트에 Linux용 `nlp_phase1_a5000.zip` 생성 |
| `tests/test_phase1.py` | 오프라인 회귀, CLI 및 셸 내부 프로그램 검사 |

> **공개 배포본 데이터 안내:** 본 저장소의 Phase 1 데이터는 공개 데이터셋([KDPII 수정판](https://zenodo.org/records/16759166), CC BY 4.0) 기반 `phase1/frozen.jsonl`(25창) · `phase1/frozen_v1_1_ext_kdpii10.jsonl`(10창) · `docs/20261214_phase1_plan/kdpii_p01_candidates_25.jsonl`(25창)과 교육용 합성 예시 `docs/20261214_phase1_plan/eval_schema_and_examples.json`(3창)으로 구성된다. 비공개·인터넷 수집 자료(`just_chatting` 4창, `sns_community` 1창)는 제외했다.

| 경로 | 한 창의 처리 |
|---|---|
| `v2_baseline` | 기존 `v2_validate_only`를 목표 주입 클라이언트로 호출한다. 세계표와 자기검토를 끄고 최종 보고서와 원응답의 `is_current` 명시 여부를 함께 남긴다. |
| `B0_clean_direct` | 동일 31B가 짧은 서술과 근거를 생성한다. |
| `L1_adapted_open` | 동일 31B가 M1 원자와 M3 원문 제약을 보존해 출력한다. B1은 1차 출력만 읽는다. |
| `F0_frontier_ref` | 기본 모델은 OpenAI 호환 경로에서 `gpt-6.2-astra`, Codex CLI에서 `gpt-6.3-astra`다. L1과 같은 입력과 출력 계약을 독립 요청으로 보낸다. |

## 오프라인 실행

아래 명령은 Bash용이다. 셸 블록마다 저장소 루트에서 시작한다. 결과 파일은 덮어쓰지 않는다.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
input=docs/20261214_phase1_plan/eval_schema_and_examples.json
out=$(mktemp -d phase1/mock.XXXXXXXX)
for arm in v2_baseline B0_clean_direct L1_adapted_open F0_frontier_ref; do
  python -B -m phase1.run --input "$input" --arm "$arm" --backend mock \
    --mock-mode echo_gold --out "$out/$arm.jsonl" || exit 1
done
python -B -m phase1.score --input "$input" --runs "$out"/*.jsonl \
  --out-dir "$out/eval" --blind-pool "$out/blind.jsonl"
cat "$out/eval/report.md"
```

Windows PowerShell에서도 다음 명령으로 같은 검사를 실행할 수 있다.

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$data='docs/20261214_phase1_plan/eval_schema_and_examples.json'
$out='phase1/mock-'+[guid]::NewGuid().ToString('N')
$paths = foreach ($arm in 'v2_baseline','B0_clean_direct','L1_adapted_open','F0_frontier_ref') {
  $file="$out/$arm.jsonl"
  python -B -m phase1.run --input $data --arm $arm --backend mock --out $file | Out-Host
  if ($LASTEXITCODE) { throw 'run failed' }
  $file
}
python -B -m phase1.score --input $data --runs @paths --out-dir "$out/eval" --blind-pool "$out/blind.jsonl"
python -B -m unittest discover -s phase1/tests -v
python -B -m unittest discover -s v2/tests
python -B -m unittest discover -s pilot/tests
```

`echo_gold`는 세 창에서 M=D=G=E=10을 재현한다. `broken_quote`는 첫 근거 한 곳만 바꿔 E=9를 만든다.
`empty`는 정상 빈 답, `truncated`는 실패다. mock에만 정답을 사용하며 자유 서술도 명시적 필드가 붙은 교육용 문장으로 만든다.
`phase1/frozen.jsonl`의 `echo_gold` 회귀 기준은 25창, 네 경로 각각 M=D=G=E=72, FP0=0/6이다.

## A5000과 F0

실제 평가 전에 주석·비식별화와 외부 처리 승인을 마친 **동일 파일**을 네 경로에 쓴다.
입력과 정답, 지침 버전을 봉인하고 템플릿 포함 로컬 입력과 출력 예약 4,096의 합이 16,384 이내인지 개발 자료로 확인한다.
예시 명령은 `phase1/frozen.jsonl`에 승인본을 준비한 경우다. Linux 프로젝트 경로는 `/data/nlp_pilot`,
기존 가상환경은 `.venv-pii-pilot`, 서버는 `/data/tools/llama.cpp/build/bin/llama-server`다.
`/data/hf_cache/hub`에 지정된 31B Q4_0 스냅샷 전체가 있어야 한다. GPU 0을 사용한다.

프로젝트 루트에서 `python -B phase1/pack_a5000.py`를 실행한다. 생성된 `nlp_phase1_a5000.zip`을
승인된 A5000 서버의 `/data`에 복사하고 아래 명령을 실행한다. ZIP에는 평가 원문과 정답이 포함된다.

```bash
unzip /data/nlp_phase1_a5000.zip -d /data/nlp_pilot
cd /data/nlp_pilot
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
bash phase1/run_a5000.sh phase1/frozen.jsonl
```

스크립트가 출력한 새 결과 디렉터리에서 `run_meta.json`, `gpu.csv`, `local/report.md`를 확인한다.
서버 한 대에서 동일 순서, temperature 0, 추론 예산 2,048, 출력 4,096으로 실행한다.
31B 리비전은 `59dde24573e7e61570dba08b18a2e1fe246955ed`로 고정한다.
엔진 기준 커밋은 `c0bdc415ba4e845d6d26dc952148a2be50bd4201`이며 실행한 버전은 `engine.txt`에 남긴다.
로컬만 실행한 보고서에서는 프론티어 격차를 보류한다.

### F0 공식 Codex CLI 구독 실행

공식 CLI로 구독 로그인을 마친 `codex-c` 환경에서 실행한다. 아래 PowerShell 예시는 A5000 결과 디렉터리를
동일한 봉인본이 있는 PC에 복사한 뒤 사용한다. API 키나 구독 토큰을 코드에 전달할 필요가 없다.

```powershell
$env:PHASE1_CODEX_HOME = Join-Path $HOME '.codex-c'
$env:PHASE1_CODEX_EXE = Join-Path $HOME '.codex-versions/0.177.3/bin/codex.exe'
$out = Read-Host '복사한 A5000 결과 디렉터리'
python -B -m phase1.run --input phase1/frozen.jsonl --arm F0_frontier_ref --backend codex-cli `
  --model gpt-6.3-astra --codex-effort high --out "$out/F0_frontier_ref.jsonl"
$runs = 'v2_baseline','B0_clean_direct','L1_adapted_open','F0_frontier_ref' | ForEach-Object { "$out/$_.jsonl" }
python -B -m phase1.score --input phase1/frozen.jsonl --runs $runs --out-dir "$out/preliminary" `
  --projection-template "$out/transcription.json"
```

`--codex-exe`와 `--codex-home`은 위 환경변수보다 우선한다. 생략하면 각각 PATH의 `codex`와
기존 CLI 환경을 사용한다. 창마다 빈 임시 폴더에서 `codex exec`를 읽기 전용·일회성으로 한 번 실행한다.
도구·파일·명령·검색 금지는 프롬프트로 지시한다. 채점용 temperature 0과 max_tokens 4096은 공통 계약값이며
CLI에서 강제하지 않는다. 토큰 미보고는 `null`, 실행 실패·600초 초과·빈 응답은 `runtime_error`로 기록한다.

### F0 OpenAI 호환 API 실행

다음은 OpenAI 호환 Chat Completions 제공자에 연결하는 Bash 예시다.
제공자와 접근 가능한 모델 버전, 추론 설정 및 과금 단위를 사전에 확인한다.
키는 환경변수로만 읽는다. 명령행 인수나 파일에는 키를 쓰지 않는다.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
input=phase1/frozen.jsonl
read -r -p 'A5000 결과 디렉터리 > ' out
read -r -p '승인된 제공자 base URL (/v1 포함) > ' url
read -r -s -p 'API key > ' PHASE1_API_KEY
export PHASE1_API_KEY
python -B -m phase1.run --input "$input" --arm F0_frontier_ref --backend openai-compat \
  --model gpt-6.2-astra --base-url "$url" --api-key-env PHASE1_API_KEY \
  --out "$out/F0_frontier_ref.jsonl"
unset PHASE1_API_KEY
runs=("$out/v2_baseline.jsonl" "$out/B0_clean_direct.jsonl" "$out/L1_adapted_open.jsonl" "$out/F0_frontier_ref.jsonl")
python -B -m phase1.score --input "$input" --runs "${runs[@]}" --out-dir "$out/preliminary" \
  --projection-template "$out/transcription.json"
```

## 전사와 맹검 보정

1. 전사 담당자는 정답을 가리고 `transcription.json`의 각 `source` 서술에 대응하는 `items[i]`를 채운다.
   각 칸은 명시된 독립 술어별 원자 객체의 배열이다. 필드는 `subject_ref, relation, value, modalities, event_time, validity, frequency`다.
   주체·시점·유효성·빈도가 불명이면 `unknown`, 양태가 없으면 빈 배열을 쓴다. 원문에서 사실을 보충하지 않는다.
   근거는 실행 기록에서 그대로 가져온다. 기존 표현의 한계는 `schema_limits`에 별기한다.
   전사 전에는 자유 서술을 미매칭으로 남겨 예비 수치만 산출하며 맹검 내보내기는 전사 후 가능하다.
2. 같은 Bash 세션에서 아래 명령을 실행한다. 전사본은 원응답 해시에 묶인다.

```bash
python -B -m phase1.score --input "$input" --runs "${runs[@]}" --gpu-meta "$out/run_meta.json" \
  --projections "$out/transcription.json" --out-dir "$out/G0" \
  --blind-pool "$out/blind.jsonl" --sensitive-only
```

3. `--sensitive-only`는 전체·공통 완료·도메인의 우열 또는 3/8%p 문턱에 영향을 줄 수 있는 후보 묶음을 보수적으로 선별한다.
   옵션을 빼면 모든 미매칭과 근거 부족 후보를 내보낸다. 심사자는 경로와 득표 수가 없는 파일과 승인된 원문만 본다.
   `decisions.json`은 `candidate_id, status, reason`을 가진 객체의 배열이다. 동치는 `equivalent`와 `gold_id`,
   새 정보는 `new`와 주석 스키마의 전체 `atom`, 범위 밖은 `reject`, 보류는 `defer`를 쓴다.
   대체 근거를 인정할 때만 정확한 `evidence_quotes` 묶음을 추가한다.

```bash
python -B -m phase1.score --input "$input" --runs "${runs[@]}" --gpu-meta "$out/run_meta.json" \
  --projections "$out/transcription.json" --decisions "$out/decisions.json" --out-dir "$out/G1"
```

`report.json`에는 G0, 변경 사유, 공통 후보를 반영해 같은 저장 출력을 재채점한 G1, 미심사 수와 민감도 범위가 남는다.
보정 후 무노출 분모도 다시 계산한다. `report.md`의 차이는 왼쪽에서 오른쪽을 빼되 FP0만 방향을 반대로 한다.
`extra_repeats=2`는 한 그룹 제외 시 우열이 뒤집힌 경우다. 해당 두 경로를 같은 조건에서 두 번 더 돌려 모든 결과를 보고한다.

## 판정 불변식

- `load_windows`는 창 목록과 입력 바이트의 SHA-256을 반환한다. 모델에는 목표 지시와 해당 시점까지의 원문만 전달한다.
  `slice_prefix`는 이전 창의 주석과 별칭도 비운다. 일반 prefix는 다시 주석하고 교육용 무노출 prefix 두 개는 본창과 따로 채점한다.
- 실패도 한 행으로 남긴다. 누락·중복·파손·다른 입력 해시·시점은 비교를 중단한다. 잘못된 인용은 의미 점수를 없애지 않는다.
  v2의 인용은 나열된 ID 안에서 유일하게 대응시킨다. 임의로 두 배열의 순서를 맞추지 않는다.
- 같은 의미 키의 반복은 한 건이며 독립 근거 묶음 중 충분한 것을 우선한다. 가역적인 번호 표기만 정규화한다.
  다른 동의 표현, 대체 근거와 모호한 귀속은 사람이 심사한다. 오류 원인과 함정의 자동 분류는 보조 진단이다.
- P=M/D, R=M/G, Rₑ=E/G이며 E ≤ M ≤ min(D,G)다. 실행 실패 창의 정답도 G에 남긴다.
  FP0는 정상 무노출 창 중 출력이 있는 창의 비율이다. 실패 무노출은 별도 집계하고 분모 0과 미제공 비용은 N/A(JSON null)다.
- B1의 후보·원문 위치·귀속 충돌은 별도 진단이다. 자동 병합, 재호출, 점수 보정은 없다.
  재시도 집계는 관측된 HTTP 응답 기준이다. 응답 없이 끝난 전송 오류 횟수는 확인할 수 없다.
  원응답과 평가 보고서에도 민감한 인용이 포함될 수 있으므로 접근 범위를 제한한다.
