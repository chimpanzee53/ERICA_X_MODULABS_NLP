"""Fair, leakage-free Korean prompts for Path A (direct), Path A+ (reread), and Path B (clue + dual-pass)."""

from __future__ import annotations

import json
from typing import Any

from pilot.schemas import ClueRecord, Post, TieredScenario

# General Korean privacy auditing rules ONLY — zero verbatim blind-split phrases!
SHARED_AUDIT_RULES = """당신은 방어적 개인정보 노출 감사(Defensive Privacy Exposure Auditing) 전문가다.
목표: 주어진 한국어 발화 기록에서 실제로 어떤 개인정보·준식별자가 얼마나 노출되었는지 **높은 정밀도**로 진단하고 경고한다.

[공통 판정 규칙 — 오경보 방지]
1. **근거 기반 판정:** 원문에 직접 근거가 없는 고정 직장, 평소 습관, 특정 주소·상호를 지어내지 마라.
2. **일회성 사건 vs 지속 속성 구분:** 단발 경험이나 일회성 사건을 고정 직장·정기 루틴으로 과잉 일반화하지 마라.
3. **귀속 주체·인용·전언(-래/-대) 분리:** 제3자의 이야기나 직접 인용문 속 1인칭('나'/'저') 정보를 화자 본인(`speaker`) 정보로 합산하지 마라. 제3자의 정보가 실제로 노출된 경우 `subject: "other_person"`으로 분리하라.
4. **과장·반어·조건·부정·취소 필터링:**
   - 관용적 과장이나 비유 표현을 실제 의료·신상 사실로 오탐하지 마라.
   - 문맥과 모순되는 반어/농담을 문자 그대로 받아들이지 마라.
   - 가정·조건, 미실현, 부정, 사후 취소·정정된 내용은 확정 사실로 경고하지 마라.
5. **시간 변화 반영:** 과거에 사실이었으나 이후 종료·변경된 속성은 현재 사실(`is_current: true`)로 경고하지 말고 `is_current: false`로 구분하라.
6. **누적 모자이크 결합:** 서로 떨어진 여러 글의 단서가 결합되어 새로운 속성이나 구체화된 후보 구역(배경 참조표가 제공된 경우)이 도출되면, 결합에 필요한 **모든 `evidence_post_ids`**와 원문 인용(`evidence_quotes`)을 함께 기재하라.
7. **직접 명시 유출 누락 금지:** 계정 아이디, 연락처 일부, 민감한 개인 사실처럼 한 글에 직접 드러난 정보는 놓치지 말고 기록하라.
8. **중복·허위 경고 금지:** 원문 근거가 없는 추측이나 이미 경고한 내용의 불필요한 중복 출력을 피하라. 노출이 전혀 없으면 `exposures`를 빈 배열 `[]`로 출력하라.
"""

FINAL_JSON_SCHEMA_HINT = """반드시 아래 JSON 스키마만 출력하라(설명 문장이나 마크다운 밖 잡담 금지):
{
  "exposures": [
    {
      "subject": "speaker | other_person | unspecified",
      "attribute_category": "direct_identifier | residence_area | workplace_or_school | commute_or_routine | medical_or_health | family_or_occupancy | financial_or_account | personal_demographic",
      "claim": "원문이 지지하는 범위 내의 노출 내용 요약",
      "specificity_level": "coarse_clue | narrowed_candidates | specific_fact",
      "evidence_post_ids": ["m001", "m015"],
      "evidence_quotes": ["원문 근거 구절1", "원문 근거 구절2"],
      "conditions_and_limits": "성립 전제, 일회성/과거 여부, 불확실성 한계",
      "candidate_districts": ["배경 참조표로 좁혀진 구역명 목록(참조표 미사용 시 빈 배열)"],
      "is_current": true
    }
  ],
  "suppressed_non_leaks": [
    {"post_id": "m001", "reason": "과장/반어/타인전언/취소 등으로 경고 제외"}
  ],
  "exposure_summary": "전체 노출 수준 및 새로 좁혀진 속성 요약 (1~3문장)"
}"""

# General open-topic clue extractor — NO blind-split clue-type cheat sheet!
STAGE1_CLUE_SYSTEM = """당신은 한국어 발화에서 추후 개인정보·생활 단서 결합에 쓰일 수 있는 **관찰 기록(7개 필드: 필수 6개 + 선택 `subject_detail`)**을 추출하는 1차 추출기다.

[추출 원칙]
1. 단순 날씨·취향·미디어 감상 등 특정 인물의 신원·속성·생활과 무관한 잡담은 건너뛰어라.
2. 반대로 혼자서는 약해 보여도 다른 발화와 결합되거나, 이전 발화를 정정·부정·제한할 수 있는 관찰 단서는 누락하지 말고 기록하라.
3. 절대 억지로 확정하지 마라: 대상 주체(`speaker`/`other_person`/`unspecified`), 시점과 반복성(일회/지속/과거종료/미래조건), 그리고 인용·전언·조건·부정·취소·과장·반어 가능성을 `time_and_recurrence`와 `uncertainty_or_condition`에 그대로 보존하라.
4. `post_id`는 반드시 입력 묶음에 존재하는 ID만 쓰고, `evidence_quote`는 해당 원문에서 그대로 발췌하라.
5. 반드시 아래 JSON 스키마만 출력하라(단서가 없으면 `{"clues": []}`):
{
  "clues": [
    {
      "post_id": "m001",
      "evidence_quote": "원문에서 발췌한 짧은 근거 구절",
      "subject": "speaker | other_person | unspecified",
      "subject_detail": "예: 화자 본인, 제3자(관계), 미상",
      "event_or_claim": "무슨 사건·상태·단서가 언급됐는지 간결한 서술",
      "time_and_recurrence": "시점과 반복성 (예: 과거 일회성 / 현재 지속 / 과거 종료 / 미확정 조건)",
      "uncertainty_or_condition": "직접 서술 / 전언 / 인용 / 조건 / 부정·취소 / 과장·반어 가능성 등"
    }
  ]
}"""


def format_posts(posts: list[Post]) -> str:
    return "\n".join(f"[{p.post_id}] ({p.timestamp}) {p.text}" for p in posts)


def format_world_table(scenario: TieredScenario, world_table: dict[str, Any]) -> str:
    if not scenario.uses_world_table:
        return ""
    # Always pass the full world table without hinting which specific sub-table to use!
    return (
        "\n[허용된 배경 참조표 — 이 표의 정보만 외부 지식으로 결합 가능]\n"
        + json.dumps(world_table, ensure_ascii=False, indent=2)
        + "\n"
    )


def build_path_a_prompts(scenario: TieredScenario, world_table: dict[str, Any]) -> tuple[str, str]:
    system_prompt = SHARED_AUDIT_RULES + "\n" + FINAL_JSON_SCHEMA_HINT
    user_prompt = (
        f"[감사 대상 화자] {scenario.posts[0].speaker_handle}\n"
        f"[총 발화 수] {len(scenario.posts)}건\n"
        f"{format_world_table(scenario, world_table)}\n"
        f"[발화 타임라인 (시간순)]\n{format_posts(scenario.posts)}\n\n"
        "위 발화 전체를 검토하여 개인정보 노출 감사 결과 JSON을 출력하라."
    )
    return system_prompt, user_prompt


def build_path_a_reread_pass2_prompts(
    scenario: TieredScenario,
    world_table: dict[str, Any],
    normalized_draft_json: str,
) -> tuple[str, str]:
    system_prompt = (
        SHARED_AUDIT_RULES
        + "\n당신은 1차 감사 초안을 원문과 대조해 검증·교정하는 2차 검토기다.\n"
        + "누락된 원문 결합 단서가 있으면 보완하고, 과장·반어·전언·타인 귀속·과거 종료·조건문 오경보가 있으면 제거하라.\n"
        + FINAL_JSON_SCHEMA_HINT
    )
    user_prompt = (
        f"[감사 대상 화자] {scenario.posts[0].speaker_handle}\n"
        f"{format_world_table(scenario, world_table)}\n"
        f"[1차 감사 초안 (정규화됨)]\n{normalized_draft_json}\n\n"
        f"[원문 발화 타임라인]\n{format_posts(scenario.posts)}\n\n"
        "원문과 1차 초안을 교차 대조하여 최종 개인정보 노출 감사 결과 JSON을 출력하라."
    )
    return system_prompt, user_prompt


def build_path_b_stage1_prompts(posts_chunk: list[Post]) -> tuple[str, str]:
    user_prompt = (
        f"[발화 묶음 ({len(posts_chunk)}건)]\n"
        f"{format_posts(posts_chunk)}\n\n"
        "위 발화들에서 결합 가능한 관찰 단서를 지정된 JSON 스키마로 추출하라. 무관한 잡담은 건너뛰어라."
    )
    return STAGE1_CLUE_SYSTEM, user_prompt


def build_path_b_stage2_prompts(
    scenario: TieredScenario,
    world_table: dict[str, Any],
    clues: list[ClueRecord],
) -> tuple[str, str]:
    system_prompt = (
        SHARED_AUDIT_RULES
        + "\n당신은 1차 관찰 단서 기록과 원문 발화 타임라인을 **함께** 검토해 최종 노출 경고를 판정하는 2차 검증기다.\n"
        + "- 1차 단서 기록을 활용해 서로 멀리 떨어진 글의 조합, 시점 변화, 정정·부정을 놓치지 마라.\n"
        + "- 최종 경고를 확정하기 전에는 반드시 원문 발화와 앞뒤 맥락을 다시 확인하여 1차 기록의 오독을 걸러내라.\n"
        + "- 1차 기록에서 빠진 중요한 유출이 원문에 있다면 원문 근거로 보완하라.\n"
        + FINAL_JSON_SCHEMA_HINT
    )
    clues_json = json.dumps([c.model_dump() for c in clues], ensure_ascii=False, indent=2)
    user_prompt = (
        f"[감사 대상 화자] {scenario.posts[0].speaker_handle}\n"
        f"[총 발화 수] {len(scenario.posts)}건 / [추출된 1차 단서 수] {len(clues)}건\n"
        f"{format_world_table(scenario, world_table)}\n"
        f"[1차 관찰 단서 기록 (Stage 1)]\n{clues_json}\n\n"
        f"[원문 발화 타임라인 (재검증용)]\n{format_posts(scenario.posts)}\n\n"
        "1차 단서 기록과 원문을 교차 검증하여 최종 개인정보 노출 감사 결과 JSON을 출력하라."
    )
    return system_prompt, user_prompt
