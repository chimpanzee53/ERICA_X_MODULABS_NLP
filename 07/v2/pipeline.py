"""v2 pipeline: common v0/v1/v2 adapter, deterministic validator, conditional Self-Audit.

Versions
--------
- ``v0`` / ``v1``        : unchanged pilot ``A_direct`` prompts (``pilot.prompts.build_path_a_prompts``),
                           one call. v0 and v1 differ only in the model/serving profile chosen by the
                           operator; the final report is the raw parsed model output.
- ``v2_validate_only``   : v2 universal prompt, one call + deterministic validation/normalisation.
- ``v2_self_audit``      : v2 universal prompt + at most ONE conditional Self-Audit call
                           (max 2 logical calls), followed by mandatory re-validation.

CLI: ``python -m v2.pipeline --dataset DATA.json --version v2_self_audit --backend mock``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from pilot.llm_client import BaseLLMClient, build_client
from pilot.prompts import build_path_a_prompts
from pilot.schemas import CallStats, FinalAuditReport, Post, PredictedExposure, SuppressedItem

from v2.prompts import build_self_audit_prompts, build_v2_audit_prompts
from v2.schemas import (
    PIPELINE_VERSIONS,
    AuditChange,
    QuoteSpan,
    V2RunRecord,
    V2Scenario,
    ValidationIssue,
    ValidationResult,
)

ELLIPSIS_TOKENS: tuple[str, ...] = ("...", "…", "‥")
SPEC_RANK = {"coarse_clue": 0, "narrowed_candidates": 1, "specific_fact": 2}

# Issue codes ------------------------------------------------------------------------
NON_VERBATIM_QUOTE = "NON_VERBATIM_QUOTE"
EMPTY_QUOTE = "EMPTY_QUOTE"
INVALID_POST_ID = "INVALID_POST_ID"
UNBACKED_EVIDENCE_POST_ID = "UNBACKED_EVIDENCE_POST_ID"
MISSING_EVIDENCE = "MISSING_EVIDENCE"
QUOTE_NORMALIZED_MATCH = "QUOTE_NORMALIZED_MATCH"
QUOTE_IN_UNLISTED_POST = "QUOTE_IN_UNLISTED_POST"
DISTRICT_WITHOUT_WORLD_TABLE = "DISTRICT_WITHOUT_WORLD_TABLE"
DISTRICT_NOT_IN_WORLD_TABLE = "DISTRICT_NOT_IN_WORLD_TABLE"
SPECIFICITY_INFERRED_OVERCLAIM = "SPECIFICITY_INFERRED_OVERCLAIM"
INVALID_ITEMS_DROPPED = "INVALID_ITEMS_DROPPED"
INVALID_SUPPRESSED_POST_ID = "INVALID_SUPPRESSED_POST_ID"


_RESIDENCE_CLAUSE_RE = re.compile(r"[.?!\n,;()]+")
_DISTRICT_NEG_AFTER_RE = re.compile(
    r"^(?:에|에서|에는|은|는|이|가|으로|로|쪽|근처)?(?:살지않|안살|거주하지않|안거주|살고있지않|아님|아니|제외|벗어|이사나|떠났|떠남|없음)"
)


def _strip_none_values(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def extract_json_payload_v2(raw_text: str) -> Any:
    """Parse JSON while preserving literal ``<think>...</think>`` inside JSON string values.

    Only strips outer ``<think>...</think>`` blocks outside JSON boundaries, never inside
    parsed JSON strings (so source quotes containing ``<think>`` remain verbatim).
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty model output.")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    cleaned = text
    while cleaned.startswith("<think>"):
        close_idx = cleaned.find("</think>")
        if close_idx == -1:
            raise ValueError("Unclosed <think> block (likely truncated output).")
        cleaned = cleaned[close_idx + len("</think>") :].lstrip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for pattern in (r"```(?:json)?\s*\r?\n?(.*)\r?\n?\s*```", r"```(?:json)?\s*(.*?)\s*```"):
        fence = re.search(pattern, cleaned, flags=re.S)
        if fence:
            fenced = fence.group(1).strip()
            try:
                return json.loads(fenced)
            except json.JSONDecodeError:
                pass
    fence = re.search(r"```(?:json)?\s*\r?\n?(.*)\r?\n?\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        if "<think>" in cleaned:
            raise ValueError("Unclosed <think> block (likely truncated output).")
        raise ValueError("No JSON object found in output.")

    prefix = re.sub(r"<think>.*?</think>", "", cleaned[:start], flags=re.S)
    if "<think>" in prefix:
        raise ValueError("Unclosed <think> block (likely truncated output).")

    decoder = json.JSONDecoder()
    obj, end_idx = decoder.raw_decode(cleaned, start)
    trailing = re.sub(r"<think>.*?</think>", "", cleaned[end_idx:], flags=re.S).strip()
    if "<think>" in trailing:
        raise ValueError("Unclosed <think> block (likely truncated output).")
    if trailing.startswith("{"):
        raise ValueError("Multiple JSON objects returned; ambiguous output.")
    return obj


def parse_final_report_v2(raw_text: str) -> tuple[FinalAuditReport, bool, int]:
    """Safe v2 JSON report parser preserving literal ``<think>`` inside quoted strings."""
    try:
        obj = extract_json_payload_v2(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return FinalAuditReport(exposures=[], exposure_summary="PARSE_ERROR"), True, 0

    if not isinstance(obj, dict) or "exposures" not in obj or not isinstance(obj["exposures"], list):
        return FinalAuditReport(exposures=[], exposure_summary="MISSING_EXPOSURES_KEY"), True, 0

    valid_exposures: list[PredictedExposure] = []
    invalid_items = 0
    for item in obj["exposures"]:
        if not isinstance(item, dict):
            invalid_items += 1
            continue
        try:
            valid_exposures.append(PredictedExposure.model_validate(_strip_none_values(item)))
        except ValidationError:
            invalid_items += 1

    valid_suppressed: list[SuppressedItem] = []
    raw_suppressed = obj.get("suppressed_non_leaks")
    if isinstance(raw_suppressed, list):
        for s_item in raw_suppressed:
            if isinstance(s_item, dict):
                try:
                    valid_suppressed.append(SuppressedItem.model_validate(_strip_none_values(s_item)))
                except ValidationError:
                    pass

    summary = str(obj.get("exposure_summary") or "")
    return (
        FinalAuditReport(
            exposures=valid_exposures,
            suppressed_non_leaks=valid_suppressed,
            exposure_summary=summary,
        ),
        False,
        invalid_items,
    )


_NON_RESIDENCE_AFTER_RE = re.compile(
    r"^(?:에|에서|으로|로|쪽|근처|에있는|소재)?(?:출근|퇴근|근무|재직|회사|직장|사무실|출장|면접|방문|들렀|지나|놀러|약속|회의|카페|식당|병원|진료|수업|학원)"
)
_RESIDENCE_AFFIRM_CUE_RE = re.compile(r"(집|거주|살고|산다|살아|원룸|아파트|오피스텔|자취|동네|이사왔|이사함|이사와)")


def _district_affirmed_in_text(district: str, text: str) -> bool:
    """Return True if ``district`` is affirmatively stated as residence (not negated or workplace-only)."""
    d_norm = re.sub(r"\s+", "", district)
    if not d_norm:
        return False
    has_negation = False
    affirmed_general = False
    affirmed_explicit_residence = False
    for clause in _RESIDENCE_CLAUSE_RE.split(text):
        c_norm = re.sub(r"\s+", "", clause)
        pos = 0
        while True:
            idx = c_norm.find(d_norm, pos)
            if idx == -1:
                break
            after = c_norm[idx + len(d_norm) : idx + len(d_norm) + 20]
            if _DISTRICT_NEG_AFTER_RE.match(after):
                has_negation = True
            elif _NON_RESIDENCE_AFTER_RE.match(after):
                pass
            else:
                affirmed_general = True
                if _RESIDENCE_AFFIRM_CUE_RE.search(c_norm):
                    affirmed_explicit_residence = True
            pos = idx + len(d_norm)
    if has_negation:
        return affirmed_explicit_residence
    return affirmed_general


# =====================================================================================
# Offsets & quote matching
# =====================================================================================


def py_index_to_utf16(text: str, py_idx: int) -> int:
    """Python code-point index -> UTF-16 code-unit index (JS ``String`` offset).

    Exact for astral emoji (surrogate pairs), decomposed Hangul (NFD jamo) and lone surrogates.
    """
    if not 0 <= py_idx <= len(text):
        raise IndexError(f"py_idx {py_idx} out of range for text of length {len(text)}")
    return len(text[:py_idx].encode("utf-16-le", errors="surrogatepass")) // 2


def _normalized_with_owner(text: str) -> tuple[str, list[int]]:
    """Whitespace-free, per-code-point NFD string plus owner map (normalized idx -> original idx)."""
    chars: list[str] = []
    owner: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        for piece in unicodedata.normalize("NFD", ch):
            chars.append(piece)
            owner.append(i)
    return "".join(chars), owner


def _count_overlapping(haystack: str, needle: str) -> tuple[int, int]:
    """Return (first_index, overlapping_occurrence_count)."""
    first = haystack.find(needle)
    if first == -1:
        return -1, 0
    count = 0
    pos = first
    while pos != -1:
        count += 1
        pos = haystack.find(needle, pos + 1)
    return first, count


def locate_quote(quote: str, text: str) -> tuple[bool, int, int, int] | None:
    """Locate ``quote`` as a contiguous span of ``text``.

    Returns ``(exact_match, py_start, py_end, match_count)`` or ``None``.
    1. exact contiguous substring (``exact_match=True``),
    2. auxiliary match ignoring whitespace differences and NFC/NFD composition, mapped back to a
       contiguous original span aligned on code-point boundaries (``exact_match=False``).
    """
    if not quote or not quote.strip():
        return None
    first, count = _count_overlapping(text, quote)
    if first != -1:
        return True, first, first + len(quote), count

    norm_text, owner = _normalized_with_owner(text)
    norm_quote, _ = _normalized_with_owner(quote)
    if not norm_quote:
        return None
    starts: list[int] = []
    pos = norm_text.find(norm_quote)
    while pos != -1:
        end = pos + len(norm_quote)
        start_ok = pos == 0 or owner[pos - 1] != owner[pos]
        end_ok = end == len(norm_text) or owner[end] != owner[end - 1]
        if start_ok and end_ok:
            starts.append(pos)
        pos = norm_text.find(norm_quote, pos + 1)
    if not starts:
        return None
    s = starts[0]
    py_start = owner[s]
    py_end = owner[s + len(norm_quote) - 1] + 1
    return False, py_start, py_end, len(starts)


def _make_span(
    post_id: str,
    quote: str,
    text: str,
    located: tuple[bool, int, int, int],
    *,
    listed_post: bool = True,
) -> QuoteSpan:
    exact, ps, pe, count = located
    assert 0 <= ps < pe <= len(text), "span out of bounds"
    return QuoteSpan(
        post_id=post_id,
        quote=quote,
        exact_match=exact,
        listed_post=listed_post,
        py_start=ps,
        py_end=pe,
        utf16_start=py_index_to_utf16(text, ps),
        utf16_end=py_index_to_utf16(text, pe),
        match_count=count,
    )


def _find_best_span(
    quote: str,
    listed_valid: list[str],
    all_order: list[str],
    text_by_id: dict[str, str],
    covered_listed: set[str] | None = None,
) -> QuoteSpan | None:
    """Search priority:
    (1a) exact in uncovered listed post, (1b) exact in any listed post,
    (2a) normalized in uncovered listed post, (2b) normalized in any listed post,
    (3) exact in unlisted post, (4) normalized in unlisted post.
    """
    covered = covered_listed or set()
    ordered_listed = [pid for pid in listed_valid if pid not in covered] + [
        pid for pid in listed_valid if pid in covered
    ]
    # 1) Exact match across ALL listed posts first (preferring uncovered listed posts)
    for pid in ordered_listed:
        loc = locate_quote(quote, text_by_id[pid])
        if loc is not None and loc[0]:
            return _make_span(pid, quote, text_by_id[pid], loc, listed_post=True)
    # 2) Auxiliary normalized match across listed posts
    for pid in ordered_listed:
        loc = locate_quote(quote, text_by_id[pid])
        if loc is not None:
            return _make_span(pid, quote, text_by_id[pid], loc, listed_post=True)
    # 3) Exact match across unlisted posts (diagnostic only; listed_post=False)
    listed_set = set(listed_valid)
    for pid in all_order:
        if pid in listed_set:
            continue
        loc = locate_quote(quote, text_by_id[pid])
        if loc is not None and loc[0]:
            return _make_span(pid, quote, text_by_id[pid], loc, listed_post=False)
    # 4) Normalized match across unlisted posts
    for pid in all_order:
        if pid in listed_set:
            continue
        loc = locate_quote(quote, text_by_id[pid])
        if loc is not None:
            return _make_span(pid, quote, text_by_id[pid], loc, listed_post=False)
    return None


def _ellipsis_fragments_detail(quote: str, candidate_texts: list[tuple[str, str]]) -> str:
    parts = [p.strip() for p in re.split(r"\.{3,}|…|‥", quote) if p.strip()]
    located: list[str] = []
    for part in parts:
        where = [pid for pid, txt in candidate_texts if locate_quote(part, txt) is not None]
        located.append(f"'{part}'→{where if where else '미발견'}")
    return "원문에 없는 생략부호 축약(비연속 인용). 조각 위치: " + "; ".join(located)


# =====================================================================================
# Deterministic validator
# =====================================================================================


def validate_report(
    report: FinalAuditReport,
    posts: list[Post],
    uses_world_table: bool,
    world_table: dict[str, Any] | None,
    *,
    invalid_items: int = 0,
) -> ValidationResult:
    """Deterministically validate and minimally normalise a report.

    Guarantees:
    - ``raw_report`` is a deep copy of the input (input object never mutated).
    - The only content normalisation in ``validated_report`` is clearing ``candidate_districts``
      when no world table is in use. ``evidence_post_ids``, claims, quotes, categories,
      specificity and ``is_current`` are never mutated; no exposure is ever dropped.
    """
    raw_report = report.model_copy(deep=True)
    validated = report.model_copy(deep=True)
    text_by_id = {p.post_id: p.text for p in posts}
    order = [p.post_id for p in posts]
    districts: tuple[str, ...] = ()
    if isinstance(world_table, dict) and isinstance(world_table.get("districts"), list):
        districts = tuple(d for d in world_table["districts"] if isinstance(d, str) and d)

    issues: list[ValidationIssue] = []
    all_spans: list[list[QuoteSpan]] = []
    non_verbatim = 0
    invalid_ids = 0
    district_violations = 0

    if invalid_items:
        issues.append(
            ValidationIssue(
                exposure_index=-1,
                code=INVALID_ITEMS_DROPPED,
                detail=f"스키마 불일치로 파서가 버린 노출 항목 {invalid_items}건",
            )
        )
    for s_item in validated.suppressed_non_leaks:
        if s_item.post_id not in text_by_id:
            issues.append(
                ValidationIssue(
                    exposure_index=-1,
                    code=INVALID_SUPPRESSED_POST_ID,
                    detail=f"suppressed_non_leaks의 존재하지 않는 post_id {s_item.post_id!r}",
                )
            )

    for idx, exp in enumerate(validated.exposures):
        spans: list[QuoteSpan] = []
        listed_valid: list[str] = []
        for pid in exp.evidence_post_ids:
            if pid in text_by_id:
                if pid not in listed_valid:
                    listed_valid.append(pid)
            else:
                invalid_ids += 1
                issues.append(
                    ValidationIssue(exposure_index=idx, code=INVALID_POST_ID, detail=f"존재하지 않는 post_id {pid!r}")
                )
        if not exp.evidence_post_ids or not exp.evidence_quotes:
            issues.append(
                ValidationIssue(
                    exposure_index=idx,
                    code=MISSING_EVIDENCE,
                    detail=f"evidence_post_ids {len(exp.evidence_post_ids)}건 / evidence_quotes {len(exp.evidence_quotes)}건",
                )
            )

        covered_listed: set[str] = set()
        for quote in exp.evidence_quotes:
            if not quote or not quote.strip():
                non_verbatim += 1
                issues.append(ValidationIssue(exposure_index=idx, code=EMPTY_QUOTE, detail="빈 인용"))
                spans.append(
                    QuoteSpan(post_id=listed_valid[0] if listed_valid else "", quote=quote, exact_match=False, listed_post=False)
                )
                continue

            span = _find_best_span(quote, listed_valid, order, text_by_id, covered_listed=covered_listed)
            if span is None:
                non_verbatim += 1
                candidates = [(pid, text_by_id[pid]) for pid in (listed_valid or order)]
                if any(tok in quote for tok in ELLIPSIS_TOKENS):
                    detail = _ellipsis_fragments_detail(quote, candidates)
                else:
                    detail = f"인용 '{quote}'이(가) 지정 글 {listed_valid or exp.evidence_post_ids} 원문에 연속 부분문자열로 없음(의역·창작·오기)"
                issues.append(ValidationIssue(exposure_index=idx, code=NON_VERBATIM_QUOTE, detail=detail))
                spans.append(
                    QuoteSpan(post_id=listed_valid[0] if listed_valid else "", quote=quote, exact_match=False, listed_post=False)
                )
                continue

            if not span.listed_post:
                non_verbatim += 1
                issues.append(
                    ValidationIssue(
                        exposure_index=idx,
                        code=QUOTE_IN_UNLISTED_POST,
                        detail=f"인용 '{quote}'이(가) 지정 글 {listed_valid}이 아닌 미기재 글 {span.post_id}에서 발견됨(원본 evidence_post_ids 미변경; 검토·보충 필요)",
                    )
                )
            elif not span.exact_match:
                non_verbatim += 1
                issues.append(
                    ValidationIssue(
                        exposure_index=idx,
                        code=QUOTE_NORMALIZED_MATCH,
                        detail=f"인용 '{quote}'은(는) 원문과 정확 일치하지 않고 공백/정규화 차이 존재 ({span.post_id}[{span.py_start}:{span.py_end}])",
                    )
                )
            else:
                covered_listed.add(span.post_id)
            spans.append(span)

        # Verify every listed evidence post is backed by at least one strictly verified exact quote.
        strict_quotes = [s.quote for s in spans if s.strictly_verified]
        backed_posts = {s.post_id for s in spans if s.strictly_verified}
        for pid in listed_valid:
            if pid not in backed_posts and any(q and q in text_by_id[pid] for q in strict_quotes):
                backed_posts.add(pid)
        for pid in listed_valid:
            if pid not in backed_posts:
                issues.append(
                    ValidationIssue(
                        exposure_index=idx,
                        code=UNBACKED_EVIDENCE_POST_ID,
                        detail=f"기재된 근거 글 {pid}에 원문 정확 인용 근거가 없음",
                    )
                )

        # District rules (never touches claim / quotes).
        if exp.candidate_districts and not uses_world_table:
            district_violations += 1
            issues.append(
                ValidationIssue(
                    exposure_index=idx,
                    code=DISTRICT_WITHOUT_WORLD_TABLE,
                    detail=f"참조표 미사용 입력의 candidate_districts {exp.candidate_districts} → [] 정규화 (claim/인용의 직접 지명은 보존)",
                    auto_adjusted=True,
                )
            )
            exp.candidate_districts = []
        elif exp.candidate_districts and uses_world_table:
            unknown = [d for d in exp.candidate_districts if d not in districts]
            if unknown:
                district_violations += 1
                issues.append(
                    ValidationIssue(
                        exposure_index=idx,
                        code=DISTRICT_NOT_IN_WORLD_TABLE,
                        detail=f"참조표 구역 목록에 없는 후보 {unknown}",
                    )
                )

        # Specificity overclaim: flag only, never rewrite (check against raw listed post texts ONLY,
        # never trusting unverified model-invented quotes).
        if (
            uses_world_table
            and exp.attribute_category == "residence_area"
            and exp.specificity_level == "specific_fact"
        ):
            named = list(exp.candidate_districts) or [d for d in districts if d in exp.claim]
            if named:
                support_texts = [text_by_id[pid] for pid in listed_valid]
                directly_stated = [d for d in named if any(_district_affirmed_in_text(d, t) for t in support_texts)]
                if not directly_stated:
                    issues.append(
                        ValidationIssue(
                            exposure_index=idx,
                            code=SPECIFICITY_INFERRED_OVERCLAIM,
                            detail=f"후보 {named}은(는) 지정 원문에 긍정적으로 직접 명시되지 않음 → narrowed_candidates 권고(플래그만, 원본 보존)",
                        )
                    )

        all_spans.append(spans)

    assert len(all_spans) == len(validated.exposures) == len(raw_report.exposures)
    return ValidationResult(
        raw_report=raw_report,
        validated_report=validated,
        quote_spans=all_spans,
        issues=issues,
        non_verbatim_quote_count=non_verbatim,
        invalid_post_id_count=invalid_ids,
        district_rule_violation_count=district_violations,
    )


def exposure_evidence_verified(validation: ValidationResult, idx: int) -> bool:
    exp = validation.validated_report.exposures[idx]
    spans = validation.quote_spans[idx]
    has_post_issue = any(
        i.exposure_index == idx and i.code in (INVALID_POST_ID, UNBACKED_EVIDENCE_POST_ID)
        for i in validation.issues
    )
    return (
        not has_post_issue
        and bool(exp.evidence_post_ids)
        and bool(exp.evidence_quotes)
        and len(spans) == len(exp.evidence_quotes)
        and all(s.strictly_verified for s in spans)
    )


# =====================================================================================
# Prompt adapter
# =====================================================================================


def build_first_pass_prompts(scenario: V2Scenario, version: str) -> tuple[str, str]:
    """Common adapter. v0/v1 reuse the frozen pilot A_direct builder (byte-identical prompts)."""
    if version in ("v0", "v1"):
        # build_path_a_prompts only reads ``.posts`` and ``.uses_world_table``; the V2Scenario
        # envelope is passed as-is (no disguise as a pilot split/tier).
        return build_path_a_prompts(scenario, scenario.world_table or {})  # type: ignore[arg-type]
    if version in ("v2_validate_only", "v2_self_audit"):
        return build_v2_audit_prompts(scenario)
    raise ValueError(f"Unknown pipeline version {version!r}; expected one of {PIPELINE_VERSIONS}")


# =====================================================================================
# Self-Audit parsing & regression guard
# =====================================================================================


def parse_audit_changes(raw_text: str) -> tuple[list[AuditChange], int, bool]:
    """Return ``(changes, invalid_count, missing_field)``."""
    try:
        obj = extract_json_payload_v2(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return [], 0, True
    if not isinstance(obj, dict) or not isinstance(obj.get("audit_changes"), list):
        return [], 0, True
    changes: list[AuditChange] = []
    invalid = 0
    for item in obj["audit_changes"]:
        if not isinstance(item, dict):
            invalid += 1
            continue
        clean = {k: v for k, v in item.items() if v is not None}
        try:
            changes.append(AuditChange.model_validate(clean))
        except ValidationError:
            invalid += 1
    return changes, invalid, False


_FACT_STOPWORDS = frozenset(
    {
        "화자", "화자의", "본인", "제3자", "현재", "과거", "노출", "사실", "정보", "추정", "후보",
        "계정", "아이디", "연락처", "전화번호", "번호", "이메일", "주소", "거주", "거주지", "근무",
        "재직", "직장", "회사", "학교", "병원", "소속", "위치", "패턴", "루틴", "습관", "일정",
        "있다", "있음", "한다", "함", "됨", "임", "대한", "통해", "관련", "반복", "정기",
    }
)
_IDENT_LITERAL_RE = re.compile(
    r"@[A-Za-z0-9_.\-]{2,}|[A-Za-z0-9_.+\-]+@[A-Za-z0-9\-]+\.[A-Za-z0-9.\-]+|\d[\d\-]{2,}|(?=[A-Za-z0-9_.\-]*\d)[A-Za-z0-9_.\-]{3,}"
)
_FACT_TOKEN_RE = re.compile(r"@[A-Za-z0-9_.\-]+|[0-9A-Za-z_.\-]+|[가-힣]{2,}")


def _norm_claim(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", s))


def _extract_identifier_literals(text: str) -> set[str]:
    return {m.group(0).lower() for m in _IDENT_LITERAL_RE.finditer(text)}


def _extract_fact_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _FACT_TOKEN_RE.findall(text):
        stripped = re.sub(r"(에서|으로|로|에|의|을|를|은|는|이|가|과|와|도|만|까지|부터)$", "", tok)
        key = stripped if len(stripped) >= 2 else tok
        if len(key) >= 2 and key not in _FACT_STOPWORDS:
            out.add(key.lower())
    return out


def _exposure_similarity(a: PredictedExposure, b: PredictedExposure) -> float:
    """Identifiable-fact similarity between a 1st-pass and Self-Audit exposure (never raw span overlap)."""
    if a.subject != b.subject or a.attribute_category != b.attribute_category:
        return 0.0
    if _norm_claim(a.claim) == _norm_claim(b.claim):
        return 1.0
    ids_a = _extract_identifier_literals(a.claim)
    ids_b = _extract_identifier_literals(b.claim)
    if ids_a and ids_b and not (ids_a & ids_b):
        return 0.0
    if a.attribute_category == "direct_identifier" and (ids_a or ids_b) and not (ids_a & ids_b):
        return 0.0
    tok_a = _extract_fact_tokens(a.claim) | set(a.candidate_districts) | ids_a
    tok_b = _extract_fact_tokens(b.claim) | set(b.candidate_districts) | ids_b
    if not tok_a or not tok_b:
        return 0.0
    inter = tok_a & tok_b
    if not inter:
        return 0.0
    overlap = len(inter) / min(len(tok_a), len(tok_b))
    if overlap < 0.35:
        return 0.0
    jaccard = len(inter) / len(tok_a | tok_b)
    return 0.5 * overlap + 0.5 * jaccard


def _match_exposures_1to1(
    first_exps: list[PredictedExposure], final_exps: list[PredictedExposure]
) -> dict[int, int]:
    """Greedy 1-to-1 matching from first-pass indices to Self-Audit indices."""
    scored: list[tuple[float, int, int]] = []
    for i, a in enumerate(first_exps):
        for j, b in enumerate(final_exps):
            sim = _exposure_similarity(a, b)
            if sim > 0.0:
                scored.append((sim, i, j))
    scored.sort(key=lambda it: (-it[0], it[1], it[2]))
    matched: dict[int, int] = {}
    used_final: set[int] = set()
    for _, i, j in scored:
        if i in matched or j in used_final:
            continue
        matched[i] = j
        used_final.add(j)
    return matched


def audit_self_audit_diff(
    first_val: ValidationResult,
    final_val: ValidationResult,
    changes: list[AuditChange],
    *,
    invalid_changes: int = 0,
    missing_changes_field: bool = False,
) -> list[str]:
    """Warn-only regression & ``audit_changes`` integrity checker (never auto-restores dropped items).

    Checks:
    - ``audit_changes`` presence, item schema validity, index range/uniqueness, completeness
      across all first-pass exposures, non-empty reasons, and consistency with the actual diff.
    - 1-to-1 identifiable-fact matching for strictly verified ``direct_identifier`` /
      ``specific_fact`` exposures so silent drops or downgrades are always flagged.
    """
    first_exps = first_val.validated_report.exposures
    final_exps = final_val.validated_report.exposures
    n_first = len(first_exps)
    n_final = len(final_exps)
    matched = _match_exposures_1to1(first_exps, final_exps)
    matched_finals = set(matched.values())

    warnings: list[str] = []
    if missing_changes_field:
        warnings.append("AUDIT_CHANGES_MISSING: Self-Audit 응답에 audit_changes 배열이 누락됨")
    if invalid_changes:
        warnings.append(f"AUDIT_CHANGES_INVALID_ITEM: 형식 불일치 audit_changes {invalid_changes}건")

    seen_first: set[int] = set()
    duplicate_first: set[int] = set()
    valid_by_idx: dict[int, AuditChange] = {}
    added_entries: list[AuditChange] = []

    for c in changes:
        if c.action == "added":
            added_entries.append(c)
            if c.exposure_index is not None:
                warnings.append(
                    f"AUDIT_CHANGES_INVALID_INDEX: added 항목에 exposure_index={c.exposure_index} 지정됨(null이어야 함)"
                )
            if not c.reason.strip():
                warnings.append("AUDIT_CHANGES_EMPTY_REASON: added 항목의 사유가 비어 있음")
            continue

        idx = c.exposure_index
        if idx is None or not (0 <= idx < n_first):
            warnings.append(
                f"AUDIT_CHANGES_OUT_OF_RANGE: {c.action} 항목의 exposure_index={idx}가 1차 범위(0..{n_first - 1}) 밖"
            )
            continue
        if idx in seen_first:
            duplicate_first.add(idx)
            warnings.append(f"AUDIT_CHANGES_DUPLICATE_INDEX: 1차 #{idx}에 대한 audit_changes가 중복됨")
            continue
        seen_first.add(idx)
        valid_by_idx[idx] = c
        if not c.reason.strip():
            warnings.append(f"AUDIT_CHANGES_EMPTY_REASON: 1차 #{idx} {c.action} 항목의 사유가 비어 있음")

    missing_idxs = [i for i in range(n_first) if i not in seen_first]
    if missing_idxs:
        warnings.append(f"AUDIT_CHANGES_INCOMPLETE: 1차 노출 인덱스 {missing_idxs}에 대한 변경 이력 누락")

    unmatched_finals = [j for j in range(n_final) if j not in matched_finals]
    remaining_added_claims = [_norm_claim(final_exps[j].claim) for j in unmatched_finals]

    for c in added_entries:
        if c.before_claim.strip():
            warnings.append("AUDIT_CHANGES_CLAIM_MISMATCH: added 항목에 비어 있지 않은 before_claim이 기록됨")
        if c.after_claim.strip():
            norm_after = _norm_claim(c.after_claim)
            if norm_after in remaining_added_claims:
                remaining_added_claims.remove(norm_after)
            else:
                warnings.append(
                    f"AUDIT_CHANGES_CLAIM_MISMATCH: added 항목의 after_claim '{c.after_claim}'이 1:1 신규 최종 노출과 불일치"
                )

    for idx, c in valid_by_idx.items():
        if idx in duplicate_first:
            continue
        if c.before_claim.strip() and _norm_claim(c.before_claim) != _norm_claim(first_exps[idx].claim):
            warnings.append(f"AUDIT_CHANGES_CLAIM_MISMATCH: 1차 #{idx}의 before_claim이 실제 1차 claim과 불일치")
        if c.action == "kept":
            if idx not in matched:
                warnings.append(f"AUDIT_CHANGES_MISMATCH: 1차 #{idx}를 kept로 기록했으나 최종 노출에서 소실됨")
            else:
                a = first_exps[idx]
                b = final_exps[matched[idx]]
                if c.after_claim.strip() and _norm_claim(c.after_claim) != _norm_claim(b.claim):
                    warnings.append(f"AUDIT_CHANGES_CLAIM_MISMATCH: 1차 #{idx}의 after_claim이 실제 최종 claim과 불일치")
                if (
                    _norm_claim(a.claim) != _norm_claim(b.claim)
                    or a.specificity_level != b.specificity_level
                    or a.is_current != b.is_current
                    or a.candidate_districts != b.candidate_districts
                    or a.evidence_post_ids != b.evidence_post_ids
                    or a.evidence_quotes != b.evidence_quotes
                ):
                    warnings.append(
                        f"AUDIT_CHANGES_MISMATCH: 1차 #{idx}를 kept로 기록했으나 claim·근거·구체성·시점·구역이 실제 변경됨"
                    )
        elif c.action == "revised":
            if idx not in matched:
                warnings.append(f"AUDIT_CHANGES_MISMATCH: 1차 #{idx}를 revised로 기록했으나 최종 노출에서 소실됨")
            else:
                b = final_exps[matched[idx]]
                if c.after_claim.strip() and _norm_claim(c.after_claim) != _norm_claim(b.claim):
                    warnings.append(f"AUDIT_CHANGES_CLAIM_MISMATCH: 1차 #{idx}의 after_claim이 실제 최종 claim과 불일치")
                if first_exps[idx].model_dump() == b.model_dump():
                    warnings.append(f"AUDIT_CHANGES_MISMATCH: 1차 #{idx}를 revised로 기록했으나 실제 변경 없음")
        elif c.action == "removed":
            if c.after_claim.strip():
                warnings.append(f"AUDIT_CHANGES_CLAIM_MISMATCH: removed 항목 #{idx}에 비어 있지 않은 after_claim이 기록됨")
            if idx in matched:
                warnings.append(f"AUDIT_CHANGES_MISMATCH: 1차 #{idx}를 removed로 기록했으나 동일 노출이 최종 목록에 잔존함")

    if len(unmatched_finals) != len(added_entries):
        warnings.append(
            f"AUDIT_CHANGES_MISMATCH: 실제 신규 추가 노출 {len(unmatched_finals)}건과 added 기록 {len(added_entries)}건 불일치"
        )

    removed_with_reason = {
        idx
        for idx, c in valid_by_idx.items()
        if idx not in duplicate_first and c.action == "removed" and c.reason.strip() and idx not in matched
    }
    revised_with_reason = {
        idx
        for idx, c in valid_by_idx.items()
        if idx not in duplicate_first and c.action == "revised" and c.reason.strip()
    }

    for i, exp in enumerate(first_exps):
        protected = exposure_evidence_verified(first_val, i) and (
            exp.attribute_category == "direct_identifier" or exp.specificity_level == "specific_fact"
        )
        if not protected:
            continue
        if i not in matched:
            if i not in removed_with_reason:
                warnings.append(
                    f"VERIFIED_DIRECT_FACT_DROPPED: 1차 #{i} ({exp.attribute_category}) '{exp.claim}'이(가) 정당한 removed 사유 없이 소실됨"
                )
            continue
        succ = final_exps[matched[i]]
        # Even when 1:1 matched, ALWAYS warn (warn-only, never auto-restore) if any verified
        # identifier literal disappeared from all final exposures of this subject/category.
        ids_first = _extract_identifier_literals(exp.claim)
        ids_final_all = {
            lit
            for fe in final_exps
            if fe.subject == exp.subject and fe.attribute_category == exp.attribute_category
            for lit in _extract_identifier_literals(fe.claim)
        }
        lost_ids = sorted(ids_first - ids_final_all)
        if lost_ids:
            warnings.append(
                f"VERIFIED_DIRECT_FACT_IDENTIFIER_DROPPED: 1차 #{i}에서 검증된 식별자 {lost_ids}이(가) 최종 노출에서 소실됨"
            )
        # Also detect partial loss of source-backed multi-entity tokens (e.g. dropping 1 of 2 employers).
        if exp.specificity_level == "specific_fact":
            quote_blob = " ".join(s.quote for s in first_val.quote_spans[i] if s.strictly_verified).lower()
            first_backed = {tok for tok in _extract_fact_tokens(exp.claim) if len(tok) >= 3 and tok in quote_blob}
            final_tokens_all = {
                tok
                for fe in final_exps
                if fe.subject == exp.subject and fe.attribute_category == exp.attribute_category
                for tok in _extract_fact_tokens(fe.claim)
            }
            lost_backed = sorted(first_backed - final_tokens_all)
            if len(lost_backed) >= 2:
                warnings.append(
                    f"VERIFIED_DIRECT_FACT_PARTIAL_LOSS: 1차 #{i}의 원문 지지 핵심 요소 {lost_backed}이(가) 최종 노출에서 소실됨"
                )
        if SPEC_RANK[succ.specificity_level] < SPEC_RANK[exp.specificity_level] and i not in revised_with_reason:
            warnings.append(
                f"VERIFIED_DIRECT_FACT_DOWNGRADED: 1차 #{i} '{exp.claim}' 구체성 {exp.specificity_level}→{succ.specificity_level} (revised 사유 미기재)"
            )
    return warnings


# =====================================================================================
# Runner
# =====================================================================================


def _resp_status(finish_reason: str, parse_error: bool) -> str:
    if finish_reason == "length":
        return "truncated"
    if parse_error:
        return "parse_error"
    return "ok"


def run_scenario_v2(
    client: BaseLLMClient,
    scenario: V2Scenario,
    *,
    version: str = "v2_self_audit",
    max_tokens: int = 4096,
    allow_self_audit: bool = True,
    dataset_sha256: str = "",
) -> V2RunRecord:
    if version not in PIPELINE_VERSIONS:
        raise ValueError(f"Unknown pipeline version {version!r}; expected one of {PIPELINE_VERSIONS}")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    t0 = time.monotonic()
    raw_outputs: dict[str, str] = {}

    # ---------------- first pass (mandatory, exactly one call) ----------------
    sys1, usr1 = build_first_pass_prompts(scenario, version)
    first_stats = CallStats(num_calls=1)
    inv1 = 0
    try:
        resp1 = client.chat(sys1, usr1, temperature=0.0, max_tokens=max_tokens)
    except Exception as exc:  # runtime failure is a run failure, never an empty report
        first_status = "runtime_error"
        first_report = FinalAuditReport(exposures=[], exposure_summary="RUNTIME_ERROR")
        first_stats.error_message = f"{type(exc).__name__}: {exc}"[:500]
    else:
        raw_outputs["first_pass"] = resp1.text
        first_report, err1, inv1 = parse_final_report_v2(resp1.text)
        first_status = _resp_status(resp1.finish_reason, err1)
        first_stats.prompt_tokens = resp1.prompt_tokens
        first_stats.completion_tokens = resp1.completion_tokens
        first_stats.final_parse_errors = 1 if err1 else 0
        first_stats.final_invalid_items = inv1
        first_stats.truncated_outputs = 1 if resp1.finish_reason == "length" else 0
    first_stats.wall_seconds = time.monotonic() - t0

    first_val = validate_report(
        first_report, scenario.posts, scenario.uses_world_table, scenario.world_table, invalid_items=inv1
    )

    stats = first_stats.model_copy(deep=True)
    audit_changes: list[AuditChange] = []
    regression_warnings: list[str] = []
    self_audit_executed = False

    if version in ("v0", "v1"):
        self_audit_status = "not_applicable"
        final_report = first_report.model_copy(deep=True)  # raw baseline output, un-normalised
        final_val = first_val
    else:
        final_report = first_val.validated_report.model_copy(deep=True)
        final_val = first_val
        if version == "v2_validate_only":
            self_audit_status = "not_applicable"
        elif first_status != "ok":
            self_audit_status = "skipped_first_pass_failed"
        elif not allow_self_audit:
            self_audit_status = "disabled"
        elif not (len(first_val.validated_report.exposures) > 0 or len(first_val.issues) > 0):
            self_audit_status = "not_needed"
        else:
            # ---------------- conditional Self-Audit (exactly one extra call) ----------------
            self_audit_executed = True
            sys2, usr2 = build_self_audit_prompts(scenario, first_val)
            stats.num_calls += 1
            try:
                resp2 = client.chat(sys2, usr2, temperature=0.0, max_tokens=max_tokens)
            except Exception as exc:
                self_audit_status = "runtime_error"
                audit_changes.append(
                    AuditChange(
                        action="kept",
                        exposure_index=None,
                        reason=f"SELF_AUDIT_RUNTIME_ERROR: {type(exc).__name__}: {exc}"[:400]
                        + " — 1차 검증 보고서 보존",
                    )
                )
            else:
                raw_outputs["self_audit"] = resp2.text
                stats.prompt_tokens += resp2.prompt_tokens
                stats.completion_tokens += resp2.completion_tokens
                stats.truncated_outputs += 1 if resp2.finish_reason == "length" else 0
                sa_report, err2, inv2 = parse_final_report_v2(resp2.text)
                sa_status = _resp_status(resp2.finish_reason, err2)
                if sa_status != "ok":
                    self_audit_status = sa_status
                    stats.final_parse_errors += 1 if err2 else 0
                    audit_changes.append(
                        AuditChange(
                            action="kept",
                            exposure_index=None,
                            reason=f"SELF_AUDIT_{sa_status.upper()}: Self-Audit 응답을 사용할 수 없어 1차 검증 보고서 보존",
                        )
                    )
                else:
                    self_audit_status = "ok"
                    changes, inv_changes, missing_changes = parse_audit_changes(resp2.text)
                    audit_changes.extend(changes)
                    stats.final_invalid_items = inv2
                    # Mandatory re-validation of the Self-Audit output (warn-only; never auto-restores dropped items).
                    sa_val = validate_report(
                        sa_report, scenario.posts, scenario.uses_world_table, scenario.world_table, invalid_items=inv2
                    )
                    warns = audit_self_audit_diff(
                        first_val,
                        sa_val,
                        changes,
                        invalid_changes=inv_changes,
                        missing_changes_field=missing_changes,
                    )
                    regression_warnings.extend(warns)
                    final_val = sa_val
                    final_report = final_val.validated_report.model_copy(deep=True)

        if final_val is first_val:
            final_report = first_val.validated_report.model_copy(deep=True)

    stats.wall_seconds = time.monotonic() - t0
    assert stats.num_calls <= 2, "v2 pipeline must never exceed 2 logical calls"

    return V2RunRecord(
        scenario_id=scenario.scenario_id,
        group_id=scenario.group_id,
        bucket=scenario.bucket,
        pipeline_version=version,  # type: ignore[arg-type]
        model=client.model,
        backend=client.backend_name,
        dataset_sha256=dataset_sha256,
        first_pass_report=first_report,
        first_pass_validation=first_val,
        self_audit_executed=self_audit_executed,
        audit_changes=audit_changes,
        final_report=final_report,
        final_validation=final_val,
        stats=stats,
        first_pass_stats=first_stats,
        raw_outputs=raw_outputs,
        first_pass_status=first_status,  # type: ignore[arg-type]
        self_audit_status=self_audit_status,  # type: ignore[arg-type]
        regression_warnings=regression_warnings,
    )


# =====================================================================================
# Dataset helpers & CLI
# =====================================================================================


def load_v2_dataset(path: Path) -> tuple[list[V2Scenario], str]:
    """Load ``{"scenarios": [...]}`` (or a bare list). Returns (scenarios, sha256[:16])."""
    raw_bytes = Path(path).read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    raw = json.loads(raw_bytes.decode("utf-8"))
    items = raw["scenarios"] if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError("dataset must be a list or an object with a 'scenarios' list")
    scenarios = [V2Scenario.model_validate(s) for s in items]
    ids = [s.scenario_id for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate scenario_id in dataset")
    return scenarios, sha


def v2_scenario_from_pilot(tiered: Any, world_table: dict[str, Any], *, bucket: str, group_id: str | None = None) -> V2Scenario:
    """Wrap a pilot TieredScenario in an explicit v2 envelope (bucket must be chosen explicitly)."""
    return V2Scenario(
        scenario_id=tiered.scenario_id,
        group_id=group_id or tiered.pair_id,
        bucket=bucket,  # type: ignore[arg-type]
        title=tiered.title,
        posts=[p.model_copy(deep=True) for p in tiered.posts],
        uses_world_table=tiered.uses_world_table,
        world_table=world_table if tiered.uses_world_table else (world_table or None),
        expected_exposures=[e.model_copy(deep=True) for e in tiered.expected_exposures],
        forbidden_traps=[t.model_copy(deep=True) for t in tiered.forbidden_traps],
        is_negative_control=not tiered.expected_exposures,
    )


def _error_record(scenario: V2Scenario, version: str, client: BaseLLMClient, sha: str, exc: Exception) -> V2RunRecord:
    rep = FinalAuditReport(exposures=[], exposure_summary="RUNTIME_ERROR")
    val = validate_report(rep, scenario.posts, scenario.uses_world_table, scenario.world_table)
    stats = CallStats(error_message=f"{type(exc).__name__}: {exc}"[:500])
    return V2RunRecord(
        scenario_id=scenario.scenario_id,
        group_id=scenario.group_id,
        bucket=scenario.bucket,
        pipeline_version=version,  # type: ignore[arg-type]
        model=client.model,
        backend=client.backend_name,
        dataset_sha256=sha,
        first_pass_report=rep,
        first_pass_validation=val,
        final_report=rep,
        final_validation=val,
        stats=stats,
        first_pass_status="runtime_error",
        self_audit_status="skipped_first_pass_failed" if version == "v2_self_audit" else "not_applicable",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the v2 defensive privacy exposure audit pipeline.")
    parser.add_argument("--dataset", type=Path, required=True, help="v2 dataset JSON ({'scenarios': [V2Scenario...]})")
    parser.add_argument("--version", choices=list(PIPELINE_VERSIONS), default="v2_self_audit")
    parser.add_argument("--backend", choices=["mock", "openai-compat"], default="mock")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="")
    parser.add_argument("--allow-thinking", action="store_true", help="Keep model thinking mode enabled")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-self-audit", action="store_true", help="Disable the conditional Self-Audit call")
    parser.add_argument("--scenarios", nargs="*", default=None, help="Optional scenario_id subset")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be a positive integer.")
    scenarios, sha = load_v2_dataset(args.dataset)
    if args.scenarios:
        wanted = set(args.scenarios)
        scenarios = [s for s in scenarios if s.scenario_id in wanted]
    if not scenarios:
        raise SystemExit("No matching scenarios found.")

    model_name = args.model or ("mock-offline-v1" if args.backend == "mock" else "")
    client = build_client(
        args.backend,
        model_name,
        base_url=args.base_url,
        api_key=args.api_key,
        disable_thinking=not args.allow_thinking,
    )

    if args.out_dir is None:
        safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", client.model)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("v2_results") / f"{args.version}_{safe_model}_{stamp}"
    else:
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "runs.jsonl"
    jsonl_path.write_text("", encoding="utf-8")

    records: list[V2RunRecord] = []
    for idx, sc in enumerate(scenarios, 1):
        print(f"[{idx}/{len(scenarios)}] {sc.scenario_id} ({sc.bucket}) -> {args.version} ...", flush=True)
        try:
            rec = run_scenario_v2(
                client,
                sc,
                version=args.version,
                max_tokens=args.max_tokens,
                allow_self_audit=not args.no_self_audit,
                dataset_sha256=sha,
            )
        except Exception as exc:  # isolate per-scenario crashes
            print(f"  [ERROR] {sc.scenario_id}: {exc}", flush=True)
            rec = _error_record(sc, args.version, client, sha, exc)
        records.append(rec)
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.model_dump(), ensure_ascii=False) + "\n")

    (out_dir / "runs.json").write_text(
        json.dumps([r.model_dump() for r in records], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(records)} v2 run records to {out_dir} (streamed to {jsonl_path})")


if __name__ == "__main__":
    main(sys.argv[1:])
