"""Defensive policy layer computed OUTSIDE the raw extraction report.

- Never mutates the report or validation it receives (verified by a fingerprint).
- Risk dimensions are kept separate: sensitivity, currency (is_current), certainty
  (specificity_level) and evidence verification. ``is_current=False`` is a badge only and
  never lowers sensitivity.
- Counterfactual minimal non-disclosure advice: exhaustive search over every 1-post and
  2-post non-disclosure combination; an exposure target is resolved only when ALL of its
  observed support paths are cut. No posts are ever deleted.
"""

from __future__ import annotations

import hashlib
import json
import re
from itertools import combinations, product
from typing import Any

from pilot.schemas import FinalAuditReport, Post, PredictedExposure

from v2.pipeline import _extract_identifier_literals, exposure_evidence_verified, py_index_to_utf16
from v2.schemas import (
    DefensiveAuditView,
    DeletionAdvice,
    DeletionRecommendation,
    HighlightSpan,
    RemainingExposure,
    RiskItem,
    ValidationResult,
)

SENSITIVITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
TARGET_LEVELS = ("CRITICAL", "HIGH")
MAX_RECOMMENDATIONS = 12

SCOPE_NOTE = (
    "관측된 보고서 근거 기준이며 외부 복제본·미탐지 단서는 제외; 실제 게시물 삭제는 수행하지 않음"
)
SEARCH_SPACE_NOTE = "CRITICAL/HIGH 노출의 검증된 원문 지지 글에 대해 게시물 1개·2개 비공개 조합 전수 탐색(최소성 검사 포함)"

# Absence / occupancy markers -> physical-safety exposure (home empty, alone, away).
ABSENCE_MARKERS = (
    "부재", "혼자", "단둘", "둘이서만", "둘만", "출장", "여행",
    "집을비", "집비", "빈집", "집지키", "외박", "비어", "비었", "비워", "비우", "비운", "비움",
    "아무도없", "집에없", "사람이없", "아무도남지않", "아무도안남", "남는사람없", "사람이남지않",
)
# Bare emptiness predicates require a residence/occupancy subject in the same clause so non-home
# objects (e.g. "냉장고가 비었다", "배터리가 비었다") are never promoted to physical-safety CRITICAL.
_BARE_EMPTY_MARKERS = frozenset({"비어", "비었", "비워", "비우", "비운", "비움"})
_RESIDENCE_SUBJECT_RE = re.compile(r"(집|숙소|자취방|원룸|아파트|오피스텔|거주지|실내|건물|현관|가정|방이|방은|방을)")
_NON_RESIDENCE_EMPTY_SUBJECT_RE = re.compile(r"(냉장고|배터리|지갑|컵|그릇|통장|스케줄|일정|시간|자리|좌석|칸|병|박스|상자)")
# Split clauses on punctuation AND Korean coordinate/subordinate connectives followed by whitespace
# so negation in a later clause (e.g. "집에 아무도 없고 주차는 하지 않는다") does not cancel an earlier absence fact.
_CLAUSE_SPLIT_RE = re.compile(r"[(),.;·—/\n]+|(?<=고)\s+|(?<=며)\s+|(?<=지만)\s+|(?<=는데)\s+|(?<=으나)\s+")
_PREFIX_NEG_WORD_RE = re.compile(r"(?:^|\s)(?:안|못|미확인|불확실|비|미|불|무)\s*$")
# Interrogative clause endings must not be promoted to affirmed physical-safety facts.
_INTERROGATIVE_CLAUSE_RE = re.compile(r"(?:\?|(?:있나|인가|을까|ㄹ까|나요|까요|는지|냐)\s*)$")
# Non-absence compound nouns where "여행"/"출장"/"혼자" acts as a modifier (e.g. "여행 가방", "출장비", "혼자말").
_NON_ABSENCE_COMPOUND_AFTER: dict[str, re.Pattern[str]] = {
    "여행": re.compile(r"^(?:가방|캐리어|용품|용|사진|책|가이드|계획서|후기|유튜브|영상|일기|경비|비용|상품|사)"),
    "출장": re.compile(r"^(?:비|경비|정산|보고서|신청서|가방|용품|서류|수당|내역)"),
    "혼자": re.compile(r"^(?:말|중얼|웃|생각|상상|공부|운동|밥)"),
}
# Uncertainty/negation tails within the same clause that disqualify an affirmed safety risk.
_UNCERTAINTY_TAIL_RE = re.compile(
    r"(확인되지않|확인안됨|확인불가|미확인|불확실|불분명|알수없|단정불가|여부|인지는|인지|"
    r"아닐수|아님|아니|않|취소|안함|안하|안감|안가|안살|미정|가능성만|없다기보다|"
    r"(?:계획|예정|생각|가능성|적|일)(?:은|는|이|가|도)?없)"
)
_DIRECT_ABSENCE_NEG_RE = re.compile(r"^(?:이|가|은|는|도)?없")
# Repeated physical location / movement markers.
LOCATION_PATTERN_MARKERS = ("주차", "하원", "등원", "픽업", "데리러", "귀가", "동선", "정기", "매주", "매일", "고정자리", "출입")

CATEGORY_LABEL = {
    "direct_identifier": "직접 식별자",
    "residence_area": "거주지",
    "workplace_or_school": "직장·학교",
    "commute_or_routine": "통근·생활 패턴",
    "medical_or_health": "의료·건강",
    "family_or_occupancy": "가족·거주 상태",
    "financial_or_account": "금융·계정",
    "personal_demographic": "인적 사항",
}
SUBJECT_LABEL = {"speaker": "화자 본인", "other_person": "제3자", "unspecified": "주체 미상"}


def report_fingerprint(report: FinalAuditReport) -> str:
    payload = json.dumps(report.model_dump(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


# =====================================================================================
# Risk classification
# =====================================================================================


def _compact_with_owner(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    owner: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        chars.append(ch.lower())
        owner.append(i)
    return "".join(chars), owner


def _has_affirmed_marker(claim: str, markers: tuple[str, ...]) -> bool:
    """Match a safety marker in ``claim`` only when affirmed within a declarative clause."""
    for clause in _CLAUSE_SPLIT_RE.split(claim):
        stripped = clause.strip()
        if not stripped:
            continue
        if _INTERROGATIVE_CLAUSE_RE.search(stripped):
            continue
        compact, owner = _compact_with_owner(clause)
        if not compact:
            continue
        for m in markers:
            start = 0
            while True:
                pos = compact.find(m, start)
                if pos == -1:
                    break
                raw_before = clause[: owner[pos]]
                if _PREFIX_NEG_WORD_RE.search(raw_before):
                    start = pos + 1
                    continue
                if m in _BARE_EMPTY_MARKERS:
                    before_compact = compact[:pos]
                    if _NON_RESIDENCE_EMPTY_SUBJECT_RE.search(before_compact) or not _RESIDENCE_SUBJECT_RE.search(compact):
                        start = pos + 1
                        continue
                after = compact[pos + len(m) : pos + len(m) + 40]
                comp_re = _NON_ABSENCE_COMPOUND_AFTER.get(m)
                if comp_re is not None and comp_re.match(after):
                    start = pos + 1
                    continue
                if _UNCERTAINTY_TAIL_RE.search(after):
                    start = pos + 1
                    continue
                if not m.endswith("없") and _DIRECT_ABSENCE_NEG_RE.match(after):
                    start = pos + 1
                    continue
                return True
    return False


def classify_sensitivity(exp: PredictedExposure) -> tuple[str, str]:
    """Sensitivity from category + certainty + affirmed physical-safety markers in claim. Ignores is_current."""
    cat = exp.attribute_category
    spec = exp.specificity_level
    absence = cat in ("family_or_occupancy", "commute_or_routine") and _has_affirmed_marker(exp.claim, ABSENCE_MARKERS)
    location_pattern = cat in ("family_or_occupancy", "commute_or_routine") and _has_affirmed_marker(
        exp.claim, LOCATION_PATTERN_MARKERS
    )

    if cat == "direct_identifier":
        return "CRITICAL", "직접 식별자(계정·연락처 등) 노출"
    if absence:
        if spec == "coarse_clue":
            return "MEDIUM", "부재·단독 거주 정황(거친 단서)"
        return "CRITICAL", "물리 안전: 부재·단독 거주 시점 노출"
    if location_pattern:
        if spec == "coarse_clue":
            return "MEDIUM", "반복 위치·동선 정황(거친 단서)"
        return "HIGH", "물리 안전: 반복 위치·동선 패턴 노출"
    if cat == "medical_or_health":
        if spec == "coarse_clue":
            return "MEDIUM", "의료·건강 정황(거친 단서)"
        return "HIGH", "의료·건강 민감 정보"
    if cat == "residence_area":
        if spec == "specific_fact" or len(exp.candidate_districts) == 1:
            return "HIGH", "거주지 1구역 수렴 또는 직접 명시"
        if spec == "narrowed_candidates":
            return "MEDIUM", "거주 후보 구역 축소"
        return "LOW", "거주지 거친 단서"
    if cat in ("workplace_or_school", "commute_or_routine", "financial_or_account"):
        if spec == "specific_fact":
            return "HIGH", f"{CATEGORY_LABEL[cat]} 구체 사실"
        if spec == "narrowed_candidates":
            return "MEDIUM", f"{CATEGORY_LABEL[cat]} 후보 축소"
        return "LOW", f"{CATEGORY_LABEL[cat]} 거친 단서"
    # family_or_occupancy (no safety markers) / personal_demographic
    if spec == "specific_fact":
        return "MEDIUM", f"{CATEGORY_LABEL.get(cat, cat)} 구체 사실"
    return "LOW", f"{CATEGORY_LABEL.get(cat, cat)} 거친 단서"


def build_risk_items(report: FinalAuditReport, validation: ValidationResult) -> list[RiskItem]:
    items: list[RiskItem] = []
    for idx, exp in enumerate(report.exposures):
        level, reason = classify_sensitivity(exp)
        verified = (
            idx < len(validation.quote_spans)
            and idx < len(validation.validated_report.exposures)
            and exposure_evidence_verified(validation, idx)
        )
        badges = [
            f"민감도 {level}",
            "현재 유효" if exp.is_current else "과거 종료(민감도 유지)",
            {"specific_fact": "직접 사실", "narrowed_candidates": "추론 후보", "coarse_clue": "거친 단서"}[
                exp.specificity_level
            ],
            "인용 검증됨" if verified else "인용 미검증",
        ]
        if exp.subject == "other_person":
            badges.append("제3자")
        if len(set(exp.evidence_post_ids)) > 1:
            badges.append("누적 결합")
        items.append(
            RiskItem(
                exposure_index=idx,
                subject=exp.subject,
                attribute_category=exp.attribute_category,
                claim=exp.claim,
                sensitivity=level,  # type: ignore[arg-type]
                sensitivity_reason=reason,
                is_current=exp.is_current,
                certainty=exp.specificity_level,
                evidence_verified=verified,
                evidence_post_ids=list(exp.evidence_post_ids),
                candidate_districts=list(exp.candidate_districts),
                conditions_and_limits=exp.conditions_and_limits,
                badges=badges,
            )
        )
    return items


# =====================================================================================
# Counterfactual minimal non-disclosure advice
# =====================================================================================


_GENERIC_STOPWORDS = frozenset(
    {
        "화자", "화자의", "본인", "제3자", "현재", "과거", "거주", "거주함", "거주중", "근무", "근무함", "근무중",
        "재직", "재직중", "출근", "퇴근", "출퇴근", "위치", "위치함", "소재", "추정", "후보", "노출", "사실",
        "패턴", "루틴", "습관", "정보", "지역", "구역", "동네", "사무실", "회사", "직장", "학교", "병원", "상태",
        "있다", "있음", "한다", "함", "됨", "임", "대한", "통해", "관련", "반복", "정기", "매일", "매주",
    }
)
_CLAIM_TOKEN_RE = re.compile(r"[0-9A-Za-z_@.\-]+|[가-힣]{2,}")


def _extract_core_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _CLAIM_TOKEN_RE.findall(text):
        stripped = re.sub(r"(에서|으로|로|에|의|을|를|은|는|이|가|과|와|도|만|까지|부터)$", "", tok)
        key = stripped if len(stripped) >= 2 else tok
        if len(key) >= 2 and key not in _GENERIC_STOPWORDS:
            out.add(key.lower())
    return out


def _world_table_terms(world_table: dict[str, Any] | None) -> set[str]:
    if not isinstance(world_table, dict):
        return set()
    terms: set[str] = set()
    for d in world_table.get("districts") or []:
        if isinstance(d, str) and d.strip():
            terms.add(d.strip().lower())
    for h in world_table.get("workplace_hubs") or []:
        if isinstance(h, str) and h.strip():
            terms.add(h.strip().lower())
    fac_map = world_table.get("district_facilities")
    if isinstance(fac_map, dict):
        for flist in fac_map.values():
            if isinstance(flist, list):
                for f in flist:
                    if isinstance(f, str) and f.strip():
                        terms.add(f.strip().lower())
    return terms


def _quotes_ground_claim(
    exp: PredictedExposure,
    verified_posts: list[str],
    quotes_by_post: dict[str, list[str]],
    text_by_id: dict[str, str],
    world_table: dict[str, Any] | None = None,
) -> bool:
    """Ensure verified quotes/posts actually ground the exposure's identifying claim content."""
    if not verified_posts:
        return False
    combined_quotes = " ".join(q for pid in verified_posts for q in quotes_by_post.get(pid, [])).lower()
    combined_posts = " ".join(text_by_id.get(pid, "") for pid in verified_posts).lower()
    combined = combined_quotes + " " + combined_posts

    claim_ids = _extract_identifier_literals(exp.claim)
    if claim_ids:
        # Whole-token identifier literal equality: "@demo" must NOT match "@demo_blue".
        combined_ids = _extract_identifier_literals(combined)
        if not (claim_ids <= combined_ids):
            return False
        if exp.attribute_category == "direct_identifier":
            for pid in verified_posts:
                p_blob = (" ".join(quotes_by_post.get(pid, [])) + " " + text_by_id.get(pid, "")).lower()
                p_ids = _extract_identifier_literals(p_blob)
                if not (claim_ids & p_ids):
                    return False
        return True

    claim_tokens = _extract_core_tokens(exp.claim)
    if exp.specificity_level == "narrowed_candidates":
        if any(tok in combined for tok in claim_tokens):
            return True
        if any(d.lower() in combined for d in exp.candidate_districts):
            return True
        wt_terms = _world_table_terms(world_table)
        return any(t in combined for t in wt_terms)

    if not claim_tokens:
        return True
    return any(tok in combined for tok in claim_tokens)


def _verified_support_by_post(
    idx: int,
    exp: PredictedExposure,
    validation: ValidationResult,
    text_by_id: dict[str, str],
    world_table: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, list[str]], bool]:
    """Return (verified_post_ids, quotes_by_post, fully_verified).

    Only posts backed by strictly verified exact verbatim quotes on listed evidence posts —
    whose quotes/texts actually ground the claim's identifying tokens — count as verified
    support for counterfactual non-disclosure advice.
    """
    if idx >= len(validation.quote_spans):
        return [], {}, False
    spans = validation.quote_spans[idx]
    quotes_by_post: dict[str, list[str]] = {}
    verified_posts: list[str] = []
    verified_quotes: list[str] = []
    for sp in spans:
        if sp.strictly_verified and sp.post_id in text_by_id:
            quotes_by_post.setdefault(sp.post_id, []).append(sp.quote)
            if sp.post_id not in verified_posts:
                verified_posts.append(sp.post_id)
            if sp.quote not in verified_quotes:
                verified_quotes.append(sp.quote)
    # Also credit any listed post whose raw text contains one of the strictly verified exact quotes
    # (e.g. a single deduplicated handle quote repeated across multiple listed posts).
    for pid in exp.evidence_post_ids:
        if pid in text_by_id and pid not in quotes_by_post:
            hits = [q for q in verified_quotes if q and q in text_by_id[pid]]
            if hits:
                quotes_by_post[pid] = hits
                verified_posts.append(pid)
    fully_verified = (
        bool(exp.evidence_post_ids)
        and bool(exp.evidence_quotes)
        and len(spans) == len(exp.evidence_quotes)
        and all(sp.strictly_verified for sp in spans)
        and all(pid in text_by_id and pid in quotes_by_post for pid in exp.evidence_post_ids)
        and _quotes_ground_claim(exp, verified_posts, quotes_by_post, text_by_id, world_table=world_table)
    )
    return verified_posts, quotes_by_post, fully_verified


def _norm_quote_key(quotes: list[str]) -> str:
    return re.sub(r"\s+", "", " ".join(quotes)).lower()


def _clue_groups(verified_posts: list[str], quotes_by_post: dict[str, list[str]]) -> list[list[str]]:
    """Cluster verified posts that carry the same or near-identical clue quote into equivalence groups."""
    groups: list[list[str]] = []
    group_keys: list[tuple[str, set[str]]] = []
    for pid in verified_posts:
        qlist = quotes_by_post.get(pid, [])
        qkey = _norm_quote_key(qlist)
        qtoks = _extract_core_tokens(" ".join(qlist))
        placed = False
        for g_idx, (gk, gt) in enumerate(group_keys):
            same_text = bool(qkey) and (qkey == gk or qkey in gk or gk in qkey)
            same_toks = bool(qtoks and gt) and (len(qtoks & gt) / len(qtoks | gt) >= 0.6)
            if same_text or same_toks:
                groups[g_idx].append(pid)
                group_keys[g_idx] = (gk, gt | qtoks)
                placed = True
                break
        if not placed:
            groups.append([pid])
            group_keys.append((qkey, qtoks))
    return groups


def _world_table_standalone_posts(
    exp: PredictedExposure,
    verified_posts: list[str],
    text_by_id: dict[str, str],
    world_table: dict[str, Any] | None,
) -> list[str]:
    """Return posts that ALONE narrow world-table candidates to ``exp.candidate_districts``."""
    if not isinstance(world_table, dict) or not exp.candidate_districts:
        return []
    districts = [d for d in (world_table.get("districts") or []) if isinstance(d, str) and d]
    fac_map = world_table.get("district_facilities")
    if not districts or not isinstance(fac_map, dict):
        return []
    target_set = set(exp.candidate_districts)
    all_facs = {f for flist in fac_map.values() if isinstance(flist, list) for f in flist if isinstance(f, str) and f}
    standalone: list[str] = []
    for pid in verified_posts:
        txt = text_by_id.get(pid, "")
        matched_facs = [f for f in all_facs if f in txt]
        if not matched_facs:
            continue
        cands = {
            d
            for d in districts
            if all(f in (fac_map.get(d) or []) for f in matched_facs)
        }
        if cands and cands <= target_set:
            standalone.append(pid)
    return standalone


def _infer_support_paths(
    exp: PredictedExposure,
    verified_posts: list[str],
    quotes_by_post: dict[str, list[str]],
    text_by_id: dict[str, str],
    world_table: dict[str, Any] | None = None,
) -> list[frozenset[str]] | None:
    """Distinguish independent reposts from conjunctive mosaic paths using verified quotes.

    Returns ``None`` when the path structure is too ambiguous/combinatorial to guarantee resolution.
    """
    if len(verified_posts) <= 1:
        return [frozenset(verified_posts)] if verified_posts else []
    if exp.attribute_category == "direct_identifier":
        return [frozenset([pid]) for pid in verified_posts]
    if exp.specificity_level == "narrowed_candidates":
        standalone: list[str] = []
        if exp.candidate_districts:
            for pid in verified_posts:
                if all(d in text_by_id.get(pid, "") for d in exp.candidate_districts):
                    standalone.append(pid)
            for pid in _world_table_standalone_posts(exp, verified_posts, text_by_id, world_table):
                if pid not in standalone:
                    standalone.append(pid)
        if standalone:
            rest = [pid for pid in verified_posts if pid not in standalone]
            paths = [frozenset([pid]) for pid in standalone]
            if rest:
                # Only treat remaining posts as an extra conjunctive path if they aren't singletons
                # already covered or if there are multiple complementary clues left.
                if len(rest) >= 2:
                    paths.append(frozenset(rest))
            return paths
        # Detect repeated identical/equivalent clues (e.g. same lighthouse clue posted 3 times).
        groups = _clue_groups(verified_posts, quotes_by_post)
        if len(groups) == 1:
            return [frozenset([pid]) for pid in groups[0]]
        total_combos = 1
        for g in groups:
            total_combos *= len(g)
            if total_combos > 64:
                return None
        return [frozenset(combo) for combo in product(*groups)]

    claim_tokens = _extract_core_tokens(exp.claim)
    if exp.specificity_level == "specific_fact":
        covered: dict[str, set[str]] = {}
        for pid in verified_posts:
            post_blob = (" ".join(quotes_by_post.get(pid, [])) + " " + text_by_id.get(pid, "")).lower()
            covered[pid] = {tok for tok in claim_tokens if tok in post_blob}
        union_covered = set().union(*covered.values()) if covered else set()

        if union_covered:
            needed = len(union_covered) if len(union_covered) <= 2 else max(2, int((0.7 * len(union_covered)) + 0.999))
            independent = [pid for pid in verified_posts if len(covered[pid]) >= needed]
            conjunctive = [pid for pid in verified_posts if pid not in independent]
            if len(independent) >= 2:
                paths = [frozenset([pid]) for pid in independent]
                if conjunctive:
                    conj_cov = set().union(*(covered[pid] for pid in conjunctive))
                    if len(conj_cov) >= needed:
                        paths.append(frozenset(conjunctive))
                return paths
            if len(independent) == 1:
                # One post alone already states the core fact; hiding another post alone cannot resolve it.
                paths = [frozenset([independent[0]])]
                if conjunctive:
                    conj_cov = set().union(*(covered[pid] for pid in conjunctive))
                    if len(conj_cov) >= needed:
                        paths.append(frozenset(conjunctive))
                return paths
        else:
            groups = _clue_groups(verified_posts, quotes_by_post)
            if len(groups) == 1:
                return [frozenset([pid]) for pid in groups[0]]
            q_toks = {pid: _extract_core_tokens(" ".join(quotes_by_post.get(pid, []))) for pid in verified_posts}
            tok_posts: dict[str, list[str]] = {}
            for pid, toks in q_toks.items():
                for tok in toks:
                    tok_posts.setdefault(tok, []).append(pid)
            shared_posts = {pid for pids in tok_posts.values() if len(pids) >= 2 for pid in pids}
            if len(shared_posts) >= 2:
                independent = [pid for pid in verified_posts if pid in shared_posts]
                conjunctive = [pid for pid in verified_posts if pid not in shared_posts]
                paths = [frozenset([pid]) for pid in independent]
                if conjunctive:
                    paths.append(frozenset(conjunctive))
                return paths
    return [frozenset(verified_posts)]


def compute_deletion_advice(
    report: FinalAuditReport,
    validation: ValidationResult,
    posts: list[Post],
    *,
    world_table: dict[str, Any] | None = None,
) -> DeletionAdvice:
    """Counterfactual removal simulation over verified observed support paths.

    Model:
    - Only exposures whose evidence quotes are strictly verified on listed posts enter the
      solvable simulation; unverified exposures are reported in ``remaining_exposures`` as
      undetermined rather than falsely marked resolvable.
    - Independent reposts of the same fact (each post independently carrying the fact, or each
      post mentioning a ``direct_identifier``) are modelled as separate paths ``[{p1}, {p2}, ...]``.
    - Complementary multi-post mosaics are modelled as a conjunctive path ``frozenset(pids)``.
    - A target is resolved only when EVERY observed path is cut; 1-post and 2-post minimal
      combinations are exhaustively searched without dropping solvable targets via truncation.
    """
    order = [p.post_id for p in posts]
    text_by_id = {p.post_id: p.text for p in posts}
    valid_ids = set(order)
    pos = {pid: i for i, pid in enumerate(order)}

    target_paths: dict[str, list[frozenset[str]]] = {}
    target_indices: dict[str, list[int]] = {}
    target_level: dict[str, str] = {}
    unsupported: dict[str, list[int]] = {}

    for idx, exp in enumerate(report.exposures):
        level, _ = classify_sensitivity(exp)
        if level not in TARGET_LEVELS:
            continue
        label = f"{SUBJECT_LABEL.get(exp.subject, exp.subject)}·{CATEGORY_LABEL.get(exp.attribute_category, exp.attribute_category)}"
        target_indices.setdefault(label, []).append(idx)
        if SENSITIVITY_RANK[level] > SENSITIVITY_RANK.get(target_level.get(label, "LOW"), 0):
            target_level[label] = level
        target_level.setdefault(label, level)
        verified_posts, quotes_by_post, fully_verified = _verified_support_by_post(
            idx, exp, validation, text_by_id, world_table=world_table
        )
        if not fully_verified or not verified_posts:
            unsupported.setdefault(label, []).append(idx)
            continue
        paths = _infer_support_paths(exp, verified_posts, quotes_by_post, text_by_id, world_table=world_table)
        if not paths:
            unsupported.setdefault(label, []).append(idx)
            continue
        target_paths.setdefault(label, []).extend(paths)

    targets = sorted(target_indices, key=lambda t: (-SENSITIVITY_RANK[target_level[t]], min(target_indices[t])))
    solvable = [t for t in targets if t in target_paths and t not in unsupported]
    universe = sorted({pid for t in solvable for path in target_paths[t] for pid in path}, key=lambda p: pos[p])

    def resolved_by(subset: frozenset[str]) -> frozenset[str]:
        return frozenset(t for t in solvable if all(path & subset for path in target_paths[t]))

    singles: dict[str, frozenset[str]] = {pid: resolved_by(frozenset([pid])) for pid in universe}
    candidates: list[tuple[tuple[str, ...], frozenset[str]]] = []
    for pid in universe:
        if singles[pid]:
            candidates.append(((pid,), singles[pid]))
    for a, b in combinations(universe, 2):
        eff = resolved_by(frozenset([a, b]))
        # Minimality: a 2-post set is kept only if neither single post achieves the same effect.
        if eff and eff != singles[a] and eff != singles[b]:
            candidates.append(((a, b), eff))

    best_size: dict[str, int] = {}
    for subset, eff in candidates:
        for t in eff:
            best_size[t] = min(best_size.get(t, 99), len(subset))

    def rank_key(item: tuple[tuple[str, ...], frozenset[str]]) -> tuple:
        subset, eff = item
        max_level = max(SENSITIVITY_RANK[target_level[t]] for t in eff)
        n_crit = sum(1 for t in eff if target_level[t] == "CRITICAL")
        return (-max_level, -n_crit, -len(eff), len(subset), [pos[p] for p in subset])

    candidates.sort(key=rank_key)
    # Guarantee every solvable target (that has a <=2 post cover) appears in recommendations
    # before filling remaining slots up to MAX_RECOMMENDATIONS.
    chosen: list[tuple[tuple[str, ...], frozenset[str]]] = []
    chosen_subsets: set[tuple[str, ...]] = set()
    covered_targets: set[str] = set()
    for t in targets:
        if t not in best_size or t in covered_targets:
            continue
        for item in candidates:
            subset, eff = item
            if t in eff and len(subset) == best_size[t]:
                if subset not in chosen_subsets:
                    chosen.append(item)
                    chosen_subsets.add(subset)
                covered_targets |= set(eff)
                break
    for item in candidates:
        if len(chosen) >= MAX_RECOMMENDATIONS:
            break
        if item[0] not in chosen_subsets:
            chosen.append(item)
            chosen_subsets.add(item[0])
    chosen.sort(key=rank_key)

    recommendations: list[DeletionRecommendation] = []
    for subset, eff in chosen:
        eff_sorted = [t for t in targets if t in eff]
        idxs = sorted({i for t in eff_sorted for i in target_indices[t]})
        max_level = max(eff_sorted, key=lambda t: SENSITIVITY_RANK[target_level[t]])
        recommendations.append(
            DeletionRecommendation(
                post_ids=list(subset),
                resolves_targets=eff_sorted,
                resolves_exposure_indices=idxs,
                resolves_max_sensitivity=target_level[max_level],  # type: ignore[arg-type]
                is_minimal=True,
                note=(
                    f"게시물 {len(subset)}개 비공개 시 관측된 모든 검증 지지 경로가 끊김"
                    + ("" if len(subset) == 1 else " (어느 1개만으로는 동일 효과 불가)")
                ),
            )
        )

    remaining: list[RemainingExposure] = []
    for t in targets:
        if t in unsupported:
            remaining.append(
                RemainingExposure(
                    target=t,
                    exposure_indices=target_indices[t],
                    sensitivity=target_level[t],  # type: ignore[arg-type]
                    observed_paths=len(target_paths.get(t, [])),
                    reason="원문 정확 인용 근거가 불충분하여 반사실 비공개 효과 판정 불가(수동 확인 필요)",
                )
            )
        elif t not in best_size:
            remaining.append(
                RemainingExposure(
                    target=t,
                    exposure_indices=target_indices[t],
                    sensitivity=target_level[t],  # type: ignore[arg-type]
                    observed_paths=len(target_paths[t]),
                    reason=(
                        f"관측된 독립 지지 경로 {len(target_paths[t])}개가 게시물 2개 이하 비공개로 모두 끊기지 않음 "
                        "— 잔여 노출(2개 초과 조합 필요 또는 해소 불가)"
                    ),
                )
            )

    return DeletionAdvice(
        targets=targets,
        recommendations=recommendations,
        remaining_exposures=remaining,
        scope_note=SCOPE_NOTE,
        search_space=SEARCH_SPACE_NOTE,
    )


# =====================================================================================
# Highlight spans
# =====================================================================================


def build_highlight_spans(validation: ValidationResult, posts: list[Post]) -> list[HighlightSpan]:
    """Merge overlapping/duplicate verified quote spans per post (py + UTF-16 offsets)."""
    text_by_id = {p.post_id: p.text for p in posts}
    order = {p.post_id: i for i, p in enumerate(posts)}
    per_post: dict[str, list[tuple[int, int, set[int]]]] = {}
    for idx, spans in enumerate(validation.quote_spans):
        for s in spans:
            if not s.strictly_verified or s.post_id not in text_by_id:
                continue
            text = text_by_id[s.post_id]
            assert s.py_start is not None and s.py_end is not None
            if not 0 <= s.py_start < s.py_end <= len(text):
                continue
            per_post.setdefault(s.post_id, []).append((s.py_start, s.py_end, {idx}))

    out: list[HighlightSpan] = []
    for pid in sorted(per_post, key=lambda p: order[p]):
        text = text_by_id[pid]
        intervals = sorted(per_post[pid], key=lambda x: (x[0], x[1]))
        merged: list[list] = []
        for start, end, idxs in intervals:
            if merged and start < merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
                merged[-1][2] |= idxs
            else:
                merged.append([start, end, set(idxs)])
        for start, end, idxs in merged:
            out.append(
                HighlightSpan(
                    post_id=pid,
                    py_start=start,
                    py_end=end,
                    utf16_start=py_index_to_utf16(text, start),
                    utf16_end=py_index_to_utf16(text, end),
                    exposure_indices=sorted(idxs),
                    text=text[start:end],
                )
            )
    return out


# =====================================================================================
# View
# =====================================================================================


def build_defensive_view(
    report: FinalAuditReport,
    validation: ValidationResult,
    posts: list[Post],
    *,
    world_table: dict[str, Any] | None = None,
) -> DefensiveAuditView:
    before = report_fingerprint(report)
    risk_items = build_risk_items(report, validation)
    highlights = build_highlight_spans(validation, posts)
    advice = compute_deletion_advice(report, validation, posts, world_table=world_table)
    after = report_fingerprint(report)
    assert before == after, "policy layer must never mutate the raw report"
    counts = {level: sum(1 for r in risk_items if r.sensitivity == level) for level in SENSITIVITY_RANK}
    counts["total"] = len(risk_items)
    counts["unverified"] = sum(1 for r in risk_items if not r.evidence_verified)
    counts["suppressed"] = len(report.suppressed_non_leaks)
    return DefensiveAuditView(
        risk_items=risk_items,
        highlight_spans=highlights,
        deletion_advice=advice,
        suppressed_non_leaks=[s.model_copy(deep=True) for s in report.suppressed_non_leaks],
        counts=counts,
        report_fingerprint=before,
    )
