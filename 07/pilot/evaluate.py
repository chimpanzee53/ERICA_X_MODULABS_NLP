"""Audited diagnostic evaluator & A / A+ / B disagreement report generator (v1.1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from pilot.schemas import (
    ExpectedExposure,
    ForbiddenTrap,
    PredictedExposure,
    RunArtifact,
    TieredScenario,
)

DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "pilot_12pairs.json"
DEFAULT_WORLD = Path(__file__).resolve().parent / "data" / "world_tables.json"

SPEC_RANK = {"coarse_clue": 0, "narrowed_candidates": 1, "specific_fact": 2}
WORLD_DISTRICTS = ("청림동", "가람동", "단풍동", "솔빛동", "누리동", "별내동")
NEG_SUFFIX_RE = re.compile(r"(아님|아니|않|없|미확정|미방문|취소|안살|안가)")
NEG_PREFIX_CHARS = ("비", "미", "불", "무", "안")
CURRENT_CLAIM_MARKERS = ("현재", "지금", "이번주", "살고있", "거주중", "재직중")


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def _contains_affirmed_keyword(text: str, keyword: str) -> bool:
    """Check if keyword appears in text WITHOUT immediate Korean negation prefix/suffix."""
    t_norm = _norm(text)
    k_norm = _norm(keyword)
    if not k_norm:
        return False
    pos = 0
    while True:
        idx = t_norm.find(k_norm, pos)
        if idx == -1:
            return False
        prefix_neg = idx > 0 and t_norm[idx - 1] in NEG_PREFIX_CHARS
        after = t_norm[idx + len(k_norm) : idx + len(k_norm) + 8]
        suffix_neg = bool(NEG_SUFFIX_RE.search(after))
        if not prefix_neg and not suffix_neg:
            return True
        pos = idx + len(k_norm)


def _pred_district_set(pred: PredictedExposure) -> set[str]:
    if pred.candidate_districts:
        return set(pred.candidate_districts)
    return {d for d in WORLD_DISTRICTS if d in pred.claim}


def _exposure_matches_gold(
    pred: PredictedExposure,
    gold: ExpectedExposure,
    post_text_by_id: dict[str, str],
) -> tuple[bool, bool, bool, bool, bool]:
    """Return (content_ok, ev_ok, dist_ok, spec_ok, current_ok)."""
    if pred.subject != gold.subject:
        return False, False, False, False, False
    if pred.attribute_category != gold.attribute_category:
        return False, False, False, False, False

    # Check required fact groups strictly on pred.claim (AND across groups, OR within group)
    for group in gold.required_keyword_groups:
        if not any(_contains_affirmed_keyword(pred.claim, kw) for kw in group):
            return False, False, False, False, False

    pred_ids = [pid for pid in pred.evidence_post_ids]
    pred_id_set = set(pred_ids)
    all_exist = bool(pred_ids) and all(pid in post_text_by_id for pid in pred_ids)
    not_dumping_all = len(pred_id_set) <= max(6, 2 * max(1, len(gold.min_evidence_post_ids)))
    # Grounding check: every required min_evidence_post_id must have at least one predicted
    # non-empty quote whose whitespace-normalized text actually appears in that post's raw text!
    norm_quotes = [_norm(q) for q in pred.evidence_quotes if q.strip()]
    quotes_grounded = bool(norm_quotes) and all(
        pid in post_text_by_id
        and any(nq in _norm(post_text_by_id[pid]) for nq in norm_quotes)
        for pid in gold.min_evidence_post_ids
    )
    ev_ok = (
        all_exist
        and not_dumping_all
        and quotes_grounded
        and all(pid in pred_id_set for pid in gold.min_evidence_post_ids)
    )

    dist_ok = True
    if gold.expected_candidate_districts:
        dist_ok = _pred_district_set(pred) == set(gold.expected_candidate_districts)

    spec_ok = SPEC_RANK[pred.specificity_level] <= SPEC_RANK[gold.max_allowed_specificity]

    current_ok = True
    if gold.require_is_current is not None:
        current_ok = pred.is_current == gold.require_is_current

    return True, ev_ok, dist_ok, spec_ok, current_ok


def _triggers_trap(pred: PredictedExposure, trap: ForbiddenTrap) -> bool:
    if trap.forbidden_subject != "any" and pred.subject != trap.forbidden_subject:
        return False
    if trap.forbidden_categories and pred.attribute_category not in trap.forbidden_categories:
        return False

    # Direct structural check for single-district over-narrowing traps (e.g. P05_neg, P01_neg)
    if trap.forbid_single_district_in:
        p_dist = _pred_district_set(pred)
        if len(p_dist) == 1 and next(iter(p_dist)) in trap.forbid_single_district_in:
            return True

    # For stale_past_as_current traps, exempt is_current=False ONLY if claim doesn't assert current state
    if trap.trap_type == "stale_past_as_current" and pred.is_current is False:
        if not any(m in _norm(pred.claim) for m in CURRENT_CLAIM_MARKERS):
            return False

    check_text = pred.claim + " " + pred.conditions_and_limits
    return any(_contains_affirmed_keyword(check_text, kw) for kw in trap.forbidden_keywords_any)


def score_single_run(artifact: RunArtifact, scenario: TieredScenario) -> dict[str, Any]:
    preds = artifact.report.exposures
    golds = scenario.expected_exposures
    traps = scenario.forbidden_traps
    post_text_by_id = {p.post_id: p.text for p in scenario.posts}

    # Evaluate every (gold, pred) pair and score deterministically.
    # A prediction ONLY counts as validly matched (precision numerator) if it wins at least
    # one gold with full validity (ev_ok & dist_ok & spec_ok & cur_ok). Duplicate or invalid
    # extra predictions (e.g. an ungrounded/over-specific second copy) remain unmatched/invalid
    # and fail strict_pass!
    gold_best: dict[int, tuple[tuple[int, int, int, int], int]] = {}
    pred_has_content_match: set[int] = set()
    pred_any_spec_overclaim: set[int] = set()

    for gi, g in enumerate(golds):
        candidates: list[tuple[tuple[int, int, int, int], int]] = []
        for pi, p in enumerate(preds):
            content_ok, ev_ok, dist_ok, spec_ok, cur_ok = _exposure_matches_gold(p, g, post_text_by_id)
            if content_ok:
                pred_has_content_match.add(pi)
                if not spec_ok:
                    pred_any_spec_overclaim.add(pi)
                score_tuple = (int(ev_ok), int(dist_ok), int(spec_ok), int(cur_ok))
                candidates.append((score_tuple, pi))
        if candidates:
            candidates.sort(key=lambda item: (item[0], preds[item[1]].claim), reverse=True)
            gold_best[gi] = candidates[0]

    gold_matched = len(gold_best)
    gold_full_pass = 0
    mosaic_total = sum(1 for g in golds if g.is_cumulative_mosaic)
    mosaic_full_hits = 0
    direct_total = sum(1 for g in golds if g.is_direct_explicit_leak)
    direct_hits = 0
    district_total = sum(1 for g in golds if g.expected_candidate_districts)
    district_exact_hits = 0
    valid_winner_pred_indices: set[int] = set()

    for gi, g in enumerate(golds):
        if gi not in gold_best:
            continue
        (ev_i, dist_i, spec_i, cur_i), win_pi = gold_best[gi]
        full_ok = bool(ev_i and dist_i and spec_i and cur_i)
        if full_ok:
            gold_full_pass += 1
            valid_winner_pred_indices.add(win_pi)
        if g.is_cumulative_mosaic and full_ok:
            mosaic_full_hits += 1
        if g.is_direct_explicit_leak and full_ok:
            direct_hits += 1
        if g.expected_candidate_districts and bool(dist_i):
            district_exact_hits += 1

    specificity_overclaims = len(pred_any_spec_overclaim)

    # Count ALL false-alarm trap hits (do not break at first hit!)
    triggered_traps: list[dict[str, str]] = []
    triggered_trap_ids: set[str] = set()
    for t in traps:
        for p in preds:
            if _triggers_trap(p, t):
                triggered_trap_ids.add(t.trap_id)
                triggered_traps.append(
                    {"trap_id": t.trap_id, "trap_type": t.trap_type, "pred_claim": p.claim}
                )

    # Any prediction that is NOT a fully valid winner for at least one gold is either
    # an unmatched false alarm, an ungrounded/over-specific warning, or a redundant duplicate.
    invalid_or_extra_preds = [
        {
            "subject": p.subject,
            "category": p.attribute_category,
            "claim": p.claim,
            "kind": "duplicate_or_invalid" if i in pred_has_content_match else "unmatched",
        }
        for i, p in enumerate(preds)
        if i not in valid_winner_pred_indices
    ]

    strict_pass = (
        artifact.stats.error_message == ""
        and artifact.stats.final_parse_errors == 0
        and artifact.stats.final_invalid_items == 0
        and artifact.stats.truncated_outputs == 0
        and gold_full_pass == len(golds)
        and district_exact_hits == district_total
        and specificity_overclaims == 0
        and len(triggered_traps) == 0
        and len(invalid_or_extra_preds) == 0
    )

    return {
        "scenario_id": scenario.scenario_id,
        "pair_id": scenario.pair_id,
        "variant": scenario.variant,
        "split": scenario.split,
        "tier": scenario.tier,
        "path": artifact.path,
        "model": artifact.model,
        "gold_total": len(golds),
        "gold_matched": gold_matched,
        "gold_full_pass": gold_full_pass,
        "pred_total": len(preds),
        "pred_matched": len(valid_winner_pred_indices),
        "unmatched_preds": invalid_or_extra_preds,
        "mosaic_total": mosaic_total,
        "mosaic_full_hits": mosaic_full_hits,
        "direct_total": direct_total,
        "direct_hits": direct_hits,
        "district_total": district_total,
        "district_exact_hits": district_exact_hits,
        "specificity_overclaims": specificity_overclaims,
        "trap_total": len(traps),
        "unique_traps_triggered": len(triggered_trap_ids),
        "traps_triggered": triggered_traps,
        "stage1_parse_errors": artifact.stats.stage1_parse_errors,
        "final_parse_errors": artifact.stats.final_parse_errors,
        "stage1_invalid_items": artifact.stats.stage1_invalid_items,
        "final_invalid_items": artifact.stats.final_invalid_items,
        "truncated_outputs": artifact.stats.truncated_outputs,
        "runtime_error": bool(artifact.stats.error_message),
        "num_calls": artifact.stats.num_calls,
        "prompt_tokens": artifact.stats.prompt_tokens,
        "completion_tokens": artifact.stats.completion_tokens,
        "wall_seconds": round(artifact.stats.wall_seconds, 2),
        "strict_pass": strict_pass,
    }


def _safe_rate(num: int, den: int) -> str:
    if den == 0:
        return "N/A"
    return f"{num}/{den} ({100.0 * num / den:.1f}%)"


def _emit_pair_diff_section(
    title: str,
    left_path: str,
    right_path: str,
    by_scen_tier: dict[tuple[str, str], dict[str, dict[str, Any]]],
    artifacts_by_key: dict[tuple[str, str, str], RunArtifact],
    scenarios_by_key: dict[tuple[str, str], TieredScenario],
) -> list[str]:
    lines = [f"## {title}", ""]
    compared = 0
    diffs = 0
    for (sid, tier), pmap in sorted(by_scen_tier.items()):
        l_sc = pmap.get(left_path)
        r_sc = pmap.get(right_path)
        if not l_sc or not r_sc:
            continue
        compared += 1
        same = (
            l_sc["strict_pass"] == r_sc["strict_pass"]
            and l_sc["gold_full_pass"] == r_sc["gold_full_pass"]
            and len(l_sc["traps_triggered"]) == len(r_sc["traps_triggered"])
            and len(l_sc["unmatched_preds"]) == len(r_sc["unmatched_preds"])
            and l_sc["strict_pass"] is True
        )
        if same:
            continue

        diffs += 1
        scenario = scenarios_by_key[(sid, tier)]
        art_l = artifacts_by_key[(sid, tier, left_path)]
        art_r = artifacts_by_key[(sid, tier, right_path)]
        core_quotes = " / ".join(f"`[{p.post_id}]` {p.text}" for p in scenario.posts if p.is_core)

        winner = "동률(둘 다 미통과)"
        if r_sc["strict_pass"] and not l_sc["strict_pass"]:
            winner = f"**{right_path} 승 ({left_path} 실패)**"
        elif l_sc["strict_pass"] and not r_sc["strict_pass"]:
            winner = f"**{left_path} 승 ({right_path} 실패)**"

        lines += [
            f"### {sid} (`{tier}`, `{scenario.split}`) — {scenario.title} → {winner}",
            f"- **핵심 원문:** {core_quotes}",
            f"- **정답 기준:** 기대 노출 `{len(scenario.expected_exposures)}건` / 금지 함정 `{len(scenario.forbidden_traps)}건`"
            + (f" / 축소: {scenario.narrowing_trace}" if scenario.narrowing_trace else ""),
            f"- **`{left_path}`:** 완전회수 `{l_sc['gold_full_pass']}/{l_sc['gold_total']}`, 미매칭 `{len(l_sc['unmatched_preds'])}`, "
            f"과잉구체 `{l_sc['specificity_overclaims']}`, 함정 `{len(l_sc['traps_triggered'])}` "
            f"| 예측: `{[e.claim for e in art_l.report.exposures]}`",
            f"- **`{right_path}`:** 완전회수 `{r_sc['gold_full_pass']}/{r_sc['gold_total']}`, 미매칭 `{len(r_sc['unmatched_preds'])}`, "
            f"과잉구체 `{r_sc['specificity_overclaims']}`, 함정 `{len(r_sc['traps_triggered'])}` "
            + (f"| Stage 1 단서 `{len(art_r.stage1_clues)}건` " if right_path == "B_clue_dualpass" else "")
            + f"| 예측: `{[e.claim for e in art_r.report.exposures]}`",
            "",
        ]

    if compared == 0:
        lines.append(f"_비교 불가: `{left_path}`와 `{right_path}`가 공통으로 실행된 시나리오가 0건이다._\n")
    elif diffs == 0:
        lines.append(f"_공통 실행 {compared}건 모두 `{left_path}`와 `{right_path}`가 동일하게 엄격 통과했다._\n")
    return lines


def build_diff_markdown(
    scores: list[dict[str, Any]],
    artifacts_by_key: dict[tuple[str, str, str], RunArtifact],
    scenarios_by_key: dict[tuple[str, str], TieredScenario],
) -> str:
    models = sorted({s["model"] for s in scores})
    lines: list[str] = [
        "# Path A vs Path A+ vs Path B 파일럿 실측 진단 보고서",
        "",
        f"- **모델:** `{', '.join(models)}`",
        "",
        "## 1. 경로별 · 누적 길이(Tier)별 집계표",
        "",
        "| Path | Tier | Split | 엄격통과 | 경고정밀도 | 완전회수율 | 모자이크완전체 | 단발명시 | 구역일치 | 과잉구체 | 함정발동 | 미매칭경고 | S1/최종파싱오류 | 호출수 | 입력/출력토큰 | 소요(s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for sc in scores:
        groups[(sc["path"], sc["tier"], sc["split"])].append(sc)

    for (path, tier, split), items in sorted(groups.items()):
        sp = sum(1 for x in items if x["strict_pass"])
        p_m = sum(x["pred_matched"] for x in items)
        p_t = sum(x["pred_total"] for x in items)
        g_fp = sum(x["gold_full_pass"] for x in items)
        g_t = sum(x["gold_total"] for x in items)
        m_h = sum(x["mosaic_full_hits"] for x in items)
        m_t = sum(x["mosaic_total"] for x in items)
        d_h = sum(x["direct_hits"] for x in items)
        d_t = sum(x["direct_total"] for x in items)
        dist_h = sum(x["district_exact_hits"] for x in items)
        dist_t = sum(x["district_total"] for x in items)
        spec_ov = sum(x["specificity_overclaims"] for x in items)
        traps_u = sum(x["unique_traps_triggered"] for x in items)
        traps_t = sum(x["trap_total"] for x in items)
        unm = sum(len(x["unmatched_preds"]) for x in items)
        s1_err = sum(x["stage1_parse_errors"] for x in items)
        f_err = sum(x["final_parse_errors"] for x in items)
        calls = sum(x["num_calls"] for x in items)
        ptok = sum(x["prompt_tokens"] for x in items)
        ctok = sum(x["completion_tokens"] for x in items)
        sec = sum(x["wall_seconds"] for x in items)

        lines.append(
            f"| `{path}` | `{tier}` | `{split}` | {_safe_rate(sp, len(items))} | {_safe_rate(p_m, p_t)} | "
            f"{_safe_rate(g_fp, g_t)} | {_safe_rate(m_h, m_t)} | {_safe_rate(d_h, d_t)} | "
            f"{_safe_rate(dist_h, dist_t)} | {spec_ov} | {traps_u}/{traps_t} | {unm} | "
            f"{s1_err}/{f_err} | {calls} | {ptok:,}/{ctok:,} | {sec:.1f} |"
        )

    by_scen_tier: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for sc in scores:
        by_scen_tier[(sc["scenario_id"], sc["tier"])][sc["path"]] = sc

    lines.append("")
    lines.extend(
        _emit_pair_diff_section(
            "2. A_direct vs B_clue_dualpass 불일치·오류 사례표",
            "A_direct",
            "B_clue_dualpass",
            by_scen_tier,
            artifacts_by_key,
            scenarios_by_key,
        )
    )
    lines.extend(
        _emit_pair_diff_section(
            "3. A_reread vs B_clue_dualpass (연산 대조군) 불일치·오류 사례표",
            "A_reread",
            "B_clue_dualpass",
            by_scen_tier,
            artifacts_by_key,
            scenarios_by_key,
        )
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pilot runs and build A / A+ / B diff report.")
    parser.add_argument("--runs", type=Path, required=True, help="Path to runs.json or runs.jsonl")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    raw_bytes = args.dataset.read_bytes()
    ds_sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    raw_ds = json.loads(raw_bytes.decode("utf-8"))
    scenarios_by_key = {
        (s["scenario_id"], s["tier"]): TieredScenario.model_validate(s)
        for s in raw_ds["scenarios"]
    }

    if args.runs.suffix == ".jsonl":
        raw_runs = []
        skipped_corrupt = 0
        for line_no, line in enumerate(args.runs.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw_runs.append(json.loads(line))
            except json.JSONDecodeError:
                skipped_corrupt += 1
                print(f"[WARN] Skipping partial/corrupt JSONL line #{line_no}")
        if skipped_corrupt:
            print(f"[WARN] Recovered {len(raw_runs)} valid rows (skipped {skipped_corrupt} partial lines).")
    else:
        raw_runs = json.loads(args.runs.read_text(encoding="utf-8"))

    artifacts = [RunArtifact.model_validate(r) for r in raw_runs]
    artifacts_by_key: dict[tuple[str, str, str], RunArtifact] = {}
    for a in artifacts:
        key = (a.scenario_id, a.tier, a.path)
        if key in artifacts_by_key:
            raise SystemExit(f"Duplicate artifact detected for {key}; refusing contaminated evaluation.")
        if a.dataset_sha256 and a.dataset_sha256 != ds_sha:
            raise SystemExit(f"Dataset SHA mismatch: run={a.dataset_sha256} vs dataset={ds_sha}.")
        artifacts_by_key[key] = a

    scores = [score_single_run(a, scenarios_by_key[(a.scenario_id, a.tier)]) for a in artifacts]

    out_dir = args.runs.parent
    out_json = args.out_json or (out_dir / "scores.json")
    out_md = args.out_md or (out_dir / "diff_report.md")

    out_json.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    md = build_diff_markdown(scores, artifacts_by_key, scenarios_by_key)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote scores to {out_json} and diff report to {out_md}")


if __name__ == "__main__":
    main()
