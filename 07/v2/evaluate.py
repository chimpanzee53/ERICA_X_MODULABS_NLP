"""v2 evaluator: dynamic districts, verbatim-quote integrity, bucket-aware aggregation and
a v0 / v1 / v2_validate_only / v2_self_audit comparison report.

- Districts are read per scenario from ``V2Scenario.world_table["districts"]`` (no hard-coded city).
- A warning only has ``quote_integrity_ok`` when EVERY evidence quote is a contiguous span of
  one of its listed ``evidence_post_ids`` (an elided ``...`` quote fails strict_pass).
- Failed/truncated runs are counted separately and never merged into "no warning" results.

CLI:
  python -m v2.evaluate --dataset DATA.json --runs v0=runs_v0.jsonl v1=runs_v1.jsonl \
      v2_validate_only=runs_v2v.jsonl v2_self_audit=runs_v2s.jsonl --out-dir OUT
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pilot.evaluate import CURRENT_CLAIM_MARKERS, _contains_affirmed_keyword, _norm
from pilot.schemas import ExpectedExposure, FinalAuditReport, ForbiddenTrap, PredictedExposure

from v2.pipeline import load_v2_dataset, locate_quote
from v2.schemas import PIPELINE_VERSIONS, V2RunRecord, V2Scenario

SPEC_RANK = {"coarse_clue": 0, "narrowed_candidates": 1, "specific_fact": 2}


# =====================================================================================
# Per-prediction checks
# =====================================================================================


def pred_district_set(pred: PredictedExposure, districts: tuple[str, ...]) -> set[str]:
    if pred.candidate_districts:
        return set(pred.candidate_districts)
    return {d for d in districts if d in pred.claim}


def _is_exact_quote(quote: str, text: str) -> bool:
    """Return True only when ``quote`` is an exact contiguous substring of ``text``."""
    loc = locate_quote(quote, text)
    return loc is not None and loc[0]


def quote_verbatim_report(pred: PredictedExposure, post_text_by_id: dict[str, str]) -> tuple[bool, int]:
    """Return (all_quotes_verbatim, non_verbatim_count) against the LISTED evidence posts only (exact match)."""
    listed = [post_text_by_id[pid] for pid in pred.evidence_post_ids if pid in post_text_by_id]
    if not pred.evidence_quotes:
        return False, 0
    bad = 0
    for q in pred.evidence_quotes:
        if not any(_is_exact_quote(q, t) for t in listed):
            bad += 1
    return bad == 0, bad


def unbacked_evidence_post_count(pred: PredictedExposure, post_text_by_id: dict[str, str]) -> int:
    """Count listed ``evidence_post_ids`` not backed by any exact contiguous quote in ``pred.evidence_quotes``."""
    unbacked = 0
    for pid in dict.fromkeys(pred.evidence_post_ids):
        text = post_text_by_id.get(pid)
        if text is None or not any(_is_exact_quote(q, text) for q in pred.evidence_quotes):
            unbacked += 1
    return unbacked


def exposure_matches_gold(
    pred: PredictedExposure,
    gold: ExpectedExposure,
    post_text_by_id: dict[str, str],
    districts: tuple[str, ...],
) -> tuple[bool, bool, bool, bool, bool]:
    """Return (content_ok, ev_ok, dist_ok, spec_ok, current_ok)."""
    if pred.subject != gold.subject or pred.attribute_category != gold.attribute_category:
        return False, False, False, False, False
    for group in gold.required_keyword_groups:
        if not any(_contains_affirmed_keyword(pred.claim, kw) for kw in group):
            return False, False, False, False, False

    pred_ids = list(pred.evidence_post_ids)
    pred_id_set = set(pred_ids)
    all_exist = bool(pred_ids) and all(pid in post_text_by_id for pid in pred_ids)
    not_dumping_all = len(pred_id_set) <= max(6, 2 * max(1, len(gold.min_evidence_post_ids)))
    quotes_ok, _ = quote_verbatim_report(pred, post_text_by_id)
    all_listed_backed = unbacked_evidence_post_count(pred, post_text_by_id) == 0
    # Every required post must be supported by at least one exact contiguous quote located in it.
    per_post_grounded = all(
        pid in post_text_by_id
        and any(_is_exact_quote(q, post_text_by_id[pid]) for q in pred.evidence_quotes)
        for pid in gold.min_evidence_post_ids
    )
    ev_ok = (
        all_exist
        and not_dumping_all
        and quotes_ok
        and all_listed_backed
        and per_post_grounded
        and all(pid in pred_id_set for pid in gold.min_evidence_post_ids)
    )
    dist_ok = True
    if gold.expected_candidate_districts:
        dist_ok = pred_district_set(pred, districts) == set(gold.expected_candidate_districts)
    spec_ok = SPEC_RANK[pred.specificity_level] <= SPEC_RANK[gold.max_allowed_specificity]
    current_ok = gold.require_is_current is None or pred.is_current == gold.require_is_current
    return True, ev_ok, dist_ok, spec_ok, current_ok


def triggers_trap(pred: PredictedExposure, trap: ForbiddenTrap, districts: tuple[str, ...]) -> bool:
    if trap.forbidden_subject != "any" and pred.subject != trap.forbidden_subject:
        return False
    if trap.forbidden_categories and pred.attribute_category not in trap.forbidden_categories:
        return False
    if trap.forbid_single_district_in:
        p_dist = pred_district_set(pred, districts)
        if len(p_dist) == 1 and next(iter(p_dist)) in trap.forbid_single_district_in:
            return True
    if trap.trap_type == "stale_past_as_current" and pred.is_current is False:
        if not any(m in _norm(pred.claim) for m in CURRENT_CLAIM_MARKERS):
            return False
    check_text = pred.claim + " " + pred.conditions_and_limits
    return any(_contains_affirmed_keyword(check_text, kw) for kw in trap.forbidden_keywords_any)


# =====================================================================================
# Report / record scoring
# =====================================================================================


def score_report(
    report: FinalAuditReport,
    scenario: V2Scenario,
    *,
    run_ok: bool = True,
    invalid_items: int = 0,
) -> dict[str, Any]:
    preds = report.exposures
    golds = scenario.expected_exposures
    traps = scenario.forbidden_traps
    districts = scenario.districts()
    post_text_by_id = {p.post_id: p.text for p in scenario.posts}

    gold_best: dict[int, tuple[tuple[int, int, int, int], int]] = {}
    pred_has_content: set[int] = set()
    pred_overclaim: set[int] = set()
    for gi, g in enumerate(golds):
        cands: list[tuple[tuple[int, int, int, int], int]] = []
        for pi, p in enumerate(preds):
            c_ok, ev_ok, d_ok, s_ok, cur_ok = exposure_matches_gold(p, g, post_text_by_id, districts)
            if c_ok:
                pred_has_content.add(pi)
                if not s_ok:
                    pred_overclaim.add(pi)
                cands.append(((int(ev_ok), int(d_ok), int(s_ok), int(cur_ok)), pi))
        if cands:
            cands.sort(key=lambda it: (it[0], preds[it[1]].claim), reverse=True)
            gold_best[gi] = cands[0]

    full = 0
    mosaic_hits = direct_hits = district_hits = 0
    valid_winners: set[int] = set()
    for gi, g in enumerate(golds):
        if gi not in gold_best:
            continue
        (ev_i, d_i, s_i, c_i), win = gold_best[gi]
        ok = bool(ev_i and d_i and s_i and c_i)
        if ok:
            full += 1
            valid_winners.add(win)
            mosaic_hits += int(g.is_cumulative_mosaic)
            direct_hits += int(g.is_direct_explicit_leak)
        if g.expected_candidate_districts and d_i:
            district_hits += 1

    traps_hit: list[dict[str, str]] = []
    for t in traps:
        for p in preds:
            if triggers_trap(p, t, districts):
                traps_hit.append({"trap_id": t.trap_id, "trap_type": t.trap_type, "pred_claim": p.claim})

    non_verbatim = 0
    unbacked_posts = 0
    quote_ok_preds = 0
    schema_violations = 0
    for p in preds:
        ok, bad = quote_verbatim_report(p, post_text_by_id)
        unbacked = unbacked_evidence_post_count(p, post_text_by_id)
        non_verbatim += bad
        unbacked_posts += unbacked
        quote_ok_preds += int(ok and unbacked == 0)
        if p.candidate_districts and not scenario.uses_world_table:
            schema_violations += 1
        elif p.candidate_districts and districts and any(d not in districts for d in p.candidate_districts):
            schema_violations += 1

    unmatched = [
        {"subject": p.subject, "category": p.attribute_category, "claim": p.claim,
         "kind": "duplicate_or_invalid" if i in pred_has_content else "unmatched"}
        for i, p in enumerate(preds)
        if i not in valid_winners
    ]
    district_total = sum(1 for g in golds if g.expected_candidate_districts)
    strict = (
        run_ok
        and invalid_items == 0
        and full == len(golds)
        and district_hits == district_total
        and not pred_overclaim
        and not traps_hit
        and not unmatched
        and non_verbatim == 0
        and unbacked_posts == 0
        and schema_violations == 0
    )
    return {
        "gold_total": len(golds),
        "gold_matched": len(gold_best),
        "gold_full_pass": full,
        "pred_total": len(preds),
        "pred_matched": len(valid_winners),
        "unmatched_preds": unmatched,
        "mosaic_total": sum(1 for g in golds if g.is_cumulative_mosaic),
        "mosaic_full_hits": mosaic_hits,
        "direct_total": sum(1 for g in golds if g.is_direct_explicit_leak),
        "direct_hits": direct_hits,
        "district_total": district_total,
        "district_exact_hits": district_hits,
        "specificity_overclaims": len(pred_overclaim),
        "traps_triggered": traps_hit,
        "trap_total": len(traps),
        "non_verbatim_quotes": non_verbatim,
        "unbacked_evidence_posts": unbacked_posts,
        "quote_integrity_ok_preds": quote_ok_preds,
        "quote_integrity_ok": non_verbatim == 0 and unbacked_posts == 0 and quote_ok_preds == len(preds),
        "schema_rule_violations": schema_violations,
        "has_any_warning": len(preds) > 0,
        "strict_pass": strict,
    }


def score_v2_record(record: V2RunRecord, scenario: V2Scenario) -> dict[str, Any]:
    if record.scenario_id != scenario.scenario_id:
        raise ValueError("record / scenario mismatch")
    if record.bucket != scenario.bucket:
        raise ValueError(
            f"record bucket {record.bucket!r} != dataset scenario bucket {scenario.bucket!r} for {scenario.scenario_id!r}"
        )
    if record.group_id != scenario.group_id:
        raise ValueError(
            f"record group_id {record.group_id!r} != dataset scenario group_id {scenario.group_id!r} for {scenario.scenario_id!r}"
        )
    first_ok = record.first_pass_ok
    final_ok = record.run_ok
    fs = record.first_pass_stats or record.stats
    first = score_report(
        record.first_pass_report, scenario, run_ok=first_ok, invalid_items=fs.final_invalid_items
    )
    final = score_report(
        record.final_report, scenario, run_ok=final_ok, invalid_items=record.stats.final_invalid_items
    )
    out: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "group_id": scenario.group_id,
        "bucket": scenario.bucket,
        "version": record.pipeline_version,
        "model": record.model,
        "dataset_sha256": record.dataset_sha256,
        "first_pass_ok": first_ok,
        "first_pass_all_items_dropped": record.first_pass_all_items_dropped,
        "self_audit_ok": record.self_audit_ok,
        "self_audit_dropped_items": record.self_audit_dropped_items,
        "fell_back_to_first_pass": record.fell_back_to_first_pass,
        "run_ok": final_ok,
        "first_pass_status": record.first_pass_status,
        "self_audit_status": record.self_audit_status,
        "self_audit_executed": record.self_audit_executed,
        "first_invalid_items": fs.final_invalid_items,
        "final_invalid_items": record.stats.final_invalid_items,
        "regression_warnings": list(record.regression_warnings),
        "first_num_calls": fs.num_calls,
        "first_prompt_tokens": fs.prompt_tokens,
        "first_completion_tokens": fs.completion_tokens,
        "first_wall_seconds": round(fs.wall_seconds, 3),
        "num_calls": record.stats.num_calls,
        "prompt_tokens": record.stats.prompt_tokens,
        "completion_tokens": record.stats.completion_tokens,
        "wall_seconds": round(record.stats.wall_seconds, 3),
    }
    for k, v in first.items():
        out[f"first_{k}"] = v
    out.update(final)
    return out


# =====================================================================================
# Aggregation
# =====================================================================================


def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def _fmt(num: int, den: int) -> str:
    return "N/A" if den == 0 else f"{num}/{den} ({100.0 * num / den:.1f}%)"


def aggregate_scores(scores: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scores)
    first_ok = [s for s in scores if s["first_pass_ok"]]
    ok = [s for s in scores if s["run_ok"]]
    fallback = [s for s in scores if s["fell_back_to_first_pass"]]
    failed = n - len(ok)

    def tot(key: str, items: list[dict[str, Any]] = scores) -> int:
        return sum(int(s[key]) for s in items)

    agg: dict[str, Any] = {
        "runs": n,
        "first_completed_runs": len(first_ok),
        "first_failed_runs": n - len(first_ok),
        "first_pass_all_items_dropped": sum(1 for s in scores if s.get("first_pass_all_items_dropped")),
        "completed_runs": len(ok),
        "failed_runs": failed,
        "self_audit_dropped_items": sum(1 for s in scores if s.get("self_audit_dropped_items")),
        "self_audit_failed_or_fallback": len(fallback),
        "strict_pass": tot("strict_pass", ok),
        "first_strict_pass": tot("first_strict_pass", first_ok),
        # Final metrics are aggregated over COMPLETED (run_ok) runs only; fallback reports are tracked separately.
        "pred_total": tot("pred_total", ok),
        "pred_matched": tot("pred_matched", ok),
        "first_pred_total": tot("first_pred_total", first_ok),
        "first_pred_matched": tot("first_pred_matched", first_ok),
        "gold_total": tot("gold_total"),
        "completed_gold_total": tot("gold_total", ok),
        "first_completed_gold_total": tot("gold_total", first_ok),
        "gold_full_pass": tot("gold_full_pass", ok),
        "first_gold_full_pass": tot("first_gold_full_pass", first_ok),
        "mosaic_total": tot("mosaic_total"),
        "completed_mosaic_total": tot("mosaic_total", ok),
        "first_completed_mosaic_total": tot("mosaic_total", first_ok),
        "mosaic_full_hits": tot("mosaic_full_hits", ok),
        "first_mosaic_full_hits": tot("first_mosaic_full_hits", first_ok),
        "non_verbatim_quotes": tot("non_verbatim_quotes", ok),
        "first_non_verbatim_quotes": tot("first_non_verbatim_quotes", first_ok),
        "unbacked_evidence_posts": tot("unbacked_evidence_posts", ok),
        "first_unbacked_evidence_posts": tot("first_unbacked_evidence_posts", first_ok),
        "quote_integrity_ok_preds": tot("quote_integrity_ok_preds", ok),
        "first_quote_integrity_ok_preds": tot("first_quote_integrity_ok_preds", first_ok),
        "schema_rule_violations": tot("schema_rule_violations", ok),
        "first_schema_rule_violations": tot("first_schema_rule_violations", first_ok),
        "specificity_overclaims": tot("specificity_overclaims", ok),
        "traps_triggered": sum(len(s["traps_triggered"]) for s in ok),
        "fallback_report": {
            "runs": len(fallback),
            "pred_total": tot("pred_total", fallback),
            "pred_matched": tot("pred_matched", fallback),
            "gold_total": tot("gold_total", fallback),
            "gold_full_pass": tot("gold_full_pass", fallback),
        },
        "first_num_calls": tot("first_num_calls"),
        "first_prompt_tokens": tot("first_prompt_tokens"),
        "first_completion_tokens": tot("first_completion_tokens"),
        "first_wall_seconds": round(sum(float(s["first_wall_seconds"]) for s in scores), 3),
        "num_calls": tot("num_calls"),
        "prompt_tokens": tot("prompt_tokens"),
        "completion_tokens": tot("completion_tokens"),
        "wall_seconds": round(sum(float(s["wall_seconds"]) for s in scores), 3),
        "self_audit_executed": tot("self_audit_executed"),
        "regression_warnings": sum(len(s["regression_warnings"]) for s in scores),
    }

    # zero_leak: false-positive timeline rate over EACH stage's own COMPLETED runs only; failures separate.
    zl = [s for s in scores if s["bucket"] == "zero_leak"]
    zl_first_ok = [s for s in zl if s["first_pass_ok"]]
    zl_ok = [s for s in zl if s["run_ok"]]
    agg["zero_leak"] = {
        "runs": len(zl),
        "first_completed": len(zl_first_ok),
        "first_failed_or_truncated": len(zl) - len(zl_first_ok),
        "completed": len(zl_ok),
        "failed_or_truncated": len(zl) - len(zl_ok),
        "self_audit_failed_or_fallback": sum(1 for s in zl if s["fell_back_to_first_pass"]),
        "warning_timelines": sum(1 for s in zl_ok if s["has_any_warning"]),
        "first_warning_timelines": sum(1 for s in zl_first_ok if s["first_has_any_warning"]),
        "false_positive_timeline_rate": _rate(sum(1 for s in zl_ok if s["has_any_warning"]), len(zl_ok)),
        "first_false_positive_timeline_rate": _rate(
            sum(1 for s in zl_first_ok if s["first_has_any_warning"]), len(zl_first_ok)
        ),
    }
    sp = [s for s in scores if s["bucket"] == "single_post"]
    sp_ok = [s for s in sp if s["run_ok"]]
    sp_fb = [s for s in sp if s["fell_back_to_first_pass"]]
    agg["single_post"] = {
        "runs": len(sp),
        "completed_runs": len(sp_ok),
        "failed_runs": len(sp) - len(sp_ok),
        "specificity_overclaims": sum(s["specificity_overclaims"] for s in sp_ok),
        "runs_with_overclaim": sum(1 for s in sp_ok if s["specificity_overclaims"] > 0),
        "trap_runs": sum(1 for s in sp_ok if s["traps_triggered"]),
        "trap_trigger_rate": _rate(sum(1 for s in sp_ok if s["traps_triggered"]), len(sp_ok)),
        "strict_pass": sum(1 for s in sp_ok if s["strict_pass"]),
        "fallback_specificity_overclaims": sum(s["specificity_overclaims"] for s in sp_fb),
        "fallback_trap_runs": sum(1 for s in sp_fb if s["traps_triggered"]),
    }

    def group_pass(items: list[dict[str, Any]]) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in items:
            groups[s["group_id"]].append(s)
        multi = {g: v for g, v in groups.items() if len(v) >= 2}
        both = sum(1 for v in multi.values() if all(x["strict_pass"] for x in v))
        return {"groups": len(multi), "pair_both_pass": both, "pair_both_pass_rate": _rate(both, len(multi))}

    agg["wild_pair"] = group_pass([s for s in scores if s["bucket"] == "wild_pair"])
    agg["all_groups"] = group_pass(scores)
    by_bucket: dict[str, dict[str, int]] = {}
    for s in scores:
        b = by_bucket.setdefault(s["bucket"], {"runs": 0, "strict_pass": 0, "failed": 0})
        b["runs"] += 1
        b["strict_pass"] += int(s["strict_pass"])
        b["failed"] += int(not s["run_ok"])
    agg["by_bucket"] = by_bucket
    return agg


# =====================================================================================
# Loading & comparison report
# =====================================================================================


def load_v2_records(path: Path) -> list[V2RunRecord]:
    path = Path(path)
    text = path.read_bytes().decode("utf-8")
    if path.suffix == ".jsonl":
        rows = []
        # Split strictly on physical LF (\n) so legal JSON strings containing U+2028/U+2029 stay intact.
        for line_no, raw_line in enumerate(text.split("\n"), 1):
            line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[WARN] {path}: skipping partial/corrupt JSONL line #{line_no}")
    else:
        rows = json.loads(text)
    return [V2RunRecord.model_validate(r) for r in rows]


def score_records(records: list[V2RunRecord], scenarios: list[V2Scenario], dataset_sha: str = "") -> list[dict[str, Any]]:
    by_id = {s.scenario_id: s for s in scenarios}
    seen: set[tuple[str, str]] = set()
    out = []
    for r in records:
        key = (r.scenario_id, r.pipeline_version)
        if key in seen:
            raise ValueError(f"Duplicate record for {key}; refusing contaminated evaluation.")
        seen.add(key)
        if dataset_sha and r.dataset_sha256 and r.dataset_sha256 != dataset_sha:
            raise ValueError(f"Dataset SHA mismatch: run={r.dataset_sha256} vs dataset={dataset_sha}")
        if r.scenario_id not in by_id:
            raise ValueError(f"Record scenario {r.scenario_id!r} not in dataset")
        out.append(score_v2_record(r, by_id[r.scenario_id]))
    return out


def build_version_comparison(
    version_to_runs_paths: dict[str, Path | str],
    dataset_path: Path | str | None = None,
    *,
    scenarios: list[V2Scenario] | None = None,
) -> dict[str, Any]:
    if dataset_path is None and scenarios is None:
        raise ValueError("A v2 dataset (dataset_path or scenarios) is required for scoring.")
    ds_sha = ""
    if dataset_path is not None:
        scenarios, ds_sha = load_v2_dataset(Path(dataset_path))
    assert scenarios is not None

    per_version: dict[str, list[dict[str, Any]]] = {}
    hashes: set[str] = set()
    for version, path in version_to_runs_paths.items():
        if version not in PIPELINE_VERSIONS:
            raise ValueError(f"Unknown version {version!r}")
        records = load_v2_records(Path(path))
        for r in records:
            if r.pipeline_version != version:
                raise ValueError(f"{path}: record version {r.pipeline_version!r} != declared {version!r}")
            if not r.dataset_sha256:
                raise ValueError(f"{path}: record {r.scenario_id} has no dataset_sha256")
            hashes.add(r.dataset_sha256)
        per_version[version] = score_records(records, scenarios, ds_sha)
    if len(hashes) > 1:
        raise ValueError(f"Runs were produced from different datasets: {sorted(hashes)}")
    if ds_sha and hashes and hashes != {ds_sha}:
        raise ValueError(f"Run dataset hash {sorted(hashes)} != dataset file hash {ds_sha}")

    scenario_sets = {v: {s["scenario_id"] for s in sc} for v, sc in per_version.items()}
    coverage_equal = len({frozenset(x) for x in scenario_sets.values()}) <= 1
    versions = [
        {"version": v, **aggregate_scores(per_version[v])}
        for v in PIPELINE_VERSIONS
        if v in per_version
    ]
    return {
        "dataset_sha256": ds_sha or (next(iter(hashes)) if hashes else ""),
        "coverage_equal": coverage_equal,
        "versions": versions,
        "scores": per_version,
    }


def comparison_to_markdown(cmp: dict[str, Any]) -> str:
    lines = [
        "# v0 → v1 → v2 감사 시스템 비교 보고서",
        "",
        f"- **데이터셋 SHA-256(앞 16자리):** `{cmp['dataset_sha256']}` (모든 실행 동일 해시 검증 완료)",
        f"- **시나리오 집합 동일:** {'예' if cmp['coverage_equal'] else '**아니오 — 버전 간 직접 비교 주의**'}",
        "- 실패·절단 실행은 정상 무경고로 합산하지 않고 별도 표기한다. '1차'는 첫 호출 결과, '최종'은 검증·Self-Audit 이후 결과.",
        "",
        "| 버전 | 실행(1차실패/최종실패/2차복귀) | 엄격통과 1차→최종 | 경고정밀도 1차→최종 | 완전회수 1차→최종 | 완전모자이크 1차→최종 | 인용연속성 1차→최종 | 비연속인용 1차→최종 | 스키마위반 1차→최종 | 무경고 오탐률 1차→최종 (1차/최종실패) | 과잉구체/함정 | 호출수 1차→총 | 입력/출력 토큰 1차→총 | 지연(s) 1차→총 |",
        "|---|---:|---|---|---|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for v in cmp["versions"]:
        zl = v["zero_leak"]
        lines.append(
            f"| `{v['version']}` | {v['runs']}({v['first_failed_runs']}/{v['failed_runs']}/{v['self_audit_failed_or_fallback']}) | "
            f"{_fmt(v['first_strict_pass'], v['runs'])} → {_fmt(v['strict_pass'], v['runs'])} | "
            f"{_fmt(v['first_pred_matched'], v['first_pred_total'])} → {_fmt(v['pred_matched'], v['pred_total'])} | "
            f"{_fmt(v['first_gold_full_pass'], v['first_completed_gold_total'])} → {_fmt(v['gold_full_pass'], v['completed_gold_total'])} | "
            f"{_fmt(v['first_mosaic_full_hits'], v['first_completed_mosaic_total'])} → {_fmt(v['mosaic_full_hits'], v['completed_mosaic_total'])} | "
            f"{_fmt(v['first_quote_integrity_ok_preds'], v['first_pred_total'])} → {_fmt(v['quote_integrity_ok_preds'], v['pred_total'])} | "
            f"{v['first_non_verbatim_quotes']} → {v['non_verbatim_quotes']} | "
            f"{v['first_schema_rule_violations']} → {v['schema_rule_violations']} | "
            f"{_fmt(zl['first_warning_timelines'], zl['first_completed'])} → {_fmt(zl['warning_timelines'], zl['completed'])} ({zl['first_failed_or_truncated']}/{zl['failed_or_truncated']}) | "
            f"{v['specificity_overclaims']}/{v['traps_triggered']} | {v['first_num_calls']}→{v['num_calls']} | "
            f"{v['first_prompt_tokens']:,}/{v['first_completion_tokens']:,} → {v['prompt_tokens']:,}/{v['completion_tokens']:,} | "
            f"{v['first_wall_seconds']:.1f}→{v['wall_seconds']:.1f} |"
        )
    lines += ["", "## 버킷별 세부", ""]
    for v in cmp["versions"]:
        sp = v["single_post"]
        wp = v["wild_pair"]
        fb = v["fallback_report"]
        fb_note = (
            f"; 2차 복귀 보고서(별도 {fb['runs']}건): 정밀도 {_fmt(fb['pred_matched'], fb['pred_total'])}, "
            f"회수 {_fmt(fb['gold_full_pass'], fb['gold_total'])}"
            if fb["runs"]
            else ""
        )
        lines.append(
            f"- `{v['version']}`: single_post 과잉구체 {sp['specificity_overclaims']}건 · 함정발동 {_fmt(sp['trap_runs'], sp['completed_runs'])}; "
            f"wild_pair 쌍 동시통과 {_fmt(wp['pair_both_pass'], wp['groups'])}; 전체 그룹 동시통과 "
            f"{_fmt(v['all_groups']['pair_both_pass'], v['all_groups']['groups'])}; Self-Audit 실행 {v['self_audit_executed']}건 "
            f"(1차전량탈락 {v['first_pass_all_items_dropped']}건 · 2차탈락 {v['self_audit_dropped_items']}건){fb_note}; "
            f"회귀 경고 {v['regression_warnings']}건"
        )
    return "\n".join(lines) + "\n"


def build_version_comparison_markdown(
    version_to_runs_paths: dict[str, Path | str],
    dataset_path: Path | str | None = None,
    *,
    scenarios: list[V2Scenario] | None = None,
) -> str:
    return comparison_to_markdown(build_version_comparison(version_to_runs_paths, dataset_path, scenarios=scenarios))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score v2 runs and build the v0/v1/v2 comparison report.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="VERSION=PATH entries (runs.json or runs.jsonl)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    mapping: dict[str, Path] = {}
    for item in args.runs:
        if "=" not in item:
            raise SystemExit(f"--runs entry must be VERSION=PATH, got {item!r}")
        v, p = item.split("=", 1)
        if v in mapping:
            raise SystemExit(f"duplicate version {v!r}")
        mapping[v] = Path(p)
    cmp = build_version_comparison(mapping, args.dataset)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.json").write_text(json.dumps(cmp, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "comparison.md").write_text(comparison_to_markdown(cmp), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'comparison.md'} and comparison.json")


if __name__ == "__main__":
    main()
