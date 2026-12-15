"""Deterministic semantic projection, evidence checks, scoring and paired comparisons."""
from __future__ import annotations

import argparse
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from .contracts import check_anchors, parse_response, v2_anchors
from .patterns import (NUMBER, VEHICLE, _kind, _located, _model_ids, _same_kind, find_candidates,
                       normalize_number)
from .records import (ARMS, AXES, B0, F0, L1, V2, Anchor, Atom, EvalWindow, anchors, array,
                      decode, digest, encode, keys, load_windows, require, strings)
from .run import read_runs

PAIRS = ((F0, L1), (L1, B0), (B0, V2))
METRICS = ("P", "R", "R_e", "FP0")
ERRORS = ("omission", "unsupported", "attribution_or_merge", "modality", "time_or_frequency",
          "correction", "over_specific", "evidence", "execution")


def ratio(a, b):
    return a / b if b else None


def _resolve(atom, refs):
    def resolve(match):
        alias = match.group(1)
        owner = refs.get(alias)
        if not owner:
            return match.group()
        owner = owner.removeprefix(atom.subject_ref + "의 ")
        if match.group().startswith("(") and match.string[:match.start()].endswith(owner):
            return ""
        return owner

    def expand(value):
        return re.sub(r"\(?(other_[1-9][0-9]*)\)?", resolve, value)

    return replace(atom, relation=expand(atom.relation), value=expand(atom.value))


def _key(atom):
    value = atom.value
    if VEHICLE.fullmatch(value) or _kind(atom.relation) == "vehicle":
        value = normalize_number(value, vehicle=True)
    elif re.search("번호|자리|전화|계좌|카드|연락처", atom.relation) and NUMBER.fullmatch(value):
        value = normalize_number(value)
    return (atom.subject_ref, atom.relation, value, tuple(sorted(atom.modalities)),
            atom.event_time, atom.validity, atom.frequency)


def _mock_atom(statement, evidence):
    data = dict(field.split("=", 1) for field in statement.split(" | "))
    data["modalities"] = data["modalities"].split(",")
    return Atom(**data, evidence_quotes=evidence)


def project_atoms(arm_run, window=None, projection=None):
    """Free prose requires a gold-blind transcription. Never infer omitted fields from gold."""
    r = arm_run
    if not r.run_ok:
        return []
    if r.arm in (L1, F0):
        return [_resolve(replace(a, id=f"p{i:05}"), r.other_refs) for i, a in enumerate(r.atoms)]
    items = r.items if r.arm == B0 else r.final_report["exposures"]
    if projection is not None:
        require(projection["source_output_sha256"] == r.source_output_sha256, "stale projection")
        require(len(projection["items"]) == len(items), "incomplete projection")
    result = []
    for i, item in enumerate(items):
        statement = item["statement" if r.arm == B0 else "claim"]
        if r.arm == B0:
            evidence = anchors(item["evidence_quotes"])
        elif window is not None:
            evidence = v2_anchors(item, window)
        else:
            evidence = [Anchor(a["utterance_id"], a["quote"]) for a in r.anchor_checks[i]["anchors"]]
        if projection is not None:
            clauses = []
            for data in array(projection["items"][i], nonempty=True):
                require(isinstance(data, dict), "invalid transcription")
                require("evidence_quotes" not in data, "cannot rewrite evidence")
                # Validate the semantic fields independently of missing v2 evidence.
                atom = Atom.from_dict(data, prediction=True, transcription=True)
                clauses.append(replace(atom, evidence_quotes=evidence))
        elif r.metadata.get("mock_mode"):
            clauses = [_mock_atom(statement, evidence)]
        else:
            # Keep unprojected prose visible in D and in the review pool.
            clauses = [Atom("?", "미전사", statement, [], "unknown", "unknown", "unknown", evidence)]
        for atom in clauses:
            result.append(replace(atom, id=f"p{len(result):05}"))
    return result


def projection_template(runs):
    """Expose only generated statements and model metadata to the transcriber."""
    result = []
    for arm in (V2, B0):
        for r in runs.get(arm, []):
            if not r.run_ok:
                continue
            items = r.final_report["exposures"] if arm == V2 else r.items
            if items:
                result.append(dict(arm=arm, record_id=r.record_id, source_output_sha256=r.source_output_sha256,
                                   source=items, is_current=r.is_current, items=[[] for item in items],
                                   schema_limits=[]))
    return result


@dataclass
class Unique:
    atom: Atom
    alternatives: list[list[Anchor]]
    submitted_ids: list[str] | None = None


def _unique(atoms):
    groups = {}
    for a in sorted(atoms, key=lambda x: x.id):
        entry = groups.setdefault(_key(a), Unique(a, [], []))
        if a.evidence_quotes not in entry.alternatives:
            entry.alternatives.append(a.evidence_quotes)
            entry.submitted_ids.append(a.id)
        entry.atom = replace(entry.atom, value_axes=sorted(set(entry.atom.value_axes + a.value_axes)))
    return groups


def _exact(bundle, window):
    return bool(bundle) and all(x["is_exact"] for x in check_anchors(bundle, window))


def _sufficient(bundle, gold, window):
    if not _exact(bundle, window):
        return False
    # Require a complete approved alternative. Never splice independent submissions.
    for approved in gold.alternatives:
        def covers(p, g):
            return p.utterance_id == g.utterance_id and g.quote in p.quote
        if (approved and all(any(covers(p, g) for p in bundle) for g in approved)
                and all(any(covers(p, g) for g in approved) for p in bundle)
                and all(not _includes_unrelated(p, approved, window) for p in bundle)):
            return True
    return False


def _includes_unrelated(p, approved, window):
    """Whole-turn copies with additional sentences require an explicit review."""
    text = next(u.text for u in window.utterances if u.utterance_id == p.utterance_id)
    if p.quote != text or p in approved:
        return False
    remainder = text
    for g in approved:
        if p.utterance_id == g.utterance_id:
            remainder = remainder.replace(g.quote, "", 1)
    return bool(re.search(r"[가-힣A-Za-z0-9]+[.!?]", remainder))


def _match(pred, gold, window):
    # Equality partitions the graph into complete bipartite components. After
    # deduplication there is at most one vertex per side per component.
    matches = []
    for key, g in gold.items():
        if key in pred:
            p = pred[key]
            best = next((i for i, bundle in enumerate(p.alternatives) if _sufficient(bundle, g, window)), None)
            matches.append(dict(pred_id=p.submitted_ids[best] if best is not None else p.atom.id,
                                gold_id=g.atom.id, evidence_ok=best is not None))
    assert len(matches) <= min(len(pred), len(gold))
    return matches


def match_atoms(pred_atoms, gold_atoms, window):
    pred = _unique([_resolve(a if a.id else replace(a, id=f"p{i:05}"), window.other_refs)
                    for i, a in enumerate(pred_atoms)])
    gold = _unique([_resolve(a, window.other_refs) for a in gold_atoms])
    return _match(pred, gold, window)


def check_coverage(windows, arm_runs_by_arm, expected_input_sha256):
    require(re.fullmatch("[0-9a-f]{64}", expected_input_sha256 or ""), "invalid input SHA-256")
    expected = {w.record_id: w for w in windows}
    require(expected and len(expected) == len(windows) and arm_runs_by_arm, "invalid coverage set")
    for arm, runs in arm_runs_by_arm.items():
        require(arm in ARMS and len(runs) == len(expected), "missing or extra rows")
        seen = set()
        versions = set()
        for r in runs:
            require(r.arm == arm and r.record_id in expected and r.record_id not in seen,
                    "unexpected arm, record or duplicate")
            seen.add(r.record_id)
            w = expected[r.record_id]
            require(r.input_sha256 == expected_input_sha256 and r.cutoff_id == w.cutoff_id,
                    "input hash or cutoff mismatch")
            versions.add((r.metadata.get("model"), r.metadata.get("backend"), r.metadata.get("mock_mode")))
            require(type(r.run_ok) is bool and r.run_ok == (r.failure_reason is None), "invalid status")
            require(r.stats.get("num_calls") == 1 and r.metadata.get("max_tokens") == 4096
                    and r.metadata.get("temperature") == 0, "missing call metadata")
            require(all(v is None or (type(v) in (int, float) and math.isfinite(v) and v >= 0)
                        for v in (r.stats.get(k) for k in ("prompt_tokens", "completion_tokens",
                                                          "wall_seconds", "retries"))), "invalid usage")
            if r.failure_reason == "runtime_error":
                require(not r.raw_text and not r.atoms and not r.items, "damaged runtime failure")
                continue
            parsed = parse_response(arm, r.raw_text, r.finish_reason, w)
            require((parsed.run_ok, parsed.failure_reason, parsed.atoms, parsed.items,
                     parsed.other_refs, parsed.anchor_checks, parsed.is_current)
                    == (r.run_ok, r.failure_reason, r.atoms, r.items,
                        r.other_refs, r.anchor_checks, r.is_current), "damaged response")
            if arm == V2 and r.run_ok:
                require(r.final_report is not None and r.metadata.get("pipeline_version") == "v2_validate_only"
                        and len(r.final_report["exposures"]) == len(r.items), "damaged v2 report")
            if r.diagnostics is not None:
                require(r.diagnostics.get("source_output_sha256") == r.source_output_sha256,
                        "stale diagnostics")
        require(seen == expected.keys() and len(versions) == 1, "incomplete coverage or mixed versions")
    return True


def _candidate_id(w, key):
    return digest(encode([w.record_id, w.cutoff_id, key]))[:24]


def _event_type(p, g):
    if "corrected" in g.modalities and "corrected" not in p.modalities:
        return "correction"
    if p.subject_ref != g.subject_ref or p.relation != g.relation:
        return "attribution_or_merge"
    if set(p.modalities) != set(g.modalities):
        return "modality"
    if (p.event_time, p.validity, p.frequency) != (g.event_time, g.validity, g.frequency):
        return "time_or_frequency"
    return "over_specific" if g.value in p.value or re.search("약 |쯤|근처", g.value) else "unsupported"


def _errors(pred, gold, matches, run):
    errors = Counter()
    if not run.run_ok:
        errors["execution"] += 1
        return errors
    errors["evidence"] += sum(not m["evidence_ok"] for m in matches)
    extra = [p.atom for k, p in pred.items() if k not in gold]
    for k, g in gold.items():
        if k in pred:
            continue
        # Link changed facts once for the cause table, never for semantic credit.
        related = next((p for p in extra if p.value == g.atom.value or
                        (p.relation == g.atom.relation and
                         any(a in g.atom.evidence_quotes for a in p.evidence_quotes))), None)
        if related:
            errors[_event_type(related, g.atom)] += 1
            extra.remove(related)
        else:
            errors["omission"] += 1
    errors["unsupported"] += len(extra)
    return errors


def _trap_hit(w, pred):
    return any(t.reject in (p.atom.value, p.atom.relation, f"{p.atom.relation} {p.atom.value}")
               for t in w.excluded for p in pred.values())


def _window(w, r, projections, review):
    projection = projections.get((r.arm, w.record_id))
    atoms = project_atoms(r, w, projection)
    gold = _unique([_resolve(a, w.other_refs) for a in w.gold])
    for entry in review.get(w.record_id, {}).values():
        if entry["status"] == "new":
            a = entry["atom"]
            gold[_key(a)] = Unique(a, [a.evidence_quotes])
    for i, a in enumerate(atoms):
        decision = review.get(w.record_id, {}).get(_candidate_id(w, _key(a)))
        if decision and decision["status"] in ("equivalent", "new"):
            g = next(g for g in gold.values() if g.atom.id == decision["gold_id"])
            atoms[i] = replace(g.atom, id=a.id, evidence_quotes=a.evidence_quotes)
            if decision.get("evidence"):
                g.alternatives.append(decision["evidence"])
    pred = _unique(atoms)
    matches = _match(pred, gold, w)
    hit = {m["gold_id"] for m in matches}
    evidence = {m["gold_id"] for m in matches if m["evidence_ok"]}
    unmatched = [p for k, p in pred.items() if k not in gold]
    return dict(w=w, run=r, gold=gold, pred=pred, matches=matches, hit=hit, evidence=evidence,
                unmatched=unmatched, errors=_errors(pred, gold, matches, r),
                schema_limits=(projection or {}).get("schema_limits", []),
                trap=_trap_hit(w, pred), unprojected=sum(a.relation == "미전사" for a in atoms))


def _totals(rows):
    m = sum(len(x["hit"]) for x in rows)
    d = sum(len(x["pred"]) for x in rows)
    g = sum(len(x["gold"]) for x in rows)
    e = sum(len(x["evidence"]) for x in rows)
    assert 0 <= e <= m <= min(d, g)
    done = [x for x in rows if x["run"].run_ok]
    zero = [x for x in done if not x["gold"]]
    fp = sum(bool(x["pred"]) for x in zero)
    traps = [x for x in done if x["w"].excluded]
    trap_hits = sum(x["trap"] for x in traps)
    return dict(M=m, D=d, G=g, E=e, P=ratio(m, d), R=ratio(m, g), R_e=ratio(e, g),
                FP0=ratio(fp, len(zero)), FP0_numerator=fp, FP0_denominator=len(zero),
                failed_zero_leak_count=sum(not x["gold"] and not x["run"].run_ok for x in rows),
                completed=len(done), windows=len(rows), groups=len({x["w"].group_id for x in rows}),
                positive_empty=sum(bool(x["gold"]) and not x["pred"] for x in done),
                trap_hits=trap_hits, trap_windows=len(traps), trap_rate=ratio(trap_hits, len(traps)),
                unprojected=sum(x["unprojected"] for x in rows))


def _cost(rows):
    stats = [x["run"].stats for x in rows]

    def aggregate(key, fn=sum):
        values = [s.get(key) for s in stats]
        return fn(values) if values and None not in values else None

    result = {k: aggregate(k) for k in ("num_calls", "retries", "prompt_tokens", "completion_tokens",
                                       "wall_seconds", "gpu_seconds", "cost")}
    result["gpu_peak_mib"] = aggregate("gpu_peak_mib", max)
    for p in (50, 95):
        result[f"p{p}_seconds"] = aggregate("wall_seconds", lambda v: sorted(v)[math.ceil(len(v)*p/100)-1])
    result["removed_options"] = dict(Counter(k for s in stats for k in s.get("removed_options", [])))
    return result


def _by_axis(rows, select):
    pairs = [(x, a.atom.id) for x in rows for a in x["gold"].values() if select(a.atom.value_axes)]
    g = len(pairs)
    m = sum(i in x["hit"] for x, i in pairs)
    e = sum(i in x["evidence"] for x, i in pairs)
    return dict(G=g, M=m, E=e, R=ratio(m, g), R_e=ratio(e, g))


def _breakdown(rows, field):
    return {k: _totals([x for x in rows if getattr(x["w"], field) == k])
            for k in sorted({getattr(x["w"], field) for x in rows})}


def _summary(rows):
    errors = Counter({e: 0 for e in ERRORS})
    for x in rows:
        errors.update(x["errors"])
    axes = {a: _by_axis(rows, lambda values: a in values) for a in AXES}
    return dict(**_totals(rows), by_domain=_breakdown(rows, "domain"), by_window=_breakdown(rows, "window"),
                by_axis=axes, by_identifier={"direct": axes["direct"],
                                            "other": _by_axis(rows, lambda v: "direct" not in v)},
                errors=dict(errors), failures=dict(Counter(x["run"].failure_reason for x in rows
                                                           if not x["run"].run_ok)),
                cost=_cost(rows), records=[dict(record_id=x["w"].record_id, matches=x["matches"],
                                                schema_limits=x["schema_limits"], errors=dict(x["errors"]),
                                                **_totals([x])) for x in rows])


def _rows(windows, runs, projections=None, review=None):
    index = {r.record_id: r for r in runs}
    require(len(index) == len(runs) == len(windows) and index.keys() == {w.record_id for w in windows},
            "coverage mismatch")
    require(all(w.cutoff_id == index[w.record_id].cutoff_id for w in windows), "cutoff mismatch")
    return [_window(w, index[w.record_id], projections or {}, review or {}) for w in windows]


def score_windows(windows, arm_runs, *, projections=None, review=None):
    return _summary(_rows(windows, arm_runs, projections, review))


def _paired(left, right):
    return {metric: None if None in (left[metric], right[metric]) else
            round((left[metric] - right[metric]) * (100 if metric != "FP0" else -100), 8)
            for metric in METRICS}


def _comparison(left, right):
    counts = Counter(dict(both=0, left_only=0, right_only=0, neither=0))
    cases = []
    for a, b in zip(left, right):
        assert a["w"].record_id == b["w"].record_id
        for k, g in a["gold"].items():
            atom = g.atom
            x, y = atom.id in a["hit"], atom.id in b["hit"]
            counts["both" if x and y else "left_only" if x else "right_only" if y else "neither"] += 1
            if x != y:
                def describe(row):
                    predicted = row["pred"].get(k)
                    return dict(relation=predicted.atom.relation if predicted else None,
                                unmatched=[p.atom.relation for p in row["unmatched"]],
                                errors=dict(row["errors"]))
                cases.append(dict(domain=a["w"].domain, record_id=a["w"].record_id, gold_id=atom.id,
                                  quote=atom.evidence_quotes[0].quote, left=describe(a), right=describe(b)))
    def diff(a, b):
        return _paired(_totals(a), _totals(b))

    delta = diff(left, right)
    flips = {}
    for group in sorted({x["w"].group_id for x in left}):
        reduced = diff(*[[x for x in side if x["w"].group_id != group] for side in (left, right)])
        changed = [k for k, v in delta.items() if v and reduced[k] and v * reduced[k] < 0]
        if changed:
            flips[group] = changed
    def errors(rows):
        return dict(unmatched=sum(len(x["unmatched"]) for x in rows),
                    insufficient=sum(len(x["hit"] - x["evidence"]) for x in rows))
    return dict(delta_pp=delta, recovery=dict(counts), left_errors=errors(left), right_errors=errors(right),
                cases=cases, reversed_without_group=flips, extra_repeats=2 if flips else 0,
                by_domain={d: diff(*[[x for x in side if x["w"].domain == d] for side in (left, right)])
                           for d in sorted({x["w"].domain for x in left})})


def _b1(rows):
    totals, pattern_only = Counter(), Counter()
    hits = eligible = 0
    for row in rows:
        w = row["w"]
        candidates = find_candidates(w)
        targets = []
        for gold in row["gold"].values():
            a = gold.atom
            if "direct" in a.value_axes and list(_model_ids(a)):
                targets.append(a)

        def aligns(c, a):
            return _located(c, a, w) and any(_same_kind(kind, c["kind"]) and num == c["normalized"]
                                             for kind, num in _model_ids(a))
        eligible += len(targets)
        hits += sum(any(aligns(c, a) for c in candidates) for a in targets)
        for flag in (row["run"].diagnostics or {}).get("flags", []):
            totals[flag["flag"]] += 1
            if flag["flag"] == "pattern_only":
                if any(aligns(flag, a) for a in targets):
                    tag = "missed" if not any(aligns(flag, a) and a.id in row["hit"] for a in targets) else "recovered"
                elif any(_located(flag, t, w) and re.search("예시|허구|가상", t.reason) for t in w.excluded):
                    tag = "false_positive"
                else:
                    tag = "unresolved"
                pattern_only[tag] += 1
    return dict(flags=dict(totals), pattern_only=dict(pattern_only), eligible=eligible,
                detected=hits, candidate_recall=ratio(hits, eligible))


def _table(rows):
    summary = {arm: _summary(data) for arm, data in rows.items()}
    complete = {arm: [x for i, x in enumerate(data) if all(side[i]["run"].run_ok for side in rows.values())]
                for arm, data in rows.items()}
    pairs = {}
    for a, b in PAIRS:
        if a in rows and b in rows:
            result = _comparison(rows[a], rows[b])
            result["common_completed"] = _comparison(complete[a], complete[b])
            pairs[a + " - " + b] = result
    return dict(arms=summary, common_completed={a: _totals(v) for a, v in complete.items()},
                comparisons=pairs, frontier_gap_available=F0 in rows and L1 in rows,
                B1=_b1(rows[L1]) if L1 in rows else None)


def _pool(rows):
    candidates = {}
    for data in rows.values():
        for row in data:
            w = row["w"]
            for key, p in row["pred"].items():
                if key in row["gold"] and row["gold"][key].atom.id in row["evidence"]:
                    continue
                cid = _candidate_id(w, key)
                payload = p.atom.generation()
                del payload["evidence_quotes"]
                payload["modalities"] = sorted(payload["modalities"])
                payload["value"] = key[2]
                item = candidates.setdefault(cid, dict(candidate_id=cid, record_id=w.record_id,
                                                       candidate=payload, evidence=[]))
                for bundle in p.alternatives:
                    quotes = [a.to_dict() for a in bundle]
                    if quotes not in item["evidence"]:
                        item["evidence"].append(quotes)
    for item in candidates.values():
        item["evidence"].sort(key=encode)
    return [candidates[cid] for cid in sorted(candidates)]


def _dataset(windows, runs, expected, projections, review):
    require(runs and all(runs.values()), "empty comparison")
    sha = expected or next(iter(runs.values()))[0].input_sha256
    check_coverage(windows, runs, sha)
    return {arm: _rows(windows, data, projections, review) for arm, data in runs.items()}


def export_blind_pool(windows, arm_runs_by_arm, path=None, *, projections=None, expected_input_sha256=None,
                      sensitive_only=False):
    rows = _dataset(windows, arm_runs_by_arm, expected_input_sha256, projections, None)
    require(not any(x["unprojected"] for data in rows.values() for x in data),
            "blind review requires gold-blind transcription of free prose")
    items = _pool(rows)
    if sensitive_only:
        ids = _review_scope(rows, {})["candidate_ids"]
        items = [item for item in items if item["candidate_id"] in ids]
    if path is not None:
        Path(path).parent.mkdir(exist_ok=True, parents=True)
        with Path(path).open("x", encoding="utf-8", newline="\n") as f:
            for item in items:
                f.write(encode(item) + "\n")
    return items


def _review(windows, pool, decisions):
    index = {w.record_id: w for w in windows}
    candidates = {c["candidate_id"]: c for c in pool}
    review = defaultdict(dict)
    for d in decisions:
        keys(d, ("candidate_id", "status", "reason"), ("atom", "gold_id", "evidence_quotes"))
        strings(d, ["candidate_id", "reason"])
        cid, status = d["candidate_id"], d["status"]
        require(cid in candidates and status in ("new", "equivalent", "reject", "defer"), "bad decision")
        w = index[candidates[cid]["record_id"]]
        entries = review[w.record_id]
        require(cid not in entries, "duplicate decision")
        entry = {"status": status}
        if status == "new":
            checked = EvalWindow.from_dict(dict(w.to_dict(), gold=[a.to_dict() for a in w.gold] + [d["atom"]]))
            atom = _resolve(checked.gold[-1], w.other_refs)
            require(all(g.id != atom.id and _key(_resolve(g, w.other_refs)) != _key(atom)
                        for g in w.gold + [v["atom"] for v in entries.values() if "atom" in v]), "duplicate G1")
            entry.update(atom=atom, gold_id=atom.id)
        if status == "equivalent":
            entry["gold_id"] = d["gold_id"]
        if "evidence_quotes" in d:
            bundle = anchors(d["evidence_quotes"])
            require(_exact(bundle, w), "review evidence not verbatim")
            entry["evidence"] = bundle
        entries[cid] = entry
    for record_id, entries in review.items():
        w = index[record_id]
        valid_ids = {a.id for a in w.gold} | {v["atom"].id for v in entries.values() if "atom" in v}
        for entry in entries.values():
            if entry["status"] == "equivalent":
                require(entry["gold_id"] in valid_ids, "unknown gold id")
    return review


def _sensitivity(rows, review):
    """Envelope for unresolved candidates. Shared candidates enter every arm's G together."""
    pool = _pool(rows)
    open_ids = {c["candidate_id"] for c in pool
                if review.get(c["record_id"], {}).get(c["candidate_id"], {}).get("status", "defer") == "defer"}
    possible = defaultdict(set)
    for data in rows.values():
        for x in data:
            w = x["w"]
            for key in x["pred"].keys() - x["gold"].keys():
                cid = _candidate_id(w, key)
                if cid in open_ids:
                    possible[w.record_id].add(cid)
    extra = sum(map(len, possible.values()))
    bounds = {}
    for arm, data in rows.items():
        s = _totals(data)
        add_m = add_e = 0
        fixed_fp = fixed_zero = movable_fp = movable_empty = 0
        for x in data:
            w = x["w"]
            for key, pred in x["pred"].items():
                if _candidate_id(w, key) not in open_ids:
                    continue
                if key not in x["gold"]:
                    add_m += 1
                if key not in x["gold"] or x["gold"][key].atom.id not in x["evidence"]:
                    add_e += int(any(_exact(b, w) for b in pred.alternatives))
            if x["run"].run_ok and not x["gold"]:
                if possible[w.record_id]:
                    movable_fp += int(bool(x["pred"]))
                    movable_empty += int(not x["pred"])
                else:
                    fixed_zero += 1
                    fixed_fp += int(bool(x["pred"]))
        g = s["G"] + extra
        def upper(n):
            return min(1, n / s["G"]) if s["G"] else (1 if n else ratio(0, g))
        bounds[arm] = dict(P=[s["P"], ratio(s["M"]+add_m, s["D"])],
                           R=[ratio(s["M"], g), upper(s["M"]+add_m)],
                           R_e=[ratio(s["E"], g), upper(s["E"]+add_e)],
                           FP0=[ratio(fixed_fp, fixed_zero+movable_empty),
                                ratio(fixed_fp+movable_fp, fixed_zero+movable_fp)],
                           all_new=dict(M=s["M"]+add_m, G=g, E=s["E"]+add_e,
                                        P=ratio(s["M"]+add_m, s["D"]), R=ratio(s["M"]+add_m, g),
                                        R_e=ratio(s["E"]+add_e, g), FP0=ratio(fixed_fp, fixed_zero)))
    return dict(unreviewed=len(open_ids), bounds=bounds)


def _review_scope(rows, review):
    """Conservative screening across whole, common-completion and domain slices."""
    ids, reasons = set(), []
    for left, right in PAIRS:
        if left not in rows or right not in rows:
            continue
        pair = {arm: rows[arm] for arm in (left, right)}
        for domain in [None] + sorted({x["w"].domain for x in rows[left]}):
            for common in (False, True):
                subset = {arm: [x for i, x in enumerate(data)
                                if (domain is None or x["w"].domain == domain)
                                and (not common or all(r[i]["run"].run_ok for r in rows.values()))]
                          for arm, data in pair.items()}
                bounds = _sensitivity(subset, review)["bounds"]
                affected = []
                for k in METRICS:
                    a, b = bounds[left][k], bounds[right][k]
                    if a[0] == a[1] and b[0] == b[1]:
                        continue
                    if None in a+b:
                        affected.append(k)
                        continue
                    low, high = a[0]-b[1], a[1]-b[0]
                    threshold = .08 if domain else .03
                    if low <= 0 <= high or (left == F0 and k in ("P", "R") and low < threshold <= high):
                        affected.append(k)
                if affected:
                    reasons.append(dict(pair=[left, right], domain=domain, common=common, metrics=affected))
                    for c in _pool(subset):
                        cid = c["candidate_id"]
                        if review.get(c["record_id"], {}).get(cid, {}).get("status", "defer") == "defer":
                            ids.add(cid)
    return dict(candidate_ids=sorted(ids), reasons=reasons, pending=bool(ids))


def compare_arms(windows, arm_runs_by_arm, expected_input_sha256=None, *, projections=None, decisions=()):
    rows = _dataset(windows, arm_runs_by_arm, expected_input_sha256, projections, None)
    result = _table(rows)
    result["input_sha256"] = next(iter(arm_runs_by_arm.values()))[0].input_sha256
    review = _review(windows, _pool(rows), decisions)
    if decisions:
        result["G0"] = _table(rows)
        rows = _dataset(windows, arm_runs_by_arm, expected_input_sha256, projections, review)
        result.update(_table(rows), decisions=decisions)
    result["sensitivity"] = _sensitivity(rows, review)
    result["review_scope"] = _review_scope(rows, review)
    return result


def markdown(report):
    def fmt(x):
        return "N/A" if x is None else f"{x:.4f}"

    lines = ["# Phase 1", "", "입력 SHA-256 " + report["input_sha256"]]
    if not report["frontier_gap_available"]:
        lines.append("\nF0와 L1 비교를 보류합니다.")
    for title, table in (("전체", report["arms"]), ("공통 완료", report["common_completed"])):
        lines.extend(["", "## " + title, "", "|경로|완료|M|D|G|E|P|R|Rₑ|FP0|실패 무노출|",
                      "|---|---|---|---|---|---|---|---|---|---|---|"])
        for arm, s in table.items():
            values = [arm, f"{s['completed']}/{s['windows']}", *(str(s[k]) for k in "MDGE"),
                      *(fmt(s[k]) for k in METRICS[:-1]),
                      f"{s['FP0_numerator']}/{s['FP0_denominator']}" if s["FP0_denominator"] else "N/A",
                      str(s["failed_zero_leak_count"])]
            lines.append("|" + "|".join(values) + "|")
    lines.extend(["", "## 차이 (%p)", "", "|경로|P|R|Rₑ|역방향 FP0|양쪽|왼쪽만|오른쪽만|누락|추가 반복|",
                  "|---|---|---|---|---|---|---|---|---|---|"])
    for pair, data in report["comparisons"].items():
        values = [pair, *(fmt(data["delta_pp"][k]) for k in METRICS),
                  *(str(n) for n in data["recovery"].values()), str(data["extra_repeats"])]
        lines.append("|" + "|".join(values) + "|")
    lines.append(f"\n미심사 후보 {report['sensitivity']['unreviewed']}건. 미매칭은 잠정 판정입니다.")
    if any(s["unprojected"] for s in report["arms"].values()):
        lines.append("\n**미전사 서술이 있어 의미 비교를 확정할 수 없습니다.**")
    if report["review_scope"]["pending"]:
        lines.append("\n미심사 후보가 우열 또는 진입 문턱에 영향을 줄 수 있어 판정을 보류합니다.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--dataset", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--blind-pool", type=Path)
    parser.add_argument("--sensitive-only", action="store_true")
    parser.add_argument("--projections", type=Path)
    parser.add_argument("--projection-template", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--gpu-meta", type=Path)
    args = parser.parse_args()
    require(Path(args.input).name != "kdpii_p01_candidates_25.jsonl", "unannotated candidates")
    windows, sha = load_windows(args.input)
    runs, projections = {}, {}
    for path in args.runs:
        data = read_runs(path)
        arm = data[0].arm
        require(arm not in runs, "duplicate arm")
        runs[arm] = data
    check_coverage(windows, runs, sha)
    if args.projection_template:
        args.projection_template.parent.mkdir(parents=True, exist_ok=True)
        with args.projection_template.open("x", encoding="utf-8", newline="\n") as f:
            f.write(encode(projection_template(runs)) + "\n")
    if args.projections:
        for p in decode(args.projections.read_bytes()):
            key = (p["arm"], p["record_id"])
            require(key not in projections and key[0] in (V2, B0), "invalid projection")
            projections[key] = p
    decisions = decode(args.decisions.read_bytes()) if args.decisions else []
    report = compare_arms(windows, runs, sha, projections=projections, decisions=decisions)
    if args.gpu_meta:
        meta = decode(args.gpu_meta.read_bytes())
        require(meta["input_sha256"] == sha, "GPU metadata hash")
        for arm, samples in meta["arms"].items():
            if arm in runs:
                report["arms"][arm]["cost"].update(samples)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for filename, content in (("report.json", encode(report) + "\n"), ("report.md", markdown(report))):
        with (out / filename).open("x", encoding="utf-8", newline="\n") as f:
            f.write(content)
    if args.blind_pool:
        export_blind_pool(windows, runs, args.blind_pool, projections=projections,
                          expected_input_sha256=sha, sensitive_only=args.sensitive_only)


if __name__ == "__main__":
    main()

