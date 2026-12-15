"""Structural errors invalidate an entire call. Evidence errors remain scoreable."""
from pilot.schemas import PredictedExposure
from v2.pipeline import extract_json_payload_v2, locate_quote

from .records import (ARMS, B0, V2, Anchor, ArmRun, Atom, anchors, array, keys, require,
                      strings, validate_owner, validate_refs)


def check_anchors(anchors, window):
    texts = {u.utterance_id: u.text for u in window.utterances}
    results = []
    for anchor in anchors:
        if isinstance(anchor, dict):
            anchor = Anchor.from_dict(anchor)
        location = locate_quote(anchor.quote, texts.get(anchor.utterance_id, ""))
        exact, start, end, count = location or (False, None, None, 0)
        results.append(dict(**anchor.to_dict(), is_exact=exact, start=start, end=end, count=count))
    return results


def v2_anchors(exposure, window):
    """Do not zip the arrays. Unresolved and ambiguous IDs get no evidence credit."""
    ids = set(exposure["evidence_post_ids"])
    texts = {u.utterance_id: u.text for u in window.utterances if u.utterance_id in ids}
    result = []
    for quote in exposure["evidence_quotes"]:
        matches = [uid for uid, text in texts.items() if quote and quote in text]
        uid = matches[0] if len(matches) == 1 and ids == texts.keys() else ""
        result.append(Anchor(uid, quote))
    return result


def parse_response(arm, raw_text, finish_reason, window):
    require(arm in ARMS, "unknown arm")
    run = ArmRun(arm, window.record_id, window.cutoff_id, raw_text=raw_text,
                 finish_reason=finish_reason)
    if finish_reason == "length":
        run.failure_reason = "truncated"
        return run
    try:
        obj = extract_json_payload_v2(raw_text)
    except (TypeError, ValueError, AttributeError, RecursionError):
        run.failure_reason = "parse_error"
        return run
    try:
        name = "items" if arm == B0 else "exposures" if arm == V2 else "atoms"
        if arm == V2:
            require(isinstance(obj, dict) and name in obj, "missing exposures")
        elif arm == B0:
            keys(obj, ["items"])
        else:
            keys(obj, ("other_refs", "atoms"))
            run.other_refs = validate_refs(obj["other_refs"])
        values = array(obj[name])
    except (TypeError, ValueError):
        run.failure_reason = "invalid_structure"
        return run
    try:
        for i, item in enumerate(values):
            if arm == B0:
                keys(item, ("statement", "evidence_quotes"))
                strings(item, ["statement"])
                bundle = anchors(item["evidence_quotes"])
                run.items.append(item)
            elif arm == V2:
                exposure = PredictedExposure.model_validate(item, strict=True).model_dump()
                strings(exposure, ["claim"])
                run.is_current.append({"explicit": "is_current" in item, "value": item.get("is_current")})
                bundle = v2_anchors(exposure, window)
                run.items.append(exposure)
            else:
                atom = Atom.from_dict(item, prediction=True)
                validate_owner(atom, window.target_subject, run.other_refs)
                run.atoms.append(atom)
                bundle = atom.evidence_quotes
            run.anchor_checks.append({"index": i, "anchors": check_anchors(bundle, window)})
    except (TypeError, ValueError, KeyError, RecursionError):
        run.failure_reason = "invalid_item"
        return run
    run.run_ok = True
    return run
