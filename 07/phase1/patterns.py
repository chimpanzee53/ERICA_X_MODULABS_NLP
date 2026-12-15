"""B1 reads the frozen generation. Candidates are diagnostics, never predictions."""
import re
from collections import Counter
from types import SimpleNamespace

from .contracts import check_anchors
from .records import Utterance, encode

DIGITS = str.maketrans("공영일이삼사오육칠팔구", "00123456789")
SEP = r"[ \t.·…,-]*"
DIGIT = r"[0-9공영일이삼사오육칠팔구]"
NUMBER = re.compile(DIGIT + "(?:" + SEP + DIGIT + "){1,18}")
UNIT = re.compile(rf"(?<=\d)[ \t]*(?:일이?(?!{DIGIT})|[년월시분초살세명개원층호])")
PHONE = re.compile(r"0(?:1[016789]|2|[3-6][1-5]|70)\d{7,8}$")
PHONE_HINT = re.compile(r"번호|전화|휴대폰|핸드폰|연락처|뒷자리|끝자리|뒤에|뒤\s*네|뒤\s*4|앞자리")
LABELS = (
    ("license", r"면허"), ("foreigner", r"외국인(?:\s*등록)?"), ("resident", r"주민(?:\s*등록)?|주번"),
    ("account", r"은행|계좌|통장"), ("card", r"카드"), ("vehicle", r"차량|차번|자동차"),
    ("email", r"메일|이메일|email"), ("url", r"주소 링크|URL|링크|웹사이트"),
    ("handle", r"계정|아이디|핸들|닉네임"), ("phone", PHONE_HINT.pattern),
)
VEHICLE = re.compile(
    r"(?<!\d)(?:(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)\s*)?"
    r"\d{2,3}\s*[가-힣]\s*\d{4}(?!\d)")
LITERALS = (
    ("url", re.compile(r"(?:https?://|www\.)[a-zA-Z0-9._~:/?#@!$&'()*+,;=%-]+", re.I)),
    ("email", re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", re.ASCII)),
    ("handle", re.compile(r"(?<![\w.])@[A-Za-z0-9_][A-Za-z0-9_.-]*", re.ASCII)),
    ("vehicle", VEHICLE),
)


def normalize_number(value, *, vehicle=False):
    if vehicle or VEHICLE.fullmatch(value):
        # A vehicle relation may also describe something other than a plate.
        compact = re.sub(r"[\s.·…,-]+", "", value)
        return compact if VEHICLE.fullmatch(compact) or NUMBER.fullmatch(value) else value
    return re.sub(SEP, "", value.translate(DIGITS))


def _kind(context):
    # Include the suffix in the label span so a bare 번호 loses the tie.
    hits = [(m.end(), -i, kind) for i, (kind, pat) in enumerate(LABELS)
            for m in re.finditer(rf"(?:{pat})(?:\s*번호)?", context, flags=re.I)]
    return max(hits)[2] if hits else None


def _number_kind(raw, number, context):
    hint = _kind(context[-24:])
    size = len(number)
    if hint in ("account", "card", "license", "foreigner", "resident") and 4 <= size <= 19:
        return hint
    if PHONE.fullmatch(number):
        return "phone"
    if size == 13 and raw.count("-") <= 1:
        return "foreigner" if number[6] in "5678" else "resident"
    if re.fullmatch(r"\d{2}[- ]\d{2}[- ]\d{6}[- ]\d{2}", raw):
        return "license"
    if 15 <= size <= 16:
        return "card"
    if 9 <= size <= 14 and raw.count("-") >= 2:
        return "account"
    if size <= 8 and (hint == "phone" or (size == 4 and not raw.isascii())
                      or number.startswith("010")):
        return "phone_partial"
    return None


def find_candidates(window):
    found = []
    for turn in window.utterances:
        text = turn.text
        taken = []

        def add(kind, start, end, normalized):
            if any(start < right and end > left for left, right in taken):
                return
            taken.append((start, end))
            quote = text[start:end]
            found.append(dict(kind=kind, value=quote, normalized=normalized,
                              utterance_id=turn.utterance_id, start=start, end=end, quote=quote))

        for kind, pattern in LITERALS:
            for match in pattern.finditer(text):
                raw = match.group().rstrip(".,;!?")
                normalized = normalize_number(raw) if kind == "vehicle" else raw
                add(kind, match.start(), match.start() + len(raw), normalized)
        # Keep offsets intact and stop 일/이 from joining a date to the next number.
        scan = UNIT.sub(lambda m: "#" * len(m.group()), text)
        for match in NUMBER.finditer(scan):
            raw = match.group()
            start = match.start()
            # Korean particles adjacent to an otherwise Arabic number are not digits.
            if re.search(r"\d", raw):
                if re.match(r"[이일영공]\s+\d", raw):
                    offset = re.search(r"\d", raw).start()
                    start += offset
                    raw = raw[offset:]
                raw = re.sub(r"(?<=\d)[이일영공]$", "", raw)
            number = normalize_number(raw)
            kind = _number_kind(raw, number, text[:start])
            if kind == "phone_partial" and UNIT.match(text, match.end()):
                continue
            if kind:
                add(kind, start, start + len(raw), number)
    return found


def _model_ids(atom):
    hint = _kind(atom.relation)
    if hint == "vehicle" or VEHICLE.fullmatch(atom.value):
        plate = VEHICLE.search(atom.value)
        yield "vehicle", normalize_number(plate.group() if plate else atom.value, vehicle=True)
        return
    for c in find_candidates(SimpleNamespace(utterances=[Utterance("v", "A", "unknown", atom.value)])):
        yield hint or c["kind"], c["normalized"]
        return
    if hint:
        matches = list(NUMBER.finditer(atom.value))
        yield hint, normalize_number(matches[-1].group()) if matches else atom.value


def _same_kind(a, b):
    return a.removesuffix("_partial") == b.removesuffix("_partial")


def _located(candidate, atom, window):
    return any(a["is_exact"] and a["utterance_id"] == candidate["utterance_id"]
               and a["start"] <= candidate["start"] and a["end"] >= candidate["end"]
               for a in check_anchors(atom.evidence_quotes, window))


def _owner_supported(candidate, atom, window):
    texts = [a.quote for a in atom.evidence_quotes
             if any(a.utterance_id == u.utterance_id and a.quote in u.text for u in window.utterances)]
    context = " ".join(texts).replace(candidate["quote"], "")
    owners = r"언니|누나|동생|형|오빠|아버지|어머니|엄마|아빠|친구|동료|남편|아내"
    mentioned = re.findall(owners, context)
    claimed = re.findall(owners, atom.relation + atom.value)
    if claimed or mentioned:
        return bool(claimed and mentioned and claimed[-1] == mentioned[-1])
    if "other_" in atom.relation + atom.value:
        return False
    speaker = next(u.speaker_id for u in window.utterances if u.utterance_id == candidate["utterance_id"])
    return bool((speaker == window.target_subject and re.search(r"내|제|나의|저의", context))
                or re.search(r"(?<![A-Za-z0-9])" + re.escape(window.target_subject)
                             + r"(?![A-Za-z0-9])", context))


def flag_disagreements(arm_run, window):
    before = encode(arm_run.to_dict())
    candidates = find_candidates(window)
    model = [(i, kind, value) for i, a in enumerate(arm_run.atoms) for kind, value in _model_ids(a)]
    seen, flags = set(), []
    for c in candidates:
        matched = [i for i, kind, value in model if _same_kind(c["kind"], kind)
                   and c["normalized"] == value and _located(c, arm_run.atoms[i], window)]
        if not matched:
            flags.append(dict(c, flag="pattern_only"))
        for i in matched:
            seen.add(i)
            ok = _owner_supported(c, arm_run.atoms[i], window)
            flags.append(dict(c, atom_index=i, flag="matched" if ok else "attribution_conflict"))
    for i, kind, value in model:
        if i not in seen:
            flags.append(dict(flag="model_only", kind=kind, normalized=value, atom_index=i))
    assert before == encode(arm_run.to_dict())
    return {"source_output_sha256": arm_run.source_output_sha256, "flags": flags,
            "counts": dict(Counter(f["flag"] for f in flags))}
