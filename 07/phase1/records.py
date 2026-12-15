"""Phase 1 wire formats. No inference data is read from the gold labels."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from v2.schemas import Post, V2Scenario

V2, B0, L1, F0 = ARMS = (
    "v2_baseline", "B0_clean_direct", "L1_adapted_open", "F0_frontier_ref"
)
DOMAINS = ("call_stt", "sns_community", "just_chatting", "kdpii_dialog")
MODALITIES = ("asserted", "reported", "quoted", "recommended", "negated",
              "ironic", "planned", "corrected", "uncertain")
AXES = ("direct", "indirect", "corroboration", "additional")
VALIDITIES = ("current", "past_ended", "future_planned", "unknown")
FREQUENCIES = ("once", "repeated", "unknown")
ALIAS = re.compile(r"other_[1-9][0-9]*")
SPEAKER = re.compile(r"[A-Z][0-9]*")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def decode(text):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(text, object_pairs_hook=unique,
                      parse_constant=lambda x: require(False, "non-finite JSON number"))


def keys(obj, required, optional=()):
    require(isinstance(obj, dict), "expected object")
    require(set(required) <= obj.keys() <= set(required) | set(optional), "missing or extra fields")


def strings(obj, names):
    for name in names:
        require(isinstance(obj[name], str) and obj[name].strip(), f"invalid {name}")


def array(values, *, nonempty=False, unique=False):
    require(isinstance(values, list) and (values or not nonempty), "invalid array")
    if unique:
        require(len(set(map(encode, values))) == len(values), "duplicate array member")
    return values


def validate_refs(refs):
    require(isinstance(refs, dict) and all(ALIAS.fullmatch(k) for k in refs), "invalid other_refs")
    strings(refs, refs)
    return refs


class Wire:
    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return encode(self.to_dict())

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(decode(text))

    @classmethod
    def from_dict(cls, obj):
        names = [f.name for f in fields(cls)]
        keys(obj, names)
        strings(obj, names)
        return cls(**obj)


@dataclass
class Utterance(Wire):
    utterance_id: str
    speaker_id: str
    timestamp: str
    text: str

    def __post_init__(self):
        require(SPEAKER.fullmatch(self.speaker_id), "invalid speaker_id")


@dataclass
class Anchor(Wire):
    utterance_id: str
    quote: str


def anchors(values):
    return [Anchor.from_dict(x) for x in array(values, nonempty=True, unique=True)]


@dataclass
class Atom(Wire):
    subject_ref: str
    relation: str
    value: str
    modalities: list[str]
    event_time: str
    validity: str
    frequency: str
    evidence_quotes: list[Anchor]
    id: str = ""
    value_axes: list[str] = field(default_factory=list)

    def generation(self):
        return {k: v for k, v in self.to_dict().items() if k not in ("id", "value_axes")}

    @classmethod
    def from_json(cls, text):
        obj = decode(text)
        if isinstance(obj, dict) and obj.get("id") == "" and obj.get("value_axes") == []:
            del obj["id"], obj["value_axes"]
            return cls.from_dict(obj, prediction=True)
        return cls.from_dict(obj)

    @classmethod
    def from_dict(cls, obj, *, prediction=False, transcription=False):
        names = {"subject_ref", "relation", "value", "event_time", "validity", "frequency"}
        keys(obj, names | {"modalities"} | (set() if transcription else {"evidence_quotes"}) |
             (set() if prediction else {"id", "value_axes"}))
        strings(obj, names)
        require(SPEAKER.fullmatch(obj["subject_ref"]) or
                (transcription and obj["subject_ref"] == "unknown"), "invalid subject_ref")
        require(obj["validity"] in VALIDITIES and obj["frequency"] in FREQUENCIES, "invalid time enum")
        for name, allowed in (("modalities", MODALITIES), ("value_axes", AXES)):
            if prediction and name == "value_axes":
                continue
            vals = array(obj[name], nonempty=not transcription, unique=True)
            require(all(v in allowed for v in vals), f"invalid {name}")
        if not prediction:
            strings(obj, ["id"])
        return cls(**dict(obj, evidence_quotes=[] if transcription else anchors(obj["evidence_quotes"])))


@dataclass
class ExcludedTrap(Wire):
    reject: str
    reason: str
    evidence_quotes: list[Anchor]

    @classmethod
    def from_dict(cls, obj):
        keys(obj, ("reject", "reason", "evidence_quotes"))
        strings(obj, ("reject", "reason"))
        return cls(obj["reject"], obj["reason"], anchors(obj["evidence_quotes"]))


@dataclass
class ZeroLeakPrefix(Wire):
    cutoff_id: str
    gold: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, obj):
        keys(obj, ("cutoff_id", "gold"))
        strings(obj, ["cutoff_id"])
        require(obj["gold"] == [], "prefix gold must be empty")
        return cls(**obj)


@dataclass
class EvalWindow(Wire):
    record_id: str
    group_id: str
    domain: str
    target_subject: str
    target_description: str
    window: str
    cutoff_id: str
    utterances: list[Utterance]
    other_refs: dict[str, str]
    gold: list[Atom]
    excluded: list[ExcludedTrap]
    source_doc_id: str | None = None
    zero_leak_prefix: ZeroLeakPrefix | None = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, obj):
        names = ("record_id", "group_id", "domain", "target_subject", "target_description",
                 "window", "cutoff_id")
        keys(obj, (*names, "utterances", "other_refs", "gold", "excluded"),
             ("source_doc_id", "zero_leak_prefix"))
        strings(obj, names)
        if "source_doc_id" in obj:
            strings(obj, ["source_doc_id"])
        require(obj["domain"] in DOMAINS and obj["window"] in ("single", "short"), "domain/window")
        refs = validate_refs(obj["other_refs"])
        turns = [Utterance.from_dict(u) for u in array(obj["utterances"], nonempty=True)]
        texts = {u.utterance_id: u.text for u in turns}
        require(len(texts) == len(turns), "duplicate utterance_id")
        require(turns[-1].utterance_id == obj["cutoff_id"], "cutoff_id must be last")
        require(obj["target_subject"] in {u.speaker_id for u in turns}, "target_subject is not a speaker")
        gold = [Atom.from_dict(a) for a in array(obj["gold"])]
        require(len({a.id for a in gold}) == len(gold), "duplicate gold id")
        for atom in gold:
            validate_owner(atom, obj["target_subject"], refs)
        excluded = [ExcludedTrap.from_dict(t) for t in array(obj["excluded"], unique=True)]
        for item in gold + excluded:
            for a in item.evidence_quotes:
                require(a.quote in texts.get(a.utterance_id, ""), "non-verbatim annotation")
        prefix = None
        if "zero_leak_prefix" in obj:
            prefix = ZeroLeakPrefix.from_dict(obj["zero_leak_prefix"])
            require(prefix.cutoff_id in texts, "unknown prefix cutoff")
        return cls(**dict(obj, utterances=turns, gold=gold, excluded=excluded, zero_leak_prefix=prefix))


def validate_owner(atom, target, refs):
    require(atom.subject_ref == target, "wrong target")
    for name in re.findall(r"other_[0-9]+", atom.relation + " " + atom.value):
        require(name in refs, "unknown other_ref")


@dataclass
class ArmRun(Wire):
    arm: str
    record_id: str
    cutoff_id: str
    input_sha256: str = ""
    raw_text: str = ""
    finish_reason: str = ""
    run_ok: bool = False
    failure_reason: str | None = None
    atoms: list[Atom] = field(default_factory=list)
    items: list[dict] = field(default_factory=list)
    other_refs: dict[str, str] = field(default_factory=dict)
    anchor_checks: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    first_pass_status: str | None = None
    final_report: dict | None = None
    is_current: list[dict] = field(default_factory=list)
    diagnostics: dict | None = None

    @property
    def source_output_sha256(self):
        return digest(self.raw_text)

    @classmethod
    def from_dict(cls, obj):
        keys(obj, [f.name for f in fields(cls)])
        strings(obj, ["arm", "record_id", "cutoff_id"])
        require(obj["arm"] in ARMS and type(obj["run_ok"]) is bool, "arm/status")
        require(all(isinstance(obj[k], str) for k in ("raw_text", "finish_reason", "input_sha256")), "text")
        reason = obj["failure_reason"]
        require(reason is None if obj["run_ok"] else isinstance(reason, str) and reason, "failure_reason")
        validate_refs(obj["other_refs"])
        for k in ("items", "anchor_checks", "is_current"):
            require(all(isinstance(x, dict) for x in array(obj[k])), k)
        for k in ("metadata", "stats"):
            require(isinstance(obj[k], dict), k)
        atoms = []
        for a in array(obj["atoms"]):
            keys(a, [f.name for f in fields(Atom)])
            for k in ("id", "value_axes"):
                require(a[k] == ("" if k == "id" else []), "annotation in output")
            atoms.append(Atom.from_dict({k: v for k, v in a.items() if k not in ("id", "value_axes")},
                                        prediction=True))
        return cls(**dict(obj, atoms=atoms))


def load_windows(path) -> tuple[list[EvalWindow], str]:
    data = Path(path).read_bytes()
    text = data.decode("utf-8-sig")
    if Path(path).suffix.lower() == ".json":
        doc = decode(text)
        rows = doc.get("examples") if isinstance(doc, dict) else doc
    else:
        rows = [decode(line) for line in text.splitlines()]
    windows = [EvalWindow.from_dict(row) for row in array(rows, nonempty=True)]
    require(len({w.record_id for w in windows}) == len(windows), "duplicate record_id")
    return windows, digest(data)


def slice_prefix(window, cutoff_id):
    for i, u in enumerate(window.utterances):
        if u.utterance_id == cutoff_id:
            return replace(window, cutoff_id=cutoff_id, utterances=[replace(t) for t in window.utterances[:i+1]],
                           gold=[], excluded=[], other_refs={}, zero_leak_prefix=None)
    raise ValueError("cutoff_id outside window")


def to_posts(window):
    require(window.utterances[-1].utterance_id == window.cutoff_id, "future utterances")
    return [Post(post_id=u.utterance_id, timestamp=u.timestamp, speaker_handle=u.speaker_id,
                 text=u.text) for u in window.utterances]


def to_v2_scenario(window):
    return V2Scenario(scenario_id=window.record_id, group_id=digest(window.group_id)[:16],
                      bucket="demo", title="대화", posts=to_posts(window), uses_world_table=False,
                      world_table=None, expected_exposures=[], forbidden_traps=[])
