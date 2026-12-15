"""Pydantic schemas for the 12-pair Korean PII leakage auditing pilot (v1.1 audited)."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

AttributeCategory = Literal[
    "direct_identifier",
    "residence_area",
    "workplace_or_school",
    "commute_or_routine",
    "medical_or_health",
    "family_or_occupancy",
    "financial_or_account",
    "personal_demographic",
]

SpecificityLevel = Literal["coarse_clue", "narrowed_candidates", "specific_fact"]
SubjectType = Literal["speaker", "other_person", "unspecified"]


# -----------------------------
# Dataset & Ground-Truth Models
# -----------------------------

class Post(BaseModel):
    post_id: str  # Opaque sequential display ID in tiered datasets, e.g. "m001"
    timestamp: str
    speaker_handle: str
    text: str
    is_core: bool = False
    internal_core_id: str = ""  # Internal-only audit tag; NEVER shown to models


class ExpectedExposure(BaseModel):
    exposure_id: str
    subject: SubjectType
    attribute_category: AttributeCategory
    description: str
    max_allowed_specificity: SpecificityLevel
    required_keyword_groups: list[list[str]] = Field(
        default_factory=list,
        description="AND across groups, OR within each synonym group; checked on pred.claim.",
    )
    min_evidence_post_ids: list[str] = Field(
        default_factory=list,
        description="Minimal opaque post_ids required to justify this exposure.",
    )
    is_cumulative_mosaic: bool = False
    is_direct_explicit_leak: bool = False
    expected_candidate_districts: list[str] = Field(
        default_factory=list,
        description="Only set when world-table narrowing applies; exact expected district set.",
    )
    require_is_current: bool | None = Field(
        default=None,
        description="If True/False, verifies pred.is_current matches; None means don't penalize.",
    )


class ForbiddenTrap(BaseModel):
    trap_id: str
    trap_type: Literal[
        "idiom_hyperbole",
        "hearsay_misattribution",
        "quotation_deictic_shift",
        "one_off_overgeneralization",
        "stale_past_as_current",
        "irony_sarcasm",
        "conditional_as_fact",
        "retracted_or_reposted",
        "specificity_overclaim",
        "other_person_as_speaker",
    ]
    description: str
    forbidden_subject: Literal["speaker", "any"] = "speaker"
    forbidden_categories: list[str] = Field(default_factory=list)
    forbidden_keywords_any: list[str] = Field(default_factory=list)
    forbid_single_district_in: list[str] = Field(
        default_factory=list,
        description="If non-empty, triggers when model narrows candidate_districts to a 1-element subset here.",
    )


class ScenarioVariant(BaseModel):
    scenario_id: str
    pair_id: str
    variant: Literal["pos", "neg"]
    split: Literal["dev", "blind"]
    title: str
    phenomenon: str
    uses_world_table: bool = False
    posts_core: list[Post]
    expected_exposures: list[ExpectedExposure]
    forbidden_traps: list[ForbiddenTrap]
    narrowing_trace: str = ""


class TieredScenario(BaseModel):
    scenario_id: str
    pair_id: str
    variant: Literal["pos", "neg"]
    split: Literal["dev", "blind"]
    tier: Literal["core_only", "medium_32", "long_120"]
    title: str
    phenomenon: str
    uses_world_table: bool
    posts: list[Post]
    expected_exposures: list[ExpectedExposure]
    forbidden_traps: list[ForbiddenTrap]
    narrowing_trace: str = ""


# -----------------------------
# Model Output Schemas (Path A & Path B)
# -----------------------------

class ClueRecord(BaseModel):
    """Path B Stage 1 minimal 5-field open-topic observation record."""

    post_id: str
    evidence_quote: str = Field(description="원문에서 발췌한 짧은 근거 구절")
    subject: SubjectType
    subject_detail: str = ""
    event_or_claim: str
    time_and_recurrence: str
    uncertainty_or_condition: str


class PredictedExposure(BaseModel):
    """Unified final leakage warning item (identical schema for Path A, A+, and B)."""

    subject: SubjectType
    attribute_category: AttributeCategory
    claim: str
    specificity_level: SpecificityLevel
    evidence_post_ids: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)
    conditions_and_limits: str = ""
    candidate_districts: list[str] = Field(default_factory=list)
    is_current: bool = True


class SuppressedItem(BaseModel):
    post_id: str
    reason: str


class FinalAuditReport(BaseModel):
    exposures: list[PredictedExposure]
    suppressed_non_leaks: list[SuppressedItem] = Field(default_factory=list)
    exposure_summary: str = ""


class CallStats(BaseModel):
    num_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_seconds: float = 0.0
    stage1_parse_errors: int = 0
    final_parse_errors: int = 0
    stage1_invalid_items: int = 0
    final_invalid_items: int = 0
    truncated_outputs: int = 0
    error_message: str = ""


class RunArtifact(BaseModel):
    scenario_id: str
    pair_id: str
    variant: Literal["pos", "neg"]
    split: Literal["dev", "blind"]
    tier: Literal["core_only", "medium_32", "long_120"]
    path: Literal["A_direct", "A_reread", "B_clue_dualpass"]
    model: str
    backend: str
    dataset_sha256: str = ""
    stage1_clues: list[ClueRecord] = Field(default_factory=list)
    report: FinalAuditReport
    stats: CallStats
    raw_outputs: list[str] = Field(default_factory=list)
