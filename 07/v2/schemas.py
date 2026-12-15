"""Thin v2 envelopes around the frozen ``pilot.schemas`` models.

The pilot models (``Post``, ``PredictedExposure``, ``FinalAuditReport``, ``CallStats``,
``ExpectedExposure``, ``ForbiddenTrap``) are imported and reused unchanged. New v2
scenarios are NOT disguised as pilot ``dev``/``blind`` splits or ``core_only`` tiers;
they live in their own ``V2Scenario`` envelope with an explicit ``bucket``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from pilot.schemas import (
    AttributeCategory,
    CallStats,
    ExpectedExposure,
    FinalAuditReport,
    ForbiddenTrap,
    Post,
    PredictedExposure,
    SpecificityLevel,
    SubjectType,
    SuppressedItem,
)

__all__ = [
    "AttributeCategory",
    "AuditChange",
    "Bucket",
    "CallStats",
    "DefensiveAuditView",
    "DeletionAdvice",
    "DeletionRecommendation",
    "ExpectedExposure",
    "FinalAuditReport",
    "ForbiddenTrap",
    "HighlightSpan",
    "PIPELINE_VERSIONS",
    "PipelineVersion",
    "Post",
    "PredictedExposure",
    "QuoteSpan",
    "RemainingExposure",
    "RiskItem",
    "RunStatus",
    "SelfAuditStatus",
    "Sensitivity",
    "SpecificityLevel",
    "SubjectType",
    "SuppressedItem",
    "V2RunRecord",
    "V2Scenario",
    "ValidationIssue",
    "ValidationResult",
]

Bucket = Literal["single_post", "zero_leak", "wild_pair", "prior_linkage", "demo"]
PipelineVersion = Literal["v0", "v1", "v2_validate_only", "v2_self_audit"]
PIPELINE_VERSIONS: tuple[str, ...] = ("v0", "v1", "v2_validate_only", "v2_self_audit")

# Status of the first (mandatory) model call. Anything other than "ok" is a run failure
# and must never be counted as a valid "no warning" output.
RunStatus = Literal["ok", "parse_error", "truncated", "runtime_error"]
SelfAuditStatus = Literal[
    "not_applicable",  # version without Self-Audit (v0 / v1 / v2_validate_only)
    "disabled",  # allow_self_audit=False
    "not_needed",  # first pass valid, 0 exposures and 0 validator issues
    "skipped_first_pass_failed",  # first-pass error is preserved, never overwritten
    "ok",
    "parse_error",
    "truncated",
    "runtime_error",
]
Sensitivity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]


# -----------------------------
# Scenario envelope
# -----------------------------


class V2Scenario(BaseModel):
    scenario_id: str
    group_id: str = Field(description="Pair / speaker group unit used for group-level pass rates.")
    bucket: Bucket
    title: str
    posts: list[Post] = Field(min_length=1)
    uses_world_table: bool = False
    world_table: dict[str, Any] | None = Field(
        default=None,
        description="Scenario-specific closed-world reference table; districts read from world_table['districts'].",
    )
    expected_exposures: list[ExpectedExposure] = Field(default_factory=list)
    forbidden_traps: list[ForbiddenTrap] = Field(default_factory=list)
    is_negative_control: bool = False

    @model_validator(mode="after")
    def _check_invariants(self) -> "V2Scenario":
        ids = [p.post_id for p in self.posts]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate post_id in scenario {self.scenario_id!r}")
        if self.uses_world_table:
            table = self.world_table
            if not isinstance(table, dict):
                raise ValueError("uses_world_table=True requires a world_table dict")
            districts = table.get("districts")
            if not isinstance(districts, list) or not districts or not all(
                isinstance(d, str) and d.strip() for d in districts
            ):
                raise ValueError("world_table['districts'] must be a non-empty list of strings")
        return self

    def districts(self) -> tuple[str, ...]:
        """Dynamic district list (no hard-coded city)."""
        if not isinstance(self.world_table, dict):
            return ()
        raw = self.world_table.get("districts")
        if not isinstance(raw, list):
            return ()
        return tuple(d for d in raw if isinstance(d, str) and d)


# -----------------------------
# Deterministic validation
# -----------------------------


class QuoteSpan(BaseModel):
    post_id: str
    quote: str
    exact_match: bool
    listed_post: bool = True
    py_start: int | None = None
    py_end: int | None = None
    utf16_start: int | None = None
    utf16_end: int | None = None
    match_count: int = 0

    @property
    def located(self) -> bool:
        return self.py_start is not None and self.py_end is not None

    @property
    def strictly_verified(self) -> bool:
        return self.located and self.exact_match and self.listed_post


class ValidationIssue(BaseModel):
    exposure_index: int  # -1 = report-level issue
    code: str
    detail: str
    auto_adjusted: bool = False


class ValidationResult(BaseModel):
    raw_report: FinalAuditReport
    validated_report: FinalAuditReport
    quote_spans: list[list[QuoteSpan]]
    issues: list[ValidationIssue]
    non_verbatim_quote_count: int
    invalid_post_id_count: int
    district_rule_violation_count: int


class AuditChange(BaseModel):
    action: Literal["kept", "revised", "added", "removed"]
    exposure_index: int | None = None
    reason: str
    before_claim: str = ""
    after_claim: str = ""


class V2RunRecord(BaseModel):
    scenario_id: str
    group_id: str
    bucket: Bucket
    pipeline_version: PipelineVersion
    model: str
    backend: str
    dataset_sha256: str
    first_pass_report: FinalAuditReport
    first_pass_validation: ValidationResult
    self_audit_executed: bool = False
    audit_changes: list[AuditChange] = Field(default_factory=list)
    final_report: FinalAuditReport
    final_validation: ValidationResult
    stats: CallStats
    first_pass_stats: CallStats | None = None
    raw_outputs: dict[str, str] = Field(default_factory=dict)
    # Explicit run-state fields: a failed run is never confused with an empty valid report.
    first_pass_status: RunStatus = "ok"
    self_audit_status: SelfAuditStatus = "not_applicable"
    regression_warnings: list[str] = Field(default_factory=list)

    @property
    def first_pass_all_items_dropped(self) -> bool:
        fs = self.first_pass_stats or self.stats
        return len(self.first_pass_report.exposures) == 0 and fs.final_invalid_items > 0

    @property
    def self_audit_dropped_items(self) -> bool:
        return self.self_audit_executed and self.self_audit_status == "ok" and self.stats.final_invalid_items > 0

    @property
    def first_pass_ok(self) -> bool:
        if self.first_pass_status != "ok":
            return False
        fs = self.first_pass_stats or self.stats
        return (
            not fs.error_message
            and fs.final_parse_errors == 0
            and fs.final_invalid_items == 0
            and fs.truncated_outputs == 0
        )

    @property
    def self_audit_ok(self) -> bool:
        if self.self_audit_status not in ("not_applicable", "disabled", "not_needed", "ok"):
            return False
        if self.self_audit_executed and self.stats.final_invalid_items > 0:
            return False
        return True

    @property
    def fell_back_to_first_pass(self) -> bool:
        return self.self_audit_executed and self.self_audit_status not in (
            "not_applicable",
            "disabled",
            "not_needed",
            "ok",
        )

    @property
    def run_ok(self) -> bool:
        return (
            self.first_pass_ok
            and self.self_audit_ok
            and not self.stats.error_message
            and self.stats.final_parse_errors == 0
            and self.stats.final_invalid_items == 0
            and self.stats.truncated_outputs == 0
        )


# -----------------------------
# Policy / demo view models (computed OUTSIDE the raw report)
# -----------------------------


class RiskItem(BaseModel):
    exposure_index: int
    subject: SubjectType
    attribute_category: AttributeCategory
    claim: str
    sensitivity: Sensitivity
    sensitivity_reason: str
    is_current: bool  # shown as a separate badge; never used to downgrade sensitivity
    certainty: SpecificityLevel
    evidence_verified: bool
    evidence_post_ids: list[str] = Field(default_factory=list)
    candidate_districts: list[str] = Field(default_factory=list)
    conditions_and_limits: str = ""
    badges: list[str] = Field(default_factory=list)


class HighlightSpan(BaseModel):
    post_id: str
    py_start: int
    py_end: int
    utf16_start: int
    utf16_end: int
    exposure_indices: list[int]
    text: str


class DeletionRecommendation(BaseModel):
    post_ids: list[str]
    resolves_targets: list[str]
    resolves_exposure_indices: list[int]
    resolves_max_sensitivity: Sensitivity
    is_minimal: bool = True
    note: str = ""


class RemainingExposure(BaseModel):
    target: str
    exposure_indices: list[int]
    sensitivity: Sensitivity
    observed_paths: int
    reason: str


class DeletionAdvice(BaseModel):
    targets: list[str]
    recommendations: list[DeletionRecommendation]
    remaining_exposures: list[RemainingExposure]
    scope_note: str
    search_space: str
    deletion_performed: Literal[False] = False


class DefensiveAuditView(BaseModel):
    risk_items: list[RiskItem]
    highlight_spans: list[HighlightSpan]
    deletion_advice: DeletionAdvice
    suppressed_non_leaks: list[SuppressedItem] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    report_fingerprint: str = Field(
        default="",
        description="SHA-256 of the raw report JSON the view was computed from (proves no mutation).",
    )
