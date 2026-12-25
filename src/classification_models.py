"""v2 Pydantic models for classification verdicts and aggregated decisions.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6

A `Verdict` is the LLM's response for a single pass (one of N in multi-pass
voting). It captures both the company classification (GICS code) and the
role relevance judgment (fit). Verdicts are persisted to the `verdicts`
table — one row per (job, pass) — so every classification is auditable.

A `Decision` is the aggregator's verdict across N passes — what the pipeline
actually acted on. Persisted to the `decisions` table.

The `aggregate_verdicts` function is the SOLE vote logic. Pure, testable,
no I/O. Per Q&A, it's a separate module so it can be property-tested
without LLM mocking.
"""
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Canonical fit values — the LLM is constrained to these by the prompt.
FitValue = Literal["yes", "no", "maybe"]

# Canonical decision outcomes — what the pipeline acts on.
Outcome = Literal["notify", "reject", "uncertain", "escalate"]

# Confidence threshold for "maybe-recovery": if any pass returned 'maybe' with
# fit_confidence >= this value, treat the verdict as 'uncertain' rather than
# rejecting it outright. Per Q&A discussion, 0.6 is the default.
_MAYBE_RECOVERY_CONFIDENCE = 0.6

# Disagreement threshold for escalation: if distinct-fit / total > this,
# the orchestrator should run additional passes (4-5). Per v0.1 §6.3.
_ESCALATION_THRESHOLD = 0.5

# Threshold for the "role_relevant unanimous but fit absent" fallback path.
# When every pass says role_relevant=true, mean fit_confidence above this
# → notify (the user wants these). Below this → uncertain (still surface
# for review). 0.7 matches the prompt's "borderline" ceiling.
_ROLE_RELEVANT_NOTIFY_THRESHOLD = 0.7


class ViolatedFilter(BaseModel):
    """One user-defined custom filter the posting violates.

    `index` is the 0-based position in the configured `filters:` list;
    `rule` is the rule text at that index (denormalised for auditability so
    the rejection still reads correctly after the rule list is edited);
    `evidence` is a short quote from the posting supporting the match.
    """
    index: int = Field(ge=0)
    rule: str = ""
    evidence: str = ""


class Verdict(BaseModel):
    """One LLM classification pass result for a single job.

    Persisted to the `verdicts` table. UNIQUE (job_id, pass_number,
    prompt_version) prevents duplicate writes when a pass is replayed.
    """

    # Required metadata
    pass_number: int = Field(ge=1, description="1-indexed pass number (1..N).")
    prompt_version: str = Field(min_length=1, description="User-named prompt version, e.g. 'v1'.")
    model: str = Field(min_length=1, description="Model identifier, e.g. 'openai/gpt-4.1-nano'.")

    # Fit / role relevance
    fit: FitValue | None = None
    fit_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    role_relevant: bool | None = None
    role_type: str | None = None
    seniority: str | None = None

    # Company classification (GICS)
    gics_code: int | None = None
    gics_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    # Location
    location_format_match: bool | None = None

    # Custom user-defined filters matched by this pass (empty when none).
    violated_filters: list[ViolatedFilter] = Field(default_factory=list)

    # Reasoning (free-text from LLM)
    reasoning: str | None = None
    key_signals: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)

    # Reproducibility (when backend supports it)
    seed: int | None = None

    @field_validator("gics_code")
    @classmethod
    def _validate_gics_code(cls, v: int | None) -> int | None:
        """GICS codes are 8-digit non-negative integers; UNKNOWN = 0."""
        if v is None:
            return v
        if v < 0 or v > 99_999_999:
            raise ValueError(f"gics_code out of range: {v}")
        return v


class Decision(BaseModel):
    """Aggregated decision across N passes — what the pipeline acted on.

    Persisted to the `decisions` table. UNIQUE (job_id, prompt_version).
    """

    outcome: Outcome
    aggregated_fit: FitValue | None = None
    aggregated_gics_code: int | None = None
    aggregated_role_relevant: bool | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rejection_reason: str | None = None
    num_passes: int = 0
    escalated: bool = False
    violated_filters: list[ViolatedFilter] = Field(default_factory=list)

    @field_validator("num_passes")
    @classmethod
    def _num_passes_sane(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"num_passes must be >= 0, got {v}")
        return v


def _majority_or_highest_confidence(
    verdicts: list[Verdict],
    attr: str,
) -> object | None:
    """Pick the majority value of `attr` across verdicts.

    Tie-break: highest mean confidence among the tied candidates wins;
    further ties broken by lowest value (deterministic). Returns None if
    all values are None.
    """
    values: list[object] = [getattr(v, attr) for v in verdicts]
    non_null = [v for v in values if v is not None]
    if not non_null:
        return None

    counts = Counter(non_null)
    top_count = max(counts.values())
    leaders = [v for v, c in counts.items() if c == top_count]

    if len(leaders) == 1:
        return leaders[0]

    # Tie — pick the leader with the highest mean confidence among verdicts
    # that contributed it. The confidence must be the one that belongs to the
    # attribute: a GICS tie is broken by gics_confidence, not by the role
    # confidence (the two are judged independently and using the wrong one
    # picked the wrong code in ~28 % of jobs with a GICS disagreement).
    conf_attr = (
        "gics_confidence" if attr == "gics_code" else "fit_confidence"
    )

    def mean_conf(leader: object) -> float:
        confs = [
            getattr(v, conf_attr) or 0.0
            for v in verdicts
            if getattr(v, attr) == leader
            and getattr(v, conf_attr) is not None
        ]
        return sum(confs) / len(confs) if confs else 0.0

    leaders.sort(key=lambda leader: (-mean_conf(leader), leader))
    return leaders[0]


def _aggregate_role_relevant(verdicts: list[Verdict]) -> bool | None:
    """Aggregate role_relevant across verdicts.

    Returns True only if all non-None values are True.
    Returns False if any non-None value is False.
    Returns None if all values are None.
    """
    vals = [v.role_relevant for v in verdicts if v.role_relevant is not None]
    if not vals:
        return None
    return all(vals)


def aggregate_verdicts(verdicts: list[Verdict]) -> Decision:
    """Aggregate N classification verdicts into one Decision.

    Pure function: same inputs always produce same output. Per the v0.1 spec:

    - Any custom-filter violation → outcome = reject (hard exclusion)
    - Unanimous fit → outcome = notify (if yes) or reject (if no)
    - Maybe-recovery: at least one pass says 'maybe' with fit_confidence >= 0.6
      → outcome = uncertain (the user gets a manual review surface)
    - Strong disagreement (distinct_fit / total > 0.5) → outcome = escalate
      (caller runs passes 4-5)
    - Weak disagreement → outcome = uncertain

    GICS code is the majority value across non-null verdicts, with the
    same tie-break as fit (highest mean confidence wins).

    Args:
        verdicts: list of 1..N Verdict objects from LLM passes.

    Returns:
        A Decision with outcome, aggregated fields, and num_passes.

    Raises:
        ValueError: if `verdicts` is empty.
    """
    if not verdicts:
        raise ValueError("aggregate_verdicts requires at least one verdict")

    n = len(verdicts)
    fits = [v.fit for v in verdicts if v.fit is not None]
    has_contradiction = any(
        v.fit == "yes" and v.role_relevant is False for v in verdicts
    )

    # Custom filters are hard exclusions: if any pass found a stated
    # requirement that violates a configured filter, reject regardless of the
    # fit votes. Merge by rule index so multiple passes don't duplicate.
    merged_violations: dict[int, ViolatedFilter] = {}
    for v in verdicts:
        for violation in v.violated_filters:
            existing = merged_violations.get(violation.index)
            if existing is None or (not existing.evidence and violation.evidence):
                merged_violations[violation.index] = violation
    if merged_violations:
        return Decision(
            outcome="reject",
            aggregated_fit="no",
            aggregated_gics_code=_majority_or_highest_confidence(verdicts, "gics_code"),  # type: ignore[arg-type]
            aggregated_role_relevant=_aggregate_role_relevant(verdicts),
            confidence=sum(v.fit_confidence or 0.0 for v in verdicts) / n,
            rejection_reason="rule_violation",
            num_passes=n,
            violated_filters=[
                merged_violations[idx] for idx in sorted(merged_violations)
            ],
        )

    # Unanimous — fast path. Map the unanimous fit to an outcome:
    #   yes   → notify  (all passes say it's a fit; never when a pass
    #                    contradicts itself with role_relevant=false)
    #   no    → reject  (all passes say it's not a fit)
    #   maybe → uncertain (all passes are unsure — surface for review)
    # Require EVERY verdict to carry a usable fit: one non-null "yes" plus
    # empty/parse-failure votes is not unanimity and must stay conservative.
    if len(fits) == n and len(set(fits)) == 1:
        unanimous = fits[0]
        if unanimous == "yes":
            outcome: Outcome = "uncertain" if has_contradiction else "notify"
        elif unanimous == "no":
            outcome = "reject"
        else:  # "maybe"
            outcome = "uncertain"
        return Decision(
            outcome=outcome,
            aggregated_fit=unanimous,
            aggregated_gics_code=_majority_or_highest_confidence(verdicts, "gics_code"),  # type: ignore[arg-type]
            aggregated_role_relevant=_aggregate_role_relevant(verdicts),
            confidence=sum(v.fit_confidence or 0.0 for v in verdicts) / n,
            num_passes=n,
        )

    # Fit is absent on all passes (current LLM prompt returns role_relevant
    # instead of fit). Fall back to role_relevant as the decision signal:
    #   all False              → reject  (role is not finance-relevant)
    #   all True + mean conf≥0.7 → notify  (unanimously relevant AND sure)
    #   all True + mean conf<0.7 → uncertain (unanimously relevant but unsure)
    #   mixed/None             → uncertain (can't decide, surface for review)
    if not fits:
        role_vals = [v.role_relevant for v in verdicts if v.role_relevant is not None]
        mean_conf = sum(v.fit_confidence or 0.0 for v in verdicts) / n
        if len(role_vals) == n and len(set(role_vals)) == 1:
            if role_vals[0] is False:
                outcome = "reject"
            elif mean_conf >= _ROLE_RELEVANT_NOTIFY_THRESHOLD:
                outcome = "notify"
            else:
                outcome = "uncertain"
        else:
            outcome = "uncertain"
        return Decision(
            outcome=outcome,
            aggregated_fit=None,
            aggregated_gics_code=_majority_or_highest_confidence(verdicts, "gics_code"),  # type: ignore[arg-type]
            aggregated_role_relevant=_aggregate_role_relevant(verdicts),
            confidence=mean_conf,
            num_passes=n,
        )

    # Disagreement.
    distinct_fits = set(fits)
    n_distinct = len(distinct_fits)

    # Maybe-recovery: any 'maybe' with confidence >= 0.6 → uncertain.
    if any(
        v.fit == "maybe" and (v.fit_confidence or 0.0) >= _MAYBE_RECOVERY_CONFIDENCE
        for v in verdicts
    ):
        outcome = "uncertain"
    # Escalate only when the LLM is genuinely chaotic — every pass returned a
    # different answer (3 distinct values out of 3 passes). Two-distinct-value
    # cases like {yes, no, no} are "uncertain", not "escalate": the user can
    # review manually, and 5-pass escalation would burn cost on a case the
    # aggregator can already surface clearly.
    elif n_distinct >= n:
        outcome = "escalate"
    else:
        outcome = "uncertain"

    return Decision(
        outcome=outcome,
        aggregated_fit=_majority_or_highest_confidence(verdicts, "fit"),  # type: ignore[arg-type]
        aggregated_gics_code=_majority_or_highest_confidence(verdicts, "gics_code"),  # type: ignore[arg-type]
        aggregated_role_relevant=_aggregate_role_relevant(verdicts),
        confidence=sum(v.fit_confidence or 0.0 for v in verdicts) / n,
        num_passes=n,
        escalated=(outcome == "escalate"),
    )
