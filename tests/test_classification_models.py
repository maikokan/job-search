"""Tests for v2 Pydantic verdict models + multi-pass LLM caller.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6
"""
import pytest
from pydantic import ValidationError

from src.classification_models import Decision, Verdict, aggregate_verdicts
from src.gics import UNKNOWN_CODE

# --- Verdict model ---------------------------------------------------------


def test_verdict_minimal_valid():
    """A verdict with just the required fields is valid."""
    v = Verdict(
        pass_number=1,
        prompt_version="v1",
        model="gpt-4.1-nano",
    )
    assert v.pass_number == 1
    assert v.fit is None
    assert v.gics_code is None


def test_verdict_full_valid():
    """A verdict with all fields populated is valid."""
    v = Verdict(
        pass_number=1,
        fit="yes",
        fit_confidence=0.9,
        role_relevant=True,
        gics_code=40203020,
        gics_confidence=0.85,
        reasoning="GS is a major IB",
        key_signals=["IB", "global markets"],
        red_flags=[],
        prompt_version="v1",
        model="gpt-4.1-nano",
        seed=42,
    )
    assert v.fit == "yes"
    assert v.gics_code == 40203020
    assert v.seed == 42


def test_verdict_fit_must_be_yes_no_maybe():
    """fit must be one of yes/no/maybe or None."""
    with pytest.raises(ValidationError):
        Verdict(
            pass_number=1,
            fit="maybe-yes",  # not allowed
            prompt_version="v1",
            model="m",
        )


def test_verdict_confidence_must_be_in_range():
    """fit_confidence must be 0.0..1.0 or None."""
    with pytest.raises(ValidationError):
        Verdict(
            pass_number=1,
            fit="yes",
            fit_confidence=1.5,  # out of range
            prompt_version="v1",
            model="m",
        )


def test_verdict_gics_code_canonical():
    """Verdict stores gics_code as int (UNKNOWN_CODE = 0 sentinel)."""
    v = Verdict(pass_number=1, gics_code=UNKNOWN_CODE, prompt_version="v1", model="m")
    assert v.gics_code == 0


# --- Decision model --------------------------------------------------------


def test_decision_minimal_valid():
    """Decision requires outcome."""
    d = Decision(outcome="notify")
    assert d.outcome == "notify"
    assert d.num_passes == 0  # default


def test_decision_outcome_must_be_known_value():
    """outcome must be one of notify/reject/uncertain/escalate."""
    with pytest.raises(ValidationError):
        Decision(outcome="maybe-notify")


def test_decision_round_trip():
    d = Decision(
        outcome="reject",
        aggregated_fit="no",
        aggregated_gics_code=40203020,
        confidence=0.95,
        num_passes=3,
        rejection_reason="role_not_finance_relevant",
    )
    assert d.outcome == "reject"
    assert d.num_passes == 3
    assert d.rejection_reason == "role_not_finance_relevant"


# --- aggregate_verdicts pure function --------------------------------------


def test_aggregate_three_yes_notify():
    """3 unanimous yes → notify."""
    vs = [
        Verdict(pass_number=i, fit="yes", fit_confidence=0.9,
                gics_code=40203020, prompt_version="v1", model="m")
        for i in (1, 2, 3)
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome == "notify"
    assert d.num_passes == 3
    assert d.aggregated_fit == "yes"
    assert d.aggregated_gics_code == 40203020


def test_aggregate_three_no_reject():
    """3 unanimous no → reject."""
    vs = [
        Verdict(pass_number=i, fit="no", fit_confidence=0.9,
                gics_code=40203020, prompt_version="v1", model="m")
        for i in (1, 2, 3)
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome == "reject"
    assert d.aggregated_fit == "no"


def test_aggregate_yes_no_no_uncertain():
    """{yes, no, no} with low confidences → uncertain (v0.1 edge case)."""
    vs = [
        Verdict(pass_number=1, fit="yes", fit_confidence=0.4,
                gics_code=40203020, prompt_version="v1", model="m"),
        Verdict(pass_number=2, fit="no", fit_confidence=0.4,
                gics_code=40203020, prompt_version="v1", model="m"),
        Verdict(pass_number=3, fit="no", fit_confidence=0.4,
                gics_code=40203020, prompt_version="v1", model="m"),
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome == "uncertain"


def test_aggregate_yes_maybe_no_maybe_recovery():
    """{yes, maybe, no} where maybe has confidence >= 0.6 → uncertain (maybe-recovery)."""
    vs = [
        Verdict(pass_number=1, fit="yes", fit_confidence=0.9,
                gics_code=40203020, prompt_version="v1", model="m"),
        Verdict(pass_number=2, fit="maybe", fit_confidence=0.7,
                gics_code=40203020, prompt_version="v1", model="m"),
        Verdict(pass_number=3, fit="no", fit_confidence=0.9,
                gics_code=40203020, prompt_version="v1", model="m"),
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome == "uncertain"


def test_aggregate_empty_list_raises():
    """Empty verdict list is a programming error."""
    with pytest.raises(ValueError, match="at least one"):
        aggregate_verdicts([])


def test_aggregate_gics_majority():
    """GICS code is the majority value across non-null verdicts."""
    vs = [
        Verdict(pass_number=1, fit="yes", fit_confidence=0.9,
                gics_code=40203020, prompt_version="v1", model="m"),
        Verdict(pass_number=2, fit="yes", fit_confidence=0.9,
                gics_code=40203020, prompt_version="v1", model="m"),
        Verdict(pass_number=3, fit="yes", fit_confidence=0.9,
                gics_code=60101010, prompt_version="v1", model="m"),  # outlier
    ]
    d = aggregate_verdicts(vs)
    assert d.aggregated_gics_code == 40203020


def test_aggregate_gics_tiebreak_uses_gics_confidence():
    """A GICS 1:1:1 tie is broken by gics_confidence, not role confidence."""
    vs = [
        Verdict(pass_number=1, fit="yes", fit_confidence=0.95,
                gics_code=40203020, gics_confidence=0.6,
                prompt_version="v1", model="m"),
        Verdict(pass_number=2, fit="yes", fit_confidence=0.5,
                gics_code=60101010, gics_confidence=0.95,
                prompt_version="v1", model="m"),
        Verdict(pass_number=3, fit="yes", fit_confidence=0.4,
                gics_code=10102010, gics_confidence=0.5,
                prompt_version="v1", model="m"),
    ]
    d = aggregate_verdicts(vs)
    assert d.aggregated_gics_code == 60101010


def test_aggregate_one_yes_plus_missing_votes_is_not_unanimous():
    """One usable 'yes' with empty/parse-failed votes must not notify."""
    vs = [
        Verdict(pass_number=1, fit="yes", fit_confidence=0.95,
                gics_code=40203020, prompt_version="v1", model="m"),
        Verdict(pass_number=2, prompt_version="v1", model="m"),
        Verdict(pass_number=3, prompt_version="v1", model="m"),
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome != "notify"
    assert d.outcome == "uncertain"


def test_aggregate_two_yes_plus_missing_vote_is_not_unanimous():
    vs = [
        Verdict(pass_number=1, fit="yes", fit_confidence=0.95,
                prompt_version="v1", model="m"),
        Verdict(pass_number=2, fit="yes", fit_confidence=0.95,
                prompt_version="v1", model="m"),
        Verdict(pass_number=3, prompt_version="v1", model="m"),
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome == "uncertain"


def test_aggregate_unanimous_yes_with_self_contradiction_is_not_notify():
    """fit=yes + role_relevant=false is contradictory; without escalation it
    must not notify."""
    vs = [
        Verdict(pass_number=1, fit="yes", role_relevant=False,
                fit_confidence=0.9, prompt_version="v1", model="m"),
        Verdict(pass_number=2, fit="yes", role_relevant=True,
                fit_confidence=0.9, prompt_version="v1", model="m"),
        Verdict(pass_number=3, fit="yes", role_relevant=True,
                fit_confidence=0.9, prompt_version="v1", model="m"),
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome == "uncertain"


def test_aggregate_role_fallback_requires_every_vote():
    """A single role_relevant=True vote plus empty votes must not notify."""
    vs = [
        Verdict(pass_number=1, role_relevant=True, fit_confidence=0.95,
                prompt_version="v1", model="m"),
        Verdict(pass_number=2, prompt_version="v1", model="m"),
        Verdict(pass_number=3, prompt_version="v1", model="m"),
    ]
    d = aggregate_verdicts(vs)
    assert d.outcome == "uncertain"
