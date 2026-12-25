"""Property-based tests for aggregate_verdicts (pure function).

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#11.2

Uses Hypothesis to fuzz the aggregator with randomly-generated verdict lists
and verify structural invariants hold regardless of input.

The aggregator is a pure function, so property testing is the ideal
approach: instead of asserting specific outputs for specific inputs, we
assert that key invariants hold across thousands of randomly-generated
inputs.
"""

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.classification_models import Decision, Verdict, aggregate_verdicts

# --- Strategies ------------------------------------------------------------

# Generate a fit value. All three legal values plus None (parse failure).
fit_st = st.sampled_from(["yes", "no", "maybe", None])

# Generate a confidence in [0, 1] or None (parse failure).
confidence_st = st.one_of(
    st.none(),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)

# Generate a GICS code: 8-digit int (0..99_999_999) or None.
gics_code_st = st.one_of(
    st.none(),
    st.integers(min_value=0, max_value=99_999_999),
)

# Generate a single Verdict. Model fields the aggregator reads:
# pass_number, prompt_version, model, fit, fit_confidence, gics_code,
# gics_confidence, role_relevant.
verdict_st = st.builds(
    Verdict,
    pass_number=st.integers(min_value=1, max_value=5),
    prompt_version=st.sampled_from(["v1", "v2", "v3"]),
    model=st.just("m"),
    fit=fit_st,
    fit_confidence=confidence_st,
    gics_code=gics_code_st,
    gics_confidence=confidence_st,
    role_relevant=st.one_of(st.none(), st.booleans()),
)

# Generate a list of 1..5 verdicts. We don't test empty lists via
# property testing — that's a programmer error with its own test
# (test_aggregate_empty_list_raises in test_classification_models.py).
verdict_list_st = st.lists(verdict_st, min_size=1, max_size=5)


# --- Invariants ------------------------------------------------------------


@given(verdict_list_st)
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_aggregate_num_passes_equals_input_length(verdicts: list[Verdict]):
    """num_passes on the Decision equals len(input verdicts)."""
    d = aggregate_verdicts(verdicts)
    assert d.num_passes == len(verdicts)


@given(verdict_list_st)
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_aggregate_returns_valid_decision(verdicts: list[Verdict]):
    """aggregate_verdicts always returns a valid Decision (never raises)."""
    d = aggregate_verdicts(verdicts)
    # Should serialize/deserialize cleanly as a Decision.
    assert isinstance(d, Decision)
    # Outcome must be one of the four legal values.
    assert d.outcome in {"notify", "reject", "uncertain", "escalate"}


@given(verdict_list_st)
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_aggregate_outcome_is_deterministic(verdicts: list[Verdict]):
    """aggregate_verdicts is a pure function — same input always gives same output."""
    d1 = aggregate_verdicts(verdicts)
    d2 = aggregate_verdicts(verdicts)
    assert d1 == d2


@given(verdict_list_st)
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_aggregate_never_notifies_on_self_contradiction(verdicts: list[Verdict]):
    """A fit=yes + role_relevant=false verdict blocks notify without escalation."""
    for v in verdicts:
        if v.fit == "yes":
            v.role_relevant = False
    # Only meaningful when at least one fit=yes vote exists.
    if not any(v.fit == "yes" for v in verdicts):
        return
    d = aggregate_verdicts(verdicts)
    assert d.outcome != "notify"


@given(verdict_list_st, st.integers(min_value=0, max_value=4))
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_partial_missing_fits_never_unanimous_notify(
    verdicts: list[Verdict], blank_idx: int
):
    """Missing/empty fit votes alongside yes votes must not produce notify."""
    if len(verdicts) < 2:
        return
    target = verdicts[blank_idx % len(verdicts)]
    target.fit = None
    for v in verdicts:
        v.violated_filters = []
    if not any(v.fit is not None for v in verdicts):
        return
    d = aggregate_verdicts(verdicts)
    assert d.outcome != "notify"


@given(verdict_list_st)
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_aggregate_fit_is_subset_of_inputs(verdicts: list[Verdict]):
    """aggregated_fit, if set, must be one of the input verdict fits."""
    d = aggregate_verdicts(verdicts)
    if d.aggregated_fit is None:
        return  # None is also valid (all inputs None or unanimous-None case).
    input_fits = {v.fit for v in verdicts if v.fit is not None}
    # Empty input_fits means all verdicts had fit=None — then aggregated_fit
    # must be None. If we get a fit here, input_fits must contain it.
    assert d.aggregated_fit in input_fits


@given(verdict_list_st)
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_aggregate_gics_code_is_subset_of_inputs(verdicts: list[Verdict]):
    """aggregated_gics_code, if set, must be one of the input gics_codes."""
    d = aggregate_verdicts(verdicts)
    if d.aggregated_gics_code is None:
        return
    input_codes = {v.gics_code for v in verdicts if v.gics_code is not None}
    assert d.aggregated_gics_code in input_codes


@given(verdict_list_st)
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
def test_aggregate_confidence_in_range(verdicts: list[Verdict]):
    """aggregated confidence is None or in [0, 1]."""
    d = aggregate_verdicts(verdicts)
    if d.confidence is not None:
        assert 0.0 <= d.confidence <= 1.0


# --- Specific-case invariants ---------------------------------------------


@given(
    st.lists(
        st.builds(
            Verdict,
            pass_number=st.just(1),
            prompt_version=st.just("v1"),
            model=st.just("m"),
            fit=st.just("yes"),
            fit_confidence=st.floats(min_value=0.5, max_value=1.0),
            gics_code=st.integers(min_value=10_000_000, max_value=99_999_999),
        ),
        min_size=3,
        max_size=3,
    )
)
@settings(max_examples=50)
def test_unanimous_yes_always_notifies(verdicts: list[Verdict]):
    """Three verdicts all 'yes' with confidence >= 0.5 -> notify."""
    # Ensure all three have unique pass_numbers (the UNIQUE constraint in DB).
    for i, v in enumerate(verdicts):
        v.pass_number = i + 1
    d = aggregate_verdicts(verdicts)
    assert d.outcome == "notify"
    assert d.aggregated_fit == "yes"


@given(
    st.lists(
        st.builds(
            Verdict,
            pass_number=st.just(1),
            prompt_version=st.just("v1"),
            model=st.just("m"),
            fit=st.just("no"),
            fit_confidence=st.floats(min_value=0.5, max_value=1.0),
        ),
        min_size=3,
        max_size=3,
    )
)
@settings(max_examples=50)
def test_unanimous_no_always_rejects(verdicts: list[Verdict]):
    """Three verdicts all 'no' with confidence >= 0.5 -> reject."""
    for i, v in enumerate(verdicts):
        v.pass_number = i + 1
    d = aggregate_verdicts(verdicts)
    assert d.outcome == "reject"
    assert d.aggregated_fit == "no"


@given(
    st.builds(
        Verdict, pass_number=st.just(1), prompt_version=st.just("v1"),
        model=st.just("m"), fit=st.just("yes"),
        fit_confidence=st.floats(min_value=0.0, max_value=0.5),
    ),
    st.builds(
        Verdict, pass_number=st.just(2), prompt_version=st.just("v1"),
        model=st.just("m"), fit=st.just("no"),
        fit_confidence=st.floats(min_value=0.0, max_value=0.5),
    ),
    st.builds(
        Verdict, pass_number=st.just(3), prompt_version=st.just("v1"),
        model=st.just("m"), fit=st.just("no"),
        fit_confidence=st.floats(min_value=0.0, max_value=0.5),
    ),
)
@settings(max_examples=50)
def test_low_confidence_yes_no_no_is_uncertain(
    v1: Verdict, v2: Verdict, v3: Verdict
):
    """{yes, no, no} with all confidences low -> uncertain, not escalate."""
    d = aggregate_verdicts([v1, v2, v3])
    assert d.outcome == "uncertain"


@given(
    st.builds(
        Verdict, pass_number=st.just(1), prompt_version=st.just("v1"),
        model=st.just("m"), fit=st.just("yes"),
    ),
    st.builds(
        Verdict, pass_number=st.just(2), prompt_version=st.just("v1"),
        model=st.just("m"), fit=st.just("no"),
    ),
    st.builds(
        Verdict, pass_number=st.just(3), prompt_version=st.just("v1"),
        model=st.just("m"), fit=st.just("maybe"),
    ),
)
@settings(max_examples=50)
def test_three_distinct_fits_escalate(v1: Verdict, v2: Verdict, v3: Verdict):
    """3 distinct fit values -> escalate (call it chaotic)."""
    d = aggregate_verdicts([v1, v2, v3])
    assert d.outcome == "escalate"


# --- Empty input is a programmer error (not fuzzed) -----------------------


def test_empty_input_raises_value_error():
    """Empty list is a programmer error — not something Hypothesis should fuzz."""
    import pytest
    with pytest.raises(ValueError, match="at least one"):
        aggregate_verdicts([])


# --- Robustness: null fields don't crash the aggregator -------------------


@given(verdict_list_st)
@settings(max_examples=100)
def test_aggregate_handles_all_none_fields_gracefully(verdicts: list[Verdict]):
    """All verdicts with fit=None and gics_code=None should not crash."""
    all_null = [
        Verdict(
            pass_number=v.pass_number,
            prompt_version=v.prompt_version,
            model=v.model,
            # Explicitly None everything the aggregator reads.
            fit=None,
            fit_confidence=None,
            gics_code=None,
            gics_confidence=None,
        )
        for v in verdicts
    ]
    # Should not raise.
    d = aggregate_verdicts(all_null)
    # aggregated_fit should be None (no inputs had fit).
    assert d.aggregated_fit is None
    # aggregated_gics_code should be None.
    assert d.aggregated_gics_code is None
