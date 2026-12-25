"""Tests for v2 multi-pass LLM caller.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6

The multi-pass caller runs N sequential LLM calls per batch with different
seeds, parses each response into a Verdict, and returns the list of verdicts.
DB persistence is the orchestrator's job (W3).
"""
import json

from src.multi_pass import build_verdict_from_response, classify_multi_pass


def _job(company: str = "GS", title: str = "Analyst", description: str = "desc") -> dict:
    return {"company": company, "title": title, "description": description}


# --- build_verdict_from_response (pure parser) ------------------------------


def test_build_verdict_from_clean_response():
    """Standard LLM JSON response parses into a Verdict with all fields."""
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "sub_industry": "Investment Banking",
        "confidence": 0.9,
        "fit": "yes",
        "fit_confidence": 0.95,
        "role_relevant": True,
        "reasoning": "GS is IB",
        "key_signals": ["IB"],
        "red_flags": [],
    }])
    v = build_verdict_from_response(
        raw,
        batch_offset=0,
        prompt_version="v1",
        model="m",
        seed=1,
    )
    assert v.pass_number == 1
    assert v.prompt_version == "v1"
    assert v.fit == "yes"
    assert v.fit_confidence == 0.95
    assert v.gics_code == 40203020
    assert v.gics_confidence == 0.9
    assert v.reasoning == "GS is IB"
    assert v.seed == 1


def test_build_verdict_unknown_response():
    """LLM returns 'UNKNOWN' for code → Verdict with gics_code=None."""
    raw = json.dumps([{
        "index": 0,
        "code": "UNKNOWN",
        "sub_industry": "",
        "confidence": 0.0,
        "fit": "no",
        "fit_confidence": 0.5,
    }])
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1)
    assert v.gics_code is None
    assert v.fit == "no"


def test_build_verdict_null_code_response():
    """LLM returns null for code → Verdict with gics_code=None."""
    raw = json.dumps([{
        "index": 0,
        "code": None,
        "fit": "yes",
        "fit_confidence": 0.9,
    }])
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1)
    assert v.gics_code is None
    assert v.fit == "yes"


def test_build_verdict_handles_garbage_response():
    """Non-JSON response returns Verdict with all fields None (don't crash)."""
    v = build_verdict_from_response(
        "I cannot classify this company because reasons",
        batch_offset=0,
        prompt_version="v1",
        model="m",
        seed=1,
    )
    assert v.fit is None
    assert v.gics_code is None
    assert v.pass_number == 1
    assert v.seed == 1


def test_build_verdict_empty_response():
    """Empty response string returns a near-empty Verdict."""
    v = build_verdict_from_response("", 0, "v1", "m", seed=1)
    assert v.fit is None
    assert v.gics_code is None
    assert v.pass_number == 1


def test_build_verdict_batch_offset():
    """batch_offset increments pass_number for non-first jobs in a batch."""
    raw = json.dumps([{"index": 2, "code": 40203020, "fit": "yes", "fit_confidence": 0.9}])
    v = build_verdict_from_response(raw, batch_offset=2, prompt_version="v1", model="m", seed=1)
    assert v.pass_number == 3  # offset 2 + 1-indexed


# --- classify_multi_pass (orchestrator) ------------------------------------


def test_classify_multi_pass_runs_n_calls(monkeypatch):
    """classify_multi_pass invokes the LLM caller exactly N times."""
    calls: list[int] = []

    def fake_llm(system: str, user: str, **kwargs) -> str:
        calls.append(len(calls) + 1)
        # Return one JSON object per call.
        return json.dumps([{
            "index": 0,
            "code": 40203020,
            "fit": "yes",
            "fit_confidence": 0.9,
        }])

    def prompt_builder(jobs: list[dict], seed: int) -> str:
        return f"PROMPT seed={seed}"

    verdicts = classify_multi_pass(
        jobs=[_job()],
        prompt_builder=prompt_builder,
        llm_caller=fake_llm,
        system_prompt="SYSTEM",
        n_passes=3,
        prompt_version="v1",
        model="m",
    )

    assert len(calls) == 3
    assert len(verdicts) == 3
    assert all(v.fit == "yes" for v in verdicts)
    assert all(v.gics_code == 40203020 for v in verdicts)


def test_classify_multi_pass_varying_seeds(monkeypatch):
    """Each pass gets a different seed (base_seed + pass_index).

    The N passes run concurrently (ThreadPoolExecutor), so the calls are
    recorded in completion order — assert the set, not the order.
    """
    seeds_used: list[int] = []

    def fake_llm(system: str, user: str, **kwargs) -> str:
        # The prompt is "PROMPT seed=N" — extract N.
        seed = int(user.split("seed=")[1])
        seeds_used.append(seed)
        return json.dumps([{"index": 0, "code": 40203020, "fit": "yes", "fit_confidence": 0.9}])

    def prompt_builder(jobs: list[dict], seed: int) -> str:
        return f"PROMPT seed={seed}"

    classify_multi_pass(
        jobs=[_job()],
        prompt_builder=prompt_builder,
        llm_caller=fake_llm,
        system_prompt="SYSTEM",
        n_passes=3,
        prompt_version="v1",
        model="m",
        base_seed=10,
    )

    assert sorted(seeds_used) == [10, 11, 12]


def test_classify_multi_pass_empty_jobs():
    """Empty jobs list returns empty verdicts, no LLM calls."""
    calls: list[int] = []

    def fake_llm(*a, **kw) -> str:
        calls.append(1)
        return ""

    verdicts = classify_multi_pass(
        jobs=[],
        prompt_builder=lambda jobs, seed: "",
        llm_caller=fake_llm,
        system_prompt="",
        n_passes=3,
        prompt_version="v1",
        model="m",
    )

    assert verdicts == []
    assert calls == []


def test_classify_multi_pass_handles_one_garbage_pass(monkeypatch):
    """If one pass returns garbage, other passes still produce verdicts.

    The N passes run concurrently and verdicts come back in completion order,
    so the garbage pass is selected by its seed (not a call counter) and the
    fits are compared as a multiset.
    """

    def fake_llm(system: str, user: str, **kwargs) -> str:
        if "seed=2" in user:  # baseline seed is 1, so pass 2 is the garbage one
            return "totally not JSON"
        return json.dumps([{"index": 0, "code": 40203020, "fit": "yes", "fit_confidence": 0.9}])

    def prompt_builder(jobs: list[dict], seed: int) -> str:
        return f"PROMPT seed={seed}"

    verdicts = classify_multi_pass(
        jobs=[_job()],
        prompt_builder=prompt_builder,
        llm_caller=fake_llm,
        system_prompt="SYSTEM",
        n_passes=3,
        prompt_version="v1",
        model="m",
    )

    assert len(verdicts) == 3
    fits = [v.fit for v in verdicts]
    assert fits.count("yes") == 2
    # The garbage pass yields a near-empty Verdict (fit stays None).
    assert fits.count(None) == 1


def test_classify_multi_pass_n_passes_must_be_positive():
    """n_passes < 1 is a programming error."""
    import pytest
    with pytest.raises(ValueError, match="n_passes"):
        classify_multi_pass(
            jobs=[_job()],
            prompt_builder=lambda jobs, seed: "",
            llm_caller=lambda *a, **k: "",
            system_prompt="",
            n_passes=0,
            prompt_version="v1",
            model="m",
        )


def test_classify_multi_pass_raises_when_every_pass_fails():
    """A provider outage must not look like three 'uncertain' votes."""
    import pytest

    from src.gics import LLMUnreachableError

    def failing_llm(*a, **k):
        raise LLMUnreachableError("down")

    with pytest.raises(LLMUnreachableError):
        classify_multi_pass(
            jobs=[_job()],
            prompt_builder=lambda jobs, seed: f"seed={seed}",
            llm_caller=failing_llm,
            system_prompt="S",
            n_passes=3,
            prompt_version="v1",
            model="m",
        )


def test_classify_multi_pass_raises_when_every_answer_is_empty():
    import pytest

    from src.gics import LLMUnreachableError

    with pytest.raises(LLMUnreachableError):
        classify_multi_pass(
            jobs=[_job()],
            prompt_builder=lambda jobs, seed: f"seed={seed}",
            llm_caller=lambda *a, **k: "   ",
            system_prompt="S",
            n_passes=2,
            prompt_version="v1",
            model="m",
        )


def test_classify_multi_pass_keeps_successful_verdicts_when_one_pass_fails():
    from src.gics import LLMUnreachableError

    def flaky_llm(system, user, **kwargs):
        if user == "seed=1":
            raise LLMUnreachableError("one pass down")
        return json.dumps([
            {"index": 0, "code": 40203020, "fit": "yes", "fit_confidence": 0.9}
        ])

    verdicts = classify_multi_pass(
        jobs=[_job()],
        prompt_builder=lambda jobs, seed: f"seed={seed}",
        llm_caller=flaky_llm,
        system_prompt="S",
        n_passes=3,
        prompt_version="v1",
        model="m",
    )
    assert len(verdicts) == 2
    assert all(v.fit == "yes" for v in verdicts)


def test_classify_multi_pass_forwards_pass_offset_and_temperature():
    """Escalation calls must not overwrite pass 1 and should vary sampling."""
    seen = []

    def recording_llm(system, user, **kwargs):
        seen.append((kwargs.get("seed"), kwargs.get("temperature")))
        return json.dumps([
            {"index": 0, "code": 40203020, "fit": "yes", "fit_confidence": 0.9}
        ])

    verdicts = classify_multi_pass(
        jobs=[_job()],
        prompt_builder=lambda jobs, seed: f"seed={seed}",
        llm_caller=recording_llm,
        system_prompt="S",
        n_passes=2,
        prompt_version="v1",
        model="m",
        base_seed=2,
        pass_offset=1,
        temperature=0.7,
    )
    assert sorted(v.pass_number for v in verdicts) == [2, 3]
    assert all(temp == 0.7 for _, temp in seen)
    assert sorted(seed for seed, _ in seen) == [2, 3]


# --- batched parsing / caller ----------------------------------------------


def test_build_verdicts_from_response_maps_each_index():
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([
        {"index": 1, "code": 60101010, "fit": "no", "confidence": 0.8},
        {"index": 0, "code": 40203020, "fit": "yes", "confidence": 0.9},
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=2, pass_number=2,
        prompt_version="v1", model="m", seed=2,
    )
    assert parsed[0] is not None and parsed[0].gics_code == 40203020
    assert parsed[1] is not None and parsed[1].gics_code == 60101010
    assert all(v.pass_number == 2 for v in parsed if v is not None)


def test_build_verdicts_accepts_a_complete_one_based_response():
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([
        {"index": 1, "code": 40203020, "fit": "yes"},
        {"index": 2, "code": 60101010, "fit": "no"},
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=2, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed[0] is not None and parsed[0].gics_code == 40203020
    assert parsed[1] is not None and parsed[1].gics_code == 60101010


def test_build_verdicts_uses_position_when_indices_are_absent():
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([
        {"code": 40203020, "fit": "yes"},
        {"code": 60101010, "fit": "no"},
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=2, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed[0] is not None and parsed[0].gics_code == 40203020
    assert parsed[1] is not None and parsed[1].gics_code == 60101010


def test_build_verdicts_from_response_missing_index_is_none():
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([{"index": 0, "code": 40203020, "fit": "yes"}])
    parsed = build_verdicts_from_response(
        raw, n_jobs=2, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed[0] is not None
    assert parsed[1] is None


def test_build_verdicts_does_not_shift_partial_one_based_response():
    """Only a complete unique permutation 1..N shifts. Partial [1,2] for 3
    jobs is ambiguous (truncated 1-based vs 0-based missing job 0), so all
    slots stay None instead of being mis-assigned."""
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([
        {"index": 1, "code": 40203020, "fit": "yes"},
        {"index": 2, "code": 60101010, "fit": "no"},
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=3, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed == [None, None, None]


def test_build_verdicts_maps_0_based_when_zero_is_present():
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([
        {"index": 1, "code": 60101010, "fit": "no"},
        {"index": 0, "code": 40203020, "fit": "yes"},
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=3, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed[0] is not None and parsed[0].gics_code == 40203020
    assert parsed[1] is not None and parsed[1].gics_code == 60101010
    assert parsed[2] is None


def test_build_verdicts_duplicate_indices_do_not_overwrite_or_mis_map():
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([
        {"index": 0, "code": 40203020, "fit": "yes"},
        {"index": 0, "code": 60101010, "fit": "no"},
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=2, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed == [None, None]

    # Duplicate 1-based-looking set is not a unique permutation; not shifted.
    raw_dup_1 = json.dumps([
        {"index": 1, "code": 40203020, "fit": "yes"},
        {"index": 1, "code": 60101010, "fit": "no"},
    ])
    parsed_dup_1 = build_verdicts_from_response(
        raw_dup_1, n_jobs=2, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed_dup_1 == [None, None]


def test_build_verdicts_validates_gics_against_reference_catalogue():
    from src.multi_pass import build_verdicts_from_response

    raw = json.dumps([
        {"index": 0, "code": 99999999, "fit": "yes", "confidence": 0.9},
        {"index": 1, "code": 40203020, "fit": "yes", "confidence": 0.9},
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=2, pass_number=1,
        prompt_version="v1", model="m", seed=1,
    )
    assert parsed[0] is not None and parsed[0].gics_code is None
    assert parsed[1] is not None and parsed[1].gics_code == 40203020


def test_build_verdict_malformed_fields_never_raise():
    """Out-of-range GICS, bad confidences and odd shapes degrade gracefully."""
    raw = json.dumps([{
        "index": 0,
        "code": 999_999_999,
        "fit": "maybe",
        "fit_confidence": 4.2,
        "confidence": -0.1,
        "role_relevant": "false",
        "violated_filters": "not-a-list",
        "key_signals": "oops",
    }])
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1)
    assert v.gics_code is None
    assert v.fit == "maybe"
    assert v.fit_confidence is None
    assert v.gics_confidence is None
    assert v.role_relevant is False
    assert v.violated_filters == []


def test_build_verdict_parses_new_semantic_fields():
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "confidence": 0.9,
        "role_relevant": True,
        "role_relevance_confidence": 0.85,
        "role_type": " risk ",
        "seniority": "intern",
        "location_format_match": True,
        "fit": "yes",
        "fit_confidence": 0.85,
        "reasoning": "risk rotation at an investment bank",
    }])
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1)
    assert v.role_type == "risk"
    assert v.seniority == "intern"
    assert v.location_format_match is True


def test_verdict_evidence_hallucination_is_dropped_and_fit_preserved():
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "confidence": 0.9,
        "role_relevant": True,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [
            {"index": 0, "evidence": "Must speak fluent Cantonese"},
        ],
    }])
    filters = ["Reject if fluent Cantonese is required."]
    v = build_verdict_from_response(
        raw, 0, "v1", "m", seed=1, filters=filters,
        source_text="Equity Research Intern\nBuild models and write notes.",
    )
    assert v.violated_filters == []
    assert v.fit == "yes"


def test_verdict_evidence_grounded_quote_survives_normalization():
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "confidence": 0.9,
        "role_relevant": True,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [
            {"index": 0, "evidence": "Native Cantonese is required"},
        ],
    }])
    filters = ["Reject if fluent Cantonese is required."]
    v = build_verdict_from_response(
        raw, 0, "v1", "m", seed=1, filters=filters,
        source_text="Analyst\nNative Cantonese required for client coverage.",
    )
    assert len(v.violated_filters) == 1
    assert v.fit == "no"


def test_classify_multi_pass_grounds_evidence_against_job_text():
    job = {
        "company": "GS",
        "title": "Equity Research Intern",
        "description": "Build financial models and write equity notes.",
    }
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "confidence": 0.9,
        "role_relevant": True,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [
            {"index": 0, "evidence": "Fluent Cantonese required"},
        ],
    }])
    verdicts = classify_multi_pass(
        jobs=[job],
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=lambda *a, **k: raw,
        system_prompt="S",
        n_passes=1,
        prompt_version="v1",
        model="m",
        filters=["Reject if fluent Cantonese is required."],
    )
    assert verdicts[0].violated_filters == []
    assert verdicts[0].fit == "yes"


def test_classify_multi_pass_batch_uses_one_call_for_two_jobs():
    from src.multi_pass import classify_multi_pass_batch

    calls = []

    def caller(system, user, **kwargs):
        calls.append(1)
        n_jobs = int(user.split("=")[1])
        return json.dumps([
            {"index": i, "code": 40203020, "fit": "yes", "confidence": 0.9}
            for i in range(n_jobs)
        ])

    per_job = classify_multi_pass_batch(
        jobs=[_job("GS"), _job("MS")],
        prompt_builder=lambda jobs, seed: f"JOBS={len(jobs)}",
        llm_caller=caller,
        system_prompt="S",
        n_passes=1,
        prompt_version="v1",
        model="m",
    )
    assert calls == [1]
    assert len(per_job) == 2
    assert all(len(verdicts) == 1 for verdicts in per_job)
    assert all(v.pass_number == 1 for vs in per_job for v in vs)


def test_classify_multi_pass_batch_raises_on_unparseable_batch():
    import pytest

    from src.gics import LLMUnreachableError
    from src.multi_pass import classify_multi_pass_batch

    with pytest.raises(LLMUnreachableError):
        classify_multi_pass_batch(
            jobs=[_job("GS"), _job("MS")],
            prompt_builder=lambda jobs, seed: "P",
            llm_caller=lambda *a, **k: "not json",
            system_prompt="S",
            n_passes=1,
            prompt_version="v1",
            model="m",
        )


def test_evidence_grounding_rejects_stitched_and_empty_quotes():
    from src.multi_pass import evidence_grounded

    source = "Fluent English required. Cantonese cuisine near office."
    assert not evidence_grounded("Fluent Cantonese required", source)
    assert not evidence_grounded("", source)
    assert evidence_grounded(
        "Native Cantonese required", "Native Cantonese is required."
    )
    assert evidence_grounded(
        "Fluent English required ... Cantonese cuisine",
        "Fluent English required. Near our office: Cantonese cuisine.",
    )


def test_empty_filter_evidence_is_dropped_when_source_is_present():
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "confidence": 0.9,
        "role_relevant": True,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [{"index": 0, "evidence": ""}],
    }])
    v = build_verdict_from_response(
        raw, 0, "v1", "m", seed=1,
        filters=["Reject sales roles."],
        source_text="Analyst\nEquity research role; no sales targets.",
    )
    assert v.violated_filters == []
    assert v.fit == "yes"


def test_grounding_handles_cjk_negation_and_long_quotes():
    from src.multi_pass import evidence_grounded

    assert evidence_grounded("精通粤语", "岗位要求：精通粤语及普通话。")
    assert evidence_grounded(
        "具备CFA（或CPA）资格", "任职要求：具备CFA（或CPA）资格，有相关经验优先。"
    )
    # Negation must not be stripped.
    assert not evidence_grounded(
        "Cantonese required", "Cantonese is not required for this role."
    )
    # Long verbatim quote survives (grounding runs before 300-char storage cut).
    long_quote = "word " * 120
    long_quote = long_quote.strip()
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "confidence": 0.9,
        "role_relevant": True,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [{"index": 0, "evidence": long_quote}],
    }])
    v = build_verdict_from_response(
        raw, 0, "v1", "m", seed=1,
        filters=["Reject test rule."],
        source_text=f"Posting text: {long_quote} end.",
    )
    assert len(v.violated_filters) == 1
