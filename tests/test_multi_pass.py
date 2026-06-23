"""Tests for v2 multi-pass LLM caller.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6

The multi-pass caller runs N sequential LLM calls per batch with different
seeds, parses each response into a Verdict, and returns the list of verdicts.
DB persistence is the orchestrator's job (W3).
"""
import json
from typing import Callable

from src.classification_models import Verdict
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
    """Each pass gets a different seed (base_seed + pass_index)."""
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

    assert seeds_used == [10, 11, 12]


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
    """If one pass returns garbage, other passes still produce verdicts."""
    call_count = [0]

    def fake_llm(system: str, user: str, **kwargs) -> str:
        call_count[0] += 1
        if call_count[0] == 2:
            return "totally not JSON"
        return json.dumps([{"index": 0, "code": 40203020, "fit": "yes", "fit_confidence": 0.9}])

    def prompt_builder(jobs: list[dict], seed: int) -> str:
        return "PROMPT"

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
    assert verdicts[0].fit == "yes"
    assert verdicts[1].fit is None  # the garbage pass
    assert verdicts[2].fit == "yes"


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
