"""Golden fixtures test runner.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#11.1

Loads tests/fixtures/golden_jobs.yaml, runs each entry through the
classify_and_persist orchestrator with a MOCKED LLM, and asserts the
aggregated Decision matches the expected categorical outcomes.

The test uses a deterministic mocked LLM: for each golden entry, the
LLM returns the expected fit + gics_code for all 3 passes (so the
aggregator sees unanimous results). The test then asserts:

  - decision.outcome matches expected.outcome
  - decision.aggregated_fit matches expected.fit (when expected.fit is not None)
  - decision.aggregated_gics_code matches expected.gics_code (when not None)
  - decision.num_passes == 3

This is a regression guard: if a future change to the orchestrator,
aggregator, or verdict parser breaks the pipeline, golden tests will
catch it before production.

Per Q&A: the golden set is intentionally small (6 entries in
golden_jobs.yaml). The aggregator's invariants are already covered
exhaustively by Hypothesis property tests in
test_aggregator_properties.py.
"""
import json
from pathlib import Path

import pytest
import yaml

from src.db import (
    job_id,
    setup_database,
    store_job,
)
from src.orchestrate import classify_and_persist


def _load_golden_fixtures() -> list[dict]:
    """Load all entries from golden_jobs.yaml."""
    path = Path(__file__).parent / "fixtures" / "golden_jobs.yaml"
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, list):
        raise ValueError(f"golden_jobs.yaml must be a list, got {type(data)}")
    return data


def _make_mock_llm(fit: str | None, gics_code: int | None):
    """Create a mocked LLM caller that returns the expected fit/gics_code
    for every call. Each call returns a JSON object wrapping the result
    in a list (matching the orchestrator's expected format)."""
    response = json.dumps([{
        "index": 0,
        "code": gics_code if gics_code is not None else "UNKNOWN",
        "fit": fit,
        "fit_confidence": 0.9,
        "confidence": 0.9,
    }])

    state = {"calls": 0}

    def caller(system: str, user: str, **kwargs) -> str:
        state["calls"] += 1
        return response

    return caller, state


def _seed_job(conn, golden: dict) -> str:
    """Insert a job into the DB from a golden fixture. Returns the job id."""
    job = {
        "title": golden["job"]["title"],
        "company": golden["job"]["company"],
        "location": golden["job"]["location"],
        "url": f"http://golden/{golden['job']['company']}/{golden['job']['title']}",
        "description": golden["job"]["description"],
        "scraped_at": "2024-06-01T00:00:00",
    }
    store_job(conn, job)
    return job_id(job["url"])


# --- Load fixtures once at module level -----------------------------------

GOLDEN_FIXTURES = _load_golden_fixtures()


@pytest.mark.parametrize("golden", GOLDEN_FIXTURES, ids=lambda g: g["job"]["company"])
def test_golden_classify_and_persist(golden, tmp_path):
    """Run a golden entry through classify_and_persist and assert the
    aggregated decision matches the expected categorical outcomes."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn, golden)

    expected = golden["expected"]
    llm, state = _make_mock_llm(
        fit=expected.get("fit"),
        gics_code=expected.get("gics_code"),
    )

    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config={"model": "mock"},
        prompt_version="v1",
        model="mock",
        prompt_builder=lambda jobs, seed: "PROMPT",
        llm_caller=llm,
    )

    # 3 LLM calls per job (one per pass).
    assert state["calls"] == 3

    assert len(decisions) == 1
    d = decisions[0]

    # --- categorical assertions ---

    assert d.outcome == expected["outcome"], (
        f"outcome mismatch for {golden['job']['company']}: "
        f"got {d.outcome!r}, expected {expected['outcome']!r}"
    )

    assert d.num_passes == 3

    if expected.get("fit") is not None:
        assert d.aggregated_fit == expected["fit"], (
            f"aggregated_fit mismatch for {golden['job']['company']}: "
            f"got {d.aggregated_fit!r}, expected {expected['fit']!r}"
        )

    if expected.get("gics_code") is not None:
        assert d.aggregated_gics_code == expected["gics_code"], (
            f"aggregated_gics_code mismatch for {golden['job']['company']}: "
            f"got {d.aggregated_gics_code!r}, expected {expected['gics_code']!r}"
        )


@pytest.mark.parametrize("golden", GOLDEN_FIXTURES, ids=lambda g: g["job"]["company"])
def test_golden_persists_verdicts_and_decision(golden, tmp_path):
    """Each golden entry produces 3 verdicts and 1 decision in the DB."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn, golden)
    expected = golden["expected"]
    llm, _ = _make_mock_llm(
        fit=expected.get("fit"),
        gics_code=expected.get("gics_code"),
    )

    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config={"model": "mock"},
        prompt_version="v1",
        model="mock",
        prompt_builder=lambda jobs, seed: "PROMPT",
        llm_caller=llm,
    )
    conn.commit()

    # 3 verdicts for 3 passes.
    n_verdicts = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert n_verdicts == 3

    # 1 decision.
    n_decisions = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert n_decisions == 1

    conn.close()
