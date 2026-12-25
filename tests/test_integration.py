"""Integration test for classify_and_persist end-to-end.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#11.3

Unlike the unit tests in test_orchestrate.py (which mock individual
components), this test runs the FULL orchestrator with a realistic
mocked LLM and asserts correct DB state across all tables:

  - jobs table: gics_code, gics_confidence, status, rejection_reason updated
  - verdicts table: 3 rows per job (one per pass)
  - decisions table: 1 row per job with aggregated outcome

The LLM returns a mix of results across passes to exercise the vote
aggregator: two "yes" + one "no" for the accepted job, and three "no"
for the rejected job.
"""
import json

from src.db import (
    job_id,
    setup_database,
    store_job,
)
from src.orchestrate import classify_and_persist


def _make_mixed_llm(responses: list[str]):
    """Fake LLM that returns different responses per call."""
    state = {"i": 0}

    def caller(system: str, user: str, **kwargs) -> str:
        idx = state["i"]
        state["i"] += 1
        return responses[idx] if idx < len(responses) else ""

    return caller, state


def _json_resp(code: int | None, fit: str, conf: float = 0.9) -> str:
    return json.dumps([{
        "index": 0,
        "code": code if code is not None else "UNKNOWN",
        "fit": fit,
        "fit_confidence": conf,
        "confidence": conf,
    }])


# --- Full integration scenario ---------------------------------------------


def test_end_to_end_two_jobs(tmp_path):
    """Full orchestrator run with 2 jobs: one passes (notify), one fails
    (reject). Asserts correct DB state across all 4 tables."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))

    # Seed two jobs.
    for i, url in enumerate(["http://x.com/a", "http://x.com/b"]):
        store_job(conn, {
            "title": f"Job {i}",
            "company": f"Company {i}",
            "location": "HK",
            "url": url,
            "scraped_at": "2024-06-01T00:00:00",
        })
    conn.commit()

    jid_a = job_id("http://x.com/a")
    jid_b = job_id("http://x.com/b")

    # Job A: three yes → notify (unanimous yes)
    # Job B: three no → reject (unanimous no)
    responses = [
        _json_resp(40203020, "yes", 0.9),     # A, pass 1
        _json_resp(40203020, "yes", 0.9),     # A, pass 2
        _json_resp(40203020, "yes", 0.9),     # A, pass 3
        _json_resp(40301010, "no",  0.95),    # B, pass 1
        _json_resp(40301010, "no",  0.95),    # B, pass 2
        _json_resp(40301010, "no",  0.95),    # B, pass 3
    ]
    llm, state = _make_mixed_llm(responses)

    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": jid_a}, {"id": jid_b}],
        ai_config={"model": "mock"},
        prompt_version="v1",
        model="mock-v1",
        prompt_builder=lambda jobs, seed: "PROMPT",
        llm_caller=llm,
    )

    # --- orchestrator returned correct decisions ---
    assert len(decisions) == 2
    assert decisions[0].outcome == "notify"
    assert decisions[0].aggregated_gics_code == 40203020
    assert decisions[1].outcome == "reject"
    assert decisions[1].aggregated_gics_code == 40301010

    # --- LLM was called 6 times (3 per job) ---
    assert state["i"] == 6

    # --- DB: jobs table updated ---
    row_a = conn.execute(
        "SELECT gics_code, gics_confidence, status FROM jobs WHERE id = ?",
        (jid_a,),
    ).fetchone()
    assert row_a[0] == 40203020
    assert row_a[2] == "approved"

    row_b = conn.execute(
        "SELECT gics_code, status, rejection_reason FROM jobs WHERE id = ?",
        (jid_b,),
    ).fetchone()
    assert row_b[0] == 40301010
    assert row_b[1] == "rejected"
    assert row_b[2] == "aggregated_reject"

    # --- DB: verdicts table has 3 rows per job ---
    n_v_a = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ?", (jid_a,)
    ).fetchone()[0]
    n_v_b = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ?", (jid_b,)
    ).fetchone()[0]
    assert n_v_a == 3
    assert n_v_b == 3

    # --- DB: decisions table has 1 row per job ---
    dec_a = conn.execute(
        "SELECT outcome, aggregated_fit, aggregated_gics_code FROM decisions "
        "WHERE job_id = ? AND prompt_version = 'v1'",
        (jid_a,),
    ).fetchone()
    # setup_database sets row_factory = sqlite3.Row, so compare as a tuple.
    assert tuple(dec_a) == ("notify", "yes", 40203020)

    dec_b = conn.execute(
        "SELECT outcome, rejection_reason FROM decisions "
        "WHERE job_id = ? AND prompt_version = 'v1'",
        (jid_b,),
    ).fetchone()
    assert dec_b[0] == "reject"

    conn.close()


def test_end_to_end_uncertain_keeps_unknown(tmp_path):
    """A job whose 3 passes return 'maybe' is stored as 'unknown'
    (re-classified on the next run, not notified)."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))

    store_job(conn, {
        "title": "Analyst",
        "company": "Maybe Firm",
        "location": "HK",
        "url": "http://x.com/maybe",
        "scraped_at": "2024-06-01T00:00:00",
    })
    conn.commit()

    jid = job_id("http://x.com/maybe")
    responses = [
        _json_resp(40203020, "maybe", 0.6),
        _json_resp(40203020, "maybe", 0.6),
        _json_resp(40203020, "maybe", 0.6),
    ]
    llm, _ = _make_mixed_llm(responses)

    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config={"model": "mock"},
        prompt_version="v1",
        model="mock-v1",
        prompt_builder=lambda jobs, seed: "PROMPT",
        llm_caller=llm,
    )

    assert decisions[0].outcome == "uncertain"
    # Job status becomes 'unknown' so the next run re-classifies it.
    status = conn.execute(
        "SELECT status FROM jobs WHERE id = ?", (jid,)
    ).fetchone()[0]
    assert status == "unknown"
    # Decision row records 'uncertain'.
    dec = conn.execute(
        "SELECT outcome FROM decisions WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert dec == "uncertain"
    conn.close()


def test_end_to_end_idempotent_re_run(tmp_path):
    """Running classify_and_persist twice on the same job with the same
    prompt_version doesn't duplicate verdicts or decisions."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))

    store_job(conn, {
        "title": "Analyst",
        "company": "Test Co",
        "location": "HK",
        "url": "http://x.com/idem",
        "scraped_at": "2024-06-01T00:00:00",
    })
    conn.commit()

    jid = job_id("http://x.com/idem")
    responses = [_json_resp(40203020, "yes", 0.9)] * 3

    for _ in range(2):
        llm, _ = _make_mixed_llm(responses)
        classify_and_persist(
            conn=conn,
            jobs=[{"id": jid}],
            ai_config={"model": "mock"},
            prompt_version="v1",
            model="mock-v1",
            prompt_builder=lambda jobs, seed: "PROMPT",
            llm_caller=llm,
        )

    # Still exactly 3 verdicts (UNIQUE constraint on job+pass+prompt).
    n_v = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ? AND prompt_version = 'v1'",
        (jid,),
    ).fetchone()[0]
    assert n_v == 3

    # Still exactly 1 decision.
    n_d = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE job_id = ? AND prompt_version = 'v1'",
        (jid,),
    ).fetchone()[0]
    assert n_d == 1
    conn.close()
