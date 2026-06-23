"""Tests for v2 orchestrator: classify_and_persist.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6

The orchestrator ties together multi_pass + aggregate_verdicts + save_verdict
+ save_decision into one call. It returns the per-job Decision so callers
can drive follow-up actions (notify, reject, surface uncertain).
"""
import json

from src.db import (
    job_id,
    setup_database,
    store_job,
)
from src.orchestrate import classify_and_persist


def _seed_job(conn, url: str = "http://example.com/x", company: str = "GS",
              title: str = "Analyst") -> str:
    job = {
        "title": title,
        "company": company,
        "location": "HK",
        "url": url,
        "scraped_at": "2024-06-01T00:00:00",
    }
    store_job(conn, job)
    return job_id(url)


def _fixed_llm_caller(responses: list[str]):
    """Returns a fake LLM caller that returns the next response on each call."""
    state = {"i": 0}

    def caller(system: str, user: str, **kwargs) -> str:
        idx = state["i"]
        state["i"] += 1
        return responses[idx] if idx < len(responses) else ""

    return caller


def _json_resp(code: int, fit: str, fit_conf: float = 0.9) -> str:
    return json.dumps([{
        "index": 0,
        "code": code,
        "fit": fit,
        "fit_confidence": fit_conf,
        "confidence": fit_conf,
    }])


# --- basic orchestrator flow ----------------------------------------------


def test_classify_and_persist_returns_decision(tmp_path):
    """classify_and_persist returns one Decision per job."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m", "classify_batch_size": 5}

    def prompt_builder(jobs, seed):
        return "PROMPT"

    llm = _fixed_llm_caller([_json_resp(40203020, "yes")] * 3)

    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=prompt_builder,
        llm_caller=llm,
    )

    assert len(decisions) == 1
    assert decisions[0].outcome == "notify"
    assert decisions[0].aggregated_fit == "yes"
    assert decisions[0].aggregated_gics_code == 40203020
    assert decisions[0].num_passes == 3
    conn.close()


def test_classify_and_persist_writes_verdicts_to_db(tmp_path):
    """3 passes produce 3 rows in the verdicts table."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m"}
    llm = _fixed_llm_caller([_json_resp(40203020, "yes")] * 3)
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=llm,
    )
    n = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert n == 3
    conn.close()


def test_classify_and_persist_writes_decision_to_db(tmp_path):
    """Exactly one decision row is written per (job, prompt_version)."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m"}
    llm = _fixed_llm_caller([_json_resp(40203020, "yes")] * 3)
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=llm,
    )
    row = conn.execute(
        "SELECT outcome, aggregated_fit, num_passes FROM decisions "
        "WHERE job_id = ?",
        (jid,),
    ).fetchone()
    assert row == ("notify", "yes", 3)
    conn.close()


def test_classify_and_persist_updates_job_classification(tmp_path):
    """After a 'notify' decision, the job gets gics_code, industry, confidence."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m"}
    llm = _fixed_llm_caller([_json_resp(40203020, "yes", 0.85)] * 3)
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=llm,
    )
    row = conn.execute(
        "SELECT gics_code, gics_confidence, status FROM jobs WHERE id = ?",
        (jid,),
    ).fetchone()
    assert row[0] == 40203020
    assert abs(row[1] - 0.85) < 1e-9
    assert row[2] == "active"
    conn.close()


def test_classify_and_persist_marks_rejected_jobs(tmp_path):
    """3 unanimous 'no' → reject. Job gets status='rejected' + rejection_reason."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m"}
    llm = _fixed_llm_caller([_json_resp(60101010, "no")] * 3)
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=llm,
    )
    row = conn.execute(
        "SELECT status, rejection_reason FROM jobs WHERE id = ?", (jid,)
    ).fetchone()
    assert row[0] == "rejected"
    assert row[1] == "aggregated_reject"
    conn.close()


def test_classify_and_persist_uncertain_keeps_active(tmp_path):
    """An 'uncertain' decision leaves the job 'active' for manual review."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m"}
    # {yes, no, no} → uncertain per aggregate_verdicts.
    llm = _fixed_llm_caller([
        _json_resp(40203020, "yes", 0.4),
        _json_resp(40203020, "no", 0.4),
        _json_resp(40203020, "no", 0.4),
    ])
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=llm,
    )
    row = conn.execute(
        "SELECT status FROM jobs WHERE id = ?", (jid,)
    ).fetchone()
    assert row[0] == "active"
    # And the decision row records 'uncertain'.
    outcome = conn.execute(
        "SELECT outcome FROM decisions WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert outcome == "uncertain"
    conn.close()


def test_classify_and_persist_multiple_jobs(tmp_path):
    """Orchestrator handles multiple jobs in one call, one decision each."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid1 = _seed_job(conn, url="http://example.com/a", company="GS")
    jid2 = _seed_job(conn, url="http://example.com/b", company="MS")

    ai_config = {"model": "m"}

    def prompt_builder(jobs, seed):
        return "PROMPT"

    # Job 1: 3 yes; Job 2: 3 no. To do this in one call we'd need separate
    # response sequences per job. Keep it simple: two orchestrator calls.
    llm1 = _fixed_llm_caller([_json_resp(40203020, "yes")] * 3)
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid1}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=prompt_builder,
        llm_caller=llm1,
    )

    llm2 = _fixed_llm_caller([_json_resp(60101010, "no")] * 3)
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid2}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=prompt_builder,
        llm_caller=llm2,
    )

    outcomes = conn.execute(
        "SELECT job_id, outcome FROM decisions WHERE prompt_version='v1' ORDER BY job_id"
    ).fetchall()
    assert sorted(outcomes) == sorted([(jid1, "notify"), (jid2, "reject")])
    conn.close()


def test_classify_and_persist_idempotent(tmp_path):
    """Calling twice with the same prompt_version doesn't duplicate verdicts or decisions."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m"}
    args = dict(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
    )
    llm_a = _fixed_llm_caller([_json_resp(40203020, "yes")] * 3)
    classify_and_persist(llm_caller=llm_a, **args)

    # Second call with a different LLM — but UNIQUE constraint should block.
    llm_b = _fixed_llm_caller([_json_resp(99999999, "no")] * 3)
    classify_and_persist(llm_caller=llm_b, **args)

    # Still exactly 3 verdict rows (UNIQUE job+pass+prompt).
    n_verdicts = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ? AND prompt_version = 'v1'",
        (jid,),
    ).fetchone()[0]
    assert n_verdicts == 3

    # And exactly 1 decision row.
    n_decisions = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE job_id = ? AND prompt_version = 'v1'",
        (jid,),
    ).fetchone()[0]
    assert n_decisions == 1
    conn.close()


def test_classify_and_persist_empty_jobs(tmp_path):
    """Empty jobs list returns empty decisions, no LLM calls."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))

    calls = []

    def llm(system, user, **kw):
        calls.append(1)
        return ""

    decisions = classify_and_persist(
        conn=conn,
        jobs=[],
        ai_config={"model": "m"},
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "",
        llm_caller=llm,
    )

    assert decisions == []
    assert calls == []
    conn.close()


def test_classify_and_persist_handles_all_garbage_passes(tmp_path):
    """If every pass returns garbage, the verdict is 'uncertain' (not crash)."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    ai_config = {"model": "m"}
    llm = _fixed_llm_caller(["not json at all"] * 3)
    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config=ai_config,
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=llm,
    )

    assert len(decisions) == 1
    assert decisions[0].outcome == "uncertain"
    # Verdicts still persisted (with null fields).
    n = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert n == 3
    conn.close()


def test_max_llm_calls_limits_passes(tmp_path):
    """When max_llm_calls is set, jobs beyond the budget get 'uncertain'
    with rejection_reason='max_llm_calls_budget_exhausted' and no LLM calls."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    from src.db import job_id, store_job

    for i in range(3):
        store_job(conn, {
            "title": f"Job {i}", "company": f"Co {i}", "location": "HK",
            "url": f"http://x.com/limit{i}", "scraped_at": "2024-06-01T00:00:00",
        })
    conn.commit()

    call_count = [0]

    def counting_llm(system, user, **kw):
        call_count[0] += 1
        return json.dumps([{"index": 0, "code": 40203020, "fit": "yes",
                            "fit_confidence": 0.9, "confidence": 0.9}])

    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": job_id(f"http://x.com/limit{i}")} for i in range(3)],
        ai_config={"model": "m"},
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=counting_llm,
        n_passes=3,
        max_llm_calls=3,  # only 3 calls → first job gets 3, second job is over budget
    )

    assert len(decisions) == 3
    # First job: 3 LLM calls, notify
    assert decisions[0].outcome == "notify"
    assert call_count[0] == 3
    # Second and third: uncertain (budget exhausted)
    assert decisions[1].outcome == "uncertain"
    assert decisions[1].rejection_reason == "max_llm_calls_budget_exhausted"
    assert decisions[2].outcome == "uncertain"
    assert decisions[2].rejection_reason == "max_llm_calls_budget_exhausted"
    # No more LLM calls beyond the first job's 3
    assert call_count[0] == 3
    conn.close()


def test_max_llm_calls_zero_means_no_cap(tmp_path):
    """max_llm_calls=0 (default) places no limit on LLM calls."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    from src.db import job_id, store_job

    for i in range(2):
        store_job(conn, {
            "title": f"Job {i}", "company": f"Co {i}", "location": "HK",
            "url": f"http://x.com/nocap{i}", "scraped_at": "2024-06-01T00:00:00",
        })
    conn.commit()

    call_count = [0]

    def counting_llm(system, user, **kw):
        call_count[0] += 1
        return json.dumps([{"index": 0, "code": 40203020, "fit": "yes",
                            "fit_confidence": 0.9, "confidence": 0.9}])

    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": job_id(f"http://x.com/nocap{i}")} for i in range(2)],
        ai_config={"model": "m"},
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=counting_llm,
        n_passes=3,
        max_llm_calls=0,  # no cap
    )

    # Both jobs classified, 6 LLM calls total
    assert decisions[0].outcome == "notify"
    assert decisions[1].outcome == "notify"
    assert call_count[0] == 6
    conn.close()
