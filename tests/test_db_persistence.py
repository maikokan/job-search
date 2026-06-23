"""Tests for v2 DB persistence helpers: save_verdict, save_decision.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#4.2
"""
import json

from src.classification_models import Decision, Verdict
from src.db import (
    decision_id,
    job_id,
    save_decision,
    save_verdict,
    setup_database,
    store_job,
)


def _seed_job(conn, url: str = "http://example.com/persist") -> str:
    """Insert a job and return its id."""
    job = {
        "title": "Analyst",
        "company": "Acme",
        "location": "HK",
        "url": url,
        "scraped_at": "2024-06-01T00:00:00",
    }
    store_job(conn, job)
    return job_id(url)


# --- save_verdict -----------------------------------------------------------


def test_save_verdict_persists_all_fields(tmp_path):
    """save_verdict writes a verdict row with all fields populated."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    v = Verdict(
        pass_number=1,
        fit="yes",
        fit_confidence=0.9,
        role_relevant=True,
        role_type="IB analyst",
        seniority="intern",
        gics_code=40203020,
        gics_confidence=0.85,
        location_format_match=True,
        reasoning="GS is IB",
        key_signals=["global markets"],
        red_flags=[],
        prompt_version="v1",
        model="gpt-4.1-nano",
        seed=42,
    )
    save_verdict(conn, jid, v)

    row = conn.execute(
        "SELECT pass_number, fit, fit_confidence, role_relevant, gics_code, "
        "gics_confidence, prompt_version, model, seed "
        "FROM verdicts WHERE job_id = ?",
        (jid,),
    ).fetchone()
    assert row is not None
    assert row[0] == 1
    assert row[1] == "yes"
    assert row[2] == 0.9
    assert row[3] == 1  # True -> 1
    assert row[4] == 40203020
    assert row[5] == 0.85
    assert row[6] == "v1"
    assert row[7] == "gpt-4.1-nano"
    assert row[8] == 42
    conn.close()


def test_save_verdict_persists_lists_as_json(tmp_path):
    """key_signals and red_flags are stored as JSON arrays."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    v = Verdict(
        pass_number=1,
        key_signals=["a", "b", "c"],
        red_flags=["x"],
        prompt_version="v1",
        model="m",
    )
    save_verdict(conn, jid, v)

    raw = conn.execute(
        "SELECT key_signals, red_flags FROM verdicts WHERE job_id = ?", (jid,)
    ).fetchone()
    assert json.loads(raw[0]) == ["a", "b", "c"]
    assert json.loads(raw[1]) == ["x"]
    conn.close()


def test_save_verdict_is_idempotent(tmp_path):
    """Saving the same (job_id, pass_number, prompt_version) twice is a no-op."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    v = Verdict(pass_number=1, fit="yes", prompt_version="v1", model="m")
    save_verdict(conn, jid, v)
    save_verdict(conn, jid, v)
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM verdicts WHERE job_id = ?", (jid,)).fetchone()[0]
    assert n == 1
    conn.close()


def test_save_verdict_distinct_passes_for_same_job(tmp_path):
    """3 passes for the same job produce 3 rows."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    for i in (1, 2, 3):
        save_verdict(
            conn,
            jid,
            Verdict(pass_number=i, fit="yes", prompt_version="v1", model="m"),
        )
    n = conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = ? AND prompt_version = 'v1'",
        (jid,),
    ).fetchone()[0]
    assert n == 3
    conn.close()


def test_save_verdict_missing_job_id_raises(tmp_path):
    """Saving a verdict with a nonexistent job_id raises IntegrityError."""
    import sqlite3

    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))

    v = Verdict(pass_number=1, prompt_version="v1", model="m")
    try:
        save_verdict(conn, "nonexistent_job_id_xxxxxxxx", v)
        raised = False
    except sqlite3.IntegrityError:
        raised = True
    assert raised, "expected IntegrityError when job_id has no parent row"
    conn.close()


# --- save_decision ----------------------------------------------------------


def test_save_decision_persists_all_fields(tmp_path):
    """save_decision writes a decision row with all fields populated."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    d = Decision(
        outcome="notify",
        aggregated_fit="yes",
        aggregated_gics_code=40203020,
        aggregated_role_relevant=True,
        confidence=0.92,
        rejection_reason=None,
        num_passes=3,
        escalated=False,
    )
    save_decision(conn, jid, d, prompt_version="v1", model="gpt-4.1-nano")

    row = conn.execute(
        "SELECT outcome, aggregated_fit, aggregated_gics_code, "
        "aggregated_role_relevant, confidence, num_passes, escalated, "
        "prompt_version, model "
        "FROM decisions WHERE job_id = ?",
        (jid,),
    ).fetchone()
    assert row[0] == "notify"
    assert row[1] == "yes"
    assert row[2] == 40203020
    assert row[3] == 1  # True -> 1
    assert row[4] == 0.92
    assert row[5] == 3
    assert row[6] == 0  # False -> 0
    assert row[7] == "v1"
    assert row[8] == "gpt-4.1-nano"
    conn.close()


def test_save_decision_is_idempotent_per_prompt_version(tmp_path):
    """Re-saving the same decision for the same prompt_version is a no-op."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    d = Decision(outcome="notify", num_passes=3)
    save_decision(conn, jid, d, prompt_version="v1", model="m")
    save_decision(conn, jid, d, prompt_version="v1", model="m")
    n = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert n == 1
    conn.close()


def test_save_decision_distinct_prompt_versions(tmp_path):
    """Same job can have decisions under different prompt versions."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    for v in ("v1", "v2"):
        save_decision(
            conn, jid, Decision(outcome="notify"), prompt_version=v, model="m"
        )
    n = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert n == 2
    conn.close()


def test_save_decision_rejection_reason_persisted(tmp_path):
    """rejection_reason is stored verbatim."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _seed_job(conn)

    d = Decision(outcome="reject", rejection_reason="role_not_finance_relevant")
    save_decision(conn, jid, d, prompt_version="v1", model="m")

    reason = conn.execute(
        "SELECT rejection_reason FROM decisions WHERE job_id = ?", (jid,)
    ).fetchone()[0]
    assert reason == "role_not_finance_relevant"
    conn.close()


def test_decision_id_helper(tmp_path):
    """decision_id() returns a deterministic sha256-derived id from job_id + prompt_version."""
    a = decision_id("job-abc", "v1")
    b = decision_id("job-abc", "v1")
    c = decision_id("job-abc", "v2")
    d = decision_id("job-xyz", "v1")
    assert a == b
    assert a != c
    assert a != d
    assert len(a) == 16  # sha256[:16], matches job_id()
