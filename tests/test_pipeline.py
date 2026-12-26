"""Pipeline-level behaviour tests.

These are updated to the post-W7 contract: classification is delegated to
``orchestrate.classify_and_persist`` (multi-pass + aggregate_verdicts), so the
old seams this file used to patch — ``src.pipeline.classify_gics_batch``,
``src.pipeline.check_role_relevance`` and ``Pipeline._backfill_consulting_gate``
— no longer exist. The LLM is now stubbed at the real seam,
``src.gics.llm_call``, which the pipeline imports lazily inside
``classify_and_match`` / ``_backfill_orphans``.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.db import job_id, setup_database, store_job
from src.pipeline import Pipeline

# --- helpers ---------------------------------------------------------------


def _validated(
    desired_gics, *, no_ai=False, reject_words=(), filters=(),
    ghosted_after_days=30,
):
    """ValidatedConfig stand-in with a *real* prune config.

    ``Pipeline.run`` reads ``validated.database.prune.interval_hours`` and
    ``validated.database.prune.application.ghosted_after_days``; a bare
    MagicMock cannot be compared with 0.
    """
    validated = MagicMock()
    validated.desired_gics = list(desired_gics)
    validated.reject_words = list(reject_words)
    validated.filters = list(filters)
    validated.no_ai = no_ai
    validated.ai_api_key = "test-key"
    validated.database.prune = SimpleNamespace(
        interval_hours=0,
        approved_days=-1,
        rejected_days=-1,
        unknown_days=-1,
        application=SimpleNamespace(ghosted_after_days=ghosted_after_days),
    )
    return validated


def _llm_json(code, role_relevant, conf=0.95):
    """One JSON object in the shape `multi_pass.build_verdict_from_response`
    parses (the current prompt returns role_relevant instead of fit)."""
    return json.dumps({
        "index": 0,
        "code": code,
        "role_relevant": role_relevant,
        "role_relevance_confidence": conf,
        "confidence": conf,
    })


def _llm_json_fit(code, role_relevant, fit, conf=0.95):
    """A verdict carrying explicit fit + role_relevant."""
    return json.dumps({
        "index": 0,
        "code": code,
        "role_relevant": role_relevant,
        "role_relevance_confidence": conf,
        "fit": fit,
        "fit_confidence": conf,
        "confidence": conf,
    })


def _llm_by_company(responses):
    """LLM stub: pick a canned response by substring match on the prompt."""

    def caller(system, user, **kwargs):
        for needle, payload in responses.items():
            if needle in user:
                return payload
        raise AssertionError(f"unexpected LLM prompt: {user[:200]}")

    return caller


def _config(db_path, *, terms=(), locations=()):
    return {
        "search": {"terms": list(terms), "locations": list(locations)},
        "ai": {
            "model": "m",
            "endpoint": "http://x",
            "classify_batch_size": 5,
            "enrich_batch_size": 5,
        },
        "database": {"path": str(db_path)},
    }


def _seed_approved_orphan(conn, job):
    """Store a job, then promote it to 'approved' with no gics_code.

    That is the cohort `Pipeline._backfill_orphans` selects
    (``status='approved' AND gics_code IS NULL``).
    """
    store_job(conn, job)
    conn.execute(
        "UPDATE jobs SET status='approved', gics_code=NULL WHERE id=?",
        (job_id(job["url"]),),
    )
    conn.commit()


# --- backfill (_backfill_orphans) -----------------------------------------


def test_backfill_llm_reject_marks_orphan_rejected(tmp_path, monkeypatch):
    """Backfill follows the LLM decision: a role the LLM rejects is rejected
    (no hard desired-GICS gate)."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)

    job = {
        "title": "Investment Analyst",
        "company": "Unknown Co",
        "location": "HK",
        "url": "http://example.com/orphan1",
        "description": "A" * 100,
        "scraped_at": "2024-06-01T00:00:00",
    }
    _seed_approved_orphan(conn, job)
    conn.close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json_fit(60101010, False, "no", 0.95),
    )

    validated = _validated([40203020])
    pipe = Pipeline(_config(db_path), validated, no_ai=False, dry_run=False)
    backfill_conn = setup_database(db_path)
    pipe._backfill_orphans(backfill_conn)
    backfill_conn.commit()
    backfill_conn.close()

    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, rejection_reason FROM jobs WHERE id = ?",
        (job_id(job["url"]),),
    ).fetchone()
    conn.close()

    assert row[0] == "rejected", f"Expected rejected, got {row[0]}"
    assert row[1] == "aggregated_reject"


def test_backfill_notify_outside_desired_gics_stays_approved(
    tmp_path, monkeypatch
):
    """A notify verdict is honored even when the GICS code is outside the
    preferred list: GICS is context/preference, not a rejection gate."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Actuarial Analyst",
        "company": "OutsideDesiredCo",
        "location": "HK",
        "url": "http://example.com/orphan-outside",
        "description": "Actuarial risk analysis role. " * 5,
        "scraped_at": "2024-06-01T00:00:00",
    }
    _seed_approved_orphan(conn, job)
    conn.close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json_fit(60101010, True, "yes", 0.95),
    )

    pipe = Pipeline(
        _config(db_path), _validated([40203020]), no_ai=False, dry_run=False
    )
    backfill_conn = setup_database(db_path)
    pipe._backfill_orphans(backfill_conn)
    backfill_conn.commit()
    backfill_conn.close()

    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, gics_code, rejection_reason FROM jobs WHERE id = ?",
        (job_id(job["url"]),),
    ).fetchone()
    conn.close()

    assert row[0] == "approved", f"Expected approved, got {row[0]} ({row[2]})"
    assert row[1] == 60101010
    assert row[2] is None


def test_backfill_passes_through_unknown_with_finance_role(tmp_path, monkeypatch):
    """Orphan with gics_code=UNKNOWN ('UNKNOWN' -> None) and a finance-relevant
    role passes through (kept active) because the LLM said notify."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)

    job = {
        "title": "Investment Analyst",
        "company": "Unknown Co",
        "location": "HK",
        "url": "http://example.com/orphan2",
        "description": "A" * 100,
        "scraped_at": "2024-06-01T00:00:00",
    }
    _seed_approved_orphan(conn, job)
    conn.close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json("UNKNOWN", True, 0.8),
    )

    validated = _validated([40203020])
    pipe = Pipeline(_config(db_path), validated, no_ai=False, dry_run=False)
    backfill_conn = setup_database(db_path)
    pipe._backfill_orphans(backfill_conn)
    backfill_conn.commit()
    backfill_conn.close()

    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, rejection_reason, gics_code FROM jobs WHERE id = ?",
        (job_id(job["url"]),),
    ).fetchone()
    conn.close()

    assert row[0] == "approved", f"Expected kept approved, got {row[0]} rejected with {row[1]}"
    assert row[2] is None


def test_backfill_keeps_re_matched_job_approved(tmp_path, monkeypatch):
    """Orphan jobs that re-classify to a desired_gics code and a relevant role
    stay approved."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)

    job = {
        "title": "IB Analyst",
        "company": "BigBank",
        "location": "HK",
        "url": "http://example.com/orphan3",
        "description": "A" * 100,
        "scraped_at": "2024-06-01T00:00:00",
    }
    _seed_approved_orphan(conn, job)
    conn.close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json(40203020, True, 0.9),
    )

    validated = _validated([40203020])
    pipe = Pipeline(_config(db_path), validated, no_ai=False, dry_run=False)
    backfill_conn = setup_database(db_path)
    pipe._backfill_orphans(backfill_conn)
    backfill_conn.commit()
    backfill_conn.close()

    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, gics_code FROM jobs WHERE id = ?",
        (job_id(job["url"]),),
    ).fetchone()
    conn.close()

    assert row[0] == "approved", f"Expected approved, got {row[0]}"
    assert row[1] == 40203020


def test_backfill_uses_configured_passes_batch_size_and_filters(
    monkeypatch, tmp_path
):
    """_backfill_orphans shares main classification config: n_passes,
    batch_size, custom filters and the system prompt."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "IB Analyst",
        "company": "BigBank",
        "location": "Hong Kong",
        "url": "http://example.com/orphan-config",
        "description": "A detailed investment banking role description. " * 3,
        "scraped_at": "2024-06-01T00:00:00",
    }
    _seed_approved_orphan(conn, job)
    conn.commit()
    conn.close()

    captured = []

    def fake_classify_and_persist(**kwargs):
        captured.append(kwargs)
        return [None] * len(kwargs["jobs"])

    monkeypatch.setattr(
        "src.pipeline.classify_and_persist", fake_classify_and_persist
    )
    monkeypatch.setattr("src.pipeline.load_profile", lambda: {})
    monkeypatch.setattr(
        "src.pipeline.profile_to_prompt_text", lambda profile: "PROFILE"
    )

    cfg = _config(db_path)
    cfg["classification"] = {"n_passes": 2, "batch_size": 7}
    filters = ["Reject if fluent Cantonese is required."]
    pipe = Pipeline(
        cfg,
        _validated([40203020], filters=filters),
        no_ai=False,
        dry_run=False,
    )
    backfill_conn = setup_database(db_path)
    pipe._backfill_orphans(backfill_conn)
    backfill_conn.commit()
    backfill_conn.close()

    assert len(captured) == 1
    call = captured[0]
    assert call["n_passes"] == 2
    assert call["batch_size"] == 7
    assert call["filters"] == filters
    assert "CUSTOM FILTERS" in call["system_prompt"]
    assert "[0] Reject if fluent Cantonese is required." in call["system_prompt"]
    assert call["budget"] is pipe._llm_budget
    prompt = call["prompt_builder"](call["jobs"], 0)
    assert "Location: Hong Kong" in prompt
    assert "Hong Kong, Tokyo" in prompt


def test_backfill_default_off_does_not_run(monkeypatch, tmp_path):
    """Without --backfill, _backfill_orphans is NOT called."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    pipe = Pipeline(
        _config(db_path), _validated([40203010]), no_ai=False, dry_run=False,
        backfill=False,
    )

    called = []
    monkeypatch.setattr(pipe, "_backfill_orphans", lambda c: called.append("orphans"))
    monkeypatch.setattr("src.pipeline.search_all", lambda *a, **k: [])

    pipe.run()

    assert "orphans" not in called, f"Backfill should be off by default; got {called}"


def test_backfill_flag_runs_when_set(monkeypatch, tmp_path):
    """With --backfill, _backfill_orphans IS called."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    pipe = Pipeline(
        _config(db_path), _validated([40203010]), no_ai=False, dry_run=False,
        backfill=True,
    )

    called = []
    monkeypatch.setattr(pipe, "_backfill_orphans", lambda c: called.append("orphans"))
    monkeypatch.setattr("src.pipeline.search_all", lambda *a, **k: [])

    pipe.run()

    assert "orphans" in called, f"Backfill should run with --backfill; got {called}"


# --- no-ai / dry-run -------------------------------------------------------


def test_scrape_outage_raises_so_the_failure_streak_sees_it(monkeypatch, tmp_path):
    """Every term errored -> the run must FAIL, not look like a quiet day.

    A run with no error and no LLM calls is *neutral* for
    ``check_consecutive_failures``, so an outage in which the board throttled
    every term would never raise an alert. The scrape stage therefore raises
    when it produced nothing AND something failed.
    """
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    def fake_search_all(*args, **kwargs):
        stats = kwargs.get("stats")
        if stats is not None:
            stats.term_started()
            stats.term_failed()
        return []

    monkeypatch.setattr("src.pipeline.search_all", fake_search_all)

    pipe = Pipeline(
        _config(db_path, terms=["intern"], locations=["Hong Kong"]),
        _validated([40203010]),
        no_ai=False,
        dry_run=False,
    )
    with pytest.raises(RuntimeError, match="scrape unusable"):
        pipe.run()


def test_partial_scrape_failure_keeps_the_run_going(monkeypatch, tmp_path):
    """One term throttled while the others worked -> the run succeeds, and says so."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    monkeypatch.setattr("src.pipeline.notify_telegram", lambda *a, **k: True)

    def fake_search_all(*args, **kwargs):
        stats = kwargs.get("stats")
        if stats is not None:
            stats.term_started()
            stats.term_degraded()
        return [{
            "title": "Investment Analyst Intern",
            "company": "Acme Capital",
            "location": "Hong Kong",
            "url": "http://example.com/partial",
            "description": "AM internship",
            "scraped_at": "2026-06-25T00:00:00",
        }]

    monkeypatch.setattr("src.pipeline.search_all", fake_search_all)

    from src.observability import RunTracker

    with RunTracker(db_path) as tracker:
        pipe = Pipeline(
            _config(db_path, terms=["intern"], locations=["Hong Kong"]),
            _validated([], no_ai=True),
            no_ai=True,
            dry_run=False,
        )
        pipe.run(run_id=tracker.id)

    import sqlite3

    conn = sqlite3.connect(db_path)
    types = [r[0] for r in conn.execute(
        "SELECT type FROM run_log WHERE run_id = ?", (tracker.id,)
    )]
    partial = conn.execute(
        "SELECT data FROM run_log WHERE run_id = ? AND type = 'scrape.partial'",
        (tracker.id,),
    ).fetchone()[0]
    conn.close()

    assert "scrape.partial" in types, "a partial scrape must be recorded"
    assert '"terms_degraded": 1' in partial
    assert "pipeline.error" not in types, "a partial scrape is not a failed run"


def test_failed_telegram_send_leaves_the_job_un_notified(monkeypatch, tmp_path):
    """A failed send must not mark a job as delivered.

    `notified=1` means "this was already sent"; the row is never offered
    again. Marking a failed send as delivered would be a silent, permanent
    loss, so the job stays at notified=0 and the next run offers it again.
    """
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Investment Analyst Intern",
        "company": "Acme Capital",
        "location": "Hong Kong",
        "url": "http://example.com/failed-send",
        "description": "AM internship",
        "scraped_at": "2026-06-25T00:00:00",
    }
    store_job(conn, job)
    conn.commit()
    jid = job_id(job["url"])

    monkeypatch.setattr("src.pipeline.notify_telegram", lambda *a, **k: False)

    pipe = Pipeline(
        _config(db_path, terms=["intern"], locations=["Hong Kong"]),
        _validated([], no_ai=True),
        no_ai=True,
        dry_run=False,
    )
    matched, unknowns = pipe.notify([{**job, "id": jid}], conn=conn)

    assert matched == [], "a job that was not sent is not a notified job"
    assert unknowns == []
    row = conn.execute(
        "SELECT notified, notification_pending FROM jobs WHERE id=?", (jid,)
    ).fetchone()
    assert row["notified"] == 0, "a failed send must not be recorded as delivered"
    assert row["notification_pending"] == 1, "a failed send must be retried"


def test_no_ai_skips_gics_and_enrich(monkeypatch, tmp_path):
    """--no-ai skips classify and enrich entirely."""
    """--no-ai skips classify and enrich entirely."""
    db_path = str(tmp_path / "jobs.db")
    classify_called = [False]
    enrich_called = [False]
    monkeypatch.setattr(
        "src.pipeline.classify_and_persist",
        lambda *a, **k: classify_called.__setitem__(0, True),
    )
    monkeypatch.setattr(
        "src.pipeline.enrich_batch",
        lambda *a, **k: enrich_called.__setitem__(0, True),
    )
    monkeypatch.setattr("src.pipeline.notify_telegram", lambda *a, **k: True)
    monkeypatch.setattr(
        "src.pipeline.search_all",
        lambda *a, **k: [{
            "title": "Investment Analyst Intern",
            "company": "Acme Capital",
            "location": "Hong Kong",
            "url": "http://example.com/noai",
            "description": "AM internship",
            "scraped_at": "2026-06-25T00:00:00",
        }],
    )

    pipe = Pipeline(
        _config(db_path, terms=["intern"], locations=["Hong Kong"]),
        _validated([], no_ai=True),
        no_ai=True,
        dry_run=False,
    )
    pipe.run()

    assert not classify_called[0], "GICS should be skipped with --no-ai"
    assert not enrich_called[0], "Enrich should be skipped with --no-ai"
    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, notified FROM jobs WHERE id = ?",
        (job_id("http://example.com/noai"),),
    ).fetchone()
    conn.close()
    assert row["status"] == "approved", "no-AI stored jobs must be approved"
    assert row["notified"] == 1


def test_dry_run_has_zero_db_mutations(monkeypatch, tmp_path):
    """--dry-run must not store/classify/notify/ghost/prune or write anything."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    old_ts = (
        datetime.datetime.now() - datetime.timedelta(days=60)
    ).isoformat()

    # Seeded rows that a normal run would ghost or prune.
    applied = {
        "title": "Old Applied Job",
        "company": "AppliedCo",
        "location": "Hong Kong",
        "url": "http://example.com/dry-applied",
        "description": "An old applied role description.",
        "scraped_at": old_ts,
    }
    store_job(conn, applied)
    applied_id = job_id(applied["url"])
    conn.execute(
        "UPDATE jobs SET application_status='applied', applied_at=? "
        "WHERE id=?",
        ((datetime.datetime.now() - datetime.timedelta(days=90)).date().isoformat(), applied_id),
    )
    rejected = {
        "title": "Old Rejected Job",
        "company": "RejectedCo",
        "location": "Hong Kong",
        "url": "http://example.com/dry-rejected",
        "description": "An old rejected role description.",
        "scraped_at": old_ts,
    }
    store_job(conn, rejected)
    rejected_id = job_id(rejected["url"])
    conn.execute(
        "UPDATE jobs SET status='rejected', rejection_reason='aggregated_reject' "
        "WHERE id=?",
        (rejected_id,),
    )
    conn.commit()
    before_jobs = conn.execute(
        "SELECT id, status, application_status, notified FROM jobs ORDER BY id"
    ).fetchall()
    before_state = conn.execute("SELECT key, value FROM state ORDER BY key").fetchall()
    conn.close()

    called = {"llm": [], "notify": [], "store": [], "backfill": []}
    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: called["llm"].append(1) or _llm_json(40203010, True),
    )
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda *a, **k: called["notify"].append(1) or True,
    )
    monkeypatch.setattr(
        "src.pipeline.store_job",
        lambda *a, **k: called["store"].append(1) or True,
    )
    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions",
        lambda *a, **k: called["backfill"].append(1) or 0,
    )
    monkeypatch.setattr(
        "src.pipeline.search_all",
        lambda *a, **k: [{
            "title": "New Dry Run Job",
            "company": "NewCo",
            "location": "Hong Kong",
            "url": "http://example.com/dry-new",
            "description": "A new job description for the dry-run preview.",
        }],
    )

    validated = _validated([], filters=[], ghosted_after_days=30)
    validated.database.prune.interval_hours = 0
    validated.database.prune.rejected_days = 0
    validated.database.prune.unknown_days = 0
    pipe = Pipeline(
        _config(db_path, terms=["intern"], locations=["Hong Kong"]),
        validated,
        no_ai=False,
        dry_run=True,
    )
    pipe.run()

    assert called["llm"] == [], "dry-run must not classify"
    assert called["notify"] == [], "dry-run must not notify"
    assert called["store"] == [], "dry-run must not store"
    assert called["backfill"] == [], "dry-run must not fetch descriptions"

    conn = setup_database(db_path)
    after_jobs = conn.execute(
        "SELECT id, status, application_status, notified FROM jobs ORDER BY id"
    ).fetchall()
    after_state = conn.execute("SELECT key, value FROM state ORDER BY key").fetchall()
    new_exists = conn.execute(
        "SELECT 1 FROM jobs WHERE id = ?",
        (job_id("http://example.com/dry-new"),),
    ).fetchone()
    conn.close()

    assert [tuple(r) for r in after_jobs] == [tuple(r) for r in before_jobs]
    assert [tuple(r) for r in after_state] == [tuple(r) for r in before_state]
    assert new_exists is None, "dry-run must not insert scraped jobs"
    statuses = {row[0]: row[1:] for row in after_jobs}
    assert statuses[applied_id][1] == "applied", "dry-run must not ghost"
    assert rejected_id in statuses, "dry-run must not prune"


# --- role-relevance gate (now inside the multi-pass verdict) ---------------


def test_consulting_role_irrelevant_rejected(monkeypatch, tmp_path):
    """A 20202020-company job whose role is not finance-relevant is rejected.

    Gensler interior design at a research/consulting-classified firm passes
    the GICS gate but the LLM's role_relevant=False verdict makes the
    aggregated outcome 'reject'.
    """
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json(20202020, False, 0.95),
    )

    pipe = Pipeline(_config(db_path), _validated([20202020]), no_ai=False, dry_run=False)

    job = {
        "title": "Student Internship - Interiors - Hong Kong",
        "company": "Gensler",
        "location": "Hong Kong",
        "url": "http://example.com/gensler",
        "description": "Interior design assignments",
    }
    job["id"] = job_id(job["url"])  # production sets this in _deduplicate()
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    row = conn.execute(
        "SELECT status, rejection_reason FROM jobs WHERE id = ?",
        (job_id(job["url"]),),
    ).fetchone()
    conn.close()

    assert matched == [], f"Interior design job should not have matched, got {matched}"
    assert row[0] == "rejected", f"Expected rejected, got {row[0]}"
    assert row[1] == "aggregated_reject"


def test_consulting_role_relevant_kept(monkeypatch, tmp_path):
    """20202020 job with a finance-adjacent role is kept (e.g. restructuring)."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json(20202020, True, 0.9),
    )

    pipe = Pipeline(_config(db_path), _validated([20202020]), no_ai=False, dry_run=False)

    job = {
        "title": "Intern - Restructuring Advisory",
        "company": "Interpath",
        "location": "Hong Kong",
        "url": "http://example.com/interpath",
        "description": "Restructuring and advisory work",
    }
    job["id"] = job_id(job["url"])  # production sets this in _deduplicate()
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    conn.close()

    assert len(matched) == 1, f"Restructuring advisory should match, got {matched}"
    assert matched[0]["title"] == "Intern - Restructuring Advisory"


def test_non_consulting_job_passes_role_gate(monkeypatch, tmp_path):
    """A non-consulting (asset management) job with a finance role matches."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json(40203010, True, 0.95),
    )

    pipe = Pipeline(_config(db_path), _validated([40203010]), no_ai=False, dry_run=False)

    job = {
        "title": "Investment Analyst Intern",
        "company": "BlackRock",
        "location": "Hong Kong",
        "url": "http://example.com/blackrock",
        "description": "AM internship",
    }
    job["id"] = job_id(job["url"])  # production sets this in _deduplicate()
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    conn.close()

    assert len(matched) == 1, f"AM job should match, got {matched}"


# --- UNKNOWN-code handling -------------------------------------------------
#
# The current prompt returns role_relevant (not fit), and the LLM's literal
# "UNKNOWN" parses to gics_code=None (see multi_pass.build_verdict_from_response).


def test_unknown_with_finance_role_passes_through(monkeypatch, tmp_path):
    """A job whose company cannot be classified but whose role is relevant is
    matched (notified immediately)."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json("UNKNOWN", True, 0.8),
    )

    pipe = Pipeline(_config(db_path), _validated([40203010]), no_ai=False, dry_run=False)

    job = {
        "title": "Equity Research Intern",
        "company": "ObscureCo",
        "location": "Hong Kong",
        "url": "http://example.com/obscureco",
        "description": "unrecognized company name",
    }
    job["id"] = job_id(job["url"])  # production sets this in _deduplicate()
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    conn.close()

    assert len(matched) == 1, f"UNKNOWN + finance role should pass through, got {matched}"
    # "UNKNOWN" parses to None (not the integer sentinel 0).
    assert matched[0]["gics_code"] is None


def test_unknown_with_non_finance_role_rejected(monkeypatch, tmp_path):
    """A job whose company cannot be classified AND whose role is not relevant
    is rejected."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json("UNKNOWN", False, 0.8),
    )

    pipe = Pipeline(_config(db_path), _validated([40203010]), no_ai=False, dry_run=False)

    job = {
        "title": "Marketing Intern",
        "company": "ObscureCo",
        "location": "Hong Kong",
        "url": "http://example.com/obscureco2",
        "description": "unrecognized company name",
    }
    job["id"] = job_id(job["url"])  # production sets this in _deduplicate()
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    row = conn.execute(
        "SELECT status FROM jobs WHERE id = ?", (job_id(job["url"]),)
    ).fetchone()
    conn.close()

    assert matched == [], f"UNKNOWN + non-finance role should be rejected, got {matched}"
    assert row[0] == "rejected"


# --- W15: notify() splits matched vs UNKNOWN -------------------------------


def test_notify_splits_unknown_jobs_from_main_message(monkeypatch, tmp_path):
    """W15: gics_code == UNKNOWN_CODE jobs are routed to the daily digest, NOT
    the main Telegram notification. main notify_telegram() only receives jobs
    with a real GICS code.
    """
    from src.gics import UNKNOWN_CODE

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    sent_to_main: list[list] = []
    sent_to_digest: list[list] = []

    def fake_main(jobs, **kwargs):
        sent_to_main.append(list(jobs))
        return True

    def fake_digest(jobs, *, force=False, **kwargs):
        sent_to_digest.append(list(jobs))
        return True

    monkeypatch.setattr("src.pipeline.notify_telegram", fake_main)
    monkeypatch.setattr("src.pipeline.notify_unknowns_digest", fake_digest)

    pipe = Pipeline.__new__(Pipeline)  # bypass __init__
    pipe.dry_run = False
    pipe._db_path = db_path

    matched = [
        {
            "url": "http://example.com/a", "gics_code": 40203010,
            "company": "GS",
            "description": "An investment banking role with deal execution duties.",
        },
        {"url": "http://example.com/b", "gics_code": UNKNOWN_CODE, "company": "ObscureCo"},
        {
            "url": "http://example.com/c", "gics_code": 40101010,
            "company": "JPM",
            "description": "A markets role covering rates and credit products.",
        },
    ]

    conn = setup_database(db_path)
    try:
        returned_matched, returned_unknown = pipe.notify(matched, conn=conn)
    finally:
        conn.close()

    # Main message: only non-UNKNOWN
    assert len(sent_to_main) == 1
    main_jobs = sent_to_main[0]
    assert len(main_jobs) == 2
    assert all(j["gics_code"] != UNKNOWN_CODE for j in main_jobs)

    # Returned tuples
    assert len(returned_matched) == 2
    assert len(returned_unknown) == 1
    assert returned_unknown[0]["company"] == "ObscureCo"

    # Digest NOT called by notify() itself — pipeline.run() calls
    # send_unknowns_digest() afterwards.
    assert sent_to_digest == []


def test_pipeline_notifies_unknown_gics_job_immediately(monkeypatch, tmp_path):
    """An UNKNOWN company GICS ("UNKNOWN" -> None) is still notified on the
    immediate path, not dropped and not sent to the unreachable digest bucket."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    monkeypatch.setattr(
        "src.gics.llm_call",
        _llm_by_company({
            "Goldman Sachs": _llm_json(40203010, True, 0.95),
            "ObscureCo": _llm_json("UNKNOWN", True, 0.95),
        }),
    )
    monkeypatch.setattr("src.pipeline.enrich_batch", lambda *a, **k: None)

    main_calls: list[list] = []
    digest_calls: list[list] = []

    def fake_main(jobs, **kwargs):
        main_calls.append(list(jobs))
        return True

    def fake_digest(jobs, *, force=False, **kwargs):
        digest_calls.append(list(jobs))
        return True

    monkeypatch.setattr("src.pipeline.notify_telegram", fake_main)
    monkeypatch.setattr("src.pipeline.notify_unknowns_digest", fake_digest)

    config = _config(db_path, terms=["intern"], locations=["Hong Kong"])
    config["desired_gics"] = [40203010]
    config["classification"] = {"n_passes": 1, "batch_size": 1}
    validated = _validated([40203010])

    def fake_search_all(*args, **kwargs):
        return [
            {
                "title": "IB Analyst Intern",
                "company": "Goldman Sachs",
                "location": "Hong Kong",
                "url": "http://example.com/gs",
                "description": "IB analyst role description.",
                "scraped_at": "2026-06-25T00:00:00",
            },
            {
                "title": "Search Analyst",
                "company": "ObscureCo",
                "location": "Hong Kong",
                "url": "http://example.com/oc",
                "description": "unrecognized company description.",
                "scraped_at": "2026-06-25T00:00:00",
            },
        ]

    monkeypatch.setattr("src.pipeline.search_all", fake_search_all)

    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)
    pipe.run()

    assert len(main_calls) == 1
    assert {j["company"] for j in main_calls[0]} == {"Goldman Sachs", "ObscureCo"}
    obscure = next(
        j for j in main_calls[0] if j["company"] == "ObscureCo"
    )
    assert obscure["gics_code"] is None
    assert digest_calls == []


# --- Requeue vs. terminal review ------------------------------------------


def _insert_decision(conn, jid: str, outcome: str, reason: str | None = None) -> None:
    conn.execute(
        "INSERT INTO decisions "
        "(job_id, prompt_version, model, outcome, rejection_reason, "
        " num_passes, aggregated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (jid, "v1", "m", outcome, reason, 1, "2026-11-25T00:00:00"),
    )


def _unknown_job(conn, url: str, title: str = "Analyst",
                 company: str = "Co") -> str:
    import datetime

    job = {
        "title": title,
        "company": company,
        "location": "Hong Kong",
        "url": url,
        "description": "desc",
        # Recent on purpose: the requeue and review jobs are age-bounded, so
        # a fixed date would age out of the window as the calendar advances.
        "scraped_at": datetime.datetime.now().isoformat(),
    }
    store_job(conn, job)
    return job_id(url)


def test_decided_uncertain_jobs_are_not_requeued(tmp_path):
    """A real 'maybe' is terminal; only unanswered rows are re-classified."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    decided = _unknown_job(conn, "http://example.com/decided")
    _insert_decision(conn, decided, "uncertain")
    budget = _unknown_job(conn, "http://example.com/budget")
    _insert_decision(
        conn, budget, "uncertain", "max_llm_calls_budget_exhausted"
    )
    unanswered = _unknown_job(conn, "http://example.com/unanswered")

    pipe = Pipeline.__new__(Pipeline)
    pipe.requeue_max_age_days = 7
    jobs = pipe._fetch_uncertain_jobs(conn)
    ids = {j["id"] for j in jobs}

    assert decided not in ids
    assert budget in ids
    assert unanswered in ids
    conn.close()


def test_review_digest_marks_rows_notified_only_after_send(
    monkeypatch, tmp_path
):
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    jid = _unknown_job(conn, "http://example.com/maybe")
    _insert_decision(conn, jid, "uncertain")

    calls = []

    def fake_digest(jobs, runlog=None):
        calls.append(list(jobs))
        return True

    monkeypatch.setattr("src.pipeline.notify_review_digest", fake_digest)
    pipe = Pipeline.__new__(Pipeline)
    pipe.dry_run = False
    pipe._drain_pending_review(conn)
    assert len(calls) == 1
    assert conn.execute(
        "SELECT notified FROM jobs WHERE id = ?", (jid,)
    ).fetchone()[0] == 1
    conn.close()

    # A failed send must leave the row pending so the next run retries it.
    conn = setup_database(str(db_path))
    conn.execute("UPDATE jobs SET notified = 0 WHERE id = ?", (jid,))
    monkeypatch.setattr(
        "src.pipeline.notify_review_digest", lambda *a, **k: False
    )
    pipe._drain_pending_review(conn)
    assert conn.execute(
        "SELECT notified FROM jobs WHERE id = ?", (jid,)
    ).fetchone()[0] == 0
    conn.close()


def test_blank_notification_is_repaired_and_resent(monkeypatch, tmp_path):
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(str(db_path))
    jid = _unknown_job(conn, "http://example.com/blank")
    conn.execute(
        "UPDATE jobs SET status='approved', notified=1, notified_at=?, "
        "description='', summary=NULL WHERE id=?",
        (datetime.datetime.now().isoformat(), jid),
    )

    def fake_backfill(jobs, **kwargs):
        for job in jobs:
            job["description"] = "A live description fetched from the board. " * 2
        return 1

    def fake_enrich(jobs, ai_config, **kwargs):
        for job in jobs:
            job["summary"] = (
                "An enriched summary with the role details and the team "
                "context, written as complete sentences for the message body."
            )
            job["fit_score"] = 7.0

    sent = []
    monkeypatch.setattr("src.pipeline.backfill_missing_descriptions", fake_backfill)
    monkeypatch.setattr("src.pipeline.enrich_batch", fake_enrich)
    monkeypatch.setattr(
        "src.pipeline.send_message",
        lambda text, **kwargs: sent.append(text) or True,
    )

    pipe = Pipeline.__new__(Pipeline)
    pipe.dry_run = False
    pipe.config = {"ai": {"model": "m"}}
    pipe._tracker = None
    n = pipe._repair_recent_blank_notifications(conn)
    assert n == 1
    assert len(sent) == 1
    assert "An enriched summary" in sent[0]
    row = conn.execute(
        "SELECT description, summary FROM jobs WHERE id = ?", (jid,)
    ).fetchone()
    assert "live description" in row[0]
    assert row[1].startswith("An enriched summary with the role details")
    conn.close()


def test_notify_holds_a_job_with_no_body(monkeypatch, tmp_path):
    """A job whose body would be the fallback line is not sent."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Middle Office Specialist",
        "company": "Charterhouse",
        "location": "Hong Kong",
        "url": "http://example.com/no-body",
        "description": None,
        "scraped_at": datetime.datetime.now().isoformat(),
        "gics_code": 40203010,
    }
    store_job(conn, job)
    jid = job_id(job["url"])

    sent = []
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **kwargs: sent.append(list(jobs)) or True,
    )

    class Log:
        def __init__(self):
            self.events = []

        def event(self, *args, **kwargs):
            self.events.append((args, kwargs))

    log = Log()
    pipe = Pipeline(_config(db_path), _validated([]), no_ai=False, dry_run=False)
    matched, unknowns = pipe.notify([{**job, "id": jid}], conn=conn, runlog=log)

    assert sent == [], "a job with no body must not be sent"
    assert matched == []
    assert unknowns == []
    assert jid in pipe._deferred_ids
    row = conn.execute(
        "SELECT notified, notification_pending FROM jobs WHERE id=?", (jid,)
    ).fetchone()
    assert row["notified"] == 0, "a held job stays pending for a later run"
    assert row["notification_pending"] == 1, "the hold is persisted for retry"
    assert any(kwargs.get("reason") == "no_body" for _, kwargs in log.events)
    conn.close()


def test_deferred_notification_is_delivered_on_a_later_run(monkeypatch, tmp_path):
    """The held row is backfilled, enriched and sent by the deferred pass."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Middle Office Specialist",
        "company": "Charterhouse",
        "location": "Hong Kong",
        "url": "http://example.com/deferred",
        "description": None,
        "scraped_at": datetime.datetime.now().isoformat(),
        "gics_code": 40203010,
    }
    store_job(conn, job)
    jid = job_id(job["url"])
    conn.execute(
        "UPDATE jobs SET status = 'approved', notification_pending = 1 "
        "WHERE id = ?",
        (jid,),
    )

    def fake_backfill(jobs, **kwargs):
        for item in jobs:
            item["description"] = (
                "A live description fetched from the board with the duties "
                "and requirements of the role."
            )
        return len(jobs)

    def fake_enrich(jobs, ai_config, **kwargs):
        for item in jobs:
            item["summary"] = (
                "An enriched summary with the role details and team context, "
                "written as complete sentences for the message body."
            )
            item["fit_score"] = 7.0

    sent = []
    monkeypatch.setattr("src.pipeline.backfill_missing_descriptions", fake_backfill)
    monkeypatch.setattr("src.pipeline.enrich_batch", fake_enrich)
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **kwargs: sent.append(list(jobs)) or True,
    )

    pipe = Pipeline(_config(db_path), _validated([]), no_ai=False, dry_run=False)
    delivered = pipe._deliver_deferred_notifications(conn)

    assert delivered == 1
    assert len(sent) == 1 and sent[0][0]["id"] == jid
    row = conn.execute(
        "SELECT notified, notification_pending, summary FROM jobs WHERE id = ?",
        (jid,),
    ).fetchone()
    assert row["notified"] == 1
    assert row["notification_pending"] == 0
    assert row["summary"].startswith("An enriched summary")
    conn.close()


def test_deferred_notification_is_sent_after_the_cap(monkeypatch, tmp_path):
    """Past the deferral cap a body-less job is sent with the fallback line."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Middle Office Specialist",
        "company": "Charterhouse",
        "location": "Hong Kong",
        "url": "http://example.com/expired",
        "description": None,
        "scraped_at": (
            datetime.datetime.now() - datetime.timedelta(days=10)
        ).isoformat(),
        "gics_code": 40203010,
    }
    store_job(conn, job)
    jid = job_id(job["url"])
    conn.execute(
        "UPDATE jobs SET status = 'approved', notification_pending = 1 "
        "WHERE id = ?",
        (jid,),
    )

    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions", lambda *a, **k: 0
    )
    sent = []
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **kwargs: sent.append(list(jobs)) or True,
    )

    pipe = Pipeline(_config(db_path), _validated([]), no_ai=False, dry_run=False)
    assert pipe._deliver_deferred_notifications(conn) == 1
    assert len(sent) == 1, "the age cap is a last-resort delivery, not a drop"
    row = conn.execute("SELECT notified FROM jobs WHERE id = ?", (jid,)).fetchone()
    assert row["notified"] == 1
    conn.close()


def test_review_digest_holds_a_job_with_no_body(monkeypatch, tmp_path):
    """A blank review job stays pending instead of being shown with no text."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Compliance Officer",
        "company": "Bybit",
        "location": "Hong Kong",
        "url": "http://example.com/review-blank",
        "description": None,
        "scraped_at": datetime.datetime.now().isoformat(),
    }
    store_job(conn, job)
    jid = job_id(job["url"])
    conn.execute("UPDATE jobs SET status = 'unknown' WHERE id = ?", (jid,))
    _insert_decision(conn, jid, "uncertain")

    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions", lambda *a, **k: 0
    )
    digest_calls = []
    monkeypatch.setattr(
        "src.pipeline.notify_review_digest",
        lambda jobs, **kwargs: digest_calls.append(list(jobs)) or True,
    )

    class Log:
        def __init__(self):
            self.events = []

        def event(self, *args, **kwargs):
            self.events.append((args, kwargs))

    log = Log()
    pipe = Pipeline(_config(db_path), _validated([]), no_ai=False, dry_run=False)
    assert pipe._drain_pending_review(conn, runlog=log) == 0

    assert digest_calls == []
    row = conn.execute("SELECT notified FROM jobs WHERE id = ?", (jid,)).fetchone()
    assert row["notified"] == 0, "a blank review job must be retried, not marked"
    assert any(kwargs.get("reason") == "no_body" for _, kwargs in log.events)
    conn.close()


def test_enrich_does_not_stamp_a_skipped_job(tmp_path):
    """`enriched_at` still means "a real result was produced"."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Analyst",
        "company": "Co",
        "location": "Hong Kong",
        "url": "http://example.com/not-enriched",
        "description": None,
        "scraped_at": datetime.datetime.now().isoformat(),
    }
    store_job(conn, job)
    jid = job_id(job["url"])

    pipe = Pipeline(_config(db_path), _validated([]), no_ai=False, dry_run=False)
    pipe.enrich([{**job, "id": jid}], conn)

    row = conn.execute(
        "SELECT summary, enriched_at FROM jobs WHERE id = ?", (jid,)
    ).fetchone()
    assert row["summary"] is None
    assert row["enriched_at"] is None
    conn.close()


def test_blank_repair_covers_review_jobs(monkeypatch, tmp_path):
    """A review-digest row that went out blank is repaired too.

    It has no other repair path: the review digest marks it notified and never
    offers it again.
    """
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    jid = _unknown_job(conn, "http://example.com/review-blank-repair")
    conn.execute(
        "UPDATE jobs SET status='unknown', notified=1, notified_at=?, "
        "description='', summary=NULL WHERE id=?",
        (datetime.datetime.now().isoformat(), jid),
    )

    def fake_backfill(jobs, **kwargs):
        for job in jobs:
            job["description"] = (
                "A live description fetched from the board with the duties "
                "and requirements of the role."
            )
        return len(jobs)

    def fake_enrich(jobs, ai_config, **kwargs):
        for job in jobs:
            job["summary"] = (
                "An enriched summary with the role details and team context, "
                "written as complete sentences for the message body."
            )
            job["fit_score"] = 7.0

    sent = []
    monkeypatch.setattr("src.pipeline.backfill_missing_descriptions", fake_backfill)
    monkeypatch.setattr("src.pipeline.enrich_batch", fake_enrich)
    monkeypatch.setattr(
        "src.pipeline.send_message",
        lambda text, **kwargs: sent.append(text) or True,
    )

    pipe = Pipeline.__new__(Pipeline)
    pipe.dry_run = False
    pipe.config = {"ai": {"model": "m"}}
    pipe._tracker = None
    assert pipe._repair_recent_blank_notifications(conn) == 1
    assert len(sent) == 1
    assert "No description was supplied" not in sent[0]
    row = conn.execute(
        "SELECT description, summary FROM jobs WHERE id = ?", (jid,)
    ).fetchone()
    assert len(row["description"]) >= 50
    assert row["summary"]
    conn.close()


def test_full_run_holds_a_blank_job_and_delivers_it_next_run(
    monkeypatch, tmp_path
):
    """End-to-end: run 1 has no body -> no message; run 2 delivers it.

    This is the reliability contract: a throttled page read never produces a
    "No description was supplied" notification. The row is held and the next
    run (before its scrape) fetches the body and sends the job.
    """
    import datetime

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()

    job = {
        "title": "Middle Office Specialist",
        "company": "Charterhouse",
        "location": "Hong Kong",
        "url": "http://example.com/held-then-sent",
        "description": None,
        "scraped_at": datetime.datetime.now().isoformat(),
    }
    scraped = []

    def fake_search_all(*args, **kwargs):
        if scraped:
            return []
        scraped.append(True)
        return [dict(job)]

    allow_backfill = {"value": False}

    def fake_backfill(jobs, **kwargs):
        if not allow_backfill["value"]:
            return 0
        for item in jobs:
            item["description"] = (
                "A live description fetched from the board with the duties "
                "and requirements of the role."
            )
        return len(jobs)

    def fake_enrich(jobs, ai_config, **kwargs):
        for item in jobs:
            if len(item.get("description") or "") >= 50:
                item["summary"] = (
                    "An enriched summary with the role details and team "
                    "context, written as complete sentences for the body."
                )
                item["fit_score"] = 7.0

    sent = []
    monkeypatch.setattr("src.pipeline.search_all", fake_search_all)
    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions", fake_backfill
    )
    monkeypatch.setattr("src.pipeline.enrich_batch", fake_enrich)
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **kwargs: sent.append(list(jobs)) or True,
    )

    pipe = Pipeline(
        _config(db_path, terms=["intern"], locations=["Hong Kong"]),
        _validated([]),
        no_ai=False,
        dry_run=False,
    )

    def fake_classify(conn, jobs, runlog=None):
        out = []
        for item in jobs:
            item["scraped_at"] = datetime.datetime.now().isoformat()
            pipe._store_job(conn, item)
            jid = job_id(item["url"])
            conn.execute(
                "UPDATE jobs SET status = 'approved', gics_code = ? "
                "WHERE id = ?",
                (40203010, jid),
            )
            item["id"] = jid
            item["gics_code"] = 40203010
            out.append(item)
        return out

    pipe.classify_and_match = fake_classify
    jid = job_id(job["url"])

    pipe.run()
    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT notified, notification_pending FROM jobs WHERE id = ?",
        (jid,),
    ).fetchone()
    assert sent == [], "run 1 must not send a body-less job"
    assert row["notified"] == 0
    assert row["notification_pending"] == 1, "the job is queued for retry"
    conn.close()

    allow_backfill["value"] = True
    pipe.run()
    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT notified, notification_pending, summary FROM jobs WHERE id = ?",
        (jid,),
    ).fetchone()
    assert len(sent) == 1, "run 2 must deliver the held job with a body"
    assert row["notified"] == 1
    assert row["notification_pending"] == 0
    assert row["summary"]
    conn.close()


def test_repeat_notification_is_suppressed(monkeypatch, tmp_path):
    """Same company + title under a new LinkedIn id is not sent twice, and
    the suppressed row is marked not-delivered (notified_at NULL) so the
    blank-notification repair pass does not resurrect it."""
    import datetime

    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    first = _unknown_job(
        conn, "http://example.com/first", title="Graduate Private Equity Analyst",
        company="CityGrad",
    )
    conn.execute(
        "UPDATE jobs SET status='approved', notified=1, notified_at=?, "
        "summary='A complete enriched summary for the already-delivered job.' "
        "WHERE id=?",
        (datetime.datetime.now().isoformat(), first),
    )
    second_job = {
        "title": "Graduate Private Equity Analyst",
        "company": "CityGrad",
        "location": "Hong Kong",
        "url": "http://example.com/second",
        "description": "desc",
        "gics_code": 40203020,
    }
    store_job(conn, second_job)
    second_job["id"] = job_id(second_job["url"])

    sent = []
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **kwargs: sent.append(list(jobs)) or True,
    )

    pipe = Pipeline.__new__(Pipeline)
    pipe.dry_run = False
    pipe._db_path = db_path
    matched, unknowns = pipe.notify([second_job], conn=conn)

    assert sent == []
    assert matched == []
    assert unknowns == []
    row = conn.execute(
        "SELECT notified, notified_at FROM jobs WHERE id = ?",
        (second_job["id"],),
    ).fetchone()
    assert row["notified"] == 1
    assert row["notified_at"] is None, "dedup-suppressed row is not delivered"

    # Repair requires notified_at IS NOT NULL, so it must skip the suppressed
    # row entirely (and never backfill/resend it).
    repaired_backfill = []
    repaired_sends = []
    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions",
        lambda *a, **k: repaired_backfill.append(1) or 0,
    )
    monkeypatch.setattr(
        "src.pipeline.send_message",
        lambda *a, **k: repaired_sends.append(1) or True,
    )
    pipe.config = {"ai": {"model": "m"}}
    pipe._tracker = None
    assert pipe._repair_recent_blank_notifications(conn) == 0
    assert repaired_backfill == []
    assert repaired_sends == []
    assert conn.execute(
        "SELECT notified_at FROM jobs WHERE id = ?", (second_job["id"],)
    ).fetchone()[0] is None
    conn.close()


# --- intelligent LLM-first contract ----------------------------------------


def test_gics_outside_desired_still_notifies_when_llm_says_notify(
    monkeypatch, tmp_path
):
    """desired_gics is preference/context, not a rejection gate."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: _llm_json_fit(60101010, True, "yes", 0.95),
    )
    cfg = _config(db_path)
    cfg["classification"] = {"n_passes": 1, "batch_size": 1}
    pipe = Pipeline(
        cfg, _validated([40203020]), no_ai=False, dry_run=False
    )
    job = {
        "title": "Risk Analyst",
        "company": "OutsideListCo",
        "location": "Hong Kong",
        "url": "http://example.com/outside-desired",
        "description": "Risk analysis role at an insurance company.",
        "scraped_at": "2026-06-01T00:00:00",
    }
    job["id"] = job_id(job["url"])
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    row = conn.execute(
        "SELECT status, gics_code, rejection_reason FROM jobs WHERE id = ?",
        (job["id"],),
    ).fetchone()
    conn.close()

    assert [j["id"] for j in matched] == [job["id"]]
    assert matched[0]["gics_code"] == 60101010
    assert row["status"] == "approved"
    assert row["gics_code"] == 60101010
    assert row["rejection_reason"] is None


def test_empty_desired_gics_still_classifies_when_ai_usable(
    monkeypatch, tmp_path
):
    """An empty desired_gics list must not silently disable classification."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    calls = []

    def fake_llm(system, user, **kwargs):
        calls.append(user)
        return _llm_json_fit(40203010, True, "yes", 0.95)

    monkeypatch.setattr("src.gics.llm_call", fake_llm)
    cfg = _config(db_path)
    cfg["classification"] = {"n_passes": 1, "batch_size": 1}
    pipe = Pipeline(cfg, _validated([]), no_ai=False, dry_run=False)
    job = {
        "title": "Investment Analyst Intern",
        "company": "BlackRock",
        "location": "Hong Kong",
        "url": "http://example.com/empty-desired",
        "description": "Asset management internship with research duties.",
    }
    job["id"] = job_id(job["url"])
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    conn.close()

    assert len(calls) == 1, "the LLM must be called with empty desired_gics"
    assert [j["id"] for j in matched] == [job["id"]]


def test_hints_not_hard_dropped_and_blocked_hint_reaches_prompt(
    monkeypatch, tmp_path
):
    """Reject words, location mismatch and blocked company are hints passed
    to the LLM, not pre-LLM drops; the LLM decides and notify is honored."""
    from src.db import _normalize_company_key

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    blocked_key = _normalize_company_key("Blocked Corp")
    conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES (?, ?, ?, 'blocked')",
        ("Blocked Corp", blocked_key, blocked_key),
    )
    conn.commit()
    conn.close()

    prompts = []

    def fake_llm(system, user, **kwargs):
        prompts.append(user)
        return _llm_json_fit(40203010, True, "yes", 0.95)

    monkeypatch.setattr("src.gics.llm_call", fake_llm)
    monkeypatch.setattr("src.pipeline.enrich_batch", lambda *a, **k: None)
    sent = []
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **k: sent.append(list(jobs)) or True,
    )
    monkeypatch.setattr(
        "src.pipeline.search_all",
        lambda *a, **k: [{
            "title": "Senior Analyst",
            "company": "Blocked Corp",
            "location": "Guangdong, China",
            "url": "http://example.com/all-hints",
            "description": "Genuine risk and audit analytics role description.",
        }],
    )
    cfg = _config(db_path, terms=["intern"], locations=["Hong Kong"])
    cfg["classification"] = {"n_passes": 1, "batch_size": 1}
    pipe = Pipeline(
        cfg,
        _validated(
            [40203030], reject_words=["Senior"], filters=[]
        ),
        no_ai=False,
        dry_run=False,
    )
    pipe.run()

    assert len(prompts) == 1, "the job must reach LLM judgment"
    prompt = prompts[0]
    assert "Location: Guangdong, China" in prompt
    assert "title matched reject-word hint(s): Senior" in prompt
    assert "blocked-company hint" in prompt
    assert "allow genuine non-sales finance roles" in prompt
    assert "actuarial, risk, investment, audit, operations" in prompt
    assert len(sent) == 1 and sent[0][0]["company"] == "Blocked Corp"

    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, notified, rejection_reason FROM jobs WHERE id = ?",
        (job_id("http://example.com/all-hints"),),
    ).fetchone()
    conn.close()
    assert row["status"] == "approved"
    assert row["notified"] == 1
    assert row["rejection_reason"] is None


def test_missing_description_is_deferred_not_classified_or_rejected(
    monkeypatch, tmp_path
):
    """No description -> leave unknown/undecided for the next run's requeue."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    llm_calls = []
    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: llm_calls.append(1) or _llm_json(40203010, False),
    )
    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions",
        lambda *a, **k: 0,
    )

    class Log:
        def __init__(self):
            self.events = []

        def event(self, event_type, **kwargs):
            self.events.append((event_type, kwargs))

    log = Log()
    cfg = _config(db_path)
    cfg["classification"] = {"n_passes": 1, "batch_size": 1}
    pipe = Pipeline(cfg, _validated([40203010]), no_ai=False, dry_run=False)
    job = {
        "title": "Senior Analyst",
        "company": "NoDescCo",
        "location": "Hong Kong",
        "url": "http://example.com/no-desc",
        "description": "",
    }
    job["id"] = job_id(job["url"])
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job], runlog=log)

    assert matched == []
    assert llm_calls == [], "a description-less job must not be classified"
    row = conn.execute(
        "SELECT status, rejection_reason FROM jobs WHERE id = ?",
        (job["id"],),
    ).fetchone()
    assert row["status"] == "unknown"
    assert row["rejection_reason"] is None
    n_decisions = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE job_id = ?", (job["id"],)
    ).fetchone()[0]
    assert n_decisions == 0
    assert any(
        event == "classify.deferred_no_description"
        and data.get("job_ids") == [job["id"]]
        for event, data in log.events
    )

    # It must be eligible for the next run's requeue (and carry company_id).
    pipe.requeue_max_age_days = 7
    requeued = pipe._fetch_uncertain_jobs(conn)
    ids = {j["id"] for j in requeued}
    assert job["id"] in ids
    assert all("company_id" in j for j in requeued)
    conn.close()


def test_blocked_company_is_not_hard_dropped_at_notify(monkeypatch, tmp_path):
    """notify() must not drop a blocked-company match the LLM approved."""
    from src.db import _normalize_company_key

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(str(db_path))
    key = _normalize_company_key("Blocked Corp")
    conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES (?, ?, ?, 'blocked')",
        ("Blocked Corp", key, key),
    )
    job = {
        "title": "Internal Audit Analyst",
        "company": "Blocked Corp",
        "location": "Hong Kong",
        "url": "http://example.com/blocked-notify",
        "description": "Internal audit role covering finance controls.",
        "gics_code": 40203010,
    }
    store_job(conn, job)
    job["id"] = job_id(job["url"])
    job["company_id"] = conn.execute(
        "SELECT company_id FROM jobs WHERE id = ?", (job["id"],)
    ).fetchone()[0]

    sent = []
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **k: sent.append(list(jobs)) or True,
    )
    pipe = Pipeline(_config(db_path), _validated([]), no_ai=False, dry_run=False)
    matched, unknowns = pipe.notify([job], conn=conn)

    assert len(sent) == 1 and sent[0][0]["id"] == job["id"]
    assert [j["id"] for j in matched] == [job["id"]]
    assert unknowns == []
    conn.close()


@pytest.mark.parametrize("mode", ["no_jobs", "all_dupes", "no_matches"])
def test_early_return_runs_still_finalize_ghost_and_prune(
    mode, monkeypatch, tmp_path
):
    """Early-return paths (no jobs, all duplicates, no matches) still run the
    end-of-run ghost sweep and prune."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    old_ts = (
        datetime.datetime.now() - datetime.timedelta(days=90)
    ).isoformat()
    applied = {
        "title": "Old Applied",
        "company": "AppliedCo",
        "location": "Hong Kong",
        "url": "http://example.com/early-applied",
        "description": "Applied role description.",
        "scraped_at": old_ts,
    }
    store_job(conn, applied)
    applied_id = job_id(applied["url"])
    conn.execute(
        "UPDATE jobs SET status='approved', notified=1, notified_at=?, "
        "application_status='applied', applied_at=? WHERE id=?",
        (
            datetime.datetime.now().isoformat(),
            (datetime.datetime.now() - datetime.timedelta(days=90))
            .date()
            .isoformat(),
            applied_id,
        ),
    )
    rejected = {
        "title": "Old Rejected",
        "company": "RejectedCo",
        "location": "Hong Kong",
        "url": "http://example.com/early-rejected",
        "description": "Rejected role description.",
        "scraped_at": old_ts,
    }
    store_job(conn, rejected)
    rejected_id = job_id(rejected["url"])
    conn.execute(
        "UPDATE jobs SET status='rejected', rejection_reason='aggregated_reject' "
        "WHERE id=?",
        (rejected_id,),
    )
    duplicate = {
        "title": "Existing Job",
        "company": "ExistingCo",
        "location": "Hong Kong",
        "url": "http://example.com/early-dupe",
        "description": "Existing role description.",
        "scraped_at": datetime.datetime.now().isoformat(),
    }
    store_job(conn, duplicate)
    duplicate_id = job_id(duplicate["url"])
    conn.execute(
        "UPDATE jobs SET status='approved', notified=1, notified_at=? WHERE id=?",
        (datetime.datetime.now().isoformat(), duplicate_id),
    )
    conn.commit()
    conn.close()

    if mode == "no_jobs":
        scraped = []
    elif mode == "all_dupes":
        scraped = [dict(duplicate)]
    else:
        scraped = [{
            "title": "No Description Job",
            "company": "NoDescCo",
            "location": "Hong Kong",
            "url": "http://example.com/early-no-desc",
            "description": None,
        }]
    monkeypatch.setattr("src.pipeline.search_all", lambda *a, **k: scraped)
    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions", lambda *a, **k: 0
    )
    monkeypatch.setattr(
        "src.pipeline.notify_telegram", lambda *a, **k: True
    )

    validated = _validated([], ghosted_after_days=30)
    validated.database.prune.interval_hours = 0
    validated.database.prune.approved_days = -1
    validated.database.prune.rejected_days = 0
    validated.database.prune.unknown_days = -1
    pipe = Pipeline(
        _config(db_path, terms=["intern"], locations=["Hong Kong"]),
        validated,
        no_ai=False,
        dry_run=False,
    )
    pipe.run()

    conn = setup_database(db_path)
    ghosted_row = conn.execute(
        "SELECT application_status FROM jobs WHERE id = ?", (applied_id,)
    ).fetchone()
    rejected_row = conn.execute(
        "SELECT 1 FROM jobs WHERE id = ?", (rejected_id,)
    ).fetchone()
    pruned_marker = conn.execute(
        "SELECT value FROM state WHERE key = 'prune.last_run_at'"
    ).fetchone()
    conn.close()

    assert ghosted_row["application_status"] == "ghosted"
    assert rejected_row is None, "old rejected row must be pruned"
    assert pruned_marker is not None


def test_review_and_requeue_selectors_include_company_id_and_keep_budget_retryable(
    tmp_path,
):
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    decided = _unknown_job(conn, "http://example.com/review-decided")
    budget = _unknown_job(conn, "http://example.com/review-budget")
    undecided = _unknown_job(conn, "http://example.com/review-undecided")
    _insert_decision(conn, decided, "uncertain")
    _insert_decision(conn, budget, "uncertain", "max_llm_calls_budget_exhausted")

    pipe = Pipeline.__new__(Pipeline)
    pipe.requeue_max_age_days = 7
    requeued = {j["id"]: j for j in pipe._fetch_uncertain_jobs(conn)}
    review = {j["id"]: j for j in pipe._fetch_pending_review_jobs(conn)}
    conn.close()

    assert decided not in requeued
    assert budget in requeued and undecided in requeued
    assert review.keys() == {decided}
    for row in [*requeued.values(), *review.values()]:
        assert "company_id" in row


def test_unusable_ai_config_refuses_to_approve_jobs(tmp_path):
    """no_ai=False with missing model/endpoint must fail, not approve."""
    import pytest

    db_path = str(tmp_path / "jobs.db")
    cfg = _config(db_path)
    cfg["ai"] = {"model": "", "endpoint": "", "enrich_batch_size": 5}
    pipe = Pipeline(cfg, _validated([40203010]), no_ai=False, dry_run=False)
    conn = setup_database(db_path)
    job = {
        "id": job_id("http://example.com/bad-ai"),
        "title": "Analyst",
        "company": "GS",
        "location": "Hong Kong",
        "url": "http://example.com/bad-ai",
        "description": "A finance analyst role description that is long enough.",
    }
    with pytest.raises(RuntimeError, match=r"ai\.model or ai\.endpoint"):
        pipe.classify_and_match(conn, [job])
    row = conn.execute(
        "SELECT status FROM jobs WHERE id=?", (job["id"],)
    ).fetchone()
    conn.close()
    assert row is None or row["status"] != "approved"


def test_quiet_empty_scrape_still_retries_undecided_requeue(monkeypatch, tmp_path):
    """An empty scrape must not starve an undecided job in the requeue queue."""
    from src.db import store_job

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    import datetime as _dt

    old_job = {
        "title": "Equity Research Intern",
        "company": "GS",
        "location": "Hong Kong",
        "url": "http://example.com/quiet-requeue",
        "description": "Build financial models and support equity research coverage.",
        "scraped_at": _dt.datetime.now().isoformat(),
    }
    store_job(conn, old_job)
    conn.execute(
        "UPDATE jobs SET status='unknown' WHERE id=?",
        (job_id(old_job["url"]),),
    )
    conn.commit()
    conn.close()

    llm_calls = []
    monkeypatch.setattr(
        "src.gics.llm_call",
        lambda *a, **k: llm_calls.append(1) or _llm_json(40203010, True),
    )
    sent = []
    monkeypatch.setattr(
        "src.pipeline.notify_telegram",
        lambda jobs, **k: sent.extend(jobs) or True,
    )
    monkeypatch.setattr("src.pipeline.search_all", lambda *a, **k: [])

    cfg = _config(db_path)
    cfg["classification"] = {"n_passes": 1, "batch_size": 1}
    pipe = Pipeline(cfg, _validated([40203010]), no_ai=False, dry_run=False)
    pipe.run()

    assert llm_calls, "requeued job should be classified even with an empty scrape"
    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, notified FROM jobs WHERE id=?",
        (job_id(old_job["url"]),),
    ).fetchone()
    conn.close()
    assert row["status"] == "approved"
    assert row["notified"] == 1


def test_blocked_company_hint_and_dedup_resolve_aliases(tmp_path):
    """Blocked/alias variants must get hints and canonical dedup keys."""
    from src.db import store_job

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('AIA', 'aia', 'aia', 'blocked')"
    )
    conn.commit()
    job = {
        "title": "Actuarial Intern",
        "company": "AIA Hong Kong and Macau",
        "location": "Hong Kong",
        "url": "http://example.com/aia-actuarial",
        "description": "Actuarial internship work on valuation and risk.",
    }
    pipe = Pipeline(_config(db_path), _validated([40203010]), no_ai=False, dry_run=True)
    pipe._annotate_hints(conn, [job])
    assert job["_company_blocked"] is True
    assert job["_resolved_company_key"] == "aia"

    # A recently delivered canonical AIA row suppresses a variant repost.
    import datetime
    store_job(conn, {
        "title": "Actuarial Intern",
        "company": "AIA",
        "location": "Hong Kong",
        "url": "http://example.com/aia-delivered",
        "description": "Actuarial internship work on valuation and risk.",
        "scraped_at": datetime.datetime.now().isoformat(),
    })
    conn.execute(
        "UPDATE jobs SET notified=1, notified_at=? WHERE id=?",
        (datetime.datetime.now().isoformat(), job_id("http://example.com/aia-delivered")),
    )
    conn.commit()
    dups = pipe._recent_duplicate_ids(conn, [{
        "id": job_id(job["url"]),
        "company": job["company"],
        "title": job["title"],
        "company_key": job["_resolved_company_key"],
    }])
    conn.close()
    assert job_id(job["url"]) in dups


def test_post_scrape_backfill_skips_when_search_was_rate_limited(
    monkeypatch, tmp_path
):
    """After a throttled search burst, defer page reads to next run."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    pipe = Pipeline(
        _config(db_path, terms=["intern"], locations=["Hong Kong"]),
        _validated([40203010]),
        no_ai=False,
        dry_run=False,
    )
    pipe._scrape_description_rate_limited = True
    called = []
    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions",
        lambda *a, **k: called.append(1) or 1,
    )
    events = []

    class Log:
        def event(self, etype, **kwargs):
            events.append((etype, kwargs))

    jobs = [{
        "id": job_id("http://example.com/search-429"),
        "title": "Analyst", "company": "GS", "location": "Hong Kong",
        "url": "http://example.com/search-429", "description": "",
    }]
    assert pipe._backfill_descriptions(conn, jobs, runlog=Log()) == 0
    assert called == []
    assert any(e[0] == "scrape.description.backfill_skipped" for e in events)
    conn.close()


def test_pre_scrape_prefetch_drains_requeued_description_queue(
    monkeypatch, tmp_path
):
    """Requeued unknown jobs are prefetched before the next scrape (fresh quota)."""
    from src.db import store_job

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    job = {
        "title": "Analyst", "company": "GS", "location": "Hong Kong",
        "url": "http://example.com/prefetch", "description": "",
        "scraped_at": __import__("datetime").datetime.now().isoformat(),
    }
    store_job(conn, job)
    jid = job_id(job["url"])
    conn.execute("UPDATE jobs SET status='unknown' WHERE id=?", (jid,))
    conn.commit()
    pipe = Pipeline(_config(db_path), _validated([40203010]), no_ai=False)
    called = {}
    events = []

    class Log:
        def event(self, etype, **kwargs):
            events.append((etype, kwargs))

    def fake_backfill(jobs, **kwargs):
        called["max_jobs"] = kwargs.get("max_jobs")
        for j in jobs:
            j["description"] = "A detailed finance internship description."
        return len(jobs)

    monkeypatch.setattr(
        "src.pipeline.backfill_missing_descriptions", fake_backfill
    )
    filled = pipe._prefetch_requeued_descriptions(conn, runlog=Log())
    assert filled == 1
    assert called["max_jobs"] == 1
    detail = conn.execute(
        "SELECT description FROM jobs WHERE id=?", (jid,)
    ).fetchone()[0]
    assert "finance internship" in detail
    assert any(e[0] == "classify.requeue_description_backfill" for e in events)
    conn.close()
