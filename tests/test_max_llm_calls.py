"""LLM budget / requeue / runlog plumbing through the pipeline.

- `--max-llm-calls` reaches Pipeline (via cmd_run) and every
  classify_and_persist call site; 0 keeps orchestrate's "no limit" meaning and
  a budget smaller than n_passes yields no vote at all.
- The unknown-requeue cohort is bounded by `classification.requeue_max_age_days`.
- orchestrate forwards the runlog into classify_multi_pass.
"""
import argparse
import datetime
import json
from unittest.mock import MagicMock

from src.classification_models import Decision
from src.cli import _parse_with_back_compat, cmd_run
from src.config import parse_requeue_max_age_days
from src.db import job_id, setup_database, store_job
from src.orchestrate import LlmBudget, classify_and_persist
from src.pipeline import Pipeline

# --- CLI parsing -----------------------------------------------------------


def test_cli_parses_max_llm_calls_on_run_subcommand():
    args = _parse_with_back_compat(["jobsearch", "run", "--max-llm-calls", "5"])
    assert args.command == "run"
    assert args.max_llm_calls == 5


def test_cli_defaults_max_llm_calls_to_zero():
    args = _parse_with_back_compat(["jobsearch", "run"])
    assert args.max_llm_calls == 0


def test_cli_flat_flag_backcompat_parses_max_llm_calls():
    """Flat flags (no subcommand) route to `run` and still parse the flag."""
    args = _parse_with_back_compat(["jobsearch", "--max-llm-calls", "4"])
    assert args.command == "run"
    assert args.max_llm_calls == 4


# --- cmd_run -> Pipeline ---------------------------------------------------


def test_cmd_run_passes_max_llm_calls_to_pipeline(monkeypatch, tmp_path):
    captured = {}

    class FakeTracker:
        id = 42

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakePipeline:
        def __init__(self, config, validated, **kwargs):
            captured.update(kwargs)

        def run(self, run_id=None):
            captured["run_id"] = run_id

    monkeypatch.setattr("src.cli.RunTracker", lambda path: FakeTracker())
    monkeypatch.setattr("src.cli.Pipeline", FakePipeline)
    monkeypatch.setattr(
        "src.cli.load_config",
        lambda path: {
            "search": {},
            "ai": {"endpoint": "http://x"},
            "database": {"path": str(tmp_path / "jobs.db")},
        },
    )
    monkeypatch.setattr("src.cli._default_db_path", lambda: str(tmp_path / "jobs.db"))
    monkeypatch.setattr(
        "src.observability.maybe_send_failure_alert", lambda db_path: None
    )

    args = argparse.Namespace(
        config=None,
        hours_old=None,
        limit=None,
        no_ai=False,
        dry_run=False,
        backfill=False,
        max_llm_calls=7,
    )
    assert cmd_run(args) == 0

    assert captured["max_llm_calls"] == 7
    assert captured["run_id"] == 42


# --- Pipeline -> classify_and_persist -------------------------------------


def _make_pipeline(tmp_path, max_llm_calls: int) -> Pipeline:
    config = {
        "ai": {"model": "m", "endpoint": "http://x", "api_key": ""},
        "database": {"path": str(tmp_path / "jobs.db")},
    }
    validated = MagicMock(desired_gics=[40203010], reject_words=[])
    validated.filters = []
    validated.ai_api_key = ""
    validated.database.prune.interval_hours = 0
    validated.database.prune.application.ghosted_after_days = 30
    return Pipeline(
        config,
        validated,
        no_ai=False,
        dry_run=False,
        max_llm_calls=max_llm_calls,
    )


def _capture_forwarded_calls(monkeypatch, tmp_path, max_llm_calls: int):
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

    setup_database(str(tmp_path / "jobs.db")).close()
    pipe = _make_pipeline(tmp_path, max_llm_calls)
    conn = setup_database(str(tmp_path / "jobs.db"))
    pipe.classify_and_match(
        conn,
        [{
            "title": "Analyst",
            "company": "GS",
            "url": "http://example.com/a",
            "description": "Equity research analyst role description.",
        }],
    )
    conn.close()
    return captured


def test_pipeline_forwards_max_llm_calls_to_classify_and_persist(
    monkeypatch, tmp_path
):
    captured = _capture_forwarded_calls(monkeypatch, tmp_path, 7)
    assert len(captured) == 1
    assert captured[0]["max_llm_calls"] == 7
    assert captured[0]["batch_size"] == 1


def test_pipeline_forwards_zero_as_no_limit(monkeypatch, tmp_path):
    captured = _capture_forwarded_calls(monkeypatch, tmp_path, 0)
    assert len(captured) == 1
    assert captured[0]["max_llm_calls"] == 0


# --- orchestrate contract: 0 = unlimited ----------------------------------


def _seed_job(conn, url: str = "http://example.com/budget") -> str:
    job = {
        "title": "Analyst",
        "company": "GS",
        "location": "HK",
        "url": url,
        "scraped_at": "2024-06-01T00:00:00",
    }
    store_job(conn, job)
    return job_id(job["url"])


def _json_resp(code: int) -> str:
    return json.dumps([{
        "index": 0,
        "code": code,
        "fit": "yes",
        "fit_confidence": 0.9,
        "confidence": 0.9,
    }])


def _run_orchestrate(tmp_path, max_llm_calls: int, n_passes: int = 3):
    conn = setup_database(str(tmp_path / "jobs.db"))
    jid = _seed_job(conn)
    calls = []

    def llm_caller(system, user, **kwargs):
        calls.append(1)
        return _json_resp(40203010)

    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config={"model": "m"},
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "PROMPT",
        llm_caller=llm_caller,
        n_passes=n_passes,
        max_llm_calls=max_llm_calls,
    )
    conn.close()
    return calls, decisions


def test_orchestrate_zero_budget_means_no_limit(tmp_path):
    calls, decisions = _run_orchestrate(tmp_path, max_llm_calls=0)
    assert len(calls) == 3
    assert decisions[0].num_passes == 3


def test_orchestrate_budget_below_n_passes_yields_zero_passes(tmp_path):
    """A cap smaller than n_passes must NOT spend a partial (unanimous-looking)
    vote. The job gets no LLM call and is marked unknown for retry."""
    calls, decisions = _run_orchestrate(tmp_path, max_llm_calls=2, n_passes=3)

    assert calls == []
    assert decisions[0].num_passes == 0
    assert decisions[0].outcome == "uncertain"
    assert decisions[0].rejection_reason == "max_llm_calls_budget_exhausted"


def test_orchestrate_budget_equal_to_n_passes_takes_full_vote(tmp_path):
    calls, decisions = _run_orchestrate(tmp_path, max_llm_calls=3, n_passes=3)

    assert len(calls) == 3
    assert decisions[0].num_passes == 3


def test_shared_budget_caps_the_whole_run_not_each_job(tmp_path):
    """The cap must span the run.

    A counter that lived inside classify_and_persist would reset for every
    call: a cap of 3 would mean "classify one batch" rather than "spend three
    calls in this run". A shared LlmBudget is what makes the flag mean what it
    says, whether the caller passes one job or a batch.
    """
    conn = setup_database(str(tmp_path / "jobs.db"))
    jid1 = _seed_job(conn)
    jid2 = _seed_job(conn, "http://example.com/budget-2")
    calls = []

    def llm_caller(system, user, **kwargs):
        calls.append(1)
        return _json_resp(40203010)

    budget = LlmBudget(3)
    for jid in (jid1, jid2):
        classify_and_persist(
            conn=conn,
            jobs=[{"id": jid}],
            ai_config={"model": "m"},
            prompt_version="v1",
            model="m",
            prompt_builder=lambda jobs, seed: "PROMPT",
            llm_caller=llm_caller,
            n_passes=3,
            budget=budget,
        )
    conn.close()

    assert len(calls) == 3, "the cap must span both jobs, not reset per job"
    assert budget.used == 3


def test_pipeline_forwards_one_shared_budget_to_every_call(monkeypatch, tmp_path):
    """Every classify_and_persist call of a run gets the SAME budget object."""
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

    setup_database(str(tmp_path / "jobs.db")).close()
    pipe = _make_pipeline(tmp_path, 7)
    conn = setup_database(str(tmp_path / "jobs.db"))
    pipe.classify_and_match(
        conn,
        [
            {
                "title": "Analyst",
                "company": "GS",
                "url": "http://example.com/a",
                "description": "Equity research analyst role description.",
            },
            {
                "title": "Analyst",
                "company": "GS",
                "url": "http://example.com/b",
                "description": "Risk analyst role description.",
            },
        ],
    )
    conn.close()

    # The pipeline hands the whole queue to one call; that call shares the
    # run-wide budget with every subsequent batch.
    assert len(captured) == 1
    assert captured[0]["budget"] is pipe._llm_budget
    assert captured[0]["budget"].limit == 7
    assert len(captured[0]["jobs"]) == 2


# --- requeue cohort age bound ---------------------------------------------


def test_parse_requeue_max_age_days_default_and_overrides():
    assert parse_requeue_max_age_days({}) == 7
    assert parse_requeue_max_age_days(
        {"classification": {"requeue_max_age_days": "3"}}
    ) == 3
    # 0 disables the bound; negative/invalid fall back to the default.
    assert parse_requeue_max_age_days(
        {"classification": {"requeue_max_age_days": 0}}
    ) == 0
    assert parse_requeue_max_age_days(
        {"classification": {"requeue_max_age_days": -1}}
    ) == 7
    assert parse_requeue_max_age_days(
        {"classification": {"requeue_max_age_days": "nope"}}
    ) == 7


def _seed_unknown(conn, url: str, age_days: float) -> None:
    scraped_at = (
        datetime.datetime.now() - datetime.timedelta(days=age_days)
    ).isoformat()
    job = {
        "title": "Analyst",
        "company": "GS",
        "location": "HK",
        "url": url,
        "scraped_at": scraped_at,
    }
    store_job(conn, job)
    conn.execute(
        "UPDATE jobs SET status='unknown' WHERE id=?", (job_id(url),)
    )


def _age_bound_pipeline(tmp_path, days: int) -> Pipeline:
    config = {
        "ai": {"model": "m", "endpoint": "http://x", "api_key": ""},
        "database": {"path": str(tmp_path / "jobs.db")},
        "classification": {"requeue_max_age_days": days},
    }
    validated = MagicMock(desired_gics=[40203010], reject_words=[])
    validated.ai_api_key = ""
    return Pipeline(config, validated, no_ai=True, dry_run=True)


def test_fetch_uncertain_jobs_skips_rows_older_than_window(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    _seed_unknown(conn, "http://example.com/fresh", age_days=2)
    _seed_unknown(conn, "http://example.com/old", age_days=30)

    pipe = _age_bound_pipeline(tmp_path, days=7)
    jobs = pipe._fetch_uncertain_jobs(conn)
    urls = {j["url"] for j in jobs}
    conn.close()

    assert urls == {"http://example.com/fresh"}
    assert all("company_id" in j for j in jobs)


def test_requeue_max_age_days_zero_disables_bound(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    _seed_unknown(conn, "http://example.com/fresh", age_days=2)
    _seed_unknown(conn, "http://example.com/old", age_days=30)

    pipe = _age_bound_pipeline(tmp_path, days=0)
    urls = {j["url"] for j in pipe._fetch_uncertain_jobs(conn)}
    conn.close()

    assert urls == {"http://example.com/fresh", "http://example.com/old"}


# --- runlog forwarding into multi-pass ------------------------------------


def test_orchestrate_forwards_runlog_to_classify_multi_pass(tmp_path, monkeypatch):
    conn = setup_database(str(tmp_path / "jobs.db"))
    jid = _seed_job(conn)
    captured = {}

    def fake_multi_pass(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr("src.orchestrate.classify_multi_pass", fake_multi_pass)
    monkeypatch.setattr(
        "src.orchestrate.aggregate_verdicts",
        lambda verdicts: Decision(outcome="uncertain", num_passes=0),
    )

    sentinel_runlog = MagicMock()
    classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config={"model": "m"},
        prompt_version="v1",
        model="m",
        prompt_builder=lambda jobs, seed: "PROMPT",
        llm_caller=lambda system, user, **kwargs: "",
        n_passes=3,
        runlog=sentinel_runlog,
    )
    conn.close()

    assert captured["runlog"] is sentinel_runlog
    assert captured["n_passes"] == 3
