"""Pipeline.filter() per-reason observability.

filter() must report the post-dedup input size plus a per-reason breakdown
whose counts add up to jobs_before - jobs_after. The old run-log event used
the raw scraped total as jobs_before, which mislabeled dedupes as filter
rejections.
"""
from unittest.mock import MagicMock

from src.db import _normalize_company_key, setup_database
from src.pipeline import Pipeline


def _make_pipeline(tmp_path, reject_words) -> Pipeline:
    config = {
        "ai": {"model": "m", "endpoint": "http://x", "api_key": ""},
        "database": {"path": str(tmp_path / "jobs.db")},
    }
    validated = MagicMock(reject_words=reject_words, desired_gics=[40203010])
    validated.ai_api_key = ""
    return Pipeline(config, validated, no_ai=True, dry_run=False)


def test_filter_records_hints_without_dropping(tmp_path):
    """filter() annotates reject words, location and blocked company as hints
    and keeps every job for LLM judgment. Summary/events report hint counts."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)

    blocked_key = _normalize_company_key("Blocked Corp")
    conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES (?, ?, ?, 'blocked')",
        ("Blocked Corp", blocked_key, blocked_key),
    )

    jobs = [
        {"title": "Graduate Analyst", "company": "Good Co",
         "location": "Hong Kong", "url": "http://x/keep"},
        {"title": "Analyst", "company": "GZ Co",
         "location": "Guangdong, China", "url": "http://x/loc"},
        {"title": "Senior Analyst", "company": "Good2",
         "location": "Hong Kong", "url": "http://x/title"},
        {"title": "Analyst", "company": "Blocked Corp",
         "location": "Hong Kong", "url": "http://x/blocked"},
    ]

    pipe = _make_pipeline(tmp_path, reject_words=["Senior"])
    passed = pipe.filter(conn, jobs)
    conn.close()

    summary = pipe.last_filter_summary
    assert [j["url"] for j in passed] == [j["url"] for j in jobs]
    assert summary["jobs_before"] == 4
    assert summary["jobs_after"] == 4
    assert summary["hinted"] == 3

    counts = summary["hints"]
    assert counts["location_mismatch"] == 1
    assert counts["title_reject_word"] == 1
    assert counts["company_blocked"] == 1

    by_url = {j["url"]: j for j in passed}
    assert "Senior" in by_url["http://x/title"]["_title_reject_hints"]
    assert by_url["http://x/loc"]["_location_hint"] == "Guangdong, China"
    assert by_url["http://x/blocked"]["_company_blocked"] is True
    assert not by_url["http://x/keep"].get("_title_reject_hints")
    assert not by_url["http://x/keep"].get("_location_hint")
    assert not by_url["http://x/keep"].get("_company_blocked")

    class FakeRunLog:
        def __init__(self):
            self.events = []

        def event(self, event_type, **kwargs):
            self.events.append((event_type, kwargs))

    runlog = FakeRunLog()
    pipe._emit_filter_events(runlog)
    events = dict(runlog.events)

    assert events["filter.location"]["hinted"] == 1
    assert events["filter.title"]["hinted"] == 1
    assert events["filter.blocked"]["hinted"] == 1
    assert events["filter.summary"]["jobs_before"] == 4
    assert events["filter.summary"]["jobs_after"] == 4
    assert events["filter.summary"]["rejected"] == 0
    assert events["filter.summary"]["hinted"] == 3


def test_jobs_before_is_post_dedup_input_not_scraped_total(tmp_path):
    """filter() only ever sees the deduped list, so jobs_before must be its
    input length — never the raw scrape count (which lives in filter.dedup)."""
    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)

    deduped_jobs = [
        {"title": "Analyst", "company": "A", "location": "Hong Kong",
         "url": "http://x/a"},
        {"title": "Analyst", "company": "B", "location": "Hong Kong",
         "url": "http://x/b"},
    ]
    scraped_total = 579

    pipe = _make_pipeline(tmp_path, reject_words=[])
    passed = pipe.filter(conn, deduped_jobs)
    conn.close()

    assert len(passed) == 2
    assert pipe.last_filter_summary["jobs_before"] == len(deduped_jobs)
    assert pipe.last_filter_summary["jobs_after"] == len(deduped_jobs)
    assert pipe.last_filter_summary["jobs_before"] != scraped_total
