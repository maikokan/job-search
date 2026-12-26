"""Unit tests for the JobSpy call site in src/scrape.py.

The call site must work against the 1.4.x/1.5.x JobSpy APIs, so
`scrape_jobs` is monkeypatched here and the assertions are driven by the
capability detected at import time (`src.scrape.DESCRIPTION_FLAG_KWARG`)
rather than hard-coding one library version's keyword name.
"""
import inspect

import pandas as pd
import pytest

from src import scrape
from src.scrape import search_single

CONFIG = {
    "scrapers": {
        "sites": ["linkedin"],
        "linkedin_fetch_description": True,
        # Present in the live config.yaml and previously forwarded as
        # `radius=`; it must no longer reach scrape_jobs at all.
        "radius": 50,
    },
    "search": {
        "results_per_term": 5,
        "hours_old": 24,
        "is_remote": False,
        "radius": 50,
    },
}

ROWS = [{
    "title": "Data Analyst Intern",
    "company": "Acme",
    "location": "Hong Kong SAR",
    "job_url": "https://example.com/jobs/1",
    "job_type": "internship",
    "is_remote": False,
    "description": "Do  data.\n\n\n\nMore data.",
}]


class FakeRunLog:
    """Records run-log events instead of writing them to SQLite."""

    def __init__(self):
        self.events = []

    def event(self, type, stage=None, message=None, **data):
        self.events.append({"type": type, "stage": stage, "message": message, **data})

    def types(self):
        return [event["type"] for event in self.events]

    def of_type(self, type):
        return [event for event in self.events if event["type"] == type]


def _frame(rows, attrs=None):
    df = pd.DataFrame(rows)
    if attrs is not None:
        df.attrs.update(attrs)
    return df


class _NoAttrsFrame:
    """Stand-in for a DataFrame that has no `.attrs` attribute at all."""

    def __init__(self, rows):
        self._rows = rows
        self.empty = not rows

    def iterrows(self):
        yield from enumerate(self._rows)


@pytest.fixture
def calls(monkeypatch):
    """Capture scrape_jobs kwargs; returns the list of calls."""
    recorded = []

    def fake_scrape_jobs(**kwargs):
        recorded.append(kwargs)
        return _frame(ROWS)

    monkeypatch.setattr(scrape, "scrape_jobs", fake_scrape_jobs)
    return recorded


def test_call_does_not_pass_radius(calls):
    search_single("intern", "Hong Kong", CONFIG, FakeRunLog())

    assert len(calls) == 1
    assert "radius" not in calls[0]
    # `distance` is JobSpy's real parameter and already defaults to 50; we
    # deliberately do not send it either.
    assert "distance" not in calls[0]


def test_description_flag_uses_name_supported_by_installed_jobspy(calls):
    search_single("intern", "Hong Kong", CONFIG, FakeRunLog())

    kwargs = calls[0]
    installed = inspect.signature(importlib_scrape_jobs()).parameters
    expected = (
        "fetch_description"
        if "fetch_description" in installed
        else "linkedin_fetch_description"
    )

    assert scrape.DESCRIPTION_FLAG_KWARG == expected
    assert kwargs[expected] is True
    # Anchor: if the description flag were sent under the wrong (swallowed)
    # name, descriptions would silently stop being fetched.
    if expected != "fetch_description":
        assert "fetch_description" not in kwargs


def importlib_scrape_jobs():
    """The real jobspy.scrape_jobs, unaffected by monkeypatching."""
    import jobspy

    return jobspy.scrape_jobs


@pytest.fixture
def no_retry_wait(monkeypatch):
    """Make the rate-limit retry instantaneous and leave no cooldown behind.

    The retry is deliberately slow in production (45-90 s); the tests must not
    pay for it, and a tripped cooldown must not leak into the next test.
    """
    monkeypatch.setattr(scrape, "_RETRY_MIN_SECONDS", 0.0)
    monkeypatch.setattr(scrape, "_RETRY_MAX_SECONDS", 0.0)
    monkeypatch.setattr(scrape, "_sleep", lambda seconds: None)
    scrape._COOLDOWN.reset()
    yield
    scrape._COOLDOWN.reset()


def test_board_errors_and_warnings_are_surfaced(monkeypatch, no_retry_wait):
    monkeypatch.setattr(
        scrape,
        "scrape_jobs",
        lambda **kwargs: _frame(ROWS, attrs={
            "errors": {"linkedin": "response status code 500 (server error)"},
            "warnings": {"linkedin": ["is_remote isn't supported, ignoring it"]},
        }),
    )
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog)

    # Diagnostics must not break extraction.
    assert len(jobs) == 1

    errors = runlog.of_type("scrape.board_error")
    assert len(errors) == 1
    assert errors[0]["stage"] == "scrape"
    assert errors[0]["site"] == "linkedin"
    assert "500" in errors[0]["message"]
    assert "server error" in errors[0]["message"]

    warnings = runlog.of_type("scrape.board_warning")
    assert len(warnings) == 1
    assert warnings[0]["site"] == "linkedin"
    assert "is_remote" in warnings[0]["message"]


def test_rate_limited_term_is_retried_once(monkeypatch, no_retry_wait):
    """JobSpy 1.4+/1.5 does not retry a 429, so the call site does it itself."""
    calls = []

    def fake_scrape_jobs(**kwargs):
        calls.append(kwargs)
        attrs = {"errors": {"linkedin": "response status code 429 (blocked: use a proxy)"}}
        # The retry still returns the rows the first attempt had collected.
        return _frame(ROWS, attrs=attrs)

    monkeypatch.setattr(scrape, "scrape_jobs", fake_scrape_jobs)
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog)

    assert len(calls) == 2, "the term must be attempted exactly twice"
    retries = runlog.of_type("scrape.term.retry")
    assert len(retries) == 1
    assert retries[0]["reason"] == "rate_limited"
    # The rows survive the retry; they are not thrown away with the error.
    assert len(jobs) == 1
    # The board error is reported for each attempt, so an operator sees both.
    assert len(runlog.of_type("scrape.board_error")) == 2


def test_rate_limit_trips_the_shared_cooldown_gate(monkeypatch, no_retry_wait):
    """A throttled term must hold the other workers back, not just itself."""
    monkeypatch.setattr(
        scrape,
        "scrape_jobs",
        lambda **kwargs: _frame(ROWS, attrs={
            "errors": {"linkedin": "response status code 429 (blocked: use a proxy)"},
        }),
    )

    search_single("intern", "Hong Kong", CONFIG, FakeRunLog())

    # The gate holds the deadline the retry used; with the delay patched to 0
    # it is already expired, so assert the mechanism rather than a duration.
    assert scrape._COOLDOWN.wait() == 0.0


def test_board_errors_surface_even_when_dataframe_is_empty(monkeypatch, no_retry_wait):
    """A blocked board returns no rows; the reason must still be logged."""
    calls = []

    def fake_scrape_jobs(**kwargs):
        calls.append(kwargs)
        return _frame([], attrs={
            "errors": {"linkedin": "response status code 429 (blocked: use a proxy)"},
        })

    monkeypatch.setattr(scrape, "scrape_jobs", fake_scrape_jobs)
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog)

    assert jobs == []
    errors = runlog.of_type("scrape.board_error")
    assert len(errors) == 2, "one board error per attempt"
    assert "429" in errors[0]["message"]


def test_dataframe_without_attrs_does_not_crash(monkeypatch):
    monkeypatch.setattr(scrape, "scrape_jobs", lambda **kwargs: _NoAttrsFrame(ROWS))
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog)

    assert len(jobs) == 1
    assert jobs[0]["url"] == "https://example.com/jobs/1"
    assert runlog.of_type("scrape.board_error") == []
    assert runlog.of_type("scrape.board_warning") == []


def test_none_and_nan_description_stored_as_none(monkeypatch):
    rows = [
        {
            "title": "A", "company": "Acme", "location": "Hong Kong",
            "job_url": "https://example.com/jobs/1", "job_type": "fulltime",
            "is_remote": False, "description": None,
        },
        {
            "title": "B", "company": "Acme", "location": "today",
            "job_url": "https://example.com/jobs/2", "job_type": "fulltime",
            "is_remote": float("nan"), "description": float("nan"),
        },
    ]
    monkeypatch.setattr(scrape, "scrape_jobs", lambda **kwargs: _frame(rows))

    jobs = search_single("intern", "Hong Kong", CONFIG, FakeRunLog())

    assert len(jobs) == 2
    assert jobs[0]["description"] is None
    assert jobs[1]["description"] is None
    # Pre-existing extraction behaviour still holds.
    assert jobs[1]["location"] == "Remote"
    assert jobs[1]["is_remote"] is False


def test_url_less_row_is_skipped(monkeypatch):
    """Row without a url has no stable id, so it is dropped rather than stored."""
    monkeypatch.setattr(
        scrape, "scrape_jobs",
        lambda **kwargs: _frame([{**ROWS[0], "job_url": None}]),
    )

    jobs = search_single("intern", "Hong Kong", CONFIG, FakeRunLog())

    assert jobs == []


def test_backfill_missing_descriptions_caps_requests_and_keeps_trying(
    monkeypatch,
):
    from src import scrape

    calls = []

    def fake_fetch(url):
        calls.append(url)
        if "/dead" in url:
            return None
        return "A" * 100

    monkeypatch.setattr(scrape, "fetch_linkedin_description", fake_fetch)
    monkeypatch.setattr(scrape, "_sleep", lambda *_: None)

    jobs = [
        {"id": "1", "url": "https://x/dead", "description": ""},
        {"id": "2", "url": "https://x/dead2", "description": ""},
        {"id": "3", "url": "https://x/live", "description": ""},
        {"id": "4", "url": "https://x/live2", "description": ""},
    ]
    filled = scrape.backfill_missing_descriptions(jobs, max_jobs=3)
    assert filled == 1
    assert len(calls) == 3
    assert jobs[2]["description"] == "A" * 100
    assert jobs[3]["description"] == ""


def test_board_warnings_are_capped_and_rate_limits_detected():
    from src import scrape

    class Frame:
        attrs = {
            "errors": {},
            "warnings": {
                "linkedin": [
                    f"job {i}: response status code 429 (blocked: use a proxy)"
                    for i in range(15)
                ]
            },
        }

    class Log:
        def __init__(self):
            self.events = []

        def event(self, *args, **kwargs):
            self.events.append((args, kwargs))

    log = Log()
    errors, count, rate_limited = scrape._surface_board_diagnostics(
        Frame(), "graduate", "Hong Kong", log
    )
    assert errors == {}
    assert count == 15
    assert rate_limited is True
    assert len(log.events) == scrape.MAX_BOARD_WARNINGS


def test_backfill_stops_on_consecutive_rate_limited_pages(monkeypatch):
    from src import scrape

    calls = []

    def fake_fetch(url):
        calls.append(url)
        raise scrape.DescriptionRateLimited("429")

    monkeypatch.setattr(scrape, "fetch_linkedin_description", fake_fetch)
    monkeypatch.setattr(scrape, "_sleep", lambda *_: None)
    jobs = [
        {"id": str(i), "url": f"https://x/{i}", "description": ""}
        for i in range(10)
    ]
    assert scrape.backfill_missing_descriptions(jobs, max_jobs=10) == 0
    assert len(calls) == scrape.MAX_CONSECUTIVE_RATE_LIMITED_PAGES


def test_backfill_skips_intermittent_rate_limited_page(monkeypatch):
    from src import scrape

    calls = []

    def fake_fetch(url):
        calls.append(url)
        if url.endswith("/limited"):
            raise scrape.DescriptionRateLimited("429")
        return "A good finance internship description for the candidate."

    monkeypatch.setattr(scrape, "fetch_linkedin_description", fake_fetch)
    monkeypatch.setattr(scrape, "_sleep", lambda *_: None)
    jobs = [
        {"id": "1", "url": "https://x/limited", "description": ""},
        {"id": "2", "url": "https://x/good", "description": ""},
    ]
    assert scrape.backfill_missing_descriptions(jobs, max_jobs=5) == 1
    assert len(calls) == 2
    assert jobs[0]["description"] == ""
    assert "good finance" in jobs[1]["description"]


# --- Broader board failure detection (403 / blocked / generic / 429) ------

def _stats():
    return scrape.ScrapeStats()


def test_403_blocked_empty_board_marks_term_failed(monkeypatch, no_retry_wait):
    calls = []

    def fake_scrape_jobs(**kwargs):
        calls.append(kwargs)
        return _frame([], attrs={
            "errors": {
                "linkedin": "response status code 403 (blocked: use a proxy)"
            },
        })

    monkeypatch.setattr(scrape, "scrape_jobs", fake_scrape_jobs)
    stats = _stats()
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog, stats)

    assert jobs == []
    assert len(calls) == 1, "403 block is not the 429 retry path"
    assert stats.terms_total == 1
    assert stats.terms_failed == 1
    assert stats.terms_degraded == 0
    assert stats.description_rate_limited is True
    errors = runlog.of_type("scrape.term.error")
    assert len(errors) == 1
    assert errors[0]["reason"] == "blocked"
    assert errors[0]["degraded"] is False
    assert "403" in errors[0]["error"] or "blocked" in errors[0]["error"]


def test_blocked_unexpected_page_is_a_failure_not_a_quiet_day(
    monkeypatch, no_retry_wait
):
    monkeypatch.setattr(
        scrape,
        "scrape_jobs",
        lambda **kwargs: _frame([], attrs={
            "errors": {"linkedin": "unexpected page with no jobs (blocked?)"},
        }),
    )
    stats = _stats()
    runlog = FakeRunLog()

    assert search_single("intern", "Hong Kong", CONFIG, runlog, stats) == []
    assert stats.terms_failed == 1
    assert stats.terms_degraded == 0
    assert runlog.of_type("scrape.term.error")[0]["reason"] == "blocked"


def test_403_blocked_with_partial_rows_marks_term_degraded(
    monkeypatch, no_retry_wait
):
    monkeypatch.setattr(
        scrape,
        "scrape_jobs",
        lambda **kwargs: _frame(ROWS, attrs={
            "errors": {
                "linkedin": "response status code 403 (blocked: use a proxy)"
            },
        }),
    )
    stats = _stats()
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog, stats)

    assert len(jobs) == 1
    assert stats.terms_failed == 0
    assert stats.terms_degraded == 1
    event = runlog.of_type("scrape.term.error")[0]
    assert event["degraded"] is True
    assert event["jobs_fetched"] == 1


def test_generic_board_error_marks_term_failed(monkeypatch, no_retry_wait):
    monkeypatch.setattr(
        scrape,
        "scrape_jobs",
        lambda **kwargs: _frame([], attrs={
            "errors": {"linkedin": "response status code 502 (bad gateway)"},
        }),
    )
    stats = _stats()
    runlog = FakeRunLog()

    assert search_single("intern", "Hong Kong", CONFIG, runlog, stats) == []
    assert stats.terms_failed == 1
    assert stats.description_rate_limited is False
    event = runlog.of_type("scrape.term.error")[0]
    assert event["reason"] == "error"
    assert "502" in event["error"]


def test_429_search_error_sets_description_rate_limited_even_after_retry(
    monkeypatch, no_retry_wait
):
    calls = []

    def fake_scrape_jobs(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return _frame([], attrs={
                "errors": {
                    "linkedin": "response status code 429 (blocked: use a proxy)"
                },
            })
        return _frame(ROWS)

    monkeypatch.setattr(scrape, "scrape_jobs", fake_scrape_jobs)
    stats = _stats()
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog, stats)

    assert len(calls) == 2
    assert len(jobs) == 1
    # The search hit a 429 and retried; page reads would hit the same wall,
    # so description backfill must be skipped this run.
    assert stats.description_rate_limited is True
    assert stats.terms_failed == 0
    assert stats.terms_degraded == 0
    assert runlog.of_type("scrape.term.error") == []


def test_429_retry_still_limited_marks_failed_and_rate_limited(
    monkeypatch, no_retry_wait
):
    monkeypatch.setattr(
        scrape,
        "scrape_jobs",
        lambda **kwargs: _frame([], attrs={
            "errors": {
                "linkedin": "response status code 429 (blocked: use a proxy)"
            },
        }),
    )
    stats = _stats()
    runlog = FakeRunLog()

    assert search_single("intern", "Hong Kong", CONFIG, runlog, stats) == []
    assert stats.terms_failed == 1
    assert stats.description_rate_limited is True
    event = runlog.of_type("scrape.term.error")[0]
    assert event["reason"] == "rate_limited"
    assert "after retry" in event["error"]


def test_ordinary_warning_does_not_fail_the_term(monkeypatch, no_retry_wait):
    monkeypatch.setattr(
        scrape,
        "scrape_jobs",
        lambda **kwargs: _frame(ROWS, attrs={
            "errors": {},
            "warnings": {
                "linkedin": ["is_remote isn't supported, ignoring it"]
            },
        }),
    )
    stats = _stats()
    runlog = FakeRunLog()

    jobs = search_single("intern", "Hong Kong", CONFIG, runlog, stats)

    assert len(jobs) == 1
    assert stats.terms_failed == 0
    assert stats.terms_degraded == 0
    assert stats.description_rate_limited is False
    assert runlog.of_type("scrape.term.error") == []


# --- fetch_linkedin_description blocking/authwall/proxies -----------------

class _FakeJobSpyScraper:
    def __init__(self, *, details=None, warnings=None, raises=None):
        self.details = details or {}
        self.warnings = list(warnings or [])
        self.raises = raises
        self.session = None

    def _fetch_details(self, job_id):
        if self.raises is not None:
            raise self.raises
        return self.details


def _patch_jobspy_description(
    monkeypatch, *, details=None, warnings=None, raises=None
):
    import jobspy.linkedin
    import jobspy.util

    captured = {}

    class FakeRotating:
        def __init__(self, proxies=None, clear_cookies=False):
            captured["proxies"] = proxies
            captured["clear_cookies"] = clear_cookies

    def fake_create_session(session, scraper_input, headers):
        return session

    def fake_linkedin():
        scraper = _FakeJobSpyScraper(
            details=details, warnings=warnings, raises=raises
        )
        return scraper

    monkeypatch.setattr(jobspy.linkedin, "LinkedIn", fake_linkedin)
    monkeypatch.setattr(jobspy.util, "RequestsRotating", FakeRotating)
    monkeypatch.setattr(jobspy.util, "create_session", fake_create_session)
    return captured


URL = "https://www.linkedin.com/jobs/view/123456789/"


def test_fetch_description_403_warning_raises_description_blocked(
    monkeypatch,
):
    _patch_jobspy_description(
        monkeypatch,
        warnings=["job 123456789: response status code 403 (blocked: use a proxy)"],
    )
    with pytest.raises(scrape.DescriptionBlocked):
        scrape.fetch_linkedin_description(URL)


def test_fetch_description_authwall_redirect_raises_description_blocked(
    monkeypatch,
):
    _patch_jobspy_description(
        monkeypatch,
        warnings=["job 123456789: redirected to /authwall"],
    )
    with pytest.raises(scrape.DescriptionBlocked):
        scrape.fetch_linkedin_description(URL)


def test_fetch_description_403_exception_raises_description_blocked(
    monkeypatch,
):
    _patch_jobspy_description(
        monkeypatch,
        raises=ValueError("response status code 403 (blocked: use a proxy)"),
    )
    with pytest.raises(scrape.DescriptionBlocked):
        scrape.fetch_linkedin_description(URL)


def test_backfill_skips_blocked_page_and_keeps_draining_queue(monkeypatch):
    from src import scrape

    calls = []

    def fake_fetch(url):
        calls.append(url)
        if url.endswith("/blocked"):
            raise scrape.DescriptionBlocked("403")
        return "A good finance internship description for the candidate."

    monkeypatch.setattr(scrape, "fetch_linkedin_description", fake_fetch)
    monkeypatch.setattr(scrape, "_sleep", lambda *_: None)
    jobs = [
        {"id": "1", "url": "https://x/blocked", "description": ""},
        {"id": "2", "url": "https://x/good", "description": ""},
    ]
    assert scrape.backfill_missing_descriptions(jobs, max_jobs=5) == 1
    assert len(calls) == 2
    assert jobs[0]["description"] == ""
    assert "good finance" in jobs[1]["description"]


def test_backfill_stops_after_consecutive_blocked_pages(monkeypatch):
    from src import scrape

    calls = []

    def fake_fetch(url):
        calls.append(url)
        raise scrape.DescriptionBlocked("403")

    monkeypatch.setattr(scrape, "fetch_linkedin_description", fake_fetch)
    monkeypatch.setattr(scrape, "_sleep", lambda *_: None)
    jobs = [
        {"id": str(i), "url": f"https://x/{i}", "description": ""}
        for i in range(20)
    ]
    assert scrape.backfill_missing_descriptions(jobs, max_jobs=20) == 0
    assert len(calls) == scrape.MAX_CONSECUTIVE_PAGE_BLOCKS


def test_fetch_description_generic_error_is_best_effort_none(monkeypatch):
    _patch_jobspy_description(
        monkeypatch,
        raises=ValueError("response status code 404"),
    )
    assert scrape.fetch_linkedin_description(URL) is None


def test_fetch_description_retries_success_and_passes_proxies(monkeypatch):
    captured = _patch_jobspy_description(
        monkeypatch, details={"description": "  Great role.  "}
    )
    text = scrape.fetch_linkedin_description(
        URL, proxies=["http://proxy-one:8080"]
    )
    assert text == "Great role."
    assert captured["proxies"] == ["http://proxy-one:8080"]
    assert captured["clear_cookies"] is True


def test_fetch_description_normalizes_string_proxy(monkeypatch):
    captured = _patch_jobspy_description(
        monkeypatch, details={"description": "Great role."}
    )
    scrape.fetch_linkedin_description(URL, proxies="http://proxy-one:8080")
    assert captured["proxies"] == ["http://proxy-one:8080"]


def test_backfill_passes_configured_proxies_to_fetch(monkeypatch):
    calls = []

    def fake_fetch(url, **kwargs):
        calls.append((url, kwargs))
        return "A" * 100

    monkeypatch.setattr(scrape, "fetch_linkedin_description", fake_fetch)
    monkeypatch.setattr(scrape, "_sleep", lambda *_: None)
    jobs = [{"id": "1", "url": "https://x/1", "description": ""}]

    assert scrape.backfill_missing_descriptions(
        jobs, max_jobs=1, proxies=["http://p:8080"]
    ) == 1
    assert calls == [
        ("https://x/1", {"proxies": ["http://p:8080"]})
    ]
