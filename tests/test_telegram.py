"""Tests for the Telegram notification module.

Covers the regular notify_telegram() path and the daily UNKNOWN digest
(notify_unknowns_digest) added in W15.
"""
from __future__ import annotations

import datetime
import json

import pytest


@pytest.fixture(autouse=True)
def _telegram_creds(monkeypatch):
    """Make the module independent of a real .env.

    notify_unknowns_digest() calls load_telegram_creds(), which raises when
    the token/channel are absent. The suite used to rely on another test
    module (src.cli -> load_dotenv) having populated them as a side effect.
    These tests stub urlopen, so dummy values are enough.
    """
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CRON_CHANNEL", "-1000000000000")

# --- format_unknown_digest ----------------------------------------------


def test_format_unknown_digest_includes_company_title_location():
    """Digest body must show company, title, location, and date per job."""
    from src.telegram import format_unknown_digest

    jobs = [
        {
            "company": "Axiom",
            "title": "Legal Consultant",
            "location": "Hong Kong",
            "scraped_at": "2026-06-25T16:39:06",
        },
        {
            "company": "TELUS Digital",
            "title": "Media Search Analyst",
            "location": "HK",
            "scraped_at": "2026-06-25T16:39:07",
        },
    ]
    out = format_unknown_digest(jobs)

    assert "2 UNKNOWN jobs" in out
    assert "Axiom" in out
    assert "Legal Consultant" in out
    assert "Hong Kong" in out
    assert "TELUS Digital" in out
    assert "Media Search Analyst" in out
    assert "2026-06-25" in out
    assert "Manual review" in out


def test_format_unknown_digest_empty_returns_empty():
    from src.telegram import format_unknown_digest

    assert format_unknown_digest([]) == ""


def test_format_unknown_digest_truncates_above_50():
    """Telegram has a 4096 char limit — cap the digest at 50 jobs."""
    from src.telegram import format_unknown_digest

    jobs = [
        {
            "company": f"Co{i}",
            "title": f"Job {i}",
            "location": "HK",
            "scraped_at": "2026-06-25",
        }
        for i in range(75)
    ]
    out = format_unknown_digest(jobs)
    assert "75 UNKNOWN jobs" in out
    assert "and 25 more (truncated)" in out
    # Only first 50 rendered
    assert "Co0" in out
    assert "Co49" in out
    assert "Co50" not in out


# --- _already_sent_today + state ----------------------------------------


def test_already_sent_today_false_when_no_state():
    from src.telegram import _already_sent_today

    assert _already_sent_today(None) is False
    assert _already_sent_today({}) is False
    assert _already_sent_today({"last_sent": "garbage"}) is False


def test_already_sent_today_true_when_today(tmp_path, monkeypatch):
    from src import telegram

    monkeypatch.setattr(telegram, "_UNKNOWN_DIGEST_STATE_PATH", tmp_path / "state.json")
    today = datetime.datetime.now().isoformat(timespec="seconds")
    (tmp_path / "state.json").write_text(json.dumps({"last_sent": today, "count": 5}))

    assert telegram._already_sent_today(telegram._load_unknown_digest_state()) is True


def test_already_sent_today_false_when_yesterday(tmp_path, monkeypatch):
    from src import telegram

    monkeypatch.setattr(telegram, "_UNKNOWN_DIGEST_STATE_PATH", tmp_path / "state.json")
    yesterday = (datetime.datetime.now() - datetime.timedelta(days=1)).isoformat(
        timespec="seconds"
    )
    (tmp_path / "state.json").write_text(json.dumps({"last_sent": yesterday, "count": 5}))

    assert telegram._already_sent_today(telegram._load_unknown_digest_state()) is False


# --- notify_unknowns_digest ---------------------------------------------


def test_notify_unknowns_digest_empty_list_is_noop():
    """No UNKNOWN jobs → no-op success."""
    from src.telegram import notify_unknowns_digest

    assert notify_unknowns_digest([]) is True


def test_notify_unknowns_digest_skipped_when_sent_today(tmp_path, monkeypatch):
    """If state file says we sent today, skip (no API call)."""
    from src import telegram

    state_path = tmp_path / "state.json"
    today = datetime.datetime.now().isoformat(timespec="seconds")
    state_path.write_text(json.dumps({"last_sent": today, "count": 5}))
    monkeypatch.setattr(telegram, "_UNKNOWN_DIGEST_STATE_PATH", state_path)

    sent_messages: list[dict] = []

    def fake_urlopen(req, timeout=15):
        sent_messages.append({"url": req.full_url, "data": req.data.decode()})
        raise AssertionError("should not have made API call")

    monkeypatch.setattr(telegram.urllib.request, "urlopen", fake_urlopen)

    jobs = [{"company": "Foo", "title": "Bar", "scraped_at": "2026-06-25"}]
    # Returns True (success = "skipped, already sent today")
    assert telegram.notify_unknowns_digest(jobs) is True
    assert sent_messages == []


def test_notify_unknowns_digest_force_sends_anyway(tmp_path, monkeypatch):
    """force=True bypasses the once-per-day check."""
    from src import telegram

    state_path = tmp_path / "state.json"
    today = datetime.datetime.now().isoformat(timespec="seconds")
    state_path.write_text(json.dumps({"last_sent": today, "count": 5}))
    monkeypatch.setattr(telegram, "_UNKNOWN_DIGEST_STATE_PATH", state_path)

    sent: list[dict] = []

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true}'  # http_retry reads the body

    def fake_urlopen(req, timeout=15):
        sent.append({"url": req.full_url, "data": req.data.decode()})
        return FakeResp()

    monkeypatch.setattr(telegram.urllib.request, "urlopen", fake_urlopen)

    jobs = [{"company": "Foo", "title": "Bar", "scraped_at": "2026-06-25"}]
    assert telegram.notify_unknowns_digest(jobs, force=True) is True
    assert len(sent) == 1
    # Verify message body was URL-encoded into the POST data
    assert "Foo" in sent[0]["data"]


def test_notify_unknowns_digest_writes_state_after_send(tmp_path, monkeypatch):
    """After a successful send, state file is updated with current time + count."""
    from src import telegram

    state_path = tmp_path / "state.json"
    monkeypatch.setattr(telegram, "_UNKNOWN_DIGEST_STATE_PATH", state_path)
    assert not state_path.exists()

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true}'  # http_retry reads the body

    monkeypatch.setattr(
        telegram.urllib.request, "urlopen", lambda req, timeout=15: FakeResp()
    )

    jobs = [
        {"company": "Co1", "title": "T1", "scraped_at": "2026-06-25"},
        {"company": "Co2", "title": "T2", "scraped_at": "2026-06-25"},
        {"company": "Co3", "title": "T3", "scraped_at": "2026-06-25"},
    ]
    assert telegram.notify_unknowns_digest(jobs) is True

    saved = json.loads(state_path.read_text())
    assert saved["count"] == 3
    assert "last_sent" in saved
    # Last-sent should be today
    last = datetime.datetime.fromisoformat(saved["last_sent"])
    assert last.date() == datetime.date.today()


# --- Review digest (undecided jobs) --------------------------------------


def test_format_review_digest_has_no_special_header():
    from src.telegram import format_review_digest

    text = format_review_digest([
        {
            "company": "BNP Paribas",
            "title": "Quantitative Analyst",
            "url": "https://example.com/job",
            "description": "Build pricing models.",
        }
    ])
    assert "Worth a look" not in text
    assert "not rejected" not in text
    assert "classifier was unsure" not in text
    assert "BNP Paribas" in text
    assert "Quantitative Analyst" in text
    assert "https://example.com/job" in text


def test_notify_review_digest_sends_each_job_once(tmp_path, monkeypatch):
    from src import telegram

    state_path = tmp_path / "review.json"
    monkeypatch.setattr(telegram, "_REVIEW_DIGEST_STATE_PATH", state_path)
    sent = []
    monkeypatch.setattr(
        telegram, "send_message",
        lambda text, **kwargs: sent.append(text) or True,
    )

    jobs = [{
        "id": "job-1",
        "company": "BNP Paribas",
        "title": "Quantitative Analyst",
        "url": "https://example.com/1",
    }]
    assert telegram.notify_review_digest(jobs) is True
    assert len(sent) == 1
    # The same job is never repeated.
    assert telegram.notify_review_digest(jobs) is True
    assert len(sent) == 1

    jobs.append({
        "id": "job-2",
        "company": "Nomura",
        "title": "Research Analyst",
        "url": "https://example.com/2",
    })
    assert telegram.notify_review_digest(jobs) is True
    assert len(sent) == 2
    assert "Nomura" in sent[-1]


def test_review_digest_batches_never_split_html_tags(tmp_path, monkeypatch):
    """A large digest is split on whole job blocks, not mid-tag.

    The live run sent 68 jobs in one 6.8k-character message; the generic
    splitter cut an opening <b> in half and Telegram answered 400 Bad Request.
    """
    from src import telegram

    monkeypatch.setattr(
        telegram, "_REVIEW_DIGEST_STATE_PATH", tmp_path / "review.json"
    )
    sent = []
    monkeypatch.setattr(
        telegram, "send_message",
        lambda text, **kwargs: sent.append(text) or True,
    )
    jobs = [
        {
            "id": f"job-{i}",
            "company": f"Company {i} " + "y" * 40,
            "title": "Quantitative Analyst " + "x" * 120,
            "url": f"https://example.com/{i}",
        }
        for i in range(60)
    ]
    assert telegram.notify_review_digest(jobs) is True
    assert len(sent) >= 2
    for batch in sent:
        assert len(batch) <= 3800
        assert batch.count("<b>") == batch.count("</b>")
        assert batch.count("<i>") == batch.count("</i>")


def test_notify_review_digest_does_not_mark_jobs_when_send_fails(
    tmp_path, monkeypatch
):
    from src import telegram

    state_path = tmp_path / "review.json"
    monkeypatch.setattr(telegram, "_REVIEW_DIGEST_STATE_PATH", state_path)
    monkeypatch.setattr(telegram, "send_message", lambda *a, **k: False)

    jobs = [{"id": "job-1", "company": "BNP", "title": "Quant"}]
    assert telegram.notify_review_digest(jobs) is False
    assert not state_path.exists() or "job-1" not in state_path.read_text()


def test_job_message_prefers_the_summary_over_raw_board_metadata():
    from src.telegram import format_job_message

    text = format_job_message({
        "company": "Hitachi Rail",
        "title": "Finance Accounting Intern",
        "location": "Hong Kong, Hong Kong SAR",
        "url": "https://example.com/job",
        "description": "Location: Hong Kong Job ID: R0152797 Company Name: Hitachi Rail About Us ...",
        "summary": (
            "Six-month accounts payable internship in the finance team, "
            "covering invoices, T&E claims and month-end support."
        ),
    })
    assert "Six-month accounts payable internship" in text
    assert "Job ID:" not in text
    assert "Location: Hong Kong" not in text


def test_job_message_has_a_fallback_body_when_nothing_was_scraped():
    from src.telegram import format_job_message

    text = format_job_message({
        "company": "Hitachi Rail",
        "title": "Finance Accounting Intern",
        "location": "Hong Kong",
        "url": "https://example.com/job",
    })
    assert "Hitachi Rail" in text
    assert "Finance Accounting Intern" in text
    assert "Hong Kong" not in text
    assert "No description was supplied" in text
    assert "https://example.com/job" in text


def test_clean_desc_strips_the_linkedin_metadata_block():
    from src.telegram import clean_desc

    raw = (
        "Location: Hong Kong Job ID: R0152797 Date Posted: 2026-11-25 "
        "Company Name: Hitachi Rail Profession (Job Category): "
        "Administration & Facilities Job Schedule: Full time "
        "Work Arrangement: Onsite About Us A career at Hitachi Rail ..."
    )
    out = clean_desc(raw)
    assert not out.startswith("Location:")
    assert out.startswith("About Us")


def test_clean_summary_rejects_batch_relative_text():
    from src.enrich import _clean_summary

    assert _clean_summary(
        "Second CICC Delta One trader posting on the same desk, with a lower "
        "experience bar and a stronger emphasis on execution."
    ) is None
    assert _clean_summary(
        "A standalone corporate banking analyst summary with duties, "
        "requirements and team context."
    ) is not None


def test_trim_to_sentences_stops_at_a_complete_sentence():
    from src.telegram import trim_to_sentences

    text = (
        "First sentence " + "with enough detail to be useful " * 7 + ". "
        "Second sentence " + "adds the duties and team context " * 7 + ". "
        "Third sentence " + "covers requirements and conditions " * 7 + ". "
        "Fourth sentence should not be needed."
    )
    out = trim_to_sentences(text, target=500, max_chars=600)
    assert out.endswith(".")
    assert "..." not in out
    assert "Fourth sentence" not in out


def test_trim_to_sentences_never_ends_with_an_ellipsis():
    from src.telegram import trim_to_sentences

    text = (
        "Analysis of the client’s situation, including risks, challenges "
        "and potential opportunities. Preparation of business cases and "
        "market analysis for the team. This final sentence is extra."
    )
    out = trim_to_sentences(text, target=500, max_chars=600)
    assert not out.endswith("...")
    assert out.endswith(".")
    assert "Analysis of the client’s" in out


def test_trim_to_sentences_shortens_a_long_summary_at_sentence_boundary():
    from src.telegram import trim_to_sentences

    text = " ".join(["Word"] * 400) + "."
    out = trim_to_sentences(text, target=500, max_chars=600)
    assert len(out) <= 603
    assert out.endswith(".")
    assert "..." not in out


def test_review_digest_block_uses_the_full_job_layout():
    from src.telegram import format_review_digest

    text = format_review_digest([{
        "company": "CityGrad",
        "title": "Junior Private Equity Analyst",
        "location": "Hong Kong",
        "description": "Graduate analyst role supporting the Deals team at a PE placement firm.",
        "url": "https://example.com/job",
    }])
    assert "CityGrad" in text
    assert "Junior Private Equity Analyst" in text
    assert "Hong Kong" not in text
    assert "Graduate analyst role" in text
    assert "https://example.com/job" in text


# --- trim_to_sentences hard cap -------------------------------------------

def test_trim_to_sentences_honors_hard_cap_for_one_giant_sentence():
    from src.telegram import trim_to_sentences

    text = ("word " * 500).strip() + "."
    out = trim_to_sentences(text, target=500, max_chars=600)
    assert len(out) <= 600
    assert out.endswith(".")
    assert "..." not in out


def test_trim_to_sentences_honors_hard_cap_for_single_unbroken_token():
    from src.telegram import trim_to_sentences

    text = "A" * 2500 + "."
    out = trim_to_sentences(text, target=500, max_chars=600)
    assert len(out) <= 600
    assert out.endswith(".")
    assert "..." not in out


def test_trim_to_sentences_does_not_overflow_for_candidate_allowance():
    from src.telegram import trim_to_sentences

    first = "Short first sentence with enough detail."
    second = "Second sentence " + ("x" * 620) + "."
    out = trim_to_sentences(f"{first} {second}", target=500, max_chars=600)
    assert len(out) <= 600
    assert out.endswith(".")
    assert "..." not in out
    # Whole-sentence preference: keep the first sentence instead of an
    # overflowing partial candidate.
    assert out == first


def test_trim_to_sentences_never_ends_with_ellipsis_and_caps_long_text():
    from src.telegram import trim_to_sentences

    text = "This is a long sentence " + ("with clauses, " * 100) + "and an end."
    out = trim_to_sentences(text, target=500, max_chars=600)
    assert len(out) <= 600
    assert out.endswith(".")
    assert not out.endswith("...")


# --- Missing Telegram credentials are graceful ----------------------------

def test_notify_telegram_missing_creds_returns_false(monkeypatch):
    from src import telegram

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CRON_CHANNEL", raising=False)
    jobs = [{"company": "Acme", "title": "Analyst", "url": "https://x/1"}]
    assert telegram.notify_telegram(jobs) is False


def test_notify_unknowns_digest_missing_creds_returns_false(monkeypatch):
    from src import telegram

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CRON_CHANNEL", raising=False)
    jobs = [{"company": "Acme", "title": "Analyst", "scraped_at": "2026-06-25"}]
    assert telegram.notify_unknowns_digest(jobs) is False


def test_send_message_missing_creds_returns_false(monkeypatch):
    from src import telegram

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CRON_CHANNEL", raising=False)
    assert telegram.send_message("hello") is False


# --- Atomic state writes ---------------------------------------------------

def test_save_unknown_digest_state_is_atomic_and_valid_json(
    tmp_path, monkeypatch
):
    from src import telegram

    state_path = tmp_path / "state.json"
    monkeypatch.setattr(telegram, "_UNKNOWN_DIGEST_STATE_PATH", state_path)

    telegram._save_unknown_digest_state("2026-12-26T10:00:00", 4)

    saved = json.loads(state_path.read_text())
    assert saved == {"last_sent": "2026-12-26T10:00:00", "count": 4}
    leftovers = [
        p for p in tmp_path.iterdir()
        if p.name != state_path.name
    ]
    assert leftovers == []


def test_save_review_digest_state_is_atomic_and_valid_json(
    tmp_path, monkeypatch
):
    from src import telegram

    state_path = tmp_path / "review.json"
    monkeypatch.setattr(telegram, "_REVIEW_DIGEST_STATE_PATH", state_path)

    telegram._save_review_digest_state({"job-1": "2026-12-26"})

    saved = json.loads(state_path.read_text())
    assert saved == {"seen": {"job-1": "2026-12-26"}}
    leftovers = [
        p for p in tmp_path.iterdir()
        if p.name != state_path.name
    ]
    assert leftovers == []


def test_atomic_write_keeps_old_state_when_replace_fails(tmp_path, monkeypatch):
    from src import telegram

    state_path = tmp_path / "review.json"
    monkeypatch.setattr(telegram, "_REVIEW_DIGEST_STATE_PATH", state_path)
    state_path.write_text(json.dumps({"seen": {"old": "2026-12-01"}}))

    def boom(src, dst):
        raise RuntimeError("replace failed")

    monkeypatch.setattr(telegram.os, "replace", boom)
    with pytest.raises(RuntimeError, match="replace failed"):
        telegram._save_review_digest_state({"new": "2026-12-26"})

    assert json.loads(state_path.read_text()) == {"seen": {"old": "2026-12-01"}}
    leftovers = [p for p in tmp_path.iterdir() if p.name != "review.json"]
    assert leftovers == []


def test_atomic_unknown_state_removes_temp_file_when_serialization_fails(
    tmp_path, monkeypatch
):
    from src import telegram

    state_path = tmp_path / "unknown.json"
    monkeypatch.setattr(telegram, "_UNKNOWN_DIGEST_STATE_PATH", state_path)

    def boom(payload, fh, **kwargs):
        raise RuntimeError("json failure")

    monkeypatch.setattr(telegram.json, "dump", boom)
    with pytest.raises(RuntimeError, match="json failure"):
        telegram._save_unknown_digest_state("2026-12-26T10:00:00", 4)

    assert not state_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_review_digest_persists_pruned_state_with_nothing_to_send(
    tmp_path, monkeypatch
):
    from src import telegram

    state_path = tmp_path / "review.json"
    monkeypatch.setattr(telegram, "_REVIEW_DIGEST_STATE_PATH", state_path)
    old = (
        datetime.date.today() - datetime.timedelta(days=60)
    ).isoformat()
    today = datetime.date.today().isoformat()
    state_path.write_text(json.dumps({
        "seen": {"expired-job": old, "seen-job": today}
    }))

    sent = []
    monkeypatch.setattr(
        telegram, "send_message",
        lambda text, **kwargs: sent.append(text) or True,
    )

    assert telegram.notify_review_digest([
        {"id": "seen-job", "company": "Acme", "title": "Analyst"}
    ]) is True
    assert sent == []
    saved = json.loads(state_path.read_text())
    assert "expired-job" not in saved["seen"]
    assert saved["seen"]["seen-job"] == today


# --- HTML escaping of all user fields -------------------------------------

def test_format_job_message_escapes_company_title_summary_and_url():
    from src.telegram import format_job_message

    text = format_job_message({
        "company": "Acme <& Co>",
        "title": "R&D <Analyst>",
        "url": "https://example.com/job?a=1&b=<2>",
        "summary": (
            "A substantive summary with <tags> & ampersands, covering the "
            "role duties, qualifications and team context for the candidate."
        ),
    })
    assert "Acme <& Co>" not in text
    assert "Acme &lt;&amp; Co&gt;" in text
    assert "R&amp;D &lt;Analyst&gt;" in text
    assert "a=1&amp;b=&lt;2&gt;" in text
    assert "<tags>" not in text
    assert "&lt;tags&gt; &amp; ampersands" in text


def test_format_unknown_digest_escapes_every_user_field():
    from src.telegram import format_unknown_digest

    text = format_unknown_digest([{
        "company": "Acme <& Co>",
        "title": "R&D <Analyst>",
        "location": "HK <&>",
        "scraped_at": "<2026&06>25T00:00:00",
    }])
    assert "<&" not in text
    assert "Acme &lt;&amp; Co&gt;" in text
    assert "R&amp;D &lt;Analyst&gt;" in text
    assert "HK &lt;&amp;&gt;" in text
    assert "&lt;2026&amp;06" in text


# --- enrich: fit coercion + partial batch fallback ------------------------

def test_coerce_fit_handles_invalid_and_clamps_values():
    from src.enrich import _coerce_fit

    assert _coerce_fit("high") is None
    assert _coerce_fit("N/A") is None
    assert _coerce_fit(None) is None
    assert _coerce_fit(True) is None
    assert _coerce_fit([7]) is None
    assert _coerce_fit(float("nan")) is None
    assert _coerce_fit(float("inf")) is None
    assert _coerce_fit("7.5") == 7.5
    assert _coerce_fit(-3) == 0.0
    assert _coerce_fit(42) == 10.0


def test_enrich_batch_invalid_fit_does_not_crash(monkeypatch):
    from src import enrich

    summary = (
        "A complete standalone summary with day-to-day duties, key "
        "qualifications and team reporting context for the candidate."
    )
    monkeypatch.setattr(
        enrich,
        "_enrich_one_batch",
        lambda batch, *a, **k: {
            0: {"summary": summary, "fit": "high"}
        },
    )
    jobs = [{"title": "Analyst", "company": "Acme", "description": "x" * 100}]
    enrich.enrich_batch(
        jobs,
        {"model": "m", "endpoint": "http://x", "enrich_batch_size": 1},
    )

    assert jobs[0]["summary"] == summary
    assert jobs[0]["fit_score"] is None
    assert jobs[0]["enriched_at"] is not None


def test_enrich_batch_partial_results_retries_missing_one_by_one(
    monkeypatch
):
    from src import enrich

    summary_a = (
        "First complete standalone summary with day-to-day duties, key "
        "qualifications and team reporting context for the candidate."
    )
    summary_b = (
        "Second complete standalone summary with day-to-day duties, key "
        "qualifications and team reporting context for the candidate."
    )
    calls = []

    def fake_enrich_one_batch(batch, *a, **k):
        calls.append([job["title"] for job in batch])
        if len(batch) == 2:
            # Partial: only index 0 came back.
            return {0: {"summary": summary_a, "fit": 8}}
        if batch[0]["title"] == "Job B":
            return {0: {"summary": summary_b, "fit": 6}}
        return {}

    monkeypatch.setattr(enrich, "_enrich_one_batch", fake_enrich_one_batch)
    jobs = [
        {"title": "Job A", "company": "Acme", "description": "a" * 100},
        {"title": "Job B", "company": "Acme", "description": "b" * 100},
    ]
    enrich.enrich_batch(
        jobs,
        {"model": "m", "endpoint": "http://x", "enrich_batch_size": 2},
    )

    assert calls == [["Job A", "Job B"], ["Job B"]]
    assert jobs[0]["summary"] == summary_a
    assert jobs[0]["fit_score"] == 8.0
    assert jobs[0]["enriched_at"] is not None
    assert jobs[1]["summary"] == summary_b
    assert jobs[1]["fit_score"] == 6.0
    assert jobs[1]["enriched_at"] is not None


def test_enrich_batch_unrecovered_missing_item_stays_unstamped(monkeypatch):
    from src import enrich

    summary_a = (
        "First complete standalone summary with day-to-day duties, key "
        "qualifications and team reporting context for the candidate."
    )
    calls = []

    def fake_enrich_one_batch(batch, *a, **k):
        calls.append([job["title"] for job in batch])
        if len(batch) == 2:
            return {0: {"summary": summary_a, "fit": 8}}
        return {}

    monkeypatch.setattr(enrich, "_enrich_one_batch", fake_enrich_one_batch)
    jobs = [
        {"title": "Job A", "company": "Acme", "description": "a" * 100},
        {"title": "Job B", "company": "Acme", "description": "b" * 100},
    ]
    enrich.enrich_batch(
        jobs,
        {"model": "m", "endpoint": "http://x", "enrich_batch_size": 2},
    )

    assert calls == [["Job A", "Job B"], ["Job B"]]
    assert jobs[0]["summary"] == summary_a
    assert jobs[1]["summary"] is None
    assert jobs[1]["fit_score"] is None
    assert "enriched_at" not in jobs[1]


def test_clean_summary_rejects_ellipsis_and_short_text():
    from src.enrich import _clean_summary

    long_text = (
        "A substantive standalone summary covering duties, qualifications "
        "and team context for the candidate"
    )
    assert _clean_summary(long_text + "...") is None
    assert _clean_summary(long_text + "…") is None
    assert _clean_summary("Too short.") is None
    assert _clean_summary(long_text) == long_text + "."


# --- http_retry ------------------------------------------------------------

class _FakeHTTPResponse:
    def __init__(self, body=b"ok"):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


def _http_request():
    import urllib.request

    return urllib.request.Request("https://example.com/hook", data=b"x")


def test_http_retry_retries_5xx_then_succeeds(monkeypatch):
    import urllib.error

    from src import http_retry

    calls = []
    sleeps = []

    def fake_urlopen(req, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            raise urllib.error.HTTPError(
                req.full_url, 503, "unavailable", {}, None
            )
        return _FakeHTTPResponse(b"done")

    monkeypatch.setattr(http_retry.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(http_retry.time, "sleep", lambda s: sleeps.append(s))

    out = http_retry._request_with_retry(
        _http_request(), timeout=5, attempts=3, base_backoff_s=0.0
    )
    assert out == b"done"
    assert len(calls) == 3
    assert len(sleeps) == 2


def test_http_retry_retries_429_then_raises(monkeypatch):
    import urllib.error

    from src import http_retry

    calls = []

    def fake_urlopen(req, timeout):
        calls.append(timeout)
        raise urllib.error.HTTPError(req.full_url, 429, "slow down", {}, None)

    monkeypatch.setattr(http_retry.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(http_retry.time, "sleep", lambda s: None)

    with pytest.raises(urllib.error.HTTPError) as excinfo:
        http_retry._request_with_retry(
            _http_request(), timeout=5, attempts=3, base_backoff_s=0.0
        )
    assert excinfo.value.code == 429
    assert len(calls) == 3


def test_http_retry_does_not_retry_other_4xx(monkeypatch):
    import urllib.error

    from src import http_retry

    calls = []
    sleeps = []

    def fake_urlopen(req, timeout):
        calls.append(timeout)
        raise urllib.error.HTTPError(req.full_url, 400, "bad request", {}, None)

    monkeypatch.setattr(http_retry.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(http_retry.time, "sleep", lambda s: sleeps.append(s))

    with pytest.raises(urllib.error.HTTPError) as excinfo:
        http_retry._request_with_retry(
            _http_request(), timeout=5, attempts=3, base_backoff_s=0.0
        )
    assert excinfo.value.code == 400
    assert len(calls) == 1
    assert sleeps == []


def test_http_retry_retries_urlerror_and_timeout(monkeypatch):
    import urllib.error

    from src import http_retry

    errors = [
        urllib.error.URLError("temporary"),
        TimeoutError("timed out"),
    ]
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(timeout)
        if errors:
            raise errors.pop(0)
        return _FakeHTTPResponse(b"ok")

    monkeypatch.setattr(http_retry.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(http_retry.time, "sleep", lambda s: None)

    out = http_retry._request_with_retry(
        _http_request(), timeout=5, attempts=3, base_backoff_s=0.0
    )
    assert out == b"ok"
    assert len(calls) == 3


def test_http_retry_rejects_non_positive_attempts():
    from src import http_retry

    with pytest.raises(ValueError):
        http_retry._request_with_retry(_http_request(), timeout=5, attempts=0)
