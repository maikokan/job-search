"""Tests for the Telegram notification module.

Covers the regular notify_telegram() path and the daily UNKNOWN digest
(notify_unknowns_digest) added in W15.
"""
from __future__ import annotations

import datetime
import json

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
