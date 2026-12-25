"""Tests for the application lifecycle helpers in src/db.py.

Covers `set_application_status` (transition matrix, date ordering, no-commit
contract) and `ghost_stale_applications` (auto-ghost sweep).

Regression guard: `set_application_status` used to overwrite the fetched row
with its `application_status` string, so `current_applied` / `current_responded`
became single characters. That made every `applied -> rejected|offered`
transition fail with "responded_at before applied_at" (e.g. '2026-11-18' < 'p').
"""
import datetime
import sqlite3

import pytest

from src.db import (
    ghost_stale_applications,
    set_application_status,
    setup_database,
)

# --- helpers ----------------------------------------------------------------


@pytest.fixture
def conn(tmp_path):
    """Fresh SQLite database with one un-classified job, id 'j1'."""
    db_path = tmp_path / "jobs.db"
    c = setup_database(str(db_path))
    c.execute(
        "INSERT INTO jobs (id, title, company, url, status) "
        "VALUES ('j1', 'Analyst', 'Acme', 'http://example.com/j1', 'unknown')"
    )
    c.commit()
    yield c
    c.close()


def _row(conn, job_id="j1"):
    """Return (application_status, applied_at, responded_at) as a tuple."""
    r = conn.execute(
        "SELECT application_status, applied_at, responded_at FROM jobs WHERE id = ?",
        (job_id,),
    ).fetchone()
    assert r is not None
    return (r[0], r[1], r[2])


def _today():
    return datetime.date.today().isoformat()


def _days_ago(n):
    return (datetime.date.today() - datetime.timedelta(days=n)).isoformat()


# --- legal transitions ------------------------------------------------------


def test_none_to_applied(conn):
    """none -> applied sets applied_at and clears responded_at."""
    assert _row(conn) == ("none", None, None)

    ok, reason = set_application_status(conn, "j1", "applied", applied_at="2026-11-01")

    assert (ok, reason) == (True, "ok")
    assert _row(conn) == ("applied", "2026-11-01", None)


def test_applied_to_rejected(conn):
    """applied -> rejected works (regression: used to fail on the row/str bug)."""
    assert set_application_status(conn, "j1", "applied", applied_at="2026-11-01") == (
        True,
        "ok",
    )

    ok, reason = set_application_status(
        conn, "j1", "rejected", responded_at="2026-11-18"
    )

    assert (ok, reason) == (True, "ok")
    # Original applied_at is preserved; responded_at is written.
    assert _row(conn) == ("rejected", "2026-11-01", "2026-11-18")


def test_applied_to_offered(conn):
    """applied -> offered works and preserves applied_at."""
    set_application_status(conn, "j1", "applied", applied_at="2026-10-05")

    ok, reason = set_application_status(
        conn, "j1", "offered", responded_at="2026-10-20"
    )

    assert (ok, reason) == (True, "ok")
    assert _row(conn) == ("offered", "2026-10-05", "2026-10-20")


def test_applied_to_ghosted_leaves_responded_at_null(conn):
    """applied -> ghosted means no human response: responded_at stays NULL."""
    set_application_status(conn, "j1", "applied", applied_at="2026-09-01")

    ok, reason = set_application_status(conn, "j1", "ghosted")

    assert (ok, reason) == (True, "ok")
    status, applied, responded = _row(conn)
    assert status == "ghosted"
    assert applied == "2026-09-01"
    assert responded is None


def test_applied_to_rejected_same_day_is_allowed(conn):
    """responded_at == applied_at satisfies the >= rule."""
    set_application_status(conn, "j1", "applied", applied_at="2026-11-18")

    assert set_application_status(
        conn, "j1", "rejected", responded_at="2026-11-18"
    ) == (True, "ok")


# --- ghosted (late response) branch ----------------------------------------


def test_ghosted_to_rejected_keeps_original_applied_at(conn):
    """ghosted -> rejected is legal (late response) and keeps applied_at."""
    set_application_status(conn, "j1", "applied", applied_at="2026-08-01")
    set_application_status(conn, "j1", "ghosted")

    ok, reason = set_application_status(
        conn, "j1", "rejected", responded_at="2026-09-15"
    )

    assert (ok, reason) == (True, "ok")
    assert _row(conn) == ("rejected", "2026-08-01", "2026-09-15")


def test_ghosted_to_offered_keeps_original_applied_at(conn):
    """ghosted -> offered is legal (late response) and keeps applied_at."""
    set_application_status(conn, "j1", "applied", applied_at="2026-08-01")
    set_application_status(conn, "j1", "ghosted")

    ok, reason = set_application_status(
        conn, "j1", "offered", responded_at="2026-09-20"
    )

    assert (ok, reason) == (True, "ok")
    assert _row(conn) == ("offered", "2026-08-01", "2026-09-20")


def test_ghosted_rejects_responded_before_applied(conn):
    """The >= rule also applies on the ghosted late-response path."""
    set_application_status(conn, "j1", "applied", applied_at="2026-08-01")
    set_application_status(conn, "j1", "ghosted")

    ok, reason = set_application_status(
        conn, "j1", "rejected", responded_at="2026-07-31"
    )

    assert (ok, reason) == (False, "responded_at before applied_at")
    assert _row(conn) == ("ghosted", "2026-08-01", None)


# --- re-engagement and reset ------------------------------------------------


@pytest.mark.parametrize("terminal", ["rejected", "offered", "ghosted"])
def test_terminal_to_applied_reengagement(conn, terminal):
    """Any terminal state -> applied clears responded_at and sets a new applied_at."""
    set_application_status(conn, "j1", "applied", applied_at="2026-05-01")
    if terminal == "ghosted":
        assert set_application_status(conn, "j1", "ghosted") == (True, "ok")
        assert _row(conn) == ("ghosted", "2026-05-01", None)
    else:
        assert set_application_status(
            conn, "j1", terminal, responded_at="2026-06-01"
        ) == (True, "ok")
        assert _row(conn) == (terminal, "2026-05-01", "2026-06-01")

    ok, reason = set_application_status(
        conn, "j1", "applied", applied_at="2026-11-18"
    )

    assert (ok, reason) == (True, "ok")
    assert _row(conn) == ("applied", "2026-11-18", None)


@pytest.mark.parametrize("state", ["applied", "rejected", "offered", "ghosted"])
def test_any_state_to_none_resets_dates(conn, state):
    """Any state -> none clears both dates."""
    set_application_status(conn, "j1", "applied", applied_at="2026-05-01")
    if state in ("rejected", "offered"):
        set_application_status(conn, "j1", state, responded_at="2026-06-01")
    elif state == "ghosted":
        set_application_status(conn, "j1", "ghosted")

    ok, reason = set_application_status(conn, "j1", "none")

    assert (ok, reason) == (True, "ok")
    assert _row(conn) == ("none", None, None)


# --- illegal transitions ----------------------------------------------------


@pytest.mark.parametrize("target", ["rejected", "offered", "ghosted"])
def test_none_rejects_response_targets(conn, target):
    """An untracked job (none) cannot jump straight to rejected/offered/ghosted."""
    ok, reason = set_application_status(conn, "j1", target, responded_at="2026-11-18")

    assert (ok, reason) == (False, "invalid transition")
    assert _row(conn) == ("none", None, None)


@pytest.mark.parametrize("source", ["rejected", "offered"])
@pytest.mark.parametrize("target", ["rejected", "offered", "ghosted"])
def test_terminal_rejects_other_terminals(conn, source, target):
    """Terminal -> terminal (other than applied/none) is invalid."""
    set_application_status(conn, "j1", "applied", applied_at="2026-05-01")
    assert set_application_status(
        conn, "j1", source, responded_at="2026-06-01"
    ) == (True, "ok")
    before = _row(conn)

    ok, reason = set_application_status(conn, "j1", target, responded_at="2026-07-01")

    assert (ok, reason) == (False, "invalid transition")
    assert _row(conn) == before


def test_ghosted_rejects_ghosted(conn):
    """ghosted -> ghosted is not a legal transition (only applied -> ghosted)."""
    set_application_status(conn, "j1", "applied", applied_at="2026-05-01")
    set_application_status(conn, "j1", "ghosted")

    ok, reason = set_application_status(conn, "j1", "ghosted")

    assert (ok, reason) == (False, "invalid transition")
    assert _row(conn) == ("ghosted", "2026-05-01", None)


def test_invalid_target(conn):
    """Unknown target names are rejected without touching the row."""
    ok, reason = set_application_status(conn, "j1", "interviewing")

    assert (ok, reason) == (False, "invalid target")
    assert _row(conn) == ("none", None, None)


def test_job_not_found(conn):
    """Missing job id returns 'job not found'."""
    ok, reason = set_application_status(conn, "no-such-id", "applied")

    assert (ok, reason) == (False, "job not found")


# --- date validation --------------------------------------------------------


def test_responded_before_applied_is_rejected(conn):
    """responded_at < applied_at must not be written."""
    set_application_status(conn, "j1", "applied", applied_at="2026-11-18")
    before = _row(conn)

    ok, reason = set_application_status(
        conn, "j1", "rejected", responded_at="2026-11-17"
    )

    assert (ok, reason) == (False, "responded_at before applied_at")
    assert _row(conn) == before


def test_responded_before_existing_applied_at_is_rejected(conn):
    """The comparison uses the stored applied_at, not just the caller's dates."""
    set_application_status(conn, "j1", "applied", applied_at=_days_ago(-10))  # future
    before = _row(conn)

    ok, reason = set_application_status(conn, "j1", "offered", responded_at=_today())

    assert (ok, reason) == (False, "responded_at before applied_at")
    assert _row(conn) == before


def test_invalid_date_format(conn):
    """Unparseable dates return an error instead of raising."""
    ok, reason = set_application_status(conn, "j1", "applied", applied_at="18/11/2026")

    assert ok is False
    assert reason.startswith("invalid date format")
    assert _row(conn) == ("none", None, None)


def test_legacy_iso_datetime_is_truncated(conn):
    """Legacy datetime input is stored date-only."""
    ok, reason = set_application_status(
        conn, "j1", "applied", applied_at="2026-11-01T12:34:56"
    )

    assert (ok, reason) == (True, "ok")
    assert _row(conn) == ("applied", "2026-11-01", None)


def test_missing_dates_fall_back_to_today(conn):
    """Omitting the date args uses today for both applied_at and responded_at."""
    assert set_application_status(conn, "j1", "applied") == (True, "ok")
    assert _row(conn) == ("applied", _today(), None)

    assert set_application_status(conn, "j1", "rejected") == (True, "ok")
    assert _row(conn) == ("rejected", _today(), _today())


def test_blank_date_falls_back_to_today(conn):
    """Empty-string date args are treated like None (today)."""
    assert set_application_status(conn, "j1", "applied", applied_at="") == (True, "ok")
    assert _row(conn) == ("applied", _today(), None)


# --- transaction contract ---------------------------------------------------


def test_does_not_commit(conn, tmp_path):
    """set_application_status leaves the transaction open for the caller."""
    assert conn.in_transaction is False
    set_application_status(conn, "j1", "applied", applied_at="2026-11-01")

    assert conn.in_transaction is True

    # An independent connection must not see the uncommitted update.
    other = sqlite3.connect(str(tmp_path / "jobs.db"))
    try:
        seen = other.execute(
            "SELECT application_status FROM jobs WHERE id = 'j1'"
        ).fetchone()
        assert seen[0] == "none"

        conn.rollback()
        assert _row(conn) == ("none", None, None)

        seen = other.execute(
            "SELECT application_status FROM jobs WHERE id = 'j1'"
        ).fetchone()
        assert seen[0] == "none"
    finally:
        other.close()


# --- ghost_stale_applications ----------------------------------------------


def test_ghost_stale_applications_promotes_old_applied(conn):
    """applied rows older than the cutoff become ghosted; responded_at stays NULL."""
    set_application_status(conn, "j1", "applied", applied_at=_days_ago(45))

    changed = ghost_stale_applications(conn, ghosted_after_days=30)

    assert changed == 1
    assert _row(conn) == ("ghosted", _days_ago(45), None)


def test_ghost_stale_applications_leaves_recent_applied(conn):
    """applied rows inside the window are untouched."""
    set_application_status(conn, "j1", "applied", applied_at=_days_ago(5))

    changed = ghost_stale_applications(conn, ghosted_after_days=30)

    assert changed == 0
    assert _row(conn) == ("applied", _days_ago(5), None)


def test_ghost_stale_applications_boundary_is_strict(conn):
    """Exactly `ghosted_after_days` old is not yet stale (strict `<`)."""
    set_application_status(conn, "j1", "applied", applied_at=_days_ago(30))

    changed = ghost_stale_applications(conn, ghosted_after_days=30)

    assert changed == 0
    assert _row(conn)[0] == "applied"


@pytest.mark.parametrize("days", [0, -1])
def test_ghost_stale_applications_disabled(conn, days):
    """A non-positive threshold disables the sweep."""
    set_application_status(conn, "j1", "applied", applied_at=_days_ago(999))

    assert ghost_stale_applications(conn, ghosted_after_days=days) == 0
    assert _row(conn)[0] == "applied"


@pytest.mark.parametrize("state", ["none", "rejected", "offered", "ghosted"])
def test_ghost_stale_applications_ignores_non_applied(conn, state):
    """Only 'applied' rows are swept."""
    if state in ("rejected", "offered"):
        set_application_status(conn, "j1", "applied", applied_at=_days_ago(100))
        set_application_status(conn, "j1", state, responded_at=_days_ago(90))
    elif state == "ghosted":
        set_application_status(conn, "j1", "applied", applied_at=_days_ago(100))
        set_application_status(conn, "j1", "ghosted")
    before = _row(conn)

    assert ghost_stale_applications(conn, ghosted_after_days=30) == 0
    assert _row(conn) == before


def test_ghost_stale_applications_does_not_commit(conn):
    """The sweep leaves the transaction open for the caller."""
    set_application_status(conn, "j1", "applied", applied_at=_days_ago(45))
    conn.commit()
    assert conn.in_transaction is False

    ghost_stale_applications(conn, ghosted_after_days=30)

    assert conn.in_transaction is True
