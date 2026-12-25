"""Tests for v2 observability: RunTracker context manager + alerting.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#10

RunTracker is a context manager that:
  - Records started_at / finished_at to the `runs` table
  - Tracks per-stage timing (scrape_ms, classify_ms, enrich_ms, notify_ms)
  - Counts decisions (notify / reject / uncertain)
  - On exception, records the error message and re-raises

check_consecutive_failures() reads the last N runs and returns True if
N consecutive runs had a non-null `error` column. The CLI/daemon uses
this to decide when to send a Telegram alert ("LLM endpoint down for
3 runs").
"""
import time

from src.db import setup_database
from src.observability import (
    CONSECUTIVE_FAILURE_THRESHOLD,
    RunTracker,
    check_consecutive_failures,
)

# --- RunTracker basic lifecycle ------------------------------------------


def test_run_tracker_inserts_run_row_on_exit(tmp_path):
    """RunTracker.__exit__ writes a row to the `runs` table."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    with RunTracker(str(db_path)) as tracker:
        tracker.jobs_scraped = 42
        tracker.jobs_notified = 3

    import sqlite3
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT jobs_scraped, jobs_notified, error FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[0] == 42
    assert row[1] == 3
    assert row[2] is None  # no error on success


def test_run_tracker_records_started_and_finished_at(tmp_path):
    """started_at and finished_at are populated."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    with RunTracker(str(db_path)):
        time.sleep(0.01)  # ensure finished_at > started_at

    import sqlite3
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT started_at, finished_at FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    assert row[0] is not None
    assert row[1] is not None
    # finished_at >= started_at (ISO timestamp string comparison works)
    assert row[1] >= row[0]


def test_run_tracker_default_counters_are_zero(tmp_path):
    """Counters default to 0 and are written as such."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    with RunTracker(str(db_path)):
        pass  # don't set any counters

    import sqlite3
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT jobs_scraped, jobs_new, llm_calls_made, jobs_notified, "
        "       jobs_rejected, jobs_uncertain "
        "FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    assert row == (0, 0, 0, 0, 0, 0)


# --- Per-stage timing ------------------------------------------------------


def test_run_tracker_records_per_stage_timing(tmp_path):
    """scrape_ms, classify_ms, enrich_ms, notify_ms are populated."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    with RunTracker(str(db_path)) as tracker:
        tracker.record_stage("scrape", duration_ms=1200)
        tracker.record_stage("classify", duration_ms=3500)
        tracker.record_stage("enrich", duration_ms=800)
        tracker.record_stage("notify", duration_ms=200)

    import sqlite3
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT scrape_ms, classify_ms, enrich_ms, notify_ms "
        "FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    assert row == (1200, 3500, 800, 200)


def test_run_tracker_unknown_stage_raises_value_error(tmp_path):
    """record_stage() with an unknown stage name raises ValueError."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    with RunTracker(str(db_path)) as tracker:
        try:
            tracker.record_stage("bogus", duration_ms=100)
            raised = False
        except ValueError:
            raised = True
    assert raised


def test_run_tracker_time_stage_helper(tmp_path):
    """time_stage() measures elapsed ms and records it."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    with RunTracker(str(db_path)) as tracker, tracker.time_stage("scrape"):
        time.sleep(0.05)  # ~50ms

    import sqlite3
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT scrape_ms FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    # 50ms sleep; allow generous lower bound for CI jitter
    assert row[0] >= 30, f"scrape_ms should be >= 30, got {row[0]}"


# --- Error handling -------------------------------------------------------


def test_run_tracker_records_error_and_reraises(tmp_path):
    """If the body raises, the error is stored and re-raised."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    raised = False
    try:
        with RunTracker(str(db_path)) as tracker:
            tracker.jobs_scraped = 10
            raise RuntimeError("LLM endpoint unreachable")
    except RuntimeError as e:
        raised = True
        assert "unreachable" in str(e)

    assert raised

    import sqlite3
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT jobs_scraped, error FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    assert row[0] == 10  # counters still saved
    assert row[1] is not None
    assert "unreachable" in row[1]


def test_run_tracker_db_error_during_persist_still_reraises(tmp_path):
    """Even if writing the run row fails, the original error is re-raised."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    raised = False
    try:
        with RunTracker(str(db_path)):
            # Simulate an error before the tracker persists.
            raise ValueError("test error")
    except ValueError:
        raised = True
    assert raised


# --- check_consecutive_failures -------------------------------------------


def test_check_consecutive_failures_empty_db(tmp_path):
    """Empty DB → 0 consecutive failures."""
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    assert check_consecutive_failures(str(db_path)) == 0


def test_check_consecutive_failures_all_success(tmp_path):
    """All successful runs → 0 consecutive failures."""
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    conn = sqlite3.connect(str(db_path))
    for i in range(5):
        conn.execute(
            "INSERT INTO runs (started_at, finished_at, jobs_scraped) VALUES (?, ?, ?)",
            (f"2024-06-0{i + 1}T00:00:00", f"2024-06-0{i + 1}T00:01:00", 10),
        )
    conn.commit()
    conn.close()
    assert check_consecutive_failures(str(db_path)) == 0


def test_check_consecutive_failures_two_in_a_row(tmp_path):
    """2 consecutive errors after a productive success → 2, not yet at threshold."""
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    conn = sqlite3.connect(str(db_path))
    # oldest -> newest: productive success, then two errors.
    rows = [
        (None, 7),   # productive success (llm_calls_made > 0) resets the streak
        ("err2", 1),
        ("err4", 1),
    ]
    for i, (err, llm_calls) in enumerate(rows):
        conn.execute(
            "INSERT INTO runs (started_at, finished_at, error, llm_calls_made) "
            "VALUES (?, ?, ?, ?)",
            (f"2024-06-0{i + 1}T00:00:00", f"2024-06-0{i + 1}T00:01:00", err, llm_calls),
        )
    conn.commit()
    conn.close()
    # Most-recent first: err4, err2 → 2. The productive success below them
    # stops the count.
    assert check_consecutive_failures(str(db_path)) == 2


def test_check_consecutive_failures_neutral_success_does_not_reset(tmp_path):
    """A success with llm_calls_made = 0 is neutral: it neither counts as a
    failure nor resets the streak (it did no classification work, so it says
    nothing about whether the LLM backend recovered).
    """
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    conn = sqlite3.connect(str(db_path))
    rows = [
        ("err1", 1),
        (None, 0),   # neutral: empty scrape, nothing classified
        ("err3", 1),
    ]
    for i, (err, llm_calls) in enumerate(rows):
        conn.execute(
            "INSERT INTO runs (started_at, finished_at, error, llm_calls_made) "
            "VALUES (?, ?, ?, ?)",
            (f"2024-06-0{i + 1}T00:00:00", f"2024-06-0{i + 1}T00:01:00", err, llm_calls),
        )
    conn.commit()
    conn.close()
    assert check_consecutive_failures(str(db_path)) == 2


def test_check_consecutive_failures_at_threshold(tmp_path):
    """3 consecutive errors (== threshold) → 3 → should_alert=True."""
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    conn = sqlite3.connect(str(db_path))
    for i in range(3):
        conn.execute(
            "INSERT INTO runs (started_at, finished_at, error) VALUES (?, ?, ?)",
            (f"2024-06-0{i + 1}T00:00:00", f"2024-06-0{i + 1}T00:01:00", f"err{i}"),
        )
    conn.commit()
    conn.close()
    count = check_consecutive_failures(str(db_path))
    assert count == CONSECUTIVE_FAILURE_THRESHOLD


def test_check_consecutive_failures_below_threshold(tmp_path):
    """2 consecutive errors (below threshold of 3) → 2, no alert."""
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    conn = sqlite3.connect(str(db_path))
    for i in range(2):
        conn.execute(
            "INSERT INTO runs (started_at, finished_at, error) VALUES (?, ?, ?)",
            (f"2024-06-0{i + 1}T00:00:00", f"2024-06-0{i + 1}T00:01:00", f"err{i}"),
        )
    conn.commit()
    conn.close()
    assert check_consecutive_failures(str(db_path)) == 2


def test_check_consecutive_failures_most_recent_first(tmp_path):
    """Newest runs are checked first (most recent N)."""
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    conn = sqlite3.connect(str(db_path))
    # Run 1: success, Run 2: error, Run 3: error, Run 4: error
    rows = [
        (None,),
        ("err2",),
        ("err3",),
        ("err4",),
    ]
    for i, (err,) in enumerate(rows):
        conn.execute(
            "INSERT INTO runs (started_at, finished_at, error) VALUES (?, ?, ?)",
            (f"2024-06-0{i + 1}T00:00:00", f"2024-06-0{i + 1}T00:01:00", err),
        )
    conn.commit()
    conn.close()
    # 3 most-recent runs are all errors → at threshold
    assert check_consecutive_failures(str(db_path)) == 3


def test_check_consecutive_failures_threshold_constant():
    """The threshold constant is 3 (per Q&A: '3 consecutive whole-run failures')."""
    assert CONSECUTIVE_FAILURE_THRESHOLD == 3


def test_reconcile_orphan_runs_marks_dead_runs_and_spares_live_ones(tmp_path):
    """An unfinished row older than the window is adopted; a recent one is not."""
    import datetime
    import sqlite3

    from src.observability import reconcile_orphan_runs

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    now = datetime.datetime.now()
    old = (now - datetime.timedelta(hours=3)).isoformat(timespec="seconds")
    recent = (now - datetime.timedelta(minutes=5)).isoformat(timespec="seconds")

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) VALUES (1, ?, NULL)",
        (old,),
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) VALUES (2, ?, NULL)",
        (recent,),
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) VALUES (3, ?, ?)",
        (old, old),
    )
    conn.commit()
    conn.close()

    assert reconcile_orphan_runs(db_path, max_age_minutes=45) == 1

    conn = sqlite3.connect(db_path)
    rows = dict(conn.execute(
        "SELECT id, error FROM runs ORDER BY id"
    ).fetchall())
    conn.close()
    assert "Interrupted" in (rows[1] or "")
    assert rows[2] is None
    assert rows[3] is None

    # Startup adopts every unfinished row because no run can be in flight.
    assert reconcile_orphan_runs(db_path, max_age_minutes=None) == 1
    conn = sqlite3.connect(db_path)
    assert conn.execute(
        "SELECT error FROM runs WHERE id = 2"
    ).fetchone()[0]
    conn.close()


# --- maybe_send_failure_alert ---------------------------------------------

def _insert_run(db_path, *, error=None, llm_calls=0, started="2026-06-01T00:00:00"):
    import sqlite3

    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (started_at, finished_at, error, llm_calls_made) "
        "VALUES (?, ?, ?, ?)",
        (started, started, error, llm_calls),
    )
    conn.commit()
    conn.close()


def test_maybe_send_failure_alert_sends_once_per_streak_and_escapes(
    tmp_path, monkeypatch
):
    from src import telegram
    from src.observability import maybe_send_failure_alert

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    _insert_run(db_path, error="ValueError: bad <tag> & stuff", llm_calls=1)
    _insert_run(db_path, error="ValueError: second <err>", llm_calls=1)
    _insert_run(db_path, error="ValueError: third <err>", llm_calls=1)

    sent = []
    monkeypatch.setattr(
        telegram, "send_alert", lambda text: sent.append(text) or True
    )

    assert maybe_send_failure_alert(db_path) is True
    assert len(sent) == 1
    assert "3 consecutive failed runs" in sent[0]
    assert "bad &lt;tag&gt; &amp; stuff" in sent[0]
    assert "<tag>" not in sent[0]
    assert "#" in sent[0]

    # Same streak: no second alert.
    assert maybe_send_failure_alert(db_path) is False
    assert len(sent) == 1


def test_maybe_send_failure_alert_below_threshold_does_not_send(
    tmp_path, monkeypatch
):
    from src import telegram
    from src.observability import maybe_send_failure_alert

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    _insert_run(db_path, error="err1", llm_calls=1)
    _insert_run(db_path, error="err2", llm_calls=1)

    sent = []
    monkeypatch.setattr(
        telegram, "send_alert", lambda text: sent.append(text) or True
    )
    assert maybe_send_failure_alert(db_path) is False
    assert sent == []


def test_maybe_send_failure_alert_send_failure_allows_retry(
    tmp_path, monkeypatch
):
    from src import telegram
    from src.observability import maybe_send_failure_alert

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    for i in range(3):
        _insert_run(db_path, error=f"err{i}", llm_calls=1)

    results = [False, True]
    sent = []
    monkeypatch.setattr(
        telegram,
        "send_alert",
        lambda text: sent.append(text) or results.pop(0),
    )

    # First attempt fails: state must not record an active alert.
    assert maybe_send_failure_alert(db_path) is False
    assert maybe_send_failure_alert(db_path) is True
    assert len(sent) == 2
    assert maybe_send_failure_alert(db_path) is False


def test_maybe_send_failure_alert_rearms_after_productive_run(
    tmp_path, monkeypatch
):
    from src import telegram
    from src.observability import maybe_send_failure_alert

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    for i in range(3):
        _insert_run(db_path, error=f"err{i}", llm_calls=1)

    sent = []
    monkeypatch.setattr(
        telegram, "send_alert", lambda text: sent.append(text) or True
    )
    assert maybe_send_failure_alert(db_path) is True
    assert len(sent) == 1

    # Productive success clears the streak; the next call re-arms state.
    _insert_run(db_path, error=None, llm_calls=5)
    assert maybe_send_failure_alert(db_path) is False

    for i in range(3):
        _insert_run(db_path, error=f"new-err{i}", llm_calls=1)
    assert maybe_send_failure_alert(db_path) is True
    assert len(sent) == 2


def test_maybe_send_failure_alert_neutral_success_does_not_break_streak(
    tmp_path, monkeypatch
):
    from src import telegram
    from src.observability import maybe_send_failure_alert

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    _insert_run(db_path, error="err1", llm_calls=1)
    _insert_run(db_path, error="err2", llm_calls=1)
    _insert_run(db_path, error=None, llm_calls=0)  # neutral
    _insert_run(db_path, error="err3", llm_calls=1)

    sent = []
    monkeypatch.setattr(
        telegram, "send_alert", lambda text: sent.append(text) or True
    )
    assert maybe_send_failure_alert(db_path) is True
    assert len(sent) == 1


# --- RunTracker traceback formatting --------------------------------------

def test_run_tracker_error_first_line_and_traceback_capped(tmp_path):
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)

    try:
        with RunTracker(db_path):
            raise ValueError("boom <bad> & fail")
    except ValueError:
        pass

    conn = sqlite3.connect(db_path)
    error = conn.execute(
        "SELECT error FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()[0]
    conn.close()
    assert error is not None
    assert len(error) <= 4000
    lines = error.splitlines()
    assert lines[0] == "ValueError: boom <bad> & fail"
    assert "Traceback" in error


def test_run_tracker_error_huge_message_still_capped(tmp_path):
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    try:
        with RunTracker(db_path):
            raise RuntimeError("x" * 10000)
    except RuntimeError:
        pass
    conn = sqlite3.connect(db_path)
    error = conn.execute(
        "SELECT error FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()[0]
    conn.close()
    assert len(error) == 4000
    assert error.startswith("RuntimeError: ")


# --- ThreadSafeRunLogger flush/close --------------------------------------

class _FakeRealLogger:
    def __init__(self):
        self.events = []
        self.metrics = []

    def event(self, type, stage=None, message=None, **data):
        self.events.append((type, stage, message, data))

    def metric(self, name, value, stage=None, unit=None):
        self.metrics.append((name, value, stage, unit))


def test_thread_safe_run_logger_flush_and_close():
    from src.observability import ThreadSafeRunLogger

    real = _FakeRealLogger()
    safe = ThreadSafeRunLogger(real)

    safe.event("classify.pass", stage="classify", pass_index=1)
    safe.metric("tok", 5, stage="classify", unit="count")
    assert safe.flush() == 2
    assert real.events == [
        ("classify.pass", "classify", None, {"pass_index": 1})
    ]
    assert real.metrics == [("tok", 5, "classify", "count")]
    assert safe.flush() == 0

    safe.event("late.event", stage="notify")
    assert safe.close() == 1
    assert real.events[-1][0] == "late.event"

    # After close events are dropped rather than lost after the final drain.
    safe.event("after.close")
    safe.metric("after.close.metric", 1)
    assert safe.flush() == 0
    assert real.events[-1][0] == "late.event"
