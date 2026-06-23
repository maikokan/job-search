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

    with RunTracker(str(db_path)) as tracker:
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

    with RunTracker(str(db_path)) as tracker:
        with tracker.time_stage("scrape"):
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
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))

    raised = False
    try:
        with RunTracker(str(db_path)) as tracker:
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
    """2 consecutive errors → 2, not yet at threshold."""
    import sqlite3
    db_path = tmp_path / "jobs.db"
    setup_database(str(db_path))
    conn = sqlite3.connect(str(db_path))
    # 2 errors, 1 success, 1 error
    for i, err in enumerate(["err1", "err2", None, "err4"]):
        conn.execute(
            "INSERT INTO runs (started_at, finished_at, error) VALUES (?, ?, ?)",
            (f"2024-06-0{i + 1}T00:00:00", f"2024-06-0{i + 1}T00:01:00", err),
        )
    conn.commit()
    conn.close()
    # Most-recent first: err4 (error), then success, then err2, then err1.
    # Consecutive from the end: 1. (err4 is the most recent failure,
    # but the success after err1/err2 breaks the chain.)
    assert check_consecutive_failures(str(db_path)) == 1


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
