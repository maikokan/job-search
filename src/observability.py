"""v2 observability: RunTracker + consecutive-failure alerting.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#10

RunTracker is a context manager that records per-run metrics to the
`runs` table (created in W1). It tracks:

  - started_at / finished_at (ISO timestamps)
  - per-stage timing: scrape_ms, classify_ms, enrich_ms, notify_ms
  - decision counts: jobs_scraped, jobs_new, llm_calls_made,
    jobs_notified, jobs_rejected, jobs_uncertain
  - error message (set when the body raises)

check_consecutive_failures() reads the last N runs (newest first) and
returns the count of consecutive runs with a non-null `error` column.
The CLI/daemon uses this to decide when to send a Telegram alert
("LLM endpoint down for N runs").
"""
from __future__ import annotations

import datetime
import logging
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

logger = logging.getLogger(__name__)

# Per Q&A: "3 consecutive whole-run failures → Telegram alert".
CONSECUTIVE_FAILURE_THRESHOLD = 3

# Valid stage names. Used by record_stage() / time_stage() to validate
# input and to map stage names to the runs table columns.
_VALID_STAGES = frozenset({"scrape", "classify", "enrich", "notify"})

# Map stage name -> column name in the `runs` table.
_STAGE_TO_COLUMN = {
    "scrape": "scrape_ms",
    "classify": "classify_ms",
    "enrich": "enrich_ms",
    "notify": "notify_ms",
}


def _now_iso() -> str:
    """ISO timestamp at second resolution (matches existing convention)."""
    return datetime.datetime.now().isoformat(timespec="seconds")


class RunTracker:
    """Context manager that records one row in the `runs` table per use.

    Usage:
        with RunTracker(db_path) as tracker:
            tracker.jobs_scraped = 42
            with tracker.time_stage("scrape"):
                do_scrape()
            tracker.jobs_notified = 3
        # On normal exit: row inserted with finished_at + counters.
        # On exception: row inserted with error message, exception re-raised.

    The tracker opens its own short-lived connection to the `runs` table
    on __exit__, so it works even if the pipeline's main connection has
    been rolled back.
    """

    def __init__(self, db_path: str, *, config_snapshot: str | None = None) -> None:
        self.db_path = db_path
        self.started_at = _now_iso()
        self.finished_at: str | None = None
        self.error: str | None = None
        self.config_snapshot = config_snapshot

        # Counters — mutable, set by the pipeline during the run.
        self.jobs_scraped = 0
        self.jobs_new = 0
        self.llm_calls_made = 0
        self.jobs_notified = 0
        self.jobs_rejected = 0
        self.jobs_uncertain = 0

        # Per-stage timing — set via record_stage() or time_stage().
        self.scrape_ms: int | None = None
        self.classify_ms: int | None = None
        self.enrich_ms: int | None = None
        self.notify_ms: int | None = None

    def record_stage(self, stage: str, duration_ms: int) -> None:
        """Record a stage's duration in milliseconds.

        `stage` must be one of: scrape, classify, enrich, notify.
        """
        if stage not in _VALID_STAGES:
            raise ValueError(
                f"unknown stage {stage!r}; must be one of {sorted(_VALID_STAGES)}"
            )
        if duration_ms < 0:
            raise ValueError(f"duration_ms must be >= 0, got {duration_ms}")
        setattr(self, _STAGE_TO_COLUMN[stage], duration_ms)

    @contextmanager
    def time_stage(self, stage: str) -> Iterator[None]:
        """Context manager that times a stage and records its duration."""
        if stage not in _VALID_STAGES:
            raise ValueError(
                f"unknown stage {stage!r}; must be one of {sorted(_VALID_STAGES)}"
            )
        t0 = time.monotonic()
        try:
            yield
        finally:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            setattr(self, _STAGE_TO_COLUMN[stage], elapsed_ms)

    def _persist(self) -> None:
        """Write this run's row to the `runs` table."""
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                '''
                INSERT INTO runs (
                    started_at, finished_at,
                    scrape_ms, classify_ms, enrich_ms, notify_ms,
                    jobs_scraped, jobs_new, llm_calls_made,
                    jobs_notified, jobs_rejected, jobs_uncertain,
                    error, config_snapshot
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                (
                    self.started_at,
                    self.finished_at,
                    self.scrape_ms,
                    self.classify_ms,
                    self.enrich_ms,
                    self.notify_ms,
                    self.jobs_scraped,
                    self.jobs_new,
                    self.llm_calls_made,
                    self.jobs_notified,
                    self.jobs_rejected,
                    self.jobs_uncertain,
                    self.error,
                    self.config_snapshot,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def __enter__(self) -> RunTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> Literal[False]:
        """On exit, write the run row. If an exception was raised, store it
        in `error` and re-raise (return False so the exception propagates)."""
        self.finished_at = _now_iso()
        if exc_type is not None:
            self.error = f"{exc_type.__name__}: {exc_val}"
        try:
            self._persist()
        except Exception as persist_err:
            # If persisting fails, log but don't shadow the original error.
            logger.warning(f"RunTracker: failed to persist run row: {persist_err}")
        # Return False (or None) so the exception propagates if there was one.
        return False


def check_consecutive_failures(db_path: str, threshold: int = CONSECUTIVE_FAILURE_THRESHOLD) -> int:
    """Count the number of consecutive failed runs, newest first.

    A "failed" run is one with a non-null `error` column. The count stops
    at the first successful (error IS NULL) run.

    Returns 0 if the table is empty or all recent runs succeeded.
    Returns the count of consecutive failures (which may exceed the
    threshold for long-running outages).

    `threshold` is included for testability; in production callers use
    the CONSECUTIVE_FAILURE_THRESHOLD constant.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT error FROM runs ORDER BY id DESC LIMIT ?",
            (threshold,),
        ).fetchall()
    finally:
        conn.close()

    count = 0
    for (error,) in rows:
        if error is not None:
            count += 1
        else:
            break
    return count


def should_alert(db_path: str) -> bool:
    """Return True if consecutive failures >= threshold.

    Convenience wrapper for the CLI/daemon.
    """
    return check_consecutive_failures(db_path) >= CONSECUTIVE_FAILURE_THRESHOLD
