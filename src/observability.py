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
import gc as _gc
import json as _json
import logging
import queue
import resource as _resource
import sqlite3
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

logger = logging.getLogger(__name__)

# Per Q&A: "3 consecutive whole-run failures → Telegram alert".
CONSECUTIVE_FAILURE_THRESHOLD = 3

# Stage name -> column name in the `runs` table.
# _VALID_STAGES is derived from this to keep one source of truth.
_STAGE_TO_COLUMN = {
    "scrape": "scrape_ms",
    "classify": "classify_ms",
    "enrich": "enrich_ms",
    "notify": "notify_ms",
}
_VALID_STAGES = frozenset(_STAGE_TO_COLUMN.keys())


def _now_iso() -> str:
    """ISO timestamp at second resolution (matches existing convention)."""
    return datetime.datetime.now().isoformat(timespec="seconds")


# A run still marked unfinished after this long is presumed dead. The daemon
# adopts such rows on startup (max_age_minutes=None) and before every run.
ORPHAN_RUN_TIMEOUT_MINUTES = 45


def reconcile_orphan_runs(
    db_path: str,
    *,
    max_age_minutes: int | None = ORPHAN_RUN_TIMEOUT_MINUTES,
) -> int:
    """Mark runs whose process died as failed/interrupted.

    RunTracker inserts the run row on ``__enter__`` and updates it on
    ``__exit__``. A SIGKILL, a daemon restart mid-run or a machine reboot
    skips ``__exit__``, leaving ``finished_at`` NULL forever: the dashboard
    then shows a run that never finishes and the failure streak never sees it.
    Adopt those rows so the UI and alerting see the truth.

    ``max_age_minutes=None`` adopts every unfinished row; use that on daemon
    startup, when no run of ours can be in flight. A positive value protects a
    genuinely running manual process from being marked dead.
    """
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, started_at FROM runs WHERE finished_at IS NULL"
        ).fetchall()
        if not rows:
            return 0
        cutoff = (
            datetime.datetime.now()
            - datetime.timedelta(minutes=max_age_minutes or 0)
        )
        adopted = 0
        now = _now_iso()
        for run_id, started_at in rows:
            try:
                when = datetime.datetime.fromisoformat(
                    str(started_at).replace(" ", "T")
                )
            except (TypeError, ValueError):
                when = None
            if (
                max_age_minutes is not None
                and when is not None
                and when > cutoff
            ):
                continue
            conn.execute(
                "UPDATE runs SET finished_at = ?, error = ? "
                "WHERE id = ? AND finished_at IS NULL",
                (
                    now,
                    "Interrupted: run did not finish "
                    "(process restarted or killed)",
                    run_id,
                ),
            )
            adopted += 1
        conn.commit()
        if adopted:
            logger.warning("Adopted %d interrupted run(s) as failed", adopted)
        return adopted
    finally:
        conn.close()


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
        self.id: int | None = None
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
            cur = conn.execute(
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
            self.id = cur.lastrowid
            conn.commit()
        finally:
            conn.close()

    def __enter__(self) -> RunTracker:
        # Create the run row immediately so self.id is available for
        # RunLogger to write run_log events during the pipeline.
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute(
                "INSERT INTO runs (started_at, error, config_snapshot) VALUES (?, NULL, ?)",
                (self.started_at, self.config_snapshot),
            )
            self.id = cur.lastrowid
            conn.commit()
        finally:
            conn.close()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> Literal[False]:
        """On exit, UPDATE the run row with final metrics. If an exception
        was raised, store it in `error` and re-raise (return False so the
        exception propagates)."""
        # If __enter__'s INSERT failed, self.id is still None — skip the
        # UPDATE rather than crash with WHERE id=None.
        if self.id is None:
            return False
        self.finished_at = _now_iso()
        if exc_type is not None:
            # First line stays the historical `Type: message` shape (SQL
            # groupings and /status depend on it); the traceback follows.
            first_line = f"{exc_type.__name__}: {exc_val}"
            self.error = (first_line + "\n" + traceback.format_exc(limit=8))[:4000]
        # UPDATE the existing row (created in __enter__) with final counters.
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                '''UPDATE runs SET
                    finished_at=?, scrape_ms=?, classify_ms=?,
                    enrich_ms=?, notify_ms=?,
                    jobs_scraped=?, jobs_new=?, llm_calls_made=?,
                    jobs_notified=?, jobs_rejected=?, jobs_uncertain=?,
                    error=?, config_snapshot=?
                WHERE id=?''',
                (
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
                    self.id,
                ),
            )
            conn.commit()
        except Exception as persist_err:  # noqa: BLE001 — persisting the run row must never mask the original error
            logger.warning(f"RunTracker: failed to update run row: {persist_err}")
        finally:
            conn.close()
        return False


def check_consecutive_failures(db_path: str, threshold: int = CONSECUTIVE_FAILURE_THRESHOLD) -> int:
    """Count the number of consecutive failed runs, newest first.

    A "failed" run is one with a non-null `error` column. The count stops
    at the first productive success (`error IS NULL AND llm_calls_made > 0`).

    A success with `llm_calls_made = 0` is NEUTRAL: it did no classification
    work at all (empty scrape, only filter-rejected jobs, or `desired_gics`
    left empty), so it is inconclusive — it neither counts as a failure nor
    resets the streak. Using `jobs_notified` here was wrong: a run that
    legitimately matches nothing is still productive, and 633 of the last 655
    successful runs notified zero jobs, so every one would have looked neutral.

    Returns 0 if the table is empty or the newest run is a productive
    success. Returns the count of consecutive failures (which may exceed
    the threshold for long-running outages).

    `threshold` is included for testability; in production callers use
    the CONSECUTIVE_FAILURE_THRESHOLD constant.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT error, llm_calls_made FROM runs ORDER BY id DESC LIMIT 20",
        ).fetchall()
    finally:
        conn.close()

    count = 0
    for error, llm_calls in rows:
        if error is not None:
            count += 1
        elif llm_calls:
            break  # productive success resets the streak
        # else: neutral no-op success — skip it
    return count


def should_alert(db_path: str) -> bool:
    """Return True if consecutive failures >= threshold.

    Convenience wrapper for the CLI/daemon.
    """
    return check_consecutive_failures(db_path) >= CONSECUTIVE_FAILURE_THRESHOLD


# State key marking "an alert has already been sent for the current streak".
# Cleared automatically once the streak drops below the threshold, so a new
# outage alerts again but a long one does not ping on every run.
_ALERT_STATE_KEY = "alert.failure.active"


def maybe_send_failure_alert(db_path: str) -> bool:
    """Send at most one Telegram alert per consecutive-failure streak.

    AGENTS.md has documented a "three consecutive failed runs trigger a
    Telegram alert" behaviour since W7, but `should_alert` had no caller and
    nothing ever sent the message — the counter was only read by `/status`.
    This is the missing consumer.

    Returns True when an alert was sent by this call.
    """
    from src import db as _db
    from src.telegram import _escape_html as _html_escape
    from src.telegram import send_alert

    streak = check_consecutive_failures(db_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA busy_timeout = 5000")
        _db.init_state_table(conn)
        conn.commit()
        already = _db.state_get(conn, _ALERT_STATE_KEY) == "1"

        if streak < CONSECUTIVE_FAILURE_THRESHOLD:
            if already:
                _db.state_set(conn, _ALERT_STATE_KEY, "0")
                conn.commit()
            return False

        if already:
            return False

        runs = conn.execute(
            "SELECT id, substr(COALESCE(error, ''), 1, 160) FROM runs "
            "WHERE error IS NOT NULL ORDER BY id DESC LIMIT ?",
            (min(streak, 5),),
        ).fetchall()
    finally:
        conn.close()

    lines = [
        f"<b>job-search: {streak} consecutive failed runs</b>",
        "",
    ]
    for run_id, err in runs:
        lines.append(f"#{run_id}: {_html_escape(err.split(chr(10), 1)[0])}")
    lines.append("")
    lines.append("Check `job-search logs` / /runs for the traceback.")

    sent = send_alert("\n".join(lines))
    if sent:
        try:
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("PRAGMA busy_timeout = 5000")
                _db.init_state_table(conn)
                _db.state_set(conn, _ALERT_STATE_KEY, "1")
                conn.commit()
            finally:
                conn.close()
        except sqlite3.Error as e:  # alert was sent; do not crash the run
            logger.warning("Failure alert state could not be recorded: %s", e)
    return sent


# --- RunLogger: per-run structured event + metric log -----------------------
#
# Every pipeline run creates a RunLogger that writes to `run_log`.
# Events are ordered by `elapsed_ms` (ms since the run's monotonic start).
# The `data` column is a JSON blob whose shape depends on `type`.
#
# Type taxonomy:
#   pipeline.start     — run begins
#   pipeline.end       — run completes (success or error)
#   scrape.start       — scrape stage begins
#   scrape.term.complete — one (term, location) pair finished, carries jobs_returned
#   scrape.term.error  — that pair raised; carries term/location/error. The term's
#                        already-collected rows are kept and returned to the caller
#   scrape.term        — legacy alias emitted alongside scrape.term.error
#   scrape.end         — scrape stage ends
#   classify.start     — classify stage begins
#   classify.job       — one job classified
#   classify.pass      — one LLM pass completed
#   llm.call           — one raw LLM API call (may be called multiple
#                        times per classify.pass if there's a disambiguation)
#   llm.tokens         — token usage (if the proxy returns it)
#   enrich.start       — enrich stage begins
#   enrich.batch       — one enrichment batch completed
#   notify.start       — notify stage begins
#   notify.batch       — one Telegram batch sent
#   notify.end         — notify stage ends
#   filter             — a rejection/acceptance event
#   metric             — a numeric measurement (name + value + unit)


class RunLogger:
    """Structured event logger for a single pipeline run.

    Usage:
        runlog = RunLogger(run_id=42, conn=conn)
        runlog.event("pipeline.start")
        with tracker.time_stage("scrape"):
            runlog.event("scrape.start")
            runlog.event("scrape.term", term="intern", location="HK", jobs=12, duration_ms=340)
            runlog.event("scrape.end", jobs_total=156)
        runlog.event("pipeline.end", success=True)

    Thread safety: all writes go through a single sqlite3.Connection
    which is shared with the pipeline's main connection. Since the
    pipeline body is single-threaded (the ThreadPoolExecutor inside
    search_all only collects futures; events are logged after each
    future resolves in the calling thread), this is safe.
    """

    def __init__(self, run_id: int, conn: sqlite3.Connection) -> None:
        self.run_id = run_id
        self.conn = conn
        self._start_mono = time.monotonic()

    def _elapsed_ms(self) -> int:
        return int((time.monotonic() - self._start_mono) * 1000)

    def event(
        self,
        type: str,
        stage: str | None = None,
        message: str | None = None,
        **data: object,
    ) -> None:
        """Log a structured event to run_log.

        The `data` keyword arguments are serialized to JSON and stored
        in the `data` column.  Only serializable types (str, int, float,
        bool, list, dict, None) should be passed.
        """
        data_json = _json.dumps(data, default=str) if data else None
        elapsed = self._elapsed_ms()
        try:
            self.conn.execute(
                "INSERT INTO run_log (run_id, elapsed_ms, type, stage, message, data) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (self.run_id, elapsed, type, stage, message, data_json),
            )
        except Exception as e:  # noqa: BLE001 — never break the pipeline for logging
            logger.warning("RunLogger: failed to log event %s: %s", type, e)

    def metric(
        self,
        name: str,
        value: float | int,
        stage: str | None = None,
        unit: str | None = None,
        **extra: object,
    ) -> None:
        """Log a numeric metric."""
        self.event(
            "metric", stage=stage, message=name,
            name=name, value=value, unit=unit, **extra,
        )

    def system_snapshot(self) -> None:
        """Log a system resource snapshot (RSS memory, GC stats).

        Call at run start and run end to get a before/after picture.
        """
        # RSS in bytes → MB.  getrusage returns peak RSS on Linux;
        # for current RSS we read /proc/self/statm.
        rss_bytes = 0
        try:
            with open("/proc/self/statm") as f:
                pages = int(f.read().split()[1])  # resident set size in pages
                rss_bytes = pages * _resource.getpagesize()
        except Exception:  # noqa: BLE001
            pass
        rss_mb = round(rss_bytes / (1024 * 1024), 1)

        gc_stats = _gc.get_stats()
        gc_gen0_collections = gc_stats[0].get("collections", 0) if len(gc_stats) > 0 else 0
        gc_gen1_collections = gc_stats[1].get("collections", 0) if len(gc_stats) > 1 else 0
        gc_gen2_collections = gc_stats[2].get("collections", 0) if len(gc_stats) > 2 else 0

        self.metric("system.rss_mb", rss_mb, unit="MB")
        self.metric("system.gc_gen0", gc_gen0_collections, unit="count")
        self.metric("system.gc_gen1", gc_gen1_collections, unit="count")
        self.metric("system.gc_gen2", gc_gen2_collections, unit="count")


# --- ThreadSafeRunLogger: queue-backed proxy for parallel LLM passes --------
#
# The classify multi-pass loop in src/multi_pass.py fans out N=3 LLM calls
# across a ThreadPoolExecutor. Each call to gics.llm_call emits a "llm.call"
# event via the shared RunLogger, but the underlying sqlite3.Connection
# is opened with the default check_same_thread=True, so concurrent writes
# from worker threads will raise ProgrammingError.
#
# ThreadSafeRunLogger wraps the real RunLogger behind a queue.Queue. Worker
# threads call .event() / .metric() — these methods are non-blocking and
# just enqueue. The main thread (which owns the connection) calls .flush()
# after as_completed() resolves to drain the queue and write events in
# original (per-thread) order. Metric writes go through the same path;
# they're rare from worker threads and order is non-critical.
#
# The proxy is single-purpose: drop-in replacement for the runlog arg of
# gics.llm_call when the caller is in a worker thread. Outside that context
# use the regular RunLogger directly.
class ThreadSafeRunLogger:
    """Queue-backed proxy for RunLogger. Safe to call from worker threads.

    Construct with the *real* RunLogger (the one that owns the connection).
    Call .event() / .metric() from any thread. The owning thread must call
    .flush() periodically (after each batch of worker completions) to drain
    the queue and write to the DB. flush() is idempotent and cheap when the
    queue is empty.
    """

    __slots__ = ("_closed", "_queue", "_real")

    def __init__(self, real: RunLogger) -> None:
        self._real = real
        self._queue: queue.Queue = queue.Queue()
        self._closed = False

    def event(
        self,
        type: str,
        stage: str | None = None,
        message: str | None = None,
        **data: object,
    ) -> None:
        if self._closed:
            return
        self._queue.put(("event", (type, stage, message), data))

    def metric(
        self,
        name: str,
        value: float | int,
        stage: str | None = None,
        unit: str | None = None,
    ) -> None:
        if self._closed:
            return
        self._queue.put(("metric", (name, value, stage, unit), {}))

    def flush(self) -> int:
        """Drain all queued writes through the real RunLogger. Returns count drained."""
        count = 0
        while True:
            try:
                kind, args, kwargs = self._queue.get_nowait()
            except queue.Empty:
                return count
            if kind == "event":
                self._real.event(*args, **kwargs)  # type: ignore[arg-type]
            else:
                self._real.metric(*args)  # type: ignore[arg-type]
            count += 1

    def close(self) -> int:
        """Mark closed and drain any remaining events. Returns count drained.

        Flip the closed flag *before* draining so a late worker cannot enqueue
        an event after the final flush and lose it silently.
        """
        self._closed = True
        return self.flush()


# ---------------------------------------------------------------------------
# Soft health check: decisions ↔ jobs drift
# ---------------------------------------------------------------------------

def check_decisions_jobs_drift(
    conn: sqlite3.Connection,
    run_id: int | None = None,
) -> list[dict]:
    """Scan for inconsistencies between decisions and jobs rows.

    The orchestrator classifies a job, writes a `decisions` row with the
    aggregated GICS code + confidence, and then UPDATEs the `jobs` row in
    the same transaction. These should always match, but if they don't,
    it's a real bug.

    For each `decisions` row, JOIN with `jobs` and compare:
    - jobs.gics_code vs decisions.aggregated_gics_code
    - jobs.gics_confidence vs decisions.confidence

    Returns a list of {job_id, gics_code_drift, gics_confidence_drift}
    for any mismatches. Empty list means no drift.

    Parameters:
        conn: SQLite connection (any mode; this is read-only).
        run_id: optional filter — if provided, only consider decisions
            written this run. Not wired to a column today, so only the
            default (None → all rows) is supported. Reserved for future use.
    """
    # run_id is reserved for future wiring (decisions table has no run_id
    # column today — would need a JOIN via run_log or a column addition).
    # For now we ignore it and just scan all rows.
    #
    # Only check the LATEST decision per job_id (by aggregated_at timestamp).
    # Multiple decisions can exist for a single job if different prompt_versions
    # are used (e.g. pipeline vs manual-reclassify), but only the latest one
    # should match the jobs row.
    sql = (
        "SELECT d.job_id, d.aggregated_gics_code AS dec_gics, "
        "       j.gics_code AS job_gics, "
        "       d.confidence AS dec_conf, "
        "       j.gics_confidence AS job_conf "
        "FROM (SELECT job_id, MAX(aggregated_at) as max_at FROM decisions GROUP BY job_id) latest "
        "JOIN decisions d ON d.job_id = latest.job_id AND d.aggregated_at = latest.max_at "
        "JOIN jobs j ON j.id = d.job_id "
        "WHERE "
        "  (d.aggregated_gics_code IS NOT NULL AND j.gics_code IS NOT NULL "
        "    AND j.gics_code != d.aggregated_gics_code) "
        "  OR "
        "  (j.gics_confidence IS NOT NULL AND j.gics_confidence != d.confidence)"
    )
    rows = conn.execute(sql).fetchall()
    out: list[dict] = []
    for r in rows:
        out.append({
            "job_id": r[0],
            "gics_code_drift": {
                "job": r[2],
                "decision": r[1],
            },
            "gics_confidence_drift": {
                "job": r[4],
                "decision": r[3],
            },
        })
    return out


if __name__ == "__main__":
    # Minimal self-check: open the configured DB and confirm the function
    # returns a list (empty if no drift, populated otherwise). Run with:
    #   uv run --quiet python -c "
    #     from src.observability import check_decisions_jobs_drift;
    #     import sqlite3;
    #     conn = sqlite3.connect('data/jobs.db');
    #     print(check_decisions_jobs_drift(conn))
    #   "
    #
    # Or directly:
    #   uv run --quiet python src/observability.py
    import sys
    from pathlib import Path

    db_path = Path("data/jobs.db")
    if not db_path.exists():
        print(f"error: {db_path} not found (run from repo root)")
        sys.exit(1)
    conn = sqlite3.connect(str(db_path))
    try:
        drift = check_decisions_jobs_drift(conn)
        if isinstance(drift, list):
            if not drift:
                print("[]")
            else:
                print(f"DRIFT DETECTED: {len(drift)} row(s) out of sync")
                for d in drift[:5]:
                    print(f"  - job_id={d['job_id']}  "
                          f"gics_code: job={d['gics_code_drift']['job']} "
                          f"decision={d['gics_code_drift']['decision']}  "
                          f"confidence: job={d['gics_confidence_drift']['job']} "
                          f"decision={d['gics_confidence_drift']['decision']}")
                if len(drift) > 5:
                    print(f"  … and {len(drift) - 5} more")
        else:
            print(f"UNEXPECTED return type: {type(drift)}")
    finally:
        conn.close()
