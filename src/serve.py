"""v2 FastAPI browse/replay daemon.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#9

A small FastAPI app that serves a custom web UI for browsing jobs. Always-on
background daemon at 127.0.0.1:8185 (single-user, no auth per Q&A decision).

Endpoints:
  GET  /                  Inbox (approved jobs by default; ?status=all for all)
  GET  /jobs              Same inbox-first list with q/status/fit/sort/page
  GET  /jobs/{id}         Job detail with GICS names + all verdicts
  GET  /runs              Run history
  GET  /runs/{id}         Run detail + stage timings + event log
  POST /jobs/{id}/replay  Trigger re-classification (still a stub; UI omits it)
  GET  /api/jobs          JSON list of jobs
  GET  /api/runs          JSON list of runs
  GET  /status            Resolved config + last run summary (JSON)

HTML templates are server-rendered (Jinja2) from real files in
src/templates/ (autoescape ON), styled by src/static/styles.css served at
/static/styles.css. Search, filters, sorting and pagination are server-side;
the only JavaScript is the GICS picker and a few form conveniences. Per Q&A:
no SPA framework, pragmatic polish.
"""
from __future__ import annotations

import contextlib
import csv
import json
import logging
import math
import os
import signal
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_N_PASSES,
    MAX_FILTER_LENGTH,
    MAX_FILTERS,
    normalize_filters,
)
from src.db import SCHEMA_VERSION, db_size_bytes, setup_database
from src.observability import check_consecutive_failures
from src.run_lock import is_run_locked, run_lock_path

logger = logging.getLogger(__name__)

# Default DB path resolution — used when create_app() is called without one.
_DEFAULT_DB_PATH = str(
    Path(__file__).resolve().parent.parent / "data" / "jobs.db"
)


_JOB_COLUMNS = (
    "id, title, company, location, url, description, gics_code, industry, "
    "gics_confidence, status, rejection_reason, rejection_detail, job_type, "
    "is_remote, fit_score, scraped_at, notified, notified_at"
)

# GICS sub-industry names live in data/gics_reference.csv, the same file that
# builds the settings browser and the LLM reference. The UI should never make
# the user memorise eight-digit codes.
_GICS_NAME_CACHE: dict[str, str] | None = None

_REJECTION_LABELS = {
    "aggregated_reject": "No fit",
    "gics_not_desired": "Industry not selected",
    "gics_not_desired_role_irrelevant": "Industry or role mismatch",
    "location_mismatch": "Location mismatch",
    "company_blocked": "Company blocked",
    "title_reject_word": "Title filter",
    "rule_violation": "Custom filter",
}

_JOB_TYPE_LABELS = {
    "fulltime": "Full-time",
    "parttime": "Part-time",
    "contract": "Contract",
    "internship": "Internship",
    "temporary": "Temporary",
}


def _job_type_label(value: object) -> str:
    if not value:
        return ""
    raw = str(value).strip()
    key = raw.lower().replace("_", "").replace("-", "").replace(" ", "")
    return _JOB_TYPE_LABELS.get(key, raw.capitalize())


def _gics_names() -> dict[str, str]:
    """Load the GICS code → sub-industry name map once per process."""
    global _GICS_NAME_CACHE
    if _GICS_NAME_CACHE is None:
        names: dict[str, str] = {}
        csv_path = Path(__file__).resolve().parent.parent / "data" / "gics_reference.csv"
        try:
            with csv_path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    code = (row.get("Sub-Industry Code") or "").strip()
                    name = (row.get("Sub-Industry") or "").strip()
                    if code and name:
                        names[code] = name
        except OSError:
            logger.warning("serve: could not read %s for GICS names", csv_path)
        _GICS_NAME_CACHE = names
    return _GICS_NAME_CACHE


def _gics_name(code: object) -> str:
    """Human name for a GICS sub-industry code, or an empty string."""
    if code is None:
        return ""
    return _gics_names().get(str(code).strip(), "")


def _rejection_label(reason: object) -> str:
    """Plain-English label for a stored rejection reason."""
    if not reason:
        return ""
    raw = str(reason).strip()
    return _REJECTION_LABELS.get(raw, raw.replace("_", " ").capitalize())


def _rejection_detail_label(reason: object, detail: object) -> str:
    """Humanise the stored detail without leaking internal IDs.

    `company_blocked` stores a company id, which means nothing on screen;
    GICS rejections store a code, which is useful next to its name.
    """
    if not detail:
        return ""
    raw = str(detail).strip()
    if not raw:
        return ""
    reason_str = str(reason or "")
    if reason_str == "company_blocked":
        return ""
    if reason_str in ("gics_not_desired", "gics_not_desired_role_irrelevant"):
        name = _gics_name(raw)
        return f"{name} · {raw}" if name else raw
    return raw


def _is_recent(dt_str: object, *, hours: float = 24.0) -> bool:
    """True when an ISO timestamp is within `hours` of local now.

    Timestamps in this database are naive local strings (`datetime.now()`);
    an unparseable value is treated as not recent rather than raising.
    """
    if not isinstance(dt_str, str) or not dt_str:
        return False
    try:
        when = datetime.fromisoformat(dt_str.replace(" ", "T")[:26])
    except ValueError:
        return False
    if when.tzinfo is not None:
        when = when.astimezone().replace(tzinfo=None)
    return 0 <= (datetime.now() - when).total_seconds() <= hours * 3600


def _fit_bars(score: object) -> int:
    """Map a 0–10 fit score onto the five-bar meter (0–5 filled bars)."""
    try:
        value = float(score)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return max(0, min(5, round(value / 2 + 0.49)))


def _job_dict(row: sqlite3.Row | dict) -> dict:
    """Add the presentation fields every job template/API response needs."""
    job = dict(row)
    job["gics_name"] = _gics_name(job.get("gics_code"))
    job["rejection_label"] = _rejection_label(job.get("rejection_reason"))
    job["rejection_detail_label"] = _rejection_detail_label(
        job.get("rejection_reason"), job.get("rejection_detail")
    )
    job["job_type_label"] = _job_type_label(job.get("job_type"))
    job["is_new"] = _is_recent(job.get("scraped_at"))
    job["fit_bars"] = _fit_bars(job.get("fit_score"))
    return job



def _row_to_verdict(row: tuple) -> dict:
    """Convert a `verdicts` table row tuple to a JSON-safe dict.

    Column order matches the SELECT in `_query_verdicts_for_job`:
    id, job_id, pass_number, fit, fit_confidence, role_relevant,
    role_type, seniority, gics_code, gics_confidence,
    location_format_match, reasoning, key_signals, red_flags,
    prompt_version, model, seed, created_at.
    """
    return {
        "id": row[0],
        "job_id": row[1],
        "pass_number": row[2],
        "fit": row[3],
        "fit_confidence": row[4],
        "role_relevant": row[5],
        "role_type": row[6],
        "seniority": row[7],
        "gics_code": row[8],
        "gics_confidence": row[9],
        "reasoning": row[11],
        "prompt_version": row[14],
        "model": row[15],
        "created_at": row[17],
    }


def _error_title(error: object) -> str:
    """First line of a run error, trimmed for an HTML attribute or text node.

    `runs.error` holds a multi-line traceback (see RunTracker.__exit__); the
    run pages only need the headline, so keep the first line and cap it.

    No manual escaping: templates render through the autoescaping Jinja2
    environment (see _build_templates_env), which escapes this value whether
    it lands in a text node or in a quoted attribute.
    """
    if not error:
        return ""
    first = str(error).split("\n", 1)[0]
    if len(first) > 300:
        first = first[:297] + "..."
    return first


_ERROR_HINTS = {
    "orphaned": "The daemon stopped before the run finished.",
}


def _error_hint(error: object) -> str:
    """Plain-English version of a run error for the dashboard notice."""
    first = _error_title(error)
    if not first:
        return ""
    key = first.split(":", 1)[0].strip().lower()
    return _ERROR_HINTS.get(key, first)


def _format_datetime(dt_str: str | None, *, pretty: bool = True) -> str:
    """Format an ISO datetime string to human-readable.

    "2024-06-01T10:30:00.000000" → "2024-06-01 10:30" (pretty)
    None → "—"
    """
    if not isinstance(dt_str, str):
        return "—"
    if not dt_str:
        return "—"
    dt_str = dt_str.replace("T", " ")
    if "." in dt_str:
        dt_str = dt_str.split(".")[0]
    if pretty and len(dt_str) > 16:
        dt_str = dt_str[:16]
    return dt_str


def _relative_time(dt_str: str | None) -> str:
    """Render an ISO timestamp as a short relative age ("3h ago").

    The job table reads better with a relative age; the absolute timestamp
    stays available in the cell's title attribute. Rows older than a month
    fall back to the date alone so the table never says "412d ago".

    Missing or unparseable values return the same em dash as `format_dt`,
    so a NULL column degrades identically everywhere.
    """
    if not isinstance(dt_str, str) or not dt_str:
        return "—"
    try:
        when = datetime.fromisoformat(dt_str.replace(" ", "T")[:26])
    except ValueError:
        return _format_datetime(dt_str)
    if when.tzinfo is not None:
        when = when.astimezone().replace(tzinfo=None)
    seconds = int((datetime.now() - when).total_seconds())
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    days = seconds // 86400
    if days < 30:
        return f"{days}d ago"
    return _format_datetime(dt_str)[:10]


def _human_size(num_bytes: int) -> str:
    """Format a byte count for the sidebar and dashboard cards."""
    if num_bytes <= 0:
        return "—"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            if unit == "B":
                return f"{size:.0f} B"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _db_size_reader(db_path: str | None):
    """Return a zero-argument callable reporting the size of `db_path`.

    Bound per app so the sidebar footer and the dashboard card read the
    database this app actually serves (tests point at a tmp_path, the daemon
    at data/jobs.db). Counting `-wal` and `-shm` is `db.db_size_bytes`'s job.

    Registered as the `db_size` Jinja global, so no render call has to pass
    it, and deliberately total: a missing file, a race with a rotating WAL or
    a permissions error renders an em dash rather than taking down a page.
    """
    if not db_path:
        return lambda: "—"

    def read() -> str:
        try:
            return _human_size(db_size_bytes(str(db_path)))
        except OSError:
            return "—"

    return read


def _next_run_info(config_path: str | Path | None = None) -> dict[str, str]:
    """Describe the next scheduled slot from `scheduler.interval_hours`.

    Mirrors `Scheduler.next_slot` in src/daemon.py (slots at UTC midnight
    plus whole multiples of the interval) and converts the result to the
    server's local clock, which is what the rest of the UI displays.
    Read-only: no scheduler needs to be running for this to be correct.
    """
    cfg = _load_config_dict(config_path)
    raw_sched = cfg.get("scheduler")
    sched: dict = raw_sched if isinstance(raw_sched, dict) else {}
    if sched.get("enabled") is False:
        return {"label": "Paused", "sub": "scheduler.enabled is false"}
    try:
        interval = float(sched.get("interval_hours") or 0)
    except (TypeError, ValueError):
        interval = 0.0
    if interval <= 0:
        return {"label": "—", "sub": "no schedule in config.yaml"}

    now = datetime.now(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    slot_index = math.ceil((now - midnight).total_seconds() / (interval * 3600))
    slot = midnight + timedelta(hours=interval * slot_index)
    if slot <= now:
        slot += timedelta(hours=interval)

    minutes = max(int((slot - now).total_seconds() // 60), 1)
    eta = f"in {minutes}m" if minutes < 60 else f"in {minutes // 60}h {minutes % 60:02d}m"
    return {
        "label": slot.astimezone().strftime("%H:%M"),
        "sub": f"{eta} · every {interval:g}h",
    }


_PER_PAGE = 50
_RUN_STALE_MINUTES = 45

# `status=all` is the only value that is not a real jobs.status. The default
# view is the inbox: everything the pipeline approved, rejected rows live
# behind their own tab.
_STATUS_VALUES = ("approved", "rejected", "unknown", "all")
_SORT_VALUES = ("newest", "fit", "company")
_FIT_MIN_VALUES = (6, 8)


def _normalize_status_filter(status: str | None) -> str:
    """Map the legacy `active` status and default to the approved inbox."""
    if status == "active":
        return "approved"
    if status in _STATUS_VALUES:
        return status
    return "approved"


def _parse_positive_int(value: object, default: int) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _normalize_notified(value: str | None) -> str | None:
    return value if value in ("0", "1") else None


def _normalize_fit_min(value: str | None) -> int | None:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if number in _FIT_MIN_VALUES else None


def _normalize_sort(value: str | None) -> str:
    return value if value in _SORT_VALUES else "newest"


def _like_pattern(query: str) -> str:
    """Escape LIKE wildcards so a literal % or _ in a search is just text."""
    escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _jobs_where(
    *,
    status: str,
    q: str | None,
    notified: str | None,
    fit_min: int | None,
) -> tuple[str, list[Any]]:
    """Build the shared WHERE clause for the list and its COUNT query."""
    clauses: list[str] = []
    params: list[Any] = []

    if status != "all":
        clauses.append("status = ?")
        params.append(status)

    if status == "approved" and notified is not None:
        clauses.append("notified = ?")
        params.append(int(notified))
    if status == "approved" and fit_min is not None:
        clauses.append("fit_score IS NOT NULL AND fit_score >= ?")
        params.append(fit_min)

    if q:
        pattern = _like_pattern(q)
        clauses.append(
            "(title LIKE ? ESCAPE '\\' OR company LIKE ? ESCAPE '\\' "
            "OR industry LIKE ? ESCAPE '\\' OR location LIKE ? ESCAPE '\\')"
        )
        params.extend([pattern, pattern, pattern, pattern])

    return (" AND ".join(clauses) if clauses else "1 = 1"), params


def _order_clause(sort: str) -> str:
    if sort == "fit":
        # Non-null scores first, highest first; unscored rows last.
        return "fit_score IS NULL, fit_score DESC, scraped_at DESC, id DESC"
    if sort == "company":
        return "company COLLATE NOCASE ASC, scraped_at DESC, id DESC"
    return "scraped_at DESC, id DESC"


def _query_jobs_page(
    db_path: str,
    *,
    status: str = "approved",
    q: str | None = None,
    notified: str | None = None,
    fit_min: int | None = None,
    sort: str = "newest",
    limit: int = _PER_PAGE,
    offset: int = 0,
) -> tuple[list[dict], int]:
    """Return one page of jobs plus the total matching the same filters."""
    where, params = _jobs_where(
        status=status, q=q, notified=notified, fit_min=fit_min
    )
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        total = int(
            conn.execute(
                f"SELECT COUNT(*) FROM jobs WHERE {where}", params
            ).fetchone()[0]
        )
        rows = conn.execute(
            f"SELECT {_JOB_COLUMNS} FROM jobs WHERE {where} "
            f"ORDER BY {_order_clause(sort)} LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [_job_dict(row) for row in rows], total
    finally:
        conn.close()


def _query_jobs(
    db_path: str,
    status: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """Read jobs from the DB, optionally filtered by status (JSON API)."""
    normalized = _normalize_status_filter(status) if status else "all"
    jobs, _ = _query_jobs_page(db_path, status=normalized, limit=limit)
    return jobs


def _query_job(db_path: str, job_id_str: str) -> dict | None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id_str,)
        ).fetchone()
        return _job_dict(row) if row is not None else None
    finally:
        conn.close()


def _query_status_counts(db_path: str) -> dict[str, int]:
    """Counts for the sidebar/tabs, including the inbox delivery split."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS total, "
            "  SUM(CASE WHEN status = 'approved' THEN 1 ELSE 0 END) AS approved, "
            "  SUM(CASE WHEN status = 'rejected' THEN 1 ELSE 0 END) AS rejected, "
            "  SUM(CASE WHEN status = 'unknown' THEN 1 ELSE 0 END) AS unknown, "
            "  SUM(CASE WHEN status = 'approved' AND notified = 1 "
            "      THEN 1 ELSE 0 END) AS notified "
            "FROM jobs"
        ).fetchone()
    finally:
        conn.close()
    total = int(row[0] or 0) if row else 0
    approved = int(row[1] or 0) if row else 0
    notified = int(row[4] or 0) if row else 0
    return {
        "all": total,
        "approved": approved,
        "rejected": int(row[2] or 0) if row else 0,
        "unknown": int(row[3] or 0) if row else 0,
        "notified": notified,
        "pending": max(approved - notified, 0),
    }


def _query_verdicts_for_job(db_path: str, job_id_str: str) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute(
            "SELECT id, job_id, pass_number, fit, fit_confidence, "
            "       role_relevant, role_type, seniority, gics_code, "
            "       gics_confidence, location_format_match, reasoning, "
            "       key_signals, red_flags, prompt_version, model, seed, "
            "       created_at "
            "FROM verdicts WHERE job_id = ? ORDER BY pass_number",
            (job_id_str,),
        )
        return [_row_to_verdict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _run_state(run: dict) -> str:
    """Display state: error, running, interrupted, or ok.

    A row with no `finished_at` is only "running" while it is plausibly still
    alive. Older than the stale window means the writer died (a daemon
    restart, a killed run) and the UI must not claim it is still running.
    """
    if run.get("error"):
        return "error"
    if not run.get("finished_at"):
        return (
            "running"
            if _is_recent(run.get("started_at"), hours=_RUN_STALE_MINUTES / 60)
            else "interrupted"
        )
    return "ok"


def _query_runs(db_path: str, limit: int = 50) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(
            "SELECT id, started_at, finished_at, scrape_ms, classify_ms, "
            "       enrich_ms, notify_ms, jobs_scraped, jobs_new, "
            "       llm_calls_made, jobs_notified, jobs_rejected, "
            "       jobs_uncertain, error "
            "FROM runs ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        runs = [dict(r) for r in cur.fetchall()]
        for run in runs:
            run["state"] = _run_state(run)
        return runs
    finally:
        conn.close()


def _query_last_run(
    db_path: str,
    *,
    completed_only: bool = False,
    successful_only: bool = False,
) -> dict | None:
    """Latest run row (optionally only completed/successful ones)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        where: list[str] = []
        if completed_only:
            where.append("finished_at IS NOT NULL")
        if successful_only:
            where.append("error IS NULL")
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        row = conn.execute(
            "SELECT id, started_at, finished_at, jobs_scraped, jobs_new, "
            "       llm_calls_made, jobs_notified, jobs_rejected, "
            "       jobs_uncertain, error "
            f"FROM runs {clause} ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        run = dict(row)
        run["state"] = _run_state(run)
        return run
    finally:
        conn.close()


def _query_last_completed_run(db_path: str) -> dict | None:
    return _query_last_run(db_path, completed_only=True)


def _query_last_successful_run(db_path: str) -> dict | None:
    return _query_last_run(db_path, completed_only=True, successful_only=True)


def _query_active_run(db_path: str) -> dict | None:
    """Latest row that has not finished, regardless of age."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT id, started_at, finished_at, jobs_scraped, jobs_new, "
            "       llm_calls_made, jobs_notified, jobs_rejected, "
            "       jobs_uncertain, error "
            "FROM runs WHERE finished_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        run = dict(row)
        run["state"] = _run_state(run)
        return run
    finally:
        conn.close()


# --- Run detail -----------------------------------------------------------

_RUN_COLUMNS = (
    "id, started_at, finished_at, scrape_ms, classify_ms, enrich_ms, "
    "notify_ms, jobs_scraped, jobs_new, llm_calls_made, jobs_notified, "
    "jobs_rejected, jobs_uncertain, error, config_snapshot"
)
_RUN_EVENT_LIMIT = 1000

_STAGE_ORDER = (
    ("scrape", "Scrape"),
    ("classify", "Classify"),
    ("enrich", "Enrich"),
    ("notify", "Notify"),
)

_EVENT_TYPE_LABELS = {
    "pipeline.start": "Run start",
    "pipeline.end": "Run end",
    "scrape.start": "Scrape start",
    "scrape.end": "Scrape end",
    "scrape.term": "Scrape term",
    "scrape.term.complete": "Term complete",
    "scrape.board_error": "Board error",
    "classify.start": "Classify start",
    "classify.end": "Classify end",
    "classify.job": "Classified job",
    "classify.requeue": "Requeue",
    "enrich.start": "Enrich start",
    "enrich.end": "Enrich end",
    "notify.start": "Notify start",
    "notify.end": "Notify end",
    "notify.batch": "Notify batch",
    "filter.dedup": "Dedup",
    "filter.reject_words": "Reject words",
    "ghost_sweep.start": "Ghost sweep start",
    "ghost_sweep.complete": "Ghost sweep",
    "metric": "Metric",
}


def _parse_iso(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace(" ", "T")[:26])
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed


def _run_elapsed_ms(run: dict) -> int:
    start = _parse_iso(run.get("started_at"))
    if start is None:
        return 0
    end = _parse_iso(run.get("finished_at")) or datetime.now()
    return max(0, int((end - start).total_seconds() * 1000))


def _format_ms(value: object) -> str:
    """Render milliseconds as a compact duration for run pages."""
    if not isinstance(value, (int, float, str)):
        return "—"
    try:
        ms = int(value)
    except (TypeError, ValueError):
        return "—"
    if ms < 1000:
        return f"{ms}ms"
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _event_type_label(event_type: str) -> str:
    return _EVENT_TYPE_LABELS.get(
        event_type, event_type.replace(".", " ").replace("_", " ").capitalize()
    )


def _query_job_titles(db_path: str, ids: set[str]) -> dict[str, dict]:
    if not ids:
        return {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        placeholders = ",".join("?" for _ in ids)
        rows = conn.execute(
            f"SELECT id, title, company FROM jobs WHERE id IN ({placeholders})",
            tuple(ids),
        ).fetchall()
        return {str(r["id"]): dict(r) for r in rows}
    finally:
        conn.close()


def _event_summary(event: dict, job_titles: dict[str, dict]) -> str:
    """One readable line for an event's JSON payload."""
    data = event.get("data_obj") or {}
    if not isinstance(data, dict):
        data = {}
    event_type = str(event.get("type") or "")

    if event_type == "scrape.start":
        terms = data.get("terms") or []
        locations = data.get("locations") or []
        return (
            f"{len(terms)} search term{'s' if len(terms) != 1 else ''} · "
            f"{len(locations)} location{'s' if len(locations) != 1 else ''}"
        )
    if event_type == "scrape.term":
        term = data.get("term") or "?"
        fetched = data.get("jobs_fetched")
        location = data.get("location")
        bits = [f"“{term}”"]
        if fetched is not None:
            bits.append(f"{fetched} fetched")
        if location:
            bits.append(str(location))
        return " · ".join(bits)
    if event_type == "scrape.term.complete":
        term = data.get("term") or "?"
        returned = data.get("jobs_returned")
        return f"“{term}” · {returned} returned" if returned is not None else f"“{term}”"
    if event_type == "scrape.end":
        return f"{data.get('jobs_total', 0)} jobs scraped"
    if event_type == "scrape.board_error":
        board = data.get("board") or data.get("site") or "board"
        return f"{board}: {event.get('message') or 'request failed'}"
    if event_type == "classify.start":
        return (
            f"{data.get('jobs_to_classify', 0)} jobs · "
            f"{data.get('n_passes', '?')} pass(es)"
        )
    if event_type == "classify.end":
        return (
            f"{data.get('jobs_matched', 0)} matched · "
            f"{data.get('jobs_rejected', 0)} rejected"
        )
    if event_type == "classify.job":
        job_id = str(data.get("job_id") or "")
        job = job_titles.get(job_id)
        bits = [job["title"] if job else job_id or "job"]
        outcome = data.get("outcome")
        if outcome:
            bits.append(str(outcome))
        code = data.get("gics_code")
        if code:
            name = _gics_name(code)
            bits.append(f"{code} {name}".strip())
        if data.get("role_relevant") is False:
            bits.append("role irrelevant")
        return " · ".join(bits)
    if event_type == "classify.requeue":
        count = (
            data.get("count")
            or data.get("requeued_jobs")
            or data.get("jobs")
            or 0
        )
        return f"{count} row(s) requeued"
    if event_type == "enrich.start":
        return f"{data.get('jobs_to_enrich', 0)} jobs to enrich"
    if event_type == "enrich.end":
        return f"{data.get('jobs_enriched', 0)} enriched"
    if event_type == "notify.start":
        return f"{data.get('jobs_to_notify', 0)} jobs to notify"
    if event_type == "notify.batch":
        return (
            f"batch {data.get('batch_index', 0)} · "
            f"{data.get('batch_size', 0)} jobs · "
            f"{data.get('status', '?')}"
        )
    if event_type == "notify.end":
        return (
            f"{data.get('matched_count', 0)} matched · "
            f"{data.get('unknown_count', 0)} unknown"
        )
    if event_type == "filter.dedup":
        return (
            f"{data.get('jobs_new', 0)} new · "
            f"{data.get('dupes', 0)} duplicates"
        )
    if event_type == "filter.reject_words":
        return (
            f"{data.get('jobs_after', 0)} kept · "
            f"{data.get('rejected', 0)} title rejects"
        )
    if event_type.startswith("ghost_sweep"):
        return (
            f"{data.get('ghosted', 0)} ghosted · "
            f"after {data.get('ghosted_after_days', '?')} days"
        )
    if event_type == "metric":
        name = data.get("name") or "metric"
        value = data.get("value")
        unit = data.get("unit") or ""
        return f"{name} = {value}{(' ' + str(unit)) if unit else ''}"
    if event_type == "pipeline.end":
        return (
            f"success={data.get('success')} · "
            f"{data.get('jobs_scraped', 0)} scraped · "
            f"{data.get('jobs_notified', 0)} notified"
        )

    # Generic payload: a few scalar fields, not an unreadable JSON blob.
    pairs: list[str] = []
    for key, value in data.items():
        if key == "job_id":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            pairs.append(f"{key}={value}")
        elif isinstance(value, list) and len(value) <= 4:
            pairs.append(f"{key}=[{', '.join(map(str, value))}]")
        if len(pairs) >= 4:
            break
    if pairs:
        return " · ".join(pairs)
    return str(event.get("message") or "")


def _query_run_events(db_path: str, run_id: int) -> tuple[list[dict], int]:
    """Run events plus the total count before the display limit."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        total = int(
            conn.execute(
                "SELECT COUNT(*) FROM run_log WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
        )
        rows = conn.execute(
            "SELECT id, elapsed_ms, type, stage, message, data "
            "FROM run_log WHERE run_id = ? ORDER BY elapsed_ms, id LIMIT ?",
            (run_id, _RUN_EVENT_LIMIT),
        ).fetchall()
    finally:
        conn.close()

    events = [dict(row) for row in rows]
    for event in events:
        raw = event.get("data")
        try:
            event["data_obj"] = json.loads(raw) if isinstance(raw, str) and raw else {}
        except ValueError:
            event["data_obj"] = {}
        event["type_label"] = _event_type_label(str(event.get("type") or ""))

    job_ids: set[str] = set()
    for event in events:
        data_obj = event.get("data_obj")
        if (
            event.get("type") == "classify.job"
            and isinstance(data_obj, dict)
            and data_obj.get("job_id")
        ):
            job_ids.add(str(data_obj.get("job_id")))
    job_titles = _query_job_titles(db_path, job_ids)
    for event in events:
        event["summary"] = _event_summary(event, job_titles)
        job_id = (
            str(event["data_obj"].get("job_id"))
            if event.get("type") == "classify.job"
            and isinstance(event.get("data_obj"), dict)
            and event["data_obj"].get("job_id")
            else ""
        )
        # Only link a job that still exists (pruning can delete rejected rows).
        event["job_id"] = job_id if job_id in job_titles else ""
    return events, total


def _query_run(db_path: str, run_id: int) -> dict | None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            f"SELECT {_RUN_COLUMNS} FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        run = dict(row)
        run["state"] = _run_state(run)
        run["elapsed_ms"] = _run_elapsed_ms(run)
        return run
    finally:
        conn.close()


def _stage_timings(run: dict, events: list[dict]) -> list[dict]:
    """Per-stage durations, using the run row then falling back to events."""
    total_ms = max(run.get("elapsed_ms") or 0, 1)
    timings: list[dict] = []
    for key, label in _STAGE_ORDER:
        raw = run.get(f"{key}_ms")
        if raw is None:
            elapsed = [
                int(event["elapsed_ms"])
                for event in events
                if event.get("stage") == key and event.get("elapsed_ms") is not None
            ]
            ms = max(elapsed) - min(elapsed) if elapsed else 0
        else:
            try:
                ms = int(raw)
            except (TypeError, ValueError):
                ms = 0
        timings.append(
            {
                "key": key,
                "label": label,
                "ms": ms,
                "label_ms": _format_ms(ms),
                "pct": min(100, round(ms / total_ms * 100)),
            }
        )
    return timings


def _current_stage(events: list[dict]) -> str | None:
    for event in reversed(events):
        stage = event.get("stage")
        if stage:
            return str(stage)
    return None




# --- Config/Profile file helpers (for the settings page) --------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read_config_yaml(config_path: str | Path | None = None) -> str:
    """Read the current config.yaml, return as string."""
    p = Path(config_path) if config_path is not None else _PROJECT_ROOT / "config.yaml"
    if not p.exists():
        return "# config.yaml not found\n"
    return p.read_text(encoding="utf-8")


def _read_profile_yaml() -> str:
    """Read the current profile.yaml, return as string."""
    p = _PROJECT_ROOT / "profile.yaml"
    if not p.exists():
        return "# profile.yaml not found — create profile.yaml in the project root\n"
    return p.read_text(encoding="utf-8")


def _save_config_yaml(
    content: str, config_path: str | Path | None = None
) -> str | None:
    """Write content to config.yaml. Returns error string or None on success."""
    p = Path(config_path) if config_path is not None else _PROJECT_ROOT / "config.yaml"
    try:
        p.write_text(content, encoding="utf-8")
        return None
    except OSError as e:
        return str(e)


def _save_profile_yaml(content: str) -> str | None:
    """Write content to profile.yaml. Returns error string or None on success."""
    p = _PROJECT_ROOT / "profile.yaml"
    try:
        p.write_text(content, encoding="utf-8")
        return None
    except OSError as e:
        return str(e)


# --- Structured config helpers (for the quick-settings form) --------------


def _load_config_dict(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml as a dict. Returns {} if missing or malformed."""
    cfg, _err = _load_config_dict_checked(config_path)
    return cfg


def _load_config_dict_checked(
    config_path: str | Path | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Load config.yaml, distinguishing a missing file from invalid YAML.

    A missing file returns ({} , None) so a first save can create it; an
    unreadable/malformed existing file returns ({}, error) so writes refuse to
    overwrite the user's config with an empty dict.
    """
    import yaml

    p = Path(config_path) if config_path is not None else _PROJECT_ROOT / "config.yaml"
    if not p.exists():
        return {}, None
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError) as e:
        return {}, f"config.yaml is malformed: {e}"
    if data is None:
        return {}, None
    if not isinstance(data, dict):
        return {}, "config.yaml must be a YAML mapping"
    return data, None


def _dump_config_dict(cfg: dict[str, Any]) -> str:
    """Serialize a config dict to YAML with key order preserved.

    Note: this re-emits the file from scratch — any comments in the
    original config.yaml will be lost. Documented in the form's caution text.
    """
    import yaml

    return yaml.safe_dump(
        cfg,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )


def _format_list_field(items: list[Any] | None) -> str:
    """Join a list of items with newlines for a textarea."""
    if not items:
        return ""
    return "\n".join(str(x) for x in items)


def _parse_list_field(text: str) -> list[str]:
    """Split newline-separated textarea text, strip, drop empties.

    Commas are literal text, not delimiters: a location like
    "Tokyo, Japan" must round-trip as one entry. Use `_parse_gics_field`
    for the GICS picker values, which JS joins with commas.
    """
    if not text:
        return []
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s:
            out.append(s)
    return out


def _parse_gics_field(text: str) -> list[str]:
    """Split GICS codes on commas or newlines (JS joins with commas)."""
    if not text:
        return []
    out: list[str] = []
    for line in text.replace(",", "\n").splitlines():
        s = line.strip()
        if s:
            out.append(s)
    return out


# --- GICS column-browser data -------------------------------------------
# Sector names (2-digit prefix → human name). GICS has 11 sectors, all
# stable since the 2016 restructure. Group and industry names come from
# data/gics_hierarchy.csv; sub-industry names/definitions come from
# data/gics_reference.csv, which is also the LLM reference.
_GICS_SECTOR_NAMES: dict[str, str] = {
    "10": "Energy",
    "15": "Materials",
    "20": "Industrials",
    "25": "Consumer Discretionary",
    "30": "Consumer Staples",
    "35": "Health Care",
    "40": "Financials",
    "45": "Information Technology",
    "50": "Communication Services",
    "55": "Utilities",
    "60": "Real Estate",
}

_GICS_HIERARCHY_CACHE: dict[str, dict[str, str]] | None = None
_GICS_TREE_CACHE: str | None = None


def _gics_hierarchy() -> dict[str, dict[str, str]]:
    """Load code → {level, name, parent} for sectors/groups/industries."""
    global _GICS_HIERARCHY_CACHE
    if _GICS_HIERARCHY_CACHE is None:
        hierarchy: dict[str, dict[str, str]] = {}
        path = Path(__file__).parent.parent / "data" / "gics_hierarchy.csv"
        try:
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    code = (row.get("Code") or "").strip()
                    name = " ".join((row.get("Name") or "").split())
                    if not code or not name:
                        continue
                    hierarchy[code] = {
                        "level": (row.get("Level") or "").strip(),
                        "name": name,
                        "parent": (row.get("Parent") or "").strip(),
                    }
        except OSError:
            logger.warning("serve: could not read %s for GICS names", path)
        _GICS_HIERARCHY_CACHE = hierarchy
    return _GICS_HIERARCHY_CACHE


def _build_gics_tree_json() -> str:
    """Build the 4-level GICS hierarchy JSON for the column browser.

    Sub-industry names come from data/gics_reference.csv (the same file the
    LLM prompt uses); sector/group/industry names come from
    data/gics_hierarchy.csv. Cached at module level, loaded once per process.
    Returns a JSON string ready to inject into a <script> tag.
    """
    global _GICS_TREE_CACHE
    if _GICS_TREE_CACHE is not None:
        return _GICS_TREE_CACHE

    hierarchy = _gics_hierarchy()
    csv_path = Path(__file__).parent.parent / "data" / "gics_reference.csv"
    # Nested dict keyed by sector → group → industry → [sub-industries]
    sectors: dict[str, dict[str, dict[str, list[dict[str, str]]]]] = {}
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = (row.get("Sub-Industry Code") or "").strip()
            name = (row.get("Sub-Industry") or "").strip()
            if not code or not name or len(code) != 8 or not code.isdigit():
                continue
            sector_c, group_c, industry_c = code[:2], code[:4], code[:6]
            sectors.setdefault(sector_c, {}).setdefault(group_c, {}).setdefault(
                industry_c, []
            ).append({"c": code, "n": name})

    def _name(code: str, fallback: str) -> str:
        return hierarchy.get(code, {}).get("name", fallback)

    # Flatten to the JS tree shape used by the column browser:
    # [{c, n, g:[{c, n, i:[{c, n, s:[{c, n}, ...]}]}]}]
    tree = []
    for sector_c in sorted(sectors):
        groups = []
        for group_c in sorted(sectors[sector_c]):
            industries = []
            for industry_c in sorted(sectors[sector_c][group_c]):
                sub_industries = list(sectors[sector_c][group_c][industry_c])
                sub_industries.sort(key=lambda item: item["c"])
                industries.append({
                    "c": industry_c,
                    "n": _name(industry_c, f"Industry {industry_c}"),
                    "s": sub_industries,
                })
            groups.append({
                "c": group_c,
                "n": _name(group_c, f"Group {group_c}"),
                "i": industries,
            })
        tree.append({
            "c": sector_c,
            "n": _name(
                sector_c,
                _GICS_SECTOR_NAMES.get(sector_c, f"Sector {sector_c}"),
            ),
            "g": groups,
        })

    _GICS_TREE_CACHE = json.dumps(tree, ensure_ascii=False)
    return _GICS_TREE_CACHE


def _apply_updates_to_cfg(
    cfg: dict[str, Any], path: str, value: Any
) -> str | None:
    parts = path.split(".")
    cur: Any = cfg
    for key in parts[:-1]:
        if not isinstance(cur, dict):
            return f"Path {path!r} collides with non-dict at {key!r}"
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    if not isinstance(cur, dict):
        return f"Path {path!r} collides with non-dict at {parts[-2]!r}"
    cur[parts[-1]] = value
    return None


def _apply_config_updates(
    updates: list[tuple[str, Any]],
    config_path: str | Path | None = None,
) -> str | None:
    """Apply dotted-path updates to config.yaml and write it once atomically.

    Refuses to overwrite a malformed existing config. Returns error or None.
    """
    import yaml

    cfg, err = _load_config_dict_checked(config_path)
    if err:
        return err
    for path, value in updates:
        if (err := _apply_updates_to_cfg(cfg, path, value)):
            return err
    try:
        dumped = _dump_config_dict(cfg)
    except yaml.YAMLError as e:
        return f"Failed to serialize config: {e}"

    target = (
        Path(config_path) if config_path is not None else _PROJECT_ROOT / "config.yaml"
    )
    tmp = target.with_suffix(".yaml.tmp")
    try:
        tmp.write_text(dumped, encoding="utf-8")
        tmp.replace(target)
    except OSError as e:
        return str(e)
    return None


def _update_config_value(
    path: str, value: Any, config_path: str | Path | None = None
) -> str | None:
    """Update a single dotted-path value in config.yaml atomically."""
    return _apply_config_updates([(path, value)], config_path)


# --- Templates & static files ----------------------------------------------
#
# Every page is a real file under src/templates/. One Jinja2 environment is
# built per app (see create_app) with autoescape ON, so `{{ value }}` is
# HTML-escaped by default: job titles, companies, locations, descriptions,
# LLM reasoning, run tracebacks, config text and form values all come from
# outside this module and must never be injected as raw markup. A template
# opts out with `|safe` only for a value this module generated itself (see
# settings.html's GICS tree JSON).
#
# The stylesheet is the real file src/static/styles.css, served at
# /static/styles.css by the StaticFiles mount in create_app. Do not inline
# CSS into templates again.

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _build_templates_env(
    db_path: str | None = None,
    config_path: str | Path | None = None,
) -> Environment:
    """Build the single Jinja2 environment used to render every page.

    Templates are loaded from src/templates/ on disk, with autoescape on.
    Called once per app in create_app and stored on `app.state.templates`.

    `db_path` is the app's own database: it feeds the sidebar/dashboard size
    readout through the `db_size` global. Omitted (a bare call, as in tests),
    the readout degrades to an em dash instead of reaching for the live DB.
    """
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=True,
    )
    # Shared helpers. Registered as globals so each render only passes data.
    env.globals["format_dt"] = _format_datetime
    env.globals["error_title"] = _error_title
    env.globals["error_hint"] = _error_hint
    env.globals["calc_duration"] = _calc_duration
    env.globals["format_ms"] = _format_ms
    # Presentation-only helpers added for the redesigned pages: a relative
    # timestamp, the on-disk DB size, and the next scheduler slot.
    env.globals["rel_time"] = _relative_time
    env.globals["db_size"] = _db_size_reader(db_path)
    if config_path is not None:
        env.globals["next_run"] = lambda: _next_run_info(config_path)
    else:
        env.globals["next_run"] = _next_run_info
    env.globals["gics_name"] = _gics_name
    return env


def _calc_duration(start_iso: str, finish_iso: str) -> str:
    """Return a short human-readable duration between two ISO timestamps."""
    try:
        from datetime import datetime as _dt
        fmt = "%Y-%m-%dT%H:%M:%S"
        s = _dt.strptime(start_iso[:19], fmt)
        f = _dt.strptime(finish_iso[:19], fmt)
        secs = int((f - s).total_seconds())
        if secs < 60:
            return f"{secs}s"
        return f"{secs // 60}m{secs % 60}s"
    except (ValueError, TypeError):
        return "—"


_SETTINGS_TABS = ("search", "filters", "llm", "industries", "advanced")


def _normalize_settings_tab(value: object) -> str:
    return value if value in _SETTINGS_TABS else "search"


def _int_setting(value: object, default: int) -> int:
    if not isinstance(value, (int, float, str)):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _positive_int_setting(value: object, default: int) -> int:
    """Return a positive integer setting, falling back to `default` for 0/missing."""
    number = _int_setting(value, default)
    return number if number > 0 else default


def _settings_quick_kwargs(config_path: str | Path | None = None) -> dict[str, Any]:
    """Read config.yaml and return kwargs for `_render_settings()`.

    Used by both the GET /settings route and the POST /settings/quick error
    re-render path so the quick form is always populated with current values.
    """
    cfg = _load_config_dict(config_path)
    ai = cfg.get("ai", {}) if isinstance(cfg.get("ai"), dict) else {}
    search = cfg.get("search", {}) if isinstance(cfg.get("search"), dict) else {}
    classification = (
        cfg.get("classification", {})
        if isinstance(cfg.get("classification"), dict)
        else {}
    )
    # NOTE: search.is_remote, classification.confidence_threshold,
    # classification.description_max_chars and database.retention_days are
    # deliberately absent. They were rendered as quick-settings fields but
    # read by nothing, so the form let the user change settings that had no
    # effect. Do not re-add them without wiring the consumer.
    return {
        "ai_model": str(ai.get("model", "") or ""),
        "ai_endpoint": str(ai.get("endpoint", "") or ""),
        "ai_key_env": str(ai.get("api_key_env", "") or ""),
        "enrich_batch_size": _int_setting(ai.get("enrich_batch_size"), 5),
        "n_passes": _int_setting(
            classification.get("n_passes"), DEFAULT_N_PASSES
        ),
        "batch_size": _int_setting(
            classification.get("batch_size"), DEFAULT_BATCH_SIZE
        ),
        "requeue_max_age_days": _int_setting(
            classification.get("requeue_max_age_days"), 7
        ),
        "terms_text": _format_list_field(search.get("terms")),
        "locations_text": _format_list_field(search.get("locations")),
        "hours_old": _positive_int_setting(search.get("hours_old"), 24),
        "results_per_term": _positive_int_setting(search.get("results_per_term"), 50),
        "reject_words_text": _format_list_field(cfg.get("reject_words")),
        "desired_gics_text": _format_list_field(cfg.get("desired_gics")),
        "filters_list": (
            [str(item) for item in cfg.get("filters") or [] if isinstance(item, str)]
            if isinstance(cfg.get("filters"), list)
            else []
        ),
        "max_filters": MAX_FILTERS,
        "max_filter_length": MAX_FILTER_LENGTH,
        "gics_tree_json": _build_gics_tree_json(),
    }


def _is_run_alive(request: Request) -> bool:
    """Return True if a manual pipeline run is currently in flight.

    Reads `app.state.run_process` (a `subprocess.Popen | None`) and checks
    whether the process has not yet exited. Auto-clears stale handles.
    """
    proc = getattr(request.app.state, "run_process", None)
    if proc is None:
        return False
    if proc.poll() is None:
        return True
    # Process exited but we never cleared state — clear it now so the
    # sidebar flips back to "Idle" on the next render.
    request.app.state.run_process = None
    request.app.state.run_started_at = None
    return False


def _is_scheduler_running(request: Request) -> bool:
    """Return True if the host daemon's scheduler is mid-run.

    The daemon attaches its `Scheduler` to `app.state.scheduler` (see
    serve_daemon in src/daemon.py); `Scheduler.is_running()` reflects the
    in-process `_run_in_flight` flag, and the web UI and scheduler share one
    process, so this sees scheduled runs too.

    `create_app` is also used standalone (tests, `uvicorn --factory`) where
    no scheduler exists: a missing or foreign `scheduler` means "not running"
    rather than an error.
    """
    scheduler = getattr(request.app.state, "scheduler", None)
    probe = getattr(scheduler, "is_running", None)
    return bool(probe()) if callable(probe) else False


def _query_running_stage(db_path: str, run_id: int | None = None) -> str | None:
    """The stage the in-flight run is in, from its latest run_log event.

    The run log is written as the run progresses, so this needs no extra
    bookkeeping: the newest event of the run that has not finished yet names
    the stage it is in ("scrape", "classify", "enrich", "notify").
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        if run_id is None:
            row = conn.execute(
                "SELECT stage FROM run_log WHERE run_id = ("
                "  SELECT id FROM runs WHERE finished_at IS NULL "
                "  ORDER BY id DESC LIMIT 1"
                ") AND stage IS NOT NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT stage FROM run_log WHERE run_id = ? "
                "AND stage IS NOT NULL ORDER BY id DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        return str(row[0]) if row and row[0] else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _render_page(templates: Environment, name: str, **context: Any) -> HTMLResponse:
    """Render one page with the shared context (sidebar, run state, counts)."""
    return HTMLResponse(templates.get_template(name).render(**context))


def _render_index(templates: Environment, **context: Any) -> HTMLResponse:
    return _render_page(templates, "jobs.html", **context)


def _render_job_detail(templates: Environment, **context: Any) -> HTMLResponse:
    return _render_page(templates, "job_detail.html", **context)


def _render_runs(templates: Environment, **context: Any) -> HTMLResponse:
    return _render_page(templates, "runs.html", **context)


def _render_run_detail(templates: Environment, **context: Any) -> HTMLResponse:
    return _render_page(templates, "run_detail.html", **context)


def _render_dashboard(templates: Environment, **context: Any) -> HTMLResponse:
    return _render_page(templates, "dashboard.html", **context)


def _render_settings(templates: Environment, **context: Any) -> HTMLResponse:
    return _render_page(templates, "settings.html", **context)


def _run_status(request: Request) -> dict[str, Any]:
    """Process-level run state plus the DB row it belongs to.

    A scheduled run and a manual run are different things: the sidebar may
    show "Running" for both, but only a manual subprocess can be stopped from
    this UI. Treating them alike used to render a Stop button that could not
    stop a scheduled run.
    """
    manual = _is_run_alive(request)
    scheduled = _is_scheduler_running(request)
    running = manual or scheduled
    db_path = request.app.state.db_path
    unfinished = _query_active_run(db_path)
    active = unfinished if running else None
    stage = _query_running_stage(db_path, active["id"]) if active else None
    return {
        "running": running,
        "mode": "manual" if manual else ("scheduled" if scheduled else ""),
        "can_stop": manual,
        "stage": stage or ("starting" if running else None),
        "active_run": active,
        "unfinished_run": unfinished,
    }


def _page_context(request: Request, active_page: str) -> dict[str, Any]:
    """Common context for every page: counts, run state, last completed run."""
    db_path = request.app.state.db_path
    counts = _query_status_counts(db_path)
    run = _run_status(request)
    return {
        "active_page": active_page,
        "status_counts": counts,
        "jobs_total": counts["all"],
        "is_running": run["running"],
        "run_mode": run["mode"],
        "can_stop": run["can_stop"],
        "run_stage": run["stage"],
        "active_run": run["active_run"],
        "unfinished_run": run["unfinished_run"],
        "last_completed_run": _query_last_completed_run(db_path),
        "last_successful_run": _query_last_successful_run(db_path),
    }


def _jobs_url(
    *,
    status: str = "approved",
    q: str | None = None,
    sort: str = "newest",
    notified: str | None = None,
    fit_min: int | None = None,
    page: int = 1,
) -> str:
    """Build a jobs URL, omitting defaults so links stay readable."""
    params: dict[str, str] = {}
    if status != "approved":
        params["status"] = status
    if q:
        params["q"] = q
    if sort != "newest":
        params["sort"] = sort
    if status == "approved" and notified is not None:
        params["notified"] = notified
    if status == "approved" and fit_min is not None:
        params["fit_min"] = str(fit_min)
    if page > 1:
        params["page"] = str(page)
    query = urlencode(params)
    return "/jobs" + (f"?{query}" if query else "")


def _jobs_page_context(
    db_path: str,
    counts: dict[str, int],
    *,
    status: str | None,
    q: str | None,
    sort: str | None,
    page: object,
    notified: str | None,
    fit_min: str | None,
) -> dict[str, Any]:
    """Filters, counts, pagination and rows for the jobs page."""
    status = _normalize_status_filter(status)
    q = (q or "").strip()[:120] or None
    sort = _normalize_sort(sort)
    page_number = _parse_positive_int(page, 1)

    # Delivery and fit filters only make sense inside the approved inbox.
    notified_value = _normalize_notified(notified) if status == "approved" else None
    fit_value = _normalize_fit_min(fit_min) if status == "approved" else None

    where, params = _jobs_where(
        status=status, q=q, notified=notified_value, fit_min=fit_value
    )
    total = 0
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        total = int(
            conn.execute(
                f"SELECT COUNT(*) FROM jobs WHERE {where}", params
            ).fetchone()[0]
        )
    finally:
        conn.close()

    pages = max(1, math.ceil(total / _PER_PAGE))
    page_number = min(max(page_number, 1), pages)
    offset = (page_number - 1) * _PER_PAGE
    jobs, _ = _query_jobs_page(
        db_path,
        status=status,
        q=q,
        notified=notified_value,
        fit_min=fit_value,
        sort=sort,
        limit=_PER_PAGE,
        offset=offset,
    )

    views = [
        {
            "key": "inbox",
            "label": "Inbox",
            "count": counts["approved"],
            "url": _jobs_url(status="approved", q=q, sort=sort),
            "active": status == "approved",
        },
        {
            "key": "rejected",
            "label": "Rejected",
            "count": counts["rejected"],
            "url": _jobs_url(status="rejected", q=q, sort=sort),
            "active": status == "rejected",
        },
        {
            "key": "unknown",
            "label": "Needs review",
            "count": counts["unknown"],
            "url": _jobs_url(status="unknown", q=q, sort=sort),
            "active": status == "unknown",
        },
        {
            "key": "all",
            "label": "All jobs",
            "count": counts["all"],
            "url": _jobs_url(status="all", q=q, sort=sort),
            "active": status == "all",
        },
    ]

    notified_links = [
        {
            "label": "All",
            "count": counts["approved"],
            "url": _jobs_url(status="approved", q=q, sort=sort, fit_min=fit_value),
            "active": notified_value is None,
        },
        {
            "label": "Notified",
            "count": counts["notified"],
            "url": _jobs_url(
                status="approved", q=q, sort=sort, notified="1", fit_min=fit_value
            ),
            "active": notified_value == "1",
        },
        {
            "label": "Waiting",
            "count": counts["pending"],
            "url": _jobs_url(
                status="approved", q=q, sort=sort, notified="0", fit_min=fit_value
            ),
            "active": notified_value == "0",
        },
    ]

    fit_links = [
        {
            "label": "Any fit",
            "url": _jobs_url(status="approved", q=q, sort=sort, notified=notified_value),
            "active": fit_value is None,
        },
        {
            "label": "6+",
            "url": _jobs_url(
                status="approved", q=q, sort=sort, notified=notified_value, fit_min=6
            ),
            "active": fit_value == 6,
        },
        {
            "label": "8+",
            "url": _jobs_url(
                status="approved", q=q, sort=sort, notified=notified_value, fit_min=8
            ),
            "active": fit_value == 8,
        },
    ]

    sort_options = [
        {
            "value": "newest",
            "label": "Newest first",
            "active": sort == "newest",
        },
        {"value": "fit", "label": "Best fit", "active": sort == "fit"},
        {"value": "company", "label": "Company A–Z", "active": sort == "company"},
    ]

    if status == "approved":
        if notified_value == "0":
            page_title = "Waiting"
            page_sub = (
                "Approved by the model but not delivered to Telegram yet"
            )
        else:
            page_title = "Inbox"
            page_sub = (
                f"{counts['approved']:,} approved · "
                f"{counts['notified']:,} notified · "
                f"{counts['pending']:,} waiting"
            )
    elif status == "rejected":
        page_title = "Rejected"
        page_sub = (
            f"The audit trail · {counts['rejected']:,} postings the model "
            "or a filter rejected"
        )
    elif status == "unknown":
        page_title = "Needs review"
        page_sub = f"{counts['unknown']:,} postings without a clear verdict"
    else:
        page_title = "All jobs"
        page_sub = f"{counts['all']:,} postings across every status"

    if q:
        page_sub += f" · matching “{q}”"
    if fit_value is not None:
        page_sub += f" · fit {fit_value}+"

    return {
        "jobs": jobs,
        "current_status": status,
        "status": status,
        "q": q or "",
        "sort": sort,
        "notified": notified_value,
        "fit_min": fit_value,
        "views": views,
        "notified_links": notified_links,
        "fit_links": fit_links,
        "sort_options": sort_options,
        "page_title": page_title,
        "page_sub": page_sub,
        "total": total,
        "page": page_number,
        "pages": pages,
        "showing_from": (offset + 1) if total else 0,
        "showing_to": min(offset + _PER_PAGE, total),
        "prev_url": (
            _jobs_url(
                status=status,
                q=q,
                sort=sort,
                notified=notified_value,
                fit_min=fit_value,
                page=page_number - 1,
            )
            if page_number > 1
            else None
        ),
        "next_url": (
            _jobs_url(
                status=status,
                q=q,
                sort=sort,
                notified=notified_value,
                fit_min=fit_value,
                page=page_number + 1,
            )
            if page_number < pages
            else None
        ),
        "clear_url": _jobs_url(
            status=status,
            sort=sort,
            notified=notified_value,
            fit_min=fit_value,
        ),
    }


def _jobs_html(
    request: Request,
    *,
    status: str | None = None,
    q: str | None = None,
    sort: str | None = None,
    page: str | None = None,
    notified: str | None = None,
    fit_min: str | None = None,
) -> HTMLResponse:
    """Shared handler for `/` and `/jobs` (same inbox-first page)."""
    context = _page_context(request, "jobs")
    context.update(
        _jobs_page_context(
            request.app.state.db_path,
            context["status_counts"],
            status=status,
            q=q,
            sort=sort,
            page=page,
            notified=notified,
            fit_min=fit_min,
        )
    )
    return _render_index(request.app.state.templates, **context)


# --- App factory ----------------------------------------------------------


def _app_config_path(request: Request) -> str | None:
    """Explicit config path for this app, or None to follow _PROJECT_ROOT.

    Tests patch `_PROJECT_ROOT` after creating the app to sandbox settings
    writes; keeping the dynamic fallback preserves that. An explicitly passed
    `config_path` pins every settings read/write to that file.
    """
    if getattr(request.app.state, "config_path_explicit", False):
        return str(request.app.state.config_path)
    return None


def _origin_host(value: str) -> str | None:
    """Normalized host[:port] for an Origin/Referer URL, or None if invalid."""
    raw = value.strip()
    if not raw or raw.lower() == "null":
        return None
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return None
    if not parsed.netloc:
        return None
    host = parsed.netloc.lower()
    scheme = parsed.scheme.lower()
    if scheme == "http" and host.endswith(":80"):
        host = host[:-3]
    elif scheme == "https" and host.endswith(":443"):
        host = host[:-4]
    return host


def _is_same_origin_request(request: Request) -> bool:
    """Check Origin/Referer against the request Host.

    Missing headers are allowed so curl and TestClient keep working. A
    browser always sends Origin on cross-site POSTs, so a mismatch is
    rejected. Scheme is intentionally ignored: the daemon may sit behind a
    TLS-terminating proxy that presents https to the browser and http here.
    """
    source = request.headers.get("origin") or request.headers.get("referer")
    if not source:
        return True
    source_host = _origin_host(source)
    if source_host is None:
        return False
    expected_raw = request.headers.get("host") or request.url.netloc or ""
    expected_host = expected_raw.strip().lower()
    scheme = request.url.scheme.lower()
    if scheme == "http" and expected_host.endswith(":80"):
        expected_host = expected_host[:-3]
    elif scheme == "https" and expected_host.endswith(":443"):
        expected_host = expected_host[:-4]
    if not expected_host:
        return False
    return source_host == expected_host


def _public_config_summary(config_path: str | Path | None = None) -> dict[str, Any]:
    """Redacted config summary for /status. Never includes the API key."""
    cfg = _load_config_dict(config_path)
    ai = cfg.get("ai", {}) if isinstance(cfg.get("ai"), dict) else {}
    search = cfg.get("search", {}) if isinstance(cfg.get("search"), dict) else {}
    desired = cfg.get("desired_gics")
    desired_list = (
        [str(item) for item in desired if item is not None]
        if isinstance(desired, list)
        else []
    )
    terms = search.get("terms")
    terms_list = (
        [str(item) for item in terms if item is not None]
        if isinstance(terms, list)
        else []
    )
    locations = search.get("locations")
    locations_list = locations if isinstance(locations, list) else []
    return {
        "model": str(ai.get("model", "") or ""),
        "endpoint": str(ai.get("endpoint", "") or ""),
        "desired_gics": desired_list,
        "desired_gics_count": len(desired_list),
        "search_terms": terms_list,
        "search_terms_count": len(terms_list),
        "locations_count": len(locations_list),
    }


def create_app(
    db_path: str | None = None,
    config_path: str | Path | None = None,
) -> FastAPI:
    """Create the FastAPI app for the browse/replay daemon.

    `db_path` defaults to data/jobs.db. `config_path` defaults to
    `<project root>/config.yaml`; both are stored on `app.state` and passed
    to manual run subprocesses so they never fall back to defaults.
    Tests pass tmp_path paths.
    """
    resolved_db = db_path or _DEFAULT_DB_PATH
    resolved_config = (
        str(config_path)
        if config_path is not None
        else str(_PROJECT_ROOT / "config.yaml")
    )

    app = FastAPI(
        title="Job Search — Browse & Replay",
        description="Minimal web UI for browsing jobs and replaying classifications.",
    )

    # Stash the db/config paths on the app so handlers can read them.
    app.state.db_path = resolved_db
    app.state.config_path = resolved_config
    app.state.config_path_explicit = config_path is not None

    # One Jinja2 environment for the whole app: real files from src/templates/,
    # autoescape on. Renderers take it as their first argument.
    app.state.templates = _build_templates_env(
        resolved_db, resolved_config if config_path is not None else None
    )

    # Serve the real stylesheet (and any future assets) from src/static.
    # Templates link /static/styles.css — CSS is never inlined into a page.
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.middleware("http")
    async def _revalidate_static(request: Request, call_next):
        """Make browsers revalidate /static/* instead of reusing a stale copy.

        Without a Cache-Control header a browser applies heuristic freshness
        to the stylesheet and can keep rendering an old design long after the
        file changed. `no-cache` still allows a 304 when the ETag matches.
        """
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.middleware("http")
    async def _same_origin_guard(request: Request, call_next):
        """Reject cross-origin state-changing requests (CSRF defense)."""
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            if not _is_same_origin_request(request):
                return JSONResponse(
                    {"error": "Cross-origin request rejected"},
                    status_code=403,
                )
        return await call_next(request)

    # Ensure the schema exists (creates DB file on first run).
    # Don't fail if the DB doesn't exist yet — handlers will return empty.
    try:
        setup_database(resolved_db)
    except Exception as e:  # noqa: BLE001 — a DB that cannot be opened must not stop the UI from serving
        logger.warning(f"serve: setup_database failed: {e}")

    # --- HTML routes ---

    # W11 T3: state for the in-flight manual pipeline run.
    app.state.run_process = None
    app.state.run_started_at = None
    # Serializes the check-for-running + spawn in POST /run so two quick
    # clicks cannot both pass the check and start two writers.
    app.state.run_lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request,
        status: str | None = None,
        q: str | None = None,
        sort: str | None = None,
        page: str | None = None,
        notified: str | None = None,
        fit_min: str | None = None,
    ) -> HTMLResponse:
        """Inbox-first job list.

        The homepage used to list every status newest-first, which meant the
        first screen was ~90% rejected rows. `approved` is the default view;
        `status=all` restores the old browse-everything behaviour.
        """
        return _jobs_html(
            request,
            status=status,
            q=q,
            sort=sort,
            page=page,
            notified=notified,
            fit_min=fit_min,
        )

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs_list(
        request: Request,
        status: str | None = None,
        q: str | None = None,
        sort: str | None = None,
        page: str | None = None,
        notified: str | None = None,
        fit_min: str | None = None,
    ) -> HTMLResponse:
        return _jobs_html(
            request,
            status=status,
            q=q,
            sort=sort,
            page=page,
            notified=notified,
            fit_min=fit_min,
        )

    @app.get("/jobs/{job_id_str}", response_class=HTMLResponse)
    def job_detail(request: Request, job_id_str: str) -> HTMLResponse:
        db = request.app.state.db_path
        job = _query_job(db, job_id_str)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        verdicts = _query_verdicts_for_job(db, job_id_str)
        context = _page_context(request, "jobs")
        context.update(job=job, verdicts=verdicts)
        return _render_job_detail(request.app.state.templates, **context)

    @app.post("/jobs/{job_id_str}/replay")
    def replay(request: Request, job_id_str: str) -> JSONResponse:
        """Re-classification endpoint (kept for API clients; UI no longer links).

        The implementation is still a stub. The detail page used to expose a
        button that POSTed here, which navigated the browser to this raw JSON
        and looked like a broken action. Until a real per-job replay exists,
        the UI does not offer it.
        """
        job = _query_job(request.app.state.db_path, job_id_str)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return JSONResponse(
            {
                "status": "accepted",
                "job_id": job_id_str,
                "note": "replay not implemented yet",
            },
            status_code=202,
        )

    # --- HTML routes: runs, dashboard, settings ---

    @app.get("/runs", response_class=HTMLResponse)
    def html_runs(request: Request) -> HTMLResponse:
        db = request.app.state.db_path
        context = _page_context(request, "runs")
        context["runs"] = _query_runs(db, limit=50)
        return _render_runs(request.app.state.templates, **context)

    @app.get("/runs/{run_id_str}", response_class=HTMLResponse)
    def html_run_detail(request: Request, run_id_str: str) -> HTMLResponse:
        try:
            run_id = int(run_id_str)
        except (TypeError, ValueError):
            raise HTTPException(status_code=404, detail="Run not found") from None
        db = request.app.state.db_path
        run = _query_run(db, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        events, total_events = _query_run_events(db, run_id)
        context = _page_context(request, "runs")
        context.update(
            run=run,
            events=events,
            total_events=total_events,
            stage_times=_stage_timings(run, events),
            current_stage=_current_stage(events),
        )
        return _render_run_detail(request.app.state.templates, **context)

    @app.get("/ui", response_class=HTMLResponse)
    def html_ui(request: Request) -> HTMLResponse:
        db = request.app.state.db_path
        context = _page_context(request, "dashboard")
        last = context["last_successful_run"]
        completed = context["last_completed_run"]
        unfinished = context["unfinished_run"]
        failed_run = completed if completed and completed.get("error") else None
        context.update(
            last_run=last,
            recent_runs=_query_runs(db, limit=8),
            failed_run=failed_run,
            error=failed_run.get("error") if failed_run else None,
            # An unfinished row is only "running" while the process says so;
            # otherwise it is a run that died mid-flight (daemon restart,
            # killed subprocess) and must be surfaced as stale.
            stale_run=unfinished if unfinished and not context["is_running"] else None,
        )
        return _render_dashboard(request.app.state.templates, **context)

    @app.get("/settings", response_class=HTMLResponse)
    def html_settings(
        request: Request, saved: str | None = None, tab: str | None = None
    ) -> HTMLResponse:
        flash_ok = "Quick settings saved." if saved == "1" else None
        cfg_path = _app_config_path(request)
        context = _page_context(request, "settings")
        context.update(
            config_content=_read_config_yaml(cfg_path),
            profile_content=_read_profile_yaml(),
            saved_ok=flash_ok,
            active_tab=_normalize_settings_tab(tab),
            **_settings_quick_kwargs(cfg_path),
        )
        return _render_settings(request.app.state.templates, **context)

    @app.post("/settings/save", response_class=HTMLResponse)
    async def settings_save(request: Request) -> HTMLResponse:
        """Save config.yaml or profile.yaml from the raw-file editor."""
        current_tab = "advanced"
        cfg_path = _app_config_path(request)

        def _render(saved_ok: str | None = None, saved_err: str | None = None) -> HTMLResponse:
            context = _page_context(request, "settings")
            context.update(
                config_content=_read_config_yaml(cfg_path),
                profile_content=_read_profile_yaml(),
                saved_ok=saved_ok,
                saved_err=saved_err,
                active_tab=current_tab,
                **_settings_quick_kwargs(cfg_path),
            )
            return _render_settings(request.app.state.templates, **context)

        try:
            form = await request.form()
        except Exception:  # noqa: BLE001 — an unparseable form must render an error, not a 500
            return _render(saved_err="Could not parse form submission. (Is python-multipart installed?)")

        section = form.get("section")
        raw_content = form.get("content", "")
        content = raw_content if isinstance(raw_content, str) else ""

        if section == "config":
            err = _save_config_yaml(content, cfg_path)
            if err:
                return _render(saved_err=f"Failed to save config.yaml: {err}")
            return _render(saved_ok="config.yaml saved successfully.")

        if section == "profile":
            err = _save_profile_yaml(content)
            if err:
                return _render(saved_err=f"Failed to save profile.yaml: {err}")
            return _render(saved_ok="profile.yaml saved successfully.")

        return _render(saved_err="Unknown section: must be 'config' or 'profile'.")

    @app.post("/settings/quick", response_class=HTMLResponse)
    async def settings_quick(request: Request) -> Response:
        """Save the quick-settings form back to config.yaml.

        Only fields present in the submitted form are written, so a future
        tabbed/partial form cannot blank unrelated settings. Every numeric
        field is validated before the first write; a bad value leaves the
        file untouched.
        """
        current_tab = "search"
        cfg_path = _app_config_path(request)

        def _render(
            saved_ok: str | None = None,
            saved_err: str | None = None,
            filters_override: list[str] | None = None,
        ) -> HTMLResponse:
            context = _page_context(request, "settings")
            quick_kwargs = _settings_quick_kwargs(cfg_path)
            if filters_override is not None:
                quick_kwargs["filters_list"] = filters_override
            context.update(
                config_content=_read_config_yaml(cfg_path),
                profile_content=_read_profile_yaml(),
                saved_ok=saved_ok,
                saved_err=saved_err,
                active_tab=current_tab,
                **quick_kwargs,
            )
            return _render_settings(request.app.state.templates, **context)

        try:
            form = await request.form()
        except Exception:  # noqa: BLE001 — an unparseable form must render an error, not a 500
            return _render(saved_err="Could not parse form submission. (Is python-multipart installed?)")

        current_tab = _normalize_settings_tab(form.get("tab"))

        def _has(name: str) -> bool:
            return form.get(name) is not None

        def _str(name: str) -> str:
            value = form.get(name)
            return str(value).strip() if value is not None else ""

        def _int_field(
            name: str, label: str, minimum: int, maximum: int
        ) -> tuple[int | None, str | None]:
            try:
                value = int(_str(name))
            except (TypeError, ValueError):
                return None, f"{label} must be an integer"
            if value < minimum or value > maximum:
                return None, f"{label} must be between {minimum} and {maximum}"
            return value, None

        # Parse everything first: a bad pass count must not leave a half-saved
        # config behind.
        updates: list[tuple[str, Any]] = []
        if _has("model"):
            updates.append(("ai.model", _str("model")))
        if _has("endpoint"):
            updates.append(("ai.endpoint", _str("endpoint")))
        if _has("enrich_batch_size"):
            value, err = _int_field("enrich_batch_size", "ai.enrich_batch_size", 1, 50)
            if err:
                return _render(saved_err=err)
            updates.append(("ai.enrich_batch_size", value))

        if _has("terms"):
            updates.append(("search.terms", _parse_list_field(_str("terms"))))
        if _has("locations"):
            updates.append(("search.locations", _parse_list_field(_str("locations"))))
        if _has("hours_old"):
            value, err = _int_field("hours_old", "search.hours_old", 1, 720)
            if err:
                return _render(saved_err=err)
            updates.append(("search.hours_old", value))
        if _has("results_per_term"):
            value, err = _int_field(
                "results_per_term", "search.results_per_term", 1, 1000
            )
            if err:
                return _render(saved_err=err)
            updates.append(("search.results_per_term", value))
        if _has("n_passes"):
            value, err = _int_field("n_passes", "classification.n_passes", 1, 5)
            if err:
                return _render(saved_err=err)
            updates.append(("classification.n_passes", value))
        if _has("batch_size"):
            value, err = _int_field(
                "batch_size", "classification.batch_size", 1, 50
            )
            if err:
                return _render(saved_err=err)
            updates.append(("classification.batch_size", value))
        if _has("requeue_max_age_days"):
            value, err = _int_field(
                "requeue_max_age_days",
                "classification.requeue_max_age_days",
                0,
                365,
            )
            if err:
                return _render(saved_err=err)
            updates.append(("classification.requeue_max_age_days", value))

        if _has("reject_words"):
            updates.append(("reject_words", _parse_list_field(_str("reject_words"))))
        if _has("desired_gics"):
            updates.append(("desired_gics", _parse_gics_field(_str("desired_gics"))))
        if _has("filters_present") or _has("filters"):
            raw_filters = [
                str(value) for value in form.getlist("filters")
            ]
            try:
                normalized_filters = normalize_filters(raw_filters)
            except ValueError as e:
                return _render(
                    saved_err=f"Custom filters: {e}",
                    filters_override=raw_filters,
                )
            updates.append(("filters", normalized_filters))

        try:
            if (err := _apply_config_updates(updates, cfg_path)):
                return _render(saved_err=err)
        except Exception as e:  # pragma: no cover — defensive  # noqa: BLE001 — a bad settings value must render an error, not a 500
            return _render(saved_err=f"Unexpected error: {e}")

        query = urlencode({"saved": "1", "tab": current_tab})
        return RedirectResponse(url=f"/settings?{query}", status_code=303)

    # --- Manual run / stop (W11 T3) ---

    @app.post("/run", response_model=None)
    def manual_run(request: Request):
        """Spawn a manual `run` subprocess for the pipeline.

        Returns 303 redirect to /ui on success, or 409 if a run is already in
        flight — either a manual one we spawned (`app.state.run_process`) or a
        daemon-scheduled one (`app.state.scheduler.is_running()`). Letting a
        second pipeline start during a scheduled run means two writers on the
        same SQLite DB, which surfaces as intermittent "database is locked"
        mid-classify and half-written runs.

        The child is the current interpreter with `-m src run --config ...
        --db-path ...`, not `uv run job-search run`: `uv run` can
        re-resolve/re-sync the environment and blocks on the uv lock while a
        `uv sync` is in flight, under a live daemon that is already running in
        the right environment. Passing our own config/db paths keeps the child
        from silently using defaults that differ from the daemon's.

        It runs detached (start_new_session=True) so /run/stop can terminate
        the whole process group via killpg.
        """
        with request.app.state.run_lock:
            if (
                _is_run_alive(request)
                or _is_scheduler_running(request)
                or is_run_locked(run_lock_path(request.app.state.db_path))
            ):
                return JSONResponse(
                    {"error": "Pipeline already running"},
                    status_code=409,
                )
            try:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "src",
                        "run",
                        "--config",
                        str(request.app.state.config_path),
                        "--db-path",
                        str(request.app.state.db_path),
                    ],
                    cwd=str(_PROJECT_ROOT),
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError as e:
                return JSONResponse(
                    {"error": f"Failed to spawn run: {e}"},
                    status_code=500,
                )
            request.app.state.run_process = proc
            request.app.state.run_started_at = datetime.now()
        return RedirectResponse(url="/ui", status_code=303)

    @app.post("/run/stop", response_model=None)
    def manual_stop(request: Request):
        """Terminate the running pipeline subprocess.

        Returns 303 redirect to /ui on success, or 404 if no run is alive.
        Sends SIGTERM to the process group; if it doesn't exit within 5s,
        escalates to SIGKILL.
        """
        proc = getattr(request.app.state, "run_process", None)
        if proc is None or proc.poll() is not None:
            # Clear stale state if any
            request.app.state.run_process = None
            request.app.state.run_started_at = None
            return JSONResponse(
                {"error": "No pipeline run is currently active"},
                status_code=404,
            )
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, PermissionError):
            pgid = None
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2)
        with request.app.state.run_lock:
            request.app.state.run_process = None
            request.app.state.run_started_at = None
        return RedirectResponse(url="/ui", status_code=303)

    # --- JSON API routes ---

    @app.get("/api/jobs")
    def api_jobs(request: Request, status: str | None = None) -> JSONResponse:
        jobs = _query_jobs(
            request.app.state.db_path,
            status=status,
            limit=200,
        )
        return JSONResponse(jobs)

    @app.get("/api/runs")
    def api_runs(request: Request) -> JSONResponse:
        runs = _query_runs(request.app.state.db_path)
        return JSONResponse(runs)

    @app.get("/status")
    def status(request: Request) -> JSONResponse:
        db = request.app.state.db_path
        last = _query_last_run(db)
        consecutive = check_consecutive_failures(db)
        return JSONResponse(
            {
                "db_path": db,
                "config": _public_config_summary(_app_config_path(request)),
                "last_run": last,
                "consecutive_failures": consecutive,
            }
        )

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        db = request.app.state.db_path
        schema_version = 0
        last_run_id = None
        last_run_error = None
        last_started_at = None
        last_finished_at = None
        conn = None
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            # Each query is guarded on its own: a missing table in one
            # probe must not blank out the other.
            try:
                row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
                if row and row[0] is not None:
                    schema_version = int(row[0])
            except sqlite3.Error:
                schema_version = 0
            try:
                row = conn.execute(
                    "SELECT id, error, started_at, finished_at "
                    "FROM runs ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row:
                    last_run_id = row[0]
                    last_started_at = row[2]
                    last_finished_at = row[3]
                    if row[1]:
                        last_run_error = str(row[1]).split("\n", 1)[0]
            except sqlite3.Error:
                last_run_id = None
                last_run_error = None
                last_started_at = None
                last_finished_at = None
        except sqlite3.Error:
            # Unreadable/openable DB: report the defaults, never raise.
            schema_version = 0
            last_run_id = None
            last_run_error = None
            last_started_at = None
            last_finished_at = None
        finally:
            if conn is not None:
                conn.close()

        degraded: list[str] = []
        if schema_version < SCHEMA_VERSION:
            degraded.append(
                f"schema is v{schema_version}, expected v{SCHEMA_VERSION}"
            )
        if last_run_error:
            degraded.append(f"last run failed: {last_run_error}")
        elif last_run_id is not None and last_finished_at is None:
            if not _is_recent(last_started_at, hours=_RUN_STALE_MINUTES / 60):
                degraded.append(
                    f"run #{last_run_id} started but never finished"
                )
        return JSONResponse(
            {
                "status": "degraded" if degraded else "ok",
                "degraded": bool(degraded),
                "reasons": degraded,
                "db_path": db,
                "schema_version": schema_version,
                "last_run_id": last_run_id,
                "last_run_error": last_run_error,
                "running": _is_run_alive(request) or _is_scheduler_running(request),
            }
        )

    return app


def run_server(host: str = "127.0.0.1", port: int = 8185) -> None:
    """Start the FastAPI browse/replay daemon. Blocks until interrupted.

    This is the entrypoint called by `jobsearch serve`. Uses uvicorn
    programmatically (no need for a separate ASGI process).
    """
    import uvicorn

    app = create_app()
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        # Don't open the browser, don't auto-reload — this is a daemon.
        access_log=True,
    )
    server = uvicorn.Server(config)
    logger.info(f"Starting browse/replay daemon at http://{host}:{port}")
    server.run()
