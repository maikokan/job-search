"""v2 FastAPI browse/replay daemon.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#9

A minimal FastAPI app that serves a custom web UI for browsing and
replaying jobs. Always-on background daemon at 127.0.0.1:8185
(single-user, no auth per Q&A decision).

Endpoints:
  GET  /                  HTML index of active jobs
  GET  /jobs              HTML list (filterable via ?status=)
  GET  /jobs/{id}         Job detail with all verdicts + replay button
  POST /jobs/{id}/replay  Trigger re-classification (stub for W8, full impl later)
  GET  /api/jobs          JSON list of jobs
  GET  /api/runs          JSON list of runs
  GET  /status            Resolved config + last run summary (JSON)

HTML templates are server-rendered (Jinja2) with minimal vanilla JS for
filter/search. Per Q&A: no SPA framework, pragmatic polish.
"""
from __future__ import annotations

import contextlib
import logging
import os
import signal
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from src.db import setup_database
from src.observability import check_consecutive_failures

logger = logging.getLogger(__name__)

# Default DB path resolution — used when create_app() is called without one.
_DEFAULT_DB_PATH = str(
    Path(__file__).resolve().parent.parent / "data" / "jobs.db"
)

# Jinja2 templates directory. We inline a minimal template string in the
# module to avoid creating a templates/ directory just for one file.
_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _row_to_job(row: tuple) -> dict:
    """Convert a `jobs` table row tuple to a JSON-safe dict.

    Column order matches the schema in src/db.py:setup_database.
    """
    return {
        "id": row[0],
        "title": row[1],
        "company": row[2],
        "location": row[3],
        "url": row[4],
        "description": row[5],
        "gics_code": row[6],
        "industry": row[7],
        "gics_confidence": row[8],
        "status": row[9],
        "rejection_reason": row[10],
        "scraped_at": row[15],
    }


def _row_to_verdict(row: tuple) -> dict:
    """Convert a `verdicts` table row tuple to a JSON-safe dict."""
    return {
        "id": row[0],
        "job_id": row[1],
        "pass_number": row[2],
        "fit": row[3],
        "fit_confidence": row[4],
        "gics_code": row[7],
        "gics_confidence": row[8],
        "reasoning": row[10],
        "prompt_version": row[13],
        "model": row[14],
        "created_at": row[16],
    }


def _format_datetime(dt_str: str | None, *, pretty: bool = True) -> str:
    """Format an ISO datetime string to human-readable.

    "2024-06-01T10:30:00.000000" → "2024-06-01 10:30" (pretty)
    None → "—"
    """
    if not dt_str:
        return "—"
    dt_str = dt_str.replace("T", " ")
    if "." in dt_str:
        dt_str = dt_str.split(".")[0]
    if pretty and len(dt_str) > 16:
        dt_str = dt_str[:16]
    return dt_str


def _query_jobs(
    db_path: str,
    status: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """Read jobs from the DB, optionally filtered by status."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        if status:
            cur = conn.execute(
                "SELECT id, title, company, location, url, description, "
                "       gics_code, industry, gics_confidence, status, "
                "       rejection_reason, rejection_detail, job_type, "
                "       is_remote, fit_score, scraped_at "
                "FROM jobs WHERE status = ? "
                "ORDER BY scraped_at DESC LIMIT ?",
                (status, limit),
            )
        else:
            cur = conn.execute(
                "SELECT id, title, company, location, url, description, "
                "       gics_code, industry, gics_confidence, status, "
                "       rejection_reason, rejection_detail, job_type, "
                "       is_remote, fit_score, scraped_at "
                "FROM jobs "
                "ORDER BY scraped_at DESC LIMIT ?",
                (limit,),
            )
        return [_row_to_job(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _query_job(db_path: str, job_id_str: str) -> dict | None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute(
            "SELECT id, title, company, location, url, description, "
            "       gics_code, industry, gics_confidence, status, "
            "       rejection_reason, rejection_detail, job_type, "
            "       is_remote, fit_score, scraped_at "
            "FROM jobs WHERE id = ?",
            (job_id_str,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return _row_to_job(row)
    finally:
        conn.close()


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


def _query_runs(db_path: str, limit: int = 50) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute(
            "SELECT id, started_at, finished_at, scrape_ms, classify_ms, "
            "       enrich_ms, notify_ms, jobs_scraped, jobs_new, "
            "       llm_calls_made, jobs_notified, jobs_rejected, "
            "       jobs_uncertain, error "
            "FROM runs ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _query_last_run(db_path: str) -> dict | None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute(
            "SELECT id, started_at, finished_at, jobs_scraped, jobs_new, "
            "       llm_calls_made, jobs_notified, jobs_rejected, "
            "       jobs_uncertain, error "
            "FROM runs ORDER BY id DESC LIMIT 1"
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "started_at": row[1],
            "finished_at": row[2],
            "jobs_scraped": row[3],
            "jobs_new": row[4],
            "llm_calls_made": row[5],
            "jobs_notified": row[6],
            "jobs_rejected": row[7],
            "jobs_uncertain": row[8],
            "error": row[9],
        }
    finally:
        conn.close()


# --- Config/Profile file helpers (for the settings page) --------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read_config_yaml() -> str:
    """Read the current config.yaml, return as string."""
    p = _PROJECT_ROOT / "config.yaml"
    if not p.exists():
        return "# config.yaml not found\n"
    return p.read_text(encoding="utf-8")


def _read_profile_yaml() -> str:
    """Read the current profile.yaml, return as string."""
    p = _PROJECT_ROOT / "profile.yaml"
    if not p.exists():
        return "# profile.yaml not found — run `jobsearch migrate config`\n"
    return p.read_text(encoding="utf-8")


def _save_config_yaml(content: str) -> str | None:
    """Write content to config.yaml. Returns error string or None on success."""
    p = _PROJECT_ROOT / "config.yaml"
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


def _load_config_dict() -> dict[str, Any]:
    """Load config.yaml as a dict. Returns {} if missing or malformed."""
    import yaml

    p = _PROJECT_ROOT / "config.yaml"
    if not p.exists():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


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
    """Split textarea text on newlines, strip, drop empties."""
    if not text:
        return []
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s:
            out.append(s)
    return out


def _update_config_value(path: str, value: Any) -> str | None:
    """Update a single dotted-path value in config.yaml.

    `path` is a dot-separated key path (e.g. "ai.model", "search.terms").
    Intermediate dicts are auto-created. Writes back atomically (tmp + rename).
    Returns error string or None on success.
    """
    import yaml

    cfg = _load_config_dict()
    parts = path.split(".")
    cur: Any = cfg
    for key in parts[:-1]:
        if not isinstance(cur, dict):
            cur = {}
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    if not isinstance(cur, dict):
        return f"Path {path!r} collides with non-dict at {parts[-2]!r}"
    cur[parts[-1]] = value

    try:
        dumped = _dump_config_dict(cfg)
    except yaml.YAMLError as e:
        return f"Failed to serialize config: {e}"

    target = _PROJECT_ROOT / "config.yaml"
    tmp = target.with_suffix(".yaml.tmp")
    try:
        tmp.write_text(dumped, encoding="utf-8")
        tmp.replace(target)
    except OSError as e:
        return str(e)
    return None


# --- Shared HTML style + sidebar (W11 T1) ---------------------------------

_PAGE_STYLE = """\
:root {
  --bg: #0f1115;
  --panel: #161a22;
  --panel-2: #1d2230;
  --text: #e6e8ee;
  --text-dim: #9aa3b2;
  --border: #2a3142;
  --accent: #4f8cff;
  --accent-2: #6ea3ff;
  --green: #34c759;
  --red: #ff5a5f;
  --amber: #f5a524;
  --shadow: 0 2px 8px rgba(0,0,0,0.35);
  --radius: 8px;
  --sidebar-w: 220px;
  --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: var(--font);
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  min-height: 100vh;
  display: flex;
  flex-direction: row;
}
a { color: var(--accent-2); text-decoration: none; }
a:hover { text-decoration: underline; }
h1 { font-size: 1.5rem; margin: 0 0 1rem; padding-bottom: 0.5rem;
     border-bottom: 1px solid var(--border); }
h2 { font-size: 1.15rem; margin: 1.5rem 0 0.75rem; }
code, pre { font-family: var(--mono); }
pre { background: var(--panel-2); padding: 0.75rem 1rem; border-radius: var(--radius);
      overflow-x: auto; border: 1px solid var(--border); }

/* Sidebar ----------------------------------------------------------- */
aside.sidebar {
  width: var(--sidebar-w);
  min-width: var(--sidebar-w);
  height: 100vh;
  position: sticky;
  top: 0;
  background: var(--panel);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 1rem 0;
}
.sidebar .brand {
  font-weight: 700;
  font-size: 1.05rem;
  padding: 0 1.25rem 1rem;
  border-bottom: 1px solid var(--border);
  letter-spacing: 0.02em;
}
.sidebar .brand .dot {
  display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: var(--accent); margin-right: 0.5rem; vertical-align: middle;
}
.sidebar nav { display: flex; flex-direction: column; padding: 0.75rem 0; flex: 1; }
.sidebar nav a {
  display: block;
  padding: 0.55rem 1.25rem;
  color: var(--text-dim);
  border-left: 3px solid transparent;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}
.sidebar nav a:hover {
  background: var(--panel-2);
  color: var(--text);
  text-decoration: none;
}
.sidebar nav a.active {
  color: var(--text);
  background: var(--panel-2);
  border-left-color: var(--accent);
  font-weight: 600;
}
.sidebar .run-status {
  margin: 0.75rem 1.25rem;
  padding: 0.75rem;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
}
.sidebar .run-status .label {
  font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--text-dim); margin-bottom: 0.4rem;
}
.sidebar .run-status .indicator {
  display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: var(--text-dim); margin-right: 0.4rem; vertical-align: middle;
  transition: background 0.2s;
}
.sidebar .run-status.is-running .indicator { background: var(--green);
  box-shadow: 0 0 6px var(--green); }
.sidebar .run-status .btn {
  display: block; width: 100%; margin-top: 0.6rem;
  padding: 0.5rem 0.75rem; border: 1px solid var(--border);
  border-radius: var(--radius); background: var(--accent); color: white;
  font-weight: 600; cursor: pointer; font-size: 0.9rem;
  transition: background 0.15s, transform 0.05s;
}
.sidebar .run-status .btn:hover { background: var(--accent-2); }
.sidebar .run-status .btn:active { transform: scale(0.98); }
.sidebar .run-status .btn-stop { background: var(--red); }
.sidebar .run-status .btn-stop:hover { background: #ff767c; }
.sidebar .run-status .btn:focus-visible {
  outline: 2px solid var(--accent-2); outline-offset: 2px;
}
.sidebar footer {
  padding: 0.75rem 1.25rem;
  border-top: 1px solid var(--border);
  font-size: 0.8rem;
  color: var(--text-dim);
}
.sidebar footer .count { color: var(--text); font-weight: 600; }

/* Main content ------------------------------------------------------ */
main.main {
  flex: 1;
  padding: 1.5rem 2rem;
  max-width: 1200px;
  width: 100%;
}
main.main h1:first-child { margin-top: 0; }

/* Cards & badges ---------------------------------------------------- */
.cards { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0 1.5rem; }
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1rem 1.25rem;
  min-width: 150px;
  transition: border-color 0.15s, transform 0.15s;
}
.card:hover { border-color: var(--accent); }
.card h3 {
  margin: 0 0 0.4rem; font-size: 0.8rem; text-transform: uppercase;
  letter-spacing: 0.05em; color: var(--text-dim); font-weight: 600;
}
.card .value { font-size: 1.6rem; font-weight: 700; color: var(--text); }
.card .value.green { color: var(--green); }
.card .value.red { color: var(--red); }
.card .value.dim { color: var(--text-dim); }

.badge {
  display: inline-block;
  padding: 0.15rem 0.55rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  background: var(--panel-2);
  color: var(--text-dim);
  border: 1px solid var(--border);
}
.badge.green { background: rgba(52,199,89,0.12); color: var(--green); border-color: rgba(52,199,89,0.35); }
.badge.red   { background: rgba(255,90,95,0.12);  color: var(--red);   border-color: rgba(255,90,95,0.35); }
.badge.amber { background: rgba(245,165,36,0.12); color: var(--amber); border-color: rgba(245,165,36,0.35); }
.badge.blue  { background: rgba(79,140,255,0.12); color: var(--accent-2); border-color: rgba(79,140,255,0.35); }
.badge.ok    { background: rgba(52,199,89,0.12); color: var(--green); border-color: rgba(52,199,89,0.35); }
.badge.error { background: rgba(255,90,95,0.12); color: var(--red);   border-color: rgba(255,90,95,0.35); }

/* Tables ------------------------------------------------------------ */
table {
  border-collapse: collapse; width: 100%;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  font-size: 0.9rem;
}
th, td { padding: 0.6rem 0.85rem; text-align: left;
         border-bottom: 1px solid var(--border); }
th { background: var(--panel-2); font-weight: 600;
     color: var(--text-dim); text-transform: uppercase;
     font-size: 0.75rem; letter-spacing: 0.05em;
     position: sticky; top: 0; z-index: 10; }
tr:last-child td { border-bottom: none; }
tr { transition: background 0.1s; }
tbody tr:hover { background: var(--panel-2); }

/* Title truncation helper ------------------------------------------ */
.title-cell { max-width: 360px; white-space: nowrap; overflow: hidden;
              text-overflow: ellipsis; display: inline-block; vertical-align: bottom; }

/* Active-run banner ------------------------------------------------ */
.running-banner {
  background: rgba(79,140,255,0.10);
  border: 1px solid rgba(79,140,255,0.35);
  border-radius: var(--radius);
  padding: 0.85rem 1.1rem;
  margin: 0 0 1.25rem;
  display: flex; align-items: center; gap: 0.6rem;
  color: var(--accent-2);
  font-weight: 600;
}
.running-banner .dot {
  display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  background: var(--green); box-shadow: 0 0 8px var(--green);
}

/* Animations ------------------------------------------------------- */
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50%      { opacity: 0.45; }
}
.pulse { animation: pulse 2s ease-in-out infinite; }

/* Empty state ------------------------------------------------------ */
.empty-state {
  text-align: center;
  padding: 3rem 1rem;
  color: var(--text-dim);
  background: var(--panel);
  border: 1px dashed var(--border);
  border-radius: var(--radius);
  margin: 1rem 0;
}
.empty-state .icon { font-size: 2.2rem; display: block; margin-bottom: 0.5rem; }
.empty-state .hint { color: var(--text-dim); font-size: 0.9rem; margin-top: 0.5rem; }
.empty-state .hint code { background: var(--panel-2); padding: 0.1rem 0.4rem;
                          border-radius: 4px; }

/* Forms & alerts ---------------------------------------------------- */
.actions { margin: 1rem 0; display: flex; gap: 0.5rem; }
button, .btn-primary {
  background: var(--accent); color: white; border: none;
  padding: 0.55rem 1.1rem; border-radius: var(--radius);
  cursor: pointer; font-size: 0.9rem; font-weight: 600;
  transition: background 0.15s, transform 0.05s;
  font-family: var(--font);
}
button:hover, .btn-primary:hover { background: var(--accent-2); }
button:active, .btn-primary:active { transform: scale(0.98); }
button:focus-visible, .btn-primary:focus-visible {
  outline: 2px solid var(--accent-2); outline-offset: 2px;
}
button.btn-secondary { background: var(--panel-2); color: var(--text);
  border: 1px solid var(--border); }
button.btn-secondary:hover { background: var(--panel); }

input:focus-visible, textarea:focus-visible, select:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 1px;
}

.note { background: rgba(245,165,36,0.08); border: 1px solid rgba(245,165,36,0.35);
        padding: 0.6rem 1rem; border-radius: var(--radius); margin: 1rem 0; }
.good { background: rgba(52,199,89,0.08); border: 1px solid rgba(52,199,89,0.35);
        padding: 0.6rem 1rem; border-radius: var(--radius); margin: 1rem 0; }
.bad  { background: rgba(255,90,95,0.08); border: 1px solid rgba(255,90,95,0.35);
        padding: 0.6rem 1rem; border-radius: var(--radius); margin: 1rem 0; }

label { font-weight: 600; display: block; margin-top: 1rem; }
textarea { width: 100%; font-family: var(--mono); font-size: 0.85rem;
           background: var(--panel); color: var(--text);
           border: 1px solid var(--border); border-radius: var(--radius);
           padding: 0.6rem 0.8rem; }

.meta { color: var(--text-dim); font-size: 0.9rem; }
.empty { color: var(--text-dim); font-style: italic; padding: 1rem 0; }
.err { color: var(--red); }
.ok { color: var(--green); }

.verdict { border: 1px solid var(--border); border-radius: var(--radius);
           padding: 0.75rem 1rem; margin: 0.6rem 0; background: var(--panel); }
.verdict .pass { color: var(--text-dim); font-size: 0.85rem; }

/* Responsive: sidebar collapses to top bar -------------------------- */
@media (max-width: 720px) {
  body { flex-direction: column; }
  aside.sidebar {
    width: 100%; min-width: 0; height: auto; position: relative;
    border-right: none; border-bottom: 1px solid var(--border);
  }
  aside.sidebar nav { flex-direction: row; flex-wrap: wrap; padding: 0.5rem; }
  aside.sidebar nav a { border-left: none; border-bottom: 3px solid transparent;
                         padding: 0.4rem 0.75rem; }
  aside.sidebar nav a.active { border-left: none; border-bottom-color: var(--accent); }
  aside.sidebar .run-status { margin: 0.5rem; }
  aside.sidebar footer { display: none; }
  main.main { padding: 1rem; }
}
"""

_SIDEBAR_HTML = """\
<aside class="sidebar">
  <div class="brand"><span class="dot"></span>Job Search</div>
  <nav>
    <a href="/" class="{% if active_page == 'jobs' %}active{% endif %}">Jobs</a>
    <a href="/ui" class="{% if active_page == 'dashboard' %}active{% endif %}">Dashboard</a>
    <a href="/runs" class="{% if active_page == 'runs' %}active{% endif %}">Runs</a>
    <a href="/settings" class="{% if active_page == 'settings' %}active{% endif %}">Settings</a>
  </nav>
  <div class="run-status {% if is_running %}is-running{% endif %}">
    <div class="label">Pipeline</div>
    <div><span class="indicator"></span>{% if is_running %}Running{% else %}Idle{% endif %}</div>
    {% if is_running %}
    <form method="post" action="/run/stop">
      <button type="submit" class="btn btn-stop">Stop</button>
    </form>
    {% else %}
    <form method="post" action="/run">
      <button type="submit" class="btn" onclick="this.disabled=true; this.textContent='Starting...'; this.form.submit();">Run now</button>
    </form>
    {% endif %}
  </div>
  <footer>
    <span class="count">{{ jobs_total }}</span> job{{ '' if jobs_total == 1 else 's' }} in DB
  </footer>
</aside>
"""


def _render_sidebar(active_page: str, is_running: bool, jobs_total: int) -> str:
    """Render the shared sidebar HTML for inclusion in every page."""
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    tpl = env.from_string(_SIDEBAR_HTML)
    return tpl.render(
        active_page=active_page,
        is_running=is_running,
        jobs_total=jobs_total,
    )


# --- HTML templates (inlined to avoid templates/ directory for one file) ----

_INDEX_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Job Search — Active Jobs</title>
  <style>{{ page_style|safe }}</style>
</head>
<body>
  {{ sidebar|safe }}
  <main class="main">
    <h1>Active Jobs</h1>
    {% if jobs %}
    <table>
      <thead>
        <tr><th>Title</th><th>Company</th><th>Location</th><th>Status</th><th>Scraped</th></tr>
      </thead>
      <tbody>
        {% for j in jobs %}
        <tr>
          <td><a class="title-cell" href="/jobs/{{ j.id }}" title="{{ j.title or '(untitled)' }}">{{ j.title or '(untitled)' }}</a></td>
          <td>{{ j.company or '—' }}</td>
          <td>{{ j.location or '—' }}</td>
          <td><span class="badge {% if j.status == 'active' %}green{% elif j.status == 'rejected' %}red{% else %}blue{% endif %}">{{ j.status }}</span></td>
          <td>{{ format_dt(j.scraped_at) }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <div class="empty-state">
      <span class="icon" aria-hidden="true">📭</span>
      <div>No jobs yet.</div>
      <div class="hint">Hit <code>Run now</code> in the sidebar — or run <code>jobsearch run</code> from the shell.</div>
    </div>
    {% endif %}
  </main>
</body>
</html>
"""

_JOB_DETAIL_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{{ job.title or '(untitled)' }} — {{ job.company or '?' }}</title>
  <style>{{ page_style|safe }}</style>
</head>
<body>
  {{ sidebar|safe }}
  <main class="main">
    <p><a href="/">&larr; back to jobs</a></p>
    <h1>{{ job.title or '(untitled)' }}</h1>
    <p class="meta">
      <strong>{{ job.company or '?' }}</strong> — {{ job.location or '?' }}<br>
      Status: <strong>{{ job.status }}</strong>
      {% if job.gics_code %} · GICS: {{ job.gics_code }}{% endif %}
      {% if job.industry %} · {{ job.industry }}{% endif %}
      <br>
      <a href="{{ job.url }}">{{ job.url }}</a>
    </p>
    <div class="actions">
      <form method="post" action="/jobs/{{ job.id }}/replay">
        <button type="submit">Replay classification</button>
      </form>
    </div>
    {% if job.description %}
    <h2>Description</h2>
    <pre>{{ job.description }}</pre>
    {% endif %}
    <h2>Verdicts ({{ verdicts|length }})</h2>
    {% for v in verdicts %}
    <div class="verdict">
      <div class="pass">Pass {{ v.pass_number }} — {{ format_dt(v.created_at) }} — model: {{ v.model }} — prompt: {{ v.prompt_version }}</div>
      <div>fit: <strong>{{ v.fit or '—' }}</strong>{% if v.fit_confidence is not none %} ({{ "%.2f"|format(v.fit_confidence) }}){% endif %}</div>
      {% if v.gics_code %}<div>GICS: {{ v.gics_code }}{% if v.gics_confidence %} ({{ "%.2f"|format(v.gics_confidence) }}){% endif %}</div>{% endif %}
      {% if v.reasoning %}<div>{{ v.reasoning }}</div>{% endif %}
    </div>
    {% else %}
    <p class="meta">No verdicts recorded yet.</p>
    {% endfor %}
  </main>
</body>
</html>
"""

_RUNS_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Job Search — Run History</title>
  <style>{{ page_style|safe }}</style>
</head>
<body>
  {{ sidebar|safe }}
  <main class="main">
    <h1>Run History</h1>
    {% if runs %}
    <table>
      <thead>
        <tr>
          <th>#</th><th>Started</th><th>Status</th><th>Duration</th><th>Scraped</th><th>New</th>
          <th>LLM</th><th>✓</th><th>✗</th><th>?</th>
        </tr>
      </thead>
      <tbody>
        {% for r in runs %}
        <tr>
          <td>{{ r.id }}</td>
          <td>{{ format_dt(r.started_at) }}</td>
          <td>
            {% if r.error %}
              <span class="badge error" title="{{ r.error }}">error</span>
            {% elif r.finished_at %}
              <span class="badge ok">ok</span>
            {% else %}
              <span class="badge blue pulse">running</span>
            {% endif %}
          </td>
          <td>{% if r.started_at and r.finished_at %}{{ _calc_duration(r.started_at, r.finished_at) }}{% else %}—{% endif %}</td>
          <td>{{ r.jobs_scraped or 0 }}</td>
          <td>{{ r.jobs_new or 0 }}</td>
          <td>{{ r.llm_calls_made or 0 }}</td>
          <td>{{ r.jobs_notified or 0 }}</td>
          <td>{{ r.jobs_rejected or 0 }}</td>
          <td>{{ r.jobs_uncertain or 0 }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <div class="empty-state">
      <span class="icon" aria-hidden="true">📊</span>
      <div>No runs recorded yet.</div>
      <div class="hint">Hit <code>Run now</code> in the sidebar — or run <code>jobsearch run</code> from the shell.</div>
    </div>
    {% endif %}
  </main>
</body>
</html>
"""

_UI_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Job Search — Dashboard</title>
  <style>{{ page_style|safe }}</style>
</head>
<body>
  {{ sidebar|safe }}
  <main class="main">
    <h1>Dashboard</h1>
    {% if is_running %}
    <div class="running-banner">
      <span class="dot pulse"></span>
      <span>Currently running… live updates on refresh.</span>
    </div>
    {% endif %}
    <div class="cards">
      <div class="card"><h3>Last Run</h3><div class="value {% if not last_run %}dim{% endif %}">{% if last_run %}{{ format_dt(last_run.started_at) }}{% else %}—{% endif %}</div></div>
      <div class="card"><h3>Jobs Scraped</h3><div class="value">{% if last_run %}{{ last_run.jobs_scraped or 0 }}{% else %}—{% endif %}</div></div>
      <div class="card"><h3>New</h3><div class="value green">{% if last_run %}{{ last_run.jobs_new or 0 }}{% else %}—{% endif %}</div></div>
      <div class="card"><h3>LLM Calls</h3><div class="value">{% if last_run %}{{ last_run.llm_calls_made or 0 }}{% else %}—{% endif %}</div></div>
      <div class="card"><h3>Rejected</h3><div class="value red">{% if last_run %}{{ last_run.jobs_rejected or 0 }}{% else %}—{% endif %}</div></div>
      <div class="card"><h3>Uncertain</h3><div class="value red">{% if last_run %}{{ last_run.jobs_uncertain or 0 }}{% else %}—{% endif %}</div></div>
    </div>
    {% if error %}
    <div class="bad">Last run had an error: {{ error }}</div>
    {% endif %}
    {% if last_run %}
    <h2>Recent Runs</h2>
    <table>
      <thead>
        <tr><th>#</th><th>Started</th><th>Status</th><th>Duration</th><th>Scraped</th><th>New</th><th>LLM</th><th>✓</th><th>✗</th><th>?</th></tr>
      </thead>
      <tbody>
        {% for r in recent_runs %}
        <tr>
          <td>{{ r.id }}</td>
          <td>{{ format_dt(r.started_at) }}</td>
          <td>
            {% if r.error %}
              <span class="badge error" title="{{ r.error }}">error</span>
            {% elif r.finished_at %}
              <span class="badge ok">ok</span>
            {% else %}
              <span class="badge blue pulse">running</span>
            {% endif %}
          </td>
          <td>{% if r.started_at and r.finished_at %}{{ _calc_duration(r.started_at, r.finished_at) }}{% else %}—{% endif %}</td>
          <td>{{ r.jobs_scraped or 0 }}</td>
          <td>{{ r.jobs_new or 0 }}</td>
          <td>{{ r.llm_calls_made or 0 }}</td>
          <td>{{ r.jobs_notified or 0 }}</td>
          <td>{{ r.jobs_rejected or 0 }}</td>
          <td>{{ r.jobs_uncertain or 0 }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <div class="empty-state">
      <span class="icon" aria-hidden="true">📊</span>
      <div>No runs yet.</div>
      <div class="hint">Hit <code>Run now</code> in the sidebar to trigger a manual pipeline run.</div>
    </div>
    {% endif %}
  </main>
</body>
</html>
"""

_SETTINGS_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Job Search — Settings</title>
  <style>{{ page_style|safe }}</style>
</head>
<body>
  {{ sidebar|safe }}
  <main class="main">
    <h1>Settings</h1>
    {% if saved_ok %}
    <div class="good">{{ saved_ok }}</div>
    {% endif %}
    {% if saved_err %}
    <div class="bad">{{ saved_err }}</div>
    {% endif %}

    <h2>Quick settings</h2>
    <div class="note">
      <strong>Caution:</strong> Saving the quick form rewrites <code>config.yaml</code> from scratch.
      Comments will be lost. Use the raw editor below for full control.
    </div>
    <form method="post" action="/settings/quick">
      <label for="model">ai.model</label>
      <input type="text" id="model" name="model" value="{{ ai_model or '' }}">

      <label for="endpoint">ai.endpoint</label>
      <input type="text" id="endpoint" name="endpoint" value="{{ ai_endpoint or '' }}">

      <label for="terms">search.terms <span class="meta">— one per line</span></label>
      <textarea id="terms" name="terms" rows="4">{{ terms_text }}</textarea>

      <label for="locations">search.locations <span class="meta">— one per line</span></label>
      <textarea id="locations" name="locations" rows="3">{{ locations_text }}</textarea>

      <label for="hours_old">search.hours_old</label>
      <input type="number" id="hours_old" name="hours_old" min="1" step="1" value="{{ hours_old or '' }}">

      <label for="results_per_term">search.results_per_term</label>
      <input type="number" id="results_per_term" name="results_per_term" min="1" step="1" value="{{ results_per_term or '' }}">

      <label for="is_remote"><input type="checkbox" id="is_remote" name="is_remote" {% if is_remote %}checked{% endif %}> search.is_remote (include remote jobs)</label>

      <label for="confidence_threshold">classification.confidence_threshold</label>
      <input type="number" id="confidence_threshold" name="confidence_threshold" min="0" max="1" step="0.05" value="{{ confidence_threshold if confidence_threshold is not none else '' }}">

      <label for="description_max_chars">classification.description_max_chars</label>
      <input type="number" id="description_max_chars" name="description_max_chars" min="100" step="50" value="{{ description_max_chars or '' }}">

      <label for="reject_words">reject_words <span class="meta">— one per line</span></label>
      <textarea id="reject_words" name="reject_words" rows="3">{{ reject_words_text }}</textarea>

      <label for="desired_gics">desired_gics <span class="meta">— one per line</span></label>
      <textarea id="desired_gics" name="desired_gics" rows="3">{{ desired_gics_text }}</textarea>

      <label for="retention_days">database.retention_days</label>
      <input type="number" id="retention_days" name="retention_days" min="1" step="1" value="{{ retention_days or '' }}">

      <button type="submit">Save quick settings</button>
    </form>

    <h2>Raw editor</h2>
    <div class="note">
      <strong>Note:</strong> The DB schema is auto-migrated on every <code>jobsearch serve</code> startup. Config migration is a one-shot: run <code>jobsearch migrate config</code>.
    </div>

    <form method="post" action="/settings/save">
      <input type="hidden" name="section" value="profile">
      <label for="profile">profile.yaml <span class="meta">— your job-search preferences (editable)</span></label>
      <textarea id="profile" name="content" rows="20">{{ profile_content }}</textarea>
      <button type="submit">Save profile.yaml</button>
    </form>

    <form method="post" action="/settings/save">
      <input type="hidden" name="section" value="config">
      <label for="config">config.yaml <span class="meta">— scrape/classify/notify pipeline config (editable)</span></label>
      <textarea id="config" name="content" rows="20">{{ config_content }}</textarea>
      <button type="submit">Save config.yaml</button>
    </form>
  </main>
</body>
</html>
"""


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


def _query_jobs_total(db_path: str) -> int:
    """Return the total number of rows in the jobs table."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.execute("SELECT COUNT(*) FROM jobs")
        row = cur.fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def _settings_quick_kwargs() -> dict[str, Any]:
    """Read config.yaml and return kwargs for `_render_settings()`.

    Used by both the GET /settings route and the POST /settings/quick error
    re-render path so the quick form is always populated with current values.
    """
    cfg = _load_config_dict()
    ai = cfg.get("ai", {}) if isinstance(cfg.get("ai"), dict) else {}
    search = cfg.get("search", {}) if isinstance(cfg.get("search"), dict) else {}
    classification = (
        cfg.get("classification", {}) if isinstance(cfg.get("classification"), dict) else {}
    )
    database = cfg.get("database", {}) if isinstance(cfg.get("database"), dict) else {}
    return dict(
        ai_model=str(ai.get("model", "") or ""),
        ai_endpoint=str(ai.get("endpoint", "") or ""),
        terms_text=_format_list_field(search.get("terms")),
        locations_text=_format_list_field(search.get("locations")),
        hours_old=int(search.get("hours_old", 0) or 0),
        results_per_term=int(search.get("results_per_term", 0) or 0),
        is_remote=bool(search.get("is_remote", False)),
        confidence_threshold=(
            float(classification["confidence_threshold"])
            if "confidence_threshold" in classification
            else None
        ),
        description_max_chars=int(classification.get("description_max_chars", 0) or 0),
        reject_words_text=_format_list_field(cfg.get("reject_words")),
        desired_gics_text=_format_list_field(cfg.get("desired_gics")),
        retention_days=int(database.get("retention_days", 0) or 0),
    )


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


def _render_index(
    jobs: list[dict],
    *,
    active_page: str = "jobs",
    is_running: bool = False,
    jobs_total: int = 0,
) -> HTMLResponse:
    """Render the index page using the inlined template."""
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    tpl = env.from_string(_INDEX_HTML)
    html = tpl.render(
        jobs=jobs,
        format_dt=_format_datetime,
        page_style=_PAGE_STYLE,
        sidebar=_render_sidebar(active_page, is_running, jobs_total),
    )
    return HTMLResponse(html)


def _render_job_detail(
    job: dict,
    verdicts: list[dict],
    *,
    active_page: str = "jobs",
    is_running: bool = False,
    jobs_total: int = 0,
) -> HTMLResponse:
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    tpl = env.from_string(_JOB_DETAIL_HTML)
    html = tpl.render(
        job=job,
        verdicts=verdicts,
        format_dt=_format_datetime,
        page_style=_PAGE_STYLE,
        sidebar=_render_sidebar(active_page, is_running, jobs_total),
    )
    return HTMLResponse(html)


def _render_runs(
    runs: list[dict],
    *,
    active_page: str = "runs",
    is_running: bool = False,
    jobs_total: int = 0,
) -> HTMLResponse:
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    tpl = env.from_string(_RUNS_HTML)
    html = tpl.render(
        runs=runs,
        format_dt=_format_datetime,
        _calc_duration=_calc_duration,
        page_style=_PAGE_STYLE,
        sidebar=_render_sidebar(active_page, is_running, jobs_total),
    )
    return HTMLResponse(html)


def _render_dashboard(
    last_run: dict | None,
    recent_runs: list[dict],
    *,
    active_page: str = "dashboard",
    is_running: bool = False,
    jobs_total: int = 0,
) -> HTMLResponse:
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    tpl = env.from_string(_UI_HTML)
    html = tpl.render(
        last_run=last_run,
        recent_runs=recent_runs,
        format_dt=_format_datetime,
        _calc_duration=_calc_duration,
        error=last_run.get("error") if last_run else None,
        is_running=is_running,
        page_style=_PAGE_STYLE,
        sidebar=_render_sidebar(active_page, is_running, jobs_total),
    )
    return HTMLResponse(html)


def _render_settings(
    *,
    config_content: str,
    profile_content: str,
    saved_ok: str | None = None,
    saved_err: str | None = None,
    active_page: str = "settings",
    is_running: bool = False,
    jobs_total: int = 0,
    ai_model: str = "",
    ai_endpoint: str = "",
    terms_text: str = "",
    locations_text: str = "",
    hours_old: int = 0,
    results_per_term: int = 0,
    is_remote: bool = False,
    confidence_threshold: float | None = None,
    description_max_chars: int = 0,
    reject_words_text: str = "",
    desired_gics_text: str = "",
    retention_days: int = 0,
) -> HTMLResponse:
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    tpl = env.from_string(_SETTINGS_HTML)
    html = tpl.render(
        config_content=config_content,
        profile_content=profile_content,
        saved_ok=saved_ok,
        saved_err=saved_err,
        page_style=_PAGE_STYLE,
        sidebar=_render_sidebar(active_page, is_running, jobs_total),
        ai_model=ai_model,
        ai_endpoint=ai_endpoint,
        terms_text=terms_text,
        locations_text=locations_text,
        hours_old=hours_old,
        results_per_term=results_per_term,
        is_remote=is_remote,
        confidence_threshold=confidence_threshold,
        description_max_chars=description_max_chars,
        reject_words_text=reject_words_text,
        desired_gics_text=desired_gics_text,
        retention_days=retention_days,
    )
    return HTMLResponse(html)


# --- App factory ----------------------------------------------------------


def create_app(db_path: str | None = None) -> FastAPI:
    """Create the FastAPI app for the browse/replay daemon.

    `db_path` defaults to data/jobs.db. Tests pass a tmp_path.
    """
    resolved_db = db_path or _DEFAULT_DB_PATH

    app = FastAPI(
        title="Job Search — Browse & Replay",
        description="Minimal web UI for browsing jobs and replaying classifications.",
    )

    # Stash the db_path on the app so handlers can read it.
    app.state.db_path = resolved_db

    # Ensure the schema exists (creates DB file on first run).
    # Don't fail if the DB doesn't exist yet — handlers will return empty.
    try:
        setup_database(resolved_db)
    except Exception as e:
        logger.warning(f"serve: setup_database failed: {e}")

    # --- HTML routes ---

    # W11 T3: state for the in-flight manual pipeline run.
    app.state.run_process = None
    app.state.run_started_at = None

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        db = request.app.state.db_path
        jobs = _query_jobs(db, status="active", limit=100)
        return _render_index(
            jobs,
            active_page="jobs",
            is_running=_is_run_alive(request),
            jobs_total=_query_jobs_total(db),
        )

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs_list(request: Request, status: str | None = None) -> HTMLResponse:
        db = request.app.state.db_path
        jobs = _query_jobs(db, status=status, limit=100)
        return _render_index(
            jobs,
            active_page="jobs",
            is_running=_is_run_alive(request),
            jobs_total=_query_jobs_total(db),
        )

    @app.get("/jobs/{job_id_str}", response_class=HTMLResponse)
    def job_detail(request: Request, job_id_str: str) -> HTMLResponse:
        db = request.app.state.db_path
        job = _query_job(db, job_id_str)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        verdicts = _query_verdicts_for_job(db, job_id_str)
        return _render_job_detail(
            job,
            verdicts,
            active_page="jobs",
            is_running=_is_run_alive(request),
            jobs_total=_query_jobs_total(db),
        )

    @app.post("/jobs/{job_id_str}/replay")
    def replay(request: Request, job_id_str: str) -> JSONResponse:
        """Trigger re-classification. W8 stub: just verify the job exists."""
        job = _query_job(request.app.state.db_path, job_id_str)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        # Full replay implementation lives in a later wave. For now we
        # acknowledge the request with 202 Accepted.
        return JSONResponse(
            {"status": "accepted", "job_id": job_id_str, "note": "replay WIP — full impl in a later wave"},
            status_code=202,
        )

    # --- HTML routes: runs, dashboard, settings ---

    @app.get("/runs", response_class=HTMLResponse)
    def html_runs(request: Request) -> HTMLResponse:
        db = request.app.state.db_path
        runs = _query_runs(db, limit=50)
        return _render_runs(
            runs,
            active_page="runs",
            is_running=_is_run_alive(request),
            jobs_total=_query_jobs_total(db),
        )

    @app.get("/ui", response_class=HTMLResponse)
    def html_ui(request: Request) -> HTMLResponse:
        db = request.app.state.db_path
        last = _query_last_run(db)
        recent = _query_runs(db, limit=10)
        return _render_dashboard(
            last,
            recent,
            active_page="dashboard",
            is_running=_is_run_alive(request),
            jobs_total=_query_jobs_total(db),
        )

    @app.get("/settings", response_class=HTMLResponse)
    def html_settings(request: Request, saved: str | None = None) -> HTMLResponse:
        db = request.app.state.db_path
        flash_ok = "Quick settings saved." if saved == "1" else None
        return _render_settings(
            config_content=_read_config_yaml(),
            profile_content=_read_profile_yaml(),
            saved_ok=flash_ok,
            active_page="settings",
            is_running=_is_run_alive(request),
            jobs_total=_query_jobs_total(db),
            **_settings_quick_kwargs(),
        )

    @app.post("/settings/save", response_class=HTMLResponse)
    async def settings_save(request: Request) -> HTMLResponse:
        """Save config.yaml or profile.yaml from a form POST."""
        db = request.app.state.db_path

        def _render(saved_ok: str | None = None, saved_err: str | None = None) -> HTMLResponse:
            return _render_settings(
                config_content=_read_config_yaml(),
                profile_content=_read_profile_yaml(),
                saved_ok=saved_ok,
                saved_err=saved_err,
                active_page="settings",
                is_running=_is_run_alive(request),
                jobs_total=_query_jobs_total(db),
                **_settings_quick_kwargs(),
            )

        try:
            form = await request.form()
        except Exception:
            return _render(saved_err="Could not parse form submission. (Is python-multipart installed?)")

        section = form.get("section")
        content = form.get("content", "")

        if section == "config":
            err = _save_config_yaml(content)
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
    async def settings_quick(request: Request) -> HTMLResponse:
        """Save the quick-settings form back to config.yaml.

        Each field is applied via `_update_config_value`. On success we
        redirect to `/settings` with a `saved=1` query param that the page
        can use to show a green flash.
        """
        db = request.app.state.db_path

        def _render(saved_ok: str | None = None, saved_err: str | None = None) -> HTMLResponse:
            return _render_settings(
                config_content=_read_config_yaml(),
                profile_content=_read_profile_yaml(),
                saved_ok=saved_ok,
                saved_err=saved_err,
                active_page="settings",
                is_running=_is_run_alive(request),
                jobs_total=_query_jobs_total(db),
                **_settings_quick_kwargs(),
            )

        try:
            form = await request.form()
        except Exception:
            return _render(saved_err="Could not parse form submission. (Is python-multipart installed?)")

        def _str(name: str) -> str:
            v = form.get(name)
            return str(v).strip() if v is not None else ""

        try:
            # ai.*
            if (err := _update_config_value("ai.model", _str("model"))):
                return _render(saved_err=f"ai.model: {err}")
            if (err := _update_config_value("ai.endpoint", _str("endpoint"))):
                return _render(saved_err=f"ai.endpoint: {err}")

            # search.* — booleans, ints, and lists
            if (err := _update_config_value("search.terms", _parse_list_field(_str("terms")))):
                return _render(saved_err=f"search.terms: {err}")
            if (err := _update_config_value("search.locations", _parse_list_field(_str("locations")))):
                return _render(saved_err=f"search.locations: {err}")
            try:
                hours_old_val = int(_str("hours_old") or 0)
            except ValueError:
                return _render(saved_err="search.hours_old must be an integer")
            if (err := _update_config_value("search.hours_old", hours_old_val)):
                return _render(saved_err=f"search.hours_old: {err}")
            try:
                rpt_val = int(_str("results_per_term") or 0)
            except ValueError:
                return _render(saved_err="search.results_per_term must be an integer")
            if (err := _update_config_value("search.results_per_term", rpt_val)):
                return _render(saved_err=f"search.results_per_term: {err}")
            if (err := _update_config_value("search.is_remote", "is_remote" in form)):
                return _render(saved_err=f"search.is_remote: {err}")

            # classification.*
            conf_text = _str("confidence_threshold")
            if conf_text:
                try:
                    conf_val: float | None = float(conf_text)
                except ValueError:
                    return _render(saved_err="classification.confidence_threshold must be a number")
                if (err := _update_config_value("classification.confidence_threshold", conf_val)):
                    return _render(saved_err=f"classification.confidence_threshold: {err}")
            try:
                dmc_val = int(_str("description_max_chars") or 0)
            except ValueError:
                return _render(saved_err="classification.description_max_chars must be an integer")
            if (err := _update_config_value("classification.description_max_chars", dmc_val)):
                return _render(saved_err=f"classification.description_max_chars: {err}")

            # top-level lists
            if (err := _update_config_value("reject_words", _parse_list_field(_str("reject_words")))):
                return _render(saved_err=f"reject_words: {err}")
            if (err := _update_config_value("desired_gics", _parse_list_field(_str("desired_gics")))):
                return _render(saved_err=f"desired_gics: {err}")

            # database.retention_days
            try:
                ret_val = int(_str("retention_days") or 0)
            except ValueError:
                return _render(saved_err="database.retention_days must be an integer")
            if (err := _update_config_value("database.retention_days", ret_val)):
                return _render(saved_err=f"database.retention_days: {err}")
        except Exception as e:  # pragma: no cover — defensive
            return _render(saved_err=f"Unexpected error: {e}")

        return RedirectResponse(url="/settings?saved=1", status_code=303)

    # --- Manual run / stop (W11 T3) ---

    @app.post("/run", response_model=None)
    def manual_run(request: Request):
        """Spawn a manual `jobsearch run` subprocess.

        Returns 303 redirect to /ui on success, or 409 if a run is already
        in flight. The process runs detached (start_new_session=True) so
        /run/stop can terminate the whole process group via killpg.
        """
        if _is_run_alive(request):
            return JSONResponse(
                {"error": "Pipeline already running"},
                status_code=409,
            )
        try:
            proc = subprocess.Popen(
                ["uv", "run", "job-search", "run"],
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
        request.app.state.run_process = None
        request.app.state.run_started_at = None
        return RedirectResponse(url="/ui", status_code=303)

    # --- JSON API routes ---

    @app.get("/api/jobs")
    def api_jobs(request: Request, status: str | None = None) -> JSONResponse:
        jobs = _query_jobs(request.app.state.db_path, status=status, limit=200)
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
                "last_run": last,
                "consecutive_failures": consecutive,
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
