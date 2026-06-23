"""v2 FastAPI browse/replay daemon.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#9

A minimal FastAPI app that serves a custom web UI for browsing and
replaying jobs. Always-on background daemon at 127.0.0.1:8080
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

import logging
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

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


# --- HTML template (inlined to avoid templates/ directory for one file) ----

_INDEX_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Job Search — Index</title>
  <style>
    body { font-family: sans-serif; margin: 2em; }
    h1 { border-bottom: 1px solid #ccc; }
    table { border-collapse: collapse; width: 100%; }
    th, td { padding: 0.5em; text-align: left; border-bottom: 1px solid #eee; }
    th { background: #f5f5f5; }
    .empty { color: #888; font-style: italic; }
    a { color: #06c; text-decoration: none; }
    a:hover { text-decoration: underline; }
    .nav { margin-bottom: 1em; }
    .nav a { margin-right: 1em; }
  </style>
</head>
<body>
  <h1>Job Search — Active Jobs</h1>
  <div class="nav">
    <a href="/">All</a>
    <a href="/jobs?status=active">Active</a>
    <a href="/jobs?status=rejected">Rejected</a>
    <a href="/api/jobs">JSON</a>
    <a href="/api/runs">Runs</a>
    <a href="/status">Status</a>
  </div>
  {% if jobs %}
  <table>
    <tr><th>Title</th><th>Company</th><th>Location</th><th>Status</th><th>Scraped</th></tr>
    {% for j in jobs %}
    <tr>
      <td><a href="/jobs/{{ j.id }}">{{ j.title or '(untitled)' }}</a></td>
      <td>{{ j.company or '—' }}</td>
      <td>{{ j.location or '—' }}</td>
      <td>{{ j.status }}</td>
      <td>{{ j.scraped_at or '—' }}</td>
    </tr>
    {% endfor %}
  </table>
  {% else %}
  <p class="empty">no jobs yet — run <code>jobsearch run</code> to populate the DB.</p>
  {% endif %}
</body>
</html>
"""

_JOB_DETAIL_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{{ job.title or '(untitled)' }} — {{ job.company or '?' }}</title>
  <style>
    body { font-family: sans-serif; margin: 2em; }
    h1 { border-bottom: 1px solid #ccc; }
    h2 { margin-top: 1.5em; border-bottom: 1px dotted #ccc; }
    .meta { color: #555; }
    .actions { margin: 1em 0; }
    .actions form { display: inline; }
    .actions button {
      background: #06c; color: white; border: none; padding: 0.5em 1em;
      border-radius: 3px; cursor: pointer;
    }
    .actions button:hover { background: #048; }
    .verdict { border: 1px solid #ddd; padding: 0.5em; margin: 0.5em 0; }
    .verdict .pass { color: #888; font-size: 0.9em; }
    pre { background: #f5f5f5; padding: 0.5em; overflow-x: auto; }
  </style>
</head>
<body>
  <p><a href="/">&larr; back to index</a></p>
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
    <div class="pass">Pass {{ v.pass_number }} — {{ v.created_at }} — model: {{ v.model }} — prompt: {{ v.prompt_version }}</div>
    <div>fit: <strong>{{ v.fit or '—' }}</strong>{% if v.fit_confidence is not none %} ({{ "%.2f"|format(v.fit_confidence) }}){% endif %}</div>
    {% if v.gics_code %}<div>GICS: {{ v.gics_code }}{% if v.gics_confidence %} ({{ "%.2f"|format(v.gics_confidence) }}){% endif %}</div>{% endif %}
    {% if v.reasoning %}<div>{{ v.reasoning }}</div>{% endif %}
  </div>
  {% else %}
  <p class="meta">No verdicts recorded yet.</p>
  {% endfor %}
</body>
</html>
"""


def _render_index(jobs: list[dict]) -> HTMLResponse:
    """Render the index page using the inlined template."""
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    # Compile the template once.
    tpl = env.from_string(_INDEX_HTML)
    html = tpl.render(jobs=jobs)
    return HTMLResponse(html)


def _render_job_detail(job: dict, verdicts: list[dict]) -> HTMLResponse:
    from jinja2 import BaseLoader, Environment

    env = Environment(loader=BaseLoader())
    tpl = env.from_string(_JOB_DETAIL_HTML)
    html = tpl.render(job=job, verdicts=verdicts)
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

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        jobs = _query_jobs(request.app.state.db_path, status="active", limit=100)
        return _render_index(jobs)

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs_list(request: Request, status: str | None = None) -> HTMLResponse:
        jobs = _query_jobs(request.app.state.db_path, status=status, limit=100)
        return _render_index(jobs)

    @app.get("/jobs/{job_id_str}", response_class=HTMLResponse)
    def job_detail(request: Request, job_id_str: str) -> HTMLResponse:
        job = _query_job(request.app.state.db_path, job_id_str)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        verdicts = _query_verdicts_for_job(request.app.state.db_path, job_id_str)
        return _render_job_detail(job, verdicts)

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


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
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
