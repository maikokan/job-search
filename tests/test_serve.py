"""Tests for v2 FastAPI browse/replay daemon.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#9

Endpoints:
  GET  /                  HTML index of active jobs
  GET  /jobs              HTML list (filterable via ?status=)
  GET  /jobs/{id}         Job detail with all verdicts + replay button
  POST /jobs/{id}/replay  Trigger re-classification (stub for W8, full impl later)
  GET  /api/jobs          JSON list of jobs
  GET  /api/runs          JSON list of runs
  GET  /status            Resolved config + last run summary (JSON)

All endpoints are localhost-only (no auth) per Q&A decision.
"""
import json

from fastapi.testclient import TestClient

from src.db import setup_database, store_job
from src.serve import create_app


def _seed_db(db_path: str) -> None:
    """Create the schema and insert a few sample jobs."""
    conn = setup_database(db_path)
    store_job(conn, {
        "title": "Summer Analyst",
        "company": "Goldman Sachs",
        "location": "Hong Kong",
        "url": "http://example.com/gs",
        "scraped_at": "2024-06-01T00:00:00",
    })
    store_job(conn, {
        "title": "Video Content Creator",
        "company": "Crypto Co",
        "location": "Hong Kong",
        "url": "http://example.com/crypto",
        "scraped_at": "2024-06-02T00:00:00",
    })
    conn.close()


# --- create_app + TestClient lifecycle ------------------------------------


def test_create_app_returns_fastapi_instance():
    """create_app() returns a FastAPI app."""
    from fastapi import FastAPI
    app = create_app(db_path="/tmp/whatever.db")
    assert isinstance(app, FastAPI)


def test_test_client_can_make_requests(tmp_path):
    """The TestClient can hit endpoints in-process."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200


# --- GET / (HTML index) --------------------------------------------------


def test_index_returns_html_with_active_jobs(tmp_path):
    """GET / returns HTML listing active jobs."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    # Job titles should appear in the HTML
    assert "Summer Analyst" in body
    assert "Video Content Creator" in body


def test_index_handles_empty_db(tmp_path):
    """GET / on an empty DB returns 200 with an empty-state message."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    # Some hint that there are no jobs (flexible match)
    assert "no jobs" in resp.text.lower() or "0" in resp.text


# --- GET /jobs?status=... -----------------------------------------------


def test_jobs_list_filtered_by_status_active(tmp_path):
    """GET /jobs?status=active returns only active jobs."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/jobs?status=active")
    assert resp.status_code == 200
    assert "Summer Analyst" in resp.text


def test_jobs_list_filtered_by_status_rejected(tmp_path):
    """GET /jobs?status=rejected returns only rejected jobs (empty here)."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/jobs?status=rejected")
    assert resp.status_code == 200
    # No rejected jobs in our seed
    assert "Summer Analyst" not in resp.text


# --- GET /jobs/{id} (job detail) ----------------------------------------


def test_job_detail_returns_html_with_verdicts(tmp_path):
    """GET /jobs/{id} returns HTML with job details and verdict section."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    from src.db import job_id
    conn = setup_database(db_path)
    jid = job_id("http://example.com/gs")
    conn.close()

    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get(f"/jobs/{jid}")
    assert resp.status_code == 200
    body = resp.text
    assert "Summer Analyst" in body
    assert "Goldman Sachs" in body
    # Replay button/link should be present
    assert "replay" in body.lower()


def test_job_detail_404_for_unknown_id(tmp_path):
    """GET /jobs/{id} for an unknown id returns 404."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/jobs/nonexistent_id_xxxxxxxx")
    assert resp.status_code == 404


# --- POST /jobs/{id}/replay --------------------------------------------


def test_replay_endpoint_returns_202_or_redirect(tmp_path):
    """POST /jobs/{id}/replay triggers a replay (stub returns 202 Accepted for now)."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    from src.db import job_id
    jid = job_id("http://example.com/gs")

    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.post(f"/jobs/{jid}/replay")
    # Accept either 202 (Accepted) or 303 (redirect back to detail) or 200.
    assert resp.status_code in (200, 202, 303)


def test_replay_endpoint_404_for_unknown_id(tmp_path):
    """POST /jobs/{unknown}/replay returns 404."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.post("/jobs/nonexistent_id_xxxxxxxx/replay")
    assert resp.status_code == 404


# --- GET /api/jobs (JSON) -----------------------------------------------


def test_api_jobs_returns_json_list(tmp_path):
    """GET /api/jobs returns a JSON list of jobs."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/api/jobs")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 2
    # Each job should have at least id, title, company, status
    for j in data:
        assert "id" in j
        assert "title" in j
        assert "company" in j
        assert "status" in j


def test_api_jobs_filter_by_status(tmp_path):
    """GET /api/jobs?status=rejected returns only rejected jobs."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    # Mark one as rejected
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE jobs SET status='rejected' WHERE company='Crypto Co'")
    conn.commit()
    conn.close()

    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/api/jobs?status=rejected")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["company"] == "Crypto Co"


# --- GET /api/runs (JSON) -----------------------------------------------


def test_api_runs_returns_json_list(tmp_path):
    """GET /api/runs returns a JSON list (empty when no runs)."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/api/runs")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)


# --- GET /status ---------------------------------------------------------


def test_status_returns_json_with_config_and_last_run(tmp_path):
    """GET /status returns JSON with config + last_run."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "db_path" in data
    assert "last_run" in data  # may be null


# --- server lifecycle ----------------------------------------------------


def test_serve_module_exposes_create_app_and_main():
    """src/serve exposes create_app() and a run_server() entrypoint."""
    import src.serve as serve_mod
    assert callable(serve_mod.create_app)
    assert callable(serve_mod.run_server)


def test_run_server_accepts_host_and_port_kwargs():
    """run_server(host, port) is the daemon entrypoint (called by cmd_serve)."""
    # We don't actually start the server here (would block), just verify the
    # function exists and is callable with the expected signature.
    import inspect
    import src.serve as serve_mod
    sig = inspect.signature(serve_mod.run_server)
    params = list(sig.parameters.keys())
    # Should accept host and port
    assert "host" in params
    assert "port" in params
