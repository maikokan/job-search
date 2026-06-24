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

from pathlib import Path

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


# --- W11 T6: sidebar presence + active-state -----------------------------


def test_sidebar_present_on_index_page(tmp_path):
    """GET / renders the shared sidebar."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/")
    assert resp.status_code == 200
    assert "<aside class=\"sidebar\">" in resp.text


def test_sidebar_present_on_dashboard(tmp_path):
    """GET /ui renders the shared sidebar."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/ui")
    assert resp.status_code == 200
    assert "<aside class=\"sidebar\">" in resp.text


def test_sidebar_present_on_runs(tmp_path):
    """GET /runs renders the shared sidebar."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/runs")
    assert resp.status_code == 200
    assert "<aside class=\"sidebar\">" in resp.text


def test_sidebar_present_on_settings(tmp_path):
    """GET /settings renders the shared sidebar."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/settings")
    assert resp.status_code == 200
    assert "<aside class=\"sidebar\">" in resp.text


def test_sidebar_marks_jobs_as_active_on_index(tmp_path):
    """GET / marks the Jobs nav link as active."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/")
    assert resp.status_code == 200
    assert 'href="/" class="active"' in resp.text


def test_sidebar_marks_dashboard_as_active_on_ui(tmp_path):
    """GET /ui marks the Dashboard nav link as active."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/ui")
    assert resp.status_code == 200
    assert 'href="/ui" class="active"' in resp.text


def test_sidebar_marks_runs_as_active_on_runs_page(tmp_path):
    """GET /runs marks the Runs nav link as active."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/runs")
    assert resp.status_code == 200
    assert 'href="/runs" class="active"' in resp.text


def test_sidebar_marks_settings_as_active_on_settings_page(tmp_path):
    """GET /settings marks the Settings nav link as active."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/settings")
    assert resp.status_code == 200
    assert 'href="/settings" class="active"' in resp.text


# --- W11 T6: Run now / Stop button rendering -----------------------------


def test_sidebar_shows_run_now_button_when_idle(tmp_path):
    """When no run is in flight, sidebar shows 'Run now', not 'Stop'."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Run now" in resp.text
    # Stop button must NOT appear
    assert ">Stop<" not in resp.text
    # Run now form should POST to /run
    assert 'action="/run"' in resp.text


def test_sidebar_shows_stop_button_when_running(tmp_path):
    """When app.state.run_process is alive, sidebar shows 'Stop', not 'Run now'."""
    import subprocess

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)

    # Spawn a real long-lived subprocess so poll() returns None
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    app.state.run_process = proc
    try:
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        assert ">Stop<" in resp.text
        # Stop form should POST to /run/stop
        assert 'action="/run/stop"' in resp.text
        # Run now button (as a <button>) must NOT appear — use the
        # distinct form action marker to avoid matching the empty-state hint.
        assert 'action="/run"' not in resp.text
    finally:
        # Clean up the live process if it wasn't stopped via the API
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)


# --- W11 T6: POST /run + POST /run/stop ----------------------------------


def test_post_run_spawns_subprocess(tmp_path):
    """POST /run starts a subprocess and stores the handle in app.state."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.post("/run", follow_redirects=False)
    # 303 redirect to /ui on success
    assert resp.status_code == 303
    assert resp.headers.get("location") == "/ui"
    # Process handle should now be set
    assert app.state.run_process is not None
    assert app.state.run_process.poll() is None  # still alive
    # Cleanup
    proc = app.state.run_process
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
        proc.wait(timeout=2)


def test_post_run_returns_409_when_already_running(tmp_path):
    """POST /run returns 409 when a run is already alive."""
    import subprocess

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)

    # Pre-set a real alive process
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    app.state.run_process = proc
    try:
        client = TestClient(app)
        resp = client.post("/run")
        assert resp.status_code == 409
        # Body should mention conflict
        assert "already" in resp.text.lower()
        # The pre-existing process must NOT be replaced
        assert app.state.run_process is proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait(timeout=2)


def test_post_run_stop_terminates_process(tmp_path):
    """POST /run/stop terminates the running process and clears state."""
    import subprocess

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)

    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    app.state.run_process = proc
    try:
        client = TestClient(app)
        resp = client.post("/run/stop", follow_redirects=False)
        assert resp.status_code == 303
        assert resp.headers.get("location") == "/ui"
        # State should be cleared
        assert app.state.run_process is None
        assert app.state.run_started_at is None
        # Process should be terminated
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait(timeout=2)


# --- W11 T6: Quick-settings form (T4) ------------------------------------


def test_quick_settings_form_renders_all_fields(tmp_path):
    """GET /settings renders the 12-field quick-settings form."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/settings")
    assert resp.status_code == 200
    expected = {
        "model", "endpoint", "terms", "locations", "hours_old",
        "results_per_term", "is_remote", "confidence_threshold",
        "description_max_chars", "reject_words", "desired_gics",
        "retention_days",
    }
    body = resp.text
    for name in expected:
        assert f'name="{name}"' in body, f"missing field: {name}"
    # Form should POST to /settings/quick
    assert 'action="/settings/quick"' in body


def test_post_quick_settings_updates_config_yaml(tmp_path):
    """POST /settings/quick updates hours_old in config.yaml."""
    import shutil

    # Backup the real config.yaml so we don't clobber user state
    real_config = Path("/opt/job-search/config.yaml")
    backup_path = Path("/tmp/config.yaml.test_backup")
    had_real = real_config.exists()
    if had_real:
        shutil.copy(real_config, backup_path)

    try:
        db_path = str(tmp_path / "jobs.db")
        setup_database(db_path)
        # Use a tmp config.yaml in a sandboxed project root
        sandbox = tmp_path / "proj"
        sandbox.mkdir()
        sandbox_config = sandbox / "config.yaml"
        sandbox_config.write_text("test: hello\n")

        app = create_app(db_path=db_path)
        # Override _PROJECT_ROOT for this test by patching the helper
        from src import serve as serve_mod

        original_root = serve_mod._PROJECT_ROOT
        serve_mod._PROJECT_ROOT = sandbox
        try:
            client = TestClient(app)
            resp = client.post(
                "/settings/quick",
                data={
                    "model": "openai/gpt-4.1-nano",
                    "endpoint": "http://localhost:20128/v1",
                    "terms": "intern\nanalyst",
                    "locations": "Hong Kong",
                    "hours_old": "24",
                    "results_per_term": "100",
                    "is_remote": "on",
                    "confidence_threshold": "0.4",
                    "description_max_chars": "1500",
                    "reject_words": "Senior\nLead",
                    "desired_gics": "4020",
                    "retention_days": "365",
                },
                follow_redirects=False,
            )
            assert resp.status_code == 303
            assert resp.headers.get("location", "").startswith("/settings")
            # Read back the file
            import yaml as _yaml
            saved = _yaml.safe_load(sandbox_config.read_text(encoding="utf-8"))
            assert saved["search"]["hours_old"] == 24
            assert saved["search"]["is_remote"] is True
            assert saved["search"]["terms"] == ["intern", "analyst"]
            assert saved["ai"]["model"] == "openai/gpt-4.1-nano"
            assert saved["database"]["retention_days"] == 365
        finally:
            serve_mod._PROJECT_ROOT = original_root
    finally:
        # Restore real config.yaml
        if had_real:
            shutil.copy(backup_path, real_config)
            backup_path.unlink(missing_ok=True)


# --- W11 T6: pretty date formatting (T1+T2 _format_datetime) -------------


def test_dates_rendered_pretty(tmp_path):
    """Job rows with full ISO timestamps render as YYYY-MM-DD HH:MM, no T."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.text
    # The seed function uses scraped_at="2024-06-01T00:00:00" and "2024-06-02T00:00:00"
    # _format_datetime should turn these into "2024-06-01 00:00" and "2024-06-02 00:00"
    assert "2024-06-01 00:00" in body
    assert "2024-06-02 00:00" in body
    # The raw "T" separator should NOT appear in the scraped_at cell.
    # (Other places might still contain a T — we just check it's absent
    # right next to the time.)
    assert "2024-06-01T00:00:00" not in body
    assert "2024-06-02T00:00:00" not in body


# --- W11 T6: dashboard running indicator (T5) ----------------------------


def test_dashboard_shows_running_indicator_when_alive(tmp_path):
    """When app.state.run_process is alive, /ui shows the running banner."""
    import subprocess

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)

    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    app.state.run_process = proc
    try:
        client = TestClient(app)
        resp = client.get("/ui")
        assert resp.status_code == 200
        assert "Currently running" in resp.text
        # Banner has the pulsing dot
        assert "pulse" in resp.text
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait(timeout=2)


# --- GICS column-browser data builder -----------------------------------


def test_build_gics_tree_json_shape():
    """Tree builder must return the 4-level JSON shape used by the JS
    column browser: sector → group → industry → sub-industry.
    """
    import json

    from src.serve import _build_gics_tree_json

    tree = json.loads(_build_gics_tree_json())

    # 11 sectors per GICS
    assert len(tree) == 11
    sector = tree[0]
    assert set(sector.keys()) == {"c", "n", "g"}
    assert sector["c"] == "10"
    assert sector["n"] == "Energy"

    # Drill into first sub-industry
    sub = sector["g"][0]["i"][0]["s"][0]
    assert set(sub.keys()) == {"c", "n"}
    assert sub["c"] == "10101010"
    assert sub["n"] == "Oil & Gas Drilling"


def test_build_gics_tree_contains_known_codes():
    """Spot-check that well-known codes (from the user's desired_gics
    config) appear in the tree with their real names.
    """
    import json

    from src.serve import _build_gics_tree_json

    tree = json.loads(_build_gics_tree_json())
    flat = {
        sub["c"]: sub["n"]
        for s in tree
        for g in s["g"]
        for i in g["i"]
        for sub in i["s"]
    }

    # Banks (40 sector), Financial Services (4020 group), REITs (60 sector)
    assert flat["40101010"] == "Diversified Banks"
    assert flat["40203020"] == "Investment Banking & Brokerage"
    assert flat["60108050"] == "Data Center REITs"
    assert flat["20202020"] == "Research & Consulting Services"


def test_build_gics_tree_is_cached():
    """Subsequent calls return the same string (cached at module level)."""
    from src.serve import _build_gics_tree_json

    a = _build_gics_tree_json()
    b = _build_gics_tree_json()
    assert a is b  # Same object — module-level cache


def test_parse_list_field_accepts_commas():
    """The desired_gics hidden textarea is JS-joined with commas. The
    server-side parser must split on commas (in addition to newlines)
    so saves from the column browser round-trip correctly.
    """
    from src.serve import _parse_list_field

    assert _parse_list_field("40101010,40203020,60108050") == [
        "40101010",
        "40203020",
        "60108050",
    ]
    assert _parse_list_field("a\nb\nc") == ["a", "b", "c"]
    # Mixed (shouldn't happen in practice but be defensive)
    assert _parse_list_field("a,b\nc") == ["a", "b", "c"]
    assert _parse_list_field("  a  ,\n  b  \n") == ["a", "b"]
    assert _parse_list_field("") == []


def test_settings_page_includes_gics_tree_json():
    """GET /settings must inject the GICS tree as JSON so the column
    browser can render without a separate fetch.
    """
    from src.serve import _build_gics_tree_json

    app = create_app()
    client = TestClient(app)
    resp = client.get("/settings")
    assert resp.status_code == 200
    # The injected JSON contains sector names + sub-industry codes
    expected = _build_gics_tree_json()
    # Response includes the JSON verbatim (the template uses |safe)
    assert '"Energy"' in resp.text
    assert "40101010" in resp.text
    # Also verify our expected JSON is present (matches what we built)
    assert expected in resp.text


def test_settings_button_says_re_run_not_replay():
    """The job-detail page used to say 'Replay classification' — renamed
    to 'Re-run classification' for clarity.
    """
    import sqlite3

    app = create_app()
    client = TestClient(app)
    _seed_db(app.state.db_path)
    conn = sqlite3.connect(app.state.db_path)
    row = conn.execute("SELECT id FROM jobs LIMIT 1").fetchone()
    conn.close()
    assert row is not None
    resp = client.get(f"/jobs/{row[0]}")
    assert resp.status_code == 200
    assert "Re-run classification" in resp.text
    assert "Replay classification" not in resp.text
