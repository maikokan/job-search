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
    """Create the schema and insert a few sample jobs.

    `store_job` inserts with status='unknown' (schema v3 renamed the old
    'active' to 'approved'); the statuses are set explicitly here so the
    filter tests have something to filter on.
    """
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
    conn.execute("UPDATE jobs SET status='approved' WHERE title='Summer Analyst'")
    conn.execute("UPDATE jobs SET status='rejected' WHERE title='Video Content Creator'")
    conn.commit()
    conn.close()


# --- create_app + TestClient lifecycle ------------------------------------


def test_create_app_returns_fastapi_instance(tmp_path):
    """create_app() returns a FastAPI app."""
    from fastapi import FastAPI
    app = create_app(db_path=str(tmp_path / "whatever.db"))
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
    """GET / returns the inbox: approved jobs only, rejected hidden."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    assert "Summer Analyst" in body
    # Rejected rows live behind the Rejected tab now.
    assert "Video Content Creator" not in body


def test_all_jobs_view_includes_every_status(tmp_path):
    """`?status=all` restores the old browse-everything list."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/jobs?status=all")
    assert resp.status_code == 200
    assert "Summer Analyst" in resp.text
    assert "Video Content Creator" in resp.text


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


def test_jobs_list_filtered_by_status_approved(tmp_path):
    """GET /jobs?status=approved returns only approved jobs."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/jobs?status=approved")
    assert resp.status_code == 200
    assert "Summer Analyst" in resp.text
    assert "Video Content Creator" not in resp.text


def test_jobs_list_accepts_legacy_active_status(tmp_path):
    """The legacy `active` status is an alias for `approved` (schema v3)."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/jobs?status=active")
    assert resp.status_code == 200
    assert "Summer Analyst" in resp.text
    assert "Video Content Creator" not in resp.text


def test_jobs_list_filtered_by_status_rejected(tmp_path):
    """GET /jobs?status=rejected returns only rejected jobs."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    resp = client.get("/jobs?status=rejected")
    assert resp.status_code == 200
    assert "Video Content Creator" in resp.text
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
    # The detail page keeps the posting action but no longer exposes the
    # unimplemented per-job replay as a button.
    assert "Open posting" in body
    assert "Re-run classification" not in body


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
    """GET /status returns JSON with redacted config + last_run."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "ai:\n"
        "  model: deepseek-v4.1-flash\n"
        "  endpoint: https://example.test/v1\n"
        "  api_key: SUPER-SECRET-KEY\n"
        "  api_key_env: OPENAI_API_KEY\n"
        "search:\n"
        "  terms:\n"
        "  - intern\n"
        "  locations:\n"
        "  - Hong Kong\n"
        "desired_gics:\n"
        "- '40101010'\n"
        "- '40203020'\n",
        encoding="utf-8",
    )
    app = create_app(db_path=db_path, config_path=str(cfg_path))
    client = TestClient(app)

    resp = client.get("/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "db_path" in data
    assert "last_run" in data  # may be null
    cfg = data["config"]
    assert cfg["model"] == "deepseek-v4.1-flash"
    assert cfg["endpoint"] == "https://example.test/v1"
    assert cfg["desired_gics_count"] == 2
    assert cfg["search_terms"] == ["intern"]
    assert "SUPER-SECRET-KEY" not in resp.text
    assert "api_key" not in resp.text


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


def test_post_run_spawns_subprocess(tmp_path, monkeypatch):
    """POST /run spawns a detached run subprocess and stores the handle."""
    import sys

    class FakeProc:
        def poll(self):
            return None

    captured = {}

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProc()

    monkeypatch.setattr("src.serve.subprocess.Popen", fake_popen)
    db_path = str(tmp_path / "jobs.db")
    config_path = str(tmp_path / "config.yaml")
    setup_database(db_path)
    app = create_app(db_path=db_path, config_path=config_path)
    client = TestClient(app)

    resp = client.post("/run", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers.get("location") == "/ui"
    assert app.state.run_process is not None
    assert app.state.run_process.poll() is None
    assert captured["kwargs"]["start_new_session"] is True
    assert captured["args"] == [
        sys.executable,
        "-m",
        "src",
        "run",
        "--config",
        config_path,
        "--db-path",
        db_path,
    ]


def test_create_app_stores_default_and_explicit_paths(tmp_path):
    from src import serve as serve_mod

    db_path = str(tmp_path / "jobs.db")
    default_app = create_app(db_path=db_path)
    assert default_app.state.config_path == str(
        serve_mod._PROJECT_ROOT / "config.yaml"
    )
    explicit_cfg = str(tmp_path / "custom.yaml")
    explicit_app = create_app(db_path=db_path, config_path=explicit_cfg)
    assert explicit_app.state.config_path == explicit_cfg
    assert explicit_app.state.db_path == db_path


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
    """GET /settings renders the quick-settings form.

    The four retired knobs (search.is_remote, classification.confidence_threshold,
    classification.description_max_chars, database.retention_days) must NOT be
    rendered: nothing read them, and showing them let the user change settings
    that had no effect.
    """
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/settings")
    assert resp.status_code == 200
    expected = {
        "model", "endpoint", "terms", "locations", "hours_old",
        "results_per_term", "reject_words", "desired_gics",
    }
    retired = {
        "is_remote", "confidence_threshold", "description_max_chars",
        "retention_days",
    }
    body = resp.text
    for name in expected:
        assert f'name="{name}"' in body, f"missing field: {name}"
    for name in retired:
        assert f'name="{name}"' not in body, f"retired field still rendered: {name}"
    # Form should POST to /settings/quick
    assert 'action="/settings/quick"' in body


def test_post_quick_settings_updates_config_yaml(tmp_path):
    """POST /settings/quick updates hours_old in a sandboxed config.yaml."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    # Use a tmp config.yaml in a sandboxed project root
    sandbox = tmp_path / "proj"
    sandbox.mkdir()
    sandbox_config = sandbox / "config.yaml"
    sandbox_config.write_text("test: hello\n")

    app = create_app(db_path=db_path)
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
        import yaml as _yaml
        saved = _yaml.safe_load(sandbox_config.read_text(encoding="utf-8"))
        assert saved["search"]["hours_old"] == 24
        assert saved["search"]["terms"] == ["intern", "analyst"]
        assert saved["ai"]["model"] == "openai/gpt-4.1-nano"
        assert "is_remote" not in saved["search"]
        assert "confidence_threshold" not in saved.get("classification", {})
        assert "description_max_chars" not in saved.get("classification", {})
        assert "retention_days" not in saved.get("database", {})
    finally:
        serve_mod._PROJECT_ROOT = original_root


# --- W11 T6: pretty date formatting (T1+T2 _format_datetime) -------------


def test_dates_rendered_pretty(tmp_path):
    """Job rows with full ISO timestamps render as YYYY-MM-DD HH:MM, no T."""
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/jobs?status=all")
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


def test_parse_list_field_preserves_commas():
    """Newline-separated lists keep commas inside a line literal."""
    from src.serve import _parse_list_field

    assert _parse_list_field("Hong Kong\nTokyo, Japan") == [
        "Hong Kong",
        "Tokyo, Japan",
    ]
    assert _parse_list_field("intern, analyst\nsummer") == [
        "intern, analyst",
        "summer",
    ]
    assert _parse_list_field("Senior, Lead\nVP") == ["Senior, Lead", "VP"]
    assert _parse_list_field("a\nb\nc") == ["a", "b", "c"]
    assert _parse_list_field("  a  \n\n  b  \n") == ["a", "b"]
    assert _parse_list_field("") == []


def test_parse_gics_field_accepts_commas_and_newlines():
    """The desired_gics hidden textarea is JS-joined with commas; split it."""
    from src.serve import _parse_gics_field

    assert _parse_gics_field("40101010,40203020,60108050") == [
        "40101010",
        "40203020",
        "60108050",
    ]
    assert _parse_gics_field("40101010\n40203020") == ["40101010", "40203020"]
    assert _parse_gics_field("a,b\nc") == ["a", "b", "c"]
    assert _parse_gics_field("  a  ,\n  b  \n") == ["a", "b"]
    assert _parse_gics_field("") == []


def test_settings_page_includes_gics_tree_json(tmp_path):
    """GET /settings must inject the GICS tree as JSON so the column
    browser can render without a separate fetch.
    """
    from src.serve import _build_gics_tree_json

    # Never the live database: create_app() opens (and migrates) whatever
    # path it is given, and defaulting to the real one put test rows into
    # the production DB.
    app = create_app(db_path=str(tmp_path / "jobs.db"))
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


def test_job_detail_has_no_replay_button(tmp_path):
    """The old 'Re-run classification' control led to a raw JSON stub page.

    The API route stays for a future implementation, but the detail page must
    not present an action that does nothing.
    """
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    app = create_app(db_path=db_path)
    client = TestClient(app)
    _seed_db(db_path)
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT id FROM jobs LIMIT 1").fetchone()
    conn.close()
    assert row is not None
    resp = client.get(f"/jobs/{row[0]}")
    assert resp.status_code == 200
    assert "Re-run classification" not in resp.text
    assert "Replay classification" not in resp.text


# --- Inbox-first list, names and reasons ----------------------------------


def test_gics_name_and_rejection_label_helpers():
    """The UI translates codes and reject reasons into human labels."""
    from src.serve import _gics_name, _rejection_label

    assert _gics_name("40101010") == "Diversified Banks"
    assert _gics_name(40101010) == "Diversified Banks"
    assert _gics_name(None) == ""
    assert _gics_name("99999999") == ""
    assert _rejection_label("company_blocked") == "Company blocked"
    assert _rejection_label("gics_not_desired") == "Industry not selected"
    assert _rejection_label("aggregated_reject") == "No fit"
    assert _rejection_label("something_new") == "Something new"


def test_rejected_tab_shows_reason(tmp_path):
    """Rejected rows explain why they were filtered."""
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "UPDATE jobs SET rejection_reason='title_reject_word', "
        "rejection_detail='Crypto' WHERE title='Video Content Creator'"
    )
    conn.commit()
    conn.close()
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/jobs?status=rejected")
    assert resp.status_code == 200
    assert "Video Content Creator" in resp.text
    assert "Title filter" in resp.text
    assert "Crypto" in resp.text


def test_search_filters_title_and_company(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/?q=goldman")
    assert resp.status_code == 200
    assert "Summer Analyst" in resp.text
    assert "Video Content Creator" not in resp.text

    resp = client.get("/jobs?status=all&q=Crypto")
    assert "Video Content Creator" in resp.text
    assert "Summer Analyst" not in resp.text


def test_pagination_pages_through_results(tmp_path):
    from src.db import store_job

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    for i in range(55):
        store_job(conn, {
            "title": f"Role {i:03d}",
            "company": "Example Co",
            "location": "Hong Kong",
            "url": f"http://example.com/{i}",
            "scraped_at": f"2026-01-01T00:{i:02d}:00",
        })
    conn.execute("UPDATE jobs SET status='approved'")
    conn.commit()
    conn.close()

    client = TestClient(create_app(db_path=db_path))
    first = client.get("/")
    assert first.status_code == 200
    assert "1–50" in first.text
    assert "Page 1 of 2" in first.text
    assert "Role 054" in first.text
    assert "Role 004" not in first.text

    second = client.get("/jobs?page=2")
    assert second.status_code == 200
    assert "51–55" in second.text
    assert "Role 004" in second.text
    assert "Role 054" not in second.text


# --- Run state ------------------------------------------------------------


def test_run_state_marks_interrupted_and_last_completed(tmp_path):
    """An unfinished old run is interrupted, not 'running' forever."""
    import sqlite3
    from datetime import datetime

    from src.serve import _query_last_completed_run, _query_runs

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, jobs_scraped) "
        "VALUES (1, '2026-11-25T10:00:00', '2026-11-25T10:10:00', 5)"
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) "
        "VALUES (2, '2026-11-25T18:00:00', NULL)"
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) VALUES (3, ?, NULL)",
        (now,),
    )
    conn.commit()
    conn.close()

    runs = {r["id"]: r for r in _query_runs(db_path)}
    assert runs[1]["state"] == "ok"
    assert runs[2]["state"] == "interrupted"
    assert runs[3]["state"] == "running"
    assert _query_last_completed_run(db_path)["id"] == 1


def test_dashboard_uses_last_completed_run_and_warns_about_stale(tmp_path):
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    # Create the app before inserting the unfinished row: create_app() runs
    # setup_database(), which adopts unfinished runs older than an hour as
    # failed. This test needs one that is stale to the UI but not yet adopted.
    app = create_app(db_path=db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, jobs_scraped) "
        "VALUES (1, '2026-11-25T10:00:00', '2026-11-25T10:10:00', 5)"
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) "
        "VALUES (2, '2026-11-25T18:00:00', NULL)"
    )
    conn.commit()
    conn.close()

    client = TestClient(app)
    resp = client.get("/ui")
    assert resp.status_code == 200
    assert "Last successful run" in resp.text
    assert "2026-11-25 10:00" in resp.text
    assert "Run #2 never finished" in resp.text
    # The stale row must not render as an active run.
    assert "Currently running" not in resp.text


def test_scheduled_run_is_not_stoppable_from_ui(tmp_path):
    """A scheduled run shows its mode, but only a manual run gets Stop."""
    class FakeScheduler:
        def is_running(self):
            return True

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    app.state.scheduler = FakeScheduler()
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Scheduled run" in resp.text
    assert 'action="/run/stop"' not in resp.text
    assert 'action="/run"' not in resp.text


# --- Shell polish ---------------------------------------------------------


def test_shell_has_skip_link_and_favicon(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Skip to content" in resp.text
    assert 'id="main"' in resp.text
    assert '/static/favicon.ico' in resp.text
    assert '/static/favicon.svg' in resp.text
    assert '/static/apple-touch-icon.png' in resp.text
    assert '/static/site.webmanifest' in resp.text


def test_templates_have_no_inline_styles():
    """Spacing/layout lives in the stylesheet, not in template style=""."""
    templates = Path(__file__).resolve().parent.parent / "src" / "templates"
    offenders = [
        p.name for p in templates.glob("*.html") if 'style="' in p.read_text()
    ]
    assert offenders == []


def test_job_type_label_and_orphan_error_hint():
    from src.serve import _error_hint, _job_type_label

    assert _job_type_label("fulltime") == "Full-time"
    assert _job_type_label("part-time") == "Part-time"
    assert _job_type_label("Internship") == "Internship"
    assert _job_type_label(None) == ""
    assert _error_hint(
        "orphaned: process exited without closing the run"
    ) == "The daemon stopped before the run finished."


def test_dashboard_uses_last_successful_run_for_counters(tmp_path):
    """A failed latest run must not blank the at-a-glance counters."""
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, jobs_scraped, error) "
        "VALUES (1, '2026-11-25T10:00:00', '2026-11-25T10:10:00', 5, NULL)"
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, jobs_scraped, error) "
        "VALUES (2, '2026-11-25T12:00:00', '2026-11-25T12:01:00', 0, "
        "'orphaned: process exited without closing the run')"
    )
    conn.commit()
    conn.close()

    resp = TestClient(app).get("/ui")
    assert resp.status_code == 200
    assert "Run #2 failed" in resp.text
    assert "The daemon stopped before the run finished." in resp.text
    assert "2026-11-25 10:00" in resp.text
    assert "2026-11-25T12:00:00" not in resp.text


def test_health_reports_degraded_when_last_run_failed(tmp_path):
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, error) "
        "VALUES (1, '2026-11-25T10:00:00', '2026-11-25T10:10:00', "
        "'RuntimeError: provider down')"
    )
    conn.commit()
    conn.close()

    data = TestClient(app).get("/health").json()
    assert data["status"] == "degraded"
    assert data["degraded"] is True
    assert any("last run failed" in reason for reason in data["reasons"])


def test_health_is_ok_without_a_failed_run(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    data = TestClient(app).get("/health").json()
    assert data["status"] == "ok"
    assert data["degraded"] is False
    assert data["running"] is False


def test_health_reports_running_when_scheduler_is_running(tmp_path):
    class FakeScheduler:
        def is_running(self):
            return True

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    app.state.scheduler = FakeScheduler()
    data = TestClient(app).get("/health").json()
    assert data["running"] is True


def test_fit_filter_and_sort(tmp_path):
    """The fit chips filter the inbox and the sort orders by score."""
    import sqlite3

    from src.db import store_job

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    for title, _fit in (("High Fit Role", 9.0), ("Mid Fit Role", 6.0), ("Low Fit Role", 2.0)):
        store_job(conn, {
            "title": title,
            "company": "Example Co",
            "location": "Hong Kong",
            "url": f"http://example.com/{title.replace(' ', '-')}",
            "scraped_at": "2026-01-01T00:00:00",
        })
    conn.execute(
        "UPDATE jobs SET status='approved', fit_score = CASE title "
        "WHEN 'High Fit Role' THEN 9.0 WHEN 'Mid Fit Role' THEN 6.0 "
        "ELSE 2.0 END"
    )
    conn.commit()
    conn.close()

    client = TestClient(create_app(db_path=db_path))

    filtered = client.get("/?fit_min=8")
    assert filtered.status_code == 200
    assert "High Fit Role" in filtered.text
    assert "Mid Fit Role" not in filtered.text
    assert "Low Fit Role" not in filtered.text

    sorted_by_fit = client.get("/?sort=fit")
    body = sorted_by_fit.text
    assert body.index("High Fit Role") < body.index("Mid Fit Role") < body.index("Low Fit Role")


def test_search_treats_like_wildcards_literally(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    _seed_db(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/jobs?status=all&q=%25")
    assert resp.status_code == 200
    assert "Summer Analyst" not in resp.text


def test_rejection_detail_hides_company_ids_but_names_gics_codes():
    from src.serve import _rejection_detail_label

    assert _rejection_detail_label("company_blocked", "27") == ""
    assert _rejection_detail_label("title_reject_word", "Senior") == "Senior"
    assert (
        _rejection_detail_label("gics_not_desired", "40101010")
        == "Diversified Banks · 40101010"
    )


# --- Run detail -----------------------------------------------------------


def test_run_detail_renders_stages_events_and_job_titles(tmp_path):
    import json
    import sqlite3

    from src.db import store_job

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    store_job(conn, {
        "title": "Summer Analyst",
        "company": "Goldman Sachs",
        "url": "http://example.com/gs",
        "scraped_at": "2026-11-25T19:00:00",
    })
    job_id = conn.execute("SELECT id FROM jobs LIMIT 1").fetchone()[0]
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, scrape_ms, classify_ms, "
        "jobs_scraped, jobs_new, llm_calls_made, jobs_notified) "
        "VALUES (1, '2026-11-25T19:00:00', '2026-11-25T19:10:00', "
        "457112, 191135, 609, 281, 204, 1)"
    )
    events = [
        (0, "pipeline.start", None, "", {}),
        (10, "scrape.start", "scrape", "", {"terms": ["a", "b"], "locations": ["HK"]}),
        (20, "scrape.term", "scrape", "", {"term": "graduate", "jobs_fetched": 84}),
        (30, "classify.job", "classify", "", {
            "job_id": job_id,
            "outcome": "notify",
            "gics_code": 40101010,
            "role_relevant": True,
        }),
        (40, "notify.end", "notify", "", {"matched_count": 1, "unknown_count": 0}),
        (50, "pipeline.end", None, "run complete", {"success": True}),
    ]
    for elapsed, etype, stage, message, data in events:
        conn.execute(
            "INSERT INTO run_log (run_id, elapsed_ms, type, stage, message, data) "
            "VALUES (1, ?, ?, ?, ?, ?)",
            (elapsed, etype, stage, message, json.dumps(data) if data else None),
        )
    conn.commit()
    conn.close()

    resp = TestClient(create_app(db_path=db_path)).get("/runs/1")
    assert resp.status_code == 200
    assert "Run #1" in resp.text
    assert "Stage timings" in resp.text
    assert "Scrape" in resp.text and "Classify" in resp.text
    assert "Summer Analyst" in resp.text
    assert "Diversified Banks" in resp.text
    assert f'href="/jobs/{job_id}"' in resp.text
    assert "6 events" in resp.text
    assert "graduate" in resp.text


def test_run_detail_404_and_runs_table_link(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    assert client.get("/runs/9999").status_code == 404
    assert client.get("/runs/not-a-number").status_code == 404

    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (id, started_at) VALUES (7, '2026-11-25T19:00:00')"
    )
    conn.commit()
    conn.close()
    body = client.get("/runs").text
    assert 'href="/runs/7"' in body


def test_running_run_detail_auto_refreshes_but_completed_does_not(tmp_path):
    import sqlite3
    from datetime import datetime

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    conn = sqlite3.connect(db_path)
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) VALUES (1, ?, NULL)",
        (now,),
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) "
        "VALUES (2, '2026-11-25T10:00:00', '2026-11-25T10:10:00')"
    )
    conn.commit()
    conn.close()

    client = TestClient(app)
    running = client.get("/runs/1")
    assert running.status_code == 200
    assert 'http-equiv="refresh"' in running.text
    assert "Live" in running.text

    completed = client.get("/runs/2")
    assert completed.status_code == 200
    assert 'http-equiv="refresh"' not in completed.text


# --- GICS hierarchy names -------------------------------------------------


def test_gics_hierarchy_has_real_group_and_industry_names():
    from src.serve import _build_gics_tree_json, _gics_hierarchy

    hierarchy = _gics_hierarchy()
    assert hierarchy["10"]["name"] == "Energy"
    assert hierarchy["1010"]["name"] == "Energy"
    assert hierarchy["2010"]["name"] == "Capital Goods"
    assert hierarchy["4020"]["name"] == "Financial Services"
    assert hierarchy["402030"]["name"] == "Capital Markets"
    assert hierarchy["403010"]["name"] == "Insurance"

    tree = _build_gics_tree_json()
    assert "Group 4020" not in tree
    assert "Industry 402030" not in tree
    assert "Capital Markets" in tree
    assert "Investment Banking &amp; Brokerage" in tree or "Investment Banking & Brokerage" in tree


# --- Settings tabs + LLM --------------------------------------------------


def test_settings_tabs_and_llm_fields(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    resp = client.get("/settings?tab=llm")
    assert resp.status_code == 200
    assert 'id="settings-tab-input" value="llm"' in resp.text
    assert 'aria-selected="true"' in resp.text
    for name in ("model", "endpoint", "enrich_batch_size", "n_passes", "batch_size", "requeue_max_age_days"):
        assert f'name="{name}"' in resp.text
    assert "API key source" in resp.text
    assert "1024-token canary" in resp.text
    # The retired knobs must stay gone.
    for name in ("confidence_threshold", "description_max_chars", "retention_days"):
        assert f'name="{name}"' not in resp.text


def test_post_quick_settings_saves_llm_fields_and_tab(tmp_path):
    import yaml as _yaml

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)

    from src import serve as serve_mod

    sandbox = tmp_path / "proj"
    sandbox.mkdir()
    sandbox_config = sandbox / "config.yaml"
    sandbox_config.write_text("test: hello\n", encoding="utf-8")
    original_root = serve_mod._PROJECT_ROOT
    serve_mod._PROJECT_ROOT = sandbox
    try:
        client = TestClient(app)
        resp = client.post(
            "/settings/quick",
            data={
                "tab": "llm",
                "model": "deepseek-v4.1-flash",
                "endpoint": "https://openrouter.ai/api/v1/chat/completions",
                "enrich_batch_size": "7",
                "n_passes": "1",
                "batch_size": "5",
                "requeue_max_age_days": "0",
            },
            follow_redirects=False,
        )
        assert resp.status_code == 303
        assert "tab=llm" in resp.headers.get("location", "")
        saved = _yaml.safe_load(sandbox_config.read_text(encoding="utf-8"))
        assert saved["ai"]["model"] == "deepseek-v4.1-flash"
        assert saved["ai"]["enrich_batch_size"] == 7
        assert saved["classification"]["n_passes"] == 1
        assert saved["classification"]["batch_size"] == 5
        assert saved["classification"]["requeue_max_age_days"] == 0
    finally:
        serve_mod._PROJECT_ROOT = original_root


def test_post_quick_settings_rejects_bad_pass_count_without_writing(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)

    from src import serve as serve_mod

    sandbox = tmp_path / "proj"
    sandbox.mkdir()
    sandbox_config = sandbox / "config.yaml"
    sandbox_config.write_text("ai:\n  model: original\n", encoding="utf-8")
    original_root = serve_mod._PROJECT_ROOT
    serve_mod._PROJECT_ROOT = sandbox
    try:
        client = TestClient(app)
        resp = client.post(
            "/settings/quick",
            data={"tab": "llm", "model": "changed", "n_passes": "9"},
            follow_redirects=False,
        )
        assert resp.status_code == 200
        assert "classification.n_passes must be between 1 and 5" in resp.text
        assert sandbox_config.read_text(encoding="utf-8") == "ai:\n  model: original\n"
    finally:
        serve_mod._PROJECT_ROOT = original_root


def test_favicon_assets_and_web_manifest(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    client = TestClient(create_app(db_path=db_path))

    for path in (
        "/static/favicon.ico",
        "/static/favicon.svg",
        "/static/favicon-96x96.png",
        "/static/apple-touch-icon.png",
        "/static/web-app-manifest-192x192.png",
        "/static/web-app-manifest-512x512.png",
        "/static/site.webmanifest",
    ):
        assert client.get(path).status_code == 200, path

    manifest = client.get("/static/site.webmanifest").json()
    assert manifest["name"] == "Job Search"
    assert manifest["short_name"] == "Job Search"
    assert manifest["theme_color"] == "#b4562f"
    assert all(icon["src"].startswith("/static/") for icon in manifest["icons"])


# --- Settings parsing, safety and origin protection ----------------------


def test_quick_settings_preserves_commas_in_lists_and_splits_gics(tmp_path):
    import yaml as _yaml

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("search:\n  terms:\n  - old\n", encoding="utf-8")
    app = create_app(db_path=db_path, config_path=str(cfg_path))
    client = TestClient(app)

    resp = client.post(
        "/settings/quick",
        data={
            "terms": "intern, analyst\nsummer",
            "locations": "Hong Kong\nTokyo, Japan",
            "reject_words": "Senior, Lead\nVP",
            "desired_gics": "40101010,40203020\n60108050",
        },
        follow_redirects=False,
    )
    assert resp.status_code == 303
    saved = _yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert saved["search"]["terms"] == ["intern, analyst", "summer"]
    assert saved["search"]["locations"] == ["Hong Kong", "Tokyo, Japan"]
    assert saved["reject_words"] == ["Senior, Lead", "VP"]
    assert saved["desired_gics"] == ["40101010", "40203020", "60108050"]


def test_settings_renders_positive_defaults_for_blank_hour_and_result_fields(tmp_path):
    import re

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("search:\n  hours_old: 0\n", encoding="utf-8")
    app = create_app(db_path=db_path, config_path=str(cfg_path))
    body = TestClient(app).get("/settings").text
    hours = re.search(r'<input[^>]*name="hours_old"[^>]*>', body)
    results = re.search(r'<input[^>]*name="results_per_term"[^>]*>', body)
    assert hours and results
    assert 'value="24"' in hours.group(0)
    assert 'value="50"' in results.group(0)
    assert "required" in hours.group(0)
    assert "required" in results.group(0)


def test_settings_escapes_hostile_desired_gics_and_has_no_unsafe_dom_sinks(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    cfg_path = tmp_path / "config.yaml"
    hostile = '<img src=x onerror=alert(1)>'
    cfg_path.write_text(
        "desired_gics:\n- '" + hostile + "'\n",
        encoding="utf-8",
    )
    app = create_app(db_path=db_path, config_path=str(cfg_path))
    body = TestClient(app).get("/settings").text
    assert hostile not in body
    assert "&lt;img src=x onerror=alert(1)&gt;" in body

    settings_tpl = (
        Path(__file__).resolve().parent.parent / "src" / "templates" / "settings.html"
    ).read_text(encoding="utf-8")
    assert "innerHTML" not in settings_tpl
    assert "onclick=" not in settings_tpl


def test_cross_origin_state_changes_are_rejected(tmp_path, monkeypatch):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("search:\n  terms: [a]\n", encoding="utf-8")
    app = create_app(db_path=db_path, config_path=str(cfg_path))
    client = TestClient(app)

    # Cross-origin Origin header is rejected and writes nothing.
    resp = client.post(
        "/settings/quick",
        data={"terms": "changed"},
        headers={"Origin": "https://evil.example"},
    )
    assert resp.status_code == 403
    assert "changed" not in cfg_path.read_text(encoding="utf-8")

    resp = client.post(
        "/settings/save",
        data={"section": "config", "content": "pwned: true\n"},
        headers={"Origin": "https://evil.example"},
    )
    assert resp.status_code == 403
    assert "pwned" not in cfg_path.read_text(encoding="utf-8")

    # Cross-origin Referer is also rejected.
    resp = client.post(
        "/run", headers={"Referer": "https://evil.example/page"}
    )
    assert resp.status_code == 403
    assert app.state.run_process is None

    resp = client.post(
        "/run/stop", headers={"Origin": "https://evil.example"}
    )
    assert resp.status_code == 403

    # Same-origin and missing headers remain allowed.
    resp = client.post(
        "/settings/quick",
        data={"terms": "same-origin"},
        headers={"Origin": "http://testserver"},
        follow_redirects=False,
    )
    assert resp.status_code == 303

    class FakeProc:
        def poll(self):
            return None

    captured = {}

    def fake_popen(args, **kwargs):
        captured["args"] = args
        return FakeProc()

    monkeypatch.setattr("src.serve.subprocess.Popen", fake_popen)
    resp = client.post(
        "/run",
        headers={"Origin": "http://testserver"},
        follow_redirects=False,
    )
    assert resp.status_code == 303


def test_post_run_returns_409_when_scheduler_is_running(tmp_path, monkeypatch):
    class FakeScheduler:
        def is_running(self):
            return True

    spawned = []

    def fake_popen(args, **kwargs):
        spawned.append(args)
        raise AssertionError("should not spawn")

    monkeypatch.setattr("src.serve.subprocess.Popen", fake_popen)
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = create_app(db_path=db_path)
    app.state.scheduler = FakeScheduler()
    resp = TestClient(app).post("/run")
    assert resp.status_code == 409
    assert spawned == []


def test_post_run_returns_409_when_advisory_run_lock_is_held(tmp_path, monkeypatch):
    from src.run_lock import acquire_run_lock, run_lock_path

    spawned = []

    def fake_popen(args, **kwargs):
        spawned.append(args)
        raise AssertionError("should not spawn while lock is held")

    monkeypatch.setattr("src.serve.subprocess.Popen", fake_popen)
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    lock = acquire_run_lock(run_lock_path(db_path))
    assert lock is not None
    try:
        app = create_app(db_path=db_path)
        resp = TestClient(app).post("/run")
        assert resp.status_code == 409
        assert spawned == []
        assert app.state.run_process is None
    finally:
        lock.release()


def test_run_detail_handles_malformed_and_non_object_event_data(tmp_path):
    import sqlite3

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at) "
        "VALUES (1, '2026-11-25T19:00:00', '2026-11-25T19:10:00')"
    )
    rows = [
        (1, "classify.job", "classify", "null"),
        (2, "classify.job", "classify", "[1, 2, 3]"),
        (3, "classify.job", "classify", '"just a string"'),
        (4, "scrape.term", "scrape", "{not json"),
        (5, "classify.job", "classify", None),
    ]
    for elapsed, etype, stage, data in rows:
        conn.execute(
            "INSERT INTO run_log (run_id, elapsed_ms, type, stage, message, data) "
            "VALUES (1, ?, ?, ?, '', ?)",
            (elapsed, etype, stage, data),
        )
    conn.commit()
    conn.close()

    resp = TestClient(create_app(db_path=db_path)).get("/runs/1")
    assert resp.status_code == 200
    assert "Run #1" in resp.text


def test_templates_have_no_inline_event_handlers(tmp_path):
    templates = Path(__file__).resolve().parent.parent / "src" / "templates"
    offenders = [
        p.name
        for p in templates.glob("*.html")
        if "onclick=" in p.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_quick_settings_refuses_to_overwrite_malformed_config(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    sandbox = tmp_path / "proj"
    sandbox.mkdir()
    cfg = sandbox / "config.yaml"
    broken = "search: [unclosed\n"
    cfg.write_text(broken, encoding="utf-8")

    app = create_app(db_path=db_path, config_path=str(cfg))
    client = TestClient(app)
    resp = client.post(
        "/settings/quick",
        data={"hours_old": "48"},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert "malformed" in resp.text.lower()
    assert cfg.read_text(encoding="utf-8") == broken


def test_settings_quick_n_passes_default_matches_config(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("ai: {}\nsearch: {}\n", encoding="utf-8")
    app = create_app(db_path=db_path, config_path=str(cfg))
    resp = TestClient(app).get("/settings")
    assert resp.status_code == 200
    assert 'name="n_passes"' in resp.text
    assert 'value="3"' in resp.text
