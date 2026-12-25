# tests/job_search/test_cli.py
from pathlib import Path

import pytest

from src.cli import load_config


def test_load_config_from_explicit_path(tmp_path, monkeypatch):
    """Config can be loaded from an explicit config.yaml path."""
    config_file = tmp_path / 'config.yaml'
    config_content = {
        'search': {'terms': ['foo']},
        'ai': {'enrich_batch_size': 7},
    }
    import yaml
    config_file.write_text(yaml.dump(config_content))

    cfg = load_config(str(config_file))
    assert cfg['search']['terms'] == ['foo']
    assert cfg['ai']['enrich_batch_size'] == 7


def test_backfill_flag_passed_to_pipeline(monkeypatch, tmp_path):
    """--backfill flag sets Pipeline.backfill=True."""
    import sys

    from src.cli import main

    captured = {}

    class FakePipeline:
        def __init__(self, config, validated, no_ai=False, dry_run=False, backfill=False,
                     tracker=None, runlog=None, max_llm_calls=0):
            captured['backfill'] = backfill
            captured['no_ai'] = no_ai
            captured['dry_run'] = dry_run
            captured['max_llm_calls'] = max_llm_calls

        def run(self, run_id=None):
            captured['run_called'] = True

    monkeypatch.setattr('src.cli.Pipeline', FakePipeline)
    monkeypatch.setattr('src.cli.validate_config', lambda c, no_ai: None)
    monkeypatch.setattr(
        'src.cli.load_config',
        lambda path=None: {'ai': {}, 'database': {'path': str(tmp_path / 'jobs.db')}},
    )
    # cmd_run opens a RunTracker on the resolved DB path, which needs the
    # full schema (the `runs` table) to exist.
    from src.db import setup_database
    setup_database(str(tmp_path / 'jobs.db')).close()

    test_argv = ['job-search', '--backfill', '--config', 'whatever']
    monkeypatch.setattr(sys, 'argv', test_argv)

    main()

    assert captured['backfill'] is True
    assert captured['run_called'] is True


def test_backfill_flag_default_off(monkeypatch, tmp_path):
    """Without --backfill, Pipeline.backfill defaults to False."""
    import sys

    from src.cli import main

    captured = {}

    class FakePipeline:
        def __init__(self, config, validated, no_ai=False, dry_run=False, backfill=False,
                     tracker=None, runlog=None, max_llm_calls=0):
            captured['backfill'] = backfill

        def run(self, run_id=None):
            pass

    monkeypatch.setattr('src.cli.Pipeline', FakePipeline)
    monkeypatch.setattr('src.cli.validate_config', lambda c, no_ai: None)
    monkeypatch.setattr(
        'src.cli.load_config',
        lambda path=None: {'ai': {}, 'database': {'path': str(tmp_path / 'jobs.db')}},
    )
    # cmd_run opens a RunTracker on the resolved DB path, which needs the
    # full schema (the `runs` table) to exist.
    from src.db import setup_database
    setup_database(str(tmp_path / 'jobs.db')).close()

    test_argv = ['job-search', '--config', 'whatever']
    monkeypatch.setattr(sys, 'argv', test_argv)

    main()

    assert captured['backfill'] is False


# --- v2 end-to-end: api_key_env resolution through load_config + validate_config ---

def test_real_config_yaml_uses_env_var_for_api_key(monkeypatch, tmp_path):
    """The actual config.yaml on disk must not contain a literal sk-... key.

    This is the security regression guard: if anyone reintroduces a literal
    API key in config.yaml, this test fails.
    """
    project_root = Path(__file__).resolve().parent.parent
    config_text = (project_root / 'config.yaml').read_text()
    assert 'sk-' not in config_text, (
        "config.yaml must not contain a literal API key. "
        "Use api_key_env: <ENV_VAR_NAME> and put the key in .env."
    )


def test_load_config_then_validate_resolves_env_api_key(monkeypatch, tmp_path):
    """load_config + validate_config end-to-end: api_key_env resolves from environ."""
    config_file = tmp_path / 'config.yaml'
    config_content = {
        'ai': {
            'endpoint': 'http://x',
            'api_key_env': 'ULW_TEST_API_KEY',
            'enrich_batch_size': 5,
        },
        'desired_gics': [],
        'reject_words': [],
    }
    import yaml
    config_file.write_text(yaml.dump(config_content))

    monkeypatch.setenv('ULW_TEST_API_KEY', 'sk-end-to-end-test')
    cfg_dict = load_config(str(config_file))
    from src.config import validate_config
    validated = validate_config(cfg_dict, no_ai=False)
    assert validated.ai_api_key == 'sk-end-to-end-test'


def test_dotenv_loaded_at_cli_import(monkeypatch):
    """cli.py calls load_dotenv() at import time so api_key_env vars in
    .env resolve even when the shell hasn't exported them. Without this,
    `uv run job-search run` fails with a confusing 'environment variable is
    missing' error when the user has OPENAI_API_KEY in .env only.
    """
    import os
    from importlib import reload

    import src.cli as cli_mod

    # Sanity check: a sentinel var from the project's .env should now be in
    # the process environment after cli is imported.
    project_root = Path(__file__).resolve().parent.parent
    env_file = project_root / '.env'
    if not env_file.exists():
        pytest.skip('.env not present; dotenv loading cannot be tested')

    sentinel_key = None
    for line in env_file.read_text().splitlines():
        if line.startswith('OPENAI_API_KEY='):
            sentinel_key = line.split('=', 1)[1].strip()
            break

    if not sentinel_key:
        pytest.skip('.env has no OPENAI_API_KEY line; nothing to verify')

    # Remove from environ, then reload cli — load_dotenv() should restore it.
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    reload(cli_mod)
    assert os.environ.get('OPENAI_API_KEY') == sentinel_key, (
        "cli.load_dotenv() did not populate OPENAI_API_KEY from .env"
    )


# --- run lock + config/db-path consistency ---------------------------------


def test_run_lock_acquire_nonblocking_and_release(tmp_path):
    from src.run_lock import acquire_run_lock, is_run_locked

    lock_path = tmp_path / "job-search.run.lock"
    assert is_run_locked(lock_path) is False

    handle = acquire_run_lock(lock_path)
    assert handle is not None
    try:
        assert handle.held is True
        assert is_run_locked(lock_path) is True
        # A second open description in the same process must not reclaim it.
        assert acquire_run_lock(lock_path) is None
        assert is_run_locked(lock_path) is True
    finally:
        handle.release()

    # Idempotent release and re-acquire after release.
    handle.release()
    assert is_run_locked(lock_path) is False
    again = acquire_run_lock(lock_path)
    assert again is not None
    again.release()


class _CapturePipeline:
    captured: dict = {}

    def __init__(self, config, validated, no_ai=False, dry_run=False,
                 backfill=False, tracker=None, runlog=None, max_llm_calls=0):
        type(self).captured["config"] = config
        type(self).captured["tracker"] = tracker
        type(self).captured["no_ai"] = no_ai

    def run(self, run_id=None):
        type(self).captured["run_id"] = run_id
        type(self).captured["run_called"] = True


def _write_cli_config(tmp_path, db_path):
    import yaml

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump({
            "search": {"terms": ["intern"], "locations": ["Hong Kong"]},
            "scrapers": {"sites": ["linkedin"]},
            "ai": {"endpoint": "http://x", "model": "m"},
            "database": {"path": str(db_path)},
            "desired_gics": [],
            "reject_words": [],
        }),
        encoding="utf-8",
    )
    return cfg


def test_cmd_run_uses_config_db_path_for_tracker_pipeline_and_alert(
    monkeypatch, tmp_path
):
    import argparse
    import sqlite3

    from src.cli import cmd_run

    cfg_db = tmp_path / "from_config.db"
    cfg = _write_cli_config(tmp_path, cfg_db)
    captured = {}
    monkeypatch.setattr("src.cli.Pipeline", _CapturePipeline)
    _CapturePipeline.captured = captured
    monkeypatch.setattr(
        "src.observability.maybe_send_failure_alert",
        lambda db_path: captured.setdefault("alert_db", db_path) and False,
    )
    args = argparse.Namespace(
        config=str(cfg), hours_old=None, limit=None, no_ai=False,
        dry_run=False, backfill=False, max_llm_calls=0, db_path=None,
    )
    assert cmd_run(args) == 0

    resolved = str(cfg_db.resolve())
    assert captured["config"]["database"]["path"] == resolved
    assert captured["tracker"].db_path == resolved
    assert captured["alert_db"] == resolved
    assert captured["run_called"] is True

    conn = sqlite3.connect(resolved)
    try:
        rows = conn.execute("SELECT id, error FROM runs").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    assert rows[0][1] is None


def test_cmd_run_db_path_override_beats_config(monkeypatch, tmp_path):
    import argparse
    import sqlite3

    from src.cli import cmd_run

    cfg_db = tmp_path / "ignored.db"
    override_db = tmp_path / "override.db"
    cfg = _write_cli_config(tmp_path, cfg_db)
    captured = {}
    monkeypatch.setattr("src.cli.Pipeline", _CapturePipeline)
    _CapturePipeline.captured = captured
    monkeypatch.setattr(
        "src.observability.maybe_send_failure_alert", lambda db_path: False
    )
    args = argparse.Namespace(
        config=str(cfg), hours_old=None, limit=None, no_ai=False,
        dry_run=False, backfill=False, max_llm_calls=0,
        db_path=str(override_db),
    )
    assert cmd_run(args) == 0

    resolved = str(override_db.resolve())
    assert captured["config"]["database"]["path"] == resolved
    assert captured["tracker"].db_path == resolved
    conn = sqlite3.connect(resolved)
    try:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    finally:
        conn.close()


def test_cmd_run_refuses_when_another_run_holds_lock(
    monkeypatch, tmp_path, caplog
):
    import argparse
    import logging

    from src.cli import cmd_run
    from src.run_lock import acquire_run_lock, run_lock_path

    db_path = tmp_path / "locked.db"
    cfg = _write_cli_config(tmp_path, db_path)
    lock = acquire_run_lock(run_lock_path(str(db_path)))
    assert lock is not None
    called = []
    monkeypatch.setattr(
        "src.cli.Pipeline",
        type("P", (), {"__init__": lambda self, *a, **k: called.append(1)}),
    )
    try:
        args = argparse.Namespace(
            config=str(cfg), hours_old=None, limit=None, no_ai=False,
            dry_run=False, backfill=False, max_llm_calls=0, db_path=None,
        )
        with caplog.at_level(logging.ERROR):
            rc = cmd_run(args)
        assert rc != 0
        assert called == []
        assert "already in progress" in caplog.text
        assert not db_path.exists()
    finally:
        lock.release()


def test_cmd_run_releases_lock_after_exit(monkeypatch, tmp_path):
    import argparse

    from src.cli import cmd_run
    from src.run_lock import is_run_locked, run_lock_path

    db_path = tmp_path / "jobs.db"
    cfg = _write_cli_config(tmp_path, db_path)
    monkeypatch.setattr("src.cli.Pipeline", _CapturePipeline)
    _CapturePipeline.captured = {}
    monkeypatch.setattr(
        "src.observability.maybe_send_failure_alert", lambda db_path: False
    )
    args = argparse.Namespace(
        config=str(cfg), hours_old=None, limit=None, no_ai=False,
        dry_run=False, backfill=False, max_llm_calls=0, db_path=None,
    )
    assert cmd_run(args) == 0
    assert is_run_locked(run_lock_path(str(db_path))) is False


# --- daemon config path / DB path / escaping / scheduler/run-lock behavior -


def test_daemon_config_store_custom_path_and_db_path(tmp_path, monkeypatch):
    import os

    from src.daemon import ConfigStore

    cfg = tmp_path / "custom-config.yaml"
    cfg.write_text(
        "search: {}\nscrapers: {}\nai: {}\n"
        f"database:\n  path: {tmp_path / 'a.db'}\n",
        encoding="utf-8",
    )
    store = ConfigStore(cfg)
    loaded = store.load()
    assert loaded["database"]["path"] == str(tmp_path / "a.db")
    assert store.path == cfg
    assert store.db_path == str((tmp_path / "a.db").resolve())
    assert store.reload_if_changed() is False

    cfg.write_text(
        "search: {}\nscrapers: {}\nai: {}\n"
        f"database:\n  path: {tmp_path / 'b.db'}\n",
        encoding="utf-8",
    )
    st = cfg.stat()
    os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert store.reload_if_changed() is True
    assert store.db_path == str((tmp_path / "b.db").resolve())


def test_daemon_notify_telegram_error_escapes_only_message(monkeypatch):
    from urllib.parse import parse_qs

    from src.daemon import ConfigStore

    captured = {}

    def fake_request(req, **kwargs):
        captured["url"] = req.full_url
        captured["text"] = parse_qs(req.data.decode())["text"][0]

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEGRAM_CRON_CHANNEL", "123")
    monkeypatch.setattr("src.daemon._request_with_retry", fake_request)

    ConfigStore._notify_telegram_error("<b>user & <pre>evil</pre></b>")
    text = captured["text"]
    # Authored wrapper tags stay live; user-supplied markup is escaped.
    assert text.startswith("<b>job-search daemon: config error</b>")
    assert "<pre>&lt;b&gt;user &amp; &lt;pre&gt;evil&lt;/pre&gt;&lt;/b&gt;</pre>" in text
    assert "<b>user" not in text


def test_scheduler_apply_config_updates_enabled_and_interval_and_keeps_override():
    from datetime import datetime, timedelta, timezone

    from src.daemon import Scheduler

    s = Scheduler({"scheduler": {"interval_hours": 2, "enabled": True}})
    assert s.is_enabled() is True
    assert s._interval_hours == 2.0
    assert s.apply_config({"scheduler": {"interval_hours": 4, "enabled": False}}) is True
    assert s.is_enabled() is False
    assert s._interval_hours == 4.0
    assert s.apply_config({"scheduler": {"interval_hours": 4, "enabled": False}}) is False

    override = Scheduler({
        "scheduler": {"interval_hours": 0, "interval_seconds": 1, "enabled": True}
    })
    override.apply_config({"scheduler": {"interval_hours": 2, "enabled": True}})
    assert override._interval_seconds == 1.0
    now = datetime.now(timezone.utc)
    assert override.next_slot(now) == now + timedelta(seconds=1)


def test_daemon_sync_run_skips_when_lock_held(monkeypatch, tmp_path):
    from src.daemon import ConfigStore, _make_sync_run
    from src.run_lock import acquire_run_lock, run_lock_path

    db_path = tmp_path / "jobs.db"
    cfg = _write_cli_config(tmp_path, db_path)
    store = ConfigStore(cfg)
    store.load()
    lock = acquire_run_lock(run_lock_path(str(db_path)))
    assert lock is not None
    monkeypatch.setattr(
        "src.pipeline.Pipeline",
        type("P", (), {"__init__": lambda self, *a, **k: (_ for _ in ()).throw(
            AssertionError("Pipeline must not start while lock is held")
        )}),
    )
    try:
        _make_sync_run(store)()
        assert not db_path.exists()
    finally:
        lock.release()


def test_daemon_sync_run_broken_yaml_records_failure_and_alert(
    monkeypatch, tmp_path
):
    import logging
    import sqlite3

    from src.daemon import ConfigStore, _make_sync_run
    from src.db import setup_database

    db_path = tmp_path / "jobs.db"
    cfg = _write_cli_config(tmp_path, db_path)
    store = ConfigStore(cfg)
    store.load()
    setup_database(str(db_path)).close()

    cfg.write_text("search: [unclosed\n", encoding="utf-8")
    alerted = []
    monkeypatch.setattr(
        "src.daemon.ConfigStore._notify_telegram_error",
        staticmethod(lambda message: None),
    )
    monkeypatch.setattr(
        "src.observability.maybe_send_failure_alert",
        lambda path: alerted.append(path) or False,
    )
    _make_sync_run(store)()

    conn = sqlite3.connect(str(db_path))
    try:
        errors = [r[0] for r in conn.execute("SELECT error FROM runs").fetchall()]
    finally:
        conn.close()
    assert len(errors) == 1
    assert errors[0].startswith("config error:")
    assert alerted == [str(db_path.resolve())]


def test_daemon_sync_run_uses_config_db_path_and_releases_lock(
    monkeypatch, tmp_path
):
    import sqlite3

    from src.daemon import ConfigStore, _make_sync_run
    from src.db import setup_database
    from src.run_lock import is_run_locked, run_lock_path

    db_path = tmp_path / "configured-daemon.db"
    cfg = _write_cli_config(tmp_path, db_path)
    store = ConfigStore(cfg)
    store.load()
    setup_database(str(db_path)).close()

    captured = {}
    alert_paths = []

    class FakePipeline:
        def __init__(self, config, validated, **kwargs):
            captured["config"] = config
            captured["tracker"] = kwargs.get("tracker")

        def run(self, run_id=None):
            captured["run_id"] = run_id

    monkeypatch.setattr("src.pipeline.Pipeline", FakePipeline)
    monkeypatch.setattr("src.gics.model_canary", lambda *a, **k: None)
    monkeypatch.setattr(
        "src.observability.maybe_send_failure_alert",
        lambda path: alert_paths.append(path) or False,
    )

    _make_sync_run(store)()

    resolved = str(db_path.resolve())
    assert captured["config"]["database"]["path"] == resolved
    assert captured["tracker"].db_path == resolved
    assert captured["run_id"] is not None
    assert alert_paths == [resolved]
    assert is_run_locked(run_lock_path(resolved)) is False
    conn = sqlite3.connect(resolved)
    try:
        rows = conn.execute("SELECT id, error FROM runs").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    assert rows[0][1] is None


def test_cmd_run_dry_run_touches_no_database(tmp_path, monkeypatch):
    import argparse

    from src.cli import cmd_run

    db_path = tmp_path / "dryrun.db"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "ai: {endpoint: 'http://x', model: m, api_key_env: K}\n"
        f"database: {{path: '{db_path}'}}\nsearch: {{}}\nscrapers: {{}}\n",
        encoding="utf-8",
    )
    captured = {}

    class FakePipeline:
        def __init__(self, config, validated, **kwargs):
            captured.update(kwargs)

        def run(self, run_id=None):
            captured["run_id"] = run_id

    monkeypatch.setattr("src.cli.Pipeline", FakePipeline)
    monkeypatch.setenv("K", "sk-test")
    args = argparse.Namespace(
        config=str(cfg), hours_old=None, limit=None, no_ai=False,
        dry_run=True, backfill=False, max_llm_calls=0, db_path=None,
    )
    assert cmd_run(args) == 0
    assert captured["dry_run"] is True
    assert captured["tracker"] is None
    assert captured["run_id"] is None
    assert not db_path.exists()
