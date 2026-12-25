"""Tests for v2 subcommand CLI dispatch.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#8

The CLI has 5 subcommands:
  - run     : full pipeline (default; also accepts flat flags for back-compat)
  - replay  : re-classify a job or set of jobs (stub for W6, full impl later)
  - status  : last run summary + resolved config (table or json)
  - migrate : schema (apply v2 migrations) | config (split secrets to .env)
  - serve   : FastAPI daemon (stub for W8)

The existing flat-argparse tests must keep working: `jobsearch --backfill`
without an explicit `run` subcommand still triggers the run path.
"""
import argparse
import json
import sqlite3
import sys

import pytest

from src.cli import build_parser, dispatch, main

# --- parser structure ------------------------------------------------------


def test_build_parser_returns_argument_parser():
    """build_parser returns an ArgumentParser with subcommands."""
    p = build_parser()
    assert isinstance(p, argparse.ArgumentParser)


def test_build_parser_has_run_subcommand():
    """'run' is a registered subcommand."""
    p = build_parser()
    # The subparsers action lives at p._subparsers by convention; check via parse.
    args = p.parse_args(["run", "--config", "config.yaml"])
    assert args.command == "run"
    assert args.config == "config.yaml"


def test_build_parser_has_replay_subcommand():
    """'replay' is a registered subcommand."""
    p = build_parser()
    args = p.parse_args(["replay", "--job-id", "abc123"])
    assert args.command == "replay"
    assert args.job_id == "abc123"


def test_build_parser_has_status_subcommand():
    """'status' is a registered subcommand."""
    p = build_parser()
    args = p.parse_args(["status", "--format", "json"])
    assert args.command == "status"
    assert args.format == "json"


def test_build_parser_has_migrate_subcommand_with_subcommand():
    """'migrate schema' is a nested subcommand."""
    p = build_parser()
    args = p.parse_args(["migrate", "schema"])
    assert args.command == "migrate"
    assert args.migrate_command == "schema"


@pytest.mark.xfail(
    strict=False,
    reason="`migrate config` (and its scripts/migrate_config.py secrets split) "
           "was removed; only `migrate schema` remains",
)
def test_build_parser_has_migrate_config_subcommand():
    """'migrate config' used to be a nested subcommand."""
    p = build_parser()
    args2 = p.parse_args(["migrate", "config"])
    assert args2.migrate_command == "config"


def test_build_parser_has_serve_subcommand():
    """'serve' is a registered subcommand (W8 will implement)."""
    p = build_parser()
    args = p.parse_args(["serve", "--port", "9000"])
    assert args.command == "serve"
    assert args.port == 9000


# --- flat-flag back-compat (existing tests depend on this) ----------------


def test_flat_flags_routed_to_run(monkeypatch, tmp_path):
    """`jobsearch --backfill --config X` (no 'run' subcommand) still works."""
    captured = {}

    class FakePipeline:
        def __init__(self, config, validated, no_ai=False, dry_run=False, backfill=False,
                     tracker=None, runlog=None, max_llm_calls=0):
            captured["backfill"] = backfill
            captured["no_ai"] = no_ai

        def run(self, run_id=None):
            captured["run_called"] = True

    monkeypatch.setattr("src.cli.Pipeline", FakePipeline)
    monkeypatch.setattr("src.cli.validate_config", lambda c, no_ai: None)
    monkeypatch.setattr(
        "src.cli.load_config",
        lambda path=None: {"ai": {}, "database": {"path": str(tmp_path / "jobs.db")}},
    )
    # cmd_run opens a RunTracker on the resolved DB path, which needs the
    # full schema (the `runs` table) to exist.
    from src.db import setup_database
    setup_database(str(tmp_path / 'jobs.db')).close()
    monkeypatch.setattr(sys, "argv", ["job-search", "--backfill", "--config", "whatever"])

    main()

    assert captured["backfill"] is True
    assert captured["run_called"] is True


def test_explicit_run_subcommand_works(monkeypatch, tmp_path):
    """`jobsearch run --backfill` is the same as the flat-flag path."""
    captured = {}

    class FakePipeline:
        def __init__(self, config, validated, no_ai=False, dry_run=False, backfill=False,
                     tracker=None, runlog=None, max_llm_calls=0):
            captured["backfill"] = backfill
            captured["no_ai"] = no_ai

        def run(self, run_id=None):
            captured["run_called"] = True

    monkeypatch.setattr("src.cli.Pipeline", FakePipeline)
    monkeypatch.setattr("src.cli.validate_config", lambda c, no_ai: None)
    monkeypatch.setattr(
        "src.cli.load_config",
        lambda path=None: {"ai": {}, "database": {"path": str(tmp_path / "jobs.db")}},
    )
    # cmd_run opens a RunTracker on the resolved DB path, which needs the
    # full schema (the `runs` table) to exist.
    from src.db import setup_database
    setup_database(str(tmp_path / 'jobs.db')).close()
    monkeypatch.setattr(sys, "argv", ["job-search", "run", "--backfill"])

    main()

    assert captured["backfill"] is True
    assert captured["run_called"] is True


def test_run_subcommand_passes_max_llm_calls(monkeypatch, tmp_path):
    """`--max-llm-calls N` is stored on the run args."""
    p = build_parser()
    args = p.parse_args(["run", "--max-llm-calls", "50"])
    assert args.max_llm_calls == 50


def test_run_subcommand_default_max_llm_calls():
    """`--max-llm-calls` defaults to 0 (no cap)."""
    p = build_parser()
    args = p.parse_args(["run"])
    assert args.max_llm_calls == 0


# --- dispatch --------------------------------------------------------------


def test_dispatch_routes_to_handler(monkeypatch):
    """dispatch() calls the right handler based on args.command."""
    called = {"replay": False}

    def fake_replay_handler(args):
        called["replay"] = True
        return 0

    handlers = {"replay": fake_replay_handler}
    args = argparse.Namespace(command="replay", job_id="abc")
    rc = dispatch(args, handlers, fallback=None)
    assert called["replay"] is True
    assert rc == 0


def test_dispatch_unknown_command_falls_through(monkeypatch):
    """dispatch() with unknown command uses fallback if provided."""
    args = argparse.Namespace(command="unknown")
    called = {"fallback": False}
    rc = dispatch(args, handlers={}, fallback=lambda a: called.__setitem__("fallback", True) or 7)
    assert called["fallback"] is True
    assert rc == 7


def test_dispatch_unknown_command_no_fallback_returns_error():
    """dispatch() with unknown command and no fallback returns 2 (usage error)."""
    args = argparse.Namespace(command="unknown")
    rc = dispatch(args, handlers={}, fallback=None)
    assert rc == 2


# --- status subcommand (uses data from W1/W3) -----------------------------


def test_status_subcommand_json_format(tmp_path, monkeypatch, capsys):
    """`status --format json` prints the last run + config as JSON."""
    db_path = tmp_path / "jobs.db"

    from src.cli import cmd_status
    from src.db import setup_database, store_job

    conn = setup_database(str(db_path))
    store_job(conn, {
        "title": "Analyst", "company": "Acme", "location": "HK",
        "url": "http://x.com/1", "scraped_at": "2024-01-01T00:00:00",
    })
    # Insert a run row
    conn.execute(
        "INSERT INTO runs (started_at, finished_at, jobs_scraped, "
        "jobs_notified, jobs_rejected) VALUES (?, ?, ?, ?, ?)",
        ("2024-06-01T00:00:00", "2024-06-01T00:01:00", 10, 3, 7),
    )
    conn.commit()
    conn.close()

    args = argparse.Namespace(db_path=str(db_path), format="json")
    rc = cmd_status(args)
    assert rc == 0

    out = capsys.readouterr().out
    data = json.loads(out)
    assert "last_run" in data
    assert data["last_run"]["jobs_scraped"] == 10
    assert data["last_run"]["jobs_notified"] == 3
    assert data["last_run"]["jobs_rejected"] == 7


def test_status_subcommand_table_format(tmp_path, capsys):
    """`status --format table` prints a human-readable table."""
    db_path = tmp_path / "jobs.db"
    from src.cli import cmd_status
    from src.db import setup_database

    conn = setup_database(str(db_path))
    conn.execute(
        "INSERT INTO runs (started_at, finished_at, jobs_scraped) "
        "VALUES (?, ?, ?)",
        ("2024-06-01T00:00:00", "2024-06-01T00:01:00", 42),
    )
    conn.commit()
    conn.close()

    args = argparse.Namespace(db_path=str(db_path), format="table")
    rc = cmd_status(args)
    assert rc == 0

    out = capsys.readouterr().out
    # Table should contain a header and the data
    assert "Last run" in out or "jobs_scraped" in out


def test_status_with_no_runs(tmp_path, capsys):
    """`status` with an empty DB prints a helpful message, not a crash."""
    db_path = tmp_path / "jobs.db"
    from src.cli import cmd_status
    from src.db import setup_database

    conn = setup_database(str(db_path))
    conn.close()

    args = argparse.Namespace(db_path=str(db_path), format="json")
    rc = cmd_status(args)
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["last_run"] is None


# --- migrate subcommand ---------------------------------------------------


def test_migrate_schema_calls_apply_v2_migrations(tmp_path, monkeypatch):
    """`migrate schema` calls apply_v2_migrations on the given DB."""
    from src.cli import cmd_migrate_schema

    db_path = tmp_path / "jobs.db"
    called = {"count": 0, "conn": None}

    def fake_migrate(conn):
        called["count"] += 1
        called["conn"] = conn

    monkeypatch.setattr("src.cli.apply_v2_migrations", fake_migrate)

    conn = sqlite3.connect(str(db_path))
    args = argparse.Namespace(db_path=str(db_path))
    rc = cmd_migrate_schema(conn, args)
    assert rc == 0
    assert called["count"] == 1
    assert called["conn"] is conn
    conn.close()


@pytest.mark.xfail(
    strict=False,
    reason="cmd_migrate_config was removed; the `migrate config` subcommand no "
           "longer exists (the old scripts/migrate_config.py is orphaned)",
)
def test_migrate_config_delegates_to_script(tmp_path, monkeypatch):
    """`migrate config` invokes scripts/migrate_config.py logic."""
    from src.cli import cmd_migrate_config

    called = {"count": 0}

    def fake_main():
        called["count"] += 1
        return 0

    # Patch the module-level reference the CLI uses to invoke the migration.
    monkeypatch.setattr("src.cli._run_migrate_config_script", fake_main)

    args = argparse.Namespace(dry_run=False)
    rc = cmd_migrate_config(args)
    assert rc == 0
    assert called["count"] == 1


# --- replay and serve stubs (W6 stub, full impl later) -------------------


def test_replay_subcommand_stub(capsys, monkeypatch):
    """`replay` prints a clear 'not yet implemented' message and returns 0."""
    from src.cli import cmd_replay

    args = argparse.Namespace(job_id="abc", where=None, all=False)
    rc = cmd_replay(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "not yet implemented" in out.lower() or "wip" in out.lower() or "coming" in out.lower()


def test_serve_subcommand_calls_run_server(monkeypatch, capsys):
    """`serve` is a deprecated alias: it delegates to cmd_daemon."""
    from src.cli import cmd_serve

    called = {"args": None}

    def fake_cmd_daemon(args):
        called["args"] = args
        return 0

    # cmd_serve no longer talks to src.serve.run_server directly; it aliases
    # the daemon handler (scheduler + web UI in one process).
    monkeypatch.setattr("src.cli.cmd_daemon", fake_cmd_daemon)

    args = argparse.Namespace(host="127.0.0.1", port=9999)
    rc = cmd_serve(args)
    assert rc == 0
    assert called["args"] is args


def test_vacuum_checkpoints_and_vacuums(tmp_path):
    from src.cli import cmd_vacuum
    from src.db import setup_database

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    conn.execute(
        "INSERT INTO runs (started_at, finished_at) VALUES "
        "('2026-11-27T00:00:00', '2026-11-27T00:01:00')"
    )
    conn.commit()
    conn.close()

    rc = cmd_vacuum(argparse.Namespace(db_path=db_path))
    assert rc == 0
    assert (tmp_path / "jobs.db").exists()


# --- DB/config path flags on run/status/logs/vacuum/migrate -----------------


def test_parser_accepts_db_path_on_run_and_flat_flags():
    from src.cli import _parse_with_back_compat

    p = build_parser()
    args = p.parse_args(["run", "--db-path", "/tmp/x.db"])
    assert args.command == "run"
    assert args.db_path == "/tmp/x.db"

    flat = _parse_with_back_compat(
        ["jobsearch", "--backfill", "--db-path", "/tmp/y.db"]
    )
    assert flat.command == "run"
    assert flat.db_path == "/tmp/y.db"
    assert flat.backfill is True


def test_parser_accepts_config_and_db_path_on_maintenance_commands():
    p = build_parser()
    for argv in (
        ["status", "--config", "c.yaml", "--db-path", "/tmp/a.db"],
        ["vacuum", "--config", "c.yaml", "--db-path", "/tmp/a.db"],
        ["logs", "1", "--config", "c.yaml", "--db-path", "/tmp/a.db"],
        ["migrate", "schema", "--config", "c.yaml", "--db-path", "/tmp/a.db"],
        ["migrate", "--config", "c.yaml", "--db-path", "/tmp/a.db", "schema"],
    ):
        args = p.parse_args(argv)
        assert args.config == "c.yaml", argv
        assert args.db_path == "/tmp/a.db", argv


def _write_cfg(tmp_path, db_path, name="config.yaml"):
    import yaml

    cfg = tmp_path / name
    cfg.write_text(
        yaml.safe_dump({
            "search": {"terms": ["intern"]},
            "ai": {},
            "database": {"path": str(db_path)},
        }),
        encoding="utf-8",
    )
    return cfg


def test_status_honors_config_db_path(tmp_path, capsys):
    from src.cli import cmd_status
    from src.db import setup_database

    db_path = tmp_path / "configured.db"
    conn = setup_database(str(db_path))
    conn.execute(
        "INSERT INTO runs (started_at, finished_at, jobs_scraped) "
        "VALUES ('2026-01-01T00:00:00', '2026-01-01T00:01:00', 77)"
    )
    conn.commit()
    conn.close()
    cfg = _write_cfg(tmp_path, db_path)

    rc = cmd_status(
        argparse.Namespace(config=str(cfg), db_path=None, format="json")
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["last_run"]["jobs_scraped"] == 77


def test_status_db_path_override_beats_config(tmp_path, capsys):
    from src.cli import cmd_status
    from src.db import setup_database

    cfg_db = tmp_path / "ignored.db"
    override = tmp_path / "override.db"
    conn = setup_database(str(override))
    conn.execute(
        "INSERT INTO runs (started_at, finished_at, jobs_scraped) "
        "VALUES ('2026-01-01T00:00:00', '2026-01-01T00:01:00', 88)"
    )
    conn.commit()
    conn.close()
    cfg = _write_cfg(tmp_path, cfg_db)

    rc = cmd_status(
        argparse.Namespace(config=str(cfg), db_path=str(override), format="json")
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["last_run"]["jobs_scraped"] == 88


def test_logs_honors_config_db_path(tmp_path, capsys):
    from src.cli import cmd_logs
    from src.db import setup_database

    db_path = tmp_path / "logs.db"
    conn = setup_database(str(db_path))
    cur = conn.execute(
        "INSERT INTO runs (started_at, finished_at, jobs_scraped) "
        "VALUES ('2026-01-01T00:00:00', '2026-01-01T00:01:00', 5)"
    )
    run_id = cur.lastrowid
    conn.execute(
        "INSERT INTO run_log (run_id, elapsed_ms, type, stage, message, data) "
        "VALUES (?, 12, 'pipeline.start', NULL, 'hello event', NULL)",
        (run_id,),
    )
    conn.commit()
    conn.close()
    cfg = _write_cfg(tmp_path, db_path)

    rc = cmd_logs(argparse.Namespace(
        config=str(cfg), db_path=None, run_id=None, last=True, no_data=True
    ))
    assert rc == 0
    out = capsys.readouterr().out
    assert "hello event" in out


def test_vacuum_honors_config_db_path(tmp_path, capsys):
    from src.cli import cmd_vacuum
    from src.db import setup_database

    db_path = tmp_path / "vacuum.db"
    conn = setup_database(str(db_path))
    conn.execute(
        "INSERT INTO runs (started_at, finished_at) "
        "VALUES ('2026-01-01T00:00:00', '2026-01-01T00:01:00')"
    )
    conn.commit()
    conn.close()
    cfg = _write_cfg(tmp_path, db_path)

    rc = cmd_vacuum(argparse.Namespace(config=str(cfg), db_path=None))
    assert rc == 0
    assert str(db_path) in capsys.readouterr().out


def test_migrate_schema_creates_fresh_db_via_setup_database(tmp_path):
    from src.db import SCHEMA_VERSION

    fresh = tmp_path / "fresh.db"
    rc = main(["job-search", "migrate", "schema", "--db-path", str(fresh)])
    assert rc == 0
    assert fresh.exists()
    conn = sqlite3.connect(str(fresh))
    try:
        tables = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"jobs", "runs", "verdicts", "decisions", "schema_version"} <= tables
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == SCHEMA_VERSION
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()


def test_migrate_schema_honors_config_db_path(tmp_path):
    db_path = tmp_path / "from_config.db"
    cfg = _write_cfg(tmp_path, db_path)
    rc = main(["job-search", "migrate", "schema", "--config", str(cfg)])
    assert rc == 0
    assert db_path.exists()
    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='runs'"
        ).fetchone()[0] == 1
    finally:
        conn.close()
