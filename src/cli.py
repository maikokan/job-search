"""Job Search CLI entry point.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#8

Subcommand CLI:
  jobsearch run [--hours-old N] [--no-ai] [--max-llm-calls N] [--backfill]
  jobsearch replay [--job-id ID | --where EXPR | --all]
  jobsearch status [--format json|table]
  jobsearch migrate {schema|config} [--dry-run]
  jobsearch serve [--port 8185] [--host 127.0.0.1]

Flat flags (no subcommand) still work as `run` for back-compat with
existing cron scripts and tests.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.config import resolve_db_path, validate_config
from src.db import apply_v2_migrations, setup_database
from src.observability import RunTracker
from src.pipeline import Pipeline
from src.run_lock import acquire_run_lock, run_lock_path

# Load .env from the project root so api_key_env references resolve before
# config validation. Idempotent and safe to call at import time — already
# exported vars take precedence (override=False is the default).
load_dotenv(Path(__file__).parent.parent / ".env")

logger = logging.getLogger(__name__)


def load_config(config_path: str | None = None) -> dict:
    """Load config.yaml from standard locations."""
    if config_path:
        path = Path(config_path)
    else:
        app_dir = Path(__file__).parent.parent
        path = app_dir / "config.yaml"

    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f)  # type: ignore[no-any-return]

    logger.warning(
        "No config.yaml found at %s — using DEFAULT config (HK 'intern' search, "
        "no LLM provider). Create config.yaml before expecting classification.",
        path,
    )
    # Default config
    return {
        "search": {"terms": ["intern"], "locations": ["Hong Kong"], "hours_old": 24, "results_per_term": 50},
        "scrapers": {"sites": ["linkedin"], "linkedin_fetch_description": True, "max_workers": 8},
        "database": {"path": "data/jobs.db"},
        "desired_gics": [],
        "reject_words": [],
        # No provider is invented here. The shipped config.yaml is the single
        # source of ai.model/ai.endpoint; a missing config with no desired_gics
        # does not classify, and a missing endpoint must fail rather than
        # silently route LLM calls through the old local proxy.
        "ai": {
            "model": "",
            "api_key": "",
            "endpoint": "",
            "enrich_batch_size": 5,
        },
    }


# --- subcommand handlers ---------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    """Run the full job-search pipeline.

    Preserves the v0.1 flat-flag behavior: `jobsearch --backfill` (no
    subcommand) and `jobsearch run --backfill` both end up here.

    DB path resolution: ``--db-path`` (if given) overrides
    ``database.path`` from the loaded config (relative config paths resolve
    against the project root, matching Pipeline). The resolved absolute path
    is written back into the config and shared by RunTracker, Pipeline and
    failure alerting so all three always open the same SQLite file.

    A cross-process advisory lock next to the DB is acquired for the whole run
    so a CLI run and the daemon (or two CLI runs) can never write concurrently.
    """
    config = load_config(getattr(args, "config", None))

    if getattr(args, "hours_old", None):
        config.setdefault("search", {})["hours_old"] = args.hours_old
    if getattr(args, "limit", None):
        config.setdefault("search", {})["results_per_term"] = args.limit

    db_path = resolve_db_path(config, getattr(args, "db_path", None))
    db_section = config.get("database")
    if not isinstance(db_section, dict):
        db_section = {}
        config["database"] = db_section
    db_section["path"] = db_path

    try:
        validated = validate_config(config, getattr(args, "no_ai", False))
    except ValueError as e:
        logger.error(f"Config error: {e}")
        return 1

    if getattr(args, "dry_run", False):
        # Dry-run is strictly side-effect free: no DB setup/migration, no
        # RunTracker rows, no failure alert and no run lock file. Pipeline
        # uses a temporary in-memory-style SQLite file for its own schema.
        try:
            pipeline = Pipeline(
                config,
                validated,
                no_ai=getattr(args, "no_ai", False),
                dry_run=True,
                backfill=getattr(args, "backfill", False),
                tracker=None,
                max_llm_calls=getattr(args, "max_llm_calls", 0),
            )
            pipeline.run(run_id=None)
            return 0
        except Exception as e:  # noqa: BLE001 — report dry-run failure cleanly
            logger.error(f"Dry-run failed: {e}")
            return 1

    lock_path = run_lock_path(db_path)
    lock = acquire_run_lock(lock_path)
    if lock is None:
        logger.error(
            "Another pipeline run is already in progress for %s (lock: %s). "
            "Refusing to start a second writer; wait for it to finish.",
            db_path,
            lock_path,
        )
        return 1

    try:
        try:
            setup_database(db_path).close()
        except Exception as e:  # noqa: BLE001 — report DB setup failure cleanly
            logger.error(f"Database setup failed for {db_path}: {e}")
            return 1

        # Wrap the pipeline in RunTracker so each run records to the `runs`
        # table and any exception shows up in the dashboard. RunTracker.__exit__
        # writes the error row automatically; we just log and return non-zero.
        try:
            with RunTracker(db_path) as tracker:
                pipeline = Pipeline(
                    config,
                    validated,
                    no_ai=getattr(args, "no_ai", False),
                    dry_run=getattr(args, "dry_run", False),
                    backfill=getattr(args, "backfill", False),
                    tracker=tracker,
                    max_llm_calls=getattr(args, "max_llm_calls", 0),
                )
                # Pass run_id so the pipeline opens a RunLogger (per-stage
                # run_log events) and links every stored job to this run.
                # Without it, CLI and UI-triggered runs record no events and
                # leave jobs.run_id NULL.
                pipeline.run(run_id=tracker.id)
        except Exception as e:  # noqa: BLE001 — a failed run must still be recorded and reported, not crash the CLI
            logger.error(f"Pipeline failed: {e}")
            rc = 1
        else:
            rc = 0

        # Failure alerting: one Telegram ping per 3-run streak. Must run on the
        # failure path too, which is why it sits after the try/except.
        try:
            from src.observability import maybe_send_failure_alert
            maybe_send_failure_alert(db_path)
        except Exception:
            logger.exception("consecutive-failure check failed")
        return rc
    finally:
        lock.release()


def cmd_status(args: argparse.Namespace) -> int:
    """Print the last run summary + job counts.

    Reads from the `runs` table (W1) and the `jobs` table. Supports
    `--format json` for machine-readable output (scripting) and
    `--format table` for human-readable terminal output.
    """
    db_path = _resolve_db_path_for_args(args)
    if not Path(db_path).exists():
        print(f"Database not found at {db_path}. Run `jobsearch run` first.")
        return 0

    conn = setup_database(str(db_path))
    try:
        last_run = conn.execute(
            "SELECT id, started_at, finished_at, jobs_scraped, jobs_new, "
            "       llm_calls_made, jobs_notified, jobs_rejected, "
            "       jobs_uncertain, error "
            "FROM runs ORDER BY id DESC LIMIT 1"
        ).fetchone()

        active_count = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'approved'"
        ).fetchone()[0]
        unknown_count = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'unknown'"
        ).fetchone()[0]
        rejected_count = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'rejected'"
        ).fetchone()[0] 
        total_count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        verdicts_count = conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
        decisions_count = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    finally:
        conn.close()

    last_run_dict = None
    if last_run:
        last_run_dict = {
            "id": last_run[0],
            "started_at": last_run[1],
            "finished_at": last_run[2],
            "jobs_scraped": last_run[3],
            "jobs_new": last_run[4],
            "llm_calls_made": last_run[5],
            "jobs_notified": last_run[6],
            "jobs_rejected": last_run[7],
            "jobs_uncertain": last_run[8],
            "error": last_run[9],
        }

    summary = {
        "last_run": last_run_dict,
        "totals": {
            "jobs": total_count,
            "approved": active_count,
            "unknown": unknown_count,
            "rejected": rejected_count,
            "verdicts": verdicts_count,
            "decisions": decisions_count,
        },
        "schema_version": _read_schema_version(db_path),
    }

    fmt = getattr(args, "format", "table")
    if fmt == "json":
        print(json.dumps(summary, indent=2, default=str))
    else:
        _print_status_table(summary)
    return 0


def _print_status_table(summary: dict) -> None:
    """Render the status summary as a fixed-width table."""
    print("=" * 60)
    print("Job Search — Status")
    print("=" * 60)
    last = summary["last_run"]
    if last:
        print(f"Last run:        {last['id']}  ({last['started_at']} -> {last['finished_at']})")
        print(f"  scraped:       {last['jobs_scraped']}")
        print(f"  new:           {last['jobs_new']}")
        print(f"  llm calls:     {last['llm_calls_made']}")
        print(f"  notified:      {last['jobs_notified']}")
        print(f"  rejected:      {last['jobs_rejected']}")
        print(f"  uncertain:     {last['jobs_uncertain']}")
        if last["error"]:
            print(f"  ERROR:         {last['error']}")
    else:
        print("Last run:        (none yet)")

    print()
    t = summary["totals"]
    print("Database totals:")
    print(f"  jobs:          {t['jobs']}  "
          f"(approved={t['approved']}, unknown={t['unknown']}, rejected={t['rejected']})")
    print(f"  verdicts:      {t['verdicts']}")
    print(f"  decisions:     {t['decisions']}")
    print(f"  schema version: {summary['schema_version']}")
    print("=" * 60)


def _read_schema_version(db_path: str) -> int | None:
    """Read the current schema_version from the DB. Returns None if missing."""
    try:
        conn = sqlite3_connect_for_read(db_path)
        row = conn.execute(
            "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
        ).fetchone()
        conn.close()
        return row[0] if row else None
    except Exception:  # noqa: BLE001 — the schema version is best-effort metadata; a read failure must not break status
        return None


def _default_db_path() -> str:
    """Resolve the default DB path from config.yaml without raising."""
    try:
        config = load_config()
        return resolve_db_path(config)
    except Exception:  # noqa: BLE001 — fall back to the default DB path when the config cannot be read
        return resolve_db_path(None)


def _resolve_db_path_for_args(args: argparse.Namespace) -> str:
    """Resolve the DB path for read/maintenance commands.

    Precedence: explicit ``--db-path``, then ``database.path`` from the
    ``--config`` file, then the default config.yaml. Relative config paths are
    resolved against the project root via ``resolve_db_path``.
    """
    db_override = getattr(args, "db_path", None)
    if db_override:
        return resolve_db_path(None, db_override)
    config_path = getattr(args, "config", None)
    if config_path:
        return resolve_db_path(load_config(config_path))
    return _default_db_path()


# Lazy import of sqlite3 so the rest of cli.py doesn't pay for it on the
# fast path (subcommand dispatch).
import sqlite3 as _sqlite3  # noqa: E402


def sqlite3_connect_for_read(db_path: str):
    """Open a read-only sqlite3 connection."""
    return _sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def cmd_migrate_schema(conn, args: argparse.Namespace) -> int:
    """Apply v2 schema migrations (idempotent)."""
    apply_v2_migrations(conn)
    conn.commit()
    print("Schema migrations applied (idempotent — safe to re-run).")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """Re-classify a job or set of jobs. WIP — full impl in a later wave."""
    print(
        "replay: not yet implemented (planned for a later wave). "
        "For now, use `jobsearch run --backfill` to re-classify existing rows."
    )
    return 0


def cmd_vacuum(args: argparse.Namespace) -> int:
    """Checkpoint the WAL and VACUUM the database.

    Run the service stopped: VACUUM needs an exclusive lock and cannot run
    inside a transaction. This is the only supported way to reclaim space
    after a prune; `cp data/jobs.db` is not a backup for a WAL database.
    """
    db_path = _resolve_db_path_for_args(args)
    path = Path(db_path)
    if not path.exists():
        print(f"Database not found at {db_path}.")
        return 1
    before = path.stat().st_size
    conn = _sqlite3.connect(db_path)
    conn.isolation_level = None  # autocommit: VACUUM cannot run in a transaction
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
    except _sqlite3.Error as e:
        print(f"vacuum failed: {e}")
        return 1
    finally:
        conn.close()
    after = path.stat().st_size
    print(
        f"vacuum: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB "
        f"({db_path})"
    )
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    """Print the event log for a pipeline run.

    Usage:
      jobsearch logs <run_id>           # specific run
      jobsearch logs --last              # most recent run
      jobsearch logs --last --no-data    # hide the JSON `data` blob

    Reads from the `run_log` table written by src/observability.RunLogger
    and pretty-prints events ordered by elapsed_ms. Intended as a
    zero-dependency alternative to opening the web UI when SSH'd in.
    """
    import json as _json

    db_path = _resolve_db_path_for_args(args)
    if not Path(db_path).exists():
        print(f"Database not found at {db_path}.")
        return 1

    if getattr(args, "last", False):
        conn = sqlite3_connect_for_read(db_path)
        try:
            row = conn.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        if row is None:
            print("No runs in the database yet.")
            return 1
        run_id = row[0]
        print(f"(showing latest run: {run_id})")
    else:
        run_id = args.run_id
        if run_id is None:
            print("Provide a run id, or pass --last.")
            return 2

    # Run summary first.
    conn = sqlite3_connect_for_read(db_path)
    try:
        run_row = conn.execute(
            "SELECT id, started_at, finished_at, jobs_scraped, jobs_new, "
            "llm_calls_made, jobs_notified, jobs_rejected, jobs_uncertain, "
            "scrape_ms, classify_ms, enrich_ms, notify_ms, error "
            "FROM runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if run_row is None:
            print(f"Run {run_id} not found.")
            return 1
        (rid, started, finished, scraped, new, llm, notified, rejected,
         uncertain, scrape_ms, classify_ms, enrich_ms, notify_ms, error) = run_row

        def _ms(v):
            if v is None:
                return "—"
            return f"{v}ms" if v < 1000 else f"{v/1000:.1f}s"

        print(f"=== Run #{rid} ===")
        print(f"  started:    {started}")
        print(f"  finished:   {finished or '—'}")
        print(f"  scraped:    {scraped}, new: {new}, llm: {llm}, "
              f"notified: {notified}, rejected: {rejected}, uncertain: {uncertain}")
        print(f"  stages:     scrape={_ms(scrape_ms)}, "
              f"classify={_ms(classify_ms)}, enrich={_ms(enrich_ms)}, "
              f"notify={_ms(notify_ms)}")
        if error:
            print(f"  ERROR:      {error}")
        print("  events:     (listed below)")
        print()

        # Event log
        events = conn.execute(
            "SELECT elapsed_ms, type, stage, message, data "
            "FROM run_log WHERE run_id = ? ORDER BY elapsed_ms",
            (run_id,),
        ).fetchall()

        if not events:
            print("  (no structured events were logged for this run)")
            return 0

        show_data = not getattr(args, "no_data", False)
        for elapsed_ms, type_, stage, message, data in events:
            elapsed = (
                f"{elapsed_ms}ms"
                if elapsed_ms < 1000
                else f"{elapsed_ms/1000:.1f}s"
            )
            stage_str = f" [{stage}]" if stage else ""
            line = f"  {elapsed:>8s}  {type_}{stage_str}  {message or ''}"
            print(line)
            if show_data and data:
                # Indented compact JSON on the next line for readability.
                try:
                    parsed = _json.loads(data)
                    rendered = _json.dumps(parsed, separators=(",", ":"))
                    if len(rendered) > 200:
                        rendered = rendered[:197] + "..."
                    print(f"             ↳ {rendered}")
                except (ValueError, TypeError):
                    print(f"             ↳ {data[:200]}")
    finally:
        conn.close()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """DEPRECATED — use `cmd_daemon` (the `daemon` subcommand) instead."""
    logger.warning("`serve` is deprecated; use `job-search daemon`. Aliasing.")
    return cmd_daemon(args)


def cmd_daemon(args: argparse.Namespace) -> int:
    """Start the long-lived daemon (scheduler + web UI).

    Runs under a single asyncio loop. The scheduler fires `Pipeline.run()` on
    a clock-aligned cadence; the web UI is served by uvicorn from the same
    process. Ctrl+C or SIGTERM shuts down cleanly.
    """
    import asyncio

    config_path = getattr(args, "config", None)
    try:
        config = load_config(config_path)
    except (yaml.YAMLError, OSError, ValueError) as e:
        logger.error(
            "Failed to load config %s at daemon startup: %s — starting with "
            "defaults; the daemon will re-read and record config failures per run.",
            config_path,
            e,
        )
        config = {}

    # Apply the testing-only interval override if present.
    interval_seconds = getattr(args, "interval_seconds", None)
    if interval_seconds is not None:
        config.setdefault("scheduler", {})["interval_seconds"] = interval_seconds
        config.setdefault("scheduler", {})["interval_hours"] = 0  # unused when interval_seconds is set

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8185)

    print(f"Starting daemon at http://{host}:{port}")
    print("Press Ctrl+C to stop.")

    from src.daemon import serve_daemon

    asyncio.run(
        serve_daemon(
            host=host,
            port=port,
            config=config,
            config_path=config_path,
            db_path=getattr(args, "db_path", None),
        )
    )
    return 0


# --- dispatcher + parser --------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="jobsearch",
        description="Job Search — GICS Classification + Enrichment",
    )

    # Global options (apply to all subcommands; flat-flag back-compat uses these).
    parser.add_argument("--config", "-c", help="Config file path")

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    # --- run (also reachable via flat flags for back-compat) ---
    run_p = subparsers.add_parser("run", help="Run the full pipeline")
    run_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    run_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: database.path from config.yaml)",
    )
    run_p.add_argument("--hours-old", "-t", type=int, help="Max age in hours")
    run_p.add_argument("--limit", "-n", type=int, help="Results per term")
    run_p.add_argument("--no-ai", action="store_true", help="Skip AI (scrape + store only)")
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run (no DB writes, no notifications)",
    )
    run_p.add_argument(
        "--backfill",
        action="store_true",
        help="Re-classify active jobs that have gics_code=NULL or 0",
    )
    run_p.add_argument(
        "--max-llm-calls",
        type=int,
        default=0,
        help=(
            "LLM call budget: a job gets all of its multi-pass calls or none; "
            "a job skipped for budget is left 'unknown' for retry (0 = no cap)"
        ),
    )

    # --- replay (stub for W6, full impl later) ---
    replay_p = subparsers.add_parser(
        "replay", help="Re-classify a job or set of jobs (WIP)"
    )
    replay_p.add_argument("--job-id", help="Re-classify a single job by id")
    replay_p.add_argument("--where", help="SQL WHERE clause to select jobs")
    replay_p.add_argument(
        "--all", action="store_true", dest="all_", help="Replay every job"
    )

    # --- status ---
    status_p = subparsers.add_parser("status", help="Show last run + totals")
    status_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    status_p.add_argument(
        "--format",
        choices=["json", "table"],
        default="table",
        help="Output format (default: table)",
    )
    status_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: from config.yaml or data/jobs.db)",
    )

    # --- migrate (with nested subcommands schema | config) ---
    migrate_p = subparsers.add_parser("migrate", help="Run migrations")
    migrate_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    migrate_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: database.path from config.yaml)",
    )
    migrate_sub = migrate_p.add_subparsers(dest="migrate_command", metavar="WHAT")
    migrate_schema_p = migrate_sub.add_parser(
        "schema", help="Apply DB schema migrations (idempotent)"
    )
    migrate_schema_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    migrate_schema_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: database.path from config.yaml)",
    )

    # --- vacuum (manual maintenance; stop the daemon first) ---
    vacuum_p = subparsers.add_parser(
        "vacuum",
        help="Checkpoint the WAL and VACUUM the DB (stop the daemon first)",
    )
    vacuum_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    vacuum_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: from config.yaml or data/jobs.db)",
    )

    # --- logs (read-only view of run_log events) ---
    logs_p = subparsers.add_parser(
        "logs", help="Show structured events for a pipeline run"
    )
    logs_p.add_argument(
        "run_id", type=int, nargs="?", default=None,
        help="Run id to inspect. Pass --last to use the most recent run.",
    )
    logs_p.add_argument(
        "--last", action="store_true",
        help="Show the most recent run (overrides run_id positional).",
    )
    logs_p.add_argument(
        "--no-data", action="store_true",
        help="Hide the JSON `data` blob in each event row.",
    )
    logs_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    logs_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: from config.yaml or data/jobs.db)",
    )

    # --- daemon (long-lived scheduler + web UI) ---
    daemon_p = subparsers.add_parser(
        "daemon", help="Start the long-lived daemon (scheduler + web UI)"
    )
    daemon_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    daemon_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: database.path from config.yaml)",
    )
    daemon_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    daemon_p.add_argument("--port", type=int, default=8185, help="Bind port (default: 8185)")
    daemon_p.add_argument(
        "--interval-seconds",
        type=int,
        default=None,
        help="Override scheduler interval to N seconds (testing only)",
    )

    # --- serve (DEPRECATED — aliases to daemon with a warning) ---
    serve_p = subparsers.add_parser(
        "serve", help="DEPRECATED — use `daemon` instead"
    )
    serve_p.add_argument("--config", "-c", default=argparse.SUPPRESS, help="Config file path")
    serve_p.add_argument(
        "--db-path",
        default=argparse.SUPPRESS,
        help="Override DB path (default: database.path from config.yaml)",
    )
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8185, help="Bind port")

    return parser



def _dispatch_migrate(args: argparse.Namespace) -> int:
    """Inner dispatcher for `migrate schema`."""
    sub = getattr(args, "migrate_command", None)
    if sub == "schema":
        db_path = _resolve_db_path_for_args(args)
        # setup_database creates a fresh DB with the base schema, WAL mode and
        # FK enforcement before the idempotent v2+ migrations run.
        conn = setup_database(db_path)
        try:
            return cmd_migrate_schema(conn, args)
        finally:
            conn.close()
    print("migrate: must specify 'schema' (try `jobsearch migrate --help`)")
    return 2

# Registry of subcommand handlers. Keys match args.command.
_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "run": cmd_run,
    "replay": cmd_replay,
    "status": cmd_status,
    "vacuum": cmd_vacuum,
    "logs": cmd_logs,
    "migrate": _dispatch_migrate,
    "serve": cmd_serve,
    "daemon": cmd_daemon,
}


def dispatch(
    args: argparse.Namespace,
    handlers: dict[str, Callable[[argparse.Namespace], int]] | None = None,
    fallback: Callable[[argparse.Namespace], int] | None = None,
) -> int:
    """Route parsed args to the right handler.

    Used by tests to inject mock handlers. In production, main() calls this
    with the module-level _HANDLERS dict.

    Returns the handler's return code. If args.command is unknown and no
    fallback is provided, returns 2 (usage error).
    """
    if handlers is None:
        handlers = _HANDLERS
    handler = handlers.get(args.command)
    if handler is None:
        if fallback is not None:
            return fallback(args)
        print(f"Unknown command: {getattr(args, 'command', None)!r}")
        return 2
    return handler(args)


def _is_subcommand(token: str) -> bool:
    """Return True if `token` is a known subcommand name (for back-compat routing)."""
    return token in {"run", "replay", "status", "vacuum", "logs", "migrate", "serve", "daemon"}


def _parse_with_back_compat(argv: list[str]) -> argparse.Namespace:
    """Parse argv, routing flat flags to `run` when no subcommand is present.

    Existing cron scripts use `jobsearch --backfill --config X` (no subcommand).
    We detect this case by looking for a subcommand token before any flag
    that would be consumed by `run`.

    Note: argparse subparsers consume argv[0] as a subcommand choice (not as
    a program name), so we must strip it before parsing or injecting. The
    parser's `prog` is used for usage messages regardless.
    """
    parser = build_parser()
    args_only = argv[1:]  # strip program name

    if not args_only:
        return parser.parse_args(args_only)

    # If the first non-flag token is a known subcommand, parse normally.
    for token in args_only:
        if token.startswith("-"):
            continue
        if _is_subcommand(token):
            # Subcommand detected — parse with argv[0] stripped so the
            # subparsers don't try to match the program name.
            return parser.parse_args(args_only)

    # Otherwise, inject "run" so flat flags route through the run subparser.
    # Strip argv[0] first (subparsers consume it as a subcommand choice).
    return parser.parse_args(["run", *args_only])


def main(argv: list[str] | None = None) -> int:
    """Top-level CLI entry point. Returns a process exit code."""
    if argv is None:
        argv = sys.argv
    if len(argv) <= 1:
        build_parser().print_help()
        return 2
    args = _parse_with_back_compat(argv)
    return dispatch(args)


if __name__ == "__main__":
    sys.exit(main())
