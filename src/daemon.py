"""Long-lived job-search daemon.

The daemon is a SINGLE process that owns:
  - The pipeline scheduler (clock-aligned, UTC-anchored, overlap-protected).
  - The FastAPI web UI (uvicorn, served via the same asyncio loop).

Why a single process:
  - Single writer to data/jobs.db (the scheduler holds the only `Pipeline.run`
    in flight at any time; the web UI is read-only).
  - The `/run` endpoint can call the same in-process `Pipeline` instead of
    spawning `uv run job-search run` as a subprocess (simpler, faster,
    no PID file, no detached process group).
  - One asyncio loop, one set of signal handlers, one shutdown path.

Cadence:
  - Slots land on `:00` UTC at `interval_hours`-spaced offsets
    (default: every 4h at 00, 04, 08, 12, 16, 20 UTC).
  - For `--interval-seconds N` (testing), slots are `now + N` so the first
    slot fires almost immediately.

Pipeline integration:
  - `Pipeline.run()` is sync. We wrap it in `loop.run_in_executor(None, ...)`
    so the event loop is never blocked while a pipeline run is in flight.
  - Daemon runs do NOT use `RunTracker` (that's the CLI path that writes to
    the `runs` table for `job-search status`). Failures are logged and the
    scheduler moves on to the next slot.
"""
from __future__ import annotations

import asyncio
import logging
import math
import signal
import traceback
import urllib.parse
import urllib.request

from src.http_retry import _request_with_retry
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import yaml

# Already loaded by cli.py when run via `job-search`; idempotent when also called here.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logger = logging.getLogger(__name__)

# Module-level stop event, shared across scheduler_loop and serve_daemon.
# Created lazily via _get_stop_event() so the module works even before the
# asyncio loop is running.
_stop_event: asyncio.Event | None = None


# --- Hot-reloadable config ---------------------------------------------------
#
# The daemon re-reads config.yaml at the start of EVERY run (scheduled or
# manual /run) so config edits take effect without restarting the process.
# On a validation failure we keep the last-good config, fail the run, log
# loudly, and send a Telegram notification so the operator finds out
# immediately rather than at the next daily digest.

_CONFIG_ERROR_HISTORY_LIMIT = 5


class ConfigStore:
    """Owns the live config dict; reloads from disk on demand.

    Thread-safety: `load()` is the only mutator and is called only from
    the executor thread that runs the pipeline (one at a time, gated by
    the scheduler). Readers (the web UI's `/run` endpoint, etc.) either
    call `load()` themselves to get the freshest copy or use `peek()` for
    a non-mutating snapshot.
    """

    def __init__(self, config_path: Path) -> None:
        self._path = config_path
        self._current: dict[str, Any] = {}
        self._last_loaded_mtime_ns: int = 0
        self._recent_errors: list[str] = []

    @property
    def path(self) -> Path:
        return self._path

    def peek(self) -> dict[str, Any]:
        """Return the last-good config dict without touching disk."""
        return self._current

    def load(self) -> dict[str, Any]:
        """Re-read config.yaml, validate, and atomically swap in.

        On any failure (file missing, YAML broken, schema invalid): keep
        `self._current` unchanged, log + record the error, notify
        Telegram, and re-raise. Callers should treat the raised exception
        as "skip this run, config is broken on disk".
        """
        try:
            raw = self._path.read_text(encoding="utf-8")
            data = yaml.safe_load(raw)
        except FileNotFoundError:
            self._record_error(f"config.yaml not found at {self._path}")
            raise
        except (yaml.YAMLError, OSError) as e:
            self._record_error(f"failed to read/parse config.yaml: {e}")
            raise

        if not isinstance(data, dict):
            self._record_error(
                f"config.yaml root must be a mapping, got {type(data).__name__}"
            )
            raise ValueError("config.yaml root is not a mapping")

        # Late import: validate_config pulls in the full config schema +
        # downstream pydantic models. Keep it local so the daemon module
        # stays cheap to import.
        from src.config import validate_config

        # Structural check: require the same top-level keys the CLI's
        # load_config default returns. validate_config itself is lenient
        # (most fields are optional), but the pipeline needs these to be
        # present to behave usefully — otherwise an edit that accidentally
        # drops `search:` would silently fall back to the hard-coded
        # defaults inside pipeline.py, which is exactly the kind of
        # "edit didn't take effect" surprise the user is trying to avoid.
        required_top_level = ("search", "scrapers", "database", "ai")
        missing = [k for k in required_top_level if not isinstance(data.get(k), dict)]
        if missing:
            msg = f"config.yaml is missing required top-level mapping(s): {missing}"
            self._record_error(msg)
            raise ValueError(msg)

        try:
            validated = validate_config(data, no_ai=False)
        except ValueError as e:
            self._record_error(f"config.yaml validation failed: {e}")
            raise

        # Success: swap in the new dict, clear error history, remember mtime.
        self._current = data
        try:
            self._last_loaded_mtime_ns = self._path.stat().st_mtime_ns
        except OSError:
            pass
        if self._recent_errors:
            logger.info(
                "Daemon: config.yaml reloaded successfully after %d prior error(s)",
                len(self._recent_errors),
            )
            self._recent_errors.clear()
        else:
            logger.info("Daemon: config.yaml reloaded from %s", self._path)
        return self._current

    def _record_error(self, message: str) -> None:
        """Log the error, append to in-memory history, and ping Telegram.

        The in-memory history is only used for the success-after-failure
        log line; it is not surfaced in the UI.
        """
        logger.error("Daemon: %s (keeping last-good config)", message)
        self._recent_errors.append(message)
        if len(self._recent_errors) > _CONFIG_ERROR_HISTORY_LIMIT:
            self._recent_errors = self._recent_errors[-_CONFIG_ERROR_HISTORY_LIMIT:]
        self._notify_telegram_error(message)

    @staticmethod
    def _notify_telegram_error(message: str) -> None:
        """Best-effort Telegram ping on config validation failure.

        Never raises — Telegram is observability, not part of the run path.
        Mirrors the same env-var + HTTP shape as src.telegram.notify_telegram
        so the operator gets a real-time ping in the cron channel.
        """
        import os

        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = os.environ.get("TELEGRAM_CRON_CHANNEL", "")
        if not token or not chat_id:
            logger.warning(
                "Daemon: skipping Telegram config-error ping "
                "(TELEGRAM_BOT_TOKEN/TELEGRAM_CRON_CHANNEL not set)"
            )
            return

        text = (
            "<b>job-search daemon: config error</b>\n\n"
            "The on-disk config.yaml is invalid. The run was skipped and the "
            "last-good config is still in use.\n\n"
            f"<pre>{message}</pre>\n\n"
            "Fix the file and the next scheduled run (or a manual /run) will "
            "pick it up automatically."
        )
        # Defensive HTML escape for the message body — the validator's error
        # text could in principle contain <, >, & if a user puts those in
        # a string field.
        text = (
            text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        # Restore the tags we just escaped; the body content is already
        # escaped above.
        text = text.replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>")
        text = text.replace("&lt;pre&gt;", "<pre>").replace("&lt;/pre&gt;", "</pre>")

        data = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        }).encode()
        try:
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data=data, method="POST",
            )
            _request_with_retry(req, timeout=10, logger=logger)
        except Exception as e:  # noqa: BLE001
            logger.error("Daemon: Telegram config-error ping failed: %s", e)


def _get_stop_event() -> asyncio.Event:
    global _stop_event
    if _stop_event is None:
        _stop_event = asyncio.Event()
    return _stop_event


class Scheduler:
    """Clock-aligned, UTC-anchored pipeline scheduler with overlap protection.

    State machine (per slot):
        idle   → start_run() → running → finish → idle (advance to next slot)
        any    → request_shutdown() → stop_requested → no more runs accepted

    The scheduler is stored on `app.state.scheduler` so FastAPI routes can
    introspect it (is a run in flight? when is the next slot?).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        scheduler_cfg = config.get("scheduler", {}) or {}
        self._interval_hours: float = float(scheduler_cfg.get("interval_hours", 4))
        self._enabled: bool = bool(scheduler_cfg.get("enabled", True))
        # For tests: if --interval-seconds was passed, we use a per-second cadence.
        self._interval_seconds: float | None = scheduler_cfg.get("interval_seconds")

        self._run_in_flight: bool = False
        self._stop_requested: bool = False
        self._last_slot: datetime | None = None
        self._next_run_at: datetime | None = None
        self._current_future: asyncio.Future[None] | None = None

    # --- introspection -------------------------------------------------------

    def is_running(self) -> bool:
        """True iff a pipeline run is currently executing."""
        return self._run_in_flight

    def is_stop_requested(self) -> bool:
        """True iff the scheduler has been told to shut down (no more slots)."""
        return self._stop_requested

    def is_enabled(self) -> bool:
        """True iff the scheduler will fire on its own (vs. waiting for /run)."""
        return self._enabled

    def next_run_at(self) -> datetime | None:
        """Wall-clock time of the next slot (UTC). None if shutdown was requested."""
        return self._next_run_at

    def state(self) -> str:
        """Short label for the UI/health endpoint."""
        if self._stop_requested:
            return "stopped"
        if self._run_in_flight:
            return "running"
        return "idle"

    # --- cadence -------------------------------------------------------------

    def next_slot(self, now: datetime | None = None) -> datetime:
        """Compute the next scheduled slot at or after `now` (UTC).

        For interval_hours (e.g. 4): slots land on 00, 04, 08, 12, 16, 20 UTC.
        For interval_seconds (testing): every slot is `now + interval_seconds`.

        Returns a tz-aware datetime in UTC.
        """
        if self._interval_seconds is not None:
            base = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
            return base + timedelta(seconds=self._interval_seconds)

        now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        interval = self._interval_hours
        midnight = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        seconds_since = (now_utc - midnight).total_seconds()
        # math.ceil so a slot at exactly 04:00:00 returns the NEXT slot
        # (04:00 already fired).
        slot_index = math.ceil(seconds_since / (interval * 3600))
        slot = midnight + timedelta(hours=interval * slot_index)
        if slot <= now_utc:
            slot += timedelta(hours=interval)
        return slot

    # --- lifecycle -----------------------------------------------------------

    def start_run(self) -> bool:
        """Mark that a run is starting.

        Returns True if the slot was claimed, False if a run is already in
        flight OR if shutdown was requested (the caller should 409 in both cases).
        """
        if self._run_in_flight or self._stop_requested:
            return False
        self._run_in_flight = True
        return True

    def finish_run(self) -> None:
        """Mark that a run has completed (success or failure)."""
        self._run_in_flight = False
        self._current_future = None
        self._last_slot = self._next_run_at
        # Advance the schedule.
        if self._interval_seconds is not None:
            self._next_run_at = self.next_slot()
        else:
            # Anchor to the slot we just fired, not "now", so back-to-back
            # runs land at the right multiples even if a run ran long.
            anchor = self._last_slot or datetime.now(timezone.utc)
            self._next_run_at = self.next_slot(anchor)

    def request_shutdown(self) -> None:
        """Stop accepting new runs and cancel the current one if any.

        Idempotent. The scheduler loop will exit on its next iteration.
        """
        if self._stop_requested:
            return
        self._stop_requested = True
        fut = self._current_future
        if fut is not None and not fut.done():
            fut.cancel()
        logger.info("Scheduler: shutdown requested")


# --- The sync callable that runs the pipeline -------------------------------


def _make_sync_run(config_store: ConfigStore) -> Callable[[], None]:
    """Build the sync callable used by both the scheduler and `/run`.

    Wrapped with `loop.run_in_executor` from `scheduler_loop` and from the
    `/run` endpoint so it never blocks the event loop.

    Daemon runs use `RunTracker` so they appear in the dashboard's run
    history. Failures are recorded with an error message; the scheduler
    moves on to the next slot.

    The callable re-reads config.yaml on every invocation via
    `config_store.load()`. If the on-disk config is invalid we skip the
    run — the store keeps the last-good config and a Telegram ping has
    already been sent by `ConfigStore._record_error`.
    """
    from src.pipeline import Pipeline

    # db_path is needed for RunTracker — pinned to the default location
    # rather than the (possibly broken) in-config path, so a bad
    # `database.path` in the new config can't lose our writer.
    db_path = str(
        Path(__file__).resolve().parent.parent / "data" / "jobs.db"
    )

    def _sync_run() -> None:
        logger.info("Daemon: pipeline run starting")
        try:
            config = config_store.load()
        except (ValueError, OSError) as e:
            # ConfigStore already logged + notified Telegram. Just record
            # the skip in the run history so it shows up in the dashboard.
            logger.error("Daemon: skipping run due to config error: %s", e)
            try:
                from src.observability import RunTracker

                with RunTracker(db_path) as tracker:
                    # Reuse the existing error column — __exit__ will
                    # persist it as a failed run so the dashboard shows
                    # the skip with a clear message.
                    tracker.error = f"config error: {e}"
            except Exception as tracker_err:  # noqa: BLE001
                logger.error("Daemon: RunTracker skip-record failed: %s", tracker_err)
            return

        from src.config import validate_config

        try:
            validated = validate_config(config, no_ai=False)
        except ValueError as e:
            # Schema-level validation slipped past ConfigStore.load (it
            # already called validate_config). Defensive double-check.
            logger.error("Daemon: config validation failed: %s", e)
            return

        # pipeline.run() opens its own connection via setup_database, which
        # is idempotent. RunTracker writes its own row on exit (success or
        # failure) via a separate connection, so daemon runs appear in the
        # dashboard's run history.
        from src.observability import RunTracker

        try:
            with RunTracker(db_path) as tracker:
                # The RunLogger writes to run_log tied to the tracker's run_id.
                # It's created inside pipeline.run() after the DB connection is
                # established, so it shares the same connection as the pipeline.
                pipeline = Pipeline(
                    config=config,
                    validated=validated,
                    no_ai=False,
                    dry_run=False,
                    backfill=False,
                    tracker=tracker,
                )
                pipeline.run(run_id=tracker.id)
        except Exception as e:  # noqa: BLE001 — we want to log everything
            logger.error(f"Daemon: pipeline run failed: {e}")
            logger.debug(traceback.format_exc())
        else:
            logger.info("Daemon: pipeline run finished")

        # Failure alerting (AGENTS.md W7): one Telegram ping per streak of
        # CONSECUTIVE_FAILURE_THRESHOLD failed runs. `should_alert` existed
        # but had no caller, so this alert never actually fired.
        try:
            from src.observability import maybe_send_failure_alert
            if maybe_send_failure_alert(db_path):
                logger.warning("Daemon: consecutive-failure alert sent")
        except Exception:  # noqa: BLE001 — alerting must never break the daemon
            logger.exception("Daemon: consecutive-failure check failed")

    return _sync_run


# --- The async scheduler loop ----------------------------------------------


async def scheduler_loop(
    scheduler: Scheduler,
    run_cb: Callable[[], None],
) -> None:
    """Async loop that fires `run_cb` on every scheduled slot.

    Behavior:
      - Sleep until the next slot.
      - Claim the slot via `start_run()` (returns False if already running —
        we just skip and reschedule, which is the overlap-protection path).
      - Dispatch `run_cb` via `loop.run_in_executor(None, run_cb)` so the
        event loop stays responsive.
      - Call `finish_run()` after the executor returns (or is cancelled).
      - On `request_shutdown()`, exit cleanly.
    """
    loop = asyncio.get_running_loop()
    stop_event = _get_stop_event()
    scheduler._next_run_at = scheduler.next_slot()

    if not scheduler.is_enabled():
        logger.info(
            f"Scheduler disabled (config). Waiting for manual /run. "
            f"Next slot (unused): {scheduler._next_run_at.isoformat()}"
        )

    while not scheduler.is_stop_requested():
        if not scheduler.is_enabled():
            # Idle wait: re-check enabled state every 30s in case config is
            # reloaded or a manual /run triggers `start_run()`.
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=30)
            except asyncio.TimeoutError:
                pass
            continue

        now = datetime.now(timezone.utc)
        slot = scheduler.next_slot(now)
        scheduler._next_run_at = slot

        if scheduler.is_stop_requested():
            break

        wait = (slot - now).total_seconds()
        if wait > 0:
            logger.info(f"Scheduler: next slot at {slot.isoformat()} (in {wait:.1f}s)")
            try:
                # We shield the stop-event wait so it isn't cancelled by the
                # current-future cancellation path — it's a different concern.
                await asyncio.wait_for(stop_event.wait(), timeout=wait)
                # If we get here without TimeoutError, the stop event fired.
                break
            except asyncio.TimeoutError:
                pass

        if scheduler.is_stop_requested():
            break

        # Claim the slot. If a run is already in flight, skip this slot.
        if not scheduler.start_run():
            logger.warning(
                "Scheduler: previous run still in flight; skipping slot"
            )
            # Reschedule from "now" so we don't keep checking within the same
            # second.
            await asyncio.sleep(1)
            scheduler._next_run_at = scheduler.next_slot()
            continue

        logger.info(f"Scheduler: firing slot at {slot.isoformat()}")
        fut: asyncio.Future[None] = loop.run_in_executor(None, run_cb)
        scheduler._current_future = fut
        try:
            await fut
        except asyncio.CancelledError:
            logger.warning("Scheduler: run cancelled (shutdown)")
        except Exception as e:  # noqa: BLE001 — run_cb is sync; this guards the await
            logger.error(f"Scheduler: executor raised: {e}")
        finally:
            scheduler.finish_run()

    logger.info("Scheduler loop exited")


# --- Top-level daemon coroutine --------------------------------------------


async def serve_daemon(
    host: str = "127.0.0.1",
    port: int = 8185,
    config: dict[str, Any] | None = None,
) -> None:
    """Start the FastAPI app + scheduler under a single asyncio loop.

    Blocks until SIGINT/SIGTERM. Returns cleanly on either signal.
    """
    if config is None:
        config = {}

    # Lazy imports — the daemon is an optional entry point; don't pay the
    # import cost for users of the rest of the codebase.
    import uvicorn

    from src.db import apply_v2_migrations, setup_database
    from src.serve import create_app

    # 1. Make sure the DB exists + has the v2 schema before anything else.
    db_path = str(
        Path(__file__).resolve().parent.parent
        / config.get("database", {}).get("path", "data/jobs.db")
    )
    try:
        conn = setup_database(db_path)
        apply_v2_migrations(conn)
        conn.close()
    except Exception as e:  # noqa: BLE001
        logger.error(f"Daemon: DB setup failed: {e}")
        # Continue — web UI still useful for inspecting what we have.

    # 2. Build the FastAPI app and stash the scheduler on its state.
    app = create_app(db_path=db_path)
    scheduler = Scheduler(config)

    # ConfigStore owns the live config dict and reloads config.yaml at
    # the start of every run. The store is the source of truth for both
    # the scheduler and the /run endpoint, so an edit to config.yaml
    # takes effect on the next run with no daemon restart required.
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    config_store = ConfigStore(config_path)
    # Best-effort initial load so the in-memory copy matches disk on
    # startup. If the on-disk file is bad at boot, the daemon still
    # starts (web UI works) and the operator gets a Telegram ping on
    # the first scheduled run that fails.
    try:
        config_store.load()
    except (ValueError, OSError) as e:
        logger.error(
            "Daemon: initial config load failed: %s — daemon will keep "
            "running and retry on every run",
            e,
        )

    app.state.scheduler = scheduler
    app.state._config_store = config_store  # /run endpoint reads this

    # 3. Build the sync pipeline callable (one per daemon lifetime). The
    # callable re-reads config on every invocation via the store.
    run_cb = _make_sync_run(config_store)

    # 4. Wire signal handlers on the running loop.
    loop = asyncio.get_running_loop()
    stop_event = _get_stop_event()

    def _request_stop(signum: int) -> None:
        logger.info(f"Daemon: received signal {signum}, shutting down")
        scheduler.request_shutdown()
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, sig)
        except (NotImplementedError, RuntimeError):
            # Windows / nested loops — fall back to default signal handling.
            logger.warning(f"Daemon: could not install signal handler for {sig}")

    # 5. Start uvicorn (cooperates with the loop) and the scheduler task.
    uconfig = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        access_log=True,
    )
    uvicorn_server = uvicorn.Server(uconfig)

    scheduler_task = asyncio.create_task(
        scheduler_loop(scheduler, run_cb),
        name="job-search-scheduler",
    )

    serve_task = asyncio.create_task(uvicorn_server.serve(), name="uvicorn")

    logger.info(f"Daemon: serving on http://{host}:{port}")

    # Wait for either uvicorn to exit or for a shutdown signal.
    done, pending = await asyncio.wait(
        [
            serve_task,
            scheduler_task,
            asyncio.create_task(stop_event.wait(), name="stop"),
        ],
        return_when=asyncio.FIRST_COMPLETED,
    )

    # Cancel whatever is still running so we exit cleanly.
    for t in pending:
        t.cancel()
    for t in pending:
        try:
            await t
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass

    # Belt + suspenders: tell uvicorn to stop if it's still alive.
    uvicorn_server.should_exit = True

    logger.info("Daemon: shut down cleanly")
