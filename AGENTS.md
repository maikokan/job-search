# AGENTS.md

## What this is

`job-search` — Python 3.10+ CLI that scrapes LinkedIn via `python-jobspy`,
classifies each job's company against GICS codes with an OpenAI-compatible
LLM, gates by role relevance, enriches matches, and notifies on Telegram.

Pipeline: `scrape -> reject-word/location/blocked-company filter -> multi-pass
LLM classify -> aggregate -> enrich -> Telegram`. Each classification pass
judges GICS code + role relevance (fit) in ONE LLM call; 3 passes
(`DEFAULT_N_PASSES` in `src/multi_pass.py`) are aggregated by
`aggregate_verdicts` into notify/reject/uncertain. Matches are sent to
Telegram immediately; UNKNOWN-code jobs are batched into a once-per-day
digest (dedup via `data/.last_unknowns_digest.json`, sent by local date,
not tied to run cadence).

Long-lived daemon with clock-aligned scheduling (UTC-anchored on `:00`;
current `config.yaml` sets `interval_hours: 2.0`). Logs to stdout/journald.

## Entry points

- **Daemon:** `src/daemon.py` — long-lived process that runs the pipeline on
  a schedule AND serves the FastAPI web UI on port `8185`. **Primary runtime.**
  Holds the only `Pipeline.run` in flight (scheduler + `/run` are both gated);
  the UI's write routes (settings, applications, companies, ratings,
  reclassify/replay, `/run`, `/run/stop`) all go through the same SQLite
  connection with `busy_timeout`.
- **CLI:** `src/cli.py` — subcommands `daemon`, `run`, `replay`, `status`,
  `logs`, `migrate`. `serve` is deprecated (aliases to `daemon` with warning).
  Back-compat: flat flags without a subcommand route to `run` for cron scripts.
- **Pipeline:** `src/pipeline.py` — thin orchestrator wiring scrape ->
  classify -> enrich -> notify. Classification is delegated to `orchestrate.py`.
- **Classification:** `src/orchestrate.py` (`classify_and_persist`) ->
  `src/multi_pass.py` (`classify_multi_pass`) -> `src/gics.py` (`llm_call`).
- **Web UI:** `src/serve.py` — FastAPI app mounted by `serve_daemon` in
  `daemon.py`. All routes (`/`, `/jobs`, `/jobs/{id}`, `/jobs/{id}/reclassify`,
  `/jobs/{id}/replay`, `/jobs/{id}/rating`, `/jobs/{id}/application/{...}`,
  `/applications`, `/runs`, `/ui`, `/settings`, `/run`, `/run/stop`,
  `/api/jobs`, `/api/runs`, `/api/runs/{id}/events`, `/api/events`,
  `/jobs/export.csv`, `/jobs/export.json`, `/companies`, `/api/companies`,
  `/companies/{id}/star|unstar|block|unblock|merge|aliases`, `/health`) live
  in one file.

## Setup

```bash
uv sync                              # installs runtime deps into .venv
cp .env.example .env                 # fill TELEGRAM_BOT_TOKEN, TELEGRAM_CRON_CHANNEL
```

The LLM API key (`OPENAI_API_KEY`) is read by the LLM proxy at
`http://localhost:20128/v1/chat/completions` (set in `config.yaml` under
`ai.endpoint`). Treat the API key as read-only — never commit `.env`.

`install.sh` is a one-shot VPS setup: installs `uv`, runs `uv sync`, drops a
systemd unit at `/etc/systemd/system/job-search.service` (running `job-search
daemon` as root, journald logging), and bash completions. Edit `.env` and
`systemctl start job-search` to finish.

## Runtime config

- `config.yaml` — search terms, locations, reject words, desired GICS list,
  rejected GICS list (currently unconsumed by code; see
  `.slim/deepwork/rejected_gics_removal.md`), classification thresholds,
  scheduler interval, DB path, **per-status prune retention +
  `database.prune.interval_hours`**. Edit freely; the daemon re-reads it per
  cycle via `ConfigStore.load()` (`src/daemon.py`). On parse failure the
  daemon keeps the last-good config and notifies Telegram.
- `profile.yaml` — LLM judgment pivots that nudge classification behavior
  (e.g. parent vs. subsidiary GICS preference). Loaded by `src/profile.py`.
- LLM **prompts live as code** in `src/gics.py`, not
  in config. To change a prompt, edit the Python module.
- `cli.py` calls `load_dotenv(.env)` at import time so `api_key_env` lookups
  resolve before config validation. Idempotent; safe to re-import.

## Common commands

```bash
uv run job-search daemon                              # scheduler + web UI on :8185
uv run job-search daemon --interval-seconds 36        # test mode: run every 36s
uv run job-search run                                 # one-shot pipeline (no scheduler)
uv run job-search run --hours-old 48                  # tighter window
uv run job-search run --no-ai --dry-run               # scrape + filter only
uv run job-search run --max-llm-calls N               # cap LLM usage per run
uv run job-search run --backfill                      # re-classify active jobs with gics_code NULL/0
uv run job-search replay --job-id ID                  # re-classify one job
uv run job-search replay --where "company LIKE 'X%'"  # re-classify a set
uv run job-search status                              # last run + DB totals (table)
uv run job-search status --format json                # machine-readable
uv run job-search logs --last                         # show events from most recent run
uv run job-search logs 42                             # show events for run id 42
uv run job-search migrate schema                      # apply DB schema migrations (idempotent)
```

There is no `tests/` directory and no dev-dep group in `pyproject.toml` —
no `pytest`, no `ruff`, no `mypy` to run. Manual verification only.

## Web UI

FastAPI/uvicorn served by the daemon at `http://127.0.0.1:8185` (host/port
overridable via `daemon --host --port`). Pages: dashboard (`/`), jobs table
(`/jobs`) with GICS column browser loaded from `data/gics_reference.csv`, job
detail (`/jobs/{id}`), runs (`/runs` -> `/ui`), quick-settings form
(`/settings` -> POST `/settings/quick`).

Manual control: `POST /run` starts a one-shot `Pipeline.run()` in the daemon
process (wrapped in `run_in_executor`); `POST /run/stop` requests a graceful
shutdown after the current run. Reclassify one job: `POST /jobs/{id}/reclassify`.
Replay one job through the LLM: `POST /jobs/{id}/replay`.

The daemon's web UI is the only HTTP interface. There is no `sqlite-web` on
`:8081` — ignore that claim if it appears in older docs.

## Directory layout

```
config.yaml, profile.yaml, pyproject.toml, uv.lock, .env
install.sh                            # one-shot VPS setup + systemd unit
data/
  jobs.db                             # SQLite, gitignored (~30 MB, schema v11)
  gics_reference.csv                  # GICS sector -> industry lookup, committed
src/
  cli.py                              # subcommand parser + handlers
  daemon.py                           # scheduler loop + serve_daemon
  serve.py                            # FastAPI app + Jinja2 templates
  pipeline.py                         # thin pipeline orchestrator
  orchestrate.py                      # classify_and_persist (multi-pass + aggregate)
  multi_pass.py                       # classify_multi_pass
  gics.py                             # LLM prompts (as code)
  classification_models.py            # pydantic models for verdicts/decisions
  scrape.py, enrich.py, telegram.py   # pipeline stages
  observability.py                    # RunTracker + consecutive-failure alerting
  db.py                               # connection, migrations (SCHEMA_VERSION=11), helpers
  config.py, profile.py               # config + profile loaders
  http_retry.py                       # POST retry/backoff helper
  static/styles.css                   # web UI styles
```

No `tests/`, `scripts/`, or `docs/` in the runtime tree. Historical session
notes live in `.slim/deepwork/` (gitignored, agent-only).

## DB

SQLite at `data/jobs.db`, schema v11 (`SCHEMA_VERSION = 11` in `src/db.py`).
Migrations live in `src/db.py` (`apply_v2_migrations` is the single applied
function; v3 was a status-vocabulary change; v4 added the `companies` table;
v5 `company_aliases`; v6 `status`/`normalized_name`/`merged_into_id`; v7
`jobs.run_id`; v9 application lifecycle; v10 `jobs.user_rating`;
v11 `jobs.notified_at`).
Migrations run automatically on daemon startup and on `job-search migrate schema`.

Single writer (the daemon pipeline; CLI `run` also opens the DB but should
not run concurrently with the daemon). The web UI's write routes share the
daemon's connection (WAL mode, `busy_timeout`). No replication.
Backup: `cp data/jobs.db elsewhere` — do not introduce Postgres or a vector
DB; workload is ~100 rows/run, <1k rows/day.

The `runs` table is populated by `observability.RunTracker` on every run —
CLI `run`/`replay` and daemon-scheduled runs alike — and is what
`job-search status` reads.

A small key-value `state` table tracks non-job, non-run state. Today it
holds `state.prune.last_run_at` for prune cadence bookkeeping.

`jobs.run_id` (added v7) — FK to `runs.id` ON DELETE SET NULL. Backfilled from
`[started_at, finished_at]` window matching `scraped_at`. Idempotent. New
scrapes write `run_id` explicitly via `Pipeline.run`. Future `/runs/{id}`
queries use this column.

### Pruning

The pipeline prunes at the end of every run, gated by
`database.prune.interval_hours` (default `24`; `0` = every run). When the
clock is due, `db.prune_per_status(...)` deletes jobs by status, also
cascading their `verdicts` and `decisions` rows so FK enforcement doesn't
reject the DELETE:

- `approved` (notified=0 only): deleted when `scraped_at < now - approved_days` (default `365`).
  `notified=1` is never deleted (the user's inbox).
- `rejected`: deleted when `scraped_at < now - rejected_days` (default `30`).
- `unknown`: deleted when `scraped_at < now - unknown_days` (default `90`).

Per-status days accept three values:
- positive N → delete jobs with `scraped_at < now - N days`
- 0 → delete immediately on every prune (clear eligible rows each run)
- -1 → never prune that status

The dashboard shows the current DB size (`data/jobs.db` + `-wal` + `-shm`)
as a card on `/ui`.

### Companies

`companies` table: id, name, key, normalized_name, status
('normal'|'blocked'|'starred'), merged_into_id (soft-delete audit FK),
scrape_count, first_seen_at, last_seen_at. `jobs.company_id` FK ON DELETE
SET NULL; `jobs.company_key` indexed. Backfill is part of the v4 migration
and runs on every daemon start (idempotent). The `/companies` tab surfaces
the table with per-status tabs (Normal, Starred, Blocked, All); the detail
page at `/companies/{id}` exposes star/unstar/block/unblock, aliases, and
manual merge.

Schema v5 adds `company_aliases(raw_name PK, company_id FK)` for manual merging.
`_normalize_company_key` is internal — the alias table is the user-facing surface.
Schema v6 adds `merged_into_id` (soft-delete audit) and `normalized_name`
(search/AI-merge surface), replaces `article` with `status` (normal|blocked|starred).

### Applications

User-driven application lifecycle, parallel to `jobs.status` (which is the
pipeline's classification outcome). The two lifecycles are independent:
a job can be `jobs.status='rejected'` (LLM said no fit) AND
`application_status='offered'` (user applied anyway and got an offer).

States: `none` (default) → `applied` → `rejected` / `offered` / `ghosted`.
Re-engagement: any terminal state → `applied` clears `responded_at` and
sets a new `applied_at`. Reset: any state → `none` clears both dates.

Schema v9 adds `jobs.application_status` (TEXT DEFAULT 'none'),
`jobs.applied_at` (TEXT), `jobs.responded_at` (TEXT), plus indexes on
`application_status` and `applied_at`. Stored in `jobs` (1:1) rather than
a separate table; follows the same pattern as `user_note`/`user_note_at`.

**Dates are date-only.** `applied_at` and `responded_at` store `YYYY-MM-DD`
(no time component). The `<input type="date">` form fields always submit
date-only values; the default fallback when the user submits blank is
today's date (`datetime.date.today()`). Legacy rows that previously held
ISO datetimes were truncated to the date portion by a one-shot SQL
migration (`substr(col, 1, 10)` for any value containing `T`).

The `/applications` sidebar tab lists all tracked jobs (default filter
`tracked` hides `none`). Lifecycle actions are POST routes at
`/jobs/{id}/application/{applied|rejected|offered|none}` — these paths
use the **target state name**, not the action verb (matching the template
form actions and `set_application_status` keys).

**Auto-ghosted sweep.** `ghost_stale_applications(conn, *, ghosted_after_days)`
runs at the end of every pipeline run, gated by `database.prune.interval_hours`
(same cadence as prune). Promotes `applied` rows where `applied_at < now - N`
to `ghosted`. `responded_at` stays NULL (ghosted means no human response, not
a rejection). Default N is `database.application.ghosted_after_days: 30` (0 disables).

**Prune exemption.** Any `application_status` other than `none` (or NULL)
protects a row from `prune_per_status` regardless of `jobs.status`,
`scraped_at`, or `notified`. This is a hard rule — tracked applications
persist until the user explicitly clears them via the `/applications` page
or the action strip on the job detail page. To re-enable normal pruning
for a row, click `Clear` (a `data-confirm`-gated native confirm dialog
asks before the destructive submit) on the application row.

**Edit dates.** The job detail page exposes two date inputs in an
`Edit dates` section (visible whenever `application_status != 'none'`).
Each form field (`applied_at` / `responded_at`) accepts `YYYY-MM-DD` —
empty string clears to NULL, missing field leaves the column unchanged.
The route is `POST /jobs/{id}/application/dates`, backed by
`db.set_application_dates` which enforces `responded_at >= applied_at`
and rejects invalid date formats. The action strip's date input also
backdates the row when a state transition is submitted (`applied_at`
for the `applied` route, `responded_at` for `rejected`/`offered`).

**Concurrency.** Application POST routes open a fresh RW connection with
`PRAGMA busy_timeout = 5000` so rapid clicks during a pipeline run don't
fail. The daemon is the single writer; the routes use SQLite's WAL mode
for concurrent reads (the web UI uses `?mode=ro`).

## Gotchas

- **Empty `desired_gics` silently disables classification.** The pipeline
  guard is `if not self.no_ai and desired_gics:` —
  an empty list is falsy, so the LLM block is skipped and every job falls
  into the no-AI `matched` branch with `gics_code=None`. Symptom: `LLM=0,
  rej=0` and `unknown` jobs piling up in the DB. The `/settings` form
  submits whatever's in the `desired_gics` textarea (default = empty);
  selecting columns in the GICS browser is what populates it. If users
  report a flood of irrelevant jobs, check this first.
- **Stray `:memory:` file:** If a sqlite3 connection string ever resolves to
  `:memory:` relative to cwd, it materializes as a 70kB file named `:memory:`
  in cwd. Gitignored but ugly. Always use an absolute path or a `file:` URI
  for SQLite connections.
- **LLM proxy at localhost:20128:** Configured in `config.yaml`, not `.env`.
  If the proxy is down, scrapes succeed but classification hangs/fails —
  check the proxy before debugging classification logic.
- **No dev dependencies in `pyproject.toml`:** ruff, mypy, pytest, hypothesis,
  httpx, sqlite-web were removed. To reinstall (for editing the codebase),
  restore a `[dependency-groups] dev` block and re-run `uv sync`. There is
  no `tests/` directory to point those tools at.
- **Daemon overlap protection:** The scheduler skips a slot if the previous
  pipeline run is still in flight. No concurrent runs; `/run` is also gated
  by `_run_in_flight`.
- **Telegram HTML escaping:** Scraped titles/companies are HTML-escaped
  before injection into Telegram messages. If you add new Telegram
  formatting, use `_escape_html()` from `src/telegram.py`.
- **`rejected_gics` in config.yaml is currently unconsumed:** the gate only
  uses `desired_gics`. The denylist removal is tracked in
  `.slim/deepwork/rejected_gics_removal.md` (WIP). Do not add new code that
  reads it without checking that plan first.
- **RunTracker on both paths:** `job-search run` (and the CLI `replay`
  subcommand) wrap execution in `RunTracker`. The daemon also writes a
  `runs` row + per-stage `run_log` events for every scheduled run; check
  `/api/runs/{id}/events` for the per-event timeline. The `runs` table is
  read by `/status`, `/ui`, and `/runs/{id}`.
- **Three consecutive failed runs trigger a Telegram alert** (W7): see
  `observability.check_consecutive_failures` /
  `maybe_send_failure_alert` and `CONSECUTIVE_FAILURE_THRESHOLD`. The alert
  is sent by `observability.maybe_send_failure_alert`, called by the daemon
  after every run and by `cmd_run`; it fires **at most once per streak** and
  re-arms after a productive run (`state.alert.failure.active`). A run with
  no error and `llm_calls_made = 0` is *neutral* (it did no classification
  work) and is skipped by the streak counter — only a productive success
  resets it. Without that rule a 7-week notify outage stayed invisible
  because empty scrapes kept resetting the counter.
- **`runs.error` stores a traceback.** The first line is still
  `"<ExceptionType>: <message>"` (SQL groupings and `/status` depend on it);
  up to 8 frames of traceback follow on the next lines, capped at 4000 chars.
  The runs pages render only the first line (`serve._error_title`) — the
  templates have autoescape off, and a frame like `File "<string>"` would
  otherwise break out of a `title=` attribute.
- **`RunLogger` writes through the pipeline's connection.** An event emitted
  inside an uncommitted transaction is rolled back with it, which is why
  failing runs had no `notify.*` events. `pipeline.run` commits right before
  the notify stage. Threads must not write to it directly — use
  `ThreadSafeRunLogger` (as `scrape.search_all` and `multi_pass` do) and
  `flush()` from the owning thread.
- **Run-event counts vs DB totals can diverge briefly.** New `jobs_rejected`
  / `jobs_uncertain` / `llm_calls_made` come from the in-process `RunTracker`
  at run end. The DB is updated inside the same transaction, so the
  divergence is only intra-run. If you see a permanent mismatch, suspect a
  failed commit during the prune step.
- **Companies backfill is one-time but the v4 migration re-runs it on every
  daemon start; `INSERT OR IGNORE` keeps it idempotent.** If a company ever
  gets renamed, its normalized key stays the same and the old key's row is
  re-used — `name = excluded.name` on the upsert updates the display name
  only. Blocking a company sets `status='blocked'`; the filter gate
  in `pipeline.filter()` rejects new scrapes of that key with
  `rejection_reason='company_blocked'`. Existing rows are never
   re-classified by the gate, so removing the block later won't
   retroactively restore jobs.
- **Jinja2 autoescape is template-scoped on the new `/companies` page.**
  The rest of the codebase does not enable autoescape. A company name
  containing HTML metacharacters will be escaped on `/companies` but not
  on older pages. Don't rely on autoescape elsewhere; escape
  user-supplied strings explicitly (e.g. `markupsafe.escape`) or scope
  each new page's `Environment(autoescape=True, ...)` individually.
- **Manual company merge via aliases.** The `company_aliases` table maps a
  scraped raw name to a canonical `companies.id`. Add aliases from
  `/companies/{id}`. Future scrapes of that raw name fold into the canonical
  company. To merge an existing duplicate, use `/companies/{id}/merge` which
  moves jobs and adds an alias. The blacklist gate respects aliases: aliasing
  a blacklisted name to a non-blacklisted company still rejects at the gate
  (the underlying company status is checked, not the alias). `merged_into_id`
  is an audit column — the current merge route hard-deletes the source, but
  the column is ready for future soft-delete flows.
- **Status: normal|blocked|starred. Starred is a subcategory of normal.**
  `?status=normal` (the default tab) includes both normal + starred. Use
  `?status=starred` to filter only starred. `/companies/{id}/star` only
  fires when current status='normal'; `block` fires from normal OR starred;
  `unblock` fires from blocked. The transition rules are enforced by
  `set_company_status` in `src/db.py`.

## When editing code

- Prompts in `src/gics.py` — touch with care; they
  encode the classification contract.
- Classification flow: `pipeline.py` -> `orchestrate.classify_and_persist`
  -> `multi_pass.classify_multi_pass` -> `gics.llm_call`. The pipeline is
  a thin orchestrator; the classification logic lives in
  `orchestrate.py` + `multi_pass.py`. Don't add classification logic to
  `pipeline.py`.
- DB schema changes: add a migration block in `src/db.py`'s
  `apply_v2_migrations`, bump `SCHEMA_VERSION`, and ensure it's idempotent
  (re-running on an already-migrated DB must be a no-op).
- New CLI flags go in `src/cli.py`. Match the existing `--flag-name` style.
  Register the handler in the `_HANDLERS` dict at the bottom of the file.
- New web UI routes go in `src/serve.py` (`create_app`). Templates are
  inline Jinja2 in that file; styles go in `src/static/styles.css`.
- LLM HTTP calls should go through `src/http_retry.py` for backoff.
- The spec source of truth referenced in code comments
  (`docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md`) does not
  live in this repo. Treat code as the spec.
