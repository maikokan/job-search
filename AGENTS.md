# AGENTS.md

> Read this before changing anything. Every claim here was checked against the
> code in this tree. If you find a claim that no longer holds, fix it in the
> same commit as the change that broke it — a doc that lies is worse than no
> doc. `IMPROVEMENTS.md` holds the measured evidence and the ranked backlog.

## What this is

`job-search` — a Python 3.10+ service that scrapes LinkedIn via
`python-jobspy`, classifies each job's company against GICS sub-industry
codes and judges role relevance/fit with an OpenAI-compatible LLM, enriches
matches, and notifies on Telegram. It runs as a long-lived daemon with a
built-in scheduler and a web UI.

Pipeline: `scrape -> dedup -> deterministic hints -> description backfill
-> one-pass LLM classify -> aggregate -> enrich -> Telegram -> ghost sweep
-> prune`. The deterministic `filter()` stage **does not drop jobs**: it
annotates `_title_reject_hints`, `_location_hint` and `_company_blocked`
for the LLM prompt. Every new deduped job goes to LLM judgment. The LLM is
the semantic judge for role relevance, seniority, location, sales scope and
custom filters; a blocked-company hint rejects sales/agency roles but allows
genuine non-sales finance roles. `desired_gics` is preference/context only,
never a rejection or notification gate; classification runs whenever AI is
configured (model + endpoint), even with an empty `desired_gics`.

Each classification pass judges the GICS code, role relevance and fit in
ONE LLM call. `classification.n_passes` (production: 1) votes are aggregated
by `aggregate_verdicts` into notify / reject / uncertain. With one pass, a
contradictory verdict (`fit=yes` with `role_relevant=false`), an abstention
(`fit=maybe`/missing), a missing role call, or low confidence (<0.65 in
either fit or GICS) proactively escalates by two extra passes (three total,
temperature 0.7). GICS codes are validated against
`data/gics_reference.csv`; evidence quotes for custom filters must be
grounded in the posting's title/description; the prompt treats postings as
untrusted data, never instructions. `classification.batch_size`
(production: 50) puts fifty jobs in one call, sharing the system prompt; the
prompt numbers items from `[0]`. The batch parser maps 0-based indices
(falling back to response order only when every item omits an index) and
accepts a 1-based response only when it is a complete, duplicate-free
permutation of `1..N`; partial/ambiguous/duplicate mappings leave that job
undecided so it retries. The batch output budget scales to 30.5k tokens at
fifty jobs; the model accepts 1M context and ~393k completion tokens.
`uncertain` is terminal and goes to the once-only review digest, not back
into the requeue loop; only rows with no decision are requeued.

Long-lived daemon with clock-aligned scheduling (UTC-anchored on `:00`;
`config.yaml` sets `interval_hours: 2.0`). Logs to stdout/journald.

## Entry points

- **Daemon:** `src/daemon.py` — long-lived process that runs the pipeline on a
  schedule AND serves the FastAPI web UI on `127.0.0.1:8185`. **Primary
  runtime.** It holds the only in-process scheduler; the scheduler skips a
  slot if the previous run is still in flight or the cross-process run lock
  is held. `ConfigStore` supports a custom `config_path`, re-reads config
  before every run, and reloads `scheduler.*` on file mtime changes. A YAML
  or validation error keeps the last-good config, notifies Telegram, and is
  recorded as a failed run.
- **CLI:** `src/cli.py` — subcommands `run`, `replay`, `status`, `migrate
  schema`, `vacuum`, `logs`, `daemon`, and `serve` (deprecated, aliases
  `daemon` with a warning). Back-compat: flat flags without a subcommand
  route to `run`. `replay` is a **stub** that prints "not yet implemented"
  and returns 0. `--db-path` is accepted by `run`, `daemon`, `serve`,
  `status`, `vacuum`, `logs` and `migrate`; `--config` is honored by all of
  those (`status`/`vacuum`/`logs`/`migrate` included). `resolve_db_path()`
  in `src/config.py` is the single precedence rule: `--db-path`, then
  `database.path` resolved against the project root, then
  `<project_root>/data/jobs.db`. `src/__main__.py` raises
  `SystemExit(main())` so `python -m src` propagates non-zero exit codes.
- **Run lock:** `src/run_lock.py` provides a cross-process advisory `flock`
  at `<db_dir>/job-search.run.lock` (override with `JOB_SEARCH_RUN_LOCK`).
  CLI `run`, the daemon scheduler, and the web UI's manual-run path all use
  it; a busy lock refuses/skips rather than opening a second writer.
- **Pipeline:** `src/pipeline.py` — the stage graph and the transaction
  boundary. Classification is delegated to `orchestrate.py`.
- **Classification:** `src/orchestrate.py` (`classify_and_persist`) ->
  `src/multi_pass.py` (`classify_multi_pass` for one job,
  `classify_multi_pass_batch` for chunks) -> `src/gics.py` (`llm_call`).
  Vote logic lives in `src/classification_models.py` (`aggregate_verdicts`) and
  nowhere else.
- **Web UI:** `src/serve.py` — the FastAPI app, mounted by `serve_daemon` in
  `daemon.py`; `create_app(db_path, config_path)` takes explicit paths.
  **16 routes, all in that one file:**
  pages `GET /`, `/jobs`, `/jobs/{id}`, `/runs`, `/runs/{id}`, `/ui`,
  `/settings`; writes `POST /jobs/{id}/replay`, `/settings/save`,
  `/settings/quick`, `/run`, `/run/stop`; JSON `GET /api/jobs`, `/api/runs`,
  `/status`, `/health`.
  There is **no** `/companies`, `/applications`, `/jobs/{id}/rating`,
  `/jobs/export.csv` or `/api/events` route — see "DB layer without a UI"
  below.

## Setup

```bash
uv sync                              # runtime + dev deps into .venv
cp .env.example .env                 # fill OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CRON_CHANNEL
```

The LLM API key (`OPENAI_API_KEY`) is read by the OpenAI-compatible endpoint
in `config.yaml` (`ai.endpoint`). The shipped config pins
`deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214, canonical
`deepseek/deepseek-v4.1-flash-1214`) on the OpenCode Go gateway
(`https://opencode.ai/inference/go/openai/v1/chat/completions`); OpenRouter
and a local proxy at `http://localhost:20128/v1/chat/completions` also work
if `ai.model`/`ai.endpoint` are changed to match (the proxy needs the full
model id, `deepinfra/deepseek-ai/DeepSeek-V4.1-Flash-1017`). **Nothing in this
repo starts that proxy.** Treat the key as read-only: never commit `.env`.

Before every daemon run the scheduler requires both `ai.model` and
`ai.endpoint` and sends one 1024-token canary (`gics.model_canary`). Missing
either value or a canary failure records a failed run and skips the cycle.
The budget is deliberately 1024, not 64 or 256: reasoning models spend the
whole smaller budget thinking and return empty content (Muse Spark used ~380
reasoning tokens on the trivial probe; 64/256 returned nothing). Set
`OPENROUTER_REFERER` in `.env` if you want your own attribution URL; the
committed default is a neutral placeholder.

`install.sh` is a one-shot VPS setup: installs `uv`, runs `uv sync`, drops a
systemd unit at `/etc/systemd/system/job-search.service` (running `job-search
daemon` **as root**, journald logging), and updated bash completions
(including `run`/`daemon` `--config` and `--db-path`). Edit `.env` and
`systemctl start job-search` to finish. Package version is `1.4.0`.

**Deploy order for a dependency or venv change** — the daemon holds the
already-imported modules, so a venv swap does not reach it until it
restarts, and `uv run` inside a running process can re-resolve the
environment underneath it:

```bash
systemctl stop job-search
uv sync --frozen
uv run job-search run --hours-old 6      # canary: scrape + classify only
uv run job-search logs --last             # read the canary's events
systemctl start job-search
curl -s http://127.0.0.1:8185/health
```

Do it in the gap right after a scheduled run, never at `:00`.

`scripts/remediate_jobs.py` is the offline existing-data cleanup path
(`--dry-run`, then `--apply --workers N --batch-size N` with the daemon
stopped and a WAL-safe backup taken). Deterministic rules only cover explicit
user rules (stale non-notify approvals, title reject words, obvious sales
titles, explicit Cantonese/>5-year quotes) and write a `remediation-v1`
decision row; everything borderline is rejudged with the current v5 prompt and
filters concurrently. It never sends Telegram: recovered rejects get
`notified=1`/`notified_at=NULL`, uncertain outcomes are kept visible without a
review digest. Reports live under `/root/job-search-backups/`. The 2026-12-26
run left 2,311 approved / 10,877 rejected / 636 unknown with zero unprocessed
remediation candidates and only 11 deliberate override mismatches.

## Runtime config

- `config.yaml` — search terms, locations, reject words, `filters` (free-text
  custom exclusions judged by the LLM; the shipped config has three rules:
  Cantonese requirement, more than 5 years experience, and a sales/
  client-acquisition exclusion that preserves sales-support finance roles),
  desired GICS list (20 shipped codes; preference/context only, never a gate),
  classification settings (`n_passes`, `batch_size`,
  `requeue_max_age_days`), `ai.enrich_batch_size` (validated as an integer
  1..50; enrich defensively coerces invalid values to 5 and clamps the range),
  `scrapers.linkedin_fetch_description`
  (production: false = lazy descriptions; pages are fetched before
  classification up to `scrapers.description_backfill_max`, default 200),
  `scrapers.proxies` (forwarded to search and page reads), scheduler
  interval, DB path, per-status prune retention, application ghost policy.
  Edit freely; the daemon re-reads and re-validates it before every cycle via
  `ConfigStore.load()` (`src/daemon.py`) and reloads `scheduler.*` on file
  changes. On a parse or validation error the daemon keeps the last-good
  config, notifies Telegram, and records a failed run.
- `profile.yaml` — LLM judgment pivots (e.g. parent vs. subsidiary GICS
  preference). Loaded by `src/profile.py`; it is prompt context only, never a
  filter.
- LLM **prompts live as code** in `src/gics.py` and `src/enrich.py`, not in
  config. The classification prompt version is
  `multipass-v5-<8-char filter hash>` (`classification_prompt_version`), so
  editing the filter list starts fresh verdict/decision rows; bump the
  version you pass for any other prompt change. The version is part of the
  `verdicts` uniqueness key and of the OpenAI prompt-cache prefix.
- `src/cli.py` calls `load_dotenv(.env)` at import time so `api_key_env`
  lookups resolve before config validation. Idempotent; safe to re-import.

**Every key in `config.yaml` must be read by code.** Retired keys were
removed from the shipped config and settings page because they did nothing:
`classification.confidence_threshold`, `classification.description_max_chars`,
`classification.reclassify_unknowns`, `notifications.*`, `rejected_gics`,
`database.retention_days`, `ai.classify_batch_size` are not parsed by
`validate_config`. `search.is_remote` is still read and passed to JobSpy
(LinkedIn ignores it) but is not exposed in the settings form;
`database.prune.warn_size_mb` is parsed/range-checked into `PruneConfig` but
unused. Do not reintroduce a control without a consumer.

## Common commands

```bash
uv run job-search daemon                              # scheduler + web UI on :8185
uv run job-search daemon --config /path/c.yaml --db-path /path/jobs.db
uv run job-search daemon --interval-seconds 36        # test mode: run every 36s
uv run job-search run                                 # one-shot pipeline (no scheduler)
uv run job-search run --hours-old 48                  # tighter window
uv run job-search run --no-ai --dry-run               # scrape + hints only, no DB writes
uv run job-search run --max-llm-calls N               # cap LLM calls per run
uv run job-search run --backfill                      # re-classify approved rows with gics_code NULL
uv run job-search status                              # last run + DB totals (table)
uv run job-search status --format json                # machine-readable
uv run job-search logs --last                         # events from the most recent run
uv run job-search logs 42                             # events for run id 42
uv run job-search migrate schema                      # apply DB migrations (idempotent)
uv run job-search migrate schema --config c.yaml --db-path x.db
uv run job-search vacuum                              # checkpoint + VACUUM (stop the daemon first)
uv run pytest                                         # the test suite
uv run ruff check src/ tests/                         # lint (config in pyproject.toml)
uv run mypy src/                                      # types
```

`--max-llm-calls` is per-batch all-or-none: a batch (or a single job when
`batch_size=1`) gets all `n_passes` calls or none (escalation needs its two
extra slots too). A partial vote would be counted as unanimous by the
aggregator. `--dry-run` is strictly side-effect free: it does not setup or
migrate the configured DB, create `RunTracker`/`runs`/`run_log` rows, send a
failure alert, acquire/create the run-lock file, classify, notify, fetch
descriptions, or run ghost sweep/prune. `Pipeline.run` gives the dry-run flow
a temporary SQLite file for its schema instead of opening the configured DB.
A normal (non-dry) CLI `run` holds the cross-process run lock for its whole
lifetime; if another run holds it, the process exits 1 without touching the
DB.

## Web UI

FastAPI/uvicorn served by the daemon at `http://127.0.0.1:8185` (host/port
overridable via `daemon --host --port`). Templates live in `src/templates/`
(one file per page plus a shared sidebar) and are rendered by a Jinja
`Environment(loader=FileSystemLoader(...), autoescape=True)` created per app
in `src/serve.py`. **Autoescape is on** — escape user data explicitly
(`markupsafe.escape`) if you must inject markup, and never mark scraped
strings safe. The stylesheet is `src/static/styles.css` and is the single
source: it is mounted at `/static` and referenced with a `<link>`. Do not
inline a copy of it.

**The jobs page is inbox-first.** `/` and `/jobs` default to
`status=approved`; the newest-100 list used to be ~90% rejected rows. The tabs
are Inbox / Rejected / Needs review / All jobs. Supported query parameters:
`q` (title, company, industry, location), `status` (`approved` default,
`rejected`, `unknown`, `all`), `notified` (`1`/`0`, approved only), `fit_min`
(`6`/`8`, approved only), `sort` (`newest`, `fit`, `company`), and `page`
(50 rows/page). Unknown values fall back to the defaults rather than 400.

**Translate the database, don't expose it.** `gics_name(code)` turns an
eight-digit sub-industry code into the CSV's name; `rejection_label` turns
`aggregated_reject` / `gics_not_desired` / `company_blocked` /
`rule_violation` into plain English. Job rows carry `gics_name`, `rejection_label`, `job_type_label`,
`fit_bars` and `is_new` computed in `serve._job_dict`. Keep new UI fields on
that path rather than re-deriving them in templates.

**Run state and health are not just `finished_at IS NULL`.** An unfinished
row at most 45 minutes old is `running`; an older one is `interrupted` (the
writer died, the daemon restarted, or `setup_database`'s orphan adoption did
not reach it yet; `setup_database` adopts rows older than 45 minutes, matching
`observability.reconcile_orphan_runs` and the UI stale window). The
dashboard's counters use the last **successful** run, not the last completed
one, so a zero-work orphan does not blank them; the latest failed run gets
its own notice. The sidebar shows a scheduled run as "Scheduled run" and
deliberately offers **no Stop button** — `/run/stop` can only terminate the
manual subprocess. `GET /health` reports `degraded` with reasons (schema
behind, last run failed, stale unfinished run) and its `running` field is
true when either the manual subprocess or the scheduler is running.
`GET /status` returns a redacted config summary (model, endpoint, GICS codes
and counts, search terms, location count — never the API key), last run and
consecutive-failure count.

**Run detail is `/runs/{id}`.** It shows the run's counters, per-stage
timings (from `runs.*_ms`, falling back to `run_log` while a stage is in
flight), and the chronological `run_log` event stream with JSON payloads
turned into one-line summaries (`scrape.term`, `classify.job` including the
job title and GICS name, `notify.*`, `metric`, …). Malformed JSON and
non-object event payloads are guarded and rendered safely. While a run is
`running` the page refreshes itself every 5 seconds; a small script keeps the
event-log scroll position. The event stream is capped at 1000 rows for
display and the page reports the true total. `run_log` grows to ~86k rows; do
not SELECT it without a `run_id` filter.

**Settings is tabbed** (`?tab=search|filters|llm|industries|advanced`, default
search). Tabs are client-side with a server-selected initial tab; without JS
all panels render. The quick form includes the LLM controls that have real
consumers: `ai.model`, `ai.endpoint`, `ai.enrich_batch_size`,
`classification.n_passes`, `classification.batch_size` and
`classification.requeue_max_age_days`; missing/invalid numeric settings fall
back to defaults (`hours_old` 24, `results_per_term` 50, `n_passes` uses
`DEFAULT_N_PASSES` 3 and `batch_size` uses `DEFAULT_BATCH_SIZE` 1, matching
config defaults). Numeric fields are validated before the first write, so a
bad value cannot leave a half-saved config. Quick-settings writes are applied
once atomically (temp file + replace). `_load_config_dict_checked` distinguishes
a missing file from a malformed one; a malformed existing `config.yaml` renders
an error and is left untouched rather than overwritten with an empty dict.
List textareas are newline-separated only, so `Tokyo, Japan` stays
one location; the GICS picker field splits codes on commas or newlines.
The GICS picker builds DOM nodes with `textContent` (no `innerHTML`) so a
hostile saved code cannot inject markup. The API key is read from
`ai.api_key_env` (default `OPENAI_API_KEY`) in `.env` and is never an
editable config field. Group and industry names come from
`data/gics_hierarchy.csv`; sub-industry names and definitions stay in
`data/gics_reference.csv`.

**Design system.** Spacing is a 4px grid (`--space-1` … `--space-10`),
surfaces are 10px radius, controls 6px radius and 32px high (28px small), and
the type scale is 11/12/13/15/17/19/22/24/28px. Use the tokens; sub-10px
values are optical fixes only (icon gaps, dot sizes, tag padding). Templates
must not use inline `style=` (there is a test for it); put layout in
`styles.css`. Shared surfaces use the same `16px 20px` padding, table cells
`12px 16px`, notices `12px 16px`, and sections are separated by 32px.

Manual control:

- `POST /run` spawns a **detached subprocess** (`sys.executable -m src run
  --config … --db-path …`, its own process group) and returns 303. It refuses
  with **409** when a manual run is already alive, the daemon's scheduler is
  running, or the cross-process run lock is held — a second pipeline would
  mean two writers on one SQLite file. The child receives the app's configured
  `config_path` and `db_path` explicitly rather than falling back to defaults.
- `POST /run/stop` sends SIGTERM to that process group, escalating to SIGKILL
  after 5 s. It only affects the manual subprocess, never a scheduled run.
- `POST /jobs/{id}/replay` is a **stub**: it validates the job exists and
  returns 202 `{"note": "replay not implemented yet"}`. It does not
  re-classify anything. The job detail page deliberately **does not expose
  it**; a button that navigated to raw JSON was worse than no button.
- `POST /settings/save` writes raw `config.yaml` / `profile.yaml`;
  `POST /settings/quick` writes the individual quick-settings fields. Both
  write to disk; the daemon picks the change up on its next run and the
  scheduler reloads `scheduler.*` changes without a restart.
- **CSRF guard:** middleware rejects cross-origin `POST`/`PUT`/`PATCH`/
  `DELETE` requests with 403 by comparing `Origin`/`Referer` host to the
  request `Host`. Missing headers are allowed so curl/tests work. There is
  still no authentication; keep it bound to `127.0.0.1`.

All web reads use a read-only SQLite connection (`file:…?mode=ro`), so a page
load never blocks the writer. The daemon pipeline is the single long-lived
writer; any CLI/manual `run` is serialized by the cross-process run lock.
`--dry-run` is strictly side-effect free (no DB setup/migration, run rows,
failure alert, run-lock file, writes, LLM/Telegram, description fetch, ghost
sweep or prune); `Pipeline.run` uses a temporary SQLite file for schema.

The daemon's web UI is the only HTTP interface. There is no `sqlite-web` on
`:8081` — ignore that claim if it appears in older docs.

## Directory layout

```
config.yaml, profile.yaml, pyproject.toml, uv.lock, .env
CHANGELOG.md                           # release history (current 1.4.0)
install.sh                            # one-shot VPS setup + systemd unit
IMPROVEMENTS.md                        # measured evidence + ranked backlog
scripts/remediate_jobs.py              # round-1 remediation (deterministic + LLM)
scripts/remediate_round2.py            # residual cleanup + deterministic FP recovery
data/
  jobs.db                             # SQLite, gitignored (~120 MB, schema v14)
  gics_reference.csv                  # GICS sub-industry names + definitions
  gics_hierarchy.csv                  # GICS sectors/groups/industries (names, parents)
src/
  __main__.py                         # python -m src -> SystemExit(main())
  cli.py                              # subcommand parser + handlers
  daemon.py                           # scheduler loop + serve_daemon + ConfigStore
  serve.py                            # FastAPI app + routes + template env
  templates/                          # Jinja templates (one per page)
  static/styles.css                   # the only stylesheet
  pipeline.py                         # the stage graph + transaction boundary
  orchestrate.py                      # classify_and_persist
  multi_pass.py                       # classify_multi_pass (parallel passes)
  gics.py                             # LLM prompts (as code) + llm_call
  classification_models.py            # Verdict/Decision + aggregate_verdicts
  scrape.py, enrich.py, telegram.py   # pipeline stages
  observability.py                    # RunTracker + RunLogger + failure alerting
  run_lock.py                         # cross-process advisory flock for writers
  db.py                               # connection, migrations (SCHEMA_VERSION=14), helpers
  config.py, profile.py               # config + profile loaders + resolve_db_path
  http_retry.py                       # POST retry/backoff helper
tests/                                # pytest suite (see below)
```

`.slim/deepwork/` holds design notes from past sessions (gitignored for git,
visible to agents). Historical session notes only — not code.

## Tests

`tests/` exists and is the safety net: `uv run pytest` (the dev group is
installed by `uv sync`). Current state: **584 passed, 8 xfailed**;
`ruff check src/ tests/` and `mypy src/` are clean.

Eight tests are `xfail(strict=False, reason="…")`: each records a capability
the codebase no longer has:
- legacy `rejections.db` import (`test_migrate_rejections`,
  `test_no_duplicate_migration`);
- `ValidatedConfig.rejected_gics` (`test_rejected_gics_extracted`);
- `migrate config` subcommand / `cmd_migrate_config`
  (`test_build_parser_has_migrate_config_subcommand`,
  `test_migrate_config_delegates_to_script`);
- `classify_gics_batch` (`test_batches_of_n`);
- fail-open `role_relevant` default (`test_missing_role_relevant_defaults_true`);
- `disambiguate_low_confidence_jobs`
  (`test_disambiguation_verifies_low_confidence`; low confidence now triggers
  proactive escalation).

`strict=False` means a revived feature shows up as XPASS. **Do not xfail a
test to make the suite green** — fix the test or report the defect.

Tests use `tmp_path` (and temp config files / a sandboxed config root for the
settings routes); `tests/test_cli.py` and `tests/test_serve.py` do not write
the live `/opt/job-search/config.yaml`, and the manual-run spawn test mocks
`subprocess.Popen`. Recent coverage includes dry-run touching no DB, atomic
config-write failure, malformed-config quick-save refusal, unusable-AI
refusal, quiet-run requeue, alias blocked hints/canonical dedup, strict/empty
evidence grounding, failed-escalation budget, `enrich_batch_size` validation,
advisory-lock 409 on `/run`, and v14 stale-key repair. Note that
`setup_database(':memory:')` creates a real file named `:memory:` in the cwd —
use a path under `tmp_path`.

## DB

SQLite at `data/jobs.db`, schema v14 (`SCHEMA_VERSION = 14` in `src/db.py`).
Migrations live in `src/db.py`: `apply_v2_migrations` is the single applied
function (v3 was a status-vocabulary change; v4 added the `companies` table;
v5 `company_aliases`; v6 `status`/`normalized_name`/`merged_into_id`; v7
`jobs.run_id`; v9 application lifecycle; v10 `jobs.user_rating`; v11
`jobs.notified_at`; v12 `jobs.notification_pending`; v13
`verdicts.violated_filters` + `decisions.violated_filters`; v14 repairs
merged-company aliases and `jobs.company_key` to the canonical active parent
(following multi-hop merge chains with cycle guards), repairs stale keys on
active canonical companies, and normalizes
`companies.first_seen_at`/`last_seen_at` and `schema_version.applied_at` to
UTC `YYYY-MM-DD HH:MM:SS`, enforcing `last_seen_at >= first_seen_at`). They
run automatically on daemon startup and on `job-search migrate schema`.

`setup_database` also adopts unfinished `runs` rows older than **45 minutes**
as `orphaned: process exited without closing the run` (same threshold as
`observability.ORPHAN_RUN_TIMEOUT_MINUTES` and the UI stale window); finished
runs and rows that already carry an error are untouched. Callers wanting a
strictly read-only open should use a `mode=ro` URI, not `setup_database()`.

`jobs.notification_pending` marks an approved notification waiting to be
delivered (held for a missing body, or left behind by a failed send). The
deferred-delivery pass selects only marked rows, so the 146 historical
`approved` / `notified=0` rows that predate the queue are never re-sent.
A successful send clears the marker; a failed send sets it. 94 of those 146
rows belong to runs that failed after notifying (their delivery state was
rolled back).

**Every version must be stamped in `schema_version` as its block completes.**
A version that is never stamped re-runs on every startup; v6 used to re-run
forever and, once it had dropped the `article` column, raised
`no such column: article` and took the daemon down. When you add a
migration: add the block, stamp it, and gate a new column on **both** the
stamp and `PRAGMA table_info` (the v11 pattern) so a DB that is stamped but
missing the column can still recover. v4 (`company_id`/`company_key`), v7
(`run_id`), v9 (application columns), v10 (`user_rating`), v11
(`notified_at`), v12 (`notification_pending`) and v13
(`violated_filters`) all carry column recovery guards.

Single writer: the daemon pipeline. The CLI `run` also writes; it and the
daemon scheduler share the cross-process `flock` (`src/run_lock.py`) so two
processes cannot write to the same DB concurrently. No replication.

**Backup:** `cp data/jobs.db` is **not** a safe backup — the DB is in WAL mode
and the copy can miss the `-wal` file. Use
`sqlite3 data/jobs.db ".backup out.db"` (or `VACUUM INTO`).

The `runs` table is populated by `observability.RunTracker` on every run —
CLI `run` and daemon-scheduled runs alike — and is what `job-search status`
reads. A small key-value `state` table tracks non-job, non-run state
(`state.prune.last_run_at`, `state.alert.failure.active`).

`jobs.run_id` (v7) — FK to `runs.id` ON DELETE SET NULL. New scrapes write it
explicitly via `Pipeline.run`.

### Pruning

The pipeline runs the ghost sweep and prune in `_finalize()` at the end of
every **normal** run, including the no-match early return and quiet runs
(empty scrape/all duplicates, which still process the undecided requeue/
classify path first); dry-run skips both. The ghost sweep runs every non-dry
run and is not gated by `interval_hours`; prune is gated by
`database.prune.interval_hours` (default `24`; `0` = every run). When the
clock is due, `db.prune_per_status(...)` deletes jobs by status, also
cascading their `verdicts` and `decisions` rows so FK enforcement doesn't
reject the DELETE:

- `notified=1` rows are NEVER deleted for **any** status (approved,
  rejected, unknown, or legacy) — the user's inbox/history is preserved.
- Any non-`none` `application_status` (tracked application) is protected
  regardless of status or age.
- `approved` (not notified/tracked): deleted when
  `scraped_at < now - approved_days` (default `365`).
- `rejected`: deleted when `scraped_at < now - rejected_days` (default `30`).
- `unknown`: deleted when `scraped_at < now - unknown_days` (default `90`).
- Legacy statuses (`active`, `uncertain`) use `unknown_days` and cascade
  their dependent `verdicts`/`decisions` rows too (not a raw delete).
- Orphan `verdicts`/`decisions` rows whose job no longer exists are swept at
  the end.

Per-status days accept three values: positive N → delete jobs older than N
days; `0` → delete immediately on every prune; `-1` → never prune that
status. The shipped `config.yaml` uses a 24 h interval, keeps approved rows
forever (`-1`; notified=1 is the inbox), deletes rejected rows after 90 days
and unknown rows after 180 days. After a prune, reclaim space with
`job-search vacuum` against a **stopped** service; `VACUUM` needs an
exclusive lock and cannot run inside a transaction. The database was ~125 MB
with pruning off; the first 90-day prune removes the bulk of the old rejected
rows.

### Companies

`companies` table: id, name, key, normalized_name, status
('normal'|'blocked'|'starred'|'merged'), merged_into_id (soft-delete audit
FK), scrape_count, first_seen_at, last_seen_at. `jobs.company_id` FK ON
DELETE SET NULL; `jobs.company_key` indexed. The v4 backfill is gated on the
v4 stamp plus table/column checks and does **not** re-run on every daemon
start (column recovery still works if a stamped DB is missing the columns).
`company_aliases(raw_name PK, company_id FK)` (v5) maps a scraped raw name to
a canonical company; `_normalize_company_key` is internal. `scrape_count`
counts distinct job postings observed for the canonical company: re-storing
the same deterministic job id refreshes `last_seen_at` without incrementing,
while direct calls without `job_id` and the alias fast path count as
observations. Timestamps use UTC SQLite `YYYY-MM-DD HH:MM:SS`;
`resolve_canonical_company_id` follows `merged_into_id` chains with a cycle
guard.

Blocking a company sets `status='blocked'`. It is no longer a hard drop:
`pipeline.filter()` resolves aliases/variants to the canonical company and
annotates `_company_blocked=True`, the prompt tells the LLM to reject
sales/agency/commission roles at that company while allowing genuine
non-sales finance roles (actuarial, risk, investment, audit, operations), and
`notify()` does not drop an LLM-approved match. Notification dedup also uses
the canonical company key for alias variants. Existing rows are never
reclassified by the hint, so removing a block later does not retroactively
restore jobs.

### Applications

User-driven application lifecycle, parallel to `jobs.status` (the pipeline's
classification outcome). The two lifecycles are independent: a job can be
`jobs.status='rejected'` (the LLM said no fit) AND
`application_status='offered'` (the user applied anyway and got an offer).

States: `none` (default) → `applied` → `rejected` / `offered` / `ghosted`.
Re-engagement: any terminal state → `applied` clears `responded_at` and sets
a new `applied_at`. Reset: any state → `none` clears both dates.

Schema v9 adds `jobs.application_status` (TEXT DEFAULT 'none'),
`jobs.applied_at` (TEXT), `jobs.responded_at` (TEXT) plus indexes. Stored in
`jobs` (1:1) rather than a separate table.

**Dates are date-only** (`YYYY-MM-DD`, no time component); the default
fallback when a caller supplies none is today's date.

**Auto-ghosted sweep.** `ghost_stale_applications(conn, *,
ghosted_after_days)` runs at the end of every normal (non-dry) pipeline run,
including early returns, and is not gated by `prune.interval_hours`. It
promotes `applied` rows where `applied_at < now - N` to `ghosted`.
`responded_at` stays NULL (ghosted means no human response, not a rejection).
Default N is `database.application.ghosted_after_days: 30` (0 disables).

**Prune exemption.** Any `application_status` other than `none` (or NULL)
protects a row from `prune_per_status` regardless of `jobs.status`,
`scraped_at` or `notified`.

### DB layer without a UI

The `companies` / `company_aliases` / `application_status` / `user_rating`
tables are fully implemented in `src/db.py`, but **no route exposes them**
and the web UI has no page for them. `db.set_application_status` and
`db.set_application_dates` are therefore reachable only from code and tests.
Either build the UI for them or delete the dead schema — carrying both is
what used to make this file and the code disagree.

## Gotchas

- **Custom filters are free-text LLM-judged exclusions, not regexes.**
  `config.yaml:filters` (Settings → Filters tab) is a list of up to 30
  plain-English rules (500 chars each); the shipped config has three: a
  Cantonese requirement, more than 5 years experience, and a sales/
  client-acquisition exclusion that preserves sales-support finance roles.
  `gics.build_classification_prompt(filters)` injects them numbered before the
  output format; the model returns `violated_filters: [{index, evidence}]`,
  and `multi_pass` validates indices against the configured list
  (out-of-range/unknown ids are dropped; with no filters configured every
  violation is dropped). Evidence must be a strict contiguous content-word
  phrase present in the posting's title/description (`evidence_grounded`),
  not a bag-of-words/token overlap; negation words are preserved (so
  "required" cannot match "not required"), CJK quotes match as contiguous
  normalized substrings, ellipsis-separated fragments must each be present
  contiguously, quotes are grounded before the 300-char stored-evidence cut,
  and empty quotes are dropped when source text is present. Hallucinated/ungrounded quotes drop the violation. A match forces
  `fit="no"` in the verdict and
  `aggregate_verdicts` rejects the job with `rejection_reason='rule_violation'`,
  storing the rule + evidence quote in `jobs.rejection_detail` and the JSON
  array in `verdicts`/`decisions`. A 50-job batch uses the same contract.
  `classification_prompt_version(filters)` folds a hash of the filter list
  into `prompt_version` (`multipass-v5-<8-char hash>`), so editing a filter
  starts fresh verdict/decision rows. Rules apply only to newly classified
  jobs; nothing re-runs existing rows. The baseline Stage 3b prompt no longer
  hard-codes an experience-year threshold — that is now a filter line. The
  system prompt also treats the posting as untrusted DATA, never
  instructions, and validates GICS codes against `data/gics_reference.csv`
  (unknown codes become `None`, per the UNKNOWN contract).
- **LLM-first: `desired_gics` does not disable classification or gate
  notifications; missing AI config refuses rather than auto-approving.** The
  pipeline runs classification whenever AI is usable (both `ai.model` and
  `ai.endpoint` configured), even with an empty `desired_gics`. With
  `no_ai=False` and either model or endpoint missing, classification/backfill
  raises a clear `RuntimeError` instead of falling through to the no-AI
  auto-approve path; the daemon likewise requires both and records a failed
  run if either is missing. `validate_config` itself only rejects a non-empty
  `desired_gics` with an empty endpoint (and `--no-ai` off). `desired_gics` is preference/
  context in the prompt, not a rejection gate: a `notify` decision is honored
  regardless of the GICS code, including codes outside the list (the shipped
  list has 20 codes; the UI still renders the historical `gics_not_desired`
  label for old rejected rows). The GICS prompt also judges role relevance
  independently of GICS. Do not reintroduce a code-list gate without
  revisiting the evidence that ~25% of historical notifications were
  finance-adjacent roles outside the list.
- **Deterministic `filter()` only annotates hints; it never drops a job.**
  `_annotate_hints` records `_title_reject_hints` (reject words), `_location_hint`
  (Guangdong outside preferred locations), `_resolved_company_key` and
  `_company_blocked` on the job dict; `filter()` returns the whole list
  unchanged and records hint counts in `last_filter_summary` / `filter.*`
  run-log events. Blocked-company hints resolve aliases/variants to the
  canonical company id/key (`_company_identity`), so a variant of a blocked
  company gets the hint. The prompt includes a HINTS section; the LLM decides
  reject/notify, and `notify()` no longer hard-drops a blocked-company match.
  All new deduped jobs go to the LLM.
- **The UNKNOWN digest branch is unreachable in practice.** The digest splits
  on `gics_code == UNKNOWN_CODE` (the integer `0`), but the LLM answers the
  string `"UNKNOWN"`, which `src/multi_pass.py` maps to `None`. So a job
  whose company could not be classified is still **notified immediately**
  (that is the intended contract) and never reaches the daily digest. The
  digest is retained for the documented sentinel; do not "fix" the routing
  without reading `IMPROVEMENTS.md` §3 item 7.
- **The review digest is the live surface for undecided jobs.** A real
  `uncertain` decision (mostly `fit=maybe`, meaning "could not determine the
  level") is terminal: `_fetch_uncertain_jobs` excludes it, and
  `_drain_pending_review` sends it once through
  `telegram.notify_review_digest` and marks `notified=1`. The state file is
  `data/.last_review_digest.json` (job-id keyed, 30-day TTL), so a job is
  never repeated. Only rows with no decision at all (transport/empty failure)
  are requeued. Do not route `maybe` back into the requeue loop. The digest
  batches whole job blocks (`_batch_review_blocks`), never arbitrary text:
  the generic `split_into_batches` cut an opening `<b>` and Telegram answered
  400 Bad Request on the first 49-job send.
- **JobSpy 1.5.0, LinkedIn only.** `python-jobspy>=1.5.0,<2`; `scrapers.sites`
  stays `[linkedin]`. 1.5.0 adds SEEK/JobsDB and other-board fixes, but they
  are unused. Its LinkedIn change that matters here is one warning per
  unreadable job page in `df.attrs["warnings"]`; `_surface_board_diagnostics`
  caps those at 10 per site per term, counts them in
  `scrape.description_warnings`, and sets
  `stats.description_rate_limited`. Blocked/403/authwall/captcha/checkpoint
  search errors (and `unexpected page with no jobs`) mark a term
  failed/degraded rather than a quiet day; a search-level throttle also sets
  `description_rate_limited` so page backfill waits for the next run.
  `fetch_linkedin_description` raises `DescriptionRateLimited` on a blocked/
  rate-limited page (including JobSpy warnings) so the backfill stops instead
  of hammering the wall. Configured `scrapers.proxies` are forwarded to both
  the search and description fetches.
- **Descriptions are lazy and classification is description-first.**
  `linkedin_fetch_description: false`; the search returns cards, and
  `backfill_missing_descriptions` fetches missing descriptions before
  classification up to `scrapers.description_backfill_max` (default 200,
  `DESCRIPTION_BACKFILL_MAX`). A search-level 429 sets
  `scrape_stats.description_rate_limited`; the post-scrape backfill is then
  skipped (page reads are usually blocked after the search burst) and new jobs
  are deferred. At the START of every non-dry run, before the next scrape,
  `_prefetch_requeued_descriptions` fetches descriptions for requeued unknown
  jobs while the page-read quota is fresh (up to the configured cap), commits
  them, and emits `classify.requeue_description_backfill`; classification
  after the scrape then consumes those refreshed rows. `fetch_linkedin_description`
  raises `DescriptionRateLimited` for 429/rate-limit and `DescriptionBlocked`
  for 403/authwall/redirect pages; the backfill skips individual blocked/
  rate-limited pages and continues (one bad posting must not starve the queue),
  stopping after 3 consecutive rate-limited pages or 8 consecutive failed/
  blocked pages as a circuit breaker. A failed prefetch is logged and never
  stops the run. A job that still has no usable description is
  stored `unknown` with **no decision** and retried on a later run; it is
  never rejected from its title alone. The orphan backfill (`--backfill`)
  path also backfills descriptions first, uses the configured
  `n_passes`/`batch_size`/filters, and leaves description-less orphans
  `approved` with `gics_code=NULL` so the next `--backfill` retries them
  regardless of `requeue_max_age_days`. Deferred-notification/review/repair
  passes have their own small
  caps (5 deferred, 3 review, 5 repair). If page reads are throttled, the
  backfill stops the batch and held jobs are retried at the start of the next
  run when the quota has recovered.
- **Stray `:memory:` file:** if a SQLite connection string resolves to
  `:memory:` relative to cwd, it materialises as a 70 kB file named
  `:memory:` in cwd. Gitignored but ugly. Always use an absolute path or a
  `file:` URI.
- **LLM endpoint:** configured in `config.yaml`, not `.env`. The pinned
  model is `deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214) on the OpenCode Go gateway
  (`https://opencode.ai/inference/go/openai/v1/chat/completions`); the local
  proxy uses the full provider id. The Go gateway requires a named
  User-Agent and a stable `x-opencode-session` header
  (`gics.endpoint_headers`): without the session it answers 400
  `MissingSessionID`, and with urllib's default agent, 403. A wrong model
  id returns HTTP 400 on the first canary, so the run is skipped instead of
  burning the budget. If the endpoint is down, scrapes still succeed but
  classification fails.
- **`ai.model: openrouter/free` is not a model.** It is a load-balancing
  alias that routes to the current free pool, and the reasoning entries spend
  the whole token budget thinking (measured: 0/8 usable). The shipped config
  pins `deepseek-v4.1-flash`. `llm_call` now retries empty
  content once, then raises `LLMEmptyResponseError`; `multi_pass` raises when
  every pass failed instead of manufacturing "uncertain" verdicts. If you
  switch models, run the canary and one real classification before deploying.
- **The daemon reads `.env` once, at import.** `load_dotenv` does not override
  an already-set variable, so editing `OPENAI_API_KEY` in `.env` has no effect
  on a running daemon until `systemctl restart job-search`. `ai.model` /
  `ai.endpoint` *do* apply without a restart (config is re-read per cycle).
- **Passes are seeded and escalation is proactive.** `llm_call` sends
  `seed` (base_seed + pass) and `temperature`; the primary vote uses 0.0,
  escalation 0.7. Production runs one primary vote
  (`classification.n_passes: 1`). `_needs_escalation` adds two extra passes
  (three total, `pass_offset=1`) not only for a contradiction
  (`fit=yes` + `role_relevant=false`) but also for an abstention
  (`fit=maybe`/missing), missing `role_relevant`, or low confidence (<0.65)
  in fit or GICS. If the extra passes cannot be obtained (budget cap,
  transport failure, partial result), the job is surfaced as `uncertain`
  rather than deciding on the borderline primary vote. Attempted/failed
  escalation consumes its 2 LLM calls from the run budget up front, so
  repeated transport failures cannot exceed `--max-llm-calls`. Three
  byte-identical calls per job are no longer the design.
- **Batching trades a little per-job attention for ~50x fewer prompt-prefix
  tokens.** `classification.batch_size: 50` shares the system prompt across
  fifty jobs. The prompt numbers items `[0]…[49]`;
  `build_verdicts_from_response` maps by index (response order only when
  every item omits an index), accepts a complete 1-based response only when
  it is a unique permutation of `1..N`, and rejects partial/ambiguous/duplicate
  mappings; that job stays undecided so it retries. A 50-job live benchmark
  with full descriptions used one call,
  39.5k input / 18.4k output tokens, 174 s, and returned 50/50 verdicts. A
  10-job comparison matched every notify/reject outcome of the 5-job
  batches; GICS differed on two rejected rows only. Do not raise the batch
  size without re-running a mixed batch (finance, engineering, admin,
  ambiguous). The prompt version is `multipass-v5-<filter hash>`.
- **Description-first + no title-only rejects.** Every new deduped job is
  stored and its missing description is backfilled up to the per-run cap
  (`DESCRIPTION_BACKFILL_MAX = 200`, overridable with
  `scrapers.description_backfill_max`). A job still lacking a description is
  left `unknown` with no decision and requeued later; it is never rejected
  from the title alone. `--dry-run` is strictly side-effect free: no DB
  setup/migration (temporary SQLite schema instead), no `RunTracker`/`runs`/
  `run_log` rows, no failure alert, no run-lock file, no writes,
  classification, notification, description fetch, ghost sweep or prune.
  Ghost sweep and prune otherwise run via `_finalize()` on every normal exit.
  Quiet runs (empty scrape, all duplicates) do not short-circuit before
  classification: they still drain the undecided requeue/classify path
  (retrying missing-description/undecided jobs) and then the review digest and
  `_finalize()`. `--backfill` re-classifies approved GICS-null orphans with
  the configured `n_passes`, `batch_size` and filters; description-less
  orphans stay approved/GICS-NULL for the next `--backfill` rather than being
  marked `unknown`.
- **A run that scrapes nothing and classifies nothing is "neutral."**
  `observability.check_consecutive_failures` skips it, so a run where every
  term was throttled never raises an alert. A run with an error counts, and
  only a *productive* success (one that made LLM calls) resets the streak.
- **Three consecutive failed runs trigger one Telegram alert** (W7): see
  `observability.check_consecutive_failures` / `maybe_send_failure_alert` and
  `CONSECUTIVE_FAILURE_THRESHOLD`. It fires at most once per streak and
  re-arms after a productive run (`state.alert.failure.active`); a failure to
  persist the "alert sent" state is logged, not fatal. Daemon config
  YAML/validation errors are recorded as failed runs (under the run lock) so
  the streak sees them.
- **`runs.error` stores a traceback.** The first line is
  `"<ExceptionType>: <message>"` (SQL groupings and `/status` depend on it);
  up to 8 frames follow, capped at 4000 chars. The runs pages render only the
  first line via `serve._error_title`.
- **`RunLogger` writes through the pipeline's connection.** An event emitted
  inside an uncommitted transaction is rolled back with it, which is why
  failing runs had no `notify.*` events. `pipeline.run` commits before the
  notify stage, immediately after a send (main notify, review digest,
  deferred delivery, repair) so delivery state is durable if a later stage
  fails, and once more at the end. Threads must not write to it
  directly — use `ThreadSafeRunLogger` (as `scrape.search_all` and
  `multi_pass` do) and `flush()` from the owning thread. `multi_pass` hands
  its queue-backed logger to the LLM caller, so the new `llm.call` events
  (tokens, latency, retries, status) are drained on the owner thread.
  `ThreadSafeRunLogger.metric` enqueues the full `(name, value, stage, unit)`
  tuple (the old single-arg forwarding dropped the extra fields).
- **The run is not one atomic transaction.** `store_job` and `save_verdict`
  commit internally, so a later rollback only undoes work since the last
  inner commit. Never put a VACUUM, a backup or another destructive step
  inside `run()`.
- **Run-event counts vs DB totals can diverge briefly.** New
  `jobs_rejected` / `jobs_uncertain` / `llm_calls_made` come from the
  in-process `RunTracker`; the DB is updated inside the same transaction. A
  permanent mismatch means a failed commit during the prune step.
- **Telegram HTML escaping and credential failures:** scraped titles/companies
  are HTML-escaped before injection. Use `_escape_html()` from
  `src/telegram.py` for anything new you inject. Missing Telegram credentials
  or a failed send return `False` rather than raising (`send_message`,
  `notify_telegram`, `notify_unknowns_digest`, `send_alert`). Digest state
  files are written atomically via same-directory temp file + `os.replace`.
- **A job message is never blank, and a blank body is not sent.**
  `format_job_message` uses a substantive
  summary (>=80 chars, ending in punctuation, standalone — batch-relative
  text like "Second CICC posting on the same desk" is rejected), else the
  cleaned description,
  then calls `trim_to_sentences(target=500, max_chars=600)`: whole sentences,
  a hard cap of 600 characters, never an ellipsis, never a fragment such as
  "Analysis of the client’s...". Company and title are separate lines;
  location is omitted. Lazy scraping leaves descriptions empty, so
  `backfill_missing_descriptions` fetches up to 200 pages per run before
  classification (3 before a review digest, 5 for a repair/deferred pass).
  `has_usable_body` (`src/telegram.py`) is the single definition of "this has
  a body". `notify()` holds any match whose body would be the fallback line:
  the row stays `approved` / `notified=0` with `notification_pending=1`, and
  `_deliver_deferred_notifications` retries it at the **start** of the next
  run — before the scrape, when the LinkedIn quota has recovered — backfilling
  at most 5 pages and enriching. A held job is sent with the fallback line
  only after `NOTIFICATION_MAX_DEFER_DAYS` (3) so a posting can be delayed,
  never lost. The same gate applies to review-digest (`unknown`) jobs, whose
  bodies `_prepare_pending_review_bodies` repairs at the start of the run.
  A successful send sets `status='approved'`, `notified=1`, `notified_at`
  and clears `notification_pending`. A held row is visible on the jobs page
  as an approved, un-notified item.
- **Already-sent incomplete notifications are repaired.** At the **start** of
  a run (before the scrape, with a recovered page-read quota),
  `_repair_recent_blank_notifications` finds recent approved **and review
  (`unknown`)** notified jobs with no summary, fetches/enriches them and sends
  plain job blocks with no special header. It updates the DB only after a
  successful send, so a failed send retries.
- **The review digest is rich, not a bullet list.** `_format_review_block`
  calls `format_job_message`, so a "maybe" job looks like a normal
  notification (company, title, body, URL; location is deliberately omitted
  from the header). There is no "Worth a look" header/footer.
  `_batch_review_blocks` groups whole blocks; the generic splitter caused a
  Telegram 400. `_drain_pending_review` enriches review jobs first, because
  the raw board description often starts with a
  `Location:/Job ID:/Company Name:` block. A review job with no body is held
  (not marked notified) and retried; it is shown with the fallback only after
  the 3-day deferral cap.
- **Requeue is now failure-only.** `_fetch_uncertain_jobs` selects only
  `unknown` rows with no real decision, so a decided `maybe` is not
  re-classified. `classification.requeue_max_age_days` (default 7) still
  bounds rows whose LLM calls failed. Re-running a decided prompt every two
  hours was ~60 % of the LLM bill; do not reintroduce it.
- **Do not hammer manual runs.** The 2-hour cadence produced zero LinkedIn
  429s for two weeks; several manual runs within five minutes produced 14
  `scrape.board_error` events, seven retries with 45–86 s cooldowns, and
  10–20 results per term instead of 100. The retry path recovers partially
  and the run continues, but recall is reduced and the run takes much
  longer. Wait for the cooldown instead of clicking Run again.
- **Notification dedup is fuzzy on purpose and canonical.** `notify()`
  suppresses a job whose `(company_key, normalized title)` was delivered in
  the last 14 days (`NOTIFICATION_DEDUP_DAYS`). Alias/variant company names
  are resolved to the canonical company id/key (`_company_identity` /
  `_resolved_company_key`) before comparison; requeue, review-digest and
  deferred-notification selectors carry `company_id` and `company_key`.
  LinkedIn reposts get a new job id, so URL dedup alone let the same role
  through repeatedly. The suppressed row is marked `notified=1` with
  `notified_at=NULL` and `notification_pending=0` so it does not sit in the
  pending count, is not treated as delivered by the blank-notification repair
  pass (which requires `notified_at`), and is not backfilled or resent.

## When editing code

- Prompts in `src/gics.py` — touch with care; they encode the
  classification contract. `classification_prompt_version(filters)` returns
  `multipass-v5-<hash>`; bump that version whenever the prompt contract
  changes (the filter hash already changes it on filter edits).
- Classification flow: `pipeline.py` -> `orchestrate.classify_and_persist`
  -> `multi_pass.classify_multi_pass` -> `gics.llm_call`. The pipeline is a
  thin orchestrator; classification logic lives in `orchestrate.py` +
  `multi_pass.py`. Don't add classification logic to `pipeline.py`.
- The vote logic lives in exactly one place: `aggregate_verdicts` in
  `src/classification_models.py`. Don't re-derive voting anywhere else.
- DB schema changes: add a migration block in `src/db.py`'s
  `apply_v2_migrations`, **stamp the version when the block completes**, bump
  `SCHEMA_VERSION`, and make it idempotent (re-running on an already-migrated
  DB must be a no-op).
- New CLI flags go in `src/cli.py`. Match the existing `--flag-name` style.
  Register the handler in the `_HANDLERS` dict at the bottom of the file.
- New web UI routes go in `src/serve.py` (`create_app`); templates go in
  `src/templates/`; styles go in `src/static/styles.css`.
- LLM HTTP calls go through `gics.llm_call`, which owns retry/backoff,
  attribution and client identity (`gics.endpoint_headers()`: a named
  User-Agent everywhere, plus a stable per-process `x-opencode-session` for
  opencode.ai hosts, which the Go gateway requires). `src/http_retry.py` is
  for Telegram and other webhooks, not for LLM requests.
- Those calls also carry OpenRouter app attribution from
  `gics.attribution_headers()`. The referer is read **per call** from
  `OPENROUTER_REFERER` (set it in the gitignored `.env`); the committed
  default is the neutral `https://example.com/job-search`. Do not hardcode a
  personal hostname. `X-OpenRouter-Title` and the legacy `X-Title` alias are
  both sent, plus `X-OpenRouter-App-Visibility: hidden`. `hidden` only applies
  when the request creates a brand-new app; an existing app keeps its
  visibility. Calls also carry `gics.endpoint_headers()`: a named
  `User-Agent: job-search/1.0` on every call and, for `opencode.ai` hosts
  only, a stable per-process `x-opencode-session` (the Go gateway rejects
  urllib's default agent with 403 and missing sessions with 400).
- **All LLM HTTP goes through `gics.llm_call`.** The canary, classification,
  enrichment and blank-notification repair all use it. Do not add a direct
  `urllib`/`requests` call to an LLM endpoint: it would miss the attribution
  headers, the retry policy and the `llm.call` telemetry. The local proxy is
  not a fallback — an empty `ai.endpoint` must fail, not silently route around
  attribution.
- The spec source of truth referenced in code comments
  (`docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md`) does not
  live in this repo. Treat code as the spec.
