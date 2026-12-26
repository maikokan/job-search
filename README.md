# job-search

Scrapes LinkedIn via `python-jobspy`, classifies each job's company against
GICS sub-industry codes and judges role relevance/fit with an OpenAI-compatible
LLM, enriches matches, and notifies on Telegram. Runs as a long-lived daemon
with a built-in scheduler and a web UI. Current package version: **1.4.0**.

The pipeline is `scrape → dedup → deterministic hints → description backfill
→ LLM classify → aggregate → enrich → Telegram → ghost sweep → prune`. The
deterministic filter only annotates title reject-words, location and blocked
companies as hints; it does not drop jobs, and every new deduped job goes to
the LLM. A blocked-company hint rejects sales/agency roles while allowing
genuine non-sales finance roles. `desired_gics` is preference/context, not a
rejection or notification gate; classification runs whenever AI is configured
(model + endpoint), even with an empty list. With `no_ai=False`, missing
`ai.model`/`ai.endpoint` raises a clear error instead of auto-approving jobs
unjudged. The shipped config has 20 desired GICS codes and three custom
filters (Cantonese requirement, more than 5 years experience, and a
sales/client-acquisition exclusion preserving sales-support finance roles).

The search returns LinkedIn cards without descriptions. Missing descriptions
are fetched before classification up to `scrapers.description_backfill_max`
(default **200**), which keeps the search fast while avoiding title-only
judgments. A job that still lacks a description is stored `unknown` with no
decision and retried on a later run, never rejected from its title alone.
The orphan backfill (`--backfill`) leaves description-less orphans approved
with `gics_code=NULL` for the next `--backfill`.
Each classification pass judges the employer's GICS code, the role's
relevance and the fit in one LLM call. Production runs one pass
(`classification.n_passes: 1`) and proactively escalates to three passes
(`temperature 0.7`) on a contradiction, abstention (`fit=maybe`/missing), a
missing role call, or low confidence in fit/GICS; attempted escalation
consumes its 2 calls from the run budget up front. Fifty jobs share one call
(`classification.batch_size: 50`); GICS codes are validated against
`data/gics_reference.csv`, the batch parser rejects incomplete/duplicate
mappings (leaving those jobs undecided for retry), evidence quotes for custom
filters must be a contiguous content-word phrase grounded in the posting
(ellipsis-separated fragments must each be contiguous; empty quotes are
dropped), and postings are treated as untrusted data. The prompt version is
`multipass-v5-<filter hash>`.
Undecided (`uncertain`) decisions are surfaced once as normal-looking job
blocks rather than re-classified every two hours; only rows with no decision
are requeued.

Telegram messages use the enriched summary, otherwise the cleaned description,
trimmed to whole sentences with a hard cap of 600 characters (target 500).
Company and title are on separate lines; no location line and no truncation
ellipsis. Notifications with no usable body are held and retried before the
next scrape instead of sent blank.

## Setup

```bash
uv sync                                # runtime + dev dependencies
cp .env.example .env                   # OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CRON_CHANNEL
```

Requires an OpenAI-compatible LLM endpoint (configured in `config.yaml`
under `ai.endpoint`; the shipped default pins `deepseek-v4.1-flash` on the
OpenCode Go gateway) and a Telegram bot. A local proxy at `localhost:20128`
also works if `ai.model`/`ai.endpoint` are changed to match. Nothing in this
repo starts that proxy. Before every daemon run the scheduler requires both
`ai.model` and `ai.endpoint` and sends one **1024-token** canary call first;
missing config or an unusable model records a failed run and skips the cycle
rather than spending the budget on empty answers. `install.sh` is a one-shot
VPS setup (uv sync, systemd unit, bash completions).

## Commands

```bash
uv run job-search daemon                              # scheduler + web UI on 127.0.0.1:8185
uv run job-search daemon --config c.yaml --db-path d.db
uv run job-search run                                 # one-shot pipeline run
uv run job-search run --no-ai --dry-run               # scrape + hints only, no writes/LLM/Telegram
uv run job-search run --max-llm-calls N               # cap LLM calls per run
uv run job-search run --hours-old 48                  # tighter scrape window
uv run job-search run --backfill                      # re-classify approved rows with gics_code NULL
uv run job-search status                              # last run summary + DB totals
uv run job-search status --format json                # machine-readable
uv run job-search logs --last                         # events from the most recent run
uv run job-search logs 42                             # events for run id 42
uv run job-search migrate schema                      # apply DB migrations (idempotent)
uv run job-search vacuum                              # reclaim space after pruning (stop daemon first)
uv run pytest                                         # test suite
uv run ruff check src/ tests/                         # lint
uv run mypy src/                                      # types
```

`--config` and `--db-path` are honored by `run`, `daemon`, `serve`, `status`,
`vacuum`, `logs` and `migrate` (`serve` is deprecated and aliases `daemon`).
DB path precedence: `--db-path`, then `database.path` from the config
(relative paths resolve against the project root), then `data/jobs.db`.
`job-search replay` is a stub; re-classify with `job-search run --backfill`.
`--dry-run` is strictly side-effect free: no DB setup/migration (a temporary
SQLite file provides the schema), no `RunTracker`/`runs`/`run_log` rows, no
failure alert, no run-lock file, no writes/LLM/Telegram, no description fetch,
and no ghost sweep or prune. Quiet runs (empty scrape, all duplicates) still
process the undecided requeue/classify path before the review digest and
finalize. Every normal run finishes with the ghost sweep and interval-gated
prune, including the no-match early return. `src/__main__.py` raises
`SystemExit(main())`, so `python -m src` propagates non-zero exit codes.

## Scheduler and run lock

Built into the daemon, clock-aligned on UTC `:00`. `config.yaml` sets
`scheduler.interval_hours: 2.0`; the scheduler reloads `scheduler.*` from
`config.yaml` when the file changes (custom `--config` paths supported). A slot
is skipped if the previous run is still in flight. Writers are serialized by a
cross-process advisory `flock` (`src/run_lock.py`) at
`<db_dir>/job-search.run.lock` (override with `JOB_SEARCH_RUN_LOCK`): normal
CLI `run`, the daemon scheduler and the web UI manual path all use it, and a
busy lock refuses/skips rather than opening a second writer. `--dry-run` does
not acquire or create the lock file. A daemon YAML or configuration error
(including missing `ai.model`/`ai.endpoint`) keeps the last-good config, pings
Telegram, and is recorded as a failed run.

## Web UI

`http://127.0.0.1:8185` — inbox-first job list, job detail with the individual
LLM verdicts, run history, dashboard, and a tabbed settings editor. Templates
live in `src/templates/`, the stylesheet in `src/static/styles.css` (served
from `/static`, never inlined). `create_app(db_path, config_path)` takes
explicit paths. List textareas split on newlines only, so `Tokyo, Japan` stays
one location; GICS codes split on commas or newlines. The GICS picker builds
DOM with `textContent` (no `innerHTML`). Quick-settings writes apply once
atomically (temp file + replace); a malformed existing `config.yaml` renders
an error and is left untouched. Settings default `n_passes` to 3
(`DEFAULT_N_PASSES`) and `batch_size` to 1 (`DEFAULT_BATCH_SIZE`);
`ai.enrich_batch_size` is validated as an integer 1..50 (and enrich coerces
bad values to 5/clamps). Cross-origin `POST`/`PUT`/`PATCH`/`DELETE` requests
are rejected with 403 (same-origin middleware). `GET /status` returns a
redacted config summary (never the API key); `GET /health` reports degraded
reasons and `running` includes the scheduler. Run detail guards malformed
event payloads. The UI has **no authentication** and binds to localhost on
purpose — do not expose it publicly.

## Config files

| File | Purpose |
|---|---|
| `config.yaml` | Search terms, locations, reject words, custom filters, desired GICS codes, classification settings, `ai.enrich_batch_size` (1..50), `scrapers.description_backfill_max`, proxies, scheduler interval, prune/ghost policy |
| `profile.yaml` | LLM judgment pivots (parent vs. subsidiary GICS preference, etc.) — prompt context, never a filter |
| `.env` | Secrets — never commit this |
| `src/gics.py`, `src/enrich.py` | LLM prompts live here, not in config |

Every key in `config.yaml` is read by code (retired keys that did nothing were
removed from the shipped config and settings form). The API key is read from
`ai.api_key_env` (default `OPENAI_API_KEY`) in `.env`, never from config.

## Directory layout

```
├── config.yaml, profile.yaml, pyproject.toml, uv.lock, .env
├── CHANGELOG.md                           # release history
├── install.sh                            # one-shot VPS setup + systemd unit
├── IMPROVEMENTS.md                       # measured findings + ranked backlog
├── scripts/remediate_jobs.py             # round-1 existing-data remediation
├── scripts/remediate_round2.py           # residual cleanup + FP recovery
├── data/
│   ├── jobs.db                           # SQLite — gitignored
│   ├── gics_reference.csv                # GICS sub-industry names + definitions
│   └── gics_hierarchy.csv                # GICS sector/group/industry names + parents
├── src/
│   ├── __main__.py                       # python -m src -> SystemExit(main())
│   ├── daemon.py                         # primary runtime (scheduler + web UI + ConfigStore)
│   ├── cli.py                            # subcommand dispatch
│   ├── pipeline.py                       # the stage graph
│   ├── orchestrate.py                    # classify_and_persist
│   ├── multi_pass.py                     # parallel classification passes
│   ├── gics.py                           # classification prompt + llm_call
│   ├── classification_models.py          # Verdict/Decision + the vote logic
│   ├── scrape.py, enrich.py, telegram.py  # pipeline stages
│   ├── observability.py                  # run tracking + failure alerting
│   ├── run_lock.py                       # cross-process advisory lock
│   ├── db.py                             # schema, migrations, SQL helpers
│   ├── serve.py                          # FastAPI app + routes
│   ├── templates/, static/               # Jinja templates, stylesheet, icons
│   └── config.py, profile.py, http_retry.py
└── tests/                                # pytest suite
```

## Database

SQLite at `data/jobs.db`, schema **v14**. Single writer (the daemon pipeline,
serialized with CLI/manual runs by the run lock), read-only web connections,
WAL mode. Migrations run automatically on startup and via
`job-search migrate schema`; every version stamps itself, and column additions
carry `PRAGMA table_info` recovery guards. v14 repairs merged-company aliases
and `jobs.company_key` to the canonical active company (including stale keys
on an active canonical company) and normalizes company and schema timestamps
to UTC SQLite format. `setup_database` adopts unfinished runs older than 45
minutes as orphaned.

Pruning is on (shipped: every 24 h; approved kept with `-1`, rejected after 90
days, unknown after 180). Rows with `notified=1` are never deleted for any
status, tracked applications (`application_status != 'none'`) are protected,
and dependent `verdicts`/`decisions` rows are cascaded (including legacy
statuses). The ghost sweep runs on every non-dry run. After a prune, reclaim
space with `job-search vacuum` against a **stopped** service.

The DB is in WAL mode: **do not back it up with `cp`** — use
`sqlite3 data/jobs.db ".backup out.db"` (or `VACUUM INTO`).

## Existing-data remediation

`scripts/remediate_jobs.py` is the one-shot cleanup for a database classified
under older prompts/rules. It backs itself with a JSON report and never sends
Telegram messages or resends old jobs:

```bash
uv run python scripts/remediate_jobs.py --dry-run   # scope + deterministic samples report
uv run python scripts/remediate_jobs.py --apply --workers 3 --batch-size 5
```

- Deterministic cleanup applies only explicit rules: stale approved rows whose
  latest decision was not `notify`, titles matching configured reject words,
  unambiguous sales titles, and explicit Cantonese / >5-year requirement quotes.
  It writes a `remediation-v1` decision row so the status/verdict audit trail
  stays consistent.
- All borderline approvals/rejections (current-prompt approvals, invalid/null
  GICS, excluded-role titles, sales-borderline titles, and candidate
  false-negative rejected rows) are re-judged concurrently with the current
  `multipass-v5-<hash>` prompt and the shipped 3 filters.
- Recovered rejected jobs are approved with `notified=1` and
  `notified_at=NULL` (visible in the inbox, not resent); uncertain outcomes are
  marked to stay visible without triggering the review digest.
- Reports go to `/root/job-search-backups/remediation-report-*.json` by default
  (`--report PATH` to override); take a WAL-safe backup first, and run with the
  daemon stopped.

The 2026-12-26 live run changed the database from 3,680 approved / 9,860
rejected / 284 unknown to 2,311 approved / 10,877 rejected / 636 unknown:
936 deterministic cleanups, 996 LLM re-judgments (719 reject, 151 notify, 126
uncertain/escalate), and 20 previously rejected jobs recovered to approved in
round 1; a round-2 pass archived 222 legacy uncertain approvals to `unknown`
(Needs review), settled 117 un-notified approvals without sending, rejected 131
residual hard-rule violations, re-judged and largely re-rejected the ~116
suspected deterministic false positives (6 recovered to approved / 3 to
unknown), and cleared stale rejection fields on `unknown`. Final live state:
2,311 approved / 10,877 rejected / 636 unknown; zero invalid-GICS approvals,
zero approved rows with `rejected` decisions, and only 11 deliberate
post-classification override mismatches (8 `company_blocked`, 3
`gics_not_desired`).

## Tests

`uv run pytest` — currently **580 passed, 8 xfailed**; `ruff check src/ tests/`
and `mypy src/` are clean. The 8 xfails document removed capabilities
(legacy `rejections.db`
import, `rejected_gics`, `migrate config`/`cmd_migrate_config`,
`classify_gics_batch`, fail-open `role_relevant` default,
`disambiguate_low_confidence_jobs`); do not xfail a test to make the suite
green.

## Deployment

`install.sh` writes a systemd unit (running as root, journald logging) and
bash completions. For a dependency or venv change, stop the service first — a
running daemon keeps the modules it already imported:

```bash
systemctl stop job-search
uv sync --frozen
uv run job-search run --hours-old 6      # canary: scrape + classify
uv run job-search logs --last
systemctl start job-search
curl -s http://127.0.0.1:8185/health
```

Do it in the gap right after a scheduled run, never at `:00`.
