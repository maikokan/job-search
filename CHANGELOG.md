# Changelog

## 1.4.0 — 2026-12-26

### LLM-first classification

- `desired_gics` is preference/context only: it no longer rejects jobs,
  gates notifications, or disables classification when empty. The pipeline
  classifies whenever AI is configured (model + endpoint), even with an empty
  list; the shipped list has 20 codes. GICS codes returned by the model are
  validated against `data/gics_reference.csv`.
- Deterministic `filter()` no longer drops anything. It annotates
  `_title_reject_hints`, `_location_hint` and `_company_blocked` for the
  prompt; every new deduped job goes to LLM judgment. The blocked-company hint
  tells the model to reject sales/agency roles while allowing genuine
  non-sales finance roles, and the old hard drop in `notify()` is gone.
- `config.yaml` ships three custom filters: a Cantonese requirement, more
  than 5 years experience, and a sales/client-acquisition exclusion that
  preserves sales-support finance roles. Prompt version is
  `multipass-v5-<8-char filter hash>`. The prompt treats postings as
  untrusted data; custom-filter evidence must be a quote grounded in the
  posting or the violation is dropped.
- Batch parsing is stricter: a 1-based response is accepted only when it is a
  complete, duplicate-free permutation of `1..N`; partial/ambiguous/duplicate
  mappings leave that job undecided for retry. Single-pass escalation is
  proactive: contradiction, `fit=maybe`/missing, missing role relevance, or
  low fit/GICS confidence (<0.65) triggers two extra passes (three total,
  temperature 0.7); if the extra passes cannot run, the job surfaces as
  uncertain.

### Description-first classification

- New deduped jobs have missing descriptions backfilled before classification
  up to `scrapers.description_backfill_max` (default 200,
  `DESCRIPTION_BACKFILL_MAX`). A job still without a description is stored
  `unknown` with no decision and retried later; it is never rejected from its
  title alone.
- The UNKNOWN backfill (`--backfill`) path uses the configured `n_passes`,
  `batch_size` and filters, shares the description-first deferral, and no
  longer has a desired-GICS gate.
- `--dry-run` writes nothing, classifies/notifies nothing, fetches no
  descriptions, and skips ghost sweep and prune. Ghost sweep and interval-gated
  prune run via `_finalize()` on every normal exit, including quiet/no-match
  paths.
  Search-level throttling/blocked errors set `description_rate_limited` and
  stop description backfill; configured `scrapers.proxies` are forwarded to
  search and page reads.

### Schema and data

- Schema **v14**: repairs `company_aliases` and `jobs.company_key` pointing at
  merged companies to the canonical active parent (following multi-hop merge
  chains with cycle guards), repairs stale `jobs.company_key` values on an
  active canonical company too, and normalizes company and `schema_version`
  timestamps to UTC `YYYY-MM-DD HH:MM:SS` (with `last_seen_at >=
  first_seen_at`). v4/v7/v9/v10/v11/v12/v13 column recovery guards restore
  stamped-but-missing columns; each migration stamps itself.
- Pruning now preserves `notified=1` rows for **all** statuses and cascades
  dependent `verdicts`/`decisions` rows for legacy statuses too; tracked
  applications remain exempt. `companies.scrape_count` counts distinct job
  postings (duplicate `store_job` refreshes `last_seen_at` without incrementing;
  alias fast path counts); company timestamps use UTC SQLite format.
  `setup_database` adopts unfinished runs older than 45 minutes as orphaned.

### CLI, daemon and locking

- New `src/run_lock.py` cross-process advisory `flock` at
  `<db_dir>/job-search.run.lock` (override `JOB_SEARCH_RUN_LOCK`), used by CLI
  `run`, the daemon scheduler and the web UI manual-run path.
- New `--db-path` on `run`/`daemon`/`serve`/`status`/`vacuum`/`logs`/`migrate`;
  `--config` is honored by `status`/`vacuum`/`logs`/`migrate` as well as the
  pipeline commands. `resolve_db_path()` in `src/config.py` centralizes DB
  path precedence and relative-path resolution.
- `ConfigStore` supports a custom `--config` path, reloads `scheduler.*` when
  the file changes, and records daemon YAML/validation errors as failed runs
  under the lock. Manual `POST /run` passes `--config` and `--db-path` to the
  child process.

### Web UI and security

- List textareas split on newlines only, so `Tokyo, Japan` round-trips as one
  location; desired GICS splits on commas or newlines. The GICS picker uses
  `textContent`/DOM construction (no `innerHTML`).
- Same-origin middleware rejects cross-origin `POST`/`PUT`/`PATCH`/`DELETE`
  with 403. `GET /status` returns a redacted config summary (never the API
  key); `GET /health` `running` includes the scheduler. Run detail guards
  malformed/non-object event payloads. Settings fall back to defaults
  (`hours_old` 24, `results_per_term` 50); `create_app(db_path, config_path)`
  accepts explicit paths.

### Scrape, enrichment, Telegram and observability

- Blocked/403/authwall search errors fail/degrade terms instead of looking
  like a quiet day; page-read blocks/rate limits stop description backfill.
- Enrichment coerces invalid fit scores to `None` (clamped 0–10) instead of
  crashing, and retries missing jobs from a partial batch one at a time.
- Telegram bodies have a hard 600-character sentence cap; missing credentials
  or send failures return `False`; digest state writes are atomic temp-file +
  `os.replace`. `ThreadSafeRunLogger.metric` forwards the full
  `(name, value, stage, unit)` tuple; failure-alert state persistence errors
  are logged instead of swallowed/crashing.

### Follow-up hardening

- `run --dry-run` is strictly side-effect free: it skips DB setup/migration,
  `RunTracker`/`runs`/`run_log` rows, failure alerting and the run-lock file,
  and `Pipeline.run` uses a temporary SQLite file for its schema instead of
  the configured DB. `src/__main__.py` raises `SystemExit(main())` so
  `python -m src` propagates non-zero exit codes.
- With `no_ai=False`, missing `ai.model` or `ai.endpoint` now raises a clear
  `RuntimeError` in classification/backfill instead of auto-approving jobs
  unjudged. The daemon requires both and records a failed run if either is
  missing; its canary uses both.
- Quick settings write once atomically and refuse to overwrite a malformed
  existing `config.yaml` (render error, file untouched);
  `_load_config_dict_checked` distinguishes missing from malformed. `/settings`
  defaults `n_passes` to 3 (`DEFAULT_N_PASSES`) and `batch_size` to 1
  (`DEFAULT_BATCH_SIZE`), matching config defaults.
- Evidence grounding is strict contiguous content-word phrase matching (not
  token-bag overlap); empty quotes are dropped when source text is present,
  and ellipsis-separated fragments must each be present contiguously.
  Attempted/failed escalation consumes its 2 LLM calls from the run budget up
  front. Invalid `ai.enrich_batch_size` is rejected (integer 1..50) and enrich
  defensively coerces bad values to 5 and clamps the range.
- Quiet runs (empty scrape, all duplicates) still process the undecided
  requeue/classify path before review digest/finalize. Description-less
  `--backfill` orphans stay approved/GICS-NULL for the next `--backfill`
  instead of becoming unknown. Blocked-company hints and notification dedup
  resolve aliases/variants to the canonical company id/key; requeue, review
  and deferred selectors carry `company_key`.

### Live rollout and existing-data remediation

- Deployed the schema-v14 migration and 1.4.0 code to the live service
  (WAL-safe backup first, migrate, 1024-token canary passed, daemon restarted).
- Added `scripts/remediate_jobs.py` and ran it against the live DB: 936
  deterministic cleanups (stale non-notify approvals, title reject words,
  obvious sales titles, explicit Cantonese/>5-year quotes) plus 996 LLM
  v5 re-judgments (719 reject, 151 notify, 126 uncertain/escalate) with retries
  for empty gateway responses. 20 previously rejected jobs were recovered to
  approved without resending Telegram/creating a review digest.
- Live status counts moved from 3,680 approved / 9,860 rejected / 284 unknown
  to 2,311 approved / 10,877 rejected / 636 unknown. Remaining approved rows
  have 0 invalid GICS, 3 remaining reject-word titles (LLM-approved borderline
  hits), and only 11 status/decision mismatches (deliberate blocked/GICS
  overrides). Remediation reports are kept under `/root/job-search-backups/`.

### Deployment follow-up

- The first scheduled runs after rollout hit search-term LinkedIn 429 storms
  that set `description_rate_limited` and skipped the entire description
  backfill, leaving all newly scraped jobs in `unknown` with no decisions.
  The pipeline now prefetches descriptions for requeued unknown jobs at the
  START of every non-dry run, before the scrape, while the LinkedIn page-read
  quota is fresh (`_prefetch_requeued_descriptions` ->
  `classify.requeue_description_backfill`); post-scrape backfill remains
  skipped when the search was throttled, so new jobs defer to the next run's
  fresh-quota prefetch. Individual 403/authwall pages raise
  `DescriptionBlocked` and skipped so one bad listing cannot starve the queue;
  individual per-page 429s are also skipped rather than aborting the batch
  (empirically 10/12 pages load between 429s). Three consecutive rate-limited
  pages or 8 consecutive failed/blocked pages stop the batch as a circuit
  breaker. Live catch-up filled 71 descriptions and classified them (70 reject,
  1 approved+notified), with the remaining backlog draining on fresh-quota
  cycles. Prefetch failures are logged, never fatal. Added regression tests
  for post-scrape skip, pre-scrape prefetch, per-job blocked-page skip,
  intermittent 429 skip, and both circuit breakers.

### Tests and packaging

- Package version `1.4.0`; `install.sh` completions updated. Test suite:
  **584 passed, 8 xfailed**; `ruff check src/ tests/` and `mypy src/` are
  clean. Added coverage for dry-run touching no DB, atomic config-write
  failure, malformed-config quick-save refusal, unusable-AI refusal,
  quiet-run requeue, alias blocked hints/canonical dedup, strict/empty evidence
  grounding, failed-escalation budget, `enrich_batch_size` validation,
  advisory-lock 409 on `/run`, and v14 stale-key repair. CLI/UI tests no
  longer write the live `/opt/job-search/config.yaml`, and the manual-run
  spawn test mocks `subprocess.Popen`.

## 1.3.0 — 2026-12-19

### Custom filters

- New free-text `filters:` list in `config.yaml`, managed on the Settings →
  Filters tab as cards with add/remove controls and one-click starter
  examples (language requirement, experience limit, commission-only sales,
  work authorisation). Any plain-English rule is allowed; up to 30 rules of
  500 characters each.
- The classification prompt numbers the filters and asks the model for
  `violated_filters: [{index, evidence}]`. Indices are validated against the
  configured list, matches force `fit=no`, and the aggregator rejects the
  job as `rule_violation` with the rule and quote shown under "Why it was
  rejected". Rules apply to newly classified jobs only.
- The prompt no longer hard-codes a 3+ year experience threshold; that is
  now an ordinary filter line. Filter content is hashed into the prompt
  version so edits do not collide with old verdict rows. The v13 migration
  stores the violations on `verdicts` and `decisions`.
- JSON parsing tolerates a preamble or trailing note around the response.

### Model

- `ai.model` switched to `deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214)
  on the OpenCode Go gateway; canary verified live.

## 1.2.0 — 2026-11-27

### Retention

- Pruning is on: rejected rows after 90 days, unknown after 180, approved
  kept (notified=1 is the inbox), checked every 24 h.
- New `job-search vacuum` runs `wal_checkpoint(TRUNCATE)` + `VACUUM` against a
  stopped service; this is the supported way to reclaim space after a prune.

### JobSpy and scraping

- Upgrade to `python-jobspy` 1.5.0 (LinkedIn only). The new per-unreadable-page
  warnings are capped at 10 per site per term, counted in
  `scrape.description_warnings`, and rate-limit warnings trip the shared
  cooldown. Description backfill waits for the next run when those page reads
  are throttled.
- Lazy descriptions: `scrapers.linkedin_fetch_description` is now `false`.
  The search returns cards only; a small capped batch of surviving job pages
  was fetched after filtering in that release (raised to 200 per run in
  1.4.0). A 10-job canary returned in 0.6 s instead of minutes.
- A 429 warning on description reads no longer causes a burst of immediate
  retries; the backfill is skipped for that run.

### Telegram message quality

- Removed the `Worth a look — …` header and footer. Undecided jobs are sent
  as ordinary job blocks.
- Every message body is now **whole sentences around 500 characters**
  (target 500, hard cap 600). Truncation never appends `...` and never ends
  on a fragment such as `Analysis of the client’s...`.
- Company and title are on separate lines; location is omitted from the
  header.
- A summary is used only when it is substantive and ends with punctuation;
  otherwise the description is cleaned, board metadata stripped, and
  sentence-trimmed.
- Recent approved notifications with no summary are re-enriched and sent a
  plain correction (no special header).

### Enrichment

- The prompt keeps the reliable 3-5 sentence wording; a stricter
  450-550-character variant made the model return empty content.
- Parsing retries with a larger token budget, then falls back to one-job
  calls, so one malformed batch no longer loses all five summaries.
- Input is uncapped; the full posting is sent (the model has a 1M-token
  context). Output starts at 1,200 tokens and doubles on retry. Summaries
  ending in an ellipsis are rejected.

## 1.1.0 — 2026-11-25

### Reliability

- Pin a working model (`deepseek/deepseek-v4.1-flash-1017`) and send a model
  canary before every scheduled run (1024 tokens; the initial 64/256-token
  budgets returned empty content on reasoning models). A canary failure
  records a failed run and skips the cycle instead of burning the run's LLM
  budget.
- `llm_call` retries empty content once, then raises `LLMEmptyResponseError`.
  `multi_pass` raises when every pass failed; an outage can no longer look
  like a job with an "uncertain" verdict.
- Unfinished runs are adopted on startup and before a run, so a restart
  cannot leave a permanent `finished_at IS NULL` row.
- `/health` returns `degraded` with reasons when the last run failed, a run
  never finished, or the schema is behind.
- Restore `llm.call` telemetry (tokens, latency, retries, status), written
  through the worker-thread queue.
- The OpenRouter attribution referer is env-configurable
  (`OPENROUTER_REFERER`) with a neutral default.

### Cost and accuracy

- `classification.n_passes` (production: 1) replaces three identical passes
  per job. Escalate to three only when a verdict contradicts itself
  (`fit=yes` while `role_relevant=false`). Passes now send `seed` and
  `temperature`.
- `classification.batch_size: 50` shares the ~8.7k-token system prompt across
  fifty jobs per call. A 50-job live benchmark with full descriptions used
  **one** call, 39.5k input / 18.4k output tokens, 174 s, and returned 50/50
  verdicts. The output
  budget is 30.5k tokens at fifty jobs; the old 3.5k cap truncated the
  array. Responses are mapped by `index` (0-based, with a complete 1-based
  fallback); a missing index leaves the job undecided and retried rather
  than mispaired.
- A decided `uncertain` job is terminal: it is sent once in a review digest
  (`data/.last_review_digest.json`, job-id keyed) instead of being
  re-classified every two hours for seven days. Only transport/empty
  failures are requeued.
- The prompt names the administrative and retail-sales titles the candidate
  avoids; `multipass-v3` marks the change.
- Notification dedup suppresses a LinkedIn repost by
  `(company_key, normalized title)` over 14 days.
- GICS tie-breaking uses `gics_confidence` instead of the role confidence.

### LLM attribution

- Every LLM request now carries `HTTP-Referer`, `X-OpenRouter-Title` and the
  legacy `X-Title` alias. The referer is read per call from
  `OPENROUTER_REFERER`; the old import-time constant froze the neutral
  placeholder before `.env` loaded, so OpenRouter could not attribute the
  requests to the app.
- Enrichment no longer falls back to the local proxy when `ai.endpoint` is
  missing; a proxy request may not forward attribution. Each `llm.call` event
  records the referer and app title, so attribution is auditable.

### Telegram message quality

- A job message now uses the enriched summary when present, otherwise up to
  600 characters of the cleaned description (the old cap was 250), then the
  URL. A job with neither gets an explicit "no description supplied" line
  instead of a blank gap.
- Jobs with an empty/short description are repaired from their LinkedIn page
  before classification (cap 5 per run) and before the review digest (cap 3),
  so a throttled search does not produce a title-only notification.
- Notifications that already went out blank are repaired at the end of a run:
  fetch the page, enrich, and send a labelled correction once, capped at five
  jobs and only after a successful send updates the row.
- The review digest uses the same rich per-job layout as a normal
  notification, not a one-line bullet list, and enriches review jobs before
  sending so the body is a short summary rather than the board's
  `Location:/Job ID:/Company Name:` metadata block.

### Docs

- AGENTS.md, README.md and IMPROVEMENTS.md updated for the new behaviour,
  including the review digest, canary, and requeue semantics.
