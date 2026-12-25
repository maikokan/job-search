# Improvements — findings and plan

_A living document. Historical measurements are kept as evidence; section 2
records what each pass changed, with the latest **current state (1.4.0,
2026-12-26)** at the top. Section 3 is the ranked backlog. Every number below
was measured against the running instance, not estimated, unless a line says
otherwise._

The service: a long-lived daemon that scrapes LinkedIn, asks an LLM to
classify each employer's GICS sub-industry code (and judge role relevance in
the same call), enriches the survivors, and notifies on Telegram. Web UI on
`127.0.0.1:8185`, SQLite at `data/jobs.db` as the system of record, one writer
(the daemon pipeline), everything else read-only.

---

## 1. Evidence

_Measured before the 2026-11-25 pass. Section 2 records what changed; where
the two disagree, section 2 is the current behaviour. In 1.4.0 the
deterministic filter no longer drops any job (hints only), descriptions are
fetched before classification, and pruning is on, so the old "93% discarded"
flow no longer describes the pipeline._

### 1.1 The unit economics of a run

Measured from the `runs` and `run_log` tables (run 1736, a typical run):

| Stage | Cost |
|---|---|
| scraped | 579 rows across 7 search terms |
| new after dedup | 253 (326 were already known) |
| survived the filters | **18** — location, title reject-words, blocked company (historical: filters dropped jobs then; since 1.4.0 they only annotate hints and every new deduped job goes to the LLM) |
| re-queued `unknown` rows | +30 |
| LLM-classified | 48 jobs × 3 passes = **145 LLM calls** |
| notified on Telegram | 2 |
| wall clock | 480 s (scrape 340 s, classify 132 s, enrich 4 s, notify 1 s) |

Two consequences drove the 2026-11-25 pass (both historical; the current
pipeline is LLM-first, description-first and requeues only no-decision rows):

- **93 % of what we scraped was discarded before the LLM ever saw it.** The
  scrape stage was 60 % of the run because it fetched a job page per row
  (`linkedin_fetch_description`), so most of that 340 s was spent fetching
  descriptions for rows that were then thrown away. Current: lazy search
  cards, then description backfill before classification (default cap 200).
- **62 % of the LLM bill went to re-classifying the same stuck rows.** 30 of
  the 48 classified jobs were previously-`unknown` rows re-queued every two
  hours forever. Current: decided `uncertain` jobs are terminal and surfaced
  once in the review digest; only rows with no decision are requeued.

### 1.2 The multi-pass design did not do what its own comments claimed
_(Fixed 2026-11-25: seeds/temperature are now sent and production runs one
pass; the historical measurement is kept because it justified the change.)_

`src/gics.py:345` builds the request body as `{model, messages, max_tokens,
stream}` — there is **no `seed` and no `temperature`**, and the `prompt_builder`
in `src/pipeline.py` ignores its `seed` argument entirely. The three "passes
with different seeds" are therefore **byte-identical requests**; the only
variation is whatever sampling the LLM proxy does on its own. (The proxy does
vary: 7.6 % of classified jobs have disagreeing `role_relevant` across their
three passes.) Any work on adaptive passes must send a seed explicitly if it
wants independent samples.

### 1.3 The dependency gap

`python-jobspy` **1.1.82** was installed; **1.4.1** is current. Read from the
upstream source, not from the release notes alone:

| Change | Effect here |
|---|---|
| `scrape_jobs()` lost `**kwargs`; unknown kwargs now raise `TypeError` | our call passes `radius=50`, which 1.1.82 silently ignored → **0 jobs, one log line, run "succeeds"**. Verified by running our own `src/scrape.py` against 1.4.1. |
| `linkedin_fetch_description` → `fetch_description` (old name deprecated) | 1.1.82's `**kwargs` would silently ignore the new name — so the flag must be **feature-detected**, not renamed blindly. |
| per-board failures moved into `df.attrs["errors"]` / `["warnings"]` | the only in-band signal that a board was blocked or throttled. Previously every exception was swallowed. |
| HTTP 429 is no longer retried (1.1.82 retried 3× with 5/10/20 s backoff) | a throttled term truncates silently. A real 429 was observed against this workload. |
| LinkedIn no longer sends `f_WT` (the remote filter) and warns that the logged-out search ignores `is_remote` | our `search.is_remote: true` would become a knob that does nothing. |
| `tls-client` → `curl_cffi` | installs cleanly on CPython 3.14.4 (cp310-abi3 wheel, no compiler). |
| pandas 3 / numpy 2 lines | pandas 3 is a major-version break we have not validated; numpy 1.26.3 has no cp314 wheel and costs a 5.5-minute source build. |

A side-by-side live scrape of the same query under both versions returned the
**identical job URLs** — the upgrade does not change recall.

### 1.4 Two real bugs, found by reading rather than by a failing test

**The applications lifecycle was unreachable.** `src/db.py:set_application_status`
overwrote the fetched row with the status *string*:

```python
current = current[0] if current[0] is not None else "none"   # row -> string
current_applied = current[1]                                  # -> "p", a character
```

so `preserve_applied` was a single character, `'2026-11-18' < 'p'` was true,
and **every** `applied → rejected|offered` transition returned
`(False, "responded_at before applied_at")` without writing the row. The
`ghosted → rejected|offered` late-response path was broken the same way.
`set_application_dates` was unaffected, and no test covered either.

**A fresh database broke on the third startup.** `apply_v2_migrations` never
stamped schema versions 2, 3, 5 and 6, so the v6 block re-ran forever; its
unguarded `UPDATE companies ... WHERE article = 'blacklist'` ran against a
table whose `article` column had already been dropped:

```
call 1: OK
call 2: OK
call 3: OperationalError: no such column: article
```

The live database escaped this only because it carries stamps written by
June-era code that no longer stamps them — so **every new install**
(`install.sh` on a clean VPS) was one restart away from a dead daemon.

### 1.5 The UI was lying about itself

- `src/static/styles.css` (1,181 lines) was **never loaded**: `src/serve.py`
  injected a 351-line inline copy instead. `.description-box`, used by the job
  detail page, existed only in the file — so that box was unstyled in the
  browser.
- Jinja autoescape was **off everywhere**, so job titles, company names,
  descriptions and `runs.error` (a multi-line traceback) were injected as raw
  HTML.
- The quick-settings form wrote `classification.confidence_threshold`,
  `classification.description_max_chars`, `database.retention_days` and
  `search.is_remote` — all read by nothing — and showed a green "saved" flash.

---

## 2. What the passes changed

### Current state — 1.4.0 (2026-12-26)

- **LLM-first.** `desired_gics` is preference/context only (not a rejection
  or notification gate), and classification runs whenever AI is configured
  even with an empty list. Deterministic `filter()` only annotates
  `_title_reject_hints`, `_location_hint` and `_company_blocked`; it never
  drops a job. A blocked-company hint rejects sales/agency roles but allows
  non-sales finance roles, and `notify()` no longer hard-drops those matches.
  All new deduped jobs go to the LLM.
- **Filters and prompt.** The shipped config has three custom filters
  (Cantonese requirement, more than 5 years experience, sales-role
  exclusion). Prompt version is `multipass-v5-<filter hash>`; postings are
  untrusted data; GICS codes are validated against
  `data/gics_reference.csv`; filter evidence must be strict contiguous
  content-word phrase matches in the posting (empty quotes dropped when
  source text is present; ellipsis-separated fragments each contiguous);
  batch parsing rejects partial/duplicate 1-based indices; single-pass
  escalation is proactive on contradiction, abstention, missing role call,
  or low confidence, and attempted/failed escalation consumes 2 calls from the
  run budget up front. Missing AI config with `no_ai=False` raises a clear
  `RuntimeError` instead of auto-approving; the daemon requires model+endpoint
  and records a failed run if either is missing.
- **Description-first.** Missing descriptions are backfilled before
  classification up to `scrapers.description_backfill_max` (default 200; the
  code constant is `DESCRIPTION_BACKFILL_MAX`). Jobs still lacking a
  description are stored `unknown` with no decision and retried — never
  rejected title-only. Quiet runs (empty scrape, all duplicates) still process
  the undecided requeue/classify path before review digest/finalize.
  `--dry-run` is strictly side-effect free: no DB setup/migration (temporary
  SQLite schema), run rows, failure alert, lock file, writes/LLM/Telegram,
  description fetch, ghost sweep or prune. Ghost sweep and interval-gated
  prune run on every normal exit. Backfill orphans use configured passes/batch
  size/filters; description-less orphans stay approved/GICS-NULL for the next
  `--backfill`.
- **Retention is on.** Pruning deletes rejected rows after 90 days and
  unknown after 180, keeps approved rows with `-1`, and never deletes
  `notified=1` rows for any status; legacy statuses cascade their
  `verdicts`/`decisions`. Tracked applications are exempt; ghost sweep runs
  every non-dry run. Schema is v14 (repairs merged-company aliases/keys and
  normalizes UTC timestamps); migrations v4/v7/v9/v10/v11/v12/v13 recover
  stamped-but-missing columns; orphan runs adopt at 45 minutes.
- **Operations/security.** Cross-process run lock (`src/run_lock.py`) for
  CLI/scheduler/manual runs; `--db-path`/`--config` across commands; daemon
  config reload including scheduler settings, with YAML errors recorded as
  failed runs. Same-origin POST guard, redacted `/status`, scheduler included
  in `/health` running, newline-only list parsing (commas preserved),
  DOM/textContent GICS picker, guarded malformed run events, atomic
  quick-settings writes that refuse malformed config, and settings defaults
  matching config (`n_passes` 3, `batch_size` 1); `ai.enrich_batch_size`
  validated 1..50 with defensive enrichment coercion. Blocked/403/authwall
  scrape errors fail/degrade terms; enrichment coerces fit and retries partial
  batches; Telegram hard cap is 600 chars and missing creds return False;
  digest state writes are atomic. Blocked-company hints and notification dedup
  resolve canonical aliases/variants; requeue/review/deferred selectors carry
  `company_key`.
- **Current test suite:** 579 passed, 8 xfailed; `ruff check src/ tests/` and
  `mypy src/` are clean. Package version 1.4.0.

### Earlier passes

The 2026-11-18 pass fixed the schema/UI/prompt-contract defects above. The
2026-11-25 pass attacked the measured waste and the silent-loss path:

- **Model health.** Pinned `deepseek/deepseek-v4.1-flash-1017`; one canary
  per scheduled cycle (now 1024 tokens; the initial 64/256-token budgets
  returned empty content on reasoning models); a canary failure records a
  failed run and skips the cycle. `llm_call` retries empty content once, then
  raises `LLMEmptyResponseError`; `multi_pass` raises when every pass failed
  instead of manufacturing "uncertain" verdicts. `llm.call` telemetry
  (tokens, latency, retries, status) is restored, written through the
  worker-thread queue.
- **Cost.** `classification.n_passes: 1`; escalation to 3 only on a
  self-contradictory verdict (`fit=yes` + `role_relevant=false`).
  `classification.batch_size: 50` shares the ~8.7k-token system prompt across
  fifty jobs; a live benchmark with full descriptions used one call for fifty
  jobs, 39.5k input / 18.4k output tokens, 173.7 s, with 50/50 verdicts. A decided `maybe` is
  terminal and goes to a once-only review digest instead of being
  re-classified every two hours for seven days. Expect roughly a 90 % cut in
  daily LLM calls (≈1,700 → ≈150–250), with the caveat that the first live
  week must confirm it.
- **Accuracy.** The review digest surfaces the 43-of-48 undecided jobs whose
  only problem was "level unknown" (BNP/SocGen/Nomura/HKEX roles were being
  aged out unseen). The prompt now names the admin/retail-sales titles the
  candidate avoids. `_majority_or_highest_confidence` uses
  `gics_confidence` when breaking a GICS tie instead of the role confidence.
  Notification dedup suppresses a LinkedIn repost by `(company_key,
  normalized title)` over 14 days.
- **Ops.** Unfinished runs are adopted on startup and before a cycle;
  `/health` reports `degraded` with reasons; passes carry `seed` and
  `temperature`; the attribution referer is an env-overridable neutral
  placeholder rather than a personal hostname.

The 2026-11-27 pass added:

- **JobSpy 1.5.0, LinkedIn only.** Per-unreadable-page warnings are capped,
  counted and used to trip the cooldown; a blocked page stops the description
  backfill instead of retrying in a burst (1.4.0 also fails/degrades terms on
  403/authwall blocks and forwards `scrapers.proxies`). SEEK/JobsDB is
  available in 1.5.0 but deliberately unused.
- **Lazy descriptions.** `linkedin_fetch_description: false`; the search
  returns cards (a 10-job canary: 0.6 s). The number of survivor pages fetched
  is capped at **200** per run since 1.4.0 (it was a smaller capped batch in
  this pass). This removes most of the scrape wall clock and the biggest
  source of 429s.
- **Message quality.** No review header/footer; company and title on separate
  lines; body is whole sentences around 500 characters with a hard 600-char
  cap and no ellipsis or fragment endings. Review jobs are enriched first.
- **Enrichment reliability.** Parse retry with a larger budget, one-job
  fallback for partial batches, fit coercion (`_coerce_fit` clamps 0–10 and
  turns invalid values into `None`), a summary must be substantive and end
  with punctuation; the old 3k input cap was removed (full posting is sent).
  Recent approved notifications without a summary are re-enriched and sent a
  plain correction.

Current state after 1.4.0: pruning is on (not off); schema is v14; precision
is still unmeasured because the rating/application routes do not exist; the
search-term/location mix has not been re-measured; the remaining open items
are tracked below.

---

## 3. Ranked backlog — deliberately not in this pass

Ordered by value per unit of risk.

1. ~~**Cap the requeue cohort by attempt count, not just age.**~~
   **Addressed 2026-11-25:** decided `uncertain` rows are no longer requeued at
   all; the review digest surfaces them once. `requeue_max_age_days` now only
   bounds rows whose LLM calls failed, so an attempt counter is no longer the
   binding constraint.
2. ~~**Adaptive passes (1 pass, escalate to 3).**~~ **Addressed 2026-11-25,
   extended 2026-12-26:** `classification.n_passes: 1`, with proactive
   escalation to 3 total passes on a self-contradictory verdict, an
   abstention (`fit=maybe`/missing), a missing role call, or low fit/GICS
   confidence (<0.65); if extra passes cannot run, the job surfaces as
   uncertain. The replay evidence below justified dropping to one pass.
   Replaying the *real*
   `aggregate_verdicts` over all 9,658 stored 3-pass jobs: a scheme that runs
   one pass and escalates only when the single pass is not decisive costs
   **38 %** of the calls, agrees with the 3-pass outcome on **99.8 %** of jobs
   and **misses 0 of 986** notify decisions. Two corrections to the first
   draft of that plan: the escalation signal must also escalate when the
   verdict is *unusable* (a parse failure yields an empty verdict, and a
   single empty pass would otherwise be read as "uncertain" and never
   re-tried), and it must be run **after** the requeue cap, because the live
   population is dominated by low-confidence-by-construction rows and will
   escalate far more often than the 7 % the replay measured.
3. ~~**A retention policy.**~~ **Addressed 2026-11-27 (1.2.0), refined
   2026-12-26:** pruning is on — 24 h interval, rejected after 90 days,
   unknown after 180, approved kept (`-1`); `notified=1` rows are preserved
   for all statuses and tracked applications are exempt. `job-search vacuum`
   runs `wal_checkpoint(TRUNCATE)` + `VACUUM` against a stopped service.
   (Original evidence: pruning was off at `interval_hours: 168` with every
   cutoff `-1`, 122 MB and growing, descriptions 44 % of it.)
4. ~~**Fix the backup instruction.**~~ **Addressed:** `cp data/jobs.db` is
   not safe for a WAL database; use `sqlite3 data/jobs.db ".backup out.db"`
   (or `VACUUM INTO`).
5. **Decide the fate of the DB-layer features with no HTTP surface.** Still
   open. The `companies`, `company_aliases`, `application_status` and
   `user_rating` tables are fully implemented in `src/db.py` (schema v4–v10)
   but **no route reads them** — `/companies`, `/applications`,
   `/jobs/{id}/rating` and the export endpoints do not exist in this tree.
   Either build the UI for them or delete the dead schema; carrying both is
   what made `AGENTS.md` and this repository disagree with each other.
6. **Implement or delete the stubs.** `job-search replay` prints "not yet
   implemented" and returns 0; `POST /jobs/{id}/replay` returns `202
   {"note": "replay not implemented yet"}`. The job detail page no longer
   links the HTTP stub (a button that navigated to raw JSON looked broken),
   but both should still either work or fail loudly.
7. **Close the observability hole in the failure streak.** A run that scraped
   nothing and classified nothing is *neutral* — the streak counter skips it —
   so "every term was throttled" still never raises an alert. **Partially
   addressed:** `pipeline.run` already raises when every term errored and no
   jobs came back, and the model canary now turns a no-output cycle into a
   failed run. A partial throttle still stays a warning.
8. ~~**Send a seed with the LLM request.**~~ **Addressed 2026-11-25:**
   `llm_call` sends `seed` and `temperature`; the primary vote is 0.0 and the
   escalation 0.7.
9. **Keep the broad `except Exception` blocks intentional.** `ruff` now
   enables `BLE001`; the deliberate blind catches carry `# noqa: BLE001` at
   the site so each stays explicit. New blind catches should either narrow
   or document why.
10. **Run the daemon as a dedicated user.** `install.sh` writes a systemd unit
    with `User=root` while `data/` is owned by `dbui`. The web UI has no
    authentication; 1.4.0 added a same-origin CSRF guard for writes, but it
    is still safe only because it binds `127.0.0.1` — expose it and
    `/settings/save` becomes a remote config rewrite.
11. **Re-check `results_per_term` after the upgrade.** The upstream paging
    change means more search requests per term; the first canary run should
    measure the real page count per term before the depth is adjusted.


## Current state — 2026-12-26 deployment and remediation

Schema v14 and version 1.4.0 are deployed to the live service. The initial
existing-data remediation (936 deterministic cleanups + 996 LLM v5 re-judgments + round-2 residual cleanup/FP recovery) moved the DB to 2,311 approved / 10,877 rejected / 636 unknown:
invalid-GICS approvals are 0, review-digest/requeue status mismatches are
limited to 11 deliberate overrides, and the remaining approved inbox still
contains 527 outside-desired-GICS rows (mostly finance-adjacent roles the LLM
explicitly judged notify) plus 808 historical missing summaries/fit scores and
some duplicate company/title history. Further improvements: backfill missing
summaries for old approvals, dedup historical inbox rows, and re-run the audit
sample periodically as the new v5 prompt accumulates data.
