"""Pipeline orchestrator: scrape → filter → classify → enrich → notify → prune.

Recombined after the 2026-09-02 working-tree incident. Sources:
- My session transcript reads (covering ~lines 1-101, 101-243, 243-330,
  330-395, 395-452, 452-502, 600-660, 660-803, 803-852, 852-953 with some
  5-15 line gaps per read window).
- fix-2 session dump: covers ~430-515 + ~690-729 (pre-edit + post-edit
  overlays for profile prepend + multipass-v2).
- pyc dump (src/__pycache__/pipeline.cpython-314.pyc from fix-2's import
  sanity run): complete function inventory + all string constants used
  for cross-checking.
- Adaptation from HEAD (W15) pipeline.py for the llm_call params and
  envelope around the existing multi-pass block.

The resulting file should be byte-identical-or-near for the prompt builder
and llm_caller regions (those are 1:1 with fix-2's output) and high-fidelity
for the rest. The unknown regions (502-600 gap tail of _backfill_orphans
and the filter body) are assembled from the pyc disassembly's string
constants and structural hints.
"""
import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.classification_models import Decision
from src.config import ValidatedConfig, validate_classification_config
from src.db import (
    _normalize_company_key,
    ghost_stale_applications,
    job_id,
    prune_due,
    prune_mark_done,
    prune_per_status,
    reject_and_remove,
    setup_database,
    store_job,
)
from src.enrich import enrich_batch
from src.gics import UNKNOWN_CODE
from src.orchestrate import classify_and_persist
from src.profile import load_profile, profile_to_prompt_text
from src.scrape import filter_by_reject_words, filter_location, search_all
from src.telegram import notify_telegram, notify_unknowns_digest


logger = logging.getLogger(__name__)


class Pipeline:
    """Job search pipeline. Each method is independently testable."""

    def __init__(self, config: dict, validated: 'ValidatedConfig', no_ai: bool = False, dry_run: bool = False, backfill: bool = False, tracker=None, runlog=None):
        self.config = config
        self.validated = validated
        self.no_ai = no_ai
        self.dry_run = dry_run
        self.backfill = backfill
        self._tracker = tracker
        self._runlog = runlog
        self._run_id: int | None = None
        self._db_path = str(Path(__file__).parent.parent / self.config.get("database", {}).get("path", "data/jobs.db"))
        self.classification_config = validate_classification_config(config)
        # Thread the resolved API key into the ai config dict so downstream
        # LLM callers can read ai_config.get('api_key', '').
        if self.config.get("ai") and validated:
            self.config["ai"]["api_key"] = validated.ai_api_key

    def _setup_logging(self):
        root = logging.getLogger()
        if not root.handlers:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            )

    # --- RunTracker helpers (no-op if no tracker) ----------------------------

    def _track_scraped(self, n: int) -> None:
        if self._tracker:
            self._tracker.jobs_scraped += n

    def _track_new(self, n: int) -> None:
        if self._tracker:
            self._tracker.jobs_new += n

    def _track_llm_call(self) -> None:
        if self._tracker:
            self._tracker.llm_calls_made += 1

    def _track_notified(self, n: int) -> None:
        if self._tracker:
            self._tracker.jobs_notified += n

    def _track_rejected(self, n: int) -> None:
        if self._tracker:
            self._tracker.jobs_rejected += n

    def _track_uncertain(self, n: int) -> None:
        if self._tracker:
            self._tracker.jobs_uncertain += n

    @contextmanager
    def _stage(self, name: str) -> Iterator[None]:
        """Time a pipeline stage on the RunTracker (no-op if no tracker).

        The tracker is only attached on the daemon path; CLI one-shots and
        tests run without it. Wrapping with `_stage` lets the same `with`
        line work in both cases without conditional logic in the run() body.
        """
        if self._tracker is not None:
            with self._tracker.time_stage(name):
                yield
        else:
            yield

    def _store_job(self, conn, j: dict) -> bool:
        """Persist a job, tagging it with the current run's id (daemon path).

        `run_id` is set from `Pipeline.run(run_id=...)` — the value the
        RunTracker just inserted for this run. CLI one-shots call `run()`
        without a run_id, so their jobs are stored with run_id=NULL; those
        won't show up under a run's job list.
        """
        j['run_id'] = self._run_id
        if self._run_id is None:
            logger.warning(
                "store_job called without a run_id — this job (%s) won't "
                "appear on /runs/{id} for the current run",
                j.get('url', ''),
            )
        return store_job(conn, j)

    def run(self, run_id: int | None = None) -> None:
        """Run full pipeline: backfill → scrape → filter → classify → enrich → notify → prune.

        Everything that touches the DB shares a single
        connection inside a single transaction (when not in dry-run mode). If
        any step raises, the changes are rolled back together rather than
        leaving the DB in a half-updated state.

        If `run_id` is provided (daemon path), a RunLogger is created that
        writes structured events to `run_log` for the given run_id.
        """
        logger.info("Starting job search pipeline")
        prune_cfg = self.validated.database.prune
        self._run_id = run_id

        conn = setup_database(self._db_path)

        # Create RunLogger if we have a run_id. The logger shares the
        # pipeline's connection so events are in the same transaction.
        rl = None
        if run_id is not None:
            from src.observability import RunLogger
            rl = RunLogger(run_id, conn)
            self._runlog = rl

        try:
            if rl:
                rl.event("pipeline.start", message="pipeline run starting",
                         terms=self.config.get("search", {}).get("terms"),
                         locations=self.config.get("search", {}).get("locations"),
                         no_ai=self.no_ai, dry_run=self.dry_run, backfill=self.backfill)

            # Backfill orphans: re-classify any active rows that slipped through
            # the new pipeline (e.g. migrated from a legacy rejections.db that
            # didn't track scraped_at, or stored before classification was added).
            # Idempotent — only touches active jobs that have no gics_code.
            # Opt-in: only runs when --backfill is passed.
            if self.backfill and not self.no_ai and not self.dry_run:
                logger.info("Backfill mode: re-classifying active jobs")
                if rl:
                    rl.event("pipeline.backfill", message="backfill mode active")
                self._backfill_orphans(conn)

            # --- Scrape ---
            terms = self.config.get("search", {}).get("terms", ["intern"])
            locations = self.config.get("search", {}).get("locations", ["Hong Kong"])
            logger.info(f"Scraping: {len(terms)} terms × {len(locations)} locations")
            if rl:
                rl.event("scrape.start", stage="scrape",
                         terms=terms, locations=locations,
                         results_per_term=self.config.get("search", {}).get("results_per_term"),
                         hours_old=self.config.get("search", {}).get("hours_old"),
                         is_remote=self.config.get("search", {}).get("is_remote"))
            with self._stage("scrape"):
                jobs = search_all(terms, locations, self.config, runlog=rl)
            logger.info(f"Fetched: {len(jobs)} jobs")
            self._track_scraped(len(jobs))
            if rl:
                rl.event("scrape.end", stage="scrape", jobs_total=len(jobs))
                rl.metric("scrape.jobs_total", len(jobs), stage="scrape")

            if not jobs:
                logger.info("No jobs found")
                if rl:
                    rl.event("pipeline.end", message="no jobs found, run complete", success=False)
                    rl.system_snapshot()
                # Commit so the events above survive: RunLogger writes through
                # this connection and the row would otherwise be rolled back.
                conn.commit()
                return

            # --- Dedup ---
            new_jobs = self._deduplicate(conn, jobs)
            logger.info(f"New: {len(new_jobs)}, dupes: {len(jobs) - len(new_jobs)}")
            self._track_new(len(new_jobs))
            if rl:
                rl.event("filter.dedup", stage="scrape",
                         jobs_total=len(jobs), jobs_new=len(new_jobs),
                         dupes=len(jobs) - len(new_jobs))

            if not new_jobs:
                logger.info("All jobs are duplicates")
                if rl:
                    rl.event("pipeline.end", message="all jobs duplicates, run complete", success=False)
                    rl.system_snapshot()
                # Commit so the events above survive: RunLogger writes through
                # this connection and the row would otherwise be rolled back.
                conn.commit()
                return

            # --- Filter ---
            new_jobs = self.filter(conn, new_jobs)
            logger.info(f"After filters: {len(new_jobs)} jobs")
            if rl:
                rl.event("filter.reject_words", stage="scrape",
                         jobs_before=len(jobs), jobs_after=len(new_jobs),
                         rejected=len(jobs) - len(new_jobs))

            # --- Re-classify uncertain jobs from previous runs ---
            uncertain_jobs = self._fetch_uncertain_jobs(conn)
            if uncertain_jobs:
                # Merge uncertain jobs with new jobs for classification.
                # Dedup by URL so we don't classify the same job twice.
                existing_urls = {j.get('url', '') for j in new_jobs}
                fresh_uncertain = [j for j in uncertain_jobs if j.get('url', '') not in existing_urls]
                if fresh_uncertain:
                    # Re-apply the title reject-word gate. Requeued jobs were
                    # filtered on their first scrape only; reject words may
                    # have changed since, and this is also the only place
                    # jobs can re-enter the pipeline. Matches are marked
                    # rejected and never re-classified/enriched.
                    before = len(fresh_uncertain)
                    fresh_uncertain = self._reject_title_words(conn, fresh_uncertain)
                    if rl and len(fresh_uncertain) < before:
                        rl.event(
                            "classify.requeue.rejected", stage="classify",
                            reason="title_reject_word",
                            requeued_jobs_rejected=before - len(fresh_uncertain),
                        )
                if fresh_uncertain:
                    new_jobs.extend(fresh_uncertain)
                    logger.info(f"Added {len(fresh_uncertain)} uncertain jobs to classification queue")
                    if rl:
                        rl.event("classify.requeue", stage="classify",
                                 requeued_jobs=len(fresh_uncertain))

            # --- Classify ---
            if self.no_ai:
                all_matched = []
                for j in new_jobs:
                    j['gics_code'] = None
                    j['gics_confidence'] = 0.0
                    j['industry'] = ''
                    if not self.dry_run:
                        self._store_job(conn, j)
                    all_matched.append(j)
            else:
                if rl:
                    rl.event("classify.start", stage="classify",
                             jobs_to_classify=len(new_jobs),
                             n_passes=self.config.get("classification", {}).get("n_passes", 3))
                with self._stage("classify"):
                    all_matched = self.classify_and_match(conn, new_jobs, runlog=rl)
            logger.info(f"Matched: {len(all_matched)} jobs")
            if rl:
                rl.event("classify.end", stage="classify",
                         jobs_matched=len(all_matched),
                         jobs_rejected=len(new_jobs) - len(all_matched))
                rl.metric("classify.jobs_matched", len(all_matched), stage="classify")

            if not all_matched:
                logger.info("No jobs to enrich")
                if rl:
                    rl.event("pipeline.end", message="no matches, run complete", success=False)
                    rl.system_snapshot()
                # Commit so the events above survive: RunLogger writes through
                # this connection and the row would otherwise be rolled back.
                conn.commit()
                return

            # --- Enrich ---
            if not self.no_ai and not self.dry_run:
                if rl:
                    rl.event("enrich.start", stage="enrich",
                             jobs_to_enrich=len(all_matched))
                with self._stage("enrich"):
                    self.enrich(all_matched, conn, runlog=rl)
                if rl:
                    rl.event("enrich.end", stage="enrich",
                             jobs_enriched=len(all_matched))
                    rl.metric("enrich.jobs_enriched", len(all_matched), stage="enrich")

            # --- Notify ---
            # Commit the classify/enrich work first. RunLogger writes through
            # this same connection, so without a commit here every notify.*
            # event emitted below is rolled back if notify raises — which is
            # why 389 failing runs had zero notify% events despite Telegram
            # having been called.
            conn.commit()
            if rl:
                rl.event("notify.start", stage="notify",
                         jobs_to_notify=len(all_matched))
            with self._stage("notify"):
                matched_jobs, unknown_jobs = self.notify(all_matched, conn, runlog=rl)
            # `_track_notified` was defined but never called, so runs.jobs_notified
            # stayed 0 for every run — /status, /ui and the failure-streak check
            # all read that column.
            self._track_notified(len(matched_jobs))
            if rl:
                rl.event("notify.end", stage="notify",
                         matched_count=len(matched_jobs),
                         unknown_count=len(unknown_jobs))
                rl.metric("notify.jobs_notified", len(matched_jobs), stage="notify")
                rl.metric("notify.jobs_unknown", len(unknown_jobs), stage="notify")

            # --- Daily UNKNOWN digest ---
            # Jobs whose company GICS code couldn't be determined get
            # bundled into a daily digest (deduplicated by telegram.py
            # via data/.last_unknowns_digest.json). Without this call
            # they sit in the DB with notified=0 forever.
            if unknown_jobs and not self.dry_run:
                if rl:
                    rl.event("notify.digest.start", stage="notify",
                             unknown_count=len(unknown_jobs))
                digest_sent = self.send_unknowns_digest(unknown_jobs)
                if rl:
                    rl.event("notify.digest.end", stage="notify",
                             success=digest_sent)
                    rl.metric("notify.digest_sent", int(digest_sent),
                              stage="notify")

            # --- Ghosted sweep ---
            ghost_cfg = self.config.get("database", {}).get("application", {})
            ghosted_after_days = int(ghost_cfg.get("ghosted_after_days", 0))
            if ghosted_after_days > 0 and not self.dry_run:
                if rl:
                    rl.event(
                        "ghost_sweep.start", stage="ghost_sweep",
                        ghosted_after_days=ghosted_after_days,
                    )
                ghosted_count = ghost_stale_applications(
                    conn,
                    ghosted_after_days=ghosted_after_days,
                )
                if ghosted_count:
                    logger.info(
                        f"Ghosted sweep: marked {ghosted_count} stale applications as ghosted "
                        f"(threshold={ghosted_after_days}d)"
                    )
                if rl:
                    rl.event(
                        "ghost_sweep.complete", stage="ghost_sweep",
                        ghosted_after_days=ghosted_after_days,
                        ghosted=ghosted_count,
                    )

            # --- Prune ---
            # Honors `database.prune.interval_hours` (decoupled from
            # scrape cadence) and the per-status cutoffs
            # `database.prune.{approved,rejected,unknown}_days`.
            # Per-status days accept: positive N = older-than-N cutoff,
            # 0 = delete immediately, -1 = never prune that status.
            #
            # `notified=1` jobs are always kept: they are the user's
            # inbox. Jobs with a non-null `application_status` other than
            # 'none' are also protected (user is tracking them).
            # See src/db.py:prune_per_status for the rules.
            if prune_due(conn, interval_hours=prune_cfg.interval_hours):
                logger.info(
                    f"Pruning: approved>{prune_cfg.approved_days}d "
                    f"rejected>{prune_cfg.rejected_days}d "
                    f"unknown>{prune_cfg.unknown_days}d"
                )
                deleted = prune_per_status(
                    conn,
                    approved_days=prune_cfg.approved_days,
                    rejected_days=prune_cfg.rejected_days,
                    unknown_days=prune_cfg.unknown_days,
                )
                prune_mark_done(conn)
                total = sum(deleted.values())
                logger.info(f"Prune: deleted {total} rows ({deleted})")
                if rl:
                    rl.event("prune.complete", stage="prune",
                             approved_deleted=deleted.get("approved", 0),
                             rejected_deleted=deleted.get("rejected", 0),
                             unknown_deleted=deleted.get("unknown", 0),
                             total_deleted=total)
                    rl.metric("prune.total_deleted", total, stage="prune")

            conn.commit()
            if rl:
                rl.event("pipeline.end", message="run complete", success=True,
                         jobs_scraped=self._tracker.jobs_scraped if self._tracker else None,
                         jobs_matched=len(all_matched),
                         jobs_notified=len(matched_jobs) if matched_jobs else 0)
                rl.system_snapshot()
                # Second commit: the events above are written through this
                # connection and would be lost at close otherwise (every run
                # had pipeline.start but no pipeline.end).
                conn.commit()
            logger.info("Pipeline run complete")

        except Exception:
            conn.rollback()
            logger.exception("Pipeline run failed; rolled back")
            if rl:
                rl.event("pipeline.error", message="pipeline run failed", success=False)
                rl.system_snapshot()
                # Keep the error event even though the data changes are rolled
                # back — it is what makes a failed run diagnosable in /runs.
                conn.commit()
            raise
        finally:
            conn.close()

    def _deduplicate(self, conn, jobs: list[dict]) -> list[dict]:
        """Remove jobs already in DB (and de-dup within the batch itself)."""
        cur = conn.cursor()
        # First pass: de-dupe within the input batch by job id. The previous
        # implementation also did this with a `seen_urls` set; preserved here.
        new_jobs = []
        seen_in_batch: set[str] = set()
        candidates: list[tuple[str, dict]] = []
        for j in jobs:
            url = j.get('url', '')
            jid = job_id(url)
            if jid in seen_in_batch:
                continue
            seen_in_batch.add(jid)
            candidates.append((jid, j))

        # Second pass: one batched query for all candidates, instead of one
        # round-trip per candidate. With ~100 jobs/run this is 100 queries
        # collapsed to 1 — small absolute win but trivial to do.
        if not candidates:
            return new_jobs
        placeholders = ",".join("?" * len(candidates))
        existing_ids = {
            row[0] for row in cur.execute(
                f"SELECT id FROM jobs WHERE id IN ({placeholders})",
                [jid for jid, _ in candidates],
            ).fetchall()
        }
        for jid, j in candidates:
            if jid not in existing_ids:
                j['id'] = jid
                new_jobs.append(j)
        return new_jobs

    def _fetch_uncertain_jobs(self, conn) -> list[dict]:
        """Fetch jobs with status='unknown' for re-classification.

        These are jobs where the LLM was unsure about role relevance on
        a previous run. They sit in the DB as uncertain and get re-classified
        on every pipeline run until they resolve to 'notify' or 'reject'.
        """
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, company, location, url, description, "
            "gics_code, industry, gics_confidence "
            "FROM jobs WHERE status = 'unknown'"
        )
        rows = cur.fetchall()
        if not rows:
            return []
        jobs = [dict(r) for r in rows]
        logger.info(f"Re-classifying {len(jobs)} uncertain jobs from previous runs")
        return jobs

    def _backfill_orphans(self, conn) -> None:
        """Re-classify active rows that have no gics_code.

        Catches jobs that slipped through the new pipeline (e.g. rows migrated
        from a legacy rejections.db that didn't track scraped_at). After two
        classification attempts, jobs that still don't get a gics_code — or
        whose code is not in desired_gics — are marked rejected so they no
        longer sit in the active limbo.
        """
        desired_gics = set(self.validated.desired_gics)
        ai_config = self.config.get("ai", {})

        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, company, location, url, description, "
            "gics_code, industry, gics_confidence "
            "FROM jobs WHERE status='approved' AND gics_code IS NULL"
        )
        rows = cur.fetchall()
        if not rows:
            return

        logger.info(f"Backfill: re-classifying {len(rows)} orphan active jobs")
        orphans = [dict(r) for r in rows]

        # Multi-pass classification via orchestrate
        from src.gics import llm_call as _llm_call
        from src.multi_pass import DEFAULT_N_PASSES

        def _llm_caller(system, user, **kwargs):
            return _llm_call(
                system, user,
                model=ai_config.get("model", ""),
                api_key=ai_config.get("api_key", ""),
                endpoint=ai_config.get("endpoint", ""),
                runlog=self._runlog,
                cache_role="classify",
                prompt_version="multipass-v2",
                tracker=self._tracker,
            )

        profile_block = profile_to_prompt_text(load_profile())

        def _prompt_builder(jobs, seed):
            lines = []
            for i, j in enumerate(jobs):
                company = j.get("company", "")
                title = j.get("title", "")
                desc = (j.get("description") or "")[:1500]
                lines.append(f"{i+1}. Company: {company} | Title: {title} | Description: {desc}")
            return "CANDIDATE PROFILE:\n" + profile_block + "\n\n" + "\n".join(lines)

        # Each job classified individually so each gets its own multi-pass verdict
        decisions: list[Decision] = []
        for j in orphans:
            batch_decisions = classify_and_persist(
                conn=conn,
                jobs=[j],
                ai_config=ai_config,
                prompt_version="backfill-multipass-v2",
                model=ai_config.get("model", ""),
                prompt_builder=_prompt_builder,
                llm_caller=_llm_caller,
                n_passes=DEFAULT_N_PASSES,
            )
            decisions.extend(batch_decisions)

        # Refresh orphans from DB to get updated gics_code/status, then promote
        # anything whose verdict puts it into a desired_gics bucket and is
        # role-relevant; otherwise mark rejected so it leaves active limbo.
        for j, d in zip(orphans, decisions):
            jid = j["id"]
            if d.aggregated_gics_code and d.aggregated_gics_code in desired_gics:
                if d.aggregated_role_relevant is True:
                    # Leave as approved; status update handled by orchestrator.
                    pass
                else:
                    reject_and_remove(conn, j, 'gics_not_desired_role_irrelevant', str(d.aggregated_gics_code))
            else:
                reject_and_remove(conn, j, 'gics_not_desired', str(d.aggregated_gics_code or 'None'))

    @staticmethod
    def _is_blocked(conn, j: dict) -> bool:
        """Check (dry-run only) whether a job's company is blocked."""
        key = _normalize_company_key(j.get("company", "") or "")
        if not key:
            return False
        row = conn.execute(
            "SELECT 1 FROM companies WHERE key = ? AND status = 'blocked' LIMIT 1",
            (key,),
        ).fetchone()
        return row is not None

    def filter(self, conn, jobs: list[dict]) -> list[dict]:
        """Apply location + title reject word filters."""
        reject_words = self.validated.reject_words

        passed, loc_rejected = filter_location(jobs)
        for j in loc_rejected:
            if not self.dry_run:
                reject_and_remove(conn, j, 'location_mismatch', j.get('location', ''))
        self._track_rejected(len(loc_rejected))

        if reject_words:
            passed = self._reject_title_words(conn, passed)

        # Blocked gate: reject if the company key appears in companies with
        # status='blocked'. Only runs for jobs with a non-empty company key,
        # and only on new scrape — never re-classify existing rows.
        if not self.dry_run:
            kept = []
            bl_rejected = 0
            for j in passed:
                key = _normalize_company_key(j.get("company", "") or "")
                if not key:
                    kept.append(j)
                    continue
                row = conn.execute(
                    "SELECT 1 FROM companies WHERE key = ? AND status = 'blocked' LIMIT 1",
                    (key,),
                ).fetchone()
                if row:
                    reject_and_remove(conn, j, 'company_blocked', key)
                    bl_rejected += 1
                else:
                    kept.append(j)
            if bl_rejected:
                self._track_rejected(bl_rejected)
            passed = kept
        else:
            # dry-run: just flag (do not persist, do not drop).
            passed = [j for j in passed if not self._is_blocked(conn, j)]

        return passed

    def _reject_title_words(self, conn, jobs: list[dict]) -> list[dict]:
        kept = []
        for j in jobs:
            title = j.get('title', '')
            matched_word = None
            for word in self.validated.reject_words:
                from src.scrape import _reject_word_pattern
                pattern = _reject_word_pattern(word)
                if re.search(pattern, title.lower()):
                    matched_word = word
                    break
            if matched_word:
                if not self.dry_run:
                    reject_and_remove(conn, j, 'title_reject_word', matched_word)
                self._track_rejected(1)
            else:
                kept.append(j)
        return kept

    def classify_and_match(self, conn, jobs: list[dict], runlog=None) -> list[dict]:
        """Classify by GICS (multi-pass) and filter to matched jobs.

        Uses orchestrate.classify_and_persist for multi-pass LLM classification
        with vote aggregation. Persists verdicts + decisions to DB. Returns
        jobs where Decision.outcome == 'notify'.
        """
        desired_gics = set(self.validated.desired_gics)
        ai_config = self.config.get("ai", {})

        for j in jobs:
            j['scraped_at'] = __import__('datetime').datetime.now().isoformat()
            if not self.dry_run:
                self._store_job(conn, j)

        if not self.no_ai and desired_gics:
            logger.info(f"Classifying {len(jobs)} jobs via multi-pass GICS+role")

            # Build adapters for the multi-pass system
            from src.gics import llm_call as _llm_call, GICS_SYSTEM_PROMPT
            from src.multi_pass import DEFAULT_N_PASSES

            def _llm_caller(system, user, **kwargs):
                return _llm_call(
                    system, user,
                    model=ai_config.get("model", ""),
                    api_key=ai_config.get("api_key", ""),
                    endpoint=ai_config.get("endpoint", ""),
                    runlog=runlog,
                    cache_role="classify",
                    prompt_version="multipass-v2",
                    tracker=self._tracker,
                )

            profile_block = profile_to_prompt_text(load_profile())

            def _prompt_builder(jobs, seed):
                lines = []
                for i, j in enumerate(jobs):
                    company = j.get("company", "")
                    title = j.get("title", "")
                    desc = (j.get("description") or "")[:1500]
                    lines.append(f"{i+1}. Company: {company} | Title: {title} | Description: {desc}")
                return "CANDIDATE PROFILE:\n" + profile_block + "\n\n" + "\n".join(lines)

            # Each job is classified individually (multi-pass with N=3)
            decisions: list[Decision] = []
            for j in jobs:
                batch_decisions = classify_and_persist(
                    conn=conn,
                    jobs=[j],
                    ai_config=ai_config,
                    prompt_version="multipass-v2",
                    model=ai_config.get("model", ""),
                    prompt_builder=_prompt_builder,
                    llm_caller=_llm_caller,
                    n_passes=DEFAULT_N_PASSES,
                    runlog=runlog,
                )
                decisions.extend(batch_decisions)

            # Map Decision outcomes to matched/rejected
            matched = []
            for j, d in zip(jobs, decisions):
                # Copy decision fields into the job dict so enrich() preserves
                # the classified gics_code instead of overwriting with None.
                j['gics_code'] = d.aggregated_gics_code
                j['gics_confidence'] = d.confidence

                if d.outcome == "notify":
                    matched.append(j)
                elif d.outcome == "reject":
                    # Already persisted by classify_and_persist; track for logging
                    self._track_rejected(1)
                elif d.outcome == "escalate":
                    # Aggregator returned chaotic votes (all N passes differ).
                    # Keep as uncertain for re-classification on the next run.
                    logger.warning(
                        f"escalate outcome for job {j.get('id', '?')}: "
                        f"chaotic LLM votes, keeping as uncertain"
                    )
                    gics = d.aggregated_gics_code
                    if gics and gics not in desired_gics:
                        if d.aggregated_role_relevant is True:
                            if not self.dry_run:
                                conn.execute(
                                    "UPDATE jobs SET status='unknown' WHERE id=?",
                                    (j['id'],),
                                )
                            self._track_uncertain(1)
                        else:
                            if not self.dry_run:
                                reject_and_remove(conn, j, 'gics_not_desired', str(gics))
                            self._track_rejected(1)
                    else:
                        if not self.dry_run:
                            conn.execute(
                                "UPDATE jobs SET status='unknown' WHERE id=?",
                                (j['id'],),
                            )
                        self._track_uncertain(1)
                elif d.outcome == "uncertain":
                    # Keep uncertain jobs in DB as status='unknown' — they
                    # get re-classified on the next pipeline run until they
                    # resolve to 'notify' or 'reject'. Don't send to Telegram
                    # or mark as active until the LLM gives a clear verdict.
                    gics = d.aggregated_gics_code
                    if gics and gics not in desired_gics:
                        if d.aggregated_role_relevant is True:
                            if not self.dry_run:
                                conn.execute(
                                    "UPDATE jobs SET status='unknown' WHERE id=?",
                                    (j['id'],),
                                )
                            self._track_uncertain(1)
                        else:
                            if not self.dry_run:
                                reject_and_remove(conn, j, 'gics_not_desired', str(gics))
                            self._track_rejected(1)
                    else:
                        if not self.dry_run:
                            conn.execute(
                                "UPDATE jobs SET status='unknown' WHERE id=?",
                                (j['id'],),
                            )
                        self._track_uncertain(1)

            rejected_count = sum(1 for d in decisions if d.outcome == "reject")
            if rejected_count:
                logger.info(
                    f"Multi-pass gate: rejected {rejected_count}/{len(jobs)} "
                    f"as non-finance roles or non-desired GICS"
                )
            return matched

        # No-AI path: store all jobs as-is
        matched = []
        for j in jobs:
            j['gics_code'] = None
            j['gics_confidence'] = 0.0
            j['industry'] = ''
            if not self.dry_run:
                self._store_job(conn, j)
            matched.append(j)
        return matched

    def enrich(self, jobs: list[dict], conn=None, runlog=None) -> None:
        """Enrich jobs with AI summary and fit score.

        If `conn` is provided, uses it (caller is responsible for commit/close).
        Otherwise opens a fresh connection — kept for back-compat with
        standalone callers, but `run()` always passes the main connection so
        the whole pipeline is in one transaction.
        """
        if self.dry_run:
            return
        logger.info(f"Enriching {len(jobs)} jobs")
        ai_config = self.config.get("ai", {})
        enrich_batch(jobs, ai_config, runlog=runlog, tracker=self._tracker)

        own_conn = conn is None
        if own_conn:
            conn = setup_database(self._db_path)
        try:
            for j in jobs:
                jid = job_id(j.get('url', ''))
                conn.execute('''
                    UPDATE jobs SET summary = ?, industry = ?, gics_code = ?, gics_confidence = ?,
                                   fit_score = ?, enriched_at = ? WHERE id = ?
                ''', (
                    j.get('summary'),
                    j.get('industry'),
                    j.get('gics_code'),
                    j.get('gics_confidence'),
                    j.get('fit_score'),
                    __import__('datetime').datetime.now().isoformat(),
                    jid,
                ))
        finally:
            if own_conn:
                conn.commit()
                conn.close()

    def notify(self, jobs: list[dict], conn=None, runlog=None) -> tuple[list[dict], list[dict]]:
        """Send jobs to Telegram and mark them notified in the DB.

        Splits the input list:
        - Jobs with gics_code != UNKNOWN_CODE → main Telegram notification
          (formatted, immediate, marked notified=1)
        - Jobs with gics_code == UNKNOWN_CODE → returned in a second tuple
          element so the caller can send them via the daily digest channel
          (notify_unknowns_digest). They are NOT marked notified=1 here.

        Returns (notified_jobs, unknown_jobs) for callers that want to act
        on the unknowns (e.g. send the digest).
        """
        if not jobs:
            return [], []

        matched = [j for j in jobs if j.get('gics_code') != UNKNOWN_CODE]
        unknowns = [j for j in jobs if j.get('gics_code') == UNKNOWN_CODE]

        if not matched:
            return [], unknowns

        # Dry-run mode: skip the side effects (DB notified=1, Telegram call)
        # but still split the input so the caller can sanity-check the split.
        if self.dry_run:
            logger.info(f"dry-run: would notify {len(matched)} matched, "
                        f"queue {len(unknowns)} unknowns for daily digest")
            return matched, unknowns

        own_conn = conn is None
        if own_conn:
            conn = setup_database(self._db_path)
        try:
            # Blocked-company guard: re-check at notify time because the
            # filter() gate runs before store_job attaches company_id, so a
            # variant name (e.g. "AIA Hong Kong and Macau") can pass filter
            # and get approved even though its resolved company is blocked.
            # This is the safety net that keeps blocked companies off
            # Telegram regardless of the upsert path. Applies to unknowns
            # too — a blocked company's job must never reach the digest.
            blocked_ids = {
                row[0]
                for row in conn.execute(
                    "SELECT id FROM companies WHERE status = 'blocked'"
                ).fetchall()
            }
            if blocked_ids:
                surviving, dropped = [], []
                for j in matched:
                    if j.get('company_id') in blocked_ids:
                        dropped.append(j)
                    else:
                        surviving.append(j)
                matched = surviving
                if dropped:
                    logger.info(f"notify: blocked-company guard dropped {len(dropped)} matched job(s)")
                    for j in dropped:
                        reject_and_remove(conn, j, 'company_blocked', str(j.get('company_id', '')))
                surviving, dropped = [], []
                for j in unknowns:
                    if j.get('company_id') in blocked_ids:
                        dropped.append(j)
                    else:
                        surviving.append(j)
                unknowns = surviving
                if dropped:
                    logger.info(f"notify: blocked-company guard dropped {len(dropped)} unknown job(s)")
                    for j in dropped:
                        reject_and_remove(conn, j, 'company_blocked', str(j.get('company_id', '')))

            if not matched:
                return [], unknowns

            notify_telegram(matched, runlog=runlog)

            now = __import__('datetime').datetime.now().isoformat()
            for j in matched:
                jid = job_id(j.get('url', ''))
                conn.execute(
                    "UPDATE jobs SET notified=1, notified_at=? WHERE id=?",
                    (now, jid),
                )
            return matched, unknowns
        finally:
            if own_conn:
                conn.commit()
                conn.close()

    def send_unknowns_digest(self, unknown_jobs: list[dict]) -> bool:
        """Send the daily UNKNOWN-code jobs digest to Telegram.

        Deduplication (one digest per local date) is handled inside
        `notify_unknowns_digest` via `data/.last_unknowns_digest.json`.
        Returns True if a message was sent, False if the dedup cache said
        we already sent today.
        """
        if not unknown_jobs:
            return False
        return notify_unknowns_digest(unknown_jobs)
