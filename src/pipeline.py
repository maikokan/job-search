"""Pipeline orchestrator: scrape → filter → classify → enrich → notify → prune.

Recombined after the 2026-09-02 working-tree incident. Sources:
- My session transcript reads (covering ~lines 1-101, 101-243, 243-330,
  330-395, 395-452, 452-502, 600-660, 660-803, 803-852, 852-953 with some
  5-15 line gaps per read window).
- fix-2 session dump: covers ~430-515 + ~690-729 (pre-edit + post-edit
  overlays for profile prepend + multipass-v4).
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
import datetime
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.classification_models import Decision
from src.config import (
    ValidatedConfig,
    parse_batch_size,
    parse_n_passes,
    parse_requeue_max_age_days,
)
from src.db import (
    _normalize_company_key,
    company_key_for_id,
    ghost_stale_applications,
    job_id,
    prune_due,
    prune_mark_done,
    prune_per_status,
    resolve_canonical_company_id,
    setup_database,
    store_job,
)
from src.enrich import enrich_batch
from src.gics import (
    UNKNOWN_CODE,
    build_classification_prompt,
    classification_prompt_version,
)
from src.orchestrate import LlmBudget, classify_and_persist
from src.profile import load_profile, profile_to_prompt_text
from src.scrape import (
    ScrapeStats,
    backfill_missing_descriptions,
    filter_location,
    search_all,
)
from src.telegram import (
    format_job_message,
    has_usable_body,
    notify_review_digest,
    notify_telegram,
    notify_unknowns_digest,
    send_message,
    split_into_batches,
)

logger = logging.getLogger(__name__)

# Suppress a notification when the same company posted the same normalized
# title within this window. LinkedIn gives every repost a new job id, so
# URL-based dedup alone let the same role through repeatedly (CityGrad 5x,
# AIA 6x in Sep-Nov).
NOTIFICATION_DEDUP_DAYS = 14

# A notification is held while its body is empty (a throttled page read left
# no description and enrichment had nothing to summarise). It is retried on
# later runs, one small batch at a time, and sent with the fallback line only
# after this many days so a posting can never be lost entirely.
NOTIFICATION_MAX_DEFER_DAYS = 3
# How many held notifications to retry per run. Small on purpose: a handful
# of page reads recovers the queue without tripping LinkedIn's rate limit.
DEFERRED_NOTIFICATION_BATCH = 10
# How many held jobs to repair per run before enrichment.
DEFERRED_BACKFILL_MAX = 5

# Description-first classification: fetch descriptions for every newly-deduped
# job that lacks one (up to this per-run cap) before asking the LLM to judge.
# Title-only classifications are not allowed: a row that still has no usable
# description is left unknown for the next run's requeue to retry.
DESCRIPTION_BACKFILL_MAX = 200
# Any non-whitespace description is enough evidence to classify; a job with
# no description at all is deferred instead of judged from its title alone.
MIN_CLASSIFY_DESCRIPTION_CHARS = 1

# Context added to every classification prompt. Deterministic gates only flag
# hints; the LLM is the semantic judge for role, seniority, location, sales
# scope, and custom filters.
LOCATION_CRITERIA_HINT = (
    "CANDIDATE LOCATION CRITERIA: target locations are Hong Kong, Tokyo, and "
    "English-speaking markets. Treat the Location field as a hint: a posting "
    "outside those markets (for example Guangdong) is a negative signal, not "
    "an automatic rejection — judge the actual role and posting."
)
HINT_GUIDANCE = (
    "HINT GUIDANCE: Hints on an item are signals, not automatic rules; the "
    "LLM must judge the posting. A blocked-company hint means the company is "
    "on the user's blocked list: reject sales/agency/commission roles, but "
    "allow genuine non-sales finance roles (actuarial, risk, investment, "
    "audit, operations). A title reject-word hint flags a seniority word; "
    "judge the actual level from the full posting."
)


def _title_key(title: str) -> str:
    """Normalize a title for near-duplicate comparison."""
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


class Pipeline:
    """Job search pipeline. Each method is independently testable."""

    def __init__(
        self,
        config: dict,
        validated: 'ValidatedConfig',
        no_ai: bool = False,
        dry_run: bool = False,
        backfill: bool = False,
        tracker=None,
        runlog=None,
        max_llm_calls: int = 0,
    ):
        self.config = config
        self.validated = validated
        self.no_ai = no_ai
        self.dry_run = dry_run
        self.backfill = backfill
        self._tracker = tracker
        self._runlog = runlog
        # 0 = no cap; any positive value is the budget forwarded to
        # orchestrate.classify_and_persist. A job gets either its full
        # multi-pass vote or none — a budget smaller than n_passes skips the
        # job rather than spending a partial vote.
        self.max_llm_calls = max_llm_calls
        # The budget object is shared by every classify_and_persist call of a
        # run. The pipeline classifies one job per call, so a counter inside
        # that function would reset per job and the cap would never bite.
        self._llm_budget = LlmBudget(max_llm_calls)
        # Bound the 'unknown' requeue cohort by age since first scrape
        # (classification.requeue_max_age_days, default 7; 0 = no bound).
        # Decided-but-ambiguous jobs are NOT requeued at all; this only
        # bounds rows whose classification failed at the transport level.
        self.requeue_max_age_days = parse_requeue_max_age_days(config)
        # Classification votes per job before adaptive escalation. Production
        # uses 1; tests and older callers default to 3.
        self.n_passes = parse_n_passes(config)
        # Jobs per LLM call. 1 preserves the old one-job-per-call behavior;
        # production batches 5 so the system prompt is shared.
        self.batch_size = parse_batch_size(config)
        # Cap on description page reads per run. A positive value bounds the
        # pre-classification backfill; <= 0 means no cap beyond the queue.
        raw_backfill_cap = (
            (config.get("scrapers") or {}).get(
                "description_backfill_max", DESCRIPTION_BACKFILL_MAX
            )
        )
        try:
            self.description_backfill_max = int(raw_backfill_cap)
        except (TypeError, ValueError):
            self.description_backfill_max = DESCRIPTION_BACKFILL_MAX
        if self.description_backfill_max <= 0:
            self.description_backfill_max = DESCRIPTION_BACKFILL_MAX
        # Per-run count of jobs whose LLM calls failed. Surfaced in run_log.
        self._llm_failed = 0
        # Set after scrape when JobSpy's page-read warnings show throttling;
        # description backfill waits for the next run instead of hammering.
        self._scrape_description_rate_limited = False
        # Ids held by notify() in this run because their body was empty.
        # The same list goes into the `notify.deferred` event; keeping it on
        # the object makes the withheld set inspectable.
        self._deferred_ids: set[str] = set()
        # Outcome counts from the last classify_and_match, for classify.end.
        self.last_classify_rejected = 0
        self.last_classify_review = 0
        # Per-reason counts from the most recent filter() call. Read by
        # Pipeline.run to emit the filter.summary run-log event.
        self.last_filter_summary: dict | None = None
        self._run_id: int | None = None
        self._db_path = str(Path(__file__).parent.parent / self.config.get("database", {}).get("path", "data/jobs.db"))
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

    # --- Classification helpers ----------------------------------------------

    def _ai_usable(self) -> bool:
        """True when the AI config has both a model and an endpoint."""
        ai = self.config.get("ai", {}) or {}
        model = str(ai.get("model") or "").strip()
        endpoint = str(
            ai.get("endpoint")
            or getattr(self.validated, "ai_endpoint", "")
            or ""
        ).strip()
        return bool(model and endpoint)

    @staticmethod
    def _has_description(job: dict) -> bool:
        """True when the job has enough description text to judge on."""
        return (
            len((job.get("description") or "").strip())
            >= MIN_CLASSIFY_DESCRIPTION_CHARS
        )

    def _company_identity(
        self,
        conn,
        job: dict,
        cache: dict[str, tuple[int | None, str, bool]],
    ) -> tuple[int | None, str, bool]:
        """Resolve a job's canonical company id/key/blocked status."""
        if conn is None:
            return (
                job.get("company_id"),
                str(job.get("company_key") or _normalize_company_key(
                    job.get("company", "") or ""
                )),
                False,
            )
        cache_key = (
            f"id:{job.get('company_id')}"
            if job.get("company_id") is not None
            else f"name:{job.get('company', '') or ''}"
        )
        if cache_key in cache:
            return cache[cache_key]
        cid = job.get("company_id")
        if cid is not None:
            cid = resolve_canonical_company_id(conn, int(cid))
        if cid is None:
            name = job.get("company", "") or ""
            alias = conn.execute(
                "SELECT company_id FROM company_aliases WHERE raw_name = ?",
                (name,),
            ).fetchone()
            if alias:
                cid = resolve_canonical_company_id(conn, int(alias[0]))
            else:
                key = _normalize_company_key(name)
                if key:
                    exact = conn.execute(
                        "SELECT id FROM companies WHERE key = ? AND status != 'merged'",
                        (key,),
                    ).fetchone()
                    if exact:
                        cid = int(exact[0])
                    else:
                        pref = conn.execute(
                            "SELECT id FROM companies "
                            "WHERE status != 'merged' AND length(key) >= 3 "
                            "AND substr(?, 1, length(key)) = key AND key != ? "
                            "ORDER BY length(key) DESC LIMIT 1",
                            (key, key),
                        ).fetchone()
                        if pref:
                            cid = resolve_canonical_company_id(conn, int(pref[0]))
        result: tuple[int | None, str, bool]
        if cid is None:
            result = (
                None,
                _normalize_company_key(job.get("company", "") or ""),
                False,
            )
        else:
            row = conn.execute(
                "SELECT key, status FROM companies WHERE id = ?", (cid,)
            ).fetchone()
            key = (
                str(row[0]) if row and row[0] is not None
                else (company_key_for_id(conn, cid) or "")
            )
            blocked = bool(row and row[1] == "blocked")
            result = (cid, key, blocked)
        cache[cache_key] = result
        return result

    def _annotate_hints(self, conn, jobs: list[dict]) -> dict[str, int]:
        """Attach deterministic hints to jobs without dropping any of them.

        Reject words, location mismatch, and blocked companies are recorded
        on the job dict so the prompt builder can pass them to the LLM as
        hints. The LLM decides whether to reject; nothing is rejected here.
        """
        counts = {
            "location_mismatch": 0,
            "title_reject_word": 0,
            "company_blocked": 0,
        }
        reject_words = list(
            getattr(self.validated, "reject_words", None) or []
        )
        _, loc_hinted = filter_location(jobs)
        hinted_location_ids = {id(j) for j in loc_hinted}
        from src.scrape import _reject_word_pattern

        company_cache: dict[str, tuple[int | None, str, bool]] = {}
        for j in jobs:
            j.pop("_title_reject_hints", None)
            j.pop("_location_hint", None)
            j.pop("_company_blocked", None)
            j.pop("_resolved_company_key", None)

            title = j.get("title", "") or ""
            title_hits: list[str] = []
            for word in reject_words:
                if not isinstance(word, str) or not word.strip():
                    continue
                pattern = _reject_word_pattern(word)
                if re.search(pattern, title.lower()):
                    title_hits.append(word)
            if title_hits:
                j["_title_reject_hints"] = title_hits
                counts["title_reject_word"] += 1

            if id(j) in hinted_location_ids:
                j["_location_hint"] = j.get("location", "") or ""
                counts["location_mismatch"] += 1

            _cid, key, blocked = self._company_identity(conn, j, company_cache)
            if key:
                j["_resolved_company_key"] = key
            if blocked:
                j["_company_blocked"] = True
                counts["company_blocked"] += 1
        return counts

    def _backfill_descriptions(
        self,
        conn,
        jobs: list[dict],
        *,
        runlog=None,
    ) -> int:
        """Fetch missing descriptions before classification.

        Uses the configured per-run cap (DESCRIPTION_BACKFILL_MAX by default)
        and stops cleanly when the page reads themselves are rate limited.
        Called before the scrape for requeued unknown jobs (fresh quota) and
        after it for new jobs; a search-level 429 skips the post-scrape pass
        so new jobs wait for the pre-scrape prefetch at the start of the next
        run. Jobs that remain description-less are deferred rather than
        classified from their title alone.
        """
        if self.dry_run or not jobs:
            return 0
        missing = [j for j in jobs if not self._has_description(j)]
        if not missing:
            return 0
        if getattr(self, "_scrape_description_rate_limited", False):
            # Immediately after a search burst that hit LinkedIn 429s, page
            # reads are usually blocked too. Do not hammer them: new jobs
            # stay deferred and are prefetched at the START of the next run
            # (before the next scrape) when the quota is fresh.
            if runlog:
                runlog.event(
                    "scrape.description.backfill_skipped",
                    stage="scrape",
                    reason="rate_limited",
                    jobs_missing=len(missing),
                )
            return 0

        cap = int(getattr(self, "description_backfill_max", DESCRIPTION_BACKFILL_MAX))
        max_jobs = len(missing) if cap <= 0 else min(len(missing), cap)
        filled = backfill_missing_descriptions(
            missing,
            max_jobs=max_jobs,
            min_chars=MIN_CLASSIFY_DESCRIPTION_CHARS,
            runlog=runlog,
            proxies=(self.config.get("scrapers") or {}).get("proxies"),
        )
        if filled:
            for job in missing:
                if not self._has_description(job):
                    continue
                jid = job.get("id") or job_id(job.get("url", ""))
                if not jid or conn is None:
                    continue
                conn.execute(
                    "UPDATE jobs SET description = ? WHERE id = ? "
                    "AND (description IS NULL OR length(description) < ?)",
                    (
                        job["description"],
                        jid,
                        MIN_CLASSIFY_DESCRIPTION_CHARS,
                    ),
                )
        return filled

    def _prefetch_requeued_descriptions(self, conn, *, runlog=None) -> int:
        """Fetch descriptions for requeued unknown jobs before scraping.

        Runs when LinkedIn's page-read quota is freshest (before the search
        burst for this cycle). Previously description backfill only ran after
        the scrape, where search-level 429s blocked page reads and starved the
        queue forever. Returns the number of descriptions filled.
        """
        if self.dry_run:
            return 0
        requeued = self._fetch_uncertain_jobs(conn)
        if not requeued:
            return 0
        filled = self._backfill_descriptions(conn, requeued, runlog=runlog)
        if filled:
            conn.commit()
            logger.info(
                "Description prefetch: filled %d/%d requeued job(s) before scrape",
                filled,
                len(requeued),
            )
            if runlog:
                runlog.event(
                    "classify.requeue_description_backfill",
                    stage="classify",
                    requeued_jobs=len(requeued),
                    filled=filled,
                )
        return filled

    def _make_prompt_builder(self):
        """Build the per-run prompt builder shared by classify and backfill."""
        profile_block = profile_to_prompt_text(load_profile())

        def _prompt_builder(jobs, seed):
            lines = [
                LOCATION_CRITERIA_HINT,
                HINT_GUIDANCE,
                "",
                "CANDIDATE PROFILE:",
                profile_block,
                "",
            ]
            for i, j in enumerate(jobs):
                company = j.get("company", "") or ""
                title = j.get("title", "") or ""
                location = j.get("location", "") or ""
                desc = j.get("description") or ""
                lines.append(
                    f"[{i}] Company: {company} | Title: {title} | "
                    f"Location: {location} | Description: {desc}"
                )
                hints: list[str] = []
                reject_hints = j.get("_title_reject_hints") or []
                if reject_hints:
                    hints.append(
                        "title matched reject-word hint(s): "
                        + ", ".join(str(w) for w in reject_hints)
                    )
                if j.get("_location_hint"):
                    hints.append(
                        "location hint: "
                        f"{j.get('_location_hint')} is outside the preferred "
                        "Hong Kong/Tokyo/English-speaking locations"
                    )
                if j.get("_company_blocked"):
                    hints.append(
                        "blocked-company hint: company is on the user's "
                        "blocked list — reject sales/agency/commission roles, "
                        "but allow genuine non-sales finance roles "
                        "(actuarial, risk, investment, audit, operations)"
                    )
                if hints:
                    lines.append("    Hints: " + "; ".join(hints))
            return "\n".join(lines)

        return _prompt_builder

    def _run_classification(
        self,
        conn,
        jobs: list[dict],
        *,
        runlog=None,
    ) -> list[Decision | None]:
        """Run the shared classify_and_persist adapter for a batch of jobs."""
        if not jobs:
            return []
        ai_config = self.config.get("ai", {}) or {}
        custom_filters = list(getattr(self.validated, "filters", None) or [])
        system_prompt = build_classification_prompt(custom_filters)
        prompt_version = classification_prompt_version(custom_filters)
        effective_runlog = runlog if runlog is not None else self._runlog

        from src.gics import llm_call as _llm_call

        def _llm_caller(system, user, **kwargs):
            return _llm_call(
                system,
                user,
                model=ai_config.get("model", ""),
                api_key=ai_config.get("api_key", ""),
                endpoint=ai_config.get("endpoint", ""),
                # The pass runner supplies a ThreadSafeRunLogger; fall back
                # to the real one for direct/sequential callers.
                runlog=kwargs.get("runlog") or effective_runlog,
                cache_role="classify",
                prompt_version=prompt_version,
                tracker=self._tracker,
                seed=kwargs.get("seed"),
                temperature=kwargs.get("temperature"),
                max_tokens=int(kwargs.get("max_tokens") or 800),
                timeout=float(kwargs.get("timeout") or 60.0),
            )

        stats: dict = {"llm_failed": 0}
        decisions = classify_and_persist(
            conn=conn,
            jobs=jobs,
            ai_config=ai_config,
            prompt_version=prompt_version,
            model=ai_config.get("model", ""),
            prompt_builder=self._make_prompt_builder(),
            llm_caller=_llm_caller,
            n_passes=self.n_passes,
            batch_size=self.batch_size,
            runlog=effective_runlog,
            max_llm_calls=self.max_llm_calls,
            budget=self._llm_budget,
            stats=stats,
            filters=custom_filters,
            system_prompt=system_prompt,
        )
        self._llm_failed = int(stats.get("llm_failed", 0))
        if self._llm_failed and effective_runlog:
            effective_runlog.event(
                "classify.llm_failed",
                stage="classify",
                jobs_failed=self._llm_failed,
                jobs_attempted=len(jobs),
            )
        return decisions

    def _apply_classification_outcomes(
        self,
        conn,
        jobs: list[dict],
        decisions: list[Decision | None],
    ) -> list[dict]:
        """Map aggregated decisions to matched jobs without a GICS gate.

        Reject/notify/uncertain persistence is owned by orchestrate; this
        only copies decision fields onto the job dicts, updates stats, and
        returns jobs the LLM said to notify.
        """
        matched: list[dict] = []
        for j, d in zip(jobs, decisions, strict=True):
            if d is None:
                logger.warning(
                    "classification produced no verdict for %s; leaving it "
                    "unknown for the next run",
                    j.get("id", "?"),
                )
                continue
            j["gics_code"] = d.aggregated_gics_code
            j["gics_confidence"] = d.confidence
            if d.outcome == "notify":
                matched.append(j)
            elif d.outcome == "reject":
                self._track_rejected(1)
            elif d.outcome in ("uncertain", "escalate"):
                if d.outcome == "escalate":
                    logger.warning(
                        "escalate outcome for job %s: chaotic LLM votes, "
                        "keeping as uncertain",
                        j.get("id", "?"),
                    )
                jid = j.get("id") or job_id(j.get("url", ""))
                if conn is not None and jid:
                    conn.execute(
                        "UPDATE jobs SET status='unknown' WHERE id=?",
                        (jid,),
                    )
                self._track_uncertain(1)

        rejected_count = sum(
            1 for d in decisions
            if d is not None and d.outcome == "reject"
        )
        self.last_classify_rejected = rejected_count
        self.last_classify_review = sum(
            1 for d in decisions
            if d is not None and d.outcome in ("uncertain", "escalate")
        )
        if rejected_count:
            logger.info(
                "Classification: rejected %d/%d job(s)",
                rejected_count,
                len(jobs),
            )
        return matched

    def _finalize(self, conn, runlog=None) -> None:
        """Run end-of-run lifecycle work: ghost sweep and prune.

        Called on every normal run, including early returns (no jobs, all
        duplicates, no matches). Dry-run performs neither, so it never
        mutates the database.
        """
        if self.dry_run:
            logger.info("dry-run: skipping ghost sweep and prune")
            return

        prune_cfg = self.validated.database.prune
        application = getattr(prune_cfg, "application", None)
        if application is not None:
            ghosted_after_days = int(
                getattr(application, "ghosted_after_days", 30)
            )
        else:
            # ValidatedConfig always carries ApplicationConfig; this default
            # only covers lightweight test doubles.
            ghosted_after_days = 30
        if ghosted_after_days > 0:
            if runlog:
                runlog.event(
                    "ghost_sweep.start",
                    stage="ghost_sweep",
                    ghosted_after_days=ghosted_after_days,
                )
            ghosted_count = ghost_stale_applications(
                conn,
                ghosted_after_days=ghosted_after_days,
            )
            if ghosted_count:
                logger.info(
                    "Ghosted sweep: marked %d stale applications as ghosted "
                    "(threshold=%dd)",
                    ghosted_count,
                    ghosted_after_days,
                )
            if runlog:
                runlog.event(
                    "ghost_sweep.complete",
                    stage="ghost_sweep",
                    ghosted_after_days=ghosted_after_days,
                    ghosted=ghosted_count,
                )

        if prune_due(conn, interval_hours=prune_cfg.interval_hours):
            logger.info(
                "Pruning: approved>%dd rejected>%dd unknown>%dd",
                prune_cfg.approved_days,
                prune_cfg.rejected_days,
                prune_cfg.unknown_days,
            )
            deleted = prune_per_status(
                conn,
                approved_days=prune_cfg.approved_days,
                rejected_days=prune_cfg.rejected_days,
                unknown_days=prune_cfg.unknown_days,
            )
            prune_mark_done(conn)
            total = sum(deleted.values())
            logger.info("Prune: deleted %d rows (%s)", total, deleted)
            if runlog:
                runlog.event(
                    "prune.complete",
                    stage="prune",
                    approved_deleted=deleted.get("approved", 0),
                    rejected_deleted=deleted.get("rejected", 0),
                    unknown_deleted=deleted.get("unknown", 0),
                    total_deleted=total,
                )
                runlog.metric("prune.total_deleted", total, stage="prune")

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
        self._run_id = run_id
        self._llm_failed = 0
        self._deferred_ids = set()
        self._scrape_description_rate_limited = False
        # A fresh budget for each run: the cap is per run, not per Pipeline.
        self._llm_budget = LlmBudget(self.max_llm_calls)

        dry_tmp = None
        if self.dry_run:
            # Never open or migrate the configured DB in dry-run mode: a
            # temporary SQLite file gives the read-only flow a schema to
            # query without touching the real job database.
            import tempfile as _tempfile

            dry_tmp = _tempfile.TemporaryDirectory(prefix="jobsearch-dryrun-")
            conn = setup_database(
                str(Path(dry_tmp.name) / "dryrun.db")
            )
        else:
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

            # --- Deliver deferred notifications (fresh quota) ---
            # A held notification could not read its page at the end of the
            # previous run, right after that run's search burst. This run
            # starts a whole interval later, before scraping, so it is the
            # reliable moment to fetch the body and send the job.
            self._deliver_deferred_notifications(conn, runlog=rl)
            self._prepare_pending_review_bodies(conn, runlog=rl)
            # Repairs for messages that already went out blank. This also
            # belongs before the scrape: the page read that failed at the end
            # of the previous run has the same fresh-quota window here.
            if not self.dry_run:
                self._repair_recent_blank_notifications(conn, runlog=rl)
            # A message may have gone out above. Persist the delivery state
            # now: if the scrape raises, the exception path rolls back and the
            # job would be re-sent (or lost) despite Telegram having accepted
            # it.
            conn.commit()

            # --- Prefetch requeued descriptions before the scrape ---
            # LinkedIn's page-read quota is freshest now. Requeued unknown
            # jobs with no description get their bodies fetched before the
            # next search burst can trip 429s. Classification happens after
            # the scrape as usual; unless the flag was reset by an exception,
            # this runs for every non-dry run.
            if not self.dry_run:
                try:
                    self._prefetch_requeued_descriptions(conn, runlog=rl)
                except Exception:  # best-effort: prefetch failure must not stop the run
                    logger.exception("Description prefetch failed; continuing")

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
                scrape_stats = ScrapeStats()
                jobs = search_all(terms, locations, self.config, runlog=rl, stats=scrape_stats)
            logger.info(f"Fetched: {len(jobs)} jobs")
            self._track_scraped(len(jobs))
            self._scrape_description_rate_limited = (
                scrape_stats.description_rate_limited
            )
            if rl:
                rl.event("scrape.end", stage="scrape", jobs_total=len(jobs))
                rl.metric("scrape.jobs_total", len(jobs), stage="scrape")
                if scrape_stats.description_warnings:
                    rl.event(
                        "scrape.description_warnings",
                        stage="scrape",
                        warnings=scrape_stats.description_warnings,
                        rate_limited=scrape_stats.description_rate_limited,
                    )
                    rl.metric(
                        "scrape.description_warnings",
                        scrape_stats.description_warnings,
                        stage="scrape",
                    )

            if scrape_stats.terms_failed or scrape_stats.terms_degraded:
                # Some (or all) of the search terms were throttled or errored.
                # A degraded term returned partial results; a failed term
                # returned none. The run is still worth continuing if any
                # term produced jobs.
                msg = (
                    f"scrape: {scrape_stats.terms_failed}/{scrape_stats.terms_total} "
                    f"search terms failed, {scrape_stats.terms_degraded} degraded"
                )
                logger.warning(msg)
                if rl:
                    rl.event("scrape.partial", stage="scrape", message=msg,
                             terms_total=scrape_stats.terms_total,
                             terms_failed=scrape_stats.terms_failed,
                             terms_degraded=scrape_stats.terms_degraded,
                             description_warnings=scrape_stats.description_warnings,
                             description_rate_limited=scrape_stats.description_rate_limited)

            if not jobs:
                if scrape_stats.terms_failed:
                    # Every term we tried errored. This is NOT a quiet day: a
                    # run with no error and no LLM calls is "neutral" for the
                    # failure-streak counter, so an outage where the board
                    # throttled every term would never raise an alert.
                    raise RuntimeError(
                        f"scrape unusable: {scrape_stats.terms_failed}/"
                        f"{scrape_stats.terms_total} search terms errored"
                    )
                logger.info("No jobs found")
                new_jobs: list[dict] = []
            else:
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

            # --- Filter (hints only; never drops) ---
            # `filter()` records per-reason counts on `last_filter_summary`.
            # jobs_before here is the post-dedup input (len(new_jobs)), not the
            # raw scraped total — dedupes were never filter rejections.
            if new_jobs:
                new_jobs = self.filter(conn, new_jobs)
                logger.info(f"After filters: {len(new_jobs)} jobs")
                if rl:
                    self._emit_filter_events(rl)

            # --- Re-classify uncertain jobs from previous runs ---
            uncertain_jobs = self._fetch_uncertain_jobs(conn)
            if uncertain_jobs:
                # Merge uncertain jobs with new jobs for classification.
                # Dedup by URL so we don't classify the same job twice.
                existing_urls = {j.get('url', '') for j in new_jobs}
                fresh_uncertain = [j for j in uncertain_jobs if j.get('url', '') not in existing_urls]
                if fresh_uncertain:
                    # Requeued jobs are judged by the LLM too. Recompute the
                    # same deterministic hints (never drop) before extending
                    # the classification queue.
                    self._annotate_hints(conn, fresh_uncertain)
                    new_jobs.extend(fresh_uncertain)
                    logger.info(f"Added {len(fresh_uncertain)} uncertain jobs to classification queue")
                    if rl:
                        rl.event("classify.requeue", stage="classify",
                                 requeued_jobs=len(fresh_uncertain),
                                 count=len(fresh_uncertain))

            # --- Classify ---
            if rl:
                rl.event("classify.start", stage="classify",
                         jobs_to_classify=len(new_jobs),
                         n_passes=self.n_passes,
                         batch_size=self.batch_size,
                         no_ai=self.no_ai)
            with self._stage("classify"):
                all_matched = self.classify_and_match(conn, new_jobs, runlog=rl)
            logger.info(f"Matched: {len(all_matched)} jobs")
            if rl:
                rl.event("classify.end", stage="classify",
                         jobs_matched=len(all_matched),
                         jobs_rejected=self.last_classify_rejected,
                         jobs_for_review=self.last_classify_review,
                         jobs_llm_failed=self._llm_failed)
                rl.metric("classify.jobs_matched", len(all_matched), stage="classify")

            if not all_matched:
                logger.info("No jobs to enrich")
                if rl:
                    rl.event("pipeline.end", message="no matches, run complete", success=False)
                    rl.system_snapshot()
                self._drain_pending_review(conn, runlog=rl)
                self._finalize(conn, runlog=rl)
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

            # Persist notified=1 / notification_pending before any later stage
            # can fail. The send already happened; a rollback here would leave
            # the row looking undelivered forever (94 of the 146 old approved /
            # notified=0 rows belong to failed runs).
            conn.commit()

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

            # --- Review digest (undecided 'maybe' jobs) ---
            # A real 'uncertain' decision is terminal: surface it once instead
            # of re-running the same prompt every two hours until the age cap.
            self._drain_pending_review(conn, runlog=rl)
            # The digest marks its rows notified after a successful send;
            # persist that before the prune stage can fail.
            conn.commit()

            # --- Ghosted sweep + prune ---
            # Runs at the end of every normal run (including the early
            # returns above). Dry-run skips both so it never mutates the DB.
            self._finalize(conn, runlog=rl)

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
            if dry_tmp is not None:
                dry_tmp.cleanup()

    def _deduplicate(self, conn, jobs: list[dict]) -> list[dict]:
        """Remove jobs already in DB (and de-dup within the batch itself)."""
        cur = conn.cursor()
        # First pass: de-dupe within the input batch by job id. The previous
        # implementation also did this with a `seen_urls` set; preserved here.
        new_jobs: list[dict] = []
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

        The cohort is bounded by age: only rows first scraped within
        `self.requeue_max_age_days` are requeued (`classification.
        requeue_max_age_days`, default 7; 0 disables the bound). `scraped_at`
        is set once on first insert, so it measures how long we've been
        failing on that row. Older rows stay 'unknown' in the DB for manual
        review but are no longer re-classified every cycle — otherwise the
        same ~30 stuck jobs would consume most of the LLM budget on every
        run with no age limit or retry cap.
        """
        cur = conn.cursor()
        query = (
            "SELECT id, title, company, location, url, description, "
            "gics_code, industry, gics_confidence, company_id, company_key "
            "FROM jobs j WHERE j.status = 'unknown' AND j.notified = 0 "
            # A real 'uncertain' decision means the classifier already
            # answered "maybe"; that is terminal for requeue purposes and is
            # surfaced in the review digest instead. Only jobs with no answer
            # at all (transport/empty failure, or a budget skip) come back
            # here. The budget-skip decision must stay retryable.
            "AND NOT EXISTS ("
            "  SELECT 1 FROM decisions d WHERE d.job_id = j.id "
            "    AND d.outcome IN ('uncertain', 'escalate') "
            "    AND COALESCE(d.rejection_reason, '') "
            "        != 'max_llm_calls_budget_exhausted'"
            ")"
        )
        params: list[object] = []
        if self.requeue_max_age_days > 0:
            cutoff = (
                datetime.datetime.now()
                - datetime.timedelta(days=self.requeue_max_age_days)
            ).isoformat()
            query += " AND scraped_at >= ?"
            params.append(cutoff)
        cur.execute(query, params)
        rows = cur.fetchall()
        if not rows:
            return []
        jobs = [dict(r) for r in rows]
        logger.info(f"Re-classifying {len(jobs)} uncertain jobs from previous runs")
        return jobs

    def _fetch_pending_review_jobs(self, conn) -> list[dict]:
        """Jobs the classifier decided 'maybe' and that have not been shown.

        These are terminal for requeue purposes: the decision exists, so
        running the same prompt again would only burn tokens. They are
        surfaced once in the review digest and marked notified.
        """
        rows = conn.execute(
            "SELECT j.id, j.title, j.company, j.location, j.url, "
            "       j.description, j.summary, j.gics_code, j.scraped_at, "
            "       j.company_id, j.company_key "
            "FROM jobs j "
            "WHERE j.status = 'unknown' AND j.notified = 0 "
            "  AND EXISTS ("
            "    SELECT 1 FROM decisions d WHERE d.job_id = j.id "
            "      AND d.outcome IN ('uncertain', 'escalate') "
            "      AND COALESCE(d.rejection_reason, '') "
            "          != 'max_llm_calls_budget_exhausted'"
            "  ) "
            "ORDER BY j.scraped_at DESC LIMIT 50"
        ).fetchall()
        return [dict(r) for r in rows]

    def _drain_pending_review(self, conn, runlog=None) -> int:
        """Send one digest of undecided jobs and mark them delivered.

        Returns the number marked. A failed send leaves every row untouched so
        the next run retries; a job is never repeated because the digest keeps
        a job-id state file.
        """
        if self.dry_run:
            return 0
        jobs = self._fetch_pending_review_jobs(conn)
        if not jobs:
            return 0
        # The review digest is the user's only view of these jobs; a blank
        # body is worse here than in the main inbox. Repair the few missing
        # descriptions and summaries before building the blocks.
        self._prepare_jobs_for_message(
            jobs, conn, max_backfill=3, runlog=runlog
        )

        # A review job with no body is held, exactly like a main
        # notification: it stays notified=0 and is retried on later runs.
        # The deferral cap sends it with the fallback line as a last resort.
        if not getattr(self, "no_ai", False):
            held_ids = {
                job["id"] for job in jobs
                if not has_usable_body(job)
                and not self._deferral_expired(job.get("scraped_at"))
            }
            if held_ids:
                jobs = [job for job in jobs if job["id"] not in held_ids]
                logger.info(
                    "review digest: holding %d job(s) with no body; "
                    "retrying on a later run",
                    len(held_ids),
                )
                if runlog:
                    runlog.event(
                        "notify.review.deferred", stage="notify",
                        jobs=len(held_ids),
                        job_ids=sorted(held_ids),
                        reason="no_body",
                    )
        if not jobs:
            return 0

        if not notify_review_digest(jobs, runlog=runlog):
            logger.warning(
                "review digest: send failed for %d job(s); they stay pending",
                len(jobs),
            )
            return 0
        now = datetime.datetime.now().isoformat()
        for job in jobs:
            conn.execute(
                "UPDATE jobs SET notified = 1, notified_at = ?, "
                "                notification_pending = 0 WHERE id = ?",
                (now, job["id"]),
            )
        if runlog:
            runlog.event(
                "notify.review.end", stage="notify", jobs_reviewed=len(jobs)
            )
        return len(jobs)

    def _prepare_jobs_for_message(
        self,
        jobs: list[dict],
        conn,
        *,
        max_backfill: int,
        runlog=None,
    ) -> None:
        """Best-effort description and summary for a batch of jobs, in place.

        Shared by the deferred-notification pass, the review digest and the
        start-of-run review repair. The backfill is capped so a batch never
        walks into LinkedIn's rate limit and loses the rest of the queue.
        """
        if getattr(self, "no_ai", False):
            return

        missing = [job for job in jobs if not has_usable_body(job)]
        if missing:
            backfill_missing_descriptions(
                missing,
                max_jobs=max_backfill,
                runlog=runlog,
                proxies=(self.config.get("scrapers") or {}).get("proxies"),
            )
            for job in missing:
                description = job.get("description") or ""
                if len(description) < 50:
                    continue
                conn.execute(
                    "UPDATE jobs SET description = ? WHERE id = ?",
                    (description, job["id"]),
                )

        eligible = [
            job for job in jobs
            if not job.get("summary")
            and len(job.get("description") or "") >= 50
        ]
        if not eligible:
            return
        try:
            enrich_batch(
                eligible,
                self.config.get("ai", {}),
                runlog=runlog,
                tracker=self._tracker,
            )
        except Exception:
            logger.exception("notification preparation: enrichment failed")
        now = datetime.datetime.now().isoformat()
        for job in eligible:
            if not job.get("summary"):
                continue
            conn.execute(
                "UPDATE jobs SET summary = ?, fit_score = ?, "
                "enriched_at = ? WHERE id = ?",
                (
                    job.get("summary"),
                    job.get("fit_score"),
                    now,
                    job["id"],
                ),
            )

    def _prepare_pending_review_bodies(self, conn, runlog=None) -> None:
        """Repair held review-digest jobs before the scrape runs.

        The previous run's page reads were throttled; this run starts with a
        recovered quota, so it is the best moment to fetch the bodies that
        were missing. The end-of-run ``_drain_pending_review`` then has real
        text to send, and still holds whatever remains blank.
        """
        if self.dry_run or getattr(self, "no_ai", False):
            return
        jobs = self._fetch_pending_review_jobs(conn)
        if not jobs:
            return
        self._prepare_jobs_for_message(
            jobs, conn, max_backfill=3, runlog=runlog
        )

    def _deferral_expired(self, scraped_at: object) -> bool:
        """True when a held job has waited long enough to send without a body."""
        try:
            when = datetime.datetime.fromisoformat(str(scraped_at))
        except (TypeError, ValueError):
            return False
        cutoff = datetime.datetime.now() - datetime.timedelta(
            days=NOTIFICATION_MAX_DEFER_DAYS
        )
        return when <= cutoff

    def _deliver_deferred_notifications(
        self,
        conn,
        *,
        runlog=None,
        exclude_ids: set[str] | None = None,
        limit: int = DEFERRED_NOTIFICATION_BATCH,
    ) -> int:
        """Retry approved notifications held for a missing body.

        A held row stays ``approved`` / ``notified=0``, so the normal jobs
        page shows it as pending. This pass retries the oldest rows: it
        backfills a few descriptions, enriches them, and sends whatever now
        has a body. A row past the deferral cap is sent with the fallback
        line, so a job is delayed, never lost.

        This is also the retry path for a send that failed: the row was left
        ``notified=0`` and would otherwise never be offered again.
        """
        if self.dry_run:
            return 0

        rows = conn.execute(
            "SELECT id, title, company, location, url, description, summary, "
            "       industry, gics_code, gics_confidence, fit_score, "
            "       scraped_at, company_id, company_key "
            "FROM jobs WHERE status = 'approved' AND notified = 0 "
            "  AND notification_pending = 1 "
            "ORDER BY scraped_at LIMIT ?",
            (limit,),
        ).fetchall()
        jobs = [dict(row) for row in rows]
        if exclude_ids:
            jobs = [job for job in jobs if job.get("id") not in exclude_ids]
        if not jobs:
            return 0

        self._prepare_jobs_for_message(
            jobs, conn, max_backfill=DEFERRED_BACKFILL_MAX, runlog=runlog
        )

        ready, held = [], []
        for job in jobs:
            if (
                getattr(self, "no_ai", False)
                or has_usable_body(job)
                or self._deferral_expired(job.get("scraped_at"))
            ):
                ready.append(job)
            else:
                held.append(job)

        if held:
            logger.info(
                "deferred notifications: %d job(s) still have no body; "
                "retrying next run",
                len(held),
            )
            if runlog:
                runlog.event(
                    "notify.deferred", stage="notify",
                    jobs=len(held),
                    job_ids=[job.get("id") for job in held],
                    reason="no_body",
                )

        if not ready:
            return 0

        delivered, _ = self.notify(
            ready, conn=conn, runlog=runlog, allow_empty_body=True
        )
        self._track_notified(len(delivered))
        if runlog and delivered:
            runlog.metric(
                "notify.deferred_delivered", len(delivered), stage="notify"
            )
        return len(delivered)

    def _repair_recent_blank_notifications(
        self,
        conn,
        *,
        runlog=None,
        days: int = 3,
        limit: int = 5,
    ) -> int:
        """Fetch/enrich recent notifications that went out without a summary.

        Runs at the start of a run, before the scrape, while the LinkedIn
        page-read quota has recovered. A 429-throttled search can return a
        card with no description, and an enrichment parse failure can leave a
        long description without a summary. Either way the message used raw
        text. This finds those recent rows, fetches the posting when needed,
        enriches, and sends the corrected plain job block. The DB update
        happens only after a successful send, so a failed send is retried on
        the next run.

        Covers both ``approved`` notifications and ``unknown`` (review
        digest) rows: a review job that went out blank is just as unusable,
        and it has no other repair path.
        """
        if self.dry_run:
            return 0
        cutoff = (
            datetime.datetime.now() - datetime.timedelta(days=days)
        ).isoformat()
        rows = conn.execute(
            "SELECT id, title, company, location, url, description, summary, "
            "       status, notified_at FROM jobs "
            "WHERE notified = 1 AND notified_at IS NOT NULL "
            "  AND notified_at >= ? AND status IN ('approved', 'unknown') "
            "  AND length(COALESCE(summary, '')) < 50 "
            "ORDER BY notified_at DESC LIMIT ?",
            (cutoff, limit),
        ).fetchall()
        jobs = [dict(row) for row in rows]
        if not jobs:
            return 0

        filled = backfill_missing_descriptions(
            jobs,
            max_jobs=limit,
            runlog=runlog,
            proxies=(self.config.get("scrapers") or {}).get("proxies"),
        )
        eligible = [
            job for job in jobs
            if len(job.get("description") or "") >= 50
        ]
        # A row can need the repair for the summary alone: the description
        # was fetched but enrichment failed, so `filled` stays 0 while
        # `eligible` is not empty.
        if not filled and not eligible:
            return 0

        try:
            enrich_batch(
                eligible,
                self.config.get("ai", {}),
                runlog=runlog,
                tracker=self._tracker,
            )
        except Exception:
            logger.exception("blank-notification repair: enrichment failed")

        # Send a correction only when enrichment actually produced a summary.
        # A raw description would just repeat the message that was already
        # sent, and would resend it every cycle until the summary appeared.
        with_body = [job for job in jobs if job.get("summary")]
        if not with_body:
            return 0

        # No special header: a corrected message should look like any other
        # job notification, not a separate message type.
        text = "\n\n".join(
            format_job_message(job).strip() for job in with_body
        )
        sent = True
        for batch in split_into_batches([text], limit=3800):
            if not send_message(batch, runlog=runlog, event="notify.repair"):
                sent = False
                break
        if not sent:
            if runlog:
                runlog.event(
                    "notify.repair.end", stage="notify",
                    jobs=len(with_body), sent=False,
                )
            return 0

        now = datetime.datetime.now().isoformat()
        for job in jobs:
            description = job.get("description") or ""
            if len(description) < 50:
                continue
            conn.execute(
                "UPDATE jobs SET description = ?, summary = ?, fit_score = ?, "
                "enriched_at = ? WHERE id = ?",
                (
                    description,
                    job.get("summary"),
                    job.get("fit_score"),
                    now if job.get("summary") else None,
                    job["id"],
                ),
            )
        if runlog:
            runlog.event(
                "notify.repair.end", stage="notify",
                jobs=len(with_body), sent=True,
            )
        return len(with_body)

    def _recent_duplicate_ids(self, conn, jobs: list[dict]) -> set[str]:
        """Ids whose (company, normalized title) was notified recently.

        URL-only dedup cannot see a LinkedIn repost (new job id, same role).
        This comparison is deliberately exact after normalization: it removes
        punctuation, case and spacing, nothing semantic.
        """
        candidates: list[tuple[str, str, str]] = []
        cache: dict[str, tuple[int | None, str, bool]] = {}
        for job in jobs:
            jid = job.get("id") or job_id(job.get("url", ""))
            company = (
                str(job.get("_resolved_company_key") or "")
                or str(job.get("company_key") or "")
            )
            if not company:
                _cid, resolved, _blocked = self._company_identity(
                    conn, job, cache
                )
                company = resolved
            company = company or _normalize_company_key(
                job.get("company", "") or ""
            )
            title = _title_key(job.get("title", ""))
            if jid and company and title:
                candidates.append((jid, company, title))
        if not candidates:
            return set()

        cutoff = (
            datetime.datetime.now()
            - datetime.timedelta(days=NOTIFICATION_DEDUP_DAYS)
        ).isoformat()
        companies = sorted({company for _, company, _ in candidates})
        placeholders = ",".join("?" * len(companies))
        rows = conn.execute(
            "SELECT company_key, title FROM jobs "
            "WHERE notified = 1 AND notified_at IS NOT NULL "
            f"  AND notified_at >= ? AND company_key IN ({placeholders})",
            [cutoff, *companies],
        ).fetchall()
        recent = {
            (row[0], _title_key(row[1]))
            for row in rows
        }
        return {
            jid
            for jid, company, title in candidates
            if (company, title) in recent
        }

    def _backfill_orphans(self, conn) -> None:
        """Re-classify active rows that have no gics_code.

        Uses the same configured passes/batch size, custom filters, and
        prompt builder as the main classification path. The LLM decides
        notify vs reject; there is no desired-gics gate. A row that still
        has no usable description is left unknown for the next run's requeue
        instead of being judged from its title alone.
        """
        if self.dry_run:
            return
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, company, location, url, description, "
            "gics_code, industry, gics_confidence, company_id "
            "FROM jobs WHERE status='approved' AND gics_code IS NULL"
        )
        rows = cur.fetchall()
        if not rows:
            return

        logger.info(f"Backfill: re-classifying {len(rows)} orphan active jobs")
        orphans = [dict(r) for r in rows]
        self._annotate_hints(conn, orphans)
        self._backfill_descriptions(conn, orphans, runlog=self._runlog)

        ready = [j for j in orphans if self._has_description(j)]
        deferred = [j for j in orphans if not self._has_description(j)]
        if deferred:
            deferred_ids = [
                j.get("id") or job_id(j.get("url", "")) for j in deferred
            ]
            # Leave these rows approved/gics-NULL so the next --backfill
            # retries them regardless of requeue_max_age_days.
            logger.info(
                "Backfill: deferring %d orphan job(s) with no usable "
                "description (kept approved for next --backfill)",
                len(deferred),
            )
            if self._runlog:
                self._runlog.event(
                    "classify.deferred_no_description",
                    stage="classify",
                    jobs=len(deferred),
                    job_ids=deferred_ids,
                    reason="missing_description",
                    source="backfill",
                )
        if not ready:
            return

        if not self.no_ai and not self._ai_usable():
            raise RuntimeError(
                "AI classification is enabled (no --no-ai) but ai.model or "
                "ai.endpoint is missing; refusing to classify orphans unjudged"
            )
        decisions = self._run_classification(
            conn, ready, runlog=self._runlog
        )
        self._apply_classification_outcomes(conn, ready, decisions)

    def filter(self, conn, jobs: list[dict]) -> list[dict]:
        """Annotate deterministic hints without dropping any job.

        Reject words, location mismatch, and blocked companies are hints for
        the LLM to weigh, not hard black-and-white drops. Every new job goes
        to LLM judgment. `last_filter_summary` records the post-dedup input
        size, the unchanged output size, and per-reason hint counts so the
        run log can report how many items carried signals.
        """
        jobs_before = len(jobs)
        counts = self._annotate_hints(conn, jobs)
        hinted = sum(
            1 for j in jobs
            if j.get("_title_reject_hints")
            or j.get("_location_hint")
            or j.get("_company_blocked")
        )
        self.last_filter_summary = {
            "jobs_before": jobs_before,
            "jobs_after": len(jobs),
            "hinted": hinted,
            "hints": counts,
        }
        return list(jobs)

    def _emit_filter_events(self, runlog) -> None:
        """Emit one run-log event per hint source plus the summary."""
        summary = self.last_filter_summary or {}
        counts = summary.get("hints", {})
        jobs_before = int(summary.get("jobs_before", 0))
        jobs_after = int(summary.get("jobs_after", 0))
        hinted = int(summary.get("hinted", 0))
        runlog.event("filter.location", stage="scrape",
                     hinted=counts.get("location_mismatch", 0))
        runlog.event("filter.title", stage="scrape",
                     hinted=counts.get("title_reject_word", 0))
        runlog.event("filter.blocked", stage="scrape",
                     hinted=counts.get("company_blocked", 0))
        runlog.event("filter.summary", stage="scrape",
                     jobs_before=jobs_before,
                     jobs_after=jobs_after,
                     rejected=jobs_before - jobs_after,
                     hinted=hinted,
                     by_reason=counts,
                     location_mismatch=counts.get("location_mismatch", 0),
                     title_reject_word=counts.get("title_reject_word", 0),
                     company_blocked=counts.get("company_blocked", 0))

    def classify_and_match(self, conn, jobs: list[dict], runlog=None) -> list[dict]:
        """Classify jobs with the LLM and return the ones it says to notify.

        Classification runs whenever AI is usable, regardless of whether
        desired_gics is empty. GICS is company context/preference, not a
        rejection gate: reject decisions come from the LLM (including
        custom-filter violations); notify decisions are matched no matter
        what the aggregated GICS code is. Jobs whose description cannot be
        fetched are left unknown for the next run's requeue rather than
        classified from a title alone.
        """
        self.last_classify_rejected = 0
        self.last_classify_review = 0
        if not jobs:
            return []
        if self.dry_run:
            logger.info("dry-run: skipping classification")
            return []

        self._annotate_hints(conn, jobs)
        now = datetime.datetime.now().isoformat()
        for j in jobs:
            if not j.get("scraped_at"):
                j["scraped_at"] = now
        self._backfill_descriptions(conn, jobs, runlog=runlog)
        for j in jobs:
            if not self.dry_run:
                self._store_job(conn, j)

        if not self.no_ai and not self._ai_usable():
            raise RuntimeError(
                "AI classification is enabled (no --no-ai) but ai.model or "
                "ai.endpoint is missing; refusing to approve jobs unjudged"
            )
        if not self.no_ai and self._ai_usable():
            classifiable = [j for j in jobs if self._has_description(j)]
            deferred = [j for j in jobs if not self._has_description(j)]
            if deferred:
                deferred_ids = [
                    j.get("id") or job_id(j.get("url", ""))
                    for j in deferred
                ]
                logger.info(
                    "Classification: deferring %d job(s) with no usable "
                    "description",
                    len(deferred),
                )
                if runlog:
                    runlog.event(
                        "classify.deferred_no_description",
                        stage="classify",
                        jobs=len(deferred),
                        job_ids=deferred_ids,
                        reason="missing_description",
                    )
            if not classifiable:
                return []
            logger.info(
                "Classifying %d jobs via multi-pass LLM judgment",
                len(classifiable),
            )
            decisions = self._run_classification(
                conn, classifiable, runlog=runlog
            )
            return self._apply_classification_outcomes(
                conn, classifiable, decisions
            )

        # No-AI (or unusable AI config) path: deterministic pass-through.
        # Everything stored/sent here is approved, not left unknown.
        matched = []
        for j in jobs:
            j["gics_code"] = None
            j["gics_confidence"] = 0.0
            j["industry"] = ""
            if not self.dry_run:
                jid = j.get("id") or job_id(j.get("url", ""))
                conn.execute(
                    "UPDATE jobs SET status='approved', gics_code=NULL, "
                    "gics_confidence=0.0, industry='' WHERE id = ?",
                    (jid,),
                )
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
                                   fit_score = ?, enriched_at = COALESCE(?, enriched_at) WHERE id = ?
                ''', (
                    j.get('summary'),
                    j.get('industry'),
                    j.get('gics_code'),
                    j.get('gics_confidence'),
                    j.get('fit_score'),
                    # enrich_batch stamps `enriched_at` only when it produced
                    # a real summary. Do not overwrite that with "now" for a
                    # job it skipped (no description): the field means "we got
                    # a result", and `COALESCE` keeps an earlier real value.
                    j.get('enriched_at'),
                    jid,
                ))
        finally:
            if own_conn:
                conn.commit()
                conn.close()

    def notify(
        self,
        jobs: list[dict],
        conn=None,
        runlog=None,
        *,
        allow_empty_body: bool = False,
    ) -> tuple[list[dict], list[dict]]:
        """Send jobs to Telegram and mark them notified in the DB.

        Splits the input list:
        - Jobs with gics_code != UNKNOWN_CODE → main Telegram notification
          (formatted, immediate, marked notified=1). This includes jobs whose
          gics_code is None (the company could not be classified); they are
          still delivered immediately rather than dropped.
        - Jobs with gics_code == UNKNOWN_CODE → returned in a second tuple
          element so the caller can send them via the daily digest channel
          (notify_unknowns_digest). They are NOT marked notified=1 here.

        A match whose body would be the "No description was supplied" line is
        held instead: it stays at notified=0 and
        ``_deliver_deferred_notifications`` retries it on later runs. Set
        ``allow_empty_body`` only for that deferred pass, which applies the
        age cap itself.

        Returns (notified_jobs, unknown_jobs) for callers that want to act
        on the unknowns (e.g. send the digest).
        """
        if not jobs:
            return [], []

        # Routing contract (do not change this to route None into the digest):
        #   gics_code != UNKNOWN_CODE -> immediate Telegram notification.
        #   gics_code == UNKNOWN_CODE -> daily-digest bucket.
        # UNKNOWN_CODE is the integer 0, but the LLM's literal "UNKNOWN" string
        # parses to None (src/multi_pass.py) and nothing maps None -> 0. So the
        # integer-0 branch is retained for the documented sentinel but is
        # currently unreachable in practice; NULL-gics notify outcomes take the
        # immediate path. If NULLs were routed to the digest, the digest (which
        # dedupes once per local date over THIS RUN's unknowns) would never
        # re-list them and they are never marked notified — silently dropping
        # roughly one job every few months.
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
            # Blocked companies are a prompt hint, not a hard drop: the LLM
            # judged the role (allowing genuine non-sales finance roles and
            # rejecting sales/agency roles). Do not override its decision.

            # Near-duplicate guard: LinkedIn reposts get a new job id, so the
            # URL dedup in _deduplicate() cannot see them. Suppress an exact
            # (company, normalized title) match that was already delivered
            # within the window. Mark it notified=1 with notified_at NULL so
            # it is not pending, but also never looks "delivered" to the
            # blank-notification repair pass (which requires notified_at).
            duplicate_ids = self._recent_duplicate_ids(conn, matched)
            if duplicate_ids:
                kept = []
                for job in matched:
                    jid = job.get("id") or job_id(job.get("url", ""))
                    if jid in duplicate_ids:
                        conn.execute(
                            "UPDATE jobs SET notified = 1, notified_at = NULL, "
                            "                notification_pending = 0 "
                            "WHERE id = ?",
                            (jid,),
                        )
                    else:
                        kept.append(job)
                logger.info(
                    "notify: suppressed %d repeat notification(s) "
                    "(same company + title within %d days)",
                    len(matched) - len(kept),
                    NOTIFICATION_DEDUP_DAYS,
                )
                if runlog:
                    runlog.event(
                        "notify.duplicate",
                        stage="notify",
                        suppressed=len(matched) - len(kept),
                        window_days=NOTIFICATION_DEDUP_DAYS,
                    )
                matched = kept

            # Body gate: a job whose page read was throttled has no
            # description, and enrichment skips anything under 50 chars, so
            # the message would be the "No description was supplied" line.
            # Hold it instead of sending it: the row stays approved /
            # notified=0 and the deferred pass retries it on later runs.
            self._deferred_ids = set()
            if not getattr(self, "no_ai", False) and not allow_empty_body:
                deferred = [j for j in matched if not has_usable_body(j)]
                if deferred:
                    matched = [j for j in matched if has_usable_body(j)]
                    for job in deferred:
                        jid = job.get("id") or job_id(job.get("url", ""))
                        self._deferred_ids.add(jid)
                        # Persist the hold. The deferred pass selects only
                        # marked rows, so historical approved/notified=0
                        # rows (before this queue existed) are never sent.
                        conn.execute(
                            "UPDATE jobs SET notification_pending = 1 "
                            "WHERE id = ?",
                            (jid,),
                        )
                    logger.info(
                        "notify: holding %d job(s) with no body; retrying "
                        "on a later run",
                        len(deferred),
                    )
                    if runlog:
                        runlog.event(
                            "notify.deferred", stage="notify",
                            jobs=len(deferred),
                            job_ids=sorted(self._deferred_ids),
                            reason="no_body",
                        )

            if not matched:
                return [], unknowns

            sent = notify_telegram(matched, runlog=runlog)

            if not sent:
                # Telegram did not accept the message(s). Do NOT mark the jobs
                # notified: a row with notified=1 is never offered again, so
                # marking a failed send as delivered would be a silent,
                # permanent loss. Leaving them at notified=0 means the next
                # run offers them again — a duplicate is recoverable, a lost
                # job is not.
                logger.error(
                    f"notify: Telegram send failed for {len(matched)} job(s); "
                    f"they stay un-notified and will be offered again"
                )
                if runlog:
                    runlog.event(
                        "notify.failed", stage="notify",
                        message="Telegram send failed; jobs left un-notified",
                        jobs=len(matched),
                    )
                # Mark them for the deferred pass: a failed send must be
                # retried, and without the marker nothing would offer an
                # approved row again on later runs.
                for job in matched:
                    jid = job.get("id") or job_id(job.get("url", ""))
                    conn.execute(
                        "UPDATE jobs SET notification_pending = 1 WHERE id = ?",
                        (jid,),
                    )
                return [], unknowns

            now = datetime.datetime.now().isoformat()
            for j in matched:
                jid = j.get("id") or job_id(j.get("url", ""))
                conn.execute(
                    "UPDATE jobs SET notified=1, notified_at=?, "
                    "                notification_pending=0, status='approved' "
                    "WHERE id=?",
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
