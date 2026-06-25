import logging
from pathlib import Path

from src.config import ValidatedConfig, validate_classification_config
from src.db import (
    job_id,
    prune_old,
    reject_and_remove,
    setup_database,
    store_job,
)
from src.enrich import enrich_batch
from src.gics import (
    UNKNOWN_CODE,
    classify_gics_batch,
    disambiguate_low_confidence_jobs,
    reclassify_unknowns,
)
from src.relevance import check_role_relevance
from src.scrape import filter_by_reject_words, filter_location, search_all
from src.telegram import notify_telegram, notify_unknowns_digest


def _row_to_job_dict(row) -> dict:
    """Convert a sqlite3 Row to the dict shape expected by enrich/classify."""
    return {
        'id': row[0],
        'title': row[1],
        'company': row[2],
        'location': row[3],
        'url': row[4],
        'description': row[5],
        'gics_code': row[6],
        'industry': row[7],
        'gics_confidence': row[8],
    }

logger = logging.getLogger(__name__)


class Pipeline:
    """Job search pipeline. Each method is independently testable."""

    def __init__(self, config: dict, validated: 'ValidatedConfig', no_ai: bool = False, dry_run: bool = False, backfill: bool = False):
        self.config = config
        self.validated = validated
        self.no_ai = no_ai
        self.dry_run = dry_run
        self.backfill = backfill
        self._db_path = str(Path(__file__).parent.parent / self.config.get("database", {}).get("path", "data/jobs.db"))
        self.classification_config = validate_classification_config(config)
        self._setup_logging()

    def _setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

    def run(self) -> None:
        """Run full pipeline: backfill → scrape → filter → classify → enrich → notify → prune.

        Everything that touches the DB shares a single connection inside a
        single transaction (when not in dry-run mode). If any step raises,
        the changes are rolled back together rather than leaving the DB in a
        half-updated state.
        """
        logger.info("Starting job search pipeline")
        retention = self.config.get("database", {}).get("retention_days", 365)

        conn = setup_database(self._db_path)

        try:
            # Backfill orphans: re-classify any active rows that slipped through
            # the new pipeline (e.g. migrated from a legacy rejections.db that
            # didn't track scraped_at, or stored before classification was added).
            # Idempotent — only touches active jobs that have no gics_code.
            # Opt-in: only runs when --backfill is passed.
            if self.backfill and not self.no_ai and not self.dry_run:
                logger.info("Backfill mode: re-classifying active jobs")
                ai_config = self.config.get("ai", {})
                self._backfill_orphans(conn)
                # Also verify existing 20202020 active jobs through the
                # role-relevance gate. Catches false positives that passed
                # the old pipeline before the gate existed.
                self._backfill_consulting_gate(conn, ai_config)

            # Scrape
            terms = self.config.get("search", {}).get("terms", ["intern"])
            locations = self.config.get("search", {}).get("locations", ["Hong Kong"])
            logger.info(f"Scraping: {len(terms)} terms × {len(locations)} locations")
            jobs = search_all(terms, locations, self.config)
            logger.info(f"Fetched: {len(jobs)} jobs")

            if not jobs:
                logger.info("No jobs found")
                return

            # Dedup
            new_jobs = self._deduplicate(conn, jobs)
            logger.info(f"New: {len(new_jobs)}, dupes: {len(jobs) - len(new_jobs)}")

            if not new_jobs:
                logger.info("All jobs are duplicates")
                return

            # Filter
            new_jobs = self.filter(conn, new_jobs)
            logger.info(f"After filters: {len(new_jobs)} jobs")

            if not new_jobs:
                logger.info("No jobs after filtering")
                return

            # Classify + match (skip if no_ai)
            if self.no_ai:
                all_matched = []
                for j in new_jobs:
                    j['gics_code'] = None
                    j['gics_confidence'] = 0.0
                    j['industry'] = ''
                    if not self.dry_run:
                        store_job(conn, j)
                    all_matched.append(j)
            else:
                all_matched = self.classify_and_match(conn, new_jobs)
            logger.info(f"Matched: {len(all_matched)} jobs")

            if not all_matched:
                logger.info("No jobs to enrich")
                return

            # Enrich (uses the shared connection)
            if not self.no_ai:
                self.enrich(all_matched, conn=conn)

            # Notify (uses the shared connection)
            # Splits UNKNOWN_CODE jobs from the regular matched list — they
            # go to a daily digest instead of the immediate notification.
            _, unknown_jobs = self.notify(all_matched, conn=conn)
            if unknown_jobs:
                self.send_unknowns_digest(unknown_jobs)

            # Prune
            if not self.dry_run:
                logger.info(f"Pruning jobs older than {retention} days")
                prune_old(conn, retention)

            if not self.dry_run:
                conn.commit()
        except Exception:
            if not self.dry_run:
                conn.rollback()
            raise
        finally:
            conn.close()
        logger.info("Pipeline complete")

    def _deduplicate(self, conn, jobs: list[dict]) -> list[dict]:
        """Remove jobs already in DB."""
        cur = conn.cursor()
        new_jobs = []
        seen_urls = set()
        for j in jobs:
            url = j.get('url', '')
            jid = job_id(url)
            if jid in seen_urls:
                continue
            seen_urls.add(jid)
            cur.execute('SELECT id FROM jobs WHERE id = ?', (jid,))
            if not cur.fetchone():
                new_jobs.append(j)
        return new_jobs

    def _backfill_orphans(self, conn) -> None:
        """Re-classify active rows that have no gics_code.

        Catches jobs that slipped through the new pipeline (e.g. rows migrated
        from a legacy rejections.db that didn't track scraped_at). After two
        classification attempts, jobs that still don't get a gics_code — or
        whose code is not in desired_gics — are marked rejected so they no
        longer sit in the active limbo.
        """
        desired_gics = set(self.validated.desired_gics)
        rejected_gics = set(self.validated.rejected_gics)
        ai_config = self.config.get("ai", {})

        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, company, location, url, description, "
            "gics_code, industry, gics_confidence "
            "FROM jobs WHERE status='active' AND gics_code IS NULL"
        )
        rows = cur.fetchall()
        if not rows:
            return

        logger.info(f"Backfill: re-classifying {len(rows)} orphan active jobs")
        orphans = [_row_to_job_dict(r) for r in rows]

        # Single-pass classification (combined GICS + role_relevance in one LLM call)
        # Sets j['gics_code'], j['_role_relevant'], j['_role_relevance_confidence'].
        classify_gics_batch(orphans, ai_config, self.classification_config)
        # Disambiguation pass for low-confidence orphans
        disambiguate_low_confidence_jobs(orphans, ai_config)
        # Note: no separate check_role_relevance call — combined prompt already handles it.

        re_matched = 0
        re_rejected = 0
        for j in orphans:
            gics = j.get('gics_code')
            role_relevant = j.get('_role_relevant', True)
            reason = None
            detail = None

            if gics is None:
                # No classification. Treat as UNKNOWN_CODE.
                gics = UNKNOWN_CODE
                j['gics_code'] = UNKNOWN_CODE
                if not role_relevant:
                    reason = 'legacy_orphan_role_not_finance_relevant'
                    detail = 'code=None role_relevant=False'
                # else: pass through
            elif gics == UNKNOWN_CODE:
                if not role_relevant:
                    reason = 'legacy_orphan_role_not_finance_relevant'
                    detail = 'code=0 role_relevant=False'
                # else: pass through
            elif desired_gics and gics not in desired_gics:
                reason = 'legacy_orphan_no_match'
                detail = f'code={gics}'
            elif rejected_gics and gics in rejected_gics:
                reason = 'legacy_orphan_rejected_gics'
                detail = f'code={gics}'
            elif not role_relevant:
                reason = 'legacy_orphan_role_not_finance_relevant'
                detail = f'code={gics}'
            else:
                # Newly matched — keep active with updated gics/industry
                conn.execute(
                    "UPDATE jobs SET gics_code=?, industry=?, gics_confidence=? WHERE id=?",
                    (gics, j.get('industry', ''), j.get('gics_confidence', 0.0), j['id']),
                )
                re_matched += 1
                continue

            if reason is None:
                # Pass-through case: store updated gics/industry without rejecting
                conn.execute(
                    "UPDATE jobs SET gics_code=?, industry=?, gics_confidence=? WHERE id=?",
                    (gics, j.get('industry', ''), j.get('gics_confidence', 0.0), j['id']),
                )
                re_matched += 1
                continue

            conn.execute(
                "UPDATE jobs SET status='rejected', gics_code=?, industry=?, "
                "gics_confidence=?, rejection_reason=?, rejection_detail=? WHERE id=?",
                (
                    gics,
                    j.get('industry', ''),
                    j.get('gics_confidence', 0.0),
                    reason,
                    detail,
                    j['id'],
                ),
            )
            re_rejected += 1

        conn.commit()
        logger.info(f"Backfill: {re_matched} re-matched, {re_rejected} rejected")

    def _backfill_consulting_gate(self, conn, ai_config: dict) -> None:
        """Run the role-relevance gate on existing active jobs.

        Catches false positives that slipped through before the gate existed:
        architecture firms, design firms, PR firms, content creators, etc.
        that were classified into a desired GICS bucket but whose roles are
        not finance-relevant.
        """
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, company, location, url, description, "
            "gics_code, industry, gics_confidence "
            "FROM jobs WHERE status='active'"
        )
        rows = cur.fetchall()
        if not rows:
            return

        logger.info(
            f"Backfill relevance gate: verifying {len(rows)} active jobs"
        )
        active_jobs = [_row_to_job_dict(r) for r in rows]

        for j in active_jobs:
            relevant = check_role_relevance(j, ai_config)
            if not relevant:
                conn.execute(
                    "UPDATE jobs SET status='rejected', rejection_reason=?, "
                    "rejection_detail=? WHERE id=?",
                    (
                        'role_not_finance_relevant',
                        'backfill: role not finance-relevant',
                        j['id'],
                    ),
                )

        conn.commit()
        logger.info("Backfill consulting gate: complete")

    def filter(self, conn, jobs: list[dict]) -> list[dict]:
        """Apply location + title reject word filters."""
        reject_words = self.validated.reject_words

        passed, loc_rejected = filter_location(jobs)
        for j in loc_rejected:
            if not self.dry_run:
                reject_and_remove(conn, j, 'location_mismatch', j.get('location', ''))

        if reject_words:
            passed, title_rejected = filter_by_reject_words(passed, reject_words)
            for j in title_rejected:
                if not self.dry_run:
                    reject_and_remove(conn, j, 'title_reject_word', j.get('_reject_word', ''))

        return passed

    def classify_and_match(self, conn, jobs: list[dict]) -> list[dict]:
        """Classify by GICS and filter to matched jobs."""
        desired_gics = set(self.validated.desired_gics)
        rejected_gics = set(self.validated.rejected_gics)
        ai_config = self.config.get("ai", {})

        for j in jobs:
            j['scraped_at'] = __import__('datetime').datetime.now().isoformat()

        # Classify + role-relevance: single LLM call per batch (combined prompt).
        # Sets j['gics_code'], j['industry'], j['gics_confidence'],
        # j['_role_relevant'], j['_role_relevance_confidence'].
        if not self.no_ai and desired_gics:
            logger.info(f"Classifying {len(jobs)} jobs via GICS+role (combined)")
            classify_gics_batch(jobs, ai_config, self.classification_config)
            # Disambiguation pass: re-verify low-confidence classifications.
            # Costs N more LLM calls (one per low-conf job) but improves accuracy.
            disambiguate_low_confidence_jobs(jobs, ai_config)
            # Optional secondary pass: best-effort re-classify UNKNOWNs.
            # Off by default because it tends to produce confidently-wrong
            # codes for genuinely unknown firms. Enable via
            # `classification.reclassify_unknowns: true` in config.yaml.
            if self.classification_config.reclassify_unknowns:
                reclassify_unknowns(jobs, ai_config, self.classification_config)
            rejected_count = sum(
                1 for j in jobs if j.get('_role_relevant') is False
            )
            if rejected_count:
                logger.info(
                    f"Role-relevance gate: rejected {rejected_count}/{len(jobs)} "
                    f"as non-finance roles"
                )

        # Store and match
        matched = []
        for j in jobs:
            gics = j.get('gics_code')
            role_relevant = j.get('_role_relevant', True)
            reason = None

            if gics is None:
                # Legacy case: row migrated from before classification existed.
                reason = 'gics_no_match'
            elif gics == UNKNOWN_CODE:
                # LLM returned UNKNOWN. Don't reject just for being unknown —
                # the company might be real but the LLM was uncertain. If the
                # role is finance-relevant, the user can still be notified.
                if not role_relevant:
                    reason = 'role_not_finance_relevant'
                # else: pass through; will be notified if role_relevant
            elif rejected_gics and gics in rejected_gics:
                reason = 'gics_rejected'
            elif desired_gics and gics not in desired_gics:
                reason = 'gics_no_match'
            elif not role_relevant:
                # GICS in desired_gics but role not relevant
                reason = 'role_not_finance_relevant'

            if reason:
                if not self.dry_run:
                    store_job(conn, j)
                    # For UNKNOWN_CODE (gics=0), include role_relevance hint in detail
                    if gics == UNKNOWN_CODE:
                        detail = f'code=0 role_relevant={role_relevant}'
                    else:
                        detail = f'code={gics}'
                    reject_and_remove(conn, j, reason, detail)
            else:
                if not self.dry_run:
                    store_job(conn, j)
                matched.append(j)

        return matched

    def enrich(self, jobs: list[dict], conn=None) -> None:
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
        enrich_batch(jobs, self.config, ai_config)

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
                    j.get('summary'), j.get('industry'), j.get('gics_code'), j.get('gics_confidence'),
                    j.get('fit_score'), j.get('enriched_at'), jid
                ))
            if own_conn:
                conn.commit()
        finally:
            if own_conn:
                conn.close()

    def notify(self, jobs: list[dict], conn=None) -> None:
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

        if not notify_telegram(matched):
            return [], unknowns

        own_conn = conn is None
        if own_conn:
            conn = setup_database(self._db_path)
        try:
            for j in matched:
                jid = job_id(j.get('url', ''))
                conn.execute('UPDATE jobs SET notified = 1 WHERE id = ?', (jid,))
            if own_conn:
                conn.commit()
        finally:
            if own_conn:
                conn.close()
        logger.info(
            f"Telegram: {len(matched)} matched jobs sent "
            f"({len(unknowns)} UNKNOWN jobs routed to daily digest)"
        )
        return matched, unknowns

    def send_unknowns_digest(self, unknown_jobs: list[dict]) -> bool:
        """Send the daily UNKNOWN-code digest. Bypassed if already sent today.

        Wrapper around telegram.notify_unknowns_digest that lives here so
        Pipeline.run() doesn't need to import telegram directly.
        """
        return notify_unknowns_digest(unknown_jobs)
