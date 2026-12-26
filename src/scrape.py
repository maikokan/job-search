"""Job scraping via JobSpy."""
import inspect
import logging
import math
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from jobspy import Site, scrape_jobs

logger = logging.getLogger(__name__)

# JobSpy renamed the LinkedIn description flag in 1.4.0:
#   1.1.x: linkedin_fetch_description=...   (+ a **kwargs catch-all)
#   1.4.x: fetch_description=...             (no **kwargs; unknown kwarg -> TypeError)
# The catch-all makes this asymmetric and dangerous: passing the NEW name to
# the OLD version is silently swallowed, so descriptions would stop being
# fetched and the LLM would see empty text with no error anywhere. Detect the
# supported name once at import and use it for every call.
_SCRAPE_JOBS_PARAMS = inspect.signature(scrape_jobs).parameters
DESCRIPTION_FLAG_KWARG = (
    "fetch_description"
    if "fetch_description" in _SCRAPE_JOBS_PARAMS
    else "linkedin_fetch_description"
)

# JobSpy 1.1.x retried an HTTP 429 three times with 5/10/20 s backoff. 1.4+
# does not retry at all: it records the failure in ``df.attrs["errors"]`` and
# returns whatever it had. A throttled term therefore truncates silently, so
# we do the retry ourselves.
_RATE_LIMIT_RE = re.compile(r"429|rate.?limit|too many", re.I)
# JobSpy reports 403/authwall blocks and unexpected page shapes as board
# errors just like 429s. Those are not a quiet day: the term failed.
_BLOCKED_RE = re.compile(
    r"\b403\b|\b401\b|blocked|authwall|captcha|checkpoint|"
    r"unexpected page with no jobs|unauthori[sz]ed|"
    r"redirect(?:ed)? to\s+\S*(?:login|authwall|checkpoint|signin)",
    re.I,
)
_RETRY_MIN_SECONDS = 45.0
_RETRY_MAX_SECONDS = 90.0


def _sleep(seconds: float) -> None:
    """Sleep indirection, so the test suite can avoid a real wait."""
    time.sleep(seconds)


class _CooldownGate:
    """A shared pause between scrape attempts, across all worker threads.

    The terms are scraped concurrently (``scrapers.max_workers``, default 8).
    Without a gate, one term hitting a rate limit does not stop the others:
    every worker reaches the wall at the same moment and every term truncates
    at once, which is exactly the silent-empty-scrape failure this class
    exists to prevent. The first rate-limit signal trips the gate and the
    remaining workers wait it out before firing their next request.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until = 0.0

    def trip(self, seconds: float) -> None:
        """Hold every worker back for at least ``seconds`` from now."""
        with self._lock:
            self._until = max(self._until, time.monotonic() + seconds)

    def wait(self) -> float:
        """Block until the cooldown expires. Returns the seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                remaining = self._until - time.monotonic()
            if remaining <= 0:
                return waited
            time.sleep(min(0.5, remaining))
            waited += 0.5

    def reset(self) -> None:
        with self._lock:
            self._until = 0.0


# One gate per process: the workers of one run share it, and `search_all`
# resets it at the start of each run.
_COOLDOWN = _CooldownGate()


# JobSpy 1.5.0 records one warning per unreadable job page. A blocked
# LinkedIn search can produce hundreds of them; log a sample and a count
# rather than flooding run_log.
MAX_BOARD_WARNINGS = 10


def _surface_board_diagnostics(
    df: object, query: str, location: str, runlog
) -> tuple[dict, int, bool]:
    """Log per-board errors/warnings that JobSpy reports in ``df.attrs``.

    JobSpy 1.4+ records a truncated scrape in ``df.attrs["errors"]``; 1.5.0
    also puts one warning per unreadable job page in ``df.attrs["warnings"]``.
    Neither raises, so without this a blocked board looks like a query that
    simply returned nothing.

    Returns ``(errors, warning_count, warnings_rate_limited)``. The caller
    reacts to the error mapping for its retry; the warning count/flag keeps
    the log bounded and lets the pipeline defer description backfill when the
    page reads are themselves being throttled.
    """
    attrs = getattr(df, "attrs", None) or {}
    errors = attrs.get("errors") or {}
    warnings = attrs.get("warnings") or {}
    warning_count = 0
    warnings_rate_limited = False

    if isinstance(errors, dict):
        for site, message in errors.items():
            text = _safe_str(message) or str(message)
            logger.error(f"  {site} board error: {text}")
            if runlog:
                runlog.event(
                    "scrape.board_error", stage="scrape",
                    message=f"{site}: {text}",
                    site=str(site), error=text,
                    term=query, location=location,
                )

    if isinstance(warnings, dict):
        for site, messages in warnings.items():
            if isinstance(messages, str):
                messages = [messages]
            messages = list(messages or [])
            warning_count += len(messages)
            for index, message in enumerate(messages):
                text = _safe_str(message) or str(message)
                if _RATE_LIMIT_RE.search(text) or _BLOCKED_RE.search(text):
                    warnings_rate_limited = True
                if index < MAX_BOARD_WARNINGS:
                    logger.warning(f"  {site} board warning: {text}")
                    if runlog:
                        runlog.event(
                            "scrape.board_warning", stage="scrape",
                            message=f"{site}: {text}",
                            site=str(site), warning=text,
                            term=query, location=location,
                        )
                elif index == MAX_BOARD_WARNINGS:
                    logger.warning(
                        "  %s board warnings: %d more suppressed",
                        site,
                        len(messages) - MAX_BOARD_WARNINGS,
                    )

    return (
        errors if isinstance(errors, dict) else {},
        warning_count,
        warnings_rate_limited,
    )


def _is_rate_limited(errors: dict) -> bool:
    """True if any board error says we were rate limited (429 / too many)."""
    for message in (errors or {}).values():
        if _RATE_LIMIT_RE.search(_safe_str(message) or str(message)):
            return True
    return False


def _is_blocked(errors: dict) -> bool:
    """True if any board error says the request was blocked/authwalled."""
    for message in (errors or {}).values():
        if _BLOCKED_RE.search(_safe_str(message) or str(message)):
            return True
    return False


def _format_board_errors(errors: dict) -> str:
    """Join board errors into one compact diagnostic string."""
    parts = []
    for site, message in (errors or {}).items():
        text = _safe_str(message) or str(message)
        parts.append(f"{site}: {text}")
    return "; ".join(parts)


def _normalize_whitespace(text: object) -> str | None:
    """Collapse 2+ consecutive blank lines into one. Strips leading/trailing whitespace.

    Returns None for anything that is not a string (None, NaN, numbers) so callers
    never hit ``re.sub`` with a non-string payload.
    """
    if not isinstance(text, str):
        return None
    if not text:
        return text
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _safe_str(value: object) -> str:
    """Coerce a scraped cell to ``str``; non-strings (None, NaN, numbers) become ``""``."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, str):
        return value
    return ""


def resolve_sites(site_names: list[str]) -> list[Site]:
    """Convert string names to JobSpy Site enums."""
    sites = []
    for name in site_names:
        try:
            sites.append(Site[name.upper()])
        except KeyError:
            logger.warning(f"Warning: unknown site '{name}', skipping")
    if not sites:
        logger.error(
            "All configured sites failed to resolve; falling back to LinkedIn. "
            "Check your scrapers.sites config."
        )
        return [Site.LINKEDIN]
    return sites


class ScrapeStats:
    """Counters for one scrape pass: how many terms ran, how many failed.

    A term that fails is not fatal — the other terms still return their jobs —
    but the pipeline needs to know, because "no jobs" and "every term was
    throttled" are very different situations: the first is a quiet day, the
    second is an outage that must not be mistaken for one.

    `terms_failed` means a term produced no jobs. `terms_degraded` means a
    term was throttled but still returned partial results; that is a warning,
    not an outage.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.terms_total = 0
        self.terms_failed = 0
        self.terms_degraded = 0
        # JobSpy 1.5.0 reports unreadable job pages as warnings. Track them so
        # the pipeline can log a bounded summary and defer description
        # backfill when those reads are being throttled.
        self.description_warnings = 0
        self.description_rate_limited = False

    def term_started(self) -> None:
        with self._lock:
            self.terms_total += 1

    def term_failed(self) -> None:
        """A term produced no usable jobs at all."""
        with self._lock:
            self.terms_failed += 1

    def term_degraded(self) -> None:
        """A term was throttled but still returned some jobs.

        Separate from `term_failed`: a run with partial results is degraded,
        not an outage, and the pipeline must not call it "7/7 failed".
        """
        with self._lock:
            self.terms_degraded += 1

    def note_warnings(self, count: int, rate_limited: bool) -> None:
        with self._lock:
            self.description_warnings += max(0, count)
            if rate_limited:
                self.description_rate_limited = True


def _rows_to_jobs(df) -> list[dict]:
    """Turn a JobSpy result frame into the job dicts the pipeline stores."""
    jobs: list[dict] = []
    if df is None or df.empty:
        return jobs
    for _, row in df.iterrows():
        try:
            # Fix "today" location → Remote
            job_location = _safe_str(row.get('location'))
            if job_location.lower() == 'today':
                job_location = 'Remote'

            remote_raw = row.get('is_remote', False)
            is_remote = False if isinstance(remote_raw, float) and math.isnan(remote_raw) else bool(remote_raw)

            # A row without a URL cannot be identified: db.job_id() hashes
            # the URL, so every url-less row would collide on the same id
            # and dedupe to one job. Drop it rather than store a blank key.
            job_url = _safe_str(row.get('job_url')).strip()
            if not job_url:
                logger.warning(
                    f"    Skipping row with no url: "
                    f"title={_safe_str(row.get('title'))[:80]!r}"
                )
                continue

            jobs.append({
                'title': _safe_str(row.get('title')),
                'company': _safe_str(row.get('company')),
                'location': job_location,
                'url': job_url,
                'job_type': _safe_str(row.get('job_type')),
                'is_remote': is_remote,
                'description': _normalize_whitespace(row.get('description')),
            })
        except Exception as e:  # noqa: BLE001 — one bad row must not kill the term
            logger.warning(
                f"    Skipping malformed row "
                f"url={_safe_str(row.get('job_url'))[:80]!r} "
                f"title={_safe_str(row.get('title'))[:80]!r}: {e}"
            )
            continue
    return jobs


def _merge_jobs(first: list[dict], second: list[dict]) -> list[dict]:
    """Merge two result sets by job URL, keeping the first occurrence."""
    merged = list(first)
    seen = {j.get('url') for j in merged}
    for job in second:
        url = job.get('url')
        if url in seen:
            continue
        seen.add(url)
        merged.append(job)
    return merged


def search_single(
    query: str,
    location: str,
    config: dict,
    runlog=None,
    stats: ScrapeStats | None = None,
) -> list[dict]:
    """Run one JobSpy search. Returns list of job dicts."""
    scrapers = config.get('scrapers', {})
    search = config.get('search', {})
    sites = resolve_sites(scrapers.get('sites', ['linkedin']))
    if stats is not None:
        stats.term_started()

    logger.info(f"  '{query}' in {location} ({', '.join(s.name.lower() for s in sites)})")

    jobs: list[dict] = []

    try:
        # `radius` was removed: 1.1.x swallowed it via **kwargs and never read
        # it, 1.4+ rejects it outright. The real parameter is `distance`,
        # already defaulted to 50 by JobSpy and already in effect before.
        # `is_remote` is kept even though LinkedIn ignores it (it says so
        # in df.attrs["warnings"]): dropping it would lose the server-side
        # filter if JobSpy is ever downgraded.
        scrape_kwargs = {
            'site_name': sites,
            'search_term': query,
            'location': location,
            'results_wanted': search.get('results_per_term', 50),
            'hours_old': search.get('hours_old', 24),
            'is_remote': search.get('is_remote', False),
            DESCRIPTION_FLAG_KWARG: scrapers.get('linkedin_fetch_description', True),
            'proxies': scrapers.get('proxies'),
            'verbose': 0,
        }
        # If another term was rate limited, wait it out before firing this
        # request. Without this the workers all reach the wall together and
        # every term truncates at once.
        _COOLDOWN.wait()
        df = scrape_jobs(**scrape_kwargs)

        # Before the empty check: a blocked/throttled board yields an EMPTY df
        # with the reason in df.attrs["errors"], which is exactly the case
        # worth reporting.
        errors, warning_count, warnings_rate_limited = (
            _surface_board_diagnostics(df, query, location, runlog)
        )
        search_limited = _is_rate_limited(errors)
        search_blocked = _is_blocked(errors)
        if stats is not None:
            # A throttled/blocked search means page reads will hit the same
            # wall, so the pipeline must skip description backfill this run.
            stats.note_warnings(
                warning_count,
                warnings_rate_limited or search_limited or search_blocked,
            )
        if warnings_rate_limited:
            # Description page reads are being throttled even if the search
            # itself returned rows. Hold the other workers back briefly.
            _COOLDOWN.trip(30.0)
        jobs = _rows_to_jobs(df)

        retried = False
        if search_limited:
            # JobSpy 1.4.x does not retry a 429 (1.1.x did, 3x with backoff),
            # so we do it ourselves — exactly once for this term. The cooldown
            # gate holds the other workers back at the same time, so a burst
            # does not turn into seven truncated terms.
            delay = random.uniform(_RETRY_MIN_SECONDS, _RETRY_MAX_SECONDS)
            logger.warning(
                f"  '{query}' in {location}: rate limited, retrying once in {delay:.0f}s"
            )
            if runlog:
                runlog.event(
                    "scrape.term.retry", stage="scrape",
                    term=query, location=location,
                    reason="rate_limited", delay_seconds=round(delay, 1),
                )
            _COOLDOWN.trip(delay)
            _sleep(delay)
            df = scrape_jobs(**scrape_kwargs)
            errors, retry_warnings, retry_rate_limited = (
                _surface_board_diagnostics(df, query, location, runlog)
            )
            retry_limited = _is_rate_limited(errors)
            retry_blocked = _is_blocked(errors)
            if stats is not None:
                stats.note_warnings(
                    retry_warnings,
                    retry_rate_limited or retry_limited or retry_blocked,
                )
            jobs = _merge_jobs(jobs, _rows_to_jobs(df))
            retried = True

        if errors:
            # Any remaining board error means the term did not run cleanly:
            # 429 after retry, a 403/authwall block, `unexpected page with no
            # jobs (blocked?)`, or a generic 5xx/parse error. Mark the term
            # failed/degraded so an all-terms outage is not a silent empty
            # day and the failure-streak alert can fire.
            rate_limited = _is_rate_limited(errors)
            blocked = _is_blocked(errors)
            if rate_limited:
                failure_kind = "rate_limited"
                error_text = (
                    "rate limited after retry" if retried else "rate limited"
                )
            elif blocked:
                failure_kind = "blocked"
                error_text = _format_board_errors(errors)
            else:
                failure_kind = "error"
                error_text = _format_board_errors(errors)
            if rate_limited and retried:
                logger.error(
                    f"  '{query}' in {location}: still rate limited after the retry"
                )
            else:
                logger.error(
                    f"  '{query}' in {location}: board {failure_kind}: {error_text}"
                )
            if stats is not None:
                if jobs:
                    stats.term_degraded()
                else:
                    stats.term_failed()
            if runlog:
                runlog.event(
                    "scrape.term.error", stage="scrape",
                    term=query, location=location,
                    error=error_text,
                    reason=failure_kind,
                    jobs_fetched=len(jobs),
                    degraded=bool(jobs),
                )

        if not jobs:
            return []

        if runlog:
            runlog.event("scrape.term", stage="scrape",
                         term=query, location=location,
                         jobs_fetched=len(jobs),
                         sites=[s.name.lower() for s in sites],
                         linkedin_fetch_description=scrapers.get("linkedin_fetch_description", True),
                         results_per_term=search.get("results_per_term", 50),
                         hours_old=search.get("hours_old", 24))
        return jobs

    except Exception as e:  # noqa: BLE001 — a failed term is reported, not fatal
        logger.error(f"  Error: {e}")
        if stats is not None:
            if jobs:
                stats.term_degraded()
            else:
                stats.term_failed()
        if runlog:
            runlog.event("scrape.term.error", stage="scrape",
                         term=query, location=location, error=str(e))
            runlog.event("scrape.term", stage="scrape",
                         term=query, location=location,
                         jobs_fetched=len(jobs),
                         sites=[s.name.lower() for s in sites],
                         linkedin_fetch_description=scrapers.get("linkedin_fetch_description", True),
                         results_per_term=search.get("results_per_term", 50),
                         hours_old=search.get("hours_old", 24))
        return jobs


def search_all(
    terms: list[str],
    locations: list[str],
    config: dict,
    runlog=None,
    stats: ScrapeStats | None = None,
) -> list[dict]:
    """Search all terms × locations in parallel. Returns all jobs."""
    tasks = [(term, loc) for loc in locations for term in terms]
    all_jobs = []
    max_workers = config.get('scrapers', {}).get('max_workers', 8)
    if stats is None:
        stats = ScrapeStats()

    # A cooldown tripped by the previous run must not leak into this one.
    _COOLDOWN.reset()

    # The RunLogger owns a sqlite3 connection opened on the main thread
    # (check_same_thread=True), so worker threads must not write through it.
    # ThreadSafeRunLogger queues events; flush() drains them here.
    safe_runlog = None
    if runlog is not None:
        from src.observability import ThreadSafeRunLogger
        safe_runlog = ThreadSafeRunLogger(runlog)

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(search_single, term, loc, config, safe_runlog, stats): (term, loc)
                       for term, loc in tasks}
            for future in as_completed(futures):
                term, loc = futures[future]
                try:
                    jobs = future.result()
                    if runlog:
                        runlog.event("scrape.term.complete", stage="scrape",
                                     term=term, location=loc,
                                     jobs_returned=len(jobs))
                    logger.debug(f"    → {term!r} in {loc}: {len(jobs)} results")
                    all_jobs.extend(jobs)
                except Exception as e:  # noqa: BLE001 — isolate one failed term
                    logger.error(f"    → {term!r} in {loc}: ERROR {e}")
                finally:
                    if safe_runlog is not None:
                        safe_runlog.flush()
    finally:
        if safe_runlog is not None:
            safe_runlog.close()

    return all_jobs


def _reject_word_pattern(word: str) -> str:
    """Build a regex that matches `word` as a standalone term in a title.

    Boundaries are the ASCII-only class ``[A-Za-z0-9_]`` rather than Python's
    Unicode ``\\w`` so terms still match when adjacent to CJK / Japanese
    characters (e.g. 'Senior' inside ``资金财务Senior Treasury BP``, or the
    CJK term ``经理`` inside ``财务经理``) while still rejecting the term when
    it is glued to ASCII letters/digits (``senioranalyst``, ``Seniority``).
    Punctuation such as in ``C++`` or ``.NET`` remains a non-ASCII-word
    boundary, so terms containing punctuation are still matched.
    """
    return r'(?<![A-Za-z0-9_])' + re.escape(word.lower()) + r'(?![A-Za-z0-9_])'


def filter_by_reject_words(jobs: list[dict], reject_words: list) -> tuple[list[dict], list[dict]]:
    """Split jobs into kept and rejected based on title reject words."""
    if not reject_words:
        return jobs, []
    kept, rejected = [], []
    for j in jobs:
        title = j.get('title', '')
        matched_word = None
        for word in reject_words:
            pattern = _reject_word_pattern(word)
            if re.search(pattern, title.lower()):
                matched_word = word
                break
        if matched_word:
            j['_reject_word'] = matched_word
            rejected.append(j)
        else:
            kept.append(j)
    return kept, rejected


_LINKEDIN_JOB_ID_RE = re.compile(r"/jobs/view/(\d+)")


class DescriptionRateLimited(Exception):
    """A job-page description read was throttled; stop the backfill batch."""


class DescriptionBlocked(Exception):
    """One job page was blocked/authwalled; skip it and keep draining the queue."""


# Stop the batch if individual blocked/429 pages suggest a broader IP block.
MAX_CONSECUTIVE_PAGE_BLOCKS = 8
MAX_CONSECUTIVE_RATE_LIMITED_PAGES = 3


def _is_blocking_message(text: str) -> bool:
    """True for rate-limit/blocked/authwall messages on a page read."""
    return bool(_RATE_LIMIT_RE.search(text) or _BLOCKED_RE.search(text))


def fetch_linkedin_description(
    url: str, *, proxies: list[str] | str | None = None
) -> str | None:
    """Fetch one LinkedIn job description through JobSpy's session.

    The board summary sometimes arrives without a description (a 429 during
    the search, or a card that omitted it). JobSpy already owns the headers
    and anti-blocking session; reusing `_fetch_details` for the few survivors
    is cheaper and more reliable than re-scraping the search.

    A rate-limit or blocked/authwall page raises `DescriptionRateLimited` so
    the backfill stops instead of hammering the same wall. Other failures are
    best-effort and return None. Callers cap the number of fetches.
    """
    match = _LINKEDIN_JOB_ID_RE.search(url or "")
    if not match:
        return None
    try:
        from jobspy.linkedin import LinkedIn
        from jobspy.linkedin.constant import headers
        from jobspy.model import DescriptionFormat, ScraperInput, Site
        from jobspy.util import RequestsRotating, create_session
    except ImportError:  # pragma: no cover — jobspy is a hard dependency
        return None
    job_id = match.group(1)
    try:
        scraper = LinkedIn()
        scraper.scraper_input = ScraperInput(
            site_name=[Site.LINKEDIN],
            fetch_description=True,
            description_format=DescriptionFormat.PLAIN,
            distance=50,
            offset=0,
            results_wanted=1,
            hours_old=None,
            verbose=0,
        )
        proxy_list = [proxies] if isinstance(proxies, str) else proxies
        scraper.session = create_session(
            RequestsRotating(proxy_list, clear_cookies=True),
            scraper.scraper_input,
            headers,
        )
        details = scraper._fetch_details(job_id)
    except Exception as e:
        message = str(e)
        if _RATE_LIMIT_RE.search(message):
            raise DescriptionRateLimited(message) from e
        if _BLOCKED_RE.search(message):
            raise DescriptionBlocked(message) from e
        logger.warning("description backfill %s failed: %s", job_id, e)
        return None
    # JobSpy 1.5.0 records an unreadable page in scraper.warnings instead of
    # raising. 429/rate-limit means stop the batch; 403/authwall is often
    # per-posting and should not starve every job behind it (backfill applies
    # a consecutive-block circuit breaker instead).
    warnings = [str(m) for m in getattr(scraper, "warnings", [])]
    if any(_RATE_LIMIT_RE.search(m) for m in warnings):
        raise DescriptionRateLimited("; ".join(warnings)[:300])
    if any(_BLOCKED_RE.search(m) for m in warnings):
        raise DescriptionBlocked("; ".join(warnings)[:300])
    description = details.get("description")
    if not description:
        return None
    text = str(description).strip()
    return text or None


def backfill_missing_descriptions(
    jobs: list[dict],
    *,
    max_jobs: int = 5,
    min_chars: int = 50,
    runlog=None,
    proxies: list[str] | str | None = None,
) -> int:
    """Fill in empty/short descriptions for at most `max_jobs` jobs.

    The cap is on requests, not successes: a few dead 404s must not stop the
    repair before a live posting later in the queue. Returns the number
    filled; the job dicts are mutated in place.
    """
    filled = 0
    attempted = 0
    blocked_streak = 0
    rate_streak = 0
    failure_streak = 0
    for job in jobs:
        if len(job.get("description") or "") >= min_chars:
            continue
        if attempted >= max_jobs:
            break
        attempted += 1
        url = job.get("url") or ""
        # Respect a cooldown the search just tripped. Page reads hit the same
        # LinkedIn limit as the search, so firing immediately walks straight
        # back into the 429 that stopped the scrape.
        _COOLDOWN.wait()
        try:
            if proxies is not None:
                description = fetch_linkedin_description(url, proxies=proxies)
            else:
                description = fetch_linkedin_description(url)
        except DescriptionRateLimited as e:
            # Individual job pages intermittently 429 even when neighbours
            # load; skip them, but stop if the limit looks sustained.
            rate_streak += 1
            failure_streak += 1
            blocked_streak = 0
            logger.warning(
                "description page rate-limited (%d consecutive, %d total): %s",
                rate_streak,
                failure_streak,
                e,
            )
            if (
                rate_streak >= MAX_CONSECUTIVE_RATE_LIMITED_PAGES
                or failure_streak >= MAX_CONSECUTIVE_PAGE_BLOCKS
            ):
                logger.warning(
                    "description backfill stopping after %d failed page(s)",
                    failure_streak,
                )
                break
            _sleep(random.uniform(0.5, 1.0))
            continue
        except DescriptionBlocked as e:
            blocked_streak += 1
            failure_streak += 1
            rate_streak = 0
            logger.warning(
                "description page blocked (%d consecutive, %d total): %s",
                blocked_streak,
                failure_streak,
                e,
            )
            if (
                blocked_streak >= MAX_CONSECUTIVE_PAGE_BLOCKS
                or failure_streak >= MAX_CONSECUTIVE_PAGE_BLOCKS
            ):
                logger.warning(
                    "description backfill stopping after %d failed page(s)",
                    failure_streak,
                )
                break
            _sleep(random.uniform(0.5, 1.0))
            continue
        if description and len(description.strip()) >= 20:
            blocked_streak = 0
            rate_streak = 0
            failure_streak = 0
            job["description"] = description
            filled += 1
            if runlog:
                runlog.event(
                    "scrape.description.backfill",
                    stage="scrape",
                    job_id=job.get("id"),
                    chars=len(description),
                )
            # One request/second-ish; this is a repair path, not a scraper.
            _sleep(random.uniform(1.0, 2.0))
        else:
            blocked_streak = 0
            rate_streak = 0
            failure_streak = 0
    return filled


def filter_location(jobs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Filter jobs by location. Reject Guangdong (appears in HK searches)."""
    passed, rejected = [], []
    for j in jobs:
        loc = j.get('location') or ''
        if 'Guangdong' in loc:
            rejected.append(j)
        else:
            passed.append(j)
    return passed, rejected
