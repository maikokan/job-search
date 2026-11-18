"""Job scraping via JobSpy."""
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from jobspy import Site, scrape_jobs

logger = logging.getLogger(__name__)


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


def search_single(query: str, location: str, config: dict, runlog=None) -> list[dict]:
    """Run one JobSpy search. Returns list of job dicts."""
    scrapers = config.get('scrapers', {})
    search = config.get('search', {})
    sites = resolve_sites(scrapers.get('sites', ['linkedin']))

    logger.info(f"  '{query}' in {location} ({', '.join(s.name.lower() for s in sites)})")

    jobs: list[dict] = []

    try:
        df = scrape_jobs(
            site_name=sites,
            search_term=query,
            location=location,
            results_wanted=search.get('results_per_term', 50),
            hours_old=search.get('hours_old', 24),
            is_remote=search.get('is_remote', False),
            radius=search.get('radius', 50),
            linkedin_fetch_description=scrapers.get('linkedin_fetch_description', True),
            proxies=scrapers.get('proxies'),
            verbose=0,
        )
        if df.empty:
            return []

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
            except Exception as e:
                logger.warning(
                    f"    Skipping malformed row "
                    f"url={_safe_str(row.get('job_url'))[:80]!r} "
                    f"title={_safe_str(row.get('title'))[:80]!r}: {e}"
                )
                continue
        if runlog:
            runlog.event("scrape.term", stage="scrape",
                         term=query, location=location,
                         jobs_fetched=len(jobs),
                         sites=[s.name.lower() for s in sites],
                         linkedin_fetch_description=scrapers.get("linkedin_fetch_description", True),
                         results_per_term=search.get("results_per_term", 50),
                         hours_old=search.get("hours_old", 24))
        return jobs

    except Exception as e:
        logger.error(f"  Error: {e}")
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


def search_all(terms: list[str], locations: list[str], config: dict, runlog=None) -> list[dict]:
    """Search all terms × locations in parallel. Returns all jobs."""
    tasks = [(term, loc) for loc in locations for term in terms]
    all_jobs = []
    max_workers = config.get('scrapers', {}).get('max_workers', 8)

    # The RunLogger owns a sqlite3 connection opened on the main thread
    # (check_same_thread=True), so worker threads must not write through it.
    # ThreadSafeRunLogger queues events; flush() drains them here.
    safe_runlog = None
    if runlog is not None:
        from src.observability import ThreadSafeRunLogger
        safe_runlog = ThreadSafeRunLogger(runlog)

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(search_single, term, loc, config, safe_runlog): (term, loc)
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
                except Exception as e:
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
