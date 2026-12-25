"""Telegram notifications for matched jobs."""
import datetime
import json
import logging
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from src.http_retry import _request_with_retry

logger = logging.getLogger(__name__)


def _escape_html(text: str) -> str:
    """Escape HTML special characters for Telegram parse_mode=HTML."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load_telegram_creds() -> tuple[str, str]:
    """Read bot token and chat ID from environment variables.

    CLI entry point calls load_dotenv() before importing this module,
    so .env values are already in os.environ.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CRON_CHANNEL", "")
    if not token or not chat_id:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN and TELEGRAM_CRON_CHANNEL must be set in env/.env"
        )
    return token, chat_id


_BOARD_METADATA_LABELS = (
    r"Location|Job ID|Date Posted|Company Name|"
    r"Profession \(Job Category\)|Job Schedule|Work Arrangement"
)


def _strip_board_metadata(text: str) -> str:
    """Drop LinkedIn's leading `Location:/Job ID:/...` block.

    The raw description often opens with board metadata before a marker such
    as "About Us". The title line already carries the location; repeating it
    in the body is noise. Only strip when a real content marker follows, so a
    short description is never eaten.
    """
    if not re.match(rf"^(?:{_BOARD_METADATA_LABELS})\s*:", text, re.IGNORECASE):
        return text
    marker = re.search(
        r"(About Us|About the Company|Job Description|The Role|Responsibilities)",
        text,
        re.IGNORECASE,
    )
    if marker is None:
        return text
    return text[marker.start():]


_SENTENCE_PATTERN = re.compile(
    r'(.*?[.!?。！？]+[)"\'”’]*)(?:\s+|$)', re.S
)
_TRAILING_ELLIPSIS = re.compile(r"(?:\.{2,}|…+)\s*$")


def _ends_sentence(text: str) -> bool:
    return bool(re.search(r'[.!?。！？]["\'”’)]*$', text.strip()))


def _hard_cap_sentence(sentence: str, target: int, max_chars: int) -> str:
    """Fit one sentence into ``max_chars`` and end it with punctuation.

    Prefers a clause boundary, then a word boundary; if the text is one giant
    token it truncates to the hard cap. Never adds an ellipsis.
    """
    if max_chars <= 0 or not sentence:
        return ""
    if len(sentence) <= max_chars and _ends_sentence(sentence):
        return sentence
    # Reserve one character for the closing period.
    budget = max_chars - 1 if max_chars > 1 else max_chars
    if len(sentence) <= budget:
        cut = sentence
    else:
        cut = sentence[:budget]
        boundary = max(cut.rfind(", "), cut.rfind("; "), cut.rfind(" - "))
        if boundary >= int(target * 0.6) and boundary > 0:
            cut = cut[:boundary]
        else:
            head, sep, _ = cut.rpartition(" ")
            if sep and head.strip():
                cut = head
        cut = cut.rstrip(" ,;:-\t\n")
        if not cut:
            cut = sentence[:budget]
    if not _ends_sentence(cut):
        cut = cut.rstrip() + "."
    if len(cut) > max_chars:
        cut = cut[:max_chars]
        if len(cut) > 1 and not _ends_sentence(cut):
            cut = cut[:max_chars - 1] + "."
    return cut


def trim_to_sentences(text: str, target: int = 500, max_chars: int = 600) -> str:
    """Return whole sentences, aiming for `target` and never exceeding `max_chars`.

    The final character is always sentence punctuation. No ellipsis is added:
    a truncated fragment is worse than a slightly shorter body. Whole sentences
    are preferred; if even the first sentence is over the hard cap (or the
    source has no sentence punctuation), it is cut at a clause/word boundary
    and closed with a period as a last resort.
    """
    text = re.sub(r'\s+', ' ', (text or '').strip())
    text = _TRAILING_ELLIPSIS.sub('', text).strip()
    if not text or max_chars <= 0:
        return ""

    sentences = [
        match.group(1).strip()
        for match in _SENTENCE_PATTERN.finditer(text)
        if match.group(1).strip()
    ]
    remainder = _SENTENCE_PATTERN.sub('', text).strip()
    if remainder:
        # Keep a remainder only if it is itself a complete sentence.
        if _ends_sentence(remainder):
            sentences.append(remainder)

    if not sentences:
        return _hard_cap_sentence(text, target, max_chars)

    result = ""
    for sentence in sentences:
        candidate = f"{result} {sentence}".strip()
        if len(candidate) <= max_chars:
            result = candidate
        else:
            break
    if result:
        return (
            result
            if _ends_sentence(result)
            else _hard_cap_sentence(result, target, max_chars)
        )
    # Even the first sentence exceeds the hard cap.
    return _hard_cap_sentence(sentences[0], target, max_chars)


def clean_desc(text: str, limit: int = 6000) -> str:
    """Strip markdown/HTML and board metadata; keep the text for trimming.

    This no longer appends an ellipsis. `trim_to_sentences` owns the final
    length and always cuts on a sentence boundary. The double-pass with
    `_escape_html` is intentional: the LLM summary may contain literal '<',
    '>', or '&' after the raw description has been stripped.
    """
    if not text:
        return ""
    text = re.sub(r'\*{1,3}', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = text.replace('\\n', ' ').replace('\\r', '').replace('\\t', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    text = _strip_board_metadata(text)
    if len(text) > limit:
        text = text[:limit].rsplit(' ', 1)[0]
    return text


def _formatted_body(job: dict) -> str:
    """The unescaped text a job message will carry; ``""`` when there is none.

    This is the single definition of "does this job have a body?". The
    notifier uses it to hold a job instead of sending the fallback line, so
    the gate and the message can never disagree.
    """
    summary = str(job.get('summary') or '').strip()
    if len(summary) >= 80 and _ends_sentence(summary):
        return trim_to_sentences(summary, target=500, max_chars=600)
    # A truncated or unpunctuated summary is not usable; the raw
    # description, trimmed to complete sentences, is better.
    return trim_to_sentences(
        clean_desc(job.get('description', '')), target=500, max_chars=600
    )


def has_usable_body(job: dict) -> bool:
    """True when the message would show real text, not the fallback line."""
    return bool(_formatted_body(job).strip())


def format_job_message(job: dict) -> str:
    """Build a single job's Telegram message.

    Layout: company, title, the 3–5 sentence summary (or the cleaned
    description when enrichment did not run), then the URL. Location is
    deliberately omitted: the title line is just the role, and the posting
    URL carries the location for anyone who needs it.

    A job with neither summary nor description gets an explicit fallback line
    instead of a blank gap. New notifications are held back by the pipeline
    until a body exists; this line is the last-resort backstop for a posting
    that stays unreadable past the deferral cap.
    """
    company = _escape_html(str(job.get('company', 'Unknown')))
    title = _escape_html(str(job.get('title', 'Unknown')))
    body = _formatted_body(job)
    desc = (
        _escape_html(body)
        if body
        else "<i>No description was supplied by the board — open the posting.</i>"
    )
    url = _escape_html(str(job.get('url') or ''))

    lines = [f"<b>{company}</b>", title, "", desc, "", url, ""]
    return "\n".join(lines)


def split_into_batches(messages: list[str], limit: int = 4000) -> list[str]:
    """Split messages into batches under limit."""
    batches = []
    current = ""
    for msg in messages:
        if len(msg) > limit:
            cutoff = msg[:limit].rfind('. ')
            if cutoff < int(limit * 0.85):
                cutoff = msg[:limit].rfind(' ')
            if cutoff < 100:
                cutoff = limit
            batches.append(msg[:cutoff].rstrip() + "...")
            batches.append("[cont.] " + msg[cutoff:].lstrip())
        elif len(current) + len(msg) + 1 > limit:
            batches.append(current.rstrip())
            current = msg + "\n"
        else:
            current += msg + "\n"
    if current.strip():
        batches.append(current.strip())
    return batches


def send_message(
    text: str,
    *,
    runlog=None,
    event: str | None = None,
) -> bool:
    """Send one HTML message to the configured chat. Never raises.

    Returns False when credentials are missing or the send fails, so a broken
    notification path can never take down a run.
    """
    try:
        token, chat_id = load_telegram_creds()
    except (RuntimeError, ValueError) as e:
        logger.warning("Telegram: cannot send message — %s", e)
        return False

    data = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode()
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=data, method="POST",
        )
        _request_with_retry(req, timeout=15, logger=logger)
        ok = True
    except Exception as e:  # noqa: BLE001 — alerting must never break a run
        logger.warning("Telegram: message send failed: %s", e)
        ok = False
    if runlog is not None and event:
        runlog.event(
            event,
            stage="notify",
            status="success" if ok else "error",
            message_length=len(text),
        )
    return ok


def send_alert(text: str) -> bool:
    """Send one operational alert message to the configured chat.

    Used by `observability.maybe_send_failure_alert`. Returns False (never
    raises) when credentials are missing or the send fails, so a broken
    alert path can never take down a run.
    """
    return send_message(text)


def notify_telegram(enriched_jobs: list[dict], runlog=None) -> bool:
    """Send enriched jobs to Telegram. Returns True on success."""
    try:
        token, chat_id = load_telegram_creds()
    except (RuntimeError, ValueError) as e:
        logger.warning("Telegram: cannot send notifications — %s", e)
        return False
    if not token or not chat_id:
        logger.warning("Telegram: missing credentials")
        return False

    if not enriched_jobs:
        return True

    msgs = [format_job_message(j) for j in enriched_jobs]
    batches = split_into_batches(msgs)

    for i, batch in enumerate(batches):
        msg = batch
        if len(batches) > 1:
            msg += f"\n(Part {i+1}/{len(batches)})"

        data = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": msg,
            "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        }).encode()

        batch_t0 = time.monotonic()
        try:
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data=data, method="POST"
            )
            _request_with_retry(req, timeout=15, logger=logger)
            if runlog:
                runlog.event("notify.batch", stage="notify",
                             batch_index=i, batch_size=len(batch.split('\n')),
                             duration_ms=int((time.monotonic() - batch_t0) * 1000),
                             parse_mode="HTML", status="success")
        except urllib.request.HTTPError as e:
            logger.error("Telegram error: %s (HTTP %d)", type(e).__name__, e.code)
            if runlog:
                runlog.event("notify.batch", stage="notify",
                             batch_index=i, duration_ms=int((time.monotonic() - batch_t0) * 1000),
                             status="error", error=str(e))
            return False
        except Exception as e:  # noqa: BLE001 — a Telegram failure must not abort the pipeline
            logger.error("Telegram error: %s", type(e).__name__)
            if runlog:
                runlog.event("notify.batch", stage="notify",
                             batch_index=i, duration_ms=int((time.monotonic() - batch_t0) * 1000),
                             status="error", error=str(e))
            return False

    return True


# --- Daily UNKNOWN_CODE digest --------------------------------------------

# Path to state file that tracks when we last sent the digest.
# Lives next to the DB (data/) so it's gitignored and per-install.
_UNKNOWN_DIGEST_STATE_PATH = Path(__file__).parent.parent / "data" / ".last_unknowns_digest.json"


def _load_unknown_digest_state() -> dict | None:
    """Read last-sent timestamp. Returns None if no state file."""
    if not _UNKNOWN_DIGEST_STATE_PATH.exists():
        return None
    try:
        return json.loads(_UNKNOWN_DIGEST_STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically via a same-directory temp file + os.replace.

    A crash mid-write must never leave truncated JSON behind: the loaders
    treat corrupt state as empty, which would re-send an entire digest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _save_unknown_digest_state(sent_at: str, count: int) -> None:
    """Persist last-sent timestamp + count so we can show 'since last digest'."""
    _atomic_write_json(
        _UNKNOWN_DIGEST_STATE_PATH,
        {"last_sent": sent_at, "count": count},
    )


def _already_sent_today(state: dict | None) -> bool:
    """True if a digest was already sent on the current local date."""
    if not state or "last_sent" not in state:
        return False
    try:
        last = datetime.datetime.fromisoformat(state["last_sent"])
    except (ValueError, TypeError):
        return False
    today = datetime.date.today()
    return last.date() == today


def format_unknown_digest(jobs: list[dict]) -> str:
    """Format the UNKNOWN jobs digest message body (HTML).

    Keeps each line short and unambiguous: company + title + location +
    scraped_at date. No URLs (the digest is for triage, not click-through).
    """
    if not jobs:
        return ""

    lines = [f"<b>{len(jobs)} UNKNOWN jobs</b> (could not classify GICS)\n"]
    for j in jobs[:50]:  # cap at 50 to stay under Telegram's 4096 char limit
        company = _escape_html(str(j.get("company") or "Unknown"))
        title = _escape_html(str(j.get("title") or "Unknown"))
        location = _escape_html(str(j.get("location") or ""))
        scraped_at = _escape_html(str(j.get("scraped_at") or "")[:10] or "?")
        loc_part = f" — {location}" if location else ""
        lines.append(f"• <code>{company}</code> — {title}{loc_part} ({scraped_at})")
    if len(jobs) > 50:
        lines.append(f"\n…and {len(jobs) - 50} more (truncated)")
    lines.append("\n<i>Manual review: jobs with gics_code=0 in DB. "
                 "Classify or reject via the web UI.</i>")
    return "\n".join(lines)


def notify_unknowns_digest(unknown_jobs: list[dict], *, force: bool = False) -> bool:
    """Send a daily digest of UNKNOWN_CODE jobs. Bypassed if already sent today.

    Args:
        unknown_jobs: jobs with gics_code == 0 from the latest run.
        force: if True, send even if already sent today (manual override).

    Returns True on success or skipped (already-sent today). False on error.
    """
    if not unknown_jobs:
        return True

    try:
        token, chat_id = load_telegram_creds()
    except (RuntimeError, ValueError) as e:
        logger.warning("Telegram (unknown digest): cannot send — %s", e)
        return False
    if not token or not chat_id:
        logger.warning("Telegram (unknown digest): missing credentials")
        return False

    state = _load_unknown_digest_state()
    if not force and state is not None and _already_sent_today(state):
        logger.info(
            f"Telegram unknown digest: already sent today "
            f"({state.get('count', '?')} jobs in last digest), skipping "
            f"({len(unknown_jobs)} new this run)"
        )
        return True

    msg = format_unknown_digest(unknown_jobs)
    data = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": msg,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode()

    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=data, method="POST",
        )
        _request_with_retry(req, timeout=15, logger=logger)
    except urllib.request.HTTPError as e:
        logger.error("Telegram unknown digest error: %s (HTTP %d)", type(e).__name__, e.code)
        return False
    except Exception as e:  # noqa: BLE001 — a digest failure must not abort the run
        logger.error("Telegram unknown digest error: %s", type(e).__name__)
        return False

    _save_unknown_digest_state(
        datetime.datetime.now().isoformat(timespec="seconds"),
        len(unknown_jobs),
    )
    logger.info(f"Telegram unknown digest: sent {len(unknown_jobs)} jobs")
    return True


# --- Review digest: jobs the classifier could not decide ------------------
#
# These are the 'maybe' outcomes: the role may be finance-relevant, but the
# level or the role type could not be determined. Previously they were
# re-classified every two hours for seven days and then abandoned without ever
# being shown. This digest surfaces each one exactly once.

_REVIEW_DIGEST_STATE_PATH = Path(__file__).parent.parent / "data" / ".last_review_digest.json"
_REVIEW_DIGEST_TTL_DAYS = 30
_REVIEW_DIGEST_MAX_JOBS = 50


def _load_review_digest_state() -> dict[str, str]:
    """Return {job_id: ISO date first surfaced}. Corrupt state means empty."""
    if not _REVIEW_DIGEST_STATE_PATH.exists():
        return {}
    try:
        raw = json.loads(_REVIEW_DIGEST_STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(raw, dict):
        return {}
    seen = raw.get("seen", raw)
    if not isinstance(seen, dict):
        return {}
    return {str(k): str(v) for k, v in seen.items()}


def _save_review_digest_state(seen: dict[str, str]) -> None:
    _atomic_write_json(_REVIEW_DIGEST_STATE_PATH, {"seen": seen})


def _prune_review_digest_state(seen: dict[str, str]) -> dict[str, str]:
    cutoff = (
        datetime.date.today()
        - datetime.timedelta(days=_REVIEW_DIGEST_TTL_DAYS)
    ).isoformat()
    return {jid: day for jid, day in seen.items() if day >= cutoff}


def _format_review_block(job: dict) -> str:
    """One self-contained HTML block, so batching can never split a tag.

    A review job should look like a normal notification (company, title,
    description/summary, URL), not a one-line bullet. Location is omitted
    from the header by `format_job_message`.
    """
    return format_job_message(job).strip()


def format_review_digest(jobs: list[dict]) -> str:
    """Format the once-only undecided batch as ordinary job blocks.

    There is deliberately no caveat header: an undecided job should read like
    any other notification. The batch is still sent once per job via the
    state file in `notify_review_digest`.
    """
    if not jobs:
        return ""
    blocks = [_format_review_block(job) for job in jobs]
    return "\n\n".join(blocks)


def _batch_review_blocks(blocks: list[str], limit: int = 3800) -> list[str]:
    """Group whole HTML blocks; never split a block or a tag.

    `split_into_batches` cuts long text at a space, which turned a 68-job
    digest into an unclosed `<b>` and Telegram answered 400 Bad Request.
    """
    batches: list[str] = []
    current = ""
    for block in blocks:
        if len(current) + len(block) + 2 > limit and current:
            batches.append(current)
            current = ""
        current = (current + "\n\n" if current else "") + block
    if current:
        batches.append(current)
    return batches


def notify_review_digest(jobs: list[dict], *, runlog=None) -> bool:
    """Send each undecided job at most once. Returns True when nothing failed.

    The state file is keyed by job id, so a job is never repeated even across
    daemon restarts. Jobs without an id are ignored (they cannot be tracked).
    A send failure does not mark anything as seen, so the next run retries.
    """
    if not jobs:
        return True

    raw_seen = _load_review_digest_state()
    seen = _prune_review_digest_state(raw_seen)
    if len(seen) != len(raw_seen):
        # Persist the prune even if there is nothing new to send, so expired
        # entries do not linger in the state file forever.
        try:
            _save_review_digest_state(seen)
        except OSError as e:
            logger.warning("Telegram review digest: could not save state: %s", e)
    unseen = [
        job for job in jobs
        if job.get("id") and job["id"] not in seen
    ][:_REVIEW_DIGEST_MAX_JOBS]
    if not unseen:
        return True

    batches = _batch_review_blocks(
        [_format_review_block(job) for job in unseen]
    )
    for batch in batches:
        if not send_message(batch, runlog=runlog, event="notify.review"):
            return False

    today = datetime.date.today().isoformat()
    for job in unseen:
        seen[str(job["id"])] = today
    _save_review_digest_state(seen)
    logger.info("Telegram review digest: sent %d job(s)", len(unseen))
    return True
