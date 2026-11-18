"""Telegram notifications for matched jobs."""
import datetime
import json
import logging
import os
import re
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


def clean_desc(text: str) -> str:
    """Strip markdown/HTML, truncate.

    Note: this function strips obvious markdown and HTML syntax from the
    description, then `format_job_message` re-escapes special chars via
    `_escape_html` for Telegram's parse_mode=HTML. The double-pass is
    intentional: the LLM-generated summary may contain literal '<', '>',
    or '&' chars that need escaping for Telegram, even after markdown/HTML
    has been stripped from the raw description. Do not 'simplify' by
    removing either step.
    """
    if not text:
        return ""
    text = re.sub(r'\*{1,3}', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = text.replace('\\n', ' ').replace('\\r', '').replace('\\t', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) > 250:
        text = text[:250].rsplit(' ', 1)[0] + "..."
    return text


def format_job_message(job: dict) -> str:
    """Build a single job's Telegram message."""
    company = _escape_html(str(job.get('company', 'Unknown')))
    title = _escape_html(str(job.get('title', 'Unknown')))
    location = _escape_html(str(job.get('location', '')))
    desc = _escape_html(job.get('summary') or clean_desc(job.get('description', '')))
    url = job.get('url', '')

    lines = [f"<b>{company}</b>"]
    lines.append(f"{title} | {location}" if location else title)
    lines.extend(["", desc, "", url, ""])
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


def send_alert(text: str) -> bool:
    """Send one operational alert message to the configured chat.

    Used by `observability.maybe_send_failure_alert`. Returns False (never
    raises) when credentials are missing or the send fails, so a broken
    alert path can never take down a run.
    """
    try:
        token, chat_id = load_telegram_creds()
    except RuntimeError as e:
        logger.warning("Telegram: cannot send alert — %s", e)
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
        return True
    except Exception as e:  # noqa: BLE001 — alerting must never break a run
        logger.warning("Telegram: alert send failed: %s", e)
        return False


def notify_telegram(enriched_jobs: list[dict], runlog=None) -> bool:
    """Send enriched jobs to Telegram. Returns True on success."""
    token, chat_id = load_telegram_creds()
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
        except Exception as e:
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


def _save_unknown_digest_state(sent_at: str, count: int) -> None:
    """Persist last-sent timestamp + count so we can show 'since last digest'."""
    _UNKNOWN_DIGEST_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _UNKNOWN_DIGEST_STATE_PATH.write_text(
        json.dumps({"last_sent": sent_at, "count": count}, indent=2),
        encoding="utf-8",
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
        scraped_at = (j.get("scraped_at") or "")[:10] or "?"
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

    token, chat_id = load_telegram_creds()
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
    except Exception as e:
        logger.error("Telegram unknown digest error: %s", type(e).__name__)
        return False

    _save_unknown_digest_state(
        datetime.datetime.now().isoformat(timespec="seconds"),
        len(unknown_jobs),
    )
    logger.info(f"Telegram unknown digest: sent {len(unknown_jobs)} jobs")
    return True
