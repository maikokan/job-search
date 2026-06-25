"""Telegram notifications for matched jobs."""
import datetime
import json
import logging
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)


def load_telegram_creds() -> tuple[str, str]:
    """Read bot token and chat ID from config or environment."""
    # Try reading from .env in the app directory first
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        env = {}
        for line in env_path.read_text().splitlines():
            if '=' in line and not line.strip().startswith('#'):
                k, v = line.split('=', 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        token = env.get('TELEGRAM_BOT_TOKEN', '')
        chat_id = env.get('TELEGRAM_CRON_CHANNEL', '')
        if token and chat_id:
            return token, chat_id

    # Fallback to home directory
    home_env = Path.home() / '.hermes' / '.env'
    if home_env.exists():
        env = {}
        for line in home_env.read_text().splitlines():
            if '=' in line and not line.strip().startswith('#'):
                k, v = line.split('=', 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
        return env.get('TELEGRAM_BOT_TOKEN', ''), env.get('TELEGRAM_CRON_CHANNEL', '')

    return '', ''


def clean_desc(text: str) -> str:
    """Strip markdown/HTML, truncate."""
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
    company = job.get('company', 'Unknown')
    title = job.get('title', 'Unknown')
    location = job.get('location', '')
    desc = job.get('summary') or clean_desc(job.get('description', ''))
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


def notify_telegram(enriched_jobs: list[dict]) -> bool:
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

        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    data=data, method="POST"
                )
                urllib.request.urlopen(req, timeout=15)
                break
            except urllib.request.HTTPError as e:
                if e.code == 429 and attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                    continue
                logger.error(f"Telegram error: {e}")
                return False
            except Exception as e:
                if attempt < 2:
                    time.sleep(2)
                    continue
                logger.error(f"Telegram error: {e}")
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
        company = j.get("company") or "Unknown"
        title = j.get("title") or "Unknown"
        location = j.get("location") or ""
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
    if not force and _already_sent_today(state):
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

    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data=data, method="POST",
            )
            urllib.request.urlopen(req, timeout=15)
            break
        except urllib.request.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            logger.error(f"Telegram unknown digest error: {e}")
            return False
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
                continue
            logger.error(f"Telegram unknown digest error: {e}")
            return False

    _save_unknown_digest_state(
        datetime.datetime.now().isoformat(timespec="seconds"),
        len(unknown_jobs),
    )
    logger.info(f"Telegram unknown digest: sent {len(unknown_jobs)} jobs")
    return True
