"""AI enrichment for jobs — summary, fit score."""
import datetime
import json
import logging
import math
import re
import time

from src.gics import LLMUnreachableError, llm_call

logger = logging.getLogger(__name__)


def enrich_batch(jobs: list[dict], ai_config: dict, runlog=None, tracker=None) -> None:
    """Enrich all matched jobs in batches. Modifies jobs in-place."""
    if not jobs:
        return

    eligible = []
    for j in jobs:
        desc = j.get('description') or ''
        if desc and len(desc) >= 50:
            eligible.append(j)
        else:
            # Too little to summarize. Leave summary/fit_score as None
            # and DON'T set enriched_at — that field means "we got a
            # real result", and skipping a description isn't a result.
            j['summary'] = None
            j['fit_score'] = None

    if not eligible:
        return

    try:
        batch_size = int(ai_config.get('enrich_batch_size', 5) or 5)
    except (TypeError, ValueError):
        batch_size = 5
    batch_size = max(1, min(50, batch_size))

    model = ai_config.get('model', '')
    # Never fall back to the local proxy here: a direct OpenRouter request
    # carries the attribution headers, while a proxy may drop them. The
    # pipeline always supplies ai.endpoint; a missing value is a config bug.
    endpoint = ai_config.get('endpoint') or ''
    if not endpoint:
        logger.error("enrich: ai.endpoint is empty; skipping enrichment")
        return

    results: dict[int, dict] = {}
    for batch_start in range(0, len(eligible), batch_size):
        batch_t0 = time.monotonic()
        batch_eligible = eligible[batch_start:batch_start + batch_size]
        batch_results = _enrich_one_batch(
            batch_eligible, ai_config, runlog=runlog, tracker=tracker
        )

        # One bad/partial batch response should not lose the other jobs:
        # retry every missing item as an individual one-job call. A single
        # job already gets its own parse retry inside _enrich_one_batch.
        missing_offsets = [
            offset for offset in range(len(batch_eligible))
            if offset not in batch_results
        ]
        if missing_offsets and len(batch_eligible) > 1:
            logger.warning(
                "Enrich batch starting at %d missing %d/%d result(s); "
                "retrying those one job at a time",
                batch_start,
                len(missing_offsets),
                len(batch_eligible),
            )
            for offset in missing_offsets:
                one = _enrich_one_batch(
                    [batch_eligible[offset]],
                    ai_config,
                    runlog=runlog,
                    tracker=tracker,
                )
                if one:
                    batch_results[offset] = one[0]

        for offset, item in batch_results.items():
            results[batch_start + offset] = item

        if runlog:
            runlog.event("enrich.batch", stage="enrich",
                         batch_index=batch_start // batch_size,
                         batch_size=len(batch_eligible),
                         jobs_enriched=len(batch_results),
                         duration_ms=int((time.monotonic() - batch_t0) * 1000),
                         model=model)

    enriched_at = datetime.datetime.now().isoformat()
    for i, j in enumerate(eligible):
        if i in results:
            j['summary'] = results[i].get('summary')
            j['fit_score'] = _coerce_fit(results[i].get('fit'))
            j['enriched_at'] = enriched_at
        else:
            # LLM didn't return a valid result — leave summary/fit_score as
            # None and DO NOT set enriched_at so a later run retries.
            j['summary'] = None
            j['fit_score'] = None


def _coerce_fit(value: object) -> float | None:
    """Coerce a model-returned fit score to a finite 0..10 float.

    A model occasionally answers "high"/"N/A"/a list instead of a number.
    That must not crash the whole enrichment stage; treat it as unknown
    (None) so the job keeps its summary instead of aborting the stage.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return max(0.0, min(10.0, score))


def _clean_summary(value: object) -> str | None:
    """Accept only a complete, substantive summary.

    A truncated summary (ending in an ellipsis) is dropped; the caller falls
    back to the raw description, which is sentence-trimmed at send time.
    """
    if not isinstance(value, str):
        return None
    text = re.sub(r"\s+", " ", value).strip()
    if re.search(r"(?:\.{2,}|…+)\s*$", text):
        # A truncated model answer is not a summary; use the raw fallback.
        return None
    if re.search(
        r"^(?:the\s+)?(?:second|another|third)\b|"
        r"\b(?:same desk|other posting|previous posting|the other job)\b",
        text,
        re.IGNORECASE,
    ):
        # The enrich call batches five jobs; the model sometimes writes a
        # comparison ("Second CICC ... posting on the same desk") instead of
        # a standalone description. Drop it and use the raw fallback.
        return None
    if len(text) < 80:
        return None
    if not re.search(r'[.!?。！？]["\'”’)]*$', text):
        # Models occasionally forget the final stop. A summary that ends
        # with a word is still usable; add the punctuation.
        text += "."
    return text


def _parse_enrich_items(raw: str) -> list[dict]:
    """Parse an enrichment response into a list of objects, tolerantly."""
    if not raw:
        return []
    candidates = [raw.strip()]
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        candidates.append("\n".join(lines).strip())
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            parsed = [parsed]
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except (json.JSONDecodeError, TypeError):
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


def _enrich_one_batch(
    batch: list[dict],
    ai_config: dict,
    *,
    runlog=None,
    tracker=None,
) -> dict[int, dict]:
    """Enrich one batch, with one parse retry. Returns index -> result."""
    model = ai_config.get('model', '')
    api_key = ai_config.get('api_key', '')
    endpoint = ai_config.get('endpoint') or ''
    if not endpoint:
        return {}

    items = []
    for i, job in enumerate(batch):
        title = job.get('title') or ''
        company = job.get('company') or ''
        # No input-length cap: the model has a 1M-token context. Send the
        # full posting so the summary sees the complete duties/requirements.
        desc = job.get('description') or ''
        items.append(f"[{i}] {company} | {title}\n{desc}")
    numbered = "\n---\n".join(items)

    # Keep this wording. A stricter variant that demanded 450-550 characters
    # and forbidden punctuation made the model return empty content on every
    # attempt (measured on the Wells Fargo 5.5k description). The formatter
    # enforces the length and sentence boundary after the fact.
    prompt = (
        "For each job below, provide:\n"
        "1) A 3-5 sentence summary: day-to-day duties, key qualifications, "
        "team/reporting context, conditions\n"
        "2) A fit score (0-10) for this candidate\n\n"
        "Candidate background is configured in profile — evaluate fit based "
        "on general career progression.\n\n"
        f"Jobs to evaluate:\n{numbered}\n\n"
        'Reply with a JSON array:\n'
        '[{"index": 0, "summary": "...", "fit": 7}, ...]\n'
        "Summaries should be 300-500 chars. Specific and factual, no fluff."
    )

    base_max_tokens = min(8000, max(1200, len(batch) * 600))
    for attempt in range(2):
        try:
            response = llm_call(
                "You are a career advisor. Summarize each job and score its "
                "fit for the candidate. Reply with ONLY a JSON array.",
                prompt,
                model,
                api_key,
                endpoint,
                # 300 tokens per job was too low; the model spent the budget
                # before writing. 1200 floor, 600 per job; the second attempt
                # doubles it because an empty answer usually means the model
                # spent everything thinking.
                max_tokens=(
                    base_max_tokens
                    if attempt == 0
                    else min(8000, base_max_tokens * 2)
                ),
                retries=1,
                timeout=300.0,
                runlog=runlog,
                cache_role="enrich",
                prompt_version="enrich-v1",
                tracker=tracker,
            )
        except LLMUnreachableError as e:
            if attempt == 0:
                logger.warning(
                    "Enrich batch returned nothing; retrying with a larger "
                    "token budget: %s",
                    e,
                )
                continue
            logger.error("LLM unreachable — enrich batch skipped")
            return {}
        except Exception as e:  # noqa: BLE001 — best-effort
            logger.warning("LLM error — enrich batch skipped: %s: %s",
                           type(e).__name__, e)
            return {}

        parsed = _parse_enrich_items(response)
        out: dict[int, dict] = {}
        for item in parsed:
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                if len(batch) == 1:
                    index = 0
                else:
                    continue
            if not 0 <= index < len(batch) or index in out:
                continue
            summary = _clean_summary(item.get("summary"))
            if summary is None:
                continue
            out[index] = {"summary": summary, "fit": item.get("fit")}
        if out:
            return out
        logger.warning(
            "Enrich response parsed no usable summary (attempt %d, %d chars)",
            attempt + 1,
            len(response),
        )
    return {}
