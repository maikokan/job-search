"""AI enrichment for jobs — summary, fit score."""
import datetime
import json
import logging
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

    batch_size = ai_config.get('enrich_batch_size', 5)

    model = ai_config.get('model', '')
    api_key = ai_config.get('api_key', '')
    endpoint = ai_config.get('endpoint', 'http://localhost:20128/v1/chat/completions')

    results = {}
    for batch_start in range(0, len(eligible), batch_size):
        batch_t0 = time.monotonic()
        batch_eligible = eligible[batch_start:batch_start + batch_size]

        # Build batch prompt
        items = []
        for i, j in enumerate(batch_eligible):
            title = j.get('title') or ''
            company = j.get('company') or ''
            desc = j.get('description') or ''
            items.append(f"[{i}] {company} | {title}\n{desc}")

        numbered = "\n---\n".join(items)

        prompt = (
            "For each job below, provide:\n"
            "1) A 3-5 sentence summary: day-to-day duties, key qualifications, team/reporting context, conditions\n"
            "2) A fit score (0-10) for this candidate\n\n"
            "Candidate background is configured in profile — evaluate fit based on general career progression.\n\n"
            f"Jobs to evaluate:\n{numbered}\n\n"
            'Reply with a JSON array:\n'
            '[{"index": 0, "summary": "...", "fit": 7}, ...]\n'
            "Summaries should be 300-500 chars. Specific and factual, no fluff."
        )

        try:
            response = llm_call(
                "You are a career advisor. Summarize each job and score its fit for the candidate. "
                "Reply with ONLY a JSON array.",
                prompt,
                model,
                api_key,
                endpoint,
                max_tokens=min(8000, len(batch_eligible) * 300),
                retries=2,
                runlog=runlog,
                cache_role="enrich",
                prompt_version="enrich-v1",
                tracker=tracker,
            )
        except LLMUnreachableError:
            logger.error("LLM unreachable — enrich batch starting at %d skipped",
                         batch_start)
            continue
        except Exception as e:
            # Enrichment is best-effort: no LLM failure may abort the run.
            logger.warning("LLM error — enrich batch starting at %d skipped: %s: %s",
                           batch_start, type(e).__name__, e)
            continue

        # Offset indices by batch_start
        prev_len = len(results)
        try:
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                for item in parsed:
                    idx = item.get('index', -1)
                    results[batch_start + idx] = {
                        'summary': item.get('summary', ''),
                        'fit': item.get('fit'),
                    }
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            logger.warning(
                "Enrich batch starting at %d: failed to parse LLM response, "
                "%d jobs in batch will be left unenriched",
                batch_start, len(batch_eligible),
            )

        if runlog:
            runlog.event("enrich.batch", stage="enrich",
                         batch_index=batch_start // batch_size,
                         batch_size=len(batch_eligible),
                         jobs_enriched=len(results) - prev_len,
                         duration_ms=int((time.monotonic() - batch_t0) * 1000),
                         model=model)

    enriched_at = datetime.datetime.now().isoformat()
    for i, j in enumerate(eligible):
        if i in results:
            j['summary'] = results[i].get('summary', '')
            fit = results[i].get('fit')
            j['fit_score'] = max(0.0, min(10.0, float(fit))) if fit is not None else None
            j['enriched_at'] = enriched_at
        else:
            # LLM didn't return a result for this job — leave summary/fit_score
            # as None and DO NOT set enriched_at. The pipeline can re-try
            # these on a later run.
            j['summary'] = None
            j['fit_score'] = None
