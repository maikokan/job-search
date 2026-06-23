"""Role-relevance gate for all jobs.

DEPRECATED — scheduled for deletion in v2 (Wave 6, when `replay` replaces
`scripts/backfill_gics.py` and `Pipeline._backfill_*`). The classifier in
`src/gics.py` now uses a combined prompt that returns both GICS code and
role-relevance in a single LLM call. The function `check_role_relevance` here
is kept ONLY for the WIP backfill paths
(`Pipeline._backfill_orphans` and `_backfill_consulting_gate`) which
re-validate existing rows in the DB. New code should rely on the
`_role_relevant` field set by `classify_gics_batch`.

Template syntax: ${title}, ${company}, ${description} (string.Template).
JSON in the prompt is safe because $-substitution only triggers on ${name}.
"""
import json
import logging
import re
from string import Template

from src.gics import llm_call

logger = logging.getLogger(__name__)

# Kept for backward compatibility — legacy callers may import this.
CONSULTING_GICS = 20202020


# Role-relevance prompt. Single source of truth.
#
# Finance roles include: IB, private equity, asset management, wealth management,
# real estate (acquisitions/asset mgmt), risk/compliance, M&A, restructuring,
# valuation, FP&A, investor relations, audit, treasury, actuarial, insurance,
# financial planning, corporate finance, capital markets, trading, quantitative
# finance.
#
# Non-finance roles include: marketing, content creation, graphic design, video
# production, HR, engineering, QA, data science (non-finance), customer support,
# sales (non-finance), admin, office management.
ROLE_RELEVANCE_PROMPT = (
    "Job title: ${title}\n"
    "Company: ${company}\n"
    "Description: ${description}\n\n"
    "Is this ROLE (not the company) relevant to finance careers? Finance includes:\n"
    "IB, private equity, asset management, wealth management, real estate,\n"
    "risk/compliance, M&A, restructuring, valuation, FP&A, investor relations,\n"
    "audit, treasury, actuarial, insurance, financial planning, corporate finance,\n"
    "capital markets, trading, quantitative finance.\n\n"
    'Reply ONLY with: {"relevant": true} or {"relevant": false}'
)


def _llm_config(ai_config: dict) -> tuple:
    model = ai_config.get('model', '')
    api_key = ai_config.get('api_key', '')
    endpoint = ai_config.get('endpoint', 'http://localhost:20128/v1/chat/completions')
    return model, api_key, endpoint


def check_role_relevance(job: dict, ai_config: dict | None = None) -> bool:
    """Return True if a job's ROLE is relevant to finance careers.

    Uses ROLE_RELEVANCE_PROMPT. Supports ${title}, ${company}, ${description}
    placeholders.

    Fail-open: if the LLM is unparseable, return True (the GICS gate already
    passed). Repeated failures show up in telemetry.

    Args:
        job: dict with title, company, description, gics_code
        ai_config: dict with model, api_key, endpoint

    Returns:
        True if the role is relevant; False if it should be rejected.
    """
    if ai_config is None:
        ai_config = {}

    model, api_key, endpoint = _llm_config(ai_config)

    title = job.get('title') or ''
    company = job.get('company') or ''
    description = (job.get('description') or '')[:1500]

    prompt = Template(ROLE_RELEVANCE_PROMPT).safe_substitute(
        title=title,
        company=company,
        description=description,
    )

    response = llm_call(
        'You are a job classifier.',
        prompt,
        model,
        api_key,
        endpoint,
        max_tokens=100,
        retries=2,
    )

    # Parse response — look for JSON {"relevant": true/false}
    response_lower = response.lower().strip()
    try:
        # Try JSON parse
        json_match = re.search(r'\{[^}]*"relevant"[^}]*\}', response, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
            relevant = parsed.get('relevant')
            if isinstance(relevant, bool):
                if not relevant:
                    logger.info(
                        f"Role-relevance: REJECTED — {company}: {title}"
                    )
                return relevant

        # Fallback: check for true/false keywords
        if '"relevant": true' in response_lower or '"relevant":true' in response_lower:
            return True
        if '"relevant": false' in response_lower or '"relevant":false' in response_lower:
            logger.info(
                f"Role-relevance: REJECTED — {company}: {title}"
            )
            return False

        # Another fallback: check for bare yes/no
        if response_lower.startswith('"relevant": true') or response_lower == '{"relevant": true}':
            return True
        if response_lower.startswith('"relevant": false') or response_lower == '{"relevant": false}':
            logger.info(f"Role-relevance: REJECTED — {company}: {title}")
            return False

    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        pass

    # Fail-open: unparseable response → keep the job
    logger.warning(
        f"Role-relevance: unparseable response for {company}: {title}, "
        f"keeping job (fail-open). Response: {response[:200]}"
    )
    return True


# Backward-compatible alias — old callers used check_consulting_role_relevance.
def check_consulting_role_relevance(
    job: dict,
    ai_config: dict | None = None,
) -> bool:
    """Backward-compatible wrapper. Delegates to check_role_relevance."""
    return check_role_relevance(job, ai_config)
