"""v2 classification orchestrator.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6

Ties together the multi-pass LLM caller, the vote aggregator, and DB
persistence into one call. Returns a list of `Decision` objects (one per
input job) so callers can drive follow-up actions (notify, reject,
surface uncertain).

This module deliberately does NOT integrate with the WIP's
`classify_gics_batch` — that's W6's job (subcommand CLI rewrite). For now
this is a clean, independently testable surface that the CLI can call.

Single responsibility: run multi-pass classification for a list of jobs,
persist verdicts + decision, update the job's classification fields,
return the aggregated decision. No scraping, no notification, no
enrichment.
"""
from __future__ import annotations

import logging

from src.classification_models import Decision, Verdict, aggregate_verdicts
from src.db import save_decision, save_verdict
from src.gics import GICS_SYSTEM_PROMPT
from src.multi_pass import (
    DEFAULT_N_PASSES,
    LLMCaller,
    PromptBuilder,
    classify_multi_pass,
)

logger = logging.getLogger(__name__)

# When a Decision has outcome='reject', the job's rejection_reason is set to
# this string. Distinct from rejection reasons set by other pipeline stages
# (e.g. 'role_not_finance_relevant' from the WIP backfill path).
_REJECTION_REASON_AGGREGATED = "aggregated_reject"


def _apply_decision_to_job(
    conn,
    job_id_str: str,
    decision: Decision,
) -> None:
    # No commit here — Pipeline.run() owns the transaction boundary.
    """Update the job row to reflect the aggregated decision.

    - outcome='notify'    → status='approved', gics_code + gics_confidence set.
    - outcome='reject'    → status='rejected', rejection_reason set.
    - outcome='uncertain' → status='unknown', gics_code/gics_confidence
                            still updated so the user can see the majority
                            signal; job stays in DB for re-classification
                            on next run.
    - outcome='escalate'  → status='unknown', same as uncertain; the caller
                            will run more passes and re-call.
    """
    if decision.outcome == "reject":
        conn.execute(
            '''
            UPDATE jobs
            SET status = 'rejected',
                rejection_reason = ?,
                gics_code = ?,
                gics_confidence = ?
            WHERE id = ?
            ''',
            (
                _REJECTION_REASON_AGGREGATED,
                decision.aggregated_gics_code,
                decision.confidence,
                job_id_str,
            ),
        )
    elif decision.outcome == "notify":
        conn.execute(
            '''
            UPDATE jobs
            SET status = 'approved',
                gics_code = ?,
                gics_confidence = ?
            WHERE id = ?
            ''',
            (
                decision.aggregated_gics_code,
                decision.confidence,
                job_id_str,
            ),
        )
    else:  # 'uncertain' or 'escalate' → status='unknown'
        conn.execute(
            '''
            UPDATE jobs
            SET status = 'unknown',
                gics_code = ?,
                gics_confidence = ?
            WHERE id = ?
            ''',
            (
                decision.aggregated_gics_code,
                decision.confidence,
                job_id_str,
            ),
        )


def classify_and_persist(
    *,
    conn,
    jobs: list[dict],
    ai_config: dict,
    prompt_version: str,
    model: str,
    prompt_builder: PromptBuilder,
    llm_caller: LLMCaller,
    n_passes: int = DEFAULT_N_PASSES,
    max_llm_calls: int = 0,
    runlog=None,
) -> list[Decision]:
    """Run multi-pass classification for a batch of jobs and persist results.

    For each job:
    1. Run N LLM passes via classify_multi_pass.
    2. Aggregate the N verdicts into a single Decision.
    3. Persist each Verdict to the verdicts table (idempotent on
       UNIQUE job_id + pass_number + prompt_version).
    4. Persist the Decision to the decisions table (idempotent on
       UNIQUE job_id + prompt_version).
    5. Update the job's classification fields / status based on the
       decision outcome.

    The caller is expected to have already stored the jobs in the DB
    (via store_job) so that save_verdict / save_decision can satisfy
    their FK constraints. Each job dict must contain an 'id' key with
    the sha256-derived job id.

    Args:
        conn: sqlite3 connection with the v2 schema applied.
        jobs: list of job dicts, each with an 'id' key.
        ai_config: LLM config dict (currently unused by the orchestrator
            itself — passed through for future per-job config logic).
        prompt_version: user-named prompt version, persisted on every
            Verdict and the Decision.
        model: model identifier, persisted on every Verdict.
        prompt_builder: callable(jobs, seed) -> user_prompt_string.
        llm_caller: callable(system, user) -> response_string.
        n_passes: number of sequential LLM passes per job (default 3).
        max_llm_calls: cap on total LLM calls across all jobs in this run.
            0 means no cap. When the budget is exhausted, remaining jobs
            are skipped (their decision row is still written as 'uncertain'
            so they surface for manual review / next-run retry).

    Returns:
        List of `Decision` objects, one per input job (in input order).
        Empty list if `jobs` is empty.
    """
    if not jobs:
        return []

    llm_calls_used = 0
    decisions: list[Decision] = []
    for job in jobs:
        job_id_str = job.get("id")
        if not job_id_str:
            logger.warning(
                f"orchestrate: job dict missing 'id' key, skipping: {job!r}"
            )
            continue

        # Budget check: if max_llm_calls is set and exhausted, mark remaining
        # jobs as uncertain so they surface for manual review / next-run retry.
        if max_llm_calls > 0 and llm_calls_used >= max_llm_calls:
            logger.info(
                f"max_llm_calls budget ({max_llm_calls}) exhausted — "
                f"skipping LLM for job {job_id_str}"
            )
            decision = Decision(
                outcome="uncertain",
                rejection_reason="max_llm_calls_budget_exhausted",
                num_passes=0,
            )
            decisions.append(decision)
            save_decision(conn, job_id_str, decision, prompt_version, model)
            _apply_decision_to_job(conn, job_id_str, decision)
            if runlog:
                runlog.event("classify.job", stage="classify",
                             job_id=job_id_str,
                             outcome="uncertain",
                             rejection_reason="max_llm_calls_budget_exhausted",
                             num_passes=0)
            continue

        # 1. Multi-pass LLM calls.
        passes_this_job = min(n_passes, max_llm_calls - llm_calls_used) if max_llm_calls > 0 else n_passes
        verdicts: list[Verdict] = classify_multi_pass(
            jobs=[job],
            prompt_builder=prompt_builder,
            llm_caller=llm_caller,
            system_prompt=GICS_SYSTEM_PROMPT,
            n_passes=passes_this_job,
            prompt_version=prompt_version,
            model=model,
        )
        llm_calls_used += passes_this_job

        # 2. Aggregate.
        decision = aggregate_verdicts(verdicts)
        decisions.append(decision)
        if runlog:
            runlog.event("classify.job", stage="classify",
                         job_id=job_id_str,
                         gics_code=decision.aggregated_gics_code,
                         gics_confidence=decision.confidence,
                         outcome=decision.outcome,
                         rejection_reason=decision.rejection_reason,
                         num_passes=decision.num_passes,
                         role_relevant=decision.aggregated_role_relevant)

        # 3. Persist each Verdict (idempotent).
        for v in verdicts:
            save_verdict(conn, job_id_str, v)

        # 4. Persist Decision (idempotent on (job_id, prompt_version)).
        save_decision(conn, job_id_str, decision, prompt_version, model)

        # 5. Update job row.
        _apply_decision_to_job(conn, job_id_str, decision)

    return decisions
