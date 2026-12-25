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
from src.gics import GICS_SYSTEM_PROMPT, LLMUnreachableError
from src.multi_pass import (
    DEFAULT_N_PASSES,
    LLMCaller,
    PromptBuilder,
    classify_multi_pass,
    classify_multi_pass_batch,
)

logger = logging.getLogger(__name__)

# When a Decision has outcome='reject', the job's rejection_reason is set to
# this string. Distinct from rejection reasons set by other pipeline stages
# (e.g. 'role_not_finance_relevant' from the WIP backfill path).
_REJECTION_REASON_AGGREGATED = "aggregated_reject"

# A primary verdict below this confidence (either the fit/role call or the
# company/GICS call) is treated as borderline: ask for two extra samples.
_LOW_CONFIDENCE_THRESHOLD = 0.65


def violation_detail(decision: Decision) -> str:
    """Human-readable rejection detail for a custom-filter rejection."""
    parts = []
    for violation in decision.violated_filters:
        text = violation.rule or f"filter #{violation.index}"
        if violation.evidence:
            text = f'{text} — "{violation.evidence}"'
        parts.append(text)
    return "; ".join(parts)[:1000]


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
        is_rule_violation = bool(decision.violated_filters)
        conn.execute(
            '''
            UPDATE jobs
            SET status = 'rejected',
                rejection_reason = ?,
                rejection_detail = ?,
                gics_code = ?,
                gics_confidence = ?
            WHERE id = ?
            ''',
            (
                "rule_violation" if is_rule_violation else _REJECTION_REASON_AGGREGATED,
                violation_detail(decision) if is_rule_violation else None,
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


def _is_contradictory(verdicts: list[Verdict]) -> bool:
    """True when a verdict says 'fit for this candidate' but 'not a finance role'.

    The prompt defines fit=yes as requiring role_relevant=true, so this
    combination means the model contradicted itself. With a single primary
    pass it is the one case where two more samples can resolve the answer.
    """
    return any(
        v.fit == "yes" and v.role_relevant is False
        for v in verdicts
    )


def _needs_escalation(verdicts: list[Verdict]) -> bool:
    """True when the primary vote is too borderline to act on alone.

    The LLM is the semantic judge: a contradiction, an abstention
    (fit=maybe/None), a missing role relevance call, or low confidence in
    either the role or GICS judgment should be re-sampled rather than taken
    as a final notify/reject.
    """
    if not verdicts:
        return True
    for v in verdicts:
        if v.fit == "yes" and v.role_relevant is False:
            return True
        if v.fit in (None, "maybe"):
            return True
        if v.role_relevant is None:
            return True
        if (
            v.fit_confidence is None
            or v.fit_confidence < _LOW_CONFIDENCE_THRESHOLD
        ):
            return True
        if (
            v.gics_confidence is None
            or v.gics_confidence < _LOW_CONFIDENCE_THRESHOLD
        ):
            return True
    return False


class LlmBudget:
    """A run-wide cap on LLM calls.

    The pipeline classifies ONE JOB PER `classify_and_persist` call, so a
    counter that lived inside that function would reset for every job and a
    cap of, say, 3 would mean "classify at most one job" rather than "spend
    at most three calls in this run". The budget object is created once per
    run and handed to every call, so the cap means what it says.
    """

    def __init__(self, limit: int = 0) -> None:
        self.limit = int(limit or 0)
        self.used = 0

    @property
    def unlimited(self) -> bool:
        return self.limit <= 0

    def remaining(self) -> int:
        return self.limit - self.used

    def spend(self, calls: int) -> None:
        self.used += max(0, calls)


def _batch_max_tokens(n_jobs: int) -> int:
    """Output budget for a batched classification call.

    The model allows ~393k completion tokens and 1M context, so the only real
    constraint is enough room for one JSON object per job. 600 tokens per job
    plus a 500 base; capped at 60k, far above any normal run's survivor count.
    """
    return min(60000, max(1200, 500 + 600 * max(1, n_jobs)))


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
    batch_size: int = 1,
    max_llm_calls: int = 0,
    budget: LlmBudget | None = None,
    runlog=None,
    stats: dict | None = None,
    filters: list[str] | None = None,
    system_prompt: str | None = None,
) -> list[Decision | None]:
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
        n_passes: number of LLM passes per job (default 3). Passes run
            concurrently; production sets this to 1 and escalates only on a
            self-contradictory verdict.
        batch_size: how many jobs share one LLM call. 1 (the default) keeps
            the historical one-job-per-call behaviour. Above 1, jobs are
            chunked and the system prompt (≈8.7k tokens) is paid once per
            chunk instead of once per job.
        max_llm_calls: cap on total LLM calls across all jobs in this run.
            0 means no cap. A job receives either all `n_passes` calls or
            none: if the remaining budget is smaller than `n_passes`, the
            job is skipped entirely (its decision row is still written as
            'uncertain' with reason 'max_llm_calls_budget_exhausted') rather
            than spending a partial vote the aggregator would treat as
            unanimous.
        budget: a `LlmBudget` shared across every call of a run. When it is
            given it wins over `max_llm_calls`, because only a shared
            counter can enforce a cap across a run that classifies one job
            per call.
        stats: optional mutable dict. On a per-job transport/empty-response
            failure it increments ``stats["llm_failed"]``. The pipeline uses
            this to log the failure count; the job itself is left untouched
            (no decision row) so the next run retries it.

    Returns:
        A list aligned with `jobs`: a Decision for every job that produced a
        usable verdict, and `None` for a job whose LLM call failed or whose
        batch response omitted its index. The caller must keep the alignment
        (the old code silently shortened the list and mispaired decisions
        with jobs after a failure).
    """
    if not jobs:
        return []

    effective_system_prompt = system_prompt or GICS_SYSTEM_PROMPT
    batch_size = max(1, int(batch_size or 1))
    if budget is None:
        # A direct caller (tests, one-off scripts) gets a budget of its own.
        budget = LlmBudget(max_llm_calls)
    decisions: list[Decision | None] = [None] * len(jobs)
    attempted = 0
    failed = 0

    def _budget_skip(index: int, job: dict) -> None:
        job_id_str = str(job["id"])
        logger.info(
            "max_llm_calls budget (%s) exhausted — skipping LLM for job %s",
            budget.limit,
            job_id_str,
        )
        decision = Decision(
            outcome="uncertain",
            rejection_reason="max_llm_calls_budget_exhausted",
            num_passes=0,
        )
        decisions[index] = decision
        save_decision(conn, job_id_str, decision, prompt_version, model)
        _apply_decision_to_job(conn, job_id_str, decision)
        if runlog:
            runlog.event("classify.job", stage="classify",
                         job_id=job_id_str,
                         outcome="uncertain",
                         rejection_reason="max_llm_calls_budget_exhausted",
                         num_passes=0)

    def _record_failure(index: int, job: dict, error: object) -> None:
        nonlocal failed
        failed += 1
        if stats is not None:
            stats["llm_failed"] = int(stats.get("llm_failed", 0)) + 1
        job_id_str = str(job.get("id"))
        logger.error("classification failed for job %s: %s", job_id_str, error)
        if runlog:
            runlog.event(
                "classify.error",
                stage="classify",
                job_id=job_id_str,
                error=str(error)[:500],
            )

    def _finish(
        index: int,
        job: dict,
        verdicts: list[Verdict],
        escalated: bool,
        *,
        escalation_required: bool = False,
        had_contradiction: bool = False,
    ) -> Decision:
        job_id_str = str(job["id"])
        if had_contradiction and escalated:
            # Escalation resolved the primary contradiction with clean
            # samples: decide from them only when at least two are clean
            # (enough to be confident), while still reporting all samples in
            # num_passes.
            clean = [
                v for v in verdicts
                if not (v.fit == "yes" and v.role_relevant is False)
            ]
            decision = aggregate_verdicts(
                clean if len(clean) >= 2 else verdicts
            )
            decision.num_passes = len(verdicts)
        else:
            decision = aggregate_verdicts(verdicts)
        if escalated:
            decision.escalated = True
        elif escalation_required and not decision.violated_filters:
            # Escalation was needed but budget-capped or failed: surface the
            # job for review instead of letting a single borderline vote
            # notify (or reject) on its own.
            decision.outcome = "uncertain"
        decisions[index] = decision
        if runlog:
            runlog.event("classify.job", stage="classify",
                         job_id=job_id_str,
                         gics_code=decision.aggregated_gics_code,
                         gics_confidence=decision.confidence,
                         outcome=decision.outcome,
                         rejection_reason=decision.rejection_reason,
                         num_passes=decision.num_passes,
                         role_relevant=decision.aggregated_role_relevant)
        # Persist each Verdict (idempotent), the Decision, then the job row.
        for verdict in verdicts:
            save_verdict(conn, job_id_str, verdict)
        save_decision(conn, job_id_str, decision, prompt_version, model)
        _apply_decision_to_job(conn, job_id_str, decision)
        return decision

    def _escalate(job: dict, verdicts: list[Verdict]) -> bool:
        """Two extra samples for a borderline single-pass verdict.

        Returns True only when two extra verdicts were obtained (enough to
        resolve a contradiction/abstention). A budget cap, transport failure
        or partial result returns False and leaves the caller to surface the
        job as uncertain rather than crashing or notifying.
        """
        remaining = None if budget.unlimited else budget.remaining()
        if remaining is not None and remaining < 2:
            return False
        # Two escalation calls are attempted even if transport fails; count
        # them up front so repeated outages cannot exceed --max-llm-calls.
        budget.spend(2)
        try:
            extra = classify_multi_pass(
                jobs=[job],
                prompt_builder=prompt_builder,
                llm_caller=llm_caller,
                system_prompt=effective_system_prompt,
                n_passes=2,
                prompt_version=prompt_version,
                model=model,
                base_seed=2,
                pass_offset=1,
                temperature=0.7,
                runlog=runlog,
                filters=filters,
            )
        except LLMUnreachableError as e:
            logger.warning(
                "escalation failed for job %s; keeping primary verdict: %s",
                job.get("id"),
                e,
            )
            return False
        except Exception as e:  # noqa: BLE001 — escalation must never crash a run
            logger.warning(
                "escalation error for job %s; keeping primary verdict: %s",
                job.get("id"),
                e,
            )
            return False
        verdicts.extend(extra)
        return len(extra) >= 2

    if batch_size <= 1:
        for index, job in enumerate(jobs):
            if not job.get("id"):
                logger.warning(
                    "orchestrate: job dict missing 'id' key, skipping: %r", job
                )
                continue
            attempted += 1
            remaining = None if budget.unlimited else budget.remaining()
            passes_this_job = (
                n_passes if remaining is None or remaining >= n_passes else 0
            )
            if passes_this_job == 0:
                _budget_skip(index, job)
                continue

            try:
                verdicts = classify_multi_pass(
                    jobs=[job],
                    prompt_builder=prompt_builder,
                    llm_caller=llm_caller,
                    system_prompt=effective_system_prompt,
                    n_passes=passes_this_job,
                    prompt_version=prompt_version,
                    model=model,
                    temperature=0.0,
                    runlog=runlog,
                    filters=filters,
                )
            except LLMUnreachableError as e:
                _record_failure(index, job, e)
                continue
            budget.spend(passes_this_job)

            needs_escalation = (
                passes_this_job == 1 and _needs_escalation(verdicts)
            )
            was_contradictory = _is_contradictory(verdicts)
            escalated = False
            if needs_escalation:
                escalated = _escalate(job, verdicts)
            _finish(
                index,
                job,
                verdicts,
                escalated,
                escalation_required=needs_escalation,
                had_contradiction=was_contradictory,
            )
    else:
        # Batch path: one call per pass for `batch_size` jobs. Only jobs with
        # an id enter the prompt so the response indices stay meaningful.
        indexed = [
            (index, job) for index, job in enumerate(jobs) if job.get("id")
        ]
        for start in range(0, len(indexed), batch_size):
            pairs = indexed[start:start + batch_size]
            chunk = [job for _, job in pairs]
            attempted += len(chunk)
            remaining = None if budget.unlimited else budget.remaining()
            passes_this_batch = (
                n_passes if remaining is None or remaining >= n_passes else 0
            )
            if passes_this_batch == 0:
                for index, job in pairs:
                    _budget_skip(index, job)
                continue

            try:
                per_job = classify_multi_pass_batch(
                    jobs=chunk,
                    prompt_builder=prompt_builder,
                    llm_caller=llm_caller,
                    system_prompt=effective_system_prompt,
                    n_passes=passes_this_batch,
                    prompt_version=prompt_version,
                    model=model,
                    temperature=0.0,
                    max_tokens=_batch_max_tokens(len(chunk)),
                    timeout=600.0,
                    runlog=runlog,
                    filters=filters,
                )
            except LLMUnreachableError as e:
                for index, job in pairs:
                    _record_failure(index, job, e)
                continue
            budget.spend(passes_this_batch)

            for position, (index, job) in enumerate(pairs):
                verdicts = per_job[position]
                if not verdicts:
                    _record_failure(
                        index,
                        job,
                        "batch response omitted this job's index",
                    )
                    continue
                needs_escalation = (
                    passes_this_batch == 1 and _needs_escalation(verdicts)
                )
                was_contradictory = _is_contradictory(verdicts)
                escalated = False
                if needs_escalation:
                    escalated = _escalate(job, verdicts)
                _finish(
                    index,
                    job,
                    verdicts,
                    escalated,
                    escalation_required=needs_escalation,
                    had_contradiction=was_contradictory,
                )

    # A run where every attempted job failed is an outage, not a quiet day.
    # Raise so RunTracker records a failed run and the failure-streak alert
    # can fire. A partial failure is tolerated: the successful jobs still
    # produce notifications, and the failed rows have no decision, so the
    # next run picks them up again.
    if attempted and failed == attempted:
        raise LLMUnreachableError(
            f"classification unavailable: all {failed} attempted job(s) failed"
        )
    return decisions
