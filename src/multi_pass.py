"""v2 multi-pass LLM caller.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6

Runs N LLM calls per batch with different seeds (in parallel), parses each
response into a Verdict, and returns the list of verdicts. Pure function
(no DB writes — that's the orchestrator's job in W3).

The N=3 default is per the v0.1 spec; escalation to 5 passes (when the
3-pass vote is chaotic) is the orchestrator's decision, not this function's.
"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import re
import unicodedata
from typing import Protocol

from src.classification_models import Verdict, ViolatedFilter
from src.gics import LLMUnreachableError, active_filters, valid_gics_codes
from src.observability import RunLogger, ThreadSafeRunLogger

logger = logging.getLogger(__name__)

DEFAULT_N_PASSES = 3


class LLMCaller(Protocol):
    """Anything callable like `llm_call(system, user, ...)` that returns a string."""

    def __call__(self, system: str, user: str, **kwargs: object) -> str: ...


class PromptBuilder(Protocol):
    """Builds the user prompt for a batch of jobs given a seed."""

    def __call__(self, jobs: list[dict], seed: int) -> str: ...


def _parse_json_items(raw: str) -> list[dict] | None:
    """Try hard to extract JSON object(s) from `raw`.

    Handles a clean object, an array of objects, and either wrapped in
    markdown code fences. Returns None on malformed JSON; the caller treats
    that as a parse failure.
    """
    if not raw:
        return None
    candidates = [raw.strip()]
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        candidates.append("\n".join(lines).strip())

    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            # Tolerate a preamble or trailing note around the JSON payload:
            # try every `[`/`{` position (prose may contain brackets too)
            # and decode from the first one that yields valid JSON.
            parsed = None
            for opener in ("[", "{"):
                start = candidate.find(opener)
                while start != -1:
                    try:
                        parsed, _ = decoder.raw_decode(candidate[start:])
                        break
                    except json.JSONDecodeError:
                        start = candidate.find(opener, start + 1)
                if parsed is not None:
                    break
            if parsed is None:
                continue
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            items = [item for item in parsed if isinstance(item, dict)]
            if items:
                return items
    return None


def _parse_first_json_object(raw: str) -> dict | None:
    """Back-compat helper: the first parsed object, or None."""
    items = _parse_json_items(raw)
    return items[0] if items else None


def _normalize_grounding_text(text: str) -> str:
    """Casefold, NFKC-normalize, and collapse punctuation to single spaces."""
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized)
    return " ".join(normalized.split())


_GROUNDING_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "for", "with", "and", "or", "as", "by",
    "from", "this", "that", "these", "those", "will", "must", "should",
    "can", "may", "have", "has", "had", "do", "does", "did",
    "you", "your", "we", "our", "their", "its",
})


def _grounding_phrase(text: str) -> str:
    toks = [
        tok for tok in _normalize_grounding_text(text).split()
        if tok not in _GROUNDING_STOPWORDS
    ]
    return " ".join(toks)


_CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _phrase_grounded(evidence: str, source: str) -> bool:
    ev = _grounding_phrase(evidence)
    src = _grounding_phrase(source)
    if not ev or not src:
        return False
    if f" {ev} " in f" {src} ":
        return True
    if _CJK_RE.search(ev):
        ev_c = ev.replace(" ", "")
        src_c = src.replace(" ", "")
        return len(ev_c) >= 2 and ev_c in src_c
    return False


def evidence_grounded(
    evidence: str,
    source_text: str,
    *,
    min_token_coverage: float = 0.6,
) -> bool:
    """True when an evidence quote is actually present in the source text.

    Compares contiguous content-word phrases (case/whitespace/punctuation and
    filler words tolerated, negation words PRESERVED), not bag-of-words token
    overlap, so stitched or meaning-reversed quotes are rejected. CJK quotes
    are matched as contiguous normalized substrings (no whitespace needed).
    Ellipsis-separated fragments are accepted only when every meaningful
    fragment is itself present contiguously. Empty quotes are ungrounded.
    """
    raw_ev = (evidence or "").strip()
    if not _grounding_phrase(raw_ev) or not _grounding_phrase(source_text):
        return False
    if _phrase_grounded(raw_ev, source_text):
        return True
    if re.search(r"\.{2,}|…", raw_ev):
        parts = [
            p for p in re.split(r"\.{2,}|…", raw_ev)
            if len(_grounding_phrase(p)) >= 4
        ]
        if parts and all(_phrase_grounded(p, source_text) for p in parts):
            return True
    return False


def _job_grounding_text(job: object) -> str:
    """Title + description of a job dict, used to verify evidence quotes."""
    if not isinstance(job, dict):
        return ""
    parts: list[str] = []
    for key in ("title", "description"):
        value = job.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    return "\n".join(parts)


def _coerce_violated_filters(
    raw: object,
    filters: list[str] | None,
    source_text: str | None = None,
) -> list[ViolatedFilter]:
    """Validate the model's violated_filters against the configured rules.

    `index` must be an int in range for the current filter list; rule text is
    filled from the config so it stays readable in the DB after edits.
    Unknown/out-of-range indices are dropped (a model cannot invent a filter
    that the user never configured). Duplicate indices are collapsed. When
    source text is available, a non-empty quote that is not grounded in the
    job's title/description is dropped as a hallucinated violation.
    """
    rules = active_filters(filters)
    if not rules or not isinstance(raw, list):
        return []
    out: list[ViolatedFilter] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        if index < 0 or index >= len(rules) or index in seen:
            continue
        evidence_raw = item.get("evidence")
        full_evidence = (
            " ".join(str(evidence_raw).split())
            if evidence_raw is not None
            else ""
        )
        if source_text and (
            not full_evidence
            or not evidence_grounded(full_evidence, source_text)
        ):
            logger.info(
                "dropping filter #%d violation with ungrounded evidence %r",
                index,
                full_evidence[:120],
            )
            continue
        evidence = full_evidence[:300]
        seen.add(index)
        try:
            out.append(
                ViolatedFilter(index=index, rule=rules[index], evidence=evidence)
            )
        except Exception:  # noqa: BLE001 — malformed item must not abort batch
            continue
    return out


def _coerce_gics_code(code_raw: object) -> int | None:
    """Coerce a model code to a validated reference GICS code, else None.

    "UNKNOWN", non-numeric strings, booleans, out-of-range numbers, and codes
    that are not in data/gics_reference.csv all map to None per the existing
    UNKNOWN contract.
    """
    code: int | None = None
    if isinstance(code_raw, bool):
        return None
    if isinstance(code_raw, int):
        code = code_raw
    elif isinstance(code_raw, float):
        if not math.isfinite(code_raw) or not code_raw.is_integer():
            return None
        code = int(code_raw)
    elif isinstance(code_raw, str):
        text = code_raw.strip()
        if text.isdigit():
            code = int(text)
        else:
            return None
    if code is None:
        return None
    if code < 0 or code > 99_999_999:
        return None
    if code not in valid_gics_codes():
        return None
    return code


def _coerce_text(v: object, *, max_len: int = 200) -> str | None:
    if not isinstance(v, str):
        return None
    text = " ".join(v.split())
    if not text:
        return None
    return text[:max_len]


def _verdict_from_object(
    obj: dict,
    pass_number: int,
    prompt_version: str,
    model: str,
    seed: int,
    filters: list[str] | None = None,
    source_text: str | None = None,
) -> Verdict:
    """Build one Verdict from one parsed JSON object. Never raises."""
    fit_raw = obj.get("fit")
    fit: str | None = None
    if isinstance(fit_raw, str):
        fl = fit_raw.strip().lower()
        if fl in ("yes", "no", "maybe"):
            fit = fl

    gics_code = _coerce_gics_code(obj.get("code"))

    violated = _coerce_violated_filters(
        obj.get("violated_filters"), filters, source_text=source_text,
    )
    fit_confidence = _coerce_float(
        obj.get("fit_confidence")
        if obj.get("fit_confidence") is not None
        else obj.get("role_relevance_confidence")
    )
    if violated:
        # A matched custom filter is a hard exclusion regardless of the
        # model's fit field.
        fit = "no"
        if fit_confidence is None:
            fit_confidence = 0.9

    try:
        return Verdict(
            pass_number=pass_number,
            fit=fit,  # type: ignore[arg-type]
            fit_confidence=fit_confidence,
            role_relevant=_coerce_bool(obj.get("role_relevant")),
            role_type=_coerce_text(obj.get("role_type")),
            seniority=_coerce_text(obj.get("seniority")),
            gics_code=gics_code,
            gics_confidence=_coerce_float(
                obj.get("confidence")
                if obj.get("confidence") is not None
                else obj.get("gics_confidence")
            ),
            location_format_match=_coerce_bool(
                obj.get("location_format_match")
            ),
            violated_filters=violated,
            reasoning=_coerce_str(obj.get("reasoning") or obj.get("reason")),
            key_signals=_coerce_list(obj.get("key_signals")),
            red_flags=_coerce_list(obj.get("red_flags")),
            prompt_version=prompt_version or "unknown",
            model=model or "unknown",
            seed=seed,
        )
    except Exception as e:  # noqa: BLE001 — one malformed item cannot abort a batch
        logger.warning(
            "multi_pass: could not build verdict (pass %s): %s", pass_number, e
        )
        return Verdict(
            pass_number=pass_number if pass_number >= 1 else 1,
            prompt_version=prompt_version or "unknown",
            model=model or "unknown",
            seed=seed,
        )


def build_verdict_from_response(
    raw: str,
    batch_offset: int,
    prompt_version: str,
    model: str,
    seed: int,
    filters: list[str] | None = None,
    source_text: str | None = None,
) -> Verdict:
    """Parse one LLM response into a single Verdict (the first object).

    Robust to malformed responses: returns a near-empty Verdict on parse
    failure (so the aggregator can still count it as a non-decisive vote).
    Never raises.
    """
    obj = _parse_first_json_object(raw)
    fallback = Verdict(
        pass_number=max(1, batch_offset + 1),
        prompt_version=prompt_version or "unknown",
        model=model or "unknown",
        seed=seed,
    )
    if obj is None:
        return fallback
    try:
        return _verdict_from_object(
            obj,
            pass_number=batch_offset + 1,
            prompt_version=prompt_version,
            model=model,
            seed=seed,
            filters=filters,
            source_text=source_text,
        )
    except Exception as e:  # noqa: BLE001 — parser contract is never raise
        logger.warning("multi_pass: verdict parse failed: %s", e)
        return fallback


def _valid_index(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def build_verdicts_from_response(
    raw: str,
    n_jobs: int,
    pass_number: int,
    prompt_version: str,
    model: str,
    seed: int,
    filters: list[str] | None = None,
    source_texts: list[str | None] | None = None,
) -> list[Verdict | None]:
    """Parse a batched response into one Verdict per input job.

    The prompt asks for one object per input, keyed by a 0-based `index`.
    Missing, duplicate, ambiguous, or out-of-range indices produce None for
    that job; the orchestrator leaves such a job undecided so the next run
    retries it instead of writing a bogus "uncertain" decision.

    A 1-based response is accepted only when it is complete AND a unique
    permutation of 1..N. A partial or duplicate 1-based set is NOT shifted and
    duplicate indices are never mapped or allowed to overwrite a job.
    """
    items = _parse_json_items(raw)
    if items is None:
        return [None] * max(0, n_jobs)

    raw_indices = [_valid_index(obj.get("index")) for obj in items]
    missing_index = all(idx is None for idx in raw_indices)
    int_indices = {idx for idx in raw_indices if idx is not None}
    one_based = (
        n_jobs > 0
        and len(items) == n_jobs
        and len(int_indices) == n_jobs
        and int_indices == set(range(1, n_jobs + 1))
    )
    # Without a 0-like index, a partial set of 1..N indices is ambiguous
    # between a 0-based response missing job 0 and a truncated 1-based
    # response. Refuse to guess: those slots stay None so the job retries.
    has_zero_anchor = 0 in int_indices

    # Resolve every item's target job index first. None means ambiguous or
    # unmappable; duplicates are detected before construction.
    resolved: list[int | None] = []
    for position, raw_index in enumerate(raw_indices):
        if missing_index:
            resolved.append(position if position < n_jobs else None)
            continue
        if one_based:
            assert raw_index is not None
            resolved.append(raw_index - 1)
            continue
        if raw_index is None:
            resolved.append(0 if n_jobs == 1 else None)
            continue
        if not has_zero_anchor and raw_index >= 1:
            resolved.append(None)
            continue
        if 0 <= raw_index < n_jobs:
            resolved.append(raw_index)
        else:
            resolved.append(None)

    counts: dict[int, int] = {}
    for index in resolved:
        if index is not None:
            counts[index] = counts.get(index, 0) + 1

    parsed: list[Verdict | None] = [None] * max(0, n_jobs)
    for position, obj in enumerate(items):
        index = resolved[position]
        if index is None or index >= n_jobs:
            continue
        if counts.get(index, 0) > 1:
            # Duplicate target index: ambiguous, leave the slot undecided.
            continue
        if parsed[index] is not None:
            continue
        source_text = None
        if source_texts and 0 <= index < len(source_texts):
            source_text = source_texts[index]
        try:
            parsed[index] = _verdict_from_object(
                obj,
                pass_number=pass_number,
                prompt_version=prompt_version,
                model=model,
                seed=seed,
                filters=filters,
                source_text=source_text,
            )
        except Exception as e:  # noqa: BLE001 — isolate one malformed item
            logger.warning(
                "multi_pass: batch item %d failed to parse: %s", position, e
            )
            continue
    return parsed


def _coerce_float(v: object) -> float | None:
    value: float | None = None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        value = float(v)
    elif isinstance(v, str):
        try:
            value = float(v.strip())
        except ValueError:
            return None
    if value is None or not math.isfinite(value):
        return None
    # Pydantic field has ge=0.0, le=1.0. Out-of-range -> None.
    if 0.0 <= value <= 1.0:
        return value
    return None


def _coerce_bool(v: object) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        text = v.strip().lower()
        if text in ("true", "yes", "y", "1"):
            return True
        if text in ("false", "no", "n", "0"):
            return False
    return None


def _coerce_str(v: object) -> str | None:
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    return None


def _coerce_list(v: object) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v if isinstance(x, (str, int, float))]
    return []


def classify_multi_pass(
    jobs: list[dict],
    prompt_builder: PromptBuilder,
    llm_caller: LLMCaller,
    system_prompt: str,
    n_passes: int = DEFAULT_N_PASSES,
    prompt_version: str = "v1",
    model: str = "unknown",
    base_seed: int = 1,
    pass_offset: int = 0,
    temperature: float | None = None,
    runlog: RunLogger | None = None,
    filters: list[str] | None = None,
) -> list[Verdict]:
    """Run N sequential LLM passes for the given jobs.

    Each pass uses a different seed (base_seed + pass_index, 0-indexed). The
    same jobs + system prompt are passed each time; only the user prompt
    and seed vary. Returns one Verdict per pass (so len(verdicts) == n_passes
    for n_jobs == 1; for batched input we currently treat the whole batch
    as one job since the caller is expected to dedupe by company).

    Per Q&A, runs sequentially (no proactive rate limiting). The localhost
    proxy is fast enough that N=3 sequential calls are sub-second.

    Args:
        jobs: list of job dicts (one or more). The caller is responsible for
            batching / deduplication.
        prompt_builder: callable(jobs, seed) -> user_prompt_string.
        llm_caller: callable(system, user, **kwargs) -> response_string.
        system_prompt: system message for every pass.
        n_passes: number of sequential passes (must be >= 1).
        prompt_version: stored on each Verdict for audit.
        model: stored on each Verdict for audit.
        base_seed: seed for the first pass; later passes use base_seed+i.
    pass_offset: number of passes already run for this job. A follow-up
        escalation call uses 1 so the new verdicts get pass_number 2 and 3
        instead of overwriting pass 1.
    temperature: optional sampling temperature forwarded to the caller.

    Returns:
        One Verdict per pass that produced a non-empty response. Parse
        failures yield a near-empty Verdict (the aggregator counts it as a
        non-decisive vote). A pass whose HTTP call failed or returned empty
        content produces no Verdict.

    Raises:
        LLMUnreachableError: when every pass failed at the transport level or
            returned empty content. Returning empty verdicts in that case made
            an outage indistinguishable from a genuinely uncertain job.
        ValueError: if n_passes < 1.
    """
    if n_passes < 1:
        raise ValueError(f"n_passes must be >= 1, got {n_passes}")

    if not jobs:
        return []

    # The N=3 LLM calls are independent (same jobs + system prompt, only the
    # seed varies) and the LLM proxy is local, so we run them in parallel
    # via a ThreadPoolExecutor. Worker threads cannot write to the shared
    # sqlite3 connection (check_same_thread=True), so we wrap `runlog` in a
    # ThreadSafeRunLogger and flush from the main thread after each future
    # resolves. If no runlog is attached (CLI / test path) we just use a
    # no-op shim and skip the flush.
    safe_runlog: ThreadSafeRunLogger | None = None
    if runlog is not None:
        safe_runlog = ThreadSafeRunLogger(runlog)
    source_text = "\n".join(
        text for text in (_job_grounding_text(job) for job in jobs) if text
    )

    def _one_pass(i: int) -> tuple[int, str, str | None]:
        seed = base_seed + i
        user_prompt = prompt_builder(jobs, seed)
        try:
            response = llm_caller(
                system_prompt,
                user_prompt,
                seed=seed,
                temperature=temperature,
                # Worker threads cannot write to the pipeline's sqlite
                # connection. Hand the caller the queue-backed logger so its
                # `llm.call` events are drained by the owning thread below.
                runlog=safe_runlog or runlog,
            )
        except LLMUnreachableError as e:
            logger.error(
                "multi_pass: LLM unavailable on pass %d/%d: %s",
                i + 1,
                n_passes,
                e,
            )
            return i, "", f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001 — log and report, never crash the pool
            logger.warning(f"multi_pass: LLM call failed on pass {i + 1}: {e}")
            return i, "", f"{type(e).__name__}: {e}"
        if not response or not response.strip():
            logger.error(
                "multi_pass: pass %d/%d returned empty content", i + 1, n_passes
            )
            return i, "", "empty response content"
        return i, response, None

    # Order of the returned list is completion order, not pass_index. The
    # aggregator (orchestrate.aggregate_verdicts) operates on the SET of
    # verdicts — order is irrelevant — and classify.pass events below carry
    # the pass_index explicitly, so downstream consumers that care about
    # ordering can sort by it.
    verdicts: list[Verdict] = []
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_passes) as ex:
        futures = {ex.submit(_one_pass, i): i for i in range(n_passes)}
        for fut in concurrent.futures.as_completed(futures):
            try:
                i, response, error = fut.result()
            except Exception as e:  # noqa: BLE001 — should not happen (one_pass catches)
                logger.warning(f"multi_pass: future raised: {e}")
                errors.append(f"{type(e).__name__}: {e}")
                continue
            # Flush any queued llm.call events from the worker thread BEFORE
            # we emit classify.pass for this pass. classify.pass must follow
            # its llm.call in run_log ordering so dashboards render correctly.
            if safe_runlog is not None:
                safe_runlog.flush()
            if error is not None:
                errors.append(error)
                continue
            verdict = build_verdict_from_response(
                raw=response,
                batch_offset=pass_offset + i,
                prompt_version=prompt_version,
                model=model,
                seed=base_seed + i,
                filters=filters,
                source_text=source_text or None,
            )
            verdicts.append(verdict)
            if runlog is not None:
                runlog.event("classify.pass", stage="classify",
                             pass_index=pass_offset + i, n_passes=n_passes,
                             gics_code=verdict.gics_code,
                             confidence=verdict.gics_confidence,
                             role_relevant=verdict.role_relevant,
                             model=model, prompt_version=prompt_version,
                             response_length=len(response) if response else 0)

    # Final drain in case any straggler events were enqueued.
    if safe_runlog is not None:
        safe_runlog.close()

    if errors and not verdicts:
        raise LLMUnreachableError(
            "classification unavailable: "
            + "; ".join(errors[:3])
            + (f" (+{len(errors) - 3} more)" if len(errors) > 3 else "")
        )
    if errors:
        logger.warning(
            "multi_pass: %d/%d passes failed; aggregating %d verdict(s)",
            len(errors),
            n_passes,
            len(verdicts),
        )
    return verdicts


def classify_multi_pass_batch(
    jobs: list[dict],
    prompt_builder: PromptBuilder,
    llm_caller: LLMCaller,
    system_prompt: str,
    n_passes: int = DEFAULT_N_PASSES,
    prompt_version: str = "v1",
    model: str = "unknown",
    base_seed: int = 1,
    pass_offset: int = 0,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
    runlog: RunLogger | None = None,
    filters: list[str] | None = None,
) -> list[list[Verdict]]:
    """Run N passes over a *batch* of jobs, one LLM call per pass.

    The system prompt already asks for one JSON object per input item, keyed
    by a 0-based index. Batching 5 jobs into one call shares the ~8.7k-token
    system prefix instead of paying it five times.

    Returns one list of Verdicts per input job (index-aligned). A job whose
    index is missing from a pass simply has fewer verdicts; the orchestrator
    leaves it undecided rather than inventing one.
    """
    if n_passes < 1:
        raise ValueError(f"n_passes must be >= 1, got {n_passes}")
    if not jobs:
        return []

    safe_runlog: ThreadSafeRunLogger | None = None
    if runlog is not None:
        safe_runlog = ThreadSafeRunLogger(runlog)

    def _one_pass(i: int) -> tuple[int, str | None, str | None]:
        seed = base_seed + i
        user_prompt = prompt_builder(jobs, seed)
        kwargs: dict[str, object] = {
            "seed": seed,
            "temperature": temperature,
            "runlog": safe_runlog or runlog,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            response = llm_caller(system_prompt, user_prompt, **kwargs)
        except LLMUnreachableError as e:
            logger.error(
                "multi_pass_batch: LLM unavailable on pass %d/%d: %s",
                i + 1,
                n_passes,
                e,
            )
            return i, None, f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001 — isolate one pass
            logger.warning(
                "multi_pass_batch: LLM call failed on pass %d: %s", i + 1, e
            )
            return i, None, f"{type(e).__name__}: {e}"
        if not response or not response.strip():
            logger.error(
                "multi_pass_batch: pass %d/%d returned empty content",
                i + 1,
                n_passes,
            )
            return i, None, "empty response content"
        return i, response, None

    per_job: list[list[Verdict]] = [[] for _ in jobs]
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_passes) as ex:
        futures = {ex.submit(_one_pass, i): i for i in range(n_passes)}
        for fut in concurrent.futures.as_completed(futures):
            try:
                i, response, error = fut.result()
            except Exception as e:  # noqa: BLE001 — should not happen
                logger.warning("multi_pass_batch: future raised: %s", e)
                errors.append(f"{type(e).__name__}: {e}")
                continue
            if safe_runlog is not None:
                safe_runlog.flush()
            if error is not None:
                errors.append(error)
                continue
            assert response is not None
            parsed = build_verdicts_from_response(
                response,
                n_jobs=len(jobs),
                pass_number=pass_offset + i + 1,
                prompt_version=prompt_version,
                model=model,
                seed=base_seed + i,
                filters=filters,
                source_texts=[
                    _job_grounding_text(job) or None for job in jobs
                ],
            )
            got = 0
            for job_index, verdict in enumerate(parsed):
                if verdict is not None:
                    per_job[job_index].append(verdict)
                    got += 1
            if runlog is not None:
                runlog.event(
                    "classify.pass",
                    stage="classify",
                    pass_index=pass_offset + i,
                    n_passes=n_passes,
                    jobs=len(jobs),
                    verdicts=got,
                    model=model,
                    prompt_version=prompt_version,
                    response_length=len(response),
                )

    if safe_runlog is not None:
        safe_runlog.close()

    if not any(per_job):
        raise LLMUnreachableError(
            "classification unavailable: no parseable verdicts"
            + (" (" + "; ".join(errors[:3]) + ")" if errors else "")
        )
    if errors:
        logger.warning(
            "multi_pass_batch: %d/%d passes failed; %d/%d jobs have at least "
            "one verdict",
            len(errors),
            n_passes,
            sum(1 for vs in per_job if vs),
            len(jobs),
        )
    return per_job
