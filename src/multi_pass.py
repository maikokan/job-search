"""v2 multi-pass LLM caller.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#6

Runs N sequential LLM calls per batch with different seeds, parses each
response into a Verdict, and returns the list of verdicts. Pure function
(no DB writes — that's the orchestrator's job in W3).

The N=3 default is per the v0.1 spec; escalation to 5 passes (when the
3-pass vote is chaotic) is the orchestrator's decision, not this function's.
"""
from __future__ import annotations

import json
import logging
from typing import Protocol

from src.classification_models import Verdict

logger = logging.getLogger(__name__)

DEFAULT_N_PASSES = 3


class LLMCaller(Protocol):
    """Anything callable like `llm_call(system, user, ...)` that returns a string."""

    def __call__(self, system: str, user: str, **kwargs: object) -> str: ...


class PromptBuilder(Protocol):
    """Builds the user prompt for a batch of jobs given a seed."""

    def __call__(self, jobs: list[dict], seed: int) -> str: ...


def _parse_first_json_object(raw: str) -> dict | None:
    """Try hard to extract a single JSON object from `raw`.

    Handles:
    - Clean JSON object.
    - JSON wrapped in prose / markdown code fences.
    - Malformed JSON (returns None — caller treats as parse failure).
    """
    if not raw:
        return None
    raw = raw.strip()

    # 1. Direct parse.
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0]
    except json.JSONDecodeError:
        pass

    # 2. Strip markdown code fences and retry.
    cleaned = raw
    if cleaned.startswith("```"):
        # Drop first line (```json) and last line (```).
        lines = cleaned.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                return parsed[0]
        except json.JSONDecodeError:
            pass

    return None


def build_verdict_from_response(
    raw: str,
    batch_offset: int,
    prompt_version: str,
    model: str,
    seed: int,
) -> Verdict:
    """Parse one LLM response into a Verdict.

    Robust to malformed responses: returns a near-empty Verdict on parse
    failure (so the aggregator can still count it as a non-decisive vote).
    Never raises.
    """
    obj = _parse_first_json_object(raw)
    if obj is None:
        return Verdict(
            pass_number=batch_offset + 1,
            prompt_version=prompt_version,
            model=model,
            seed=seed,
        )

    fit_raw = obj.get("fit")
    fit: str | None = None
    if isinstance(fit_raw, str):
        fl = fit_raw.strip().lower()
        if fl in ("yes", "no", "maybe"):
            fit = fl

    code_raw = obj.get("code")
    gics_code: int | None = None
    if isinstance(code_raw, int):
        gics_code = code_raw
    elif isinstance(code_raw, str):
        s = code_raw.strip().upper()
        if s.isdigit():
            gics_code = int(s)
        # "UNKNOWN" or other non-numeric → stays None.

    return Verdict(
        pass_number=batch_offset + 1,
        fit=fit,  # type: ignore[arg-type]
        fit_confidence=_coerce_float(obj.get("fit_confidence")),
        role_relevant=_coerce_bool(obj.get("role_relevant")),
        gics_code=gics_code,
        gics_confidence=_coerce_float(obj.get("confidence") or obj.get("gics_confidence")),
        reasoning=_coerce_str(obj.get("reasoning")),
        key_signals=_coerce_list(obj.get("key_signals")),
        red_flags=_coerce_list(obj.get("red_flags")),
        prompt_version=prompt_version,
        model=model,
        seed=seed,
    )


def _coerce_float(v: object) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        # Pydantic field has ge=0.0, le=1.0. Clamp to range; out-of-range -> None.
        if 0.0 <= f <= 1.0:
            return f
    return None


def _coerce_bool(v: object) -> bool | None:
    if isinstance(v, bool):
        return v
    return None


def _coerce_str(v: object) -> str | None:
    if isinstance(v, str):
        return v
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

    Returns:
        List of `n_passes` Verdict objects. Never raises — parse failures
        yield a near-empty Verdict so the aggregator still counts the pass.

    Raises:
        ValueError: if n_passes < 1 or jobs is empty... wait, empty jobs is
            allowed (returns []).
    """
    if n_passes < 1:
        raise ValueError(f"n_passes must be >= 1, got {n_passes}")

    if not jobs:
        return []

    verdicts: list[Verdict] = []
    for i in range(n_passes):
        seed = base_seed + i
        user_prompt = prompt_builder(jobs, seed)
        try:
            response = llm_caller(system_prompt, user_prompt)
        except Exception as e:  # noqa: BLE001 — log and continue, never raise
            logger.warning(f"multi_pass: LLM call failed on pass {i + 1}: {e}")
            response = ""

        verdict = build_verdict_from_response(
            raw=response,
            batch_offset=i,  # one verdict per pass, offset = pass index
            prompt_version=prompt_version,
            model=model,
            seed=seed,
        )
        verdicts.append(verdict)

    return verdicts
