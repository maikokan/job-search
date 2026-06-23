"""v2 profile.yaml loader + soft validation.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#3.2

profile.yaml is a free-form narrative describing the user's job-search
preferences. It is the single knob the user turns when pivoting domain
(e.g. finance -> engineering), target geography (HK -> SG), or seniority
(intern -> analyst).

The profile is NOT used for hard filtering — the LLM uses it as context
when judging fit. So we soft-validate (warn but don't block) missing
dimensions: a user who only cares about role type doesn't have to write
a location section.

Soft validation checks three dimensions:
  - locations (cities/countries mentioned in the profile)
  - roles (finance role keywords: analyst, associate, IB, PE, etc.)
  - interest (intent words: looking for, interested in, want, etc.)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


# Cities/countries we recognize as "location signals". Lowercase.
_KNOWN_LOCATIONS: frozenset[str] = frozenset({
    "hong kong", "hk", "singapore", "sg", "london", "new york", "nyc",
    "tokyo", "shanghai", "beijing", "san francisco", "sf", "bay area",
    "seoul", "taipei", "sydney", "melbourne", "toronto", "vancouver",
    "dubai", "mumbai", "bangalore", "bengaluru", "delhi", "jakarta",
    "bangkok", "manila", "kuala lumpur", "kl", "china", "japan",
    "korea", "taiwan", "australia", "united kingdom", "uk", "united states",
    "usa", "us",
})

# Finance role keywords (lowercase). Used to detect "this profile mentions
# what role types the user is targeting". Note: "finance" is intentionally
# excluded — it's a domain name, not a role. "I am a finance student" should
# NOT match as having roles; only concrete role nouns like "analyst",
# "associate", "intern" should.
_KNOWN_ROLE_KEYWORDS: frozenset[str] = frozenset({
    "analyst", "associate", "intern", "internship", "graduate", "junior",
    "investment banking", "ib", "private equity", "pe", "venture capital", "vc",
    "hedge fund", "asset management", "wealth management", "consulting",
    "consultant", "research", "trading", "trader", "structuring", "structurer",
    "m&a", "mergers", "leveraged finance", "lev fin", "capital markets",
    "equity research", "credit", "fixed income", "rates", "fx", "macro",
    "quant", "quantitative", "risk", "compliance", "audit", "tax",
    "controller", "treasury", "fp&a", "banking", "banker",
    "actuarial", "insurance", "real estate", "reit", "reits",
    "data science", "data scientist", "data analyst", "data engineering",
    "machine learning", "ml", "ai engineer", "software engineer",
    "backend", "frontend", "full stack", "fullstack", "devops", "sre",
    "product manager", "product management", "pm",
})

# Intent words — the user expressing what they want.
_INTENT_WORDS: frozenset[str] = frozenset({
    "looking for", "interested in", "i want", "i'd like", "seeking",
    "want to", "hoping to", "open to", "searching for", "pursuing",
    "aiming for", "considering",
})


@dataclass
class ProfileValidation:
    """Result of validating a profile string.

    `complete` is True iff all three dimensions are present.
    `warnings` is a list of human-readable strings describing what's missing
    or could be improved. Empty when complete.
    """

    has_locations: bool = False
    has_roles: bool = False
    has_interest: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.has_locations and self.has_roles and self.has_interest


def load_profile(path: str | Path | None = None) -> str:
    """Load profile.yaml content. Returns "" if file doesn't exist.

    If `path` is None, looks at `<project_root>/profile.yaml`. Empty string
    is a valid result (the user explicitly chose to have no profile).
    """
    if path is None:
        path = Path(__file__).parent.parent / "profile.yaml"
    p = Path(path)
    if not p.exists():
        return ""
    try:
        return p.read_text(encoding="utf-8").strip()
    except OSError as e:
        logger.warning(f"profile: failed to read {p}: {e}")
        return ""


def validate_profile(profile: str) -> ProfileValidation:
    """Soft-validate a profile string. Returns per-dimension status.

    Detection rules:
    - has_locations: any known city/country appears as a word.
    - has_roles: any known role keyword appears as a word.
    - has_interest: any intent phrase appears as a substring.
    """
    if not profile or not profile.strip():
        return ProfileValidation(warnings=[
            "no target locations detected",
            "no target role types detected",
            "no interest/intent statement detected",
        ])

    text_lower = profile.lower()

    has_locations = _contains_known(text_lower, _KNOWN_LOCATIONS)
    has_roles = _contains_known(text_lower, _KNOWN_ROLE_KEYWORDS)
    has_interest = any(p in text_lower for p in _INTENT_WORDS)

    warnings: list[str] = []
    if not has_locations:
        warnings.append(
            "profile does not mention any target locations "
            "(e.g. 'Hong Kong', 'Singapore'). LLM will judge with no location preference."
        )
    if not has_roles:
        warnings.append(
            "profile does not mention any target role types "
            "(e.g. 'analyst', 'investment banking'). LLM will judge with no role preference."
        )
    if not has_interest:
        warnings.append(
            "profile does not contain an interest/intent statement "
            "(e.g. 'looking for', 'interested in'). LLM may not know what you're seeking."
        )

    return ProfileValidation(
        has_locations=has_locations,
        has_roles=has_roles,
        has_interest=has_interest,
        warnings=warnings,
    )


def _contains_known(text_lower: str, known: frozenset[str]) -> bool:
    """Return True if any of the known phrases appear in text_lower.

    For multi-word phrases (e.g. 'hong kong'), substring match is fine
    because the phrases are long enough not to false-positive.
    For single tokens, we match on word boundaries to avoid partial-word
    matches (e.g. 'PE' matching inside 'open').
    """
    for phrase in known:
        if " " in phrase or "-" in phrase:
            # Multi-word phrase — substring match is safe.
            if phrase in text_lower:
                return True
        else:
            # Single token — word-boundary match.
            # We can't use \b directly (treats underscore oddly), so we use
            # a small custom check.
            for i in range(len(text_lower) - len(phrase) + 1):
                if text_lower[i:i + len(phrase)] != phrase:
                    continue
                before_ok = i == 0 or not text_lower[i - 1].isalnum()
                after_idx = i + len(phrase)
                after_ok = after_idx >= len(text_lower) or not text_lower[after_idx].isalnum()
                if before_ok and after_ok:
                    return True
    return False


def profile_to_prompt_text(profile: str) -> str:
    """Render a profile as a labeled prompt-text block for the LLM.

    Output format:
        Finance profile:
        <profile text>

        Target locations: [user's locations | no preference stated]
        Target roles: [user's roles | no preference stated]

    The LLM uses this as context when judging fit. Per Q&A, soft warnings
    do NOT block pipeline startup — we always emit a usable prompt, even
    when dimensions are missing.
    """
    v = validate_profile(profile)
    locations_note = "no preference stated" if not v.has_locations else "see profile"
    roles_note = "no preference stated" if not v.has_roles else "see profile"
    intent_note = "" if v.has_interest else (
        "(Note: no explicit interest statement; LLM should judge fit generously.)"
    )
    profile_block = profile.strip() if profile.strip() else "(empty profile)"
    return (
        f"Finance profile:\n"
        f"{profile_block}\n\n"
        f"Target locations: {locations_note}\n"
        f"Target roles: {roles_note}"
        + (f"\n{intent_note}" if intent_note else "")
    )
