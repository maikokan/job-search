"""Config dataclasses and validation."""
import dataclasses
import os


@dataclasses.dataclass
class ValidatedConfig:
    desired_gics: list[int]
    rejected_gics: list[int]
    reject_words: list[str]
    ai_endpoint: str
    ai_api_key: str
    no_ai: bool


@dataclasses.dataclass
class ClassificationConfig:
    """Config for GICS classification and role-relevance behavior.

    `description_max_chars`: 0 = send the full job description to the LLM
    (no truncation). Positive integer = cap at that many characters. The
    default of 1500 is enough context for GICS classification (company name
    + business description usually appear in the first 1-2k chars of a JD)
    while keeping prompts short enough to fit batches of 5 within token
    limits and leave room for the response.

    `confidence_threshold`: minimum confidence the LLM must report for a
    numeric code to be stored. Below this, the response is treated as
    UNKNOWN and `UNKNOWN_CODE` (0) is stored instead.

    `reclassify_unknowns`: if True, run a secondary classification pass for
    jobs that pass 1 returned UNKNOWN_CODE. Off by default because the LLM
    tends to produce confidently-wrong codes for genuinely unknown firms,
    and those wrong codes can fall inside desired_gics and slip through
    the filter. Enable for environments where it's preferable to recover
    borderline cases at the cost of occasional false positives.

    Prompts (system prompt for GICS classification, role-relevance prompt)
    are NOT in config — they live in src/gics.py and src/relevance.py as
    code constants. Config is for behavior tunables (filters, thresholds,
    where to look), not for LLM instructions.
    """
    description_max_chars: int
    confidence_threshold: float
    reclassify_unknowns: bool = False


def _get(config: dict, key: str, default):
    """Read a key from config, supporting nested access via dot notation."""
    if '.' in key:
        section, sub = key.split('.', 1)
        return config.get(section, {}).get(sub, default)
    return config.get(key, default)


def _resolve_api_key(ai_section: dict[str, object]) -> str:
    """Resolve the LLM API key.

    Order of precedence:
    1. `api_key_env: ENV_VAR_NAME` — read from os.environ (preferred, secrets
       should never live in version-controlled YAML).
    2. `api_key: "literal"` — backward compat for tests and inline configs.

    If `api_key_env` is set but the env var is missing or empty, raise a clear
    ValueError pointing at the missing variable name.
    """
    env_var_obj = ai_section.get("api_key_env")
    env_var = str(env_var_obj) if env_var_obj is not None else ""
    if env_var:
        value = os.environ.get(env_var, "")
        if not value:
            raise ValueError(
                f"ai.api_key_env is set to {env_var!r} but the environment "
                f"variable is missing or empty. Set it in .env or your shell."
            )
        return value
    return str(ai_section.get("api_key", ""))


def validate_config(config: dict, no_ai: bool) -> ValidatedConfig:
    """Validate config. Raises ValueError if config is invalid."""
    desired_gics = [int(g) for g in config.get("desired_gics", []) if g]
    rejected_gics = [int(g) for g in config.get("rejected_gics", []) if g]
    reject_words = config.get("reject_words", [])
    ai_endpoint = config.get("ai", {}).get("endpoint", "")
    ai_api_key = _resolve_api_key(config.get("ai", {}))

    if desired_gics and not no_ai and not ai_endpoint:
        raise ValueError("desired_gics is set but ai.endpoint is empty — cannot classify GICS")

    return ValidatedConfig(
        desired_gics=desired_gics,
        rejected_gics=rejected_gics,
        reject_words=reject_words,
        ai_endpoint=ai_endpoint,
        ai_api_key=ai_api_key,
        no_ai=no_ai,
    )


def validate_classification_config(config: dict) -> ClassificationConfig:
    """Read the `classification` tunables from config.

    Only behavior tunables live here: description cap and confidence threshold.
    Prompts are not configurable — they live as code constants in src/gics.py
    and src/relevance.py.
    """
    return ClassificationConfig(
        description_max_chars=int(_get(config, 'classification.description_max_chars', 1500)),
        confidence_threshold=float(_get(config, 'classification.confidence_threshold', 0.4)),
        reclassify_unknowns=bool(_get(config, 'classification.reclassify_unknowns', False)),
    )
