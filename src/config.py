"""Config dataclasses and validation."""
import dataclasses
import os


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


@dataclasses.dataclass
class ApplicationConfig:
    """Application lifecycle policy.

    `ghosted_after_days`: how many days after `applied_at` an `applied` job
    automatically transitions to `ghosted` if no other state change has
    happened. 0 disables the sweep. The sweep runs in the same transaction
    as prune, gated by `PruneConfig.interval_hours`.
    """
    ghosted_after_days: int = 30


@dataclasses.dataclass
class PruneConfig:
    """Database prune policy.

    `interval_hours`: how often prune actually runs. 0 = every pipeline run
    (legacy behavior). 24 = at most once per 24h. The clock is per-process;
    the daemon decides based on the persisted `prune.last_run_at` row in
    `state` (see src/db.py).

    `approved_days` / `rejected_days` / `unknown_days`: per-status retention
    in days. Positive N deletes jobs older than N days. 0 deletes eligible
    rows immediately on every prune. -1 never prunes that status. `notified=1`
    jobs are always kept (they are the user's notification inbox). Jobs
    with a non-null `application_status` other than 'none' are also
    protected (user is tracking them) — see ApplicationConfig.

    `application`: application lifecycle policy. The ghosted sweep runs
    alongside prune in the same transaction.

    `warn_size_mb`: reserved for a future DB-size warning. Not enforced
    today; the dashboard shows the live size. Defaults to 0 (off).
    """
    interval_hours: float
    approved_days: int
    rejected_days: int
    unknown_days: int
    application: ApplicationConfig = dataclasses.field(
        default_factory=ApplicationConfig
    )
    warn_size_mb: int = 0


@dataclasses.dataclass
class DatabaseConfig:
    """Database settings (subset that the pipeline cares about)."""
    path: str
    prune: PruneConfig


@dataclasses.dataclass
class ValidatedConfig:
    desired_gics: list[int]
    reject_words: list[str]
    ai_endpoint: str
    ai_api_key: str
    no_ai: bool
    database: DatabaseConfig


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


def _build_prune_config(database_section: dict) -> PruneConfig:
    """Parse the `database` section into a PruneConfig."""
    prune_section = database_section.get("prune") or {}
    if not isinstance(prune_section, dict):
        prune_section = {}

    def _opt_int(name: str, default: int) -> int:
        """Read an optional int config key, falling back to `default`
        only when the key is missing or unparseable. An explicit `0`
        must round-trip as `0` (documented behavior: 0 = no retention).
        """
        raw = prune_section.get(name, default)
        if raw is None or raw == "":
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            return default

    def _opt_float(name: str, default: float) -> float:
        raw = prune_section.get(name, default)
        if raw is None or raw == "":
            return default
        try:
            return float(raw)
        except (TypeError, ValueError):
            return default

    # Per-status days, read directly from the `prune:` block.
    approved_days = _opt_int("approved_days", 365)
    rejected_days = _opt_int("rejected_days", 30)
    unknown_days = _opt_int("unknown_days", 90)
    interval_hours = _opt_float("interval_hours", 24.0)
    warn_size_mb = _opt_int("warn_size_mb", 0)

    # Explicit guard for out-of-range values. 0 is a valid documented value
    # for both days and interval_hours ("delete immediately" / "every run").
    # -1 is a valid documented value for the day knobs ("never prune").
    for name, val in (
        ("approved_days", approved_days),
        ("rejected_days", rejected_days),
        ("unknown_days", unknown_days),
    ):
        if val < -1:
            raise ValueError(
                f"database.prune.{name} must be >= -1 days (got {val})"
            )
    if interval_hours < 0:
        raise ValueError(
            f"database.prune.interval_hours must be >= 0 (got {interval_hours})"
        )
    if warn_size_mb < 0:
        raise ValueError(
            f"database.prune.warn_size_mb must be >= 0 (got {warn_size_mb})"
        )

    # Application lifecycle policy. Reads from `database.application:`
    # in config.yaml. Missing/empty section falls back to defaults.
    app_section = database_section.get("application") or {}
    if not isinstance(app_section, dict):
        app_section = {}
    # Read directly from app_section — _opt_int is hardcoded to prune_section.
    _raw = app_section.get("ghosted_after_days", 30)
    if _raw is None or _raw == "":
        ghosted_after_days = 30
    else:
        try:
            ghosted_after_days = int(_raw)
        except (TypeError, ValueError):
            ghosted_after_days = 30
    if ghosted_after_days < 0:
        raise ValueError(
            "database.application.ghosted_after_days must be >= 0 "
            f"(got {ghosted_after_days})"
        )
    application = ApplicationConfig(ghosted_after_days=ghosted_after_days)

    return PruneConfig(
        interval_hours=interval_hours,
        approved_days=approved_days,
        rejected_days=rejected_days,
        unknown_days=unknown_days,
        application=application,
        warn_size_mb=warn_size_mb,
    )


def _build_database_config(database_section: dict) -> DatabaseConfig:
    """Parse the `database` section into a DatabaseConfig."""
    if not isinstance(database_section, dict):
        database_section = {}
    path = str(database_section.get("path", "data/jobs.db") or "data/jobs.db")
    prune = _build_prune_config(database_section)
    return DatabaseConfig(path=path, prune=prune)


def validate_config(config: dict, no_ai: bool) -> ValidatedConfig:
    """Validate config. Raises ValueError if config is invalid."""
    desired_gics = [int(g) for g in config.get("desired_gics", []) if g]
    reject_words = config.get("reject_words", [])
    ai_endpoint = config.get("ai", {}).get("endpoint", "")
    ai_api_key = _resolve_api_key(config.get("ai", {}))
    database = _build_database_config(config.get("database", {}) or {})

    if desired_gics and not no_ai and not ai_endpoint:
        raise ValueError("desired_gics is set but ai.endpoint is empty — cannot classify GICS")

    return ValidatedConfig(
        desired_gics=desired_gics,
        reject_words=reject_words,
        ai_endpoint=ai_endpoint,
        ai_api_key=ai_api_key,
        no_ai=no_ai,
        database=database,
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
