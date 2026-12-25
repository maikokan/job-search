"""Config dataclasses and validation.

Consumed by the runtime (src/):
- ``desired_gics``, ``reject_words``, ``filters`` (free-text custom
  exclusions judged by the LLM at classification time)
- ``ai.endpoint``, ``ai.model``, ``ai.api_key`` / ``ai.api_key_env``
- ``ai.enrich_batch_size`` (src/enrich.py)
- ``classification.requeue_max_age_days`` (src/pipeline.py requeue cohort)
- ``classification.n_passes`` (src/pipeline.py votes per job before escalation)
- ``classification.batch_size`` (jobs per LLM call)
- ``search.terms``, ``search.locations``, ``search.hours_old``,
  ``search.results_per_term``, ``search.is_remote`` (passed to jobspy by
  src/scrape.py; LinkedIn ignores it) and ``scrapers.*`` (src/scrape.py)
- ``database.path``,
  ``database.prune.{interval_hours,approved_days,rejected_days,unknown_days}``,
  ``database.application.ghosted_after_days``
- ``scheduler.*`` (src/daemon.py)
- ``profile.yaml`` (src/profile.py)

Retired keys are NOT supported for backward compatibility (they are excluded
from ``ValidatedConfig`` and do not affect behaviour). Because validation is
lenient and does not reject unknown keys, an older config file still loads,
but these keys are no-ops:
- ``classification.description_max_chars``,
  ``classification.confidence_threshold``, ``classification.reclassify_unknowns``
  (prompts/thresholds are code constants in src/gics.py; the unused
  ``validate_classification_config`` helper still parses them for legacy
  callers, but ``validate_config`` and the pipeline do not)
- ``notifications.*``, ``rejected_gics``, ``database.retention_days``,
  ``ai.classify_batch_size`` (not parsed anywhere)
- ``database.prune.warn_size_mb`` (parsed/range-checked into
  ``PruneConfig.warn_size_mb``, but no code reads it)
"""
import dataclasses
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAX_FILTERS = 30
MAX_FILTER_LENGTH = 500

DEFAULT_REQUEUE_MAX_AGE_DAYS = 7
DEFAULT_N_PASSES = 3
MAX_N_PASSES = 5
DEFAULT_BATCH_SIZE = 1
MAX_BATCH_SIZE = 50


def normalize_filters(raw: object) -> list[str]:
    """Normalize and validate the free-text ``filters`` config list.

    Each entry is one plain-English exclusion instruction, evaluated by the
    LLM per job. Whitespace is collapsed to a single line, blank entries are
    dropped, and the list is capped at ``MAX_FILTERS`` entries of
    ``MAX_FILTER_LENGTH`` characters each. Raises ``ValueError`` with a
    user-facing message on invalid input so both config validation and the
    settings form can report the problem instead of silently truncating.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("filters must be a list of text entries")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError("each filter must be a text entry")
        text = " ".join(item.split())
        if not text:
            continue
        if len(text) > MAX_FILTER_LENGTH:
            raise ValueError(
                f"each filter must be at most {MAX_FILTER_LENGTH} characters"
            )
        out.append(text)
    if len(out) > MAX_FILTERS:
        raise ValueError(f"at most {MAX_FILTERS} filters are allowed")
    return out


def parse_batch_size(config: dict) -> int:
    """Read ``classification.batch_size`` (default 1, clamped to 1..50).

    Jobs per LLM call. One is the historical behaviour and keeps tests and
    direct callers unchanged; production uses 50 so the ~8.7k-token system
    prompt is shared across the batch. Missing/invalid values fall back to 1.
    """
    raw = _get(config, 'classification.batch_size', DEFAULT_BATCH_SIZE)
    if raw is None or raw == "":
        return DEFAULT_BATCH_SIZE
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_BATCH_SIZE
    if value < 1 or value > MAX_BATCH_SIZE:
        return DEFAULT_BATCH_SIZE
    return value


def parse_n_passes(config: dict) -> int:
    """Read ``classification.n_passes`` (default 3, clamped to 1..5).

    This is the number of LLM votes per job *before* adaptive escalation.
    Production runs with 1 pass and escalate only when the single verdict
    contradicts itself; the default stays 3 so callers and tests that predate
    the knob keep their historical behaviour. Missing, empty, non-numeric, or
    out-of-range values fall back to the default rather than crashing the
    daemon on a typo.
    """
    raw = _get(config, 'classification.n_passes', DEFAULT_N_PASSES)
    if raw is None or raw == "":
        return DEFAULT_N_PASSES
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_N_PASSES
    if value < 1 or value > MAX_N_PASSES:
        return DEFAULT_N_PASSES
    return value


def parse_requeue_max_age_days(config: dict) -> int:
    """Read ``classification.requeue_max_age_days`` (default 7).

    Bounds the 'unknown' requeue cohort by age since first scrape:
    `_fetch_uncertain_jobs` only re-classifies rows whose `scraped_at` is
    within this many days. `0` disables the age bound (requeue regardless of
    age); missing, empty, invalid, or negative values fall back to the
    default.
    """
    raw = _get(
        config,
        'classification.requeue_max_age_days',
        DEFAULT_REQUEUE_MAX_AGE_DAYS,
    )
    if raw is None or raw == "":
        return DEFAULT_REQUEUE_MAX_AGE_DAYS
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_REQUEUE_MAX_AGE_DAYS
    return value if value >= 0 else DEFAULT_REQUEUE_MAX_AGE_DAYS


@dataclasses.dataclass
class ClassificationConfig:
    """Legacy shape for the ``classification:`` config section.

    NOT consumed by the pipeline. The runtime hardcodes the values that these
    fields appear to configure:
    - ``description_max_chars``: descriptions are not capped; the full
      posting is sent to the model.
    - ``confidence_threshold``: the prompt hardcodes 0.4 in src/gics.py.
    - ``reclassify_unknowns``: has no reader at all.

    The dataclass is kept only for the legacy ``validate_classification_config``
    helper so callers that still parse old config files do not error;
    ``validate_config`` does not call it. The one live knob under
    `classification:` is `requeue_max_age_days`, parsed separately by
    ``parse_requeue_max_age_days`` (not part of this dataclass).
    """
    description_max_chars: int
    confidence_threshold: float
    reclassify_unknowns: bool = False


@dataclasses.dataclass
class ApplicationConfig:
    """Application lifecycle policy.

    `ghosted_after_days`: how many days after `applied_at` an `applied` job
    automatically transitions to `ghosted` if no state change has happened.
    0 disables the sweep. The sweep runs at the end of every non-dry pipeline
    run (in the same transaction as the prune step) and is NOT gated by
    `PruneConfig.interval_hours`; only the prune step itself is interval-gated.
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

    `application`: application lifecycle policy. The ghost sweep runs on every
    non-dry run in the same transaction as prune, independently of
    `interval_hours`.

    `warn_size_mb`: parsed/validated from old configs but NOT consumed — no
    code in src/ reads it and no size warning is enforced. The dashboard shows
    the live DB size independently. Defaults to 0 (off).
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
    filters: list[str] = dataclasses.field(default_factory=list)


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


def resolve_db_path(
    config: dict | None,
    override: str | None = None,
) -> str:
    """Resolve the SQLite DB path used by CLI, daemon, RunTracker and Pipeline.

    Precedence:
    1. ``override`` (the CLI ``--db-path`` flag / web manual-run argument),
       resolved to an absolute path against the current working directory.
    2. ``database.path`` from the loaded config, resolved against the project
       root (the directory containing ``src/``) when relative — matching
       ``Pipeline._db_path`` so the tracker and pipeline always open the same
       file.
    3. The default ``<project_root>/data/jobs.db``.

    Always returns an absolute path string so a relative path can never be
    interpreted differently by two components with different working dirs.
    """
    if override:
        return str(Path(override).expanduser().resolve())
    raw = "data/jobs.db"
    if isinstance(config, dict):
        database = config.get("database")
        if isinstance(database, dict):
            candidate = database.get("path")
            if candidate:
                raw = str(candidate)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return str(path.resolve())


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
    filters = normalize_filters(config.get("filters"))
    ai_endpoint = config.get("ai", {}).get("endpoint", "")
    ai_api_key = _resolve_api_key(config.get("ai", {}))
    database = _build_database_config(config.get("database", {}) or {})

    if desired_gics and not no_ai and not ai_endpoint:
        raise ValueError("desired_gics is set but ai.endpoint is empty — cannot classify GICS")
    ai_section = config.get("ai", {}) if isinstance(config.get("ai"), dict) else {}
    raw_enrich_batch = ai_section.get("enrich_batch_size", 5)
    if raw_enrich_batch not in (None, ""):
        try:
            enrich_batch_size = int(raw_enrich_batch)
        except (TypeError, ValueError):
            raise ValueError(
                f"ai.enrich_batch_size must be an integer 1..50 (got {raw_enrich_batch!r})"
            ) from None
        if enrich_batch_size < 1 or enrich_batch_size > 50:
            raise ValueError(
                f"ai.enrich_batch_size must be between 1 and 50 (got {enrich_batch_size})"
            )

    return ValidatedConfig(
        desired_gics=desired_gics,
        reject_words=reject_words,
        ai_endpoint=ai_endpoint,
        ai_api_key=ai_api_key,
        no_ai=no_ai,
        database=database,
        filters=filters,
    )


def validate_classification_config(config: dict) -> ClassificationConfig:
    """Parse the legacy ``classification`` tunables defensively.

    The returned values are NOT consumed by the pipeline (see
    ClassificationConfig). This function exists so an existing config.yaml
    that still contains `classification.*` loads without error; missing keys
    fall back to the historical defaults.
    """
    return ClassificationConfig(
        description_max_chars=int(_get(config, 'classification.description_max_chars', 1500)),
        confidence_threshold=float(_get(config, 'classification.confidence_threshold', 0.4)),
        reclassify_unknowns=bool(_get(config, 'classification.reclassify_unknowns', False)),
    )
