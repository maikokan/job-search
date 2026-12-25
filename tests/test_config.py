import pytest

from src.config import validate_config


def test_empty_desired_gics_no_ai_allowed():
    """No desired_gics, no AI — should pass (no filtering)."""
    cfg = validate_config({"desired_gics": [], "ai": {"endpoint": ""}}, no_ai=False)
    assert cfg.desired_gics == []

def test_empty_desired_gics_with_ai_ok():
    """No desired_gics but AI configured — should pass."""
    cfg = validate_config({"desired_gics": [], "ai": {"endpoint": "http://localhost:20128"}}, no_ai=False)
    assert cfg.ai_endpoint == "http://localhost:20128"

def test_desired_gics_with_no_ai_skips_validation():
    """desired_gics set, --no-ai flag, no AI config — should pass (GICS filter skipped)."""
    cfg = validate_config({"desired_gics": ["40101010"], "ai": {"endpoint": ""}}, no_ai=True)
    assert cfg.no_ai
    assert cfg.desired_gics == [40101010]

def test_desired_gics_with_empty_ai_raises():
    """desired_gics set, no --no-ai flag, no AI config — should error."""
    with pytest.raises(ValueError, match=r"ai\.endpoint is empty"):
        validate_config({"desired_gics": ["40101010"], "ai": {"endpoint": ""}}, no_ai=False)

def test_desired_gics_with_ai_endpoint_ok():
    """desired_gics set, AI endpoint configured — should pass."""
    cfg = validate_config({"desired_gics": ["40101010"], "ai": {"endpoint": "http://localhost:20128"}}, no_ai=False)
    assert cfg.desired_gics == [40101010]
    assert cfg.ai_endpoint == "http://localhost:20128"

@pytest.mark.xfail(
    strict=False,
    reason="ValidatedConfig.rejected_gics was removed; rejected_gics is no "
           "longer parsed and desired_gics is preference context, not a gate",
)
def test_rejected_gics_extracted():
    """rejected_gics should be parsed as integers."""
    cfg = validate_config({"rejected_gics": ["40301020", "40301010"]}, no_ai=True)
    assert cfg.rejected_gics == [40301020, 40301010]

def test_reject_words_preserved():
    """reject_words should be passed through."""
    cfg = validate_config({"reject_words": ["Senior", "Lead"]}, no_ai=True)
    assert cfg.reject_words == ["Senior", "Lead"]

def test_empty_reject_words():
    """Empty reject_words is valid."""
    cfg = validate_config({"reject_words": []}, no_ai=True)
    assert cfg.reject_words == []


# --- v2 env-based secrets ---------------------------------------------------

def test_api_key_env_resolves_from_environ(monkeypatch):
    """api_key_env: VAR should resolve from os.environ, not config.yaml."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-from-env")
    cfg = validate_config(
        {"ai": {"endpoint": "http://x", "api_key_env": "OPENAI_API_KEY"}},
        no_ai=False,
    )
    assert cfg.ai_api_key == "sk-test-from-env"


def test_api_key_env_missing_raises(monkeypatch):
    """If api_key_env is set but env var is absent, raise a clear error."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        validate_config(
            {"ai": {"endpoint": "http://x", "api_key_env": "OPENAI_API_KEY"}},
            no_ai=False,
        )


def test_api_key_literal_still_supported_for_backcompat():
    """Literal api_key in config still works (backward compat with tests)."""
    cfg = validate_config(
        {"ai": {"endpoint": "http://x", "api_key": "sk-literal"}},
        no_ai=False,
    )
    assert cfg.ai_api_key == "sk-literal"


def test_parse_n_passes_default_and_clamp():
    from src.config import DEFAULT_N_PASSES, parse_n_passes

    assert parse_n_passes({}) == DEFAULT_N_PASSES
    assert parse_n_passes({"classification": {"n_passes": 1}}) == 1
    assert parse_n_passes({"classification": {"n_passes": "2"}}) == 2
    # Bad values fall back to the default instead of taking the daemon down.
    assert parse_n_passes({"classification": {"n_passes": 0}}) == DEFAULT_N_PASSES
    assert parse_n_passes({"classification": {"n_passes": 99}}) == DEFAULT_N_PASSES
    assert parse_n_passes({"classification": {"n_passes": "x"}}) == DEFAULT_N_PASSES


def test_parse_batch_size_default_and_clamp():
    from src.config import DEFAULT_BATCH_SIZE, parse_batch_size

    assert parse_batch_size({}) == DEFAULT_BATCH_SIZE
    assert parse_batch_size({"classification": {"batch_size": 5}}) == 5
    assert parse_batch_size({"classification": {"batch_size": "3"}}) == 3
    assert parse_batch_size({"classification": {"batch_size": 30}}) == 30
    assert parse_batch_size({"classification": {"batch_size": 50}}) == 50
    assert parse_batch_size({"classification": {"batch_size": 0}}) == DEFAULT_BATCH_SIZE
    assert parse_batch_size({"classification": {"batch_size": 99}}) == DEFAULT_BATCH_SIZE
    assert parse_batch_size({"classification": {"batch_size": "x"}}) == DEFAULT_BATCH_SIZE


def test_api_key_env_takes_precedence_over_literal(monkeypatch):
    """When both api_key_env and api_key are set, env wins."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    cfg = validate_config(
        {
            "ai": {
                "endpoint": "http://x",
                "api_key": "sk-should-be-ignored",
                "api_key_env": "OPENAI_API_KEY",
            }
        },
        no_ai=False,
    )
    assert cfg.ai_api_key == "sk-from-env"


# --- DB path resolution (CLI + daemon share config.py) ---------------------


def test_resolve_db_path_relative_config_resolves_against_project_root():
    from pathlib import Path

    from src.config import resolve_db_path

    root = Path(__file__).resolve().parent.parent.resolve()
    assert resolve_db_path({"database": {"path": "data/jobs.db"}}) == str(
        root / "data" / "jobs.db"
    )


def test_resolve_db_path_absolute_config_is_preserved(tmp_path):
    from src.config import resolve_db_path

    target = tmp_path / "custom.db"
    assert resolve_db_path({"database": {"path": str(target)}}) == str(
        target.resolve()
    )


def test_resolve_db_path_override_wins_and_is_absolute(tmp_path, monkeypatch):
    from src.config import resolve_db_path

    monkeypatch.chdir(tmp_path)
    cfg = {"database": {"path": "/somewhere/from_config.db"}}
    assert resolve_db_path(cfg, "override.db") == str(
        (tmp_path / "override.db").resolve()
    )


def test_resolve_db_path_defaults_to_project_root_data_jobs_db():
    from pathlib import Path

    from src.config import resolve_db_path

    root = Path(__file__).resolve().parent.parent.resolve()
    assert resolve_db_path({}) == str(root / "data" / "jobs.db")
    assert resolve_db_path(None) == str(root / "data" / "jobs.db")


def test_application_config_default_and_zero_disable():
    cfg = validate_config({}, no_ai=True)
    assert cfg.database.prune.application.ghosted_after_days == 30
    cfg0 = validate_config(
        {"database": {"application": {"ghosted_after_days": 0}}}, no_ai=True
    )
    assert cfg0.database.prune.application.ghosted_after_days == 0


def test_invalid_enrich_batch_size_raises_validation_error():
    import pytest

    with pytest.raises(ValueError, match="enrich_batch_size"):
        validate_config(
            {"ai": {"endpoint": "http://x", "enrich_batch_size": "many"}},
            no_ai=True,
        )
