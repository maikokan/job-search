# tests/job_search/test_cli.py
from pathlib import Path

from src.cli import load_config


def test_load_config_from_project_root(tmp_path, monkeypatch):
    """Config loaded from project root config.yaml."""
    # Write config to actual project root (app_dir derived from __file__ points there)
    project_root = Path('/opt/job-search')
    config_file = project_root / 'config.yaml'

    # Backup existing config if present
    backup = None
    if config_file.exists():
        backup = config_file.read_text()

    try:
        config_content = {
            'search': {'terms': ['foo']},
            'ai': {'classify_batch_size': 7},
        }
        import yaml
        config_file.write_text(yaml.dump(config_content))

        cfg = load_config()
        assert cfg['search']['terms'] == ['foo']
        assert cfg['ai']['classify_batch_size'] == 7
    finally:
        # Restore backup or remove test config
        if backup is not None:
            config_file.write_text(backup)
        elif config_file.exists():
            config_file.unlink()


def test_backfill_flag_passed_to_pipeline(monkeypatch, tmp_path):
    """--backfill flag sets Pipeline.backfill=True."""
    import sys

    from src.cli import main

    captured = {}

    class FakePipeline:
        def __init__(self, config, validated, no_ai=False, dry_run=False, backfill=False):
            captured['backfill'] = backfill
            captured['no_ai'] = no_ai
            captured['dry_run'] = dry_run

        def run(self):
            captured['run_called'] = True

    monkeypatch.setattr('src.cli.Pipeline', FakePipeline)
    monkeypatch.setattr('src.cli.validate_config', lambda c, no_ai: None)
    monkeypatch.setattr('src.cli.load_config', lambda path=None: {'ai': {}, 'database': {'path': str(tmp_path / 'jobs.db')}})

    test_argv = ['job-search', '--backfill', '--config', 'whatever']
    monkeypatch.setattr(sys, 'argv', test_argv)

    main()

    assert captured['backfill'] is True
    assert captured['run_called'] is True


def test_backfill_flag_default_off(monkeypatch, tmp_path):
    """Without --backfill, Pipeline.backfill defaults to False."""
    import sys

    from src.cli import main

    captured = {}

    class FakePipeline:
        def __init__(self, config, validated, no_ai=False, dry_run=False, backfill=False):
            captured['backfill'] = backfill

        def run(self):
            pass

    monkeypatch.setattr('src.cli.Pipeline', FakePipeline)
    monkeypatch.setattr('src.cli.validate_config', lambda c, no_ai: None)
    monkeypatch.setattr('src.cli.load_config', lambda path=None: {'ai': {}, 'database': {'path': str(tmp_path / 'jobs.db')}})

    test_argv = ['job-search', '--config', 'whatever']
    monkeypatch.setattr(sys, 'argv', test_argv)

    main()

    assert captured['backfill'] is False


# --- v2 end-to-end: api_key_env resolution through load_config + validate_config ---

def test_real_config_yaml_uses_env_var_for_api_key(monkeypatch, tmp_path):
    """The actual config.yaml on disk must not contain a literal sk-... key.

    This is the security regression guard: if anyone reintroduces a literal
    API key in config.yaml, this test fails.
    """
    project_root = Path('/opt/job-search')
    config_text = (project_root / 'config.yaml').read_text()
    assert 'sk-' not in config_text, (
        "config.yaml must not contain a literal API key. "
        "Use api_key_env: <ENV_VAR_NAME> and put the key in .env."
    )


def test_load_config_then_validate_resolves_env_api_key(monkeypatch, tmp_path):
    """load_config + validate_config end-to-end: api_key_env resolves from environ."""
    project_root = Path('/opt/job-search')
    config_file = project_root / 'config.yaml'
    backup = config_file.read_text()

    try:
        config_content = {
            'ai': {
                'endpoint': 'http://x',
                'api_key_env': 'ULW_TEST_API_KEY',
                'classify_batch_size': 5,
                'enrich_batch_size': 5,
            },
            'desired_gics': [],
            'reject_words': [],
        }
        import yaml
        config_file.write_text(yaml.dump(config_content))

        monkeypatch.setenv('ULW_TEST_API_KEY', 'sk-end-to-end-test')
        cfg_dict = load_config()
        from src.config import validate_config
        validated = validate_config(cfg_dict, no_ai=False)
        assert validated.ai_api_key == 'sk-end-to-end-test'
    finally:
        config_file.write_text(backup)
