#!/usr/bin/env python3
"""One-shot migration: split config.yaml secrets into .env, create profile.yaml template.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#3.1

Reads the current config.yaml, extracts the AI API key into .env (if present
and not already an env-var reference), and creates a profile.yaml template
if one doesn't exist. Backs up config.yaml to config.yaml.bak.<timestamp>.

Idempotent: safe to run multiple times. Subsequent runs are no-ops unless
config.yaml still contains a literal API key.

Usage:
    uv run python scripts/migrate_config.py [--dry-run]
"""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml


def _load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)  # type: ignore[no-any-return]


def _has_literal_api_key(config: dict) -> bool:
    """Return True if config.yaml contains a literal sk-... API key."""
    ai_section = config.get("ai", {})
    api_key = ai_section.get("api_key", "")
    return isinstance(api_key, str) and api_key.startswith("sk-")


def _has_env_var_ref(config: dict) -> bool:
    """Return True if config.yaml already references an env var for the API key."""
    ai_section = config.get("ai", {})
    return "api_key_env" in ai_section


def migrate_env(project_root: Path, config: dict, *, dry_run: bool = False) -> bool:
    """Extract the literal API key from config into .env. Returns True if changes made."""
    if not _has_literal_api_key(config) or _has_env_var_ref(config):
        return False

    api_key = config["ai"]["api_key"]
    env_path = project_root / ".env"
    env_content = ""
    if env_path.exists():
        env_content = env_path.read_text(encoding="utf-8")

    # Check if the key is already in .env
    if "OPENAI_API_KEY" in env_content:
        return False

    line = f"OPENAI_API_KEY={api_key}\n"
    if not dry_run:
        with open(env_path, "a") as f:
            f.write(line)
        print(f"  Wrote OPENAI_API_KEY to {env_path}")
    else:
        print(f"  [dry-run] Would write OPENAI_API_KEY to {env_path}")

    # Update config.yaml to reference the env var
    config["ai"].pop("api_key", None)
    config["ai"]["api_key_env"] = "OPENAI_API_KEY"

    if not dry_run:
        config_path = project_root / "config.yaml"
        # Backup
        backup = config_path.parent / f"config.yaml.bak.{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        shutil.copy2(config_path, backup)
        print(f"  Backed up config.yaml to {backup}")
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        print("  Updated config.yaml: replaced api_key with api_key_env")
    else:
        print("  [dry-run] Would update config.yaml: replace api_key with api_key_env")

    return True


def migrate_profile(project_root: Path, *, dry_run: bool = False) -> bool:
    """Create profile.yaml if it doesn't exist. Returns True if changes made."""
    profile_path = project_root / "profile.yaml"
    if profile_path.exists():
        return False

    template = """\
# Profile: user's job-search preferences.
# See src/profile.py for what the soft validator checks.
finance:
  locations:
    - Hong Kong
  role_types:
    - investment banking analyst
    - private equity intern
    - asset management
    - equity research
  narrative: |
    I am a finance student seeking an investment banking or private equity
    summer analyst role in Hong Kong. I am interested in M&A, capital
    markets, and leveraged finance.
"""
    if not dry_run:
        profile_path.write_text(template, encoding="utf-8")
        print(f"  Created {profile_path}")
    else:
        print(f"  [dry-run] Would create {profile_path}")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate config.yaml secrets to .env")
    parser.add_argument("--dry-run", action="store_true", help="Show what would change without writing")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / "config.yaml"

    if not config_path.exists():
        print("No config.yaml found, nothing to migrate.")
        sys.exit(0)

    config = _load_config(config_path)
    changed = False

    print("Migrating API key...")
    changed |= migrate_env(project_root, config, dry_run=args.dry_run)

    print("Ensuring profile.yaml exists...")
    changed |= migrate_profile(project_root, dry_run=args.dry_run)

    if not changed:
        print("Nothing to migrate — config is already up to date.")
    else:
        print("Migration complete.")


if __name__ == "__main__":
    main()
