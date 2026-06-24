# Job Search

Job scraping with GICS classification, AI enrichment, and Telegram notifications.

## Usage

### Quick start

```bash
# Run the full pipeline (scrape → classify → enrich → notify)
uv run job-search run

# Run with options
uv run job-search run --hours-old 48 --no-ai
uv run job-search run --max-llm-calls 100
```

### All subcommands

```bash
job-search run [options]      # Full pipeline (default)
job-search status [--format json|table]  # Last run summary + totals
job-search serve [--host 127.0.0.1 --port 8185]  # Web UI daemon
job-search migrate schema     # Apply DB schema migrations
job-search migrate config     # Migrate config.yaml secrets to .env
```

### Options for `run`

| Flag | Description |
|------|-------------|
| `--config PATH` | Custom config file path |
| `--hours-old N` | Max job age in hours |
| `--limit N` | Results per search term |
| `--no-ai` | Skip AI classification (scrape + store only) |
| `--dry-run` | Run without writing to DB |
| `--backfill` | Re-classify active jobs with NULL gics_code |
| `--max-llm-calls N` | Cap total LLM calls per run (0 = no cap) |

## Configuration

Edit `config.yaml` to customize search terms, locations, GICS codes, etc.

Edit `profile.yaml` to describe your target roles, locations, and interests — this is the single knob for pivoting the LLM's judgment without code changes.

API keys and Telegram secrets live in `.env` (gitignored). See `.env.example` for the template. Run `job-search migrate config` to split existing secrets from `config.yaml` into `.env`.

## Web UI

```bash
# Start the browse/replay daemon
uv run job-search serve            # default port 8185, http://127.0.0.1:8185
uv run job-search serve --port 9000  # custom port
```

The web UI runs at `http://127.0.0.1:8185` by default. A **left sidebar** is consistent across every page and contains:

- **Jobs** (`/`) — active jobs list with pretty dates, status badges, and title truncation
- **Dashboard** (`/ui`) — last-run summary cards (last run, jobs scraped, new, LLM calls, rejected, uncertain) and recent-runs table
- **Runs** (`/runs`) — full run history with status badges (green `ok` / red `error` / blue pulsing `running`)
- **Settings** (`/settings`) — quick-settings form + raw textareas for `config.yaml` and `profile.yaml`

The sidebar footer shows the total job count from the DB. On mobile (< 720px) the sidebar collapses to a top bar.

### Manual run / stop

Click **Run now** in the sidebar to spawn a `jobsearch run` subprocess. The button flips to **Stop** while running, and a pulsing banner appears on the dashboard. Click **Stop** to terminate the process group (SIGTERM, then SIGKILL after 5s if needed).

### Quick settings form

`/settings` has a structured form for the 12 most-tweaked config values:

- `ai.model`, `ai.endpoint`
- `search.terms`, `search.locations` (one per line)
- `search.hours_old`, `search.results_per_term`, `search.is_remote`
- `classification.confidence_threshold`, `classification.description_max_chars`
- `reject_words`, `desired_gics` (one per line)
- `database.retention_days`

Save rewrites `config.yaml` from scratch — **comments will be lost**. Use the raw editor below the quick form to preserve comments.

### Pretty dates

Datetime fields render as `2024-06-01 10:30` instead of the full ISO string `2024-06-01T10:30:00.000000`.

### "Is the DB / config auto-migrated?"

- **DB schema**: yes — `setup_database()` runs on every `serve` startup and applies pending migrations automatically.
- **Config**: no — run `jobsearch migrate config` once after upgrading to split secrets from `config.yaml` into `.env`.

## Cron Setup

```bash
0 */4 * * * cd /opt/job-search && uv run job-search run >> /var/log/job-search.log 2>&1
```

## Architecture

- **scrape.py** — LinkedIn scraping via python-jobspy
- **classification_models.py** — Pydantic Verdict/Decision models + vote aggregator
- **multi_pass.py** — Multi-pass LLM caller (N sequential calls with different seeds)
- **orchestrate.py** — Orchestrator: classify → aggregate → persist → update jobs
- **db.py** — SQLite storage (jobs, verdicts, decisions, runs)
- **observability.py** — RunTracker (per-run metrics + consecutive-failure alerting)
- **serve.py** — FastAPI browse/replay daemon
- **profile.py** — Profile.yaml loader + soft validation
- **pipeline.py** — WIP pipeline (legacy, to be refactored)

## Testing

```bash
uv run pytest                    # All 241 tests
uv run pytest tests/test_golden.py  # Golden fixtures only
uv run ruff check src/           # Lint
uv run mypy src/                 # Type check
```
