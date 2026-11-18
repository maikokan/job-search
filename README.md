# job-search

Scrapes LinkedIn via `python-jobspy`, classifies each job's company against GICS codes using an LLM, gates by role relevance, and notifies on Telegram. Runs as a long-lived daemon with a built-in scheduler and web UI.

## Setup

```bash
uv sync
cp .env.example .env   # then fill OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CRON_CHANNEL
```

Requires an LLM proxy at `localhost:20128`. Config lives in `config.yaml` under `ai.endpoint`.

## Commands

```bash
uv run job-search daemon                   # start daemon (scheduler + web UI on :8185)
uv run job-search run                      # one-shot pipeline run
uv run job-search run --no-ai --dry-run    # scrape + filter only, no LLM/Telegram
uv run job-search run --max-llm-calls N    # cap LLM usage per run
uv run job-search status                   # last run summary + DB totals
uv run job-search migrate schema           # run DB schema migrations
```

## Scheduler

Built into the daemon. Clock-aligned every 4 hours: `00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC`. Skips a slot if the previous run is still in flight.

## Config files

| File | Purpose |
|---|---|
| `config.yaml` | Search terms, locations, reject words, desired GICS codes, thresholds, scheduler interval |
| `profile.yaml` | LLM behavior pivots (parent vs. subsidiary GICS preference, etc.) |
| `.env` | Secrets — never commit this |
| `src/gics.py`, `src/relevance.py` | LLM prompts live here, not in config |

## Directory layout

```
├── config.yaml
├── profile.yaml
├── pyproject.toml
├── uv.lock
├── .env
├── data/
│   ├── jobs.db                 # SQLite — gitignored
│   └── gics_reference.csv     # GICS sector → industry lookup
└── src/
    ├── daemon.py               # primary runtime (scheduler + web UI)
    ├── cli.py                  # subcommand dispatch
    ├── pipeline.py             # thin orchestrator: scrape → classify → enrich → notify
    ├── orchestrate.py          # multi-pass LLM classification
    ├── gics.py                 # GICS classification + LLM prompt
    ├── relevance.py            # role-relevance gating + LLM prompt
    ├── telegram.py             # notification sender
    ├── db.py                   # schema + migrations
    └── ...
```

## Database

SQLite at `data/jobs.db`. Single writer (daemon pipeline) + read-only web UI at `:8081` (`sqlite-web`). Schema v2; migrations auto-run on startup.

## Pipeline

`scrape` → `reject-word/location filter` → `GICS classify (multi-pass + aggregator)` → `role-relevance gate` → `enrich` → `Telegram` (matches sent immediately, UNKNOWNs batched into a daily digest).
