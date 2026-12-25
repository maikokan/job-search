"""Database operations for job scraping."""
import datetime
import hashlib
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def job_id(url: str) -> str:
    """Deterministic ID for dedup — based on URL only."""
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def _normalize_company_key(name: str | None) -> str:
    """Normalize a company name to a dedup key.

    - None / empty / whitespace -> '' (caller MUST skip empty).
    - Lowercase, strip leading/trailing whitespace.
    - Drop punctuation: . , : ; ' " ` & / \\ ( ) [ ] { } ! ? @
    - Collapse internal whitespace to single space.
    - Length-cap at 64 chars.
    """
    if not name:
        return ""
    s = name.strip().lower()
    # Drop punctuation, keep word chars, whitespace, ampersand and hyphen.
    s = re.sub(r"[^\w\s&-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:64]


# Company and schema_version timestamps are stored in UTC using SQLite's
# datetime('now') shape: 'YYYY-MM-DD HH:MM:SS'. Earlier builds mixed this
# with naive-local Python datetime.now().isoformat() values ('...T...').
DB_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Return the column names of `table` (empty set if it does not exist)."""
    return {
        str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _utc_now_db() -> str:
    """Current UTC time in the same format as SQLite datetime('now')."""
    return datetime.datetime.now(datetime.timezone.utc).strftime(DB_TIMESTAMP_FORMAT)


def _normalize_utc_timestamp(value: object) -> str | None:
    """Normalize a stored timestamp to UTC 'YYYY-MM-DD HH:MM:SS', or None.

    Values already in SQLite datetime('now') shape (space separator) are
    treated as UTC and normalized lexically. Legacy Python
    datetime.now().isoformat() values used a 'T' separator and were naive
    local time; those are converted from local time to UTC. Unparseable
    input returns None so callers can fall back.
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if " " in s and "T" not in s:
        try:
            parsed = datetime.datetime.strptime(s, DB_TIMESTAMP_FORMAT)
        except ValueError:
            return None
        return parsed.strftime(DB_TIMESTAMP_FORMAT)
    try:
        dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        # Legacy naive local timestamp.
        dt = dt.astimezone()
    return dt.astimezone(datetime.timezone.utc).strftime(DB_TIMESTAMP_FORMAT)


def resolve_canonical_company_id(conn: sqlite3.Connection, company_id: int) -> int:
    """Follow companies.merged_into_id chains to the active canonical company id.

    Used by the alias fast path, store_job, and migrations so a soft-deleted
    merge source can never be returned as a company id. A cycle (corrupt data)
    or dangling parent stops the walk at the last valid row instead of looping;
    a warning is logged for a cycle.
    """
    current = int(company_id)
    last_valid = current
    seen: set[int] = set()
    while True:
        if current in seen:
            logger.warning(
                "company %s has a merged_into_id cycle; stopping at %s",
                company_id,
                current,
            )
            return current
        seen.add(current)
        row = conn.execute(
            "SELECT merged_into_id FROM companies WHERE id = ?",
            (current,),
        ).fetchone()
        if row is None:
            return last_valid
        last_valid = current
        merged_into = row[0]
        if merged_into is None:
            return current
        current = int(merged_into)


def company_key_for_id(conn: sqlite3.Connection, company_id: int) -> str | None:
    """Return canonical companies.key for a company id, or None if missing."""
    row = conn.execute(
        "SELECT key FROM companies WHERE id = ?", (company_id,)
    ).fetchone()
    if row is None:
        return None
    return str(row[0])


def upsert_company(conn: sqlite3.Connection, name: str, job_id: str | None = None) -> int | None:
    """Look up or insert a company by normalized key.

    Returns the active canonical ``companies.id``, or None if ``name`` is
    empty/unnormalizable.

    Resolution order:
      1. ``company_aliases.raw_name == name``: follow any ``merged_into_id``
         chain (``resolve_canonical_company_id``) and repoint the alias at the
         canonical row if needed. This prevents an alias created before a v8
         merge from routing new scrapes back to the soft-deleted variant.
      2. Normalized key already exists: follow a merge chain if that row was
         merged (record ``name`` as an alias to the canonical parent); update
         the existing row otherwise.
      3. Auto-alias: an existing active company's key (length >= 3) is a
         prefix of the candidate's normalized key. Uses ``substr`` rather than
         LIKE so ``_``/``%`` inside keys are literals, not wildcards.
      4. Insert a new company row.

    ``scrape_count`` counts distinct job postings observed for the canonical
    company. When ``job_id`` is provided (``store_job`` passes the job's
    deterministic id) and that job row already exists, re-storing a duplicate
    URL does not increment the counter. Direct callers that omit ``job_id``
    count every call as an observation. The alias fast path increments exactly
    like the other new-observation paths. ``last_seen_at`` is always refreshed
    in UTC ``YYYY-MM-DD HH:MM:SS`` form; ``first_seen_at`` is set once on
    insert and both are written with SQLite's UTC ``datetime('now')``.

    Persists both ``key`` (dedup column) and ``normalized_name`` (search+merge
    surface). Callers that need the canonical dedup key should read
    ``company_key_for_id(conn, returned_id)``.
    """
    if not name:
        return None

    # Only count a new posting observation. A duplicate store_job (same job id
    # already in jobs) still refreshes last_seen_at but not scrape_count.
    increment = 1
    if job_id is not None:
        existing_job = conn.execute(
            "SELECT 1 FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if existing_job is not None:
            increment = 0

    last_seen_expr = (
        "CASE WHEN first_seen_at IS NOT NULL "
        "AND first_seen_at > datetime('now') "
        "THEN first_seen_at ELSE datetime('now') END"
    )

    def _touch(cid: int) -> None:
        if increment:
            conn.execute(
                f"UPDATE companies SET last_seen_at = {last_seen_expr}, "
                "scrape_count = scrape_count + 1 WHERE id = ?",
                (cid,),
            )
        else:
            conn.execute(
                f"UPDATE companies SET last_seen_at = {last_seen_expr} "
                "WHERE id = ?",
                (cid,),
            )

    # Alias check first — wins over normalization.
    alias = conn.execute(
        "SELECT company_id FROM company_aliases WHERE raw_name = ?", (name,)
    ).fetchone()
    if alias:
        alias_cid = int(alias[0])
        cid = resolve_canonical_company_id(conn, alias_cid)
        if cid != alias_cid:
            conn.execute(
                "UPDATE company_aliases SET company_id = ? WHERE raw_name = ?",
                (cid, name),
            )
        _touch(cid)
        return cid

    # Normal path: upsert by normalized key.
    key = _normalize_company_key(name)
    if not key:
        return None

    # Auto-alias: if an existing company's normalized key (length>=3) is
    # a prefix of the candidate's normalized key, treat the candidate as a
    # variant of that existing company. Prevents e.g. "AIA Hong Kong and
    # Macau" from creating a new company row that bypasses a block on "AIA".
    # Longest-match wins to avoid premature short-prefix collisions. The
    # status != 'merged' guard avoids matching soft-deleted merge sources.
    # substr(..., length(key)) = key treats '_' and '%' in keys literally;
    # LIKE treated '_' as a single-character wildcard (a_b matched axb).
    existing = conn.execute(
        "SELECT id, key FROM companies "
        "WHERE status != 'merged' AND length(key) >= 3 "
        "AND substr(?, 1, length(key)) = key AND key != ? "
        "ORDER BY length(key) DESC LIMIT 1",
        (key, key),
    ).fetchone()
    if existing:
        existing_cid = int(existing[0])
        cid = resolve_canonical_company_id(conn, existing_cid)
        # Write the scraper's raw name as an alias so future scrapes hit
        # the alias fast-path above instead of re-running prefix matching.
        conn.execute(
            "INSERT INTO company_aliases (raw_name, company_id) VALUES (?, ?) "
            "ON CONFLICT(raw_name) DO UPDATE SET company_id = excluded.company_id",
            (name, cid),
        )
        _touch(cid)
        return cid

    # Key may already exist as a soft-deleted (merged) company row. Never
    # return or mutate that row as if active; redirect to its canonical parent.
    row = conn.execute(
        "SELECT id, status FROM companies WHERE key = ?", (key,)
    ).fetchone()
    if row is not None:
        row_id = int(row[0])
        status = row[1]
        if status == "merged":
            canonical_id = resolve_canonical_company_id(conn, row_id)
            if canonical_id != row_id:
                conn.execute(
                    "INSERT INTO company_aliases (raw_name, company_id) VALUES (?, ?) "
                    "ON CONFLICT(raw_name) DO UPDATE SET company_id = excluded.company_id",
                    (name, canonical_id),
                )
                _touch(canonical_id)
                return canonical_id
        # Active row (or a broken merge row with no parent): update in place.
        if increment:
            conn.execute(
                f"UPDATE companies SET last_seen_at = {last_seen_expr}, "
                "scrape_count = scrape_count + 1, name = ?, normalized_name = ? "
                "WHERE id = ?",
                (name, key, row_id),
            )
        else:
            conn.execute(
                f"UPDATE companies SET last_seen_at = {last_seen_expr}, "
                "name = ?, normalized_name = ? WHERE id = ?",
                (name, key, row_id),
            )
        return row_id

    conn.execute(
        """
        INSERT INTO companies (name, key, normalized_name, first_seen_at, last_seen_at, scrape_count)
        VALUES (?, ?, ?, datetime('now'), datetime('now'), ?)
        """,
        (name, key, key, increment),
    )
    row = conn.execute("SELECT id FROM companies WHERE key = ?", (key,)).fetchone()
    return int(row[0]) if row else None


def set_company_status(conn: sqlite3.Connection, company_id: int, action: str) -> bool:
    """Update company status based on allowed transitions.

    - 'star':   normal   → starred
    - 'unstar': starred  → normal
    - 'block':  normal|starred → blocked
    - 'unblock': blocked → normal

    Returns True if the transition was valid and applied, False otherwise.
    """
    valid_transitions = {
        "star": ("normal",),
        "unstar": ("starred",),
        "block": ("normal", "starred"),
        "unblock": ("blocked",),
    }
    target_status = {
        "star": "starred",
        "unstar": "normal",
        "block": "blocked",
        "unblock": "normal",
    }
    if action not in valid_transitions:
        return False
    allowed = valid_transitions[action]
    placeholders = ",".join("?" for _ in allowed)
    new_status = target_status[action]
    cur = conn.execute(
        f"UPDATE companies SET status = ? WHERE id = ? AND status IN ({placeholders})",
        (new_status, company_id, *allowed),
    )
    return cur.rowcount > 0


def setup_database(db_path: str | Path) -> sqlite3.Connection:
    """Create jobs DB + table if needed. Returns connection."""
    db_path = Path(db_path).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    # Enable foreign-key enforcement (SQLite default is OFF). This makes the
    # FK constraints on verdicts/decisions actually reject orphan inserts.
    # Per v0.1 spec "SQLite + Postgres portability": FK enforcement should
    # be the default behavior.
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute('''
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            title TEXT,
            company TEXT,
            location TEXT,
            url TEXT,
            job_type TEXT,
            is_remote INTEGER,
            description TEXT,
            summary TEXT,
            industry TEXT,
            gics_code INTEGER CHECK (gics_code IS NULL OR gics_code BETWEEN 0 AND 99999999),
            gics_confidence REAL CHECK (gics_confidence IS NULL OR (gics_confidence >= 0.0 AND gics_confidence <= 1.0)),
            fit_score REAL CHECK (fit_score IS NULL OR (fit_score >= 0.0 AND fit_score <= 10.0)),
            enriched_at TEXT,
            notified INTEGER DEFAULT 0 CHECK (notified IN (0, 1)),
            scraped_at TEXT,
            status TEXT DEFAULT 'unknown' CHECK (status IN ('approved', 'rejected', 'unknown')),
            rejection_reason TEXT,
            rejection_detail TEXT
        )
    ''')
    conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_scraped_at ON jobs(scraped_at DESC)")

    # Backwards-compat CHECK enforcement for DBs created before constraints
    # were added. CHECK constraints in CREATE TABLE only apply to fresh DBs
    # (CREATE TABLE IF NOT EXISTS won't add CHECKs to an existing table).
    # Triggers fire on INSERT/UPDATE and reject bad values, so we don't
    # have to rebuild the existing table.
    for trigger_sql in [
        # gics_code: 8-digit GICS sub-industry code (0..99,999,999) or NULL.
        # gics_code = 0 is the UNKNOWN_CODE sentinel defined in src/gics.py —
        # it represents "the LLM could not classify this company". This is a
        # hardcoded Python constant authorized in
        # docs/superpowers/specs/2026-06-19-always-classify-gics-design.md.
        '''
        CREATE TRIGGER IF NOT EXISTS jobs_gics_code_chk_ins
        BEFORE INSERT ON jobs
        FOR EACH ROW
        WHEN NEW.gics_code IS NOT NULL
         AND (NEW.gics_code < 0 OR NEW.gics_code > 99999999)
        BEGIN
            SELECT RAISE(ABORT, 'gics_code out of range');
        END
        ''',
        '''
        CREATE TRIGGER IF NOT EXISTS jobs_gics_code_chk_upd
        BEFORE UPDATE ON jobs
        FOR EACH ROW
        WHEN NEW.gics_code IS NOT NULL
         AND (NEW.gics_code < 0 OR NEW.gics_code > 99999999)
        BEGIN
            SELECT RAISE(ABORT, 'gics_code out of range');
        END
        ''',
        # gics_confidence: 0.0..1.0 or NULL
        '''
        CREATE TRIGGER IF NOT EXISTS jobs_gics_confidence_chk_ins
        BEFORE INSERT ON jobs
        FOR EACH ROW
        WHEN NEW.gics_confidence IS NOT NULL
         AND (NEW.gics_confidence < 0.0 OR NEW.gics_confidence > 1.0)
        BEGIN
            SELECT RAISE(ABORT, 'gics_confidence out of [0,1]');
        END
        ''',
        '''
        CREATE TRIGGER IF NOT EXISTS jobs_gics_confidence_chk_upd
        BEFORE UPDATE ON jobs
        FOR EACH ROW
        WHEN NEW.gics_confidence IS NOT NULL
         AND (NEW.gics_confidence < 0.0 OR NEW.gics_confidence > 1.0)
        BEGIN
            SELECT RAISE(ABORT, 'gics_confidence out of [0,1]');
        END
        ''',
        # fit_score: 0.0..10.0 or NULL
        '''
        CREATE TRIGGER IF NOT EXISTS jobs_fit_score_chk_ins
        BEFORE INSERT ON jobs
        FOR EACH ROW
        WHEN NEW.fit_score IS NOT NULL
         AND (NEW.fit_score < 0.0 OR NEW.fit_score > 10.0)
        BEGIN
            SELECT RAISE(ABORT, 'fit_score out of [0,10]');
        END
        ''',
        '''
        CREATE TRIGGER IF NOT EXISTS jobs_fit_score_chk_upd
        BEFORE UPDATE ON jobs
        FOR EACH ROW
        WHEN NEW.fit_score IS NOT NULL
         AND (NEW.fit_score < 0.0 OR NEW.fit_score > 10.0)
        BEGIN
            SELECT RAISE(ABORT, 'fit_score out of [0,10]');
        END
        ''',
    ]:
        conn.execute(trigger_sql)

    # Migrate: add new columns if upgrading from old schema
    import contextlib
    for col, coldef in [
        ('status', "TEXT DEFAULT 'active'"),
        ('rejection_reason', 'TEXT'),
        ('rejection_detail', 'TEXT'),
    ]:
        with contextlib.suppress(sqlite3.OperationalError):
            conn.execute(f'ALTER TABLE jobs ADD COLUMN {col} {coldef}')
    conn.commit()

    # Create index after column exists
    conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)")

    # Apply v2 schema additions (verdicts, decisions, runs, user_note columns).
    # Idempotent — safe to run on every setup.
    apply_v2_migrations(conn)

    return conn


# Current schema version. Bump when adding a new migration.
SCHEMA_VERSION = 14

# Must match src.observability.ORPHAN_RUN_TIMEOUT_MINUTES and
# src.serve._RUN_STALE_MINUTES (45 minutes).
_ORPHAN_RUN_TIMEOUT_MINUTES = 45


def apply_v2_migrations(conn: sqlite3.Connection) -> None:
    """Apply v2-v14 schema additions to an existing connection.

    Tables added:
      - verdicts: one row per (job, pass) — audit trail for every LLM call.
      - decisions: aggregated outcome per (job, prompt_version).
      - runs: pipeline run history (observability).
      - run_log: per-run structured event stream.
      - state: small key-value store.
      - companies / company_aliases: canonical company registry.
      - schema_version: tracks the current schema version.

    Columns added to jobs:
      - user_note, user_note_at: manual feedback loop.
      - company_id, company_key (v4), run_id (v7),
        application_status/applied_at/responded_at (v9), user_rating (v10),
        notified_at (v11), notification_pending (v12).

    Every version stamps itself in schema_version as it completes. Column
    additions for v4/v7/v9/v10/v11/v12/v13 are gated on BOTH the version stamp
    and PRAGMA table_info so a DB that is stamped but missing a column (hand
    patched, older build, partial restore) recovers on the next run. All
    operations are idempotent; safe to call on every setup, and a second call
    on an already-migrated DB is a no-op.

    Also adopts unfinished `runs` rows older than 45 minutes (matches the
    observability/serve stale-run convention) as orphaned; finished runs and
    rows that already carry an error are never touched. This is a small write,
    so callers that want a strictly read-only open should use a `mode=ro`
    SQLite URI instead of setup_database().
    """
    import contextlib

    # schema_version table — single-row tracker.
    conn.execute('''
        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
    ''')

    # verdicts — one row per (job, pass). UNIQUE prevents duplicate pass rows
    # when the same pass is replayed with the same prompt_version.
    conn.execute('''
        CREATE TABLE IF NOT EXISTS verdicts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            pass_number INTEGER NOT NULL,
            fit TEXT,
            fit_confidence REAL,
            role_relevant INTEGER,
            role_type TEXT,
            seniority TEXT,
            gics_code INTEGER,
            gics_confidence REAL,
            location_format_match INTEGER,
            reasoning TEXT,
            key_signals TEXT,
            red_flags TEXT,
            violated_filters TEXT,
            prompt_version TEXT NOT NULL,
            model TEXT NOT NULL,
            seed INTEGER,
            created_at TEXT NOT NULL,
            FOREIGN KEY (job_id) REFERENCES jobs(id),
            UNIQUE (job_id, pass_number, prompt_version)
        )
    ''')
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_verdicts_job_id ON verdicts(job_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_verdicts_prompt_version "
        "ON verdicts(prompt_version)"
    )

    # decisions — one row per (job, prompt_version) — what the pipeline acted on.
    conn.execute('''
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            model TEXT NOT NULL,
            outcome TEXT NOT NULL,
            aggregated_fit TEXT,
            aggregated_gics_code INTEGER,
            aggregated_role_relevant INTEGER,
            confidence REAL,
            rejection_reason TEXT,
            num_passes INTEGER,
            escalated INTEGER,
            violated_filters TEXT,
            aggregated_at TEXT NOT NULL,
            FOREIGN KEY (job_id) REFERENCES jobs(id),
            UNIQUE (job_id, prompt_version)
        )
    ''')
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_decisions_outcome ON decisions(outcome)"
    )

    # runs — pipeline run history for observability.
    conn.execute('''
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            scrape_ms INTEGER,
            classify_ms INTEGER,
            enrich_ms INTEGER,
            notify_ms INTEGER,
            jobs_scraped INTEGER,
            jobs_new INTEGER,
            llm_calls_made INTEGER,
            jobs_notified INTEGER,
            jobs_rejected INTEGER,
            jobs_uncertain INTEGER,
            error TEXT,
            config_snapshot TEXT
        )
    ''')
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_runs_started_at ON runs(started_at DESC)"
    )

    # run_log — per-run structured event + metric log.
    # Every row is tied to a run via run_id. The `type` column is a
    # dot-separated event code (e.g. 'scrape.term', 'llm.call',
    # 'classify.job', 'metric'). The `data` column is a JSON blob whose
    # shape varies by type.
    conn.execute('''
        CREATE TABLE IF NOT EXISTS run_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            elapsed_ms INTEGER NOT NULL,
            type TEXT NOT NULL,
            stage TEXT,
            message TEXT,
            data TEXT
        )
    ''')
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_run_log_run_id ON run_log(run_id, elapsed_ms)"
    )

    # Add user_note columns to jobs — manual feedback loop. Guard on actual
    # columns so repeated setup_database() calls are a true no-op.
    jobs_columns = _table_columns(conn, "jobs")
    for col, coldef in [
        ('user_note', 'TEXT'),
        ('user_note_at', 'TEXT'),
    ]:
        if col not in jobs_columns:
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(f'ALTER TABLE jobs ADD COLUMN {col} {coldef}')

    # v3 migration: status vocabulary change.
    # Old: 'active' (notified + approved), 'rejected', 'uncertain' (escalate/manual).
    # New: 'approved', 'rejected', 'unknown'.
    # Idempotent: UPDATE WHERE old_value is a no-op the second time through.
    conn.execute("UPDATE jobs SET status='approved' WHERE status='active'")
    conn.execute("UPDATE jobs SET status='unknown' WHERE status='uncertain'")

    # Adopt orphan runs: an unfinished runs row older than 45 minutes means
    # the process died mid-run without RunTracker.__exit__ running. The UI
    # would otherwise show it as 'running' until serve's stale window. The
    # threshold matches src.observability.ORPHAN_RUN_TIMEOUT_MINUTES (45m).
    #
    # Safe/conservative: only rows with finished_at IS NULL, error IS NULL, and
    # started_at older than the cutoff are touched. Finished rows are never
    # modified. Idempotent (a second pass matches nothing). Note the daemon
    # also calls src.observability.reconcile_orphan_runs separately.
    orphan_cutoff = (
        datetime.datetime.now()
        - datetime.timedelta(minutes=_ORPHAN_RUN_TIMEOUT_MINUTES)
    ).isoformat()
    conn.execute(
        "UPDATE runs "
        "SET error = 'orphaned: process exited without closing the run', "
        "    finished_at = COALESCE(finished_at, ?) "
        "WHERE finished_at IS NULL "
        "  AND error IS NULL "
        "  AND started_at IS NOT NULL "
        "  AND started_at < ?",
        (datetime.datetime.now().isoformat(), orphan_cutoff),
    )

    # Generic key-value state table. Used for prune interval bookkeeping
    # (`state.prune.last_run_at`). Idempotent; safe on every setup.
    init_state_table(conn)

    # Stamp v2 and v3 now that their (idempotent) work is done.
    #
    # These two stamps used to be missing, which meant `needs_v5` / `needs_v6`
    # below were permanently true and the v5/v6 blocks re-ran on EVERY
    # startup. v6 drops the `article` column, so on the second start its
    # unguarded `UPDATE ... WHERE article = 'blacklist'` ran against a table
    # that no longer had that column and raised
    # "OperationalError: no such column: article" - a fresh database worked
    # for exactly two startups and then the daemon could not start at all.
    # The live database only escaped this because it carries stamps written by
    # an older build. Stamp every version as it completes.
    # applied_at is always UTC SQLite datetime('now'): 'YYYY-MM-DD HH:MM:SS'.
    conn.executemany(
        "INSERT OR IGNORE INTO schema_version (version, applied_at) "
        "VALUES (?, datetime('now'))",
        [(2,), (3,)],
    )

    # v4 migration: companies table + company_id/company_key on jobs.
    # Check BEFORE recording v4 so we only run the backfill once, but also
    # gate on the actual tables/columns so a stamped-but-missing-column DB
    # recovers on the next setup_database().
    needs_v4 = conn.execute("SELECT 1 FROM schema_version WHERE version = 4").fetchone() is None
    jobs_columns = _table_columns(conn, "jobs")
    v4_missing_cols = not {"company_id", "company_key"} <= jobs_columns
    if needs_v4 or not _table_exists(conn, "companies") or v4_missing_cols:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS companies (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT    NOT NULL,
                key             TEXT    NOT NULL UNIQUE,
                scrape_count    INTEGER NOT NULL DEFAULT 0,
                first_seen_at   TEXT,
                last_seen_at    TEXT,
                created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
                normalized_name TEXT,
                status          TEXT    NOT NULL DEFAULT 'normal',
                merged_into_id  INTEGER REFERENCES companies(id) ON DELETE SET NULL
            )
        ''')
        # Add only missing columns to jobs. Fresh v4 databases get the final
        # base columns above; v6 adds nothing that already exists.
        jobs_columns = _table_columns(conn, "jobs")
        for col, coldef in [
            ('company_id', "INTEGER REFERENCES companies(id) ON DELETE SET NULL"),
            ('company_key', "TEXT"),
        ]:
            if col not in jobs_columns:
                with contextlib.suppress(sqlite3.OperationalError):
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {coldef}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_company_id ON jobs(company_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_company_key ON jobs(company_key)"
        )
        # Backfill: populate companies table from existing jobs and set
        # company_id / company_key on each job. Idempotent (INSERT OR IGNORE).
        _backfill_companies_v4(conn)
        # Record v4 so the v5 block below knows v4 has run.
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (4,),
        )

    # v5: company_aliases table + recompute scrape_count from live jobs.
    needs_v5 = conn.execute("SELECT 1 FROM schema_version WHERE version = 5").fetchone() is None
    if needs_v5:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS company_aliases (
                raw_name    TEXT PRIMARY KEY,
                company_id  INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE
            )
        ''')
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_company_aliases_company_id "
            "ON company_aliases(company_id)"
        )
        # Recompute scrape_count from live jobs for every company.
        # Idempotent — re-running just re-computes the same numbers.
        conn.execute(
            "UPDATE companies SET scrape_count = ("
            "SELECT COUNT(*) FROM jobs WHERE jobs.company_id = companies.id"
            ")"
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (5,),
        )
    else:
        # DB might have v5 recorded but still has zero scrape_counts
        # (e.g. upgraded from an earlier buggy state). Re-compute is cheap
        # and only fires when scrape_count for any row is 0 while jobs exist,
        # but we keep this branch a no-op to honor idempotency.
        pass

    # v6: status column + normalized_name + merged_into_id audit, rename
    # rejection_reason company_blacklisted → company_blocked, add status
    # CHECK triggers.
    needs_v6 = conn.execute("SELECT 1 FROM schema_version WHERE version = 6").fetchone() is None
    if needs_v6:
        _apply_v6_migration(conn)
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (6,),
        )

    # v7: jobs.run_id FK to runs + backfill. Gate on both the stamp and the
    # column so a stamped DB missing run_id recovers.
    needs_v7 = conn.execute("SELECT 1 FROM schema_version WHERE version = 7").fetchone() is None
    jobs_columns = _table_columns(conn, "jobs")
    if needs_v7 or "run_id" not in jobs_columns:
        if "run_id" not in jobs_columns:
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(
                    "ALTER TABLE jobs ADD COLUMN run_id INTEGER "
                    "REFERENCES runs(id) ON DELETE SET NULL"
                )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_run_id ON jobs(run_id)")
        # Backfill: assign each historical job to the most recent run whose
        # [started_at, finished_at] window contains scraped_at. ORDER BY
        # started_at DESC LIMIT 1 handles overlapping runs.
        conn.execute("""
            UPDATE jobs SET run_id = (
                SELECT id FROM runs
                WHERE scraped_at >= started_at
                  AND (finished_at IS NULL OR scraped_at <= finished_at)
                ORDER BY started_at DESC
                LIMIT 1
            )
            WHERE run_id IS NULL
        """)
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (7,),
        )

    # Consistency triggers removed (over-fired on reclassify path because
    # classify_and_persist writes decisions BEFORE updating jobs.gics_*).
    # Drop them unconditionally on every migration pass so already-migrated
    # DBs clean up any leftover triggers, and fresh DBs never create them.
    # `DROP TRIGGER IF EXISTS` is a no-op when the trigger doesn't exist.
    for trg in (
        "decisions_consistency_ins_gics",
        "decisions_consistency_ins_conf",
    ):
        conn.execute(f"DROP TRIGGER IF EXISTS {trg}")

    # v8: backfill jobs that leaked past the blocked-company gate, and
    # soft-delete variant company rows whose normalized key is a
    # prefix-variant of a blocked company's key. Leaked rows exist because
    # Pipeline.filter() runs before store_job attaches company_id, so a raw
    # name like "AIA Hong Kong and Macau" passed the key-only block gate and
    # its jobs were approved+notified while the canonical "AIA" row is
    # blocked.
    needs_v8 = conn.execute("SELECT 1 FROM schema_version WHERE version = 8").fetchone() is None
    if needs_v8:
        # v6's status CHECK triggers only allow normal|blocked|starred.
        # Extend them to allow 'merged' (soft-delete marker) BEFORE any
        # UPDATE below sets status='merged'. DROP IF EXISTS / CREATE is
        # idempotent on re-run.
        conn.execute("DROP TRIGGER IF EXISTS companies_status_chk_ins")
        conn.execute("DROP TRIGGER IF EXISTS companies_status_chk_upd")
        conn.execute(
            "CREATE TRIGGER companies_status_chk_ins BEFORE INSERT ON companies "
            "WHEN NEW.status NOT IN ('normal','blocked','starred','merged') "
            "BEGIN SELECT RAISE(ABORT, 'status must be normal|blocked|starred|merged'); END"
        )
        conn.execute(
            "CREATE TRIGGER companies_status_chk_upd BEFORE UPDATE ON companies "
            "WHEN NEW.status NOT IN ('normal','blocked','starred','merged') "
            "BEGIN SELECT RAISE(ABORT, 'status must be normal|blocked|starred|merged'); END"
        )

        # Walk every blocked company; for each, find sibling companies whose
        # normalized key starts with the blocked key but isn't itself
        # blocked/merged. Repoint their jobs to the blocked parent, repoint
        # every existing alias that referenced the variant, record an alias
        # for the variant's raw name, and soft-delete the variant via
        # merged_into_id (audit column — keep the row, other data may still
        # reference it). Rows may be plain tuples here (the migrate CLI path
        # opens the connection without a Row factory) — same dual-access
        # pattern as _apply_v6_migration.
        blocked_rows = conn.execute(
            "SELECT id, name, key FROM companies WHERE status = 'blocked'"
        ).fetchall()
        merged_count = 0
        for parent in blocked_rows:
            pid = parent[0] if isinstance(parent, tuple) else parent["id"]
            pkey = parent[2] if isinstance(parent, tuple) else parent["key"]
            if not pkey or len(pkey) < 3:
                continue
            # substr() instead of LIKE so '_'/'%' in a key are literal
            # characters, not SQL wildcards (blocked 'a_b' must not swallow
            # 'axb'). Match variant keys that begin with pkey.
            variants = conn.execute(
                "SELECT id, name FROM companies "
                "WHERE status NOT IN ('blocked','merged') "
                "AND key != ? AND substr(key, 1, length(?)) = ?",
                (pkey, pkey, pkey),
            ).fetchall()
            for v in variants:
                vid = int(v[0] if isinstance(v, tuple) else v["id"])
                vname = v[1] if isinstance(v, tuple) else v["name"]
                # Repoint jobs to the blocked parent.
                conn.execute(
                    "UPDATE jobs SET company_id = ?, company_key = ? WHERE company_id = ?",
                    (pid, pkey, vid),
                )
                # Any existing alias that pointed at the variant must follow
                # the merge to the blocked parent too.
                conn.execute(
                    "UPDATE company_aliases SET company_id = ? WHERE company_id = ?",
                    (pid, vid),
                )
                # Record/refresh the alias for future scrapes.
                conn.execute(
                    "INSERT INTO company_aliases (raw_name, company_id) VALUES (?, ?) "
                    "ON CONFLICT(raw_name) DO UPDATE SET company_id = excluded.company_id",
                    (vname, pid),
                )
                # Soft-delete the variant via merged_into_id (audit column).
                conn.execute(
                    "UPDATE companies SET merged_into_id = ?, status = 'merged' "
                    "WHERE id = ? AND merged_into_id IS NULL",
                    (pid, vid),
                )
                merged_count += 1

        # Reconcile leaked jobs: mark every approved/unknown/active job whose
        # company_id resolves to a blocked company as rejected, preserving
        # notified=1 so they stay as a historical record (and are never
        # double-notified). Runs after the repoint above so variant jobs
        # folded onto a blocked parent are caught too. (Notified=1 rows that
        # are already rejected are historical — left untouched.)
        conn.execute(
            "UPDATE jobs SET status='rejected', rejection_reason='company_blocked', "
            "rejection_detail=(SELECT name FROM companies WHERE id = jobs.company_id) "
            "WHERE status IN ('approved','unknown','active') "
            "AND company_id IN (SELECT id FROM companies WHERE status = 'blocked')"
        )
        logger.info(f"v8 backfill: merged {merged_count} variant rows into blocked parents, reconciled leaked jobs")
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (8,),
        )

    # v9: application status — user-driven lifecycle (none|applied|rejected|offered|ghosted).
    # Tracked applications are protected from prune (see prune_per_status).
    # Gate on both the stamp and the actual columns so a stamped DB missing
    # any of these columns (partial restore/hand patch) recovers.
    needs_v9 = conn.execute("SELECT 1 FROM schema_version WHERE version = 9").fetchone() is None
    jobs_columns = _table_columns(conn, "jobs")
    v9_missing_cols = [
        col for col in ("application_status", "applied_at", "responded_at")
        if col not in jobs_columns
    ]
    if needs_v9 or v9_missing_cols:
        for _col in v9_missing_cols:
            _coldef = (
                "TEXT DEFAULT 'none'" if _col == "application_status" else "TEXT"
            )
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {_col} {_coldef}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_application_status "
            "ON jobs(application_status)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_applied_at "
            "ON jobs(applied_at)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (9,),
        )

    # v10: user_rating — thumbs up/down toggle on jobs. NULL = no rating.
    # The value is currently not consumed by any pipeline stage; it's a
    # user-controlled annotation for future filtering/ranking.
    needs_v10 = conn.execute("SELECT 1 FROM schema_version WHERE version = 10").fetchone() is None
    jobs_columns = _table_columns(conn, "jobs")
    if needs_v10 or "user_rating" not in jobs_columns:
        if "user_rating" not in jobs_columns:
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(
                    "ALTER TABLE jobs ADD COLUMN user_rating TEXT "
                    "CHECK (user_rating IS NULL OR user_rating IN ('up', 'down'))"
                )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_user_rating "
            "ON jobs(user_rating)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (10,),
        )

    # v11: notified_at — ISO timestamp of the Telegram notification.
    # Pipeline.notify() has written this column since 2026-09 but the matching
    # migration was never added, so every run that matched at least one job
    # died with "no such column: notified_at" (after the Telegram send, before
    # notified=1 could be persisted).
    needs_v11 = conn.execute("SELECT 1 FROM schema_version WHERE version = 11").fetchone() is None
    # Gate on the column, not just the stamp: a DB stamped v11 by an older
    # build (or hand-patched) but missing the column would otherwise never
    # get it back, and every notifying run would keep failing forever.
    jobs_columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    if needs_v11 or "notified_at" not in jobs_columns:
        import contextlib as _ctx
        with _ctx.suppress(sqlite3.OperationalError):
            conn.execute("ALTER TABLE jobs ADD COLUMN notified_at TEXT")
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) VALUES (?, datetime('now'))",
            (11,),
        )

    # v12: notification_pending — 1 while an approved notification is waiting
    # to be delivered: held because its body is empty (a throttled page read
    # left no description), or left behind by a failed Telegram send. The
    # deferred-delivery pass selects only these rows; without the marker it
    # would also pick up historical approved/notified=0 rows that predate the
    # queue and send months-old postings.
    needs_v12 = conn.execute("SELECT 1 FROM schema_version WHERE version = 12").fetchone() is None
    jobs_columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    if needs_v12 or "notification_pending" not in jobs_columns:
        import contextlib as _ctx
        with _ctx.suppress(sqlite3.OperationalError):
            conn.execute(
                "ALTER TABLE jobs ADD COLUMN notification_pending INTEGER DEFAULT 0"
            )
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) VALUES (?, datetime('now'))",
            (12,),
        )

    # v13: custom-filter violations — JSON array of {index, rule, evidence}
    # on both verdicts (per-pass) and decisions (merged). Gated on the stamp
    # AND on each table's columns so a DB stamped v13 but missing a column
    # (e.g. created by an older build) still recovers.
    needs_v13 = conn.execute("SELECT 1 FROM schema_version WHERE version = 13").fetchone() is None
    verdict_cols = {row[1] for row in conn.execute("PRAGMA table_info(verdicts)").fetchall()}
    decision_cols = {row[1] for row in conn.execute("PRAGMA table_info(decisions)").fetchall()}
    if (
        needs_v13
        or "violated_filters" not in verdict_cols
        or "violated_filters" not in decision_cols
    ):
        import contextlib as _ctx
        if "violated_filters" not in verdict_cols:
            with _ctx.suppress(sqlite3.OperationalError):
                conn.execute("ALTER TABLE verdicts ADD COLUMN violated_filters TEXT")
        if "violated_filters" not in decision_cols:
            with _ctx.suppress(sqlite3.OperationalError):
                conn.execute("ALTER TABLE decisions ADD COLUMN violated_filters TEXT")
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) VALUES (?, datetime('now'))",
            (13,),
        )

    # v14: data repair — canonical company resolution and timestamp
    # normalization. No new columns.
    #
    # Older DBs can have:
    #   - company_aliases rows still pointing at a soft-deleted (merged)
    #     variant instead of its active parent (the v8 forward fix only
    #     repointed aliases during that migration; pre-existing rows and
    #     manuals merged chains remained);
    #   - jobs.company_id pointing at a merged row, or jobs.company_key holding
    #     the raw normalized variant key instead of companies.key;
    #   - companies.first_seen_at/last_seen_at mixing SQLite UTC
    #     "YYYY-MM-DD HH:MM:SS" with legacy naive-local ISO "YYYY-MM-DDTHH:MM:SS";
    #   - schema_version.applied_at mixing the same two shapes.
    #
    # Runs once (stamped v14) and is idempotent. Loop guards in
    # resolve_canonical_company_id keep corrupt merge cycles safe.
    needs_v14 = conn.execute("SELECT 1 FROM schema_version WHERE version = 14").fetchone() is None
    if needs_v14:
        # Repoint jobs and aliases off every merged company row.
        merged_rows = conn.execute(
            "SELECT id FROM companies "
            "WHERE status = 'merged' OR merged_into_id IS NOT NULL"
        ).fetchall()
        for row in merged_rows:
            old_id = int(row[0])
            canonical_id = resolve_canonical_company_id(conn, old_id)
            if canonical_id == old_id:
                continue
            canonical_key = company_key_for_id(conn, canonical_id)
            conn.execute(
                "UPDATE company_aliases SET company_id = ? WHERE company_id = ?",
                (canonical_id, old_id),
            )
            if canonical_key is not None:
                conn.execute(
                    "UPDATE jobs SET company_id = ?, company_key = ? "
                    "WHERE company_id = ?",
                    (canonical_id, canonical_key, old_id),
                )
        # Follow multi-hop chains for aliases (alias -> merged -> merged ->
        # active parent) and repoint directly at the terminal active company.
        for row in conn.execute(
            "SELECT raw_name, company_id FROM company_aliases"
        ).fetchall():
            raw_name = row[0]
            old_id = int(row[1])
            canonical_id = resolve_canonical_company_id(conn, old_id)
            if canonical_id != old_id:
                conn.execute(
                    "UPDATE company_aliases SET company_id = ? WHERE raw_name = ?",
                    (canonical_id, raw_name),
                )
        # Make jobs.company_key match the canonical company key for every
        # active company (covers raw variant keys written before store_job
        # fetched the resolved key).
        conn.execute(
            "UPDATE jobs SET company_key = ("
            "  SELECT companies.key FROM companies "
            "  WHERE companies.id = jobs.company_id"
            ") "
            "WHERE company_id IS NOT NULL "
            "  AND EXISTS ("
            "    SELECT 1 FROM companies "
            "    WHERE companies.id = jobs.company_id "
            "      AND companies.status != 'merged' "
            "      AND COALESCE(jobs.company_key, '') != companies.key"
            "  )"
        )
        # Normalize company timestamps to UTC 'YYYY-MM-DD HH:MM:SS' and
        # enforce last_seen_at >= first_seen_at.
        now_utc = _utc_now_db()
        for row in conn.execute(
            "SELECT id, first_seen_at, last_seen_at, created_at FROM companies"
        ).fetchall():
            cid = int(row[0])
            first_raw, last_raw, created_raw = row[1], row[2], row[3]
            first = _normalize_utc_timestamp(first_raw)
            last = _normalize_utc_timestamp(last_raw)
            if first is None and last is None:
                created = _normalize_utc_timestamp(created_raw) or now_utc
                first = created
                last = created
            elif first is None:
                first = last
            elif last is None:
                last = first
            if first is not None and last is not None and last < first:
                last = first
            if first != first_raw or last != last_raw:
                conn.execute(
                    "UPDATE companies SET first_seen_at = ?, last_seen_at = ? "
                    "WHERE id = ?",
                    (first, last, cid),
                )
        # Normalize schema_version.applied_at to the same UTC format.
        for row in conn.execute(
            "SELECT version, applied_at FROM schema_version"
        ).fetchall():
            version = int(row[0])
            raw = row[1]
            normalized = _normalize_utc_timestamp(raw)
            if normalized is not None and normalized != raw:
                conn.execute(
                    "UPDATE schema_version SET applied_at = ? WHERE version = ?",
                    (normalized, version),
                )
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, applied_at) "
            "VALUES (?, datetime('now'))",
            (14,),
        )

    # Record this migration. INSERT OR IGNORE so re-running is a no-op.
    conn.execute(
        "INSERT OR IGNORE INTO schema_version (version, applied_at) "
        "VALUES (?, datetime('now'))",
        (SCHEMA_VERSION,),
    )
    conn.commit()


def _apply_v6_migration(conn: sqlite3.Connection) -> None:
    """Apply v6 schema changes: status normalization, normalized_name, merged_into_id.

    Steps:
    1. Add merged_into_id (soft-delete audit column).
    2. Add normalized_name + index + backfill from Python _normalize_company_key.
    3. Add status column, migrate from article values, drop article column + index.
    4. Add status CHECK trigger pair (replaces inline CHECK).
    5. Add decision–job consistency triggers (gics_code + confidence).
    6. Rename rejection_reason 'company_blacklisted' → 'company_blocked' in
       decisions (verdicts has no rejection_reason column).

    Uses ALTER TABLE wrapped in try/except for "duplicate column" idempotency.
    DROP COLUMN requires SQLite 3.35+ (2021-03-12). Wrapped in try/except.
    """
    import contextlib as _ctx

    # 1. Soft-delete audit column.
    with _ctx.suppress(sqlite3.OperationalError):
        conn.execute(
            "ALTER TABLE companies ADD COLUMN merged_into_id INTEGER "
            "REFERENCES companies(id) ON DELETE SET NULL"
        )

    # 2. Fast search + future AI-suggested merges; backfill where NULL.
    with _ctx.suppress(sqlite3.OperationalError):
        conn.execute(
            "ALTER TABLE companies ADD COLUMN normalized_name TEXT"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_companies_normalized "
        "ON companies(normalized_name)"
    )
    # Backfill from Python _normalize_company_key to ensure identical
    # normalization logic between old `key` column and new `normalized_name`.
    rows = conn.execute(
        "SELECT id, name FROM companies WHERE normalized_name IS NULL"
    ).fetchall()
    for row in rows:
        nn = _normalize_company_key(row[1] if isinstance(row, tuple) else row["name"])
        cid = row[0] if isinstance(row, tuple) else row["id"]
        conn.execute(
            "UPDATE companies SET normalized_name = ? WHERE id = ?",
            (nn, cid),
        )

    # 3. Rename article → status. SQLite 3.35+ supports DROP COLUMN.
    # 3a. Add status column.
    with _ctx.suppress(sqlite3.OperationalError):
        conn.execute(
            "ALTER TABLE companies ADD COLUMN status TEXT NOT NULL DEFAULT 'normal'"
        )
    # 3b. Migrate values from article → status.
    #
    # Guard on the column existing: a database can already be past the point
    # where `article` was dropped (the DROP below fails silently while the
    # column still carries its own CHECK constraint, and succeeds on the next
    # pass). Without this guard the UPDATE raised
    # "no such column: article" and setup_database() failed outright.
    company_columns = {row[1] for row in conn.execute("PRAGMA table_info(companies)").fetchall()}
    if "article" in company_columns:
        conn.execute(
            "UPDATE companies SET status = CASE "
            "WHEN article = 'blacklist' THEN 'blocked' "
            "ELSE 'normal' END "
            "WHERE status = 'normal' AND article IS NOT NULL"
        )
        # Simpler unconditional update for first-time migration (safe because
        # status default is 'normal' and we only ever had 'unknown'/'blacklist').
        conn.execute(
            "UPDATE companies SET status = 'blocked' WHERE article = 'blacklist' AND status != 'blocked'"
        )
    # 3c. Drop the article index BEFORE the column: SQLite refuses to drop a
    #     column that an index still references ("error in index
    #     idx_companies_article after drop column: no such column: article"),
    #     and the failure used to be swallowed, leaving a vestigial `article`
    #     column on every freshly created database.
    with _ctx.suppress(sqlite3.OperationalError):
        conn.execute("DROP INDEX IF EXISTS idx_companies_article")
    # 3d. Drop article column (SQLite 3.35+).
    with _ctx.suppress(sqlite3.OperationalError):
        conn.execute("ALTER TABLE companies DROP COLUMN article")

    # 4. Status CHECK trigger pair (replaces inline CHECK constraint).
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS companies_status_chk_ins "
        "BEFORE INSERT ON companies "
        "WHEN NEW.status NOT IN ('normal','blocked','starred') "
        "BEGIN SELECT RAISE(ABORT, 'status must be normal|blocked|starred'); END;"
    )
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS companies_status_chk_upd "
        "BEFORE UPDATE ON companies "
        "WHEN NEW.status NOT IN ('normal','blocked','starred') "
        "BEGIN SELECT RAISE(ABORT, 'status must be normal|blocked|starred'); END;"
    )

    # 5. (Removed) Decision–job consistency triggers were replaced with a
    # soft health check in src/observability.check_decisions_jobs_drift().
    # The triggers over-fired on the reclassify path because
    # classify_and_persist writes the decisions row BEFORE updating
    # jobs.gics_*, and save_decision uses INSERT ... ON CONFLICT (job_id,
    # prompt_version) DO UPDATE — SQLite fires BEFORE INSERT triggers even on
    # the conflict path. Drop them if they exist (migration recovery from
    # prior schema version + no-op on already-clean DBs).
    for trg in (
        "decisions_consistency_ins_gics",
        "decisions_consistency_ins_conf",
    ):
        conn.execute(f"DROP TRIGGER IF EXISTS {trg}")

    # 6. Rename rejection_reason 'company_blacklisted' → 'company_blocked'.
    # Only decisions carries rejection_reason (verdicts and jobs use different
    # columns — jobs.rejection_reason uses 'company_blocked' for pipeline-
    # rejected rows and is set at runtime by pipeline's block gate).
    conn.execute(
        "UPDATE decisions SET rejection_reason = 'company_blocked' "
        "WHERE rejection_reason = 'company_blacklisted'"
    )


def _backfill_companies_v4(conn: sqlite3.Connection) -> None:
    """Backfill the companies table from existing jobs (v4 migration).

    Idempotent: INSERT OR IGNORE on the companies table, and UPDATE only
    touches jobs.company_id / company_key columns. Safe to run on an
    already-populated DB — no duplicates created, no rows clobbered.

    Timestamps are normalized to UTC SQLite format ('YYYY-MM-DD HH:MM:SS') so
    backfilled companies match upsert_company()'s datetime('now') writes.
    """
    # Build (name, key, first_seen_at, last_seen_at) over existing jobs.
    rows = conn.execute(
        """
        SELECT company,
               MIN(scraped_at) AS first_seen,
               MAX(scraped_at) AS last_seen
          FROM jobs
         WHERE company IS NOT NULL
           AND TRIM(company) <> ''
         GROUP BY LOWER(company)
        """
    ).fetchall()
    if not rows:
        return
    # The v4 table may predate v6's normalized_name / merged_into_id columns,
    # and the aliases table may predate v5. Handle old and recovered DBs.
    company_columns = _table_columns(conn, "companies")
    has_normalized = "normalized_name" in company_columns
    has_merged = "merged_into_id" in company_columns
    has_aliases = _table_exists(conn, "company_aliases")
    payload = []
    for r in rows:
        # Rows may be sqlite3.Row or tuple (depends on conn.row_factory).
        name = r[0]
        first_seen_raw = r[1]
        last_seen_raw = r[2]
        key = _normalize_company_key(name)
        if not key:
            continue
        first_seen = _normalize_utc_timestamp(first_seen_raw)
        last_seen = _normalize_utc_timestamp(last_seen_raw)
        if first_seen is None and last_seen is None:
            now_utc = _utc_now_db()
            first_seen = now_utc
            last_seen = now_utc
        elif first_seen is None:
            first_seen = last_seen
        elif last_seen is None:
            last_seen = first_seen
        if first_seen is not None and last_seen is not None and last_seen < first_seen:
            last_seen = first_seen
        payload.append((name, key, first_seen, last_seen, key))
    for name, key, first_seen, last_seen, normalized in payload:
        if has_normalized:
            conn.execute(
                "INSERT OR IGNORE INTO companies "
                "(name, key, normalized_name, first_seen_at, last_seen_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (name, key, normalized, first_seen, last_seen),
            )
        else:
            conn.execute(
                "INSERT OR IGNORE INTO companies "
                "(name, key, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?)",
                (name, key, first_seen, last_seen),
            )
    # Set company_id / company_key on every job that has a non-empty key.
    # On a recovery run over a later-version DB, follow aliases/merged chains
    # and store the canonical company key when those columns/tables exist.
    jobs = conn.execute(
        "SELECT id, company FROM jobs WHERE company IS NOT NULL AND TRIM(company) <> ''"
    ).fetchall()
    for j in jobs:
        jid = j[0]
        company = j[1]
        key = _normalize_company_key(company)
        if not key:
            continue
        cid: int | None = None
        if has_aliases:
            alias = conn.execute(
                "SELECT company_id FROM company_aliases WHERE raw_name = ?",
                (company,),
            ).fetchone()
            if alias is not None:
                cid = int(alias[0])
        if cid is None:
            row = conn.execute(
                "SELECT id FROM companies WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                continue
            cid = int(row[0])
        if has_merged:
            cid = resolve_canonical_company_id(conn, cid)
        canonical_key = company_key_for_id(conn, cid) or key
        conn.execute(
            "UPDATE jobs SET company_id = ?, company_key = ? WHERE id = ?",
            (cid, canonical_key, jid),
        )


def reject_and_remove(conn: sqlite3.Connection, job: dict, reason: str, detail: str = '') -> None:
    """Mark job as rejected (status='rejected').

    Does NOT commit — caller owns the transaction.
    """
    jid = job_id(job.get('url', ''))
    conn.execute(
        "UPDATE jobs SET status='rejected', rejection_reason=?, rejection_detail=? WHERE id=?",
        (reason, detail, jid)
    )


def store_job(conn: sqlite3.Connection, job: dict) -> bool:
    """Store a single job. Returns True if stored (new), False if duplicate.

    Attaches the resolved canonical ``company_id`` and ``company_key`` (the
    active canonical company's key, not merely the raw normalized scrape name)
    so company dedup, block gates, and notification dedup all operate on the
    same identifier. Passing the deterministic job id to upsert_company()
    prevents duplicate store_job calls for the same URL from incrementing
    ``companies.scrape_count``.
    """
    jid = job_id(job.get('url', ''))
    # Look up or insert a company row and attach canonical company_id + key.
    name = job.get("company", "") or ""
    cid = upsert_company(conn, name, job_id=jid)
    if cid is not None:
        job["company_id"] = cid
        canonical_key = company_key_for_id(conn, cid)
        job["company_key"] = (
            canonical_key if canonical_key is not None
            else _normalize_company_key(name)
        )
    else:
        job["company_id"] = None
        job["company_key"] = ""
    try:
        cursor = conn.execute('''
            INSERT OR IGNORE INTO jobs
            (id, title, company, location, url,
             job_type, is_remote, description, summary, industry, gics_code,
             gics_confidence, fit_score, enriched_at, notified, scraped_at,
             status, rejection_reason, rejection_detail,
             company_id, company_key, run_id,
             application_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            jid, job.get('title'), job.get('company'), job.get('location'), job.get('url'),
            job.get('job_type'), int(job.get('is_remote', False)),
            job.get('description'), job.get('summary'), job.get('industry'),
            job.get('gics_code'), job.get('gics_confidence'), job.get('fit_score'),
            job.get('enriched_at'), int(job.get('notified', False)),
            job.get('scraped_at'),
            'unknown',  # default status — fresh scrape, awaiting classification
            None,      # rejection_reason
            None,      # rejection_detail
            job.get('company_id'),
            job.get('company_key'),
            job.get('run_id'),
            'none',    # default application_status — fresh scrape, no user activity yet
        ))
        conn.commit()
        # cursor.rowcount reflects THIS statement's effect. conn.total_changes
        # is a connection-wide aggregate and was the source of a regression
        # where an UPDATE earlier in the run would make store_job return True
        # for a duplicate INSERT.
        return cursor.rowcount > 0
    except sqlite3.IntegrityError:
        return False


def _normalize_date_input(value: str | None) -> str | None:
    """Normalize a date input string to ISO date (returns None for None/empty).

    Application lifecycle dates are date-only (no time component). Accepts:
      - 'YYYY-MM-DD'                 -> 'YYYY-MM-DD'
      - 'YYYY-MM-DDTHH:MM:SS'        -> 'YYYY-MM-DD' (truncates the time)
      - 'YYYY-MM-DDTHH:MM:SS.mmm...' -> 'YYYY-MM-DD'
      - None or ''                   -> None (caller does not want a value)
      - any other non-empty string   -> raises ValueError
    """
    if value is None:
        return None
    s = value.strip()
    if not s:
        return None
    # Try to parse. Accept date-only or full ISO.
    try:
        # Python 3.11+ accepts both 'YYYY-MM-DD' and 'YYYY-MM-DDTHH:MM:SS' via fromisoformat.
        dt = datetime.datetime.fromisoformat(s)
    except ValueError as e:
        raise ValueError(f"invalid date format: {value!r}") from e
    # Application dates are date-only — drop the time component.
    return dt.date().isoformat()


def set_application_status(
    conn: sqlite3.Connection,
    job_id_str: str,
    target: str,
    *,
    applied_at: str | None = None,
    responded_at: str | None = None,
) -> tuple[bool, str]:
    """Transition a job's application lifecycle.

    States: 'none' | 'applied' | 'rejected' | 'offered' | 'ghosted'.

    Allowed transitions:
      - any → 'applied': sets applied_at = (now or `applied_at` arg), clears responded_at.
        Tracks re-engagement from any terminal state.
      - 'applied' → 'rejected' | 'offered': sets responded_at = (now or `responded_at` arg).
      - 'applied' → 'ghosted': leaves responded_at NULL (no human response).
      - any → 'none': clears both applied_at and responded_at.

    Optional date args:
      - `applied_at`: YYYY-MM-DD (date-only). If provided, used instead of
        `now` for the applied_at column. Empty string / None → use today.
        Legacy ISO datetime inputs (YYYY-MM-DDTHH:MM:SS) are accepted for
        back-compat but truncated to the date portion on write.
      - `responded_at`: same format. Same semantics.

    Returns (True, 'ok') on success, (False, reason) otherwise. Reasons:
      - 'invalid target': target not in the allowed set.
      - 'job not found': no row with that id.
      - 'invalid transition': target is rejected/offered/ghosted but the
        current state is not 'applied' or 'ghosted'.
      - 'invalid date format: <input>': caller passed a non-parseable date.
      - 'responded_at before applied_at': logical order violation.

    Does NOT commit. Caller manages the transaction boundary.
    """
    valid = {"none", "applied", "rejected", "offered", "ghosted"}
    if target not in valid:
        return False, "invalid target"

    # Normalize caller-supplied dates. Errors are returned, not raised.
    try:
        applied_at_iso = _normalize_date_input(applied_at)
    except ValueError as e:
        return False, str(e)
    try:
        responded_at_iso = _normalize_date_input(responded_at)
    except ValueError as e:
        return False, str(e)

    current = conn.execute(
        "SELECT application_status, applied_at, responded_at FROM jobs WHERE id = ?",
        (job_id_str,),
    ).fetchone()
    if current is None:
        return False, "job not found"
    # Keep the row: indexing a string here would yield single characters
    # instead of the date columns (see set_application_dates for the pattern).
    current_status = current[0] if current[0] is not None else "none"
    current_applied = current[1]

    now_iso = datetime.date.today().isoformat()

    # When the caller doesn't supply a date, fall back to now.
    if applied_at_iso is None:
        applied_at_iso = now_iso
    if responded_at_iso is None:
        responded_at_iso = now_iso

    if target == "applied":
        # Re-engagement from any state, including terminals, is allowed.
        # Use the caller-supplied `applied_at` (or now if not given).
        conn.execute(
            "UPDATE jobs SET application_status = 'applied', "
            "applied_at = ?, responded_at = NULL WHERE id = ?",
            (applied_at_iso, job_id_str),
        )
    elif target in ("rejected", "offered"):
        # Allow from 'applied' (normal response) or 'ghosted' (late response
        # after the auto-sweep promoted the job). For 'ghosted' we keep
        # the original applied_at (the user may want to know how long ago
        # they first applied).
        if current_status not in ("applied", "ghosted"):
            return False, "invalid transition"
        # The applied_at to preserve: existing > caller-supplied > now.
        preserve_applied = current_applied or applied_at_iso
        # Logical order: responded_at must be >= applied_at.
        if preserve_applied and responded_at_iso < preserve_applied:
            return False, "responded_at before applied_at"
        conn.execute(
            "UPDATE jobs SET application_status = ?, "
            "responded_at = ?, applied_at = ? WHERE id = ?",
            (target, responded_at_iso, preserve_applied, job_id_str),
        )
    elif target == "ghosted":
        if current_status != "applied":
            return False, "invalid transition"
        # Do NOT touch responded_at — ghosted means no human response.
        conn.execute(
            "UPDATE jobs SET application_status = 'ghosted' WHERE id = ?",
            (job_id_str,),
        )
    elif target == "none":
        # Reset: clear dates, drop out of the prune-exempt set.
        conn.execute(
            "UPDATE jobs SET application_status = 'none', "
            "applied_at = NULL, responded_at = NULL WHERE id = ?",
            (job_id_str,),
        )
    return True, "ok"


def set_application_dates(
    conn: sqlite3.Connection,
    job_id_str: str,
    *,
    applied_at: str | None = None,
    responded_at: str | None = None,
) -> tuple[bool, str]:
    """Update `applied_at` and/or `responded_at` on a job without changing state.

    Reachable from code and tests only: unlike the DB helpers' older docs
    implied, src/serve.py exposes no /jobs/{id}/application/dates route in this
    build. Does NOT validate the job's current state — any job can have its
    dates edited. Empty string for either argument means "clear this column to
    NULL". None means "leave this column unchanged".

    Returns (True, 'ok') on success, (False, reason) otherwise. Reasons:
      - 'job not found': no row with that id.
      - 'invalid date format: <input>': caller passed a non-parseable date.
      - 'responded_at before applied_at': logical order violation.
    """
    # None → "leave unchanged". Empty string → "clear to NULL".
    applied_at_supplied = applied_at is not None
    responded_at_supplied = responded_at is not None

    try:
        applied_at_iso = _normalize_date_input(applied_at) if applied_at_supplied else None
    except ValueError as e:
        return False, str(e)
    try:
        responded_at_iso = _normalize_date_input(responded_at) if responded_at_supplied else None
    except ValueError as e:
        return False, str(e)

    current = conn.execute(
        "SELECT applied_at, responded_at FROM jobs WHERE id = ?",
        (job_id_str,),
    ).fetchone()
    if current is None:
        return False, "job not found"
    current_applied = current[0]
    current_responded = current[1]

    # Compute the post-edit values so we can validate logical order.
    new_applied = applied_at_iso if applied_at_supplied else current_applied
    new_responded = responded_at_iso if responded_at_supplied else current_responded

    if new_applied and new_responded and new_responded < new_applied:
        return False, "responded_at before applied_at"

    # Build the UPDATE statement based on which columns were supplied.
    sets: list[str] = []
    params: list[Any] = []
    if applied_at_supplied:
        sets.append("applied_at = ?")
        params.append(applied_at_iso)
    if responded_at_supplied:
        sets.append("responded_at = ?")
        params.append(responded_at_iso)
    if not sets:
        return True, "ok"
    params.append(job_id_str)
    conn.execute(
        f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?",
        params,
    )
    return True, "ok"


def ghost_stale_applications(
    conn: sqlite3.Connection,
    *,
    ghosted_after_days: int,
    now: datetime.datetime | None = None,
) -> int:
    """Promote `applied` jobs past the threshold to `ghosted`.

    Returns the number of rows updated. Does NOT commit. A non-positive
    `ghosted_after_days` disables the sweep (returns 0).
    """
    if ghosted_after_days <= 0:
        return 0
    now = now or datetime.datetime.now()
    cutoff_date = (now - datetime.timedelta(days=ghosted_after_days)).date()
    cutoff = cutoff_date.isoformat()
    cur = conn.execute(
        "UPDATE jobs SET application_status = 'ghosted' "
        "WHERE application_status = 'applied' "
        "  AND applied_at IS NOT NULL "
        "  AND applied_at < ?",
        (cutoff,),
    )
    return cur.rowcount


def set_job_rating(
    conn: sqlite3.Connection,
    job_id_str: str,
    rating: str | None,
) -> tuple[bool, str]:
    """Set a user's thumbs-up/down rating on a job.

    Allowed values:
      - 'up':    thumbs up
      - 'down':  thumbs down
      - None:    clear the rating (back to NULL / no rating)

    Returns (True, 'ok') on success, (False, reason) otherwise. Reasons:
      - 'invalid rating': value is not None/'up'/'down'.
      - 'job not found': no row with that id.

    Does NOT commit. Caller manages the transaction boundary. Currently the
    rating is a user-controlled annotation only — no pipeline stage
    consumes it. Future filtering/ranking work will read this column.
    """
    if rating not in (None, "up", "down"):
        return False, "invalid rating"
    cur = conn.execute(
        "UPDATE jobs SET user_rating = ? WHERE id = ?",
        (rating, job_id_str),
    )
    if cur.rowcount == 0:
        # Distinguish "row not found" from "row existed but value unchanged".
        exists = conn.execute(
            "SELECT 1 FROM jobs WHERE id = ?", (job_id_str,)
        ).fetchone()
        if exists is None:
            return False, "job not found"
    return True, "ok"


def prune_per_status(
    conn: sqlite3.Connection,
    *,
    approved_days: int,
    rejected_days: int,
    unknown_days: int,
    now: datetime.datetime | None = None,
) -> dict[str, int]:
    """Delete jobs by per-status retention cutoff.

    Rules:
      - `notified = 1` rows are NEVER deleted, for any status (approved,
        rejected, unknown, or legacy). The user's inbox/history is preserved
        even if a rejected or review/digest row was notified. Rows with
        notified NULL are treated like notified = 0.
      - Any row with `application_status` other than NULL/'none' is protected
        regardless of status or age (tracked application).
      - `approved` rows are deleted when notified=0, untracked, and
        `scraped_at < now - approved_days`.
      - `rejected` rows are deleted under the same conditions with
        `rejected_days`.
      - `unknown` rows are deleted under the same conditions with
        `unknown_days`.
      - Any status not listed (legacy `active`/`uncertain`) gets the
        `unknown_days` cutoff with the same notified/application exemptions so
        leaked legacy rows do not become permanent. Its `verdicts`/`decisions`
        children are cascaded before the job delete just like the listed
        statuses.
      - All per-status knobs share the same contract: `-1` never prunes,
        `0` deletes immediately, `N > 0` keeps the last N days.
      - Orphan `verdicts`/`decisions` rows (whose `job_id` no longer
        references an existing job — e.g. left behind by manual SQL deletes
        or future routes) are swept at the end so the audit trail doesn't
        grow without bound.

    Dependent rows (`verdicts`, `decisions`) for jobs in each cutoff slice are
    deleted before the job itself so the FK constraint on `jobs.id` doesn't
    reject the DELETE.

    Returns a dict of `{status: deleted_count}` (jobs only; verdicts and
    decisions deletions are reported separately as `verdicts_swept` and
    `decisions_swept`). Does NOT commit; the caller is responsible for
    transaction boundaries (the pipeline shares one transaction across
    the whole run).
    """
    now = now or datetime.datetime.now()
    deleted: dict[str, int] = {}

    # SQLite parameter limit (default 999). 500 leaves headroom for the
    # placeholder list plus any fixed args we add later.
    _BATCH = 500

    def _delete_job_ids(ids: list[str]) -> int:
        """Cascade verdicts/decisions then delete the job ids in batches."""
        for start in range(0, len(ids), _BATCH):
            chunk = ids[start:start + _BATCH]
            placeholders = ",".join("?" for _ in chunk)
            conn.execute(
                f"DELETE FROM verdicts WHERE job_id IN ({placeholders})",
                chunk,
            )
            conn.execute(
                f"DELETE FROM decisions WHERE job_id IN ({placeholders})",
                chunk,
            )
            conn.execute(
                f"DELETE FROM jobs WHERE id IN ({placeholders})",
                chunk,
            )
        return len(ids)

    def _select_and_delete(where_sql: str, params: list[Any]) -> int:
        cur = conn.execute(f"SELECT id FROM jobs WHERE {where_sql}", params)
        ids = [str(row[0]) for row in cur.fetchall()]
        if not ids:
            return 0
        return _delete_job_ids(ids)

    _PROTECTED = (
        "COALESCE(notified, 0) = 0 "
        "AND (application_status IS NULL OR application_status = 'none')"
    )

    def _delete_jobs_with_deps(status: str, cutoff_iso: str) -> int:
        """Delete `verdicts` and `decisions` for jobs in this slice, then
        delete the jobs. Returns job count deleted.

        Notified rows (inbox/history) and tracked applications are protected.
        """
        return _select_and_delete(
            "status = ? AND scraped_at < ? AND " + _PROTECTED,
            [status, cutoff_iso],
        )

    def _delete_approved(days: int) -> int:
        # Keep notified=1 jobs forever; they're the user's inbox.
        if days < 0:
            return 0
        if days == 0:
            # 0 means "delete immediately" — same as the largest cutoff.
            cutoff_iso = now.isoformat()
        else:
            cutoff_iso = (now - datetime.timedelta(days=days)).isoformat()
        return _select_and_delete(
            "status = 'approved' AND scraped_at < ? AND " + _PROTECTED,
            [cutoff_iso],
        )

    if approved_days >= 0:
        deleted["approved"] = _delete_approved(approved_days)
    if rejected_days >= 0:
        if rejected_days == 0:
            cutoff_iso = now.isoformat()
        else:
            cutoff_iso = (now - datetime.timedelta(days=rejected_days)).isoformat()
        deleted["rejected"] = _delete_jobs_with_deps("rejected", cutoff_iso)
    if unknown_days >= 0:
        if unknown_days == 0:
            cutoff_iso = now.isoformat()
        else:
            cutoff_iso = (now - datetime.timedelta(days=unknown_days)).isoformat()
        deleted["unknown"] = _delete_jobs_with_deps("unknown", cutoff_iso)
    # Legacy statuses (pre-v3 schema) get unknown's cutoff so they don't
    # leak. Honors the same contract as the per-status knobs: -1 never
    # prunes, 0 deletes immediately, N keeps the last N days. Deps are
    # cascaded through _select_and_delete (the old raw DELETE could trigger
    # a FK error). Safe to call repeatedly: once migrated, no rows match.
    if unknown_days >= 0:
        legacy_cutoff_iso = (
            now.isoformat()
            if unknown_days == 0
            else (now - datetime.timedelta(days=unknown_days)).isoformat()
        )
        deleted["legacy"] = _select_and_delete(
            "status NOT IN ('approved', 'rejected', 'unknown') "
            "AND scraped_at < ? AND " + _PROTECTED,
            [legacy_cutoff_iso],
        )

    # Sweep orphan verdicts/decisions (rows whose job_id no longer
    # references an existing job). These accumulate when jobs are
    # deleted outside prune (manual SQL, future routes). Cheap (indexed
    # on job_id) and keeps the audit trail bounded.
    cur = conn.execute(
        "DELETE FROM verdicts WHERE job_id NOT IN (SELECT id FROM jobs)"
    )
    deleted["verdicts_swept"] = int(cur.rowcount or 0)
    cur = conn.execute(
        "DELETE FROM decisions WHERE job_id NOT IN (SELECT id FROM jobs)"
    )
    deleted["decisions_swept"] = int(cur.rowcount or 0)

    return deleted


# --- state table (key-value) --------------------------------------------
#
# Small, generic key-value store for non-job, non-run state. Used today
# for prune interval bookkeeping (`prune.last_run_at`). One row per key;
# values are TEXT. Idempotent CREATE.

def init_state_table(conn: sqlite3.Connection) -> None:
    """Create the `state` table if missing. Idempotent."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS state ("
        "  key TEXT PRIMARY KEY,"
        "  value TEXT NOT NULL,"
        "  updated_at TEXT NOT NULL"
        ")"
    )


def state_get(conn: sqlite3.Connection, key: str) -> str | None:
    """Read a state value. Returns None if the key was never set."""
    cur = conn.execute("SELECT value FROM state WHERE key = ?", (key,))
    row = cur.fetchone()
    if row is None:
        return None
    # sqlite3.Row vs tuple; tolerate both.
    return str(row[0])


def state_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Upsert a state value."""
    conn.execute(
        "INSERT INTO state (key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
        "  updated_at = excluded.updated_at",
        (key, value, datetime.datetime.now().isoformat(timespec="seconds")),
    )


def db_size_bytes(db_path: str | Path) -> int:
    """Return the on-disk size of the SQLite database file in bytes.

    Includes WAL and SHM sidecar files so the value reflects what the
    operator actually sees growing. Returns 0 if the file does not exist.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return 0
    total = db_path.stat().st_size
    for suffix in ("-wal", "-shm"):
        side = db_path.with_name(db_path.name + suffix)
        if side.exists():
            total += side.stat().st_size
    return total


def prune_due(
    conn: sqlite3.Connection,
    *,
    interval_hours: float,
    now: datetime.datetime | None = None,
) -> bool:
    """Decide whether prune is due based on `database.prune.interval_hours`.

    `interval_hours <= 0` means "every run" — always due.
    Otherwise, the function reads `state.prune.last_run_at` and returns
    True if the elapsed time exceeds the interval (or if it has never
    run). This is the single source of truth used by `pipeline.run()`.
    """
    if interval_hours <= 0:
        return True
    now = now or datetime.datetime.now()
    last = state_get(conn, "prune.last_run_at")
    if not last:
        return True
    try:
        last_dt = datetime.datetime.fromisoformat(last)
    except ValueError:
        return True
    return (now - last_dt) >= datetime.timedelta(hours=float(interval_hours))


def prune_mark_done(conn: sqlite3.Connection) -> None:
    """Stamp the prune clock so `prune_due` returns False until next interval."""
    state_set(
        conn,
        "prune.last_run_at",
        datetime.datetime.now().isoformat(timespec="seconds"),
    )


def is_duplicate(conn: sqlite3.Connection, url: str) -> bool:
    """Check if job URL already exists in DB."""
    jid = job_id(url)
    cur = conn.cursor()
    cur.execute('SELECT id FROM jobs WHERE id = ?', (jid,))
    return cur.fetchone() is not None


# --- v2 persistence helpers (verdicts, decisions) ---------------------------
# Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#4.2


def decision_id(job_id_str: str, prompt_version: str) -> str:
    """Deterministic id for a (job, prompt_version) decision — sha256[:16].

    Mirrors job_id() so decision IDs are uniform length and deterministic.
    Not used as a primary key (decisions has its own autoincrement id), but
    available for callers that want a stable hash.
    """
    h = hashlib.sha256(f"{job_id_str}|{prompt_version}".encode()).hexdigest()
    return h[:16]


def save_verdict(conn: sqlite3.Connection, job_id_str: str, verdict) -> None:
    """Persist a single Verdict to the verdicts table.

    ON CONFLICT (job_id, pass_number, prompt_version) DO UPDATE so
    re-classifying a job overwrites the old verdict row for that pass.
    Without this, re-classification would leave stale verdicts that
    don't match the latest decision.

    Lists (key_signals, red_flags) are stored as JSON text. Booleans are
    stored as 0/1 integers to match SQLite convention. None fields are
    stored as NULL.

    Args:
        conn: sqlite3 connection with the v2 schema applied.
        job_id_str: parent job row id (must exist; FK enforced).
        verdict: a Verdict Pydantic model from src.classification_models.

    Raises:
        sqlite3.IntegrityError: if job_id_str has no parent jobs row.
    """
    import json as _json

    conn.execute(
        '''
        INSERT INTO verdicts
            (job_id, pass_number, fit, fit_confidence, role_relevant,
             role_type, seniority, gics_code, gics_confidence,
             location_format_match, reasoning, key_signals, red_flags,
             violated_filters, prompt_version, model, seed, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (job_id, pass_number, prompt_version) DO UPDATE SET
            fit = excluded.fit,
            fit_confidence = excluded.fit_confidence,
            role_relevant = excluded.role_relevant,
            role_type = excluded.role_type,
            seniority = excluded.seniority,
            gics_code = excluded.gics_code,
            gics_confidence = excluded.gics_confidence,
            location_format_match = excluded.location_format_match,
            reasoning = excluded.reasoning,
            key_signals = excluded.key_signals,
            red_flags = excluded.red_flags,
            violated_filters = excluded.violated_filters,
            model = excluded.model,
            seed = excluded.seed,
            created_at = excluded.created_at
        ''',
        (
            job_id_str,
            verdict.pass_number,
            verdict.fit,
            verdict.fit_confidence,
            None if verdict.role_relevant is None else int(verdict.role_relevant),
            verdict.role_type,
            verdict.seniority,
            verdict.gics_code,
            verdict.gics_confidence,
            None if verdict.location_format_match is None
            else int(verdict.location_format_match),
            verdict.reasoning,
            _json.dumps(list(verdict.key_signals)) if verdict.key_signals else None,
            _json.dumps(list(verdict.red_flags)) if verdict.red_flags else None,
            _json.dumps(
                [v.model_dump() for v in verdict.violated_filters],
                ensure_ascii=False,
            )
            if getattr(verdict, "violated_filters", None)
            else None,
            verdict.prompt_version,
            verdict.model,
            verdict.seed,
            datetime.datetime.now().isoformat(),
        ),
    )
    conn.commit()


def save_decision(
    conn: sqlite3.Connection,
    job_id_str: str,
    decision,
    prompt_version: str,
    model: str,
) -> None:
    """Persist a Decision to the decisions table.

    REPLACE (DELETE + INSERT) on UNIQUE (job_id, prompt_version) keeps the
    decisions table in sync with the latest classification: re-classifying
    a job overwrites the old decision row so the audit trail reflects the
    most recent verdict the pipeline acted on.

    Without this, jobs that get re-classified via the _fetch_uncertain_jobs
    path would leave a stale row showing the original 'uncertain' verdict
    even though the pipeline moved them to 'active' or 'rejected'.

    Args:
        conn: sqlite3 connection with the v2 schema applied.
        job_id_str: parent job row id (must exist).
        decision: a Decision Pydantic model from src.classification_models.
        prompt_version: user-named prompt version (e.g. 'v1').
        model: model identifier (e.g. 'openai/gpt-4.1-nano').

    Raises:
        sqlite3.IntegrityError: if job_id_str has no parent jobs row.
    """
    import json as _json

    conn.execute(
        '''
        INSERT INTO decisions
            (job_id, prompt_version, model, outcome, aggregated_fit,
             aggregated_gics_code, aggregated_role_relevant, confidence,
             rejection_reason, num_passes, escalated, violated_filters,
             aggregated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (job_id, prompt_version) DO UPDATE SET
            model = excluded.model,
            outcome = excluded.outcome,
            aggregated_fit = excluded.aggregated_fit,
            aggregated_gics_code = excluded.aggregated_gics_code,
            aggregated_role_relevant = excluded.aggregated_role_relevant,
            confidence = excluded.confidence,
            rejection_reason = excluded.rejection_reason,
            num_passes = excluded.num_passes,
            escalated = excluded.escalated,
            violated_filters = excluded.violated_filters,
            aggregated_at = excluded.aggregated_at
        ''',
        (
            job_id_str,
            prompt_version,
            model,
            decision.outcome,
            decision.aggregated_fit,
            decision.aggregated_gics_code,
            None if decision.aggregated_role_relevant is None
            else int(decision.aggregated_role_relevant),
            decision.confidence,
            decision.rejection_reason,
            decision.num_passes,
            int(decision.escalated),
            _json.dumps(
                [v.model_dump() for v in decision.violated_filters],
                ensure_ascii=False,
            )
            if getattr(decision, "violated_filters", None)
            else None,
            datetime.datetime.now().isoformat(),
        ),
    )
