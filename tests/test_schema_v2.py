"""Tests for v2 schema additions: verdicts, decisions, runs tables + user_note columns.

Per docs/superpowers/specs/2026-06-23-jobsearch-v2-design.md#4
"""
import sqlite3

from src.db import setup_database


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    )
    return cur.fetchone() is not None


def test_verdicts_table_exists(tmp_path):
    """verdicts table is created on setup."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    assert _table_exists(conn, 'verdicts'), "verdicts table should exist after setup_database"
    conn.close()


def test_decisions_table_exists(tmp_path):
    """decisions table is created on setup."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    assert _table_exists(conn, 'decisions')
    conn.close()


def test_runs_table_exists(tmp_path):
    """runs table is created on setup."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    assert _table_exists(conn, 'runs')
    conn.close()


def test_schema_version_table_exists(tmp_path):
    """schema_version table is created on setup so we can track migrations."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    assert _table_exists(conn, 'schema_version')
    conn.close()


def test_setup_database_is_idempotent(tmp_path):
    """Running setup_database twice does not raise — all migrations are idempotent."""
    db_path = tmp_path / 'jobs.db'
    conn1 = setup_database(str(db_path))
    conn1.close()
    # Second call must not raise.
    conn2 = setup_database(str(db_path))
    conn2.close()


def test_jobs_has_user_note_columns(tmp_path):
    """jobs.user_note and jobs.user_note_at columns exist after setup."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    assert 'user_note' in cols
    assert 'user_note_at' in cols
    conn.close()


def test_verdicts_insert_and_query(tmp_path):
    """verdicts table accepts a row and round-trips correctly."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))

    # Need a job row to satisfy foreign key (SQLite default is no FK enforcement,
    # but we still insert a real row for realism).
    job = {
        'title': 'Analyst', 'company': 'Acme', 'location': 'HK',
        'url': 'http://example.com/v', 'scraped_at': '2024-06-01T00:00:00',
    }
    from src.db import job_id, store_job
    store_job(conn, job)

    conn.execute('''
        INSERT INTO verdicts
            (job_id, pass_number, fit, fit_confidence, gics_code,
             prompt_version, model, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (job_id(job['url']), 1, 'yes', 0.9, 40203020, 'v1', 'gpt-4.1-nano', '2024-06-01T00:00:00'))

    row = conn.execute(
        "SELECT fit, fit_confidence, gics_code, prompt_version FROM verdicts WHERE job_id=?",
        (job_id(job['url']),),
    ).fetchone()
    # setup_database sets row_factory = sqlite3.Row, so compare as a tuple.
    assert tuple(row) == ('yes', 0.9, 40203020, 'v1')
    conn.close()


def test_verdicts_unique_on_job_pass_prompt(tmp_path):
    """Re-running the same pass+prompt must not create duplicate verdicts."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    job = {
        'title': 'A', 'company': 'X', 'location': 'HK',
        'url': 'http://example.com/uq', 'scraped_at': '2024-06-01T00:00:00',
    }
    from src.db import job_id, store_job
    store_job(conn, job)

    sql = '''
        INSERT OR IGNORE INTO verdicts
            (job_id, pass_number, fit, prompt_version, model, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    '''
    params = (job_id(job['url']), 1, 'yes', 'v1', 'm', '2024-06-01T00:00:00')
    conn.execute(sql, params)
    conn.execute(sql, params)
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
    assert n == 1
    conn.close()


def test_decisions_table_write_and_query(tmp_path):
    """decisions table stores aggregated outcomes per job+prompt_version."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    job = {
        'title': 'A', 'company': 'X', 'location': 'HK',
        'url': 'http://example.com/dec', 'scraped_at': '2024-06-01T00:00:00',
    }
    from src.db import job_id, store_job
    store_job(conn, job)

    conn.execute('''
        INSERT INTO decisions
            (job_id, prompt_version, model, outcome, aggregated_fit,
             num_passes, aggregated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (job_id(job['url']), 'v1', 'm', 'notify', 'yes', 3, '2024-06-01T00:00:00'))
    conn.commit()

    row = conn.execute(
        "SELECT outcome, aggregated_fit, num_passes FROM decisions WHERE job_id=?",
        (job_id(job['url']),),
    ).fetchone()
    # setup_database sets row_factory = sqlite3.Row, so compare as a tuple.
    assert tuple(row) == ('notify', 'yes', 3)
    conn.close()


def test_runs_table_write_and_query(tmp_path):
    """runs table captures run history."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    conn.execute('''
        INSERT INTO runs (started_at, jobs_scraped, llm_calls_made)
        VALUES (?, ?, ?)
    ''', ('2024-06-01T00:00:00', 100, 5))
    conn.commit()
    row = conn.execute(
        "SELECT jobs_scraped, llm_calls_made FROM runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    # setup_database sets row_factory = sqlite3.Row, so compare as a tuple.
    assert tuple(row) == (100, 5)
    conn.close()
