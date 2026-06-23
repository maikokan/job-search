import os
import sqlite3
import tempfile

from src.db import job_id, reject_and_remove, setup_database, store_job


def test_wal_mode_enabled():
    """Test that WAL journal mode is enabled on new DB connections."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)
        result = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert result == "wal", f"Expected WAL mode, got {result}"
        conn.close()


def test_jobs_sorted_by_scraped_at_desc():
    """Test that active jobs are queryable and sorted by scraped_at DESC."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)

        jobs = [
            {"title": "old", "company": "A", "location": "HK", "url": "http://old.com", "scraped_at": "2024-01-01T00:00:00"},
            {"title": "new", "company": "B", "location": "HK", "url": "http://new.com", "scraped_at": "2024-06-01T00:00:00"},
            {"title": "mid", "company": "C", "location": "HK", "url": "http://mid.com", "scraped_at": "2024-03-01T00:00:00"},
        ]
        for j in jobs:
            store_job(conn, j)

        rows = conn.execute("SELECT title FROM jobs WHERE status='active' ORDER BY scraped_at DESC").fetchall()
        assert [r[0] for r in rows] == ["new", "mid", "old"]
        conn.close()


def test_rejected_jobs_have_status_rejected():
    """Test that reject_and_remove sets status='rejected' instead of deleting."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)
        job = {"title": "test", "company": "X", "location": "HK", "url": "http://test.com", "scraped_at": "2024-01-01T00:00:00"}
        store_job(conn, job)

        reject_and_remove(conn, job, "test_reason", "test_detail")

        # Job should still exist with status='rejected'
        status = conn.execute("SELECT status FROM jobs WHERE id=?", (job_id(job["url"]),)).fetchone()[0]
        assert status == "rejected", f"Expected status='rejected', got {status}"

        # Should also have rejection_reason and rejection_detail
        reason = conn.execute("SELECT rejection_reason FROM jobs WHERE id=?", (job_id(job["url"]),)).fetchone()[0]
        assert reason == "test_reason"

        detail = conn.execute("SELECT rejection_detail FROM jobs WHERE id=?", (job_id(job["url"]),)).fetchone()[0]
        assert detail == "test_detail"

        conn.close()


def test_status_index_exists():
    """Test that the status index is created."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)
        indexes = conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND name='idx_jobs_status'").fetchall()
        assert len(indexes) == 1, "Expected idx_jobs_status index to exist"
        conn.close()


def test_scraped_at_index_exists():
    """Test that the scraped_at DESC index is created."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)
        indexes = conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND name='idx_jobs_scraped_at'").fetchall()
        assert len(indexes) == 1, "Expected idx_jobs_scraped_at index to exist"
        conn.close()


def test_migrate_rejections(tmp_path):
    """rejections.db rows are migrated into jobs.db on setup."""
    # Create rejections.db with one row
    rej_path = tmp_path / 'rejections.db'
    rej_conn = sqlite3.connect(str(rej_path))
    rej_conn.execute('''
        CREATE TABLE job_rejections (
            id TEXT PRIMARY KEY,
            title TEXT, company TEXT, location TEXT, url TEXT,
            job_type TEXT, is_remote INTEGER, description TEXT,
            summary TEXT, industry TEXT, gics_code INTEGER,
            gics_confidence REAL, fit_score REAL, enriched_at TEXT,
            notified INTEGER DEFAULT 0, scraped_at TEXT,
            rejection_reason TEXT, rejection_detail TEXT
        )
    ''')
    rej_conn.execute(
        "INSERT INTO job_rejections (id, title, company, url, rejection_reason) VALUES (?, ?, ?, ?, ?)",
        ('abc123', 'Software Engineer', 'Acme Corp', 'https://example.com/1', 'gics_no_match')
    )
    rej_conn.commit()
    rej_conn.close()

    # Create jobs.db with setup_database (should migrate)
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))

    cur = conn.execute("SELECT title, company, rejection_reason FROM jobs WHERE id = ?", ('abc123',))
    row = cur.fetchone()
    assert row is not None
    assert row[0] == 'Software Engineer'
    assert row[2] == 'gics_no_match'

    conn.close()


def test_no_duplicate_migration(tmp_path):
    """Migration is idempotent — rerunning setup_database does not duplicate rows."""
    db_path = tmp_path / 'jobs.db'

    rej_path = tmp_path / 'rejections.db'
    rej_conn = sqlite3.connect(str(rej_path))
    rej_conn.execute('''
        CREATE TABLE job_rejections (
            id TEXT PRIMARY KEY, title TEXT, company TEXT, location TEXT, url TEXT,
            job_type TEXT, is_remote INTEGER, description TEXT, summary TEXT, industry TEXT,
            gics_code INTEGER, gics_confidence REAL, fit_score REAL, enriched_at TEXT,
            notified INTEGER DEFAULT 0, scraped_at TEXT, rejection_reason TEXT, rejection_detail TEXT
        )
    ''')
    rej_conn.execute(
        "INSERT INTO job_rejections (id, title, company, url) VALUES (?, ?, ?, ?)",
        ('abc123', 'Engineer', 'Acme', 'https://x.com/1')
    )
    rej_conn.commit()
    rej_conn.close()

    # First setup
    conn1 = setup_database(str(db_path))
    count1 = conn1.execute("SELECT COUNT(*) FROM jobs WHERE id = ?", ('abc123',)).fetchone()[0]
    conn1.close()

    # Second setup (no-op migration)
    conn2 = setup_database(str(db_path))
    count2 = conn2.execute("SELECT COUNT(*) FROM jobs WHERE id = ?", ('abc123',)).fetchone()[0]
    conn2.close()

    assert count1 == 1
    assert count2 == 1


def test_gics_code_check_constraint(tmp_path):
    """gics_code out of 8-digit range is rejected on INSERT and UPDATE."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))

    # Insert with bad gics_code (9 digits)
    try:
        conn.execute(
            "INSERT INTO jobs (id, gics_code) VALUES (?, ?)",
            ('bad1', 999999999)
        )
        conn.commit()
        # INSERT OR IGNORE in store_job would silently drop; here we used a
        # direct insert so the trigger should abort the whole transaction.
        row = conn.execute("SELECT gics_code FROM jobs WHERE id='bad1'").fetchone()
        assert row is None, "Bad gics_code row should not be stored"
    except sqlite3.IntegrityError:
        pass  # Trigger raised ABORT — also acceptable

    # Update existing valid row to a bad gics_code
    conn.execute("INSERT INTO jobs (id, gics_code) VALUES ('good1', 40101010)")
    conn.commit()
    try:
        conn.execute("UPDATE jobs SET gics_code = 999999999 WHERE id='good1'")
        conn.commit()
        row = conn.execute("SELECT gics_code FROM jobs WHERE id='good1'").fetchone()
        assert row[0] == 40101010, "Bad UPDATE should not be persisted"
    except sqlite3.IntegrityError:
        pass  # Trigger raised ABORT — also acceptable

    conn.close()


def test_fit_score_check_constraint(tmp_path):
    """fit_score outside [0, 10] is rejected on INSERT."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))

    try:
        conn.execute(
            "INSERT INTO jobs (id, fit_score) VALUES (?, ?)",
            ('bad2', 11.0)
        )
        conn.commit()
        row = conn.execute("SELECT fit_score FROM jobs WHERE id='bad2'").fetchone()
        assert row is None
    except sqlite3.IntegrityError:
        pass

    # NULL and in-range values are accepted
    conn.execute("INSERT INTO jobs (id, fit_score) VALUES ('ok1', NULL)")
    conn.execute("INSERT INTO jobs (id, fit_score) VALUES ('ok2', 0.0)")
    conn.execute("INSERT INTO jobs (id, fit_score) VALUES ('ok3', 10.0)")
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 3
    conn.close()


def test_gics_confidence_check_constraint(tmp_path):
    """gics_confidence outside [0, 1] is rejected."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))

    try:
        conn.execute(
            "INSERT INTO jobs (id, gics_confidence) VALUES (?, ?)",
            ('bad3', 1.5)
        )
        conn.commit()
        row = conn.execute("SELECT gics_confidence FROM jobs WHERE id='bad3'").fetchone()
        assert row is None
    except sqlite3.IntegrityError:
        pass

    conn.close()


# --- v2 regressions for store_job return value -------------------------------

def test_store_job_returns_true_for_new_row(tmp_path):
    """store_job returns True for a brand-new job (not a duplicate)."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    job = {
        'title': 'Analyst', 'company': 'Acme', 'location': 'HK',
        'url': 'http://example.com/new', 'scraped_at': '2024-06-01T00:00:00',
    }
    assert store_job(conn, job) is True
    conn.close()


def test_store_job_returns_false_for_duplicate(tmp_path):
    """store_job returns False when the same URL is re-stored."""
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    job = {
        'title': 'Analyst', 'company': 'Acme', 'location': 'HK',
        'url': 'http://example.com/dup', 'scraped_at': '2024-06-01T00:00:00',
    }
    assert store_job(conn, job) is True
    # Second insert with same URL — should return False (duplicate).
    assert store_job(conn, job) is False
    # And the row count is exactly 1, proving we did not insert twice.
    count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    assert count == 1
    conn.close()


def test_store_job_duplicate_detection_independent_of_prior_writes(tmp_path):
    """Regression for total_changes bug: prior writes must not poison the
    'is this a new row?' answer for subsequent writes.

    Bug history: store_job returned conn.total_changes > 0. total_changes is a
    connection-wide aggregate counter; if any earlier write on the connection
    changed a row, this returned True even when the current INSERT was a
    no-op due to UNIQUE conflict. The fix uses cursor.rowcount from the actual
    INSERT statement.
    """
    db_path = tmp_path / 'jobs.db'
    conn = setup_database(str(db_path))
    # First write — sets total_changes > 0.
    job1 = {
        'title': 'Analyst', 'company': 'Acme', 'location': 'HK',
        'url': 'http://example.com/a', 'scraped_at': '2024-06-01T00:00:00',
    }
    assert store_job(conn, job1) is True
    # A touch-UPDATE (e.g. enrichment) bumps total_changes again.
    conn.execute("UPDATE jobs SET summary = ? WHERE id = ?", ('hello', job_id(job1['url'])))
    conn.commit()
    # Now attempt to re-store the SAME job — must return False.
    job1_dup = dict(job1)
    assert store_job(conn, job1_dup) is False
    conn.close()
