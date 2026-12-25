import datetime
import os
import re
import sqlite3
import tempfile

import pytest

from src.db import (
    job_id,
    prune_per_status,
    reject_and_remove,
    resolve_canonical_company_id,
    set_company_status,
    setup_database,
    store_job,
    upsert_company,
)


def test_wal_mode_enabled():
    """Test that WAL journal mode is enabled on new DB connections."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)
        result = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert result == "wal", f"Expected WAL mode, got {result}"
        conn.close()


def test_jobs_sorted_by_scraped_at_desc():
    """Test that freshly scraped (status='unknown') jobs are queryable and
    sorted by scraped_at DESC."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)

        jobs = [
            {
                "title": "old", "company": "A", "location": "HK",
                "url": "http://old.com", "scraped_at": "2024-01-01T00:00:00",
            },
            {
                "title": "new", "company": "B", "location": "HK",
                "url": "http://new.com", "scraped_at": "2024-06-01T00:00:00",
            },
            {
                "title": "mid", "company": "C", "location": "HK",
                "url": "http://mid.com", "scraped_at": "2024-03-01T00:00:00",
            },
        ]
        for j in jobs:
            store_job(conn, j)

        rows = conn.execute("SELECT title FROM jobs WHERE status='unknown' ORDER BY scraped_at DESC").fetchall()
        assert [r[0] for r in rows] == ["new", "mid", "old"]
        conn.close()


def test_rejected_jobs_have_status_rejected():
    """Test that reject_and_remove sets status='rejected' instead of deleting."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)
        job = {
            "title": "test", "company": "X", "location": "HK",
            "url": "http://test.com", "scraped_at": "2024-01-01T00:00:00",
        }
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
        indexes = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_jobs_status'"
        ).fetchall()
        assert len(indexes) == 1, "Expected idx_jobs_status index to exist"
        conn.close()


def test_scraped_at_index_exists():
    """Test that the scraped_at DESC index is created."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        conn = setup_database(db_path)
        indexes = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_jobs_scraped_at'"
        ).fetchall()
        assert len(indexes) == 1, "Expected idx_jobs_scraped_at index to exist"
        conn.close()


@pytest.mark.xfail(
    strict=False,
    reason="the legacy rejections.db -> jobs.db import was removed from "
           "src/db.py; setup_database() no longer reads job_rejections rows",
)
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


@pytest.mark.xfail(
    strict=False,
    reason="the legacy rejections.db -> jobs.db import was removed from "
           "src/db.py, so there is no one-time migration left to de-duplicate",
)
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


def test_prune_per_status_follows_the_configured_retention(tmp_path):
    """Shipped policy: rejected 90d, unknown 180d, approved never pruned."""
    import datetime

    db_path = str(tmp_path / "jobs.db")
    conn = setup_database(db_path)
    now = datetime.datetime.now()
    rows = [
        ("old-rejected", "rejected", 100, 0),
        ("new-rejected", "rejected", 10, 0),
        ("old-unknown", "unknown", 200, 0),
        ("new-unknown", "unknown", 10, 0),
        ("old-approved", "approved", 400, 1),
    ]
    for name, status, age, notified in rows:
        url = f"http://example.com/{name}"
        store_job(conn, {
            "title": name, "company": "Co", "location": "HK", "url": url,
            "scraped_at": (now - datetime.timedelta(days=age)).isoformat(),
        })
        conn.execute(
            "UPDATE jobs SET status=?, notified=? WHERE id=?",
            (status, notified, job_id(url)),
        )
    conn.commit()

    deleted = prune_per_status(
        conn,
        approved_days=-1,
        rejected_days=90,
        unknown_days=180,
        now=now,
    )
    remaining = {
        row[0] for row in conn.execute("SELECT title FROM jobs").fetchall()
    }
    assert deleted.get("rejected") == 1
    assert deleted.get("unknown") == 1
    assert "new-rejected" in remaining
    assert "new-unknown" in remaining
    assert "old-approved" in remaining
    assert "old-rejected" not in remaining
    assert "old-unknown" not in remaining
    conn.close()


# --- companies: canonical keys, aliases, merged chains, timestamps ----------


def test_store_job_stores_canonical_company_key_for_blocked_variant(tmp_path):
    """A variant absorbed by an active/blocked parent stores parent id + key."""
    conn = setup_database(str(tmp_path / "jobs.db"))
    parent_url = "http://example.com/aia-parent"
    store_job(conn, {
        "title": "Analyst", "company": "AIA", "location": "HK",
        "url": parent_url, "scraped_at": "2024-06-01T00:00:00",
    })
    parent = conn.execute(
        "SELECT id, key FROM companies WHERE key = 'aia'"
    ).fetchone()
    parent_id = int(parent[0])
    assert set_company_status(conn, parent_id, "block") is True
    conn.commit()

    variant_job = {
        "title": "Analyst", "company": "AIA Hong Kong and Macau",
        "location": "HK", "url": "http://example.com/aia-variant",
        "scraped_at": "2024-06-02T00:00:00",
    }
    assert store_job(conn, variant_job) is True

    row = conn.execute(
        "SELECT company_id, company_key FROM jobs WHERE id = ?",
        (job_id(variant_job["url"]),),
    ).fetchone()
    assert tuple(row) == (parent_id, "aia")
    assert variant_job["company_id"] == parent_id
    assert variant_job["company_key"] == "aia"
    # No duplicate company row; raw variant recorded as an alias to parent.
    assert conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0] == 1
    alias = conn.execute(
        "SELECT company_id FROM company_aliases WHERE raw_name = ?",
        ("AIA Hong Kong and Macau",),
    ).fetchone()
    assert alias is not None and int(alias[0]) == parent_id
    conn.close()


def test_alias_through_merged_chain_resolves_to_blocked_parent(tmp_path):
    """alias -> merged leaf -> merged mid -> blocked parent (canonical)."""
    conn = setup_database(str(tmp_path / "jobs.db"))
    cur = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status, "
        "first_seen_at, last_seen_at) "
        "VALUES ('Blocked Parent', 'blocked parent', 'blocked parent', "
        "'blocked', datetime('now'), datetime('now'))"
    )
    parent_id = int(cur.lastrowid)
    mid = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status, "
        "merged_into_id) VALUES ('Blocked Parent Mid', 'blocked parent mid', "
        "'blocked parent mid', 'merged', ?)",
        (parent_id,),
    )
    mid_id = int(mid.lastrowid)
    leaf = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status, "
        "merged_into_id) VALUES ('Blocked Parent Leaf', 'blocked parent leaf', "
        "'blocked parent leaf', 'merged', ?)",
        (mid_id,),
    )
    leaf_id = int(leaf.lastrowid)
    conn.execute(
        "INSERT INTO company_aliases (raw_name, company_id) VALUES (?, ?)",
        ("Legacy Scrape", leaf_id),
    )
    conn.commit()

    assert upsert_company(conn, "Legacy Scrape") == parent_id
    # Alias is repointed directly at the active canonical parent.
    alias = conn.execute(
        "SELECT company_id FROM company_aliases WHERE raw_name = 'Legacy Scrape'"
    ).fetchone()
    assert int(alias[0]) == parent_id
    status = conn.execute(
        "SELECT status FROM companies WHERE id = ?", (parent_id,)
    ).fetchone()[0]
    assert status == "blocked"

    job = {
        "title": "Analyst", "company": "Legacy Scrape", "location": "HK",
        "url": "http://example.com/legacy", "scraped_at": "2024-06-03T00:00:00",
    }
    assert store_job(conn, job) is True
    row = conn.execute(
        "SELECT company_id, company_key FROM jobs WHERE id = ?",
        (job_id(job["url"]),),
    ).fetchone()
    assert tuple(row) == (parent_id, "blocked parent")
    conn.close()


def test_upsert_company_key_matching_merged_row_redirects_to_parent(tmp_path):
    """A raw name whose normalized key is a merged row never returns that row."""
    conn = setup_database(str(tmp_path / "jobs.db"))
    parent = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('New Name', 'new name', 'new name', 'normal')"
    )
    pid = int(parent.lastrowid)
    conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status, merged_into_id) "
        "VALUES ('Old Name', 'old name', 'old name', 'merged', ?)",
        (pid,),
    )
    conn.commit()

    assert upsert_company(conn, "Old Name") == pid
    alias = conn.execute(
        "SELECT company_id FROM company_aliases WHERE raw_name = 'Old Name'"
    ).fetchone()
    assert alias is not None and int(alias[0]) == pid
    merged = conn.execute(
        "SELECT scrape_count FROM companies WHERE key = 'old name'"
    ).fetchone()
    assert int(merged[0]) == 0  # merged row is not touched as active
    conn.close()


def test_resolve_canonical_company_id_guards_merge_cycle(tmp_path):
    """A corrupt merged_into_id cycle terminates instead of looping forever."""
    conn = setup_database(str(tmp_path / "jobs.db"))
    a = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('A', 'cyc a', 'cyc a', 'normal')"
    )
    aid = int(a.lastrowid)
    b = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('B', 'cyc b', 'cyc b', 'normal')"
    )
    bid = int(b.lastrowid)
    conn.execute(
        "UPDATE companies SET status='merged', merged_into_id=? WHERE id=?",
        (bid, aid),
    )
    conn.execute(
        "UPDATE companies SET status='merged', merged_into_id=? WHERE id=?",
        (aid, bid),
    )
    conn.commit()

    resolved = resolve_canonical_company_id(conn, aid)
    assert resolved in (aid, bid)
    conn.close()


def test_upsert_company_prefix_treats_underscore_literally(tmp_path):
    """'a_b' must not prefix-match 'axb' (LIKE treated _ as a wildcard)."""
    conn = setup_database(str(tmp_path / "jobs.db"))
    a_b = upsert_company(conn, "A_B")
    axb = upsert_company(conn, "AXB")
    assert a_b is not None and axb is not None
    assert a_b != axb
    assert conn.execute(
        "SELECT key FROM companies WHERE id = ?", (axb,)
    ).fetchone()[0] == "axb"
    assert conn.execute("SELECT COUNT(*) FROM company_aliases").fetchone()[0] == 0
    # Real prefix variant still auto-aliases to the existing company.
    assert upsert_company(conn, "A_B Corp") == a_b
    conn.close()


def test_company_scrape_count_counts_distinct_jobs_and_alias_fast_path(tmp_path):
    """scrape_count counts distinct job postings; aliases increment like upserts."""
    conn = setup_database(str(tmp_path / "jobs.db"))

    def acme_id() -> int:
        return int(conn.execute(
            "SELECT id FROM companies WHERE key = 'acme'"
        ).fetchone()[0])

    def scrape_count() -> int:
        return int(conn.execute(
            "SELECT scrape_count FROM companies WHERE key = 'acme'"
        ).fetchone()[0])

    job1 = {
        "title": "Analyst", "company": "Acme", "location": "HK",
        "url": "http://example.com/sc1", "scraped_at": "2024-06-01T00:00:00",
    }
    assert store_job(conn, job1) is True
    cid = acme_id()
    assert scrape_count() == 1

    # Duplicate URL store_job must not bump scrape_count.
    assert store_job(conn, dict(job1)) is False
    assert scrape_count() == 1

    store_job(conn, {
        "title": "Analyst", "company": "Acme", "location": "HK",
        "url": "http://example.com/sc2", "scraped_at": "2024-06-02T00:00:00",
    })
    assert scrape_count() == 2

    # Auto-alias path increments and records alias.
    job3 = {
        "title": "Analyst", "company": "Acme Hong Kong", "location": "HK",
        "url": "http://example.com/sc3", "scraped_at": "2024-06-03T00:00:00",
    }
    assert store_job(conn, job3) is True
    assert conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0] == 1
    assert scrape_count() == 3

    # Alias fast path increments for a new job.
    job4 = dict(job3)
    job4["url"] = "http://example.com/sc4"
    assert store_job(conn, job4) is True
    assert scrape_count() == 4
    assert store_job(conn, dict(job4)) is False
    assert scrape_count() == 4

    # Direct call with no job_id counts every call as an observation.
    assert upsert_company(conn, "Acme") == cid
    assert scrape_count() == 5
    conn.close()


def test_company_timestamps_use_utc_sqlite_format_and_ordering(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    for i in range(2):
        store_job(conn, {
            "title": "Analyst", "company": "Acme", "location": "HK",
            "url": f"http://example.com/ts{i}",
            "scraped_at": "2024-06-01T00:00:00",
        })
    row = conn.execute(
        "SELECT first_seen_at, last_seen_at FROM companies WHERE key = 'acme'"
    ).fetchone()
    pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
    assert pattern.match(row[0])
    assert pattern.match(row[1])
    assert row[1] >= row[0]
    conn.close()


# --- pruning ----------------------------------------------------------------


def test_prune_preserves_notified_rows_for_all_statuses(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    now = datetime.datetime.now()
    cases = [
        ("approved-notified", "approved", 100, 1),
        ("approved-unnotified", "approved", 100, 0),
        ("rejected-notified", "rejected", 100, 1),
        ("rejected-unnotified", "rejected", 100, 0),
        ("unknown-notified", "unknown", 100, 1),
        ("unknown-unnotified", "unknown", 100, 0),
    ]
    for name, status, age, notified in cases:
        url = f"http://example.com/p-{name}"
        store_job(conn, {
            "title": name, "company": "Co", "location": "HK", "url": url,
            "scraped_at": (now - datetime.timedelta(days=age)).isoformat(),
        })
        conn.execute(
            "UPDATE jobs SET status = ?, notified = ? WHERE id = ?",
            (status, notified, job_id(url)),
        )
    conn.commit()

    deleted = prune_per_status(
        conn, approved_days=30, rejected_days=30, unknown_days=30, now=now,
    )
    remaining = {
        row[0] for row in conn.execute("SELECT title FROM jobs").fetchall()
    }
    assert deleted["approved"] == 1
    assert deleted["rejected"] == 1
    assert deleted["unknown"] == 1
    assert remaining == {
        "approved-notified", "rejected-notified", "unknown-notified",
    }
    conn.close()


def test_prune_approved_branch_and_application_status_exemption(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    now = datetime.datetime.now()
    cases = [
        ("approved-old", "approved", 100, 0, "none", True),
        ("approved-tracked", "approved", 100, 0, "applied", False),
        ("approved-new", "approved", 1, 0, "none", False),
        ("approved-notified", "approved", 100, 1, "none", False),
        ("rejected-tracked", "rejected", 100, 0, "offered", False),
        ("unknown-tracked", "unknown", 100, 0, "ghosted", False),
    ]
    for name, status, age, notified, app_status, _deleted in cases:
        url = f"http://example.com/a-{name}"
        store_job(conn, {
            "title": name, "company": "Co", "location": "HK", "url": url,
            "scraped_at": (now - datetime.timedelta(days=age)).isoformat(),
        })
        conn.execute(
            "UPDATE jobs SET status = ?, notified = ?, application_status = ? "
            "WHERE id = ?",
            (status, notified, app_status, job_id(url)),
        )
    conn.commit()

    deleted = prune_per_status(
        conn, approved_days=30, rejected_days=30, unknown_days=30, now=now,
    )
    assert deleted["approved"] == 1
    assert deleted["rejected"] == 0
    assert deleted["unknown"] == 0
    remaining = {
        row[0] for row in conn.execute("SELECT title FROM jobs").fetchall()
    }
    assert remaining == {case[0] for case in cases if not case[5]}
    conn.close()


def test_prune_zero_and_minus_one_cutoffs(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    now = datetime.datetime.now()
    old = (now - datetime.timedelta(days=100)).isoformat()
    for name, status, notified in [
        ("approved", "approved", 0),
        ("rejected", "rejected", 0),
        ("unknown", "unknown", 0),
        ("approved-notified", "approved", 1),
    ]:
        url = f"http://example.com/z-{name}"
        store_job(conn, {
            "title": name, "company": "Co", "location": "HK", "url": url,
            "scraped_at": old,
        })
        conn.execute(
            "UPDATE jobs SET status = ?, notified = ? WHERE id = ?",
            (status, notified, job_id(url)),
        )
    conn.commit()

    # -1 never prunes.
    deleted = prune_per_status(
        conn, approved_days=-1, rejected_days=-1, unknown_days=-1, now=now,
    )
    assert all(
        deleted.get(k, 0) == 0
        for k in ("approved", "rejected", "unknown", "legacy")
    )
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 4

    # 0 deletes immediately, except notified=1 rows.
    deleted = prune_per_status(
        conn, approved_days=0, rejected_days=0, unknown_days=0, now=now,
    )
    assert deleted["approved"] == 1
    assert deleted["rejected"] == 1
    assert deleted["unknown"] == 1
    remaining = {
        row[0] for row in conn.execute("SELECT title FROM jobs").fetchall()
    }
    assert remaining == {"approved-notified"}
    conn.close()


def test_prune_legacy_status_cascades_deps_and_honors_exemptions(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    now = datetime.datetime.now()
    old = (now - datetime.timedelta(days=100)).isoformat()
    # Legacy statuses are forbidden by the CHECK constraint; simulate a
    # pre-v3 DB row for this test.
    conn.execute("PRAGMA ignore_check_constraints = ON")
    rows = [
        ("legacy-del", "active", 0, "none"),
        ("legacy-notified", "uncertain", 1, "none"),
        ("legacy-tracked", "active", 0, "applied"),
    ]
    for jid, status, notified, app_status in rows:
        conn.execute(
            "INSERT INTO jobs (id, title, company, url, status, notified, "
            "scraped_at, application_status) VALUES (?, ?, 'Co', ?, ?, ?, ?, ?)",
            (jid, jid, f"http://example.com/{jid}", status, notified, old,
             app_status),
        )
    conn.execute(
        "INSERT INTO verdicts (job_id, pass_number, prompt_version, model, "
        "created_at) VALUES ('legacy-del', 1, 'v1', 'm', '2024-06-01T00:00:00')"
    )
    conn.execute(
        "INSERT INTO decisions (job_id, prompt_version, model, outcome, "
        "aggregated_at) VALUES ('legacy-del', 'v1', 'm', 'reject', "
        "'2024-06-01T00:00:00')"
    )
    conn.commit()

    deleted = prune_per_status(
        conn, approved_days=30, rejected_days=30, unknown_days=30, now=now,
    )
    assert deleted["legacy"] == 1
    remaining = {row[0] for row in conn.execute("SELECT id FROM jobs").fetchall()}
    assert remaining == {"legacy-notified", "legacy-tracked"}
    assert conn.execute(
        "SELECT COUNT(*) FROM verdicts WHERE job_id = 'legacy-del'"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE job_id = 'legacy-del'"
    ).fetchone()[0] == 0
    conn.close()
