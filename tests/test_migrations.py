"""Regression tests for the schema_version stamping bug in src/db.py.

Bug (fixed): `apply_v2_migrations` never stamped versions 2, 3, 5 and 6 into
`schema_version`, so the v6 block re-ran on every connection. Its
`UPDATE companies ... WHERE article = 'blacklist'` then raised
`OperationalError: no such column: article` on the third open of a fresh
database. The live DB was shielded only by stamps written by an older build.

These tests use `tmp_path` exclusively — they never touch data/jobs.db.
"""
import datetime
import re
import sqlite3

import pytest

from src.db import (
    SCHEMA_VERSION,
    apply_v2_migrations,
    job_id,
    setup_database,
    store_job,
)


def _versions(conn: sqlite3.Connection) -> list[int]:
    return [row[0] for row in conn.execute("SELECT version FROM schema_version")]


def test_setup_database_succeeds_on_fresh_path_and_on_repeat_opens(tmp_path):
    """setup_database() must work on a fresh file, and on the 2nd/3rd/4th open.

    Before the fix, the third open of a fresh DB raised
    `sqlite3.OperationalError: no such column: article`.
    """
    db_path = tmp_path / "jobs.db"

    for _ in range(4):  # 1 fresh + 3 re-opens
        conn = setup_database(str(db_path))
        try:
            # A trivial query proves the connection is usable, not just open.
            conn.execute("SELECT COUNT(*) FROM jobs").fetchone()
        finally:
            conn.close()

    assert db_path.exists()


def test_schema_version_contains_every_version_up_to_current(tmp_path):
    """Every migration from 2 through SCHEMA_VERSION is stamped exactly once."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    try:
        versions = _versions(conn)
    finally:
        conn.close()

    expected = set(range(2, SCHEMA_VERSION + 1))
    missing = expected - set(versions)
    assert not missing, f"schema_version is missing stamps for versions {sorted(missing)}"
    assert versions.count(SCHEMA_VERSION) == 1


def test_companies_table_has_status_column(tmp_path):
    """v6 replaced the `article` column with `status` (normal|blocked|starred)."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(companies)").fetchall()}
    finally:
        conn.close()

    assert "status" in cols
    assert "article" not in cols


def test_apply_v2_migrations_is_idempotent(tmp_path):
    """Calling apply_v2_migrations twice on the same connection must neither
    raise nor duplicate rows."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    try:
        apply_v2_migrations(conn)
        conn.commit()

        def snapshot():
            return {
                "schema_version_rows": conn.execute(
                    "SELECT COUNT(*) FROM schema_version"
                ).fetchone()[0],
                "distinct_versions": len(set(_versions(conn))),
                "companies": conn.execute(
                    "SELECT COUNT(*) FROM companies"
                ).fetchone()[0],
            }

        first = snapshot()
        apply_v2_migrations(conn)
        conn.commit()
        second = snapshot()
    finally:
        conn.close()

    assert first == second
    # One row per version: no duplicates from the second pass.
    assert first["schema_version_rows"] == first["distinct_versions"]


def test_reopen_after_writes_does_not_rerun_v6(tmp_path):
    """A DB that holds data must survive a re-open (the v6 UPDATE would touch
    the companies table if it re-ran)."""
    db_path = tmp_path / "jobs.db"

    conn = setup_database(str(db_path))
    conn.execute(
        "INSERT INTO companies (name, key, normalized_name) VALUES (?, ?, ?)",
        ("Acme", "acme", "acme"),
    )
    conn.commit()
    conn.close()

    conn = setup_database(str(db_path))
    try:
        row = conn.execute(
            "SELECT status FROM companies WHERE key = 'acme'"
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    assert row[0] == "normal"


def test_schema_version_stamps_use_utc_sqlite_format(tmp_path):
    """Every applied_at (including new stamps) is UTC 'YYYY-MM-DD HH:MM:SS'."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    try:
        rows = conn.execute(
            "SELECT version, applied_at FROM schema_version ORDER BY version"
        ).fetchall()
    finally:
        conn.close()
    assert {int(r[0]) for r in rows} == set(range(2, SCHEMA_VERSION + 1))
    pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
    for _version, applied_at in rows:
        assert pattern.match(applied_at), f"non-UTC applied_at: {applied_at!r}"


def test_stamped_missing_columns_recover_and_repeated_setup_is_noop(tmp_path):
    """v4/v7/v9/v10 columns are restored when stamps exist but columns don't."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    job = {
        "title": "Analyst", "company": "Acme", "location": "HK",
        "url": "http://example.com/recover",
        "scraped_at": "2024-06-01T00:00:00",
    }
    assert store_job(conn, job) is True
    jid = job_id(job["url"])

    # Simulate a stamped-but-missing-column DB (partial restore / old build).
    for idx in (
        "idx_jobs_company_id", "idx_jobs_company_key", "idx_jobs_run_id",
        "idx_jobs_application_status", "idx_jobs_applied_at",
        "idx_jobs_user_rating",
    ):
        conn.execute(f"DROP INDEX IF EXISTS {idx}")
    for col in (
        "company_id", "company_key", "run_id",
        "application_status", "applied_at", "responded_at", "user_rating",
    ):
        conn.execute(f"ALTER TABLE jobs DROP COLUMN {col}")
    conn.commit()
    # Stamps are intentionally left in place.
    assert {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}.isdisjoint(
        {"company_id", "company_key", "run_id", "application_status",
         "applied_at", "responded_at", "user_rating"}
    )
    conn.close()

    conn = setup_database(str(db_path))
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        assert {
            "company_id", "company_key", "run_id", "application_status",
            "applied_at", "responded_at", "user_rating",
        } <= cols
        row = conn.execute(
            "SELECT company_id, company_key, application_status, user_rating "
            "FROM jobs WHERE id = ?",
            (jid,),
        ).fetchone()
        assert row[0] is not None
        assert row[1] == "acme"
        assert row[2] == "none"
        assert row[3] is None
        versions = _versions(conn)
        assert sorted(versions) == list(range(2, SCHEMA_VERSION + 1))

        def snapshot():
            return {
                "versions": conn.execute(
                    "SELECT version, applied_at FROM schema_version "
                    "ORDER BY version"
                ).fetchall(),
                "jobs": conn.execute(
                    "SELECT id, company_id, company_key, status FROM jobs "
                    "ORDER BY id"
                ).fetchall(),
                "companies": conn.execute(
                    "SELECT id, key, scrape_count, first_seen_at, last_seen_at "
                    "FROM companies ORDER BY id"
                ).fetchall(),
            }

        first = snapshot()
    finally:
        conn.close()

    conn = setup_database(str(db_path))
    try:
        second = {
            "versions": conn.execute(
                "SELECT version, applied_at FROM schema_version ORDER BY version"
            ).fetchall(),
            "jobs": conn.execute(
                "SELECT id, company_id, company_key, status FROM jobs ORDER BY id"
            ).fetchall(),
            "companies": conn.execute(
                "SELECT id, key, scrape_count, first_seen_at, last_seen_at "
                "FROM companies ORDER BY id"
            ).fetchall(),
        }
    finally:
        conn.close()
    assert [tuple(r) for r in first["versions"]] == [
        tuple(r) for r in second["versions"]
    ]
    assert [tuple(r) for r in first["jobs"]] == [
        tuple(r) for r in second["jobs"]
    ]
    assert [tuple(r) for r in first["companies"]] == [
        tuple(r) for r in second["companies"]
    ]


def test_v4_backfill_normalizes_company_timestamps_to_utc(tmp_path):
    """Legacy jobs.scraped_at ISO values become UTC SQLite company timestamps."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    conn.execute("DELETE FROM companies")
    conn.execute("DELETE FROM schema_version WHERE version = 4")
    for i, scraped in enumerate(
        ("2024-06-01T12:00:00", "2024-06-03T12:00:00")
    ):
        conn.execute(
            "INSERT INTO jobs (id, title, company, url, scraped_at, status) "
            "VALUES (?, ?, 'Legacy Co', ?, ?, 'unknown')",
            (f"legacy-{i}", "Analyst", f"http://example.com/legacy-{i}", scraped),
        )
    conn.commit()
    conn.close()

    conn = setup_database(str(db_path))
    try:
        row = conn.execute(
            "SELECT first_seen_at, last_seen_at FROM companies "
            "WHERE key = 'legacy co'"
        ).fetchone()
        assert row is not None
        pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
        assert pattern.match(row[0])
        assert pattern.match(row[1])
        assert row[1] >= row[0]
        linked = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE company_key = 'legacy co' "
            "AND company_id IS NOT NULL"
        ).fetchone()[0]
        assert linked == 2
    finally:
        conn.close()


def test_v8_repoints_aliases_and_ignores_underscore_wildcard(tmp_path):
    """v8 must not merge 'axb' into blocked 'a_b' and must repoint aliases."""
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    blocked = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('A_B', 'a_b', 'a_b', 'blocked')"
    )
    blocked_id = int(blocked.lastrowid)
    axb = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('AXB', 'axb', 'axb', 'normal')"
    )
    axb_id = int(axb.lastrowid)
    variant = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('A_BC', 'a_bc', 'a_bc', 'normal')"
    )
    variant_id = int(variant.lastrowid)
    # An existing alias that points at the variant must follow the merge.
    conn.execute(
        "INSERT INTO company_aliases (raw_name, company_id) VALUES (?, ?)",
        ("A_BC Legacy", variant_id),
    )
    conn.execute(
        "INSERT INTO jobs (id, title, company, url, status, scraped_at, "
        "company_id, company_key) VALUES "
        "('job-axb', 'Analyst', 'AXB', 'http://x/axb', 'approved', "
        "'2024-06-01T00:00:00', ?, 'axb')",
        (axb_id,),
    )
    conn.execute(
        "INSERT INTO jobs (id, title, company, url, status, scraped_at, "
        "company_id, company_key) VALUES "
        "('job-variant', 'Analyst', 'A_BC', 'http://x/variant', 'approved', "
        "'2024-06-01T00:00:00', ?, 'a_bc')",
        (variant_id,),
    )
    conn.execute("DELETE FROM schema_version WHERE version = 8")
    conn.commit()
    conn.close()

    conn = setup_database(str(db_path))
    try:
        axb_row = conn.execute(
            "SELECT status, merged_into_id FROM companies WHERE id = ?",
            (axb_id,),
        ).fetchone()
        assert tuple(axb_row) == ("normal", None)
        var_row = conn.execute(
            "SELECT status, merged_into_id FROM companies WHERE id = ?",
            (variant_id,),
        ).fetchone()
        assert tuple(var_row) == ("merged", blocked_id)

        aliases = {
            row[0]: int(row[1])
            for row in conn.execute(
                "SELECT raw_name, company_id FROM company_aliases"
            ).fetchall()
        }
        assert aliases["A_BC"] == blocked_id
        assert aliases["A_BC Legacy"] == blocked_id

        axb_job = conn.execute(
            "SELECT company_id, company_key, status FROM jobs WHERE id='job-axb'"
        ).fetchone()
        assert tuple(axb_job) == (axb_id, "axb", "approved")
        variant_job = conn.execute(
            "SELECT company_id, company_key, status, rejection_reason "
            "FROM jobs WHERE id='job-variant'"
        ).fetchone()
        assert tuple(variant_job) == (
            blocked_id, "a_b", "rejected", "company_blocked",
        )
    finally:
        conn.close()


def test_v14_reconciles_legacy_alias_merge_job_keys_and_timestamps(tmp_path):
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    conn.execute("DELETE FROM schema_version WHERE version = 14")
    parent = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status, "
        "first_seen_at, last_seen_at) VALUES "
        "('Blocked Parent', 'blocked parent', 'blocked parent', 'blocked', "
        "'2026-01-02T03:04:05', '2026-01-01T00:00:00')"
    )
    pid = int(parent.lastrowid)
    variant = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status, "
        "merged_into_id) VALUES "
        "('Blocked Parent HK', 'blocked parent hk', 'blocked parent hk', "
        "'merged', ?)",
        (pid,),
    )
    vid = int(variant.lastrowid)
    conn.execute(
        "INSERT INTO company_aliases (raw_name, company_id) VALUES "
        "('Blocked Parent HK Scrape', ?)",
        (vid,),
    )
    conn.execute(
        "INSERT INTO jobs (id, title, company, url, status, scraped_at, "
        "company_id, company_key) VALUES "
        "('legacy-job', 'Analyst', 'Blocked Parent HK', 'http://x/legacy', "
        "'approved', '2026-01-01T00:00:00', ?, 'blocked parent hk')",
        (vid,),
    )
    # Simulate old local-ISO applied_at shape.
    conn.execute(
        "UPDATE schema_version SET applied_at = '2026-01-01T12:00:00' "
        "WHERE version = 2"
    )
    conn.commit()
    conn.close()

    conn = setup_database(str(db_path))
    try:
        alias = conn.execute(
            "SELECT company_id FROM company_aliases WHERE raw_name = "
            "'Blocked Parent HK Scrape'"
        ).fetchone()
        assert int(alias[0]) == pid
        job = conn.execute(
            "SELECT company_id, company_key FROM jobs WHERE id = 'legacy-job'"
        ).fetchone()
        assert tuple(job) == (pid, "blocked parent")
        pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
        for row in conn.execute(
            "SELECT first_seen_at, last_seen_at FROM companies"
        ).fetchall():
            assert pattern.match(row[0])
            assert pattern.match(row[1])
            assert row[1] >= row[0]
        applied = conn.execute(
            "SELECT applied_at FROM schema_version WHERE version = 2"
        ).fetchone()[0]
        assert pattern.match(applied)
        assert conn.execute(
            "SELECT 1 FROM schema_version WHERE version = 14"
        ).fetchone() is not None
    finally:
        conn.close()


def test_v14_repairs_stale_key_on_active_canonical_company(tmp_path):
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    company = conn.execute(
        "INSERT INTO companies (name, key, normalized_name, status) "
        "VALUES ('Active Co', 'activeco', 'activeco', 'normal')"
    )
    cid = int(company.lastrowid)
    conn.execute(
        "INSERT INTO jobs (id, title, company, url, status, scraped_at, "
        "company_id, company_key) VALUES "
        "('stale-key-job', 'Analyst', 'Active Co', 'http://x/stale', "
        "'approved', '2026-01-01T00:00:00', ?, 'variant raw key')",
        (cid,),
    )
    conn.execute("DELETE FROM schema_version WHERE version = 14")
    conn.commit()
    conn.close()

    conn = setup_database(str(db_path))
    try:
        row = conn.execute(
            "SELECT company_key FROM jobs WHERE id='stale-key-job'"
        ).fetchone()
        assert row[0] == "activeco"
    finally:
        conn.close()


def test_orphan_adoption_uses_45_minute_threshold_and_spares_finished(tmp_path):
    db_path = tmp_path / "jobs.db"
    conn = setup_database(str(db_path))
    now = datetime.datetime.now()
    old = (now - datetime.timedelta(minutes=60)).isoformat()
    recent = (now - datetime.timedelta(minutes=30)).isoformat()
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, error) "
        "VALUES (1, ?, NULL, NULL)", (old,)
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, error) "
        "VALUES (2, ?, NULL, NULL)", (recent,)
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, error) "
        "VALUES (3, ?, ?, NULL)", (old, old)
    )
    conn.execute(
        "INSERT INTO runs (id, started_at, finished_at, error) "
        "VALUES (4, ?, NULL, 'boom')", (old,)
    )
    conn.commit()
    conn.close()

    conn = setup_database(str(db_path))
    try:
        rows = {
            int(r[0]): tuple(r[1:])
            for r in conn.execute(
                "SELECT id, finished_at, error FROM runs ORDER BY id"
            ).fetchall()
        }
    finally:
        conn.close()

    assert rows[1][0] is not None
    assert rows[1][1].startswith("orphaned:")
    assert rows[2] == (None, None)
    assert rows[3] == (old, None)
    assert rows[4] == (None, "boom")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
