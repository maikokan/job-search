from unittest.mock import MagicMock

from src.pipeline import Pipeline


def test_backfill_marks_orphan_no_match_as_rejected(tmp_path, monkeypatch):
    """Orphan active jobs that fail re-classification AND have non-finance role
    get marked rejected.

    With the new UNKNOWN-pass-through semantics: an orphan with gics_code=None
    (treated as UNKNOWN) only gets rejected if role_relevant=False. If the LLM
    says the role is finance-relevant, it passes through.
    """
    from src.db import setup_database, store_job

    db_path = str(tmp_path / 'jobs.db')
    conn = setup_database(db_path)

    # Plant an orphan: active, gics_code=NULL, scraped_at set
    job = {
        'title': 'Investment Analyst',
        'company': 'Unknown Co',
        'location': 'HK',
        'url': 'http://example.com/orphan1',
        'description': 'A' * 100,
        'scraped_at': '2024-06-01T00:00:00',
    }
    store_job(conn, job)
    conn.close()

    # Stub classifier: gics_code=NULL (treated as UNKNOWN), role_relevant=False
    # → should be rejected (role_not_finance_relevant)
    def fake_classify(jobs, ai, cc=None):
        for j in jobs:
            j['gics_code'] = None
            j['_role_relevant'] = False
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)
    # Stub check_role_relevance to prevent real LLM call from overwriting _role_relevant
    monkeypatch.setattr('src.pipeline.check_role_relevance', lambda j, ai: False)

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(desired_gics=[40203020], rejected_gics=[], reject_words=[])
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)
    pipe._backfill_orphans(setup_database(db_path))

    conn = setup_database(db_path)
    row = conn.execute("SELECT status, rejection_reason FROM jobs WHERE id IS NOT NULL").fetchone()
    conn.close()

    assert row[0] == 'rejected', f"Expected rejected, got {row[0]}"
    assert row[1] == 'legacy_orphan_role_not_finance_relevant'


def test_backfill_passes_through_unknown_with_finance_role(tmp_path, monkeypatch):
    """Orphan with gics_code=None and role_relevant=True passes through (kept active)."""
    from src.db import setup_database, store_job

    db_path = str(tmp_path / 'jobs.db')
    conn = setup_database(db_path)

    job = {
        'title': 'Investment Analyst',
        'company': 'Unknown Co',
        'location': 'HK',
        'url': 'http://example.com/orphan2',
        'description': 'A' * 100,
        'scraped_at': '2024-06-01T00:00:00',
    }
    store_job(conn, job)
    conn.close()

    # gics_code=None (UNKNOWN), role_relevant=True → pass through
    def fake_classify(jobs, ai, cc=None):
        for j in jobs:
            j['gics_code'] = None
            j['_role_relevant'] = True
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(desired_gics=[40203020], rejected_gics=[], reject_words=[])
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)
    pipe._backfill_orphans(setup_database(db_path))

    conn = setup_database(db_path)
    row = conn.execute("SELECT status, rejection_reason FROM jobs WHERE id IS NOT NULL").fetchone()
    conn.close()

    assert row[0] == 'active', f"Expected kept active, got {row[0]} rejected with {row[1]}"


def test_backfill_keeps_re_matched_job_active(tmp_path, monkeypatch):
    """Orphan jobs that re-classify to a desired_gics code stay active."""
    from src.db import setup_database, store_job

    db_path = str(tmp_path / 'jobs.db')
    conn = setup_database(db_path)

    job = {
        'title': 'IB Analyst',
        'company': 'BigBank',
        'location': 'HK',
        'url': 'http://example.com/orphan2',
        'description': 'A' * 100,
        'scraped_at': '2024-06-01T00:00:00',
    }
    store_job(conn, job)
    conn.close()

    # Stub classifier to return a matching code
    def fake_classify(jobs, ai, classification_config=None):
        for j in jobs:
            j['gics_code'] = 40203020
            j['industry'] = 'Investment Banking & Brokerage'
            j['gics_confidence'] = 0.9
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(desired_gics=[40203020], rejected_gics=[], reject_words=[])
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)
    pipe._backfill_orphans(setup_database(db_path))

    conn = setup_database(db_path)
    row = conn.execute(
        "SELECT status, gics_code, industry FROM jobs WHERE id IS NOT NULL"
    ).fetchone()
    conn.close()

    assert row[0] == 'active', f"Expected active, got {row[0]}"
    assert row[1] == 40203020
    assert row[2] == 'Investment Banking & Brokerage'


def test_no_ai_skips_gics_and_enrich(monkeypatch):
    """--no-ai skips classify and enrich entirely."""
    classify_called = [False]
    enrich_called = [False]
    monkeypatch.setattr('src.pipeline.classify_gics_batch', lambda *a, **k: classify_called.__setitem__(0, True))
    monkeypatch.setattr('src.pipeline.enrich_batch', lambda *a, **k: enrich_called.__setitem__(0, True))
    monkeypatch.setattr('src.pipeline.notify_telegram', lambda *a, **k: True)

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': ':memory:'}
    }
    validated = MagicMock(desired_gics=[], rejected_gics=[], reject_words=[], no_ai=True)
    pipe = Pipeline(config, validated, no_ai=True, dry_run=False)
    pipe.run()

    assert not classify_called[0], "GICS should be skipped with --no-ai"
    assert not enrich_called[0], "Enrich should be skipped with --no-ai"

def test_dry_run_skips_db_writes(monkeypatch):
    """--dry-run runs full pipeline but skips DB writes."""
    store_called = [False]
    reject_called = [False]
    monkeypatch.setattr('src.pipeline.store_job', lambda *a, **k: store_called.__setitem__(0, True))
    monkeypatch.setattr('src.pipeline.reject_and_remove', lambda *a, **k: reject_called.__setitem__(0, True))
    monkeypatch.setattr('src.pipeline.notify_telegram', lambda *a, **k: True)

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': ':memory:'}
    }
    validated = MagicMock(desired_gics=[], rejected_gics=[], reject_words=[], no_ai=False)
    pipe = Pipeline(config, validated, no_ai=False, dry_run=True)
    pipe.run()

    assert not store_called[0], "store_job should be skipped with --dry-run"
    assert not reject_called[0], "reject_and_remove should be skipped with --dry-run"


def test_consulting_role_irrelevant_rejected(monkeypatch, tmp_path):
    """20202020 job whose role is not finance-relevant is rejected by classify_and_match.

    Gensler interior design at a 20202020-classified firm should NOT pass
    the role-relevance gate, even though it passes the GICS gate.
    """
    from src.db import setup_database
    from src.pipeline import Pipeline

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path).close()

    # Combined classifier: 20202020 (GICS) + role_relevant=False (interior design)
    def fake_classify(jobs, ai, classification_config=None):
        for j in jobs:
            j['gics_code'] = 20202020
            j['industry'] = 'Research & Consulting Services'
            j['gics_confidence'] = 0.95
            j['_role_relevant'] = False  # role-relevance gate fails
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)

    rejected = []
    monkeypatch.setattr(
        'src.pipeline.reject_and_remove',
        lambda conn, j, reason, detail: rejected.append((reason, detail)),
    )

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(
        desired_gics=[20202020], rejected_gics=[], reject_words=[], no_ai=False
    )
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)

    job = {
        'title': 'Student Internship - Interiors - Hong Kong',
        'company': 'Gensler',
        'location': 'Hong Kong',
        'url': 'http://example.com/gensler',
        'description': 'Interior design assignments',
    }
    matched = pipe.classify_and_match(setup_database(db_path), [job])

    assert matched == [], f"Interior design job should not have matched, got {matched}"
    assert len(rejected) == 1, f"Expected 1 rejection, got {len(rejected)}"
    assert rejected[0][0] == 'role_not_finance_relevant', (
        f"Expected 'role_not_finance_relevant', got {rejected[0][0]}"
    )


def test_consulting_role_relevant_kept(monkeypatch, tmp_path):
    """20202020 job with a finance-adjacent role is kept (e.g. restructuring)."""
    from src.db import setup_database
    from src.pipeline import Pipeline

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path).close()

    def fake_classify(jobs, ai, classification_config=None):
        for j in jobs:
            j['gics_code'] = 20202020  # Research & Consulting
            j['industry'] = 'Research & Consulting Services'
            j['gics_confidence'] = 0.9
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)

    # Role-relevance gate: LLM says "yes, this is finance-adjacent"
    monkeypatch.setattr('src.pipeline.check_role_relevance', lambda j, ai: True)

    rejected = []
    monkeypatch.setattr(
        'src.pipeline.reject_and_remove',
        lambda conn, j, reason, detail: rejected.append(reason),
    )

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(
        desired_gics=[20202020], rejected_gics=[], reject_words=[], no_ai=False
    )
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)

    job = {
        'title': 'Intern - Restructuring Advisory',
        'company': 'Interpath',
        'location': 'Hong Kong',
        'url': 'http://example.com/interpath',
        'description': 'Restructuring and advisory work',
    }
    matched = pipe.classify_and_match(setup_database(db_path), [job])

    assert rejected == [], f"Restructuring advisory should not be rejected, got {rejected}"
    assert len(matched) == 1
    assert matched[0]['title'] == 'Intern - Restructuring Advisory'


def test_non_consulting_job_passes_role_gate(monkeypatch, tmp_path):
    """Non-20202020 jobs pass the role-relevance gate (relevant=True)."""
    from src.db import setup_database
    from src.pipeline import Pipeline

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path).close()

    def fake_classify(jobs, ai, classification_config=None):
        for j in jobs:
            j['gics_code'] = 40203010  # Asset Management — not consulting
            j['industry'] = 'Asset Management & Custody Banks'
            j['gics_confidence'] = 0.95
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)

    # Role-relevance gate: LLM says "yes, this is a finance role"
    monkeypatch.setattr('src.pipeline.check_role_relevance', lambda j, ai: True)

    rejected = []
    monkeypatch.setattr(
        'src.pipeline.reject_and_remove',
        lambda conn, j, reason, detail: rejected.append(reason),
    )

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(
        desired_gics=[40203010], rejected_gics=[], reject_words=[], no_ai=False
    )
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)

    job = {
        'title': 'Investment Analyst Intern',
        'company': 'BlackRock',
        'location': 'Hong Kong',
        'url': 'http://example.com/blackrock',
        'description': 'AM internship',
    }
    matched = pipe.classify_and_match(setup_database(db_path), [job])

    assert rejected == [], f"AM job should not be rejected, got {rejected}"
    assert len(matched) == 1


def test_backfill_default_off_does_not_run(monkeypatch, tmp_path):
    """Without --backfill, _backfill_orphans is NOT called."""
    from src.db import setup_database
    from src.pipeline import Pipeline

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path).close()

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(
        desired_gics=[40203010], rejected_gics=[], reject_words=[], no_ai=False
    )
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False, backfill=False)

    called = []
    monkeypatch.setattr(pipe, '_backfill_orphans', lambda c: called.append('orphans'))
    monkeypatch.setattr(pipe, '_backfill_consulting_gate', lambda c, a: called.append('consulting'))

    # Stub scrape to no-op so the run completes without external calls
    monkeypatch.setattr('src.pipeline.search_all', lambda terms, locations, cfg: [])

    pipe.run()

    assert 'orphans' not in called, f"Backfill should be off by default; got {called}"
    assert 'consulting' not in called, f"Backfill should be off by default; got {called}"


def test_backfill_flag_runs_when_set(monkeypatch, tmp_path):
    """With --backfill, _backfill_orphans IS called."""
    from src.db import setup_database
    from src.pipeline import Pipeline

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path).close()

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(
        desired_gics=[40203010], rejected_gics=[], reject_words=[], no_ai=False
    )
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False, backfill=True)

    called = []
    monkeypatch.setattr(pipe, '_backfill_orphans', lambda c: called.append('orphans'))
    monkeypatch.setattr(pipe, '_backfill_consulting_gate', lambda c, a: called.append('consulting'))
    monkeypatch.setattr('src.pipeline.search_all', lambda terms, locations, cfg: [])

    pipe.run()

    assert 'orphans' in called, f"Backfill should run with --backfill; got {called}"
    assert 'consulting' in called, f"Backfill should run with --backfill; got {called}"


def test_unknown_with_finance_role_passes_through(monkeypatch, tmp_path):
    """A job with gics_code=0 (UNKNOWN) and role_relevant=True is matched (notified)."""
    from src.db import setup_database
    from src.pipeline import Pipeline

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path).close()

    def fake_classify(jobs, ai, classification_config=None):
        for j in jobs:
            j['gics_code'] = 0  # UNKNOWN_CODE
            j['industry'] = ''
            j['gics_confidence'] = 0.0
            j['_role_relevant'] = True  # role is finance-relevant
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(
        desired_gics=[40203010], rejected_gics=[], reject_words=[], no_ai=False
    )
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)

    job = {
        'title': 'Equity Research Intern',
        'company': 'ObscureCo',
        'location': 'Hong Kong',
        'url': 'http://example.com/obscureco',
        'description': 'unrecognized company name',
    }
    matched = pipe.classify_and_match(setup_database(db_path), [job])

    assert len(matched) == 1, f"UNKNOWN + finance role should pass through, got {matched}"
    assert matched[0]['gics_code'] == 0
    assert matched[0]['_role_relevant'] is True


def test_unknown_with_non_finance_role_rejected(monkeypatch, tmp_path):
    """A job with gics_code=0 (UNKNOWN) and role_relevant=False is rejected."""
    from src.db import setup_database
    from src.pipeline import Pipeline

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path).close()

    def fake_classify(jobs, ai, classification_config=None):
        for j in jobs:
            j['gics_code'] = 0  # UNKNOWN_CODE
            j['industry'] = ''
            j['gics_confidence'] = 0.0
            j['_role_relevant'] = False  # role is NOT finance-relevant
    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)

    rejected = []
    monkeypatch.setattr(
        'src.pipeline.reject_and_remove',
        lambda conn, j, reason, detail: rejected.append((reason, detail)),
    )

    config = {
        'search': {'terms': [], 'locations': []},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path},
    }
    validated = MagicMock(
        desired_gics=[40203010], rejected_gics=[], reject_words=[], no_ai=False
    )
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)

    job = {
        'title': 'Marketing Intern',
        'company': 'ObscureCo',
        'location': 'Hong Kong',
        'url': 'http://example.com/obscureco2',
        'description': 'unrecognized company name',
    }
    matched = pipe.classify_and_match(setup_database(db_path), [job])

    assert len(matched) == 0, f"UNKNOWN + non-finance role should be rejected, got {matched}"
    assert len(rejected) == 1
    assert rejected[0][0] == 'role_not_finance_relevant'


# --- W15: notify() splits matched vs UNKNOWN ----------------------------


def test_notify_splits_unknown_jobs_from_main_message(monkeypatch):
    """W15: UNKNOWN_CODE jobs are routed to the daily digest, NOT the main
    Telegram notification. main notify_telegram() should only receive jobs
    with a real GICS code.
    """
    from src.gics import UNKNOWN_CODE

    sent_to_main: list[list] = []
    sent_to_digest: list[list] = []

    def fake_main(jobs):
        sent_to_main.append(list(jobs))
        return True

    def fake_digest(jobs, *, force=False):
        sent_to_digest.append(list(jobs))
        return True

    monkeypatch.setattr('src.pipeline.notify_telegram', fake_main)
    monkeypatch.setattr('src.pipeline.notify_unknowns_digest', fake_digest)

    pipe = Pipeline.__new__(Pipeline)  # bypass __init__
    pipe._db_path = ':memory:'

    matched = [
        {'url': 'http://example.com/a', 'gics_code': 40203010, 'company': 'GS'},
        {'url': 'http://example.com/b', 'gics_code': UNKNOWN_CODE, 'company': 'ObscureCo'},
        {'url': 'http://example.com/c', 'gics_code': 40101010, 'company': 'JPM'},
    ]

    returned_matched, returned_unknown = pipe.notify(matched)

    # Main message: only non-UNKNOWN
    assert len(sent_to_main) == 1
    main_jobs = sent_to_main[0]
    assert len(main_jobs) == 2
    assert all(j['gics_code'] != UNKNOWN_CODE for j in main_jobs)

    # Returned tuples
    assert len(returned_matched) == 2
    assert len(returned_unknown) == 1
    assert returned_unknown[0]['company'] == 'ObscureCo'

    # Digest NOT called by notify() itself — it's the pipeline.run() that
    # calls send_unknowns_digest() afterwards.
    assert sent_to_digest == []


def test_pipeline_send_unknowns_digest_called_after_notify(monkeypatch, tmp_path):
    """W15: Pipeline.run() routes the unknowns to the digest after notify()."""
    from src.db import setup_database
    from src.gics import UNKNOWN_CODE

    db_path = str(tmp_path / 'jobs.db')
    setup_database(db_path)

    # Stub classifier to make 1 known + 1 UNKNOWN job
    def fake_classify(jobs, ai, cc=None):
        jobs[0]['gics_code'] = 40203010
        jobs[0]['gics_confidence'] = 0.95
        jobs[0]['_role_relevant'] = True
        jobs[1]['gics_code'] = UNKNOWN_CODE
        jobs[1]['gics_confidence'] = 0.0
        jobs[1]['_role_relevant'] = True

    monkeypatch.setattr('src.pipeline.classify_gics_batch', fake_classify)
    monkeypatch.setattr('src.pipeline.enrich_batch', lambda *a, **k: None)
    monkeypatch.setattr('src.pipeline.prune_old', lambda conn, days: None)

    digest_calls: list[list] = []

    def fake_main(jobs):
        return True

    def fake_digest(jobs, *, force=False):
        digest_calls.append(list(jobs))
        return True

    monkeypatch.setattr('src.pipeline.notify_telegram', fake_main)
    monkeypatch.setattr('src.pipeline.notify_unknowns_digest', fake_digest)

    config = {
        'search': {'terms': ['intern'], 'locations': ['Hong Kong']},
        'ai': {'classify_batch_size': 5, 'enrich_batch_size': 5},
        'database': {'path': db_path, 'retention_days': 365},
        'desired_gics': [40203010],  # only banks pass
    }
    validated = MagicMock(
        desired_gics=[40203010], rejected_gics=[], reject_words=[], no_ai=False
    )

    # Stub the scrape step to return 2 jobs
    def fake_search_all(*args, **kwargs):
        return [
            {
                'title': 'IB Analyst Intern',
                'company': 'Goldman Sachs',
                'location': 'Hong Kong',
                'url': 'http://example.com/gs',
                'description': 'IB analyst role',
                'scraped_at': '2026-06-25T00:00:00',
            },
            {
                'title': 'Search Analyst',
                'company': 'ObscureCo',
                'location': 'Hong Kong',
                'url': 'http://example.com/oc',
                'description': 'unrecognized',
                'scraped_at': '2026-06-25T00:00:00',
            },
        ]

    monkeypatch.setattr('src.pipeline.search_all', fake_search_all)

    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)
    pipe.classification_config = MagicMock(reclassify_unknowns=False)
    pipe.run()

    # Verify digest was called with the UNKNOWN job only
    assert len(digest_calls) == 1
    digest_jobs = digest_calls[0]
    assert len(digest_jobs) == 1
    assert digest_jobs[0]['gics_code'] == UNKNOWN_CODE
    assert digest_jobs[0]['company'] == 'ObscureCo'
