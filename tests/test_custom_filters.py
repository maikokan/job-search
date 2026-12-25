"""Tests for user-defined free-text custom filters.

Covers config validation, prompt injection, verdict parsing, aggregation,
orchestrator persistence, the v13 migration, pipeline rejection, and the
Settings -> Filters UI.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml as _yaml

from src.classification_models import (
    Decision,
    Verdict,
    ViolatedFilter,
    aggregate_verdicts,
)
from src.config import (
    MAX_FILTER_LENGTH,
    MAX_FILTERS,
    normalize_filters,
    validate_config,
)
from src.db import apply_v2_migrations, job_id, setup_database, store_job
from src.gics import (
    GICS_SYSTEM_PROMPT,
    build_classification_prompt,
    classification_prompt_version,
)
from src.multi_pass import (
    build_verdict_from_response,
    build_verdicts_from_response,
)
from src.orchestrate import classify_and_persist
from src.pipeline import Pipeline

# --- config -----------------------------------------------------------------


def test_validate_config_parses_filters():
    cfg = validate_config(
        {
            "filters": [
                "Reject if the posting requires fluent Cantonese.",
                "Reject if the posting requires more than 5 years of experience.",
            ],
            "ai": {"endpoint": ""},
        },
        no_ai=True,
    )
    assert cfg.filters == [
        "Reject if the posting requires fluent Cantonese.",
        "Reject if the posting requires more than 5 years of experience.",
    ]


def test_validate_config_filter_missing_defaults_to_empty():
    cfg = validate_config({"ai": {"endpoint": ""}}, no_ai=True)
    assert cfg.filters == []


def test_normalize_filters_collapses_whitespace_and_drops_blanks():
    assert normalize_filters(["  no   fit\nplease  ", "", "   "]) == ["no fit please"]


def test_normalize_filters_rejects_too_many():
    with pytest.raises(ValueError, match=f"at most {MAX_FILTERS}"):
        normalize_filters([f"rule {i}" for i in range(MAX_FILTERS + 1)])


def test_normalize_filters_rejects_too_long():
    with pytest.raises(ValueError, match=str(MAX_FILTER_LENGTH)):
        normalize_filters(["x" * (MAX_FILTER_LENGTH + 1)])


def test_normalize_filters_rejects_non_list_and_non_string_items():
    with pytest.raises(ValueError, match="list of text"):
        normalize_filters("not a list")
    with pytest.raises(ValueError, match="text entry"):
        normalize_filters([123])


# --- prompt -----------------------------------------------------------------


def test_prompt_without_filters_is_base_prompt():
    assert build_classification_prompt([]) == GICS_SYSTEM_PROMPT
    assert build_classification_prompt(None) == GICS_SYSTEM_PROMPT


def test_prompt_injects_numbered_custom_filters_before_output_format():
    filters = [
        "Reject if fluent Cantonese is required.",
        "Reject if more than 5 years of experience is required.",
    ]
    prompt = build_classification_prompt(filters)
    assert "CUSTOM FILTERS" in prompt
    assert "[0] Reject if fluent Cantonese is required." in prompt
    assert "[1] Reject if more than 5 years of experience is required." in prompt
    assert prompt.index("CUSTOM FILTERS") < prompt.index("## OUTPUT FORMAT")
    assert '"violated_filters"' in prompt
    assert "fit' MUST be 'no'" in prompt


def test_base_prompt_no_longer_hardcodes_experience_threshold():
    assert "N >= 3" not in GICS_SYSTEM_PROMPT
    assert "3+ years" not in GICS_SYSTEM_PROMPT


def test_prompt_version_tracks_filter_content():
    a = classification_prompt_version(["rule one"])
    b = classification_prompt_version(["rule one"])
    c = classification_prompt_version(["rule two"])
    assert a == b
    assert a != c
    assert a.startswith("multipass-v5-")


# --- parsing ------------------------------------------------------------------


def test_prompt_injects_three_filters_including_sales_with_indices():
    filters = [
        "Reject if the posting requires fluent Cantonese.",
        "Reject if the posting requires more than 5 years of experience.",
        "Reject roles whose main job is selling or acquiring clients.",
    ]
    prompt = build_classification_prompt(filters)
    for i, rule in enumerate(filters):
        assert f"[{i}] {rule}" in prompt
    assert "Evaluate EVERY filter for EVERY job" in prompt
    assert "a posting can violate more than one filter" in prompt
    assert "VERBATIM quote" in prompt
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [
            {"index": 2, "evidence": "Institutional Sales"},
        ],
    }])
    v = build_verdict_from_response(
        raw, 0, "v1", "m", seed=1, filters=filters,
    )
    assert v.fit == "no"
    assert v.violated_filters[0].index == 2
    assert v.violated_filters[0].rule == filters[2]


def test_batch_parser_grounds_evidence_per_job():
    filters = ["Reject if fluent Cantonese is required."]
    raw = json.dumps([
        {
            "index": 0, "code": 40203020, "fit": "yes",
            "fit_confidence": 0.9,
            "violated_filters": [
                {"index": 0, "evidence": "Fluent Cantonese required"},
            ],
        },
        {
            "index": 1, "code": 40203020, "fit": "yes",
            "fit_confidence": 0.9,
            "violated_filters": [
                {"index": 0, "evidence": "Native Cantonese is required"},
            ],
        },
    ])
    parsed = build_verdicts_from_response(
        raw, n_jobs=2, pass_number=1, prompt_version="v1",
        model="m", seed=1, filters=filters,
        source_texts=[
            "Equity Research Intern\nBuild models and write notes.",
            "Client Analyst\nNative Cantonese required for coverage.",
        ],
    )
    assert parsed[0] is not None
    assert parsed[0].violated_filters == []
    assert parsed[0].fit == "yes"
    assert parsed[1] is not None
    assert len(parsed[1].violated_filters) == 1
    assert parsed[1].fit == "no"


def test_parse_violated_filter_maps_rule_and_forces_fit_no():
    filters = ["No fluent Cantonese required.", "No 5+ years experience."]
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "fit": "yes",
        "fit_confidence": 0.95,
        "role_relevant": True,
        "violated_filters": [
            {"index": 0, "evidence": "Native Cantonese is required"},
        ],
    }])
    v = build_verdict_from_response(
        raw, 0, "v1", "m", seed=1, filters=filters,
    )
    assert v.fit == "no"
    assert len(v.violated_filters) == 1
    assert v.violated_filters[0].index == 0
    assert v.violated_filters[0].rule == filters[0]
    assert v.violated_filters[0].evidence == "Native Cantonese is required"


def test_parse_drops_out_of_range_and_malformed_violations():
    filters = ["Only rule."]
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [
            {"index": 4, "evidence": "invented"},
            {"index": -1, "evidence": "negative"},
            {"index": True, "evidence": "bool"},
            {"index": "0", "evidence": "string"},
            {"nope": 1},
            {"index": 0, "evidence": "  real\n requirement  "},
            {"index": 0, "evidence": "duplicate"},
        ],
    }])
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1, filters=filters)
    assert len(v.violated_filters) == 1
    assert v.violated_filters[0].index == 0
    assert v.violated_filters[0].evidence == "real requirement"


def test_unormalized_filter_list_numbers_and_maps_consistently():
    """Direct callers with blank/whitespace entries must still echo rule [0]."""
    filters = ["   ", "  No   Cantonese  "]
    prompt = build_classification_prompt(filters)
    assert "[0] No Cantonese" in prompt
    assert "[1]" not in prompt
    raw = json.dumps([{
        "index": 0, "code": 40203020, "fit": "yes",
        "violated_filters": [{"index": 0, "evidence": "Native Cantonese"}],
    }])
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1, filters=filters)
    assert v.violated_filters[0].rule == "No Cantonese"


def test_parse_tolerates_preamble_with_brackets():
    filters = ["No Cantonese."]
    raw = (
        "Note [draft]: here is the result\n"
        '[{"index": 0, "code": 40203020, "fit": "yes", '
        '"violated_filters": [{"index": 0, "evidence": "Native Cantonese"}]}]'
        "\nDone."
    )
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1, filters=filters)
    assert v.fit == "no"
    assert v.violated_filters[0].rule == "No Cantonese."


def test_parse_tolerates_trailing_note_after_json_array():
    filters = ["No Cantonese."]
    raw = (
        '[{"index": 0, "code": 40203020, "fit": "yes", '
        '"violated_filters": [{"index": 0, "evidence": "Native Cantonese"}]}]'
        "\n\nNote: filter 1 was not triggered."
    )
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1, filters=filters)
    assert v.fit == "no"
    assert v.violated_filters[0].rule == "No Cantonese."


def test_parse_without_configured_filters_drops_violations_and_keeps_fit():
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "fit": "yes",
        "fit_confidence": 0.9,
        "violated_filters": [{"index": 0, "evidence": "Native Cantonese"}],
    }])
    v = build_verdict_from_response(raw, 0, "v1", "m", seed=1, filters=[])
    assert v.fit == "yes"
    assert v.violated_filters == []


def test_batch_parser_threads_filters():
    filters = ["No Cantonese."]
    raw = json.dumps([{
        "index": 0,
        "code": 40203020,
        "fit": "yes",
        "violated_filters": [{"index": 0, "evidence": "Cantonese required"}],
    }])
    parsed = build_verdicts_from_response(
        raw, n_jobs=1, pass_number=1, prompt_version="v1",
        model="m", seed=1, filters=filters,
    )
    assert parsed[0] is not None
    assert parsed[0].fit == "no"
    assert parsed[0].violated_filters[0].rule == "No Cantonese."


# --- aggregation --------------------------------------------------------------


def test_aggregate_any_violation_rejects_even_with_yes_votes():
    yes = Verdict(
        pass_number=1, prompt_version="v1", model="m", fit="yes",
        fit_confidence=0.9, gics_code=40203020, role_relevant=True,
    )
    violated = Verdict(
        pass_number=2, prompt_version="v1", model="m", fit="no",
        fit_confidence=0.9, gics_code=40203020, role_relevant=True,
        violated_filters=[
            ViolatedFilter(index=0, rule="No Cantonese.", evidence="Native Cantonese")
        ],
    )
    decision = aggregate_verdicts([yes, violated])
    assert decision.outcome == "reject"
    assert decision.aggregated_fit == "no"
    assert decision.rejection_reason == "rule_violation"
    assert [v.index for v in decision.violated_filters] == [0]
    assert decision.violated_filters[0].rule == "No Cantonese."


def test_aggregate_merges_duplicate_indices_and_prefers_evidence():
    v1 = Verdict(
        pass_number=1, prompt_version="v1", model="m", fit="no",
        violated_filters=[ViolatedFilter(index=0, rule="No Cantonese.", evidence="")],
    )
    v2 = Verdict(
        pass_number=2, prompt_version="v1", model="m", fit="no",
        violated_filters=[
            ViolatedFilter(index=0, rule="No Cantonese.", evidence="Native Cantonese")
        ],
    )
    decision = aggregate_verdicts([v1, v2])
    assert len(decision.violated_filters) == 1
    assert decision.violated_filters[0].evidence == "Native Cantonese"


# --- orchestrator persistence -------------------------------------------------


def _seed_job(conn, url="http://example.com/cf"):
    job = {
        "title": "Analyst",
        "company": "GS",
        "location": "HK",
        "url": url,
        "scraped_at": "2024-06-01T00:00:00",
    }
    store_job(conn, job)
    return job_id(url)


def test_orchestrate_persists_rule_violation_reason_detail_and_columns(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    jid = _seed_job(conn)
    filters = ["Reject if fluent Cantonese is required."]
    response = json.dumps([{
        "index": 0,
        "code": 40203020,
        "confidence": 0.9,
        "fit": "yes",
        "fit_confidence": 0.9,
        "role_relevant": True,
        "violated_filters": [
            {"index": 0, "evidence": "Native Cantonese is required"},
        ],
    }])
    decisions = classify_and_persist(
        conn=conn,
        jobs=[{"id": jid}],
        ai_config={"model": "m"},
        prompt_version="multipass-v5-test",
        model="m",
        prompt_builder=lambda jobs, seed: "P",
        llm_caller=lambda system, user, **kw: response,
        n_passes=1,
        filters=filters,
        system_prompt=build_classification_prompt(filters),
    )
    assert len(decisions) == 1
    assert decisions[0].outcome == "reject"
    assert decisions[0].violated_filters[0].rule == filters[0]

    job_row = conn.execute(
        "SELECT status, rejection_reason, rejection_detail FROM jobs WHERE id = ?",
        (jid,),
    ).fetchone()
    assert tuple(job_row[:2]) == ("rejected", "rule_violation")
    assert "fluent Cantonese" in job_row[2]
    assert "Native Cantonese is required" in job_row[2]

    decision_row = conn.execute(
        "SELECT outcome, rejection_reason, violated_filters FROM decisions "
        "WHERE job_id = ?",
        (jid,),
    ).fetchone()
    assert decision_row[0] == "reject"
    assert decision_row[1] == "rule_violation"
    stored_decision = json.loads(decision_row[2])
    assert stored_decision[0]["rule"] == filters[0]
    assert stored_decision[0]["evidence"] == "Native Cantonese is required"

    verdict_row = conn.execute(
        "SELECT violated_filters FROM verdicts WHERE job_id = ?", (jid,)
    ).fetchone()
    stored_verdict = json.loads(verdict_row[0])
    assert stored_verdict[0]["index"] == 0
    conn.close()


# --- migration ------------------------------------------------------------------


def test_v13_columns_exist_and_migration_is_idempotent(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    try:
        for table in ("verdicts", "decisions"):
            cols = {
                row[1]
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            assert "violated_filters" in cols
        versions = [
            row[0]
            for row in conn.execute("SELECT version FROM schema_version").fetchall()
        ]
        assert versions.count(13) == 1
        apply_v2_migrations(conn)
        conn.commit()
        versions_after = [
            row[0]
            for row in conn.execute("SELECT version FROM schema_version").fetchall()
        ]
        assert versions_after.count(13) == 1
    finally:
        conn.close()


def test_v13_recovers_columns_when_stamped_but_missing(tmp_path):
    conn = setup_database(str(tmp_path / "jobs.db"))
    try:
        # Simulate a DB stamped v13 but missing the columns.
        conn.execute("ALTER TABLE verdicts DROP COLUMN violated_filters")
        conn.execute("ALTER TABLE decisions DROP COLUMN violated_filters")
        conn.commit()
        apply_v2_migrations(conn)
        conn.commit()
        for table in ("verdicts", "decisions"):
            cols = {
                row[1]
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            assert "violated_filters" in cols
    finally:
        conn.close()


# --- pipeline -------------------------------------------------------------------


def _validated(desired_gics, filters):
    validated = MagicMock()
    validated.desired_gics = list(desired_gics)
    validated.reject_words = []
    validated.filters = list(filters)
    validated.no_ai = False
    validated.ai_api_key = "test-key"
    validated.database.prune = SimpleNamespace(
        interval_hours=0, approved_days=-1, rejected_days=-1, unknown_days=-1,
    )
    return validated


def test_pipeline_rejects_custom_filter_match_with_evidence(monkeypatch, tmp_path):
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    filters = ["Reject if fluent Cantonese is required."]
    seen: dict = {}

    def fake_llm(system, user, **kwargs):
        seen["system"] = system
        seen["prompt_version"] = kwargs.get("prompt_version")
        return json.dumps({
            "index": 0,
            "code": 40203020,
            "confidence": 0.9,
            "role_relevant": True,
            "role_relevance_confidence": 0.9,
            "fit": "yes",
            "fit_confidence": 0.9,
            "violated_filters": [
                {"index": 0, "evidence": "Native Cantonese required"},
            ],
        })

    monkeypatch.setattr("src.gics.llm_call", fake_llm)
    config = {
        "search": {"terms": [], "locations": []},
        "ai": {"model": "m", "endpoint": "http://x", "enrich_batch_size": 5},
        "classification": {"n_passes": 1, "batch_size": 1},
        "database": {"path": db_path},
    }
    pipe = Pipeline(config, _validated([40203020], filters), no_ai=False, dry_run=False)
    job = {
        "title": "Analyst",
        "company": "GS",
        "location": "Hong Kong",
        "url": "http://example.com/cf-pipe",
        "description": "Native Cantonese required for client coverage.",
    }
    job["id"] = job_id(job["url"])
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, [job])
    row = conn.execute(
        "SELECT status, rejection_reason, rejection_detail FROM jobs WHERE id = ?",
        (job["id"],),
    ).fetchone()
    conn.close()

    assert matched == []
    assert row[0] == "rejected"
    assert row[1] == "rule_violation"
    assert "fluent Cantonese" in row[2]
    assert "Native Cantonese required" in row[2]
    assert "CUSTOM FILTERS" in seen["system"]
    assert "[0] Reject if fluent Cantonese is required." in seen["system"]
    assert seen["prompt_version"] == classification_prompt_version(filters)


def test_pipeline_batch_applies_filters_per_job(monkeypatch, tmp_path):
    """Production batch path (batch_size > 1) maps violations per job index."""
    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path).close()
    filters = ["Reject if fluent Cantonese is required."]

    def fake_llm(system, user, **kwargs):
        return json.dumps([
            {
                "index": 0,
                "code": 40203020,
                "confidence": 0.9,
                "role_relevant": True,
                "role_relevance_confidence": 0.9,
                "fit": "yes",
                "fit_confidence": 0.9,
                "violated_filters": [
                    {"index": 0, "evidence": "Native Cantonese required"},
                ],
            },
            {
                "index": 1,
                "code": 40203020,
                "confidence": 0.9,
                "role_relevant": True,
                "role_relevance_confidence": 0.9,
                "fit": "yes",
                "fit_confidence": 0.9,
                "violated_filters": [],
            },
        ])

    monkeypatch.setattr("src.gics.llm_call", fake_llm)
    config = {
        "search": {"terms": [], "locations": []},
        "ai": {"model": "m", "endpoint": "http://x", "enrich_batch_size": 5},
        "classification": {"n_passes": 1, "batch_size": 2},
        "database": {"path": db_path},
    }
    pipe = Pipeline(config, _validated([40203020], filters), no_ai=False, dry_run=False)
    jobs = [
        {
            "title": "Analyst",
            "company": "GS",
            "location": "Hong Kong",
            "url": "http://example.com/batch-cantonese",
            "description": "Native Cantonese required.",
        },
        {
            "title": "Analyst",
            "company": "MS",
            "location": "Hong Kong",
            "url": "http://example.com/batch-fine",
            "description": "Equity research support role.",
        },
    ]
    for job in jobs:
        job["id"] = job_id(job["url"])
    conn = setup_database(db_path)
    matched = pipe.classify_and_match(conn, jobs)
    rows = {
        row["id"]: row
        for row in conn.execute(
            "SELECT id, status, rejection_reason, rejection_detail FROM jobs"
        ).fetchall()
    }
    conn.close()

    assert [j["id"] for j in matched] == [jobs[1]["id"]]
    assert rows[jobs[0]["id"]]["status"] == "rejected"
    assert rows[jobs[0]["id"]]["rejection_reason"] == "rule_violation"
    assert "Native Cantonese required" in rows[jobs[0]["id"]]["rejection_detail"]
    assert rows[jobs[1]["id"]]["status"] == "approved"


# --- settings UI ----------------------------------------------------------------


def _sandbox_app(tmp_path):
    from fastapi.testclient import TestClient

    from src import serve as serve_mod

    db_path = str(tmp_path / "jobs.db")
    setup_database(db_path)
    app = serve_mod.create_app(db_path=db_path)
    sandbox = tmp_path / "proj"
    sandbox.mkdir()
    (sandbox / "config.yaml").write_text(
        "filters:\n- Existing rule one\n- Existing rule two\n",
        encoding="utf-8",
    )
    return TestClient(app), serve_mod, sandbox, sandbox / "config.yaml"


def test_settings_filters_tab_renders_cards_templates_and_add_controls(tmp_path, monkeypatch):
    client, serve_mod, sandbox, _config = _sandbox_app(tmp_path)
    monkeypatch.setattr(serve_mod, "_PROJECT_ROOT", sandbox)

    resp = client.get("/settings?tab=filters")
    assert resp.status_code == 200
    body = resp.text
    assert 'id="settings-tab-input" value="filters"' in body
    assert 'id="panel-filters"' in body
    assert 'name="filters"' in body
    assert "Existing rule one" in body
    assert "Existing rule two" in body
    assert 'id="add-filter"' in body
    assert "filter-template" in body
    assert "Language requirement" in body
    assert "Experience limit" in body
    assert 'id="filter-card-template"' in body
    assert 'name="filters_present"' in body


def test_post_quick_saves_filters_list_and_blank_rows(tmp_path, monkeypatch):
    client, serve_mod, sandbox, cfg_path = _sandbox_app(tmp_path)
    monkeypatch.setattr(serve_mod, "_PROJECT_ROOT", sandbox)

    resp = client.post(
        "/settings/quick",
        data={
            "tab": "filters",
            "filters_present": "1",
            "filters": [
                "  Reject if fluent\nCantonese is required.  ",
                "   ",
                "Reject if 5+ years are required.",
            ],
        },
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert "tab=filters" in resp.headers.get("location", "")
    saved = _yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert saved["filters"] == [
        "Reject if fluent Cantonese is required.",
        "Reject if 5+ years are required.",
    ]


def test_post_quick_rejects_overlong_filter_without_writing(tmp_path, monkeypatch):
    client, serve_mod, sandbox, cfg_path = _sandbox_app(tmp_path)
    monkeypatch.setattr(serve_mod, "_PROJECT_ROOT", sandbox)
    original = cfg_path.read_text(encoding="utf-8")

    submitted = "<b>" + "x" * MAX_FILTER_LENGTH + "</b>"
    resp = client.post(
        "/settings/quick",
        data={
            "tab": "filters",
            "filters_present": "1",
            "filters": [submitted],
        },
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert "Custom filters:" in resp.text
    # Submitted rows are preserved on error and autoescaped.
    assert "&lt;b&gt;" in resp.text
    assert "<b>" + "x" * MAX_FILTER_LENGTH not in resp.text
    assert cfg_path.read_text(encoding="utf-8") == original


def test_post_quick_rejects_more_than_max_filters(tmp_path, monkeypatch):
    client, serve_mod, sandbox, cfg_path = _sandbox_app(tmp_path)
    monkeypatch.setattr(serve_mod, "_PROJECT_ROOT", sandbox)
    original = cfg_path.read_text(encoding="utf-8")

    resp = client.post(
        "/settings/quick",
        data={
            "tab": "filters",
            "filters_present": "1",
            "filters": [f"rule {i}" for i in range(MAX_FILTERS + 2)],
        },
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert f"at most {MAX_FILTERS} filters" in resp.text
    assert cfg_path.read_text(encoding="utf-8") == original


def test_post_quick_can_clear_all_filters(tmp_path, monkeypatch):
    client, serve_mod, sandbox, cfg_path = _sandbox_app(tmp_path)
    monkeypatch.setattr(serve_mod, "_PROJECT_ROOT", sandbox)

    resp = client.post(
        "/settings/quick",
        data={"tab": "filters", "filters_present": "1"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    saved = _yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert saved["filters"] == []


def test_rule_violation_has_plain_english_label_and_detail():
    from src.serve import _rejection_detail_label, _rejection_label

    assert _rejection_label("rule_violation") == "Custom filter"
    detail = 'Reject if fluent Cantonese is required. — "Native Cantonese required"'
    assert _rejection_detail_label("rule_violation", detail) == detail
