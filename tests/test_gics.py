import json

from src.gics import UNKNOWN_CODE, classify_gics_batch, disambiguate_low_confidence_jobs


def test_gics_prompt_distinguishes_is_vs_serves():
    """W15 prompt fix: explicitly call out that 'company IS financial'
    ≠ 'company serves finance'. Law firms / consultancies / software
    vendors to banks must not be classified as Banks or Diversified
    Financial Services just because of their practice areas or clients.
    """
    from src.gics import GICS_SYSTEM_PROMPT

    # Stage 2b header is present
    assert "STAGE 2b" in GICS_SYSTEM_PROMPT
    assert "'COMPANY IS X' vs 'COMPANY SERVES X'" in GICS_SYSTEM_PROMPT

    # All five confusion categories explicitly named
    for category in (
        "LAW FIRMS",
        "CONSULTING FIRMS",
        "SOFTWARE/IT VENDORS",
        "RECRUITING/STAFFING FIRMS",
        "ACCOUNTING FIRMS",
    ):
        assert category in GICS_SYSTEM_PROMPT, f"Missing anti-confusion: {category}"

    # Concrete examples that caused past misclassifications are named
    assert "Axiom" in GICS_SYSTEM_PROMPT  # real false-positive from W14 run
    assert "McKinsey" in GICS_SYSTEM_PROMPT  # consulting, not bank

    # Stage 3 expanded to flag Legal at non-finance firms
    assert "Legal Counsel" in GICS_SYSTEM_PROMPT
    assert "Compliance Support" in GICS_SYSTEM_PROMPT


def test_batches_of_n(monkeypatch):
    """Jobs are classified in batches of ai.classify_batch_size."""
    mock_response = (
        '[{"index":0,"code":"40101010","sub_industry":"Banks",'
        '"confidence":0.9,"role_relevant":true,"role_relevance_confidence":0.95}]'
    )
    call_count = [0]

    def mock_llm(*args, **kwargs):
        call_count[0] += 1
        return mock_response

    monkeypatch.setattr('src.gics.llm_call', mock_llm)

    jobs = [
        {'company': f'Company{i}', 'title': 'Analyst', 'description': 'desc'}
        for i in range(12)
    ]
    ai_config = {'model': 'gpt-4', 'api_key': '', 'endpoint': 'http://x', 'classify_batch_size': 5}

    classify_gics_batch(jobs, ai_config)

    # 12 jobs, batch_size=5 → ceil(12/5) = 3 batches
    assert call_count[0] == 3


def test_combined_output_sets_role_relevant(monkeypatch):
    """Combined prompt result populates both gics_code and _role_relevant."""
    # 2 jobs: one finance role, one non-finance role
    mock_response = json.dumps([
        {
            'index': 0,
            'code': '40101010',
            'sub_industry': 'Banks',
            'confidence': 0.95,
            'role_relevant': True,
            'role_relevance_confidence': 0.95,
        },
        {
            'index': 1,
            'code': '40203040',
            'sub_industry': 'Financial Exchanges',
            'confidence': 0.9,
            'role_relevant': False,  # Video Content Creator at a crypto exchange
            'role_relevance_confidence': 0.95,
        },
    ])

    def mock_llm(*args, **kwargs):
        return mock_response

    monkeypatch.setattr('src.gics.llm_call', mock_llm)

    jobs = [
        {'company': 'JPMorgan', 'title': 'IB Analyst', 'description': 'IB stuff'},
        {'company': 'Gate', 'title': 'Video Content Creator', 'description': 'crypto exchange'},
    ]
    ai_config = {'model': 'gpt-4', 'api_key': '', 'endpoint': 'http://x', 'classify_batch_size': 5}

    classify_gics_batch(jobs, ai_config)

    assert jobs[0]['gics_code'] == 40101010
    assert jobs[0]['_role_relevant'] is True
    assert jobs[0]['_role_relevance_confidence'] == 0.95

    assert jobs[1]['gics_code'] == 40203040
    assert jobs[1]['_role_relevant'] is False
    assert jobs[1]['_role_relevance_confidence'] == 0.95


def test_unknown_code_still_has_role_relevant(monkeypatch):
    """A job with code='UNKNOWN' still gets role_relevant from the LLM."""
    mock_response = json.dumps([
        {
            'index': 0,
            'code': 'UNKNOWN',
            'sub_industry': '',
            'confidence': 0.0,
            'role_relevant': True,  # Even if company unknown, role is finance
            'role_relevance_confidence': 0.8,
        },
    ])

    monkeypatch.setattr('src.gics.llm_call', lambda *a, **k: mock_response)

    jobs = [
        {'company': 'ObscureCo', 'title': 'Equity Analyst', 'description': 'unclear company'},
    ]
    ai_config = {'model': 'gpt-4', 'api_key': '', 'endpoint': 'http://x', 'classify_batch_size': 5}

    classify_gics_batch(jobs, ai_config)

    assert jobs[0]['gics_code'] == 0  # UNKNOWN_CODE
    assert jobs[0]['_role_relevant'] is True
    assert jobs[0]['_role_relevance_confidence'] == 0.8


def test_missing_role_relevant_defaults_true(monkeypatch):
    """If LLM omits role_relevant, default to True (fail-open)."""
    mock_response = json.dumps([
        {
            'index': 0,
            'code': '40101010',
            'sub_industry': 'Banks',
            'confidence': 0.95,
            # role_relevant omitted
        },
    ])

    monkeypatch.setattr('src.gics.llm_call', lambda *a, **k: mock_response)

    jobs = [{'company': 'JPMorgan', 'title': 'Analyst', 'description': 'IB stuff'}]
    ai_config = {'model': 'gpt-4', 'api_key': '', 'endpoint': 'http://x', 'classify_batch_size': 5}

    classify_gics_batch(jobs, ai_config)

    assert jobs[0]['gics_code'] == 40101010
    assert jobs[0]['_role_relevant'] is True  # fail-open default


def test_disambiguation_verifies_low_confidence(monkeypatch):
    """Low-confidence jobs get re-verified. If LLM confirms, code stays. If UNKNOWN, code is zeroed."""
    call_log = []

    def mock_llm(system, user, *args, **kwargs):
        call_log.append(user)
        if 'ObscureCo' in user:
            return '40101010'  # confirm code
        return 'UNKNOWN'  # second job: uncertain

    monkeypatch.setattr('src.gics.llm_call', mock_llm)

    jobs = [
        {
            'company': 'ObscureCo',
            'title': 'Analyst',
            'description': 'unclear',
            'gics_code': 40101010,
            'industry': 'Banks',
            'gics_confidence': 0.3,
            '_role_relevant': True,
        },
        {
            'company': 'OtherCo',
            'title': 'Manager',
            'description': 'vague',
            'gics_code': 40203010,
            'industry': 'Asset Management',
            'gics_confidence': 0.2,
            '_role_relevant': True,
        },
    ]
    ai_config = {'model': 'gpt-4', 'api_key': '', 'endpoint': 'http://x'}

    disambiguate_low_confidence_jobs(jobs, ai_config, threshold=0.5)

    # ObscureCo: confirmed → code kept, confidence boosted to 0.7
    assert jobs[0]['gics_code'] == 40101010
    assert jobs[0]['gics_confidence'] == 0.7

    # OtherCo: UNKNOWN → set to UNKNOWN_CODE (0)
    assert jobs[1]['gics_code'] == UNKNOWN_CODE
    assert jobs[1]['gics_confidence'] == 0.0

    assert len(call_log) == 2, f"Expected 2 LLM calls, got {len(call_log)}"
