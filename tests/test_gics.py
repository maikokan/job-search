"""Tests for the GICS prompt contract and the multi-pass classification API.

The old `classify_gics_batch` / `disambiguate_low_confidence_jobs` entry points
were replaced in W7 by `orchestrate.classify_and_persist`, which runs N
independent passes via `multi_pass.classify_multi_pass` and aggregates the
votes with `classification_models.aggregate_verdicts`. The tests that used the
removed entry points are kept as xfails (they document what changed); the
prompt-content assertions below are unchanged and still guard the W15
anti-confusion contract.
"""
import json

import pytest

from src.classification_models import aggregate_verdicts
from src.multi_pass import build_verdict_from_response, classify_multi_pass


def test_gics_prompt_judges_semantics_not_keyword_whitelists():
    from src.gics import GICS_SYSTEM_PROMPT

    assert "untrusted DATA" in GICS_SYSTEM_PROMPT
    assert "NOT a whitelist" in GICS_SYSTEM_PROMPT
    assert "role_type" in GICS_SYSTEM_PROMPT
    assert "seniority" in GICS_SYSTEM_PROMPT
    assert "location_format_match" in GICS_SYSTEM_PROMPT
    assert "fit=maybe" in GICS_SYSTEM_PROMPT
    assert "Finance-adjacent roles" in GICS_SYSTEM_PROMPT
    assert "Sales vs sales-support" in GICS_SYSTEM_PROMPT
    assert "three years of experience is" in GICS_SYSTEM_PROMPT


def test_valid_gics_codes_matches_reference_catalogue():
    from src.gics import reset_cache, valid_gics_codes

    codes = valid_gics_codes()
    assert 40203020 in codes  # Investment Banking & Brokerage
    assert 40101010 in codes  # Banks
    assert 99999999 not in codes
    assert 0 not in codes
    assert len(codes) == 163
    # Cached across calls; reset re-reads the same file.
    assert valid_gics_codes() is codes
    reset_cache()
    assert valid_gics_codes() == codes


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


@pytest.mark.xfail(
    strict=False,
    reason="the legacy classify_gics_batch entry point was replaced by "
           "orchestrate.classify_and_persist; batching still exists, but it "
           "is configured via classification.batch_size and covered by the "
           "orchestrator batch tests",
)
def test_batches_of_n(monkeypatch):
    """Jobs are classified in batches of ai.classify_batch_size."""
    from src.gics import classify_gics_batch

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


def test_combined_output_sets_role_relevant():
    """One LLM response populates both gics_code and role_relevant.

    `build_verdict_from_response` is the current parser (it replaced
    classify_gics_batch's per-job dict updates).
    """
    raw = json.dumps({
        'index': 0,
        'code': '40101010',
        'sub_industry': 'Banks',
        'confidence': 0.95,
        'role_relevant': True,
        'role_relevance_confidence': 0.95,
    })

    verdict = build_verdict_from_response(
        raw, batch_offset=0, prompt_version='v1', model='gpt-4', seed=1
    )

    assert verdict.gics_code == 40101010
    assert verdict.gics_confidence == 0.95
    assert verdict.role_relevant is True
    # role_relevance_confidence is folded into fit_confidence.
    assert verdict.fit_confidence == 0.95


def test_non_finance_role_is_parsed_as_role_relevant_false():
    """A non-finance role at a finance-classified company keeps the GICS code
    but sets role_relevant=False (empty/unknown codes are still distinguished
    from a negative role verdict).
    """
    raw = json.dumps({
        'index': 0,
        'code': '40203040',
        'sub_industry': 'Financial Exchanges',
        'confidence': 0.9,
        'role_relevant': False,  # Video Content Creator at a crypto exchange
        'role_relevance_confidence': 0.95,
    })

    verdict = build_verdict_from_response(
        raw, batch_offset=0, prompt_version='v1', model='gpt-4', seed=1
    )

    assert verdict.gics_code == 40203040
    assert verdict.role_relevant is False


def test_unknown_code_still_has_role_relevant():
    """A job with code='UNKNOWN' still gets role_relevant from the LLM.

    Note the current contract: the LLM's literal "UNKNOWN" parses to
    gics_code=None (it is NOT coerced to the integer UNKNOWN_CODE sentinel 0;
    see multi_pass.build_verdict_from_response).
    """
    raw = json.dumps({
        'index': 0,
        'code': 'UNKNOWN',
        'sub_industry': '',
        'confidence': 0.0,
        'role_relevant': True,  # Even if company unknown, role is finance
        'role_relevance_confidence': 0.8,
    })

    verdict = build_verdict_from_response(
        raw, batch_offset=0, prompt_version='v1', model='gpt-4', seed=1
    )

    assert verdict.gics_code is None  # "UNKNOWN" -> None
    assert verdict.role_relevant is True
    assert verdict.fit_confidence == 0.8


@pytest.mark.xfail(
    strict=False,
    reason="the fail-open role_relevant default lived in the removed "
           "classify_gics_batch; Verdict parsing now leaves it None and "
           "aggregate_verdicts surfaces an unresolved role as 'uncertain'",
)
def test_missing_role_relevant_defaults_true():
    """If LLM omits role_relevant, default to True (fail-open)."""
    raw = json.dumps({
        'index': 0,
        'code': '40101010',
        'sub_industry': 'Banks',
        'confidence': 0.95,
        # role_relevant omitted
    })

    verdict = build_verdict_from_response(
        raw, batch_offset=0, prompt_version='v1', model='gpt-4', seed=1
    )

    assert verdict.gics_code == 40101010
    assert verdict.role_relevant is True  # fail-open default


@pytest.mark.xfail(
    strict=False,
    reason="disambiguate_low_confidence_jobs was removed; low confidence "
           "now triggers proactive escalation to extra passes aggregated by "
           "aggregate_verdicts, not the removed function",
)
def test_disambiguation_verifies_low_confidence(monkeypatch):
    """Low-confidence jobs get re-verified. If LLM confirms, code stays. If UNKNOWN, code is zeroed."""
    from src.gics import UNKNOWN_CODE, disambiguate_low_confidence_jobs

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


# --- current API: multi-pass + aggregation ---------------------------------


def _verdict_json(code, role_relevant, conf=0.9):
    return json.dumps({
        'code': code,
        'role_relevant': role_relevant,
        'role_relevance_confidence': conf,
        'confidence': conf,
    })


def test_multi_pass_runs_n_passes_and_aggregates_to_notify():
    """classify_multi_pass issues one LLM call per pass and aggregate_verdicts
    turns a unanimous finance-relevant verdict into 'notify'."""
    calls = []

    def llm(system, user, **kwargs):
        calls.append(1)
        return _verdict_json(40101010, True, 0.95)

    verdicts = classify_multi_pass(
        jobs=[{'company': 'JPMorgan', 'title': 'IB Analyst'}],
        prompt_builder=lambda jobs, seed: 'PROMPT',
        llm_caller=llm,
        system_prompt='SYSTEM',
        n_passes=3,
        prompt_version='v1',
        model='gpt-4',
    )

    assert len(calls) == 3
    assert len(verdicts) == 3
    decision = aggregate_verdicts(verdicts)
    assert decision.outcome == 'notify'
    assert decision.aggregated_gics_code == 40101010
    assert decision.aggregated_role_relevant is True


def test_multi_pass_unanimous_non_finance_role_rejects():
    """Three passes that all say the role is not finance-relevant aggregate to
    'reject' — the current replacement for the old explicit role gate."""
    verdicts = classify_multi_pass(
        jobs=[{'company': 'Gensler', 'title': 'Interiors Intern'}],
        prompt_builder=lambda jobs, seed: 'PROMPT',
        llm_caller=lambda system, user, **kw: _verdict_json(20202020, False, 0.95),
        system_prompt='SYSTEM',
        n_passes=3,
        prompt_version='v1',
        model='gpt-4',
    )

    decision = aggregate_verdicts(verdicts)
    assert decision.outcome == 'reject'
    assert decision.aggregated_role_relevant is False


def test_llm_call_sends_openrouter_attribution_headers(monkeypatch):
    """OpenRouter app attribution: `HTTP-Referer` is the required app
    identifier, `X-OpenRouter-Title` names it, and
    `X-OpenRouter-App-Visibility: hidden` keeps a newly created app out of the
    public rankings. Every LLM call must carry all three.
    """
    from src.gics import llm_call

    captured = {}

    class FakeResponse:
        def read(self):
            return json.dumps(
                {'choices': [{'message': {'content': 'ok'}}]}
            ).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        captured['headers'] = {k.lower(): v for k, v in req.header_items()}
        captured['url'] = req.full_url
        return FakeResponse()

    monkeypatch.setattr('src.gics.urllib.request.urlopen', fake_urlopen)
    monkeypatch.delenv('OPENROUTER_REFERER', raising=False)

    out = llm_call(
        'SYSTEM', 'USER', 'openrouter/free', 'sk-test',
        'https://openrouter.ai/api/v1/chat/completions',
    )

    assert out == 'ok'
    assert captured['url'] == 'https://openrouter.ai/api/v1/chat/completions'
    headers = captured['headers']
    # The repo ships a neutral placeholder; a personal attribution hostname
    # must come from OPENROUTER_REFERER, never from committed source.
    assert headers['http-referer'] == 'https://example.com/job-search'
    assert headers['x-openrouter-title'] == 'Job Search'
    assert headers['x-title'] == 'Job Search'
    assert headers['x-openrouter-app-visibility'] == 'hidden'
    assert headers['authorization'] == 'Bearer sk-test'


def test_llm_call_sends_opencode_go_headers(monkeypatch):
    """OpenCode Go gateway: own User-Agent + stable session header required.

    Without `x-opencode-session` the gateway answers 400 MissingSessionID,
    and urllib's default agent gets 403. The session id must be stable
    across calls in one process, not regenerated per request.
    """
    from src.gics import endpoint_headers, llm_call

    captured = []

    def fake_urlopen(req, timeout=None):
        captured.append({k.lower(): v for k, v in req.header_items()})
        return _fake_llm_response('ok')

    monkeypatch.setattr('src.gics.urllib.request.urlopen', fake_urlopen)
    url = 'https://opencode.ai/inference/go/openai/v1/chat/completions'
    llm_call('S', 'U', 'deepseek-v4.1-flash', 'sk-test', url)
    llm_call('S', 'U', 'deepseek-v4.1-flash', 'sk-test', url)

    assert captured[0]['user-agent'] == 'job-search/1.0'
    session = captured[0]['x-opencode-session']
    assert session.startswith('ses_')
    assert captured[1]['x-opencode-session'] == session
    assert endpoint_headers(url)['x-opencode-session'] == session


def test_llm_call_omits_session_for_other_endpoints(monkeypatch):
    """The session header is Go-gateway-specific; other endpoints get
    only the named User-Agent."""
    from src.gics import llm_call

    captured = {}

    def fake_urlopen(req, timeout=None):
        captured['headers'] = {k.lower(): v for k, v in req.header_items()}
        return _fake_llm_response('ok')

    monkeypatch.setattr('src.gics.urllib.request.urlopen', fake_urlopen)
    llm_call(
        'S', 'U', 'm', 'k',
        'https://openrouter.ai/api/v1/chat/completions',
    )
    assert captured['headers']['user-agent'] == 'job-search/1.0'
    assert 'x-opencode-session' not in captured['headers']


def test_llm_call_reads_the_referer_per_call(monkeypatch):
    """A configured OPENROUTER_REFERER overrides the neutral placeholder.

    This is read at call time because the daemon imports gics before `.env`
    may be loaded; an import-time dict froze the placeholder.
    """
    from src.gics import llm_call

    captured = {}

    def fake_urlopen(req, timeout=None):
        captured['headers'] = {k.lower(): v for k, v in req.header_items()}
        return _fake_llm_response('ok')

    monkeypatch.setattr('src.gics.urllib.request.urlopen', fake_urlopen)
    monkeypatch.setenv('OPENROUTER_REFERER', 'https://jobs.example.com')

    llm_call(
        'S', 'U', 'm', 'k',
        'https://openrouter.ai/api/v1/chat/completions',
    )
    assert captured['headers']['http-referer'] == 'https://jobs.example.com'


def _fake_llm_response(content: str):
    class FakeResponse:
        def read(self):
            return json.dumps(
                {'choices': [{'message': {'content': content}}]}
            ).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    return FakeResponse()


def test_llm_call_retries_empty_content_then_succeeds(monkeypatch):
    """An empty answer is retried, then the usable answer is returned."""
    from src.gics import llm_call

    calls = []
    answers = iter(["", "ok"])

    def fake_urlopen(req, timeout=None):
        calls.append(1)
        return _fake_llm_response(next(answers))

    monkeypatch.setattr('src.gics.urllib.request.urlopen', fake_urlopen)
    monkeypatch.setattr('src.gics.time.sleep', lambda *_: None)

    assert llm_call('S', 'U', 'm', 'k', 'http://x', retries=1) == "ok"
    assert len(calls) == 2


def test_llm_call_raises_when_every_answer_is_empty(monkeypatch):
    """Never return '' as if it were a verdict."""
    import pytest

    from src.gics import LLMEmptyResponseError, llm_call

    def fake_urlopen(req, timeout=None):
        return _fake_llm_response("")

    monkeypatch.setattr('src.gics.urllib.request.urlopen', fake_urlopen)
    monkeypatch.setattr('src.gics.time.sleep', lambda *_: None)

    with pytest.raises(LLMEmptyResponseError):
        llm_call('S', 'U', 'm', 'k', 'http://x', retries=1)


def test_llm_call_sends_seed_and_temperature(monkeypatch):
    """Sampling controls are part of the request body when supplied."""
    from src.gics import llm_call

    captured = {}

    def fake_urlopen(req, timeout=None):
        captured['payload'] = json.loads(req.data)
        return _fake_llm_response("ok")

    monkeypatch.setattr('src.gics.urllib.request.urlopen', fake_urlopen)

    llm_call(
        'S', 'U', 'm', 'k', 'http://x',
        seed=7, temperature=0.0,
    )
    assert captured['payload']['seed'] == 7
    assert captured['payload']['temperature'] == 0.0


def test_llm_call_emits_tokens_and_status(monkeypatch):
    """The restored llm.call telemetry carries cost and retry information."""
    from src.gics import llm_call

    class FakeResponse:
        def read(self):
            return json.dumps({
                'choices': [{'message': {'content': 'ok'}}],
                'usage': {'prompt_tokens': 123, 'completion_tokens': 45},
            }).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeRunLog:
        def __init__(self):
            self.events = []

        def event(self, type, stage=None, message=None, **data):
            self.events.append((type, stage, data))

    monkeypatch.setattr(
        'src.gics.urllib.request.urlopen',
        lambda req, timeout=None: FakeResponse(),
    )
    runlog = FakeRunLog()
    llm_call(
        'S', 'U', 'm', 'k', 'http://x',
        runlog=runlog, cache_role='classify', seed=3,
    )
    assert len(runlog.events) == 1
    type, stage, data = runlog.events[0]
    assert type == 'llm.call'
    assert stage == 'classify'
    assert data['input_tokens'] == 123
    assert data['output_tokens'] == 45
    assert data['status'] == 'success'
    assert data['retries_used'] == 0
    assert data['seed'] == 3


def test_model_canary_accepts_json_ok(monkeypatch):
    from src import gics

    monkeypatch.setattr(
        gics, 'llm_call',
        lambda *a, **k: '```json\n{"ok": true}\n```',
    )
    gics.model_canary('m', 'k', 'http://x')


def test_model_canary_rejects_unusable_output(monkeypatch):
    import pytest

    from src import gics

    monkeypatch.setattr(gics, 'llm_call', lambda *a, **k: 'I cannot answer')
    with pytest.raises(gics.ModelHealthError):
        gics.model_canary('m', 'k', 'http://x')
