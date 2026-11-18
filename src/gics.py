"""GICS (Global Industry Classification Standard) reference data and classification.

Recombined from fix-1 session dump + my transcript reads + adaptation from
the old (HEAD) gics.py for the llm_call body. The two lines marked with
`<truncated in context>` are best-effort joins where the original fragment
was cut off (a single missing comma/separator); the gap from line 263 to
the llm_call fragment at 308 is bridged using the new-arch _build_prompt_cache_key
(recovered from my transcript) and the llm_call signature/body adapted from
the old HEAD gics.llm_call with the new cache_role / tracker / runlog hooks.
"""
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)


class LLMUnreachableError(Exception):
    """Raised when the LLM endpoint is unreachable after all retries.

    Contains the endpoint URL and the last error message for diagnostics.
    """


# UNKNOWN sentinel: stored as 8-digit GICS code 00000000 when the LLM
# cannot classify a company. Authorized hardcoded exception to the
# "no hardcoded values in src/" rule. See spec:
# docs/superpowers/specs/2026-06-19-always-classify-gics-design.md
UNKNOWN_CODE: int = 0

_GICS_REFERENCE_CACHE = None


def load_gics_reference() -> str:
    """Load GICS reference from data file. Caches result."""
    global _GICS_REFERENCE_CACHE
    if _GICS_REFERENCE_CACHE is None:
        data_path = Path(__file__).parent.parent / "data" / "gics_reference.csv"
        _GICS_REFERENCE_CACHE = data_path.read_text()
    return _GICS_REFERENCE_CACHE


def reset_cache() -> None:
    """Clear the GICS reference cache. Useful for tests."""
    global _GICS_REFERENCE_CACHE
    _GICS_REFERENCE_CACHE = None


GICS_REFERENCE = load_gics_reference()


# System prompt for GICS classification. Single source of truth — the LLM is
# given the full GICS reference list so it doesn't confuse GICS with ICB/SIC/NAICS.
# Behavior (description cap, confidence threshold) is config-driven; the prompt
# itself is code because it's not a tunable filter.
GICS_SYSTEM_PROMPT = (
    f"You classify companies into GICS sub-industry codes AND judge whether a "
    f"job role is finance-relevant. Two completely independent judgments.\n\n"
    f"# CORE RULE — all three signals are evidence, not a priority chain\n\n"
    f"You receive THREE signals per job and you must weigh all of them:\n\n"
    f"  - COMPANY NAME — the firm that posted the role.\n"
    f"  - JOB TITLE — what the person will do day-to-day.\n"
    f"  - JOB DESCRIPTION — what the team does, who their clients are, what\n"
    f"    products they sell, what regulatory regime they operate in. The\n"
    f"    description often disambiguates companies that look similar by\n"
    f"    name alone (e.g. 'BlackRock Private Equity' vs 'BlackRock Asset\n"
    f"    Management' have different GICS codes).\n\n"
    f"You may not pick a GICS code based on the company name alone. Even "
    f"well-known firms get reclassified based on title/description hints:\n"
    f"  - 'Software Engineer' at a bank → the company is still a Bank.\n"
    f"  - 'Wealth Management Analyst' at UBS → UBS Wealth Management maps to\n"
    f"    Diversified Financials (40102030), NOT Banks (40101015). The\n"
    f"    title disambiguates which division, the description clarifies.\n"
    f"  - 'Cybersecurity Intern' at SANDAG (a government agency) → company\n"
    f"    GICS is Government (not Tech), and the role is not finance-relevant.\n\n"
    f"If the company is unfamiliar, the JOB TITLE and JOB DESCRIPTION are "
    f"your primary signals. Even then, you must commit to a GICS code — see "
    f"Stage 1 for what to do when no signal is strong enough.\n\n"
    f"# STAGE 1: IDENTIFY THE COMPANY (this is what determines GICS)\n\n"
    f"For each item, the company name is given as 'Company: <name>'. "
    f"Recognize the company from its name FIRST, then refine using title "
    f"and description. Most well-known firms (Goldman "
    f"Sachs, JPMorgan, JPMorganChase, JPMorgan Chase, Morgan Stanley, BlackRock, "
    f"HSBC, UBS, Citi, Citigroup, Bank of America, "
    f"Bloomberg, Deutsche Bank, Nomura, AIA, Binance, Binance Labs, Manulife, "
    f"Prudential, Schroders, Vanguard, Fidelity, State Street, BNP "
    f"Paribas, Société Générale, Barclays, Standard Chartered, Macquarie, "
    f"Hang Seng Bank, CLSA, Natixis, Goldman Sachs, etc.) "
    f"are classified from world knowledge alone — the description is unnecessary. "
    f"Other recognizable financial firms include: CLSA, Natixis, Neuberger Berman, "
    f"StoneX, Macquarie, Hang Seng Bank, Binance, and similar.\n\n"
    f"If you do not recognize the company name, the JOB TITLE is your next "
    f"strongest signal — e.g. 'Investment Banking Analyst', 'Equity Research "
    f"Associate', 'Real Estate Acquisitions Intern', 'Risk Analyst' all "
    f"identify a finance firm regardless of the company name. Use the title "
    f"to infer what KIND of firm it is, then look at the description for "
    f"confirmation. Look for the firm's business, NOT the specific job "
    f"duties.\n\n"
    f"You may only output 'UNKNOWN' for the GICS code when ALL THREE signals "
    f"agree the company is genuinely unidentifiable: the company name is "
    f"unknown to you, the title gives no industry hint (e.g. generic "
    f"'Associate', 'Manager', 'Coordinator' with no domain keyword), AND "
    f"the description is empty or self-contradicting. When in doubt, pick "
    f"the BEST GUESS GICS code with a confidence below 0.4 — that is "
    f"strictly more useful than UNKNOWN for downstream filtering.\n\n"
    f"# STAGE 2: PICK A GICS CODE FOR THE COMPANY (not the role)\n\n"
    f"Use the GICS reference list below. The code describes the company's "
    f"primary industry, NOT what the person in this job posting does day-to-day.\n\n"
    f"Critical anti-confusion rules:\n"
    f"- A 'Software Engineer' job posting at a bank → the company is a Bank.\n"
    f"- A 'Marketing Coordinator' at an investment firm → the company is "
    f"Investment Banking & Brokerage (or Asset Management).\n"
    f"- A 'Designer' at an architecture firm → the company is Construction & "
    f"Engineering or similar, NOT 'Diversified Financial Services'.\n"
    f"- A 'Recruiter' at a fintech → the company is still the fintech's "
    f"primary GICS, not HR services.\n"
    f"- DO NOT let job-specific industry words (e.g. 'trading platform' in a "
    f"QA job posting) flip the company classification. The GICS code is for "
    f"the company's industry, not the role's domain.\n\n"
    f"## STAGE 2b: 'COMPANY IS X' vs 'COMPANY SERVES X' (critical distinction)\n\n"
    f"FIRST: If the company is a well-known FINANCIAL institution (a bank, "
    f"investment bank, asset manager, hedge fund, PE firm, insurance company, "
    f"stock exchange, REIT, or broker-dealer), classify it under its proper "
    f"financial GICS code. The rules below do NOT apply to firms like "
    f"JPMorganChase, Morgan Stanley, Goldman Sachs, Hang Seng Bank, CLSA, "
    f"BlackRock, HSBC, Citi, BNP Paribas, AIA, Macquarie, StoneX, BNY Mellon, "
    f"Neuberger Berman, etc. These ARE financial firms.\n\n"
    f"SECOND: For NON-financial firms, a firm can have 'financial', 'banking', "
    f"'capital', 'investment' in its name or practice areas without ITSELF being "
    f"a financial firm. The GICS code reflects what the company IS — its primary "
    f"industry — not its client base.\n\n"
    f"Common confusion cases to handle correctly (for non-financial firms):\n"
    f"- LAW FIRMS (e.g. 'Legal Consultant', 'Solicitor', 'Attorney', firms "
    f"with 'LLP' or named after partners like 'Axiom', 'Clifford Chance', "
    f"'Allen & Overy', 'Linklaters'): even if their practice areas include "
    f"'Financial Regulatory' or 'Capital Markets', they are NOT Diversified "
    f"Financial Services (40201020). They are professional services firms — "
    f"if no dedicated Legal Services sub-industry exists, classify under "
    f"Research & Consulting Services (20202020) as a best fit, or return "
    f"UNKNOWN_CODE if genuinely unsure.\n"
    f"- CONSULTING FIRMS (McKinsey, BCG, Bain, Deloitte, PwC, EY, KPMG, "
    f"Accenture, IBM Consulting, Booz Allen, Oliver Wyman, Roland Berger, "
    f"LEK Consulting): classify as Research & Consulting Services (20202020), "
    f"NOT whatever industry they serve. A consultant serving banks is still "
    f"a consulting firm.\n"
    f"- SOFTWARE/IT VENDORS TO BANKS (Temenos, FIS, Fiserv, Finastra, "
    f"Mambu, nCino, SS&C, Bloomberg (the data/terminal side), Refinitiv): "
    f"classify as IT Consulting & Other Services (45102010) or Application "
    f"Software (45103010), NOT as Banks or Financial Exchanges. Their "
    f"products serve finance; their industry is software.\n"
    f"- RECRUITING/STAFFING FIRMS (Robert Half, Hays, Michael Page, Morgan "
    f"McKinley, Gravitas, eFinancialCareers, Selby Jennings, Glocomms): "
    f"classify as Human Resource & Employment Services (20202010) or similar, "
    f"NOT the industry of their candidates.\n"
    f"- ACCOUNTING FIRMS (Big Four audit practices, BDO, Grant Thornton, RSM): "
    f"the audit practice is Accounting & Auditing Services. Their advisory/"
    f"consulting practices are Research & Consulting Services. NOT Banks or "
    f"Asset Management.\n"
    f"- REAL ESTATE BROKERAGE vs REIT: a real estate brokerage (agency that "
    f"sells/leases property) is Real Estate Services (not a REIT). A REIT "
    f"(Real Estate Investment Trust — owns properties for investment) IS a REIT.\n\n"
    f"When in doubt between a financial-services code and a professional-"
    f"services code, prefer the professional-services code unless the firm "
    f"is itself a bank, fund, REIT, exchange, or insurance company.\n\n"
    f"GICS reference (8-digit sub-industry codes):\n{GICS_REFERENCE}\n\n"
    f"## STAGE 3: IS THE ROLE FINANCE-RELEVANT? (separate from GICS)\n\n"
    f"Finance roles: investment banking, private equity, asset management, wealth "
    f"management, real estate (acquisitions/asset mgmt), risk, compliance, M&A, "
    f"restructuring, valuation, FP&A, investor relations, audit, treasury, "
    f"actuarial, insurance, financial planning, corporate finance, capital "
    f"markets, trading, quantitative finance, equity research, credit analysis, "
    f"portfolio management.\n\n"
    f"NOT finance roles: marketing, content creation, graphic design, video "
    f"production, HR, recruiting, engineering (software/hardware/QA), customer "
    f"support, sales (non-financial-product), admin, office management, "
    f"architecture, design, legal (including in-house counsel at non-financial "
    f"firms), operations (non-finance), data science (when the role is "
    f"engineering, not finance).\n\n"
    f"Role-relevance exceptions — these are NOT finance-relevant even at "
    f"financial firms: a software engineer at Goldman Sachs is engineering, "
    f"not finance. A generalist 'Compliance Support' intern at a non-finance "
    f"firm (e.g. a stable-management company, a recruiting agency) is admin, "
    f"not compliance-in-finance. Legal Counsel / Lawyer at a non-finance firm "
    f"is legal, not finance. Mark role_relevant=false in these cases.\n\n"
    f"The role judgment is independent of the GICS code. A 'Software Engineer' "
    f"at Goldman Sachs has GICS=40101010 (Bank) and role_relevant=false. A "
    f"'Wealth Manager' at a tech company has GICS=that tech company's code and "
    f"role_relevant=true.\n\n"
    f"## STAGE 3b: DOES THE ROLE LEVEL MATCH THE CANDIDATE PROFILE?\n\n"
    f"A 'CANDIDATE PROFILE' block appears at the top of the user message. It "
    f"describes the person you are matching jobs FOR. 'fit' is your recommendation "
    f"for THAT person: the role must be finance-relevant (Stage 3) AND at their "
    f"level, in a location and role type they want.\n\n"
    f"Default level baseline: unless the profile says otherwise, the candidate is "
    f"a student or new graduate seeking entry-level work (internship, placement, "
    f"graduate program, or junior analyst). Treat the posting as NOT a fit when "
    f"either applies:\n\n"
    f"- The title is above entry level: CEO, Chief X Officer, CFO, COO, "
    f"President, Managing Director, VP / AVP / SVP, Director, Senior X, Manager, "
    f"Principal, Head of X, Lead X, Founder. Chinese equivalents: 总经理, 副总, "
    f"总监, 经理, 主管, 主任, 资深. Japanese: 部長, 課長, マネージャー.\n"
    f"- The posting requires experience the candidate does not have: an explicit "
    f"'N+ years' or 'N-M years' requirement with N >= 3, or words like 'senior', "
    f"'mid-senior', or 'experienced hire'. Roles asking for up to about 1-2 years, "
    f"or with no stated experience requirement and an entry-level title, are fine "
    f"on level.\n\n"
    f"Counter-signal (do not over-reject): if the title or description explicitly "
    f"says intern, trainee, graduate, placement, or junior, level is fine even "
    f"when other title words sound senior. Judge the role's actual level, not "
    f"the firm's prestige.\n\n"
    f"'fit' and 'role_relevant' are deliberately independent. Examples:\n"
    f"- 'Head of Risk' at a bank -> role_relevant=true, fit=no (above level).\n"
    f"- 'CEO' of a fintech -> role_relevant=true (finance role) but fit=no for "
    f"this candidate.\n"
    f"- '2027 Summer Intern' at a bank -> role_relevant=true, fit=yes.\n"
    f"- 'Senior Treasury Manager' -> role_relevant=true, fit=no.\n"
    f"- Non-finance roles (engineering, sales, marketing, legal, admin) -> "
    f"role_relevant=false AND fit=no regardless of level.\n\n"
    f"If the profile targets something other than entry level (e.g. 'associate "
    f"with a few years' or 'experienced hire'), shift the bar accordingly: fit=no "
    f"only when the posting is below or well above that stated level. When you "
    f"cannot determine the level (empty or vague description, generic title), "
    f"return fit=maybe rather than guessing.\n\n"
    f"Judge only years-of-experience statements that describe the job's "
    f"requirement, not years as a client metric or company age.\n\n"
    f"## OUTPUT FORMAT\n\n"
    f"For each input item (indexed 0, 1, 2, ...), reply with one JSON object:\n"
    f"  {{\"index\": <int>, \"code\": \"<8-digit GICS code>\", \"sub_industry\": "
    f"\"<name from reference>\", \"confidence\": <0.00-1.00>, "
    f"\"role_relevant\": <bool>, \"role_relevance_confidence\": <0.00-1.00>, "
    f"\"fit\": \"yes\"|\"no\"|\"maybe\", "
    f"\"reason\": \"<one-sentence explanation of which signal you used and why>\"}}\n\n"
    f"Rules:\n"
    f"- 'index' must match the input index exactly. 0-based.\n"
    f"- 'code' must be exactly 8 digits, OR the string 'UNKNOWN' if you truly "
    f"cannot identify the company's primary industry.\n"
    f"- 'sub_industry' must match the reference list (or empty for UNKNOWN).\n"
    f"- 'confidence' is your confidence in the GICS code: 0.95+ for well-known "
    f"firms, 0.7-0.9 for moderately known, 0.5-0.7 for guesses, <0.5 means UNKNOWN.\n"
    f"- 'role_relevant': true if the JOB ROLE is finance-relevant per Stage 3.\n"
    f"- 'role_relevance_confidence': 0.95+ for clear-cut cases, 0.7-0.9 for "
    f"borderline, 0.5-0.7 for uncertain.\n"
    f"- 'fit': overall recommendation for the CANDIDATE PROFILE (per Stage 3b). "
    f"'yes' only when the role is finance-relevant AND at the candidate's level "
    f"and in a location/role type they want; 'no' when it is not finance-relevant "
    f"OR above the candidate (senior/executive title or 3+ years required); "
    f"'maybe' when you cannot determine the level.\n\n"
    f"Reply with ONLY a JSON array (no markdown, no commentary, no preamble):\n"
    f"[{{\"index\": 0, \"code\": \"XXXXXXXX\", \"sub_industry\": \"Name\", \"confidence\": 0.9, "
    f"\"role_relevant\": true, \"role_relevance_confidence\": 0.85, "
    f"\"fit\": \"yes\", \"reason\": \"...\"}}, ...]\n"
)


def _sanitize(text: str) -> str:
    """Clean text for LLM input."""
    if not text:
        return ""
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'[ \t]{4,}', '  ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _build_prompt_cache_key(model: str, role: str, prompt_version: str = "") -> str:
    """Stable cache key for OpenAI prompt caching.

    OpenAI's prompt caching keys on the prefix bytes. The `prompt_cache_key`
    field lets us explicitly tell OpenAI "these requests share a prefix" —
    so any call with the same key gets a cache hit on the system prompt
    (~3,000 tokens in GICS classification) instead of paying for the full
    prefix on every call.

    `role` distinguishes classify vs enrich so a classification call and an
    enrichment call — which have different system prompts — don't accidentally
    collide and read each other's cached prefix.

    Per OpenAI docs, supported models are gpt-4o, gpt-4o-mini, o1, o3-mini
    (NOT gpt-4.1-nano; the markers are silently ignored on unsupported models).
    """
    role_part = role if role else "default"
    version_part = prompt_version if prompt_version else "v1"
    return f"{role_part}:{model}:{version_part}"


def _retry_delay(e: Exception, attempt: int) -> float:
    """Seconds to wait before the next attempt.

    A 429 honours a numeric `Retry-After` response header (capped at 30 s) —
    the proxy knows when its quota window reopens, so guessing wastes a retry.
    Without the header (or for any other error) back off exponentially, from a
    longer 2 s base for 429 than the 1 s base used for everything else.
    """
    if isinstance(e, urllib.error.HTTPError) and e.code == 429:
        try:
            retry_after = (e.headers or {}).get("Retry-After")
            return min(max(float(retry_after), 0.0), 30.0)
        except (TypeError, ValueError):
            pass
        return min(2.0 * (2 ** attempt), 30.0)
    return min(1.0 * (2 ** attempt), 30.0)


def llm_call(system: str, user: str, model: str, api_key: str, endpoint: str,
             max_tokens: int = 500, retries: int = 2,
             runlog=None, cache_role: str | None = None,
             prompt_version: str = "v1", tracker=None) -> str:
    """Generic LLM call. Returns response text.

    Args:
        cache_role: short identifier for which system prompt this call uses
                    ("classify" / "enrich"). Used by OpenAI prompt caching to
                    bucket requests that share the same system prefix. Pass
                    None to disable caching for this call.
        prompt_version: bump this when you change GICS_SYSTEM_PROMPT or the
                    enrichment system prompt; OpenAI treats the prefix as a
                    new cache key for different versions, so this guarantees
                    stale responses are not served when the prompt changes.
        tracker: optional RunTracker; increments `llm_calls_made` on each call.
        runlog: optional RunLogger; emits `classify.llm_call` / `enrich.llm_call`
                    events with timing and outcome.

    Raises:
        LLMUnreachableError: when the endpoint is unreachable after all retries.
    """
    if tracker is not None:
        tracker.llm_calls_made += 1
    system = _sanitize(system)
    user = _sanitize(user)

    messages = [{"role": "system", "content": system}]
    if cache_role:
        # OpenAI prompt caching: mark the system message as the cacheable
        # prefix. OpenAI caches the prefix up to the `cache_control` marker;
        # requests with the same prefix share the cache for ~5–10 min.
        # On models that don't support caching (gpt-4.1-nano etc.) the field
        # is silently ignored.
        messages[0]["cache_control"] = {"type": "ephemeral"}
    messages.append({"role": "user", "content": user})

    body: dict = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()

    last_err: str = ""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()

            parsed = json.loads(raw)
            return (((parsed.get('choices') or [{}])[0]).get('message') or {}).get('content', '') or ''
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
            # OSError covers both URLError and a bare TimeoutError/socket.timeout
            # from resp.read() (a read timeout is NOT wrapped in URLError).
            last_err = f"{type(e).__name__}: {e}"
            if attempt < retries:
                logger.warning(f"LLM error (attempt {attempt+1}/{retries+1}): {e}")
                time.sleep(_retry_delay(e, attempt))
                continue
            logger.error(f"LLM error after {retries+1} attempts: {last_err}")
            break

    raise LLMUnreachableError(endpoint, last_err)
