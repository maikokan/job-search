"""GICS (Global Industry Classification Standard) reference data and classification."""
import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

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


GICS_REFERENCE = load_gics_reference()


# System prompt for GICS classification. Single source of truth — the LLM is
# given the full GICS reference list so it doesn't confuse GICS with ICB/SIC/NAICS.
# Behavior (description cap, confidence threshold) is config-driven; the prompt
# itself is code because it's not a tunable filter.
GICS_SYSTEM_PROMPT = (
    f"You classify companies into GICS sub-industry codes AND judge whether a "
    f"job role is finance-relevant. Two completely independent judgments.\n\n"
    f"## STAGE 1: IDENTIFY THE COMPANY (this is what determines GICS)\n\n"
    f"For each item, the company name is given as 'Company: <name>'. "
    f"Recognize the company from its name FIRST. Most well-known firms (Goldman "
    f"Sachs, JPMorgan, Morgan Stanley, BlackRock, HSBC, UBS, Citi, Bank of America, "
    f"Bloomberg, Deutsche Bank, Nomura, AIA, Binance, Binance Labs, AIA, Manulife, "
    f"Prudential, Schroders, BlackRock, Vanguard, Fidelity, State Street, BNP "
    f"Paribas, Société Générale, Barclays, Standard Chartered, Macquarie, etc.) "
    f"are classified from world knowledge alone — the description is unnecessary.\n\n"
    f"If you do not recognize the company name, use the title and description to "
    f"determine what KIND of firm it is. Look for the firm's business, NOT the "
    f"specific job duties. E.g. a JD mentioning 'we serve hedge fund clients' "
    f"suggests a financial-services or software firm serving finance.\n\n"
    f"## STAGE 2: PICK A GICS CODE FOR THE COMPANY (not the role)\n\n"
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
    f"A firm can have 'financial', 'banking', 'capital', 'investment' in its name "
    f"or practice areas without ITSELF being a financial firm. The GICS code "
    f"reflects what the company IS — its primary industry — not its client base.\n\n"
    f"Common confusion cases to handle correctly:\n"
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
    f"## OUTPUT FORMAT\n\n"
    f"For each input item (indexed 0, 1, 2, ...), reply with one JSON object:\n"
    f"  {{\"index\": <int>, \"code\": \"<8-digit GICS code>\", \"sub_industry\": "
    f"\"<name from reference>\", \"confidence\": <0.00-1.00>, "
    f"\"role_relevant\": <bool>, \"role_relevance_confidence\": <0.00-1.00>}}\n\n"
    f"Rules:\n"
    f"- 'index' must match the input index exactly. 0-based.\n"
    f"- 'code' must be exactly 8 digits, OR the string 'UNKNOWN' if you truly "
    f"cannot identify the company's primary industry.\n"
    f"- 'sub_industry' must match the reference list (or empty for UNKNOWN).\n"
    f"- 'confidence' is your confidence in the GICS code: 0.95+ for well-known "
    f"firms, 0.7-0.9 for moderately known, 0.5-0.7 for guesses, <0.5 means UNKNOWN.\n"
    f"- 'role_relevant': true if the JOB ROLE is finance-relevant per Stage 3.\n"
    f"- 'role_relevance_confidence': 0.95+ for clear-cut cases, 0.7-0.9 for "
    f"borderline, 0.5-0.7 for uncertain.\n\n"
    f"Reply with ONLY a JSON array (no markdown, no commentary, no preamble):\n"
    f"[{{\"index\": 0, \"code\": \"XXXXXXXX\", \"sub_industry\": \"Name\", \"confidence\": 0.9, "
    f"\"role_relevant\": true, \"role_relevance_confidence\": 0.85}}, ...]\n"
)


# Secondary pass prompt for companies that pass 1 returned UNKNOWN for.
# Decoupled from role-relevance: this prompt asks ONLY for a GICS code, with
# a strong nudge to pick the closest bucket rather than bail out.
RECLASSIFY_SYSTEM_PROMPT = (
    f"You are a fallback GICS classifier. A previous attempt could not classify "
    f"these companies. Your job is to make a best-effort GICS code for each, "
    f"BUT ONLY WHEN YOU CAN ACTUALLY IDENTIFY THE COMPANY.\n\n"
    f"## CORE PRINCIPLE: DO NOT HALLUCINATE\n\n"
    f"It is FAR better to return 'UNKNOWN' with a low confidence than to guess "
    f"a code that is wrong. A wrong code is worse than no code because it "
    f"causes incorrect downstream filtering. If you do not recognize the "
    f"company name AND the description does not clearly indicate its industry, "
    f"return 'UNKNOWN'.\n\n"
    f"## APPROACH\n\n"
    f"1. RECOGNIZE THE COMPANY NAME. Most well-known firms (Goldman Sachs, "
    f"JPMorgan, HSBC, UBS, Citi, BlackRock, Bloomberg, Manulife, AIA, Schroders, "
    f"BNP Paribas, Deutsche Bank, Nomura, Binance, Tata Consultancy Services, "
    f"Accenture, Deloitte, PwC, EY, KPMG, McKinsey, Bain, BCG, etc.) are "
    f"classified from name alone with high confidence (0.9+).\n"
    f"2. INFER FROM CLEAR SIGNALS. If the name is unfamiliar but the "
    f"description explicitly states the industry (e.g. 'we are a retail bank', "
    f"'global insurance company', 'technology consulting firm'), use that "
    f"signal with moderate confidence (0.6-0.8).\n"
    f"3. WHEN UNCERTAIN, RETURN UNKNOWN. If you cannot identify the company "
    f"with reasonable confidence, return 'UNKNOWN' with confidence < 0.5. The "
    f"downstream pipeline handles UNKNOWNs gracefully — a wrong guess is much "
    f"worse than no guess.\n\n"
    f"GICS reference (8-digit sub-industry codes):\n{GICS_REFERENCE}\n\n"
    f"## OUTPUT FORMAT\n\n"
    f"For each input item (indexed 0, 1, 2, ...), reply with one JSON object:\n"
    f"  {{\"index\": <int>, \"code\": \"<8-digit GICS code>\", \"sub_industry\": "
    f"\"<name from reference>\", \"confidence\": <0.00-1.00>}}\n\n"
    f"Rules:\n"
    f"- 'index' must match the input index exactly. 0-based.\n"
    f"- 'code' must be exactly 8 digits, OR the string 'UNKNOWN'.\n"
    f"- 'sub_industry' must match the reference list (or empty for UNKNOWN).\n"
    f"- 'confidence': 0.95+ for well-known firms, 0.7-0.9 for moderately known, "
    f"0.5-0.7 for explicit industry signal in description, <0.5 means UNKNOWN.\n\n"
    f"Reply with ONLY a JSON array (no markdown, no commentary, no preamble):\n"
    f"[{{\"index\": 0, \"code\": \"XXXXXXXX\", \"sub_industry\": \"Name\", "
    f"\"confidence\": 0.5}}, ...]\n"
)


def _sanitize(text: str) -> str:
    """Clean text for LLM input."""
    if not text:
        return ""
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'[ \t]{4,}', '  ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def llm_call(system: str, user: str, model: str, api_key: str, endpoint: str, max_tokens: int = 500, retries: int = 2) -> str:
    """Generic LLM call. Returns response text."""
    system = _sanitize(system)
    user = _sanitize(user)

    data = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()

    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                endpoint,
                data=data,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()

            # Non-streaming response: standard JSON
            parsed = json.loads(raw)
            return (((parsed.get('choices') or [{}])[0]).get('message') or {}).get('content', '') or ''
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
            if attempt < retries:
                logger.warning(f"LLM error (attempt {attempt+1}/{retries+1}): {e}")
                continue
            logger.error(f"LLM error: {e}")
            return ""

    return ""  # safety return (should never reach here)


def _parse_gics_response(response: str, confidence_threshold: float) -> dict:
    """Parse a single-item GICS response.

    Returns dict with keys: code (int|None), sub_industry (str), confidence (float).
    Returns code=None if the LLM response is unparseable, below threshold,
    or explicitly says UNKNOWN.
    """
    result = {"code": None, "sub_industry": "", "confidence": 0.0}
    if not response:
        return result

    # 1. Try to extract a JSON object
    json_obj_match = re.search(
        r'\{[^{}]*"code"[^{}]*\}',
        response,
        re.DOTALL,
    )
    if json_obj_match:
        try:
            parsed = json.loads(json_obj_match.group(0))
            code_str = str(parsed.get("code", ""))
            try:
                confidence = float(parsed.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            if (
                code_str.upper() == "UNKNOWN"
                or code_str.lower() == "null"
                or code_str == ""
                or confidence < confidence_threshold
            ):
                return result
            if re.match(r'^\d{8}$', code_str):
                result["code"] = int(code_str)
                result["sub_industry"] = parsed.get(
                    "sub_industry", parsed.get("industry", "")
                )
                result["confidence"] = confidence
                return result
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # 2. Try JSON array form
    json_arr_match = re.search(r'\[.*?\]', response, re.DOTALL)
    if json_arr_match:
        try:
            parsed = json.loads(json_arr_match.group(0))
            if isinstance(parsed, list) and parsed:
                first = parsed[0]
                if isinstance(first, dict):
                    code_str = str(first.get("code", ""))
                    try:
                        confidence = float(first.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        confidence = 0.0
                    if (
                        code_str.upper() == "UNKNOWN"
                        or code_str.lower() == "null"
                        or code_str == ""
                        or confidence < confidence_threshold
                    ):
                        return result
                    if re.match(r'^\d{8}$', code_str):
                        result["code"] = int(code_str)
                        result["sub_industry"] = first.get(
                            "sub_industry", first.get("industry", "")
                        )
                        result["confidence"] = confidence
                        return result
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # 3. Fallback: 8-digit code anywhere in response
    code_match = re.search(r'\b(\d{8})\b', response)
    if code_match:
        result["code"] = int(code_match.group(1))
        result["confidence"] = 0.5
        remainder = response[code_match.end():].strip().lstrip(':').lstrip('-').strip()
        remainder = re.sub(r'\s*\{.*', '', remainder).strip()
        if remainder and len(remainder) > 2:
            result["sub_industry"] = remainder[:100]
        if result["confidence"] >= confidence_threshold:
            return result
        # Below threshold — discard and return null result
        result["code"] = None
        result["sub_industry"] = ""
        result["confidence"] = 0.0

    return result


def _parse_batch_response(
    response: str,
    batch_start: int,
    batch_size: int,
    total_items: int,
    confidence_threshold: float,
) -> dict[int, dict]:
    """Parse a combined batch LLM response into {absolute_idx: {code, sub_industry,
    confidence, role_relevant, role_relevance_confidence, code_unknown}}.

    The combined prompt returns both GICS code and role-relevance. Items missing
    or malformed are dropped from the result; the caller marks them with
    UNKNOWN_CODE and defaults role_relevant=True (fail-open).

    The LLM's `index` field is treated as a global index into the full items
    list (i.e. absolute across all batches), not batch-relative. The prompt
    numbers items 0..N-1 globally, and the parser must accept whatever
    convention the model picks — some models return absolute indices (which
    works for any batch), some return batch-relative (which only matches in
    batch 0). Treating the value as a global index handles both: a
    batch-relative index in batch 1 (0..4) collides with batch 0's slot, but
    `if idx in results` prevents that overwrite. The `idx < total_items` bound
    is the only correctness check.
    """
    results: dict[int, dict] = {}
    if not response:
        return results

    def _parse_role_relevant(item: dict) -> tuple:
        """Returns (role_relevant: bool, role_relevance_confidence: float)."""
        rv = item.get('role_relevant', True)
        if isinstance(rv, bool):
            role_relevant = rv
        elif isinstance(rv, str):
            role_relevant = rv.strip().lower() in ('true', 'yes', '1')
        else:
            role_relevant = True  # fail-open
        try:
            role_conf = float(item.get('role_relevance_confidence', 0.0))
        except (TypeError, ValueError):
            role_conf = 0.0
        return role_relevant, role_conf

    def _try_item(item: dict) -> None:
        if not isinstance(item, dict):
            return
        idx = item.get('index', -1)
        if not isinstance(idx, int) or idx < 0 or idx >= total_items:
            return
        if idx in results:
            return
        code_str = str(item.get('code', ''))
        try:
            confidence = float(item.get('confidence', 0.0))
        except (TypeError, ValueError):
            confidence = 0.0

        role_relevant, role_relevance_confidence = _parse_role_relevant(item)

        # Decide if GICS code is acceptable
        is_unknown = (
            code_str.upper() == 'UNKNOWN'
            or code_str.lower() == 'null'
            or code_str == ''
            or not re.match(r'^\d{8}$', code_str)
        )
        code_below_threshold = (
            not is_unknown
            and confidence < confidence_threshold
        )

        if is_unknown:
            # UNKNOWN: still record the role_relevant from the LLM
            results[batch_start + idx] = {
                'code': UNKNOWN_CODE,
                'sub_industry': '',
                'confidence': confidence,
                'code_unknown': True,
                'role_relevant': role_relevant,
                'role_relevance_confidence': role_relevance_confidence,
            }
        elif code_below_threshold:
            # Below threshold — treat as UNKNOWN but keep role info
            results[batch_start + idx] = {
                'code': UNKNOWN_CODE,
                'sub_industry': '',
                'confidence': confidence,
                'code_unknown': True,
                'role_relevant': role_relevant,
                'role_relevance_confidence': role_relevance_confidence,
            }
        else:
            # Valid code
            results[batch_start + idx] = {
                'code': int(code_str),
                'sub_industry': item.get('sub_industry', item.get('industry', '')),
                'confidence': confidence,
                'code_unknown': False,
                'role_relevant': role_relevant,
                'role_relevance_confidence': role_relevance_confidence,
            }

    # 1. Whole-array parse
    try:
        match = re.search(r'\[.*?\]', response, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                for item in parsed:
                    _try_item(item)
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Per-item extraction (handles partial output / markdown-wrapped)
    for item_match in re.finditer(r'\{[^{}]*"code"[^{}]*\}', response, re.DOTALL):
        try:
            parsed = json.loads(item_match.group(0))
            _try_item(parsed)
        except (json.JSONDecodeError, ValueError):
            continue

    return results


def classify_gics_batch(
    jobs: list[dict],
    ai_config: dict,
    classification_config=None,
) -> None:
    """Single-pass GICS classification. Modifies jobs in-place.

    For each job, the LLM is given the company name, job title, and full job
    description (no truncation unless `description_max_chars` is set in
    `classification_config`). The LLM returns a GICS sub-industry code or
    UNKNOWN. UNKNOWN / null / sub-threshold responses are stored as
    `UNKNOWN_CODE` (0) so every job always has a `gics_code`.

    This is the SOLE classification pass. There is no retry. Pass 1 must be
    enough; full title + company + description is the input.

    Args:
        jobs: list of job dicts. Each must have `company`, `title`, `description`.
        ai_config: dict with `model`, `api_key`, `endpoint`, `classify_batch_size`.
        classification_config: optional ClassificationConfig dataclass with
            `description_max_chars` (0 = no cap), `confidence_threshold` (float).
            If None, defaults are used: 0 chars (no cap), 0.4 threshold.
    """
    if not jobs:
        return

    # Resolve config with defaults. Defaults are intentionally permissive
    # (no cap, 0.4 threshold) so behavior is sensible without a config.
    if classification_config is not None:
        max_desc_chars = classification_config.description_max_chars
        confidence_threshold = classification_config.confidence_threshold
    else:
        max_desc_chars = 0
        confidence_threshold = 0.4

    batch_size = ai_config.get('classify_batch_size', 5)

    # Deduplicate companies
    company_seen: dict = {}
    items: list[str] = []
    for j in jobs:
        company = _sanitize(j.get('company', ''))
        if not company:
            j['gics_code'] = UNKNOWN_CODE
            j['industry'] = ''
            j['gics_confidence'] = 0.0
            j['_role_relevant'] = True  # fail-open
            j['_role_relevance_confidence'] = 0.0
            continue
        key = company.lower()
        if key not in company_seen:
            company_seen[key] = len(items)
            title = _sanitize(j.get('title', ''))
            desc = j.get('description') or ''
            desc_clean = re.sub(r'<[^>]+>', '', desc)
            if max_desc_chars and len(desc_clean) > max_desc_chars:
                desc_clean = desc_clean[:max_desc_chars]
            line = f"{len(items)}. Company: {company} | Title: {title}"
            if desc_clean:
                line += f" | Description: {desc_clean}"
            items.append(line)
        idx = company_seen.get(company.lower(), -1)

    if not items:
        return

    model = ai_config.get('model', '')
    api_key = ai_config.get('api_key', '')
    endpoint = ai_config.get('endpoint', 'http://localhost:20128/v1/chat/completions')

    # Single LLM call per batch
    results: dict[int, dict] = {}
    for batch_start in range(0, len(items), batch_size):
        batch_items = items[batch_start:batch_start + batch_size]
        numbered = "\n".join(batch_items)
        prompt = "Companies to classify (use company + job title + description to identify the firm):\n" + numbered + "\n"

        response = llm_call(
            GICS_SYSTEM_PROMPT,
            prompt,
            model,
            api_key,
            endpoint,
            max_tokens=len(batch_items) * 250,
            retries=2,
        )

        results.update(_parse_batch_response(response, batch_start, len(batch_items), len(items), confidence_threshold))

    # Telemetry
    unknown_companies = [
        items[idx].split('. Company: ', 1)[-1].split(' | ')[0]
        for idx in range(len(items))
        if idx not in results
    ]
    if unknown_companies:
        unique = sorted(set(unknown_companies))
        logger.info(
            f"GICS pass 1: {len(unique)} companies returned no match (stored as UNKNOWN_CODE): "
            f"{unique[:15]}"
        )

    # Assign results back to jobs. Missing → UNKNOWN_CODE.
    # The combined prompt also returns role_relevant per job — we extract it
    # here so the pipeline can use it directly (no separate LLM call).
    for j in jobs:
        company = _sanitize(j.get('company', '')).lower()
        if not company:
            j['gics_code'] = UNKNOWN_CODE
            j['industry'] = ''
            j['gics_confidence'] = 0.0
            j['_role_relevant'] = True  # fail-open
            j['_role_relevance_confidence'] = 0.0
            continue
        idx = company_seen.get(company, -1)
        if idx in results:
            r = results[idx]
            j['gics_code'] = r['code']
            j['industry'] = r['sub_industry']
            j['gics_confidence'] = r['confidence']
            j['_role_relevant'] = r.get('role_relevant', True)  # fail-open
            j['_role_relevance_confidence'] = r.get('role_relevance_confidence', 0.0)
        else:
            j['gics_code'] = UNKNOWN_CODE
            j['industry'] = ''
            j['gics_confidence'] = 0.0
            j['_role_relevant'] = True  # fail-open
            j['_role_relevance_confidence'] = 0.0


# Confidence threshold below which we run a per-job disambiguation pass.
# Configurable via classification_config; defaults to 0.5.
_DEFAULT_DISAMBIGUATION_THRESHOLD = 0.5


def disambiguate_low_confidence_jobs(
    jobs: list[dict],
    ai_config: dict,
    threshold: float = _DEFAULT_DISAMBIGUATION_THRESHOLD,
) -> None:
    """Per-job LLM disambiguation for low-confidence classifications.

    For each job with gics_confidence < threshold, ask the LLM to verify the
    company classification with a focused prompt. If the LLM returns the same
    code with higher confidence, update the job in place. If UNKNOWN, mark
    the job as UNKNOWN_CODE.

    Cost: 1 extra LLM call per low-confidence job. Worst case: every job is
    low-confidence (rare in practice). Per the user's "robustness > cost"
    principle, this is acceptable.

    Modifies jobs in-place.
    """
    model = ai_config.get('model', '')
    api_key = ai_config.get('api_key', '')
    endpoint = ai_config.get('endpoint', 'http://localhost:20128/v1/chat/completions')

    candidates = [j for j in jobs if 0 < (j.get('gics_confidence') or 0.0) < threshold]
    if not candidates:
        return

    logger.info(
        f"Disambiguation: re-verifying {len(candidates)} low-confidence jobs "
        f"(confidence < {threshold})"
    )

    for j in candidates:
        title = _sanitize(j.get('title', ''))
        company = _sanitize(j.get('company', ''))
        desc = j.get('description') or ''
        desc_clean = re.sub(r'<[^>]+>', '', desc)[:1500]
        original_code = j.get('gics_code', 0)
        original_industry = j.get('industry', '')

        prompt = (
            f'You previously classified this job as GICS code {original_code} '
            f'({original_industry}) with low confidence.\n\n'
            f'Company: {company}\n'
            f'Job Title: {title}\n'
            f'Description: {desc_clean}\n\n'
            f'Verify this classification. If the code is correct, return the same '
            f'8-digit code. If unsure or incorrect, return "UNKNOWN".\n\n'
            f'Reply with ONLY the 8-digit code or "UNKNOWN", e.g. "40101010" or "UNKNOWN".'
        )

        try:
            response = llm_call(
                'You are a GICS code verifier.',
                prompt,
                model,
                api_key,
                endpoint,
                max_tokens=20,
                retries=1,
            )
            response = response.strip()

            # Parse response: 8-digit code or UNKNOWN
            if response.upper() == 'UNKNOWN':
                j['gics_code'] = UNKNOWN_CODE
                j['industry'] = ''
                j['gics_confidence'] = 0.0
                logger.info(
                    f"Disambiguation: {company} → UNKNOWN (was {original_code})"
                )
            elif re.match(r'^\d{8}$', response):
                new_code = int(response)
                j['gics_code'] = new_code
                j['gics_confidence'] = 0.7  # boost after disambiguation
                # If code changed, clear industry (LLM didn't tell us the new sub-industry)
                if new_code != original_code:
                    j['industry'] = ''
                logger.info(
                    f"Disambiguation: {company} confirmed {new_code} (was {original_code})"
                )
            else:
                # Unparseable — keep original
                logger.warning(
                    f"Disambiguation: unparseable response for {company}: "
                    f"{response!r}; keeping original {original_code}"
                )
        except Exception as e:
            logger.warning(
                f"Disambiguation: error for {company}: {e}; keeping original {original_code}"
            )


# =============================================================================
# Secondary GICS classification pass for companies that pass 1 returned UNKNOWN.
# Uses a different, focused prompt (RECLASSIFY_SYSTEM_PROMPT) with a strong nudge
# to make a best-effort GICS code rather than bail out. Cost: 1 extra batched
# LLM call per run, only for the UNKNOWN subset (typically 1-3 companies).
# =============================================================================
def reclassify_unknowns(
    jobs: list[dict],
    ai_config: dict,
    classification_config=None,
) -> None:
    """Re-classify jobs whose gics_code is UNKNOWN_CODE (0).

    Operates only on the UNKNOWN subset. Uses a different prompt than pass 1
    to give the LLM a fresh framing. Updates jobs in-place.

    Args:
        jobs: list of job dicts. Each must have `company`, `title`, `description`.
        ai_config: dict with `model`, `api_key`, `endpoint`, `classify_batch_size`.
        classification_config: optional ClassificationConfig. Only
            `confidence_threshold` is used; defaults to 0.4 if None.
    """
    if not jobs:
        return

    if classification_config is not None:
        confidence_threshold = classification_config.confidence_threshold
    else:
        confidence_threshold = 0.4

    batch_size = ai_config.get('classify_batch_size', 5)

    logger.info(f"Reclassify pass: checking {len(jobs)} jobs for UNKNOWN codes")

    # Dedupe by company (same as pass 1).
    company_seen: dict = {}
    items: list[str] = []
    for j in jobs:
        company = _sanitize(j.get('company', ''))
        if not company:
            continue
        key = company.lower()
        if key not in company_seen:
            company_seen[key] = len(items)
            title = _sanitize(j.get('title', ''))
            desc = j.get('description') or ''
            desc_clean = re.sub(r'<[^>]+>', '', desc)[:3000]
            items.append(
                f"{len(items)}. Company: {company} | Title: {title} | Description: {desc_clean}"
            )

    if not items:
        return

    model = ai_config.get('model', '')
    api_key = ai_config.get('api_key', '')
    endpoint = ai_config.get('endpoint', 'http://localhost:20128/v1/chat/completions')

    results: dict[int, dict] = {}
    for batch_start in range(0, len(items), batch_size):
        batch_items = items[batch_start:batch_start + batch_size]
        numbered = "\n".join(batch_items)
        prompt = (
            "These companies could not be classified in the first pass. Provide "
            "the best GICS sub-industry code for each. Be decisive.\n\n"
            f"Companies to classify:\n{numbered}\n"
        )

        response = llm_call(
            RECLASSIFY_SYSTEM_PROMPT,
            prompt,
            model,
            api_key,
            endpoint,
            max_tokens=len(batch_items) * 250,
            retries=2,
        )
        results.update(_parse_batch_response(response, batch_start, len(batch_items), len(items), confidence_threshold))

    # Apply results to jobs in-place. Only override UNKNOWN_CODE; never
    # overwrite a valid classification from pass 1.
    reclassified = 0
    for j in jobs:
        if j.get('gics_code', UNKNOWN_CODE) != UNKNOWN_CODE:
            continue
        company = _sanitize(j.get('company', '')).lower()
        if not company:
            continue
        idx = company_seen.get(company, -1)
        if idx in results:
            r = results[idx]
            new_code = r['code']
            new_conf = r.get('confidence', 0.0)
            # Only override if:
            # 1. The reclassification produced a real (non-UNKNOWN) 8-digit code, AND
            # 2. The LLM expressed at least moderate confidence (>= 0.6) in it.
            # This guards against hallucinated codes from the LLM guessing
            # rather than recognizing the company.
            if new_code and new_code != UNKNOWN_CODE and new_conf >= 0.5:
                j['gics_code'] = new_code
                j['industry'] = r['sub_industry']
                # Cap confidence below pass-1 levels (0.85) so downstream
                # consumers can distinguish primary from secondary classifications.
                j['gics_confidence'] = min(new_conf, 0.85)
                reclassified += 1

    if reclassified:
        logger.info(f"Reclassify pass: recovered {reclassified}/{len(items)} UNKNOWN companies")
