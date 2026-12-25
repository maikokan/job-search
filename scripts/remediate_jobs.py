"""One-shot existing-data remediation for job-search.

Deterministic rules cover only explicit, evidence-backed user criteria
(stale non-notify approvals, title reject words, obvious sales titles, and
explicit Cantonese / >5-year requirement quotes). Borderline approvals and
candidate false-negative rejections are re-judged concurrently with the
configured LLM prompt/filters (multipass-v5-<hash>). Recovered rejected jobs
are approved without resending Telegram; uncertain outcomes are marked
notified=1/notified_at=NULL so they remain visible without creating a digest.

Usage:
    uv run python scripts/remediate_jobs.py --dry-run
    uv run python scripts/remediate_jobs.py --apply --workers 3
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.cli import load_config  # noqa: E402
from src.config import validate_config  # noqa: E402
from src.db import setup_database  # noqa: E402
from src.gics import (  # noqa: E402
    build_classification_prompt,
    classification_prompt_version,
    llm_call,
)
from src.orchestrate import classify_and_persist  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

load_dotenv(ROOT / ".env")

DESIRED = {
    40101010, 40101015, 40201020, 40201030, 40201040, 40201050, 40201060,
    40202010, 40203010, 40203020, 40203030, 40203040, 40204010, 60101010,
    60102510, 60103010, 60104010, 60105010, 60106010, 60106020,
}
REJECT_WORDS = [
    "VP", "Vice President", "Director", "Executive", "Branch", "Manager",
    "Relationship", "Senior", "CEO", "Chief", "CFO", "COO", "CRO", "President",
    "Head", "Principal", "AVP", "Sr.", "总经理", "副总", "总监", "经理",
    "主管", "主任", "资深", "部長", "課長",
]
EXCLUDED_ROLE_RE = re.compile(
    r"\b(engineer|engineering|developer|software|programmer|devops|technician|"
    r"data scientist|marketing|brand|social media|content|copywriter|"
    r"communications|public relations|administrator|receptionist|secretary|"
    r"human resources|recruiter|talent acquisition|legal|counsel|paralegal|"
    r"designer|graphic|teacher|tutor|nurse|doctor|waiter|chef|cook|cleaner|"
    r"driver|security guard)\b",
    re.I,
)
SALES_TITLE_RE = re.compile(
    r"\b(sales\s+(associate|representative|specialist|manager|director|"
    r"executive|consultant|advisor|agent|officer)|account executive|"
    r"business development(\s+(manager|representative|director|associate))?|"
    r"financial consultant|financial planner|financial advisor|"
    r"insurance agent|real estate agent|broker|relationship manager|"
    r"wealth management\s+(trainee|manager|advisor|specialist|consultant)|"
    r"investment representative|sales development representative)\b",
    re.I,
)
ENTRY_RE = re.compile(
    r"\b(intern|internship|graduate|grad|analyst|associate|entry|junior|jr\.?|"
    r"summer|trainee|off.?cycle|placement|student|apprentice)\b",
    re.I,
)
COUNTER_RE = re.compile(
    r"\b(intern|internship|graduate|grad|analyst|associate|assistant|trainee|"
    r"summer|placement|student|apprentice|program|programme|support|operations|"
    r"analytics|trading|office)\b|\bCEO Office\b|\bOffice of\b|"
    r"部門|部门|チーム|統括",
    re.I,
)


def load_valid_gics() -> set[int]:
    rows = csv.DictReader(
        open(ROOT / "data" / "gics_reference.csv", encoding="utf-8-sig")
    )
    return {
        int(r["Sub-Industry Code"].strip())
        for r in rows
        if r["Sub-Industry Code"].strip().isdigit()
    }


def title_reject_word(title: str) -> str | None:
    t = title or ""
    for word in REJECT_WORDS:
        if any(ord(ch) > 127 for ch in word):
            if word in t:
                return word
        elif word == "Sr.":
            if re.search(r"\bsr\.?(?=\s|$)", t, re.I):
                return word
        elif re.search(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", t, re.I):
            return word
    return None


def strict_cantonese_quote(text: str) -> str | None:
    for sent in re.split(r"(?<=[.!?。！？\n])\s*", text or ""):
        if not re.search(r"cantonese|廣東話|广东话|粤语|粵語", sent, re.I):
            continue
        if re.search(
            r"\bplus\b|preferred|preference|advantage|desirable|bonus|"
            r"nice to have|not required|optional|優先|优先|加分|and/or|"
            r"or\s+mandarin|mandarin\s+or|cantonese\s+or|"
            r"cantonese\s*/\s*mandarin|mandarin\s*/\s*cantonese",
            sent,
            re.I,
        ):
            continue
        if re.search(
            r"\b(fluent|native|proficiency|proficient|working language|"
            r"working proficiency|must|required|require|command)\b|"
            r"流利|操|必須|必须|良好|精通|母語|母语",
            sent,
            re.I,
        ):
            return " ".join(sent.split())[:300]
    return None


def strict_experience_quote(text: str) -> str | None:
    txt = text or ""
    pattern = re.compile(
        r"(?<![\d.])(\d{1,2})\s*(?:\+|plus)?\s*"
        r"(?:[-–—]\s*(\d{1,2})\s*)?(?:years?|yrs?)\b[^.\n]{0,60}"
        r"(?:experience|relevant|work|pqe|practice)",
        re.I,
    )
    for m in pattern.finditer(txt):
        nums = [int(g) for g in m.groups() if g]
        if not nums or min(nums) <= 5:
            continue
        # Ignore company-history / upper-cap wording and implausible numbers.
        sent_start = max(
            txt.rfind(".", 0, m.start()),
            txt.rfind("\n", 0, m.start()),
            txt.rfind("。", 0, m.start()),
        )
        sentence = txt[sent_start + 1:m.end() + 80]
        if re.search(
            r"no more than|within (the )?(past|last)|our team|company|founded|"
            r"since \d{4}|history|over the (past|last)|collectively",
            sentence,
            re.I,
        ):
            continue
        if max(nums) > 25:
            continue
        return " ".join(m.group(0).split())[:300]
    return None


def has_desc(job: dict) -> bool:
    return len((job.get("description") or "").strip()) >= 50


def latest_decisions(conn: sqlite3.Connection) -> dict[str, dict]:
    out = {}
    for d in conn.execute(
        "select d.*, row_number() over(partition by job_id "
        "order by aggregated_at desc, id desc) rn from decisions d"
    ):
        r = dict(d)
        if r["rn"] == 1:
            out[r["job_id"]] = r
    return out


def load_jobs(conn: sqlite3.Connection) -> dict[str, list[dict]]:
    by = collections.defaultdict(list)
    for row in conn.execute("select * from jobs"):
        j = dict(row)
        by[j["status"]].append(j)
    return by


def compute_plan(conn: sqlite3.Connection) -> dict:
    valid_gics = load_valid_gics()
    latest = latest_decisions(conn)
    by = load_jobs(conn)
    approved = by["approved"]
    rejected = by["rejected"]

    deterministic: list[tuple[dict, str, str]] = []
    det_ids: set[str] = set()
    v5_ids = {
        jid for jid, d in latest.items()
        if str(d.get("prompt_version") or "").startswith("multipass-v5")
    }

    def add_det(job, reason, detail):
        if job["id"] in det_ids or job["id"] in v5_ids:
            return
        det_ids.add(job["id"])
        deterministic.append((job, reason, detail))

    # 1. Stale non-notify approvals.
    for j in approved:
        d = latest.get(j["id"])
        if d is None or d.get("outcome") != "notify":
            add_det(
                j,
                "aggregated_reject",
                "Remediation 2026-12-26: stale approved row whose latest "
                f"decision was {d.get('outcome') if d else 'missing'}; removed "
                "from the approved inbox.",
            )
    # 2. Title reject words (only unambiguous titles; entry/support terms go
    # to the LLM as borderline).
    for j in approved:
        title = j.get("title") or ""
        word = title_reject_word(title)
        if word and not COUNTER_RE.search(title):
            add_det(
                j,
                "rule_violation",
                "Remediation 2026-12-26: title matches excluded seniority/role "
                f'reject word "{word}" — "{j.get("title")}".',
            )
    # 3. Obvious sales titles (user asked no sales roles; entry/support
    # variants go to the LLM).
    for j in approved:
        title = j.get("title") or ""
        m = SALES_TITLE_RE.search(title)
        if m and not COUNTER_RE.search(title):
            add_det(
                j,
                "rule_violation",
                "Remediation 2026-12-26: sales-role filter — title indicates a "
                f'primary sales/client-acquisition role — "{j.get("title")}".',
            )
    # 4. Explicit Cantonese requirement quotes.
    for j in approved:
        quote = strict_cantonese_quote(j.get("description") or "")
        if quote:
            add_det(
                j,
                "rule_violation",
                "Remediation 2026-12-26: Cantonese requirement filter — "
                f'"{quote}"',
            )
    # 5. Explicit >5 years experience quotes.
    for j in approved:
        quote = strict_experience_quote(j.get("description") or "")
        if quote:
            add_det(
                j,
                "rule_violation",
                "Remediation 2026-12-26: >5 years experience filter — "
                f'"{quote}"',
            )

    # LLM re-judgment candidates.
    llm_jobs: list[dict] = []
    llm_reasons: dict[str, list[str]] = {}

    for j in approved:
        if j["id"] in det_ids or not has_desc(j):
            continue
        reasons = []
        d = latest.get(j["id"], {})
        pv = str(d.get("prompt_version") or "")
        if pv.startswith("multipass-v5"):
            continue  # already re-judged by remediation (possibly recovered)
        if pv.startswith(("multipass-v3", "multipass-v4")):
            reasons.append("current_prompt_approval")
        g = j.get("gics_code")
        if g is None:
            reasons.append("null_gics")
        elif int(g) not in valid_gics:
            reasons.append("invalid_gics")
        title = j.get("title") or ""
        if title_reject_word(title):
            reasons.append("reject_word_title")
        if SALES_TITLE_RE.search(title) or re.search(r"\bsales\b", title, re.I):
            reasons.append("sales_title")
        if strict_cantonese_quote(j.get("description") or ""):
            reasons.append("cantonese_requirement")
        if strict_experience_quote(j.get("description") or ""):
            reasons.append("experience_requirement")
        if EXCLUDED_ROLE_RE.search(title):
            reasons.append("excluded_role_title")
        if reasons:
            llm_jobs.append(j)
            llm_reasons[j["id"]] = reasons

    for j in rejected:
        if not has_desc(j):
            continue
        d = latest.get(j["id"], {})
        pv = str(d.get("prompt_version") or "")
        if pv.startswith("multipass-v5"):
            continue  # already re-judged by remediation
        if str(j.get("rejection_detail") or "").startswith("Remediation "):
            continue  # deterministic remediation already applied
        reason = j.get("rejection_reason")
        tags = []
        if reason == "gics_not_desired":
            tags.append("gics_not_desired")
        elif reason == "company_blocked":
            tags.append("company_blocked")
        elif reason == "aggregated_reject":
            g = j.get("gics_code")
            if pv.startswith(("multipass-v3", "multipass-v4")) and (
                g in DESIRED or d.get("aggregated_role_relevant") == 1
            ):
                tags.append("recent_desired_finance")
            elif (
                g in DESIRED
                and d.get("aggregated_role_relevant") == 1
                and ENTRY_RE.search(j.get("title") or "")
                and not title_reject_word(j.get("title") or "")
                and not strict_cantonese_quote(j.get("description") or "")
                and not strict_experience_quote(j.get("description") or "")
            ):
                tags.append("older_entry_desired")
        g = j.get("gics_code")
        if g is not None and int(g) not in valid_gics:
            tags.append("invalid_gics")
        if tags:
            llm_jobs.append(j)
            llm_reasons[j["id"]] = tags

    return {
        "valid_gics": valid_gics,
        "latest": latest,
        "approved": approved,
        "rejected": rejected,
        "deterministic": deterministic,
        "llm_jobs": llm_jobs,
        "llm_reasons": llm_reasons,
    }


def apply_deterministic(conn: sqlite3.Connection, actions: list[tuple[dict, str, str]]) -> None:
    now = datetime.datetime.now().isoformat()
    for job, reason, detail in actions:
        conn.execute(
            "UPDATE jobs SET status='rejected', rejection_reason=?, "
            "rejection_detail=?, notified=CASE WHEN notified=1 THEN 1 ELSE 0 END "
            "WHERE id=?",
            (reason, detail, job["id"]),
        )
        conn.execute(
            """
            INSERT INTO decisions
              (job_id, prompt_version, model, outcome, aggregated_fit,
               aggregated_gics_code, aggregated_role_relevant, confidence,
               rejection_reason, num_passes, escalated, aggregated_at,
               violated_filters)
            VALUES (?, 'remediation-v1', 'deterministic-remediation', 'reject',
                    'no', ?, ?, 0.0, ?, 1, 0, ?, NULL)
            ON CONFLICT(job_id, prompt_version) DO UPDATE SET
              outcome=excluded.outcome,
              aggregated_fit=excluded.aggregated_fit,
              rejection_reason=excluded.rejection_reason,
              aggregated_at=excluded.aggregated_at
            """,
            (
                job["id"],
                job.get("gics_code"),
                None if job.get("aggregated_role_relevant") is None else 1,
                reason,
                now,
            ),
        )
    conn.commit()


def classify_llm_batch(
    config: dict, validated, db_path: str, chunk: list[dict]
) -> list:
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        ai = config.get("ai", {}) or {}
        filters = list(validated.filters or [])
        pv = classification_prompt_version(filters)
        system_prompt = build_classification_prompt(filters)
        pipe = Pipeline(config, validated, no_ai=False, dry_run=False)

        def llm_caller(system, user, **kwargs):
            return llm_call(
                system,
                user,
                model=ai.get("model", ""),
                api_key=ai.get("api_key", ""),
                endpoint=ai.get("endpoint", ""),
                runlog=None,
                cache_role="classify",
                prompt_version=pv,
                tracker=None,
                seed=kwargs.get("seed"),
                temperature=kwargs.get("temperature"),
                max_tokens=int(kwargs.get("max_tokens") or 3000),
                timeout=float(kwargs.get("timeout") or 300.0),
            )

        decisions = classify_and_persist(
            conn=conn,
            jobs=chunk,
            ai_config=ai,
            prompt_version=pv,
            model=ai.get("model", ""),
            prompt_builder=pipe._make_prompt_builder(),
            llm_caller=llm_caller,
            n_passes=1,
            batch_size=len(chunk),
            runlog=None,
            max_llm_calls=0,
            filters=filters,
            system_prompt=system_prompt,
        )
        conn.commit()
        return decisions
    finally:
        conn.close()


def run_llm_phase(
    conn: sqlite3.Connection,
    config: dict,
    validated,
    db_path: str,
    jobs: list[dict],
    *,
    batch_size: int,
    workers: int,
    apply: bool,
    report: dict,
) -> dict:
    if not jobs:
        return {"attempted": 0, "outcomes": {}}
    # Annotate hints once on the main connection (blocked aliases etc.).
    pipe = Pipeline(config, validated, no_ai=False, dry_run=False)
    pipe._annotate_hints(conn, jobs)
    conn.commit()
    # Keep only JSON/report-relevant fields in job dicts (descriptions are
    # needed by the prompt builder, so pass the full dicts).
    chunks = [jobs[i:i + batch_size] for i in range(0, len(jobs), batch_size)]
    if not apply:
        return {"attempted": len(jobs), "outcomes": {}, "would_batch": len(chunks)}

    results: dict[str, tuple] = {}
    errors: list[str] = []

    def work(chunk):
        for attempt in range(4):
            try:
                decs = classify_llm_batch(config, validated, db_path, chunk)
                return chunk, decs, None
            except Exception as e:  # noqa: BLE001 — retry empty/transient errors
                if attempt == 3:
                    return chunk, None, f"{type(e).__name__}: {e}"
                time.sleep(1.5 * (attempt + 1))
        return chunk, None, "unreachable"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = [ex.submit(work, c) for c in chunks]
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            chunk, decs, err = fut.result()
            done += 1
            if err:
                errors.append(f"batch error: {err}")
                for j in chunk:
                    results[j["id"]] = ("error", err)
                continue
            for j, dec in zip(chunk, decs, strict=False):
                jid = j["id"]
                if dec is None:
                    results[jid] = ("no_decision", None)
                    continue
                outcome = dec.outcome
                results[jid] = (
                    outcome,
                    {
                        "fit": dec.aggregated_fit,
                        "gics": dec.aggregated_gics_code,
                        "role_relevant": dec.aggregated_role_relevant,
                        "violations": [v.index for v in dec.violated_filters],
                    },
                )
            if done % 10 == 0 or done == len(chunks):
                print(
                    f"[llm] completed {done}/{len(chunks)} batches "
                    f"({len(results)} jobs)",
                    flush=True,
                )
    # Post-processing flags in DB: no Telegram sends, clear stale rejection
    # fields on recovered approvals, and keep uncertain rows visible without
    # triggering the review digest.
    for job in jobs:
        jid = job["id"]
        info = results.get(jid)
        if not info or info[0] in ("error", "no_decision"):
            continue
        outcome = info[0]
        if outcome == "notify":
            conn.execute(
                "UPDATE jobs SET status='approved', rejection_reason=NULL, "
                "rejection_detail=NULL, notified=CASE WHEN ?='rejected' THEN 1 ELSE notified END, "
                "notified_at=CASE WHEN ?='rejected' THEN NULL ELSE notified_at END, "
                "notification_pending=CASE WHEN ?='rejected' THEN 0 ELSE notification_pending END "
                "WHERE id=?",
                (job.get("status"), job.get("status"), job.get("status"), jid),
            )
        elif outcome in ("uncertain", "escalate"):
            if job.get("status") == "rejected":
                conn.execute(
                    "UPDATE jobs SET notified=1, notified_at=NULL, "
                    "notification_pending=0 WHERE id=?",
                    (jid,),
                )
    conn.commit()
    report["llm_errors"] = errors
    return {"attempted": len(jobs), "outcomes": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    apply = args.apply and not args.dry_run

    config = load_config(args.config)
    validated = validate_config(config, no_ai=False)
    db_path = args.db_path or str(ROOT / config.get("database", {}).get("path", "data/jobs.db"))
    db_path = str(Path(db_path).resolve())
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.report or str(
        Path("/root/job-search-backups") / f"remediation-report-{ts}.json"
    )

    conn = setup_database(db_path)
    try:
        plan = compute_plan(conn)
        llm_jobs = plan["llm_jobs"]
        if args.limit:
            llm_jobs = llm_jobs[: args.limit]
        det = plan["deterministic"]
        print(
            f"db={db_path} approved={len(plan['approved'])} "
            f"rejected={len(plan['rejected'])}",
            flush=True,
        )
        print(
            f"deterministic_actions={len(det)} "
            f"llm_jobs={len(llm_jobs)} "
            f"llm_reason_counts={dict(collections.Counter(r for j in llm_jobs for r in plan['llm_reasons'][j['id']]))}",
            flush=True,
        )
        report = {
            "started_at": ts,
            "db_path": db_path,
            "apply": apply,
            "before": {
                "approved": len(plan["approved"]),
                "rejected": len(plan["rejected"]),
            },
            "deterministic_count": len(det),
            "deterministic_samples": [
                {
                    "id": j["id"],
                    "title": j.get("title"),
                    "company": j.get("company"),
                    "reason": reason,
                    "detail": detail[:300],
                }
                for j, reason, detail in det[:50]
            ],
            "llm_jobs": len(llm_jobs),
            "llm_reason_counts": dict(
                collections.Counter(
                    r for j in llm_jobs for r in plan["llm_reasons"][j["id"]]
                )
            ),
        }
        if not apply:
            report["dry_run"] = True
            Path(report_path).write_text(json.dumps(report, indent=2))
            print(f"dry-run report: {report_path}")
            return 0

        apply_deterministic(conn, det)
        report["deterministic_applied"] = len(det)

        # Only re-fetch jobs still in their original status for LLM phase:
        # exclude any jobs deterministic already rejected.
        det_ids = {j["id"] for j, _r, _d in det}
        llm_jobs = [j for j in llm_jobs if j["id"] not in det_ids]
        llm_result = run_llm_phase(
            conn,
            config,
            validated,
            db_path,
            llm_jobs,
            batch_size=args.batch_size,
            workers=args.workers,
            apply=True,
            report=report,
        )
        report["llm_attempted"] = llm_result["attempted"]
        report["llm_outcomes"] = dict(
            collections.Counter(
                v[0] for v in llm_result["outcomes"].values()
            )
        )
        report["llm_change_ids"] = [
            jid
            for jid, (out, _meta) in llm_result["outcomes"].items()
            if out in ("notify", "reject", "uncertain", "escalate")
        ]

        by_after = load_jobs(conn)
        report["after"] = {
            "approved": len(by_after["approved"]),
            "rejected": len(by_after["rejected"]),
            "unknown": len(by_after["unknown"]),
        }
        report["finished_at"] = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        Path(report_path).write_text(json.dumps(report, indent=2))
        print("after", report["after"], "report", report_path, flush=True)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
