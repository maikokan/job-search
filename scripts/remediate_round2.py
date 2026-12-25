"""Round-2 remediation: residual criteria cleanup + deterministic FP recovery.

1. Legacy stale approvals that were wrongly swept to rejected by round 1 are
   archived as unknown (Needs review) with an uncertain remediation decision.
2. Approved rows left with notified=0 are marked settled (notified=1,
   notified_at=NULL) without sending Telegram.
3. Residual explicit hard-rule violations in remaining approved rows are
   rejected deterministically with evidence quotes.
4. A small set of audited deterministic false positives is re-judged once
   with the current LLM prompt.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cli import load_config  # noqa: E402
from src.config import validate_config  # noqa: E402
from src.db import setup_database  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import remediate_jobs as r  # noqa: E402

CANT_RE = re.compile(r"cantonese|廣東話|广东话|粤语|粵語", re.I)
CANT_PREF = re.compile(
    r"\bplus\b|preferred|preference|advantage|desirable|bonus|nice to have|"
    r"not required|optional|and/or|or\s+mandarin|mandarin\s+or|"
    r"cantonese\s+or|cantonese\s*/\s*mandarin|mandarin\s*/\s*cantonese|"
    r"優先|优先|加分",
    re.I,
)
CANT_REQ = re.compile(
    r"fluen|native|working (language|proficiency)|proficien|required|require|"
    r"must|command|communicat|bilingual|spoken|written|流利|操|必須|必须|"
    r"精通|母語|母语|口語|口语",
    re.I,
)
EXP_RE = re.compile(
    r"(?<![\d.])(\d{1,2})\s*(?:\+|plus)?\s*"
    r"(?:[-–—]\s*(\d{1,2})\s*)?(?:years?|yrs?)\b[^.\n]{0,60}"
    r"(?:experience|relevant|work|pqe|practice)",
    re.I,
)
EXP_SKIP = re.compile(
    r"no more than|within (the )?(past|last)|our team|company|founded|"
    r"since \d{4}|history|over the (past|last)|collectively",
    re.I,
)
PRIMARY_SALES_RE = re.compile(
    r"\b(private banker|investment counsell?or|private client advisor|"
    r"client advisor|wealth advisor|wealth planner|financial advisor|"
    r"financial planner|financial consultant|relationship manager|broker|"
    r"account executive|sales intern|sales (assistant|associate|representative|"
    r"specialist|manager|director|executive|consultant)|"
    r"credit sales assistant|global markets sales|commodity sales|"
    r"icg sales|business development)\b",
    re.I,
)
SALES_ALLOW = re.compile(
    r"\b(support|middle office|sales\s*(&|and)\s*trading|trading|"
    r"analyst|analytics|risk|control|compliance|operations|trader)\b",
    re.I,
)
ADMIN_RE = re.compile(
    r"^(stock plan administrator|administrator)\b|"
    r"\bcredit administration\b|\bfinance administration\b|"
    r"\bhr\s*&\s*it administrative\b|\badministrative associate\b",
    re.I,
)
SENIOR_CONSULTANT_RE = re.compile(r"\bsenior consultant\b", re.I)

RECOVERY_IDS = {
    "abe32f154da5a3aa",  # Waystone: 25 years quote described the firm
    "2286938919ab3a1e",  # Howden: Executive, Employee Benefits (Fresh Graduates)
    "d3c1364b2fc49fa4",  # GLAS Junior Transaction Manager
    "63a671b88d128077",  # Bupa Broker Service Consultant
    "52bc7241e8d0f18b",  # CICC Equity Financing Business Development
    "39958083c0fffd01",  # CICC Equity Financing Business Development (dup)
}


def cantonese_requirement(text: str) -> str | None:
    for sent in re.split(r"(?<=[.!?。！？\n])\s*", text or ""):
        if not CANT_RE.search(sent) or CANT_PREF.search(sent):
            continue
        if CANT_REQ.search(sent):
            return " ".join(sent.split())[:300]
    return None


REQ_YEARS_RE = re.compile(
    r"(?<![\d.])(\d{1,2})\s*(?:\+|plus)?\s*"
    r"(?:(?:[-–—]|to)\s*(\d{1,2})\s*(?:\+|plus)?\s*)?"
    r"(?:years?|yrs?)\b[^\n]{0,80}?"
    r"(?:experience|relevant|work|pqe|practice)",
    re.I,
)
OPTIONAL_RE = re.compile(
    r"preferab|preferred|preferably|ideally|a plus|\bplus\b|not required|"
    r"nice to have|advantage|\basset\b|valuable|desirable|would be",
    re.I,
)
FIRM_CONTEXT_RE = re.compile(
    r"our team|our firm|we have|the firm|the company|founded|since \d{4}|"
    r"company history|collectively",
    re.I,
)


def experience_requirement(text: str) -> str | None:
    """Return an explicit mandatory >5-year requirement quote, or None.

    Handles escaped hyphens, en/em dashes, 'to' ranges, and rejects ranges
    whose lower bound is <=5 (e.g. '3-10 years', which does not require >5),
    optional/preferred wording, upper caps, and company-history prose.
    """
    txt = (text or "").replace(r"\-", "-")
    for m in REQ_YEARS_RE.finditer(txt):
        low = int(m.group(1))
        high = int(m.group(2)) if m.group(2) else low
        if low <= 5 or high > 25:
            continue
        start = max(
            txt.rfind(".", 0, m.start()),
            txt.rfind("\n", 0, m.start()),
            txt.rfind("。", 0, m.start()),
        )
        end = txt.find(".", m.end())
        if end == -1:
            end = len(txt)
        sentence = txt[start + 1:end + 1]
        if EXP_SKIP.search(sentence) or OPTIONAL_RE.search(sentence) or FIRM_CONTEXT_RE.search(sentence):
            continue
        return " ".join(m.group(0).split())[:300]
    return None


def experience_was_false_positive(job: dict) -> bool:
    """True if a deterministic exp reject does not rest on a mandatory >5y rule."""
    desc = job.get("description") or ""
    if experience_requirement(desc):
        return False
    detail = job.get("rejection_detail") or ""
    if "25 years" in detail or "20 years" in detail:
        return True
    return True


def cantonese_was_false_positive(job: dict) -> bool:
    detail = job.get("rejection_detail") or ""
    q = detail.split("—", 1)[-1].strip().strip('"')
    return bool(CANT_PREF.search(q) or OPTIONAL_RE.search(q) or re.search(
        r"putonghua\s+or\s+cantonese|cantonese\s+or\s+(english|mandarin|putonghua)|"
        r"english\s+or\s+cantonese|或|優先|优先|加分|更佳|非必需|不是必須|非必须",
        q,
        re.I,
    ))


def latest_map(conn: sqlite3.Connection) -> dict[str, dict]:
    out = {}
    for d in conn.execute(
        "select d.*, row_number() over(partition by job_id "
        "order by aggregated_at desc, id desc) rn from decisions d"
    ):
        row = dict(d)
        if row["rn"] == 1:
            out[row["job_id"]] = row
    return out


def insert_remediation_decision(
    conn: sqlite3.Connection,
    job: dict,
    version: str,
    outcome: str,
    rejection_reason: str | None,
    latest: dict[str, dict],
    now: str,
) -> None:
    old = latest.get(job["id"], {})
    agg_fit = "no" if outcome == "reject" else "maybe" if outcome == "uncertain" else "yes"
    conn.execute(
        """
        INSERT INTO decisions
          (job_id, prompt_version, model, outcome, aggregated_fit,
           aggregated_gics_code, aggregated_role_relevant, confidence,
           rejection_reason, num_passes, escalated, aggregated_at,
           violated_filters)
        VALUES (?, ?, 'deterministic-remediation', ?, ?, ?, ?, 0.0, ?, 1, 0, ?, NULL)
        ON CONFLICT(job_id, prompt_version) DO UPDATE SET
          outcome=excluded.outcome,
          aggregated_fit=excluded.aggregated_fit,
          rejection_reason=excluded.rejection_reason,
          aggregated_at=excluded.aggregated_at
        """,
        (
            job["id"],
            version,
            outcome,
            agg_fit,
            job.get("gics_code"),
            old.get("aggregated_role_relevant"),
            rejection_reason,
            now,
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=5)
    args = ap.parse_args()
    apply = args.apply and not args.dry_run
    config = load_config(args.config)
    validated = validate_config(config, no_ai=False)
    db_path = args.db_path or str(ROOT / config.get("database", {}).get("path", "data/jobs.db"))
    db_path = str(Path(db_path).resolve())
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.report or f"/root/job-search-backups/remediation-round2-{ts}.json"
    conn = setup_database(db_path)
    now = datetime.datetime.now().isoformat()
    try:
        latest = latest_map(conn)
        approved = [dict(x) for x in conn.execute("select * from jobs where status='approved'")]
        stale = [dict(x) for x in conn.execute(
            "select * from jobs where status='rejected' and "
            "rejection_detail like 'Remediation 2026-12-26: stale approved row%'"
        )]
        unnotified = [j for j in approved if not j.get("notified")]
        # Previously deterministic-rejected rows whose rule check was wrong.
        exp_fps = []
        cant_fps = []
        for row in conn.execute(
            "select * from jobs where status='rejected' and "
            "rejection_detail like 'Remediation 2026-12-26:%'"
        ):
            j = dict(row)
            d = latest.get(j["id"], {})
            if str(d.get("prompt_version") or "").startswith("multipass-v5"):
                continue  # already re-judged in a prior recovery pass
            detail = j.get("rejection_detail") or ""
            if ">5 years experience filter" in detail:
                if experience_was_false_positive(j):
                    exp_fps.append(j)
            elif "Cantonese requirement filter" in detail:
                if cantonese_was_false_positive(j):
                    cant_fps.append(j)

        rejects = []
        for j in approved:
            if str(latest.get(j["id"], {}).get("prompt_version") or "").startswith("multipass-v5"):
                continue  # already re-judged by the LLM; respect its judgment
            title = j.get("title") or ""
            desc = j.get("description") or ""
            reason = detail = None
            q = cantonese_requirement(desc)
            if q:
                reason, detail = "rule_violation", (
                    'Remediation round 2: Cantonese requirement filter — '
                    f'"{q}"'
                )
            else:
                q = experience_requirement(desc)
                if q:
                    reason, detail = "rule_violation", (
                        'Remediation round 2: >5 years experience filter — '
                        f'"{q}"'
                    )
                elif (
                    PRIMARY_SALES_RE.search(title)
                    and not SALES_ALLOW.search(title)
                ):
                    reason, detail = "rule_violation", (
                        "Remediation round 2: sales-role filter — title "
                        f'indicates a primary sales/client-acquisition role — "{title}".'
                    )
                elif ADMIN_RE.search(title):
                    reason, detail = "rule_violation", (
                        "Remediation round 2: excluded administrative role — "
                        f'title "{title}".'
                    )
                elif SENIOR_CONSULTANT_RE.search(title):
                    reason, detail = "rule_violation", (
                        "Remediation round 2: title matches excluded seniority "
                        f'term "Senior Consultant" — "{title}".'
                    )
            if reason:
                rejects.append((j, reason, detail))

        recovery_ids = {
            jid for jid in (
                set(RECOVERY_IDS) | {j["id"] for j in exp_fps} | {j["id"] for j in cant_fps}
            )
            if not str(latest.get(jid, {}).get("prompt_version") or "").startswith("multipass-v5")
        }
        print(
            f"stale->unknown={len(stale)} unnotified={len(unnotified)} "
            f"residual_rejects={len(rejects)} exp_fps={len(exp_fps)} "
            f"cant_fps={len(cant_fps)} recovery_llm={len(recovery_ids)}",
            flush=True,
        )
        print(
            "reject categories", collections.Counter(
                (d.split(":", 2)[1].split("—")[0].strip() if ":" in d else d[:30])
                for _j, _r, d in rejects
            ),
            flush=True,
        )
        report = {
            "started_at": ts,
            "apply": apply,
            "stale_to_unknown": len(stale),
            "unnotified_settled": len(unnotified),
            "residual_rejects": len(rejects),
            "reject_samples": [
                {"id": j["id"], "title": j.get("title"), "company": j.get("company"),
                 "detail": d[:200]}
                for j, _r, d in rejects[:60]
            ],
            "recovery_ids": sorted(recovery_ids),
            "exp_fps": len(exp_fps),
            "cant_fps": len(cant_fps),
        }
        if not apply:
            Path(report_path).write_text(json.dumps(report, indent=2))
            print("dry-run report", report_path)
            return 0

        # 1. Archive stale legacy uncertain approvals.
        for j in stale:
            conn.execute(
                "UPDATE jobs SET status='unknown', rejection_reason=NULL, "
                "rejection_detail='Remediation 2026-12-26: archived legacy "
                "uncertain approval to Needs review (not resent).', "
                "notified=1, notified_at=NULL, notification_pending=0 WHERE id=?",
                (j["id"],),
            )
            insert_remediation_decision(
                conn, j, "remediation-v1", "uncertain", None, latest, now
            )

        # Clear stale rejection fields on unknown rows.
        conn.execute(
            "UPDATE jobs SET rejection_reason=NULL, rejection_detail=NULL "
            "WHERE status='unknown' AND rejection_reason IS NOT NULL"
        )

        # 2. Settle unnotified approved rows without sending Telegram.
        for j in unnotified:
            conn.execute(
                "UPDATE jobs SET notified=1, notified_at=NULL, "
                "notification_pending=0 WHERE id=?",
                (j["id"],),
            )

        # 3. Residual deterministic rejects.
        for j, reason, detail in rejects:
            conn.execute(
                "UPDATE jobs SET status='rejected', rejection_reason=?, "
                "rejection_detail=? WHERE id=?",
                (reason, detail, j["id"]),
            )
            insert_remediation_decision(
                conn, j, "remediation-v2", "reject", reason, latest, now
            )
        conn.commit()

        # 4. Re-judge audited deterministic false positives + residual FPs.
        recovery_jobs = [
            dict(row)
            for row in conn.execute(
                f"select * from jobs where id in ({','.join('?' * len(recovery_ids))})",
                sorted(recovery_ids),
            )
        ]
        outcomes = {}
        if recovery_jobs:
            bs = max(1, args.batch_size)
            chunks = [recovery_jobs[i:i + bs] for i in range(0, len(recovery_jobs), bs)]

            def work(chunk):
                for attempt in range(3):
                    try:
                        decs = r.classify_llm_batch(config, validated, db_path, chunk)
                        return chunk, decs, None
                    except Exception as e:  # noqa: BLE001
                        if attempt == 2:
                            return chunk, None, f"{type(e).__name__}: {e}"
                        import time as _time
                        _time.sleep(1.5 * (attempt + 1))
                return chunk, None, "unreachable"

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [ex.submit(work, c) for c in chunks]
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    chunk, decs, err = fut.result()
                    done += 1
                    if err:
                        report.setdefault("recovery_errors", []).append(err)
                        for j in chunk:
                            outcomes[j["id"]] = "error"
                    else:
                        for j, dec in zip(chunk, decs, strict=False):
                            outcomes[j["id"]] = "no_decision" if dec is None else dec.outcome
                    if done % 5 == 0 or done == len(chunks):
                        print(f"[recovery llm] {done}/{len(chunks)} batches", flush=True)
            for jid, out in outcomes.items():
                if out == "notify":
                    conn.execute(
                        "UPDATE jobs SET status='approved', rejection_reason=NULL, "
                        "rejection_detail=NULL, notified=1, notified_at=NULL, "
                        "notification_pending=0 WHERE id=?",
                        (jid,),
                    )
                elif out in ("uncertain", "escalate"):
                    conn.execute(
                        "UPDATE jobs SET status='unknown', notified=1, "
                        "notified_at=NULL, notification_pending=0 WHERE id=?",
                        (jid,),
                    )
            conn.commit()
            report["recovery_outcomes"] = dict(collections.Counter(outcomes.values()))
        after = {
            row[0]: row[1]
            for row in conn.execute("select status, count(*) from jobs group by 1")
        }
        report["after"] = after
        Path(report_path).write_text(json.dumps(report, indent=2))
        print("after", after, "recovery", report.get("recovery_outcomes"),
              "report", report_path)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
