"""notify() routing contract.

The LLM's literal "UNKNOWN" parses to None (src/multi_pass.py), while
UNKNOWN_CODE is the integer 0 (src/gics.py). Nothing maps None -> 0, so in
practice an unclassifiable company arrives with gics_code=None and takes the
immediate Telegram path (the current contract). The integer-0 digest branch is
retained for the documented sentinel even though it is currently unreachable.

Routing:
- gics_code != UNKNOWN_CODE (including None) -> immediate notification bucket
- gics_code == UNKNOWN_CODE (0)              -> unknown/daily-digest bucket
"""
from src.gics import UNKNOWN_CODE
from src.pipeline import Pipeline


def _notify(jobs):
    pipe = Pipeline.__new__(Pipeline)  # bypass __init__
    pipe._db_path = ":memory:"
    pipe.dry_run = True  # split only; no DB writes or Telegram call
    return pipe.notify(jobs)


def test_none_code_goes_to_immediate_bucket():
    """An unclassified company (None) is still delivered immediately."""
    jobs = [{"url": "http://example.com/none", "gics_code": None, "company": "Mystery"}]

    matched, unknown = _notify(jobs)

    assert [j["company"] for j in matched] == ["Mystery"]
    assert unknown == []


def test_zero_sentinel_goes_to_unknown_bucket():
    """Integer 0 is the documented sentinel and maps to the digest bucket."""
    jobs = [
        {"url": "http://example.com/zero", "gics_code": UNKNOWN_CODE, "company": "Obscure"}
    ]

    matched, unknown = _notify(jobs)

    assert matched == []
    assert [j["company"] for j in unknown] == ["Obscure"]


def test_real_code_lands_in_notified_bucket():
    jobs = [{"url": "http://example.com/jpm", "gics_code": 40101010, "company": "JPM"}]

    matched, unknown = _notify(jobs)

    assert [j["company"] for j in matched] == ["JPM"]
    assert unknown == []


def test_mixed_buckets():
    jobs = [
        {"url": "http://example.com/real", "gics_code": 40203010, "company": "GS"},
        {"url": "http://example.com/none", "gics_code": None, "company": "Mystery"},
        {"url": "http://example.com/zero", "gics_code": UNKNOWN_CODE, "company": "Obscure"},
    ]

    matched, unknown = _notify(jobs)

    assert {j["company"] for j in matched} == {"GS", "Mystery"}
    assert [j["company"] for j in unknown] == ["Obscure"]
