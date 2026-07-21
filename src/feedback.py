"""
feedback.py

A lightweight feedback loop: reads recently FAILED eval cases from the
database and formats them into a short "known issues" summary that
gets injected into the agent's system prompt on subsequent runs.

WHAT THIS IS, HONESTLY:
This is NOT persistent learning, fine-tuning, or a real RL-style
feedback system -- the agent's underlying weights never change, and
this summary is regenerated fresh each time from whatever's currently
in the database, not accumulated into any kind of trained state.

What it DOES do: gives the agent explicit, current context about
what's recently gone wrong, so it can consciously try to avoid the
same mistake -- e.g. "you recently failed to call cancel_booking when
asked to cancel a booking after checking its status; make sure you
follow through on the full request." This is a real, working,
explainable mechanism, just a simple one -- the honest v1 of a feedback
system, with the more sophisticated version named as a next step
rather than faked.
"""

from db import get_recent_failures

MAX_FAILURES_IN_SUMMARY = 3


def build_failure_summary(limit: int = MAX_FAILURES_IN_SUMMARY) -> str:
    """
    Build a short text summary of recent eval failures, formatted to be
    injected into the system prompt. Returns an empty string if there
    are no recent failures to report (so the prompt isn't cluttered
    with a "no known issues" note every time).
    """
    failures = get_recent_failures(limit=limit)
    if not failures:
        return ""

    lines = ["Recent known issues to watch out for (from eval failures):"]
    for f in failures:
        import json
        reasons = json.loads(f["failure_reasons"])
        reason_text = "; ".join(reasons) if reasons else "unspecified issue"
        lines.append(f"- On a similar past question ({f['category']} category): {reason_text}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test -- uses a temporary, isolated database, not real logged data
# ---------------------------------------------------------------------------
def _run_self_test():
    import tempfile
    from pathlib import Path
    import db as db_module

    original_path = db_module.DB_PATH
    db_module.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"

    try:
        # No failures yet -> should return empty string
        summary = build_failure_summary()
        assert summary == "", "FAILED: should be empty with no logged failures"

        db_module.log_eval_case_result(
            "test_config", "multi_tool_check_then_cancel", "booking", False,
            ["missing expected tool call(s): ['cancel_booking']"]
        )
        summary = build_failure_summary()
        assert "cancel_booking" in summary, "FAILED: summary should mention the missing tool"
        assert "booking category" in summary, "FAILED: summary should mention the category"

        # A passing case should NOT show up in the failure summary
        db_module.log_eval_case_result("test_config", "some_passing_case", "policy", True, [])
        summary = build_failure_summary()
        assert "some_passing_case" not in summary, "FAILED: passed cases should not appear in failure summary"

        print("Self-test PASSED (failure summary building verified).")
    finally:
        db_module.DB_PATH = original_path


if __name__ == "__main__":
    _run_self_test()