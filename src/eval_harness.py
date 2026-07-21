"""
eval_harness.py

Scores the agent against the hand-verified test cases in eval_cases.py,
and benchmarks multiple configurations (different models, with/without
RAG) against each other -- this is the direct answer to the JD's
"internal tooling for evaluating AI quality" and "benchmark models,
vendors, and system configurations" requirements.

DESIGN: the scoring logic (score_case) is pure Python, taking already-
computed agent output as input. This means it can be fully tested with
fake/synthetic agent responses (see self-test below), completely
independent of any real API call -- same separation of concerns used
in rag_retrieval.py (rank_by_similarity tested separately from
embed_text).
"""

import math

from eval_cases import get_all_cases


def wilson_confidence_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """
    Wilson score interval for a pass-rate proportion -- standard way to
    express uncertainty around a percentage, and more reliable than the
    naive normal approximation for small samples or rates near 0%/100%.
    z=1.96 -> 95% confidence interval.

    WHY THIS MATTERS AT OUR SCALE: with only 12 eval cases, a bare pass
    rate like "83%" is honestly imprecise -- the true rate could
    plausibly be anywhere from ~55% to ~95%. Reporting the interval
    alongside the point estimate is what keeps a small eval set from
    overclaiming precision it doesn't have.
    """
    if total == 0:
        return (0.0, 0.0)
    p_hat = passed / total
    denominator = 1 + z**2 / total
    center = (p_hat + z**2 / (2 * total)) / denominator
    margin = (z * math.sqrt((p_hat * (1 - p_hat) / total) + (z**2 / (4 * total**2)))) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def score_case(case: dict, actual_reply: str, actual_tool_calls: list[dict]) -> dict:
    """
    Score a single eval case against what the agent actually did.

    Returns a dict with the overall pass/fail plus a breakdown of WHY,
    so failures are always explainable, not just a bare number.
    """
    actual_tool_names = [call["name"] for call in actual_tool_calls]
    reply_lower = actual_reply.lower()

    # Tool check: every expected tool must have been called at least once.
    # (Order isn't checked -- for multi_tool_check_then_cancel, the model
    # could reasonably call them in a different order and still be correct.)
    tools_ok = all(tool in actual_tool_names for tool in case["expected_tools"])
    missing_tools = [t for t in case["expected_tools"] if t not in actual_tool_names]

    # Keyword checks
    keywords_all = case.get("expected_keywords_all", [])
    keywords_any = case.get("expected_keywords_any", [])

    missing_all_keywords = [kw for kw in keywords_all if kw.lower() not in reply_lower]
    all_keywords_ok = len(missing_all_keywords) == 0

    any_keyword_ok = True
    if keywords_any:
        any_keyword_ok = any(kw.lower() in reply_lower for kw in keywords_any)

    passed = tools_ok and all_keywords_ok and any_keyword_ok

    failure_reasons = []
    if missing_tools:
        failure_reasons.append(f"missing expected tool call(s): {missing_tools}")
    if missing_all_keywords:
        failure_reasons.append(f"missing required keyword(s): {missing_all_keywords}")
    if keywords_any and not any_keyword_ok:
        failure_reasons.append(f"none of the acceptable phrasings found: {keywords_any}")

    return {
        "case_id": case["id"],
        "category": case["category"],
        "passed": passed,
        "failure_reasons": failure_reasons,
        "actual_tools_called": actual_tool_names,
    }


def summarize_results(results: list[dict]) -> dict:
    """
    Aggregate a list of per-case score dicts into overall pass rate and
    a per-category breakdown -- this is the "benchmark table" data.
    """
    total = len(results)
    passed = sum(1 for r in results if r["passed"])

    by_category = {}
    for r in results:
        cat = r["category"]
        by_category.setdefault(cat, {"total": 0, "passed": 0})
        by_category[cat]["total"] += 1
        if r["passed"]:
            by_category[cat]["passed"] += 1

    ci_low, ci_high = wilson_confidence_interval(passed, total)

    return {
        "total_cases": total,
        "passed": passed,
        "pass_rate": passed / total if total > 0 else 0.0,
        "pass_rate_95_ci": (ci_low, ci_high),
        "by_category": by_category,
        "failures": [r for r in results if not r["passed"]],
    }


def run_eval_suite(model: str, include_rag: bool, config_label: str) -> dict:
    """
    Run every eval case against the REAL agent, using a specific model
    and RAG on/off configuration. Requires a real OpenAI API key --
    this is the part that can't be tested from a sandbox without
    network access. Returns the aggregated summary from
    summarize_results().
    """
    # Imported here (not at module top) so this file's pure scoring
    # logic can be tested even in environments without the `openai`
    # package installed (see self-test below).
    from agent import run_agent

    cases = get_all_cases()
    results = []

    for case in cases:
        result = run_agent(
            case["question"],
            model=model,
            config_label=config_label,
            include_rag=include_rag,
        )
        score = score_case(case, result["reply"], result["tool_calls"])
        results.append(score)

        from db import log_eval_case_result
        log_eval_case_result(
            config_label=config_label,
            case_id=case["id"],
            category=case["category"],
            passed=score["passed"],
            failure_reasons=score["failure_reasons"],
        )

        status = "PASS" if score["passed"] else "FAIL"
        print(f"  [{status}] {case['id']}")
        if not score["passed"]:
            print(f"         reasons: {score['failure_reasons']}")

    return summarize_results(results)


# ---------------------------------------------------------------------------
# Self-test -- pure scoring logic, no API calls, using fake agent outputs
# ---------------------------------------------------------------------------
def _run_self_test():
    case = {
        "id": "test_case",
        "category": "policy",
        "expected_tools": ["search_policy"],
        "expected_keywords_all": ["25%"],
        "expected_keywords_any": [],
    }

    # Should PASS: tool called, keyword present
    result = score_case(case, "You will incur a 25% cancellation fee.", [{"name": "search_policy"}])
    assert result["passed"] is True, "FAILED: should have passed"

    # Should FAIL: tool NOT called
    result = score_case(case, "You will incur a 25% cancellation fee.", [])
    assert result["passed"] is False, "FAILED: should have failed (missing tool call)"
    assert "search_policy" in str(result["failure_reasons"])

    # Should FAIL: keyword missing
    result = score_case(case, "There may be a fee.", [{"name": "search_policy"}])
    assert result["passed"] is False, "FAILED: should have failed (missing keyword)"

    # expected_keywords_any: passes if ANY listed phrase is present
    any_case = {
        "id": "any_test",
        "category": "out_of_scope",
        "expected_tools": [],
        "expected_keywords_all": [],
        "expected_keywords_any": ["cannot help", "don't have"],
    }
    result = score_case(any_case, "I don't have information on that topic.", [])
    assert result["passed"] is True, "FAILED: expected_keywords_any should pass on a matching phrase"

    result = score_case(any_case, "The sky is blue today.", [])
    assert result["passed"] is False, "FAILED: expected_keywords_any should fail with no match"

    # summarize_results aggregation
    fake_results = [
        {"case_id": "a", "category": "policy", "passed": True, "failure_reasons": [], "actual_tools_called": []},
        {"case_id": "b", "category": "policy", "passed": False, "failure_reasons": ["x"], "actual_tools_called": []},
        {"case_id": "c", "category": "booking", "passed": True, "failure_reasons": [], "actual_tools_called": []},
    ]
    summary = summarize_results(fake_results)
    assert summary["total_cases"] == 3
    assert summary["passed"] == 2
    assert abs(summary["pass_rate"] - (2 / 3)) < 1e-9
    assert summary["by_category"]["policy"]["total"] == 2
    assert summary["by_category"]["policy"]["passed"] == 1
    assert len(summary["failures"]) == 1

    # Confidence interval sanity checks
    ci_low, ci_high = summary["pass_rate_95_ci"]
    assert 0.0 <= ci_low <= summary["pass_rate"] <= ci_high <= 1.0, (
        "FAILED: confidence interval should bracket the point estimate"
    )
    # A larger sample at the same rate should give a TIGHTER interval
    small_low, small_high = wilson_confidence_interval(10, 12)
    large_low, large_high = wilson_confidence_interval(166, 200)  # same ~83% rate, more data
    assert (large_high - large_low) < (small_high - small_low), (
        "FAILED: more data at the same rate should narrow the confidence interval"
    )

    print("Self-test PASSED (scoring, aggregation, and confidence interval logic verified).")


if __name__ == "__main__":
    _run_self_test()