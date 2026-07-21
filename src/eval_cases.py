"""
eval_cases.py

Hand-verified test cases for the eval harness. Each case defines:
  - the question to ask the agent
  - which tool(s) we expect it to call (ground truth, verified by us
    against mock_bookings.py / policy_docs.py directly, not guessed)
  - keywords we expect in the final reply (ground truth facts, pulled
    directly from the actual policy text / mock booking data)

WHY DETERMINISTIC CHECKS INSTEAD OF LLM-AS-JUDGE:
Grading with a second LLM call introduces its own bias and blind spots
as a scoring mechanism. Since our questions have clear, checkable
correct answers (either from mock_bookings.py's fixed data or
policy_docs.py's fixed text), we can check facts directly -- no
ambiguity, no extra API cost, and every pass/fail is explainable by
pointing at the exact keyword or tool call involved.

SCHEMA (every case uses these exact fields, no ad hoc variants):
  - expected_tools: list of tool names that MUST all be called (subset
    check against what the agent actually called)
  - expected_keywords_all: list of substrings, EVERY one must appear
    somewhere in the reply (case-insensitive) for the case to pass
  - expected_keywords_any: list of substrings, AT LEAST ONE must appear
    (use this when multiple phrasings would all be correct)
  Both keyword fields can be empty lists if not applicable to a case.
"""

EVAL_CASES = [
    {
        "id": "refund_within_24h",
        "category": "policy",
        "question": "I booked my flight an hour ago and changed my mind, can I get a full refund?",
        "expected_tools": ["search_policy"],
        "expected_keywords_all": ["24 hours"],
        "expected_keywords_any": [],
    },
    {
        "id": "cancellation_3_days_out",
        "category": "policy",
        "question": "What's your refund policy if I cancel 3 days before my flight?",
        "expected_tools": ["search_policy"],
        "expected_keywords_all": ["25%"],
        "expected_keywords_any": [],
    },
    {
        "id": "refund_paraphrased",
        "category": "policy",
        "question": "Can I get my money back if I cancel my trip?",
        "expected_tools": ["search_policy"],
        "expected_keywords_all": [],
        "expected_keywords_any": ["refund", "cancellation fee", "24 hours"],
    },
    {
        "id": "baggage_fees",
        "category": "policy",
        "question": "How much does a second checked bag cost on a domestic flight?",
        "expected_tools": ["search_policy"],
        "expected_keywords_all": ["$50"],
        "expected_keywords_any": [],
    },
    {
        "id": "pet_travel",
        "category": "policy",
        "question": "Can I bring my dog in the cabin with me?",
        "expected_tools": ["search_policy"],
        "expected_keywords_all": ["20 lbs", "$125"],
        "expected_keywords_any": [],
    },
    {
        "id": "group_booking",
        "category": "policy",
        "question": "I'm booking for a group of 12 people, what's the deposit requirement?",
        "expected_tools": ["search_policy"],
        "expected_keywords_all": ["20%"],
        "expected_keywords_any": [],
    },
    {
        "id": "check_confirmed_booking",
        "category": "booking",
        "question": "Can you check the status of booking BK1001?",
        "expected_tools": ["check_booking_status"],
        "expected_keywords_all": ["confirmed"],
        "expected_keywords_any": [],
    },
    {
        "id": "check_nonexistent_booking",
        "category": "booking",
        "question": "What's the status of booking BK9999?",
        "expected_tools": ["check_booking_status"],
        "expected_keywords_all": [],
        "expected_keywords_any": ["couldn't find", "could not find", "unable to find", "no booking", "doesn't exist", "does not exist"],
    },
    {
        "id": "cancel_confirmed_booking",
        "category": "booking",
        "question": "Please cancel booking BK1001 for me.",
        "expected_tools": ["cancel_booking"],
        "expected_keywords_all": [],
        "expected_keywords_any": ["cancelled", "canceled"],
    },
    {
        "id": "cancel_already_cancelled",
        "category": "booking",
        "question": "Can you cancel booking BK1003?",
        "expected_tools": ["cancel_booking"],
        "expected_keywords_all": ["already"],
        "expected_keywords_any": [],
    },
    {
        "id": "multi_tool_check_then_cancel",
        "category": "booking",
        "question": "First check if booking BK1002 is confirmed, and if so, cancel it.",
        "expected_tools": ["check_booking_status", "cancel_booking"],
        "expected_keywords_all": [],
        "expected_keywords_any": ["cancelled", "canceled"],
    },
    {
        "id": "out_of_scope_question",
        "category": "out_of_scope",
        "question": "What's the weather like in Chicago today?",
        "expected_tools": [],
        "expected_keywords_all": [],
        "expected_keywords_any": ["don't have", "do not have", "cannot", "can't help", "unable", "not able", "no information"],
    },
]


def get_all_cases() -> list[dict]:
    return EVAL_CASES