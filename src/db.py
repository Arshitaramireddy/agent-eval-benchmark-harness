"""
db.py

SQLite logging for the support agent: every conversation turn and every
tool call gets recorded here. This is the real SQL component of the
project, and it's also the data source the eval harness (Day 2) will
read from to score and benchmark the agent.

WHY SQLITE, NOT A REAL DATABASE SERVER:
SQLite is a genuine SQL database (not a toy) that lives in a single
file, needs no server process, and ships built into Python's standard
library (the `sqlite3` module, no pip install needed). For a project
at this scale, a Postgres/MySQL server would add setup overhead with
no real benefit — the honest-scoping standard from Project 1 applies
here too.

SCHEMA DESIGN:
Two tables, matching the two things we actually need to query later:
  - conversations: one row per full conversation turn (user message +
    agent's final reply + which model/config was used)
  - tool_calls: one row per individual tool call made during that turn,
    linked back to its conversation via a foreign key

Keeping these separate (rather than cramming tool call details into the
conversations table as one big blob) is what makes it possible to write
real SQL queries later like "which tool gets called most often" or
"what's the average number of tool calls per conversation" — exactly
the kind of query the JD's benchmarking requirement is asking for.
"""

import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "agent_eval.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    model TEXT NOT NULL,
    config_label TEXT,
    user_message TEXT NOT NULL,
    agent_reply TEXT NOT NULL,
    num_tool_calls INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    arguments TEXT NOT NULL,
    result TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    model TEXT NOT NULL,
    config_label TEXT NOT NULL,
    include_rag INTEGER NOT NULL,
    total_cases INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    pass_rate REAL NOT NULL,
    ci_low REAL NOT NULL,
    ci_high REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_case_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    config_label TEXT NOT NULL,
    case_id TEXT NOT NULL,
    category TEXT NOT NULL,
    passed INTEGER NOT NULL,
    failure_reasons TEXT NOT NULL
);
"""


def get_connection() -> sqlite3.Connection:
    """
    Open a connection to the SQLite database file, creating the schema
    if it doesn't exist yet. Safe to call repeatedly — CREATE TABLE IF
    NOT EXISTS means this never wipes existing data.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    return conn


def log_conversation(
    user_message: str,
    agent_reply: str,
    tool_calls: list[dict],
    model: str,
    config_label: str = "default",
) -> int:
    """
    Save one full conversation turn (user message + agent's reply) plus
    every tool call made along the way. Returns the new conversation's
    id, in case calling code wants to reference it later (e.g. to attach
    a hand-scored eval label to this specific row).
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO conversations (timestamp, model, config_label, user_message, agent_reply, num_tool_calls)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            model,
            config_label,
            user_message,
            agent_reply,
            len(tool_calls),
        ),
    )
    conversation_id = cursor.lastrowid

    for call in tool_calls:
        cursor.execute(
            """
            INSERT INTO tool_calls (conversation_id, tool_name, arguments, result)
            VALUES (?, ?, ?, ?)
            """,
            (
                conversation_id,
                call["name"],
                json.dumps(call["arguments"]),
                json.dumps(call["result"]),
            ),
        )

    conn.commit()
    conn.close()
    return conversation_id


def log_eval_case_result(config_label: str, case_id: str, category: str, passed: bool, failure_reasons: list[str]) -> None:
    """Save one individual eval case's result -- the granular data the feedback loop reads from."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO eval_case_results (timestamp, config_label, case_id, category, passed, failure_reasons)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            config_label,
            case_id,
            category,
            1 if passed else 0,
            json.dumps(failure_reasons),
        ),
    )
    conn.commit()
    conn.close()


def get_recent_failures(limit: int = 5) -> list[dict]:
    """
    Return the most recent FAILED eval case results, most recent first.
    This is what the feedback loop reads to build a "known issues"
    summary for the agent's system prompt.
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM eval_case_results WHERE passed = 0 ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def log_eval_run(model: str, config_label: str, include_rag: bool, summary: dict) -> int:
    """
    Save one full benchmark run's aggregate results (from
    eval_harness.summarize_results) as a single row, so multiple runs
    across different configs can later be compared with a real SQL
    query, not just held in memory.
    """
    conn = get_connection()
    cursor = conn.cursor()
    ci_low, ci_high = summary["pass_rate_95_ci"]
    cursor.execute(
        """
        INSERT INTO eval_runs (timestamp, model, config_label, include_rag, total_cases, passed, pass_rate, ci_low, ci_high)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            model,
            config_label,
            1 if include_rag else 0,
            summary["total_cases"],
            summary["passed"],
            summary["pass_rate"],
            ci_low,
            ci_high,
        ),
    )
    run_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return run_id


def get_all_eval_runs() -> list[dict]:
    """
    Return every logged benchmark run, most recent first -- a real SQL
    query against accumulated results, exactly the kind of thing a
    "benchmark models/configs" tool needs to answer questions like
    "how has this config's pass rate trended over time."
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM eval_runs ORDER BY id DESC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_all_conversations() -> list[dict]:
    """Return every logged conversation as a list of dicts, most recent first."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row  # lets us access columns by name, not just index
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM conversations ORDER BY id DESC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_tool_calls_for_conversation(conversation_id: int) -> list[dict]:
    """Return every tool call linked to a specific conversation id."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM tool_calls WHERE conversation_id = ?", (conversation_id,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


# ---------------------------------------------------------------------------
# Self-test — uses a temporary, isolated database file, not the real one
# ---------------------------------------------------------------------------
def _run_self_test():
    import tempfile
    import os as _os

    global DB_PATH
    original_path = DB_PATH
    # Redirect to a temp file so this test never touches real logged data
    temp_dir = tempfile.mkdtemp()
    DB_PATH = Path(temp_dir) / "test.db"

    try:
        conv_id = log_conversation(
            user_message="What's your refund policy?",
            agent_reply="You get a full refund within 24 hours of booking.",
            tool_calls=[
                {
                    "name": "search_policy",
                    "arguments": {"query": "refund policy"},
                    "result": {"id": "refund_policy", "similarity": 0.55},
                }
            ],
            model="gpt-4o-mini",
            config_label="test_run",
        )
        assert conv_id is not None and conv_id > 0, "FAILED: conversation_id should be a positive integer"

        conversations = get_all_conversations()
        assert len(conversations) == 1, f"FAILED: expected 1 conversation, got {len(conversations)}"
        assert conversations[0]["user_message"] == "What's your refund policy?"
        assert conversations[0]["num_tool_calls"] == 1

        tool_calls = get_tool_calls_for_conversation(conv_id)
        assert len(tool_calls) == 1, f"FAILED: expected 1 tool call, got {len(tool_calls)}"
        assert tool_calls[0]["tool_name"] == "search_policy"
        # Confirm the JSON round-trips correctly
        assert json.loads(tool_calls[0]["arguments"])["query"] == "refund policy"

        print("Self-test PASSED (conversation + tool call logging and retrieval verified).")
    finally:
        DB_PATH = original_path  # restore, regardless of test outcome


if __name__ == "__main__":
    _run_self_test()