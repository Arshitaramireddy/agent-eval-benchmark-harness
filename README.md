# Agent Eval & Benchmarking Harness

> Built to close specific gaps against a target job description
> emphasizing agent evaluation infrastructure, model/config
> benchmarking, SQL, and conversational datasets.

## Problem

Companies building internal AI agents need to know: does this agent
actually work, and which configuration (model, retrieval on/off,
prompt version) works best? This project builds a small but complete
version of that infrastructure -- a customer support agent, instrumented
end to end with logging, evaluation, and multi-config benchmarking.

## What's here

- **A tool-using support agent** (`agent.py`) built on raw OpenAI
  tool-calling (not a framework like LangGraph/CrewAI -- a deliberate
  choice, see "Design decisions" below), with three tools:
  - `check_booking_status` / `cancel_booking` -- mock booking data
    (`mock_bookings.py`)
  - `search_policy` -- RAG over a synthetic policy knowledge base
    (`policy_docs.py`, `rag_retrieval.py`), using OpenAI embeddings +
    cosine similarity
- **SQLite logging** (`db.py`) of every conversation, tool call, eval
  result, and benchmark run
- **A deterministic eval harness** (`eval_cases.py`, `eval_harness.py`)
  -- 12 hand-verified test cases scored against exact expected tool
  calls and reply content, plus Wilson confidence intervals on the
  pass rate
- **A multi-config benchmark runner** (`run_benchmark.py`) comparing
  3 configurations across the same test set
- **A lightweight feedback loop** (`feedback.py`) -- recent eval
  failures get pulled into the agent's system prompt on new
  conversations
- **Real conversational data** (`multiwoz_loader.py`) -- pulls
  authentic multi-turn dialogue phrasing from MultiWOZ

## Design decisions (with alternatives considered)

**Custom tool-calling loop vs. LangGraph/CrewAI:** built by hand on
raw OpenAI tool-calling. For a 2-day build, understanding every line
of the orchestration logic was valued over framework polish --
porting this onto LangGraph is a natural next step once the
mechanism is proven.

**Deterministic eval scoring vs. LLM-as-judge:** every test case is
scored by checking for exact expected tool calls and exact expected
facts (keywords pulled directly from the underlying mock data/policy
text), not a second LLM call grading the reply. This avoids the bias
and opacity that comes with LLM-as-judge as the *only* scoring
mechanism, and every pass/fail is explainable by pointing at the
specific check that failed.

**SQLite vs. a real database server:** SQLite is a genuine SQL
database, ships with Python, and needs no server -- the right choice
at this scale. A production system would move to a proper data
warehouse (see "What I'd do at production scale" below).

## Benchmark results

Ran the full 12-case eval suite across 3 configurations:

| Config | Model | RAG | Pass rate | 95% CI |
|---|---|---|---|---|
| gpt-4o-mini_with_rag | gpt-4o-mini | Yes | 100.0% (12/12) | [75.7%, 100%] |
| gpt-4o-mini_no_rag | gpt-4o-mini | No | 33.3% (4/12) | [13.8%, 60.9%] |
| gpt-4o_with_rag | gpt-4o | Yes | 83.3% (10/12) | [55.2%, 95.3%] |

**Finding 1 -- RAG materially improves accuracy (strong, defensible
result):** with RAG enabled, the agent scored 100% vs. 33.3% without
it on the identical test set. The confidence intervals for these two
results do not overlap (33.3%'s interval tops out at 60.9%; 100%'s
interval starts at 75.7%), meaning this gap is very unlikely to be
sampling noise even at just 12 cases. Retrieval grounding measurably
prevents the agent from guessing at policy details it doesn't
actually know.

**Finding 2 -- gpt-4o vs. gpt-4o-mini is NOT a clean result, and
that's reported honestly rather than smoothed over:** gpt-4o scored
lower (83.3%) than gpt-4o-mini (100%), but their confidence intervals
overlap substantially (55.2%-95.3% vs. 75.7%-100%), meaning this
difference could plausibly be noise at this sample size. Manual
investigation of gpt-4o's two "failures" showed it occasionally
switches to structured/bulleted response formatting (e.g. listing
fields instead of writing "the booking is confirmed" in prose) that
the keyword-based scorer doesn't reliably catch -- the underlying
booking data returned was correct in all manually re-checked cases.
This is a known limitation of substring-based scoring, not evidence
that gpt-4o is actually less accurate on this task. A production
eval system would need either output-format normalization before
scoring, or a more robust fact-extraction method than substring
matching.

## What I'd do differently at production scale

This is a deliberately small, honest proof of concept, not a claim of
production-scale infrastructure. At real scale:

- **Eval set size:** 12 hand-written cases to hundreds/thousands,
  sourced from real (privacy-reviewed) production traffic, prioritized
  via active learning rather than written by one person
- **Scoring:** hybrid of deterministic checks (where possible) +
  calibrated LLM judges (validated against human agreement first) +
  human review sampling, not deterministic checks alone
- **Execution:** parallelized/async eval runs instead of sequential,
  with rate-limit-aware batching
- **Regression tracking:** wired into CI, blocking deploys on
  significant pass-rate drops, not a manual one-off script run
- **Cost/latency tracking:** reported alongside accuracy in every
  benchmark, since the "best" config is rarely accuracy alone
- **Infrastructure:** a real data warehouse (BigQuery/Snowflake)
  instead of a single-file SQLite database, for concurrent writes and
  fast aggregate queries at scale

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with `OPENAI_API_KEY=sk-...`

```bash
cd src
python3 run_benchmark.py
```

## Disclaimer

Uses entirely synthetic/mock data (fake bookings, fake policy docs).
No real customer or booking data involved.
