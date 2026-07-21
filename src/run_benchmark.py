"""
run_benchmark.py

The actual benchmark: runs the full eval suite across multiple agent
configurations (different models, RAG on/off) and produces a real
comparison table -- this is the concrete deliverable answering the JD's
"benchmark models, vendors, and system configurations to inform
product decisions."

Requires a real OpenAI API key and makes real (small-cost) API calls --
this cannot be run from a sandbox without network access. Run this
directly on your machine:

    python3 run_benchmark.py

CONFIGS BEING COMPARED (edit this list to add/remove configurations):
  1. gpt-4o-mini WITH RAG   -- the agent as designed
  2. gpt-4o-mini WITHOUT RAG -- baseline: does removing retrieval hurt
     policy-question accuracy? (this is the RAG ablation comparison)
  3. gpt-4o WITH RAG        -- does a stronger, pricier model actually
     do better on THIS task, or is gpt-4o-mini already sufficient?
     (a real "is the expensive model worth it" question, exactly the
     kind of decision this JD's "benchmark models to inform product
     decisions" line is about)
"""

from eval_harness import run_eval_suite
from db import log_eval_run, get_all_eval_runs

CONFIGS = [
    {"model": "gpt-4o-mini", "include_rag": True, "config_label": "gpt-4o-mini_with_rag"},
    {"model": "gpt-4o-mini", "include_rag": False, "config_label": "gpt-4o-mini_no_rag"},
    {"model": "gpt-4o", "include_rag": True, "config_label": "gpt-4o_with_rag"},
]


def run_all_configs():
    for config in CONFIGS:
        print(f"\n{'=' * 60}")
        print(f"Running: {config['config_label']}")
        print(f"{'=' * 60}")

        summary = run_eval_suite(
            model=config["model"],
            include_rag=config["include_rag"],
            config_label=config["config_label"],
        )

        log_eval_run(
            model=config["model"],
            config_label=config["config_label"],
            include_rag=config["include_rag"],
            summary=summary,
        )

        ci_low, ci_high = summary["pass_rate_95_ci"]
        print(f"\nResult: {summary['passed']}/{summary['total_cases']} passed "
              f"({summary['pass_rate']:.1%}, 95% CI: [{ci_low:.1%}, {ci_high:.1%}])")


def print_comparison_table():
    """
    Pull every logged run back out via a real SQL query and print a
    comparison table -- this is the actual "benchmark table" artifact.
    """
    runs = get_all_eval_runs()
    print(f"\n{'=' * 70}")
    print("BENCHMARK COMPARISON TABLE")
    print(f"{'=' * 70}")
    print(f"{'Config':<28} {'Model':<14} {'RAG':<5} {'Pass Rate':<12} {'95% CI'}")
    print("-" * 70)
    for run in runs:
        rag_label = "Yes" if run["include_rag"] else "No"
        ci = f"[{run['ci_low']:.1%}, {run['ci_high']:.1%}]"
        print(f"{run['config_label']:<28} {run['model']:<14} {rag_label:<5} "
              f"{run['pass_rate']:.1%} ({run['passed']}/{run['total_cases']})  {ci}")


if __name__ == "__main__":
    run_all_configs()
    print_comparison_table()