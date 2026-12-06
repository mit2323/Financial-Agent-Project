import time
import functools
from agents.llm_provider import reset_fallback_flag, fallback_was_used

# Logical groupings for the timing summary — maps display name to the
# actual node names that make it up. Keeping this here (not hardcoded
# into graph.py's node list) so the CLI and Streamlit summary views can
# both import the same grouping.
TIMING_GROUPS = {
    "Data Gathering": ["financials_agent", "news_agent"],
    "Risk Analysis": ["risk_agent", "catalysts_agent"],
    "Bull vs Bear Debate": [
        "bull_opening", "bear_opening", "bull_rebuttal", "bear_rebuttal", "investment_committee",
    ],
    "Confidence Scoring": ["confidence_node"],
    "Report Writing": ["report_writer"],
}


def timed(node_name: str):
    """
    Wraps a graph node function to measure its wall-clock execution time
    and merge it into state["node_timings"][node_name]. Applied at node
    registration time in graph.py rather than inside each agent file, so
    no agent module needs to know timing exists.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(state):
            reset_fallback_flag()
            start = time.perf_counter()
            result = func(state) or {}
            elapsed = time.perf_counter() - start
            print(f"[Timing] {node_name}: {elapsed:.2f}s")
            output = {**result, "node_timings": {node_name: elapsed}}
            # Reset+read both happen synchronously in this same call, in
            # this same worker thread, around exactly this node's own
            # LLM call(s) — see llm_provider.py's _local docstring for why
            # that's safe despite thread reuse across the run.
            if fallback_was_used():
                output["used_fallback_nodes"] = {node_name: True}
            return output
        return wrapper
    return decorator


def format_timing_summary(node_timings: dict) -> str:
    """
    Groups raw per-node timings into logical stages for display. Reports
    both the sum of per-node time and a reminder that parallel branches
    overlap in wall-clock time, so the sum will usually exceed the
    actual run duration — the two numbers measure different things.
    """
    if not node_timings:
        return "(no timing data collected)"

    lines = []
    total = 0.0
    for group_name, node_names in TIMING_GROUPS.items():
        group_nodes = {n: node_timings[n] for n in node_names if n in node_timings}
        if not group_nodes:
            continue
        group_total = sum(group_nodes.values())
        total += group_total
        detail = ", ".join(f"{n}: {t:.2f}s" for n, t in group_nodes.items())
        lines.append(f"- {group_name}: {group_total:.2f}s ({detail})")

    lines.append(f"- Sum of all steps: {total:.2f}s")
    lines.append("  (steps in the debate/risk/confidence branch run in parallel, so actual "
                 "wall-clock time is usually less than this sum)")
    return "\n".join(lines)
