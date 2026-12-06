import os
import sys
from datetime import date

# Force UTF-8 stdout so LLM output containing characters outside Windows'
# default console codepage (cp1252) — smart quotes, non-breaking hyphens,
# em dashes, etc. — prints instead of crashing with UnicodeEncodeError.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langgraph.graph import StateGraph, END
from state import ResearchState
from agents.financials_agent import financials_agent
from agents.news_agent import news_agent
from agents.risk_agent import risk_agent
from agents.catalysts_agent import catalysts_agent
from agents.report_writer import report_writer
from agents.confidence_node import confidence_node
from agents.debate_agents import (
    bull_opening_node,
    bear_opening_node,
    bull_rebuttal_node,
    bear_rebuttal_node,
    investment_committee_node,
)
from agents.timing import timed, format_timing_summary

# Anchored to this file's own location, not the process's current working
# directory — a relative "reports" path resolves differently depending on
# where the process was launched from (verified live: the Streamlit launch
# config starts app.py from the parent folder, so a relative path there
# silently pointed at a completely different, near-empty directory than
# the one the CLI actually writes to).
REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")


def human_approval_gate(state: ResearchState) -> dict:
    """
    Shows the draft report to the user and asks for an explicit y/n
    approval before anything gets saved as a final deliverable. This is
    the one point in the pipeline where a human, not an LLM, makes the
    call — a bad report should never silently become a saved file.
    """
    print("\n" + "=" * 60)
    print("DRAFT REPORT — REVIEW BEFORE SAVING")
    print("=" * 60)
    print(state["draft_report"])
    print("=" * 60)

    answer = input("\nApprove this report for saving? (y/n): ").strip().lower()
    approved = answer in ("y", "yes")

    notes = ""
    if not approved:
        notes = input("Optional note on why it was rejected: ").strip()

    return {"human_approved": approved, "approval_notes": notes}


def _route_after_approval(state: ResearchState) -> str:
    """Conditional edge: approved reports get saved, rejected ones don't."""
    return "save_report" if state.get("human_approved") else "reject_report"


def save_report(state: ResearchState) -> dict:
    """Save without overwriting a previous report, including concurrent saves."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    stem = f"{state['ticker']}_{date.today().isoformat()}"
    suffix = 0
    while True:
        filename = os.path.join(REPORTS_DIR, f"{stem}{'_' + str(suffix) if suffix else ''}.md")
        try:
            with open(filename, "x", encoding="utf-8") as f:
                f.write(state["draft_report"])
            break
        except FileExistsError:
            suffix += 1
    print(f"\n[Human Approval Gate] Approved — report saved to {filename}")
    return {"saved_report_path": filename}


def reject_report(state: ResearchState) -> dict:
    """Rejected reports are not saved; the rejection reason is just logged."""
    note = state.get("approval_notes") or "(no note provided)"
    print(f"\n[Human Approval Gate] Rejected — not saved. Note: {note}")
    return {}


def _route_after_report(state: ResearchState) -> str:
    """
    Skip the approval gate entirely for an invalid ticker — there's
    nothing meaningful to approve or save, just an error message.
    """
    return "human_approval_gate" if state.get("ticker_valid", False) else "end"


def _add_parallel_nodes(graph: StateGraph):
    """
    Shared node/edge wiring used by both build_graph() and
    build_research_graph(). Fan-out from news_agent into four
    independent branches — risk_agent, catalysts_agent, confidence_node,
    and the bull/bear debate — which all run concurrently since none of
    them depend on each other's output; report_writer is the fan-in point
    that waits for all four. Within the debate itself, both opening
    statements run in parallel (neither sees the other yet), and both
    rebuttals run in parallel (each only needs the two openings, not the
    other rebuttal).
    """
    graph.add_node("financials_agent", timed("financials_agent")(financials_agent))
    graph.add_node("news_agent", timed("news_agent")(news_agent))
    graph.add_node("risk_agent", timed("risk_agent")(risk_agent))
    graph.add_node("catalysts_agent", timed("catalysts_agent")(catalysts_agent))
    graph.add_node("confidence_node", timed("confidence_node")(confidence_node))
    graph.add_node("bull_opening", timed("bull_opening")(bull_opening_node))
    graph.add_node("bear_opening", timed("bear_opening")(bear_opening_node))
    graph.add_node("bull_rebuttal", timed("bull_rebuttal")(bull_rebuttal_node))
    graph.add_node("bear_rebuttal", timed("bear_rebuttal")(bear_rebuttal_node))
    graph.add_node("investment_committee", timed("investment_committee")(investment_committee_node))

    # defer=True: report_writer's predecessors (risk_agent, catalysts_agent,
    # confidence_node, investment_committee) complete at different graph
    # depths — risk_agent/catalysts_agent/confidence_node are 1 hop from
    # news_agent, but
    # investment_committee is ~4 hops deep through the debate chain. That
    # depth mismatch is what let report_writer fire early (as soon as the
    # two shallow branches landed) with debate_transcript/
    # committee_conclusion still unset — the missing "Bull vs Bear
    # Debate"/"Conclusion" sections bug. `defer=True` tells LangGraph to
    # hold this node back until every other pending node in the run has
    # actually finished, regardless of branch depth.
    graph.add_node("report_writer", timed("report_writer")(report_writer), defer=True)

    graph.set_entry_point("financials_agent")
    graph.add_conditional_edges(
        "financials_agent",
        lambda state: "news_agent" if state.get("ticker_valid", False) else "report_writer",
        {"news_agent": "news_agent", "report_writer": "report_writer"},
    )

    # Fan-out: four independent branches off news_agent.
    graph.add_edge("news_agent", "risk_agent")
    graph.add_edge("news_agent", "catalysts_agent")
    graph.add_edge("news_agent", "confidence_node")
    graph.add_edge("news_agent", "bull_opening")
    graph.add_edge("news_agent", "bear_opening")

    # Debate fan-out/fan-in: both openings feed both rebuttals.
    graph.add_edge("bull_opening", "bull_rebuttal")
    graph.add_edge("bear_opening", "bull_rebuttal")
    graph.add_edge("bull_opening", "bear_rebuttal")
    graph.add_edge("bear_opening", "bear_rebuttal")

    # Debate fan-in: committee waits for both rebuttals.
    graph.add_edge("bull_rebuttal", "investment_committee")
    graph.add_edge("bear_rebuttal", "investment_committee")

    # Final fan-in: report_writer waits for all four branches.
    graph.add_edge("risk_agent", "report_writer")
    graph.add_edge("catalysts_agent", "report_writer")
    graph.add_edge("confidence_node", "report_writer")
    graph.add_edge("investment_committee", "report_writer")


def build_graph():
    graph = StateGraph(ResearchState)
    _add_parallel_nodes(graph)

    graph.add_node("human_approval_gate", human_approval_gate)
    graph.add_node("save_report", save_report)
    graph.add_node("reject_report", reject_report)

    graph.add_conditional_edges(
        "report_writer", _route_after_report, {"human_approval_gate": "human_approval_gate", "end": END}
    )
    graph.add_conditional_edges(
        "human_approval_gate", _route_after_approval, {"save_report": "save_report", "reject_report": "reject_report"}
    )
    graph.add_edge("save_report", END)
    graph.add_edge("reject_report", END)

    return graph.compile()


def build_research_graph():
    """
    Same pipeline as build_graph(), but stops right after report_writer —
    no human_approval_gate/save_report/reject_report nodes. Those CLI
    nodes block on input(), which doesn't work in a web UI. Frontends
    like Streamlit call this instead, get the draft back, and handle the
    approve/reject step themselves via button clicks, then call
    save_report()/reject_report() directly (they're plain functions that
    just take a state dict — no graph invocation needed for that part).
    """
    graph = StateGraph(ResearchState)
    _add_parallel_nodes(graph)
    graph.add_edge("report_writer", END)

    return graph.compile()


def _resolve_ticker_interactive(raw_input: str) -> str:
    """
    Accepts either a ticker (AAPL, TCS.NS) or a company name (Apple,
    Eternal, "tata consultancy") typed at the CLI prompt. Tries the input
    directly as a ticker first — if it's already valid, no search step
    happens at all. Otherwise searches by name and asks the user to pick
    from the actual candidates rather than silently guessing (auto-picking
    the top match got "eternal" wrong — see agents/ticker_resolver.py).
    """
    from agents.ticker_resolver import quick_ticker_check, resolve_ticker_candidates

    raw_input = raw_input.strip()
    if not raw_input:
        return raw_input

    if quick_ticker_check(raw_input):
        return raw_input.upper()

    candidates = resolve_ticker_candidates(raw_input)
    if not candidates:
        # No matches found — fall through to the raw input and let
        # financials_agent give its normal "ticker not found" message.
        return raw_input.upper()

    print(f"\nMultiple matches for '{raw_input}':")
    for i, c in enumerate(candidates, start=1):
        print(f"{i}. {c['symbol']} — {c['name']} ({c['exchange']})")

    choice = input("Pick a number (or press Enter to cancel): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(candidates):
        return candidates[int(choice) - 1]["symbol"]

    return raw_input.upper()


if __name__ == "__main__":
    import time

    raw = input("Enter a company name or ticker: ").strip()
    ticker = _resolve_ticker_interactive(raw)

    app = build_graph()
    run_start = time.perf_counter()
    final_state = app.invoke({"ticker": ticker})
    wall_clock = time.perf_counter() - run_start

    if not final_state.get("ticker_valid", False):
        print(f"\n{final_state['draft_report']}")

    print("\n" + "=" * 60)
    print("TIMING BREAKDOWN")
    print("=" * 60)
    print(format_timing_summary(final_state.get("node_timings", {})))
    print(f"\nTotal wall-clock time: {wall_clock:.2f}s")
