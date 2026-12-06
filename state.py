import operator
from typing import TypedDict, List, Dict, Any, Annotated


class Source(TypedDict):
    name: str
    url: str
    published_date: str
    content: str


class ResearchState(TypedDict, total=False):
    ticker: str
    ticker_valid: bool
    company_profile: Dict[str, Any]
    news_findings: List[Source]
    sector_news_findings: List[Source]
    financial_data: Dict[str, Any]
    risk_flags: List[str]
    growth_catalysts: List[str]
    bull_opening: str
    bear_opening: str
    bull_rebuttal: str
    bear_rebuttal: str
    debate_transcript: str
    committee_conclusion: str
    confidence_score: float
    confidence_breakdown: Dict[str, float]
    draft_report: str
    human_approved: bool
    approval_notes: str
    saved_report_path: str

    # operator.or_ merges dicts (last-write-wins per key) instead of the
    # default "last writer replaces the whole value" behavior — needed
    # because several nodes write to this key concurrently (parallel
    # branches), and a plain field would let one overwrite another's
    # timing instead of accumulating all of them.
    node_timings: Annotated[Dict[str, float], operator.or_]

    # Same merge reducer as node_timings, for the same reason (concurrent
    # parallel-branch writes) — set by timed() when a node's LLM call had
    # to fail over to local Ollama (see agents/llm_provider.py). Only
    # nodes that actually failed over appear here; a clean run leaves
    # this empty/absent.
    used_fallback_nodes: Annotated[Dict[str, bool], operator.or_]


def merge_stream_update(state: dict, update: dict) -> None:
    """Apply streamed node updates using the graph's dictionary reducers."""
    for key, value in update.items():
        if key in {"node_timings", "used_fallback_nodes"}:
            state[key] = {**state.get(key, {}), **value}
        else:
            state[key] = value
