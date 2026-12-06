from agents.llm_provider import get_llm
from agents.utils import format_sources_by_category, format_financials, stance_from_lean
from agents.prompts import debate_prompt, investment_committee_prompt
from agents.schemas import CommitteeVerdict

# Each role can be independently routed to a different provider/model via
# .env (see agents/llm_provider.py) — e.g. keep all three on Groq for
# speed while Risk Agent stays on local Ollama.
_bull_llm = get_llm(role="bull_agent", temperature=0.4)
_bear_llm = get_llm(role="bear_agent", temperature=0.4)
# structured_output=CommitteeVerdict: the model gives a numeric lean_score
# instead of picking a stance word itself — every ticker tested landed on
# "Cautious" when it chose the word directly, so the label is now computed
# from the number in code (see stance_from_lean() in agents/utils.py).
_committee_llm = get_llm(role="investment_committee", temperature=0.2, structured_output=CommitteeVerdict)


def _build_context_block(state: dict) -> str:
    """
    Deliberately does NOT include risk_flags: the debate branch runs in
    parallel with Risk Agent (both are siblings off News Agent in the
    graph), so risk_flags is never available to any debate node — it's
    only written by an ancestor of Report Writer, not of the debate.
    """
    profile = state.get("company_profile", {})
    financials_text = format_financials(state.get("financial_data", {}))
    news_text = format_sources_by_category(state.get("news_findings", []))
    sector_text = format_sources_by_category(state.get("sector_news_findings", []))
    return f"""COMPANY DESCRIPTION:
{profile.get('description', 'N/A')}

COMPANY NEWS:
{news_text}

SECTOR NEWS:
{sector_text}

FINANCIAL DATA (already formatted):
{financials_text}"""


def _format_transcript(turns: list) -> str:
    """
    Renders each turn as a markdown blockquote so the debate visually
    stands out from the rest of the report. Done here in code rather than
    asked of the LLM — formatting is guaranteed correct this way, with no
    risk of a model forgetting the `>` prefix the way it's forgotten
    headers/disclaimers before.
    """
    lines = []
    for speaker, text in turns:
        quoted = "\n".join(f"> {line}" for line in text.splitlines())
        lines.append(f"**{speaker.upper()}:**\n{quoted}")
    return "\n\n".join(lines)


def _company_name(state: dict) -> str:
    return state.get("company_profile", {}).get("name", state["ticker"])


def bull_opening_node(state: dict) -> dict:
    """
    Bull's opening statement. Runs in parallel with bear_opening_node and
    risk_agent — it only reads news/financials, so it doesn't need to
    wait for anything except News Agent.
    """
    print("[Debate] Bull opening statement...")
    company_name = _company_name(state)
    context_block = _build_context_block(state)
    text = _bull_llm.invoke(
        debate_prompt("bull", company_name, context_block, "", is_rebuttal=False)
    ).content.strip()
    return {"bull_opening": text}


def bear_opening_node(state: dict) -> dict:
    """
    Bear's opening statement — written independently of Bull's opening
    (they run concurrently, so Bear can't see it yet). This is arguably
    more genuine than a sequential debate anyway: both sides state their
    unanchored initial view before responding to each other.
    """
    print("[Debate] Bear opening statement...")
    company_name = _company_name(state)
    context_block = _build_context_block(state)
    text = _bear_llm.invoke(
        debate_prompt("bear", company_name, context_block, "", is_rebuttal=False)
    ).content.strip()
    return {"bear_opening": text}


def bull_rebuttal_node(state: dict) -> dict:
    """
    Bull's rebuttal. Needs both opening statements (fan-in from
    bull_opening_node + bear_opening_node), but runs in parallel with
    bear_rebuttal_node since neither rebuttal depends on the other.
    """
    print("[Debate] Bull rebuttal...")
    company_name = _company_name(state)
    context_block = _build_context_block(state)
    openings = _format_transcript([("bull", state["bull_opening"]), ("bear", state["bear_opening"])])
    text = _bull_llm.invoke(
        debate_prompt("bull", company_name, context_block, openings, is_rebuttal=True)
    ).content.strip()
    return {"bull_rebuttal": text}


def bear_rebuttal_node(state: dict) -> dict:
    """Bear's rebuttal — mirrors bull_rebuttal_node, runs concurrently with it."""
    print("[Debate] Bear rebuttal...")
    company_name = _company_name(state)
    context_block = _build_context_block(state)
    openings = _format_transcript([("bull", state["bull_opening"]), ("bear", state["bear_opening"])])
    text = _bear_llm.invoke(
        debate_prompt("bear", company_name, context_block, openings, is_rebuttal=True)
    ).content.strip()
    return {"bear_rebuttal": text}


def investment_committee_node(state: dict) -> dict:
    """
    Fan-in point for the whole debate branch: needs both rebuttals (and
    transitively both openings). Weighs the full four-turn transcript
    against the actual data to produce the final stance.
    """
    print("[Debate] Investment Committee synthesizing final stance...")
    company_name = _company_name(state)
    ticker = state["ticker"]
    context_block = _build_context_block(state)
    transcript_text = _format_transcript([
        ("bull", state["bull_opening"]),
        ("bear", state["bear_opening"]),
        ("bull", state["bull_rebuttal"]),
        ("bear", state["bear_rebuttal"]),
    ])
    verdict: CommitteeVerdict = _committee_llm.invoke(
        investment_committee_prompt(company_name, ticker, context_block, transcript_text)
    )
    stance = stance_from_lean(verdict.lean_score)
    committee_conclusion = (
        f"**Stance: {stance}** (lean score: {verdict.lean_score:+.2f})\n\n{verdict.reasoning.strip()}"
    )

    return {
        "debate_transcript": transcript_text,
        "committee_conclusion": committee_conclusion,
    }
