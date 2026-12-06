from datetime import date
from agents.llm_provider import get_llm, fallback_was_used
from agents.utils import format_sources_by_category, format_financials, format_financials_table, format_money, currency_symbol
from agents.prompts import report_writer_prompt, missing_section_prompt

# Provider/model come entirely from .env — see agents/llm_provider.py
_llm = get_llm(role="report_writer", temperature=0.3)

DISCLAIMER = "*This is not personalized financial advice. Do your own research before investing.*"

DEGRADED_NOTICE = (
    "> ⚠️ **Degraded generation notice:** the Investment Committee and/or Report Writer step "
    "fell back to a local model after the primary provider failed (see console "
    "log for `[Failover]` lines). These are the two steps most responsible for the final stance "
    "and prose — verify key claims and the conclusion independently before relying on this report."
)

REQUIRED_SECTIONS = [
    "Company Profile",
    "News Summary",
    "Sector Context",
    "Financial Snapshot",
    "Risk Flags",
    "Growth Catalysts",
]


def _missing_sections(draft: str) -> list:
    """
    Checks which required sections are actually present as headers in the
    generated draft. Matching is loose (substring, case-insensitive) so a
    section renamed slightly (e.g. "Confidence Score" instead of
    "Confidence") still counts as present — smaller models drift on exact
    header wording, but that's cosmetic. What actually matters is catching
    a section dropped entirely (e.g. Confidence or Conclusion missing).
    """
    headings = " | ".join(
        line.strip().lower() for line in draft.splitlines() if line.strip().startswith("#")
    )
    missing = [s for s in REQUIRED_SECTIONS if s.lower() not in headings]
    print(f"[Report Writer] section check — missing: {missing or 'none'}")
    return missing


def _generate_missing_section(section: str, context: str, company_name: str, ticker: str) -> str:
    """Targeted follow-up call asking the LLM for just the one section it dropped."""
    prompt = missing_section_prompt(section, context, company_name, ticker)
    response = _llm.invoke(prompt)
    return response.content.strip()


def _build_sources_section(news_findings: list, sector_news_findings: list) -> str:
    """
    Builds a "## Sources" section directly from state — not LLM-generated —
    so the URLs listed are guaranteed to be the actual ones fetched, rather
    than something the model could mangle or invent when asked to recall
    them from the digest text.
    """
    seen = set()
    lines = ["## Sources"]
    for s in news_findings + sector_news_findings:
        url = s.get("url", "")
        if not url or url in seen:
            continue
        seen.add(url)
        date_str = s.get("published_date") or "unknown date"
        name = s.get("name", "unknown source")
        lines.append(f"- [{name}]({url}) — {date_str}")
    return "\n".join(lines)


def _insert_financials_table(draft: str, table: str) -> str:
    """
    Splices the deterministic metrics table right after the LLM's
    "## Financial Snapshot" prose, before whatever section comes next.
    Done by locating the header line and the next "## " header after it
    (rather than asking the LLM to include the table itself) so every
    metric is guaranteed to appear — see format_financials_table()'s
    docstring for why the LLM isn't trusted with this.
    """
    lines = draft.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.strip().lower().startswith("## financial snapshot")),
        None,
    )
    if start is None:
        # Section missing entirely (should be rare — the safety net in
        # report_writer() regenerates it before this runs) — append the
        # table at the end rather than silently dropping it.
        return draft + f"\n\n### All Metrics\n\n{table}"

    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].strip().startswith("## ")),
        len(lines),
    )
    lines[end:end] = ["", "### All Metrics", "", table, ""]
    return "\n".join(lines)


def _first_sentence(text: str) -> str:
    """Naive first-sentence extraction — good enough for a one-line teaser, not meant to be exact."""
    text = (text or "").strip()
    if not text:
        return ""
    idx = text.find(". ")
    if idx == -1:
        return text if text.endswith(".") else text + "."
    return text[: idx + 1]


def _build_executive_summary(state: dict) -> str:
    """
    Assembled entirely from data already produced by earlier nodes — the
    stance line is lifted verbatim from committee_conclusion (it's always
    the first line, see investment_committee_node), the price comparison
    is recomputed the same deterministic way as risk_agent's
    _price_target_flag(), and the bull/bear teasers are the first
    sentence of each opening statement already generated in the debate.
    No new LLM call: this section is a preview of facts the rest of the
    report already establishes, not a fresh judgment that could
    contradict them.
    """
    financials = state.get("financial_data", {})
    committee_conclusion = state.get("committee_conclusion", "")
    stance_line = committee_conclusion.splitlines()[0].strip() if committee_conclusion else "*Stance not available.*"

    current = financials.get("current_price")
    target = financials.get("analyst_target_mean_price")
    currency_code = financials.get("currency")
    price_line = f"**Current Price:** {format_money(current, currency_code)}"
    if current and target:
        diff_pct = (target - current) / current * 100
        direction = "upside" if diff_pct > 0 else "downside"
        price_line += (
            f" | **Analyst Target:** {format_money(target, currency_code)} "
            f"({abs(diff_pct):.1f}% {direction})"
        )

    bull_point = _first_sentence(state.get("bull_opening", ""))
    bear_point = _first_sentence(state.get("bear_opening", ""))

    lines = ["## Executive Summary", "", stance_line, "", price_line]
    if bull_point:
        lines += ["", f"**Bull case:** {bull_point}"]
    if bear_point:
        lines += ["", f"**Bear case:** {bear_point}"]
    return "\n".join(lines)


def _build_debate_section(debate_transcript: str) -> str:
    """
    Renders the actual Bull/Bear debate transcript verbatim — not
    re-summarized by an LLM — so the report shows exactly what each side
    argued rather than a paraphrase that could subtly misrepresent it.
    """
    if not debate_transcript:
        return ""
    return f"## Bull vs Bear Debate\n\n{debate_transcript}"


def _build_conclusion_section(committee_conclusion: str) -> str:
    """
    The Conclusion is the Investment Committee's synthesized stance, not
    something the Report Writer's own LLM call free-forms — it already
    weighed both sides of the debate against the actual data, so
    re-deriving it here would risk contradicting that reasoning.
    """
    if not committee_conclusion:
        return ""
    return f"## Conclusion\n\n{committee_conclusion}"


_CONFIDENCE_LABELS = {
    "source_agreement": "Source Agreement",
    "data_freshness": "Data Freshness",
    "categories_covered": "Categories Covered",
    "unique_domains": "Unique Domains",
    "median_news_age_days": "Median News Age (days)",
}


def _build_confidence_section(confidence_score, confidence_breakdown: dict) -> str:
    """
    Built entirely in code, not by the LLM — a live HCLTECH.NS report
    showed the model fabricating plausible-sounding but false detail
    around this data (labeling "unique_domains: 4" with made-up domain
    names it lifted from the Company Profile's business segments, and
    misdescribing which categories were "covered"). There's no narrative
    value here worth the hallucination risk — it's just a formatted dict.
    """
    if confidence_score is None or confidence_score == "N/A":
        return "## Confidence\n\nConfidence score not available."

    lines = ["## Confidence", "", f"**Overall Score:** {confidence_score:.2f}", ""]
    for key, label in _CONFIDENCE_LABELS.items():
        if key in (confidence_breakdown or {}):
            lines.append(f"- {label}: {confidence_breakdown[key]}")
    return "\n".join(lines)


def report_writer(state: dict) -> dict:
    """
    Synthesizes everything gathered so far into a readable analyst-style
    markdown brief, ending with a reasoned investment stance. This is
    where all prior state (news, financials, risk flags) gets turned
    into prose instead of raw dicts.
    """
    ticker = state["ticker"]

    if not state.get("ticker_valid", False):
        return {"draft_report": f"# {ticker}: ticker not found / not market-registered"}

    profile = state.get("company_profile", {})
    company_name = profile.get("name", ticker)
    financials_text = format_financials(state.get("financial_data", {}))
    news_text = format_sources_by_category(state.get("news_findings", []))
    sector_text = format_sources_by_category(state.get("sector_news_findings", []))
    risk_text = "\n".join(f"- {r}" for r in state.get("risk_flags", [])) or "- None identified"
    catalysts_text = "\n".join(f"- {c}" for c in state.get("growth_catalysts", [])) or "- None identified"
    today = date.today().isoformat()

    confidence_score = state.get("confidence_score", "N/A")
    confidence_breakdown = state.get("confidence_breakdown", {})

    # Shared context block, reused both in the main prompt and in any
    # follow-up "missing section" calls below.
    context_block = f"""COMPANY DESCRIPTION:
{profile.get('description', 'N/A')}

COMPANY NEWS:
{news_text}

SECTOR NEWS:
{sector_text}

FINANCIAL DATA (already formatted — copy values as-is):
{financials_text}

RISK FLAGS (already analyzed):
{risk_text}

GROWTH CATALYSTS (already analyzed):
{catalysts_text}"""

    prompt = report_writer_prompt(
        company_name, ticker, profile.get("sector", "unknown"), profile.get("industry", "unknown"),
        today, context_block,
    )

    response = _llm.invoke(prompt)
    draft = response.content.strip()

    # Safety net: models sometimes drop a whole section (Conclusion has
    # been seen missing in practice). Check for it and, if missing, make
    # a small targeted follow-up call for just that section instead of
    # silently shipping an incomplete report.
    for section in _missing_sections(draft):
        print(f"[Report Writer] '{section}' section missing from draft, generating it separately")
        addition = _generate_missing_section(section, context_block, company_name, ticker)
        draft += f"\n\n{addition}"

    # Deterministic full-metrics table spliced into Financial Snapshot —
    # see format_financials_table()/_insert_financials_table() docstrings.
    draft = _insert_financials_table(draft, format_financials_table(state.get("financial_data", {})))

    # Confidence section — appended in code, not generated by the LLM's
    # main call (which is now explicitly told not to write one). See
    # _build_confidence_section()'s docstring for why.
    draft += f"\n\n{_build_confidence_section(confidence_score, confidence_breakdown)}"

    # Bull/Bear debate transcript + Investment Committee's final stance —
    # both appended verbatim from state, not re-generated here. See the
    # docstrings on the two builder functions above for why.
    debate_section = _build_debate_section(state.get("debate_transcript", ""))
    if debate_section:
        draft += f"\n\n{debate_section}"

    conclusion_section = _build_conclusion_section(state.get("committee_conclusion", ""))
    if conclusion_section:
        draft += f"\n\n{conclusion_section}"

    # Prepended (not appended) — this is a preview, so it belongs at the
    # top. Built last, after the debate/conclusion appends above, since it
    # reads bull_opening/bear_opening/committee_conclusion straight from
    # state rather than re-parsing them back out of draft.
    draft = f"{_build_executive_summary(state)}\n\n{draft}"

    # Degraded-generation warning, prepended above even the Executive
    # Summary so it's the first thing a reviewer sees. Checks both
    # investment_committee (an earlier, already-finished predecessor node,
    # so it's in used_fallback_nodes by now) and this node's own calls
    # made above (main draft + any missing-section follow-ups) via
    # fallback_was_used() directly, since report_writer's own entry in
    # used_fallback_nodes isn't written until AFTER this function returns
    # (see timing.py's timed() wrapper).
    committee_degraded = state.get("used_fallback_nodes", {}).get("investment_committee", False)
    if committee_degraded or fallback_was_used():
        draft = f"{DEGRADED_NOTICE}\n\n{draft}"

    # Appended in code rather than requested from the LLM — models don't
    # reliably reproduce an exact required string, and this disclaimer is
    # compliance-relevant enough that it shouldn't be left to chance.
    if DISCLAIMER not in draft:
        draft += f"\n\n{DISCLAIMER}"

    # Appended in code, not requested from the LLM — guarantees the URLs
    # listed are exactly what was fetched, with no risk of the model
    # mangling or inventing a source link.
    draft += f"\n\n{_build_sources_section(state.get('news_findings', []), state.get('sector_news_findings', []))}"

    return {"draft_report": draft}
