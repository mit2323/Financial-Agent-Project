from datetime import date
from agents.llm_provider import get_llm
from agents.utils import format_sources_by_category, format_financials, currency_symbol
from agents.prompts import risk_agent_prompt
from agents.schemas import RiskFlags

# Provider/model come entirely from .env — see agents/llm_provider.py.
# structured_output=RiskFlags enforces the {flags: [...]} shape at the
# API level instead of parsing bullet-list text — the previous approach
# (splitting on "- ") silently breaks if a model switches list styles.
_llm = get_llm(role="risk_agent", temperature=0.2, structured_output=RiskFlags)


def _price_target_flag(financials: dict):
    """
    Deterministically compares current price to analyst target price and
    returns a risk flag describing the gap, or None if either value is
    missing. Computed in code rather than left to the LLM — asking the
    model to include this comparison (even marked "mandatory" in the
    prompt) was tried twice and skipped both times, so it's guaranteed
    here instead of hoped for.
    """
    current = financials.get("current_price")
    target = financials.get("analyst_target_mean_price")
    if current is None or target is None or current == 0:
        return None

    currency = currency_symbol(financials.get("currency"))
    diff_pct = (target - current) / current * 100
    direction = "upside" if diff_pct > 0 else "downside"
    return (
        f"Analyst target price ({currency}{target:,.2f}) is {abs(diff_pct):.1f}% "
        f"{'above' if diff_pct > 0 else 'below'} the current price ({currency}{current:,.2f}), "
        f"suggesting {direction} based on analyst consensus."
    )


def risk_agent(state: dict) -> dict:
    """
    Reads the raw news + financial data already in state and asks the LLM
    to cross-reference them into concrete risk flags — contradictions
    between narrative and numbers, legal/regulatory exposure, layoffs,
    debt risk, etc. Pure reasoning, no new data fetched. The one
    numeric comparison that matters most (price vs. analyst target) is
    computed deterministically afterward rather than left to the LLM.
    """
    company_name = state.get("company_profile", {}).get("name", state["ticker"])
    news_text = format_sources_by_category(state.get("news_findings", []))
    sector_text = format_sources_by_category(state.get("sector_news_findings", []))
    financials = state.get("financial_data", {})
    financials_text = format_financials(financials)
    today = date.today().isoformat()

    prompt = risk_agent_prompt(company_name, today, news_text, sector_text, financials_text)

    result: RiskFlags = _llm.invoke(prompt)
    risk_flags = list(result.flags)

    if not risk_flags:
        risk_flags = ["No significant risks identified from available data."]

    price_flag = _price_target_flag(financials)
    if price_flag:
        risk_flags.append(price_flag)

    return {"risk_flags": risk_flags}
