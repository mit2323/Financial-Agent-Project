from datetime import date
from agents.llm_provider import get_llm
from agents.utils import format_sources_by_category, format_financials, currency_symbol
from agents.prompts import growth_catalysts_prompt
from agents.schemas import GrowthCatalysts

# Mirrors risk_agent.py's setup — same structured-output pattern, same
# provider-routing convention via .env.
_llm = get_llm(role="catalysts_agent", temperature=0.2, structured_output=GrowthCatalysts)


def _price_upside_catalyst(financials: dict):
    """
    Deterministic counterpart to risk_agent's _price_target_flag() — only
    surfaces here when the target implies upside (a downside gap belongs
    in Risk Flags, not here). Computed in code for the same reason: this
    exact number was asked of the LLM elsewhere and skipped, so it's
    guaranteed here instead of hoped for.
    """
    current = financials.get("current_price")
    target = financials.get("analyst_target_mean_price")
    if current is None or target is None or current == 0:
        return None

    diff_pct = (target - current) / current * 100
    if diff_pct <= 0:
        return None

    currency = currency_symbol(financials.get("currency"))
    return (
        f"Analyst target price ({currency}{target:,.2f}) is {diff_pct:.1f}% above the current "
        f"price ({currency}{current:,.2f}), suggesting upside based on analyst consensus."
    )


def catalysts_agent(state: dict) -> dict:
    """
    Reads the same news + financial data as risk_agent, but asks the LLM
    for the positive side of the ledger — upcoming initiatives,
    partnerships, favorable trends. Runs in parallel with risk_agent
    (both are siblings off news_agent), so no new data is fetched here.
    """
    company_name = state.get("company_profile", {}).get("name", state["ticker"])
    news_text = format_sources_by_category(state.get("news_findings", []))
    sector_text = format_sources_by_category(state.get("sector_news_findings", []))
    financials = state.get("financial_data", {})
    financials_text = format_financials(financials)
    today = date.today().isoformat()

    prompt = growth_catalysts_prompt(company_name, today, news_text, sector_text, financials_text)

    result: GrowthCatalysts = _llm.invoke(prompt)
    growth_catalysts = list(result.catalysts)

    if not growth_catalysts:
        growth_catalysts = ["No significant growth catalysts identified from available data."]

    upside_catalyst = _price_upside_catalyst(financials)
    if upside_catalyst:
        growth_catalysts.append(upside_catalyst)

    return {"growth_catalysts": growth_catalysts}
