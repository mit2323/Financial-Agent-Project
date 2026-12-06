from datetime import datetime, timezone
from dateutil import parser as dateparser

# Maps yfinance's ISO currency codes to a display symbol/prefix. Falls back
# to "{CODE} " (e.g. "CHF 123") for anything not listed here.
CURRENCY_SYMBOLS = {
    "USD": "$", "INR": "₹", "GBP": "£", "EUR": "€", "JPY": "¥", "CNY": "¥",
    "HKD": "HK$", "KRW": "₩", "CAD": "C$", "AUD": "A$", "SGD": "S$",
}


def currency_symbol(code: str) -> str:
    code = (code or "USD").upper()
    return CURRENCY_SYMBOLS.get(code, f"{code} ")


def _debt_to_equity_label(pct_value: float) -> str:
    """
    Thresholds match RATIO_INTERPRETATION_GUIDE in prompts.py. Computed
    here in code, not left to the LLM — a debt-to-equity of 3.29% (ITC
    Limited, genuinely one of the most conservative balance sheets on the
    Indian market) was seen labeled "high leverage" in a live report: the
    model pattern-matched the small raw number as if it were a multiple
    (3.29x) rather than consistently reading it as already-a-percentage.
    Baking the label in removes that interpretation step entirely.
    """
    if pct_value < 0:
        return "negative equity or anomalous ratio — assess separately"
    if pct_value < 50:
        return "conservative"
    if pct_value <= 100:
        return "moderate"
    return "high leverage"


def _liquidity_label(value: float) -> str:
    """Same idea for current/quick ratio — below 1.0 is the only real concern."""
    return "healthy" if value >= 1.0 else "below 1.0 — liquidity concern"


def _fcf_margin_text(fcf, revenue) -> str:
    """
    Computes Free Cash Flow as a % of revenue and labels it, so the LLM
    judges the dollar figure through this context instead of in isolation
    — a large FCF number can still be a thin margin for a large-revenue
    company, which was flagged as hard to judge without this.
    """
    if fcf is None or revenue is None or revenue == 0:
        return ""
    margin = float(fcf) / float(revenue) * 100
    if margin >= 10:
        label = "healthy"
    elif margin >= 0:
        label = "thin"
    else:
        label = "negative — cash burn"
    return f" ({margin:.1f}% of revenue — {label})"


def _price_position_text(current, low, high) -> str:
    """
    Computes where the current price sits within its 52-week range —
    already-fetched data, just never surfaced as a computed signal
    before. Deliberately doesn't label it bullish/bearish itself (see
    the guide in prompts.py) — just states the fact.
    """
    if current is None or low is None or high is None or high == 0 or low == 0:
        return ""
    pct_from_high = (float(high) - float(current)) / float(high) * 100
    pct_from_low = (float(current) - float(low)) / float(low) * 100
    return f" ({pct_from_high:.0f}% below 52-week high, {pct_from_low:.0f}% above 52-week low)"


# Neutral band width around 0 that still counts as "Cautious". Kept
# explicit/named here (not inline) so the threshold is easy to find and
# tune if the fix over- or under-corrects in practice.
STANCE_NEUTRAL_BAND = 0.3


def stance_from_lean(lean_score: float) -> str:
    """
    Maps the Investment Committee's numeric lean_score to a stance word
    in code, not left to the LLM. Every ticker tested (AAPL, MSFT, NVDA,
    AMZN, GOOGL, TSLA, ITC, TCS) landed on "Cautious" when the model
    picked the word itself — the same generic-hedge-word pattern already
    seen and fixed for debt-to-equity labeling. Forcing a number first
    and computing the label after removes that default-to-safe option.
    """
    if lean_score >= STANCE_NEUTRAL_BAND:
        return "Favorable"
    if lean_score <= -STANCE_NEUTRAL_BAND:
        return "Avoid"
    return "Cautious"


def format_money(v, currency_code: str = "USD") -> str:
    """
    Shared money formatter (currency symbol + T/B/M scaling) — used by
    both format_financials() and the Streamlit metric tiles, so a
    non-USD ticker's Market Cap can't independently drift out of sync
    the way it did when app.py had its own hardcoded `${x/1e12:.2f}T`
    that always assumed both USD and trillions (a $43B company showed
    as "0.04T" instead of "$43.02B" before this was unified).
    """
    if v is None:
        return "N/A"
    currency = currency_symbol(currency_code)
    v = float(v)
    for suffix, divisor in [("T", 1e12), ("B", 1e9), ("M", 1e6)]:
        if abs(v) >= divisor:
            return f"{currency}{v / divisor:.2f}{suffix}"
    return f"{currency}{v:,.2f}"


def _financial_display_rows(financials: dict) -> list:
    """
    Shared formatting core for both format_financials() (prose bullets fed
    to the LLM) and format_financials_table() (the deterministic markdown
    table appended to the report) — one source of truth so the two views
    can't drift apart the way app.py's tiles once did from the report body.
    Returns (label, formatted_value) pairs in display order.
    """
    currency_code = financials.get("currency")
    # Revenue/FCF are sourced from the income/cash-flow statement, which
    # can be denominated in a different currency than the trading price
    # (e.g. HCLTECH.NS trades in INR but reports financials in USD) — see
    # financials_agent.py's financial_currency comment.
    financial_currency_code = financials.get("financial_currency", currency_code)

    def money(v):
        return format_money(v, currency_code)

    def money_financial(v):
        return format_money(v, financial_currency_code)

    def pct(v):
        return "N/A" if v is None else f"{float(v) * 100:.2f}%"

    def pct_already(v):
        """For fields yfinance already returns as a percentage number (e.g. dividendYield=0.32
        meaning 0.32%, not a 0-1 fraction) — do NOT multiply by 100 again."""
        return "N/A" if v is None else f"{float(v):.2f}%"

    def ratio(v):
        return "N/A" if v is None else f"{float(v):.2f}"

    def debt_to_equity(v):
        if v is None:
            return "N/A"
        v = float(v)
        return f"{v:.2f}% ({_debt_to_equity_label(v)})"

    def liquidity_ratio(v):
        if v is None:
            return "N/A"
        v = float(v)
        return f"{v:.2f} ({_liquidity_label(v)})"

    return [
        ("Revenue", money_financial(financials.get("revenue"))),
        ("Market Cap", money(financials.get("market_cap"))),
        ("Gross Margin", pct(financials.get("gross_margin"))),
        ("Operating Margin", pct(financials.get("operating_margin"))),
        ("Net Profit Margin", pct(financials.get("net_profit_margin"))),
        ("Return on Equity", pct(financials.get("return_on_equity"))),
        ("Revenue Growth (YoY)", pct(financials.get("revenue_growth_yoy"))),
        ("Earnings Growth (YoY)", pct(financials.get("earnings_growth_yoy"))),
        ("Trailing P/E", ratio(financials.get("trailing_pe"))),
        ("Forward P/E", ratio(financials.get("forward_pe"))),
        ("Price to Book", ratio(financials.get("price_to_book"))),
        ("EPS", ratio(financials.get("eps"))),
        ("Debt to Equity", debt_to_equity(financials.get("debt_to_equity"))),
        ("Current Ratio", liquidity_ratio(financials.get("current_ratio"))),
        ("Quick Ratio", liquidity_ratio(financials.get("quick_ratio"))),
        (
            "Free Cash Flow",
            money_financial(financials.get("free_cash_flow"))
            + _fcf_margin_text(financials.get("free_cash_flow"), financials.get("revenue")),
        ),
        (
            "Current Price",
            money(financials.get("current_price"))
            + _price_position_text(
                financials.get("current_price"),
                financials.get("fifty_two_week_low"),
                financials.get("fifty_two_week_high"),
            ),
        ),
        ("52-Week High", money(financials.get("fifty_two_week_high"))),
        ("52-Week Low", money(financials.get("fifty_two_week_low"))),
        ("Beta", ratio(financials.get("beta"))),
        ("Dividend Yield", pct_already(financials.get("dividend_yield"))),
        ("Analyst Recommendation", financials.get("analyst_recommendation") or "N/A"),
        ("Analyst Target Price", money(financials.get("analyst_target_mean_price"))),
    ]


def format_financials(financials: dict) -> str:
    """
    Converts raw financial_data numbers into human-readable strings so the
    LLM only has to copy values into the report instead of doing arithmetic
    or qualitative interpretation itself — that's where errors like a
    wrong market cap (off by 10x) or a backwards leverage read come from.
    """
    return "\n".join(f"- {label}: {value}" for label, value in _financial_display_rows(financials))


def format_financials_table(financials: dict) -> str:
    """
    Renders every metric as a markdown table, built here in code rather
    than asked of the LLM — models don't reliably keep every row in a
    table (they tend to only prose-summarize the 5-6 metrics they judge
    "important" and silently drop the rest, e.g. Beta or Dividend Yield),
    and table-syntax alignment isn't guaranteed either. This guarantees
    every fetched metric shows up, N/A included, exactly once.
    """
    rows = _financial_display_rows(financials)
    lines = ["| Metric | Value |", "|---|---|"]
    for label, value in rows:
        lines.append(f"| {label} | {value} |")
    return "\n".join(lines)


def parse_source_date(published_date: str):
    """Best-effort parse of a source's published_date string. Returns None if unparseable."""
    if not published_date:
        return None
    try:
        return dateparser.parse(published_date)
    except (ValueError, TypeError):
        return None


def filter_recent(sources: list, max_age_days: int) -> list:
    """
    Drops sources older than max_age_days. Sources with an unparseable date
    are kept rather than dropped. This exists because Tavily's own `days`
    filter isn't fully reliable on aggregator/roundup pages — the page's
    top-level published_date can look recent while the page body actually
    mixes in much older sub-entries (e.g. a "tech newsflash" digest page
    citing a 2024 SEC warning even though the page itself is dated 2025).
    """
    now = datetime.now(timezone.utc)
    kept = []
    for s in sources:
        dt = parse_source_date(s.get("published_date", ""))
        if dt is None:
            kept.append(s)
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if (now - dt).days <= max_age_days:
            kept.append(s)
    return kept


def format_sources_by_category(sources: list, limit_per_category: int = 5, content_chars: int = 350) -> str:
    """
    Groups sources by their 'category' tag (set by the News Agent) and
    formats each group separately, capping each category independently.
    This avoids a bug where merging all categories into one flat list and
    slicing the first N entries silently drops entire categories (e.g.
    layoffs/legal, which come later in the merge order) from the LLM's view.
    """
    if not sources:
        return "(no results found)"

    by_category = {}
    for s in sources:
        by_category.setdefault(s.get("category", "general"), []).append(s)

    sections = []
    for category, items in by_category.items():
        lines = [f"[{category.upper()}]"]
        for s in items[:limit_per_category]:
            date_str = s.get("published_date") or "unknown date"
            name = s.get("name", "unknown source")
            content = (s.get("content", "") or "")[:content_chars]
            lines.append(f"- [{date_str}] {name}: {content}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
