import yfinance as yf


def financials_agent(state: dict) -> dict:
    """
    Fetches real financial data + company profile for the given ticker
    using yfinance. This is the fail-fast gate: if yfinance has no data
    for the ticker, we mark it invalid so downstream nodes can skip work.
    """
    ticker = state["ticker"]
    print(f"[Financials Agent] fetching data for: {ticker}")

    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception as exc:
        raise RuntimeError(f"Yahoo Finance could not load fundamentals for {ticker}. Check your connection or try again later.") from exc

    # yfinance returns an empty/near-empty dict for invalid tickers instead
    # of raising an error, so we check for a real market price as a proxy
    # for "this ticker actually exists and is trading."
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if not info:
        print(f"[Financials Agent] ticker '{ticker}' not found / not market-registered")
        return {"ticker_valid": False}

    company_profile = {
        "name": info.get("longName", info.get("shortName", ticker)),
        "sector": info.get("sector", "unknown"),
        "industry": info.get("industry", "unknown"),
        "description": info.get("longBusinessSummary", ""),
    }

    financial_data = {
        # yfinance's currency field for this ticker's exchange — used by
        # format_financials() to pick the right symbol (₹, $, £, ...)
        # instead of always assuming USD. Missing for a non-US ticker was
        # producing headline numbers like "$3.58T market cap" for a
        # company actually worth ~$43B (the raw figure was in INR).
        "currency": info.get("currency", "USD"),

        # A SEPARATE currency for income-statement/cash-flow figures
        # (revenue, free cash flow). Verified live against HCLTECH.NS:
        # `currency` (trading currency) was INR, but `financialCurrency`
        # was USD — HCL reports its financials in USD despite trading on
        # the NSE in rupees. Using `currency` for revenue there produced
        # "₹14.77B" for a number that's actually $14.77B (correct in
        # absolute terms, just mislabeled). Most tickers have these
        # equal, so this only changes behavior for the ones that don't.
        "financial_currency": info.get("financialCurrency", info.get("currency", "USD")),

        # --- size / scale ---
        "revenue": info.get("totalRevenue"),
        "market_cap": info.get("marketCap"),

        # --- profitability ---
        "gross_margin": info.get("grossMargins"),
        "operating_margin": info.get("operatingMargins"),
        "net_profit_margin": info.get("profitMargins"),
        "return_on_equity": info.get("returnOnEquity"),

        # --- growth ---
        "revenue_growth_yoy": info.get("revenueGrowth"),
        "earnings_growth_yoy": info.get("earningsGrowth"),

        # --- valuation ---
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "price_to_book": info.get("priceToBook"),
        "eps": info.get("trailingEps"),

        # --- debt / liquidity ---
        "debt_to_equity": info.get("debtToEquity"),
        "current_ratio": info.get("currentRatio"),
        "quick_ratio": info.get("quickRatio"),
        "free_cash_flow": info.get("freeCashflow"),

        # --- price / volatility context ---
        "current_price": price,
        "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
        "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
        "beta": info.get("beta"),
        "dividend_yield": info.get("dividendYield"),

        # --- analyst sentiment (cross-check signal, not gospel) ---
        "analyst_recommendation": info.get("recommendationKey"),
        "analyst_target_mean_price": info.get("targetMeanPrice"),
    }

    return {
        "ticker_valid": True,
        "company_profile": company_profile,
        "financial_data": financial_data,
    }
