import yfinance as yf


def quick_ticker_check(symbol: str) -> bool:
    """
    Cheap direct check: is this string already a valid, market-registered
    ticker? Tried first so typing an actual ticker (AAPL, TCS.NS) behaves
    exactly as before — no search step, no extra clicks.
    """
    symbol = (symbol or "").strip().upper()
    if not symbol:
        return False
    try:
        info = yf.Ticker(symbol).info
        return bool(info) and info.get("regularMarketPrice") is not None
    except Exception:
        return False


def resolve_ticker_candidates(query: str, max_results: int = 5) -> list[dict]:
    """
    Searches Yahoo Finance for equities matching a company name or partial
    ticker, via yfinance's built-in Search — no new API or dependency.
    Filtered to actual equities (drops ETFs/funds/indices), since those
    aren't valid inputs for this pipeline.

    Deliberately does NOT auto-pick the top result — tested against
    "eternal" (Zomato's 2024 rebrand to Eternal Limited, ETERNAL.NS) and
    found the top-ranked match was an unrelated Shenzhen company instead.
    Silently picking rank #1 would occasionally generate a full report
    for the wrong company with no indication anything went wrong.
    """
    query = (query or "").strip()
    if not query:
        return []
    try:
        results = yf.Search(query, max_results=max_results).quotes
    except Exception:
        return []

    candidates = []
    for r in results:
        if r.get("quoteType") != "EQUITY":
            continue
        candidates.append({
            "symbol": r.get("symbol", ""),
            "name": r.get("longname") or r.get("shortname") or "",
            "exchange": r.get("exchDisp", ""),
        })
    return candidates
