"""Market data helpers used by the dashboard independently of the research graph."""
import yfinance as yf


def load_price_history(symbol: str):
    """Return daily OHLCV data, or raise an actionable error without caching failure."""
    symbol = (symbol or "").strip().upper()
    if not symbol:
        raise ValueError("Enter a ticker symbol, such as AAPL or TCS.NS.")
    try:
        history = yf.Ticker(symbol).history(period="1y", auto_adjust=True, timeout=10, raise_errors=True)
    except Exception as exc:
        raise RuntimeError(f"Yahoo Finance could not load price history for {symbol}. Check the ticker and your connection, then retry.") from exc
    if history is None or history.empty:
        raise RuntimeError(f"No price history was returned for {symbol}. Check the exchange suffix and try again.")
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(history.columns) or history["Close"].dropna().empty:
        raise RuntimeError(f"Yahoo Finance returned incomplete price history for {symbol}. Try again later.")
    return history
