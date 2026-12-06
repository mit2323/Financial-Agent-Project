import unittest
from unittest.mock import Mock, patch

import pandas as pd

from agents.financials_agent import financials_agent
from agents.market_data import load_price_history


class MarketDataTests(unittest.TestCase):
    def test_history_is_available_without_research(self):
        frame = pd.DataFrame({"Open": [10], "High": [12], "Low": [9], "Close": [11]})
        with patch("agents.market_data.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = frame
            self.assertIs(load_price_history(" aapl "), frame)
            ticker.assert_called_once_with("AAPL")

    def test_unavailable_history_raises_clear_error(self):
        with patch("agents.market_data.yf.Ticker") as ticker:
            ticker.return_value.history.side_effect = OSError("network down")
            with self.assertRaisesRegex(RuntimeError, "Check the ticker and your connection"):
                load_price_history("AAPL")

    def test_missing_history_is_not_success(self):
        with patch("agents.market_data.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = pd.DataFrame()
            with self.assertRaisesRegex(RuntimeError, "No price history"):
                load_price_history("AAPL")

    def test_regular_market_price_is_used_when_current_price_missing(self):
        with patch("agents.financials_agent.yf.Ticker", return_value=Mock(info={"regularMarketPrice": 123.45})):
            result = financials_agent({"ticker": "AAPL"})
        self.assertTrue(result["ticker_valid"])
        self.assertEqual(result["financial_data"]["current_price"], 123.45)

    def test_info_failure_is_not_misreported_as_invalid_ticker(self):
        with patch("agents.financials_agent.yf.Ticker", side_effect=RuntimeError("unexpected")):
            with self.assertRaises(RuntimeError):
                financials_agent({"ticker": "AAPL"})


if __name__ == "__main__":
    unittest.main()
