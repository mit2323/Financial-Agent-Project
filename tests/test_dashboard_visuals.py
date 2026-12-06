import unittest

import pandas as pd

from agents.dashboard_visuals import category_chart, filter_history, price_chart


class DashboardVisualTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(
            {"Open": [10, 11, 12], "High": [12, 13, 14], "Low": [9, 10, 11],
             "Close": [11, 12, 13], "Volume": [100, 200, 300]},
            index=pd.to_datetime(["2025-01-01", "2025-05-01", "2025-06-01"], utc=True),
        )

    def test_period_uses_latest_market_date(self):
        filtered = filter_history(self.history, "3M")
        self.assertEqual(list(filtered["Close"]), [12, 13])

    def test_chart_types_and_volume_use_price_history(self):
        area = price_chart(self.history, "USD", "Area")
        candles = price_chart(self.history, "USD", "Candles")
        self.assertEqual(area.data[0].type, "scatter")
        self.assertEqual(candles.data[0].type, "candlestick")
        self.assertEqual(list(area.data[1].y), [100, 200, 300])

    def test_news_chart_counts_actual_categories(self):
        chart = category_chart([{"category": "general"}, {"category": "general"}], [{"category": "sector"}])
        self.assertEqual(list(chart.data[0].x), [2, 0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
