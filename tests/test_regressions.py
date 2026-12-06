import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import graph
from agents.confidence_node import confidence_node
from agents.utils import _debt_to_equity_label
from state import merge_stream_update


class RegressionTests(unittest.TestCase):
    def test_invalid_ticker_skips_research_branches(self):
        calls = []

        def financials(state):
            return {"ticker_valid": False}

        def unexpected(state):
            calls.append("research")
            return {}

        names = ["news_agent", "risk_agent", "catalysts_agent", "confidence_node",
                 "bull_opening_node", "bear_opening_node", "bull_rebuttal_node",
                 "bear_rebuttal_node", "investment_committee_node"]
        with patch.multiple(graph, financials_agent=financials, **dict.fromkeys(names, unexpected)):
            result = graph.build_research_graph().invoke({"ticker": "INVALID"})
        self.assertEqual(calls, [])
        self.assertIn("ticker not found", result["draft_report"])

    def test_valid_ticker_waits_for_all_branches(self):
        def node(result):
            return lambda state: result

        def writer(state):
            self.assertEqual(state["risk_flags"], ["risk"])
            self.assertEqual(state["growth_catalysts"], ["catalyst"])
            self.assertEqual(state["committee_conclusion"], "committee")
            return {"draft_report": "complete"}

        mocks = {
            "financials_agent": node({"ticker_valid": True}), "news_agent": node({}),
            "risk_agent": node({"risk_flags": ["risk"]}),
            "catalysts_agent": node({"growth_catalysts": ["catalyst"]}),
            "confidence_node": node({"confidence_score": 0.5}),
            "bull_opening_node": node({}), "bear_opening_node": node({}),
            "bull_rebuttal_node": node({}), "bear_rebuttal_node": node({}),
            "investment_committee_node": node({"committee_conclusion": "committee"}),
            "report_writer": writer,
        }
        with patch.multiple(graph, **mocks):
            result = graph.build_research_graph().invoke({"ticker": "TEST"})
        self.assertEqual(result["draft_report"], "complete")

    def test_stream_updates_merge_reducer_fields(self):
        state = {}
        merge_stream_update(state, {"node_timings": {"one": 1}, "used_fallback_nodes": {"investment_committee": True}})
        merge_stream_update(state, {"node_timings": {"two": 2}, "used_fallback_nodes": {"risk_agent": True}})
        self.assertEqual(state["node_timings"], {"one": 1, "two": 2})
        self.assertEqual(set(state["used_fallback_nodes"]), {"investment_committee", "risk_agent"})

    def test_future_dates_do_not_inflate_freshness(self):
        future = (datetime.now(timezone.utc) + timedelta(days=365)).isoformat()
        result = confidence_node({"news_findings": [{"category": "general", "name": "example.com", "published_date": future}]})
        self.assertLessEqual(result["confidence_score"], 1)
        self.assertEqual(result["confidence_breakdown"]["median_news_age_days"], "N/A")

    def test_negative_debt_to_equity_not_conservative(self):
        self.assertNotIn("conservative", _debt_to_equity_label(-200))
        self.assertEqual(_debt_to_equity_label(10), "conservative")

    def test_multiple_saves_preserve_both_reports(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(graph, "REPORTS_DIR", directory):
            first = graph.save_report({"ticker": "TEST", "draft_report": "first"})
            second = graph.save_report({"ticker": "TEST", "draft_report": "second"})
            self.assertNotEqual(first["saved_report_path"], second["saved_report_path"])
            self.assertEqual(Path(first["saved_report_path"]).read_text(encoding="utf-8"), "first")
            self.assertEqual(Path(second["saved_report_path"]).read_text(encoding="utf-8"), "second")


if __name__ == "__main__":
    unittest.main()
