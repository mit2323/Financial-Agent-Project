import unittest
from unittest.mock import Mock, patch

from langsmith import tracing_context
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

from agents import llm_provider, news_agent


class TracingTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.tracing_queue = None
        self.client.api_url = "http://localhost"
        self.client.api_key = "test"

    def test_news_search_spans_include_category_and_failures(self):
        tavily = Mock()
        tavily.search.side_effect = [{"results": []}, RuntimeError("search unavailable")]
        with patch.object(news_agent, "_client", tavily), tracing_context(enabled=True, client=self.client):
            self.assertEqual(news_agent._search_news("sample query", category="legal"), [])
            self.assertEqual(news_agent._search_news("failed query", category="general"), [])

        runs = [call.kwargs for call in self.client.create_run.call_args_list]
        updates = [call.kwargs for call in self.client.update_run.call_args_list]
        self.assertEqual([r["name"] for r in runs], ["Tavily news search"] * 2)
        self.assertEqual(runs[0]["inputs"]["category"], "legal")
        self.assertEqual(updates[0]["outputs"]["result_count"], 0)
        self.assertIn("search unavailable", updates[1]["error"])

    def test_provider_retry_and_fallback_are_distinct_spans(self):
        primary_raw = Mock()
        primary_raw.invoke.side_effect = [TimeoutError("temporary"), ValueError("bad model")]
        fallback_raw = Mock()
        fallback_raw.invoke.return_value = "answer"
        primary = llm_provider._RetryingRunnable(primary_raw, provider_name="groq:example")
        primary._retrying.wait = lambda _: 0
        fallback = llm_provider._RetryingRunnable(
            fallback_raw, attempts=1, provider_name="ollama:example", phase="fallback"
        )
        model = llm_provider._FailoverRunnable(primary, fallback, "groq:example", "ollama:example")

        llm_provider.reset_fallback_flag()
        with tracing_context(enabled=True, client=self.client):
            self.assertEqual(model.invoke("private prompt"), "answer")
        self.assertTrue(llm_provider.fallback_was_used())

        runs = [call.kwargs for call in self.client.create_run.call_args_list]
        updates = [call.kwargs for call in self.client.update_run.call_args_list]
        self.assertEqual([r["inputs"]["phase"] for r in runs], ["primary", "primary", "fallback"])
        self.assertEqual([r["inputs"]["attempt_number"] for r in runs], [1, 2, 1])
        self.assertEqual(runs[2]["inputs"]["provider_name"], "ollama:example")
        self.assertNotIn("private prompt", str(runs))
        self.assertIn("temporary", updates[0]["error"])
        self.assertIn("bad model", updates[1]["error"])
        self.assertEqual(updates[2]["outputs"], {"completed": True})

    def test_search_and_attempt_are_children_of_graph_trace(self):
        class State(TypedDict, total=False):
            result: str

        def node(state):
            news_agent._search_news("sample query", category="legal")
            result = llm_provider._RetryingRunnable(
                Mock(invoke=Mock(return_value="ok")), provider_name="groq:model"
            ).invoke("prompt")
            return {"result": result}

        builder = StateGraph(State)
        builder.add_node("research", node)
        builder.add_edge(START, "research")
        builder.add_edge("research", END)
        tavily = Mock()
        tavily.search.return_value = {"results": []}
        with patch.object(news_agent, "_client", tavily), tracing_context(enabled=True, client=self.client):
            self.assertEqual(builder.compile().invoke({})["result"], "ok")

        runs = [call.kwargs for call in self.client.create_run.call_args_list]
        custom = [r for r in runs if r["name"] in {"Tavily news search", "LLM provider attempt"}]
        self.assertEqual(len(custom), 2)
        all_ids = {str(r["id"]) for r in runs}
        for run in custom:
            self.assertIn(str(run["parent_run_id"]), all_ids)


if __name__ == "__main__":
    unittest.main()
