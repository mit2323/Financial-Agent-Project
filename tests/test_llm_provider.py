import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents import llm_provider as provider


class ProviderError(Exception):
    def __init__(self, status, message="error", headers=None):
        super().__init__(message)
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {})


class LlmProviderTests(unittest.TestCase):
    def test_unconfigured_role_uses_supported_groq_default(self):
        raw = Mock()
        with patch.dict(os.environ, {}, clear=True), patch.object(provider, "_build_raw_llm", return_value=raw) as build:
            provider.get_llm("catalysts_agent")
        self.assertEqual(build.call_args_list[0].args[:2], ("groq", "openai/gpt-oss-120b"))

    def test_invalid_model_is_not_retried(self):
        raw = Mock()
        raw.invoke.side_effect = ProviderError(404)
        with self.assertRaises(ProviderError):
            provider._RetryingRunnable(raw).invoke("prompt")
        self.assertEqual(raw.invoke.call_count, 1)

    def test_rate_limit_uses_provider_delay(self):
        error = ProviderError(429, headers={"retry-after": "35.6"})
        state = SimpleNamespace(outcome=SimpleNamespace(exception=lambda: error))
        self.assertAlmostEqual(provider._wait_for_retry(state), 36.6)
        self.assertTrue(provider._is_retryable(error))
        self.assertFalse(provider._is_retryable(ProviderError(429, headers={"retry-after": "3600"})))
        self.assertAlmostEqual(provider._retry_delay(ProviderError(429, "Please try again in 35.6175s")), 35.6175)

    def test_fallback_error_preserves_primary_cause(self):
        primary = Mock()
        fallback = Mock()
        primary.invoke.side_effect = ProviderError(404, "model not found")
        fallback.invoke.side_effect = ConnectionError("connection refused")
        model = provider._FailoverRunnable(primary, fallback, "groq:model", "ollama:model")
        provider.reset_fallback_flag()
        with self.assertRaisesRegex(RuntimeError, "model not found.*connection refused"):
            model.invoke("prompt")
        self.assertFalse(provider.fallback_was_used())


if __name__ == "__main__":
    unittest.main()
