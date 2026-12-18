"""Offline tests: no model, no server, no network."""

import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "shared"))
import otel_compat  # noqa: E402,F401  (before google.adk)

sys.path.insert(0, os.path.join(ROOT, "agents", "researcher"))
from google.genai import types  # noqa: E402

import agent as researcher  # noqa: E402


def request(*contents):
    return SimpleNamespace(contents=list(contents), config=types.GenerateContentConfig())


class SearchFirst(unittest.TestCase):
    def test_user_turn_requires_a_tool_call(self):
        req = request(types.Content(role="user", parts=[types.Part(text="Erie Canal")]))
        researcher.search_first(None, req)
        self.assertEqual(req.config.tool_config.function_calling_config.mode, "ANY")

    def test_after_tool_result_the_model_may_answer(self):
        resp = types.Part(function_response=types.FunctionResponse(name="search_wikipedia", response={}))
        req = request(types.Content(role="user", parts=[resp]))
        researcher.search_first(None, req)
        self.assertIsNone(req.config.tool_config)


class Models(unittest.TestCase):
    def test_researcher_uses_gemma_on_vllm(self):
        from gemma import RetryEmptyLiteLlm
        self.assertIsInstance(researcher.root_agent.model, RetryEmptyLiteLlm)
        self.assertEqual(researcher.root_agent.model.model, "openai/google/gemma-4-E2B-it")

    def test_requests_carry_gemma_sampling(self):
        kw = researcher.root_agent.model._additional_args
        self.assertEqual((kw["temperature"], kw["top_p"], kw["extra_body"]), (1.0, 0.95, {"top_k": 64}))

    def test_top_k_zero_sends_no_top_k(self):
        from gemma import sampling
        os.environ["GEMMA_TOP_K"] = "0"
        try:
            self.assertNotIn("extra_body", sampling())
        finally:
            del os.environ["GEMMA_TOP_K"]


if __name__ == "__main__":
    unittest.main()
