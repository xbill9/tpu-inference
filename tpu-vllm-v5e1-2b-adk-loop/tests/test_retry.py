"""Offline tests of the empty-turn retry in shared/gemma.py, and of the per-agent copies. No model, no network."""

import asyncio
import filecmp
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "shared"))
import otel_compat  # noqa: E402,F401  (before google.adk)

from google.adk.models.lite_llm import LiteLlm  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.genai import types  # noqa: E402

import gemma  # noqa: E402


def response(*parts):
    return LlmResponse(content=types.Content(role="model", parts=list(parts)))


EMPTY = [LlmResponse()]
NO_PARTS = [response()]
TEXT = [response(types.Part(text="Here is the research."))]
BLANK_TEXT = [response(types.Part(text="  \n"))]
TOOL = [
    response(
        types.Part(
            function_call=types.FunctionCall(name="google_search", args={"q": "x"})
        )
    )
]


def run(turns, retry="1"):
    """Drive gemma_model() against a stand-in LiteLlm that plays one scripted turn per call."""
    calls = []

    async def generate(self, llm_request, stream=False):
        calls.append(1)
        for r in turns[len(calls) - 1]:
            yield r

    async def collect():
        return [r async for r in gemma.gemma_model().generate_content_async(None)]

    with (
        mock.patch.object(LiteLlm, "generate_content_async", generate),
        mock.patch.dict(os.environ, {"GEMMA_RETRY_EMPTY": retry}),
    ):
        return asyncio.run(collect()), len(calls)


class Retry(unittest.TestCase):
    def test_text_on_first_try_is_passed_through(self):
        self.assertEqual(run([TEXT]), (TEXT, 1))

    def test_tool_call_counts_as_a_reply(self):
        self.assertEqual(run([TOOL]), (TOOL, 1))

    def test_empty_turn_is_asked_again(self):
        self.assertEqual(run([EMPTY, TEXT]), (TEXT, 2))

    def test_content_without_parts_is_empty(self):
        self.assertEqual(run([NO_PARTS, TOOL]), (TOOL, 2))

    def test_whitespace_only_text_is_empty(self):
        self.assertEqual(run([BLANK_TEXT, TEXT]), (TEXT, 2))

    def test_three_empty_turns_return_the_last(self):
        self.assertEqual(run([EMPTY, EMPTY, EMPTY]), (EMPTY, 3))

    def test_retry_off_asks_once(self):
        self.assertEqual(run([EMPTY, TEXT], retry="0"), (EMPTY, 1))


class Copies(unittest.TestCase):
    def test_each_agent_ships_the_shared_gemma_py(self):
        """Each agent deploys with its own copy; a stale one would run a different retry."""
        for agent in ("researcher", "judge", "content_builder"):
            copy = os.path.join(ROOT, "agents", agent, "gemma.py")
            self.assertTrue(
                filecmp.cmp(
                    os.path.join(ROOT, "shared", "gemma.py"), copy, shallow=False
                ),
                f"{copy} differs from shared/gemma.py",
            )


if __name__ == "__main__":
    unittest.main()
