"""The model every LLM agent here uses: Gemma 4 E2B served by vLLM on a Cloud TPU v5e-1.

ADK reaches vLLM's OpenAI-compatible endpoint through LiteLLM.
    GEMMA_MODEL        google/gemma-4-E2B-it (default), the name vLLM serves (MODEL_NAME in tpu.env)
    GEMMA_API          http://127.0.0.1:8000/v1 (default, the agents on the TPU VM); the Makefile sets
                       http://<TPU external IP>:8000/v1 for the agents on this machine
    GEMMA_TEMPERATURE, GEMMA_TOP_P, GEMMA_TOP_K
                       1.0, 0.95, 64 (default): Gemma 4's generation_config. vLLM here starts with
                       --generation-config vllm, so every request carries them. GEMMA_TOP_K=0 sends
                       no top-k.
    GEMMA_RETRY_EMPTY  1 (default): ask again, up to twice, when a turn comes back with no text and
                       no tool call. At Gemma 4's sampling settings the model sometimes ends its turn
                       at once after reading tool results; 0 turns the retry off.
"""

import os
from typing import Any

from google.adk.models.lite_llm import LiteLlm


class RetryEmptyLiteLlm(LiteLlm):
    """LiteLlm that asks again when the model returns an empty turn: no text and no tool call."""

    async def generate_content_async(self, llm_request, stream=False):
        tries = 3 if os.environ.get("GEMMA_RETRY_EMPTY", "1") == "1" else 1
        for attempt in range(tries):
            responses = [
                r
                async for r in super().generate_content_async(llm_request, stream=stream)
            ]
            parts = [
                p
                for r in responses
                if r.content and r.content.parts
                for p in r.content.parts
            ]
            if (
                any((p.text or "").strip() or p.function_call for p in parts)
                or attempt == tries - 1
            ):
                for r in responses:
                    yield r
                return


def sampling() -> dict[str, Any]:
    """Gemma 4's generation_config by default; each value overridable, GEMMA_TOP_K=0 drops top-k."""
    kw: dict[str, Any] = {
        "temperature": float(os.environ.get("GEMMA_TEMPERATURE", "1.0")),
        "top_p": float(os.environ.get("GEMMA_TOP_P", "0.95")),
    }
    top_k = int(os.environ.get("GEMMA_TOP_K", "64"))
    if top_k > 0:
        kw["extra_body"] = {"top_k": top_k}
    return kw


def gemma_model() -> LiteLlm:
    return RetryEmptyLiteLlm(
        model="openai/" + os.environ.get("GEMMA_MODEL", "google/gemma-4-E2B-it"),
        api_base=os.environ.get("GEMMA_API", "http://127.0.0.1:8000/v1"),
        api_key="local",  # vLLM here checks no key; LiteLLM needs one set
        **sampling(),
    )
