"""ADK hello world on Gemma 4 E2B, served by vLLM on a Cloud TPU v5e-1; the agent runs on the local CPU.

The tools are the ADK 2.x hello world's (github.com/xbill9/adk-hello-world); only the model changes:
ADK reaches vLLM's OpenAI-compatible endpoint on the TPU VM through LiteLLM. `make endpoint` finds it.
    GEMMA_MODEL   google/gemma-4-E2B-it (default), the name vLLM serves (MODEL_NAME in tpu.env)
    GEMMA_API     http://<TPU external IP>:8000/v1, set by the Makefile from the queued resource's node
    GEMMA_TEMPERATURE, GEMMA_TOP_P, GEMMA_TOP_K
                  1.0, 0.95, 64 (default): Gemma 4's generation_config, the sampling the local-GPU hello
                  world ran with. vLLM here starts with --generation-config vllm, so the agent sends them
                  with every request. GEMMA_TOP_K=0 sends no top-k (faster decode on this vLLM build).
    GEMMA_RETRY_EMPTY  1 (default): ask again, up to twice, when a turn comes back with no text and no tool call.
                  At Gemma 4's sampling settings the model sometimes ends its turn at once after reading tool
                  results, which leaves the user an empty reply; 0 turns the retry off.
    GEMMA_DIFF_TOOL  1 (default): also offer get_time_difference, so the hours between two cities come from
                  code instead of the model's arithmetic; 0 leaves the hello world's two tools.
"""

import os
import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

CITY_TIMEZONE_MAP = {
    # New York region & aliases
    "new york": "America/New_York",
    "new york city": "America/New_York",
    "nyc": "America/New_York",
    "hoboken": "America/New_York",
    "jersey city": "America/New_York",
    "brooklyn": "America/New_York",
    "queens": "America/New_York",
    "manhattan": "America/New_York",
    "bronx": "America/New_York",
    "staten island": "America/New_York",
    "boston": "America/New_York",
    "philadelphia": "America/New_York",
    "washington dc": "America/New_York",
    "washington d c": "America/New_York",
    "miami": "America/New_York",
    "atlanta": "America/New_York",
    # US Central
    "chicago": "America/Chicago",
    "houston": "America/Chicago",
    "dallas": "America/Chicago",
    "austin": "America/Chicago",
    # US Mountain
    "denver": "America/Denver",
    "phoenix": "America/Phoenix",
    # US Pacific
    "los angeles": "America/Los_Angeles",
    "la": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "sf": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "san jose": "America/Los_Angeles",
    # Europe
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "rome": "Europe/Rome",
    "madrid": "Europe/Madrid",
    "amsterdam": "Europe/Amsterdam",
    # Asia & Pacific
    "tokyo": "Asia/Tokyo",
    "beijing": "Asia/Shanghai",
    "shanghai": "Asia/Shanghai",
    "hong kong": "Asia/Hong_Kong",
    "singapore": "Asia/Singapore",
    "seoul": "Asia/Seoul",
    "sydney": "Australia/Sydney",
    "melbourne": "Australia/Melbourne",
}


class RetryEmptyLiteLlm(LiteLlm):
    """LiteLlm that asks again when the model returns an empty turn: no text and no tool call."""

    async def generate_content_async(self, llm_request, stream=False):
        tries = 3 if os.environ.get("GEMMA_RETRY_EMPTY", "1") == "1" else 1
        for attempt in range(tries):
            responses = [
                r
                async for r in super().generate_content_async(
                    llm_request, stream=stream
                )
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


def resolve_timezone(city: str) -> str | None:
    """Helper function to resolve a city name or alias to an IANA timezone string."""
    city_clean = city.strip().replace(".", "")
    city_lower = city_clean.lower()
    if city_lower in CITY_TIMEZONE_MAP:
        return CITY_TIMEZONE_MAP[city_lower]

    # Try formatted IANA timezone directly if user passed something like "America/New_York"
    try:
        ZoneInfo(city)
        return city
    except ZoneInfoNotFoundError:
        pass

    # Try capitalizing words and checking with standard regions
    formatted_city = city_clean.title().replace(" ", "_")
    for region in ["America", "Europe", "Asia", "Australia", "Africa", "Pacific"]:
        candidate = f"{region}/{formatted_city}"
        try:
            ZoneInfo(candidate)
            return candidate
        except ZoneInfoNotFoundError:
            pass

    return None


def get_weather(city: str) -> dict[str, Any]:
    """Retrieves the current weather report for a specified city.

    Args:
        city (str): The name of the city for which to retrieve the weather report.
    Returns:
        A structured error explaining that live weather is not configured.
    """
    return {
        "status": "error",
        "error_message": (
            f"Live weather information for '{city}' is not available because "
            "this demo has no weather data provider configured."
        ),
    }


def get_current_time(city: str) -> dict[str, Any]:
    """Returns the current time in a specified city.

    Args:
        city (str): The name of the city for which to retrieve the current time.
    Returns:
        A structured time report or error message.
    """
    tz_identifier = resolve_timezone(city)

    if not tz_identifier:
        return {
            "status": "error",
            "error_message": f"Sorry, I don't have timezone information for {city}.",
        }

    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    report = f"The current time in {city} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}"
    return {"status": "success", "report": report}


def get_time_difference(city_a: str, city_b: str) -> dict[str, Any]:
    """Returns how many hours city_a's clock is ahead of city_b's right now (negative if behind).

    Args:
        city_a (str): The first city.
        city_b (str): The second city.
    Returns:
        The difference in hours, or an error message.
    """
    tz_a, tz_b = resolve_timezone(city_a), resolve_timezone(city_b)
    for city, tz in ((city_a, tz_a), (city_b, tz_b)):
        if not tz:
            return {
                "status": "error",
                "error_message": f"Sorry, I don't have timezone information for {city}.",
            }
    now = datetime.datetime.now(datetime.timezone.utc)
    hours = (
        now.astimezone(ZoneInfo(tz_a)).utcoffset()
        - now.astimezone(ZoneInfo(tz_b)).utcoffset()
    ).total_seconds() / 3600
    hours = int(hours) if hours == int(hours) else hours
    return {
        "status": "success",
        "report": f"{city_a} is {hours} hours ahead of {city_b}"
        if hours >= 0
        else f"{city_a} is {-hours} hours behind {city_b}",
        "hours_ahead": hours,
    }


def sampling() -> dict[str, Any]:
    """Gemma 4's generation_config by default; each value overridable, GEMMA_TOP_K=0 drops top-k."""
    kw = {
        "temperature": float(os.environ.get("GEMMA_TEMPERATURE", "1.0")),
        "top_p": float(os.environ.get("GEMMA_TOP_P", "0.95")),
    }
    top_k = int(os.environ.get("GEMMA_TOP_K", "64"))
    if top_k > 0:
        kw["extra_body"] = {"top_k": top_k}
    return kw


TOOLS = [get_weather, get_current_time]
if os.environ.get("GEMMA_DIFF_TOOL", "1") == "1":
    TOOLS.append(get_time_difference)

root_agent = Agent(
    name="weather_time_agent",
    model=RetryEmptyLiteLlm(
        model="openai/" + os.environ.get("GEMMA_MODEL", "google/gemma-4-E2B-it"),
        api_base=os.environ.get("GEMMA_API", "http://127.0.0.1:8000/v1"),
        api_key="local",  # vLLM here checks no key; LiteLLM needs one set
        **sampling(),
    ),
    description=("Agent to answer questions about the time and weather in a city."),
    instruction=(
        "You are a helpful agent who can answer questions about the current "
        "time in supported cities. The weather tool does not have a live data "
        "provider; clearly tell users when weather data is unavailable."
    ),
    tools=TOOLS,
)
