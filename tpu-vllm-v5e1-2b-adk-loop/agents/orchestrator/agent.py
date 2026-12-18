import os
import json
from typing import AsyncGenerator
from google.adk.agents import BaseAgent, LoopAgent, SequentialAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.events import Event, EventActions
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from authenticated_httpx import create_authenticated_client

# --- Callbacks ---
def create_save_output_callback(key: str):
    """Creates a callback to save the agent's final response to session state."""
    def callback(callback_context: CallbackContext, **kwargs) -> None:
        ctx = callback_context
        # Find the last event from this agent that has content
        for event in reversed(ctx.session.events):
            if event.author == ctx.agent_name and event.content and event.content.parts:
                text = event.content.parts[0].text
                if text:
                    # Try to parse as JSON if it looks like it, for judge_feedback
                    if key == "judge_feedback" and text.strip().startswith("{"):
                        try:
                            ctx.state[key] = json.loads(text)
                        except json.JSONDecodeError:
                            ctx.state[key] = text
                    else:
                        ctx.state[key] = text
                    print(f"[{ctx.agent_name}] Saved output to state['{key}']")
                    return
    return callback

# --- Experiment switches (both off by default) ---
# JUDGE_FAIL_FIRST=1: the first judge round returns a fixed 'fail' verdict without calling the
#   judge, so every run takes two research rounds.
# BUILDER_CONTEXT=final: the content builder receives only the user's request, the last research
#   findings and a one-line verdict, instead of the whole session (every research draft and verdict).
# BUILDER_CONTEXT=final_feedback: as final, plus every round's verdict and feedback text, one line each.
JUDGE_FAIL_FIRST = os.environ.get("JUDGE_FAIL_FIRST") == "1"
BUILDER_CONTEXT = os.environ.get("BUILDER_CONTEXT", "full")
FORCED_FEEDBACK = {
    "status": "fail",
    "feedback": "Too general. Add specific dates, the key people involved, and figures with numbers.",
}


def fail_first_round(callback_context: CallbackContext, **kwargs):
    """before_agent_callback for the judge: a fixed 'fail' on the first round when JUDGE_FAIL_FIRST=1."""
    state = callback_context.state
    if not JUDGE_FAIL_FIRST or state.get("forced_fail_done"):
        return None
    state["forced_fail_done"] = True
    state["judge_feedback"] = FORCED_FEEDBACK
    # ADK skips after_agent_callback when a before_agent_callback returns content, so the forced
    # verdict is recorded here and record_verdict sees only the judge's own rounds.
    state["judge_history"] = state.get("judge_history", []) + [FORCED_FEEDBACK]
    print("[judge] JUDGE_FAIL_FIRST: first round forced to fail", flush=True)
    return types.Content(role="model", parts=[types.Part(text=json.dumps(FORCED_FEEDBACK))])


_save_judge_feedback = create_save_output_callback("judge_feedback")


def record_verdict(callback_context: CallbackContext, **kwargs) -> None:
    """after_agent_callback for the judge: saves judge_feedback, and appends it to judge_history."""
    state = callback_context.state
    _save_judge_feedback(callback_context)
    state["judge_history"] = state.get("judge_history", []) + [state.get("judge_feedback")]
    return None


def final_research_only(ctx: InvocationContext, agent_name: str, to_a2a):
    """context_builder for the content builder: request + final research + one-line verdict
    (BUILDER_CONTEXT=final), or + every round's verdict and feedback (final_feedback)."""
    request = next(
        (e.content.parts[0].text for e in ctx.session.events
         if e.author == "user" and e.content and e.content.parts and e.content.parts[0].text),
        "",
    )
    findings = ctx.session.state.get("research_findings", "")
    feedback = ctx.session.state.get("judge_feedback")
    status = feedback.get("status", "unknown") if isinstance(feedback, dict) else "unknown"
    verdict = f"Judge verdict on the research below: {status}."
    if BUILDER_CONTEXT == "final_feedback":
        rounds = []
        for i, fb in enumerate(ctx.session.state.get("judge_history", []), 1):
            if isinstance(fb, dict):
                rounds.append(f"Round {i}: {fb.get('status', 'unknown')}. {fb.get('feedback', '')}")
            else:
                rounds.append(f"Round {i}: {fb}")
        verdict = "Judge feedback on each research round (the research below is the last round):\n" + "\n".join(rounds)
    text = (
        f"User request: {request}\n\n"
        f"{verdict}\n\n"
        f"research_findings:\n{findings}"
    )
    parts = to_a2a(types.Part(text=text))
    return (parts if isinstance(parts, list) else [parts]), None


# --- Remote Agents ---
# These agents are running in their own containers. We connect to them via SimpleRemoteAgent.

# Default URLs assume local running on different ports if env vars are not set.
# Note: We use the base URL (e.g., http://localhost:8001) instead of the agent card URL.

# Connect to the Researcher (Localhost port 8001)
researcher_url = os.environ.get(
    "RESEARCHER_AGENT_CARD_URL",
    "http://localhost:8001/.well-known/agent.json"
)
researcher = RemoteA2aAgent(
    name="researcher",
    agent_card=researcher_url,
    description="Gathers information using Google Search.",
    # IMPORTANT: Save the output to state for the Judge to see
    after_agent_callback=create_save_output_callback("research_findings"),
    # IMPORTANT: httpx client with Id Token Authentication
    httpx_client=create_authenticated_client(researcher_url)
)

# Connect to the Judge (Localhost port 8002)
judge_url = os.environ.get(
    "JUDGE_AGENT_CARD_URL",
    "http://localhost:8002/.well-known/agent.json"
)
judge = RemoteA2aAgent(
    name="judge",
    agent_card=judge_url,
    description="Evaluates research.",
    before_agent_callback=fail_first_round,
    after_agent_callback=record_verdict,
    # IMPORTANT: httpx client with Id Token Authentication
    httpx_client=create_authenticated_client(judge_url)
)

# Content Builder (Localhost port 8003) - Implementation hidden for this lab
content_builder_url = os.environ.get(
    "CONTENT_BUILDER_AGENT_CARD_URL",
    "http://localhost:8003/.well-known/agent.json"
)
content_builder = RemoteA2aAgent(
    name="content_builder",
    agent_card=content_builder_url,
    description="Builds the course.",
    context_builder=final_research_only if BUILDER_CONTEXT in ("final", "final_feedback") else None,
    # IMPORTANT: httpx client with Id Token Authentication
    httpx_client=create_authenticated_client(content_builder_url)
)

# --- Local Orchestration Agents ---

class EscalationChecker(BaseAgent):
    """Checks the judge's feedback and escalates (breaks the loop) if it passed."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        feedback = ctx.session.state.get("judge_feedback")

        # Debug log to see what we got from the remote agent
        print(f"[EscalationChecker] Feedback received: {feedback}")

        if feedback and isinstance(feedback, dict) and feedback.get("status") == "pass":
            yield Event(author=self.name, actions=EventActions(escalate=True))
        elif isinstance(feedback, str) and '"status": "pass"' in feedback:
             yield Event(author=self.name, actions=EventActions(escalate=True))
        else:
            yield Event(author=self.name)

escalation_checker = EscalationChecker(name="escalation_checker")

# --- Orchestration ---

research_loop = LoopAgent(
    name="research_loop",
    description="Iteratively researches and judges until quality standards are met.",
    sub_agents=[researcher, judge, escalation_checker],
    max_iterations=3,
)

root_agent = SequentialAgent(
    name="course_creation_pipeline",
    description="A pipeline that researches a topic and then builds a course from it.",
    sub_agents=[research_loop, content_builder],
)

