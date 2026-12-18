from google.adk.agents import Agent

from gemma import gemma_model


def log_prompt_tokens(callback_context, llm_response):
    """Prints the prompt size of each model call, for comparing what the builder is sent."""
    usage = llm_response.usage_metadata
    if usage and usage.prompt_token_count:
        print(f"[content_builder] prompt_tokens={usage.prompt_token_count}", flush=True)
    return None

# --- Content Builder Agent ---
content_builder = Agent(
    name="content_builder",
    model=gemma_model(),
    description="Transforms research findings into a structured course.",
    instruction="""
    You are an expert course creator.
    Take the approved 'research_findings' and transform them into a well-structured, engaging course module.

    **Formatting Rules:**
    1. Start with a main title using a single `#` (H1).
    2. Use `##` (H2) for main section headings. These will be used for the Table of Contents.
    3. Use bullet points and clear paragraphs.
    4. Maintain a professional but engaging tone.

    Ensure the content directly addresses the user's original request.
    """,
    after_model_callback=log_prompt_tokens,
)

root_agent = content_builder
