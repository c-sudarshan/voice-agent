"""Gemini wrapper: takes a question, lets Gemini call our tools, returns a short text answer."""
import logging
import time

import config
import tools

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Your answers are shown as text and may be read aloud, "
    "so keep them short, clear and conversational, with no markdown or bullet points. "
    "Reply in the same language the user spoke. "
    "For anything about today's date or the time, call get_current_datetime. "
    "For weather questions, call get_weather. "
    "If you do not know something, say so instead of guessing."
)

_client = None


class LLMError(Exception):
    """Raised with a user-safe message when the LLM cannot answer."""


def _get_client():
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise LLMError("GEMINI_API_KEY is not set on the server.")
        from google import genai  # imported lazily so tests do not need the SDK
        from google.genai import types

        _client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=config.GEMINI_TIMEOUT_S * 1000),
        )
    return _client


def ask(question: str) -> str:
    """Answer one question. Retries once on transient failures."""
    from google.genai import types

    client = _get_client()
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[tools.get_weather, tools.get_current_datetime],  # SDK runs tool calls automatically
        temperature=0.3,
    )

    last_exc = None
    for attempt in (1, 2):
        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL, contents=question, config=cfg
            )
            text = (response.text or "").strip()
            if not text:
                raise LLMError("The AI returned an empty answer. Please try again.")
            return text
        except LLMError:
            raise
        except Exception as exc:  # network errors, quota, 5xx, etc.
            last_exc = exc
            log.warning("Gemini call failed (attempt %d): %s", attempt, exc)
            time.sleep(1)
    raise LLMError("The AI service is busy or unavailable. Please try again shortly.") from last_exc
