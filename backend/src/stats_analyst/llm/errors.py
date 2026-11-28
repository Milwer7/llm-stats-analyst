"""Translate provider exceptions into one error type the API can report."""

from __future__ import annotations


class LLMError(RuntimeError):
    """The model provider failed or returned something unusable."""


def to_llm_error(exc: Exception) -> LLMError | None:
    """Return a user-facing LLMError for known provider failures, or None to re-raise."""
    try:
        import anthropic
    except ImportError:  # pragma: no cover - installed with langchain-anthropic
        anthropic = None  # type: ignore[assignment]
    if anthropic is not None:
        if isinstance(exc, anthropic.AuthenticationError):
            return LLMError("Claude API rejected the key. Check ANTHROPIC_API_KEY.")
        if isinstance(exc, anthropic.RateLimitError):
            return LLMError("Claude API rate limit reached; try again shortly.")
        if isinstance(exc, anthropic.APIStatusError):
            return LLMError(f"Claude API error {exc.status_code}: {exc.message}")
        if isinstance(exc, anthropic.APIConnectionError):
            return LLMError("Cannot reach the Claude API.")

    try:
        import ollama
    except ImportError:  # pragma: no cover - installed with langchain-ollama
        ollama = None  # type: ignore[assignment]
    if ollama is not None and isinstance(exc, ollama.ResponseError):
        return LLMError(f"Ollama error: {exc.error}")
    if isinstance(exc, ConnectionError) or type(exc).__name__ == "ConnectError":
        return LLMError("Cannot reach Ollama. Is `ollama serve` running?")
    return None
