"""Build the configured LangChain chat model: the provider switch lives here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel

from stats_analyst.config import Settings
from stats_analyst.llm.errors import LLMError


@dataclass(frozen=True)
class ConfiguredModel:
    """A chat model plus the labels the API reports and provider-specific call options."""

    provider: str
    model: str
    chat: BaseChatModel
    # Extra keyword arguments passed when binding tools (e.g. prompt caching for Claude).
    bind_kwargs: dict[str, Any] = field(default_factory=dict)


def create_chat_model(settings: Settings) -> ConfiguredModel:
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ConfiguredModel(
            provider="ollama",
            model=settings.ollama_model,
            chat=ChatOllama(
                model=settings.ollama_model,
                base_url=settings.ollama_host,
                temperature=0,
                num_predict=settings.llm_max_tokens,
                client_kwargs={"timeout": settings.llm_timeout_seconds},
            ),
        )
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if settings.anthropic_api_key is None:
            raise LLMError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic.")
        return ConfiguredModel(
            provider="anthropic",
            model=settings.anthropic_model,
            chat=ChatAnthropic(
                model=settings.anthropic_model,
                api_key=settings.anthropic_api_key,
                max_tokens_to_sample=settings.llm_max_tokens,
                default_request_timeout=settings.llm_timeout_seconds,
                reasoning_effort=settings.anthropic_effort,
            ),
            # Automatic prompt caching: the breakpoint moves forward with every agent turn,
            # so tools, system prompt and earlier turns are read from cache.
            bind_kwargs={"cache_control": {"type": "ephemeral"}},
        )
    raise LLMError(f"Unknown LLM provider '{settings.llm_provider}'.")
