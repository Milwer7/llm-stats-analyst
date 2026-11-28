from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama

from stats_analyst.config import Settings
from stats_analyst.llm import LLMError, create_chat_model, to_llm_error


def test_ollama_is_the_default_provider() -> None:
    llm = create_chat_model(Settings(_env_file=None))  # type: ignore[call-arg]
    assert llm.provider == "ollama"
    assert isinstance(llm.chat, ChatOllama)
    assert llm.chat.temperature == 0


def test_anthropic_switch_uses_cheap_defaults_and_prompt_caching() -> None:
    llm = create_chat_model(Settings(llm_provider="anthropic", anthropic_api_key="test"))
    assert llm.provider == "anthropic"
    assert isinstance(llm.chat, ChatAnthropic)
    assert llm.chat.model == "claude-haiku-5-5"
    assert llm.chat.reasoning_effort == "low"
    assert llm.bind_kwargs == {"cache_control": {"type": "ephemeral"}}


def test_anthropic_without_key_fails_clearly() -> None:
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        create_chat_model(Settings(llm_provider="anthropic", anthropic_api_key=None))


def test_provider_errors_are_translated() -> None:
    import ollama

    assert "Ollama error" in str(to_llm_error(ollama.ResponseError("model not found")))
    assert "Cannot reach Ollama" in str(to_llm_error(ConnectionError("refused")))
    assert to_llm_error(ValueError("bug")) is None
