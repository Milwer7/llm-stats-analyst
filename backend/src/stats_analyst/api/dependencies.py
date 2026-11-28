from __future__ import annotations

from functools import lru_cache

from stats_analyst.config import get_settings
from stats_analyst.datasets import DatasetStore
from stats_analyst.llm import ConfiguredModel, create_chat_model


@lru_cache
def get_store() -> DatasetStore:
    return DatasetStore(max_datasets=get_settings().max_datasets)


@lru_cache
def get_llm() -> ConfiguredModel:
    return create_chat_model(get_settings())
