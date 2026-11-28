import pytest

from mem0.configs.base import MemoryConfig
from mem0.embeddings.configs import EmbedderConfig
from mem0.utils.factory import EmbedderFactory


def test_embedder_config_none_normalized_to_empty_dict():
    """#8027: EmbedderConfig(config=None) must behave like the default {}."""
    assert EmbedderConfig(provider="openai", config=None).config == {}


def test_memory_config_none_embedder_config_normalized():
    """#8027: the user-facing MemoryConfig path must not let None through."""
    config = MemoryConfig(embedder={"provider": "openai", "config": None})
    assert config.embedder.config == {}


def test_embedder_config_none_unsupported_provider_still_rejected():
    """None is normalized before the provider check, which must still reject."""
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        EmbedderConfig(provider="not_a_provider", config=None)


def test_embedder_factory_create_none_config(monkeypatch):
    """#8027: EmbedderFactory.create with config=None must use provider defaults.

    Dummy key only — the OpenAI client is constructed, never called.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    embedder = EmbedderFactory.create("openai", None, None)
    assert embedder.config.model == "text-embedding-3-small"
    assert embedder.config.embedding_dims == 1536
