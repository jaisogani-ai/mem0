from unittest.mock import patch

import pytest

pytest.importorskip("cohere", reason="cohere is an optional extra")

from mem0.configs.embeddings.base import BaseEmbedderConfig
from mem0.embeddings.cohere import CohereEmbedding
from mem0.embeddings.configs import EmbedderConfig
from mem0.utils.factory import EmbedderFactory


def _response(vectors):
    # Shape of the Cohere SDK response when embedding_types=["float"] is requested:
    # response.embeddings.float_ holds the list of vectors.
    embeddings = type("Embeddings", (), {"float_": vectors})()
    return type("Response", (), {"embeddings": embeddings})()


@pytest.fixture
def mock_cohere():
    with patch("mem0.embeddings.cohere.cohere.Client") as mock_client_class:
        mock_client = mock_client_class.return_value
        yield mock_client.embed


@pytest.fixture
def config():
    return BaseEmbedderConfig(api_key="test_cohere_api_key", model="test_model", embedding_dims=1024)


def test_embed_search_uses_search_query(mock_cohere, config):
    mock_cohere.return_value = _response([[0.1, 0.2, 0.3, 0.4]])

    embedder = CohereEmbedding(config)
    embedding = embedder.embed("Hello, world!", memory_action="search")

    assert embedding == [0.1, 0.2, 0.3, 0.4]
    mock_cohere.assert_called_once_with(
        texts=["Hello, world!"], model="test_model", input_type="search_query", embedding_types=["float"]
    )


def test_embed_add_uses_search_document(mock_cohere, config):
    mock_cohere.return_value = _response([[0.5, 0.6]])

    embedder = CohereEmbedding(config)
    embedding = embedder.embed("A memory to store", memory_action="add")

    assert embedding == [0.5, 0.6]
    mock_cohere.assert_called_once_with(
        texts=["A memory to store"], model="test_model", input_type="search_document", embedding_types=["float"]
    )


def test_embed_update_uses_search_document(mock_cohere, config):
    mock_cohere.return_value = _response([[0.7, 0.8]])

    embedder = CohereEmbedding(config)
    embedder.embed("An updated memory", memory_action="update")

    mock_cohere.assert_called_once_with(
        texts=["An updated memory"], model="test_model", input_type="search_document", embedding_types=["float"]
    )


def test_embed_without_action_defaults_to_search_document(mock_cohere, config):
    mock_cohere.return_value = _response([[0.1]])

    embedder = CohereEmbedding(config)
    embedder.embed("Hello")

    mock_cohere.assert_called_once_with(
        texts=["Hello"], model="test_model", input_type="search_document", embedding_types=["float"]
    )


def test_embed_invalid_memory_action_raises(mock_cohere, config):
    embedder = CohereEmbedding(config)

    with pytest.raises(ValueError, match="Invalid memory action"):
        embedder.embed("Hello", memory_action="delete")


def test_embed_raises_on_error(mock_cohere, config):
    mock_cohere.side_effect = RuntimeError("Embedding failed")

    embedder = CohereEmbedding(config)

    with pytest.raises(RuntimeError, match="Embedding failed"):
        embedder.embed("some input")


def test_config_defaults(mock_cohere):
    embedder = CohereEmbedding(BaseEmbedderConfig(api_key="test_cohere_api_key"))

    assert embedder.config.model == "embed-english-v3.0"
    assert embedder.config.embedding_dims == 1024


def test_config_initialization(mock_cohere, config):
    embedder = CohereEmbedding(config)

    assert embedder.config.api_key == "test_cohere_api_key"
    assert embedder.config.model == "test_model"
    assert embedder.config.embedding_dims == 1024


def test_missing_api_key_raises(mock_cohere, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Cohere API key is required"):
        CohereEmbedding(BaseEmbedderConfig())


def test_embed_batch_single_call(mock_cohere, config):
    mock_cohere.return_value = _response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    embedder = CohereEmbedding(config)
    result = embedder.embed_batch(["First text.", "Second text."])

    mock_cohere.assert_called_once_with(
        texts=["First text.", "Second text."],
        model="test_model",
        input_type="search_document",
        embedding_types=["float"],
    )
    assert result == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


def test_embed_batch_empty_list(mock_cohere, config):
    embedder = CohereEmbedding(config)

    result = embedder.embed_batch([])

    assert result == []
    mock_cohere.assert_not_called()


def test_embed_batch_count_mismatch_raises(mock_cohere, config):
    mock_cohere.return_value = _response([[0.1, 0.2, 0.3]])

    embedder = CohereEmbedding(config)

    with pytest.raises(ValueError, match="returned 1 embeddings for 2 texts"):
        embedder.embed_batch(["first text", "second text"])


def test_embed_batch_chunks_at_96_texts(mock_cohere, config):
    def make_chunk_response(**kwargs):
        chunk = kwargs["texts"]
        return _response([[0.1, 0.2] for _ in chunk])

    mock_cohere.side_effect = make_chunk_response

    embedder = CohereEmbedding(config)
    texts = [f"text {i}" for i in range(200)]
    result = embedder.embed_batch(texts)

    # 200 texts at Cohere's 96-input limit: chunks of 96, 96 and 8.
    assert mock_cohere.call_count == 3
    assert [len(call.kwargs["texts"]) for call in mock_cohere.call_args_list] == [96, 96, 8]
    assert len(result) == 200


def test_embed_batch_search_uses_search_query(mock_cohere, config):
    mock_cohere.return_value = _response([[0.1], [0.2]])

    embedder = CohereEmbedding(config)
    embedder.embed_batch(["query one", "query two"], memory_action="search")

    mock_cohere.assert_called_once_with(
        texts=["query one", "query two"], model="test_model", input_type="search_query", embedding_types=["float"]
    )


def test_provider_registered_in_embedder_config():
    embedder_config = EmbedderConfig(provider="cohere", config={"model": "embed-english-v3.0"})

    assert embedder_config.provider == "cohere"


def test_factory_creates_cohere_embedder(mock_cohere):
    embedder = EmbedderFactory.create("cohere", {"api_key": "test_cohere_api_key", "model": "embed-english-v3.0"}, None)

    assert isinstance(embedder, CohereEmbedding)
    assert embedder.config.model == "embed-english-v3.0"
    assert embedder.config.embedding_dims == 1024
