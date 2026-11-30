import os
from typing import Literal, Optional

from mem0.configs.embeddings.base import BaseEmbedderConfig
from mem0.embeddings.base import EmbeddingBase

try:
    import cohere

    COHERE_AVAILABLE = True
except ImportError:
    COHERE_AVAILABLE = False


class CohereEmbedding(EmbeddingBase):
    def __init__(self, config: Optional[BaseEmbedderConfig] = None):
        super().__init__(config)

        if not COHERE_AVAILABLE:
            raise ImportError("cohere package is required for CohereEmbedding. Install with: pip install cohere")

        self.config.model = self.config.model or "embed-english-v3.0"
        self.config.embedding_dims = self.config.embedding_dims or 1024

        # Cohere's v3 embedding models require an `input_type` that depends on how the
        # embedding is used: texts being stored are documents, texts being compared
        # against them are queries. Mirrors the per-action types in VertexAIEmbedding.
        self.input_types = {
            "add": self.config.memory_add_embedding_type or "search_document",
            "update": self.config.memory_update_embedding_type or "search_document",
            "search": self.config.memory_search_embedding_type or "search_query",
        }

        api_key = self.config.api_key or os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError(
                "Cohere API key is required. Set the COHERE_API_KEY environment variable or pass api_key in config."
            )

        self.client = cohere.Client(api_key)

    def _input_type(self, memory_action: Optional[Literal["add", "search", "update"]] = None):
        if memory_action is None:
            return "search_document"
        if memory_action not in self.input_types:
            raise ValueError(f"Invalid memory action: {memory_action}")
        return self.input_types[memory_action]

    @staticmethod
    def _extract_embeddings(response):
        # With embedding_types=["float"] the SDK returns embeddings grouped by type
        # (`.embeddings.float_`); without it they are a plain list of vectors.
        embeddings = response.embeddings
        vectors = getattr(embeddings, "float_", None)
        if vectors is None:
            vectors = getattr(embeddings, "float", None)
        return vectors if vectors is not None else embeddings

    def embed(self, text, memory_action: Optional[Literal["add", "search", "update"]] = None):
        """
        Get the embedding for the given text using Cohere.

        Args:
            text (str): The text to embed.
            memory_action (optional): The type of embedding to use. Must be one of "add", "search", or "update". Defaults to None.
        Returns:
            list: The embedding vector.
        """
        text = text.replace("\n", " ")
        response = self.client.embed(
            texts=[text],
            model=self.config.model,
            input_type=self._input_type(memory_action),
            embedding_types=["float"],
        )
        return self._extract_embeddings(response)[0]

    def embed_batch(self, texts, memory_action="add"):
        """Embed multiple texts with Cohere's native batch API.

        Automatically chunks into batches of 96, Cohere's maximum number of
        inputs per embed request.
        """
        if not texts:
            return []
        MAX_BATCH = 96
        input_type = self._input_type(memory_action)
        all_embeddings = []
        for i in range(0, len(texts), MAX_BATCH):
            chunk = [text.replace("\n", " ") for text in texts[i : i + MAX_BATCH]]
            response = self.client.embed(
                texts=chunk,
                model=self.config.model,
                input_type=input_type,
                embedding_types=["float"],
            )
            all_embeddings.extend(self._extract_embeddings(response))
        if len(all_embeddings) != len(texts):
            raise ValueError(
                f"Cohere embed_batch() returned {len(all_embeddings)} embeddings for {len(texts)} texts"
                f" using model '{self.config.model}'"
            )
        return all_embeddings
