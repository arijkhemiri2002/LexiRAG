"""LangChain-compatible wrapper around a multilingual Sentence Transformer.

E5 models (``intfloat/multilingual-e5-*``) were trained with the prefixes
``"query: "`` and ``"passage: "``; omitting them noticeably degrades retrieval.
This wrapper adds them automatically and returns L2-normalised vectors so that
cosine similarity equals the dot product.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class E5Embeddings(Embeddings):
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str = "cpu",
                 batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model_name = model_name
        self.batch_size = batch_size
        logger.info("Chargement du modèle d'embedding %s (%s)", model_name, device)
        self._model = SentenceTransformer(model_name, device=device)
        self._use_prefix = "e5" in model_name.lower()

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        if self._use_prefix:
            texts = [f"{prefix}{t}" for t in texts]
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 200,
        )
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(list(texts), "passage: ")

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], "query: ")[0]


@lru_cache(maxsize=2)
def get_embeddings(model_name: str, device: str = "cpu") -> E5Embeddings:
    """Cached factory: the model is loaded once per process."""
    return E5Embeddings(model_name=model_name, device=device)
