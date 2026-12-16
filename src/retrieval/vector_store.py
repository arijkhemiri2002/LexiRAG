"""Qdrant vector store: client creation and indexing.

Two deployment modes, chosen from the environment:

* ``QDRANT_URL`` set  -> a Qdrant server (e.g. ``docker run -p 6333:6333 qdrant/qdrant``);
* otherwise          -> Qdrant *local mode* persisted under ``QDRANT_PATH``
  (no server needed). Local mode allows a single process at a time to open the
  storage folder.
"""
from __future__ import annotations

import logging
import uuid

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from src.config import Settings
from src.retrieval.embeddings import E5Embeddings

logger = logging.getLogger(__name__)

_ID_NAMESPACE = uuid.UUID("6f1c2a52-6d0b-4b8e-9a51-6c6f63746e73")


class VectorStoreError(RuntimeError):
    pass


def create_client(settings: Settings) -> QdrantClient:
    try:
        if settings.qdrant_url:
            client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
            client.get_collections()  # fail fast if the server is unreachable
            return client
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(settings.qdrant_path))
    except RuntimeError as exc:
        if "already accessed" in str(exc):
            raise VectorStoreError(
                f"La base Qdrant locale ({settings.qdrant_path}) est déjà ouverte par un autre "
                "processus (ex. le serveur MCP ou l'application Streamlit). Arrêtez-le, ou "
                "utilisez un serveur Qdrant via QDRANT_URL."
            ) from exc
        raise VectorStoreError(f"Connexion à Qdrant impossible : {exc}") from exc
    except Exception as exc:
        raise VectorStoreError(f"Connexion à Qdrant impossible : {exc}") from exc


def chunk_point_id(chunk_id: str) -> str:
    """Deterministic point id so re-indexing is idempotent."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def build_index(
    docs: list[Document],
    embeddings: E5Embeddings,
    settings: Settings,
    client: QdrantClient | None = None,
) -> QdrantVectorStore:
    """(Re)create the collection and index all chunks."""
    client = client or create_client(settings)
    name = settings.collection_name
    if client.collection_exists(name):
        logger.info("Suppression de la collection existante %s", name)
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=embeddings.dimension, distance=qm.Distance.COSINE),
    )
    if settings.qdrant_url:
        # Payload indexes for the exact lookups (article number, repealed ranges).
        # Only useful on a Qdrant server; local mode ignores them.
        for key in ("metadata.article_id", "metadata.doc_type"):
            client.create_payload_index(name, field_name=key, field_schema=qm.PayloadSchemaType.KEYWORD)
    store = QdrantVectorStore(client=client, collection_name=name, embedding=embeddings)
    ids = [chunk_point_id(d.metadata["chunk_id"]) for d in docs]
    store.add_documents(docs, ids=ids, batch_size=128)
    count = client.count(name, exact=True).count
    if count != len(docs):
        raise VectorStoreError(f"Indexation incomplète : {count}/{len(docs)} points.")
    logger.info("Collection %s : %d points indexés", name, count)
    return store


def open_store(embeddings: E5Embeddings, settings: Settings,
               client: QdrantClient | None = None) -> QdrantVectorStore:
    client = client or create_client(settings)
    if not client.collection_exists(settings.collection_name):
        raise VectorStoreError(
            f"Collection '{settings.collection_name}' absente. "
            "Lancez `python scripts/build_index.py`."
        )
    return QdrantVectorStore(
        client=client, collection_name=settings.collection_name, embedding=embeddings
    )
