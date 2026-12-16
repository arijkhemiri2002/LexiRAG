"""Central configuration for LexiRAG.

All settings come from environment variables (optionally loaded from a ``.env``
file at the project root). No credential is ever hard-coded here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _path(name: str, default: Path) -> Path:
    raw = _env(name)
    if raw is None:
        return default
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    # --- Data -------------------------------------------------------------
    raw_pdf_path: Path = field(
        default_factory=lambda: _path("COC_PDF_PATH", PROJECT_ROOT / "data/raw/pdf/tn034fr.pdf")
    )
    processed_dir: Path = field(
        default_factory=lambda: _path("PROCESSED_DIR", PROJECT_ROOT / "data/processed")
    )
    source_name: str = "Code des Obligations et des Contrats (Tunisie) – édition officielle 2005"
    source_url: str = "https://www.wipo.int/wipolex/fr/legislation/details/8186"

    # --- Embeddings -------------------------------------------------------
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    )
    embedding_device: str = field(default_factory=lambda: _env("EMBEDDING_DEVICE", "cpu"))

    # --- Chunking ---------------------------------------------------------
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "1200")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))

    # --- Qdrant -----------------------------------------------------------
    qdrant_url: str | None = field(default_factory=lambda: _env("QDRANT_URL"))
    qdrant_api_key: str | None = field(default_factory=lambda: _env("QDRANT_API_KEY"))
    qdrant_path: Path = field(
        default_factory=lambda: _path("QDRANT_PATH", PROJECT_ROOT / "data/qdrant")
    )
    collection_name: str = field(default_factory=lambda: _env("QDRANT_COLLECTION", "coc_tunisie"))

    # --- Chat history (Streamlit) ----------------------------------------
    conversations_dir: Path = field(
        default_factory=lambda: _path("CONVERSATIONS_DIR", PROJECT_ROOT / "data/conversations")
    )

    # --- Retrieval --------------------------------------------------------
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    # Multilingual cross-encoder used to rerank the dense candidates
    # ("none" disables reranking).
    reranker_model: str | None = field(
        default_factory=lambda: None
        if (_env("RERANKER_MODEL", "") or "").lower() == "none"
        else _env("RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    )
    rerank_candidates: int = field(default_factory=lambda: int(_env("RERANK_CANDIDATES", "20")))
    # Evidence is "weak" when the best reranker score (logit) is below this value,
    # or, without reranker, when the best cosine score is below MIN_RELEVANCE_SCORE.
    # See docs/evaluation.md for how these values were chosen and their limits.
    min_rerank_score: float = field(default_factory=lambda: float(_env("MIN_RERANK_SCORE", "-1.0")))
    min_relevance_score: float = field(
        default_factory=lambda: float(_env("MIN_RELEVANCE_SCORE", "0.80"))
    )

    # --- LLM --------------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: (_env("LLM_PROVIDER", "groq") or "groq").lower())
    llm_model: str | None = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0")))
    openai_base_url: str | None = field(default_factory=lambda: _env("OPENAI_BASE_URL"))
    max_tool_rounds: int = field(default_factory=lambda: int(_env("MAX_TOOL_ROUNDS", "3")))
    # Estimated input-token budget per LLM request. Groq's free tier allows about
    # 7,000 input tokens per minute for most models: keep a margin.
    llm_max_input_tokens: int = field(default_factory=lambda: int(_env("LLM_MAX_INPUT_TOKENS", "4500")))
    # Maximum answer length (Groq free tier: ~1,000 output tokens per minute).
    llm_max_output_tokens: int = field(default_factory=lambda: int(_env("LLM_MAX_OUTPUT_TOKENS", "900")))

    @property
    def articles_path(self) -> Path:
        return self.processed_dir / "articles.jsonl"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"


def get_settings() -> Settings:
    return Settings()
