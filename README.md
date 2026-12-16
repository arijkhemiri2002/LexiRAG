# LexiRAG — Tunisian Legal Assistant

LexiRAG is a multilingual legal assistant that answers questions about the **Tunisian Code of Obligations and Contracts (COC)** using Retrieval-Augmented Generation (RAG).

It retrieves relevant legal articles, generates answers grounded in the source documents, verifies citations, and indicates when the available evidence is insufficient.

## Features

- **Multilingual interaction:** automatic language detection and answers in French, English, or Modern Standard Arabic.
- **Legal retrieval:** semantic search using multilingual embeddings, Qdrant, and cross-encoder reranking.
- **Grounded answers:** responses based on retrieved legal articles, with article references and original French excerpts.
- **Citation verification:** checks cited article numbers against the legal corpus.
- **Insufficient-evidence detection:** identifies questions that cannot be reliably answered from the available documents.
- **MCP integration:** exposes legal search and article lookup tools through an MCP server.
- **Conversation management:** saved conversations, history, and follow-up question suggestions.
- **Evaluation:** retrieval metrics, RAGAS, citation verification, and abstention evaluation.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Interface | Streamlit |
| RAG framework | LangChain |
| LLM | Groq / OpenAI-compatible API |
| Embeddings | `intfloat/multilingual-e5-small` |
| Vector database | Qdrant |
| Reranking | Multilingual cross-encoder |
| Tool integration | Model Context Protocol (MCP) |
| Evaluation | RAGAS, Recall@K, Precision@K, MRR, nDCG |
| Testing | Pytest |

## Legal Data Source

The knowledge base uses the French edition of the Tunisian Code of Obligations and Contracts, consolidated under Law No. 2005-87.

- **Source:** [WIPO Lex — TN034](https://www.wipo.int/wipolex/fr/legislation/details/8186)
- **Cross-check:** [Jurisite Tunisie](https://www.jurisitetunisie.com/tunisie/codes/coc/menu.html)

The extracted articles were compared against the independent Jurisite edition.

**Legal limitation:** the corpus reflects the 2005 consolidated edition and does not include subsequent amendments. LexiRAG is an educational information tool, not a substitute for professional legal advice.

## Architecture

```text
                 User Question
                       |
                       v
                Streamlit Interface
                       |
                       v
                LangChain Agent
                       |
                 MCP Tool Calling
                       |
                       v
                 MCP Server
                       |
                       v
              Legal Retrieval System
                /            \
          Qdrant Search   Article Lookup
                |
                v
         Cross-Encoder Reranking
                |
                v
          Relevant Legal Articles
                |
                v
           LLM Answer Generation
                |
                v
       Citation & Evidence Validation
                |
                v
             Final Answer
```

The indexing pipeline extracts and processes the legal PDF, splits it into article-based chunks, generates embeddings, and stores them in Qdrant.

## Installation

### Requirements

- Python 3.12
- Docker and Docker Compose
- A Groq API key or an OpenAI-compatible API key

### 1. Clone the repository

```bash
git clone https://github.com/arijkhemiri2002/LexiRAG.git
cd LexiRAG
```

### 2. Set up the environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Configure your API key and Qdrant connection in `.env`.

```env
GROQ_API_KEY=your_api_key
QDRANT_URL=http://localhost:6333
```

### 4. Start Qdrant

```bash
docker compose up -d
```

### 5. Build the legal index

```bash
python scripts/download_sources.py
python scripts/build_index.py
```

### 6. Launch LexiRAG

```bash
streamlit run app/streamlit_app.py
```

Open the local Streamlit URL displayed in the terminal.

## Evaluation

LexiRAG is evaluated through retrieval benchmarks, generation quality metrics, citation verification, and out-of-scope question handling.

### Retrieval performance

Results on the initial evaluation set:

| Retrieval method | MRR | Recall@5 | nDCG@10 |
|---|---:|---:|---:|
| BM25 | 0.546 | 0.671 | 0.601 |
| Hybrid RRF | 0.708 | 0.814 | 0.753 |
| Dense E5 + Qdrant | 0.795 | 0.871 | 0.810 |
| **Dense + Reranking** | **0.848** | **0.886** | **0.840** |

### Generation performance

RAGAS evaluation on a sample of 18 questions:

| Metric | Score |
|---|---:|
| Faithfulness | 0.745 |
| Answer Relevancy | 0.887 |
| Context Recall | 0.893 |
| Citation precision | 97.2% |

Additional evaluation results, including held-out retrieval and multilingual checks, are available in `results/` and documented in [docs/evaluation.md](docs/evaluation.md).

## Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Run tests excluding integration tests:

```bash
python -m pytest -m "not integration"
```

## Project Structure

```text
LexiRAG/
├── app/                  # Streamlit interface
├── data/
│   ├── raw/              # Source documents
│   ├── processed/        # Extracted legal articles
│   └── eval/             # Evaluation datasets
├── docs/                 # Architecture and evaluation
├── results/              # Benchmark results
├── scripts/              # Indexing and evaluation scripts
├── src/
│   ├── ingestion/        # PDF processing
│   ├── retrieval/        # Embeddings and retrieval
│   ├── generation/       # LLM, prompts and citations
│   ├── mcp_server/       # MCP tools
│   └── evaluation/       # Evaluation metrics
└── tests/                # Automated tests
```

## Documentation

- [Architecture](docs/architecture.md)
- [Evaluation](docs/evaluation.md)

---

**LexiRAG** — Making Tunisian contract law more accessible through AI.
