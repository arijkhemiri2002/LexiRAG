# LexiRAG

**A French-language legal RAG assistant for Tunisian contract law.**

LexiRAG is an AI-powered legal assistant that answers questions about the Tunisian Code of Obligations and Contracts (COC). It retrieves relevant legal articles, generates context-grounded answers, provides article-level citations, and indicates when the available information is insufficient.

## Features

- **Document ingestion:** PDF extraction, text processing, article parsing, and metadata management.
- **Semantic search:** Multilingual embeddings with Qdrant vector storage and cross-encoder reranking.
- **RAG pipeline:** Context-grounded answer generation using LangChain.
- **MCP integration:** Legal search tools exposed through an MCP server, enabling native LLM tool calling.
- **Source citations:** Article references and supporting excerpts in generated answers.
- **Conversation history:** Save, reopen, continue, and delete conversations.
- **Evaluation:** Retrieval metrics and RAGAS-based generation evaluation.
- **Web interface:** Interactive Streamlit application.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| RAG framework | LangChain |
| LLM | Groq / OpenAI-compatible APIs |
| Embeddings | multilingual-e5-small |
| Vector database | Qdrant |
| Reranking | Cross-encoder |
| Tool integration | MCP |
| Interface | Streamlit |
| Evaluation | RAGAS, Recall@K, Precision@K, MRR, nDCG |
| Testing | Pytest |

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
      v
MCP Tools
      |
      v
Legal Retrieval
  |           |
Qdrant     Reranker
      |
      v
Relevant Legal Articles
      |
      v
LLM Answer Generation
      |
      v
Citation Verification
      |
      v
Grounded Answer
```

## Data Source

The knowledge base is built from the French edition of the Tunisian Code of Obligations and Contracts, consolidated under Law No. 2005-87.

Source: [WIPO Lex – Tunisian Legislation](https://www.wipo.int/wipolex/fr/legislation/details/8186)

**Legal limitation:** The corpus reflects the 2005 consolidated edition and does not include subsequent amendments. LexiRAG is an informational assistant, not a substitute for professional legal advice.

## Installation

**Requirements:** Python 3.12, Docker, and a Groq or compatible LLM API key.

1. Clone the repository:

```bash
git clone https://github.com/arijkhemiri2002/LexiRAG
cd LexiRAG
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
```

3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Configure environment variables:

```bash
copy .env.example .env
```

Add your API key to `.env`.

5. Start Qdrant:

```bash
docker compose up -d
```

6. Build the vector index (first run):

```bash
python scripts/download_sources.py
python scripts/build_index.py
```

## Run the Application

```bash
python -m streamlit run app/streamlit_app.py
```

The application will be available at:

`http://localhost:8501`

## Evaluation

LexiRAG includes:

- **Retrieval evaluation:** Recall@K, Precision@K, Mean Reciprocal Rank (MRR), and nDCG.
- **Generation evaluation:** Faithfulness, Answer Relevancy, and Context Recall using RAGAS.
- **Citation and abstention checks:** Verification of cited articles and handling of insufficient evidence.

Run the retrieval benchmark:

```bash
python scripts/run_retrieval_benchmark.py
```

Run the generation benchmark:

```bash
python scripts/run_generation_benchmark.py
```

Generation evaluation requires an LLM API key.

## Tests

```bash
python -m pytest -v
```

## Project Structure

```text
LexiRAG/
├── app/             # Streamlit interface and styles
├── data/            # Legal documents and evaluation dataset
├── docs/            # Architecture and evaluation documentation
├── results/         # Benchmark results
├── scripts/         # Ingestion, indexing and evaluation scripts
├── src/
│   ├── ingestion/   # PDF processing and article extraction
│   ├── retrieval/   # Embeddings, Qdrant and reranking
│   ├── generation/  # LLM, agent and citation verification
│   ├── mcp_server/ # MCP tools
│   └── evaluation/ # Evaluation metrics
└── tests/           # Automated tests
```

---

**LexiRAG — Making Tunisian legal information easier to access through AI.**
