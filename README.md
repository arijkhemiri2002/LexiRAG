# LexiRAG – French-language legal assistant for Tunisian contract law

LexiRAG answers legal questions (in French, English or Arabic) using the **Tunisian Code des obligations et des
contrats (COC)**. It retrieves the relevant articles, generates an answer grounded only in
those articles, cites the exact article numbers, checks those citations and warns when the
available documents are not sufficient.

- **Corpus:** official French edition of the COC, published by the Tunisian Ministry of Justice and
  consolidated under law n° 2005-87 (PDF, 204 pages, 1,409 articles).
- **RAG:** `intfloat/multilingual-e5-small` embeddings, stored in Qdrant, then reranked by a
  multilingual cross-encoder.
- **Tool calling:** an MCP server exposes `search_legal_articles` and `get_article`. A LangChain
  chat model calls these tools natively, and every answer goes through a tool call.
- **Evaluation:** Recall@K, Precision@K, MRR and nDCG for retrieval; RAGAS plus citation and
  abstention metrics for generation.
- **Interface:** a Streamlit chat with citations, excerpts, history and insufficient-evidence
  warnings. Conversations are saved to `data/conversations/` and listed in the sidebar, where
  they can be reopened, continued or deleted. After each answer, 2 or 3 follow-up questions are
  offered as buttons.
- **Languages:** questions can be asked in French, English or Modern Standard Arabic. The language is
  detected automatically and the answer is written in it (Arabic is displayed right-to-left).
  Searches always run in French, the language of the corpus, and quoted article text stays in
  French, untranslated.

---

## 1. Data source and verification

| | |
|---|---|
| Document | *Code des Obligations et des Contrats*, edition updated and revised in accordance with law n° 2005-87 of 15 August 2005, published by the Ministère de la Justice et des Droits de l'Homme (République Tunisienne) |
| Retrieved from | WIPO Lex, record TN034: <https://www.wipo.int/wipolex/fr/legislation/details/8186> |
| Language | French (the PDF has a text layer, so no OCR is needed) |
| File | `data/raw/pdf/tn034fr.pdf`, SHA-256 `66a915c1…54659` (checked by `scripts/download_sources.py`) |
| Coverage | All article numbers from 1 to 1632 are accounted for: 1,399 articles in force, 10 individually repealed articles and 8 repealed ranges (225 numbers) (`data/processed/ingestion_report.json`) |

The source suggested in the brief, legislation.tn, could not be reached from the development
machine (connection timeout or HTTP 503).

The PDF text was **cross-checked against an independent source**, the French HTML edition on
Jurisite Tunisie (<https://www.jurisitetunisie.com/tunisie/codes/coc/menu.html>), using
`scripts/verify_against_jurisite.py`:

- 1,299 articles are present in both sources.
- Mean normalised text similarity is **0.990** (median 1.0).
- 96.1 % of articles have a similarity of at least 0.95.

Most of the 33 articles below 0.9 are cases where Jurisite words the article differently or
where my extraction of the Jurisite page is imperfect. The full list is in
`results/source_verification.json`.

> **Limitation:** the corpus is the 2005 consolidated edition. Amendments made after 2005 are
> not included. The assistant says so in its answers and in the interface. It does not provide
> legal advice.

## 2. Architecture

```
            ┌──────────────────────── Streamlit UI / CLI ───────────────────────┐
question ──▶│ LegalAssistant (LangChain chat model + bind_tools, explicit loop) │
            │   round 1: tool_choice = search_legal_articles (forced)          │
            │   rounds 2..N: model decides (search again / get_article / answer)│
            │   post-checks: citation verification, insufficient evidence      │
            └──────────────┬────────────────────────────────────────────────────┘
                           │ MCP (stdio, persistent session, langchain-mcp-adapters)
            ┌──────────────▼──────────────┐
            │ MCP server "lexirag-coc"    │  tools: search_legal_articles, get_article
            │  LegalRetriever             │
            │   exact article lookup  ────┼──▶ Qdrant payload filter
            │   dense search (E5)     ────┼──▶ Qdrant (cosine, 1,424 chunks)
            │   cross-encoder rerank      │
            └─────────────────────────────┘
Offline: PDF ─▶ PyMuPDF ─▶ cleaning ─▶ article parser (livre/titre/chapitre/section, notes,
         repealed ranges) ─▶ LangChain Documents (1 article = 1 chunk, long articles split)
         ─▶ E5 "passage:" embeddings ─▶ Qdrant
```

[docs/architecture.md](docs/architecture.md) explains each design decision, and
[docs/evaluation.md](docs/evaluation.md) describes the benchmarks.

## 3. Installation

Prerequisites: Python 3.12 and about 1.5 GB of disk space for PyTorch and the models.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set GROQ_API_KEY (or OPENAI_API_KEY + LLM_PROVIDER=openai)
```

**Qdrant in Docker (recommended).** `docker-compose.yml` starts the official image
(`qdrant/qdrant:v1.20.4`). The data is stored in the named volume `lexirag_qdrant_storage`, so it
persists across container restarts and removals:

```bash
docker compose up -d                 # start Qdrant (dashboard: http://localhost:6333/dashboard)
# in .env: QDRANT_URL=http://localhost:6333
python scripts/build_index.py        # first time only: creates the coc_tunisie collection
docker compose down                  # stop (data kept); `down -v` would delete the volume
```

Without `QDRANT_URL`, Qdrant runs in **embedded local mode** (`data/qdrant`), with no server
needed.

## 4. Usage

```bash
python scripts/download_sources.py        # 1. download and verify the official PDF
python scripts/build_index.py             # 2. parse, chunk, embed, index in Qdrant (~1-2 min on CPU)
streamlit run app/streamlit_app.py        # 3. chat interface

# Command line
python scripts/ask.py "Quel est le délai pour agir en garantie des vices cachés ?"
python scripts/ask.py --search-only "vices cachés"     # MCP tool only, no LLM key required

# MCP server on its own (e.g. for MCP Inspector or another MCP client)
python -m src.mcp_server.server                                   # stdio
python -m src.mcp_server.server --transport streamable-http --port 8765

# Benchmarks
python scripts/run_retrieval_benchmark.py      # -> results/retrieval_benchmark.{json,csv}
python scripts/run_generation_benchmark.py     # needs an LLM key -> results/generation_*.json, ragas_scores.csv
python scripts/verify_against_jurisite.py      # -> results/source_verification.json
python scripts/run_multilingual_check.py --retrieval            # no LLM -> results/multilingual_retrieval.json
python scripts/run_multilingual_check.py --ids h01-en,h01-ar    # LLM -> results/multilingual_check.json

# Tests
pytest                     # all tests (integration tests need the built index)
pytest -m "not integration"
```

When no LLM key is configured, the Streamlit app switches to **search-only mode**. It still
calls the MCP tool and shows the articles it finds, but it generates no answer.

> **Local-mode note (only without Docker):** embedded Qdrant can be opened by only one process at a time. The app and
> the CLI access it through the MCP server subprocess. Do not run `build_index.py` or the
> retrieval benchmark while the app is running, or use a Qdrant server (`QDRANT_URL`).

> **Groq free tier.** The free tier allows about 100 requests per day, 7–8k input tokens per
> minute and 1k output tokens per minute. Each question uses 2–4 LLM requests, so the assistant
> is kept within these limits: results are compacted before being sent to the model
> (`LLM_MAX_INPUT_TOKENS`), answers are capped (`LLM_MAX_OUTPUT_TOKENS`) and searches are limited
> (`MAX_TOOL_ROUNDS=3`). When the per-minute limit is reached, the client waits and retries, so an
> answer can take up to about a minute. When the daily limit is reached, a clear message is shown.

## 5. Results

### Retrieval (`results/retrieval_benchmark.json`)

These figures cover 35 in-scope questions plus 4 out-of-scope ones. Relevance is judged at the
article level.

| System | MRR | Recall@1 | Recall@5 | Recall@10 | Precision@5 | nDCG@5 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.546 | 0.371 | 0.671 | 0.786 | 0.149 | 0.564 | 0.601 |
| Hybrid RRF (dense + BM25) | 0.708 | 0.557 | 0.814 | 0.929 | 0.177 | 0.713 | 0.753 |
| Dense E5 + Qdrant | 0.795 | 0.657 | 0.871 | 0.900 | 0.194 | 0.800 | 0.810 |
| **Dense + cross-encoder rerank (used by the app)** | **0.848** | **0.743** | **0.886** | 0.886 | 0.194 | **0.840** | **0.840** |

Precision@5 is capped by the number of relevant articles: most questions have only one.

**Insufficient-evidence signal.** The top-1 reranker score separates in-scope from out-of-scope
questions much better than the cosine score does:

- At threshold −1.0, all 4 out-of-scope questions are flagged, and 5 of the 35 in-scope questions
  (14 %) are flagged wrongly.
- Cosine scores of the two groups overlap: in-scope minimum 0.838, out-of-scope maximum 0.851.

This threshold was chosen on this evaluation set. It was then checked, unchanged, on a
**held-out set** written afterwards and never used for tuning (`data/eval/eval_heldout.jsonl`:
22 in-scope questions on other articles, 15 out-of-scope questions):

- 13 of 15 out-of-scope questions flagged (87 %, 95 % interval 62–96 %);
- 1 of 22 in-scope questions flagged wrongly (4.5 %, interval 0.8–22 %);
- retrieval quality holds: MRR 0.871, Recall@5 0.909 with dense + rerank.

`python scripts/run_retrieval_benchmark.py --eval-set data/eval/eval_heldout.jsonl --name heldout`
→ `results/retrieval_benchmark_heldout.json`. Details in docs/evaluation.md §2.1.

### Generation (RAGAS, citations, abstention)

Run on a **random sample of 18 questions** (14 in-scope drawn with seed 42 + the 4 out-of-scope
ones), because the Groq free tier allows 100 requests per day. Answers by `qwen/qwen3.8-27b`;
RAGAS judged by a **different model**, `openai/gpt-oss-120b`.

| Metric | Value |
|---|---|
| RAGAS Faithfulness | 0.745 |
| RAGAS Answer Relevancy | 0.887 |
| RAGAS Context Recall | 0.893 |
| Expected article cited and verified | 13 / 14 |
| Citation precision | 97.2 % (59 of 60 citations verified) |
| Out-of-scope questions refused | 4 / 4 |
| In-scope questions wrongly flagged | 3 / 14 |

The miss is q35 (repealed range 684–699), where the model answered "Informations insuffisantes".
The only unverified citation came from an out-of-scope answer and was flagged by the checker.
Faithfulness is lowered mostly by the mandatory disclaimer and explanatory paraphrases (from
reading the lowest answers). Command, incidents and per-question reading: docs/evaluation.md §3.

### Multilingual questions (`data/eval/eval_multilingual.jsonl`)

10 held-out questions (7 in scope, 3 out of scope), each in French, English and Arabic. The
English and Arabic versions were translated for the project; they are not official translations.

Sent as is to the retriever (no LLM), the expected article is in the top 10 for 6/7 French,
6/7 English but only 2/7 Arabic questions. This is why the model must search in French.

With the full assistant (`qwen/qwen3.8-27b`, 8 questions: 3 English, 4 Arabic, 1 French):

| Check | Result |
|---|---|
| Language detected correctly | 8 / 8 |
| Answer written in the question's language | 8 / 8 |
| All searches written in French | 8 / 8 |
| Expected article retrieved and cited | 7 / 7 |
| Unverified citations | 0 |
| 2–3 follow-up questions, in the question's language | 8 / 8 |
| Out-of-scope question (Arabic) refused | 1 / 1 |
| In-scope questions wrongly flagged insufficient | 2 / 7 |

The 2 false alarms (one English, one Arabic) came from the relevance check, which ran on the
model's keyword query instead of a full question. Since then, English questions are checked as
they are, because their reranker scores match French ones (0/7 false alarms without LLM), and the
prompt asks for a full French question as the first search. A second run on 3 Arabic questions
gave no false alarm and refused the out-of-scope one (`results/multilingual_check_run2.json`).
The model still wrote keyword queries in that run, so the Arabic check remains less reliable
than the French one. Quoted articles stayed in French in every answer read.
This is a small sample: an indication, not a measurement.

## 6. Requirements checklist

Status meanings:
- ✅ **verified:** executed on the real corpus, or covered by a passing test.
- ⚠️ **implemented, not verified:** the code exists but has not been run against a real external service.

| Requirement | Status | Evidence |
|---|---|---|
| PDF loading | ✅ verified | `src/ingestion/pdf_loader.py`; official PDF loaded (204 pages) |
| Text extraction and cleaning | ✅ verified | footnote separation, typography normalisation, line re-flow; `tests/test_ingestion.py` |
| Chunking | ✅ verified | one article per chunk, long articles split (1,424 chunks); `tests/test_ingestion.py` |
| Metadata management | ✅ verified | article id, livre/titre/chapitre/section, pages, amendment note, status, source URL |
| Source tracking and citations | ✅ verified | `RetrievedArticle.citation`; citation verifier `src/generation/citations.py`; tests |
| Multilingual Sentence Transformer embeddings | ✅ verified | `intfloat/multilingual-e5-small` with query/passage prefixes |
| Qdrant vector database | ✅ verified | embedded mode, 1,424 points; `tests/test_integration.py` |
| Semantic retrieval | ✅ verified | retrieval benchmark (§5) and integration tests |
| Context-based answer generation | ✅ verified (manual runs) | `src/generation/agent.py`; real Groq runs (`qwen/qwen3.8-27b`) on in-scope, repealed and out-of-scope questions, via both the CLI and the Streamlit app |
| Citations linked to retrieved articles | ✅ verified (logic) | unverified citations are flagged (`tests/test_agent.py`) |
| MCP server with `search_legal_articles` | ✅ verified | `src/mcp_server/server.py`; real stdio server exercised in `tests/test_integration.py` |
| LLM integration through real tool calling | ✅ verified | the model issues `search_legal_articles` / `get_article` calls that run on the MCP server; if a model rejects the forced `tool_choice`, the application runs the search itself (`tests/test_agent.py`) |
| LangChain (no LangGraph) | ✅ | langchain-core, text splitters, langchain-qdrant, langchain-mcp-adapters, ChatGroq/ChatOpenAI |
| Retrieval benchmark (Recall/Precision@K, MRR, nDCG) | ✅ verified | `results/retrieval_benchmark.json` / `.csv` |
| RAGAS (Faithfulness, Answer Relevancy) | ✅ run on a sample | 18 questions (14 in-scope, random, seed 42), separate judge model; `results/generation_benchmark.json`, `results/ragas_scores.csv` |
| Evaluation dataset | ✅ | `data/eval/eval_set.jsonl`: 39 questions; held-out set `data/eval/eval_heldout.jsonl`: 37 questions, never used for tuning; expected articles checked against the corpus |
| Streamlit chat interface | ✅ verified | `tests/test_app.py` (search-only mode); also driven with the real LLM, including a follow-up question that uses the history |
| Answers, references, excerpts, history, warnings | ✅ verified (search-only mode) | same test: history, excerpts and insufficient-evidence warning |
| Saved conversations, history sidebar | ✅ verified (search-only mode) | `tests/test_app.py` (save, new conversation, reopen) and `tests/test_conversations.py` |
| Multilingual questions (FR / EN / Arabic) | ✅ verified on a sample | `src/generation/language.py`; 8 + 3 real runs (§5); `tests/test_multilingual.py`; right-to-left display in `tests/test_app.py` |
| Follow-up question suggestions | ✅ verified | parsed from the answer (`prompts.split_suggestions`); 11 / 11 real answers carried 2–3 suggestions |
| Unit tests | ✅ | 68 tests (`pytest`) |
| Environment variables for keys | ✅ | `.env.example`; no credentials in code |

## 7. Project structure

```
LexiRAG/
├── app/streamlit_app.py           # chat interface
├── data/
│   ├── raw/pdf/tn034fr.pdf        # official source (WIPO Lex)
│   ├── processed/                 # articles.jsonl, chunks.jsonl, repealed ranges, ingestion report
│   └── eval/                      # eval_set, eval_heldout, eval_multilingual (.jsonl)
├── docs/                          # architecture.md, evaluation.md
├── results/                       # benchmark outputs (JSON/CSV)
├── scripts/                       # download, build index, ask, benchmarks, source verification
├── src/
│   ├── config.py                  # settings from environment variables
│   ├── ingestion/                 # pdf_loader, parser, chunking, pipeline
│   ├── retrieval/                 # embeddings (E5), vector_store (Qdrant), retriever, lexical (BM25)
│   ├── generation/                # llm, prompts, language, mcp_client, agent, citations
│   ├── mcp_server/server.py       # MCP tools
│   └── evaluation/                # metrics, dataset, retrieval_eval, generation_eval
└── tests/
```

## 8. Known limitations

- The corpus is the 2005 edition, so later amendments are missing. Jurisite shows some wording
  differences.
- The evaluation set is small (39 questions, written from the corpus). The metrics show trends,
  not statistically robust estimates.
- Some articles are still missed by retrieval. For example, article 56 on *dol* is not found for a
  paraphrased question, and repealed ranges are poorly matched by semantic search, although exact
  references work. See the per-question details in `results/retrieval_benchmark.json`.
- The cross-encoder adds about 1 s of CPU time per search.
- Arabic questions depend on the model translating them into French for the search. If the
  model does not call the tool itself, the application searches with the Arabic question, which
  retrieves poorly. Tunisian dialect (derja) is not supported.
- The interface labels (chips, warnings, buttons) stay in French whatever the question language.
