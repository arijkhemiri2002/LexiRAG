# LexiRAG – Architecture

## 1. Overview

LexiRAG has two pipelines: an **offline ingestion** pipeline that turns the official PDF into a
Qdrant index, and an **online question-answering** pipeline in which an LLM uses MCP tools to
search that index.

```
OFFLINE
 tn034fr.pdf ─▶ pdf_loader ─▶ parser ─▶ chunking ─▶ embeddings (E5) ─▶ Qdrant
               (PyMuPDF,      (articles,   (LangChain    "passage: ..."     collection
                cleaning)      hierarchy)   Documents)                      coc_tunisie

ONLINE
 user ─▶ Streamlit / CLI ─▶ LegalAssistant ──bind_tools──▶ chat model (Groq / OpenAI-compatible)
                                 │  ▲
                     tool calls  ▼  │ ToolMessages
                            MCPToolClient ══ stdio ══▶ MCP server ─▶ LegalRetriever ─▶ Qdrant
                                                                       └▶ cross-encoder rerank
```

## 2. Ingestion (`src/ingestion/`)

| Step | Module | Details |
|---|---|---|
| Load | `pdf_loader.load_pdf_pages` | PyMuPDF text extraction, page by page. Fails with a clear error if the file is missing, is not a PDF, or has no text layer (a scanned file would need OCR). |
| Clean | `pdf_loader` | Unicode NFC, typographic quotes and non-breaking spaces normalised. Footnotes are detected by the separator line the PDF renders as a row of spaces, then removed from the body (kept in `footnotes.jsonl`). Hard-wrapped lines are re-flowed; a hyphen at line end is kept, because in this source it always belongs to a compound word ("dommages-intérêts"). |
| Parse | `parser.parse_articles` | A state machine over the lines, starting at "LIVRE PREMIER" so the preface and the promulgation law are skipped. Headings must match the whole line (LIVRE / TITRE / Chapitre / Section, plus lettered sub-headings such as "A. De…"), so references inside the text such as "chapitre II du titre…" are not mistaken for headings. Article headers (`Article 93 bis (ajouté par la loi …)`) carry an amendment note that may span several lines. An article number must be strictly increasing: a line such as "Article 45 ci-dessus" inside the text is never taken as a header. Repealed ranges such as "(les articles 684 à 699 inclus ont été abrogés …)" become their own records. |
| Coverage check | `ParseResult.coverage_report` | Every number from 1 to 1632 must be either parsed or inside a repealed range. This check is what revealed the source typo "Article1446" (no space), which the header pattern now accepts. |
| Chunk | `chunking.build_documents` | **One article = one chunk**, since the article is the unit that is cited and evaluated. The 7 articles longer than 1,200 characters are split by `RecursiveCharacterTextSplitter` (overlap 150), and each piece keeps the article's metadata. The indexed text is prefixed with "Article N du Code des obligations et des contrats" and the article's position in the hierarchy, because headings such as "De la vente" carry meaning that helps retrieval. |

Chunk metadata includes `chunk_id`, `article_id`, `article_number`, `status` (in force / repealed),
`note`, `livre`, `titre`, `chapitre`, `section`, `hierarchy`, `page_start`, `page_end`, `source`
and `source_url`. Together these give each hit its citation, for example: *Article 242 du Code
des obligations et des contrats (p. 38, édition officielle 2005)*.

## 3. Retrieval (`src/retrieval/`)

* **Embeddings:** `intfloat/multilingual-e5-small` (384 dimensions), wrapped as a LangChain
  `Embeddings` class. E5 was trained with the prefixes `query: ` and `passage: ` and loses
  accuracy without them, so the wrapper adds them. Vectors are L2-normalised.
* **Qdrant:** a cosine collection with deterministic point IDs (UUIDv5 of the `chunk_id`), so
  re-indexing is idempotent. It runs in embedded local mode by default, or on a server if
  `QDRANT_URL` is set.
* **`LegalRetriever.search`:**
  1. *Exact references.* If the question names an article ("article 242", "art. 93 bis"), the
     article is fetched by a payload filter and ranked first. Embeddings handle numbers poorly.
     A number inside a repealed range returns the repeal note.
  2. *Dense candidates.* The top 20 are retrieved from Qdrant and de-duplicated per article.
  3. *Reranking.* The multilingual cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
     reorders the candidates. In the benchmark this raised MRR from 0.795 to 0.848, and it also
     gives a usable relevance signal.
* **Weak evidence:** there is no exact hit and the best reranker score is below
  `MIN_RERANK_SCORE` (or, with reranking disabled, the best cosine score is below
  `MIN_RELEVANCE_SCORE`). E5 cosine scores are compressed between about 0.79 and 0.88 and did not
  separate out-of-scope questions in the benchmark; reranker logits did (docs/evaluation.md).
* `lexical.py` (BM25 and RRF fusion) serves only as a benchmark baseline. Hybrid fusion did
  worse than dense retrieval alone on this dataset, so the application does not use it.

## 4. MCP server (`src/mcp_server/server.py`)

The server is built on FastMCP from the official MCP Python SDK and exposes two tools:

| Tool | Input | Output |
|---|---|---|
| `search_legal_articles` | `query: str`, `top_k: int = 5` (1–10) | `{query, evidence_is_weak, articles: [{article_id, citation, text, hierarchy, status, note, score, rerank_score, match_type, page_start, page_end, source_url}]}` |
| `get_article` | `article_id: str` ("242", "93 bis", "premier") | `{found, article}`; for a long article the chunks are merged |

* **Transport:** stdio by default (used by the application); `streamable-http` and `sse` are
  available for other clients, such as MCP Inspector.
* **Model loading:** the embedding model and the reranker are loaded **before** the server starts
  serving, which takes 15–60 s on CPU. This keeps the first tool call from hitting the client's
  timeout; an early version failed that way.
* **Error handling:** a tool never crashes the server. On failure it returns
  `{"error": …, "evidence_is_weak": true}`, so the LLM can report the problem.
* **Logging:** all logs go to stderr, because stdout carries the protocol.

## 5. Generation (`src/generation/`)

* **`mcp_client.MCPToolClient`:** the MCP SDK is asynchronous, but Streamlit and the CLI are
  synchronous. The client therefore runs an event loop in a background thread and keeps **one
  stdio session open**, so the server and its models load only once. The stdio and session
  contexts are entered and exited inside a single task, as anyio requires. Tools are converted
  to LangChain tools with `langchain-mcp-adapters.load_mcp_tools`.
* **`llm.get_chat_model`:** uses Groq (`ChatGroq`, default `qwen/qwen3.8-27b`) or any
  OpenAI-compatible API (`ChatOpenAI` with `OPENAI_BASE_URL`). Both support native tool calling.
  If the key is missing, it raises a clear `LLMConfigError`.
* **`agent.LegalAssistant.ask`:** a plain loop; no LangGraph, as the brief asked.
  1. `llm.bind_tools(tools, tool_choice="search_legal_articles")` on the first round, so **every
     answer starts with an actual MCP search** and the model cannot answer from memory.
  2. Each `tool_call` is executed on the MCP server. The result is normalised to a JSON string
     (some providers reject content-block lists) and returned as a `ToolMessage`.
  3. On later rounds the model chooses freely: search again, `get_article` for a referenced
     article, or answer. The number of rounds is bounded (`MAX_TOOL_ROUNDS`); after that, an
     answer is requested without tools.
  4. **Post-checks:**
     * `citations.verify_citations` extracts every "article N" from the answer, including
       enumerations such as "articles 5, 6 et 7", and checks each one against the articles the
       tools returned. An article that lies inside a retrieved repealed range counts as verified.
     * `insufficient_evidence` is set when any of the following holds:
       - no article was found;
       - every search reported weak evidence;
       - the model wrote the "Informations insuffisantes" marker;
       - the answer cites no retrieved article;
       - the answer cites an article that was not retrieved.
* **Prompt (`prompts.py`):** answer only from tool results; cite as "(article N du COC)"; never
  cite an article that was not retrieved; begin with "Informations insuffisantes :" when the
  articles do not answer the question; mention repealed articles; answer in French; end with a
  disclaimer (not legal advice, 2005 edition); then a `SUGGESTIONS` line followed by 2 or 3
  follow-up questions, which `split_suggestions` removes from the answer and returns separately.
* **Languages (`language.py`, `prompts.build_system_prompt`):**
  - `detect_language` is rule-based, with no dependency. Arabic is recognised by its script;
    French or English by frequent words. When in doubt, it returns French.
  - French questions get the original prompt. For English or Arabic, rules are added:
    - answer in that language, with the citation form "(Article N of the COC)" or
      "(الفصل N من مجلة الالتزامات والعقود)";
    - search in French, with the first query being the full French translation of the question;
    - keep article numbers in 0–9 digits;
    - quote article text in French, untranslated.
  - The insufficiency marker exists in each language.
  - The citation checker also reads Arabic references ("الفصل 242", "الفصول 5 و7", "93 مكرر")
    and Eastern Arabic digits.
  - The relevance check runs on the question for French and English. For Arabic, it runs on the
    model's first French search: Arabic questions sent as is score poorly against the French
    corpus (`results/multilingual_retrieval.json`).

## 6. Interface (`app/streamlit_app.py`)

* The current chat is kept in `st.session_state`. The last 2 exchanges are passed to the LLM as
  context (memory for follow-up questions), and the sources of earlier answers count as
  retrieved when citations are checked.
* Look and feel: theme in `.streamlit/config.toml`, styles in `app/style.css`. An empty
  conversation shows a welcome panel with corpus figures and example questions; each answer
  carries status chips (grounded / insufficient evidence, verified citations, articles used,
  response time).
* Each conversation is saved after every answer as one JSON file in `data/conversations/`
  (`src/conversations.py`; folder set by `CONVERSATIONS_DIR`). The sidebar lists them, most
  recent first: a click reopens a conversation and its memory, and it can be continued or
  deleted. Empty conversations are not saved.
* Each answer shows:
  - an **insufficient-evidence warning** with its reasons;
  - an error for unverified citations;
  - the cited articles;
  - an expander with every retrieved article (excerpt, position in the code, scores, status,
    source);
  - an expander with the exact MCP tool calls.
* Without an LLM key, the app switches to search-only mode, which calls the MCP tool directly.
* Arabic messages (questions detected as Arabic, answers whose `language` is `ar`) are placed in
  containers keyed `rtl_*`, laid out right-to-left by `style.css`. Article excerpts stay
  left-to-right in French. The chat input follows the direction of the text typed.
* The follow-up questions of the last answer are shown as buttons. A click asks that question.
* The MCP client is a `st.cache_resource`, so a single server process serves the whole app.

## 7. Notable trade-offs

* **Qdrant local mode** needs no infrastructure, but only one process can open the storage
  folder. The app reaches Qdrant only through the MCP server subprocess. Use `QDRANT_URL` with a
  Qdrant server for concurrent access.
* **e5-small** is fast on CPU (the full corpus is indexed in about 80 s). A larger model
  (e5-base or e5-large) could improve recall, at the cost of indexing time and RAM.
* **The reranker** adds about 1 s per search on CPU in exchange for better ranking and a usable
  relevance threshold.
