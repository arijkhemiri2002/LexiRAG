# LexiRAG – Evaluation

## 1. Evaluation dataset (`data/eval/eval_set.jsonl`)

The dataset has 39 questions. Each record contains `id`, `category`, `question`,
`expected_articles` and `reference_answer`.

* **35 in-scope questions** cover these areas:
  - capacity;
  - formation of contracts (offer, acceptance, correspondence);
  - defects of consent (error, fraud, violence, lesion);
  - unjust enrichment;
  - civil liability (personal act, fault, things, parents);
  - binding force and good faith;
  - default and damages;
  - force majeure;
  - joint liability;
  - novation;
  - limitation periods;
  - evidence (including electronic documents);
  - sale and latent defects;
  - lease, mandate, suretyship;
  - one repealed range (sale with right of redemption, articles 684–699).
* **4 out-of-scope questions:** criminal law, divorce, VAT and paid leave. The COC does not cover
  them, so the expected behaviour is a declaration of insufficient evidence.

How the dataset was built:

* The articles were first read in the corpus.
* Each question paraphrases an article instead of copying its wording, so the retrieval test is
  semantic.
* Each reference answer restates the article's content.
* A script checked that every expected article exists in the parsed corpus.
* Questions with two expected articles list the main one first.

Limitations: the set is small, it was written with knowledge of the corpus, and its questions are
mostly about definitions and rules. Treat its scores as indicative.

## 2. Retrieval benchmark

Command: `python scripts/run_retrieval_benchmark.py`. Outputs: `results/retrieval_benchmark.json`
(aggregates plus per-question ranks) and `results/retrieval_benchmark.csv`.

Relevance is binary and judged at the article level. Results are de-duplicated per article
before scoring (`src/evaluation/metrics.py`):

* Recall@K = |relevant ∩ top K| / |relevant|.
* Precision@K = |relevant ∩ top K| / K. With a single relevant article, Precision@5 cannot
  exceed 0.2.
* MRR is the mean of 1/rank of the first relevant article (cut at rank 10).
* nDCG@K = DCG / IDCG, with gains 1/log2(rank + 1).

Results:

| System | MRR | R@1 | R@3 | R@5 | R@10 | P@1 | P@5 | nDCG@5 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.546 | 0.371 | 0.643 | 0.671 | 0.786 | 0.400 | 0.149 | 0.564 | 0.601 |
| Hybrid RRF | 0.708 | 0.557 | 0.786 | 0.814 | 0.929 | 0.600 | 0.177 | 0.713 | 0.753 |
| Dense E5 + Qdrant | 0.795 | 0.657 | 0.857 | 0.871 | 0.900 | 0.714 | 0.194 | 0.800 | 0.810 |
| **Dense + rerank** | **0.848** | **0.743** | **0.886** | **0.886** | 0.886 | **0.800** | 0.194 | **0.840** | **0.840** |

Precision@3, nDCG@3 and hit rates are in the JSON and CSV files.

Observations:

* Dense multilingual embeddings clearly beat BM25. The questions are paraphrased, so they share
  little vocabulary with the articles.
* RRF fusion with BM25 *reduces* top-rank quality but raises Recall@10. The application therefore
  uses dense retrieval followed by reranking.
* Remaining misses (per-question details are in the JSON):
  - q11 (*dol*, art. 56) and q12 (*lésion*, art. 60): the paraphrases use everyday words;
  - q35 (repealed range 684–699): repeal notes say little semantically, but the exact lookup
    works when the article number is given;
  - q22 and q30: the second expected article is missing from the top 5.

### Insufficient-evidence threshold

The top-1 relevance score of in-scope and out-of-scope questions, for each system:

| Signal | In-scope (min / mean) | Out-of-scope (max / mean) | Threshold | Out-of-scope flagged | In-scope false alarms |
|---|---|---|---|---|---|
| E5 cosine | 0.838 / 0.874 | 0.851 / 0.833 | 0.80 | 0 / 4 | 0 / 35 |
| Reranker logit | −3.12 / 3.93 | −1.24 / −2.11 | −1.0 | 4 / 4 | 5 / 35 |

The cosine score cannot separate the two groups because their ranges overlap. The reranker logit
can, at the cost of some false alarms. **The −1.0 threshold was chosen by looking at this same
dataset, which has only 4 out-of-scope questions, so these rates are optimistic.**

In the application, this score is only one of several signals. The LLM's own "Informations
insuffisantes" statement and the citation checks also feed the warning (docs/architecture.md §5).

## 3. Generation benchmark

Command: `python scripts/run_generation_benchmark.py [--limit N] [--skip-ragas] [--ragas-only]`.
It requires an LLM API key in `.env`.

Each question goes through the full application path: LLM, MCP tools, then post-checks.
Outputs:

* `results/generation_answers.jsonl`: every answer with its sources, tool calls and citations;
* `results/generation_benchmark.json`: aggregates;
* `results/ragas_scores.csv`: RAGAS scores per question.

Metrics:

* **RAGAS 0.4**, on in-scope questions, with the same LLM as judge:
  - *Faithfulness:* are the answer's claims supported by the retrieved contexts?
  - *Answer (Response) Relevancy:* similarity between the question and questions generated from
    the answer, using E5 with the `query:` prefix on both sides;
  - *Context Recall:* is the reference answer covered by the retrieved contexts?
* **Deterministic metrics, no judge:**
  - `expected_article_retrieved_by_agent`;
  - `expected_article_cited`: an expected article appears among the verified citations;
  - `citation_precision`: verified citations / all citations;
  - `answers_with_unverified_citations`;
  - `out_of_scope_flagged_insufficient`: correct abstentions;
  - `in_scope_flagged_insufficient`: false alarms;
  - mean number of tool calls and mean latency.

**Status:** this benchmark has **not** been run yet, because no LLM key was available during
development. No generation figures are reported here. Fill in this section from
`results/generation_benchmark.json` after running the script.

Notes for running it:

* With Groq's free tier, RAGAS can hit rate limits. The script retries (6 retries, 2 workers);
  use `--workers 1` if needed.
* Using the same model as both generator and judge introduces a bias. A different judge can be
  configured with `LLM_MODEL` together with `--ragas-only`.

## 4. Source verification

Command: `python scripts/verify_against_jurisite.py`. Output: `results/source_verification.json`.

The script compares the PDF text with the independent HTML edition on Jurisite Tunisie. On
Jurisite, superseded wordings appear struck through and amendment notes appear as pop-ups; both
are removed before comparison.

* Articles present in both sources: 1,299.
* Mean normalised similarity: 0.990 (median 1.0).
* Share of articles with similarity ≥ 0.95: 96.1 %.
* Articles below 0.9: 33. Examples:
  - article 1487 has a genuinely different wording on Jurisite;
  - some of the others come from imperfect extraction of the Jurisite pages.
