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
dataset, which has only 4 out-of-scope questions, so these rates are optimistic.** Section 2.1
measures the threshold on questions that were not used to choose it.

### 2.1 Held-out validation (`data/eval/eval_heldout.jsonl`)

To measure the threshold without bias, a second set was written *after* the threshold was fixed
and was never used to tune anything. The thresholds in `.env` (−1.0 for the reranker, 0.80 for
the cosine) are applied unchanged.

* 22 in-scope questions (h01–h22). None of their expected articles appears in the first set.
  Each expected article was read in the corpus and checked to exist and be in force.
* 15 out-of-scope questions (o01–o15): criminal procedure, nationality, minimum wage, inheritance,
  marriage age, traffic offences, trademarks, corporate tax, maternity leave, asylum, parking
  fines, presidential term, harassment, building permits, adoption. Topics that the COC partly
  covers (dismissal, companies) were left out on purpose.

Command: `python scripts/run_retrieval_benchmark.py --eval-set data/eval/eval_heldout.jsonl --name heldout`.
Outputs: `results/retrieval_benchmark_heldout.json` and `.csv`.

Detection results on the held-out set (95 % Wilson intervals in brackets):

| Signal | Threshold | Out-of-scope flagged | In-scope false alarms |
|---|---|---|---|
| E5 cosine | 0.80 | 1 / 15 | 0 / 22 |
| Reranker logit | −1.0 | **13 / 15 = 87 %** [62 %–96 %] | **1 / 22 = 4.5 %** [0.8 %–22 %] |

For comparison, on the first set the reranker flagged 4 / 4 [51 %–100 %] with 5 / 35 = 14 %
false alarms [6 %–29 %].

* The two missed questions are o10 (asylum, top score 0.45) and o14 (building permit, −0.53).
  Several detected questions sit just under the threshold (−1.43 for marriage age, −1.59 for
  inheritance), so the margin is thin.
* The false alarm is h04 (impossible object, art. 64, top score −2.05).
* In the application this score is not the only safeguard: the LLM is told to answer
  "Informations insuffisantes" when the articles do not fit, and the citation checks run
  afterwards.
* The intervals are wide: 15 and 22 questions are enough to confirm the order of magnitude,
  not a precise rate.

Retrieval quality on the held-out set confirms the main benchmark:

| System | MRR | R@1 | R@5 | R@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.470 | 0.318 | 0.682 | 0.818 | 0.553 |
| Hybrid RRF | 0.736 | 0.636 | 0.818 | 1.000 | 0.797 |
| Dense E5 + Qdrant | 0.766 | 0.682 | 0.864 | 0.955 | 0.811 |
| **Dense + rerank** | **0.871** | **0.818** | **0.909** | 0.955 | **0.892** |

Misses with dense + rerank: h04 (art. 64, absent from the top 10; neighbouring articles 65–67
are found) and h10 (compensation, art. 369 at rank 6, behind other compensation articles 374–381).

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

### 3.1 Run on a random sample

The Groq free tier allows 100 requests per day and per model; an answer takes 2 to 4 calls and
RAGAS about 4 judge calls per answer. The benchmark was therefore run on a **sample of 18
questions**: 14 in-scope questions drawn at random with a fixed seed (42), plus the 4
out-of-scope ones.

```
python scripts/run_generation_benchmark.py --sample 14 --seed 42 --judge-model openai/gpt-oss-120b --workers 1
```

Sampled ids: q02, q03, q04, q05, q08, q14, q16, q18, q19, q22, q24, q29, q33, q35 + q36–q39.

* Answering model: `qwen/qwen3.8-27b` (Groq), the application's configuration.
* **RAGAS judge: `openai/gpt-oss-120b`**, a different model, so the system does not grade itself.
* Answer Relevancy runs with `strictness=1` (one generated question per answer instead of 3),
  because Groq refuses several completions per request (`n > 1`).

Incidents during the run, fixed and rerun with `--ids` / `--ragas-metrics` (results are merged):

* q37 failed: in its second round the model emitted a malformed tool call, refused by Groq
  (400 `tool_use_failed`). The agent now recovers: it keeps the articles already retrieved and
  asks for a final answer without tools (test `test_malformed_tool_call_in_later_round_still_gives_an_answer`).
  q37 was then rerun alone.
* Answer Relevancy failed for every answer because of `n = 3`; recomputed with `strictness=1`.
* Faithfulness for q18 failed (the judge ran out of output tokens); recomputed with a larger
  token limit for the judge (4,096).

### 3.2 Results (`results/generation_benchmark.json`, `results/ragas_scores.csv`)

Deterministic metrics (18 answers, 0 errors):

| Metric | Value |
|---|---|
| Expected article retrieved by the agent (in-scope) | 13 / 14 = 92.9 % |
| Expected article cited and verified (in-scope) | 13 / 14 = 92.9 % |
| Citation precision (verified / cited, averaged per answer) | 97.2 % (59 of 60 citations overall) |
| Answers with an unverified citation | 1 / 18 (q37) |
| Out-of-scope questions flagged insufficient | 4 / 4 |
| In-scope questions flagged insufficient | 3 / 14 = 21 % |
| Mean tool calls per question | 1.28 |
| Mean latency | 23.3 s |

RAGAS (14 in-scope answers, all scored):

| Metric | Mean | Range |
|---|---|---|
| Faithfulness | **0.745** | 0.556 – 0.923 |
| Answer Relevancy | **0.887** | 0.855 – 0.936 |
| Context Recall | **0.893** | 0.0 (q35) – 1.0 |

Reading the results:

* **Citations are reliable**: 13 of 14 answers cite the expected article, and every citation of an
  in-scope answer was verified.
* **The one unverified citation is a real catch**: for q37 (divorce, out of scope) the model
  correctly refused, but quoted "articles 29 et suivants" of the Code du statut personnel from its
  own memory. The citation check flagged it.
* **The miss is q35** (sale with right of redemption, repealed range 684–699). The search did not
  return the repeal note; the model answered "Informations insuffisantes" instead of inventing,
  and Context Recall is 0 for that question.
* **The 3 in-scope warnings** are q03 and q08, which are correct answers flagged by the −1.0
  reranker threshold (false alarms, both already among the 5 false alarms of the retrieval
  benchmark), and q35 above.
* **Faithfulness is the lowest score.** The two lowest answers (q08: 0.556, q02: 0.571) were
  read: their citations are correct and their content matches the articles. What the judge
  cannot find in the articles is mostly the mandatory closing disclaimer ("ne constitue pas un
  avis juridique… édition 2005") and explanatory paraphrases. This explanation comes from reading
  these answers; it was not measured on every statement.

Limits: 14 in-scope answers give an indication, not a precise estimate. The full set can be run
when the quota allows (`python scripts/run_generation_benchmark.py --judge-model openai/gpt-oss-120b --workers 1`).

## 4. Multilingual questions (`data/eval/eval_multilingual.jsonl`)

The set has 30 items: the held-out questions h01, h02, h04–h08 (in scope) and o01, o03, o14 (out
of scope), each in French, English and Arabic. The English and Arabic versions were translated
for this check; they are not official translations.

### 4.1 Retrieval without LLM (`results/multilingual_retrieval.json`)

Each question is sent as is to the retriever, with dense search and reranking. Command:
`python scripts/run_multilingual_check.py --retrieval`.

| Language | Expected article rank 1 | Top 5 | Top 10 | In-scope flagged weak | Out-of-scope flagged |
|---|---|---|---|---|---|
| French | 5 / 7 | 6 / 7 | 6 / 7 | 1 / 7 | 2 / 3 |
| English | 6 / 7 | 6 / 7 | 6 / 7 | 0 / 7 | 2 / 3 |
| Arabic | 1 / 7 | 2 / 7 | 2 / 7 | 2 / 7 | 2 / 3 |

The multilingual models handle English against the French corpus about as well as French, but
not Arabic. The model therefore always searches in French. The relevance check uses the
question itself for English, and the model's first French search for Arabic.

### 4.2 Full assistant (`results/multilingual_check_run1.json`, `_run2.json`)

Command: `python scripts/run_multilingual_check.py --ids <ids> --pause 20 --name <run>`. The Groq
quota limited this to 11 answers.

**Run 1: 8 questions** (h01/h07/h08 in English; h01/h04/h05/o01 in Arabic; h06 in French)
- Language detected and answer written in it: 8 / 8.
- All searches in French: 8 / 8.
- Expected article retrieved and cited: 7 / 7.
- Unverified citations: 0.
- Answers with 2–3 suggestions in the right language: 8 / 8.
- o01-ar refused.
- Two in-scope answers flagged as insufficient: h08-en and h01-ar. Both answers were correct and
  cited the expected article. The relevance check had run on the model's keyword query, which
  scores lower than a full question.

**Changes after run 1:**
- English is checked on the question itself.
- The prompt asks for the full French question as the first search.

**Run 2: 3 Arabic questions** (h01, h04, o01)
- 3 / 3 in Arabic; expected article cited 2 / 2.
- No false alarm; o01 refused.
- The model still wrote keyword queries, so the Arabic relevance check stays less reliable than
  the French one.

Reading the answers:
- Quoted article passages were kept in French, in quotation marks, then explained in the
  answer language.
- Article numbers stayed in 0–9 digits.

## 5. Source verification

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
