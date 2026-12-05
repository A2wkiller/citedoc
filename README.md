# citedoc

Ask questions of a folder of text documents. Every answer carries a citation (`file:first-last line`), and when the documents do not contain the answer, it says so instead of guessing.

Pure Python, no network, no API key. Retrieval is BM25 with a light stemmer; the answer is an extractive pick of the best-matching sentences. A refusal gate (idf-weighted query coverage plus a minimum BM25 score) decides when to say "Not found in the provided documents."

This is a retrieval baseline, not an LLM. The `answer()` function is the one place to plug in a generator; the citation and refusal logic stay the same.

```
python -m citedoc.cli data/docs "What is the maximum line length in PEP 8?" --min-cov 0.4 --min-score 10
```

The CLI prints the cited answer plus an `Also see:` line with the next-best passages.

## Evaluation (measured, `python eval/run_eval.py`)

Corpus: 8 Python Enhancement Proposals (PEP 8, 20, 257, 484, 498, 572, 585, 634; PEP text is public domain), 498 chunks (455 with `--mode sections`).
Questions: 65 hand-written ones in `eval/questions.json`. Answerable questions have a gold document and a gold phrase that must appear in the cited chunk; unanswerable ones have no support in the corpus. Splits: `dev` and `test` (used together as the tuning pool for thresholds and the rerank weight) and `test2`, 20 questions written afterwards and never used for tuning.

Current default (rerank across the top 8 passages, `min_cov=0.4`, `min_score=10`, `lam=0.8`):

| Split | Answerable: best citation holds the gold phrase | Unanswerable: correctly refused |
|---|---|---|
| dev | 6 of 15 | 7 of 7 |
| test | 11 of 16 | 7 of 7 |
| test2 (untouched) | 7 of 14 | 6 of 6 |

On test2, the gold phrase is in the best citation or one of the two "also see" passages for 12 of 14 answerable questions (2 were wrongly refused). Retrieval alone: gold in the top-1 chunk for 6 of 14, top-3 for 14 of 14.

What changed from the first version, and what did not: v1 scored 8 of 14 on test2 (0.57). Sentence reranking scored 7 of 14, section-aware chunking (`--mode sections`) scored 10 of 14 on test2 but was worse on the tuning pool (13 of 31 vs 17 of 31), so neither is a demonstrated gain; at this sample size the differences are noise. The change that does help users is the "also see" list of the next-best passages, which turns a 50% exact-hit into 86% of questions with the gold passage visible. No change here replaces the need for a stronger reader.

Caveats: small author-written question set, so one question is 5 to 7 points. Gold-phrase matching is a proxy for correctness, not a human judgment. No LLM generator is used or tested; sentence selection is the weak part and a reranker or an LLM reading the top passages is the obvious next step.


## Optional LLM reader (measured)

`citedoc/reader.py` sends the top 3 passages to a model on Groq's free tier (`openai/gpt-oss-20b`, temperature 0) and asks for an answer plus the number of the passage it came from, or `null` if the passages do not answer. The same lexical gate runs first, so clearly unrelated questions never reach the model. The API key is read only from the `GROQ_API_KEY` environment variable; nothing is stored, logged or written to files.

```
export GROQ_API_KEY=...   # your own key
python eval/run_llm_eval.py test2 test
```

| Split | Extractive default | With LLM reader | Unanswerable refused (reader) |
|---|---|---|---|
| test2 (untouched, 14 answerable) | 7 / 14 | 11 / 14 | 6 / 6 |
| test (16 answerable; part of the pool used to set the lexical gate) | 11 / 16 | 13 / 16 | 7 / 7 |

Same grading as above (the cited passage must contain the gold phrase). One run each, so model nondeterminism is not measured; the question sets are still small and hand-written. This does not measure whether the sentence the model wrote is faithful to the passage, only that it picked the right source.

## Larger check on real code (auto-generated questions)

`python eval/run_stdlib_eval.py` builds 150 questions from the first sentence of real Python stdlib function docstrings (corpus: 152 stdlib files, 6,020 chunks; gold = the defining file) plus 40 questions from third-party package docstrings (pytest, pip) that are not in the corpus. Auto-generated questions share vocabulary with the source, so retrieval scores are optimistic.

| | hit@1 | hit@3 |
|---|---|---|
| naive word-overlap baseline | 0.960 | 0.980 |
| BM25 (citedoc) | 0.993 | 1.000 |

The refusal gate (`min_cov=0.4`, `min_score=10`, set on the small PEP set) answered 149 of 150 in-corpus questions but refused only 14 of 40 (35%) third-party questions. Programming docstrings share a lot of everyday vocabulary, so the lexical gate is weak here; an LLM reader or an embedding-based gate is needed for that case.


## Refusal-gate study on real code (`eval/gate_study.py`)

The lexical gate refused only 35% of off-corpus code-doc questions. I added an optional rare-term check (`answer(..., rare_cov=0.67, rare_T=3.0, min_score=14)`): a question is refused unless the best passage contains at least that share of the question's rare terms. Thresholds were chosen on a dev draw (60 answerable, 40 off-corpus) and reported on a disjoint test draw (150 answerable, 40 off-corpus) from the same stdlib corpus. The first version of this study had overlapping draws; that was caught and fixed before these numbers.

| Test draw | Answered in-corpus | Refused off-corpus |
|---|---|---|
| old gate (cov 0.4, score 10) | 0.993 | 0.350 |
| rare-term gate | 0.987 | 0.950 |

It does not transfer: on the hand-written PEP questions, which paraphrase the source instead of reusing its words, the same style of gate over-refuses (for example 2 of 14 answerable test2 questions answered). So `rare_cov` is off by default (0.0). Use it for questions that reuse the corpus vocabulary, such as code search, and not for free-form natural questions. An LLM reader reading the top passages is the other option; its refusal rate on off-corpus code questions was not measured (the run timed out).

## Tests

```
pip install pytest && pytest -q
```

## License

MIT. Idea inspired by cited-answer document Q&A projects in public project galleries; no code was copied.
