# citedoc

Ask questions of a folder of text documents. Every answer carries a citation (`file:first-last line`), and when the documents do not contain the answer, it says so instead of guessing.

Pure Python, no network, no API key. Retrieval is BM25 with a light stemmer; the answer is an extractive pick of the best-matching sentences. A refusal gate (idf-weighted query coverage plus a minimum BM25 score) decides when to say "Not found in the provided documents."

This is a retrieval baseline, not an LLM. The `answer()` function is the one place to plug in a generator; the citation and refusal logic stay the same.

```
python -m citedoc.cli data/docs "What is the maximum line length in PEP 8?" --min-cov 0.4 --min-score 10
```

## Evaluation (measured, `python eval/run_eval.py`)

Corpus: 8 Python Enhancement Proposals (PEP 8, 20, 257, 484, 498, 572, 585, 634; PEP text is public domain), 498 chunks.
Questions: 45 hand-written ones in `eval/questions.json`, split into dev (tuning) and test (held out). Answerable questions have a gold document and a gold phrase that must appear in the cited chunk. Unanswerable questions have no support in the corpus.

Thresholds were picked by grid search on the dev split only (`min_cov=0.4`, `min_score=10`).

| Split | Answerable: correct citation | Unanswerable: correctly refused |
|---|---|---|
| dev | 5 of 15 (0.33) | 7 of 7 |
| test | 10 of 16 (0.62) | 7 of 7 |

Test split details: 10 correct, 3 cited the wrong document, 1 right document but the gold phrase not in the cited chunk, 2 wrongly refused. Retrieval alone: the gold phrase is in the top-1 chunk for 9 of 16 test questions and in the top-3 for 16 of 16. Without the refusal gate the test score is 0.69 on answerable questions but 0.14 refusals (1 of 7), so the gate trades some recall for not answering unrelated questions.

Caveats: the question set is small and written by the repo author, so the numbers are noisy (one question is about 6 points on the test split). Dev is lower than test, which shows the variance. Sentence selection is the weak part: top-3 retrieval is perfect, so a reranker or an LLM reading the top chunks is the obvious next step. Gold-phrase matching is a proxy for answer correctness, not a human judgment.

## Tests

```
pip install pytest && pytest -q
```

## License

MIT. Idea inspired by cited-answer document Q&A projects in public project galleries; no code was copied.
