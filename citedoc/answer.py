import re
from dataclasses import dataclass, field
from .index import tokenize

REFUSAL = "Not found in the provided documents."

@dataclass
class Answer:
    text: str
    refused: bool
    citations: list = field(default_factory=list)  # (doc, start, end)
    score: float = 0.0
    coverage: float = 0.0
    also_see: list = field(default_factory=list)  # other top-ranked passages (doc, start, end)

def sentences(text):
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?:])\s+", flat) if len(s.split()) >= 4]

def answer(index, question, k=3, min_cov=0.6, min_score=4.0, n_sent=2, rerank_k=8, lam=0.2, rare_cov=0.0, rare_T=3.0):
    hits = index.search(question, k=max(k, rerank_k))
    if not hits:
        return Answer(REFUSAL, True)
    score, top = hits[0]
    cov = index.coverage(question, top)
    if cov < min_cov or score < min_score or index.rare_coverage(question, top, rare_T) < rare_cov:
        return Answer(REFUSAL, True, [], score, cov)
    q = set(tokenize(question))
    # rerank across top candidates: best sentence idf-overlap (+ small bm25 prior)
    top_bm25 = hits[0][0]
    cands = []
    for bm, ch in hits:
        for sent in sentences(ch.text):
            ov = q & set(tokenize(sent))
            if ov:
                ov_score = sum(index.idf.get(w, 0.0) for w in ov) / (sum(index.idf.get(w, 0.0) for w in q) or 1e-9)
                cands.append((ov_score + lam * bm / top_bm25, sent, ch))
    if not cands:
        return Answer(REFUSAL, True, [], score, cov)
    cands.sort(key=lambda c: -c[0])
    best_ch = cands[0][2]
    pick = [c[1] for c in cands if c[2] is best_ch][:n_sent]
    body = " ".join(pick) + f" [{best_ch.doc}:{best_ch.start}-{best_ch.end}]"
    also = []
    for _, ch in hits[:k]:
        t = (ch.doc, ch.start, ch.end)
        if ch is not best_ch and t not in also:
            also.append(t)
    return Answer(body, False, [(best_ch.doc, best_ch.start, best_ch.end)], score, cov, also[: k - 1])
