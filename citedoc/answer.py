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

def sentences(text):
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?:])\s+", flat) if len(s.split()) >= 4]

def answer(index, question, k=3, min_cov=0.6, min_score=4.0, n_sent=2):
    hits = index.search(question, k=k)
    if not hits:
        return Answer(REFUSAL, True)
    score, top = hits[0]
    cov = index.coverage(question, top)
    if cov < min_cov or score < min_score:
        return Answer(REFUSAL, True, [], score, cov)
    q = set(tokenize(question))
    # rerank sentences across the top-k chunks by idf-weighted overlap
    cands = []
    for _, ch in hits:
        for sent in sentences(ch.text):
            ov = q & set(tokenize(sent))
            if ov:
                cands.append((sum(index.idf.get(w, 0.0) for w in ov), sent, ch))
    if not cands:
        return Answer(REFUSAL, True, [], score, cov)
    cands.sort(key=lambda c: -c[0])
    best_ch = cands[0][2]
    pick = [c[1] for c in cands if c[2] is best_ch][:n_sent]
    body = " ".join(pick) + f" [{best_ch.doc}:{best_ch.start}-{best_ch.end}]"
    return Answer(body, False, [(best_ch.doc, best_ch.start, best_ch.end)], score, cov)
