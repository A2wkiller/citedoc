"""Tune thresholds on the dev split, report on the held-out test split."""
import json, os, sys, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from citedoc import Index, answer
D = os.path.join(os.path.dirname(__file__), "..", "data", "docs")
qs = json.load(open(os.path.join(os.path.dirname(__file__), "questions.json")))
ix = Index.from_dir(D)
for q in qs:  # sanity: gold text must exist in the gold doc
    if q["doc"]:
        assert q["gold"].lower() in open(os.path.join(D, q["doc"]), encoding="utf-8").read().lower(), q

def grade(q, a):
    if q["doc"] is None:
        return ("refuse_ok" if a.refused else "hallucinated")
    if a.refused:
        return "wrong_refusal"
    doc, s, e = a.citations[0]
    if doc != q["doc"]:
        return "wrong_doc"
    chunk = next(c for c in ix.chunks if c.doc == doc and c.start == s)
    if q["gold"].lower() in chunk.text.lower():
        return "correct"
    return "doc_ok_span_miss"

def run(split, mc, ms):
    res = [grade(q, answer(ix, q["q"], min_cov=mc, min_score=ms)) for q in qs if q["split"] == split]
    return res

def score(res):
    ans = [r for r in res if r in ("correct","doc_ok_span_miss","wrong_doc","wrong_refusal")]
    un = [r for r in res if r in ("refuse_ok","hallucinated")]
    return (sum(r=="correct" for r in ans)/max(1,len(ans)), sum(r=="refuse_ok" for r in un)/max(1,len(un)))

best = None
for mc, ms in itertools.product([0.4,0.5,0.6,0.7,0.8], [2,4,6,8,10]):
    a, r = score(run("dev", mc, ms))
    key = (a + r, a)
    if best is None or key > best[0]:
        best = (key, mc, ms)
_, mc, ms = best
print(f"tuned on dev: min_cov={mc} min_score={ms}")
for split in ("dev", "test"):
    res = run(split, mc, ms)
    a, r = score(res)
    from collections import Counter
    print(split, f"answerable_correct={a:.2f} unanswerable_refused={r:.2f}", dict(Counter(res)))
# retrieval-only hit@3 on the test split (gold span in any of top 3 chunks)
t = [q for q in qs if q["split"]=="test" and q["doc"]]
h1 = sum(q["gold"].lower() in ix.search(q["q"],1)[0][1].text.lower() for q in t)
h3 = sum(any(q["gold"].lower() in c.text.lower() for _,c in ix.search(q["q"],3)) for q in t)
print(f"test retrieval hit@1={h1}/{len(t)} hit@3={h3}/{len(t)}")
# baseline: no refusal
res = [grade(q, answer(ix, q["q"], min_cov=0, min_score=0)) for q in qs if q["split"]=="test"]
a, r = score(res); print("test baseline (never refuse)", f"answerable_correct={a:.2f} unanswerable_refused={r:.2f}")
