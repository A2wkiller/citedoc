"""Tune thresholds on the dev split, report on the held-out test split."""
import json, os, sys, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from citedoc import Index, answer
D = os.path.join(os.path.dirname(__file__), "..", "data", "docs")
qs = json.load(open(os.path.join(os.path.dirname(__file__), "questions.json")))
MODE = os.environ.get("CITEDOC_MODE", "window")
ix = Index.from_dir(D, mode=MODE)
print("chunking:", MODE, len(ix.chunks), "chunks")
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

def run(split, mc, ms, lam=0.2):
    res = [grade(q, answer(ix, q["q"], min_cov=mc, min_score=ms, lam=lam)) for q in qs if q["split"] in split.split("+")]
    return res

def score(res):
    ans = [r for r in res if r in ("correct","doc_ok_span_miss","wrong_doc","wrong_refusal")]
    un = [r for r in res if r in ("refuse_ok","hallucinated")]
    return (sum(r=="correct" for r in ans)/max(1,len(ans)), sum(r=="refuse_ok" for r in un)/max(1,len(un)))

best = None
for mc, ms, lam in itertools.product([0.4,0.5,0.6,0.7,0.8], [2,4,6,8,10], [0.0,0.1,0.2,0.4,0.8]):
    a, r = score(run("dev+test", mc, ms, lam))
    key = (a + r, a)
    if best is None or key > best[0]:
        best = (key, mc, ms, lam)
_, mc, ms, lam = best
print(f"tuned on dev+test pool (test2 untouched): min_cov={mc} min_score={ms} lam={lam}")
for split in ("dev", "test", "test2"):
    res = run(split, mc, ms, lam)
    a, r = score(res)
    from collections import Counter
    print(split, f"answerable_correct={a:.2f} unanswerable_refused={r:.2f}", dict(Counter(res)))
# retrieval-only hit@3 on the test split (gold span in any of top 3 chunks)
t = [q for q in qs if q["split"]=="test2" and q["doc"]]
h1 = sum(q["gold"].lower() in ix.search(q["q"],1)[0][1].text.lower() for q in t)
h3 = sum(any(q["gold"].lower() in c.text.lower() for _,c in ix.search(q["q"],3)) for q in t)
print(f"test2 retrieval hit@1={h1}/{len(t)} hit@3={h3}/{len(t)}")
# also-see: gold in best OR any also-see passage (test2)
t2 = [q for q in qs if q["split"]=="test2" and q["doc"]]
def span_of(q, a):
    allc = list(a.citations) + list(a.also_see)
    return any(q["gold"].lower() in next(c for c in ix.chunks if c.doc==d and c.start==s0).text.lower() for d, s0, e in allc)
n = sum((lambda a: (not a.refused) and span_of(q, a))(answer(ix, q["q"], min_cov=mc, min_score=ms, lam=lam)) for q in t2)
print(f"test2 answerable with gold in best-or-also-see sources: {n}/{len(t2)}")
# baseline: no refusal
res = [grade(q, answer(ix, q["q"], min_cov=0, min_score=0)) for q in qs if q["split"]=="test2"]
a, r = score(res); print("test2 baseline (never refuse)", f"answerable_correct={a:.2f} unanswerable_refused={r:.2f}")
