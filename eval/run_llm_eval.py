"""LLM reader eval. Needs GROQ_API_KEY in the environment. Usage: python eval/run_llm_eval.py [split ...]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from citedoc import Index
from citedoc.reader import answer_llm, MODEL
H = os.path.dirname(__file__); D = os.path.join(H, "..", "data", "docs")
ix = Index.from_dir(D)
qs = json.load(open(os.path.join(H, "questions.json")))
splits = sys.argv[1:] or ["test2"]
for sp in splits:
    a_ok = a_n = u_ok = u_n = 0; rows = []
    for q in [q for q in qs if q["split"] == sp]:
        r = answer_llm(ix, q["q"]); time.sleep(3)
        if q["doc"]:
            a_n += 1
            hit = (not r.refused) and r.citations and q["gold"].lower() in next(c for c in ix.chunks if c.doc == r.citations[0][0] and c.start == r.citations[0][1]).text.lower()
            a_ok += bool(hit)
        else:
            u_n += 1; u_ok += r.refused
    print(f"[{sp}] model={MODEL} answerable correct citation {a_ok}/{a_n}; unanswerable refused {u_ok}/{u_n}", flush=True)
