"""Does the LLM reader refuse off-corpus code-doc questions better than the lexical gate? Lexical gate OFF here.
Usage: python eval/llm_gate_study.py off|in N   (needs GROQ_API_KEY; questions are the disjoint TEST draw of gate_study.py)"""
import os, sys, time, importlib.util
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
src = open(os.path.join(os.path.dirname(__file__), "gate_study.py")).read().split("def feats")[0]
exec(src)
from citedoc.reader import answer_llm
DEVQ = {q for _, q in draw(3, 60, 40)[0]} | {q for _, q in draw(3, 60, 40)[1]}
ta, te = draw(7, 150, 40, DEVQ)
which, n = sys.argv[1], int(sys.argv[2])
qs = [(f, q) for f, q in (te if which == "off" else ta)][:n]
ref = right = 0
for f, q in qs:
    r = answer_llm(ix, q, gate=False); time.sleep(2)
    ref += r.refused
    if which == "in" and not r.refused:
        right += r.citations[0][0] == f.replace(".py", ".txt")
print(f"LLM reader, lexical gate off, {which}-corpus, {len(qs)} questions: refused {ref}" + (f"; cited the defining file {right}" if which == "in" else ""), flush=True)
