"""Large auto-generated eval on real code: questions built from stdlib function docstrings.
Corpus: Python stdlib source files (read in place, not copied into the repo). Question = first sentence of a function docstring, rephrased as 'What does NAME do: <sentence>'? Gold = the file that defines it.
Unanswerable questions come from docstrings of third-party packages that are NOT in the corpus.
Labeled auto-generated: questions share vocabulary with the source, so absolute scores are optimistic."""
import ast, os, random, re, sys, sysconfig
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from citedoc import Index, answer
random.seed(7)
LIB = sysconfig.get_paths()["stdlib"]
def questions(root, files, n):
    out = []
    for f in files:
        try: tree = ast.parse(open(os.path.join(root, f), encoding="utf-8", errors="replace").read())
        except Exception: continue
        for nd in tree.body:
            if isinstance(nd, ast.FunctionDef) and not nd.name.startswith("_"):
                d = ast.get_docstring(nd)
                if d:
                    s = re.split(r"(?<=[.!?])\s", d.strip())[0]
                    if 8 <= len(s.split()) <= 25 and nd.name.lower() not in s.lower():
                        out.append((f, nd.name, s))
    random.shuffle(out); return out[:n]
import tempfile, shutil
corp = tempfile.mkdtemp()
files = [f for f in sorted(os.listdir(LIB)) if f.endswith(".py") and not f.startswith("_") and f not in ("this.py", "antigravity.py")]
for f in files: shutil.copy(os.path.join(LIB, f), os.path.join(corp, f.replace(".py", ".txt")))
ix = Index.from_dir(corp)
ans = questions(LIB, files, 150)
SP = [p for p in sys.path if p.endswith("site-packages")][0]
ext = []
for pk in ("pytest", "pip/_internal", "_pytest"):
    root = os.path.join(SP, pk)
    if os.path.isdir(root):
        fs = [os.path.relpath(os.path.join(r, f), root) for r, _, ff in os.walk(root) for f in ff if f.endswith(".py")]
        ext += questions(root, fs, 40)
random.shuffle(ext); ext = ext[:80]
print(f"corpus: {len(files)} stdlib files, {len(ix.chunks)} chunks; answerable questions {len(ans)}; unanswerable (third-party docstrings) {len(ext)}")
def hits(fn):
    h1 = h3 = 0
    for f, name, s in ans:
        r = fn(s)
        if r: h1 += r[0][1].doc == f.replace(".py", ".txt"); h3 += any(c.doc == f.replace(".py", ".txt") for _, c in r[:3])
    return h1, h3
def naive(q):  # baseline: count of shared query words per chunk
    from citedoc.index import tokenize
    qs = set(tokenize(q)); sc = sorted(((len(qs & set(tokenize(c.text))), i) for i, c in enumerate(ix.chunks)), reverse=True)[:3]
    return [(s, ix.chunks[i]) for s, i in sc if s > 0]
n = len(ans)
b1, b3 = hits(naive); k1, k3 = hits(lambda q: ix.search(q, 3))
print(f"retrieval, file-level hit@1 / hit@3 over {n} questions:")
print(f"  naive word-overlap baseline: {b1/n:.3f} / {b3/n:.3f}")
print(f"  BM25 (citedoc):              {k1/n:.3f} / {k3/n:.3f}")
for mc, ms in ((0.4, 10),):
    ok = sum(not answer(ix, s, min_cov=mc, min_score=ms).refused for _, _, s in ans)
    ref = sum(answer(ix, s, min_cov=mc, min_score=ms).refused for _, _, s in ext)
    print(f"  refusal gate min_cov={mc} min_score={ms}: answered {ok}/{n} answerable ({ok/n:.3f}); refused {ref}/{len(ext)} third-party questions ({ref/len(ext):.3f})")
