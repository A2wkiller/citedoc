"""Refusal-gate study on real code. Thresholds are chosen on a DEV draw (seed 3) and reported on a separate TEST draw (seed 7).
Questions are auto-generated from docstrings (optimistic vocabulary overlap)."""
import ast, itertools, os, random, re, shutil, sys, sysconfig, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from citedoc import Index
from citedoc.index import tokenize
LIB = sysconfig.get_paths()["stdlib"]
files = [f for f in sorted(os.listdir(LIB)) if f.endswith(".py") and not f.startswith("_") and f not in ("this.py", "antigravity.py")]
corp = tempfile.mkdtemp()
for f in files: shutil.copy(os.path.join(LIB, f), os.path.join(corp, f.replace(".py", ".txt")))
ix = Index.from_dir(corp)
def pool(root, fl):
    out = []
    for f in fl:
        try: tree = ast.parse(open(os.path.join(root, f), encoding="utf-8", errors="replace").read())
        except Exception: continue
        for nd in tree.body:
            if isinstance(nd, ast.FunctionDef) and not nd.name.startswith("_"):
                d = ast.get_docstring(nd)
                if d:
                    s = re.split(r"(?<=[.!?])\s", d.strip())[0]
                    if 8 <= len(s.split()) <= 25 and nd.name.lower() not in s.lower(): out.append((f, s))
    return out
A = pool(LIB, files)
SP = [p for p in sys.path if p.endswith("site-packages")][0]
E = []
for pk in ("pytest", "pip/_internal", "_pytest"):
    root = os.path.join(SP, pk)
    fs = [os.path.relpath(os.path.join(r, f), root) for r, _, ff in os.walk(root) for f in ff if f.endswith(".py")]
    E += pool(root, fs)
def draw(seed, na, ne, exclude=()):
    r = random.Random(seed)
    pa = [x for x in A if x[1] not in exclude]; pe = [x for x in E if x[1] not in exclude]
    return r.sample(pa, na), r.sample(pe, ne)
def feats(q):
    h = ix.search(q, 1)
    if not h: return None
    sc, ch = h[0]
    qt = set(tokenize(q)); have = set(tokenize(ch.text))
    idf = ix.idf
    out = dict(score=sc, cov=ix.coverage(q, ch))
    for T in (3.0, 4.0, 5.0):
        rare = [w for w in qt if idf.get(w, 99) >= T]  # terms unseen in corpus count as rare
        out[f"rare{T}"] = (sum(w in have for w in rare) / len(rare)) if rare else 1.0
        out[f"nrare{T}"] = sum(w in have for w in rare)
    return out
DEVQ = set()
def compute(seed, na, ne, exclude=()):
    a, e = draw(seed, na, ne, exclude)
    return [feats(s) for _, s in a], [feats(s) for _, s in e]
dev = compute(3, 60, 40)
DEVQ = {q for _, q in draw(3, 60, 40)[0]} | {q for _, q in draw(3, 60, 40)[1]}
test = compute(7, 150, 40, DEVQ)
def rate(fs, rule):
    return sum(1 for f in fs if f is not None and rule(f)) / len(fs)
def baseline(f): return f["cov"] >= 0.4 and f["score"] >= 10
best = None
for T, rc, ms in itertools.product((3.0, 4.0, 5.0), (0.5, 0.67, 0.8, 1.0), (0, 4, 8, 10, 14)):
    rule = lambda f, T=T, rc=rc, ms=ms: f[f"rare{T}"] >= rc and f["score"] >= ms and f["cov"] >= 0.4
    ans, ext = rate(dev[0], rule), 1 - rate(dev[1], rule)
    key = (min(ans, ext) if ans >= 0.9 else 0, ans + ext)
    if best is None or key > best[0]: best = (key, T, rc, ms, ans, ext)
_, T, rc, ms, da, de = best
print(f"dev draw (60 answerable, 40 off-corpus): chosen rare-term gate T={T} rare_cov>={rc} score>={ms}: answered {da:.2f}, refused off-corpus {de:.2f}")
rule = lambda f: f[f"rare{T}"] >= rc and f["score"] >= ms and f["cov"] >= 0.4
for name, r in (("old gate (cov>=0.4, score>=10)", baseline), ("rare-term gate", rule)):
    print(f"TEST draw (150 answerable, 40 off-corpus) {name}: answered {rate(test[0], r):.3f}, refused off-corpus {1-rate(test[1], r):.3f}")

ta_, te_ = draw(7, 150, 40, DEVQ)
print("overlap between dev and test questions:", len(DEVQ & ({q for _, q in ta_} | {q for _, q in te_})))
print(f"rule: rare{T}>={rc}, score>={ms}, cov>=0.4")
