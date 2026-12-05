import math, re, os
from dataclasses import dataclass
from collections import Counter

STOP = set("a an the of to in is are was were be been and or for on with as by at it this that these those from which what when where who how why do does did can should must may not no if then than so such into over per about its their there".split())

def stem(w):
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w

def tokenize(text):
    return [stem(t) for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOP]

@dataclass
class Chunk:
    doc: str
    start: int   # first line number (1-based)
    end: int
    text: str

def chunk_sections(path, words=110):
    """Section-aware chunks: break at RST/Markdown headings, then cap size; heading text is kept in each chunk."""
    name = os.path.basename(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    starts = [0]
    for i in range(1, len(lines)):
        if re.fullmatch(r"([=\-~^#*])\1{3,}\s*", lines[i]) and lines[i - 1].strip() and not re.fullmatch(r"([=\-~^#*])\1{3,}\s*", lines[i - 1]):
            starts.append(i - 1)
        elif lines[i].startswith("#") and lines[i].lstrip("#").startswith(" "):
            starts.append(i)
    starts = sorted(set(starts)) + [len(lines)]
    out = []
    for a, b in zip(starts, starts[1:]):
        head = lines[a].strip().lstrip("# ")
        i = a
        while i < b:
            j, n = i, 0
            while j < b and n < words:
                n += len(lines[j].split()); j += 1
            text = "\n".join(lines[i:j]).strip()
            if i > a:
                text = head + "\n" + text
            if text:
                out.append(Chunk(name, i + 1, j, text))
            i = j
    return out

def chunk_file(path, words=110, stride=70):
    name = os.path.basename(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    chunks, i = [], 0
    while i < len(lines):
        j, n = i, 0
        while j < len(lines) and n < words:
            n += len(lines[j].split()); j += 1
        text = "\n".join(lines[i:j]).strip()
        if text:
            chunks.append(Chunk(name, i + 1, j, text))
        if j >= len(lines):
            break
        k, m = i, 0
        while k < j and m < stride:
            m += len(lines[k].split()); k += 1
        i = max(k, i + 1)
    return chunks

class Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokenize(c.text)) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    @classmethod
    def from_dir(cls, d, mode="window", **kw):
        chunks = []
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if os.path.isfile(p) and fn.endswith((".txt", ".md", ".rst")):
                chunks += (chunk_sections(p, **kw) if mode == "sections" else chunk_file(p, **kw))
        return cls(chunks)

    def search(self, query, k=3):
        q = tokenize(query)
        out = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out.append((s, i))
        out.sort(reverse=True)
        return [(s, self.chunks[i]) for s, i in out[:k] if s > 0]

    def rare_coverage(self, query, chunk, T=3.0):
        """Share of the query's rare terms (idf >= T, or unseen in the corpus) found in the chunk."""
        rare = [w for w in set(tokenize(query)) if self.idf.get(w, 99.0) >= T]
        if not rare:
            return 1.0
        have = set(tokenize(chunk.text))
        return sum(w in have for w in rare) / len(rare)

    def coverage(self, query, chunk):
        """Share of query idf mass found in the chunk."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        tot = sum(self.idf.get(w, 0.0) for w in q) or 1e-9
        have = set(tokenize(chunk.text))
        return sum(self.idf.get(w, 0.0) for w in q if w in have) / tot
