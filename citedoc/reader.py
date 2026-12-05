"""Optional LLM reader. Reads GROQ_API_KEY from the environment only; never stored, logged or written to files."""
import json, os, time, urllib.request, urllib.error
from .answer import Answer, REFUSAL, answer as extractive

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("CITEDOC_MODEL", "openai/gpt-oss-20b")

PROMPT = """Answer the question using ONLY the numbered passages. If the passages do not contain the answer, reply with source null.
Reply as JSON: {{"answer": "<one or two sentences>", "source": <passage number or null>}}.

{passages}

Question: {q}"""

def _call(prompt, retries=6):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": 600, "reasoning_effort": "low",
                       "response_format": {"type": "json_object"}}).encode()
    for i in range(retries):
        req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "citedoc/0.2"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(8 * (i + 1)); continue
            raise
    raise RuntimeError("rate limited")

def answer_llm(index, question, k=3, gate=True, min_cov=0.4, min_score=10):
    hits = index.search(question, k=k)
    if not hits:
        return Answer(REFUSAL, True)
    if gate:  # cheap lexical gate first: do not spend a model call on clearly unrelated questions
        if index.coverage(question, hits[0][1]) < min_cov or hits[0][0] < min_score:
            return Answer(REFUSAL, True, [], hits[0][0])
    passages = "\n\n".join(f"[{i+1}] ({c.doc}:{c.start}-{c.end})\n{c.text}" for i, (_, c) in enumerate(hits))
    try:
        data = json.loads(_call(PROMPT.format(passages=passages, q=question)))
    except (ValueError, KeyError):
        return Answer(REFUSAL, True)
    src = data.get("source")
    if not isinstance(src, int) or not 1 <= src <= len(hits) or not str(data.get("answer", "")).strip():
        return Answer(REFUSAL, True, [], hits[0][0])
    ch = hits[src - 1][1]
    others = [(c.doc, c.start, c.end) for _, c in hits if c is not ch]
    return Answer(f"{data['answer'].strip()} [{ch.doc}:{ch.start}-{ch.end}]", False, [(ch.doc, ch.start, ch.end)], hits[0][0], 0.0, others)
