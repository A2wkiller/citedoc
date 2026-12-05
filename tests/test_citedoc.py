import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from citedoc import Index, answer
from citedoc.answer import REFUSAL

def mk(text):
    d = tempfile.mkdtemp()
    open(os.path.join(d, "a.txt"), "w").write(text)
    return Index.from_dir(d)

DOC = "Alpha service limits requests to 100 per minute per API key.\nBeta service stores logs for 30 days before deletion.\n" * 3

def test_answers_with_citation():
    r = answer(mk(DOC), "How many requests per minute does the alpha service allow per API key?", min_cov=0.4, min_score=1)
    assert not r.refused and "100" in r.text and "[a.txt:" in r.text

def test_refuses_unrelated():
    r = answer(mk(DOC), "Who painted the Mona Lisa?", min_cov=0.4, min_score=1)
    assert r.refused and r.text == REFUSAL

def test_empty_index_refuses():
    assert answer(mk(""), "anything at all?").refused

def test_citation_range_valid():
    r = answer(mk(DOC), "How long are beta service logs stored?", min_cov=0.4, min_score=1)
    doc, s, e = r.citations[0]
    assert doc == "a.txt" and 1 <= s <= e

def test_also_see_lists_other_passages():
    text = "\n".join([f"Section {i} covers topic{i} and alpha rate limits for service{i}." for i in range(30)])
    r = answer(mk(text), "alpha rate limits for service3", min_cov=0.3, min_score=1)
    assert not r.refused and isinstance(r.also_see, list)
