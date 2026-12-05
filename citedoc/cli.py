import argparse
from .index import Index
from .answer import answer

def main():
    ap = argparse.ArgumentParser(description="Ask questions of a folder of .txt/.md/.rst files.")
    ap.add_argument("docs"); ap.add_argument("question")
    ap.add_argument("--min-cov", type=float, default=0.6)
    ap.add_argument("--min-score", type=float, default=4.0)
    a = ap.parse_args()
    r = answer(Index.from_dir(a.docs), a.question, min_cov=a.min_cov, min_score=a.min_score)
    print(r.text)

if __name__ == "__main__":
    main()
