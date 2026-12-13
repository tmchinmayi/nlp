"""Command-line search.   python search_cli.py "ಬೆಳೆ ವಿಮೆ" --lang hi,te -k 3"""
import argparse
from app.engine import SearchEngine
from app.config import LANGUAGES

p = argparse.ArgumentParser()
p.add_argument("query")
p.add_argument("-k", type=int, default=5)
p.add_argument("--lang", help="comma-separated language filter, e.g. en,hi")
p.add_argument("--category")
a = p.parse_args()

engine = SearchEngine()
engine.ensure_ready()
out = engine.search(a.query, top_k=a.k,
                    languages=a.lang.split(",") if a.lang else None,
                    categories=a.category.split(",") if a.category else None)
print(f"Query language detected: {LANGUAGES.get(out['query_language'])}\n")
for i, r in enumerate(out["results"], 1):
    print(f"{i}. [{r['score']:.3f}] ({LANGUAGES[r['language']]}, {r['category']}) {r['title']}")
    print(f"   {r['text'][:110]}...\n")
