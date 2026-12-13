"""Measures cross-lingual retrieval quality on the bundled dataset.

For each document we use its TITLE as the query, search ONLY other languages, and check
whether the parallel documents (same topic_id) are retrieved.
Reports Recall@k and MRR for the first parallel hit.   python evaluate.py"""
from app.engine import SearchEngine

K = 5
engine = SearchEngine()
engine.ensure_ready()
docs = engine.docs

hits = mrr = total = 0
for d in docs:
    others = [l for l in {x["language"] for x in docs} if l != d["language"]]
    res = engine.search(d["title"], top_k=K, languages=others)["results"]
    rank = next((i for i, r in enumerate(res, 1) if r["topic_id"] == d["topic_id"]), None)
    total += 1
    ok = rank is not None
    hits += ok
    mrr += (1 / rank) if ok else 0
print(f"Queries: {total}")
print(f"Recall@{K} (any parallel doc in top {K}): {hits / total:.3f}")
print(f"MRR: {mrr / total:.3f}")
