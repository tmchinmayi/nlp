"""Build and save the FAISS index.   python build_index.py"""
import logging
from app.engine import SearchEngine, load_documents

logging.basicConfig(level=logging.INFO, format="%(message)s")
engine = SearchEngine()
engine.build(load_documents())
engine.save()
print("Index saved to index/. Stats:", engine.stats())
