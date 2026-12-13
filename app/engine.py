"""Core cross-lingual semantic search engine: LaBSE embeddings + vector search.

Resilient to locked-down machines:
  * embeddings: sentence-transformers if it imports, otherwise plain transformers + torch
  * vector search: FAISS if it loads, otherwise an exact NumPy cosine index
Both fallbacks give the same results for exact (flat) search."""
from __future__ import annotations

import json
import logging
import os
from typing import Callable, Iterable, Optional

import numpy as np

from . import config
from .langdetect import detect_language

log = logging.getLogger("bhashasetu")

try:
    if os.environ.get("BHASHASETU_NO_FAISS"):
        raise ImportError("FAISS disabled by environment variable")
    import faiss
except ImportError as e:               # also raised for "DLL load failed ... blocked"
    faiss = None
    log.warning("FAISS unavailable (%s). Using the NumPy index instead.", str(e).splitlines()[0])


class NumpyIndex:
    """Minimal stand-in for faiss.IndexFlatIP (inner product on unit vectors = cosine)."""

    def __init__(self, dim: int, vectors: Optional[np.ndarray] = None):
        self.vectors = vectors if vectors is not None else np.zeros((0, dim), dtype="float32")

    @property
    def ntotal(self) -> int:
        return len(self.vectors)

    def add(self, x: np.ndarray) -> None:
        self.vectors = np.vstack([self.vectors, x])

    def search(self, q: np.ndarray, k: int):
        sims = q @ self.vectors.T
        ids = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, ids, axis=1), ids


def load_documents(path=config.DATA_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        docs = json.load(f)
    required = {"id", "language", "category", "title", "text"}
    for d in docs:
        missing = required - d.keys()
        if missing:
            raise ValueError(f"Document {d.get('id')} is missing fields: {missing}")
    return docs


def doc_to_text(doc: dict) -> str:
    """Text that gets embedded: title + body gives the model more context."""
    return f"{doc['title']}. {doc['text']}"


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-12, None)


class SearchEngine:
    def __init__(self, model_name: str = config.MODEL_NAME, encoder: Optional[Callable] = None):
        """`encoder(list[str]) -> np.ndarray` can be injected (used by the tests)."""
        self.model_name = model_name
        self._encoder = encoder
        self._st_model = None
        self._hf_model = None
        self._hf_tokenizer = None
        self.backend = "injected" if encoder else None     # "st" | "hf" | "injected"
        self.docs: list[dict] = []
        self.index = None

    # ---- embedding ----------------------------------------------------
    def _ensure_model(self) -> None:
        if self.backend is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            log.info("Loading %s with sentence-transformers (first run downloads it)...", self.model_name)
            self._st_model = SentenceTransformer(self.model_name)
            self.backend = "st"
        except ImportError as e:
            log.warning("sentence-transformers unavailable (%s). Falling back to transformers + torch.",
                        str(e).splitlines()[0])
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer
            log.info("Loading %s (first run downloads ~1.8 GB)...", config.HF_FALLBACK_MODEL)
            self._hf_tokenizer = AutoTokenizer.from_pretrained(config.HF_FALLBACK_MODEL)
            self._hf_model = AutoModel.from_pretrained(config.HF_FALLBACK_MODEL).eval()
            self.backend = "hf"

    def _encode_hf(self, texts: list[str], batch_size: int) -> np.ndarray:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = self._hf_tokenizer(texts[i:i + batch_size], return_tensors="pt",
                                           padding=True, truncation=True, max_length=256)
                out.append(self._hf_model(**batch).pooler_output.cpu().numpy())
        return np.vstack(out)

    def encode(self, texts: Iterable[str], batch_size: int = 16) -> np.ndarray:
        texts = list(texts)
        if self._encoder is not None:
            vecs = self._encoder(texts)
        else:
            self._ensure_model()
            if self.backend == "st":
                vecs = self._st_model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 64)
            else:
                vecs = self._encode_hf(texts, batch_size)
        return _normalize(np.asarray(vecs, dtype="float32"))   # unit vectors: dot product == cosine

    # ---- index --------------------------------------------------------
    def build(self, docs: list[dict]) -> None:
        self.docs = docs
        vecs = self.encode(doc_to_text(d) for d in docs)
        if faiss is not None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])   # exact; swap for IVF/HNSW at scale
        else:
            self.index = NumpyIndex(vecs.shape[1])
        self.index.add(vecs)
        log.info("Indexed %d documents (dim=%d, engine=%s, embedder=%s)",
                 self.index.ntotal, vecs.shape[1], "faiss" if faiss else "numpy", self.backend)

    def save(self) -> None:
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        if faiss is not None:
            faiss.write_index(self.index, str(config.INDEX_FILE))
        else:
            np.save(config.VECTORS_FILE, self.index.vectors)
        config.META_FILE.write_text(
            json.dumps({"model": self.model_name, "backend": self.backend,
                        "index_type": "faiss" if faiss else "numpy", "docs": self.docs},
                       ensure_ascii=False), encoding="utf-8")

    def load(self) -> bool:
        if not config.META_FILE.exists():
            return False
        meta = json.loads(config.META_FILE.read_text(encoding="utf-8"))
        want = "faiss" if faiss else "numpy"
        if (meta.get("model") != self.model_name or meta.get("backend") != self.backend
                or meta.get("index_type") != want):
            log.warning("Saved index was built with different settings; rebuilding.")
            return False
        try:
            if faiss is not None:
                self.index = faiss.read_index(str(config.INDEX_FILE))
            else:
                self.index = NumpyIndex(0, np.load(config.VECTORS_FILE))
        except Exception:
            return False
        self.docs = meta["docs"]
        return True

    def ensure_ready(self) -> None:
        self._ensure_model() if self._encoder is None else None
        if not self.load():
            self.build(load_documents())
            self.save()

    # ---- search -------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 5,
        languages: Optional[list[str]] = None,
        categories: Optional[list[str]] = None,
        min_score: float = 0.0,
        rel_cutoff: float = 0.0,
    ) -> dict:
        query = query.strip()
        if not query:
            return {"query": query, "query_language": None, "results": []}

        qvec = self.encode([query])
        # Over-fetch so filters still leave enough results (corpus is small; for big
        # corpora use a bigger multiplier or FAISS IDSelector filtering).
        fetch = len(self.docs) if (languages or categories) else min(len(self.docs), max(top_k * 3, 10))
        scores, ids = self.index.search(qvec, fetch)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            doc = self.docs[idx]
            if languages and doc["language"] not in languages:
                continue
            if categories and doc["category"] not in categories:
                continue
            if score < min_score:
                continue
            # Results come best-first, so once one falls far below the best, the rest will too.
            if results and rel_cutoff and score < results[0]["score"] * rel_cutoff:
                break
            results.append({**doc, "score": round(float(score), 4)})
            if len(results) == top_k:
                break
        return {"query": query, "query_language": detect_language(query), "results": results}

    def stats(self) -> dict:
        langs: dict[str, int] = {}
        cats: dict[str, int] = {}
        for d in self.docs:
            langs[d["language"]] = langs.get(d["language"], 0) + 1
            cats[d["category"]] = cats.get(d["category"], 0) + 1
        return {"documents": len(self.docs), "languages": langs, "categories": cats,
                "model": self.model_name, "embedder": self.backend,
                "index": "faiss" if faiss else "numpy"}