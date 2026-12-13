"""FastAPI backend + static web UI.   Run:  uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .engine import SearchEngine
from .translator import translate

engine = SearchEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.ensure_ready()
    yield


app = FastAPI(title="BhashaSetu", version="1.0.0", lifespan=lifespan,
              description="Cross-lingual semantic search for Indian languages")


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    target: str
    source: str = "auto"


@app.get("/api/health")
def health():
    return {"status": "ok", "documents": len(engine.docs)}


@app.get("/api/languages")
def languages():
    return [{"code": c, "name": n, "native": config.NATIVE_NAMES[c]} for c, n in config.LANGUAGES.items()]


@app.get("/api/stats")
def stats():
    return engine.stats()


@app.get("/api/search")
def search(
    q: str = Query(..., min_length=1, max_length=500),
    top_k: int = Query(5, ge=1, le=20),
    lang: Optional[str] = Query(None, description="Comma-separated language codes, e.g. kn,hi"),
    category: Optional[str] = Query(None, description="Comma-separated categories"),
    min_score: float = Query(0.30, ge=0, le=1, description="Hide results below this cosine score"),
    rel_cutoff: float = Query(0.6, ge=0, le=1, description="Hide results scoring below this fraction of the best result"),
):
    langs = [l for l in lang.split(",") if l] if lang else None
    if langs and any(l not in config.LANGUAGES for l in langs):
        raise HTTPException(400, f"Unsupported language. Use any of: {list(config.LANGUAGES)}")
    cats = [c for c in category.split(",") if c] if category else None
    return engine.search(q, top_k=top_k, languages=langs, categories=cats,
                         min_score=min_score, rel_cutoff=rel_cutoff)


@app.post("/api/translate")
def translate_text(req: TranslateRequest):
    try:
        return {"translation": translate(req.text, req.target, req.source), "target": req.target}
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # network / provider errors
        raise HTTPException(502, f"Translation service unavailable: {e}")


@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")