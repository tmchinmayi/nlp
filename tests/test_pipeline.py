"""Plumbing tests that run offline (a fake encoder replaces LaBSE).
They check the index, ranking, filters, language detection and the API,
not model quality -- run evaluate.py for that."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.engine import SearchEngine, load_documents
from app.langdetect import detect_language

DOCS = load_documents()
TOPICS = sorted({d["topic_id"] for d in DOCS})
TITLE_TO_TOPIC = {d["title"]: d["topic_id"] for d in DOCS}


def fake_encoder(texts):
    """One axis per topic: any text containing a known title lands on that topic's axis."""
    out = np.full((len(texts), len(TOPICS)), 0.01, dtype="float32")
    for i, t in enumerate(texts):
        for title, topic in TITLE_TO_TOPIC.items():
            if title in t:
                out[i, TOPICS.index(topic)] = 1.0
    return out


@pytest.fixture(scope="module")
def engine():
    e = SearchEngine(encoder=fake_encoder)
    e.build(DOCS)
    return e


def test_dataset_shape():
    assert len(DOCS) == 40
    assert {d["language"] for d in DOCS} == {"en", "kn", "hi", "te", "ta"}


def test_search_returns_parallel_docs(engine):
    q = next(d["title"] for d in DOCS if d["language"] == "kn" and d["topic_id"] == "crop-insurance")
    res = engine.search(q, top_k=5)["results"]
    assert {r["topic_id"] for r in res} == {"crop-insurance"}
    assert {r["language"] for r in res} == {"en", "kn", "hi", "te", "ta"}


def test_language_filter(engine):
    res = engine.search("Crop Insurance Scheme", top_k=5, languages=["hi", "te"])["results"]
    assert res and {r["language"] for r in res} <= {"hi", "te"}


def test_category_filter(engine):
    res = engine.search("Child Vaccination", top_k=10, categories=["Education"])["results"]
    assert all(r["category"] == "Education" for r in res)


def test_empty_query(engine):
    assert engine.search("   ")["results"] == []


@pytest.mark.parametrize("text,lang", [
    ("ಬೆಳೆ ವಿಮೆ", "kn"), ("फसल बीमा", "hi"), ("పంట బీమా", "te"), ("பயிர் காப்பீடு", "ta"), ("crop insurance", "en")])
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_api(engine, monkeypatch):
    monkeypatch.setattr(main, "engine", engine)
    client = TestClient(main.app)           # no `with`: skips lifespan, uses injected engine
    assert client.get("/api/health").json()["documents"] == 40
    r = client.get("/api/search", params={"q": "Jan Dhan Bank Account", "lang": "ta"})
    assert r.status_code == 200 and r.json()["results"][0]["language"] == "ta"
    assert client.get("/api/search", params={"q": "x", "lang": "fr"}).status_code == 400
    assert client.get("/").status_code == 200
