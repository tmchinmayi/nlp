# BhashaSetu – Cross-Lingual Semantic Search for Indian Languages

Search in one language, retrieve documents written in another. Supports **Kannada, Hindi, Telugu, Tamil and English**.
Queries and documents are embedded with **LaBSE** (multilingual sentence embeddings) and retrieved with **FAISS** vector search, so matching is by meaning, not keywords.

## How it works

```
 user query (any language)
        │  LaBSE encoder
        ▼
  768-d unit vector ──► FAISS IndexFlatIP (cosine) ──► top-k documents
                                                      │
              language / topic filters ◄──────────────┘
                                                      │
                   optional translation (deep-translator) ──► web UI
```

## Project layout

```
bhashasetu/
├── app/
│   ├── config.py        model name, paths, language list
│   ├── engine.py        embeddings + FAISS index + search + filters
│   ├── langdetect.py    script-based query language detection
│   ├── translator.py    optional translation of results
│   └── main.py          FastAPI backend, serves the UI
├── static/index.html    web interface
├── data/
│   ├── documents.json   40 sample docs (8 topics x 5 languages)
│   └── make_dataset.py  regenerates the sample data
├── build_index.py       build + save the FAISS index
├── search_cli.py        search from the terminal
├── evaluate.py          Recall@5 / MRR for cross-lingual retrieval
├── tests/               offline tests (fake encoder)
└── requirements.txt
```

## Setup and run

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python build_index.py             # downloads LaBSE (~1.8 GB) on first run, builds the index
uvicorn app.main:app --reload     # open http://127.0.0.1:8000
```

The index is also built automatically on first server start if you skip `build_index.py`.

## Other commands

```bash
python search_cli.py "ಬೆಳೆ ವಿಮೆಗೆ ಅರ್ಜಿ ಸಲ್ಲಿಸುವುದು ಹೇಗೆ?" -k 3
python search_cli.py "free hospital treatment" --lang kn,ta
python evaluate.py                # quality check on the bundled data
pytest -q tests                   # plumbing tests, no model download needed
```

## API

| Endpoint | Description |
|---|---|
| `GET /api/search?q=...&top_k=5&lang=kn,hi&category=Healthcare` | Ranked results with cosine score |
| `POST /api/translate` `{"text","target","source"}` | Translate a retrieved document |
| `GET /api/languages`, `/api/stats`, `/api/health` | Metadata |

Interactive docs: http://127.0.0.1:8000/docs

## Using your own documents

Replace `data/documents.json` with a list of objects:

```json
{"id": 1, "language": "kn", "category": "Agriculture", "title": "...", "text": "...", "topic_id": "optional"}
```

Then re-run `python build_index.py`. `topic_id` is only needed for `evaluate.py`.
New topic categories appear automatically as filter chips in the UI.

## Notes and extension ideas

- **Model:** change `MODEL_NAME` in `app/config.py`. `paraphrase-multilingual-MiniLM-L12-v2` is smaller and faster; LaBSE is usually stronger for low-resource Indic languages. Delete `index/` after switching.
- **Scale:** `IndexFlatIP` is exact and fine up to ~100k documents. Move to `IndexHNSWFlat` or `IndexIVFFlat` beyond that.
- **Long documents:** split into ~200-word chunks before indexing.
- **Offline translation:** replace `app/translator.py` with IndicTrans2 or NLLB.
- **Sample data** was written for demonstration; verify content against official sources before using it for real information.
