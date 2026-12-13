from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "documents.json"
INDEX_DIR = BASE_DIR / "index"
INDEX_FILE = INDEX_DIR / "faiss.index"
META_FILE = INDEX_DIR / "meta.json"
VECTORS_FILE = INDEX_DIR / "vectors.npy"   # used when FAISS cannot load
STATIC_DIR = BASE_DIR / "static"

MODEL_NAME = "sentence-transformers/LaBSE"
HF_FALLBACK_MODEL = "setu4993/LaBSE"           # same LaBSE weights, loadable with plain transformers + torch   # alt: "paraphrase-multilingual-MiniLM-L12-v2" (smaller, faster)

LANGUAGES = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
}
NATIVE_NAMES = {"en": "English", "kn": "ಕನ್ನಡ", "hi": "हिन्दी", "te": "తెలుగు", "ta": "தமிழ்"}