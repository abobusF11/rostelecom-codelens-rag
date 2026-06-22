"""
CodeLens RAG — Application configuration.

Centralizes all tunable parameters: model names, search weights,
cache paths, and Ollama connection settings.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
CODEBASE_DIR = DATASET_DIR / "gymhero"
REPO_ROOT = CODEBASE_DIR            # root for relative path calculation
CODE_DIR = CODEBASE_DIR / "gymhero" # actual Python source to index
CACHE_DIR = PROJECT_ROOT / ".cache"
INDEX_CACHE = CACHE_DIR / "index.pkl"
EVAL_QUESTIONS = DATASET_DIR / "eval_questions.json"
SAMPLE_QUERIES = DATASET_DIR / "sample_queries.txt"
SCORE_SCRIPT = DATASET_DIR / "score.py"

# ── Embedding model ───────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSION = 384

# ── Search ─────────────────────────────────────────────────────────────────
TOP_K = 5
RRF_K = 60                       # RRF smoothing constant
DEFAULT_ALPHA = 0.55              # dense weight (1-alpha = BM25 weight)

# ── LLM (Ollama, optional) ────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:4b"
OLLAMA_TIMEOUT = 30               # seconds

# ── Misc ──────────────────────────────────────────────────────────────────
MAX_CHUNK_TOKENS = 8192           # safety limit for very large classes
