"""Single-user, fully-local RAG assistant — configuration.

No secrets, no multi-user auth, no per-item ACL — you're the only user and you own
all the docs, so that whole layer doesn't exist here. Everything points at a local
Ollama and a local (or LAN) Qdrant.

Settings resolve in this order: environment variable > local_settings.py > the
generic default below. Run `python init.py` first if you haven't — it creates
local_settings.py (gitignored, never committed) with your own values, starting
with what you want your assistant to be called.
"""
import os

try:
    import local_settings as _local
except ImportError:
    _local = None


def _get(key: str, default):
    if key in os.environ:
        return os.environ[key]
    if _local is not None and hasattr(_local, key):
        return getattr(_local, key)
    return default


ASSISTANT_NAME  = _get("ASSISTANT_NAME", "Assistant")
# Optional freeform text appended to the system prompt — your own machine/preference
# notes, if you want the assistant to have them on hand. Empty by default; set in
# local_settings.py, not here.
EXTRA_CONTEXT   = _get("EXTRA_CONTEXT", "")

OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://localhost:11434")
ANSWER_MODEL    = _get("RAG_ANSWER_MODEL", "qwen3:14b")
EMBED_MODEL     = _get("RAG_EMBED_MODEL", "nomic-embed-text")

# Qdrant: defaults to a local instance. Point this at a LAN address instead if you're
# running Qdrant on a separate machine (see README for that split-box setup).
QDRANT_URL      = _get("RAG_QDRANT_URL", "http://localhost:6333")
COLLECTION      = _get("RAG_COLLECTION", "home_docs")

# Per-file content hashes from the last successful ingest, for incremental re-indexing.
MANIFEST_PATH   = _get("RAG_MANIFEST_PATH",
                       os.path.join(os.path.dirname(__file__), ".ingest_manifest.json"))

# Local SQLite store: conversation history + ingest failure log (see db.py).
# Small, structured, and durable — a different job than Qdrant's, so it stays separate.
DB_PATH         = _get("RAG_DB_PATH", os.path.join(os.path.dirname(__file__), "assistant.db"))

# Folders to index. All are merged into one collection. Set your own list in
# local_settings.py (DOCS_DIRS = [...]) rather than editing this file directly —
# that keeps your personal paths out of anything you might publish or share.
_default_dirs = ":".join([
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Desktop"),
])
if "RAG_DOCS" in os.environ:
    _dirs_value = os.environ["RAG_DOCS"]
elif _local is not None and hasattr(_local, "DOCS_DIRS"):
    _dirs_value = _local.DOCS_DIRS
else:
    _dirs_value = _default_dirs
DOCS_DIRS: list[str] = (
    _dirs_value if isinstance(_dirs_value, list)
    else [p.strip() for p in _dirs_value.split(":") if p.strip()]
)
DOCS_DIR = DOCS_DIRS[0] if DOCS_DIRS else ""  # kept for backwards-compat; ingest.py uses DOCS_DIRS

CHUNK_SIZE      = int(_get("RAG_CHUNK_SIZE", "512"))
CHUNK_OVERLAP   = int(_get("RAG_CHUNK_OVERLAP", "50"))
# Reranking cost is ~linear in RETRIEVE_K — 15 is plenty of headroom over TOP_K=8 for a
# CPU cross-encoder to have a real shortlist to work with, without scoring candidates
# that were never going to make the cut. (Was 25; measured ~13.75s retrieve() with the
# old value+model, see RERANK_MODEL below.)
RETRIEVE_K      = int(_get("RAG_RETRIEVE_K", "15"))  # fetch this many, rerank to TOP_K
TOP_K           = int(_get("RAG_TOP_K", "8"))        # keep this many after reranking
# ms-marco-MiniLM-L-6-v2 (~22M params) instead of bge-reranker-base (~278M) — roughly an
# order of magnitude faster on CPU with comparable ranking quality on retrieval
# benchmarks. Verify with golden_eval.py after changing this; don't just trust the specs.
RERANK_MODEL    = _get("RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# Cross-encoder input is truncated to this many tokens per (query, chunk) pair — cost is
# roughly linear in length, and a chunk's relevance signal is almost always front-loaded,
# so truncating well below CHUNK_SIZE trades a little signal for real speed.
RERANK_MAX_LENGTH = int(_get("RAG_RERANK_MAX_LENGTH", "256"))
# CPU threads the reranker's model may use — left unbounded it grabs every core by
# default and fights other CPU-heavy work (e.g. a running ingest.py) for all of them.
import multiprocessing as _mp
RERANK_THREADS  = int(_get("RAG_RERANK_THREADS", str(max(1, _mp.cpu_count() // 2))))

# Named retrieval scopes shown as toggle buttons in the UI, letting you restrict a query
# to a subset of your corpus (matched by substring against each source's file path).
# Empty by default. Set in local_settings.py, e.g.:
#   SCOPES = [{"key": "recipes", "label": "Recipes Only", "icon": "🍳", "match": "Recipes"}]
_scopes_value = _get("SCOPES", [])
SCOPES: list[dict] = _scopes_value if isinstance(_scopes_value, list) else []

# Extra folder names to skip during ingest, beyond the built-in dev-tooling ones
# (.venv, node_modules, .git, etc). Useful for sibling project dirs you don't want
# indexed. Set in local_settings.py as a list, e.g. EXTRA_EXCLUDE_DIRS = ["backups"].
_extra_exclude = _get("EXTRA_EXCLUDE_DIRS", [])
EXTRA_EXCLUDE_DIRS: list[str] = (
    _extra_exclude if isinstance(_extra_exclude, list)
    else [p.strip() for p in _extra_exclude.split(",") if p.strip()]
)

# Optional: path to a book-per-folder, chapter-N.md-per-file Bible translation tree
# (the WEB GitHub mirror's layout). When set, questions that mention a verse reference
# (e.g. "Deut 32:8-9") get the actual verse text looked up and added to the context
# alongside whatever RAG retrieved — see bible.py. None disables this entirely; it's a
# bonus on top of normal retrieval, never a dependency of it.
BIBLE_PATH      = _get("RAG_BIBLE_PATH", None)
BIBLE_TRANSLATION = _get("RAG_BIBLE_TRANSLATION", "Bible")  # short label shown in citations, e.g. "BSB"
# A bare chapter reference with no verse number (e.g. "Deuteronomy 32") is skipped if the
# chapter has more verses than this — see the comment in bible.py's lookup(). Specific
# verses/ranges are never capped, only whole-chapter dumps.
BIBLE_MAX_CHAPTER_VERSES = int(_get("RAG_BIBLE_MAX_CHAPTER_VERSES", "15"))

# Voice I/O — both run fully locally (faster-whisper for speech-to-text, Piper for
# text-to-speech). Off by default in the sense that the UI only shows mic/speaker
# controls if these actually load successfully; see voice.py.
STT_MODEL       = _get("RAG_STT_MODEL", "small")  # faster-whisper model size
TTS_VOICE_PATH  = _get("RAG_TTS_VOICE_PATH",
                       os.path.join(os.path.dirname(__file__), "voices", "en_US-ryan-medium.onnx"))
# Speech rate — duration multiplier, Piper's own default is 1.0. 1.0 read as noticeably
# fast in practice; 1.15 read as too slow. 1.08 (~8% slower) is the landed default. Raise
# for slower/clearer, lower (toward 1.0) for faster.
TTS_LENGTH_SCALE = float(_get("RAG_TTS_LENGTH_SCALE", "1.08"))

HOST            = _get("RAG_HOST", "127.0.0.1")
PORT            = int(_get("RAG_PORT", "8100"))

# Code execution from the chat UI ("Run Code" toggle) — OFF by default. When on, the
# server runs whatever bash/python the model (or a malicious page open in your browser,
# since this is an unauthenticated localhost endpoint) sends it. Only turn this on if
# you understand that risk. Set ENABLE_CODE_EXECUTION = True in local_settings.py.
_enable_exec = _get("ENABLE_CODE_EXECUTION", False)
ENABLE_CODE_EXECUTION: bool = (
    _enable_exec.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(_enable_exec, str) else bool(_enable_exec)
)
