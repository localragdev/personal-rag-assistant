#!/usr/bin/env python3
"""Index one or more local folders into Qdrant, incrementally.

Usage:
    python ingest.py                          # syncs all folders in config.DOCS_DIRS
    python ingest.py /path/one /path/two ...  # syncs specific folders instead

Reads PDFs, Word, PowerPoint, text and markdown (via LlamaIndex's SimpleDirectoryReader),
chunks them, embeds each chunk with nomic-embed-text on your local Ollama, and writes the
vectors to your Qdrant server at config.QDRANT_URL.

Incremental by content hash: a manifest (config.MANIFEST_PATH) records each file's hash from
its last successful ingest. On each run:
  - unchanged files are skipped entirely (no read, no embed, no upsert)
  - new or modified files are (re-)chunked and embedded; a modified file's old chunks are
    deleted first (by its doc_id) so no stale duplicates linger
  - files removed from disk since the last run have their chunks deleted too

A file's manifest hash is recorded as soon as *all* of its chunks have been successfully
upserted — checkpointed after every upsert batch, not just once at the end — so a crash or
network blip partway through a long run only costs the docs that were genuinely in flight,
not the whole run.

Network calls (embed, upsert, delete) retry with backoff before giving up, since a
multi-hour run over the LAN will hit the occasional transient blip.

Performance:
- Folders scanned in parallel (ThreadPoolExecutor)
- New/modified files are processed in bounded-size batches (LOAD_BATCH_FILES) — load,
  chunk, embed, and upsert one batch before moving to the next, so a big catch-up run
  never holds the whole to_process set (loaded text + parsed chunks) in memory at once.
  A 3892-file catch-up run OOM-killed the process before this; each batch's memory is
  freed automatically once its function call returns.
- Embedding uses Ollama's /api/embed batch endpoint — EMBED_BATCH chunks per HTTP call
  instead of one call per chunk, which is the main bottleneck on local hardware
- Qdrant upserted directly in LlamaIndex's node wire format so app.py needs no changes
"""
import hashlib
import json
import os
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import qdrant_client
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, FilterSelector,
)

from llama_index.core import SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter, TokenTextSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

import config
import db

# Batch sizes — tune these if you hit memory pressure
EMBED_BATCH   = 32    # chunks per Ollama /api/embed call
LOAD_WORKERS  = 4     # parallel folder scanners
UPSERT_BATCH  = 256   # points per Qdrant upsert
LOAD_BATCH_FILES = 200  # source files loaded+chunked+embedded together before moving on;
                        # bounds peak memory during a big catch-up run instead of loading
                        # every new/modified file at once. Lower this if you still hit
                        # memory pressure (e.g. your corpus has many very large PDFs).
EMBED_DIM     = 768   # nomic-embed-text output dimension
HASH_CHUNK    = 1 << 20  # 1 MiB read chunks while hashing
RETRY_ATTEMPTS = 5
RETRY_BASE_DELAY = 2  # seconds, doubles each attempt

SUPPORTED = [".pdf", ".docx", ".doc", ".pptx", ".txt", ".md"]

EXCLUDE_DIRS = {".venv", "venv", "env", "node_modules", "__pycache__", ".git"} \
    | set(config.EXTRA_EXCLUDE_DIRS)

# Keep Settings.embed_model set so app.py (which imports Settings) still works
Settings.embed_model   = OllamaEmbedding(model_name=config.EMBED_MODEL,
                                         base_url=config.OLLAMA_BASE_URL)
Settings.chunk_size    = config.CHUNK_SIZE
Settings.chunk_overlap = config.CHUNK_OVERLAP


def with_retry(fn, *args, **kwargs):
    """Call fn with retries + exponential backoff — for the network calls in a run that
    can take hours, an occasional dropped connection shouldn't kill the whole process."""
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == RETRY_ATTEMPTS:
                raise
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            print(f"\n  Warning: {getattr(fn, '__name__', fn)} failed ({e}); "
                  f"retrying in {delay}s (attempt {attempt}/{RETRY_ATTEMPTS})...")
            time.sleep(delay)


def load_manifest() -> dict:
    if os.path.exists(config.MANIFEST_PATH):
        with open(config.MANIFEST_PATH) as f:
            return json.load(f)
    return {}


def save_manifest(manifest: dict) -> None:
    tmp = config.MANIFEST_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f)
    os.replace(tmp, config.MANIFEST_PATH)


def hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_folder(path: str) -> list:
    """Return absolute paths of all supported files under path, honoring EXCLUDE_DIRS."""
    if not os.path.isdir(path):
        return []
    found = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for fname in files:
            if os.path.splitext(fname)[1].lower() in SUPPORTED:
                found.append(os.path.join(root, fname))
    return found


def load_files(paths: list) -> list:
    """Load specific files (not a whole folder) via SimpleDirectoryReader.
    filename_as_id=True makes doc_id deterministic (the file path) across runs —
    required so we can find-and-delete a modified file's old chunks by doc_id.

    Falls back to loading one file at a time if the batch load throws — otherwise a
    single corrupt/unreadable file would silently drop every other file in the whole
    run (SimpleDirectoryReader.load_data() fails all-or-nothing across its input list).
    """
    if not paths:
        return []
    try:
        return SimpleDirectoryReader(input_files=paths, filename_as_id=True).load_data()
    except Exception as e:
        print(f"  Warning: batch load failed ({e}); retrying {len(paths)} file(s) individually...")
        docs = []
        for path in paths:
            try:
                docs.extend(SimpleDirectoryReader(input_files=[path], filename_as_id=True).load_data())
            except Exception as file_e:
                print(f"  Warning — {path}: {file_e}")
                db.log_ingest_failure(path, str(file_e))
        return docs


def chunk_documents(docs: list, splitter: SentenceSplitter,
                     fallback_splitter: TokenTextSplitter) -> list:
    """Chunk all docs in one batch call (fast path — this is what runs on every normal
    ingest). A single malformed document — e.g. a huge run of text with no
    sentence-ending punctuation, which showed up in a 145MB scanned book PDF — can blow
    Python's recursion limit inside SentenceSplitter and take the whole batch down with
    it, since get_nodes_from_documents() isn't scoped per document. On any failure, fall
    back to chunking one document at a time so a single bad file can't sink everyone
    else's chunks in the same run; a document that specifically hits RecursionError gets
    re-chunked with the non-recursive TokenTextSplitter instead of being dropped."""
    try:
        return splitter.get_nodes_from_documents(docs, show_progress=True)
    except Exception as e:
        print(f"  Warning: batch chunking failed ({e}); retrying {len(docs)} document(s) individually...")

    nodes = []
    for doc in docs:
        try:
            nodes.extend(splitter.get_nodes_from_documents([doc]))
        except RecursionError as e:
            print(f"  Warning — {doc.doc_id}: {e!r}; falling back to a non-recursive splitter")
            try:
                nodes.extend(fallback_splitter.get_nodes_from_documents([doc]))
            except Exception as fallback_e:
                print(f"  Warning — {doc.doc_id}: fallback splitter also failed: {fallback_e}")
                db.log_ingest_failure(
                    doc.doc_id, f"SentenceSplitter and TokenTextSplitter fallback both failed: {fallback_e}")
        except Exception as e:
            print(f"  Warning — {doc.doc_id}: {e}")
            db.log_ingest_failure(doc.doc_id, str(e))
    return nodes


def batch_embed(texts: list) -> list:
    """Single Ollama /api/embed call for a list of texts. Returns list of vectors."""
    payload = json.dumps({"model": config.EMBED_MODEL, "input": texts}).encode()
    req = urllib.request.Request(
        config.OLLAMA_BASE_URL + "/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["embeddings"]


def node_to_point(node, vector: list) -> PointStruct:
    """Convert a LlamaIndex TextNode to a Qdrant PointStruct in LlamaIndex's wire format.
    app.py's QdrantVectorStore retriever expects exactly this layout."""
    return PointStruct(
        id=node.node_id,
        vector=vector,
        payload={
            "doc_id":        node.ref_doc_id or node.node_id,
            "_node_content": node.to_json(),
            "_node_type":    node.get_type(),
            **node.metadata,
        },
    )


def delete_doc(client, doc_id: str) -> None:
    with_retry(
        client.delete,
        collection_name=config.COLLECTION,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        ),
    )


def process_batch(client, manifest: dict, paths: list, splitter: SentenceSplitter,
                   fallback_splitter: TokenTextSplitter, batch_num: int, total_batches: int) -> tuple:
    """Load, chunk, embed, and upsert one batch of files. Kept as its own function
    deliberately — `docs` and `nodes` are local here, so Python frees a batch's loaded
    text and parsed chunks as soon as this call returns, instead of everything from
    every batch piling up in main() for the whole run. Returns (files_indexed, n_chunks).
    """
    print(f"--- Batch {batch_num}/{total_batches} ({len(paths)} file(s)) ---")
    t_load = time.time()
    docs = load_files(paths)
    if not docs:
        print("  Nothing loaded in this batch (all failed?) — leaving manifest untouched for it.")
        return 0, 0
    print(f"  Loaded {len(docs)} document(s) in {time.time()-t_load:.1f}s")

    nodes = chunk_documents(docs, splitter, fallback_splitter)
    print(f"  -> {len(nodes):,} chunks")
    if not nodes:
        return 0, 0

    # A doc's hash is only written once every one of its chunks has been embedded
    # AND upserted — tracked via chunk_count (total per doc) vs embedded_count
    # (confirmed-upserted so far per doc). Checkpointed after every upsert flush,
    # so a crash mid-batch only loses that batch, not the whole run.
    chunk_count    = Counter(node.ref_doc_id for node in nodes)
    embedded_count = defaultdict(int)

    def flush(batch: list) -> None:
        if not batch:
            return
        with_retry(client.upsert, collection_name=config.COLLECTION, points=batch)
        newly_done = []
        for p in batch:
            doc_id = p.payload["doc_id"]
            embedded_count[doc_id] += 1
            if embedded_count[doc_id] == chunk_count[doc_id]:
                newly_done.append(doc_id)
        if newly_done:
            for doc_id in newly_done:
                try:
                    manifest[doc_id] = hash_file(doc_id)
                except OSError:
                    pass  # file vanished mid-run — just skip recording it, retried next time
            save_manifest(manifest)

    t_embed = time.time()
    points_buf = []
    done = 0
    for i in range(0, len(nodes), EMBED_BATCH):
        batch_nodes = nodes[i : i + EMBED_BATCH]
        vectors = with_retry(batch_embed, [n.get_content() for n in batch_nodes])

        for node, vec in zip(batch_nodes, vectors):
            points_buf.append(node_to_point(node, vec))

        done += len(batch_nodes)

        if len(points_buf) >= UPSERT_BATCH:
            flush(points_buf)
            points_buf = []

        elapsed = time.time() - t_embed
        rate = done / elapsed if elapsed > 0 else 0
        eta = (len(nodes) - done) / rate / 60 if rate > 0 else 0
        print(f"  {done:>6,}/{len(nodes):,}  {rate:>6.1f} chunks/s  "
              f"ETA ~{eta:.1f} min", end="\r")

    flush(points_buf)
    print()

    indexed = sum(1 for doc_id in chunk_count if embedded_count[doc_id] == chunk_count[doc_id])
    return indexed, len(nodes)


def main() -> int:
    dirs = sys.argv[1:] if len(sys.argv) > 1 else config.DOCS_DIRS

    db.init_db()
    client = qdrant_client.QdrantClient(url=config.QDRANT_URL)
    if not client.collection_exists(config.COLLECTION):
        client.create_collection(
            collection_name=config.COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )

    # doc_id is filtered on every delete_doc() call below — without an index, each of
    # those is an unindexed full-collection scan that gets slower as the index grows.
    collection_info = client.get_collection(config.COLLECTION)
    if "doc_id" not in collection_info.payload_schema:
        print("Creating payload index on doc_id (one-time)...")
        client.create_payload_index(
            collection_name=config.COLLECTION,
            field_name="doc_id",
            field_schema=qdrant_client.models.PayloadSchemaType.KEYWORD,
        )
    # file_path backs app.py's source-scope filter (config.SCOPES) — needs a text
    # index for substring matching, same reasoning as doc_id above.
    if "file_path" not in collection_info.payload_schema:
        print("Creating payload index on file_path (one-time)...")
        client.create_payload_index(
            collection_name=config.COLLECTION,
            field_name="file_path",
            field_schema=qdrant_client.models.PayloadSchemaType.TEXT,
        )

    manifest = load_manifest()

    # ── 1. Scan folders in parallel for the current set of supported files ────
    print(f"Scanning {len(dirs)} folder(s) with {LOAD_WORKERS} parallel workers...")
    t_scan = time.time()
    current_files: set[str] = set()
    with ThreadPoolExecutor(max_workers=LOAD_WORKERS) as ex:
        futures = {ex.submit(scan_folder, d): d for d in dirs}
        for fut in as_completed(futures):
            d = futures[fut]
            found = fut.result()
            print(f"  {os.path.basename(d) or d:<30} → {len(found):>5} file(s)")
            current_files.update(found)
    print(f"Scanned in {time.time()-t_scan:.1f}s\n")

    # ── 2. Diff against the manifest ───────────────────────────────────────────
    to_process = []   # new or modified — need (re-)embedding
    unchanged  = 0
    for path in current_files:
        try:
            h = hash_file(path)
        except OSError as e:
            print(f"  Warning — can't read {path}: {e}")
            db.log_ingest_failure(path, str(e))
            continue
        if manifest.get(path) == h:
            unchanged += 1
        else:
            to_process.append(path)

    # Deletions: only consider manifest entries that live under one of the scanned dirs,
    # so a partial run (e.g. `python ingest.py ~/Desktop`) can't delete other folders' docs.
    scanned_dirs = [os.path.abspath(d) for d in dirs]
    removed = [
        p for p in manifest
        if p not in current_files
        and any(os.path.abspath(p).startswith(d + os.sep) for d in scanned_dirs)
    ]

    print(f"{len(to_process)} new/modified, {unchanged} unchanged, {len(removed)} removed\n")

    if not to_process and not removed:
        print("Nothing to do — index is already up to date.")
        client.close()
        return 0

    # ── 3. Delete stale chunks (modified + removed docs) before re-adding ─────
    for path in to_process + removed:
        delete_doc(client, path)
    for path in removed:
        manifest.pop(path, None)
    if removed:
        save_manifest(manifest)  # persist deletions even if a later step fails

    if not to_process:
        client.close()
        print(f"Removed {len(removed)} deleted file(s) from the index. Nothing new to embed.")
        return 0

    # ── 4. Load + chunk + embed the new/modified files, in bounded-size batches ────
    # Each batch is loaded, chunked, embedded, and upserted before the next one starts —
    # see process_batch(). This is what keeps a big catch-up run's memory bounded to one
    # batch's documents instead of the entire to_process set.
    splitter = SentenceSplitter(chunk_size=config.CHUNK_SIZE,
                                chunk_overlap=config.CHUNK_OVERLAP)
    fallback_splitter = TokenTextSplitter(chunk_size=config.CHUNK_SIZE,
                                          chunk_overlap=config.CHUNK_OVERLAP)

    batches = [to_process[i:i + LOAD_BATCH_FILES] for i in range(0, len(to_process), LOAD_BATCH_FILES)]
    print(f"Processing {len(to_process)} file(s) in {len(batches)} batch(es) "
          f"of up to {LOAD_BATCH_FILES} file(s)...\n")

    t_total = time.time()
    total_indexed = 0
    total_chunks = 0
    for batch_num, paths in enumerate(batches, 1):
        indexed, n_chunks = process_batch(client, manifest, paths, splitter, fallback_splitter,
                                          batch_num, len(batches))
        total_indexed += indexed
        total_chunks += n_chunks

    client.close()
    elapsed = time.time() - t_total

    print(f"\nDone in {elapsed/60:.1f} min"
          + (f"  ({total_chunks/elapsed:.1f} chunks/s avg)" if elapsed > 0 else ""))
    print(f"Indexed {total_indexed}/{len(to_process)} file(s), "
          f"{total_chunks:,} chunks, into '{config.COLLECTION}' at {config.QDRANT_URL}")
    print("Now run:  python app.py   then open http://127.0.0.1:8100")
    return 0 if total_indexed > 0 or len(to_process) == 0 else 1


if __name__ == "__main__":
    # Lowest scheduling priority — this is a long-running batch job with no one waiting
    # on it turn-by-turn. Left at normal priority it competes for every CPU core with
    # app.py's interactive query-time reranking (see RERANK_THREADS in config.py),
    # which is a real, measured problem: a large catch-up run made retrieve() several
    # times slower for anyone asking a question while it was running.
    if hasattr(os, "nice"):
        try:
            os.nice(19)
        except OSError:
            pass
    sys.exit(main())
