# CLAUDE.md

Context for Claude when working on this project.

## What this is

A private, **single-user, fully-local** RAG assistant over your own documents. LlamaIndex +
Ollama + Qdrant + SQLite. No multi-user auth, no SSO, no per-item ACL — one user, who owns all
the docs, on one machine (or two, see below). Nothing leaves the box(es) it runs on.

**This assistant's name is configurable, not hardcoded.** It's set in `local_settings.py`
(gitignored) via `python init.py`, read through `config.ASSISTANT_NAME`, and templated into
the UI title/h1 and the system prompts in `prompts.py`. Don't hardcode a name anywhere in the
committed code — if you're adding a new place the assistant refers to itself, pull it from
`config.ASSISTANT_NAME`.

## Architecture

- **Ollama** — local LLM (answer generation) + embedding model. Always local to the box doing
  the talking.
- **Qdrant** — vector store, running as a real server (not embedded/on-disk) so `ingest.py` and
  `app.py` can both hold it open at once, and so it can optionally live on a second machine.
  Two payload indexes matter: `doc_id` (keyword, used by every delete-on-reindex call) and
  `file_path` (text, used by the scope filter) — see `ingest.py`'s collection-setup block.
- **SQLite** (`db.py`) — conversation history + ingest failure log. Deliberately separate from
  Qdrant: different shape of data (small structured rows vs. vectors), different access pattern
  (row reads/writes vs. similarity search).
- **Optional two-box split**: Qdrant can run on a second machine on the LAN (set
  `RAG_QDRANT_URL` in `local_settings.py`) while `ingest.py`/`app.py` stay on the box with the
  GPU. Nothing about the code requires this — it's an optional deployment shape, not the
  default. If you set it up, keep both machines' clocks/sleep settings sane — a machine that
  sleeps mid-ingest will kill a long-running index job (see `with_retry` in `ingest.py`, added
  after exactly that happened).

## Config: env var > local_settings.py > generic default

`config.py`'s `_get()` resolves every setting in that order. `local_settings.py` is gitignored
and is where a real install's actual values live — document folders, the assistant's name, a
non-default Qdrant URL, etc. `local_settings.py.example` is the committed template showing the
shape. **Never hardcode a personal path, hostname, or name directly in a committed file** —
route it through `config.py` and put the real value in `local_settings.py`.

## Files

- `init.py` — first-run script; asks for the assistant's name, writes `local_settings.py`.
- `config.py` — all settings, resolved as above.
- `local_settings.py` / `local_settings.py.example` — personal overrides / template.
- `prompts.py` — `SYSTEM` (RAG mode) and `SYSTEM_FREE` (general-knowledge mode), both templated
  with `config.ASSISTANT_NAME` and an optional `config.EXTRA_CONTEXT` append.
- `ingest.py` — incremental indexing: content-hash manifest (`.ingest_manifest.json`, gitignored)
  skips unchanged files, checkpoints after every upsert batch (not just at the end — a crash
  mid-run should only cost the batch in flight), retries network calls with backoff, logs
  extraction failures to SQLite via `db.log_ingest_failure`.
- `app.py` — FastAPI web chat. Streams answers over SSE, renders markdown client-side, shows a
  low-confidence banner when the top rerank score is negative, supports a source-scope filter,
  serves cited source files back (`.txt`/`.md` rendered to PDF on the fly via `fpdf2`; other
  types served as-is), persists every turn to SQLite, has a History panel to reload past
  conversations.
- `db.py` — SQLite schema + access functions: `conversations`, `messages`, `ingest_failures`.
- `golden_eval.py` / `golden_questions.json` (gitignored, see `.example`) — regression harness:
  snapshots retrieval results for a fixed question set, `--compare` diffs two snapshots to catch
  quality regressions after a pipeline change (embedding model swap, chunk size tweak, reranker
  change, big re-index).
- `test_models.py` — side-by-side comparison of two Ollama models on a fixed question set.

## Running

```bash
python init.py                    # first run only — name your assistant
source .venv/bin/activate
python ingest.py                   # index config.DOCS_DIRS (incremental after the first run)
python app.py                      # serve on http://127.0.0.1:8100
```

`ingest.py` and `app.py` can run at the same time — Qdrant is a real server, not the embedded
on-disk mode, so there's no single-process lock to worry about.

## Conventions

- Local-only by default: bind 127.0.0.1, no auth, no network egress beyond Ollama/Qdrant (and
  whatever cloud-drive sync you've set up yourself, e.g. rclone).
- All config goes through `config.py`; don't hardcode paths, models, hostnames, or the
  assistant's name elsewhere.
- Before any change that mutates persistent state (Qdrant collection, SQLite, the manifest),
  think through what happens if it's interrupted halfway — this codebase has been bitten by that
  more than once (see the manifest checkpointing and retry logic in `ingest.py`).
- Keep it a single small codebase — no premature framework.

## Roadmap (build only when asked)

1. Hybrid (BM25 + vector) retrieval — would need its own text index; keep it separate from
   Qdrant rather than folding it in (same reasoning as the current Qdrant/SQLite split).
2. Docling structure-aware extraction, if plain `pypdf` extraction quality becomes a problem.
3. Always-on: `app.py` under systemd/launchd + a scheduled re-index timer (the ingest side of
   this already exists for cloud-drive syncing — see `sync-drives.sh` pattern if you built one).

## Verify after changes

- `python -m py_compile config.py ingest.py app.py db.py prompts.py` for a syntax check.
- A real smoke test needs the venv + Ollama + Qdrant: `python ingest.py <small folder>` then
  `python app.py`, ask a question whose answer is in the docs, confirm it cites the right
  source and the citation link actually opens the file.
- After a retrieval-affecting change, run `python golden_eval.py --run out.json` and
  `--compare` against your baseline before assuming nothing broke.
