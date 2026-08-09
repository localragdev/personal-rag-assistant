# Build your own personal RAG assistant

A private, single-user RAG (retrieval-augmented generation) assistant over **your own
documents**, running entirely on hardware you control. LlamaIndex + Ollama + Qdrant + SQLite.
No multi-user auth, no SSO, no per-item permissions, no cloud AI calls — you're the only user,
you own all the docs, and nothing leaves your machine(s).

Started as a general personal-document assistant, and grew a second life as a genuinely capable
**biblical-studies research tool**: point it at a corpus of commentary, lecture transcripts, and
academic papers (a Michael Heiser / Divine Council Worldview / Unseen Realm collection, in the
install this was built against) and add a local Bible translation, and it can quote the actual
verse text for any reference you mention — not paraphrase it from the model's own memory of
whichever translation it happened to see most in training — right alongside your own indexed
commentary discussing it. See [Verse-aware retrieval](#verse-aware-retrieval-optional) below.

> **⚠️ For research and personal use only.** This assistant can make mistakes, even when it
> cites a source. Never treat its answers as a source of truth — always check the cited
> document yourself before relying on anything it tells you.

## What it does

- Indexes your documents (PDF, Word, PowerPoint, text, markdown) into a local vector store
- Answers questions about them in a local web chat, with clickable citations back to the
  original files (rendered readably even for raw `.txt`/`.md` sources — including reflowing
  hard-wrapped scraped text and correctly ordering right-to-left scripts like Hebrew or Arabic)
- Streams answers, renders markdown, flags low-confidence answers so you know when to be
  skeptical, and lets you stop generation early or regenerate an answer
- Attach a file to a single conversation (read once as context) without adding it to your
  permanent index — separate from the folders you index via `ingest.py`
- Keeps conversation history (multi-turn follow-ups, browsable/deletable past conversations)
- Re-indexes incrementally — only new/changed files get re-embedded, not your whole corpus —
  and one malformed document can't take the whole run down with it
- Runs a "General knowledge" mode too, for questions that aren't about your documents
- Follows your OS/browser dark mode automatically; every control has a hover tooltip
- Named workspaces: restrict a question to one slice of your corpus (a topic, a project, a
  language) via a toggle button, instead of always searching everything — see `SCOPES` in
  `local_settings.py.example`
- Optional verse-aware retrieval for a biblical-studies corpus: recognizes a reference like
  "Deut 32:8-9" in your question and shows the exact translation text as its own citation
  card, deterministically — not left to the model to recite correctly from memory. See
  [below](#verse-aware-retrieval-optional)
- Shows generation speed (tokens/sec) under each answer, and a "Searching your documents..."
  indicator the moment you ask — retrieval and reranking happen before the model can produce
  a single token, which can take several seconds; better to show that it's working than a
  silent blank cursor
- Optional voice I/O — speak your question instead of typing (local Whisper), have answers
  read aloud (local Piper TTS). See [below](#voice-io-optional)

## Hardware

|  | Minimum | Recommended |
|---|---|---|
| GPU | None — CPU-only inference works, just slow | 16GB VRAM (e.g. RTX 4060 Ti 16GB, RX 9060 XT) |
| RAM | 16GB | 32GB |
| Storage | A few GB for models + your corpus | SSD; budget for your corpus size plus Qdrant's index (roughly the same order of magnitude as your raw document size) |
| LLM size | 7-8B (e.g. `llama3.1:8b`) | 14B (e.g. `qwen3:14b`) |

The embedding model (`nomic-embed-text`, ~274MB) and reranker (`bge-reranker-base`) are both
small and run fine on CPU regardless of tier — the GPU is really only about how fast/large an
answer-generation model you can run. Every number above is a floor for it working at all, not a
guess: this exact stack has been run end-to-end at both a 16GB-VRAM/14B-model configuration and,
for the reranker/embedding pieces, on CPU alone.

If you're on the minimum tier, drop to a smaller model
(`ollama pull llama3.1:8b`, then set `RAG_ANSWER_MODEL=llama3.1:8b`) rather than trying to force
a 14B model onto hardware that can't hold it — Ollama will fall back to CPU offloading and get
very slow rather than failing outright, which is a worse experience than just picking a model
that fits.

## Quick start

**1. Prerequisites**

- [Ollama](https://ollama.com), running locally, with an LLM and an embedding model pulled:
  ```bash
  ollama pull qwen3:14b          # the default in config.py — or any model that fits your GPU/RAM
  ollama pull nomic-embed-text
  ```
- [Qdrant](https://qdrant.tech), running locally (or on another machine on your LAN):
  ```bash
  docker run -d -p 6333:6333 -v ~/qdrant_storage:/qdrant/storage qdrant/qdrant
  ```
- Python 3.11 or 3.12 in a venv — some dependencies may not have wheels yet for the very latest
  Python release, so pinning to 3.11/3.12 avoids build errors during install.

**2. Install**

```bash
git clone <this repo> my-assistant
cd my-assistant

# uv handles the Python version for you — easiest option
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt

# or, with a system Python 3.11/3.12:
# python3.12 -m venv .venv && source .venv/bin/activate
# pip install -r requirements.txt
```

**3. Name it — the first thing you do**

```bash
python init.py
```

This is the only required setup step. It asks what you want to call your assistant and saves
it to `local_settings.py` (gitignored — this file is where all your personal configuration
lives, never the committed code).

**4. Point it at your documents**

Open `local_settings.py` and add:

```python
import os
DOCS_DIRS = [
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Downloads"),
    # add whatever folders you want indexed
]
```

(See `local_settings.py.example` for every setting you can override this way — Qdrant
location, Ollama location, chunk size, extra folders to exclude, etc.)

**5. Index and run**

```bash
python ingest.py     # indexes everything in DOCS_DIRS — incremental after the first run
python app.py         # open http://127.0.0.1:8100
```

`ingest.py` and `app.py` can run at the same time. Re-run `ingest.py` whenever your documents
change — it only processes what's new or modified.

## Verse-aware retrieval (optional)

If your corpus is biblical-studies material, add a local Bible translation and questions
that name a specific reference get grounded in the actual primary text — not just secondary
commentary that mentions it, and not the model's own memory of a different translation.

**1. Get a translation in standard USFM format** — one file per book, named with the usual
3-letter USFM book ID (`GEN.usfm`, `1CO.usfm`, `PSA.usfm`, ...), which is how most Bible
translations are distributed. The **[Berean Standard Bible](https://github.com/BSB-publishing/bsb2usfm)**
(Releases → `BSB_usfm.zip`) is a solid free default: modern, literal, public domain, and —
unlike most public-domain options — it follows the Dead Sea Scrolls/Septuagint reading at
disputed passages (e.g. Deut 32:8's "sons of God" rather than the Masoretic "sons of
Israel") instead of only ever the traditional Masoretic text.

**2. Point `RAG_BIBLE_PATH` at the folder of `.usfm` files** in `local_settings.py`:
```python
RAG_BIBLE_PATH = "/path/to/your/bible-translation/BSB"
RAG_BIBLE_TRANSLATION = "BSB"  # short label shown in citations — defaults to "Bible"
```

**3. Ask normally** — "What does Deut 32:8-9 say?", "Explain 1 Cor 15:3-4", "Read Psalm 82 to
me" all resolve. Full names, common abbreviations, and whole-chapter references (no verse
number) all work; see `bible.py` for the recognized book aliases.

**Why a separate citation card instead of just adding it to the prompt:** it *is* added to the
model's context too, so its prose can discuss the passage accurately — but models have a
strong prior toward whichever translation (NIV, ESV, KJV...) they saw most in training, and
will sometimes recite that from memory instead of the text actually provided, even when the
system prompt explicitly says not to (observed repeatedly with `qwen3:14b` on well-known
passages). The citation card is rendered straight from the file on disk, so what you see there
is guaranteed correct regardless of what the model's prose says.

## Files

| File | What it does |
|---|---|
| `init.py` | First-run wizard — names your assistant. |
| `config.py` | All settings. Resolves env var > `local_settings.py` > generic default. |
| `local_settings.py` | **Your personal config — gitignored, never commit this.** Created by `init.py`. |
| `local_settings.py.example` | Template showing every setting you can override. |
| `prompts.py` | System prompts, templated with your assistant's name. |
| `ingest.py` | Reads your folders → chunks → embeds → Qdrant. Incremental, crash-resilient, retries transient network errors. |
| `app.py` | The web chat: FastAPI + SSE streaming, citations, history, confidence warnings. |
| `bible.py` | Optional verse-aware retrieval — see [Verse-aware retrieval](#verse-aware-retrieval-optional). No-ops entirely if `RAG_BIBLE_PATH` isn't set. |
| `voice.py` | Optional voice I/O (speech-to-text + text-to-speech) — see [Voice I/O](#voice-io-optional). UI controls only appear if it loads successfully. |
| `db.py` | SQLite: conversation history + a log of any files that failed to index. |
| `golden_eval.py` | Regression testing — snapshot retrieval quality, diff after a pipeline change. See `golden_questions.json.example`. |
| `test_models.py` | Side-by-side comparison of two Ollama models. |
| `requirements.txt` | Python dependencies. |
| `start.sh` / `stop.sh` | Optional convenience launchers (Linux desktop only — they use `notify-send` and `xdg-open`). Start/stop `app.py` in the background with a desktop notification. Not needed if you just run `python app.py` yourself. |

## Two-machine setups (optional)

Everything above assumes one machine. If you'd rather split GPU work from storage — e.g. a
Linux box with a GPU doing inference, and a second always-on machine (a Mac Mini, a NAS, an old
laptop) holding the Qdrant data — just point `RAG_QDRANT_URL` in `local_settings.py` at the
second machine's address instead of `localhost`. Nothing else changes. If you go this route,
make sure that second machine doesn't sleep mid-index (a multi-hour ingest run dying because
the machine holding the data went to sleep is a real, previously-hit failure mode).

## Voice I/O (optional)

Talk to it instead of typing, and have it talk back — both fully local (no cloud
speech API involved, consistent with everything else here).

- **Speech-to-text**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper), CPU by
  default. Click 🎤 Speak, talk, click again to stop — the transcription is inserted into
  the question box for you to review (and edit, if it mis-heard something) before sending.
- **Text-to-speech**: [Piper](https://github.com/OHF-Voice/piper1-gpl), a fast neural TTS
  engine. Click 🔊 Speak on any answer to hear it, or turn on "Auto-speak" to have every
  answer read aloud automatically.

Both controls only appear in the UI if the dependencies are installed and a voice model is
present — otherwise they're silently absent, no error. To set up:

```bash
uv pip install faster-whisper piper-tts
python -m piper.download_voices --download-dir voices en_US-ryan-medium
```

`RAG_TTS_VOICE_PATH` in `local_settings.py` points at whichever `.onnx` voice you want —
swap in any [Piper voice](https://github.com/OHF-Voice/piper1-gpl/blob/main/VOICES.md), or
your own cloned voice if you've trained one. `RAG_STT_MODEL` picks the faster-whisper model
size (`small` by default — a good accuracy/speed balance on CPU).

## Code execution (off by default)

The chat UI has an optional "Run Code" toggle that lets you execute a code block the
assistant writes, directly on your machine. **This is disabled server-side by default** —
set `ENABLE_CODE_EXECUTION = True` in `local_settings.py` to turn it on.

Understand what you're enabling before you do: `/api/run` executes arbitrary bash/python
with no auth, on an endpoint reachable by anything running in your browser while the app
is open (there's a same-origin check, but it's not a substitute for not needing this
feature at all). Leave it off unless you actually want it and understand the risk.

## What's deliberately not here

No multi-user auth, no per-item access control, no cloud connectors, no telemetry. Single user,
single collection, you run re-index whenever you want. That's the right shape for a personal
tool — if you need multi-user permissions or SharePoint/enterprise connectors, this isn't that
project.

## Syncing cloud drives (optional)

This doesn't include a built-in OneDrive/Google Drive connector — instead, sync them to a local
folder with a tool like [rclone](https://rclone.org) (supports both, and most other cloud
storage), then add that folder to `DOCS_DIRS`. Keeping the sync and the indexing as separate
steps means you can use whatever sync tool you already trust, on whatever schedule you want.

## Roadmap (build only if you need it)

1. Hybrid (BM25 + vector) retrieval, if pure vector search misses too many keyword-style
   queries.
2. A structure-aware document extractor (e.g. Docling), if plain text extraction quality
   becomes a problem for your corpus.
3. Always-on: run `app.py` under systemd/launchd, with indexing on a schedule.

## License

MIT — see `LICENSE`.
