#!/usr/bin/env python3
"""Local web chat over your indexed documents.

Run (after `python ingest.py`):
    python app.py            # then open http://127.0.0.1:8100

Retrieves top RETRIEVE_K chunks, reranks to TOP_K with bge-reranker, streams
the answer token-by-token from config.ANSWER_MODEL, then sends sources as a final event.
"""
import html
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime

import qdrant_client
import torch
import uvicorn
from bidi.algorithm import get_display
from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fpdf import FPDF
from sentence_transformers import CrossEncoder

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from qdrant_client.models import Filter, FieldCondition, MatchText
import bible
import voice
import config
import db
from prompts import SYSTEM, SYSTEM_FREE  # noqa: F401 — SYSTEM_FREE used by test_models.py

db.init_db()
logger = logging.getLogger("spock.retrieve")
logging.basicConfig(level=logging.INFO, format="%(message)s")

# Cap CPU threads the reranker's model uses — left unbounded, PyTorch grabs every core
# by default, which means it fights ingest.py (or anything else CPU-heavy) for all 12
# threads on this box instead of leaving headroom. Half is a reasonable default; override
# via RAG_RERANK_THREADS if you tune it.
torch.set_num_threads(max(1, int(config.RERANK_THREADS)))

Settings.embed_model = OllamaEmbedding(model_name=config.EMBED_MODEL,
                                       base_url=config.OLLAMA_BASE_URL)

_client    = qdrant_client.QdrantClient(url=config.QDRANT_URL)

# Single-user tool: only one generation should ever be running against Ollama at a time.
# Without this, a reloaded page (or a second question sent before the first finished)
# abandons the client side of a still-streaming request, but nothing tells Ollama to
# stop — the old generation keeps running to completion in the background, occupying
# Ollama's one generation slot and fighting the new one for GPU time.
#
# Each generation captures the current counter value as its own "ticket" and, after
# every token, checks whether it's still the latest — if not, it closes its own Ollama
# connection and stops, from its own thread. That's the important bit: an EARLIER
# attempt at this closed the *other* generation's connection cross-thread, which turned
# out not to reliably interrupt a blocked socket read (confirmed directly — both
# connections stayed ESTABLISHED, actively fighting for GPU, instead of the old one
# actually stopping). Voluntary self-abort avoids that class of bug entirely; simple
# int increment/compare is safe enough here without a lock (GIL covers atomicity, and
# the failure mode of a rare race is one extra token generated, not a stuck state).
_generation_ticket = 0
_vstore    = QdrantVectorStore(client=_client, collection_name=config.COLLECTION)
_retriever = VectorStoreIndex.from_vector_store(_vstore).as_retriever(
    similarity_top_k=config.RETRIEVE_K)
# Plain sentence-transformers CrossEncoder instead of LlamaIndex's SentenceTransformerRerank
# wrapper — the wrapper hardcodes max_length=512 with no way to override it, and truncating
# input is one of the two cheap wins here (see config.RERANK_MAX_LENGTH). Small enough to
# just own directly rather than fight the wrapper's defaults.
_reranker_model = CrossEncoder(config.RERANK_MODEL, max_length=config.RERANK_MAX_LENGTH, device="cpu")

# Voice I/O is only surfaced in the UI if it's actually usable — dependencies importable
# and the TTS voice model file present. Doesn't load either model yet (voice.py does
# that lazily on first real use); this is just an availability check.
try:
    import faster_whisper  # noqa: F401
    import piper  # noqa: F401
    VOICE_ENABLED = os.path.isfile(config.TTS_VOICE_PATH)
except ImportError:
    VOICE_ENABLED = False


def _rerank(question: str, nodes: list, top_n: int) -> list:
    if not nodes:
        return nodes
    pairs = [(question, n.get_content()) for n in nodes]
    scores = _reranker_model.predict(pairs)
    for n, s in zip(nodes, scores):
        n.score = float(s)
    return sorted(nodes, key=lambda n: -(n.score or 0))[:top_n]


def _parse_source(node) -> dict:
    """Extract clean title, date, page, and type from a retrieved node."""
    fname = node.metadata.get("file_name", "?")
    page  = node.metadata.get("page_label") or node.metadata.get("page_number")

    # "sourcetype__title.txt" naming convention, e.g. "naked_bible__NB-135-Transcript.txt"
    m = re.match(r'^([a-z_]+)__(.+)\.txt$', fname)
    if m:
        src_type = m.group(1).replace("_", " ").title()
        title    = m.group(2).replace("_", " ")
        date     = None
    # Blog exports: "2023-01-15_post-slug.txt"
    elif re.match(r'^\d{4}-\d{2}-\d{2}_', fname):
        date     = fname[:10]
        src_type = "Blog"
        title    = fname[11:].rsplit(".", 1)[0].replace("-", " ").replace("_", " ")
    else:
        src_type = ""
        title    = fname.rsplit(".", 1)[0].replace("-", " ").replace("_", " ")
        date     = node.metadata.get("creation_date", "")[:10] or None

    return {
        "file":  fname,
        "path":  node.metadata.get("file_path", ""),
        "title": title[:120],
        "date":  date or "",
        "page":  str(page) if page else "",
        "type":  src_type,
        "score": round(node.score or 0, 3),
    }


def retrieve_scoped(question: str, text_match: str):
    """Retrieval path for a source-scoped query (see config.SCOPES) — bypasses the
    llama-index retriever and filters directly in Qdrant on file_path, since the
    scope is a substring match rather than the exact-match filters llama-index's
    MetadataFilters cleanly support."""
    query_vector = Settings.embed_model.get_query_embedding(question)
    qfilter = Filter(must=[FieldCondition(key="file_path", match=MatchText(text=text_match))])
    hits = _client.query_points(
        collection_name=config.COLLECTION, query=query_vector,
        limit=config.RETRIEVE_K, query_filter=qfilter, with_payload=True,
    ).points
    return [NodeWithScore(node=TextNode.from_json(h.payload["_node_content"]), score=h.score)
            for h in hits]


def retrieve(question: str, scope: str | None = None):
    scope_def = next((s for s in config.SCOPES if s["key"] == scope), None) if scope else None
    t0 = time.perf_counter()
    if scope_def:
        nodes = retrieve_scoped(question, scope_def["match"])
    else:
        # Embedding + Qdrant search happen inside as_retriever()'s retrieve() as one
        # call — not separately timeable without reaching into llama-index internals,
        # so this covers both stages together (retrieve_scoped's manual path above
        # does split them, since it calls each explicitly).
        nodes = _retriever.retrieve(question)
    t1 = time.perf_counter()
    nodes = _rerank(question, nodes, config.TOP_K)
    t2 = time.perf_counter()
    logger.info(f"retrieve(): search={t1-t0:.2f}s rerank={t2-t1:.2f}s total={t2-t0:.2f}s "
                f"({len(nodes)} nodes, scoped={bool(scope_def)})")
    context = "\n\n---\n\n".join(
        f"[Source: {n.metadata.get('file_name', 'document')}]\n{n.get_content()}"
        for n in nodes)

    # Verse-aware retrieval: if the question names a specific reference (e.g. "Deut
    # 32:8-9"), pull the actual primary-source text so the model reads it directly
    # instead of only ever seeing secondary commentary that mentions it. Bonus on top
    # of normal RAG, never a dependency of it — silently absent when config.BIBLE_PATH
    # isn't set or the reference doesn't resolve.
    #
    # verses is returned separately and rendered as its own block in the UI rather than
    # trusted to the model's prose — models have a strong prior toward whichever
    # translation (NIV/ESV/KJV) they saw most in training and will sometimes recite
    # that from memory instead of the WEB text actually provided, even when the system
    # prompt explicitly says not to (observed with qwen3:14b on well-known passages).
    # It's still included in `context` below so the model can *discuss* it accurately;
    # the UI block is what guarantees the user sees the real text regardless.
    verses = bible.lookup_all(question)
    if verses:
        verse_context = "\n\n---\n\n".join(
            f"[Source: {config.BIBLE_TRANSLATION} Bible]\n{bible.format_for_context(v)}" for v in verses)
        context = verse_context + ("\n\n---\n\n" + context if context else "")

    seen, sources = set(), []
    for n in nodes:
        key = (n.metadata.get("file_name", "?"),
               n.metadata.get("page_label") or n.metadata.get("page_number"))
        if key not in seen:
            seen.add(key)
            sources.append(_parse_source(n))
    top = round(max((n.score or 0) for n in nodes), 3) if nodes else 0.0
    return context, sources, top, verses


MAX_HISTORY_TURNS = 10  # prior Q&A pairs sent for conversation context


def stream_answer(question: str, free: bool = False, scope: str | None = None,
                   history: list | None = None, conversation_id: int | None = None,
                   attachment: dict | None = None):
    history = history or []
    if conversation_id is None:
        conversation_id = db.create_conversation(question)

    if free:
        system_content = SYSTEM_FREE
        sources, top, verses = [], 0.0, []
    else:
        context, sources, top, verses = retrieve(question, scope=scope)
        system_content = SYSTEM + "\n\nDocument excerpts:\n\n" + context
    # Ad-hoc attachment: extracted at upload time (see /api/attach), never written to
    # Qdrant or the manifest — it exists only in this conversation's messages, not the
    # permanent library, so it's kept separate from the retrieved `context` above.
    if attachment and attachment.get("text"):
        system_content += (
            "\n\nThe user has attached a file for this conversation only (it is not part "
            f"of the indexed document library): {attachment.get('filename', 'attachment')}\n\n"
            + attachment["text"]
        )
    # History carries only the raw Q/A text of prior turns — not their retrieved doc
    # excerpts — so the prompt doesn't balloon with duplicate context every turn.
    messages = [{"role": "system", "content": system_content}]
    for turn in history[-MAX_HISTORY_TURNS:]:
        qtext = str(turn.get("q", "")).strip()
        atext = str(turn.get("a", "")).strip()
        if qtext:
            messages.append({"role": "user", "content": qtext})
        if atext:
            messages.append({"role": "assistant", "content": atext})
    messages.append({"role": "user", "content": question})
    req = urllib.request.Request(
        config.OLLAMA_BASE_URL + "/api/chat",
        # think=False via the API param, not an in-prompt "/no_think" instruction —
        # the latter was silently unreliable: qwen3:14b would still emit a full
        # chain-of-thought "thinking" segment (invisible to the user, since only
        # `content` is streamed to the UI) before any real answer content, measured
        # adding 20+ seconds of dead air per query. The API param is honored
        # correctly (verified directly against Ollama: empty thinking field,
        # immediate content).
        data=json.dumps({"model": config.ANSWER_MODEL, "messages": messages, "think": False,
                         "stream": True, "options": {"temperature": 0.2}}).encode(),
        headers={"Content-Type": "application/json"})
    global _generation_ticket
    _generation_ticket += 1
    my_ticket = _generation_ticket

    answer = ""
    perf = {}
    superseded = False
    resp = urllib.request.urlopen(req, timeout=300)
    try:
        for raw in resp:
            if _generation_ticket != my_ticket:
                # A newer question has been asked since this one started — stop
                # generating for an answer nobody's waiting for anymore, rather than
                # run to completion unseen and fight the new one for GPU time.
                superseded = True
                break
            if not raw.strip():
                continue
            chunk = json.loads(raw)
            token = chunk.get("message", {}).get("content", "")
            if token:
                answer += token
                yield f"data: {json.dumps({'t': token})}\n\n"
            if chunk.get("done"):
                # Ollama reports these on the final chunk of every /api/chat stream —
                # eval_duration is nanoseconds spent generating eval_count tokens
                # (excludes prompt processing, which is prompt_eval_count/_duration).
                eval_count = chunk.get("eval_count")
                eval_ns = chunk.get("eval_duration")
                if eval_count and eval_ns:
                    perf = {
                        "tokens": eval_count,
                        "tokens_per_sec": round(eval_count / (eval_ns / 1e9), 1),
                        "prompt_tokens": chunk.get("prompt_eval_count"),
                    }
                break
    finally:
        resp.close()  # always safe here — always called from this generation's own thread

    if superseded:
        return

    db.save_message(conversation_id, len(history), question, answer, free, scope, top, sources)
    yield f"data: {json.dumps({'done': True, 'sources': sources, 'verses': verses, 'top': top, 'perf': perf, 'conversation_id': conversation_id})}\n\n"


app = FastAPI(title=config.ASSISTANT_NAME)

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>__ASSISTANT_NAME__</title>
<style>
 :root{
   --bg:#fff;--text:#1a2233;--text-dim:#5a6b7b;--text-muted:#8a97a6;
   --border:#e3e8ee;--border-strong:#cbd5e0;--border-accent:#d0dae6;
   --accent:#2b6cb0;--accent-bg:#e8f0f7;--accent-bg2:#f0f4f8;
   --card-bg:#f6f8fa;--panel-bg:#fff;
   --code-bg:#e8edf2;--code-block-border:#d0d7de;--code-header-bg:#f0f3f6;--code-lang:#57606a;
   --warn-bg:#fff8e6;--warn-border:#f0d894;--warn-text:#7a5c00;
   --ok-bg:#e8f5e9;--ok-text:#2e7d32;
   --run-out-bg:#fafafa;--run-out-text:#888;
   --run-ok-bg:#f0faf4;--run-ok-text:#1a4731;--run-ok-border:#d0e8d8;
   --run-err-bg:#fff5f5;--run-err-text:#7d1a1a;--run-err-border:#e8d0d0;
   --clear-bg:#fdeceb;--clear-text:#b3261e;--clear-border:#f3c6c2;
   --attach-warn:#b36b00;
 }
 @media (prefers-color-scheme:dark){
   :root{
     --bg:#12161c;--text:#dde3ea;--text-dim:#9aa7b6;--text-muted:#7a8695;
     --border:#2a323d;--border-strong:#3a4552;--border-accent:#33404e;
     --accent:#4a95d6;--accent-bg:#1b2a3a;--accent-bg2:#19212b;
     --card-bg:#1a2029;--panel-bg:#171c24;
     --code-bg:#232b36;--code-block-border:#333d4a;--code-header-bg:#1b222b;--code-lang:#9aa7b6;
     --warn-bg:#2e2712;--warn-border:#5c4b1a;--warn-text:#e0c063;
     --ok-bg:#12271a;--ok-text:#6fcf87;
     --run-out-bg:#1b1f24;--run-out-text:#9aa7b6;
     --run-ok-bg:#12271f;--run-ok-text:#7fe0a8;--run-ok-border:#1f4a35;
     --run-err-bg:#2e1616;--run-err-text:#e0817a;--run-err-border:#5c2a2a;
     --clear-bg:#2e1616;--clear-text:#e0817a;--clear-border:#5c2a2a;
     --attach-warn:#e0a34a;
   }
 }
 body{font-family:system-ui,Segoe UI,Arial;max-width:860px;margin:40px auto;padding:0 16px;
      color:var(--text);background:var(--bg)}
 body.dragover{outline:3px dashed var(--accent);outline-offset:-3px}
 h1{font-size:20px;color:var(--accent)}
 .turn-ans{white-space:pre-wrap;background:var(--card-bg);border:1px solid var(--border);border-radius:8px;
      padding:16px;min-height:40px;line-height:1.6}
 .turn-ans p{margin:0 0 12px 0}
 .turn-ans p:last-child{margin-bottom:0}
 .turn-ans ul,.turn-ans ol{margin:0 0 12px 0;padding-left:24px}
 .turn-ans li{margin-bottom:4px}
 .turn-ans h3,.turn-ans h4,.turn-ans h5,.turn-ans h6{margin:16px 0 8px 0;color:var(--text)}
 .turn-ans code{background:var(--code-bg);border-radius:3px;padding:1px 5px;font-family:monospace;font-size:0.92em}
 .turn-ans strong{font-weight:700}
 .cursor{display:inline-block;width:2px;height:1em;background:var(--accent);
         vertical-align:text-bottom;animation:blink .7s steps(1) infinite}
 @keyframes blink{0%,100%{opacity:1}50%{opacity:0}}
 .src{font-size:13px;color:var(--text-dim);margin-top:8px}
 .citations{margin-top:12px;display:flex;flex-direction:column;gap:6px}
 .cite-card{background:var(--accent-bg2);border:1px solid var(--border-accent);border-left:3px solid var(--accent);
            border-radius:6px;padding:8px 12px;font-size:13px}
 .cite-title{font-weight:600;color:var(--text);margin-bottom:2px}
 .cite-title a{color:inherit;text-decoration:none}
 .cite-title a:hover{color:var(--accent);text-decoration:underline}
 .cite-meta{color:var(--text-dim);display:flex;flex-wrap:wrap;gap:10px}
 .cite-meta span::before{margin-right:3px}
 .cite-type{color:var(--accent);font-weight:500}
 .cite-score{color:var(--text-muted);font-size:12px}
 textarea{width:100%;min-height:70px;max-height:320px;padding:10px;border:1px solid var(--border-strong);
          border-radius:8px;font-size:15px;box-sizing:border-box;background:var(--panel-bg);color:var(--text);
          font-family:inherit;overflow-y:auto}
 button{margin-top:8px;padding:9px 18px;background:var(--accent);color:#fff;
        border:0;border-radius:8px;font-size:15px;cursor:pointer}
 button:disabled{background:#93b4d4;cursor:default}
 #btn.stop-btn{background:var(--clear-text)}
 .mode-toggle{display:inline-flex;border:1px solid var(--accent);border-radius:8px;overflow:hidden;margin-left:8px;vertical-align:middle}
 .mode-toggle button{margin:0;padding:8px 14px;border:0;border-radius:0;font-size:14px;background:var(--accent-bg);color:var(--accent);cursor:pointer}
 .mode-toggle button.active{background:var(--accent);color:#fff}
 .mode-toggle button:first-child{border-right:1px solid var(--accent)}
 #runtoggle{background:var(--ok-bg);color:#2e7d32;border:1px solid #2e7d32;margin-left:12px}
 #runtoggle.on{background:#2e7d32;color:#fff}
 .muted{color:var(--text-muted);font-size:12px;margin-top:6px}
 .codeblock{margin:10px 0;border:1px solid var(--code-block-border);border-radius:6px;overflow:hidden}
 .codeheader{display:flex;align-items:center;gap:8px;background:var(--code-header-bg);padding:4px 10px;border-bottom:1px solid var(--code-block-border)}
 .codelang{color:var(--code-lang);font-family:monospace;font-weight:bold;font-size:12px;flex:1}
 .cbtn{margin:0;padding:3px 10px;font-size:12px;border-radius:4px}
 .ghost-btn{background:var(--accent-bg2);color:var(--text-dim);border:1px solid var(--border-strong)}
 .reviewbtn{background:var(--accent-bg);color:var(--accent);border:1px solid var(--accent)}
 .runbtn{background:#2e7d32;color:#fff;border:0}
 .runbtn:hover:not(:disabled){background:#1b5e20}
 .codeblock pre{margin:0;padding:12px;background:var(--card-bg);overflow-x:auto;font-size:13px;line-height:1.5}
 .codeblock code{font-family:monospace}
 .codeout{font-family:monospace;font-size:13px;padding:8px 12px;white-space:pre-wrap;display:none}
 .codeout.running{display:block;color:var(--run-out-text);background:var(--run-out-bg)}
 .codeout.ok{display:block;color:var(--run-ok-text);background:var(--run-ok-bg);border-top:1px solid var(--run-ok-border)}
 .codeout.err{display:block;color:var(--run-err-text);background:var(--run-err-bg);border-top:1px solid var(--run-err-border)}
 .turn-confidence{display:none;margin-top:12px;padding:10px 14px;border-radius:8px;font-size:13px;
                  background:var(--warn-bg);border:1px solid var(--warn-border);color:var(--warn-text)}
 .turn-confidence.show{display:block}
 .turn{margin-top:24px;padding-top:20px;border-top:1px solid var(--border)}
 .turn:first-child{margin-top:16px;padding-top:0;border-top:0}
 .turn-q{font-weight:600;color:var(--accent);margin-bottom:8px}
 .turn-q::before{content:"Q: "}
 .copy-turn-btn{margin-top:8px}
 #historyPanel{display:none;margin-top:12px;border:1px solid var(--border-accent);border-radius:8px;
               max-height:320px;overflow-y:auto;background:var(--panel-bg)}
 .history-item{padding:10px 14px;border-bottom:1px solid var(--border);cursor:pointer;display:flex;
               justify-content:space-between;align-items:center;gap:8px}
 .history-item:last-child{border-bottom:0}
 .history-item:hover{background:var(--accent-bg2)}
 .history-title{font-size:14px;color:var(--text)}
 .history-date{font-size:12px;color:var(--text-muted);margin-top:2px}
 .history-delete{color:var(--clear-text);text-decoration:none;font-size:13px;flex-shrink:0;padding:2px 6px}
 .history-delete:hover{text-decoration:underline}
 #attachmentChip{display:none;margin:6px 0;padding:6px 10px;background:var(--accent-bg2);
                 border:1px solid var(--border-strong);border-radius:6px;font-size:13px;color:var(--accent)}
 #attachmentChip a{color:var(--clear-text);text-decoration:none;margin-left:8px}
 #attachmentChip a:hover{text-decoration:underline}
 #disclaimer{font-size:12px;color:var(--warn-text);background:var(--warn-bg);border:1px solid var(--warn-border);
             border-radius:6px;padding:8px 12px;margin-bottom:14px}
 @media print{
   #q,#attachmentChip,#attachBtn,#fileInput,#btn,#runtoggle,#newConvBtn,#historyBtn,
   #historyPanel,.mode-toggle,#disclaimer,.muted,.cursor,.cbtn{display:none!important}
   body{background:#fff;color:#000}
   .turn{break-inside:avoid;border-top-color:#ccc}
   .turn-ans{background:none;border-color:#ccc}
 }
</style></head><body>
 <h1>__ASSISTANT_NAME__</h1>
 <div id="disclaimer">For research and personal use only. __ASSISTANT_NAME__ can make mistakes —
   always verify anything important against the original source material, not just the answer below.</div>
 <div class="muted" id="modeLabel">Local &amp; private — answers come only from your indexed documents.</div>
 <span class="mode-toggle" title="Answer using only your indexed documents, with citations back to the source files">
   <button id="modeDoc" class="active" onclick="setMode(false)">📄 Docs</button>
   <button id="modeGen" onclick="setMode(true)" title="Answer from general knowledge — your documents are not searched, no citations">🧠 General</button>
 </span>
 <span class="mode-toggle" id="scopeToggle" style="display:none"></span>
 <button id="runtoggle" onclick="toggleRun()" title="Allow __ASSISTANT_NAME__ to run code snippets it writes, in a sandbox, and show you the output" style="display:none">▶ Run Code: Off</button>
 <button id="autoSpeakToggle" class="ghost-btn" onclick="toggleAutoSpeak()" title="Automatically read each answer aloud (using the local Piper voice) as soon as it finishes" style="margin-left:12px;display:none">🔇 Auto-speak: Off</button>
 <input type="file" id="fileInput" style="display:none" accept=".pdf,.docx,.doc,.pptx,.txt,.md" onchange="onFileSelected()">
 <button id="attachBtn" class="ghost-btn" onclick="document.getElementById('fileInput').click()" title="Attach a file for this conversation only — read once and used as context, never added to your permanent document library" style="margin-left:12px">📎 Attach</button>
 <button id="newConvBtn" class="ghost-btn" onclick="newConversation()" title="Start a fresh conversation on screen — your saved history is not deleted" style="margin-left:12px">🗑 New Conversation</button>
 <button id="historyBtn" class="ghost-btn" onclick="toggleHistory()" title="Browse, reopen, or delete your saved conversations" style="margin-left:8px">📜 History</button>
 <div id="historyPanel">
   <div id="historyClearRow" style="padding:8px 14px;border-bottom:1px solid var(--border);text-align:right">
     <button id="clearHistoryBtn" onclick="clearHistory()" title="Permanently delete every saved conversation — cannot be undone" style="background:var(--clear-bg);color:var(--clear-text);border:1px solid var(--clear-border);font-size:13px;padding:4px 10px">🗑 Clear All History</button>
   </div>
   <div id="historyList"></div>
 </div>
 <div id="attachmentChip"></div>
 <textarea id="q" placeholder="Ask about your documents..." title="Ctrl+Enter to send"></textarea><br>
 <button id="btn" onclick="handleAskClick()" title="Send your question (or press Ctrl+Enter)">Ask</button>
 <button id="micBtn" class="ghost-btn" onclick="toggleRecording()" title="Speak your question instead of typing it — click to start recording, click again to stop and transcribe" style="margin-left:8px;display:none">🎤 Speak</button>
 <div id="conversation"></div>
 <div class="muted" id="stats" style="margin-top:24px"></div>
<script>
let freeMode = false;
let scopeMode = null;
let codeRunEnabled = false;
let history = [];
let conversationId = null;
let attachment = null; // {filename, text} — one-off, this-chat-only; never sent to ingest/Qdrant
const SCOPES = __SCOPES_JSON__;
const ASSISTANT_NAME = __ASSISTANT_NAME_JSON__;
const BIBLE_TRANSLATION = __BIBLE_TRANSLATION_JSON__;
const CODE_EXEC_ENABLED = __CODE_EXEC_ENABLED_JSON__;
const VOICE_ENABLED = __VOICE_ENABLED_JSON__;

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function initScopeToggle() {
  if (!SCOPES.length) return;
  const el = document.getElementById('scopeToggle');
  el.innerHTML = '';
  const allBtn = document.createElement('button');
  allBtn.id = 'scopeAll';
  allBtn.className = 'active';
  allBtn.textContent = '📚 All Docs';
  allBtn.title = 'Search your entire indexed document library';
  allBtn.onclick = () => setScope(null);
  el.appendChild(allBtn);
  for (const s of SCOPES) {
    const btn = document.createElement('button');
    btn.className = 'scope-btn';
    btn.dataset.key = s.key;
    btn.textContent = (s.icon || '') + ' ' + s.label;
    btn.title = 'Restrict search to files matching \\u201c' + s.match + '\\u201d, instead of your whole library';
    btn.onclick = () => setScope(s.key);
    el.appendChild(btn);
  }
  if (!freeMode) el.style.display = 'inline-flex';
}

function setMode(free) {
  freeMode = free;
  document.getElementById('modeDoc').classList.toggle('active', !free);
  document.getElementById('modeGen').classList.toggle('active', free);
  const label = document.getElementById('modeLabel');
  if (free) {
    label.textContent = 'General knowledge mode — ' + ASSISTANT_NAME + ' will answer from its own knowledge, not your documents.';
    document.getElementById('q').placeholder = 'Ask anything...';
  } else {
    label.textContent = 'Local & private — answers come only from your indexed documents.';
    document.getElementById('q').placeholder = 'Ask about your documents...';
  }
  document.getElementById('scopeToggle').style.display = (free || !SCOPES.length) ? 'none' : 'inline-flex';
}

function setScope(s) {
  scopeMode = s;
  document.querySelectorAll('#scopeToggle button').forEach(b => {
    b.classList.toggle('active', b.id === 'scopeAll' ? !s : b.dataset.key === s);
  });
}

function toggleRun() {
  codeRunEnabled = !codeRunEnabled;
  const btn = document.getElementById('runtoggle');
  btn.textContent = '\\u25B6 Run Code: ' + (codeRunEnabled ? 'On' : 'Off');
  codeRunEnabled ? btn.classList.add('on') : btn.classList.remove('on');
  document.querySelectorAll('.turn-ans').forEach(el => {
    if (el.dataset.raw) el.innerHTML = renderWithCodeBlocks(el.dataset.raw);
  });
}

// --- Voice I/O ---------------------------------------------------------------
let autoSpeak = false;
let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;

function updateAutoSpeakLabel() {
  const btn = document.getElementById('autoSpeakToggle');
  btn.textContent = (autoSpeak ? '\\uD83D\\uDD0A' : '\\uD83D\\uDD07') + ' Auto-speak: ' + (autoSpeak ? 'On' : 'Off');
  autoSpeak ? btn.classList.add('on') : btn.classList.remove('on');
}

function toggleAutoSpeak() {
  autoSpeak = !autoSpeak;
  localStorage.setItem('autoSpeak', autoSpeak);
  updateAutoSpeakLabel();
}

async function speakText(text, btn) {
  if (!text) return;
  const original = btn ? btn.textContent : null;
  if (btn) { btn.textContent = '\\u23F3 Speaking...'; btn.disabled = true; }
  try {
    const resp = await fetch('/api/speak', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text})
    });
    if (!resp.ok) throw new Error('TTS request failed');
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audio.onended = () => URL.revokeObjectURL(url);
    await audio.play();
  } catch (e) {
    console.error('speakText failed:', e);
  } finally {
    if (btn) { btn.textContent = original; btn.disabled = false; }
  }
}

async function toggleRecording() {
  const micBtn = document.getElementById('micBtn');
  if (isRecording) {
    mediaRecorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
  } catch (e) {
    alert('Microphone access denied or unavailable: ' + e.message);
    return;
  }
  recordedChunks = [];
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
  mediaRecorder.onstop = async () => {
    stream.getTracks().forEach(t => t.stop());
    isRecording = false;
    micBtn.textContent = '\\u23F3 Transcribing...';
    micBtn.disabled = true;
    try {
      const blob = new Blob(recordedChunks, {type: 'audio/webm'});
      const form = new FormData();
      form.append('file', blob, 'recording.webm');
      const resp = await fetch('/api/transcribe', {method: 'POST', body: form});
      const data = await resp.json();
      if (data.error) throw new Error(data.error);
      const qEl = document.getElementById('q');
      qEl.value = (qEl.value ? qEl.value + ' ' : '') + data.text;
      qEl.focus();
    } catch (e) {
      alert('Transcription failed: ' + e.message);
    } finally {
      micBtn.textContent = '\\uD83C\\uDFA4 Speak';
      micBtn.disabled = false;
    }
  };
  mediaRecorder.start();
  isRecording = true;
  micBtn.textContent = '\\u23F9 Stop Recording';
}

function copyForReview(btn) {
  const block = btn.closest('.codeblock');
  const lang = block.querySelector('.codelang').textContent;
  const code = block.querySelector('pre code').textContent;
  const prompt = 'Please review this code before I run it:\\n\\n```' + lang + '\\n' + code + '\\n```';
  navigator.clipboard.writeText(prompt).then(() => {
    const orig = btn.textContent;
    btn.textContent = '\\u2713 Copied!';
    setTimeout(() => { btn.textContent = orig; }, 1500);
  });
}

function copyText(text, btn) {
  navigator.clipboard.writeText(text).then(() => {
    const orig = btn.textContent;
    btn.textContent = '\\u2713 Copied!';
    setTimeout(() => { btn.textContent = orig; }, 1500);
  });
}

function newConversation() {
  history = [];
  conversationId = null;
  attachment = null;
  renderAttachmentChip();
  document.getElementById('conversation').innerHTML = '';
}

function appendTurnSkeleton(displayQ, rawQ) {
  const conv = document.getElementById('conversation');
  const turn = document.createElement('div');
  turn.className = 'turn';
  turn.dataset.question = rawQ !== undefined ? rawQ : displayQ;
  turn.innerHTML =
    '<div class="turn-q"></div>' +
    '<div class="turn-ans"><span class="cursor"></span></div>' +
    '<div class="muted turn-perf" style="font-size:12px;margin-top:4px"></div>' +
    '<button class="cbtn reviewbtn copy-turn-btn" title="Copy this answer\\u2019s text to your clipboard" style="display:none">\\uD83D\\uDCCB Copy</button>' +
    '<button class="cbtn reviewbtn copy-sources-btn" title="Copy the list of cited sources to your clipboard" style="display:none">\\uD83D\\uDCC4 Copy Sources</button>' +
    '<button class="cbtn reviewbtn regen-btn" title="Ask this same question again as a new answer below (does not replace this one)" style="display:none">\\uD83D\\uDD01 Regenerate</button>' +
    '<button class="cbtn reviewbtn speak-btn" title="Read this answer aloud" style="display:none">\\uD83D\\uDD0A Speak</button>' +
    '<div class="turn-confidence"></div>' +
    '<div class="citations turn-verses"></div>' +
    '<div class="citations turn-citations"></div>';
  turn.querySelector('.turn-q').textContent = displayQ;
  conv.appendChild(turn);
  return {
    turn: turn,
    ansEl: turn.querySelector('.turn-ans'),
    confEl: turn.querySelector('.turn-confidence'),
    perfEl: turn.querySelector('.turn-perf'),
    verseEl: turn.querySelector('.turn-verses'),
    citEl: turn.querySelector('.turn-citations'),
    copyBtn: turn.querySelector('.copy-turn-btn'),
    copySourcesBtn: turn.querySelector('.copy-sources-btn'),
    regenBtn: turn.querySelector('.regen-btn'),
    speakBtn: turn.querySelector('.speak-btn'),
  };
}

function sourcesToText(sources) {
  if (!sources || !sources.length) return '';
  return 'Sources:\\n' + sources.map(s => {
    const title = s.title || s.file;
    let line = '- ' + title;
    if (s.file && s.title && s.file !== s.title) line += ' (' + s.file + ')';
    if (s.page) line += ', p. ' + s.page;
    return line;
  }).join('\\n');
}

function renderPerf(el, perf) {
  if (!perf || !perf.tokens_per_sec) { el.textContent = ''; return; }
  let line = perf.tokens + ' tokens \\u00B7 ' + perf.tokens_per_sec + ' tok/s';
  if (perf.prompt_tokens) line += ' \\u00B7 ' + perf.prompt_tokens + ' prompt tokens';
  el.textContent = line;
}

function finalizeTurn(refs, text, sources, top, free, verses, perf) {
  refs.ansEl.dataset.raw = text;
  refs.ansEl.innerHTML = renderWithCodeBlocks(text);
  renderPerf(refs.perfEl, perf);
  renderVerses(refs.verseEl, verses);
  renderSources(refs.citEl, sources);
  renderConfidence(refs.confEl, top, free, (sources || []).length > 0);
  refs.copyBtn.style.display = 'inline-block';
  refs.copyBtn.onclick = () => copyText(text, refs.copyBtn);
  if (sources && sources.length) {
    refs.copySourcesBtn.style.display = 'inline-block';
    refs.copySourcesBtn.onclick = () => copyText(sourcesToText(sources), refs.copySourcesBtn);
  }
  refs.regenBtn.style.display = 'inline-block';
  refs.regenBtn.onclick = () => sendQuestion(refs.turn.dataset.question);
  if (VOICE_ENABLED) {
    refs.speakBtn.style.display = 'inline-block';
    refs.speakBtn.onclick = () => speakText(text, refs.speakBtn);
    if (autoSpeak) speakText(text, refs.speakBtn);
  }
}

async function refreshHistoryList() {
  const list = document.getElementById('historyList');
  list.innerHTML = '<div class="muted" style="padding:10px 14px">Loading...</div>';
  try {
    const resp = await fetch('/api/conversations');
    const convs = await resp.json();
    if (!convs.length) {
      list.innerHTML = '<div class="muted" style="padding:10px 14px">No past conversations yet.</div>';
      return;
    }
    list.innerHTML = convs.map(c =>
      '<div class="history-item" onclick="loadConversation(' + c.id + ')" title="Reopen this conversation">' +
        '<div>' +
          '<div class="history-title">' + escHtml(c.title) + '</div>' +
          '<div class="history-date">' + escHtml(c.started_at) + '</div>' +
        '</div>' +
        '<a href="#" class="history-delete" title="Delete this conversation" ' +
           'onclick="deleteConversation(event,' + c.id + ')">\\u2715</a>' +
      '</div>'
    ).join('');
  } catch(e) {
    list.innerHTML = '<div class="muted" style="padding:10px 14px">Error loading history.</div>';
  }
}

async function toggleHistory() {
  const panel = document.getElementById('historyPanel');
  if (panel.style.display === 'block') {
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'block';
  await refreshHistoryList();
}

async function deleteConversation(ev, id) {
  ev.stopPropagation();
  ev.preventDefault();
  if (!confirm('Delete this conversation? This cannot be undone.')) return;
  try {
    await fetch('/api/conversations/' + id, {method: 'DELETE'});
    if (id === conversationId) newConversation();
    await refreshHistoryList();
  } catch(e) {
    alert('Failed to delete conversation.');
  }
}

async function clearHistory() {
  if (!confirm('Delete all saved conversation history? This cannot be undone.')) return;
  const list = document.getElementById('historyList');
  try {
    await fetch('/api/conversations', {method: 'DELETE'});
    list.innerHTML = '<div class="muted" style="padding:10px 14px">No past conversations yet.</div>';
  } catch(e) {
    list.innerHTML = '<div class="muted" style="padding:10px 14px">Failed to clear history.</div>';
  }
}

async function loadConversation(id) {
  const resp = await fetch('/api/conversations/' + id);
  if (!resp.ok) return;
  const messages = await resp.json();
  document.getElementById('conversation').innerHTML = '';
  history = [];
  conversationId = id;
  attachment = null;
  renderAttachmentChip();
  for (const m of messages) {
    const refs = appendTurnSkeleton(m.question, m.question);
    finalizeTurn(refs, m.answer, m.sources, m.top_score, m.free);
    history.push({q: m.question, a: m.answer});
  }
  document.getElementById('historyPanel').style.display = 'none';
  document.getElementById('conversation').scrollIntoView({behavior: 'smooth', block: 'end'});
}

async function runCode(btn) {
  const block = btn.closest('.codeblock');
  const lang = btn.dataset.lang;
  const code = block.querySelector('pre code').textContent;
  const out = block.querySelector('.codeout');
  btn.disabled = true;
  out.className = 'codeout running';
  out.textContent = 'Running...';
  try {
    const resp = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({code, lang})
    });
    const data = await resp.json();
    out.className = 'codeout ' + (data.returncode === 0 ? 'ok' : 'err');
    out.textContent = (data.stdout || '') + (data.stderr ? '\\n[stderr]\\n' + data.stderr : '');
    if (!out.textContent.trim()) out.textContent = '(no output)';
  } catch(e) {
    out.className = 'codeout err';
    out.textContent = 'Error: ' + e;
  }
  btn.disabled = false;
}

function renderConfidence(el, top, free, hasSources) {
  if (free || (hasSources && top >= 0)) {
    el.classList.remove('show');
    el.textContent = '';
    return;
  }
  el.textContent = '\\u26A0\\uFE0F Low confidence \\u2014 this answer may not be well grounded in your documents.';
  el.classList.add('show');
}

function renderVerses(el, verses) {
  // Deterministic, exact translation text — rendered straight from what was looked up
  // on the server, never from the model's own prose (see retrieve() in app.py for why:
  // models tend to recite whatever translation they saw most in training instead of
  // the one actually provided, even a well-instructed one, on famous passages).
  if (!verses || !verses.length) { el.innerHTML = ''; return; }
  el.innerHTML = verses.map(v =>
    '<div class="cite-card">' +
    '<div class="cite-title">\\uD83D\\uDCD6 ' + escHtml(v.ref) + ' <span class="cite-type">' + escHtml(BIBLE_TRANSLATION) + '</span></div>' +
    '<div style="margin-top:6px;white-space:pre-line">' + escHtml(v.text) + '</div>' +
    '</div>'
  ).join('');
}

function renderSources(el, sources) {
  if (!sources || !sources.length) return;
  el.innerHTML = sources.map(s => {
    const meta = [];
    if (s.type)  meta.push('<span class="cite-type">' + escHtml(s.type) + '</span>');
    if (s.date)  meta.push('<span>📅 ' + escHtml(s.date) + '</span>');
    if (s.page)  meta.push('<span>p. ' + escHtml(s.page) + '</span>');
    meta.push('<span class="cite-score">score ' + s.score + '</span>');
    const titleText = escHtml(s.title || s.file);
    const titleHtml = s.path
      ? '<a href="/api/source?path=' + encodeURIComponent(s.path) + '" target="_blank">' + titleText + '</a>'
      : titleText;
    return '<div class="cite-card">' +
           '<div class="cite-title">' + titleHtml + '</div>' +
           '<div class="cite-meta">' + meta.join('') + '</div>' +
           '</div>';
  }).join('');
}

function renderInline(escaped) {
  escaped = escaped.replace(/`([^`]+)`/g, '<code>$1</code>');
  escaped = escaped.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
  escaped = escaped.replace(/(?<!\\*)\\*([^*]+)\\*(?!\\*)/g, '<em>$1</em>');
  escaped = escaped.replace(/(?<!_)_([^_]+)_(?!_)/g, '<em>$1</em>');
  return escaped;
}

function renderMarkdown(text) {
  const lines = text.split('\\n');
  let html = '';
  let i = 0;
  const isHeader  = l => /^(#{1,4})\\s+(.*)$/.test(l);
  const isBullet  = l => /^\\s*[-*]\\s+/.test(l);
  const isNumbered = l => /^\\s*\\d+\\.\\s+/.test(l);
  while (i < lines.length) {
    const line = lines[i];
    const h = line.match(/^(#{1,4})\\s+(.*)$/);
    if (h) {
      const level = Math.min(h[1].length + 2, 6);
      html += '<h' + level + '>' + renderInline(escHtml(h[2])) + '</h' + level + '>';
      i++;
      continue;
    }
    if (isBullet(line)) {
      html += '<ul>';
      while (i < lines.length && isBullet(lines[i])) {
        html += '<li>' + renderInline(escHtml(lines[i].replace(/^\\s*[-*]\\s+/, ''))) + '</li>';
        i++;
      }
      html += '</ul>';
      continue;
    }
    if (isNumbered(line)) {
      html += '<ol>';
      while (i < lines.length && isNumbered(lines[i])) {
        html += '<li>' + renderInline(escHtml(lines[i].replace(/^\\s*\\d+\\.\\s+/, ''))) + '</li>';
        i++;
      }
      html += '</ol>';
      continue;
    }
    if (line.trim() === '') {
      html += '<br>';
      i++;
      continue;
    }
    const para = [line];
    i++;
    while (i < lines.length && lines[i].trim() !== '' && !isHeader(lines[i]) && !isBullet(lines[i]) && !isNumbered(lines[i])) {
      para.push(lines[i]);
      i++;
    }
    html += '<p>' + renderInline(escHtml(para.join(' '))) + '</p>';
  }
  return html;
}

function renderWithCodeBlocks(text) {
  const re = /```(bash|sh|python)\\n([\\s\\S]*?)```/g;
  let html = '', last = 0, m;
  while ((m = re.exec(text)) !== null) {
    html += renderMarkdown(text.slice(last, m.index));
    const lang = m[1] === 'sh' ? 'bash' : m[1];
    const code = m[2].trimEnd();
    const runBtn = codeRunEnabled
      ? '<button class="cbtn runbtn" data-lang="' + lang + '" title="Execute this code snippet in a sandbox and show the output below" onclick="runCode(this)">\\u25B6 Run</button>'
      : '';
    html += '<div class="codeblock">' +
            '<div class="codeheader">' +
            '<span class="codelang">' + lang + '</span>' +
            '<button class="cbtn reviewbtn" title="Copy this code to your clipboard for review, without running it" onclick="copyForReview(this)">\\u{1F4CB} Review</button>' +
            runBtn +
            '</div>' +
            '<pre><code>' + escHtml(code) + '</code></pre>' +
            '<div class="codeout"></div>' +
            '</div>';
    last = m.index + m[0].length;
  }
  html += renderMarkdown(text.slice(last));
  return html;
}

async function uploadAttachment(file) {
  if (!file) return;
  const chip = document.getElementById('attachmentChip');
  chip.style.display = 'block';
  chip.textContent = 'Reading ' + file.name + '...';
  const fd = new FormData();
  fd.append('file', file);
  try {
    const resp = await fetch('/api/attach', {method: 'POST', body: fd});
    const d = await resp.json();
    if (!resp.ok || d.error) {
      attachment = null;
      chip.style.display = 'block';
      chip.textContent = 'Attach failed: ' + (d.error || resp.status);
      return;
    }
    attachment = {filename: d.filename, text: d.text};
    renderAttachmentChip(d.truncated);
  } catch(e) {
    attachment = null;
    chip.style.display = 'block';
    chip.textContent = 'Attach failed: ' + e;
  }
}

async function onFileSelected() {
  const input = document.getElementById('fileInput');
  const file = input.files[0];
  input.value = '';
  await uploadAttachment(file);
}

document.body.addEventListener('dragover', e => {
  e.preventDefault();
  document.body.classList.add('dragover');
});
document.body.addEventListener('dragleave', e => {
  if (e.target === document.body) document.body.classList.remove('dragover');
});
document.body.addEventListener('drop', e => {
  e.preventDefault();
  document.body.classList.remove('dragover');
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) uploadAttachment(file);
});

function renderAttachmentChip(truncated) {
  const chip = document.getElementById('attachmentChip');
  if (!attachment) { chip.style.display = 'none'; return; }
  chip.style.display = 'block';
  chip.innerHTML = '📎 ' + escHtml(attachment.filename) +
    ' <span style="color:var(--text-muted)">(this chat only — not added to your library)</span>' +
    (truncated ? ' <span style="color:var(--attach-warn)">(long file, truncated)</span>' : '') +
    ' <a href="#" onclick="removeAttachment();return false;">✕ remove</a>';
}

function removeAttachment() {
  attachment = null;
  renderAttachmentChip();
}

let isStreaming = false;
let currentAbortController = null;

function setStreamingUI(streaming) {
  isStreaming = streaming;
  const btn = document.getElementById('btn');
  btn.textContent = streaming ? '\\u23F9 Stop' : 'Ask';
  btn.title = streaming ? 'Stop generating this answer' : 'Send your question (or press Ctrl+Enter)';
  btn.classList.toggle('stop-btn', streaming);
}

function handleAskClick() {
  if (isStreaming) {
    if (currentAbortController) currentAbortController.abort();
    // Aborting the fetch only stops the client from listening — the server keeps
    // generating against Ollama otherwise (see stream_answer() in app.py). Tell it
    // to actually stop too, so clicking Stop frees the GPU right away instead of
    // burning cycles on an answer nobody's waiting for anymore.
    fetch('/api/cancel', {method: 'POST'}).catch(() => {});
  } else {
    ask();
  }
}

async function ask() {
  const qInput = document.getElementById('q');
  const q = qInput.value.trim();
  if (!q) return;
  qInput.value = '';
  autoResizeTextarea();
  await sendQuestion(q);
}

async function sendQuestion(q) {
  if (isStreaming) return;
  setStreamingUI(true);
  const controller = new AbortController();
  currentAbortController = controller;

  const refs = appendTurnSkeleton(q + (attachment ? '  📎 ' + attachment.filename : ''), q);
  refs.turn.scrollIntoView({behavior: 'smooth', block: 'end'});
  let text = '';

  // Retrieval (embed the question, search Qdrant, rerank) happens server-side before
  // the model can produce a single token — that can take several seconds with nothing
  // visible otherwise. Show it's actually working instead of a silent blank cursor.
  if (!freeMode) {
    refs.ansEl.innerHTML = '<span class="muted">\\uD83D\\uDD0D Searching your documents\\u2026</span>';
  }

  try {
    const resp = await fetch('/api/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({q, free: freeMode, scope: scopeMode, history, conversation_id: conversationId, attachment}),
      signal: controller.signal
    });

    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const d = JSON.parse(line.slice(6));
        if (d.t) {
          text += d.t;
          refs.ansEl.innerHTML = escHtml(text) + '<span class="cursor"></span>';
        } else if (d.done) {
          finalizeTurn(refs, text, d.sources, d.top, freeMode, d.verses, d.perf);
          history.push({q, a: text});
          if (d.conversation_id) conversationId = d.conversation_id;
        }
      }
    }
  } catch(e) {
    if (e.name === 'AbortError') {
      // Partial answer, generation cut short — skip the confidence banner (we never got
      // the sources/score for it) rather than call finalizeTurn with fabricated values.
      refs.ansEl.innerHTML = renderWithCodeBlocks(text) +
        '<div class="muted" style="margin-top:8px">\\u23F9 Stopped</div>';
      refs.copyBtn.style.display = 'inline-block';
      refs.copyBtn.onclick = () => copyText(text, refs.copyBtn);
      refs.regenBtn.style.display = 'inline-block';
      refs.regenBtn.onclick = () => sendQuestion(refs.turn.dataset.question);
      history.push({q, a: text});
    } else {
      refs.ansEl.textContent = 'Error: ' + e;
    }
  }
  currentAbortController = null;
  setStreamingUI(false);
}
document.getElementById('q').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) ask();
});

const qEl = document.getElementById('q');
function autoResizeTextarea() {
  qEl.style.height = 'auto';
  qEl.style.height = qEl.scrollHeight + 'px';
}
qEl.addEventListener('input', autoResizeTextarea);

async function loadStats() {
  try {
    const resp = await fetch('/api/stats');
    const d = await resp.json();
    const el = document.getElementById('stats');
    let msg;
    if (d.last_indexed) {
      msg = d.file_count.toLocaleString() + ' documents indexed \\u00b7 last updated ' + d.last_indexed;
    } else {
      msg = 'No documents indexed yet \\u2014 run ingest.py.';
    }
    if (d.failed_count) {
      msg += ' \\u00b7 ' + d.failed_count.toLocaleString() + ' failed to index';
    }
    el.textContent = msg;
  } catch(e) {}
}
loadStats();
initScopeToggle();
if (CODE_EXEC_ENABLED) document.getElementById('runtoggle').style.display = 'inline-block';
if (VOICE_ENABLED) {
  document.getElementById('micBtn').style.display = 'inline-block';
  document.getElementById('autoSpeakToggle').style.display = 'inline-block';
  autoSpeak = localStorage.getItem('autoSpeak') === 'true';
  updateAutoSpeakLabel();
}
</script></body></html>"""

def _js_str(value) -> str:
    """JSON-encode for safe embedding inside an inline <script> block."""
    return json.dumps(value).replace("</", "<\\/")


PAGE = PAGE.replace("__ASSISTANT_NAME__", html.escape(config.ASSISTANT_NAME, quote=True))
PAGE = PAGE.replace("__ASSISTANT_NAME_JSON__", _js_str(config.ASSISTANT_NAME))
PAGE = PAGE.replace("__SCOPES_JSON__", _js_str(config.SCOPES))
PAGE = PAGE.replace("__BIBLE_TRANSLATION_JSON__", _js_str(config.BIBLE_TRANSLATION))
PAGE = PAGE.replace("__CODE_EXEC_ENABLED_JSON__", _js_str(config.ENABLE_CODE_EXECUTION))
PAGE = PAGE.replace("__VOICE_ENABLED_JSON__", _js_str(VOICE_ENABLED))


@app.get("/")
def home():
    return HTMLResponse(PAGE)


DEJAVU_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEJAVU_BOLD    = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# Common Wingdings/Symbol-font bullet codepoints that survive a Word-doc-to-text
# conversion as Private Use Area characters — DejaVu Sans has no glyph for these
# (PUA codepoints aren't portable; they only mean something with the exact font
# that defined them), so fpdf2 silently drops them. Map the recognizable ones to
# a real bullet; anything else in the PUA range gets dropped rather than guessed at.
_PUA_BULLET_LIKE = {0xF0B7, 0xF0A7, 0xF06C, 0xF0D8, 0xF0E0}


def _sanitize_for_pdf(text: str) -> str:
    out = []
    for ch in text:
        cp = ord(ch)
        if cp in _PUA_BULLET_LIKE:
            out.append("•")
        elif 0xE000 <= cp <= 0xF8FF:
            continue  # unrecognized PUA glyph, no safe fallback — drop it
        else:
            out.append(ch)
    return "".join(out)


def _reorder_bidi(text: str) -> str:
    """Source files with RTL citations (Hebrew, Arabic, etc.) mix RTL script with LTR
    English — fpdf2's multi_cell only lays out left-to-right, so without this the RTL
    text renders in the wrong visual order. Applied per line since the bidi algorithm
    is paragraph-scoped, not meant to span line breaks."""
    return "\n".join(get_display(line) for line in text.split("\n"))


_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_STRUCTURAL_LINE = re.compile(r"^\s*(#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```)")
_TERMINAL_PUNCT = re.compile(r"[.?!:;]['\")’”]*$")
_FOOTNOTE_MARKER = re.compile(r"^\d{1,3}$")


def _reflow_paragraphs(text: str) -> str:
    """Scraped blog posts/transcripts and pypdf-extracted academic papers commonly
    hard-wrap prose at a fixed column instead of storing real paragraphs — worse,
    some PDF extractions insert a spurious blank line after
    *every* wrapped line (page leading misread as an empty line), so plain
    blank-line-delimited splitting doesn't find real paragraph boundaries in
    those files. Rendered as-is, multi_cell treats each wrapped line as a forced
    break, chopping sentences into short ragged PDF lines. This rejoins wrapped
    lines using two signals a lone blank line can't give: a real paragraph
    normally starts indented, or follows a predecessor that ended a sentence —
    a mid-paragraph wrap does neither. Markdown structure (headers, lists,
    quotes, tables, code fences) and YAML front matter are left untouched since
    those line breaks are intentional.
    """
    frontmatter = ""
    m = _FRONTMATTER.match(text)
    if m:
        frontmatter, text = m.group(0), text[m.end():]

    chunks: list[list[str]] = []
    structural: list[bool] = []
    for block in re.split(r"\n[ \t]*\n", text):
        lines = [l for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        chunks.append(lines)
        structural.append(any(_STRUCTURAL_LINE.match(l) for l in lines))

    merged: list[list[str]] = []
    merged_structural: list[bool] = []
    for lines, is_structural in zip(chunks, structural):
        if merged and not merged_structural[-1] and not is_structural:
            prev_last = merged[-1][-1]
            next_first = lines[0]
            indented = next_first[:1].isspace() and len(next_first) - len(next_first.lstrip()) >= 2
            prev_is_footnote_marker = bool(_FOOTNOTE_MARKER.match(prev_last.strip()))
            if not _TERMINAL_PUNCT.search(prev_last) and (not indented or prev_is_footnote_marker):
                merged[-1].extend(lines)
                continue
        merged.append(list(lines))
        merged_structural.append(is_structural)

    paragraphs = [
        "\n".join(lines) if is_structural else " ".join(l.strip() for l in lines)
        for lines, is_structural in zip(merged, merged_structural)
    ]
    return frontmatter + "\n\n".join(paragraphs)


def text_to_pdf(text: str, title: str) -> bytes:
    """Render a plain-text/markdown source file as a readable PDF on the fly —
    raw .txt/.md files look bad opened directly, so give them real formatting."""
    text = _reorder_bidi(_reflow_paragraphs(_sanitize_for_pdf(text)))
    title = _reorder_bidi(_sanitize_for_pdf(title))
    pdf = FPDF(format="Letter")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_margins(20, 20, 20)
    pdf.add_page()
    pdf.add_font("DejaVu", "", DEJAVU_REGULAR)
    pdf.add_font("DejaVu", "B", DEJAVU_BOLD)
    pdf.set_font("DejaVu", "B", 16)
    pdf.multi_cell(0, 10, title)
    pdf.ln(4)
    pdf.set_font("DejaVu", "", 11)
    pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


@app.get("/api/source")
def get_source(path: str):
    real = os.path.realpath(path)
    allowed = [os.path.realpath(d) for d in config.DOCS_DIRS]
    if not any(real == d or real.startswith(d + os.sep) for d in allowed):
        return JSONResponse({"error": "Path not in an indexed folder"}, status_code=403)
    if not os.path.isfile(real):
        return JSONResponse({"error": "File not found"}, status_code=404)

    ext = os.path.splitext(real)[1].lower()
    if ext in (".txt", ".md"):
        try:
            with open(real, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        title = os.path.splitext(os.path.basename(real))[0]
        pdf_bytes = text_to_pdf(text, title)
        safe_name = re.sub(r'[\\"]', "_", title) + ".pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
        )

    return FileResponse(real, filename=os.path.basename(real), content_disposition_type="inline")


@app.get("/api/stats")
def get_stats():
    failed_count = db.count_ingest_failures()
    if not os.path.exists(config.MANIFEST_PATH):
        return JSONResponse({"file_count": 0, "last_indexed": None, "failed_count": failed_count})
    with open(config.MANIFEST_PATH) as f:
        manifest = json.load(f)
    mtime = os.path.getmtime(config.MANIFEST_PATH)
    last_indexed = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
    return JSONResponse({"file_count": len(manifest), "last_indexed": last_indexed,
                         "failed_count": failed_count})


@app.get("/api/ingest-failures")
def get_ingest_failures():
    return JSONResponse(db.list_ingest_failures())


@app.post("/api/run")
async def run_code(request: Request):
    if not config.ENABLE_CODE_EXECUTION:
        return JSONResponse(
            {"stdout": "", "stderr": "Code execution is disabled (set ENABLE_CODE_EXECUTION "
                                     "= True in local_settings.py to enable it).",
             "returncode": 1},
            status_code=403)
    # Defense in depth against a page open in another tab firing a drive-by POST here:
    # this doesn't need to be robust CSRF protection (there's no auth session to steal),
    # just a check that the request actually came from this app's own page.
    origin = request.headers.get("origin") or request.headers.get("referer") or ""
    if origin and not origin.startswith(f"http://{config.HOST}:{config.PORT}"):
        return JSONResponse({"stdout": "", "stderr": "Rejected: unexpected request origin.",
                             "returncode": 1}, status_code=403)
    body = await request.json()
    code = body.get("code", "").strip()
    lang = body.get("lang", "").lower()
    if not code:
        return JSONResponse({"stdout": "", "stderr": "No code provided.", "returncode": 1})
    if lang not in ("bash", "sh", "python"):
        return JSONResponse({"stdout": "", "stderr": f"Unsupported language: {lang}", "returncode": 1})
    try:
        if lang in ("bash", "sh"):
            result = subprocess.run(["bash", "-c", code],
                                    capture_output=True, text=True, timeout=30)
        else:
            result = subprocess.run(["python3", "-"],
                                    input=code,
                                    capture_output=True, text=True, timeout=30)
        return JSONResponse({"stdout": result.stdout, "stderr": result.stderr,
                             "returncode": result.returncode})
    except subprocess.TimeoutExpired:
        return JSONResponse({"stdout": "", "stderr": "Timed out after 30 seconds.", "returncode": 124})
    except Exception as e:
        return JSONResponse({"stdout": "", "stderr": str(e), "returncode": 1})


@app.post("/api/ask")
async def ask(request: Request):
    body            = await request.json()
    q               = body.get("q", "").strip()
    free            = bool(body.get("free", False))
    scope           = body.get("scope") or None
    history         = body.get("history") or []
    conversation_id = body.get("conversation_id") or None
    attachment      = body.get("attachment") or None
    if not q:
        return JSONResponse({"answer": "Ask a question.", "sources": [], "top": 0})
    return StreamingResponse(
        stream_answer(q, free=free, scope=scope, history=history, conversation_id=conversation_id,
                      attachment=attachment),
        media_type="text/event-stream")


ATTACHMENT_EXTENSIONS = {".pdf", ".docx", ".doc", ".pptx", ".txt", ".md"}
MAX_ATTACHMENT_BYTES = 15 * 1024 * 1024
MAX_ATTACHMENT_CHARS = 40_000  # keeps one attachment from crowding out the answer-model's context
MAX_TTS_CHARS = 2_000  # a very long answer read aloud in full gets impractical; trims rather than refuses


@app.post("/api/attach")
async def attach_file(file: UploadFile = File(...)):
    """Extract text from an ad-hoc upload for the current conversation only. Reuses the
    same SimpleDirectoryReader ingest.py uses for the permanent library, but nothing here
    touches Qdrant or the manifest — the file is written to a temp path, read, and deleted."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ATTACHMENT_EXTENSIONS:
        return JSONResponse(
            {"error": f"Unsupported file type '{ext or '(none)'}'. Supported: "
                      + ", ".join(sorted(ATTACHMENT_EXTENSIONS))},
            status_code=400)
    data = await file.read()
    if len(data) > MAX_ATTACHMENT_BYTES:
        return JSONResponse({"error": "File too large (max 15MB)."}, status_code=400)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        docs = SimpleDirectoryReader(input_files=[tmp_path]).load_data()
    except Exception as e:
        return JSONResponse({"error": f"Couldn't read that file: {e}"}, status_code=400)
    finally:
        if tmp_path:
            os.remove(tmp_path)

    text = "\n\n".join(d.text for d in docs if d.text)
    truncated = len(text) > MAX_ATTACHMENT_CHARS
    if truncated:
        text = text[:MAX_ATTACHMENT_CHARS]
    return JSONResponse({"filename": file.filename, "text": text, "truncated": truncated})


@app.post("/api/cancel")
def cancel_generation():
    """Invalidates whatever generation is currently running (if any) — used when the
    user clicks Stop, so the server-side generation actually halts on its next token
    instead of running to completion unseen. See _generation_ticket. Safe to call even
    if nothing is currently generating."""
    global _generation_ticket
    _generation_ticket += 1
    return JSONResponse({"ok": True})


@app.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Speech-to-text for the mic button. Accepts whatever container the browser's
    MediaRecorder produces (webm/opus in Chrome/Firefox) — faster-whisper decodes via
    PyAV/ffmpeg, no client-side format wrangling needed. Fully local; nothing sent
    anywhere else."""
    data = await file.read()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        text = voice.transcribe(tmp_path)
    except Exception as e:
        return JSONResponse({"error": f"Transcription failed: {e}"}, status_code=500)
    finally:
        if tmp_path:
            os.remove(tmp_path)
    return JSONResponse({"text": text})


@app.post("/api/speak")
async def speak_text(request: Request):
    """Text-to-speech for the speaker button. Synthesizes the complete answer at once
    (not streamed per-token) — chunk-by-chunk TTS as tokens arrive is a real feature but
    a much harder synchronization problem; this is the straightforward version."""
    body = await request.json()
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "No text provided."}, status_code=400)
    if len(text) > MAX_TTS_CHARS:
        text = text[:MAX_TTS_CHARS]
    try:
        wav_bytes = voice.synthesize(text)
    except Exception as e:
        return JSONResponse({"error": f"Speech synthesis failed: {e}"}, status_code=500)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/api/conversations")
def list_conversations():
    return JSONResponse(db.list_conversations())


@app.delete("/api/conversations")
def clear_history():
    db.clear_history()
    return JSONResponse({"ok": True})


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: int):
    db.delete_conversation(conversation_id)
    return JSONResponse({"ok": True})


@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: int):
    messages = db.get_conversation_messages(conversation_id)
    if not messages:
        return JSONResponse({"error": "Not found"}, status_code=404)
    return JSONResponse(messages)


if __name__ == "__main__":
    print(f"{config.ASSISTANT_NAME} on http://{config.HOST}:{config.PORT}  "
          f"(model={config.ANSWER_MODEL}, reranker={config.RERANK_MODEL})")
    uvicorn.run(app, host=config.HOST, port=config.PORT)
