#!/usr/bin/env python3
"""Golden-question regression harness.

The problem this solves: every pipeline change (embedding model swap, chunk size
tweak, reranker change, a big re-index) can silently make retrieval worse, and
nothing catches it — you only notice when an answer feels off. This runs a fixed
set of representative questions through the real retrieval pipeline and snapshots
what came back (sources, scores, confidence), so a later run can be diffed against
a baseline to catch regressions automatically instead of by eyeballing test queries.

This is your corpus's canary list, not a universal one — golden_questions.json is
gitignored (it's specific to what you've indexed) and isn't present in a fresh clone.
Copy golden_questions.json.example to golden_questions.json and replace the placeholder
questions with ones that matter for your own corpus. Keep a few deliberately
weak/ambiguous ones (expected low confidence) alongside the strong ones — a regression
can show up as a confident question going weak just as easily as a weak one changing
sources.

Usage:
    python golden_eval.py --baseline          # run all, save to golden_baseline.json
    python golden_eval.py --run out.json       # run all, save to a named file
    python golden_eval.py --compare a.json b.json   # diff two snapshots, no pipeline boot needed
    python golden_eval.py --baseline --full    # also generate the full LLM answer (slower)

Retrieval-only (the default) is fast — it reuses app.py's retrieve() directly, no
LLM generation wait — and is the higher-value signal for most changes anyway, since
embedding/chunking/reranker changes show up in retrieval, not generation. --full
additionally calls Ollama for a complete answer per question, useful before/after an
answer-model swap.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

QUESTIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_questions.json")
DEFAULT_BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_baseline.json")

LOW_CONFIDENCE_THRESHOLD = 0.0  # matches the UI's warning-banner threshold


def load_questions() -> list:
    if not os.path.exists(QUESTIONS_PATH):
        print(f"No golden_questions.json found at {QUESTIONS_PATH}.\n"
              f"Copy golden_questions.json.example to golden_questions.json and fill in "
              f"questions relevant to your own corpus, then re-run.", file=sys.stderr)
        sys.exit(1)
    with open(QUESTIONS_PATH) as f:
        return json.load(f)


def _generate_full_answer(context: str, question: str, config, SYSTEM: str) -> str:
    """Non-streaming Ollama call — only used with --full."""
    messages = [
        {"role": "system", "content": SYSTEM + "\n\nDocument excerpts:\n\n" + context},
        {"role": "user", "content": question},
    ]
    req = urllib.request.Request(
        config.OLLAMA_BASE_URL + "/api/chat",
        # think=False via the API param — see app.py's stream_answer() for why the
        # in-prompt "/no_think" convention this replaced was unreliable.
        data=json.dumps({"model": config.ANSWER_MODEL, "messages": messages, "think": False,
                         "stream": False, "options": {"temperature": 0.2}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["message"]["content"]


def run_all(full: bool = False) -> dict:
    print("Booting the retrieval pipeline (Qdrant client, embed model, reranker)...", file=sys.stderr)
    import config
    from app import retrieve
    from prompts import SYSTEM

    questions = load_questions()
    results = {}
    for q in questions:
        t0 = time.time()
        context, sources, top, _verses = retrieve(q["question"], scope=q.get("scope"))
        context_hash = hashlib.sha256(context.encode()).hexdigest()[:12]
        snap = {
            "question": q["question"],
            "scope": q.get("scope"),
            "top_score": top,
            "low_confidence": top < LOW_CONFIDENCE_THRESHOLD,
            "sources": sorted(s["file"] for s in sources),
            "n_chunks_retrieved": len(sources),
            "context_hash": context_hash,
            "latency_s": round(time.time() - t0, 2),
        }
        if full:
            snap["answer"] = _generate_full_answer(context, q["question"], config, SYSTEM)
        results[q["id"]] = snap
        flag = "  ⚠ low confidence" if snap["low_confidence"] else ""
        print(f"  {q['id']:4} top={top:6.2f}  sources={len(sources)}  "
              f"{snap['latency_s']:.1f}s{flag}")
    return {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "full_answers": full,
        "n_questions": len(questions),
        "results": results,
    }


def compare(path_a: str, path_b: str) -> int:
    a = json.load(open(path_a))["results"]
    b = json.load(open(path_b))["results"]
    print(f"\nCompare  A={path_a}  ->  B={path_b}\n" + "=" * 70)
    changed = regressions = 0
    for qid in sorted(set(a) | set(b)):
        ra, rb = a.get(qid), b.get(qid)
        if ra is None or rb is None:
            print(f"  {qid:4} present in only one snapshot — skipped")
            continue
        notes = []
        if ra["low_confidence"] != rb["low_confidence"]:
            notes.append(f"confidence {'low' if ra['low_confidence'] else 'ok'} "
                         f"-> {'low' if rb['low_confidence'] else 'ok'}")
            if not ra["low_confidence"] and rb["low_confidence"]:
                regressions += 1
                notes[-1] += " ⚠"  # a previously-confident question got weaker
        sa, sb = set(ra["sources"]), set(rb["sources"])
        if sa != sb:
            notes.append(f"sources -{sorted(sa - sb)} +{sorted(sb - sa)}")
        if abs(ra["top_score"] - rb["top_score"]) >= 0.5:
            notes.append(f"score {ra['top_score']:.2f} -> {rb['top_score']:.2f}")
        if ra.get("context_hash") != rb.get("context_hash") and sa == sb:
            notes.append("same sources, different retrieved text (re-chunked?)")
        if notes:
            changed += 1
            print(f"  {qid:4} " + " | ".join(notes))
    print("=" * 70)
    print(f"{changed} question(s) changed; {regressions} likely regression(s) flagged ⚠")
    if any(a[q].get("answer") or b.get(q, {}).get("answer") for q in a if q in b):
        print("(Answer text isn't auto-diffed if present — eyeball the JSON for flagged questions.)")
    return 1 if regressions else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help=f"run all, save to {DEFAULT_BASELINE}")
    ap.add_argument("--run", metavar="FILE", help="run all, save to a named file")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="diff two snapshot files")
    ap.add_argument("--full", action="store_true", help="also generate the full LLM answer (slower)")
    args = ap.parse_args()

    if args.compare:
        return compare(*args.compare)

    out_path = args.run or DEFAULT_BASELINE
    snapshot = run_all(full=args.full)
    with open(out_path, "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"\nWrote {out_path} ({snapshot['n_questions']} questions).")
    if out_path != DEFAULT_BASELINE:
        print(f"Compare against the baseline with:\n"
              f"  python golden_eval.py --compare {DEFAULT_BASELINE} {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
