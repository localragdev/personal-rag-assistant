#!/usr/bin/env python3
"""Compare two Ollama models using the assistant's system prompt.

Usage (inside venv):
    python test_models.py                        # default: qwen2.5:14b vs qwen3:14b
    python test_models.py modelA modelB          # custom pair
    python test_models.py --out results.md       # custom output file
"""
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime

import config
from prompts import SYSTEM_FREE as SYSTEM  # general-knowledge prompt (no doc context needed)

OLLAMA_URL = config.OLLAMA_BASE_URL + "/api/chat"

QUESTIONS = [
    # Generic example set exercising general reasoning, not tied to any particular
    # corpus. If you've set EXTRA_CONTEXT in local_settings.py, replace these with
    # questions that exercise it instead — that's the more useful comparison.
    ("Networking: TCP vs UDP",
     "What is the difference between TCP and UDP, and when would you choose each?"),
    ("Python: list vs generator",
     "When should I use a Python generator instead of a list?"),
    ("Sysadmin: disk space",
     "My root partition is nearly full. Walk me through finding what is using the space."),
    ("Reasoning: multi-step",
     "A train leaves at 3pm going 60mph. Another leaves the same station at 4pm going 90mph "
     "in the same direction. When does the second train catch the first?"),
    ("Writing: summarize",
     "Summarize the plot of a story about a detective solving a locked-room mystery, in three sentences."),
]


def query(model: str, question: str) -> tuple[str, float]:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user",   "content": question},
        ],
        "stream": False,
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    elapsed = time.monotonic() - t0
    text = data.get("message", {}).get("content", "").strip()
    return text, elapsed


def run(models: list[str], out_path: str) -> None:
    print(f"Testing {' vs '.join(models)} — {len(QUESTIONS)} questions each\n")
    results: list[dict] = []

    for tag, question in QUESTIONS:
        row = {"tag": tag, "question": question, "responses": {}}
        for model in models:
            print(f"  [{model}] {tag} ... ", end="", flush=True)
            try:
                text, elapsed = query(model, question)
                row["responses"][model] = {"text": text, "seconds": round(elapsed, 1)}
                print(f"{elapsed:.1f}s")
            except Exception as e:
                row["responses"][model] = {"text": f"ERROR: {e}", "seconds": 0}
                print("ERROR")
        results.append(row)

    write_report(models, results, out_path)
    print(f"\nReport written to {out_path}")


def write_report(models: list[str], results: list[dict], out_path: str) -> None:
    lines = [
        f"# {config.ASSISTANT_NAME} Model Comparison",
        f"",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        f"**Models:** {' vs '.join(models)}  ",
        f"**Questions:** {len(results)}",
        f"",
        "---",
        "",
    ]

    # Timing summary table
    lines += ["## Timing Summary", ""]
    header = "| Question | " + " | ".join(f"{m} (s)" for m in models) + " |"
    sep    = "| --- | " + " | ".join("---:" for _ in models) + " |"
    lines += [header, sep]
    totals = {m: 0.0 for m in models}
    for row in results:
        cells = [row["tag"]]
        for m in models:
            t = row["responses"][m]["seconds"]
            totals[m] += t
            cells.append(str(t))
        lines.append("| " + " | ".join(cells) + " |")
    avg_row = ["**Average**"] + [f"**{totals[m]/len(results):.1f}**" for m in models]
    lines.append("| " + " | ".join(avg_row) + " |")
    lines += [""]

    # Side-by-side answers
    lines += ["---", "", "## Responses", ""]
    for row in results:
        lines += [f"### {row['tag']}", f"", f"> {row['question']}", ""]
        for m in models:
            r = row["responses"][m]
            lines += [
                f"**{m}** _{r['seconds']}s_",
                "",
                r["text"],
                "",
            ]
        lines += ["---", ""]

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=["qwen2.5:14b", "qwen3:14b"])
    parser.add_argument("--out", default="model_comparison.md")
    args = parser.parse_args()
    if len(args.models) < 2:
        print("Need at least two model names.", file=sys.stderr)
        sys.exit(1)
    run(args.models, args.out)
