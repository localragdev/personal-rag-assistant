#!/usr/bin/env python3
"""First-run setup — the one thing to do before anything else.

Asks what you want your assistant to be called and saves it to local_settings.py
(created if it doesn't exist yet, updated in place if it does). Safe to re-run
any time to rename it.

    python init.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_SETTINGS = os.path.join(HERE, "local_settings.py")
EXAMPLE = os.path.join(HERE, "local_settings.py.example")

_NAME_LINE = re.compile(r"^ASSISTANT_NAME\s*=.*$", re.MULTILINE)


def _read(path: str) -> str:
    if os.path.exists(path):
        with open(path) as f:
            return f.read()
    return ""


def set_assistant_name(name: str) -> None:
    content = _read(LOCAL_SETTINGS) or _read(EXAMPLE)
    line = f"ASSISTANT_NAME = {name!r}"
    if _NAME_LINE.search(content):
        content = _NAME_LINE.sub(lambda _m: line, content, count=1)
    else:
        content = line + "\n" + content
    with open(LOCAL_SETTINGS, "w") as f:
        f.write(content)


def main() -> int:
    print("Let's set up your assistant.\n")
    if os.path.exists(LOCAL_SETTINGS):
        print(f"(Found an existing {os.path.basename(LOCAL_SETTINGS)} — "
              f"this updates it, doesn't replace it.)\n")

    while True:
        name = input("What do you want to call it? ").strip()
        if name:
            break
        print("Give it a name — that's the one thing needed to get started.")

    set_assistant_name(name)
    print(f"\nDone — saved {name!r} to local_settings.py.")
    print("Next: add your document folders there too (see local_settings.py.example "
          "for the DOCS_DIRS format), then run ingest.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
