"""Verse-aware retrieval: recognizes Bible references in a question (e.g. "Deut 32:8-9")
and looks up the actual verse text from a local WEB-translation tree, so the LLM sees the
primary source alongside whatever commentary RAG retrieved — instead of only ever seeing
secondary sources talk *about* a passage it never actually reads.

Expects BIBLE_PATH (config.BIBLE_PATH) to point at a directory shaped like the WEB Bible
GitHub mirror: one folder per book (e.g. "deuteronomy", "1-corinthians"), each containing
"chapter-N.md" files with verses marked as "**<superscript-digits>** verse text.".

Silently disabled (find_refs/lookup return nothing useful) when BIBLE_PATH isn't configured
or a chapter file can't be read — this is a bonus on top of normal RAG retrieval, not a
dependency of it, so it must never be the reason a question fails to get an answer.
"""
import re
from pathlib import Path

import config

# folder name -> every alias someone might type, casual abbreviations included.
# Numbered books (1-3 John, 1-2 Corinthians, etc.) are matched by an optional leading
# digit captured separately in the reference regex, so aliases here are given WITHOUT
# the number (e.g. "corinthians" not "1-corinthians") except for the folder name itself.
_BOOK_ALIASES: dict[str, list[str]] = {
    "genesis": ["genesis", "gen", "ge", "gn"],
    "exodus": ["exodus", "exod", "exo", "ex"],
    "leviticus": ["leviticus", "lev", "le", "lv"],
    "numbers": ["numbers", "num", "nu", "nm", "nb"],
    "deuteronomy": ["deuteronomy", "deut", "dt"],
    "joshua": ["joshua", "josh", "jos", "jsh"],
    "judges": ["judges", "judg", "jdg", "jgs"],
    "ruth": ["ruth", "rth", "ru"],
    "1-samuel": ["samuel", "sam", "sa"],
    "2-samuel": ["samuel", "sam", "sa"],
    "1-kings": ["kings", "kgs", "ki"],
    "2-kings": ["kings", "kgs", "ki"],
    "1-chronicles": ["chronicles", "chron", "chr"],
    "2-chronicles": ["chronicles", "chron", "chr"],
    "ezra": ["ezra", "ezr"],
    "nehemiah": ["nehemiah", "neh"],
    "esther": ["esther", "esth", "est"],
    "job": ["job", "jb"],
    "psalms": ["psalms", "psalm", "ps", "pss", "psa"],
    "proverbs": ["proverbs", "prov", "pro", "prv", "pr"],
    "ecclesiastes": ["ecclesiastes", "eccles", "eccl", "ecc"],
    "song-of-solomon": ["songofsolomon", "songofsongs", "songs", "sos", "canticles", "cant"],
    "isaiah": ["isaiah", "isa", "is"],
    "jeremiah": ["jeremiah", "jer", "je", "jr"],
    "lamentations": ["lamentations", "lam", "la"],
    "ezekiel": ["ezekiel", "ezek", "eze", "ezk"],
    "daniel": ["daniel", "dan", "da", "dn"],
    "hosea": ["hosea", "hos", "ho"],
    "joel": ["joel", "jl"],
    "amos": ["amos", "am"],
    "obadiah": ["obadiah", "obad", "ob"],
    "jonah": ["jonah", "jnh", "jon"],
    "micah": ["micah", "mic", "mc"],
    "nahum": ["nahum", "nah", "na"],
    "habakkuk": ["habakkuk", "hab", "hb"],
    "zephaniah": ["zephaniah", "zeph", "zep", "zp"],
    "haggai": ["haggai", "hag", "hg"],
    "zechariah": ["zechariah", "zech", "zec", "zc"],
    "malachi": ["malachi", "mal", "ml"],
    "matthew": ["matthew", "matt", "mt"],
    "mark": ["mark", "mrk", "mr", "mk"],
    "luke": ["luke", "luk", "lk"],
    "john": ["john", "jhn", "jn"],
    "acts": ["acts", "act", "ac"],
    "romans": ["romans", "rom", "ro", "rm"],
    "1-corinthians": ["corinthians", "cor", "co"],
    "2-corinthians": ["corinthians", "cor", "co"],
    "galatians": ["galatians", "gal", "ga"],
    "ephesians": ["ephesians", "eph", "ephes"],
    "philippians": ["philippians", "phil", "php", "pp"],
    "colossians": ["colossians", "col"],
    "1-thessalonians": ["thessalonians", "thess", "th"],
    "2-thessalonians": ["thessalonians", "thess", "th"],
    "1-timothy": ["timothy", "tim"],
    "2-timothy": ["timothy", "tim"],
    "titus": ["titus", "tit"],
    "philemon": ["philemon", "philem", "phm"],
    "hebrews": ["hebrews", "heb"],
    "james": ["james", "jas", "jm"],
    "1-peter": ["peter", "pet", "pe"],
    "2-peter": ["peter", "pet", "pe"],
    "1-john": ["john", "jn", "jo"],
    "2-john": ["john", "jn", "jo"],
    "3-john": ["john", "jn", "jo"],
    "jude": ["jude", "jud"],
    "revelation": ["revelation", "rev", "re"],
}

_DISPLAY_OVERRIDES = {"song-of-solomon": "Song of Solomon", "psalms": "Psalm"}

# unnumbered alias -> {folder without number: alias set} used to disambiguate "1 john" from "john"
_UNNUMBERED_ALIAS_TO_FOLDERS: dict[str, list[str]] = {}
for _folder, _aliases in _BOOK_ALIASES.items():
    for _alias in _aliases:
        _UNNUMBERED_ALIAS_TO_FOLDERS.setdefault(_alias, [])
        if _folder not in _UNNUMBERED_ALIAS_TO_FOLDERS[_alias]:
            _UNNUMBERED_ALIAS_TO_FOLDERS[_alias].append(_folder)

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

# e.g. "Deut 32:8-9", "1 Cor 15:3", "Song of Solomon 2:1", "Ps 82"
_REF_RE = re.compile(
    r"\b(?:(?P<num>[123])\s*)?(?P<book>[A-Za-z]+)\.?\s+(?P<chapter>\d{1,3})"
    r"(?::(?P<vstart>\d{1,3})(?:[-–](?P<vend>\d{1,3}))?)?\b"
)


def _resolve_book(num: str | None, word: str) -> str | None:
    word = word.lower()
    if num:
        folder = f"{num}-{word}" if not word.startswith(num) else word
        if folder in _BOOK_ALIASES:
            return folder
        # e.g. num="1", word="corinthians" -> alias lookup then prefix with num
        for folder, aliases in _BOOK_ALIASES.items():
            if folder.startswith(f"{num}-") and word in aliases:
                return folder
        return None
    candidates = _UNNUMBERED_ALIAS_TO_FOLDERS.get(word)
    if not candidates:
        return None
    # Ambiguous unnumbered alias (e.g. "john" matches john/1-john/2-john/3-john) —
    # default to the unnumbered book if one exists, since that's what a bare "John 3:16"
    # almost always means; numbered books require an explicit leading digit to reach.
    plain = [c for c in candidates if "-" not in c]
    return plain[0] if plain else candidates[0]


def find_refs(text: str) -> list[tuple[str, int, int | None, int | None]]:
    """Returns [(book_folder, chapter, verse_start_or_None, verse_end_or_None), ...]."""
    refs = []
    for m in _REF_RE.finditer(text):
        folder = _resolve_book(m.group("num"), m.group("book"))
        if not folder:
            continue
        chapter = int(m.group("chapter"))
        vstart = int(m.group("vstart")) if m.group("vstart") else None
        vend = int(m.group("vend")) if m.group("vend") else vstart
        refs.append((folder, chapter, vstart, vend))
    return refs


def _display_name(folder: str) -> str:
    if folder in _DISPLAY_OVERRIDES:
        return _DISPLAY_OVERRIDES[folder]
    if "-" in folder and folder[0].isdigit():
        num, rest = folder.split("-", 1)
        return f"{num} {rest.title()}"
    return folder.title()


def lookup(book_folder: str, chapter: int, verse_start: int | None, verse_end: int | None) -> dict | None:
    """Returns {"ref": "Deuteronomy 32:8-9", "text": "8 ...\\n9 ..."}, or None if
    unavailable (missing config, missing file, out-of-range chapter/verse — all
    treated the same: just skip the bonus)."""
    if not config.BIBLE_PATH:
        return None
    book_dir = Path(config.BIBLE_PATH) / book_folder
    # Psalms names its files "psalm-N.md" instead of the "chapter-N.md" every other
    # book uses (individual psalms are traditionally cited as their own unit) — try
    # both rather than special-casing the book_folder name itself.
    chapter_file = next(
        (f for f in (book_dir / f"chapter-{chapter}.md", book_dir / f"psalm-{chapter}.md")
         if f.is_file()),
        None,
    )
    if chapter_file is None:
        return None
    try:
        raw = chapter_file.read_text(encoding="utf-8")
    except OSError:
        return None

    verses: dict[int, str] = {}
    for vm in re.finditer(r"\*\*([⁰¹²³⁴⁵⁶⁷⁸⁹]+)\*\*\s*(.+?)(?=\n\n\*\*[⁰¹²³⁴⁵⁶⁷⁸⁹]+\*\*|\Z)", raw, re.DOTALL):
        try:
            vnum = int(vm.group(1).translate(_SUPERSCRIPT))
        except ValueError:
            continue
        verses[vnum] = " ".join(vm.group(2).split())

    if not verses:
        return None

    if verse_start is None:
        selected = sorted(verses.items())
        label = f"{_display_name(book_folder)} {chapter}"
    else:
        lo, hi = verse_start, (verse_end or verse_start)
        selected = [(n, t) for n, t in sorted(verses.items()) if lo <= n <= hi]
        label = f"{_display_name(book_folder)} {chapter}:{lo}" + (f"-{hi}" if hi != lo else "")
        if not selected:
            return None

    body = "\n".join(f"{n} {t}" for n, t in selected)
    return {"ref": label, "text": body}


def format_for_context(hit: dict) -> str:
    """Render a lookup() hit for inclusion in the LLM's context window."""
    return f"[{hit['ref']} (WEB)]\n{hit['text']}"


def lookup_all(text: str, max_refs: int = 3) -> list[dict]:
    """Convenience wrapper: find every ref in `text`, look each up, drop misses,
    cap at max_refs so a message with a long list of citations doesn't flood the
    prompt with scripture text. Each result: {"ref": ..., "text": ...} — the exact,
    deterministic translation text. Render this directly in the UI rather than
    trusting the LLM's prose to reproduce it faithfully: models have a strong prior
    toward whatever translation (NIV/ESV/KJV) they saw most in training, and will
    sometimes recite that from memory instead of the text actually provided, even
    when instructed not to (observed with qwen3:14b on well-known passages)."""
    out = []
    for folder, chapter, vstart, vend in find_refs(text)[:max_refs]:
        result = lookup(folder, chapter, vstart, vend)
        if result:
            out.append(result)
    return out
