"""Verse-aware retrieval: recognizes Bible references in a question (e.g. "Deut 32:8-9")
and looks up the actual verse text from a local translation, so the LLM sees the primary
source alongside whatever commentary RAG retrieved — instead of only ever seeing secondary
sources talk *about* a passage it never actually reads.

Expects BIBLE_PATH (config.BIBLE_PATH) to point at a directory of standard USFM files, one
per book, named with the usual 3-letter USFM book ID (GEN.usfm, 1CO.usfm, PSA.usfm, ...) —
the format most Bible translations are distributed in (see the Berean Standard Bible's own
GitHub release, github.com/BSB-publishing/bsb2usfm, for an example).

Silently disabled (find_refs/lookup return nothing useful) when BIBLE_PATH isn't configured
or a book file can't be read — this is a bonus on top of normal RAG retrieval, not a
dependency of it, so it must never be the reason a question fails to get an answer.
"""
import re
from pathlib import Path

import config

# folder-style key (kept from the pre-USFM version so aliases/display names read naturally)
# -> every alias someone might type, casual abbreviations included. Numbered books (1-3
# John, 1-2 Corinthians, etc.) are matched by an optional leading digit captured separately
# in the reference regex, so aliases here are given WITHOUT the number (e.g. "corinthians"
# not "1-corinthians") except for the key itself.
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

# key -> standard 3-letter USFM book ID (the filename each book is distributed under —
# e.g. github.com/BSB-publishing/bsb2usfm, and most other USFM Bible sources).
_USFM_ID: dict[str, str] = {
    "genesis": "GEN", "exodus": "EXO", "leviticus": "LEV", "numbers": "NUM",
    "deuteronomy": "DEU", "joshua": "JOS", "judges": "JDG", "ruth": "RUT",
    "1-samuel": "1SA", "2-samuel": "2SA", "1-kings": "1KI", "2-kings": "2KI",
    "1-chronicles": "1CH", "2-chronicles": "2CH", "ezra": "EZR", "nehemiah": "NEH",
    "esther": "EST", "job": "JOB", "psalms": "PSA", "proverbs": "PRO",
    "ecclesiastes": "ECC", "song-of-solomon": "SNG", "isaiah": "ISA", "jeremiah": "JER",
    "lamentations": "LAM", "ezekiel": "EZK", "daniel": "DAN", "hosea": "HOS",
    "joel": "JOL", "amos": "AMO", "obadiah": "OBA", "jonah": "JON", "micah": "MIC",
    "nahum": "NAM", "habakkuk": "HAB", "zephaniah": "ZEP", "haggai": "HAG",
    "zechariah": "ZEC", "malachi": "MAL", "matthew": "MAT", "mark": "MRK",
    "luke": "LUK", "john": "JHN", "acts": "ACT", "romans": "ROM",
    "1-corinthians": "1CO", "2-corinthians": "2CO", "galatians": "GAL",
    "ephesians": "EPH", "philippians": "PHP", "colossians": "COL",
    "1-thessalonians": "1TH", "2-thessalonians": "2TH", "1-timothy": "1TI",
    "2-timothy": "2TI", "titus": "TIT", "philemon": "PHM", "hebrews": "HEB",
    "james": "JAS", "1-peter": "1PE", "2-peter": "2PE", "1-john": "1JN",
    "2-john": "2JN", "3-john": "3JN", "jude": "JUD", "revelation": "REV",
}

_DISPLAY_OVERRIDES = {"song-of-solomon": "Song of Solomon", "psalms": "Psalm"}

# unnumbered alias -> {folder without number: alias set} used to disambiguate "1 john" from "john"
_UNNUMBERED_ALIAS_TO_FOLDERS: dict[str, list[str]] = {}
for _folder, _aliases in _BOOK_ALIASES.items():
    for _alias in _aliases:
        _UNNUMBERED_ALIAS_TO_FOLDERS.setdefault(_alias, [])
        if _folder not in _UNNUMBERED_ALIAS_TO_FOLDERS[_alias]:
            _UNNUMBERED_ALIAS_TO_FOLDERS[_alias].append(_folder)

# e.g. "Deut 32:8-9", "1 Cor 15:3", "Song of Solomon 2:1", "Ps 82"
_REF_RE = re.compile(
    r"\b(?:(?P<num>[123])\s*)?(?P<book>[A-Za-z]+)\.?\s+(?P<chapter>\d{1,3})"
    r"(?::(?P<vstart>\d{1,3})(?:[-–](?P<vend>\d{1,3}))?)?\b"
)

# USFM markup stripped from verse text after extraction: footnotes (\f + ...\f*), cross
# references (\x + ...\x*), and any remaining bare \tag markers (\q1, \p, \s1, etc.) —
# in that order, since footnote/xref bodies can themselves contain bare markers that would
# otherwise leak through as literal backslash-tag text if stripped in the wrong order.
_STRIP_FOOTNOTES = re.compile(r"\\f\s.*?\\f\*", re.DOTALL)
_STRIP_XREFS = re.compile(r"\\x\s.*?\\x\*", re.DOTALL)
_STRIP_MARKERS = re.compile(r"\\[a-zA-Z0-9]+\*?\s?")


def _resolve_book(num: str | None, word: str) -> str | None:
    word = word.lower()
    if num:
        folder = f"{num}-{word}" if not word.startswith(num) else word
        if folder in _BOOK_ALIASES:
            return folder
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
    """Returns [(book_key, chapter, verse_start_or_None, verse_end_or_None), ...]."""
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


def _display_name(book_key: str) -> str:
    if book_key in _DISPLAY_OVERRIDES:
        return _DISPLAY_OVERRIDES[book_key]
    if "-" in book_key and book_key[0].isdigit():
        num, rest = book_key.split("-", 1)
        return f"{num} {rest.title()}"
    return book_key.title()


def _clean_verse_text(raw: str) -> str:
    raw = _STRIP_FOOTNOTES.sub("", raw)
    raw = _STRIP_XREFS.sub("", raw)
    raw = _STRIP_MARKERS.sub("", raw)
    return " ".join(raw.split())


def _parse_usfm_chapter(book_path: Path, chapter: int) -> dict[int, str] | None:
    """Returns {verse_num: clean_text} for one chapter of a USFM book file, or None if
    the file/chapter can't be read or found."""
    try:
        raw = book_path.read_text(encoding="utf-8")
    except OSError:
        return None

    chapters = list(re.finditer(r"\\c\s+(\d+)\b", raw))
    if not chapters:
        return None
    start = end = None
    for i, cm in enumerate(chapters):
        if int(cm.group(1)) == chapter:
            start = cm.end()
            end = chapters[i + 1].start() if i + 1 < len(chapters) else len(raw)
            break
    if start is None:
        return None
    chapter_text = raw[start:end]

    verses: dict[int, str] = {}
    vmarks = list(re.finditer(r"\\v\s+(\d+)\b", chapter_text))
    for i, vm in enumerate(vmarks):
        vnum = int(vm.group(1))
        vstart = vm.end()
        vend = vmarks[i + 1].start() if i + 1 < len(vmarks) else len(chapter_text)
        verses[vnum] = _clean_verse_text(chapter_text[vstart:vend])
    return verses or None


def lookup(book_key: str, chapter: int, verse_start: int | None, verse_end: int | None) -> dict | None:
    """Returns {"ref": "Deuteronomy 32:8-9", "text": "8 ...\\n9 ..."}, or None if
    unavailable (missing config, missing file, out-of-range chapter/verse — all
    treated the same: just skip the bonus)."""
    if not config.BIBLE_PATH:
        return None
    usfm_id = _USFM_ID.get(book_key)
    if not usfm_id:
        return None
    book_path = Path(config.BIBLE_PATH) / f"{usfm_id}.usfm"
    if not book_path.is_file():
        return None

    verses = _parse_usfm_chapter(book_path, chapter)
    if not verses:
        return None

    if verse_start is None:
        # A bare chapter reference ("Deuteronomy 32") with no verse number is usually a
        # broad "tell me about..." question, not a request for the primary text verbatim
        # — the already-retrieved commentary answers that better than a wall of raw
        # scripture would. Dumping a full long chapter (measured: 52 verses, ~1700
        # tokens for Deut 32) roughly doubled the prompt size and made a fast retrieve()
        # look like a slow response, since the model still has to process every one of
        # those extra tokens before it can start answering. Specific verses/ranges
        # (the actually valuable case — exact quotation) are never capped.
        if len(verses) > config.BIBLE_MAX_CHAPTER_VERSES:
            return None
        selected = sorted(verses.items())
        label = f"{_display_name(book_key)} {chapter}"
    else:
        lo, hi = verse_start, (verse_end or verse_start)
        selected = [(n, t) for n, t in sorted(verses.items()) if lo <= n <= hi]
        label = f"{_display_name(book_key)} {chapter}:{lo}" + (f"-{hi}" if hi != lo else "")
        if not selected:
            return None

    body = "\n".join(f"{n} {t}" for n, t in selected)
    return {"ref": label, "text": body}


def format_for_context(hit: dict) -> str:
    """Render a lookup() hit for inclusion in the LLM's context window."""
    return f"[{hit['ref']} ({config.BIBLE_TRANSLATION})]\n{hit['text']}"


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
