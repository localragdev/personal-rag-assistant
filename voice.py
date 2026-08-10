"""Voice I/O: local speech-to-text (faster-whisper) and text-to-speech (Piper).
Both run entirely on this machine — no cloud STT/TTS API, consistent with the rest of
this project. Models are loaded lazily on first use and cached in module globals, since
loading is a real (sub-second, but non-trivial) cost you don't want on every request.
"""
import io
import re
import wave

import config

_whisper_model = None
_piper_voice = None

# Answers are markdown (see prompts.py's SYSTEM: "Format all responses using markdown").
# That's right for on-screen rendering but wrong for TTS — Piper doesn't know "**" means
# emphasis, it just reads "asterisk asterisk" literally, along with every #, >, -, `, [](),
# and --- in the text. Strip markdown syntax down to plain, speakable prose before
# synthesis; the visual answer (rendered in the browser) is untouched, this only affects
# what gets read aloud.
_MD_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_MD_INLINE_CODE = re.compile(r"`([^`]+)`")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_BOLD_ITALIC = re.compile(r"(\*\*\*|___)(.+?)\1")
_MD_BOLD = re.compile(r"(\*\*|__)(.+?)\1")
_MD_ITALIC = re.compile(r"(\*|_)(.+?)\1")
_MD_HEADER = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BLOCKQUOTE = re.compile(r"^\s{0,3}>\s?", re.MULTILINE)
_MD_BULLET = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_MD_ORDERED = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)
_MD_HRULE = re.compile(r"^\s{0,3}(-{3,}|\*{3,}|_{3,})\s*$", re.MULTILINE)

# Piper (like most TTS engines) segments text into sentences for prosody — each segment
# gets its own intonation contour (falling pitch at the end, a pause after). It treats
# every period as a sentence boundary, so abbreviations fool it badly: "Michael S. Heiser"
# gets read as two sentences ("Michael S." / "Heiser..."), and "holds a Ph.D. in Hebrew"
# splits into "holds a Ph.D." / "in Hebrew...", starting the second half mid-clause with
# sentence-initial intonation on a lowercase continuation. That mismatched, chopped-up
# prosody is what actually sounds "unintelligible" — confirmed by tracing a real answer's
# audio: the bad-sounding stretch (18-24s) lined up exactly with a Ph.D./middle-initial
# split, not any audio corruption. Fix at the text level: drop the period from common
# abbreviations and from a single capital letter followed by another capitalized word
# (the middle-initial pattern) before synthesis.
_ABBREVIATIONS = [
    "Ph.D.", "M.D.", "B.A.", "M.A.", "LL.B.", "D.D.S.",
    "Mr.", "Mrs.", "Ms.", "Dr.", "Jr.", "Sr.", "St.", "Prof.",
    "e.g.", "i.e.", "etc.", "vs.", "approx.", "no.", "No.",
]
_ABBREV_RE = re.compile(
    "|".join(re.escape(a) for a in sorted(_ABBREVIATIONS, key=len, reverse=True))
)
# "Michael S. Heiser" -> "Michael S Heiser" — a lone capital letter immediately followed
# by ". " and another capitalized word is a middle initial, not a sentence end.
_MIDDLE_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")


def _fix_abbreviations(text: str) -> str:
    text = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", ""), text)
    text = _MIDDLE_INITIAL_RE.sub(r"\1", text)
    return text


def strip_markdown(text: str) -> str:
    text = _MD_CODE_FENCE.sub(" ", text)
    text = _MD_HRULE.sub(" ", text)
    text = _MD_HEADER.sub("", text)
    text = _MD_BLOCKQUOTE.sub("", text)
    text = _MD_BULLET.sub("", text)
    text = _MD_ORDERED.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_INLINE_CODE.sub(r"\1", text)
    text = _MD_BOLD_ITALIC.sub(r"\2", text)
    text = _MD_BOLD.sub(r"\2", text)
    text = _MD_ITALIC.sub(r"\2", text)
    text = _fix_abbreviations(text)
    return " ".join(text.split())


def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel(config.STT_MODEL, device="cpu", compute_type="int8")
    return _whisper_model


def _get_piper():
    global _piper_voice
    if _piper_voice is None:
        from piper import PiperVoice
        _piper_voice = PiperVoice.load(config.TTS_VOICE_PATH)
    return _piper_voice


def transcribe(audio_path: str) -> str:
    """Transcribe an audio file (any format ffmpeg/PyAV can decode — webm/opus from a
    browser MediaRecorder is the expected case) to text."""
    model = _get_whisper()
    segments, _info = model.transcribe(audio_path, beam_size=5)
    return " ".join(seg.text.strip() for seg in segments).strip()


def synthesize(text: str) -> bytes:
    """Synthesize `text` to a complete WAV file (in memory, returned as bytes).
    `text` is expected to be markdown (as the chat answers are) — stripped to plain
    prose first so Piper doesn't read out asterisks, hashes, and bullet dashes."""
    from piper.config import SynthesisConfig

    text = strip_markdown(text)
    voice = _get_piper()
    # length_scale is a duration multiplier — >1.0 stretches (slower), <1.0 compresses
    # (faster). Piper's own default is 1.0; config.TTS_LENGTH_SCALE defaults higher
    # since 1.0 read as noticeably fast in practice.
    syn_config = SynthesisConfig(length_scale=config.TTS_LENGTH_SCALE)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        header_set = False
        for chunk in voice.synthesize(text, syn_config=syn_config):
            if not header_set:
                wav_file.setnchannels(chunk.sample_channels)
                wav_file.setsampwidth(chunk.sample_width)
                wav_file.setframerate(chunk.sample_rate)
                header_set = True
            wav_file.writeframes(chunk.audio_int16_bytes)
    return buf.getvalue()
