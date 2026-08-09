"""Voice I/O: local speech-to-text (faster-whisper) and text-to-speech (Piper).
Both run entirely on this machine — no cloud STT/TTS API, consistent with the rest of
this project. Models are loaded lazily on first use and cached in module globals, since
loading is a real (sub-second, but non-trivial) cost you don't want on every request.
"""
import io
import wave

import config

_whisper_model = None
_piper_voice = None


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
    """Synthesize `text` to a complete WAV file (in memory, returned as bytes)."""
    voice = _get_piper()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        header_set = False
        for chunk in voice.synthesize(text):
            if not header_set:
                wav_file.setnchannels(chunk.sample_channels)
                wav_file.setsampwidth(chunk.sample_width)
                wav_file.setframerate(chunk.sample_rate)
                header_set = True
            wav_file.writeframes(chunk.audio_int16_bytes)
    return buf.getvalue()
