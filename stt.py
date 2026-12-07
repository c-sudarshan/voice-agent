"""Speech to text using Whisper (faster-whisper). Runs locally, so it is free and needs no API key."""
import logging
import threading

import config

log = logging.getLogger(__name__)

_model = None
_lock = threading.Lock()  # one transcription at a time; the model is not meant for concurrent use


class STTError(Exception):
    """Raised with a user-safe message when audio cannot be transcribed."""


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel  # lazy: loading is slow, and tests do not need it

        log.info("Loading Whisper model '%s' on %s (first run downloads it)...",
                 config.WHISPER_MODEL, config.WHISPER_DEVICE)
        _model = WhisperModel(
            config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
        )
    return _model


def transcribe(path: str) -> tuple[str, str]:
    """Return (text, detected_language_code) for an audio file."""
    try:
        with _lock:
            segments, info = _get_model().transcribe(path, vad_filter=True, beam_size=5)
            text = " ".join(seg.text.strip() for seg in segments).strip()
    except Exception as exc:
        log.exception("Transcription failed")
        raise STTError("Could not read that audio file.") from exc
    if not text:
        raise STTError("No speech was detected in the audio.")
    return text, info.language
