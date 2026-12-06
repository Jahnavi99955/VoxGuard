"""Audio validation, FFmpeg preprocessing and Faster-Whisper transcription.

Whisper does NOT diarize. Speakers are assigned by an explicit strategy
(UNKNOWN or ALTERNATING heuristic) and marked as such; such conversations
cannot be cleared SAFE until a human confirms the speaker labels.
A failed transcription always yields an UNVERIFIED conversation.
"""
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger("transcription")

ALLOWED = {".wav": "wav", ".mp3": "mp3"}
SPEAKER_STRATEGIES = (
    "DIARIZATION",
    "UNKNOWN",
    "ALTERNATING_AGENT_FIRST",
    "ALTERNATING_CUSTOMER_FIRST",
)


class AudioValidationError(ValueError):
    pass


class TranscriptionError(RuntimeError):
    pass


def detect_format(header: bytes) -> str | None:
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "wav"
    if header[:3] == b"ID3" or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "mp3"
    return None


def validate_audio(filename: str, data: bytes) -> str:
    s = get_settings()
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise AudioValidationError(f"unsupported file extension '{ext}'; only .wav and .mp3 are accepted")
    if not data:
        raise AudioValidationError("empty file")
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise AudioValidationError(f"file exceeds {s.max_upload_mb} MB limit")
    fmt = detect_format(data[:16])
    if fmt is None:
        raise AudioValidationError("file content is not a valid WAV or MP3 stream")
    if fmt != ALLOWED[ext]:
        raise AudioValidationError(f"file extension {ext} does not match detected format {fmt}")
    return fmt


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def preprocess(src: Path) -> tuple[Path, float | None]:
    """Convert to 16 kHz mono PCM WAV with loudness normalisation."""
    if not ffmpeg_available():
        raise TranscriptionError("ffmpeg is not installed")
    dst = src.with_suffix(".16k.wav")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000", "-af", "loudnorm",
           "-c:a", "pcm_s16le", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        dst.unlink(missing_ok=True)
        raise TranscriptionError(f"ffmpeg failed: {proc.stderr.strip()[:300]}")
    duration = None
    if shutil.which("ffprobe"):
        pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                             "default=nw=1:nk=1", str(dst)], capture_output=True, text=True, timeout=60)
        try:
            duration = float(pr.stdout.strip())
        except ValueError:
            duration = None
    return dst, duration


_model_lock = threading.Lock()
_models: dict[tuple, object] = {}


def get_model(name: str | None = None):
    s = get_settings()
    key = (name or s.whisper_model, s.whisper_device, s.whisper_compute_type)
    with _model_lock:
        if key not in _models:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise TranscriptionError("faster-whisper not installed (pip install -r requirements-audio.txt)") from exc
            s.model_cache_dir.mkdir(parents=True, exist_ok=True)
            log.info("loading whisper model %s", key)
            try:
                _models[key] = WhisperModel(key[0], device=key[1], compute_type=key[2],
                                            download_root=str(s.model_cache_dir), local_files_only=True)
            except Exception:
                _models[key] = WhisperModel(key[0], device=key[1], compute_type=key[2],
                                            download_root=str(s.model_cache_dir))
        return _models[key]


def cached_models() -> list[str]:
    return [k[0] for k in _models]


@dataclass
class TranscriptResult:
    segments: list[dict]
    language: str | None
    language_probability: float | None
    attempts: int
    duration_ms: float


def _load_audio_array(path: Path) -> np.ndarray | str:
    """Load 16 kHz mono 16-bit PCM WAV directly as float32 to avoid PyAV decode issues."""
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                frames = wf.readframes(wf.getnframes())
                return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    except wave.Error:
        pass
    return str(path)


def transcribe(path: Path, model_name: str | None = None) -> TranscriptResult:
    s = get_settings()
    last: Exception | None = None
    t0 = time.perf_counter()
    audio_input = _load_audio_array(path)
    for attempt in range(1, s.transcription_max_attempts + 1):
        try:
            model = get_model(model_name)
            segs, info = model.transcribe(audio_input, beam_size=1, vad_filter=True)
            segments = [{"start_s": round(sg.start, 2), "end_s": round(sg.end, 2), "text": sg.text.strip()}
                        for sg in segs if sg.text and sg.text.strip()]
            return TranscriptResult(segments, getattr(info, "language", None),
                                    getattr(info, "language_probability", None), attempt,
                                    round((time.perf_counter() - t0) * 1000, 1))
        except TranscriptionError:
            raise
        except Exception as exc:  # transient decode / model errors → retry with backoff
            last = exc
            log.warning("transcription attempt %d failed: %s", attempt, exc)
            time.sleep(min(2 ** (attempt - 1), 4) * 0.25)
    raise TranscriptionError(f"transcription failed after {s.transcription_max_attempts} attempts: {last}")


def assign_speakers(segments: list[dict], strategy: str) -> list[dict]:
    out = []
    for i, sg in enumerate(segments):
        if strategy == "ALTERNATING_AGENT_FIRST":
            sp = "agent" if i % 2 == 0 else "customer"
            src = "HEURISTIC"
        elif strategy == "ALTERNATING_CUSTOMER_FIRST":
            sp = "customer" if i % 2 == 0 else "agent"
            src = "HEURISTIC"
        else:
            sp = "unknown"
            src = "UNKNOWN"
        out.append({**sg, "speaker": sp, "speaker_confidence": None, "speaker_source": src})
    return out
