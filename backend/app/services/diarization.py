"""Local CPU speaker diarization (sherpa-onnx pyannote-segmentation-3.0 + WeSpeaker ResNet34-LM).

Diarization separates distinct voice clusters into neutral labels (SPEAKER_00,
SPEAKER_01, ...). It does NOT identify which voice belongs to AGENT vs CUSTOMER.
Conversations remain REVIEW_REQUIRED until a human confirms speaker roles.
"""
import math
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger("diarization")

SEG_MODEL_REL = Path("sherpa-onnx-pyannote-segmentation-3-0") / "model.int8.onnx"
EMB_MODEL_REL = Path("wespeaker_en_voxceleb_resnet34_LM.onnx")


class DiarizationError(RuntimeError):
    pass


class DiarizationUnavailableError(DiarizationError):
    pass


class DiarizationAuthError(DiarizationError):
    pass


@dataclass
class DiarizationTurn:
    start_s: float
    end_s: float
    speaker: str
    confidence: float | None = None


@dataclass
class DiarizationResult:
    turns: list[DiarizationTurn] = field(default_factory=list)
    num_speakers: int = 0
    status: str = "COMPLETED"
    error: str | None = None
    backend: str = "sherpa-onnx"


_lock = threading.Lock()
_diarizer_cache: dict[tuple[str, str, float], object] = {}


def model_paths() -> tuple[Path, Path]:
    s = get_settings()
    base = s.diarization_dir
    return base / SEG_MODEL_REL, base / EMB_MODEL_REL


def sherpa_installed() -> bool:
    try:
        import sherpa_onnx  # noqa: F401

        return True
    except ImportError:
        return False


def diarization_capabilities() -> dict:
    s = get_settings()
    seg_path, emb_path = model_paths()
    installed = sherpa_installed()
    models_ready = seg_path.is_file() and emb_path.is_file()
    available = bool(s.diarization_enabled and installed and models_ready)
    return {
        "enabled": s.diarization_enabled,
        "available": available,
        "backend": s.diarization_backend,
        "installed": installed,
        "models_ready": models_ready,
        "models_on_disk": [
            p.name for p in (seg_path, emb_path) if p.is_file()
        ],
        "requires_auth": False,
        "min_confidence": s.diarization_min_confidence,
        "note": (
            "Local ONNX speaker diarization (pyannote-segmentation-3.0 + WeSpeaker ResNet34-LM). "
            "Produces neutral SPEAKER_XX labels only; AGENT/CUSTOMER roles still require human confirmation."
        ),
    }


def _load_diarizer():
    s = get_settings()
    if not s.diarization_enabled:
        raise DiarizationUnavailableError("speaker diarization is disabled by configuration")
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise DiarizationUnavailableError(
            "sherpa-onnx is not installed (pip install -r requirements-audio.txt)"
        ) from exc

    seg_path, emb_path = model_paths()
    if not seg_path.is_file() or not emb_path.is_file():
        raise DiarizationUnavailableError(
            "diarization ONNX models not found under data/models/diarization"
        )

    key = (str(seg_path), str(emb_path), float(s.diarization_cluster_threshold))
    with _lock:
        if key not in _diarizer_cache:
            cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=str(seg_path)
                    )
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(emb_path)
                ),
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=-1,
                    threshold=float(s.diarization_cluster_threshold),
                    compute_confidence=True,
                ),
                min_duration_on=0.2,
                min_duration_off=0.4,
            )
            if not cfg.validate():
                raise DiarizationError("invalid sherpa-onnx diarization configuration")
            log.info("loading sherpa-onnx diarization pipeline (%s)", s.diarization_backend)
            _diarizer_cache[key] = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        return _diarizer_cache[key]


def _read_pcm16_mono(path: Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise DiarizationError("diarization requires mono 16-bit PCM WAV")
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            return audio, sr
    except wave.Error as exc:
        raise DiarizationError(f"failed to read WAV for diarization: {exc}") from exc


def _normalize_confidence(raw: object) -> float | None:
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val) or val < 0.0:
        # sherpa-onnx emits -2.0 when only 1 speaker cluster exists
        return None
    return round(max(0.0, min(1.0, val)), 4)


def diarize(path: Path) -> DiarizationResult:
    """Run local speaker diarization on a preprocessed 16 kHz mono WAV file."""
    s = get_settings()
    audio, sr = _read_pcm16_mono(path)
    if audio.size == 0 or sr <= 0:
        return DiarizationResult(turns=[], num_speakers=0, status="COMPLETED", backend=s.diarization_backend)
    duration_s = audio.size / float(sr)
    if duration_s < 0.15:
        return DiarizationResult(turns=[], num_speakers=0, status="COMPLETED", backend=s.diarization_backend)
    # Skip inference on pure digital silence
    if float(np.max(np.abs(audio))) < 1e-4:
        return DiarizationResult(turns=[], num_speakers=0, status="COMPLETED", backend=s.diarization_backend)

    diarizer = _load_diarizer()
    if getattr(diarizer, "sample_rate", sr) != sr:
        raise DiarizationError(f"sample rate mismatch: expected {diarizer.sample_rate}, got {sr}")

    try:
        raw_segments = diarizer.process(audio).sort_by_start_time()
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "token" in msg.lower() or "unauthorized" in msg.lower():
            raise DiarizationAuthError(msg) from exc
        raise DiarizationError(msg) from exc

    speaker_map: dict[int, str] = {}
    turns: list[DiarizationTurn] = []
    for seg in raw_segments:
        raw_spk = int(seg.speaker)
        if raw_spk not in speaker_map:
            speaker_map[raw_spk] = f"SPEAKER_{len(speaker_map):02d}"
        turns.append(
            DiarizationTurn(
                start_s=round(float(seg.start), 2),
                end_s=round(float(seg.end), 2),
                speaker=speaker_map[raw_spk],
                confidence=_normalize_confidence(getattr(seg, "confidence", None)),
            )
        )
    return DiarizationResult(
        turns=turns,
        num_speakers=len(speaker_map),
        status="COMPLETED",
        backend=s.diarization_backend,
    )


def align_segments(
    transcript_segments: list[dict],
    diarization: DiarizationResult,
    *,
    min_confidence: float = 0.50,
    nearest_tolerance_s: float = 0.40,
) -> list[dict]:
    """Align Whisper transcript segments with diarized speaker turns by timestamp overlap."""
    turns = diarization.turns
    aligned: list[dict] = []

    for sg in transcript_segments:
        w_start = float(sg.get("start_s") or 0.0)
        w_end = float(sg.get("end_s") or w_start)
        if w_end < w_start:
            w_end = w_start

        overlap_by_spk: dict[str, float] = {}
        conf_weight_sum: dict[str, float] = {}
        conf_dur_sum: dict[str, float] = {}

        for t in turns:
            ov = min(w_end, t.end_s) - max(w_start, t.start_s)
            if ov > 0.0:
                overlap_by_spk[t.speaker] = overlap_by_spk.get(t.speaker, 0.0) + ov
                if t.confidence is not None:
                    conf_weight_sum[t.speaker] = conf_weight_sum.get(t.speaker, 0.0) + ov * t.confidence
                    conf_dur_sum[t.speaker] = conf_dur_sum.get(t.speaker, 0.0) + ov

        speaker = "UNKNOWN"
        confidence: float | None = None
        source = "UNKNOWN"
        overlapping = False

        if overlap_by_spk:
            ranked = sorted(overlap_by_spk.items(), key=lambda kv: kv[1], reverse=True)
            best_spk, best_ov = ranked[0]
            best_conf = (
                round(conf_weight_sum[best_spk] / conf_dur_sum[best_spk], 4)
                if conf_dur_sum.get(best_spk, 0.0) > 0.0
                else None
            )
            if len(ranked) > 1:
                second_ov = ranked[1][1]
                if second_ov >= 0.25 and second_ov >= 0.35 * best_ov:
                    overlapping = True
                    # Lower confidence when multiple speakers overlap significantly
                    if best_conf is not None:
                        ratio = best_ov / (best_ov + second_ov)
                        best_conf = round(min(best_conf, ratio), 4)

            source = "DIARIZATION"
            confidence = best_conf
            if best_conf is not None and best_conf < min_confidence:
                speaker = "UNKNOWN"
            else:
                speaker = best_spk
        elif turns:
            # Nearest turn fallback within tolerance when VAD and Whisper timestamps drift slightly
            best_gap = float("inf")
            nearest_turn: DiarizationTurn | None = None
            for t in turns:
                if t.end_s < w_start:
                    gap = w_start - t.end_s
                elif t.start_s > w_end:
                    gap = t.start_s - w_end
                else:
                    gap = 0.0
                if gap < best_gap:
                    best_gap = gap
                    nearest_turn = t
            if nearest_turn is not None and best_gap <= nearest_tolerance_s:
                source = "DIARIZATION"
                base_conf = nearest_turn.confidence if nearest_turn.confidence is not None else 0.60
                confidence = round(min(base_conf, 0.60), 4)
                speaker = "UNKNOWN" if confidence < min_confidence else nearest_turn.speaker

        entry = {
            **sg,
            "speaker": speaker,
            "speaker_confidence": confidence,
            "speaker_source": source,
        }
        if overlapping:
            entry["overlapping_speakers"] = True
        aligned.append(entry)

    return aligned
