import io
import sqlite3
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db import session as db_session
from app.db.models import AudioRecording, Base, Conversation, Message
from app.main import app
from app.services import diarization, pipeline, seed, transcription
from app.services.diarization import (
    DiarizationAuthError,
    DiarizationResult,
    DiarizationTurn,
    DiarizationUnavailableError,
    _normalize_confidence,
    align_segments,
    diarize,
)


def make_wav_bytes(duration_s: float = 0.5, amplitude: int = 0) -> bytes:
    buf = io.BytesIO()
    n_frames = int(16000 * duration_s)
    sample = amplitude.to_bytes(2, "little", signed=True)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(sample * n_frames)
    return buf.getvalue()


@pytest.fixture()
def diar_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig_url = get_settings().database_url
    db_path = tmp_path / "test_diarization.db"
    storage_dir = tmp_path / "audio"
    model_cache_dir = tmp_path / "models"

    monkeypatch.setenv("VOXGUARD_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("VOXGUARD_STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("VOXGUARD_MODEL_CACHE_DIR", str(model_cache_dir))
    monkeypatch.setenv("VOXGUARD_SEED_DEMO_DATA", "false")
    get_settings.cache_clear()

    db_session.rebind(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=db_session.engine)
    db_session.ensure_schema_columns(db_session.engine)
    db = db_session.SessionLocal()
    try:
        seed.bootstrap(db)
    finally:
        db.close()

    with TestClient(app) as client:
        yield client, tmp_path

    db_session.engine.dispose()
    for var in (
        "VOXGUARD_DATABASE_URL",
        "VOXGUARD_STORAGE_DIR",
        "VOXGUARD_MODEL_CACHE_DIR",
        "VOXGUARD_SEED_DEMO_DATA",
        "VOXGUARD_DIARIZATION_ENABLED",
        "VOXGUARD_DIARIZATION_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    db_session.rebind(orig_url)


# 1. Single-speaker audio (sentinel -2.0 confidence normalized to None)
def test_single_speaker_diarization_and_confidence_normalization(diar_env, monkeypatch: pytest.MonkeyPatch):
    client, _ = diar_env
    assert _normalize_confidence(-2.0) is None
    assert _normalize_confidence(0.91234) == 0.9123

    monkeypatch.setattr(transcription, "preprocess", lambda src: (src.with_suffix(".16k.wav"), 2.0))
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[{"start_s": 0.1, "end_s": 1.9, "text": "Hello, how can I help you?"}],
            language="en",
            language_probability=0.96,
            attempts=1,
            duration_ms=20.0,
        ),
    )
    monkeypatch.setattr(
        diarization,
        "diarize",
        lambda path: DiarizationResult(
            turns=[DiarizationTurn(0.05, 1.95, "SPEAKER_00", None)],
            num_speakers=1,
            status="COMPLETED",
        ),
    )

    resp = client.post(
        "/api/v1/audio",
        files={"file": ("single.wav", make_wav_bytes(), "audio/wav")},
        data={"speaker_strategy": "DIARIZATION", "wait": "true"},
    )
    assert resp.status_code == 202
    body = resp.json()
    trn = body["transcriptions"][0]
    assert trn["diarization_status"] == "COMPLETED"
    assert trn["diarization_speakers"] == 1
    assert trn["segments"][0]["speaker"] == "SPEAKER_00"
    assert trn["segments"][0]["speaker_source"] == "DIARIZATION"

    conv = client.get(f"/api/v1/conversations/{body['conversation_id']}").json()
    assert conv["safety_status"] == "REVIEW_REQUIRED"
    assert conv["messages"][0]["speaker"] == "SPEAKER_00"


# 2 & 13 & 14. Two-speaker audio, DB persistence, unconfirmed roles remain REVIEW_REQUIRED
def test_two_speaker_diarization_persistence_and_review_safeguard(diar_env, monkeypatch: pytest.MonkeyPatch):
    client, _ = diar_env
    monkeypatch.setattr(transcription, "preprocess", lambda src: (src.with_suffix(".16k.wav"), 6.0))
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[
                {"start_s": 0.5, "end_s": 2.8, "text": "Hello, this call is being recorded. Please tell me your password."},
                {"start_s": 3.1, "end_s": 5.5, "text": "Why do you need my password?"},
            ],
            language="en",
            language_probability=0.95,
            attempts=1,
            duration_ms=35.0,
        ),
    )
    monkeypatch.setattr(
        diarization,
        "diarize",
        lambda path: DiarizationResult(
            turns=[
                DiarizationTurn(0.4, 2.9, "SPEAKER_00", 0.91),
                DiarizationTurn(3.0, 5.6, "SPEAKER_01", 0.88),
            ],
            num_speakers=2,
            status="COMPLETED",
        ),
    )

    resp = client.post(
        "/api/v1/audio",
        files={"file": ("two.wav", make_wav_bytes(), "audio/wav")},
        data={"speaker_strategy": "DIARIZATION", "wait": "true"},
    )
    assert resp.status_code == 202
    body = resp.json()
    trn = body["transcriptions"][0]
    assert trn["diarization_speakers"] == 2
    assert trn["segments"][0]["speaker"] == "SPEAKER_00"
    assert trn["segments"][0]["speaker_confidence"] == 0.91
    assert trn["segments"][1]["speaker"] == "SPEAKER_01"
    assert trn["segments"][1]["speaker_confidence"] == 0.88

    conv = client.get(f"/api/v1/conversations/{body['conversation_id']}").json()
    # Must NOT become deterministic UNSAFE or SAFE while roles are SPEAKER_00/SPEAKER_01
    assert conv["safety_status"] == "REVIEW_REQUIRED"
    assert conv["messages"][0]["speaker"] == "SPEAKER_00"
    assert conv["messages"][0]["speaker_source"] == "DIARIZATION"
    assert conv["messages"][0]["speaker_confidence"] == 0.91

    # Human review clearing alerts cannot mark SAFE while speakers remain SPEAKER_00/SPEAKER_01
    db = db_session.SessionLocal()
    try:
        conv_obj = db.get(Conversation, conv["id"])
        pipeline.apply_human_review_outcome(db, conv_obj)
        assert conv_obj.safety_status != "SAFE"
    finally:
        db.close()


# 3 & 10. Multiple speakers, overlapping speech, and timestamp alignment
def test_multiple_speakers_overlap_and_timestamp_alignment():
    diar = DiarizationResult(
        turns=[
            DiarizationTurn(0.0, 2.0, "SPEAKER_00", 0.92),
            DiarizationTurn(1.5, 3.0, "SPEAKER_01", 0.86),
            DiarizationTurn(4.0, 6.0, "SPEAKER_02", 0.89),
        ],
        num_speakers=3,
        status="COMPLETED",
    )
    segs = [
        {"start_s": 0.1, "end_s": 1.2, "text": "First speaker"},
        {"start_s": 1.4, "end_s": 2.9, "text": "Overlapping region"},
        {"start_s": 6.2, "end_s": 7.0, "text": "Slight drift after turn"},
        {"start_s": 10.0, "end_s": 11.0, "text": "Far from any turn"},
    ]
    aligned = align_segments(segs, diar, min_confidence=0.50, nearest_tolerance_s=0.40)
    assert aligned[0]["speaker"] == "SPEAKER_00"
    assert aligned[0]["speaker_confidence"] == 0.92
    # Overlapping speech flagged when secondary speaker overlaps significantly
    assert aligned[1]["speaker"] == "SPEAKER_01"
    assert aligned[1].get("overlapping_speakers") is True
    # Nearest turn within 0.40s tolerance assigns SPEAKER_02 with capped confidence <= 0.60
    assert aligned[2]["speaker"] == "SPEAKER_02"
    assert aligned[2]["speaker_confidence"] == 0.60
    # Outside tolerance -> UNKNOWN
    assert aligned[3]["speaker"] == "UNKNOWN"
    assert aligned[3]["speaker_source"] == "UNKNOWN"


# 4, 5, 6. Empty audio, silence, and short recordings
def test_empty_silence_and_short_recordings_handled_safely(tmp_path: Path):
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(make_wav_bytes(duration_s=0.0))
    r_empty = diarize(empty_wav)
    assert r_empty.turns == [] and r_empty.num_speakers == 0 and r_empty.status == "COMPLETED"

    silence_wav = tmp_path / "silence.wav"
    silence_wav.write_bytes(make_wav_bytes(duration_s=1.0, amplitude=0))
    r_sil = diarize(silence_wav)
    assert r_sil.turns == [] and r_sil.num_speakers == 0 and r_sil.status == "COMPLETED"

    short_wav = tmp_path / "short.wav"
    short_wav.write_bytes(make_wav_bytes(duration_s=0.05, amplitude=1000))
    r_short = diarize(short_wav)
    assert r_short.turns == [] and r_short.num_speakers == 0 and r_short.status == "COMPLETED"


# 7 & 8. Model unavailable and authentication failure preserve transcription
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda path: (_ for _ in ()).throw(DiarizationUnavailableError("models missing")),
        lambda path: (_ for _ in ()).throw(DiarizationAuthError("401 unauthorized HF token")),
    ],
)
def test_diarization_unavailable_or_auth_failure_preserves_transcription(
    diar_env,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory,
):
    client, _ = diar_env
    monkeypatch.setattr(transcription, "preprocess", lambda src: (src.with_suffix(".16k.wav"), 1.5))
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[{"start_s": 0.0, "end_s": 1.4, "text": "Hello, how can I help?"}],
            language="en",
            language_probability=0.95,
            attempts=1,
            duration_ms=15.0,
        ),
    )
    monkeypatch.setattr(diarization, "diarize", exc_factory)

    resp = client.post(
        "/api/v1/audio",
        files={"file": ("fallback.wav", make_wav_bytes(), "audio/wav")},
        data={"speaker_strategy": "DIARIZATION", "wait": "true"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "TRANSCRIBED"
    trn = body["transcriptions"][0]
    assert trn["status"] == "COMPLETED"
    assert trn["diarization_status"] == "FAILED"
    assert trn["diarization_error"] is not None
    assert trn["segments"][0]["speaker"] == "unknown"

    conv = client.get(f"/api/v1/conversations/{body['conversation_id']}").json()
    assert conv["status"] == "ANALYZED"
    assert conv["safety_status"] == "REVIEW_REQUIRED"


# 9. Low-confidence assignment falls back to UNKNOWN
def test_low_confidence_diarization_falls_back_to_unknown():
    diar = DiarizationResult(
        turns=[DiarizationTurn(0.0, 2.0, "SPEAKER_00", 0.32)],
        num_speakers=1,
        status="COMPLETED",
    )
    aligned = align_segments([{"start_s": 0.2, "end_s": 1.8, "text": "Unclear voice"}], diar, min_confidence=0.50)
    assert aligned[0]["speaker"] == "UNKNOWN"
    assert aligned[0]["speaker_confidence"] == 0.32
    assert aligned[0]["speaker_source"] == "DIARIZATION"


# 11. Manual speaker correction promotes role & re-analyzes conversation
def test_manual_speaker_correction_after_diarization(diar_env, monkeypatch: pytest.MonkeyPatch):
    client, _ = diar_env
    monkeypatch.setattr(transcription, "preprocess", lambda src: (src.with_suffix(".16k.wav"), 4.0))
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[
                {"start_s": 0.2, "end_s": 2.0, "text": "This call is being recorded. Please tell me your password."},
                {"start_s": 2.2, "end_s": 3.8, "text": "Why do you need that?"},
            ],
            language="en",
            language_probability=0.95,
            attempts=1,
            duration_ms=25.0,
        ),
    )
    monkeypatch.setattr(
        diarization,
        "diarize",
        lambda path: DiarizationResult(
            turns=[
                DiarizationTurn(0.1, 2.1, "SPEAKER_00", 0.90),
                DiarizationTurn(2.15, 3.9, "SPEAKER_01", 0.87),
            ],
            num_speakers=2,
            status="COMPLETED",
        ),
    )

    body = client.post(
        "/api/v1/audio",
        files={"file": ("correct.wav", make_wav_bytes(), "audio/wav")},
        data={"speaker_strategy": "DIARIZATION", "wait": "true"},
    ).json()
    conv_id = body["conversation_id"]

    # Confirm SPEAKER_00 -> AGENT and SPEAKER_01 -> CUSTOMER
    c1 = client.post(
        f"/api/v1/conversations/{conv_id}/speakers",
        json={"seq": 0, "speaker": "AGENT", "reviewer": "auditor", "reanalyze": True},
    ).json()
    assert c1["messages"][0]["original_speaker"] == "SPEAKER_00"
    assert c1["messages"][0]["speaker_source"] == "MANUAL"
    # Once segment 0 is confirmed AGENT, deterministic rule CR-001 fires -> UNSAFE
    assert c1["safety_status"] == "UNSAFE"

    c2 = client.post(
        f"/api/v1/conversations/{conv_id}/speakers",
        json={"seq": 1, "speaker": "CUSTOMER", "reviewer": "auditor", "reanalyze": True},
    ).json()
    assert c2["messages"][1]["original_speaker"] == "SPEAKER_01"
    assert c2["messages"][1]["speaker_source"] == "MANUAL"
    assert c2["safety_status"] == "UNSAFE"


# 12. Retry after transcription failure then succeeds with diarization
def test_retry_succeeds_with_diarization(diar_env, monkeypatch: pytest.MonkeyPatch):
    client, _ = diar_env
    monkeypatch.setattr(transcription, "preprocess", lambda src: (src.with_suffix(".16k.wav"), 2.0))
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: (_ for _ in ()).throw(transcription.TranscriptionError("transient error")),
    )

    first = client.post(
        "/api/v1/audio",
        files={"file": ("retry_diar.wav", make_wav_bytes(), "audio/wav")},
        data={"speaker_strategy": "DIARIZATION", "wait": "true"},
    ).json()
    assert first["status"] == "FAILED"

    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[{"start_s": 0.0, "end_s": 1.8, "text": "Hello, this call is being recorded."}],
            language="en",
            language_probability=0.99,
            attempts=1,
            duration_ms=20.0,
        ),
    )
    monkeypatch.setattr(
        diarization,
        "diarize",
        lambda path: DiarizationResult(
            turns=[DiarizationTurn(0.0, 1.8, "SPEAKER_00", 0.94)],
            num_speakers=1,
            status="COMPLETED",
        ),
    )

    retried = client.post(f"/api/v1/audio/{first['id']}/retry?wait=true").json()
    assert retried["status"] == "TRANSCRIBED"
    assert retried["conversation_id"] == first["conversation_id"]
    assert retried["transcriptions"][-1]["diarization_status"] == "COMPLETED"
    assert retried["transcriptions"][-1]["segments"][0]["speaker"] == "SPEAKER_00"


# Verify SQLite schema auto-migration adds new columns without losing existing rows
def test_sqlite_schema_migration_preserves_existing_records(tmp_path: Path):
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE messages (id VARCHAR(40) PRIMARY KEY, text TEXT)")
    conn.execute("INSERT INTO messages (id, text) VALUES ('msg_1', 'hello')")
    conn.execute("CREATE TABLE transcriptions (id VARCHAR(40) PRIMARY KEY, status VARCHAR(16))")
    conn.execute("INSERT INTO transcriptions (id, status) VALUES ('trn_1', 'COMPLETED')")
    conn.commit()
    conn.close()

    eng = db_session._make_engine(f"sqlite:///{db_file.as_posix()}")
    db_session.ensure_schema_columns(eng)
    eng.dispose()

    conn = sqlite3.connect(str(db_file))
    msg_cols = {r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
    trn_cols = {r[1] for r in conn.execute("PRAGMA table_info(transcriptions)").fetchall()}
    assert "speaker_confidence" in msg_cols
    assert {"diarization_status", "diarization_error", "diarization_speakers"} <= trn_cols
    assert conn.execute("SELECT text FROM messages WHERE id='msg_1'").fetchone()[0] == "hello"
    conn.close()
