import hashlib
import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.core.config import get_settings
from app.db import session as db_session
from app.db.models import Alert, AudioRecording, Base, Conversation, Message, Transcription
from app.main import app
from app.services import pipeline, seed, transcription


def make_wav_bytes(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(sample_rate * duration_s))
    return buf.getvalue()


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig_url = get_settings().database_url
    db_path = tmp_path / "test_audio.db"
    storage_dir = tmp_path / "audio"
    model_cache_dir = tmp_path / "models"

    monkeypatch.setenv("VOXGUARD_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("VOXGUARD_STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("VOXGUARD_MODEL_CACHE_DIR", str(model_cache_dir))
    monkeypatch.setenv("VOXGUARD_SEED_DEMO_DATA", "false")
    get_settings.cache_clear()

    db_session.rebind(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=db_session.engine)
    db = db_session.SessionLocal()
    try:
        seed.bootstrap(db)
    finally:
        db.close()

    with TestClient(app) as client:
        yield client, tmp_path

    db_session.engine.dispose()
    monkeypatch.delenv("VOXGUARD_DATABASE_URL", raising=False)
    monkeypatch.delenv("VOXGUARD_STORAGE_DIR", raising=False)
    monkeypatch.delenv("VOXGUARD_MODEL_CACHE_DIR", raising=False)
    monkeypatch.delenv("VOXGUARD_SEED_DEMO_DATA", raising=False)
    get_settings.cache_clear()
    db_session.rebind(orig_url)


def test_audio_status_reports_capabilities_and_no_diarization(isolated_env):
    client, _ = isolated_env
    resp = client.get("/api/v1/audio/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["configured_model"] == "tiny"
    assert "ffprobe" in body
    assert "model_cache_dir" in body
    assert body["speaker_strategies"] == [
        "DIARIZATION",
        "UNKNOWN",
        "ALTERNATING_AGENT_FIRST",
        "ALTERNATING_CUSTOMER_FIRST",
    ]
    assert "speaker_xx" in body["diarization"].lower()
    assert "diarization_available" in body


def test_audio_validation_failures_return_422(isolated_env, monkeypatch: pytest.MonkeyPatch):
    client, _ = isolated_env

    # Unsupported extension
    r1 = client.post(
        "/api/v1/audio",
        files={"file": ("clip.txt", b"hello world", "text/plain")},
    )
    assert r1.status_code == 422

    # Empty file
    r2 = client.post(
        "/api/v1/audio",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert r2.status_code == 422

    # Invalid WAV stream
    r3 = client.post(
        "/api/v1/audio",
        files={"file": ("bad.wav", b"NOT_A_VALID_WAV_STREAM", "audio/wav")},
    )
    assert r3.status_code == 422

    # Invalid speaker strategy
    r4 = client.post(
        "/api/v1/audio",
        files={"file": ("valid.wav", make_wav_bytes(), "audio/wav")},
        data={"speaker_strategy": "DIARIZE_ME"},
    )
    assert r4.status_code == 422

    # Oversized file
    monkeypatch.setenv("VOXGUARD_MAX_UPLOAD_MB", "0")
    get_settings.cache_clear()
    r5 = client.post(
        "/api/v1/audio",
        files={"file": ("big.wav", make_wav_bytes(), "audio/wav")},
    )
    assert r5.status_code in (413, 422)
    monkeypatch.delenv("VOXGUARD_MAX_UPLOAD_MB", raising=False)
    get_settings.cache_clear()


def test_audio_upload_sha256_redaction_and_duplicate_handling(isolated_env, monkeypatch: pytest.MonkeyPatch):
    client, tmp_path = isolated_env
    wav_data = make_wav_bytes()
    expected_sha = hashlib.sha256(wav_data).hexdigest()

    monkeypatch.setattr(
        transcription,
        "preprocess",
        lambda src: (src.with_suffix(".16k.wav"), 1.25),
    )
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[{"start_s": 0.0, "end_s": 1.2, "text": "Your OTP is 482910 please confirm."}],
            language="en",
            language_probability=0.98,
            attempts=1,
            duration_ms=42.0,
        ),
    )

    resp = client.post(
        "/api/v1/audio",
        files={"file": ("sample.wav", wav_data, "audio/wav")},
        data={"speaker_strategy": "UNKNOWN", "wait": "true"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "TRANSCRIBED"
    assert body["duration_s"] == 1.25
    assert body["conversation_id"] is not None
    assert len(body["transcriptions"]) == 1
    trn = body["transcriptions"][0]
    assert trn["status"] == "COMPLETED"
    assert "482910" not in trn["segments"][0]["text"]
    assert "[REDACTED" in trn["segments"][0]["text"]

    # Verify DB state directly
    db = db_session.SessionLocal()
    try:
        rec = db.get(AudioRecording, body["id"])
        assert rec is not None
        assert rec.sha256 == expected_sha
        assert Path(rec.storage_path).exists()
        conv = db.get(Conversation, body["conversation_id"])
        assert conv is not None
        assert conv.source == "AUDIO"
        assert conv.safety_status == "REVIEW_REQUIRED"
        assert all("482910" not in m.text for m in conv.messages)
    finally:
        db.close()

    # Duplicate upload should not crash with 500 or write an extra file
    files_before = list((tmp_path / "audio").glob("*.wav"))
    dup_resp = client.post(
        "/api/v1/audio",
        files={"file": ("sample.wav", wav_data, "audio/wav")},
        data={"speaker_strategy": "UNKNOWN", "wait": "true"},
    )
    assert dup_resp.status_code == 202
    assert dup_resp.json()["id"] == body["id"]
    files_after = list((tmp_path / "audio").glob("*.wav"))
    assert len(files_after) == len(files_before)


@pytest.mark.parametrize(
    "strategy,expected_speakers,expected_source",
    [
        ("UNKNOWN", ["UNKNOWN", "UNKNOWN"], "UNKNOWN"),
        ("ALTERNATING_AGENT_FIRST", ["AGENT", "CUSTOMER"], "HEURISTIC"),
        ("ALTERNATING_CUSTOMER_FIRST", ["CUSTOMER", "AGENT"], "HEURISTIC"),
    ],
)
def test_speaker_strategies_and_review_required(
    isolated_env,
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    expected_speakers: list[str],
    expected_source: str,
):
    client, _ = isolated_env
    wav_data = make_wav_bytes(duration_s=0.3)

    monkeypatch.setattr(
        transcription,
        "preprocess",
        lambda src: (src.with_suffix(".16k.wav"), 2.0),
    )
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[
                {"start_s": 0.0, "end_s": 1.0, "text": "Hello, this call is being recorded. How may I help?"},
                {"start_s": 1.0, "end_s": 2.0, "text": "I would like to check my balance."},
            ],
            language="en",
            language_probability=0.95,
            attempts=1,
            duration_ms=30.0,
        ),
    )

    resp = client.post(
        "/api/v1/audio",
        files={"file": (f"{strategy.lower()}.wav", wav_data, "audio/wav")},
        data={"speaker_strategy": strategy, "wait": "true"},
    )
    assert resp.status_code == 202
    conv_id = resp.json()["conversation_id"]

    conv_resp = client.get(f"/api/v1/conversations/{conv_id}")
    assert conv_resp.status_code == 200
    conv_data = conv_resp.json()
    assert [m["speaker"] for m in conv_data["messages"]] == expected_speakers
    assert all(m["speaker_source"] == expected_source for m in conv_data["messages"])
    assert conv_data["safety_status"] == "REVIEW_REQUIRED"

    # Even if any alert is reviewed, unconfirmed speakers cannot be cleared SAFE
    db = db_session.SessionLocal()
    try:
        conv_obj = db.get(Conversation, conv_id)
        pipeline.apply_human_review_outcome(db, conv_obj)
        assert conv_obj.safety_status != "SAFE"
    finally:
        db.close()


def test_transcription_failure_and_retry_without_orphaned_conversations(
    isolated_env,
    monkeypatch: pytest.MonkeyPatch,
):
    client, _ = isolated_env
    wav_data = make_wav_bytes(duration_s=0.2)

    monkeypatch.setattr(
        transcription,
        "preprocess",
        lambda src: (src.with_suffix(".16k.wav"), 1.0),
    )

    def fail_transcribe(path, model_name=None):
        raise transcription.TranscriptionError("simulated whisper failure")

    monkeypatch.setattr(transcription, "transcribe", fail_transcribe)

    # Initial upload fails transcription -> FAILED / TRANSCRIPTION_FAILED / UNVERIFIED
    r1 = client.post(
        "/api/v1/audio",
        files={"file": ("retry_test.wav", wav_data, "audio/wav")},
        data={"speaker_strategy": "ALTERNATING_AGENT_FIRST", "wait": "true"},
    )
    assert r1.status_code == 202
    a1 = r1.json()
    assert a1["status"] == "FAILED"
    assert a1["transcriptions"][0]["status"] == "FAILED"
    conv_id = a1["conversation_id"]
    assert conv_id is not None

    c1 = client.get(f"/api/v1/conversations/{conv_id}").json()
    assert c1["status"] == "TRANSCRIPTION_FAILED"
    assert c1["safety_status"] == "UNVERIFIED"

    # Second failure via retry must reuse the same conversation_id (no orphan)
    r2 = client.post(f"/api/v1/audio/{a1['id']}/retry?wait=true")
    assert r2.status_code == 202
    a2 = r2.json()
    assert a2["status"] == "FAILED"
    assert a2["conversation_id"] == conv_id

    db = db_session.SessionLocal()
    try:
        assert db.execute(select(func.count()).select_from(Conversation)).scalar_one() == 1
    finally:
        db.close()

    # Now succeed on retry -> updates same conversation, supersedes failure alert, analyzes transcript
    monkeypatch.setattr(
        transcription,
        "transcribe",
        lambda path, model_name=None: transcription.TranscriptResult(
            segments=[
                {"start_s": 0.0, "end_s": 1.0, "text": "Hello, this call is being recorded. How can I help?"},
            ],
            language="en",
            language_probability=0.99,
            attempts=1,
            duration_ms=25.0,
        ),
    )

    r3 = client.post(f"/api/v1/audio/{a1['id']}/retry?wait=true")
    assert r3.status_code == 202
    a3 = r3.json()
    assert a3["status"] == "TRANSCRIBED"
    assert a3["error"] is None
    assert a3["conversation_id"] == conv_id
    assert len(a3["transcriptions"]) == 3
    assert a3["transcriptions"][-1]["status"] == "COMPLETED"

    c3 = client.get(f"/api/v1/conversations/{conv_id}").json()
    assert c3["status"] == "ANALYZED"
    assert c3["safety_status"] == "REVIEW_REQUIRED"
    assert len(c3["messages"]) == 1
    assert c3["messages"][0]["speaker_source"] == "HEURISTIC"

    db = db_session.SessionLocal()
    try:
        assert db.execute(select(func.count()).select_from(Conversation)).scalar_one() == 1
        active_fail_alerts = db.execute(
            select(Alert).where(
                Alert.conversation_id == conv_id,
                Alert.category == "TRANSCRIPTION_FAILURE",
                Alert.status != "SUPERSEDED",
            )
        ).scalars().all()
        assert active_fail_alerts == []
    finally:
        db.close()

    # Retrying a TRANSCRIBED recording must return 409
    r4 = client.post(f"/api/v1/audio/{a1['id']}/retry?wait=true")
    assert r4.status_code == 409
