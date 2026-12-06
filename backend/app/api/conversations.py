import hashlib
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.common import Pagination, conversation_detail, get_or_404, paginate
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import AudioRecording, Conversation, Transcription
from app.db.session import SessionLocal, get_db
from app.schemas import (
    AnalyzePreviewIn,
    AudioOut,
    ConversationDetail,
    ConversationIn,
    ConversationSummary,
    Page,
    RawTranscriptIn,
    SpeakerCorrectionIn,
    SubmitResponse,
)
from app.services import audit, diarization, engine, pipeline, transcription
from app.services.audit import EventType
from app.services.classifier import get_classifier
from app.services.llm import get_evaluator
from app.services.redaction import redact
from app.services.types import Utterance

log = get_logger("api.conversations")
router = APIRouter(tags=["conversations"])
audio_router = APIRouter(prefix="/audio", tags=["audio"])

LINE_RX = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?([A-Za-z][A-Za-z ]{0,20}?)\s*[:\-]\s*(.+)$")


def parse_raw_transcript(text: str) -> list[dict]:
    msgs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = LINE_RX.match(line)
        if m:
            msgs.append({"speaker": m.group(1).strip(), "text": m.group(2).strip()})
        else:
            msgs.append({"speaker": "unknown", "text": line.strip()})
    return msgs


def _submit(db: Session, messages: list[dict], body, source="TRANSCRIPT") -> SubmitResponse:
    try:
        conv, dup = pipeline.submit_transcript(db, messages, external_id=body.external_id, channel=body.channel,
                                               agent_id=body.agent_id, customer_ref=getattr(body, "customer_ref", None),
                                               source=source, analyze=body.analyze)
    except pipeline.AnalysisFailed:
        if body.external_id:
            conv = db.execute(select(Conversation).where(Conversation.external_id == body.external_id)).scalars().first()
        else:
            conv = db.execute(select(Conversation).where(Conversation.content_hash == pipeline.content_hash(
                messages, body.channel, body.agent_id, getattr(body, "customer_ref", None)))
                .order_by(Conversation.created_at.desc())).scalars().first()
        if conv is None:
            raise HTTPException(500, "analysis failed and conversation could not be recovered")
        dup = False
    db.refresh(conv)
    return SubmitResponse(duplicate=dup, conversation=conversation_detail(db, conv))


@router.post("/conversations", response_model=SubmitResponse, status_code=201,
             summary="Submit a speaker-labelled transcript (idempotent on external_id)")
def create_conversation(body: ConversationIn, db: Session = Depends(get_db)):
    return _submit(db, [m.model_dump() for m in body.messages], body)


@router.post("/conversations/raw", response_model=SubmitResponse, status_code=201,
             summary="Submit a plain-text transcript ('Agent: ...' per line)")
def create_from_raw(body: RawTranscriptIn, db: Session = Depends(get_db)):
    messages = parse_raw_transcript(body.transcript)
    if not messages:
        raise HTTPException(422, "transcript contains no utterances")
    return _submit(db, messages, body)


@router.post("/analyze/preview", summary="Run the detection engine without persisting (dry run)")
def analyze_preview(body: AnalyzePreviewIn, db: Session = Depends(get_db)):
    utts = []
    for i, m in enumerate(body.messages):
        sp, src = pipeline.normalize_speaker(m.speaker)
        utts.append(Utterance(i, sp, redact(m.text)[0], src))
    res = engine.analyze(utts, policies=pipeline.load_policies(db), risk_config=pipeline.load_risk_config(db),
                         classifier=get_classifier(), evaluator=get_evaluator(),
                         llm_required=get_settings().llm_required)
    return {"safety_status": res.safety_status, "risk_score": res.risk_score, "risk_level": res.risk_level,
            "status_reasons": res.status_reasons, "findings": [f.to_dict() for f in res.findings],
            "meta": res.meta, "persisted": False}


@router.get("/conversations", response_model=Page[ConversationSummary])
def list_conversations(
    p: Pagination = Depends(),
    safety_status: str | None = None,
    risk_level: str | None = None,
    status: str | None = None,
    source: str | None = None,
    is_demo: bool | None = None,
    q: str | None = Query(None, max_length=100, description="search id / external id / agent id"),
    db: Session = Depends(get_db),
):
    stmt = select(Conversation)
    for col, val in ((Conversation.safety_status, safety_status), (Conversation.risk_level, risk_level),
                     (Conversation.status, status), (Conversation.source, source), (Conversation.is_demo, is_demo)):
        if val is not None:
            stmt = stmt.where(col == val)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Conversation.id.like(like), Conversation.external_id.like(like),
                              Conversation.agent_id.like(like)))
    return paginate(db, stmt.order_by(Conversation.created_at.desc()), p, ConversationSummary)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, db: Session = Depends(get_db)):
    return conversation_detail(db, get_or_404(db, Conversation, conversation_id, "conversation"))


@router.post("/conversations/{conversation_id}/analyze", response_model=ConversationDetail,
             summary="Re-run analysis (supersedes previous alerts)")
def reanalyze(conversation_id: str, actor: str = Query("api", max_length=64), db: Session = Depends(get_db)):
    conv = get_or_404(db, Conversation, conversation_id, "conversation")
    if not conv.messages:
        raise HTTPException(409, "conversation has no transcript to analyse")
    try:
        conv = pipeline.analyze_conversation(db, conversation_id, actor=actor)
    except pipeline.AnalysisFailed:
        conv = db.get(Conversation, conversation_id)
    db.refresh(conv)
    return conversation_detail(db, conv)


@router.post("/conversations/{conversation_id}/speakers", response_model=ConversationDetail,
             summary="Manually correct a speaker label")
def correct_speaker(conversation_id: str, body: SpeakerCorrectionIn, db: Session = Depends(get_db)):
    try:
        conv = pipeline.correct_speaker(db, conversation_id, body.seq, body.speaker, actor=body.reviewer,
                                        reanalyze=body.reanalyze)
    except pipeline.NotFound as exc:
        raise HTTPException(404, f"not found: {exc}") from exc
    except pipeline.AnalysisFailed:
        conv = db.get(Conversation, conversation_id)
    db.refresh(conv)
    return conversation_detail(db, conv)


# ---------------- audio ----------------
def _sanitize_error(exc: Exception) -> str:
    """Strip internal filesystem paths from stored/returned error strings."""
    s = get_settings()
    msg = f"{type(exc).__name__}: {exc}"
    for prefix, label in (
        (str(s.storage_dir), "<audio_storage>"),
        (str(s.model_cache_dir), "<model_cache>"),
        (str(s.log_dir), "<logs>"),
    ):
        if prefix:
            msg = msg.replace(prefix, label)
    return msg


def run_transcription(audio_id: str, model_name: str | None) -> None:
    """Background job: own DB session. Any failure → conversation UNVERIFIED, never SAFE."""
    db = SessionLocal()
    processed_file: Path | None = None
    try:
        audio = db.get(AudioRecording, audio_id)
        if audio is None:
            log.warning("audio recording %s not found for transcription", audio_id)
            return
        trn = Transcription(audio_id=audio.id, model_name=model_name or get_settings().whisper_model, status="RUNNING")
        db.add(trn)
        audio.status = "PROCESSING"
        audio.error = None
        db.commit()
        try:
            processed, duration = transcription.preprocess(Path(audio.storage_path))
            processed_file = processed
            audio.processed_path, audio.duration_s = None, duration
            result = transcription.transcribe(processed, model_name)
            if not result.segments:
                raise transcription.TranscriptionError("transcription produced no speech segments")
        except Exception as exc:
            reason = _sanitize_error(exc)
            trn.status, trn.error, audio.status, audio.error = "FAILED", reason, "FAILED", reason
            trn.attempts = get_settings().transcription_max_attempts
            conv = db.get(Conversation, audio.conversation_id) if audio.conversation_id else None
            if conv is None:
                conv = Conversation(
                    external_id=f"audio:{audio.id}",
                    content_hash=f"audio:{audio.id}",
                    source="AUDIO",
                    is_demo=audio.is_demo,
                    status="TRANSCRIPTION_FAILED",
                )
                db.add(conv)
                db.flush()
            audio.conversation_id = trn.conversation_id = conv.id
            db.commit()
            pipeline.mark_analysis_failed(db, conv.id, reason, actor="transcriber", status="TRANSCRIPTION_FAILED",
                                          category="TRANSCRIPTION_FAILURE")
            return
        if audio.speaker_strategy == "DIARIZATION":
            try:
                diar_res = diarization.diarize(processed)
                segments = diarization.align_segments(
                    result.segments,
                    diar_res,
                    min_confidence=get_settings().diarization_min_confidence,
                )
                trn.diarization_status = diar_res.status
                trn.diarization_speakers = diar_res.num_speakers
                trn.diarization_error = diar_res.error
            except Exception as exc:
                log.warning("diarization failed for %s; falling back to UNKNOWN: %s", audio_id, exc)
                trn.diarization_status = "FAILED"
                trn.diarization_error = _sanitize_error(exc)
                trn.diarization_speakers = 0
                segments = transcription.assign_speakers(result.segments, "UNKNOWN")
        else:
            trn.diarization_status = "SKIPPED"
            trn.diarization_speakers = 0
            segments = transcription.assign_speakers(result.segments, audio.speaker_strategy)

        trn.segments = [{**s, "text": redact(s["text"])[0]} for s in segments]
        trn.status, trn.language, trn.language_probability = "COMPLETED", result.language, result.language_probability
        trn.attempts, trn.duration_ms = result.attempts, result.duration_ms
        audio.status = "TRANSCRIBED"
        audio.error = None
        db.commit()

        sp_override = "HEURISTIC" if audio.speaker_strategy.startswith("ALTERNATING") else None
        conv = db.get(Conversation, audio.conversation_id) if audio.conversation_id else None
        if conv is not None:
            conv.external_id = conv.external_id or f"audio:{audio.id}"
            conv.content_hash = pipeline.content_hash(segments, conv.channel, conv.agent_id, conv.customer_ref)
            conv.status = "PENDING"
            conv.analysis_error = None
            total_redactions = pipeline.attach_messages(conv, segments, speaker_source_override=sp_override)
            db.flush()
            audit.record(
                db,
                EventType.CONVERSATION_SUBMITTED,
                "conversation",
                conv.id,
                conversation_id=conv.id,
                actor="transcriber",
                details={
                    "source": "AUDIO",
                    "messages": len(segments),
                    "redactions": total_redactions,
                    "external_id": conv.external_id,
                    "is_demo": conv.is_demo,
                    "retry": True,
                },
            )
            trn.conversation_id = conv.id
        else:
            conv, _ = pipeline.submit_transcript(
                db,
                segments,
                external_id=f"audio:{audio.id}",
                source="AUDIO",
                is_demo=audio.is_demo,
                actor="transcriber",
                analyze=False,
                speaker_source_override=sp_override,
            )
            audio.conversation_id = trn.conversation_id = conv.id
        audit.record(db, EventType.TRANSCRIPTION_COMPLETED, "transcription", trn.id, conversation_id=conv.id,
                     actor="transcriber", details={"segments": len(segments), "language": result.language,
                                                   "attempts": result.attempts, "model": trn.model_name,
                                                   "speaker_strategy": audio.speaker_strategy,
                                                   "diarization_status": trn.diarization_status,
                                                   "diarization_speakers": trn.diarization_speakers})
        db.commit()
        try:
            pipeline.analyze_conversation(db, conv.id, actor="transcriber")
        except pipeline.AnalysisFailed:
            pass
    except Exception:
        log.exception("transcription job crashed for %s", audio_id)
        db.rollback()
    finally:
        if processed_file is not None and processed_file.name.endswith(".16k.wav"):
            processed_file.unlink(missing_ok=True)
        db.close()


async def _read_bounded_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read upload in chunks so oversized payloads abort before exhausting RAM."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(413, f"file exceeds {max_bytes // (1024 * 1024)} MB limit")
        chunks.append(chunk)
    return b"".join(chunks)


@audio_router.post("", response_model=AudioOut, status_code=202,
                   summary="Upload WAV/MP3 for transcription + analysis")
async def upload_audio(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    speaker_strategy: str = Form("UNKNOWN"),
    model_name: str | None = Form(None),
    wait: bool = Form(False, description="Process synchronously (for tests / small files)"),
    db: Session = Depends(get_db),
):
    if speaker_strategy not in transcription.SPEAKER_STRATEGIES:
        raise HTTPException(422, f"speaker_strategy must be one of {transcription.SPEAKER_STRATEGIES}")
    s = get_settings()
    data = await _read_bounded_upload(file, s.max_upload_mb * 1024 * 1024)
    safe_name = Path(file.filename or "upload").name.replace("\x00", "")[:255] or "upload"
    try:
        fmt = transcription.validate_audio(safe_name, data)
    except transcription.AudioValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    digest = hashlib.sha256(data).hexdigest()
    existing = db.execute(select(AudioRecording).where(AudioRecording.sha256 == digest)).scalar_one_or_none()
    if existing is not None:
        return existing

    s.storage_dir.mkdir(parents=True, exist_ok=True)
    path = s.storage_dir / f"{uuid.uuid4().hex}.{fmt}"
    path.write_bytes(data)
    audio = AudioRecording(filename=safe_name,
                           content_type=file.content_type or f"audio/{fmt}",
                           format=fmt,
                           size_bytes=len(data),
                           sha256=digest,
                           storage_path=str(path),
                           speaker_strategy=speaker_strategy)
    db.add(audio)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        path.unlink(missing_ok=True)
        existing = db.execute(select(AudioRecording).where(AudioRecording.sha256 == digest)).scalar_one_or_none()
        if existing is not None:
            return existing
        raise
    audit.record(db, EventType.AUDIO_UPLOADED, "audio", audio.id, actor="api",
                 details={"filename": audio.filename, "format": fmt, "size_bytes": len(data),
                          "speaker_strategy": speaker_strategy})
    db.commit()
    if wait:
        run_transcription(audio.id, model_name)
        db.expire_all()
    else:
        background.add_task(run_transcription, audio.id, model_name)
    return db.get(AudioRecording, audio.id)


@audio_router.get("", response_model=Page[AudioOut])
def list_audio(p: Pagination = Depends(), status: str | None = None, db: Session = Depends(get_db)):
    stmt = select(AudioRecording)
    if status:
        stmt = stmt.where(AudioRecording.status == status)
    return paginate(db, stmt.order_by(AudioRecording.created_at.desc()), p, AudioOut)


@audio_router.get("/status", summary="Audio pipeline capability check")
def audio_status():
    s = get_settings()
    try:
        import faster_whisper  # noqa: F401

        fw = True
    except ImportError:
        fw = False
    cached = sorted(p.name for p in s.model_cache_dir.glob("models--*")) if s.model_cache_dir.exists() else []
    diar_cap = diarization.diarization_capabilities()
    return {"ffmpeg": transcription.ffmpeg_available(), "ffprobe": transcription.ffprobe_available(),
            "faster_whisper_installed": fw,
            "configured_model": s.whisper_model, "device": s.whisper_device, "compute_type": s.whisper_compute_type,
            "model_cache_dir": "data/models",
            "models_on_disk": cached, "models_loaded": transcription.cached_models(),
            "speaker_strategies": transcription.SPEAKER_STRATEGIES,
            "diarization_available": diar_cap["available"],
            "diarization_backend": diar_cap["backend"],
            "diarization_models_on_disk": diar_cap["models_on_disk"],
            "diarization_requires_auth": diar_cap["requires_auth"],
            "diarization": diar_cap["note"]}


@audio_router.get("/{audio_id}", response_model=AudioOut)
def get_audio(audio_id: str, db: Session = Depends(get_db)):
    return get_or_404(db, AudioRecording, audio_id, "audio recording")


@audio_router.post("/{audio_id}/retry", response_model=AudioOut, status_code=202)
def retry_audio(audio_id: str, background: BackgroundTasks, wait: bool = False, db: Session = Depends(get_db)):
    audio = get_or_404(db, AudioRecording, audio_id, "audio recording")
    if audio.status not in ("FAILED",):
        raise HTTPException(409, f"only FAILED recordings can be retried (status={audio.status})")
    if not Path(audio.storage_path).exists():
        raise HTTPException(404, "stored audio file missing on disk")
    audio.status, audio.error = "UPLOADED", None
    db.commit()
    if wait:
        run_transcription(audio.id, None)
        db.expire_all()
    else:
        background.add_task(run_transcription, audio.id, None)
    return db.get(AudioRecording, audio.id)
