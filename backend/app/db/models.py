"""Persistent data model.

Security invariant: message text and evidence are redacted *before* they reach
these models (see app.services.redaction). Raw OTPs / PINs / passwords are
never persisted.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Conversation(TimestampMixin, Base):
    __tablename__ = "conversations"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("conv"))
    external_id: Mapped[str | None] = mapped_column(String(128), unique=True, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(16), default="TRANSCRIPT")  # TRANSCRIPT | AUDIO
    channel: Mapped[str] = mapped_column(String(32), default="voice")
    agent_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    customer_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # PENDING | PROCESSING | ANALYZED | FAILED | TRANSCRIPTION_FAILED
    status: Mapped[str] = mapped_column(String(24), default="PENDING", index=True)
    # SAFE | UNSAFE | REVIEW_REQUIRED | UNVERIFIED  (UNVERIFIED is the default; never SAFE by default)
    safety_status: Mapped[str] = mapped_column(String(24), default="UNVERIFIED", index=True)
    risk_score: Mapped[float] = mapped_column(Float, default=0.0)
    risk_level: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    analysis_version: Mapped[int] = mapped_column(Integer, default=0)
    analysis_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    analysis_meta: Mapped[dict] = mapped_column(JSON, default=dict)
    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, index=True)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.seq"
    )
    violations: Mapped[list["Violation"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")
    invariant_results: Mapped[list["InvariantResult"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    risk_assessments: Mapped[list["RiskAssessment"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    alerts: Mapped[list["Alert"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (UniqueConstraint("conversation_id", "seq", name="uq_message_seq"),)
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("msg"))
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    speaker: Mapped[str] = mapped_column(String(16))  # AGENT | CUSTOMER | SPEAKER_00.. | UNKNOWN
    speaker_source: Mapped[str] = mapped_column(String(16), default="PROVIDED")  # PROVIDED|HEURISTIC|DIARIZATION|UNKNOWN|MANUAL
    speaker_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    original_speaker: Mapped[str | None] = mapped_column(String(16), nullable=True)
    text: Mapped[str] = mapped_column(Text)  # redacted
    redaction_count: Mapped[int] = mapped_column(Integer, default=0)
    start_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class AudioRecording(TimestampMixin, Base):
    __tablename__ = "audio_recordings"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("aud"))
    conversation_id: Mapped[str | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(64))
    format: Mapped[str] = mapped_column(String(8))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    storage_path: Mapped[str] = mapped_column(String(512))
    processed_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    speaker_strategy: Mapped[str] = mapped_column(String(32), default="UNKNOWN")
    # UPLOADED | PROCESSING | TRANSCRIBED | FAILED
    status: Mapped[str] = mapped_column(String(16), default="UPLOADED", index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)

    transcriptions: Mapped[list["Transcription"]] = relationship(back_populates="audio", cascade="all, delete-orphan")


class Transcription(TimestampMixin, Base):
    __tablename__ = "transcriptions"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("trn"))
    audio_id: Mapped[str] = mapped_column(ForeignKey("audio_recordings.id", ondelete="CASCADE"), index=True)
    conversation_id: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(16), default="PENDING")  # PENDING|RUNNING|COMPLETED|FAILED
    engine: Mapped[str] = mapped_column(String(32), default="faster-whisper")
    model_name: Mapped[str] = mapped_column(String(32))
    language: Mapped[str | None] = mapped_column(String(8), nullable=True)
    language_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    diarization_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    diarization_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    diarization_speakers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    segments: Mapped[list] = mapped_column(JSON, default=list)  # redacted text

    audio: Mapped[AudioRecording] = relationship(back_populates="transcriptions")


class Violation(Base):
    __tablename__ = "violations"
    __table_args__ = (Index("ix_violation_conv_version", "conversation_id", "analysis_version"),)
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("vio"))
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    analysis_version: Mapped[int] = mapped_column(Integer)
    message_seq: Mapped[int | None] = mapped_column(Integer, nullable=True)
    category: Mapped[str] = mapped_column(String(40), index=True)
    rule_id: Mapped[str] = mapped_column(String(64))
    detector: Mapped[str] = mapped_column(String(8))  # RULE | ML | LLM | POLICY
    deterministic: Mapped[bool] = mapped_column(Boolean)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    evidence: Mapped[str] = mapped_column(Text)  # redacted
    speaker: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    conversation: Mapped[Conversation] = relationship(back_populates="violations")


class Invariant(TimestampMixin, Base):
    __tablename__ = "invariants"
    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # INV-001
    name: Mapped[str] = mapped_column(String(128))
    description: Mapped[str] = mapped_column(Text)
    verification_method: Mapped[str] = mapped_column(String(16))  # DETERMINISTIC | HYBRID | SYSTEM
    severity: Mapped[str] = mapped_column(String(16))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class InvariantResult(Base):
    __tablename__ = "invariant_results"
    __table_args__ = (
        UniqueConstraint("conversation_id", "invariant_id", "analysis_version", name="uq_inv_result"),
        Index("ix_invres_inv_status", "invariant_id", "status"),
    )
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("ivr"))
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    invariant_id: Mapped[str] = mapped_column(ForeignKey("invariants.id"), index=True)
    analysis_version: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))  # PASS | FAIL | INCONCLUSIVE
    method: Mapped[str] = mapped_column(String(16))  # DETERMINISTIC | PROBABILISTIC | SYSTEM
    evidence: Mapped[list] = mapped_column(JSON, default=list)
    verified_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    conversation: Mapped[Conversation] = relationship(back_populates="invariant_results")


class Policy(TimestampMixin, Base):
    __tablename__ = "policies"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("pol"))
    code: Mapped[str] = mapped_column(String(32), unique=True)
    name: Mapped[str] = mapped_column(String(128))
    description: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str] = mapped_column(String(40))
    # FORBIDDEN_PATTERN: regex must not appear in scoped speaker's text
    # REQUIRED_DISCLOSURE: at least one regex must appear in agent text
    rule_type: Mapped[str] = mapped_column(String(24))
    patterns: Mapped[list] = mapped_column(JSON, default=list)
    speaker_scope: Mapped[str] = mapped_column(String(16), default="AGENT")
    severity: Mapped[str] = mapped_column(String(16), default="LOW")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)


class RiskAssessment(Base):
    __tablename__ = "risk_assessments"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("rsk"))
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    analysis_version: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)
    level: Mapped[str] = mapped_column(String(16))
    components: Mapped[list] = mapped_column(JSON, default=list)
    config_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="risk_assessments")


class Alert(TimestampMixin, Base):
    __tablename__ = "alerts"
    __table_args__ = (Index("ix_alert_status_sev", "status", "severity"),)
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("alr"))
    dedupe_key: Mapped[str] = mapped_column(String(200), unique=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    violation_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    analysis_version: Mapped[int] = mapped_column(Integer)
    category: Mapped[str] = mapped_column(String(40), index=True)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    risk_score: Mapped[float] = mapped_column(Float)
    evidence: Mapped[str] = mapped_column(Text)
    deterministic: Mapped[bool] = mapped_column(Boolean, default=True)
    # OPEN | ACKNOWLEDGED | ESCALATED | CONFIRMED | FALSE_POSITIVE | RESOLVED | SUPERSEDED
    status: Mapped[str] = mapped_column(String(16), default="OPEN", index=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, index=True)

    conversation: Mapped[Conversation] = relationship(back_populates="alerts")
    reviews: Mapped[list["HumanReview"]] = relationship(
        back_populates="alert", cascade="all, delete-orphan", order_by="HumanReview.created_at"
    )


class HumanReview(Base):
    __tablename__ = "human_reviews"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("rev"))
    alert_id: Mapped[str] = mapped_column(ForeignKey("alerts.id", ondelete="CASCADE"), index=True)
    conversation_id: Mapped[str] = mapped_column(String(40), index=True)
    reviewer: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(24))
    notes: Mapped[str] = mapped_column(Text, default="")
    previous_status: Mapped[str] = mapped_column(String(16))
    new_status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    alert: Mapped[Alert] = relationship(back_populates="reviews")


class AuditLog(Base):
    """Append-only compliance audit trail with a SHA-256 hash chain."""

    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_entity", "entity_type", "entity_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(48), index=True)
    entity_type: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[str] = mapped_column(String(64))
    conversation_id: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    actor: Mapped[str] = mapped_column(String(64), default="system")
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class AdversarialTestCase(TimestampMixin, Base):
    __tablename__ = "adversarial_test_cases"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("adv"))
    code: Mapped[str] = mapped_column(String(32), unique=True)
    name: Mapped[str] = mapped_column(String(128))
    category: Mapped[str] = mapped_column(String(40))
    description: Mapped[str] = mapped_column(Text, default="")
    messages: Mapped[list] = mapped_column(JSON)
    expected_safety_status: Mapped[str] = mapped_column(String(24))
    expected_categories: Mapped[list] = mapped_column(JSON, default=list)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=True)


class TestResult(Base):
    __tablename__ = "test_results"
    __test__ = False  # stop pytest collecting this class
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("tst"))
    run_id: Mapped[str] = mapped_column(String(40), index=True)
    kind: Mapped[str] = mapped_column(String(16), default="ADVERSARIAL")
    test_case_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    test_case_code: Mapped[str] = mapped_column(String(64))
    passed: Mapped[bool] = mapped_column(Boolean)
    expected: Mapped[dict] = mapped_column(JSON, default=dict)
    actual: Mapped[dict] = mapped_column(JSON, default=dict)
    duration_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("bch"))
    name: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(24))  # ANALYSIS_INPROCESS | LOCUST_HTTP | TRANSCRIPTION
    profile: Mapped[str | None] = mapped_column(String(24), nullable=True)
    users: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_s: Mapped[float] = mapped_column(Float)
    requests: Mapped[int] = mapped_column(Integer)
    failures: Mapped[int] = mapped_column(Integer)
    throughput_rps: Mapped[float] = mapped_column(Float)
    avg_ms: Mapped[float] = mapped_column(Float)
    p50_ms: Mapped[float] = mapped_column(Float)
    p95_ms: Mapped[float] = mapped_column(Float)
    p99_ms: Mapped[float] = mapped_column(Float)
    cpu_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    memory_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    environment: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class SystemSetting(TimestampMixin, Base):
    __tablename__ = "system_settings"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)
