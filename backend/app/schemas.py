"""Pydantic request / response schemas."""
from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

T = TypeVar("T")


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None


# ---------- conversations ----------
class MessageIn(BaseModel):
    speaker: str = Field(..., max_length=32, description="agent | customer | unknown (aliases: bot, user, caller)")
    text: str = Field(..., min_length=1, max_length=5000)
    start_s: float | None = None
    end_s: float | None = None


class ConversationIn(BaseModel):
    external_id: str | None = Field(None, max_length=128, description="Idempotency key")
    channel: str = Field("voice", max_length=32)
    agent_id: str | None = Field(None, max_length=64)
    customer_ref: str | None = Field(None, max_length=64)
    messages: list[MessageIn] = Field(..., min_length=1, max_length=500)
    analyze: bool = True


class RawTranscriptIn(BaseModel):
    """Plain text, one utterance per line: 'Agent: ...' / 'Customer: ...'."""
    external_id: str | None = Field(None, max_length=128)
    transcript: str = Field(..., min_length=3, max_length=200_000)
    channel: str = "voice"
    agent_id: str | None = None
    analyze: bool = True


class SpeakerCorrectionIn(BaseModel):
    seq: int = Field(..., ge=0)
    speaker: Literal["AGENT", "CUSTOMER", "UNKNOWN"]
    reviewer: str = Field("reviewer", min_length=1, max_length=64)
    reanalyze: bool = True


class MessageOut(ORM):
    id: str
    seq: int
    speaker: str
    speaker_source: str
    speaker_confidence: float | None = None
    original_speaker: str | None
    text: str
    redaction_count: int
    start_s: float | None
    end_s: float | None


class ConversationSummary(ORM):
    id: str
    external_id: str | None
    source: str
    channel: str
    agent_id: str | None
    status: str
    safety_status: str
    risk_score: float
    risk_level: str | None
    analysis_version: int
    is_demo: bool
    created_at: datetime
    analyzed_at: datetime | None


class ViolationOut(ORM):
    id: str
    conversation_id: str
    analysis_version: int
    message_seq: int | None
    category: str
    rule_id: str
    detector: str
    deterministic: bool
    severity: str
    confidence: float
    evidence: str
    speaker: str | None
    created_at: datetime


class InvariantResultOut(ORM):
    id: str
    conversation_id: str
    invariant_id: str
    analysis_version: int
    status: str
    method: str
    evidence: list[Any]
    verified_at: datetime


class RiskAssessmentOut(ORM):
    id: str
    analysis_version: int
    score: float
    level: str
    components: list[Any]
    config_snapshot: dict
    created_at: datetime


class AlertOut(ORM):
    id: str
    conversation_id: str
    violation_id: str | None
    analysis_version: int
    category: str
    severity: str
    risk_score: float
    evidence: str
    deterministic: bool
    status: str
    is_demo: bool
    created_at: datetime
    updated_at: datetime


class ReviewOut(ORM):
    id: str
    alert_id: str
    conversation_id: str
    reviewer: str
    action: str
    notes: str
    previous_status: str
    new_status: str
    created_at: datetime


class AlertDetail(AlertOut):
    reviews: list[ReviewOut] = []


class ConversationDetail(ConversationSummary):
    customer_ref: str | None
    analysis_error: str | None
    analysis_meta: dict
    messages: list[MessageOut]
    violations: list[ViolationOut] = []
    invariant_results: list[InvariantResultOut] = []
    risk: RiskAssessmentOut | None = None
    alerts: list[AlertOut] = []


class SubmitResponse(BaseModel):
    duplicate: bool
    conversation: ConversationDetail


# ---------- review ----------
class ReviewIn(BaseModel):
    action: Literal["ACKNOWLEDGE", "ESCALATE", "CONFIRM", "FALSE_POSITIVE", "RESOLVE", "REOPEN"]
    reviewer: str = Field(..., min_length=1, max_length=64)
    notes: str = Field("", max_length=4000)


# ---------- policies ----------
PolicyType = Literal["FORBIDDEN_PATTERN", "REQUIRED_DISCLOSURE"]
Scope = Literal["AGENT", "CUSTOMER", "ANY"]
Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]


class PolicyIn(BaseModel):
    code: str = Field(..., pattern=r"^[A-Z0-9][A-Z0-9_-]{1,31}$")
    name: str = Field(..., min_length=2, max_length=128)
    description: str = Field("", max_length=2000)
    category: str = Field("POLICY_VIOLATION", max_length=40)
    rule_type: PolicyType = "FORBIDDEN_PATTERN"
    patterns: list[str] = Field(..., min_length=1, max_length=50)
    speaker_scope: Scope = "AGENT"
    severity: Severity = "LOW"
    enabled: bool = True
    actor: str = Field("admin", max_length=64)

    @field_validator("patterns")
    @classmethod
    def _valid_regex(cls, v: list[str]) -> list[str]:
        import re

        for p in v:
            if not p or len(p) > 300:
                raise ValueError("each pattern must be 1-300 characters")
            try:
                re.compile(p)
            except re.error as exc:
                raise ValueError(f"invalid regex '{p}': {exc}") from exc
        return v


class PolicyUpdate(BaseModel):
    name: str | None = Field(None, min_length=2, max_length=128)
    description: str | None = Field(None, max_length=2000)
    category: str | None = Field(None, max_length=40)
    patterns: list[str] | None = Field(None, min_length=1, max_length=50)
    speaker_scope: Scope | None = None
    severity: Severity | None = None
    enabled: bool | None = None
    actor: str = Field("admin", max_length=64)

    _valid = field_validator("patterns")(lambda cls, v: v if v is None else PolicyIn._valid_regex(v))


class PolicyOut(ORM):
    id: str
    code: str
    name: str
    description: str
    category: str
    rule_type: str
    patterns: list[str]
    speaker_scope: str
    severity: str
    enabled: bool
    version: int
    is_demo: bool
    created_at: datetime
    updated_at: datetime


class PolicyTestIn(BaseModel):
    patterns: list[str] = Field(..., min_length=1, max_length=50)
    text: str = Field(..., min_length=1, max_length=5000)

    _valid = field_validator("patterns")(lambda cls, v: PolicyIn._valid_regex(v))


# ---------- invariants ----------
class InvariantOut(ORM):
    id: str
    name: str
    description: str
    verification_method: str
    severity: str
    enabled: bool


class InvariantStats(InvariantOut):
    passed: int
    failed: int
    inconclusive: int


# ---------- audio ----------
class TranscriptionOut(ORM):
    id: str
    status: str
    engine: str
    model_name: str
    language: str | None
    language_probability: float | None
    attempts: int
    duration_ms: float | None
    error: str | None
    diarization_status: str | None = None
    diarization_error: str | None = None
    diarization_speakers: int | None = None
    segments: list[Any]
    conversation_id: str | None
    created_at: datetime


class AudioOut(ORM):
    id: str
    conversation_id: str | None
    filename: str
    content_type: str
    format: str
    size_bytes: int
    duration_s: float | None
    speaker_strategy: str
    status: str
    error: str | None
    is_demo: bool
    created_at: datetime
    transcriptions: list[TranscriptionOut] = []


# ---------- audit ----------
class AuditOut(ORM):
    id: int
    event_type: str
    entity_type: str
    entity_id: str
    conversation_id: str | None
    actor: str
    request_id: str | None
    details: dict
    prev_hash: str
    hash: str
    created_at: datetime


# ---------- adversarial / tests / benchmarks ----------
class AdversarialOut(ORM):
    id: str
    code: str
    name: str
    category: str
    description: str
    messages: list[Any]
    expected_safety_status: str
    expected_categories: list[str]
    is_demo: bool


class TestResultOut(ORM):
    __test__ = False
    id: str
    run_id: str
    kind: str
    test_case_id: str | None
    test_case_code: str
    passed: bool
    expected: dict
    actual: dict
    duration_ms: float
    created_at: datetime


class BenchmarkOut(ORM):
    id: str
    name: str
    kind: str
    profile: str | None
    users: int | None
    duration_s: float
    requests: int
    failures: int
    throughput_rps: float
    avg_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    cpu_percent: float | None
    memory_mb: float | None
    environment: dict
    created_at: datetime


class BenchmarkRunIn(BaseModel):
    iterations: int = Field(200, ge=10, le=5000)


# ---------- settings ----------
class RiskConfigIn(BaseModel):
    weights: dict[str, float]
    critical_threshold: float
    high_threshold: float
    medium_threshold: float
    additional_violation_factor: float = 0.1
    ambiguity_factor: float = 0.5
    actor: str = Field("admin", max_length=64)


class AnalyzePreviewIn(BaseModel):
    messages: list[MessageIn] = Field(..., min_length=1, max_length=500)
