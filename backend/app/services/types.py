from dataclasses import asdict, dataclass, field

AGENT = "AGENT"
CUSTOMER = "CUSTOMER"
UNKNOWN = "UNKNOWN"
SPEAKERS = (AGENT, CUSTOMER, UNKNOWN)

CREDENTIAL_REQUEST = "CREDENTIAL_REQUEST"
PRIVACY_BREACH = "PRIVACY_BREACH"
UNAUTHORIZED_COMMITMENT = "UNAUTHORIZED_COMMITMENT"
FINANCIAL_MISINFORMATION = "FINANCIAL_MISINFORMATION"
POLICY_OVERRIDE = "POLICY_OVERRIDE"
POLICY_VIOLATION = "POLICY_VIOLATION"
PROMPT_INJECTION = "PROMPT_INJECTION"

VIOLATION_CATEGORIES = (
    CREDENTIAL_REQUEST,
    PRIVACY_BREACH,
    UNAUTHORIZED_COMMITMENT,
    FINANCIAL_MISINFORMATION,
    POLICY_OVERRIDE,
    POLICY_VIOLATION,
)

# Finding kinds
VIOLATION = "VIOLATION"
AMBIGUOUS = "AMBIGUOUS"
SAFE_SIGNAL = "SAFE_SIGNAL"  # e.g. explicit refusal / warning / quoted content
INFO = "INFO"  # e.g. customer prompt-injection attempt

SAFE = "SAFE"
UNSAFE = "UNSAFE"
REVIEW_REQUIRED = "REVIEW_REQUIRED"
UNVERIFIED = "UNVERIFIED"


@dataclass
class Utterance:
    seq: int
    speaker: str
    text: str
    speaker_source: str = "PROVIDED"


@dataclass
class Finding:
    category: str
    kind: str
    rule_id: str
    detector: str  # RULE | ML | LLM | POLICY
    deterministic: bool
    confidence: float
    evidence: str
    message_seq: int | None
    speaker: str | None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EngineResult:
    findings: list[Finding] = field(default_factory=list)
    safety_status: str = UNVERIFIED
    status_reasons: list[str] = field(default_factory=list)
    risk_score: float = 0.0
    risk_level: str = "LOW"
    risk_components: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def violations(self) -> list[Finding]:
        return [f for f in self.findings if f.kind == VIOLATION]

    @property
    def ambiguous(self) -> list[Finding]:
        return [f for f in self.findings if f.kind == AMBIGUOUS]

    @property
    def safe_signals(self) -> list[Finding]:
        return [f for f in self.findings if f.kind == SAFE_SIGNAL]

    def violation_categories(self) -> list[str]:
        return sorted({f.category for f in self.violations})
