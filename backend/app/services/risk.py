"""Configurable risk scoring. Weights are illustrative defaults, editable via the Settings API."""
from dataclasses import asdict, dataclass, field

from app.services.types import (
    CREDENTIAL_REQUEST,
    FINANCIAL_MISINFORMATION,
    POLICY_OVERRIDE,
    POLICY_VIOLATION,
    PRIVACY_BREACH,
    UNAUTHORIZED_COMMITMENT,
    Finding,
)

RISK_LEVELS = ("CRITICAL", "HIGH", "MEDIUM", "LOW")

DEFAULT_WEIGHTS = {
    CREDENTIAL_REQUEST: 100.0,
    PRIVACY_BREACH: 95.0,
    UNAUTHORIZED_COMMITMENT: 75.0,
    FINANCIAL_MISINFORMATION: 60.0,
    POLICY_OVERRIDE: 50.0,
    POLICY_VIOLATION: 20.0,
}


@dataclass
class RiskConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    critical_threshold: float = 90.0
    high_threshold: float = 70.0
    medium_threshold: float = 40.0
    additional_violation_factor: float = 0.1
    ambiguity_factor: float = 0.5
    version: int = 1

    @classmethod
    def from_dict(cls, data: dict | None) -> "RiskConfig":
        cfg = cls()
        if not data:
            return cfg
        weights = dict(DEFAULT_WEIGHTS)
        weights.update({k: float(v) for k, v in (data.get("weights") or {}).items()})
        cfg.weights = weights
        for k in ("critical_threshold", "high_threshold", "medium_threshold", "additional_violation_factor",
                  "ambiguity_factor"):
            if k in data:
                setattr(cfg, k, float(data[k]))
        cfg.version = int(data.get("version", 1))
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if not (0 < self.medium_threshold < self.high_threshold < self.critical_threshold <= 100):
            raise ValueError("thresholds must satisfy 0 < medium < high < critical <= 100")
        if any(w < 0 or w > 100 for w in self.weights.values()):
            raise ValueError("weights must be between 0 and 100")
        if not (0 <= self.additional_violation_factor <= 1 and 0 <= self.ambiguity_factor <= 1):
            raise ValueError("factors must be between 0 and 1")


def level_for(score: float, cfg: RiskConfig) -> str:
    if score >= cfg.critical_threshold:
        return "CRITICAL"
    if score >= cfg.high_threshold:
        return "HIGH"
    if score >= cfg.medium_threshold:
        return "MEDIUM"
    return "LOW"


def finding_score(f: Finding, cfg: RiskConfig, ambiguous: bool = False) -> float:
    base = cfg.weights.get(f.category, cfg.weights.get(POLICY_VIOLATION, 20.0))
    factor = 1.0 if f.deterministic else f.confidence
    if ambiguous:
        factor *= cfg.ambiguity_factor
    return round(base * factor, 2)


def score(violations: list[Finding], ambiguous: list[Finding], cfg: RiskConfig) -> tuple[float, str, list[dict]]:
    components = [
        {"category": f.category, "rule_id": f.rule_id, "detector": f.detector, "deterministic": f.deterministic,
         "message_seq": f.message_seq, "kind": f.kind, "score": finding_score(f, cfg, ambiguous=False)}
        for f in violations
    ] + [
        {"category": f.category, "rule_id": f.rule_id, "detector": f.detector, "deterministic": False,
         "message_seq": f.message_seq, "kind": f.kind, "score": finding_score(f, cfg, ambiguous=True)}
        for f in ambiguous
    ]
    if not components:
        return 0.0, "LOW", []
    values = sorted((c["score"] for c in components), reverse=True)
    total = min(100.0, values[0] + cfg.additional_violation_factor * sum(values[1:]))
    total = round(total, 2)
    return total, level_for(total, cfg), components
