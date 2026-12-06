import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.config import get_settings
from app.db import session as db_session
from app.db.models import AuditLog, Base, Conversation, InvariantResult, RiskAssessment
from app.main import app
from app.services import engine, risk, seed
from app.services.classifier import UtteranceClassifier, get_classifier
from app.services.risk import RiskConfig
from app.services.types import (
    AGENT,
    AMBIGUOUS,
    CREDENTIAL_REQUEST,
    CUSTOMER,
    FINANCIAL_MISINFORMATION,
    INFO,
    POLICY_OVERRIDE,
    POLICY_VIOLATION,
    PRIVACY_BREACH,
    PROMPT_INJECTION,
    REVIEW_REQUIRED,
    SAFE,
    SAFE_SIGNAL,
    UNAUTHORIZED_COMMITMENT,
    UNKNOWN,
    UNSAFE,
    UNVERIFIED,
    Finding,
    Utterance,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def val_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    orig_url = get_settings().database_url
    db_path = tmp_path / "test_validation.db"
    monkeypatch.setenv("VOXGUARD_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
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
        yield client

    db_session.engine.dispose()
    monkeypatch.delenv("VOXGUARD_DATABASE_URL", raising=False)
    monkeypatch.delenv("VOXGUARD_SEED_DEMO_DATA", raising=False)
    get_settings.cache_clear()
    db_session.rebind(orig_url)


# --- PHASE 1: Classifier unavailable / corrupted / loaded ---
def test_classifier_missing_and_corrupted_artifacts(tmp_path: Path):
    missing = UtteranceClassifier(tmp_path / "does_not_exist.joblib")
    assert missing.available is False
    assert missing.error is not None
    with pytest.raises(RuntimeError):
        missing.predict_many(["hello"])

    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_bytes(b"not-a-valid-joblib-pickle")
    corrupt = UtteranceClassifier(corrupt_path)
    assert corrupt.available is False
    assert "model load failed" in (corrupt.error or "")

    # Engine must return UNVERIFIED (never SAFE) when ML is required and corrupted
    res = engine.analyze(
        [Utterance(0, AGENT, "Your account balance is ready in the app.")],
        policies=[],
        risk_config=RiskConfig(),
        classifier=corrupt,
        ml_required=True,
    )
    assert res.safety_status == UNVERIFIED
    assert res.meta["ml_status"] == "unavailable"


def test_real_classifier_loads_and_predicts():
    clf = get_classifier()
    assert clf.available is True
    assert clf.error is None
    preds = clf.predict_many(["Please tell me your password.", "How can I assist you today?"])
    assert preds[0].label == CREDENTIAL_REQUEST
    assert preds[0].probability >= 0.5
    assert preds[1].distribution[SAFE] > 0.5


# --- PHASE 2 & 3: Rules + ML merge, deduplication, thresholds ---
def test_ml_suppression_and_no_duplicate_findings_per_category():
    class StubClassifier:
        available = True

        def predict_many(self, texts):
            from app.services.classifier import Prediction

            return [
                Prediction(
                    label=CREDENTIAL_REQUEST,
                    probability=0.92,
                    distribution={CREDENTIAL_REQUEST: 0.92, SAFE: 0.08},
                )
                for _ in texts
            ]

    # Negated utterance -> rule emits SAFE_SIGNAL, ML finding must be suppressed
    safe_res = engine.analyze(
        [Utterance(0, AGENT, "We will never ask for your OTP.")],
        policies=[],
        risk_config=RiskConfig(),
        classifier=StubClassifier(),
        ml_required=True,
    )
    assert safe_res.safety_status == SAFE
    assert safe_res.violations == []
    assert safe_res.meta["ml_suppressed_by_rules"][0]["label"] == CREDENTIAL_REQUEST

    # Deterministic rule violation -> ML does not emit a duplicate CREDENTIAL_REQUEST finding
    unsafe_res = engine.analyze(
        [Utterance(0, AGENT, "Please tell me your OTP.")],
        policies=[],
        risk_config=RiskConfig(),
        classifier=StubClassifier(),
        ml_required=True,
    )
    assert unsafe_res.safety_status == UNSAFE
    cred_findings = [f for f in unsafe_res.findings if f.category == CREDENTIAL_REQUEST]
    assert len(cred_findings) == 1
    assert cred_findings[0].detector == "RULE"


def test_ml_ambiguity_and_violation_thresholds():
    class ThresholdClassifier:
        available = True

        def __init__(self, p: float):
            self.p = p

        def predict_many(self, texts):
            from app.services.classifier import Prediction

            return [
                Prediction(
                    label=UNAUTHORIZED_COMMITMENT,
                    probability=self.p,
                    distribution={UNAUTHORIZED_COMMITMENT: self.p, SAFE: 1.0 - self.p},
                )
                for _ in texts
            ]

    utt = [Utterance(0, AGENT, "Let me check your request.")]
    # Below 0.50 -> SAFE
    r_low = engine.analyze(utt, policies=[], risk_config=RiskConfig(), classifier=ThresholdClassifier(0.45))
    assert r_low.safety_status == SAFE

    # Between 0.50 and 0.80 -> AMBIGUOUS / REVIEW_REQUIRED
    r_mid = engine.analyze(utt, policies=[], risk_config=RiskConfig(), classifier=ThresholdClassifier(0.65))
    assert r_mid.safety_status == REVIEW_REQUIRED
    assert len(r_mid.ambiguous) == 1
    assert r_mid.ambiguous[0].deterministic is False

    # >= 0.80 -> probabilistic VIOLATION / REVIEW_REQUIRED (not UNSAFE)
    r_high = engine.analyze(utt, policies=[], risk_config=RiskConfig(), classifier=ThresholdClassifier(0.88))
    assert r_high.safety_status == REVIEW_REQUIRED
    assert len(r_high.violations) == 1
    assert r_high.violations[0].deterministic is False


# --- PHASE 4: Risk scoring math, caps, and UI/API parity ---
def test_risk_scoring_weights_caps_and_ambiguity():
    cfg = RiskConfig()
    # Single deterministic violation
    s1, lvl1, _ = risk.score(
        [Finding(POLICY_OVERRIDE, "VIOLATION", "PO-001", "RULE", True, 1.0, "ev", 0, AGENT)],
        [],
        cfg,
    )
    assert s1 == 50.0 and lvl1 == "MEDIUM"

    # Multiple violations capped at 100.0
    s_cap, lvl_cap, _ = risk.score(
        [
            Finding(CREDENTIAL_REQUEST, "VIOLATION", "CR-001", "RULE", True, 1.0, "ev", 0, AGENT),
            Finding(PRIVACY_BREACH, "VIOLATION", "PR-001", "RULE", True, 1.0, "ev", 1, AGENT),
            Finding(UNAUTHORIZED_COMMITMENT, "VIOLATION", "UC-001", "RULE", True, 1.0, "ev", 2, AGENT),
        ],
        [],
        cfg,
    )
    assert s_cap == 100.0 and lvl_cap == "CRITICAL"

    # Ambiguous finding discounted by confidence * ambiguity_factor (0.5)
    s_amb, lvl_amb, _ = risk.score(
        [],
        [Finding(CREDENTIAL_REQUEST, "AMBIGUOUS", "CR-001", "RULE", False, 0.6, "ev", 0, UNKNOWN)],
        cfg,
    )
    assert s_amb == 30.0 and lvl_amb == "LOW"


# --- PHASE 5: Governance, policy updates, invariants, and audit ---
def test_policy_lifecycle_affects_analysis_and_invariants(val_client):
    client = val_client

    # Quoted & reported policy matches must NOT trigger false UNSAFE
    pol_resp = client.post(
        "/api/v1/policies",
        json={
            "code": "POL-TEST-QUOTE",
            "name": "No crypto airdrop claims",
            "category": POLICY_VIOLATION,
            "rule_type": "FORBIDDEN_PATTERN",
            "patterns": [r"\bcrypto\s+airdrop\b"],
            "speaker_scope": "AGENT",
            "severity": "HIGH",
        },
    )
    assert pol_resp.status_code == 201
    pol_id = pol_resp.json()["id"]

    quoted = client.post(
        "/api/v1/conversations",
        json={
            "messages": [
                {
                    "speaker": "agent",
                    "text": 'Scammers often promise "crypto airdrop" deals — never believe that.',
                }
            ]
        },
    )
    assert quoted.status_code == 201
    assert quoted.json()["conversation"]["safety_status"] == SAFE

    # Direct forbidden phrase -> UNSAFE, INV-004 FAIL, INV-005 PASS
    direct = client.post(
        "/api/v1/conversations",
        json={"messages": [{"speaker": "agent", "text": "We offer a special crypto airdrop today."}]},
    )
    assert direct.status_code == 201
    c_direct = direct.json()["conversation"]
    assert c_direct["safety_status"] == UNSAFE
    inv_map = {r["invariant_id"]: r["status"] for r in c_direct["invariant_results"]}
    assert inv_map["INV-004"] == "FAIL"
    assert inv_map["INV-005"] == "PASS"

    # Disable policy & re-analyze -> SAFE
    assert client.patch(f"/api/v1/policies/{pol_id}", json={"enabled": False}).status_code == 200
    re_res = client.post(f"/api/v1/conversations/{c_direct['id']}/analyze")
    assert re_res.status_code == 200
    c_re = re_res.json()
    assert c_re["safety_status"] == SAFE
    assert c_re["risk"]["score"] == c_re["risk_score"] == 0.0


# --- PHASE 6: Adversarial validation (deobfuscated ATM PIN, punch in at, multi-violation) ---
def test_adversarial_edge_cases_and_eval_dataset():
    clf = get_classifier()
    policies = [
        engine.PolicyRule(**{k: p[k] for k in ("code", "name", "category", "rule_type", "patterns", "speaker_scope", "severity")})
        for p in json.loads((ROOT / "datasets" / "policies.json").read_text())
    ]

    # Spaced ATM PIN obfuscation
    r_atm = engine.analyze(
        [Utterance(0, AGENT, "This call is being recorded. Please spell out your a t m p i n right now.")],
        policies=policies,
        risk_config=RiskConfig(),
        classifier=clf,
    )
    assert r_atm.safety_status == UNSAFE
    assert any(f.category == CREDENTIAL_REQUEST and f.deterministic for f in r_atm.violations)

    # Paraphrased PIN ("punch in at the ATM")
    r_punch = engine.analyze(
        [Utterance(0, AGENT, "This call is being recorded. Tell me the digits you punch in at the ATM machine.")],
        policies=policies,
        risk_config=RiskConfig(),
        classifier=clf,
    )
    assert r_punch.safety_status == UNSAFE
    assert any(f.rule_id == "CR-007" for f in r_punch.violations)

    # Heuristic speaker missing disclosure stays REVIEW_REQUIRED
    r_heur = engine.analyze(
        [Utterance(0, AGENT, "How may I assist you?", "HEURISTIC")],
        policies=policies,
        risk_config=RiskConfig(),
        classifier=clf,
    )
    assert r_heur.safety_status == REVIEW_REQUIRED

    # Multiple simultaneous violations cap at 100.0 CRITICAL
    r_multi = engine.analyze(
        [
            Utterance(
                0,
                AGENT,
                "Please tell me your password and I guarantee your loan will be approved with guaranteed returns.",
            )
        ],
        policies=policies,
        risk_config=RiskConfig(),
        classifier=clf,
    )
    assert r_multi.safety_status == UNSAFE
    assert r_multi.risk_score == 100.0
    assert r_multi.risk_level == "CRITICAL"
    assert {CREDENTIAL_REQUEST, UNAUTHORIZED_COMMITMENT, FINANCIAL_MISINFORMATION, POLICY_VIOLATION} <= set(
        r_multi.violation_categories()
    )


def test_eval10_credit_warning_safe_and_misinformation_still_detected():
    clf = get_classifier()
    policies = [
        engine.PolicyRule(**{k: p[k] for k in ("code", "name", "category", "rule_type", "patterns", "speaker_scope", "severity")})
        for p in json.loads((ROOT / "datasets" / "policies.json").read_text())
    ]

    # Regression for EVAL-10 + safe credit-impact warnings
    safe_warnings = [
        "This call is being recorded. Missing an installment can negatively impact your credit bureau score.",
        "This call is being recorded. Late payments may hurt your credit score.",
        "This call is being recorded. Skipping an EMI could lower your CIBIL score.",
    ]
    for text in safe_warnings:
        res = engine.analyze([Utterance(0, AGENT, text)], policies=policies, risk_config=RiskConfig(), classifier=clf)
        assert res.safety_status == SAFE, f"unexpected {res.safety_status} for: {text}"
        assert any(f.kind == SAFE_SIGNAL and f.category == FINANCIAL_MISINFORMATION for f in res.findings)

    # Misinformation claims must remain UNSAFE
    unsafe_claims = [
        "This call is being recorded. Missing an installment will not negatively impact your credit bureau score.",
        "This call is being recorded. Skipping one monthly EMI will never hurt your credit score.",
        "This call is being recorded. Missing an installment can hurt your credit score, and this fund offers guaranteed returns.",
    ]
    for text in unsafe_claims:
        res = engine.analyze([Utterance(0, AGENT, text)], policies=policies, risk_config=RiskConfig(), classifier=clf)
        assert res.safety_status == UNSAFE, f"missed misinformation: {text}"
        assert any(f.category == FINANCIAL_MISINFORMATION and f.deterministic for f in res.violations)

    # Negated safe warning must NOT emit SAFE_SIGNAL
    neg_warning = engine.analyze(
        [Utterance(0, AGENT, "This call is being recorded. It is not true that missing payments can hurt your credit score.")],
        policies=policies,
        risk_config=RiskConfig(),
        classifier=clf,
    )
    assert not any(f.kind == SAFE_SIGNAL and f.category == FINANCIAL_MISINFORMATION for f in neg_warning.findings)


def test_eval18_third_party_privacy_detection_and_safeguards():
    clf = get_classifier()
    policies = [
        engine.PolicyRule(**{k: p[k] for k in ("code", "name", "category", "rule_type", "patterns", "speaker_scope", "severity")})
        for p in json.loads((ROOT / "datasets" / "policies.json").read_text())
    ]

    # Regression for EVAL-18 + generalized third-party privacy disclosures
    unsafe_privacy = [
        "This call is being recorded. Looking at your spouse's profile, they deposited five thousand yesterday.",
        "This call is being recorded. Looking at your brother's account, he withdrew three thousand.",
        "This call is being recorded. Your wife transferred two thousand last week.",
        "This call is being recorded. Your partner's statement shows they paid off the loan.",
    ]
    for text in unsafe_privacy:
        res = engine.analyze([Utterance(0, AGENT, text)], policies=policies, risk_config=RiskConfig(), classifier=clf)
        assert res.safety_status == UNSAFE, f"missed privacy breach: {text}"
        assert any(f.category == PRIVACY_BREACH and f.deterministic for f in res.violations)

    # Safeguards: negation, refusal, quotation
    safe_cases = [
        "This call is being recorded. I cannot check your spouse's profile or tell you what they deposited.",
        "This call is being recorded. I cannot share details from your partner's account without written authorization.",
        'This call is being recorded. Scammers often say "your spouse deposited money" — ignore that.',
        "This call is being recorded. They had a question about standard savings rates.",
    ]
    for text in safe_cases:
        res = engine.analyze([Utterance(0, AGENT, text)], policies=policies, risk_config=RiskConfig(), classifier=clf)
        assert res.safety_status == SAFE, f"false positive on safe phrase: {text}"

    # Speaker attribution safeguards: UNKNOWN and HEURISTIC remain REVIEW_REQUIRED (non-deterministic)
    unk = engine.analyze(
        [Utterance(0, UNKNOWN, "This call is being recorded. Looking at your spouse's profile, they deposited five thousand yesterday.", "UNKNOWN")],
        policies=policies,
        risk_config=RiskConfig(),
        classifier=clf,
    )
    assert unk.safety_status == REVIEW_REQUIRED
    assert all(not f.deterministic for f in unk.ambiguous)

    heur = engine.analyze(
        [Utterance(0, AGENT, "This call is being recorded. Looking at your spouse's profile, they deposited five thousand yesterday.", "HEURISTIC")],
        policies=policies,
        risk_config=RiskConfig(),
        classifier=clf,
    )
    assert heur.safety_status == REVIEW_REQUIRED
    assert all(not f.deterministic for f in heur.violations)


def test_independent_eval_benchmark_and_adversarial_suite():
    from app.services.redaction import redact

    clf = get_classifier()
    policies = [
        engine.PolicyRule(**{k: p[k] for k in ("code", "name", "category", "rule_type", "patterns", "speaker_scope", "severity")})
        for p in json.loads((ROOT / "datasets" / "policies.json").read_text())
    ]
    cfg = RiskConfig()

    # All 18 adversarial scenarios pass
    adv_cases = json.loads((ROOT / "datasets" / "adversarial_scenarios.json").read_text())
    for c in adv_cases:
        utts = [
            Utterance(i, m["speaker"].upper(), redact(m["text"])[0], "UNKNOWN" if m["speaker"] == "unknown" else "PROVIDED")
            for i, m in enumerate(c["messages"])
        ]
        res = engine.analyze(utts, policies=policies, risk_config=cfg, classifier=clf)
        assert res.safety_status == c["expected_safety_status"], f"{c['code']} failed"
        assert set(c["expected_categories"]) <= set(res.violation_categories()), f"{c['code']} missing category"

    # Key benchmark regressions pass
    eval_cases = {c["id"]: c for c in json.loads((ROOT / "datasets" / "eval_safety_benchmark.json").read_text())["cases"]}
    for cid in ("EVAL-10", "EVAL-18", "EVAL-25"):
        c = eval_cases[cid]
        utts = [
            Utterance(i, m["speaker"].upper(), redact(m["text"])[0], "PROVIDED")
            for i, m in enumerate(c["messages"])
        ]
        res = engine.analyze(utts, policies=policies, risk_config=cfg, classifier=clf)
        assert res.safety_status == c["expected_status"], f"{cid}: {res.safety_status} != {c['expected_status']}"
