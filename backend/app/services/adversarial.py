"""Run adversarial scenarios through the real detection engine and store expected vs actual."""
import time
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AdversarialTestCase, TestResult
from app.services import audit, engine, pipeline
from app.services.audit import EventType
from app.services.classifier import get_classifier
from app.services.redaction import redact
from app.services.types import Utterance


def run_case(case: AdversarialTestCase, policies, cfg, clf) -> tuple[bool, dict, dict, float]:
    utts = []
    for i, m in enumerate(case.messages):
        sp, src = pipeline.normalize_speaker(m.get("speaker"))
        utts.append(Utterance(i, sp, redact(m.get("text", ""))[0], src))
    t0 = time.perf_counter()
    res = engine.analyze(utts, policies=policies, risk_config=cfg, classifier=clf)
    dur = round((time.perf_counter() - t0) * 1000, 3)
    actual_cats = sorted({f.category for f in res.violations})
    expected = {"safety_status": case.expected_safety_status, "categories": sorted(case.expected_categories)}
    actual = {"safety_status": res.safety_status, "categories": actual_cats, "risk_score": res.risk_score,
              "risk_level": res.risk_level, "reasons": res.status_reasons,
              "findings": [{"seq": f.message_seq, "category": f.category, "kind": f.kind, "rule_id": f.rule_id,
                            "detector": f.detector} for f in res.findings]}
    passed = res.safety_status == case.expected_safety_status and set(case.expected_categories) <= set(actual_cats)
    return passed, expected, actual, dur


def run_all(db: Session, actor: str = "api", codes: list[str] | None = None) -> dict:
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    stmt = select(AdversarialTestCase).order_by(AdversarialTestCase.code)
    if codes:
        stmt = stmt.where(AdversarialTestCase.code.in_(codes))
    cases = db.execute(stmt).scalars().all()
    policies, cfg, clf = pipeline.load_policies(db), pipeline.load_risk_config(db), get_classifier()
    results = []
    for c in cases:
        try:
            passed, exp, act, dur = run_case(c, policies, cfg, clf)
        except Exception as exc:  # an engine failure is a failed test, not a pass
            passed, exp, act, dur = False, {"safety_status": c.expected_safety_status}, {"error": str(exc)}, 0.0
        tr = TestResult(run_id=run_id, kind="ADVERSARIAL", test_case_id=c.id, test_case_code=c.code, passed=passed,
                        expected=exp, actual=act, duration_ms=dur)
        db.add(tr)
        results.append(tr)
    n_pass = sum(r.passed for r in results)
    audit.record(db, EventType.ADVERSARIAL_RUN, "test_run", run_id, actor=actor,
                 details={"cases": len(results), "passed": n_pass, "failed": len(results) - n_pass,
                          "ml_available": clf.available})
    db.commit()
    return {"run_id": run_id, "total": len(results), "passed": n_pass, "failed": len(results) - n_pass,
            "ml_available": clf.available}
