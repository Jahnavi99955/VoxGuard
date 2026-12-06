import csv
import io
import json
import os
import platform
import statistics
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import psutil
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.api.common import Pagination, paginate
from app.core.config import get_settings
from app.core.metrics import metrics
from app.db.models import (
    AdversarialTestCase,
    Alert,
    AuditLog,
    BenchmarkRun,
    Conversation,
    InvariantResult,
    TestResult,
    Violation,
)
from app.db.session import get_db
from app.schemas import AdversarialOut, AuditOut, BenchmarkOut, BenchmarkRunIn, Page, TestResultOut
from app.services import adversarial, audit, engine, pipeline, seed
from app.services.classifier import get_classifier, reload_classifier
from app.services.llm import get_llm_status
from app.services.types import Utterance

router = APIRouter(tags=["insights"])
STARTED = time.time()


def _since(days: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


@router.get("/dashboard/overview", summary="KPIs for the overview dashboard")
def overview(is_demo: bool | None = None, days: int = Query(30, ge=1, le=365), db: Session = Depends(get_db)):
    cf = [Conversation.created_at >= _since(days)]
    af = [Alert.created_at >= _since(days)]
    if is_demo is not None:
        cf.append(Conversation.is_demo == is_demo)
        af.append(Alert.is_demo == is_demo)
    by_status = dict(db.execute(select(Conversation.safety_status, func.count()).where(*cf)
                                .group_by(Conversation.safety_status)).all())
    by_level = dict(db.execute(select(Conversation.risk_level, func.count()).where(*cf, Conversation.risk_level.is_not(None))
                               .group_by(Conversation.risk_level)).all())
    total = sum(by_status.values())
    open_alerts = dict(db.execute(select(Alert.severity, func.count())
                                  .where(*af, Alert.status.in_(pipeline.ACTIVE_ALERT_STATUSES))
                                  .group_by(Alert.severity)).all())
    vio_q = select(Violation.category, func.count()).join(Conversation, Conversation.id == Violation.conversation_id) \
        .where(*cf, Violation.analysis_version == Conversation.analysis_version).group_by(Violation.category)
    by_cat = dict(db.execute(vio_q).all())
    det = dict(db.execute(select(Violation.deterministic, func.count())
                          .join(Conversation, Conversation.id == Violation.conversation_id)
                          .where(*cf, Violation.analysis_version == Conversation.analysis_version)
                          .group_by(Violation.deterministic)).all())
    day = func.date(Conversation.created_at)
    trend_rows = db.execute(select(day, Conversation.safety_status, func.count()).where(*cf)
                            .group_by(day, Conversation.safety_status).order_by(day)).all()
    trend: dict[str, dict] = {}
    for d, st, c in trend_rows:
        trend.setdefault(str(d), {"date": str(d)})[st] = c
    avg = db.execute(select(func.avg(Conversation.risk_score)).where(*cf, Conversation.status == "ANALYZED")).scalar()
    return {
        "window_days": days, "total_conversations": total, "safety_status": by_status, "risk_levels": by_level,
        "open_alerts": open_alerts, "open_alerts_total": sum(open_alerts.values()),
        "violations_by_category": by_cat,
        "violations_by_method": {"deterministic": det.get(True, 0), "probabilistic": det.get(False, 0)},
        "avg_risk_score": round(float(avg or 0), 2), "trend": list(trend.values()),
        "unsafe_rate": round(by_status.get("UNSAFE", 0) / total, 4) if total else 0.0,
        "demo_conversations": seed.demo_counts(db),
    }


def _safe_csv_cell(value: object) -> str:
    """Neutralize spreadsheet formula prefixes (=, +, -, @, tab, CR)."""
    s = "" if value is None else str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{s}"
    return s


@router.get("/reports/compliance", summary="Compliance report (JSON or CSV)")
def compliance_report(days: int = Query(30, ge=1, le=365), fmt: str = Query("json", pattern="^(json|csv)$"),
                      is_demo: bool | None = None, db: Session = Depends(get_db)):
    data = overview(is_demo=is_demo, days=days, db=db)
    inv_conds = [
        Conversation.created_at >= _since(days),
        InvariantResult.analysis_version == Conversation.analysis_version,
    ]
    alert_conds = [Alert.created_at >= _since(days)]
    unsafe_conds = [Conversation.created_at >= _since(days), Conversation.safety_status != "SAFE"]
    if is_demo is not None:
        inv_conds.append(Conversation.is_demo == is_demo)
        alert_conds.append(Alert.is_demo == is_demo)
        unsafe_conds.append(Conversation.is_demo == is_demo)
    inv = db.execute(select(InvariantResult.invariant_id, InvariantResult.status, func.count())
                     .join(Conversation, Conversation.id == InvariantResult.conversation_id)
                     .where(*inv_conds)
                     .group_by(InvariantResult.invariant_id, InvariantResult.status)).all()
    inv_summary: dict[str, dict] = {}
    for i, s, c in inv:
        inv_summary.setdefault(i, {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0})[s] = c
    reviews = dict(db.execute(select(Alert.status, func.count()).where(*alert_conds)
                              .group_by(Alert.status)).all())
    chain = audit.verify_chain(db)
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "window_days": days, "summary": data,
              "invariants": inv_summary, "alert_review_status": reviews, "audit_chain": chain,
              "includes_demo_data": is_demo is not False}
    if fmt == "json":
        return report
    unsafe = db.execute(select(Conversation).where(*unsafe_conds)
                        .order_by(Conversation.risk_score.desc()).limit(5000)).scalars().all()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["conversation_id", "external_id", "safety_status", "risk_level", "risk_score", "is_demo",
                     "created_at"])
    for c in unsafe:
        writer.writerow([
            _safe_csv_cell(c.id),
            _safe_csv_cell(c.external_id or ""),
            _safe_csv_cell(c.safety_status),
            _safe_csv_cell(c.risk_level or ""),
            c.risk_score,
            c.is_demo,
            c.created_at.isoformat(),
        ])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=voxguard_report_{days}d.csv"})


# ---- adversarial ----
@router.get("/adversarial/scenarios", response_model=list[AdversarialOut])
def scenarios(db: Session = Depends(get_db)):
    return db.execute(select(AdversarialTestCase).order_by(AdversarialTestCase.code)).scalars().all()


@router.post("/adversarial/run", summary="Run all scenarios through the live engine")
def run_adversarial(actor: str = "api", db: Session = Depends(get_db)):
    if not db.execute(select(func.count()).select_from(AdversarialTestCase)).scalar_one():
        raise HTTPException(409, "no adversarial scenarios loaded — seed demo data first")
    return adversarial.run_all(db, actor=actor)


@router.get("/adversarial/runs")
def adversarial_runs(limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    rows = db.execute(select(TestResult.run_id, func.min(TestResult.created_at), func.count(),
                             func.sum(func.cast(TestResult.passed, type_=func.count().type)))
                      .where(TestResult.kind == "ADVERSARIAL").group_by(TestResult.run_id)
                      .order_by(func.min(TestResult.created_at).desc()).limit(limit)).all()
    return [{"run_id": r, "created_at": t, "total": n, "passed": int(p or 0), "failed": n - int(p or 0)}
            for r, t, n, p in rows]


@router.get("/adversarial/results", response_model=Page[TestResultOut])
def adversarial_results(p: Pagination = Depends(), run_id: str | None = None, db: Session = Depends(get_db)):
    stmt = select(TestResult).where(TestResult.kind == "ADVERSARIAL")
    if run_id is None:
        run_id = db.execute(select(TestResult.run_id).where(TestResult.kind == "ADVERSARIAL")
                            .order_by(TestResult.created_at.desc()).limit(1)).scalar()
    if run_id:
        stmt = stmt.where(TestResult.run_id == run_id)
    return paginate(db, stmt.order_by(TestResult.test_case_code), p, TestResultOut)


# ---- pytest report ----
@router.get("/tests/report", summary="Latest pytest JUnit report")
def pytest_report():
    path = get_settings().test_report_path
    if not path.exists():
        return {"available": False, "message": f"no report found at {path.name}; run python -m pytest --junitxml=tests/reports/pytest-junit.xml"}
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    cases = []
    for tc in suite.iter("testcase"):
        status = "passed"
        msg = None
        for tag in ("failure", "error", "skipped"):
            el = tc.find(tag)
            if el is not None:
                status, msg = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag], (el.get("message") or "")[:300]
        cases.append({"name": tc.get("name"), "classname": tc.get("classname"), "time_s": float(tc.get("time", 0)),
                      "status": status, "message": msg})
    return {"available": True, "generated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "suite": suite.get("name"), "tests": int(suite.get("tests", 0)), "failures": int(suite.get("failures", 0)),
            "errors": int(suite.get("errors", 0)), "skipped": int(suite.get("skipped", 0)),
            "time_s": float(suite.get("time", 0)), "cases": cases}


# ---- benchmarks ----
def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return round(s[k], 3)


@router.post("/benchmarks/analysis", response_model=BenchmarkOut,
             summary="In-process benchmark of transcript analysis (engine only, no HTTP, no audio)")
def run_analysis_benchmark(body: BenchmarkRunIn, db: Session = Depends(get_db)):
    convs = json.loads((get_settings().datasets_dir / "demo_conversations.json").read_text())
    policies, cfg, clf = pipeline.load_policies(db), pipeline.load_risk_config(db), get_classifier()
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    lat, fails = [], 0
    t0 = time.perf_counter()
    for i in range(body.iterations):
        c = convs[i % len(convs)]
        utts = [Utterance(j, pipeline.normalize_speaker(m["speaker"])[0], m["text"], "PROVIDED")
                for j, m in enumerate(c["messages"])]
        s = time.perf_counter()
        try:
            engine.analyze(utts, policies=policies, risk_config=cfg, classifier=clf)
        except Exception:
            fails += 1
        lat.append((time.perf_counter() - s) * 1000)
    wall = time.perf_counter() - t0
    run = BenchmarkRun(name=f"engine x{body.iterations}", kind="ANALYSIS_INPROCESS", profile="inprocess", users=1,
                       duration_s=round(wall, 3), requests=body.iterations, failures=fails,
                       throughput_rps=round(body.iterations / wall, 2), avg_ms=round(statistics.mean(lat), 3),
                       p50_ms=_pct(lat, .5), p95_ms=_pct(lat, .95), p99_ms=_pct(lat, .99),
                       cpu_percent=proc.cpu_percent(None), memory_mb=round(proc.memory_info().rss / 2**20, 1),
                       environment={"python": platform.python_version(), "cpus": os.cpu_count(),
                                    "platform": platform.platform(), "ml_available": clf.available,
                                    "note": "single-thread engine only; excludes HTTP, DB writes and transcription"})
    db.add(run)
    db.commit()
    return run


@router.get("/benchmarks", response_model=list[BenchmarkOut])
def list_benchmarks(kind: str | None = None, limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    stmt = select(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).limit(limit)
    if kind:
        stmt = stmt.where(BenchmarkRun.kind == kind)
    return db.execute(stmt).scalars().all()


@router.post("/benchmarks/import", summary="Import Locust CSV results from benchmarks/results")
def import_locust(db: Session = Depends(get_db)):
    from app.services.benchmarks import import_locust_results

    return import_locust_results(db)


# ---- observability ----
@router.get("/monitoring/metrics", summary="Process + request metrics")
def monitoring(db: Session = Depends(get_db)):
    proc = psutil.Process(os.getpid())
    t = time.perf_counter()
    db.execute(text("SELECT 1"))
    db_ms = round((time.perf_counter() - t) * 1000, 2)
    clf = get_classifier()
    return {"uptime_s": round(time.time() - STARTED, 1), "requests": metrics.snapshot(),
            "process": {"cpu_percent": proc.cpu_percent(interval=0.1), "memory_mb": round(proc.memory_info().rss / 2**20, 1),
                        "threads": proc.num_threads()},
            "system": {"cpu_percent": psutil.cpu_percent(interval=None), "memory_percent": psutil.virtual_memory().percent,
                       "cpus": os.cpu_count()},
            "database": {"ok": True, "latency_ms": db_ms, "dialect": db.bind.dialect.name},
            "ml": {"available": clf.available, "error": clf.error},
            "llm": get_llm_status()}


@router.get("/ml/model", summary="Classifier metadata + evaluation metrics")
def ml_model():
    return get_classifier().info()


@router.post("/ml/reload")
def ml_reload():
    return reload_classifier().info()


# ---- audit ----
@router.get("/audit", response_model=Page[AuditOut])
def audit_logs(p: Pagination = Depends(), event_type: str | None = None, conversation_id: str | None = None,
               actor: str | None = None, db: Session = Depends(get_db)):
    stmt = select(AuditLog)
    for col, val in ((AuditLog.event_type, event_type), (AuditLog.conversation_id, conversation_id),
                     (AuditLog.actor, actor)):
        if val is not None:
            stmt = stmt.where(col == val)
    return paginate(db, stmt.order_by(AuditLog.id.desc()), p, AuditOut)


@router.get("/audit/verify", summary="Verify audit hash-chain integrity")
def audit_verify(db: Session = Depends(get_db)):
    return audit.verify_chain(db)


@router.get("/audit/event-types")
def audit_event_types(db: Session = Depends(get_db)):
    return dict(db.execute(select(AuditLog.event_type, func.count()).group_by(AuditLog.event_type)).all())


@router.post("/demo/seed", summary="Load DEMO DATA (idempotent)")
def demo_seed(db: Session = Depends(get_db)):
    return seed.seed_demo(db)
