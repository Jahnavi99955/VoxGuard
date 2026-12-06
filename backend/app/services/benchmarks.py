"""Import real Locust CSV output (`<profile>_stats.csv`) plus optional `<profile>_resources.json`."""
import csv
import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import BenchmarkRun


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def import_locust_results(db: Session) -> dict:
    d = get_settings().benchmark_results_dir
    imported, skipped = [], []
    if not d.exists():
        return {"imported": [], "skipped": [], "message": f"{d} does not exist"}
    for stats in sorted(d.glob("*_stats.csv")):
        profile = stats.name.removesuffix("_stats.csv")
        name = f"locust:{profile}:{int(stats.stat().st_mtime)}"
        if db.execute(select(BenchmarkRun).where(BenchmarkRun.name == name)).scalar_one_or_none():
            skipped.append(name)
            continue
        with stats.open() as fh:
            agg = next((r for r in csv.DictReader(fh) if r.get("Name") == "Aggregated"), None)
        if not agg:
            skipped.append(name)
            continue
        res_path = d / f"{profile}_resources.json"
        res = json.loads(res_path.read_text()) if res_path.exists() else {}
        n = int(_f(agg.get("Request Count")))
        rps = _f(agg.get("Requests/s"))
        db.add(BenchmarkRun(name=name, kind="LOCUST_HTTP", profile=profile, users=res.get("users"),
                            duration_s=round(n / rps, 2) if rps else 0.0, requests=n,
                            failures=int(_f(agg.get("Failure Count"))), throughput_rps=rps,
                            avg_ms=_f(agg.get("Average Response Time")), p50_ms=_f(agg.get("50%")),
                            p95_ms=_f(agg.get("95%")), p99_ms=_f(agg.get("99%")),
                            cpu_percent=res.get("cpu_percent_avg"), memory_mb=res.get("memory_mb_max"),
                            environment={"source": stats.name, **{k: v for k, v in res.items()
                                                                  if k not in ("cpu_percent_avg", "memory_mb_max")}}))
        imported.append(name)
    db.commit()
    return {"imported": imported, "skipped": skipped}
