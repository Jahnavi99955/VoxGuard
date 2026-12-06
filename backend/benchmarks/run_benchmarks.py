"""Comprehensive, reproducible performance, load, stress, spike, and component benchmark suite for VoxGuard.

Safety & isolation:
- Spawns an isolated uvicorn server backed by a temporary SQLite database and temporary audio/log dirs.
- Never modifies backend/data/voxguard.db or backend/data/audio/.
- Uses synthetic transcripts derived from datasets/demo_conversations.json and synthesized test speech WAVs.
- Keeps external Gemini API calls out of load/stress/spike runs (VOXGUARD_LLM_ENABLED=false).
- Bounds concurrency and stops safely if error rate, P95 latency, or free RAM thresholds are exceeded.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import math
import os
import platform
import shutil
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import psutil

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(sorted_vals[lo], 3)
    frac = k - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 3)


def summarize_latencies(
    latencies_ms: list[float],
    duration_s: float,
    ok: int,
    fail: int,
    timeouts: int = 0,
) -> dict:
    total = ok + fail
    s = sorted(latencies_ms)
    return {
        "requests_total": total,
        "requests_ok": ok,
        "requests_failed": fail,
        "success_rate_pct": round((ok / total) * 100.0, 3) if total else 0.0,
        "error_rate_pct": round((fail / total) * 100.0, 3) if total else 0.0,
        "timeouts": timeouts,
        "timeout_rate_pct": round((timeouts / total) * 100.0, 3) if total else 0.0,
        "duration_s": round(duration_s, 3),
        "throughput_rps": round(total / duration_s, 2) if duration_s > 0 else 0.0,
        "successful_rps": round(ok / duration_s, 2) if duration_s > 0 else 0.0,
        "latency_ms": {
            "min": round(s[0], 3) if s else 0.0,
            "avg": round(statistics.mean(s), 3) if s else 0.0,
            "median": _percentile(s, 50.0),
            "p90": _percentile(s, 90.0),
            "p95": _percentile(s, 95.0),
            "p99": _percentile(s, 99.0),
            "max": round(s[-1], 3) if s else 0.0,
        },
    }


def collect_environment() -> dict:
    vm = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_at_start_gb": round(vm.available / (1024**3), 2),
        "single_machine_disclaimer": (
            "Measured locally on a single machine with SQLite WAL and single uvicorn worker; "
            "results do not represent multi-node production capacity."
        ),
    }


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _synthesize_test_wav(dst_path: Path, unique_tag: str = "") -> bytes:
    """Create a synthetic non-customer speech WAV (fallback to multi-tone modulated WAV)."""
    phrase = (
        f"Hello, this call is recorded for quality assurance. "
        f"Your savings rate is listed online and cannot be guaranteed. Reference {unique_tag}."
    )
    if platform.system() == "Windows":
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{dst_path.as_posix()}'); "
            f"$s.Speak('{phrase}'); "
            "$s.Dispose()"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 1000:
                return dst_path.read_bytes()
        except Exception:
            pass

    sr = 16000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False)
    envelope = np.where(((t > 0.2) & (t < 1.0)) | ((t > 1.3) & (t < 2.2)), 0.35, 0.0)
    carrier = np.sin(2.0 * np.pi * np.where(t < 1.15, 220.0, 330.0) * t)
    pcm = (np.clip(envelope * carrier, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    data = buf.getvalue()
    dst_path.write_bytes(data)
    return data


def _db_stats(db_path: Path, server_proc: psutil.Process | None) -> dict:
    total_bytes = 0
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            total_bytes += p.stat().st_size
    db_file_handles = 0
    if server_proc is not None and server_proc.is_running():
        try:
            db_file_handles = sum(
                1 for f in server_proc.open_files() if db_path.name in Path(f.path).name
            )
        except Exception:
            db_file_handles = 0
    return {
        "db_size_bytes": total_bytes,
        "db_size_mb": round(total_bytes / (1024**2), 3),
        "open_db_file_handles": db_file_handles,
    }


def _check_sqlite_integrity(db_path: Path) -> str:
    conn = sqlite3.connect(str(db_path), timeout=15)
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return str(row[0]) if row else "unknown"
    finally:
        conn.close()


class ResourceSampler:
    def __init__(self, server_pid: int, db_path: Path, interval_s: float = 0.25):
        self.root_proc = psutil.Process(server_pid)
        self.db_path = db_path
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tracked: dict[int, psutil.Process] = {}
        self.proc_cpu: list[float] = []
        self.proc_rss_mb: list[float] = []
        self.sys_cpu: list[float] = []
        self.sys_avail_mb: list[float] = []
        self.db_sizes_mb: list[float] = []
        self.db_handles: list[int] = []

    def _tree(self) -> list[psutil.Process]:
        procs = [self.root_proc]
        try:
            procs.extend(self.root_proc.children(recursive=True))
        except psutil.Error:
            pass
        active: list[psutil.Process] = []
        for p in procs:
            cached = self._tracked.get(p.pid)
            if cached is None:
                try:
                    p.cpu_percent(None)
                except psutil.Error:
                    pass
                self._tracked[p.pid] = p
                cached = p
            active.append(cached)
        return active

    def start(self) -> None:
        self._tree()
        psutil.cpu_percent(None)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        tick = 0
        while not self._stop.is_set():
            try:
                tree = self._tree()
                cpu_sum = 0.0
                rss_sum = 0.0
                handles = self.db_handles[-1] if self.db_handles else 0
                check_handles = (tick % 4 == 0)
                if check_handles:
                    handles = 0
                for p in tree:
                    try:
                        if p.is_running():
                            cpu_sum += float(p.cpu_percent(None))
                            rss_sum += p.memory_info().rss / (1024**2)
                            if check_handles:
                                handles += sum(
                                    1 for f in p.open_files() if self.db_path.name in Path(f.path).name
                                )
                    except psutil.Error:
                        pass
                tick += 1
                self.proc_cpu.append(cpu_sum)
                self.proc_rss_mb.append(rss_sum)
                self.sys_cpu.append(float(psutil.cpu_percent(None)))
                self.sys_avail_mb.append(psutil.virtual_memory().available / (1024**2))
                ds = _db_stats(self.db_path, None)
                self.db_sizes_mb.append(ds["db_size_mb"])
                self.db_handles.append(handles)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "samples": len(self.proc_rss_mb),
            "process_cpu_percent_avg": round(statistics.mean(self.proc_cpu), 2) if self.proc_cpu else 0.0,
            "process_cpu_percent_peak": round(max(self.proc_cpu), 2) if self.proc_cpu else 0.0,
            "process_memory_mb_avg": round(statistics.mean(self.proc_rss_mb), 2) if self.proc_rss_mb else 0.0,
            "process_memory_mb_peak": round(max(self.proc_rss_mb), 2) if self.proc_rss_mb else 0.0,
            "system_cpu_percent_avg": round(statistics.mean(self.sys_cpu), 2) if self.sys_cpu else 0.0,
            "system_cpu_percent_peak": round(max(self.sys_cpu), 2) if self.sys_cpu else 0.0,
            "system_available_ram_mb_min": round(min(self.sys_avail_mb), 1) if self.sys_avail_mb else 0.0,
            "db_size_mb_end": self.db_sizes_mb[-1] if self.db_sizes_mb else 0.0,
            "open_db_file_handles_peak": max(self.db_handles) if self.db_handles else 0,
        }


class IsolatedServer:
    def __init__(self, cfg: dict, work_dir: Path):
        self.cfg = cfg
        self.work_dir = work_dir
        self.db_path = work_dir / "bench.db"
        self.storage_dir = work_dir / "audio"
        self.log_dir = work_dir / "logs"
        self.host = cfg["server"]["host"]
        self.port = _find_free_port(self.host)
        self.base_url = f"http://{self.host}:{self.port}"
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> IsolatedServer:
        env = os.environ.copy()
        env.update({
            "VOXGUARD_DATABASE_URL": f"sqlite:///{self.db_path.as_posix()}",
            "VOXGUARD_STORAGE_DIR": str(self.storage_dir),
            "VOXGUARD_LOG_DIR": str(self.log_dir),
            "VOXGUARD_MODEL_CACHE_DIR": str(BACKEND_DIR / "data" / "models"),
            "VOXGUARD_DIARIZATION_DIR": str(BACKEND_DIR / "data" / "models" / "diarization"),
            "VOXGUARD_RATE_LIMIT_PER_MINUTE": str(self.cfg["server"]["rate_limit_per_minute"]),
            "VOXGUARD_SEED_DEMO_DATA": "true" if self.cfg["server"]["seed_demo_data"] else "false",
            "VOXGUARD_LLM_ENABLED": "false",
            "VOXGUARD_LLM_REQUIRED": "false",
            "VOXGUARD_LLM_API_KEY": "",
            "VOXGUARD_LOG_LEVEL": "WARNING",
        })
        self.stderr_path = self.work_dir / "uvicorn_stderr.log"
        self._stderr_fh = self.stderr_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--workers",
                str(self.cfg["server"]["workers"]),
                "--log-level",
                "warning",
            ],
            cwd=str(BACKEND_DIR),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_fh,
        )
        deadline = time.perf_counter() + self.cfg["server"]["startup_timeout_s"]
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                self._stderr_fh.flush()
                err = self.stderr_path.read_text(errors="ignore")
                raise RuntimeError(f"Isolated benchmark server exited prematurely: {err[:500]}")
            try:
                with httpx.Client(trust_env=False, timeout=1.0) as hc:
                    r = hc.get(f"{self.base_url}/health/ready")
                if r.status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self._stderr_fh.flush()
        err = self.stderr_path.read_text(errors="ignore")
        raise TimeoutError(f"Timed out waiting for isolated benchmark server readiness. stderr={err[:500]}")

    def __exit__(self, *_args) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if hasattr(self, "_stderr_fh") and self._stderr_fh:
            self._stderr_fh.close()


@dataclass
class PhaseRecord:
    latencies: list[float] = field(default_factory=list)
    ok: int = 0
    fail: int = 0
    timeouts: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    status_distribution: dict[str, int] = field(default_factory=dict)
    timestamps_offset_s: list[float] = field(default_factory=list)
    by_endpoint: dict[str, dict] = field(default_factory=dict)
    audio_ids: list[str] = field(default_factory=list)


async def _run_http_phase(
    base_url: str,
    concurrency: int,
    duration_s: float,
    timeout_s: float,
    sampler: ResourceSampler,
    mode: str,
    demo_convs: list[dict],
    seed_conv_ids: list[str],
    base_wav: bytes,
    dup_wav_state: dict,
    max_unique_audio: int,
) -> dict:
    rec = PhaseRecord()
    lock = asyncio.Lock()
    limits = httpx.Limits(
        max_connections=max(40, concurrency * 2),
        max_keepalive_connections=max(20, concurrency),
    )
    t_start = time.perf_counter()
    stop_at = t_start + duration_s
    counter = {"n": 0, "unique_audio": 0}

    sampler.start()
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout_s, limits=limits, trust_env=False) as client:

        async def worker(_wid: int) -> None:
            while time.perf_counter() < stop_at:
                async with lock:
                    idx = counter["n"]
                    counter["n"] += 1

                if mode == "load":
                    slot = idx % 5
                else:
                    slot = idx % 8

                ep_name = ""
                t0 = time.perf_counter()
                status_ok = False
                err_key = None
                status_bucket = "UNKNOWN"
                is_timeout = False
                new_conv_id = None

                try:
                    if mode == "load":
                        if slot == 0:
                            ep_name = "GET /health"
                            r = await client.get("/health")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 1:
                            ep_name = "GET /api/v1/dashboard/overview"
                            r = await client.get("/api/v1/dashboard/overview?days=30")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 2:
                            ep_name = "GET /api/v1/conversations"
                            r = await client.get("/api/v1/conversations?page=1&page_size=25")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 3:
                            ep_name = "GET /api/v1/alerts"
                            r = await client.get("/api/v1/alerts?page=1&page_size=25")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        else:
                            ep_name = "POST /api/v1/analyze/preview"
                            tpl = demo_convs[idx % len(demo_convs)]
                            r = await client.post("/api/v1/analyze/preview", json={"messages": tpl["messages"]})
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                    else:
                        if slot == 0:
                            ep_name = "GET /health"
                            r = await client.get("/health")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 1:
                            ep_name = "GET /api/v1/dashboard/overview"
                            r = await client.get("/api/v1/dashboard/overview?days=30")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 2:
                            ep_name = "GET /api/v1/conversations"
                            r = await client.get("/api/v1/conversations?page=1&page_size=25")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 3:
                            ep_name = "GET /api/v1/alerts"
                            r = await client.get("/api/v1/alerts?page=1&page_size=25")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 4:
                            ep_name = "POST /api/v1/analyze/preview"
                            tpl = demo_convs[idx % len(demo_convs)]
                            r = await client.post("/api/v1/analyze/preview", json={"messages": tpl["messages"]})
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        elif slot == 5:
                            ep_name = "POST /api/v1/conversations"
                            tpl = demo_convs[idx % len(demo_convs)]
                            payload = {
                                "external_id": f"bench-{mode}-{uuid.uuid4().hex[:12]}",
                                "channel": tpl.get("channel", "voice"),
                                "agent_id": tpl.get("agent_id", "bench-agent"),
                                "messages": tpl["messages"],
                                "analyze": True,
                            }
                            r = await client.post("/api/v1/conversations", json=payload)
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 201
                            if status_ok:
                                new_conv_id = r.json()["conversation"]["id"]
                        elif slot == 6:
                            ep_name = "POST /api/v1/conversations/{id}/analyze"
                            cid = seed_conv_ids[idx % len(seed_conv_ids)]
                            r = await client.post(f"/api/v1/conversations/{cid}/analyze?actor=bench")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200
                        else:
                            ep_name = "GET /api/v1/invariants"
                            r = await client.get("/api/v1/invariants")
                            status_bucket = str(r.status_code)
                            status_ok = r.status_code == 200

                    if not status_ok and err_key is None:
                        err_key = f"HTTP_{status_bucket}"
                except httpx.TimeoutException as exc:
                    is_timeout = True
                    status_bucket = "TIMEOUT"
                    err_key = type(exc).__name__
                except Exception as exc:
                    status_bucket = type(exc).__name__
                    err_key = type(exc).__name__

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                offset_s = time.perf_counter() - t_start

                async with lock:
                    rec.latencies.append(elapsed_ms)
                    rec.timestamps_offset_s.append(offset_s)
                    rec.status_distribution[status_bucket] = rec.status_distribution.get(status_bucket, 0) + 1
                    if is_timeout:
                        rec.timeouts += 1
                    if status_ok:
                        rec.ok += 1
                    else:
                        rec.fail += 1
                        rec.errors[err_key or "UNKNOWN_ERROR"] = rec.errors.get(err_key or "UNKNOWN_ERROR", 0) + 1
                    if new_conv_id and len(seed_conv_ids) < 200:
                        seed_conv_ids.append(new_conv_id)
                    ep = rec.by_endpoint.setdefault(
                        ep_name, {"latencies": [], "ok": 0, "fail": 0, "timeouts": 0}
                    )
                    ep["latencies"].append(elapsed_ms)
                    if is_timeout:
                        ep["timeouts"] += 1
                    if status_ok:
                        ep["ok"] += 1
                    else:
                        ep["fail"] += 1

        await asyncio.gather(*(worker(w) for w in range(concurrency)))

    wall_s = time.perf_counter() - t_start
    resources = sampler.stop()

    endpoint_summary = {}
    for ep_name, ep_data in sorted(rec.by_endpoint.items()):
        endpoint_summary[ep_name] = summarize_latencies(
            ep_data["latencies"], wall_s, ep_data["ok"], ep_data["fail"], ep_data["timeouts"]
        )

    buckets: dict[int, list[float]] = {}
    for off, lat in zip(rec.timestamps_offset_s, rec.latencies):
        b = int(off / 0.5)
        buckets.setdefault(b, []).append(lat)
    timeline = [
        {
            "window_s": f"{b * 0.5:.1f}-{(b + 1) * 0.5:.1f}",
            "count": len(vals),
            "avg_ms": round(statistics.mean(vals), 2),
            "p95_ms": _percentile(sorted(vals), 95.0),
        }
        for b, vals in sorted(buckets.items())
    ]

    summary = summarize_latencies(rec.latencies, wall_s, rec.ok, rec.fail, rec.timeouts)
    summary["concurrency"] = concurrency
    summary["status_distribution"] = rec.status_distribution
    summary["errors"] = rec.errors
    summary["resources"] = resources
    summary["by_endpoint"] = endpoint_summary
    summary["timeline_500ms"] = timeline
    summary["audio_ids"] = rec.audio_ids
    return summary


async def _wait_for_audio_tasks(base_url: str, audio_ids: list[str], timeout_s: float = 30.0) -> dict:
    if not audio_ids:
        return {"tracked": 0, "settled": 0, "statuses": {}, "all_settled": True}
    deadline = time.perf_counter() + timeout_s
    statuses: dict[str, str] = {}
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0, trust_env=False) as client:
        while time.perf_counter() < deadline:
            pending = 0
            for aid in audio_ids:
                r = await client.get(f"/api/v1/audio/{aid}")
                if r.status_code == 200:
                    st = r.json().get("status", "UNKNOWN")
                    statuses[aid] = st
                    if st in ("UPLOADED", "PROCESSING"):
                        pending += 1
            if pending == 0:
                break
            await asyncio.sleep(0.4)
    counts: dict[str, int] = {}
    for st in statuses.values():
        counts[st] = counts.get(st, 0) + 1
    settled = sum(1 for st in statuses.values() if st not in ("UPLOADED", "PROCESSING"))
    return {
        "tracked": len(audio_ids),
        "settled": settled,
        "statuses": counts,
        "all_settled": settled == len(audio_ids),
    }


def run_component_benchmarks(cfg: dict, work_dir: Path) -> dict:
    from sqlalchemy import select

    from app.core.config import get_settings
    from app.db.models import Alert, Base, Conversation
    from app.db.session import _make_engine
    from app.services import diarization, engine, invariants, pipeline, risk, rules, seed, transcription
    from app.services.classifier import UtteranceClassifier
    from app.services.risk import RiskConfig
    from app.services.types import Utterance
    from sqlalchemy.orm import sessionmaker

    # Isolate local component benchmarks from any local .env LLM configuration
    os.environ["VOXGUARD_LLM_ENABLED"] = "false"
    os.environ["VOXGUARD_LLM_REQUIRED"] = "false"
    os.environ["VOXGUARD_LLM_API_KEY"] = ""
    get_settings.cache_clear()

    comp_cfg = cfg["component_benchmarks"]
    warmup = int(comp_cfg.get("engine_warmup", 10))
    iters = int(comp_cfg["engine_iterations"])
    db_iters = int(comp_cfg.get("db_iterations", 100))
    pipe_iters = int(comp_cfg.get("pipeline_iterations", 50))

    convs = json.loads((REPO_ROOT / "datasets" / "demo_conversations.json").read_text())
    policies_raw = json.loads((REPO_ROOT / "datasets" / "policies.json").read_text())
    policies = [
        engine.PolicyRule(
            code=p["code"],
            name=p["name"],
            category=p["category"],
            rule_type=p["rule_type"],
            patterns=p["patterns"],
            speaker_scope=p["speaker_scope"],
            severity=p["severity"],
        )
        for p in policies_raw
        if p.get("enabled", True)
    ]
    risk_cfg = RiskConfig()

    utts_sets = [
        [
            Utterance(j, pipeline.normalize_speaker(m["speaker"])[0], m["text"], "PROVIDED")
            for j, m in enumerate(c["messages"])
        ]
        for c in convs
    ]
    all_texts = [u.text for utts in utts_sets for u in utts]

    # 1. Deterministic rules (with warm-up)
    for i in range(warmup):
        utts = utts_sets[i % len(utts_sets)]
        for u in utts:
            rules.analyze_utterance(u)
        rules.analyze_volunteered_credentials(utts)

    rule_lats: list[float] = []
    t_all = time.perf_counter()
    for i in range(iters):
        utts = utts_sets[i % len(utts_sets)]
        t0 = time.perf_counter()
        f = []
        for u in utts:
            f.extend(rules.analyze_utterance(u))
        f.extend(rules.analyze_volunteered_credentials(utts))
        rule_lats.append((time.perf_counter() - t0) * 1000.0)
    det_res = summarize_latencies(rule_lats, time.perf_counter() - t_all, iters, 0)
    det_res["category"] = "cpu_local"

    # 2. ML classifier inference (warm load isolated + warm-up)
    t_ml_load0 = time.perf_counter()
    clf = UtteranceClassifier(get_settings().ml_model_path)
    ml_load_ms = (time.perf_counter() - t_ml_load0) * 1000.0
    for i in range(warmup):
        clf.predict_many([u.text for u in utts_sets[i % len(utts_sets)]])

    ml_lats: list[float] = []
    t_ml_all = time.perf_counter()
    for i in range(iters):
        batch = [u.text for u in utts_sets[i % len(utts_sets)]]
        t0 = time.perf_counter()
        clf.predict_many(batch)
        ml_lats.append((time.perf_counter() - t0) * 1000.0)
    ml_res = summarize_latencies(ml_lats, time.perf_counter() - t_ml_all, iters, 0)
    ml_res["model_load_ms"] = round(ml_load_ms, 2)
    ml_res["available"] = clf.available
    ml_res["utterance_vocab_sample"] = len(all_texts)
    ml_res["category"] = "cpu_local"

    # 3. Hybrid detection engine (rules + policies + ML, LLM disabled)
    for i in range(warmup):
        engine.analyze(utts_sets[i % len(utts_sets)], policies=policies, risk_config=risk_cfg, classifier=clf, evaluator=None)

    hyb_lats: list[float] = []
    precomputed_results = []
    t_hyb_all = time.perf_counter()
    for i in range(iters):
        utts = utts_sets[i % len(utts_sets)]
        t0 = time.perf_counter()
        res = engine.analyze(utts, policies=policies, risk_config=risk_cfg, classifier=clf, evaluator=None)
        hyb_lats.append((time.perf_counter() - t0) * 1000.0)
        if len(precomputed_results) < len(utts_sets):
            precomputed_results.append(res)
    hyb_res = summarize_latencies(hyb_lats, time.perf_counter() - t_hyb_all, iters, 0)
    hyb_res["category"] = "cpu_local"

    # 4. Risk scoring (isolated)
    for i in range(warmup):
        r0 = precomputed_results[i % len(precomputed_results)]
        risk.score(r0.violations, r0.ambiguous, risk_cfg)

    risk_lats: list[float] = []
    t_risk_all = time.perf_counter()
    for i in range(iters):
        r0 = precomputed_results[i % len(precomputed_results)]
        t0 = time.perf_counter()
        risk.score(r0.violations, r0.ambiguous, risk_cfg)
        risk_lats.append((time.perf_counter() - t0) * 1000.0)
    risk_res = summarize_latencies(risk_lats, time.perf_counter() - t_risk_all, iters, 0)
    risk_res["category"] = "cpu_local"

    # 5. Invariant verification (content invariants isolated)
    for i in range(warmup):
        invariants.verify_content(precomputed_results[i % len(precomputed_results)])

    inv_lats: list[float] = []
    t_inv_all = time.perf_counter()
    for i in range(iters):
        r0 = precomputed_results[i % len(precomputed_results)]
        t0 = time.perf_counter()
        invariants.verify_content(r0)
        inv_lats.append((time.perf_counter() - t0) * 1000.0)
    inv_res = summarize_latencies(inv_lats, time.perf_counter() - t_inv_all, iters, 0)
    inv_res["category"] = "cpu_local"

    # 6 & 7. Isolated SQLite WAL DB read/write + Complete conversation analysis pipeline
    comp_db_path = work_dir / "comp_bench.db"
    comp_engine = _make_engine(f"sqlite:///{comp_db_path.as_posix()}")
    Base.metadata.create_all(bind=comp_engine)
    CompSession = sessionmaker(bind=comp_engine, autoflush=False, expire_on_commit=False)

    db_session = CompSession()
    try:
        seed.bootstrap(db_session)
        seed.seed_demo(db_session)

        # Warmup pipeline
        for w in range(min(3, warmup)):
            tpl = convs[w % len(convs)]
            pipeline.submit_transcript(
                db_session,
                tpl["messages"],
                external_id=f"comp-warm-{w}-{uuid.uuid4().hex[:8]}",
                actor="bench",
                analyze=True,
            )

        # Complete conversation analysis pipeline
        pipe_lats: list[float] = []
        t_pipe_all = time.perf_counter()
        for i in range(pipe_iters):
            tpl = convs[i % len(convs)]
            ext = f"comp-pipe-{i}-{uuid.uuid4().hex[:8]}"
            t0 = time.perf_counter()
            pipeline.submit_transcript(db_session, tpl["messages"], external_id=ext, actor="bench", analyze=True)
            pipe_lats.append((time.perf_counter() - t0) * 1000.0)
        pipe_res = summarize_latencies(pipe_lats, time.perf_counter() - t_pipe_all, pipe_iters, 0)
        pipe_res["category"] = "cpu_db_local"

        # DB read/write operations (query conversations + alerts + submit unanalyzed write)
        for _ in range(min(5, warmup)):
            db_session.execute(select(Conversation).order_by(Conversation.created_at.desc()).limit(25)).scalars().all()

        db_lats: list[float] = []
        t_db_all = time.perf_counter()
        for i in range(db_iters):
            tpl = convs[i % len(convs)]
            ext = f"comp-db-{i}-{uuid.uuid4().hex[:8]}"
            t0 = time.perf_counter()
            pipeline.submit_transcript(db_session, tpl["messages"], external_id=ext, actor="bench", analyze=False)
            _ = db_session.execute(select(Conversation).order_by(Conversation.created_at.desc()).limit(25)).scalars().all()
            _ = db_session.execute(select(Alert).order_by(Alert.created_at.desc()).limit(25)).scalars().all()
            db_lats.append((time.perf_counter() - t0) * 1000.0)
        db_res = summarize_latencies(db_lats, time.perf_counter() - t_db_all, db_iters, 0)
        db_res["category"] = "db_local"
        db_res["db_integrity"] = _check_sqlite_integrity(comp_db_path)
    finally:
        db_session.close()
        comp_engine.dispose()

    # 8. Audio transcription (synthetic WAV, FFmpeg preprocess + Whisper tiny warm vs cold)
    wav_path = work_dir / "comp_speech.wav"
    _synthesize_test_wav(wav_path, "comp")
    t_pre0 = time.perf_counter()
    processed_wav, duration_s = transcription.preprocess(wav_path)
    preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

    warmup_runs = int(comp_cfg["audio_warmup_runs"])
    measured_runs = int(comp_cfg["audio_measured_runs"])

    t_cold0 = time.perf_counter()
    cold_trn = transcription.transcribe(processed_wav)
    whisper_cold_ms = (time.perf_counter() - t_cold0) * 1000.0
    for _ in range(max(0, warmup_runs - 1)):
        transcription.transcribe(processed_wav)

    trn_lats: list[float] = []
    t_trn_all = time.perf_counter()
    for _ in range(measured_runs):
        t0 = time.perf_counter()
        transcription.transcribe(processed_wav)
        trn_lats.append((time.perf_counter() - t0) * 1000.0)
    trn_res = summarize_latencies(trn_lats, time.perf_counter() - t_trn_all, measured_runs, 0)
    trn_res["clip_duration_s"] = round(duration_s or 0.0, 3)
    trn_res["ffmpeg_preprocess_ms"] = round(preprocess_ms, 2)
    trn_res["cold_start_with_model_load_ms"] = round(whisper_cold_ms, 2)
    trn_res["segments_detected"] = len(cold_trn.segments)
    trn_res["model"] = get_settings().whisper_model
    trn_res["category"] = "audio_cpu_local"

    # 9. Speaker diarization (sherpa-onnx warm vs cold + alignment)
    t_dcold0 = time.perf_counter()
    cold_diar = diarization.diarize(processed_wav)
    diar_cold_ms = (time.perf_counter() - t_dcold0) * 1000.0

    diar_lats: list[float] = []
    t_diar_all = time.perf_counter()
    for _ in range(measured_runs):
        t0 = time.perf_counter()
        dr = diarization.diarize(processed_wav)
        diarization.align_segments(cold_trn.segments, dr)
        diar_lats.append((time.perf_counter() - t0) * 1000.0)
    diar_res = summarize_latencies(diar_lats, time.perf_counter() - t_diar_all, measured_runs, 0)
    diar_res["cold_start_with_model_load_ms"] = round(diar_cold_ms, 2)
    diar_res["backend"] = cold_diar.backend
    diar_res["diarization_status"] = cold_diar.status
    diar_res["speakers_detected"] = cold_diar.num_speakers
    diar_res["category"] = "audio_cpu_local"

    if processed_wav.name.endswith(".16k.wav"):
        processed_wav.unlink(missing_ok=True)

    return {
        "deterministic_rules": det_res,
        "ml_classification": ml_res,
        "risk_scoring": risk_res,
        "invariant_verification": inv_res,
        "hybrid_engine": hyb_res,
        "db_read_write": db_res,
        "complete_pipeline": pipe_res,
        "audio_transcription": trn_res,
        "speaker_diarization": diar_res,
    }


async def run_http_suites(cfg: dict, server: IsolatedServer, work_dir: Path, suite: str) -> dict:
    demo_convs = json.loads((REPO_ROOT / "datasets" / "demo_conversations.json").read_text())
    wav_cache = work_dir / "http_base.wav"
    base_wav = _synthesize_test_wav(wav_cache, "base")

    def make_unique_wav(tag: str) -> bytes:
        p = work_dir / f"http_{tag}.wav"
        return _synthesize_test_wav(p, tag)

    dup_wav_state = {"make_unique": make_unique_wav}

    async with httpx.AsyncClient(base_url=server.base_url, timeout=10.0, trust_env=False) as client:
        r = await client.get("/api/v1/conversations?page=1&page_size=25")
        r.raise_for_status()
        seed_conv_ids = [item["id"] for item in r.json().get("items", [])]
        if not seed_conv_ids:
            sub = await client.post(
                "/api/v1/conversations",
                json={"external_id": "bench-seed-1", "messages": demo_convs[0]["messages"], "analyze": True},
            )
            seed_conv_ids = [sub.json()["conversation"]["id"]]

    results: dict = {}

    if suite in ("all", "load"):
        stages = []
        for c in cfg["load_test"]["concurrency_levels"]:
            print(f"  [load] running concurrency={c}...")
            sampler = ResourceSampler(server.proc.pid, server.db_path)
            st = await _run_http_phase(
                server.base_url,
                concurrency=int(c),
                duration_s=float(cfg["load_test"]["duration_s_per_stage"]),
                timeout_s=float(cfg["load_test"]["request_timeout_s"]),
                sampler=sampler,
                mode="load",
                demo_convs=demo_convs,
                seed_conv_ids=seed_conv_ids,
                base_wav=base_wav,
                dup_wav_state=dup_wav_state,
                max_unique_audio=int(cfg["load_test"].get("max_unique_audio_uploads_per_stage", 0)),
            )
            st.pop("audio_ids", None)
            print(f"  [load] c={c} -> req={st['requests_total']} err={st['error_rate_pct']}% rps={st['throughput_rps']} p95={st['latency_ms']['p95']}ms")
            stages.append(st)
        await asyncio.sleep(0.5)
        try:
            async with httpx.AsyncClient(base_url=server.base_url, trust_env=False, timeout=15.0) as hc:
                db_health = (await hc.get("/api/v1/monitoring/metrics")).json().get("database", {})
        except Exception as exc:
            db_health = {"ok": False, "error": str(exc)}
        results["load_test"] = {
            "stages": stages,
            "db_integrity": _check_sqlite_integrity(server.db_path),
            "db_health_after": db_health,
            "db_files_after": _db_stats(server.db_path, psutil.Process(server.proc.pid)),
        }

    if suite in ("all", "stress"):
        scfg = cfg["stress_test"]
        thresh = scfg["stop_thresholds"]
        stages = []
        stop_reason = "completed all configured concurrency steps cleanly"
        for c in scfg["concurrency_levels"]:
            print(f"  [stress] running concurrency={c}...")
            sampler = ResourceSampler(server.proc.pid, server.db_path)
            st = await _run_http_phase(
                server.base_url,
                concurrency=int(c),
                duration_s=float(scfg["duration_s_per_stage"]),
                timeout_s=float(scfg["request_timeout_s"]),
                sampler=sampler,
                mode="stress",
                demo_convs=demo_convs,
                seed_conv_ids=seed_conv_ids,
                base_wav=base_wav,
                dup_wav_state=dup_wav_state,
                max_unique_audio=0,
            )
            st.pop("audio_ids", None)
            print(f"  [stress] c={c} -> req={st['requests_total']} err={st['error_rate_pct']}% rps={st['throughput_rps']} p95={st['latency_ms']['p95']}ms")
            stages.append(st)
            if st["error_rate_pct"] >= thresh["max_error_rate_pct"]:
                stop_reason = f"stopped at concurrency={c}: error_rate_pct={st['error_rate_pct']} >= {thresh['max_error_rate_pct']}"
                break
            if st["latency_ms"]["p95"] >= thresh["max_p95_ms"]:
                stop_reason = f"stopped at concurrency={c}: p95_ms={st['latency_ms']['p95']} >= {thresh['max_p95_ms']}"
                break
            if st["resources"]["system_available_ram_mb_min"] < thresh["min_available_ram_mb"]:
                stop_reason = f"stopped at concurrency={c}: low available RAM ({st['resources']['system_available_ram_mb_min']} MB)"
                break

        await asyncio.sleep(2.0)
        print(f"  [stress] running recovery concurrency={scfg['recovery_concurrency']}...")
        rec_sampler = ResourceSampler(server.proc.pid, server.db_path)
        recovery = await _run_http_phase(
            server.base_url,
            concurrency=int(scfg["recovery_concurrency"]),
            duration_s=max(5.0, float(scfg["recovery_duration_s"])),
            timeout_s=float(scfg["request_timeout_s"]),
            sampler=rec_sampler,
            mode="stress",
            demo_convs=demo_convs,
            seed_conv_ids=seed_conv_ids,
            base_wav=base_wav,
            dup_wav_state=dup_wav_state,
            max_unique_audio=0,
        )
        recovery.pop("audio_ids", None)
        print(f"  [stress] recovery -> req={recovery['requests_total']} err={recovery['error_rate_pct']}% rps={recovery['throughput_rps']} p95={recovery['latency_ms']['p95']}ms")
        await asyncio.sleep(0.5)
        try:
            async with httpx.AsyncClient(base_url=server.base_url, trust_env=False, timeout=15.0) as hc:
                db_health = (await hc.get("/api/v1/monitoring/metrics")).json().get("database", {})
        except Exception as exc:
            db_health = {"ok": False, "error": str(exc)}
        results["stress_test"] = {
            "stages": stages,
            "stop_reason": stop_reason,
            "recovery": recovery,
            "db_integrity": _check_sqlite_integrity(server.db_path),
            "db_health_after": db_health,
            "db_files_after": _db_stats(server.db_path, psutil.Process(server.proc.pid)),
        }

    if suite in ("all", "spike"):
        pk = cfg["spike_test"]
        base_sampler = ResourceSampler(server.proc.pid, server.db_path)
        baseline = await _run_http_phase(
            server.base_url,
            concurrency=int(pk["baseline_concurrency"]),
            duration_s=float(pk["baseline_duration_s"]),
            timeout_s=float(pk["request_timeout_s"]),
            sampler=base_sampler,
            mode="spike",
            demo_convs=demo_convs,
            seed_conv_ids=seed_conv_ids,
            base_wav=base_wav,
            dup_wav_state=dup_wav_state,
            max_unique_audio=0,
        )
        baseline.pop("audio_ids", None)

        spike_25_sampler = ResourceSampler(server.proc.pid, server.db_path)
        spike_25 = await _run_http_phase(
            server.base_url,
            concurrency=int(pk["spike_concurrency"]),
            duration_s=float(pk["spike_duration_s"]),
            timeout_s=float(pk["request_timeout_s"]),
            sampler=spike_25_sampler,
            mode="spike",
            demo_convs=demo_convs,
            seed_conv_ids=seed_conv_ids,
            base_wav=base_wav,
            dup_wav_state=dup_wav_state,
            max_unique_audio=0,
        )
        spike_25.pop("audio_ids", None)

        high_c = int(pk.get("high_spike_concurrency", 50))
        high_dur = float(pk.get("high_spike_duration_s", 4))
        spike_50_sampler = ResourceSampler(server.proc.pid, server.db_path)
        spike_50 = await _run_http_phase(
            server.base_url,
            concurrency=high_c,
            duration_s=high_dur,
            timeout_s=float(pk["request_timeout_s"]),
            sampler=spike_50_sampler,
            mode="spike",
            demo_convs=demo_convs,
            seed_conv_ids=seed_conv_ids,
            base_wav=base_wav,
            dup_wav_state=dup_wav_state,
            max_unique_audio=0,
        )
        spike_50.pop("audio_ids", None)

        rec_sampler = ResourceSampler(server.proc.pid, server.db_path)
        recovery = await _run_http_phase(
            server.base_url,
            concurrency=int(pk["recovery_concurrency"]),
            duration_s=float(pk["recovery_duration_s"]),
            timeout_s=float(pk["request_timeout_s"]),
            sampler=rec_sampler,
            mode="spike",
            demo_convs=demo_convs,
            seed_conv_ids=seed_conv_ids,
            base_wav=base_wav,
            dup_wav_state=dup_wav_state,
            max_unique_audio=0,
        )
        recovery.pop("audio_ids", None)

        base_p95 = baseline["latency_ms"]["p95"]
        target_p95 = max(base_p95 * 1.5, base_p95 + 25.0)
        rec_time_s = None
        for idx, b in enumerate(recovery.get("timeline_500ms", [])):
            if b["p95_ms"] <= target_p95:
                rec_time_s = round(idx * 0.5, 2)
                break

        await asyncio.sleep(0.5)
        try:
            async with httpx.AsyncClient(base_url=server.base_url, trust_env=False, timeout=15.0) as hc:
                health_ok = (await hc.get("/health")).status_code == 200
                db_health = (await hc.get("/api/v1/monitoring/metrics")).json().get("database", {})
        except Exception as exc:
            health_ok = False
            db_health = {"ok": False, "error": str(exc)}
        results["spike_test"] = {
            "baseline": baseline,
            "spike_25": spike_25,
            "spike_50": spike_50,
            "recovery": recovery,
            "recovery_time_to_baseline_p95_s": rec_time_s,
            "operational_after_spike": health_ok,
            "db_integrity": _check_sqlite_integrity(server.db_path),
            "db_health_after": db_health,
            "db_files_after": _db_stats(server.db_path, psutil.Process(server.proc.pid)),
        }

    return results


def _write_svg_line_chart(
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
) -> None:
    w, h = 760, 400
    ml, mr, mt, mb = 75, 30, 50, 65
    pw, ph = w - ml - mr, h - mt - mb

    all_x = [pt[0] for _, _, pts in series for pt in pts] or [0.0, 1.0]
    all_y = [pt[1] for _, _, pts in series for pt in pts] or [0.0, 1.0]
    min_x, max_x = min(all_x), max(all_x)
    if max_x == min_x:
        max_x += 1.0
    max_y = max(all_y) * 1.12
    if max_y <= 0:
        max_y = 1.0

    def sx(x: float) -> float:
        return ml + ((x - min_x) / (max_x - min_x)) * pw

    def sy(y: float) -> float:
        return mt + ph - (y / max_y) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0b1220"/>',
        f'<text x="{w/2}" y="28" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="bold" text-anchor="middle">{title}</text>',
    ]

    for i in range(5):
        yv = (max_y / 4.0) * i
        yy = sy(yv)
        svg.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w-mr}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{yy+4:.1f}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11" text-anchor="end">{yv:.1f}</text>')

    for xv in sorted(set(all_x)):
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{h-mb}" stroke="#1e293b" stroke-width="1"/>')
        lbl = f"{int(xv)}" if float(xv).is_integer() else f"{xv:.1f}"
        svg.append(f'<text x="{xx:.1f}" y="{h-mb+18}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11" text-anchor="middle">{lbl}</text>')

    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h-mb}" stroke="#475569" stroke-width="1.5"/>')
    svg.append(f'<line x1="{ml}" y1="{h-mb}" x2="{w-mr}" y2="{h-mb}" stroke="#475569" stroke-width="1.5"/>')
    svg.append(f'<text x="{ml + pw/2}" y="{h-16}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="12" text-anchor="middle">{x_label}</text>')
    svg.append(f'<text x="20" y="{mt + ph/2}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="12" text-anchor="middle" transform="rotate(-90 20 {mt + ph/2})">{y_label}</text>')

    lx = ml + 10
    for name, color, pts in series:
        if not pts:
            continue
        pstr = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{pstr}"/>')
        for x, y in pts:
            svg.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{color}"/>')
        svg.append(f'<rect x="{lx}" y="{mt-18}" width="12" height="12" fill="{color}"/>')
        svg.append(f'<text x="{lx+17}" y="{mt-8}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="11">{name}</text>')
        lx += max(120, len(name) * 7 + 36)

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def _export_phase7_reports(report: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. benchmark_summary.json
    (REPORTS_DIR / "benchmark_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 2. component_benchmarks.csv
    if "component_benchmarks" in report:
        with (REPORTS_DIR / "component_benchmarks.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "component", "category", "executions", "mean_ms", "median_ms", "p95_ms", "p99_ms",
                "min_ms", "max_ms", "throughput_ops_s",
            ])
            for comp, d in report["component_benchmarks"].items():
                l = d["latency_ms"]
                w.writerow([
                    comp, d.get("category", "cpu_local"), d["requests_total"], l["avg"], l["median"],
                    l["p95"], l["p99"], l["min"], l["max"], d["throughput_rps"],
                ])

    # 3. load_test_results.csv
    if "load_test" in report:
        with (REPORTS_DIR / "load_test_results.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "concurrent_users", "requests", "ok", "failed", "success_rate_pct", "error_rate_pct",
                "timeouts", "timeout_rate_pct", "rps", "mean_ms", "median_ms", "p95_ms", "p99_ms", "max_ms",
                "proc_cpu_avg_pct", "proc_cpu_peak_pct", "proc_rss_peak_mb", "status_distribution",
            ])
            for s in report["load_test"]["stages"]:
                l, r = s["latency_ms"], s["resources"]
                w.writerow([
                    s["concurrency"], s["requests_total"], s["requests_ok"], s["requests_failed"],
                    s["success_rate_pct"], s["error_rate_pct"], s["timeouts"], s["timeout_rate_pct"],
                    s["throughput_rps"], l["avg"], l["median"], l["p95"], l["p99"], l["max"],
                    r["process_cpu_percent_avg"], r["process_cpu_percent_peak"], r["process_memory_mb_peak"],
                    json.dumps(s["status_distribution"]),
                ])

    # 4. stress_test_results.csv
    if "stress_test" in report:
        with (REPORTS_DIR / "stress_test_results.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "phase", "concurrent_users", "requests", "ok", "failed", "success_rate_pct",
                "error_rate_pct", "timeouts", "timeout_rate_pct", "rps", "mean_ms", "p95_ms", "p99_ms",
                "max_ms", "proc_cpu_peak_pct", "proc_rss_peak_mb", "min_avail_ram_mb", "status_distribution",
            ])
            for s in report["stress_test"]["stages"]:
                l, r = s["latency_ms"], s["resources"]
                w.writerow([
                    "stress", s["concurrency"], s["requests_total"], s["requests_ok"], s["requests_failed"],
                    s["success_rate_pct"], s["error_rate_pct"], s["timeouts"], s["timeout_rate_pct"],
                    s["throughput_rps"], l["avg"], l["p95"], l["p99"], l["max"],
                    r["process_cpu_percent_peak"], r["process_memory_mb_peak"], r["system_available_ram_mb_min"],
                    json.dumps(s["status_distribution"]),
                ])
            rec = report["stress_test"]["recovery"]
            rl, rr = rec["latency_ms"], rec["resources"]
            w.writerow([
                "recovery", rec["concurrency"], rec["requests_total"], rec["requests_ok"], rec["requests_failed"],
                rec["success_rate_pct"], rec["error_rate_pct"], rec["timeouts"], rec["timeout_rate_pct"],
                rec["throughput_rps"], rl["avg"], rl["p95"], rl["p99"], rl["max"],
                rr["process_cpu_percent_peak"], rr["process_memory_mb_peak"], rr["system_available_ram_mb_min"],
                json.dumps(rec["status_distribution"]),
            ])

    # 5. spike_test_results.csv
    if "spike_test" in report:
        with (REPORTS_DIR / "spike_test_results.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "phase", "concurrent_users", "requests", "ok", "failed", "success_rate_pct",
                "error_rate_pct", "timeouts", "rps", "mean_ms", "p95_ms", "p99_ms", "max_ms",
                "proc_cpu_peak_pct", "proc_rss_peak_mb",
            ])
            for name in ("baseline", "spike_25", "spike_50", "recovery"):
                if name not in report["spike_test"]:
                    continue
                p = report["spike_test"][name]
                l, r = p["latency_ms"], p["resources"]
                w.writerow([
                    name, p["concurrency"], p["requests_total"], p["requests_ok"], p["requests_failed"],
                    p["success_rate_pct"], p["error_rate_pct"], p["timeouts"], p["throughput_rps"],
                    l["avg"], l["p95"], l["p99"], l["max"],
                    r["process_cpu_percent_peak"], r["process_memory_mb_peak"],
                ])

    # 6. SVG Charts
    load_stages = report.get("load_test", {}).get("stages", [])
    stress_stages = report.get("stress_test", {}).get("stages", [])
    if load_stages or stress_stages:
        _write_svg_line_chart(
            REPORTS_DIR / "chart_latency_vs_concurrency.svg",
            "Latency vs Concurrency (Load & Stress)",
            "Concurrent Users",
            "Latency (ms)",
            [
                ("Load Mean (ms)", "#38bdf8", [(s["concurrency"], s["latency_ms"]["avg"]) for s in load_stages]),
                ("Load P95 (ms)", "#60a5fa", [(s["concurrency"], s["latency_ms"]["p95"]) for s in load_stages]),
                ("Stress Mean (ms)", "#f59e0b", [(s["concurrency"], s["latency_ms"]["avg"]) for s in stress_stages]),
                ("Stress P95 (ms)", "#ef4444", [(s["concurrency"], s["latency_ms"]["p95"]) for s in stress_stages]),
            ],
        )
        _write_svg_line_chart(
            REPORTS_DIR / "chart_throughput_vs_concurrency.svg",
            "Throughput (RPS) vs Concurrency",
            "Concurrent Users",
            "Requests / sec",
            [
                ("Load RPS", "#34d399", [(s["concurrency"], s["throughput_rps"]) for s in load_stages]),
                ("Stress RPS", "#a78bfa", [(s["concurrency"], s["throughput_rps"]) for s in stress_stages]),
            ],
        )
        _write_svg_line_chart(
            REPORTS_DIR / "chart_error_rate_vs_concurrency.svg",
            "Error Rate (%) vs Concurrency",
            "Concurrent Users",
            "Error Rate (%)",
            [
                ("Load Error %", "#38bdf8", [(s["concurrency"], s["error_rate_pct"]) for s in load_stages]),
                ("Stress Error %", "#ef4444", [(s["concurrency"], s["error_rate_pct"]) for s in stress_stages]),
            ],
        )
        res_pts_cpu = []
        res_pts_mem = []
        seq = 1
        for label_group, stages in (("L", load_stages), ("S", stress_stages)):
            for s in stages:
                res_pts_cpu.append((float(seq), s["resources"]["process_cpu_percent_peak"]))
                res_pts_mem.append((float(seq), s["resources"]["process_memory_mb_peak"]))
                seq += 1
        _write_svg_line_chart(
            REPORTS_DIR / "chart_resource_utilization.svg",
            "Peak Process CPU (%) & Memory (MB) Across Stages",
            "Stage Index (Load -> Stress)",
            "Value (% CPU / MB RSS)",
            [
                ("Peak Process CPU %", "#fbbf24", res_pts_cpu),
                ("Peak Process RSS (MB)", "#22d3ee", res_pts_mem),
            ],
        )

    # 7. performance_report.md
    _write_markdown_report(report, REPORTS_DIR / "performance_report.md")


def _write_markdown_report(report: dict, out_path: Path) -> None:
    env = report["environment"]
    lines = [
        "# VoxGuard Performance, Scalability & Benchmarking Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Suite Version**: `{report['config']['suite_version']}`",
        f"- **Platform**: `{env['platform']}` | Python `{env['python_version']}` | SQLite `{env['sqlite_version']}`",
        f"- **Hardware**: {env['cpu_physical_cores']} physical / {env['cpu_logical_cores']} logical CPUs, {env['ram_total_gb']} GB RAM ({env['ram_available_at_start_gb']} GB available at start)",
        f"- **Scope Disclaimer**: {env['single_machine_disclaimer']}",
        "",
    ]

    if "component_benchmarks" in report:
        lines.extend(["## A. Component Benchmark Table (CPU/DB Local, Isolated)", ""])
        lines.append("| Component | Category | Runs | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Min (ms) | Max (ms) | Throughput (ops/s) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for comp_name, d in report["component_benchmarks"].items():
            l = d["latency_ms"]
            lines.append(
                f"| `{comp_name}` | `{d.get('category', 'cpu_local')}` | {d['requests_total']} | {l['avg']} | "
                f"{l['median']} | {l['p95']} | {l['p99']} | {l['min']} | {l['max']} | {d['throughput_rps']} |"
            )
        lines.append("")
        lines.append("### Component Cold-Start & Preprocessing Notes")
        for comp_name, d in report["component_benchmarks"].items():
            extras = []
            if "model_load_ms" in d:
                extras.append(f"model_load={d['model_load_ms']} ms")
            if "cold_start_with_model_load_ms" in d:
                extras.append(f"cold_start={d['cold_start_with_model_load_ms']} ms")
            if "ffmpeg_preprocess_ms" in d:
                extras.append(f"ffmpeg_preprocess={d['ffmpeg_preprocess_ms']} ms")
            if "clip_duration_s" in d:
                extras.append(f"clip={d['clip_duration_s']} s")
            if "db_integrity" in d:
                extras.append(f"db_integrity={d['db_integrity']}")
            if extras:
                lines.append(f"- `{comp_name}`: {', '.join(extras)}")
        lines.append("")

    if "load_test" in report:
        lines.extend(["## B. Load Testing Table", ""])
        lines.append("| Concurrent Users | Requests | OK | Failed | Success Rate | RPS | Mean Latency (ms) | P95 (ms) | P99 (ms) | Timeout % | Status Dist |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for s in report["load_test"]["stages"]:
            l = s["latency_ms"]
            lines.append(
                f"| {s['concurrency']} | {s['requests_total']} | {s['requests_ok']} | {s['requests_failed']} | "
                f"{s['success_rate_pct']}% | {s['throughput_rps']} | {l['avg']} | {l['p95']} | {l['p99']} | "
                f"{s['timeout_rate_pct']}% | `{json.dumps(s['status_distribution'])}` |"
            )
        lines.append("")
        last_stage = report["load_test"]["stages"][-1]
        lines.append(f"### Endpoint Breakdown (Concurrency = {last_stage['concurrency']})")
        lines.append("")
        lines.append("| Endpoint | Req | OK | Fail | RPS | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ep, ed in last_stage["by_endpoint"].items():
            el = ed["latency_ms"]
            lines.append(
                f"| `{ep}` | {ed['requests_total']} | {ed['requests_ok']} | {ed['requests_failed']} | "
                f"{ed['throughput_rps']} | {el['avg']} | {el['median']} | {el['p95']} | {el['p99']} | {el['max']} |"
            )
        lines.append("")

    if "stress_test" in report:
        lines.extend(["## C. Stress Testing Results", "", f"- **Stop Condition**: {report['stress_test']['stop_reason']}", ""])
        lines.append("| Phase / Concurrency | Requests | OK | Failed | Error % | Timeout % | RPS | Mean (ms) | P95 (ms) | P99 (ms) | Max (ms) | Peak RSS (MB) | Peak CPU % | Min Free RAM (MB) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in report["stress_test"]["stages"]:
            l, r = s["latency_ms"], s["resources"]
            lines.append(
                f"| Stress c={s['concurrency']} | {s['requests_total']} | {s['requests_ok']} | {s['requests_failed']} | "
                f"{s['error_rate_pct']} | {s['timeout_rate_pct']} | {s['throughput_rps']} | {l['avg']} | "
                f"{l['p95']} | {l['p99']} | {l['max']} | {r['process_memory_mb_peak']} | {r['process_cpu_percent_peak']} | {r['system_available_ram_mb_min']} |"
            )
        rec = report["stress_test"]["recovery"]
        rl, rr = rec["latency_ms"], rec["resources"]
        lines.append(
            f"| Recovery c={rec['concurrency']} | {rec['requests_total']} | {rec['requests_ok']} | {rec['requests_failed']} | "
            f"{rec['error_rate_pct']} | {rec['timeout_rate_pct']} | {rec['throughput_rps']} | {rl['avg']} | "
            f"{rl['p95']} | {rl['p99']} | {rl['max']} | {rr['process_memory_mb_peak']} | {rr['process_cpu_percent_peak']} | {rr['system_available_ram_mb_min']} |"
        )
        lines.append("")

    if "spike_test" in report:
        lines.extend(["## D. Spike Testing Results", ""])
        lines.append("| Phase | Concurrency | Requests | OK | Failed | Error % | RPS | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in ("baseline", "spike_25", "spike_50", "recovery"):
            if name not in report["spike_test"]:
                continue
            p = report["spike_test"][name]
            l = p["latency_ms"]
            lines.append(
                f"| {name} | {p['concurrency']} | {p['requests_total']} | {p['requests_ok']} | "
                f"{p['requests_failed']} | {p['error_rate_pct']} | {p['throughput_rps']} | {l['avg']} | "
                f"{l['median']} | {l['p95']} | {l['p99']} | {l['max']} |"
            )
        lines.append("")
        lines.append(f"- **Recovery Time to Baseline P95**: `{report['spike_test']['recovery_time_to_baseline_p95_s']} s`")
        lines.append(f"- **Operational After Spike (`/health`)**: `{report['spike_test']['operational_after_spike']}`")
        lines.append("")

    lines.extend(["## E. Resource Utilization & Integrity", ""])
    for section in ("load_test", "stress_test", "spike_test"):
        if section not in report:
            continue
        sec = report[section]
        stages = sec.get("stages") or ([sec["spike_50"]] if "spike_50" in sec else [])
        peak_cpu = max((s["resources"]["process_cpu_percent_peak"] for s in stages), default=0.0)
        peak_rss = max((s["resources"]["process_memory_mb_peak"] for s in stages), default=0.0)
        min_ram = min((s["resources"]["system_available_ram_mb_min"] for s in stages), default=0.0)
        lines.append(
            f"- **{section}**: DB integrity=`{sec['db_integrity']}`, end DB size=`{sec['db_files_after']['db_size_mb']} MB`, "
            f"peak process CPU=`{peak_cpu}%`, peak process RSS=`{peak_rss} MB`, min available system RAM=`{min_ram} MB`"
        )
    lines.extend([
        "",
        "## Charts",
        "",
        "- [Latency vs Concurrency](chart_latency_vs_concurrency.svg)",
        "- [Throughput vs Concurrency](chart_throughput_vs_concurrency.svg)",
        "- [Error Rate vs Concurrency](chart_error_rate_vs_concurrency.svg)",
        "- [Resource Utilization](chart_resource_utilization.svg)",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_locust_compatible_load_artifacts(load_data: dict) -> None:
    if not load_data or not load_data.get("stages"):
        return
    last = load_data["stages"][-1]
    l = last["latency_ms"]
    stats_path = RESULTS_DIR / "load_summary_stats.csv"
    with stats_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "Type", "Name", "Request Count", "Failure Count", "Median Response Time",
            "Average Response Time", "Min Response Time", "Max Response Time",
            "Requests/s", "50%", "90%", "95%", "99%",
        ])
        for ep, ed in last["by_endpoint"].items():
            el = ed["latency_ms"]
            w.writerow([
                ep.split()[0], ep, ed["requests_total"], ed["requests_failed"], el["median"],
                el["avg"], el["min"], el["max"], ed["throughput_rps"], el["median"], el["p90"], el["p95"], el["p99"],
            ])
        w.writerow([
            "", "Aggregated", last["requests_total"], last["requests_failed"], l["median"],
            l["avg"], l["min"], l["max"], last["throughput_rps"], l["median"], l["p90"], l["p95"], l["p99"],
        ])
    res_path = RESULTS_DIR / "load_summary_resources.json"
    res_path.write_text(
        json.dumps(
            {
                "users": last["concurrency"],
                "cpu_percent_avg": last["resources"]["process_cpu_percent_avg"],
                "memory_mb_max": last["resources"]["process_memory_mb_peak"],
                "db_size_mb": load_data["db_files_after"]["db_size_mb"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoxGuard benchmark suites safely in isolation.")
    parser.add_argument("--suite", choices=["all", "load", "stress", "spike", "components"], default="all")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    report: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": collect_environment(),
        "config": cfg,
    }

    with tempfile.TemporaryDirectory(prefix="voxguard_bench_", ignore_cleanup_errors=True) as td:
        work_dir = Path(td)
        if args.suite in ("all", "load", "stress", "spike"):
            print("[1/2] Starting isolated uvicorn benchmark server for HTTP suites...")
            with IsolatedServer(cfg, work_dir) as server:
                http_res = asyncio.run(run_http_suites(cfg, server, work_dir, args.suite))
                report.update(http_res)

        if args.suite in ("all", "components"):
            print("[2/2] Running isolated component benchmarks...")
            report["component_benchmarks"] = run_component_benchmarks(cfg, work_dir)

        shutil.rmtree(work_dir, ignore_errors=True)

    json_ts = RESULTS_DIR / f"benchmark_{ts}.json"
    md_ts = RESULTS_DIR / f"benchmark_{ts}.md"
    json_latest = RESULTS_DIR / "latest_results.json"
    md_latest = RESULTS_DIR / "latest_report.md"

    payload = json.dumps(report, indent=2)
    json_ts.write_text(payload, encoding="utf-8")
    json_latest.write_text(payload, encoding="utf-8")
    _write_markdown_report(report, md_ts)
    _write_markdown_report(report, md_latest)
    if "load_test" in report:
        _write_locust_compatible_load_artifacts(report["load_test"])
    _export_phase7_reports(report)

    print(f"Saved JSON report: {json_ts}")
    print(f"Saved Phase 7 reports under: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
