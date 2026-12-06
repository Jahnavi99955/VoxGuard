"""In-process request metrics (per-worker; not aggregated across replicas)."""
import threading
import time
from collections import defaultdict, deque


class Metrics:
    def __init__(self, window: int = 5000):
        self._lock = threading.Lock()
        self.total = 0
        self.errors = 0
        self.by_status: dict[int, int] = defaultdict(int)
        self.latencies: deque[tuple[float, float]] = deque(maxlen=window)
        self.routes: dict[str, int] = defaultdict(int)

    def observe(self, route: str, status: int, ms: float) -> None:
        with self._lock:
            self.total += 1
            self.by_status[status] += 1
            if status >= 500:
                self.errors += 1
            self.routes[route] += 1
            self.latencies.append((time.time(), ms))

    def snapshot(self) -> dict:
        with self._lock:
            lat = sorted(ms for _, ms in self.latencies)
            now = time.time()
            last_min = sum(1 for t, _ in self.latencies if now - t <= 60)

            def pct(q: float) -> float:
                return round(lat[min(len(lat) - 1, int(q * (len(lat) - 1)))], 2) if lat else 0.0

            top = sorted(self.routes.items(), key=lambda kv: -kv[1])[:10]
            return {"total": self.total, "errors_5xx": self.errors,
                    "error_rate": round(self.errors / self.total, 4) if self.total else 0.0,
                    "by_status": dict(self.by_status), "requests_last_minute": last_min,
                    "latency_ms": {"avg": round(sum(lat) / len(lat), 2) if lat else 0.0, "p50": pct(.5),
                                   "p95": pct(.95), "p99": pct(.99), "window": len(lat)},
                    "top_routes": [{"route": r, "count": c} for r, c in top]}


metrics = Metrics()
