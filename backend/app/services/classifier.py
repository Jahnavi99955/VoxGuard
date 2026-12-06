"""TF-IDF + Logistic Regression utterance classifier (probabilistic layer).

The model is trained by `ml/train.py` on a synthetic dataset. Its output is
always treated as probabilistic evidence: it can raise findings for human
review but can never clear a deterministic rule violation.
"""
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import joblib

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger("classifier")
SAFE_LABEL = "SAFE"


@dataclass
class Prediction:
    label: str
    probability: float
    distribution: dict[str, float]


class UtteranceClassifier:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.pipeline = None
        self.meta: dict = {}
        self.error: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            bundle = joblib.load(self.model_path)
            self.pipeline = bundle["pipeline"]
            self.meta = {k: v for k, v in bundle.items() if k != "pipeline"}
        except FileNotFoundError:
            self.error = f"model file not found: {self.model_path.name} (run `python ml/train.py`)"
        except Exception as exc:  # corrupt / incompatible model
            self.error = f"model load failed: {type(exc).__name__}"
        if self.error:
            log.warning(self.error)

    @property
    def available(self) -> bool:
        return self.pipeline is not None

    def predict_many(self, texts: list[str]) -> list[Prediction]:
        if not self.available:
            raise RuntimeError(self.error or "classifier unavailable")
        if not texts:
            return []
        probs = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.classes_)
        out: list[Prediction] = []
        for row in probs:
            dist = {c: float(p) for c, p in zip(classes, row)}
            unsafe = {c: p for c, p in dist.items() if c != SAFE_LABEL}
            label = max(unsafe, key=unsafe.get) if unsafe else SAFE_LABEL
            out.append(Prediction(label=label, probability=unsafe.get(label, 0.0), distribution=dist))
        return out

    def info(self) -> dict:
        metrics = {}
        mp = get_settings().ml_metrics_path
        if mp.exists():
            try:
                metrics = json.loads(mp.read_text())
            except json.JSONDecodeError:
                metrics = {"error": "metrics file unreadable"}
        return {"available": self.available, "error": self.error, "model_path": self.model_path.name,
                "meta": self.meta, "evaluation": metrics}


_lock = threading.Lock()
_instance: UtteranceClassifier | None = None


def get_classifier() -> UtteranceClassifier:
    global _instance
    with _lock:
        if _instance is None:
            _instance = UtteranceClassifier(get_settings().ml_model_path)
        return _instance


def reload_classifier() -> UtteranceClassifier:
    global _instance
    with _lock:
        _instance = UtteranceClassifier(get_settings().ml_model_path)
        return _instance
