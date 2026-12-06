"""Train and evaluate the TF-IDF + Logistic Regression utterance classifier.

Usage: python ml/train.py [--data datasets/ml_training_utterances.csv] [--seed 42]
Outputs: ml/models/classifier.joblib and ml/models/metrics.json

NOTE: metrics are computed on a held-out split of a SYNTHETIC, template-based
dataset. They measure fit to the templates, not real-world accuracy.
"""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]


def build_pipeline(seed: int) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", random_state=seed)
    return Pipeline([("features", features), ("clf", clf)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "datasets" / "ml_training_utterances.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.25)
    a = ap.parse_args()

    if not Path(a.data).exists():
        from generate_dataset import generate  # type: ignore

        rows = generate(a.seed)
        df = pd.DataFrame(rows, columns=["text", "label"])
    else:
        df = pd.read_csv(a.data)
    df = df.dropna(subset=["text", "label"])
    x_tr, x_te, y_tr, y_te = train_test_split(df["text"], df["label"], test_size=a.test_size, random_state=a.seed,
                                              stratify=df["label"])
    pipe = build_pipeline(a.seed)
    pipe.fit(x_tr, y_tr)
    pred = pipe.predict(x_te)
    labels = sorted(df["label"].unique())
    p, r, f, s = precision_recall_fscore_support(y_te, pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(a.data).relative_to(ROOT)) if Path(a.data).is_relative_to(ROOT) else a.data,
        "dataset_type": "SYNTHETIC (template generated) — not representative of production accuracy",
        "n_train": int(len(x_tr)), "n_test": int(len(x_te)), "seed": a.seed,
        "per_class": {lbl: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4), "support": int(s[i])} for i, lbl in enumerate(labels)},
        "macro": {"precision": round(float(macro[0]), 4), "recall": round(float(macro[1]), 4),
                  "f1": round(float(macro[2]), 4)},
        "accuracy": round(float(np.mean(pred == y_te.to_numpy())), 4),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_te, pred, labels=labels).tolist(),
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "version": "tfidf-lr-1", "labels": labels, "trained_at": metrics["trained_at"],
                 "sklearn": sklearn.__version__}, out / "classifier.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(classification_report(y_te, pred, zero_division=0))
    print(f"saved model + metrics to {out}")


if __name__ == "__main__":
    main()
