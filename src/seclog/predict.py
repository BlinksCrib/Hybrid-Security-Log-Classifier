"""Classify a log file: python -m seclog.predict FILE [--csv OUT]"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import add_context, event_text, structured
from .parsing import parse_lines

MODEL_FILE = Path(__file__).resolve().parents[2] / "models" / "model.joblib"


def load(path=MODEL_FILE):
    # joblib files can run code when loaded: only open model files you trained.
    return joblib.load(path)


def classify(lines, bundle):
    """Return (results table, line numbers in an unrecognised format)."""
    events, bad = parse_lines(lines)
    if not events:
        return pd.DataFrame(), bad
    add_context(events)
    texts = [event_text(e, bundle["use_agent"]) for e in events]
    X = bundle["features"].transform(texts, np.array([structured(e) for e in events], dtype=np.float32))
    prob = bundle["model"].predict_proba(X)
    k = prob.argmax(axis=1)
    drain = bundle["templates"]
    ids = [drain.match(e["source"], t) for e, t in zip(events, texts)]
    return pd.DataFrame({
        "line": [e["line"] for e in events], "log_type": [e["source"] for e in events],
        "prediction": [bundle["classes"][i] for i in k], "confidence": prob.max(axis=1).round(3),
        "actor": [e["actor"] for e in events], "template": [drain.template(i) for i in ids],
        "message": [e["raw"] for e in events]}), bad


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    with open(a.file, encoding="utf-8", errors="replace") as f:
        table, bad = classify(f, load())
    if bad:
        print(f"{len(bad)} lines in an unrecognised format were not classified")
    if len(table):
        print(table.groupby(["log_type", "prediction"]).size().to_string())
    if a.csv:
        table.to_csv(a.csv, index=False)
