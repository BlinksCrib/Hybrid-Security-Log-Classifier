"""Compare feature sets and classifiers, then save the best on validation.

Train: russellmitchell + santos. Validation (model choice): wardbeck.
Test (reported once, never used for choices): harrison.
Usage: python -m seclog.train
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

from .dataset import CLASSES, load_testbed
from .features import STRUCT_NAMES, Embedder, FeatureBuilder, fit_templates

ROOT = Path(__file__).resolve().parents[2]
SPLIT = {"train": ["russellmitchell", "santos"], "val": ["wardbeck"], "test": ["harrison"]}
MODES = ["tfidf", "embed", "struct", "tfidf+embed", "tfidf+embed+struct"]


def make_model(name, seed=0):
    if name == "logreg":
        return LogisticRegression(max_iter=1000, C=1.0)
    if name == "forest":
        return RandomForestClassifier(200, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    return XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.15, subsample=0.9,
                         colsample_bytree=0.3, tree_method="hist", n_jobs=-1, random_state=seed)


def class_weights(y, line_weight, power):
    """Weight rows by real frequency, boosting rare classes by count ** -power.

    power=1 balances classes fully; power=0 leaves their real frequencies.
    """
    count = np.bincount(y, weights=line_weight, minlength=len(CLASSES))
    w = line_weight * count[y] ** -power
    return w / w.mean()


def metrics(y, pred, w):
    """Line-weighted scores; labels are class indices and 0 is normal."""
    present = np.unique(y)
    atk, hit = y > 0, pred > 0
    return {
        "macro_f1": f1_score(y, pred, labels=present, average="macro", sample_weight=w, zero_division=0),
        "attack_recall": float(w[atk & hit].sum() / w[atk].sum()),
        "false_alarm_rate": float(w[~atk & hit].sum() / w[~atk].sum()),
    }


def load_split(raw, cache, cap):
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for part, beds in SPLIT.items():
        frames = []
        for b in beds:
            f = cache / f"{b}_{cap}.pkl"
            if not f.exists():
                load_testbed(raw / b, cap).to_pickle(f)
            frames.append(pd.read_pickle(f))
        out[part] = pd.concat(frames, ignore_index=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cap", type=int, default=4000, help="max rows per log type, class and testbed")
    p.add_argument("--modes", nargs="+", default=MODES)
    p.add_argument("--models", nargs="+", default=["logreg", "forest", "xgboost"])
    p.add_argument("--power", type=float, default=0.0, help="rare-class boost, 0 (none) to 1 (balanced)")
    p.add_argument("--with-agent", action="store_true",
                   help="also use the user agent (easy: scanners announce themselves)")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--model-file", type=Path, default=ROOT / "models" / "model.joblib")
    a = p.parse_args()
    data = load_split(ROOT / "data" / "raw", ROOT / "data" / "cache", a.cap)
    col = "text_agent" if a.with_agent else "text"
    y = {k: d["label"].map(CLASSES.index).to_numpy() for k, d in data.items()}
    w = {k: d["weight"].to_numpy() for k, d in data.items()}
    S = {k: d[STRUCT_NAMES].to_numpy() for k, d in data.items()}
    T = {k: d[col].tolist() for k, d in data.items()}
    seen = set(T["train"])
    unseen = np.array([t not in seen for t in T["test"]])
    if len(np.unique(y["train"])) != len(CLASSES):
        raise SystemExit("training data is missing a class")
    print({k: len(v) for k, v in T.items()}, "unseen test rows:", int(unseen.sum()), flush=True)
    sw = class_weights(y["train"], w["train"], a.power)
    embedder, rows, best = Embedder(), [], None
    # Finished combinations are kept until the whole run ends, so it can resume.
    runs = a.model_file.parent / f"runs_{a.model_file.stem}_{a.cap}_{a.power}_{a.with_agent}"
    runs.mkdir(parents=True, exist_ok=True)

    def keep(done):
        nonlocal best
        rows.append(done[0])
        if best is None or done[0]["val_macro_f1"] > best[0]["val_macro_f1"]:
            best = done

    for mode in a.modes:
        saved = {n: runs / f"{mode}_{n}.joblib" for n in a.models}
        if all(f.exists() for f in saved.values()):
            for f in saved.values():
                keep(joblib.load(f))
            print(f"{mode}: already finished", flush=True)
            continue
        fb = FeatureBuilder(mode, embedder, max_features=3000).fit(T["train"], S["train"])
        X = {k: fb.transform(T[k], S[k]) for k in T}
        for name in a.models:
            if saved[name].exists():
                keep(joblib.load(saved[name]))
                continue
            t0 = time.time()
            model = make_model(name).fit(X["train"], y["train"], sample_weight=sw)
            pred = {k: model.predict(X[k]) for k in ("val", "test")}
            r = {"features": mode, "model": name}
            for k in pred:
                r |= {f"{k}_{m}": v for m, v in metrics(y[k], pred[k], w[k]).items()}
            r["test_unseen_macro_f1"] = metrics(y["test"][unseen], pred["test"][unseen], w["test"][unseen])["macro_f1"]
            r["seconds"] = round(time.time() - t0, 1)
            part = saved[name].with_suffix(".part")
            joblib.dump((r, fb, model, pred["test"]), part)
            part.replace(saved[name])
            keep((r, fb, model, pred["test"]))
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    r, fb, model, pred = best
    a.out.mkdir(parents=True, exist_ok=True)
    a.model_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "comparison.csv", index=False)
    ids = range(len(CLASSES))
    rep = classification_report(y["test"], pred, labels=ids, target_names=CLASSES,
                                sample_weight=w["test"], zero_division=0, output_dict=True)
    pd.DataFrame(rep).T.to_csv(a.out / "best_test_report.csv")
    cm = confusion_matrix(y["test"], pred, labels=ids, sample_weight=w["test"])
    pd.DataFrame(cm.round().astype(int), CLASSES, CLASSES).to_csv(a.out / "best_confusion.csv")
    (a.out / "best.json").write_text(json.dumps(r | {"split": SPLIT, "cap": a.cap, "power": a.power,
                                                     "user_agent": a.with_agent}, indent=2))
    joblib.dump({"features": fb, "model": model, "classes": CLASSES, "use_agent": a.with_agent,
                 "templates": fit_templates(data["train"]["source"], T["train"]), "info": r}, a.model_file)
    shutil.rmtree(runs)
    print("selected on validation:", r["features"], r["model"])
    print(pd.DataFrame(rep).T.round(3).to_string())


if __name__ == "__main__":
    main()
