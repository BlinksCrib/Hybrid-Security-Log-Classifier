"""Load AIT-LDS testbeds, join labels to lines, and sample."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import STRUCT_NAMES, add_context, event_text, structured
from .parsing import parse_line

CLASSES = ["normal", "network_scan", "web_scan", "web_shell", "privilege_escalation",
           "data_exfiltration", "vpn_intrusion"]
# First match wins, most specific attack step first.
LABEL_RULES = [
    ("data_exfiltration", {"dnsteal"}),
    ("web_shell", {"webshell_cmd", "webshell_upload"}),
    ("privilege_escalation", {"escalate", "attacker_change_user", "escalated_command"}),
    ("web_scan", {"dirb", "wpscan"}),
    ("network_scan", {"network_scan", "service_scan", "dns_scan", "traceroute"}),
    ("vpn_intrusion", {"attacker_vpn"}),
]


def to_class(labels):
    labels = set(labels)
    for name, keys in LABEL_RULES:
        if labels & keys:
            return name
    raise ValueError(f"unmapped labels: {sorted(labels)}")


def load_testbed(root, cap=4000, seed=0):
    """One row per event. Each (log type, class) group is sampled down to `cap` rows.

    `weight` is the number of original lines a row stands for, so weighted
    metrics estimate performance on the full, unsampled logs. Context counts are
    computed before sampling.
    """
    root, rng = Path(root), np.random.default_rng(seed)
    frames = []
    for label_file in sorted(p for p in (root / "labels").rglob("*") if p.is_file()):
        log = root / "gather" / label_file.relative_to(root / "labels")
        with open(label_file, encoding="utf-8") as f:
            labels = {d["line"]: to_class(d["labels"]) for d in map(json.loads, f)}
        events, skipped = [], 0
        with open(log, encoding="utf-8", errors="replace", newline="\n") as f:
            for n, line in enumerate(f, 1):
                e = parse_line(line)
                if e is None:
                    skipped += 1
                    continue
                e["label"] = labels.get(n, "normal")
                e["line"] = n
                events.append(e)
        add_context(events)
        y = np.array([e["label"] for e in events])
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            take = np.sort(rng.choice(idx, min(cap, len(idx)), replace=False))
            rows = [events[i] for i in take]
            df = pd.DataFrame({
                "testbed": root.name, "file": label_file.name, "line": [e["line"] for e in rows],
                "source": [e["source"] for e in rows], "label": c, "weight": len(idx) / len(take),
                "raw": [e["raw"][:1000] for e in rows],
                "text": [event_text(e) for e in rows],
                "text_agent": [event_text(e, True) for e in rows]})
            s = pd.DataFrame(np.array([structured(e) for e in rows], dtype=np.float32), columns=STRUCT_NAMES)
            frames.append(pd.concat([df, s], axis=1))
        print(f"{root.name}/{label_file.name}: {len(events)} events, {skipped} unparsed", flush=True)
    return pd.concat(frames, ignore_index=True)
