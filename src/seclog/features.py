"""Structured features, and the hybrid text + semantic + structured feature builder."""
import re
from collections import Counter, defaultdict, deque

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .parsing import SOURCES
from .preprocess import Drain, entropy, mask

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WINDOW = 60.0
RE_DNS_NAME = re.compile(r"^(?:query\[\w+\]|forwarded|reply|cached|config|/etc/hosts) (\S+)")
FAIL = re.compile(r"fail|invalid|denied|error|not found|incorrect", re.I)
STRUCT_NAMES = [f"src_{s}" for s in SOURCES] + [
    "status_2xx", "status_3xx", "status_4xx", "status_5xx", "log_size", "is_post", "is_head",
    "url_len", "url_depth", "url_params", "has_agent", "msg_len", "longest_token", "token_entropy",
    "digit_ratio", "symbol_ratio", "has_fail_word",
    "actor_events_60s", "actor_failures_60s", "actor_distinct_60s", "source_events_60s"]


def add_context(events):
    """Count each actor's activity in the preceding 60 s, per source, in file order.

    Uses past events only, so it works the same on a live stream.
    """
    hist, src_hist = defaultdict(deque), defaultdict(deque)
    fails, distinct, asked_by = Counter(), defaultdict(Counter), {}
    for e in events:
        t, src = e["time"], e["source"]
        sq = src_hist[src]
        while sq and t - sq[0] > WINDOW:
            sq.popleft()
        e["source_events"] = len(sq)
        sq.append(t)
        if src == "dns" and (m := RE_DNS_NAME.match(e["message"])):
            # dnsmasq names the client only on query lines, so its follow-up
            # lines take the client that last asked for the same name.
            if e["actor"]:
                asked_by[m[1]] = (e["actor"], t)
            else:
                who, when = asked_by.get(m[1], ("", 0.0))
                e["actor"] = who if t - when <= WINDOW else ""
        if not e["actor"]:
            e["actor_events"] = e["actor_failures"] = e["actor_distinct"] = 0
            continue
        k = (src, e["actor"])
        q, d = hist[k], distinct[k]
        while q and t - q[0][0] > WINDOW:
            _, f, r = q.popleft()
            fails[k] -= f
            d[r] -= 1
            if not d[r]:
                del d[r]
        e["actor_events"], e["actor_failures"], e["actor_distinct"] = len(q), fails[k], len(d)
        failed = int(e["status"] >= 400 or bool(FAIL.search(e["message"])))
        res = hash(e["url"] or e["message"])
        q.append((t, failed, res))
        fails[k] += failed
        d[res] += 1
    return events


def structured(e):
    msg, url, st = e["message"], e["url"], e["status"]
    token = max(re.split(r"[\s/?&]+", msg), key=len, default="")
    n = max(len(msg), 1)
    return [float(e["source"] == s) for s in SOURCES] + [
        st // 100 == 2, st // 100 == 3, st // 100 == 4, st // 100 == 5, np.log1p(e["size"]),
        e["method"] == "POST", e["method"] == "HEAD", np.log1p(len(url)), url.count("/"),
        url.count("="), bool(e["agent"]) and e["agent"] != "-", np.log1p(len(msg)),
        np.log1p(len(token)), entropy(token), sum(c.isdigit() for c in msg) / n,
        sum(not c.isalnum() and not c.isspace() for c in msg) / n, bool(FAIL.search(msg)),
        np.log1p(e["actor_events"]), np.log1p(e["actor_failures"]), np.log1p(e["actor_distinct"]),
        np.log1p(e["source_events"])]


def event_text(e, use_agent=False):
    """Masked message; optionally with the client's user agent."""
    s = mask(e["message"], e["source"])
    if e["status"]:
        s += f' status {e["status"]}'
    if use_agent and e["agent"]:
        s += " agent " + re.sub(r"https?://\S+", "<URL>", re.sub(r"\d+", "<N>", e["agent"]))
    return s


class Embedder:
    """Sentence embeddings with a per-process cache, since masked logs repeat heavily."""

    def __init__(self, name=EMBED_MODEL):
        self.name, self.cache, self._model = name, {}, None

    def __getstate__(self):
        return {"name": self.name, "cache": {}, "_model": None}

    def encode(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.name, device="cpu")
                self._model.max_seq_length = 96
            vecs = self._model.encode(new, batch_size=128, show_progress_bar=False,
                                      normalize_embeddings=True)
            self.cache.update(zip(new, np.asarray(vecs, dtype=np.float32)))
        return np.stack([self.cache[t] for t in texts])


class FeatureBuilder:
    """mode: any '+'-joined subset of tfidf, embed, struct. 'tfidf+embed+struct' is the hybrid."""

    def __init__(self, mode, embedder=None, max_features=5000):
        self.parts = mode.split("+")
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features,
                                     sublinear_tf=True, token_pattern=r"<\w+>|\w+", dtype=np.float32)
        self.scaler, self.embedder = StandardScaler(), embedder or Embedder()

    def fit(self, texts, struct):
        if "tfidf" in self.parts:
            self.tfidf.fit(texts)
        if "struct" in self.parts:
            self.scaler.fit(struct)
        return self

    def transform(self, texts, struct):
        out = []
        if "tfidf" in self.parts:
            out.append(self.tfidf.transform(texts))
        if "embed" in self.parts:
            out.append(sparse.csr_matrix(self.embedder.encode(texts)))
        if "struct" in self.parts:
            out.append(sparse.csr_matrix(self.scaler.transform(struct).astype(np.float32)))
        return sparse.hstack(out, format="csr")


def fit_templates(sources, texts):
    drain = Drain()
    for (s, t), c in Counter(zip(sources, texts)).items():
        drain.fit_one(s, t, c)
    return drain
