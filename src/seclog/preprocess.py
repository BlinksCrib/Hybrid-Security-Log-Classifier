"""Mask identifying values and extract log templates (Drain)."""
import math
import re
from collections import Counter
from urllib.parse import unquote_plus

FILE_EXT = (r"php|html?|js|css|png|jpe?g|gif|svg|ico|txt|xml|json|zip|gz|tar|sql|log|conf|ini|bak|"
            r"xlsx?|docx?|pptx?|pdf|csv|woff2?|ttf|map|service|sh|py|asp|aspx|jsp|cgi|old|key|pem")
RE_FILE_END = re.compile(rf"\.(?:{FILE_EXT})$", re.I)
RE_EXFIL_CHUNK = re.compile(r"\S*?(?:[A-Za-z0-9+/*=]{25,}-?\.)\S*")
RE_DOMAIN = re.compile(r"(?<![\w/.-])(?:[A-Za-z0-9_-]+\.)+[A-Za-z]{2,}(?![\w-])")
RE_URL_HOST = re.compile(r"(https?://)[^/\s\"']+", re.I)
RULES = [
    (re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "<EMAIL>"),
    (re.compile(r"\b\d+(?:\.\d+){3}\.in-addr\.arpa\b"), "<PTR>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b(?:[0-9a-f]{0,4}:){3,7}[0-9a-f]{0,4}\b", re.I), "<IP6>"),
    (re.compile(r"/var/www/[^/\s]+"), "/var/www/<HOST>"),
    (re.compile(r'\b(acct|user|USER|CN|hostname|addr)=(?!"?root\b)("[^"]*"|[^\s,;]+)'), r"\1=<VAL>"),
    (re.compile(r"\b(for|by|user|from user) (?!root\b|user\b|invalid\b|by\b|server\b)[a-z][\w-]*(?=[\s.(]|$)"), r"\1 <USER>"),
    (re.compile(r"(sudo:\s+)\S+( : )"), r"\1<USER>\2"),
    (re.compile(r"(\S+ )[\w.-]+:[\w.-]+$"), r"\1<USER>:<USER>"),
    (re.compile(r"\b4294967295\b"), "<UNSET>"),
    (re.compile(r"\bcmd=[0-9A-F]{8,}\b"), "cmd=<HEX>"),
    (re.compile(r"\b[0-9a-f]{8,}\b", re.I), "<HEX>"),
    (re.compile(r"[A-Za-z0-9+=_-]{40,}"), "<ENC>"),
    (re.compile(r"\d+"), "<N>"),
]


def _mask_domain(m):
    s = m[0]
    if RE_FILE_END.search(s):
        return s
    labels = s.split(".")
    longest = max(map(len, labels))
    return "<RANDDOMAIN>" if longest >= 20 and entropy(max(labels, key=len)) > 3 else "<DOMAIN>"


def mask(message, source=""):
    """Replace values that identify a host, user or moment with typed placeholders."""
    s = message[:2000]
    if source == "dns":
        s = RE_EXFIL_CHUNK.sub("<ENCDOMAIN>", s)
    if source == "vpn":
        s = re.sub(r"^[\w.-]+/(?=\d)", "<USER>/", s)
    if source == "web_access":
        s = unquote_plus(s)
    s = RE_URL_HOST.sub(r"\1<HOST>", s)
    for rx, rep in RULES[:5]:
        s = rx.sub(rep, s)
    s = RE_DOMAIN.sub(_mask_domain, s)
    for rx, rep in RULES[5:]:
        s = rx.sub(rep, s)
    return " ".join(s.split())


def entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


class Drain:
    """Fixed-depth-tree log template miner (He et al., ICWS 2017)."""

    def __init__(self, depth=3, similarity=0.5, max_children=100):
        self.depth, self.similarity, self.max_children = depth, similarity, max_children
        self.tree, self.templates, self.counts = {}, [], []

    def _leaf(self, source, tokens, create):
        node = self.tree
        for key in [source, len(tokens)] + tokens[: self.depth]:
            if isinstance(key, str) and "<" in key:
                key = "<*>"
            if key not in node:
                if not create:
                    key = "<*>"
                    if key not in node:
                        return None
                else:
                    if len(node) >= self.max_children:
                        key = "<*>"
                    node.setdefault(key, {})
            node = node[key]
        return node.setdefault("ids", []) if create else node.get("ids")

    def _best(self, ids, tokens):
        best, score = None, -1.0
        for i in ids or []:
            t = self.templates[i]
            s = sum(a == b for a, b in zip(t, tokens)) / max(len(tokens), 1)
            if s > score:
                best, score = i, s
        return best if score >= self.similarity else None

    def fit_one(self, source, text, count=1):
        tokens = text.split()
        ids = self._leaf(source, tokens, True)
        i = self._best(ids, tokens)
        if i is None:
            i = len(self.templates)
            self.templates.append(tokens)
            self.counts.append(0)
            ids.append(i)
        else:
            self.templates[i] = [a if a == b else "<*>" for a, b in zip(self.templates[i], tokens)]
        self.counts[i] += count
        return i

    def match(self, source, text):
        """Template id for a line, or -1 if nothing seen in training matches."""
        tokens = text.split()
        i = self._best(self._leaf(source, tokens, False), tokens)
        return -1 if i is None else i

    def template(self, i):
        return "(new pattern)" if i < 0 else " ".join(self.templates[i])
