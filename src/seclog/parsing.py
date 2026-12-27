"""Turn raw lines from different log sources into one common event format."""
import calendar
import re
from datetime import datetime

SOURCES = ["web_access", "web_error", "auth", "audit", "dns", "vpn"]

IP = r"(?:\d{1,3}\.){3}\d{1,3}"
RE_ACCESS = re.compile(
    rf'^(?P<ip>{IP}|[0-9a-fA-F:]+) \S+ \S+ \[(?P<ts>[^\]]+)\] "(?P<req>(?:[^"\\]|\\.)*)" '
    r'(?P<status>\d{3}) (?P<size>\d+|-)(?: "(?P<ref>(?:[^"\\]|\\.)*)" "(?P<ua>(?:[^"\\]|\\.)*)")?')
RE_ERROR = re.compile(r"^\[(?P<ts>\w{3} \w{3} +\d+ [\d:.]+ \d{4})\] \[(?P<mod>[^\]]*)\] (?P<msg>.*)$")
RE_AUDIT = re.compile(r"^(?:node=\S+ )?type=(?P<type>\S+) msg=audit\((?P<ts>\d+\.\d+):\d+\): ?(?P<msg>.*)$")
RE_VPN = re.compile(r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (?P<msg>.*)$")
RE_DNS = re.compile(r"^(?P<ts>\w{3} +\d+ [\d:]{8}) (?:\S+ )?dnsmasq(?:-dhcp)?\[\d+\]: (?P<msg>.*)$")
RE_SYSLOG = re.compile(r"^(?P<ts>\w{3} +\d+ [\d:]{8}) (?P<host>\S+) (?P<prog>[^\s:\[]+)(?:\[\d+\])?: (?P<msg>.*)$")
RE_IP = re.compile(rf"\b{IP}\b")


def _epoch(text, fmt):
    try:
        return float(calendar.timegm(datetime.strptime(" ".join(text.split()), fmt).utctimetuple()))
    except ValueError:
        return 0.0


def _syslog_epoch(text, year):
    return _epoch(f"{year} {text}", "%Y %b %d %H:%M:%S")


def parse_line(line, year=2022):
    """Return an event dict, or None if the format is not recognised.

    Syslog timestamps carry no year; `year` only affects absolute time, and the
    features use time differences.
    """
    line = line.rstrip("\r\n")
    ev = {"raw": line, "status": 0, "size": 0, "method": "", "url": "", "agent": ""}
    if m := RE_ACCESS.match(line):
        parts = m["req"].split(" ")
        ev.update(source="web_access", time=_epoch(m["ts"], "%d/%b/%Y:%H:%M:%S %z"), actor=m["ip"],
                  status=int(m["status"]), size=0 if m["size"] == "-" else int(m["size"]),
                  method=parts[0][:10], url=parts[1] if len(parts) > 1 else "", agent=m["ua"] or "",
                  message=m["req"])
        return ev
    if m := RE_ERROR.match(line):
        ev.update(source="web_error", time=_epoch(m["ts"], "%a %b %d %H:%M:%S.%f %Y"),
                  message=f'{m["mod"]} {m["msg"]}')
    elif m := RE_AUDIT.match(line):
        ev.update(source="audit", time=float(m["ts"]), message=f'{m["type"]} {m["msg"]}')
    elif m := RE_VPN.match(line):
        ev.update(source="vpn", time=_epoch(m["ts"], "%Y-%m-%d %H:%M:%S"), message=m["msg"])
    elif m := RE_DNS.match(line):
        ev.update(source="dns", time=_syslog_epoch(m["ts"], year), message=m["msg"])
    elif m := RE_SYSLOG.match(line):
        ev.update(source="auth", time=_syslog_epoch(m["ts"], year), message=f'{m["prog"]}: {m["msg"]}')
    else:
        return None
    # The actor is used only to count recent activity; it is never a feature itself.
    if ev["source"] == "dns":
        m = re.search(rf" from ({IP})$", ev["message"])
        ev["actor"] = m[1] if m else ""
    else:
        m = RE_IP.search(ev["message"])
        ev["actor"] = m[0] if m else ""
    return ev


def parse_lines(lines):
    """Parse lines; return (events, numbers of unrecognised non-empty lines)."""
    events, bad = [], []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        ev = parse_line(line)
        if ev is None:
            bad.append(n)
        else:
            ev["line"] = n
            events.append(ev)
    return events, bad
