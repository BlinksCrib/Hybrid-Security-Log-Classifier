import pytest

from seclog.dataset import to_class
from seclog.features import STRUCT_NAMES, add_context, event_text, structured
from seclog.parsing import parse_line, parse_lines
from seclog.preprocess import Drain, mask

ACCESS = '10.1.2.3 - - [24/Jan/2022:03:57:26 +0000] "GET /a.php?x=1 HTTP/1.1" 404 338 "-" "WPScan v3"'
SAMPLES = {
    "web_access": ACCESS,
    "web_error": "[Mon Jan 24 03:57:26.696483 2022] [authz_core:error] [pid 1] [client 10.1.2.3:360] AH01630: client denied by server configuration: /var/www/x.com/.hta",
    "auth": "Jan 24 04:37:40 intranet-server su[27950]: Successful su for jhall by www-data",
    "audit": "type=USER_AUTH msg=audit(1642999060.603:2226): pid=2 uid=33 msg='acct=\"jhall\" exe=\"/bin/su\" res=success'",
    "dns": "Jan 24 03:59:22 dnsmasq[3468]: query[A] github.com from 10.143.2.4",
    "vpn": "2022-01-24 03:01:00 192.168.230.122:53581 TLS: Initial packet from [AF_INET]192.168.230.122:53581, sid=62b69fbd fc902a07",
}


@pytest.mark.parametrize("source,line", SAMPLES.items())
def test_each_format_is_recognised(source, line):
    e = parse_line(line)
    assert e["source"] == source and e["time"] > 1.6e9


def test_access_fields():
    e = parse_line(ACCESS)
    assert (e["status"], e["size"], e["method"], e["url"], e["actor"]) == (404, 338, "GET", "/a.php?x=1", "10.1.2.3")


def test_unknown_lines_are_reported_not_guessed():
    events, bad = parse_lines(["hello", "", ACCESS])
    assert bad == [1] and [e["line"] for e in events] == [3]


@pytest.mark.parametrize("line", SAMPLES.values())
def test_identity_is_masked(line):
    t = event_text(parse_line(line))
    for secret in ("jhall", "10.1.2.3", "10.143.2.4", "192.168.230.122", "github.com", "x.com"):
        assert secret not in t


def test_paths_status_and_root_survive_masking():
    e = parse_line(ACCESS.replace("/a.php?x=1", "/wp-includes/css/dist/block-library/theme/style.min.css"))
    assert event_text(e) == "GET /wp-includes/css/dist/block-library/theme/style.min.css HTTP/<N>.<N> status 404"
    assert "root" in mask("session opened for user root by (uid=0)")


def test_user_agent_only_when_asked():
    e = parse_line(ACCESS)
    assert "WPScan" not in event_text(e) and "WPScan" in event_text(e, True)


def test_context_counts_past_minute_only():
    lines = [ACCESS.replace("03:57:26", t) for t in ("03:57:00", "03:57:30", "03:59:00")]
    ev = add_context([parse_line(x) for x in lines])
    assert [e["actor_events"] for e in ev] == [0, 1, 0]
    assert [e["actor_failures"] for e in ev] == [0, 1, 0]
    assert len(structured(ev[0])) == len(STRUCT_NAMES)


def test_drain_merges_variants_and_flags_new():
    d = Drain()
    a = d.fit_one("auth", "sshd: Accepted key for alice now")
    assert d.fit_one("auth", "sshd: Accepted key for bob now") == a
    assert d.template(a) == "sshd: Accepted key for <*> now"
    assert d.match("auth", "sshd: Accepted key for carol now") == a
    assert d.match("auth", "kernel panic") == -1


def test_label_mapping():
    assert to_class(["escalate", "webshell_cmd"]) == "web_shell"
    assert to_class(["foothold", "dirb"]) == "web_scan"
    with pytest.raises(ValueError):
        to_class(["something_new"])


def test_dns_reply_inherits_the_client_that_asked():
    q = "Jan 24 03:59:22 dnsmasq[1]: "
    ev = add_context([parse_line(q + x) for x in (
        "query[A] a.com from 10.0.0.9", "forwarded a.com to 8.8.8.8", "reply b.com is 1.2.3.4")])
    assert [e["actor"] for e in ev] == ["10.0.0.9", "10.0.0.9", ""]
    assert [e["actor_events"] for e in ev] == [0, 1, 0]


def test_class_weights_extremes():
    import numpy as np
    from seclog.train import class_weights
    y, w = np.array([0, 0, 0, 1]), np.ones(4)
    assert np.allclose(class_weights(y, w, 0), 1)
    full = class_weights(y, w, 1)
    assert np.isclose(full[:3].sum(), full[3])
