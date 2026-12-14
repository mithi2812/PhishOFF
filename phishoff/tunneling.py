"""DNS tunneling detection: per-query heuristics + per-parent-domain behavioural window.

Tunnels (iodine, dnscat2, DNSExfiltrator...) encode payloads into long, high-entropy
subdomain labels and issue many unique queries under a single parent domain.
"""
from __future__ import annotations
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from .utils import normalize, split_domain, registrable, shannon_entropy

_HEX_RE = re.compile(r"^[0-9a-f]{16,}$")
_B32_RE = re.compile(r"^[a-z2-7]{20,}$")
_B64ISH_RE = re.compile(r"^[a-z0-9+/_-]{24,}$")


@dataclass
class TunnelResult:
    score: float
    reasons: list[str] = field(default_factory=list)


def query_score(qname: str, qtype: str = "A") -> TunnelResult:
    """Stateless score from the structure of a single query name."""
    d = normalize(qname)
    sub, _, _ = split_domain(d)
    if not sub:
        return TunnelResult(0.0)
    labels = sub.split(".")
    longest = max(len(l) for l in labels)
    joined = sub.replace(".", "")
    ent = shannon_entropy(joined)
    score, reasons = 0.0, []

    if longest >= 40:
        score += 0.35; reasons.append(f"Very long subdomain label ({longest} chars)")
    elif longest >= 25:
        score += 0.2; reasons.append(f"Long subdomain label ({longest} chars)")
    if len(d) >= 100:
        score += 0.15; reasons.append(f"Very long query name ({len(d)} chars)")
    if len(joined) >= 20 and ent >= 3.6:
        score += 0.3; reasons.append(f"High-entropy subdomain (H={ent:.2f} bits/char)")
    elif len(joined) >= 20 and ent >= 3.2:
        score += 0.15; reasons.append(f"Elevated subdomain entropy (H={ent:.2f})")
    for l in labels:
        if _HEX_RE.match(l):
            score += 0.25; reasons.append("Hex-encoded payload label"); break
        if _B32_RE.match(l):
            score += 0.25; reasons.append("Base32-like payload label"); break
        if _B64ISH_RE.match(l) and shannon_entropy(l) > 4.0:
            score += 0.2; reasons.append("Base64-like payload label"); break
    if len(labels) >= 5:
        score += 0.1; reasons.append(f"Deep subdomain nesting ({len(labels)} labels)")
    if qtype.upper() in ("TXT", "NULL", "CNAME", "MX") and score > 0:
        score += 0.1; reasons.append(f"Tunnel-favoured record type {qtype.upper()}")
    return TunnelResult(min(score, 1.0), reasons)


class TunnelMonitor:
    """Sliding-window behavioural analysis per registrable (parent) domain."""

    CDN_EXEMPT = {"cloudfront.net", "amazonaws.com", "akamaiedge.net", "akamai.net", "fastly.net",
              "googleusercontent.com", "azureedge.net", "edgekey.net", "trafficmanager.net"}

    def __init__(self, window_s: float = 60.0, unique_threshold: int = 30, rate_threshold: int = 60, exempt=None):
        self.exempt = set(self.CDN_EXEMPT if exempt is None else exempt)
        self.window_s = window_s
        self.unique_threshold = unique_threshold
        self.rate_threshold = rate_threshold
        self._events: dict[str, deque] = defaultdict(deque)  # parent -> deque[(ts, qname)]

    def observe(self, qname: str, qtype: str = "A", now: float | None = None) -> TunnelResult:
        now = time.time() if now is None else now
        parent = registrable(qname)
        q = self._events[parent]
        q.append((now, normalize(qname)))
        while q and now - q[0][0] > self.window_s:
            q.popleft()
        base = query_score(qname, qtype)
        score, reasons = base.score, list(base.reasons)
        if parent in self.exempt:
            return TunnelResult(min(base.score, 0.3), base.reasons)
        uniq = len({n for _, n in q})
        if uniq >= self.unique_threshold:
            score += 0.5; reasons.append(f"{uniq} unique subdomains of {parent} in {int(self.window_s)}s")
        if len(q) >= self.rate_threshold:
            score += 0.2; reasons.append(f"High query rate to {parent} ({len(q)}/{int(self.window_s)}s)")
        return TunnelResult(min(score, 1.0), reasons)
