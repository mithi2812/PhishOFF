"""Censorship-awareness layer.

Purpose: when a domain is unreachable or a response looks tampered with, decide whether it is
  (a) a PhishOff *security* block, (b) *possible third-party DNS censorship/tampering*,
  (c) an ordinary failure (NXDOMAIN / timeout), or (d) healthy.
This is contextual information attached to the verdict; it never overrides a high security risk.

Signal: compare the answer from the local/default resolver with one or more reference resolvers.
"""
from __future__ import annotations
import ipaddress
from dataclasses import dataclass, field
from typing import Callable

# Typical DNS-manipulation answers: null/loopback/private/bogon addresses for a public name.
KNOWN_BLOCKPAGE_IPS = {"0.0.0.0", "127.0.0.1", "::1", "::"}

CAUSES = ("OK", "SECURITY_BLOCK", "POSSIBLE_CENSORSHIP", "NONEXISTENT", "DNS_FAILURE", "UNKNOWN")


@dataclass
class Observation:
    resolver: str
    rcode: str
    ips: list[str] = field(default_factory=list)


@dataclass
class CensorshipVerdict:
    cause: str
    confidence: float
    reasons: list[str]


def _is_bogon(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return ip in KNOWN_BLOCKPAGE_IPS or a.is_private or a.is_loopback or a.is_unspecified or a.is_reserved


def assess(local: Observation, references: list[Observation], security_flagged: bool = False) -> CensorshipVerdict:
    reasons: list[str] = []
    if security_flagged:
        return CensorshipVerdict("SECURITY_BLOCK", 0.9,
                                 ["Blocked by PhishOff risk policy (see risk reasons) - not attributed to censorship"])

    refs_ok = [r for r in references if r.rcode == "NOERROR" and r.ips]
    refs_nx = [r for r in references if r.rcode == "NXDOMAIN"]
    local_ok = local.rcode == "NOERROR" and bool(local.ips)

    if local_ok and not any(_is_bogon(i) for i in local.ips):
        if refs_ok and not (set(local.ips) & {i for r in refs_ok for i in r.ips}):
            reasons.append("Local answer differs from references (may be CDN/geo-DNS; low concern)")
            return CensorshipVerdict("OK", 0.7, reasons)
        return CensorshipVerdict("OK", 0.9, ["Resolution healthy"])

    if local_ok and any(_is_bogon(i) for i in local.ips) and refs_ok:
        reasons.append(f"Local resolver returned non-routable address {local.ips} but references resolve normally")
        return CensorshipVerdict("POSSIBLE_CENSORSHIP", 0.85, reasons)

    if local.rcode in ("NXDOMAIN", "REFUSED", "SERVFAIL", "TIMEOUT"):
        if refs_ok:
            reasons.append(f"Local resolver gave {local.rcode} while {len(refs_ok)} reference resolver(s) resolved the name")
            conf = 0.8 if local.rcode in ("NXDOMAIN", "REFUSED") else 0.6
            return CensorshipVerdict("POSSIBLE_CENSORSHIP", conf, reasons)
        if local.rcode == "NXDOMAIN" and (refs_nx or not references):
            return CensorshipVerdict("NONEXISTENT", 0.8, ["Domain does not exist according to all resolvers"])
        return CensorshipVerdict("DNS_FAILURE", 0.6, [f"Resolution failed ({local.rcode}) everywhere - likely an outage"])

    return CensorshipVerdict("UNKNOWN", 0.3, ["Insufficient evidence"])


def observe_live(domain: str, local_server: str, reference_servers: list[str], timeout: float = 3.0):
    """Collect live observations (requires network)."""
    from .dnswire import udp_query
    def _o(s):
        r = udp_query(s, domain, "A", timeout=timeout)
        return Observation(s, r["rcode"], r["ips"])
    return _o(local_server), [_o(s) for s in reference_servers]


# ----------------------------------------------------------------------------------------------
# Resolver comparison as a *risk signal* (not only context).
# The same name is resolved through several independent resolvers; disagreement that cannot be
# explained by CDN/geo-DNS is evidence of manipulation (hijack, poisoning, injected block pages).
# The signal is deliberately modest - it is fused with the other detectors, never decides alone.
# ----------------------------------------------------------------------------------------------
@dataclass
class ResolverComparison:
    score: float                       # 0..1 suspicion from resolver disagreement
    reasons: list[str]
    observations: list[Observation]

    def to_dict(self) -> dict:
        return {"score": self.score, "reasons": self.reasons,
                "observations": [{"resolver": o.resolver, "rcode": o.rcode, "ips": o.ips} for o in self.observations]}


def _net24(ip: str) -> str:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if a.version == 4:
        return str(ipaddress.ip_network(f"{ip}/24", strict=False))
    return str(ipaddress.ip_network(f"{ip}/48", strict=False))


def compare_observations(obs: list[Observation]) -> ResolverComparison:
    """Score disagreement between resolver answers for one name."""
    answered = [o for o in obs if o.rcode not in ("TIMEOUT",)]
    if len(answered) < 2:
        return ResolverComparison(0.0, [], obs)                         # not enough evidence: fail open
    ok = [o for o in answered if o.rcode == "NOERROR" and o.ips]
    nx = [o for o in answered if o.rcode in ("NXDOMAIN", "REFUSED", "SERVFAIL")]
    reasons: list[str] = []
    score = 0.0

    bogus = [o for o in ok if any(_is_bogon(i) for i in o.ips)]
    clean = [o for o in ok if not any(_is_bogon(i) for i in o.ips)]
    if bogus and clean:
        score = max(score, 0.6)
        reasons.append(f"{', '.join(o.resolver for o in bogus)} returned a non-routable address while "
                       f"{len(clean)} other resolver(s) gave public answers (possible DNS manipulation)")
    if ok and nx:
        score = max(score, 0.4)
        reasons.append(f"Resolvers disagree on existence: {len(nx)} said {nx[0].rcode}, {len(ok)} resolved the name")
    if len(clean) >= 2:
        nets = [{_net24(i) for i in o.ips} for o in clean]
        common = set.intersection(*nets)
        if not common and not any(a & b for k, a in enumerate(nets) for b in nets[k + 1:]):
            score = max(score, 0.2)
            reasons.append("Every resolver returned a different, non-overlapping address set "
                           "(often CDN/geo-DNS - low weight)")
    return ResolverComparison(round(score, 3), reasons, obs)


class ResolverComparator:
    """Query a name through several resolvers and compare. `query_fn` is injectable for tests/offline use."""

    def __init__(self, resolvers: list[str], timeout: float = 2.0, query_fn: Callable | None = None,
                 cache_size: int = 5000):
        self.resolvers, self.timeout = list(resolvers), timeout
        self.query_fn = query_fn
        self._cache: dict[str, ResolverComparison] = {}
        self._cache_size = cache_size

    def _query(self, server: str, domain: str) -> Observation:
        if self.query_fn is not None:
            return self.query_fn(server, domain)
        from .dnswire import udp_query
        r = udp_query(server, domain, "A", timeout=self.timeout)
        return Observation(server, r["rcode"], r["ips"])

    def check(self, domain: str) -> ResolverComparison:
        hit = self._cache.get(domain)
        if hit is not None:
            return hit
        res = compare_observations([self._query(s, domain) for s in self.resolvers])
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[domain] = res
        return res
