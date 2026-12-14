"""PhishOff engine: the coordinated, lightweight DNS filtering workflow.

query -> (1) RPZ policy zones (known-malicious feeds / passthru) + static lists  - first line of defence
      -> (2) lexical features (+ cached WHOIS/RDAP & DNS metadata)
      -> (3) Random Forest probability (+ per-prediction feature attribution)
      -> (4) string-similarity phishing rules (Levenshtein, homoglyphs, generated variants)
      -> (5) tunneling monitor
      -> (6) optional resolver comparison (disagreement across independent resolvers)
      -> (7) dynamic risk fusion + confidence score + explainable reasons -> policy action
      -> (8) RPZ enforcement (blocked names are written back to an RPZ zone)
      -> (9) optional censorship-awareness context
"""
from __future__ import annotations
import os
import time
from dataclasses import replace
from collections import OrderedDict
from .features import DNSMetadata
from .model import DomainClassifier
from .typosquat import TypoSquatDetector
from .tunneling import TunnelMonitor
from .risk import (Policy, Reason, Verdict, metadata_signal, align_ml, fuse, categorize, decide, confidence)
from .rpz import RPZWriter, RPZPolicy
from .utils import normalize, registrable, is_valid_domain
from . import censorship

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read_list(path: str) -> set[str]:
    if not path or not os.path.exists(path):
        return set()
    with open(path) as f:
        return {l.strip().lower() for l in f if l.strip() and not l.startswith("#")}


class PhishOff:
    def __init__(self, model_path: str | None = None, metadata_provider=None, policy: Policy | None = None,
                 allowlist: str | None = None, blocklist: str | None = None, brands: str | None = None,
                 rpz: RPZWriter | None = None, cache_size: int = 20000,
                 rpz_feeds: str | None = None, resolver_checker=None):
        model_path = model_path or os.path.join(BASE, "models", "phishoff_rf.joblib")
        self.clf = DomainClassifier.load(model_path)
        self.meta_provider = metadata_provider
        self.policy = policy or Policy()
        self.allow = _read_list(allowlist or os.path.join(BASE, "data", "allowlist.txt"))
        self.block = _read_list(blocklist or os.path.join(BASE, "data", "blocklist.txt"))
        bpath = brands or os.path.join(BASE, "data", "brands.txt")
        self.typo = TypoSquatDetector.from_file(bpath) if os.path.exists(bpath) else TypoSquatDetector()
        self.tunnel = TunnelMonitor()
        self.rpz = rpz or RPZWriter()
        # RPZ policy zones = first line of defence (known-bad feeds, passthru rules)
        self.rpz_policy = RPZPolicy.from_dir(rpz_feeds if rpz_feeds is not None else os.path.join(BASE, "rpz", "feeds"))
        self.resolver_checker = resolver_checker      # censorship.ResolverComparator or None
        self._cache: OrderedDict[str, Verdict] = OrderedDict()
        self._cache_size = cache_size
        self.stats = {"queries": 0, "blocked": 0, "monitored": 0, "cache_hits": 0, "rpz_hits": 0}

    # ------------------------------------------------------------------
    def analyze(self, domain: str, qtype: str = "A", meta: DNSMetadata | None = None,
                enforce: bool = True) -> Verdict:
        t0 = time.perf_counter()
        d = normalize(domain)
        self.stats["queries"] += 1
        if not is_valid_domain(d):
            return Verdict(d, 0.0, "ALLOW", "invalid", {}, [Reason("list", "Not a valid hostname - ignored", 0)],
                           confidence=1.0)
        reg = registrable(d)

        # (1) RPZ policy zones - first line of defence; answered before any ML runs
        hit = self.rpz_policy.match(d)
        if hit is not None:
            act, zone, name = hit
            self.stats["rpz_hits"] += 1
            if act in ("BLOCK", "DROP"):
                v = Verdict(d, 1.0, "BLOCK", "rpz/known-malicious", {"rpz": 1.0},
                            [Reason("rpz", f"Listed in RPZ policy zone '{zone}' ({name})", 1.0)], confidence=0.99)
                return self._finish(v, reg, t0, enforce=False, cache=False)   # already in a zone - no write-back
            v = Verdict(d, 0.0, "ALLOW", "rpz/passthru", {"rpz": 0.0},
                        [Reason("rpz", f"RPZ passthru rule in '{zone}' ({name})", 0)], confidence=0.99)
            return self._finish(v, reg, t0, enforce, cache=False)

        # Tunneling is stateful & per-query -> never cached.
        tun = self.tunnel.observe(d, qtype)

        cached = self._cache.get(reg)
        if cached is not None and tun.score < 0.3:
            self._cache.move_to_end(reg)
            self.stats["cache_hits"] += 1
            if cached.action == "BLOCK":
                self.stats["blocked"] += 1
            elif cached.action == "MONITOR":
                self.stats["monitored"] += 1
            return cached if cached.domain == d else replace(cached, domain=d, latency_ms=0.0)

        reasons: list[Reason] = []
        if reg in self.block or d in self.block:
            v = Verdict(d, 1.0, "BLOCK", "blocklist", {"list": 1.0}, [Reason("list", "Matched static blocklist", 1.0)],
                        confidence=0.99)
            return self._finish(v, reg, t0, enforce, cache=True)
        allowed = reg in self.allow

        # (2) metadata (cached RDAP lookup, fails open)
        if meta is None and self.meta_provider is not None and not allowed:
            meta = self.meta_provider.lookup(d)

        # (3)-(4)
        if allowed:
            ml_p, ty_score, meta_s = 0.0, 0.0, 0.0
            reasons.append(Reason("list", "Registrable domain is on the allowlist", 0))
        else:
            ml_p = self.clf.predict_proba(d, meta)
            contribs = self.clf.explain(d, meta, top_k=4)[2] if ml_p >= 0.3 else []   # explain only when suspicious
            typo = self.typo.analyze(d)
            ty_score = typo.score
            meta_s, meta_reasons = metadata_signal(meta)
            if ml_p >= 0.3:
                for _, c, txt in contribs:
                    if c > 0:
                        reasons.append(Reason("ml", txt, round(c, 3)))
            for t in typo.reasons:
                reasons.append(Reason("typosquat", t, typo.score))
            reasons += meta_reasons
        for t in tun.reasons:
            reasons.append(Reason("tunneling", t, tun.score))

        # (6) resolver comparison (optional, network) - fails open when resolvers do not answer
        res_s, res_info = 0.0, None
        if self.resolver_checker is not None and not allowed:
            rc = self.resolver_checker.check(d)
            res_s, res_info = rc.score, rc.to_dict()
            for t in rc.reasons:
                reasons.append(Reason("resolver", t, rc.score))

        # (7) fusion + confidence
        thr = getattr(self.clf, "threshold", 0.5)
        risk = fuse(align_ml(ml_p, thr, self.policy), ty_score, tun.score, meta_s, self.policy.weights, res_s)
        action = decide(risk, self.policy)
        cat = categorize(ml_p, ty_score, tun.score, risk, self.policy, ml_threshold=thr)
        if cat == "suspicious" and res_s >= 0.4 and res_s >= max(ml_p, ty_score):
            cat = "resolver-anomaly"
        reasons.sort(key=lambda r: -r.weight)
        if not reasons:
            reasons.append(Reason("ml", "No suspicious indicators found", 0))
        comps = {"ml": round(ml_p, 4), "typosquat": round(ty_score, 4),
                 "tunneling": round(tun.score, 4), "metadata": round(meta_s, 4)}
        if self.resolver_checker is not None:
            comps["resolver"] = round(res_s, 4)
        v = Verdict(d, round(risk, 4), action, cat, comps, reasons,
                    confidence=confidence(action, risk, ml_p, ty_score, tun.score, self.policy),
                    resolver=res_info)
        return self._finish(v, reg, t0, enforce, cache=tun.score < 0.3)

    def _finish(self, v: Verdict, reg: str, t0: float, enforce: bool, cache: bool) -> Verdict:
        v.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        if v.action == "BLOCK":
            self.stats["blocked"] += 1
            if enforce:
                self.rpz.add(v.domain, v.risk, v.category, "; ".join(str(r) for r in v.reasons[:2]))
        elif v.action == "MONITOR":
            self.stats["monitored"] += 1
        if cache:
            self._cache[reg] = v
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return v

    # ------------------------------------------------------------------
    def with_censorship_context(self, v: Verdict, local: censorship.Observation,
                                references: list[censorship.Observation]) -> Verdict:
        cv = censorship.assess(local, references, security_flagged=(v.action == "BLOCK"))
        v.censorship = {"cause": cv.cause, "confidence": cv.confidence, "reasons": cv.reasons}
        return v

    def export_rpz(self, path: str = "rpz/phishoff.rpz") -> str:
        return self.rpz.write(path)
