"""Dynamic risk scoring: fuse ML probability, phishing/typosquat, tunneling, WHOIS metadata and
resolver-comparison signals into one 0-100 risk score + action + confidence + ranked reasons."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np

# Weights express how much each independent detector is trusted (noisy-OR fusion).
DEFAULT_WEIGHTS = {"ml": 0.95, "typosquat": 0.90, "tunneling": 0.95, "metadata": 0.60, "resolver": 0.50}


@dataclass
class Policy:
    block_threshold: float = 0.60     # risk >= -> BLOCK (RPZ)
    monitor_threshold: float = 0.35   # risk >= -> ALLOW but flagged/logged
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))


@dataclass
class Reason:
    source: str       # rpz | list | ml | typosquat | tunneling | metadata (WHOIS) | resolver
    text: str
    weight: float     # contribution strength 0..1

    def __str__(self):
        return f"[{self.source}] {self.text}"


@dataclass
class Verdict:
    domain: str
    risk: float                      # 0..1
    action: str                      # ALLOW | MONITOR | BLOCK
    category: str                    # benign | phishing | typosquatting | dga/malware | tunneling | suspicious
    components: dict
    reasons: list[Reason]
    latency_ms: float = 0.0
    censorship: dict | None = None
    confidence: float = 0.0          # 0..1 - how certain the engine is about `action`
    resolver: dict | None = None     # resolver-comparison evidence, when enabled

    @property
    def risk_score(self) -> int:
        return round(self.risk * 100)

    @property
    def confidence_level(self) -> str:
        return "high" if self.confidence >= 0.85 else "medium" if self.confidence >= 0.65 else "low"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["risk_score"] = self.risk_score
        d["confidence_level"] = self.confidence_level
        d["reasons"] = [str(r) for r in self.reasons]
        return d


def metadata_signal(meta) -> tuple[float, list[Reason]]:
    """Rule-based registration signals (complements the RF, gives crisp explanations)."""
    if meta is None or not meta.available:
        return 0.0, []
    s, rs = 0.0, []
    if meta.domain_age_days < 7:
        s += 0.5; rs.append(Reason("metadata", f"Domain registered only {meta.domain_age_days:.0f} day(s) ago", 0.5))
    elif meta.domain_age_days < 30:
        s += 0.3; rs.append(Reason("metadata", f"Newly registered domain ({meta.domain_age_days:.0f} days old)", 0.3))
    elif meta.domain_age_days < 90:
        s += 0.1
    if meta.registration_length_days is not None and meta.registration_length_days <= 366 and meta.domain_age_days < 90:
        s += 0.1; rs.append(Reason("metadata", "Minimum-length (1-year) registration", 0.1))
    if meta.privacy_protected and meta.domain_age_days < 90:
        s += 0.1; rs.append(Reason("metadata", "WHOIS privacy on a young domain", 0.1))
    if meta.min_ttl is not None and meta.min_ttl <= 60 and meta.a_record_count and meta.a_record_count >= 4:
        s += 0.15; rs.append(Reason("metadata", "Low TTL with many A records (fast-flux pattern)", 0.15))
    return min(s, 1.0), rs


def align_ml(ml_p, threshold: float, policy: Policy):
    """Map the classifier probability onto the fusion scale so that ml_p == the classifier's own validated decision
    threshold lands exactly on policy.block_threshold after weighting. Piecewise linear and monotonic; scores below
    the MONITOR point are left unchanged, so only the MONITOR..BLOCK band is re-aligned.
    Without this a model tuned to block at p >= 0.48 would need p >= 0.63 to block on its own."""
    w = policy.weights["ml"]
    knee, low = min(policy.block_threshold / w, 1.0), min(policy.monitor_threshold / w, 1.0)
    t = min(max(threshold, 1e-6), 1 - 1e-6)
    xs, ys = ([0.0, low, t, 1.0], [0.0, low, knee, 1.0]) if low < t and low < knee else ([0.0, t, 1.0], [0.0, knee, 1.0])
    out = np.interp(np.clip(ml_p, 0.0, 1.0), xs, ys)
    return float(out) if np.ndim(out) == 0 else out


def fuse(ml_p: float, typo: float, tunnel: float, meta: float, weights: dict, resolver: float = 0.0) -> float:
    """Noisy-OR: any strong, independent detector can raise risk; agreement raises it further."""
    keep = 1.0
    for v, w in ((ml_p, weights["ml"]), (typo, weights["typosquat"]),
                 (tunnel, weights["tunneling"]), (meta, weights["metadata"]),
                 (resolver, weights.get("resolver", 0.5))):
        keep = keep * (1.0 - np.clip(v, 0.0, 1.0) * w)
    out = 1.0 - keep
    return float(out) if np.ndim(out) == 0 else out


def categorize(ml_p: float, typo: float, tunnel: float, risk: float, policy: Policy, ml_threshold: float = 0.5) -> str:
    if risk < policy.monitor_threshold:
        return "benign"
    if tunnel >= 0.5 and tunnel >= typo:
        return "tunneling"
    if typo >= 0.6 and typo >= ml_p * 0.6:
        return "typosquatting/phishing"
    if ml_p >= ml_threshold:
        return "dga/malware"
    return "suspicious"


def decide(risk: float, policy: Policy) -> str:
    if risk >= policy.block_threshold:
        return "BLOCK"
    if risk >= policy.monitor_threshold:
        return "MONITOR"
    return "ALLOW"


def confidence(action: str, risk: float, ml_p: float, typo: float, tunnel: float, policy: Policy) -> float:
    """Confidence in the chosen action, 0..1.

    Two parts, averaged:
      * margin   - how far the fused risk sits from the nearest decision threshold
                   (a 0.97 BLOCK is surer than a 0.61 BLOCK; MONITOR is uncertain by design)
      * evidence - how strongly the detectors agree with the action. The Random Forest probability is the
                   average vote of its trees, so for ALLOW it is the share of trees voting benign; for
                   BLOCK/MONITOR the strongest of the RF vote and the rule-based detectors counts.
    """
    b, m = policy.block_threshold, policy.monitor_threshold
    if action == "BLOCK":
        margin = (risk - b) / max(1 - b, 1e-6)
        evidence = max(ml_p, typo, tunnel)
    elif action == "ALLOW":
        margin = (m - risk) / max(m, 1e-6)
        evidence = (1 - ml_p) * (1 - max(typo, tunnel))
    else:  # MONITOR sits between thresholds: confidence peaks mid-band, never high
        half = (b - m) / 2
        margin = 0.5 * (1 - abs(risk - (m + half)) / max(half, 1e-6))
        evidence = 0.5
    margin = min(max(margin, 0.0), 1.0)
    return round(min(max(0.5 * (0.5 + 0.5 * margin) + 0.5 * evidence, 0.0), 1.0), 3)
