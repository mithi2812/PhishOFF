"""Build the PhishOff dashboard (single self-contained HTML page) from verdict log records.

Used by `python main.py dashboard` (static report) and `python main.py web` (live page with a domain checker).
All aggregation happens here; the page template (phishoff/web/dashboard_template.html) only renders the payload.
"""
from __future__ import annotations
import collections
import json
import os
import re
import time

from . import __version__

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "dashboard_template.html")

FEATURE_LABELS = {
    "suspicious_tld": "TLD reputation", "word_coverage": "Dictionary-word coverage",
    "age_days_log": "Domain age (WHOIS)", "mx_present": "Mail (MX) records", "max_consonant_run": "Consonant runs",
    "nameserver_count": "Nameserver count", "min_ttl_log": "DNS TTL", "keyword_hits": "Phishing keywords",
    "label_length": "Label length", "vowel_ratio": "Vowel/consonant balance", "entropy": "Character entropy",
    "label_entropy": "Label entropy", "privacy_protected": "WHOIS privacy", "reg_length_days": "Registration length (WHOIS)",
    "days_to_expiry": "Days to expiry (WHOIS)", "digit_ratio": "Digit ratio", "hyphen_count": "Hyphens",
    "length": "Name length", "num_labels": "Label count", "sub_depth": "Subdomain depth",
    "a_record_count": "A-record count", "meta_available": "WHOIS available", "max_digit_run": "Digit runs",
    "has_digit_letter_mix": "Digit/letter mixing", "is_punycode": "Punycode", "has_ip_like": "IP-like label",
    "underscore_count": "Underscores",
}

_GENERALISE = [
    (re.compile(r"^'[^']+' mimics '[^']+' via look-alike characters$"), "Brand spelled with look-alike characters"),
    (re.compile(r"^'[^']+' is \d edits? (away )?from '[^']+'$"), "Near-miss brand spelling (edit distance)"),
    (re.compile(r"^'[^']+' matches a generated (.+) variant of '[^']+'$"), r"Generated typo variant: \1"),
    (re.compile(r"^'[^']+' combines a (.+) variant of '[^']+' with extra words$"), r"Typo variant plus extra words: \1"),
    (re.compile(r"^Registrable name embeds brand .*"), "Brand name plus extra words (combosquatting)"),
    (re.compile(r"^Brand '[^']+' appears in subdomain.*"), "Brand placed in subdomain of an unrelated domain"),
    (re.compile(r"^Brand look-alike on high-abuse TLD.*"), "Brand look-alike on a high-abuse TLD"),
    (re.compile(r"^Domain registered only .*"), "Registered in the last 7 days (WHOIS)"),
    (re.compile(r"^Newly registered domain.*"), "Registered in the last 30 days (WHOIS)"),
    (re.compile(r"^Listed in RPZ policy zone '([^']+)'.*"), r"Listed in RPZ zone '\1'"),
    (re.compile(r".*returned a non-routable address.*"), "A resolver returned a non-routable address"),
    (re.compile(r"^Resolvers disagree on existence.*"), "Resolvers disagree on whether the name exists"),
    (re.compile(r"^Every resolver returned a different.*"), "Resolvers returned non-overlapping answers"),
]
_BRAND_RE = re.compile(r"[Bb]rand '([^']+)'|mimics '([^']+)'|from '([^']+)'|variant of '([^']+)'|edits? from '([^']+)'")


def _split(reason: str) -> tuple[str, str]:
    m = re.match(r"^\[([^\]]+)\]\s*(.*)$", reason or "")
    return (m.group(1), m.group(2)) if m else ("", reason or "")


def _generalise(text: str) -> str:
    for rx, rep in _GENERALISE:
        if rx.match(text):
            return rx.sub(rep, text)
    return text


def load_log(path: str) -> list[dict]:
    recs = []
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                r.setdefault("confidence", 0.0)
                r.setdefault("components", {})
                r.setdefault("reasons", [])
                recs.append(r)
    return recs


def load_metrics(base: str) -> dict | None:
    p = os.path.join(base, "models", "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _period(recs: list[dict]) -> str:
    ts = sorted(r["ts"] for r in recs if r.get("ts"))
    if not ts:
        return ""
    a, b = ts[0], ts[-1]
    if a[:10] == b[:10]:
        return f"on {a[:10]} between {a[11:16]} and {b[11:16]}"
    return f"from {a[:10]} to {b[:10]}"


def build_payload(recs: list[dict], metrics: dict | None = None, policy=None, live: bool = False,
                  whois_enabled: bool | None = None, resolver_enabled: bool | None = None) -> dict:
    block_t = round((policy.block_threshold if policy else 0.60) * 100)
    mon_t = round((policy.monitor_threshold if policy else 0.35) * 100)
    acts = collections.Counter(r["action"] for r in recs)
    flagged = [r for r in recs if r["action"] != "ALLOW"]

    cats = collections.Counter(r["category"] for r in recs if r["action"] == "BLOCK")
    sig = collections.Counter()
    brands = collections.Counter()
    for r in flagged:
        seen_b = set()
        for x in r["reasons"]:
            _, text = _split(x)
            if text and text != "No suspicious indicators found":
                sig[_generalise(text)] += 1
            for m in _BRAND_RE.finditer(text):
                b = next(g for g in m.groups() if g)
                seen_b.add(b.lower())
        for b in seen_b:
            brands[b] += 1

    def comp(r, k):
        return float(r.get("components", {}).get(k, 0) or 0)

    if whois_enabled is None:
        whois_enabled = any(comp(r, "metadata") > 0 for r in recs)
    if resolver_enabled is None:
        resolver_enabled = any("resolver" in r.get("components", {}) for r in recs)
    layers = [
        {"name": "RPZ policy zones", "hint": "known-bad feeds, checked first", "enabled": True,
         "count": sum(1 for r in flagged if r["category"].startswith("rpz") or r["category"] == "blocklist")},
        {"name": "Random Forest", "hint": "model probability of 0.5 or more", "enabled": True,
         "count": sum(1 for r in flagged if comp(r, "ml") >= 0.5)},
        {"name": "String similarity", "hint": "edit distance, homoglyphs, generated variants", "enabled": True,
         "count": sum(1 for r in flagged if comp(r, "typosquat") >= 0.5)},
        {"name": "WHOIS metadata", "hint": "new, short-lived or privacy-protected" if whois_enabled else "start with --whois to enable",
         "enabled": bool(whois_enabled), "count": sum(1 for r in flagged if comp(r, "metadata") >= 0.3)},
        {"name": "Tunneling detection", "hint": "encoded, high-entropy query names", "enabled": True,
         "count": sum(1 for r in flagged if comp(r, "tunneling") >= 0.5)},
        {"name": "Resolver comparison", "hint": "answers differ across resolvers" if resolver_enabled else "start with --resolvers to enable",
         "enabled": bool(resolver_enabled), "count": sum(1 for r in flagged if comp(r, "resolver") >= 0.4)},
    ]

    hist = [0] * 10
    for r in recs:
        hist[min(int(r["risk"]) // 10, 9)] += 1

    best: dict[str, dict] = {}
    for r in flagged:
        if r["domain"] not in best or r["risk"] > best[r["domain"]]["risk"]:
            best[r["domain"]] = r
    threats = sorted(best.values(), key=lambda r: (-r["risk"], -r.get("confidence", 0)))[:50]
    allowed = [r for r in recs if r["action"] == "ALLOW"][-15:][::-1]

    def slim(r):
        return {"domain": r["domain"], "action": r["action"], "risk": int(r["risk"]),
                "confidence": round(float(r.get("confidence", 0)), 3), "category": r["category"],
                "reasons": r["reasons"][:3]}

    lat = [r["latency_ms"] for r in recs if isinstance(r.get("latency_ms"), (int, float)) and r["latency_ms"] > 0]
    model = None
    if metrics:
        model = {k: metrics.get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate", "n_test")}
        model["features"] = [[FEATURE_LABELS.get(n, n.replace("_", " ")), round(float(v), 4)]
                             for n, v in metrics.get("top_features", [])[:8]]
        model["note"] = metrics.get("note") or (
            "Measured on PhishOff's synthetic held-out set. This shows the pipeline works; retrain and evaluate on "
            "real feeds (Tranco, PhishTank, URLhaus) before quoting accuracy.")

    return {
        "version": __version__, "generated": time.strftime("%d %b %Y, %H:%M"), "live": live,
        "total": len(recs), "distinct": len({r["domain"] for r in recs}),
        "counts": {k: acts.get(k, 0) for k in ("BLOCK", "MONITOR", "ALLOW")},
        "period": _period(recs),
        "avg_latency_ms": round(sum(lat) / len(lat), 2) if lat else None,
        "blocked_categories": cats.most_common(8), "signals": sig.most_common(8), "brands": brands.most_common(16),
        "layers": layers, "hist": hist, "threats": [slim(r) for r in threats], "allowed": [slim(r) for r in allowed],
        "policy": {"block": block_t, "monitor": mon_t}, "model": model,
    }


def render(payload: dict) -> str:
    with open(TEMPLATE, encoding="utf-8") as f:
        page = f.read()
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return page.replace("__PHISHOFF_DATA__", data)


def write(payload: dict, out: str) -> str:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(render(payload))
    return out
