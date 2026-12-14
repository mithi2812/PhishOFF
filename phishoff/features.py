"""Lexical + DNS/WHOIS metadata feature extraction (lightweight, offline-capable)."""
from __future__ import annotations
import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional
from .utils import normalize, split_domain, shannon_entropy, VOWELS
from .wordlist import coverage

SUSPICIOUS_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "work",
                   "zip", "country", "support", "loan", "icu", "buzz", "monster"}
PHISH_KEYWORDS = ("login", "signin", "verify", "secure", "account", "update",
                  "banking", "confirm", "wallet", "password", "support",
                  "billing", "suspend", "unlock", "recover", "invoice", "free", "bonus")


@dataclass
class DNSMetadata:
    """Registration (WHOIS/RDAP) and DNS-behaviour metadata. Unknown = None."""
    domain_age_days: Optional[float] = None
    registration_length_days: Optional[float] = None
    days_to_expiry: Optional[float] = None
    registrar: Optional[str] = None
    privacy_protected: Optional[bool] = None
    nameserver_count: Optional[int] = None
    a_record_count: Optional[int] = None
    min_ttl: Optional[int] = None
    mx_present: Optional[bool] = None
    extra: dict = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.domain_age_days is not None


FEATURE_NAMES = [
    "length", "num_labels", "sub_depth", "label_length", "digit_ratio", "hyphen_count",
    "entropy", "label_entropy", "vowel_ratio", "max_consonant_run", "max_digit_run",
    "has_digit_letter_mix", "suspicious_tld", "keyword_hits", "is_punycode",
    "has_ip_like", "underscore_count", "word_coverage", "bigram_naturalness", "rare_bigram_ratio",
    # metadata features (imputed when unavailable)
    "meta_available", "age_days_log", "reg_length_days", "days_to_expiry",
    "privacy_protected", "nameserver_count", "a_record_count", "min_ttl_log",
    "mx_present",
]


def _max_run(s: str, pred) -> int:
    best = cur = 0
    for ch in s:
        if pred(ch):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


_BIGRAMS: dict | None = None
RARE_LOGP = -9.0     # log2 probability below which a letter pair counts as rare (~1 in 500)


def _bigram_scores(label: str) -> tuple[float, float]:
    """Mean letter-pair log2-probability under an English-word model (phishoff/bigrams.json), and the share of
    rare pairs. Random DGA strings score low / rare-heavy; natural names score high. Hyphens split segments."""
    global _BIGRAMS
    if _BIGRAMS is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bigrams.json")
        try:
            with open(path) as f:
                _BIGRAMS = json.load(f)["logp"]
        except (OSError, ValueError, KeyError):
            _BIGRAMS = {}
    if not _BIGRAMS:
        return -6.0, 0.0
    vals = []
    for seg in label.split("-"):
        seg = "".join("0" if c.isdigit() else c for c in seg if c.isalnum() and c.isascii())
        if not seg:
            continue
        s = "^" + seg + "$"
        vals += [_BIGRAMS.get(s[i:i + 2], -12.0) for i in range(len(s) - 1)]
    if not vals:
        return -6.0, 0.0
    return sum(vals) / len(vals), sum(v < RARE_LOGP for v in vals) / len(vals)


def lexical_features(domain: str) -> dict:
    d = normalize(domain)
    sub, label, suffix = split_domain(d)
    tld = suffix.split(".")[-1] if suffix else ""
    letters = [c for c in label if c.isalpha()]
    vowel_ratio = (sum(c in VOWELS for c in letters) / len(letters)) if letters else 0.0
    kw = sum(k in d for k in PHISH_KEYWORDS)
    nat, rare = _bigram_scores(label)
    return {
        "bigram_naturalness": nat,
        "rare_bigram_ratio": rare,
        "length": len(d),
        "num_labels": d.count(".") + 1,
        "sub_depth": (sub.count(".") + 1) if sub else 0,
        "label_length": len(label),
        "digit_ratio": sum(c.isdigit() for c in d) / max(len(d), 1),
        "hyphen_count": d.count("-"),
        "entropy": shannon_entropy(d),
        "label_entropy": shannon_entropy(label),
        "vowel_ratio": vowel_ratio,
        "max_consonant_run": _max_run(label, lambda c: c.isalpha() and c not in VOWELS),
        "max_digit_run": _max_run(label, str.isdigit),
        "has_digit_letter_mix": int(any(c.isdigit() for c in label) and any(c.isalpha() for c in label)),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "keyword_hits": kw,
        "is_punycode": int("xn--" in d),
        "has_ip_like": int(sum(c.isdigit() for c in label) >= 8 and "-" in label),
        "underscore_count": d.count("_"),
        "word_coverage": min(coverage(label.replace("-", "")), 1.0) if "-" not in label else sum(coverage(p) * len(p) for p in label.split("-")) / max(len(label.replace("-", "")), 1),
    }


# Neutral imputation values used when metadata is unavailable (keeps model usable offline).
_IMPUTE = {"age_days_log": 7.0, "reg_length_days": 365.0, "days_to_expiry": 180.0,
           "privacy_protected": 0.0, "nameserver_count": 2.0, "a_record_count": 1.0,
           "min_ttl_log": 5.7, "mx_present": 0.0}


def metadata_features(meta: Optional[DNSMetadata]) -> dict:
    if meta is None or not meta.available:
        return {"meta_available": 0, **_IMPUTE}
    return {
        "meta_available": 1,
        "age_days_log": math.log1p(max(meta.domain_age_days, 0)),
        "reg_length_days": meta.registration_length_days if meta.registration_length_days is not None else _IMPUTE["reg_length_days"],
        "days_to_expiry": meta.days_to_expiry if meta.days_to_expiry is not None else _IMPUTE["days_to_expiry"],
        "privacy_protected": float(bool(meta.privacy_protected)),
        "nameserver_count": meta.nameserver_count if meta.nameserver_count is not None else _IMPUTE["nameserver_count"],
        "a_record_count": meta.a_record_count if meta.a_record_count is not None else _IMPUTE["a_record_count"],
        "min_ttl_log": math.log1p(meta.min_ttl) if meta.min_ttl is not None else _IMPUTE["min_ttl_log"],
        "mx_present": float(bool(meta.mx_present)),
    }


# Free hosting / dynamic-DNS / shared platforms: the registrable domain is benign, the subdomain is user-chosen.
PLATFORMS = {"duckdns.org", "ddns.net", "no-ip.org", "hopto.org", "zapto.org", "sytes.net", "serveo.net",
             "workers.dev", "pages.dev", "r2.dev", "vercel.app", "netlify.app", "web.app", "firebaseapp.com",
             "github.io", "glitch.me", "ngrok.io", "ngrok-free.app", "trycloudflare.com", "herokuapp.com",
             "onrender.com", "repl.co", "replit.dev", "blogspot.com", "weebly.com", "wixsite.com", "000webhostapp.com",
             "in.net", "co.com", "us.com", "uk.com", "eu.com", "br.com", "cn.com", "ru.com", "sa.com", "za.com",
             "azurewebsites.net", "cloudfront.net", "appspot.com", "translate.goog"}
BRAND_FEATURE_NAMES = ["typo_score", "brand_in_subdomain", "on_platform"]
_TYPO = None


def brand_features(domain: str) -> dict:
    """Typosquat/combosquat score against the protected-brand list, and shared-platform hosting."""
    global _TYPO
    if _TYPO is None:
        from .typosquat import TypoSquatDetector, DEFAULT_BRANDS
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "brands.txt")
        brands = list(DEFAULT_BRANDS)
        if os.path.exists(path):
            with open(path) as f:
                brands += [l.strip().lower() for l in f if l.strip() and not l.startswith("#")]
        _TYPO = TypoSquatDetector(list(dict.fromkeys(brands)))
    d = normalize(domain)
    sub, label, suffix = split_domain(d)
    r = _TYPO.analyze(d)
    return {"typo_score": r.score,
            "brand_in_subdomain": float(any("brand in subdomain" in t for t in r.techniques)),
            "on_platform": float(f"{label}.{suffix}" in PLATFORMS and bool(sub))}


def extract(domain: str, meta: Optional[DNSMetadata] = None) -> dict:
    return {**lexical_features(domain), **metadata_features(meta)}


def vectorize(domain: str, meta: Optional[DNSMetadata] = None, names: Optional[list] = None) -> list[float]:
    """`names` = the feature order a trained model expects (older models use a shorter list)."""
    f = extract(domain, meta)
    return [float(f[n]) for n in (names or FEATURE_NAMES)]
