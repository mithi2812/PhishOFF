"""Dataset utilities.

`generate_synthetic()` builds a labelled corpus WITH deliberate class overlap/noise so the
metrics are not trivially 100%. It exists so the project runs end-to-end offline.
>>> For the final report, replace/augment with real data via `load_csv()`:
    benign: Tranco top-1M | phishing: PhishTank/OpenPhish | DGA: DGArchive/360netlab | WHOIS: RDAP
CSV schema: domain,label[,category,age_days,reg_length_days,days_to_expiry,privacy,nameservers,a_records,min_ttl,mx]
"""
from __future__ import annotations
import csv
import random
import string
from .features import DNSMetadata, SUSPICIOUS_TLDS, PHISH_KEYWORDS
from .typosquat import DEFAULT_BRANDS, HOMOGLYPHS
from .wordlist import WORDS as _WL
_WL_LIST = sorted(_WL)

WORDS = ("blue sky cloud river stone green home shop news photo music travel garden coffee book "
         "city mountain ocean tech data soft code web net online store market food health sport game "
         "video love life world global smart fast easy prime north south east west alpha delta nova "
         "pixel studio design media group labs works hub zone point link base box bright solid").split()
BENIGN_TLDS = ["com"] * 10 + ["org"] * 3 + ["net"] * 3 + ["io", "co", "in", "co.uk", "edu", "gov", "info", "app", "dev"]
MAL_TLDS = list(SUSPICIOUS_TLDS) * 2 + ["com", "net", "org", "info", "biz", "online", "site"]


def _rand(chars, n):
    return "".join(random.choice(chars) for _ in range(n))


def _benign(rng: random.Random):
    w = lambda: rng.choice(_WL_LIST if rng.random() < 0.6 else WORDS)
    r = rng.random()
    if r < 0.30:
        name = w() + w()
    elif r < 0.45:
        name = w()
    elif r < 0.60:
        name = w() + "-" + w()
    elif r < 0.72:
        name = "-".join(w() for _ in range(rng.randint(3, 4)))
    elif r < 0.82:
        name = w() + w() + w()
    elif r < 0.90:
        name = w() + str(rng.randint(1, 2025))
    elif r < 0.95:
        name = _rand(string.ascii_lowercase, rng.randint(3, 5))   # short acronym-like brands
    else:
        name = rng.choice(DEFAULT_BRANDS)
    d = f"{name}.{rng.choice(BENIGN_TLDS)}"
    if rng.random() < 0.25:
        d = rng.choice(["www", "mail", "blog", "shop", "api", "cdn", "support", "login"]) + "." + d
    return d, "benign"


def _dga(rng: random.Random):
    r = rng.random()
    if r < 0.45:
        name = _rand(string.ascii_lowercase, rng.randint(8, 20))
    elif r < 0.65:
        name = _rand(string.ascii_lowercase + string.digits, rng.randint(10, 24))
    elif r < 0.85:  # dictionary-DGA: harder, overlaps with benign
        name = "".join(rng.choice(WORDS) for _ in range(rng.randint(2, 3)))
    else:
        name = _rand("bcdfghjklmnpqrstvwxz", rng.randint(7, 14))
    return f"{name}.{rng.choice(MAL_TLDS)}", "dga"


def _phish(rng: random.Random):
    brand = rng.choice(DEFAULT_BRANDS)
    r = rng.random()
    if r < 0.3:
        name = f"{brand}-{rng.choice(PHISH_KEYWORDS)}"
    elif r < 0.5:
        name = f"{rng.choice(PHISH_KEYWORDS)}{brand}"
    elif r < 0.7:  # leet
        name = brand
        for k, v in HOMOGLYPHS.items():
            if len(k) == 1 and k.isdigit() and v in name and rng.random() < 0.5:
                name = name.replace(v, k, 1)
        if name == brand:
            name = brand + rng.choice("0123456789")
    elif r < 0.85:  # edit typo
        i = rng.randrange(len(brand))
        name = brand[:i] + rng.choice(string.ascii_lowercase) + brand[i + 1:]
    else:
        name = f"{brand}.{rng.choice(PHISH_KEYWORDS)}-{_rand(string.ascii_lowercase, 5)}"
    d = f"{name}.{rng.choice(MAL_TLDS)}"
    if rng.random() < 0.3:
        d = f"{brand}.{rng.choice(['secure', 'login', 'accounts'])}." + d
    return d, "phishing"


def _meta(rng: random.Random, malicious: bool) -> DNSMetadata:
    # Noisy distributions with real overlap (old compromised domains, brand-new legit sites).
    if malicious:
        old = rng.random() < 0.12
        age = rng.uniform(365, 3000) if old else rng.expovariate(1 / 25)
        reg_len = rng.choice([365] * 8 + [730, 1095])
        priv = rng.random() < 0.7
        ns, a = rng.choice([1, 2, 2, 2, 3]), rng.choice([1, 1, 1, 2, 4])
        ttl = rng.choice([30, 60, 60, 120, 300, 300, 3600])
        mx = rng.random() < 0.15
    else:
        new = rng.random() < 0.08
        age = rng.uniform(1, 60) if new else rng.uniform(300, 9000)
        reg_len = rng.choice([365] * 4 + [730, 1095, 1825, 3650])
        priv = rng.random() < 0.3
        ns, a = rng.choice([2, 2, 2, 3, 4, 4]), rng.choice([1, 2, 2, 4, 8])
        ttl = rng.choice([60, 300, 300, 3600, 3600, 14400, 86400])
        mx = rng.random() < 0.7
    return DNSMetadata(age, reg_len, max(reg_len - age % 365, 1), None, priv, ns, a, ttl, mx)


def generate_synthetic(n: int = 6000, seed: int = 42, mal_ratio: float = 0.5, meta_coverage: float = 0.8):
    """Return list of (domain, label[0/1], category, DNSMetadata|None)."""
    rng = random.Random(seed)
    random.seed(seed)
    rows, seen = [], set()
    while len(rows) < n:
        if rng.random() < mal_ratio:
            d, cat = (_dga if rng.random() < 0.5 else _phish)(rng)
            lab = 1
        else:
            d, cat = _benign(rng)
            lab = 0
        if d in seen:
            continue
        seen.add(d)
        meta = _meta(rng, bool(lab)) if rng.random() < meta_coverage else None
        rows.append((d, lab, cat, meta))
    return rows


def load_csv(path: str):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            def g(k, cast=float):
                v = r.get(k)
                return cast(v) if v not in (None, "") else None
            meta = None
            if g("age_days") is not None:
                meta = DNSMetadata(g("age_days"), g("reg_length_days"), g("days_to_expiry"), None,
                                   bool(g("privacy", int)) if g("privacy") is not None else None,
                                   g("nameservers", int), g("a_records", int), g("min_ttl", int),
                                   bool(g("mx", int)) if g("mx") is not None else None)
            rows.append((r["domain"], int(r["label"]), r.get("category", ""), meta))
    return rows


def save_csv(rows, path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "label", "category", "age_days", "reg_length_days", "days_to_expiry",
                    "privacy", "nameservers", "a_records", "min_ttl", "mx"])
        for d, lab, cat, m in rows:
            if m:
                w.writerow([d, lab, cat, round(m.domain_age_days, 1), m.registration_length_days,
                            round(m.days_to_expiry, 1), int(bool(m.privacy_protected)), m.nameserver_count,
                            m.a_record_count, m.min_ttl, int(bool(m.mx_present))])
            else:
                w.writerow([d, lab, cat] + [""] * 8)
