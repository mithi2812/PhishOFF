"""Add abuse.ch malware domains (URLhaus + ThreatFox) to the combined dataset, optionally replacing CIC malware/spam.

  python scripts/add_abusech.py --urlhaus URLHAUS_csv.txt --threatfox THREATFOX_full.csv.zip --tranco TRANCO.zip
         [--base data/combined_real.csv] [--cic data/cic_dns2021.csv] [--replace-cic] [--n 12000]
         [--out data/combined_v2.csv]

Cleaning (abuse.ch rows -> category "malware", label 1)
  - URLs -> hostnames; IP addresses and invalid names dropped
  - ThreatFox: only domain/url IOCs, confidence >= 75, is_compromised != True (hacked legitimate sites removed)
  - names whose registrable domain is a Tranco top-100k site are dropped (github.com, googleusercontent.com, ...),
    except attacker-chosen subdomains on free hosting / dynamic-DNS platforms (PLATFORMS)
  - at most --per-group hostnames per registrable domain (per subdomain on PLATFORMS), so one campaign with hundreds
    of subdomains cannot dominate; then a random sample of --n names
Any name now in a malicious source is removed from the benign side, and metadata coverage is re-equalised across
classes (same rule as build_combined_dataset.py) so "metadata present" cannot act as a class shortcut.
"""
import argparse, csv, io, os, random, re, sys, zipfile
from collections import Counter, defaultdict
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phishoff.utils import normalize, is_valid_domain, registrable
from phishoff.features import PLATFORMS
from build_combined_dataset import HEADER, tranco_top

_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def host(value):
    h = urlsplit(value if "://" in value else "http://" + value).hostname or ""
    h = normalize(h)
    return h if h and not _IP.match(h) and is_valid_domain(h) else None


def urlhaus(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        rows = csv.reader(l for l in f if not l.startswith("#"))
        return [h for r in rows if len(r) > 2 and (h := host(r[2]))]


def threatfox(path):
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
        lines = (l for l in io.TextIOWrapper(fh, encoding="utf-8", errors="replace") if not l.startswith("#") and l.strip())
        out, why = [], Counter()
        for r in csv.reader(lines, skipinitialspace=True):
            if len(r) < 11 or r[3] not in ("domain", "url"):
                continue
            if r[10].strip().lower() == "true":
                why["compromised"] += 1; continue
            if not r[9].isdigit() or int(r[9]) < 75:
                why["low_confidence"] += 1; continue
            h = host(r[2])
            if h:
                out.append(h)
        return out, why


def group_key(h):
    reg = registrable(h)
    if reg in PLATFORMS:
        rest = h[: -len(reg) - 1]
        return rest.split(".")[-1] + "." + reg if rest else reg
    return reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urlhaus", required=True); ap.add_argument("--threatfox", required=True)
    ap.add_argument("--tranco", required=True); ap.add_argument("--tranco-top", type=int, default=100000)
    ap.add_argument("--base", default="data/combined_real.csv"); ap.add_argument("--cic", default="data/cic_dns2021.csv")
    ap.add_argument("--replace-cic", action="store_true", help="drop CIC-Bell-DNS-2021 malware and spam rows")
    ap.add_argument("--n", type=int, default=12000); ap.add_argument("--per-group", type=int, default=3)
    ap.add_argument("--out", default="data/combined_v2.csv"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    uh = urlhaus(a.urlhaus); tf, tf_drop = threatfox(a.threatfox)
    popular = set(tranco_top(a.tranco, a.tranco_top))
    cand, n_pop = list(dict.fromkeys(uh + tf)), 0
    kept = []
    for h in cand:
        reg = registrable(h)
        if (reg in popular or h in popular) and reg not in PLATFORMS:
            n_pop += 1; continue
        if h == reg and reg in PLATFORMS:
            continue
        kept.append(h)
    groups = defaultdict(list)
    for h in kept:
        groups[group_key(h)].append(h)
    capped = [h for g in groups.values() for h in rng.sample(g, min(len(g), a.per_group))]
    new = rng.sample(capped, min(a.n, len(capped)))

    with open(a.base, newline="") as f:
        base = list(csv.reader(f))[1:]
    with open(a.cic, newline="") as f:
        cic = {r["domain"] for r in csv.DictReader(f)}
    dropped_cic = 0
    if a.replace_cic:
        keep = [r for r in base if not (r[0] in cic and r[2] in ("malware", "spam"))]
        dropped_cic = len(base) - len(keep); base = keep
    rows = {r[0]: r for r in base if r[1] == "1"}
    for h in new:
        rows.setdefault(h, [h, "1", "malware"] + [""] * 8)
    malicious, n_overlap = set(rows), 0
    for r in base:
        if r[1] == "0":
            if r[0] in malicious:
                n_overlap += 1
            else:
                rows.setdefault(r[0], list(r))

    data = list(rows.values())          # re-equalise metadata coverage across classes
    has = lambda r: r[3] != ""
    cov = {lab: sum(has(r) for r in data if r[1] == lab) / max(sum(r[1] == lab for r in data), 1) for lab in ("0", "1")}
    target = min(cov.values())
    for lab in ("0", "1"):
        grp = [r for r in data if r[1] == lab]
        with_meta = [r for r in grp if has(r)]
        for r in rng.sample(with_meta, max(len(with_meta) - int(round(target * len(grp))), 0)):
            r[3:] = [""] * 8
    rng.shuffle(data)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEADER); w.writerows(data)

    print(f"URLhaus hostnames {len(uh):,} | ThreatFox hostnames {len(tf):,} (dropped: {dict(tf_drop)})")
    print(f"unique candidates {len(cand):,}; dropped as popular Tranco sites {n_pop:,}; kept {len(kept):,} in {len(groups):,} groups;"
          f" after cap of {a.per_group}/group {len(capped):,}; sampled {len(new):,}")
    print(f"CIC malware/spam rows dropped: {dropped_cic:,}; benign names removed for appearing in malicious lists: {n_overlap}")
    print(f"metadata coverage before equalising: benign {cov['0']:.1%}, malicious {cov['1']:.1%} -> {target:.1%}")
    print(f"wrote {a.out}: {len(data):,} rows {dict(Counter(r[2] for r in data))}")


if __name__ == "__main__":
    main()
