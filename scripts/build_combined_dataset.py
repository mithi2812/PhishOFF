"""Build one real-world training CSV from several public sources, reading archives directly (no extraction).

  python scripts/build_combined_dataset.py --tranco TRANCO.zip --dga DGA.zip --openphish feed.txt
         [--cic data/cic_dns2021.csv] [--out data/combined_real.csv] [--benign 20000] [--dga-n 15000]

Sources -> categories
  Tranco top-1M (random sample from the top 100k)  -> benign
  DGA list (family<TAB>domain<TAB>...), sampled across families -> dga
  OpenPhish feed (URLs -> hostnames)               -> phishing
  --blocklist files (one domain per line, # comments) -> phishing; entries that are themselves Tranco top-100k sites are dropped
  CIC-Bell-DNS-2021 (already converted, keeps its WHOIS/DNS metadata) -> benign/phishing/malware/spam
Any name that appears in a malicious source is removed from the benign side. Metadata coverage is then
equalised across classes so "metadata present" cannot act as a class shortcut.
"""
import argparse, csv, io, os, random, sys, zipfile
from collections import defaultdict
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phishoff.utils import normalize, is_valid_domain

HEADER = ["domain", "label", "category", "age_days", "reg_length_days", "days_to_expiry",
          "privacy", "nameservers", "a_records", "min_ttl", "mx"]


def zip_lines(path, want):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if want(n))
        with z.open(name) as fh:
            yield from io.TextIOWrapper(fh, encoding="utf-8", errors="replace")


def tranco_top(path, top):
    names = []
    for line in zip_lines(path, lambda n_: n_.endswith(".csv")):
        rank, _, dom = line.strip().partition(",")
        if not rank.isdigit() or int(rank) > top:
            break
        d = normalize(dom)
        if is_valid_domain(d):
            names.append(d)
    return names


def dga(path, n, rng, per_family=2000):
    pools, seen = defaultdict(list), defaultdict(int)          # reservoir sample per family
    for line in zip_lines(path, lambda n_: "dga" in n_.lower() and n_.endswith(".txt")):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            continue
        fam, d = parts[0].strip(), normalize(parts[1])
        if not is_valid_domain(d):
            continue
        seen[fam] += 1
        pool = pools[fam]
        if len(pool) < per_family:
            pool.append(d)
        else:
            j = rng.randrange(seen[fam])
            if j < per_family:
                pool[j] = d
    # take an equal share from every family, topping up from the larger ones
    fams = sorted(pools, key=lambda f: len(pools[f]))
    out, left = [], n
    for i, f in enumerate(fams):
        share = left // (len(fams) - i)
        take = rng.sample(pools[f], min(share, len(pools[f])))
        out += take; left -= len(take)
    return list(dict.fromkeys(out)), {f: seen[f] for f in fams}


def blocklist(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            d = normalize(line.split("#", 1)[0].strip().lstrip("*.").split()[-1] if line.split("#", 1)[0].strip() else "")
            if is_valid_domain(d):
                out.append(d)
    return list(dict.fromkeys(out))


def openphish(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            host = urlsplit(line if "://" in line else "http://" + line).hostname or ""
            d = normalize(host)
            if is_valid_domain(d):
                out.append(d)
    return list(dict.fromkeys(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tranco", required=True); ap.add_argument("--dga", required=True)
    ap.add_argument("--openphish", required=True); ap.add_argument("--blocklist", nargs="*", default=[]); ap.add_argument("--cic", default="data/cic_dns2021.csv")
    ap.add_argument("--out", default="data/combined_real.csv")
    ap.add_argument("--benign", type=int, default=20000); ap.add_argument("--tranco-top", type=int, default=100000)
    ap.add_argument("--dga-n", type=int, default=15000); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = {}                                   # domain -> row (first source wins; malicious added first)
    with open(a.cic, newline="") as f:
        cic = list(csv.reader(f))[1:]
    for r in cic:
        if r[1] == "1":
            rows.setdefault(r[0], r)
    dga_names, fam_counts = dga(a.dga, a.dga_n, rng)
    for d in dga_names:
        rows.setdefault(d, [d, "1", "dga"] + [""] * 8)
    top = tranco_top(a.tranco, a.tranco_top)
    popular = set(top)
    op = openphish(a.openphish)
    for d in op:
        rows.setdefault(d, [d, "1", "phishing"] + [""] * 8)
    bl, n_popular = [], 0
    for p in a.blocklist:
        for d in blocklist(p):
            if d in popular:
                n_popular += 1; continue
            bl.append(d); rows.setdefault(d, [d, "1", "phishing"] + [""] * 8)
    malicious = set(rows)
    n_overlap = 0
    for r in cic:
        if r[1] == "0" and r[0] not in malicious:
            rows.setdefault(r[0], r)
    for d in rng.sample(top, min(a.benign, len(top))):
        if d in malicious:
            n_overlap += 1; continue
        rows.setdefault(d, [d, "0", "benign"] + [""] * 8)

    # equalise metadata coverage across classes
    data = list(rows.values())
    has = lambda r: r[3] != ""
    cov = {lab: sum(has(r) for r in data if r[1] == lab) / max(sum(r[1] == lab for r in data), 1) for lab in ("0", "1")}
    target = min(cov.values())
    for lab in ("0", "1"):
        grp = [r for r in data if r[1] == lab]
        with_meta = [r for r in grp if has(r)]
        for r in rng.sample(with_meta, max(len(with_meta) - int(round(target * len(grp))), 0)):
            r[3:] = [""] * 8
    rng.shuffle(data)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEADER); w.writerows(data)
    by_cat = defaultdict(int)
    for r in data:
        by_cat[r[2]] += 1
    print(f"wrote {a.out}: {len(data):,} domains {dict(by_cat)}")
    print(f"  DGA families: {len(fam_counts)} (largest: {sorted(fam_counts.items(), key=lambda t: -t[1])[:5]})")
    print(f"  OpenPhish hostnames: {len(op)}; blocklist names: {len(set(bl))} (dropped {n_popular} that are popular Tranco sites); "
          f"benign names dropped for appearing in a malicious list: {n_overlap}")
    print(f"  metadata coverage before equalising: benign {cov['0']:.1%}, malicious {cov['1']:.1%} -> {target:.1%}")


if __name__ == "__main__":
    main()
