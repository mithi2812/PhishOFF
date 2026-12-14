"""Convert the CIC-Bell-DNS-2021 domain CSVs into PhishOff's training CSV, reading straight from the zip.

  python scripts/import_cic_dns2021.py PATH/TO/CSVs-....zip [--out data/cic_dns2021.csv] [--benign 15000]

The published CSVs have unquoted commas inside fields (registrar names, Python lists), so column positions
drift row to row. Only fields that can be recovered reliably are used:
  Domain + TTL (they precede every malformed field), domain age (unique "N days, H:M:S" format),
  distinct IPs per domain (-> a_records) and WHOIS privacy (keyword search over the row).
Rows of a domain are aggregated; domains present in both benign and malicious files are dropped.
Metadata coverage is equalised across classes so 'metadata missing' cannot act as a class shortcut.
"""
import argparse, csv, io, os, random, re, sys, zipfile
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phishoff.utils import normalize, is_valid_domain

FILES = {"CSV_benign.csv": (0, "benign"), "CSV_phishing.csv": (1, "phishing"),
         "CSV_malware.csv": (1, "malware"), "CSV_spam.csv": (1, "spam")}
DAYS_RE = re.compile(r"^(\d+) days?$")
PRIVACY_RE = re.compile(r"privacy|redacted|whoisguard|withheld|protected|proxy|domains by proxy", re.I)
csv.field_size_limit(10 ** 7)


def _domain(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith(("b'", 'b"')):
        raw = raw[2:-1]
    return normalize(raw)


def read(zpath: str):
    agg = defaultdict(lambda: {"label": None, "cat": None, "ttl": None, "ips": set(), "age": None, "priv": False})
    seen_in = defaultdict(set)
    with zipfile.ZipFile(zpath) as z:
        for member in z.namelist():
            base = os.path.basename(member)
            if base not in FILES:
                continue
            lab, cat = FILES[base]
            with z.open(member) as fh:
                rd = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline=""))
                next(rd)
                for row in rd:
                    if len(row) < 5:
                        continue
                    d = _domain(row[4])
                    if not is_valid_domain(d):
                        continue
                    a = agg[d]
                    seen_in[d].add(lab)
                    a["label"], a["cat"] = lab, cat
                    try:
                        ttl = int(float(row[2]))
                        a["ttl"] = ttl if a["ttl"] is None else min(a["ttl"], ttl)
                    except ValueError:
                        pass
                    if row[3] and row[3] != "nan":
                        a["ips"].add(row[3])
                    if a["age"] is None:
                        for c in row:
                            m = DAYS_RE.match(c.strip())
                            if m:
                                a["age"] = int(m.group(1)); break
                    if not a["priv"] and PRIVACY_RE.search(",".join(row[5:])):
                        a["priv"] = True
            print(f"  read {base}", file=sys.stderr)
    conflicts = {d for d, s in seen_in.items() if len(s) > 1}
    return {d: a for d, a in agg.items() if d not in conflicts}, len(conflicts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--out", default="data/cic_dns2021.csv")
    ap.add_argument("--benign", type=int, default=15000, help="benign domains to sample (all malicious are kept)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    data, n_conf = read(a.zip)
    mal = sorted(d for d, v in data.items() if v["label"] == 1)
    ben = sorted(d for d, v in data.items() if v["label"] == 0)
    ben = rng.sample(ben, min(a.benign, len(ben)))
    keep = mal + ben

    # Equalise metadata coverage across classes (hide metadata at random in the better-covered class).
    has = lambda d: data[d]["age"] is not None
    cov = {lab: sum(has(d) for d in grp) / max(len(grp), 1) for lab, grp in ((1, mal), (0, ben))}
    target = min(cov.values())
    hidden = set()
    for lab, grp in ((1, mal), (0, ben)):
        with_meta = [d for d in grp if has(d)]
        drop = len(with_meta) - int(round(target * len(grp)))
        hidden.update(rng.sample(with_meta, max(drop, 0)))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "label", "category", "age_days", "reg_length_days", "days_to_expiry",
                    "privacy", "nameservers", "a_records", "min_ttl", "mx"])
        rng.shuffle(keep)
        for d in keep:
            v = data[d]
            if has(d) and d not in hidden:
                w.writerow([d, v["label"], v["cat"], v["age"], "", "", int(v["priv"]), "",
                            len(v["ips"]) or "", v["ttl"] if v["ttl"] is not None else "", ""])
            else:
                w.writerow([d, v["label"], v["cat"]] + [""] * 8)
    cats = defaultdict(int)
    for d in keep:
        cats[data[d]["cat"]] += 1
    print(f"wrote {a.out}: {len(keep):,} domains {dict(cats)}; dropped {n_conf} label conflicts; "
          f"metadata coverage before equalising mal={cov[1]:.1%} ben={cov[0]:.1%} -> {target:.1%} both")


if __name__ == "__main__":
    main()
