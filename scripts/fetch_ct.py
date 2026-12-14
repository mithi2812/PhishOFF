"""Collect certificate-transparency (crt.sh) history for a stratified sample of registrable domains (pilot).

  python scripts/fetch_ct.py [--csv data/combined_v2_replace.csv] [--n 5000] [--out data/ct_cache.jsonl]

CT logs are append-only, so certificates of domains that were later taken down are still visible - unlike live
WHOIS/DNS, where "lookup failed" would mostly mean "malicious" (leakage). Only facts about the FIRST certificate are
stored, because anything about recent certificates (last issued, total count) mainly measures whether the site is
still alive. Resumable: domains already in --out are skipped. Polite: --workers parallel requests, retries with backoff.
"""
import argparse, csv, json, os, random, sys, time, threading
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phishoff.utils import registrable


def summarize(certs):
    """First-certificate facts from crt.sh JSON rows (one row per log entry)."""
    if not certs:
        return {"n_rows": 0}
    first = min(certs, key=lambda c: c.get("not_before") or "9999")
    nb, na = first.get("not_before"), first.get("not_after")
    first_day = [c for c in certs if (c.get("not_before") or "")[:10] == (nb or "")[:10]]
    names = set()
    for c in first_day:
        names.update(n.strip().lower() for n in (c.get("name_value") or "").split("\n") if n.strip())
    return {"n_rows": len(certs), "first_not_before": nb, "first_not_after": na,
            "first_issuer": first.get("issuer_name", ""), "first_names": len(names),
            "first_wildcard": any(n.startswith("*.") for n in names)}


def fetch(domain, timeout=60, tries=4):
    url = f"https://crt.sh/?q={domain}&output=json"
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PhishOFF-research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
            return {"status": "ok", **summarize(json.loads(body) if body.strip() else [])}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"status": "ok", "n_rows": 0}
            err = f"http{e.code}"
        except Exception as e:  # timeouts, resets, bad JSON
            err = type(e).__name__
        time.sleep(3 * (k + 1) + random.random() * 2)
    return {"status": "error", "error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/combined_v2_replace.csv")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--out", default="data/ct_cache.jsonl")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    by_cat = defaultdict(set)
    with open(a.csv, newline="") as f:
        for r in csv.DictReader(f):
            by_cat[r["category"]].add(registrable(r["domain"]))
    rng = random.Random(a.seed)
    total = sum(len(v) for v in by_cat.values())
    sample = []
    for c in sorted(by_cat):                     # proportional, stratified by category
        pool = sorted(by_cat[c]); sample += rng.sample(pool, min(len(pool), round(a.n * len(pool) / total)))
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {json.loads(l)["domain"] for l in f if l.strip()}
    todo = [d for d in dict.fromkeys(sample) if d not in done]
    print(f"sample {len(sample)} registrable domains, {len(done)} cached, {len(todo)} to fetch", flush=True)

    lock, t0, n = threading.Lock(), time.time(), [0]

    def work(d):
        res = {"domain": d, **fetch(d), "fetched": time.strftime("%Y-%m-%d")}
        with lock, open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n"); n[0] += 1
            if n[0] % 100 == 0:
                print(f"{n[0]}/{len(todo)} in {time.time()-t0:.0f}s", flush=True)
        time.sleep(0.5)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f"done {n[0]} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
