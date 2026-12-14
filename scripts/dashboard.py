"""Build the PhishOff dashboard from the verdict log.

  python scripts/dashboard.py [--log phishoff.log.jsonl] [--out results/dashboard.html] [--demo]

--demo scores data/sample_domains.txt plus synthetic traffic (with simulated WHOIS metadata) and writes a
demo log first, so the dashboard can be shown without running the DNS proxy.
For a live page with a "Check a domain" box use:  python main.py web
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from phishoff import dashboard  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default=os.path.join(ROOT, "phishoff.log.jsonl"))
ap.add_argument("--out", default=os.path.join(ROOT, "results", "dashboard.html"))
ap.add_argument("--demo", action="store_true")
ap.add_argument("--n", type=int, default=300, help="synthetic demo queries (with --demo)")
a = ap.parse_args()

if a.demo:
    from phishoff.engine import PhishOff
    from phishoff.dataset import generate_synthetic
    from phishoff.proxy import log_record
    e = PhishOff()
    items = [(l.strip(), None) for l in open(os.path.join(ROOT, "data", "sample_domains.txt"))
             if l.strip() and not l.startswith("#")]
    items += [(r[0], r[3]) for r in generate_synthetic(a.n, seed=2026)]
    a.log = os.path.join(ROOT, "results", "demo_log.jsonl")
    with open(a.log, "w") as f:
        for i, (d, meta) in enumerate(items):
            v = e.analyze(d, meta=meta, enforce=False)
            ts = f"2026-10-07T09:{(i * 60 // max(len(items), 1)):02d}:{i % 60:02d}"
            f.write(json.dumps(log_record(v, ts)) + "\n")

recs = dashboard.load_log(a.log)
payload = dashboard.build_payload(recs, dashboard.load_metrics(ROOT))
payload["demo"] = a.demo
out = dashboard.write(payload, a.out)
c = payload["counts"]
print(f"dashboard -> {out} | {payload['total']} lookups: {c['BLOCK']} blocked, {c['MONITOR']} monitored, {c['ALLOW']} allowed"
      + (" (demo data)" if a.demo else ""))
