"""Ablation & baseline evaluation on a FRESH held-out synthetic set (different seed from training).

Compares:
  A. Static blocklist only         (simulated feed that knows BLOCKLIST_COVERAGE of known-bad domains;
                                    by construction it knows 0% of zero-day domains)
  B. RF, lexical features only
  C. RF + WHOIS/RDAP/DNS metadata
  D. C + typosquat/phishing rules
  E. Full PhishOff (D + metadata rules, noisy-OR fusion, thresholds)
and a DNS-tunneling benchmark. Results -> results/evaluation.json and results/evaluation.md

NOTE: numbers on synthetic data demonstrate the pipeline, not real-world performance.
Re-run with a real CSV (--csv) for report-grade results.
"""
import argparse, json, os, random, string, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from phishoff.dataset import generate_synthetic, load_csv
from phishoff.engine import PhishOff
from phishoff.risk import align_ml, fuse, Policy
from phishoff.tunneling import TunnelMonitor, query_score
from phishoff.utils import registrable

BLOCKLIST_COVERAGE = 0.30

ap = argparse.ArgumentParser()
ap.add_argument("--csv"); ap.add_argument("--n", type=int, default=4000); ap.add_argument("--seed", type=int, default=777)
ap.add_argument("--test-idx", default="models/test_idx.npy", help="with --csv: score only these held-out rows (saved by train_hybrid.py)")
a = ap.parse_args()

rows = load_csv(a.csv) if a.csv else generate_synthetic(a.n, seed=a.seed)
if a.csv and a.test_idx and os.path.exists(a.test_idx):
    rows = [rows[i] for i in np.load(a.test_idx)]      # never score the model on its own training rows
eng = PhishOff(allowlist="/nonexistent", blocklist="/nonexistent")
pol = Policy()
y = np.array([r[1] for r in rows])
rng = random.Random(1)

comp = []
for d, lab, cat, meta in rows:
    eng.tunnel = type(eng.tunnel)()   # isolate behavioural state between samples
    v = eng.analyze(d, meta=meta, enforce=False)
    comp.append({**v.components, "ml_lex": eng.clf.predict_proba(d, None), "final": v.risk})
comp_ml_lex = np.array([c["ml_lex"] for c in comp])
comp_ml = np.array([c["ml"] for c in comp])
typo = np.array([c["typosquat"] for c in comp])
final = np.array([c["final"] for c in comp])

known_bad = {d for (d, lab, _, _) in rows if lab == 1 and rng.random() < BLOCKLIST_COVERAGE}
pred_A = np.array([int(d in known_bad) for d, *_ in rows])


def m(pred):
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {"accuracy": round(accuracy_score(y, pred), 4), "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred), 4), "f1": round(f1_score(y, pred), 4),
            "fpr": round(fp / max(fp + tn, 1), 4)}


THR = eng.clf.threshold                 # the classifier's own validated decision threshold
W = {"ml": .95, "typosquat": .9, "tunneling": .95, "metadata": .6}
fuse_D = lambda ml, ty: fuse(align_ml(ml, THR, pol), ty, 0, 0, W)
results = {
    "A. Static blocklist only": m(pred_A),
    "B. RF (lexical only)": m((comp_ml_lex >= THR).astype(int)),
    "C. RF + metadata": m((comp_ml >= THR).astype(int)),
    "D. RF + metadata + typosquat": m((fuse_D(comp_ml, typo) >= pol.block_threshold).astype(int)),
    "E. Full PhishOff (fusion)": m((final >= pol.block_threshold).astype(int)),
}
phish_idx = [i for i, r in enumerate(rows) if r[2] == "phishing"]
phish_recall = {k: None for k in results}
phish_recall["B. RF (lexical only)"] = round(float((comp_ml_lex[phish_idx] >= THR).mean()), 4)
phish_recall["C. RF + metadata"] = round(float((comp_ml[phish_idx] >= THR).mean()), 4)
phish_recall["D. RF + metadata + typosquat"] = round(float(
    (fuse_D(comp_ml[phish_idx], typo[phish_idx]) >= pol.block_threshold).mean()), 4)
phish_recall["E. Full PhishOff (fusion)"] = round(float((final[phish_idx] >= pol.block_threshold).mean()), 4)
phish_recall["A. Static blocklist only"] = round(float(pred_A[phish_idx].mean()), 4)

# ---- tunneling benchmark -----------------------------------------------------------
B32, HEX = "abcdefghijklmnopqrstuvwxyz234567", "0123456789abcdef"
def tunnel_q():
    r = rng.random(); par = rng.choice(["t.evil-dns.com", "x.exfil.net", "ns.c2-test.org"])
    if r < .4: lab = "".join(rng.choice(B32) for _ in range(rng.randint(32, 55)))
    elif r < .7: lab = "".join(rng.choice(HEX) for _ in range(rng.randint(32, 60)))
    else: lab = ".".join("".join(rng.choice(B32) for _ in range(rng.randint(18, 30))) for _ in range(rng.randint(2, 3)))
    return f"{lab}.{par}", rng.choice(["TXT", "NULL", "A", "CNAME"])
def benign_q():
    r = rng.random(); w = ["www", "mail", "api", "cdn", "static", "img", "login", "m", "docs", "shop"]
    base = rng.choice(["example.com", "wikipedia.org", "github.com", "cloudfront.net", "bbc.co.uk", "amazonaws.com"])
    if r < .6: return f"{rng.choice(w)}.{base}", "A"
    if r < .8: return f"{''.join(rng.choice(HEX) for _ in range(12))}.{base}", "A"       # CDN-style short hash
    if r < .9: return f"{rng.choice(w)}-{rng.randint(1,999)}.{rng.choice(w)}.{base}", "A"
    return f"selector1._domainkey.{base}", "TXT"
TP = sum(query_score(*tunnel_q()).score >= 0.5 for _ in range(1000))
FP = sum(query_score(*benign_q()).score >= 0.5 for _ in range(1000))
mon = TunnelMonitor(); t0 = 1000.0
burst = [mon.observe(f"{i:04x}{rng.randrange(16**8):08x}.slow.exfil-test.com", "A", now=t0 + i * 0.5) for i in range(60)]
behav_first = next((i for i, r in enumerate(burst) if r.score >= 0.5), None)
tunnel_res = {"query_level_recall": TP / 1000, "query_level_fpr": FP / 1000, "behavioural_burst_detected_at_query": behav_first}

# ---- latency -----------------------------------------------------------------------
sample = [r[0] for r in rows[:1000]]
t0 = time.perf_counter()
for d in sample:
    eng._cache.clear(); eng.analyze(d, enforce=False)
lat = (time.perf_counter() - t0) / len(sample) * 1000
for d in sample:
    eng.analyze(d, enforce=False)           # prime cache
t0 = time.perf_counter()
for d in sample:
    eng.analyze(d, enforce=False)
lat_cached = (time.perf_counter() - t0) / len(sample) * 1000

out = {"n_eval": len(rows), "malicious_ratio": round(float(y.mean()), 3), "blocklist_coverage_assumed": BLOCKLIST_COVERAGE,
       "ablation": results, "phishing_recall": phish_recall, "tunneling": tunnel_res,
       "latency_ms": {"cold_per_query": round(lat, 3), "warm_cache_per_query": round(lat_cached, 3)}}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/evaluation.json", "w"), indent=2)

lines = ["# PhishOff evaluation", "", f"Held-out samples: {len(rows)} (malicious ratio {out['malicious_ratio']}). "
         + ("Real CSV." if a.csv else "**Synthetic data - demonstrates the pipeline, not real-world accuracy.**"), "",
         "| Configuration | Accuracy | Precision | Recall | F1 | FPR | Phishing recall |", "|---|---|---|---|---|---|---|"]
for k, v in results.items():
    lines.append(f"| {k} | {v['accuracy']} | {v['precision']} | {v['recall']} | {v['f1']} | {v['fpr']} | {phish_recall[k]} |")
lines += ["", f"Static blocklist baseline assumes it already knows {int(BLOCKLIST_COVERAGE*100)}% of bad domains (0% of zero-days).", "",
          "## DNS tunneling", f"- Query-level recall: {tunnel_res['query_level_recall']:.3f}", f"- Query-level FPR: {tunnel_res['query_level_fpr']:.3f}",
          f"- Behavioural burst (slow low-entropy-ish exfil) flagged at query #{behav_first}", "",
          "## Latency", f"- Cold: {lat:.2f} ms/query, warm cache: {lat_cached:.3f} ms/query"]
open("results/evaluation.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
