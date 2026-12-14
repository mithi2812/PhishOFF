"""Train and evaluate a DNS-tunneling classifier on the real Daumel DNS exfiltration dataset (Kaggle, CC BY 4.0).

  python scripts/train_tunnel.py --ds PATH/TO/folder-with-the-10-csvs   (first run: builds data/tunnel_real.csv)
  python scripts/train_tunnel.py                                         (later runs reuse data/tunnel_real.csv)

Each tool in the dataset uses only 1-4 parent domains, so the model sees the SUBDOMAIN part only (the registrable
parent is stripped) and query type is not used as a feature (benign captures contain almost no TXT/NULL queries).
Protocol: benign names are split 70/30 grouped by parent domain; malicious recall is measured leave-one-tool-out,
i.e. every reported recall is on a tool the model never saw. The rule-based detector (phishoff/tunneling.py) is
scored on the same test data as the baseline. The deployed model is then refit on all data.
"""
import argparse, csv, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from phishoff.tunneling import query_score
from phishoff.utils import normalize, split_domain, registrable, shannon_entropy, VOWELS

TOOLS = ["cobaltstrike", "dns2tcp", "dnscat2", "dnsexfiltrator", "dnsexfiltrator_modified", "dnspot", "iodine",
         "ozymandns", "tcp_over_dns"]
RRTYPE = {"1": "A", "5": "CNAME", "16": "TXT", "28": "AAAA", "10": "NULL", "25": "KEY", "15": "MX"}
BENIGN_PER_PARENT, MAL_PER_TOOL = 20, 10000
RF_CFG = dict(n_estimators=120, max_depth=14, min_samples_leaf=2)
_HEX, _B32 = re.compile(r"^[0-9a-f]{16,}$"), re.compile(r"^[a-z2-7]{20,}$")

FEATURE_NAMES = ["sub_len", "n_labels", "longest_label", "mean_label_len", "entropy", "longest_label_entropy",
                 "digit_ratio", "vowel_ratio", "unique_char_ratio", "max_consonant_run", "max_digit_run",
                 "non_ldh_ratio", "hex_label", "b32_label", "numeric_label", "query_len"]


def _run(s, pred):
    best = cur = 0
    for c in s:
        cur = cur + 1 if pred(c) else 0; best = max(best, cur)
    return best


def tunnel_features(qname: str) -> list[float]:
    d = normalize(qname); sub = split_domain(d)[0]
    if not sub:
        return [0.0] * (len(FEATURE_NAMES) - 1) + [float(len(d))]
    labels = sub.split("."); j = sub.replace(".", ""); n = max(len(j), 1)
    longest = max(labels, key=len); letters = [c for c in j if c.isalpha()]
    return [len(sub), len(labels), len(longest), float(np.mean([len(l) for l in labels])), shannon_entropy(j),
            shannon_entropy(longest), sum(c.isdigit() for c in j) / n,
            sum(c in VOWELS for c in letters) / max(len(letters), 1), len(set(j)) / n,
            _run(j, lambda c: c.isalpha() and c not in VOWELS), _run(j, str.isdigit),
            sum(not (c.isalnum() or c == "-") for c in j) / n, float(any(_HEX.match(l) for l in labels)),
            float(any(_B32.match(l) for l in labels)), float(any(l.isdigit() for l in labels)), float(len(d))]


def build(ds, out):
    import pandas as pd
    rng = np.random.default_rng(42); rows = []
    for tool in ["benign"] + TOOLS:
        df = pd.read_csv(os.path.join(ds, f"{tool}.csv"), usecols=["dns_domain_name", "ans_resource_record_type"])
        df["q"] = df.dns_domain_name.astype(str).map(normalize)
        df = df.drop_duplicates("q")
        df["qtype"] = df.ans_resource_record_type.astype(str).str.findall(r"\d+").map(lambda v: RRTYPE.get(v[-1], "OTHER") if v else "A")
        if tool == "benign":
            df["parent"] = df.q.map(registrable)
            df = df.groupby("parent", group_keys=False).apply(lambda g: g.sample(min(len(g), BENIGN_PER_PARENT), random_state=42))
        elif len(df) > MAL_PER_TOOL:
            df = df.sample(MAL_PER_TOOL, random_state=42)
        rows += [(q, int(tool != "benign"), tool, t) for q, t in zip(df.q, df.qtype)]
        print(f"  {tool:24s} {len(df):7,d} unique names kept")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["domain", "label", "tool", "qtype"]); w.writerows(rows)


ap = argparse.ArgumentParser()
ap.add_argument("--ds", help="folder with benign.csv and the 9 tool CSVs (only needed to build data/tunnel_real.csv)")
ap.add_argument("--data", default="data/tunnel_real.csv")
ap.add_argument("--out", default="models/tunnel_rf.joblib")
a = ap.parse_args(); t0 = time.time()
if a.ds:
    build(a.ds, a.data)
with open(a.data, newline="") as f:
    R = list(csv.DictReader(f))
dom = [r["domain"] for r in R]; y = np.array([int(r["label"]) for r in R]); tool = np.array([r["tool"] for r in R])
X = np.array([tunnel_features(d) for d in dom], dtype=np.float32)
rule = np.array([query_score(r["domain"], r["qtype"]).score for r in R])
ben = np.where(y == 0)[0]
b_tr, b_te = next(GroupShuffleSplit(1, test_size=0.3, random_state=42).split(ben, groups=[registrable(dom[i]) for i in ben]))
b_tr, b_te = ben[b_tr], ben[b_te]
rf = lambda: RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42, **RF_CFG)

per_tool, fprs = {}, []
for t in TOOLS:
    mal_t = np.where(tool == t)[0]; mal_other = np.where((y == 1) & (tool != t))[0]
    tr = np.concatenate([b_tr, mal_other]); m = rf().fit(X[tr], y[tr])
    p_mal, p_ben = m.predict_proba(X[mal_t])[:, 1], m.predict_proba(X[b_te])[:, 1]
    fprs.append(float((p_ben >= 0.5).mean()))
    per_tool[t] = {"n": int(len(mal_t)), "ml_recall_unseen_tool": round(float((p_mal >= 0.5).mean()), 4),
                   "rule_recall": round(float((rule[mal_t] >= 0.5).mean()), 4)}
    print(f"  held out {t:24s} ML recall {per_tool[t]['ml_recall_unseen_tool']:.3f}   rules {per_tool[t]['rule_recall']:.3f}")

all_mal = np.where(y == 1)[0]
final = rf().fit(X[np.concatenate([b_tr, all_mal])], y[np.concatenate([b_tr, all_mal])])
p_bte = final.predict_proba(X[b_te])[:, 1]
fp_examples = [dom[i] for i in b_te[np.argsort(-p_bte)][:15]]
metrics = {
    "data": "Daumel DNS exfiltration dataset (Kaggle daumel/dns-tunneling-dataset, CC BY 4.0)",
    "n_benign": int(len(ben)), "n_malicious": int(len(all_mal)), "n_benign_test": int(len(b_te)),
    "features": FEATURE_NAMES, "rf_config": RF_CFG,
    "ml_macro_recall_unseen_tool": round(float(np.mean([v["ml_recall_unseen_tool"] for v in per_tool.values()])), 4),
    "ml_fpr_benign_test_mean_over_folds": round(float(np.mean(fprs)), 4),
    "ml_fpr_benign_test_final": round(float((p_bte >= 0.5).mean()), 4),
    "rule_macro_recall": round(float(np.mean([v["rule_recall"] for v in per_tool.values()])), 4),
    "rule_fpr_benign_test": round(float((rule[b_te] >= 0.5).mean()), 4),
    "per_tool": per_tool,
    "top_false_positive_candidates": fp_examples,
    "top_features": sorted(zip(FEATURE_NAMES, map(float, final.feature_importances_)), key=lambda t: -t[1])[:8],
}
final = rf().fit(X, y)   # deployed model: all data
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
joblib.dump({"rf": final, "features": FEATURE_NAMES, "metrics": metrics}, a.out)
with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "tunnel_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_tool", "features", "rf_config")}, indent=2))
print(f"saved -> {a.out} in {time.time()-t0:.0f}s")
