"""Train the lightweight hybrid model: character n-gram + Logistic Regression blended with a small Random Forest.

  python scripts/train_hybrid.py [--csv data/combined_v2_replace.csv] [--out models/phishoff_rf.joblib]

Protocol: 60/20/20 split stratified by category and grouped by registrable domain (no registrable domain, e.g.
vercel.app or ddns.net, appears in more than one split). The n-gram settings, blend weight and decision threshold are chosen
on the VALIDATION split only; the final model is retrained on train+validation and scored once on the TEST split.
The forest size is fixed in advance (80 trees, depth 12) to keep the model lightweight.

Stacking: a HistGradientBoosting model over [lexical features, n-gram score] is also tried. Its training n-gram scores
are out-of-fold (grouped 5-fold inside the training rows) so it never sees scores from an n-gram model that was fitted
on the same rows. Whichever of blend / stacker is more accurate on validation is kept; the RF stays in the model for
explanations either way.
"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from phishoff.dataset import load_csv
from phishoff.features import FEATURE_NAMES, vectorize
from phishoff.model import DomainClassifier
from phishoff.ngram import CharNgramModel
from phishoff.utils import registrable

RF_CFG = dict(n_estimators=80, max_depth=12, min_samples_leaf=3)
HGB_GRID = [dict(learning_rate=0.05, max_leaf_nodes=31), dict(learning_rate=0.05, max_leaf_nodes=63),
            dict(learning_rate=0.1, max_leaf_nodes=31)]   # + max_iter=400, l2_regularization=1.0
NGRAM_GRID = [((2, 5), 4.0, False), ((2, 5), 16.0, False), ((1, 6), 8.0, False), ((2, 5), 16.0, True), ((1, 6), 8.0, True), ((1, 6), 16.0, True)]   # (range, C, tagged)

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/combined_v2_replace.csv")
ap.add_argument("--cic", default="data/cic_dns2021.csv", help="used only to report the CIC subset separately")
ap.add_argument("--out", default="models/phishoff_rf.joblib")
a = ap.parse_args()
t0 = time.time()

rows = load_csv(a.csv)
cic = set()
if os.path.exists(a.cic):
    with open(a.cic, newline="") as f:
        cic = {r["domain"] for r in csv.DictReader(f)}
dom = [r[0] for r in rows]
cat = np.array([r[2] for r in rows]); y = np.array([r[1] for r in rows])
src = np.array(["cic" if r[0] in cic else {"benign": "tranco", "dga": "dga", "phishing": "blocklist"}.get(r[2], "other") for r in rows])
X = np.array([vectorize(d, m) for d, _, _, m in rows], dtype=np.float32)
idx = np.arange(len(rows))
grp = np.array([registrable(d) for d in dom])
rest, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(idx, cat, grp))
tr, va = next(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(rest, cat[rest], grp[rest]))
tr, va = rest[tr], rest[va]
assert not (set(grp[tr]) & set(grp[te]) or set(grp[va]) & set(grp[te]) or set(grp[tr]) & set(grp[va]))
trva = np.concatenate([tr, va])
D = lambda ids: [dom[i] for i in ids]

def best_thr(p, yy):
    ths = np.linspace(0.2, 0.8, 61); accs = [((p >= t) == yy).mean() for t in ths]
    i = int(np.argmax(accs)); return float(ths[i]), float(accs[i])

# ---- selection on validation -----------------------------------------------------------
rf = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=4, random_state=42, **RF_CFG).fit(X[tr], y[tr])
p_rf_va = rf.predict_proba(X[va])[:, 1]
best = None
for ngr, C, TG in NGRAM_GRID:
    p_ng_va = CharNgramModel(ngr, C, tags=TG).fit(D(tr), y[tr]).predict_proba(D(va))
    for w in np.linspace(0, 1, 21):
        thr, acc = best_thr(w * p_ng_va + (1 - w) * p_rf_va, y[va])
        if best is None or acc > best[0]:
            best = (acc, ngr, C, TG, float(w), thr)
val_acc, NGR, C, TG, W, THR = best
print(f"validation: n-gram {NGR} C={C} tagged={TG}, weight {W:.2f}, threshold {THR:.2f} -> accuracy {val_acc:.4f}")


def oof_ngram(ids, k=5):
    """Out-of-fold n-gram scores for rows `ids` (grouped folds, so no registrable domain is scored by its own fit)."""
    out = np.zeros(len(ids))
    for a_, b_ in StratifiedGroupKFold(k, shuffle=True, random_state=7).split(ids, cat[ids], grp[ids]):
        out[b_] = CharNgramModel(NGR, C, tags=TG).fit(D(ids[a_]), y[ids[a_]]).predict_proba(D(ids[b_]))
    return out


def hgb(cfg):
    return HistGradientBoostingClassifier(max_iter=400, l2_regularization=1.0, random_state=42, **cfg)


p_ng_va = CharNgramModel(NGR, C, tags=TG).fit(D(tr), y[tr]).predict_proba(D(va))
Z_tr = np.column_stack([X[tr], oof_ngram(tr)]); Z_va = np.column_stack([X[va], p_ng_va])
stack_best = None
for cfg in HGB_GRID:
    thr, acc = best_thr(hgb(cfg).fit(Z_tr, y[tr]).predict_proba(Z_va)[:, 1], y[va])
    print(f"validation: stacker {cfg} threshold {thr:.2f} -> accuracy {acc:.4f}")
    if stack_best is None or acc > stack_best[0]:
        stack_best = (acc, cfg, thr)
STACK = stack_best[0] > val_acc
if STACK:
    val_acc, HGB_CFG, THR = stack_best
print(f"selected: {'stacker ' + str(HGB_CFG) if STACK else 'weighted blend'} (validation accuracy {val_acc:.4f})")

# ---- final model on train+validation, test once ----------------------------------------------
clf = DomainClassifier()
clf.rf = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=4, random_state=42, **RF_CFG).fit(X[trva], y[trva])
clf.ngram = CharNgramModel(NGR, C, tags=TG).fit(D(trva), y[trva])
clf.ngram_weight, clf.threshold, clf.feature_names = W, THR, list(FEATURE_NAMES)
if STACK:
    clf.stacker = hgb(HGB_CFG).fit(np.column_stack([X[trva], oof_ngram(trva)]), y[trva])
    p = clf.stacker.predict_proba(np.column_stack([X[te], clf.ngram.predict_proba(D(te))]))[:, 1]
else:
    p = W * clf.ngram.predict_proba(D(te)) + (1 - W) * clf.rf.predict_proba(X[te])[:, 1]
pred = (p >= THR).astype(int); yt, st, ct = y[te], src[te], cat[te]
tn = int(((pred == 0) & (yt == 0)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())
fn = int(((pred == 0) & (yt == 1)).sum()); tp = int(((pred == 1) & (yt == 1)).sum())
groups = {"ALL": np.ones(len(te), bool), "Tranco vs DGA": (st == "tranco") | (ct == "dga"),
          "Tranco vs phishing blocklists": (st == "tranco") | (st == "blocklist"),
          "Main benchmark (Tranco + DGA + phishing lists)": st != "cic", "CIC-Bell-DNS-2021 (hard case)": st == "cic"}
clf.rf.n_jobs = 1
t1 = time.perf_counter()
for d, m in [(rows[i][0], rows[i][3]) for i in te[:300]]:
    clf.predict_proba(d, m)
lat = (time.perf_counter() - t1) / 300 * 1000
clf.metrics = {
    "model": ("HistGradientBoosting stacker over lexical features + out-of-fold char n-gram LR score" if STACK
              else "char n-gram + Logistic Regression blended with Random Forest"),
    "ngram": {"range": list(NGR), "C": C, "tagged": TG}, "rf_config": RF_CFG, "ngram_weight": W, "threshold": THR,
    "stacker": ({**HGB_CFG, "max_iter": 400, "l2_regularization": 1.0} if STACK else None),
    "split": "60/20/20 stratified by category, grouped by registrable domain", "n_train": int(len(trva)), "n_test": int(len(te)), "validation_accuracy": round(val_acc, 4),
    "accuracy": round(float((pred == yt).mean()), 4), "precision": round(float(precision_score(yt, pred)), 4),
    "recall": round(float(recall_score(yt, pred)), 4), "f1": round(float(f1_score(yt, pred)), 4),
    "roc_auc": round(float(roc_auc_score(yt, p)), 4), "false_positive_rate": round(fp / (fp + tn), 4),
    "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    "groups": {k: {"accuracy": round(float((pred[mk] == yt[mk]).mean()), 4), "n": int(mk.sum())} for k, mk in groups.items() if mk.any()},
    "per_category_accuracy": {c: round(float((pred[ct == c] == yt[ct == c]).mean()), 4) for c in sorted(set(ct))},
    "single_query_latency_ms": round(lat, 3),
    "top_features": sorted(zip(FEATURE_NAMES, map(float, clf.rf.feature_importances_)), key=lambda t: -t[1])[:10],
}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
clf.save(a.out)
np.save(os.path.join(os.path.dirname(os.path.abspath(a.out)), "test_idx.npy"), te)
with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "metrics.json"), "w") as f:
    json.dump(clf.metrics, f, indent=2)
print(json.dumps({k: clf.metrics[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate",
                                              "groups", "single_query_latency_ms")}, indent=2))
print(f"saved -> {a.out} ({os.path.getsize(a.out)/1024/1024:.1f} MB) in {time.time()-t0:.0f}s")
