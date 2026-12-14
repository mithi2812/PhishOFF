"""Accuracy experiments on the VALIDATION split only (test split is never touched here).

  python scripts/experiment_accuracy.py [--csv data/combined_v2_replace.csv] [--epochs 8]

Same 60/20/20 grouped split as train_hybrid.py. Compares on validation:
  A  current blend: tagged char n-gram LR + RF (weight/threshold tuned on validation)
  B  character CNN alone
  C  blend n-gram + RF + CNN
  D  stacking: HistGradientBoosting over lexical features + out-of-fold n-gram and CNN scores
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from phishoff.charcnn import CharCNN
from phishoff.dataset import load_csv
from phishoff.features import vectorize, brand_features, BRAND_FEATURE_NAMES
from phishoff.ngram import CharNgramModel
from phishoff.utils import registrable

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/combined_v2_replace.csv")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--brand", action="store_true", help="add typosquat/platform features (features.BRAND_FEATURE_NAMES)")
ap.add_argument("--no-cnn", action="store_true", help="skip the CNN (runs B/C/D without it)")
a = ap.parse_args()
t0 = time.time()

rows = load_csv(a.csv)
dom = [r[0] for r in rows]
cat = np.array([r[2] for r in rows]); y = np.array([r[1] for r in rows])
X = np.array([vectorize(d, m) for d, _, _, m in rows], dtype=np.float32)
if a.brand:
    X = np.hstack([X, np.array([[brand_features(d)[n] for n in BRAND_FEATURE_NAMES] for d in dom], dtype=np.float32)])
print(f"features: {X.shape[1]} (brand features: {a.brand}), cnn: {not a.no_cnn}", flush=True)
idx = np.arange(len(rows)); grp = np.array([registrable(d) for d in dom])
rest, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(idx, cat, grp))
tr, va = next(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(rest, cat[rest], grp[rest]))
tr, va = rest[tr], rest[va]
D = lambda ids: [dom[i] for i in ids]
NG = dict(ngram_range=(1, 6), C=8.0, tags=True)


def best_thr(p, yy):
    ths = np.linspace(0.2, 0.8, 61); accs = [((p >= t) == yy).mean() for t in ths]
    i = int(np.argmax(accs)); return float(ths[i]), float(accs[i])


def report(name, p):
    thr, acc = best_thr(p, y[va]); pred = p >= thr
    per = " ".join(f"{c}={(pred[cat[va] == c] == y[va][cat[va] == c]).mean():.3f}" for c in sorted(set(cat)))
    print(f"{name:42s} val acc {acc:.4f} (thr {thr:.2f})  {per}", flush=True)
    return acc


# ---- base models fitted on train, scored on validation ---------------------------------------
rf = RandomForestClassifier(n_estimators=80, max_depth=12, min_samples_leaf=3, class_weight="balanced_subsample",
                            n_jobs=4, random_state=42).fit(X[tr], y[tr])
p_rf = rf.predict_proba(X[va])[:, 1]
p_ng = CharNgramModel(**NG).fit(D(tr), y[tr]).predict_proba(D(va))
print(f"[{time.time()-t0:.0f}s] RF + n-gram fitted", flush=True)
res = {}
res["A"] = max(best_thr(w * p_ng + (1 - w) * p_rf, y[va])[1] for w in np.linspace(0, 1, 21))
print(f"{'A  n-gram + RF blend (current)':42s} val acc {res['A']:.4f}", flush=True)

if a.no_cnn:
    p_cnn = np.zeros(len(va))
else:
    p_cnn = CharCNN(epochs=a.epochs, seed=42).fit(D(tr), y[tr], D(va), y[va]).predict_proba(D(va))
print(f"[{time.time()-t0:.0f}s] CNN fitted", flush=True)
if not a.no_cnn:
    res["B"] = report("B  char CNN", p_cnn)
best = (0, None)
for w1 in np.linspace(0, 1, 11):
    for w2 in np.linspace(0, 1 - w1, int(round((1 - w1) * 10)) + 1):
        acc = best_thr(w1 * p_ng + w2 * p_cnn + (1 - w1 - w2) * p_rf, y[va])[1]
        if acc > best[0]:
            best = (acc, (w1, w2))
res["C"] = best[0]
print(f"{'C  n-gram + CNN + RF blend':42s} val acc {best[0]:.4f} (w_ng {best[1][0]:.1f}, w_cnn {best[1][1]:.1f})", flush=True)

# ---- stacking: out-of-fold base scores on train, base models refit on all train for validation ----
oof_ng, oof_cnn = np.zeros(len(tr)), np.zeros(len(tr))
for k, (a_, b_) in enumerate(StratifiedGroupKFold(a.folds, shuffle=True, random_state=7).split(tr, cat[tr], grp[tr])):
    ia, ib = tr[a_], tr[b_]
    oof_ng[b_] = CharNgramModel(**NG).fit(D(ia), y[ia]).predict_proba(D(ib))
    if not a.no_cnn:
        oof_cnn[b_] = CharCNN(epochs=a.epochs, seed=k).fit(D(ia), y[ia]).predict_proba(D(ib))
    print(f"[{time.time()-t0:.0f}s] fold {k+1}/{a.folds}", flush=True)
Z_tr = np.column_stack([X[tr], oof_ng, oof_cnn]); Z_va = np.column_stack([X[va], p_ng, p_cnn])
meta = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                      random_state=42).fit(Z_tr, y[tr])
if not a.no_cnn:
    res["D"] = report("D  stacked HGB (features + n-gram + CNN)", meta.predict_proba(Z_va)[:, 1])
meta2 = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                       random_state=42).fit(Z_tr[:, :-1], y[tr])
res["D-no-cnn"] = report("D' stacked HGB (features + n-gram)", meta2.predict_proba(Z_va[:, :-1])[:, 1])
print({k: round(v, 4) for k, v in res.items()}, f"total {time.time()-t0:.0f}s")
