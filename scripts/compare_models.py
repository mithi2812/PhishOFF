"""Compare classifiers on identical features, calibrate probabilities, and pick a block threshold
that meets a target false-positive rate.

  python scripts/compare_models.py [--csv real.csv] [--n 10000] [--target-fpr 0.005]

Outputs results/model_comparison.json and results/model_comparison.md
NOTE: on synthetic data this demonstrates the method, not real-world model ranking.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, brier_score_loss, roc_curve)
from phishoff.dataset import generate_synthetic, load_csv
from phishoff.features import vectorize

ap = argparse.ArgumentParser()
ap.add_argument("--csv"); ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--target-fpr", type=float, default=0.005)
a = ap.parse_args()

rows = load_csv(a.csv) if a.csv else generate_synthetic(a.n)
X = np.array([vectorize(d, m) for d, _, _, m in rows]); y = np.array([r[1] for r in rows])
# train / validation (calibration + threshold) / test
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=1)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=2)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=3, random_state=0),
    "Random Forest (PhishOff)": RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=2,
                                                       class_weight="balanced_subsample", n_jobs=-1, random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0),
}


def metrics(yt, p, thr=0.5):
    pred = (p >= thr).astype(int)
    fp = ((pred == 1) & (yt == 0)).sum(); tn = ((pred == 0) & (yt == 0)).sum()
    return {"accuracy": round(accuracy_score(yt, pred), 4), "precision": round(precision_score(yt, pred, zero_division=0), 4),
            "recall": round(recall_score(yt, pred), 4), "f1": round(f1_score(yt, pred), 4),
            "auc": round(roc_auc_score(yt, p), 4), "brier": round(brier_score_loss(yt, p), 4),
            "fpr": round(fp / max(fp + tn, 1), 4)}


def threshold_for_fpr(yv, pv, target):
    fpr, tpr, thr = roc_curve(yv, pv)
    ok = np.where(fpr <= target)[0]
    i = ok[-1] if len(ok) else 0
    return float(min(max(thr[i], 0.05), 0.99)), float(tpr[i])


out = {}
for name, mdl in models.items():
    t0 = time.perf_counter(); mdl.fit(Xtr, ytr); train_s = time.perf_counter() - t0
    raw = mdl.predict_proba(Xte)[:, 1]
    cal = CalibratedClassifierCV(mdl, method="isotonic", cv="prefit") if hasattr(CalibratedClassifierCV, "__init__") else None
    try:
        cal.fit(Xva, yva); calp = cal.predict_proba(Xte)[:, 1]
    except Exception:  # sklearn >=1.6 removed cv='prefit' -> use FrozenEstimator
        from sklearn.frozen import FrozenEstimator
        cal = CalibratedClassifierCV(FrozenEstimator(mdl), method="isotonic"); cal.fit(Xva, yva); calp = cal.predict_proba(Xte)[:, 1]
    thr, val_recall = threshold_for_fpr(yva, cal.predict_proba(Xva)[:, 1], a.target_fpr)
    t0 = time.perf_counter()
    for x in Xte[:300]:
        mdl.predict_proba(x.reshape(1, -1))
    lat = (time.perf_counter() - t0) / 300 * 1000
    out[name] = {"raw": metrics(yte, raw), "calibrated": metrics(yte, calp),
                 f"calibrated@FPR<={a.target_fpr}": {**metrics(yte, calp, thr), "threshold": round(thr, 3)},
                 "train_s": round(train_s, 2), "latency_ms": round(lat, 3)}

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/model_comparison.json", "w"), indent=2)
L = ["# Model comparison", "", "Synthetic data unless `--csv` used - demonstrates method, not real-world ranking.", "",
     "| Model | F1 | AUC | Brier raw→cal | FPR (0.5) | Recall @ target FPR | Thr | Latency ms |", "|---|---|---|---|---|---|---|---|"]
for n, r in out.items():
    t = r[f"calibrated@FPR<={a.target_fpr}"]
    L.append(f"| {n} | {r['raw']['f1']} | {r['raw']['auc']} | {r['raw']['brier']}→{r['calibrated']['brier']} | "
             f"{r['raw']['fpr']} | {t['recall']} (FPR {t['fpr']}) | {t['threshold']} | {r['latency_ms']} |")
open("results/model_comparison.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
