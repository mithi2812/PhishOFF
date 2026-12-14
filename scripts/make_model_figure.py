"""Paper figure: test accuracy of each PhishOFF model/detector on its own, then all of them combined.
Usage: python scripts/make_model_figure.py [--csv data/combined_v2_replace.csv]

  fig6_model_contribution.png   accuracy per model on the held-out REAL test split (models/test_idx.npy)
"""
import argparse, os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from phishoff.dataset import load_csv
from phishoff.engine import PhishOff
from phishoff.features import vectorize
from phishoff.risk import Policy, metadata_signal
from phishoff.tunneling import query_score

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=os.path.join(ROOT, "data", "combined_v2_replace.csv"))
ap.add_argument("--test-idx", default=os.path.join(ROOT, "models", "test_idx.npy"), help="held-out rows saved by train_hybrid.py")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---- style (same tokens as make_figures.py) ----------------------------------------------------
BLUE, LIGHT, RULE = "#2a78d6", "#9ec5f4", "#c3c2b7"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300, "legend.frameon": False,
})

# ---- score every model on the same held-out rows -----------------------------------------------
rows = load_csv(a.csv)
rows = [rows[i] for i in np.load(a.test_idx)]          # never score on training rows
doms = [d for d, *_ in rows]
y = np.array([r[1] for r in rows])
eng = PhishOff()
clf = eng.clf
X = np.array([vectorize(d, m, clf.feature_names) for d, _, _, m in rows])

pol = Policy()
p_rf = clf.rf.predict_proba(X)[:, 1]
p_ng = clf.ngram.predict_proba(doms)
# a rule detector "alone" = the block decision it would trigger with every other detector silent
alone = lambda s, w: (np.asarray(s) * pol.weights[w] >= pol.block_threshold)
p_typo = alone([eng.typo.analyze(d).score for d in doms], "typosquat")
p_tun = alone([query_score(d).score for d in doms], "tunneling")
p_meta = alone([metadata_signal(m)[0] for _, _, _, m in rows], "metadata")
final = []
for d, _, _, m in rows:
    eng.tunnel = type(eng.tunnel)()                     # isolate behavioural state between samples
    final.append(eng.analyze(d, meta=m, enforce=False).risk)
final = np.array(final)

acc = lambda pred: float((np.asarray(pred) == y).mean()) * 100
res = [  # (label, accuracy %, kind)
    ("Random Forest\n(29 features)", acc(p_rf >= 0.5), "ml"),
    ("Char n-gram\nLogistic Regression", acc(p_ng >= 0.5), "ml"),
    ("Typosquat rules\n(Levenshtein, homoglyphs)", acc(p_typo), "rule"),
    ("DNS-tunnel rules", acc(p_tun), "rule"),
    ("WHOIS / metadata rules", acc(p_meta), "rule"),
    ("PhishOFF combined\n(stacking + noisy-OR fusion)", acc(final >= pol.block_threshold), "all"),
]
base = acc(np.zeros_like(y))                            # accuracy of blocking nothing
for n, v, _ in res:
    print(f"{n.replace(chr(10), ' '):55s} {v:.2f}%")
print(f"{'Block nothing (reference)':55s} {base:.2f}%")

# ---- figure ------------------------------------------------------------------------------------
res = res[::-1]                                          # first model at the top
COL = {"ml": LIGHT, "rule": RULE, "all": BLUE}
fig, ax = plt.subplots(figsize=(7.2, 4.4))
bars = ax.barh([n for n, _, _ in res], [v for _, v, _ in res], height=0.6,
               color=[COL[k] for _, _, k in res], zorder=2)
for b, (_, v, _) in zip(bars, res):
    ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, color=INK2)
ax.set_xlim(0, 100); ax.set_xlabel("Accuracy on held-out test set (%)"); ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", colors=INK2)
ax.axvline(base, color=INK2, lw=1, ls="--", zorder=3)
ax.text(base, len(res) - 0.45, f"block nothing ({base:.1f}%)", ha="center", va="bottom", fontsize=8, color=INK2)
ax.legend(handles=[Patch(color=LIGHT, label="ML model"), Patch(color=RULE, label="Rule detector (targets one attack type)"),
                   Patch(color=BLUE, label="All combined")],
          loc="lower left", bbox_to_anchor=(0, 1.04), ncol=3, fontsize=8.5)
fig.savefig(os.path.join(a.out, "fig6_model_contribution.png"), bbox_inches="tight")
print("wrote", os.path.join(a.out, "fig6_model_contribution.png"))
