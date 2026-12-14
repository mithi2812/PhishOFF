"""Paper figures (300 dpi PNG) from the held-out REAL test split. Usage: python scripts/make_figures.py [--csv data/combined_v2_replace.csv]

  fig1_ablation.png          accuracy / detection / false alarms as layers are added
  fig2_roc.png               ROC: old (synthetic) model vs new model vs full system
  fig3_feature_importance.png top-10 Random Forest features
  fig4_confusion_matrix.png  full system decisions
  fig5_per_threat.png        blocked vs flagged per threat type
Numbers behind every figure -> results/figures/figures.md (captions + data tables).
"""
import argparse, os, random, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from phishoff.dataset import load_csv
from phishoff.engine import PhishOff
from phishoff.model import DomainClassifier
from phishoff.risk import align_ml, fuse, Policy

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=os.path.join(ROOT, "data", "combined_v2_replace.csv"))
ap.add_argument("--test-idx", default=os.path.join(ROOT, "models", "test_idx.npy"), help="held-out rows saved by train_hybrid.py")
ap.add_argument("--old-model", default=os.path.join(ROOT, "models", "backup_synthetic", "phishoff_rf.joblib"))
ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---- style (validated palette: blue / orange / aqua; ink tokens for all text) -----------------
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ = ["#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#104281"]
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300, "legend.frameon": False,
})

def finish(fig, name, title, subtitle):
    h = fig.get_size_inches()[1]                     # place title/subtitle a fixed distance above the plot, any figure height
    fig.text(0.01, 1 + 0.40 / h, title, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.01, 1 + 0.14 / h, subtitle, ha="left", fontsize=9.5, color=INK2)
    fig.savefig(os.path.join(a.out, name), bbox_inches="tight")
    plt.close(fig)

# ---- data: the held-out test split -------------------------------------
rows = load_csv(a.csv)
y_all = np.array([r[1] for r in rows])
if os.path.exists(a.test_idx):                            # the exact test split used by train_hybrid.py
    test = [rows[i] for i in np.load(a.test_idx)]
else:
    _, test = train_test_split(rows, test_size=0.25, stratify=y_all, random_state=42)
y = np.array([r[1] for r in test]); cats = [r[2] for r in test]
eng = PhishOff()
old = DomainClassifier.load(a.old_model)
pol = Policy()

ml, ml_lex, typo, final, p_old = [], [], [], [], []
for d, lab, cat, meta in test:
    eng.tunnel = type(eng.tunnel)()                       # no behavioural carry-over between samples
    v = eng.analyze(d, meta=meta, enforce=False)
    ml.append(v.components.get("ml", 0.0)); typo.append(v.components.get("typosquat", 0.0)); final.append(v.risk)
    ml_lex.append(eng.clf.predict_proba(d, None)); p_old.append(old.predict_proba(d, meta))
ml, ml_lex, typo, final, p_old = map(np.array, (ml, ml_lex, typo, final, p_old))
n_ben, n_mal = int((y == 0).sum()), int((y == 1).sum())

def scores(pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {"acc": float((pred == y).mean()), "rec": tp / n_mal, "fpr": fp / n_ben}

rng = random.Random(1)
known_bad = np.array([lab == 1 and rng.random() < 0.30 for lab in y])     # RPZ feed that already knows 30% of threats
W = {"ml": .95, "typosquat": .9, "tunneling": .95, "metadata": .6}
# Layers are cumulative on top of the RPZ feed, as in the deployed pipeline (RPZ answers first).
abl = [("RPZ blocklist\nonly", scores(known_bad.astype(int))),
       ("+ Random Forest\n(name only)", scores((known_bad | (ml_lex >= eng.clf.threshold)).astype(int))),
       ("+ WHOIS/DNS\nmetadata", scores((known_bad | (ml >= eng.clf.threshold)).astype(int))),
       ("+ Typosquat\nrules", scores((known_bad | (fuse(align_ml(ml, eng.clf.threshold, pol), typo, 0, 0, W) >= pol.block_threshold)).astype(int))),
       ("Full PhishOFF\n(risk fusion)", scores((known_bad | (final >= pol.block_threshold)).astype(int)))]

# ---- Fig 1: ablation (grouped bars, one % axis) ---------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 4.4))
x = np.arange(len(abl)); w = 0.26
for i, (key, lab, colr) in enumerate((("acc", "Accuracy", BLUE), ("rec", "Detection rate", ORANGE), ("fpr", "False-alarm rate", AQUA))):
    vals = [s[key] * 100 for _, s in abl]
    bars = ax.bar(x + (i - 1) * w, vals, w - 0.03, color=colr, label=lab, zorder=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xticks(x, [n for n, _ in abl], fontsize=9, color=INK2)
ax.set_ylim(0, 105); ax.set_ylabel("Percent of test domains"); ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", ncol=3, fontsize=9, bbox_to_anchor=(0, 1.0))
finish(fig, "fig1_ablation.png", "Adding detection layers", f"{len(test):,} unseen real domains (CIC-Bell-DNS-2021); RPZ feed assumed to know 30% of threats - lower false alarms are better")

# ---- Fig 2: ROC ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 5.0))
roc = []
for p, lab, colr in ((p_old, "Old model (synthetic data)", AQUA), (ml, "New Random Forest", ORANGE), (final, "Full PhishOFF system", BLUE)):
    fpr, tpr, _ = roc_curve(y, p); auc = roc_auc_score(y, p); roc.append((lab, auc))
    ax.plot(fpr * 100, tpr * 100, color=colr, lw=2, solid_capstyle="round", label=f"{lab}  (AUC {auc:.2f})")
ax.plot([0, 100], [0, 100], color=AXIS, lw=1, zorder=0)
ax.text(62, 55, "random guess", color=MUTED, fontsize=8.5, rotation=40)
ax.set_xlim(0, 100); ax.set_ylim(0, 101)
ax.set_xlabel("False-alarm rate (%)"); ax.set_ylabel("Detection rate (%)")
ax.legend(loc="lower right", fontsize=8.8)
finish(fig, "fig2_roc.png", "ROC curves", f"{len(test):,} unseen real domains - curves further up-left are better")

# ---- Fig 3: feature importance (single series -> no legend) -------------------------------
NICE = {"rare_bigram_ratio": "Rare letter-pair share", "length": "Name length", "num_labels": "Number of dots", "sub_depth": "Subdomain depth", "label_length": "Main-label length",
        "digit_ratio": "Share of digits", "hyphen_count": "Hyphens", "entropy": "Randomness (entropy)", "label_entropy": "Main-label randomness",
        "vowel_ratio": "Vowel ratio", "max_consonant_run": "Longest consonant run", "max_digit_run": "Longest digit run",
        "has_digit_letter_mix": "Digits mixed with letters", "suspicious_tld": "High-abuse ending (.tk, .xyz...)",
        "keyword_hits": "Phishing keywords", "is_punycode": "Punycode", "has_ip_like": "IP-like label", "underscore_count": "Underscores",
        "word_coverage": "Made of real words", "meta_available": "WHOIS data available", "age_days_log": "Domain age (WHOIS)",
        "reg_length_days": "Registration length", "days_to_expiry": "Days to expiry", "privacy_protected": "WHOIS privacy",
        "nameserver_count": "Nameserver count", "a_record_count": "Number of IP addresses", "min_ttl_log": "DNS TTL", "mx_present": "Mail records"}
META = {"meta_available", "age_days_log", "reg_length_days", "days_to_expiry", "privacy_protected", "nameserver_count",
        "a_record_count", "min_ttl_log", "mx_present"}
imp = sorted(zip(eng.clf.feature_names, eng.clf.rf.feature_importances_), key=lambda t: -t[1])[:10][::-1]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
cols = [ORANGE if n in META else BLUE for n, _ in imp]
bars = ax.barh([NICE.get(n, n.replace("_", " ").capitalize()) for n, _ in imp], [v * 100 for _, v in imp], height=0.6, color=cols, zorder=2)
for b, (_, v) in zip(bars, imp):
    ax.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%", va="center", fontsize=8.5, color=INK2)
ax.set_xlabel("Share of the model's decisions (%)"); ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", colors=INK2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="From the domain name"), Patch(color=ORANGE, label="From WHOIS / DNS metadata")],
          loc="lower right", fontsize=9)
finish(fig, "fig3_feature_importance.png", "What the Random Forest relies on", "Top 10 features, mean decrease in impurity")

# ---- Fig 4: confusion matrix (sequential blue) ---------------------------------------------
pred = (final >= pol.block_threshold).astype(int)
cm = np.array([[int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum())],
               [int(((pred == 0) & (y == 1)).sum()), int(((pred == 1) & (y == 1)).sum())]])
fig, ax = plt.subplots(figsize=(5.0, 4.3))
share = cm / cm.sum(axis=1, keepdims=True)
from matplotlib.colors import LinearSegmentedColormap
ax.imshow(share, cmap=LinearSegmentedColormap.from_list("b", SEQ), vmin=0, vmax=1)
names = [["Correctly allowed", "False alarm"], ["Missed", "Correctly blocked"]]
for i in range(2):
    for j in range(2):
        dark = share[i, j] > 0.55
        ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]*100:.1f}%\n{names[i][j]}", ha="center", va="center",
                fontsize=9.5, color="white" if dark else INK)
ax.set_xticks([0, 1], ["Allowed", "Blocked"]); ax.set_yticks([0, 1], ["Truly safe", "Truly malicious"])
ax.set_xlabel("PhishOFF decision"); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(colors=INK2, length=0)
finish(fig, "fig4_confusion_matrix.png", "Full system decisions", f"{len(test):,} unseen real domains - % of each true class")

# ---- Fig 5: per threat type, blocked + flagged (stacked, 2px surface gap) ------------------
thr = [c for c in ("phishing", "malware", "spam", "dga") if c in cats]          # threat categories present in the test set
blk = [float(np.mean([final[i] >= pol.block_threshold for i in range(len(test)) if cats[i] == c])) * 100 for c in thr]
flg = [float(np.mean([pol.monitor_threshold <= final[i] < pol.block_threshold for i in range(len(test)) if cats[i] == c])) * 100 for c in thr]
cnt = [sum(1 for c2 in cats if c2 == c) for c in thr]
fig, ax = plt.subplots(figsize=(7.0, 3.4))
lbl = [f"{c.capitalize()}  (n={n})" for c, n in zip(thr, cnt)]
b1 = ax.barh(lbl, blk, height=0.55, color=BLUE, label="Blocked", zorder=2, edgecolor="white", linewidth=2)
b2 = ax.barh(lbl, flg, left=blk, height=0.55, color=ORANGE, label="Flagged for review", zorder=2, edgecolor="white", linewidth=2)
for bb, bf, v1, v2 in zip(b1, b2, blk, flg):
    ax.text(v1 + v2 + 1, bb.get_y() + bb.get_height() / 2, f"{v1:.0f}% blocked, {v1+v2:.0f}% blocked or flagged",
            va="center", fontsize=8.5, color=INK2)
ax.set_xlim(0, 135); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Share of threats (%)")
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", colors=INK2); ax.invert_yaxis()
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9, ncol=2)
finish(fig, "fig5_per_threat.png", "Detection by threat type", "Full PhishOFF system on unseen real domains")

# ---- data tables + captions ----------------------------------------------------------------
L = ["# PhishOFF paper figures", "", f"Test set: {len(test):,} unseen real domains, the held-out 20% of `data/combined_v2_replace.csv` (Tranco, DGA, phishing lists, abuse.ch malware, CIC-Bell-DNS-2021 benign/phishing; split grouped by registrable domain) ({n_ben:,} benign, {n_mal:,} malicious).", "",
     "## Fig. 1 - Ablation", "Caption: *Accuracy, detection rate and false-alarm rate as detection layers are added on top of an RPZ feed (assumed to already know 30% of the threats; the rest are unseen, zero-day domains).*", "",
     "| Configuration | Accuracy | Detection | False alarms |", "|---|---|---|---|"]
L += [f"| {n.replace(chr(10), ' ')} | {s['acc']*100:.1f}% | {s['rec']*100:.1f}% | {s['fpr']*100:.1f}% |" for n, s in abl]
L += ["", "## Fig. 2 - ROC", "Caption: *ROC curves of the synthetic-trained model, the new Random Forest and the full fused system.*", "",
      "| Model | AUC |", "|---|---|"] + [f"| {n} | {auc:.3f} |" for n, auc in roc]
L += ["", "## Fig. 3 - Feature importance", "Caption: *Top-10 Random Forest features (orange = WHOIS/DNS metadata).*", "",
      "| Feature | Importance |", "|---|---|"] + [f"| {NICE.get(n, n.replace('_', ' ').capitalize())} | {v*100:.1f}% |" for n, v in imp[::-1]]
L += ["", "## Fig. 4 - Confusion matrix", "Caption: *Decisions of the full system at the block threshold (risk >= 60).*", "",
      f"| | Allowed | Blocked |", "|---|---|---|", f"| Truly safe | {cm[0,0]:,} | {cm[0,1]:,} |", f"| Truly malicious | {cm[1,0]:,} | {cm[1,1]:,} |"]
L += ["", "## Fig. 5 - Per threat type", "Caption: *Share of each threat type blocked, or blocked/flagged for review, by the full system.*", "",
      "| Threat | n | Blocked | Blocked or flagged |", "|---|---|---|---|"] + [f"| {c} | {n} | {v1:.1f}% | {v1+v2:.1f}% |" for c, n, v1, v2 in zip(thr, cnt, blk, flg)]
with open(os.path.join(a.out, "figures.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L))
