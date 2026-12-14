"""Build the PDF update report from saved result files. Typed-in numbers: the 18 Oct history (UPDATES.md) and the
validation experiment table (models/experiment_accuracy.log, experiment_brand.log, train_stacked.log).

  python scripts/make_update_report.py [--out results/PhishOFF_Update_Report_2026-10-25.pdf]

Reads: models/metrics.json (new model), models/backup_v2_tagged/metrics.json (previous model),
       models/breakdown_by_source.json, results/evaluation.json (full system, real held-out rows),
       data/ct_cache.jsonl (CT pilot progress).
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "results", "PhishOFF_Update_Report_2026-10-25.pdf"))
a = ap.parse_args()
P = lambda *p: os.path.join(ROOT, *p)
load = lambda p: json.load(open(p))

new, old = load(P("models", "metrics.json")), load(P("models", "backup_v2_tagged", "metrics.json"))
brk = load(P("models", "breakdown_by_source.json"))
ev = load(P("results", "evaluation.json"))
assert ev.get("n_eval") == new["n_test"], "results/evaluation.json is not the real held-out run - rerun evaluate.py --csv"
ct_n = sum(1 for _ in open(P("data", "ct_cache.jsonl"))) if os.path.exists(P("data", "ct_cache.jsonl")) else 0
FULL_OLD = 0.8902   # full-system accuracy in the 18 Oct report
pct = lambda v, d=2: f"{v * 100:.{d}f}%"

# ---- fonts / styles ------------------------------------------------------------------------------
FD = "C:/Windows/Fonts"
try:
    pdfmetrics.registerFont(TTFont("Arial", f"{FD}/arial.ttf")); pdfmetrics.registerFont(TTFont("Arial-Bold", f"{FD}/arialbd.ttf"))
    pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold"); F, FB = "Arial", "Arial-Bold"
except Exception:
    F, FB = "Helvetica", "Helvetica-Bold"
INK, BLUE, MUTED, GREEN, ORANGE = colors.HexColor("#1f2937"), colors.HexColor("#1d4ed8"), colors.HexColor("#6b7280"), \
    colors.HexColor("#15803d"), colors.HexColor("#c2410c")
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName=F, fontSize=10, leading=14, textColor=INK, spaceAfter=6)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11, textColor=MUTED)
h1 = ParagraphStyle("h1", parent=body, fontName=FB, fontSize=17, leading=21, textColor=BLUE, spaceBefore=10, spaceAfter=8)
h2 = ParagraphStyle("h2", parent=body, fontName=FB, fontSize=12, leading=15, textColor=INK, spaceBefore=8, spaceAfter=5)
cell = ParagraphStyle("c", parent=body, fontSize=9, leading=11.5, spaceAfter=0)
cellb = ParagraphStyle("cb", parent=cell, fontName=FB)
head = ParagraphStyle("hd", parent=cell, fontName=FB, textColor=colors.white)


def table(rows, widths, bold_first=False, highlight=None):
    data = [[Paragraph(str(c), head) for c in rows[0]]] + \
           [[Paragraph(str(c), cellb if (bold_first and j == 0) or (highlight is not None and i == highlight) else cell)
             for j, c in enumerate(r)] for i, r in enumerate(rows[1:])]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#e5e7eb")),
          ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
    st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f8fafc")) for i in range(2, len(data), 2)]
    if highlight is not None:
        st.append(("BACKGROUND", (0, highlight + 1), (-1, highlight + 1), colors.HexColor("#e0ecff")))
    t.setStyle(TableStyle(st)); return t


def callout(text, bg="#eff6ff", bar=BLUE):
    t = Table([[Paragraph(text, body)]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)), ("LINEBEFORE", (0, 0), (0, -1), 3, bar),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def kpis(items):
    big = lambda v, c: Paragraph(f'<font name="{FB}" size="20" color="{c}">{v}</font>', ParagraphStyle("k", alignment=TA_CENTER, leading=24))
    lab = lambda s: Paragraph(s, ParagraphStyle("kl", parent=small, alignment=TA_CENTER))
    t = Table([[big(v, c) for v, _, c in items], [lab(l) for _, l, _ in items]], colWidths=[42.5 * mm] * len(items))
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
                           ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f9fafb")),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


# ---- charts --------------------------------------------------------------------------------------
FIG = P("results", "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
steps = [("v1, random split\n(leaky)", 0.8881), ("v1, grouped split\n(honest)", 0.8754), ("v2 data\n(abuse.ch malware)", 0.8819),
         ("tagged n-gram\n(18 Oct)", old["accuracy"]), ("stacked model\n(25 Oct)", new["accuracy"])]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
cols = ["#c7c7bd"] * 4 + ["#2563eb"]
bars = ax.bar(range(len(steps)), [v * 100 for _, v in steps], color=cols, width=0.6)
for b, (_, v) in zip(bars, steps):
    ax.text(b.get_x() + b.get_width() / 2, v * 100 + 0.15, f"{v * 100:.2f}%", ha="center", fontsize=9, fontweight="bold")
ax.axhline(94, ls="--", color="#c2410c", lw=1); ax.text(4.35, 94.15, "target 94%", color="#c2410c", fontsize=8.5, ha="right")
ax.set_xticks(range(len(steps))); ax.set_xticklabels([s for s, _ in steps], fontsize=8.5)
ax.set_ylim(85, 95.5); ax.set_ylabel("Test accuracy (%)"); ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{FIG}/report_progression.png", dpi=200); plt.close(fig)

lab = lambda r: f"{r['category'].capitalize()}\n({r['source']})".replace("Dga", "DGA")
fig, ax = plt.subplots(figsize=(7.2, 2.7))
xs = range(len(brk["new"]["by_type"]))
ax.bar([x - 0.2 for x in xs], [r["acc"] * 100 for r in brk["old"]["by_type"]], 0.4, color="#c7c7bd", label="18 Oct model")
ax.bar([x + 0.2 for x in xs], [r["acc"] * 100 for r in brk["new"]["by_type"]], 0.4, color="#2563eb", label="25 Oct model")
for x, r in zip(xs, brk["new"]["by_type"]):
    ax.text(x + 0.2, r["acc"] * 100 + 1, f"{r['acc'] * 100:.1f}", ha="center", fontsize=8)
ax.set_xticks(list(xs)); ax.set_xticklabels([lab(r) for r in brk["new"]["by_type"]], fontsize=7.5)
ax.set_ylim(0, 105); ax.set_ylabel("Handled correctly (%)"); ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)
ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{FIG}/report_by_source.png", dpi=200); plt.close(fig)

# ---- document ------------------------------------------------------------------------------------
E = ev["ablation"]["E. Full PhishOff (fusion)"]
story = [Paragraph('<font color="#1d4ed8"><b>PhishOFF</b></font>', body),
         Paragraph("Accuracy Update Report", ParagraphStyle("t", parent=h1, fontSize=26, leading=30, textColor=INK, spaceBefore=0)),
         Paragraph("Model improvements since the 18 October report · 25 October 2026", ParagraphStyle("st", parent=body, fontSize=12, textColor=MUTED)),
         Spacer(1, 6),
         callout(f"<b>In one sentence:</b> a new stacked model raises accuracy on <b>{new['n_test']:,} real domains it never saw</b> "
                 f"from <b>{pct(old['accuracy'])}</b> to <b>{pct(new['accuracy'])}</b>, and detection of phishing on hacked "
                 f"websites from 37% to 64%. The 94% target is not reached yet; section 4 explains what is still needed."),
         Spacer(1, 10),
         kpis([(pct(new["accuracy"]), "model accuracy<br/>(was " + pct(old["accuracy"]) + ")", "#15803d"),
               (pct(E["accuracy"]), "full-system accuracy<br/>(was " + pct(FULL_OLD) + ")", "#1d4ed8"),
               (pct(new["roc_auc"]), "ROC-AUC<br/>(was " + pct(old["roc_auc"]) + ")", "#1d4ed8"),
               (pct(new["false_positive_rate"]), "safe sites wrongly flagged<br/>(was " + pct(old["false_positive_rate"]) + ")", "#c2410c")]),
         Spacer(1, 12),
         Paragraph("Accuracy progression", h1),
         Paragraph("Every bar is measured on unseen real test domains with the same honest protocol from step 2 onwards "
                   "(no registered domain appears in both training and test data).", body),
         Image(f"{FIG}/report_progression.png", width=170 * mm, height=170 * mm * 3.4 / 7.2),
         Paragraph("The first bar is shown for history only: its random split let 9% of test domains share a registered domain "
                   "with training data, which inflated the score.", small),
         PageBreak()]

# 1. error analysis
story += [Paragraph("1. Where the errors were (18 Oct model)", h1),
          Paragraph(f"Before changing anything, the {old['confusion_matrix']['fp'] + old['confusion_matrix']['fn']:,} test errors of the "
                    f"previous model were analysed. {old['confusion_matrix']['fn']:,} were missed malicious domains and only "
                    f"{old['confusion_matrix']['fp']:,} were false alarms.", body),
          table([["Finding", "Evidence", "What it means"],
                 ["Phishing on hacked sites is almost undetectable by name", "CIC-Bell-DNS-2021 phishing: 37.2% correct (189 of 301 missed)",
                  "These are real businesses' websites that were compromised; their names look normal."],
                 ["Malware names look like small businesses", "Malware: 76.0% correct; misses such as trucktrailersparts.com, littlewonderseeds.com",
                  "Name-only information is close to its limit for this group."],
                 ["Malware data is mostly ThreatFox", "ThreatFox rows 76.7% correct, URLhaus-only rows 64.6% (only 144 rows)",
                  "Cleaning URLhaus further would change little."],
                 ["Many errors are borderline", "761 of 1,611 errors had a score within 0.2 of the threshold",
                  "A better way of combining the models could fix part of them."],
                 ["No label conflicts", "0 domains with both labels", "Data is consistent."]], [52, 60, 58]),
          Spacer(1, 6),
          Paragraph("2. Experiments (chosen on validation data only)", h1),
          Paragraph("Each idea was tried on the validation split (about 14,400 domains). The test split was not used until the final model "
                    "had been chosen.", body),
          table([["Variant", "Validation accuracy", "Kept?"],
                 ["A. Previous model: n-gram + Random Forest, fixed weighted blend", "87.95%", "baseline"],
                 ["B. Character-level CNN (deep learning) alone", "86.15%", "no"],
                 ["C. Blend A + CNN", "87.95% (CNN weight chosen as 0)", "no - adds nothing"],
                 ["A + brand / typosquat and hosting-platform features", "87.91%", "no - adds nothing"],
                 ["D. Stacking with CNN", "88.76%", "no - CNN not needed"],
                 ["D'. Stacking: gradient boosting over the 29 features + n-gram score", "88.81% (best of 3 settings)", "yes"]],
                [100, 45, 25], highlight=5),
          Spacer(1, 4),
          Paragraph("<b>Why stacking helps:</b> the old model mixed the two scores with one fixed weight (80% n-gram, 20% forest). "
                    "The stacker is a gradient-boosted tree model that learns <i>when</i> to trust the letter-pattern score and when "
                    "to trust the structural features (length, randomness, TLD...). Its training uses <i>out-of-fold</i> n-gram scores "
                    "(5 grouped folds), so it never sees scores from a model that was trained on the same domains.", body),
          Paragraph("<b>Why the CNN and brand features were dropped:</b> the CNN learned the same letter patterns the n-gram model "
                    "already uses, and brand look-alikes are rare in this data and already caught by the n-gram model and the "
                    "typosquat layer. Both would add cost without benefit, so the model stays lightweight.", body),
          PageBreak()]

# 3. results
cm = new["confusion_matrix"]
row = lambda k, f=pct: [k[0], f(old[k[1]]), f(new[k[1]]), f"{(new[k[1]] - old[k[1]]) * 100:+.2f} pts"]
story += [Paragraph("3. Results on the unseen test set", h1),
          Paragraph(f"Test set: {new['n_test']:,} domains (same rows as the 18 Oct report). Final model retrained on "
                    f"{new['n_train']:,} train + validation domains, threshold {new['threshold']:.2f} chosen on validation.", body),
          table([["Measure", "18 Oct", "25 Oct", "Change"]] + [row(k) for k in
                 [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall (detection rate)", "recall"), ("F1 score", "f1"),
                  ("ROC-AUC", "roc_auc"), ("False-positive rate", "false_positive_rate")]] +
                [["Single-query latency", f"{old['single_query_latency_ms']:.1f} ms", f"{new['single_query_latency_ms']:.1f} ms", ""]],
                [60, 35, 35, 40], bold_first=True),
          Spacer(1, 6),
          table([["", "Predicted safe", "Predicted malicious"],
                 ["Actually safe", f"{cm['tn']:,} (TN)", f"{cm['fp']:,} (FP)"],
                 ["Actually malicious", f"{cm['fn']:,} (FN)", f"{cm['tp']:,} (TP)"]], [50, 50, 50], bold_first=True),
          Paragraph(f"Missed malicious domains fell from {old['confusion_matrix']['fn']:,} to {cm['fn']:,}; false alarms rose "
                    f"slightly from {old['confusion_matrix']['fp']:,} to {cm['fp']:,}.", small),
          Paragraph("3.1 By type of website", h2),
          Image(f"{FIG}/report_by_source.png", width=160 * mm, height=160 * mm * 2.7 / 7.2),
          table([["Type", "Data source", "Test names", "18 Oct", "25 Oct"]] +
                [[o["category"].replace("dga", "DGA malware").capitalize() if o["category"] != "dga" else "DGA malware",
                  o["source"], f"{o['n']:,}", pct(o["acc"], 1), pct(n["acc"], 1)]
                 for o, n in zip(brk["old"]["by_type"], brk["new"]["by_type"])], [32, 50, 28, 30, 30], bold_first=True),
          Paragraph("For safe sites, “handled correctly” means allowed; for all other types it means detected.", small),
          PageBreak(),
          Paragraph("3.2 By benchmark", h2),
          table([["Benchmark", "Test names", "18 Oct", "25 Oct"]] +
                [[k, f"{v['n']:,}", pct(old["groups"][k]["accuracy"]), pct(v["accuracy"])] for k, v in new["groups"].items()],
                [80, 30, 30, 30], bold_first=True),
          Paragraph("3.3 Full PhishOFF system (all layers, same test domains)", h2),
          table([["Configuration", "Accuracy", "Precision", "Recall", "F1", "FPR"]] +
                [[k, pct(v["accuracy"]), pct(v["precision"]), pct(v["recall"]), pct(v["f1"]), pct(v["fpr"])]
                 for k, v in ev["ablation"].items()], [62, 22, 22, 22, 20, 22], bold_first=True),
          Paragraph(f"The static-blocklist baseline assumes the list already knows {int(ev['blocklist_coverage_assumed'] * 100)}% of the "
                    f"malicious domains and none of the zero-day ones. Full-system latency: {ev['latency_ms']['cold_per_query']:.1f} ms "
                    f"per new query, {ev['latency_ms']['warm_cache_per_query']:.1f} ms when cached (measured while other "
                    f"training jobs were running on the same laptop; the 18 Oct figures were 24.4 ms / 0.03 ms).", small)]

# 4-6
gap = 0.94 - new["accuracy"]
story += [Paragraph("4. How far is 94%?", h1),
          callout(f"The model is at <b>{pct(new['accuracy'])}</b>. Reaching 94% means about <b>{round(gap * new['n_test']):,} fewer "
                  f"errors</b> out of {cm['fp'] + cm['fn']:,}. Two experiments (deep learning, brand features) gave no gain, which "
                  "shows the information in the domain <i>name</i> is close to used up. The remaining errors are mostly "
                  "ordinary-looking malware and phishing names, so further gains need <b>information beyond the name</b>.",
                  bg="#fff7ed", bar=ORANGE),
          Spacer(1, 6),
          Paragraph("5. Next steps", h1),
          table([["Step", "Why", "Status"],
                 ["Certificate-transparency (CT) features from crt.sh: age of first certificate, issuer, names on it",
                  "CT logs are permanent, so they also exist for domains that were taken down. Live WHOIS/DNS would leak the "
                  "answer (dead lookup = malicious), so only first-certificate facts are used.",
                  f"Pilot running: {ct_n:,} of 2,000 domains fetched (crt.sh is slow, about 10-40 s per lookup)"],
                 ["Benign data from less popular sites (Tranco rank 100k-1M) and hyphenated names",
                  "Benign names now come from the top 100k only, so the model may learn 'unknown = malicious'. "
                  "Makes the model fairer in real use.", "Planned"],
                 ["Report 'attacker-registered domains' separately from hacked sites",
                  "Hacked legitimate websites cannot be told apart by name; reporting them separately shows both "
                  "numbers honestly, with the rule fixed before testing.", "Planned"]], [55, 75, 40]),
          Spacer(1, 6),
          KeepTogether([Paragraph("6. Files added or changed", h1),
          table([["File", "Purpose"],
                 ["phishoff/model.py", "Optional stacker (gradient boosting) used for scoring; explanations rescaled to its score"],
                 ["scripts/train_hybrid.py", "Tries the stacker on validation and keeps it when better (out-of-fold n-gram scores)"],
                 ["scripts/experiment_accuracy.py", "Validation-only experiments: CNN, blends, stacking, brand features"],
                 ["phishoff/charcnn.py", "Character-level CNN (experiment only, not in the final model)"],
                 ["phishoff/features.py", "Brand/typosquat and hosting-platform features (experiment); shared platform list"],
                 ["scripts/fetch_ct.py", "Resumable crt.sh collector for the CT pilot (data/ct_cache.jsonl)"],
                 ["scripts/make_update_report.py", "This report, generated from the saved result files"],
                 ["models/phishoff_rf.joblib, metrics.json", "New model; previous model kept in models/backup_v2_tagged/"]], [62, 108]),
          Paragraph("All 49 automated tests pass with the new model.", small)])]


def frame(c, d):
    c.saveState(); c.setFont(F, 8); c.setFillColor(MUTED)
    c.drawString(20 * mm, 12 * mm, "PhishOFF – Accuracy Update Report (25 Oct 2026)")
    c.drawRightString(190 * mm, 12 * mm, f"Page {d.page}")
    c.setStrokeColor(colors.HexColor("#e5e7eb")); c.line(20 * mm, 15 * mm, 190 * mm, 15 * mm); c.restoreState()


doc = SimpleDocTemplate(a.out, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=22 * mm,
                        title="PhishOFF Accuracy Update Report", author="PhishOFF project")
doc.build(story, onFirstPage=frame, onLaterPages=frame)
print("saved", a.out)
