"""Figure 1: flow chart of the experiments (replaces the former table of leakage conditions).

Usage: python reanalysis/flowchart.py [output.png]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "tables" / "figure1_flowchart.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
INK, EDGE, QUIET = "#1A1A1A", "#7A7A7A", "#555555"
FILL = {"ref": "#E7F0FA", "a": "#FFFFFF", "new": "#FCEBDD", "other": "#F2F2F2"}
LINE = {"ref": "#2B6CB0", "a": EDGE, "new": "#B4451F", "other": EDGE}


def box(ax, x, y, w, h, title, lines, kind="a"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=FILL[kind], ec=LINE[kind], lw=1.3 if kind in ("ref", "new") else 0.9))
    ax.text(x + 0.08, y + h - 0.16, title, fontsize=8, fontweight="bold", color=INK, va="top")
    for i, t in enumerate(lines):
        ax.text(x + 0.08, y + h - 0.47 - 0.25 * i, t, fontsize=7, color=INK, va="top")


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=EDGE, lw=0.9,
                                 shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(7.2, 7.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10.6)
ax.axis("off")

# top: data and reference
box(ax, 0.1, 9.55, 9.8, 0.95, "Two public CIS cohorts",
    ["Mexico (MX), n = 273, 125 converters;  Lithuania (LT), n = 138, 49 converters",
     "Missingness screen by outcome before any model (E)"], "other")
arrow(ax, (5.0, 9.55), (5.0, 9.25))
box(ax, 0.1, 8.0, 9.8, 1.25, "Reference pipeline: leakage-controlled benchmark (B1–B4)",
    ["Imputation, rounding of binary variables and scaling fitted on training folds only",
     "LR, RF, XGBoost, SVM; nested cross-validation, 5 outer × 5 inner folds, 10 repeats",
     "B1 MX and B2 LT on the nine common variables; B3 MX and B4 LT on the full sets"], "ref")

# three branches
for x in (1.65, 5.0, 8.35):
    arrow(ax, (x, 8.0), (x, 7.7))
ax.text(0.1, 7.55, "EXPERIMENT A: LEAKAGE AUDIT, ONE STEP CHANGED AT A TIME", fontsize=7.5,
        fontweight="bold", color=QUIET, va="top")

# column 1: outcome-dependent predictors
box(ax, 0.1, 4.95, 3.1, 2.35, "Outcome-linked predictors",
    ["A1   EDSS, whole-cohort mean", "A1b  EDSS, imputed in folds",
     "A7   radiologist's MS-specificity", "        variables (LT)",
     "Rerun of one published notebook"], "a")
box(ax, 0.1, 2.75, 3.1, 1.6, "Numerical-trace controls",
    ["A1c  A1b, EDSS rounded after", "        imputation (RF, XGBoost)",
     "A1d  AUC of −|x − round(x)| alone,", "        no model"], "new")
arrow(ax, (1.65, 4.95), (1.65, 4.35))

# column 2: resampling, preprocessing, selection
box(ax, 3.45, 4.95, 3.1, 2.35, "Steps outside the folds",
    ["A2   SMOTE before splitting", "A2c  SMOTE in training folds", "A2r  whole-cohort synthetic",
     "        patients, training folds only", "A3   whole-cohort preprocessing", "A4   whole-cohort feature selection",
     "A4c  the same selection in folds"], "a")

# column 3: single split selection
box(ax, 6.8, 4.95, 3.1, 2.35, "100 single 80/20 splits",
    ["A5   best of all candidates chosen", "        on the test part", "A6g  same candidates, chosen by",
     "        inner CV on the training part", "A6   each model tuned on training", "A6f  each model at fixed settings"], "a")

# bottom: C and D
for x in (5.0, 8.35):
    arrow(ax, (x, 4.95), (x, 4.35))
box(ax, 3.45, 2.75, 6.45, 1.6, "Experiments C and D, sensitivity analyses",
    ["C1 MX → LT, C2 LT → MX: trained on one cohort, tested on the other",
     "D: SHAP importance on the outer test folds of B1 and B2",
     "S1, S2: B1, B2, C1, C2 without spinal or cortical/juxtacortical lesions"], "other")

# legend
for i, (k, t) in enumerate([("ref", "reference"), ("a", "leakage conditions, controls"),
                            ("new", "added in this revision")]):
    x0 = 0.1 + 3.2 * i
    ax.add_patch(FancyBboxPatch((x0, 2.25), 0.3, 0.2, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=FILL[k], ec=LINE[k], lw=1.0))
    ax.text(x0 + 0.4, 2.35, t, fontsize=7, color=QUIET, va="center")

ax.set_ylim(2.1, 10.6)
fig.savefig(OUT)
print(OUT)
