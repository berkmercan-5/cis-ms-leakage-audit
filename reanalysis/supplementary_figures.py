"""Supplementary Figures S1 (timeline) and S2 (EDSS values after imputation).

S2 panel a: for repeat 1 of the 10 x 5 cross-validation (StratifiedKFold, random_state=0),
the A1b imputer (src/pipeline.py, iterative imputer with Bayesian ridge, no outcome column)
is fitted on each training fold and applied to its test fold, so each patient appears once.
Panel b: the imputed values of the rerun of Daniel et al.'s notebook
(results/tables/supp_daniel_rerun_imputed.csv, written by reanalysis/daniel_rerun.py).
Also writes results/tables/supp_a1b_imputed_edss.csv (all 10 repeats) and prints the ranges
quoted in the text.

Usage: python reanalysis/supplementary_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import F_COMMON, MX_LEAKY, load  # noqa: E402
from experiments import binary_mask  # noqa: E402
from pipeline import preprocessor  # noqa: E402

TABLES, FIGS = ROOT / "results" / "tables", ROOT / "results" / "tables"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                     "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
CONV, NON, EDGE, INK, QUIET = "#B4451F", "#2B6CB0", "#7A7A7A", "#1A1A1A", "#555555"


def a1b_imputed():
    mx = load("MX")
    feats = F_COMMON + MX_LEAKY
    X, y = mx[feats].to_numpy(float), mx["y"].to_numpy(int)
    rows = []
    for r in range(10):
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(X, y)):
            Xt = Pipeline(preprocessor("rf", binary_mask(feats))).fit(X[tr]).transform(X[te])
            for k, i in enumerate(te):
                rows.append({"repeat": r, "fold": f, "patient": int(i), "y": int(y[i]),
                             "edss_initial": Xt[k, feats.index("edss_initial")],
                             "edss_final": Xt[k, feats.index("edss_final")]})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "supp_a1b_imputed_edss.csv", index=False)
    for col in ["edss_initial", "edss_final"]:
        v = out.loc[out.y == 0, col]
        near = (np.abs(v - np.round(v)) <= 0.005).mean()
        print(f"A1b {col}, non-converters, all test folds: {v.min():.2f}-{v.max():.2f}; "
              f"within 0.005 of an integer: {near:.1%}")
    return out


def figure_s2(ours):
    dan = pd.read_csv(TABLES / "supp_daniel_rerun_imputed.csv")
    for col in ["Initial EDSS", "Final EDSS"]:
        v = dan.loc[dan.MS == 0, col]
        print(f"Rerun {col}, non-converters: {v.min():.2f}-{v.max():.2f}")
    a = ours[ours.repeat == 0]
    panels = [("a", "Our pipeline (A1b): imputer fitted\non training folds, outcome not used",
               a.loc[a.y == 1, "edss_final"], a.loc[a.y == 0, "edss_final"]),
              ("b", "Rerun of the published notebook:\noutcome column used in imputation",
               dan.loc[dan.MS == 1, "Final EDSS"], dan.loc[dan.MS == 0, "Final EDSS"])]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, (letter, title, conv, non) in zip(axes, panels):
        for v in (1, 2, 3):
            ax.axvline(v, color="0.85", lw=0.8, zorder=0)
        ax.scatter(conv, 1 + rng.uniform(-0.18, 0.18, len(conv)), s=9, color=CONV, alpha=0.55, lw=0)
        ax.scatter(non, rng.uniform(-0.18, 0.18, len(non)), s=9, color=NON, alpha=0.55, lw=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Final EDSS value seen by the model")
        ax.set_xlim(0.3, 3.2)
        ax.set_xticks([0.5, 1, 1.5, 2, 2.5, 3])
        ax.text(-0.18 if letter == "a" else -0.08, 1.02, letter, transform=ax.transAxes,
                fontsize=10, fontweight="bold", ha="left", va="bottom")
        ax.text(0.98, 0.02, f"n = {len(conv)} / {len(non)}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="0.4")
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["Non-converters\n(imputed)", "Converters\n(recorded)"])
    axes[0].set_ylim(-0.45, 1.45)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGS / "supp_figure_s2_edss_imputed.png")
    plt.close(fig)


def box(ax, x, y, w, h, lines, strong=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#E7F0FA" if strong else "white", ec="#2B6CB0" if strong else EDGE,
                                lw=1.4 if strong else 1.0))
    for i, (t, bold) in enumerate(lines):
        ax.text(x + 0.12, y + h - 0.3 - 0.27 * i, t, fontsize=8 if not bold else 9,
                fontweight="bold" if bold else "normal", color=INK, va="center")


def figure_s1():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    for x, label in [(0.1, "PREDICTION TIME"), (5.4, "FOLLOW-UP"), (6.95, "OUTCOME")]:
        ax.text(x, 4.8, label, fontsize=8, fontweight="bold", color=QUIET,
                ha="center" if x == 5.4 else "left")
    rows = [(3.55, ["Mexico: first CIS episode", "Diagnosed 2006–2010", "Predictors recorded at work-up"],
             ["Prospective, up to 10 years"], ["Clinically definite MS", "McDonald 2010", "125 of 273 converted"]),
            (2.05, ["Lithuania: first CIS episode", "Diagnosed 2015–2020", "Predictors recorded at work-up"],
             ["Retrospective, 0–5 years", "records to early 2020"],
             ["MS", "McDonald 2017", "49 of 138 converted"])]
    for y0, left, mid, right in rows:
        box(ax, 0.1, y0, 3.75, 1.05, [(left[0], True), (left[1], False), (left[2], False)], strong=True)
        box(ax, 6.95, y0, 2.95, 1.05, [(right[0], True), (right[1], False), (right[2], False)])
        ax.add_patch(FancyArrowPatch((3.9, y0 + 0.52), (6.9, y0 + 0.52), arrowstyle="-|>",
                                     mutation_scale=10, color=EDGE, lw=1.0))
        for i, t in enumerate(mid):
            ax.text(5.4, y0 + 0.72 - 0.42 * i, t, fontsize=8, color=QUIET, ha="center")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 1.6, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec=EDGE, lw=1.0, ls=(0, (4, 3))))
    ax.text(0.25, 1.42, "AVAILABLE AT PREDICTION TIME: THE NINE COMMON VARIABLES", fontsize=8,
            fontweight="bold", color=QUIET)
    ax.text(0.25, 1.05, "Age, sex, oligoclonal bands, visual and brainstem auditory evoked potentials,",
            fontsize=8, color=INK)
    ax.text(0.25, 0.75, "periventricular, infratentorial, spinal cord and cortical/juxtacortical lesions.",
            fontsize=8, color=INK)
    ax.text(0.25, 0.38, "Not used: EDSS (MX), present only for converters; when it was measured is not documented.",
            fontsize=8, color=QUIET)
    fig.savefig(FIGS / "supp_figure_s1_timeline.png")
    plt.close(fig)


if __name__ == "__main__":
    figure_s1()
    figure_s2(a1b_imputed())
