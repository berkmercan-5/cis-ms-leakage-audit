"""Tables for the control conditions A2c, A2r and A6g (added in v1.1.0).

Writes to results/tables/:
  supp_smote_decomposition.csv   Supplementary Table S6 (A2c - reference, A2r - A2c, A2 - A2r, A2 - reference)
  supp_smote_metrics.csv         Supplementary Table S7 (reference vs A2c, all metrics, mean predicted risk)
  table2c_single_splits_a6g.csv  Table 5 rows for A6g and the paired difference A5 - A6g
  a6g_choices.csv                model chosen by A6g on each split, inner and test AUC

Usage: python src/summarize_controls.py [results_root]   (default: results/raw)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize as Su  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"
REF = {"MX": "B1", "LT": "B2"}
KEYS = ["auc", "sensitivity", "specificity", "balanced_accuracy", "brier", "cal_slope", "cal_intercept"]


def _fold_auc(raw, cond, model):
    run = Su.cv_runs(raw, cond, model)
    fs = sorted(run["folds"], key=lambda f: (f["repeat"], f["fold"]))
    return (np.array([f["auc"] for f in fs]), [tuple(np.sort(f["test_idx"])) for f in fs],
            fs[0]["n_train"], fs[0]["n_test"], run)


def _paired(a, b, n_tr, n_te):
    mu, lo, hi, _ = Su.nb_ci(a - b, n_tr, n_te)
    return mu, lo, hi


def _unpaired(sa, sb):
    d = sa["auc"] - sb["auc"]
    h = 1.96 * np.hypot(sa["auc_se"], sb["auc_se"])
    return d, d - h, d + h


def _f(t, d=3):
    return f"{t[0]:.{d}f} ({t[1]:.{d}f} to {t[2]:.{d}f})"


def smote_tables(raw):
    dec, met = [], []
    for coh, ref in REF.items():
        for m in Su.ALL4:
            vb, ib, n_tr, n_te, rb = _fold_auc(raw, ref, m)
            vc, ic, _, _, rc = _fold_auc(raw, f"A2c_{coh}", m)
            vr, ir, _, _, rr = _fold_auc(raw, f"A2r_{coh}", m)
            if not (ib == ic == ir):
                raise RuntimeError(f"{coh} {m}: A2c/A2r folds differ from the reference")
            sb, sc, sr = Su.summarize_cv(rb), Su.summarize_cv(rc), Su.summarize_cv(rr)
            sa = Su.summarize_cv(Su.cv_runs(raw, f"A2_{coh}", m))
            dec.append({"cohort": coh, "model": Su.NAMES[m],
                        "A2c - reference": _f(_paired(vc, vb, n_tr, n_te)),
                        "A2r - A2c": _f(_paired(vr, vc, n_tr, n_te)),
                        "A2 - A2r": _f(_unpaired(sa, sr)),
                        "A2 - reference": _f(_unpaired(sa, sb))})
            for lab, s, run in [("Reference", sb, rb), ("A2c", sc, rc)]:
                row = {"cohort": coh, "model": Su.NAMES[m], "condition": lab}
                for k in KEYS:
                    row[k] = Su.fmt(s[k], s[f"{k}_lo"], s[f"{k}_hi"], d=2 if k.startswith("cal") else 3, key=k)
                row["mean_predicted_risk"] = round(float(run["proba"].mean()), 3)
                row["observed_prevalence"] = round(float(np.mean(run["y"])), 3)
                met.append(row)
    return pd.DataFrame(dec), pd.DataFrame(met)


def _splits(raw, cond):
    return {int(p.stem[5:]): pickle.load(open(p, "rb")) for p in (raw / cond).glob("split*.pkl")}


def a6g_tables(raw):
    rows, choices = [], []
    q = lambda v: {"median": np.median(v), "p10": np.percentile(v, 10), "p90": np.percentile(v, 90),
                   "min": v.min(), "max": v.max(), "mean": v.mean()}
    for coh in REF:
        a5, g, a6 = _splits(raw, f"A5_{coh}"), _splits(raw, f"A6g_{coh}"), _splits(raw, f"A6_{coh}")
        seeds = sorted(set(a5) & set(g))
        v5 = np.array([a5[s]["auc"] for s in seeds])
        vg = np.array([g[s]["auc"] for s in seeds])
        inner = np.array([g[s]["inner_auc"] for s in seeds])
        d = v5 - vg
        if (d < -1e-12).any():
            raise RuntimeError("A5 below A6g on some split: candidates or splits do not match")
        rows.append({"cohort": coh, "procedure": "A6g", **q(vg), "n_splits": len(seeds)})
        rows.append({"cohort": coh, "procedure": "A5 - A6g (paired)", **q(d), "n_splits": len(seeds),
                     "share_positive": float((d > 1e-12).mean()), "share_equal": float((np.abs(d) <= 1e-12).mean())})
        rows.append({"cohort": coh, "procedure": "A6g inner AUC - test AUC", **q(inner - vg), "n_splits": len(seeds)})
        for s in seeds:
            best_family = max(Su.ALL4, key=lambda m: a6[s][m]) if s in a6 else None
            choices.append({"cohort": coh, "seed": s, "chosen": g[s]["model"], "inner_auc": g[s]["inner_auc"],
                            "test_auc": g[s]["auc"], "a5_auc": a5[s]["auc"], "a5_model": a5[s]["model"],
                            "best_family_on_test": best_family})
    return pd.DataFrame(rows).round(3), pd.DataFrame(choices)


def main(raw=ROOT / "results" / "raw"):
    raw = Path(raw)
    OUT.mkdir(parents=True, exist_ok=True)
    dec, met = smote_tables(raw)
    dec.to_csv(OUT / "supp_smote_decomposition.csv", index=False)
    met.to_csv(OUT / "supp_smote_metrics.csv", index=False)
    t5, ch = a6g_tables(raw)
    t5.to_csv(OUT / "table2c_single_splits_a6g.csv", index=False)
    ch.to_csv(OUT / "a6g_choices.csv", index=False)
    print(dec.to_string(index=False))
    print(t5.to_string(index=False))
    print(ch.groupby("cohort").chosen.value_counts().to_string())
    print("A6g picked the family with the best test AUC:",
          (ch.chosen == ch.best_family_on_test).groupby(ch.cohort).sum().to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "raw")
