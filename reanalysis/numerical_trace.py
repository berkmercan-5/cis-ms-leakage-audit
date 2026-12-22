"""Numerical-trace table: B1, A1b and A1c (A1b with imputed EDSS rounded) for RF and XGBoost,
and A1d, the AUC of -|x - round(x)| for imputed EDSS (no model).

Inputs: fold pickles results/raw/{B1,A1b,A1bR}/<model>/r<repeat>_f<fold>.pkl (raw folder given
as the first argument), results/tables/supp_a1b_imputed_edss.csv and
results/tables/supp_daniel_rerun_imputed.csv.
Writes results/tables/supp_numerical_trace.csv and supp_edss_integer_distance_auc.csv.

Usage: python reanalysis/numerical_trace.py <raw_dir>
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"


def folds(cond, model):
    out = []
    for r in range(10):
        for f in range(5):
            with open(RAW / cond / model / f"r{r}_f{f}.pkl", "rb") as fh:
                d = pickle.load(fh)
            out.append((r, f, d["auc"], d["n_train"], d["n_test"]))
    return pd.DataFrame(out, columns=["repeat", "fold", "auc", "n_train", "n_test"])


def corrected(v, n_train, n_test):
    v = np.asarray(v, float)
    j = len(v)
    se = np.sqrt((1 / j + n_test / n_train) * v.var(ddof=1))
    h = stats.t.ppf(0.975, j - 1) * se
    return v.mean(), v.mean() - h, v.mean() + h


rows = []
for m in ["rf", "xgb"]:
    b1, a1b, a1c = folds("B1", m), folds("A1b", m), folds("A1bR", m)
    assert (b1[["repeat", "fold"]].values == a1c[["repeat", "fold"]].values).all()
    n_tr, n_te = b1.n_train.iloc[0], b1.n_test.iloc[0]
    for name, v in [("B1", b1.auc), ("A1b", a1b.auc), ("A1c", a1c.auc),
                    ("A1c - A1b", a1c.auc.values - a1b.auc.values),
                    ("A1c - B1", a1c.auc.values - b1.auc.values)]:
        est, lo, hi = corrected(v, n_tr, n_te)
        rows.append({"model": m, "quantity": name, "estimate": est, "lo": lo, "hi": hi,
                     "min_fold": np.min(v), "max_fold": np.max(v)})
tab = pd.DataFrame(rows)
tab.to_csv(TABLES / "supp_numerical_trace.csv", index=False)
print(tab.round(3).to_string(index=False))

# A1d: AUC of -d(x), d(x) = |x - round(x)|, no model
ours = pd.read_csv(TABLES / "supp_a1b_imputed_edss.csv")
dan = pd.read_csv(TABLES / "supp_daniel_rerun_imputed.csv")
res = []
for src, df, y, cols in [("A1b imputation", ours, "y", ["edss_initial", "edss_final"]),
                         ("Rerun imputation", dan, "MS", ["Initial EDSS", "Final EDSS"])]:
    for c in cols:
        d = np.abs(df[c] - np.round(df[c]))
        row = {"source": src, "variable": c}
        if src == "A1b imputation":
            fa = [roc_auc_score(g[y], -d[g.index]) for _, g in df.groupby(["repeat", "fold"])]
            pa = [roc_auc_score(g[y], -d[g.index]) for _, g in df.groupby("repeat")]
            row.update(fold_auc_min=min(fa), fold_auc_max=max(fa), pooled_auc_min=min(pa))
        else:
            row.update(pooled_auc_min=roc_auc_score(df[y], -d))
        non = d[df[y] == 0]
        row.update(conv_max_d=d[df[y] == 1].max(), non_min_d=non.min(), non_median_d=non.median(),
                   non_share_below_0005=(non < 0.005).mean())
        res.append(row)
res = pd.DataFrame(res)
res.to_csv(TABLES / "supp_edss_integer_distance_auc.csv", index=False)
print(res.to_string(index=False))
