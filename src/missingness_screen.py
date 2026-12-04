"""Missingness-leakage screen: can the fact that a value is missing predict the outcome?

Run before any modelling. For every variable with missing values:
  - missing rate in each class,
  - AUC of the missingness indicator against the outcome (direction-free: max(AUC, 1 - AUC)),
  - two-sided permutation p-value (10,000 label permutations), Holm-adjusted across variables.
A variable is flagged when Holm p < 0.05 and the direction-free AUC >= 0.70.

A joint check fits a logistic regression on all missingness indicators together and reports its
AUC under repeated stratified 5-fold cross-validation (10 repeats).

Usage: python src/missingness_screen.py   ->  results/tables/table_missingness_screen.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from data import F_LT_FULL, F_MX_FULL, LT_LEAKY, MX_LEAKY, load_lt, load_mx

ROOT = Path(__file__).resolve().parents[1]
N_PERM, SEED, AUC_FLAG, ALPHA = 10_000, 2026, 0.70, 0.05


def _auc_free(m, y):
    a = roc_auc_score(y, m)
    return max(a, 1 - a)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def screen(df, features, y, cohort):
    rng = np.random.default_rng(SEED)
    y = np.asarray(y).astype(int)
    perms = np.array([rng.permutation(y) for _ in range(N_PERM)])
    rows = []
    for f in features:
        m = df[f].isna().to_numpy().astype(int)
        if m.sum() == 0 or m.sum() == len(m):
            continue
        obs = _auc_free(m, y)
        # direction-free AUC under permutation; vectorised via rank-sum on a binary score
        n1 = y.sum()
        n0 = len(y) - n1
        k = m.sum()
        hits = perms[:, m == 1].sum(1)                      # positives among the missing
        # AUC for a binary score: (TPR - FPR + 1) / 2
        tpr, fpr = hits / n1, (k - hits) / n0
        null = np.maximum((tpr - fpr + 1) / 2, 1 - (tpr - fpr + 1) / 2)
        p = (1 + np.sum(null >= obs - 1e-12)) / (N_PERM + 1)
        rows.append({"cohort": cohort, "variable": f, "n_missing": int(k),
                     "missing_rate_converters": round(m[y == 1].mean(), 3),
                     "missing_rate_non_converters": round(m[y == 0].mean(), 3),
                     "auc_missingness": round(obs, 3), "p_perm": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_perm"])
    out["flag"] = (out["p_holm"] < ALPHA) & (out["auc_missingness"] >= AUC_FLAG)

    M = df[out["variable"]].isna().to_numpy().astype(int)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    joint = {}
    for label, cols in (("all variables", list(out["variable"])),
                        ("excluding flagged", list(out.loc[~out["flag"], "variable"]))):
        if cols:
            Mi = df[cols].isna().to_numpy().astype(int)
            s = cross_val_score(LogisticRegression(max_iter=1000), Mi, y, cv=cv, scoring="roc_auc")
            joint[label] = (round(s.mean(), 3), round(s.std(ddof=1), 3), len(cols))
    return out.sort_values("auc_missingness", ascending=False), joint


def main():
    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, joints = [], []
    for cohort, loader, feats in (("MX", load_mx, F_MX_FULL + MX_LEAKY), ("LT", load_lt, F_LT_FULL + LT_LEAKY)):
        df = loader()
        t, j = screen(df, feats, df["y"], cohort)
        tables.append(t)
        for k, (mu, sd, n) in j.items():
            joints.append({"cohort": cohort, "indicators": k, "n_variables": n, "cv_auc_mean": mu, "cv_auc_sd": sd})
    pd.concat(tables).to_csv(out_dir / "table_missingness_screen.csv", index=False)
    pd.DataFrame(joints).to_csv(out_dir / "table_missingness_joint.csv", index=False)
    print(pd.concat(tables).to_string(index=False))
    print(pd.DataFrame(joints).to_string(index=False))


if __name__ == "__main__":
    main()
