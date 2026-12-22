"""SVM: decision function versus Platt-scaled probability, fold by fold.

For every SVM fold (or cross-cohort repetition) pickle, compares the AUC from the decision
function (used for every reported SVM AUC) with the AUC from predict_proba, and classifies
the fold as concordant, reversed (negative Spearman rho; -1 in most such folds) or constant (one probability for all
test patients). Used for the A2c/A2r note in Section 3.4 and Supplementary Results.

Usage: python reanalysis/svm_platt_check.py <raw_dir> [<raw_dir> ...]
Writes results/tables/supp_svm_platt_check.csv (per fold) and prints a summary.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["A2c_MX", "A2c_LT", "A2r_MX", "A2r_LT", "B1", "B2", "C1", "C2"]
rows = []
for raw in map(Path, sys.argv[1:]):
    for cond in CONDS:
        d = raw / cond / "svm"
        for f in sorted(d.glob("*.pkl")) if d.exists() else []:
            with open(f, "rb") as fh:
                r = pickle.load(fh)
            y, s, p = np.asarray(r["y"]), np.asarray(r["score"]), np.asarray(r["proba"])
            const = np.ptp(p) < 1e-12
            rho = np.nan if const else spearmanr(s, p).correlation
            state = "constant" if const else ("reversed" if rho < 0 else "concordant")
            bp = r.get("best_params", {})
            rows.append({"condition": cond, "file": f.stem, "auc_score": roc_auc_score(y, s),
                         "auc_proba": roc_auc_score(y, p), "spearman": rho, "state": state,
                         "C": bp.get("clf__C", bp.get("C")), "gamma": bp.get("clf__gamma", bp.get("gamma"))})
out = pd.DataFrame(rows).drop_duplicates(["condition", "file"])
out.to_csv(ROOT / "results" / "tables" / "supp_svm_platt_check.csv", index=False)
summ = out.groupby("condition").agg(n=("state", "size"), concordant=("state", lambda s: (s == "concordant").sum()),
                                    reversed=("state", lambda s: (s == "reversed").sum()),
                                    constant=("state", lambda s: (s == "constant").sum()),
                                    auc_score=("auc_score", "mean"), auc_proba=("auc_proba", "mean"),
                                    rho_min=("spearman", "min"))
print(summ.round(3).to_string())
bad = out[out.state != "concordant"]
print("C values of affected folds:", sorted(bad.C.dropna().unique().tolist()))
