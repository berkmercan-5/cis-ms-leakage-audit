"""A6f: the 100 single 80/20 splits of A5/A6/A6g with each model family at fixed settings.

Each model is the reference pipeline of src/pipeline.py with no hyperparameter search
(LR C = 1; RF 500 trees, unrestricted depth; XGBoost library defaults; SVM C = 1,
gamma = 'scale'), so only the patients in the test part change between splits.
Splits: StratifiedShuffleSplit(1, test_size=0.2, random_state=seed), seeds 0-99, as in runner.py.

Usage: python reanalysis/single_splits_fixed.py   (about 2 min on 2 cores)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import F_COMMON, load  # noqa: E402
from experiments import binary_mask  # noqa: E402
from pipeline import build, scores  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "tables"
NAMES = {"lr": "LR", "rf": "RF", "xgb": "XGBoost", "svm": "SVM"}


def one_split(X, y, bm, model, seed):
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y))
    pipe = build(model, bm).fit(X[tr], y[tr])
    sc, _ = scores(pipe, X[te])
    return roc_auc_score(y[te], sc)


def main(n_jobs=2):
    rows = []
    for cohort in ["MX", "LT"]:
        d = load(cohort)
        X, y = d[F_COMMON].to_numpy(float), d["y"].to_numpy(int)
        bm = binary_mask(F_COMMON)
        for m in NAMES:
            aucs = Parallel(n_jobs=n_jobs)(delayed(one_split)(X, y, bm, m, s) for s in range(100))
            rows += [{"cohort": cohort, "model": NAMES[m], "seed": s, "auc": a} for s, a in enumerate(aucs)]
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "supp_a6f_per_split.csv", index=False)
    summ = (per.groupby(["cohort", "model"], sort=False).auc
            .agg(median="median", p10=lambda v: v.quantile(0.1), p90=lambda v: v.quantile(0.9),
                 min="min", max="max", sd="std").round(3).reset_index())
    summ.to_csv(OUT / "supp_a6f_single_splits.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
