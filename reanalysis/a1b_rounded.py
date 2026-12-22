"""A1b-R: condition A1b with imputed EDSS rounded to the nearest integer.

Everything else is identical to A1b (features, outer and inner folds, seeds,
candidate settings, imputer, models). After the fold-wise iterative imputation,
initial and final EDSS are rounded to the nearest integer, so that imputed
values take the same integer form as recorded scores. RF and XGBoost only.

Usage: python reanalysis/a1b_rounded.py [rf] [xgb]   (one process per model can run in parallel)
Writes results/raw/A1bR/<model>/r<repeat>_f<fold>.pkl and
results/tables/supp_a1b_rounded.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
import runner  # noqa: E402
from data import MX_LEAKY  # noqa: E402
from experiments import binary_mask, prepare  # noqa: E402


class IntegerRounder(BaseEstimator, TransformerMixin):
    """Round selected columns to the nearest integer (applied after imputation)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, self.columns] = np.round(X[:, self.columns])
        return X


def main(models=("rf", "xgb")):
    X, y, features, inside = prepare("A1b")
    assert inside
    edss_cols = [features.index(v) for v in MX_LEAKY]
    original_build = P.build

    def build_rounded(name, mask, preprocess_inside=True, select_k=None, smote_inside=False):
        pipe = original_build(name, mask, preprocess_inside, select_k, smote_inside)
        steps = list(pipe.steps)
        pos = [n for n, _ in steps].index("round") + 1
        steps.insert(pos, ("round_edss", IntegerRounder(edss_cols)))
        return Pipeline(steps)

    runner.build = build_rounded  # runner imported build by name
    rows = []
    for m in models:
        res = runner.nested_cv(X, y, m, binary_mask(features), ROOT / "results" / "raw" / "A1bR" / m,
                               n_jobs=1)
        for r in res:
            rows.append({"model": m, "repeat": r["repeat"], "fold": r["fold"], "auc": r["auc"]})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / f"supp_a1b_rounded_folds_{'_'.join(models)}.csv", index=False)
    print(out.groupby("model").auc.agg(["mean", "std", "count"]))


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("rf", "xgb"))
