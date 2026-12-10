"""Rerun of the published Mexican random forest notebook of Daniel et al. (2024).

Source: https://github.com/tsantosh7/Multiple-Sclerosis-Conversion
(commit 9c6795f2, notebook Mexican_code/Mexican_Random Forests_Publication.ipynb, section 1).

The notebook reads a processed file ("Mexican Dataset.xlsx") that is not in its repository.
`rebuild_notebook_input` rebuilds it from the public Mendeley file (data/raw/mx_data_base.xlsx,
identical to Data/Mexican.xlsx in their repository): patient 21 removed, the recoding below,
272 rows. The rebuilt file matches the ten rows the notebook displays and its class counts.

Everything after loading follows the notebook: impyute MICE on all columns (the outcome
column included), seed 42; stratified 80/20 split (random_state=1); a 432-candidate grid
search with StratifiedKFold(5, shuffle=True, random_state=1) inside a loop over the same
folds; test predictions from the model fitted in the last fold of that loop.
Only change: impyute 0.0.8 assigns a size-1 array to a scalar, which NumPy >= 2 refuses;
`mice_compat` converts it to float (same value).

Conditions: all variables; final EDSS removed; initial EDSS removed; both removed;
both scores replaced by one indicator of whether EDSS was recorded (with the other
variables, and alone). As in the notebook, removed columns are dropped before imputation.

Usage: python reanalysis/daniel_rerun.py   (about 35 min on 2 cores)
Requires impyute==0.0.8 in addition to requirements.txt.
"""
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from impyute.util import find_null
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"

GRID = {"n_estimators": [100, 200, 300], "criterion": ["gini", "entropy"],
        "max_depth": [None, 5, 10, 15], "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4], "class_weight": [None, "balanced"],
        "random_state": [None, 42]}


def rebuild_notebook_input():
    raw = pd.read_excel(ROOT / "data" / "raw" / "mx_data_base.xlsx", header=3)
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw[pd.to_numeric(raw["Patient"], errors="coerce").notna()].apply(pd.to_numeric, errors="coerce")
    d = raw[raw["Patient"] != 21].reset_index(drop=True)
    return pd.DataFrame({
        "Sex": d["Gender"].replace({2: 0}), "Age": d["Age (y)"],
        "OCB + in CSF": d["Oligoclonal bands"].replace({2: np.nan}),
        "VEP +": d["VEP"], "BAEP +": d["BAEP"], "Periventricular": d["Periventricular MRI"],
        "MRI spinal lesions": d["Spinal cord MRI"], "MRI infratentorial lesions": d["Infratentorial MRI"],
        "Varicella": d["Varicella"].replace({3: np.nan}), "Schooling": d["Schooling (y)"],
        "Breastfeeding": d["Breastfeeding"].replace({2: 0, 3: np.nan}),
        "Initial Symptoms": d["initial symptom"],
        "Monosymptomatic or Polysymptomatic": d["Mono or polysymptomatic"].replace({3: np.nan}),
        "LLSSEP": d["LLSSEP"], "ULSSEP": d["ULSSEP"], "MRI cortical lesions": d["Cortical MRI"],
        "Initial EDSS": d["initial EDSS"], "Final EDSS": d["final EDSS"],
        "MS": (d["group"] == 1).astype(int)}).astype(float)


def mice_compat(data):
    """impyute 0.0.8 `mice`, unchanged except for the float() on assignment."""
    data = data.copy()
    null_xy = find_null(data)
    null_xyv = np.append(null_xy, np.zeros((np.shape(null_xy)[0], 1)), axis=1)
    null_xyv = [[int(x), int(y), v] for x, y, v in null_xyv]
    temp, cols_missing = [], set(y for _, y, _ in null_xyv)
    for x_i, y_i, _ in null_xyv:
        col = data[:, [y_i]][~np.isnan(data[:, [y_i]])]
        new_value = np.mean(col)
        data[x_i][y_i] = new_value
        temp.append([x_i, y_i, new_value])
    null_xyv = temp
    converged = [False] * len(null_xyv)
    while not all(converged):
        dependent_col = int(np.random.choice(list(cols_missing)))
        missing_xs = [int(x) for x, y, _ in null_xyv if y == dependent_col]
        x_train, y_train = [], []
        for x_i in (x_i for x_i in range(len(data)) if x_i not in missing_xs):
            x_train.append(np.delete(data[x_i], dependent_col))
            y_train.append(data[x_i][dependent_col])
        model = LinearRegression()
        model.fit(x_train, y_train)
        for i, z in enumerate(null_xyv):
            x_i, y_i = z[0], z[1]
            value = data[x_i, y_i]
            if y_i == dependent_col:
                new_value = model.predict([np.delete(data[x_i], dependent_col)])
                data[x_i][y_i] = float(new_value[0])
                delta = (new_value - value) / 0.01 if value == 0.0 else (new_value - value) / value
                converged[i] = bool(abs(delta) < 0.1)
    return data


def impute(frame):
    random.seed(42)
    np.random.seed(42)  # the notebook sets both seeds before imputation
    return pd.DataFrame(mice_compat(frame.to_numpy(float)), columns=frame.columns)


def notebook_rf(imputed):
    x, y = imputed.drop(columns=["MS"]), imputed["MS"]
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=1, stratify=y, shuffle=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    last_train, _ = list(skf.split(xtr, ytr))[-1]  # test predictions use the last fold's model
    np.random.seed(42)
    cv = GridSearchCV(RandomForestClassifier(random_state=1), GRID, cv=skf, n_jobs=-1)
    cv.fit(xtr.iloc[last_train], ytr.iloc[last_train])
    m = cv.best_estimator_
    pred, prob = m.predict(xte), m.predict_proba(xte)[:, 1]
    top = sorted(zip(x.columns, m.feature_importances_), key=lambda t: -t[1])[0]
    return {"f1": f1_score(yte, pred), "accuracy": accuracy_score(yte, pred),
            "n_correct": int((pred == yte.to_numpy()).sum()), "n_test": len(yte),
            "auc": roc_auc_score(yte, prob), "top_variable": top[0], "top_importance": top[1]}


def main():
    df = rebuild_notebook_input()
    rows = []
    conditions = {
        "All variables (published set-up)": df,
        "Final EDSS removed": df.drop(columns=["Final EDSS"]),
        "Initial EDSS removed": df.drop(columns=["Initial EDSS"]),
        "Both EDSS removed": df.drop(columns=["Initial EDSS", "Final EDSS"]),
    }
    ind = df["Initial EDSS"].notna().astype(float)
    assert (ind == df["Final EDSS"].notna()).all()
    with_ind = df.drop(columns=["Initial EDSS", "Final EDSS"])
    with_ind.insert(len(with_ind.columns) - 1, "EDSS recorded", ind)
    conditions["EDSS scores replaced by a recorded/missing indicator"] = with_ind
    conditions["Recorded/missing indicator alone"] = pd.DataFrame({"EDSS recorded": ind, "MS": df["MS"]})
    for name, frame in conditions.items():
        imputed = impute(frame) if frame.isna().any().any() else frame
        if name.startswith("All"):
            imputed.to_csv(OUT / "supp_daniel_rerun_imputed.csv", index=False)
        r = notebook_rf(imputed)
        r["condition"] = name
        rows.append(r)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).round(3).to_csv(OUT / "supp_daniel_rerun.csv", index=False)


if __name__ == "__main__":
    main()
