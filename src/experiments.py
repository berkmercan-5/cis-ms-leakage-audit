"""Condition definitions for Experiments A, B, C and sensitivity analyses S1 and S2."""
from functools import partial

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline

from data import (CONTINUOUS, F_COMMON, F_LT_FULL, F_MX_FULL, LT_LEAKY, MX_LEAKY, load)
from pipeline import SEED, preprocessor

ALL4 = ["lr", "rf", "xgb", "svm"]
F_COMMON_NO_SPINAL = [f for f in F_COMMON if f != "spinal"]
F_COMMON_NO_CJ = [f for f in F_COMMON if f != "cortical_juxtacortical"]

# kind: "cv" = nested CV; "cross" = cross-cohort; "split" = 100 single splits.
CONDITIONS = {
    # Experiment B (A0 = B1/B2 for F-COMMON, B3/B4 for F-FULL)
    "B1": dict(kind="cv", cohort="MX", features=F_COMMON, models=["dummy"] + ALL4, shap=True),
    "B2": dict(kind="cv", cohort="LT", features=F_COMMON, models=["dummy"] + ALL4, shap=True),
    "B3": dict(kind="cv", cohort="MX", features=F_MX_FULL, models=["dummy"] + ALL4),
    "B4": dict(kind="cv", cohort="LT", features=F_LT_FULL, models=["dummy"] + ALL4),
    # Experiment A
    "A1": dict(kind="cv", cohort="MX", features=F_COMMON + MX_LEAKY, models=ALL4, shap=True,
               variant="edss_mean_whole"),
    "A1b": dict(kind="cv", cohort="MX", features=F_COMMON + MX_LEAKY, models=ALL4),
    "A2_MX": dict(kind="cv", cohort="MX", features=F_COMMON, models=ALL4, variant="smote_whole"),
    "A2_LT": dict(kind="cv", cohort="LT", features=F_COMMON, models=ALL4, variant="smote_whole"),
    "A3_MX": dict(kind="cv", cohort="MX", features=F_COMMON, models=ALL4, variant="preprocess_whole"),
    "A3_LT": dict(kind="cv", cohort="LT", features=F_COMMON, models=ALL4, variant="preprocess_whole"),
    "A4_MX": dict(kind="cv", cohort="MX", features=F_MX_FULL, models=ALL4, variant="select_whole"),
    "A4_LT": dict(kind="cv", cohort="LT", features=F_LT_FULL, models=ALL4, variant="select_whole"),
    # A4c (added 29.11.2026): clean counterpart of A4, same selection learned inside each training fold
    "A4c_MX": dict(kind="cv", cohort="MX", features=F_MX_FULL, models=ALL4, select_inside=10),
    "A4c_LT": dict(kind="cv", cohort="LT", features=F_LT_FULL, models=ALL4, select_inside=10),
    # Control conditions added after external review (v1.1.0):
    # A2c = SMOTE inside each training fold (correct use); A2r = SMOTE on the whole cohort, but folds over
    # real patients only and testing on real patients only, so A2r - A2c isolates the leakage itself.
    "A2c_MX": dict(kind="cv", cohort="MX", features=F_COMMON, models=ALL4, smote_inside=True),
    "A2c_LT": dict(kind="cv", cohort="LT", features=F_COMMON, models=ALL4, smote_inside=True),
    "A2r_MX": dict(kind="cv", cohort="MX", features=F_COMMON, models=ALL4, smote_extra=True),
    "A2r_LT": dict(kind="cv", cohort="LT", features=F_COMMON, models=ALL4, smote_extra=True),
    # A6g = one global choice among all 99 candidates by inner CV on the training part (pairs with A5)
    "A6g_MX": dict(kind="split", cohort="MX", features=F_COMMON, models=ALL4, mode="A6g"),
    "A6g_LT": dict(kind="split", cohort="LT", features=F_COMMON, models=ALL4, mode="A6g"),
    "A5_MX": dict(kind="split", cohort="MX", features=F_COMMON, models=ALL4, mode="A5"),
    "A5_LT": dict(kind="split", cohort="LT", features=F_COMMON, models=ALL4, mode="A5"),
    "A6_MX": dict(kind="split", cohort="MX", features=F_COMMON, models=ALL4, mode="A6"),
    "A6_LT": dict(kind="split", cohort="LT", features=F_COMMON, models=ALL4, mode="A6"),
    "A7": dict(kind="cv", cohort="LT", features=F_COMMON + LT_LEAKY, models=ALL4),
    # Experiment C
    "C1": dict(kind="cross", train="MX", test="LT", features=F_COMMON, models=["dummy"] + ALL4),
    "C2": dict(kind="cross", train="LT", test="MX", features=F_COMMON, models=["dummy"] + ALL4),
    # Sensitivity analysis S1
    "S1_B1": dict(kind="cv", cohort="MX", features=F_COMMON_NO_SPINAL, models=["dummy"] + ALL4),
    "S1_B2": dict(kind="cv", cohort="LT", features=F_COMMON_NO_SPINAL, models=["dummy"] + ALL4),
    "S1_C1": dict(kind="cross", train="MX", test="LT", features=F_COMMON_NO_SPINAL, models=["dummy"] + ALL4),
    "S1_C2": dict(kind="cross", train="LT", test="MX", features=F_COMMON_NO_SPINAL, models=["dummy"] + ALL4),
    # Sensitivity analysis S2: without the harmonised cortical (MX) / juxtacortical (LT) lesion variable
    "S2_B1": dict(kind="cv", cohort="MX", features=F_COMMON_NO_CJ, models=["dummy"] + ALL4),
    "S2_B2": dict(kind="cv", cohort="LT", features=F_COMMON_NO_CJ, models=["dummy"] + ALL4),
    "S2_C1": dict(kind="cross", train="MX", test="LT", features=F_COMMON_NO_CJ, models=["dummy"] + ALL4),
    "S2_C2": dict(kind="cross", train="LT", test="MX", features=F_COMMON_NO_CJ, models=["dummy"] + ALL4),
}


def binary_mask(features):
    return [f not in CONTINUOUS for f in features]


def _whole_data_imputed(X, features):
    """Imputation + rounding fitted on the WHOLE dataset (used only by leaky variants)."""
    steps = preprocessor("rf", binary_mask(features))  # rf: no scaling step
    return Pipeline(steps).fit_transform(X)


def prepare(cond_name, data_loader=load):
    """Return (X, y, features, preprocess_inside) for a CV/split condition.

    Each leaky variant differs from the clean reference by exactly one practice.
    """
    c = CONDITIONS[cond_name]
    df = data_loader(c["cohort"])
    features = list(c["features"])
    X = df[features].to_numpy(dtype=float, copy=True)
    y = df["y"].to_numpy(dtype=int, copy=True)
    variant = c.get("variant")

    if variant == "edss_mean_whole":                      # A1
        idx = [features.index(v) for v in MX_LEAKY]
        X[:, idx] = np.where(np.isnan(X[:, idx]), np.nanmean(X[:, idx], axis=0), X[:, idx])
    elif variant == "smote_whole":                        # A2
        X_imp = _whole_data_imputed(X, features)
        X_res, y_res = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(X_imp, y)
        synth = X_res[len(X):]                            # real rows keep their missing values
        X, y = np.vstack([X, synth]), np.concatenate([y, y_res[len(X):]])
    elif variant == "select_whole":                       # A4
        X_imp = _whole_data_imputed(X, features)
        mi = partial(mutual_info_classif, random_state=SEED)
        keep = SelectKBest(mi, k=10).fit(X_imp, y).get_support()
        features = [f for f, k in zip(features, keep) if k]
        X = X[:, keep]
    return X, y, features, variant != "preprocess_whole"


def prepare_preprocessed(X, features, model_name):
    """A3: imputation, rounding and scaling learned on the whole dataset."""
    return Pipeline(preprocessor(model_name, binary_mask(features))).fit_transform(X)


def prepare_cross(cond_name, data_loader=load):
    c = CONDITIONS[cond_name]
    tr, te = data_loader(c["train"]), data_loader(c["test"])
    f = list(c["features"])
    return (tr[f].to_numpy(float), tr["y"].to_numpy(int),
            te[f].to_numpy(float), te["y"].to_numpy(int), f)


def as_frame(results):
    return pd.DataFrame(results)


def synthetic_whole(cond_name, data_loader=load):
    """A2r: synthetic patients made by SMOTE on the whole (imputed) cohort, as in A2."""
    c = CONDITIONS[cond_name]
    df = data_loader(c["cohort"])
    features = list(c["features"])
    X = df[features].to_numpy(dtype=float, copy=True)
    y = df["y"].to_numpy(dtype=int, copy=True)
    X_imp = _whole_data_imputed(X, features)
    X_res, y_res = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(X_imp, y)
    return X_res[len(X):], y_res[len(X):]
