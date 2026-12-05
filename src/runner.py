"""Execution engines with per-task checkpoints.

Every unit of work (one outer fold, one cross-cohort seed, one single split) is
saved to results/raw/... as soon as it finishes, so long runs can be resumed.
"""
import pickle
import warnings
from pathlib import Path

import numpy as np
import shap
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from pipeline import build, candidates, scores, searcher

warnings.filterwarnings("ignore")
RAW_OUT = Path(__file__).resolve().parents[1] / "results" / "raw"
SHAP_MODELS = {"lr", "rf", "xgb"}


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _shap_values(fitted, X_train, X_test, model_name):
    """SHAP on the outer test fold. Returns (values, X_test before scaling)."""
    pre = fitted[:-1]
    clf = fitted[-1]
    Xt_test = pre.transform(X_test)
    if model_name == "lr":
        Xt_train = pre.transform(X_train)
        masker = shap.maskers.Independent(Xt_train, max_samples=len(Xt_train))
        sv = shap.LinearExplainer(clf, masker).shap_values(Xt_test)
        unscaled = fitted[:-2].transform(X_test) if "scale" in fitted.named_steps else Xt_test
    else:
        sv = shap.TreeExplainer(clf).shap_values(Xt_test)
        unscaled = Xt_test
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, features, classes) for RF
        sv = sv[:, :, 1]
    return sv, unscaled


def _outer_task(X, y, model_name, binary_mask, repeat, fold, train_idx, test_idx,
                preprocess_inside, want_shap, out_path, select_k=None, smote_inside=False, extra=None):
    if out_path.exists():
        return _load(out_path)
    inner = StratifiedKFold(5, shuffle=True, random_state=repeat)
    est = searcher(model_name, build(model_name, binary_mask, preprocess_inside, select_k, smote_inside), inner)
    X_fit, y_fit = X[train_idx], y[train_idx]
    if extra is not None:  # A2r: synthetic patients made from the whole cohort join every training fold
        X_fit, y_fit = np.vstack([X_fit, extra[0]]), np.concatenate([y_fit, extra[1]])
    est.fit(X_fit, y_fit)
    fitted = est.best_estimator_ if hasattr(est, "best_estimator_") else est
    sc, pr = scores(est, X[test_idx])
    res = {
        "repeat": repeat, "fold": fold, "test_idx": test_idx, "y": y[test_idx],
        "score": sc, "proba": pr, "thr": 0.5 if smote_inside else float(y_fit.mean()),
        "best_params": getattr(est, "best_params_", {}),
        "auc": roc_auc_score(y[test_idx], sc) if len(np.unique(y[test_idx])) > 1 else np.nan,
        "n_train": len(train_idx), "n_test": len(test_idx),
    }
    if want_shap and model_name in SHAP_MODELS:
        res["shap"], res["X_test_unscaled"] = _shap_values(fitted, X[train_idx], X[test_idx], model_name)
    _save(out_path, res)
    return res


def nested_cv(X, y, model_name, binary_mask, out_dir, n_repeats=10, n_outer=5,
              preprocess_inside=True, want_shap=False, n_jobs=1, select_k=None, smote_inside=False,
              extra=None):
    """Repeated nested CV: 10 repeats x 5 outer x 5 inner folds."""
    X, y = np.asarray(X, dtype=float), np.asarray(y).astype(int)
    tasks = []
    for r in range(n_repeats):
        outer = StratifiedKFold(n_outer, shuffle=True, random_state=r)
        for f, (tr, te) in enumerate(outer.split(X, y)):
            tasks.append((r, f, tr, te, Path(out_dir) / f"r{r}_f{f}.pkl"))
    return Parallel(n_jobs=n_jobs)(
        delayed(_outer_task)(X, y, model_name, binary_mask, r, f, tr, te,
                             preprocess_inside, want_shap, p, select_k, smote_inside, extra)
        for r, f, tr, te, p in tasks)


def _cross_task(Xtr, ytr, Xte, yte, model_name, binary_mask, seed, out_path):
    if out_path.exists():
        return _load(out_path)
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    est = searcher(model_name, build(model_name, binary_mask), inner)
    est.fit(Xtr, ytr)
    sc, pr = scores(est, Xte)
    res = {"seed": seed, "y": yte, "score": sc, "proba": pr, "thr": float(ytr.mean()),
           "best_params": getattr(est, "best_params_", {})}
    _save(out_path, res)
    return res


def cross_cohort(Xtr, ytr, Xte, yte, model_name, binary_mask, out_dir, n_seeds=10, n_jobs=1):
    """Train on one whole cohort, test once on the other; repeated over 10 seeds."""
    Xtr, Xte = np.asarray(Xtr, dtype=float), np.asarray(Xte, dtype=float)
    ytr, yte = np.asarray(ytr).astype(int), np.asarray(yte).astype(int)
    return Parallel(n_jobs=n_jobs)(
        delayed(_cross_task)(Xtr, ytr, Xte, yte, model_name, binary_mask, s,
                             Path(out_dir) / f"seed{s}.pkl") for s in range(n_seeds))


def _single_split_task(X, y, models, binary_mask, seed, mode, out_path):
    """A5: every candidate of every model scored on the test set, best reported.
    A6: clean single split, each model tuned on the training part only."""
    if out_path.exists():
        return _load(out_path)
    tr, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y))
    res = {"seed": seed}
    if mode == "A5":
        best = {"auc": -1}
        for m in models:
            for params in candidates(m):
                pipe = build(m, binary_mask).set_params(**params)
                pipe.fit(X[tr], y[tr])
                sc, _ = scores(pipe, X[te])
                auc = roc_auc_score(y[te], sc)
                if auc > best["auc"]:
                    best = {"auc": auc, "model": m, "params": params}
        res.update(best)
    elif mode == "A6g":
        # One global choice among all candidates of all models, by inner-CV AUC on the training part
        per = {}
        for m in models:
            inner = StratifiedKFold(5, shuffle=True, random_state=seed)
            est = searcher(m, build(m, binary_mask), inner)
            est.fit(X[tr], y[tr])
            sc, _ = scores(est, X[te])
            per[m] = {"inner_auc": float(est.best_score_), "test_auc": roc_auc_score(y[te], sc),
                      "params": est.best_params_}
        best = max(per, key=lambda k: per[k]["inner_auc"])
        res.update({"auc": per[best]["test_auc"], "model": best, "params": per[best]["params"],
                    "inner_auc": per[best]["inner_auc"], "per_model": per})
    else:
        for m in models:
            inner = StratifiedKFold(5, shuffle=True, random_state=seed)
            est = searcher(m, build(m, binary_mask), inner)
            est.fit(X[tr], y[tr])
            sc, _ = scores(est, X[te])
            res[m] = roc_auc_score(y[te], sc)
    _save(out_path, res)
    return res


def single_splits(X, y, models, binary_mask, out_dir, mode, n_splits=100, n_jobs=1):
    X, y = np.asarray(X, dtype=float), np.asarray(y).astype(int)
    return Parallel(n_jobs=n_jobs)(
        delayed(_single_split_task)(X, y, models, binary_mask, s, mode,
                                    Path(out_dir) / f"split{s}.pkl") for s in range(n_splits))


def clone_fit(est, X, y):
    return clone(est).fit(X, y)
