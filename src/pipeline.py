"""Model pipelines and search spaces."""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, ParameterSampler, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*IterativeImputer.*")

SEED = 42
MODELS = ["dummy", "lr", "rf", "xgb", "svm"]
SCALED = {"lr", "svm"}

SPACES = {
    "lr": {"clf__C": list(np.logspace(-3, 2, 12))},
    "rf": {"clf__max_depth": [3, 5, 8, None],
           "clf__min_samples_leaf": [1, 3, 5, 10],
           "clf__max_features": ["sqrt", 0.5]},
    "xgb": {"clf__n_estimators": [100, 300], "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [0.03, 0.1], "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.8, 1.0], "clf__min_child_weight": [1, 5]},
    "svm": {"clf__C": list(np.logspace(-2, 2, 9)), "clf__gamma": ["scale", 0.01, 0.1]},
}
SEARCH = {"lr": ("grid", None), "svm": ("grid", None), "rf": ("random", 30), "xgb": ("random", 30)}


class BinaryRounder(BaseEstimator, TransformerMixin):
    """Clip and round imputed values of binary columns."""

    def __init__(self, binary_mask=None):
        self.binary_mask = binary_mask

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        m = np.asarray(self.binary_mask, dtype=bool)
        X[:, m] = np.clip(np.round(X[:, m]), 0, 1)
        return X


def classifier(name):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "lr":
        return LogisticRegression(penalty="l2", solver="liblinear", max_iter=5000, random_state=SEED)
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=1)
    if name == "xgb":
        return XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1)
    if name == "svm":
        return SVC(kernel="rbf", probability=True, random_state=SEED)
    raise ValueError(name)


def preprocessor(name, binary_mask):
    steps = [("impute", IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=SEED)),
             ("round", BinaryRounder(binary_mask))]
    if name in SCALED:
        steps.append(("scale", StandardScaler()))
    return steps


def build(name, binary_mask, preprocess_inside=True, select_k=None, smote_inside=False):
    steps = preprocessor(name, binary_mask) if preprocess_inside else []
    if select_k:  # A4c: mutual-information selection learned on the training part only
        from functools import partial
        from sklearn.feature_selection import SelectKBest, mutual_info_classif
        sel = ("select", SelectKBest(partial(mutual_info_classif, random_state=SEED), k=select_k))
        pos = [n for n, _ in steps].index("scale") if any(n == "scale" for n, _ in steps) else len(steps)
        steps.insert(pos, sel)
    if smote_inside:  # A2c: SMOTE learned on the training part only (imblearn pipeline resamples in fit only)
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("smote", SMOTE(k_neighbors=5, random_state=SEED)),
                                    ("clf", classifier(name))])
    return Pipeline(steps + [("clf", classifier(name))])


def searcher(name, pipe, inner_cv):
    """Inner-loop hyperparameter search, selection criterion AUC."""
    if name == "dummy":
        return pipe
    kind, n_iter = SEARCH[name]
    if kind == "grid":
        return GridSearchCV(pipe, SPACES[name], scoring="roc_auc", cv=inner_cv, n_jobs=1, refit=True)
    return RandomizedSearchCV(pipe, SPACES[name], n_iter=n_iter, scoring="roc_auc", cv=inner_cv,
                              n_jobs=1, refit=True, random_state=SEED)


def candidates(name):
    """All candidate settings a search would consider (used by condition A5)."""
    if name == "dummy":
        return [{}]
    kind, n_iter = SEARCH[name]
    if kind == "grid":
        return list(ParameterGrid(SPACES[name]))
    return list(ParameterSampler(SPACES[name], n_iter=n_iter, random_state=SEED))


def scores(model, X):
    """(score for AUC, probability for calibration). SVM AUC uses the decision function."""
    proba = model.predict_proba(X)[:, 1]
    clf = model[-1] if isinstance(model, Pipeline) else model.best_estimator_[-1]
    if isinstance(clf, SVC):
        return model.decision_function(X), proba
    return proba, proba
