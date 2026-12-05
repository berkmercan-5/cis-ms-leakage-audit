"""Metrics, calibration, bootstrap and comparison tests."""
import numpy as np
from scipy import optimize, stats
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration(y, p):
    """Calibration slope (logistic recalibration) and intercept (calibration-in-the-large)."""
    lp = _logit(p)

    def nll(params, offset_slope=None):
        a, b = (params[0], offset_slope) if offset_slope is not None else params
        z = a + b * lp
        return np.sum(np.logaddexp(0, z) - y * z)

    slope = optimize.minimize(nll, x0=[0.0, 1.0], method="BFGS").x[1]
    intercept = optimize.minimize(lambda a: nll(a, 1.0), x0=[0.0], method="BFGS").x[0]
    return float(slope), float(intercept)


def _auc(y, s):
    """Mann-Whitney AUC (ties count 1/2); equals sklearn roc_auc_score."""
    r = stats.rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _ap(y, s):
    """Average precision, same step definition as sklearn average_precision_score."""
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[last]; fp = (last + 1) - tp
    prec = tp / (tp + fp); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def _calib_fast(y, p):
    """Exact MLE of calibration slope/intercept by Newton-Raphson; falls back to
    calibration() when the fit is degenerate (e.g. near-constant predictions)."""
    lp = _logit(p)
    if np.std(lp) < 1e-6:
        return calibration(y, p)
    X = np.c_[np.ones_like(lp), lp]
    w = np.array([0.0, 1.0]); ok = False
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for _ in range(30):
            mu = 1 / (1 + np.exp(-(X @ w)))
            H = X.T @ (X * (mu * (1 - mu))[:, None])
            step = np.linalg.lstsq(H, X.T @ (y - mu), rcond=None)[0]
            w = w + step
            if not np.all(np.isfinite(w)) or np.abs(w[1]) > 1e3:
                break
            if np.max(np.abs(step)) < 1e-9:
                ok = True
                break
        a = 0.0; ok2 = False
        for _ in range(30):
            mu = 1 / (1 + np.exp(-(a + lp)))
            step = (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-12)
            a += step
            if abs(step) < 1e-9:
                ok2 = True
                break
    if not (ok and ok2):
        return calibration(y, p)
    return float(w[1]), float(a)


def all_metrics(y, score, proba, thr):
    y = np.asarray(y).astype(int)
    score, proba = np.asarray(score, float), np.asarray(proba, float)
    pred = (proba >= np.asarray(thr)).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    slope, intercept = _calib_fast(y, proba)
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "auc": _auc(y, score),
        "pr_auc": _ap(y, proba),
        "prevalence": y.mean(),
        "balanced_accuracy": np.nanmean([sens, spec]),
        "sensitivity": sens,
        "specificity": spec,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        "mcc": (tp * tn - fp * fn) / den if den else 0.0,
        "brier": float(np.mean((proba - y) ** 2)),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def boot_indices_unstratified(y, n_boot=2000, seed=2026):
    """Plain patient-level bootstrap indices (prevalence varies between resamples)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    for _ in range(n_boot):
        yield rng.integers(0, n, n)


def boot_indices(y, n_boot=2000, seed=2026):
    """Stratified patient-level bootstrap indices."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def boot_auc(y, score, n_boot=2000, seed=2026):
    y, score = np.asarray(y), np.asarray(score)
    return np.array([_auc(y[i], score[i]) for i in boot_indices(y, n_boot, seed)])


def boot_metric_ci(y, score, proba, thr, n_boot=2000, seed=2026):
    """Percentile 95% CI for every metric in all_metrics."""
    y, score, proba, thr = map(np.asarray, (y, score, proba, thr))
    draws = [all_metrics(y[i], score[i], proba[i], thr[i]) for i in boot_indices(y, n_boot, seed)]
    keys = [k for k in draws[0] if k not in ("tn", "fp", "fn", "tp", "prevalence")]
    return {k: (np.nanpercentile([d[k] for d in draws], 2.5),
                np.nanpercentile([d[k] for d in draws], 97.5)) for k in keys}


def delta_auc_paired(y, score_a, score_b, n_boot=2000, seed=2026):
    """AUC(a) - AUC(b) on the same patients, paired bootstrap 95% CI."""
    y, a, b = map(np.asarray, (y, score_a, score_b))
    d = np.array([_auc(y[i], a[i]) - _auc(y[i], b[i]) for i in boot_indices(y, n_boot, seed)])
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(d, [2.5, 97.5])


def delta_auc_independent(boot_a, boot_b, point_a, point_b):
    """Difference of two independent bootstrap AUC distributions (different patients)."""
    d = np.asarray(boot_a) - np.asarray(boot_b)
    return point_a - point_b, np.percentile(d, [2.5, 97.5])


def nadeau_bengio(fold_metric_a, fold_metric_b, n_train, n_test):
    """Corrected resampled t-test over repeated k-fold results (Nadeau & Bengio 2003)."""
    d = np.asarray(fold_metric_a) - np.asarray(fold_metric_b)
    j = len(d)
    var = np.var(d, ddof=1)
    t = d.mean() / np.sqrt((1 / j + n_test / n_train) * var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    return float(d.mean()), float(t), float(p)


def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong(y, score_a, score_b):
    """Paired DeLong test for two correlated ROC AUCs."""
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for s in (np.asarray(score_a), np.asarray(score_b)):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(s)
        auc = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[pos] - tx) / n)
        v01.append(1 - (tz[neg] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else np.inf
    return float(aucs[0] - aucs[1]), float(2 * stats.norm.sf(abs(z)))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
