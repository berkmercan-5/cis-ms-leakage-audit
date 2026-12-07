"""Turn raw results into Tables 2-5, Figures 1-4 and supplementary tables.

Usage: python src/summarize.py [results_root]   (default: results/raw)
"""
import pickle
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import F_COMMON  # noqa: E402
from experiments import CONDITIONS, F_COMMON_NO_SPINAL  # noqa: E402
import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALL4 = ["lr", "rf", "xgb", "svm"]
MODELS = ["dummy"] + ALL4
NAMES = {"dummy": "Reference", "lr": "LR", "rf": "RF", "xgb": "XGBoost", "svm": "SVM"}


# ----------------------------------------------------------------------- loading
def _pickles(d):
    return [pickle.load(open(p, "rb")) for p in sorted(Path(d).glob("*.pkl"))]


def cv_runs(raw, cond, model):
    folds = _pickles(raw / cond / model)
    if not folds:
        return None
    n = max(int(f["test_idx"].max()) for f in folds) + 1
    reps = sorted({f["repeat"] for f in folds})
    score, proba, thr = (np.full((len(reps), n), np.nan) for _ in range(3))
    y = np.full(n, -1)
    for f in folds:
        r = reps.index(f["repeat"])
        score[r, f["test_idx"]], proba[r, f["test_idx"]], thr[r, f["test_idx"]] = f["score"], f["proba"], f["thr"]
        y[f["test_idx"]] = f["y"]
    return {"y": y, "score": score, "proba": proba, "thr": thr, "folds": folds}


def cross_runs(raw, cond, model):
    seeds = _pickles(raw / cond / model)
    if not seeds:
        return None
    return {"y": seeds[0]["y"], "score": np.vstack([s["score"] for s in seeds]),
            "proba": np.vstack([s["proba"] for s in seeds]),
            "thr": np.vstack([np.full(len(s["y"]), s["thr"]) for s in seeds]), "seeds": seeds}


# ----------------------------------------------------------------------- summaries
KEYS = ["auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "f1", "mcc",
        "brier", "cal_slope", "cal_intercept"]


def _metrics(y, score, proba, thr):
    m = M.all_metrics(y, score, proba, thr)
    if np.std(proba) < 1e-9:                      # constant predictions: calibration undefined
        m["cal_slope"] = m["cal_intercept"] = np.nan
    return m


def nb_ci(values, n_train, n_test, level=0.95):
    """Mean and Nadeau-Bengio corrected t-interval over repeated k-fold results."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    j = len(v)
    se = np.sqrt((1 / j + n_test / n_train) * v.var(ddof=1))
    h = stats.t.ppf(0.5 + level / 2, j - 1) * se
    return v.mean(), v.mean() - h, v.mean() + h, se


def summarize_cv(run):
    """Primary estimates = mean over the 50 outer folds; 95% CI = corrected resampled t-interval."""
    fs = sorted(run["folds"], key=lambda f: (f["repeat"], f["fold"]))
    per = pd.DataFrame([_metrics(f["y"], f["score"], f["proba"], np.full(len(f["y"]), f["thr"])
                                 if np.ndim(f["thr"]) == 0 else f["thr"]) for f in fs])
    n_tr, n_te = fs[0]["n_train"], fs[0]["n_test"]
    out = {"n_train": n_tr, "n_test": n_te, "fold_auc": per["auc"].to_numpy()}
    for k in KEYS:
        mu, lo, hi, se = nb_ci(per[k], n_tr, n_te)
        out[k], out[f"{k}_lo"], out[f"{k}_hi"], out[f"{k}_se"] = mu, lo, hi, se
    # Calibration from pooled out-of-fold predictions per repeat (fold-level fits are unstable
    # with ~28-55 test patients); point = mean over repeats, CI = patient bootstrap averaging over repeats.
    y = run["y"]
    P = run["proba"]
    cal = np.array([M._calib_fast(y, P[r]) if np.std(P[r]) > 1e-9 else (np.nan, np.nan) for r in range(len(P))])
    out["cal_slope"], out["cal_intercept"] = np.nanmean(cal[:, 0]), np.nanmean(cal[:, 1])
    if np.all(np.isnan(cal)):
        for k in ("cal_slope", "cal_intercept"):
            out[f"{k}_lo"] = out[f"{k}_hi"] = out[f"{k}_se"] = np.nan
    else:
        draws = []
        for idx in M.boot_indices(y, 2000, 2026):
            draws.append(np.mean([M._calib_fast(y[idx], P[r][idx]) for r in range(len(P))], axis=0))
        draws = np.array(draws)
        for j, k in enumerate(("cal_slope", "cal_intercept")):
            out[f"{k}_lo"], out[f"{k}_hi"] = np.nanpercentile(draws[:, j], [2.5, 97.5])
            out[f"{k}_se"] = np.nanstd(draws[:, j], ddof=1)
    rep = pd.Series(per["auc"].to_numpy()).groupby([f["repeat"] for f in fs]).mean()
    out["auc_sd"] = rep.std(ddof=1)
    out["prevalence"] = float(np.mean(run["y"]))
    for c in ("tn", "fp", "fn", "tp"):
        out[c] = per[c].groupby([f["repeat"] for f in fs]).sum().mean()
    out["mean_score"], out["mean_proba"] = run["score"].mean(0), run["proba"].mean(0)
    return out


def summarize_cross(run, n_boot=2000, seed=2026):
    """Point = mean over training seeds; CI = patient bootstrap of the external cohort,
    averaging each metric over seeds within every resample."""
    y = run["y"]
    S, P, T = run["score"], run["proba"], run["thr"]
    per = pd.DataFrame([_metrics(y, S[i], P[i], T[i]) for i in range(len(S))])
    draws = []
    for idx in M.boot_indices(y, n_boot, seed):
        d = pd.DataFrame([_metrics(y[idx], S[i][idx], P[i][idx], T[i][idx]) for i in range(len(S))])
        draws.append(d[KEYS].mean())
    draws = pd.DataFrame(draws)
    out = {"prevalence": float(np.mean(y)), "boot": draws}
    for k in KEYS:
        out[k] = per[k].mean()
        out[f"{k}_lo"], out[f"{k}_hi"] = np.nanpercentile(draws[k], [2.5, 97.5])
        out[f"{k}_se"] = np.nanstd(draws[k], ddof=1)
    out["auc_sd"] = per["auc"].std(ddof=1)
    for c in ("tn", "fp", "fn", "tp"):
        out[c] = per[c].mean()
    out["mean_score"], out["mean_proba"] = S.mean(0), P.mean(0)
    return out


def diff_ci(a, b, key="auc"):
    """a - b. Same folds (same patients, same splits) -> paired corrected t on fold differences;
    otherwise independent normal approximation from the two standard errors."""
    if "fold_auc" in a and "fold_auc" in b and a.get("_folds_id") == b.get("_folds_id") \
            and len(a["fold_auc"]) == len(b["fold_auc"]) and key == "auc":
        mu, lo, hi, _ = nb_ci(a["fold_auc"] - b["fold_auc"], a["n_train"], a["n_test"])
        return mu, (lo, hi)
    d = a[key] - b[key]
    h = 1.96 * np.sqrt(a[f"{key}_se"] ** 2 + b[f"{key}_se"] ** 2)
    return d, (d - h, d + h)


BOUNDED = {"auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "f1", "brier"}


def fmt(v, lo, hi, d=3, key=None):
    if key in BOUNDED:
        lo, hi = max(lo, 0.0), min(hi, 1.0)
    return f"{v:.{d}f} ({lo:.{d}f}–{hi:.{d}f})"


def metric_table(rows):
    keep = ["auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "f1", "mcc",
            "brier", "cal_slope", "cal_intercept"]
    t = []
    for label, s in rows:
        r = {"condition": label[0], "model": NAMES[label[1]], "prevalence": round(s["prevalence"], 3)}
        for k in keep:
            undefined = np.isnan(s[k]) or (label[1] == "dummy" and k.startswith("cal_"))
            r[k] = "—" if undefined else fmt(s[k], s[f"{k}_lo"], s[f"{k}_hi"], key=k)
        r["auc_sd_repeats"] = round(s["auc_sd"], 3)
        r["confusion (tn/fp/fn/tp, mean)"] = "/".join(f"{s[c]:.1f}" for c in ("tn", "fp", "fn", "tp"))
        t.append(r)
    return pd.DataFrame(t)


# ----------------------------------------------------------------------- Experiment B
def experiment_b(raw, S):
    rows, nb = [], []
    for cond in ["B1", "B2", "B3", "B4"]:
        for m in MODELS:
            if (cond, m) in S:
                rows.append(((cond, m), S[(cond, m)]))
        # Nadeau-Bengio pairwise comparisons among the four models (secondary)
        fold_auc = {}
        for m in ALL4:
            run = cv_runs(raw, cond, m)
            if run:
                fs = sorted(run["folds"], key=lambda f: (f["repeat"], f["fold"]))
                fold_auc[m] = [f["auc"] for f in fs]
                n_tr, n_te = fs[0]["n_train"], fs[0]["n_test"]
        for a, b in combinations(fold_auc, 2):
            d, t, p = M.nadeau_bengio(fold_auc[a], fold_auc[b], n_tr, n_te)
            nb.append({"condition": cond, "comparison": f"{NAMES[a]} vs {NAMES[b]}", "mean_dAUC": round(d, 3),
                       "t": round(t, 2), "p": p})
    nb = pd.DataFrame(nb)
    if len(nb):
        nb["p_holm"] = np.concatenate([M.holm(g["p"].values) for _, g in nb.groupby("condition", sort=False)])
    # F-COMMON vs F-FULL on the same patients
    full = []
    for common, fullc in [("B1", "B3"), ("B2", "B4")]:
        for m in ALL4:
            if (common, m) in S and (fullc, m) in S:
                d, ci = diff_ci(S[(fullc, m)], S[(common, m)])
                full.append({"cohort": CONDITIONS[common]["cohort"], "model": NAMES[m],
                             "dAUC (full - common)": fmt(d, *ci)})
    return metric_table(rows), nb, pd.DataFrame(full)


# ----------------------------------------------------------------------- Experiment A
A_REF = {"A1": "B1", "A1b": "B1", "A2_MX": "B1", "A2_LT": "B2", "A3_MX": "B1", "A3_LT": "B2",
         "A4_MX": "A4c_MX", "A4_LT": "A4c_LT", "A7": "B2"}


def experiment_a(raw, S):
    rows = []
    for cond, ref in A_REF.items():
        for m in ALL4:
            if (cond, m) not in S or (ref, m) not in S:
                continue
            a, r = S[(cond, m)], S[(ref, m)]
            d, ci = diff_ci(a, r)   # paired by fold when folds match; A2 (augmented rows) unpaired
            rows.append({"condition": cond, "cohort": CONDITIONS[cond]["cohort"], "model": NAMES[m],
                         "AUC leaky": fmt(a["auc"], a["auc_lo"], a["auc_hi"], key="auc"),
                         "AUC clean (A0)": fmt(r["auc"], r["auc_lo"], r["auc_hi"], key="auc"),
                         "dAUC": fmt(d, *ci), "_d": d, "_lo": ci[0], "_hi": ci[1], "_auc": a["auc"],
                         "_auc_lo": max(a["auc_lo"], 0), "_auc_hi": min(a["auc_hi"], 1)})
    # A5 / A6: distributions over 100 single splits
    split_rows = []
    for coh in ["MX", "LT"]:
        a5 = _pickles(raw / f"A5_{coh}")
        if a5:
            v = np.array([s["auc"] for s in a5])
            split_rows.append({"condition": "A5", "cohort": coh, "model": "best of 4 models x all settings",
                               "median": v.median() if hasattr(v, "median") else np.median(v),
                               "p10": np.percentile(v, 10), "p90": np.percentile(v, 90),
                               "min": v.min(), "max": v.max(), "n_splits": len(v)})
        a6 = _pickles(raw / f"A6_{coh}")
        for m in ALL4:
            v = np.array([s[m] for s in a6 if m in s])
            if len(v):
                split_rows.append({"condition": "A6", "cohort": coh, "model": NAMES[m], "median": np.median(v),
                                   "p10": np.percentile(v, 10), "p90": np.percentile(v, 90),
                                   "min": v.min(), "max": v.max(), "n_splits": len(v)})
    return pd.DataFrame(rows), pd.DataFrame(split_rows).round(3)


# ----------------------------------------------------------------------- Experiment C
def experiment_c(S, prefix=""):
    rows = []
    for cond, ref in [(f"{prefix}C1", f"{prefix}B1"), (f"{prefix}C2", f"{prefix}B2")]:
        for m in MODELS:
            if (cond, m) not in S or (ref, m) not in S:
                continue
            c, b = S[(cond, m)], S[(ref, m)]
            d, ci = diff_ci(c, b)
            spec = CONDITIONS[cond]
            rows.append({"condition": cond, "train->test": f"{spec['train']}->{spec['test']}", "model": NAMES[m],
                         "AUC cross": fmt(c["auc"], c["auc_lo"], c["auc_hi"]),
                         "AUC within (train cohort)": fmt(b["auc"], b["auc_lo"], b["auc_hi"]),
                         "gap": fmt(d, *ci),
                         "F1 cross": fmt(c["f1"], c["f1_lo"], c["f1_hi"]),
                         "cal slope": "—" if np.isnan(c["cal_slope"]) else fmt(c["cal_slope"], c["cal_slope_lo"], c["cal_slope_hi"], 2),
                         "cal intercept": "—" if np.isnan(c["cal_intercept"]) else fmt(c["cal_intercept"], c["cal_intercept_lo"], c["cal_intercept_hi"], 2),
                         "AUC sd over seeds": round(c["auc_sd"], 3)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- Experiment D
def _fold_shap(raw, cond, model):
    folds = [f for f in _pickles(raw / cond / model) if "shap" in f]
    return sorted(folds, key=lambda f: (f["repeat"], f["fold"]))


def kendall_w(rank_matrix):
    """rank_matrix: raters (folds) x items (features), ranks 1..k."""
    m, k = rank_matrix.shape
    r = rank_matrix.sum(0)
    s = ((r - r.mean()) ** 2).sum()
    return 12 * s / (m ** 2 * (k ** 3 - k))


def shap_profile(raw, cond, model, features):
    folds = _fold_shap(raw, cond, model)
    if not folds:
        return None
    imp = np.vstack([np.abs(f["shap"]).mean(0) for f in folds])            # folds x features
    ranks = np.vstack([stats.rankdata(-row) for row in imp])
    sv = np.vstack([f["shap"] for f in folds])
    xv = np.vstack([f["X_test_unscaled"] for f in folds])
    direction = {}
    for j, feat in enumerate(features):
        if feat == "age":
            rho = stats.spearmanr(xv[:, j], sv[:, j]).statistic
            direction[feat] = np.sign(rho)
        else:
            one, zero = sv[xv[:, j] == 1, j], sv[xv[:, j] == 0, j]
            direction[feat] = np.sign(one.mean() - zero.mean()) if len(one) and len(zero) else 0.0
    return {"mean_abs": imp.mean(0), "rank": stats.rankdata(-imp.mean(0)),
            "top3": (ranks <= 3).mean(0), "W": kendall_w(ranks), "direction": direction,
            "sv": sv, "xv": xv, "imp_folds": imp}


def experiment_d(raw, S):
    feats = F_COMMON
    tree = max(["rf", "xgb"], key=lambda m: np.mean([S[(c, m)]["auc"] for c in ("B1", "B2") if (c, m) in S]
                                                 or [-1]))
    meta = pd.read_csv(RES / "meta_evidence.csv").set_index("variable")
    prof = {(c, m): shap_profile(raw, c, m, feats) for c in ("B1", "B2") for m in (tree, "lr")}
    rows, stab = [], []
    for m in (tree, "lr"):
        mx, lt = prof[("B1", m)], prof[("B2", m)]
        if mx is None or lt is None:
            continue
        rho = stats.spearmanr(mx["mean_abs"], lt["mean_abs"]).statistic
        rng = np.random.default_rng(2026)
        boots = []
        for _ in range(2000):
            i = rng.integers(0, len(mx["imp_folds"]), len(mx["imp_folds"]))
            k = rng.integers(0, len(lt["imp_folds"]), len(lt["imp_folds"]))
            boots.append(stats.spearmanr(mx["imp_folds"][i].mean(0), lt["imp_folds"][k].mean(0)).statistic)
        stab.append({"model": NAMES[m], "Kendall W (MX)": round(mx["W"], 3), "Kendall W (LT)": round(lt["W"], 3),
                     "Spearman rho MX vs LT": fmt(rho, *np.nanpercentile(boots, [2.5, 97.5]), 2)})
        for j, f in enumerate(feats):
            exp = meta.loc[f, "expected_direction"]
            exp_sign = {"positive": 1, "negative (younger = higher risk)": -1}.get(exp, None)
            def agree(sign):
                if exp_sign is None:
                    return "not comparable" if exp.startswith("not") else "n/a (no association)"
                return "yes" if sign == exp_sign else "no"
            rows.append({"model": NAMES[m], "variable": f,
                         "meta OR (95% CI)": "" if pd.isna(meta.loc[f, "OR"]) else
                         f"{meta.loc[f, 'OR']:.2f} ({meta.loc[f, 'CI_low']:.2f}–{meta.loc[f, 'CI_high']:.2f})",
                         "meta direction": exp,
                         "MX rank": int(mx["rank"][j]), "MX direction": int(mx["direction"][f]),
                         "MX agrees": agree(mx["direction"][f]), "MX top-3 freq": round(mx["top3"][j], 2),
                         "LT rank": int(lt["rank"][j]), "LT direction": int(lt["direction"][f]),
                         "LT agrees": agree(lt["direction"][f]), "LT top-3 freq": round(lt["top3"][j], 2)})
    leak = None
    a1 = shap_profile(raw, "A1", tree, F_COMMON + ["edss_initial", "edss_final"])
    if a1:
        share = a1["mean_abs"] / a1["mean_abs"].sum()
        leak = pd.DataFrame({"variable": F_COMMON + ["edss_initial", "edss_final"],
                             "mean |SHAP|": a1["mean_abs"].round(4), "share": share.round(3),
                             "rank": a1["rank"].astype(int)}).sort_values("rank")
    return tree, prof, pd.DataFrame(rows), pd.DataFrame(stab), leak


# ----------------------------------------------------------------------- figures
def figure1(a_table, S, out):
    lit = pd.read_csv(RES / "literature_values.csv")
    lit = lit[(lit.metric == "AUC") & lit.dataset.str.startswith("MX")]
    ours = a_table[(a_table.cohort == "MX") & a_table.model.isin(["LR", "XGBoost"])
                   & a_table.condition.isin(["A1", "A1b", "A2_MX", "A3_MX"])]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * (len(lit) + len(ours) + 2) + 1))
    y = 0
    labels = []
    for _, r in lit.iterrows():
        ax.plot(r.value, y, "s", color="#888888")
        labels.append(f"{r.study} (published)")
        y += 1
    for m in ["LR", "XGBoost"]:
        key = {"LR": "lr", "XGBoost": "xgb"}[m]
        if ("B1", key) in S:
            s = S[("B1", key)]
            ax.errorbar(s["auc"], y, xerr=[[s["auc"] - s["auc_lo"]], [s["auc_hi"] - s["auc"]]], fmt="o",
                        color="#1f6f43", capsize=3)
            labels.append(f"Reference pipeline, nested CV ({m})")
            y += 1
    for coh_key, lab in [("A5_MX", "Single 80/20 split, best model+settings picked on test")]:
        a5 = _pickles(Path(RAW_DIR) / coh_key) if RAW_DIR else []
        if a5:
            v = np.array([q["auc"] for q in a5])
            p10, med, p90 = np.percentile(v, [10, 50, 90])
            ax.plot([v.min(), v.max()], [y, y], "-", color="#d9a441", lw=1)
            ax.plot([p10, p90], [y, y], "-", color="#d9a441", lw=5, solid_capstyle="butt")
            ax.plot(med, y, "o", color="#8a5a00")
            labels.append(f"{lab} (100 splits)")
            y += 1
    a6g = _pickles(Path(RAW_DIR) / "A6g_MX") if RAW_DIR else []
    if a6g:
        v = np.array([q["auc"] for q in a6g])
        p10, med, p90 = np.percentile(v, [10, 50, 90])
        ax.plot([v.min(), v.max()], [y, y], "-", color="#6fae95", lw=1)
        ax.plot([p10, p90], [y, y], "-", color="#6fae95", lw=5, solid_capstyle="butt")
        ax.plot(med, y, "o", color="#2e6b52")
        labels.append("Single 80/20 split, best model+settings picked by inner CV (100 splits)")
        y += 1
    a6 = _pickles(Path(RAW_DIR) / "A6_MX") if RAW_DIR else []
    for m, key in [("LR", "lr"), ("XGBoost", "xgb")]:
        if a6:
            v = np.array([q[key] for q in a6])
            p10, med, p90 = np.percentile(v, [10, 50, 90])
            ax.plot([v.min(), v.max()], [y, y], "-", color="#7a9cc6", lw=1)
            ax.plot([p10, p90], [y, y], "-", color="#7a9cc6", lw=5, solid_capstyle="butt")
            ax.plot(med, y, "o", color="#2f5d8c")
            labels.append(f"Single 80/20 split, tuned on training part ({m}, 100 splits)")
            y += 1
    pretty = {"A1": "A1 EDSS, whole-cohort mean", "A1b": "A1b EDSS, imputed in pipeline",
              "A2_MX": "A2 SMOTE before splitting", "A3_MX": "A3 whole-cohort preprocessing"}
    for _, r in ours.iterrows():
        ax.errorbar(r._auc, y, xerr=[[max(r._auc - r._auc_lo, 0)], [max(r._auc_hi - r._auc, 0)]], fmt="o", color="#b5442b", capsize=3)
        labels.append(f"{pretty.get(r.condition, r.condition)} ({r.model})")
        y += 1
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("AUC-ROC, Mexican cohort")
    ax.set_xlim(0.5, 1.01)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figure1_literature_vs_ours.png", dpi=300)
    plt.close(fig)


GRID = np.linspace(0, 1, 2001)


def _mean_roc(pairs):
    """Vertical average of ROC curves on a common FPR grid. Because averaging is linear,
    the area under the mean curve equals the mean of the individual AUCs (up to grid error)."""
    tprs = []
    for y, s in pairs:
        fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
        t = np.interp(GRID, fpr, tpr)
        t[0] = 0.0
        tprs.append(t)
    return np.mean(tprs, axis=0)


def figure2(S, out, models=("lr", "xgb")):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    raw = Path(RAW_DIR)
    check = []
    for col, (within, cross, title) in enumerate([("B1", "C1", "Trained on MX"), ("B2", "C2", "Trained on LT")]):
        for m, ls in zip(models, ["-", "--"]):
            for cond, color, lab in [(within, "#1f6f43", "within"), (cross, "#b5442b", "cross-cohort")]:
                if (cond, m) not in S:
                    continue
                s = S[(cond, m)]
                if cond == within:
                    run = cv_runs(raw, cond, m)
                    pairs = [(f["y"], f["score"]) for f in run["folds"]]
                else:
                    run = cross_runs(raw, cond, m)
                    pairs = [(run["y"], run["score"][i]) for i in range(len(run["score"]))]
                mean_tpr = _mean_roc(pairs)
                area = float(np.trapezoid(mean_tpr, GRID))
                check.append({"condition": cond, "model": NAMES[m], "AUC table": round(s["auc"], 4),
                              "area under drawn curve": round(area, 4)})
                axes[0, col].plot(GRID, mean_tpr, ls, color=color, label=f"{NAMES[m]} {lab} (AUC {s['auc']:.3f})")
                q = pd.qcut(s["mean_proba"], 5, duplicates="drop")
                g = pd.DataFrame({"p": s["mean_proba"], "y": s["y"], "q": q}).groupby("q", observed=True).mean()
                axes[1, col].plot(g.p, g.y, ls + "o", color=color, label=f"{NAMES[m]} {lab}")
        axes[0, col].plot([0, 1], [0, 1], ":", color="grey")
        axes[0, col].set(title=title, xlabel="1 - specificity", ylabel="Sensitivity")
        axes[0, col].legend(fontsize=7, loc="lower right")
        axes[1, col].plot([0, 1], [0, 1], ":", color="grey")
        axes[1, col].set(xlabel="Mean predicted probability", ylabel="Observed proportion", xlim=(0, 1), ylim=(0, 1))
        axes[1, col].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "figure2_roc_calibration.png", dpi=300)
    plt.close(fig)
    return pd.DataFrame(check)


def calibration_bootstrap_sensitivity(S, n_boot=2000, seed=2026):
    """Calibration CIs with the stratified bootstrap (primary) and a plain bootstrap (sensitivity)."""
    raw = Path(RAW_DIR)
    rows = []
    for cond in ("B1", "B2", "B3", "B4", "C1", "C2"):
        for m in ALL4:
            if (cond, m) not in S:
                continue
            s = S[(cond, m)]
            run = cv_runs(raw, cond, m) if cond.startswith("B") else cross_runs(raw, cond, m)
            y, P = run["y"], run["proba"]
            draws = []
            for idx in M.boot_indices_unstratified(y, n_boot, seed):
                if y[idx].min() == y[idx].max():
                    continue
                draws.append(np.nanmean([M._calib_fast(y[idx], P[r][idx]) for r in range(len(P))], axis=0))
            draws = np.array(draws)
            for j, k in enumerate(("cal_slope", "cal_intercept")):
                lo, hi = np.nanpercentile(draws[:, j], [2.5, 97.5])
                rows.append({"condition": cond, "model": NAMES[m], "metric": k.replace("cal_", "calibration "),
                             "estimate": round(s[k], 3),
                             "CI stratified (primary)": f"{s[k + '_lo']:.3f} to {s[k + '_hi']:.3f}",
                             "CI plain bootstrap": f"{lo:.3f} to {hi:.3f}",
                             "width ratio (plain/stratified)": round((hi - lo) / (s[k + '_hi'] - s[k + '_lo']), 2)})
    return pd.DataFrame(rows)


def figure3(prof, tree, out):
    import shap
    fig = plt.figure(figsize=(12, 5))
    for i, (cond, title) in enumerate([("B1", "Mexico"), ("B2", "Lithuania")]):
        p = prof.get((cond, tree))
        if p is None:
            continue
        plt.subplot(1, 2, i + 1)
        shap.summary_plot(p["sv"], p["xv"], feature_names=F_COMMON, show=False, plot_size=None, sort=True)
        plt.title(f"{title} ({NAMES[tree]})")
    plt.tight_layout()
    fig.savefig(out / "figure3_shap_summary.png", dpi=300)
    plt.close(fig)


def figure4(prof, tree, out):
    cols = [("B1", tree), ("B2", tree), ("B1", "lr"), ("B2", "lr")]
    data = np.column_stack([prof[c]["top3"] if prof.get(c) else np.full(len(F_COMMON), np.nan) for c in cols])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(data, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), [f"{'MX' if c == 'B1' else 'LT'} {NAMES[m]}" for c, m in cols])
    ax.set_yticks(range(len(F_COMMON)), F_COMMON)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > 0.6 else "black")
    fig.colorbar(im, label="Share of 50 outer folds in top 3")
    fig.tight_layout()
    fig.savefig(out / "figure4_top3_frequency.png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------- main
RAW_DIR = None


def main(raw=RES / "raw"):
    global RAW_DIR
    raw = Path(raw)
    RAW_DIR = raw
    out = RES / "tables"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_summary_cache.pkl"
    if cache.exists():
        S = pickle.load(open(cache, "rb"))
    else:
        from joblib import Parallel, delayed

        def one(cond, kind, m):
            if kind == "cv":
                run = cv_runs(raw, cond, m)
                if run is None:
                    return None
                r = summarize_cv(run)
                fs = sorted(run["folds"], key=lambda f: (f["repeat"], f["fold"]))
                r["_folds_id"] = hash(tuple(tuple(np.sort(f["test_idx"]).tolist()) for f in fs))
            else:
                run = cross_runs(raw, cond, m)
                if run is None:
                    return None
                r = summarize_cross(run)
            return (cond, m), r | {"y": run["y"]}
        jobs = [(c, s["kind"], m) for c, s in CONDITIONS.items() if s["kind"] != "split" for m in s["models"]]
        S = dict(r for r in Parallel(n_jobs=-1, verbose=5)(delayed(one)(*j) for j in jobs) if r)
        pickle.dump(S, open(cache, "wb"))
    print(f"loaded {len(S)} condition x model results")

    t3, nb, full = experiment_b(raw, S)
    t3.to_csv(out / "table3_within_cohort.csv", index=False)
    nb.to_csv(out / "supp_model_comparisons.csv", index=False)
    full.to_csv(out / "supp_common_vs_full.csv", index=False)
    t2, splits = experiment_a(raw, S)
    t2.drop(columns=[c for c in t2.columns if c.startswith("_")]).to_csv(out / "table2_leakage.csv", index=False)
    splits.to_csv(out / "table2b_single_splits.csv", index=False)
    experiment_c(S).to_csv(out / "table4_cross_cohort.csv", index=False)
    s1 = pd.concat([metric_table([((c, m), S[(c, m)]) for c in ("S1_B1", "S1_B2") for m in MODELS if (c, m) in S]),
                    ])
    s1.to_csv(out / "supp_s1_within.csv", index=False)
    experiment_c(S, prefix="S1_").to_csv(out / "supp_s1_cross.csv", index=False)
    s1_diff = []
    for c in ("B1", "B2", "C1", "C2"):
        for m in ALL4:
            if (c, m) in S and (f"S1_{c}", m) in S:
                d = S[(f"S1_{c}", m)]["auc"] - S[(c, m)]["auc"]
                s1_diff.append({"condition": c, "model": NAMES[m], "AUC primary": round(S[(c, m)]["auc"], 3),
                                "AUC S1": round(S[(f"S1_{c}", m)]["auc"], 3), "difference": round(d, 3),
                                "abs diff < 0.03": abs(d) < 0.03})
    pd.DataFrame(s1_diff).to_csv(out / "supp_s1_rule.csv", index=False)
    # Sensitivity analysis S2 (v1.2.0): without the cortical/juxtacortical lesion variable
    if all((c, "lr") in S for c in ("S2_B1", "S2_B2", "S2_C1", "S2_C2")):
        metric_table([((c, m), S[(c, m)]) for c in ("S2_B1", "S2_B2") for m in MODELS if (c, m) in S]
                     ).to_csv(out / "supp_s2_within.csv", index=False)
        experiment_c(S, prefix="S2_").to_csv(out / "supp_s2_cross.csv", index=False)
        s2_diff = []
        for c in ("B1", "B2", "C1", "C2"):
            for m in ALL4:
                if (c, m) in S and (f"S2_{c}", m) in S:
                    d = S[(f"S2_{c}", m)]["auc"] - S[(c, m)]["auc"]
                    s2_diff.append({"condition": c, "model": NAMES[m], "AUC primary": round(S[(c, m)]["auc"], 3),
                                    "AUC S2": round(S[(f"S2_{c}", m)]["auc"], 3), "difference": round(d, 3),
                                    "abs diff < 0.03": abs(d) < 0.03})
        pd.DataFrame(s2_diff).to_csv(out / "supp_s2_rule.csv", index=False)

    if ("B1", "rf") in S or ("B1", "xgb") in S:
        tree, prof, t5, stab, leak = experiment_d(raw, S)
        t5.to_csv(out / "table5_shap_vs_meta.csv", index=False)
        stab.to_csv(out / "supp_shap_stability.csv", index=False)
        if leak is not None:
            leak.to_csv(out / "supp_shap_under_A1.csv", index=False)
        figure3(prof, tree, out)
        figure4(prof, tree, out)
        print("explained tree model:", tree)
    if len(t2):
        figure1(t2, S, out)
    figure2(S, out).to_csv(out / "supp_figure2_auc_check.csv", index=False)
    calibration_bootstrap_sensitivity(S).to_csv(out / "supp_calibration_bootstrap.csv", index=False)
    print("written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RES / "raw")
