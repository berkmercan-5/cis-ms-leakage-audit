"""Run all experiments end to end.

Examples
--------
python run_all.py --list
python run_all.py --only B1 B2 --n-jobs 8
python run_all.py --all --n-jobs 8          # everything; resumes from checkpoints
python run_all.py --smoke                    # tiny synthetic run to test the code
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from experiments import (CONDITIONS, binary_mask, prepare, prepare_cross,  # noqa: E402
                         prepare_preprocessed, synthetic_whole)
import runner  # noqa: E402

ORDER = ["B1", "B2", "C1", "C2", "B3", "B4", "A1", "A1b", "A2_MX", "A2_LT", "A3_MX", "A3_LT",
         "A4_MX", "A4_LT", "A4c_MX", "A4c_LT", "A7", "A5_MX", "A5_LT", "A6_MX", "A6_LT",
         "S1_B1", "S1_B2", "S1_C1", "S1_C2",
         "A2c_MX", "A2c_LT", "A2r_MX", "A2r_LT", "A6g_MX", "A6g_LT",
         "S2_B1", "S2_B2", "S2_C1", "S2_C2"]
REVISION = ["A2c_MX", "A2c_LT", "A2r_MX", "A2r_LT", "A6g_MX", "A6g_LT"]


def run_condition(name, n_jobs, out_root, loader, n_repeats=10, n_seeds=10, n_splits=100, models=None):
    c = CONDITIONS[name]
    models = models or c["models"]
    t0 = time.time()
    if c["kind"] == "cross":
        Xtr, ytr, Xte, yte, f = prepare_cross(name, loader)
        for m in models:
            runner.cross_cohort(Xtr, ytr, Xte, yte, m, binary_mask(f), out_root / name / m,
                                n_seeds=n_seeds, n_jobs=n_jobs)
    elif c["kind"] == "split":
        X, y, f, _ = prepare(name, loader)
        runner.single_splits(X, y, models, binary_mask(f), out_root / name, c["mode"],
                             n_splits=n_splits, n_jobs=n_jobs)
    else:
        X, y, f, inside = prepare(name, loader)
        extra = synthetic_whole(name, loader) if c.get("smote_extra") else None
        for m in models:
            Xm = X if inside else prepare_preprocessed(X, f, m)
            runner.nested_cv(Xm, y, m, binary_mask(f), out_root / name / m, n_repeats=n_repeats,
                             preprocess_inside=inside, want_shap=c.get("shap", False), n_jobs=n_jobs,
                             select_k=c.get("select_inside"), smote_inside=c.get("smote_inside", False),
                             extra=extra)
    print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--revision", action="store_true", help="only the control conditions added post hoc")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="synthetic data, 1 repeat, 2 seeds, 3 splits")
    a = ap.parse_args()

    if a.list:
        for n in ORDER:
            print(n, CONDITIONS[n])
        return
    if a.smoke:
        from smoke import synthetic_loader
        out = ROOT / "results" / "smoke"
        for n in (a.only or (REVISION if a.revision else ORDER)):
            run_condition(n, a.n_jobs, out, synthetic_loader, n_repeats=1, n_seeds=2, n_splits=3,
                          models=a.models)
        return
    from data import load
    names = ORDER if a.all else (REVISION if a.revision else a.only)
    for n in names:
        run_condition(n, a.n_jobs, ROOT / "results" / "raw", load, models=a.models)


if __name__ == "__main__":
    main()
