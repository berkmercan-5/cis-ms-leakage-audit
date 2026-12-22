"""Helper for a1b_rounded.py: runs the same A1c folds in reverse order, so that a second
process can share the work. Each fold is skipped when its pickle already exists, and every
fold is deterministic, so results do not depend on which process computed them.

Usage: python reanalysis/a1b_rounded_reverse.py rf
"""
import sys
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "reanalysis"))

import numpy as np  # noqa: E402
import pipeline as P  # noqa: E402
import runner  # noqa: E402
from a1b_rounded import IntegerRounder  # noqa: E402
from data import MX_LEAKY  # noqa: E402
from experiments import binary_mask, prepare  # noqa: E402

model = sys.argv[1]
X, y, features, inside = prepare("A1b")
edss_cols = [features.index(v) for v in MX_LEAKY]
original_build = P.build


def build_rounded(name, mask, preprocess_inside=True, select_k=None, smote_inside=False):
    pipe = original_build(name, mask, preprocess_inside, select_k, smote_inside)
    steps = list(pipe.steps)
    pos = [n for n, _ in steps].index("round") + 1
    steps.insert(pos, ("round_edss", IntegerRounder(edss_cols)))
    return Pipeline(steps)


runner.build = build_rounded
X, y = np.asarray(X, dtype=float), np.asarray(y).astype(int)
tasks = []
for r in range(10):
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(X, y)):
        tasks.append((r, f, tr, te))
out = ROOT / "results" / "raw" / "A1bR" / model
for r, f, tr, te in reversed(tasks):
    p = out / f"r{r}_f{f}.pkl"
    if p.exists():
        continue
    runner._outer_task(X, y, model, binary_mask(features), r, f, tr, te, True, False, p)
    print("done", r, f, flush=True)
