"""Synthetic data with the same schema as the real cohorts, for code testing only."""
import numpy as np
import pandas as pd

from data import CONTINUOUS, F_LT_FULL, F_MX_FULL, LT_LEAKY, MX_LEAKY


def synthetic_loader(cohort, seed=0):
    rng = np.random.default_rng(seed + (0 if cohort == "MX" else 1))
    n = 120 if cohort == "MX" else 80
    cols = F_MX_FULL + MX_LEAKY if cohort == "MX" else F_LT_FULL + LT_LEAKY
    y = rng.integers(0, 2, n)
    d = {}
    for c in cols:
        if c in CONTINUOUS:
            d[c] = rng.normal(35 + 3 * y, 10)
        else:
            d[c] = (rng.random(n) < 0.3 + 0.2 * y).astype(float)
    df = pd.DataFrame(d)
    for c in df.columns:  # sprinkle missing values
        df.loc[rng.random(n) < 0.1, c] = np.nan
    if cohort == "MX":  # reproduce the structural EDSS pattern
        df.loc[y == 0, MX_LEAKY] = np.nan
        df.loc[y == 1, MX_LEAKY] = rng.integers(1, 4, ((y == 1).sum(), 2))
    df["y"] = y
    df["cohort"] = cohort
    return df
