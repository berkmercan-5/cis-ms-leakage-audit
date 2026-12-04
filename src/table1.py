"""Table 1: cohort characteristics, missingness by class, SMD."""
from pathlib import Path

import numpy as np
import pandas as pd

from data import CONTINUOUS, F_COMMON, load

OUT = Path(__file__).resolve().parents[1] / "results"


def describe(s: pd.Series) -> str:
    s = s.dropna()
    if s.name in CONTINUOUS:
        return f"{s.mean():.1f} ({s.std():.1f})"
    return f"{int(s.sum())} ({100 * s.mean():.1f}%)"


def smd(a: pd.Series, b: pd.Series, continuous: bool) -> float:
    a, b = a.dropna(), b.dropna()
    if continuous:
        pooled = np.sqrt((a.var() + b.var()) / 2)
        return (a.mean() - b.mean()) / pooled
    p1, p2 = a.mean(), b.mean()
    pooled = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return (p1 - p2) / pooled


def main():
    mx, lt = load("MX"), load("LT")
    rows = []
    for v in F_COMMON:
        row = {"variable": v}
        for name, d in [("MX", mx), ("LT", lt)]:
            row[f"{name}_all"] = describe(d[v])
            row[f"{name}_conv"] = describe(d.loc[d.y == 1, v])
            row[f"{name}_nonconv"] = describe(d.loc[d.y == 0, v])
            row[f"{name}_miss_conv"] = f"{100 * d.loc[d.y == 1, v].isna().mean():.1f}%"
            row[f"{name}_miss_nonconv"] = f"{100 * d.loc[d.y == 0, v].isna().mean():.1f}%"
        row["SMD_MX_vs_LT"] = round(smd(mx[v], lt[v], v in CONTINUOUS), 2)
        rows.append(row)
    t = pd.DataFrame(rows)
    header = pd.DataFrame([{
        "variable": "n (converted)",
        "MX_all": f"{len(mx)} ({mx.y.sum()})", "LT_all": f"{len(lt)} ({lt.y.sum()})",
    }])
    t = pd.concat([header, t], ignore_index=True)
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "table1.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
