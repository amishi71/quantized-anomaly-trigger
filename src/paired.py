"""Paired-by-seed comparison used by the ablation and recipe studies."""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired_summary(df: pd.DataFrame, base: str, by=("arch",), variant="variant", seed="seed",
                   value="auc_pooled") -> pd.DataFrame:
    """Per group in `by` and per variant: mean/sd of `value`, and the paired difference to `base`
    (same seed), with a 95% t-interval over seeds and the number of seeds where the variant is higher."""
    from scipy import stats

    rows = []
    for key, g in df.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        piv = g.pivot_table(index=seed, columns=variant, values=value)
        if base not in piv.columns:
            continue
        for v in piv.columns:
            d = (piv[v] - piv[base]).dropna()
            n = len(d)
            sem = d.std() / np.sqrt(n) if n > 1 else np.nan
            half = stats.t.ppf(0.975, n - 1) * sem if n > 1 else np.nan
            rows.append({**dict(zip(by, key)), "variant": v, "n_seeds": n, "mean": piv[v].mean(),
                         "sd": piv[v].std(), "base_mean": piv[base].mean(), "paired_diff": d.mean(),
                         "ci_lo": d.mean() - half, "ci_hi": d.mean() + half, "seeds_higher": int((d > 0).sum())})
    return pd.DataFrame(rows)


def verdict(row) -> str:
    """Plain-language reading of a paired 95% interval."""
    if not np.isfinite(row["ci_lo"]):
        return "n/a"
    if row["ci_lo"] > 0:
        return "higher than baseline"
    if row["ci_hi"] < 0:
        return "lower than baseline"
    return "no detectable difference"
