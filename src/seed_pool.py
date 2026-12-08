"""Pool seeds 42-56 for the unpruned variants (FP32, 8-bit, 4-bit weights) with paired statistics.

Sources: results/sweep_runs.csv (sparsity 0, 8/4-bit, plus FP32) and results/score_seeds.csv (score 'mse').
Both use the same training code, so rows for the same (seed, arch, variant) should match; the overlap check
prints the largest discrepancy. Paired difference = variant AUC minus the FP32 AUC of the SAME seed.

    python -m src.seed_pool
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import ROOT, anomaly_arrays, load_config, load_processed
from .roc_auc import auc


def build_table(runs, ss):
    parts = []
    if runs is not None:
        a = runs[(runs.sparsity == 0) & runs.bits.isin([8, 4])]
        parts.append(pd.DataFrame({"seed": a.seed, "arch": a.arch,
                                   "variant": "q" + a.bits.astype(int).astype(str) + "b",
                                   "auc": a.auc_pooled, "fp32": a.auc_pooled_fp32}))
        f = runs.drop_duplicates(["arch", "seed"])
        parts.append(pd.DataFrame({"seed": f.seed, "arch": f.arch, "variant": "fp32",
                                   "auc": f.auc_pooled_fp32, "fp32": f.auc_pooled_fp32}))
    if ss is not None:
        m = ss[ss.score == "mse"]
        base = m[m.variant == "fp32"][["seed", "arch", "auc_pooled"]].rename(columns={"auc_pooled": "fp32"})
        q = m.merge(base, on=["seed", "arch"])
        parts.append(pd.DataFrame({"seed": q.seed, "arch": q.arch, "variant": q.variant,
                                   "auc": q.auc_pooled, "fp32": q.fp32}))
    allr = pd.concat(parts, ignore_index=True)
    g = allr.groupby(["seed", "arch", "variant"]).auc
    spread = float((g.max() - g.min()).max())
    return allr.drop_duplicates(["seed", "arch", "variant"]), spread


def summarize(t, trivial):
    from scipy import stats

    rows = []
    for (arch, variant), g in t.groupby(["arch", "variant"], sort=False):
        n = len(g)
        d = g.auc - g.fp32
        sem = d.std() / np.sqrt(n) if n > 1 else np.nan
        half = stats.t.ppf(0.975, n - 1) * sem if n > 1 else np.nan
        rows.append({"arch": arch, "variant": variant, "n_seeds": n,
                     "auc_mean": g.auc.mean(), "auc_sd": g.auc.std(), "fp32_mean": g.fp32.mean(),
                     "paired_diff": d.mean(), "diff_ci_lo": d.mean() - half, "diff_ci_hi": d.mean() + half,
                     "seeds_better_than_fp32": int((d > 0).sum()),
                     "minus_trivial": g.auc.mean() - trivial,
                     "seeds_above_trivial": int((g.auc > trivial).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    data, _ = load_processed(cfg)
    anoms = anomaly_arrays(data)
    neg = (data["X_test_qcd"] ** 2).mean(axis=1)
    trivial = auc(neg, np.concatenate([(v ** 2).mean(axis=1) for v in anoms.values()]))

    def read(name):
        p = ROOT / "results" / name
        return pd.read_csv(p) if p.exists() else None

    t, spread = build_table(read("sweep_runs.csv"), read("score_seeds.csv"))
    s = summarize(t, trivial)
    s.to_csv(ROOT / "results" / "seed_pool.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Trivial detector pooled AUC: {trivial:.3f}")
    print("Overlap check: largest disagreement between the two sources for the same "
          f"(seed, arch, variant) = {spread:.4f}")
    print(f"Seeds per row: {sorted(s.n_seeds.unique())}\n")
    print(s.round(3).to_string(index=False))
    print("\npaired_diff = variant minus FP32 of the same seed; CI is a 95% t-interval over seeds.")


if __name__ == "__main__":
    main()
