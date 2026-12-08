import numpy as np
import pandas as pd

from src.seed_pool import build_table, summarize


def test_pooling_pairs_by_seed_and_flags_overlap():
    rng = np.random.default_rng(0)
    runs, ss = [], []
    for seed in range(42, 47):
        fp = 0.66 + rng.normal(0, 0.01)
        runs.append({"seed": seed, "arch": "A", "bits": 4, "sparsity": 0.0, "auc_pooled": fp + 0.05, "auc_pooled_fp32": fp})
        runs.append({"seed": seed, "arch": "A", "bits": 8, "sparsity": 0.0, "auc_pooled": fp, "auc_pooled_fp32": fp})
        runs.append({"seed": seed, "arch": "A", "bits": 4, "sparsity": 0.5, "auc_pooled": 0.1, "auc_pooled_fp32": fp})
    for seed in range(47, 52):
        fp = 0.66 + rng.normal(0, 0.01)
        for v, off in (("fp32", 0.0), ("q4b", 0.05), ("q8b", 0.0)):
            ss.append({"seed": seed, "arch": "A", "variant": v, "score": "mse", "auc_pooled": fp + off})
            ss.append({"seed": seed, "arch": "A", "variant": v, "score": "mse_std", "auc_pooled": 0.0})
    t, spread = build_table(pd.DataFrame(runs), pd.DataFrame(ss))
    assert spread < 1e-9 and t.seed.nunique() == 10 and (t.auc < 0.5).sum() == 0  # pruned rows excluded
    s = summarize(t, trivial=0.695).set_index("variant")
    assert abs(s.loc["q4b", "paired_diff"] - 0.05) < 1e-9 and s.loc["q4b", "seeds_better_than_fp32"] == 10
    assert abs(s.loc["q8b", "paired_diff"]) < 1e-9 and s.loc["fp32", "n_seeds"] == 10
