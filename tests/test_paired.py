import numpy as np
import pandas as pd

from src.paired import paired_summary, verdict


def _df():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(12):
        base = 0.66 + rng.normal(0, 0.02)
        for v, off, noise in (("base", 0.0, 0.0), ("up", 0.05, 0.003), ("flat", 0.0, 0.003), ("down", -0.05, 0.003)):
            rows.append({"seed": s, "arch": "A", "variant": v, "auc_pooled": base + off + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def test_pairing_removes_seed_to_seed_baseline_noise():
    s = paired_summary(_df(), base="base").set_index("variant")
    s["reading"] = s.apply(verdict, axis=1)
    assert s.loc["up", "reading"] == "higher than baseline" and s.loc["up", "seeds_higher"] == 12
    assert s.loc["down", "reading"] == "lower than baseline"
    assert s.loc["flat", "reading"] == "no detectable difference"
    assert s.loc["base", "paired_diff"] == 0
    width = s.loc["up", "ci_hi"] - s.loc["up", "ci_lo"]
    assert width < 0.01 and s.loc["up", "sd"] > 2 * width  # pairing removes the seed-to-seed baseline noise
