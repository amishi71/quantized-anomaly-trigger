import numpy as np
import pandas as pd

from src.score_seeds import summarize, verdicts


def _fake(arch, better, n=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        base = 0.66 + rng.normal(0, 0.01)
        for sc, off in (("mse", 0.0), ("mse_std", 0.03 if better else -0.03), ("latent", 0.0)):
            rows.append({"seed": s, "arch": arch, "variant": "fp32", "score": sc,
                         "auc_pooled": base + off + rng.normal(0, 0.002)})
    return pd.DataFrame(rows)


def test_summary_and_verdicts():
    df = pd.concat([_fake("16-8-4-3-4-8-16", True), _fake("16-3-16", False, seed=1)])
    s = summarize(df, trivial_pooled=0.60)
    v = dict(verdicts(s))
    assert v["H1 mse_std > mse on 16-8-4-3-4-8-16"] is True or v["H1 mse_std > mse on 16-8-4-3-4-8-16"]
    assert v["H2 mse_std < mse on 16-3-16"]
    assert v["H3 mse_std beats trivial on 16-8-4-3-4-8-16 (FP32)"]
    s2 = summarize(_fake("16-8-4-3-4-8-16", False), trivial_pooled=0.99)
    v2 = dict(verdicts(s2))
    assert not v2["H1 mse_std > mse on 16-8-4-3-4-8-16"] and not v2["H3 mse_std beats trivial on 16-8-4-3-4-8-16 (FP32)"]
