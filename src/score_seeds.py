"""Do the alternative scores help ACROSS SEEDS? A confirmation run on fresh seeds.

Hypotheses formed from the single-seed score study (seed 42) and fixed BEFORE this run:
  H1: for 16-8-4-3-4-8-16, mse_std gives a higher pooled AUC than mse
  H2: for 16-3-16 and 16-4-4-4-16, mse_std gives a LOWER pooled AUC than mse
  H3: for 16-8-4-3-4-8-16 (FP32), mse_std beats the trivial detector's pooled AUC on average
Rule: a hypothesis counts as confirmed only if the mean paired difference exceeds 2 standard errors
AND it holds in at least 80% of the seeds.
Seeds start at seed+5 (47, 48, ...), so seed 42, where the hypotheses came from, is not reused.
Each (seed, arch) trains FP32, then 8- and 4-bit QKeras twins (no pruning), and scores every variant with
mse, mse_std and latent (definitions in src/score_study.py). Resumable: finished (seed, arch) groups are skipped.

    python -m src.score_seeds --seeds 10
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .autoencoder import build_ae, latent_index, parse_arch
from .common import ROOT, anomaly_arrays, load_config, load_processed, set_seeds
from .quantize import build_qae, transfer_weights
from .score_study import compute_scores, fit_reference, split_metrics
from .train import fit_autoencoder

OUT = ROOT / "results" / "score_seeds.csv"
SCORES = ("mse", "mse_std", "latent")


def summarize(df: pd.DataFrame, trivial_pooled: float) -> pd.DataFrame:
    """Per (arch, variant): mean pooled AUC per score, paired mse_std - mse difference, win counts."""
    p = df.pivot_table(index=["arch", "variant", "seed"], columns="score", values="auc_pooled").reset_index()
    rows = []
    for (arch, variant), g in p.groupby(["arch", "variant"], sort=False):
        d = g["mse_std"] - g["mse"]
        n = len(g)
        rows.append({"arch": arch, "variant": variant, "n_seeds": n,
                     "auc_mse": g["mse"].mean(), "auc_mse_std": g["mse_std"].mean(), "auc_latent": g["latent"].mean(),
                     "sd_mse": g["mse"].std(), "sd_mse_std": g["mse_std"].std(),
                     "diff_mse_std_minus_mse": d.mean(), "diff_sem": d.std() / np.sqrt(n) if n > 1 else np.nan,
                     "seeds_mse_std_better": int((d > 0).sum()),
                     "mse_std_minus_trivial": g["mse_std"].mean() - trivial_pooled,
                     "seeds_mse_std_beats_trivial": int((g["mse_std"] > trivial_pooled).sum())})
    return pd.DataFrame(rows)


def verdicts(s: pd.DataFrame) -> list:
    """Apply the pre-declared rule to the FP32 rows."""
    out = []
    f = s[s.variant == "fp32"].set_index("arch")

    def conf(sign, r):
        n = r.n_seeds
        better = r.seeds_mse_std_better if sign > 0 else n - r.seeds_mse_std_better
        return sign * r.diff_mse_std_minus_mse > 2 * r.diff_sem and better >= 0.8 * n

    if "16-8-4-3-4-8-16" in f.index:
        r = f.loc["16-8-4-3-4-8-16"]
        out.append(("H1 mse_std > mse on 16-8-4-3-4-8-16", conf(+1, r)))
        beats = (r.mse_std_minus_trivial > 0) and r.seeds_mse_std_beats_trivial >= 0.8 * r.n_seeds
        out.append(("H3 mse_std beats trivial on 16-8-4-3-4-8-16 (FP32)", bool(beats)))
    for a in ("16-3-16", "16-4-4-4-16"):
        if a in f.index:
            out.append((f"H2 mse_std < mse on {a}", conf(-1, f.loc[a])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--archs", nargs="*", default=None)
    ap.add_argument("--bits", nargs="*", type=int, default=[8, 4])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--offset", type=int, default=5, help="first seed = config seed + offset")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc, qc = cfg["train"], cfg["quant"]
    data, _ = load_processed(cfg)
    anoms = anomaly_arrays(data)
    Xq, Xv = data["X_test_qcd"], data["X_val"]

    neg0 = (Xq ** 2).mean(axis=1)
    triv = split_metrics(neg0, {k: (v ** 2).mean(axis=1) for k, v in anoms.items()})
    print(f"Trivial detector: pooled AUC {triv['auc_pooled']:.3f}, TPR@1e-2 {triv['tpr_fpr0.01_pooled']:.3f}, "
          f"TPR@1e-3 {triv['tpr_fpr0.001_pooled']:.3f}")

    if not args.summary_only:
        import tensorflow as tf

        def make_probe(model, latent_name):
            probe = tf.keras.Model(model.input, [model.output, model.get_layer(latent_name).output])
            return lambda X: probe.predict(X, batch_size=8192, verbose=0)

        archs = args.archs or cfg["archs"]
        seeds = [cfg["seed"] + args.offset + i for i in range(args.seeds)]
        done = set()
        if OUT.exists():
            prev = pd.read_csv(OUT)
            done = set(zip(prev["arch"], prev["seed"]))
        todo = [(s, a) for s in seeds for a in archs if (a, s) not in done]
        print(f"{len(todo)} (seed, arch) groups to run; seeds {seeds[0]} to {seeds[-1]}")
        t_start = time.time()
        for n, (seed, arch) in enumerate(todo, 1):
            widths = parse_arch(arch)
            lat = latent_index(widths)
            set_seeds(seed)
            fp = build_ae(widths)
            fit_autoencoder(fp, data, tc["epochs"], tc["batch_size"], tc["lr"], tc["patience"], verbose=0)
            variants = [("fp32", fp, f"fc{lat + 1}")]
            for bits in args.bits:
                set_seeds(seed)
                qm = build_qae(widths, bits, qc)
                transfer_weights(fp, qm, bits, qc["w_int"])
                fit_autoencoder(qm, data, qc["finetune_epochs"], tc["batch_size"], qc["lr"], qc["patience"], verbose=0)
                variants.append((f"q{bits}b", qm, "q_latent"))
            rows = []
            for vname, model, lname in variants:
                run = make_probe(model, lname)
                ref = fit_reference(Xv, *run(Xv))
                negs = compute_scores(Xq, *run(Xq), ref)
                ans = {k: compute_scores(v, *run(v), ref) for k, v in anoms.items()}
                for sc in SCORES:
                    m = split_metrics(negs[sc], {k: ans[k][sc] for k in ans})
                    rows.append({"seed": seed, "arch": arch, "variant": vname, "score": sc, **m})
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            tf.keras.backend.clear_session()
            eta = (time.time() - t_start) / n * (len(todo) - n)
            print(f"[{n}/{len(todo)}] seed {seed} {arch} done (ETA {eta / 60:.0f} min)")

    if not OUT.exists():
        raise SystemExit("no results yet")
    df = pd.read_csv(OUT)
    s = summarize(df, triv["auc_pooled"])
    s.to_csv(ROOT / "results" / "score_seeds_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nPooled AUC, mean over seeds (paired difference = mse_std minus mse):")
    print(s.round(3).to_string(index=False))
    t = df.groupby(["arch", "variant", "score"])[["tpr_fpr0.01_pooled", "tpr_fpr0.001_pooled"]].mean().round(4)
    print("\nMean TPR at 1% and 0.1% false-positive rate "
          f"(trivial: {triv['tpr_fpr0.01_pooled']:.3f} and {triv['tpr_fpr0.001_pooled']:.3f}):")
    print(t.to_string())
    print("\nPre-declared hypotheses (rule: > 2 sem and >= 80% of seeds):")
    for name, ok in verdicts(s):
        print(f"  {'CONFIRMED  ' if ok else 'NOT CONFIRMED'}  {name}")


if __name__ == "__main__":
    main()
