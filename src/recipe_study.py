"""Can a different training recipe make a better detector? Denoising autoencoders (Gaussian input noise
while training; clean inputs for validation, early stopping and scoring).

Recipes, declared in advance (sigma in standardized-input units): baseline, noise0.1, noise0.3, noise0.6.
FP32 only, same architecture and schedule, same initialization per seed (paired by seed).
Exploratory hypothesis, formed after the 4-bit results (quantization noise may act as a regularizer):
input noise raises pooled AUC. Reading: a recipe counts as better only if its paired 95% interval
over seeds is above 0. Expectation: it may well not help; the trivial norm score (0.695) is the bar.

    python -m src.recipe_study --seeds 10 --offset 40        # seeds 82 to 91 (never used before)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .autoencoder import build_ae, parse_arch
from .common import ROOT, evaluate_model, load_config, load_processed, reconstruct, set_seeds
from .paired import paired_summary, verdict
from .train import fit_autoencoder

OUT = ROOT / "results" / "recipe_study.csv"
RECIPES = {"baseline": 0.0, "noise0.1": 0.1, "noise0.3": 0.3, "noise0.6": 0.6}


def train_recipe(widths, sigma, data, tc):
    import tensorflow as tf

    ae = build_ae(widths)
    if sigma > 0:
        inp = tf.keras.Input(shape=(widths[0],))
        train_model = tf.keras.Model(inp, ae(tf.keras.layers.GaussianNoise(sigma)(inp)))
    else:
        train_model = ae
    fit_autoencoder(train_model, data, tc["epochs"], tc["batch_size"], tc["lr"], tc["patience"], verbose=0)
    return ae  # shares the trained weights; evaluated on clean inputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--archs", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--offset", type=int, default=40)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc, fprs = cfg["train"], cfg["eval"]["fprs"]

    if not args.summary_only:
        import tensorflow as tf

        data, _ = load_processed(cfg)
        X = data["X_test_qcd"]
        mse0 = float(np.mean(X ** 2))
        archs = args.archs or cfg["archs"]
        seeds = [cfg["seed"] + args.offset + i for i in range(args.seeds)]
        done = set()
        if OUT.exists():
            prev = pd.read_csv(OUT)
            done = set(zip(prev["arch"], prev["seed"]))
        todo = [(s, a) for s in seeds for a in archs if (a, s) not in done]
        print(f"{len(todo)} (seed, arch) groups to run; seeds {seeds[0]} to {seeds[-1]}")
        t0 = time.time()
        for n, (seed, arch) in enumerate(todo, 1):
            widths = parse_arch(arch)
            rows = []
            for name, sigma in RECIPES.items():
                set_seeds(seed)
                ae = train_recipe(widths, sigma, data, tc)
                m, _, _ = evaluate_model(ae, data, fprs)
                keep = {k: v for k, v in m.items() if k.startswith("auc_") or (k.startswith("tpr_") and k.endswith("_pooled"))}
                r2 = 1 - float(np.mean((X - reconstruct(ae, X)) ** 2)) / mse0
                rows.append({"seed": seed, "arch": arch, "variant": name, **keep, "r2": r2})
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            tf.keras.backend.clear_session()
            eta = (time.time() - t0) / n * (len(todo) - n)
            print(f"[{n}/{len(todo)}] seed {seed} {arch} done (ETA {eta / 60:.0f} min)")

    df = pd.read_csv(OUT)
    s = paired_summary(df, base="baseline", by=("arch",))
    s["reading"] = s.apply(verdict, axis=1)
    s.to_csv(ROOT / "results" / "recipe_study_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nPooled AUC (mse score), paired against the baseline recipe of the same seed (trivial score: 0.695):")
    print(s.round(3).to_string(index=False))
    t = df.groupby(["arch", "variant"])[["tpr_fpr0.01_pooled", "tpr_fpr0.001_pooled"]].mean().round(4)
    print("\nMean TPR at 1% and 0.1% false-positive rate (trivial: 0.013 and 0.002):")
    print(t.to_string())


if __name__ == "__main__":
    main()
