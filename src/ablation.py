"""Why can 4-bit weights sometimes beat FP32? A component ablation on fresh seeds.

Every variant starts from the SAME trained FP32 weights and gets the same fine-tuning (quant.finetune_epochs):
  fp32_ft   nothing quantized (control: the extra training alone)
  w4        only weights and biases quantized to 4 bits; activations, latent, input and output stay float
  a8        only activations, latent, input and output quantized (8-bit); weights stay float
  w4a8      both (this is the model used in the sweep)
Each is compared with the FP32 model of the same seed (paired). How to read it:
  w4 reproduces the gain  -> weight quantization is the active ingredient
  a8 reproduces the gain  -> range / precision limits on activations are
  only w4a8 gains         -> an interaction
  fp32_ft gains           -> it was the extra training (earlier controls say no)
A component counts as having an effect only if its paired 95% interval excludes 0.

    python -m src.ablation --seeds 10 --offset 30        # seeds 72 to 81 (never used before)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .autoencoder import build_ae, latent_index, parse_arch
from .common import ROOT, evaluate_model, load_config, load_processed, reconstruct, set_seeds
from .paired import paired_summary, verdict
from .train import fit_autoencoder

OUT = ROOT / "results" / "ablation.csv"


def build_variant(widths, bits, q, quant_weights: bool, quant_acts: bool):
    import tensorflow as tf
    from qkeras import QActivation, QDense, quantized_bits, quantized_relu

    lat = latent_index(widths)
    a_bits = q.get("act_bits") or bits

    def dense(units, name):
        if quant_weights:
            return QDense(units, kernel_quantizer=quantized_bits(bits, q["w_int"], alpha=1),
                          bias_quantizer=quantized_bits(bits, q["w_int"], alpha=1),
                          kernel_initializer="lecun_uniform", name=name)
        return tf.keras.layers.Dense(units, kernel_initializer="lecun_uniform", name=name)

    inp = tf.keras.layers.Input(shape=(widths[0],), name="inp")
    x = inp
    if quant_acts:
        x = QActivation(quantized_bits(q["input_bits"], q["input_int"], alpha=1), name="q_input")(x)
    for i, w in enumerate(widths[1:-1]):
        x = dense(w, f"fc{i + 1}")(x)
        if i == lat:  # linear latent
            if quant_acts:
                x = QActivation(quantized_bits(a_bits, q["latent_int"], alpha=1), name="q_latent")(x)
        elif quant_acts:
            x = QActivation(quantized_relu(a_bits, q["act_int"]), name=f"relu{i + 1}")(x)
        else:
            x = tf.keras.layers.Activation("relu", name=f"relu{i + 1}")(x)
    x = dense(widths[-1], "output")(x)
    if quant_acts:
        x = QActivation(quantized_bits(q["out_bits"], q["out_int"], alpha=1), name="q_output")(x)
    return tf.keras.Model(inp, x)


def copy_weights(src, dst) -> None:
    s = [l for l in src.layers if l.get_weights()]
    d = [l for l in dst.layers if l.get_weights()]
    assert len(s) == len(d), "weight-layer mismatch"
    for a, b in zip(s, d):
        b.set_weights(a.get_weights())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--archs", nargs="*", default=None)
    ap.add_argument("--bits", type=int, default=4, help="weight bit-width to ablate")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--offset", type=int, default=30, help="first seed = config seed + offset")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc, qc, fprs = cfg["train"], cfg["quant"], cfg["eval"]["fprs"]
    a_bits = qc.get("act_bits") or args.bits

    if not args.summary_only:
        import tensorflow as tf

        data, _ = load_processed(cfg)
        X = data["X_test_qcd"]
        mse0 = float(np.mean(X ** 2))

        def row(seed, arch, variant, model):
            m, _, _ = evaluate_model(model, data, fprs)
            keep = {k: v for k, v in m.items() if k.startswith("auc_") or (k.startswith("tpr_") and k.endswith("_pooled"))}
            r2 = 1 - float(np.mean((X - reconstruct(model, X)) ** 2)) / mse0
            return {"seed": seed, "arch": arch, "variant": variant, **keep, "r2": r2}

        archs = args.archs or cfg["archs"]
        seeds = [cfg["seed"] + args.offset + i for i in range(args.seeds)]
        done = set()
        if OUT.exists():
            prev = pd.read_csv(OUT)
            done = set(zip(prev["arch"], prev["seed"]))
        todo = [(s, a) for s in seeds for a in archs if (a, s) not in done]
        print(f"{len(todo)} (seed, arch) groups to run; seeds {seeds[0]} to {seeds[-1]}; weight bits {args.bits}")
        t0 = time.time()
        for n, (seed, arch) in enumerate(todo, 1):
            widths = parse_arch(arch)
            set_seeds(seed)
            fp = build_ae(widths)
            fit_autoencoder(fp, data, tc["epochs"], tc["batch_size"], tc["lr"], tc["patience"], verbose=0)
            rows = [row(seed, arch, "fp32", fp)]
            specs = [("fp32_ft", None), (f"w{args.bits}", (True, False)), (f"a{a_bits}", (False, True)),
                     (f"w{args.bits}a{a_bits}", (True, True))]
            for name, flags in specs:
                set_seeds(seed)
                if flags is None:
                    mdl = build_ae(widths)
                else:
                    mdl = build_variant(widths, args.bits, qc, *flags)
                copy_weights(fp, mdl)
                fit_autoencoder(mdl, data, qc["finetune_epochs"], tc["batch_size"], qc["lr"], qc["patience"], verbose=0)
                rows.append(row(seed, arch, name, mdl))
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            tf.keras.backend.clear_session()
            eta = (time.time() - t0) / n * (len(todo) - n)
            print(f"[{n}/{len(todo)}] seed {seed} {arch} done (ETA {eta / 60:.0f} min)")

    df = pd.read_csv(OUT)
    s = paired_summary(df, base="fp32", by=("arch",))
    s["reading"] = s.apply(verdict, axis=1)
    r2 = df.groupby(["arch", "variant"]).r2.mean().rename("mean_r2").reset_index()
    s = s.merge(r2, on=["arch", "variant"])
    s.to_csv(ROOT / "results" / "ablation_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nPooled AUC (mse score), paired against the FP32 model of the same seed:")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
