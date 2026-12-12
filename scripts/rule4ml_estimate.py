"""Architecture-level FPGA resource / latency PREDICTIONS with rule4ml (regression models trained on hls4ml syntheses).

Run it in its OWN environment (rule4ml brings its own dependencies; do not install it next to the pinned TensorFlow 2.13):
    python3.11 -m venv ~/qat-rule4ml-env
    ~/qat-rule4ml-env/bin/pip install rule4ml tensorflow
    ~/qat-rule4ml-env/bin/python scripts/rule4ml_estimate.py

Written from rule4ml's documented example (MultiModelWrapper.load_default_models(), .predict(keras_model)); not run by the
author, so the printout shows the real column names instead of assuming them. Limits to state when quoting results:
  * these are PREDICTIONS, not measurements or synthesis results;
  * the predictor sees layer sizes and a few synthesis settings (board, strategy, reuse factor, precision). It does NOT see
    pruning (zero weights) or per-layer QKeras bit-widths, so it cannot tell our compressed variants apart;
  * rule4ml is GPL-3.0 licensed: use it as a separate tool, do not bundle its code.
"""
from pathlib import Path

import pandas as pd

ARCHS = ["16-8-4-3-4-8-16", "16-4-4-4-16", "16-3-16"]


def build(arch: str):
    import keras
    from keras.layers import Dense, Input

    widths = [int(x) for x in arch.split("-")]
    inp = Input(shape=(widths[0],))
    x = inp
    for w in widths[1:-1]:
        x = Dense(w, activation="relu")(x)
    out = Dense(widths[-1])(x)
    m = keras.Model(inputs=inp, outputs=out, name="ae_" + arch.replace("-", "_"))
    m.build((None, widths[0]))  # rule4ml requires built models
    return m


def main() -> None:
    from rule4ml.models.wrappers import MultiModelWrapper

    est = MultiModelWrapper()
    est.load_default_models()
    frames = []
    for a in ARCHS:
        df = est.predict(build(a))
        df.insert(0, "arch", a)
        frames.append(df)
    allp = pd.concat(frames, ignore_index=True)
    out = Path("rule4ml_predictions_raw.csv")
    allp.to_csv(out, index=False)
    print("columns:", list(allp.columns))
    for c in ("Board", "Strategy", "Precision", "Reuse Factor"):
        if c in allp.columns:
            print(f"{c}: {sorted(allp[c].astype(str).unique())[:12]}")
    sel = allp
    if "Strategy" in allp.columns:
        sel = sel[sel["Strategy"].astype(str).str.lower().str.contains("latency")]
    if "Reuse Factor" in allp.columns:
        sel = sel[pd.to_numeric(sel["Reuse Factor"], errors="coerce") == 1]
    num = [c for c in sel.select_dtypes("number").columns if c != "Reuse Factor"]
    print(f"\nRows for Strategy=Latency, Reuse Factor=1: {len(sel)} (all boards/precisions in the default grid)")
    print(sel.groupby("arch")[num].agg(["min", "median", "max"]).round(1).T.to_string())
    print(f"\nRaw predictions written to {out}. Paste the 'columns:' line and this table back.")


if __name__ == "__main__":
    main()
