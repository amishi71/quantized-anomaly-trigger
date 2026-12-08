# Quantized, pruned autoencoder anomaly trigger (QKeras + hls4ml)

A small research prototype: how far can a tiny autoencoder jet-anomaly detector be compressed
(QKeras quantization-aware training, magnitude pruning) before it stops working, and does the
compressed model survive conversion with hls4ml? **No FPGA synthesis was run**: hls4ml is used
for conversion and C-simulation only, and resource numbers are analytic proxies.

**Short version: this is a mixed-to-negative result, reported as such.** Seed statistics are over 15 training
seeds (42 to 56) unless stated.

1. **The detector is weak.** Scoring jets by autoencoder reconstruction error on 16 jet-substructure features gives
   an FP32 pooled AUC of 0.671 ± 0.030 (`16-8-4-3-4-8-16`), 0.645 ± 0.009 (`16-4-4-4-16`) and 0.665 ± 0.001
   (`16-3-16`), mean ± sd over seeds, against a target of 0.80. A trivial score, the mean of x² of the standardized
   input (what an all-zero reconstruction would give), reaches 0.695. Of the 19 swept configurations that did not
   collapse, none beats it pooled. They beat it on W jets in 17 of 19, on Z jets in 7 of 19, and on top jets in none.
2. **At a trigger-like false-positive rate the models do better than the trivial score, but not by much in
   absolute terms.** Mean TPR at 1% false positives (10 fresh seeds, FP32): 0.053, 0.031 and 0.022 for the three
   architectures against 0.013 for the trivial score; at 0.1% false positives all are at or below 0.005.
3. **Compression is possible within noise.** 8-bit weights give no detectable change against FP32 (all three paired
   95% intervals contain 0). 4-bit weights are higher on average (+0.016 to +0.039), but only one of the three
   intervals excludes 0. Several configurations with far fewer weights tie the baseline, for example `16-3-16` with
   4-bit weights and no pruning: about 64 non-zero parameters and 255 weight bits (about 48 times fewer than the
   12,384 bits of the 387-parameter FP32 baseline), pooled AUC 0.683 ± 0.042. Since the baseline itself only ties
   the trivial score, "matches the baseline" is a weak statement.
4. **Compression adds instability.** The seed-to-seed sd of pooled AUC is 0.04 to 0.07 for 4-bit models and
   0.001 to 0.030 for FP32. At 75% sparsity, 8 of 9 configurations collapsed (output almost nothing) in at least one
   seed; none did at lower sparsity.
5. **Alternative anomaly scores did not help.** Hypotheses formed on one seed and tested on 10 fresh seeds:
   per-feature-normalized error did not help the largest model and hurt the two smaller ones (about −0.03).
6. **hls4ml conversion agrees with Keras** after two fixes described below: AUCs that differ by at most 0.0003
   for all 27 configurations, and 20 of 27 within one output LSB for 99% of outputs.
7. **Not assessed:** latency (needs synthesis), LUT/DSP counts, and anything on real hardware.

Everything below states where each number comes from. Numbers marked *(seed 42)* come from single saved models;
sweep numbers are means over seeds 42 to 56; the trigger-regime and score-hypothesis numbers use seeds 47 to 56.

## 1. Task and data

- Dataset: OpenML `hls4ml_lhc_jets_hlf` (id 42468; the hls4ml jet-substructure benchmark, Zenodo DOI
  10.5281/zenodo.3602260): 830,000 jets, 16 high-level features, 5 classes (g, q, W, Z, top).
- **Normal = QCD (g + q)**, 328,191 jets, split 70/15/15 into train / validation / test
  (229,733 / 49,228 / 49,230). **W, Z and top (about 167k each) are evaluation-only.**
- Preprocessing is fitted on QCD train only: clip at the 0.1 and 99.9 percentiles, log1p on
  `mass_mmdt` and `multiplicity`, standardize.
- Anomaly score: per-jet mean squared reconstruction error. Pooled AUC = QCD test vs W+Z+top pooled.
- The data split is fixed (seed 42). The seeds (42 to 56) vary initialization and training only,
  so the spread reported here does not include data-split variance.

## 2. Models and compression

| name              | widths                  | params |
| ----------------- | ----------------------- | ------ |
| `16-8-4-3-4-8-16` | baseline, 3-unit latent | 387    |
| `16-4-4-4-16`     |                         | 188    |
| `16-3-16`         |                         | 115    |

- The latent layer is linear (no ReLU). With a ReLU latent, a 2-unit bottleneck lost units and
  the loss froze (see section 6). The two 2-unit-latent models trained early on are reported in
  `results/fp32_baseline_all.csv` and are near chance (pooled AUC 0.579 and 0.591).
- **Architectures were chosen after looking at anomaly-class AUC on the test set.** The validation
  set contains only QCD jets, so there was no clean selection set. Treat the architecture choice as
  tuned on test.
- **Quantization (QKeras, quantization-aware fine-tuning, 20 epochs from the FP32 weights):** weights and
  biases at 8, 6 or 4 bits (`quantized_bits(b, 1, alpha=1)`); activations and the latent fixed at
  8 bits with wide integer ranges (ReLU range up to 16, latent ±8); inputs 8 bits, outputs 10 bits.
  The sweep variable "bits" means **weight bits only**.
- **Pruning:** magnitude (unstructured) pruning of kernels with a polynomial schedule to 0, 50 and 75%
  sparsity, with the quantizers kept in the loop, 30 epochs, starting from the quantized model.
  Biases are not pruned. Non-zero counts are taken after quantization, so rounding to zero counts.
- **Resource proxy (mode C):** non-zero multipliers, total weight bits (non-zero parameters × bits)
  and BOPs (Baskin et al.-style formula, see `src/estimate_resources.py`). These are not LUT or DSP counts.

## 3. Results

### 3.1 Baselines

FP32 pooled AUC, mean ± sd over 15 seeds (`results/seed_pool.csv`): `16-8-4-3-4-8-16` 0.671 ± 0.030,
`16-4-4-4-16` 0.645 ± 0.009, `16-3-16` 0.665 ± 0.001. The first five seeds alone had given 0.687 ± 0.018 for the
largest model; seed 42 (0.707, used in the early single-seed tables and in `results/fp32_baseline_all.csv`) was a high
draw, so those single-seed numbers overstate it. Per-class values are in section 2 of the notebook.

Trivial detector, score = mean(x²): **W 0.614, Z 0.648, top 0.822, pooled 0.695.**
Reading it per class: across the 19 non-collapsed configurations the mean AUC is above the trivial score on W in 17,
on Z in 7 and on top jets in none. The Govorkova et al. paper (references) also notes that the best reconstruction
does not necessarily give the best anomaly detection, which is consistent with what is seen here.

### 3.2 Compression sweep (27 configs × 15 seeds)

Full table: `results/compression_table.csv` (also printed by `python -m src.aggregate`). Terms:
- **collapsed**: r² of the reconstruction below 0.2, or more than 50% of outputs exactly zero. The model outputs
  (almost) nothing and scores about the trivial AUC. 8 of 27 configs collapsed in at least one seed, all of them at
  75% sparsity (8 of the 9 configs at that sparsity).
- **degraded**: not collapsed, but r² below 0.9× the FP32 model's r². 14 configs had at least one degraded seed;
  5 are full quality.
- These thresholds were chosen **after** seeing results. The split of one flag into collapsed and degraded was
  proposed before the larger runs; the numeric thresholds were not pre-registered. The aggregation prints every
  config, so nothing is hidden by the definition.

Pareto front over non-collapsed configurations (weight bits vs pooled AUC, mean ± sd over 15 seeds):

| config                    | weight bits | non-zero params | r²   | pooled AUC    | vs trivial | degraded seeds |
| ------------------------- | ----------- | --------------- | ---- | ------------- | ---------- | -------------- |
| `16-3-16`, 4b, 75% sparse | 90.9        | 22.7            | 0.58 | 0.642 ± 0.046 | −0.052     | 100%           |
| `16-3-16`, 4b, 50%        | 167.7       | 41.9            | 0.77 | 0.672 ± 0.028 | −0.022     | 67%            |
| `16-3-16`, 4b, 0%         | 255.5       | 63.9            | 0.82 | 0.683 ± 0.042 | −0.012     | 0%             |
| `16-4-4-4-16`, 4b, 0%     | 513.9       | 128.5           | 0.77 | 0.684 ± 0.058 | −0.011     | 93%            |
| `16-4-4-4-16`, 6b, 50%    | 633.2       | 105.5           | 0.87 | 0.691 ± 0.054 | −0.003     | 20%            |

Only the third row has no degraded seed, so the full-quality front has 1 point (target: at least 3).
**Caveats that matter:**
- No non-collapsed config beats the trivial detector on pooled AUC (0 of 19). The best, 0.691, is 0.003 below it.
- Best-of-27 selection on test-set means overstates the winners. The seed sd is 0.03 to 0.06 for most quantized
  configs, so with 15 seeds the standard error is about 0.008 to 0.015 and neighbouring configs are not separated.
- "Drop vs FP32" is measured against each architecture's own FP32 model, and those are weak. 10 non-collapsed
  configs with at least 60% fewer non-zero parameters have a mean pooled drop below 0.02 (all 10 also with a
  2-standard-error margin), which is a weak statement for the same reason.
- Weight bits for the FP32 baseline are 387 × 32 = 12,384. The two best configs above use about 48 and 20 times fewer.
- Reconstruction quality and AUC are only weakly related: the correlation between mean r² and mean pooled AUC is about
  0.23 across the 19 non-collapsed configs (0.34 including collapsed ones), and the 11 non-collapsed configs with
  r² of at least 0.8 span pooled AUC 0.657 to 0.691.

### 3.3 Effect of quantization, paired by seed (unpruned models, 15 seeds)

Paired difference = quantized AUC minus the FP32 AUC of the same seed, with a 95% t-interval over seeds. Seeds 42 to
46 come from the sweep and 47 to 56 from `src/score_seeds.py`; `python -m src.seed_pool` prints the overlap check.

| arch              | FP32          | 8-bit         | paired Δ 8-bit          | 4-bit         | paired Δ 4-bit              |
| ----------------- | ------------- | ------------- | ----------------------- | ------------- | --------------------------- |
| `16-8-4-3-4-8-16` | 0.671 ± 0.030 | 0.661 ± 0.053 | −0.010 [−0.035, +0.014] | 0.687 ± 0.072 | +0.016 [−0.034, +0.067]     |
| `16-4-4-4-16`     | 0.645 ± 0.009 | 0.657 ± 0.026 | +0.012 [−0.001, +0.026] | 0.684 ± 0.058 | **+0.039 [+0.008, +0.071]** |
| `16-3-16`         | 0.665 ± 0.001 | 0.664 ± 0.004 | −0.001 [−0.004, +0.002] | 0.683 ± 0.042 | +0.018 [−0.005, +0.041]     |

An early 5-seed run suggested the largest model loses 0.04 to 0.07 AUC when quantized. That did not reproduce:
the FP32 baseline on those five seeds happened to be high. Only one of these six intervals excludes 0, and it is one
of six comparisons without a multiplicity correction, so no 4-bit gain is claimed.

### 3.4 Alternative scores and the trigger regime

`src/score_study.py` scored the saved seed-42 models four ways (declared in advance): `mse` (used throughout),
`mse_std` (each feature's squared error divided by its typical error on QCD validation jets), `latent` (Mahalanobis
distance of the latent code) and the trivial score. On seed 42 `mse_std` looked better for the largest model
(0.725 vs 0.707). Hypotheses were then fixed and tested on 10 fresh seeds (`src/score_seeds.py`; rule: more than
2 standard errors and at least 80% of seeds):

| hypothesis                                             | result                                                      |
| ------------------------------------------------------ | ----------------------------------------------------------- |
| `mse_std` > `mse` on `16-8-4-3-4-8-16`                 | **not confirmed** (−0.009 ± 0.007, better in 4 of 10 seeds) |
| `mse_std` beats the trivial score on that model (FP32) | **not confirmed** (−0.041 vs trivial, 1 of 10 seeds)        |
| `mse_std` < `mse` on `16-3-16` and `16-4-4-4-16`       | **confirmed** (−0.029 and −0.027, 0 of 10 seeds better)     |

So the seed-42 gain was seed luck, and `mse` stays the default score. The dev/holdout split of the anomaly jets used in
the study agrees to within 0.003 everywhere: test-sample noise is negligible, and that split cannot protect against
picking a lucky trained model. Fresh seeds can.

Trigger-regime view, FP32 models with `mse`, mean TPR over seeds 47 to 56:

|                   | 1% false positives | 0.1% false positives |
| ----------------- | ------------------ | -------------------- |
| `16-3-16`         | 0.053              | 0.0042               |
| `16-8-4-3-4-8-16` | 0.031              | 0.0024               |
| `16-4-4-4-16`     | 0.022              | 0.0021               |
| trivial score     | 0.013              | 0.002                |

The models are 2 to 4 times better than the trivial score at 1% false positives, which pooled AUC hides, but the
absolute efficiency is at most about 5%, and at 0.1% false positives all detectors are at or below 0.5%.

### 3.5 hls4ml conversion (C-simulation only)

Keras vs hls4ml 1.3.0 (Vitis backend, `io_parallel`, latency strategy), 27 saved *(seed 42)* models,
10,000 QCD jets plus 5,000 per anomaly class:
- AUC differences between Keras and hls4ml are at most 0.0003 in all 27 configs.
- 20 of 27 configs have at least 99% of outputs within one output LSB (1/32). The 7 that fall just short
  (98.5% to 99.0%) are 6 unpruned models and one 50%-pruned model; for these the max difference is at most 0.28 and the
  99th percentile is 0.0625. The cause was not isolated (rounding-tie differences are the likely one).
- Two fixes were needed (`src/convert.py`): (1) hls4ml's default accumulator `ap_fixed<16,6>` wraps around at
  ±32, which gave differences of up to 8.6 and AUC mismatches of up to 0.14; the accumulators are now
  `fixed<32,16>`. (2) hls4ml drops the linear quantizer layers (`q_latent`, `q_output`), so their saturation
  and rounding never reached the hardware model; the preceding dense layer's result type is set to the
  quantizer's type instead. Before the fixes, only 3 of 27 agreed.
- On recent macOS (Apple clang with libc++), the generated C++ does not compile without patching the installed
  hls4ml headers; see `scripts/patch_hls4ml_macos.py`.

### 3.6 Resources and latency

Mode C proxies *(seed 42)*, e.g. `16-8-4-3-4-8-16` 8-bit unpruned: 333 multipliers, 2,992 weight bits, 27,701
BOPs; `16-3-16` 4-bit 75%: 23 multipliers, 92 weight bits, 1,075 BOPs. See `results/resource_estimates_C.csv`.
**Latency was not assessed**: the proxy only gives layer depth (2, 4 or 6). A cycle count needs
HLS synthesis (mode A, not run: no Vitis/Vivado) or a predictor (mode B via rule4ml; that code is
untested and its API call is unverified).

## 4. Status against the original targets

| target                              | status                                                                                                                                                                                         |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| FP32 baseline AUC ≥ 0.80            | **Not met** (0.671 ± 0.030, 0.645 ± 0.009, 0.665 ± 0.001 over 15 seeds). Trivial score: 0.695                                                                                                  |
| Quantized AUC drop < 2%             | Evaluated paired by seed. 8-bit: change indistinguishable from 0. 10 non-collapsed configs with ≥60% fewer params have a mean pooled drop below 0.02 (against their own, weak, FP32 baselines) |
| ≥ 60% fewer non-zero params         | Met by many configs (up to 98% fewer weight bits)                                                                                                                                              |
| hls4ml conversion agrees with Keras | Met for all 27 configs by AUC; 20 of 27 within 1 LSB for 99% of outputs                                                                                                                        |
| Latency < 100 cycles                | **Not assessed**                                                                                                                                                                               |
| LUT / DSP numbers                   | **Not produced** (proxy only)                                                                                                                                                                  |
| Pareto plot with ≥ 3 points         | 5 non-collapsed points, 1 counting full-quality configs only                                                                                                                                   |
| Tests pass, no Vivado needed        | Last full run: 17 passed. `tests/test_scores.py` (2) passed when added; `test_score_seeds.py` and `test_seed_pool.py` were added after that and have not been confirmed. Run `pytest`          |

## 5. Open questions and known problems

- **4-bit weights score higher than FP32 on average** (+0.016 to +0.039 paired) but only one interval excludes 0, and
  the reason is unknown. One untested idea: quantization noise makes off-manifold anomalies reconstruct slightly
  worse, which helps separation.
- **Compression adds variance.** A single 4-bit training run can land anywhere from about 0.6 to 0.8 pooled AUC, so
  single-run results for compressed models should not be trusted.
- **Reconstruction quality and detection are only weakly related** (correlation about 0.2 to 0.3). Alternative scores
  did not fix that (section 3.4).
- **75% sparsity** frequently collapses or degrades the model; uniform per-layer sparsity on very small networks is
  probably too aggressive, not tested.
- **Selection effects.** Architectures were chosen after looking at anomaly-class AUC on the test set (section 2), and
  the Pareto table picks from 27 configs by test-set means. Fresh seeds were used for the score hypotheses but not for
  the sweep's headline table.
- **Fixed data split** (section 1) and **post-hoc collapse thresholds** (section 3.2).
- **Seed 42 snapshots** (hls4ml agreement, resource proxies, range and collapse checks) are single models.
- **Untested or unverified code:** mode A (synthesis) and mode B (rule4ml) of the resource estimator, and the BOPs
  formula against its source.

## 6. What changed along the way

The first sweep (kept in `results/v1/`, config `configs/default_v1.yaml`) used activation and latent ranges that were
too narrow, so 15 to 32% of latent values saturated in the larger models. Together with unpruned-model AUC losses and
hls4ml mismatches, this led to: decoupling activation bits (fixed at 8) from weight bits, wider ranges, wide hls4ml
accumulators and latent/output precision fixes, and collapse diagnostics. A ReLU latent in the 2-unit models caused a
frozen loss and was replaced by a linear latent. The first pruning results (75%-pruned models scoring exactly
the trivial AUC) were an artifact of constant-zero outputs; this is why r² and the trivial detector are tracked.

The first headline numbers came from 5 seeds. Extending the sweep to 15 seeds changed them: the FP32 baseline of the
largest model went from 0.687 to 0.671, configs collapsed in at least one seed from 5 to 8, full-quality configs from
6 to 5, non-collapsed configs vs the trivial score from 0 of 22 to 0 of 19, the r²-AUC correlation from about 0.5 to
0.23, and the "unexplained quantization loss" disappeared. The score hypotheses were tested on seeds not used to form
them. Conclusions in this README rest on the 15-seed numbers.

## 7. Reproduce

Tested on macOS (Apple silicon), Python 3.11.18, TensorFlow 2.13.1 (`tensorflow-macos`), QKeras 0.9.0,
tensorflow-model-optimization 0.8.1, hls4ml 1.3.0, scikit-learn 1.5.2, scipy 1.13.1, numpy 1.24.3,
`quantizers<2` (1.2.2). TensorFlow 2.13 needs Python 3.10 or 3.11. Newer scipy/scikit-learn wheels failed to load on the
test machine, and `quantizers` 2.x breaks the hls4ml import.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # or environment.yml with conda
python scripts/smoke_test.py             # every line should say "ok"
python scripts/patch_hls4ml_macos.py     # macOS only; edits installed hls4ml headers, run once

python -m src.prepare_dataset            # downloads from OpenML, writes data/processed/
python -m src.train                      # FP32 baselines (results/fp32_baseline.csv)
python -m src.quantize                   # QKeras models (models/qkeras, results/quantization_table.csv)
python -m src.prune                      # pruned models (models/pruned, results/pruning_table.csv)
python -m src.collapse_check             # r2 / zero-output / trivial-detector check (seed-42 models)
python -m src.convert --grid             # Keras vs hls4ml agreement (results/hls_agreement.csv)
python -m src.estimate_resources --mode C --grid
python -m src.latency_report             # reports that latency was not assessed in mode C
python -m src.sweep --seeds 15           # about 30 minutes per 5 seeds; resumable (--seeds 5 for a first pass)
python -m src.aggregate                  # results/compression_table.csv, results/pareto.png
python -m src.score_study                # alternative scores + trigger regime (seed-42 models)
python -m src.score_seeds --seeds 10     # fresh-seed test of the score hypotheses (seeds 47 to 56)
python -m src.seed_pool                  # pooled 15-seed paired statistics (results/seed_pool.csv)
# then open results.ipynb (see the Notebook section below)
pytest
```

**Notebook.** `results.ipynb` only reads the CSVs and plots, so it does not need TensorFlow. The pinned TensorFlow 2.13
stack forces `typing_extensions<4.6`, which stops the Jupyter kernel from starting in the same environment
(`ImportError: cannot import name 'TypeAliasType'`). Use a separate small environment:

```bash
python3.11 -m venv ~/qat-notebook-env
~/qat-notebook-env/bin/pip install -r requirements-notebook.txt
# VS Code: Select Kernel > Python Environments > Enter interpreter path > ~/qat-notebook-env/bin/python
```

Long jobs: run them as `caffeinate -i python -u -m src.<name>` so the Mac does not sleep and output is not
buffered (if you pipe through `grep`, use `grep --line-buffered`, otherwise nothing shows until the end).

Other tools: `src/seed_check.py` (seed spread and a no-quantization control), `src/range_check.py`
(how often values hit quantizer ranges), `src/trace_compare.py` (layer-by-layer Keras vs hls4ml).

Layout: `configs/default.yaml`, `src/` (pipeline), `tests/`, `scripts/`, `results/` (CSVs and plots; `results/v1/` is
the superseded first sweep), `models/` (gitignored), `data/` (gitignored).

## References

Checked against arXiv, the publisher pages or OpenML on 16 November 2026.

- J. Duarte et al., "Fast inference of deep neural networks in FPGAs for particle physics", JINST 13, P07027 (2018),
  arXiv:1804.06913. (hls4ml.)
- C. N. Coelho Jr. et al., "Automatic heterogeneous quantization of deep neural networks for low-latency inference on
  the edge for particle detectors", Nature Machine Intelligence 3, 675 (2021), arXiv:2006.10159. (QKeras / AutoQKeras.)
- E. Govorkova et al., "Autoencoders on field-programmable gate arrays for real-time, unsupervised new physics
  detection at 40 MHz at the Large Hadron Collider", Nature Machine Intelligence 4, 154 (2022), arXiv:2108.03986.
  (Closest prior work; it reports anomaly detection in about 80 ns on a Xilinx VU9P.)
- B. Hawks et al., "Ps and Qs: Quantization-aware pruning for efficient low latency neural network inference",
  Frontiers in Artificial Intelligence 4:676564 (2021), arXiv:2102.11289.
- Dataset: OpenML `hls4ml_lhc_jets_hlf` (id 42468), HLS4ML LHC Jet dataset, Zenodo DOI 10.5281/zenodo.3602260.
- BOPs (bit operations): Baskin et al., UNIQ. Not re-checked here; verify before citing.