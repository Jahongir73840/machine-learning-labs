# Lab 8: Quantization and export

Reading: Reddi Ch. 10 §10.3, §10.4, §10.5 (incl. §10.5.5.1 PTQ, §10.5.5.2 QAT), §10.8.

## 1. Goal

Quantize a weight tensor by hand and measure the error at 8, 4 and 2 bits;
apply dynamic and static post-training quantization to the Lab 7 models; export
to ONNX and verify it; combine pruning/distillation with quantization and pick a
variant per deployment tier; commit the individual project's baseline.

## 2. Method

- **Models.** From Lab 7 (`lab07/results/models/`): baseline CNN (962,926
  params, 92.14%), unstructured global 90% pruned, structured 50% filter-pruned,
  distilled student (105,866 params). Fashion-MNIST test set (10k).
- **Manual quantization** (`src/manual_quant.py`). Tensor: `fc1.weight` of the
  baseline (300 × 3136 = 940,800 weights, 98% of the model); repeated on
  `conv2.weight` (64 × 32 × 3 × 3). Symmetric, zero-point 0:
  qmax = 2ᵇ⁻¹ − 1 (127 / 7 / 1), scale = max|W| / qmax, q = clamp(round(W/scale), −qmax, qmax),
  Ŵ = q·scale, MSE = mean((W − Ŵ)²). Per-tensor (one scale) and per-channel
  (one scale per output row/filter). Cross-checked against `torch.quantize_per_tensor`.
- **Backend.** `torch.backends.quantized.engine = "fbgemm"` (Intel x86-64 CPU;
  qnnpack would be for ARM/Apple Silicon). Recorded in
  [`results/quant_backend.json`](results/quant_backend.json).
- **Dynamic PTQ** (`src/ptq.py`). `quantize_dynamic(model, {nn.Linear}, qint8)`:
  int8 weights, activations quantized on the fly per batch. Convolutions stay
  fp32 (dynamic quantization only covers Linear/RNN layers).
- **Static PTQ.** FX graph mode: `prepare_fx` with the default fbgemm qconfig
  (per-channel int8 weights, histogram observers for activations, conv/linear + ReLU fused),
  calibration on **500 random training images**, `convert_fx`. All convs and linears run as int8 kernels
  with fixed activation scales. Calibration study: the same procedure calibrated on
  500 images of one class, on 500 Gaussian-noise images, and on 500 training images
  *without* normalisation.
- **ONNX** (`src/onnx_export.py`). `torch.onnx.export`, opset 17, dynamic batch;
  `onnx.checker`; ONNX Runtime 1.18 `CPUExecutionProvider` with 14 intra-op
  threads. Agreement measured on all 10,000 test images.
- **Latency.** Median of 200 runs (batch 1) / 100 runs (batch 64) after 20 warm-ups, 14 threads.
  Size = bytes of the saved `state_dict`.
- **Project milestone** (`src/project_pipeline.py`, `src/project_baseline.py`), see §3.6.
- Run everything: `python lab08/src/run_all.py` (after Lab 7).

Hardware: 13th Gen Intel Core i7-13650HX, Windows 11, Python 3.11.9, torch 2.3.1+cpu.

## 3. Results

### 3.1 Manual quantization ([`results/manual_quant.csv`](results/manual_quant.csv), [`results/manual_quant.png`](results/manual_quant.png))

| Tensor | Bits | Granularity | Levels used / available | MSE | SQNR | Max abs error | Weights → 0 |
|---|---|---|---|---|---|---|---|
| fc1.weight | 8 | per-tensor | 217 / 255 | 1.05e−6 | 33.5 dB | 1.77e−3 | 5.1% |
| fc1.weight | 8 | per-channel | 255 / 255 | **2.92e−7** | **39.0 dB** | 1.77e−3 | 1.5% |
| fc1.weight | 4 | per-tensor | 14 / 15 | 2.79e−4 | 9.2 dB | 3.21e−2 | 64.7% |
| fc1.weight | 4 | per-channel | 15 / 15 | 9.59e−5 | 13.9 dB | 3.21e−2 | 25.9% |
| fc1.weight | 2 | per-tensor | 3 / 3 | 2.29e−3 | 0.1 dB | 2.25e−1 | 99.9% |
| fc1.weight | 2 | per-channel | 3 / 3 | 2.00e−3 | 0.7 dB | 2.25e−1 | 89.2% |
| conv2.weight | 8 | per-tensor | 139 / 255 | 3.23e−6 | 34.0 dB | 3.13e−3 | 3.2% |
| conv2.weight | 8 | per-channel | 245 / 255 | 6.25e−7 | **41.1 dB** | 3.12e−3 | 1.2% |
| conv2.weight | 4 | per-tensor | 13 / 15 | 1.08e−3 | 8.7 dB | 5.67e−2 | 50.7% |
| conv2.weight | 4 | per-channel | 15 / 15 | 2.06e−4 | 15.9 dB | 5.67e−2 | 22.1% |
| conv2.weight | 2 | per-tensor | 3 / 3 | 8.05e−3 | 0.0 dB | 3.97e−1 | 99.9% |
| conv2.weight | 2 | per-channel | 3 / 3 | 5.91e−3 | 1.3 dB | 3.71e−1 | 91.5% |

SQNR = 10·log₁₀(Var(W) / MSE). The hand-made int8 per-tensor result equals
`torch.quantize_per_tensor` exactly (max difference 0.0).

![manual](results/manual_quant.png)

Each bit removed multiplies the step size by 2. From 8 to 4 bits it grows 18× (127/7),
and the MSE grows ~270× (≈ step², as expected for rounding error ≈ step²/12).
At 4 and 2 bits the weights' bell-shaped distribution is the problem: max|W| is set by
a few outliers, so most weights fall inside the zero bin. At 2 bits per-tensor, 99.9% of the
weights round to 0 and SQNR ≈ 0 dB: the reconstruction is no better than predicting zero.
**Per-channel scaling** helps most at 8 bits (3.6× lower MSE for fc1, 5.2× for
conv2), because rows with small weights get their own small step instead of
the step of the row with the largest outlier. It cannot rescue 2 bits.

### 3.2 Dynamic PTQ and 3.3 static PTQ ([`results/variants.csv`](results/variants.csv))

| Variant | Test acc | Δ vs fp32 | Size | Latency b=1 | Latency b=64 |
|---|---|---|---|---|---|
| baseline fp32 | 0.9214 | — | 3,764 KB | 1.09 ms | 8.48 ms |
| dynamic int8 (Linear only) | **0.9224** | +0.10 pp | 1,000 KB (3.76×) | 1.42 ms (0.77×) | 8.13 ms (1.04×) |
| static int8 (all layers) | 0.9196 | −0.18 pp | **955 KB (3.94×)** | 1.21 ms (0.90×) | **4.23 ms (2.01×)** |

**Calibration study** ([`results/calibration_study.csv`](results/calibration_study.csv)), static PTQ of the baseline:

| Calibration data (500 images) | Input scale learned | Test acc |
|---|---|---|
| random training images (representative) | 0.0223 | 0.9196 |
| one class only (Trouser) | 0.0223 | 0.9204 |
| Gaussian noise N(0, 1) | 0.0606 | 0.9205 |
| training images *without* normalisation ([0, 1] pixels) | 0.0079 | **0.6881** |

**Why the calibration subset must represent real data.** Static quantization
freezes one scale and zero-point per activation tensor from the ranges the
observers see during calibration. At inference every value outside that range is
clipped, and every range much wider than needed wastes the 256 levels. If the
calibration data come from a different distribution than deployment, the ranges are
wrong: here, calibrating on un-normalised pixels (a preprocessing mismatch, a common real bug)
gives an input scale 2.8× too small. Every normalised input above ~1 or below ~0 is clipped
(normalised Fashion-MNIST spans −0.81…2.02), and accuracy drops 23 points. The
other two "bad" sets did surprisingly little harm, and the reason is instructive. A single
class (Trouser) still contains both background (−0.81) and bright pixels (2.02),
so the input range is identical. Noise N(0, 1) gives a ~2.7× *wider* range, which
costs resolution but clips nothing, and 8 bits had resolution to spare. The lesson
is that calibration must cover the deployment *ranges*, including the tails and the exact
preprocessing. Class balance matters less for a model this robust to int8.

### 3.4 ONNX export ([`results/onnx_validation.json`](results/onnx_validation.json))

| Model | ONNX file | Max \|PyTorch − ORT\| (10k images) | < 1e−4 | Argmax agreement | Acc PyTorch / ORT | Latency b=1 PyTorch → ORT | Latency b=64 PyTorch → ORT |
|---|---|---|---|---|---|---|---|
| baseline | 3,763 KB | **1.34e−5** | yes | 100% | 0.9214 / 0.9214 | 1.06 → **0.24 ms** (4.5×) | 8.56 → **2.21 ms** (3.9×) |
| distilled student | 415 KB | **1.14e−5** | yes | 100% | 0.9051 / 0.9051 | 0.79 → **0.10 ms** (7.8×) | 4.26 → **0.70 ms** (6.1×) |

The remaining 1e−5 difference is float32 rounding from a different operation
order (ORT fuses Conv + ReLU and uses its own GEMM). ORT is 4–8× faster than eager PyTorch
on the *same fp32 graph*. At this model size the framework's per-operator
overhead (Labs 3 and 5) costs more than int8 arithmetic saves.

### 3.5 Combined variants ([`results/variants.csv`](results/variants.csv), [`results/accuracy_vs_latency_size.png`](results/accuracy_vs_latency_size.png))

| # | Variant | Test acc | Δ acc | Size | ×smaller | Latency b=1 | Latency b=64 | ×faster b=64 |
|---|---|---|---|---|---|---|---|---|
| 1 | baseline (fp32) | 0.9214 | — | 3,764 KB | 1.0 | 1.09 ms | 8.48 ms | 1.0 |
| 2 | pruned, unstructured 90% (fp32) | 0.9220 | +0.06 | 3,764 KB | 1.0 | 1.05 ms | 8.48 ms | 1.0 |
| 3 | pruned, structured 50% (fp32) | 0.9180 | −0.34 | 1,872 KB | 2.0 | **0.81 ms** | 4.76 ms | 1.8 |
| 4 | distilled student (fp32) | 0.9051 | −1.63 | 416 KB | 9.0 | 0.81 ms | 4.25 ms | 2.0 |
| 5 | dynamic quant | **0.9224** | +0.10 | 1,000 KB | 3.8 | 1.42 ms | 8.13 ms | 1.0 |
| 6 | static quant | 0.9196 | −0.18 | 955 KB | 3.9 | 1.21 ms | 4.23 ms | 2.0 |
| 7 | pruned 90% + dynamic quant | 0.9220 | +0.06 | 1,000 KB | 3.8 | 1.34 ms | 7.93 ms | 1.1 |
| 8 | pruned 90% + static quant | **0.9222** | +0.08 | 955 KB | 3.9 | 1.23 ms | 4.22 ms | 2.0 |
| 9 | pruned structured 50% + static quant | 0.9180 | −0.34 | 481 KB | 7.8 | 1.01 ms | 3.00 ms | 2.8 |
| 10 | distilled + dynamic quant | 0.9047 | −1.67 | 122 KB | 30.9 | 1.06 ms | 4.34 ms | 2.0 |
| 11 | distilled + static quant | 0.9042 | −1.72 | **113 KB** | **33.3** | 1.09 ms | **2.86 ms** | **3.0** |

![variants](results/accuracy_vs_latency_size.png)

Notes. (a) Rows 2, 7, 8: the 90% sparsity does not shrink an int8 state_dict
(stored dense) and does not speed it up. Stored sparse, row 8 would shrink
further: int8 values + int32 CSR indices ≈ 5 bytes per non-zero ≈ 0.5 MB for
97k non-zeros (int32 indices now dominate; 16-bit column indices would give ~0.3 MB). (b) At batch 1 every int8 variant is
*slower* than its fp32 source: quantize/dequantize steps and int8 kernel setup cost
more than the arithmetic saves on a 1-image, 10-MFLOP model. At batch 64 static int8 is
2–3× faster. Dynamic int8 only speeds up the Linear layers and re-computes activation
scales every call, so it gains nothing here. (c) Quantization cost ≤ 0.2 pp everywhere,
which is within run-to-run noise. Accuracy is decided by pruning/distillation, size
and speed by quantization.

**Deployment choice** (budgets from Lab 1: Cloud ≤ 100 ms, ≤ 500 MB; Edge ≤ 50 ms,
≤ 50 MB; Mobile ≤ 20 ms, ≤ 10 MB; TinyML ≤ 10 ms, ≤ 100 KB model, ≤ 256 KB RAM):

| Tier | Variant | Why |
|---|---|---|
| **Cloud** | #1 baseline fp32 exported to ONNX Runtime (or #2) | Best accuracy (92.1–92.2%), budgets irrelevant; ORT gives 0.24 ms / 2.2 ms per batch 64 without any accuracy risk, and server batching makes throughput, not size, the metric. |
| **Edge** | #8 pruned 90% + static int8 | Highest accuracy of all (92.2%), 3.9× smaller (955 KB), 2× faster in batches; edge boxes batch camera/sensor streams, where static int8 pays. |
| **Mobile** | #9 structured 50% + static int8 | 481 KB (well under 10 MB, small app download), the fastest batched variant among those within 0.4 pp of the baseline (3.0 ms / 64 images), dense int8 kernels that mobile runtimes (XNNPACK/NNAPI) support well. |
| **TinyML** | #11 distilled + static int8, **after further shrinking** | Only family close to the budget: 113 KB vs 100 KB limit; int8 activations at batch 1 need ~13 KB (16×28×28 bytes), so RAM fits. It must be cut a bit more (e.g. 50% structured pruning of the student's fc1, or 4-bit fc1 weights) and run in TFLite Micro / CMSIS-NN, not PyTorch. No variant fits TinyML as is. |

### 3.6 Individual project milestone ([`results/project/`](results/project/))

Project: UCI Adult income classifier (proposal: [`lab06/proposal.md`](../lab06/proposal.md)).

- **Data pipeline** (`src/project_pipeline.py`): imports `lab04/src/pipeline.py`
  and re-uses its raw file, schema, split-before-cleaning, train-only dedup and
  preprocessor. A stratified 15% validation split is carved out of the cleaned
  train rows, and the preprocessor is fitted on the remaining 85% only.
  Result: 29,040 train / 5,125 validation / 14,653 test rows, 106 inputs
  (Lab 4 had 107: the single `Holand-Netherlands` row is not in the 85% part).
  Hashes of every split are in [`data_manifest.json`](results/project/data_manifest.json).
- **Baselines** (`src/project_baseline.py`): logistic regression and an MLP
  106 → 128 → 64 → 1 (22,017 params), BCE with `pos_weight`, early stopping on
  validation F1; decision threshold tuned on validation.
- **[`metrics.json`](results/project/metrics.json)**:

| Metric (test, 14,653 rows) | Logistic regression | MLP 106-128-64-1 | Target |
|---|---|---|---|
| **F1 (>50K), threshold tuned on validation** | 0.6960 (thr 0.31) | **0.6994** (thr 0.58) | ≥ 0.67 ✔ |
| F1 at threshold 0.5 | 0.6690 | 0.6936 | |
| Accuracy (tuned threshold) | 0.8351 | 0.8494 | ≥ 0.85 (MLP: just below) |
| Precision / recall | 0.623 / 0.789 | 0.669 / 0.733 | |
| ROC AUC | 0.9095 | 0.9127 | |
| F1 by sex (MLP): Female / Male | | 0.660 / 0.707 | (positive rate 11.4% / 30.1%) |

| System metric (MLP) | Value | Budget |
|---|---|---|
| Parameters | 22,017 | |
| Size: model state_dict + preprocessor | 90,376 + 8,860 = **99,236 B (97 KB)** | ≤ 5 MB ✔ |
| Latency b=1, model only, 1 thread | **0.034 ms** | |
| Latency b=1, end-to-end from a raw row incl. sklearn preprocessing, 1 thread | **7.5 ms** | ≤ 50 ms ✔ |

The baseline already meets the proposal's targets. Two findings shape the
next steps: (1) **preprocessing, not the model, dominates latency.** The sklearn
`ColumnTransformer` on one pandas row takes ~7.4 ms, 220× the MLP's 0.034 ms, so
int8 quantization of the network alone cannot move end-to-end latency. The
optimization plan must include exporting the preprocessing (e.g. sklearn-onnx, or
precomputed lookup tables for one-hot/scaling) together with the model.
(2) The MLP is already ~97 KB, so the deployment goal shifts from the 5 MB
budget to the TinyML one (≤ 100 KB, ≤ 256 KB RAM), where int8 quantization (~4× smaller
weights) makes the difference. F1 is 0.05 lower for women, partly because their positive rate is
2.6× lower. This slice will be tracked for every compressed variant.

## 4. Conclusions

1. **Bits cost error exponentially, granularity buys it back linearly.** int8
   per-channel reconstructs fc1 at 39 dB SQNR and costs ≤ 0.2 pp of accuracy;
   int4 is usable only per-channel (14 dB); int2 with a max-based scale is
   meaningless (SQNR ≈ 0 dB, 90–100% zeros). Below 8 bits a better scale
   (percentile/MSE-optimal clipping) or QAT is required.
2. **Static int8 is the PTQ variant that speeds up a CNN; dynamic int8 is not.**
   Static quantized every layer, cut size 3.9× and doubled batch-64 throughput
   for −0.18 pp; dynamic only touched the Linear layers and was slower at batch 1.
   Static depends on calibration: a preprocessing mismatch cost 23 points, while
   unbalanced classes or noise did not, because what matters is that the activation
   *ranges* match deployment.
3. **ONNX export is exact and the runtime matters as much as the precision.**
   Outputs agree to 1.3e−5 (< 1e−4) with identical predictions on all 10k
   images, and ONNX Runtime ran the fp32 model 4–8× faster than eager PyTorch,
   more than any int8 conversion gained in PyTorch. Deployment latency must be measured
   in the deployment runtime.
4. **Compression techniques compose, each on its own axis.** Pruning (structured)
   or distillation sets the accuracy/FLOP point, and quantization then cuts bytes ~4×
   and batch latency ~2× at no extra accuracy cost: structured 50% + int8 is 7.8× smaller
   and 2.8× faster for −0.34 pp; distilled + int8 is 33× smaller for −1.7 pp. The choice
   per tier follows the budget that binds: accuracy in the Cloud, batched
   throughput on the Edge, size and speed on Mobile, and bytes on TinyML, where nothing
   here fits yet without further shrinking.
