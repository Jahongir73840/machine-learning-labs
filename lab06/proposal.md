# Individual project proposal

**Student:** Jahongir Sadulla · **Student ID:** 73840
**Course:** Introduction to Machine Learning Systems (V. J. Reddi) · **Date:** 26 November 2026

## Title

A sub-millisecond, < 100 KB income classifier for UCI Adult: a leakage-free
tabular pipeline, a small neural network, and int8 quantization for edge/mobile deployment.

## Problem

Predict whether a person's annual income exceeds $50,000 from 14 census attributes
(binary classification, positive class `>50K`, 24% of rows). The use case is an
on-device scoring component (e.g. inside a form-filling or survey app) that must
answer instantly, offline and without shipping a large runtime. The model is a
teaching/benchmark task; because the data contains sensitive attributes (race,
sex), it must not be used for decisions about individuals (see the Lab 4 data card).

## Dataset

UCI Adult (OpenML id 1590, 48,842 rows × 14 features + label), processed by the
Lab 4 pipeline: stratified 70/30 split **before** cleaning, train-only
deduplication, median/mode imputation, 1st/99th-percentile clipping, standard
scaling, one-hot encoding, two derived features (`capital_net`, `hours_per_age`)
→ 107 model inputs. Train 34,165 rows, test 14,653 rows; a validation split
(15% of train, stratified) is carved out for model selection. Processed data is
hashed (SHA256) and the full configuration is versioned.

## Success metrics

| Metric | Target | Reference |
|---|---|---|
| F1 of `>50K` on the test set (primary) | ≥ 0.67 | Lab 4 logistic regression: F1 0.670, accuracy 0.858 |
| Accuracy (secondary) | ≥ 0.85 | literature for Adult: ~0.85–0.87 |
| F1 loss after optimization | ≤ 0.01 absolute vs the fp32 model | — |

## Deployment constraints

| Constraint | Budget | Measured how |
|---|---|---|
| Latency | **≤ 50 ms** per request (batch 1, single CPU core) | median of 1,000 runs after warm-up, preprocessing included |
| Model size | **≤ 5 MB** on disk | serialized model (+ preprocessor) bytes |
| Target | CPU, x86 edge box or ARM phone; ONNX Runtime | — |

## Planned approach and optimization

1. **Baseline** (Lab 8 milestone): logistic regression and an MLP
   107 → 128 → 64 → 1 (≈ 22k parameters, ≈ 90 KB in fp32) trained with BCE,
   class-weighted loss and a decision threshold tuned on validation F1.
2. **Planned optimization: quantization** — post-training dynamic and static
   int8 quantization (fbgemm), then quantization-aware training if PTQ costs more
   than 0.01 F1; export to ONNX and run with ONNX Runtime. Expected effect:
   ~4× smaller weights and lower latency, at ≤ 0.01 F1.
   **Secondary:** magnitude pruning of the hidden layers combined with
   quantization (Lab 7–8 pipeline), reported only if it moves size or latency.
3. **Evaluation:** one table (F1, accuracy, size, latency b=1 and b=256, energy
   estimate) for fp32 / int8 dynamic / int8 static / pruned+int8, plus a check
   that every variant meets ≤ 50 ms and ≤ 5 MB. Fairness slice: F1 by `sex`
   and `race` for the deployed variant vs the baseline, to see if compression
   hurts small groups more.

## Risks

- The constraints are loose for a tabular model: the interesting result is how far
  below them the model can go (TinyML: ≤ 256 KB, Lab 1), not whether it passes.
- Gains from quantization may be dominated by framework overhead at batch 1
  (seen in Labs 3 and 5); mitigated by measuring ONNX Runtime and end-to-end
  latency including preprocessing.
- Label noise (Lab 4: 5 conflicting duplicate groups) caps achievable accuracy.

## Milestones

| Lab | Deliverable |
|---|---|
| Lab 6 | this proposal |
| Lab 8 | data pipeline from Lab 4, trained baselines, `metrics.json` committed |
| later | quantized / pruned variants, ONNX export, final report |
